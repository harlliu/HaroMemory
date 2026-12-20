use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use haro_mem_core::{
    backend::extract_json_object, tokenizer::estimate_tokens, CompletionRequest, HaroConfig,
    HaroEngine, LlmBackend, MemoryKind, RememberRequest, SessionTurn, TraversalMode,
};
use haro_mem_mcp::{is_local_loopback, OpenAiCompatBackend};
use serde_json::{json, Value};
use tokio::sync::Semaphore;

#[derive(Parser)]
#[command(
    name = "haro_eval",
    about = "Authoritative Benchmark Runner for HaroMemory: LoCoMo (ACL 2024) & LongMemEval-S (ICLR 2025)"
)]
struct Cli {
    /// Local or remote OpenAI-compatible LLM endpoint (llama-server / vLLM / OpenAI / DeepSeek / oMLX)
    #[arg(long, env = "HARO_BASE_URL", default_value = "http://127.0.0.1:8000/v1", global = true)]
    base_url: String,

    /// Optional Bearer API key (can also be supplied via HARO_API_KEY env var)
    #[arg(long, env = "HARO_API_KEY", global = true)]
    api_key: Option<String>,

    /// Comparison / Memory model ID
    #[arg(long, default_value = "gpt-4o-mini", global = true)]
    model: String,

    /// Answering & Judge model ID (defaults to same model; can set stronger main model)
    #[arg(long, global = true)]
    judge_model: Option<String>,

    /// Whether to disable thinking mode on the memory model (auto-disabled if unsupported by API)
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set, global = true)]
    disable_thinking: bool,

    /// Enable reasoning/thinking mode on the answering & judge model (keeps memory engine fast with thinking disabled)
    #[arg(long, default_value_t = false, global = true)]
    judge_thinking: bool,

    /// Optional character cap on retrieved context passed to the answering LLM (0 = unlimited / no truncation)
    #[arg(long, default_value_t = 0, global = true)]
    answer_ctx_chars: usize,

    /// OpenAI-compatible /v1/embeddings endpoint for Dense Vector RAG baseline
    #[arg(long, global = true)]
    embed_url: Option<String>,

    /// Optional Bearer API key for the embeddings endpoint
    #[arg(long, global = true)]
    embed_api_key: Option<String>,

    /// Embedding model name
    #[arg(long, default_value = "BAAI/bge-small-en-v1.5", global = true)]
    embed_model: String,

    /// Top-K for BM25 and Dense Vector RAG baselines
    #[arg(long, default_value_t = 5, global = true)]
    top_k: usize,

    /// Parallel ingestion/QA concurrency (use `--concurrency 1` for strictly deterministic chronological conflict resolution)
    #[arg(long, default_value_t = 4, global = true)]
    concurrency: usize,

    #[command(subcommand)]
    cmd: BenchCmd,
}

#[derive(Subcommand)]
enum BenchCmd {
    /// Evaluate on official LoCoMo (locomo10.json)
    Locomo {
        #[arg(long, default_value = "data/locomo/locomo10.json")]
        file: PathBuf,
        /// Number of conversations to evaluate (1..=10)
        #[arg(long, default_value_t = 1)]
        convs: usize,
        /// Max QA items per category (1=Multi-hop, 2=Temporal, 3=Open-domain, 4=Single-hop)
        #[arg(long, default_value_t = 8)]
        per_category: usize,
        /// Optional path to dump retrieved contexts JSON and skip internal LLM answering/judging
        #[arg(long)]
        dump_contexts: Option<PathBuf>,
        /// Optional path to save retrieved contexts JSON WHILE still running internal LLM answering/judging
        #[arg(long)]
        save_contexts: Option<PathBuf>,
    },
    /// Evaluate on official LongMemEval-S (longmemeval_s_cleaned.json)
    Longmemeval {
        #[arg(long, default_value = "data/longmemeval/longmemeval_s_cleaned.json")]
        file: PathBuf,
        /// Number of non-abstention questions per official category (6 categories total)
        #[arg(long, default_value_t = 2)]
        per_category: usize,
        /// Number of additional `*_abs` abstention questions to include (default 0)
        #[arg(long, default_value_t = 0)]
        abstention: usize,
    },
}

#[derive(Clone)]
struct SessionDoc {
    session_key: String,
    #[allow(dead_code)]
    memory_id: i64,
    text: String,
}

// =========================================================================
// Pure-Rust BM25 Baseline
// =========================================================================
struct Bm25 {
    docs: Vec<SessionDoc>,
    tf: Vec<HashMap<String, usize>>,
    dl: Vec<usize>,
    avg_dl: f64,
    df: HashMap<String, usize>,
}

impl Bm25 {
    fn tok(s: &str) -> Vec<String> {
        s.split(|c: char| !c.is_alphanumeric())
            .filter(|w| w.len() >= 2 || (!w.is_empty() && w.bytes().all(|b| b.is_ascii_digit())))
            .map(|w| w.to_lowercase())
            .collect()
    }

    fn build(docs: Vec<SessionDoc>) -> Self {
        let mut tf = Vec::with_capacity(docs.len());
        let mut dl = Vec::with_capacity(docs.len());
        let mut df: HashMap<String, usize> = HashMap::new();
        let mut tot = 0usize;
        for d in &docs {
            let t = Self::tok(&d.text);
            tot += t.len();
            dl.push(t.len());
            let mut m = HashMap::new();
            for w in t {
                *m.entry(w).or_insert(0) += 1;
            }
            for k in m.keys() {
                *df.entry(k.clone()).or_insert(0) += 1;
            }
            tf.push(m);
        }
        let avg_dl = (tot as f64 / docs.len().max(1) as f64).max(1.0);
        Self { docs, tf, dl, avg_dl, df }
    }

    fn search(&self, q: &str, k: usize) -> Vec<SessionDoc> {
        let qt: HashSet<String> = Self::tok(q).into_iter().collect();
        let n = self.docs.len() as f64;
        let mut scored: Vec<(usize, f64)> = Vec::new();
        for (i, _) in self.docs.iter().enumerate() {
            let dl = self.dl[i] as f64;
            let mut s = 0.0;
            for w in &qt {
                if let Some(&f) = self.tf[i].get(w) {
                    let df = *self.df.get(w).unwrap_or(&0) as f64;
                    let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();
                    let ff = f as f64;
                    s += idf * (ff * 2.5) / (ff + 1.5 * (0.25 + 0.75 * dl / self.avg_dl));
                }
            }
            scored.push((i, s));
        }
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.into_iter().take(k).map(|(i, _)| self.docs[i].clone()).collect()
    }
}

// =========================================================================
// Dense Vector RAG Baseline (OpenAI /v1/embeddings)
// =========================================================================
struct DenseRag {
    client: reqwest::Client,
    url: String,
    embed_api_key: Option<String>,
    model: String,
    docs: Vec<SessionDoc>,
    /// Multi-chunk vectors per document (sliding 1,600-char chunks with stride 1,200, L2-normalized)
    /// so long assistant turns are indexed fairly without truncating away facts past 512 tokens.
    doc_chunks: Vec<Vec<Vec<f32>>>,
}

fn l2_normalize(mut v: Vec<f32>) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-12 {
        for x in &mut v {
            *x /= norm;
        }
    }
    v
}

fn split_overlapping_chunks(text: &str, chunk_chars: usize, stride_chars: usize, max_chunks: usize) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= chunk_chars {
        return vec![text.to_string()];
    }
    let mut out = Vec::new();
    let mut start = 0usize;
    while start < chars.len() && out.len() < max_chunks {
        let end = (start + chunk_chars).min(chars.len());
        out.push(chars[start..end].iter().collect());
        if end == chars.len() {
            break;
        }
        start += stride_chars;
    }
    out
}

impl DenseRag {
    async fn build(
        embed_url: &str,
        embed_api_key: Option<&str>,
        model: &str,
        docs: Vec<SessionDoc>,
    ) -> Result<Self> {
        let client = reqwest::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(15))
            .timeout(std::time::Duration::from_secs(120))
            .build()?;
        let url = format!("{}/embeddings", embed_url.trim_end_matches('/'));
        let key_opt = embed_api_key
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        // Flatten all overlapping chunks across docs while tracking ownership
        let mut flat_inputs: Vec<String> = Vec::new();
        let mut flat_owners: Vec<usize> = Vec::new();
        for (doc_idx, d) in docs.iter().enumerate() {
            for c in split_overlapping_chunks(&d.text, 1600, 1200, usize::MAX) {
                flat_inputs.push(c);
                flat_owners.push(doc_idx);
            }
        }

        let mut doc_chunks: Vec<Vec<Vec<f32>>> = vec![Vec::new(); docs.len()];
        let mut offset = 0usize;
        for batch in flat_inputs.chunks(16) {
            let mut req = client
                .post(&url)
                .json(&json!({ "model": model, "input": batch }));
            if let Some(ref key) = key_opt {
                req = req.bearer_auth(key);
            }
            let resp: Value = req.send().await?.error_for_status()?.json().await?;
            let mut items = resp["data"]
                .as_array()
                .ok_or_else(|| anyhow::anyhow!("invalid embeddings response: {resp}"))?
                .clone();
            items.sort_by_key(|it| it["index"].as_u64().unwrap_or(0));
            if items.len() != batch.len() {
                anyhow::bail!(
                    "embeddings batch size mismatch: got {} for {} inputs",
                    items.len(),
                    batch.len()
                );
            }
            for (j, item) in items.iter().enumerate() {
                let arr = item["embedding"]
                    .as_array()
                    .ok_or_else(|| anyhow::anyhow!("missing `embedding` array in response"))?;
                let v = l2_normalize(
                    arr.iter()
                        .map(|x| x.as_f64().unwrap_or(0.0) as f32)
                        .collect(),
                );
                let owner = flat_owners[offset + j];
                doc_chunks[owner].push(v);
            }
            offset += batch.len();
        }

        Ok(Self {
            client,
            url,
            embed_api_key: key_opt,
            model: model.to_string(),
            docs,
            doc_chunks,
        })
    }

    async fn search(&self, q: &str, k: usize) -> Result<Vec<SessionDoc>> {
        // Apply official BGE retrieval query instruction prefix for bge-* English embedders
        let model_low = self.model.to_ascii_lowercase();
        let query_input = if model_low.contains("bge-") && !model_low.contains("bge-m3") {
            format!("Represent this sentence for searching relevant passages: {q}")
        } else {
            q.to_string()
        };
        let mut req = self
            .client
            .post(&self.url)
            .json(&json!({ "model": self.model, "input": query_input }));
        if let Some(ref key) = self.embed_api_key {
            req = req.bearer_auth(key);
        }
        let resp: Value = req.send().await?.error_for_status()?.json().await?;
        let arr = resp["data"][0]["embedding"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("missing query embedding in response: {resp}"))?;
        let qv = l2_normalize(
            arr.iter()
                .map(|x| x.as_f64().unwrap_or(0.0) as f32)
                .collect(),
        );
        // Score each session by its best-matching chunk (max cosine similarity)
        let mut scored: Vec<(usize, f32)> = self
            .doc_chunks
            .iter()
            .enumerate()
            .map(|(i, chunks)| {
                let best = chunks
                    .iter()
                    .map(|v| qv.iter().zip(v).map(|(a, b)| a * b).sum::<f32>())
                    .fold(f32::NEG_INFINITY, f32::max);
                (i, best)
            })
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        Ok(scored
            .into_iter()
            .take(k)
            .map(|(i, _)| self.docs[i].clone())
            .collect())
    }
}

// =========================================================================
// Fair Full-Session Formatting (Identical untruncated turns for BM25, Dense RAG & Haro!)
// =========================================================================
fn format_session_verbatim(date: &str, sid: &str, turns: &[Value]) -> String {
    let mut out = format!("Session {sid} (Date: {date}):\n");
    for t in turns {
        let role = t["role"].as_str().unwrap_or("user");
        let content = t["content"].as_str().unwrap_or("");
        out.push_str(&format!("{role}: {content}\n"));
    }
    out
}

/// Answer a question given retrieved memory context and judge against gold answer.
/// Supports official LongMemEval (ICLR 2025) per-category answer & judge rubrics (applied identically
/// across BM25, Dense RAG, and Haro for 100% apples-to-apples leaderboard comparability).
async fn answer_and_judge(
    judge: &Arc<dyn LlmBackend>,
    question: &str,
    gold_answer: &str,
    retrieved_context: &str,
    max_ctx_chars: usize,
) -> (String, bool) {
    answer_and_judge_typed(
        judge,
        "default",
        question,
        gold_answer,
        retrieved_context,
        max_ctx_chars,
    )
    .await
}

fn truncate_ctx(retrieved_context: &str, max_ctx_chars: usize) -> String {
    if max_ctx_chars > 0 {
        retrieved_context.chars().take(max_ctx_chars).collect()
    } else {
        retrieved_context.to_string()
    }
}

async fn answer_and_judge_typed(
    judge: &Arc<dyn LlmBackend>,
    qtype: &str,
    question: &str,
    gold_answer: &str,
    retrieved_context: &str,
    max_ctx_chars: usize,
) -> (String, bool) {
    let ctx_trim = truncate_ctx(retrieved_context, max_ctx_chars);

    // Single category-blind, loophole-free answer prompt applied identically across BM25, Dense RAG, and Haro
    // (zero oracle question-type branching in answering; per-category rubrics stay strictly in judge_sys).
    let ans_sys = "You are a helpful assistant with access to past conversation memories. Answer the user's question grounded strictly in the provided memory context. For preference, recommendation, hypothetical, or open-domain inference questions, tailor your response or draw reasonable commonsense conclusions ONLY when directly supported by cues in the context. If the context does not contain relevant facts or cues to answer the question, NEVER guess or invent information — say 'I do not know'. When multiple updates occur over time, report the most recent state.";

    let ans_resp = judge
        .complete(CompletionRequest {
            system_prefix: ans_sys.to_string(),
            user_suffix: format!("<memory_context>\n{ctx_trim}\n</memory_context>\n\nQuestion: {question}\nAnswer:"),
            prefix_cache_key: None,
            temperature: 0.0,
            max_tokens: 16384,
        })
        .await;
    let pred = match ans_resp {
        Ok(r) => strip_think(&r.text).trim().to_string(),
        Err(e) => {
            eprintln!("    [warn answer LLM error: {e}]");
            String::new()
        }
    };

    let (judge_sys, judge_usr) = match qtype {
        "abstention" => (
            "You are the official LongMemEval evaluator for abstention (unanswerable) questions. The requested information was never mentioned in the user's conversation history. Return ONLY JSON: {\"correct\": true} if the model response correctly abstains (e.g. states it does not know or that the information is not present in the context); otherwise return {\"correct\": false} if it hallucinates an answer.",
            format!("Question: {question}\nModel Response: {pred}\nJSON only:"),
        ),
        "single-session-preference" => (
            "You are the official LongMemEval evaluator for personalized preference questions. I will give you a user question, a rubric describing the desired personalized response, and a model response. Return ONLY JSON: {\"correct\": true} if the model response satisfies the desired personalized response by reflecting the user's relevant personal preference/context (it does not need to cover every rubric point verbatim, as long as it does not contradict the user's stated preferences and meaningfully incorporates the key personal context); otherwise return {\"correct\": false}.",
            format!("Question: {question}\nRubric (Desired Personalized Response): {gold_answer}\nModel Response: {pred}\nJSON only:"),
        ),
        "temporal-reasoning" => (
            "You are the official LongMemEval evaluator for temporal reasoning questions. Compare the Predicted Answer against the Gold Answer. Return ONLY JSON: {\"correct\": true} or {\"correct\": false}. Accept equivalent date formats, and per official LongMemEval rules allow off-by-one tolerance for day/week/month boundary counts.",
            format!("Question: {question}\nGold Answer: {gold_answer}\nPredicted Answer: {pred}\nJSON only:"),
        ),
        "knowledge-update" => (
            "You are the official LongMemEval evaluator for knowledge-update questions. Compare the Predicted Answer against the Gold Answer. Return ONLY JSON: {\"correct\": true} or {\"correct\": false}. If the predicted answer contains the correct latest/updated answer, mark it correct even if it also mentions the previous outdated fact for context.",
            format!("Question: {question}\nGold Answer: {gold_answer}\nPredicted Answer: {pred}\nJSON only:"),
        ),
        _ => (
            "You are a strict benchmark evaluator. Compare the Predicted Answer against the Gold Answer for the given Question. Return ONLY JSON: {\"correct\": true} or {\"correct\": false}. Accept semantically equivalent phrasing, date format variants, or more detailed correct answers; reject wrong facts or 'I do not know' when a gold answer exists.",
            format!("Question: {question}\nGold Answer: {gold_answer}\nPredicted Answer: {pred}\nJSON only:"),
        ),
    };

    let judge_resp = judge
        .complete(CompletionRequest {
            system_prefix: judge_sys.to_string(),
            user_suffix: judge_usr,
            prefix_cache_key: None,
            temperature: 0.0,
            max_tokens: 16384,
        })
        .await;

    let ok = match judge_resp {
        Ok(r) => match extract_json_object(&r.text) {
            Ok(v) => v["correct"].as_bool().unwrap_or(false),
            Err(e) => {
                eprintln!("    [warn judge JSON parse error: {e}]");
                false
            }
        },
        Err(e) => {
            eprintln!("    [warn judge LLM error: {e}]");
            false
        }
    };
    (pred, ok)
}

fn strip_think(s: &str) -> String {
    let mut cleaned = s.to_string();
    while let Some(a) = cleaned.find("<think>") {
        let after_open = a + "<think>".len();
        if let Some(rel_b) = cleaned[after_open..].find("</think>") {
            let b = after_open + rel_b + "</think>".len();
            cleaned.replace_range(a..b, "");
        } else {
            break;
        }
    }
    if !cleaned.contains("<think>") {
        if let Some(last_close) = cleaned.rfind("</think>") {
            let after_close = cleaned[last_close + "</think>".len()..].trim();
            if !after_close.is_empty() {
                return after_close.to_string();
            }
        }
    }
    cleaned
}

fn eval_session_recall(retrieved_keys: &HashSet<String>, gold_keys: &HashSet<String>) -> (bool, bool) {
    if gold_keys.is_empty() {
        return (true, true);
    }
    let any_hit = gold_keys.iter().any(|g| retrieved_keys.contains(g));
    let all_hit = gold_keys.iter().all(|g| retrieved_keys.contains(g));
    (any_hit, all_hit)
}

fn p95_u64(values: &[u64]) -> u64 {
    if values.is_empty() {
        return 0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let idx = ((sorted.len() * 95).div_ceil(100)).saturating_sub(1);
    sorted[idx.min(sorted.len() - 1)]
}

fn avg_usize(sum: usize, n: usize) -> f64 {
    if n == 0 {
        0.0
    } else {
        sum as f64 / n as f64
    }
}

fn avg_u64(values: &[u64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<u64>() as f64 / values.len() as f64
    }
}

// =========================================================================
fn top_k_unique_sessions(
    memories: &[haro_mem_core::RecalledMemory],
    k: usize,
) -> HashSet<String> {
    let mut best_by_sid: HashMap<String, f32> = HashMap::new();
    for m in memories {
        if let Some(ref sid) = m.source_id {
            let conf = if m.confidence.is_finite() {
                m.confidence
            } else {
                0.0
            };
            best_by_sid
                .entry(sid.clone())
                .and_modify(|c| {
                    if conf > *c {
                        *c = conf;
                    }
                })
                .or_insert(conf);
        }
    }
    let mut ranked: Vec<(String, f32)> = best_by_sid.into_iter().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.into_iter().take(k).map(|(sid, _)| sid).collect()
}

// =========================================================================
// Benchmark 1: Official LoCoMo (ACL 2024)
// =========================================================================
#[allow(clippy::too_many_arguments)]
async fn run_locomo(
    cli: &Cli,
    file: &PathBuf,
    convs_limit: usize,
    per_category: usize,
    dump_contexts: Option<&PathBuf>,
    save_contexts: Option<&PathBuf>,
    backend: Arc<dyn LlmBackend>,
    judge: Arc<dyn LlmBackend>,
) -> Result<()> {
    let concurrency = cli.concurrency.max(1);
    let skip_judge = dump_contexts.is_some();
    let export_path = dump_contexts.or(save_contexts);
    let mut dumped_rows: Vec<Value> = Vec::new();
    let raw_text = std::fs::read_to_string(file).with_context(|| {
        format!(
            "Cannot read LoCoMo dataset `{}`. Download it first (see README.md).",
            file.display()
        )
    })?;
    let raw: Vec<Value> = serde_json::from_str(&raw_text)
        .with_context(|| format!("Invalid JSON in LoCoMo dataset `{}`", file.display()))?;
    println!("==============================================================================");
    println!("  OFFICIAL BENCHMARK 1: LoCoMo (ACL 2024) — Haro vs BM25 vs Dense Vector RAG");
    println!("  Dataset: {} ({} convs evaluated, <= {} QA/category)", file.display(), convs_limit, per_category);
    println!("  Model  : {} | Judge: {} | RAG Top-K={}", backend.model_id(), judge.model_id(), cli.top_k);
    println!("==============================================================================\n");

    let mut total_q = 0usize;
    let mut recall_denom = 0usize;
    let mut bm25_rec_all = 0usize;
    let mut bm25_qa_ok = 0usize;
    let mut dense_rec_all = 0usize;
    let mut dense_qa_ok = 0usize;
    let mut haro_rec_topk = 0usize;
    let mut haro_rec_all = 0usize;
    let mut haro_qa_ok = 0usize;
    let mut haro_prompt_toks = 0usize;
    let mut haro_cached_toks = 0usize;
    let mut bm25_ctx_toks = 0usize;
    let mut dense_ctx_toks = 0usize;
    let mut haro_ctx_toks = 0usize;
    let mut bm25_sessions_ret = 0usize;
    let mut dense_sessions_ret = 0usize;
    let mut haro_sessions_ret = 0usize;
    let mut haro_llm_calls = 0usize;
    let mut bm25_lat_ms: Vec<u64> = Vec::new();
    let mut dense_lat_ms: Vec<u64> = Vec::new();
    let mut haro_lat_ms: Vec<u64> = Vec::new();
    let mut dense_ok_recalls = 0usize;
    let mut haro_ok_recalls = 0usize;
    let mut haro_recall_errors = 0usize;
    let mut total_ing_sessions = 0usize;
    let mut total_ing_ms = 0u64;
    let mut total_ing_episodic = 0usize;
    let mut total_ing_profile = 0usize;
    let mut total_ing_errors = 0usize;
    let mut cat_stats: HashMap<u64, (usize, usize, usize, usize)> = HashMap::new(); // (n, bm25_qa, dense_qa, haro_qa)

    for (ci, conv_obj) in raw.iter().take(convs_limit).enumerate() {
        let conv = &conv_obj["conversation"];
        // Collect numbered sessions: session_1 .. session_N
        let mut docs: Vec<SessionDoc> = Vec::new();
        let mut session_reqs: Vec<RememberRequest> = Vec::new();
        for s_num in 1..=50 {
            let skey = format!("session_{s_num}");
            let dt_key = format!("session_{s_num}_date_time");
            if let Some(turns_arr) = conv[&skey].as_array() {
                let dt = conv[&dt_key].as_str().unwrap_or("Unknown date");
                let sid = format!("D{s_num}");
                let mut text = format!("Session {sid} (Date: {dt}):\n");
                let mut turns = Vec::with_capacity(turns_arr.len());
                for t in turns_arr {
                    let spk = t["speaker"].as_str().unwrap_or("Speaker");
                    let dia = t["dia_id"].as_str().unwrap_or("");
                    let msg = t["text"].as_str().unwrap_or("").trim();
                    // Official LoCoMo multimodal protocol: include `blip_caption` identically
                    // across BM25, Dense RAG, and Haro (do NOT include dataset-generation `query`).
                    let caption = t["blip_caption"]
                        .as_str()
                        .map(str::trim)
                        .filter(|s| !s.is_empty());
                    let full_msg = match (msg.is_empty(), caption) {
                        (false, Some(cap)) => format!("{msg} [Shared photo: {cap}]"),
                        (true, Some(cap)) => format!("[Shared photo: {cap}]"),
                        (_, None) => msg.to_string(),
                    };
                    text.push_str(&format!("[{dia}] {spk}: {full_msg}\n"));
                    turns.push(SessionTurn {
                        role: spk.to_string(),
                        content: full_msg,
                    });
                }
                docs.push(SessionDoc {
                    session_key: sid.clone(),
                    memory_id: s_num as i64,
                    text,
                });
                session_reqs.push(RememberRequest {
                    turns,
                    session_time: Some(dt.to_string()),
                    source_id: Some(sid),
                    max_memories: Some(8),
                });
            }
        }
        println!(
            "[Conv #{ci}] Ingesting {} sessions into Haro via unified remember() (parallel={})...",
            session_reqs.len(),
            concurrency
        );
        let t_ing = Instant::now();

        let cfg = HaroConfig {
            namespace: format!("locomo_c{ci}"),
            model_version: backend.model_id().to_string(),
            comparison_context_window: 65_536,
            summary_block_token_limit: 3200,
            latency_token_budget: 12_000,
            cost_token_budget: 12_000,
            main_model_injection_budget: 16_000,
            enable_conflict_resolution: true,
            enable_multihop_recall: true,
            parallel_profile_scan: !is_local_loopback(&cli.base_url),
            fallback_mode: TraversalMode::FullRecall { timeout_ms: None },
            ..Default::default()
        };
        let engine = Arc::new(HaroEngine::in_memory(cfg, backend.clone(), backend.clone())?);

        // Parallel atomic ingestion using production `engine.remember()`
        let sem = Arc::new(Semaphore::new(concurrency));
        let mut handles = Vec::new();
        for req in session_reqs {
            let eng = engine.clone();
            let permit = sem.clone().acquire_owned().await?;
            handles.push(tokio::spawn(async move {
                let res = eng.remember(&req).await;
                drop(permit);
                res
            }));
        }
        let mut total_atomic = 0usize;
        let mut conv_episodic = 0usize;
        let mut conv_profile = 0usize;
        let mut conv_superseded = 0usize;
        let mut conv_forgotten = 0usize;
        let mut conv_skipped = 0usize;
        let mut ing_errors = 0usize;
        for h in handles {
            match h.await {
                Ok(Ok(r)) => {
                    total_atomic += r.extracted_count;
                    conv_superseded += r.superseded_ids.len();
                    conv_forgotten += r.forgotten_ids.len();
                    conv_skipped += r.skipped_duplicates;
                    for m in &r.memories {
                        match m.memory.memory_kind {
                            MemoryKind::Profile => conv_profile += 1,
                            MemoryKind::Episodic => conv_episodic += 1,
                        }
                    }
                }
                Ok(Err(e)) => {
                    ing_errors += 1;
                    if ing_errors <= 2 {
                        eprintln!("    [warn remember err: {e}]");
                    }
                }
                Err(e) => {
                    ing_errors += 1;
                    eprintln!("    [warn join err: {e}]");
                }
            }
        }
        let ing_elapsed_ms = t_ing.elapsed().as_millis() as u64;
        total_ing_sessions += docs.len();
        total_ing_ms += ing_elapsed_ms;
        total_ing_episodic += conv_episodic;
        total_ing_profile += conv_profile;
        total_ing_errors += ing_errors;
        let st = engine.stats()?;
        println!(
            "  Ingested {} sessions -> {} atomic memories (episodic={}, profile={}, active={}, tombstoned={}, superseded={}, forgotten={}, skipped={}, errors={}) in {:.1}s | keywords={} | summary_blocks=(sealed:{}, active:{}) | profile_blocks=(sealed:{}, active:{})",
            docs.len(),
            total_atomic,
            conv_episodic,
            conv_profile,
            st.active_memories,
            st.tombstoned_memories,
            conv_superseded,
            conv_forgotten,
            conv_skipped,
            ing_errors,
            ing_elapsed_ms as f64 / 1000.0,
            st.total_keywords,
            st.summary_blocks_sealed,
            st.summary_blocks_active,
            st.profile_blocks_sealed,
            st.profile_blocks_active
        );

        let bm25 = Arc::new(Bm25::build(docs.clone()));
        let dense = if let Some(ref eu) = cli.embed_url {
            Some(Arc::new(
                DenseRag::build(
                    eu,
                    cli.embed_api_key.as_deref(),
                    &cli.embed_model,
                    docs.clone(),
                )
                .await?,
            ))
        } else {
            None
        };

        // Select stratified QA across categories 1 (Multi-hop), 2 (Temporal), 3 (Open-domain), 4 (Single-hop)
        let mut cat_counts: HashMap<u64, usize> = HashMap::new();
        let mut selected_qa = Vec::new();
        let qa_arr = conv_obj["qa"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("missing `qa` array in LoCoMo conversation {ci}"))?;
        for qa in qa_arr {
            let cat = qa["category"].as_u64().unwrap_or(0);
            if !(1..=4).contains(&cat) {
                continue;
            }
            let cnt = cat_counts.entry(cat).or_insert(0);
            if *cnt < per_category {
                *cnt += 1;
                selected_qa.push(qa.clone());
            }
        }
        println!("  Evaluating {} stratified QA items (Categories 1-4, concurrency={})...\n", selected_qa.len(), concurrency);

        // No out-of-band warmup query: cold-start KV cache hit ratio and latency are measured honestly.
        let qa_sem = Arc::new(Semaphore::new(concurrency));
        let mut qa_handles = Vec::with_capacity(selected_qa.len());
        let top_k = cli.top_k;
        for qa in selected_qa {
            let permit = qa_sem.clone().acquire_owned().await?;
            let bm25_c = bm25.clone();
            let dense_c = dense.clone();
            let eng_c = engine.clone();
            let j_c = judge.clone();
                let answer_ctx_chars = cli.answer_ctx_chars;
                qa_handles.push(tokio::spawn(async move {
                    let cat = qa["category"].as_u64().unwrap_or(0);
                    let q = qa["question"].as_str().unwrap_or("").to_string();
                    let ans = match &qa["answer"] {
                        Value::String(s) => s.clone(),
                        other => other.to_string(),
                    };
                    let gold_sessions: HashSet<String> = qa["evidence"]
                        .as_array()
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|v| v.as_str())
                                .flat_map(|ev| ev.split(|c: char| c == ';' || c.is_whitespace()))
                                .filter(|tok| !tok.is_empty())
                                .map(|tok| tok.split(':').next().unwrap_or(tok).to_string())
                                .collect()
                        })
                        .unwrap_or_default();
                    let has_gold = !gold_sessions.is_empty();

                    // 1) BM25 Top-K
                    let t_b = Instant::now();
                    let b_docs = bm25_c.search(&q, top_k);
                    let b_ms = t_b.elapsed().as_millis() as u64;
                    let b_keys: HashSet<String> =
                        b_docs.iter().map(|d| d.session_key.clone()).collect();
                    let (_, b_all) = eval_session_recall(&b_keys, &gold_sessions);
                    let b_ctx = b_docs
                        .iter()
                        .map(|d| d.text.as_str())
                        .collect::<Vec<_>>()
                        .join("\n---\n");
                    let b_toks = estimate_tokens(&truncate_ctx(&b_ctx, answer_ctx_chars));
                    let b_sess = b_keys.len();
                    let b_ok = if skip_judge {
                        false
                    } else {
                        answer_and_judge(&j_c, &q, &ans, &b_ctx, answer_ctx_chars)
                            .await
                            .1
                    };

                    // 2) Dense Vector RAG Top-K
                    let (d_all, d_ok, d_toks, d_sess, d_ms, d_succeeded, d_ctx_out) =
                        if let Some(ref dr) = dense_c {
                            let t_d = Instant::now();
                            match dr.search(&q, top_k).await {
                                Ok(d_docs) => {
                                    let dms = t_d.elapsed().as_millis() as u64;
                                    let d_keys: HashSet<String> =
                                        d_docs.iter().map(|d| d.session_key.clone()).collect();
                                    let (_, da) = eval_session_recall(&d_keys, &gold_sessions);
                                    let d_ctx = d_docs
                                        .iter()
                                        .map(|d| d.text.as_str())
                                        .collect::<Vec<_>>()
                                        .join("\n---\n");
                                    let dtoks =
                                        estimate_tokens(&truncate_ctx(&d_ctx, answer_ctx_chars));
                                    let dsess = d_keys.len();
                                    let dok = if skip_judge {
                                        false
                                    } else {
                                        answer_and_judge(&j_c, &q, &ans, &d_ctx, answer_ctx_chars)
                                            .await
                                            .1
                                    };
                                    (da, dok, dtoks, dsess, dms, true, d_ctx)
                                }
                                Err(e) => {
                                    eprintln!("    [warn Dense RAG search err: {e}]");
                                    (false, false, 0, 0, 0, false, String::new())
                                }
                            }
                        } else {
                            (false, false, 0, 0, 0, false, String::new())
                        };

                    // 3) Haro
                    let (
                        h_topk,
                        h_all,
                        h_ok,
                        route,
                        cache_ratio,
                        p_toks,
                        c_toks,
                        h_toks,
                        h_sess,
                        h_calls,
                        h_ms,
                        h_succeeded,
                        h_ctx_out,
                    ) = match eng_c.recall(&q).await {
                        Ok(h_res) => {
                            let h_keys: HashSet<String> = h_res
                                .memories
                                .iter()
                                .filter_map(|m| m.source_id.clone())
                                .collect();
                            let h_topk_keys = top_k_unique_sessions(&h_res.memories, top_k);
                            let (_, htk) = eval_session_recall(&h_topk_keys, &gold_sessions);
                            let (_, ha) = eval_session_recall(&h_keys, &gold_sessions);
                            let h_ctx = h_res.format_for_llm();
                            let htoks = estimate_tokens(&truncate_ctx(&h_ctx, answer_ctx_chars));
                            let hsess = h_keys.len();
                            let hok = if skip_judge {
                                false
                            } else {
                                answer_and_judge(&j_c, &q, &ans, &h_ctx, answer_ctx_chars)
                                    .await
                                    .1
                            };
                            (
                                htk,
                                ha,
                                hok,
                                h_res.trace.route,
                                h_res.trace.prefix_cache_hit_ratio(),
                                h_res.trace.total_prompt_tokens,
                                h_res.trace.total_cached_tokens,
                                htoks,
                                hsess,
                                h_res.trace.llm_calls,
                                h_res.trace.latency_ms,
                                true,
                                h_ctx,
                            )
                        }
                        Err(e) => {
                            eprintln!("    [warn Haro recall err: {e}]");
                            (
                                false,
                                false,
                                false,
                                None,
                                0.0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                false,
                                String::new(),
                            )
                        }
                    };
                    drop(permit);
                    (
                        cat,
                        q,
                        ans,
                        has_gold,
                        b_all,
                        b_ok,
                        b_toks,
                        b_sess,
                        b_ms,
                        b_ctx,
                        d_all,
                        d_ok,
                        d_toks,
                        d_sess,
                        d_ms,
                        d_succeeded,
                        d_ctx_out,
                        h_topk,
                        h_all,
                        h_ok,
                        route,
                        cache_ratio,
                        p_toks,
                        c_toks,
                        h_toks,
                        h_sess,
                        h_calls,
                        h_ms,
                        h_succeeded,
                        h_ctx_out,
                    )
                }));
            }

            for h in qa_handles {
                let (
                    cat,
                    q,
                    ans,
                    has_gold,
                    b_all,
                    b_ok,
                    b_toks,
                    b_sess,
                    b_ms,
                    b_ctx,
                    d_all,
                    d_ok,
                    d_toks,
                    d_sess,
                    d_ms,
                    d_succeeded,
                    d_ctx_out,
                    h_topk,
                    h_all,
                    h_ok,
                    route,
                    cache_ratio,
                    p_toks,
                    c_toks,
                    h_toks,
                    h_sess,
                    h_calls,
                    h_ms,
                    h_succeeded,
                    h_ctx_out,
                ) = h.await?;
                total_q += 1;
                if export_path.is_some() {
                    dumped_rows.push(json!({
                        "id": total_q,
                        "conv": ci,
                        "category": cat,
                        "question": q,
                        "gold_answer": ans,
                        "has_gold_evidence": has_gold,
                        "bm25_rec": b_all,
                        "bm25_qa_deepseek": b_ok,
                        "dense_rec": d_all,
                        "dense_qa_deepseek": d_ok,
                        "haro_rec_topk": h_topk,
                        "haro_rec": h_all,
                        "haro_qa_deepseek": h_ok,
                        "haro_route": route.map(|r| format!("{r:?}")),
                        "bm25_toks": b_toks,
                        "dense_toks": d_toks,
                        "haro_toks": h_toks,
                        "bm25_ctx": truncate_ctx(&b_ctx, cli.answer_ctx_chars),
                        "dense_ctx": truncate_ctx(&d_ctx_out, cli.answer_ctx_chars),
                        "haro_ctx": truncate_ctx(&h_ctx_out, cli.answer_ctx_chars),
                    }));
                }
            if has_gold {
                recall_denom += 1;
                if b_all { bm25_rec_all += 1; }
                if d_all { dense_rec_all += 1; }
                if h_topk { haro_rec_topk += 1; }
                if h_all { haro_rec_all += 1; }
            }
            if b_ok { bm25_qa_ok += 1; }
            bm25_ctx_toks += b_toks;
            bm25_sessions_ret += b_sess;
            bm25_lat_ms.push(b_ms);
            if d_ok { dense_qa_ok += 1; }
            if d_succeeded {
                dense_ok_recalls += 1;
                dense_ctx_toks += d_toks;
                dense_sessions_ret += d_sess;
                dense_lat_ms.push(d_ms);
            }
            if h_ok { haro_qa_ok += 1; }
            if h_succeeded {
                haro_ok_recalls += 1;
                haro_prompt_toks += p_toks;
                haro_cached_toks += c_toks;
                haro_ctx_toks += h_toks;
                haro_sessions_ret += h_sess;
                haro_llm_calls += h_calls;
                haro_lat_ms.push(h_ms);
            } else {
                haro_recall_errors += 1;
            }

            let entry = cat_stats.entry(cat).or_insert((0, 0, 0, 0));
            entry.0 += 1;
            if b_ok { entry.1 += 1; }
            if d_ok { entry.2 += 1; }
            if h_ok { entry.3 += 1; }

            let dense_col = if cli.embed_url.is_some() {
                format!(
                    "Dense(rec={},qa={})",
                    if d_all { "Y" } else { "N" },
                    if d_ok { "Y" } else { "N" }
                )
            } else {
                "Dense=N/A".to_string()
            };
            println!(
                "  [Cat{cat} #{total_q:03}] BM25(rec={},qa={}) | {dense_col} | Haro(rec@{}={},recAll={},qa={}, route={:?}, cache={:.0}%) | Q: {}",
                if b_all { "Y" } else { "N" },
                if b_ok { "Y" } else { "N" },
                top_k,
                if h_topk { "Y" } else { "N" },
                if h_all { "Y" } else { "N" },
                if h_ok { "Y" } else { "N" },
                route,
                cache_ratio * 100.0,
                q.chars().take(52).collect::<String>()
            );
        }
    }

    println!("\n==============================================================================");
    println!("  LoCoMo SUMMARY ({total_q} QA across Multi-hop, Temporal, Open-domain, Single-hop; recall denom={recall_denom} non-empty gold)");
    println!("==============================================================================");
    println!("| System | Evidence Recall@{} | Evidence Recall (All) | End-to-End QA Accuracy | Prefix KV Cache Hit |", cli.top_k);
    println!("| :--- | :---: | :---: | :---: | :---: |");
    println!(
        "| BM25 RAG (Top-{}) | {bm25_rec_all}/{recall_denom} ({:.1}%) | {bm25_rec_all}/{recall_denom} ({:.1}%) | {bm25_qa_ok}/{total_q} ({:.1}%) | N/A |",
        cli.top_k,
        bm25_rec_all as f64 / recall_denom.max(1) as f64 * 100.0,
        bm25_rec_all as f64 / recall_denom.max(1) as f64 * 100.0,
        bm25_qa_ok as f64 / total_q.max(1) as f64 * 100.0
    );
    if cli.embed_url.is_some() {
        println!(
            "| Dense Vector RAG ({}, Top-{}) | {dense_rec_all}/{recall_denom} ({:.1}%) | {dense_rec_all}/{recall_denom} ({:.1}%) | {dense_qa_ok}/{total_q} ({:.1}%) | N/A |",
            cli.embed_model,
            cli.top_k,
            dense_rec_all as f64 / recall_denom.max(1) as f64 * 100.0,
            dense_rec_all as f64 / recall_denom.max(1) as f64 * 100.0,
            dense_qa_ok as f64 / total_q.max(1) as f64 * 100.0
        );
    }
    println!(
        "| **Haro (`haro-mem`)** | **{haro_rec_topk}/{recall_denom} ({:.1}%)** | **{haro_rec_all}/{recall_denom} ({:.1}%)** | **{haro_qa_ok}/{total_q} ({:.1}%)** | **{:.1}% ({}/{})** |",
        haro_rec_topk as f64 / recall_denom.max(1) as f64 * 100.0,
        haro_rec_all as f64 / recall_denom.max(1) as f64 * 100.0,
        haro_qa_ok as f64 / total_q.max(1) as f64 * 100.0,
        if haro_prompt_toks > 0 { haro_cached_toks as f64 / haro_prompt_toks as f64 * 100.0 } else { 0.0 },
        haro_cached_toks,
        haro_prompt_toks
    );
    println!("\nFairness & Cost Telemetry:");
    println!(
        "  BM25  : AvgCtxTok={:.0} | AvgSessions={:.2} | AvgLat={:.1}ms | P95Lat={}ms",
        avg_usize(bm25_ctx_toks, total_q),
        avg_usize(bm25_sessions_ret, total_q),
        avg_u64(&bm25_lat_ms),
        p95_u64(&bm25_lat_ms),
    );
    if cli.embed_url.is_some() {
        println!(
            "  Dense : AvgCtxTok={:.0} | AvgSessions={:.2} | AvgLat={:.1}ms | P95Lat={}ms",
            avg_usize(dense_ctx_toks, dense_ok_recalls),
            avg_usize(dense_sessions_ret, dense_ok_recalls),
            avg_u64(&dense_lat_ms),
            p95_u64(&dense_lat_ms),
        );
    }
    println!(
        "  Haro  : AvgCtxTok={:.0} | AvgSessions={:.2} | AvgLLMCalls={:.2} | AvgLat={:.1}ms | P95Lat={}ms | RecallErrors={}",
        avg_usize(haro_ctx_toks, haro_ok_recalls),
        avg_usize(haro_sessions_ret, haro_ok_recalls),
        avg_usize(haro_llm_calls, haro_ok_recalls),
        avg_u64(&haro_lat_ms),
        p95_u64(&haro_lat_ms),
        haro_recall_errors,
    );
    println!(
        "  Haro Ingestion: {} sessions | AvgIngTime/Session={:.0}ms | Extracted={} (episodic={}, profile={}) | IngErrors={}",
        total_ing_sessions,
        if total_ing_sessions > 0 { total_ing_ms as f64 / total_ing_sessions as f64 } else { 0.0 },
        total_ing_episodic + total_ing_profile,
        total_ing_episodic,
        total_ing_profile,
        total_ing_errors,
    );
    println!("\nPer-Category QA Accuracy:");
    let cat_names = [
        (1, "Multi-hop"),
        (2, "Temporal"),
        (3, "Open-domain"),
        (4, "Single-hop"),
    ];
    for (c, name) in cat_names {
        if let Some(&(n, b, d, h)) = cat_stats.get(&c) {
            if cli.embed_url.is_some() {
                println!("  Cat {c} ({name:<11}): BM25={b}/{n} | Dense={d}/{n} | Haro={h}/{n}");
            } else {
                println!("  Cat {c} ({name:<11}): BM25={b}/{n} | Dense=N/A | Haro={h}/{n}");
            }
        }
    }
    if let Some(dump_path) = export_path {
        if let Some(parent) = dump_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(dump_path, serde_json::to_string_pretty(&dumped_rows)?)?;
        println!(
            "\nSaved {} LoCoMo retrieved context rows to {}",
            dumped_rows.len(),
            dump_path.display()
        );
    }
    Ok(())
}
// =========================================================================
async fn run_longmemeval(
    cli: &Cli,
    file: &PathBuf,
    per_category: usize,
    abstention_limit: usize,
    backend: Arc<dyn LlmBackend>,
    judge: Arc<dyn LlmBackend>,
) -> Result<()> {
    let concurrency = cli.concurrency.max(1);
    println!("Loading LongMemEval-S dataset from {} ...", file.display());
    let raw_text = std::fs::read_to_string(file).with_context(|| {
        format!(
            "Cannot read LongMemEval-S dataset `{}`. Download it first (see README.md).",
            file.display()
        )
    })?;
    let raw: Vec<Value> = serde_json::from_str(&raw_text)
        .with_context(|| format!("Invalid JSON in LongMemEval-S dataset `{}`", file.display()))?;
    println!("==============================================================================");
    println!("  OFFICIAL BENCHMARK 2: LongMemEval-S (ICLR 2025) — Haro vs BM25 vs Dense RAG");
    println!(
        "  Loaded {} items; evaluating {} per category across all 6 official categories + {} abstention (*_abs)",
        raw.len(),
        per_category,
        abstention_limit
    );
    println!("  Model  : {} | Judge: {} | RAG Top-K={}", backend.model_id(), judge.model_id(), cli.top_k);
    println!("==============================================================================\n");

    // Pick stratified non-abstention items across all 6 official question types, PLUS up to
    // `abstention_limit` `*_abs` items so one single reproducible command covers both!
    let mut picked: Vec<Value> = Vec::new();
    let mut counts: HashMap<String, usize> = HashMap::new();
    let mut abs_picked: Vec<Value> = Vec::new();
    for item in raw {
        let is_abs = item["question_id"]
            .as_str()
            .is_some_and(|id| id.ends_with("_abs"));
        if is_abs {
            if abs_picked.len() < abstention_limit {
                abs_picked.push(item);
            }
            continue;
        }
        let qtype = item["question_type"].as_str().unwrap_or("other").to_string();
        let c = counts.entry(qtype).or_insert(0);
        if *c < per_category {
            *c += 1;
            picked.push(item);
        }
    }
    picked.extend(abs_picked);

    let mut total_q = 0usize;
    let mut recall_denom = 0usize;
    let mut bm25_rec_all = 0usize;
    let mut bm25_qa_ok = 0usize;
    let mut dense_rec_all = 0usize;
    let mut dense_qa_ok = 0usize;
    let mut haro_rec_topk = 0usize;
    let mut haro_rec_all = 0usize;
    let mut haro_qa_ok = 0usize;
    let mut haro_prompt_toks = 0usize;
    let mut haro_cached_toks = 0usize;
    let mut bm25_ctx_toks = 0usize;
    let mut dense_ctx_toks = 0usize;
    let mut haro_ctx_toks = 0usize;
    let mut bm25_sessions_ret = 0usize;
    let mut dense_sessions_ret = 0usize;
    let mut haro_sessions_ret = 0usize;
    let mut haro_llm_calls = 0usize;
    let mut bm25_lat_ms: Vec<u64> = Vec::new();
    let mut dense_lat_ms: Vec<u64> = Vec::new();
    let mut haro_lat_ms: Vec<u64> = Vec::new();
    let mut dense_ok_recalls = 0usize;
    let mut haro_ok_recalls = 0usize;
    let mut haro_recall_errors = 0usize;
    let mut total_ing_sessions = 0usize;
    let mut total_ing_ms = 0u64;
    let mut total_ing_episodic = 0usize;
    let mut total_ing_profile = 0usize;
    let mut total_ing_errors = 0usize;
    let mut abs_stats: (usize, usize, usize, usize) = (0, 0, 0, 0); // (n, bm25_ok, dense_ok, haro_ok)
    let mut type_stats: HashMap<String, (usize, usize, usize, usize)> = HashMap::new();

    for (qi, item) in picked.iter().enumerate() {
        total_q += 1;
        let qtype = item["question_type"].as_str().unwrap_or("unknown");
        let is_abstention = item["question_id"]
            .as_str()
            .is_some_and(|id| id.ends_with("_abs"));
        let judge_qtype = if is_abstention { "abstention" } else { qtype };
        let qdate = item["question_date"].as_str().unwrap_or("");
        let question = item["question"].as_str().unwrap_or("");
        let gold_answer = match &item["answer"] {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        let gold_sids: HashSet<String> = item["answer_session_ids"]
            .as_array()
            .map(|a| a.iter().filter_map(|v| v.as_str().map(|s| s.to_string())).collect())
            .unwrap_or_default();

        let h_sessions = item["haystack_sessions"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("missing `haystack_sessions` in item {qi}"))?;
        let h_dates = item["haystack_dates"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("missing `haystack_dates` in item {qi}"))?;
        let h_sids = item["haystack_session_ids"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("missing `haystack_session_ids` in item {qi}"))?;

        let mut docs = Vec::with_capacity(h_sessions.len());
        let mut session_reqs: Vec<RememberRequest> = Vec::with_capacity(h_sessions.len());
        for (i, sess) in h_sessions.iter().enumerate() {
            let sid = h_sids
                .get(i)
                .and_then(Value::as_str)
                .unwrap_or("s")
                .to_string();
            let dt = h_dates
                .get(i)
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let turns_json = sess.as_array().map(|a| a.as_slice()).unwrap_or(&[]);
            // Fair baseline docs: identical untruncated user + assistant turns for BM25 and Dense RAG
            let text = format_session_verbatim(&dt, &sid, turns_json);
            docs.push(SessionDoc {
                session_key: sid.clone(),
                memory_id: (i + 1) as i64,
                text,
            });

            // Structured turns for Haro's unified `remember` API
            let turns: Vec<SessionTurn> = turns_json
                .iter()
                .map(|t| SessionTurn {
                    role: t["role"].as_str().unwrap_or("user").to_string(),
                    content: t["content"].as_str().unwrap_or("").to_string(),
                })
                .collect();
            session_reqs.push(RememberRequest {
                turns,
                session_time: if dt.is_empty() { None } else { Some(dt) },
                source_id: Some(sid),
                max_memories: Some(5),
            });
        }

        let cfg = HaroConfig {
            namespace: format!("lme_{qi}"),
            model_version: backend.model_id().to_string(),
            comparison_context_window: 65_536,
            summary_block_token_limit: 3200,
            latency_token_budget: 12_000,
            cost_token_budget: 12_000,
            main_model_injection_budget: 16_000,
            enable_conflict_resolution: true,
            enable_multihop_recall: true,
            parallel_profile_scan: !is_local_loopback(&cli.base_url),
            fallback_mode: TraversalMode::FullRecall { timeout_ms: None },
            ..Default::default()
        };
        let engine = Arc::new(HaroEngine::in_memory(
            cfg,
            backend.clone(),
            backend.clone(),
        )?);

        // Atomic session ingestion using production `engine.remember()`
        let t_ing = Instant::now();
        let sem = Arc::new(Semaphore::new(concurrency));
        let mut handles = Vec::new();
        for req in session_reqs {
            let eng = engine.clone();
            let permit = sem.clone().acquire_owned().await?;
            handles.push(tokio::spawn(async move {
                let res = eng.remember(&req).await;
                drop(permit);
                res
            }));
        }
        let mut total_atomic = 0usize;
        let mut q_episodic = 0usize;
        let mut q_profile = 0usize;
        let mut q_superseded = 0usize;
        let mut q_forgotten = 0usize;
        let mut q_skipped = 0usize;
        let mut ing_errors = 0usize;
        for h in handles {
            match h.await {
                Ok(Ok(r)) => {
                    total_atomic += r.extracted_count;
                    q_superseded += r.superseded_ids.len();
                    q_forgotten += r.forgotten_ids.len();
                    q_skipped += r.skipped_duplicates;
                    for m in &r.memories {
                        match m.memory.memory_kind {
                            MemoryKind::Profile => q_profile += 1,
                            MemoryKind::Episodic => q_episodic += 1,
                        }
                    }
                }
                Ok(Err(e)) => {
                    ing_errors += 1;
                    if ing_errors <= 2 {
                        eprintln!("    [warn remember err: {e}]");
                    }
                }
                Err(e) => {
                    ing_errors += 1;
                    eprintln!("    [warn join err: {e}]");
                }
            }
        }
        let ing_elapsed_ms = t_ing.elapsed().as_millis() as u64;
        total_ing_sessions += docs.len();
        total_ing_ms += ing_elapsed_ms;
        total_ing_episodic += q_episodic;
        total_ing_profile += q_profile;
        total_ing_errors += ing_errors;
        let st = engine.stats()?;
        eprintln!(
            "  [Q{:02} ingested {} sessions -> {} atomic memories (episodic={}, profile={}, active={}, tombstoned={}, superseded={}, forgotten={}, skipped={}, errors={}) in {:.1}s]",
            total_q,
            docs.len(),
            total_atomic,
            q_episodic,
            q_profile,
            st.active_memories,
            st.tombstoned_memories,
            q_superseded,
            q_forgotten,
            q_skipped,
            ing_errors,
            ing_elapsed_ms as f64 / 1000.0
        );

        let q_with_date = format!("(Current date: {qdate}) {question}");

        let has_gold_recall = !is_abstention && !gold_sids.is_empty();
        if has_gold_recall {
            recall_denom += 1;
        }
        // 1) BM25 Top-K (use clean raw question for retrieval; date-anchored question for answering)
        let bm25 = Bm25::build(docs.clone());
        let t_b = Instant::now();
        let b_docs = bm25.search(question, cli.top_k);
        bm25_lat_ms.push(t_b.elapsed().as_millis() as u64);
        let b_keys: HashSet<String> = b_docs.iter().map(|d| d.session_key.clone()).collect();
        bm25_sessions_ret += b_keys.len();
        let (_, b_all) = eval_session_recall(&b_keys, &gold_sids);
        if has_gold_recall && b_all {
            bm25_rec_all += 1;
        }
        let b_ctx = b_docs.iter().map(|d| d.text.as_str()).collect::<Vec<_>>().join("\n---\n");
        bm25_ctx_toks += estimate_tokens(&truncate_ctx(&b_ctx, cli.answer_ctx_chars));
        let (_, b_ok) = answer_and_judge_typed(
            &judge,
            judge_qtype,
            &q_with_date,
            &gold_answer,
            &b_ctx,
            cli.answer_ctx_chars,
        )
        .await;
        if b_ok { bm25_qa_ok += 1; }

        // 2) Dense Vector RAG Top-K (multi-chunk over 100% of untruncated sessions, clean raw question)
        let (d_all, d_ok) = if let Some(ref eu) = cli.embed_url {
            match DenseRag::build(
                eu,
                cli.embed_api_key.as_deref(),
                &cli.embed_model,
                docs.clone(),
            )
            .await
            {
                Ok(dr) => {
                    let t_d = Instant::now();
                    match dr.search(question, cli.top_k).await {
                        Ok(d_docs) => {
                            dense_ok_recalls += 1;
                            dense_lat_ms.push(t_d.elapsed().as_millis() as u64);
                            let d_keys: HashSet<String> =
                                d_docs.iter().map(|d| d.session_key.clone()).collect();
                            dense_sessions_ret += d_keys.len();
                            let (_, da) = eval_session_recall(&d_keys, &gold_sids);
                            if has_gold_recall && da {
                                dense_rec_all += 1;
                            }
                            let d_ctx = d_docs
                                .iter()
                                .map(|d| d.text.as_str())
                                .collect::<Vec<_>>()
                                .join("\n---\n");
                            dense_ctx_toks += estimate_tokens(&truncate_ctx(&d_ctx, cli.answer_ctx_chars));
                            let (_, dok) = answer_and_judge_typed(
                                &judge,
                                judge_qtype,
                                &q_with_date,
                                &gold_answer,
                                &d_ctx,
                                cli.answer_ctx_chars,
                            )
                            .await;
                            if dok {
                                dense_qa_ok += 1;
                            }
                            (da, dok)
                        }
                        Err(e) => {
                            eprintln!("    [warn Dense RAG search err: {e}]");
                            (false, false)
                        }
                    }
                }
                Err(e) => {
                    eprintln!("    [warn Dense RAG build err: {e}]");
                    (false, false)
                }
            }
        } else {
            (false, false)
        };

        // 3) Haro (with dual-stream `remember` + conflict resolution + Channel B + multi-hop recall)
        let (h_all, h_ok, h_route) = match engine.recall(&q_with_date).await {
            Ok(h_res) => {
                haro_ok_recalls += 1;
                haro_prompt_toks += h_res.trace.total_prompt_tokens;
                haro_cached_toks += h_res.trace.total_cached_tokens;
                haro_llm_calls += h_res.trace.llm_calls;
                haro_lat_ms.push(h_res.trace.latency_ms);
                let h_keys: HashSet<String> = h_res
                    .memories
                    .iter()
                    .filter_map(|m| m.source_id.clone())
                    .collect();
                let h_topk_keys = top_k_unique_sessions(&h_res.memories, cli.top_k);
                haro_sessions_ret += h_keys.len();
                let (_, htk) = eval_session_recall(&h_topk_keys, &gold_sids);
                let (_, ha) = eval_session_recall(&h_keys, &gold_sids);
                if has_gold_recall {
                    if htk {
                        haro_rec_topk += 1;
                    }
                    if ha {
                        haro_rec_all += 1;
                    }
                }
                let h_ctx = h_res.format_for_llm();
                haro_ctx_toks += estimate_tokens(&truncate_ctx(&h_ctx, cli.answer_ctx_chars));
                let (pred_ans, hok) = answer_and_judge_typed(
                    &judge,
                    judge_qtype,
                    &q_with_date,
                    &gold_answer,
                    &h_ctx,
                    cli.answer_ctx_chars,
                )
                .await;
                if hok {
                    haro_qa_ok += 1;
                }
                if std::env::var("HARO_EVAL_DEBUG_MISS").as_deref() == Ok("1") && (!ha || !hok) {
                    eprintln!("    [DEBUG Q{:02}] route={:?} fallback={:?} cands={} kws={:?}", total_q, h_res.trace.route, h_res.trace.fallback_reason, h_res.trace.candidate_count, h_res.trace.selected_keywords);
                    eprintln!("    [DEBUG Q{:02}] gold_sids={:?} | recalled_sids={:?}", total_q, gold_sids, h_keys);
                    eprintln!("    [DEBUG Q{:02}] gold_ans={:?} | pred_ans={:?}", total_q, gold_answer, pred_ans);
                    if let Ok(all_active) = engine.list_memories(500, 0) {
                        for m in all_active {
                            if m.source_id.as_deref().is_some_and(|s| gold_sids.contains(s)) {
                                let in_rec = h_res.memories.iter().any(|rm| rm.memory_id == m.id);
                                eprintln!(
                                    "      [ACTIVE GOLD in_rec={in_rec}] #{} kind={} sid={:?} time={:?} | sum={} | kws={:?}",
                                    m.id,
                                    m.memory_kind.as_str(),
                                    m.source_id,
                                    m.event_time,
                                    m.summary_content,
                                    m.keywords
                                );
                            }
                        }
                    }
                }
                (ha, hok, h_res.trace.route)
            }
            Err(e) => {
                haro_recall_errors += 1;
                eprintln!("    [warn Haro recall err: {e}]");
                (false, false, None)
            }
        };

        // Track non-abstention items under their official 6-type buckets, and abstention items
        // strictly under `abs_stats` so per-category scores are cleanly separated!
        if is_abstention {
            abs_stats.0 += 1;
            if b_ok { abs_stats.1 += 1; }
            if d_ok { abs_stats.2 += 1; }
            if h_ok { abs_stats.3 += 1; }
        } else {
            let entry = type_stats.entry(qtype.to_string()).or_insert((0, 0, 0, 0));
            entry.0 += 1;
            if b_ok { entry.1 += 1; }
            if d_ok { entry.2 += 1; }
            if h_ok { entry.3 += 1; }
        }

        let dense_col = if cli.embed_url.is_some() {
            format!(
                "Dense(rec={},qa={})",
                if d_all { "Y" } else { "N" },
                if d_ok { "Y" } else { "N" }
            )
        } else {
            "Dense=N/A".to_string()
        };
        println!(
            "  [{:02}/{} | {:<25} | {} sess -> {} mem] BM25(rec={},qa={}) | {dense_col} | Haro(rec={},qa={}, route={:?}) | Q: {}",
            total_q,
            picked.len(),
            qtype,
            docs.len(),
            total_atomic,
            if b_all { "Y" } else { "N" },
            if b_ok { "Y" } else { "N" },
            if h_all { "Y" } else { "N" },
            if h_ok { "Y" } else { "N" },
            h_route,
            question.chars().take(42).collect::<String>()
        );
    }

    println!("\n==============================================================================");
    println!("  LongMemEval-S SUMMARY ({total_q} Questions; recall denom={recall_denom} non-abstention)");
    println!("==============================================================================");
    println!("| System | Evidence Recall@{} | Evidence Recall (All) | End-to-End QA Accuracy |", cli.top_k);
    println!("| :--- | :---: | :---: | :---: |");
    println!(
        "| BM25 RAG (Top-{}) | {bm25_rec_all}/{recall_denom} ({:.1}%) | {bm25_rec_all}/{recall_denom} ({:.1}%) | {bm25_qa_ok}/{total_q} ({:.1}%) |",
        cli.top_k,
        bm25_rec_all as f64 / recall_denom.max(1) as f64 * 100.0,
        bm25_rec_all as f64 / recall_denom.max(1) as f64 * 100.0,
        bm25_qa_ok as f64 / total_q.max(1) as f64 * 100.0
    );
    if cli.embed_url.is_some() {
        println!(
            "| Dense Vector RAG ({}, Top-{}) | {dense_rec_all}/{recall_denom} ({:.1}%) | {dense_rec_all}/{recall_denom} ({:.1}%) | {dense_qa_ok}/{total_q} ({:.1}%) |",
            cli.embed_model,
            cli.top_k,
            dense_rec_all as f64 / recall_denom.max(1) as f64 * 100.0,
            dense_rec_all as f64 / recall_denom.max(1) as f64 * 100.0,
            dense_qa_ok as f64 / total_q.max(1) as f64 * 100.0
        );
    }
    println!(
        "| **Haro (`haro-mem`)** | **{haro_rec_topk}/{recall_denom} ({:.1}%)** | **{haro_rec_all}/{recall_denom} ({:.1}%)** | **{haro_qa_ok}/{total_q} ({:.1}%)** |",
        haro_rec_topk as f64 / recall_denom.max(1) as f64 * 100.0,
        haro_rec_all as f64 / recall_denom.max(1) as f64 * 100.0,
        haro_qa_ok as f64 / total_q.max(1) as f64 * 100.0
    );
    println!(
        "  Haro recall tokens: cached={haro_cached_toks} / prompt={haro_prompt_toks} ({:.1}%)",
        if haro_prompt_toks > 0 { haro_cached_toks as f64 / haro_prompt_toks as f64 * 100.0 } else { 0.0 }
    );
    println!("\nFairness & Cost Telemetry:");
    println!(
        "  BM25  : AvgCtxTok={:.0} | AvgSessions={:.2} | AvgLat={:.1}ms | P95Lat={}ms",
        avg_usize(bm25_ctx_toks, total_q),
        avg_usize(bm25_sessions_ret, total_q),
        avg_u64(&bm25_lat_ms),
        p95_u64(&bm25_lat_ms),
    );
    if cli.embed_url.is_some() {
        println!(
            "  Dense : AvgCtxTok={:.0} | AvgSessions={:.2} | AvgLat={:.1}ms | P95Lat={}ms",
            avg_usize(dense_ctx_toks, dense_ok_recalls),
            avg_usize(dense_sessions_ret, dense_ok_recalls),
            avg_u64(&dense_lat_ms),
            p95_u64(&dense_lat_ms),
        );
    }
    println!(
        "  Haro  : AvgCtxTok={:.0} | AvgSessions={:.2} | AvgLLMCalls={:.2} | AvgLat={:.1}ms | P95Lat={}ms | RecallErrors={}",
        avg_usize(haro_ctx_toks, haro_ok_recalls),
        avg_usize(haro_sessions_ret, haro_ok_recalls),
        avg_usize(haro_llm_calls, haro_ok_recalls),
        avg_u64(&haro_lat_ms),
        p95_u64(&haro_lat_ms),
        haro_recall_errors,
    );
    println!(
        "  Haro Ingestion: {} sessions | AvgIngTime/Session={:.0}ms | Extracted={} (episodic={}, profile={}) | IngErrors={}",
        total_ing_sessions,
        if total_ing_sessions > 0 { total_ing_ms as f64 / total_ing_sessions as f64 } else { 0.0 },
        total_ing_episodic + total_ing_profile,
        total_ing_episodic,
        total_ing_profile,
        total_ing_errors,
    );
    println!("\nPer-Type QA Accuracy:");
    let mut keys: Vec<_> = type_stats.keys().cloned().collect();
    keys.sort();
    for k in keys {
        let (n, b, d, h) = type_stats[&k];
        if cli.embed_url.is_some() {
            println!("  {:<26}: BM25={b}/{n} | Dense={d}/{n} | Haro={h}/{n}", k);
        } else {
            println!("  {:<26}: BM25={b}/{n} | Dense=N/A | Haro={h}/{n}", k);
        }
    }
    let (an, ab, ad, ah) = abs_stats;
    if an > 0 {
        if cli.embed_url.is_some() {
            println!("  {:<26}: BM25={ab}/{an} | Dense={ad}/{an} | Haro={ah}/{an}", "abstention (*_abs subset)");
        } else {
            println!("  {:<26}: BM25={ab}/{an} | Dense=N/A | Haro={ah}/{an}", "abstention (*_abs subset)");
        }
    } else {
        println!("  {:<26}: (0 *_abs items in current stratified slice)", "abstention (*_abs subset)");
    }

    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let mut mem_backend = OpenAiCompatBackend::new(&cli.base_url, &cli.model)
        .with_disable_thinking(cli.disable_thinking);
    let judge_id = cli.judge_model.as_deref().unwrap_or(&cli.model);
    let mut judge_backend =
        OpenAiCompatBackend::new(&cli.base_url, judge_id).with_disable_thinking(!cli.judge_thinking);
    if let Some(ref key) = cli.api_key {
        mem_backend = mem_backend.with_api_key(key);
        judge_backend = judge_backend.with_api_key(key);
    }
    let backend: Arc<dyn LlmBackend> = Arc::new(mem_backend);
    let judge: Arc<dyn LlmBackend> = Arc::new(judge_backend);

    match &cli.cmd {
        BenchCmd::Locomo {
            file,
            convs,
            per_category,
            dump_contexts,
            save_contexts,
        } => {
            run_locomo(
                &cli,
                file,
                *convs,
                *per_category,
                dump_contexts.as_ref(),
                save_contexts.as_ref(),
                backend,
                judge,
            )
            .await
        }
        BenchCmd::Longmemeval {
            file,
            per_category,
            abstention,
        } => {
            run_longmemeval(&cli, file, *per_category, *abstention, backend, judge).await
        }
    }
}
