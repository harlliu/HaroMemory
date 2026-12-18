use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use clap::Parser;
use haro_mem_core::{CompletionRequest, HaroConfig, HaroEngine, LlmBackend, TraversalMode};
use haro_mem_mcp::OpenAiCompatBackend;
use serde_json::{json, Value};

#[derive(Parser)]
#[command(
    about = "Head-to-head Benchmark: HaroMemory (haro-mem) vs BM25 RAG vs Dense Vector RAG vs Uncached LLM Scan"
)]
struct Args {
    /// OpenAI-compatible LLM endpoint (llama-server / vLLM / SGLang / OpenAI / DeepSeek / oMLX)
    #[arg(long, env = "HARO_BASE_URL", default_value = "http://127.0.0.1:8000/v1")]
    base_url: String,

    /// Optional Bearer API key for the LLM endpoint
    #[arg(long, env = "HARO_API_KEY")]
    api_key: Option<String>,

    /// Comparison LLM model ID
    #[arg(long, env = "HARO_COMPARE_MODEL", default_value = "gpt-4o-mini")]
    model: String,

    /// Whether to pass `chat_template_kwargs: {enable_thinking: false}` (auto-disabled if unsupported)
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    disable_thinking: bool,

    /// Optional OpenAI-compatible /v1/embeddings endpoint for Dense Vector RAG baseline
    #[arg(long)]
    embed_url: Option<String>,

    /// Optional Bearer API key for the embeddings endpoint
    #[arg(long)]
    embed_api_key: Option<String>,

    /// Embedding model name (passed to /v1/embeddings)
    #[arg(long, default_value = "BAAI/bge-small-en-v1.5")]
    embed_model: String,

    /// Number of background distractor memories
    #[arg(long, default_value_t = 120)]
    corpus_size: usize,

    /// Top-K for BM25 and Dense Vector RAG baselines
    #[arg(long, default_value_t = 3)]
    rag_top_k: usize,
}

#[derive(Clone)]
struct Doc {
    id: i64,
    text: String,
    summary: String,
    active: bool,
}

// =========================================================================
// Baseline 1: Pure-Rust BM25 Lexical RAG (supports English words + CJK bigrams)
// =========================================================================
struct Bm25Index {
    docs: Vec<Doc>,
    doc_tf: Vec<HashMap<String, usize>>,
    doc_len: Vec<usize>,
    avg_dl: f64,
    df: HashMap<String, usize>,
}

impl Bm25Index {
    fn tokenize(s: &str) -> Vec<String> {
        let mut tokens = Vec::new();
        let mut word = String::new();
        let mut cjk_run: Vec<char> = Vec::new();

        let flush_word = |w: &mut String, out: &mut Vec<String>| {
            if !w.is_empty() {
                out.push(w.to_lowercase());
                w.clear();
            }
        };
        let flush_cjk = |run: &mut Vec<char>, out: &mut Vec<String>| {
            if !run.is_empty() {
                for &c in run.iter() {
                    out.push(c.to_string());
                }
                for pair in run.windows(2) {
                    out.push(format!("{}{}", pair[0], pair[1]));
                }
                run.clear();
            }
        };

        for ch in s.chars() {
            let cp = ch as u32;
            if (0x4E00..=0x9FFF).contains(&cp) {
                flush_word(&mut word, &mut tokens);
                cjk_run.push(ch);
            } else if ch.is_alphanumeric() || ch == '_' {
                flush_cjk(&mut cjk_run, &mut tokens);
                word.push(ch);
            } else {
                flush_word(&mut word, &mut tokens);
                flush_cjk(&mut cjk_run, &mut tokens);
            }
        }
        flush_word(&mut word, &mut tokens);
        flush_cjk(&mut cjk_run, &mut tokens);
        tokens
    }

    fn build(docs: Vec<Doc>) -> Self {
        let mut doc_tf = Vec::with_capacity(docs.len());
        let mut doc_len = Vec::with_capacity(docs.len());
        let mut df: HashMap<String, usize> = HashMap::new();
        let mut total_len = 0usize;

        for d in &docs {
            let toks = Self::tokenize(&d.text);
            total_len += toks.len();
            doc_len.push(toks.len());
            let mut tf: HashMap<String, usize> = HashMap::new();
            for t in toks {
                *tf.entry(t).or_insert(0) += 1;
            }
            for k in tf.keys() {
                *df.entry(k.clone()).or_insert(0) += 1;
            }
            doc_tf.push(tf);
        }
        let avg_dl = if docs.is_empty() {
            1.0
        } else {
            total_len as f64 / docs.len() as f64
        };
        Self {
            docs,
            doc_tf,
            doc_len,
            avg_dl,
            df,
        }
    }

    fn search(&self, query: &str, top_k: usize) -> (Vec<i64>, u64) {
        let started = Instant::now();
        let q_toks: HashSet<String> = Self::tokenize(query).into_iter().collect();
        let n = self.docs.len() as f64;
        let k1 = 1.5;
        let b = 0.75;

        let mut scored: Vec<(i64, f64)> = Vec::new();
        for (i, d) in self.docs.iter().enumerate() {
            if !d.active {
                continue;
            }
            let dl = self.doc_len[i] as f64;
            let mut score = 0.0;
            for qt in &q_toks {
                if let Some(&tf) = self.doc_tf[i].get(qt) {
                    let df = *self.df.get(qt).unwrap_or(&0) as f64;
                    let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();
                    let tf_f = tf as f64;
                    score += idf * (tf_f * (k1 + 1.0)) / (tf_f + k1 * (1.0 - b + b * dl / self.avg_dl));
                }
            }
            if score > 0.0 {
                scored.push((d.id, score));
            }
        }
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let ids = scored.into_iter().take(top_k).map(|(id, _)| id).collect();
        (ids, started.elapsed().as_micros() as u64)
    }
}

// =========================================================================
// Baseline 2: Real Neural Dense Vector Embedding RAG (Cosine Similarity)
// =========================================================================
struct DenseVectorIndex {
    client: reqwest::Client,
    embed_url: String,
    embed_api_key: Option<String>,
    model: String,
    docs: Vec<Doc>,
    vectors: Vec<Vec<f32>>,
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

impl DenseVectorIndex {
    async fn build(
        embed_url: String,
        embed_api_key: Option<String>,
        model: String,
        docs: Vec<Doc>,
    ) -> Result<(Self, u64)> {
        let started = Instant::now();
        let client = reqwest::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(15))
            .timeout(std::time::Duration::from_secs(120))
            .build()?;
        let url = format!("{}/embeddings", embed_url.trim_end_matches('/'));
        let mut vectors = Vec::with_capacity(docs.len());

        // Batch embed 32 docs at a time
        for chunk in docs.chunks(32) {
            let inputs: Vec<&str> = chunk.iter().map(|d| d.text.as_str()).collect();
            let mut req = client
                .post(&url)
                .json(&json!({ "model": model, "input": inputs }));
            if let Some(ref key) = embed_api_key.as_deref().filter(|k| !k.trim().is_empty()) {
                req = req.bearer_auth(key);
            }
            let resp: Value = req.send().await?.error_for_status()?.json().await?;
            let mut items = resp["data"]
                .as_array()
                .ok_or_else(|| anyhow::anyhow!("invalid embeddings response: {resp}"))?
                .clone();
            items.sort_by_key(|it| it["index"].as_u64().unwrap_or(0));
            for item in &items {
                let arr = item["embedding"]
                    .as_array()
                    .ok_or_else(|| anyhow::anyhow!("missing `embedding` array in response"))?;
                let vec_f32: Vec<f32> = arr
                    .iter()
                    .map(|v| v.as_f64().unwrap_or(0.0) as f32)
                    .collect();
                vectors.push(l2_normalize(vec_f32));
            }
        }
        if vectors.len() != docs.len() {
            anyhow::bail!(
                "embeddings count mismatch: got {} vectors for {} docs",
                vectors.len(),
                docs.len()
            );
        }

        let index_ms = started.elapsed().as_millis() as u64;
        Ok((
            Self {
                client,
                embed_url,
                embed_api_key,
                model,
                docs,
                vectors,
            },
            index_ms,
        ))
    }

    async fn search(&self, query: &str, top_k: usize) -> Result<(Vec<i64>, u64)> {
        let started = Instant::now();
        let url = format!("{}/embeddings", self.embed_url.trim_end_matches('/'));
        let mut req = self
            .client
            .post(&url)
            .json(&json!({ "model": self.model, "input": query }));
        if let Some(ref key) = self
            .embed_api_key
            .as_deref()
            .filter(|k| !k.trim().is_empty())
        {
            req = req.bearer_auth(key);
        }
        let resp: Value = req.send().await?.error_for_status()?.json().await?;
        let arr = resp["data"][0]["embedding"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("missing query embedding in response: {resp}"))?;
        let qv = l2_normalize(
            arr.iter()
                .map(|v| v.as_f64().unwrap_or(0.0) as f32)
                .collect(),
        );

        let mut scored: Vec<(i64, f32)> = Vec::new();
        for (i, d) in self.docs.iter().enumerate() {
            if !d.active {
                continue;
            }
            let dot: f32 = qv.iter().zip(&self.vectors[i]).map(|(a, b)| a * b).sum();
            scored.push((d.id, dot));
        }
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let ids = scored.into_iter().take(top_k).map(|(id, _)| id).collect();
        Ok((ids, started.elapsed().as_millis() as u64))
    }
}

// =========================================================================
// Baseline 3: Naive Uncached LLM Full-Summary Scan (Query placed BEFORE docs -> 0% prefix cache!)
// =========================================================================
async fn run_naive_uncached_scan(
    backend: &Arc<dyn LlmBackend>,
    docs: &[Doc],
    query: &str,
) -> Result<(Vec<i64>, usize, usize, u64)> {
    let started = Instant::now();
    // Deliberately put query in the prefix BEFORE summaries (classic unoptimized prompt!)
    let mut user_prompt = format!(
        "Find ALL relevant memory IDs for this query: {query}\nRespond ONLY JSON: {{\"ids\": [<int>, ...]}}\n\nSummaries:\n"
    );
    for d in docs {
        if d.active {
            user_prompt.push_str(&format!("[{}] {}\n", d.id, d.summary));
        }
    }
    let resp = backend
        .complete(CompletionRequest {
            system_prefix: "You are a memory retrieval assistant. Reply JSON only.".to_string(),
            user_suffix: user_prompt,
            prefix_cache_key: None,
            temperature: 0.0,
            max_tokens: 16384,
        })
        .await?;
    let latency = started.elapsed().as_millis() as u64;
    let mut ids = Vec::new();
    if let Ok(val) = haro_mem_core::backend::extract_json_object(&resp.text) {
        if let Some(arr) = val["ids"].as_array() {
            for v in arr {
                if let Some(id) = v.as_i64() {
                    ids.push(id);
                }
            }
        }
    }
    Ok((
        ids,
        resp.usage.prompt_tokens,
        resp.usage.cached_tokens,
        latency,
    ))
}

struct EvalCase {
    category: &'static str,
    query: &'static str,
    expected_id: i64,
    forbidden_id: Option<i64>,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let mut http_backend = OpenAiCompatBackend::new(&args.base_url, &args.model)
        .with_disable_thinking(args.disable_thinking);
    if let Some(ref key) = args.api_key {
        http_backend = http_backend.with_api_key(key);
    }
    let backend: Arc<dyn LlmBackend> = Arc::new(http_backend);

    println!("==============================================================================");
    println!("  Haro (haro-mem) vs BM25 RAG vs Dense Vector RAG vs Naive Uncached LLM Scan");
    println!("  LLM Endpoint : {} ({})", args.base_url, args.model);
    if let Some(ref eu) = args.embed_url {
        println!("  Embed Server : {} ({})", eu, args.embed_model);
    }
    println!("  Corpus Size  : {} distractors + gold multi-domain evaluation set", args.corpus_size);
    println!("==============================================================================\n");

    let cfg = HaroConfig {
        namespace: "rag_bench".to_string(),
        model_version: args.model.clone(),
        summary_block_token_limit: 900,
        latency_token_budget: 1400,
        cost_token_budget: 1400,
        fallback_mode: TraversalMode::FullRecall { timeout_ms: None },
        ..Default::default()
    };

    let engine = HaroEngine::in_memory(cfg, backend.clone(), backend.clone())?;
    let mut all_docs: Vec<Doc> = Vec::new();

    // 1. Seed realistic distractor corpus
    let domains = [
        ("Kubernetes", "HPA", "Networking", "Configured HPA target CPU 70% with 180s stabilization window for edge gateway pods."),
        ("Frontend", "React", "BundleSplit", "Cut initial JS bundle by 42% using lazy route chunks and icon tree-shaking."),
        ("Security", "OAuth2", "PKCE", "Migrated mobile OAuth2 login flow to Authorization Code + PKCE with rotating refresh tokens."),
        ("Analytics", "ClickHouse", "MatView", "Aggregated telemetry events in ClickHouse using SummingMergeTree materialized views."),
        ("DevOps", "GitHubActions", "Cache", "Enabled Rust sccache and Cargo registry caching in CI, cutting build time from 14m to 3m."),
        ("Finance", "InvoiceOCR", "VAT", "Built PDF invoice extraction pipeline validating VAT fields before ERP ingestion."),
        ("Audio", "Whisper", "CoreML", "Quantized Whisper small encoder to INT8 CoreML for offline voice note transcription on iPhone."),
        ("Travel", "Tokyo", "Flight", "Booked Haneda flight XX102 and reserved hotel near Shibuya Station for April."),
    ];

    for i in 0..args.corpus_size {
        let (d1, d2, d3, desc) = domains[i % domains.len()];
        let detail = format!("Record #{i}: {desc} Deployment checklist, p99<120ms alert thresholds, rollback plan.");
        let summary = format!("Note #{i} ({d1}/{d2}): {desc}");
        let res = engine.remember_structured(
            &detail,
            &summary,
            &[d1.to_string(), format!("{d2}_{}", i % 25), format!("{d3}_{}", i % 30)],
        )?;
        all_docs.push(Doc {
            id: res.memory.id,
            text: detail,
            summary,
            active: true,
        });
    }

    // 2. Seed gold evaluation memories across 5 hard real-world categories
    let mut add_gold = |detail: &str, summary: &str, kws: &[&str]| -> Result<i64> {
        let kv: Vec<String> = kws.iter().map(|s| s.to_string()).collect();
        let res = engine.remember_structured(detail, summary, &kv)?;
        all_docs.push(Doc {
            id: res.memory.id,
            text: detail.to_string(),
            summary: summary.to_string(),
            active: true,
        });
        Ok(res.memory.id)
    };

    // Gold 1: Exact tech fact
    let m_pg = add_gold(
        "Production Order Service incident: PostgreSQL connection pool exhausted at 20:00 peak load due to idle-in-transaction sessions. Fix: PgBouncer transaction pooling, default_pool_size=60, max_client_conn=2000, idle_in_transaction_session_timeout=15s.",
        "Fixed Order Service PostgreSQL pool exhaustion via PgBouncer transaction pooling (default_pool_size=60, idle timeout 15s).",
        &["PostgreSQL", "PgBouncer", "连接池耗尽", "OrderService"],
    )?;

    // Gold 2: Local inference server convention (Chinese, for 2.Exact-ZH)
    let m_local_gpu = add_gold(
        "本地 GPU 推理部署规范：量化模型权重统一存放在 /srv/models 目录并执行 SHA-256 完整性校验，使用 llama-server 在 8000 端口提供服务，并开启 INT8 Prefix KV Cache。",
        "本地 GPU 推理规范：模型存放在 /srv/models 并做 SHA-256 校验，llama-server 监听 8000 端口并开启 INT8 Prefix KV Cache。",
        &["本地GPU推理", "llama-server", "8000端口", "PrefixKVCache"],
    )?;

    // Gold 3: Indirect metaphor / cross-lingual scheduling rule (zero word overlap with "meeting/calendar/focus"!)
    let m_focus = add_gold(
        "Team deep-work scheduling rule: Never schedule design reviews before 11:00 AM because morning hours are reserved for uninterrupted compiler debugging; move async sync-ups to late afternoon after 15:30.",
        "Keep mornings before 11:00 AM free for compiler debugging; schedule design reviews after 15:30.",
        &["DeepWork", "MorningBlock", "CompilerDebugging"],
    )?;

    // Gold 4: Disambiguation among 8 RustOptimization notes (triggers adaptive granularity!)
    let mut m_sqlite_wal = 0;
    for j in 0..8 {
        let detail = if j == 4 {
            "Rust mobile storage optimization #4: Fixed iOS/Android SQLite write stalls during burst logging by switching PRAGMA journal_mode=WAL and synchronous=NORMAL, cutting p99 write latency from 48ms down to 1.8ms. ".to_string()
                + &"Detailed SQLite page cache flamegraph trace. ".repeat(18)
        } else {
            format!(
                "Rust micro-optimization note #{j}: SIMD slice scanning and jemalloc arena sizing benchmarks for desktop CLI. {}",
                "General CPU profiler output and iterator fusion trace. ".repeat(18)
            )
        };
        let summary = if j == 4 {
            "Rust #4: Solved mobile SQLite write stall using WAL mode + synchronous=NORMAL (p99 dropped 48ms -> 1.8ms).".to_string()
        } else {
            format!("Rust #{j}: Desktop CLI SIMD and allocator micro-benchmark note.")
        };
        let id = add_gold(&detail, &summary, &["RustOptimization", &format!("RustNote_{j}")])?;
        if j == 4 {
            m_sqlite_wal = id;
        }
    }

    // Gold 5: Cross-lingual CN memory queried in English (summary stays in Chinese for fair cross-lingual evaluation)
    let m_compliance = add_gold(
        "欧盟合规审计与数据本地化计划（2026年12月15日）：在 2027-12-15 欧洲区正式上线前，必须完成 GDPR 跨境传输评估，并将欧盟用户冷备日志迁移至法兰克福加密节点。",
        "欧盟上线合规计划：2027-12-15 前须完成 GDPR 跨境传输评估，并将欧盟冷备日志迁移至法兰克福加密节点。",
        &["欧盟合规", "GDPR", "法兰克福节点", "数据本地化"],
    )?;

    // Gold 6: Updated/Superseded fact consistency test!
    let m_port_old = add_gold(
        "Staging metrics gateway port (OLD 2024): telemetry collector listens on TCP port 8080.",
        "Old staging telemetry collector port was 8080.",
        &["TelemetryGateway", "StagingPort"],
    )?;
    // Forget old & append fresh truth!
    engine.forget(m_port_old)?;
    let m_port_new = add_gold(
        "Staging metrics gateway rotated in Q2 2026: telemetry collector moved to TLS TCP port 9443 (replaced legacy port 8080).",
        "Updated staging telemetry collector port is 9443 with TLS (replaced 8080).",
        &["TelemetryGateway", "StagingPort"],
    )?;
    drop(add_gold);
    if let Some(d) = all_docs.iter_mut().find(|d| d.id == m_port_old) {
        d.active = false;
    }

    // Build baselines
    let bm25 = Bm25Index::build(all_docs.clone());
    let dense = if let Some(ref eu) = args.embed_url {
        let (idx, ms) = DenseVectorIndex::build(
            eu.clone(),
            args.embed_api_key.clone(),
            args.embed_model.clone(),
            all_docs.clone(),
        )
        .await?;
        println!("Built Dense Vector Index ({} docs) in {} ms.\n", all_docs.len(), ms);
        Some(idx)
    } else {
        None
    };

    // 8 diverse benchmark queries
    let cases = vec![
        EvalCase {
            category: "1.Exact-EN",
            query: "How did we resolve PostgreSQL connection pool exhaustion in Order Service?",
            expected_id: m_pg,
            forbidden_id: None,
        },
        EvalCase {
            category: "2.Exact-ZH",
            query: "本地 GPU 部署推理服务时，模型校验路径和监听端口有什么规范？",
            expected_id: m_local_gpu,
            forbidden_id: None,
        },
        EvalCase {
            category: "3.CrossLang-ZH->EN",
            query: "明天早上九点半想约一次架构评审会议，这个时间段团队允许吗？",
            expected_id: m_focus,
            forbidden_id: None,
        },
        EvalCase {
            category: "4.CrossLang-EN->ZH",
            query: "What is the deadline and required data residency step before launching in Europe?",
            expected_id: m_compliance,
            forbidden_id: None,
        },
        EvalCase {
            category: "5.Indirect-Metaphor",
            query: "Checkout backend is running out of DB sockets at 8 PM because idle transactions never close.",
            expected_id: m_pg,
            forbidden_id: None,
        },
        EvalCase {
            category: "6.Indirect-NoOverlap",
            query: "When is the preferred time slot for holding a team review call without interrupting focused work?",
            expected_id: m_focus,
            forbidden_id: None,
        },
        EvalCase {
            category: "7.Disambig-8Noise",
            query: "在移动端 Rust 开发里，我们怎么把 SQLite 写入卡顿从 48ms 降下来的？",
            expected_id: m_sqlite_wal,
            forbidden_id: None,
        },
        EvalCase {
            category: "8.Update-Consistency",
            query: "Which TCP port does the staging telemetry collector currently listen on?",
            expected_id: m_port_new,
            forbidden_id: Some(m_port_old),
        },
    ];

    let mut bm25_hits = 0usize;
    let mut bm25_top1 = 0usize;
    let mut dense_hits = 0usize;
    let mut dense_top1 = 0usize;
    let mut dense_total_ms = 0u64;
    let mut naive_hits = 0usize;
    let mut naive_total_ms = 0u64;
    let mut naive_prompt = 0usize;
    let mut naive_cached = 0usize;
    let mut haro_hits = 0usize;
    let mut haro_top1 = 0usize;
    let mut haro_total_ms = 0u64;
    let mut haro_prompt = 0usize;
    let mut haro_cached = 0usize;

    for c in &cases {
        // 1) BM25
        let (b_ids, _b_us) = bm25.search(c.query, args.rag_top_k);
        let b_ok = b_ids.contains(&c.expected_id)
            && c.forbidden_id.is_none_or(|f| !b_ids.contains(&f));
        if b_ok {
            bm25_hits += 1;
        }
        if b_ids.first() == Some(&c.expected_id) {
            bm25_top1 += 1;
        }

        // 2) Dense Vector RAG
        let d_str = if let Some(ref d_idx) = dense {
            let (d_ids, d_ms) = d_idx.search(c.query, args.rag_top_k).await?;
            dense_total_ms += d_ms;
            let d_ok = d_ids.contains(&c.expected_id)
                && c.forbidden_id.is_none_or(|f| !d_ids.contains(&f));
            if d_ok {
                dense_hits += 1;
            }
            if d_ids.first() == Some(&c.expected_id) {
                dense_top1 += 1;
            }
            format!("{} ({:?}, {}ms)", if d_ok { "PASS" } else { "MISS" }, d_ids, d_ms)
        } else {
            "N/A".to_string()
        };

        // 3) Naive Uncached LLM Scan
        let (n_ids, n_p, n_c, n_ms) = run_naive_uncached_scan(&backend, &all_docs, c.query).await?;
        naive_total_ms += n_ms;
        naive_prompt += n_p;
        naive_cached += n_c;
        let n_ok = n_ids.contains(&c.expected_id)
            && c.forbidden_id.is_none_or(|f| !n_ids.contains(&f));
        if n_ok {
            naive_hits += 1;
        }

        // 4) Haro (haro-mem)
        let h_res = engine.recall(c.query).await?;
        let h_ids: Vec<i64> = h_res.memories.iter().map(|m| m.memory_id).collect();
        haro_total_ms += h_res.trace.latency_ms;
        haro_prompt += h_res.trace.total_prompt_tokens;
        haro_cached += h_res.trace.total_cached_tokens;
        let h_ok = h_ids.contains(&c.expected_id)
            && c.forbidden_id.is_none_or(|f| !h_ids.contains(&f));
        if h_ok {
            haro_hits += 1;
        }
        if h_ids.first() == Some(&c.expected_id) {
            haro_top1 += 1;
        }

        println!(
            "[{:<20}] expected=#{}\n  BM25@{}   : {} ({:?})\n  Dense@{}  : {}\n  NaiveLLM : {} ({:?}, {}ms, cache {}/{}={:.1}%)\n  Haro     : {} ({:?}, route={:?}, {}ms, cache {}/{}={:.1}%)\n",
            c.category,
            c.expected_id,
            args.rag_top_k,
            if b_ok { "PASS" } else { "MISS" },
            b_ids,
            args.rag_top_k,
            d_str,
            if n_ok { "PASS" } else { "MISS" },
            n_ids,
            n_ms,
            n_c,
            n_p,
            if n_p > 0 { n_c as f64 / n_p as f64 * 100.0 } else { 0.0 },
            if h_ok { "PASS" } else { "MISS" },
            h_ids,
            h_res.trace.route,
            h_res.trace.latency_ms,
            h_res.trace.total_cached_tokens,
            h_res.trace.total_prompt_tokens,
            h_res.trace.prefix_cache_hit_ratio() * 100.0,
        );
    }

    let nq = cases.len();
    println!("==============================================================================");
    println!("  SUMMARY TABLE ({nq} Queries over {} Memories)", all_docs.len());
    println!("==============================================================================");
    println!("| System | Recall | Top-1 Precision | Avg Latency | Prefix KV Cache Hit | Extra Infra |");
    println!("| :--- | :---: | :---: | :---: | :---: | :--- |");
    println!(
        "| BM25 Lexical RAG (Top-{}) | {bm25_hits}/{nq} ({:.0}%) | {bm25_top1}/{nq} ({:.0}%) | <1 ms | N/A | None |",
        args.rag_top_k,
        bm25_hits as f64 / nq as f64 * 100.0,
        bm25_top1 as f64 / nq as f64 * 100.0
    );
    if dense.is_some() {
        println!(
            "| Dense Vector RAG ({}, Top-{}) | {dense_hits}/{nq} ({:.0}%) | {dense_top1}/{nq} ({:.0}%) | {} ms | N/A | Embedding Model + Vector Index |",
            args.embed_model,
            args.rag_top_k,
            dense_hits as f64 / nq as f64 * 100.0,
            dense_top1 as f64 / nq as f64 * 100.0,
            dense_total_ms / nq as u64
        );
    }
    println!(
        "| Naive Uncached LLM Scan | {naive_hits}/{nq} ({:.0}%) | - | {} ms | {:.1}% ({}/{}) | None (Full Re-Prefill!) |",
        naive_hits as f64 / nq as f64 * 100.0,
        naive_total_ms / nq as u64,
        if naive_prompt > 0 { naive_cached as f64 / naive_prompt as f64 * 100.0 } else { 0.0 },
        naive_cached,
        naive_prompt
    );
    println!(
        "| **Haro (`haro-mem`)** | **{haro_hits}/{nq} ({:.0}%)** | **{haro_top1}/{nq} ({:.0}%)** | **{} ms** | **{:.1}% ({}/{})** | **Zero Vector DB (Single SQLite)** |",
        haro_hits as f64 / nq as f64 * 100.0,
        haro_top1 as f64 / nq as f64 * 100.0,
        haro_total_ms / nq as u64,
        if haro_prompt > 0 { haro_cached as f64 / haro_prompt as f64 * 100.0 } else { 0.0 },
        haro_cached,
        haro_prompt
    );

    Ok(())
}
