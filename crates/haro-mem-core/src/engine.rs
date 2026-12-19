use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Instant;

use serde::{Deserialize, Deserializer};

use crate::backend::{extract_json_object, CompletionRequest, LlmBackend};
use crate::config::{HaroConfig, ProfileScanPolicy};
use crate::error::{HaroError, Result};
use crate::fallback::{run_profile_block_scan, run_summary_fallback, ProfileScanResult};
use crate::prefix::{
    build_conflict_resolution_prompt_typed, build_keyword_selection_prompt,
    build_multihop_followup_prompt_with_keywords, build_session_extraction_prompt,
};
use crate::router::{cap_to_main_budget, record_usage, route_candidates};
use crate::storage::MemoryStore;
use crate::sync::OpLogSync;
use crate::tokenizer::estimate_tokens;
use crate::types::{
    normalize_subject, BlockKind, CompactionReport, EngineStats, FallbackReason, MemoryKind,
    MemoryRecord, MemoryStatus, PreparedMemory, QueryIntent, RecallResponse, RecallRoute,
    RecallTrace, RecalledMemory, RememberRequest, RememberResponse, ReturnedGranularity,
    SessionTurn, StoredMemory, SyncReport,
};

fn deserialize_null_default<'de, D, T>(deserializer: D) -> std::result::Result<T, D::Error>
where
    T: Default + Deserialize<'de>,
    D: Deserializer<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

fn deserialize_turn_indices<'de, D>(deserializer: D) -> std::result::Result<Vec<usize>, D::Error>
where
    D: Deserializer<'de>,
{
    let opt = Option::<Vec<serde_json::Value>>::deserialize(deserializer)?;
    let Some(vals) = opt else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(vals.len());
    for v in vals {
        if let Some(n) = v.as_u64() {
            if let Ok(u) = usize::try_from(n) {
                out.push(u);
            }
        } else if let Some(s) = v.as_str() {
            if let Ok(u) = s.trim().parse::<usize>() {
                out.push(u);
            }
        }
    }
    Ok(out)
}

fn deserialize_i64_vec<'de, D>(deserializer: D) -> std::result::Result<Vec<i64>, D::Error>
where
    D: Deserializer<'de>,
{
    let opt = Option::<Vec<serde_json::Value>>::deserialize(deserializer)?;
    let Some(vals) = opt else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(vals.len());
    for v in vals {
        if let Some(n) = v.as_i64() {
            out.push(n);
        } else if let Some(s) = v.as_str() {
            if let Ok(n) = s.trim().parse::<i64>() {
                out.push(n);
            }
        }
    }
    Ok(out)
}

fn deserialize_query_intent<'de, D>(deserializer: D) -> std::result::Result<QueryIntent, D::Error>
where
    D: Deserializer<'de>,
{
    let opt = Option::<String>::deserialize(deserializer)?;
    let Some(raw) = opt else {
        return Ok(QueryIntent::Factual);
    };
    Ok(QueryIntent::from_str(&raw))
}

#[derive(Debug, Deserialize)]
struct ProfileExtraction {
    #[serde(default)]
    subject: Option<String>,
    detail: String,
    summary: String,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    keywords: Vec<String>,
    #[serde(default, deserialize_with = "deserialize_turn_indices")]
    turn_indices: Vec<usize>,
}

#[derive(Debug, Deserialize)]
struct IngestionExtraction {
    detail: String,
    summary: String,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    keywords: Vec<String>,
    #[serde(default, deserialize_with = "deserialize_turn_indices")]
    turn_indices: Vec<usize>,
}

fn parse_session_extraction(
    val: serde_json::Value,
) -> (Vec<ProfileExtraction>, Vec<IngestionExtraction>) {
    if val.get("profiles").is_some() || val.get("memories").is_some() {
        let profiles = val
            .get("profiles")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|elem| serde_json::from_value::<ProfileExtraction>(elem.clone()).ok())
                    .collect()
            })
            .unwrap_or_default();
        let memories = val
            .get("memories")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|elem| {
                        serde_json::from_value::<IngestionExtraction>(elem.clone()).ok()
                    })
                    .collect()
            })
            .unwrap_or_default();
        return (profiles, memories);
    }
    if val.get("subject").is_some() {
        if let Ok(single_prof) = serde_json::from_value::<ProfileExtraction>(val.clone()) {
            return (vec![single_prof], Vec::new());
        }
    }
    if let Ok(single_mem) = serde_json::from_value::<IngestionExtraction>(val) {
        return (Vec::new(), vec![single_mem]);
    }
    (Vec::new(), Vec::new())
}

#[derive(Debug, Deserialize)]
struct KeywordSelectionResp {
    #[serde(default, deserialize_with = "deserialize_query_intent")]
    intent: QueryIntent,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    clue_axes: Vec<String>,
    #[serde(default, deserialize_with = "deserialize_i64_vec")]
    kw_ids: Vec<i64>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    keywords: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct ConflictDecision {
    idx: usize,
    action: String,
    #[serde(default, deserialize_with = "deserialize_i64_vec")]
    supersede_ids: Vec<i64>,
}

#[derive(Debug, Deserialize)]
struct ConflictResolutionResp {
    #[serde(default, deserialize_with = "deserialize_null_default")]
    decisions: Vec<ConflictDecision>,
}

#[derive(Debug, Deserialize)]
struct MultihopCheckResp {
    #[serde(default = "default_true_mh")]
    sufficient: bool,
    #[serde(default)]
    followup_query: Option<String>,
}

fn default_true_mh() -> bool {
    true
}

/// Zero-`unsafe`, zero-Tokio concurrent join of two futures (`Step 2A` and `Channel B`).
/// Fails fast when `f1` resolves to `Err(e)` by immediately dropping `f2`, while capturing
/// `f2`'s `Result<B>` so Channel B failures degrade gracefully without aborting recall.
struct Join2FailFast<F1, F2, A, B> {
    f1: Option<Pin<Box<F1>>>,
    f2: Option<Pin<Box<F2>>>,
    out1: Option<A>,
    out2: Option<Result<B>>,
}

impl<F1, F2, A, B> Join2FailFast<F1, F2, A, B>
where
    F1: Future<Output = Result<A>>,
    F2: Future<Output = Result<B>>,
    A: Unpin,
    B: Unpin,
{
    fn new(f1: F1, f2: F2) -> Self {
        Self {
            f1: Some(Box::pin(f1)),
            f2: Some(Box::pin(f2)),
            out1: None,
            out2: None,
        }
    }
}

impl<F1, F2, A, B> Future for Join2FailFast<F1, F2, A, B>
where
    F1: Future<Output = Result<A>>,
    F2: Future<Output = Result<B>>,
    A: Unpin,
    B: Unpin,
{
    type Output = Result<(A, Result<B>)>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        if let Some(f1) = this.f1.as_mut() {
            match f1.as_mut().poll(cx) {
                Poll::Ready(Ok(a)) => {
                    this.f1 = None;
                    this.out1 = Some(a);
                }
                Poll::Ready(Err(e)) => {
                    this.f1 = None;
                    this.f2 = None;
                    return Poll::Ready(Err(e));
                }
                Poll::Pending => {}
            }
        }
        if let Some(f2) = this.f2.as_mut() {
            if let Poll::Ready(res_b) = f2.as_mut().poll(cx) {
                this.f2 = None;
                this.out2 = Some(res_b);
            }
        }
        if this.out1.is_some() && this.out2.is_some() {
            Poll::Ready(Ok((this.out1.take().unwrap(), this.out2.take().unwrap())))
        } else {
            Poll::Pending
        }
    }
}

/// Top-level Haro hierarchical prefix-KV-cached memory engine.
///
/// Supports decoupling:
/// - `writer_backend`: LLM used for 3-layer extraction on write (can be main model or small model)
/// - `comparison_backend`: LLM used for prefix-KV-cached keyword selection, adaptive routing & fallback scan
///   (can reuse main model OR run on a dedicated fast long-context small model!)
pub struct HaroEngine {
    config: HaroConfig,
    store: MemoryStore,
    writer_backend: Arc<dyn LlmBackend>,
    comparison_backend: Arc<dyn LlmBackend>,
    sync: Option<OpLogSync>,
}

impl HaroEngine {
    pub fn open<P: AsRef<Path>>(
        db_path: P,
        config: HaroConfig,
        writer_backend: Arc<dyn LlmBackend>,
        comparison_backend: Arc<dyn LlmBackend>,
    ) -> Result<Self> {
        let store = MemoryStore::open(db_path)?;
        Self::init_with_store(store, config, writer_backend, comparison_backend)
    }

    pub fn in_memory(
        config: HaroConfig,
        writer_backend: Arc<dyn LlmBackend>,
        comparison_backend: Arc<dyn LlmBackend>,
    ) -> Result<Self> {
        let store = MemoryStore::open_in_memory()?;
        Self::init_with_store(store, config, writer_backend, comparison_backend)
    }

    fn init_with_store(
        store: MemoryStore,
        mut config: HaroConfig,
        writer_backend: Arc<dyn LlmBackend>,
        comparison_backend: Arc<dyn LlmBackend>,
    ) -> Result<Self> {
        if config.namespace.trim().is_empty() {
            return Err(HaroError::Config("namespace must not be empty".to_string()));
        }
        // Guard against zero block limits that would seal 1-entry blocks on every insert,
        // and clamp profile_block_token_limit so prefix_tokens + max_tokens never overflows context.
        config.keyword_block_token_limit = config.keyword_block_token_limit.max(16);
        config.summary_block_token_limit = config.summary_block_token_limit.max(16);
        let max_profile_limit = (config.dynamic_capacity_threshold() / 2).max(16);
        config.profile_block_token_limit = config
            .profile_block_token_limit
            .clamp(16, max_profile_limit);

        let limits = config.block_token_limits();
        let sync = match config
            .sync_dir
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(dir) => {
                let dev_id = match config
                    .device_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    Some(explicit) => explicit.to_string(),
                    None => store.get_or_create_device_id()?,
                };
                let op_sync = OpLogSync::open(dir, dev_id)?;
                // Initial pull + bootstrap export for any pre-existing local memories
                op_sync.sync_now(
                    &store,
                    &config.namespace,
                    &config.model_version,
                    limits,
                    true,
                )?;
                Some(op_sync)
            }
            None => None,
        };
        Ok(Self {
            config,
            store,
            writer_backend,
            comparison_backend,
            sync,
        })
    }

    pub fn config(&self) -> &HaroConfig {
        &self.config
    }

    /// Returns `true` when multi-device Op-Log synchronization is actively enabled.
    pub fn is_sync_enabled(&self) -> bool {
        self.sync.is_some()
    }

    /// Explicitly run bidirectional Op-Log synchronization (pull remote ops & export any unexported local ops).
    /// Safe no-op when `config.sync_dir` is `None`.
    pub fn sync(&self) -> Result<SyncReport> {
        let Some(ref op_sync) = self.sync else {
            return Ok(SyncReport::default());
        };
        op_sync.sync_now(
            &self.store,
            &self.config.namespace,
            &self.config.model_version,
            self.config.block_token_limits(),
            true,
        )
    }

    /// Lightweight pull of newly arrived remote Op-Log bytes before reads/writes.
    fn pull_remote_if_enabled(&self) {
        if let Some(ref op_sync) = self.sync {
            let _ = op_sync.sync_now(
                &self.store,
                &self.config.namespace,
                &self.config.model_version,
                self.config.block_token_limits(),
                false,
            );
        }
    }

    /// Primary LLM-backed ingestion API:
    /// Partitions a multi-turn conversation (or single raw text note via `RememberRequest::from_text`)
    /// into focused windows, extracts enduring `profiles` + atomic episodic `memories` in a single
    /// LLM pass per window with optional `session_time` date anchoring, and appends strictly to
    /// prefix tails without invalidating historical KV caches.
    pub async fn remember(&self, req: &RememberRequest) -> Result<RememberResponse> {
        self.remember_inner(req, &HashSet::new()).await
    }

    async fn remember_inner(
        &self,
        req: &RememberRequest,
        exclude_conflict_ids: &HashSet<i64>,
    ) -> Result<RememberResponse> {
        const MAX_PROFILES_PER_SESSION: usize = 3;

        self.pull_remote_if_enabled();
        let started = Instant::now();
        if req.turns.is_empty() {
            return Ok(RememberResponse {
                memories: Vec::new(),
                extracted_count: 0,
                total_new_keywords: 0,
                superseded_ids: Vec::new(),
                skipped_duplicates: 0,
                latency_ms: 0,
            });
        }

        let max_memories = req.max_memories.unwrap_or(8).max(1);
        let windows = partition_session_windows(&req.turns, 24_000, 20);
        let total_windows = windows.len();
        let (min_kw, max_kw) = self.config.keywords_per_memory;
        let max_out = self.config.max_output_tokens.max(512);
        let limits = self.config.block_token_limits();

        let mut stored: Vec<StoredMemory> = Vec::new();
        let mut episodic_stored = 0usize;
        let mut profile_stored = 0usize;
        let mut same_call_ids: HashSet<i64> = HashSet::new();
        let mut total_new_keywords = 0usize;
        let mut superseded_ids: Vec<i64> = Vec::new();
        let mut skipped_duplicates = 0usize;

        for (win_idx, window) in windows.into_iter().enumerate() {
            if episodic_stored >= max_memories {
                break;
            }
            let remaining = max_memories.saturating_sub(episodic_stored);
            let windows_left = total_windows.saturating_sub(win_idx).max(1);
            let per_window_cap = if windows_left == 1 {
                remaining
            } else {
                remaining.div_ceil(windows_left).clamp(1, 6)
            };

            let ref_kws = self.store.top_reference_keywords(
                &self.config.namespace,
                self.config.controlled_vocab_reference_limit,
            )?;

            let (sys, usr) = build_session_extraction_prompt(
                &window.text,
                req.session_time.as_deref(),
                &ref_kws,
                min_kw,
                max_kw,
                per_window_cap,
            );

            let resp = self
                .writer_backend
                .complete(CompletionRequest {
                    system_prefix: sys,
                    user_suffix: usr,
                    prefix_cache_key: None,
                    temperature: 0.1,
                    max_tokens: max_out,
                })
                .await?;

            let (profile_items, memory_items) = match extract_json_object(&resp.text) {
                Ok(val) => parse_session_extraction(val),
                Err(_) => (Vec::new(), Vec::new()),
            };

            let date_anchor = req
                .session_time
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty());

            // Count ALL valid items across both streams so single-blob guard protects against N× duplication
            let valid_items_in_window = profile_items
                .iter()
                .filter(|item| !item.detail.trim().is_empty() && !item.summary.trim().is_empty())
                .count()
                + memory_items
                    .iter()
                    .filter(|item| !item.detail.trim().is_empty() && !item.summary.trim().is_empty())
                    .count();

            let mut prepared: Vec<PreparedMemory> = Vec::new();
            let mut staged_profile_summary_tokens: Vec<HashSet<String>> = Vec::new();
            let mut staged_profiles = 0usize;
            let mut staged_episodics = 0usize;

            // 1) Stage enduring Profile memories (capped separately at 0..=3 per session)
            for item in profile_items {
                if profile_stored + staged_profiles >= MAX_PROFILES_PER_SESSION {
                    break;
                }
                let raw_detail = item.detail.trim();
                let raw_summary = item.summary.trim();
                if raw_detail.is_empty() || raw_summary.is_empty() {
                    continue;
                }
                let subject = normalize_subject(MemoryKind::Profile, item.subject.as_deref());
                let base_detail = prepend_date_anchor(raw_detail, date_anchor);
                let detail = attach_verbatim_turns(
                    &base_detail,
                    raw_detail.chars().count(),
                    &req.turns,
                    &item.turn_indices,
                    Some((window.start_turn, window.end_turn)),
                    valid_items_in_window,
                    true,
                );
                let summary = prepend_date_anchor(raw_summary, date_anchor);

                let mut kws: Vec<String> = item
                    .keywords
                    .into_iter()
                    .map(|k| k.trim().to_string())
                    .filter(|k| !k.is_empty())
                    .collect();
                if kws.is_empty() {
                    kws.push(
                        subject
                            .clone()
                            .or_else(|| req.source_id.clone())
                            .unwrap_or_else(|| "user_profile".to_string()),
                    );
                }

                let sum_toks = normalized_summary_tokens(raw_summary);
                if !sum_toks.is_empty() {
                    staged_profile_summary_tokens.push(sum_toks);
                }
                prepared.push(PreparedMemory {
                    memory_kind: MemoryKind::Profile,
                    subject,
                    detail,
                    summary,
                    keywords: kws,
                });
                staged_profiles += 1;
            }

            // 2) Stage Episodic memories (separate cap from profiles so episodic slots are never stolen)
            for item in memory_items {
                if episodic_stored + staged_episodics >= max_memories
                    || (windows_left > 1 && staged_episodics >= per_window_cap)
                {
                    break;
                }
                let raw_detail = item.detail.trim();
                let raw_summary = item.summary.trim();
                if raw_detail.is_empty() || raw_summary.is_empty() {
                    continue;
                }

                // Deterministic intra-window dedupe: drop episodic item duplicating a staged profile
                // (>= 85% normalized summary token overlap) when it attaches no assistant turns.
                let has_assistant_turn = attaches_assistant_turn(
                    &req.turns,
                    &item.turn_indices,
                    Some((window.start_turn, window.end_turn)),
                );
                if !has_assistant_turn && !staged_profile_summary_tokens.is_empty() {
                    let ep_toks = normalized_summary_tokens(raw_summary);
                    if !ep_toks.is_empty()
                        && staged_profile_summary_tokens
                            .iter()
                            .any(|pt| episodic_coverage_ratio(&ep_toks, pt) >= 0.85)
                    {
                        skipped_duplicates += 1;
                        continue;
                    }
                }

                let base_detail = prepend_date_anchor(raw_detail, date_anchor);
                // Ground Layer 1 (`detail_content`) with lossless verbatim source turns bounded to
                // this window's turn range, so assistant details survive without cross-window poisoning.
                let detail = attach_verbatim_turns(
                    &base_detail,
                    raw_detail.chars().count(),
                    &req.turns,
                    &item.turn_indices,
                    Some((window.start_turn, window.end_turn)),
                    valid_items_in_window,
                    false,
                );
                let summary = prepend_date_anchor(raw_summary, date_anchor);

                let mut kws: Vec<String> = item
                    .keywords
                    .into_iter()
                    .map(|k| k.trim().to_string())
                    .filter(|k| !k.is_empty())
                    .collect();
                if kws.is_empty() {
                    kws.push(
                        req.source_id
                            .clone()
                            .unwrap_or_else(|| "session_memory".to_string()),
                    );
                }
                prepared.push(PreparedMemory {
                    memory_kind: MemoryKind::Episodic,
                    subject: None,
                    detail,
                    summary,
                    keywords: kws,
                });
                staged_episodics += 1;
            }

            // Optional write-time batch conflict resolution (ADD / UPDATE / SKIP with LSM tombstones).
            // Supports ranked subject-based Profile conflicts AND non-subject cross-stream detection
            // with reserved 12 Episodic + 12 Profile slots (cap 24).
            let mut decisions_map: HashMap<usize, ConflictDecision> = HashMap::new();
            if self.config.enable_conflict_resolution && !prepared.is_empty() {
                const MIN_EPISODIC_CONFLICT_OVERLAP: usize = 2;
                let mut existing_episodic_by_id: HashMap<i64, (MemoryRecord, usize)> =
                    HashMap::new();
                let mut existing_profile_by_id: HashMap<i64, (MemoryRecord, usize)> =
                    HashMap::new();
                let mut overlapping_idxs: Vec<usize> = Vec::new();

                let is_excluded = |rec: &MemoryRecord| -> bool {
                    if exclude_conflict_ids.contains(&rec.id) || same_call_ids.contains(&rec.id) {
                        return true;
                    }
                    if let (Some(req_sid), Some(rec_sid)) =
                        (req.source_id.as_deref(), rec.source_id.as_deref())
                    {
                        if req_sid == rec_sid {
                            return true;
                        }
                    }
                    false
                };

                for (idx, item) in prepared.iter().enumerate() {
                    let cand_kw_norms: HashSet<String> = item
                        .keywords
                        .iter()
                        .map(|k| k.trim().to_lowercase())
                        .filter(|k| !k.is_empty())
                        .collect();
                    let mut cand_has_conflict_candidates = false;

                    match item.memory_kind {
                        MemoryKind::Profile => {
                            // 1a. Fetch active Profiles for the same canonical subject, ranked by
                            // (keyword_overlap DESC, updated_at DESC, id DESC) LIMIT 12.
                            let subj = item.subject.as_deref().unwrap_or("user");
                            if let Ok(subject_profiles) = self
                                .store
                                .fetch_active_profiles_by_subject(&self.config.namespace, subj, 64)
                            {
                                let mut ranked_prof: Vec<(MemoryRecord, usize)> = subject_profiles
                                    .into_iter()
                                    .filter(|rec| !is_excluded(rec))
                                    .map(|rec| {
                                        let ov = rec
                                            .keywords
                                            .iter()
                                            .filter(|k| {
                                                cand_kw_norms.contains(&k.trim().to_lowercase())
                                            })
                                            .count();
                                        (rec, ov)
                                    })
                                    .collect();
                                if !ranked_prof.is_empty() {
                                    ranked_prof.sort_by(|a, b| {
                                        b.1.cmp(&a.1)
                                            .then_with(|| b.0.updated_at.cmp(&a.0.updated_at))
                                            .then_with(|| b.0.id.cmp(&a.0.id))
                                    });
                                    cand_has_conflict_candidates = true;
                                    for (rec, ov) in ranked_prof.into_iter().take(12) {
                                        existing_profile_by_id
                                            .entry(rec.id)
                                            .and_modify(|e| {
                                                if ov > e.1 {
                                                    e.1 = ov;
                                                }
                                            })
                                            .or_insert((rec, ov));
                                    }
                                }
                            }
                            // 1b. Also check active Episodic rows with >=2 keyword overlap
                            if item.keywords.len() >= MIN_EPISODIC_CONFLICT_OVERLAP {
                                if let Ok(hits) = self.store.lookup_memories_by_keywords(
                                    &self.config.namespace,
                                    &[],
                                    &item.keywords,
                                ) {
                                    let mut ep_hits: Vec<(MemoryRecord, usize)> = hits
                                        .into_iter()
                                        .filter(|(rec, ov)| {
                                            rec.memory_kind == MemoryKind::Episodic
                                                && *ov >= MIN_EPISODIC_CONFLICT_OVERLAP
                                                && !is_excluded(rec)
                                        })
                                        .collect();
                                    if !ep_hits.is_empty() {
                                        sort_conflict_candidates(&mut ep_hits);
                                        cand_has_conflict_candidates = true;
                                        for (rec, ov) in ep_hits.into_iter().take(4) {
                                            existing_episodic_by_id
                                                .entry(rec.id)
                                                .and_modify(|e| {
                                                    if ov > e.1 {
                                                        e.1 = ov;
                                                    }
                                                })
                                                .or_insert((rec, ov));
                                        }
                                    }
                                }
                            }
                        }
                        MemoryKind::Episodic => {
                            // 2a. Episodic <-> Episodic requires >=2 keyword overlap
                            if item.keywords.len() >= MIN_EPISODIC_CONFLICT_OVERLAP {
                                if let Ok(hits) = self.store.lookup_memories_by_keywords(
                                    &self.config.namespace,
                                    &[],
                                    &item.keywords,
                                ) {
                                    let mut ep_hits: Vec<(MemoryRecord, usize)> = hits
                                        .into_iter()
                                        .filter(|(rec, ov)| {
                                            rec.memory_kind == MemoryKind::Episodic
                                                && *ov >= MIN_EPISODIC_CONFLICT_OVERLAP
                                                && !is_excluded(rec)
                                        })
                                        .collect();
                                    if !ep_hits.is_empty() {
                                        sort_conflict_candidates(&mut ep_hits);
                                        cand_has_conflict_candidates = true;
                                        for (rec, ov) in ep_hits.into_iter().take(4) {
                                            existing_episodic_by_id
                                                .entry(rec.id)
                                                .and_modify(|e| {
                                                    if ov > e.1 {
                                                        e.1 = ov;
                                                    }
                                                })
                                                .or_insert((rec, ov));
                                        }
                                    }
                                }
                            }
                            // 2b. Episodic -> Profile cross-stream check requires >=1 non-subject keyword
                            // OR >=2 total keyword overlap (prevents entity-name-only spam while killing Zombie Profiles!)
                            if !item.keywords.is_empty() {
                                if let Ok(prof_hits) = self
                                    .store
                                    .lookup_active_profiles_by_keywords(
                                        &self.config.namespace,
                                        &item.keywords,
                                    )
                                {
                                    let mut matched_profs: Vec<(MemoryRecord, usize)> = prof_hits
                                        .into_iter()
                                        .filter(|(rec, total_ov, non_subj_ov)| {
                                            (*non_subj_ov >= 1 || *total_ov >= 2)
                                                && !is_excluded(rec)
                                        })
                                        .map(|(rec, total_ov, non_subj_ov)| {
                                            (rec, non_subj_ov.max(total_ov))
                                        })
                                        .collect();
                                    if !matched_profs.is_empty() {
                                        sort_conflict_candidates(&mut matched_profs);
                                        cand_has_conflict_candidates = true;
                                        for (rec, ov) in matched_profs.into_iter().take(4) {
                                            existing_profile_by_id
                                                .entry(rec.id)
                                                .and_modify(|e| {
                                                    if ov > e.1 {
                                                        e.1 = ov;
                                                    }
                                                })
                                                .or_insert((rec, ov));
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if cand_has_conflict_candidates {
                        overlapping_idxs.push(idx);
                    }
                }

                if !overlapping_idxs.is_empty()
                    && (!existing_episodic_by_id.is_empty() || !existing_profile_by_id.is_empty())
                {
                    let mut ep_vec: Vec<(MemoryRecord, usize)> =
                        existing_episodic_by_id.into_values().collect();
                    sort_conflict_candidates(&mut ep_vec);
                    let mut prof_vec: Vec<(MemoryRecord, usize)> =
                        existing_profile_by_id.into_values().collect();
                    sort_conflict_candidates(&mut prof_vec);

                    // Reserved 12 Episodic + 12 Profile slots (cap 24) so episodic noise never crowds out profiles
                    let mut existing_top: Vec<MemoryRecord> =
                        Vec::with_capacity(ep_vec.len().min(12) + prof_vec.len().min(12));
                    existing_top.extend(prof_vec.into_iter().take(12).map(|(r, _)| r));
                    existing_top.extend(ep_vec.into_iter().take(12).map(|(r, _)| r));

                    let existing_ts_by_id: HashMap<i64, Option<EventTimeKey>> = existing_top
                        .iter()
                        .map(|r| (r.id, r.event_time.as_deref().and_then(parse_event_time_key)))
                        .collect();

                    let valid_cand_idxs: HashSet<usize> =
                        overlapping_idxs.iter().copied().collect();
                    let cand_ts_key = date_anchor.and_then(parse_event_time_key);
                    let ts_str = date_anchor.unwrap_or("");
                    let cand_refs: Vec<(usize, MemoryKind, Option<&str>, &str, &str)> =
                        overlapping_idxs
                            .iter()
                            .map(|&i| {
                                (
                                    i,
                                    prepared[i].memory_kind,
                                    prepared[i].subject.as_deref(),
                                    ts_str,
                                    prepared[i].summary.as_str(),
                                )
                            })
                            .collect();

                    let (csys, cusr) =
                        build_conflict_resolution_prompt_typed(&cand_refs, &existing_top);
                    if let Ok(cresp) = self
                        .comparison_backend
                        .complete(CompletionRequest {
                            system_prefix: csys,
                            user_suffix: cusr,
                            prefix_cache_key: None,
                            temperature: 0.0,
                            max_tokens: max_out,
                        })
                        .await
                    {
                        if let Ok(val) = extract_json_object(&cresp.text) {
                            if let Ok(parsed) = serde_json::from_value::<ConflictResolutionResp>(val)
                            {
                                for mut d in parsed.decisions {
                                    if !valid_cand_idxs.contains(&d.idx) {
                                        continue;
                                    }
                                    // Deterministic timestamp guardrail: an older candidate can NEVER
                                    // supersede a strictly newer existing memory; if every target of
                                    // an UPDATE was strictly newer, convert to SKIP so stale data is not re-added.
                                    let mut blocked_by_newer_ts = false;
                                    d.supersede_ids.retain(|id| {
                                        let Some(existing_ts_opt) = existing_ts_by_id.get(id) else {
                                            return false;
                                        };
                                        if let (Some(c_ts), Some(e_ts)) =
                                            (cand_ts_key, *existing_ts_opt)
                                        {
                                            if c_ts < e_ts {
                                                blocked_by_newer_ts = true;
                                                return false;
                                            }
                                        }
                                        true
                                    });
                                    if d.action.trim().eq_ignore_ascii_case("UPDATE")
                                        && d.supersede_ids.is_empty()
                                        && blocked_by_newer_ts
                                    {
                                        d.action = "SKIP".to_string();
                                    }
                                    decisions_map.insert(d.idx, d);
                                }
                            }
                        }
                    }
                }
            }

            for (idx, item) in prepared.into_iter().enumerate() {
                let mut to_supersede: Vec<i64> = Vec::new();
                if let Some(dec) = decisions_map.get(&idx) {
                    let act = dec.action.trim().to_uppercase();
                    if act == "SKIP" {
                        skipped_duplicates += 1;
                        continue;
                    }
                    if act == "UPDATE" {
                        to_supersede = dec.supersede_ids.clone();
                    }
                }

                let item_kind = item.memory_kind;
                let rec_resp = if !to_supersede.is_empty() {
                    let item_started = Instant::now();
                    let (superseded, memory, new_keywords_appended, sealed_summary_block_id) =
                        self.store.supersede_and_insert_memory_atomic(
                            &self.config.namespace,
                            &self.config.model_version,
                            &to_supersede,
                            &item,
                            req.source_id.as_deref(),
                            date_anchor,
                            limits,
                        )?;
                    if let Some(ref op_sync) = self.sync {
                        let _ = op_sync.emit_insert(&self.store, &memory, None);
                        for (_, old_uuid) in &superseded {
                            if !old_uuid.is_empty() {
                                let _ = op_sync.emit_tombstone(
                                    &self.store,
                                    &self.config.namespace,
                                    old_uuid,
                                    MemoryStatus::Superseded,
                                );
                            }
                        }
                    }
                    for (old_id, _) in superseded {
                        superseded_ids.push(old_id);
                    }
                    let keyword_prefix_mutated = !new_keywords_appended.is_empty();
                    StoredMemory {
                        memory,
                        new_keywords_appended,
                        keyword_prefix_mutated,
                        sealed_summary_block_id,
                        latency_ms: item_started.elapsed().as_millis() as u64,
                    }
                } else {
                    self.remember_structured_typed_inner(
                        item.memory_kind,
                        item.subject.as_deref(),
                        &item.detail,
                        &item.summary,
                        &item.keywords,
                        req.source_id.as_deref(),
                        date_anchor,
                        Instant::now(),
                    )?
                };
                same_call_ids.insert(rec_resp.memory.id);
                total_new_keywords += rec_resp.new_keywords_appended.len();
                match item_kind {
                    MemoryKind::Profile => profile_stored += 1,
                    MemoryKind::Episodic => episodic_stored += 1,
                }
                stored.push(rec_resp);
            }
        }

        let extracted_count = stored.len();
        Ok(RememberResponse {
            memories: stored,
            extracted_count,
            total_new_keywords,
            superseded_ids,
            skipped_duplicates,
            latency_ms: started.elapsed().as_millis() as u64,
        })
    }

    /// Convenience wrapper for ingesting a single plain-text note via `remember()`.
    pub async fn remember_text(&self, raw_text: &str) -> Result<RememberResponse> {
        self.remember(&RememberRequest::from_text(raw_text)).await
    }

    /// Direct zero-LLM structured write (for callers/agents that already extracted detail/summary/keywords,
    /// or deterministic bulk ingestion).
    pub fn remember_structured(
        &self,
        detail: &str,
        summary: &str,
        keywords: &[String],
    ) -> Result<StoredMemory> {
        self.remember_structured_typed(
            MemoryKind::Episodic,
            None,
            detail,
            summary,
            keywords,
            None,
            None,
        )
    }

    /// Direct zero-LLM structured write with optional `source_id` and `event_time` metadata.
    pub fn remember_structured_with_meta(
        &self,
        detail: &str,
        summary: &str,
        keywords: &[String],
        source_id: Option<&str>,
        event_time: Option<&str>,
    ) -> Result<StoredMemory> {
        self.remember_structured_typed(
            MemoryKind::Episodic,
            None,
            detail,
            summary,
            keywords,
            source_id,
            event_time,
        )
    }

    /// Direct zero-LLM typed structured write supporting both `Episodic` and enduring `Profile`
    /// memories (with canonical subject normalization inside storage).
    #[allow(clippy::too_many_arguments)]
    pub fn remember_structured_typed(
        &self,
        memory_kind: MemoryKind,
        subject: Option<&str>,
        detail: &str,
        summary: &str,
        keywords: &[String],
        source_id: Option<&str>,
        event_time: Option<&str>,
    ) -> Result<StoredMemory> {
        self.pull_remote_if_enabled();
        self.remember_structured_typed_inner(
            memory_kind,
            subject,
            detail,
            summary,
            keywords,
            source_id,
            event_time,
            Instant::now(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn remember_structured_typed_inner(
        &self,
        memory_kind: MemoryKind,
        subject: Option<&str>,
        detail: &str,
        summary: &str,
        keywords: &[String],
        source_id: Option<&str>,
        event_time: Option<&str>,
        started: Instant,
    ) -> Result<StoredMemory> {
        let (memory, new_keywords_appended, sealed_summary_block_id) =
            self.store.insert_memory_typed(
                &self.config.namespace,
                &self.config.model_version,
                memory_kind,
                subject,
                detail,
                summary,
                keywords,
                source_id,
                event_time,
                self.config.block_token_limits(),
            )?;
        if let Some(ref op_sync) = self.sync {
            op_sync.emit_insert(&self.store, &memory, None)?;
        }
        let keyword_prefix_mutated = !new_keywords_appended.is_empty();
        Ok(StoredMemory {
            memory,
            new_keywords_appended,
            keyword_prefix_mutated,
            sealed_summary_block_id,
            latency_ms: started.elapsed().as_millis() as u64,
        })
    }

    /// Recall relevant memories for `query_text` (e.g., current task context summary):
    /// 1) Prefix-KV-cached semantic keyword selection + intent/clue_axes classification
    /// 2) Exact inverted-index DB lookup + Zero-LLM SQL Subject-Profile Join
    /// 3) Adaptive granularity routing (Channel A) || VRAM-cached Profile prefix scan (Channel B)
    /// 4) Pre-fallback Profile safety net & gated chunked sealed-block Summary fallback
    /// 5) Optional 1-hop iterative multi-hop follow-up with Pass-2 Hub-Intersection (3-tier)
    /// 6) Single unified `cap_to_main_budget` + Turn-1 coherent active session sibling expansion
    pub async fn recall(&self, query_text: &str) -> Result<RecallResponse> {
        self.pull_remote_if_enabled();
        let started = Instant::now();
        let mut trace = RecallTrace {
            fallback_reason: Some(FallbackReason::None),
            ..Default::default()
        };

        let pass1 = self
            .recall_single_pass(query_text, query_text, true, None, None, &mut trace)
            .await?;
        let mut memories = pass1.memories;

        // Step 4: Optional 1-hop iterative multi-hop / cross-session aggregation completeness check
        // Skip on completely empty namespaces to avoid wasting LLM calls.
        let has_active_memories = self
            .store
            .stats(
                &self.config.namespace,
                &self.config.model_version,
                self.config.dynamic_capacity_threshold(),
            )
            .map(|s| s.active_memories > 0)
            .unwrap_or(false);
        let class_max_out = self.config.classification_max_output_tokens();
        if self.config.enable_multihop_recall && has_active_memories {
            let (msys, musr) = build_multihop_followup_prompt_with_keywords(
                query_text,
                &memories,
                &trace.selected_keywords,
            );
            if let Ok(mresp) = self
                .comparison_backend
                .complete(CompletionRequest {
                    system_prefix: msys,
                    user_suffix: musr,
                    prefix_cache_key: None,
                    temperature: 0.0,
                    max_tokens: class_max_out,
                })
                .await
            {
                record_usage(&mut trace, &mresp.usage);
                if let Ok(val) = extract_json_object(&mresp.text) {
                    if let Ok(parsed) = serde_json::from_value::<MultihopCheckResp>(val) {
                        if !parsed.sufficient {
                            let bare_query = strip_leading_date_prefix(query_text);
                            if let Some(followup) = parsed
                                .followup_query
                                .map(|s| s.trim().to_string())
                                .filter(|s| {
                                    !s.is_empty()
                                        && !s.eq_ignore_ascii_case(query_text.trim())
                                        && !s.eq_ignore_ascii_case(bare_query)
                                })
                            {
                                trace.multihop_triggered = true;
                                trace.multihop_query = Some(followup.clone());

                                // Execute Pass 2 (`scan_profiles = false` so Channel B never double-scans):
                                // keyword routing focuses on `followup`, while relevance filtering
                                // preserves the original query's constraints alongside `followup`.
                                let pass1_was_non_empty = !memories.is_empty();
                                let pass2_relevance_query =
                                    format!("{query_text}\n[Follow-up search focus: {followup}]");
                                let mut hop2_trace = RecallTrace {
                                    fallback_reason: Some(FallbackReason::None),
                                    ..Default::default()
                                };
                                if let Ok(pass2) = self
                                    .recall_single_pass(
                                        &followup,
                                        &pass2_relevance_query,
                                        false,
                                        Some(&pass1.selected_kw_ids),
                                        Some(&pass1.hub_kw_ids),
                                        &mut hop2_trace,
                                    )
                                    .await
                                {
                                    trace.llm_calls += hop2_trace.llm_calls;
                                    trace.total_prompt_tokens += hop2_trace.total_prompt_tokens;
                                    trace.total_cached_tokens += hop2_trace.total_cached_tokens;
                                    trace.total_completion_tokens +=
                                        hop2_trace.total_completion_tokens;
                                    trace.blocks_scanned += hop2_trace.blocks_scanned;
                                    trace.early_stopped |= hop2_trace.early_stopped;
                                    trace.timed_out |= hop2_trace.timed_out;
                                    if !pass1_was_non_empty
                                        && !pass2.memories.is_empty()
                                        && hop2_trace.route.is_some()
                                    {
                                        trace.route = hop2_trace.route;
                                    }
                                    for kw in hop2_trace.selected_keywords {
                                        if !trace.selected_keywords.contains(&kw) {
                                            trace.selected_keywords.push(kw);
                                        }
                                    }

                                    let damping = if pass1_was_non_empty { 0.99 } else { 1.0 };
                                    memories =
                                        merge_recalled_memories(memories, pass2.memories, damping);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Single unified budget cap applied ONCE after Channel A + Channel B (+ Pass 2) merge
        memories = cap_to_main_budget(memories, self.config.main_model_injection_budget);

        // Step 5: Zero-LLM Active Session Sibling Expansion (strictly after unified cap,
        // two-tier budgeted so siblings never evict primary hits and never resurrect tombstones).
        if self.config.expand_session_siblings && !memories.is_empty() {
            memories = self.expand_active_session_siblings(memories);
        }

        // Update sliding-window block hit rates & access counts
        let matched_ids: Vec<i64> = memories.iter().map(|m| m.memory_id).collect();
        let _ = self
            .store
            .record_query_hits(&self.config.namespace, &matched_ids);

        trace.latency_ms = started.elapsed().as_millis() as u64;
        Ok(RecallResponse { memories, trace })
    }

    /// Strict 5-phase single recall pass:
    /// - Phase 1: Prefix-KV-cached Keyword Selection + order-independent `intent` & `clue_axes`
    /// - Phase 2: SQLite inverted-index lookup + Safe SQL Subject-Profile Join + Pass-2 Hub-Intersection setup
    /// - Phase 3: `Join2FailFast(step_2a_route_only, step_2b_profile_scan)` (or sequential when `!parallel_profile_scan`)
    /// - Phase 4: Pre-Fallback Channel B safety net (`Auto` + `Factual | Aggregation`)
    /// - Phase 5: Unified fallback suppression (`RecallRoute::ProfileDirect`) or `run_summary_fallback`
    async fn recall_single_pass(
        &self,
        keyword_query: &str,
        relevance_query: &str,
        scan_profiles: bool,
        pass1_kw_ids: Option<&HashSet<i64>>,
        pass1_hub_kw_ids: Option<&HashSet<i64>>,
        trace: &mut RecallTrace,
    ) -> Result<SinglePassOutput> {
        const PASS1_HUB_THRESHOLD: usize = 15;

        // ===== Phase 1: Prefix-KV-cached semantic keyword selection =====
        let mut kw_blocks = self.store.list_blocks(
            &self.config.namespace,
            BlockKind::Keyword,
            self.config.hit_rate_window_queries,
            self.config.active_block_cold_start_boost,
        )?;
        kw_blocks.sort_by(|a, b| {
            b.recent_hit_rate
                .partial_cmp(&a.recent_hit_rate)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.block_id.cmp(&b.block_id))
        });

        let mut selected_kw_ids: Vec<i64> = Vec::new();
        let mut selected_kw_texts: Vec<String> = Vec::new();
        let mut resolved_kw_texts: Vec<String> = Vec::new();
        let mut resolved_id_to_text: HashMap<i64, String> = HashMap::new();
        let mut intent_from_hit_blocks: Option<QueryIntent> = None;
        let mut intent_from_all_blocks: Option<QueryIntent> = None;
        let mut clue_axes: Vec<String> = Vec::new();
        let class_max_out = self.config.classification_max_output_tokens();

        for blk in &kw_blocks {
            let kws = self
                .store
                .keywords_in_block(&self.config.namespace, blk.block_id)?;
            if kws.is_empty() {
                continue;
            }
            let (prefix, suffix) = build_keyword_selection_prompt(&kws, keyword_query);
            let cache_key = format!(
                "{}:kw_block:{}:{}",
                self.config.namespace, blk.block_id, self.config.model_version
            );

            let resp = self
                .comparison_backend
                .complete(CompletionRequest {
                    system_prefix: prefix,
                    user_suffix: suffix,
                    prefix_cache_key: Some(cache_key),
                    temperature: 0.0,
                    max_tokens: class_max_out,
                })
                .await?;
            record_usage(trace, &resp.usage);

            if let Ok(val) = extract_json_object(&resp.text) {
                if let Ok(parsed) = serde_json::from_value::<KeywordSelectionResp>(val) {
                    let id_to_text: HashMap<i64, &str> =
                        kws.iter().map(|k| (k.kw_id, k.text.as_str())).collect();
                    let norm_to_entry: HashMap<String, (i64, &str)> = kws
                        .iter()
                        .map(|k| (k.text.trim().to_lowercase(), (k.kw_id, k.text.as_str())))
                        .collect();

                    let mut block_selected_any = false;
                    for raw_text in &parsed.keywords {
                        let norm = raw_text.trim().to_lowercase();
                        if norm.is_empty() {
                            continue;
                        }
                        if let Some(&(kid, canon)) = norm_to_entry.get(&norm) {
                            block_selected_any = true;
                            if !selected_kw_ids.contains(&kid) {
                                selected_kw_ids.push(kid);
                            }
                            resolved_id_to_text
                                .entry(kid)
                                .or_insert_with(|| canon.to_string());
                            if !resolved_kw_texts.iter().any(|s| s == canon) {
                                resolved_kw_texts.push(canon.to_string());
                            }
                        } else if !selected_kw_texts
                            .iter()
                            .any(|t| t.trim().eq_ignore_ascii_case(raw_text.trim()))
                        {
                            // Unpooled text does NOT mark this block as a hit block (prevents
                            // cross-block/hallucinated text from polluting intent_from_hit_blocks).
                            selected_kw_texts.push(raw_text.trim().to_string());
                        }
                    }

                    // Union valid block-verified `kw_ids` with exact text matches (never discarding valid IDs!)
                    for kid in parsed.kw_ids {
                        if let Some(&canon) = id_to_text.get(&kid) {
                            block_selected_any = true;
                            if !selected_kw_ids.contains(&kid) {
                                selected_kw_ids.push(kid);
                            }
                            resolved_id_to_text
                                .entry(kid)
                                .or_insert_with(|| canon.to_string());
                            if !resolved_kw_texts.iter().any(|s| s == canon) {
                                resolved_kw_texts.push(canon.to_string());
                            }
                        }
                    }

                    // Order-independent multi-block intent precedence aggregation
                    let cur_intent = parsed.intent;
                    intent_from_all_blocks = Some(match intent_from_all_blocks {
                        Some(prev) if prev.precedence() >= cur_intent.precedence() => prev,
                        _ => cur_intent,
                    });
                    if block_selected_any {
                        intent_from_hit_blocks = Some(match intent_from_hit_blocks {
                            Some(prev) if prev.precedence() >= cur_intent.precedence() => prev,
                            _ => cur_intent,
                        });
                    }
                    for cue in parsed.clue_axes {
                        let clean = cue.trim();
                        if !clean.is_empty()
                            && clue_axes.len() < 6
                            && !clue_axes.iter().any(|c| c.eq_ignore_ascii_case(clean))
                        {
                            clue_axes.push(clean.to_string());
                        }
                    }
                }
            }
        }

        // Deduplicate unpooled `selected_kw_texts` against `resolved_kw_texts` across all keyword
        // blocks so a keyword resolved in Block A never leaks as an unpooled text from Block B
        // (which would otherwise defeat Pass-2 Hub-Intersection and Pass-2 new-KW-only Subject Join).
        let resolved_norms: HashSet<String> = resolved_kw_texts
            .iter()
            .map(|t| t.trim().to_lowercase())
            .collect();
        selected_kw_texts.retain(|t| !resolved_norms.contains(&t.trim().to_lowercase()));

        let intent = intent_from_hit_blocks
            .or(intent_from_all_blocks)
            .unwrap_or(QueryIntent::Factual);

        trace.selected_keywords = if !resolved_kw_texts.is_empty() {
            resolved_kw_texts.clone()
        } else {
            selected_kw_texts.clone()
        };

        let selected_kw_id_set: HashSet<i64> = selected_kw_ids.iter().copied().collect();

        // Identify high-fanout Pass-1 hub keywords (>= 15 active hits) for Pass-2 Hub-Intersection
        let hub_kw_ids: HashSet<i64> = if scan_profiles && !selected_kw_ids.is_empty() {
            self.store
                .count_active_hits_for_keywords(&self.config.namespace, &selected_kw_ids)?
                .into_iter()
                .filter(|&(_, cnt)| cnt >= PASS1_HUB_THRESHOLD)
                .map(|(kid, _)| kid)
                .collect()
        } else {
            HashSet::new()
        };

        // ===== Phase 2: SQLite Inverted Index Lookup + Safe SQL Subject-Profile Join =====
        let mut subject_join_terms: Vec<String> = Vec::new();
        let mut push_subject_term = |raw: &str| {
            // Use ASCII lowercase to match SQLite's built-in `LOWER(subject)` index on accented proper nouns.
            let norm = raw.trim().to_ascii_lowercase();
            // Exclude "user" (would dump every user profile on generic queries) and 1-byte ASCII
            // tokens (while preserving 1-char CJK names whose UTF-8 byte len >= 3).
            if norm.len() >= 2
                && norm != "user"
                && !subject_join_terms.iter().any(|s| s == &norm)
            {
                subject_join_terms.push(norm);
            }
        };
        if scan_profiles {
            for kw in &resolved_kw_texts {
                push_subject_term(kw);
            }
            for kw in &selected_kw_texts {
                push_subject_term(kw);
            }
        } else {
            // Pass 2: restrict Subject-Profile Join ONLY to newly selected keywords (`kw ∉ pass1_kw_ids`)
            let p1 = pass1_kw_ids;
            for &kid in &selected_kw_ids {
                if !p1.is_some_and(|set| set.contains(&kid)) {
                    if let Some(txt) = resolved_id_to_text.get(&kid) {
                        push_subject_term(txt);
                    }
                }
            }
            for kw in &selected_kw_texts {
                push_subject_term(kw);
            }
        }

        let subject_profiles = if subject_join_terms.is_empty() {
            Vec::new()
        } else {
            self.store.fetch_active_profiles_by_subjects(
                &self.config.namespace,
                &subject_join_terms,
                16,
            )?
        };

        // Prepare Channel A candidate tiers (standard single-tier on Pass 1; 3-tier Hub-Intersection on Pass 2)
        enum Step2APlan {
            NoKeywords,
            NoDbHits,
            SingleTier(Vec<(MemoryRecord, usize)>),
            HubThreeTier {
                tier1: Vec<(MemoryRecord, usize)>,
                tier2: Vec<(MemoryRecord, usize)>,
                tier3: Vec<(MemoryRecord, usize)>,
            },
        }

        let step2a_plan = if selected_kw_ids.is_empty() && selected_kw_texts.is_empty() {
            Step2APlan::NoKeywords
        } else {
            let selected_hub_ids: Vec<i64> = if !scan_profiles {
                if let Some(p1_hubs) = pass1_hub_kw_ids {
                    selected_kw_ids
                        .iter()
                        .copied()
                        .filter(|kid| p1_hubs.contains(kid))
                        .collect()
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };
            let new_kw_ids: Vec<i64> = if !scan_profiles {
                if let Some(p1_ids) = pass1_kw_ids {
                    selected_kw_ids
                        .iter()
                        .copied()
                        .filter(|kid| !p1_ids.contains(kid))
                        .collect()
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };

            if !selected_hub_ids.is_empty() && !new_kw_ids.is_empty() {
                let hub_hits = self.store.lookup_memories_by_keywords(
                    &self.config.namespace,
                    &selected_hub_ids,
                    &[],
                )?;
                let new_hits = self.store.lookup_memories_by_keywords(
                    &self.config.namespace,
                    &new_kw_ids,
                    &[],
                )?;
                let hub_ov_by_id: HashMap<i64, usize> =
                    hub_hits.iter().map(|(r, ov)| (r.id, *ov)).collect();

                let mut tier1: Vec<(MemoryRecord, usize)> = Vec::new();
                let mut tier1_ids: HashSet<i64> = HashSet::new();
                let mut tier2: Vec<(MemoryRecord, usize)> = Vec::new();
                for (rec, new_ov) in new_hits {
                    if let Some(&h_ov) = hub_ov_by_id.get(&rec.id) {
                        tier1_ids.insert(rec.id);
                        tier1.push((rec, h_ov + new_ov));
                    } else {
                        tier2.push((rec, new_ov));
                    }
                }
                for sp in &subject_profiles {
                    if !tier1_ids.contains(&sp.id) && !tier2.iter().any(|(r, _)| r.id == sp.id) {
                        tier2.push((sp.clone(), 1));
                    }
                }
                let mut tier3 = self.store.lookup_memories_by_keywords(
                    &self.config.namespace,
                    &selected_kw_ids,
                    &selected_kw_texts,
                )?;
                merge_subject_profiles(&mut tier3, &subject_profiles);

                if tier1.is_empty() && tier2.is_empty() && tier3.is_empty() {
                    Step2APlan::NoDbHits
                } else {
                    Step2APlan::HubThreeTier {
                        tier1,
                        tier2,
                        tier3,
                    }
                }
            } else {
                let mut candidates = self.store.lookup_memories_by_keywords(
                    &self.config.namespace,
                    &selected_kw_ids,
                    &selected_kw_texts,
                )?;
                merge_subject_profiles(&mut candidates, &subject_profiles);
                if candidates.is_empty() {
                    Step2APlan::NoDbHits
                } else {
                    Step2APlan::SingleTier(candidates)
                }
            }
        };

        // ===== Phase 3: Join2(step_2a_route_only, step_2b_profile_scan) =====
        let has_profile_blocks = scan_profiles
            && self.config.profile_scan_policy != ProfileScanPolicy::Off
            && self.config.max_profile_blocks_per_recall > 0
            && !self
                .store
                .list_blocks(
                    &self.config.namespace,
                    BlockKind::Profile,
                    self.config.hit_rate_window_queries,
                    self.config.active_block_cold_start_boost,
                )?
                .is_empty();

        let run_chan_b_phase3 = has_profile_blocks
            && match self.config.profile_scan_policy {
                ProfileScanPolicy::AlwaysParallel => true,
                ProfileScanPolicy::Auto => {
                    matches!(intent, QueryIntent::Personalization | QueryIntent::Inferential)
                }
                ProfileScanPolicy::Off => false,
            };

        let chan_b_min_conf =
            profile_min_conf_for_intent(intent, self.config.min_relevance_confidence);

        let step_2a_fut = async {
            let mut local_trace = RecallTrace::default();
            match step2a_plan {
                Step2APlan::NoKeywords => Ok((
                    Vec::<RecalledMemory>::new(),
                    Some(FallbackReason::NoKeywordsSelected),
                    local_trace,
                )),
                Step2APlan::NoDbHits => Ok((
                    Vec::<RecalledMemory>::new(),
                    Some(FallbackReason::NoDatabaseHits),
                    local_trace,
                )),
                Step2APlan::SingleTier(candidates) => {
                    let hits = route_candidates(
                        &self.config,
                        &self.comparison_backend,
                        relevance_query,
                        intent,
                        &clue_axes,
                        candidates,
                        &mut local_trace,
                    )
                    .await?;
                    let fb = if hits.is_empty() {
                        Some(FallbackReason::FalsePositiveRejected)
                    } else {
                        None
                    };
                    Ok((hits, fb, local_trace))
                }
                Step2APlan::HubThreeTier {
                    tier1,
                    tier2,
                    tier3,
                } => {
                    if !tier1.is_empty() {
                        let hits = route_candidates(
                            &self.config,
                            &self.comparison_backend,
                            relevance_query,
                            intent,
                            &clue_axes,
                            tier1,
                            &mut local_trace,
                        )
                        .await?;
                        if !hits.is_empty() {
                            return Ok((hits, None, local_trace));
                        }
                    }
                    if !tier2.is_empty() {
                        let hits = route_candidates(
                            &self.config,
                            &self.comparison_backend,
                            relevance_query,
                            intent,
                            &clue_axes,
                            tier2,
                            &mut local_trace,
                        )
                        .await?;
                        if !hits.is_empty() {
                            return Ok((hits, None, local_trace));
                        }
                    }
                    if !tier3.is_empty() {
                        let hits = route_candidates(
                            &self.config,
                            &self.comparison_backend,
                            relevance_query,
                            intent,
                            &clue_axes,
                            tier3,
                            &mut local_trace,
                        )
                        .await?;
                        let fb = if hits.is_empty() {
                            Some(FallbackReason::FalsePositiveRejected)
                        } else {
                            None
                        };
                        return Ok((hits, fb, local_trace));
                    }
                    Ok((
                        Vec::new(),
                        Some(FallbackReason::FalsePositiveRejected),
                        local_trace,
                    ))
                }
            }
        };

        let mut chan_b_hits: Vec<RecalledMemory> = Vec::new();
        let (mut chan_a_hits, step2a_fallback_reason, step2a_trace) = if run_chan_b_phase3 {
            let step_2b_fut = run_profile_block_scan(
                &self.config,
                &self.store,
                &self.comparison_backend,
                relevance_query,
                &clue_axes,
                chan_b_min_conf,
                self.config.max_profile_blocks_per_recall,
            );
            let (res_a, res_b) = if self.config.parallel_profile_scan {
                Join2FailFast::new(step_2a_fut, step_2b_fut).await?
            } else {
                let a = step_2a_fut.await?;
                let b = step_2b_fut.await;
                (a, b)
            };
            if let Ok(ps) = res_b {
                merge_profile_scan_trace(trace, &ps);
                chan_b_hits = ps.memories;
            }
            res_a
        } else {
            step_2a_fut.await?
        };
        merge_step2a_trace(trace, &step2a_trace);

        // ===== Phase 4: Pre-Fallback Channel B (`Auto` + `Factual | Aggregation` safety net) =====
        if chan_a_hits.is_empty()
            && has_profile_blocks
            && self.config.profile_scan_policy == ProfileScanPolicy::Auto
            && matches!(intent, QueryIntent::Factual | QueryIntent::Aggregation)
        {
            if let Ok(ps) = run_profile_block_scan(
                &self.config,
                &self.store,
                &self.comparison_backend,
                relevance_query,
                &clue_axes,
                chan_b_min_conf,
                self.config.max_profile_blocks_per_recall,
            )
            .await
            {
                merge_profile_scan_trace(trace, &ps);
                chan_b_hits = ps.memories;
            }
        }

        // ===== Phase 5: Strict Fallback Decision & `RecallRoute::ProfileDirect` =====
        if chan_a_hits.is_empty() {
            let chan_b_max_conf = chan_b_hits
                .iter()
                .map(|m| m.confidence)
                .fold(0.0f32, f32::max);
            let suppress_fallback = !chan_b_hits.is_empty()
                && match intent {
                    QueryIntent::Personalization => chan_b_max_conf >= 0.75,
                    QueryIntent::Inferential => chan_b_max_conf >= 0.85,
                    QueryIntent::Factual => chan_b_max_conf >= 0.90,
                    QueryIntent::Aggregation => false,
                };
            if suppress_fallback {
                trace.route = Some(RecallRoute::ProfileDirect);
                trace.fallback_reason = Some(FallbackReason::None);
            } else {
                trace.fallback_reason =
                    Some(step2a_fallback_reason.unwrap_or(FallbackReason::NoKeywordsSelected));
                chan_a_hits = run_summary_fallback(
                    &self.config,
                    &self.store,
                    &self.comparison_backend,
                    relevance_query,
                    &clue_axes,
                    trace,
                )
                .await?;
            }
        }

        // Merge Channel A + Channel B (dedupe by memory_id, keeping max confidence & richer payload)
        let memories = if chan_b_hits.is_empty() {
            chan_a_hits
        } else {
            merge_recalled_memories(chan_a_hits, chan_b_hits, 1.0)
        };

        Ok(SinglePassOutput {
            memories,
            selected_kw_ids: selected_kw_id_set,
            hub_kw_ids,
        })
    }

    /// Zero-LLM two-tier active session sibling expansion:
    /// Keeps ALL primary hits intact, then uses up to half of `main_model_injection_budget`
    /// (within remaining budget) to attach unseen active episodic sibling memories from the top 3
    /// recalled sessions (`source_id`), prioritizing Turn 1 (`min_session_id`) and immediate
    /// neighbors, and grouping siblings immediately adjacent to their parent in `memory_id ASC` order.
    /// Skips coarse project tags (`> 12` active episodic memories).
    fn expand_active_session_siblings(
        &self,
        primaries: Vec<RecalledMemory>,
    ) -> Vec<RecalledMemory> {
        const MAX_SESSIONS_TO_EXPAND: usize = 3;
        const MAX_SIBLINGS_PER_SESSION: usize = 4;
        const COARSE_SOURCE_TAG_LIMIT: usize = 12;

        let main_budget = self.config.main_model_injection_budget;
        let used_tokens: usize = primaries
            .iter()
            .map(|m| estimate_tokens(&m.content))
            .sum();
        let remaining = main_budget.saturating_sub(used_tokens);
        let sibling_budget = remaining.min(main_budget / 2);
        if sibling_budget < 64 {
            return primaries;
        }

        let min_parent_conf = self.config.min_relevance_confidence;
        let mut seen_ids: HashSet<i64> = primaries.iter().map(|m| m.memory_id).collect();
        // Track (source_id, best_conf, primary_memory_ids, already_attached_turn_headers)
        let mut top_sources: Vec<(String, f32, Vec<i64>, HashSet<String>)> = Vec::new();
        for m in &primaries {
            if m.confidence < min_parent_conf {
                continue;
            }
            let Some(sid) = m
                .source_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            let turn_headers = extract_turn_headers(&m.content);
            if let Some(existing) = top_sources.iter_mut().find(|(s, _, _, _)| s == sid) {
                if m.confidence > existing.1 {
                    existing.1 = m.confidence;
                }
                existing.2.push(m.memory_id);
                existing.3.extend(turn_headers);
            } else {
                top_sources.push((
                    sid.to_string(),
                    m.confidence,
                    vec![m.memory_id],
                    turn_headers,
                ));
            }
        }
        top_sources.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        top_sources.truncate(MAX_SESSIONS_TO_EXPAND);

        let mut sibling_used = 0usize;
        let mut siblings_by_source: HashMap<String, Vec<RecalledMemory>> = HashMap::new();
        for (sid, parent_conf, primary_ids, mut seen_turn_headers) in top_sources {
            let Ok(mut rows) = self.store.fetch_active_memories_by_source_id(
                &self.config.namespace,
                &sid,
                COARSE_SOURCE_TAG_LIMIT + 1,
            ) else {
                continue;
            };
            // Skip coarse tags (e.g. an entire repo/project tagged with one `source_id`)
            if rows.len() > COARSE_SOURCE_TAG_LIMIT {
                continue;
            }
            // `rows` is returned in `id ASC` order; prioritize Turn 1 (`min_session_id`),
            // then immediate neighbors of the recalled primary memory IDs.
            let min_session_id = rows.first().map(|r| r.id);
            rows.sort_by_key(|r| {
                let is_turn1 = Some(r.id) == min_session_id;
                let min_dist = primary_ids
                    .iter()
                    .map(|&pid| (r.id - pid).abs())
                    .min()
                    .unwrap_or(i64::MAX);
                (!is_turn1, min_dist, r.id)
            });

            let damped_conf = (parent_conf * 0.75).min(0.65);
            let mut added_for_session = 0usize;
            let mut session_siblings: Vec<RecalledMemory> = Vec::new();
            for rec in rows {
                if added_for_session >= MAX_SIBLINGS_PER_SESSION {
                    break;
                }
                if !seen_ids.insert(rec.id) {
                    continue;
                }
                let deduped_content =
                    dedupe_sibling_turns(&rec.detail_content, &seen_turn_headers);
                let mut content = deduped_content;
                let mut granularity = ReturnedGranularity::Detail;
                let mut est = estimate_tokens(&content);
                if sibling_used + est > sibling_budget {
                    // Fall back to resolved base_detail without verbatim turns, then concise summary
                    let base = rec
                        .detail_content
                        .split("\nSource turns:\n")
                        .next()
                        .unwrap_or("")
                        .trim();
                    let base_est = estimate_tokens(base);
                    if !base.is_empty() && sibling_used + base_est <= sibling_budget {
                        content = base.to_string();
                        est = base_est;
                    } else {
                        let sum_est = estimate_tokens(&rec.summary_content);
                        if sibling_used + sum_est <= sibling_budget {
                            content = rec.summary_content.clone();
                            granularity = ReturnedGranularity::Summary;
                            est = sum_est;
                        } else {
                            continue;
                        }
                    }
                }
                seen_turn_headers.extend(extract_turn_headers(&content));
                sibling_used += est;
                added_for_session += 1;
                session_siblings.push(RecalledMemory {
                    memory_id: rec.id,
                    memory_kind: rec.memory_kind,
                    subject: rec.subject,
                    granularity,
                    content,
                    summary: rec.summary_content,
                    detail: rec.detail_content,
                    confidence: damped_conf,
                    keywords: rec.keywords,
                    source_id: rec.source_id,
                    event_time: rec.event_time,
                });
            }
            if !session_siblings.is_empty() {
                // Present siblings chronologically (`memory_id ASC`) adjacent to their parent hit
                session_siblings.sort_by_key(|s| s.memory_id);
                siblings_by_source.insert(sid, session_siblings);
            }
        }

        if siblings_by_source.is_empty() {
            return primaries;
        }

        let episodic_sources: HashSet<String> = primaries
            .iter()
            .filter(|p| p.memory_kind == MemoryKind::Episodic)
            .filter_map(|p| {
                p.source_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
            })
            .collect();

        let mut out = Vec::with_capacity(
            primaries.len() + siblings_by_source.values().map(Vec::len).sum::<usize>(),
        );
        let mut deferred_profile_siblings: Vec<RecalledMemory> = Vec::new();
        for p in primaries {
            let is_profile = p.memory_kind == MemoryKind::Profile;
            let sid_key = p
                .source_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            out.push(p);
            if let Some(sid) = sid_key {
                // Keep all Profile primaries contiguous at the front while grouping episodic
                // siblings immediately adjacent to their Episodic parent (or after primaries
                // when expanded from a Profile-only session).
                if !is_profile {
                    if let Some(sibs) = siblings_by_source.remove(&sid) {
                        out.extend(sibs);
                    }
                } else if !episodic_sources.contains(&sid) {
                    if let Some(sibs) = siblings_by_source.remove(&sid) {
                        deferred_profile_siblings.extend(sibs);
                    }
                }
            }
        }
        out.extend(deferred_profile_siblings);
        out
    }

    /// Logical update (LSM-style, two-phase atomic):
    /// 1) Verifies `old_memory_id` exists and runs dual-stream LLM extraction outside any DB write lock.
    /// 2) Applies Profile-Demotion Guard so updating a `Profile` never accidentally demotes it to `Episodic`.
    /// 3) Commits the old `superseded` tombstone AND all new replacement inserts inside a SINGLE
    ///    atomic SQLite `BEGIN IMMEDIATE` transaction (zero data loss on LLM error or crash, zero
    ///    long write lock during HTTP I/O, and zero sealed-block KV cache invalidation).
    pub async fn update(&self, old_memory_id: i64, new_raw_content: &str) -> Result<RememberResponse> {
        self.pull_remote_if_enabled();
        let started = Instant::now();
        if new_raw_content.trim().is_empty() {
            return Err(HaroError::Config(
                "update content must not be empty".to_string(),
            ));
        }
        // Phase 1: Verify old record exists & extract replacement memories outside any DB write lock
        let existing = self
            .store
            .get_memory(&self.config.namespace, old_memory_id)?;
        let existing_date = existing
            .event_time
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());

        let req = RememberRequest::from_text(new_raw_content).with_max_memories(4);
        let windows = partition_session_windows(&req.turns, 24_000, 20);
        let (min_kw, max_kw) = self.config.keywords_per_memory;
        let max_memories = req.max_memories.unwrap_or(4).max(1);
        let max_out = self.config.max_output_tokens.max(512);
        let limits = self.config.block_token_limits();

        let mut prepared: Vec<PreparedMemory> = Vec::new();
        for window in windows {
            if prepared.len() >= max_memories {
                break;
            }
            let remaining = max_memories - prepared.len();
            let ref_kws = self.store.top_reference_keywords(
                &self.config.namespace,
                self.config.controlled_vocab_reference_limit,
            )?;
            let (sys, usr) = build_session_extraction_prompt(
                &window.text,
                existing_date,
                &ref_kws,
                min_kw,
                max_kw,
                remaining,
            );
            let resp = self
                .writer_backend
                .complete(CompletionRequest {
                    system_prefix: sys,
                    user_suffix: usr,
                    prefix_cache_key: None,
                    temperature: 0.1,
                    max_tokens: max_out,
                })
                .await?;

            let (profile_items, memory_items) = match extract_json_object(&resp.text) {
                Ok(val) => parse_session_extraction(val),
                Err(_) => (Vec::new(), Vec::new()),
            };

            let valid_items_in_window = profile_items
                .iter()
                .filter(|item| !item.detail.trim().is_empty() && !item.summary.trim().is_empty())
                .count()
                + memory_items
                    .iter()
                    .filter(|item| !item.detail.trim().is_empty() && !item.summary.trim().is_empty())
                    .count();

            let mut update_profile_summary_tokens: Vec<HashSet<String>> = Vec::new();
            for item in profile_items {
                if prepared.len() >= max_memories {
                    break;
                }
                let raw_detail = item.detail.trim();
                let raw_summary = item.summary.trim();
                if raw_detail.is_empty() || raw_summary.is_empty() {
                    continue;
                }
                let subject = normalize_subject(
                    MemoryKind::Profile,
                    item.subject.as_deref().or(existing.subject.as_deref()),
                );
                let base_detail = prepend_date_anchor(raw_detail, existing_date);
                let detail = attach_verbatim_turns(
                    &base_detail,
                    raw_detail.chars().count(),
                    &req.turns,
                    &item.turn_indices,
                    Some((window.start_turn, window.end_turn)),
                    valid_items_in_window,
                    true,
                );
                let summary = prepend_date_anchor(raw_summary, existing_date);
                let mut kws: Vec<String> = item
                    .keywords
                    .into_iter()
                    .map(|k| k.trim().to_string())
                    .filter(|k| !k.is_empty())
                    .collect();
                if kws.is_empty() {
                    kws.push(subject.clone().unwrap_or_else(|| "general".to_string()));
                }
                let sum_toks = normalized_summary_tokens(raw_summary);
                if !sum_toks.is_empty() {
                    update_profile_summary_tokens.push(sum_toks);
                }
                prepared.push(PreparedMemory {
                    memory_kind: MemoryKind::Profile,
                    subject,
                    detail,
                    summary,
                    keywords: kws,
                });
            }

            for item in memory_items {
                if prepared.len() >= max_memories {
                    break;
                }
                let raw_detail = item.detail.trim();
                let raw_summary = item.summary.trim();
                if raw_detail.is_empty() || raw_summary.is_empty() {
                    continue;
                }
                if !update_profile_summary_tokens.is_empty() {
                    let ep_toks = normalized_summary_tokens(raw_summary);
                    if !ep_toks.is_empty()
                        && update_profile_summary_tokens
                            .iter()
                            .any(|pt| episodic_coverage_ratio(&ep_toks, pt) >= 0.85)
                    {
                        continue;
                    }
                }
                let base_detail = prepend_date_anchor(raw_detail, existing_date);
                let detail = attach_verbatim_turns(
                    &base_detail,
                    raw_detail.chars().count(),
                    &req.turns,
                    &item.turn_indices,
                    Some((window.start_turn, window.end_turn)),
                    valid_items_in_window,
                    false,
                );
                let summary = prepend_date_anchor(raw_summary, existing_date);
                let mut kws: Vec<String> = item
                    .keywords
                    .into_iter()
                    .map(|k| k.trim().to_string())
                    .filter(|k| !k.is_empty())
                    .collect();
                if kws.is_empty() {
                    kws.push("general".to_string());
                }
                prepared.push(PreparedMemory {
                    memory_kind: MemoryKind::Episodic,
                    subject: None,
                    detail,
                    summary,
                    keywords: kws,
                });
            }
        }

        if prepared.is_empty() {
            return Err(HaroError::ModelParse(format!(
                "update aborted: LLM extracted 0 replacement memories for memory_id={old_memory_id}"
            )));
        }

        // Profile-Demotion Guard: if updating a Profile and LLM emitted `profiles: []` with
        // a single item in `memories`, preserve `MemoryKind::Profile` and its canonical `subject`.
        if existing.memory_kind == MemoryKind::Profile
            && prepared.len() == 1
            && prepared[0].memory_kind == MemoryKind::Episodic
        {
            prepared[0].memory_kind = MemoryKind::Profile;
            prepared[0].subject =
                normalize_subject(MemoryKind::Profile, existing.subject.as_deref());
        }

        // Phase 2: Commit old tombstone + all replacement inserts in ONE atomic SQLite transaction
        let (old_uuid, inserted) = self.store.replace_memory_atomic(
            &self.config.namespace,
            &self.config.model_version,
            old_memory_id,
            &prepared,
            existing.source_id.as_deref(),
            existing.event_time.as_deref(),
            limits,
        )?;

        // Phase 3: Emit durable Op-Log entries (retried cleanly on next sync if interrupted)
        let mut stored = Vec::with_capacity(inserted.len());
        let mut total_new_keywords = 0usize;
        for (memory, new_keywords_appended, sealed_summary_block_id) in inserted {
            if let Some(ref op_sync) = self.sync {
                op_sync.emit_insert(&self.store, &memory, None)?;
            }
            let keyword_prefix_mutated = !new_keywords_appended.is_empty();
            total_new_keywords += new_keywords_appended.len();
            stored.push(StoredMemory {
                memory,
                new_keywords_appended,
                keyword_prefix_mutated,
                sealed_summary_block_id,
                latency_ms: started.elapsed().as_millis() as u64,
            });
        }
        if let Some(ref op_sync) = self.sync {
            op_sync.emit_tombstone(
                &self.store,
                &self.config.namespace,
                &old_uuid,
                MemoryStatus::Superseded,
            )?;
        }

        let extracted_count = stored.len();
        Ok(RememberResponse {
            memories: stored,
            extracted_count,
            total_new_keywords,
            superseded_ids: vec![old_memory_id],
            skipped_duplicates: 0,
            latency_ms: started.elapsed().as_millis() as u64,
        })
    }

    /// Logical delete (tombstone): immediately hidden from reads/fallback, zero sealed-block invalidation.
    pub fn forget(&self, memory_id: i64) -> Result<bool> {
        self.pull_remote_if_enabled();
        let old_uuid = self.store.tombstone_memory_returning_uuid(
            &self.config.namespace,
            memory_id,
            MemoryStatus::Deleted,
        )?;
        if let Some(uuid) = old_uuid {
            if let Some(ref op_sync) = self.sync {
                op_sync.emit_tombstone(
                    &self.store,
                    &self.config.namespace,
                    &uuid,
                    MemoryStatus::Deleted,
                )?;
            }
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Idle-time compaction & optional atomic model-version KV cache refresh.
    pub fn compact(&self) -> Result<CompactionReport> {
        self.pull_remote_if_enabled();
        self.store.compact(
            &self.config.namespace,
            &self.config.model_version,
            self.config.keyword_compaction_threshold,
            self.config.summary_block_compaction_threshold,
            self.config.keyword_block_token_limit,
            self.config.summary_block_token_limit,
        )
    }

    pub fn record_feedback(
        &self,
        query_text: &str,
        target_keywords: &[String],
        memory_id: i64,
        adopted: bool,
    ) -> Result<()> {
        self.store.record_feedback(
            &self.config.namespace,
            query_text,
            target_keywords,
            memory_id,
            adopted,
        )
    }

    pub fn export_feedback_jsonl(&self) -> Result<String> {
        self.store.export_feedback_jsonl(&self.config.namespace)
    }

    pub fn stats(&self) -> Result<EngineStats> {
        self.pull_remote_if_enabled();
        self.store.stats(
            &self.config.namespace,
            &self.config.model_version,
            self.config.dynamic_capacity_threshold(),
        )
    }

    pub fn get_memory(&self, memory_id: i64) -> Result<MemoryRecord> {
        self.pull_remote_if_enabled();
        self.store.get_memory(&self.config.namespace, memory_id)
    }

    /// Paginated list of active memories in this namespace (newest first).
    pub fn list_memories(&self, limit: usize, offset: usize) -> Result<Vec<MemoryRecord>> {
        self.pull_remote_if_enabled();
        self.store
            .list_active_memories(&self.config.namespace, limit, offset)
    }

    /// Create a consistent, standalone, WAL-safe hot backup of this database via `VACUUM INTO`.
    pub fn backup_to<P: AsRef<Path>>(&self, dest_path: P) -> Result<()> {
        self.pull_remote_if_enabled();
        self.store.backup_to(dest_path)
    }
}

struct SinglePassOutput {
    memories: Vec<RecalledMemory>,
    selected_kw_ids: HashSet<i64>,
    hub_kw_ids: HashSet<i64>,
}

fn profile_min_conf_for_intent(intent: QueryIntent, base_floor: f32) -> f32 {
    match intent {
        QueryIntent::Factual => base_floor.max(0.75),
        QueryIntent::Aggregation => base_floor.max(0.70),
        QueryIntent::Personalization | QueryIntent::Inferential => base_floor,
    }
}

fn sort_conflict_candidates(items: &mut [(MemoryRecord, usize)]) {
    items.sort_by(|a, b| {
        let ts_a = a.0.event_time.as_deref().and_then(parse_event_time_key);
        let ts_b = b.0.event_time.as_deref().and_then(parse_event_time_key);
        b.1.cmp(&a.1)
            .then_with(|| ts_b.cmp(&ts_a))
            .then_with(|| b.0.updated_at.cmp(&a.0.updated_at))
            .then_with(|| b.0.created_at.cmp(&a.0.created_at))
            .then_with(|| b.0.id.cmp(&a.0.id))
    });
}

fn normalized_summary_tokens(s: &str) -> HashSet<String> {
    s.split(|c: char| !c.is_alphanumeric())
        .filter_map(|tok| {
            let low = tok.to_lowercase();
            if low.len() >= 2 {
                Some(low)
            } else {
                None
            }
        })
        .collect()
}

/// Fraction of the episodic candidate's normalized tokens already covered by a staged profile.
/// Dividing strictly by `ep_toks.len()` ensures a short profile (e.g. "User lives in Austin.")
/// NEVER drops a richer episodic memory ("User lives in Austin and ran a 5K race in 20:45.").
fn episodic_coverage_ratio(ep_toks: &HashSet<String>, prof_toks: &HashSet<String>) -> f32 {
    if ep_toks.is_empty() || prof_toks.is_empty() {
        return 0.0;
    }
    let inter = ep_toks.intersection(prof_toks).count();
    (inter as f32) / (ep_toks.len() as f32)
}

fn merge_subject_profiles(
    candidates: &mut Vec<(MemoryRecord, usize)>,
    subject_profiles: &[MemoryRecord],
) {
    if subject_profiles.is_empty() {
        return;
    }
    let mut existing_idx: HashMap<i64, usize> = candidates
        .iter()
        .enumerate()
        .map(|(i, (r, _))| (r.id, i))
        .collect();
    for prof in subject_profiles {
        if let Some(&pos) = existing_idx.get(&prof.id) {
            candidates[pos].1 = candidates[pos].1.max(1);
        } else {
            existing_idx.insert(prof.id, candidates.len());
            candidates.push((prof.clone(), 1));
        }
    }
}

fn merge_step2a_trace(target: &mut RecallTrace, src: &RecallTrace) {
    target.llm_calls += src.llm_calls;
    target.total_prompt_tokens += src.total_prompt_tokens;
    target.total_cached_tokens += src.total_cached_tokens;
    target.total_completion_tokens += src.total_completion_tokens;
    target.blocks_scanned += src.blocks_scanned;
    if src.capacity_threshold > 0 {
        target.capacity_threshold = src.capacity_threshold;
    }
    if src.candidate_count > 0 {
        target.candidate_count = src.candidate_count;
        target.candidate_detail_tokens = src.candidate_detail_tokens;
        target.candidate_summary_tokens = src.candidate_summary_tokens;
    }
    if src.route.is_some() {
        target.route = src.route;
    }
}

fn merge_profile_scan_trace(target: &mut RecallTrace, ps: &ProfileScanResult) {
    target.llm_calls += ps.llm_calls;
    target.blocks_scanned += ps.blocks_scanned;
    target.total_prompt_tokens += ps.usage.prompt_tokens;
    target.total_cached_tokens += ps.usage.cached_tokens;
    target.total_completion_tokens += ps.usage.completion_tokens;
}

fn merge_recalled_memories(
    base: Vec<RecalledMemory>,
    extra: Vec<RecalledMemory>,
    extra_damping: f32,
) -> Vec<RecalledMemory> {
    let mut merged: HashMap<i64, RecalledMemory> =
        base.into_iter().map(|m| (m.memory_id, m)).collect();
    for mut m in extra {
        m.confidence *= extra_damping;
        merged
            .entry(m.memory_id)
            .and_modify(|existing| {
                let best_conf = existing.confidence.max(m.confidence);
                let m_is_richer = matches!(
                    (existing.granularity, m.granularity),
                    (ReturnedGranularity::Summary, ReturnedGranularity::Detail)
                ) || (existing.granularity == m.granularity
                    && m.content.len() > existing.content.len());
                if m_is_richer {
                    *existing = m.clone();
                }
                existing.confidence = best_conf;
            })
            .or_insert(m);
    }
    let mut out: Vec<RecalledMemory> = merged.into_values().collect();
    out.sort_by(|a, b| {
        b.confidence
            .partial_cmp(&a.confidence)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.memory_id.cmp(&b.memory_id))
    });
    out
}

struct SessionWindow {
    text: String,
    start_turn: usize,
    end_turn: usize,
}

fn is_assistant_role(role: &str) -> bool {
    role.eq_ignore_ascii_case("assistant")
        || role.eq_ignore_ascii_case("model")
        || role.eq_ignore_ascii_case("ai")
}

/// Format and partition multi-turn sessions into pair-safe focused windows (preserving 1-based
/// `[start_turn, end_turn]` bounds and carrying a 1-turn user overlap when splitting right before
/// an assistant reply so Q&A pairs are never severed).
fn partition_session_windows(
    turns: &[SessionTurn],
    max_window_chars: usize,
    max_turns_per_window: usize,
) -> Vec<SessionWindow> {
    let mut windows = Vec::new();
    let mut current = String::new();
    let mut current_turns = 0usize;
    let mut start_turn = 1usize;
    let mut last_line: Option<(usize, bool, String)> = None;

    for (idx, turn) in turns.iter().enumerate() {
        let turn_no = idx + 1;
        let role = turn.role.trim();
        let is_assistant = is_assistant_role(role);

        let body = if is_assistant {
            trim_middle_chars(turn.content.trim(), 4_000, 800)
        } else {
            trim_middle_chars(turn.content.trim(), 2_500, 400)
        };

        let line = format!("[Turn {turn_no} | {role}]: {body}\n");

        if !current.is_empty()
            && (current.chars().count() + line.chars().count() > max_window_chars
                || current_turns >= max_turns_per_window)
        {
            let prev_end = turn_no.saturating_sub(1).max(start_turn);
            windows.push(SessionWindow {
                text: std::mem::take(&mut current),
                start_turn,
                end_turn: prev_end,
            });
            current_turns = 0;

            // Pair-safe overlap: if the new window starts cold on an assistant reply, carry
            // the immediately preceding user turn so the Q&A pair remains intact.
            if is_assistant {
                if let Some((prev_no, prev_is_asst, ref prev_line)) = last_line {
                    if !prev_is_asst {
                        current.push_str(prev_line);
                        current_turns = 1;
                        start_turn = prev_no;
                    } else {
                        start_turn = turn_no;
                    }
                } else {
                    start_turn = turn_no;
                }
            } else {
                start_turn = turn_no;
            }
        }
        current.push_str(&line);
        current_turns += 1;
        last_line = Some((turn_no, is_assistant, line));
    }

    if !current.is_empty() {
        windows.push(SessionWindow {
            text: current,
            start_turn,
            end_turn: turns.len().max(start_turn),
        });
    }
    windows
}

fn trim_middle_chars(s: &str, head_chars: usize, tail_chars: usize) -> String {
    let total = s.chars().count();
    if total <= head_chars + tail_chars + 24 {
        return s.to_string();
    }
    let head: String = s.chars().take(head_chars).collect();
    let tail: String = s.chars().skip(total - tail_chars).collect();
    format!("{head} ... [trimmed] ... {tail}")
}

fn resolve_mapped_turn_indices(
    turns: &[SessionTurn],
    turn_indices: &[usize],
    window_bounds: Option<(usize, usize)>,
) -> Vec<usize> {
    let mut uniq: Vec<usize> = if let Some((start, end)) = window_bounds {
        let win_len = end.saturating_sub(start) + 1;
        let all_window_relative = start > 1
            && turn_indices
                .iter()
                .all(|&i| i >= 1 && i < start && i <= win_len);
        turn_indices
            .iter()
            .copied()
            .filter_map(|i| {
                let mapped = if all_window_relative {
                    start + i - 1
                } else {
                    i
                };
                if mapped >= start && mapped <= end && mapped >= 1 && mapped <= turns.len() {
                    Some(mapped)
                } else {
                    None
                }
            })
            .collect()
    } else {
        turn_indices
            .iter()
            .copied()
            .filter(|&i| i >= 1 && i <= turns.len())
            .collect()
    };
    uniq.sort_unstable();
    uniq.dedup();
    uniq
}

fn attaches_assistant_turn(
    turns: &[SessionTurn],
    turn_indices: &[usize],
    window_bounds: Option<(usize, usize)>,
) -> bool {
    if turns.is_empty() || turn_indices.is_empty() {
        return false;
    }
    let uniq = resolve_mapped_turn_indices(turns, turn_indices, window_bounds);
    uniq.into_iter()
        .take(4)
        .any(|idx| is_assistant_role(turns[idx - 1].role.trim()))
}

/// Append deduplicated, sorted verbatim source turns (1-based `turn_indices`) onto Layer 1
/// (`detail_content`) so fine-grained entities, assistant lists, and passing mentions survive
/// lossless while Layer 2 (`summary`) and Layer 3 (`keywords`) remain ultra-compact.
///
/// - `profile_mode = false` (`Episodic`): preserves full conversational turns & long assistant replies (up to 6,500 chars).
/// - `profile_mode = true` (`Profile`): skips assistant turns (`!is_assistant_role`), caps total attachment at 1,200 chars (`<= 4` turns, `<= 350` chars/turn) so enduring profiles stay crisp and noise-free.
///
/// When `window_bounds` (`(start_turn, end_turn)`) is provided, detects window-relative renumbering
/// (e.g., `[1, 2]` emitted for a window starting at Turn 21) and remaps it cleanly instead of
/// cross-contaminating with Window 1's unrelated turns.
fn attach_verbatim_turns(
    base_detail: &str,
    raw_detail_chars: usize,
    turns: &[SessionTurn],
    turn_indices: &[usize],
    window_bounds: Option<(usize, usize)>,
    extracted_in_window: usize,
    profile_mode: bool,
) -> String {
    if turns.is_empty() || turn_indices.is_empty() {
        return base_detail.to_string();
    }

    // When a single raw document/daily-log blob (`turns.len() == 1`) is split into multiple
    // atomic memories, never stamp the entire monolithic blob onto every split memory: doing so
    // causes N× storage/Op-Log amplification and cross-topic context pollution.
    if turns.len() == 1 && extracted_in_window > 1 {
        return base_detail.to_string();
    }

    let uniq = resolve_mapped_turn_indices(turns, turn_indices, window_bounds);
    if uniq.is_empty() {
        return base_detail.to_string();
    }

    let mut excerpt = String::new();
    let mut remaining_chars = if profile_mode { 1_200usize } else { 6_500usize };
    let mut attached_turns = 0usize;
    for idx in uniq {
        if attached_turns >= 4 {
            break;
        }
        let t = &turns[idx - 1];
        if profile_mode && is_assistant_role(t.role.trim()) {
            continue;
        }
        let trimmed = t.content.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Skip verbatim echo on concise single-turn notes already captured by raw_detail
        // (measure raw_detail_chars without synthetic `[session_time] ` wrapper).
        if turns.len() == 1 {
            let trimmed_chars = trimmed.chars().count();
            if base_detail.contains(trimmed)
                || (trimmed_chars <= 800
                    && raw_detail_chars.saturating_mul(10) >= trimmed_chars.saturating_mul(7))
            {
                continue;
            }
        }
        let header = format!("[Turn {} | {}]: ", idx, t.role.trim());
        let overhead = header.chars().count() + 24; // newline + " ... [trimmed] ... "
        if !excerpt.is_empty() && remaining_chars <= overhead + 64 {
            break;
        }
        let avail = remaining_chars.saturating_sub(overhead);
        let (head_cap, tail_cap) = if profile_mode {
            let per_turn = avail.min(350);
            let tail = 60.min(per_turn / 5);
            (per_turn.saturating_sub(tail), tail)
        } else {
            let tail = 800.min(avail / 5);
            (4_500.min(avail.saturating_sub(tail)), tail)
        };
        let clipped = trim_middle_chars(trimmed, head_cap, tail_cap);
        let line = format!("{header}{clipped}\n");
        let line_chars = line.chars().count();
        excerpt.push_str(&line);
        remaining_chars = remaining_chars.saturating_sub(line_chars);
        attached_turns += 1;
    }

    if excerpt.is_empty() {
        base_detail.to_string()
    } else {
        format!("{base_detail}\nSource turns:\n{}", excerpt.trim_end())
    }
}

/// Prepend `[ts] ` to `raw` unless `raw` already carries the full date anchor (avoids false
/// positives from `ts.split_whitespace().next()` on `"May 8, 2023"` or `"1:56 pm on 8 May, 2023"`).
fn prepend_date_anchor(raw: &str, date_anchor: Option<&str>) -> String {
    let Some(ts) = date_anchor else {
        return raw.to_string();
    };
    if raw.contains(ts) {
        return raw.to_string();
    }
    if let Some((y, m, d, _, _)) = parse_event_time_key(ts) {
        let iso_dash = format!("{y:04}-{m:02}-{d:02}");
        let iso_slash = format!("{y:04}/{m:02}/{d:02}");
        let cjk = format!("{y:04}年{m}月{d}日");
        let cjk_pad = format!("{y:04}年{m:02}月{d:02}日");
        if raw.contains(&iso_dash)
            || raw.contains(&iso_slash)
            || raw.contains(&cjk)
            || raw.contains(&cjk_pad)
        {
            return raw.to_string();
        }
    }
    format!("[{ts}] {raw}")
}

fn extract_turn_headers(content: &str) -> HashSet<String> {
    let mut headers = HashSet::new();
    if let Some((_, turns_part)) = content.split_once("\nSource turns:\n") {
        for line in turns_part.lines() {
            if line.starts_with("[Turn ") {
                if let Some(end) = line.find("]:") {
                    headers.insert(line[..=end + 1].to_string());
                }
            }
        }
    }
    headers
}

/// Remove verbatim `[Turn k | ...]` lines from a sibling memory when those exact turns are
/// already attached to previously injected memories from the same session (read-only against
/// `seen_turn_headers` so skipped/degraded siblings never poison subsequent siblings).
fn dedupe_sibling_turns(detail: &str, seen_turn_headers: &HashSet<String>) -> String {
    let Some((base, turns_part)) = detail.split_once("\nSource turns:\n") else {
        return detail.to_string();
    };
    let mut kept_lines = Vec::new();
    let mut keeping_current = true;
    let mut local_seen = HashSet::new();
    for line in turns_part.lines() {
        if line.starts_with("[Turn ") {
            if let Some(end) = line.find("]:") {
                let hdr = &line[..=end + 1];
                keeping_current =
                    !seen_turn_headers.contains(hdr) && local_seen.insert(hdr.to_string());
            } else {
                keeping_current = true;
            }
        }
        if keeping_current {
            kept_lines.push(line);
        }
    }
    if kept_lines.is_empty() {
        base.trim().to_string()
    } else {
        format!("{}\nSource turns:\n{}", base.trim(), kept_lines.join("\n"))
    }
}

/// Sortable `(year, month, day, hour, minute)` timestamp tuple parsed from common ISO, slash,
/// CJK, or English month-name event timestamps without external date-library dependencies.
type EventTimeKey = (i32, u32, u32, u32, u32);

fn parse_month_name(tok: &str) -> Option<u32> {
    let clean = tok.trim_matches(|c: char| !c.is_ascii_alphabetic());
    if clean.len() < 3 || !clean.bytes().all(|b| b.is_ascii_alphabetic()) {
        return None;
    }
    match clean[..3].to_ascii_lowercase().as_str() {
        "jan" => Some(1),
        "feb" => Some(2),
        "mar" => Some(3),
        "apr" => Some(4),
        "may" => Some(5),
        "jun" => Some(6),
        "jul" => Some(7),
        "aug" => Some(8),
        "sep" => Some(9),
        "oct" => Some(10),
        "nov" => Some(11),
        "dec" => Some(12),
        _ => None,
    }
}

fn parse_hh_mm_with_meridiem(s: &str) -> Option<(u32, u32, Option<&'static str>)> {
    let parts: Vec<&str> = s.split(':').collect();
    if parts.len() < 2 {
        return None;
    }
    let h = parts[0].parse::<u32>().ok()?;
    let m_digits_len = parts[1].bytes().take_while(|b| b.is_ascii_digit()).count();
    if m_digits_len == 0 {
        return None;
    }
    let m = parts[1][..m_digits_len].parse::<u32>().ok()?;
    if h > 23 || m > 59 {
        return None;
    }
    let trailing: String = parts[1][m_digits_len..]
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .collect::<String>()
        .to_ascii_lowercase();
    let mer = if trailing == "pm" {
        Some("pm")
    } else if trailing == "am" {
        Some("am")
    } else {
        None
    };
    Some((h, m, mer))
}

fn parse_time_in_tokens(tokens: &[&str]) -> Option<(u32, u32)> {
    for (idx, tok) in tokens.iter().enumerate() {
        if let Some((mut hh, mm, inline_mer)) = parse_hh_mm_with_meridiem(tok) {
            let mer = inline_mer.or_else(|| {
                let next = tokens.get(idx + 1)?;
                let low = next
                    .trim_matches(|c: char| !c.is_ascii_alphabetic())
                    .to_ascii_lowercase();
                if low == "pm" {
                    Some("pm")
                } else if low == "am" {
                    Some("am")
                } else {
                    None
                }
            });
            match mer {
                Some("pm") if hh < 12 => hh += 12,
                Some("am") if hh == 12 => hh = 0,
                _ => {}
            }
            return Some((hh, mm));
        }
    }
    None
}

/// Parse common timestamp strings (e.g. `2023/05/28 (Sun) 14:30`, `2023-05-28 2:30 pm`,
/// `2026年12月18日 18:15`, `1:56pm on 8 May, 2023`, `May 8, 2023`) into `(Y, M, D, H, Min)`.
fn parse_event_time_key(raw: &str) -> Option<EventTimeKey> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }

    // 1. Scan for `YYYY-MM-DD` or `YYYY/MM/DD` anywhere in the string, plus optional `HH:MM [am/pm]`
    let bytes = s.as_bytes();
    if bytes.len() >= 10 {
        for i in 0..=bytes.len() - 10 {
            let sep = bytes[i + 4];
            if (sep == b'-' || sep == b'/')
                && bytes[i + 7] == sep
                && bytes[i..i + 4].iter().all(|b| b.is_ascii_digit())
                && bytes[i + 5..i + 7].iter().all(|b| b.is_ascii_digit())
                && bytes[i + 8..i + 10].iter().all(|b| b.is_ascii_digit())
            {
                let y = s[i..i + 4].parse::<i32>().ok()?;
                let mo = s[i + 5..i + 7].parse::<u32>().ok()?;
                let d = s[i + 8..i + 10].parse::<u32>().ok()?;
                if (1..=12).contains(&mo) && (1..=31).contains(&d) {
                    let rest_tokens: Vec<&str> = s[i + 10..]
                        .split(|c: char| c.is_whitespace() || c == 'T')
                        .filter(|t| !t.is_empty())
                        .collect();
                    let (h, mi) = parse_time_in_tokens(&rest_tokens).unwrap_or((0, 0));
                    return Some((y, mo, d, h, mi));
                }
            }
        }
    }

    // 2. CJK date format: `YYYY年M月D日` (with optional `HH:MM [am/pm]`)
    if let Some(y_pos) = s.find('年') {
        let before_y = &s[..y_pos];
        let y_digits: String = before_y
            .chars()
            .rev()
            .take_while(|c| c.is_ascii_digit())
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        let after_y = &s[y_pos + '年'.len_utf8()..];
        if let Some(m_pos) = after_y.find('月') {
            let m_digits = after_y[..m_pos].trim();
            let after_m = &after_y[m_pos + '月'.len_utf8()..];
            let d_digits: String = after_m
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            if let (Ok(y), Ok(mo), Ok(d)) = (
                y_digits.parse::<i32>(),
                m_digits.parse::<u32>(),
                d_digits.parse::<u32>(),
            ) {
                if (1900..=2999).contains(&y) && (1..=12).contains(&mo) && (1..=31).contains(&d) {
                    let rest_tokens: Vec<&str> = after_m
                        .split(|c: char| c.is_whitespace() || c == '日' || c == '号')
                        .filter(|t| !t.is_empty())
                        .collect();
                    let (h, mi) = parse_time_in_tokens(&rest_tokens).unwrap_or((0, 0));
                    return Some((y, mo, d, h, mi));
                }
            }
        }
    }

    // 3. English month-name formats: e.g. `"1:56 pm on 8 May, 2023"`, `"1:56pm on 8 May, 2023"`, `"May 8, 2023"`
    let tokens: Vec<&str> = s.split_whitespace().collect();
    let (hour, minute) = parse_time_in_tokens(&tokens).unwrap_or((0, 0));
    for (idx, tok) in tokens.iter().enumerate() {
        if let Some(mo) = parse_month_name(tok) {
            // Pattern A: `D Month[,] YYYY`
            if idx >= 1 && idx + 1 < tokens.len() {
                let d_clean = tokens[idx - 1].trim_matches(|c: char| !c.is_ascii_digit());
                let y_clean = tokens[idx + 1].trim_matches(|c: char| !c.is_ascii_digit());
                if let (Ok(d), Ok(y)) = (d_clean.parse::<u32>(), y_clean.parse::<i32>()) {
                    if (1..=31).contains(&d) && (1900..=2999).contains(&y) {
                        return Some((y, mo, d, hour, minute));
                    }
                }
            }
            // Pattern B: `Month D[,] YYYY`
            if idx + 2 < tokens.len() {
                let d_clean = tokens[idx + 1].trim_matches(|c: char| !c.is_ascii_digit());
                let y_clean = tokens[idx + 2].trim_matches(|c: char| !c.is_ascii_digit());
                if let (Ok(d), Ok(y)) = (d_clean.parse::<u32>(), y_clean.parse::<i32>()) {
                    if (1..=31).contains(&d) && (1900..=2999).contains(&y) {
                        return Some((y, mo, d, hour, minute));
                    }
                }
            }
        }
    }
    None
}

/// Strip an optional leading parenthesized date prefix like `(Current date: 2023/05/30) `
/// so multi-hop duplicate-query checks catch follow-ups that merely drop the date anchor.
fn strip_leading_date_prefix(q: &str) -> &str {
    let trimmed = q.trim();
    if let Some(rest) = trimmed.strip_prefix('(') {
        if let Some(close) = rest.find(')') {
            let inside = &rest[..close];
            if inside.to_ascii_lowercase().contains("date") {
                return rest[close + 1..].trim();
            }
        }
    }
    trimmed
}

#[cfg(test)]
#[allow(clippy::field_reassign_with_default)]
mod tests {
    use super::*;
    use crate::backend::{CompletionResponse, TokenUsage};
    use crate::config::TraversalMode;
    use crate::types::RecallRoute;
    use async_trait::async_trait;
    use std::sync::Mutex;

    struct ScriptedMockBackend {
        responses: Mutex<Vec<String>>,
        seen_prefixes: Mutex<Vec<String>>,
    }

    impl ScriptedMockBackend {
        fn new(responses: Vec<&str>) -> Self {
            Self {
                responses: Mutex::new(responses.into_iter().map(|s| s.to_string()).collect()),
                seen_prefixes: Mutex::new(Vec::new()),
            }
        }
    }

    #[async_trait]
    impl LlmBackend for ScriptedMockBackend {
        fn model_id(&self) -> &str {
            "mock-small-v1"
        }

        async fn complete(&self, req: CompletionRequest) -> Result<CompletionResponse> {
            self.seen_prefixes
                .lock()
                .unwrap()
                .push(req.system_prefix.clone());
            let mut q = self.responses.lock().unwrap();
            let text = if q.is_empty() {
                "{}".to_string()
            } else {
                q.remove(0)
            };
            let p_toks = crate::tokenizer::estimate_tokens(&req.system_prefix)
                + crate::tokenizer::estimate_tokens(&req.user_suffix);
            let cached = crate::tokenizer::estimate_tokens(&req.system_prefix);
            Ok(CompletionResponse {
                text,
                usage: TokenUsage {
                    prompt_tokens: p_toks,
                    cached_tokens: cached,
                    completion_tokens: 24,
                },
                latency_ms: 5,
            })
        }
    }

    #[tokio::test]
    async fn detail_direct_route_and_append_only_prefix_stability() {
        let mock = Arc::new(ScriptedMockBackend::new(vec![
            r#"{"kw_ids": [1], "keywords": ["PostgreSQL"]}"#,
            r#"{"matches": [{"id": 1, "confidence": 0.96}]}"#,
        ]));
        let mut cfg = HaroConfig::default();
        cfg.enable_multihop_recall = false;
        let engine = HaroEngine::in_memory(cfg, mock.clone(), mock.clone()).unwrap();

        let r1 = engine
            .remember_structured(
                "Resolved Postgres connection pool exhaustion by setting max_connections=200 and PgBouncer transaction pooling.",
                "Fixed Postgres pool exhaustion with PgBouncer transaction pooling.",
                &["PostgreSQL".into(), "PgBouncer".into()],
            )
            .unwrap();
        assert!(r1.keyword_prefix_mutated);

        // Reuse existing keyword -> zero keyword prefix mutation!
        let r2 = engine
            .remember_structured(
                "Added PostgreSQL read replica for analytics queries.",
                "Added Postgres read replica for analytics.",
                &["PostgreSQL".into()],
            )
            .unwrap();
        assert!(!r2.keyword_prefix_mutated);

        let recalled = engine.recall("How did we fix connection pool exhaustion?").await.unwrap();
        assert_eq!(recalled.trace.route, Some(RecallRoute::DetailDirect));
        assert_eq!(recalled.memories.len(), 1);
        assert_eq!(recalled.memories[0].memory_id, 1);
        assert!(recalled.trace.prefix_cache_hit_ratio() > 0.5);
    }

    #[tokio::test]
    async fn false_positive_triggers_sealed_block_fallback_with_tombstone_filtering() {
        let mock = Arc::new(ScriptedMockBackend::new(vec![
            // 1. Keyword selection selects kw_id 1
            r#"{"kw_ids": [1], "keywords": ["Docker"]}"#,
            // 2. Detail comparison rejects candidate (false positive!)
            r#"{"matches": []}"#,
            // 3. Fallback block scan #1 (newest active block) finds memory 3
            r#"{"matches": [{"id": 3, "confidence": 0.92}]}"#,
            // 4. Fallback block scan #2 (sealed historical block) tries to return tombstoned memory 2 -> MUST BE FILTERED!
            r#"{"matches": [{"id": 2, "confidence": 0.99}]}"#,
        ]));

        let mut cfg = HaroConfig::default();
        cfg.summary_block_token_limit = 30; // Force sealing into multiple blocks!
        cfg.fallback_mode = TraversalMode::FullRecall { timeout_ms: None };
        cfg.enable_multihop_recall = false;

        let engine = HaroEngine::in_memory(cfg, mock.clone(), mock.clone()).unwrap();

        let _m1 = engine
            .remember_structured(
                "Docker build cache optimization.",
                "Docker build cache tips for faster CI pipelines.",
                &["Docker".into()],
            )
            .unwrap();
        let m2 = engine
            .remember_structured(
                "OLD secret key 12345 (must be forgotten!).",
                "Old API key configuration stored in legacy env file.",
                &["LegacyKey".into()],
            )
            .unwrap();
        let _m3 = engine
            .remember_structured(
                "New key rotation policy via Apple Keychain.",
                "Rotate API keys monthly using macOS Keychain integration.",
                &["Keychain".into()],
            )
            .unwrap();

        // Tombstone m2 in sealed block!
        assert!(engine.forget(m2.memory.id).unwrap());

        let recalled = engine.recall("Where do we store API keys?").await.unwrap();
        assert_eq!(recalled.trace.route, Some(RecallRoute::SummaryFallbackScan));
        assert_eq!(
            recalled.trace.fallback_reason,
            Some(FallbackReason::FalsePositiveRejected)
        );
        // m2 was tombstoned so ONLY m3 must be returned!
        assert_eq!(recalled.memories.len(), 1);
        assert_eq!(recalled.memories[0].memory_id, 3);
    }

    #[tokio::test]
    async fn large_detail_switches_to_summary_screening_automatically() {
        let mock = Arc::new(ScriptedMockBackend::new(vec![
            r#"{"kw_ids": [1], "keywords": ["Rust"]}"#,
            // Summary screening says m1 is sufficient as summary (needs_detail=false)
            r#"{"matches": [{"id": 1, "confidence": 0.91, "needs_detail": false}]}"#,
        ]));
        let mut cfg = HaroConfig::default();
        cfg.latency_token_budget = 256; // Force T_th = 256 so large details trigger SummaryDirect!
        cfg.main_model_injection_budget = 512; // Detail (~650 tok) > main_budget/2 -> keeps Summary!
        cfg.enable_multihop_recall = false;

        let engine = HaroEngine::in_memory(cfg, mock.clone(), mock.clone()).unwrap();
        let huge_detail = "Rust async memory profiling details. ".repeat(80);
        engine
            .remember_structured(
                &huge_detail,
                "Profile Rust async tasks with tokio-console.",
                &["Rust".into()],
            )
            .unwrap();

        let recalled = engine.recall("How to profile Rust async?").await.unwrap();
        assert_eq!(recalled.trace.route, Some(RecallRoute::SummaryDirect));
        assert_eq!(recalled.memories.len(), 1);
        assert_eq!(
            recalled.memories[0].granularity,
            crate::types::ReturnedGranularity::Summary
        );
    }

    #[tokio::test]
    async fn remember_splits_multi_turn_session_and_anchors_date() {
        let mock = Arc::new(ScriptedMockBackend::new(vec![
            // 1. Session extraction returns 2 atomic memories with verbatim turn_indices grounding
            r#"{"memories": [
                {
                    "detail": "The user graduated with a degree in Business Administration.",
                    "summary": "User graduated with a Business Administration degree.",
                    "keywords": ["Business Administration", "education", "degree"],
                    "turn_indices": [3]
                },
                {
                    "detail": "The user adopted a golden retriever named Milo.",
                    "summary": "User adopted a golden retriever named Milo.",
                    "keywords": ["Milo", "golden retriever", "pet"],
                    "turn_indices": [3]
                }
            ]}"#,
            // 2. Keyword selection for recall
            r#"{"kw_ids": [1, 3], "keywords": ["Business Administration", "degree"]}"#,
            // 3. Detail comparison selects memory 1
            r#"{"matches": [{"id": 1, "confidence": 0.97}]}"#,
        ]));

        let mut cfg = HaroConfig::default();
        cfg.enable_multihop_recall = false;
        let engine = HaroEngine::in_memory(cfg, mock.clone(), mock.clone()).unwrap();

        let resp = engine
            .remember(&RememberRequest {
                turns: vec![
                    SessionTurn {
                        role: "user".into(),
                        content: "Hi! Can you give me tips for starting a small cafe?".into(),
                    },
                    SessionTurn {
                        role: "assistant".into(),
                        content: "Sure! ".repeat(250),
                    },
                    SessionTurn {
                        role: "user".into(),
                        content: "Thanks! I graduated with a degree in Business Administration from Oakridge College, and I just adopted a golden retriever named Milo.".into(),
                    },
                ],
                session_time: Some("2023/05/20 (Sat) 10:15".into()),
                source_id: Some("session_42".into()),
                max_memories: Some(8),
            })
            .await
            .unwrap();

        assert_eq!(resp.extracted_count, 2);
        assert_eq!(resp.memories[0].memory.source_id.as_deref(), Some("session_42"));
        assert_eq!(
            resp.memories[0].memory.event_time.as_deref(),
            Some("2023/05/20 (Sat) 10:15")
        );
        assert!(resp.memories[0]
            .memory
            .detail_content
            .contains("2023/05/20 (Sat) 10:15"));
        // Verify lossless verbatim grounding preserved minor entity ("Oakridge College") omitted in 1-sentence detail!
        assert!(resp.memories[0]
            .memory
            .detail_content
            .contains("Oakridge College"));

        let recalled = engine
            .recall("What degree did the user graduate with?")
            .await
            .unwrap();
        // Primary degree hit ranks first, followed by active session_42 sibling within budget
        assert_eq!(recalled.memories.len(), 2);
        assert_eq!(recalled.memories[0].source_id.as_deref(), Some("session_42"));
        assert!(recalled.memories[0]
            .content
            .contains("Business Administration"));
        assert!(recalled.memories[0].confidence > recalled.memories[1].confidence);
    }

    #[tokio::test]
    async fn remember_auto_supersedes_conflicting_fact_with_tombstone() {
        let mock = Arc::new(ScriptedMockBackend::new(vec![
            // 1. Extraction of updated personal best time in session_2
            r#"{"memories": [{
                "detail": "User ran a new personal best 5K charity race time of 20:45.",
                "summary": "User's personal best 5K charity race time is now 20:45.",
                "keywords": ["5K", "charity race", "personal best"],
                "turn_indices": [1]
            }]}"#,
            // 2. Batch conflict resolution detects UPDATE -> supersedes old memory #1!
            r#"{"decisions": [{"idx": 0, "action": "UPDATE", "supersede_ids": [1]}]}"#,
            // 3. Keyword selection for recall
            r#"{"kw_ids": [1, 2, 3], "keywords": ["5K", "charity race", "personal best"]}"#,
            // 4. Detail comparison returns only active memory #2 (old #1 was tombstoned!)
            r#"{"matches": [{"id": 2, "confidence": 0.98}]}"#,
        ]));

        let mut cfg = HaroConfig::default();
        cfg.enable_conflict_resolution = true;
        cfg.enable_multihop_recall = false;
        let engine = HaroEngine::in_memory(cfg, mock.clone(), mock.clone()).unwrap();

        // Seed old memory #1 from session_1
        let m1 = engine
            .remember_structured_with_meta(
                "User's personal best 5K charity race time is 22:30.",
                "User's personal best 5K charity race time is 22:30.",
                &["5K".into(), "charity race".into(), "personal best".into()],
                Some("session_1"),
                Some("2023/03/01"),
            )
            .unwrap();
        assert_eq!(m1.memory.id, 1);

        // Ingest conflicting update in session_2 -> must auto-tombstone #1!
        let r2 = engine
            .remember(
                &RememberRequest::from_text("I beat my record! Ran the 5K charity race in 20:45!")
                    .with_source_id("session_2")
                    .with_session_time("2023/05/10"),
            )
            .await
            .unwrap();
        assert_eq!(r2.extracted_count, 1);
        assert_eq!(r2.superseded_ids, vec![1]);

        // Verify #1 is tombstoned and recall only returns #2
        assert!(engine.get_memory(1).is_err());
        let recalled = engine
            .recall("What is my personal best 5K charity race time?")
            .await
            .unwrap();
        assert_eq!(recalled.memories.len(), 1);
        assert_eq!(recalled.memories[0].memory_id, 2);
        assert!(recalled.memories[0].content.contains("20:45"));
    }

    #[tokio::test]
    async fn multihop_recall_expands_bridge_entity_and_merges() {
        let mock = Arc::new(ScriptedMockBackend::new(vec![
            // Pass 1: keyword selection finds "mentor" -> memory #1 ("Mentor is Dr. Lin")
            r#"{"kw_ids": [1], "keywords": ["mentor"]}"#,
            r#"{"matches": [{"id": 1, "confidence": 0.91}]}"#,
            // Multi-hop completeness check sees bridge entity "Dr. Lin" -> triggers Pass 2!
            r#"{"sufficient": false, "followup_query": "Dr. Lin hometown"}"#,
            // Pass 2: keyword selection (reusing cached prefix!) finds "Dr. Lin" -> memory #2
            r#"{"kw_ids": [2], "keywords": ["Dr. Lin"]}"#,
            r#"{"matches": [{"id": 2, "confidence": 0.95}]}"#,
        ]));

        let mut cfg = HaroConfig::default();
        cfg.enable_multihop_recall = true;
        let engine = HaroEngine::in_memory(cfg, mock.clone(), mock.clone()).unwrap();

        engine
            .remember_structured(
                "My thesis mentor is Dr. Lin.",
                "User's thesis mentor is Dr. Lin.",
                &["mentor".into()],
            )
            .unwrap();
        engine
            .remember_structured(
                "Dr. Lin grew up in Kyoto and moved to Seattle in 2018.",
                "Dr. Lin's hometown is Kyoto.",
                &["Dr. Lin".into(), "Kyoto".into()],
            )
            .unwrap();

        let recalled = engine
            .recall("What is my thesis mentor's hometown?")
            .await
            .unwrap();
        assert!(recalled.trace.multihop_triggered);
        assert_eq!(
            recalled.trace.multihop_query.as_deref(),
            Some("Dr. Lin hometown")
        );
        assert_eq!(recalled.memories.len(), 2);
        let ids: Vec<i64> = recalled.memories.iter().map(|m| m.memory_id).collect();
        assert!(ids.contains(&1) && ids.contains(&2));
    }

    #[tokio::test]
    async fn empty_db_empty_turns_and_malformed_llm_outputs_never_panic() {
        let mock = Arc::new(ScriptedMockBackend::new(vec![
            // Garbage non-JSON response on remember()
            "I am sorry, I cannot output JSON right now! 抱歉无法解析。",
            // Garbage non-JSON response on keyword selection -> triggers fallback
            "NOT VALID JSON AT ALL {{{",
            // Garbage non-JSON response on fallback block scan -> returns empty gracefully
            "still broken json",
        ]));
        let mut cfg = HaroConfig::default();
        cfg.enable_multihop_recall = false;
        let engine = HaroEngine::in_memory(cfg, mock.clone(), mock.clone()).unwrap();

        // 1. Recall on completely empty DB
        let empty_recall = engine.recall("anything?").await.unwrap();
        assert!(empty_recall.memories.is_empty());

        // 2. Remember with empty turns
        let empty_rem = engine
            .remember(&RememberRequest {
                turns: vec![],
                session_time: None,
                source_id: None,
                max_memories: None,
            })
            .await
            .unwrap();
        assert_eq!(empty_rem.extracted_count, 0);

        // 3. Remember with malformed LLM output -> graceful 0 extracted, no panic
        let bad_rem = engine.remember_text("Some note").await.unwrap();
        assert_eq!(bad_rem.extracted_count, 0);

        // 4. Recall when both keyword selection and fallback return malformed JSON
        engine
            .remember_structured("Valid detail", "Valid summary", &["ValidKw".into()])
            .unwrap();
        let bad_rec = engine.recall("Valid?").await.unwrap();
        assert_eq!(
            bad_rec.trace.fallback_reason,
            Some(FallbackReason::NoKeywordsSelected)
        );
        assert!(bad_rec.memories.is_empty());
    }

    #[tokio::test]
    async fn out_of_bounds_turn_indices_and_giant_multibyte_utf8_turns_are_safe() {
        let mock = Arc::new(ScriptedMockBackend::new(vec![
            r#"{"memories": [{
                "detail": "推荐了五家精品咖啡馆。",
                "summary": "助手推荐了五家精品咖啡馆。",
                "keywords": ["咖啡馆", "手冲", "推荐"],
                "turn_indices": [0, 2, 2, 999]
            }]}"#,
        ]));
        let mut cfg = HaroConfig::default();
        cfg.enable_conflict_resolution = false;
        cfg.enable_multihop_recall = false;
        let engine = HaroEngine::in_memory(cfg, mock.clone(), mock.clone()).unwrap();

        // Giant 10,000+ char multi-byte Chinese + emoji assistant turn
        let giant_cjk = format!("第一家：星光咖啡☕️。{}最后一家：云杉手冲🍵。", "中段详细评测内容🔥".repeat(1200));
        let resp = engine
            .remember(&RememberRequest {
                turns: vec![
                    SessionTurn {
                        role: "user".into(),
                        content: "推荐几家精品咖啡馆".into(),
                    },
                    SessionTurn {
                        role: "assistant".into(),
                        content: giant_cjk,
                    },
                ],
                session_time: Some("2026-06-01 19:00".into()),
                source_id: Some("cjk_sess".into()),
                max_memories: Some(4),
            })
            .await
            .unwrap();

        assert_eq!(resp.extracted_count, 1);
        let detail = &resp.memories[0].memory.detail_content;
        assert!(detail.contains("星光咖啡☕️"));
        assert!(detail.contains("云杉手冲🍵"));
        assert!(detail.contains("[trimmed]"));
    }

    #[tokio::test]
    async fn conflict_resolution_skip_duplicate_and_ignore_hallucinated_supersede_id() {
        let mock = Arc::new(ScriptedMockBackend::new(vec![
            // Extraction emits 2 candidates: idx 0 is duplicate (SKIP), idx 1 is UPDATE with hallucinated id 99999
            r#"{"memories": [
                {
                    "detail": "User lives in Austin.",
                    "summary": "User lives in Austin.",
                    "keywords": ["Austin", "residence", "city"],
                    "turn_indices": [1]
                },
                {
                    "detail": "User moved to Seattle.",
                    "summary": "User moved to Seattle.",
                    "keywords": ["Austin", "residence", "Seattle"],
                    "turn_indices": [1]
                }
            ]}"#,
            r#"{"decisions": [
                {"idx": 0, "action": "SKIP", "supersede_ids": []},
                {"idx": 1, "action": "UPDATE", "supersede_ids": [99999, 1]}
            ]}"#,
        ]));

        let mut cfg = HaroConfig::default();
        cfg.enable_conflict_resolution = true;
        cfg.enable_multihop_recall = false;
        let engine = HaroEngine::in_memory(cfg, mock.clone(), mock.clone()).unwrap();

        engine
            .remember_structured_with_meta(
                "User lives in Austin.",
                "User lives in Austin.",
                &["Austin".into(), "residence".into(), "city".into()],
                Some("s1"),
                Some("2025-01-01"),
            )
            .unwrap();

        let res = engine
            .remember(
                &RememberRequest::from_text("I used to live in Austin, now moved to Seattle.")
                    .with_source_id("s2")
                    .with_session_time("2026-06-01"),
            )
            .await
            .unwrap();

        assert_eq!(res.skipped_duplicates, 1);
        assert_eq!(res.extracted_count, 1);
        // Hallucinated id 99999 must be filtered out; only real id 1 superseded!
        assert_eq!(res.superseded_ids, vec![1]);
        assert!(engine.get_memory(1).is_err());
    }

    #[tokio::test]
    async fn summary_then_detail_and_large_summary_batched_routes_work_end_to_end() {
        // Test Branch 2: SummaryThenDetail + main_model_injection_budget cap
        let mock = Arc::new(ScriptedMockBackend::new(vec![
            r#"{"kw_ids": [1], "keywords": ["SQLite"]}"#,
            // Summary screening requests full detail (needs_detail: true) for both memories
            r#"{"matches": [{"id": 1, "confidence": 0.95, "needs_detail": true}, {"id": 2, "confidence": 0.85, "needs_detail": true}]}"#,
            // Secondary detail refinement confirms both
            r#"{"matches": [{"id": 1, "confidence": 0.96}, {"id": 2, "confidence": 0.82}]}"#,
        ]));
        let mut cfg = HaroConfig::default();
        cfg.latency_token_budget = 400; // S_detail > 400, S_summary <= 400 -> SummaryThenDetail!
        cfg.cost_token_budget = 400;
        cfg.main_model_injection_budget = 260; // Only top-1 fits inside main budget!
        cfg.enable_multihop_recall = false;

        let engine = HaroEngine::in_memory(cfg, mock.clone(), mock.clone()).unwrap();
        let big_detail_1 = "SQLite WAL tuning parameter busy_timeout=5000 details. ".repeat(35);
        let big_detail_2 = "SQLite FTS5 tokenizer indexing details. ".repeat(35);
        engine
            .remember_structured(&big_detail_1, "SQLite WAL busy_timeout tuning.", &["SQLite".into()])
            .unwrap();
        engine
            .remember_structured(&big_detail_2, "SQLite FTS5 indexing notes.", &["SQLite".into()])
            .unwrap();

        let rec = engine.recall("How to tune SQLite WAL?").await.unwrap();
        assert_eq!(rec.trace.route, Some(RecallRoute::SummaryThenDetail));
        assert_eq!(rec.memories.len(), 1, "main_model_injection_budget should cap to top-1");
        assert_eq!(rec.memories[0].memory_id, 1);
        assert_eq!(
            rec.memories[0].granularity,
            crate::types::ReturnedGranularity::Detail
        );

        // Test Branch 3: LargeSummaryBatched (S_summary > T_th)
        let mock2 = Arc::new(ScriptedMockBackend::new(vec![
            r#"{"kw_ids": [1], "keywords": ["ML"]}"#,
            // Batch 1 (#1) returns match #1 (needs_detail=false)
            r#"{"matches": [{"id": 1, "confidence": 0.90, "needs_detail": false}]}"#,
            // Batch 2 (#2) returns no match
            r#"{"matches": []}"#,
            // Batch 3 (#3) returns match #3 (needs_detail=false)
            r#"{"matches": [{"id": 3, "confidence": 0.88, "needs_detail": false}]}"#,
        ]));
        let mut cfg2 = HaroConfig::default();
        cfg2.latency_token_budget = 256; // Force T_th = 256
        cfg2.cost_token_budget = 256;
        cfg2.enable_multihop_recall = false;
        let engine2 = HaroEngine::in_memory(cfg2, mock2.clone(), mock2.clone()).unwrap();
        for i in 1..=3 {
            let long_sum = format!("Summary #{i} about ML training pipelines and KV caching. ").repeat(12);
            engine2
                .remember_structured(&format!("Detail #{i} {long_sum}"), &long_sum, &["ML".into()])
                .unwrap();
        }
        let rec2 = engine2.recall("ML KV caching").await.unwrap();
        assert_eq!(rec2.trace.route, Some(RecallRoute::LargeSummaryBatched));
        assert_eq!(rec2.memories.len(), 2);
    }

    #[tokio::test]
    async fn fallback_budget_early_stop_and_timeout_circuit_breaker() {
        // 1. BudgetEarlyStop halts after block 1 when confidence >= early_stop_confidence
        let mock = Arc::new(ScriptedMockBackend::new(vec![
            r#"{"kw_ids": [], "keywords": []}"#,
            // Block 1 scan hits high-confidence 0.99 -> must early stop before scanning remaining blocks!
            r#"{"matches": [{"id": 3, "confidence": 0.99}]}"#,
            r#"{"matches": [{"id": 2, "confidence": 0.80}]}"#,
            r#"{"matches": [{"id": 1, "confidence": 0.70}]}"#,
        ]));
        let mut cfg = HaroConfig::default();
        cfg.summary_block_token_limit = 20;
        cfg.enable_multihop_recall = false;
        cfg.fallback_mode = TraversalMode::BudgetEarlyStop {
            target_count: 5,
            max_context_tokens: 4096,
            early_stop_confidence: 0.95,
        };
        let engine = HaroEngine::in_memory(cfg, mock.clone(), mock.clone()).unwrap();
        for i in 1..=3 {
            engine
                .remember_structured(
                    &format!("Detail {i}"),
                    &format!("Distinct summary block content number {i} with tokens"),
                    &[format!("Kw{i}")],
                )
                .unwrap();
        }
        let rec = engine.recall("indirect metaphor query").await.unwrap();
        assert_eq!(rec.trace.route, Some(RecallRoute::SummaryFallbackScan));
        assert!(rec.trace.early_stopped);
        assert_eq!(rec.trace.blocks_scanned, 1);

        // 2. FullRecall timeout circuit breaker (timeout_ms: Some(0)) stops after first block
        let mock2 = Arc::new(ScriptedMockBackend::new(vec![
            r#"{"kw_ids": [], "keywords": []}"#,
            r#"{"matches": [{"id": 3, "confidence": 0.80}]}"#,
        ]));
        let mut cfg2 = HaroConfig::default();
        cfg2.summary_block_token_limit = 20;
        cfg2.enable_multihop_recall = false;
        cfg2.fallback_mode = TraversalMode::FullRecall {
            timeout_ms: Some(0),
        };
        let engine2 = HaroEngine::in_memory(cfg2, mock2.clone(), mock2.clone()).unwrap();
        for i in 1..=3 {
            engine2
                .remember_structured(
                    &format!("Detail {i}"),
                    &format!("Distinct summary block content number {i} with tokens"),
                    &[format!("Kw{i}")],
                )
                .unwrap();
        }
        let rec2 = engine2.recall("slow query").await.unwrap();
        assert!(rec2.trace.timed_out);
        assert_eq!(rec2.trace.blocks_scanned, 1);
    }

    #[tokio::test]
    async fn multihop_sufficient_or_identical_query_skips_pass_two_and_update_works() {
        let mock = Arc::new(ScriptedMockBackend::new(vec![
            // Recall 1: Pass 1 -> multihop says sufficient: true -> NO Pass 2!
            r#"{"kw_ids": [1], "keywords": ["Rust"]}"#,
            r#"{"matches": [{"id": 1, "confidence": 0.92}]}"#,
            r#"{"sufficient": true}"#,
            // Recall 2: Pass 1 -> multihop repeats identical query -> safely ignored!
            r#"{"kw_ids": [1], "keywords": ["Rust"]}"#,
            r#"{"matches": [{"id": 1, "confidence": 0.92}]}"#,
            r#"{"sufficient": false, "followup_query": "Rust tips"}"#,
            // Update memory #1 -> extraction
            r#"{"memories": [{"detail": "Rust 2024 edition tips.", "summary": "Rust 2024 tips.", "keywords": ["Rust", "2024"], "turn_indices": [1]}]}"#,
        ]));
        let mut cfg = HaroConfig::default();
        cfg.enable_conflict_resolution = false;
        cfg.enable_multihop_recall = true;
        let engine = HaroEngine::in_memory(cfg, mock.clone(), mock.clone()).unwrap();
        engine
            .remember_structured("Rust 2021 tips.", "Rust 2021 tips.", &["Rust".into()])
            .unwrap();

        let r1 = engine.recall("Rust tips").await.unwrap();
        assert!(!r1.trace.multihop_triggered);
        assert_eq!(r1.trace.llm_calls, 3);

        let r2 = engine.recall("Rust tips").await.unwrap();
        assert!(!r2.trace.multihop_triggered);
        assert_eq!(r2.trace.llm_calls, 3);

        // Update missing ID fails with NotFound
        assert!(matches!(
            engine.update(9999, "new text").await,
            Err(HaroError::NotFound(_))
        ));

        // Update active ID #1 supersedes #1 and stores #2
        let up = engine.update(1, "Rust 2024 edition tips.").await.unwrap();
        assert_eq!(up.extracted_count, 1);
        assert!(engine.get_memory(1).is_err());
        assert!(engine.get_memory(up.memories[0].memory.id).is_ok());
    }

    #[tokio::test]
    async fn concurrent_async_engine_stress_test() {
        struct AlwaysValidMock;
        #[async_trait]
        impl LlmBackend for AlwaysValidMock {
            fn model_id(&self) -> &str {
                "stress-mock"
            }
            async fn complete(&self, req: CompletionRequest) -> Result<CompletionResponse> {
                let text = if req.system_prefix.contains("atomic memory extractor") {
                    r#"{"memories": [{"detail": "Concurrent atomic fact.", "summary": "Concurrent fact.", "keywords": ["Concurrency", "Stress"], "turn_indices": [1]}]}"#
                } else if req.system_prefix.contains("conflict resolver") {
                    r#"{"decisions": [{"idx": 0, "action": "ADD", "supersede_ids": []}]}"#
                } else if req.system_prefix.contains("keyword_pool") {
                    r#"{"kw_ids": [1], "keywords": ["Concurrency"]}"#
                } else if req.system_prefix.contains("completeness checker") {
                    r#"{"sufficient": true}"#
                } else {
                    r#"{"matches": [{"id": 1, "confidence": 0.90}]}"#
                };
                Ok(CompletionResponse {
                    text: text.to_string(),
                    usage: TokenUsage {
                        prompt_tokens: 100,
                        cached_tokens: 80,
                        completion_tokens: 20,
                    },
                    latency_ms: 1,
                })
            }
        }

        let mock = Arc::new(AlwaysValidMock);
        let engine = Arc::new(
            HaroEngine::in_memory(HaroConfig::default(), mock.clone(), mock.clone()).unwrap(),
        );

        let mut tasks = Vec::new();
        for i in 0..16usize {
            let eng = engine.clone();
            tasks.push(tokio::spawn(async move {
                let r = eng
                    .remember(
                        &RememberRequest::from_text(format!("Concurrent fact #{i}"))
                            .with_source_id(format!("src_{i}")),
                    )
                    .await
                    .unwrap();
                assert_eq!(r.extracted_count, 1);
                let _ = eng.recall("Concurrency test").await.unwrap();
                let _ = eng.stats().unwrap();
                if i % 4 == 0 {
                    let _ = eng.forget(r.memories[0].memory.id).unwrap();
                }
            }));
        }
        for t in tasks {
            t.await.expect("async task must not panic");
        }
        let st = engine.stats().unwrap();
        assert_eq!(st.active_memories + st.tombstoned_memories, 16);
        assert_eq!(st.tombstoned_memories, 4);
        let _ = engine.compact().unwrap();
    }

    #[tokio::test]
    async fn conflict_resolution_deterministic_timestamp_guard_blocks_older_superseding_newer() {
        // Even if the LLM erroneously returns UPDATE with older candidate -> newer existing memory,
        // the deterministic Rust event_time guard MUST strip the newer ID from supersede_ids!
        assert!(
            parse_event_time_key("2023/05/26 (Fri) 09:00")
                < parse_event_time_key("2023/05/28 (Sun) 14:30")
        );
        assert!(
            parse_event_time_key("1:56 pm on 8 May, 2023")
                < parse_event_time_key("10:30 am on 14 May, 2023")
        );

        let mock = Arc::new(ScriptedMockBackend::new(vec![
            r#"{"memories": [{
                "detail": "User went to Hawaii for family trip.",
                "summary": "User went to Hawaii for family trip.",
                "keywords": ["family trip", "vacation", "Hawaii"],
                "turn_indices": [1]
            }]}"#,
            // LLM hallucinates UPDATE trying to supersede newer memory #1
            r#"{"decisions": [{"idx": 0, "action": "UPDATE", "supersede_ids": [1]}]}"#,
        ]));
        let mut cfg = HaroConfig::default();
        cfg.enable_conflict_resolution = true;
        cfg.enable_multihop_recall = false;
        let engine = HaroEngine::in_memory(cfg, mock.clone(), mock.clone()).unwrap();

        // Store the NEWER memory first (simulating parallel out-of-order ingestion)
        engine
            .remember_structured_with_meta(
                "User went to Paris for the most recent family trip.",
                "User went to Paris for family trip.",
                &["family trip".into(), "vacation".into(), "Paris".into()],
                Some("s_new"),
                Some("2023/05/28 (Sun) 14:30"),
            )
            .unwrap();

        let res = engine
            .remember(
                &RememberRequest::from_text("We went to Hawaii for our family trip.")
                    .with_source_id("s_old")
                    .with_session_time("2023/05/26 (Fri) 09:00"),
            )
            .await
            .unwrap();

        // Deterministic timestamp guard must protect newer memory #1 AND convert stale UPDATE -> SKIP!
        assert!(res.superseded_ids.is_empty());
        assert_eq!(res.skipped_duplicates, 1);
        assert_eq!(res.extracted_count, 0);
        assert!(engine.get_memory(1).is_ok());

        // Verify CJK, 12-hour am/pm (spaced & spaceless), and multi-byte interior chars
        assert!(
            parse_event_time_key("2026年5月8日 09:00")
                < parse_event_time_key("2026年12月18日 18:15")
        );
        assert!(
            parse_event_time_key("2023-05-28 10:00 am")
                < parse_event_time_key("2023-05-28 2:30 pm")
        );
        assert_eq!(
            parse_event_time_key("1:56pm on 8 May, 2023"),
            Some((2023, 5, 8, 13, 56))
        );
        assert_eq!(parse_event_time_key("9am–10am a中b Q1—Q2"), None);
    }

    #[tokio::test]
    async fn recall_expands_active_session_siblings_within_budget_and_skips_tombstoned_or_coarse_tags() {
        let mock = Arc::new(ScriptedMockBackend::new(vec![
            r#"{"kw_ids": [1], "keywords": ["kitchen"]}"#,
            // Primary recall matches ONLY memory #1 (from session_k)
            r#"{"matches": [{"id": 1, "confidence": 0.92}]}"#,
        ]));
        let mut cfg = HaroConfig::default();
        cfg.enable_conflict_resolution = false;
        cfg.enable_multihop_recall = false;
        cfg.expand_session_siblings = true;
        let engine = HaroEngine::in_memory(cfg, mock.clone(), mock.clone()).unwrap();

        // Session `session_k` has 3 memories: #1 matched, #2 active sibling, #3 forgotten sibling
        let m1 = engine
            .remember_structured_with_meta(
                "User fixed kitchen garbage disposal.",
                "Fixed kitchen garbage disposal.",
                &["kitchen".into(), "disposal".into()],
                Some("session_k"),
                None,
            )
            .unwrap();
        let m2 = engine
            .remember_structured_with_meta(
                "User bought a new bamboo utensil holder to keep granite countertops clutter-free.",
                "Bought bamboo utensil holder for granite countertops.",
                &["utensil holder".into(), "countertop".into()],
                Some("session_k"),
                None,
            )
            .unwrap();
        let m3 = engine
            .remember_structured_with_meta(
                "Outdated kitchen note that was forgotten.",
                "Outdated kitchen note.",
                &["outdated".into()],
                Some("session_k"),
                None,
            )
            .unwrap();
        engine.forget(m3.memory.id).unwrap();

        let rec = engine.recall("Any tips to keep my kitchen clean?").await.unwrap();
        let ids: Vec<i64> = rec.memories.iter().map(|m| m.memory_id).collect();
        assert_eq!(ids, vec![m1.memory.id, m2.memory.id]);
        assert!(
            !ids.contains(&m3.memory.id),
            "tombstoned sibling must NEVER be resurrected"
        );
        assert!(rec.memories[1].confidence <= 0.65);
        // Zero extra LLM calls for sibling expansion (only 1 kw call + 1 detail call)
        assert_eq!(rec.trace.llm_calls, 2);
    }

    #[test]
    fn attach_verbatim_turns_preserves_long_assistant_reply_and_remaps_window_indices() {
        // Turn 1 > 1,500 chars + Turn 2 = 6,000-char assistant reply: Turn 2 MUST NOT be dropped!
        let t1 = SessionTurn {
            role: "user".into(),
            content: "Please recommend places to visit in Orlando. ".repeat(40),
        };
        let t2 = SessionTurn {
            role: "assistant".into(),
            content: format!(
                "1. ICON Park. {} 8. Sugar Factory Orlando is famous for its desserts.",
                "Detailed recommendation paragraph. ".repeat(150)
            ),
        };
        let turns = vec![t1, t2];
        let grounded = attach_verbatim_turns(
            "Assistant recommended Orlando spots.",
            "Assistant recommended Orlando spots.".chars().count(),
            &turns,
            &[1, 2],
            Some((1, 2)),
            1,
            false,
        );
        assert!(grounded.contains("[Turn 1 | user]:"));
        assert!(
            grounded.contains("[Turn 2 | assistant]:"),
            "long Turn 2 assistant reply must be trimmed to fit, never dropped"
        );
        assert!(grounded.contains("Sugar Factory Orlando"));

        // Window-relative renumbering `[1, 2]` on Window 2 (turns 5..=6) must remap to `[5, 6]`,
        // NEVER cross-contaminating with Window 1 turns `[1, 2]`!
        let multi: Vec<SessionTurn> = (1..=6)
            .map(|i| SessionTurn {
                role: if i % 2 == 1 { "user" } else { "assistant" }.into(),
                content: format!("Unique content for global turn #{i}"),
            })
            .collect();
        let win2_grounded = attach_verbatim_turns(
            "Win2 fact.",
            "Win2 fact.".chars().count(),
            &multi,
            &[1, 2],
            Some((5, 6)),
            2,
            false,
        );
        assert!(win2_grounded.contains("global turn #5"));
        assert!(win2_grounded.contains("global turn #6"));
        assert!(!win2_grounded.contains("global turn #1"));

        // Single-blob daily log split into N>1 atomic memories must NOT stamp the entire blob
        // onto every split memory (avoids N× Op-Log bloat & cross-topic pollution).
        let daily_log = vec![SessionTurn {
            role: "user".into(),
            content: "Topic A: Market report. Topic B: Badminton court booking. ".repeat(60),
        }];
        let split_single = attach_verbatim_turns(
            "Topic A: Market report summary.",
            "Topic A: Market report summary.".chars().count(),
            &daily_log,
            &[1],
            Some((1, 1)),
            5,
            false,
        );
        assert_eq!(split_single, "Topic A: Market report summary.");

        // Concise single-turn note extracted into 1 memory of similar length skips redundant echo.
        let concise_note = vec![SessionTurn {
            role: "user".into(),
            content: "User filed Chinese invention patent 2026120425789 on 2026-12-15 and paid 950 CNY.".into(),
        }];
        let concise_raw = "Filed Chinese invention patent 2026120425789 on 2026-12-15; paid 950 CNY filing fee.";
        let concise_out = attach_verbatim_turns(
            concise_raw,
            concise_raw.chars().count(),
            &concise_note,
            &[1],
            Some((1, 1)),
            1,
            false,
        );
        assert!(!concise_out.contains("Source turns:"));

        // Synthetic `[session_time] ` prefix must NOT trick the 70% heuristic into dropping
        // verbatim grounding on a short lossy extraction!
        let short_lossy_note = vec![SessionTurn {
            role: "user".into(),
            content: "Server rack code ZX-9941 in room B2.".into(),
        }];
        let lossy_raw = "Server in room B2.";
        let anchored_lossy = format!("[2026-12-19 22:00:00] {lossy_raw}");
        let lossy_out = attach_verbatim_turns(
            &anchored_lossy,
            lossy_raw.chars().count(),
            &short_lossy_note,
            &[1],
            Some((1, 1)),
            1,
            false,
        );
        assert!(lossy_out.contains("ZX-9941"));

        // Long single-turn note compressed into 1 concise memory still preserves verbatim source.
        let long_note = vec![SessionTurn {
            role: "user".into(),
            content: "Detailed specification item with exact constants and parameters. ".repeat(20),
        }];
        let long_out = attach_verbatim_turns(
            "Stored specification summary.",
            "Stored specification summary.".chars().count(),
            &long_note,
            &[1],
            Some((1, 1)),
            1,
            false,
        );
        assert!(long_out.contains("Source turns:"));
    }

    #[test]
    fn cap_to_main_budget_degrades_gracefully_without_dropping_aggregation_hits() {
        let mk = |id: i64| RecalledMemory {
            memory_id: id,
            memory_kind: MemoryKind::Episodic,
            subject: None,
            granularity: ReturnedGranularity::Detail,
            content: format!(
                "Resolved fact #{id}.\nSource turns:\n[Turn 1 | assistant]: {}",
                "verbose filler text ".repeat(120)
            ),
            summary: format!("Concise summary #{id}."),
            detail: format!("Resolved fact #{id}."),
            confidence: 0.9 - (id as f32) * 0.01,
            keywords: vec!["agg".into()],
            source_id: Some(format!("s{id}")),
            event_time: None,
        };
        let capped = cap_to_main_budget(vec![mk(1), mk(2), mk(3), mk(4)], 900);
        // Memory #1 keeps full detail; #2-#4 gracefully degrade to base_detail/summary instead of dropping!
        assert_eq!(capped.len(), 4);
        assert!(capped[0].content.contains("Source turns:"));
        assert!(capped[1].content.contains("Resolved fact #2") || capped[1].content.contains("Concise summary #2"));
        assert!(capped[3].content.contains("Resolved fact #4") || capped[3].content.contains("Concise summary #4"));
    }

    #[tokio::test]
    async fn dual_stream_extraction_null_tolerant_dedupe_caps_and_assistant_free_profile_turns() {
        let mock = Arc::new(ScriptedMockBackend::new(vec![
            // Null-tolerant JSON with stringified turn_indices, 4 profiles (capped at 3!),
            // 1 duplicate episodic (no assistant turn -> dropped!), and 1 assistant-turn episodic (kept!)
            r#"{
                "profiles": [
                    {
                        "subject": "I",
                        "detail": "User loves cooking beef stew and slow-cooker yogurt.",
                        "summary": "User enjoys beef stew and slow-cooker yogurt.",
                        "keywords": ["beef stew", "slow cooker", "yogurt"],
                        "turn_indices": ["1", 2, "3"]
                    },
                    {
                        "subject": null,
                        "detail": "User prefers concise Rust code without unsafe.",
                        "summary": "Prefers safe concise Rust.",
                        "keywords": null,
                        "turn_indices": null
                    },
                    {
                        "subject": "John",
                        "detail": "John is a classical music fan who enjoys Vivaldi.",
                        "summary": "John enjoys classical music and Vivaldi.",
                        "keywords": ["John", "classical music"],
                        "turn_indices": [1]
                    },
                    {
                        "subject": "user",
                        "detail": "Fourth profile must be dropped by MAX_PROFILES_PER_SESSION=3.",
                        "summary": "Fourth profile dropped.",
                        "keywords": ["fourth"],
                        "turn_indices": [1]
                    }
                ],
                "memories": [
                    {
                        "detail": "User enjoys beef stew and slow-cooker yogurt.",
                        "summary": "User enjoys beef stew and slow-cooker yogurt.",
                        "keywords": ["beef stew", "yogurt"],
                        "turn_indices": [1, 3]
                    },
                    {
                        "detail": "Assistant recommended 3 slow-cooker recipes.",
                        "summary": "Assistant recommended slow-cooker recipes.",
                        "keywords": ["slow cooker", "recipes"],
                        "turn_indices": [1, 2]
                    }
                ]
            }"#,
        ]));
        let mut cfg = HaroConfig::default();
        cfg.enable_conflict_resolution = false;
        cfg.enable_multihop_recall = false;
        let engine = HaroEngine::in_memory(cfg, mock.clone(), mock.clone()).unwrap();

        let resp = engine
            .remember(&RememberRequest {
                turns: vec![
                    SessionTurn {
                        role: "user".into(),
                        content: "I love making beef stew on weekends.".into(),
                    },
                    SessionTurn {
                        role: "assistant".into(),
                        content: format!("Here are 10 giant recipes: {}", "long assistant wall ".repeat(200)),
                    },
                    SessionTurn {
                        role: "user".into(),
                        content: "Also I make yogurt in my slow cooker every week.".into(),
                    },
                ],
                session_time: Some("2026-06-01".into()),
                source_id: Some("cook_sess".into()),
                max_memories: Some(2), // Separate cap: 3 profiles MUST NOT steal from max_memories=2!
            })
            .await
            .unwrap();

        // 3 profiles + 1 kept episodic = 4 total; 1 duplicate episodic skipped; 4th profile capped
        assert_eq!(resp.skipped_duplicates, 1);
        let profs: Vec<_> = resp
            .memories
            .iter()
            .filter(|m| m.memory.memory_kind == MemoryKind::Profile)
            .collect();
        let eps: Vec<_> = resp
            .memories
            .iter()
            .filter(|m| m.memory.memory_kind == MemoryKind::Episodic)
            .collect();
        assert_eq!(profs.len(), 3, "profiles capped at MAX_PROFILES_PER_SESSION=3");
        assert_eq!(eps.len(), 1, "duplicate episodic dropped, assistant-turn episodic preserved");

        // Profile #1 had turn_indices ["1", 2, "3"] where turn 2 is assistant -> profile_mode MUST skip turn 2!
        assert_eq!(profs[0].memory.subject.as_deref(), Some("user"));
        assert!(profs[0].memory.detail_content.contains("[Turn 1 | user]:"));
        assert!(profs[0].memory.detail_content.contains("[Turn 3 | user]:"));
        assert!(
            !profs[0].memory.detail_content.contains("[Turn 2 | assistant]:"),
            "profile_mode must NEVER attach assistant walls of text"
        );
        // Profile #2 had null subject & null keywords -> canonicalized cleanly
        assert_eq!(profs[1].memory.subject.as_deref(), Some("user"));
        assert!(!profs[1].memory.keywords.is_empty());
        // Profile #3 preserved proper noun subject "John"
        assert_eq!(profs[2].memory.subject.as_deref(), Some("John"));
        // Episodic item still keeps assistant turn verbatim
        assert!(eps[0].memory.detail_content.contains("[Turn 2 | assistant]:"));

        // Verify single-object conditional parsing fallback
        let (p_single, m_single) = parse_session_extraction(serde_json::json!({
            "subject": "Caroline",
            "detail": "Caroline paints watercolor landscapes.",
            "summary": "Caroline paints watercolors.",
            "keywords": ["Caroline", "watercolor"]
        }));
        assert_eq!(p_single.len(), 1);
        assert!(m_single.is_empty());
        let (p_ep, m_ep) = parse_session_extraction(serde_json::json!({
            "detail": "Event detail.",
            "summary": "Event summary.",
            "keywords": ["event"]
        }));
        assert!(p_ep.is_empty());
        assert_eq!(m_ep.len(), 1);
    }

    #[tokio::test]
    async fn update_profile_demotion_guard_preserves_profile_kind_and_subject() {
        let mock = Arc::new(ScriptedMockBackend::new(vec![
            // LLM accidentally returns profiles: [] and puts the single replacement in memories!
            r#"{"profiles": [], "memories": [{
                "detail": "John now works at Anthropic as a staff researcher.",
                "summary": "John works at Anthropic as a staff researcher.",
                "keywords": ["John", "Anthropic", "researcher"],
                "turn_indices": [1]
            }]}"#,
        ]));
        let mut cfg = HaroConfig::default();
        cfg.enable_conflict_resolution = false;
        let engine = HaroEngine::in_memory(cfg, mock.clone(), mock.clone()).unwrap();

        let p1 = engine
            .remember_structured_typed(
                MemoryKind::Profile,
                Some("John"),
                "John works at Meta.",
                "John works at Meta.",
                &["John".into(), "Meta".into()],
                Some("s1"),
                Some("2025-01-01"),
            )
            .unwrap();

        let updated = engine
            .update(p1.memory.id, "John moved to Anthropic as a staff researcher.")
            .await
            .unwrap();
        assert_eq!(updated.memories.len(), 1);
        assert_eq!(
            updated.memories[0].memory.memory_kind,
            MemoryKind::Profile,
            "Profile-Demotion Guard must keep MemoryKind::Profile"
        );
        assert_eq!(
            updated.memories[0].memory.subject.as_deref(),
            Some("John"),
            "Profile-Demotion Guard must preserve canonical subject"
        );
        let st = engine.stats().unwrap();
        assert_eq!(st.profile_memories, 1);
        assert_eq!(st.tombstoned_memories, 1);
    }

    #[tokio::test]
    async fn cross_stream_non_subject_conflict_resolution_avoids_name_spam_and_kills_zombie_profiles() {
        let mock = Arc::new(ScriptedMockBackend::new(vec![
            // Call 1: Episodic event sharing ONLY subject keyword "John" (non_subj_ov=0, total_ov=1)
            // -> MUST NOT trigger a conflict LLM call!
            r#"{"profiles": [], "memories": [{
                "detail": "John visited the farmer's market on Sunday.",
                "summary": "John visited farmer's market.",
                "keywords": ["John", "market"],
                "turn_indices": [1]
            }]}"#,
            // Call 2: Episodic event sharing non-subject keyword "Meta" with John's Profile
            // -> MUST trigger conflict LLM call and supersede Zombie Profile #1!
            r#"{"profiles": [], "memories": [{
                "detail": "John quit Meta today.",
                "summary": "John quit Meta.",
                "keywords": ["John", "Meta", "resigned"],
                "turn_indices": [1]
            }]}"#,
            // Call 3: Conflict resolution response superseding Profile #1
            r#"{"decisions": [{"idx": 0, "action": "UPDATE", "supersede_ids": [1]}]}"#,
        ]));
        let mut cfg = HaroConfig::default();
        cfg.enable_conflict_resolution = true;
        cfg.enable_multihop_recall = false;
        let engine = HaroEngine::in_memory(cfg, mock.clone(), mock.clone()).unwrap();

        let prof = engine
            .remember_structured_typed(
                MemoryKind::Profile,
                Some("John"),
                "John works at Meta.",
                "John works at Meta.",
                &["John".into(), "Meta".into()],
                Some("s1"),
                Some("2025-01-01"),
            )
            .unwrap();
        assert_eq!(prof.memory.id, 1);

        // Session 2: entity-name-only overlap ("John") -> ZERO conflict LLM call!
        let r2 = engine
            .remember(
                &RememberRequest::from_text("John went to the farmer's market.")
                    .with_source_id("s2")
                    .with_session_time("2025-02-01"),
            )
            .await
            .unwrap();
        assert!(r2.superseded_ids.is_empty());
        assert_eq!(
            mock.seen_prefixes.lock().unwrap().len(),
            1,
            "entity-name-only overlap must NOT invoke conflict resolver"
        );

        // Session 3: non-subject keyword "Meta" overlaps Profile #1 -> triggers conflict resolver & kills Zombie Profile!
        let r3 = engine
            .remember(
                &RememberRequest::from_text("John quit Meta today.")
                    .with_source_id("s3")
                    .with_session_time("2025-06-01"),
            )
            .await
            .unwrap();
        assert_eq!(r3.superseded_ids, vec![1]);
        assert!(engine.get_memory(1).is_err(), "zombie profile must be tombstoned");
    }

    #[tokio::test]
    async fn five_phase_recall_auto_policy_zero_tax_on_factual_and_profile_direct_on_personalization() {
        let mock = Arc::new(ScriptedMockBackend::new(vec![
            // Recall 1 (Factual + Channel A hit): 1 kw + 1 detail = ONLY 2 LLM calls (0 Channel B calls!)
            r#"{"intent": "factual", "clue_axes": [], "kw_ids": [2], "keywords": ["PostgreSQL"]}"#,
            r#"{"matches": [{"id": 2, "confidence": 0.95}]}"#,
            // Recall 2 (Personalization + 0 keywords -> Channel B hit >= 0.75 -> ProfileDirect, suppresses SummaryFallbackScan!)
            r#"{"intent": "personalization", "clue_axes": ["conferences", "research"], "kw_ids": [], "keywords": []}"#,
            r#"{"matches": [{"id": 1, "confidence": 0.88}]}"#,
            // Recall 3 (Aggregation + 0 keywords -> Phase 4 Channel B hits 0.99, MUST STILL run SummaryFallbackScan!)
            r#"{"intent": "aggregation", "clue_axes": [], "kw_ids": [], "keywords": []}"#,
            r#"{"matches": [{"id": 1, "confidence": 0.99}]}"#,
            r#"{"matches": [{"id": 2, "confidence": 0.86}]}"#,
            // Recall 4 (Factual + 0 keywords -> Phase 4 Pre-Fallback Channel B hits 0.92 >= 0.90 -> ProfileDirect!)
            r#"{"intent": "factual", "clue_axes": [], "kw_ids": [], "keywords": []}"#,
            r#"{"matches": [{"id": 1, "confidence": 0.92}]}"#,
        ]));
        let mut cfg = HaroConfig::default();
        cfg.profile_scan_policy = ProfileScanPolicy::Auto;
        cfg.parallel_profile_scan = true;
        cfg.enable_multihop_recall = false;
        let engine = HaroEngine::in_memory(cfg, mock.clone(), mock.clone()).unwrap();

        engine
            .remember_structured_typed(
                MemoryKind::Profile,
                Some("user"),
                "User is a medical deep learning researcher focused on radiology.",
                "Medical deep learning researcher in radiology.",
                &["radiology".into()],
                Some("s_prof"),
                None,
            )
            .unwrap();
        engine
            .remember_structured(
                "Migrated billing database to PostgreSQL 16.",
                "Migrated billing DB to PostgreSQL 16.",
                &["PostgreSQL".into()],
            )
            .unwrap();

        // 1) Factual with Channel A hit -> ZERO Channel B calls!
        let rec1 = engine.recall("What DB runs billing?").await.unwrap();
        assert_eq!(rec1.trace.route, Some(RecallRoute::DetailDirect));
        assert_eq!(rec1.trace.llm_calls, 2, "Auto policy must have 0% RPM tax on Factual hits");
        assert_eq!(rec1.memories.len(), 1);
        assert_eq!(rec1.memories[0].memory_id, 2);

        // 2) Personalization with 0 keywords -> Channel B hits 0.88 -> ProfileDirect (no SummaryFallbackScan!)
        let rec2 = engine
            .recall("Which conferences should I submit papers to?")
            .await
            .unwrap();
        assert_eq!(rec2.trace.route, Some(RecallRoute::ProfileDirect));
        assert_eq!(rec2.trace.fallback_reason, Some(FallbackReason::None));
        assert_eq!(rec2.trace.llm_calls, 2);
        assert_eq!(rec2.memories.len(), 1);
        assert_eq!(rec2.memories[0].memory_id, 1);

        // 3) Aggregation NEVER suppresses SummaryFallbackScan even when Channel B returns 0.99!
        let rec3 = engine.recall("List all my projects and research.").await.unwrap();
        assert_eq!(rec3.trace.route, Some(RecallRoute::SummaryFallbackScan));
        assert_eq!(rec3.memories.len(), 2);
        assert_eq!(rec3.memories[0].memory_kind, MemoryKind::Profile);

        // 4) Factual 0-keyword misclassification caught by Phase 4 Pre-Fallback Channel B (>= 0.90)
        let rec4 = engine.recall("What is my research field?").await.unwrap();
        assert_eq!(rec4.trace.route, Some(RecallRoute::ProfileDirect));
        assert_eq!(rec4.memories.len(), 1);
        assert_eq!(rec4.memories[0].memory_id, 1);
    }

    #[tokio::test]
    async fn join2_fail_fast_propagates_step2a_error_and_degrades_channel_b_error_gracefully() {
        struct FailChannelBMock;
        #[async_trait]
        impl LlmBackend for FailChannelBMock {
            fn model_id(&self) -> &str {
                "fail-b-mock"
            }
            async fn complete(&self, req: CompletionRequest) -> Result<CompletionResponse> {
                if req.system_prefix.contains("<profile_block>") {
                    return Err(HaroError::Backend("transient channel B error".into()));
                }
                let text = if req.system_prefix.contains("<keyword_pool>") {
                    r#"{"intent": "personalization", "clue_axes": [], "kw_ids": [1], "keywords": ["diet"]}"#
                } else {
                    r#"{"matches": [{"id": 2, "confidence": 0.91}]}"#
                };
                Ok(CompletionResponse {
                    text: text.to_string(),
                    usage: TokenUsage {
                        prompt_tokens: 50,
                        cached_tokens: 40,
                        completion_tokens: 10,
                    },
                    latency_ms: 1,
                })
            }
        }

        let mut cfg = HaroConfig::default();
        cfg.parallel_profile_scan = true;
        cfg.enable_multihop_recall = false;
        let mock_b: Arc<dyn LlmBackend> = Arc::new(FailChannelBMock);
        let engine = HaroEngine::in_memory(cfg, mock_b.clone(), mock_b).unwrap();
        engine
            .remember_structured_typed(
                MemoryKind::Profile,
                Some("user"),
                "User is vegetarian.",
                "Vegetarian.",
                &["diet".into()],
                None,
                None,
            )
            .unwrap();
        engine
            .remember_structured(
                "Cooked vegetable curry for dinner.",
                "Cooked veggie curry.",
                &["diet".into()],
            )
            .unwrap();

        let rec = engine.recall("Suggest a dinner recipe").await.unwrap();
        assert_eq!(rec.memories.len(), 1);
        assert_eq!(rec.memories[0].memory_id, 2);

        // Direct unit test of Join2FailFast failing fast on Step 2A Err
        let fail_a = async { Err::<usize, HaroError>(HaroError::Backend("step2a failed".into())) };
        let slow_b = async { Ok::<usize, HaroError>(42) };
        let res = Join2FailFast::new(fail_a, slow_b).await;
        assert!(res.is_err());
    }

    #[tokio::test]
    async fn sql_subject_profile_join_excludes_user_and_1byte_ascii_but_keeps_cjk_and_proper_nouns() {
        let mock = Arc::new(ScriptedMockBackend::new(vec![
            // Recall 1: selects "John" (kw_id 1 from episodic) + "a" + "user"
            // -> SQL Subject Join must pull Profile #2 (subject="John") WITHOUT pulling Profile #3 (subject="user")!
            r#"{"intent": "factual", "clue_axes": [], "kw_ids": [1], "keywords": ["John", "user", "a"]}"#,
            r#"{"matches": [{"id": 2, "confidence": 0.94}]}"#,
            // Recall 2: selects 1-char CJK "李" -> UTF-8 len=3 >= 2 -> pulls Profile #4 (subject="李")!
            r#"{"intent": "factual", "clue_axes": [], "kw_ids": [], "keywords": ["李"]}"#,
            r#"{"matches": [{"id": 4, "confidence": 0.93}]}"#,
        ]));
        let mut cfg = HaroConfig::default();
        cfg.profile_scan_policy = ProfileScanPolicy::Off; // Isolate SQL Subject Join strictly!
        cfg.enable_multihop_recall = false;
        let engine = HaroEngine::in_memory(cfg, mock.clone(), mock.clone()).unwrap();

        // #1 Episodic tagged with "John"
        engine
            .remember_structured("John attended a workshop.", "John workshop.", &["John".into()])
            .unwrap();
        // #2 Profile with subject="John" but NOT tagged with keyword "John"!
        engine
            .remember_structured_typed(
                MemoryKind::Profile,
                Some("John"),
                "John loves baroque violin concertos.",
                "John loves baroque violin.",
                &["violin".into()],
                None,
                None,
            )
            .unwrap();
        // #3 Profile with subject="user" (must NOT be joined by keyword "user"!)
        engine
            .remember_structured_typed(
                MemoryKind::Profile,
                Some("user"),
                "User prefers tea.",
                "Prefers tea.",
                &["tea".into()],
                None,
                None,
            )
            .unwrap();
        // #4 Profile with 1-char CJK subject="李"
        engine
            .remember_structured_typed(
                MemoryKind::Profile,
                Some("李"),
                "李老师擅长微积分教学。",
                "李老师擅长微积分。",
                &["微积分".into()],
                None,
                None,
            )
            .unwrap();

        let rec1 = engine.recall("What music does John like?").await.unwrap();
        // Candidate set had #1 (from kw "John") + #2 (from SQL Subject Join "john"), NOT #3!
        assert_eq!(rec1.trace.candidate_count, 2);
        assert_eq!(rec1.memories.len(), 1);
        assert_eq!(rec1.memories[0].memory_id, 2);

        let rec2 = engine.recall("李老师教什么？").await.unwrap();
        assert_eq!(rec2.trace.candidate_count, 1);
        assert_eq!(rec2.memories[0].memory_id, 4);
    }

    #[tokio::test]
    async fn pass2_hub_intersection_routes_tier1_before_full_union_and_never_double_scans_profiles() {
        let mock = Arc::new(ScriptedMockBackend::new(vec![
            // Pass 1: selects hub keyword "John" (kw_id=1, 16 active hits!)
            r#"{"intent": "factual", "clue_axes": [], "kw_ids": [1], "keywords": ["John"]}"#,
            r#"{"matches": [{"id": 1, "confidence": 0.85}]}"#,
            // Multihop triggers Pass 2 targeting John + Vivaldi
            r#"{"sufficient": false, "followup_query": "John Vivaldi classical music"}"#,
            // Pass 2: selects BOTH hub "John" (kw_id=1) AND new specific keyword "Vivaldi" (kw_id=2)
            // -> Tier 1 intersects (John ∩ Vivaldi) -> ONLY 1 candidate (#16)!
            r#"{"intent": "inferential", "clue_axes": ["baroque"], "kw_ids": [1, 2], "keywords": ["John", "Vivaldi"]}"#,
            r#"{"matches": [{"id": 16, "confidence": 0.96}]}"#,
        ]));
        let mut cfg = HaroConfig::default();
        cfg.profile_scan_policy = ProfileScanPolicy::AlwaysParallel;
        cfg.enable_multihop_recall = true;
        let engine = HaroEngine::in_memory(cfg, mock.clone(), mock.clone()).unwrap();

        // Seed 15 generic memories under hub "John"
        for i in 1..=15 {
            engine
                .remember_structured(
                    &format!("John did generic activity #{i}."),
                    &format!("John activity #{i}."),
                    &["John".into()],
                )
                .unwrap();
        }
        // Memory #16 has BOTH "John" and "Vivaldi"
        engine
            .remember_structured(
                "John listened to Vivaldi Four Seasons all evening.",
                "John loves Vivaldi.",
                &["John".into(), "Vivaldi".into()],
            )
            .unwrap();

        let rec = engine.recall("Would John enjoy Baroque music?").await.unwrap();
        assert!(rec.trace.multihop_triggered);
        let ids: Vec<i64> = rec.memories.iter().map(|m| m.memory_id).collect();
        assert!(ids.contains(&1) && ids.contains(&16));
        // Verify Pass 2 detail comparison prompt only saw candidate id=16 (Tier 1 intersection, NOT all 16!)
        let seen = mock.seen_prefixes.lock().unwrap();
        let last_call_idx = seen.len() - 1;
        assert_eq!(last_call_idx, 4, "no Channel B call on Pass 2 or empty profile blocks");
    }

    #[tokio::test]
    async fn siblings_prioritize_turn1_lower_conf_floor_and_group_adjacent_to_parent() {
        let mock = Arc::new(ScriptedMockBackend::new(vec![
            r#"{"intent": "personalization", "clue_axes": [], "kw_ids": [3, 4], "keywords": ["yogurt", "other"]}"#,
            // Primary hits: #3 (s_cook, conf=0.56 — below old 0.60 cliff!) and #4 (s_other, conf=0.52)
            r#"{"matches": [{"id": 3, "confidence": 0.56}, {"id": 4, "confidence": 0.52}]}"#,
        ]));
        let mut cfg = HaroConfig::default();
        cfg.enable_multihop_recall = false;
        cfg.expand_session_siblings = true;
        cfg.profile_scan_policy = ProfileScanPolicy::Off;
        let engine = HaroEngine::in_memory(cfg, mock.clone(), mock.clone()).unwrap();

        // Session s_cook: Turn 1 (#1 beef stew), Turn 2 (#2 filler), Turn 3 (#3 yogurt)
        engine
            .remember_structured_with_meta(
                "Turn 1: User loves beef stew.",
                "Beef stew.",
                &["stew".into()],
                Some("s_cook"),
                None,
            )
            .unwrap();
        engine
            .remember_structured_with_meta(
                "Turn 2: User cleaned the stove.",
                "Cleaned stove.",
                &["stove".into()],
                Some("s_cook"),
                None,
            )
            .unwrap();
        engine
            .remember_structured_with_meta(
                "Turn 3: User makes slow-cooker yogurt.",
                "Slow-cooker yogurt.",
                &["yogurt".into()],
                Some("s_cook"),
                None,
            )
            .unwrap();
        // Session s_other: #4
        engine
            .remember_structured_with_meta(
                "Other session note.",
                "Other note.",
                &["other".into()],
                Some("s_other"),
                None,
            )
            .unwrap();

        let rec = engine.recall("Cooking recommendations").await.unwrap();
        let ids: Vec<i64> = rec.memories.iter().map(|m| m.memory_id).collect();
        // Primary #3 (s_cook) MUST be immediately followed by its siblings (#1, #2 in id ASC) BEFORE #4 (s_other)!
        assert_eq!(ids, vec![3, 1, 2, 4]);
    }

    #[tokio::test]
    async fn kw_ids_union_and_multi_block_intent_precedence_and_pass2_tier2_fallthrough() {
        let mock = Arc::new(ScriptedMockBackend::new(vec![
            // Recall 1: Block 1 has kw_id 1 ("Rust") & kw_id 2 ("SQLite"):
            // LLM emits text "Rust" AND valid kw_id 2 -> union MUST keep BOTH 1 and 2!
            r#"{"intent": "factual", "clue_axes": [], "kw_ids": [2], "keywords": ["Rust"]}"#,
            r#"{"matches": [{"id": 1, "confidence": 0.90}, {"id": 2, "confidence": 0.88}]}"#,
        ]));
        let mut cfg = HaroConfig::default();
        cfg.enable_multihop_recall = false;
        cfg.profile_scan_policy = ProfileScanPolicy::Off;
        let engine = HaroEngine::in_memory(cfg, mock.clone(), mock.clone()).unwrap();

        engine
            .remember_structured("Rust async detail.", "Rust summary.", &["Rust".into()])
            .unwrap();
        engine
            .remember_structured("SQLite WAL detail.", "SQLite summary.", &["SQLite".into()])
            .unwrap();

        let rec = engine.recall("Rust and SQLite").await.unwrap();
        assert_eq!(rec.trace.candidate_count, 2, "valid kw_id 2 must NOT be discarded when Rust matched by text");
        assert_eq!(rec.memories.len(), 2);

        // Pass 2 Tier-1 -> Tier-2 fallthrough + Pass 2 new-KW-only Subject-Profile Join:
        let mock2 = Arc::new(ScriptedMockBackend::new(vec![
            // Pass 1: selects hub "John" (kw_id=1, 16 hits!)
            r#"{"intent": "factual", "clue_axes": [], "kw_ids": [1], "keywords": ["John"]}"#,
            r#"{"matches": [{"id": 1, "confidence": 0.85}]}"#,
            // Multihop asks for Dr. Lin (bridge entity)
            r#"{"sufficient": false, "followup_query": "John Dr. Lin music"}"#,
            // Pass 2: selects Pass-1 hub "John" (1) + new keyword "Lin" (2)
            // Tier 1 (John ∩ Lin) has #16 -> Detail comparison rejects #16!
            // -> MUST fall through to Tier 2 (new_kw "Lin" excluding #16, plus Profile subject="Lin" #17)!
            r#"{"intent": "inferential", "clue_axes": ["mentor"], "kw_ids": [1, 2], "keywords": ["John", "Lin"]}"#,
            r#"{"matches": []}"#,
            r#"{"matches": [{"id": 17, "confidence": 0.93}]}"#,
        ]));
        let mut cfg2 = HaroConfig::default();
        cfg2.enable_multihop_recall = true;
        cfg2.profile_scan_policy = ProfileScanPolicy::Off;
        let engine2 = HaroEngine::in_memory(cfg2, mock2.clone(), mock2.clone()).unwrap();
        for i in 1..=15 {
            engine2
                .remember_structured(
                    &format!("John event #{i}."),
                    &format!("John event #{i}."),
                    &["John".into()],
                )
                .unwrap();
        }
        // #16 is in John ∩ Lin (Tier 1)
        engine2
            .remember_structured(
                "John briefly met Lin at a conference.",
                "John met Lin.",
                &["John".into(), "Lin".into()],
            )
            .unwrap();
        // #17 is Profile with subject="Lin" (NOT tagged with "John" or "Lin", found via Pass-2 new-KW Subject Join!)
        engine2
            .remember_structured_typed(
                MemoryKind::Profile,
                Some("Lin"),
                "Lin is a cello professor in Kyoto.",
                "Lin teaches cello in Kyoto.",
                &["cello".into()],
                None,
                None,
            )
            .unwrap();

        let rec2 = engine2.recall("What does John's mentor Lin teach?").await.unwrap();
        assert!(rec2.trace.multihop_triggered);
        let ids2: Vec<i64> = rec2.memories.iter().map(|m| m.memory_id).collect();
        assert!(ids2.contains(&17), "Tier-1 rejection must fall through to Tier-2 + Pass-2 Subject Join");
    }

    #[tokio::test]
    async fn short_profile_never_drops_rich_episodic_and_malformed_element_is_isolated() {
        let mock = Arc::new(ScriptedMockBackend::new(vec![
            r#"{
                "profiles": [
                    {"subject": "user", "detail": "User lives in Austin.", "summary": "User lives in Austin.", "keywords": ["Austin"], "turn_indices": [1]},
                    {"subject": "user", "detail": null, "summary": "Malformed null detail must be skipped cleanly."}
                ],
                "memories": [
                    {"detail": "User lives in Austin and ran a 5K charity race in 20:45 on May 10.", "summary": "User lives in Austin and ran a 5K charity race in 20:45 on May 10.", "keywords": ["Austin", "5K"], "turn_indices": [1]},
                    {"detail": "Malformed missing summary"}
                ]
            }"#,
        ]));
        let mut cfg = HaroConfig::default();
        cfg.enable_conflict_resolution = false;
        cfg.enable_multihop_recall = false;
        let engine = HaroEngine::in_memory(cfg, mock.clone(), mock.clone()).unwrap();

        let resp = engine
            .remember(&RememberRequest::from_text(
                "I live in Austin and ran a 5K charity race in 20:45 on May 10.",
            ))
            .await
            .unwrap();
        // Both valid Profile AND rich Episodic survive (rich episodic NOT dropped by short profile;
        // malformed elements skipped individually without dropping valid entries!)
        assert_eq!(resp.extracted_count, 2);
        assert_eq!(resp.skipped_duplicates, 0);
        assert!(resp
            .memories
            .iter()
            .any(|m| m.memory.memory_kind == MemoryKind::Profile));
        assert!(resp
            .memories
            .iter()
            .any(|m| m.memory.memory_kind == MemoryKind::Episodic && m.memory.summary_content.contains("20:45")));
    }

    #[tokio::test]
    async fn multi_block_intent_precedence_and_hub_dedup_and_profile_tombstone_filtering() {
        // Role-aware mock so exact keyword block count (>=2) never shifts response slots:
        // - Keyword block containing "John": returns Factual + "John"
        // - Keyword block containing "Vivaldi": returns Inferential + ["Vivaldi", "John"] (cross-block echo!)
        // - Channel A detail comparison: returns [] (forces Channel B -> ProfileDirect!)
        // - Channel B profile block scan: returns tombstoned #1 (0.98) + active #2 (0.90) -> #1 MUST be filtered!
        struct MultiBlockMock;
        #[async_trait]
        impl LlmBackend for MultiBlockMock {
            fn model_id(&self) -> &str {
                "multi-block-mock"
            }
            async fn complete(&self, req: CompletionRequest) -> Result<CompletionResponse> {
                let text = if req.system_prefix.contains("<keyword_pool>") {
                    if req.system_prefix.contains("Vivaldi") {
                        r#"{"intent": "inferential", "clue_axes": ["classical"], "kw_ids": [], "keywords": ["Vivaldi", "John"]}"#
                    } else if req.system_prefix.contains("John") {
                        r#"{"intent": "factual", "clue_axes": [], "kw_ids": [], "keywords": ["John"]}"#
                    } else {
                        r#"{"intent": "factual", "clue_axes": [], "kw_ids": [], "keywords": []}"#
                    }
                } else if req.system_prefix.contains("<profile_block>") {
                    r#"{"matches": [{"id": 1, "confidence": 0.98}, {"id": 2, "confidence": 0.90}]}"#
                } else {
                    r#"{"matches": []}"#
                };
                Ok(CompletionResponse {
                    text: text.to_string(),
                    usage: TokenUsage {
                        prompt_tokens: 60,
                        cached_tokens: 50,
                        completion_tokens: 15,
                    },
                    latency_ms: 1,
                })
            }
        }

        let mock: Arc<dyn LlmBackend> = Arc::new(MultiBlockMock);
        let mut cfg = HaroConfig::default();
        cfg.keyword_block_token_limit = 16; // Forces multiple keyword blocks!
        cfg.profile_scan_policy = ProfileScanPolicy::Auto;
        cfg.parallel_profile_scan = false;
        cfg.enable_multihop_recall = false;
        let engine = HaroEngine::in_memory(cfg, mock.clone(), mock).unwrap();

        let p_dead = engine
            .remember_structured_typed(
                MemoryKind::Profile,
                Some("user"),
                "OLD tombstoned profile about heavy metal.",
                "Old heavy metal profile.",
                &["John".into(), "AlphaLongKeywordTokenOne".into()],
                None,
                None,
            )
            .unwrap();
        let p_live = engine
            .remember_structured_typed(
                MemoryKind::Profile,
                Some("user"),
                "User deeply enjoys baroque classical strings.",
                "Enjoys baroque classical strings.",
                &["Vivaldi".into(), "BaroqueLongKeywordTokenTwo".into()],
                None,
                None,
            )
            .unwrap();
        assert!(engine.forget(p_dead.memory.id).unwrap());

        // Verify multiple keyword blocks were actually created
        let kb_count = engine.stats().unwrap().keyword_blocks;
        assert!(kb_count >= 2, "expected >=2 keyword blocks, got {kb_count}");

        let rec = engine.recall("Would I enjoy Vivaldi concerts?").await.unwrap();
        assert_eq!(rec.trace.route, Some(RecallRoute::ProfileDirect));
        assert_eq!(rec.memories.len(), 1);
        assert_eq!(
            rec.memories[0].memory_id, p_live.memory.id,
            "tombstoned profile in append-only prefix MUST be filtered post-LLM"
        );

        // Verify AlwaysParallel filters low-confidence Profile hit (0.65 < 0.75) on Factual intent!
        let mock_ap = Arc::new(ScriptedMockBackend::new(vec![
            r#"{"intent": "factual", "clue_axes": [], "kw_ids": [1], "keywords": ["PostgreSQL"]}"#,
            r#"{"matches": [{"id": 2, "confidence": 0.95}]}"#,
            // Channel B returns Profile #1 with confidence 0.65 (< 0.75 Factual threshold -> filtered out!)
            r#"{"matches": [{"id": 1, "confidence": 0.65}]}"#,
        ]));
        let mut cfg_ap = HaroConfig::default();
        cfg_ap.profile_scan_policy = ProfileScanPolicy::AlwaysParallel;
        cfg_ap.parallel_profile_scan = false;
        cfg_ap.enable_multihop_recall = false;
        let eng_ap = HaroEngine::in_memory(cfg_ap, mock_ap.clone(), mock_ap).unwrap();
        eng_ap
            .remember_structured_typed(
                MemoryKind::Profile,
                Some("user"),
                "User prefers dark themes.",
                "Prefers dark themes.",
                &["theme".into()],
                None,
                None,
            )
            .unwrap();
        eng_ap
            .remember_structured(
                "Production runs PostgreSQL 16.",
                "Runs PostgreSQL 16.",
                &["PostgreSQL".into()],
            )
            .unwrap();
        let rec_ap = eng_ap.recall("What DB runs in production?").await.unwrap();
        assert_eq!(rec_ap.memories.len(), 1);
        assert_eq!(
            rec_ap.memories[0].memory_id, 2,
            "AlwaysParallel must filter out 0.65 profile hit under Factual intent (>=0.75 floor)"
        );
    }

    #[tokio::test]
    async fn ranked_subject_conflict_resolution_promotes_older_high_overlap_profile_past_12() {
        let mock = Arc::new(ScriptedMockBackend::new(vec![
            // Candidate profile updating the OLDEST profile (#1 about Meta) among 15 user profiles
            r#"{"profiles": [{
                "subject": "user",
                "detail": "User left Meta and joined Stripe.",
                "summary": "User now works at Stripe instead of Meta.",
                "keywords": ["Meta", "Stripe", "employer"],
                "turn_indices": [1]
            }], "memories": []}"#,
            // Conflict resolver sees #1 promoted into top 12 by keyword overlap and supersedes it!
            r#"{"decisions": [{"idx": 0, "action": "UPDATE", "supersede_ids": [1]}]}"#,
        ]));
        let mut cfg = HaroConfig::default();
        cfg.enable_conflict_resolution = true;
        cfg.enable_multihop_recall = false;
        let engine = HaroEngine::in_memory(cfg, mock.clone(), mock.clone()).unwrap();

        // Seed OLDEST Profile #1 with keywords ["Meta", "employer"]
        let old_job = engine
            .remember_structured_typed(
                MemoryKind::Profile,
                Some("user"),
                "User works at Meta as an engineer.",
                "Works at Meta.",
                &["Meta".into(), "employer".into()],
                Some("s_old"),
                Some("2024-01-01"),
            )
            .unwrap();
        assert_eq!(old_job.memory.id, 1);

        // Seed 14 NEWER unrelated Profiles for subject="user" (pushing #1 past recency top-12!)
        for i in 2..=15 {
            engine
                .remember_structured_typed(
                    MemoryKind::Profile,
                    Some("user"),
                    &format!("User hobby trait #{i}."),
                    &format!("Hobby trait #{i}."),
                    &[format!("hobby_{i}")],
                    Some(&format!("s_{i}")),
                    Some("2025-01-01"),
                )
                .unwrap();
        }

        let res = engine
            .remember(
                &RememberRequest::from_text("I left Meta and joined Stripe.")
                    .with_source_id("s_new")
                    .with_session_time("2026-01-01"),
            )
            .await
            .unwrap();
        assert_eq!(
            res.superseded_ids,
            vec![1],
            "older high-overlap profile #1 must be promoted into top-12 conflict candidates"
        );
        assert!(engine.get_memory(1).is_err());
    }
}
