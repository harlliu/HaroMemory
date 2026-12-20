use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Instant;

use serde::{Deserialize, Deserializer};

use crate::backend::{extract_json_object, CompletionRequest, LlmBackend};
use crate::calendar::{
    format_iso_date, is_strictly_older, parse_event_time_key, parse_event_time_key_with_precision,
};
use crate::config::{HaroConfig, ProfileScanPolicy};
use crate::error::{HaroError, Result};
use crate::fallback::{
    run_profile_block_scan, run_summary_fallback_with_options, select_sealed_blocks_via_manifest,
    ProfileScanResult, SummaryScanOptions,
};
use crate::prefix::{
    build_consolidation_prompt, build_forget_resolution_prompt, build_keyword_selection_prompt,
    build_multihop_followup_prompt_with_keywords_and_sweep, build_session_extraction_prompt,
};
use crate::router::{
    cap_to_main_budget, dedupe_turns_with_quality, parse_source_turn_blocks, record_turn_quality,
    record_usage, route_candidates, verify_recalled_details_bounded, TurnQualityMap,
};
use crate::storage::{MemoryStore, StagedWindowWrite};
use crate::sync::OpLogSync;
use crate::tokenizer::estimate_tokens;
use crate::types::{
    normalize_subject, BlockKind, BlockMetadata, BlockStatus, CompactionReport, EngineStats,
    FallbackReason, MemoryKind, MemoryRecord, MemoryStatus, PreparedMemory, QueryIntent,
    RecallResponse, RecallRoute, RecallTrace, RecalledMemory, RememberRequest, RememberResponse,
    ReturnedGranularity, SessionTurn, StoredMemory, SyncReport,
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
    #[serde(default)]
    event_time: Option<String>,
}

#[derive(Debug, Deserialize)]
struct IngestionExtraction {
    detail: String,
    summary: String,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    keywords: Vec<String>,
    #[serde(default, deserialize_with = "deserialize_turn_indices")]
    turn_indices: Vec<usize>,
    #[serde(default)]
    event_time: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct ForgetRequestExtraction {
    #[serde(default)]
    target: String,
    #[serde(default)]
    quote: String,
}

fn validate_extracted_event_time(raw: Option<&str>) -> Option<String> {
    let raw = raw.map(str::trim).filter(|s| !s.is_empty())?;
    let ((y, mo, d, h, mi), has_time) = parse_event_time_key_with_precision(raw)?;
    if !has_time {
        Some(format_iso_date(y, mo, d))
    } else {
        Some(format!("{y:04}-{mo:02}-{d:02} {h:02}:{mi:02}"))
    }
}

fn parse_session_extraction(
    val: serde_json::Value,
) -> (
    Vec<ProfileExtraction>,
    Vec<IngestionExtraction>,
    Vec<ForgetRequestExtraction>,
) {
    if val.get("profiles").is_some()
        || val.get("memories").is_some()
        || val.get("forget_requests").is_some()
    {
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
        let forget_requests = val
            .get("forget_requests")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|elem| {
                        serde_json::from_value::<ForgetRequestExtraction>(elem.clone()).ok()
                    })
                    .collect()
            })
            .unwrap_or_default();
        return (profiles, memories, forget_requests);
    }
    if val.get("subject").is_some() {
        if let Ok(single_prof) = serde_json::from_value::<ProfileExtraction>(val.clone()) {
            return (vec![single_prof], Vec::new(), Vec::new());
        }
    }
    if let Ok(single_mem) = serde_json::from_value::<IngestionExtraction>(val) {
        return (Vec::new(), vec![single_mem], Vec::new());
    }
    (Vec::new(), Vec::new(), Vec::new())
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

fn deserialize_usize_tolerant<'de, D>(deserializer: D) -> std::result::Result<usize, D::Error>
where
    D: Deserializer<'de>,
{
    let v = serde_json::Value::deserialize(deserializer)?;
    if let Some(n) = v.as_u64() {
        usize::try_from(n).map_err(serde::de::Error::custom)
    } else if let Some(s) = v.as_str() {
        s.trim().parse::<usize>().map_err(serde::de::Error::custom)
    } else {
        Err(serde::de::Error::custom("expected integer or numeric string"))
    }
}

fn deserialize_opt_i64<'de, D>(deserializer: D) -> std::result::Result<Option<i64>, D::Error>
where
    D: Deserializer<'de>,
{
    let opt = Option::<serde_json::Value>::deserialize(deserializer)?;
    let Some(v) = opt else {
        return Ok(None);
    };
    if let Some(n) = v.as_i64() {
        Ok(Some(n))
    } else if let Some(s) = v.as_str() {
        Ok(s.trim().parse::<i64>().ok())
    } else {
        Ok(None)
    }
}

#[derive(Debug, Deserialize)]
struct ConsolidationDecision {
    #[serde(deserialize_with = "deserialize_usize_tolerant")]
    idx: usize,
    action: String,
    #[serde(default, deserialize_with = "deserialize_i64_vec")]
    supersede_ids: Vec<i64>,
    #[serde(default)]
    merged_detail: Option<String>,
    #[serde(default)]
    merged_summary: Option<String>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    merged_keywords: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct ForgetAction {
    #[serde(deserialize_with = "deserialize_usize_tolerant")]
    idx: usize,
    action: String,
    #[serde(default, deserialize_with = "deserialize_i64_vec")]
    forget_ids: Vec<i64>,
    #[serde(default, deserialize_with = "deserialize_opt_i64")]
    redact_id: Option<i64>,
    #[serde(default)]
    redacted_detail: Option<String>,
    #[serde(default)]
    redacted_summary: Option<String>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    redacted_keywords: Vec<String>,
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
        let ns = config.namespace.trim();
        if ns.is_empty()
            || ns.len() > 128
            || ns.contains("::")
            || config.namespace.chars().any(|c| c.is_control())
        {
            return Err(HaroError::Config(
                "namespace must be non-empty (<= 128 bytes), contain no control chars, and not contain '::'"
                    .to_string(),
            ));
        }
        config.namespace = ns.to_string();
        // Guard against zero block limits that would seal 1-entry blocks on every insert,
        // and clamp profile_block_token_limit so prefix_tokens + max_tokens never overflows context.
        config.keyword_block_token_limit = config.keyword_block_token_limit.max(16);
        config.summary_block_token_limit = config.summary_block_token_limit.max(16);
        config.attention_safety_alpha = if config.attention_safety_alpha.is_finite() {
            config.attention_safety_alpha.clamp(0.05, 0.95)
        } else {
            0.25
        };
        config.min_relevance_confidence = if config.min_relevance_confidence.is_finite() {
            config.min_relevance_confidence.clamp(0.0, 1.0)
        } else {
            0.50
        };
        config.active_block_cold_start_boost = if config.active_block_cold_start_boost.is_finite() {
            config.active_block_cold_start_boost.clamp(0.0, 1.0)
        } else {
            0.20
        };
        config.keyword_compaction_threshold = if config.keyword_compaction_threshold.is_finite() {
            config.keyword_compaction_threshold.clamp(0.0, 1.0)
        } else {
            0.30
        };
        config.summary_block_compaction_threshold =
            if config.summary_block_compaction_threshold.is_finite() {
                config.summary_block_compaction_threshold.clamp(0.0, 1.0)
            } else {
                0.35
            };
        let max_profile_limit = (config.dynamic_capacity_threshold() / 2).max(16);
        config.profile_block_token_limit = config
            .profile_block_token_limit
            .clamp(16, max_profile_limit);
        config.aggregation_min_confidence = if config.aggregation_min_confidence.is_finite() {
            config.aggregation_min_confidence.clamp(0.0, 1.0)
        } else {
            0.55
        };
        if let crate::config::TraversalMode::BudgetEarlyStop {
            ref mut early_stop_confidence,
            ..
        } = config.fallback_mode
        {
            *early_stop_confidence = if early_stop_confidence.is_finite() {
                early_stop_confidence.clamp(0.0, 1.0)
            } else {
                0.95
            };
        }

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
                forgotten_ids: Vec::new(),
                blocked_forget_ids: Vec::new(),
                skipped_duplicates: 0,
                latency_ms: 0,
            });
        }

        let max_memories = req.max_memories.unwrap_or(8).max(1);
        let windows = partition_session_windows(&req.turns, 24_000, 40);
        let total_windows = windows.len();
        let (min_kw, max_kw) = self.config.keywords_per_memory;
        let max_out = self.config.max_output_tokens.max(512);
        let consolidate_max_out = self.config.max_output_tokens.clamp(512, 4_096);
        let limits = self.config.block_token_limits();
        let preexisting_active = self.store.count_active_memories(&self.config.namespace)? > 0;
        let is_single_turn_mcp = req.turns.len() == 1;
        let date_anchor = req
            .session_time
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let req_session_ts_prec = date_anchor.and_then(parse_event_time_key_with_precision);

        let mut stored: Vec<StoredMemory> = Vec::new();
        let mut episodic_stored = 0usize;
        let mut profile_stored = 0usize;
        let mut same_call_ids: HashSet<i64> = HashSet::new();
        let mut total_new_keywords = 0usize;
        let mut superseded_ids: Vec<i64> = Vec::new();
        let mut forgotten_ids: Vec<i64> = Vec::new();
        let mut blocked_forget_ids: Vec<i64> = Vec::new();
        let mut cumulative_erasure_mutations = 0usize;
        let mut cumulative_update_supersedes = 0usize;
        const MAX_UPDATE_SUPERSEDE_PER_CALL: usize = 6;
        let mut skipped_duplicates = 0usize;
        let mut prev_window_end = 0usize;
        let mut seen_forget_keys: HashSet<(String, String)> = HashSet::new();

        for (win_idx, window) in windows.into_iter().enumerate() {
            let storage_caps_reached =
                episodic_stored >= max_memories && profile_stored >= MAX_PROFILES_PER_SESSION;
            if storage_caps_reached
                && (self.config.max_forget_per_call == 0 || !preexisting_active)
            {
                break;
            }
            let remaining = max_memories.saturating_sub(episodic_stored);
            let windows_left = total_windows.saturating_sub(win_idx).max(1);
            let per_window_cap = if remaining == 0 {
                0
            } else if windows_left == 1 {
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
                date_anchor,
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

            let (mut profile_items, mut memory_items, raw_forget_requests) =
                match extract_json_object(&resp.text) {
                    Ok(val) => parse_session_extraction(val),
                    Err(_) => (Vec::new(), Vec::new(), Vec::new()),
                };

            // Restrict forget verification to non-overlapped turns across windows AND deduplicate
            // quotes already processed in earlier windows so pair-safe overlap never double-deletes.
            let forget_start_turn = window.start_turn.max(prev_window_end.saturating_add(1));
            prev_window_end = prev_window_end.max(window.end_turn);
            let verified_forgets: Vec<ForgetRequestExtraction> =
                if self.config.max_forget_per_call > 0 && forget_start_turn <= window.end_turn {
                    verify_forget_requests(
                        raw_forget_requests,
                        &req.turns,
                        (forget_start_turn, window.end_turn),
                    )
                    .into_iter()
                    .filter(|f| {
                        seen_forget_keys
                            .insert((collapse_ws_lower(&f.target), collapse_ws_lower(&f.quote)))
                    })
                    .collect()
                } else {
                    Vec::new()
                };

            if storage_caps_reached {
                profile_items.clear();
                memory_items.clear();
            }

            // Pure-forget meta-echo filter: suppress accidental meta-memories ("User asked to forget X")
            // ONLY when a single-turn user input has virtually no uncovered remainder outside the quote(s).
            if is_single_turn_mcp && is_pure_forget_single_turn(&req.turns, &verified_forgets) {
                profile_items.clear();
                memory_items.clear();
            }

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
            let mut prepared_event_times: Vec<Option<String>> = Vec::new();
            let mut staged_profile_summary_tokens: Vec<HashSet<String>> = Vec::new();
            let mut staged_profiles = 0usize;
            let mut staged_episodics = 0usize;

            // 1) Stage enduring Profile memories (capped separately at 0..=3 per session).
            //    When a multi-window session overflows MAX_PROFILES_PER_SESSION, demote excess
            //    valid profile items into `memory_items` so Window-2 facts are never silently lost.
            for item in profile_items {
                let raw_detail = item.detail.trim();
                let raw_summary = item.summary.trim();
                if raw_detail.is_empty() || raw_summary.is_empty() {
                    continue;
                }
                if profile_stored + staged_profiles >= MAX_PROFILES_PER_SESSION {
                    let mut detail = item.detail;
                    let mut summary = item.summary;
                    let mut keywords = item.keywords;
                    if let Some(subj) =
                        normalize_subject(MemoryKind::Profile, item.subject.as_deref())
                            .filter(|s| !s.eq_ignore_ascii_case("user"))
                    {
                        let subj_low = subj.to_lowercase();
                        if !detail.to_lowercase().contains(&subj_low) {
                            detail = format!("{subj}: {}", detail.trim());
                        }
                        if !summary.to_lowercase().contains(&subj_low) {
                            summary = format!("{subj}: {}", summary.trim());
                        }
                        if !keywords.iter().any(|k| k.trim().eq_ignore_ascii_case(&subj)) {
                            keywords.push(subj);
                        }
                    }
                    memory_items.push(IngestionExtraction {
                        detail,
                        summary,
                        keywords,
                        turn_indices: item.turn_indices,
                        event_time: item.event_time,
                    });
                    continue;
                }
                let item_event_time: Option<String> = match date_anchor {
                    Some(ts) => Some(ts.to_string()),
                    None => validate_extracted_event_time(item.event_time.as_deref()),
                };
                let item_anchor = item_event_time.as_deref();
                let subject = normalize_subject(MemoryKind::Profile, item.subject.as_deref());
                let base_detail = prepend_date_anchor(raw_detail, item_anchor);
                let detail = attach_verbatim_turns(
                    &base_detail,
                    raw_detail.chars().count(),
                    &req.turns,
                    &item.turn_indices,
                    Some((window.start_turn, window.end_turn)),
                    valid_items_in_window,
                    true,
                );
                // Profile.summary never double-stamps `[event_time]` (`ProfileBlock`, screening,
                // conflict resolution, and `format_for_llm` all render `event_time` from the column).
                let summary = raw_summary.to_string();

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
                prepared_event_times.push(item_event_time);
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

                let item_event_time: Option<String> = match date_anchor {
                    Some(ts) => Some(ts.to_string()),
                    None => validate_extracted_event_time(item.event_time.as_deref()),
                };
                let item_anchor = item_event_time.as_deref();
                let base_detail = prepend_date_anchor(raw_detail, item_anchor);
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
                let summary = prepend_date_anchor(raw_summary, item_anchor);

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
                prepared_event_times.push(item_event_time);
                staged_episodics += 1;
            }

            let run_consolidate =
                preexisting_active && self.config.enable_conflict_resolution && !prepared.is_empty();
            let run_erasure = preexisting_active
                && self.config.max_forget_per_call > 0
                && !verified_forgets.is_empty();

            // Separate exclusion rules:
            // - Consolidation on multi-turn sessions excludes `req.source_id` so Window 2 never cannibalizes Window 1;
            //   single-turn MCP calls CAN update memories from earlier turns sharing `source_id`.
            // - Erasure NEVER excludes earlier calls sharing `source_id` (only `exclude_conflict_ids` + `same_call_ids`).
            let is_excluded_for_consolidate = |rec: &MemoryRecord| -> bool {
                if exclude_conflict_ids.contains(&rec.id) || same_call_ids.contains(&rec.id) {
                    return true;
                }
                if !is_single_turn_mcp {
                    if let (Some(req_sid), Some(rec_sid)) =
                        (req.source_id.as_deref(), rec.source_id.as_deref())
                    {
                        if req_sid == rec_sid {
                            return true;
                        }
                    }
                }
                false
            };
            let is_excluded_for_forget = |rec: &MemoryRecord| -> bool {
                exclude_conflict_ids.contains(&rec.id) || same_call_ids.contains(&rec.id)
            };

            // ===== Step 2: Dual-Channel Pre-Consolidation Recall (2A SQL + 2B KV-Cached Semantic) =====
            let mut cons_ep_by_id: HashMap<i64, (MemoryRecord, usize)> = HashMap::new();
            let mut cons_prof_by_id: HashMap<i64, (MemoryRecord, usize)> = HashMap::new();
            let mut overlapping_idxs: Vec<usize> = Vec::new();
            let mut chan2b_contributed_to_consolidate = false;

            let mut forget_ep_by_id: HashMap<i64, (MemoryRecord, usize)> = HashMap::new();
            let mut forget_prof_by_id: HashMap<i64, (MemoryRecord, usize)> = HashMap::new();

            // Channel 2A (Zero-LLM SQL): Subject profiles + >=2 keyword overlap for Consolidation
            if run_consolidate {
                const MIN_EPISODIC_CONFLICT_OVERLAP: usize = 2;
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
                            let subj = item.subject.as_deref().unwrap_or("user");
                            if let Ok(subject_profiles) = self
                                .store
                                .fetch_active_profiles_by_subject(&self.config.namespace, subj, 64)
                            {
                                let mut ranked_prof: Vec<(MemoryRecord, usize)> = subject_profiles
                                    .into_iter()
                                    .filter(|rec| !is_excluded_for_consolidate(rec))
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
                                        // Zero-overlap recency backfill scores 10 so Channel 2B
                                        // semantic matches (>= 55) always outrank unrelated profiles,
                                        // while lexical overlaps (>= 200) rank highest.
                                        let score = if ov == 0 { 10 } else { ov * 200 };
                                        cons_prof_by_id
                                            .entry(rec.id)
                                            .and_modify(|e| e.1 = e.1.max(score))
                                            .or_insert((rec, score));
                                    }
                                }
                            }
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
                                                && !is_excluded_for_consolidate(rec)
                                        })
                                        .collect();
                                    if !ep_hits.is_empty() {
                                        sort_conflict_candidates(&mut ep_hits);
                                        cand_has_conflict_candidates = true;
                                        for (rec, ov) in ep_hits.into_iter().take(4) {
                                            let score = ov * 200;
                                            cons_ep_by_id
                                                .entry(rec.id)
                                                .and_modify(|e| e.1 = e.1.max(score))
                                                .or_insert((rec, score));
                                        }
                                    }
                                }
                            }
                            // Cross-subject Profile lookup: catches updates to another named subject's
                            // profile mentioned in a user profile.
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
                                                && !is_excluded_for_consolidate(rec)
                                        })
                                        .map(|(rec, total_ov, non_subj_ov)| {
                                            (rec, non_subj_ov.max(total_ov))
                                        })
                                        .collect();
                                    if !matched_profs.is_empty() {
                                        sort_conflict_candidates(&mut matched_profs);
                                        cand_has_conflict_candidates = true;
                                        for (rec, ov) in matched_profs.into_iter().take(4) {
                                            let score = ov * 200;
                                            cons_prof_by_id
                                                .entry(rec.id)
                                                .and_modify(|e| e.1 = e.1.max(score))
                                                .or_insert((rec, score));
                                        }
                                    }
                                }
                            }
                        }
                        MemoryKind::Episodic => {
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
                                                && !is_excluded_for_consolidate(rec)
                                        })
                                        .collect();
                                    if !ep_hits.is_empty() {
                                        sort_conflict_candidates(&mut ep_hits);
                                        cand_has_conflict_candidates = true;
                                        for (rec, ov) in ep_hits.into_iter().take(4) {
                                            let score = ov * 200;
                                            cons_ep_by_id
                                                .entry(rec.id)
                                                .and_modify(|e| e.1 = e.1.max(score))
                                                .or_insert((rec, score));
                                        }
                                    }
                                }
                            }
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
                                                && !is_excluded_for_consolidate(rec)
                                        })
                                        .map(|(rec, total_ov, non_subj_ov)| {
                                            (rec, non_subj_ov.max(total_ov))
                                        })
                                        .collect();
                                    if !matched_profs.is_empty() {
                                        sort_conflict_candidates(&mut matched_profs);
                                        cand_has_conflict_candidates = true;
                                        for (rec, ov) in matched_profs.into_iter().take(4) {
                                            let score = ov * 200;
                                            cons_prof_by_id
                                                .entry(rec.id)
                                                .and_modify(|e| e.1 = e.1.max(score))
                                                .or_insert((rec, score));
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
            }

            // Channel 2B (KV-Cached Semantic KW Recall on `comparison_backend`, sharing exact global KW prefix)
            let run_chan2b =
                (run_consolidate && self.config.enable_write_semantic_recall) || run_erasure;
            if run_chan2b {
                let mut digest_lines: Vec<String> = Vec::new();
                // Place `[forget]` lines FIRST so they are never crowded out of the 15-keyword cap.
                if run_erasure {
                    for f in &verified_forgets {
                        digest_lines.push(format!("- [forget] {}", f.target.trim()));
                    }
                }
                if run_consolidate && self.config.enable_write_semantic_recall {
                    for item in &prepared {
                        let tag = match (item.memory_kind, item.subject.as_deref()) {
                            (MemoryKind::Profile, Some(s)) => format!("profile|{s}"),
                            (MemoryKind::Profile, None) => "profile|user".to_string(),
                            (MemoryKind::Episodic, _) => "episodic".to_string(),
                        };
                        digest_lines.push(format!(
                            "- [{tag}] {} (kw: {})",
                            item.summary.trim(),
                            item.keywords.join(", ")
                        ));
                    }
                }
                if !digest_lines.is_empty() {
                    let digest_query = format!(
                        "Find existing keywords related to, updated by, merged with, contradicted by, or deleted by:\n{}",
                        digest_lines.join("\n")
                    );
                    let semantic_kws = self.semantic_write_recall_keywords(&digest_query).await;
                    if !semantic_kws.is_empty() {
                        let kw_id_to_norm: HashMap<i64, String> = semantic_kws
                            .iter()
                            .map(|(id, txt)| (*id, txt.trim().to_lowercase()))
                            .collect();
                        let kw_ids: Vec<i64> = semantic_kws.iter().map(|(id, _)| *id).collect();
                        let hit_counts = self
                            .store
                            .count_active_hits_for_keywords(&self.config.namespace, &kw_ids)
                            .unwrap_or_default();
                        if let Ok(mem_hits) = self
                            .store
                            .lookup_memory_keyword_hits(&self.config.namespace, &kw_ids)
                        {
                            for (rec, matched_kids) in mem_hits {
                                let idf_score: usize = matched_kids
                                    .iter()
                                    .map(|kid| {
                                        let h = hit_counts.get(kid).copied().unwrap_or(1).max(1);
                                        (100usize / h).max(5)
                                    })
                                    .sum();

                                // Admit into `existing_for_forget` (>=1 matched semantic kw, IDF-ranked)
                                if run_erasure && !is_excluded_for_forget(&rec) {
                                    let target_map = match rec.memory_kind {
                                        MemoryKind::Profile => &mut forget_prof_by_id,
                                        MemoryKind::Episodic => &mut forget_ep_by_id,
                                    };
                                    target_map
                                        .entry(rec.id)
                                        .and_modify(|e| e.1 = e.1.max(idf_score))
                                        .or_insert((rec.clone(), idf_score));
                                }

                                // Admit into `existing_for_consolidate` with hub-spam specificity gate
                                if run_consolidate
                                    && self.config.enable_write_semantic_recall
                                    && !is_excluded_for_consolidate(&rec)
                                {
                                    let admit = match rec.memory_kind {
                                        MemoryKind::Episodic => {
                                            matched_kids.len() >= 2
                                                || matched_kids.iter().any(|kid| {
                                                    hit_counts
                                                        .get(kid)
                                                        .copied()
                                                        .unwrap_or(usize::MAX)
                                                        <= 4
                                                })
                                        }
                                        MemoryKind::Profile => {
                                            let subj_norm = rec
                                                .subject
                                                .as_deref()
                                                .map(|s| s.trim().to_lowercase());
                                            let non_subj_cnt = matched_kids
                                                .iter()
                                                .filter(|kid| {
                                                    let Some(kn) = kw_id_to_norm.get(kid) else {
                                                        return false;
                                                    };
                                                    subj_norm
                                                        .as_deref()
                                                        .is_none_or(|sn| sn != kn.as_str())
                                                })
                                                .count();
                                            non_subj_cnt >= 1 || matched_kids.len() >= 2
                                        }
                                    };
                                    if admit {
                                        let sem_score = 50usize.saturating_add(idf_score);
                                        let target_map = match rec.memory_kind {
                                            MemoryKind::Profile => &mut cons_prof_by_id,
                                            MemoryKind::Episodic => &mut cons_ep_by_id,
                                        };
                                        // Only mark Channel 2B as contributing new signal when it introduces
                                        // a net-new candidate or upgrades a zero-overlap recency backfill (<= 10).
                                        let is_net_new_signal = target_map
                                            .get(&rec.id)
                                            .is_none_or(|(_, existing_score)| *existing_score <= 10);
                                        if is_net_new_signal {
                                            chan2b_contributed_to_consolidate = true;
                                        }
                                        target_map
                                            .entry(rec.id)
                                            .and_modify(|e| e.1 = e.1.max(sem_score))
                                            .or_insert((rec, sem_score));
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // ===== Stage 3A: Consolidation (`ADD / UPDATE / MERGE [Profile-only] / SKIP` — NO `FORGET`) =====
            let mut decisions_map: HashMap<usize, ConsolidationDecision> = HashMap::new();
            let mut existing_cons_by_id: HashMap<i64, MemoryRecord> = HashMap::new();
            let mut claimed_supersede_ids: HashSet<i64> = HashSet::new();

            if run_consolidate && (!cons_ep_by_id.is_empty() || !cons_prof_by_id.is_empty()) {
                let candidate_idxs: Vec<usize> = if chan2b_contributed_to_consolidate {
                    (0..prepared.len()).collect()
                } else {
                    overlapping_idxs.clone()
                };
                if !candidate_idxs.is_empty() {
                    let mut ep_vec: Vec<(MemoryRecord, usize)> =
                        cons_ep_by_id.into_values().collect();
                    sort_conflict_candidates(&mut ep_vec);
                    let mut prof_vec: Vec<(MemoryRecord, usize)> =
                        cons_prof_by_id.into_values().collect();
                    sort_conflict_candidates(&mut prof_vec);

                    let mut existing_top: Vec<MemoryRecord> =
                        Vec::with_capacity(ep_vec.len().min(12) + prof_vec.len().min(12));
                    existing_top.extend(prof_vec.into_iter().take(12).map(|(r, _)| r));
                    existing_top.extend(ep_vec.into_iter().take(12).map(|(r, _)| r));

                    let existing_ts_by_id: HashMap<i64, Option<(crate::calendar::EventTimeKey, bool)>> =
                        existing_top
                            .iter()
                            .map(|r| {
                                (
                                    r.id,
                                    r.event_time
                                        .as_deref()
                                        .and_then(parse_event_time_key_with_precision),
                                )
                            })
                            .collect();
                    for r in &existing_top {
                        existing_cons_by_id.insert(r.id, r.clone());
                    }

                    let valid_cand_idxs: HashSet<usize> = candidate_idxs.iter().copied().collect();
                    let cand_refs: Vec<crate::prefix::ConsolidationCandidate<'_>> =
                        candidate_idxs
                            .iter()
                            .map(|&i| {
                                (
                                    i,
                                    prepared[i].memory_kind,
                                    prepared[i].subject.as_deref(),
                                    prepared_event_times[i].as_deref().unwrap_or(""),
                                    prepared[i].summary.as_str(),
                                    prepared[i].detail.as_str(),
                                )
                            })
                            .collect();

                    let (csys, cusr) = build_consolidation_prompt(&cand_refs, &existing_top);
                    if let Ok(cresp) = self
                        .comparison_backend
                        .complete(CompletionRequest {
                            system_prefix: csys,
                            user_suffix: cusr,
                            prefix_cache_key: None,
                            temperature: 0.0,
                            max_tokens: consolidate_max_out,
                        })
                        .await
                    {
                        if let Ok(val) = extract_json_object(&cresp.text) {
                            let parsed_decisions: Vec<ConsolidationDecision> = val
                                .get("decisions")
                                .and_then(|v| v.as_array())
                                .map(|arr| {
                                    arr.iter()
                                        .filter_map(|elem| {
                                            serde_json::from_value::<ConsolidationDecision>(
                                                elem.clone(),
                                            )
                                            .ok()
                                        })
                                        .collect()
                                })
                                .unwrap_or_default();
                            for mut d in parsed_decisions {
                                if !valid_cand_idxs.contains(&d.idx) {
                                    continue;
                                }
                                let cand_ts_prec = prepared_event_times[d.idx]
                                    .as_deref()
                                    .and_then(parse_event_time_key_with_precision);

                                // Deduplicate + whitelist + precision-aware timestamp monotonicity guard
                                let mut blocked_by_newer_ts = false;
                                let mut dropped_any_target = false;
                                let mut dedup_sup: HashSet<i64> = HashSet::new();
                                d.supersede_ids.retain(|id| {
                                    if !dedup_sup.insert(*id) {
                                        return false;
                                    }
                                    let Some(existing_ts_opt) = existing_ts_by_id.get(id) else {
                                        dropped_any_target = true;
                                        return false;
                                    };
                                    if let (Some(c_ts), Some(e_ts)) =
                                        (cand_ts_prec, *existing_ts_opt)
                                    {
                                        if is_strictly_older(c_ts, e_ts) {
                                            blocked_by_newer_ts = true;
                                            dropped_any_target = true;
                                            return false;
                                        }
                                    }
                                    true
                                });
                                d.supersede_ids.truncate(3);

                                let act_upper = d.action.trim().to_uppercase();
                                if act_upper == "UPDATE"
                                    && d.supersede_ids.is_empty()
                                    && blocked_by_newer_ts
                                {
                                    d.action = "SKIP".to_string();
                                } else if act_upper == "MERGE" && dropped_any_target {
                                    // Never commit a partial MERGE whose synthesis included a blocked/missing target
                                    d.action = "ADD".to_string();
                                    d.supersede_ids.clear();
                                }
                                decisions_map.insert(d.idx, d);
                            }
                        }
                    }
                }
            }

            // Build owned staged consolidation writes (applying MERGE retention gate, single-target lock,
            // and Profile-Demotion Guard before Stage 3B so Stage 3B sees exact `claimed_supersede_ids`).
            struct OwnedWindowWrite {
                item: PreparedMemory,
                source_id: Option<String>,
                event_time: Option<String>,
                supersede_ids: Vec<i64>,
                is_redaction: bool,
                merge_fallback: Option<PreparedMemory>,
                merge_fallback_event_time: Option<String>,
            }

            let mut owned_writes: Vec<OwnedWindowWrite> = Vec::new();
            for (idx, (mut item, mut item_ev_time)) in prepared
                .into_iter()
                .zip(prepared_event_times)
                .enumerate()
            {
                let mut to_supersede: Vec<i64> = Vec::new();
                let mut merge_fallback: Option<PreparedMemory> = None;
                let mut merge_fallback_event_time: Option<String> = None;
                if let Some(dec) = decisions_map.get(&idx) {
                    let act = dec.action.trim().to_uppercase();
                    if act == "SKIP" {
                        skipped_duplicates += 1;
                        continue;
                    }
                    if act == "MERGE" {
                        // HARD Profile-only MERGE + case-insensitive same canonical subject + 1..=2 unclaimed targets + 5-layer retention gate
                        let targets: Vec<&MemoryRecord> = dec
                            .supersede_ids
                            .iter()
                            .filter(|id| !claimed_supersede_ids.contains(*id))
                            .filter_map(|id| existing_cons_by_id.get(id))
                            .collect();
                        let raw_m_det = dec.merged_detail.as_deref().map(str::trim).unwrap_or("");
                        let m_det = strip_leading_bracket_date(strip_source_turns_base(raw_m_det));
                        let m_sum = strip_leading_bracket_date(
                            dec.merged_summary.as_deref().map(str::trim).unwrap_or(""),
                        );

                        let can_merge = (1..=2).contains(&targets.len())
                            && targets.len() == dec.supersede_ids.len()
                            && !m_det.is_empty()
                            && !m_sum.is_empty()
                            && targets.iter().all(|t| t.memory_kind == MemoryKind::Profile)
                            && {
                                let first_subj_low = normalize_subject(
                                    MemoryKind::Profile,
                                    targets[0].subject.as_deref(),
                                )
                                .map(|s| s.to_lowercase());
                                let same_target_subj = targets.iter().all(|t| {
                                    normalize_subject(MemoryKind::Profile, t.subject.as_deref())
                                        .map(|s| s.to_lowercase())
                                        == first_subj_low
                                });
                                let cand_subj_ok = match item.memory_kind {
                                    MemoryKind::Profile => {
                                        normalize_subject(
                                            MemoryKind::Profile,
                                            item.subject.as_deref(),
                                        )
                                        .map(|s| s.to_lowercase())
                                            == first_subj_low
                                    }
                                    MemoryKind::Episodic => true,
                                };
                                same_target_subj && cand_subj_ok
                            }
                            && targets.iter().all(|t| {
                                passes_profile_merge_retention_with_keywords(
                                    t,
                                    &item.detail,
                                    &item.keywords,
                                    raw_m_det,
                                )
                            });

                        if can_merge {
                            let canonical_subj = normalize_subject(
                                MemoryKind::Profile,
                                targets[0].subject.as_deref(),
                            );
                            let eff_event_time = item_ev_time.clone().or_else(|| {
                                let mut best_parsed: Option<((crate::calendar::EventTimeKey, bool), String)> = None;
                                for t in &targets {
                                    if let Some(ref et) = t.event_time {
                                        if let Some(parsed) = parse_event_time_key_with_precision(et) {
                                            let is_newer = match &best_parsed {
                                                None => true,
                                                Some((cur, _)) => is_strictly_older(*cur, parsed),
                                            };
                                            if is_newer {
                                                best_parsed = Some((parsed, et.clone()));
                                            }
                                        }
                                    }
                                }
                                best_parsed
                                    .map(|(_, s)| s)
                                    .or_else(|| targets.iter().find_map(|t| t.event_time.clone()))
                            });
                            let base_merged =
                                prepend_date_anchor(m_det, eff_event_time.as_deref());
                            let merged_full_detail = match merge_profile_source_turns(
                                &targets,
                                &item.detail,
                                false,
                                req.source_id.as_deref(),
                            ) {
                                Some(turns_blk) => {
                                    format!("{base_merged}\nSource turns:\n{turns_blk}")
                                }
                                None => base_merged,
                            };

                            // Union keywords (merged ∪ cand ∪ old targets), deduped case-insensitively
                            let mut kw_seen: HashSet<String> = HashSet::new();
                            let mut union_kws: Vec<String> = Vec::new();
                            for raw_k in dec
                                .merged_keywords
                                .iter()
                                .chain(item.keywords.iter())
                                .chain(targets.iter().flat_map(|t| t.keywords.iter()))
                            {
                                let kt = raw_k.trim();
                                if !kt.is_empty() && kw_seen.insert(kt.to_lowercase()) {
                                    union_kws.push(kt.to_string());
                                    if union_kws.len() >= max_kw.saturating_add(2).max(1) {
                                        break;
                                    }
                                }
                            }
                            if union_kws.is_empty() {
                                union_kws.push(
                                    canonical_subj
                                        .clone()
                                        .unwrap_or_else(|| "general".to_string()),
                                );
                            }

                            // Preserve unmerged candidate & its original event_time for atomic TOCTOU fallback
                            merge_fallback = Some(item.clone());
                            merge_fallback_event_time = item_ev_time.clone();
                            item.memory_kind = MemoryKind::Profile;
                            item.subject = canonical_subj;
                            item.detail = merged_full_detail;
                            // Profile.summary never double-stamps `[event_time]` (already stripped once above).
                            item.summary = m_sum.to_string();
                            item.keywords = union_kws;
                            item_ev_time = eff_event_time;
                            to_supersede = targets.iter().map(|t| t.id).collect();
                            for &tid in &to_supersede {
                                claimed_supersede_ids.insert(tid);
                            }
                        }
                        // Else: deterministically downgrade invalid/lossy MERGE -> ADD (to_supersede empty)
                    } else if act == "UPDATE" {
                        for &tid in &dec.supersede_ids {
                            if cumulative_update_supersedes >= MAX_UPDATE_SUPERSEDE_PER_CALL {
                                break;
                            }
                            if claimed_supersede_ids.insert(tid) {
                                to_supersede.push(tid);
                                cumulative_update_supersedes += 1;
                            }
                        }
                        // Profile-Demotion Guard on single-turn MCP UPDATE (`Episodic -> Profile`)
                        if is_single_turn_mcp && item.memory_kind == MemoryKind::Episodic {
                            if let Some(prof_target) = to_supersede
                                .iter()
                                .filter_map(|id| existing_cons_by_id.get(id))
                                .find(|r| r.memory_kind == MemoryKind::Profile)
                            {
                                item.memory_kind = MemoryKind::Profile;
                                item.subject = normalize_subject(
                                    MemoryKind::Profile,
                                    prof_target.subject.as_deref(),
                                );
                                item.summary =
                                    strip_leading_bracket_date(&item.summary).to_string();
                            }
                        }
                    }
                }

                owned_writes.push(OwnedWindowWrite {
                    item,
                    source_id: req.source_id.clone(),
                    event_time: item_ev_time,
                    supersede_ids: to_supersede,
                    is_redaction: false,
                    merge_fallback,
                    merge_fallback_event_time,
                });
            }

            // ===== Stage 3B: Conditional Erasure (`FORGET / REDACT / NONE`) =====
            let mut window_forget_ids: Vec<i64> = Vec::new();
            if run_erasure {
                let forget_pool_was_empty_before_claims =
                    forget_ep_by_id.is_empty() && forget_prof_by_id.is_empty();

                // Channel 2C safety net: ONLY when `existing_for_forget` was empty BEFORE subtracting
                // `claimed_supersede_ids` (never wastes fallback calls when Stage 3A already superseded target!).
                if forget_pool_was_empty_before_claims {
                    let forget_query = verified_forgets
                        .iter()
                        .map(|f| f.target.trim())
                        .collect::<Vec<_>>()
                        .join("; ");
                    if let Ok(ps) = run_profile_block_scan(
                        &self.config,
                        &self.store,
                        &self.comparison_backend,
                        &forget_query,
                        &[],
                        self.config.min_relevance_confidence,
                        self.config.max_profile_blocks_per_recall,
                    )
                    .await
                    {
                        let ids: Vec<i64> = ps.memories.iter().map(|h| h.memory_id).collect();
                        if let Ok(recs) = self.store.fetch_active_memories(&self.config.namespace, &ids) {
                            for rec in recs {
                                if !is_excluded_for_forget(&rec) {
                                    forget_prof_by_id.entry(rec.id).or_insert((rec, 50));
                                }
                            }
                        }
                    }
                    if forget_prof_by_id.is_empty() && forget_ep_by_id.is_empty() {
                        let mut dummy_trace = RecallTrace::default();
                        let scan_opts = SummaryScanOptions {
                            exhaustive: false,
                            min_confidence: self.config.min_relevance_confidence,
                            max_blocks: Some(3),
                            override_trace_route: false,
                            allowed_block_ids: None,
                        };
                        if let Ok(fb_out) = run_summary_fallback_with_options(
                            &self.config,
                            &self.store,
                            &self.comparison_backend,
                            &forget_query,
                            &[],
                            &mut dummy_trace,
                            &scan_opts,
                        )
                        .await
                        {
                            let ids: Vec<i64> =
                                fb_out.memories.iter().map(|h| h.memory_id).collect();
                            if let Ok(recs) =
                                self.store.fetch_active_memories(&self.config.namespace, &ids)
                            {
                                for rec in recs {
                                    if !is_excluded_for_forget(&rec) {
                                        forget_ep_by_id.entry(rec.id).or_insert((rec, 50));
                                    }
                                }
                            }
                        }
                    }
                }

                // Exclude any IDs already superseded by Stage 3A (`UPDATE`/`MERGE` beats `FORGET`)
                forget_prof_by_id.retain(|id, _| !claimed_supersede_ids.contains(id));
                forget_ep_by_id.retain(|id, _| !claimed_supersede_ids.contains(id));

                let mut f_prof_vec: Vec<(MemoryRecord, usize)> =
                    forget_prof_by_id.into_values().collect();
                sort_conflict_candidates(&mut f_prof_vec);
                let mut f_ep_vec: Vec<(MemoryRecord, usize)> =
                    forget_ep_by_id.into_values().collect();
                sort_conflict_candidates(&mut f_ep_vec);

                let mut existing_for_forget: Vec<MemoryRecord> =
                    Vec::with_capacity(f_prof_vec.len().min(12) + f_ep_vec.len().min(12));
                existing_for_forget.extend(f_prof_vec.into_iter().take(12).map(|(r, _)| r));
                existing_for_forget.extend(f_ep_vec.into_iter().take(12).map(|(r, _)| r));

                if !existing_for_forget.is_empty() {
                    let forget_map: HashMap<i64, MemoryRecord> = existing_for_forget
                        .iter()
                        .map(|r| (r.id, r.clone()))
                        .collect();
                    let req_refs: Vec<(usize, &str)> = verified_forgets
                        .iter()
                        .enumerate()
                        .map(|(i, f)| (i, f.target.trim()))
                        .collect();
                    let (fsys, fusr) =
                        build_forget_resolution_prompt(&req_refs, &existing_for_forget);

                    if let Ok(fresp) = self
                        .comparison_backend
                        .complete(CompletionRequest {
                            system_prefix: fsys,
                            user_suffix: fusr,
                            prefix_cache_key: None,
                            temperature: 0.0,
                            max_tokens: consolidate_max_out,
                        })
                        .await
                    {
                        if let Ok(val) = extract_json_object(&fresp.text) {
                            let parsed_actions: Vec<ForgetAction> = val
                                .get("actions")
                                .and_then(|v| v.as_array())
                                .map(|arr| {
                                    arr.iter()
                                        .filter_map(|elem| {
                                            serde_json::from_value::<ForgetAction>(elem.clone())
                                                .ok()
                                        })
                                        .collect()
                                })
                                .unwrap_or_default();
                            if !parsed_actions.is_empty() {
                                let mut cand_forget_ids: Vec<i64> = Vec::new();
                                let mut cand_forget_seen: HashSet<i64> = HashSet::new();
                                let mut cand_redacts: HashMap<i64, OwnedWindowWrite> =
                                    HashMap::new();
                                let mut duplicate_redact_ids: HashSet<i64> = HashSet::new();
                                let mut aborted_redact_ids: HashSet<i64> = HashSet::new();
                                let all_forget_targets: String = verified_forgets
                                    .iter()
                                    .map(|f| f.target.as_str())
                                    .collect::<Vec<_>>()
                                    .join(" ");

                                let ts_allows_erasure = |rec: &MemoryRecord| -> bool {
                                    // Timestamp monotonicity uses `req.session_time` ONLY:
                                    // dateless live MCP (`None`) is ALLOWED to delete dated memories!
                                    if let (Some(req_ts), Some(rec_ts)) = (
                                        req_session_ts_prec,
                                        rec.event_time
                                            .as_deref()
                                            .and_then(parse_event_time_key_with_precision),
                                    ) {
                                        if is_strictly_older(req_ts, rec_ts) {
                                            return false;
                                        }
                                    }
                                    true
                                };

                                for act in parsed_actions {
                                    if verified_forgets.get(act.idx).is_none() {
                                        continue;
                                    }
                                    let kind = act.action.trim().to_uppercase();
                                    if kind == "FORGET" {
                                        for fid in act.forget_ids {
                                            if claimed_supersede_ids.contains(&fid)
                                                || same_call_ids.contains(&fid)
                                                || exclude_conflict_ids.contains(&fid)
                                            {
                                                continue;
                                            }
                                            let Some(rec) = forget_map.get(&fid) else {
                                                continue;
                                            };
                                            if !ts_allows_erasure(rec) {
                                                continue;
                                            }
                                            if cand_forget_seen.insert(fid) {
                                                cand_forget_ids.push(fid);
                                            }
                                        }
                                    } else if kind == "REDACT" {
                                        let Some(rid) = act.redact_id else {
                                            continue;
                                        };
                                        if claimed_supersede_ids.contains(&rid)
                                            || same_call_ids.contains(&rid)
                                            || exclude_conflict_ids.contains(&rid)
                                        {
                                            continue;
                                        }
                                        let Some(rec) = forget_map.get(&rid) else {
                                            continue;
                                        };
                                        if !ts_allows_erasure(rec) {
                                            continue;
                                        }
                                        if duplicate_redact_ids.contains(&rid) {
                                            continue;
                                        }
                                        if cand_redacts.contains_key(&rid)
                                            || aborted_redact_ids.contains(&rid)
                                        {
                                            // Duplicate competing REDACT on same ID -> fail-closed!
                                            cand_redacts.remove(&rid);
                                            duplicate_redact_ids.insert(rid);
                                            if !blocked_forget_ids.contains(&rid) {
                                                blocked_forget_ids.push(rid);
                                            }
                                            continue;
                                        }
                                        let r_det = act
                                            .redacted_detail
                                            .as_deref()
                                            .map(str::trim)
                                            .unwrap_or("");
                                        let r_sum_stripped = strip_leading_bracket_date(
                                            act.redacted_summary
                                                .as_deref()
                                                .map(str::trim)
                                                .unwrap_or(""),
                                        );
                                        if r_det.is_empty() || r_sum_stripped.is_empty() {
                                            aborted_redact_ids.insert(rid);
                                            continue;
                                        }
                                        let old_base_stripped = strip_leading_bracket_date(
                                            strip_source_turns_base(&rec.detail_content),
                                        );
                                        let new_det_stripped = strip_leading_bracket_date(
                                            strip_source_turns_base(r_det),
                                        );
                                        if new_det_stripped.is_empty()
                                            || new_det_stripped
                                                .eq_ignore_ascii_case(old_base_stripped)
                                        {
                                            // Invalid/no-op REDACT -> abort (NEVER fall back to full FORGET!)
                                            aborted_redact_ids.insert(rid);
                                            continue;
                                        }

                                        // PRIVACY: REDACT writes ONLY sanitized `redacted_detail` (NO old Source turns, NO erasure turn!)
                                        let detail = prepend_date_anchor(
                                            new_det_stripped,
                                            rec.event_time.as_deref(),
                                        );
                                        let summary = match rec.memory_kind {
                                            MemoryKind::Profile => r_sum_stripped.to_string(),
                                            MemoryKind::Episodic => prepend_date_anchor(
                                                r_sum_stripped,
                                                rec.event_time.as_deref(),
                                            ),
                                        };
                                        let raw_r_kws: Vec<String> = act
                                            .redacted_keywords
                                            .into_iter()
                                            .map(|k| k.trim().to_string())
                                            .filter(|k| !k.is_empty())
                                            .collect();
                                        // Always scrub revoked-target terms from keywords (even when LLM supplied `redacted_keywords`)
                                        let mut r_kws = filter_redacted_keywords(
                                            if raw_r_kws.is_empty() {
                                                &rec.keywords
                                            } else {
                                                &raw_r_kws
                                            },
                                            &all_forget_targets,
                                            rec.subject.as_deref(),
                                        );
                                        r_kws.truncate(max_kw.max(1));

                                        cand_redacts.insert(
                                            rid,
                                            OwnedWindowWrite {
                                                item: PreparedMemory {
                                                    memory_kind: rec.memory_kind,
                                                    subject: rec.subject.clone(),
                                                    detail,
                                                    summary,
                                                    keywords: r_kws,
                                                },
                                                source_id: rec.source_id.clone(),
                                                event_time: rec.event_time.clone(),
                                                supersede_ids: vec![rid],
                                                is_redaction: true,
                                                merge_fallback: None,
                                                merge_fallback_event_time: None,
                                            },
                                        );
                                    }
                                }

                                // REDACT beats FORGET when both target the same ID; duplicate-blocked or
                                // aborted REDACT IDs NEVER fall through to full FORGET!
                                cand_forget_ids.retain(|id| {
                                    if cand_redacts.contains_key(id) {
                                        return false;
                                    }
                                    if duplicate_redact_ids.contains(id)
                                        || aborted_redact_ids.contains(id)
                                    {
                                        if !blocked_forget_ids.contains(id) {
                                            blocked_forget_ids.push(*id);
                                        }
                                        return false;
                                    }
                                    true
                                });

                                // Cumulative fail-closed blast-radius cap across all windows in this remember() call
                                let rem_erasure_budget = self
                                    .config
                                    .max_forget_per_call
                                    .saturating_sub(cumulative_erasure_mutations);
                                let total_window_erasures =
                                    cand_forget_ids.len() + cand_redacts.len();
                                if total_window_erasures > rem_erasure_budget {
                                    for fid in cand_forget_ids {
                                        if !blocked_forget_ids.contains(&fid) {
                                            blocked_forget_ids.push(fid);
                                        }
                                    }
                                    let mut redact_keys: Vec<i64> =
                                        cand_redacts.keys().copied().collect();
                                    redact_keys.sort_unstable();
                                    for rid in redact_keys {
                                        if !blocked_forget_ids.contains(&rid) {
                                            blocked_forget_ids.push(rid);
                                        }
                                    }
                                } else {
                                    cumulative_erasure_mutations += total_window_erasures;
                                    window_forget_ids = cand_forget_ids;
                                    let mut redact_entries: Vec<(i64, OwnedWindowWrite)> =
                                        cand_redacts.into_iter().collect();
                                    redact_entries.sort_by_key(|(id, _)| *id);
                                    for (_, rw) in redact_entries {
                                        owned_writes.push(rw);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // ===== Stage 4: Single-Transaction Window-Level Atomic Commit + Post-Commit OpLogSync =====
            let staged_refs: Vec<StagedWindowWrite<'_>> = owned_writes
                .iter()
                .map(|w| StagedWindowWrite {
                    item: &w.item,
                    source_id: w.source_id.as_deref(),
                    event_time: w.event_time.as_deref(),
                    supersede_ids: &w.supersede_ids,
                    is_redaction: w.is_redaction,
                    merge_fallback: w.merge_fallback.as_ref(),
                    merge_fallback_event_time: w.merge_fallback_event_time.as_deref(),
                })
                .collect();

            let commit_started = Instant::now();
            let batch = self.store.apply_consolidation_batch_atomic(
                &self.config.namespace,
                &self.config.model_version,
                &staged_refs,
                &window_forget_ids,
                limits,
            )?;
            let commit_ms = commit_started.elapsed().as_millis() as u64;

            if let Some(ref op_sync) = self.sync {
                for (memory, _, _, _) in &batch.inserted {
                    let _ = op_sync.emit_insert(&self.store, memory, None);
                }
                for (_, old_uuid) in &batch.superseded {
                    if !old_uuid.is_empty() {
                        let _ = op_sync.emit_tombstone(
                            &self.store,
                            &self.config.namespace,
                            old_uuid,
                            MemoryStatus::Superseded,
                        );
                    }
                }
                for (_, old_uuid) in &batch.forgotten {
                    if !old_uuid.is_empty() {
                        let _ = op_sync.emit_tombstone(
                            &self.store,
                            &self.config.namespace,
                            old_uuid,
                            MemoryStatus::Deleted,
                        );
                    }
                }
            }

            for (old_id, _) in batch.superseded {
                superseded_ids.push(old_id);
            }
            for (fid, _) in batch.forgotten {
                forgotten_ids.push(fid);
            }
            for (memory, new_keywords_appended, sealed_summary_block_id, is_redaction) in
                batch.inserted
            {
                same_call_ids.insert(memory.id);
                total_new_keywords += new_keywords_appended.len();
                if !is_redaction {
                    match memory.memory_kind {
                        MemoryKind::Profile => profile_stored += 1,
                        MemoryKind::Episodic => episodic_stored += 1,
                    }
                }
                let keyword_prefix_mutated = !new_keywords_appended.is_empty();
                stored.push(StoredMemory {
                    memory,
                    new_keywords_appended,
                    keyword_prefix_mutated,
                    sealed_summary_block_id,
                    latency_ms: commit_ms,
                });
            }
        }

        let extracted_count = stored.len();
        Ok(RememberResponse {
            memories: stored,
            extracted_count,
            total_new_keywords,
            superseded_ids,
            forgotten_ids,
            blocked_forget_ids,
            skipped_duplicates,
            latency_ms: started.elapsed().as_millis() as u64,
        })
    }

    /// Channel 2B helper: KV-cached semantic keyword-pool lookup on `comparison_backend`
    /// reusing the EXACT `KEYWORD_PREFIX_HEADER` + `prefix_cache_key` as `recall()`.
    async fn semantic_write_recall_keywords(&self, digest_query: &str) -> Vec<(i64, String)> {
        let Ok(mut kw_blocks) = self.store.list_blocks(
            &self.config.namespace,
            BlockKind::Keyword,
            self.config.hit_rate_window_queries,
            self.config.active_block_cold_start_boost,
        ) else {
            return Vec::new();
        };
        if kw_blocks.is_empty() {
            return Vec::new();
        }
        kw_blocks.sort_by(|a, b| {
            b.recent_hit_rate
                .partial_cmp(&a.recent_hit_rate)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.block_id.cmp(&b.block_id))
        });

        let class_max_out = self.config.classification_max_output_tokens();
        let mut selected: Vec<(i64, String)> = Vec::new();
        let mut seen_ids: HashSet<i64> = HashSet::new();

        for blk in kw_blocks.into_iter().take(2) {
            let Ok(kws) = self
                .store
                .keywords_in_block(&self.config.namespace, blk.block_id)
            else {
                continue;
            };
            if kws.is_empty() {
                continue;
            }
            let (sys_prefix, user_suffix) = build_keyword_selection_prompt(&kws, digest_query);
            let cache_key = format!(
                "{}:kw_block:{}:{}",
                self.config.namespace, blk.block_id, self.config.model_version
            );
            let Ok(resp) = self
                .comparison_backend
                .complete(CompletionRequest {
                    system_prefix: sys_prefix,
                    user_suffix,
                    prefix_cache_key: Some(cache_key),
                    temperature: 0.0,
                    max_tokens: class_max_out,
                })
                .await
            else {
                continue;
            };
            let Ok(val) = extract_json_object(&resp.text) else {
                continue;
            };
            let Ok(parsed) = serde_json::from_value::<KeywordSelectionResp>(val) else {
                continue;
            };

            let id_to_text: HashMap<i64, &str> =
                kws.iter().map(|k| (k.kw_id, k.text.as_str())).collect();
            let norm_to_entry: HashMap<String, (i64, &str)> = kws
                .iter()
                .map(|k| (k.text.trim().to_lowercase(), (k.kw_id, k.text.as_str())))
                .collect();

            for kid in parsed.kw_ids {
                if let Some(&txt) = id_to_text.get(&kid) {
                    if seen_ids.insert(kid) {
                        selected.push((kid, txt.to_string()));
                    }
                }
            }
            for kw in parsed.keywords {
                let norm = kw.trim().to_lowercase();
                if let Some(&(kid, txt)) = norm_to_entry.get(&norm) {
                    if seen_ids.insert(kid) {
                        selected.push((kid, txt.to_string()));
                    }
                }
            }
        }
        selected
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
    /// 6) Single unified `cap_to_main_budget` + bookend (Turn 1 & final) active episodic session sibling expansion
    pub async fn recall(&self, query_text: &str) -> Result<RecallResponse> {
        self.pull_remote_if_enabled();
        let started = Instant::now();
        let mut trace = RecallTrace {
            fallback_reason: Some(FallbackReason::None),
            ..Default::default()
        };

        let pass1 = self
            .recall_single_pass(
                query_text,
                query_text,
                true,
                None,
                None,
                None,
                &mut trace,
            )
            .await?;
        let pass1_exhaustively_swept = pass1.exhaustively_swept_summaries;
        let mut memories = pass1.memories;

        // Step 4: Optional 1-hop iterative multi-hop / cross-session aggregation completeness check
        // Skip on completely empty namespaces OR when Pass 1 already exhaustively swept 100% of
        // SummaryBlocks and still returned empty (saves calls + protects 10/10 abstention!).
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
        let skip_multihop_empty_exhaustive = memories.is_empty() && pass1_exhaustively_swept;
        if self.config.enable_multihop_recall && has_active_memories && !skip_multihop_empty_exhaustive {
            let (msys, musr) = build_multihop_followup_prompt_with_keywords_and_sweep(
                query_text,
                &memories,
                &trace.selected_keywords,
                pass1_exhaustively_swept,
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
                                let pass1_recalled_ids: HashSet<i64> =
                                    memories.iter().map(|m| m.memory_id).collect();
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
                                        Some(&pass1_recalled_ids),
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
                                    memories = merge_recalled_memories(
                                        memories,
                                        pass2.memories,
                                        damping,
                                        None,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        // Single unified budget cap applied ONCE after Channel A + Channel B + Channel C (+ Pass 2) merge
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

    /// Strict 5-phase single recall pass (+ Channel C sequential bounded Aggregation sweep on Pass 1):
    /// - Phase 1: Prefix-KV-cached Keyword Selection + order-independent `intent` & `clue_axes`
    /// - Phase 2: SQLite inverted-index lookup + Safe SQL Subject-Profile Join + Pass-2 Hub-Intersection setup
    /// - Phase 3: `Join2FailFast(step_2a_route_only, step_2b_profile_scan)` (or sequential when `!parallel_profile_scan`)
    /// - Phase 4: Pre-Fallback Channel B safety net (`Auto` + `Factual` only — never double-scans)
    /// - Channel C (Pass 1 `Aggregation`): sequential bounded SummaryBlock sweep (+ 10K+ Manifest Router + two-level verification guard)
    /// - Phase 5: Unified fallback suppression (`RecallRoute::ProfileDirect`) or `run_summary_fallback`
    #[allow(clippy::too_many_arguments)]
    async fn recall_single_pass(
        &self,
        keyword_query: &str,
        relevance_query: &str,
        scan_profiles: bool,
        pass1_kw_ids: Option<&HashSet<i64>>,
        pass1_hub_kw_ids: Option<&HashSet<i64>>,
        pass1_recalled_ids: Option<&HashSet<i64>>,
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

        // Identify high-fanout Pass-1 hub keywords (>= 15 active hits) & DF map for IDF ranking
        let pass1_kw_df: HashMap<i64, usize> = if scan_profiles && !selected_kw_ids.is_empty() {
            self.store
                .count_active_hits_for_keywords(&self.config.namespace, &selected_kw_ids)?
        } else {
            HashMap::new()
        };
        let hub_kw_ids: HashSet<i64> = pass1_kw_df
            .iter()
            .filter(|&(_, &cnt)| cnt >= PASS1_HUB_THRESHOLD)
            .map(|(&kid, _)| kid)
            .collect();

        // Zero-LLM Calendar-Date Candidate Injection on Pass 1 (ignores `(Current date: ...)` wrapper)
        let date_candidates: Vec<MemoryRecord> = if scan_profiles {
            let ranges = crate::calendar::extract_query_date_ranges(relevance_query);
            if ranges.is_empty() {
                Vec::new()
            } else {
                self.store.lookup_active_memories_by_date_ranges(
                    &self.config.namespace,
                    &ranges,
                    16,
                )?
            }
        } else {
            Vec::new()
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

        // Prepare Channel A candidate tiers:
        // - Pass 1: IDF-weighted ranking + Zero-LLM Calendar-Date injection + Hub-Aware Two-Tier
        //   (`focused` specific/date candidates evaluated first for `DetailDirect`, then `hub_only`)
        // - Pass 2: 3-tier Hub-Intersection (`hub ∩ new`, then `new`, then full union)
        enum Step2APlan {
            NoKeywords,
            NoDbHits,
            SingleTier(Vec<(MemoryRecord, usize)>),
            Pass1HubTwoTier {
                focused: Vec<(MemoryRecord, usize)>,
                hub_only: Vec<(MemoryRecord, usize)>,
            },
            HubThreeTier {
                tier1: Vec<(MemoryRecord, usize)>,
                tier2: Vec<(MemoryRecord, usize)>,
                tier3: Vec<(MemoryRecord, usize)>,
            },
        }

        let step2a_plan = if selected_kw_ids.is_empty()
            && selected_kw_texts.is_empty()
            && date_candidates.is_empty()
        {
            Step2APlan::NoKeywords
        } else if scan_profiles {
            // Pass 1: IDF-weighted candidate scoring + Calendar-Date injection + Hub-Aware Two-Tier
            struct ScoredCand {
                rec: MemoryRecord,
                spec_hits: usize,
                idf_score: usize,
                total_hits: usize,
                is_date_hit: bool,
            }
            let mut by_id: HashMap<i64, ScoredCand> = HashMap::new();
            if !selected_kw_ids.is_empty() {
                for (rec, matched_kids) in self
                    .store
                    .lookup_memory_keyword_hits(&self.config.namespace, &selected_kw_ids)?
                {
                    let mut spec_hits = 0usize;
                    let mut idf_score = 0usize;
                    for kid in &matched_kids {
                        let df = pass1_kw_df.get(kid).copied().unwrap_or(1).max(1);
                        if !hub_kw_ids.contains(kid) {
                            spec_hits += 1;
                        }
                        idf_score = idf_score.saturating_add((1_000usize / df).max(10));
                    }
                    let total_hits = matched_kids.len();
                    by_id.insert(
                        rec.id,
                        ScoredCand {
                            rec,
                            spec_hits,
                            idf_score,
                            total_hits,
                            is_date_hit: false,
                        },
                    );
                }
            }
            if !selected_kw_texts.is_empty() {
                for (rec, text_ov) in self.store.lookup_memories_by_keywords(
                    &self.config.namespace,
                    &[],
                    &selected_kw_texts,
                )? {
                    let boost = text_ov.saturating_mul(100);
                    by_id
                        .entry(rec.id)
                        .and_modify(|e| {
                            e.spec_hits = e.spec_hits.saturating_add(text_ov);
                            e.idf_score = e.idf_score.saturating_add(boost);
                            e.total_hits = e.total_hits.saturating_add(text_ov);
                        })
                        .or_insert(ScoredCand {
                            rec,
                            spec_hits: text_ov,
                            idf_score: boost,
                            total_hits: text_ov,
                            is_date_hit: false,
                        });
                }
            }
            for rec in date_candidates {
                by_id
                    .entry(rec.id)
                    .and_modify(|e| {
                        e.is_date_hit = true;
                        e.idf_score = e.idf_score.saturating_add(120);
                    })
                    .or_insert(ScoredCand {
                        rec,
                        spec_hits: 0,
                        idf_score: 120,
                        total_hits: 1,
                        is_date_hit: true,
                    });
            }

            let sort_scored = |v: &mut Vec<ScoredCand>| {
                v.sort_by(|a, b| {
                    b.spec_hits
                        .cmp(&a.spec_hits)
                        .then_with(|| b.idf_score.cmp(&a.idf_score))
                        .then_with(|| b.total_hits.cmp(&a.total_hits))
                        .then_with(|| b.rec.created_at.cmp(&a.rec.created_at))
                        .then_with(|| a.rec.id.cmp(&b.rec.id))
                });
            };

            let mut focused_sc: Vec<ScoredCand> = Vec::new();
            let mut hub_only_sc: Vec<ScoredCand> = Vec::new();
            for sc in by_id.into_values() {
                if sc.spec_hits > 0 || sc.is_date_hit {
                    focused_sc.push(sc);
                } else {
                    hub_only_sc.push(sc);
                }
            }
            sort_scored(&mut focused_sc);
            sort_scored(&mut hub_only_sc);

            let t_th = self.config.dynamic_capacity_threshold();
            let existing_ids: HashSet<i64> = focused_sc
                .iter()
                .chain(hub_only_sc.iter())
                .map(|s| s.rec.id)
                .collect();
            let extra_subj_tokens: usize = subject_profiles
                .iter()
                .filter(|sp| !existing_ids.contains(&sp.id))
                .map(|sp| sp.detail_tokens)
                .sum();
            let focused_tokens: usize = focused_sc.iter().map(|s| s.rec.detail_tokens).sum();
            let hub_only_tokens: usize = hub_only_sc.iter().map(|s| s.rec.detail_tokens).sum();
            let total_union_tokens = focused_tokens + hub_only_tokens + extra_subj_tokens;

            let should_split_pass1 = !hub_kw_ids.is_empty()
                && !focused_sc.is_empty()
                && !hub_only_sc.is_empty()
                && total_union_tokens > t_th;

            if should_split_pass1 {
                let mut focused: Vec<(MemoryRecord, usize)> = focused_sc
                    .into_iter()
                    .map(|s| (s.rec, s.total_hits))
                    .collect();
                let mut hub_only: Vec<(MemoryRecord, usize)> = hub_only_sc
                    .into_iter()
                    .map(|s| (s.rec, s.total_hits))
                    .collect();
                let focused_ids: HashSet<i64> = focused.iter().map(|(r, _)| r.id).collect();
                let hub_ids: HashSet<i64> = hub_only.iter().map(|(r, _)| r.id).collect();
                // Keep `focused` inside `DetailDirect` threshold: include unseen subject profiles in
                // `focused` only when they still fit `<= t_th`, else place them in `hub_only`.
                let mut focused_tok_acc = focused_tokens;
                for sp in &subject_profiles {
                    if focused_ids.contains(&sp.id) || hub_ids.contains(&sp.id) {
                        continue;
                    }
                    if focused_tok_acc + sp.detail_tokens <= t_th {
                        focused_tok_acc += sp.detail_tokens;
                        focused.push((sp.clone(), 1));
                    } else {
                        hub_only.push((sp.clone(), 1));
                    }
                }
                Step2APlan::Pass1HubTwoTier { focused, hub_only }
            } else {
                let mut combined_sc = focused_sc;
                combined_sc.extend(hub_only_sc);
                sort_scored(&mut combined_sc);
                let mut candidates: Vec<(MemoryRecord, usize)> = combined_sc
                    .into_iter()
                    .map(|s| (s.rec, s.total_hits))
                    .collect();
                merge_subject_profiles(&mut candidates, &subject_profiles);
                if candidates.is_empty() {
                    Step2APlan::NoDbHits
                } else {
                    Step2APlan::SingleTier(candidates)
                }
            }
        } else {
            let selected_hub_ids: Vec<i64> = if let Some(p1_hubs) = pass1_hub_kw_ids {
                selected_kw_ids
                    .iter()
                    .copied()
                    .filter(|kid| p1_hubs.contains(kid))
                    .collect()
            } else {
                Vec::new()
            };
            let new_kw_ids: Vec<i64> = if let Some(p1_ids) = pass1_kw_ids {
                selected_kw_ids
                    .iter()
                    .copied()
                    .filter(|kid| !p1_ids.contains(kid))
                    .collect()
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
                ProfileScanPolicy::Auto => matches!(
                    intent,
                    QueryIntent::Personalization
                        | QueryIntent::Inferential
                        | QueryIntent::Aggregation
                ),
                ProfileScanPolicy::Off => false,
            };

        let chan_b_min_conf = profile_min_conf_for_intent(
            intent,
            self.config.min_relevance_confidence,
            self.config.aggregation_min_confidence,
        );

        let step_2a_fut = async {
            let mut local_trace = RecallTrace::default();
            let mut evaluated_ids: HashSet<i64> = HashSet::new();
            match step2a_plan {
                Step2APlan::NoKeywords => Ok((
                    Vec::<RecalledMemory>::new(),
                    Some(FallbackReason::NoKeywordsSelected),
                    local_trace,
                    evaluated_ids,
                    false,
                )),
                Step2APlan::NoDbHits => Ok((
                    Vec::<RecalledMemory>::new(),
                    Some(FallbackReason::NoDatabaseHits),
                    local_trace,
                    evaluated_ids,
                    false,
                )),
                Step2APlan::SingleTier(candidates) => {
                    for (r, _) in &candidates {
                        evaluated_ids.insert(r.id);
                    }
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
                    let lossless = local_trace.route == Some(RecallRoute::DetailDirect);
                    let fb = if hits.is_empty() {
                        Some(FallbackReason::FalsePositiveRejected)
                    } else {
                        None
                    };
                    Ok((hits, fb, local_trace, evaluated_ids, lossless))
                }
                Step2APlan::Pass1HubTwoTier { focused, hub_only } => {
                    for (r, _) in &focused {
                        evaluated_ids.insert(r.id);
                    }
                    let focused_hits = route_candidates(
                        &self.config,
                        &self.comparison_backend,
                        relevance_query,
                        intent,
                        &clue_axes,
                        focused,
                        &mut local_trace,
                    )
                    .await?;
                    let mut lossless = local_trace.route == Some(RecallRoute::DetailDirect);
                    let max_conf = focused_hits
                        .iter()
                        .map(|h| h.confidence)
                        .fold(0.0f32, f32::max);
                    let focused_sufficient = match intent {
                        QueryIntent::Factual => {
                            max_conf >= 0.85
                                || focused_hits.iter().any(|h| {
                                    h.memory_kind == MemoryKind::Episodic && h.confidence >= 0.75
                                })
                        }
                        QueryIntent::Personalization
                        | QueryIntent::Inferential
                        | QueryIntent::Aggregation => focused_hits.len() >= 3 && max_conf >= 0.80,
                    };
                    if focused_sufficient || hub_only.is_empty() {
                        let fb = if focused_hits.is_empty() {
                            Some(FallbackReason::FalsePositiveRejected)
                        } else {
                            None
                        };
                        return Ok((focused_hits, fb, local_trace, evaluated_ids, lossless));
                    }

                    for (r, _) in &hub_only {
                        evaluated_ids.insert(r.id);
                    }
                    let mut hub_trace = RecallTrace::default();
                    let hub_hits = route_candidates(
                        &self.config,
                        &self.comparison_backend,
                        relevance_query,
                        intent,
                        &clue_axes,
                        hub_only,
                        &mut hub_trace,
                    )
                    .await?;
                    lossless = lossless && hub_trace.route == Some(RecallRoute::DetailDirect);
                    let focused_route = local_trace.route;
                    let total_cands = local_trace.candidate_count + hub_trace.candidate_count;
                    let total_det_toks =
                        local_trace.candidate_detail_tokens + hub_trace.candidate_detail_tokens;
                    let total_sum_toks =
                        local_trace.candidate_summary_tokens + hub_trace.candidate_summary_tokens;
                    merge_step2a_trace(&mut local_trace, &hub_trace);
                    local_trace.candidate_count = total_cands;
                    local_trace.candidate_detail_tokens = total_det_toks;
                    local_trace.candidate_summary_tokens = total_sum_toks;
                    if hub_hits.is_empty() && focused_route.is_some() {
                        local_trace.route = focused_route;
                    }
                    let merged = merge_recalled_memories(focused_hits, hub_hits, 1.0, None);
                    let fb = if merged.is_empty() {
                        Some(FallbackReason::FalsePositiveRejected)
                    } else {
                        None
                    };
                    Ok((merged, fb, local_trace, evaluated_ids, lossless))
                }
                Step2APlan::HubThreeTier {
                    tier1,
                    tier2,
                    mut tier3,
                } => {
                    let has_new_hit = |hits: &[RecalledMemory]| -> bool {
                        match pass1_recalled_ids {
                            Some(prev) => hits.iter().any(|h| !prev.contains(&h.memory_id)),
                            None => !hits.is_empty(),
                        }
                    };
                    let mut all_lossless = true;
                    if !tier1.is_empty() {
                        for (r, _) in &tier1 {
                            evaluated_ids.insert(r.id);
                        }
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
                        all_lossless &= local_trace.route == Some(RecallRoute::DetailDirect);
                        if has_new_hit(&hits) {
                            return Ok((hits, None, local_trace, evaluated_ids, all_lossless));
                        }
                    }
                    if !tier2.is_empty() {
                        for (r, _) in &tier2 {
                            evaluated_ids.insert(r.id);
                        }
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
                        all_lossless &= local_trace.route == Some(RecallRoute::DetailDirect);
                        if has_new_hit(&hits) {
                            return Ok((hits, None, local_trace, evaluated_ids, all_lossless));
                        }
                    }
                    tier3.retain(|(r, _)| !evaluated_ids.contains(&r.id));
                    if !tier3.is_empty() {
                        for (r, _) in &tier3 {
                            evaluated_ids.insert(r.id);
                        }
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
                        all_lossless &= local_trace.route == Some(RecallRoute::DetailDirect);
                        if has_new_hit(&hits) {
                            return Ok((hits, None, local_trace, evaluated_ids, all_lossless));
                        }
                    }
                    Ok((
                        Vec::new(),
                        Some(FallbackReason::FalsePositiveRejected),
                        local_trace,
                        evaluated_ids,
                        all_lossless,
                    ))
                }
            }
        };

        let mut chan_b_hits: Vec<RecalledMemory> = Vec::new();
        let (
            mut chan_a_hits,
            step2a_fallback_reason,
            step2a_trace,
            chan_a_evaluated_ids,
            chan_a_lossless_detail,
        ) = if run_chan_b_phase3 {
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

        // ===== Phase 4: Pre-Fallback Channel B (`Auto` + `Factual` only; never double-scans) =====
        if !run_chan_b_phase3
            && chan_a_hits.is_empty()
            && has_profile_blocks
            && self.config.profile_scan_policy == ProfileScanPolicy::Auto
            && intent == QueryIntent::Factual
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

        // ===== Channel C: Bounded Sequential Summary Sweep on Pass-1 `Aggregation` =====
        // 0% extra calls/latency on Factual, Personalization, or Inferential queries.
        let mut chan_c_ran = false;
        let mut exhaustively_swept_summaries = false;
        if scan_profiles
            && intent == QueryIntent::Aggregation
            && self.config.max_aggregation_sweep_blocks > 0
        {
            chan_c_ran = true;
            let chan_a_was_empty = chan_a_hits.is_empty();
            let effective_agg_min_conf = self
                .config
                .aggregation_min_confidence
                .max(self.config.min_relevance_confidence);

            let all_summary_blocks = self.store.list_blocks(
                &self.config.namespace,
                BlockKind::Summary,
                self.config.hit_rate_window_queries,
                self.config.active_block_cold_start_boost,
            )?;
            let active_by_block = self
                .store
                .active_episodic_ids_by_block(&self.config.namespace)?;
            let non_empty_blocks: Vec<BlockMetadata> = all_summary_blocks
                .into_iter()
                .filter(|b| {
                    active_by_block
                        .get(&b.block_id)
                        .is_some_and(|ids| !ids.is_empty())
                })
                .collect();

            // Uncovered-block pruning applies ONLY on supplemental sweeps when Channel A evaluated
            // every candidate losslessly via `DetailDirect` (never when Channel A compressed a
            // hub-bloated pool through `SummaryThenDetail` / `LargeSummaryBatched`).
            let uncovered_blocks: Vec<BlockMetadata> =
                if chan_a_was_empty || !chan_a_lossless_detail {
                    non_empty_blocks.clone()
                } else {
                    non_empty_blocks
                        .iter()
                        .filter(|b| {
                            active_by_block.get(&b.block_id).is_some_and(|ids| {
                                ids.iter().any(|id| !chan_a_evaluated_ids.contains(id))
                            })
                        })
                        .cloned()
                        .collect()
                };

            if uncovered_blocks.is_empty() {
                if !non_empty_blocks.is_empty() && chan_a_lossless_detail {
                    // 100% of non-empty SummaryBlocks were already evaluated losslessly in DetailDirect.
                    exhaustively_swept_summaries = true;
                }
                if chan_a_was_empty {
                    if !chan_b_hits.is_empty() {
                        trace.route = Some(RecallRoute::ProfileDirect);
                        trace.fallback_reason = Some(FallbackReason::None);
                    } else {
                        trace.route = Some(RecallRoute::SummaryFallbackScan);
                        trace.fallback_reason = Some(
                            step2a_fallback_reason.unwrap_or(FallbackReason::NoKeywordsSelected),
                        );
                    }
                }
            } else {
                trace.aggregation_sweep_triggered = true;
                let k = self.config.max_aggregation_sweep_blocks;
                let mut active_tail: Option<BlockMetadata> = None;
                let mut uncovered_sealed: Vec<BlockMetadata> = Vec::new();
                for blk in uncovered_blocks {
                    if blk.status == BlockStatus::Active && active_tail.is_none() {
                        active_tail = Some(blk);
                    } else {
                        uncovered_sealed.push(blk);
                    }
                }
                uncovered_sealed.sort_by(|a, b| {
                    b.recent_hit_rate
                        .partial_cmp(&a.recent_hit_rate)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| b.block_id.cmp(&a.block_id))
                });

                let sealed_slots = k.saturating_sub(usize::from(active_tail.is_some()));
                let all_uncovered_selected: bool;
                let mut selected_block_ids: Vec<i64> = Vec::with_capacity(k);
                if let Some(ref tail) = active_tail {
                    selected_block_ids.push(tail.block_id);
                }

                if sealed_slots == 0 {
                    // K == 1 and active_tail consumed the only slot: 0 sealed blocks, 0 manifest calls.
                    all_uncovered_selected = uncovered_sealed.is_empty();
                } else if uncovered_sealed.len() <= sealed_slots {
                    all_uncovered_selected = true;
                    selected_block_ids.extend(uncovered_sealed.iter().map(|b| b.block_id));
                } else {
                    all_uncovered_selected = false;
                    let picked = select_sealed_blocks_via_manifest(
                        &self.config,
                        &self.store,
                        &self.comparison_backend,
                        relevance_query,
                        &clue_axes,
                        &selected_kw_ids,
                        &uncovered_sealed,
                        sealed_slots,
                        trace,
                    )
                    .await?;
                    selected_block_ids.extend(picked);
                }

                if chan_a_was_empty {
                    trace.fallback_reason = Some(
                        step2a_fallback_reason.unwrap_or(FallbackReason::NoKeywordsSelected),
                    );
                }

                let scan_opts = SummaryScanOptions {
                    exhaustive: true,
                    min_confidence: effective_agg_min_conf,
                    max_blocks: Some(k),
                    override_trace_route: chan_a_was_empty,
                    allowed_block_ids: Some(selected_block_ids),
                };
                let scan_res = run_summary_fallback_with_options(
                    &self.config,
                    &self.store,
                    &self.comparison_backend,
                    relevance_query,
                    &clue_axes,
                    trace,
                    &scan_opts,
                )
                .await;

                match scan_res {
                    Ok(mut scan_out) => {
                        exhaustively_swept_summaries = !non_empty_blocks.is_empty()
                            && all_uncovered_selected
                            && scan_out.scanned_all_scheduled;

                        // Two-level bounded detail verification guard on weak pure-fallback Channel C hits.
                        if chan_a_was_empty && !scan_out.memories.is_empty() {
                            let max_conf = scan_out
                                .memories
                                .iter()
                                .map(|m| m.confidence)
                                .fold(0.0f32, f32::max);
                            if max_conf < 0.80 {
                                scan_out.memories = verify_recalled_details_bounded(
                                    &self.config,
                                    &self.comparison_backend,
                                    &scan_out.memories,
                                    relevance_query,
                                    &clue_axes,
                                    effective_agg_min_conf,
                                    trace,
                                )
                                .await?;
                            }
                        }

                        if chan_a_was_empty {
                            chan_a_hits = scan_out.memories;
                        } else if !scan_out.memories.is_empty() {
                            chan_a_hits = merge_recalled_memories(
                                chan_a_hits,
                                scan_out.memories,
                                0.98,
                                Some(self.config.min_relevance_confidence),
                            );
                        }
                    }
                    Err(e) => {
                        if chan_a_was_empty {
                            return Err(e);
                        }
                        // Supplemental Channel C degrades gracefully on backend error: keep Channel A hits.
                        exhaustively_swept_summaries = false;
                    }
                }
            }
        }

        // ===== Phase 5: Strict Fallback Decision & `RecallRoute::ProfileDirect` =====
        // Fallback Symmetry Guard: on `Factual` queries, weak Profile-only Channel A hits (< 0.85)
        // must not suppress Phase-5 SummaryFallbackScan (matching Channel B's strict 0.90 bar).
        let only_weak_profile_in_chan_a = !chan_a_hits.is_empty()
            && intent == QueryIntent::Factual
            && chan_a_hits
                .iter()
                .all(|m| m.memory_kind == MemoryKind::Profile)
            && chan_a_hits
                .iter()
                .map(|m| m.confidence)
                .fold(0.0f32, f32::max)
                < 0.85;
        if !chan_c_ran && (chan_a_hits.is_empty() || only_weak_profile_in_chan_a) {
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
                if chan_a_hits.is_empty() {
                    trace.route = Some(RecallRoute::ProfileDirect);
                }
                trace.fallback_reason = Some(FallbackReason::None);
            } else {
                trace.fallback_reason = Some(step2a_fallback_reason.unwrap_or(
                    if only_weak_profile_in_chan_a {
                        FallbackReason::FalsePositiveRejected
                    } else {
                        FallbackReason::NoKeywordsSelected
                    },
                ));
                let fb_out = run_summary_fallback_with_options(
                    &self.config,
                    &self.store,
                    &self.comparison_backend,
                    relevance_query,
                    &clue_axes,
                    trace,
                    &SummaryScanOptions {
                        exhaustive: false,
                        min_confidence: self.config.min_relevance_confidence,
                        max_blocks: None,
                        override_trace_route: chan_a_hits.is_empty(),
                        allowed_block_ids: None,
                    },
                )
                .await?;
                exhaustively_swept_summaries = fb_out.scanned_all_scheduled;
                if chan_a_hits.is_empty() {
                    chan_a_hits = fb_out.memories;
                } else if !fb_out.memories.is_empty() {
                    chan_a_hits = merge_recalled_memories(chan_a_hits, fb_out.memories, 1.0, None);
                }
            }
        }

        // Merge Channel A + Channel B (dedupe by memory_id, keeping max confidence & richer payload)
        let memories = if chan_b_hits.is_empty() {
            chan_a_hits
        } else {
            merge_recalled_memories(chan_a_hits, chan_b_hits, 1.0, None)
        };

        Ok(SinglePassOutput {
            memories,
            selected_kw_ids: selected_kw_id_set,
            hub_kw_ids,
            exhaustively_swept_summaries,
        })
    }

    /// Zero-LLM budget-adaptive two-tier active session sibling expansion:
    /// Keeps ALL primary hits intact, then uses a budget adaptive to primary context size
    /// (generous when primaries are compact, tightened to <= 1,024 tokens / 1 sibling per session
    /// when primaries already exceed 3,500 tokens or 10 hits) to attach unseen active episodic
    /// sibling memories (prioritizing Turn 1 `min_episodic_id` AND final `max_episodic_id`),
    /// using quality-aware turn deduplication and skipping coarse tags (`> 12` active episodic).
    fn expand_active_session_siblings(&self, primaries: Vec<RecalledMemory>) -> Vec<RecalledMemory> {
        const COARSE_SOURCE_TAG_LIMIT: usize = 12;

        let main_budget = self.config.main_model_injection_budget;
        let used_tokens: usize = primaries
            .iter()
            .map(|m| estimate_tokens(&m.content))
            .sum();
        let remaining = main_budget.saturating_sub(used_tokens);
        let (sibling_budget, max_sessions_to_expand, max_siblings_per_session) =
            if used_tokens >= 3_500 || primaries.len() >= 10 {
                (remaining.min(1_024), 3usize, 1usize)
            } else if used_tokens < 2_500 {
                (remaining.min(main_budget / 2), 5usize, 4usize)
            } else {
                (remaining.min(main_budget / 2), 4usize, 3usize)
            };
        if sibling_budget < 64 {
            return primaries;
        }

        let min_parent_conf = self.config.min_relevance_confidence;
        let mut seen_ids: HashSet<i64> = primaries.iter().map(|m| m.memory_id).collect();
        // Quality-aware turn map seeded from all primary hits (never lets clipped Profile strip full Episodic).
        let mut seen_turn_quality: TurnQualityMap = HashMap::new();
        for m in &primaries {
            record_turn_quality(&mut seen_turn_quality, m.source_id.as_deref(), &m.content);
        }

        // Track (source_id, best_conf, primary_memory_ids)
        let mut top_sources: Vec<(String, f32, Vec<i64>)> = Vec::new();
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
            if let Some(existing) = top_sources.iter_mut().find(|(s, _, _)| s == sid) {
                if m.confidence > existing.1 {
                    existing.1 = m.confidence;
                }
                existing.2.push(m.memory_id);
            } else {
                top_sources.push((sid.to_string(), m.confidence, vec![m.memory_id]));
            }
        }
        top_sources.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        top_sources.truncate(max_sessions_to_expand);

        let mut sibling_used = 0usize;
        let mut siblings_by_source: HashMap<String, Vec<RecalledMemory>> = HashMap::new();

        for (sid, parent_conf, primary_ids) in top_sources {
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

            // `rows` is returned in `id ASC` order; prioritize BOTH Turn 1 (`min_episodic_id`)
            // AND final artifact (`max_episodic_id`), then immediate neighbors of recalled primaries.
            let min_episodic_id = rows.first().map(|r| r.id);
            let max_episodic_id = rows.last().map(|r| r.id);
            rows.sort_by_key(|r| {
                let is_bookend = Some(r.id) == min_episodic_id || Some(r.id) == max_episodic_id;
                let min_dist = primary_ids
                    .iter()
                    .map(|&pid| r.id.abs_diff(pid))
                    .min()
                    .unwrap_or(u64::MAX);
                (!is_bookend, min_dist, r.id)
            });

            let damped_conf = (parent_conf * 0.75).min(0.65);
            let mut added_for_session = 0usize;
            let mut session_siblings: Vec<RecalledMemory> = Vec::new();
            for rec in rows {
                if added_for_session >= max_siblings_per_session {
                    break;
                }
                if !seen_ids.insert(rec.id) {
                    continue;
                }
                let deduped_content =
                    dedupe_turns_with_quality(Some(&sid), &rec.detail_content, &seen_turn_quality);
                let mut content = deduped_content;
                let mut granularity = ReturnedGranularity::Detail;
                let mut est = estimate_tokens(&content);
                if sibling_used + est > sibling_budget {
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
                record_turn_quality(&mut seen_turn_quality, Some(&sid), &content);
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
        let windows = partition_session_windows(&req.turns, 24_000, 40);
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

            let (profile_items, memory_items, _) = match extract_json_object(&resp.text) {
                Ok(val) => parse_session_extraction(val),
                Err(_) => (Vec::new(), Vec::new(), Vec::new()),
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
                let summary = raw_summary.to_string();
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
                // Hold raw_summary until AFTER the Profile-Demotion Guard so promoted profiles
                // never get double-stamped with `[existing_date]`.
                let summary = raw_summary.to_string();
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

        // Apply date anchor strictly to Episodic summaries AFTER the Profile-Demotion Guard.
        for item in &mut prepared {
            if item.memory_kind == MemoryKind::Episodic {
                item.summary = prepend_date_anchor(&item.summary, existing_date);
            }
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
            forgotten_ids: Vec::new(),
            blocked_forget_ids: Vec::new(),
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
    exhaustively_swept_summaries: bool,
}

fn profile_min_conf_for_intent(intent: QueryIntent, base_floor: f32, agg_floor: f32) -> f32 {
    match intent {
        QueryIntent::Factual => base_floor.max(0.75),
        QueryIntent::Aggregation => base_floor.max(agg_floor),
        QueryIntent::Inferential => base_floor.max(0.60),
        QueryIntent::Personalization => base_floor,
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

fn is_cjk_char(c: char) -> bool {
    matches!(
        c as u32,
        0x3040..=0x30FF
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xAC00..=0xD7AF
            | 0xF900..=0xFAFF
            | 0x20000..=0x2A6DF
    )
}

/// CJK-aware normalized token set: emits lowercase non-CJK alphanumeric words (`len >= 2`)
/// PLUS CJK character bigrams (and single CJK chars for 1-char CJK spans) so Chinese text is
/// never collapsed into a single giant token.
fn normalized_summary_tokens(s: &str) -> HashSet<String> {
    let mut out = HashSet::new();
    let mut ascii_buf = String::new();
    let mut cjk_buf: Vec<char> = Vec::new();

    let flush_ascii = |buf: &mut String, set: &mut HashSet<String>| {
        if buf.chars().count() >= 2
            || (!buf.is_empty() && buf.bytes().all(|b| b.is_ascii_digit()))
        {
            set.insert(buf.to_lowercase());
        }
        buf.clear();
    };
    let flush_cjk = |buf: &mut Vec<char>, set: &mut HashSet<String>| {
        if buf.len() == 1 {
            set.insert(buf[0].to_string());
        } else if buf.len() >= 2 {
            for w in buf.windows(2) {
                let mut bi = String::with_capacity(6);
                bi.push(w[0]);
                bi.push(w[1]);
                set.insert(bi);
            }
        }
        buf.clear();
    };

    for c in s.chars() {
        if is_cjk_char(c) {
            flush_ascii(&mut ascii_buf, &mut out);
            cjk_buf.push(c);
        } else if c.is_alphanumeric() {
            flush_cjk(&mut cjk_buf, &mut out);
            ascii_buf.push(c);
        } else {
            flush_ascii(&mut ascii_buf, &mut out);
            flush_cjk(&mut cjk_buf, &mut out);
        }
    }
    flush_ascii(&mut ascii_buf, &mut out);
    flush_cjk(&mut cjk_buf, &mut out);
    out
}

/// Return true if `inner` is a coarse date/year tag (e.g. `2026`, `2026-05`, `2026年5月`,
/// `May 2026`, `2026-Q1`) without matching arbitrary non-date tags containing digits like
/// `P0`, `v0.5`, `M4 Max`, `Issue #42`, or `HTTP/2`.
fn is_coarse_date_bracket(inner: &str) -> bool {
    let mut has_year = false;
    let mut saw_token = false;
    for raw in inner.split(|c: char| {
        c.is_whitespace() || matches!(c, '-' | '/' | '.' | ',' | ':' | '(' | ')' | '年' | '月' | '日')
    }) {
        if raw.is_empty() {
            continue;
        }
        saw_token = true;
        if raw.chars().all(|c| c.is_ascii_digit()) {
            if raw.len() == 4 {
                if let Ok(y) = raw.parse::<u32>() {
                    if (1900..=2999).contains(&y) {
                        has_year = true;
                        continue;
                    }
                }
            }
            if raw.len() <= 2 {
                continue;
            }
            return false;
        }
        let low = raw.to_ascii_lowercase();
        let ok_word = matches!(
            low.as_str(),
            "jan"
                | "january"
                | "feb"
                | "february"
                | "mar"
                | "march"
                | "apr"
                | "april"
                | "may"
                | "jun"
                | "june"
                | "jul"
                | "july"
                | "aug"
                | "august"
                | "sep"
                | "sept"
                | "september"
                | "oct"
                | "october"
                | "nov"
                | "november"
                | "dec"
                | "december"
                | "mon"
                | "tue"
                | "tues"
                | "wed"
                | "thu"
                | "thur"
                | "thurs"
                | "fri"
                | "sat"
                | "sun"
                | "q1"
                | "q2"
                | "q3"
                | "q4"
                | "am"
                | "pm"
                | "utc"
                | "gmt"
        );
        if !ok_word {
            return false;
        }
    }
    saw_token && has_year
}

/// Strip a leading bracketed date prefix like `"[2026-01-01] "`, `"[2026-01-01 14:30] "`, or
/// `"[2026-05] "` without stripping non-date tags such as `"[P0]"`, `"[v0.5]"`, or `"[M4 Max]"`.
fn strip_leading_bracket_date(s: &str) -> &str {
    let trimmed = s.trim();
    if let Some(rest) = trimmed.strip_prefix('[') {
        if let Some(end) = rest.find(']') {
            let inner = rest[..end].trim();
            if !inner.is_empty()
                && inner.chars().count() <= 40
                && (parse_event_time_key(inner).is_some() || is_coarse_date_bracket(inner))
            {
                return rest[end + 1..].trim_start();
            }
        }
    }
    trimmed
}

fn collapse_ws_lower(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_ws = true;
    for c in s.chars() {
        if c.is_whitespace() {
            if !prev_ws {
                out.push(' ');
                prev_ws = true;
            }
        } else {
            for lc in c.to_lowercase() {
                out.push(lc);
            }
            prev_ws = false;
        }
    }
    out.trim_end().to_string()
}

fn quote_has_erasure_cue(q_norm: &str) -> bool {
    const CUES: &[&str] = &[
        // English
        "forget",
        "delete",
        "erase",
        "remove",
        "redact",
        "revoke",
        "drop",
        "clear",
        "wipe",
        "purge",
        "stop remembering",
        "don't remember",
        "do not remember",
        "no longer remember",
        // Chinese
        "忘",
        "删",
        "清除",
        "移除",
        "抹除",
        "撤销",
        "去掉",
        "不要记",
        "别记",
        // Japanese / Korean
        "忘れ",
        "削除",
        "消去",
        "잊어",
        "삭제",
        "지워",
        // Russian / Spanish / French / German / Portuguese / Arabic
        "забуд",
        "удал",
        "сотр",
        "olvid",
        "elimin",
        "borr",
        "oubli",
        "supprim",
        "effac",
        "vergiss",
        "lösch",
        "entfern",
        "esquec",
        "apag",
        "انس",
        "احذف",
    ];
    CUES.iter().any(|cue| q_norm.contains(cue))
}

/// Verify extracted `forget_requests`: require non-empty target & quote (`>= 4` non-ws chars or
/// `>= 2` CJK chars), explicit erasure intent cue inside `quote`, and verbatim presence
/// (case-insensitive, whitespace-collapsed) inside a **human** (non-assistant/non-tool/non-system)
/// turn within `win_bounds`.
fn verify_forget_requests(
    raw: Vec<ForgetRequestExtraction>,
    turns: &[SessionTurn],
    win_bounds: (usize, usize),
) -> Vec<ForgetRequestExtraction> {
    if raw.is_empty() || turns.is_empty() {
        return Vec::new();
    }
    let start_idx = win_bounds.0.saturating_sub(1).min(turns.len());
    let end_idx = win_bounds.1.min(turns.len());
    if start_idx >= end_idx {
        return Vec::new();
    }
    let human_turns_norm: Vec<String> = turns[start_idx..end_idx]
        .iter()
        .filter(|t| !is_non_human_role(t.role.trim()))
        .map(|t| collapse_ws_lower(&t.content))
        .collect();
    if human_turns_norm.is_empty() {
        return Vec::new();
    }

    let mut verified = Vec::new();
    let mut seen_pairs: HashSet<(String, String)> = HashSet::new();
    for req in raw {
        let target = req.target.trim();
        let quote = req.quote.trim();
        if target.is_empty() || quote.is_empty() {
            continue;
        }
        let alnum_chars = quote.chars().filter(|c| c.is_alphanumeric()).count();
        let cjk_chars = quote.chars().filter(|&c| is_cjk_char(c)).count();
        if alnum_chars < 4 && cjk_chars < 2 {
            continue;
        }
        let q_norm = collapse_ws_lower(quote);
        if !quote_has_erasure_cue(&q_norm) {
            continue;
        }
        if human_turns_norm.iter().any(|turn| turn.contains(&q_norm))
            && seen_pairs.insert((collapse_ws_lower(target), q_norm))
        {
            verified.push(ForgetRequestExtraction {
                target: target.to_string(),
                quote: quote.to_string(),
            });
        }
    }
    verified
}

/// Uncovered-remainder pure-forget meta-echo detector for single-turn human inputs:
/// removes all verified `quote` spans and returns `true` ONLY when remaining text has `<= 8`
/// non-CJK alphanumeric chars AND `<= 3` CJK chars (suppresses `"Please forget X"` without ever
/// suppressing compound commands in Latin, CJK, Cyrillic, Arabic, etc.).
fn is_pure_forget_single_turn(
    turns: &[SessionTurn],
    verified: &[ForgetRequestExtraction],
) -> bool {
    if turns.len() != 1 || verified.is_empty() || is_non_human_role(turns[0].role.trim()) {
        return false;
    }
    let mut rem = collapse_ws_lower(&turns[0].content);
    for f in verified {
        let q_norm = collapse_ws_lower(&f.quote);
        if !q_norm.is_empty() {
            rem = rem.replace(&q_norm, " ");
        }
    }
    let rem_non_cjk_alnum = rem
        .chars()
        .filter(|&c| c.is_alphanumeric() && !is_cjk_char(c))
        .count();
    let rem_cjk = rem.chars().filter(|&c| is_cjk_char(c)).count();
    rem_non_cjk_alnum <= 8 && rem_cjk <= 3
}

/// Strip any LF or CRLF `Source turns:` section (or leading `Source turns:`) and return the trimmed base detail.
fn strip_source_turns_base(detail: &str) -> &str {
    let leading = detail.trim_start();
    if leading.starts_with("Source turns:\n") || leading.starts_with("Source turns:\r\n") {
        return "";
    }
    let cut = [
        "\r\nSource turns:\r\n",
        "\r\nSource turns:\n",
        "\nSource turns:\r\n",
        "\nSource turns:\n",
    ]
    .iter()
    .filter_map(|marker| detail.find(marker))
    .min();
    match cut {
        Some(idx) => detail[..idx].trim(),
        None => detail.trim(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum DurationUnitFamily {
    Hour,
    Minute,
    Day,
    Week,
    Month,
    Year,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum NumericAnchor {
    FullDate(i32, u32, u32),
    MonthDay(u32, u32),
    Duration(String, DurationUnitFamily),
    NumericToken(String),
}

/// Normalize a decimal/integer string (e.g. `"05"` -> `"5"`, `"1,500"` -> `"1500"`, `"2.50"` -> `"2.5"`, `"2.0"` -> `"2"`).
fn normalize_numeric_str(raw: &str) -> String {
    let cleaned: String = raw.chars().filter(|&c| c != ',').collect();
    if let Some((int_part, frac_part)) = cleaned.split_once('.') {
        let int_trim = int_part.trim_start_matches('0');
        let int_norm = if int_trim.is_empty() { "0" } else { int_trim };
        let frac_trim = frac_part.trim_end_matches('0');
        if frac_trim.is_empty() {
            int_norm.to_string()
        } else {
            format!("{int_norm}.{frac_trim}")
        }
    } else {
        let int_trim = cleaned.trim_start_matches('0');
        if int_trim.is_empty() {
            "0".to_string()
        } else {
            int_trim.to_string()
        }
    }
}

fn is_english_month_word(w: &str) -> Option<u32> {
    match w.trim_end_matches('.') {
        "jan" | "january" => Some(1),
        "feb" | "february" => Some(2),
        "mar" | "march" => Some(3),
        "apr" | "april" => Some(4),
        "may" => Some(5),
        "jun" | "june" => Some(6),
        "jul" | "july" => Some(7),
        "aug" | "august" => Some(8),
        "sep" | "sept" | "september" => Some(9),
        "oct" | "october" => Some(10),
        "nov" | "november" => Some(11),
        "dec" | "december" => Some(12),
        _ => None,
    }
}

fn strip_ordinal_suffix(tok: &str) -> &str {
    for suf in ["st", "nd", "rd", "th"] {
        if let Some(stem) = tok.strip_suffix(suf) {
            if !stem.is_empty() && stem.chars().all(|c| c.is_ascii_digit()) {
                return stem;
            }
        }
    }
    tok
}

fn parse_day_word(tok: &str) -> Option<u32> {
    let stem = strip_ordinal_suffix(tok);
    if stem.is_empty() || stem.len() > 2 || !stem.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let d: u32 = stem.parse().ok()?;
    (1..=31).contains(&d).then_some(d)
}

fn parse_year_word(tok: &str) -> Option<i32> {
    if tok.len() != 4 || !tok.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let y: i32 = tok.parse().ok()?;
    (1900..=2999).contains(&y).then_some(y)
}

fn ascii_duration_unit(w: &str) -> Option<DurationUnitFamily> {
    match w {
        "hour" | "hours" | "hr" | "hrs" | "h" => Some(DurationUnitFamily::Hour),
        "min" | "mins" | "minute" | "minutes" => Some(DurationUnitFamily::Minute),
        "day" | "days" => Some(DurationUnitFamily::Day),
        "week" | "weeks" => Some(DurationUnitFamily::Week),
        "month" | "months" => Some(DurationUnitFamily::Month),
        "year" | "years" => Some(DurationUnitFamily::Year),
        _ => None,
    }
}

fn cjk_duration_unit_prefix(rest: &str) -> Option<(DurationUnitFamily, usize)> {
    // Deliberately exclude bare `月` so calendar months like `5月` are not misclassified as durations.
    const PAIRS: &[(&str, DurationUnitFamily)] = &[
        ("小时", DurationUnitFamily::Hour),
        ("分钟", DurationUnitFamily::Minute),
        ("个月", DurationUnitFamily::Month),
        ("星期", DurationUnitFamily::Week),
        ("天", DurationUnitFamily::Day),
        ("周", DurationUnitFamily::Week),
        ("年", DurationUnitFamily::Year),
    ];
    for &(pat, fam) in PAIRS {
        if rest.starts_with(pat) {
            return Some((fam, pat.len()));
        }
    }
    None
}

fn is_ascii_spec_unit(w: &str) -> bool {
    matches!(
        w,
        "gb" | "tb"
            | "mb"
            | "kb"
            | "ghz"
            | "mhz"
            | "km"
            | "mi"
            | "miles"
            | "mile"
            | "mph"
            | "lbs"
            | "lb"
            | "kg"
            | "cm"
            | "mm"
            | "ft"
            | "k"
            | "usd"
            | "cny"
            | "eur"
            | "gbp"
            | "jpy"
            | "rpm"
            | "fps"
            | "hz"
            | "ms"
            | "px"
            | "w"
            | "v"
    )
}

fn span_is_free(covered: &[bool], start: usize, end: usize) -> bool {
    start < end && end <= covered.len() && !covered[start..end].iter().any(|&c| c)
}

fn mark_span(covered: &mut [bool], start: usize, end: usize) {
    let hi = end.min(covered.len());
    for b in &mut covered[start..hi] {
        *b = true;
    }
}

fn gap_is_ws_only(gap: &str) -> bool {
    gap.len() <= 4 && !gap.is_empty() && gap.chars().all(char::is_whitespace)
}

fn gap_is_date_ws_comma(gap: &str) -> bool {
    gap.len() <= 4
        && !gap.is_empty()
        && gap
            .chars()
            .all(|c| c.is_whitespace() || c == ',' || c == '，')
}

/// Extract canonical immutable date, duration, and numeric/spec anchors from `text_lower`
/// using non-overlapping UTF-8-safe byte spans:
/// - Symmetrical across ISO (`2023-05-06`), slash (`2023/5/6`), CJK (`2023年5月6日/号`),
///   English `Month D, YYYY` and `D [of] Month, YYYY` (`Sept`/`Sep.`/ordinals).
/// - Symmetrical across English/hyphenated/CJK durations (`5 hours` == `5-hour` == `5 hrs` == `5小时`).
/// - Immune to CJK gluing (`128GB电脑`, `2只猫和3只狗`) and substring collisions (`May 1` vs `May 15`,
///   `$50` vs `$500`, `5 hours` vs `15 hours`), while allowing bare single-digit count increments (`2 cats -> 3 cats`).
fn extract_numeric_anchors(text_lower: &str) -> HashSet<NumericAnchor> {
    let bytes = text_lower.as_bytes();
    let len = bytes.len();
    let mut covered = vec![false; len];
    let mut anchors: HashSet<NumericAnchor> = HashSet::new();

    // ---- Scanner 1A: ISO / Slash Full Dates (`YYYY-M-D`, `YYYY/M/D`) & CJK Full Dates (`YYYY年M月D日/号`) ----
    let mut i = 0usize;
    while i < len {
        if bytes[i].is_ascii_digit() && (i == 0 || !bytes[i - 1].is_ascii_digit()) {
            let mut y_end = i;
            while y_end < len && bytes[y_end].is_ascii_digit() {
                y_end += 1;
            }
            if y_end - i == 4 {
                if let Ok(year) = text_lower[i..y_end].parse::<i32>() {
                    if (1900..=2999).contains(&year) {
                        // ISO/Slash: YYYY-M-D or YYYY/M/D
                        if y_end < len && (bytes[y_end] == b'-' || bytes[y_end] == b'/') {
                            let sep = bytes[y_end];
                            let m_start = y_end + 1;
                            let mut m_end = m_start;
                            while m_end < len && bytes[m_end].is_ascii_digit() && m_end - m_start < 2 {
                                m_end += 1;
                            }
                            if m_end > m_start && m_end < len && bytes[m_end] == sep {
                                let d_start = m_end + 1;
                                let mut d_end = d_start;
                                while d_end < len && bytes[d_end].is_ascii_digit() && d_end - d_start < 2 {
                                    d_end += 1;
                                }
                                let next_is_digit = d_end < len && bytes[d_end].is_ascii_digit();
                                if d_end > d_start && !next_is_digit {
                                    if let (Ok(month), Ok(day)) = (
                                        text_lower[m_start..m_end].parse::<u32>(),
                                        text_lower[d_start..d_end].parse::<u32>(),
                                    ) {
                                        if (1..=12).contains(&month)
                                            && day >= 1
                                            && day <= crate::calendar::days_in_month(year, month)
                                            && span_is_free(&covered, i, d_end)
                                        {
                                            anchors.insert(NumericAnchor::FullDate(year, month, day));
                                            mark_span(&mut covered, i, d_end);
                                            i = d_end;
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                        // CJK Full Date: YYYY年M月D日 or YYYY年M月D号
                        if let Some(after_y) = text_lower[y_end..].strip_prefix('年') {
                            let m_start = y_end + '年'.len_utf8();
                            let m_digits: usize = after_y
                                .bytes()
                                .take(2)
                                .take_while(|b| b.is_ascii_digit())
                                .count();
                            let m_end = m_start + m_digits;
                            if m_digits > 0 {
                                if let Some(after_m) = text_lower[m_end..].strip_prefix('月') {
                                    let d_start = m_end + '月'.len_utf8();
                                    let d_digits: usize = after_m
                                        .bytes()
                                        .take(2)
                                        .take_while(|b| b.is_ascii_digit())
                                        .count();
                                    let d_end = d_start + d_digits;
                                    if d_digits > 0 {
                                        let suffix_len = if text_lower[d_end..].starts_with('日') {
                                            '日'.len_utf8()
                                        } else if text_lower[d_end..].starts_with('号') {
                                            '号'.len_utf8()
                                        } else {
                                            0
                                        };
                                        if suffix_len > 0 {
                                            let full_end = d_end + suffix_len;
                                            if let (Ok(month), Ok(day)) = (
                                                text_lower[m_start..m_end].parse::<u32>(),
                                                text_lower[d_start..d_end].parse::<u32>(),
                                            ) {
                                                if (1..=12).contains(&month)
                                                    && day >= 1
                                                    && day
                                                        <= crate::calendar::days_in_month(
                                                            year, month,
                                                        )
                                                    && span_is_free(&covered, i, full_end)
                                                {
                                                    anchors.insert(NumericAnchor::FullDate(
                                                        year, month, day,
                                                    ));
                                                    mark_span(&mut covered, i, full_end);
                                                    i = full_end;
                                                    continue;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            i = y_end;
        } else {
            i += 1;
        }
    }

    // Collect ASCII word/digit tokens with exact byte spans for English date scanning.
    let mut ascii_toks: Vec<(usize, usize, &str)> = Vec::new();
    {
        let mut idx = 0usize;
        while idx < len {
            if bytes[idx].is_ascii_alphanumeric() {
                let start = idx;
                while idx < len && bytes[idx].is_ascii_alphanumeric() {
                    idx += 1;
                }
                // Include trailing '.' on 3-4 letter month abbreviations like `sep.` / `sept.`
                let mut end = idx;
                if end < len && bytes[end] == b'.' && end - start <= 4 {
                    let cand = &text_lower[start..end];
                    if is_english_month_word(cand).is_some() {
                        end += 1;
                        idx = end;
                    }
                }
                ascii_toks.push((start, end, &text_lower[start..end]));
            } else {
                idx += 1;
            }
        }
    }

    // ---- Scanner 1B: English Full Dates (`Month D[,] YYYY` and `D [of] Month[,] YYYY`) ----
    let mut ti = 0usize;
    while ti < ascii_toks.len() {
        // Pattern A: Month D[,] YYYY
        if ti + 2 < ascii_toks.len() {
            let (ms, me, mw) = ascii_toks[ti];
            let (ds, de, dw) = ascii_toks[ti + 1];
            let (ys, ye, yw) = ascii_toks[ti + 2];
            if let (Some(month), Some(day), Some(year)) = (
                is_english_month_word(mw),
                parse_day_word(dw),
                parse_year_word(yw),
            ) {
                if gap_is_ws_only(&text_lower[me..ds])
                    && gap_is_date_ws_comma(&text_lower[de..ys])
                    && day <= crate::calendar::days_in_month(year, month)
                    && span_is_free(&covered, ms, ye)
                {
                    anchors.insert(NumericAnchor::FullDate(year, month, day));
                    mark_span(&mut covered, ms, ye);
                    ti += 3;
                    continue;
                }
            }
        }
        // Pattern B: D [of] Month[,] YYYY
        if ti + 2 < ascii_toks.len() {
            let (ds, de, dw) = ascii_toks[ti];
            if let Some(day) = parse_day_word(dw) {
                let (m_idx, ok_gap1) = if ascii_toks[ti + 1].2 == "of" && ti + 3 < ascii_toks.len()
                {
                    let (os, oe, _) = ascii_toks[ti + 1];
                    let (ms, _, _) = ascii_toks[ti + 2];
                    (
                        ti + 2,
                        gap_is_ws_only(&text_lower[de..os])
                            && gap_is_ws_only(&text_lower[oe..ms]),
                    )
                } else {
                    (ti + 1, gap_is_ws_only(&text_lower[de..ascii_toks[ti + 1].0]))
                };
                if ok_gap1 && m_idx + 1 < ascii_toks.len() {
                    let (_, me, mw) = ascii_toks[m_idx];
                    let (ys, ye, yw) = ascii_toks[m_idx + 1];
                    if let (Some(month), Some(year)) =
                        (is_english_month_word(mw), parse_year_word(yw))
                    {
                        if gap_is_date_ws_comma(&text_lower[me..ys])
                            && day <= crate::calendar::days_in_month(year, month)
                            && span_is_free(&covered, ds, ye)
                        {
                            anchors.insert(NumericAnchor::FullDate(year, month, day));
                            mark_span(&mut covered, ds, ye);
                            ti = m_idx + 2;
                            continue;
                        }
                    }
                }
            }
        }
        ti += 1;
    }

    // ---- Scanner 2: Durations (`5 hours`, `2.5 hours`, `5-hour`, `5h`, `5小时`, `2周`, `6个月`) ----
    // Runs BEFORE standalone MonthDay so `"in May 5 hours away"` claims `5 hours` cleanly instead of `May 5`.
    i = 0;
    while i < len {
        if !covered[i]
            && bytes[i].is_ascii_digit()
            && (i == 0
                || (!bytes[i - 1].is_ascii_alphanumeric()
                    && bytes[i - 1] != b'.'
                    && bytes[i - 1] != b','))
        {
            let mut d_end = i;
            let mut digit_cnt = 0usize;
            while d_end < len {
                let b = bytes[d_end];
                if b.is_ascii_digit() {
                    digit_cnt += 1;
                    d_end += 1;
                } else if (b == b'.' || b == b',')
                    && d_end + 1 < len
                    && bytes[d_end + 1].is_ascii_digit()
                {
                    d_end += 1;
                } else {
                    break;
                }
            }
            if digit_cnt <= 8 && span_is_free(&covered, i, d_end) {
                let norm_num = normalize_numeric_str(&text_lower[i..d_end]);
                // Optional single hyphen or ASCII whitespace between number and unit
                let mut u_start = d_end;
                if u_start < len && bytes[u_start] == b'-' {
                    u_start += 1;
                } else {
                    while u_start < len && bytes[u_start].is_ascii_whitespace() {
                        u_start += 1;
                    }
                }
                if u_start < len {
                    if bytes[u_start].is_ascii_alphabetic() {
                        let mut u_end = u_start;
                        while u_end < len && bytes[u_end].is_ascii_alphabetic() {
                            u_end += 1;
                        }
                        if let Some(fam) = ascii_duration_unit(&text_lower[u_start..u_end]) {
                            if span_is_free(&covered, i, u_end) {
                                anchors.insert(NumericAnchor::Duration(norm_num, fam));
                                mark_span(&mut covered, i, u_end);
                                i = u_end;
                                continue;
                            }
                        }
                    } else if let Some((fam, clen)) =
                        cjk_duration_unit_prefix(&text_lower[u_start..])
                    {
                        // Do not misclassify 4-digit CJK calendar years (`2023年`) as durations;
                        // let Scanner 4 emit `NumericToken("2023")` so year->FullDate enrichment works!
                        let is_cjk_calendar_year =
                            fam == DurationUnitFamily::Year && parse_year_word(&norm_num).is_some();
                        let u_end = u_start + clen;
                        if !is_cjk_calendar_year && span_is_free(&covered, i, u_end) {
                            anchors.insert(NumericAnchor::Duration(norm_num, fam));
                            mark_span(&mut covered, i, u_end);
                            i = u_end;
                            continue;
                        }
                    }
                }
            }
            i = d_end;
        } else {
            i += 1;
        }
    }

    // ---- Scanner 3: Standalone Month-Day (CJK `M月D日/号` & English `Month D` / `D [of] Month`) ----
    i = 0;
    while i < len {
        if !covered[i] && bytes[i].is_ascii_digit() && (i == 0 || !bytes[i - 1].is_ascii_digit()) {
            let mut m_end = i;
            while m_end < len && bytes[m_end].is_ascii_digit() && m_end - i < 2 {
                m_end += 1;
            }
            if m_end > i && (m_end == len || !bytes[m_end].is_ascii_digit()) {
                if let Some(after_m) = text_lower[m_end..].strip_prefix('月') {
                    let d_start = m_end + '月'.len_utf8();
                    let d_digits: usize = after_m
                        .bytes()
                        .take(2)
                        .take_while(|b| b.is_ascii_digit())
                        .count();
                    let d_end = d_start + d_digits;
                    if d_digits > 0 && (d_end == len || !bytes[d_end].is_ascii_digit()) {
                        let suffix_len = if text_lower[d_end..].starts_with('日') {
                            '日'.len_utf8()
                        } else if text_lower[d_end..].starts_with('号') {
                            '号'.len_utf8()
                        } else {
                            0
                        };
                        if suffix_len > 0 {
                            let full_end = d_end + suffix_len;
                            if let (Ok(month), Ok(day)) = (
                                text_lower[i..m_end].parse::<u32>(),
                                text_lower[d_start..d_end].parse::<u32>(),
                            ) {
                                if (1..=12).contains(&month)
                                    && (1..=31).contains(&day)
                                    && span_is_free(&covered, i, full_end)
                                {
                                    anchors.insert(NumericAnchor::MonthDay(month, day));
                                    mark_span(&mut covered, i, full_end);
                                    i = full_end;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
            i = m_end.max(i + 1);
        } else {
            i += 1;
        }
    }

    ti = 0;
    while ti < ascii_toks.len() {
        if ti + 1 < ascii_toks.len() {
            let (ms, me, mw) = ascii_toks[ti];
            let (ds, de, dw) = ascii_toks[ti + 1];
            if let (Some(month), Some(day)) = (is_english_month_word(mw), parse_day_word(dw)) {
                if gap_is_ws_only(&text_lower[me..ds]) && span_is_free(&covered, ms, de) {
                    anchors.insert(NumericAnchor::MonthDay(month, day));
                    mark_span(&mut covered, ms, de);
                    ti += 2;
                    continue;
                }
            }
            let (ds, de, dw) = ascii_toks[ti];
            if let Some(day) = parse_day_word(dw) {
                let (m_idx, ok_gap) = if ascii_toks[ti + 1].2 == "of" && ti + 2 < ascii_toks.len()
                {
                    let (os, oe, _) = ascii_toks[ti + 1];
                    let (ms, _, _) = ascii_toks[ti + 2];
                    (
                        ti + 2,
                        gap_is_ws_only(&text_lower[de..os])
                            && gap_is_ws_only(&text_lower[oe..ms]),
                    )
                } else {
                    (ti + 1, gap_is_ws_only(&text_lower[de..ascii_toks[ti + 1].0]))
                };
                if ok_gap {
                    let (_, me, mw) = ascii_toks[m_idx];
                    if let Some(month) = is_english_month_word(mw) {
                        if span_is_free(&covered, ds, me) {
                            anchors.insert(NumericAnchor::MonthDay(month, day));
                            mark_span(&mut covered, ds, me);
                            ti = m_idx + 1;
                            continue;
                        }
                    }
                }
            }
        }
        ti += 1;
    }

    // ---- Scanner 4: Remaining Multi-Digit Numbers & Currency/Spec/Percent Tokens ----
    // Never crosses CJK characters, quotes, or dashes; handles `128GB`, `128 GB`, `$5`, `9%`, `65-70°F`, `1,000`.
    i = 0;
    while i < len {
        if !covered[i] && bytes[i].is_ascii_digit() {
            // Skip digits immediately preceded by an ASCII letter (e.g. `m4`, `h2o`, ISO `T14`)
            let prev_is_ascii_alpha = i > 0 && bytes[i - 1].is_ascii_alphabetic();
            // Optional immediately preceding currency symbol (`$`, `€`, `£`, `¥`)
            let mut cur_prefix = "";
            let mut tok_start = i;
            for sym in ["$", "€", "£", "¥"] {
                if i >= sym.len() && text_lower[..i].ends_with(sym) && !covered[i - sym.len()] {
                    cur_prefix = sym;
                    tok_start = i - sym.len();
                    break;
                }
            }
            let mut num_end = i;
            let mut digits_only = String::new();
            while num_end < len {
                let b = bytes[num_end];
                if b.is_ascii_digit() {
                    digits_only.push(b as char);
                    num_end += 1;
                } else if (b == b'.' || b == b',')
                    && num_end + 1 < len
                    && bytes[num_end + 1].is_ascii_digit()
                {
                    if b == b'.' {
                        digits_only.push('.');
                    }
                    num_end += 1;
                } else {
                    break;
                }
            }
            let digit_count = digits_only.bytes().filter(|b| b.is_ascii_digit()).count();
            // Optional trailing unit (`%`, `°f`, `°c`, or known ASCII spec unit with optional single space)
            let mut unit_suffix = String::new();
            let mut full_end = num_end;
            if full_end < len {
                if bytes[full_end] == b'%' {
                    unit_suffix.push('%');
                    full_end += 1;
                } else if text_lower[full_end..].starts_with("°f") {
                    unit_suffix.push_str("°f");
                    full_end += "°f".len();
                } else if text_lower[full_end..].starts_with("°c") {
                    unit_suffix.push_str("°c");
                    full_end += "°c".len();
                } else {
                    let mut u_start = full_end;
                    if u_start < len && bytes[u_start] == b' ' {
                        u_start += 1;
                    }
                    if u_start < len && bytes[u_start].is_ascii_alphabetic() {
                        let mut u_end = u_start;
                        while u_end < len && bytes[u_end].is_ascii_alphabetic() {
                            u_end += 1;
                        }
                        let w = &text_lower[u_start..u_end];
                        if is_ascii_spec_unit(w) {
                            unit_suffix.push_str(w);
                            full_end = u_end;
                        }
                    }
                }
            }
            let has_qualifier = !cur_prefix.is_empty() || !unit_suffix.is_empty();
            if !prev_is_ascii_alpha
                && (digit_count >= 2 || (digit_count == 1 && has_qualifier))
                && span_is_free(&covered, tok_start, full_end)
            {
                let norm = format!("{cur_prefix}{digits_only}{unit_suffix}");
                anchors.insert(NumericAnchor::NumericToken(norm));
                mark_span(&mut covered, tok_start, full_end);
                i = full_end;
                continue;
            }
            i = num_end.max(i + 1);
        } else {
            i += 1;
        }
    }

    anchors
}

fn merged_satisfies_anchor(merged_anchors: &HashSet<NumericAnchor>, req: &NumericAnchor) -> bool {
    if merged_anchors.contains(req) {
        return true;
    }
    match req {
        NumericAnchor::MonthDay(m, d) => merged_anchors
            .iter()
            .any(|a| matches!(*a, NumericAnchor::FullDate(_, fm, fd) if fm == *m && fd == *d)),
        NumericAnchor::NumericToken(s) => {
            if let Some(y) = parse_year_word(s) {
                return merged_anchors
                    .iter()
                    .any(|a| matches!(*a, NumericAnchor::FullDate(fy, _, _) if fy == y));
            }
            false
        }
        _ => false,
    }
}

/// 5-layer lossless retention gate for Profile-only `MERGE`:
/// 1) Strips LF/CRLF `Source turns:` and leading `[date]` prefixes from old/new/merged details
/// 2) Anti-shrinkage (`merged_chars >= 75% * max(old_chars, new_chars)`)
/// 3) CJK-aware text-token coverage (`>= 0.40` of old tokens preserved)
/// 4) Verbatim keyword-anchor retention (`100%` if `<= 2` anchors, `>= 75%` if `>= 3` anchors)
/// 5) Immutable date/duration/multi-digit numeric retention on BOTH `old` and `new` (`100%` preserved;
///    symmetrical across ISO/English/CJK dates and durations, immune to boundary collisions and CJK
///    gluing, while allowing bare single-digit count increments like `2 cats -> 3 cats` / `2只猫 -> 3只猫`)
#[cfg(test)]
fn passes_profile_merge_retention(
    old: &MemoryRecord,
    new_detail: &str,
    merged_detail: &str,
) -> bool {
    passes_profile_merge_retention_with_keywords(old, new_detail, &[], merged_detail)
}

fn passes_profile_merge_retention_with_keywords(
    old: &MemoryRecord,
    new_detail: &str,
    new_keywords: &[String],
    merged_detail: &str,
) -> bool {
    let old_base = strip_source_turns_base(&old.detail_content);
    let new_base = strip_source_turns_base(new_detail);
    let merged_base = strip_source_turns_base(merged_detail);
    let old_stripped = strip_leading_bracket_date(old_base);
    let new_stripped = strip_leading_bracket_date(new_base);
    let merged_stripped = strip_leading_bracket_date(merged_base);

    let old_chars = old_stripped.chars().count();
    let new_chars = new_stripped.chars().count();
    let merged_chars = merged_stripped.chars().count();
    if merged_chars == 0
        || merged_chars.saturating_mul(100) < old_chars.max(new_chars).saturating_mul(75)
    {
        return false;
    }

    let old_toks = normalized_summary_tokens(old_stripped);
    let merged_toks = normalized_summary_tokens(merged_stripped);
    if !old_toks.is_empty() && episodic_coverage_ratio(&old_toks, &merged_toks) < 0.40 {
        return false;
    }

    let old_lower = old_stripped.to_lowercase();
    let new_lower = new_stripped.to_lowercase();
    let merged_lower = merged_stripped.to_lowercase();
    let check_verbatim_anchors = |kws: &[String], source_lower: &str| -> bool {
        let anchors: Vec<String> = kws
            .iter()
            .map(|k| k.trim().to_lowercase())
            .filter(|k| {
                !k.is_empty() && k != "user" && k != "用户" && source_lower.contains(k.as_str())
            })
            .collect();
        if anchors.is_empty() {
            return true;
        }
        let kept = anchors
            .iter()
            .filter(|a| merged_lower.contains(a.as_str()))
            .count();
        if anchors.len() <= 2 {
            kept == anchors.len()
        } else {
            kept.saturating_mul(4) >= anchors.len().saturating_mul(3)
        }
    };
    if !check_verbatim_anchors(&old.keywords, &old_lower)
        || !check_verbatim_anchors(new_keywords, &new_lower)
    {
        return false;
    }

    // Layer 5: Immutable date / duration / multi-digit numeric retention from BOTH old and new
    let old_num = extract_numeric_anchors(&old_lower);
    let new_num = extract_numeric_anchors(&new_lower);
    if !old_num.is_empty() || !new_num.is_empty() {
        let merged_num = extract_numeric_anchors(&merged_lower);
        for req in old_num.iter().chain(new_num.iter()) {
            if !merged_satisfies_anchor(&merged_num, req) {
                return false;
            }
        }
    }
    true
}

/// Safe Profile turn carryover for `MERGE`:
/// - Cross-session (`!same_session`): keeps ONLY the new candidate's non-assistant `Source turns:`
///   bounded strictly to 1,200 chars (prevents cross-session `[Turn 1 | user]:` poisoning in
///   `router::dedupe_turns_with_quality` and prevents assistant walls when an Episodic candidate
///   merges into a Profile).
/// - Same-session (`same_session`): merges parsed non-assistant `ParsedSourceTurn` blocks across
///   matching targets and candidate, deduplicated by header (preferring untrimmed/longer), bounded
///   strictly to Profile's 1,200-char cap.
fn merge_profile_source_turns(
    targets: &[&MemoryRecord],
    cand_detail: &str,
    same_session: bool,
    req_source_id: Option<&str>,
) -> Option<String> {
    const MAX_PROFILE_TURNS_CHARS: usize = 1_200;
    fn extract_turns(detail: &str) -> Option<&str> {
        for marker in [
            "\r\nSource turns:\r\n",
            "\r\nSource turns:\n",
            "\nSource turns:\r\n",
            "\nSource turns:\n",
        ] {
            if let Some((_, t)) = detail.split_once(marker) {
                let tr = t.trim();
                if !tr.is_empty() {
                    return Some(tr);
                }
            }
        }
        None
    }

    let mut raw_blocks: Vec<&str> = Vec::new();
    if same_session {
        for t in targets {
            if t.source_id.as_deref() == req_source_id {
                if let Some(old_turns) = extract_turns(&t.detail_content) {
                    raw_blocks.push(old_turns);
                }
            }
        }
    }
    if let Some(cand_turns) = extract_turns(cand_detail) {
        raw_blocks.push(cand_turns);
    }
    if raw_blocks.is_empty() {
        return None;
    }

    let mut order: Vec<String> = Vec::new();
    let mut best_by_hdr: HashMap<String, (bool, usize, String, String)> = HashMap::new();
    for raw_block in raw_blocks {
        for blk in parse_source_turn_blocks(raw_block) {
            if blk.is_assistant || blk.full_text.trim().is_empty() {
                continue;
            }
            match best_by_hdr.entry(blk.header) {
                std::collections::hash_map::Entry::Vacant(e) => {
                    order.push(e.key().clone());
                    e.insert((blk.is_untrimmed, blk.char_len, blk.body, blk.full_text));
                }
                std::collections::hash_map::Entry::Occupied(mut e) => {
                    let cur = e.get_mut();
                    if (blk.is_untrimmed && !cur.0)
                        || (blk.is_untrimmed == cur.0 && blk.char_len > cur.1)
                    {
                        *cur = (blk.is_untrimmed, blk.char_len, blk.body, blk.full_text);
                    }
                }
            }
        }
    }
    let mut kept: Vec<String> = Vec::new();
    let mut used_chars = 0usize;
    for hdr in order {
        if let Some((_, len, body, full_text)) = best_by_hdr.remove(&hdr) {
            let sep = if kept.is_empty() { 0 } else { 1 };
            if used_chars + sep + len <= MAX_PROFILE_TURNS_CHARS {
                used_chars += sep + len;
                kept.push(full_text);
            } else {
                let rem = MAX_PROFILE_TURNS_CHARS.saturating_sub(used_chars + sep);
                let hdr_chars = hdr.chars().count();
                if rem > hdr_chars + 40 {
                    let body_clean = body.trim_start();
                    let body_budget = rem - hdr_chars - 1;
                    let half = body_budget.saturating_sub(24) / 2;
                    let clipped_body = if half >= 16 {
                        trim_middle_chars(body_clean, half, half)
                    } else {
                        body_clean.chars().take(body_budget).collect()
                    };
                    let clipped_line = format!("{hdr} {clipped_body}");
                    if clipped_line.chars().count() <= rem {
                        kept.push(clipped_line);
                    }
                }
                break;
            }
        }
    }
    if kept.is_empty() {
        None
    } else {
        Some(kept.join("\n"))
    }
}

/// Fallback keyword filter for `REDACT` when the LLM omits `redacted_keywords`:
/// drops any existing keyword overlapping tokens of `target` so revoked terms never stay indexed.
fn filter_redacted_keywords(
    existing_kws: &[String],
    target: &str,
    subject: Option<&str>,
) -> Vec<String> {
    let target_lower = target.to_lowercase();
    let target_toks = normalized_summary_tokens(target);
    let mut out: Vec<String> = existing_kws
        .iter()
        .filter(|k| {
            let kl = k.trim().to_lowercase();
            if kl.is_empty() || target_lower.contains(&kl) {
                return false;
            }
            let ktoks = normalized_summary_tokens(&kl);
            ktoks.is_empty() || ktoks.is_disjoint(&target_toks)
        })
        .cloned()
        .collect();
    if out.is_empty() {
        out.push(
            subject
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("general")
                .to_string(),
        );
    }
    out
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
    floor_if_passed: Option<f32>,
) -> Vec<RecalledMemory> {
    let mut merged: HashMap<i64, RecalledMemory> =
        base.into_iter().map(|m| (m.memory_id, m)).collect();
    for mut m in extra {
        let orig_conf = m.confidence;
        m.confidence *= extra_damping;
        if let Some(floor) = floor_if_passed {
            if orig_conf >= floor && m.confidence < floor {
                m.confidence = floor;
            }
        }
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

/// Non-human roles (`assistant`, `tool`, `function`, `system`, `developer`, or empty/control roles)
/// that must NEVER trigger autonomous erasure or attach into enduring `Profile` verbatim turns.
fn is_non_human_role(role: &str) -> bool {
    let r = role.trim();
    r.is_empty()
        || r.chars().any(|c| c.is_control())
        || is_assistant_role(r)
        || r.eq_ignore_ascii_case("tool")
        || r.eq_ignore_ascii_case("tool_result")
        || r.eq_ignore_ascii_case("function")
        || r.eq_ignore_ascii_case("system")
        || r.eq_ignore_ascii_case("developer")
}

fn sanitize_turn_role(role: &str) -> String {
    let cleaned: String = role
        .trim()
        .chars()
        .map(|c| match c {
            '\r' | '\n' | '[' | ']' | '|' => ' ',
            _ if c.is_control() => ' ',
            _ => c,
        })
        .collect();
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        "user".to_string()
    } else {
        trimmed.chars().take(48).collect()
    }
}

/// Format and partition multi-turn sessions into pair-safe focused windows (preserving 1-based
/// `[start_turn, end_turn]` bounds and carrying a 1-turn user overlap when splitting right before
/// an assistant reply so Q&A pairs are never severed, without duplicating 2-human chat boundaries).
fn partition_session_windows(
    turns: &[SessionTurn],
    max_window_chars: usize,
    max_turns_per_window: usize,
) -> Vec<SessionWindow> {
    let mut windows = Vec::new();
    let mut current = String::new();
    let mut current_turns = 0usize;
    let mut start_turn = 1usize;
    let mut last_line: Option<(usize, bool, String, usize)> = None;

    for (idx, turn) in turns.iter().enumerate() {
        let turn_no = idx + 1;
        let role = sanitize_turn_role(&turn.role);
        let is_assistant = is_assistant_role(&role);

        let body = if is_assistant {
            trim_middle_chars(turn.content.trim(), 4_000, 800)
        } else {
            trim_middle_chars(turn.content.trim(), 2_500, 400)
        };

        let line = format!("[Turn {turn_no} | {role}]: {body}\n");
        let line_chars = line.chars().count();

        if !current.is_empty()
            && (current.chars().count() + line_chars > max_window_chars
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
                if let Some((prev_no, prev_is_asst, ref prev_line, prev_chars)) = last_line {
                    if !prev_is_asst && prev_chars + line_chars <= max_window_chars {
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
        last_line = Some((turn_no, is_assistant, line, line_chars));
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

/// Tail-safe bounded turn selection shared by `attach_verbatim_turns` and `attaches_assistant_turn`:
/// when `uniq.len() > max_turns`, keeps `[uniq[0]]` + the last `max_turns - 1` turns so final
/// iterative revisions (e.g. Turn 14) are never silently truncated.
fn select_bounded_turn_indices(uniq: Vec<usize>, max_turns: usize) -> Vec<usize> {
    if max_turns == 0 || uniq.len() <= max_turns {
        return uniq;
    }
    if max_turns == 1 {
        return vec![uniq[uniq.len() - 1]];
    }
    let mut out = Vec::with_capacity(max_turns);
    out.push(uniq[0]);
    let tail_start = uniq.len() - (max_turns - 1);
    out.extend_from_slice(&uniq[tail_start..]);
    out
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
    select_bounded_turn_indices(uniq, 6)
        .into_iter()
        .any(|idx| is_assistant_role(turns[idx - 1].role.trim()))
}

/// Salience-aware interior turn selector for `profile_mode`:
/// Keeps `[first]` and `[last]`, and picks top `max_turns - 2` interior turns ranked by token
/// overlap with `base_detail` plus digit/currency/shared-media salience bonus (tie-breaking
/// toward more recent turns), then returns strictly sorted `idx ASC`.
fn select_salient_profile_turn_indices(
    uniq: Vec<usize>,
    turns: &[SessionTurn],
    base_detail: &str,
    max_turns: usize,
) -> Vec<usize> {
    if max_turns == 0 || uniq.len() <= max_turns {
        return uniq;
    }
    if max_turns <= 2 {
        return select_bounded_turn_indices(uniq, max_turns);
    }
    let first = uniq[0];
    let last = uniq[uniq.len() - 1];
    let detail_toks = normalized_summary_tokens(base_detail);

    let mut interior: Vec<(usize, usize)> = uniq[1..uniq.len() - 1]
        .iter()
        .map(|&idx| {
            let content = turns[idx - 1].content.trim();
            let turn_toks = normalized_summary_tokens(content);
            let overlap = turn_toks.intersection(&detail_toks).count();
            let mut bonus = 0usize;
            if content.bytes().any(|b| b.is_ascii_digit()) {
                bonus += 1;
            }
            if content.contains('$')
                || content.contains('€')
                || content.contains('£')
                || content.contains('¥')
                || content.contains('%')
            {
                bonus += 1;
            }
            (idx, overlap.saturating_mul(2).saturating_add(bonus))
        })
        .collect();

    interior.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.0.cmp(&a.0)));
    let mut out = Vec::with_capacity(max_turns);
    out.push(first);
    for (idx, _) in interior.into_iter().take(max_turns - 2) {
        out.push(idx);
    }
    out.push(last);
    out.sort_unstable();
    out
}

/// Append deduplicated, sorted verbatim source turns (1-based `turn_indices`) onto Layer 1
/// (`detail_content`) so fine-grained entities, assistant lists, and passing mentions survive
/// lossless while Layer 2 (`summary`) and Layer 3 (`keywords`) remain ultra-compact.
///
/// - `profile_mode = false` (`Episodic`): tail-safe up to 6 turns (`6,500` chars), reserving a
///   2,500-char floor for the final assistant turn when present, allocating remaining chars to
///   user/speaker turns first, routing unused user surplus to `final_asst` before earlier drafts,
///   and rendering strictly in `idx ASC` order.
/// - `profile_mode = true` (`Profile`): filters `!is_assistant_role` BEFORE salience-aware 6-turn
///   selection (`[first] + top 4 interior + [last]`), capping total attachment at `1,800` chars
///   (`<= 450` chars/turn).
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

    if turns.len() == 1 && extracted_in_window > 1 {
        return base_detail.to_string();
    }

    let mut uniq = resolve_mapped_turn_indices(turns, turn_indices, window_bounds);
    if profile_mode {
        // Filter out non-human turns (assistant/tool/system) BEFORE bounded selection so they never evict user turns.
        uniq.retain(|&idx| !is_non_human_role(turns[idx - 1].role.trim()));
        uniq = select_salient_profile_turn_indices(uniq, turns, base_detail, 6);
    } else {
        uniq = select_bounded_turn_indices(uniq, 6);
    }
    if uniq.is_empty() {
        return base_detail.to_string();
    }

    // Filter out empty or single-turn-echo turns up front.
    let mut eligible: Vec<(usize, bool, String, &str)> = Vec::with_capacity(uniq.len());
    for idx in uniq {
        let t = &turns[idx - 1];
        let trimmed = t.content.trim();
        if trimmed.is_empty() {
            continue;
        }
        if turns.len() == 1 {
            let trimmed_chars = trimmed.chars().count();
            if base_detail.contains(trimmed)
                || (trimmed_chars <= 800
                    && raw_detail_chars.saturating_mul(10) >= trimmed_chars.saturating_mul(7))
            {
                continue;
            }
        }
        let safe_role = sanitize_turn_role(&t.role);
        let header = format!("[Turn {} | {}]: ", idx, safe_role);
        eligible.push((idx, is_assistant_role(&safe_role), header, trimmed));
    }
    if eligible.is_empty() {
        return base_detail.to_string();
    }

    let total_budget = if profile_mode { 1_800usize } else { 6_500usize };
    let mut rendered: Vec<(usize, String)> = Vec::with_capacity(eligible.len());

    let format_turn_line = |header: &str, trimmed: &str, max_chars: usize, is_prof: bool| -> Option<(String, usize)> {
        let body_chars = trimmed.chars().count();
        let full_len = header.chars().count() + body_chars + 1;
        // Fast-path untrimmed turns that already fit (prevents dropping concise final assistant
        // answers <= ~39 chars within their reserved `final_asst_floor`).
        if full_len <= max_chars && (!is_prof || body_chars <= 450) {
            return Some((format!("{header}{trimmed}\n"), full_len));
        }
        let overhead = header.chars().count() + 24;
        if max_chars <= overhead + 16 {
            return None;
        }
        let avail = max_chars.saturating_sub(overhead);
        let (head_cap, tail_cap) = if is_prof {
            let per_turn = avail.min(450);
            let tail = 80.min(per_turn / 5);
            (per_turn.saturating_sub(tail), tail)
        } else {
            let tail = 800.min(avail / 5);
            (4_500.min(avail.saturating_sub(tail)), tail)
        };
        let clipped = trim_middle_chars(trimmed, head_cap, tail_cap);
        let line = format!("{header}{clipped}\n");
        let len = line.chars().count();
        Some((line, len))
    };

    if profile_mode {
        let mut remaining_chars = total_budget;
        for (idx, _, header, trimmed) in eligible {
            let overhead = header.chars().count() + 24;
            if !rendered.is_empty() && remaining_chars <= overhead + 64 {
                break;
            }
            if let Some((line, len)) = format_turn_line(&header, trimmed, remaining_chars, true) {
                remaining_chars = remaining_chars.saturating_sub(len);
                rendered.push((idx, line));
            }
        }
    } else {
        let final_asst_pos = eligible.iter().rposition(|(_, is_asst, _, _)| *is_asst);
        let final_asst_floor = match final_asst_pos {
            Some(pos) => {
                let (_, _, ref hdr, body) = eligible[pos];
                let need = hdr.chars().count() + body.chars().count() + 1;
                need.min(2_500)
            }
            None => 0,
        };

        let mut user_rem = total_budget.saturating_sub(final_asst_floor);
        // 1. Allocate user/speaker turns first.
        for (idx, is_asst, ref header, trimmed) in &eligible {
            if *is_asst {
                continue;
            }
            let overhead = header.chars().count() + 24;
            if !rendered.is_empty() && user_rem <= overhead + 64 {
                break;
            }
            if let Some((line, len)) = format_turn_line(header, trimmed, user_rem, false) {
                user_rem = user_rem.saturating_sub(len);
                rendered.push((*idx, line));
            }
        }

        // 2. Allocate final assistant turn using floor + unused user surplus BEFORE earlier drafts.
        let mut asst_rem = final_asst_floor.saturating_add(user_rem);
        if let Some(pos) = final_asst_pos {
            let (idx, _, ref header, trimmed) = eligible[pos];
            if let Some((line, len)) = format_turn_line(header, trimmed, asst_rem, false) {
                asst_rem = asst_rem.saturating_sub(len);
                rendered.push((idx, line));
            }
        }

        // 3. Allocate earlier assistant turns (most recent first) with any remaining surplus.
        for (pos, (idx, is_asst, ref header, trimmed)) in eligible.iter().enumerate().rev() {
            if !*is_asst || Some(pos) == final_asst_pos {
                continue;
            }
            let overhead = header.chars().count() + 24;
            if asst_rem <= overhead + 64 {
                break;
            }
            if let Some((line, len)) = format_turn_line(header, trimmed, asst_rem, false) {
                asst_rem = asst_rem.saturating_sub(len);
                rendered.push((*idx, line));
            }
        }

        // Render strictly in chronological turn order (`idx ASC`).
        rendered.sort_by_key(|(idx, _)| *idx);
    }

    if rendered.is_empty() {
        base_detail.to_string()
    } else {
        let excerpt: String = rendered.into_iter().map(|(_, line)| line).collect();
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

/// Strip an optional leading date metadata prefix like `(Current date: 2023/05/30 (Tue) 23:40) `
/// or `[Current date: 2023-05-30] ` using balanced delimiter tracking so multi-hop duplicate-query
/// checks catch follow-ups that merely drop the date anchor.
fn strip_leading_date_prefix(q: &str) -> &str {
    crate::calendar::strip_query_current_date_wrapper(q)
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
        seen_requests: Mutex<Vec<CompletionRequest>>,
    }

    impl ScriptedMockBackend {
        fn new(responses: Vec<&str>) -> Self {
            Self {
                responses: Mutex::new(responses.into_iter().map(|s| s.to_string()).collect()),
                seen_prefixes: Mutex::new(Vec::new()),
                seen_requests: Mutex::new(Vec::new()),
            }
        }

        fn recorded_requests(&self) -> Vec<CompletionRequest> {
            self.seen_requests.lock().unwrap().clone()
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
            self.seen_requests.lock().unwrap().push(req.clone());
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
        cfg.enable_write_semantic_recall = false;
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
        cfg.enable_write_semantic_recall = false;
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
        cfg.enable_write_semantic_recall = false;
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

        // 3 profiles + 2 episodics (1 kept original + 1 demoted 4th profile) = 5 total; 1 duplicate episodic skipped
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
        assert_eq!(
            eps.len(),
            2,
            "duplicate episodic dropped, assistant-turn episodic preserved, 4th overflow profile demoted to episodic"
        );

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
        let (p_single, m_single, f_single) = parse_session_extraction(serde_json::json!({
            "subject": "Caroline",
            "detail": "Caroline paints watercolor landscapes.",
            "summary": "Caroline paints watercolors.",
            "keywords": ["Caroline", "watercolor"]
        }));
        assert_eq!(p_single.len(), 1);
        assert!(m_single.is_empty());
        assert!(f_single.is_empty());
        let (p_ep, m_ep, f_ep) = parse_session_extraction(serde_json::json!({
            "detail": "Event detail.",
            "summary": "Event summary.",
            "keywords": ["event"]
        }));
        assert!(p_ep.is_empty());
        assert_eq!(m_ep.len(), 1);
        assert!(f_ep.is_empty());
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
        cfg.enable_write_semantic_recall = false;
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
        cfg.enable_write_semantic_recall = false;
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

    #[tokio::test]
    async fn aggregation_sweep_zero_tax_on_factual_personalization_inferential() {
        let mock = Arc::new(ScriptedMockBackend::new(vec![
            // 1. Factual query -> Chan A hits #1 directly, 0 Channel C calls
            r#"{"intent": "factual", "clue_axes": [], "keywords": ["PostgreSQL"], "kw_ids": [1]}"#,
            r#"{"matches": [{"id": 1, "confidence": 0.95}]}"#,
            // 2. Personalization query -> Chan A hits #1 directly, 0 Channel C calls
            r#"{"intent": "personalization", "clue_axes": ["db"], "keywords": ["PostgreSQL"], "kw_ids": [1]}"#,
            r#"{"matches": [{"id": 1, "confidence": 0.90}]}"#,
            // 3. Inferential query -> Chan A hits #1 directly, 0 Channel C calls
            r#"{"intent": "inferential", "clue_axes": ["stack"], "keywords": ["PostgreSQL"], "kw_ids": [1]}"#,
            r#"{"matches": [{"id": 1, "confidence": 0.85}]}"#,
        ]));
        let mut cfg = HaroConfig::default();
        cfg.summary_block_token_limit = 32; // forces multiple summary blocks
        cfg.enable_multihop_recall = false;
        cfg.expand_session_siblings = false;
        let engine = HaroEngine::in_memory(cfg, mock.clone(), mock.clone()).unwrap();

        engine
            .remember_structured(
                "Production runs PostgreSQL 16.",
                "Production runs PostgreSQL 16 with pgbouncer pooling.",
                &["PostgreSQL".into()],
            )
            .unwrap();
        engine
            .remember_structured(
                "Staging runs Redis cache.",
                "Staging runs Redis 7 cluster cache.",
                &["Redis".into()],
            )
            .unwrap();

        for q in [
            "What DB runs in production?",
            "Recommend a DB config for my setup",
            "Would the team enjoy Postgres extensions?",
        ] {
            let rec = engine.recall(q).await.unwrap();
            assert_eq!(rec.trace.llm_calls, 2, "0 extra calls for non-aggregation query: {q}");
            assert_eq!(rec.trace.blocks_scanned, 0);
            assert!(!rec.trace.aggregation_sweep_triggered);
            assert_eq!(rec.trace.route, Some(RecallRoute::DetailDirect));
        }
        // Verify all classification calls capped at <= 2048 max_tokens
        for req in mock.recorded_requests() {
            assert!(
                req.max_tokens <= 2_048,
                "classification call exceeded 2048 max_tokens: {}",
                req.max_tokens
            );
        }
    }

    #[tokio::test]
    async fn aggregation_partial_hit_sweeps_remaining_sessions_preserves_route_and_filters_tombstones()
    {
        let mock = Arc::new(ScriptedMockBackend::new(vec![
            // Phase 1: Aggregation selects only "road trip" (matches Block 1 #1, misses Block 2 #2 camping trip & #3 tombstoned!)
            r#"{"intent": "aggregation", "clue_axes": ["driving", "trips"], "keywords": ["road trip"], "kw_ids": [1]}"#,
            // Phase 3 Chan A DetailDirect confirms #1
            r#"{"matches": [{"id": 1, "confidence": 0.92}]}"#,
            // Channel C scans uncovered Block 2 -> returns #2 (0.55 boundary) AND tombstoned #3 (0.95)!
            r#"{"matches": [{"id": 2, "confidence": 0.55}, {"id": 3, "confidence": 0.95}]}"#,
        ]));
        let mut cfg = HaroConfig::default();
        cfg.summary_block_token_limit = 20; // seals Block 1 after #1 so #2 and #3 land in Block 2
        cfg.min_relevance_confidence = 0.55;
        cfg.aggregation_min_confidence = 0.55;
        cfg.enable_multihop_recall = false;
        cfg.expand_session_siblings = false;
        let engine = HaroEngine::in_memory(cfg, mock.clone(), mock.clone()).unwrap();

        let m1 = engine
            .remember_structured_with_meta(
                "Drove 6 hours on road trip to Washington DC.",
                "Drove 6 hours on road trip to Washington DC in May.",
                &["road trip".into()],
                Some("s1"),
                Some("2023-05-21"),
            )
            .unwrap();
        let m2 = engine
            .remember_structured_with_meta(
                "Drove 5 hours to mountains in Tennessee for camping.",
                "Drove 5 hours to Tennessee mountains for camping.",
                &["camping".into()],
                Some("s2"),
                Some("2023-05-22"),
            )
            .unwrap();
        let m3 = engine
            .remember_structured_with_meta(
                "Old canceled trip to Oregon.",
                "Old canceled trip to Oregon.",
                &["Oregon".into()],
                Some("s3"),
                Some("2023-05-23"),
            )
            .unwrap();
        engine.forget(m3.memory.id).unwrap();

        let rec = engine
            .recall("How many hours total did I spend driving to my destinations?")
            .await
            .unwrap();

        // Channel A route MUST be preserved (not clobbered to SummaryFallbackScan!)
        assert_eq!(rec.trace.route, Some(RecallRoute::DetailDirect));
        assert_eq!(rec.trace.fallback_reason, Some(FallbackReason::None));
        assert!(rec.trace.aggregation_sweep_triggered);
        assert_eq!(rec.trace.blocks_scanned, 1, "Block 1 covered by Chan A must be pruned; only Block 2 scanned");

        let ids: Vec<i64> = rec.memories.iter().map(|m| m.memory_id).collect();
        assert!(ids.contains(&m1.memory.id));
        assert!(ids.contains(&m2.memory.id), "Channel C must recover disjoint-vocab session #2");
        assert!(!ids.contains(&m3.memory.id), "tombstoned #3 must be filtered out via SQLite");

        // Verify 0.98 damping clamped to >= min_relevance_confidence (0.55) so #2 stays sibling-eligible!
        let rec_m2 = rec.memories.iter().find(|m| m.memory_id == m2.memory.id).unwrap();
        assert!(
            rec_m2.confidence >= 0.55,
            "damped Channel C hit must clamp >= min_relevance_confidence (got {})",
            rec_m2.confidence
        );
    }

    #[tokio::test]
    async fn aggregation_sweep_large_db_manifest_router_immutable_fnv1a_and_capped() {
        // Seed 6 sealed summary blocks + 1 active tail block; set K = 3 -> reserves active tail + 2 sealed slots!
        let mut cfg = HaroConfig::default();
        cfg.summary_block_token_limit = 16; // each memory seals its own summary block
        cfg.max_aggregation_sweep_blocks = 3;
        cfg.enable_multihop_recall = false;
        cfg.expand_session_siblings = false;

        let mock = Arc::new(ScriptedMockBackend::new(vec![
            // Recall 1: Aggregation -> 0 Chan A hits -> Manifest Router picks blocks 4 & 2 -> scans active tail + 4 + 2 (3 blocks!)
            r#"{"intent": "aggregation", "clue_axes": ["projects"], "keywords": [], "kw_ids": []}"#,
            r#"{"block_ids": [4, 2]}"#,
            r#"{"matches": [{"id": 7, "confidence": 0.85}]}"#,
            r#"{"matches": [{"id": 4, "confidence": 0.82}]}"#,
            r#"{"matches": [{"id": 2, "confidence": 0.80}]}"#,
            // Recall 2 (same DB, different query): MUST emit byte-identical <block_manifest> system_prefix & prefix_cache_key!
            r#"{"intent": "aggregation", "clue_axes": ["trips"], "keywords": ["kw_1"], "kw_ids": [1]}"#,
            r#"{"matches": [{"id": 1, "confidence": 0.90}]}"#,
            r#"{"block_ids": [5, 3]}"#,
            r#"{"matches": []}"#,
            r#"{"matches": [{"id": 5, "confidence": 0.82}]}"#,
            r#"{"matches": []}"#,
        ]));
        let engine = HaroEngine::in_memory(cfg, mock.clone(), mock.clone()).unwrap();

        for i in 1..=7 {
            engine
                .remember_structured_with_meta(
                    &format!("Detail for project item #{i} with enough tokens to seal block."),
                    &format!("Summary for project item #{i} with enough tokens to seal block."),
                    &[format!("kw_{i}")],
                    Some(&format!("s{i}")),
                    Some(&format!("2024-01-{:02}", i)),
                )
                .unwrap();
        }

        let r1 = engine.recall("List all projects").await.unwrap();
        assert_eq!(r1.trace.blocks_scanned, 3, "must cap at max_aggregation_sweep_blocks = 3");
        assert!(r1.trace.aggregation_sweep_triggered);

        let r2 = engine.recall("List all trips").await.unwrap();
        assert_eq!(r2.trace.blocks_scanned, 3);

        // Extract the two Manifest Router requests and verify 100% byte-identical system_prefix & FNV-1a cache key!
        let reqs = mock.recorded_requests();
        let manifest_reqs: Vec<_> = reqs
            .iter()
            .filter(|r| r.system_prefix.contains("<block_manifest>"))
            .collect();
        assert_eq!(manifest_reqs.len(), 2, "both 10K-style recalls should invoke Manifest Router once");
        assert_eq!(
            manifest_reqs[0].system_prefix, manifest_reqs[1].system_prefix,
            "<block_manifest> system_prefix must be 100% query-invariant even when Chan A covered block 1"
        );
        assert_eq!(
            manifest_reqs[0].prefix_cache_key, manifest_reqs[1].prefix_cache_key,
            "FNV-1a prefix_cache_key must match across queries on unchanged sealed blocks"
        );
        // Second query covered block 1 in Chan A -> should appear in dynamic user_suffix only!
        assert!(manifest_reqs[1].user_suffix.contains("<already_covered_blocks>"));
        for r in &reqs {
            assert!(r.max_tokens <= 2_048, "all classification/manifest calls must be <= 2048");
        }

        // Verify K == 1 with an uncovered active tail takes ONLY active_tail (0 sealed blocks, 0 manifest calls!)
        let mut cfg_k1 = HaroConfig::default();
        cfg_k1.summary_block_token_limit = 16;
        cfg_k1.max_aggregation_sweep_blocks = 1;
        cfg_k1.enable_multihop_recall = false;
        cfg_k1.expand_session_siblings = false;
        let mock_k1 = Arc::new(ScriptedMockBackend::new(vec![
            r#"{"intent": "aggregation", "clue_axes": [], "keywords": [], "kw_ids": []}"#,
            r#"{"matches": [{"id": 4, "confidence": 0.90}]}"#,
        ]));
        let eng_k1 = HaroEngine::in_memory(cfg_k1, mock_k1.clone(), mock_k1.clone()).unwrap();
        for i in 1..=3 {
            eng_k1
                .remember_structured(
                    &format!("Detail {i} long enough to seal summary block quickly."),
                    &format!("Summary {i} long enough to seal summary block quickly."),
                    &[format!("k_{i}")],
                )
                .unwrap();
        }
        // 4th memory has a short summary (< 16 tokens) so its block stays `status = 'active'`!
        eng_k1
            .remember_structured("Active tail detail.", "Short tail.", &["k_4".into()])
            .unwrap();
        let rk1 = eng_k1.recall("How many items?").await.unwrap();
        assert_eq!(rk1.trace.blocks_scanned, 1);
        assert!(
            mock_k1
                .recorded_requests()
                .iter()
                .all(|r| !r.system_prefix.contains("<block_manifest>")),
            "K == 1 with active_tail must NOT invoke Manifest Router or scan sealed blocks"
        );
    }

    #[tokio::test]
    async fn aggregation_zero_blocks_disabled_keeps_phase5_fallback_and_no_double_chan_b() {
        // 1) max_aggregation_sweep_blocks == 0 disables Channel C while preserving Phase 5 fallback!
        let mock_off = Arc::new(ScriptedMockBackend::new(vec![
            // Phase 1: Aggregation + 0 keywords
            r#"{"intent": "aggregation", "clue_axes": [], "keywords": [], "kw_ids": []}"#,
            // Phase 3: Channel B Profile scan runs ONCE (Phase 4 must NOT scan a second time!)
            r#"{"matches": [{"id": 1, "confidence": 0.90}]}"#,
            // Phase 5: SummaryFallbackScan runs because Aggregation never suppresses fallback
            r#"{"matches": [{"id": 2, "confidence": 0.88}]}"#,
        ]));
        let mut cfg = HaroConfig::default();
        cfg.max_aggregation_sweep_blocks = 0;
        cfg.profile_scan_policy = ProfileScanPolicy::Auto;
        cfg.enable_multihop_recall = false;
        cfg.expand_session_siblings = false;
        let eng = HaroEngine::in_memory(cfg, mock_off.clone(), mock_off.clone()).unwrap();
        eng.remember_structured_typed(
            MemoryKind::Profile,
            Some("user"),
            "User leads 2 open-source projects.",
            "Leads 2 open-source projects.",
            &["projects".into()],
            None,
            None,
        )
        .unwrap();
        eng.remember_structured(
            "User led Project Alpha in 2024.",
            "Led Project Alpha in 2024.",
            &["Alpha".into()],
        )
        .unwrap();
        let rec = eng.recall("How many projects have I led?").await.unwrap();
        assert!(!rec.trace.aggregation_sweep_triggered);
        assert_eq!(rec.trace.route, Some(RecallRoute::SummaryFallbackScan));
        assert_eq!(rec.memories.len(), 2);
        let prof_scans = mock_off
            .recorded_requests()
            .iter()
            .filter(|r| r.system_prefix.contains("<profile_block>"))
            .count();
        assert_eq!(prof_scans, 1, "Phase 3 + Phase 4 must NEVER double-scan Profile blocks!");

        // 2) Profile-only DB (0 summary blocks) + Aggregation + empty Chan A -> sets ProfileDirect + FallbackReason::None!
        let mock_ponly = Arc::new(ScriptedMockBackend::new(vec![
            r#"{"intent": "aggregation", "clue_axes": [], "keywords": [], "kw_ids": []}"#,
            r#"{"matches": [{"id": 1, "confidence": 0.92}]}"#,
        ]));
        let mut cfg_p = HaroConfig::default();
        cfg_p.enable_multihop_recall = false;
        cfg_p.expand_session_siblings = false;
        let eng_p = HaroEngine::in_memory(cfg_p, mock_ponly.clone(), mock_ponly.clone()).unwrap();
        eng_p
            .remember_structured_typed(
                MemoryKind::Profile,
                Some("user"),
                "User owns a MacBook Pro and a Mac mini.",
                "Owns MBP and Mac mini.",
                &["Mac".into()],
                None,
                None,
            )
            .unwrap();
        let rec_p = eng_p.recall("How many Macs do I own?").await.unwrap();
        assert_eq!(rec_p.trace.route, Some(RecallRoute::ProfileDirect));
        assert_eq!(rec_p.trace.fallback_reason, Some(FallbackReason::None));
        assert_eq!(rec_p.memories.len(), 1);
    }

    #[tokio::test]
    async fn abstention_aggregation_two_level_detail_verification_and_multihop_short_circuit() {
        // 1) Empty Chan A + weak (< 0.80) Chan C lookalike triggers bounded detail verification -> rejects ->
        //    empty memories + exhaustively_swept_summaries == true -> SKIPS Pass 2 multihop completely!
        let mock = Arc::new(ScriptedMockBackend::new(vec![
            // Phase 1: Aggregation + 0 keywords
            r#"{"intent": "aggregation", "clue_axes": ["Mars"], "keywords": [], "kw_ids": []}"#,
            // Channel C scans the only summary block -> emits weak 0.72 lookalike (< 0.80)
            r#"{"matches": [{"id": 1, "confidence": 0.72}]}"#,
            // Two-level bounded detail verification rejects the bogus lookalike!
            r#"{"matches": []}"#,
            // (If Pass 2 multihop ran, this 4th call would be consumed — assert only 3 calls total!)
        ]));
        let mut cfg = HaroConfig::default();
        cfg.enable_multihop_recall = true;
        cfg.expand_session_siblings = false;
        let engine = HaroEngine::in_memory(cfg, mock.clone(), mock.clone()).unwrap();
        engine
            .remember_structured(
                "User watched The Martian movie last Friday.",
                "Watched The Martian movie.",
                &["Martian".into()],
            )
            .unwrap();

        let rec = engine
            .recall("How many times have I visited Mars?")
            .await
            .unwrap();
        assert!(rec.memories.is_empty(), "abstention lookalike must be rejected by bounded detail verification");
        assert!(!rec.trace.multihop_triggered, "must short-circuit Pass 2 when empty & exhaustively swept");
        assert_eq!(rec.trace.llm_calls, 3, "expected exactly 3 calls (kw + sweep + verify; 0 multihop!)");

        // 2) Last-block BudgetEarlyStop does NOT falsely set early_stopped = true!
        let mock_es = Arc::new(ScriptedMockBackend::new(vec![
            r#"{"intent": "aggregation", "clue_axes": [], "keywords": [], "kw_ids": []}"#,
            r#"{"matches": [{"id": 1, "confidence": 0.88}]}"#,
        ]));
        let mut cfg_es = HaroConfig::default();
        cfg_es.fallback_mode = crate::TraversalMode::BudgetEarlyStop {
            target_count: 1,
            max_context_tokens: 1, // triggers on the 1st AND ONLY block!
            early_stop_confidence: 0.50,
        };
        cfg_es.enable_multihop_recall = false;
        cfg_es.expand_session_siblings = false;
        let eng_es = HaroEngine::in_memory(cfg_es, mock_es.clone(), mock_es.clone()).unwrap();
        eng_es
            .remember_structured("Single memory detail.", "Single summary.", &["one".into()])
            .unwrap();
        let rec_es = eng_es.recall("How many items?").await.unwrap();
        assert!(
            !rec_es.trace.early_stopped,
            "hitting stop threshold on the final scheduled block must NOT set early_stopped = true"
        );
    }

    #[tokio::test]
    async fn window_overlap_tail_safe_turns_bookend_siblings_and_optional_event_time() {
        // 1) Pair-safe window overlap: user -> assistant overlaps; 2-human and assistant -> user never duplicate!
        let qa_turns: Vec<SessionTurn> = vec![
            SessionTurn { role: "user".into(), content: "Q1".into() },
            SessionTurn { role: "assistant".into(), content: "A1".into() },
            SessionTurn { role: "user".into(), content: "Q2".into() },
            SessionTurn { role: "assistant".into(), content: "A2".into() },
        ];
        let qa_wins = partition_session_windows(&qa_turns, 10_000, 3);
        assert_eq!(qa_wins.len(), 2);
        assert_eq!(
            qa_wins[1].start_turn, 3,
            "user -> assistant boundary must carry preceding user turn into Window 2"
        );

        let ua_wins = partition_session_windows(&qa_turns, 10_000, 2);
        assert_eq!(ua_wins.len(), 2);
        assert_eq!(
            ua_wins[1].start_turn, 3,
            "assistant -> user boundary must NEVER copy assistant essay into Window 2"
        );

        let human_turns: Vec<SessionTurn> = (1..=5)
            .map(|i| SessionTurn {
                role: if i % 2 == 1 { "Caroline" } else { "Melanie" }.into(),
                content: format!("Human turn {i} content"),
            })
            .collect();
        let h_wins = partition_session_windows(&human_turns, 10_000, 3);
        assert_eq!(h_wins.len(), 2);
        assert_eq!(
            h_wins[1].start_turn, 4,
            "2-human chat windows must not duplicate boundary turns"
        );

        // 2) Tail-safe select_bounded_turn_indices synced between attaches_assistant_turn & attach_verbatim_turns,
        //    plus profile_mode filtering assistant turns BEFORE bounded selection!
        let turns_14: Vec<SessionTurn> = (1..=14)
            .map(|i| SessionTurn {
                role: if i % 2 == 1 { "user" } else { "assistant" }.into(),
                content: format!("Turn {i} payload"),
            })
            .collect();
        let cited = vec![1, 2, 3, 5, 7, 9, 13, 14];
        assert!(
            attaches_assistant_turn(&turns_14, &cited, None),
            "Turn 14 assistant must be visible to attaches_assistant_turn via 6-turn tail-safe helper"
        );
        let attached_ep = attach_verbatim_turns("Final schedule.", 15, &turns_14, &cited, None, 1, false);
        assert!(attached_ep.contains("[Turn 1 | user]:"));
        assert!(attached_ep.contains("[Turn 14 | assistant]: Turn 14 payload"));
        let attached_prof = attach_verbatim_turns("User profile.", 13, &turns_14, &cited, None, 1, true);
        assert!(attached_prof.contains("[Turn 1 | user]:"));
        assert!(attached_prof.contains("[Turn 13 | user]:"));
        assert!(!attached_prof.contains("assistant"));

        // Concise final assistant answer (<= 39 chars) MUST NOT be dropped even when verbose user turns fill user_rem!
        let verbose_u = "Very long user prompt context describing every detail. ".repeat(140);
        let concise_turns = vec![
            SessionTurn { role: "user".into(), content: verbose_u },
            SessionTurn { role: "assistant".into(), content: "Yes, confirmed.".into() },
        ];
        let attached_concise =
            attach_verbatim_turns("Confirmed plan.", 15, &concise_turns, &[1, 2], None, 1, false);
        assert!(
            attached_concise.contains("[Turn 2 | assistant]: Yes, confirmed."),
            "concise final assistant turn must survive via untrimmed fast-path in format_turn_line"
        );

        // 3) Profile.summary never double-timestamps (including update() Profile-Demotion Guard!),
        //    optional event_time extracted ONLY when session_time == None, and NaN config sanitized!
        let mock = Arc::new(ScriptedMockBackend::new(vec![
            // Remember 1 (session_time = Some("2025-05-20")): LLM emits bogus event_time "2020-01-01" -> MUST be ignored!
            r#"{"profiles": [{"subject": "user", "detail": "User lives in Austin.", "summary": "Lives in Austin.", "keywords": ["Austin"], "turn_indices": [1], "event_time": "2020-01-01"}], "memories": []}"#,
            // Remember 2 (session_time = None): LLM emits valid "2026-06-01" + invalid "2023-02-30"
            r#"{"profiles": [], "memories": [
                {"detail": "Launched v1.0 on 2026-06-01.", "summary": "Launched v1.0.", "keywords": ["v1.0"], "turn_indices": [1], "event_time": "2026-06-01"},
                {"detail": "Invalid date note.", "summary": "Invalid date note.", "keywords": ["misc"], "turn_indices": [1], "event_time": "2023-02-30"}
            ]}"#,
            // Update Profile #1 where LLM emits profiles: [] and 1 item in memories (triggers Profile-Demotion Guard!)
            r#"{"profiles": [], "memories": [{"detail": "User moved to Seattle.", "summary": "Lives in Seattle.", "keywords": ["Seattle"], "turn_indices": [1]}]}"#,
            // Recall for bookend siblings test (Session `s_book` has ep #5, ep #6, ep #7 + profile #8; Chan A hits ep #6)
            r#"{"intent": "factual", "clue_axes": [], "keywords": ["mid_turn"], "kw_ids": [4]}"#,
            r#"{"matches": [{"id": 6, "confidence": 0.90}]}"#,
        ]));
        let mut cfg = HaroConfig::default();
        cfg.aggregation_min_confidence = f32::NAN; // must sanitize to 0.55!
        cfg.enable_conflict_resolution = false;
        cfg.enable_multihop_recall = false;
        cfg.expand_session_siblings = true;
        let engine = HaroEngine::in_memory(cfg, mock.clone(), mock.clone()).unwrap();
        assert!((engine.config().aggregation_min_confidence - 0.55).abs() < 1e-6);

        let r1 = engine
            .remember(
                &RememberRequest::from_text("I live in Austin.")
                    .with_session_time("2025-05-20")
                    .with_source_id("s_p1"),
            )
            .await
            .unwrap();
        assert_eq!(r1.memories[0].memory.event_time.as_deref(), Some("2025-05-20"));
        assert_eq!(
            r1.memories[0].memory.summary_content, "Lives in Austin.",
            "Profile.summary must NOT double-stamp [2025-05-20]"
        );

        let r2 = engine
            .remember(&RememberRequest::from_text("Launched v1.0 on 2026-06-01."))
            .await
            .unwrap();
        assert_eq!(
            r2.memories[0].memory.event_time.as_deref(),
            Some("2026-06-01"),
            "when session_time is None, valid LLM-extracted event_time should backfill"
        );
        assert_eq!(
            r2.memories[1].memory.event_time, None,
            "invalid LLM-extracted date 2023-02-30 must be rejected to None"
        );

        let upd = engine
            .update(r1.memories[0].memory.id, "I moved to Seattle.")
            .await
            .unwrap();
        assert_eq!(upd.memories[0].memory.memory_kind, MemoryKind::Profile);
        assert_eq!(
            upd.memories[0].memory.summary_content, "Lives in Seattle.",
            "Profile promoted by Profile-Demotion Guard must NOT double-stamp [2025-05-20]"
        );

        // Seed Session `s_book`: ep #5 (Turn 1), ep #6 (mid_turn), ep #7 (final), profile #8
        let ep_first = engine
            .remember_structured_with_meta("First turn.", "First turn.", &["first_t".into()], Some("s_book"), None)
            .unwrap();
        let ep_mid = engine
            .remember_structured_with_meta("Middle turn.", "Middle turn.", &["mid_turn".into()], Some("s_book"), None)
            .unwrap();
        let ep_last = engine
            .remember_structured_with_meta("Final turn.", "Final turn.", &["final_t".into()], Some("s_book"), None)
            .unwrap();
        let prof_same = engine
            .remember_structured_typed(
                MemoryKind::Profile,
                Some("user"),
                "User prefers dark roast.",
                "Prefers dark roast.",
                &["coffee".into()],
                Some("s_book"),
                None,
            )
            .unwrap();

        let rec = engine.recall("What happened in mid_turn?").await.unwrap();
        let rec_ids: Vec<i64> = rec.memories.iter().map(|m| m.memory_id).collect();
        assert_eq!(rec_ids[0], ep_mid.memory.id, "primary hit must stay first");
        assert!(rec_ids.contains(&ep_first.memory.id), "Turn 1 bookend episodic sibling must be pulled");
        assert!(rec_ids.contains(&ep_last.memory.id), "Final bookend episodic sibling must be pulled");
        assert!(
            !rec_ids.contains(&prof_same.memory.id),
            "unrelated same-session Profile must NOT bloat Factual sibling expansion"
        );
    }

    #[tokio::test]
    async fn write_semantic_recall_bridges_cross_lingual_update_suppresses_name_spam_and_skips_cold_start()
    {
        // 1) Cold-start multi-window fast-path: empty DB -> 0 Channel 2B / Stage 3 calls across BOTH windows!
        let cold_mock = Arc::new(ScriptedMockBackend::new(vec![
            r#"{"profiles": [], "memories": [{"detail": "Window 1 fact.", "summary": "Window 1 fact.", "keywords": ["alpha"], "turn_indices": [1]}]}"#,
            r#"{"profiles": [], "memories": [{"detail": "Window 2 fact.", "summary": "Window 2 fact.", "keywords": ["beta"], "turn_indices": [41]}]}"#,
        ]));
        let mut cold_cfg = HaroConfig::default();
        cold_cfg.enable_conflict_resolution = true;
        cold_cfg.enable_write_semantic_recall = true;
        let cold_eng = HaroEngine::in_memory(cold_cfg, cold_mock.clone(), cold_mock.clone()).unwrap();
        let turns_42: Vec<SessionTurn> = (1..=42)
            .map(|i| SessionTurn {
                role: if i % 2 == 1 { "user" } else { "assistant" }.into(),
                content: format!("Turn {i} chat."),
            })
            .collect();
        let r_cold = cold_eng
            .remember(&RememberRequest {
                turns: turns_42,
                session_time: Some("2026-01-01".into()),
                source_id: Some("cold_sess".into()),
                max_memories: Some(6),
            })
            .await
            .unwrap();
        assert_eq!(r_cold.extracted_count, 2);
        assert_eq!(
            cold_mock.seen_prefixes.lock().unwrap().len(),
            2,
            "cold-start multi-window session must make ONLY 2 extraction calls (0 write-recall/consolidate calls)"
        );

        // 2) Cross-lingual zero-lexical-overlap update via Channel 2B KV-cached keyword recall:
        //    Existing English Profile #1: "User uses pip for Python packages" (kw: ["pip", "Python"])
        //    Incoming Chinese single-turn MCP note (same source_id!): "以后改用uv做包管理" (kw: ["uv", "包管理"] — 0 lexical overlap!)
        //    AND test entity-name-only Channel 2B spam suppression ("John")!
        let mock = Arc::new(ScriptedMockBackend::new(vec![
            // Call 1 (Extraction for Chinese uv switch — intentionally misclassified as Episodic to also test Profile-Demotion Guard!)
            r#"{"profiles": [], "memories": [{
                "detail": "用户改用 uv 进行包管理，不再使用旧工具。",
                "summary": "用户改用 uv 进行包管理。",
                "keywords": ["uv", "包管理"],
                "turn_indices": [1]
            }]}"#,
            // Call 2 (Channel 2B KV-cached keyword selection bridges "uv/包管理" -> existing "pip" kw_id=1!)
            r#"{"intent": "factual", "clue_axes": [], "keywords": ["pip"], "kw_ids": [1]}"#,
            // Call 3 (Stage 3A Consolidator sees #1 via Channel 2B and all 0..prepared.len() candidates -> UPDATE #1!)
            r#"{"decisions": [{"idx": 0, "action": "UPDATE", "supersede_ids": [1]}]}"#,
            // Call 4 (Extraction for entity-name-only Episodic event mentioning "John")
            r#"{"profiles": [], "memories": [{
                "detail": "John went to the farmer's market.",
                "summary": "John visited farmer's market.",
                "keywords": ["John", "market"],
                "turn_indices": [1]
            }]}"#,
            // Call 5 (Channel 2B returns ONLY subject keyword "John" -> non_subj_cnt=0, len=1 -> MUST NOT fire Stage 3A!)
            r#"{"intent": "factual", "clue_axes": [], "keywords": ["John"], "kw_ids": [5]}"#,
        ]));
        let mut cfg = HaroConfig::default();
        cfg.enable_conflict_resolution = true;
        cfg.enable_write_semantic_recall = true;
        cfg.enable_multihop_recall = false;
        let engine = HaroEngine::in_memory(cfg, mock.clone(), mock.clone()).unwrap();

        let p_pip = engine
            .remember_structured_typed(
                MemoryKind::Profile,
                Some("user"),
                "User uses pip for Python packaging.",
                "Uses pip for Python packaging.",
                &["pip".into(), "Python".into()],
                Some("thread_1"),
                Some("2026-01-01 10:00"),
            )
            .unwrap();
        assert_eq!(p_pip.memory.id, 1);

        // Same-day date-only `2026-01-01` + same `source_id = thread_1` single-turn MCP update MUST succeed!
        let r_uv = engine
            .remember(
                &RememberRequest::from_text("以后改用 uv 进行包管理")
                    .with_source_id("thread_1")
                    .with_session_time("2026-01-01"),
            )
            .await
            .unwrap();
        assert_eq!(r_uv.superseded_ids, vec![1], "Channel 2B must bridge zero-overlap cross-lingual UPDATE");
        assert_eq!(r_uv.memories.len(), 1);
        assert_eq!(
            r_uv.memories[0].memory.memory_kind,
            MemoryKind::Profile,
            "single-turn MCP Episodic->Profile UPDATE must trigger Profile-Demotion Guard"
        );
        assert_eq!(r_uv.memories[0].memory.subject.as_deref(), Some("user"));
        assert!(
            !r_uv.memories[0].memory.summary_content.starts_with('['),
            "promoted Profile.summary must not be double-stamped with [date]"
        );

        // Verify Channel 2B reused the exact global `<keyword_pool>` prefix header!
        {
            let prefixes = mock.seen_prefixes.lock().unwrap();
            assert!(
                prefixes[1].contains("<keyword_pool>"),
                "Channel 2B must reuse byte-identical global KEYWORD_PREFIX_HEADER"
            );
            assert!(
                prefixes[2].contains("conflict resolver"),
                "Stage 3A must run after Channel 2B admits cross-lingual candidate"
            );
        }

        // Seed John's Profile (`subject="John"`, kw_id 5 = "John", kw_id 6 = "Meta")
        engine
            .remember_structured_typed(
                MemoryKind::Profile,
                Some("John"),
                "John works at Meta.",
                "John works at Meta.",
                &["John".into(), "Meta".into()],
                Some("s_john"),
                Some("2026-01-01"),
            )
            .unwrap();

        let calls_before = mock.seen_prefixes.lock().unwrap().len();
        let _ = engine
            .remember(
                &RememberRequest::from_text("John went to the farmer's market.")
                    .with_source_id("s_market")
                    .with_session_time("2026-01-02"),
            )
            .await
            .unwrap();
        let prefixes_after = mock.seen_prefixes.lock().unwrap();
        assert_eq!(
            prefixes_after.len() - calls_before,
            2,
            "entity-name-only Channel 2B hit must NOT invoke Stage 3A consolidator (only Extract + Chan 2B)"
        );
        assert!(
            !prefixes_after.last().unwrap().contains("conflict resolver"),
            "Stage 3A must not have been called for entity-name-only overlap"
        );
    }

    #[tokio::test]
    async fn profile_merge_lossless_retention_cjk_turn_policy_and_episodic_hard_forbid() {
        let mock = Arc::new(ScriptedMockBackend::new(vec![
            // 1) Good CJK Profile MERGE (retains Mochi + adds Neko)
            r#"{"profiles": [{"subject": "user", "detail": "用户又领养了一只橘猫叫Neko。", "summary": "又领养了橘猫Neko。", "keywords": ["Neko", "猫"], "turn_indices": [1]}], "memories": []}"#,
            r#"{"decisions": [{"idx": 0, "action": "MERGE", "supersede_ids": [1], "merged_detail": "用户养了两只猫：Mochi和橘猫Neko。", "merged_summary": "用户养了两只猫：Mochi和Neko。", "merged_keywords": ["Mochi", "Neko", "猫"]}]}"#,
            // 2) Lossy CJK Profile MERGE (LLM drops "Mochi"!) -> Rust retention gate MUST abort MERGE and downgrade to ADD!
            r#"{"profiles": [{"subject": "user", "detail": "用户又买了一只猫叫Taro。", "summary": "又买了猫Taro。", "keywords": ["Taro", "猫"], "turn_indices": [1]}], "memories": []}"#,
            r#"{"decisions": [{"idx": 0, "action": "MERGE", "supersede_ids": [2], "merged_detail": "用户养了一只猫叫Taro，非常可爱喜欢晒太阳。", "merged_summary": "用户养了猫Taro。", "merged_keywords": ["Taro", "猫"]}]}"#,
            // 3) Illegal Episodic MERGE attempt -> Rust MUST hard-forbid and downgrade to ADD!
            r#"{"profiles": [], "memories": [{"detail": "User visited Golden Gate Park in July.", "summary": "Visited Golden Gate Park in July.", "keywords": ["Golden Gate Park", "park", "visit"], "turn_indices": [1]}]}"#,
            r#"{"decisions": [{"idx": 0, "action": "MERGE", "supersede_ids": [4], "merged_detail": "User visited Golden Gate Park in May and July.", "merged_summary": "Visited Golden Gate Park twice.", "merged_keywords": ["Golden Gate Park", "park"]}]}"#,
        ]));

        let mut cfg = HaroConfig::default();
        cfg.enable_conflict_resolution = true;
        cfg.enable_write_semantic_recall = false;
        cfg.enable_multihop_recall = false;
        let engine = HaroEngine::in_memory(cfg, mock.clone(), mock.clone()).unwrap();

        // Seed Profile #1 with leading `[date]` + old session `Source turns:` (tests `[date]` stripping + cross-session turn policy!)
        let p1 = engine
            .remember_structured_typed(
                MemoryKind::Profile,
                Some("user"),
                "[2026-01-01 14:30] 用户养了猫Mochi。\nSource turns:\n[Turn 1 | user]: 我养了一只猫叫Mochi。",
                "用户养了猫Mochi。",
                &["Mochi".into(), "猫".into()],
                Some("sess_old"),
                Some("2026-01-01 14:30"),
            )
            .unwrap();
        assert_eq!(p1.memory.id, 1);

        // 1) Valid CJK lossless MERGE across sessions
        let r1 = engine
            .remember(
                &RememberRequest::from_text("我又领养了一只橘猫叫Neko。")
                    .with_source_id("sess_new")
                    .with_session_time("2026-02-01"),
            )
            .await
            .unwrap();
        assert_eq!(r1.superseded_ids, vec![1], "lossless CJK Profile MERGE must supersede #1");
        let merged = &r1.memories[0].memory;
        assert_eq!(merged.id, 2);
        assert_eq!(merged.memory_kind, MemoryKind::Profile);
        assert!(merged.detail_content.contains("Mochi") && merged.detail_content.contains("Neko"));
        assert!(
            !merged.detail_content.contains("我养了一只猫叫Mochi"),
            "cross-session MERGE must NOT stitch old-session [Turn 1] under new source_id"
        );
        assert!(!merged.summary_content.starts_with('['), "Profile.summary must stay un-stamped");

        // 2) Lossy MERGE dropping anchor "Mochi" -> MUST abort MERGE & downgrade to ADD (keep #2 active!)
        let r2 = engine
            .remember(
                &RememberRequest::from_text("我又买了一只猫叫Taro。")
                    .with_source_id("sess_lossy")
                    .with_session_time("2026-03-01"),
            )
            .await
            .unwrap();
        assert!(
            r2.superseded_ids.is_empty(),
            "lossy MERGE dropping verbatim anchor Mochi MUST abort and NOT tombstone #2"
        );
        assert_eq!(engine.get_memory(2).unwrap().status, MemoryStatus::Active);

        // 3) Episodic MERGE attempt -> MUST hard-forbid and keep both dated episodic events active!
        let ep1 = engine
            .remember_structured_with_meta(
                "[2026-05-01] User visited Golden Gate Park in May.",
                "[2026-05-01] Visited Golden Gate Park in May.",
                &["Golden Gate Park".into(), "park".into(), "visit".into()],
                Some("s_may"),
                Some("2026-05-01"),
            )
            .unwrap();
        assert_eq!(ep1.memory.id, 4);
        let r3 = engine
            .remember(
                &RememberRequest::from_text("I visited Golden Gate Park again in July.")
                    .with_source_id("s_july")
                    .with_session_time("2026-07-01"),
            )
            .await
            .unwrap();
        assert!(
            r3.superseded_ids.is_empty(),
            "Episodic MERGE MUST be hard-forbidden and downgraded to ADD"
        );
        assert_eq!(engine.get_memory(4).unwrap().status, MemoryStatus::Active);
    }

    #[tokio::test]
    async fn autonomous_forget_redact_guardrails_privacy_dateless_and_fail_closed() {
        let dir = std::env::temp_dir().join(format!(
            "haro_test_forget_sync_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let sync_dir = dir.join("oplog");
        let db_path = dir.join("test.db");

        let mock = Arc::new(ScriptedMockBackend::new(vec![
            // Case 1: Dateless pure-forget MCP command `"忘掉我之前说的上海地址"` -> meta-echo suppressed + deletes dated #1!
            r#"{"profiles": [{"subject": "user", "detail": "用户要求忘掉上海地址", "summary": "要求忘掉上海地址", "keywords": ["上海"], "turn_indices": [1]}], "memories": [], "forget_requests": [{"target": "Shanghai address", "quote": "忘掉我之前说的上海地址"}]}"#,
            r#"{"intent": "factual", "clue_axes": [], "keywords": ["Shanghai"], "kw_ids": [1]}"#,
            r#"{"actions": [{"idx": 0, "action": "FORGET", "forget_ids": [1]}]}"#,

            // Case 2: Compound command `"请彻底忘掉我的旧电话1380000，现住杭州"` -> uncovered remainder "现住杭州" (4 CJK > 3) PRESERVED!
            //         Composite Profile #2 has phone + Rust + cats -> REDACT strips Source turns & phone keyword, keeps Rust + cats!
            r#"{"profiles": [{"subject": "user", "detail": "用户现在住在杭州。", "summary": "现住杭州。", "keywords": ["杭州", "居住地"], "turn_indices": [1]}], "memories": [], "forget_requests": [{"target": "old phone 1380000", "quote": "请彻底忘掉我的旧电话1380000"}]}"#,
            r#"{"intent": "factual", "clue_axes": [], "keywords": ["phone"], "kw_ids": [4]}"#,
            // Stage 3A Consolidator (ADD new Hangzhou profile)
            r#"{"decisions": [{"idx": 0, "action": "ADD", "supersede_ids": []}]}"#,
            // Stage 3B Erasure Resolver -> REDACT #2 (note: omits redacted_keywords to test fallback keyword filtering!)
            r#"{"actions": [{"idx": 0, "action": "REDACT", "redact_id": 2, "redacted_detail": "User writes Rust and owns cats.", "redacted_summary": "Writes Rust and owns cats.", "redacted_keywords": []}]}"#,

            // Case 3: Historical 2023 session_time tries to forget 2026 memory #3 -> timestamp guardrail BLOCKS!
            r#"{"profiles": [], "memories": [], "forget_requests": [{"target": "2026 Tokyo plan", "quote": "forget my Tokyo plan"}]}"#,
            r#"{"intent": "factual", "clue_axes": [], "keywords": ["Tokyo"], "kw_ids": [7]}"#,
            r#"{"actions": [{"idx": 0, "action": "FORGET", "forget_ids": [3]}]}"#,

            // Case 4: Assistant-turn forget quote + hallucinated user quote -> BOTH rejected, 0 Stage 3B calls!
            r#"{"profiles": [], "memories": [], "forget_requests": [
                {"target": "Tokyo", "quote": "forget your Tokyo plan now"},
                {"target": "Rust", "quote": "hallucinated quote not in turn"}
            ]}"#,

            // Case 5: Blast-radius fail-closed (> max_forget_per_call=2 -> delete 0, report all 3 in blocked_forget_ids!)
            r#"{"profiles": [], "memories": [], "forget_requests": [{"target": "all memories", "quote": "forget everything stored"}]}"#,
            r#"{"intent": "factual", "clue_axes": [], "keywords": ["Tokyo", "杭州", "Rust"], "kw_ids": [7, 8, 5]}"#,
            r#"{"actions": [{"idx": 0, "action": "FORGET", "forget_ids": [3, 4, 5]}]}"#,

            // Case 6: Duplicate competing REDACT on same ID #3 -> fail-closed!
            r#"{"profiles": [], "memories": [], "forget_requests": [
                {"target": "part A", "quote": "forget part A"},
                {"target": "part B", "quote": "forget part B"}
            ]}"#,
            r#"{"intent": "factual", "clue_axes": [], "keywords": ["Tokyo"], "kw_ids": [7]}"#,
            r#"{"actions": [
                {"idx": 0, "action": "REDACT", "redact_id": 3, "redacted_detail": "Only B left.", "redacted_summary": "Only B.", "redacted_keywords": ["Tokyo"]},
                {"idx": 1, "action": "REDACT", "redact_id": 3, "redacted_detail": "Only A left.", "redacted_summary": "Only A.", "redacted_keywords": ["Tokyo"]}
            ]}"#,
        ]));

        let mut cfg = HaroConfig::default();
        cfg.enable_conflict_resolution = true;
        cfg.enable_write_semantic_recall = true;
        cfg.max_forget_per_call = 2;
        cfg.sync_dir = Some(sync_dir.to_string_lossy().to_string());
        cfg.device_id = Some("dev_test".into());
        let engine = HaroEngine::open(&db_path, cfg, mock.clone(), mock.clone()).unwrap();

        // Seed #1 (Shanghai, kw_ids 1,2), #2 (composite Profile with secret phone in Source turns, kw_ids 3,4,5,6), #3 (2026 Tokyo, kw_id 7)
        let m1 = engine
            .remember_structured_typed(
                MemoryKind::Profile,
                Some("user"),
                "User lives in Shanghai.",
                "Lives in Shanghai.",
                &["Shanghai".into(), "address".into()],
                Some("mcp_thread"),
                Some("2026-01-01"),
            )
            .unwrap();
        assert_eq!(m1.memory.id, 1);

        let m2 = engine
            .remember_structured_typed(
                MemoryKind::Profile,
                Some("user"),
                "[2026-01-05] User writes Rust, owns cats, and phone is 1380000.\nSource turns:\n[Turn 1 | user]: My phone is 1380000 and I love Rust.",
                "Writes Rust, owns cats, phone 1380000.",
                &["1380000".into(), "phone".into(), "Rust".into(), "cats".into()],
                Some("orig_src"),
                Some("2026-01-05"),
            )
            .unwrap();
        assert_eq!(m2.memory.id, 2);

        let m3 = engine
            .remember_structured_with_meta(
                "[2026-06-01] User plans to visit Tokyo.",
                "[2026-06-01] Plans to visit Tokyo.",
                &["Tokyo".into()],
                Some("s_tokyo"),
                Some("2026-06-01"),
            )
            .unwrap();
        assert_eq!(m3.memory.id, 3);

        // Case 1: Dateless live MCP forget deletes dated #1, suppresses meta-echo, works on same source_id!
        let r1 = engine
            .remember(&RememberRequest::from_text("忘掉我之前说的上海地址").with_source_id("mcp_thread"))
            .await
            .unwrap();
        assert_eq!(r1.forgotten_ids, vec![1]);
        assert_eq!(r1.extracted_count, 0, "pure-forget meta-echo must be suppressed");
        assert!(engine.get_memory(1).is_err(), "deleted #1 must be hidden from get_memory");

        // Case 2: Compound command preserves Hangzhou (#4) AND REDACTs #2 -> #5 without leaking phone or Source turns!
        // Also passes max_memories=1 to prove REDACT never consumes the user's max_memories budget.
        let mut r2_req = RememberRequest::from_text("请彻底忘掉我的旧电话1380000，现住杭州")
            .with_source_id("mcp_thread_2");
        r2_req.max_memories = Some(1);
        let r2 = engine.remember(&r2_req).await.unwrap();
        assert_eq!(r2.superseded_ids, vec![2]);
        assert!(r2.forgotten_ids.is_empty());
        assert_eq!(r2.memories.len(), 2, "must store both Hangzhou (#4) and redacted Profile (#5)");
        assert!(engine.get_memory(2).is_err(), "superseded #2 must be hidden from get_memory");
        let redacted = r2
            .memories
            .iter()
            .find(|s| s.memory.detail_content.contains("Rust"))
            .expect("redacted profile must be present");
        assert!(
            !redacted.memory.detail_content.contains("1380000")
                && !redacted.memory.detail_content.contains("Source turns:"),
            "REDACT MUST strip old Source turns and never leak revoked phone number!"
        );
        assert_eq!(redacted.memory.source_id.as_deref(), Some("orig_src"), "REDACT preserves original source_id");
        assert_eq!(redacted.memory.memory_kind, MemoryKind::Profile);
        assert!(
            !redacted.memory.keywords.iter().any(|k| k == "phone" || k == "1380000"),
            "REDACT keyword fallback must filter out revoked target terms"
        );
        assert!(redacted.memory.keywords.iter().any(|k| k == "Rust"));

        // Case 3: Historical 2023 session_time blocked from deleting 2026 #3
        let r3 = engine
            .remember(
                &RememberRequest::from_text("Please forget my Tokyo plan.")
                    .with_session_time("2023-01-01"),
            )
            .await
            .unwrap();
        assert!(r3.forgotten_ids.is_empty());
        assert_eq!(engine.get_memory(3).unwrap().status, MemoryStatus::Active);

        // Case 4: Assistant-turn quote + hallucinated quote -> 0 deletions, 0 Stage 3B calls
        let calls_before_c4 = mock.seen_prefixes.lock().unwrap().len();
        let r4 = engine
            .remember(&RememberRequest {
                turns: vec![
                    SessionTurn { role: "user".into(), content: "Hello there.".into() },
                    SessionTurn { role: "assistant".into(), content: "Sure, forget your Tokyo plan now.".into() },
                ],
                session_time: None,
                source_id: None,
                max_memories: Some(4),
            })
            .await
            .unwrap();
        assert!(r4.forgotten_ids.is_empty());
        assert_eq!(
            mock.seen_prefixes.lock().unwrap().len() - calls_before_c4,
            1,
            "unverified/assistant forget quotes must skip Channel 2B and Stage 3B completely"
        );

        // Case 5: Blast-radius fail-closed (3 targets > max_forget_per_call=2 -> delete 0, block all 3!)
        let r5 = engine
            .remember(&RememberRequest::from_text("forget everything stored"))
            .await
            .unwrap();
        assert!(r5.forgotten_ids.is_empty(), "exceeding max_forget_per_call must fail closed (delete 0)");
        assert_eq!(r5.blocked_forget_ids.len(), 3);
        assert_eq!(engine.get_memory(3).unwrap().status, MemoryStatus::Active);

        // Case 6: Duplicate competing REDACT on same ID #3 -> fail-closed!
        let r6 = engine
            .remember(&RememberRequest::from_text("forget part A and forget part B"))
            .await
            .unwrap();
        assert!(r6.superseded_ids.is_empty());
        assert!(r6.blocked_forget_ids.contains(&3));
        assert_eq!(engine.get_memory(3).unwrap().status, MemoryStatus::Active);

        // Verify Op-Log recorded both Superseded (#2) and Deleted (#1) tombstones!
        let oplog_txt =
            std::fs::read_to_string(sync_dir.join("dev_test").join("ops-000001.jsonl")).unwrap();
        assert!(oplog_txt.contains("\"status\":\"deleted\""), "Op-Log must emit Deleted tombstone");
        assert!(oplog_txt.contains("\"status\":\"superseded\""), "Op-Log must emit Superseded tombstone");

        // Case 7: max_forget_per_call == 0 cleanly disables autonomous FORGET/REDACT with 0 Stage 3B calls
        let mock_zero = Arc::new(ScriptedMockBackend::new(vec![
            r#"{"profiles": [], "memories": [], "forget_requests": [{"target": "Tokyo plan", "quote": "forget my Tokyo plan"}]}"#,
        ]));
        let mut cfg_zero = HaroConfig::default();
        cfg_zero.enable_conflict_resolution = true;
        cfg_zero.enable_write_semantic_recall = true;
        cfg_zero.max_forget_per_call = 0;
        let engine_zero =
            HaroEngine::in_memory(cfg_zero, mock_zero.clone(), mock_zero.clone()).unwrap();
        engine_zero
            .remember_structured_with_meta(
                "User plans to visit Tokyo.",
                "Plans to visit Tokyo.",
                &["Tokyo".into()],
                Some("s_t"),
                Some("2026-06-01"),
            )
            .unwrap();
        let r7 = engine_zero
            .remember(&RememberRequest::from_text("Please forget my Tokyo plan."))
            .await
            .unwrap();
        assert!(r7.forgotten_ids.is_empty());
        assert!(r7.blocked_forget_ids.is_empty());
        assert_eq!(
            mock_zero.seen_prefixes.lock().unwrap().len(),
            1,
            "max_forget_per_call == 0 must skip Channel 2B and Stage 3B completely for pure-forget"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn audit_regressions_semantic_priority_turn_cap_non_latin_bracket_and_aborted_redact() {
        // 1. strip_leading_bracket_date must NOT strip non-date tags containing digits
        assert_eq!(
            strip_leading_bracket_date("[P0] Never run rm -rf /"),
            "[P0] Never run rm -rf /"
        );
        assert_eq!(strip_leading_bracket_date("[v0.5] Release notes"), "[v0.5] Release notes");
        assert_eq!(strip_leading_bracket_date("[M4 Max] Runs oMLX"), "[M4 Max] Runs oMLX");
        assert_eq!(strip_leading_bracket_date("[Issue #42] Fixed"), "[Issue #42] Fixed");
        assert_eq!(strip_leading_bracket_date("[2026-01-01] Moved house"), "Moved house");
        assert_eq!(strip_leading_bracket_date("[2026-05] Q2 milestone"), "Q2 milestone");

        // 2. is_pure_forget_single_turn must NOT wipe non-Latin/non-CJK compound commands (e.g. Cyrillic)
        let cyr_turns = vec![SessionTurn {
            role: "user".into(),
            content: "Забудь мой старый адрес; я переехал в Москву".into(),
        }];
        let cyr_verified = verify_forget_requests(
            vec![
                ForgetRequestExtraction {
                    target: "старый адрес".into(),
                    quote: "Забудь мой старый адрес".into(),
                },
                // Duplicate entry must be deduplicated cleanly
                ForgetRequestExtraction {
                    target: "старый адрес".into(),
                    quote: "Забудь мой старый адрес".into(),
                },
                // Punctuation-only quote must be rejected
                ForgetRequestExtraction {
                    target: "noise".into(),
                    quote: "....".into(),
                },
            ],
            &cyr_turns,
            (1, 1),
        );
        assert_eq!(cyr_verified.len(), 1);
        assert!(
            !is_pure_forget_single_turn(&cyr_turns, &cyr_verified),
            "Cyrillic compound command with new fact must NOT be treated as pure-forget"
        );

        // 3. merge_profile_source_turns strips assistant turns and enforces <= 1,200 char cap
        let dummy_old = MemoryRecord {
            id: 1,
            uuid: "u1".into(),
            namespace: "default".into(),
            memory_kind: MemoryKind::Profile,
            subject: Some("user".into()),
            detail_content: "User likes coffee.".into(),
            detail_tokens: 4,
            summary_content: "Likes coffee.".into(),
            summary_tokens: 2,
            keywords: vec!["coffee".into()],
            summary_block_id: 1,
            source_id: Some("s1".into()),
            event_time: Some("2026-01-01".into()),
            status: MemoryStatus::Active,
            access_count: 0,
            created_at: 1,
            updated_at: 1,
        };
        let giant_user = "a".repeat(2_000);
        let cand_with_asst = format!(
            "User prefers espresso.\nSource turns:\n[Turn 1 | user]: {giant_user}\n[Turn 2 | assistant]: Huge assistant wall of text."
        );
        let merged_turns =
            merge_profile_source_turns(&[&dummy_old], &cand_with_asst, false, Some("s2"))
                .expect("user turn must survive");
        assert!(
            !merged_turns.contains("assistant"),
            "Profile MERGE must strip assistant turns even when Episodic candidate merges into Profile"
        );
        assert!(
            merged_turns.chars().count() <= 1_200,
            "Profile MERGE turns must be strictly capped at <= 1,200 chars (got {})",
            merged_turns.chars().count()
        );

        // 4. Channel 2B semantic Profile hit must NOT be evicted by 12+ zero-overlap recency profiles
        let mock = Arc::new(ScriptedMockBackend::new(vec![
            // Stage 1: Chinese candidate matching older Profile #1 ("residence in Shanghai") via Channel 2B
            r#"{"profiles": [{"subject": "user", "detail": "用户现居北京。", "summary": "现居北京。", "keywords": ["北京", "居住"], "turn_indices": [1]}], "memories": [], "forget_requests": []}"#,
            // Channel 2B: selects kw_id=1 ("shanghai", active_hits=2 so idf_score=50; with +50 floor = 100 > recency 10!)
            r#"{"intent": "factual", "clue_axes": [], "keywords": ["shanghai"], "kw_ids": [1]}"#,
            // Stage 3A: UPDATE #1!
            r#"{"decisions": [{"idx": 0, "action": "UPDATE", "supersede_ids": [1]}]}"#,
            // Case 5: Aborted invalid REDACT + competing FORGET on same ID #2 -> MUST NOT fall through to FORGET!
            r#"{"profiles": [], "memories": [], "forget_requests": [
                {"target": "part A", "quote": "forget part A"},
                {"target": "part B", "quote": "forget part B"}
            ]}"#,
            r#"{"intent": "factual", "clue_axes": [], "keywords": ["shanghai"], "kw_ids": [1]}"#,
            r#"{"actions": [
                {"idx": 0, "action": "REDACT", "redact_id": 2, "redacted_detail": "", "redacted_summary": ""},
                {"idx": 1, "action": "FORGET", "forget_ids": [2]}
            ]}"#,
        ]));
        let mut cfg = HaroConfig::default();
        cfg.enable_conflict_resolution = true;
        cfg.enable_write_semantic_recall = true;
        let engine = HaroEngine::in_memory(cfg, mock.clone(), mock.clone()).unwrap();

        // Seed #1 & #2 sharing "Shanghai" (active_hits=2), then 13 newer unrelated user profiles (#3..=#15)
        engine
            .remember_structured_typed(
                MemoryKind::Profile,
                Some("user"),
                "User lives in Shanghai.",
                "Lives in Shanghai.",
                &["Shanghai".into(), "residence".into()],
                Some("s_old"),
                Some("2025-01-01"),
            )
            .unwrap();
        engine
            .remember_structured_typed(
                MemoryKind::Profile,
                Some("user"),
                "User keeps a bike in Shanghai.",
                "Keeps bike in Shanghai.",
                &["Shanghai".into(), "bike".into()],
                Some("s_old2"),
                Some("2025-01-02"),
            )
            .unwrap();
        for i in 0..13 {
            engine
                .remember_structured_typed(
                    MemoryKind::Profile,
                    Some("user"),
                    &format!("Unrelated hobby #{i}."),
                    &format!("Hobby #{i}."),
                    &[format!("hobby_{i}")],
                    Some(&format!("s_h{i}")),
                    Some("2026-01-01"),
                )
                .unwrap();
        }

        let res_upd = engine
            .remember(
                &RememberRequest::from_text("我搬到北京住了")
                    .with_session_time("2026-06-01")
                    .with_source_id("s_bj"),
            )
            .await
            .unwrap();
        assert_eq!(
            res_upd.superseded_ids,
            vec![1],
            "Channel 2B semantic Profile hit #1 must outrank 13 zero-overlap recency profiles"
        );

        let res_aborted = engine
            .remember(&RememberRequest::from_text("please forget part A and forget part B"))
            .await
            .unwrap();
        assert!(
            res_aborted.forgotten_ids.is_empty(),
            "aborted REDACT must NEVER fall through to competing FORGET on the same ID"
        );
        assert!(res_aborted.blocked_forget_ids.contains(&2));
        assert_eq!(engine.get_memory(2).unwrap().status, MemoryStatus::Active);

        // 6. Multi-target forget requests sharing the EXACT same verbatim sentence quote MUST both survive!
        let mock_multi = Arc::new(ScriptedMockBackend::new(vec![
            r#"{"profiles": [], "memories": [], "forget_requests": [
                {"target": "old Shanghai address", "quote": "forget my old Shanghai address and old bike"},
                {"target": "old bike", "quote": "forget my old Shanghai address and old bike"}
            ]}"#,
            r#"{"intent": "factual", "clue_axes": [], "keywords": ["Shanghai", "bike"], "kw_ids": [1, 2]}"#,
            r#"{"actions": [
                {"idx": 0, "action": "FORGET", "forget_ids": [1]},
                {"idx": 1, "action": "FORGET", "forget_ids": [2]}
            ]}"#,
        ]));
        let mut cfg_multi = HaroConfig::default();
        cfg_multi.enable_conflict_resolution = true;
        cfg_multi.enable_write_semantic_recall = true;
        let engine_multi =
            HaroEngine::in_memory(cfg_multi, mock_multi.clone(), mock_multi.clone()).unwrap();
        engine_multi
            .remember_structured_typed(
                MemoryKind::Profile,
                Some("user"),
                "User lived in Shanghai.",
                "Lived in Shanghai.",
                &["Shanghai".into()],
                Some("s1"),
                None,
            )
            .unwrap();
        engine_multi
            .remember_structured_typed(
                MemoryKind::Profile,
                Some("user"),
                "User owned a red bike.",
                "Owned a red bike.",
                &["bike".into()],
                Some("s2"),
                None,
            )
            .unwrap();
        let res_multi = engine_multi
            .remember(&RememberRequest::from_text(
                "Please forget my old Shanghai address and old bike.",
            ))
            .await
            .unwrap();
        assert_eq!(
            res_multi.forgotten_ids,
            vec![1, 2],
            "two distinct forget targets sharing one verbatim quote must both reach Stage 3B"
        );

        // 7. Layer-5 MERGE immutable date/duration/multi-digit retention vs valid single-digit count increment
        let make_prof = |detail: &str, kws: &[&str]| MemoryRecord {
            id: 99,
            uuid: "u99".into(),
            namespace: "default".into(),
            memory_kind: MemoryKind::Profile,
            subject: Some("user".into()),
            detail_content: detail.into(),
            detail_tokens: 10,
            summary_content: detail.into(),
            summary_tokens: 5,
            keywords: kws.iter().map(|s| s.to_string()).collect(),
            summary_block_id: 1,
            source_id: Some("s1".into()),
            event_time: Some("2023-05-20".into()),
            status: MemoryStatus::Active,
            access_count: 0,
            created_at: 1,
            updated_at: 1,
        };
        // Valid count increment (`2 cats -> 3 cats`) MUST still pass MERGE!
        let cats_old = make_prof("User owns 2 cats named Mochi and Nori.", &["cats", "Mochi", "Nori"]);
        assert!(passes_profile_merge_retention(
            &cats_old,
            "User adopted a 3rd cat named Yuzu.",
            "User owns 3 cats named Mochi, Nori, and Yuzu."
        ));
        // Dropping an acquisition date (`2023-05-06`) MUST abort MERGE!
        let plants_old = make_prof(
            "User bought a peace lily and a succulent from a nursery on 2023-05-06.",
            &["peace lily", "succulent", "nursery"],
        );
        assert!(!passes_profile_merge_retention(
            &plants_old,
            "User owns a snake plant from sister and balcony basil.",
            "User owns a peace lily, succulent, snake plant from sister, and balcony basil bought from a nursery."
        ));
        // Preserving date as `May 6, 2023` (ISO <-> English month-day reformat) MUST pass!
        assert!(passes_profile_merge_retention(
            &plants_old,
            "User owns a snake plant from sister and balcony basil.",
            "User owns a peace lily and succulent (bought from a nursery on May 6, 2023), plus a snake plant from sister and balcony basil."
        ));
        // Dropping a duration (`5 hours`) or hardware spec (`128GB`) MUST abort MERGE!
        let drive_old = make_prof(
            "User drove 5 hours to Tennessee mountains for camping.",
            &["Tennessee", "camping"],
        );
        assert!(!passes_profile_merge_retention(
            &drive_old,
            "User plans a solo trip with a portable grill.",
            "User went camping in Tennessee mountains and plans a solo trip with a portable grill."
        ));
        let mac_old = make_prof("User runs oMLX on M4 Max 128GB.", &["oMLX", "M4 Max"]);
        assert!(!passes_profile_merge_retention(
            &mac_old,
            "User prefers Rust and uv.",
            "User runs oMLX on M4 Max and prefers Rust and uv."
        ));

        // Boundary collisions MUST NOT falsely match (`May 1` vs `May 15`, `2023-05-06` vs `16 May 2023`, `5 hours` vs `15 hours`, `$50` vs `$500`)
        let may1_old = make_prof("User started yoga on May 1.", &["yoga"]);
        assert!(!passes_profile_merge_retention(
            &may1_old,
            "User goes to yoga studio.",
            "User started yoga on May 15 at the yoga studio."
        ));
        assert!(!passes_profile_merge_retention(
            &plants_old,
            "User owns a snake plant.",
            "User bought a peace lily and succulent from a nursery on 16 May 2023 and owns a snake plant."
        ));
        assert!(!passes_profile_merge_retention(
            &drive_old,
            "User plans a solo trip.",
            "User drove 15 hours to Tennessee mountains for camping and plans a solo trip."
        ));
        let fee_old = make_prof("User pays $50 monthly for gym.", &["gym"]);
        assert!(!passes_profile_merge_retention(
            &fee_old,
            "User lifts weights.",
            "User pays $500 monthly for gym and lifts weights."
        ));

        // Bidirectional date reformats (English <-> ISO <-> D Month YYYY <-> CJK) + hyphenated durations
        let en_date_old = make_prof("User bought peace lily on 6th of May, 2023.", &["peace lily"]);
        assert!(passes_profile_merge_retention(
            &en_date_old,
            "User also owns a fern.",
            "User bought peace lily on 2023-05-06 and also owns a fern."
        ));
        assert!(passes_profile_merge_retention(
            &drive_old,
            "User plans a solo trip.",
            "User took a 5-hour drive to Tennessee mountains for camping and plans a solo trip."
        ));

        // CJK glued durations/dates/specs + CJK single-digit list increment (`2只猫 -> 3只猫`)
        let cjk_cats = make_prof("用户养了2只猫和3只狗，名字是年糕。", &["猫", "狗", "年糕"]);
        assert!(passes_profile_merge_retention(
            &cjk_cats,
            "用户又领养了1只叫麻薯的猫。",
            "用户养了3只猫和3只狗，名字包括年糕和麻薯。"
        ));
        let cjk_mac = make_prof("用户使用M4 Max 128GB电脑运行oMLX。", &["oMLX", "M4 Max"]);
        assert!(passes_profile_merge_retention(
            &cjk_mac,
            "用户偏好Rust和uv。",
            "用户使用M4 Max 128 GB电脑，偏好Rust和uv，运行oMLX。"
        ));
        let cjk_drive = make_prof("用户在2023年5月6日开车5小时去露营。", &["露营"]);
        assert!(!passes_profile_merge_retention(
            &cjk_drive,
            "用户计划独自露营。",
            "用户在2023-05-06去露营，并计划独自露营。"
        ));

        // Dropping a date/duration from `new_detail` MUST also abort MERGE!
        let undated_plants = make_prof("User owns a peace lily and a succulent.", &["peace lily", "succulent"]);
        assert!(!passes_profile_merge_retention(
            &undated_plants,
            "User bought a snake plant on 2023-06-15.",
            "User owns a peace lily, a succulent, and a snake plant."
        ));

        // Decimal durations (`2.5 hours` != `5 hours`, `2.5 hours` == `2.5-hour` == `2.50 hours` == `2.5小时`)
        let dec_drive = make_prof("User drove 2.5 hours to the lake.", &["lake"]);
        assert!(!passes_profile_merge_retention(
            &dec_drive,
            "User goes fishing there.",
            "User drove 5 hours to the lake and goes fishing there."
        ));
        assert!(passes_profile_merge_retention(
            &dec_drive,
            "User goes fishing there.",
            "User took a 2.5-hour drive to the lake and goes fishing there."
        ));

        // Month + comma + duration / count MUST NOT falsely become MonthDay!
        let may_drive = make_prof("User visited mountains in May, 5 hours away.", &["mountains"]);
        assert!(!passes_profile_merge_retention(
            &may_drive,
            "User loves hiking.",
            "User visited mountains in May and loves hiking."
        ));
        let may_cats = make_prof("In May, 2 cats named Mochi and Nori were adopted.", &["cats", "Mochi", "Nori"]);
        assert!(passes_profile_merge_retention(
            &may_cats,
            "User adopted a 3rd cat named Yuzu.",
            "In May, 3 cats named Mochi, Nori, and Yuzu were adopted."
        ));

        // CJK calendar year (`2023年`) enriches cleanly to `2023年5月6日`, and `in 2023` enriches cleanly to `2023-05-06`
        let cjk_yr = make_prof("用户在2023年开始学习Rust。", &["Rust"]);
        assert!(passes_profile_merge_retention(
            &cjk_yr,
            "用户偏好uv工具链。",
            "用户在2023年5月6日开始学习Rust，并偏好uv工具链。"
        ));
        let en_yr = make_prof("User moved to Seattle in 2023.", &["Seattle"]);
        assert!(passes_profile_merge_retention(
            &en_yr,
            "User works remotely.",
            "User moved to Seattle on 2023-05-06 and works remotely."
        ));

        // New-candidate keyword anchor check: dropping a verbatim new keyword MUST abort MERGE!
        assert!(!passes_profile_merge_retention_with_keywords(
            &en_yr,
            "User joined Anthropic as a staff engineer.",
            &["Anthropic".to_string()],
            "User moved to Seattle in 2023 and works as a staff engineer."
        ));
    }

    #[tokio::test]
    async fn sota_pass1_hub_two_tier_date_injection_salience_turns_and_single_digit_tokens() {
        // 1) Single-digit numeric token preservation prevents false intra-window dedup
        let toks_3 = normalized_summary_tokens("User owns 3 cats and 2 dogs.");
        assert!(toks_3.contains("3") && toks_3.contains("2"));
        let toks_plain = normalized_summary_tokens("User owns cats and dogs.");
        assert!(episodic_coverage_ratio(&toks_3, &toks_plain) < 0.85);

        // 2) Salience-aware interior turn selection in profile_mode preserves salient middle turn #5
        let turns_10: Vec<SessionTurn> = (1..=10)
            .map(|i| SessionTurn {
                role: "user".into(),
                content: if i == 5 {
                    "Rachel moved to New York in 2023 and bought a $500 espresso machine [photo caption: NYC apartment].".into()
                } else {
                    format!("Generic greeting chat turn {i}.")
                },
            })
            .collect();
        let all_idx: Vec<usize> = (1..=10).collect();
        let prof_attached = attach_verbatim_turns(
            "Rachel moved to New York and loves espresso.",
            44,
            &turns_10,
            &all_idx,
            None,
            1,
            true,
        );
        assert!(prof_attached.contains("[Turn 1 | user]:"));
        assert!(
            prof_attached.contains("[Turn 5 | user]: Rachel moved to New York"),
            "salience-aware interior selector must keep high-overlap middle turn #5"
        );
        assert!(prof_attached.contains("[Turn 10 | user]:"));

        // 3) Pass-1 Hub-Aware Two-Tier routing (`Pass1HubTwoTier`):
        //    Seed 16 memories sharing hub keyword "Melanie" (df=16 >= 15), only 1 also matches
        //    specific keyword "necklace" (df=1). With tight T_th so flat union > T_th but focused <= T_th,
        //    Pass 1 evaluates `focused` directly via DetailDirect and early-accepts without hitting hub_only!
        let mut cfg = HaroConfig::default();
        cfg.comparison_context_window = 4_000; // T_th = 4_000 * 0.25 = 1_000 tokens
        cfg.enable_conflict_resolution = false;
        cfg.enable_multihop_recall = false;
        cfg.expand_session_siblings = false;
        let mock = Arc::new(ScriptedMockBackend::new(vec![
            // Call 1 (Pass-1 HubTwoTier): select hub "Melanie" (kw_id=1) + specific "necklace" (kw_id=2)
            r#"{"intent": "factual", "clue_axes": [], "keywords": ["Melanie", "necklace"], "kw_ids": [1, 2]}"#,
            // Call 2 (focused DetailDirect): returns the necklace memory with conf 0.92 -> early accept!
            r#"{"matches": [{"id": 16, "confidence": 0.92}]}"#,
            // Call 3 (Zero-LLM Calendar-Date Injection): LLM selects 0 keywords, but query mentions May 2023!
            r#"{"intent": "factual", "clue_axes": [], "keywords": [], "kw_ids": []}"#,
            // Call 4 (DetailDirect over date_candidates): hits memory #16 dated 2023-05-15!
            r#"{"matches": [{"id": 16, "confidence": 0.90}]}"#,
        ]));
        let engine = HaroEngine::in_memory(cfg, mock.clone(), mock.clone()).unwrap();
        let filler = "Detailed conversation about daily routines and hobbies. ".repeat(14);
        for i in 1..=15 {
            engine
                .remember_structured_typed(
                    MemoryKind::Episodic,
                    None,
                    &format!("Melanie day {i}: {filler}"),
                    &format!("Melanie day {i}."),
                    &["Melanie".into()],
                    Some(&format!("s_{i}")),
                    Some("2023-09-01"),
                )
                .unwrap();
        }
        let target = engine
            .remember_structured_typed(
                MemoryKind::Episodic,
                None,
                "Melanie received a handmade turquoise necklace from her grandmother.",
                "Melanie received a turquoise necklace.",
                &["Melanie".into(), "necklace".into()],
                Some("s_16"),
                Some("2023-05-15"),
            )
            .unwrap();
        assert_eq!(target.memory.id, 16);

        let r_hub = engine.recall("Where did Melanie get her necklace?").await.unwrap();
        assert_eq!(r_hub.trace.route, Some(RecallRoute::DetailDirect));
        assert_eq!(r_hub.trace.llm_calls, 2, "must early-accept focused DetailDirect without scanning hub_only");
        assert_eq!(r_hub.memories.len(), 1);
        assert_eq!(r_hub.memories[0].memory_id, 16);

        let r_date = engine
            .recall("(Current date: 2023-10-01) What happened in May 2023?")
            .await
            .unwrap();
        assert_eq!(r_date.trace.route, Some(RecallRoute::DetailDirect));
        assert_eq!(r_date.memories.len(), 1);
        assert_eq!(r_date.memories[0].memory_id, 16);
    }
}
