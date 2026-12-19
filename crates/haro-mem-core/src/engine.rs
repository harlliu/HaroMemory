use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use serde::Deserialize;

use crate::backend::{extract_json_object, CompletionRequest, LlmBackend};
use crate::config::HaroConfig;
use crate::error::{HaroError, Result};
use crate::fallback::run_summary_fallback;
use crate::prefix::{
    build_conflict_resolution_prompt, build_keyword_selection_prompt,
    build_multihop_followup_prompt_with_keywords, build_session_extraction_prompt,
};
use crate::router::{cap_to_main_budget, record_usage, route_candidates};
use crate::storage::MemoryStore;
use crate::sync::OpLogSync;
use crate::tokenizer::estimate_tokens;
use crate::types::{
    BlockKind, CompactionReport, EngineStats, FallbackReason, MemoryRecord, MemoryStatus,
    RecallResponse, RecallTrace, RecalledMemory, RememberRequest, RememberResponse,
    ReturnedGranularity, SessionTurn, StoredMemory, SyncReport,
};

#[derive(Debug, Deserialize)]
struct IngestionExtraction {
    detail: String,
    summary: String,
    #[serde(default)]
    keywords: Vec<String>,
    #[serde(default)]
    turn_indices: Vec<usize>,
}

#[derive(Debug, Deserialize)]
struct SessionExtraction {
    memories: Vec<IngestionExtraction>,
}

#[derive(Debug, Deserialize)]
struct KeywordSelectionResp {
    #[serde(default)]
    kw_ids: Vec<i64>,
    #[serde(default)]
    keywords: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct ConflictDecision {
    idx: usize,
    action: String,
    #[serde(default)]
    supersede_ids: Vec<i64>,
}

#[derive(Debug, Deserialize)]
struct ConflictResolutionResp {
    #[serde(default)]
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
        // Guard against zero block limits that would seal 1-entry blocks on every insert
        config.keyword_block_token_limit = config.keyword_block_token_limit.max(16);
        config.summary_block_token_limit = config.summary_block_token_limit.max(16);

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
                    config.keyword_block_token_limit,
                    config.summary_block_token_limit,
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
            self.config.keyword_block_token_limit,
            self.config.summary_block_token_limit,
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
                self.config.keyword_block_token_limit,
                self.config.summary_block_token_limit,
                false,
            );
        }
    }

    /// Primary LLM-backed ingestion API:
    /// Partitions a multi-turn conversation (or single raw text note via `RememberRequest::from_text`)
    /// into focused windows, extracts N self-contained atomic 3-layer memories (detail, summary,
    /// keywords with controlled vocabulary alignment) with optional `session_time` date anchoring,
    /// and appends strictly to prefix tails without invalidating historical KV caches.
    pub async fn remember(&self, req: &RememberRequest) -> Result<RememberResponse> {
        self.remember_inner(req, &HashSet::new()).await
    }

    async fn remember_inner(
        &self,
        req: &RememberRequest,
        exclude_conflict_ids: &HashSet<i64>,
    ) -> Result<RememberResponse> {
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

        let mut stored: Vec<StoredMemory> = Vec::new();
        let mut same_call_ids: HashSet<i64> = HashSet::new();
        let mut total_new_keywords = 0usize;
        let mut superseded_ids: Vec<i64> = Vec::new();
        let mut skipped_duplicates = 0usize;

        for (win_idx, window) in windows.into_iter().enumerate() {
            if stored.len() >= max_memories {
                break;
            }
            let remaining = max_memories - stored.len();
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

            let items: Vec<IngestionExtraction> = match extract_json_object(&resp.text) {
                Ok(val) => {
                    if let Ok(batch) = serde_json::from_value::<SessionExtraction>(val.clone()) {
                        batch.memories
                    } else if let Ok(single) = serde_json::from_value::<IngestionExtraction>(val) {
                        vec![single]
                    } else {
                        Vec::new()
                    }
                }
                Err(_) => Vec::new(),
            };

            let date_anchor = req
                .session_time
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty());

            // Stage normalized candidate memories for this window
            let valid_items_in_window = items
                .iter()
                .filter(|item| !item.detail.trim().is_empty() && !item.summary.trim().is_empty())
                .count();
            let mut prepared: Vec<(String, String, Vec<String>)> = Vec::new();
            for item in items {
                if stored.len() + prepared.len() >= max_memories
                    || (windows_left > 1 && prepared.len() >= per_window_cap)
                {
                    break;
                }
                let raw_detail = item.detail.trim();
                let raw_summary = item.summary.trim();
                if raw_detail.is_empty() || raw_summary.is_empty() {
                    continue;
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
                prepared.push((detail, summary, kws));
            }

            // Optional write-time batch conflict resolution (ADD / UPDATE / SKIP with LSM tombstones).
            // Zero LLM overhead when no >=2 keyword overlap exists with existing active memories!
            let mut decisions_map: HashMap<usize, ConflictDecision> = HashMap::new();
            if self.config.enable_conflict_resolution && !prepared.is_empty() {
                let mut existing_by_id: HashMap<i64, (MemoryRecord, usize)> = HashMap::new();
                let mut overlapping_idxs: Vec<usize> = Vec::new();

                for (idx, (_, _, kws)) in prepared.iter().enumerate() {
                    const MIN_CONFLICT_OVERLAP: usize = 2;
                    if kws.len() < MIN_CONFLICT_OVERLAP {
                        continue;
                    }
                    if let Ok(hits) =
                        self.store
                            .lookup_memories_by_keywords(&self.config.namespace, &[], kws)
                    {
                        let mut cand_hits: Vec<(MemoryRecord, usize)> = hits
                            .into_iter()
                            .filter(|(rec, overlap)| {
                                if *overlap < MIN_CONFLICT_OVERLAP
                                    || exclude_conflict_ids.contains(&rec.id)
                                    || same_call_ids.contains(&rec.id)
                                {
                                    return false;
                                }
                                if let (Some(req_sid), Some(rec_sid)) =
                                    (req.source_id.as_deref(), rec.source_id.as_deref())
                                {
                                    if req_sid == rec_sid {
                                        return false;
                                    }
                                }
                                true
                            })
                            .collect();
                        if !cand_hits.is_empty() {
                            // Keep top-4 per candidate so one high-overlap domain never crowds out another
                            cand_hits.sort_by(|a, b| {
                                let ts_a = a.0.event_time.as_deref().and_then(parse_event_time_key);
                                let ts_b = b.0.event_time.as_deref().and_then(parse_event_time_key);
                                b.1.cmp(&a.1)
                                    .then_with(|| ts_b.cmp(&ts_a))
                                    .then_with(|| b.0.created_at.cmp(&a.0.created_at))
                                    .then_with(|| b.0.id.cmp(&a.0.id))
                            });
                            overlapping_idxs.push(idx);
                            for (rec, overlap) in cand_hits.into_iter().take(4) {
                                existing_by_id
                                    .entry(rec.id)
                                    .and_modify(|e| {
                                        if overlap > e.1 {
                                            e.1 = overlap;
                                        }
                                    })
                                    .or_insert((rec, overlap));
                            }
                        }
                    }
                }

                if !overlapping_idxs.is_empty() && !existing_by_id.is_empty() {
                    let mut existing_vec: Vec<(MemoryRecord, usize)> =
                        existing_by_id.into_values().collect();
                    existing_vec.sort_by(|a, b| {
                        let ts_a = a.0.event_time.as_deref().and_then(parse_event_time_key);
                        let ts_b = b.0.event_time.as_deref().and_then(parse_event_time_key);
                        b.1.cmp(&a.1)
                            .then_with(|| ts_b.cmp(&ts_a))
                            .then_with(|| b.0.created_at.cmp(&a.0.created_at))
                            .then_with(|| b.0.id.cmp(&a.0.id))
                    });
                    let existing_top: Vec<MemoryRecord> =
                        existing_vec.into_iter().take(16).map(|(r, _)| r).collect();
                    let existing_ts_by_id: HashMap<i64, Option<EventTimeKey>> = existing_top
                        .iter()
                        .map(|r| (r.id, r.event_time.as_deref().and_then(parse_event_time_key)))
                        .collect();

                    let valid_cand_idxs: HashSet<usize> =
                        overlapping_idxs.iter().copied().collect();
                    let cand_ts_key = date_anchor.and_then(parse_event_time_key);
                    let ts_str = date_anchor.unwrap_or("");
                    let cand_refs: Vec<(usize, &str, &str)> = overlapping_idxs
                        .iter()
                        .map(|&i| (i, ts_str, prepared[i].1.as_str()))
                        .collect();

                    let (csys, cusr) = build_conflict_resolution_prompt(&cand_refs, &existing_top);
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

            for (idx, (detail, summary, kws)) in prepared.into_iter().enumerate() {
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

                let rec_resp = if !to_supersede.is_empty() {
                    let item_started = Instant::now();
                    let (superseded, memory, new_keywords_appended, sealed_summary_block_id) =
                        self.store.supersede_and_insert_memory_atomic(
                            &self.config.namespace,
                            &self.config.model_version,
                            &to_supersede,
                            &detail,
                            &summary,
                            &kws,
                            req.source_id.as_deref(),
                            date_anchor,
                            self.config.keyword_block_token_limit,
                            self.config.summary_block_token_limit,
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
                    self.remember_structured_inner(
                        &detail,
                        &summary,
                        &kws,
                        req.source_id.as_deref(),
                        date_anchor,
                        Instant::now(),
                    )?
                };
                same_call_ids.insert(rec_resp.memory.id);
                total_new_keywords += rec_resp.new_keywords_appended.len();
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
        self.pull_remote_if_enabled();
        self.remember_structured_inner(detail, summary, keywords, None, None, Instant::now())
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
        self.pull_remote_if_enabled();
        self.remember_structured_inner(
            detail,
            summary,
            keywords,
            source_id,
            event_time,
            Instant::now(),
        )
    }

    fn remember_structured_inner(
        &self,
        detail: &str,
        summary: &str,
        keywords: &[String],
        source_id: Option<&str>,
        event_time: Option<&str>,
        started: Instant,
    ) -> Result<StoredMemory> {
        let (memory, new_keywords_appended, sealed_summary_block_id) = self.store.insert_memory(
            &self.config.namespace,
            &self.config.model_version,
            detail,
            summary,
            keywords,
            source_id,
            event_time,
            self.config.keyword_block_token_limit,
            self.config.summary_block_token_limit,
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
    /// 1) Prefix-KV-cached semantic keyword selection across keyword block(s) ordered by recent hit rate
    /// 2) Exact inverted-index DB lookup + return-size-driven adaptive granularity routing
    /// 3) Automatic fallback to chunked sealed-block prefix-KV-cached summary scan on 0 keywords,
    ///    0 DB hits, or false-positive rejection
    /// 4) Optional 1-hop iterative multi-hop / aggregation follow-up reusing the cached keyword prefix
    pub async fn recall(&self, query_text: &str) -> Result<RecallResponse> {
        self.pull_remote_if_enabled();
        let started = Instant::now();
        let mut trace = RecallTrace {
            fallback_reason: Some(FallbackReason::None),
            ..Default::default()
        };

        let mut memories = self
            .recall_single_pass(query_text, query_text, &mut trace)
            .await?;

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
        let max_out = self.config.max_output_tokens.max(512);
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
                    max_tokens: max_out,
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

                                // Execute Pass 2 (reuses cached Global Keyword Pool Prefix KV!):
                                // keyword routing focuses on `followup`, while relevance filtering
                                // preserves the original query's constraints alongside `followup`.
                                let pass1_was_non_empty = !memories.is_empty();
                                let pass2_relevance_query =
                                    format!("{query_text}\n[Follow-up search focus: {followup}]");
                                let mut hop2_trace = RecallTrace {
                                    fallback_reason: Some(FallbackReason::None),
                                    ..Default::default()
                                };
                                if let Ok(extra) = self
                                    .recall_single_pass(
                                        &followup,
                                        &pass2_relevance_query,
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
                                    if !pass1_was_non_empty && !extra.is_empty() && hop2_trace.route.is_some() {
                                        trace.route = hop2_trace.route;
                                    }
                                    for kw in hop2_trace.selected_keywords {
                                        if !trace.selected_keywords.contains(&kw) {
                                            trace.selected_keywords.push(kw);
                                        }
                                    }

                                    // Merge & deduplicate by memory_id (keep max confidence AND richer payload)
                                    let mut merged: HashMap<i64, RecalledMemory> = memories
                                        .into_iter()
                                        .map(|m| (m.memory_id, m))
                                        .collect();
                                    for mut m in extra {
                                        if pass1_was_non_empty {
                                            m.confidence *= 0.95;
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
                                    let mut merged_vec: Vec<RecalledMemory> =
                                        merged.into_values().collect();
                                    merged_vec.sort_by(|a, b| {
                                        b.confidence
                                            .partial_cmp(&a.confidence)
                                            .unwrap_or(std::cmp::Ordering::Equal)
                                            .then_with(|| a.memory_id.cmp(&b.memory_id))
                                    });
                                    memories = cap_to_main_budget(
                                        merged_vec,
                                        self.config.main_model_injection_budget,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        // Step 5: Zero-LLM Active Session Sibling Expansion (strictly after Pass 1+2 merge,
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

    async fn recall_single_pass(
        &self,
        keyword_query: &str,
        relevance_query: &str,
        trace: &mut RecallTrace,
    ) -> Result<Vec<RecalledMemory>> {
        // Step 1: Prefix-KV-cached semantic keyword selection
        let mut kw_blocks = self.store.list_blocks(
            &self.config.namespace,
            BlockKind::Keyword,
            self.config.hit_rate_window_queries,
            self.config.active_block_cold_start_boost,
        )?;

        // Order keyword blocks by recent query memory hit rate descending
        kw_blocks.sort_by(|a, b| {
            b.recent_hit_rate
                .partial_cmp(&a.recent_hit_rate)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.block_id.cmp(&b.block_id))
        });

        let mut selected_kw_ids: Vec<i64> = Vec::new();
        let mut selected_kw_texts: Vec<String> = Vec::new();
        let mut resolved_kw_texts: Vec<String> = Vec::new();
        let max_out = self.config.max_output_tokens.max(512);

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
                    max_tokens: max_out,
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

                    let mut matched_by_text = false;
                    for raw_text in &parsed.keywords {
                        let norm = raw_text.trim().to_lowercase();
                        if norm.is_empty() {
                            continue;
                        }
                        if let Some(&(kid, canon)) = norm_to_entry.get(&norm) {
                            matched_by_text = true;
                            if !selected_kw_ids.contains(&kid) {
                                selected_kw_ids.push(kid);
                            }
                            if !resolved_kw_texts.iter().any(|s| s == canon) {
                                resolved_kw_texts.push(canon.to_string());
                            }
                        } else {
                            selected_kw_texts.push(raw_text.clone());
                        }
                    }
                    // Validate `kw_ids` against this block; if exact keyword texts already matched,
                    // only trust block-valid IDs to avoid off-by-one integer hallucinations.
                    for kid in parsed.kw_ids {
                        if let Some(&canon) = id_to_text.get(&kid) {
                            if !matched_by_text || parsed.keywords.is_empty() {
                                if !selected_kw_ids.contains(&kid) {
                                    selected_kw_ids.push(kid);
                                }
                                if !resolved_kw_texts.iter().any(|s| s == canon) {
                                    resolved_kw_texts.push(canon.to_string());
                                }
                            } else if !selected_kw_ids.contains(&kid)
                                && parsed
                                    .keywords
                                    .iter()
                                    .any(|t| t.trim().eq_ignore_ascii_case(canon))
                            {
                                selected_kw_ids.push(kid);
                            }
                        }
                    }
                }
            }
        }

        trace.selected_keywords = if !resolved_kw_texts.is_empty() {
            resolved_kw_texts
        } else {
            selected_kw_texts.clone()
        };

        // Step 2: Check keyword selection & DB hits -> Adaptive Granularity Router
        let memories = if selected_kw_ids.is_empty() && selected_kw_texts.is_empty() {
            trace.fallback_reason = Some(FallbackReason::NoKeywordsSelected);
            run_summary_fallback(
                &self.config,
                &self.store,
                &self.comparison_backend,
                relevance_query,
                trace,
            )
            .await?
        } else {
            let candidates = self.store.lookup_memories_by_keywords(
                &self.config.namespace,
                &selected_kw_ids,
                &selected_kw_texts,
            )?;

            if candidates.is_empty() {
                trace.fallback_reason = Some(FallbackReason::NoDatabaseHits);
                run_summary_fallback(
                    &self.config,
                    &self.store,
                    &self.comparison_backend,
                    relevance_query,
                    trace,
                )
                .await?
            } else {
                let routed = route_candidates(
                    &self.config,
                    &self.comparison_backend,
                    relevance_query,
                    candidates,
                    trace,
                )
                .await?;

                if routed.is_empty() {
                    // False-positive rollback -> chunked summary fallback!
                    trace.fallback_reason = Some(FallbackReason::FalsePositiveRejected);
                    run_summary_fallback(
                        &self.config,
                        &self.store,
                        &self.comparison_backend,
                        relevance_query,
                        trace,
                    )
                    .await?
                } else {
                    routed
                }
            }
        };

        Ok(memories)
    }

    /// Zero-LLM two-tier active session sibling expansion:
    /// Keeps ALL primary hits intact, then uses up to half of `main_model_injection_budget`
    /// (within remaining budget) to attach unseen active sibling memories from the top 3
    /// recalled sessions (`source_id`), ordered by proximity to the primary hit and deduplicating
    /// already-injected verbatim turn excerpts. Skips coarse project tags (`> 12` active memories).
    fn expand_active_session_siblings(
        &self,
        mut primaries: Vec<RecalledMemory>,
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

        let min_parent_conf = (self.config.min_relevance_confidence + 0.1).min(0.6);
        let mut seen_ids: HashSet<i64> = primaries.iter().map(|m| m.memory_id).collect();
        // Track (source_id, best_conf, primary_memory_ids, already_attached_turn_headers)
        let mut top_sources: Vec<(String, f32, Vec<i64>, HashSet<String>)> = Vec::new();
        for m in &primaries {
            if m.confidence < min_parent_conf {
                continue;
            }
            let Some(sid) = m.source_id.as_deref().map(str::trim).filter(|s| !s.is_empty()) else {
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
                top_sources.push((sid.to_string(), m.confidence, vec![m.memory_id], turn_headers));
            }
        }
        top_sources.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        top_sources.truncate(MAX_SESSIONS_TO_EXPAND);

        let mut sibling_used = 0usize;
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
            // Prefer immediate neighbors of the recalled primary memory IDs over distant turns
            rows.sort_by_key(|r| {
                let min_dist = primary_ids
                    .iter()
                    .map(|&pid| (r.id - pid).abs())
                    .min()
                    .unwrap_or(i64::MAX);
                (min_dist, r.id)
            });

            let damped_conf = (parent_conf * 0.75).min(0.65);
            let mut added_for_session = 0usize;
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
                primaries.push(RecalledMemory {
                    memory_id: rec.id,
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
        }
        primaries
    }

    /// Logical update (LSM-style, two-phase atomic):
    /// 1) Verifies `old_memory_id` exists and runs LLM extraction outside any DB write lock.
    /// 2) Commits the old `superseded` tombstone AND all new replacement inserts inside a SINGLE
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

        let mut prepared: Vec<(String, String, Vec<String>)> = Vec::new();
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

            let items: Vec<IngestionExtraction> = match extract_json_object(&resp.text) {
                Ok(val) => {
                    if let Ok(batch) = serde_json::from_value::<SessionExtraction>(val.clone()) {
                        batch.memories
                    } else if let Ok(single) = serde_json::from_value::<IngestionExtraction>(val) {
                        vec![single]
                    } else {
                        Vec::new()
                    }
                }
                Err(_) => Vec::new(),
            };

            let valid_items_in_window = items
                .iter()
                .filter(|item| !item.detail.trim().is_empty() && !item.summary.trim().is_empty())
                .count();
            for item in items {
                if prepared.len() >= max_memories {
                    break;
                }
                let raw_detail = item.detail.trim();
                let raw_summary = item.summary.trim();
                if raw_detail.is_empty() || raw_summary.is_empty() {
                    continue;
                }
                let base_detail = prepend_date_anchor(raw_detail, existing_date);
                let detail = attach_verbatim_turns(
                    &base_detail,
                    raw_detail.chars().count(),
                    &req.turns,
                    &item.turn_indices,
                    Some((window.start_turn, window.end_turn)),
                    valid_items_in_window,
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
                prepared.push((detail, summary, kws));
            }
        }

        if prepared.is_empty() {
            return Err(HaroError::ModelParse(format!(
                "update aborted: LLM extracted 0 replacement memories for memory_id={old_memory_id}"
            )));
        }

        // Phase 2: Commit old tombstone + all replacement inserts in ONE atomic SQLite transaction
        let (old_uuid, inserted) = self.store.replace_memory_atomic(
            &self.config.namespace,
            &self.config.model_version,
            old_memory_id,
            &prepared,
            existing.source_id.as_deref(),
            existing.event_time.as_deref(),
            self.config.keyword_block_token_limit,
            self.config.summary_block_token_limit,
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

/// Append deduplicated, sorted verbatim source turns (1-based `turn_indices`) onto Layer 1
/// (`detail_content`) so fine-grained entities, assistant lists, and passing mentions survive
/// lossless while Layer 2 (`summary`) and Layer 3 (`keywords`) remain ultra-compact.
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
    if uniq.is_empty() {
        return base_detail.to_string();
    }

    // Preserve full conversational turns & long assistant recommendation lists (up to 6,500 chars
    // total per atomic memory) while strictly budgeting wrapper overhead so Turn 2+ assistant
    // replies are NEVER dropped!
    let mut excerpt = String::new();
    let mut remaining_chars = 6_500usize;
    for idx in uniq.into_iter().take(4) {
        let t = &turns[idx - 1];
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
        let tail_cap = 800.min(avail / 5);
        let head_cap = 4_500.min(avail.saturating_sub(tail_cap));
        let clipped = trim_middle_chars(trimmed, head_cap, tail_cap);
        let line = format!("{header}{clipped}\n");
        let line_chars = line.chars().count();
        excerpt.push_str(&line);
        remaining_chars = remaining_chars.saturating_sub(line_chars);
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
        );
        assert!(long_out.contains("Source turns:"));
    }

    #[test]
    fn cap_to_main_budget_degrades_gracefully_without_dropping_aggregation_hits() {
        let mk = |id: i64| RecalledMemory {
            memory_id: id,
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
}
