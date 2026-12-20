use std::collections::{hash_map::Entry, HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use serde::Deserialize;

use crate::backend::{extract_json_object, CompletionRequest, LlmBackend, TokenUsage};
use crate::config::{HaroConfig, TraversalMode};
use crate::error::Result;
use crate::prefix::{
    build_block_manifest_routing_prompt, build_profile_block_scan_prompt,
    build_summary_block_scan_prompt_with_cues,
};
use crate::router::record_usage;
use crate::storage::MemoryStore;
use crate::sync::fnv1a_64_bytes;
use crate::tokenizer::estimate_tokens;
use crate::types::{
    BlockKind, BlockMetadata, RecallRoute, RecallTrace, RecalledMemory, ReturnedGranularity,
};

#[derive(Debug, Deserialize)]
struct BlockMatchItem {
    id: i64,
    #[serde(default = "default_conf")]
    confidence: f32,
}

#[derive(Debug, Deserialize)]
struct BlockMatchResp {
    #[serde(default)]
    matches: Vec<BlockMatchItem>,
}

fn deserialize_manifest_block_ids<'de, D>(
    deserializer: D,
) -> std::result::Result<Vec<i64>, D::Error>
where
    D: serde::Deserializer<'de>,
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

#[derive(Debug, Deserialize)]
struct ManifestRouteResp {
    #[serde(default, deserialize_with = "deserialize_manifest_block_ids")]
    block_ids: Vec<i64>,
}

fn default_conf() -> f32 {
    0.75
}

/// Options controlling `run_summary_fallback_with_options`.
#[derive(Debug, Clone)]
pub struct SummaryScanOptions {
    /// When `true` (Channel C aggregation sweep), ignore `early_stop_confidence` and
    /// `target_count` while honoring `max_blocks`, `timeout_ms`, and `base_detail`-measured
    /// `max_context_tokens`.
    pub exhaustive: bool,
    /// Minimum relevance confidence to accept a block match.
    pub min_confidence: f32,
    /// Optional cap on how many scheduled blocks to scan (truncated *before* loading payloads).
    pub max_blocks: Option<usize>,
    /// Whether to set `trace.route = Some(RecallRoute::SummaryFallbackScan)`.
    /// Set `false` on supplemental Channel C sweeps so Channel A's route is preserved.
    pub override_trace_route: bool,
    /// Optional explicit ordered subset of `block_id`s to scan (e.g., uncovered blocks / manifest selection).
    pub allowed_block_ids: Option<Vec<i64>>,
}

/// Output of `run_summary_fallback_with_options`.
#[derive(Debug, Default, Clone)]
pub struct SummaryScanOutput {
    pub memories: Vec<RecalledMemory>,
    /// True iff at least one scheduled non-empty block existed AND 100% of scheduled blocks
    /// completed without `max_blocks` truncation, `timeout_ms`, or `BudgetEarlyStop`.
    pub scanned_all_scheduled: bool,
}

fn base_detail_tokens(detail: &str) -> usize {
    let base = detail.split("\nSource turns:\n").next().unwrap_or(detail);
    estimate_tokens(base)
}

type BlockScanPayload = (i64, String, String, HashSet<i64>);

/// Select up to `sealed_slots` uncovered sealed summary block IDs at 10K+ scale using the
/// 1-call query-invariant KV-cached `<block_manifest>` router, with automatic context-window
/// overflow protection and deterministic `(keyword_overlap DESC, recent_hit_rate DESC, block_id DESC)`
/// backfill.
#[allow(clippy::too_many_arguments)]
pub async fn select_sealed_blocks_via_manifest(
    config: &HaroConfig,
    store: &MemoryStore,
    backend: &Arc<dyn LlmBackend>,
    query_text: &str,
    clue_axes: &[String],
    selected_kw_ids: &[i64],
    uncovered_sealed: &[BlockMetadata],
    sealed_slots: usize,
    trace: &mut RecallTrace,
) -> Result<Vec<i64>> {
    if sealed_slots == 0 || uncovered_sealed.is_empty() {
        return Ok(Vec::new());
    }
    if uncovered_sealed.len() <= sealed_slots {
        return Ok(uncovered_sealed.iter().map(|b| b.block_id).collect());
    }

    let uncovered_set: HashSet<i64> = uncovered_sealed.iter().map(|b| b.block_id).collect();
    let mut chosen: Vec<i64> = Vec::with_capacity(sealed_slots);
    let mut chosen_set: HashSet<i64> = HashSet::new();

    // Build query-invariant <block_manifest> over ALL sealed summary blocks (ORDER BY block_id ASC).
    let all_sealed = store.all_sealed_summary_block_manifests(&config.namespace, 20)?;
    if !all_sealed.is_empty() {
        let already_covered_ids: Vec<i64> = all_sealed
            .iter()
            .map(|m| m.block_id)
            .filter(|bid| !uncovered_set.contains(bid))
            .collect();
        let (manifest_prefix, manifest_suffix) = build_block_manifest_routing_prompt(
            &all_sealed,
            query_text,
            clue_axes,
            &already_covered_ids,
            sealed_slots,
        );
        let class_max_out = config.classification_max_output_tokens();
        let manifest_budget = config
            .comparison_context_window
            .saturating_sub(class_max_out + estimate_tokens(&manifest_suffix) + 256);

        if estimate_tokens(&manifest_prefix) <= manifest_budget {
            let max_sealed_bid = all_sealed.last().map(|m| m.block_id).unwrap_or(0);
            let hash = fnv1a_64_bytes(manifest_prefix.as_bytes());
            let cache_key = format!(
                "{}:block_manifest:{}:{}:{:016x}:{}",
                config.namespace,
                all_sealed.len(),
                max_sealed_bid,
                hash,
                config.model_version
            );
            if let Ok(resp) = backend
                .complete(CompletionRequest {
                    system_prefix: manifest_prefix,
                    user_suffix: manifest_suffix,
                    prefix_cache_key: Some(cache_key),
                    temperature: 0.0,
                    max_tokens: class_max_out,
                })
                .await
            {
                record_usage(trace, &resp.usage);
                if let Ok(val) = extract_json_object(&resp.text) {
                    if let Ok(parsed) = serde_json::from_value::<ManifestRouteResp>(val) {
                        for bid in parsed.block_ids {
                            if uncovered_set.contains(&bid) && chosen_set.insert(bid) {
                                chosen.push(bid);
                                if chosen.len() >= sealed_slots {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Deterministic backfill if manifest exceeded budget, failed, or returned < sealed_slots IDs.
    if chosen.len() < sealed_slots {
        let kw_overlap = store
            .block_keyword_id_overlap(&config.namespace, selected_kw_ids)
            .unwrap_or_default();
        let mut remaining: Vec<&BlockMetadata> = uncovered_sealed
            .iter()
            .filter(|b| !chosen_set.contains(&b.block_id))
            .collect();
        remaining.sort_by(|a, b| {
            let oa = kw_overlap.get(&a.block_id).copied().unwrap_or(0);
            let ob = kw_overlap.get(&b.block_id).copied().unwrap_or(0);
            ob.cmp(&oa)
                .then_with(|| {
                    b.recent_hit_rate
                        .partial_cmp(&a.recent_hit_rate)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| b.block_id.cmp(&a.block_id))
        });
        for blk in remaining {
            if chosen.len() >= sealed_slots {
                break;
            }
            if chosen_set.insert(blk.block_id) {
                chosen.push(blk.block_id);
            }
        }
    }

    Ok(chosen)
}

/// Chunked Sealed-Block Prefix-KV-Cached Summary Fallback Engine (Patent Claim 1, 3, 5):
/// 1) Orders summary blocks by recent sliding-window hit rate H(Bi) descending (never mutating block contents!)
/// 2) Evaluates each block independently as `[Second Fixed Prefix: Summary Block Bi] + [Dynamic Suffix: Query]`
/// 3) Supports dual completion modes:
///    - `FullRecall`: scans all blocks, triggers async prefetch for next cold block while hot block computes,
///      and respects optional `timeout_ms` latency circuit breaker
///    - `BudgetEarlyStop`: stops once `target_count`, `max_context_tokens`, or `early_stop_confidence` is met
/// 4) Filters matched IDs through SQLite tombstone check to guarantee zero stale reads from immutable sealed blocks!
pub async fn run_summary_fallback(
    config: &HaroConfig,
    store: &MemoryStore,
    backend: &Arc<dyn LlmBackend>,
    query_text: &str,
    clue_axes: &[String],
    trace: &mut RecallTrace,
) -> Result<Vec<RecalledMemory>> {
    let out = run_summary_fallback_with_options(
        config,
        store,
        backend,
        query_text,
        clue_axes,
        trace,
        &SummaryScanOptions {
            exhaustive: false,
            min_confidence: config.min_relevance_confidence,
            max_blocks: None,
            override_trace_route: true,
            allowed_block_ids: None,
        },
    )
    .await?;
    Ok(out.memories)
}

/// Parameterized SummaryBlock prefix-KV-cached scanner shared by Phase 5 fallback and Channel C
/// bounded supplemental `Aggregation` sweeps.
pub async fn run_summary_fallback_with_options(
    config: &HaroConfig,
    store: &MemoryStore,
    backend: &Arc<dyn LlmBackend>,
    query_text: &str,
    clue_axes: &[String],
    trace: &mut RecallTrace,
    opts: &SummaryScanOptions,
) -> Result<SummaryScanOutput> {
    if opts.override_trace_route {
        trace.route = Some(RecallRoute::SummaryFallbackScan);
    }

    let mut blocks = store.list_blocks(
        &config.namespace,
        BlockKind::Summary,
        config.hit_rate_window_queries,
        config.active_block_cold_start_boost,
    )?;

    if blocks.is_empty() {
        return Ok(SummaryScanOutput::default());
    }

    // Skip 100%-tombstoned blocks without wasting LLM calls (zero KV prefix mutation).
    let active_by_block = store.active_episodic_ids_by_block(&config.namespace)?;
    blocks.retain(|b| {
        active_by_block
            .get(&b.block_id)
            .is_some_and(|ids| !ids.is_empty())
    });
    if blocks.is_empty() {
        return Ok(SummaryScanOutput::default());
    }

    // If caller supplied an explicit ordered allow-list (e.g. active_tail + manifest selection),
    // restrict to those blocks and preserve caller order; otherwise sort by hit rate DESC, newest first.
    if let Some(ref allowed) = opts.allowed_block_ids {
        let rank: HashMap<i64, usize> = allowed
            .iter()
            .enumerate()
            .map(|(idx, &bid)| (bid, idx))
            .collect();
        blocks.retain(|b| rank.contains_key(&b.block_id));
        blocks.sort_by_key(|b| rank.get(&b.block_id).copied().unwrap_or(usize::MAX));
    } else {
        blocks.sort_by(|a, b| {
            b.recent_hit_rate
                .partial_cmp(&a.recent_hit_rate)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.block_id.cmp(&a.block_id))
        });
    }

    if blocks.is_empty() {
        return Ok(SummaryScanOutput::default());
    }

    // Truncate BEFORE loading any summary payloads from SQLite.
    let mut truncated_by_max_blocks = false;
    if let Some(limit) = opts.max_blocks {
        if limit == 0 {
            return Ok(SummaryScanOutput::default());
        }
        if blocks.len() > limit {
            blocks.truncate(limit);
            truncated_by_max_blocks = true;
        }
    }

    let load_block_payload = |bid: i64| -> Result<Option<BlockScanPayload>> {
        let summaries = store.summaries_in_block(&config.namespace, bid)?;
        if summaries.is_empty() {
            return Ok(None);
        }
        let block_ids: HashSet<i64> = summaries.iter().map(|(id, _)| *id).collect();
        let (prefix, suffix) =
            build_summary_block_scan_prompt_with_cues(&summaries, query_text, clue_axes);
        Ok(Some((bid, prefix, suffix, block_ids)))
    };

    let started = Instant::now();
    let mut matched_scores: HashMap<i64, f32> = HashMap::new();
    let mut accumulated_tokens = 0usize;
    let max_out = config.classification_max_output_tokens();
    let min_conf = opts.min_confidence;

    // Lazy payload loading: hold at most current block + 1 lookahead block for prefetch_prefix.
    let mut next_payload: Option<BlockScanPayload> = None;
    let mut timed_out_here = false;
    let mut early_stopped_here = false;
    let mut scanned_any = false;
    let scheduled_len = blocks.len();

    for idx in 0..scheduled_len {
        if let TraversalMode::FullRecall {
            timeout_ms: Some(limit_ms),
        } = config.fallback_mode
        {
            if scanned_any && (started.elapsed().as_millis() as u64) >= limit_ms {
                trace.timed_out = true;
                timed_out_here = true;
                break;
            }
        }

        let current = match next_payload.take() {
            Some(p) => Some(p),
            None => load_block_payload(blocks[idx].block_id)?,
        };
        let Some((bid, prefix, suffix, block_ids)) = current else {
            continue;
        };

        // Preload just the immediate next block (idx + 1) to overlap cold-block prefetch I/O.
        if idx + 1 < scheduled_len {
            next_payload = load_block_payload(blocks[idx + 1].block_id)?;
            if let Some((next_bid, ref next_prefix, _, _)) = next_payload {
                let next_key = format!(
                    "{}:summary_block:{}:{}",
                    config.namespace, next_bid, config.model_version
                );
                backend.prefetch_prefix(&next_key, next_prefix).await;
            }
        }

        let cache_key = format!(
            "{}:summary_block:{}:{}",
            config.namespace, bid, config.model_version
        );

        scanned_any = true;
        trace.blocks_scanned += 1;
        let resp = backend
            .complete(CompletionRequest {
                system_prefix: prefix,
                user_suffix: suffix,
                prefix_cache_key: Some(cache_key),
                temperature: 0.0,
                max_tokens: max_out,
            })
            .await?;
        record_usage(trace, &resp.usage);

        let mut hit_early_stop_conf = false;
        if let Ok(val) = extract_json_object(&resp.text) {
            if let Ok(parsed) = serde_json::from_value::<BlockMatchResp>(val) {
                // Restrict matches strictly to IDs present in this block and filter tombstones via SQLite
                let cand_ids: Vec<i64> = parsed
                    .matches
                    .iter()
                    .filter(|m| {
                        m.confidence.is_finite()
                            && m.confidence.clamp(0.0, 1.0) >= min_conf
                            && block_ids.contains(&m.id)
                    })
                    .map(|m| m.id)
                    .collect();
                let active_recs = store.fetch_active_memories(&config.namespace, &cand_ids)?;
                let active_map: HashMap<i64, usize> = active_recs
                    .iter()
                    .map(|r| (r.id, base_detail_tokens(&r.detail_content)))
                    .collect();

                for mut item in parsed.matches {
                    if !item.confidence.is_finite() {
                        continue;
                    }
                    item.confidence = item.confidence.clamp(0.0, 1.0);
                    if item.confidence >= min_conf && block_ids.contains(&item.id) {
                        if let Some(&toks) = active_map.get(&item.id) {
                            match matched_scores.entry(item.id) {
                                Entry::Vacant(v) => {
                                    accumulated_tokens += toks;
                                    v.insert(item.confidence);
                                }
                                Entry::Occupied(mut o) => {
                                    if item.confidence > *o.get() {
                                        *o.get_mut() = item.confidence;
                                    }
                                }
                            }
                            if !opts.exhaustive {
                                if let TraversalMode::BudgetEarlyStop {
                                    early_stop_confidence,
                                    ..
                                } = config.fallback_mode
                                {
                                    if item.confidence >= early_stop_confidence {
                                        hit_early_stop_conf = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if let TraversalMode::BudgetEarlyStop {
            target_count,
            max_context_tokens,
            ..
        } = config.fallback_mode
        {
            let should_stop = if opts.exhaustive {
                // Under exhaustive Channel C sweeps, ignore single-hit confidence and target_count,
                // while retaining base_detail-measured max_context_tokens as a hard mobile/oMLX circuit breaker.
                max_context_tokens > 0 && accumulated_tokens >= max_context_tokens
            } else {
                hit_early_stop_conf
                    || (target_count > 0 && matched_scores.len() >= target_count)
                    || (max_context_tokens > 0 && accumulated_tokens >= max_context_tokens)
            };
            // Only mark early_stopped when there are genuinely unscanned blocks remaining.
            if should_stop && idx + 1 < scheduled_len {
                trace.early_stopped = true;
                early_stopped_here = true;
                break;
            }
        }
    }

    let scanned_all_scheduled =
        scanned_any && !truncated_by_max_blocks && !timed_out_here && !early_stopped_here;

    if matched_scores.is_empty() {
        return Ok(SummaryScanOutput {
            memories: Vec::new(),
            scanned_all_scheduled,
        });
    }

    let ids: Vec<i64> = matched_scores.keys().copied().collect();
    let active_records = store.fetch_active_memories(&config.namespace, &ids)?;

    let mut out: Vec<RecalledMemory> = active_records
        .into_iter()
        .map(|rec| {
            let conf = *matched_scores.get(&rec.id).unwrap_or(&0.75);
            RecalledMemory {
                memory_id: rec.id,
                memory_kind: rec.memory_kind,
                subject: rec.subject.clone(),
                granularity: ReturnedGranularity::Detail,
                content: rec.detail_content.clone(),
                summary: rec.summary_content.clone(),
                detail: rec.detail_content.clone(),
                confidence: conf,
                keywords: rec.keywords.clone(),
                source_id: rec.source_id.clone(),
                event_time: rec.event_time.clone(),
            }
        })
        .collect();

    out.sort_by(|a, b| {
        b.confidence
            .partial_cmp(&a.confidence)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.memory_id.cmp(&b.memory_id))
    });

    Ok(SummaryScanOutput {
        memories: out,
        scanned_all_scheduled,
    })
}

/// Telemetry delta returned by `run_profile_block_scan` so Channel B can execute concurrently
/// with Channel A inside zero-`unsafe` `Join2` without borrowing `&mut RecallTrace`.
#[derive(Debug, Default, Clone)]
pub struct ProfileScanResult {
    pub memories: Vec<RecalledMemory>,
    pub llm_calls: usize,
    pub blocks_scanned: usize,
    pub usage: TokenUsage,
}

/// Channel B: Scan up to `max_blocks` VRAM/HostRAM-pinned `BlockKind::Profile` append-only blocks
/// (ordered by recent hit rate DESC, newest block_id DESC), filtering tombstones post-LLM via SQLite.
/// Returns `Ok(ProfileScanResult::default())` with 0 LLM calls if no profile blocks exist.
pub async fn run_profile_block_scan(
    config: &HaroConfig,
    store: &MemoryStore,
    backend: &Arc<dyn LlmBackend>,
    query_text: &str,
    clue_axes: &[String],
    min_confidence: f32,
    max_blocks: usize,
) -> Result<ProfileScanResult> {
    if max_blocks == 0 {
        return Ok(ProfileScanResult::default());
    }
    let mut blocks = store.list_blocks(
        &config.namespace,
        BlockKind::Profile,
        config.hit_rate_window_queries,
        config.active_block_cold_start_boost,
    )?;
    if blocks.is_empty() {
        return Ok(ProfileScanResult::default());
    }

    blocks.sort_by(|a, b| {
        b.recent_hit_rate
            .partial_cmp(&a.recent_hit_rate)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.block_id.cmp(&a.block_id))
    });
    blocks.truncate(max_blocks);

    let mut payloads: Vec<(i64, String, String, HashSet<i64>)> = Vec::with_capacity(blocks.len());
    for blk in &blocks {
        let profiles = store.profiles_in_block(&config.namespace, blk.block_id)?;
        if profiles.is_empty() {
            continue;
        }
        let block_ids: HashSet<i64> = profiles.iter().map(|(id, _, _, _)| *id).collect();
        let (prefix, suffix) = build_profile_block_scan_prompt(&profiles, query_text, clue_axes);
        payloads.push((blk.block_id, prefix, suffix, block_ids));
    }
    if payloads.is_empty() {
        return Ok(ProfileScanResult::default());
    }

    let mut out = ProfileScanResult::default();
    let mut matched_scores: HashMap<i64, f32> = HashMap::new();
    let max_out = config.classification_max_output_tokens();

    for idx in 0..payloads.len() {
        if let Some((next_bid, next_prefix, _, _)) = payloads.get(idx + 1) {
            let next_key = format!(
                "{}:profile_block:{}:{}",
                config.namespace, next_bid, config.model_version
            );
            backend.prefetch_prefix(&next_key, next_prefix).await;
        }
        let (bid, ref prefix, ref suffix, ref block_ids) = payloads[idx];
        let cache_key = format!(
            "{}:profile_block:{}:{}",
            config.namespace, bid, config.model_version
        );
        out.blocks_scanned += 1;
        out.llm_calls += 1;
        let resp = backend
            .complete(CompletionRequest {
                system_prefix: prefix.clone(),
                user_suffix: suffix.clone(),
                prefix_cache_key: Some(cache_key),
                temperature: 0.0,
                max_tokens: max_out,
            })
            .await?;
        out.usage.prompt_tokens += resp.usage.prompt_tokens;
        out.usage.cached_tokens += resp.usage.cached_tokens;
        out.usage.completion_tokens += resp.usage.completion_tokens;

        if let Ok(val) = extract_json_object(&resp.text) {
            if let Ok(parsed) = serde_json::from_value::<BlockMatchResp>(val) {
                for mut item in parsed.matches {
                    if !item.confidence.is_finite() {
                        continue;
                    }
                    item.confidence = item.confidence.clamp(0.0, 1.0);
                    if item.confidence >= min_confidence && block_ids.contains(&item.id) {
                        matched_scores
                            .entry(item.id)
                            .and_modify(|c| {
                                if item.confidence > *c {
                                    *c = item.confidence;
                                }
                            })
                            .or_insert(item.confidence);
                    }
                }
            }
        }
    }

    if matched_scores.is_empty() {
        return Ok(out);
    }

    // Filter tombstones via SQLite and hydrate active Profile records to full assistant-free Detail
    let ids: Vec<i64> = matched_scores.keys().copied().collect();
    let active_records = store.fetch_active_memories(&config.namespace, &ids)?;
    let mut memories: Vec<RecalledMemory> = active_records
        .into_iter()
        .map(|rec| {
            let conf = *matched_scores.get(&rec.id).unwrap_or(&0.75);
            RecalledMemory {
                memory_id: rec.id,
                memory_kind: rec.memory_kind,
                subject: rec.subject.clone(),
                granularity: ReturnedGranularity::Detail,
                content: rec.detail_content.clone(),
                summary: rec.summary_content.clone(),
                detail: rec.detail_content.clone(),
                confidence: conf,
                keywords: rec.keywords.clone(),
                source_id: rec.source_id.clone(),
                event_time: rec.event_time.clone(),
            }
        })
        .collect();

    memories.sort_by(|a, b| {
        b.confidence
            .partial_cmp(&a.confidence)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.memory_id.cmp(&b.memory_id))
    });
    out.memories = memories;
    Ok(out)
}
