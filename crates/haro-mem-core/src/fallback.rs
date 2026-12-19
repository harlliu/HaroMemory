use std::collections::{hash_map::Entry, HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use serde::Deserialize;

use crate::backend::{extract_json_object, CompletionRequest, LlmBackend, TokenUsage};
use crate::config::{HaroConfig, TraversalMode};
use crate::error::Result;
use crate::prefix::{build_profile_block_scan_prompt, build_summary_block_scan_prompt_with_cues};
use crate::router::record_usage;
use crate::storage::MemoryStore;
use crate::tokenizer::estimate_tokens;
use crate::types::{BlockKind, RecallRoute, RecallTrace, RecalledMemory, ReturnedGranularity};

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

fn default_conf() -> f32 {
    0.75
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
    trace.route = Some(RecallRoute::SummaryFallbackScan);

    let mut blocks = store.list_blocks(
        &config.namespace,
        BlockKind::Summary,
        config.hit_rate_window_queries,
        config.active_block_cold_start_boost,
    )?;

    if blocks.is_empty() {
        return Ok(Vec::new());
    }

    // Sort by recent query hit rate descending, tie-breaking by newest block_id first
    blocks.sort_by(|a, b| {
        b.recent_hit_rate
            .partial_cmp(&a.recent_hit_rate)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.block_id.cmp(&a.block_id))
    });

    // Preload summary text lists for scheduled blocks so we can issue async prefetch hints
    let mut block_payloads: Vec<(i64, String, String, HashSet<i64>)> =
        Vec::with_capacity(blocks.len());
    for blk in &blocks {
        let summaries = store.summaries_in_block(&config.namespace, blk.block_id)?;
        if summaries.is_empty() {
            continue;
        }
        let block_ids: HashSet<i64> = summaries.iter().map(|(id, _)| *id).collect();
        let (prefix, suffix) =
            build_summary_block_scan_prompt_with_cues(&summaries, query_text, clue_axes);
        block_payloads.push((blk.block_id, prefix, suffix, block_ids));
    }

    let started = Instant::now();
    let mut matched_scores: HashMap<i64, f32> = HashMap::new();
    let mut accumulated_tokens = 0usize;

    for idx in 0..block_payloads.len() {
        // Check latency circuit breaker in FullRecall mode
        if let TraversalMode::FullRecall {
            timeout_ms: Some(limit_ms),
        } = config.fallback_mode
        {
            if idx > 0 && (started.elapsed().as_millis() as u64) >= limit_ms {
                trace.timed_out = true;
                break;
            }
        }

        // Overlap I/O: issue async prefetch hint for the next cold block while current hot block runs
        if let Some((next_bid, next_prefix, _, _)) = block_payloads.get(idx + 1) {
            let next_key = format!(
                "{}:summary_block:{}:{}",
                config.namespace, next_bid, config.model_version
            );
            backend.prefetch_prefix(&next_key, next_prefix).await;
        }

        let (bid, ref prefix, ref suffix, ref block_ids) = block_payloads[idx];
        let cache_key = format!(
            "{}:summary_block:{}:{}",
            config.namespace, bid, config.model_version
        );

        trace.blocks_scanned += 1;
        let resp = backend
            .complete(CompletionRequest {
                system_prefix: prefix.clone(),
                user_suffix: suffix.clone(),
                prefix_cache_key: Some(cache_key),
                temperature: 0.0,
                max_tokens: config.max_output_tokens.max(512),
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
                        m.confidence >= config.min_relevance_confidence
                            && block_ids.contains(&m.id)
                    })
                    .map(|m| m.id)
                    .collect();
                let active_recs = store.fetch_active_memories(&config.namespace, &cand_ids)?;
                let active_map: HashMap<i64, usize> = active_recs
                    .iter()
                    .map(|r| (r.id, estimate_tokens(&r.detail_content)))
                    .collect();

                for item in parsed.matches {
                    if item.confidence >= config.min_relevance_confidence
                        && block_ids.contains(&item.id)
                    {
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

        if let TraversalMode::BudgetEarlyStop {
            target_count,
            max_context_tokens,
            ..
        } = config.fallback_mode
        {
            if hit_early_stop_conf
                || (target_count > 0 && matched_scores.len() >= target_count)
                || (max_context_tokens > 0 && accumulated_tokens >= max_context_tokens)
            {
                trace.early_stopped = true;
                break;
            }
        }
    }

    if matched_scores.is_empty() {
        return Ok(Vec::new());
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

    Ok(out)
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
                for item in parsed.matches {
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
