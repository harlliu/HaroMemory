use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use serde::Deserialize;

use crate::backend::{extract_json_object, CompletionRequest, LlmBackend};
use crate::config::HaroConfig;
use crate::error::Result;
use crate::prefix::{build_detail_comparison_prompt, build_summary_screening_prompt};
use crate::types::{MemoryRecord, RecallRoute, RecallTrace, RecalledMemory, ReturnedGranularity};

#[derive(Debug, Deserialize)]
struct DetailMatchItem {
    id: i64,
    #[serde(default = "default_conf")]
    confidence: f32,
}

#[derive(Debug, Deserialize)]
struct DetailMatchResp {
    #[serde(default)]
    matches: Vec<DetailMatchItem>,
}

#[derive(Debug, Deserialize)]
struct SummaryScreenItem {
    id: i64,
    #[serde(default = "default_conf")]
    confidence: f32,
    #[serde(default = "default_true")]
    needs_detail: bool,
}

#[derive(Debug, Deserialize)]
struct SummaryScreenResp {
    #[serde(default)]
    matches: Vec<SummaryScreenItem>,
}

fn default_conf() -> f32 {
    0.8
}
fn default_true() -> bool {
    true
}

/// Adaptive Granularity Router (Patent Claim 1 & Claim 4):
/// Computes candidate total detail/summary tokens vs dynamic threshold `T_th`:
/// - Branch 1 (`S_detail <= T_th`): Direct full-detail comparison (skips summary screening!)
/// - Branch 2 (`S_detail > T_th && S_summary <= T_th`): Summary screening + sufficiency check;
///   returns summaries directly if sufficient, or loads details for secondary refinement.
/// - Branch 3 (`S_summary > T_th`): Multi-signal ranking (keyword overlap + recency + access count)
///   and batched summary screening within `T_th`.
pub async fn route_candidates(
    config: &HaroConfig,
    backend: &Arc<dyn LlmBackend>,
    query_text: &str,
    ranked_candidates: Vec<(MemoryRecord, usize)>,
    trace: &mut RecallTrace,
) -> Result<Vec<RecalledMemory>> {
    if ranked_candidates.is_empty() {
        return Ok(Vec::new());
    }

    let threshold = config.dynamic_capacity_threshold();
    trace.capacity_threshold = threshold;
    trace.candidate_count = ranked_candidates.len();

    let s_detail: usize = ranked_candidates.iter().map(|(m, _)| m.detail_tokens).sum();
    let s_summary: usize = ranked_candidates
        .iter()
        .map(|(m, _)| m.summary_tokens)
        .sum();
    trace.candidate_detail_tokens = s_detail;
    trace.candidate_summary_tokens = s_summary;

    let overlap_by_id: HashMap<i64, usize> =
        ranked_candidates.iter().map(|(m, ov)| (m.id, *ov)).collect();
    let candidates: Vec<MemoryRecord> = ranked_candidates.into_iter().map(|(m, _)| m).collect();
    let by_id: HashMap<i64, MemoryRecord> = candidates.iter().map(|m| (m.id, m.clone())).collect();

    // Branch 1: Detail Direct (S_detail <= T_th)
    if s_detail <= threshold {
        trace.route = Some(RecallRoute::DetailDirect);
        let matched =
            run_detail_comparison(config, backend, &candidates, &overlap_by_id, query_text, trace)
                .await?;
        return Ok(cap_to_main_budget(matched, config.main_model_injection_budget));
    }

    // Branch 2 & Branch 3: Summary Screening first (single batch if S_summary <= T_th, else multi-batch)
    let is_large_summary = s_summary > threshold;
    let summary_batches = partition_by_summary_tokens(&candidates, threshold);

    let mut screened_map: HashMap<i64, SummaryScreenItem> = HashMap::new();
    for batch in summary_batches {
        let batch_ids: HashSet<i64> = batch.iter().map(|m| m.id).collect();
        let (sys, usr) = build_summary_screening_prompt(&batch, query_text);
        let resp = backend
            .complete(CompletionRequest {
                system_prefix: sys,
                user_suffix: usr,
                prefix_cache_key: None,
                temperature: 0.0,
                max_tokens: config.max_output_tokens.max(512),
            })
            .await?;
        record_usage(trace, &resp.usage);
        if let Ok(val) = extract_json_object(&resp.text) {
            if let Ok(parsed) = serde_json::from_value::<SummaryScreenResp>(val) {
                for item in parsed.matches {
                    if item.confidence >= config.min_relevance_confidence
                        && batch_ids.contains(&item.id)
                    {
                        screened_map
                            .entry(item.id)
                            .and_modify(|existing| {
                                if item.confidence > existing.confidence {
                                    existing.confidence = item.confidence;
                                }
                                existing.needs_detail = existing.needs_detail || item.needs_detail;
                            })
                            .or_insert(item);
                    }
                }
            }
        }
    }

    let mut screened: Vec<SummaryScreenItem> = screened_map.into_values().collect();

    if screened.is_empty() {
        trace.route = Some(if is_large_summary {
            RecallRoute::LargeSummaryBatched
        } else {
            RecallRoute::SummaryDirect
        });
        return Ok(Vec::new());
    }

    // Deterministic sort: confidence DESC, keyword overlap DESC, recency DESC, memory ID ASC
    screened.sort_by(|a, b| {
        let ov_a = overlap_by_id.get(&a.id).copied().unwrap_or(0);
        let ov_b = overlap_by_id.get(&b.id).copied().unwrap_or(0);
        let ts_a = by_id.get(&a.id).map(|m| m.created_at).unwrap_or(0);
        let ts_b = by_id.get(&b.id).map(|m| m.created_at).unwrap_or(0);
        b.confidence
            .partial_cmp(&a.confidence)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| ov_b.cmp(&ov_a))
            .then_with(|| ts_b.cmp(&ts_a))
            .then_with(|| a.id.cmp(&b.id))
    });

    let mut final_results: Vec<RecalledMemory> = Vec::new();
    let mut need_detail_records: Vec<(MemoryRecord, f32)> = Vec::new();

    for item in screened {
        if let Some(rec) = by_id.get(&item.id) {
            if item.needs_detail {
                need_detail_records.push((rec.clone(), item.confidence));
            } else {
                final_results.push(RecalledMemory {
                    memory_id: rec.id,
                    granularity: ReturnedGranularity::Summary,
                    content: rec.summary_content.clone(),
                    summary: rec.summary_content.clone(),
                    detail: rec.detail_content.clone(),
                    confidence: item.confidence,
                    keywords: rec.keywords.clone(),
                    source_id: rec.source_id.clone(),
                    event_time: rec.event_time.clone(),
                });
            }
        }
    }

    if need_detail_records.is_empty() {
        trace.route = Some(if is_large_summary {
            RecallRoute::LargeSummaryBatched
        } else {
            RecallRoute::SummaryDirect
        });
        return Ok(cap_to_main_budget(
            final_results,
            config.main_model_injection_budget,
        ));
    }

    // Secondary detail refinement: fit top-ranked hits within T_th, and gracefully degrade any
    // overflow hits to Summary instead of silently discarding them (protects aggregation recall!).
    trace.route = Some(if is_large_summary {
        RecallRoute::LargeSummaryBatched
    } else {
        RecallRoute::SummaryThenDetail
    });

    let mut detail_subset = Vec::new();
    let mut acc_toks = 0usize;
    for (rec, conf) in &need_detail_records {
        if !detail_subset.is_empty() && acc_toks + rec.detail_tokens > threshold {
            final_results.push(RecalledMemory {
                memory_id: rec.id,
                granularity: ReturnedGranularity::Summary,
                content: rec.summary_content.clone(),
                summary: rec.summary_content.clone(),
                detail: rec.detail_content.clone(),
                confidence: *conf,
                keywords: rec.keywords.clone(),
                source_id: rec.source_id.clone(),
                event_time: rec.event_time.clone(),
            });
            continue;
        }
        acc_toks += rec.detail_tokens;
        detail_subset.push(rec.clone());
    }

    let refined =
        run_detail_comparison(config, backend, &detail_subset, &overlap_by_id, query_text, trace)
            .await?;
    final_results.extend(refined);

    final_results.sort_by(|a, b| {
        let ov_a = overlap_by_id.get(&a.memory_id).copied().unwrap_or(0);
        let ov_b = overlap_by_id.get(&b.memory_id).copied().unwrap_or(0);
        let ts_a = by_id.get(&a.memory_id).map(|m| m.created_at).unwrap_or(0);
        let ts_b = by_id.get(&b.memory_id).map(|m| m.created_at).unwrap_or(0);
        b.confidence
            .partial_cmp(&a.confidence)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| ov_b.cmp(&ov_a))
            .then_with(|| ts_b.cmp(&ts_a))
            .then_with(|| a.memory_id.cmp(&b.memory_id))
    });

    Ok(cap_to_main_budget(
        final_results,
        config.main_model_injection_budget,
    ))
}

async fn run_detail_comparison(
    config: &HaroConfig,
    backend: &Arc<dyn LlmBackend>,
    candidates: &[MemoryRecord],
    overlap_by_id: &HashMap<i64, usize>,
    query_text: &str,
    trace: &mut RecallTrace,
) -> Result<Vec<RecalledMemory>> {
    let by_id: HashMap<i64, &MemoryRecord> = candidates.iter().map(|m| (m.id, m)).collect();
    let (sys, usr) = build_detail_comparison_prompt(candidates, query_text);
    let resp = backend
        .complete(CompletionRequest {
            system_prefix: sys,
            user_suffix: usr,
            prefix_cache_key: None,
            temperature: 0.0,
            max_tokens: config.max_output_tokens.max(512),
        })
        .await?;
    record_usage(trace, &resp.usage);

    let mut best_by_id: HashMap<i64, RecalledMemory> = HashMap::new();
    if let Ok(val) = extract_json_object(&resp.text) {
        if let Ok(parsed) = serde_json::from_value::<DetailMatchResp>(val) {
            for item in parsed.matches {
                if item.confidence >= config.min_relevance_confidence {
                    if let Some(rec) = by_id.get(&item.id) {
                        best_by_id
                            .entry(rec.id)
                            .and_modify(|existing| {
                                if item.confidence > existing.confidence {
                                    existing.confidence = item.confidence;
                                }
                            })
                            .or_insert_with(|| RecalledMemory {
                                memory_id: rec.id,
                                granularity: ReturnedGranularity::Detail,
                                content: rec.detail_content.clone(),
                                summary: rec.summary_content.clone(),
                                detail: rec.detail_content.clone(),
                                confidence: item.confidence,
                                keywords: rec.keywords.clone(),
                                source_id: rec.source_id.clone(),
                                event_time: rec.event_time.clone(),
                            });
                    }
                }
            }
        }
    }
    let mut out: Vec<RecalledMemory> = best_by_id.into_values().collect();
    out.sort_by(|a, b| {
        let ov_a = overlap_by_id.get(&a.memory_id).copied().unwrap_or(0);
        let ov_b = overlap_by_id.get(&b.memory_id).copied().unwrap_or(0);
        let ts_a = by_id.get(&a.memory_id).map(|m| m.created_at).unwrap_or(0);
        let ts_b = by_id.get(&b.memory_id).map(|m| m.created_at).unwrap_or(0);
        b.confidence
            .partial_cmp(&a.confidence)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| ov_b.cmp(&ov_a))
            .then_with(|| ts_b.cmp(&ts_a))
            .then_with(|| a.memory_id.cmp(&b.memory_id))
    });
    Ok(out)
}

fn partition_by_summary_tokens(candidates: &[MemoryRecord], threshold: usize) -> Vec<Vec<MemoryRecord>> {
    let mut batches = Vec::new();
    let mut current = Vec::new();
    let mut current_toks = 0usize;
    for m in candidates {
        if !current.is_empty() && current_toks + m.summary_tokens > threshold {
            batches.push(current);
            current = Vec::new();
            current_toks = 0;
        }
        current_toks += m.summary_tokens;
        current.push(m.clone());
    }
    if !current.is_empty() {
        batches.push(current);
    }
    batches
}

/// Cap final injected memories to the main reasoning model's remaining memory budget using
/// tiered graceful degradation (`full detail -> resolved base_detail -> summary`) so verbose
/// verbatim turns on top-ranked hits never silently evict trailing aggregation/multi-hop hits.
pub fn cap_to_main_budget(
    memories: Vec<RecalledMemory>,
    main_budget_tokens: usize,
) -> Vec<RecalledMemory> {
    let mut out = Vec::new();
    let mut used = 0usize;
    for mut m in memories {
        let est = crate::tokenizer::estimate_tokens(&m.content);
        if out.is_empty() || used + est <= main_budget_tokens {
            used += est;
            out.push(m);
            continue;
        }

        let remaining = main_budget_tokens.saturating_sub(used);
        if remaining == 0 {
            break;
        }

        // Tier 2: drop attached verbatim `Source turns:` block and keep resolved `base_detail`
        if let Some((base_detail, _)) = m.content.split_once("\nSource turns:\n") {
            let base_trimmed = base_detail.trim();
            if !base_trimmed.is_empty() {
                let base_est = crate::tokenizer::estimate_tokens(base_trimmed);
                if base_est <= remaining {
                    m.content = base_trimmed.to_string();
                    used += base_est;
                    out.push(m);
                    continue;
                }
            }
        }

        // Tier 3: degrade to concise Layer-2 summary so aggregation/multi-hop hits survive
        let sum_est = crate::tokenizer::estimate_tokens(&m.summary);
        if sum_est <= remaining {
            m.granularity = ReturnedGranularity::Summary;
            m.content = m.summary.clone();
            used += sum_est;
            out.push(m);
        }
    }
    out
}

pub fn record_usage(trace: &mut RecallTrace, usage: &crate::backend::TokenUsage) {
    trace.llm_calls += 1;
    trace.total_prompt_tokens += usage.prompt_tokens;
    trace.total_cached_tokens += usage.cached_tokens;
    trace.total_completion_tokens += usage.completion_tokens;
}
