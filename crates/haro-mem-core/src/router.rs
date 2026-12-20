use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use serde::Deserialize;

use crate::backend::{extract_json_object, CompletionRequest, LlmBackend};
use crate::config::HaroConfig;
use crate::error::Result;
use crate::prefix::{
    build_detail_comparison_prompt_with_cues, build_summary_screening_prompt_with_cues,
};
use crate::tokenizer::estimate_tokens;
use crate::types::{
    MemoryKind, MemoryRecord, MemoryStatus, QueryIntent, RecallRoute, RecallTrace, RecalledMemory,
    ReturnedGranularity,
};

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
    intent: QueryIntent,
    clue_axes: &[String],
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

    // Branch 1: Detail Direct (S_detail <= T_th) — caller applies unified cap_to_main_budget after merge
    if s_detail <= threshold {
        trace.route = Some(RecallRoute::DetailDirect);
        return run_detail_comparison(
            config,
            backend,
            &candidates,
            &overlap_by_id,
            query_text,
            clue_axes,
            trace,
        )
        .await;
    }

    // Branch 2 & Branch 3: Summary Screening first (single batch if S_summary <= T_th, else multi-batch)
    let is_large_summary = s_summary > threshold;
    let summary_batches = partition_by_summary_tokens(&candidates, threshold);

    let mut screened_map: HashMap<i64, SummaryScreenItem> = HashMap::new();
    for batch in summary_batches {
        let batch_ids: HashSet<i64> = batch.iter().map(|m| m.id).collect();
        let (sys, usr) = build_summary_screening_prompt_with_cues(&batch, query_text, clue_axes);
        let resp = backend
            .complete(CompletionRequest {
                system_prefix: sys,
                user_suffix: usr,
                prefix_cache_key: None,
                temperature: 0.0,
                max_tokens: config.classification_max_output_tokens(),
            })
            .await?;
        record_usage(trace, &resp.usage);
        if let Ok(val) = extract_json_object(&resp.text) {
            if let Ok(parsed) = serde_json::from_value::<SummaryScreenResp>(val) {
                for mut item in parsed.matches {
                    if !item.confidence.is_finite() {
                        continue;
                    }
                    item.confidence = item.confidence.clamp(0.0, 1.0);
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

    let mut direct_summary_hits: Vec<(MemoryRecord, f32)> = Vec::new();
    let mut final_results: Vec<RecalledMemory> = Vec::new();
    let mut need_detail_records: Vec<(MemoryRecord, f32)> = Vec::new();

    for item in screened {
        if let Some(rec) = by_id.get(&item.id) {
            // Rule A (Profile Direct-Hydration): hydrate already-compact Profile hits directly
            // when intent is Personalization, or Inferential with conf >= 0.65 (pruning weak
            // wrong-speaker noise), or non-Factual with conf >= 0.80, or conf >= 0.85, or !needs_detail.
            // Tentative Factual Profile hits (needs_detail && conf < 0.85, including omitted confidence
            // defaulting to 0.80) still go to Stage 2 for abstention safety!
            let direct_hydrate_profile = rec.memory_kind == MemoryKind::Profile
                && (intent == QueryIntent::Personalization
                    || (intent == QueryIntent::Inferential && item.confidence >= 0.65)
                    || (intent != QueryIntent::Factual && item.confidence >= 0.80)
                    || item.confidence >= 0.85
                    || !item.needs_detail);

            if direct_hydrate_profile {
                final_results.push(RecalledMemory {
                    memory_id: rec.id,
                    memory_kind: rec.memory_kind,
                    subject: rec.subject.clone(),
                    granularity: ReturnedGranularity::Detail,
                    content: rec.detail_content.clone(),
                    summary: rec.summary_content.clone(),
                    detail: rec.detail_content.clone(),
                    confidence: item.confidence,
                    keywords: rec.keywords.clone(),
                    source_id: rec.source_id.clone(),
                    event_time: rec.event_time.clone(),
                });
            } else if item.needs_detail {
                need_detail_records.push((rec.clone(), item.confidence));
            } else {
                direct_summary_hits.push((rec.clone(), item.confidence));
            }
        }
    }

    // Rule C (Symmetric Direct-Hydration for High-Confidence & Compact Non-Factual `needs_detail` Hits):
    // Prevents destructive Stage-2 serial double-rejection (`p1 * p2`) & uncached LLM latency when
    // screened hits are already strong or form a compact non-factual set that easily fits in budget,
    // while keeping tentative Factual hits (`conf < 0.85`, e.g. abstention) strictly gated through Stage 2!
    if !need_detail_records.is_empty() {
        let half_main_budget = config.main_model_injection_budget / 2;
        let all_need_toks: usize = need_detail_records
            .iter()
            .map(|(rec, _)| rec.detail_tokens)
            .sum();
        let max_need_conf = need_detail_records
            .iter()
            .map(|(_, c)| *c)
            .fold(0.0f32, f32::max);
        let bypass_all_non_factual = match intent {
            QueryIntent::Aggregation | QueryIntent::Personalization => {
                need_detail_records.len() <= 8
                    && all_need_toks <= half_main_budget
                    && max_need_conf >= 0.60
            }
            QueryIntent::Inferential => {
                need_detail_records.len() <= 6
                    && all_need_toks <= config.main_model_injection_budget / 3
                    && need_detail_records.iter().all(|(_, c)| *c >= 0.65)
            }
            QueryIntent::Factual => false,
        };

        if bypass_all_non_factual {
            for (rec, conf) in need_detail_records.drain(..) {
                final_results.push(RecalledMemory {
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
                });
            }
        } else {
            // Rule C1: Direct-hydrate unambiguously strong (`conf >= 0.85`) hits when they fit in
            // half of `main_model_injection_budget` (tight budgets still use Stage 2 to rank).
            let hi_conf_toks: usize = need_detail_records
                .iter()
                .filter(|(_, c)| *c >= 0.85)
                .map(|(rec, _)| rec.detail_tokens)
                .sum();
            if hi_conf_toks > 0 && hi_conf_toks <= half_main_budget {
                let mut remaining_need: Vec<(MemoryRecord, f32)> = Vec::new();
                for (rec, conf) in need_detail_records.drain(..) {
                    if conf >= 0.85 {
                        final_results.push(RecalledMemory {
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
                        });
                    } else {
                        remaining_need.push((rec, conf));
                    }
                }
                need_detail_records = remaining_need;
            }
        }
    }

    // Minimal Rule B (Small-Set Auto-Detail): when accepted SummaryDirect hits easily fit in half
    // of main_model_injection_budget, hydrate them to Detail at 0 extra LLM calls (prevents summary
    // compression loss on dates/cues without ever bypassing Stage 2 when verification was requested).
    let direct_detail_tokens: usize = direct_summary_hits
        .iter()
        .map(|(rec, _)| rec.detail_tokens)
        .sum();
    let auto_hydrate_direct = !direct_summary_hits.is_empty()
        && direct_detail_tokens <= config.main_model_injection_budget / 2;

    for (rec, conf) in direct_summary_hits {
        let (gran, content) = if auto_hydrate_direct {
            (ReturnedGranularity::Detail, rec.detail_content.clone())
        } else {
            (ReturnedGranularity::Summary, rec.summary_content.clone())
        };
        final_results.push(RecalledMemory {
            memory_id: rec.id,
            memory_kind: rec.memory_kind,
            subject: rec.subject.clone(),
            granularity: gran,
            content,
            summary: rec.summary_content.clone(),
            detail: rec.detail_content.clone(),
            confidence: conf,
            keywords: rec.keywords.clone(),
            source_id: rec.source_id.clone(),
            event_time: rec.event_time.clone(),
        });
    }

    if need_detail_records.is_empty() {
        trace.route = Some(if is_large_summary {
            RecallRoute::LargeSummaryBatched
        } else {
            RecallRoute::SummaryDirect
        });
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
        return Ok(final_results);
    }

    // Secondary detail refinement with two-level bounded packing (`base_detail` floor for every
    // candidate first, then greedy upgrade to full `Source turns:` within `T_th`), restoring full
    // `detail_content` for every accepted ID instead of silently degrading overflow to 28-word Summary!
    trace.route = Some(if is_large_summary {
        RecallRoute::LargeSummaryBatched
    } else {
        RecallRoute::SummaryThenDetail
    });

    let total_need_toks: usize = need_detail_records
        .iter()
        .map(|(rec, _)| rec.detail_tokens)
        .sum();
    let mut prompt_subset: Vec<MemoryRecord> = Vec::with_capacity(need_detail_records.len());
    let mut overflow_summary_hits: Vec<(MemoryRecord, f32)> = Vec::new();
    if total_need_toks <= threshold {
        for (rec, _) in &need_detail_records {
            prompt_subset.push(rec.clone());
        }
    } else {
        let mut staged_stage2: Vec<(MemoryRecord, String, usize)> =
            Vec::with_capacity(need_detail_records.len());
        let mut used_s2 = 0usize;
        for (rec, conf) in &need_detail_records {
            let base = rec
                .detail_content
                .split("\nSource turns:\n")
                .next()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(rec.detail_content.trim());
            let base_toks = estimate_tokens(base);
            if staged_stage2.is_empty() || used_s2 + base_toks <= threshold {
                used_s2 += base_toks;
                staged_stage2.push((rec.clone(), base.to_string(), base_toks));
            } else if used_s2 + rec.summary_tokens <= threshold {
                used_s2 += rec.summary_tokens;
                staged_stage2.push((rec.clone(), rec.summary_content.clone(), rec.summary_tokens));
            } else {
                overflow_summary_hits.push((rec.clone(), *conf));
            }
        }
        let mut surplus_s2 = threshold.saturating_sub(used_s2);
        for (rec, text, cur_toks) in &mut staged_stage2 {
            if surplus_s2 == 0 {
                break;
            }
            if rec.detail_tokens > *cur_toks {
                let delta = rec.detail_tokens - *cur_toks;
                if delta <= surplus_s2 {
                    *text = rec.detail_content.clone();
                    *cur_toks = rec.detail_tokens;
                    surplus_s2 -= delta;
                }
            }
        }
        for (mut rec, packed_text, packed_toks) in staged_stage2 {
            rec.detail_content = packed_text;
            rec.detail_tokens = packed_toks;
            prompt_subset.push(rec);
        }
    }

    let mut refined = run_detail_comparison(
        config,
        backend,
        &prompt_subset,
        &overlap_by_id,
        query_text,
        clue_axes,
        trace,
    )
    .await?;
    // Restore original full `detail_content` for every Stage-2 accepted ID.
    for r in &mut refined {
        if let Some(orig) = by_id.get(&r.memory_id) {
            r.content = orig.detail_content.clone();
            r.detail = orig.detail_content.clone();
        }
    }
    final_results.extend(refined);
    // On non-Factual intents, keep any overflow summaries beyond T_th; on Factual queries,
    // never auto-accept unverified Stage-2 overflow (protects abstention under tight T_th).
    if intent != QueryIntent::Factual {
        for (rec, conf) in overflow_summary_hits {
            final_results.push(RecalledMemory {
                memory_id: rec.id,
                memory_kind: rec.memory_kind,
                subject: rec.subject.clone(),
                granularity: ReturnedGranularity::Summary,
                content: rec.summary_content.clone(),
                summary: rec.summary_content.clone(),
                detail: rec.detail_content.clone(),
                confidence: conf,
                keywords: rec.keywords.clone(),
                source_id: rec.source_id.clone(),
                event_time: rec.event_time.clone(),
            });
        }
    }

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

    Ok(final_results)
}

async fn run_detail_comparison(
    config: &HaroConfig,
    backend: &Arc<dyn LlmBackend>,
    candidates: &[MemoryRecord],
    overlap_by_id: &HashMap<i64, usize>,
    query_text: &str,
    clue_axes: &[String],
    trace: &mut RecallTrace,
) -> Result<Vec<RecalledMemory>> {
    let by_id: HashMap<i64, &MemoryRecord> = candidates.iter().map(|m| (m.id, m)).collect();
    let (sys, usr) = build_detail_comparison_prompt_with_cues(candidates, query_text, clue_axes);
    let resp = backend
        .complete(CompletionRequest {
            system_prefix: sys,
            user_suffix: usr,
            prefix_cache_key: None,
            temperature: 0.0,
            max_tokens: config.classification_max_output_tokens(),
        })
        .await?;
    record_usage(trace, &resp.usage);

    let mut best_by_id: HashMap<i64, RecalledMemory> = HashMap::new();
    if let Ok(val) = extract_json_object(&resp.text) {
        if let Ok(parsed) = serde_json::from_value::<DetailMatchResp>(val) {
            for mut item in parsed.matches {
                if !item.confidence.is_finite() {
                    continue;
                }
                item.confidence = item.confidence.clamp(0.0, 1.0);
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
                                memory_kind: rec.memory_kind,
                                subject: rec.subject.clone(),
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

/// Two-level bounded detail verification guard for weak (`max_conf < 0.80`) pure-fallback Channel C
/// aggregation sweeps (`chan_a_hits.is_empty()`):
/// 1) Packs candidates (confidence DESC) strictly within `T_th = dynamic_capacity_threshold()`:
///    if full details fit, sends full details for all; otherwise reserves `base_detail` (fallback
///    `summary`) for every candidate first, then greedily upgrades top candidates to full `detail`.
/// 2) Verifies with `classification_max_output_tokens()` and `min_confidence`.
/// 3) Restores the **original full `RecalledMemory`** for every accepted ID (updating `confidence`
///    only) and never overwrites `trace.route`.
pub(crate) async fn verify_recalled_details_bounded(
    config: &HaroConfig,
    backend: &Arc<dyn LlmBackend>,
    candidates: &[RecalledMemory],
    query_text: &str,
    clue_axes: &[String],
    min_confidence: f32,
    trace: &mut RecallTrace,
) -> Result<Vec<RecalledMemory>> {
    if candidates.is_empty() {
        return Ok(Vec::new());
    }
    let threshold = config.dynamic_capacity_threshold();

    let mut ranked: Vec<&RecalledMemory> = candidates.iter().collect();
    ranked.sort_by(|a, b| {
        b.confidence
            .partial_cmp(&a.confidence)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.memory_id.cmp(&b.memory_id))
    });

    let total_full_toks: usize = ranked.iter().map(|m| estimate_tokens(&m.detail)).sum();
    let mut chosen_texts: Vec<(&RecalledMemory, String, usize)> = Vec::with_capacity(ranked.len());

    if total_full_toks <= threshold {
        for m in ranked {
            let toks = estimate_tokens(&m.detail);
            chosen_texts.push((m, m.detail.clone(), toks));
        }
    } else {
        // Pass 1: reserve base_detail (fallback summary) for every candidate within T_th.
        let mut used = 0usize;
        for m in ranked {
            let base = m
                .detail
                .split("\nSource turns:\n")
                .next()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(m.detail.trim());
            let base_toks = estimate_tokens(base);
            if chosen_texts.is_empty() || used + base_toks <= threshold {
                used += base_toks;
                chosen_texts.push((m, base.to_string(), base_toks));
                continue;
            }
            let sum_toks = estimate_tokens(&m.summary);
            if used + sum_toks <= threshold {
                used += sum_toks;
                chosen_texts.push((m, m.summary.clone(), sum_toks));
            }
        }
        // Pass 2: greedily upgrade top candidates from base_detail -> full detail in remaining T_th.
        let mut surplus = threshold.saturating_sub(used);
        for (m, text, cur_toks) in &mut chosen_texts {
            if surplus == 0 {
                break;
            }
            let full_toks = estimate_tokens(&m.detail);
            if full_toks > *cur_toks {
                let delta = full_toks - *cur_toks;
                if delta <= surplus {
                    *text = m.detail.clone();
                    *cur_toks = full_toks;
                    surplus -= delta;
                }
            }
        }
    }

    let mut by_id: HashMap<i64, &RecalledMemory> = HashMap::with_capacity(chosen_texts.len());
    let prompt_records: Vec<MemoryRecord> = chosen_texts
        .into_iter()
        .map(|(m, detail_text, detail_tokens)| {
            by_id.insert(m.memory_id, m);
            MemoryRecord {
                id: m.memory_id,
                uuid: String::new(),
                namespace: config.namespace.clone(),
                memory_kind: m.memory_kind,
                subject: m.subject.clone(),
                detail_content: detail_text,
                detail_tokens,
                summary_content: m.summary.clone(),
                summary_tokens: estimate_tokens(&m.summary),
                keywords: m.keywords.clone(),
                summary_block_id: 0,
                source_id: m.source_id.clone(),
                event_time: m.event_time.clone(),
                status: MemoryStatus::Active,
                access_count: 0,
                created_at: 0,
                updated_at: 0,
            }
        })
        .collect();

    let (sys, usr) = build_detail_comparison_prompt_with_cues(&prompt_records, query_text, clue_axes);
    let resp = backend
        .complete(CompletionRequest {
            system_prefix: sys,
            user_suffix: usr,
            prefix_cache_key: None,
            temperature: 0.0,
            max_tokens: config.classification_max_output_tokens(),
        })
        .await?;
    record_usage(trace, &resp.usage);

    let mut verified: HashMap<i64, RecalledMemory> = HashMap::new();
    if let Ok(val) = extract_json_object(&resp.text) {
        if let Ok(parsed) = serde_json::from_value::<DetailMatchResp>(val) {
            for mut item in parsed.matches {
                if !item.confidence.is_finite() {
                    continue;
                }
                item.confidence = item.confidence.clamp(0.0, 1.0);
                if item.confidence >= min_confidence {
                    if let Some(&orig) = by_id.get(&item.id) {
                        verified
                            .entry(orig.memory_id)
                            .and_modify(|existing| {
                                if item.confidence > existing.confidence {
                                    existing.confidence = item.confidence;
                                }
                            })
                            .or_insert_with(|| {
                                let mut restored = orig.clone();
                                restored.confidence = item.confidence;
                                restored
                            });
                    }
                }
            }
        }
    }

    let mut out: Vec<RecalledMemory> = verified.into_values().collect();
    out.sort_by(|a, b| {
        b.confidence
            .partial_cmp(&a.confidence)
            .unwrap_or(std::cmp::Ordering::Equal)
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

/// Quality map for same-session turn deduplication: `(source_id, turn_header) -> (is_untrimmed, char_len)`.
pub(crate) type TurnQualityMap = HashMap<(String, String), (bool, usize)>;

#[derive(Debug, Clone)]
pub(crate) struct ParsedSourceTurn {
    pub header: String,
    pub body: String,
    pub full_text: String,
    pub is_assistant: bool,
    pub is_untrimmed: bool,
    pub char_len: usize,
}

fn header_is_assistant(header: &str) -> bool {
    if let Some((_, rest)) = header.split_once('|') {
        let role = rest
            .trim_end_matches("]:")
            .trim_end_matches(']')
            .trim();
        role.eq_ignore_ascii_case("assistant")
            || role.eq_ignore_ascii_case("model")
            || role.eq_ignore_ascii_case("ai")
    } else {
        false
    }
}

/// Parse multi-line `[Turn k | role]: ...` blocks from the section following `\nSource turns:\n`.
pub(crate) fn parse_source_turn_blocks(turns_part: &str) -> Vec<ParsedSourceTurn> {
    let mut blocks: Vec<(String, Vec<&str>)> = Vec::new();
    for line in turns_part.lines() {
        if line.starts_with("[Turn ") {
            if let Some(end) = line.find("]:") {
                let header = line[..=end + 1].to_string();
                let first_body = &line[end + 2..];
                blocks.push((header, vec![first_body]));
                continue;
            }
        }
        if let Some(last) = blocks.last_mut() {
            last.1.push(line);
        }
    }

    blocks
        .into_iter()
        .map(|(header, body_lines)| {
            let body = body_lines.join("\n");
            let full_text = format!("{header}{body}");
            let is_assistant = header_is_assistant(&header);
            let is_untrimmed = !full_text.contains("... [trimmed] ...");
            let char_len = full_text.chars().count();
            ParsedSourceTurn {
                header,
                body,
                full_text,
                is_assistant,
                is_untrimmed,
                char_len,
            }
        })
        .collect()
}

fn quality_subsumes(seen: (bool, usize), cur: (bool, usize)) -> bool {
    seen.1 >= cur.1 && (seen.0 || !cur.0)
}

/// Record emitted turn quality for `source_id` (skipping `None` / blank `source_id`).
pub(crate) fn record_turn_quality(seen: &mut TurnQualityMap, source_id: Option<&str>, content: &str) {
    let Some(sid) = source_id.map(str::trim).filter(|s| !s.is_empty()) else {
        return;
    };
    let Some((_, turns_part)) = content.split_once("\nSource turns:\n") else {
        return;
    };
    for blk in parse_source_turn_blocks(turns_part) {
        let key = (sid.to_string(), blk.header);
        let q = (blk.is_untrimmed, blk.char_len);
        seen.entry(key)
            .and_modify(|cur| {
                if quality_subsumes(q, *cur) {
                    *cur = q;
                }
            })
            .or_insert(q);
    }
}

/// Strip `[Turn k | role]:` blocks from `content` that are already present in `seen` for the
/// same non-empty `source_id` at equal-or-better quality (never letting a trimmed/shorter turn
/// strip an untrimmed/longer turn). Never leaves a dangling `\nSource turns:\n` trailer.
pub(crate) fn dedupe_turns_with_quality(
    source_id: Option<&str>,
    content: &str,
    seen: &TurnQualityMap,
) -> String {
    let Some(sid) = source_id.map(str::trim).filter(|s| !s.is_empty()) else {
        return content.to_string();
    };
    let Some((base, turns_part)) = content.split_once("\nSource turns:\n") else {
        return content.to_string();
    };
    let blocks = parse_source_turn_blocks(turns_part);
    if blocks.is_empty() {
        return content.to_string();
    }
    let mut kept: Vec<String> = Vec::with_capacity(blocks.len());
    for blk in blocks {
        let key = (sid.to_string(), blk.header);
        let cur_q = (blk.is_untrimmed, blk.char_len);
        if let Some(&seen_q) = seen.get(&key) {
            if quality_subsumes(seen_q, cur_q) {
                continue;
            }
        }
        if !blk.full_text.trim().is_empty() {
            kept.push(blk.full_text);
        }
    }
    if kept.is_empty() || kept.iter().all(|l| l.trim().is_empty()) {
        base.trim().to_string()
    } else {
        format!("{}\nSource turns:\n{}", base.trim(), kept.join("\n"))
    }
}

/// Token-safe turn trimmer that guarantees termination and `estimate_tokens(out) <= avail_tokens`
/// for both Latin and CJK (where 1 CJK char == 1 token). Bypasses `trim_middle_chars`'s `+ 24`
/// char guard and returns `None` immediately when `avail_tokens < estimate_tokens(header) + 8`.
pub(crate) fn trim_turn_to_tokens(header: &str, body: &str, avail_tokens: usize) -> Option<String> {
    let header_toks = estimate_tokens(header);
    if avail_tokens < header_toks + 8 {
        return None;
    }
    let full = format!("{header}{body}");
    let full_toks = estimate_tokens(&full);
    if full_toks <= avail_tokens {
        return Some(full);
    }

    let chars: Vec<char> = body.chars().collect();
    let total_chars = chars.len();
    if total_chars == 0 {
        return Some(full);
    }

    let body_toks = estimate_tokens(body).max(1);
    let body_avail = avail_tokens.saturating_sub(header_toks);
    const MARKER: &str = " ... [trimmed] ... ";
    let marker_toks = estimate_tokens(MARKER);

    // Initial char budget scaled by actual chars/tokens ratio (prevents 4x CJK overshoot).
    let mut keep_chars = ((total_chars as u128 * body_avail as u128) / body_toks as u128) as usize;
    keep_chars = keep_chars.min(total_chars.saturating_sub(1));

    let use_middle_marker = body_avail > marker_toks + 4;
    loop {
        if keep_chars == 0 {
            return None;
        }
        let candidate = if use_middle_marker && keep_chars >= 4 {
            let head_len = (keep_chars * 2 / 3).max(1);
            let tail_len = keep_chars.saturating_sub(head_len).max(1);
            let head_end = head_len.min(total_chars);
            let tail_start = total_chars.saturating_sub(tail_len).max(head_end);
            let head: String = chars[..head_end].iter().collect();
            let tail: String = chars[tail_start..].iter().collect();
            format!("{header}{head}{MARKER}{tail}")
        } else {
            let head: String = chars[..keep_chars].iter().collect();
            format!("{header}{head}...")
        };

        let cand_toks = estimate_tokens(&candidate);
        if cand_toks <= avail_tokens {
            return Some(candidate);
        }

        // Strictly monotonic shrink guaranteed to reach 0 in O(log N) iterations.
        let excess_ratio_next =
            ((keep_chars as u128 * avail_tokens as u128) / cand_toks.max(1) as u128) as usize;
        let next_keep = excess_ratio_next.min(keep_chars.saturating_sub(1));
        keep_chars = next_keep;
    }
}

/// Balanced Speaker-Priority Turn Trimming: packs user/human turns + reserves a 45% floor for
/// the final assistant turn (when present) inside `share_tokens`, strictly respecting
/// `estimate_tokens(rebuilt) <= estimate_tokens(base) + share_tokens` and rendering `idx ASC`.
fn trim_turns_block_to_budget(base: &str, turns_part: &str, share_tokens: usize) -> Option<String> {
    let base_trimmed = base.trim();
    let base_toks = estimate_tokens(base_trimmed);
    let max_total = base_toks.saturating_add(share_tokens);
    let sep_overhead = estimate_tokens("\nSource turns:\n").max(4);
    if share_tokens <= sep_overhead + 8 {
        return None;
    }

    let blocks = parse_source_turn_blocks(turns_part);
    if blocks.is_empty() {
        return None;
    }

    let avail_total = share_tokens.saturating_sub(sep_overhead);
    let final_asst_idx = blocks.iter().rposition(|b| b.is_assistant);

    let asst_floor = match final_asst_idx {
        Some(idx) => {
            let need = estimate_tokens(&blocks[idx].full_text);
            need.min(avail_total * 45 / 100)
        }
        None => 0,
    };

    // Priority: 2 = final assistant (protected), 1 = user/human, 0 = earlier assistant draft.
    let mut chosen: Vec<(u8, usize, String)> = Vec::new(); // (priority, orig_idx, text)
    let mut user_rem = avail_total.saturating_sub(asst_floor);

    // 1. Pack non-assistant (user/human) turns in original order.
    for (idx, blk) in blocks.iter().enumerate() {
        if blk.is_assistant {
            continue;
        }
        if user_rem < 12 {
            break;
        }
        let need = estimate_tokens(&blk.full_text);
        if need <= user_rem {
            user_rem -= need;
            chosen.push((1, idx, blk.full_text.clone()));
        } else if let Some(trimmed) = trim_turn_to_tokens(&blk.header, &blk.body, user_rem) {
            let t = estimate_tokens(&trimmed);
            user_rem = user_rem.saturating_sub(t);
            chosen.push((1, idx, trimmed));
        }
    }

    // 2. Hydrate final assistant turn using asst_floor + any unused user surplus.
    let mut asst_rem = asst_floor.saturating_add(user_rem);
    if let Some(idx) = final_asst_idx {
        let blk = &blocks[idx];
        let need = estimate_tokens(&blk.full_text);
        if need <= asst_rem {
            asst_rem -= need;
            chosen.push((2, idx, blk.full_text.clone()));
        } else if let Some(trimmed) = trim_turn_to_tokens(&blk.header, &blk.body, asst_rem) {
            let t = estimate_tokens(&trimmed);
            asst_rem = asst_rem.saturating_sub(t);
            chosen.push((2, idx, trimmed));
        }
    }

    // 3. Route any remaining surplus to earlier assistant turns (most recent first).
    if asst_rem >= 16 {
        for (idx, blk) in blocks.iter().enumerate().rev() {
            if !blk.is_assistant || Some(idx) == final_asst_idx {
                continue;
            }
            if asst_rem < 16 {
                break;
            }
            let need = estimate_tokens(&blk.full_text);
            if need <= asst_rem {
                asst_rem -= need;
                chosen.push((0, idx, blk.full_text.clone()));
            } else if let Some(trimmed) = trim_turn_to_tokens(&blk.header, &blk.body, asst_rem) {
                let t = estimate_tokens(&trimmed);
                asst_rem = asst_rem.saturating_sub(t);
                chosen.push((0, idx, trimmed));
            }
        }
    }

    if chosen.is_empty() {
        return None;
    }

    // Verify token budget strictly; on boundary newline-join overshoot drop the LOWEST-priority
    // entry (earlier assistant drafts first, then trailing user turns — protecting final_asst!)
    // while always rendering kept turns in chronological `orig_idx ASC` order.
    loop {
        if chosen.is_empty() {
            return None;
        }
        let mut ordered: Vec<(usize, &str)> = chosen
            .iter()
            .map(|(_, idx, s)| (*idx, s.as_str()))
            .collect();
        ordered.sort_by_key(|(idx, _)| *idx);
        let body_joined: String = ordered
            .iter()
            .map(|(_, s)| *s)
            .collect::<Vec<_>>()
            .join("\n");
        let rebuilt = format!("{base_trimmed}\nSource turns:\n{body_joined}");
        if estimate_tokens(&rebuilt) <= max_total {
            return Some(rebuilt);
        }
        // Drop lowest-priority item (tie-breaking by highest orig_idx among equal priority).
        let drop_pos = chosen
            .iter()
            .enumerate()
            .min_by_key(|(_, (prio, idx, _))| (*prio, std::cmp::Reverse(*idx)))
            .map(|(pos, _)| pos);
        let pos = drop_pos?;
        chosen.remove(pos);
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum SourceKey {
    Session(String),
    Singleton(i64),
}

fn source_key_of(m: &RecalledMemory) -> SourceKey {
    match m.source_id.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(sid) => SourceKey::Session(sid.to_string()),
        None => SourceKey::Singleton(m.memory_id),
    }
}

/// Cap final injected memories to the main reasoning model's remaining memory budget using
/// kind-isolated primary turn deduplication + two-pass breadth-floor & max-min water-filling
/// hydration (`base_detail` floor -> surplus verbatim hydration with token-safe speaker-priority
/// trimming) so verbose turns on top hits never silently evict trailing aggregation sessions.
///
/// When both `Profile` and `Episodic` hits are present, places `Profile` hits first and caps
/// total `Profile` share at `25%` of `main_budget_tokens` (clamped to `[min(128, 35%), 2_400]`,
/// always keeping at least 1 profile if it fits) so compact profiles never get drowned out yet
/// never starve episodic evidence.
pub fn cap_to_main_budget(
    memories: Vec<RecalledMemory>,
    main_budget_tokens: usize,
) -> Vec<RecalledMemory> {
    let has_profiles = memories.iter().any(|m| m.memory_kind == MemoryKind::Profile);
    let has_episodic = memories.iter().any(|m| m.memory_kind != MemoryKind::Profile);

    if has_profiles && has_episodic {
        let mut profiles: Vec<RecalledMemory> = Vec::new();
        let mut episodic: Vec<RecalledMemory> = Vec::new();
        for m in memories {
            if m.memory_kind == MemoryKind::Profile {
                profiles.push(m);
            } else {
                episodic.push(m);
            }
        }
        let min_prof_cap = 128usize.min(main_budget_tokens.saturating_mul(35) / 100);
        let profile_cap = (main_budget_tokens.saturating_mul(25) / 100)
            .clamp(min_prof_cap, 2_400)
            .min(main_budget_tokens);
        let total_raw_prof_toks: usize = profiles
            .iter()
            .map(|p| estimate_tokens(&p.content))
            .sum();
        let keep_all_prof_turns = profiles.len() <= 4 && total_raw_prof_toks <= 1_200;

        let mut out = Vec::new();
        let mut used = 0usize;
        // Dedupe Profile primaries incrementally ONLY against actually-emitted `out` content,
        // and thread `profile_seen` into episodic capping to eliminate cross-section duplicates
        // while `quality_subsumes` guarantees clipped Profile turns NEVER strip full Episodic turns!
        let mut profile_seen: TurnQualityMap = HashMap::new();
        for (prof_idx, mut m) in profiles.into_iter().enumerate() {
            // Compact-first Profile hygiene: keep raw `Source turns:` only on the top 3 highest-
            // confidence Profiles (or all when compact <= 4 profiles / <= 1,200 tokens); strip
            // tail conversational chatter on Profiles beyond top 3 to crisp synthesized `base_detail`.
            if !keep_all_prof_turns && prof_idx >= 3 {
                if let Some((base, _)) = m.content.split_once("\nSource turns:\n") {
                    let b = base.trim();
                    if !b.is_empty() {
                        m.content = b.to_string();
                    }
                }
            }
            m.content = dedupe_turns_with_quality(m.source_id.as_deref(), &m.content, &profile_seen);
            let est = estimate_tokens(&m.content);
            if used + est <= profile_cap {
                used += est;
                record_turn_quality(&mut profile_seen, m.source_id.as_deref(), &m.content);
                out.push(m);
                continue;
            }
            let remaining = profile_cap.saturating_sub(used);
            let base_opt = m
                .content
                .split_once("\nSource turns:\n")
                .map(|(b, _)| b.trim())
                .filter(|b| !b.is_empty())
                .map(|b| (b.to_string(), estimate_tokens(b)));
            if let Some((ref base_owned, base_est)) = base_opt {
                if base_est <= remaining {
                    m.content = base_owned.clone();
                    used += base_est;
                    out.push(m);
                    continue;
                }
            }
            let sum_est = estimate_tokens(&m.summary);
            if sum_est <= remaining {
                m.granularity = ReturnedGranularity::Summary;
                m.content = m.summary.clone();
                used += sum_est;
                out.push(m);
            } else if out.is_empty() {
                if sum_est <= main_budget_tokens {
                    m.granularity = ReturnedGranularity::Summary;
                    m.content = m.summary.clone();
                    used += sum_est;
                    out.push(m);
                } else if let Some((base_owned, base_est)) = base_opt {
                    if base_est <= main_budget_tokens {
                        m.content = base_owned;
                        used += base_est;
                        out.push(m);
                    } else if est <= main_budget_tokens {
                        used += est;
                        record_turn_quality(&mut profile_seen, m.source_id.as_deref(), &m.content);
                        out.push(m);
                    }
                } else if est <= main_budget_tokens {
                    used += est;
                    record_turn_quality(&mut profile_seen, m.source_id.as_deref(), &m.content);
                    out.push(m);
                }
            }
        }
        let remaining_budget = main_budget_tokens.saturating_sub(used);
        if remaining_budget > 0 {
            out.extend(cap_tiered_inner(
                episodic,
                remaining_budget,
                out.is_empty(),
                Some(&profile_seen),
            ));
        }
        return out;
    }

    cap_tiered_inner(memories, main_budget_tokens, true, None)
}

fn cap_tiered_inner(
    memories: Vec<RecalledMemory>,
    budget_tokens: usize,
    allow_first_overflow: bool,
    initial_seen: Option<&TurnQualityMap>,
) -> Vec<RecalledMemory> {
    if memories.is_empty() {
        return Vec::new();
    }

    // Fast-path: check if quality-deduplicated memories already fit cleanly inside budget_tokens
    // (when everything fits, every turn is emitted intact so pre-pass dedupe is 100% lossless).
    {
        let mut fast_seen: TurnQualityMap = initial_seen.cloned().unwrap_or_default();
        let mut deduped: Vec<RecalledMemory> = Vec::with_capacity(memories.len());
        let mut total_tokens = 0usize;
        for m in &memories {
            let mut copy = m.clone();
            copy.content = dedupe_turns_with_quality(copy.source_id.as_deref(), &copy.content, &fast_seen);
            record_turn_quality(&mut fast_seen, copy.source_id.as_deref(), &copy.content);
            total_tokens += estimate_tokens(&copy.content);
            deduped.push(copy);
        }
        if total_tokens <= budget_tokens {
            return deduped;
        }
    }

    // Pass 1 (Coverage Floor): reserve base_detail (fallback summary) for EVERY original memory in order.
    // Preserves allow_first_overflow on m[0]'s base_detail without degrading m[0] to summary, and
    // defers primary turn deduplication to Pass 2 so downgraded/evicted/trimmed primaries NEVER
    // strip turns from subsequent primaries!
    struct StagedItem {
        mem: RecalledMemory,
        /// Original un-deduped content if the memory had `\nSource turns:\n`.
        full_content: Option<String>,
        base_tokens: usize,
        turns_delta: usize,
    }

    let mut staged: Vec<StagedItem> = Vec::with_capacity(memories.len());
    let mut used = 0usize;

    for mut m in memories {
        let orig_content = m.content.clone();
        let split_opt = orig_content.split_once("\nSource turns:\n").and_then(|(b, t)| {
            let b_trim = b.trim();
            if b_trim.is_empty() {
                None
            } else {
                Some((b_trim.to_string(), t.to_string()))
            }
        });

        let (base_text, has_turns) = match split_opt {
            Some((b, _)) => (b, true),
            None => (orig_content.clone(), false),
        };
        let base_est = estimate_tokens(&base_text);

        if allow_first_overflow && staged.is_empty() {
            let full_est = estimate_tokens(&orig_content);
            let delta = full_est.saturating_sub(base_est);
            m.content = base_text;
            used += base_est;
            staged.push(StagedItem {
                mem: m,
                full_content: if has_turns { Some(orig_content) } else { None },
                base_tokens: base_est,
                turns_delta: delta,
            });
            continue;
        }

        let remaining = budget_tokens.saturating_sub(used);
        if remaining == 0 {
            break;
        }

        if base_est <= remaining {
            let full_est = estimate_tokens(&orig_content);
            let delta = full_est.saturating_sub(base_est);
            m.content = base_text;
            used += base_est;
            staged.push(StagedItem {
                mem: m,
                full_content: if has_turns { Some(orig_content) } else { None },
                base_tokens: base_est,
                turns_delta: delta,
            });
            continue;
        }

        let sum_est = estimate_tokens(&m.summary);
        if sum_est <= remaining {
            m.granularity = ReturnedGranularity::Summary;
            m.content = m.summary.clone();
            used += sum_est;
            staged.push(StagedItem {
                mem: m,
                full_content: None,
                base_tokens: sum_est,
                turns_delta: 0,
            });
        }
    }

    // Pass 2 (Surplus Verbatim Hydration with Incremental Quality-Aware Turn Deduplication):
    // `emitted_seen` is seeded from `initial_seen` (emitted Profiles) and updated ONLY with turns
    // actually emitted into `item.mem.content`.
    let mut surplus = budget_tokens.saturating_sub(used);
    if surplus > 0 {
        let mut emitted_seen: TurnQualityMap = initial_seen.cloned().unwrap_or_default();
        let distinct_sources: HashSet<SourceKey> =
            staged.iter().map(|s| source_key_of(&s.mem)).collect();

        let hydrate_item = |item: &mut StagedItem,
                            share: usize,
                            surplus_rem: &mut usize,
                            seen_map: &mut TurnQualityMap| {
            let Some(ref raw_full) = item.full_content else {
                return;
            };
            let deduped_full =
                dedupe_turns_with_quality(item.mem.source_id.as_deref(), raw_full, seen_map);
            let Some((base, turns_part)) = deduped_full.split_once("\nSource turns:\n") else {
                // All turns were already emitted at equal-or-better quality by earlier items.
                return;
            };
            let eff_delta = estimate_tokens(&deduped_full).saturating_sub(item.base_tokens);
            if eff_delta <= share {
                item.mem.content = deduped_full;
                *surplus_rem = surplus_rem.saturating_sub(eff_delta);
                record_turn_quality(seen_map, item.mem.source_id.as_deref(), &item.mem.content);
            } else if share >= 24 {
                if let Some(trimmed) = trim_turns_block_to_budget(base, turns_part, share) {
                    let added = estimate_tokens(&trimmed).saturating_sub(item.base_tokens);
                    item.mem.content = trimmed;
                    *surplus_rem = surplus_rem.saturating_sub(added);
                    record_turn_quality(
                        seen_map,
                        item.mem.source_id.as_deref(),
                        &item.mem.content,
                    );
                }
            }
        };

        if distinct_sources.len() <= 2 {
            // Greedy rank-order hydration with surplus trimming (prevents CJK/2-session drop cliff).
            for item in &mut staged {
                if surplus == 0 {
                    break;
                }
                let share = surplus;
                hydrate_item(item, share, &mut surplus, &mut emitted_seen);
            }
        } else {
            // Max-Min Water-Filling across surviving memories with `\nSource turns:\n` (turns_delta ASC).
            let mut hyd_indices: Vec<usize> = staged
                .iter()
                .enumerate()
                .filter_map(|(idx, s)| {
                    if s.full_content.is_some() && s.turns_delta > 0 {
                        Some(idx)
                    } else {
                        None
                    }
                })
                .collect();
            hyd_indices.sort_by_key(|&idx| (staged[idx].turns_delta, idx));

            let mut rem_count = hyd_indices.len();
            for idx in hyd_indices {
                if surplus == 0 || rem_count == 0 {
                    break;
                }
                let fair_share = surplus / rem_count;
                hydrate_item(&mut staged[idx], fair_share, &mut surplus, &mut emitted_seen);
                rem_count -= 1;
            }
        }
    }

    staged.into_iter().map(|s| s.mem).collect()
}

pub fn record_usage(trace: &mut RecallTrace, usage: &crate::backend::TokenUsage) {
    trace.llm_calls += 1;
    trace.total_prompt_tokens += usage.prompt_tokens;
    trace.total_cached_tokens += usage.cached_tokens;
    trace.total_completion_tokens += usage.completion_tokens;
}

#[cfg(test)]
#[allow(clippy::field_reassign_with_default)]
mod tests {
    use super::*;
    use crate::backend::{CompletionResponse, TokenUsage};
    use async_trait::async_trait;
    use std::sync::Mutex;

    struct RouterMock {
        responses: Mutex<Vec<String>>,
    }

    impl RouterMock {
        fn new(responses: Vec<&str>) -> Self {
            Self {
                responses: Mutex::new(responses.into_iter().map(str::to_string).collect()),
            }
        }
    }

    #[async_trait]
    impl LlmBackend for RouterMock {
        fn model_id(&self) -> &str {
            "router-mock"
        }

        async fn complete(&self, _req: CompletionRequest) -> Result<CompletionResponse> {
            let mut q = self.responses.lock().unwrap();
            let text = if q.is_empty() {
                "{}".to_string()
            } else {
                q.remove(0)
            };
            Ok(CompletionResponse {
                text,
                usage: TokenUsage {
                    prompt_tokens: 50,
                    cached_tokens: 0,
                    completion_tokens: 10,
                },
                latency_ms: 1,
            })
        }
    }

    fn make_record(id: i64, kind: MemoryKind, detail: &str, summary: &str) -> MemoryRecord {
        MemoryRecord {
            id,
            uuid: format!("u-{id}"),
            namespace: "ns".into(),
            memory_kind: kind,
            subject: if kind == MemoryKind::Profile {
                Some("user".into())
            } else {
                None
            },
            detail_tokens: crate::tokenizer::estimate_tokens(detail),
            detail_content: detail.into(),
            summary_tokens: crate::tokenizer::estimate_tokens(summary),
            summary_content: summary.into(),
            keywords: vec!["k".into()],
            summary_block_id: 1,
            source_id: Some(format!("s{id}")),
            event_time: None,
            status: crate::types::MemoryStatus::Active,
            access_count: 0,
            created_at: id,
            updated_at: id,
        }
    }

    #[tokio::test]
    async fn rule_a_profile_direct_hydration_gates_tentative_factual_hits_through_stage2() {
        let big_detail = "Detailed profile cue with rich context. ".repeat(30);
        let prof = make_record(1, MemoryKind::Profile, &big_detail, "Concise profile.");
        let mut cfg = HaroConfig::default();
        cfg.latency_token_budget = 256;
        cfg.cost_token_budget = 256;

        // 1) Under Factual with confidence 0.65 & needs_detail=true -> MUST run Stage 2 (and reject!)
        let mock_factual: Arc<dyn LlmBackend> = Arc::new(RouterMock::new(vec![
            r#"{"matches": [{"id": 1, "confidence": 0.65, "needs_detail": true}]}"#,
            r#"{"matches": []}"#,
        ]));
        let mut trace_f = RecallTrace::default();
        let hits_f = route_candidates(
            &cfg,
            &mock_factual,
            "Exact factual abstention query?",
            QueryIntent::Factual,
            &[],
            vec![(prof.clone(), 1)],
            &mut trace_f,
        )
        .await
        .unwrap();
        assert_eq!(trace_f.llm_calls, 2, "tentative Factual profile must go through Stage 2");
        assert!(hits_f.is_empty(), "Stage 2 rejection must protect abstention");

        // 2) Under Personalization with confidence 0.65 & needs_detail=true -> Rule A direct hydrates in 1 call!
        let mock_pers: Arc<dyn LlmBackend> = Arc::new(RouterMock::new(vec![
            r#"{"matches": [{"id": 1, "confidence": 0.65, "needs_detail": true}]}"#,
        ]));
        let mut trace_p = RecallTrace::default();
        let hits_p = route_candidates(
            &cfg,
            &mock_pers,
            "Recommend something for me?",
            QueryIntent::Personalization,
            &[],
            vec![(prof.clone(), 1)],
            &mut trace_p,
        )
        .await
        .unwrap();
        assert_eq!(trace_p.llm_calls, 1, "Personalization profile direct-hydrates with 0 Stage-2 calls");
        assert_eq!(hits_p.len(), 1);
        assert_eq!(hits_p[0].granularity, ReturnedGranularity::Detail);
        assert_eq!(hits_p[0].content, big_detail);
    }

    #[tokio::test]
    async fn rule_b_summary_direct_auto_hydrates_small_sets_with_zero_extra_calls() {
        let ep1 = make_record(
            1,
            MemoryKind::Episodic,
            &format!("Exact date July 3 at Oakridge. {}", "extra detail ".repeat(40)),
            "Visited Oakridge.",
        );
        let ep2 = make_record(
            2,
            MemoryKind::Episodic,
            &format!("Other session. {}", "padding words ".repeat(40)),
            "Other session.",
        );
        let mut cfg = HaroConfig::default();
        cfg.latency_token_budget = 256;
        cfg.cost_token_budget = 256;
        cfg.main_model_injection_budget = 4_096; // ep1 detail (~120 tok) <= 2048 -> Rule B upgrades to Detail!

        let mock: Arc<dyn LlmBackend> = Arc::new(RouterMock::new(vec![
            r#"{"matches": [{"id": 1, "confidence": 0.92, "needs_detail": false}]}"#,
        ]));
        let mut trace = RecallTrace::default();
        let hits = route_candidates(
            &cfg,
            &mock,
            "When did user visit Oakridge?",
            QueryIntent::Factual,
            &[],
            vec![(ep1, 1), (ep2, 1)],
            &mut trace,
        )
        .await
        .unwrap();
        assert_eq!(trace.route, Some(RecallRoute::SummaryDirect));
        assert_eq!(trace.llm_calls, 1, "Rule B must cost 0 extra LLM calls");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].granularity, ReturnedGranularity::Detail);
        assert!(hits[0].content.contains("July 3"));
    }

    #[test]
    fn cap_to_main_budget_places_profiles_first_and_enforces_35_percent_cap_when_episodics_exist() {
        let mk_prof = |id: i64, rep: usize| RecalledMemory {
            memory_id: id,
            memory_kind: MemoryKind::Profile,
            subject: Some("user".into()),
            granularity: ReturnedGranularity::Detail,
            content: "profile trait token ".repeat(rep),
            summary: format!("short profile {id}"),
            detail: "profile trait token ".repeat(rep),
            confidence: 0.90,
            keywords: vec!["p".into()],
            source_id: None,
            event_time: None,
        };
        let mk_ep = |id: i64, rep: usize| RecalledMemory {
            memory_id: id,
            memory_kind: MemoryKind::Episodic,
            subject: None,
            granularity: ReturnedGranularity::Detail,
            content: "episodic event token ".repeat(rep),
            summary: format!("short episodic {id}"),
            detail: "episodic event token ".repeat(rep),
            confidence: 0.95,
            keywords: vec!["e".into()],
            source_id: Some(format!("s{id}")),
            event_time: None,
        };

        // Mixed profiles + episodics under budget=400 (35% cap = 140 tokens for profiles)
        let mixed = cap_to_main_budget(
            vec![mk_ep(10, 40), mk_prof(1, 30), mk_prof(2, 30), mk_prof(3, 30)],
            400,
        );
        assert_eq!(
            mixed[0].memory_kind,
            MemoryKind::Profile,
            "profiles must be placed first"
        );
        let prof_toks: usize = mixed
            .iter()
            .filter(|m| m.memory_kind == MemoryKind::Profile)
            .map(|m| crate::tokenizer::estimate_tokens(&m.content))
            .sum();
        assert!(
            prof_toks <= 140,
            "profile share ({prof_toks}) must respect <=35% cap when episodic hits exist"
        );
        assert!(
            mixed.iter().any(|m| m.memory_id == 10),
            "episodic hit must NOT be starved by profiles"
        );

        // Profiles ONLY -> allowed to use up to 100% of main_budget!
        let prof_only = cap_to_main_budget(vec![mk_prof(1, 45), mk_prof(2, 45)], 400);
        let prof_only_toks: usize = prof_only
            .iter()
            .map(|m| crate::tokenizer::estimate_tokens(&m.content))
            .sum();
        assert!(
            prof_only_toks > 140 && prof_only.len() == 2,
            "profiles-only recall may use full main_budget"
        );
    }

    #[test]
    fn cap_to_main_budget_water_filling_cjk_trim_turn_to_tokens_and_isolated_primary_dedupe() {
        // 1) 8 distinct sessions x ~1,800-token verbatim details under 6,144 budget:
        //    ALL 8 MUST survive (>= base_detail, zero silent eviction), total <= 6,144.
        let big_turn = "verbose assistant essay sentence with details ".repeat(150);
        let mk_sess = |id: i64| RecalledMemory {
            memory_id: id,
            memory_kind: MemoryKind::Episodic,
            subject: None,
            granularity: ReturnedGranularity::Detail,
            content: format!(
                "Session {id} resolved fact.\nSource turns:\n[Turn 1 | user]: User fact {id}.\n[Turn 2 | assistant]: {big_turn}"
            ),
            summary: format!("Session {id} summary."),
            detail: format!(
                "Session {id} resolved fact.\nSource turns:\n[Turn 1 | user]: User fact {id}.\n[Turn 2 | assistant]: {big_turn}"
            ),
            confidence: 0.90 - (id as f32) * 0.01,
            keywords: vec![format!("k{id}")],
            source_id: Some(format!("sess_{id}")),
            event_time: Some(format!("2023-05-{:02}", id)),
        };
        let eight_in: Vec<RecalledMemory> = (1..=8).map(mk_sess).collect();
        let eight_out = cap_to_main_budget(eight_in, 6_144);
        assert_eq!(
            eight_out.len(),
            8,
            "Breadth-floor water-filling must keep all 8 distinct sessions"
        );
        let total_8: usize = eight_out.iter().map(|m| estimate_tokens(&m.content)).sum();
        assert!(
            total_8 <= 6_144,
            "Water-filled total ({total_8}) must stay <= 6,144 budget"
        );
        for (idx, m) in eight_out.iter().enumerate() {
            assert!(
                m.content.contains(&format!("Session {} resolved fact.", idx + 1)),
                "session {} lost its base_detail",
                idx + 1
            );
        }

        // 2) Single 6,500-token CJK essay under 6,144 budget hydrates into surplus (~90%+) instead of dropping 100% of Source turns.
        let cjk_essay: String = "中文长回复内容测试细节".repeat(650); // 6,500 CJK chars = 6,500 tokens
        let cjk_mem = RecalledMemory {
            memory_id: 100,
            memory_kind: MemoryKind::Episodic,
            subject: None,
            granularity: ReturnedGranularity::Detail,
            content: format!("中文基础事实。\nSource turns:\n[Turn 2 | assistant]: {cjk_essay}"),
            summary: "中文摘要。".into(),
            detail: format!("中文基础事实。\nSource turns:\n[Turn 2 | assistant]: {cjk_essay}"),
            confidence: 0.95,
            keywords: vec!["中文".into()],
            source_id: Some("cjk_sess".into()),
            event_time: None,
        };
        let cjk_out = cap_to_main_budget(vec![cjk_mem], 6_144);
        assert_eq!(cjk_out.len(), 1);
        assert!(
            cjk_out[0].content.contains("\nSource turns:\n"),
            "distinct_sources <= 2 must hydrate CJK essay into surplus instead of dropping all turns"
        );
        let cjk_toks = estimate_tokens(&cjk_out[0].content);
        assert!(
            cjk_toks <= 6_144 && cjk_toks > 4_000,
            "CJK essay should hydrate most of 6,144 surplus without overflowing (got {cjk_toks})"
        );

        // 3) Token-safe CJK trimmer: 22-char CJK turn (22 tokens) under avail_tokens=15 terminates cleanly and <= 15.
        let cjk_22 = "一二三四五六七八九十甲乙丙丁戊己庚辛壬癸子丑";
        let trimmed_opt = trim_turn_to_tokens("[Turn 1 | user]: ", cjk_22, 15);
        if let Some(t) = trimmed_opt {
            assert!(
                estimate_tokens(&t) <= 15,
                "trimmed CJK turn exceeded avail_tokens=15: {}",
                estimate_tokens(&t)
            );
        }
        // Tiny budget below header + 8 immediately returns None (never emits bare stub)
        assert_eq!(trim_turn_to_tokens("[Turn 14 | assistant]: ", cjk_22, 10), None);

        // 4) Kind-isolated primary dedupe: 350-char clipped Profile turn NEVER strips full 2,000-char Episodic turn!
        let long_user_turn = "Detailed user story about building HaroMemory. ".repeat(45);
        let clipped_profile_turn = format!(
            "{} ... [trimmed] ... {}",
            &long_user_turn[..100],
            &long_user_turn[long_user_turn.len() - 40..]
        );
        let prof_same_sess = RecalledMemory {
            memory_id: 201,
            memory_kind: MemoryKind::Profile,
            subject: Some("user".into()),
            granularity: ReturnedGranularity::Detail,
            content: format!(
                "User builds HaroMemory.\nSource turns:\n[Turn 1 | user]: {clipped_profile_turn}"
            ),
            summary: "User builds HaroMemory.".into(),
            detail: format!(
                "User builds HaroMemory.\nSource turns:\n[Turn 1 | user]: {clipped_profile_turn}"
            ),
            confidence: 0.95,
            keywords: vec!["HaroMemory".into()],
            source_id: Some("shared_s1".into()),
            event_time: None,
        };
        let ep_same_sess = RecalledMemory {
            memory_id: 202,
            memory_kind: MemoryKind::Episodic,
            subject: None,
            granularity: ReturnedGranularity::Detail,
            content: format!(
                "User described HaroMemory story.\nSource turns:\n[Turn 1 | user]: {long_user_turn}"
            ),
            summary: "User described HaroMemory story.".into(),
            detail: format!(
                "User described HaroMemory story.\nSource turns:\n[Turn 1 | user]: {long_user_turn}"
            ),
            confidence: 0.90,
            keywords: vec!["HaroMemory".into()],
            source_id: Some("shared_s1".into()),
            event_time: None,
        };
        let iso_out = cap_to_main_budget(vec![prof_same_sess, ep_same_sess], 4_000);
        let ep_res = iso_out.iter().find(|m| m.memory_id == 202).unwrap();
        assert!(
            ep_res.content.contains(&long_user_turn),
            "clipped Profile turn must NEVER strip full Episodic turn from same session"
        );

        // 5) Same-session duplicate Episodic primaries dedupe identical Turn 2 cleanly (source_id: None stays singleton).
        let ep_dup_a = RecalledMemory {
            memory_id: 301,
            memory_kind: MemoryKind::Episodic,
            subject: None,
            granularity: ReturnedGranularity::Detail,
            content: "Fact A.\nSource turns:\n[Turn 2 | assistant]: Huge shared reply text.".into(),
            summary: "Fact A.".into(),
            detail: "Fact A.\nSource turns:\n[Turn 2 | assistant]: Huge shared reply text.".into(),
            confidence: 0.95,
            keywords: vec!["a".into()],
            source_id: Some("dup_sess".into()),
            event_time: None,
        };
        let ep_dup_b = RecalledMemory {
            memory_id: 302,
            memory_kind: MemoryKind::Episodic,
            subject: None,
            granularity: ReturnedGranularity::Detail,
            content: "Fact B.\nSource turns:\n[Turn 2 | assistant]: Huge shared reply text.".into(),
            summary: "Fact B.".into(),
            detail: "Fact B.\nSource turns:\n[Turn 2 | assistant]: Huge shared reply text.".into(),
            confidence: 0.85,
            keywords: vec!["b".into()],
            source_id: Some("dup_sess".into()),
            event_time: None,
        };
        let dedup_out = cap_to_main_budget(vec![ep_dup_a, ep_dup_b], 4_000);
        assert!(dedup_out[0].content.contains("Huge shared reply text."));
        assert_eq!(
            dedup_out[1].content, "Fact B.",
            "duplicate primary Turn 2 must be stripped cleanly without dangling Source turns trailer"
        );

        // source_id: None items are treated as distinct singletons (never deduped against each other)
        let none_a = RecalledMemory {
            memory_id: 401,
            memory_kind: MemoryKind::Episodic,
            subject: None,
            granularity: ReturnedGranularity::Detail,
            content: "Note A.\nSource turns:\n[Turn 1 | user]: Text A.".into(),
            summary: "Note A.".into(),
            detail: "Note A.\nSource turns:\n[Turn 1 | user]: Text A.".into(),
            confidence: 0.90,
            keywords: vec!["n".into()],
            source_id: None,
            event_time: None,
        };
        let none_b = RecalledMemory {
            memory_id: 402,
            memory_kind: MemoryKind::Episodic,
            subject: None,
            granularity: ReturnedGranularity::Detail,
            content: "Note B.\nSource turns:\n[Turn 1 | user]: Text A.".into(),
            summary: "Note B.".into(),
            detail: "Note B.\nSource turns:\n[Turn 1 | user]: Text A.".into(),
            confidence: 0.80,
            keywords: vec!["n".into()],
            source_id: None,
            event_time: None,
        };
        let none_out = cap_to_main_budget(vec![none_a, none_b], 4_000);
        assert!(none_out[1].content.contains("[Turn 1 | user]: Text A."));

        // 6) Incremental Pass-2 dedupe: when Primary #1's turns get trimmed/starved under tight budget,
        //    Primary #2's shorter untrimmed Turn 14 MUST survive (never stripped by pre-pass!).
        let huge_t2 = "verbose early draft essay content ".repeat(180);
        let p1_heavy = RecalledMemory {
            memory_id: 501,
            memory_kind: MemoryKind::Episodic,
            subject: None,
            granularity: ReturnedGranularity::Detail,
            content: format!(
                "Primary 1 fact.\nSource turns:\n[Turn 2 | assistant]: {huge_t2}\n[Turn 14 | assistant]: Final schedule: Admon Sunday 8am-4pm."
            ),
            summary: "Primary 1 summary.".into(),
            detail: format!(
                "Primary 1 fact.\nSource turns:\n[Turn 2 | assistant]: {huge_t2}\n[Turn 14 | assistant]: Final schedule: Admon Sunday 8am-4pm."
            ),
            confidence: 0.95,
            keywords: vec!["schedule".into()],
            source_id: Some("sched_s1".into()),
            event_time: None,
        };
        let p2_lean = RecalledMemory {
            memory_id: 502,
            memory_kind: MemoryKind::Episodic,
            subject: None,
            granularity: ReturnedGranularity::Detail,
            content: "Primary 2 fact.\nSource turns:\n[Turn 14 | assistant]: Final schedule: Admon Sunday 8am-4pm.".into(),
            summary: "Primary 2 summary.".into(),
            detail: "Primary 2 fact.\nSource turns:\n[Turn 14 | assistant]: Final schedule: Admon Sunday 8am-4pm.".into(),
            confidence: 0.90,
            keywords: vec!["Admon".into()],
            source_id: Some("sched_s1".into()),
            event_time: None,
        };
        let p3_other = RecalledMemory {
            memory_id: 503,
            memory_kind: MemoryKind::Episodic,
            subject: None,
            granularity: ReturnedGranularity::Detail,
            content: "Other session 3.\nSource turns:\n[Turn 1 | user]: Short turn 3.".into(),
            summary: "Other 3.".into(),
            detail: "Other session 3.\nSource turns:\n[Turn 1 | user]: Short turn 3.".into(),
            confidence: 0.85,
            keywords: vec!["other".into()],
            source_id: Some("sched_s3".into()),
            event_time: None,
        };
        let p4_other = RecalledMemory {
            memory_id: 504,
            memory_kind: MemoryKind::Episodic,
            subject: None,
            granularity: ReturnedGranularity::Detail,
            content: "Other session 4.\nSource turns:\n[Turn 1 | user]: Short turn 4.".into(),
            summary: "Other 4.".into(),
            detail: "Other session 4.\nSource turns:\n[Turn 1 | user]: Short turn 4.".into(),
            confidence: 0.80,
            keywords: vec!["other4".into()],
            source_id: Some("sched_s4".into()),
            event_time: None,
        };
        let wf_out = cap_to_main_budget(vec![p1_heavy, p2_lean, p3_other, p4_other], 240);
        assert!(
            wf_out
                .iter()
                .any(|m| m.content.contains("Admon Sunday 8am-4pm.")),
            "incremental Pass-2 dedupe + priority-protected trimming must preserve final Turn 14"
        );

        // 7) Cross-section Profile -> Episodic turn dedupe + compact-first Profile rendering (> 4 profiles):
        //    - Top 3 profiles keep turns; 4th/5th profiles compact to base_detail when > 4 profiles.
        //    - Identical untrimmed Turn 1 in Profile #1 strips duplicate Turn 1 from same-session Episodic #1,
        //      while a clipped Profile turn does NOT strip an untrimmed Episodic turn!
        let mut profs_and_eps: Vec<RecalledMemory> = (1..=5)
            .map(|i| RecalledMemory {
                memory_id: 600 + i,
                memory_kind: MemoryKind::Profile,
                subject: Some("user".into()),
                granularity: ReturnedGranularity::Detail,
                content: format!(
                    "Profile fact {i}.\nSource turns:\n[Turn 1 | user]: Shared turn text for p{i}."
                ),
                summary: format!("Profile {i}."),
                detail: format!(
                    "Profile fact {i}.\nSource turns:\n[Turn 1 | user]: Shared turn text for p{i}."
                ),
                confidence: 0.95 - (i as f32) * 0.02,
                keywords: vec!["p".into()],
                source_id: Some(format!("ps_{i}")),
                event_time: None,
            })
            .collect();
        // Episodic sharing `ps_1` and identical untrimmed Turn 1 -> Turn 1 deduped cleanly
        profs_and_eps.push(RecalledMemory {
            memory_id: 701,
            memory_kind: MemoryKind::Episodic,
            subject: None,
            granularity: ReturnedGranularity::Detail,
            content: "Episodic fact 1.\nSource turns:\n[Turn 1 | user]: Shared turn text for p1.".into(),
            summary: "Episodic 1.".into(),
            detail: "Episodic fact 1.\nSource turns:\n[Turn 1 | user]: Shared turn text for p1.".into(),
            confidence: 0.90,
            keywords: vec!["e".into()],
            source_id: Some("ps_1".into()),
            event_time: None,
        });
        let cs_out = cap_to_main_budget(profs_and_eps, 4_000);
        let p1_out = cs_out.iter().find(|m| m.memory_id == 601).unwrap();
        let p5_out = cs_out.iter().find(|m| m.memory_id == 605).unwrap();
        let e1_out = cs_out.iter().find(|m| m.memory_id == 701).unwrap();
        assert!(
            p1_out.content.contains("Shared turn text for p1."),
            "top-3 profile retains source turns"
        );
        assert_eq!(
            p5_out.content, "Profile fact 5.",
            "profiles beyond top-3 render compact base_detail when > 4 profiles"
        );
        assert_eq!(
            e1_out.content, "Episodic fact 1.",
            "identical untrimmed Turn 1 already rendered in Profile #1 must not be duplicated in Episodic #1"
        );

        // 8) quality_subsumes must NOT let a tiny head-truncated stub (30 chars) strip a longer trimmed turn (2000 chars)
        assert!(!quality_subsumes((true, 30), (false, 2000)));
        assert!(quality_subsumes((true, 2000), (false, 500)));
        assert!(quality_subsumes((false, 2000), (false, 500)));
        assert!(!quality_subsumes((false, 2000), (true, 2000)));
    }
}
