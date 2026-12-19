use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use serde::Deserialize;

use crate::backend::{extract_json_object, CompletionRequest, LlmBackend};
use crate::config::HaroConfig;
use crate::error::Result;
use crate::prefix::{
    build_detail_comparison_prompt_with_cues, build_summary_screening_prompt_with_cues,
};
use crate::types::{
    MemoryKind, MemoryRecord, QueryIntent, RecallRoute, RecallTrace, RecalledMemory,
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

    let mut direct_summary_hits: Vec<(MemoryRecord, f32)> = Vec::new();
    let mut final_results: Vec<RecalledMemory> = Vec::new();
    let mut need_detail_records: Vec<(MemoryRecord, f32)> = Vec::new();

    for item in screened {
        if let Some(rec) = by_id.get(&item.id) {
            // Minimal Rule A (Profile Direct-Hydration): hydrate already-compact Profile hits directly
            // when intent is Personalization/Inferential, or confidence >= 0.80, or !needs_detail.
            // Tentative Factual/Aggregation Profile hits (needs_detail && conf < 0.80) still go to Stage 2!
            let direct_hydrate_profile = rec.memory_kind == MemoryKind::Profile
                && (matches!(
                    intent,
                    QueryIntent::Personalization | QueryIntent::Inferential
                ) || item.confidence >= 0.80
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
                memory_kind: rec.memory_kind,
                subject: rec.subject.clone(),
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

    let refined = run_detail_comparison(
        config,
        backend,
        &detail_subset,
        &overlap_by_id,
        query_text,
        clue_axes,
        trace,
    )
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
///
/// When both `Profile` and `Episodic` hits are present, places `Profile` hits first and caps
/// total `Profile` share at `<= 35%` of `main_budget_tokens` (always keeping at least 1 profile
/// if it fits) so compact profiles never get drowned out yet never starve episodic evidence.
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
        let profile_cap = (main_budget_tokens.saturating_mul(35) / 100)
            .max(128)
            .min(main_budget_tokens);
        let mut out = Vec::new();
        let mut used = 0usize;
        for m in profiles {
            let est = crate::tokenizer::estimate_tokens(&m.content);
            if used + est <= profile_cap {
                used += est;
                out.push(m);
                continue;
            }
            let remaining = profile_cap.saturating_sub(used);
            let base_opt = m
                .content
                .split_once("\nSource turns:\n")
                .map(|(b, _)| b.trim())
                .filter(|b| !b.is_empty())
                .map(|b| (b.to_string(), crate::tokenizer::estimate_tokens(b)));
            if let Some((ref base_owned, base_est)) = base_opt {
                if base_est <= remaining {
                    let mut degraded = m;
                    degraded.content = base_owned.clone();
                    used += base_est;
                    out.push(degraded);
                    continue;
                }
            }
            let sum_est = crate::tokenizer::estimate_tokens(&m.summary);
            if sum_est <= remaining {
                let mut degraded = m;
                degraded.granularity = ReturnedGranularity::Summary;
                degraded.content = degraded.summary.clone();
                used += sum_est;
                out.push(degraded);
            } else if out.is_empty() {
                // First profile fallback when even summary exceeded a tiny 35% cap:
                // prefer summary, then base_detail, then full content so episodic evidence isn't starved.
                if sum_est <= main_budget_tokens {
                    let mut degraded = m;
                    degraded.granularity = ReturnedGranularity::Summary;
                    degraded.content = degraded.summary.clone();
                    used += sum_est;
                    out.push(degraded);
                } else if let Some((base_owned, base_est)) = base_opt {
                    if base_est <= main_budget_tokens {
                        let mut degraded = m;
                        degraded.content = base_owned;
                        used += base_est;
                        out.push(degraded);
                    } else if est <= main_budget_tokens {
                        used += est;
                        out.push(m);
                    }
                } else if est <= main_budget_tokens {
                    used += est;
                    out.push(m);
                }
            }
        }
        let remaining_budget = main_budget_tokens.saturating_sub(used);
        if remaining_budget > 0 {
            out.extend(cap_tiered_inner(episodic, remaining_budget, out.is_empty()));
        }
        return out;
    }

    cap_tiered_inner(memories, main_budget_tokens, true)
}

fn cap_tiered_inner(
    memories: Vec<RecalledMemory>,
    budget_tokens: usize,
    allow_first_overflow: bool,
) -> Vec<RecalledMemory> {
    let mut out = Vec::new();
    let mut used = 0usize;
    for mut m in memories {
        let est = crate::tokenizer::estimate_tokens(&m.content);
        if (allow_first_overflow && out.is_empty()) || used + est <= budget_tokens {
            used += est;
            out.push(m);
            continue;
        }

        let remaining = budget_tokens.saturating_sub(used);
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
}
