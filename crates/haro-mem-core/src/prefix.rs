use crate::types::{KeywordEntry, MemoryRecord, RecalledMemory};

/// Fixed system prompt for First Fixed Prefix (Global Keyword Pool).
/// Strictly separated from closing tags so append-only keyword entries preserve
/// 100% prefix token identity for KV Cache reuse!
const KEYWORD_PREFIX_HEADER: &str = "\
You are the HaroMemory routing engine.
Below is an append-only registry of memory keywords (one per line, format `<kw_id>:<keyword>`).
Infer the query intent and select relevant keywords from `<keyword_pool>` (up to 10; up to 15 for broad aggregation, troubleshooting, or preference queries; empty if none match):
1. Factual / Temporal / State-Update: exact entities, projects, events, dates, attributes, decisions, and prior states.
2. Advice / Workflow / Troubleshooting / Personalization: domain cues plus transferable user or environment context — preferences, rules/conventions, constraints, owned tools/gear/accounts, known caveats/past fixes, habits, and analogous prior choices (even when the specific target, project, place, or occasion differs).
3. Aggregation / Counting / Listing / Multi-Hop: target category AND concrete subcategories, sibling items, or related activities.
Match semantically across languages (e.g., English queries MUST match equivalent CJK/non-English keywords and vice versa).
Exclude incidental word collisions or tangential terms. Copy `<exact_text>` verbatim in its original script from `<keyword_pool>` (never translate or invent terms).
Respond ONLY with valid JSON: {\"keywords\": [\"<exact_text>\", ...], \"kw_ids\": [<int>, ...]}.
If none are relevant, return {\"keywords\": [], \"kw_ids\": []}.

<keyword_pool>
";

/// Fixed system prompt for Second Fixed Prefix (Sealed/Active Summary Block Bi).
const SUMMARY_BLOCK_PREFIX_HEADER: &str = "\
You are the HaroMemory fallback scanner.
Below is an immutable block of memory summaries (one per line, format `<memory_id>:<summary>`).
Identify ALL relevant memories across languages using intent-adaptive relevance:
1. Factual / Temporal / State-Update: direct facts, entities, decisions, timelines, and state changes.
2. Advice / Workflow / Troubleshooting / Personalization: transferable user or environment context in the same or adjacent domain — preferences, rules/conventions, constraints, owned tools/gear/accounts, known caveats/past fixes, habits, and analogous prior choices (even when the specific target, project, place, or occasion differs).
3. Aggregation / Counting / Listing / Multi-Hop: every distinct event, item, entry, or subcategory instance in the queried category.
Omit unrelated summaries or incidental word collisions.
Score confidence in [0.0, 1.0]: 0.90-1.00 complete direct factual answer or explicit rule; 0.60-0.89 transferable preference/caveat/analogous choice or partial aggregation item (keep any single partial aggregation item <=0.85); 0.50-0.59 secondary context; omit <0.50.
Respond ONLY with valid JSON: {\"matches\": [{\"id\": <int>, \"confidence\": <float>}, ...]}.
If none are relevant, return {\"matches\": []}.

<summary_block>
";

/// Build the First Fixed Prefix (keyword pool) and Dynamic Suffix (query).
/// Notice:
/// - `system_prefix` ends right after the last entry's `\n` (token-boundary isolated, NO closing tag!)
/// - `user_suffix` carries the closing marker + query text
pub fn build_keyword_selection_prompt(
    keywords: &[KeywordEntry],
    query_text: &str,
) -> (String, String) {
    let mut prefix = String::with_capacity(KEYWORD_PREFIX_HEADER.len() + keywords.len() * 24);
    prefix.push_str(KEYWORD_PREFIX_HEADER);
    for kw in keywords {
        prefix.push_str(&kw.kw_id.to_string());
        prefix.push(':');
        prefix.push_str(&kw.text.replace(['\r', '\n'], " "));
        prefix.push('\n');
    }

    let suffix = format!(
        "</keyword_pool>\n<query>\n{query_text}\n</query>\nSelect relevant verbatim keywords and matching kw_ids (up to 15, or [] if none match; match across languages and include transferable domain/preference and subcategory cues). JSON only."
    );
    (prefix, suffix)
}

/// Build the Second Fixed Prefix (summary block Bi) and Dynamic Suffix (query).
/// Each summary block starts cleanly at position 0 with identical header, ensuring exact
/// mathematical equivalence under causal attention + RoPE without cross-block KV splicing!
pub fn build_summary_block_scan_prompt(
    summaries: &[(i64, String)],
    query_text: &str,
) -> (String, String) {
    let mut prefix =
        String::with_capacity(SUMMARY_BLOCK_PREFIX_HEADER.len() + summaries.len() * 120);
    prefix.push_str(SUMMARY_BLOCK_PREFIX_HEADER);
    for (mid, summary) in summaries {
        prefix.push_str(&mid.to_string());
        prefix.push(':');
        prefix.push_str(&summary.replace(['\r', '\n'], " "));
        prefix.push('\n');
    }

    let suffix = format!(
        "</summary_block>\n<query>\n{query_text}\n</query>\nReturn matching ids and confidences across languages (include transferable rules/preferences/analogous choices and partial aggregation items; omit unrelated ones or return {{\"matches\": []}}). JSON only."
    );
    (prefix, suffix)
}

/// Build prompt for multi-memory atomic extraction (`remember()`).
/// Separates episodic/technical outcomes from transferable profile/rules and indexes both
/// concrete anchors and transferable domain cues for cross-lingual vectorless recall.
pub fn build_session_extraction_prompt(
    window_transcript: &str,
    session_time: Option<&str>,
    reference_keywords: &[String],
    min_kw: usize,
    max_kw: usize,
    max_memories: usize,
) -> (String, String) {
    let time_rule = match session_time {
        Some(ts) => format!(
            "Session timestamp is `{ts}`. Anchor any relative date ('yesterday', 'last week', 'next month') into an explicit absolute date/timeframe using `{ts}`."
        ),
        None => "Preserve any dates or timeframes mentioned verbatim.".to_string(),
    };

    let system = format!(
        "\
You are the HaroMemory atomic memory extractor.
Extract 1 to {max_memories} ATOMIC, SELF-CONTAINED long-term memories (1 memory for a single-fact note — never over-split short notes; up to {max_memories} for multi-topic sessions).

WHAT TO CAPTURE (prioritize every brief user/project fact, preference, rule, constraint, or owned tool BEFORE assistant lists):
1. Episodic, Factual & Technical Outcomes: personal/work facts, events, plans, counts/metrics, state updates, architectural decisions & rationale, verified root-cause fixes/caveats, and specific assistant recommendations, lists, or answers the user requested or engaged with (keep one topic's list or answer in 1 memory via `turn_indices`; split only across distinct durable topics; skip transient chitchat, raw logs, and abandoned debugging guesses).
2. Transferable Profile & Rules: enduring preferences (likes, dislikes, criteria, style), hard constraints/restrictions (allergies, dietary/medical rules, budget/time limits, strict \"never/avoid\" rules), expertise/skill level, conventions/rules, owned tools/gear/environments/accounts, and routines — even if implied by a single situational request, state the reusable trait directly instead of \"User asked about X\".
- Only compress to 1 brief summary memory if the input is purely generic Q&A or ephemeral chatter with zero personal/project facts, preferences, rules, owned tools, or engaged assistant outputs.
- Write `detail` and `summary` in the primary language of the input; preserve exact proper nouns, code symbols, CLI commands, file paths, and identifiers verbatim.
- {time_rule}

DESIGN EACH FIELD FOR 3-LAYER RETRIEVAL:
- `keywords` (Layer 3 — {min_kw} to {max_kw} terms, Dual-Axis):
  - Axis 1 (Concrete Anchors): exact named entities, people, places, projects, tools, brands, code/error identifiers, titles, or specific items/activities in their original form (for state changes like \"moved from X to Y\" or \"switched from A to B\", include BOTH old and new entities).
  - Axis 2 (Transferable Domain Cues, 1-3 terms): broader domain, category, or decision-context nouns a differently phrased future query would use across contexts.
  - Reuse exact terms from `Existing standard keywords` when semantically equivalent — even across languages — to avoid duplicate tags and keep conflict detection aligned.
  - Keep terms short (1-3 words or 2-6 CJK chars). NEVER use meta-filler (\"user\", \"assistant\", \"chat\", \"question\", \"advice\", \"用户\", \"助手\", \"对话\", \"问题\") or bare domain-free tags (\"preference\", \"fact\", \"update\", \"favorite\", \"偏好\", \"事实\", \"更新\") in any language.
- `summary` (Layer 2 — <=28 words or ~50 CJK chars, self-contained):
  - Scanned alone by screening, fallback, and conflict resolution. Never write vague meta-text (\"User talked about X\") or leave unresolved pronouns/relative dates.
  - Lead with explicit subject + predicate (\"<User or speaker name> prefers/avoids/uses/currently...\", \"Project X uses...\", \"On <env>, ...\", \"Resolved <issue> by...\", \"Assistant recommended...\" — in the input's language).
  - Put transferable rules/preferences/constraints/expertise/tools FIRST and situational context second; preserve exact names, key recommended titles/items, negations/thresholds (\"allergic to\", \"never\", \"under ...\"), paths/commands, counts, totals vs additions (\"total\", \"currently\", \"additional\", \"switched from X to Y\"), and absolute dates.
- `detail` (Layer 1) & `turn_indices`:
  - `detail`: 1-3 concise fully resolved sentences (no unresolved pronouns or relative dates; do not pad short notes); rely on `turn_indices` for verbatim evidence.
  - `turn_indices`: 1 to 3 raw integers copied verbatim from `[Turn k | ...]` labels (e.g., `[7, 8]`, integers only — never strings; never renumber from 1 if the window starts at a higher turn; include assistant/tool turns when preserving verified fixes, exact commands/configs, recommendations, or detailed answers).

Respond ONLY with valid JSON:
{{\"memories\": [{{\"detail\": \"...\", \"summary\": \"...\", \"keywords\": [\"...\", ...], \"turn_indices\": [1, 2]}}, ...]}}."
    );

    let vocab_hint = if reference_keywords.is_empty() {
        String::new()
    } else {
        format!(
            "\nExisting standard keywords (reuse exact terms when semantically equivalent, even across languages, especially for Axis 2 domain cues):\n{}\n",
            reference_keywords.join(", ")
        )
    };

    let user = format!(
        "{vocab_hint}<conversation_window>\n{window_transcript}\n</conversation_window>\nExtract all durable atomic memories as JSON only."
    );
    (system, user)
}

/// Build prompt for Branch 1: Direct Full-Detail Comparison (`S_detail <= T_th`).
pub fn build_detail_comparison_prompt(
    candidates: &[MemoryRecord],
    query_text: &str,
) -> (String, String) {
    let system = "\
You are the HaroMemory relevance filter.
Compare the query against the candidate FULL memory details below (matching semantically across languages) and select every memory that genuinely helps answer, verify, troubleshoot, or personalize a response.
Apply intent-adaptive relevance:
1. Factual / Temporal / State-Update: keep direct facts, entities, decisions, timelines, and state changes.
2. Advice / Workflow / Troubleshooting / Personalization: keep TRANSFERABLE user or environment context in the same or adjacent domain — preferences, rules/conventions, constraints, owned tools/gear/accounts, known caveats/past fixes, and analogous prior choices or decisions, EVEN WHEN the specific target, project, place, brand, or occasion differs.
3. Aggregation / Counting / Listing / Multi-Hop: keep EVERY distinct event, item, entry, or subcategory instance in the queried category or reasoning chain.
Reject unrelated domains or incidental word collisions.
Confidence in [0.0, 1.0]: 0.85-1.00 direct factual match/explicit rule or constraint; 0.60-0.84 transferable preference/caveat/analogous choice or one partial aggregation item; 0.50-0.59 secondary context; omit <0.50.
Respond ONLY with valid JSON: {\"matches\": [{\"id\": <int>, \"confidence\": <float>}, ...]}.
If none are relevant, return {\"matches\": []}."
        .to_string();

    let mut body = String::from("<candidates_detail>\n");
    for m in candidates {
        match m.event_time.as_deref().filter(|t| !t.is_empty()) {
            Some(ts) => {
                body.push_str(&format!("[id={} | time={}]\n{}\n---\n", m.id, ts, m.detail_content))
            }
            None => body.push_str(&format!("[id={}]\n{}\n---\n", m.id, m.detail_content)),
        }
    }
    body.push_str(&format!(
        "</candidates_detail>\n<query>\n{query_text}\n</query>\nReturn matching ids and confidences across languages (include transferable rules/preferences/analogous choices and partial aggregation items; omit unrelated ones or return {{\"matches\": []}}). JSON only."
    ));
    (system, body)
}

/// Build prompt for Branch 2: Summary Screening + Sufficiency Check (`S_detail > T_th`).
pub fn build_summary_screening_prompt(
    candidates: &[MemoryRecord],
    query_text: &str,
) -> (String, String) {
    let system = "\
You are the HaroMemory adaptive granularity filter.
Compare the query against the candidate memory SUMMARIES below (matching semantically across languages) and select every memory that genuinely helps answer, verify, troubleshoot, or personalize a response:
1. Factual / Temporal / State-Update: direct facts, entities, decisions, timelines, state changes.
2. Advice / Workflow / Troubleshooting / Personalization: transferable user or environment context in the same or adjacent domain (preferences, rules/conventions, constraints, owned tools/gear/accounts, known caveats/past fixes, analogous prior choices — even when the specific target, project, place, or occasion differs).
3. Aggregation / Counting / Listing / Multi-Hop: every distinct event, item, entry, or subcategory instance in the queried category.
Omit unrelated summaries or incidental word collisions.
For each match output:
- id: memory id
- confidence: 0.85-1.00 direct match/explicit rule or constraint; 0.60-0.84 transferable context or partial aggregation item; 0.50-0.59 weak supporting context; omit <0.50
- needs_detail: false ONLY if the summary already explicitly states the exact concrete answer, value, rule, or decision asked by the query; otherwise true (default to true whenever the summary only mentions the topic/event or omits specifics such as exact names, reasons, commands, configs, paths, parameters, error details, lists, steps, amounts/dates, quotes, or recommendations).
Respond ONLY with valid JSON:
{\"matches\": [{\"id\": <int>, \"confidence\": <float>, \"needs_detail\": <bool>}, ...]}.
If none are relevant, return {\"matches\": []}."
        .to_string();

    let mut body = String::from("<candidates_summary>\n");
    for m in candidates {
        match m.event_time.as_deref().filter(|t| !t.is_empty()) {
            Some(ts) => {
                body.push_str(&format!("[id={} | time={}] {}\n", m.id, ts, m.summary_content))
            }
            None => body.push_str(&format!("[id={}] {}\n", m.id, m.summary_content)),
        }
    }
    body.push_str(&format!(
        "</candidates_summary>\n<query>\n{query_text}\n</query>\nReturn matching ids, confidences, and needs_detail (include transferable rules/preferences and partial aggregation items; [] if none match). JSON only."
    ));
    (system, body)
}

/// Build prompt for write-time batch conflict resolution (`ADD / UPDATE / SKIP`).
/// Invoked ONLY when newly extracted memories share >=2 keyword overlap with existing active memories,
/// enabling LSM-style tombstoning (`superseded`) of outdated facts with zero sealed-block mutation!
pub fn build_conflict_resolution_prompt(
    new_candidates: &[(usize, &str, &str)],
    existing: &[MemoryRecord],
) -> (String, String) {
    let system = "\
You are the HaroMemory conflict resolver.
Compare each NEW candidate against the EXISTING active memories (`summary` + `time`), evaluating semantic equivalence and contradiction across languages.
Note: `UPDATE` permanently hides (tombstones) `supersede_ids` from future recall.

For each candidate `idx`, choose ONE action:
- \"ADD\": default choice for any distinct event, additional item/entry/project/trip/expense, separate bug/fix/decision in the same subsystem, complementary preference/rule/constraint, or partial detail that does NOT invalidate existing facts.
- \"UPDATE\": ONLY when BOTH hold:
  (1) Mutual exclusion: the candidate replaces, corrects, resolves, or reverses the EXACT SAME single-valued mutable state, setting, or rule so the old value is NO LONGER TRUE (e.g., current location/role/status, default model/tool/config/path, routine frequency, explicit new total replacing an old total, or reversed preference/policy — NOT an additional item, separate incident, or complementary rule).
  (2) Non-loss: tombstoning `supersede_ids` will NOT erase other still-valid facts, distinct items, or separate events absent from the candidate.
  List outdated existing IDs in `supersede_ids`.
- \"SKIP\": ONLY if the candidate adds zero new durable information beyond an existing memory (even in another language), OR is a strictly older outdated value superseded by a newer existing memory.

CRITICAL RULES:
- Timestamps (`time=...`): NEVER let an OLDER candidate supersede a NEWER existing memory — if strictly older than a conflicting existing memory, choose \"SKIP\"; if equal/missing, choose \"UPDATE\" only for clear direct contradiction, else \"ADD\".
- Never let an additive event or separate incident (even on the same topic/date) or a complementary preference/rule supersede or skip existing memories. When in doubt between \"ADD\" and \"UPDATE\", choose \"ADD\".
- Copy exact `idx` from `<new_candidates>` and existing `id` from `<existing_memories>`; use `\"supersede_ids\": []` for `\"ADD\"` or `\"SKIP\"`.

Respond ONLY with valid JSON:
{\"decisions\": [{\"idx\": <int>, \"action\": \"ADD\"|\"UPDATE\"|\"SKIP\", \"supersede_ids\": [<int>, ...]}]}."
        .to_string();

    let mut body = String::from("<existing_memories>\n");
    for m in existing {
        match m.event_time.as_deref().filter(|t| !t.is_empty()) {
            Some(ts) => body.push_str(&format!("[id={} | time={}] {}\n", m.id, ts, m.summary_content)),
            None => body.push_str(&format!("[id={}] {}\n", m.id, m.summary_content)),
        }
    }
    body.push_str("</existing_memories>\n<new_candidates>\n");
    for &(idx, ts, summary) in new_candidates {
        if ts.is_empty() {
            body.push_str(&format!("[idx={}] {}\n", idx, summary));
        } else {
            body.push_str(&format!("[idx={} | time={}] {}\n", idx, ts, summary));
        }
    }
    body.push_str("</new_candidates>\nOutput JSON only.");
    (system, body)
}

/// Build prompt for 1-hop iterative multi-hop / cross-session aggregation completeness check.
pub fn build_multihop_followup_prompt(
    query_text: &str,
    recalled: &[RecalledMemory],
) -> (String, String) {
    build_multihop_followup_prompt_with_keywords(query_text, recalled, &[])
}

/// Build prompt for 1-hop iterative multi-hop completeness check, including Pass 1's
/// `already_searched_keywords` and concise resolved `base_detail` previews so Pass 2 sees
/// bridge entities and explores orthogonal subcategories/cues instead of repeating.
pub fn build_multihop_followup_prompt_with_keywords(
    query_text: &str,
    recalled: &[RecalledMemory],
    already_searched_keywords: &[String],
) -> (String, String) {
    let system = "\
You are the HaroMemory multi-hop completeness checker.
Given the query, Pass 1 searched keywords, and memories retrieved so far, decide whether a SECOND targeted search (`followup_query`) is needed to wake up additional keywords and memories.
Default to `{\"sufficient\": true}` if Pass 1 already clearly answers a straightforward factual/state query.
Trigger a follow-up (`sufficient: false`) when ANY apply:
1. Multi-hop bridge: Pass 1 surfaced a concrete entity (person, place, project, tool, organization, item) that must itself be looked up to answer the query.
2. Aggregation / Counting / Listing / Timeline: the query asks for a total, count, list, or cross-session synthesis; probe orthogonal subcategories, item types, or related concepts within the queried domain NOT yet in `<already_searched_keywords>` or Pass 1.
3. Advice / Workflow / Troubleshooting / Personalization: the query asks for tailored advice, planning, setup, or debugging, and Pass 1 lacks concrete user/environment preferences, rules, constraints, owned tools/accounts, known caveats, or analogous prior choices; generalize past the narrow current target, project, place, or occasion to search for broader domain rules, tools, and past decisions.
4. Empty Pass 1 (`(none)`) with plausible missed framing: if the query uses narrow situational framing, indirect wording/synonyms, mixed-language/transliterated terms, or a different language than `<already_searched_keywords>`, return `sufficient: false` with a broadened or cross-lingual `followup_query` in the SAME domain; if it is already a direct, unambiguous lookup of an absent entity/topic, return `{\"sufficient\": true}`.
CRITICAL: `followup_query` drives BOTH keyword lookup and relevance filtering — it MUST be a focused, domain-specific natural search phrase (never repeat/lightly paraphrase the original query, and never use vague catch-alls like \"user preferences\" or \"hobbies\" alone).
Respond ONLY with valid JSON:
{\"sufficient\": true} OR {\"sufficient\": false, \"followup_query\": \"<focused domain-specific search query>\"}."
        .to_string();

    let mut body = format!("<query>\n{query_text}\n</query>\n");
    if !already_searched_keywords.is_empty() {
        body.push_str(&format!(
            "<already_searched_keywords>\n{}\n</already_searched_keywords>\n",
            already_searched_keywords.join(", ")
        ));
    }
    body.push_str("<retrieved_so_far>\n");
    if recalled.is_empty() {
        body.push_str("(none)\n");
    } else {
        for m in recalled.iter().take(12) {
            let base_detail = m
                .detail
                .split("\nSource turns:\n")
                .next()
                .unwrap_or("")
                .trim();
            let detail_extra: String = if !base_detail.is_empty() && base_detail != m.summary.trim()
            {
                let snippet: String = base_detail.chars().take(240).collect();
                format!(" | detail: {snippet}")
            } else {
                String::new()
            };
            match m.event_time.as_deref().filter(|t| !t.is_empty()) {
                Some(ts) => body.push_str(&format!(
                    "[id={} | time={}] {}{}\n",
                    m.memory_id, ts, m.summary, detail_extra
                )),
                None => body.push_str(&format!(
                    "[id={}] {}{}\n",
                    m.memory_id, m.summary, detail_extra
                )),
            }
        }
    }
    body.push_str("</retrieved_so_far>\nReturn JSON only.");
    (system, body)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn append_only_keyword_prefix_is_strict_byte_prefix() {
        let kw1 = KeywordEntry {
            kw_id: 1,
            namespace: "default".into(),
            text: "PostgreSQL".into(),
            seq_no: 1,
            block_id: 1,
            active_ref_count: 1,
        };
        let kw2 = KeywordEntry {
            kw_id: 2,
            namespace: "default".into(),
            text: "连接池调优".into(),
            seq_no: 2,
            block_id: 1,
            active_ref_count: 1,
        };
        let (p1, _) = build_keyword_selection_prompt(std::slice::from_ref(&kw1), "query A");
        let (p2, _) = build_keyword_selection_prompt(&[kw1, kw2], "query B");
        assert!(
            p2.starts_with(&p1),
            "Appending a new keyword MUST preserve exact byte prefix for KV cache reuse!"
        );
        assert!(p1.ends_with('\n'));
        assert!(p2.ends_with('\n'));
    }

    #[test]
    fn append_only_summary_block_prefix_is_strict_byte_prefix() {
        let s1 = (10, "Resolved OOM by setting max_connections=200".to_string());
        let s2 = (11, "User prefers Rust and Apple Silicon".to_string());
        let (p1, _) = build_summary_block_scan_prompt(std::slice::from_ref(&s1), "q1");
        let (p2, _) = build_summary_block_scan_prompt(&[s1, s2], "q2");
        assert!(p2.starts_with(&p1));
    }

    #[test]
    fn hundred_incremental_appends_preserve_strict_byte_prefix_and_sanitize_newlines() {
        let mut kws = Vec::new();
        let mut prev_prefix = String::new();
        for i in 1..=100i64 {
            kws.push(KeywordEntry {
                kw_id: i,
                namespace: "default".into(),
                text: format!("关键词_{i}\n带换行_🚀"),
                seq_no: i,
                block_id: 1,
                active_ref_count: 1,
            });
            let (prefix, suffix) = build_keyword_selection_prompt(&kws, "test query");
            if !prev_prefix.is_empty() {
                assert!(
                    prefix.starts_with(&prev_prefix),
                    "strict byte prefix broken at append #{i}"
                );
            }
            assert!(prefix.ends_with('\n'));
            assert!(
                !prefix.contains("</keyword_pool>"),
                "closing tag must live strictly in user_suffix"
            );
            assert!(suffix.starts_with("</keyword_pool>\n"));
            // Ensure embedded newline inside keyword text was sanitized to space
            let last_line = prefix.lines().last().unwrap();
            assert!(last_line.contains(&format!("{i}:关键词_{i} 带换行_🚀")));
            prev_prefix = prefix;
        }
    }

    #[test]
    fn conflict_and_multihop_prompts_handle_empty_and_timestamps() {
        let (msys, musr) = build_multihop_followup_prompt("How many bikes do I own?", &[]);
        assert!(msys.contains("followup_query"));
        assert!(musr.contains("(none)"));

        let existing = vec![MemoryRecord {
            id: 7,
            uuid: "00000000-0000-7000-8000-000000000007".into(),
            namespace: "default".into(),
            detail_content: "Old detail".into(),
            detail_tokens: 5,
            summary_content: "User owns 2 bikes.".into(),
            summary_tokens: 5,
            keywords: vec!["bike".into()],
            summary_block_id: 1,
            source_id: Some("s1".into()),
            event_time: Some("2023/03/01".into()),
            status: crate::types::MemoryStatus::Active,
            access_count: 0,
            created_at: 0,
            updated_at: 0,
        }];
        let (csys, cusr) = build_conflict_resolution_prompt(
            &[(0, "2023/05/01", "User bought a 3rd bike.")],
            &existing,
        );
        assert!(csys.contains("NEVER let an OLDER candidate supersede a NEWER existing memory"));
        assert!(cusr.contains("[id=7 | time=2023/03/01] User owns 2 bikes."));
        assert!(cusr.contains("[idx=0 | time=2023/05/01] User bought a 3rd bike."));
    }
}
