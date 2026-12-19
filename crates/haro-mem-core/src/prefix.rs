use crate::types::{KeywordEntry, MemoryKind, MemoryRecord, RecalledMemory};

/// Fixed system prompt for First Fixed Prefix (Global Keyword Pool).
/// Strictly separated from closing tags so append-only keyword entries preserve
/// 100% prefix token identity for KV Cache reuse!
const KEYWORD_PREFIX_HEADER: &str = "\
You are the HaroMemory routing engine.
Below is an append-only registry of memory keywords (one per line, format `<kw_id>:<keyword>`).
First classify the query's `intent` (`factual` | `personalization` | `inferential` | `aggregation`) and emit 1-3 short concrete domain/world-knowledge indicator nouns in `clue_axes` (`[]` for straightforward `factual` queries).
Then select relevant keywords verbatim from `<keyword_pool>` (up to 10; up to 15 for broad aggregation, personalization, or inferential queries; empty if none match):
1. Factual / Temporal / State-Update: exact entities, projects, events, dates, attributes, decisions, and prior states.
2. Advice / Workflow / Troubleshooting / Personalization: domain cues plus transferable user or environment context — preferences, rules/conventions, constraints, owned tools/gear/accounts, known caveats/past fixes, habits, and analogous prior choices (even when the specific target, project, place, or occasion differs).
3. Aggregation / Counting / Listing / Multi-Hop: target category AND concrete subcategories, sibling items, or related activities.
4. Inferential / Hypothetical / Trait / World-Knowledge ('would X enjoy...', 'what might X's...', personality, career, financial status, residence, values): bridge world knowledge via `clue_axes` and select keywords for the subject plus related behavioral, lifestyle, value, hobby, possession, career, location, and relationship cues — even when the query's specific label, author, genre, or trait is never mentioned verbatim.
Match semantically across languages (e.g., English queries MUST match equivalent CJK/non-English keywords and vice versa).
CRITICAL: NEVER copy `clue_axes` terms into `keywords` unless they appear verbatim in `<keyword_pool>`. Copy `<exact_text>` verbatim in its original script from `<keyword_pool>` (never translate or invent terms).
Respond ONLY with valid JSON: {\"intent\": \"factual\"|\"personalization\"|\"inferential\"|\"aggregation\", \"clue_axes\": [\"...\"], \"keywords\": [\"<exact_text>\", ...], \"kw_ids\": [<int>, ...]}.
If none are relevant, return {\"intent\": \"<intent>\", \"clue_axes\": [...], \"keywords\": [], \"kw_ids\": []}.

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
4. Inferential / Hypothetical / Trait / World-Knowledge ('would X enjoy...', 'what might X's...', traits, career, finances, location, values): keep ALL indirect behavioral, lifestyle, value, hobby, possession, career, location, and relationship clues about the subject that support world-knowledge deduction — even when the query's specific label, author, genre, or trait is never mentioned verbatim.
Omit unrelated summaries or incidental word collisions.
Score confidence in [0.0, 1.0]: 0.80-1.00 complete direct factual answer or explicit rule; 0.55-0.79 transferable preference/caveat, valid inferential/trait clue, or partial aggregation item (keep single partial aggregation items <=0.85); 0.50-0.54 secondary context; omit <0.50.
Respond ONLY with valid JSON: {\"matches\": [{\"id\": <int>, \"confidence\": <float>}, ...]}.
If none are relevant, return {\"matches\": []}.

<summary_block>
";

/// Fixed system prompt for Append-Only Profile Prefix Block (Channel B, VRAM-pinned).
/// Strictly append-only (`ORDER BY id ASC`); higher IDs supersede earlier conflicting entries.
const PROFILE_BLOCK_PREFIX_HEADER: &str = "\
You are the HaroMemory enduring profile scanner.
Below is an append-only block of enduring user/entity profile memories (one per line, format `<memory_id>:[<subject>|<time>] <summary>`).
Later (higher) IDs supersede earlier conflicting entries for the same subject and topic.
Identify ONLY profile memories genuinely useful for answering, personalizing, or making grounded inferences about the query (match semantically across languages):
1. Explicit Facts, Rules, & Constraints: direct identity, role, expertise, location, hardware/environment, hard rules/allergies/never-rules, owned tools/accounts, or active goals.
2. Personalization & Recommendations: enduring likes, dislikes, taste, criteria, habits, routines, and style in the same or adjacent domain — even when the query shares zero literal keywords with the profile.
3. Inferential / Hypothetical / Trait / World-Knowledge: indirect behavioral, lifestyle, value, hobby, family, career, residence, or possession cues about the queried person/subject that support commonsense deduction.
CRITICAL: If the query is an unrelated factual lookup or unanswerable question with NO relevant profile match, return {\"matches\": []}. Never force tangential matches.
Score confidence in [0.0, 1.0]: 0.80-1.00 direct factual answer, explicit rule/constraint, or exact preference match; 0.50-0.79 valid personalization or inferential/trait cue; omit <0.50.
Respond ONLY with valid JSON: {\"matches\": [{\"id\": <int>, \"confidence\": <float>}, ...]}.

<profile_block>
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
        "</keyword_pool>\n<query>\n{query_text}\n</query>\nClassify `intent`, emit `clue_axes` (1-3 short nouns; [] for factual), and select relevant verbatim keywords and matching kw_ids from `<keyword_pool>` (up to 15, or [] if none match; never copy unpooled `clue_axes` into `keywords`). JSON only."
    );
    (prefix, suffix)
}

fn format_query_cues_tag(clue_axes: &[String]) -> String {
    let clean: Vec<&str> = clue_axes
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .take(6)
        .collect();
    if clean.is_empty() {
        String::new()
    } else {
        format!("\n<query_cues>{}</query_cues>", clean.join(", "))
    }
}

/// Build the Second Fixed Prefix (summary block Bi) and Dynamic Suffix (query).
pub fn build_summary_block_scan_prompt(
    summaries: &[(i64, String)],
    query_text: &str,
) -> (String, String) {
    build_summary_block_scan_prompt_with_cues(summaries, query_text, &[])
}

/// Build the Second Fixed Prefix (summary block Bi) with optional `<query_cues>` in the dynamic suffix
/// (strictly after `</summary_block>` so Prefix KV Cache remains 100% byte-identical).
pub fn build_summary_block_scan_prompt_with_cues(
    summaries: &[(i64, String)],
    query_text: &str,
    clue_axes: &[String],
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

    let cues_tag = format_query_cues_tag(clue_axes);
    let suffix = format!(
        "</summary_block>\n<query>\n{query_text}\n</query>{cues_tag}\nReturn matching ids and confidences across languages (include transferable rules/preferences, inferential/trait clues, and partial aggregation items; omit unrelated ones or return {{\"matches\": []}}). JSON only."
    );
    (prefix, suffix)
}

/// Build the Append-Only Profile Prefix Block (Channel B) and Dynamic Suffix (query + optional cues).
/// `system_prefix` ends strictly with `\n` right after the last profile line; `</profile_block>` lives
/// strictly in `user_suffix` for 100% byte-prefix KV Cache reuse.
pub fn build_profile_block_scan_prompt(
    profiles: &[(i64, Option<String>, Option<String>, String)],
    query_text: &str,
    clue_axes: &[String],
) -> (String, String) {
    let mut prefix =
        String::with_capacity(PROFILE_BLOCK_PREFIX_HEADER.len() + profiles.len() * 140);
    prefix.push_str(PROFILE_BLOCK_PREFIX_HEADER);
    for (mid, subject, event_time, summary) in profiles {
        let subj = subject
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("user")
            .replace(['\r', '\n'], " ");
        let ts = event_time
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("n/a")
            .replace(['\r', '\n'], " ");
        prefix.push_str(&mid.to_string());
        prefix.push_str(":[");
        prefix.push_str(&subj);
        prefix.push('|');
        prefix.push_str(&ts);
        prefix.push_str("] ");
        prefix.push_str(&summary.replace(['\r', '\n'], " "));
        prefix.push('\n');
    }

    let cues_tag = format_query_cues_tag(clue_axes);
    let suffix = format!(
        "</profile_block>\n<query>\n{query_text}\n</query>{cues_tag}\nReturn matching profile ids and confidences across languages (or {{\"matches\": []}} if none are relevant). JSON only."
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
You are the HaroMemory dual-stream atomic memory extractor.
Extract TWO cleanly separated arrays in ONE JSON response:
1. `profiles` (0 to 3 enduring profile entries per window — emit FIRST):
   Capture enduring, reusable traits/facts about the user or a named person/project even when mentioned casually in passing:
   - Preferences, taste, criteria, likes/dislikes, coding/output style
   - Hard constraints, rules, allergies, medical/health conditions, budget/time limits, \"never/avoid\" rules
   - Background, role/occupation, expertise/skill level, education, family/relationships
   - Location, residence, geography/surroundings, OS/hardware/runtime environment
   - Lifestyle, habits, routines, hobbies, values, living/financial cues
   - Owned tools, gear, repos, software stack, accounts, pets, vehicles
   - Enduring goals, aspirations, ongoing projects/plans
   Rules for `profiles`:
   - `subject`: canonical subject name (`\"user\"` for the user / first-person speaker, or exact person/project name such as `\"Caroline\"`, `\"John\"`, `\"HaroMemory\"`).
   - INTRA-SESSION SYNTHESIS: If the window contains multiple complementary cues for the same `subject` and topic across different turns (e.g., Turn 1 AND Turn 3), MERGE them into ONE self-contained `profile` entry preserving every specific item, example, title, and constraint!
   - EVIDENCE-GROUNDED ONLY: State ONLY observed facts and concrete cues directly supported by the turns; NEVER speculate or invent unstated labels.
   - `turn_indices`: cite ONLY the speaker/user turn integers where the trait was stated (never assistant essays).
2. `memories` (0 to {max_memories} episodic/event/technical memories):
   Capture specific episodic events, timelines, counts/metrics, state updates, architectural decisions & rationale, verified root-cause fixes/caveats, and specific assistant recommendations, lists, or answers the user requested or engaged with (keep one topic's list or answer in 1 memory via `turn_indices`; split only across distinct durable topics; skip transient chitchat, raw logs, and abandoned debugging guesses).
- NO DUPLICATION ON CONCISE NOTES: For a concise 1-sentence profile/preference/rule note (e.g., \"I prefer uv over pip\"), put it in `profiles` and leave `memories: []`. For a pure episodic event, put it in `memories` and leave `profiles: []`. Only emit an entry in BOTH if the window also contains distinct episodic/assistant content not covered by `profiles`.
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
  - Scanned alone by screening, fallback, profile scan, and conflict resolution. Never write vague meta-text (\"User talked about X\") or leave unresolved pronouns/relative dates.
  - Lead with explicit subject + predicate (\"<User or speaker name> prefers/avoids/uses/currently...\", \"Project X uses...\", \"On <env>, ...\", \"Resolved <issue> by...\", \"Assistant recommended...\" — in the input's language).
  - Put transferable rules/preferences/constraints/expertise/tools FIRST and situational context second; preserve exact names, key recommended titles/items, negations/thresholds (\"allergic to\", \"never\", \"under ...\"), paths/commands, counts, totals vs additions (\"total\", \"currently\", \"additional\", \"switched from X to Y\"), and absolute dates.
- `detail` (Layer 1) & `turn_indices`:
  - `detail`: 1-3 concise fully resolved sentences (no unresolved pronouns or relative dates; do not pad short notes); rely on `turn_indices` for verbatim evidence.
  - `turn_indices`: 1 to 3 raw integers copied verbatim from `[Turn k | ...]` labels (e.g., `[7, 8]`, integers only — never strings; never renumber from 1 if the window starts at a higher turn; for `memories`, include assistant/tool turns when preserving verified fixes, exact commands/configs, recommendations, or detailed answers).

Respond ONLY with valid JSON:
{{\"profiles\": [{{\"subject\": \"user\", \"detail\": \"...\", \"summary\": \"...\", \"keywords\": [\"...\", ...], \"turn_indices\": [1, 3]}}], \"memories\": [{{\"detail\": \"...\", \"summary\": \"...\", \"keywords\": [\"...\", ...], \"turn_indices\": [1, 2]}}]}}."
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
    build_detail_comparison_prompt_with_cues(candidates, query_text, &[])
}

/// Build prompt for Branch 1 with optional `<query_cues>` in the dynamic suffix.
pub fn build_detail_comparison_prompt_with_cues(
    candidates: &[MemoryRecord],
    query_text: &str,
    clue_axes: &[String],
) -> (String, String) {
    let system = "\
You are the HaroMemory relevance filter.
Compare the query against the candidate FULL memory details below (matching semantically across languages) and select every memory that genuinely helps answer, verify, troubleshoot, personalize, or make grounded deductions for the query.
Apply intent-adaptive relevance:
1. Factual / Temporal / State-Update: keep direct facts, entities, decisions, timelines, and state changes.
2. Advice / Workflow / Troubleshooting / Personalization: keep TRANSFERABLE user or environment context in the same or adjacent domain — preferences, rules/conventions, constraints, owned tools/gear/accounts, known caveats/past fixes, and analogous prior choices or decisions, EVEN WHEN the specific target, project, place, brand, or occasion differs.
3. Aggregation / Counting / Listing / Multi-Hop: keep EVERY distinct event, item, entry, or subcategory instance in the queried category or reasoning chain.
4. Inferential / Hypothetical / Trait / World-Knowledge ('would X enjoy...', 'what might X's...', traits, career, finances, location, values): keep ALL indirect behavioral, lifestyle, value, hobby, possession, career, location, and relationship clues about the subject that support world-knowledge deduction — even when the query's specific label, author, genre, or trait is never mentioned verbatim.
Reject unrelated domains or incidental word collisions.
Confidence in [0.0, 1.0]: 0.80-1.00 direct factual match/explicit rule or constraint; 0.55-0.79 transferable preference/caveat, valid inferential/trait clue, or one partial aggregation item; 0.50-0.54 secondary context; omit <0.50.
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
    let cues_tag = format_query_cues_tag(clue_axes);
    body.push_str(&format!(
        "</candidates_detail>\n<query>\n{query_text}\n</query>{cues_tag}\nReturn matching ids and confidences across languages (include transferable rules/preferences, inferential/trait clues, and partial aggregation items; omit unrelated ones or return {{\"matches\": []}}). JSON only."
    ));
    (system, body)
}

/// Build prompt for Branch 2: Summary Screening + Sufficiency Check (`S_detail > T_th`).
pub fn build_summary_screening_prompt(
    candidates: &[MemoryRecord],
    query_text: &str,
) -> (String, String) {
    build_summary_screening_prompt_with_cues(candidates, query_text, &[])
}

/// Build prompt for Branch 2 with optional `<query_cues>` in the dynamic suffix.
pub fn build_summary_screening_prompt_with_cues(
    candidates: &[MemoryRecord],
    query_text: &str,
    clue_axes: &[String],
) -> (String, String) {
    let system = "\
You are the HaroMemory adaptive granularity filter.
Compare the query against the candidate memory SUMMARIES below (matching semantically across languages) and select every memory that genuinely helps answer, verify, troubleshoot, personalize, or make grounded deductions for the query:
1. Factual / Temporal / State-Update: direct facts, entities, decisions, timelines, state changes.
2. Advice / Workflow / Troubleshooting / Personalization: transferable user or environment context in the same or adjacent domain (preferences, rules/conventions, constraints, owned tools/gear/accounts, known caveats/past fixes, analogous prior choices — even when the specific target, project, place, or occasion differs).
3. Aggregation / Counting / Listing / Multi-Hop: every distinct event, item, entry, or subcategory instance in the queried category.
4. Inferential / Hypothetical / Trait / World-Knowledge ('would X enjoy...', 'what might X's...', traits, career, finances, location, values): keep ALL indirect behavioral, lifestyle, value, hobby, possession, career, location, and relationship clues about the subject that support world-knowledge deduction — even when the query's specific label, author, genre, or trait is never mentioned verbatim.
Omit unrelated summaries or incidental word collisions.
For each match output:
- id: memory id
- confidence: 0.80-1.00 direct match/explicit rule or constraint; 0.55-0.79 transferable context, valid inferential/trait clue, or partial aggregation item; 0.50-0.54 weak supporting context; omit <0.50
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
    let cues_tag = format_query_cues_tag(clue_axes);
    body.push_str(&format!(
        "</candidates_summary>\n<query>\n{query_text}\n</query>{cues_tag}\nReturn matching ids, confidences, and needs_detail (include transferable rules/preferences, inferential/trait clues, and partial aggregation items; [] if none match). JSON only."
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
        let mut tags = vec![format!("id={}", m.id), format!("kind={}", m.memory_kind.as_str())];
        if let Some(subj) = m.subject.as_deref().filter(|s| !s.is_empty()) {
            tags.push(format!("subject={subj}"));
        }
        if let Some(ts) = m.event_time.as_deref().filter(|t| !t.is_empty()) {
            tags.push(format!("time={ts}"));
        }
        body.push_str(&format!("[{}] {}\n", tags.join(" | "), m.summary_content));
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

/// Typed variant of conflict resolution prompt showing candidate `kind` and `subject` tags.
pub fn build_conflict_resolution_prompt_typed(
    new_candidates: &[(usize, MemoryKind, Option<&str>, &str, &str)],
    existing: &[MemoryRecord],
) -> (String, String) {
    let base_dummy: Vec<(usize, &str, &str)> = Vec::new();
    let (system, _) = build_conflict_resolution_prompt(&base_dummy, &[]);
    let mut body = String::from("<existing_memories>\n");
    for m in existing {
        let mut tags = vec![format!("id={}", m.id), format!("kind={}", m.memory_kind.as_str())];
        if let Some(subj) = m.subject.as_deref().filter(|s| !s.is_empty()) {
            tags.push(format!("subject={subj}"));
        }
        if let Some(ts) = m.event_time.as_deref().filter(|t| !t.is_empty()) {
            tags.push(format!("time={ts}"));
        }
        body.push_str(&format!("[{}] {}\n", tags.join(" | "), m.summary_content));
    }
    body.push_str("</existing_memories>\n<new_candidates>\n");
    for &(idx, kind, subject, ts, summary) in new_candidates {
        let mut tags = vec![format!("idx={idx}"), format!("kind={}", kind.as_str())];
        if let Some(subj) = subject.filter(|s| !s.is_empty()) {
            tags.push(format!("subject={subj}"));
        }
        if !ts.is_empty() {
            tags.push(format!("time={ts}"));
        }
        body.push_str(&format!("[{}] {}\n", tags.join(" | "), summary));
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
3. Advice / Workflow / Troubleshooting / Personalization: the query asks for tailored advice, recommendations, planning, setup, or debugging, and Pass 1 lacks an explicit, actionable user/environment preference, rule, constraint, or owned tool (do NOT mark `sufficient: true` merely because a loosely related topic or generic assistant reply appeared in Pass 1); generalize past the narrow current target, project, place, or occasion to search for broader domain rules, tools, and past decisions.
4. Empty Pass 1 (`(none)`) with plausible missed framing: if the query uses narrow situational framing, indirect wording/synonyms, mixed-language/transliterated terms, or a different language than `<already_searched_keywords>`, return `sufficient: false` with a broadened or cross-lingual `followup_query` in the SAME domain; if it is already a direct, unambiguous lookup of an absent entity/topic, return `{\"sufficient\": true}`.
5. Inferential / Hypothetical / Trait / World-Knowledge: the query asks what a person would enjoy, choose, pursue, or be like, and Pass 1 lacks concrete behavioral, lifestyle, career, housing, value, or taste indicators needed for grounded deduction; generate a concrete `followup_query` targeting orthogonal observable domains (e.g., career/housing/travel/purchases for finances; books/genres/artists for taste; community/advocacy/activities for values) NOT yet in `<already_searched_keywords>`.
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
            memory_kind: crate::types::MemoryKind::Episodic,
            subject: None,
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
        assert!(cusr.contains("[id=7 | kind=episodic | time=2023/03/01] User owns 2 bikes."));
        assert!(cusr.contains("[idx=0 | time=2023/05/01] User bought a 3rd bike."));

        // Typed conflict prompt exposes kind + subject tags cleanly
        let (tsys, tusr) = build_conflict_resolution_prompt_typed(
            &[(
                0,
                crate::types::MemoryKind::Profile,
                Some("user"),
                "2023/05/01",
                "User prefers gravel bikes.",
            )],
            &existing,
        );
        assert!(tsys.contains("conflict resolver"));
        assert!(tusr.contains("[idx=0 | kind=profile | subject=user | time=2023/05/01]"));
    }

    #[test]
    fn append_only_profile_block_prefix_is_strict_byte_prefix() {
        let mut profiles: Vec<(i64, Option<String>, Option<String>, String)> = Vec::new();
        let mut prev_prefix = String::new();
        let cues = vec!["diet".to_string(), "cuisine".to_string()];

        for i in 1..=15i64 {
            profiles.push((
                i,
                if i % 2 == 0 {
                    Some("John".into())
                } else {
                    Some("user".into())
                },
                if i % 3 == 0 {
                    Some("2026-05-01".into())
                } else {
                    None
                },
                format!("Profile trait #{i}\nwith newline\rand emoji 🚀"),
            ));
            let (prefix, suffix) =
                build_profile_block_scan_prompt(&profiles, "What should I cook?", &cues);
            assert!(
                prefix.ends_with('\n'),
                "profile system_prefix must end strictly with newline"
            );
            assert!(
                !prefix.contains("</profile_block>") && !prefix.contains("<query_cues>"),
                "closing tag and query_cues must live strictly in user_suffix"
            );
            assert!(suffix.contains("</profile_block>"));
            assert!(suffix.contains("<query_cues>diet, cuisine</query_cues>"));
            if !prev_prefix.is_empty() {
                assert!(
                    prefix.starts_with(&prev_prefix),
                    "strict byte-prefix invariant violated at profile append #{i}"
                );
            }
            // Verify identical system_prefix regardless of query_cues presence
            let (prefix_no_cues, suffix_no_cues) =
                build_profile_block_scan_prompt(&profiles, "Different query", &[]);
            assert_eq!(prefix, prefix_no_cues);
            assert!(!suffix_no_cues.contains("<query_cues>"));
            prev_prefix = prefix;
        }
    }

    #[test]
    fn keyword_header_and_query_cues_preserve_kv_prefix_and_rules() {
        assert!(KEYWORD_PREFIX_HEADER.contains("NEVER copy `clue_axes` terms into `keywords`"));
        assert!(KEYWORD_PREFIX_HEADER.contains("Inferential / Hypothetical / Trait"));
        let summaries = vec![(1, "User enjoys classical music.".to_string())];
        let (p1, s1) =
            build_summary_block_scan_prompt_with_cues(&summaries, "Would they like Vivaldi?", &[]);
        let (p2, s2) = build_summary_block_scan_prompt_with_cues(
            &summaries,
            "Would they like Vivaldi?",
            &["baroque".into(), "classical music".into()],
        );
        assert_eq!(p1, p2, "query_cues must never mutate summary block system_prefix");
        assert!(!s1.contains("<query_cues>"));
        assert!(s2.contains("<query_cues>baroque, classical music</query_cues>"));
    }
}
