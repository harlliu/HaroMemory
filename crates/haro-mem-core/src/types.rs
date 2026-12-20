use serde::{Deserialize, Serialize};

/// Lifecycle status of a memory record (supports LSM-style tombstoning for immutable blocks).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MemoryStatus {
    Active,
    Deleted,
    Superseded,
}

impl MemoryStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Deleted => "deleted",
            Self::Superseded => "superseded",
        }
    }

    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Self {
        match s {
            "deleted" => Self::Deleted,
            "superseded" => Self::Superseded,
            _ => Self::Active,
        }
    }

    /// Parse a tombstone status string safely (case-insensitive). Unknown statuses default to
    /// `Deleted` so a malformed tombstone op can NEVER masquerade as `Active`.
    pub fn from_tombstone_str(s: &str) -> Self {
        if s.trim().eq_ignore_ascii_case("superseded") {
            Self::Superseded
        } else {
            Self::Deleted
        }
    }
}

/// Semantic memory class separating enduring user/entity profile traits from episodic events.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryKind {
    #[default]
    Episodic,
    Profile,
}

impl MemoryKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Episodic => "episodic",
            Self::Profile => "profile",
        }
    }

    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Self {
        if s.trim().eq_ignore_ascii_case("profile") {
            Self::Profile
        } else {
            Self::Episodic
        }
    }
}

/// Deterministically normalize a profile subject name (folding first-person aliases to `"user"`
/// while preserving proper nouns cleanly).
pub fn canonicalize_subject(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "user".to_string();
    }
    let lower = trimmed.to_lowercase();
    match lower.as_str() {
        "i" | "me" | "my" | "myself" | "user" | "the user" | "speaker" | "我" | "本人" | "用户" => {
            "user".to_string()
        }
        _ => trimmed.to_string(),
    }
}

/// Centralized subject invariant enforced at the storage boundary:
/// - `MemoryKind::Profile`: `None` or blank always normalizes to `Some("user")`.
/// - `MemoryKind::Episodic`: preserves `None`, or canonicalizes non-empty subjects.
pub fn normalize_subject(kind: MemoryKind, raw: Option<&str>) -> Option<String> {
    match kind {
        MemoryKind::Profile => Some(canonicalize_subject(raw.unwrap_or(""))),
        MemoryKind::Episodic => raw
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(canonicalize_subject),
    }
}

/// Per-kind append-only prefix block token limits threaded across writes, compaction, and sync.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockTokenLimits {
    pub keyword: usize,
    pub summary: usize,
    pub profile: usize,
}

/// High-level semantic query intent inferred during Step-1 keyword routing (zero extra LLM calls).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QueryIntent {
    #[default]
    Factual,
    Personalization,
    Inferential,
    Aggregation,
}

impl QueryIntent {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Factual => "factual",
            Self::Personalization => "personalization",
            Self::Inferential => "inferential",
            Self::Aggregation => "aggregation",
        }
    }

    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "personalization" | "preference" | "advice" | "recommendation" => Self::Personalization,
            "inferential" | "inference" | "hypothetical" | "open_domain" | "open-domain"
            | "persona" => Self::Inferential,
            "aggregation" | "aggregate" | "counting" | "listing" | "multi_hop" | "multi-hop" => {
                Self::Aggregation
            }
            _ => Self::Factual,
        }
    }

    /// Deterministic multi-block merge precedence: Inferential > Personalization > Aggregation > Factual.
    pub fn precedence(&self) -> u8 {
        match self {
            Self::Factual => 0,
            Self::Aggregation => 1,
            Self::Personalization => 2,
            Self::Inferential => 3,
        }
    }
}

/// Typed candidate memory staged for atomic insertion or replacement.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreparedMemory {
    #[serde(default)]
    pub memory_kind: MemoryKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject: Option<String>,
    pub detail: String,
    pub summary: String,
    pub keywords: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BlockKind {
    Keyword,
    Summary,
    Profile,
}

impl BlockKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Keyword => "keyword",
            Self::Summary => "summary",
            Self::Profile => "profile",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BlockStatus {
    Active,
    Sealed,
}

impl BlockStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Sealed => "sealed",
        }
    }

    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Self {
        match s {
            "sealed" => Self::Sealed,
            _ => Self::Active,
        }
    }
}

/// Multi-tier KV cache residency hint (VRAM / Host RAM / NVMe Disk).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StorageTier {
    Vram,
    HostRam,
    Disk,
}

impl StorageTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Vram => "vram",
            Self::HostRam => "host_ram",
            Self::Disk => "disk",
        }
    }

    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Self {
        match s {
            "vram" => Self::Vram,
            "host_ram" => Self::HostRam,
            _ => Self::Disk,
        }
    }
}

/// A single conversational turn passed to `remember()`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionTurn {
    /// Speaker role (e.g. "user", "assistant", or speaker name).
    pub role: String,
    pub content: String,
}

/// Request payload for LLM-backed atomic memory ingestion (`remember`).
/// Accepts multi-turn conversations or a single text note via `RememberRequest::from_text(...)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RememberRequest {
    pub turns: Vec<SessionTurn>,
    /// Optional session timestamp (e.g. "2023/05/30 (Tue) 23:40") used to anchor relative dates.
    pub session_time: Option<String>,
    /// Optional caller-defined session/document source ID (e.g. "session_42").
    pub source_id: Option<String>,
    /// Maximum atomic memories to extract from this session (defaults to 8).
    pub max_memories: Option<usize>,
}

impl RememberRequest {
    /// Convenience constructor for a single plain-text note (wrapped as 1 user turn).
    pub fn from_text(text: impl Into<String>) -> Self {
        Self {
            turns: vec![SessionTurn {
                role: "user".to_string(),
                content: text.into(),
            }],
            session_time: None,
            source_id: None,
            max_memories: None,
        }
    }

    pub fn with_session_time(mut self, ts: impl Into<String>) -> Self {
        self.session_time = Some(ts.into());
        self
    }

    pub fn with_source_id(mut self, id: impl Into<String>) -> Self {
        self.source_id = Some(id.into());
        self
    }

    pub fn with_max_memories(mut self, max: usize) -> Self {
        self.max_memories = Some(max);
        self
    }
}

/// Result returned by `remember()` after atomic multi-memory extraction, optional conflict
/// resolution (LSM tombstoning of superseded facts), and persistence.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RememberResponse {
    pub memories: Vec<StoredMemory>,
    pub extracted_count: usize,
    pub total_new_keywords: usize,
    /// Existing memory IDs automatically tombstoned (`superseded`) by conflict resolution or redaction.
    #[serde(default)]
    pub superseded_ids: Vec<i64>,
    /// Existing memory IDs automatically tombstoned (`deleted`) by explicit forget resolution.
    #[serde(default)]
    pub forgotten_ids: Vec<i64>,
    /// Existing memory IDs whose autonomous erasure was blocked by safety guardrails (e.g.
    /// `max_forget_per_call` blast-radius cap or conflicting duplicate redactions).
    #[serde(default)]
    pub blocked_forget_ids: Vec<i64>,
    /// Number of exact duplicate candidates skipped during conflict resolution.
    #[serde(default)]
    pub skipped_duplicates: usize,
    pub latency_ms: u64,
}

/// Three-layer structured memory record stored in SQLite.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryRecord {
    pub id: i64,
    /// Globally unique cross-device UUIDv7 (or deterministic legacy UUID for migrated rows).
    #[serde(default)]
    pub uuid: String,
    pub namespace: String,
    #[serde(default)]
    pub memory_kind: MemoryKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject: Option<String>,
    pub detail_content: String,
    pub detail_tokens: usize,
    pub summary_content: String,
    pub summary_tokens: usize,
    pub keywords: Vec<String>,
    pub summary_block_id: i64,
    pub source_id: Option<String>,
    pub event_time: Option<String>,
    pub status: MemoryStatus,
    pub access_count: i64,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KeywordEntry {
    pub kw_id: i64,
    pub namespace: String,
    pub text: String,
    pub seq_no: i64,
    pub block_id: i64,
    pub active_ref_count: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlockMetadata {
    pub block_id: i64,
    pub namespace: String,
    pub kind: BlockKind,
    pub status: BlockStatus,
    pub total_tokens: usize,
    pub created_at: i64,
    pub kv_model_version: String,
    pub kv_tier: StorageTier,
    pub recent_hit_rate: f32,
}

/// Deterministic append-only manifest entry for a sealed `BlockKind::Summary` block,
/// used by the 10K+ scale KV-cached Sealed Block Manifest Router.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SealedBlockManifest {
    pub block_id: i64,
    pub min_date: Option<String>,
    pub max_date: Option<String>,
    pub top_keywords: Vec<String>,
}

/// Granularity chosen for returning a matched memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReturnedGranularity {
    Detail,
    Summary,
}

/// A single recalled memory item returned to the caller / main LLM context.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecalledMemory {
    pub memory_id: i64,
    #[serde(default)]
    pub memory_kind: MemoryKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject: Option<String>,
    pub granularity: ReturnedGranularity,
    pub content: String,
    pub summary: String,
    pub detail: String,
    pub confidence: f32,
    pub keywords: Vec<String>,
    pub source_id: Option<String>,
    pub event_time: Option<String>,
}

/// Which path actually served the recall query (for observability & benchmarks).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RecallRoute {
    /// S_detail <= T_th: skipped summary screening, went straight to full-detail comparison.
    DetailDirect,
    /// S_detail > T_th && S_summary <= T_th: summary screening -> returned summary directly (sufficient).
    SummaryDirect,
    /// S_detail > T_th: summary screening -> loaded details -> refined details.
    SummaryThenDetail,
    /// S_summary > T_th: truncated/batched summary screening -> detail/summary output.
    LargeSummaryBatched,
    /// Fallback triggered (no selected keywords, 0 DB hits, or false-positive rejection).
    SummaryFallbackScan,
    /// Served directly by the VRAM-cached append-only Profile prefix channel (no episodic fallback needed).
    ProfileDirect,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FallbackReason {
    None,
    NoKeywordsSelected,
    NoDatabaseHits,
    FalsePositiveRejected,
}

/// Detailed telemetry for every recall operation (ideal for benchmarking KV cache hits!).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RecallTrace {
    pub route: Option<RecallRoute>,
    pub fallback_reason: Option<FallbackReason>,
    pub selected_keywords: Vec<String>,
    pub candidate_count: usize,
    pub candidate_detail_tokens: usize,
    pub candidate_summary_tokens: usize,
    pub capacity_threshold: usize,
    pub llm_calls: usize,
    pub total_prompt_tokens: usize,
    pub total_cached_tokens: usize,
    pub total_completion_tokens: usize,
    pub blocks_scanned: usize,
    pub early_stopped: bool,
    pub timed_out: bool,
    /// True if multi-hop iterative recall executed a targeted second pass.
    pub multihop_triggered: bool,
    /// Optional follow-up query generated for the second recall hop.
    pub multihop_query: Option<String>,
    /// True if Channel C supplemental/exhaustive aggregation sweep executed on Pass 1.
    #[serde(default)]
    pub aggregation_sweep_triggered: bool,
    pub latency_ms: u64,
}

impl RecallTrace {
    pub fn prefix_cache_hit_ratio(&self) -> f64 {
        if self.total_prompt_tokens == 0 {
            0.0
        } else {
            self.total_cached_tokens as f64 / self.total_prompt_tokens as f64
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecallResponse {
    pub memories: Vec<RecalledMemory>,
    pub trace: RecallTrace,
}

impl RecallResponse {
    /// Format recalled memories cleanly for injection into a downstream LLM prompt:
    /// renders compact `[User & Entity Profiles]` first (grouped by canonical subject ordered by
    /// peak confidence DESC, chronologically sorted within each subject), followed by
    /// `[Relevant Memories]` (co-locating same-session hits at their session's peak rank position
    /// with `memory_id ASC` within each session), avoiding duplicate date stamps when already anchored.
    pub fn format_for_llm(&self) -> String {
        if self.memories.is_empty() {
            return String::new();
        }
        let mut profiles: Vec<&RecalledMemory> = Vec::new();
        let mut episodic: Vec<&RecalledMemory> = Vec::new();
        for m in &self.memories {
            if m.memory_kind == MemoryKind::Profile {
                profiles.push(m);
            } else {
                episodic.push(m);
            }
        }

        let mut sections: Vec<String> = Vec::new();
        if !profiles.is_empty() {
            // Group Profiles by canonical subject (ordered by each subject's peak confidence DESC),
            // and sort dated entries chronologically within each subject so multi-date histories
            // read cleanly without scrambling timelines.
            let sanitize_conf = |c: f32| if c.is_finite() { c } else { f32::NEG_INFINITY };
            let mut subj_groups: Vec<(String, f32, Vec<&RecalledMemory>)> = Vec::new();
            for m in profiles {
                let subj_canon = canonicalize_subject(m.subject.as_deref().unwrap_or(""));
                let subj_key = subj_canon.to_lowercase();
                let conf = sanitize_conf(m.confidence);
                if let Some(grp) = subj_groups.iter_mut().find(|(k, _, _)| *k == subj_key) {
                    if conf > grp.1 {
                        grp.1 = conf;
                    }
                    grp.2.push(m);
                } else {
                    subj_groups.push((subj_key, conf, vec![m]));
                }
            }
            subj_groups.sort_by(|a, b| b.1.total_cmp(&a.1));

            let mut block = String::from("[User & Entity Profiles]\n");
            for (_, _, mut group) in subj_groups {
                group.sort_by(|a, b| {
                    let ka = a
                        .event_time
                        .as_deref()
                        .and_then(crate::calendar::parse_event_time_key);
                    let kb = b
                        .event_time
                        .as_deref()
                        .and_then(crate::calendar::parse_event_time_key);
                    match (ka, kb) {
                        (Some(ta), Some(tb)) => ta.cmp(&tb).then_with(|| a.memory_id.cmp(&b.memory_id)),
                        (Some(_), None) => std::cmp::Ordering::Less,
                        (None, Some(_)) => std::cmp::Ordering::Greater,
                        (None, None) => sanitize_conf(b.confidence)
                            .total_cmp(&sanitize_conf(a.confidence))
                            .then_with(|| a.memory_id.cmp(&b.memory_id)),
                    }
                });
                for m in group {
                    let subj = canonicalize_subject(m.subject.as_deref().unwrap_or(""));
                    let mut hdr = format!("- [{subj}");
                    if let Some(ref ts) = m.event_time {
                        let ts = ts.trim();
                        if !ts.is_empty() && !m.content.contains(ts) {
                            hdr.push_str(" | ");
                            hdr.push_str(ts);
                        }
                    }
                    hdr.push_str("] ");
                    block.push_str(&hdr);
                    let content_trim = m.content.trim();
                    let sid_opt = m
                        .source_id
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty());
                    if let Some(sid) = sid_opt {
                        if let Some((first_line, rest)) = content_trim.split_once('\n') {
                            let first_line = first_line.trim_end_matches('\r');
                            block.push_str(first_line);
                            block.push_str(" (Session ");
                            block.push_str(sid);
                            block.push_str(")\n");
                            block.push_str(rest);
                        } else {
                            block.push_str(content_trim);
                            block.push_str(" (Session ");
                            block.push_str(sid);
                            block.push(')');
                        }
                    } else {
                        block.push_str(content_trim);
                    }
                    block.push('\n');
                }
            }
            sections.push(block.trim_end().to_string());
        }

        if !episodic.is_empty() {
            // Co-locate same-session Episodic memories at the rank position of that session's
            // highest-confidence hit (preserving cross-session relevance rank order while ordering
            // intra-session memories chronologically by `memory_id ASC`).
            let mut session_groups: Vec<(Option<&str>, Vec<&RecalledMemory>)> = Vec::new();
            for m in episodic {
                let sid_opt = m
                    .source_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                if let Some(sid) = sid_opt {
                    if let Some((_, grp)) = session_groups
                        .iter_mut()
                        .find(|(k, _)| *k == Some(sid))
                    {
                        grp.push(m);
                        continue;
                    }
                    session_groups.push((Some(sid), vec![m]));
                } else {
                    session_groups.push((None, vec![m]));
                }
            }
            let mut ordered_episodic: Vec<&RecalledMemory> = Vec::new();
            for (sid_opt, mut grp) in session_groups {
                if sid_opt.is_some() && grp.len() > 1 {
                    grp.sort_by_key(|m| m.memory_id);
                }
                ordered_episodic.extend(grp);
            }

            let mut block = String::from("[Relevant Memories]\n");
            for (idx, m) in ordered_episodic.iter().enumerate() {
                if idx > 0 {
                    block.push_str("\n---\n");
                }
                let mut meta_parts: Vec<String> = Vec::new();
                if let Some(ref sid) = m.source_id {
                    let sid = sid.trim();
                    if !sid.is_empty() {
                        meta_parts.push(format!("Session {sid}"));
                    }
                }
                if let Some(ref ts) = m.event_time {
                    let ts = ts.trim();
                    if !ts.is_empty() && !m.content.contains(ts) {
                        meta_parts.push(format!("Date: {ts}"));
                    }
                }
                if !meta_parts.is_empty() {
                    block.push_str(&format!("[{}]\n", meta_parts.join(" | ")));
                }
                block.push_str(m.content.trim());
            }
            sections.push(block.trim_end().to_string());
        }

        sections.join("\n\n")
    }
}

/// Result of storing a single structured 3-layer memory (`remember_structured` or each item in `remember`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredMemory {
    pub memory: MemoryRecord,
    pub new_keywords_appended: Vec<String>,
    pub keyword_prefix_mutated: bool,
    pub sealed_summary_block_id: Option<i64>,
    pub latency_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactionReport {
    pub removed_dead_keywords: usize,
    pub rebuilt_keyword_blocks: usize,
    pub compacted_summary_blocks: usize,
    #[serde(default)]
    pub compacted_profile_blocks: usize,
    pub model_version_switched: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineStats {
    pub namespace: String,
    pub active_memories: usize,
    pub tombstoned_memories: usize,
    #[serde(default)]
    pub profile_memories: usize,
    pub total_keywords: usize,
    pub dead_keywords: usize,
    pub keyword_blocks: usize,
    pub summary_blocks_sealed: usize,
    pub summary_blocks_active: usize,
    #[serde(default)]
    pub profile_blocks_sealed: usize,
    #[serde(default)]
    pub profile_blocks_active: usize,
    pub model_version: String,
    pub dynamic_capacity_threshold: usize,
}

/// Summary returned by multi-device Op-Log synchronization (`HaroEngine::sync()`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SyncReport {
    pub exported: usize,
    pub applied_inserts: usize,
    pub applied_tombstones: usize,
    pub skipped_duplicates: usize,
    pub files_scanned: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subject_normalization_canonicalizes_aliases_and_preserves_proper_nouns() {
        for alias in ["i", "I", "me", "my", "user", "The User", "  我 ", "用户"] {
            assert_eq!(
                canonicalize_subject(alias),
                "user",
                "alias `{alias}` must canonicalize to `user`"
            );
        }
        assert_eq!(canonicalize_subject("  John  "), "John");
        assert_eq!(canonicalize_subject("HaroMemory"), "HaroMemory");
        assert_eq!(canonicalize_subject("   "), "user");

        // Profile always defaults blank/None to Some("user")
        assert_eq!(
            normalize_subject(MemoryKind::Profile, None).as_deref(),
            Some("user")
        );
        assert_eq!(
            normalize_subject(MemoryKind::Profile, Some("   ")).as_deref(),
            Some("user")
        );
        assert_eq!(
            normalize_subject(MemoryKind::Profile, Some("Caroline")).as_deref(),
            Some("Caroline")
        );
        // Episodic keeps None when absent
        assert_eq!(normalize_subject(MemoryKind::Episodic, None), None);
        assert_eq!(
            normalize_subject(MemoryKind::Episodic, Some("me")).as_deref(),
            Some("user")
        );
    }

    #[test]
    fn query_intent_precedence_is_strictly_ordered() {
        assert!(QueryIntent::Inferential.precedence() > QueryIntent::Personalization.precedence());
        assert!(QueryIntent::Personalization.precedence() > QueryIntent::Aggregation.precedence());
        assert!(QueryIntent::Aggregation.precedence() > QueryIntent::Factual.precedence());
    }

    #[test]
    fn format_for_llm_renders_profiles_first_and_avoids_duplicate_date_prefix() {
        let resp = RecallResponse {
            memories: vec![
                RecalledMemory {
                    memory_id: 1,
                    memory_kind: MemoryKind::Episodic,
                    subject: None,
                    granularity: ReturnedGranularity::Detail,
                    content: "[2023/05/08] User visited Tokyo.".into(),
                    summary: "Visited Tokyo.".into(),
                    detail: "[2023/05/08] User visited Tokyo.".into(),
                    confidence: 0.90,
                    keywords: vec!["Tokyo".into()],
                    source_id: Some("s1".into()),
                    event_time: Some("2023/05/08".into()),
                },
                RecalledMemory {
                    memory_id: 2,
                    memory_kind: MemoryKind::Profile,
                    subject: Some("   ".into()),
                    granularity: ReturnedGranularity::Detail,
                    content: "User is vegetarian and avoids gluten.".into(),
                    summary: "Vegetarian, avoids gluten.".into(),
                    detail: "User is vegetarian and avoids gluten.".into(),
                    confidence: 0.95,
                    keywords: vec!["diet".into()],
                    source_id: Some("s2".into()),
                    event_time: Some("2023/04/01".into()),
                },
                RecalledMemory {
                    memory_id: 3,
                    memory_kind: MemoryKind::Episodic,
                    subject: None,
                    granularity: ReturnedGranularity::Detail,
                    content: "User bought a Sony A7IV camera.".into(),
                    summary: "Bought Sony A7IV.".into(),
                    detail: "User bought a Sony A7IV camera.".into(),
                    confidence: 0.85,
                    keywords: vec!["Sony A7IV".into()],
                    source_id: Some("s3".into()),
                    event_time: Some("2023/06/01".into()),
                },
            ],
            trace: RecallTrace::default(),
        };

        let formatted = resp.format_for_llm();
        let prof_pos = formatted.find("[User & Entity Profiles]").unwrap();
        let mem_pos = formatted.find("[Relevant Memories]").unwrap();
        assert!(prof_pos < mem_pos, "profiles section must precede episodic memories");
        assert!(formatted.contains("- [user | 2023/04/01] User is vegetarian and avoids gluten."));
        // Memory #1 already starts with [2023/05/08] -> should NOT duplicate date prefix
        assert!(formatted.contains("[Session s1]\n[2023/05/08] User visited Tokyo."));
        assert!(!formatted.contains("[Session s1 | Date: 2023/05/08]"));
        // Memory #3 does NOT start with [2023/06/01] -> SHOULD include date in header
        assert!(formatted.contains("[Session s3 | Date: 2023/06/01]\nUser bought a Sony A7IV camera."));

        // Empty response renders empty string
        let empty = RecallResponse {
            memories: Vec::new(),
            trace: RecallTrace::default(),
        };
        assert_eq!(empty.format_for_llm(), "");
    }

    #[test]
    fn legacy_json_deserializes_with_v04_defaults() {
        let legacy_recalled = serde_json::json!({
            "memory_id": 42,
            "granularity": "Detail",
            "content": "Legacy content",
            "summary": "Legacy summary",
            "detail": "Legacy content",
            "confidence": 0.9,
            "keywords": ["legacy"],
            "source_id": null,
            "event_time": null
        });
        let parsed: RecalledMemory = serde_json::from_value(legacy_recalled).unwrap();
        assert_eq!(parsed.memory_kind, MemoryKind::Episodic);
        assert_eq!(parsed.subject, None);

        let legacy_report = serde_json::json!({
            "removed_dead_keywords": 2,
            "rebuilt_keyword_blocks": 1,
            "compacted_summary_blocks": 1,
            "model_version_switched": false
        });
        let rep: CompactionReport = serde_json::from_value(legacy_report).unwrap();
        assert_eq!(rep.compacted_profile_blocks, 0);
    }

    #[test]
    fn format_for_llm_preserves_relevance_rank_order_within_sections() {
        let mk_ep = |id: i64, sid: Option<&str>, ts: Option<&str>, conf: f32, txt: &str| {
            RecalledMemory {
                memory_id: id,
                memory_kind: MemoryKind::Episodic,
                subject: None,
                granularity: ReturnedGranularity::Detail,
                content: txt.into(),
                summary: txt.into(),
                detail: txt.into(),
                confidence: conf,
                keywords: vec![],
                source_id: sid.map(str::to_string),
                event_time: ts.map(str::to_string),
            }
        };

        let resp = RecallResponse {
            memories: vec![
                mk_ep(30, Some("s_new"), Some("2023/06/10"), 0.95, "Primary answer."),
                mk_ep(10, Some("s_old"), Some("2023/05/20"), 0.65, "Earlier sibling context."),
            ],
            trace: RecallTrace::default(),
        };

        let formatted = resp.format_for_llm();
        let pos_primary = formatted.find("Primary answer.").unwrap();
        let pos_sibling = formatted.find("Earlier sibling context.").unwrap();
        assert!(
            pos_primary < pos_sibling,
            "high-confidence primary hit must remain ahead of earlier lower-confidence context"
        );
    }

    #[test]
    fn format_for_llm_groups_profiles_chronologically_and_colocates_same_session_episodics() {
        let mk_prof = |id: i64, subj: &str, sid: &str, ts: &str, conf: f32, txt: &str| {
            RecalledMemory {
                memory_id: id,
                memory_kind: MemoryKind::Profile,
                subject: Some(subj.into()),
                granularity: ReturnedGranularity::Detail,
                content: txt.into(),
                summary: txt.into(),
                detail: txt.into(),
                confidence: conf,
                keywords: vec![],
                source_id: Some(sid.into()),
                event_time: Some(ts.into()),
            }
        };
        let mk_ep = |id: i64, sid: &str, ts: &str, conf: f32, txt: &str| RecalledMemory {
            memory_id: id,
            memory_kind: MemoryKind::Episodic,
            subject: None,
            granularity: ReturnedGranularity::Detail,
            content: txt.into(),
            summary: txt.into(),
            detail: txt.into(),
            confidence: conf,
            keywords: vec![],
            source_id: Some(sid.into()),
            event_time: Some(ts.into()),
        };

        let resp = RecallResponse {
            memories: vec![
                // Profiles arrive out of chronological order and interleaved by subject
                mk_prof(2, "Melanie", "s5", "2023-06-10", 0.92, "Melanie paints landscapes."),
                mk_prof(3, "Caroline", "s2", "2023-05-05", 0.80, "Caroline likes hiking."),
                mk_prof(1, "Melanie", "s1", "2023-05-01", 0.70, "Melanie owns two dogs."),
                // Episodics: s_a has #10 (0.95) and #2 (0.60); s_b has #5 (0.85)
                mk_ep(10, "s_a", "2023-05-10", 0.95, "Session A later memory."),
                mk_ep(5, "s_b", "2023-05-12", 0.85, "Session B memory."),
                mk_ep(2, "s_a", "2023-05-10", 0.60, "Session A earlier memory."),
            ],
            trace: RecallTrace::default(),
        };

        let out = resp.format_for_llm();
        // Subject Melanie (peak 0.92) precedes Caroline (peak 0.80), and within Melanie 2023-05-01 precedes 2023-06-10
        let pos_m1 = out.find("Melanie owns two dogs.").unwrap();
        let pos_m2 = out.find("Melanie paints landscapes.").unwrap();
        let pos_c1 = out.find("Caroline likes hiking.").unwrap();
        assert!(pos_m1 < pos_m2 && pos_m2 < pos_c1);
        assert!(out.contains("(Session s5)"));

        // Episodics: Session A (peak 0.95) co-locates #2 before #10 (`memory_id ASC`) ahead of Session B (peak 0.85)
        let pos_a_early = out.find("Session A earlier memory.").unwrap();
        let pos_a_late = out.find("Session A later memory.").unwrap();
        let pos_b = out.find("Session B memory.").unwrap();
        assert!(pos_a_early < pos_a_late && pos_a_late < pos_b);

        // CRLF Profile rendering leaves no stray `\r`, NaN confidence doesn't panic, and `"me"` groups with `"user"`
        let edge_resp = RecallResponse {
            memories: vec![
                mk_prof(11, "me", "s1", "2023-05-01", f32::NAN, "User owns Max.\r\nSource turns:\r\n[Turn 1 | user]: Max"),
                mk_prof(12, "user", "s2", "2023-05-02", 0.90, "User likes Rust."),
            ],
            trace: RecallTrace::default(),
        };
        let edge_out = edge_resp.format_for_llm();
        assert!(edge_out.contains("User owns Max. (Session s1)\nSource turns:"));
        assert!(!edge_out.contains("\r (Session"));
        assert!(edge_out.contains("- [user | 2023-05-01]"));
    }
}
