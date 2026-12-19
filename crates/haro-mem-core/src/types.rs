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
    /// Existing memory IDs automatically tombstoned (`superseded`) by conflict resolution.
    #[serde(default)]
    pub superseded_ids: Vec<i64>,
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
    /// renders compact `[User & Entity Profiles]` first followed by `[Relevant Memories]`
    /// with session/date metadata (avoiding duplicate date stamps when already anchored).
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
            let mut block = String::from("[User & Entity Profiles]\n");
            for m in profiles {
                let subj = m
                    .subject
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("user");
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
                block.push_str(m.content.trim());
                block.push('\n');
            }
            sections.push(block.trim_end().to_string());
        }

        if !episodic.is_empty() {
            let mut block = String::from("[Relevant Memories]\n");
            for (idx, m) in episodic.iter().enumerate() {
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
}
