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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BlockKind {
    Keyword,
    Summary,
}

impl BlockKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Keyword => "keyword",
            Self::Summary => "summary",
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
    pub model_version_switched: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineStats {
    pub namespace: String,
    pub active_memories: usize,
    pub tombstoned_memories: usize,
    pub total_keywords: usize,
    pub dead_keywords: usize,
    pub keyword_blocks: usize,
    pub summary_blocks_sealed: usize,
    pub summary_blocks_active: usize,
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
