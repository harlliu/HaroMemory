use crate::types::BlockTokenLimits;
use serde::{Deserialize, Serialize};

/// Triggering policy for Channel B (VRAM-cached append-only `BlockKind::Profile` prefix scan).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProfileScanPolicy {
    /// Post-Step-1 intent-gated: runs Channel B alongside Step 2A on `Personalization | Inferential | Aggregation`,
    /// 0 extra calls on `Factual` (with pre-fallback safety net when Channel A yields 0 hits).
    #[default]
    Auto,
    /// Always run Channel B on Pass 1 (post-filtered by Step-1 intent to protect abstention).
    AlwaysParallel,
    /// Disable Channel B profile prefix scan (profile rows remain reachable via keyword & SQL subject lookup).
    Off,
}

/// Completion strategy for chunked summary fallback traversal.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum TraversalMode {
    /// Scan all summary blocks to return every relevant memory.
    /// High hit-rate blocks run first (overlapping cold-block prefetching),
    /// with an optional latency circuit breaker (`timeout_ms`).
    FullRecall {
        /// Optional soft latency budget in milliseconds (None = no timeout).
        timeout_ms: Option<u64>,
    },
    /// Stop scanning remaining low-hit-rate blocks once `target_count`,
    /// `max_context_tokens`, or `early_stop_confidence` is met.
    BudgetEarlyStop {
        target_count: usize,
        max_context_tokens: usize,
        early_stop_confidence: f32,
    },
}

impl Default for TraversalMode {
    fn default() -> Self {
        TraversalMode::FullRecall { timeout_ms: None }
    }
}

fn default_true() -> bool {
    true
}

fn default_max_output_tokens() -> usize {
    16_384
}

fn default_profile_block_token_limit() -> usize {
    4_096
}

fn default_max_profile_blocks_per_recall() -> usize {
    3
}

fn default_max_aggregation_sweep_blocks() -> usize {
    8
}

fn default_aggregation_min_confidence() -> f32 {
    0.55
}

fn default_max_forget_per_call() -> usize {
    3
}

/// Configuration for the Haro hierarchical prefix-KV-cached memory engine.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HaroConfig {
    /// Isolation namespace (per-user / per-agent partition).
    pub namespace: String,

    /// Active comparison model version identifier (bound to persisted KV caches).
    pub model_version: String,

    /// Available context window (tokens) of the comparison model (W_avail).
    pub comparison_context_window: usize,

    /// Safety factor alpha in (0.3, 0.7) to prevent long-context attention dilution.
    pub attention_safety_alpha: f32,

    /// Max token budget to satisfy single-step latency ceiling (B_latency).
    pub latency_token_budget: usize,

    /// Max token computation budget per retrieval comparison (B_cost).
    pub cost_token_budget: usize,

    /// Max memory tokens allowed to be injected into the main reasoning model context.
    pub main_model_injection_budget: usize,

    /// Max tokens per keyword block before auto-splitting into sealed keyword chunks.
    pub keyword_block_token_limit: usize,

    /// Max tokens per summary block before sealing (read-only) and opening a new active tail block.
    pub summary_block_token_limit: usize,

    /// Max tokens per enduring profile block before sealing (to HostRam) and opening a new VRAM tail block.
    /// Defaults to `4096` (clamped <= `dynamic_capacity_threshold() / 2` in `HaroEngine`) so profile
    /// prefix scans stay safely inside 32K context windows.
    #[serde(default = "default_profile_block_token_limit")]
    pub profile_block_token_limit: usize,

    /// Channel B profile prefix scan policy (`auto` [default] | `always_parallel` | `off`).
    #[serde(default)]
    pub profile_scan_policy: ProfileScanPolicy,

    /// Whether Channel B may run concurrently with Step 2A (`route_candidates`) via zero-unsafe `join2`.
    /// Defaults to `false` (safe for library embedders, UniFFI mobile, and local `concurrency=1` servers);
    /// MCP/CLI/bench auto-enable it for remote non-loopback endpoints.
    #[serde(default)]
    pub parallel_profile_scan: bool,

    /// Max number of `BlockKind::Profile` blocks scanned by Channel B per recall (default `3`, hottest/newest first).
    #[serde(default = "default_max_profile_blocks_per_recall")]
    pub max_profile_blocks_per_recall: usize,

    /// Max number of uncovered `BlockKind::Summary` blocks scanned by Channel C on `QueryIntent::Aggregation`
    /// Pass 1 (default `8`; `0` disables supplemental Channel C while preserving Phase 5 fallback).
    #[serde(default = "default_max_aggregation_sweep_blocks")]
    pub max_aggregation_sweep_blocks: usize,

    /// Minimum relevance confidence for Channel C supplemental `Aggregation` summary sweeps (default `0.55`,
    /// clamped to `0.0..=1.0`, non-finite sanitized to `0.55`; effective floor is `max(min_relevance_confidence)`).
    #[serde(default = "default_aggregation_min_confidence")]
    pub aggregation_min_confidence: f32,

    /// Sliding window size (number of recent queries) used to compute block hit rate H(Bi).
    pub hit_rate_window_queries: usize,

    /// Cold-start priority boost for a newly opened active tail block.
    pub active_block_cold_start_boost: f32,

    /// Dead keyword ratio threshold (0.0..1.0) to trigger idle compaction.
    pub keyword_compaction_threshold: f32,

    /// Dead/superseded summary ratio inside a sealed block to trigger single-block compaction.
    pub summary_block_compaction_threshold: f32,

    /// Minimum relevance confidence (0.0..1.0) to accept a candidate memory.
    pub min_relevance_confidence: f32,

    /// Max reference keywords passed to the LLM during ingestion for controlled vocabulary alignment.
    pub controlled_vocab_reference_limit: usize,

    /// Number of keywords to extract per memory (min, max).
    pub keywords_per_memory: (usize, usize),

    /// Traversal completion mode during chunked summary fallback.
    pub fallback_mode: TraversalMode,

    /// Automatically detect and supersede conflicting/outdated memories via LSM tombstoning
    /// during `remember()` whenever overlapping or semantically related active memories exist.
    pub enable_conflict_resolution: bool,

    /// Run KV-cached semantic keyword-pool recall (`comparison_backend`, sharing the exact
    /// global keyword prefix cache with `recall()`) during `remember()` to catch cross-lingual
    /// and synonym conflicts/merges/forgets beyond literal `>=2` keyword overlap. Default `true`.
    #[serde(default = "default_true")]
    pub enable_write_semantic_recall: bool,

    /// Maximum number of autonomous erasure mutations (`FORGET` + `REDACT`) allowed in a single
    /// `remember()` call (default `3`; fail-closed when exceeded; `0` disables autonomous erasure).
    #[serde(default = "default_max_forget_per_call")]
    pub max_forget_per_call: usize,

    /// Enable optional 1-hop iterative follow-up recall when initial recalled memories are
    /// insufficient for multi-hop reasoning or cross-session aggregation queries.
    pub enable_multihop_recall: bool,

    /// Zero-LLM active session sibling expansion: after primary recall, pull active sibling
    /// memories sharing the same `source_id` as top recalled sessions within remaining budget
    /// (strictly active-only; never resurrects tombstones; skips coarse >12-memory tags).
    #[serde(default = "default_true")]
    pub expand_session_siblings: bool,

    /// Max output tokens requested per internal LLM call (extraction, routing, screening,
    /// fallback, conflict resolution, multi-hop). Default `16384` gives generous headroom for
    /// reasoning/thinking models while remaining compatible with 2025/2026 mainstream endpoints.
    #[serde(default = "default_max_output_tokens")]
    pub max_output_tokens: usize,

    /// Optional directory for multi-device single-writer Op-Log sync (e.g., iCloud Drive,
    /// Syncthing, Dropbox, or WebDAV folder). Supports `~` expansion on Unix & Windows.
    #[serde(default)]
    pub sync_dir: Option<String>,

    /// Optional unique device/agent identifier for Op-Log ownership (auto-persisted UUID if omitted).
    #[serde(default)]
    pub device_id: Option<String>,
}

impl Default for HaroConfig {
    fn default() -> Self {
        Self {
            namespace: "default".to_string(),
            model_version: "default-v1".to_string(),
            comparison_context_window: 32_768,
            attention_safety_alpha: 0.5,
            latency_token_budget: 8_192,
            cost_token_budget: 8_192,
            main_model_injection_budget: 6_144,
            keyword_block_token_limit: 65_536,
            summary_block_token_limit: 16_384,
            profile_block_token_limit: default_profile_block_token_limit(),
            profile_scan_policy: ProfileScanPolicy::Auto,
            parallel_profile_scan: false,
            max_profile_blocks_per_recall: default_max_profile_blocks_per_recall(),
            max_aggregation_sweep_blocks: default_max_aggregation_sweep_blocks(),
            aggregation_min_confidence: default_aggregation_min_confidence(),
            hit_rate_window_queries: 100,
            active_block_cold_start_boost: 0.25,
            keyword_compaction_threshold: 0.15,
            summary_block_compaction_threshold: 0.20,
            min_relevance_confidence: 0.5,
            controlled_vocab_reference_limit: 200,
            keywords_per_memory: (3, 8),
            fallback_mode: TraversalMode::FullRecall { timeout_ms: None },
            enable_conflict_resolution: true,
            enable_write_semantic_recall: true,
            max_forget_per_call: default_max_forget_per_call(),
            enable_multihop_recall: true,
            expand_session_siblings: true,
            max_output_tokens: default_max_output_tokens(),
            sync_dir: None,
            device_id: None,
        }
    }
}

impl HaroConfig {
    /// Dynamic capacity threshold: T_th = min(W_avail * alpha, B_latency, B_cost).
    pub fn dynamic_capacity_threshold(&self) -> usize {
        let w_safe = ((self.comparison_context_window as f32)
            * self.attention_safety_alpha.clamp(0.1, 0.9)) as usize;
        w_safe
            .min(self.latency_token_budget)
            .min(self.cost_token_budget)
            .max(256)
    }

    /// Clamped per-kind block token limits threaded across writes, compaction, and Op-Log sync.
    pub fn block_token_limits(&self) -> BlockTokenLimits {
        let profile_cap = (self.dynamic_capacity_threshold() / 2).max(16);
        BlockTokenLimits {
            keyword: self.keyword_block_token_limit.max(16),
            summary: self.summary_block_token_limit.max(16),
            profile: self.profile_block_token_limit.clamp(16, profile_cap),
        }
    }

    /// Capped output budget for lightweight JSON classification calls (keyword selection, profile scan,
    /// multi-hop decision) so `prefix_tokens + max_tokens` never overflows 32K context windows.
    pub fn classification_max_output_tokens(&self) -> usize {
        self.max_output_tokens.clamp(256, 2_048)
    }
}
