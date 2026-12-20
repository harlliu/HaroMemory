pub mod backend;
pub mod calendar;
pub mod config;
pub mod engine;
pub mod error;
pub mod fallback;
pub mod prefix;
pub mod router;
pub mod storage;
pub mod sync;
pub mod tokenizer;
pub mod types;

pub use backend::{CompletionRequest, CompletionResponse, LlmBackend, TokenUsage};
pub use config::{HaroConfig, ProfileScanPolicy, TraversalMode};
pub use engine::HaroEngine;
pub use error::{HaroError, Result};
pub use types::{
    canonicalize_subject, normalize_subject, BlockKind, BlockMetadata, BlockStatus,
    BlockTokenLimits, CompactionReport, EngineStats, FallbackReason, KeywordEntry, MemoryKind,
    MemoryRecord, MemoryStatus, PreparedMemory, QueryIntent, RecallResponse, RecallRoute,
    RecallTrace, RecalledMemory, RememberRequest, RememberResponse, ReturnedGranularity,
    SessionTurn, StorageTier, StoredMemory, SyncReport,
};
