pub mod backend;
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
pub use config::{HaroConfig, TraversalMode};
pub use engine::HaroEngine;
pub use error::{HaroError, Result};
pub use types::{
    BlockKind, BlockMetadata, BlockStatus, CompactionReport, EngineStats, FallbackReason,
    KeywordEntry, MemoryRecord, MemoryStatus, RecallResponse, RecallRoute, RecallTrace,
    RecalledMemory, RememberRequest, RememberResponse, ReturnedGranularity, SessionTurn,
    StorageTier, StoredMemory, SyncReport,
};
