use std::sync::Arc;

use async_trait::async_trait;
use haro_mem_core::{
    CompletionRequest, CompletionResponse, HaroConfig, HaroEngine, HaroError, LlmBackend,
    MemoryKind, RememberRequest, SessionTurn, TokenUsage, TraversalMode,
};

uniffi::setup_scaffolding!();

#[derive(Debug, thiserror::Error, uniffi::Error)]
pub enum FfiHaroError {
    #[error("Storage error: {message}")]
    Storage { message: String },
    #[error("Backend error: {message}")]
    Backend { message: String },
    #[error("Serialization error: {message}")]
    Serialization { message: String },
    #[error("Model parse error: {message}")]
    ModelParse { message: String },
    #[error("Config error: {message}")]
    Config { message: String },
    #[error("Memory not found: {message}")]
    NotFound { message: String },
    #[error("Haro error: {message}")]
    Message { message: String },
}

impl From<HaroError> for FfiHaroError {
    fn from(e: HaroError) -> Self {
        match e {
            HaroError::Storage(err) => Self::Storage {
                message: err.to_string(),
            },
            HaroError::Backend(message) => Self::Backend { message },
            HaroError::Serde(err) => Self::Serialization {
                message: err.to_string(),
            },
            HaroError::ModelParse(message) => Self::ModelParse { message },
            HaroError::Config(message) => Self::Config { message },
            HaroError::NotFound(message) => Self::NotFound { message },
        }
    }
}

/// Request passed from Haro Core up to the mobile/host LLM implementation.
#[derive(Debug, Clone, uniffi::Record)]
pub struct FfiCompletionRequest {
    /// Fixed/append-only prefix (map to `system` role for Prefix KV Cache reuse).
    pub system_prefix: String,
    /// Dynamic query/window suffix (map to `user` role).
    pub user_suffix: String,
    /// Optional cache key hint for engines with explicit on-disk KV slot persistence.
    pub prefix_cache_key: Option<String>,
    pub temperature: f32,
    pub max_tokens: u32,
}

/// Response returned from the mobile/host LLM implementation back into Haro Core.
#[derive(Debug, Clone, uniffi::Record)]
pub struct FfiCompletionResponse {
    pub text: String,
    pub prompt_tokens: u32,
    pub cached_tokens: u32,
    pub completion_tokens: u32,
    pub latency_ms: u64,
}

/// Dependency-Inversion Callback Interface for Mobile & Host Apps (Swift / Kotlin / Python).
///
/// `haro-mem-ffi` has **zero HTTP / TLS dependencies**. The host app supplies its own inference
/// or network transport — e.g. Apple MLX Swift, local `llama.cpp` Metal/Vulkan, Android AICore,
/// `URLSession`, or `OkHttp`.
#[uniffi::export(callback_interface)]
pub trait FfiLlmBackend: Send + Sync {
    fn model_id(&self) -> String;

    fn complete(
        &self,
        request: FfiCompletionRequest,
    ) -> Result<FfiCompletionResponse, FfiHaroError>;

    /// Optional hook to asynchronously pre-warm a sealed summary block's KV cache.
    fn prefetch_prefix(&self, cache_key: String, prefix_text: String);
}

/// Thin async adapter bridging synchronous UniFFI host callbacks into `haro_mem_core::LlmBackend`.
/// Runs directly on the caller's thread via `futures_executor::block_on` with zero hidden Rust thread pools.
struct FfiBackendAdapter {
    model_id: String,
    inner: Arc<dyn FfiLlmBackend>,
}

impl FfiBackendAdapter {
    fn new(backend: Box<dyn FfiLlmBackend>) -> Self {
        let model_id = backend.model_id();
        Self {
            model_id,
            inner: Arc::from(backend),
        }
    }
}

#[async_trait]
impl LlmBackend for FfiBackendAdapter {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    async fn complete(&self, req: CompletionRequest) -> haro_mem_core::Result<CompletionResponse> {
        let ffi_req = FfiCompletionRequest {
            system_prefix: req.system_prefix,
            user_suffix: req.user_suffix,
            prefix_cache_key: req.prefix_cache_key,
            temperature: req.temperature,
            max_tokens: u32::try_from(req.max_tokens).unwrap_or(u32::MAX),
        };

        let ffi_resp = self
            .inner
            .complete(ffi_req)
            .map_err(|e| HaroError::Backend(e.to_string()))?;

        Ok(CompletionResponse {
            text: ffi_resp.text,
            usage: TokenUsage {
                prompt_tokens: ffi_resp.prompt_tokens as usize,
                cached_tokens: ffi_resp.cached_tokens as usize,
                completion_tokens: ffi_resp.completion_tokens as usize,
            },
            latency_ms: ffi_resp.latency_ms,
        })
    }

    async fn prefetch_prefix(&self, prefix_cache_key: &str, system_prefix: &str) {
        self.inner
            .prefetch_prefix(prefix_cache_key.to_string(), system_prefix.to_string());
    }
}

/// Pure offline configuration for mobile/embedded `HaroMemory` (zero network/URL fields).
#[derive(Debug, Clone, uniffi::Record)]
pub struct FfiConfig {
    pub db_path: String,
    pub namespace: String,
    pub comparison_context_window: u32,
    pub latency_token_budget: u32,
    pub summary_block_token_limit: u32,
    pub full_recall_mode: bool,
    pub early_stop_target_count: u32,
    pub enable_conflict_resolution: bool,
    pub enable_multihop_recall: bool,
    /// Optional shared directory for single-writer Op-Log sync (e.g. iOS iCloud ubiquity container).
    pub sync_dir: Option<String>,
    /// Optional unique device/agent identifier for Op-Log ownership.
    pub device_id: Option<String>,
}

#[derive(Debug, Clone, uniffi::Record)]
pub struct FfiSyncReport {
    pub exported: u32,
    pub applied_inserts: u32,
    pub applied_tombstones: u32,
    pub skipped_duplicates: u32,
    pub files_scanned: u32,
}

#[derive(Debug, Clone, uniffi::Record)]
pub struct FfiSessionTurn {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, uniffi::Record)]
pub struct FfiRecalledItem {
    pub memory_id: i64,
    pub granularity: String,
    pub content: String,
    pub summary: String,
    pub detail: String,
    pub confidence: f32,
    pub keywords: Vec<String>,
    pub source_id: Option<String>,
    pub event_time: Option<String>,
}

fn to_ffi_record(rec: haro_mem_core::MemoryRecord) -> FfiMemoryRecord {
    FfiMemoryRecord {
        memory_id: rec.id,
        uuid: rec.uuid,
        namespace: rec.namespace,
        detail: rec.detail_content,
        summary: rec.summary_content,
        keywords: rec.keywords,
        source_id: rec.source_id,
        event_time: rec.event_time,
        created_at: rec.created_at,
        updated_at: rec.updated_at,
    }
}

#[derive(Debug, Clone, uniffi::Record)]
pub struct FfiMemoryRecord {
    pub memory_id: i64,
    pub uuid: String,
    pub namespace: String,
    pub detail: String,
    pub summary: String,
    pub keywords: Vec<String>,
    pub source_id: Option<String>,
    pub event_time: Option<String>,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, uniffi::Record)]
pub struct FfiRecallOutput {
    pub memories: Vec<FfiRecalledItem>,
    pub route: String,
    pub prompt_tokens: u32,
    pub cached_tokens: u32,
    pub cache_hit_ratio: f64,
    pub blocks_scanned: u32,
    pub multihop_triggered: bool,
    pub latency_ms: u64,
}

#[derive(Debug, Clone, uniffi::Record)]
pub struct FfiStats {
    pub namespace: String,
    pub active_memories: u32,
    pub tombstoned_memories: u32,
    pub total_keywords: u32,
    pub dead_keywords: u32,
    pub summary_blocks_sealed: u32,
    pub summary_blocks_active: u32,
}

/// Cross-platform HaroMemory handle exported via UniFFI for Swift (macOS/iOS),
/// Kotlin (Android), and Python. Uses Dependency Inversion: the host app injects
/// `writer_backend` and `comparison_backend` implementing `FfiLlmBackend`.
#[derive(uniffi::Object)]
pub struct HaroMemory {
    engine: HaroEngine,
}

#[uniffi::export]
impl HaroMemory {
    #[uniffi::constructor]
    pub fn new(
        cfg: FfiConfig,
        writer_backend: Box<dyn FfiLlmBackend>,
        comparison_backend: Box<dyn FfiLlmBackend>,
    ) -> Result<Arc<Self>, FfiHaroError> {
        let writer = Arc::new(FfiBackendAdapter::new(writer_backend));
        let comparator = Arc::new(FfiBackendAdapter::new(comparison_backend));

        let core_cfg = HaroConfig {
            namespace: cfg.namespace,
            model_version: comparator.model_id().to_string(),
            comparison_context_window: cfg.comparison_context_window as usize,
            latency_token_budget: cfg.latency_token_budget as usize,
            cost_token_budget: cfg.latency_token_budget as usize,
            summary_block_token_limit: (cfg.summary_block_token_limit as usize).max(64),
            enable_conflict_resolution: cfg.enable_conflict_resolution,
            enable_multihop_recall: cfg.enable_multihop_recall,
            parallel_profile_scan: false,
            sync_dir: cfg.sync_dir,
            device_id: cfg.device_id,
            fallback_mode: if cfg.full_recall_mode {
                TraversalMode::FullRecall { timeout_ms: None }
            } else {
                TraversalMode::BudgetEarlyStop {
                    target_count: cfg.early_stop_target_count.max(1) as usize,
                    max_context_tokens: HaroConfig::default().main_model_injection_budget,
                    early_stop_confidence: 0.95,
                }
            },
            ..Default::default()
        };

        let engine = HaroEngine::open(&cfg.db_path, core_cfg, writer, comparator)?;

        Ok(Arc::new(Self { engine }))
    }

    pub fn remember(
        &self,
        turns: Vec<FfiSessionTurn>,
        session_time: Option<String>,
        source_id: Option<String>,
        max_memories: Option<u32>,
    ) -> Result<Vec<i64>, FfiHaroError> {
        if turns.len() > 200 {
            return Err(FfiHaroError::Config {
                message: "turns exceeds max limit of 200".to_string(),
            });
        }
        let cleaned_turns: Vec<SessionTurn> = turns
            .into_iter()
            .filter(|t| !t.content.trim().is_empty())
            .map(|t| SessionTurn {
                role: if t.role.trim().is_empty() {
                    "user".to_string()
                } else {
                    t.role
                },
                content: t.content,
            })
            .collect();
        let req = RememberRequest {
            turns: cleaned_turns,
            session_time,
            source_id,
            max_memories: max_memories.map(|n| (n as usize).clamp(1, 64)),
        };
        let resp = futures_executor::block_on(self.engine.remember(&req))?;
        Ok(resp.memories.into_iter().map(|m| m.memory.id).collect())
    }

    pub fn remember_structured(
        &self,
        detail: String,
        summary: String,
        keywords: Vec<String>,
        source_id: Option<String>,
        event_time: Option<String>,
    ) -> Result<i64, FfiHaroError> {
        if detail.trim().is_empty() || summary.trim().is_empty() {
            return Err(FfiHaroError::Config {
                message: "detail and summary must be non-empty".to_string(),
            });
        }
        let clean_kws: Vec<String> = keywords
            .into_iter()
            .map(|k| k.trim().to_string())
            .filter(|k| !k.is_empty())
            .take(32)
            .collect();
        if clean_kws.is_empty() {
            return Err(FfiHaroError::Config {
                message: "keywords must contain at least one non-empty keyword".to_string(),
            });
        }
        let resp = self.engine.remember_structured_with_meta(
            &detail,
            &summary,
            &clean_kws,
            source_id.as_deref(),
            event_time.as_deref(),
        )?;
        Ok(resp.memory.id)
    }

    pub fn remember_profile_structured(
        &self,
        subject: Option<String>,
        detail: String,
        summary: String,
        keywords: Vec<String>,
        source_id: Option<String>,
        event_time: Option<String>,
    ) -> Result<i64, FfiHaroError> {
        if detail.trim().is_empty() || summary.trim().is_empty() {
            return Err(FfiHaroError::Config {
                message: "detail and summary must be non-empty".to_string(),
            });
        }
        let clean_kws: Vec<String> = keywords
            .into_iter()
            .map(|k| k.trim().to_string())
            .filter(|k| !k.is_empty())
            .take(32)
            .collect();
        if clean_kws.is_empty() {
            return Err(FfiHaroError::Config {
                message: "keywords must contain at least one non-empty keyword".to_string(),
            });
        }
        let resp = self.engine.remember_structured_typed(
            MemoryKind::Profile,
            subject.as_deref(),
            &detail,
            &summary,
            &clean_kws,
            source_id.as_deref(),
            event_time.as_deref(),
        )?;
        Ok(resp.memory.id)
    }

    pub fn recall(&self, query_text: String) -> Result<FfiRecallOutput, FfiHaroError> {
        let trimmed = query_text.trim();
        if trimmed.is_empty() {
            return Err(FfiHaroError::Config {
                message: "query_text must not be empty".to_string(),
            });
        }
        let resp = futures_executor::block_on(self.engine.recall(trimmed))?;
        let memories = resp
            .memories
            .into_iter()
            .map(|m| FfiRecalledItem {
                memory_id: m.memory_id,
                granularity: format!("{:?}", m.granularity),
                content: m.content,
                summary: m.summary,
                detail: m.detail,
                confidence: m.confidence,
                keywords: m.keywords,
                source_id: m.source_id,
                event_time: m.event_time,
            })
            .collect();

        Ok(FfiRecallOutput {
            memories,
            route: resp
                .trace
                .route
                .map(|r| format!("{r:?}"))
                .unwrap_or_else(|| "None".to_string()),
            prompt_tokens: u32::try_from(resp.trace.total_prompt_tokens).unwrap_or(u32::MAX),
            cached_tokens: u32::try_from(resp.trace.total_cached_tokens).unwrap_or(u32::MAX),
            cache_hit_ratio: resp.trace.prefix_cache_hit_ratio(),
            blocks_scanned: u32::try_from(resp.trace.blocks_scanned).unwrap_or(u32::MAX),
            multihop_triggered: resp.trace.multihop_triggered,
            latency_ms: resp.trace.latency_ms,
        })
    }

    pub fn update(
        &self,
        old_memory_id: i64,
        new_raw_content: String,
    ) -> Result<Vec<i64>, FfiHaroError> {
        let resp =
            futures_executor::block_on(self.engine.update(old_memory_id, &new_raw_content))?;
        Ok(resp.memories.into_iter().map(|m| m.memory.id).collect())
    }

    pub fn get_memory(&self, memory_id: i64) -> Result<FfiMemoryRecord, FfiHaroError> {
        let rec = self.engine.get_memory(memory_id)?;
        Ok(to_ffi_record(rec))
    }

    /// Paginated list of active memories (newest first, max 500 per page) for mobile Settings UI.
    pub fn list_memories(
        &self,
        limit: u32,
        offset: u32,
    ) -> Result<Vec<FfiMemoryRecord>, FfiHaroError> {
        let recs = self.engine.list_memories(limit as usize, offset as usize)?;
        Ok(recs.into_iter().map(to_ffi_record).collect())
    }

    /// Create a consistent, standalone, WAL-safe hot backup at `dest_path` (`VACUUM INTO`).
    pub fn backup_to(&self, dest_path: String) -> Result<(), FfiHaroError> {
        Ok(self.engine.backup_to(dest_path)?)
    }

    pub fn forget(&self, memory_id: i64) -> Result<bool, FfiHaroError> {
        Ok(self.engine.forget(memory_id)?)
    }

    pub fn compact(&self) -> Result<u32, FfiHaroError> {
        let r = self.engine.compact()?;
        Ok(u32::try_from(
            r.removed_dead_keywords + r.compacted_summary_blocks + r.compacted_profile_blocks,
        )
        .unwrap_or(u32::MAX))
    }

    pub fn sync(&self) -> Result<FfiSyncReport, FfiHaroError> {
        let r = self.engine.sync()?;
        Ok(FfiSyncReport {
            exported: u32::try_from(r.exported).unwrap_or(u32::MAX),
            applied_inserts: u32::try_from(r.applied_inserts).unwrap_or(u32::MAX),
            applied_tombstones: u32::try_from(r.applied_tombstones).unwrap_or(u32::MAX),
            skipped_duplicates: u32::try_from(r.skipped_duplicates).unwrap_or(u32::MAX),
            files_scanned: u32::try_from(r.files_scanned).unwrap_or(u32::MAX),
        })
    }

    pub fn stats(&self) -> Result<FfiStats, FfiHaroError> {
        let s = self.engine.stats()?;
        Ok(FfiStats {
            namespace: s.namespace,
            active_memories: u32::try_from(s.active_memories).unwrap_or(u32::MAX),
            tombstoned_memories: u32::try_from(s.tombstoned_memories).unwrap_or(u32::MAX),
            total_keywords: u32::try_from(s.total_keywords).unwrap_or(u32::MAX),
            dead_keywords: u32::try_from(s.dead_keywords).unwrap_or(u32::MAX),
            summary_blocks_sealed: u32::try_from(s.summary_blocks_sealed).unwrap_or(u32::MAX),
            summary_blocks_active: u32::try_from(s.summary_blocks_active).unwrap_or(u32::MAX),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    struct MockMobileBackend {
        fail_next: Arc<AtomicBool>,
    }

    impl FfiLlmBackend for MockMobileBackend {
        fn model_id(&self) -> String {
            "on-device-local-llm".to_string()
        }

        fn complete(
            &self,
            request: FfiCompletionRequest,
        ) -> Result<FfiCompletionResponse, FfiHaroError> {
            if self.fail_next.load(Ordering::SeqCst) {
                return Err(FfiHaroError::Message {
                    message: "simulated mobile NPU thermal throttle".into(),
                });
            }
            let text = if request.system_prefix.contains("atomic memory extractor") {
                r#"{"memories": [{"detail": "User prefers dark mode on iOS.", "summary": "User prefers iOS dark mode.", "keywords": ["iOS", "dark mode"], "turn_indices": [1]}]}"#
            } else if request.system_prefix.contains("keyword_pool") {
                r#"{"kw_ids": [1, 2], "keywords": ["iOS", "dark mode"]}"#
            } else if request.system_prefix.contains("completeness checker") {
                r#"{"sufficient": true}"#
            } else {
                r#"{"matches": [{"id": 1, "confidence": 0.96}]}"#
            };
            Ok(FfiCompletionResponse {
                text: text.to_string(),
                prompt_tokens: 120,
                cached_tokens: 100,
                completion_tokens: 20,
                latency_ms: 8,
            })
        }

        fn prefetch_prefix(&self, _cache_key: String, _prefix_text: String) {}
    }

    #[test]
    fn ffi_dependency_inversion_full_remember_recall_error_and_compact_lifecycle() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let db_path = std::env::temp_dir().join(format!(
            "haro_ffi_di_test_{}_{nanos}.db",
            std::process::id()
        ));

        let fail_flag = Arc::new(AtomicBool::new(false));
        let writer = Box::new(MockMobileBackend {
            fail_next: fail_flag.clone(),
        });
        let comparator = Box::new(MockMobileBackend {
            fail_next: fail_flag.clone(),
        });

        let sync_dir = std::env::temp_dir().join(format!(
            "haro_ffi_sync_test_{}_{nanos}",
            std::process::id()
        ));

        let mem = HaroMemory::new(
            FfiConfig {
                db_path: db_path.to_string_lossy().to_string(),
                namespace: "mobile_ios".into(),
                comparison_context_window: 32_768,
                latency_token_budget: 8_192,
                summary_block_token_limit: 4_096,
                full_recall_mode: true,
                early_stop_target_count: 5,
                enable_conflict_resolution: true,
                enable_multihop_recall: true,
                sync_dir: Some(sync_dir.to_string_lossy().to_string()),
                device_id: Some("iphone-test".into()),
            },
            writer,
            comparator,
        )
        .unwrap();

        // 1. End-to-end remember() routed through host FfiLlmBackend callback!
        let ids = mem
            .remember(
                vec![FfiSessionTurn {
                    role: "user".into(),
                    content: "I always prefer dark mode on iOS.".into(),
                }],
                Some("2026-12-17 19:50".into()),
                Some("ios_chat_1".into()),
                Some(4),
            )
            .unwrap();
        assert_eq!(ids, vec![1]);

        // 2. End-to-end recall() routed through host FfiLlmBackend callback!
        let recalled = mem.recall("What theme do I prefer on iOS?".into()).unwrap();
        assert_eq!(recalled.route, "DetailDirect");
        assert_eq!(recalled.memories.len(), 1);
        assert_eq!(recalled.memories[0].source_id.as_deref(), Some("ios_chat_1"));
        assert!(recalled.cache_hit_ratio > 0.7);
        assert!(!recalled.multihop_triggered);

        // 3. Host callback error propagates cleanly across FFI without panicking!
        fail_flag.store(true, Ordering::SeqCst);
        let err = mem.recall("trigger host error".into()).unwrap_err();
        assert!(err.to_string().contains("thermal throttle"));
        fail_flag.store(false, Ordering::SeqCst);

        // 4. Structured write + profile structured write + forget idempotency + compaction
        let id2 = mem
            .remember_structured(
                "Offline detail".into(),
                "Offline summary".into(),
                vec!["Offline".into()],
                None,
                None,
            )
            .unwrap();
        assert_eq!(id2, 2);
        let id3 = mem
            .remember_profile_structured(
                Some("me".into()),
                "User prefers local MLX models.".into(),
                "Prefers local MLX.".into(),
                vec!["MLX".into()],
                None,
                None,
            )
            .unwrap();
        assert_eq!(id3, 3);
        assert!(mem.forget(id2).unwrap());
        assert!(!mem.forget(id2).unwrap(), "double forget must return false");
        assert!(mem.forget(id3).unwrap());
        let cleaned = mem.compact().unwrap();
        assert!(cleaned >= 2);

        let sync_rep = mem.sync().unwrap();
        assert_eq!(sync_rep.applied_inserts, 0);

        let st = mem.stats().unwrap();
        assert_eq!(st.namespace, "mobile_ios");
        assert_eq!(st.active_memories, 1);

        // 5. Paginated list_memories() & WAL-safe hot backup_to()
        let listed = mem.list_memories(20, 0).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].memory_id, 1);
        assert!(mem.list_memories(20, 1).unwrap().is_empty());

        let backup_path = std::env::temp_dir().join(format!(
            "haro_ffi_backup_{}_{nanos}.db",
            std::process::id()
        ));
        mem.backup_to(backup_path.to_string_lossy().to_string())
            .unwrap();
        assert!(backup_path.is_file());

        let _ = std::fs::remove_file(&backup_path);
        let _ = std::fs::remove_dir_all(&sync_dir);
        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
    }
}
