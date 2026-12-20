use std::collections::hash_map::RandomState;
use std::fs::{self, OpenOptions};
use std::hash::{BuildHasher, Hasher};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::error::{HaroError, Result};
use crate::storage::{expand_user_path, MemoryStore};
use crate::types::{BlockTokenLimits, MemoryKind, MemoryRecord, MemoryStatus, SyncReport};

const DEFAULT_MAX_SEGMENT_BYTES: u64 = 4 * 1024 * 1024; // 4 MiB per append-only segment

static RNG_SALT: AtomicU64 = AtomicU64::new(0);
static UUID_STATE: Mutex<(u64, u16)> = Mutex::new((0, 0));

fn unix_ms_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn unix_secs_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn random_u64() -> u64 {
    let mut h = RandomState::new().build_hasher();
    h.write_u64(unix_ms_now());
    h.write_u32(std::process::id());
    h.write_u64(RNG_SALT.fetch_add(1, Ordering::Relaxed));
    h.finish()
}

/// Generate a zero-dependency RFC 9562 UUIDv7 string (`xxxxxxxx-xxxx-7xxx-yxxx-xxxxxxxxxxxx`),
/// strictly monotonically time-ordered within a process and safe across devices/threads.
pub fn generate_uuid_v7() -> String {
    let (ms, seq) = {
        let mut st = UUID_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let now_ms = unix_ms_now() & 0x0000_FFFF_FFFF_FFFF;
        if now_ms > st.0 {
            st.0 = now_ms;
            st.1 = 0;
        } else if st.1 < 0x0FFF {
            st.1 += 1;
        } else {
            st.0 = st.0.saturating_add(1) & 0x0000_FFFF_FFFF_FFFF;
            st.1 = 0;
        }
        (st.0, st.1)
    };
    let rand_hi = random_u64();

    let mut b = [0u8; 16];
    b[0] = ((ms >> 40) & 0xFF) as u8;
    b[1] = ((ms >> 32) & 0xFF) as u8;
    b[2] = ((ms >> 24) & 0xFF) as u8;
    b[3] = ((ms >> 16) & 0xFF) as u8;
    b[4] = ((ms >> 8) & 0xFF) as u8;
    b[5] = (ms & 0xFF) as u8;
    // Version 7 (0111) + 12-bit sequence
    b[6] = 0x70 | (((seq >> 8) & 0x0F) as u8);
    b[7] = (seq & 0xFF) as u8;
    // RFC 4122 variant (10xx) + 62-bit entropy
    b[8] = 0x80 | (((rand_hi >> 56) & 0x3F) as u8);
    b[9] = ((rand_hi >> 48) & 0xFF) as u8;
    b[10] = ((rand_hi >> 40) & 0xFF) as u8;
    b[11] = ((rand_hi >> 32) & 0xFF) as u8;
    b[12] = ((rand_hi >> 24) & 0xFF) as u8;
    b[13] = ((rand_hi >> 16) & 0xFF) as u8;
    b[14] = ((rand_hi >> 8) & 0xFF) as u8;
    b[15] = (rand_hi & 0xFF) as u8;

    format_uuid_bytes(&b)
}

/// Deterministic 64-bit FNV-1a hash helper (zero external dependencies).
pub(crate) fn fnv1a_64_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &byte in bytes {
        h ^= byte as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

/// Deterministic 128-bit UUID (v5-formatted) used ONLY when migrating pre-sync databases so
/// identical copies of an existing SQLite DB on two devices receive identical UUIDs and never duplicate.
pub fn deterministic_legacy_uuid(namespace: &str, created_at: i64, detail_content: &str) -> String {
    fn fnv1a_64(seed: u64, parts: &[&[u8]]) -> u64 {
        let mut h = seed;
        for part in parts {
            for &byte in *part {
                h ^= byte as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01B3);
            }
            h ^= 0xFF;
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
        h
    }
    let ts_bytes = created_at.to_be_bytes();
    let hi = fnv1a_64(
        0xcbf2_9ce4_8422_2325,
        &[namespace.as_bytes(), &ts_bytes, detail_content.as_bytes()],
    );
    let lo = fnv1a_64(
        0x8422_2325_cbf2_9ce4,
        &[detail_content.as_bytes(), &ts_bytes, namespace.as_bytes()],
    );
    let mut b = [0u8; 16];
    b[..8].copy_from_slice(&hi.to_be_bytes());
    b[8..].copy_from_slice(&lo.to_be_bytes());
    b[6] = (b[6] & 0x0F) | 0x50; // version 5
    b[8] = (b[8] & 0x3F) | 0x80; // variant RFC 4122
    format_uuid_bytes(&b)
}

fn format_uuid_bytes(b: &[u8; 16]) -> String {
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        b[0], b[1], b[2], b[3],
        b[4], b[5],
        b[6], b[7],
        b[8], b[9],
        b[10], b[11], b[12], b[13], b[14], b[15]
    )
}

/// Sanitize a user-provided or auto-generated device ID so it is always a safe cross-platform directory name.
pub fn sanitize_device_id(raw: &str) -> String {
    let cleaned: String = raw
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .take(64)
        .collect();
    let trimmed = cleaned.trim_matches('-').to_string();
    if trimmed.is_empty() {
        "device".to_string()
    } else {
        trimmed
    }
}

/// Single idempotent CRDT operation written to `<sync_dir>/<device_id>/ops-XXXXXX.jsonl`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum SyncOp {
    Insert {
        op_id: String,
        device_id: String,
        ts: i64,
        namespace: String,
        uuid: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        domain_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        memory_kind: Option<MemoryKind>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        subject: Option<String>,
        detail_content: String,
        summary_content: String,
        keywords: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        source_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_time: Option<String>,
    },
    Tombstone {
        op_id: String,
        device_id: String,
        ts: i64,
        namespace: String,
        target_uuid: String,
        status: String,
    },
}

/// Local-first single-writer append-only Op-Log synchronizer.
///
/// Each device/agent appends exclusively to its own directory (`<sync_dir>/<device_id>/ops-XXXXXX.jsonl`),
/// guaranteeing zero file-level write conflicts across iCloud Drive, Syncthing, Dropbox, S3, or WebDAV.
/// Incoming remote operations are appended strictly to the local active tail block (or applied as LSM
/// tombstones), preserving every device's sealed summary blocks and prefix KV caches intact.
pub struct OpLogSync {
    sync_dir: PathBuf,
    device_id: String,
    max_segment_bytes: u64,
    /// Serializes `sync_now()` calls (lock order: `sync_lock` -> `write_lock`).
    sync_lock: Mutex<()>,
    write_lock: Mutex<()>,
}

impl OpLogSync {
    pub fn open<P: AsRef<Path>>(sync_dir: P, device_id: impl Into<String>) -> Result<Self> {
        let dir = expand_user_path(sync_dir.as_ref());
        let dev = sanitize_device_id(&device_id.into());
        let dev_dir = dir.join(&dev);
        fs::create_dir_all(&dev_dir).map_err(|e| {
            HaroError::Config(format!(
                "failed to create sync directory {}: {e}",
                dev_dir.display()
            ))
        })?;
        Ok(Self {
            sync_dir: dir,
            device_id: dev,
            max_segment_bytes: DEFAULT_MAX_SEGMENT_BYTES,
            sync_lock: Mutex::new(()),
            write_lock: Mutex::new(()),
        })
    }

    pub fn sync_dir(&self) -> &Path {
        &self.sync_dir
    }

    pub fn device_id(&self) -> &str {
        &self.device_id
    }

    /// Append a local `Insert` op to this device's single-writer JSONL log.
    pub fn emit_insert(
        &self,
        store: &MemoryStore,
        rec: &MemoryRecord,
        domain_id: Option<&str>,
    ) -> Result<()> {
        let op = SyncOp::Insert {
            op_id: generate_uuid_v7(),
            device_id: self.device_id.clone(),
            ts: rec.created_at,
            namespace: rec.namespace.clone(),
            uuid: rec.uuid.clone(),
            domain_id: domain_id.map(|s| s.to_string()),
            memory_kind: if rec.memory_kind == MemoryKind::Profile {
                Some(MemoryKind::Profile)
            } else {
                None
            },
            subject: rec.subject.clone(),
            detail_content: rec.detail_content.clone(),
            summary_content: rec.summary_content.clone(),
            keywords: rec.keywords.clone(),
            source_id: rec.source_id.clone(),
            event_time: rec.event_time.clone(),
        };
        self.append_op(&op)?;
        store.mark_uuid_exported(&rec.namespace, &rec.uuid)?;
        Ok(())
    }

    /// Append a local `Tombstone` op (`deleted` or `superseded`) to this device's single-writer JSONL log.
    pub fn emit_tombstone(
        &self,
        store: &MemoryStore,
        namespace: &str,
        target_uuid: &str,
        status: MemoryStatus,
    ) -> Result<()> {
        let safe_status = if status == MemoryStatus::Active {
            MemoryStatus::Deleted
        } else {
            status
        };
        let op = SyncOp::Tombstone {
            op_id: generate_uuid_v7(),
            device_id: self.device_id.clone(),
            ts: unix_secs_now(),
            namespace: namespace.to_string(),
            target_uuid: target_uuid.to_string(),
            status: safe_status.as_str().to_string(),
        };
        self.append_op(&op)?;
        store.mark_tombstone_exported(namespace, target_uuid)?;
        Ok(())
    }

    fn append_op(&self, op: &SyncOp) -> Result<()> {
        let _guard = self.write_lock.lock().unwrap_or_else(|e| e.into_inner());
        let dev_dir = self.sync_dir.join(&self.device_id);
        fs::create_dir_all(&dev_dir).map_err(|e| {
            HaroError::Config(format!("failed to ensure sync dir {}: {e}", dev_dir.display()))
        })?;
        // Refuse symlinked device directory or segment file to prevent arbitrary file append.
        if fs::symlink_metadata(&dev_dir)
            .map(|m| m.file_type().is_symlink())
            .unwrap_or(false)
        {
            return Err(HaroError::Config(format!(
                "refusing symlinked sync directory: {}",
                dev_dir.display()
            )));
        }

        let seg_path = self.select_active_segment(&dev_dir)?;
        if fs::symlink_metadata(&seg_path)
            .map(|m| m.file_type().is_symlink())
            .unwrap_or(false)
        {
            return Err(HaroError::Config(format!(
                "refusing symlinked oplog segment: {}",
                seg_path.display()
            )));
        }
        let mut line = serde_json::to_string(op)?;
        line.push('\n');

        #[cfg(unix)]
        let existed = seg_path.exists();
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&seg_path)
            .map_err(|e| {
                HaroError::Config(format!(
                    "failed to open oplog {}: {e}",
                    seg_path.display()
                ))
            })?;
        #[cfg(unix)]
        if !existed {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&seg_path, std::fs::Permissions::from_mode(0o600));
        }
        file.write_all(line.as_bytes()).map_err(|e| {
            HaroError::Config(format!(
                "failed to append oplog {}: {e}",
                seg_path.display()
            ))
        })?;
        // Ensure bytes are durably synced before SQLite marks the op as exported.
        file.sync_data().map_err(|e| {
            HaroError::Config(format!(
                "failed to sync oplog {}: {e}",
                seg_path.display()
            ))
        })?;
        Ok(())
    }

    fn select_active_segment(&self, dev_dir: &Path) -> Result<PathBuf> {
        let mut max_idx: Option<u32> = None;
        let mut latest_path: Option<PathBuf> = None;

        if let Ok(entries) = fs::read_dir(dev_dir) {
            for entry in entries.flatten() {
                let name = entry.file_name();
                let Some(s) = name.to_str() else {
                    continue;
                };
                if let Some(num) = parse_segment_number(s) {
                    if max_idx.is_none_or(|cur| num > cur) {
                        max_idx = Some(num);
                        latest_path = Some(entry.path());
                    }
                }
            }
        }

        if let (Some(idx), Some(path)) = (max_idx, latest_path) {
            if let Ok(meta) = fs::metadata(&path) {
                if meta.len() < self.max_segment_bytes {
                    return Ok(path);
                }
            }
            let next_idx = idx.checked_add(1).ok_or_else(|| {
                HaroError::Config("oplog segment index overflow".to_string())
            })?;
            return Ok(dev_dir.join(format!("ops-{next_idx:06}.jsonl")));
        }

        Ok(dev_dir.join("ops-000001.jsonl"))
    }

    /// Full bidirectional reconciliation:
    /// 1) Pull any unread complete JSONL ops from all device directories in `sync_dir`
    ///    (strictly tail-appending inserts & applying tombstones without mutating sealed blocks)
    /// 2) Export any pre-existing local memories that have not yet been published to `sync_dir`
    #[allow(clippy::too_many_arguments)]
    pub fn sync_now(
        &self,
        store: &MemoryStore,
        namespace: &str,
        model_version: &str,
        limits: BlockTokenLimits,
        export_unexported: bool,
    ) -> Result<SyncReport> {
        let _sync_guard = self.sync_lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut report = SyncReport::default();

        // Step 1: Pull all unread ops across every `<sync_dir>/<device>/*.jsonl` (strictly rejecting symlinks)
        const MAX_SYNC_READ_BYTES_PER_FILE: u64 = 16 * 1024 * 1024;
        const MAX_SYNC_LINE_BYTES: usize = 256 * 1024;
        const MAX_REMOTE_DETAIL_BYTES: usize = 64 * 1024;
        const MAX_REMOTE_SUMMARY_BYTES: usize = 4 * 1024;
        const MAX_REMOTE_KEYWORDS: usize = 32;
        const MAX_REMOTE_KW_CHARS: usize = 128;

        let mut op_files: Vec<(String, PathBuf)> = Vec::new();
        if let Ok(dev_entries) = fs::read_dir(&self.sync_dir) {
            for dev_entry in dev_entries.flatten() {
                let Ok(dev_ft) = dev_entry.file_type() else {
                    continue;
                };
                if dev_ft.is_symlink() || !dev_ft.is_dir() {
                    continue;
                }
                let dev_path = dev_entry.path();
                let Some(dev_name) = dev_entry.file_name().to_str().map(|s| s.to_string()) else {
                    continue;
                };
                if dev_name.starts_with('.') || sanitize_device_id(&dev_name) != dev_name {
                    continue;
                }
                if let Ok(files) = fs::read_dir(&dev_path) {
                    for f in files.flatten() {
                        let Ok(f_ft) = f.file_type() else {
                            continue;
                        };
                        if f_ft.is_symlink() || !f_ft.is_file() {
                            continue;
                        }
                        let fpath = f.path();
                        let Some(fname) = f.file_name().to_str().map(|s| s.to_string()) else {
                            continue;
                        };
                        // Skip hidden files and iCloud `.icloud` placeholders
                        if fname.starts_with('.') || !fname.ends_with(".jsonl") {
                            continue;
                        }
                        let rel = format!("{dev_name}/{fname}");
                        op_files.push((rel, fpath));
                    }
                }
            }
        }
        op_files.sort_by(|a, b| a.0.cmp(&b.0));

        for (rel_path, full_path) in op_files {
            let Ok(meta) = fs::symlink_metadata(&full_path) else {
                continue;
            };
            if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                continue;
            }
            let file_len = meta.len();
            let cursor_key = format!("{namespace}::{rel_path}");
            let mut cursor = store.get_sync_cursor(&cursor_key)?;
            if file_len < cursor {
                // File was recreated/truncated externally; persist cursor reset even if now 0 bytes
                cursor = 0;
                store.set_sync_cursor(&cursor_key, 0)?;
            }
            if file_len == cursor {
                continue;
            }

            report.files_scanned += 1;
            let Ok(mut f) = fs::File::open(&full_path) else {
                continue;
            };
            if f.seek(SeekFrom::Start(cursor)).is_err() {
                continue;
            }
            // Bounded read prevents OOM DoS from corrupted or oversized sync segments.
            let mut buf = Vec::new();
            if f.take(MAX_SYNC_READ_BYTES_PER_FILE)
                .read_to_end(&mut buf)
                .is_err()
            {
                continue;
            }

            // Only consume up to the last complete '\n' so mid-sync partial writes from iCloud/Syncthing
            // are cleanly deferred until the trailing newline lands.
            let Some(last_nl) = buf.iter().rposition(|&b| b == b'\n') else {
                continue;
            };
            let complete = &buf[..=last_nl];
            let new_cursor = cursor + complete.len() as u64;

            for raw_line in complete.split(|&b| b == b'\n') {
                if raw_line.is_empty() || raw_line.len() > MAX_SYNC_LINE_BYTES {
                    continue;
                }
                let Ok(line_str) = std::str::from_utf8(raw_line) else {
                    continue;
                };
                let trimmed = line_str.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Ok(op) = serde_json::from_str::<SyncOp>(trimmed) else {
                    continue;
                };

                match op {
                    SyncOp::Insert {
                        ts,
                        namespace: op_ns,
                        uuid,
                        domain_id,
                        memory_kind,
                        subject,
                        detail_content,
                        summary_content,
                        keywords,
                        source_id,
                        event_time,
                        ..
                    } => {
                        if op_ns != namespace
                            || uuid.trim().is_empty()
                            || detail_content.trim().is_empty()
                            || summary_content.trim().is_empty()
                            || detail_content.len() > MAX_REMOTE_DETAIL_BYTES
                            || summary_content.len() > MAX_REMOTE_SUMMARY_BYTES
                        {
                            continue;
                        }
                        let clean_kws: Vec<String> = keywords
                            .into_iter()
                            .map(|k| k.trim().to_string())
                            .filter(|k| !k.is_empty() && k.chars().count() <= MAX_REMOTE_KW_CHARS)
                            .take(MAX_REMOTE_KEYWORDS)
                            .collect();
                        let applied = store.apply_remote_insert(
                            &op_ns,
                            model_version,
                            &uuid,
                            domain_id.as_deref(),
                            memory_kind.unwrap_or(MemoryKind::Episodic),
                            subject.as_deref(),
                            &detail_content,
                            &summary_content,
                            &clean_kws,
                            source_id.as_deref(),
                            event_time.as_deref(),
                            Some(ts),
                            limits,
                        )?;
                        if applied {
                            report.applied_inserts += 1;
                        } else {
                            report.skipped_duplicates += 1;
                        }
                    }
                    SyncOp::Tombstone {
                        namespace: op_ns,
                        target_uuid,
                        status,
                        ts,
                        ..
                    } => {
                        if op_ns != namespace || target_uuid.trim().is_empty() {
                            continue;
                        }
                        let st = MemoryStatus::from_tombstone_str(&status);
                        if store.apply_remote_tombstone(&op_ns, &target_uuid, st, ts)? {
                            report.applied_tombstones += 1;
                        }
                    }
                }
            }

            store.set_sync_cursor(&cursor_key, new_cursor)?;
        }

        // Step 2: Export any local memories or tombstones not yet published to `sync_dir`
        if export_unexported {
            let unexported = store.list_unexported_memories(namespace)?;
            for (rec, domain_id) in unexported {
                self.emit_insert(store, &rec, domain_id.as_deref())?;
                if rec.status != MemoryStatus::Active {
                    self.emit_tombstone(store, &rec.namespace, &rec.uuid, rec.status)?;
                }
                report.exported += 1;
            }
            let unexported_tombs = store.list_unexported_tombstones(namespace)?;
            for (uuid, st) in unexported_tombs {
                self.emit_tombstone(store, namespace, &uuid, st)?;
                report.exported += 1;
            }
        }

        Ok(report)
    }
}

fn parse_segment_number(fname: &str) -> Option<u32> {
    let inner = fname.strip_prefix("ops-")?.strip_suffix(".jsonl")?;
    inner.parse::<u32>().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{CompletionRequest, CompletionResponse, LlmBackend, TokenUsage};
    use crate::config::HaroConfig;
    use crate::engine::HaroEngine;
    use std::sync::Arc;

    struct NoopBackend;

    #[async_trait::async_trait]
    impl LlmBackend for NoopBackend {
        fn model_id(&self) -> &str {
            "noop"
        }
        async fn complete(&self, _req: CompletionRequest) -> Result<CompletionResponse> {
            Ok(CompletionResponse {
                text: r#"{"memories": []}"#.to_string(),
                usage: TokenUsage::default(),
                latency_ms: 1,
            })
        }
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let p = std::env::temp_dir().join(format!(
            "haro_sync_test_{tag}_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn uuidv7_is_unique_and_monotonic_and_legacy_uuid_is_deterministic() {
        let u1 = generate_uuid_v7();
        let u2 = generate_uuid_v7();
        assert_eq!(u1.len(), 36);
        assert_eq!(&u1[14..15], "7");
        assert_ne!(u1, u2);
        assert!(u2 > u1);

        let d1 = deterministic_legacy_uuid("default", 1797515259, "Release v1.0 shipped");
        let d2 = deterministic_legacy_uuid("default", 1797515259, "Release v1.0 shipped");
        let d3 = deterministic_legacy_uuid("default", 1797515260, "Release v1.0 shipped");
        assert_eq!(d1, d2);
        assert_ne!(d1, d3);
        assert_eq!(&d1[14..15], "5");
    }

    #[test]
    fn two_devices_sync_inserts_tombstones_and_zero_duplicate_bootstrap() {
        let root = temp_dir("two_dev");
        let sync_dir = root.join("oplog");
        let db_a = root.join("device_a.db");
        let db_b = root.join("device_b.db");
        let mock: Arc<dyn LlmBackend> = Arc::new(NoopBackend);

        // Pre-seed Device A before sync is enabled, then copy DB to Device B (simulates existing copied DBs!)
        {
            let store_a = MemoryStore::open(&db_a).unwrap();
            store_a
                .insert_memory(
                    "default",
                    "v1",
                    "Release v1.0 shipped on 2026-06-01.",
                    "Project release v1.0.",
                    &["release".into(), "v1.0".into()],
                    Some("s0"),
                    Some("2026-06-01"),
                    4096,
                    4096,
                )
                .unwrap();
        }
        fs::copy(&db_a, &db_b).unwrap();

        let cfg_a = HaroConfig {
            sync_dir: Some(sync_dir.to_string_lossy().to_string()),
            device_id: Some("device-a".to_string()),
            ..Default::default()
        };

        let cfg_b = HaroConfig {
            sync_dir: Some(sync_dir.to_string_lossy().to_string()),
            device_id: Some("device-b".to_string()),
            ..Default::default()
        };

        let eng_a = HaroEngine::open(&db_a, cfg_a, mock.clone(), mock.clone()).unwrap();
        let eng_b = HaroEngine::open(&db_b, cfg_b, mock.clone(), mock.clone()).unwrap();

        // Both must still have exactly 1 active memory (zero duplicates on bootstrap!)
        assert_eq!(eng_a.stats().unwrap().active_memories, 1);
        assert_eq!(eng_b.stats().unwrap().active_memories, 1);

        // Device A writes a new memory -> Device B sees it automatically via stats()
        let m_from_a = eng_a
            .remember_structured(
                "Project uses Rust 2021 edition with SQLite WAL.",
                "Rust 2021 + SQLite WAL.",
                &["Rust".into(), "SQLite".into()],
            )
            .unwrap();
        assert_eq!(eng_b.stats().unwrap().active_memories, 2);

        // Device B writes a new memory -> Device A sees it automatically
        let m_from_b = eng_b
            .remember_structured(
                "Nightly CI workflow runs at 02:00 UTC.",
                "Nightly CI at 02:00 UTC.",
                &["CI".into(), "nightly".into()],
            )
            .unwrap();
        assert_eq!(eng_a.stats().unwrap().active_memories, 3);
        assert_eq!(eng_b.stats().unwrap().active_memories, 3);

        // Device B forgets Device A's memory (find its local id on B) -> Device A tombstones it too!
        let b_mem_id = (1..=10)
            .find(|&id| {
                eng_b
                    .get_memory(id)
                    .map(|r| r.uuid == m_from_a.memory.uuid)
                    .unwrap_or(false)
            })
            .expect("memory from A must exist on B");
        assert!(eng_b.forget(b_mem_id).unwrap());

        let st_a = eng_a.stats().unwrap();
        assert_eq!(st_a.active_memories, 2);
        assert_eq!(st_a.tombstoned_memories, 1);
        assert!(eng_a.get_memory(m_from_a.memory.id).is_err());

        // Verify Device B's memory survived on Device A with exact UUID
        let a_has_b = (1..=10).any(|id| {
            eng_a
                .get_memory(id)
                .map(|r| r.uuid == m_from_b.memory.uuid)
                .unwrap_or(false)
        });
        assert!(a_has_b);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn out_of_order_tombstone_and_partial_icloud_line_converge_cleanly() {
        let root = temp_dir("ooo_partial");
        let sync_dir = root.join("oplog");
        let db_c = root.join("device_c.db");
        let mock: Arc<dyn LlmBackend> = Arc::new(NoopBackend);

        // Device B's tombstone arrives BEFORE Device A's insert, AND an incomplete line without '\n' exists
        let dev_b_dir = sync_dir.join("dev-b");
        fs::create_dir_all(&dev_b_dir).unwrap();
        let target_uuid = generate_uuid_v7();
        let tomb = SyncOp::Tombstone {
            op_id: generate_uuid_v7(),
            device_id: "dev-b".into(),
            ts: 1_800_000_010,
            namespace: "default".into(),
            target_uuid: target_uuid.clone(),
            status: "deleted".into(),
        };
        let mut partial_buf = serde_json::to_string(&tomb).unwrap();
        partial_buf.push('\n');
        // Append a half-written JSON line (simulating iCloud mid-transfer) without trailing newline!
        let ins2_uuid = generate_uuid_v7();
        let ins2 = SyncOp::Insert {
            op_id: generate_uuid_v7(),
            device_id: "dev-b".into(),
            ts: 1_800_000_020,
            namespace: "default".into(),
            uuid: ins2_uuid.clone(),
            domain_id: None,
            memory_kind: None,
            subject: None,
            detail_content: "Arrived after cloud sync finished flushing.".into(),
            summary_content: "Partial line resume.".into(),
            keywords: vec!["CloudSync".into()],
            source_id: None,
            event_time: None,
        };
        let ins2_json = serde_json::to_string(&ins2).unwrap();
        let split_at = ins2_json.len() / 2;
        partial_buf.push_str(&ins2_json[..split_at]);
        fs::write(dev_b_dir.join("ops-000001.jsonl"), &partial_buf).unwrap();

        // Also ignore hidden iCloud placeholder files
        fs::write(dev_b_dir.join(".ops-000002.jsonl.icloud"), "placeholder").unwrap();

        let cfg_c = HaroConfig {
            sync_dir: Some(sync_dir.to_string_lossy().to_string()),
            device_id: Some("dev-c".to_string()),
            ..Default::default()
        };
        let eng_c = HaroEngine::open(&db_c, cfg_c, mock.clone(), mock.clone()).unwrap();

        // Tombstone buffered, partial line ignored for now
        assert_eq!(eng_c.stats().unwrap().active_memories, 0);

        // Now Device A's delayed Insert for `target_uuid` arrives -> MUST stay tombstoned (never active!)
        let dev_a_dir = sync_dir.join("dev-a");
        fs::create_dir_all(&dev_a_dir).unwrap();
        let delayed_ins = SyncOp::Insert {
            op_id: generate_uuid_v7(),
            device_id: "dev-a".into(),
            ts: 1_800_000_005,
            namespace: "default".into(),
            uuid: target_uuid,
            domain_id: None,
            memory_kind: None,
            subject: None,
            detail_content: "Deleted before arrival.".into(),
            summary_content: "Deleted.".into(),
            keywords: vec!["GhostKeyword".into()],
            source_id: None,
            event_time: None,
        };
        fs::write(
            dev_a_dir.join("ops-000001.jsonl"),
            format!("{}\n", serde_json::to_string(&delayed_ins).unwrap()),
        )
        .unwrap();

        // And Device B's partial line completes!
        let mut f = OpenOptions::new()
            .append(true)
            .open(dev_b_dir.join("ops-000001.jsonl"))
            .unwrap();
        writeln!(f, "{}", &ins2_json[split_at..]).unwrap();

        let rep = eng_c.sync().unwrap();
        assert_eq!(rep.applied_inserts, 2);
        let st = eng_c.stats().unwrap();
        // Only `ins2` is active; `delayed_ins` arrived tombstoned and did NOT pollute active keywords!
        assert_eq!(st.active_memories, 1);
        assert_eq!(st.tombstoned_memories, 1);
        assert_eq!(st.total_keywords, 1);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn multi_namespace_shared_db_and_sync_dir_keep_independent_cursors_and_timestamps() {
        let root = temp_dir("multi_ns");
        let sync_dir = root.join("oplog");
        let db_shared = root.join("shared.db");
        let mock: Arc<dyn LlmBackend> = Arc::new(NoopBackend);

        // Remote device wrote ops for TWO namespaces ("default" and "work") into the same oplog file
        let dev_remote = sync_dir.join("remote-mac");
        fs::create_dir_all(&dev_remote).unwrap();
        let op_default = SyncOp::Insert {
            op_id: generate_uuid_v7(),
            device_id: "remote-mac".into(),
            ts: 1_700_000_111,
            namespace: "default".into(),
            uuid: generate_uuid_v7(),
            domain_id: None,
            memory_kind: None,
            subject: None,
            detail_content: "Personal note from remote.".into(),
            summary_content: "Personal note.".into(),
            keywords: vec!["personal".into()],
            source_id: None,
            event_time: None,
        };
        let op_work = SyncOp::Insert {
            op_id: generate_uuid_v7(),
            device_id: "remote-mac".into(),
            ts: 1_700_000_222,
            namespace: "work".into(),
            uuid: generate_uuid_v7(),
            domain_id: None,
            memory_kind: None,
            subject: None,
            detail_content: "Work note from remote.".into(),
            summary_content: "Work note.".into(),
            keywords: vec!["work".into()],
            source_id: None,
            event_time: None,
        };
        let payload = format!(
            "{}\n{}\n",
            serde_json::to_string(&op_default).unwrap(),
            serde_json::to_string(&op_work).unwrap()
        );
        fs::write(dev_remote.join("ops-000001.jsonl"), payload).unwrap();

        // First open namespace "default" on `db_shared` -> advances cursor ONLY for "default"
        let eng_default = HaroEngine::open(
            &db_shared,
            HaroConfig {
                namespace: "default".into(),
                sync_dir: Some(sync_dir.to_string_lossy().to_string()),
                device_id: Some("local-mac".into()),
                ..Default::default()
            },
            mock.clone(),
            mock.clone(),
        )
        .unwrap();
        assert_eq!(eng_default.stats().unwrap().active_memories, 1);
        assert_eq!(eng_default.get_memory(1).unwrap().created_at, 1_700_000_111);

        // Then open namespace "work" on the EXACT SAME `db_shared` -> must STILL see its op!
        let eng_work = HaroEngine::open(
            &db_shared,
            HaroConfig {
                namespace: "work".into(),
                sync_dir: Some(sync_dir.to_string_lossy().to_string()),
                device_id: Some("local-mac".into()),
                ..Default::default()
            },
            mock.clone(),
            mock.clone(),
        )
        .unwrap();
        assert_eq!(eng_work.stats().unwrap().active_memories, 1);
        assert_eq!(eng_work.get_memory(2).unwrap().created_at, 1_700_000_222);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn profile_memory_syncs_with_kind_and_subject_and_legacy_oplog_defaults_to_episodic() {
        let root = temp_dir("profile_sync");
        let sync_dir = root.join("oplog");
        let db_a = root.join("a.db");
        let db_b = root.join("b.db");
        let mock: Arc<dyn LlmBackend> = Arc::new(NoopBackend);

        let cfg_a = HaroConfig {
            sync_dir: Some(sync_dir.to_string_lossy().to_string()),
            device_id: Some("dev-a".to_string()),
            ..Default::default()
        };
        let cfg_b = HaroConfig {
            sync_dir: Some(sync_dir.to_string_lossy().to_string()),
            device_id: Some("dev-b".to_string()),
            ..Default::default()
        };

        let eng_a = HaroEngine::open(&db_a, cfg_a, mock.clone(), mock.clone()).unwrap();
        // Device A writes a Profile with first-person alias "me" -> canonicalized to "user"
        let p_user = eng_a
            .remember_structured_typed(
                MemoryKind::Profile,
                Some("me"),
                "User prefers concise Rust code without unsafe.",
                "Prefers concise safe Rust.",
                &["Rust".into(), "unsafe".into()],
                Some("sess_a"),
                Some("2026-12-19"),
            )
            .unwrap();
        assert_eq!(p_user.memory.memory_kind, MemoryKind::Profile);
        assert_eq!(p_user.memory.subject.as_deref(), Some("user"));

        // Also write a raw legacy v0.3 JSONL op (no memory_kind / subject keys) AND a raw unnormalized
        // remote profile op (`memory_kind: "profile"`, `subject: "我"`) to exercise apply_remote_insert normalization!
        let legacy_dir = sync_dir.join("dev-legacy");
        fs::create_dir_all(&legacy_dir).unwrap();
        let legacy_json = serde_json::json!({
            "op": "insert",
            "op_id": generate_uuid_v7(),
            "device_id": "dev-legacy",
            "ts": 1_750_000_000,
            "namespace": "default",
            "uuid": generate_uuid_v7(),
            "detail_content": "Legacy v0.3 episodic record.",
            "summary_content": "Legacy episodic record.",
            "keywords": ["legacy"]
        });
        let raw_profile_json = serde_json::json!({
            "op": "insert",
            "op_id": generate_uuid_v7(),
            "device_id": "dev-legacy",
            "ts": 1_750_000_001,
            "namespace": "default",
            "uuid": generate_uuid_v7(),
            "memory_kind": "profile",
            "subject": "我",
            "detail_content": "Remote unnormalized CJK first-person profile.",
            "summary_content": "Remote unnormalized profile.",
            "keywords": ["remote_prof"]
        });
        fs::write(
            legacy_dir.join("ops-000001.jsonl"),
            format!("{legacy_json}\n{raw_profile_json}\n"),
        )
        .unwrap();

        // Device B pulls Device A's Profile op, the raw unnormalized remote Profile op, AND the legacy v0.3 op
        let eng_b = HaroEngine::open(&db_b, cfg_b, mock.clone(), mock.clone()).unwrap();
        let st_b = eng_b.stats().unwrap();
        assert_eq!(st_b.active_memories, 3);
        assert_eq!(st_b.profile_memories, 2);
        assert_eq!(st_b.profile_blocks_active, 1);
        assert_eq!(st_b.summary_blocks_active, 1);

        let all_b = eng_b.list_memories(10, 0).unwrap();
        let synced_profs: Vec<_> = all_b
            .iter()
            .filter(|m| m.memory_kind == MemoryKind::Profile)
            .collect();
        assert_eq!(synced_profs.len(), 2);
        assert!(
            synced_profs.iter().all(|m| m.subject.as_deref() == Some("user")),
            "apply_remote_insert must canonicalize raw remote alias `我` to `user`"
        );
        let synced_leg = all_b
            .iter()
            .find(|m| m.memory_kind == MemoryKind::Episodic)
            .expect("legacy op must default to Episodic");
        assert_eq!(synced_leg.subject, None);

        let _ = fs::remove_dir_all(&root);
    }
}
