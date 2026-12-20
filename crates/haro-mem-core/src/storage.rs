use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

static BACKUP_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};

fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Cross-platform user home directory lookup (`HOME` on Unix/Git Bash, `USERPROFILE` or
/// `HOMEDRIVE`+`HOMEPATH` on Windows).
pub fn user_home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("USERPROFILE")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        })
        .or_else(|| {
            let drive = std::env::var_os("HOMEDRIVE").filter(|v| !v.is_empty())?;
            let path = std::env::var_os("HOMEPATH").filter(|v| !v.is_empty())?;
            let mut full = drive;
            full.push(path);
            Some(PathBuf::from(full))
        })
}

/// Cross-platform `~` path expansion supporting both `/` and `\` separators and emitting native
/// path components (e.g. `"~/.haro/memory.db"` -> `C:\Users\Alice\.haro\memory.db` on Windows).
pub fn expand_tilde_with_home(raw: &str, home: Option<&Path>) -> PathBuf {
    if raw == "~" {
        if let Some(h) = home {
            return h.to_path_buf();
        }
    }
    if let Some(rest) = raw
        .strip_prefix("~/")
        .or_else(|| raw.strip_prefix("~\\"))
    {
        if let Some(h) = home {
            let mut out = h.to_path_buf();
            for seg in rest.split(['/', '\\']).filter(|s| !s.is_empty()) {
                out.push(seg);
            }
            return out;
        }
    }
    PathBuf::from(raw)
}

/// Expand leading `~` in any path using the current user's home directory.
/// Paths that do not start with `~` are returned untouched (preserving non-UTF-8 Unix paths).
pub fn expand_user_path(path: &Path) -> PathBuf {
    let Some(raw) = path.to_str() else {
        return path.to_path_buf();
    };
    if raw != "~" && !raw.starts_with("~/") && !raw.starts_with("~\\") {
        return path.to_path_buf();
    }
    let home = user_home_dir();
    expand_tilde_with_home(raw, home.as_deref())
}

use crate::calendar::{format_iso_date, parse_event_time_key};
use crate::error::{HaroError, Result};
use crate::sync::{deterministic_legacy_uuid, generate_uuid_v7};
use crate::tokenizer::estimate_tokens;
use crate::types::{
    normalize_subject, BlockKind, BlockMetadata, BlockStatus, BlockTokenLimits, CompactionReport,
    EngineStats, KeywordEntry, MemoryKind, MemoryRecord, MemoryStatus, PreparedMemory,
    SealedBlockManifest, StorageTier,
};

/// Single-file embedded SQLite store implementing the three-layer memory model:
/// 1. Detail layer (`memories.detail_content`)
/// 2. Summary layer (`memories.summary_content` partitioned into sealed/active blocks)
/// 3. Keyword index layer (`keywords` strictly append-only `seq_no` + `memory_keywords` inverted index)
///
/// Plus sliding-window hit-rate tracking (`query_events`, `block_hits`) and distillation feedback logs.
pub struct MemoryStore {
    conn: Mutex<Connection>,
    db_path: Option<PathBuf>,
}

/// A single staged memory insert inside an atomic window consolidation batch.
pub struct StagedWindowWrite<'a> {
    pub item: &'a PreparedMemory,
    pub source_id: Option<&'a str>,
    pub event_time: Option<&'a str>,
    pub supersede_ids: &'a [i64],
    pub is_redaction: bool,
    /// When `Some`, marks this write as a `MERGE` carrying the unmerged candidate fallback:
    /// if any `supersede_ids` target is no longer active/unclaimed inside `BEGIN IMMEDIATE`,
    /// atomically downgrade `MERGE -> ADD` by inserting `merge_fallback` (with its original
    /// `merge_fallback_event_time`) and zero supersessions so concurrently deleted/redacted/superseded
    /// profiles are never resurrected or misdated.
    pub merge_fallback: Option<&'a PreparedMemory>,
    pub merge_fallback_event_time: Option<&'a str>,
}

/// Result of [`MemoryStore::apply_consolidation_batch_atomic`].
#[derive(Debug, Default)]
pub struct ConsolidationBatchResult {
    /// `(inserted_record, new_keywords_appended, sealed_summary_block_id, is_redaction)`.
    pub inserted: Vec<(MemoryRecord, Vec<String>, Option<i64>, bool)>,
    /// `(memory_id, uuid)` transitioned from `active` -> `superseded`.
    pub superseded: Vec<(i64, String)>,
    /// `(memory_id, uuid)` transitioned from `active` -> `deleted`.
    pub forgotten: Vec<(i64, String)>,
}

impl MemoryStore {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let raw_str = path.as_ref().to_string_lossy();
        let trimmed = raw_str.trim();
        if trimmed.is_empty() || trimmed == ":memory:" {
            return Err(HaroError::Config(
                "db_path must be a non-empty filesystem path (use open_in_memory() for ephemeral DBs)"
                    .to_string(),
            ));
        }
        let expanded = expand_user_path(path.as_ref());
        if let Some(parent) = expanded.parent() {
            if !parent.as_os_str().is_empty() && !parent.exists() {
                std::fs::create_dir_all(parent).map_err(|e| {
                    HaroError::Config(format!(
                        "failed to create db directory {}: {e}",
                        parent.display()
                    ))
                })?;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
                }
            }
        }
        #[cfg(unix)]
        let existed = expanded.exists();
        let conn = Connection::open(&expanded)?;
        #[cfg(unix)]
        if !existed {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&expanded, std::fs::Permissions::from_mode(0o600));
        }
        Self::init_conn(conn, Some(expanded))
    }

    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        Self::init_conn(conn, None)
    }

    fn lock_conn(&self) -> MutexGuard<'_, Connection> {
        self.conn.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn init_conn(mut conn: Connection, db_path: Option<PathBuf>) -> Result<Self> {
        // Set busy_timeout FIRST so enabling WAL mode waits cleanly instead of failing with SQLITE_BUSY!
        conn.execute_batch(
            "
            PRAGMA busy_timeout = 5000;
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;
            PRAGMA foreign_keys = ON;

            CREATE TABLE IF NOT EXISTS blocks (
                block_id         INTEGER PRIMARY KEY AUTOINCREMENT,
                namespace        TEXT NOT NULL,
                kind             TEXT NOT NULL, -- 'keyword' | 'summary'
                status           TEXT NOT NULL, -- 'active' | 'sealed'
                total_tokens     INTEGER NOT NULL DEFAULT 0,
                created_at       INTEGER NOT NULL,
                kv_model_version TEXT NOT NULL,
                kv_tier          TEXT NOT NULL DEFAULT 'host_ram'
            );
            CREATE INDEX IF NOT EXISTS idx_blocks_ns_kind_status
                ON blocks(namespace, kind, status, block_id);

            CREATE TABLE IF NOT EXISTS memories (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                uuid             TEXT,
                namespace        TEXT NOT NULL,
                domain_id        TEXT, -- Reserved MoE-style domain routing key (NULL by default)
                memory_kind      TEXT NOT NULL DEFAULT 'episodic', -- 'episodic' | 'profile'
                subject          TEXT, -- Canonical entity subject ('user', 'John', ...)
                detail_content   TEXT NOT NULL,
                detail_tokens    INTEGER NOT NULL,
                summary_content  TEXT NOT NULL,
                summary_tokens   INTEGER NOT NULL,
                summary_block_id INTEGER NOT NULL,
                source_id        TEXT,
                event_time       TEXT,
                status           TEXT NOT NULL DEFAULT 'active', -- 'active' | 'deleted' | 'superseded'
                access_count     INTEGER NOT NULL DEFAULT 0,
                created_at       INTEGER NOT NULL,
                updated_at       INTEGER NOT NULL,
                FOREIGN KEY(summary_block_id) REFERENCES blocks(block_id)
            );
            CREATE INDEX IF NOT EXISTS idx_memories_ns_status
                ON memories(namespace, status);
            CREATE INDEX IF NOT EXISTS idx_memories_block
                ON memories(summary_block_id, id);

            -- Reserved MoE-style domain routing catalog defining the semantic coverage scope of each `domain_id`.
            CREATE TABLE IF NOT EXISTS domain_routes (
                namespace        TEXT NOT NULL DEFAULT 'default',
                domain_id        TEXT NOT NULL,
                name             TEXT NOT NULL,
                scope_desc       TEXT NOT NULL,
                scope_keywords   TEXT,
                priority         INTEGER NOT NULL DEFAULT 0,
                status           TEXT NOT NULL DEFAULT 'active', -- 'active' | 'archived'
                created_at       INTEGER NOT NULL,
                updated_at       INTEGER NOT NULL,
                PRIMARY KEY(namespace, domain_id)
            );
            CREATE INDEX IF NOT EXISTS idx_domain_routes_ns_status
                ON domain_routes(namespace, status, priority DESC);

            CREATE TABLE IF NOT EXISTS keywords (
                kw_id            INTEGER PRIMARY KEY AUTOINCREMENT,
                namespace        TEXT NOT NULL,
                text             TEXT NOT NULL,
                norm_text        TEXT NOT NULL,
                seq_no           INTEGER NOT NULL,
                block_id         INTEGER NOT NULL,
                active_ref_count INTEGER NOT NULL DEFAULT 1,
                UNIQUE(namespace, norm_text),
                FOREIGN KEY(block_id) REFERENCES blocks(block_id)
            );
            CREATE INDEX IF NOT EXISTS idx_keywords_ns_block_seq
                ON keywords(namespace, block_id, seq_no);

            CREATE TABLE IF NOT EXISTS memory_keywords (
                memory_id        INTEGER NOT NULL,
                kw_id            INTEGER NOT NULL,
                PRIMARY KEY(memory_id, kw_id),
                FOREIGN KEY(memory_id) REFERENCES memories(id) ON DELETE CASCADE,
                FOREIGN KEY(kw_id) REFERENCES keywords(kw_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_mk_kw ON memory_keywords(kw_id);

            CREATE TABLE IF NOT EXISTS query_events (
                query_id         INTEGER PRIMARY KEY AUTOINCREMENT,
                namespace        TEXT NOT NULL,
                created_at       INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_qe_ns ON query_events(namespace, query_id);

            CREATE TABLE IF NOT EXISTS block_hits (
                query_id         INTEGER NOT NULL,
                namespace        TEXT NOT NULL,
                block_id         INTEGER NOT NULL,
                hit_count        INTEGER NOT NULL DEFAULT 1,
                PRIMARY KEY(query_id, block_id)
            );
            CREATE INDEX IF NOT EXISTS idx_bh_ns_block ON block_hits(namespace, block_id, query_id);

            CREATE TABLE IF NOT EXISTS feedback_samples (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                namespace        TEXT NOT NULL,
                query_text       TEXT NOT NULL,
                target_keywords  TEXT NOT NULL,
                memory_id        INTEGER NOT NULL,
                adopted          INTEGER NOT NULL,
                created_at       INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sync_meta (
                key              TEXT PRIMARY KEY,
                value            TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sync_cursors (
                file_rel_path    TEXT PRIMARY KEY,
                byte_offset      INTEGER NOT NULL DEFAULT 0,
                updated_at       INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sync_exported_uuids (
                namespace        TEXT NOT NULL,
                uuid             TEXT NOT NULL,
                PRIMARY KEY(namespace, uuid)
            );

            CREATE TABLE IF NOT EXISTS sync_exported_tombstones (
                namespace        TEXT NOT NULL,
                uuid             TEXT NOT NULL,
                PRIMARY KEY(namespace, uuid)
            );

            CREATE TABLE IF NOT EXISTS sync_pending_tombstones (
                namespace        TEXT NOT NULL,
                target_uuid      TEXT NOT NULL,
                status           TEXT NOT NULL,
                ts               INTEGER NOT NULL,
                PRIMARY KEY(namespace, target_uuid)
            );
            ",
        )?;
        // Forward-compatible migration for existing databases created before source_id / event_time / uuid / domain_id / memory_kind / subject
        for alter_sql in [
            "ALTER TABLE memories ADD COLUMN source_id TEXT",
            "ALTER TABLE memories ADD COLUMN event_time TEXT",
            "ALTER TABLE memories ADD COLUMN uuid TEXT",
            "ALTER TABLE memories ADD COLUMN domain_id TEXT",
            "ALTER TABLE memories ADD COLUMN memory_kind TEXT NOT NULL DEFAULT 'episodic'",
            "ALTER TABLE memories ADD COLUMN subject TEXT",
        ] {
            match conn.execute(alter_sql, []) {
                Ok(_) => {}
                Err(e) if e.to_string().contains("duplicate column name") => {}
                Err(e) => return Err(e.into()),
            }
        }
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memories_source ON memories(namespace, source_id)",
            [],
        )?;
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memories_ns_domain ON memories(namespace, domain_id, status)",
            [],
        )?;
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memories_ns_kind_subj ON memories(namespace, memory_kind, status, LOWER(subject))",
            [],
        )?;

        // Backfill missing UUIDs atomically in an IMMEDIATE transaction so identical pre-sync DB copies
        // on two devices produce identical UUIDs and merge cleanly with zero duplicates!
        {
            let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
            let missing_uuids: Vec<(i64, String, i64, String)> = {
                let mut stmt = tx.prepare(
                    "SELECT id, namespace, created_at, detail_content
                     FROM memories
                     WHERE uuid IS NULL OR uuid = ''",
                )?;
                let rows = stmt
                    .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                rows
            };
            if !missing_uuids.is_empty() {
                let mut seen_ns_uuid: HashSet<(String, String)> = {
                    let mut stmt = tx.prepare(
                        "SELECT namespace, uuid FROM memories WHERE uuid IS NOT NULL AND uuid != ''",
                    )?;
                    let rows = stmt
                        .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?
                        .collect::<std::result::Result<Vec<_>, _>>()?;
                    rows.into_iter().collect()
                };
                for (id, ns, created_at, detail) in missing_uuids {
                    let mut u = deterministic_legacy_uuid(&ns, created_at, &detail);
                    let mut salt = id;
                    while !seen_ns_uuid.insert((ns.clone(), u.clone())) {
                        u = deterministic_legacy_uuid(&ns, created_at.wrapping_add(salt), &detail);
                        salt = salt.wrapping_add(1);
                    }
                    tx.execute(
                        "UPDATE memories SET uuid = ?1 WHERE id = ?2",
                        params![u, id],
                    )?;
                }
            }
            tx.commit()?;
        }

        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_memories_ns_uuid ON memories(namespace, uuid)",
            [],
        )?;
        Ok(Self {
            conn: Mutex::new(conn),
            db_path,
        })
    }

    fn normalize_kw(s: &str) -> String {
        s.trim().to_lowercase()
    }

    fn get_or_create_active_block(
        tx: &rusqlite::Transaction<'_>,
        namespace: &str,
        kind: BlockKind,
        model_version: &str,
    ) -> Result<(i64, usize)> {
        let existing: Option<(i64, i64)> = tx
            .query_row(
                "SELECT block_id, total_tokens FROM blocks
                 WHERE namespace = ?1 AND kind = ?2 AND status = 'active'
                 ORDER BY block_id DESC LIMIT 1",
                params![namespace, kind.as_str()],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;

        if let Some((bid, toks)) = existing {
            return Ok((bid, toks.max(0) as usize));
        }

        let now = unix_now();
        let default_tier = match kind {
            BlockKind::Keyword | BlockKind::Profile => StorageTier::Vram,
            BlockKind::Summary => StorageTier::HostRam,
        };
        tx.execute(
            "INSERT INTO blocks(namespace, kind, status, total_tokens, created_at, kv_model_version, kv_tier)
             VALUES(?1, ?2, 'active', 0, ?3, ?4, ?5)",
            params![
                namespace,
                kind.as_str(),
                now,
                model_version,
                default_tier.as_str()
            ],
        )?;
        Ok((tx.last_insert_rowid(), 0))
    }

    /// Insert a new three-layer memory record with:
    /// - Strictly append-only keyword prefix updates (new keywords appended to tail `seq_no`)
    /// - Auto-sealing of keyword blocks when exceeding `keyword_block_token_limit`
    /// - Append-only summary insertion into active tail block, auto-sealing when >= `summary_block_token_limit`
    #[allow(clippy::too_many_arguments)]
    pub fn insert_memory(
        &self,
        namespace: &str,
        model_version: &str,
        detail_content: &str,
        summary_content: &str,
        keywords: &[String],
        source_id: Option<&str>,
        event_time: Option<&str>,
        keyword_block_token_limit: usize,
        summary_block_token_limit: usize,
    ) -> Result<(MemoryRecord, Vec<String>, Option<i64>)> {
        let limits = BlockTokenLimits {
            keyword: keyword_block_token_limit,
            summary: summary_block_token_limit,
            profile: summary_block_token_limit.clamp(16, 4_096),
        };
        self.insert_memory_typed(
            namespace,
            model_version,
            MemoryKind::Episodic,
            None,
            detail_content,
            summary_content,
            keywords,
            source_id,
            event_time,
            limits,
        )
    }

    /// Insert a typed (`Episodic` or `Profile`) three-layer memory record using explicit `BlockTokenLimits`.
    #[allow(clippy::too_many_arguments)]
    pub fn insert_memory_typed(
        &self,
        namespace: &str,
        model_version: &str,
        memory_kind: MemoryKind,
        subject: Option<&str>,
        detail_content: &str,
        summary_content: &str,
        keywords: &[String],
        source_id: Option<&str>,
        event_time: Option<&str>,
        limits: BlockTokenLimits,
    ) -> Result<(MemoryRecord, Vec<String>, Option<i64>)> {
        let uuid = generate_uuid_v7();
        let mut conn = self.lock_conn();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let out = Self::insert_memory_in_tx(
            &tx,
            namespace,
            model_version,
            &uuid,
            None,
            memory_kind,
            subject,
            detail_content,
            summary_content,
            keywords,
            source_id,
            event_time,
            MemoryStatus::Active,
            None,
            limits,
        )?;
        tx.commit()?;
        Ok(out)
    }

    fn block_line_tokens(
        kind: MemoryKind,
        summary_tokens: usize,
        subject: Option<&str>,
        event_time: Option<&str>,
    ) -> usize {
        match kind {
            MemoryKind::Episodic => summary_tokens + 8,
            MemoryKind::Profile => {
                let subj_toks = subject.map(estimate_tokens).unwrap_or(1);
                let ts_toks = event_time.map(estimate_tokens).unwrap_or(1);
                summary_tokens + (subj_toks + ts_toks + 8).max(16)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_memory_in_tx(
        tx: &rusqlite::Transaction<'_>,
        namespace: &str,
        model_version: &str,
        uuid: &str,
        domain_id: Option<&str>,
        memory_kind: MemoryKind,
        subject: Option<&str>,
        detail_content: &str,
        summary_content: &str,
        keywords: &[String],
        source_id: Option<&str>,
        event_time: Option<&str>,
        initial_status: MemoryStatus,
        created_at_override: Option<i64>,
        limits: BlockTokenLimits,
    ) -> Result<(MemoryRecord, Vec<String>, Option<i64>)> {
        let now = unix_now();
        let max_ts = now.saturating_add(86_400);
        let created_ts = created_at_override
            .filter(|&t| t > 0)
            .map(|t| t.min(max_ts))
            .unwrap_or(now);
        let norm_subject = normalize_subject(memory_kind, subject);

        let detail_tokens = estimate_tokens(detail_content);
        let summary_tokens = estimate_tokens(summary_content);

        let (block_kind, block_limit, sealed_tier) = match memory_kind {
            MemoryKind::Episodic => (BlockKind::Summary, limits.summary.max(16), StorageTier::Disk),
            MemoryKind::Profile => (
                BlockKind::Profile,
                limits.profile.max(16),
                StorageTier::HostRam,
            ),
        };

        // 1. Allocate/append to active summary/profile block (seal if adding exceeds limit and block non-empty)
        let (mut summary_block_id, mut summary_block_tokens) =
            Self::get_or_create_active_block(tx, namespace, block_kind, model_version)?;

        let mut sealed_summary_block_id = None;
        let entry_summary_tokens = Self::block_line_tokens(
            memory_kind,
            summary_tokens,
            norm_subject.as_deref(),
            event_time,
        );

        if summary_block_tokens > 0 && summary_block_tokens + entry_summary_tokens > block_limit {
            tx.execute(
                "UPDATE blocks SET status = 'sealed', kv_tier = ?1 WHERE block_id = ?2",
                params![sealed_tier.as_str(), summary_block_id],
            )?;
            sealed_summary_block_id = Some(summary_block_id);
            let (new_bid, _) =
                Self::get_or_create_active_block(tx, namespace, block_kind, model_version)?;
            summary_block_id = new_bid;
            summary_block_tokens = 0;
        }

        // Insert memory record
        tx.execute(
            "INSERT INTO memories(
                uuid, namespace, domain_id, memory_kind, subject,
                detail_content, detail_tokens,
                summary_content, summary_tokens, summary_block_id,
                source_id, event_time,
                status, access_count, created_at, updated_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, 0, ?14, ?15)",
            params![
                uuid,
                namespace,
                domain_id,
                memory_kind.as_str(),
                norm_subject.as_deref(),
                detail_content,
                detail_tokens as i64,
                summary_content,
                summary_tokens as i64,
                summary_block_id,
                source_id,
                event_time,
                initial_status.as_str(),
                created_ts,
                now
            ],
        )?;
        let memory_id = tx.last_insert_rowid();

        let new_summary_total = summary_block_tokens + entry_summary_tokens;
        tx.execute(
            "UPDATE blocks SET total_tokens = ?1 WHERE block_id = ?2",
            params![new_summary_total as i64, summary_block_id],
        )?;
        if new_summary_total >= block_limit {
            tx.execute(
                "UPDATE blocks SET status = 'sealed', kv_tier = ?1 WHERE block_id = ?2",
                params![sealed_tier.as_str(), summary_block_id],
            )?;
            sealed_summary_block_id = Some(summary_block_id);
        }

        // 2. Append-only keywords & inverted index (only for active inserts; tombstoned arrivals don't pollute prefixes)
        let mut clean_keywords = Vec::new();
        let mut seen_norm = HashSet::new();
        for raw_kw in keywords {
            let trimmed = raw_kw.trim();
            if trimmed.is_empty() {
                continue;
            }
            let norm = Self::normalize_kw(trimmed);
            if seen_norm.insert(norm) {
                clean_keywords.push(trimmed.to_string());
            }
        }

        let mut new_keywords_appended = Vec::new();
        if initial_status == MemoryStatus::Active {
            let mut max_seq: i64 = tx.query_row(
                "SELECT COALESCE(MAX(seq_no), 0) FROM keywords WHERE namespace = ?1",
                params![namespace],
                |r| r.get(0),
            )?;

            for kw_text in &clean_keywords {
                let norm = Self::normalize_kw(kw_text);
                let existing_kw: Option<i64> = tx
                    .query_row(
                        "SELECT kw_id FROM keywords WHERE namespace = ?1 AND norm_text = ?2",
                        params![namespace, norm],
                        |r| r.get(0),
                    )
                    .optional()?;

                let kw_id = if let Some(id) = existing_kw {
                    tx.execute(
                        "UPDATE keywords SET active_ref_count = active_ref_count + 1 WHERE kw_id = ?1",
                        params![id],
                    )?;
                    id
                } else {
                    // Strictly append to active keyword block tail
                    let (mut kw_block_id, mut kw_block_tokens) = Self::get_or_create_active_block(
                        tx,
                        namespace,
                        BlockKind::Keyword,
                        model_version,
                    )?;
                    let kw_toks = estimate_tokens(kw_text) + 4;
                    if kw_block_tokens > 0 && kw_block_tokens + kw_toks > limits.keyword.max(16) {
                        tx.execute(
                            "UPDATE blocks SET status = 'sealed', kv_tier = 'host_ram' WHERE block_id = ?1",
                            params![kw_block_id],
                        )?;
                        let (new_bid, _) = Self::get_or_create_active_block(
                            tx,
                            namespace,
                            BlockKind::Keyword,
                            model_version,
                        )?;
                        kw_block_id = new_bid;
                        kw_block_tokens = 0;
                    }

                    max_seq += 1;
                    tx.execute(
                        "INSERT INTO keywords(namespace, text, norm_text, seq_no, block_id, active_ref_count)
                         VALUES(?1, ?2, ?3, ?4, ?5, 1)",
                        params![namespace, kw_text, norm, max_seq, kw_block_id],
                    )?;
                    let new_kw_id = tx.last_insert_rowid();
                    tx.execute(
                        "UPDATE blocks SET total_tokens = ?1 WHERE block_id = ?2",
                        params![(kw_block_tokens + kw_toks) as i64, kw_block_id],
                    )?;
                    new_keywords_appended.push(kw_text.clone());
                    new_kw_id
                };

                tx.execute(
                    "INSERT OR IGNORE INTO memory_keywords(memory_id, kw_id) VALUES(?1, ?2)",
                    params![memory_id, kw_id],
                )?;
            }
        }

        let record = MemoryRecord {
            id: memory_id,
            uuid: uuid.to_string(),
            namespace: namespace.to_string(),
            memory_kind,
            subject: norm_subject,
            detail_content: detail_content.to_string(),
            detail_tokens,
            summary_content: summary_content.to_string(),
            summary_tokens,
            keywords: clean_keywords,
            summary_block_id,
            source_id: source_id.map(|s| s.to_string()),
            event_time: event_time.map(|s| s.to_string()),
            status: initial_status,
            access_count: 0,
            created_at: created_ts,
            updated_at: now,
        };

        Ok((record, new_keywords_appended, sealed_summary_block_id))
    }

    /// Tombstone a memory (`deleted` or `superseded`) without mutating any sealed prefix block.
    pub fn tombstone_memory(
        &self,
        namespace: &str,
        memory_id: i64,
        new_status: MemoryStatus,
    ) -> Result<bool> {
        Ok(self
            .tombstone_memory_returning_uuid(namespace, memory_id, new_status)?
            .is_some())
    }

    /// Tombstone a memory (`deleted` or `superseded`) and return its global `uuid` if it transitioned
    /// from `active` -> tombstoned (used for emitting Op-Log tombstones).
    pub fn tombstone_memory_returning_uuid(
        &self,
        namespace: &str,
        memory_id: i64,
        new_status: MemoryStatus,
    ) -> Result<Option<String>> {
        if new_status == MemoryStatus::Active {
            return Err(HaroError::Config(
                "cannot tombstone a memory with status=Active".to_string(),
            ));
        }
        let mut conn = self.lock_conn();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now = unix_now();

        let existing_uuid: Option<String> = tx
            .query_row(
                "SELECT uuid FROM memories WHERE id = ?1 AND namespace = ?2 AND status = 'active'",
                params![memory_id, namespace],
                |r| r.get(0),
            )
            .optional()?;

        let Some(uuid) = existing_uuid else {
            return Ok(None);
        };

        let affected = tx.execute(
            "UPDATE memories SET status = ?1, updated_at = ?2
             WHERE id = ?3 AND namespace = ?4 AND status = 'active'",
            params![new_status.as_str(), now, memory_id, namespace],
        )?;

        if affected > 0 {
            // Decrement active_ref_count for associated keywords (keep in prefix until idle compaction!)
            tx.execute(
                "UPDATE keywords
                 SET active_ref_count = MAX(0, active_ref_count - 1)
                 WHERE kw_id IN (SELECT kw_id FROM memory_keywords WHERE memory_id = ?1)",
                params![memory_id],
            )?;
        }
        tx.commit()?;
        Ok(if affected > 0 { Some(uuid) } else { None })
    }

    /// Atomically supersede `old_memory_id` and insert all replacement memories inside a SINGLE
    /// SQLite `BEGIN IMMEDIATE` transaction (all-or-nothing: never leaves an orphaned deletion if
    /// insert fails, and never holds a write lock across async LLM network I/O).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn replace_memory_atomic(
        &self,
        namespace: &str,
        model_version: &str,
        old_memory_id: i64,
        replacements: &[PreparedMemory],
        source_id: Option<&str>,
        event_time: Option<&str>,
        limits: BlockTokenLimits,
    ) -> Result<(String, Vec<(MemoryRecord, Vec<String>, Option<i64>)>)> {
        if replacements.is_empty() {
            return Err(HaroError::Config(
                "replace_memory_atomic requires at least one replacement memory".to_string(),
            ));
        }
        let mut conn = self.lock_conn();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now = unix_now();

        let existing_uuid: Option<String> = tx
            .query_row(
                "SELECT uuid FROM memories WHERE id = ?1 AND namespace = ?2 AND status = 'active'",
                params![old_memory_id, namespace],
                |r| r.get(0),
            )
            .optional()?;
        let Some(old_uuid) = existing_uuid else {
            return Err(HaroError::NotFound(format!("memory_id={old_memory_id}")));
        };

        tx.execute(
            "UPDATE memories SET status = 'superseded', updated_at = ?1
             WHERE id = ?2 AND namespace = ?3 AND status = 'active'",
            params![now, old_memory_id, namespace],
        )?;
        tx.execute(
            "UPDATE keywords
             SET active_ref_count = MAX(0, active_ref_count - 1)
             WHERE kw_id IN (SELECT kw_id FROM memory_keywords WHERE memory_id = ?1)",
            params![old_memory_id],
        )?;

        let mut inserted = Vec::with_capacity(replacements.len());
        for item in replacements {
            let uuid = generate_uuid_v7();
            let res = Self::insert_memory_in_tx(
                &tx,
                namespace,
                model_version,
                &uuid,
                None,
                item.memory_kind,
                item.subject.as_deref(),
                &item.detail,
                &item.summary,
                &item.keywords,
                source_id,
                event_time,
                MemoryStatus::Active,
                None,
                limits,
            )?;
            inserted.push(res);
        }

        tx.commit()?;
        Ok((old_uuid, inserted))
    }

    /// Atomically supersede one or more active memories AND insert a single replacement memory
    /// inside ONE SQLite `BEGIN IMMEDIATE` transaction (used by write-time conflict resolution).
    /// Prevents partial data loss if the replacement insert fails or the process crashes mid-update.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn supersede_and_insert_memory_atomic(
        &self,
        namespace: &str,
        model_version: &str,
        supersede_ids: &[i64],
        item: &PreparedMemory,
        source_id: Option<&str>,
        event_time: Option<&str>,
        limits: BlockTokenLimits,
    ) -> Result<(Vec<(i64, String)>, MemoryRecord, Vec<String>, Option<i64>)> {
        let mut conn = self.lock_conn();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now = unix_now();

        let mut superseded: Vec<(i64, String)> = Vec::new();
        for &old_id in supersede_ids {
            let row: Option<(String, String)> = tx
                .query_row(
                    "SELECT status, COALESCE(uuid, '') FROM memories WHERE namespace = ?1 AND id = ?2",
                    params![namespace, old_id],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .optional()?;
            if let Some((cur_status, old_uuid)) = row {
                if cur_status == "active" {
                    tx.execute(
                        "UPDATE memories SET status = ?1, updated_at = ?2 WHERE id = ?3",
                        params![MemoryStatus::Superseded.as_str(), now, old_id],
                    )?;
                    tx.execute(
                        "UPDATE keywords
                         SET active_ref_count = MAX(0, active_ref_count - 1)
                         WHERE kw_id IN (SELECT kw_id FROM memory_keywords WHERE memory_id = ?1)",
                        params![old_id],
                    )?;
                    superseded.push((old_id, old_uuid));
                }
            }
        }

        let new_uuid = generate_uuid_v7();
        let (rec, new_kws, sealed_block_id) = Self::insert_memory_in_tx(
            &tx,
            namespace,
            model_version,
            &new_uuid,
            None,
            item.memory_kind,
            item.subject.as_deref(),
            &item.detail,
            &item.summary,
            &item.keywords,
            source_id,
            event_time,
            MemoryStatus::Active,
            None,
            limits,
        )?;

        tx.commit()?;
        Ok((superseded, rec, new_kws, sealed_block_id))
    }

    /// Atomically commit an entire window's consolidation + erasure batch inside ONE SQLite
    /// `BEGIN IMMEDIATE` transaction:
    /// 1) Transitions all unique active `supersede_ids` across `writes` to `superseded`
    /// 2) Transitions all unique active `forget_ids` (not already tombstoned) to `deleted`
    /// 3) Inserts every `StagedWindowWrite` with fresh UUIDv7 and per-write `source_id`/`event_time`
    ///
    /// Short-circuits with zero DB lock when both `writes` and `forget_ids` are empty.
    pub fn apply_consolidation_batch_atomic(
        &self,
        namespace: &str,
        model_version: &str,
        writes: &[StagedWindowWrite<'_>],
        forget_ids: &[i64],
        limits: BlockTokenLimits,
    ) -> Result<ConsolidationBatchResult> {
        if writes.is_empty() && forget_ids.is_empty() {
            return Ok(ConsolidationBatchResult::default());
        }

        let mut conn = self.lock_conn();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now = unix_now();

        let mut tombstoned_in_tx: HashSet<i64> = HashSet::new();
        let mut superseded: Vec<(i64, String)> = Vec::new();
        let mut forgotten: Vec<(i64, String)> = Vec::new();
        let mut allow_insert = vec![true; writes.len()];
        let mut use_merge_fallback = vec![false; writes.len()];

        // 1) Supersede targets across all writes
        // For `is_redaction` and `MERGE` (`merge_fallback.is_some()`) writes, enforce strict
        // TOCTOU protection inside `BEGIN IMMEDIATE`: every target must still be active and
        // unclaimed. On failure:
        // - `is_redaction`: abort insert so concurrently deleted records are never resurrected.
        // - `MERGE`: downgrade atomically to inserting `merge_fallback` with 0 supersessions so
        //   concurrently deleted/redacted PII is never resurrected while the new fact is preserved.
        for (idx, w) in writes.iter().enumerate() {
            if w.is_redaction || w.merge_fallback.is_some() {
                let mut uniq_targets: Vec<i64> = w.supersede_ids.to_vec();
                uniq_targets.sort_unstable();
                uniq_targets.dedup();
                if uniq_targets.is_empty() {
                    if w.is_redaction {
                        allow_insert[idx] = false;
                    } else {
                        use_merge_fallback[idx] = true;
                    }
                    continue;
                }
                let mut verified_targets: Vec<(i64, String)> =
                    Vec::with_capacity(uniq_targets.len());
                let mut all_active = true;
                for &old_id in &uniq_targets {
                    if tombstoned_in_tx.contains(&old_id) {
                        all_active = false;
                        break;
                    }
                    let row: Option<(String, String)> = tx
                        .query_row(
                            "SELECT status, COALESCE(uuid, '') FROM memories WHERE namespace = ?1 AND id = ?2",
                            params![namespace, old_id],
                            |r| Ok((r.get(0)?, r.get(1)?)),
                        )
                        .optional()?;
                    match row {
                        Some((cur_status, old_uuid)) if cur_status == "active" => {
                            verified_targets.push((old_id, old_uuid));
                        }
                        _ => {
                            all_active = false;
                            break;
                        }
                    }
                }
                if !all_active {
                    if w.is_redaction {
                        allow_insert[idx] = false;
                    } else {
                        use_merge_fallback[idx] = true;
                    }
                    continue;
                }
                for (old_id, old_uuid) in verified_targets {
                    tombstoned_in_tx.insert(old_id);
                    let changed = tx.execute(
                        "UPDATE memories SET status = ?1, updated_at = ?2 WHERE id = ?3 AND namespace = ?4 AND status = 'active'",
                        params![MemoryStatus::Superseded.as_str(), now, old_id, namespace],
                    )?;
                    if changed > 0 {
                        tx.execute(
                            "UPDATE keywords
                             SET active_ref_count = MAX(0, active_ref_count - 1)
                             WHERE kw_id IN (SELECT kw_id FROM memory_keywords WHERE memory_id = ?1)",
                            params![old_id],
                        )?;
                        superseded.push((old_id, old_uuid));
                    }
                }
                continue;
            }

            for &old_id in w.supersede_ids {
                if !tombstoned_in_tx.insert(old_id) {
                    continue;
                }
                let row: Option<(String, String)> = tx
                    .query_row(
                        "SELECT status, COALESCE(uuid, '') FROM memories WHERE namespace = ?1 AND id = ?2",
                        params![namespace, old_id],
                        |r| Ok((r.get(0)?, r.get(1)?)),
                    )
                    .optional()?;
                if let Some((cur_status, old_uuid)) = row {
                    if cur_status == "active" {
                        let changed = tx.execute(
                            "UPDATE memories SET status = ?1, updated_at = ?2 WHERE id = ?3 AND namespace = ?4 AND status = 'active'",
                            params![MemoryStatus::Superseded.as_str(), now, old_id, namespace],
                        )?;
                        if changed > 0 {
                            tx.execute(
                                "UPDATE keywords
                                 SET active_ref_count = MAX(0, active_ref_count - 1)
                                 WHERE kw_id IN (SELECT kw_id FROM memory_keywords WHERE memory_id = ?1)",
                                params![old_id],
                            )?;
                            superseded.push((old_id, old_uuid));
                        }
                    }
                }
            }
        }

        // 2) Delete explicit forget targets (skipping any ID already superseded above)
        for &fid in forget_ids {
            if !tombstoned_in_tx.insert(fid) {
                continue;
            }
            let row: Option<(String, String)> = tx
                .query_row(
                    "SELECT status, COALESCE(uuid, '') FROM memories WHERE namespace = ?1 AND id = ?2",
                    params![namespace, fid],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .optional()?;
            if let Some((cur_status, old_uuid)) = row {
                if cur_status == "active" {
                    let changed = tx.execute(
                        "UPDATE memories SET status = ?1, updated_at = ?2 WHERE id = ?3 AND namespace = ?4 AND status = 'active'",
                        params![MemoryStatus::Deleted.as_str(), now, fid, namespace],
                    )?;
                    if changed > 0 {
                        tx.execute(
                            "UPDATE keywords
                             SET active_ref_count = MAX(0, active_ref_count - 1)
                             WHERE kw_id IN (SELECT kw_id FROM memory_keywords WHERE memory_id = ?1)",
                            params![fid],
                        )?;
                        forgotten.push((fid, old_uuid));
                    }
                }
            }
        }

        // 3) Insert all permitted staged writes
        let mut inserted = Vec::with_capacity(writes.len());
        for (idx, w) in writes.iter().enumerate() {
            if !allow_insert[idx] {
                continue;
            }
            let (effective_item, effective_event_time) = if use_merge_fallback[idx] {
                (
                    w.merge_fallback.unwrap_or(w.item),
                    w.merge_fallback_event_time,
                )
            } else {
                (w.item, w.event_time)
            };
            let new_uuid = generate_uuid_v7();
            let (rec, new_kws, sealed_block_id) = Self::insert_memory_in_tx(
                &tx,
                namespace,
                model_version,
                &new_uuid,
                None,
                effective_item.memory_kind,
                effective_item.subject.as_deref(),
                &effective_item.detail,
                &effective_item.summary,
                &effective_item.keywords,
                w.source_id,
                effective_event_time,
                MemoryStatus::Active,
                None,
                limits,
            )?;
            inserted.push((rec, new_kws, sealed_block_id, w.is_redaction));
        }

        tx.commit()?;
        Ok(ConsolidationBatchResult {
            inserted,
            superseded,
            forgotten,
        })
    }

    /// Lightweight indexed count of active memories in `namespace` (avoids full `stats()`).
    pub fn count_active_memories(&self, namespace: &str) -> Result<usize> {
        let conn = self.lock_conn();
        let cnt: i64 = conn.query_row(
            "SELECT COUNT(*) FROM memories WHERE namespace = ?1 AND status = 'active'",
            params![namespace],
            |r| r.get(0),
        )?;
        Ok(cnt.max(0) as usize)
    }

    /// Top high-frequency active keywords for controlled vocabulary alignment during ingestion.
    pub fn top_reference_keywords(&self, namespace: &str, limit: usize) -> Result<Vec<String>> {
        let conn = self.lock_conn();
        let lim = i64::try_from(limit).unwrap_or(i64::MAX);
        let mut stmt = conn.prepare(
            "SELECT text FROM keywords
             WHERE namespace = ?1 AND active_ref_count > 0
             ORDER BY active_ref_count DESC, seq_no ASC
             LIMIT ?2",
        )?;
        let rows = stmt
            .query_map(params![namespace, lim], |r| r.get(0))?
            .collect::<std::result::Result<Vec<String>, _>>()?;
        Ok(rows)
    }

    /// Fetch all blocks of a given kind (`Keyword` or `Summary`), enriched with recent hit rate H(Bi).
    pub fn list_blocks(
        &self,
        namespace: &str,
        kind: BlockKind,
        hit_rate_window: usize,
        active_cold_start_boost: f32,
    ) -> Result<Vec<BlockMetadata>> {
        let conn = self.lock_conn();
        let win = i64::try_from(hit_rate_window).unwrap_or(i64::MAX);

        // Compute total queries in recent window
        let mut q_stmt = conn.prepare(
            "SELECT query_id FROM query_events
             WHERE namespace = ?1
             ORDER BY query_id DESC LIMIT ?2",
        )?;
        let recent_qids: Vec<i64> = q_stmt
            .query_map(params![namespace, win], |r| r.get(0))?
            .collect::<std::result::Result<Vec<i64>, _>>()?;
        let q_recent = recent_qids.len();
        let min_qid = recent_qids.last().copied().unwrap_or(i64::MAX);

        let mut hit_map: HashMap<i64, i64> = HashMap::new();
        if q_recent > 0 {
            let mut h_stmt = conn.prepare(
                "SELECT block_id, SUM(hit_count) FROM block_hits
                 WHERE namespace = ?1 AND query_id >= ?2
                 GROUP BY block_id",
            )?;
            let h_rows = h_stmt.query_map(params![namespace, min_qid], |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?))
            })?;
            for row in h_rows {
                let (bid, cnt) = row?;
                hit_map.insert(bid, cnt);
            }
        }

        let mut b_stmt = conn.prepare(
            "SELECT block_id, namespace, status, total_tokens, created_at, kv_model_version, kv_tier
             FROM blocks
             WHERE namespace = ?1 AND kind = ?2
             ORDER BY block_id ASC",
        )?;
        let blocks = b_stmt
            .query_map(params![namespace, kind.as_str()], |r| {
                let block_id: i64 = r.get(0)?;
                let status = BlockStatus::from_str(&r.get::<_, String>(2)?);
                let hits = *hit_map.get(&block_id).unwrap_or(&0) as f32;
                let base_rate = if q_recent > 0 {
                    hits / (q_recent as f32)
                } else {
                    0.0
                };
                // Cold-start priority boost for active tail block so newly written memories aren't starved
                let recent_hit_rate = if status == BlockStatus::Active {
                    base_rate.max(active_cold_start_boost)
                } else {
                    base_rate
                };
                Ok(BlockMetadata {
                    block_id,
                    namespace: r.get(1)?,
                    kind,
                    status,
                    total_tokens: r.get::<_, i64>(3)?.max(0) as usize,
                    created_at: r.get(4)?,
                    kv_model_version: r.get(5)?,
                    kv_tier: StorageTier::from_str(&r.get::<_, String>(6)?),
                    recent_hit_rate,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        Ok(blocks)
    }

    /// Fetch ALL keywords in a specific keyword block in strictly ascending `seq_no` order.
    /// Includes logically dead keywords until idle compaction to guarantee 100% prefix stability.
    pub fn keywords_in_block(&self, namespace: &str, block_id: i64) -> Result<Vec<KeywordEntry>> {
        let conn = self.lock_conn();
        let mut stmt = conn.prepare(
            "SELECT kw_id, namespace, text, seq_no, block_id, active_ref_count
             FROM keywords
             WHERE namespace = ?1 AND block_id = ?2
             ORDER BY seq_no ASC",
        )?;
        let rows = stmt
            .query_map(params![namespace, block_id], |r| {
                Ok(KeywordEntry {
                    kw_id: r.get(0)?,
                    namespace: r.get(1)?,
                    text: r.get(2)?,
                    seq_no: r.get(3)?,
                    block_id: r.get(4)?,
                    active_ref_count: r.get(5)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Fetch ALL summary entries in a specific summary block in strictly ascending insertion order (`id ASC`).
    /// Includes tombstoned rows until idle compaction so sealed block prefix KV caches remain 100% immutable!
    pub fn summaries_in_block(&self, namespace: &str, block_id: i64) -> Result<Vec<(i64, String)>> {
        let conn = self.lock_conn();
        let mut stmt = conn.prepare(
            "SELECT id, summary_content FROM memories
             WHERE namespace = ?1 AND summary_block_id = ?2
             ORDER BY id ASC",
        )?;
        let rows = stmt
            .query_map(params![namespace, block_id], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Fetch ALL profile entries in a specific `BlockKind::Profile` block in strictly ascending
    /// insertion order (`id ASC`), WITHOUT filtering `status = 'active'` so the Profile prefix KV
    /// cache remains 100% byte-identical across updates/tombstones (filtered post-LLM via SQLite).
    #[allow(clippy::type_complexity)]
    pub fn profiles_in_block(
        &self,
        namespace: &str,
        block_id: i64,
    ) -> Result<Vec<(i64, Option<String>, Option<String>, String)>> {
        let conn = self.lock_conn();
        let mut stmt = conn.prepare(
            "SELECT id, subject, event_time, summary_content FROM memories
             WHERE namespace = ?1 AND summary_block_id = ?2
             ORDER BY id ASC",
        )?;
        let rows = stmt
            .query_map(params![namespace, block_id], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Fetch active `MemoryKind::Profile` rows for one canonical subject (newest first, for conflict resolution).
    pub fn fetch_active_profiles_by_subject(
        &self,
        namespace: &str,
        subject: &str,
        limit: usize,
    ) -> Result<Vec<MemoryRecord>> {
        // Match SQLite's built-in ASCII-only `LOWER(subject)` expression index so non-ASCII
        // capitalized proper nouns (e.g. "Élodie", "Özgür", "Иван") never mismatch.
        let subj_lower = subject.trim().to_ascii_lowercase();
        if subj_lower.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let conn = self.lock_conn();
        let lim = i64::try_from(limit).unwrap_or(i64::MAX);
        let ids: Vec<i64> = {
            let mut stmt = conn.prepare(
                "SELECT id FROM memories
                 WHERE namespace = ?1 AND memory_kind = 'profile' AND status = 'active'
                   AND LOWER(subject) = ?2
                 ORDER BY updated_at DESC, id DESC
                 LIMIT ?3",
            )?;
            let rows = stmt
                .query_map(params![namespace, subj_lower, lim], |r| r.get(0))?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            rows
        };
        let mut out = Vec::with_capacity(ids.len());
        for mid in ids {
            if let Some(rec) = Self::fetch_active_memory_inner(&conn, namespace, mid)? {
                out.push(rec);
            }
        }
        Ok(out)
    }

    /// Zero-LLM SQL Entity-Subject Profile Join: fetch up to `limit` active `Profile` rows whose
    /// `LOWER(subject)` matches any of `subjects_lower` (ordered `updated_at DESC, id DESC`).
    pub fn fetch_active_profiles_by_subjects(
        &self,
        namespace: &str,
        subjects_lower: &[String],
        limit: usize,
    ) -> Result<Vec<MemoryRecord>> {
        if subjects_lower.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let mut clean: Vec<String> = Vec::new();
        let mut seen = HashSet::new();
        for s in subjects_lower {
            let low = s.trim().to_ascii_lowercase();
            if !low.is_empty() && seen.insert(low.clone()) {
                clean.push(low);
            }
        }
        if clean.is_empty() {
            return Ok(Vec::new());
        }
        let conn = self.lock_conn();
        let mut id_ts: Vec<(i64, i64)> = Vec::new();
        let mut seen_ids = HashSet::new();
        let mut stmt = conn.prepare(
            "SELECT id, updated_at FROM memories
             WHERE namespace = ?1 AND memory_kind = 'profile' AND status = 'active'
               AND LOWER(subject) = ?2
             ORDER BY updated_at DESC, id DESC
             LIMIT ?3",
        )?;
        let per_lim = i64::try_from(limit).unwrap_or(i64::MAX);
        for subj in &clean {
            let rows = stmt.query_map(params![namespace, subj, per_lim], |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?))
            })?;
            for r in rows {
                let (mid, upd) = r?;
                if seen_ids.insert(mid) {
                    id_ts.push((mid, upd));
                }
            }
        }
        id_ts.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.0.cmp(&a.0)));
        id_ts.truncate(limit);

        let mut out = Vec::with_capacity(id_ts.len());
        for (mid, _) in id_ts {
            if let Some(rec) = Self::fetch_active_memory_inner(&conn, namespace, mid)? {
                out.push(rec);
            }
        }
        Ok(out)
    }

    /// Lookup active `MemoryKind::Profile` rows matching any of `kw_texts` (returns `(rec, total_overlap, non_subject_overlap)`).
    /// Used by Episodic -> Profile cross-stream conflict detection so entity-name-only collisions
    /// never trigger unnecessary conflict LLM calls.
    pub fn lookup_active_profiles_by_keywords(
        &self,
        namespace: &str,
        kw_texts: &[String],
    ) -> Result<Vec<(MemoryRecord, usize, usize)>> {
        if kw_texts.is_empty() {
            return Ok(Vec::new());
        }
        let conn = self.lock_conn();
        let mut kw_id_to_norm: HashMap<i64, String> = HashMap::new();
        for text in kw_texts {
            let norm = Self::normalize_kw(text);
            if norm.is_empty() {
                continue;
            }
            if let Some(kid) = conn
                .query_row(
                    "SELECT kw_id FROM keywords WHERE namespace = ?1 AND norm_text = ?2",
                    params![namespace, norm],
                    |r| r.get::<_, i64>(0),
                )
                .optional()?
            {
                kw_id_to_norm.insert(kid, norm);
            }
        }
        if kw_id_to_norm.is_empty() {
            return Ok(Vec::new());
        }

        let mut mem_matched_norms: HashMap<i64, Vec<String>> = HashMap::new();
        let mut stmt = conn.prepare(
            "SELECT m.id FROM memories m
             INNER JOIN memory_keywords mk ON m.id = mk.memory_id
             WHERE m.namespace = ?1 AND m.status = 'active'
               AND m.memory_kind = 'profile' AND mk.kw_id = ?2",
        )?;
        for (kid, norm) in &kw_id_to_norm {
            let ids = stmt.query_map(params![namespace, kid], |r| r.get::<_, i64>(0))?;
            for id_res in ids {
                mem_matched_norms
                    .entry(id_res?)
                    .or_default()
                    .push(norm.clone());
            }
        }

        let mut out = Vec::with_capacity(mem_matched_norms.len());
        for (mid, matched_norms) in mem_matched_norms {
            if let Some(rec) = Self::fetch_active_memory_inner(&conn, namespace, mid)? {
                let subj_norm = rec
                    .subject
                    .as_deref()
                    .map(Self::normalize_kw)
                    .unwrap_or_default();
                let total_ov = matched_norms.len();
                let non_subj_ov = matched_norms
                    .iter()
                    .filter(|n| n.as_str() != subj_norm.as_str())
                    .count();
                out.push((rec, total_ov, non_subj_ov));
            }
        }
        out.sort_by(|a, b| {
            b.2.cmp(&a.2)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| b.0.updated_at.cmp(&a.0.updated_at))
                .then_with(|| b.0.id.cmp(&a.0.id))
        });
        Ok(out)
    }

    /// Lookup active memories matching any of the selected keyword IDs or keyword strings.
    /// Returns `(MemoryRecord, matched_keyword_count)` deduplicated and filtered for `status = 'active'`.
    pub fn lookup_memories_by_keywords(
        &self,
        namespace: &str,
        kw_ids: &[i64],
        kw_texts: &[String],
    ) -> Result<Vec<(MemoryRecord, usize)>> {
        let conn = self.lock_conn();

        let mut resolved_kw_ids: HashSet<i64> = kw_ids.iter().copied().collect();
        for text in kw_texts {
            let norm = Self::normalize_kw(text);
            if let Some(id) = conn
                .query_row(
                    "SELECT kw_id FROM keywords WHERE namespace = ?1 AND norm_text = ?2",
                    params![namespace, norm],
                    |r| r.get::<_, i64>(0),
                )
                .optional()?
            {
                resolved_kw_ids.insert(id);
            }
        }

        if resolved_kw_ids.is_empty() {
            return Ok(Vec::new());
        }

        // Count matched keywords per active memory
        let mut mem_hits: HashMap<i64, usize> = HashMap::new();
        let mut stmt = conn.prepare(
            "SELECT m.id FROM memories m
             INNER JOIN memory_keywords mk ON m.id = mk.memory_id
             WHERE m.namespace = ?1 AND m.status = 'active' AND mk.kw_id = ?2",
        )?;
        for kid in &resolved_kw_ids {
            let ids = stmt.query_map(params![namespace, kid], |r| r.get::<_, i64>(0))?;
            for id_res in ids {
                let mid = id_res?;
                *mem_hits.entry(mid).or_insert(0) += 1;
            }
        }

        let mut results = Vec::with_capacity(mem_hits.len());
        for (mid, hit_cnt) in mem_hits {
            if let Some(rec) = Self::fetch_active_memory_inner(&conn, namespace, mid)? {
                results.push((rec, hit_cnt));
            }
        }

        // Deterministic ordering: higher keyword overlap first, then recency, then stable ID ascending
        results.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| b.0.created_at.cmp(&a.0.created_at))
                .then_with(|| a.0.id.cmp(&b.0.id))
        });
        Ok(results)
    }

    /// Lookup active memories matching any of `kw_ids`, returning each record along with the
    /// exact sorted, deduplicated list of matched `kw_id`s (enables IDF scoring, non-hub
    /// specificity gates, and non-subject keyword checks during write-time semantic recall).
    pub fn lookup_memory_keyword_hits(
        &self,
        namespace: &str,
        kw_ids: &[i64],
    ) -> Result<Vec<(MemoryRecord, Vec<i64>)>> {
        let unique_kw_ids: HashSet<i64> = kw_ids.iter().copied().collect();
        if unique_kw_ids.is_empty() {
            return Ok(Vec::new());
        }
        let conn = self.lock_conn();
        let mut mem_hits: HashMap<i64, Vec<i64>> = HashMap::new();
        let mut stmt = conn.prepare(
            "SELECT m.id FROM memories m
             INNER JOIN memory_keywords mk ON m.id = mk.memory_id
             WHERE m.namespace = ?1 AND m.status = 'active' AND mk.kw_id = ?2",
        )?;
        for kid in unique_kw_ids {
            let ids = stmt.query_map(params![namespace, kid], |r| r.get::<_, i64>(0))?;
            for id_res in ids {
                let mid = id_res?;
                mem_hits.entry(mid).or_default().push(kid);
            }
        }
        let mut results = Vec::with_capacity(mem_hits.len());
        for (mid, mut matched_kids) in mem_hits {
            if let Some(rec) = Self::fetch_active_memory_inner(&conn, namespace, mid)? {
                matched_kids.sort_unstable();
                matched_kids.dedup();
                results.push((rec, matched_kids));
            }
        }
        results.sort_by(|a, b| {
            b.1.len()
                .cmp(&a.1.len())
                .then_with(|| b.0.created_at.cmp(&a.0.created_at))
                .then_with(|| a.0.id.cmp(&b.0.id))
        });
        Ok(results)
    }

    /// Count active memories indexed under each `kw_id` (used to identify high-fanout Pass-1 hub keywords).
    pub fn count_active_hits_for_keywords(
        &self,
        namespace: &str,
        kw_ids: &[i64],
    ) -> Result<HashMap<i64, usize>> {
        let mut counts = HashMap::new();
        if kw_ids.is_empty() {
            return Ok(counts);
        }
        let conn = self.lock_conn();
        let mut stmt = conn.prepare(
            "SELECT COUNT(DISTINCT m.id)
             FROM memory_keywords mk
             INNER JOIN memories m ON m.id = mk.memory_id
             WHERE m.namespace = ?1 AND m.status = 'active' AND mk.kw_id = ?2",
        )?;
        let mut seen = HashSet::new();
        for &kid in kw_ids {
            if !seen.insert(kid) {
                continue;
            }
            let cnt: i64 = stmt.query_row(params![namespace, kid], |r| r.get(0))?;
            counts.insert(kid, cnt.max(0) as usize);
        }
        Ok(counts)
    }

    /// Deterministically fetch up to `limit` active memories whose parsed `event_time` civil day
    /// falls inside any `(start_day, end_day)` range in `day_ranges` (zero schema changes, <1ms).
    /// Ranks closest-to-range-midpoint first, then newest `updated_at DESC, id DESC`.
    pub fn lookup_active_memories_by_date_ranges(
        &self,
        namespace: &str,
        day_ranges: &[(i64, i64)],
        limit: usize,
    ) -> Result<Vec<MemoryRecord>> {
        if day_ranges.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let conn = self.lock_conn();
        let mut stmt = conn.prepare(
            "SELECT id, event_time, updated_at
             FROM memories
             WHERE namespace = ?1
               AND status = 'active'
               AND event_time IS NOT NULL
               AND event_time != ''",
        )?;
        let mut matched: Vec<(u128, i64, i64)> = Vec::new(); // (dist_to_mid, updated_at, id)
        let mut rows = stmt.query(params![namespace])?;
        while let Some(row) = rows.next()? {
            let id: i64 = row.get(0)?;
            let et: String = row.get(1)?;
            let updated_at: i64 = row.get(2)?;
            if let Some((y, mo, d, _, _)) = crate::calendar::parse_event_time_key(&et) {
                let day = crate::calendar::days_from_civil(y, mo, d);
                let mut best_dist: Option<u128> = None;
                for &(s, e) in day_ranges {
                    if day >= s && day <= e {
                        let mid = (i128::from(s) + i128::from(e)) / 2;
                        let dist = i128::from(day).abs_diff(mid);
                        best_dist = Some(best_dist.map_or(dist, |cur| cur.min(dist)));
                    }
                }
                if let Some(dist) = best_dist {
                    matched.push((dist, updated_at, id));
                }
            }
        }
        drop(rows);
        drop(stmt);
        if matched.is_empty() {
            return Ok(Vec::new());
        }
        matched.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| b.2.cmp(&a.2))
        });
        let mut out = Vec::with_capacity(matched.len().min(limit));
        for (_, _, id) in matched.into_iter().take(limit) {
            if let Some(rec) = Self::fetch_active_memory_inner(&conn, namespace, id)? {
                out.push(rec);
            }
        }
        Ok(out)
    }

    /// Filter candidate memory IDs against SQLite (tombstone check!) and return active `MemoryRecord`s.
    pub fn fetch_active_memories(
        &self,
        namespace: &str,
        memory_ids: &[i64],
    ) -> Result<Vec<MemoryRecord>> {
        let conn = self.lock_conn();
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        for &mid in memory_ids {
            if !seen.insert(mid) {
                continue;
            }
            if let Some(rec) = Self::fetch_active_memory_inner(&conn, namespace, mid)? {
                out.push(rec);
            }
        }
        Ok(out)
    }

    /// Fetch up to `limit` active episodic memories sharing a given `source_id` in chronological insert order
    /// (`id ASC`), leveraging `idx_memories_source`. Strictly ignores tombstoned (`deleted`/`superseded`) rows.
    pub fn fetch_active_memories_by_source_id(
        &self,
        namespace: &str,
        source_id: &str,
        limit: usize,
    ) -> Result<Vec<MemoryRecord>> {
        if source_id.trim().is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let conn = self.lock_conn();
        let lim = i64::try_from(limit).unwrap_or(i64::MAX);
        let ids: Vec<i64> = {
            let mut stmt = conn.prepare(
                "SELECT id FROM memories
                 WHERE namespace = ?1 AND source_id = ?2 AND status = 'active'
                   AND memory_kind = 'episodic'
                 ORDER BY id ASC
                 LIMIT ?3",
            )?;
            let rows = stmt
                .query_map(params![namespace, source_id, lim], |r| r.get(0))?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            rows
        };
        let mut out = Vec::with_capacity(ids.len());
        for mid in ids {
            if let Some(rec) = Self::fetch_active_memory_inner(&conn, namespace, mid)? {
                out.push(rec);
            }
        }
        Ok(out)
    }

    /// Map each `summary_block_id` to all active `Episodic` memory IDs inside that block.
    /// Zero schema changes; uses `idx_memories_ns_status` / `idx_memories_block`.
    pub fn active_episodic_ids_by_block(&self, namespace: &str) -> Result<HashMap<i64, Vec<i64>>> {
        let conn = self.lock_conn();
        let mut stmt = conn.prepare(
            "SELECT summary_block_id, id
             FROM memories
             WHERE namespace = ?1 AND memory_kind = 'episodic' AND status = 'active'
             ORDER BY summary_block_id ASC, id ASC",
        )?;
        let rows = stmt
            .query_map(params![namespace], |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut map: HashMap<i64, Vec<i64>> = HashMap::new();
        for (bid, mid) in rows {
            map.entry(bid).or_default().push(mid);
        }
        Ok(map)
    }

    /// Indexed keyword-ID overlap counts per `summary_block_id` for active episodic memories.
    /// Pure SQLite join on `memory_keywords` + `memories`; never uses `LIKE '%...%'`.
    pub fn block_keyword_id_overlap(
        &self,
        namespace: &str,
        kw_ids: &[i64],
    ) -> Result<HashMap<i64, usize>> {
        if kw_ids.is_empty() {
            return Ok(HashMap::new());
        }
        let mut uniq: Vec<i64> = kw_ids.to_vec();
        uniq.sort_unstable();
        uniq.dedup();
        let conn = self.lock_conn();
        // Fixed 2-parameter statement avoids SQLITE_MAX_VARIABLE_NUMBER on large kw_ids slices.
        let mut stmt = conn.prepare(
            "SELECT DISTINCT m.summary_block_id
             FROM memory_keywords mk
             JOIN memories m ON m.id = mk.memory_id
             WHERE m.namespace = ?1
               AND m.memory_kind = 'episodic'
               AND m.status = 'active'
               AND mk.kw_id = ?2",
        )?;
        let mut counts: HashMap<i64, usize> = HashMap::new();
        for kid in uniq {
            let mut rows = stmt.query(params![namespace, kid])?;
            while let Some(row) = rows.next()? {
                let bid: i64 = row.get(0)?;
                *counts.entry(bid).or_insert(0) += 1;
            }
        }
        Ok(counts)
    }

    /// Build deterministic, append-only manifests for **ALL** `status = 'sealed'` `BlockKind::Summary`
    /// blocks in `ORDER BY block_id ASC`, ignoring tombstones (`status`) so `<block_manifest>`
    /// stays byte-for-byte immutable across queries and tombstoning until compaction.
    /// Guarantees every sealed summary block emits an entry even if it has 0 keywords (`LEFT JOIN`).
    pub fn all_sealed_summary_block_manifests(
        &self,
        namespace: &str,
        top_k: usize,
    ) -> Result<Vec<SealedBlockManifest>> {
        let conn = self.lock_conn();
        let sealed_ids: Vec<i64> = {
            let mut stmt = conn.prepare(
                "SELECT block_id FROM blocks
                 WHERE namespace = ?1 AND kind = 'summary' AND status = 'sealed'
                 ORDER BY block_id ASC",
            )?;
            let rows = stmt
                .query_map(params![namespace], |r| r.get(0))?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            rows
        };
        if sealed_ids.is_empty() {
            return Ok(Vec::new());
        }

        // Date ranges per sealed block (all rows regardless of tombstone status for KV immutability).
        type Ymd = (i32, u32, u32);
        let mut date_bounds: HashMap<i64, (Ymd, Ymd)> = HashMap::new();
        {
            let mut stmt = conn.prepare(
                "SELECT b.block_id, m.event_time
                 FROM blocks b
                 LEFT JOIN memories m
                   ON m.namespace = b.namespace AND m.summary_block_id = b.block_id
                 WHERE b.namespace = ?1 AND b.kind = 'summary' AND b.status = 'sealed'
                 ORDER BY b.block_id ASC, m.id ASC",
            )?;
            let mut rows = stmt.query(params![namespace])?;
            while let Some(row) = rows.next()? {
                let bid: i64 = row.get(0)?;
                let ev: Option<String> = row.get(1)?;
                if let Some((y, mo, d, _, _)) = ev.as_deref().and_then(parse_event_time_key) {
                    let ymd = (y, mo, d);
                    date_bounds
                        .entry(bid)
                        .and_modify(|(mn, mx)| {
                            if ymd < *mn {
                                *mn = ymd;
                            }
                            if ymd > *mx {
                                *mx = ymd;
                            }
                        })
                        .or_insert((ymd, ymd));
                }
            }
        }

        // Top-K keywords per sealed block (`COUNT(*) DESC, kw_id ASC`, all rows regardless of tombstone).
        let mut kw_by_block: HashMap<i64, Vec<String>> = HashMap::new();
        if top_k > 0 {
            let mut stmt = conn.prepare(
                "SELECT m.summary_block_id, k.text, COUNT(*) AS cnt, k.kw_id
                 FROM blocks b
                 JOIN memories m
                   ON m.namespace = b.namespace AND m.summary_block_id = b.block_id
                 JOIN memory_keywords mk ON mk.memory_id = m.id
                 JOIN keywords k ON k.kw_id = mk.kw_id
                 WHERE b.namespace = ?1 AND b.kind = 'summary' AND b.status = 'sealed'
                 GROUP BY m.summary_block_id, k.kw_id, k.text
                 ORDER BY m.summary_block_id ASC, cnt DESC, k.kw_id ASC",
            )?;
            let mut rows = stmt.query(params![namespace])?;
            while let Some(row) = rows.next()? {
                let bid: i64 = row.get(0)?;
                let text: String = row.get(1)?;
                let list = kw_by_block.entry(bid).or_default();
                if list.len() < top_k {
                    list.push(text);
                }
            }
        }

        let mut out = Vec::with_capacity(sealed_ids.len());
        for bid in sealed_ids {
            let (min_date, max_date) = match date_bounds.get(&bid) {
                Some(&(mn, mx)) => (
                    Some(format_iso_date(mn.0, mn.1, mn.2)),
                    Some(format_iso_date(mx.0, mx.1, mx.2)),
                ),
                None => (None, None),
            };
            let top_keywords = kw_by_block.remove(&bid).unwrap_or_default();
            out.push(SealedBlockManifest {
                block_id: bid,
                min_date,
                max_date,
                top_keywords,
            });
        }
        Ok(out)
    }

    fn fetch_active_memory_inner(
        conn: &Connection,
        namespace: &str,
        memory_id: i64,
    ) -> Result<Option<MemoryRecord>> {
        let row = conn
            .query_row(
                "SELECT id, COALESCE(uuid, ''), namespace,
                        COALESCE(memory_kind, 'episodic'), subject,
                        detail_content, detail_tokens,
                        summary_content, summary_tokens, summary_block_id,
                        source_id, event_time,
                        status, access_count, created_at, updated_at
                 FROM memories
                 WHERE id = ?1 AND namespace = ?2 AND status = 'active'",
                params![memory_id, namespace],
                |r| {
                    Ok(MemoryRecord {
                        id: r.get(0)?,
                        uuid: r.get(1)?,
                        namespace: r.get(2)?,
                        memory_kind: MemoryKind::from_str(&r.get::<_, String>(3)?),
                        subject: r.get(4)?,
                        detail_content: r.get(5)?,
                        detail_tokens: r.get::<_, i64>(6)?.max(0) as usize,
                        summary_content: r.get(7)?,
                        summary_tokens: r.get::<_, i64>(8)?.max(0) as usize,
                        keywords: Vec::new(),
                        summary_block_id: r.get(9)?,
                        source_id: r.get(10)?,
                        event_time: r.get(11)?,
                        status: MemoryStatus::from_str(&r.get::<_, String>(12)?),
                        access_count: r.get(13)?,
                        created_at: r.get(14)?,
                        updated_at: r.get(15)?,
                    })
                },
            )
            .optional()?;

        if let Some(mut rec) = row {
            let mut k_stmt = conn.prepare(
                "SELECT k.text FROM keywords k
                 INNER JOIN memory_keywords mk ON k.kw_id = mk.kw_id
                 WHERE mk.memory_id = ?1 ORDER BY k.seq_no ASC",
            )?;
            rec.keywords = k_stmt
                .query_map(params![memory_id], |r| r.get(0))?
                .collect::<std::result::Result<Vec<String>, _>>()?;
            Ok(Some(rec))
        } else {
            Ok(None)
        }
    }

    /// Paginated list of active memories in a namespace (ordered newest first: `updated_at DESC, id DESC`).
    /// Caps `limit` at 500 per page to protect mobile/embedded callers from unbounded allocations.
    pub fn list_active_memories(
        &self,
        namespace: &str,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<MemoryRecord>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let conn = self.lock_conn();
        let capped_limit = limit.min(500) as i64;
        let off = i64::try_from(offset).unwrap_or(i64::MAX);

        let mut stmt = conn.prepare(
            "SELECT id, COALESCE(uuid, ''), namespace,
                    COALESCE(memory_kind, 'episodic'), subject,
                    detail_content, detail_tokens,
                    summary_content, summary_tokens, summary_block_id, source_id, event_time,
                    status, access_count, created_at, updated_at
             FROM memories
             WHERE namespace = ?1 AND status = 'active'
             ORDER BY updated_at DESC, id DESC
             LIMIT ?2 OFFSET ?3",
        )?;
        let mut records: Vec<MemoryRecord> = stmt
            .query_map(params![namespace, capped_limit, off], |r| {
                Ok(MemoryRecord {
                    id: r.get(0)?,
                    uuid: r.get(1)?,
                    namespace: r.get(2)?,
                    memory_kind: MemoryKind::from_str(&r.get::<_, String>(3)?),
                    subject: r.get(4)?,
                    detail_content: r.get(5)?,
                    detail_tokens: r.get::<_, i64>(6)?.max(0) as usize,
                    summary_content: r.get(7)?,
                    summary_tokens: r.get::<_, i64>(8)?.max(0) as usize,
                    keywords: Vec::new(),
                    summary_block_id: r.get(9)?,
                    source_id: r.get(10)?,
                    event_time: r.get(11)?,
                    status: MemoryStatus::from_str(&r.get::<_, String>(12)?),
                    access_count: r.get(13)?,
                    created_at: r.get(14)?,
                    updated_at: r.get(15)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        let mut k_stmt = conn.prepare(
            "SELECT k.text FROM keywords k
             INNER JOIN memory_keywords mk ON k.kw_id = mk.kw_id
             WHERE mk.memory_id = ?1 ORDER BY k.seq_no ASC",
        )?;
        for rec in &mut records {
            rec.keywords = k_stmt
                .query_map(params![rec.id], |r| r.get(0))?
                .collect::<std::result::Result<Vec<String>, _>>()?;
        }
        Ok(records)
    }

    /// Create a consistent, standalone, WAL-safe hot backup of this SQLite database using
    /// `VACUUM INTO` staged through a temporary sibling file and atomically renamed into place.
    pub fn backup_to<P: AsRef<Path>>(&self, dest_path: P) -> Result<()> {
        let dest = expand_user_path(dest_path.as_ref());
        if dest.as_os_str().is_empty() {
            return Err(HaroError::Config(
                "backup destination path must not be empty".to_string(),
            ));
        }
        if dest.is_dir() {
            return Err(HaroError::Config(format!(
                "backup destination {} is a directory, expected a file path",
                dest.display()
            )));
        }
        if dest.to_str().is_none() {
            return Err(HaroError::Config(format!(
                "backup destination {} must be a valid UTF-8 path",
                dest.display()
            )));
        }
        let Some(file_name) = dest.file_name().and_then(|n| n.to_str()) else {
            return Err(HaroError::Config(format!(
                "backup destination {} must end with a file name",
                dest.display()
            )));
        };

        let parent_dir = dest
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        if !parent_dir.exists() {
            std::fs::create_dir_all(parent_dir).map_err(|e| {
                HaroError::Config(format!(
                    "failed to create backup directory {}: {e}",
                    parent_dir.display()
                ))
            })?;
        }
        if let Some(ref live_path) = self.db_path {
            if let Ok(live_canon) = std::fs::canonicalize(live_path) {
                let dest_canon = std::fs::canonicalize(&dest)
                    .ok()
                    .or_else(|| std::fs::canonicalize(parent_dir).ok().map(|p| p.join(file_name)));
                if let Some(dc) = dest_canon {
                    let live_str = live_canon.as_os_str();
                    let forbidden = [
                        live_canon.clone(),
                        PathBuf::from(format!("{}-wal", live_str.to_string_lossy())),
                        PathBuf::from(format!("{}-shm", live_str.to_string_lossy())),
                        PathBuf::from(format!("{}-journal", live_str.to_string_lossy())),
                    ];
                    if forbidden.iter().any(|f| f == &dc) {
                        return Err(HaroError::Config(format!(
                            "backup destination {} must not point to the active live database or its SQLite sidecar files",
                            dest.display()
                        )));
                    }
                }
            }
        }

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seq = BACKUP_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_name = format!(
            ".{file_name}.haro_backup.{}.{nanos}.{seq}.tmp",
            std::process::id()
        );
        let tmp_path = match dest.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
            _ => PathBuf::from(tmp_name),
        };
        let Some(tmp_str) = tmp_path.to_str() else {
            return Err(HaroError::Config(format!(
                "backup temporary path {} must be valid UTF-8",
                tmp_path.display()
            )));
        };

        let vacuum_res = {
            let conn = self.lock_conn();
            conn.execute("VACUUM INTO ?1", params![tmp_str])
        };
        if let Err(e) = vacuum_res {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(e.into());
        }

        if let Err(e) = std::fs::rename(&tmp_path, &dest) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(HaroError::Config(format!(
                "failed to finalize backup file {}: {e}",
                dest.display()
            )));
        }
        Ok(())
    }

    /// Record a completed recall query and increment access counts + sliding-window block hits.
    /// Feeds BOTH keyword-path hits and fallback-path hits into block hit-rate H(Bi)!
    pub fn record_query_hits(&self, namespace: &str, matched_memory_ids: &[i64]) -> Result<()> {
        let mut conn = self.lock_conn();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now = unix_now();

        tx.execute(
            "INSERT INTO query_events(namespace, created_at) VALUES(?1, ?2)",
            params![namespace, now],
        )?;
        let qid = tx.last_insert_rowid();

        let mut summary_block_counts: HashMap<i64, i64> = HashMap::new();
        let mut kw_block_counts: HashMap<i64, i64> = HashMap::new();

        for &mid in matched_memory_ids {
            tx.execute(
                "UPDATE memories SET access_count = access_count + 1 WHERE id = ?1 AND namespace = ?2",
                params![mid, namespace],
            )?;
            if let Some(s_bid) = tx
                .query_row(
                    "SELECT summary_block_id FROM memories WHERE id = ?1 AND namespace = ?2",
                    params![mid, namespace],
                    |r| r.get::<_, i64>(0),
                )
                .optional()?
            {
                *summary_block_counts.entry(s_bid).or_insert(0) += 1;
            }
            let mut ks = tx.prepare(
                "SELECT DISTINCT k.block_id FROM keywords k
                 INNER JOIN memory_keywords mk ON k.kw_id = mk.kw_id
                 WHERE mk.memory_id = ?1 AND k.namespace = ?2",
            )?;
            let kbids: Vec<i64> = ks
                .query_map(params![mid, namespace], |r| r.get(0))?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            for kb in kbids {
                *kw_block_counts.entry(kb).or_insert(0) += 1;
            }
        }

        for (bid, cnt) in summary_block_counts.into_iter().chain(kw_block_counts) {
            tx.execute(
                "INSERT INTO block_hits(query_id, namespace, block_id, hit_count)
                 VALUES(?1, ?2, ?3, ?4)
                 ON CONFLICT(query_id, block_id) DO UPDATE SET hit_count = hit_count + excluded.hit_count",
                params![qid, namespace, bid, cnt],
            )?;
        }

        tx.commit()?;
        Ok(())
    }

    /// Record main-model adoption feedback for dedicated small-model LoRA/distillation training.
    pub fn record_feedback(
        &self,
        namespace: &str,
        query_text: &str,
        target_keywords: &[String],
        memory_id: i64,
        adopted: bool,
    ) -> Result<()> {
        let conn = self.lock_conn();
        let now = unix_now();
        let kw_json = serde_json::to_string(target_keywords)?;
        conn.execute(
            "INSERT INTO feedback_samples(namespace, query_text, target_keywords, memory_id, adopted, created_at)
             VALUES(?1, ?2, ?3, ?4, ?5, ?6)",
            params![namespace, query_text, kw_json, memory_id, if adopted { 1 } else { 0 }, now],
        )?;
        Ok(())
    }

    /// Export collected feedback triples as JSONL for small-model fine-tuning / distillation.
    pub fn export_feedback_jsonl(&self, namespace: &str) -> Result<String> {
        let conn = self.lock_conn();
        let mut stmt = conn.prepare(
            "SELECT f.query_text, f.target_keywords, f.memory_id, f.adopted, m.summary_content
             FROM feedback_samples f
             LEFT JOIN memories m ON f.memory_id = m.id AND m.namespace = f.namespace
             WHERE f.namespace = ?1 ORDER BY f.id ASC",
        )?;
        let rows = stmt.query_map(params![namespace], |r| {
            Ok(serde_json::json!({
                "query": r.get::<_, String>(0)?,
                "target_keywords": serde_json::from_str::<Vec<String>>(&r.get::<_, String>(1)?).unwrap_or_default(),
                "memory_id": r.get::<_, i64>(2)?,
                "adopted": r.get::<_, i64>(3)? == 1,
                "memory_summary": r.get::<_, Option<String>>(4)?,
            }))
        })?;
        let mut lines = Vec::new();
        for row in rows {
            lines.push(row?.to_string());
        }
        Ok(lines.join("\n"))
    }

    /// Idle-time compaction:
    /// 1) Rebuilds keyword pool if dead keyword ratio >= `kw_threshold`
    /// 2) Compacts individual dirty sealed summary blocks whose dead ratio >= `summary_threshold`
    /// 3) Updates block `kv_model_version` atomically if model version changed
    pub fn compact(
        &self,
        namespace: &str,
        new_model_version: &str,
        kw_threshold: f32,
        summary_threshold: f32,
        keyword_block_token_limit: usize,
        _summary_block_token_limit: usize,
    ) -> Result<CompactionReport> {
        let mut conn = self.lock_conn();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now = unix_now();

        let mut report = CompactionReport {
            removed_dead_keywords: 0,
            rebuilt_keyword_blocks: 0,
            compacted_summary_blocks: 0,
            compacted_profile_blocks: 0,
            model_version_switched: false,
        };

        // Snapshot whether any block had an older kv_model_version BEFORE Steps 1–2 replace them.
        let initial_outdated: i64 = tx.query_row(
            "SELECT COUNT(*) FROM blocks WHERE namespace = ?1 AND kv_model_version != ?2",
            params![namespace, new_model_version],
            |r| r.get(0),
        )?;

        // 1. Check dead keywords ratio
        let total_kw: i64 = tx.query_row(
            "SELECT COUNT(*) FROM keywords WHERE namespace = ?1",
            params![namespace],
            |r| r.get(0),
        )?;
        let dead_kw: i64 = tx.query_row(
            "SELECT COUNT(*) FROM keywords WHERE namespace = ?1 AND active_ref_count = 0",
            params![namespace],
            |r| r.get(0),
        )?;

        if total_kw > 0 && dead_kw > 0 && (dead_kw as f32 / total_kw as f32) >= kw_threshold {
            let deleted = tx.execute(
                "DELETE FROM keywords WHERE namespace = ?1 AND active_ref_count = 0",
                params![namespace],
            )?;
            report.removed_dead_keywords = deleted;

            // Re-pack surviving keywords cleanly into fresh blocks preserving relative order
            let surviving: Vec<(i64, String)> = {
                let mut s = tx.prepare(
                    "SELECT kw_id, text FROM keywords WHERE namespace = ?1 ORDER BY seq_no ASC",
                )?;
                let rows = s
                    .query_map(params![namespace], |r| Ok((r.get(0)?, r.get(1)?)))?
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                rows
            };

            tx.execute(
                "INSERT INTO blocks(namespace, kind, status, total_tokens, created_at, kv_model_version, kv_tier)
                 VALUES(?1, 'keyword', 'active', 0, ?2, ?3, 'vram')",
                params![namespace, now, new_model_version],
            )?;
            let mut cur_bid = tx.last_insert_rowid();
            let mut cur_toks = 0usize;
            let mut new_blocks = vec![cur_bid];

            for (idx, (kw_id, text)) in surviving.iter().enumerate() {
                let ktoks = estimate_tokens(text) + 4;
                if cur_toks > 0 && cur_toks + ktoks > keyword_block_token_limit {
                    tx.execute(
                        "UPDATE blocks SET status = 'sealed', total_tokens = ?1, kv_tier = 'host_ram' WHERE block_id = ?2",
                        params![cur_toks as i64, cur_bid],
                    )?;
                    tx.execute(
                        "INSERT INTO blocks(namespace, kind, status, total_tokens, created_at, kv_model_version, kv_tier)
                         VALUES(?1, 'keyword', 'active', 0, ?2, ?3, 'vram')",
                        params![namespace, now, new_model_version],
                    )?;
                    cur_bid = tx.last_insert_rowid();
                    cur_toks = 0;
                    new_blocks.push(cur_bid);
                }
                cur_toks += ktoks;
                tx.execute(
                    "UPDATE keywords SET seq_no = ?1, block_id = ?2 WHERE kw_id = ?3",
                    params![(idx + 1) as i64, cur_bid, kw_id],
                )?;
            }
            tx.execute(
                "UPDATE blocks SET total_tokens = ?1 WHERE block_id = ?2",
                params![cur_toks as i64, cur_bid],
            )?;

            // Remove orphaned old keyword blocks
            let keep_set: HashSet<i64> = new_blocks.into_iter().collect();
            let all_kb: Vec<i64> = {
                let mut s = tx.prepare(
                    "SELECT block_id FROM blocks WHERE namespace = ?1 AND kind = 'keyword'",
                )?;
                let rows = s
                    .query_map(params![namespace], |r| r.get(0))?
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                rows
            };
            for bid in all_kb {
                if !keep_set.contains(&bid) {
                    tx.execute("DELETE FROM blocks WHERE block_id = ?1", params![bid])?;
                }
            }
            report.rebuilt_keyword_blocks = keep_set.len();
        }

        // 2. Compact dirty sealed summary blocks AND dirty active/sealed profile blocks individually.
        // Reallocate a fresh `block_id` on every compacted non-empty block so `prefix_cache_key`
        // NEVER aliases stale pre-compaction KV tensors on host-side KV caches.
        let candidate_blocks: Vec<(i64, String, String)> = {
            let mut s = tx.prepare(
                "SELECT block_id, kind, status FROM blocks
                 WHERE namespace = ?1
                   AND ((kind = 'summary' AND status = 'sealed') OR kind = 'profile')",
            )?;
            let rows = s
                .query_map(params![namespace], |r| {
                    Ok((
                        r.get::<_, i64>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                    ))
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            rows
        };

        for (old_bid, kind_str, status_str) in candidate_blocks {
            let total_m: i64 = tx.query_row(
                "SELECT COUNT(*) FROM memories WHERE summary_block_id = ?1",
                params![old_bid],
                |r| r.get(0),
            )?;
            let dead_m: i64 = tx.query_row(
                "SELECT COUNT(*) FROM memories WHERE summary_block_id = ?1 AND status != 'active'",
                params![old_bid],
                |r| r.get(0),
            )?;
            if total_m > 0 && dead_m > 0 && (dead_m as f32 / total_m as f32) >= summary_threshold {
                // Preserve compacted tombstones in sync_pending_tombstones so full Op-Log replay never resurrects them
                tx.execute(
                    "INSERT OR REPLACE INTO sync_pending_tombstones(namespace, target_uuid, status, ts)
                     SELECT namespace, uuid, status, updated_at
                     FROM memories
                     WHERE summary_block_id = ?1 AND status != 'active' AND uuid IS NOT NULL AND uuid != ''",
                    params![old_bid],
                )?;
                tx.execute(
                    "DELETE FROM memories WHERE summary_block_id = ?1 AND status != 'active'",
                    params![old_bid],
                )?;

                let is_profile = kind_str == BlockKind::Profile.as_str();
                let remaining_rows: Vec<(usize, Option<String>, Option<String>)> = {
                    let mut stmt = tx.prepare(
                        "SELECT summary_tokens, subject, event_time FROM memories WHERE summary_block_id = ?1",
                    )?;
                    let rows = stmt
                        .query_map(params![old_bid], |r| {
                            Ok((
                                r.get::<_, i64>(0)?.max(0) as usize,
                                r.get::<_, Option<String>>(1)?,
                                r.get::<_, Option<String>>(2)?,
                            ))
                        })?
                        .collect::<std::result::Result<Vec<_>, _>>()?;
                    rows
                };

                if remaining_rows.is_empty() {
                    tx.execute("DELETE FROM blocks WHERE block_id = ?1", params![old_bid])?;
                } else {
                    let mem_kind = if is_profile {
                        MemoryKind::Profile
                    } else {
                        MemoryKind::Episodic
                    };
                    let remaining_toks: usize = remaining_rows
                        .iter()
                        .map(|(st, subj, ts)| {
                            Self::block_line_tokens(mem_kind, *st, subj.as_deref(), ts.as_deref())
                        })
                        .sum();
                    let new_tier = match (is_profile, status_str.as_str()) {
                        (true, "active") => StorageTier::Vram,
                        (true, _) => StorageTier::HostRam,
                        (false, "active") => StorageTier::HostRam,
                        (false, _) => StorageTier::Disk,
                    };
                    tx.execute(
                        "INSERT INTO blocks(namespace, kind, status, total_tokens, created_at, kv_model_version, kv_tier)
                         VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                        params![
                            namespace,
                            kind_str,
                            status_str,
                            remaining_toks as i64,
                            now,
                            new_model_version,
                            new_tier.as_str()
                        ],
                    )?;
                    let new_bid = tx.last_insert_rowid();
                    tx.execute(
                        "UPDATE memories SET summary_block_id = ?1 WHERE summary_block_id = ?2",
                        params![new_bid, old_bid],
                    )?;
                    tx.execute(
                        "UPDATE block_hits SET block_id = ?1 WHERE namespace = ?2 AND block_id = ?3",
                        params![new_bid, namespace, old_bid],
                    )?;
                    tx.execute("DELETE FROM blocks WHERE block_id = ?1", params![old_bid])?;
                }
                if is_profile {
                    report.compacted_profile_blocks += 1;
                } else {
                    report.compacted_summary_blocks += 1;
                }
            }
        }

        // 3. Atomic model version switch on all remaining blocks if model version changed
        let remaining_outdated: i64 = tx.query_row(
            "SELECT COUNT(*) FROM blocks WHERE namespace = ?1 AND kv_model_version != ?2",
            params![namespace, new_model_version],
            |r| r.get(0),
        )?;
        if remaining_outdated > 0 {
            tx.execute(
                "UPDATE blocks SET kv_model_version = ?1 WHERE namespace = ?2",
                params![new_model_version, namespace],
            )?;
        }
        if initial_outdated > 0 || remaining_outdated > 0 {
            report.model_version_switched = true;
        }

        // 4. Prune old query_events / block_hits beyond retention cap and delete orphaned block_hits
        const MAX_RETAINED_QUERY_EVENTS: i64 = 1000;
        let cutoff_qid: Option<i64> = tx
            .query_row(
                "SELECT query_id FROM query_events
                 WHERE namespace = ?1
                 ORDER BY query_id DESC
                 LIMIT 1 OFFSET ?2",
                params![namespace, MAX_RETAINED_QUERY_EVENTS],
                |r| r.get(0),
            )
            .optional()?;
        if let Some(cutoff) = cutoff_qid {
            tx.execute(
                "DELETE FROM block_hits WHERE namespace = ?1 AND query_id <= ?2",
                params![namespace, cutoff],
            )?;
            tx.execute(
                "DELETE FROM query_events WHERE namespace = ?1 AND query_id <= ?2",
                params![namespace, cutoff],
            )?;
        }
        tx.execute(
            "DELETE FROM block_hits
             WHERE namespace = ?1
               AND block_id NOT IN (SELECT block_id FROM blocks WHERE namespace = ?1)",
            params![namespace],
        )?;

        tx.commit()?;
        Ok(report)
    }

    pub fn stats(&self, namespace: &str, model_version: &str, threshold: usize) -> Result<EngineStats> {
        let conn = self.lock_conn();
        let active_memories: i64 = conn.query_row(
            "SELECT COUNT(*) FROM memories WHERE namespace = ?1 AND status = 'active'",
            params![namespace],
            |r| r.get(0),
        )?;
        let tombstoned_memories: i64 = conn.query_row(
            "SELECT COUNT(*) FROM memories WHERE namespace = ?1 AND status != 'active'",
            params![namespace],
            |r| r.get(0),
        )?;
        let profile_memories: i64 = conn.query_row(
            "SELECT COUNT(*) FROM memories WHERE namespace = ?1 AND status = 'active' AND memory_kind = 'profile'",
            params![namespace],
            |r| r.get(0),
        )?;
        let total_keywords: i64 = conn.query_row(
            "SELECT COUNT(*) FROM keywords WHERE namespace = ?1",
            params![namespace],
            |r| r.get(0),
        )?;
        let dead_keywords: i64 = conn.query_row(
            "SELECT COUNT(*) FROM keywords WHERE namespace = ?1 AND active_ref_count = 0",
            params![namespace],
            |r| r.get(0),
        )?;
        let keyword_blocks: i64 = conn.query_row(
            "SELECT COUNT(*) FROM blocks WHERE namespace = ?1 AND kind = 'keyword'",
            params![namespace],
            |r| r.get(0),
        )?;
        let summary_blocks_sealed: i64 = conn.query_row(
            "SELECT COUNT(*) FROM blocks WHERE namespace = ?1 AND kind = 'summary' AND status = 'sealed'",
            params![namespace],
            |r| r.get(0),
        )?;
        let summary_blocks_active: i64 = conn.query_row(
            "SELECT COUNT(*) FROM blocks WHERE namespace = ?1 AND kind = 'summary' AND status = 'active'",
            params![namespace],
            |r| r.get(0),
        )?;
        let profile_blocks_sealed: i64 = conn.query_row(
            "SELECT COUNT(*) FROM blocks WHERE namespace = ?1 AND kind = 'profile' AND status = 'sealed'",
            params![namespace],
            |r| r.get(0),
        )?;
        let profile_blocks_active: i64 = conn.query_row(
            "SELECT COUNT(*) FROM blocks WHERE namespace = ?1 AND kind = 'profile' AND status = 'active'",
            params![namespace],
            |r| r.get(0),
        )?;

        Ok(EngineStats {
            namespace: namespace.to_string(),
            active_memories: active_memories.max(0) as usize,
            tombstoned_memories: tombstoned_memories.max(0) as usize,
            profile_memories: profile_memories.max(0) as usize,
            total_keywords: total_keywords.max(0) as usize,
            dead_keywords: dead_keywords.max(0) as usize,
            keyword_blocks: keyword_blocks.max(0) as usize,
            summary_blocks_sealed: summary_blocks_sealed.max(0) as usize,
            summary_blocks_active: summary_blocks_active.max(0) as usize,
            profile_blocks_sealed: profile_blocks_sealed.max(0) as usize,
            profile_blocks_active: profile_blocks_active.max(0) as usize,
            model_version: model_version.to_string(),
            dynamic_capacity_threshold: threshold,
        })
    }

    pub fn get_memory(&self, namespace: &str, memory_id: i64) -> Result<MemoryRecord> {
        let conn = self.lock_conn();
        Self::fetch_active_memory_inner(&conn, namespace, memory_id)?
            .ok_or_else(|| HaroError::NotFound(format!("memory_id={memory_id}")))
    }

    // ---- Multi-Device Op-Log Sync Helpers ----

    /// Return a stable persisted device ID for this database (generated once on first use using a full UUIDv7).
    pub fn get_or_create_device_id(&self) -> Result<String> {
        let conn = self.lock_conn();
        if let Some(existing) = conn
            .query_row(
                "SELECT value FROM sync_meta WHERE key = 'device_id'",
                [],
                |r| r.get::<_, String>(0),
            )
            .optional()?
        {
            return Ok(existing);
        }
        let generated = format!("dev-{}", generate_uuid_v7());
        conn.execute(
            "INSERT OR IGNORE INTO sync_meta(key, value) VALUES('device_id', ?1)",
            params![generated],
        )?;
        let final_id: String = conn.query_row(
            "SELECT value FROM sync_meta WHERE key = 'device_id'",
            [],
            |r| r.get(0),
        )?;
        Ok(final_id)
    }

    pub fn get_sync_cursor(&self, file_rel_path: &str) -> Result<u64> {
        let conn = self.lock_conn();
        let offset: Option<i64> = conn
            .query_row(
                "SELECT byte_offset FROM sync_cursors WHERE file_rel_path = ?1",
                params![file_rel_path],
                |r| r.get(0),
            )
            .optional()?;
        Ok(offset.unwrap_or(0).max(0) as u64)
    }

    pub fn set_sync_cursor(&self, file_rel_path: &str, byte_offset: u64) -> Result<()> {
        let conn = self.lock_conn();
        let off = i64::try_from(byte_offset).unwrap_or(i64::MAX);
        conn.execute(
            "INSERT INTO sync_cursors(file_rel_path, byte_offset, updated_at)
             VALUES(?1, ?2, ?3)
             ON CONFLICT(file_rel_path) DO UPDATE SET
                byte_offset = excluded.byte_offset,
                updated_at = excluded.updated_at",
            params![file_rel_path, off, unix_now()],
        )?;
        Ok(())
    }

    pub fn mark_uuid_exported(&self, namespace: &str, uuid: &str) -> Result<()> {
        let conn = self.lock_conn();
        conn.execute(
            "INSERT OR IGNORE INTO sync_exported_uuids(namespace, uuid) VALUES(?1, ?2)",
            params![namespace, uuid],
        )?;
        Ok(())
    }

    pub fn mark_tombstone_exported(&self, namespace: &str, uuid: &str) -> Result<()> {
        let conn = self.lock_conn();
        conn.execute(
            "INSERT OR IGNORE INTO sync_exported_tombstones(namespace, uuid) VALUES(?1, ?2)",
            params![namespace, uuid],
        )?;
        Ok(())
    }

    /// List local tombstoned memories (including compacted tombstones preserved in
    /// `sync_pending_tombstones`) whose tombstone has not yet been exported to the Op-Log.
    /// Ensures tombstones created while offline or before `compact()` are reliably published.
    pub fn list_unexported_tombstones(&self, namespace: &str) -> Result<Vec<(String, MemoryStatus)>> {
        let conn = self.lock_conn();
        let mut stmt = conn.prepare(
            "SELECT m.uuid, m.status
             FROM memories m
             WHERE m.namespace = ?1
               AND m.status != 'active'
               AND m.uuid IS NOT NULL AND m.uuid != ''
               AND NOT EXISTS (
                   SELECT 1 FROM sync_exported_tombstones e
                   WHERE e.namespace = m.namespace AND e.uuid = m.uuid
               )
             UNION
             SELECT p.target_uuid, p.status
             FROM sync_pending_tombstones p
             WHERE p.namespace = ?1
               AND p.target_uuid != ''
               AND NOT EXISTS (
                   SELECT 1 FROM sync_exported_tombstones e
                   WHERE e.namespace = p.namespace AND e.uuid = p.target_uuid
               )",
        )?;
        let rows = stmt
            .query_map(params![namespace], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    MemoryStatus::from_tombstone_str(&r.get::<_, String>(1)?),
                ))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// List all local memories in `namespace` that have not yet been exported to the Op-Log,
    /// along with their optional reserved `domain_id`.
    pub fn list_unexported_memories(
        &self,
        namespace: &str,
    ) -> Result<Vec<(MemoryRecord, Option<String>)>> {
        let conn = self.lock_conn();
        let mut stmt = conn.prepare(
            "SELECT m.id, COALESCE(m.uuid, ''), m.namespace,
                    COALESCE(m.memory_kind, 'episodic'), m.subject,
                    m.detail_content, m.detail_tokens,
                    m.summary_content, m.summary_tokens, m.summary_block_id,
                    m.source_id, m.event_time, m.status, m.access_count, m.created_at, m.updated_at,
                    m.domain_id
             FROM memories m
             WHERE m.namespace = ?1
               AND m.uuid IS NOT NULL AND m.uuid != ''
               AND NOT EXISTS (
                   SELECT 1 FROM sync_exported_uuids e
                   WHERE e.namespace = m.namespace AND e.uuid = m.uuid
               )
             ORDER BY m.id ASC",
        )?;
        let mut records: Vec<(MemoryRecord, Option<String>)> = stmt
            .query_map(params![namespace], |r| {
                Ok((
                    MemoryRecord {
                        id: r.get(0)?,
                        uuid: r.get(1)?,
                        namespace: r.get(2)?,
                        memory_kind: MemoryKind::from_str(&r.get::<_, String>(3)?),
                        subject: r.get(4)?,
                        detail_content: r.get(5)?,
                        detail_tokens: r.get::<_, i64>(6)?.max(0) as usize,
                        summary_content: r.get(7)?,
                        summary_tokens: r.get::<_, i64>(8)?.max(0) as usize,
                        keywords: Vec::new(),
                        summary_block_id: r.get(9)?,
                        source_id: r.get(10)?,
                        event_time: r.get(11)?,
                        status: MemoryStatus::from_str(&r.get::<_, String>(12)?),
                        access_count: r.get(13)?,
                        created_at: r.get(14)?,
                        updated_at: r.get(15)?,
                    },
                    r.get::<_, Option<String>>(16)?,
                ))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        let mut k_stmt = conn.prepare(
            "SELECT k.text FROM keywords k
             INNER JOIN memory_keywords mk ON k.kw_id = mk.kw_id
             WHERE mk.memory_id = ?1 ORDER BY k.seq_no ASC",
        )?;
        for (rec, _) in &mut records {
            rec.keywords = k_stmt
                .query_map(params![rec.id], |r| r.get(0))?
                .collect::<std::result::Result<Vec<String>, _>>()?;
        }
        Ok(records)
    }

    /// Idempotently apply a remote `Insert` operation from another device's Op-Log inside a single
    /// `BEGIN IMMEDIATE` transaction (eliminating TOCTOU duplicate inserts & tombstone resurrection).
    /// Appends strictly to the local active tail block (preserving local sealed blocks & KV caches),
    /// and honors any out-of-order tombstone already buffered in `sync_pending_tombstones`.
    /// Returns `Ok(true)` if newly inserted, or `Ok(false)` if this UUID was already present.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_remote_insert(
        &self,
        namespace: &str,
        model_version: &str,
        uuid: &str,
        domain_id: Option<&str>,
        memory_kind: MemoryKind,
        subject: Option<&str>,
        detail_content: &str,
        summary_content: &str,
        keywords: &[String],
        source_id: Option<&str>,
        event_time: Option<&str>,
        created_at: Option<i64>,
        limits: BlockTokenLimits,
    ) -> Result<bool> {
        let uuid = uuid.trim();
        if uuid.is_empty() {
            return Ok(false);
        }

        let mut conn = self.lock_conn();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        let exists: Option<i64> = tx
            .query_row(
                "SELECT id FROM memories WHERE namespace = ?1 AND uuid = ?2",
                params![namespace, uuid],
                |r| r.get(0),
            )
            .optional()?;
        if exists.is_some() {
            tx.execute(
                "INSERT OR IGNORE INTO sync_exported_uuids(namespace, uuid) VALUES(?1, ?2)",
                params![namespace, uuid],
            )?;
            tx.commit()?;
            return Ok(false);
        }

        let pending_status: Option<MemoryStatus> = tx
            .query_row(
                "SELECT status FROM sync_pending_tombstones WHERE namespace = ?1 AND target_uuid = ?2",
                params![namespace, uuid],
                |r| r.get::<_, String>(0),
            )
            .optional()?
            .map(|s| MemoryStatus::from_tombstone_str(&s));

        let initial_status = pending_status.unwrap_or(MemoryStatus::Active);
        Self::insert_memory_in_tx(
            &tx,
            namespace,
            model_version,
            uuid,
            domain_id,
            memory_kind,
            subject,
            detail_content,
            summary_content,
            keywords,
            source_id,
            event_time,
            initial_status,
            created_at,
            limits,
        )?;
        tx.execute(
            "INSERT OR IGNORE INTO sync_exported_uuids(namespace, uuid) VALUES(?1, ?2)",
            params![namespace, uuid],
        )?;

        if pending_status.is_some() {
            // Remote out-of-order tombstones were already marked in `sync_exported_tombstones` by
            // `apply_remote_tombstone()`; leaving `sync_exported_tombstones` untouched here ensures
            // locally compacted offline tombstones are still exported in Step 2.
            tx.execute(
                "DELETE FROM sync_pending_tombstones WHERE namespace = ?1 AND target_uuid = ?2",
                params![namespace, uuid],
            )?;
        }
        tx.commit()?;
        Ok(true)
    }

    /// Idempotently apply a remote `Tombstone` operation by global `target_uuid`.
    /// If the target UUID has not arrived yet (out-of-order delivery across devices), buffers it in
    /// `sync_pending_tombstones` so the eventual `Insert` arrives already tombstoned.
    pub fn apply_remote_tombstone(
        &self,
        namespace: &str,
        target_uuid: &str,
        new_status: MemoryStatus,
        ts: i64,
    ) -> Result<bool> {
        let target_uuid = target_uuid.trim();
        if target_uuid.is_empty() {
            return Ok(false);
        }
        let safe_status = if new_status == MemoryStatus::Active {
            MemoryStatus::Deleted
        } else {
            new_status
        };

        let mut conn = self.lock_conn();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let row: Option<(i64, String)> = tx
            .query_row(
                "SELECT id, status FROM memories WHERE namespace = ?1 AND uuid = ?2",
                params![namespace, target_uuid],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;

        match row {
            Some((memory_id, cur_status)) => {
                if cur_status != "active" {
                    tx.execute(
                        "INSERT OR IGNORE INTO sync_exported_tombstones(namespace, uuid) VALUES(?1, ?2)",
                        params![namespace, target_uuid],
                    )?;
                    tx.commit()?;
                    return Ok(false);
                }
                let clamped_ts = ts.min(unix_now().saturating_add(86_400));
                tx.execute(
                    "UPDATE memories SET status = ?1, updated_at = ?2 WHERE id = ?3",
                    params![safe_status.as_str(), clamped_ts.max(unix_now()), memory_id],
                )?;
                tx.execute(
                    "UPDATE keywords
                     SET active_ref_count = MAX(0, active_ref_count - 1)
                     WHERE kw_id IN (SELECT kw_id FROM memory_keywords WHERE memory_id = ?1)",
                    params![memory_id],
                )?;
                tx.execute(
                    "INSERT OR IGNORE INTO sync_exported_tombstones(namespace, uuid) VALUES(?1, ?2)",
                    params![namespace, target_uuid],
                )?;
                tx.commit()?;
                Ok(true)
            }
            None => {
                let clamped_ts = ts.min(unix_now().saturating_add(86_400));
                tx.execute(
                    "INSERT INTO sync_pending_tombstones(namespace, target_uuid, status, ts)
                     VALUES(?1, ?2, ?3, ?4)
                     ON CONFLICT(namespace, target_uuid) DO UPDATE SET
                        status = excluded.status,
                        ts = MAX(sync_pending_tombstones.ts, excluded.ts)",
                    params![namespace, target_uuid, safe_status.as_str(), clamped_ts],
                )?;
                tx.execute(
                    "INSERT OR IGNORE INTO sync_exported_tombstones(namespace, uuid) VALUES(?1, ?2)",
                    params![namespace, target_uuid],
                )?;
                tx.commit()?;
                Ok(false)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_db_path(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "haro_test_{tag}_{}_{nanos}.db",
            std::process::id()
        ))
    }

    fn cleanup_db(path: &Path) {
        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_file(format!("{}-wal", path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", path.display()));
    }

    #[test]
    fn disk_persistence_reopen_preserves_metadata_blocks_and_tombstones() {
        let path = temp_db_path("persist");
        {
            let store = MemoryStore::open(&path).unwrap();
            let (m1, new1, _) = store
                .insert_memory(
                    "prod",
                    "v1",
                    "Full detail about Rust ownership.",
                    "Rust ownership summary.",
                    &["Rust".into(), "BorrowChecker".into()],
                    Some("sess_1"),
                    Some("2026-12-17 10:00"),
                    4096,
                    4096,
                )
                .unwrap();
            assert_eq!(new1.len(), 2);
            let (m2, _, _) = store
                .insert_memory(
                    "prod",
                    "v1",
                    "Outdated detail to delete.",
                    "Outdated summary.",
                    &["Legacy".into()],
                    Some("sess_2"),
                    Some("2026-12-17 11:00"),
                    4096,
                    4096,
                )
                .unwrap();
            assert!(store
                .tombstone_memory("prod", m2.id, MemoryStatus::Deleted)
                .unwrap());
            store.record_query_hits("prod", &[m1.id]).unwrap();
        }

        // Reopen from disk and verify everything survived
        {
            let store = MemoryStore::open(&path).unwrap();
            let m1 = store.get_memory("prod", 1).unwrap();
            assert_eq!(m1.source_id.as_deref(), Some("sess_1"));
            assert_eq!(m1.event_time.as_deref(), Some("2026-12-17 10:00"));
            assert_eq!(m1.access_count, 1);
            assert_eq!(m1.keywords, vec!["Rust", "BorrowChecker"]);
            // Tombstoned record must remain invisible
            assert!(store.get_memory("prod", 2).is_err());

            let st = store.stats("prod", "v1", 4096).unwrap();
            assert_eq!(st.active_memories, 1);
            assert_eq!(st.tombstoned_memories, 1);
            assert_eq!(st.total_keywords, 3);
            assert_eq!(st.dead_keywords, 1);
        }
        cleanup_db(&path);
    }

    #[test]
    fn forward_migrates_legacy_db_without_source_id_or_event_time() {
        let path = temp_db_path("legacy_mig");
        {
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch(
                "
                CREATE TABLE blocks (
                    block_id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    namespace        TEXT NOT NULL,
                    kind             TEXT NOT NULL,
                    status           TEXT NOT NULL,
                    total_tokens     INTEGER NOT NULL DEFAULT 0,
                    created_at       INTEGER NOT NULL,
                    kv_model_version TEXT NOT NULL,
                    kv_tier          TEXT NOT NULL DEFAULT 'host_ram'
                );
                CREATE TABLE memories (
                    id               INTEGER PRIMARY KEY AUTOINCREMENT,
                    namespace        TEXT NOT NULL,
                    detail_content   TEXT NOT NULL,
                    detail_tokens    INTEGER NOT NULL,
                    summary_content  TEXT NOT NULL,
                    summary_tokens   INTEGER NOT NULL,
                    summary_block_id INTEGER NOT NULL,
                    status           TEXT NOT NULL DEFAULT 'active',
                    access_count     INTEGER NOT NULL DEFAULT 0,
                    created_at       INTEGER NOT NULL,
                    updated_at       INTEGER NOT NULL
                );
                ",
            )
            .unwrap();
        }

        // Opening via MemoryStore must migrate cleanly without error
        let store = MemoryStore::open(&path).unwrap();
        let (rec, _, _) = store
            .insert_memory(
                "default",
                "v1",
                "Migrated detail",
                "Migrated summary",
                &["Migration".into()],
                Some("src_99"),
                Some("2026-12-17"),
                4096,
                4096,
            )
            .unwrap();
        let loaded = store.get_memory("default", rec.id).unwrap();
        assert_eq!(loaded.source_id.as_deref(), Some("src_99"));
        assert_eq!(loaded.event_time.as_deref(), Some("2026-12-17"));
        cleanup_db(&path);
    }

    #[test]
    fn namespace_isolation_prevents_cross_tenant_leakage() {
        let store = MemoryStore::open_in_memory().unwrap();
        let (ma, _, _) = store
            .insert_memory(
                "tenant_a",
                "v1",
                "Secret Alpha key",
                "Alpha secret",
                &["APIKey".into(), "Secret".into()],
                Some("a1"),
                None,
                4096,
                4096,
            )
            .unwrap();
        let (mb, _, _) = store
            .insert_memory(
                "tenant_b",
                "v1",
                "Secret Beta key",
                "Beta secret",
                &["APIKey".into(), "Secret".into()],
                Some("b1"),
                None,
                4096,
                4096,
            )
            .unwrap();

        // Cross-namespace get_memory fails
        assert!(store.get_memory("tenant_b", ma.id).is_err());
        assert!(store.get_memory("tenant_a", mb.id).is_err());

        // Keyword lookup only sees own namespace
        let hits_a = store
            .lookup_memories_by_keywords("tenant_a", &[], &["apikey".into()])
            .unwrap();
        assert_eq!(hits_a.len(), 1);
        assert_eq!(hits_a[0].0.id, ma.id);

        // Tombstoning tenant_a does NOT affect tenant_b
        assert!(store
            .tombstone_memory("tenant_a", ma.id, MemoryStatus::Deleted)
            .unwrap());
        assert!(store.get_memory("tenant_b", mb.id).is_ok());
        assert_eq!(store.stats("tenant_a", "v1", 4096).unwrap().active_memories, 0);
        assert_eq!(store.stats("tenant_b", "v1", 4096).unwrap().active_memories, 1);
    }

    #[test]
    fn keyword_normalization_dedup_and_monotonic_block_sealing() {
        let store = MemoryStore::open_in_memory().unwrap();
        // Force small keyword & summary blocks to exercise sealing
        let (_, new1, _) = store
            .insert_memory(
                "ns",
                "v1",
                "Detail 1",
                "Summary one with several words to fill block",
                &["  PostgreSQL ".into(), "postgresql".into(), "".into(), "   ".into()],
                None,
                None,
                16,
                20,
            )
            .unwrap();
        assert_eq!(new1, vec!["PostgreSQL"]);

        // Reusing same normalized keyword must NOT mutate prefix
        let (_, new2, sealed_sb) = store
            .insert_memory(
                "ns",
                "v1",
                "Detail 2",
                "Summary two with enough tokens to seal block one",
                &["POSTGRESQL".into()],
                None,
                None,
                16,
                20,
            )
            .unwrap();
        assert!(new2.is_empty());
        assert!(sealed_sb.is_some());

        // Adding many new keywords forces keyword block sealing with strictly increasing seq_no
        for i in 0..8 {
            store
                .insert_memory(
                    "ns",
                    "v1",
                    &format!("Detail extra {i}"),
                    &format!("Summary extra {i} with tokens"),
                    &[format!("UniqueTopicKeyword_{i}")],
                    None,
                    None,
                    16,
                    20,
                )
                .unwrap();
        }
        let kw_blocks = store.list_blocks("ns", BlockKind::Keyword, 100, 0.25).unwrap();
        assert!(kw_blocks.len() >= 2, "expected multiple keyword blocks");
        let mut prev_seq = 0i64;
        for blk in &kw_blocks {
            let kws = store.keywords_in_block("ns", blk.block_id).unwrap();
            for k in kws {
                assert!(k.seq_no > prev_seq, "seq_no must be strictly monotonic");
                prev_seq = k.seq_no;
            }
        }
    }

    #[test]
    fn idle_compaction_cleans_dead_keywords_dirty_sealed_blocks_and_switches_model_version() {
        let store = MemoryStore::open_in_memory().unwrap();
        // Create 4 memories across small summary blocks (limit=18 tokens)
        let mut ids = Vec::new();
        for i in 0..4 {
            let (m, _, _) = store
                .insert_memory(
                    "ns",
                    "model-v1",
                    &format!("Detail {i}"),
                    &format!("Memory summary entry number {i} with enough tokens"),
                    &[format!("Kw_{i}")],
                    None,
                    None,
                    1024,
                    18,
                )
                .unwrap();
            ids.push(m.id);
        }
        // Tombstone 2 of 4 -> 50% dead keywords & dirty sealed blocks!
        assert!(store
            .tombstone_memory("ns", ids[0], MemoryStatus::Deleted)
            .unwrap());
        assert!(store
            .tombstone_memory("ns", ids[1], MemoryStatus::Superseded)
            .unwrap());

        let rep = store
            .compact("ns", "model-v2", 0.15, 0.20, 1024, 18)
            .unwrap();
        assert_eq!(rep.removed_dead_keywords, 2);
        assert!(rep.rebuilt_keyword_blocks >= 1);
        assert!(rep.compacted_summary_blocks >= 1);
        assert!(rep.model_version_switched);

        let st = store.stats("ns", "model-v2", 4096).unwrap();
        assert_eq!(st.active_memories, 2);
        assert_eq!(st.total_keywords, 2);
        assert_eq!(st.dead_keywords, 0);
        // Surviving memories still intact & searchable
        assert!(store.get_memory("ns", ids[2]).is_ok());
        assert!(store.get_memory("ns", ids[3]).is_ok());
        let blocks = store.list_blocks("ns", BlockKind::Summary, 100, 0.25).unwrap();
        assert!(blocks.iter().all(|b| b.kv_model_version == "model-v2"));
    }

    #[test]
    fn hit_rate_sliding_window_and_feedback_jsonl_export() {
        let store = MemoryStore::open_in_memory().unwrap();
        let (m1, _, _) = store
            .insert_memory(
                "ns",
                "v1",
                "Hot block memory",
                "Hot block memory summary with tokens to seal",
                &["HotKw".into()],
                None,
                None,
                1024,
                16,
            )
            .unwrap();
        let (m2, _, _) = store
            .insert_memory(
                "ns",
                "v1",
                "Cold block memory",
                "Cold block memory summary with tokens to seal",
                &["ColdKw".into()],
                None,
                None,
                1024,
                16,
            )
            .unwrap();
        let (_m3, _, _) = store
            .insert_memory(
                "ns",
                "v1",
                "Active tail memory",
                "Active tail summary",
                &["TailKw".into()],
                None,
                None,
                1024,
                200,
            )
            .unwrap();

        // Hit m1 in 4 queries, m2 in 0 queries
        for _ in 0..4 {
            store.record_query_hits("ns", &[m1.id]).unwrap();
        }
        let sblocks = store.list_blocks("ns", BlockKind::Summary, 10, 0.25).unwrap();
        let b1 = sblocks.iter().find(|b| b.block_id == m1.summary_block_id).unwrap();
        let b2 = sblocks.iter().find(|b| b.block_id == m2.summary_block_id).unwrap();
        assert!(
            b1.recent_hit_rate > b2.recent_hit_rate,
            "hotter sealed block must have higher recent_hit_rate"
        );
        assert!((b1.recent_hit_rate - 1.0).abs() < 1e-4);

        // Feedback recording + JSONL export
        store
            .record_feedback("ns", "query 1", &["HotKw".into()], m1.id, true)
            .unwrap();
        store
            .record_feedback("ns", "query 2", &["ColdKw".into()], m2.id, false)
            .unwrap();
        let jsonl = store.export_feedback_jsonl("ns").unwrap();
        let lines: Vec<&str> = jsonl.lines().collect();
        assert_eq!(lines.len(), 2);
        let row0: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
        let row1: serde_json::Value = serde_json::from_str(lines[1]).unwrap();
        assert_eq!(row0["adopted"], true);
        assert_eq!(row1["adopted"], false);
        assert_eq!(row0["memory_id"], m1.id);
    }

    #[test]
    fn concurrent_multithreaded_sqlite_stress_test() {
        let path = temp_db_path("mt_stress");
        let store = Arc::new(MemoryStore::open(&path).unwrap());

        let mut threads = Vec::new();
        for tid in 0..12usize {
            let st = store.clone();
            threads.push(std::thread::spawn(move || {
                for j in 0..15usize {
                    let (rec, _, _) = st
                        .insert_memory(
                            "stress",
                            "v1",
                            &format!("Thread {tid} iteration {j} full detail content."),
                            &format!("Thread {tid} iter {j} summary."),
                            &[format!("Thread_{tid}"), format!("SharedTopic_{}", j % 5)],
                            Some(&format!("sess_{tid}")),
                            Some("2026-12-17"),
                            256,
                            256,
                        )
                        .unwrap();
                    let hits = st
                        .lookup_memories_by_keywords(
                            "stress",
                            &[],
                            &[format!("Thread_{tid}")],
                        )
                        .unwrap();
                    assert!(!hits.is_empty());
                    if j % 5 == 0 {
                        st.record_query_hits("stress", &[rec.id]).unwrap();
                    }
                    if j == 14 {
                        assert!(st
                            .tombstone_memory("stress", rec.id, MemoryStatus::Deleted)
                            .unwrap());
                    }
                }
            }));
        }

        for th in threads {
            th.join().expect("worker thread must not panic");
        }

        let stats = store.stats("stress", "v1", 4096).unwrap();
        // 12 threads * 15 inserts = 180 total, 12 tombstoned => 168 active
        assert_eq!(stats.active_memories, 168);
        assert_eq!(stats.tombstoned_memories, 12);
        cleanup_db(&path);
    }

    #[test]
    fn open_auto_creates_parent_dirs_and_expands_nested_tilde_paths() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "haro_nested_dir_test_{}_{nanos}",
            std::process::id()
        ));
        let nested_db = root.join("sub").join("deep").join("memory.db");
        assert!(!root.exists());

        let store = MemoryStore::open(&nested_db).unwrap();
        assert!(nested_db.is_file());
        drop(store);
        let _ = std::fs::remove_dir_all(&root);

        // Cross-platform nested tilde path normalization (both `/` and `\` segments)
        let win_home = Path::new(r"C:\Users\Alice");
        assert_eq!(
            expand_tilde_with_home("~/.haro/data/memory.db", Some(win_home)),
            win_home.join(".haro").join("data").join("memory.db")
        );
        assert_eq!(
            expand_tilde_with_home(r"~\.haro\memory.db", Some(win_home)),
            win_home.join(".haro").join("memory.db")
        );
    }

    #[test]
    fn schema_exposes_reserved_domain_id_and_domain_routes_table() {
        let store = MemoryStore::open_in_memory().unwrap();
        let (rec, _, _) = store
            .insert_memory(
                "default",
                "v1",
                "Sample memory with default NULL domain_id.",
                "Sample summary.",
                &["sample".into()],
                None,
                None,
                4096,
                4096,
            )
            .unwrap();

        let conn = store.conn.lock().unwrap();
        let domain_id: Option<String> = conn
            .query_row(
                "SELECT domain_id FROM memories WHERE id = ?1",
                params![rec.id],
                |r| r.get(0),
            )
            .unwrap();
        assert!(domain_id.is_none());

        let routes_table_exists: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'domain_routes'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(routes_table_exists, 1);
    }

    #[test]
    fn list_active_memories_paginates_and_skips_tombstones() {
        let store = MemoryStore::open_in_memory().unwrap();
        let (r1, _, _) = store
            .insert_memory("ns", "v1", "Detail 1", "Summary 1", &["k1".into()], None, None, 4096, 4096)
            .unwrap();
        let (r2, _, _) = store
            .insert_memory("ns", "v1", "Detail 2", "Summary 2", &["k2".into()], None, None, 4096, 4096)
            .unwrap();
        let (r3, _, _) = store
            .insert_memory("ns", "v1", "Detail 3", "Summary 3", &["k3".into()], None, None, 4096, 4096)
            .unwrap();
        let _ = store
            .insert_memory("other", "v1", "Other", "Other", &["ko".into()], None, None, 4096, 4096)
            .unwrap();

        assert!(store.tombstone_memory("ns", r2.id, MemoryStatus::Deleted).unwrap());

        assert!(store.list_active_memories("ns", 0, 0).unwrap().is_empty());
        let page1 = store.list_active_memories("ns", 1, 0).unwrap();
        assert_eq!(page1.len(), 1);
        assert_eq!(page1[0].id, r3.id);
        assert_eq!(page1[0].keywords, vec!["k3"]);

        let page2 = store.list_active_memories("ns", 10, 1).unwrap();
        assert_eq!(page2.len(), 1);
        assert_eq!(page2[0].id, r1.id);
        assert_eq!(page2[0].keywords, vec!["k1"]);
    }

    #[test]
    fn backup_to_creates_consistent_wal_snapshot_and_guards_invalid_paths() {
        let src_path = temp_db_path("backup_src");
        let dst_path = temp_db_path("backup_dst");
        let store = MemoryStore::open(&src_path).unwrap();
        let (r1, _, _) = store
            .insert_memory(
                "default",
                "v1",
                "Persistent fact for WAL hot backup.",
                "WAL backup summary.",
                &["SQLite".into(), "WAL".into()],
                Some("sess_1"),
                Some("2026-12-18"),
                4096,
                4096,
            )
            .unwrap();

        // Guardrails: empty path, directory path, and live DB + WAL/SHM/journal sidecars are rejected
        assert!(store.backup_to("").is_err());
        assert!(store.backup_to(std::env::temp_dir()).is_err());
        assert!(store.backup_to(&src_path).is_err());
        assert!(store.backup_to(format!("{}-wal", src_path.display())).is_err());
        assert!(store.backup_to(format!("{}-shm", src_path.display())).is_err());
        assert!(store
            .backup_to(format!("{}-journal", src_path.display()))
            .is_err());

        // Hot-backup while live DB is still open in WAL mode
        store.backup_to(&dst_path).unwrap();
        // Overwriting an existing backup file atomically also succeeds
        store.backup_to(&dst_path).unwrap();

        let restored = MemoryStore::open(&dst_path).unwrap();
        let listed = restored.list_active_memories("default", 10, 0).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, r1.id);
        assert_eq!(listed[0].detail_content, "Persistent fact for WAL hot backup.");
        assert_eq!(listed[0].keywords, vec!["SQLite", "WAL"]);

        drop(restored);
        drop(store);
        cleanup_db(&src_path);
        cleanup_db(&dst_path);
    }

    #[test]
    fn forward_migrates_v03_db_without_memory_kind_or_subject() {
        let path = temp_db_path("migrate_v03_to_v04");
        {
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch(
                "CREATE TABLE blocks (
                    block_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    namespace TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    status TEXT NOT NULL,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    created_at INTEGER NOT NULL,
                    kv_model_version TEXT NOT NULL,
                    kv_tier TEXT NOT NULL
                );
                CREATE TABLE memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    uuid TEXT,
                    namespace TEXT NOT NULL,
                    domain_id TEXT,
                    detail_content TEXT NOT NULL,
                    detail_tokens INTEGER NOT NULL,
                    summary_content TEXT NOT NULL,
                    summary_tokens INTEGER NOT NULL,
                    summary_block_id INTEGER NOT NULL,
                    source_id TEXT,
                    event_time TEXT,
                    status TEXT NOT NULL DEFAULT 'active',
                    access_count INTEGER NOT NULL DEFAULT 0,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                );
                INSERT INTO blocks(block_id, namespace, kind, status, total_tokens, created_at, kv_model_version, kv_tier)
                VALUES (1, 'default', 'summary', 'active', 20, 1000, 'v1', 'host_ram');
                INSERT INTO memories(id, uuid, namespace, detail_content, detail_tokens, summary_content, summary_tokens, summary_block_id, status, access_count, created_at, updated_at)
                VALUES (1, 'legacy-uuid-1', 'default', 'Legacy episodic fact', 5, 'Legacy summary', 3, 1, 'active', 0, 1000, 1000);",
            )
            .unwrap();
        }

        let store = MemoryStore::open(&path).unwrap();
        let legacy = store.get_memory("default", 1).unwrap();
        assert_eq!(legacy.memory_kind, MemoryKind::Episodic);
        assert_eq!(legacy.subject, None);

        // Now insert a Profile memory into the migrated DB
        let limits = BlockTokenLimits {
            keyword: 4096,
            summary: 4096,
            profile: 4096,
        };
        let (prof, _, _) = store
            .insert_memory_typed(
                "default",
                "v1",
                MemoryKind::Profile,
                Some("me"),
                "User prefers Rust.",
                "Prefers Rust.",
                &["Rust".into()],
                Some("s_prof"),
                None,
                limits,
            )
            .unwrap();
        assert_eq!(prof.memory_kind, MemoryKind::Profile);
        assert_eq!(prof.subject.as_deref(), Some("user"));

        drop(store);
        cleanup_db(&path);
    }

    #[test]
    fn profile_blocks_vram_to_hostram_sealing_compaction_fresh_block_id_and_subject_queries() {
        let store = MemoryStore::open_in_memory().unwrap();
        // Force small profile block limit so sealing happens cleanly across 2 profile blocks
        let limits = BlockTokenLimits {
            keyword: 4096,
            summary: 4096,
            profile: 40,
        };

        let (p1, _, _) = store
            .insert_memory_typed(
                "ns",
                "m1",
                MemoryKind::Profile,
                Some("I"),
                "User prefers dark mode and concise replies.",
                "Prefers dark mode and concise replies in CLI tools.",
                &["dark mode".into(), "CLI".into()],
                Some("sess_1"),
                Some("2026-01-01"),
                limits,
            )
            .unwrap();
        assert_eq!(p1.memory_kind, MemoryKind::Profile);
        assert_eq!(p1.subject.as_deref(), Some("user"));

        let (p2, _, _) = store
            .insert_memory_typed(
                "ns",
                "m1",
                MemoryKind::Profile,
                Some("John"),
                "John works at Meta and loves classical music.",
                "John works at Meta and enjoys Vivaldi classical music.",
                &["John".into(), "Meta".into(), "classical music".into()],
                Some("sess_1"),
                Some("2026-01-02"),
                limits,
            )
            .unwrap();
        assert_eq!(p2.subject.as_deref(), Some("John"));

        let (p3, _, _) = store
            .insert_memory_typed(
                "ns",
                "m1",
                MemoryKind::Profile,
                Some("John"),
                "John has a golden retriever named Max.",
                "John owns a golden retriever dog named Max.",
                &["John".into(), "Max".into()],
                Some("sess_2"),
                Some("2026-01-03"),
                limits,
            )
            .unwrap();

        // Also insert an episodic memory sharing source_id "sess_1"
        let (e1, _, _) = store
            .insert_memory_typed(
                "ns",
                "m1",
                MemoryKind::Episodic,
                None,
                "Episodic event in sess_1.",
                "Episodic event in sess_1.",
                &["event".into()],
                Some("sess_1"),
                Some("2026-01-01"),
                limits,
            )
            .unwrap();

        // fetch_active_memories_by_source_id MUST filter memory_kind = 'episodic' only!
        let ep_sess1 = store
            .fetch_active_memories_by_source_id("ns", "sess_1", 10)
            .unwrap();
        assert_eq!(ep_sess1.len(), 1);
        assert_eq!(ep_sess1[0].id, e1.id);

        // Verify profile block tiers: sealed profile blocks are HostRam (never Disk), active is Vram
        let pblocks = store
            .list_blocks("ns", BlockKind::Profile, 100, 0.25)
            .unwrap();
        assert!(pblocks.len() >= 2, "expected multiple profile blocks");
        for b in &pblocks {
            if b.status == BlockStatus::Sealed {
                assert_eq!(b.kv_tier, StorageTier::HostRam);
            } else {
                assert_eq!(b.kv_tier, StorageTier::Vram);
            }
        }

        // Verify non-subject vs subject-only overlap in lookup_active_profiles_by_keywords
        let subj_only = store
            .lookup_active_profiles_by_keywords("ns", &["John".into()])
            .unwrap();
        assert_eq!(subj_only.len(), 2);
        for (_, total_ov, non_subj_ov) in &subj_only {
            assert_eq!(*total_ov, 1);
            assert_eq!(*non_subj_ov, 0, "matching only subject must give non_subj_ov=0");
        }
        let non_subj = store
            .lookup_active_profiles_by_keywords("ns", &["John".into(), "Meta".into()])
            .unwrap();
        let meta_hit = non_subj.iter().find(|(r, _, _)| r.id == p2.id).unwrap();
        assert_eq!(meta_hit.1, 2);
        assert_eq!(meta_hit.2, 1);

        // Verify case-insensitive SQL Subject-Profile Join
        let john_profs = store
            .fetch_active_profiles_by_subjects("ns", &["john".into()], 10)
            .unwrap();
        assert_eq!(john_profs.len(), 2);
        assert!(john_profs.iter().any(|r| r.id == p2.id));
        assert!(john_profs.iter().any(|r| r.id == p3.id));

        // Tombstone p2 -> profiles_in_block MUST still include p2 for byte-prefix KV immutability,
        // while fetch_active_profiles_by_subject excludes p2!
        let old_p2_block = p2.summary_block_id;
        store
            .tombstone_memory("ns", p2.id, MemoryStatus::Superseded)
            .unwrap();
        let raw_in_block = store.profiles_in_block("ns", old_p2_block).unwrap();
        assert!(
            raw_in_block.iter().any(|(id, _, _, _)| *id == p2.id),
            "profiles_in_block must keep tombstoned rows until compaction to preserve KV prefix"
        );
        let active_john = store
            .fetch_active_profiles_by_subject("ns", "john", 10)
            .unwrap();
        assert_eq!(active_john.len(), 1);
        assert_eq!(active_john[0].id, p3.id);

        // Record query hits on p3 & compact with low threshold -> dirty profile block gets fresh block_id!
        let old_p3_block = p3.summary_block_id;
        store.record_query_hits("ns", &[p3.id]).unwrap();
        // Also tombstone p1 to ensure a block with mixed active/dead or 100% dead compacts cleanly
        let (p4, _, _) = store
            .insert_memory_typed(
                "ns",
                "m1",
                MemoryKind::Profile,
                Some("user"),
                "User prefers Vim keybindings.",
                "Prefers Vim keybindings.",
                &["Vim".into()],
                None,
                None,
                BlockTokenLimits {
                    keyword: 4096,
                    summary: 4096,
                    profile: 4096,
                },
            )
            .unwrap();
        let shared_block_before = p4.summary_block_id;
        // Insert another profile into the same active block, then tombstone p4 so the block has 50% dead ratio!
        let (p5, _, _) = store
            .insert_memory_typed(
                "ns",
                "m1",
                MemoryKind::Profile,
                Some("user"),
                "User prefers Neovim over VSCode.",
                "Prefers Neovim.",
                &["Neovim".into()],
                None,
                None,
                BlockTokenLimits {
                    keyword: 4096,
                    summary: 4096,
                    profile: 4096,
                },
            )
            .unwrap();
        assert_eq!(p5.summary_block_id, shared_block_before);
        store.record_query_hits("ns", &[p5.id]).unwrap();
        store
            .tombstone_memory("ns", p4.id, MemoryStatus::Deleted)
            .unwrap();

        let rep = store.compact("ns", "m1", 0.9, 0.25, 4096, 4096).unwrap();
        assert!(
            rep.compacted_profile_blocks >= 2,
            "both dirty sealed and dirty active profile blocks must compact"
        );
        // Active compacted block MUST have a strictly fresh block_id (> shared_block_before)
        let p5_after = store.get_memory("ns", p5.id).unwrap();
        assert!(
            p5_after.summary_block_id > shared_block_before,
            "compaction must reallocate fresh block_id so prefix_cache_key never aliases stale KV"
        );
        let p3_after = store.get_memory("ns", p3.id).unwrap();
        assert!(
            p3_after.summary_block_id >= old_p3_block,
            "compaction keeps clean blocks intact and reallocates dirty blocks to fresh IDs"
        );

        // Verify EngineStats profile counters & count_active_hits_for_keywords
        let st = store.stats("ns", "m1", 1024).unwrap();
        assert_eq!(st.profile_memories, 3); // p1, p3, p5
        assert!(st.profile_blocks_active + st.profile_blocks_sealed >= 2);

        let kw_ids: Vec<i64> = store
            .list_blocks("ns", BlockKind::Keyword, 100, 0.25)
            .unwrap()
            .into_iter()
            .flat_map(|b| store.keywords_in_block("ns", b.block_id).unwrap())
            .filter(|k| k.text.eq_ignore_ascii_case("John"))
            .map(|k| k.kw_id)
            .collect();
        let counts = store.count_active_hits_for_keywords("ns", &kw_ids).unwrap();
        assert_eq!(counts[&kw_ids[0]], 1, "tombstoned p2 must not be counted in active hits");

        // Verify block_hits migrated to reallocated active profile block, old block deleted,
        // and Active/Vram metadata preserved!
        let blocks_after = store
            .list_blocks("ns", BlockKind::Profile, 100, 0.25)
            .unwrap();
        assert!(
            !blocks_after.iter().any(|b| b.block_id == shared_block_before),
            "old compacted block_id must be deleted"
        );
        let p5_blk = blocks_after
            .iter()
            .find(|b| b.block_id == p5_after.summary_block_id)
            .expect("reallocated active profile block must exist");
        assert_eq!(p5_blk.status, BlockStatus::Active);
        assert_eq!(p5_blk.kv_tier, StorageTier::Vram);
        assert!(
            p5_blk.recent_hit_rate > 0.25,
            "block_hits must migrate to reallocated block_id (rate={})",
            p5_blk.recent_hit_rate
        );

        // Verify mixed active + dead SEALED profile block reallocates fresh block_id preserving Sealed/HostRam,
        // AND model_version_switched is true even when Steps 1-2 replace 100% of old blocks (remaining_outdated == 0)!
        let sealed_store = MemoryStore::open_in_memory().unwrap();
        let tight_limits = BlockTokenLimits {
            keyword: 4096,
            summary: 4096,
            profile: 44, // sp1 (22 tok) + sp2 (22 tok) = 44 >= 44 -> seals immediately on sp2 with 0 extra blocks!
        };
        let (sp1, _, _) = sealed_store
            .insert_memory_typed(
                "ns2",
                "m1",
                MemoryKind::Profile,
                Some("Élodie"),
                "Élodie plays jazz piano.",
                "Élodie plays jazz piano.",
                &["Élodie".into()],
                None,
                None,
                tight_limits,
            )
            .unwrap();
        let (sp2, _, sealed_bid) = sealed_store
            .insert_memory_typed(
                "ns2",
                "m1",
                MemoryKind::Profile,
                Some("Élodie"),
                "Élodie lives in Lyon.",
                "Élodie lives in Lyon.",
                &["Lyon".into()],
                None,
                None,
                tight_limits,
            )
            .unwrap();
        assert_eq!(
            sp1.summary_block_id, sp2.summary_block_id,
            "sp1 and sp2 should share one sealed profile block"
        );
        let sealed_old_bid = sp1.summary_block_id;
        assert_eq!(
            sealed_bid,
            Some(sealed_old_bid),
            "sp2 should seal the shared profile block directly so ns2 has zero uncompacted m1 blocks"
        );
        // Verify Unicode accented proper noun matches both SQLite LOWER(subject) queries!
        let elodie_single = sealed_store
            .fetch_active_profiles_by_subject("ns2", "Élodie", 10)
            .unwrap();
        assert_eq!(elodie_single.len(), 2);
        let elodie_multi = sealed_store
            .fetch_active_profiles_by_subjects("ns2", &["Élodie".into()], 10)
            .unwrap();
        assert_eq!(elodie_multi.len(), 2);

        // Tombstone sp1 (50% dead keywords AND 50% dead profile block -> Steps 1-2 replace ALL m1 blocks!)
        sealed_store
            .tombstone_memory("ns2", sp1.id, MemoryStatus::Deleted)
            .unwrap();
        let rep2 = sealed_store
            .compact("ns2", "m2", 0.2, 0.25, 4096, 4096)
            .unwrap();
        assert_eq!(rep2.rebuilt_keyword_blocks, 1);
        assert_eq!(rep2.compacted_profile_blocks, 1);
        assert!(
            rep2.model_version_switched,
            "model_version_switched must be true even when Steps 1-2 replaced 100% of old blocks"
        );
        let sp2_after = sealed_store.get_memory("ns2", sp2.id).unwrap();
        assert!(sp2_after.summary_block_id > sealed_old_bid);
        let sealed_blk_after = sealed_store
            .list_blocks("ns2", BlockKind::Profile, 100, 0.25)
            .unwrap()
            .into_iter()
            .find(|b| b.block_id == sp2_after.summary_block_id)
            .unwrap();
        assert_eq!(sealed_blk_after.status, BlockStatus::Sealed);
        assert_eq!(sealed_blk_after.kv_tier, StorageTier::HostRam);
    }

    #[test]
    fn consolidation_batch_atomic_toctou_redaction_guard_and_keyword_hit_helpers() {
        let store = MemoryStore::open_in_memory().unwrap();
        let limits = BlockTokenLimits {
            keyword: 4096,
            summary: 4096,
            profile: 4096,
        };
        assert_eq!(store.count_active_memories("ns1").unwrap(), 0);

        // Short-circuit on empty batch
        let empty = store
            .apply_consolidation_batch_atomic("ns1", "m1", &[], &[], limits)
            .unwrap();
        assert!(empty.inserted.is_empty() && empty.superseded.is_empty() && empty.forgotten.is_empty());

        // Seed 3 records in ns1 and 1 in ns2
        let (r1, _, _) = store
            .insert_memory_typed(
                "ns1",
                "m1",
                MemoryKind::Profile,
                Some("user"),
                "User lives in Shanghai and likes tea.",
                "Lives in Shanghai, likes tea.",
                &["Shanghai".into(), "tea".into()],
                Some("s1"),
                Some("2026-01-01"),
                limits,
            )
            .unwrap();
        let (r2, _, _) = store
            .insert_memory_typed(
                "ns1",
                "m1",
                MemoryKind::Episodic,
                None,
                "User visited Kyoto.",
                "Visited Kyoto.",
                &["Kyoto".into(), "tea".into()],
                Some("s2"),
                Some("2026-01-02"),
                limits,
            )
            .unwrap();
        let (r3, _, _) = store
            .insert_memory_typed(
                "ns1",
                "m1",
                MemoryKind::Profile,
                Some("user"),
                "Phone is 1380000 and loves Rust.",
                "Phone 1380000, loves Rust.",
                &["1380000".into(), "Rust".into()],
                Some("s3"),
                Some("2026-01-03"),
                limits,
            )
            .unwrap();
        let (other_ns, _, _) = store
            .insert_memory_typed(
                "ns2",
                "m1",
                MemoryKind::Episodic,
                None,
                "Other tenant record.",
                "Other tenant.",
                &["Kyoto".into()],
                None,
                None,
                limits,
            )
            .unwrap();
        assert_eq!(store.count_active_memories("ns1").unwrap(), 3);

        // Lookup keyword hits + block overlap
        let kw_blocks = store.list_blocks("ns1", BlockKind::Keyword, 100, 0.25).unwrap();
        let kws = store.keywords_in_block("ns1", kw_blocks[0].block_id).unwrap();
        let tea_id = kws
            .iter()
            .find(|k| k.text.eq_ignore_ascii_case("tea"))
            .unwrap()
            .kw_id;
        let kyoto_id = kws
            .iter()
            .find(|k| k.text.eq_ignore_ascii_case("kyoto"))
            .unwrap()
            .kw_id;
        let hits = store
            .lookup_memory_keyword_hits("ns1", &[tea_id, kyoto_id])
            .unwrap();
        let hit_r2 = hits.iter().find(|(m, _)| m.id == r2.id).unwrap();
        assert_eq!(hit_r2.1.len(), 2);
        let blk_ov = store
            .block_keyword_id_overlap("ns1", &[tea_id, kyoto_id])
            .unwrap();
        assert_eq!(blk_ov.get(&r2.summary_block_id).copied(), Some(2));

        // Concurrent deletion of r3 BEFORE redaction commits -> TOCTOU guard MUST refuse to resurrect!
        store
            .tombstone_memory("ns1", r3.id, MemoryStatus::Deleted)
            .unwrap();
        let redact_item = PreparedMemory {
            memory_kind: MemoryKind::Profile,
            subject: Some("user".into()),
            detail: "User loves Rust.".into(),
            summary: "Loves Rust.".into(),
            keywords: vec!["Rust".into()],
        };
        let add_item = PreparedMemory {
            memory_kind: MemoryKind::Profile,
            subject: Some("user".into()),
            detail: "User lives in Hangzhou and likes tea.".into(),
            summary: "Lives in Hangzhou, likes tea.".into(),
            keywords: vec!["Hangzhou".into(), "tea".into()],
        };
        let writes = [
            StagedWindowWrite {
                item: &add_item,
                source_id: Some("s4"),
                event_time: Some("2026-02-01"),
                supersede_ids: &[r1.id],
                is_redaction: false,
                merge_fallback: None,
                merge_fallback_event_time: None,
            },
            StagedWindowWrite {
                item: &redact_item,
                source_id: Some("s3"),
                event_time: Some("2026-01-03"),
                supersede_ids: &[r3.id],
                is_redaction: true,
                merge_fallback: None,
                merge_fallback_event_time: None,
            },
        ];
        // Also try forgetting r1 (already superseded) and other_ns (wrong namespace) + r2 (valid)
        let batch = store
            .apply_consolidation_batch_atomic(
                "ns1",
                "m1",
                &writes,
                &[r1.id, r2.id, other_ns.id],
                limits,
            )
            .unwrap();
        assert_eq!(
            batch.inserted.len(),
            1,
            "redaction whose target was concurrently deleted must NOT insert a resurrected active record"
        );
        assert_eq!(batch.superseded.len(), 1);
        assert_eq!(batch.superseded[0].0, r1.id);
        assert_eq!(batch.forgotten.len(), 1);
        assert_eq!(batch.forgotten[0].0, r2.id);
        assert_eq!(store.count_active_memories("ns1").unwrap(), 1);
        assert_eq!(store.count_active_memories("ns2").unwrap(), 1);
    }

    #[test]
    fn lookup_active_memories_by_date_ranges_filters_dates_and_tombstones() {
        let store = MemoryStore::open_in_memory().unwrap();
        let limits = BlockTokenLimits {
            keyword: 4096,
            summary: 4096,
            profile: 4096,
        };
        let (m1, _, _) = store
            .insert_memory_typed(
                "ns1",
                "m1",
                MemoryKind::Episodic,
                None,
                "May event.",
                "May event.",
                &["may".into()],
                Some("s1"),
                Some("2023-05-10"),
                limits,
            )
            .unwrap();
        let (m2, _, _) = store
            .insert_memory_typed(
                "ns1",
                "m1",
                MemoryKind::Episodic,
                None,
                "Deleted May event.",
                "Deleted May event.",
                &["may".into()],
                Some("s2"),
                Some("2023-05-12"),
                limits,
            )
            .unwrap();
        let (_m3, _, _) = store
            .insert_memory_typed(
                "ns1",
                "m1",
                MemoryKind::Episodic,
                None,
                "October event.",
                "October event.",
                &["oct".into()],
                Some("s3"),
                Some("2023-10-01"),
                limits,
            )
            .unwrap();
        store
            .tombstone_memory("ns1", m2.id, MemoryStatus::Deleted)
            .unwrap();

        let ranges = crate::calendar::extract_query_date_ranges("What happened in May 2023?");
        let hits = store
            .lookup_active_memories_by_date_ranges("ns1", &ranges, 10)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, m1.id);

        // Extreme i64 range bounds must never overflow or panic
        let extreme = store
            .lookup_active_memories_by_date_ranges("ns1", &[(i64::MIN, i64::MAX)], 10)
            .unwrap();
        assert_eq!(extreme.len(), 2);

        // Empty or `:memory:` path MUST be rejected by `MemoryStore::open` (prevents silent ephemeral DBs)
        assert!(MemoryStore::open("").is_err());
        assert!(MemoryStore::open("   ").is_err());
        assert!(MemoryStore::open(":memory:").is_err());

        // Atomic MERGE TOCTOU guard: if a MERGE target was concurrently deleted before commit,
        // `apply_consolidation_batch_atomic` MUST insert `merge_fallback` instead of resurrected merged text!
        let merged_item = PreparedMemory {
            memory_kind: MemoryKind::Profile,
            subject: Some("user".into()),
            detail: "User's SECRET_OLD_PHONE is 555-1234 and likes oolong tea.".into(),
            summary: "Old phone 555-1234 and likes oolong tea.".into(),
            keywords: vec!["oolong".into()],
        };
        let fallback_item = PreparedMemory {
            memory_kind: MemoryKind::Profile,
            subject: Some("user".into()),
            detail: "User likes oolong tea.".into(),
            summary: "Likes oolong tea.".into(),
            keywords: vec!["oolong".into()],
        };
        let toctou_write = [StagedWindowWrite {
            item: &merged_item,
            source_id: Some("s_merge"),
            event_time: Some("2023-06-01"),
            supersede_ids: &[m2.id], // m2 was already tombstoned!
            is_redaction: false,
            merge_fallback: Some(&fallback_item),
            merge_fallback_event_time: None,
        }];
        let res = store
            .apply_consolidation_batch_atomic("ns1", "m1", &toctou_write, &[], limits)
            .unwrap();
        assert_eq!(res.inserted.len(), 1);
        assert!(
            !res.inserted[0].0.detail_content.contains("SECRET_OLD_PHONE"),
            "concurrently deleted target content must NEVER be resurrected via stale MERGE"
        );
        assert!(res.inserted[0].0.detail_content.contains("oolong tea"));
        assert_eq!(
            res.inserted[0].0.event_time, None,
            "TOCTOU MERGE->ADD fallback must preserve candidate's original event_time"
        );
    }
}
