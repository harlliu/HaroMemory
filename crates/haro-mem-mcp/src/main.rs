use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use clap::Parser;
use haro_mem_core::{HaroEngine, MemoryKind, RememberRequest, SessionTurn};
use haro_mem_mcp::{resolve_config, ConfigOverrides, OpenAiCompatBackend};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::Mutex;
use tokio::task::JoinSet;

#[derive(Parser)]
#[command(
    name = "haro-mcp",
    version,
    about = "MCP (Model Context Protocol) stdio server for HaroMemory hierarchical prefix-KV-cached memory"
)]
struct Args {
    /// Optional JSON configuration file path (defaults to ~/.haro/config.json if present)
    #[arg(long, short = 'c')]
    config: Option<PathBuf>,

    /// Path to SQLite memory database file (overrides config file & HARO_DB)
    #[arg(long)]
    db: Option<PathBuf>,

    /// OpenAI-compatible LLM endpoint (overrides config file & HARO_BASE_URL)
    #[arg(long)]
    base_url: Option<String>,

    /// Optional Bearer API key (overrides config file & HARO_API_KEY)
    #[arg(long)]
    api_key: Option<String>,

    /// Model used for 3-layer memory extraction on write (overrides config file & HARO_WRITER_MODEL)
    #[arg(long)]
    writer_model: Option<String>,

    /// Lightweight comparison model used for keyword routing & fallback scan (overrides config file & HARO_COMPARE_MODEL)
    #[arg(long)]
    compare_model: Option<String>,

    /// Multi-tenant / multi-agent isolation namespace (overrides config file & HARO_NAMESPACE)
    #[arg(long)]
    namespace: Option<String>,

    /// Fallback traversal mode: "full" or "early-stop" (overrides config file & HARO_FALLBACK_MODE)
    #[arg(long)]
    fallback_mode: Option<String>,

    /// Whether to disable reasoning/thinking mode (`chat_template_kwargs: {enable_thinking: false}` or DeepSeek `thinking: {type: "disabled"}`; auto-disabled if unsupported)
    #[arg(long)]
    disable_thinking: Option<bool>,

    /// Optional shared directory for multi-device single-writer Op-Log sync (overrides config file & HARO_SYNC_DIR)
    #[arg(long)]
    sync_dir: Option<String>,

    /// Optional unique device/agent ID for Op-Log ownership (overrides config file & HARO_DEVICE_ID)
    #[arg(long)]
    device_id: Option<String>,
}

impl From<&Args> for ConfigOverrides {
    fn from(args: &Args) -> Self {
        Self {
            config: args.config.clone(),
            db: args.db.clone(),
            base_url: args.base_url.clone(),
            api_key: args.api_key.clone(),
            writer_model: args.writer_model.clone(),
            compare_model: args.compare_model.clone(),
            namespace: args.namespace.clone(),
            fallback_mode: args.fallback_mode.clone(),
            disable_thinking: args.disable_thinking,
            sync_dir: args.sync_dir.clone(),
            device_id: args.device_id.clone(),
        }
    }
}

const KNOWN_TOOLS: &[&str] = &[
    "haro_remember",
    "haro_remember_structured",
    "haro_recall",
    "haro_update",
    "haro_forget",
    "haro_list",
    "haro_sync",
    "haro_stats",
    "haro_compact",
];

const SERVER_INSTRUCTIONS: &str = "\
HaroMemory provides persistent long-term memory across conversations. Use it proactively without waiting for the user to ask:

1. PROACTIVE RECALL (`haro_recall` / `haro_list`):
   - Call `haro_recall` automatically at the start of a new conversation or task whenever prior context could help.
   - Call whenever the user references past work, projects, preferences, environment setup, deadlines, decisions, or says things like 'as before', 'my setup', or 'continue'.
   - Keep `query` focused on the key entities, topic, or question.
   - Use `haro_list` when inspecting recent memories chronologically or auditing stored memories.

2. PROACTIVE REMEMBER (`haro_remember_structured` / `haro_remember`):
   - Save durable, cross-session facts automatically when they emerge: user preferences & habits, technical/architecture decisions, project conventions & paths, recurring environment caveats/workarounds, key milestones/deadlines, and user corrections.
   - Prefer `haro_remember_structured` (~1ms, zero extra LLM call) when you have already distilled a single clear, non-conflicting fact into `detail`, `summary`, and crisp atomic `keywords`. Set `memory_kind: 'profile'` (with optional `subject`, defaulting to `'user'`) for enduring user preferences, rules, constraints, environment setups, or persona traits; use `memory_kind: 'episodic'` (default) for dated events, milestones, and debugging logs.
   - Use `haro_remember` for raw multi-turn transcripts, dense notes with multiple facts, or updates that may conflict with earlier memories (runs automatic dual-stream profile + episodic extraction & conflict resolution; include `session_time` when known).

3. PROACTIVE MAINTENANCE & SYNC (`haro_update` / `haro_forget` / `haro_sync`):
   - When the user revises, corrects, or supersedes a previously recalled memory, immediately call `haro_update` (or `haro_forget` if revoked/obsolete).
   - Multi-device Op-Log sync (`sync_dir`) pulls remote updates automatically on every read/write; call `haro_sync` when you want an explicit bidirectional sync report.

4. PRIVACY & HYGIENE:
   - NEVER store secrets, API keys, passwords, tokens, private keys, or sensitive personal PII (ID numbers, bank/card details, home addresses).
   - Do not store transient one-off debugging logs or trivial chit-chat.";

fn negotiate_protocol_version(requested: Option<&str>) -> &'static str {
    match requested {
        Some("2024-11-05") => "2024-11-05",
        _ => "2025-03-26",
    }
}

fn initialize_result(requested_version: Option<&str>) -> Value {
    json!({
        "protocolVersion": negotiate_protocol_version(requested_version),
        "capabilities": {
            "tools": {}
        },
        "serverInfo": {
            "name": "haro-mem-mcp",
            "version": env!("CARGO_PKG_VERSION")
        },
        "instructions": SERVER_INSTRUCTIONS
    })
}

fn tool_definitions() -> Value {
    json!({
        "tools": [
            {
                "name": "haro_remember",
                "description": "Proactively save durable long-term memories from raw text notes (`text`) or multi-turn dialogue (`turns`) with automatic atomic extraction and conflict resolution. Call this automatically—without waiting for the user to ask—when capturing complex discussions, multiple facts, or updates that may supersede earlier memories (e.g., architectural decisions, project milestones, user preferences, environment caveats, deadlines). Always pass `session_time` when known. For a single already-distilled non-conflicting fact, prefer `haro_remember_structured` (~1ms). Never store API keys, passwords, tokens, sensitive PII, or ephemeral scratch logs.",
                "annotations": {
                    "title": "Remember (Extract & Resolve)",
                    "readOnlyHint": false,
                    "destructiveHint": false,
                    "idempotentHint": false,
                    "openWorldHint": false
                },
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "turns": {
                            "type": "array",
                            "description": "Ordered list of conversation turns (recommended when capturing multi-turn discussions).",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "role": { "type": "string", "description": "Speaker role (e.g. 'user', 'assistant', or speaker name)." },
                                    "content": { "type": "string", "description": "Message text of this turn." }
                                },
                                "required": ["role", "content"]
                            }
                        },
                        "text": {
                            "type": "string",
                            "description": "Shorthand single raw note containing one or more facts to extract (used when `turns` is omitted)."
                        },
                        "session_time": {
                            "type": "string",
                            "description": "Current or session timestamp (e.g. '2026-06-01 16:00') used to anchor relative dates like 'yesterday' or 'next month'."
                        },
                        "source_id": {
                            "type": "string",
                            "description": "Optional session/project/thread identifier linked to all extracted memories."
                        },
                        "max_memories": {
                            "type": "integer",
                            "description": "Maximum number of atomic memories to extract (default: 8)."
                        }
                    }
                }
            },
            {
                "name": "haro_remember_structured",
                "description": "Fast (~1ms, zero extra LLM call) proactive write for storing a single well-distilled long-term memory (`detail`, `summary`, `keywords`). Prefer this automatically during normal work—without waiting for the user to ask—whenever you learn one clear, durable, non-conflicting fact (e.g., a user preference, tool quirk, project convention, or workflow decision). Never store API keys, passwords, tokens, or sensitive PII.",
                "annotations": {
                    "title": "Remember Structured (Fast)",
                    "readOnlyHint": false,
                    "destructiveHint": false,
                    "idempotentHint": false,
                    "openWorldHint": false
                },
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "detail": { "type": "string", "description": "Self-contained factual detail (avoid unresolved pronouns; include concrete names, paths, numbers, or dates)." },
                        "summary": { "type": "string", "description": "Concise 1-2 sentence summary for fast screening." },
                        "keywords": {
                            "type": "array",
                            "items": { "type": "string" },
                            "description": "3-8 crisp, discriminative keywords (project names, tools, concepts, IDs) for semantic recall."
                        },
                        "memory_kind": {
                            "type": "string",
                            "enum": ["episodic", "profile"],
                            "description": "Optional memory stream: 'profile' for enduring user/entity preferences, rules, constraints, or environment setups (stored in VRAM-cached profile blocks); 'episodic' (default) for dated events and logs."
                        },
                        "subject": {
                            "type": "string",
                            "description": "Optional canonical subject entity (e.g. 'user', 'haro-mem', or a person/project name). Defaults to 'user' when memory_kind='profile'."
                        },
                        "source_id": { "type": "string", "description": "Optional session, project, or document source ID." },
                        "event_time": { "type": "string", "description": "Optional ISO or human-readable timestamp of when this fact occurred or was decided." }
                    },
                    "required": ["detail", "summary", "keywords"]
                }
            },
            {
                "name": "haro_recall",
                "description": "Proactively search and retrieve relevant long-term memories across sessions. Call this automatically—without waiting for the user to ask—at the start of a task or whenever the user mentions past projects, preferences, decisions, deadlines, local machine setup, or prior conversations. Provide a focused query with key entities or topics to look up.",
                "annotations": {
                    "title": "Recall Long-Term Memory",
                    "readOnlyHint": true,
                    "destructiveHint": false,
                    "idempotentHint": true,
                    "openWorldHint": false
                },
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Focused question, topic, or entity cues describing which past memories to retrieve."
                        }
                    },
                    "required": ["query"]
                }
            },
            {
                "name": "haro_update",
                "description": "Proactively update an existing memory by `memory_id` when the user corrects, revises, or changes a previously recalled fact, preference, or decision. Cleanly supersedes the outdated entry while keeping recall accurate.",
                "annotations": {
                    "title": "Update Memory",
                    "readOnlyHint": false,
                    "destructiveHint": false,
                    "idempotentHint": false,
                    "openWorldHint": false
                },
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "memory_id": { "type": "integer", "description": "ID of the existing memory to supersede (obtained from `haro_recall`)." },
                        "text": { "type": "string", "description": "Complete updated factual content replacing the old memory." }
                    },
                    "required": ["memory_id", "text"]
                }
            },
            {
                "name": "haro_forget",
                "description": "Delete (tombstone) an outdated, incorrect, or user-revoked memory by `memory_id` so it is immediately excluded from all future recalls. Call proactively if a recalled memory is confirmed wrong or no longer wanted.",
                "annotations": {
                    "title": "Forget Memory",
                    "readOnlyHint": false,
                    "destructiveHint": true,
                    "idempotentHint": true,
                    "openWorldHint": false
                },
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "memory_id": { "type": "integer", "description": "ID of the memory to delete (obtained from `haro_recall`)." }
                    },
                    "required": ["memory_id"]
                }
            },
            {
                "name": "haro_list",
                "description": "Browse active long-term memories in reverse chronological order (newest first) with pagination. Automatically pulls remote Op-Logs when multi-device sync is enabled. Useful for reviewing recent memories, auditing memory hygiene, or finding memory IDs without knowing exact keywords.",
                "annotations": {
                    "title": "List Recent Memories",
                    "readOnlyHint": true,
                    "destructiveHint": false,
                    "idempotentHint": true,
                    "openWorldHint": false
                },
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "limit": {
                            "type": "integer",
                            "description": "Maximum number of memories to return (1..=200, default: 20)."
                        },
                        "offset": {
                            "type": "integer",
                            "description": "Number of newest memories to skip for pagination (default: 0)."
                        }
                    }
                }
            },
            {
                "name": "haro_sync",
                "description": "Explicitly run bidirectional multi-device Op-Log synchronization (pulls newly arrived remote inserts/tombstones and exports any unexported local operations). Safe no-op when `sync_dir` is not configured.",
                "annotations": {
                    "title": "Sync Multi-Device Op-Log",
                    "readOnlyHint": false,
                    "destructiveHint": false,
                    "idempotentHint": true,
                    "openWorldHint": false
                },
                "inputSchema": {
                    "type": "object",
                    "properties": {}
                }
            },
            {
                "name": "haro_stats",
                "description": "Diagnostic tool: return memory store statistics (active memories, tombstones, keywords, summary blocks, capacity threshold). Call only when inspecting memory health or requested by the user.",
                "annotations": {
                    "title": "Memory Store Stats",
                    "readOnlyHint": true,
                    "destructiveHint": false,
                    "idempotentHint": true,
                    "openWorldHint": false
                },
                "inputSchema": {
                    "type": "object",
                    "properties": {}
                }
            },
            {
                "name": "haro_compact",
                "description": "Maintenance tool: clean dead keywords and compact dirty summary blocks during idle time. Call only when requested by the user or when `haro_stats` indicates substantial tombstones or dead keywords.",
                "annotations": {
                    "title": "Compact Memory Store",
                    "readOnlyHint": false,
                    "destructiveHint": false,
                    "idempotentHint": true,
                    "openWorldHint": false
                },
                "inputSchema": {
                    "type": "object",
                    "properties": {}
                }
            }
        ]
    })
}

fn redact_url_for_log(raw: &str) -> String {
    match reqwest::Url::parse(raw) {
        Ok(mut parsed) => {
            let _ = parsed.set_username("");
            let _ = parsed.set_password(None);
            parsed.set_query(None);
            parsed.set_fragment(None);
            parsed.into()
        }
        Err(_) => "<invalid-url>".to_string(),
    }
}

fn format_tool_error(msg: &str) -> String {
    let lower = msg.to_ascii_lowercase();
    let hint = if msg.contains("HTTP 401") || msg.contains("HTTP 403") {
        "\nHint: Authentication failed. Check `api_key` in `~/.haro/config.json` (or `HARO_API_KEY`)."
    } else if msg.contains("HTTP 402") || lower.contains("insufficient_quota") {
        "\nHint: Upstream API quota or billing limit exceeded. Check your provider account balance/quota or switch `base_url`/`api_key` in `~/.haro/config.json`."
    } else if msg.contains("HTTP 404") {
        "\nHint: Endpoint or model not found. Check `base_url`, `writer_model`, and `compare_model` in `~/.haro/config.json`."
    } else if msg.contains("http transport error")
        || lower.contains("connection refused")
        || msg.contains("error sending request")
    {
        "\nHint: Could not reach LLM server. Verify your LLM endpoint (`base_url` in `~/.haro/config.json`) is running and reachable."
    } else {
        ""
    };
    format!("Error: {msg}{hint}")
}

async fn handle_tool_call(engine: &HaroEngine, name: &str, args: &Value) -> Value {
    let result: std::result::Result<Value, String> = match name {
        "haro_remember" => {
            let mut turns: Vec<SessionTurn> = Vec::new();
            if let Some(arr) = args["turns"].as_array().filter(|a| !a.is_empty()) {
                for (i, v) in arr.iter().enumerate() {
                    let Some(role) = v["role"].as_str().filter(|s| !s.trim().is_empty()) else {
                        return tool_error_result(&format!(
                            "invalid turns[{i}]: missing non-empty string `role`"
                        ));
                    };
                    let Some(content) = v["content"].as_str().filter(|s| !s.trim().is_empty())
                    else {
                        return tool_error_result(&format!(
                            "invalid turns[{i}]: missing non-empty string `content`"
                        ));
                    };
                    turns.push(SessionTurn {
                        role: role.to_string(),
                        content: content.to_string(),
                    });
                }
            } else if let Some(text) = args["text"].as_str().filter(|s| !s.trim().is_empty()) {
                turns.push(SessionTurn {
                    role: "user".to_string(),
                    content: text.to_string(),
                });
            }

            if turns.is_empty() {
                Err("provide either non-empty `turns` (array of {role, content}) or `text` (string)".to_string())
            } else {
                let req = RememberRequest {
                    turns,
                    session_time: args["session_time"]
                        .as_str()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(|s| s.to_string()),
                    source_id: args["source_id"]
                        .as_str()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(|s| s.to_string()),
                    max_memories: args["max_memories"].as_u64().map(|n| n as usize),
                };
                engine
                    .remember(&req)
                    .await
                    .map(|r| serde_json::to_value(r).unwrap_or_default())
                    .map_err(|e| e.to_string())
            }
        }
        "haro_remember_structured" => {
            let detail = args["detail"].as_str().map(str::trim).filter(|s| !s.is_empty());
            let summary = args["summary"].as_str().map(str::trim).filter(|s| !s.is_empty());
            let keywords: Option<Vec<String>> = args["keywords"].as_array().map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(|s| s.trim().to_string()))
                    .filter(|s| !s.is_empty())
                    .collect()
            });
            let source_id = args["source_id"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let event_time = args["event_time"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let memory_kind = match args.get("memory_kind") {
                None | Some(Value::Null) => Ok(MemoryKind::Episodic),
                Some(v) => match v.as_str().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
                    Some("episodic") => Ok(MemoryKind::Episodic),
                    Some("profile") => Ok(MemoryKind::Profile),
                    _ => Err(
                        "invalid `memory_kind`: expected \"episodic\" or \"profile\"".to_string(),
                    ),
                },
            };
            let subject = match args.get("subject") {
                None | Some(Value::Null) => Ok(None),
                Some(v) => match v.as_str() {
                    Some(s) => Ok(Some(s.trim()).filter(|s| !s.is_empty())),
                    None => Err("invalid `subject`: expected string".to_string()),
                },
            };
            match (detail, summary, keywords, memory_kind, subject) {
                (_, _, _, Err(e), _) | (_, _, _, _, Err(e)) => Err(e),
                (Some(d), Some(s), Some(kws), Ok(kind), Ok(subj)) if !kws.is_empty() => engine
                    .remember_structured_typed(kind, subj, d, s, &kws, source_id, event_time)
                    .map(|r| serde_json::to_value(r).unwrap_or_default())
                    .map_err(|e| e.to_string()),
                _ => Err(
                    "missing or empty required parameters: non-empty detail, summary, and keywords"
                        .to_string(),
                ),
            }
        }
        "haro_recall" => match args["query"].as_str().map(str::trim).filter(|s| !s.is_empty()) {
            Some(query) => engine
                .recall(query)
                .await
                .map(|r| serde_json::to_value(r).unwrap_or_default())
                .map_err(|e| e.to_string()),
            None => Err("missing or empty required string parameter: query".to_string()),
        },
        "haro_update" => match (
            args["memory_id"].as_i64(),
            args["text"].as_str().map(str::trim).filter(|s| !s.is_empty()),
        ) {
            (Some(mid), Some(text)) => engine
                .update(mid, text)
                .await
                .map(|r| serde_json::to_value(r).unwrap_or_default())
                .map_err(|e| e.to_string()),
            _ => Err(
                "missing or empty required parameters: memory_id (int), text (non-empty string)"
                    .to_string(),
            ),
        },
        "haro_forget" => match args["memory_id"].as_i64() {
            Some(mid) => engine
                .forget(mid)
                .map(|deleted| json!({ "memory_id": mid, "tombstoned": deleted }))
                .map_err(|e| e.to_string()),
            None => Err("missing required integer parameter: memory_id".to_string()),
        },
        "haro_list" => {
            let limit = match args.get("limit") {
                None | Some(Value::Null) => Ok(20usize),
                Some(v) => match v.as_u64() {
                    Some(n) if (1..=200).contains(&n) => Ok(n as usize),
                    _ => Err("invalid `limit`: expected integer in 1..=200".to_string()),
                },
            };
            let offset = match args.get("offset") {
                None | Some(Value::Null) => Ok(0usize),
                Some(v) => match v.as_u64() {
                    Some(n) => usize::try_from(n)
                        .map_err(|_| "invalid `offset`: integer out of range".to_string()),
                    None => Err("invalid `offset`: expected non-negative integer".to_string()),
                },
            };
            match (limit, offset) {
                (Ok(limit), Ok(offset)) => engine
                    .list_memories(limit, offset)
                    .map(|memories| {
                        json!({
                            "count": memories.len(),
                            "limit": limit,
                            "offset": offset,
                            "memories": memories
                        })
                    })
                    .map_err(|e| e.to_string()),
                (Err(e), _) | (_, Err(e)) => Err(e),
            }
        }
        "haro_sync" => engine
            .sync()
            .map(|report| {
                json!({
                    "sync_enabled": engine.is_sync_enabled(),
                    "exported": report.exported,
                    "applied_inserts": report.applied_inserts,
                    "applied_tombstones": report.applied_tombstones,
                    "skipped_duplicates": report.skipped_duplicates,
                    "files_scanned": report.files_scanned
                })
            })
            .map_err(|e| e.to_string()),
        "haro_stats" => engine
            .stats()
            .map(|s| serde_json::to_value(s).unwrap_or_default())
            .map_err(|e| e.to_string()),
        "haro_compact" => engine
            .compact()
            .map(|c| serde_json::to_value(c).unwrap_or_default())
            .map_err(|e| e.to_string()),
        other => Err(format!("unknown tool: {other}")),
    };

    match result {
        Ok(val) => json!({
            "content": [
                {
                    "type": "text",
                    "text": serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string())
                }
            ],
            "isError": false
        }),
        Err(msg) => tool_error_result(&msg),
    }
}

fn tool_error_result(msg: &str) -> Value {
    json!({
        "content": [
            {
                "type": "text",
                "text": format_tool_error(msg)
            }
        ],
        "isError": true
    })
}

async fn write_json_line(stdout: &Arc<Mutex<tokio::io::Stdout>>, resp: &Value) -> Result<()> {
    let mut out = stdout.lock().await;
    out.write_all(format!("{resp}\n").as_bytes()).await?;
    out.flush().await?;
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let resolved = resolve_config(&ConfigOverrides::from(&args))?;

    let mut writer = OpenAiCompatBackend::new(&resolved.base_url, &resolved.writer_model)
        .with_disable_thinking(resolved.disable_thinking);
    let mut comparator = OpenAiCompatBackend::new(&resolved.base_url, &resolved.compare_model)
        .with_disable_thinking(resolved.disable_thinking);
    if let Some(ref key) = resolved.api_key {
        writer = writer.with_api_key(key);
        comparator = comparator.with_api_key(key);
    }

    let engine = Arc::new(HaroEngine::open(
        &resolved.db,
        resolved.core_cfg,
        Arc::new(writer),
        Arc::new(comparator),
    )?);
    let cfg_label = resolved
        .loaded_config_path
        .as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "none".to_string());
    let sync_label = if engine.is_sync_enabled() {
        engine
            .config()
            .sync_dir
            .as_deref()
            .unwrap_or("enabled")
    } else {
        "disabled"
    };
    eprintln!(
        "haro-mcp listening on stdio (config={}, db={}, sync={}, endpoint={}, model={})",
        cfg_label,
        resolved.db.display(),
        sync_label,
        redact_url_for_log(&resolved.base_url),
        resolved.compare_model
    );

    let stdin = tokio::io::stdin();
    let stdout = Arc::new(Mutex::new(tokio::io::stdout()));
    let mut lines = BufReader::new(stdin).lines();
    let mut inflight: JoinSet<()> = JoinSet::new();

    while let Some(line) = lines.next_line().await? {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        // Reap finished background tool tasks without blocking
        while inflight.try_join_next().is_some() {}

        let raw_val: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err_resp = json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": { "code": -32700, "message": format!("Parse error: {e}") }
                });
                write_json_line(&stdout, &err_resp).await?;
                continue;
            }
        };

        let Some(obj) = raw_val.as_object() else {
            let err_resp = json!({
                "jsonrpc": "2.0",
                "id": null,
                "error": { "code": -32600, "message": "Invalid Request: expected JSON object" }
            });
            write_json_line(&stdout, &err_resp).await?;
            continue;
        };

        // JSON-RPC 2.0: distinguish omitted `id` on valid notifications from invalid requests/IDs
        let has_id = obj.contains_key("id");
        let id_opt = obj.get("id").cloned();
        let safe_err_id = id_opt
            .as_ref()
            .filter(|v| v.is_string() || v.is_i64() || v.is_u64())
            .cloned()
            .unwrap_or(Value::Null);

        if obj.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
            let err_resp = json!({
                "jsonrpc": "2.0",
                "id": safe_err_id,
                "error": { "code": -32600, "message": "Invalid Request: `jsonrpc` must be \"2.0\"" }
            });
            write_json_line(&stdout, &err_resp).await?;
            continue;
        }

        let Some(method) = obj.get("method").and_then(Value::as_str) else {
            let err_resp = json!({
                "jsonrpc": "2.0",
                "id": safe_err_id,
                "error": { "code": -32600, "message": "Invalid Request: missing string `method`" }
            });
            write_json_line(&stdout, &err_resp).await?;
            continue;
        };

        if !has_id {
            // Valid notification (e.g. `notifications/initialized`): must not receive a response
            continue;
        }
        let id = id_opt.unwrap_or(Value::Null);
        if !(id.is_string() || id.is_i64() || id.is_u64()) {
            let err_resp = json!({
                "jsonrpc": "2.0",
                "id": null,
                "error": { "code": -32600, "message": "Invalid Request: `id` must be a string or integer" }
            });
            write_json_line(&stdout, &err_resp).await?;
            continue;
        }

        let params = obj.get("params").cloned().unwrap_or(Value::Null);

        match method {
            "initialize" => {
                let req_ver = params["protocolVersion"].as_str();
                let resp = json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": initialize_result(req_ver)
                });
                write_json_line(&stdout, &resp).await?;
            }
            "ping" => {
                let resp = json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {}
                });
                write_json_line(&stdout, &resp).await?;
            }
            "tools/list" => {
                let resp = json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": tool_definitions()
                });
                write_json_line(&stdout, &resp).await?;
            }
            "tools/call" => {
                let Some(tool_name) = params["name"].as_str() else {
                    let err_resp = json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": { "code": -32602, "message": "Invalid params: missing string `name`" }
                    });
                    write_json_line(&stdout, &err_resp).await?;
                    continue;
                };
                if !KNOWN_TOOLS.contains(&tool_name) {
                    let err_resp = json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": { "code": -32602, "message": format!("Invalid params: unknown tool `{tool_name}`") }
                    });
                    write_json_line(&stdout, &err_resp).await?;
                    continue;
                }
                let tool_name = tool_name.to_string();
                let tool_args = params.get("arguments").cloned().unwrap_or(json!({}));
                let engine_c = engine.clone();
                let stdout_c = stdout.clone();
                // Execute tool call concurrently so `ping` heartbeats and parallel tool calls never block
                inflight.spawn(async move {
                    let call_result = handle_tool_call(&engine_c, &tool_name, &tool_args).await;
                    let resp = json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": call_result
                    });
                    let _ = write_json_line(&stdout_c, &resp).await;
                });
            }
            other => {
                let resp = json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": {
                        "code": -32601,
                        "message": format!("Method not found: {other}")
                    }
                });
                write_json_line(&stdout, &resp).await?;
            }
        }
    }

    // Drain any in-flight tool calls cleanly before exiting on stdin EOF
    while inflight.join_next().await.is_some() {}

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use haro_mem_core::storage::expand_tilde_with_home;
    use haro_mem_core::{
        CompletionRequest, CompletionResponse, HaroConfig, LlmBackend, TokenUsage, TraversalMode,
    };
    use haro_mem_mcp::resolve_config_with;

    struct DummyMcpBackend;

    #[async_trait::async_trait]
    impl LlmBackend for DummyMcpBackend {
        fn model_id(&self) -> &str {
            "mcp-mock"
        }
        async fn complete(
            &self,
            req: CompletionRequest,
        ) -> haro_mem_core::Result<CompletionResponse> {
            let text = if req.system_prefix.contains("atomic memory extractor") {
                r#"{"memories": [{"detail": "User uses Neovim.", "summary": "User uses Neovim.", "keywords": ["Neovim", "editor"], "turn_indices": [1]}]}"#
            } else if req.system_prefix.contains("keyword_pool") {
                r#"{"kw_ids": [1], "keywords": ["Neovim"]}"#
            } else if req.system_prefix.contains("completeness checker") {
                r#"{"sufficient": true}"#
            } else {
                r#"{"matches": [{"id": 1, "confidence": 0.95}]}"#
            };
            Ok(CompletionResponse {
                text: text.to_string(),
                usage: TokenUsage {
                    prompt_tokens: 60,
                    cached_tokens: 45,
                    completion_tokens: 15,
                },
                latency_ms: 1,
            })
        }
    }

    #[test]
    fn mcp_tool_definitions_expose_all_known_tools() {
        let defs = tool_definitions();
        let names: Vec<&str> = defs["tools"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|t| t["name"].as_str())
            .collect();
        assert_eq!(names, KNOWN_TOOLS);

        // Ensure proactive usage guidance, protocol negotiation & MCP annotations are present
        let init_new = initialize_result(Some("2025-03-26"));
        assert_eq!(init_new["protocolVersion"], "2025-03-26");
        let init_legacy = initialize_result(Some("2024-11-05"));
        assert_eq!(init_legacy["protocolVersion"], "2024-11-05");
        let instructions = init_new["instructions"].as_str().unwrap();
        assert!(instructions.contains("PROACTIVE RECALL"));
        assert!(instructions.contains("PROACTIVE REMEMBER"));
        assert!(instructions.contains("NEVER store secrets"));

        let tools = defs["tools"].as_array().unwrap();
        let recall_tool = tools.iter().find(|t| t["name"] == "haro_recall").unwrap();
        assert_eq!(recall_tool["annotations"]["readOnlyHint"], true);
        assert!(recall_tool["description"]
            .as_str()
            .unwrap()
            .contains("Proactively"));
    }

    #[tokio::test]
    async fn mcp_tool_lifecycle_and_invalid_argument_guards() {
        let mock = Arc::new(DummyMcpBackend);
        let engine =
            HaroEngine::in_memory(HaroConfig::default(), mock.clone(), mock.clone()).unwrap();

        // 1. haro_remember with multi-turn `turns`
        let r1 = handle_tool_call(
            &engine,
            "haro_remember",
            &json!({
                "turns": [{"role": "user", "content": "I use Neovim daily."}],
                "session_time": "2026-06-01 19:00",
                "source_id": "mcp_sess_1"
            }),
        )
        .await;
        assert_eq!(r1["isError"], false);
        assert!(r1["content"][0]["text"].as_str().unwrap().contains("Neovim"));

        // 1b. haro_remember with single `text` shorthand
        let r1b = handle_tool_call(
            &engine,
            "haro_remember",
            &json!({
                "text": "Prefer Cargo workspaces.",
                "source_id": "mcp_note_1"
            }),
        )
        .await;
        assert_eq!(r1b["isError"], false);

        // 2. haro_remember_structured with metadata
        let r2 = handle_tool_call(
            &engine,
            "haro_remember_structured",
            &json!({
                "detail": "Rust workspace uses Apache-2.0.",
                "summary": "Haro uses Apache-2.0 license.",
                "keywords": ["Rust", "Apache-2.0"],
                "source_id": "doc_license",
                "event_time": "2026-06-01"
            }),
        )
        .await;
        assert_eq!(r2["isError"], false);

        // 3. haro_recall
        let r3 = handle_tool_call(&engine, "haro_recall", &json!({"query": "editor?"})).await;
        assert_eq!(r3["isError"], false);
        assert!(r3["content"][0]["text"].as_str().unwrap().contains("Neovim"));

        // 3b. haro_update supersedes an existing memory cleanly
        let up = handle_tool_call(
            &engine,
            "haro_update",
            &json!({
                "memory_id": 1,
                "text": "User switched editor to Helix."
            }),
        )
        .await;
        assert_eq!(up["isError"], false);
        let up_json: Value =
            serde_json::from_str(up["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(up_json["superseded_ids"], json!([1]));
        assert!(
            up_json["memories"][0]["memory"]["id"].as_i64().unwrap() > 1,
            "haro_update must insert a superseding memory record"
        );

        // 4. haro_list, haro_sync, haro_stats, haro_forget, haro_compact
        let ls = handle_tool_call(&engine, "haro_list", &json!({"limit": 2, "offset": 0})).await;
        assert_eq!(ls["isError"], false);
        let ls_json: Value =
            serde_json::from_str(ls["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(ls_json["count"], 2);
        assert_eq!(ls_json["limit"], 2);
        assert_eq!(ls_json["offset"], 0);

        let sy = handle_tool_call(&engine, "haro_sync", &json!({})).await;
        assert_eq!(sy["isError"], false);
        let sy_json: Value =
            serde_json::from_str(sy["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(sy_json["sync_enabled"], false);
        assert_eq!(sy_json["files_scanned"], 0);

        let st = handle_tool_call(&engine, "haro_stats", &json!({})).await;
        assert_eq!(st["isError"], false);
        let st_text = st["content"][0]["text"].as_str().unwrap();
        assert!(st_text.contains("\"active_memories\": 3"));
        assert!(st_text.contains("\"tombstoned_memories\": 1"));

        let fg = handle_tool_call(&engine, "haro_forget", &json!({"memory_id": 2})).await;
        assert_eq!(fg["isError"], false);
        assert!(fg["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("\"tombstoned\": true"));

        let cp = handle_tool_call(&engine, "haro_compact", &json!({})).await;
        assert_eq!(cp["isError"], false);

        // 5. Invalid/missing/empty args return isError=true cleanly (never panic!)
        let err_list_zero = handle_tool_call(&engine, "haro_list", &json!({"limit": 0})).await;
        assert_eq!(err_list_zero["isError"], true);
        let err_list_big = handle_tool_call(&engine, "haro_list", &json!({"limit": 201})).await;
        assert_eq!(err_list_big["isError"], true);
        let err_list_neg = handle_tool_call(&engine, "haro_list", &json!({"offset": -1})).await;
        assert_eq!(err_list_neg["isError"], true);

        let err_empty = handle_tool_call(&engine, "haro_remember", &json!({})).await;
        assert_eq!(err_empty["isError"], true);

        let err_turn_role = handle_tool_call(
            &engine,
            "haro_remember",
            &json!({"turns": [{"role": "", "content": "hi"}]}),
        )
        .await;
        assert_eq!(err_turn_role["isError"], true);

        let err_turn_content = handle_tool_call(
            &engine,
            "haro_remember",
            &json!({"turns": [{"role": "user", "content": "   "}]}),
        )
        .await;
        assert_eq!(err_turn_content["isError"], true);

        let err_struct = handle_tool_call(
            &engine,
            "haro_remember_structured",
            &json!({"detail": "", "summary": "x", "keywords": []}),
        )
        .await;
        assert_eq!(err_struct["isError"], true);

        let err_recall = handle_tool_call(&engine, "haro_recall", &json!({"query": "   "})).await;
        assert_eq!(err_recall["isError"], true);

        let err_update_id =
            handle_tool_call(&engine, "haro_update", &json!({"text": "updated"})).await;
        assert_eq!(err_update_id["isError"], true);

        let err_update_text =
            handle_tool_call(&engine, "haro_update", &json!({"memory_id": 1, "text": "  "})).await;
        assert_eq!(err_update_text["isError"], true);

        let err_forget = handle_tool_call(&engine, "haro_forget", &json!({})).await;
        assert_eq!(err_forget["isError"], true);
    }

    #[test]
    fn mcp_json_config_loading_default_path_env_fallback_and_cli_override() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let default_cfg_path = std::env::temp_dir().join(format!(
            "haro_mcp_default_cfg_{}_{nanos}.json",
            std::process::id()
        ));
        let missing_cfg_path = std::env::temp_dir().join(format!(
            "haro_mcp_missing_cfg_{}_{nanos}.json",
            std::process::id()
        ));

        let mock_env = |k: &str| match k {
            "HARO_DB" => Some("/tmp/from_env.db".to_string()),
            "HARO_BASE_URL" => Some("https://env.example.com/v1".to_string()),
            "HARO_API_KEY" => Some("env-key".to_string()),
            "HARO_WRITER_MODEL" => Some("env-writer".to_string()),
            "HARO_NAMESPACE" => Some("env_ns".to_string()),
            _ => None,
        };

        let empty_overrides = ConfigOverrides::default();

        // 1. When default JSON config file does NOT exist -> falls back to env vars!
        let from_env = resolve_config_with(&empty_overrides, &missing_cfg_path, mock_env).unwrap();
        assert!(from_env.loaded_config_path.is_none());
        assert_eq!(from_env.db, PathBuf::from("/tmp/from_env.db"));
        assert_eq!(from_env.base_url, "https://env.example.com/v1");
        assert_eq!(from_env.api_key.as_deref(), Some("env-key"));
        assert_eq!(from_env.writer_model, "env-writer");
        assert_eq!(from_env.core_cfg.namespace, "env_ns");
        assert_eq!(from_env.core_cfg.max_output_tokens, 16_384);
        assert!(from_env.core_cfg.expand_session_siblings);

        // 2. When default JSON config file EXISTS -> JSON file takes precedence over env vars,
        //    and empty/missing JSON fields fall back cleanly to env vars!
        std::fs::write(
            &default_cfg_path,
            r#"{
                "db": "/tmp/from_default_json.db",
                "base_url": "https://json.example.com/v1",
                "api_key": "",
                "writer_model": "model-fast-v1",
                "compare_model": "model-mini-v1",
                "namespace": "team_alpha",
                "fallback_mode": "early-stop",
                "disable_thinking": false,
                "latency_token_budget": 12000,
                "max_output_tokens": 8192,
                "enable_conflict_resolution": true,
                "enable_multihop_recall": false,
                "expand_session_siblings": false
            }"#,
        )
        .unwrap();

        let from_default_json =
            resolve_config_with(&empty_overrides, &default_cfg_path, mock_env).unwrap();
        assert_eq!(
            from_default_json.loaded_config_path.as_ref(),
            Some(&default_cfg_path)
        );
        assert_eq!(
            from_default_json.db,
            PathBuf::from("/tmp/from_default_json.db")
        );
        assert_eq!(from_default_json.base_url, "https://json.example.com/v1");
        // Empty `api_key: ""` in JSON gracefully fell back to HARO_API_KEY env var!
        assert_eq!(from_default_json.api_key.as_deref(), Some("env-key"));
        assert_eq!(from_default_json.writer_model, "model-fast-v1");
        assert_eq!(from_default_json.compare_model, "model-mini-v1");
        assert_eq!(from_default_json.core_cfg.namespace, "team_alpha");
        assert!(!from_default_json.disable_thinking);
        assert_eq!(from_default_json.core_cfg.latency_token_budget, 12000);
        assert_eq!(from_default_json.core_cfg.max_output_tokens, 8192);
        assert!(from_default_json.core_cfg.enable_conflict_resolution);
        assert!(!from_default_json.core_cfg.enable_multihop_recall);
        assert!(!from_default_json.core_cfg.expand_session_siblings);
        assert!(matches!(
            from_default_json.core_cfg.fallback_mode,
            TraversalMode::BudgetEarlyStop { .. }
        ));

        // 3. Explicit CLI flags override both JSON config file and env vars!
        let override_args = ConfigOverrides {
            db: Some(PathBuf::from("/tmp/cli_override.db")),
            api_key: Some("cli-key".into()),
            namespace: Some("cli_ns".into()),
            fallback_mode: Some("full".into()),
            sync_dir: Some("~/sync/haro-oplog".into()),
            device_id: Some("device-b".into()),
            ..Default::default()
        };
        let res_cli = resolve_config_with(&override_args, &default_cfg_path, mock_env).unwrap();
        assert_eq!(res_cli.db, PathBuf::from("/tmp/cli_override.db"));
        assert_eq!(res_cli.api_key.as_deref(), Some("cli-key"));
        assert_eq!(res_cli.core_cfg.namespace, "cli_ns");
        assert_eq!(res_cli.core_cfg.sync_dir.as_deref(), Some("~/sync/haro-oplog"));
        assert_eq!(res_cli.core_cfg.device_id.as_deref(), Some("device-b"));
        assert_eq!(res_cli.writer_model, "model-fast-v1");
        assert!(matches!(
            res_cli.core_cfg.fallback_mode,
            TraversalMode::FullRecall { .. }
        ));

        // 4. Invalid JSON in default config file fails with a clear error
        std::fs::write(&default_cfg_path, "{ not valid json").unwrap();
        assert!(resolve_config_with(&empty_overrides, &default_cfg_path, mock_env).is_err());

        let _ = std::fs::remove_file(&default_cfg_path);
    }

    #[test]
    fn tilde_expansion_supports_unix_and_windows_separators() {
        let unix_home = std::path::Path::new("/Users/alice");
        assert_eq!(
            expand_tilde_with_home("~/.haro/config.json", Some(unix_home)),
            PathBuf::from("/Users/alice/.haro/config.json")
        );

        let win_home = std::path::Path::new(r"C:\Users\Alice");
        assert_eq!(
            expand_tilde_with_home(r"~\.haro\config.json", Some(win_home)),
            win_home.join(".haro").join("config.json")
        );
        assert_eq!(
            expand_tilde_with_home("~/.haro/config.json", Some(win_home)),
            win_home.join(".haro").join("config.json")
        );
        assert_eq!(
            expand_tilde_with_home("~", Some(win_home)),
            win_home.to_path_buf()
        );
    }

    #[test]
    fn invalid_config_fields_and_typos_produce_friendly_actionable_errors() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let cfg_path = std::env::temp_dir().join(format!(
            "haro_mcp_bad_cfg_{}_{nanos}.json",
            std::process::id()
        ));
        let empty_overrides = ConfigOverrides::default();
        let no_env = |_: &str| None;

        // 1. Unknown/misspelled field (`baseUrl` instead of `base_url`) is rejected with example schema
        std::fs::write(&cfg_path, r#"{"baseUrl": "http://127.0.0.1:8000/v1"}"#).unwrap();
        let err1 = format!(
            "{:#}",
            resolve_config_with(&empty_overrides, &cfg_path, no_env).unwrap_err()
        );
        assert!(err1.contains("unknown field `baseUrl`"));
        assert!(err1.contains("Expected schema example"));

        // 2. Empty `db` path fails fast instead of creating an ephemeral SQLite temp DB
        std::fs::write(&cfg_path, r#"{"db": ""}"#).unwrap();
        let err_db = format!(
            "{:#}",
            resolve_config_with(&empty_overrides, &cfg_path, no_env).unwrap_err()
        );
        assert!(err_db.contains("must not be empty"));

        // 3. Invalid base_url scheme
        std::fs::write(&cfg_path, r#"{"base_url": "127.0.0.1:8000/v1"}"#).unwrap();
        let err2 = format!(
            "{:#}",
            resolve_config_with(&empty_overrides, &cfg_path, no_env).unwrap_err()
        );
        assert!(err2.contains("must start with `http://` or `https://`"));

        // 4. Invalid fallback_mode
        std::fs::write(&cfg_path, r#"{"fallback_mode": "turbo"}"#).unwrap();
        let err3 = format!(
            "{:#}",
            resolve_config_with(&empty_overrides, &cfg_path, no_env).unwrap_err()
        );
        assert!(err3.contains("must be `\"full\"` or `\"early-stop\"`"));

        // 5. Too-small token budget
        std::fs::write(&cfg_path, r#"{"latency_token_budget": 10}"#).unwrap();
        let err4 = format!(
            "{:#}",
            resolve_config_with(&empty_overrides, &cfg_path, no_env).unwrap_err()
        );
        assert!(err4.contains("must be >= 256 tokens"));

        // 5b. Invalid max_output_tokens (< 512 or absurdly large)
        std::fs::write(&cfg_path, r#"{"max_output_tokens": 511}"#).unwrap();
        let err_max_low = format!(
            "{:#}",
            resolve_config_with(&empty_overrides, &cfg_path, no_env).unwrap_err()
        );
        assert!(err_max_low.contains("between 512 and 1048576"));

        std::fs::write(&cfg_path, r#"{"max_output_tokens": 16384000}"#).unwrap();
        let err_max_high = format!(
            "{:#}",
            resolve_config_with(&empty_overrides, &cfg_path, no_env).unwrap_err()
        );
        assert!(err_max_high.contains("between 512 and 1048576"));

        // 6. Runtime tool-call error hints
        assert!(format_tool_error("llm backend error: HTTP 401 Unauthorized").contains("api_key"));
        assert!(format_tool_error("llm backend error: HTTP 429: insufficient_quota")
            .contains("billing limit exceeded"));
        assert!(format_tool_error("llm backend error: HTTP 429: INSUFFICIENT_QUOTA")
            .contains("billing limit exceeded"));
        assert!(format_tool_error("llm backend error: HTTP 402 Payment Required")
            .contains("billing limit exceeded"));
        assert!(format_tool_error("llm backend error: HTTP 404 Not Found").contains("writer_model"));
        assert!(format_tool_error("llm backend error: http transport error: connection refused")
            .contains("base_url"));
        assert!(format_tool_error("tcp connect failed: connection refused").contains("base_url"));
        assert!(format_tool_error("tcp connect failed: Connection refused").contains("base_url"));

        // 7. Startup endpoint URL log redaction strips credentials, queries, and fragments
        assert_eq!(
            redact_url_for_log("https://user:secret@proxy.example.com:8443/v1?api_key=sk-123#frag"),
            "https://proxy.example.com:8443/v1"
        );
        assert_eq!(redact_url_for_log("not a url"), "<invalid-url>");

        let _ = std::fs::remove_file(&cfg_path);
    }

    #[tokio::test]
    async fn v04_config_loopback_detection_and_mcp_profile_structured_tool() {
        use haro_mem_core::ProfileScanPolicy;
        use haro_mem_mcp::is_local_loopback;

        // 1. Loopback detection (including RFC 6761 localhost./*.localhost & IPv4-mapped IPv6)
        assert!(is_local_loopback("http://127.0.0.1:8000/v1"));
        assert!(is_local_loopback("http://localhost:11434/v1"));
        assert!(is_local_loopback("http://localhost.:8000/v1"));
        assert!(is_local_loopback("http://omlx.localhost:8000/v1"));
        assert!(is_local_loopback("http://[::1]:8000/v1"));
        assert!(is_local_loopback("http://[::ffff:127.0.0.1]:8000/v1"));
        assert!(is_local_loopback("http://0.0.0.0:8000/v1"));
        assert!(!is_local_loopback("https://api.deepseek.com/v1"));
        assert!(!is_local_loopback("https://api.openai.com/v1"));

        // 2. HaroFileConfig parses all 4 v0.4 fields, validates profile_block_token_limit, and auto-sets parallel_profile_scan
        let cfg_path = std::env::temp_dir().join(format!(
            "haro_v04_cfg_test_{}.json",
            std::process::id()
        ));
        let empty_overrides = ConfigOverrides::default();
        let no_env = |_: &str| None;

        std::fs::write(
            &cfg_path,
            r#"{
                "base_url": "https://api.deepseek.com/v1",
                "profile_block_token_limit": 2048,
                "profile_scan_policy": "always_parallel",
                "max_profile_blocks_per_recall": 2
            }"#,
        )
        .unwrap();
        let resolved_remote =
            resolve_config_with(&empty_overrides, &cfg_path, no_env).unwrap();
        assert_eq!(resolved_remote.core_cfg.profile_block_token_limit, 2048);
        assert_eq!(
            resolved_remote.core_cfg.profile_scan_policy,
            ProfileScanPolicy::AlwaysParallel
        );
        assert_eq!(resolved_remote.core_cfg.max_profile_blocks_per_recall, 2);
        assert!(
            resolved_remote.core_cfg.parallel_profile_scan,
            "remote API endpoint should auto-enable parallel_profile_scan"
        );

        std::fs::write(&cfg_path, r#"{"base_url": "http://127.0.0.1:8000/v1"}"#).unwrap();
        let resolved_local =
            resolve_config_with(&empty_overrides, &cfg_path, no_env).unwrap();
        assert!(
            !resolved_local.core_cfg.parallel_profile_scan,
            "local loopback server should default parallel_profile_scan=false"
        );

        std::fs::write(&cfg_path, r#"{"profile_block_token_limit": 100}"#).unwrap();
        let err_small = format!(
            "{:#}",
            resolve_config_with(&empty_overrides, &cfg_path, no_env).unwrap_err()
        );
        assert!(err_small.contains("must be >= 256 tokens"));
        let _ = std::fs::remove_file(&cfg_path);

        // 3. MCP `haro_remember_structured` supports `memory_kind: "profile"` + `subject` and rejects invalid values
        let mock = Arc::new(DummyMcpBackend);
        let engine = HaroEngine::in_memory(
            haro_mem_core::HaroConfig::default(),
            mock.clone(),
            mock,
        )
        .unwrap();
        let ok_res = handle_tool_call(
            &engine,
            "haro_remember_structured",
            &json!({
                "detail": "User prefers concise Chinese responses.",
                "summary": "Prefers concise Chinese replies.",
                "keywords": ["Chinese", "concise"],
                "memory_kind": "profile",
                "subject": "me"
            }),
        )
        .await;
        assert_eq!(ok_res["isError"], false);
        let txt = ok_res["content"][0]["text"].as_str().unwrap();
        let parsed: Value = serde_json::from_str(txt).unwrap();
        assert_eq!(parsed["memory"]["memory_kind"], "profile");
        assert_eq!(parsed["memory"]["subject"], "user");

        let bad_kind = handle_tool_call(
            &engine,
            "haro_remember_structured",
            &json!({
                "detail": "Detail",
                "summary": "Summary",
                "keywords": ["k"],
                "memory_kind": "bogus"
            }),
        )
        .await;
        assert_eq!(bad_kind["isError"], true);
        assert!(bad_kind["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("invalid `memory_kind`"));

        let bad_subj = handle_tool_call(
            &engine,
            "haro_remember_structured",
            &json!({
                "detail": "Detail",
                "summary": "Summary",
                "keywords": ["k"],
                "memory_kind": "profile",
                "subject": 123
            }),
        )
        .await;
        assert_eq!(bad_subj["isError"], true);
        assert!(bad_subj["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("invalid `subject`"));
    }
}
