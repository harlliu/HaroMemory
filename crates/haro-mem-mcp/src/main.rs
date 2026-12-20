use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use clap::Parser;
use haro_mem_core::{HaroEngine, RememberRequest, RememberResponse, SessionTurn};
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

    /// Expose admin/ops tools (`haro_list`, `haro_stats`, `haro_compact`, `haro_sync`) in addition to `haro_recall` and `haro_remember`
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    expose_admin_tools: Option<bool>,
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
            expose_admin_tools: args.expose_admin_tools,
            sync_dir: args.sync_dir.clone(),
            device_id: args.device_id.clone(),
        }
    }
}

const CORE_TOOLS: &[&str] = &["haro_recall", "haro_remember"];
const ADMIN_TOOLS: &[&str] = &["haro_list", "haro_stats", "haro_compact", "haro_sync"];
const REMOVED_CRUD_TOOLS: &[&str] = &["haro_remember_structured", "haro_update", "haro_forget"];

fn validate_tool_access(name: &str, expose_admin_tools: bool) -> std::result::Result<(), String> {
    if CORE_TOOLS.contains(&name) {
        return Ok(());
    }
    if ADMIN_TOOLS.contains(&name) {
        if expose_admin_tools {
            return Ok(());
        }
        return Err(format!(
            "Tool `{name}` is disabled by default (admin/ops tool). Enable `expose_admin_tools: true` in ~/.haro/config.json, pass `--expose-admin-tools`, set `HARO_EXPOSE_ADMIN_TOOLS=true`, or use the `haro` CLI."
        ));
    }
    if REMOVED_CRUD_TOOLS.contains(&name) {
        return Err(format!(
            "Tool `{name}` was removed in HaroMemory v0.5+. Use `haro_remember` instead — it autonomously recalls related memories and performs atomic extraction, update, profile merge, or forget/redact (for raw manual edits, use the `haro` CLI)."
        ));
    }
    Err(format!("Invalid params: unknown tool `{name}`"))
}

const SERVER_INSTRUCTIONS_CORE: &str = "\
HaroMemory provides persistent autonomous long-term memory across conversations via two tools (`haro_recall` and `haro_remember`). Use them proactively without waiting for the user to ask:

1. PROACTIVE RECALL (`haro_recall`):
   - Call `haro_recall` automatically at the start of a new conversation or task whenever prior context could help.
   - Call whenever the user references past work, projects, preferences, environment setup, deadlines, decisions, or says 'as before', 'my setup', or 'continue'.
   - Keep `query` focused on the key entities, topic, or question.

2. AUTONOMOUS REMEMBER (`haro_remember`):
   - Call `haro_remember` automatically whenever durable cross-session facts emerge: user preferences, habits, technical decisions, project paths, recurring workarounds, deadlines, corrections, or explicit forget requests.
   - `haro_remember` automatically recalls relevant existing memories and atomically splits, adds, updates, merges profiles, or forgets/redacts outdated facts — you do NOT need to manually look up memory IDs first.
   - Pass `turns` for multi-turn exchanges (or `text` for a single note), and include `session_time` when known. For forget requests, preserve the user's own phrasing.

3. PRIVACY & HYGIENE:
   - NEVER store secrets, API keys, passwords, tokens, private keys, or sensitive personal PII (ID numbers, bank/card details, home addresses).
   - Do not store transient one-off debugging logs or trivial chit-chat.";

const SERVER_INSTRUCTIONS_ADMIN_SUFFIX: &str = "\n\n\
4. ADMIN / OPS TOOLS (`haro_list`, `haro_stats`, `haro_compact`, `haro_sync`):
   - Admin tools are enabled on this server for chronological inspection, health stats, idle compaction, and explicit Op-Log sync.";

fn negotiate_protocol_version(requested: Option<&str>) -> &'static str {
    match requested {
        Some("2024-11-05") => "2024-11-05",
        _ => "2025-03-26",
    }
}

fn initialize_result(requested_version: Option<&str>, expose_admin_tools: bool) -> Value {
    let instructions = if expose_admin_tools {
        format!("{SERVER_INSTRUCTIONS_CORE}{SERVER_INSTRUCTIONS_ADMIN_SUFFIX}")
    } else {
        SERVER_INSTRUCTIONS_CORE.to_string()
    };
    json!({
        "protocolVersion": negotiate_protocol_version(requested_version),
        "capabilities": {
            "tools": {}
        },
        "serverInfo": {
            "name": "haro-mem-mcp",
            "version": env!("CARGO_PKG_VERSION")
        },
        "instructions": instructions
    })
}

fn tool_definitions(expose_admin_tools: bool) -> Value {
    let mut tools = vec![
        json!({
            "name": "haro_recall",
            "description": "Proactively search and retrieve relevant long-term memories across sessions. Call automatically at task start or whenever the user references past projects, preferences, decisions, deadlines, setup, or prior chats. Pass a focused query with key entities or topics.",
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
        }),
        json!({
            "name": "haro_remember",
            "description": "Proactively save, update, merge, or forget long-term memories from `turns` or `text`. Autonomously recalls related memories to resolve updates, profile merges, or explicit user forget requests—no memory IDs needed. Include `session_time` when known. Never store secrets or PII.",
            "annotations": {
                "title": "Remember (Autonomous)",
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
                        "description": "Shorthand single raw note containing one or more facts, corrections, or forget requests (used when `turns` is omitted)."
                    },
                    "session_time": {
                        "type": "string",
                        "description": "Current or session timestamp (e.g. '2026-06-01 16:00') used to anchor relative dates like 'yesterday' or 'next month'."
                    },
                    "source_id": {
                        "type": "string",
                        "description": "Optional session/project/thread identifier linked to extracted memories."
                    },
                    "max_memories": {
                        "type": "integer",
                        "description": "Maximum number of atomic memories to extract (default: 8)."
                    }
                }
            }
        }),
    ];

    if expose_admin_tools {
        tools.extend([
            json!({
                "name": "haro_list",
                "description": "Browse active long-term memories in reverse chronological order (newest first) with pagination. Useful for auditing recent memories or inspecting stored entries.",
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
            }),
            json!({
                "name": "haro_stats",
                "description": "Diagnostic tool: return memory store statistics (active memories, tombstones, keywords, summary and profile blocks, capacity threshold).",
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
            }),
            json!({
                "name": "haro_compact",
                "description": "Maintenance tool: clean dead keywords and compact dirty summary or profile blocks during idle time. Call when requested or tombstones grow.",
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
            }),
            json!({
                "name": "haro_sync",
                "description": "Run explicit bidirectional multi-device Op-Log synchronization (pulls remote inserts/tombstones and exports local ops). No-op if `sync_dir` is unset.",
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
            }),
        ]);
    }

    json!({ "tools": tools })
}

fn format_remember_mcp_result(res: &RememberResponse) -> Value {
    let memories: Vec<Value> = res
        .memories
        .iter()
        .map(|item| {
            let m = &item.memory;
            let mut obj = serde_json::Map::new();
            obj.insert("id".into(), json!(m.id));
            obj.insert("kind".into(), json!(m.memory_kind.as_str()));
            if let Some(ref subj) = m.subject {
                obj.insert("subject".into(), json!(subj));
            }
            if let Some(ref et) = m.event_time {
                obj.insert("event_time".into(), json!(et));
            }
            obj.insert("summary".into(), json!(m.summary_content));
            obj.insert("keywords".into(), json!(m.keywords));
            Value::Object(obj)
        })
        .collect();

    let mut out = serde_json::Map::new();
    out.insert("stored_count".into(), json!(res.extracted_count));
    out.insert("memories".into(), Value::Array(memories));
    out.insert("superseded_ids".into(), json!(res.superseded_ids));
    out.insert("forgotten_ids".into(), json!(res.forgotten_ids));
    if !res.blocked_forget_ids.is_empty() {
        out.insert("blocked_forget_ids".into(), json!(res.blocked_forget_ids));
        out.insert(
            "note".into(),
            json!(
                "Some forget/redact actions were blocked by safety guardrails (blast-radius cap or conflicting targets). Narrow the request or use the `haro` CLI for manual deletion."
            ),
        );
    }
    out.insert("skipped_duplicates".into(), json!(res.skipped_duplicates));
    out.insert("latency_ms".into(), json!(res.latency_ms));
    Value::Object(out)
}

use haro_mem_mcp::config::redact_url_for_log;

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
    const MAX_TURNS: usize = 200;
    const MAX_TURN_BYTES: usize = 128 * 1024;
    const MAX_QUERY_BYTES: usize = 8 * 1024;
    const MAX_META_BYTES: usize = 256;
    const MAX_MEMORIES_CAP: u64 = 64;

    if !args.is_object() {
        return tool_error_result("invalid `arguments`: expected JSON object");
    }

    let result: std::result::Result<Value, String> = match name {
        "haro_remember" => {
            let mut turns: Vec<SessionTurn> = Vec::new();
            if let Some(raw_turns) = args.get("turns").filter(|v| !v.is_null()) {
                let Some(arr) = raw_turns.as_array() else {
                    return tool_error_result("invalid `turns`: expected array of {role, content}");
                };
                if arr.len() > MAX_TURNS {
                    return tool_error_result(&format!(
                        "invalid `turns`: too many turns ({} > max {MAX_TURNS})",
                        arr.len()
                    ));
                }
                for (i, v) in arr.iter().enumerate() {
                    let Some(role) = v["role"].as_str().filter(|s| !s.trim().is_empty()) else {
                        return tool_error_result(&format!(
                            "invalid turns[{i}]: missing non-empty string `role`"
                        ));
                    };
                    if role.len() > MAX_META_BYTES {
                        return tool_error_result(&format!(
                            "invalid turns[{i}]: `role` exceeds {MAX_META_BYTES} bytes"
                        ));
                    }
                    let Some(content) = v["content"].as_str().filter(|s| !s.trim().is_empty())
                    else {
                        return tool_error_result(&format!(
                            "invalid turns[{i}]: missing non-empty string `content`"
                        ));
                    };
                    if content.len() > MAX_TURN_BYTES {
                        return tool_error_result(&format!(
                            "invalid turns[{i}]: `content` exceeds {MAX_TURN_BYTES} bytes"
                        ));
                    }
                    turns.push(SessionTurn {
                        role: role.to_string(),
                        content: content.to_string(),
                    });
                }
            }
            if turns.is_empty() {
                if let Some(text) = args["text"].as_str().filter(|s| !s.trim().is_empty()) {
                    if text.len() > MAX_TURN_BYTES {
                        return tool_error_result(&format!(
                            "invalid `text`: exceeds {MAX_TURN_BYTES} bytes"
                        ));
                    }
                    turns.push(SessionTurn {
                        role: "user".to_string(),
                        content: text.to_string(),
                    });
                }
            }

            if turns.is_empty() {
                Err("provide either non-empty `turns` (array of {role, content}) or `text` (string)".to_string())
            } else {
                let session_time = match args.get("session_time") {
                    None | Some(Value::Null) => Ok(None),
                    Some(v) => match v.as_str() {
                        Some(s) if s.len() <= MAX_META_BYTES => {
                            Ok(Some(s.trim()).filter(|t| !t.is_empty()).map(str::to_string))
                        }
                        Some(_) => Err(format!("invalid `session_time`: exceeds {MAX_META_BYTES} bytes")),
                        None => Err("invalid `session_time`: expected string".to_string()),
                    },
                };
                let source_id = match args.get("source_id") {
                    None | Some(Value::Null) => Ok(None),
                    Some(v) => match v.as_str() {
                        Some(s) if s.len() <= MAX_META_BYTES => {
                            Ok(Some(s.trim()).filter(|t| !t.is_empty()).map(str::to_string))
                        }
                        Some(_) => Err(format!("invalid `source_id`: exceeds {MAX_META_BYTES} bytes")),
                        None => Err("invalid `source_id`: expected string".to_string()),
                    },
                };
                let max_memories = match args.get("max_memories") {
                    None | Some(Value::Null) => Ok(None),
                    Some(v) => match v.as_u64() {
                        Some(n) if (1..=MAX_MEMORIES_CAP).contains(&n) => Ok(Some(n as usize)),
                        _ => Err(format!(
                            "invalid `max_memories`: expected integer in 1..={MAX_MEMORIES_CAP}"
                        )),
                    },
                };
                match (session_time, source_id, max_memories) {
                    (Ok(session_time), Ok(source_id), Ok(max_memories)) => {
                        let req = RememberRequest {
                            turns,
                            session_time,
                            source_id,
                            max_memories,
                        };
                        engine
                            .remember(&req)
                            .await
                            .map(|r| format_remember_mcp_result(&r))
                            .map_err(|e| e.to_string())
                    }
                    (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => Err(e),
                }
            }
        }
        "haro_recall" => match args["query"].as_str().map(str::trim).filter(|s| !s.is_empty()) {
            Some(query) if query.len() > MAX_QUERY_BYTES => {
                Err(format!("invalid `query`: exceeds {MAX_QUERY_BYTES} bytes"))
            }
            Some(query) => match engine.recall(query).await {
                Ok(r) => serde_json::to_value(r)
                    .map_err(|e| format!("failed to serialize recall result: {e}")),
                Err(e) => Err(e.to_string()),
            },
            None => Err("missing or empty required string parameter: query".to_string()),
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
        "haro_stats" => match engine.stats() {
            Ok(s) => serde_json::to_value(s)
                .map_err(|e| format!("failed to serialize stats result: {e}")),
            Err(e) => Err(e.to_string()),
        },
        "haro_compact" => match engine.compact() {
            Ok(c) => serde_json::to_value(c)
                .map_err(|e| format!("failed to serialize compact result: {e}")),
            Err(e) => Err(e.to_string()),
        },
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

    let expose_admin_tools = resolved.expose_admin_tools;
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
        "haro-mcp listening on stdio (config={}, db={}, sync={}, admin_tools={}, endpoint={}, model={})",
        cfg_label,
        resolved.db.display(),
        sync_label,
        expose_admin_tools,
        redact_url_for_log(&resolved.base_url),
        resolved.compare_model
    );

    const MAX_STDIN_FRAME_BYTES: usize = 4 * 1024 * 1024;
    const MAX_CONCURRENT_TOOL_CALLS: usize = 16;

    let stdin = tokio::io::stdin();
    let stdout = Arc::new(Mutex::new(tokio::io::stdout()));
    let mut reader = BufReader::new(stdin);
    let mut inflight: JoinSet<()> = JoinSet::new();
    let concurrency_sem = Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_TOOL_CALLS));

    loop {
        let mut raw_buf: Vec<u8> = Vec::new();
        let mut oversized = false;
        let mut eof = false;
        loop {
            let chunk = reader.fill_buf().await?;
            if chunk.is_empty() {
                eof = true;
                break;
            }
            if let Some(nl_pos) = chunk.iter().position(|&b| b == b'\n') {
                if !oversized {
                    if raw_buf.len() + nl_pos <= MAX_STDIN_FRAME_BYTES {
                        raw_buf.extend_from_slice(&chunk[..nl_pos]);
                    } else {
                        oversized = true;
                        raw_buf.clear();
                    }
                }
                reader.consume(nl_pos + 1);
                break;
            } else {
                let n = chunk.len();
                if !oversized {
                    if raw_buf.len() + n <= MAX_STDIN_FRAME_BYTES {
                        raw_buf.extend_from_slice(chunk);
                    } else {
                        oversized = true;
                        raw_buf.clear();
                    }
                }
                reader.consume(n);
            }
        }
        if eof && raw_buf.is_empty() && !oversized {
            break;
        }
        if oversized {
            let err_resp = json!({
                "jsonrpc": "2.0",
                "id": null,
                "error": { "code": -32600, "message": format!("Invalid Request: frame exceeds {MAX_STDIN_FRAME_BYTES} bytes") }
            });
            write_json_line(&stdout, &err_resp).await?;
            continue;
        }
        let line = match String::from_utf8(raw_buf) {
            Ok(s) => s,
            Err(_) => {
                let err_resp = json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": { "code": -32700, "message": "Parse error: invalid UTF-8 frame" }
                });
                write_json_line(&stdout, &err_resp).await?;
                continue;
            }
        };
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
                    "result": initialize_result(req_ver, expose_admin_tools)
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
                    "result": tool_definitions(expose_admin_tools)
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
                if let Err(err_msg) = validate_tool_access(tool_name, expose_admin_tools) {
                    let err_resp = json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": { "code": -32602, "message": err_msg }
                    });
                    write_json_line(&stdout, &err_resp).await?;
                    continue;
                }
                let permit = match concurrency_sem.clone().try_acquire_owned() {
                    Ok(p) => p,
                    Err(_) => {
                        let err_resp = json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "error": {
                                "code": -32000,
                                "message": "Server busy: too many concurrent tool calls"
                            }
                        });
                        write_json_line(&stdout, &err_resp).await?;
                        continue;
                    }
                };
                let tool_name = tool_name.to_string();
                let tool_args = params.get("arguments").cloned().unwrap_or(json!({}));
                let engine_c = engine.clone();
                let stdout_c = stdout.clone();
                // Execute tool call concurrently (strictly bounded before spawn) so `ping` heartbeats never block
                inflight.spawn(async move {
                    let _permit = permit;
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
    fn mcp_tool_definitions_default_two_tools_vs_admin_six_tools_and_length_caps() {
        // 1. Default mode exposes ONLY 2 autonomous tools: haro_recall & haro_remember
        let default_defs = tool_definitions(false);
        let default_tools = default_defs["tools"].as_array().unwrap();
        let default_names: Vec<&str> = default_tools
            .iter()
            .filter_map(|t| t["name"].as_str())
            .collect();
        assert_eq!(default_names, CORE_TOOLS);
        assert_eq!(default_names.len(), 2);

        // 2. Admin mode exposes 2 core + 4 admin tools = 6 tools (zero removed CRUD tools)
        let admin_defs = tool_definitions(true);
        let admin_tools = admin_defs["tools"].as_array().unwrap();
        let admin_names: Vec<&str> = admin_tools
            .iter()
            .filter_map(|t| t["name"].as_str())
            .collect();
        assert_eq!(
            admin_names,
            vec![
                "haro_recall",
                "haro_remember",
                "haro_list",
                "haro_stats",
                "haro_compact",
                "haro_sync"
            ]
        );
        for removed in REMOVED_CRUD_TOOLS {
            assert!(!admin_names.contains(removed));
        }

        // 3. Every exposed tool description MUST be <= 300 chars (OpenMinis / compact client cap)
        for tool in admin_tools {
            let name = tool["name"].as_str().unwrap();
            let desc = tool["description"].as_str().unwrap();
            assert!(
                desc.chars().count() <= 300,
                "tool `{name}` description exceeds 300 chars ({} chars): {desc}",
                desc.chars().count()
            );
        }

        // 4. Annotations: haro_recall readOnlyHint=true, haro_remember destructiveHint=false
        let recall_tool = default_tools
            .iter()
            .find(|t| t["name"] == "haro_recall")
            .unwrap();
        assert_eq!(recall_tool["annotations"]["readOnlyHint"], true);
        let remember_tool = default_tools
            .iter()
            .find(|t| t["name"] == "haro_remember")
            .unwrap();
        assert_eq!(remember_tool["annotations"]["destructiveHint"], false);

        // 5. Protocol negotiation & initialize instructions (default vs admin)
        let init_new = initialize_result(Some("2025-03-26"), false);
        assert_eq!(init_new["protocolVersion"], "2025-03-26");
        let init_legacy = initialize_result(Some("2024-11-05"), false);
        assert_eq!(init_legacy["protocolVersion"], "2024-11-05");
        let instructions = init_new["instructions"].as_str().unwrap();
        assert!(instructions.contains("PROACTIVE RECALL"));
        assert!(instructions.contains("AUTONOMOUS REMEMBER"));
        assert!(instructions.contains("NEVER store secrets"));
        assert!(!instructions.contains("ADMIN / OPS TOOLS"));

        let init_admin = initialize_result(Some("2025-03-26"), true);
        assert!(init_admin["instructions"]
            .as_str()
            .unwrap()
            .contains("ADMIN / OPS TOOLS"));

        // 6. Access control gate (`validate_tool_access`) returns actionable redirect messages
        assert!(validate_tool_access("haro_recall", false).is_ok());
        assert!(validate_tool_access("haro_remember", false).is_ok());
        for removed in REMOVED_CRUD_TOOLS {
            let err_default = validate_tool_access(removed, false).unwrap_err();
            assert!(err_default.contains("removed in HaroMemory v0.5+"));
            assert!(err_default.contains("haro_remember"));
            let err_admin = validate_tool_access(removed, true).unwrap_err();
            assert!(err_admin.contains("removed in HaroMemory v0.5+"));
        }
        for admin in ADMIN_TOOLS {
            let err = validate_tool_access(admin, false).unwrap_err();
            assert!(err.contains("disabled by default"));
            assert!(err.contains("expose_admin_tools"));
            assert!(validate_tool_access(admin, true).is_ok());
        }
        let err_unknown = validate_tool_access("haro_does_not_exist", true).unwrap_err();
        assert!(err_unknown.contains("unknown tool"));
    }

    #[tokio::test]
    async fn mcp_tool_lifecycle_compact_projection_and_invalid_argument_guards() {
        use haro_mem_core::{MemoryKind, MemoryRecord, MemoryStatus, StoredMemory};

        let mock = Arc::new(DummyMcpBackend);
        let engine =
            HaroEngine::in_memory(HaroConfig::default(), mock.clone(), mock.clone()).unwrap();

        // 1. haro_remember with multi-turn `turns` returns compact JSON projection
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
        let r1_json: Value =
            serde_json::from_str(r1["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(r1_json["stored_count"], 1);
        assert_eq!(r1_json["memories"][0]["kind"], "episodic");
        assert!(r1_json["memories"][0]["summary"]
            .as_str()
            .unwrap()
            .contains("Neovim"));
        assert!(
            r1_json["memories"][0].get("subject").is_none(),
            "null subject must be omitted in compact MCP projection"
        );
        assert!(
            r1_json.get("blocked_forget_ids").is_none() && r1_json.get("note").is_none(),
            "empty blocked_forget_ids and note must be omitted"
        );
        assert!(r1_json["memories"][0].get("detail_content").is_none());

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

        // 1c. Compact projection with blocked_forget_ids adds actionable note + preserves subject/event_time
        let synth_resp = RememberResponse {
            extracted_count: 1,
            memories: vec![StoredMemory {
                memory: MemoryRecord {
                    id: 7,
                    uuid: "u-7".into(),
                    namespace: "default".into(),
                    memory_kind: MemoryKind::Profile,
                    subject: Some("user".into()),
                    detail_content: "Long detail omitted".into(),
                    detail_tokens: 10,
                    summary_content: "Prefers Rust.".into(),
                    summary_tokens: 4,
                    keywords: vec!["Rust".into()],
                    summary_block_id: 1,
                    source_id: None,
                    event_time: Some("2026-06-01".into()),
                    status: MemoryStatus::Active,
                    access_count: 0,
                    created_at: 1,
                    updated_at: 1,
                },
                new_keywords_appended: vec![],
                keyword_prefix_mutated: false,
                sealed_summary_block_id: None,
                latency_ms: 1,
            }],
            superseded_ids: vec![],
            forgotten_ids: vec![],
            blocked_forget_ids: vec![1, 2, 3, 4],
            skipped_duplicates: 0,
            total_new_keywords: 0,
            latency_ms: 12,
        };
        let compact = format_remember_mcp_result(&synth_resp);
        assert_eq!(compact["memories"][0]["subject"], "user");
        assert_eq!(compact["memories"][0]["event_time"], "2026-06-01");
        assert_eq!(compact["blocked_forget_ids"], json!([1, 2, 3, 4]));
        assert!(compact["note"].as_str().unwrap().contains("guardrails"));

        // 2. haro_recall
        let r3 = handle_tool_call(&engine, "haro_recall", &json!({"query": "editor?"})).await;
        assert_eq!(r3["isError"], false);
        assert!(r3["content"][0]["text"].as_str().unwrap().contains("Neovim"));

        // 3. Admin tools (when enabled): haro_list, haro_sync, haro_stats, haro_compact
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
        assert!(st_text.contains("\"active_memories\": 2"));

        let cp = handle_tool_call(&engine, "haro_compact", &json!({})).await;
        assert_eq!(cp["isError"], false);

        // 4. Removed CRUD tools fail cleanly even if passed directly to handle_tool_call
        for removed in REMOVED_CRUD_TOOLS {
            let err = handle_tool_call(&engine, removed, &json!({})).await;
            assert_eq!(err["isError"], true);
        }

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

        let err_recall = handle_tool_call(&engine, "haro_recall", &json!({"query": "   "})).await;
        assert_eq!(err_recall["isError"], true);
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

        // v0.5 optional config knobs + autonomous write recall + expose_admin_tools precedence
        std::fs::write(
            &cfg_path,
            r#"{
                "base_url": "http://127.0.0.1:8000/v1",
                "max_aggregation_sweep_blocks": 4,
                "aggregation_min_confidence": 0.62,
                "enable_write_semantic_recall": false,
                "max_forget_per_call": 5,
                "expose_admin_tools": true
            }"#,
        )
        .unwrap();
        let resolved_v05 = resolve_config_with(&empty_overrides, &cfg_path, no_env).unwrap();
        assert_eq!(resolved_v05.core_cfg.max_aggregation_sweep_blocks, 4);
        assert!((resolved_v05.core_cfg.aggregation_min_confidence - 0.62).abs() < 1e-6);
        assert!(!resolved_v05.core_cfg.enable_write_semantic_recall);
        assert_eq!(resolved_v05.core_cfg.max_forget_per_call, 5);
        assert!(resolved_v05.expose_admin_tools);

        // Precedence: CLI > config.json > env > false
        let cli_false = ConfigOverrides {
            expose_admin_tools: Some(false),
            ..Default::default()
        };
        let resolved_cli_override = resolve_config_with(&cli_false, &cfg_path, |k| {
            if k == "HARO_EXPOSE_ADMIN_TOOLS" {
                Some("true".into())
            } else {
                None
            }
        })
        .unwrap();
        assert!(!resolved_cli_override.expose_admin_tools);

        let missing_path = cfg_path.with_extension("missing.json");
        let resolved_env_admin = resolve_config_with(&empty_overrides, &missing_path, |k| {
            if k == "HARO_EXPOSE_ADMIN_TOOLS" {
                Some("true".into())
            } else {
                None
            }
        })
        .unwrap();
        assert!(resolved_env_admin.expose_admin_tools);

        let err_env_admin = resolve_config_with(&empty_overrides, &missing_path, |k| {
            if k == "HARO_EXPOSE_ADMIN_TOOLS" {
                Some("maybe".into())
            } else {
                None
            }
        })
        .unwrap_err();
        assert!(format!("{err_env_admin:#}").contains("HARO_EXPOSE_ADMIN_TOOLS"));

        // CLI flag `--expose-admin-tools` parses both bare flag and explicit boolean
        let parsed_bare = Args::try_parse_from(["haro-mcp", "--expose-admin-tools"]).unwrap();
        assert_eq!(parsed_bare.expose_admin_tools, Some(true));
        let parsed_false =
            Args::try_parse_from(["haro-mcp", "--expose-admin-tools=false"]).unwrap();
        assert_eq!(parsed_false.expose_admin_tools, Some(false));

        std::fs::write(&cfg_path, r#"{"aggregation_min_confidence": 1.5}"#).unwrap();
        let err_conf = format!(
            "{:#}",
            resolve_config_with(&empty_overrides, &cfg_path, no_env).unwrap_err()
        );
        assert!(err_conf.contains("aggregation_min_confidence"));
        let _ = std::fs::remove_file(&cfg_path);
    }
}
