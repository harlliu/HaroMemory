use std::io::{IsTerminal, Read};
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use haro_mem_core::storage::expand_user_path;
use haro_mem_core::{HaroEngine, MemoryKind, RememberRequest, SessionTurn};
use haro_mem_mcp::{resolve_config, ConfigOverrides, OpenAiCompatBackend};

#[derive(Parser)]
#[command(
    name = "haro",
    version,
    about = "HaroMemory — Vectorless, Prefix-KV-Cached Hierarchical Memory Engine for On-Device AI Agents"
)]
struct Cli {
    /// Optional JSON configuration file path (defaults to ~/.haro/config.json if present)
    #[arg(long, short = 'c', global = true)]
    config: Option<PathBuf>,

    /// Path to SQLite memory database file (overrides config file & HARO_DB)
    #[arg(long, global = true)]
    db: Option<PathBuf>,

    /// OpenAI-compatible LLM endpoint (overrides config file & HARO_BASE_URL)
    #[arg(long, global = true)]
    base_url: Option<String>,

    /// Optional Bearer API key (overrides config file & HARO_API_KEY)
    #[arg(long, global = true)]
    api_key: Option<String>,

    /// Model used for 3-layer memory extraction on write (overrides config file & HARO_WRITER_MODEL)
    #[arg(long, global = true)]
    writer_model: Option<String>,

    /// Lightweight comparison model used for keyword routing & fallback (defaults to writer_model)
    #[arg(long, global = true)]
    compare_model: Option<String>,

    /// Multi-tenant / multi-agent isolation namespace (overrides config file & HARO_NAMESPACE)
    #[arg(long, global = true)]
    namespace: Option<String>,

    /// Fallback traversal mode: "full" or "early-stop" (overrides config file & HARO_FALLBACK_MODE)
    #[arg(long, global = true)]
    fallback_mode: Option<String>,

    /// Whether to pass `chat_template_kwargs: {enable_thinking: false}` (auto-disabled if unsupported)
    #[arg(long, global = true)]
    disable_thinking: Option<bool>,

    /// Optional shared directory for single-writer Op-Log sync (overrides config file & HARO_SYNC_DIR)
    #[arg(long, global = true)]
    sync_dir: Option<String>,

    /// Optional unique device/agent ID for Op-Log ownership (overrides config file & HARO_DEVICE_ID)
    #[arg(long, global = true)]
    device_id: Option<String>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Extract atomic 3-layer memories via LLM from text or a multi-turn conversation JSON file/stdin
    Remember {
        /// Optional raw text note (omit to read turns JSON via --file or stdin)
        #[arg(conflicts_with = "file")]
        text: Option<String>,
        /// Path to JSON file containing [{"role": "...", "content": "..."}]
        #[arg(long)]
        file: Option<PathBuf>,
        /// Optional session timestamp for anchoring relative dates
        #[arg(long)]
        session_time: Option<String>,
        /// Optional caller-defined session/thread source ID
        #[arg(long)]
        source_id: Option<String>,
        /// Maximum atomic memories to extract (default: 8)
        #[arg(long)]
        max_memories: Option<usize>,
    },
    /// Store a pre-structured 3-layer memory directly with zero LLM calls
    RememberStructured {
        #[arg(long)]
        detail: String,
        #[arg(long)]
        summary: String,
        /// Comma-separated keywords (e.g. "PostgreSQL,PgBouncer,pooling")
        #[arg(long, required = true, value_delimiter = ',')]
        keywords: Vec<String>,
        /// Memory kind: "episodic" (default) or "profile" (enduring preference/rule/trait)
        #[arg(long, default_value = "episodic")]
        kind: String,
        /// Optional canonical subject entity (e.g. "user", "haro-mem"); defaults to "user" when --kind profile
        #[arg(long)]
        subject: Option<String>,
        #[arg(long)]
        source_id: Option<String>,
        #[arg(long)]
        event_time: Option<String>,
    },
    /// Recall relevant memories for a query or task context summary
    Recall {
        /// Query or current task context summary
        query: String,
        /// Print full JSON output including trace telemetry
        #[arg(long)]
        json: bool,
    },
    /// Update an existing memory atomically (extract new -> tombstone old + insert new in one transaction)
    Update {
        id: i64,
        text: String,
    },
    /// Logically forget (tombstone) a memory without invalidating sealed blocks
    Forget {
        id: i64,
    },
    /// List active long-term memories in reverse chronological order (newest first)
    List {
        /// Maximum number of memories to display (1..=500, default: 20)
        #[arg(long, default_value_t = 20)]
        limit: usize,
        /// Number of newest memories to skip for pagination (default: 0)
        #[arg(long, default_value_t = 0)]
        offset: usize,
        /// Print full JSON output
        #[arg(long)]
        json: bool,
    },
    /// Run idle-time compaction for dead keywords & dirty sealed summary blocks
    Compact,
    /// Show memory store and block statistics
    Stats,
    /// Run bidirectional Op-Log sync with configured `--sync-dir`
    Sync,
    /// Export collected feedback triples as JSONL for small-model fine-tuning
    ExportFeedback,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let resolved = resolve_config(&ConfigOverrides {
        config: cli.config,
        db: cli.db,
        base_url: cli.base_url,
        api_key: cli.api_key,
        writer_model: cli.writer_model,
        compare_model: cli.compare_model,
        namespace: cli.namespace,
        fallback_mode: cli.fallback_mode,
        disable_thinking: cli.disable_thinking,
        expose_admin_tools: None,
        sync_dir: cli.sync_dir,
        device_id: cli.device_id,
    })?;

    let mut writer = OpenAiCompatBackend::new(&resolved.base_url, &resolved.writer_model)
        .with_disable_thinking(resolved.disable_thinking);
    let mut comparator = OpenAiCompatBackend::new(&resolved.base_url, &resolved.compare_model)
        .with_disable_thinking(resolved.disable_thinking);
    if let Some(ref key) = resolved.api_key {
        writer = writer.with_api_key(key);
        comparator = comparator.with_api_key(key);
    }

    let engine = HaroEngine::open(
        &resolved.db,
        resolved.core_cfg,
        Arc::new(writer),
        Arc::new(comparator),
    )?;

    match cli.command {
        Commands::Remember {
            text,
            file,
            session_time,
            source_id,
            max_memories,
        } => {
            let turns: Vec<SessionTurn> = if let Some(t) = text {
                if t.trim().is_empty() {
                    anyhow::bail!("`text` must not be empty");
                }
                vec![SessionTurn {
                    role: "user".to_string(),
                    content: t,
                }]
            } else {
                let raw_json = match file {
                    Some(path) => {
                        let expanded = expand_user_path(&path);
                        std::fs::read_to_string(&expanded).with_context(|| {
                            format!("failed to read turns JSON file `{}`", expanded.display())
                        })?
                    }
                    None => {
                        if std::io::stdin().is_terminal() {
                            anyhow::bail!(
                                "No text provided. Pass a note (`haro remember \"...\"`), `--file <turns.json>`, or pipe JSON via stdin."
                            );
                        }
                        let mut buf = String::new();
                        std::io::stdin().read_to_string(&mut buf)?;
                        buf
                    }
                };
                let parsed: Vec<SessionTurn> = serde_json::from_str(&raw_json).context(
                    "invalid turns JSON (expected array of {\"role\": \"...\", \"content\": \"...\"})",
                )?;
                if parsed.is_empty() {
                    anyhow::bail!("`turns` JSON array must not be empty");
                }
                for (i, turn) in parsed.iter().enumerate() {
                    if turn.role.trim().is_empty() || turn.content.trim().is_empty() {
                        anyhow::bail!("turn[{i}] must have non-empty `role` and `content`");
                    }
                }
                parsed
            };
            let req = RememberRequest {
                turns,
                session_time: session_time
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty()),
                source_id: source_id
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty()),
                max_memories,
            };
            let res = engine.remember(&req).await?;
            if res.extracted_count == 0
                && (!res.forgotten_ids.is_empty() || !res.superseded_ids.is_empty())
            {
                println!(
                    "Processed memory maintenance in {} ms (superseded={:?}, forgotten={:?}, skipped_duplicates={})",
                    res.latency_ms,
                    res.superseded_ids,
                    res.forgotten_ids,
                    res.skipped_duplicates
                );
            } else {
                println!(
                    "Extracted & stored {} atomic memories ({} new KWs) in {} ms (superseded={:?}, forgotten={:?}, skipped_duplicates={})",
                    res.extracted_count,
                    res.total_new_keywords,
                    res.latency_ms,
                    res.superseded_ids,
                    res.forgotten_ids,
                    res.skipped_duplicates
                );
            }
            for item in &res.memories {
                println!(
                    "  [#{id} | {kind}] {summary} | KWs: {kws:?}",
                    id = item.memory.id,
                    kind = item.memory.memory_kind.as_str(),
                    summary = item.memory.summary_content,
                    kws = item.memory.keywords
                );
            }
            if !res.blocked_forget_ids.is_empty() {
                eprintln!(
                    "WARNING: Blocked forget/redact on memory IDs {:?} due to safety guardrails (blast-radius cap or conflicting targets). Narrow the request or run `haro forget <id>` manually.",
                    res.blocked_forget_ids
                );
            }
        }
        Commands::RememberStructured {
            detail,
            summary,
            keywords,
            kind,
            subject,
            source_id,
            event_time,
        } => {
            if detail.trim().is_empty() {
                anyhow::bail!("`--detail` must not be empty");
            }
            if summary.trim().is_empty() {
                anyhow::bail!("`--summary` must not be empty");
            }
            let memory_kind = match kind.trim().to_ascii_lowercase().as_str() {
                "episodic" => MemoryKind::Episodic,
                "profile" => MemoryKind::Profile,
                other => {
                    anyhow::bail!(
                        "invalid `--kind` ({other:?}): expected `episodic` or `profile`"
                    );
                }
            };
            let clean_keywords: Vec<String> = keywords
                .into_iter()
                .map(|k| k.trim().to_string())
                .filter(|k| !k.is_empty())
                .collect();
            if clean_keywords.is_empty() {
                anyhow::bail!("`--keywords` must contain at least one non-empty keyword");
            }
            let clean_subject = subject.as_deref().map(str::trim).filter(|s| !s.is_empty());
            let clean_source_id = source_id.as_deref().map(str::trim).filter(|s| !s.is_empty());
            let clean_event_time = event_time
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let res = engine.remember_structured_typed(
                memory_kind,
                clean_subject,
                detail.trim(),
                summary.trim(),
                &clean_keywords,
                clean_source_id,
                clean_event_time,
            )?;
            println!(
                "Stored structured {} memory #{} in {} ms",
                res.memory.memory_kind.as_str(),
                res.memory.id,
                res.latency_ms
            );
            if let Some(ref subj) = res.memory.subject {
                println!("  Subject : {subj}");
            }
            println!("  Summary : {}", res.memory.summary_content);
            println!("  Keywords: {:?}", res.memory.keywords);
            println!(
                "  New KWs appended to prefix tail: {:?} (prefix_mutated={})",
                res.new_keywords_appended, res.keyword_prefix_mutated
            );
        }
        Commands::Recall { query, json } => {
            if query.trim().is_empty() {
                anyhow::bail!("`query` must not be empty");
            }
            let res = engine.recall(&query).await?;
            if json {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else {
                println!(
                    "Route: {:?} | Fallback: {:?} | Latency: {} ms | LLM calls: {}",
                    res.trace.route,
                    res.trace.fallback_reason,
                    res.trace.latency_ms,
                    res.trace.llm_calls
                );
                println!(
                    "Prefix KV Cache: {}/{} prompt tokens cached ({:.1}%) | Selected KWs: {:?}",
                    res.trace.total_cached_tokens,
                    res.trace.total_prompt_tokens,
                    res.trace.prefix_cache_hit_ratio() * 100.0,
                    res.trace.selected_keywords
                );
                println!("Matched memories: {}", res.memories.len());
                for m in &res.memories {
                    println!(
                        "\n[#{id} | {gran:?} | conf={conf:.2}]\n{content}",
                        id = m.memory_id,
                        gran = m.granularity,
                        conf = m.confidence,
                        content = m.content
                    );
                }
            }
        }
        Commands::Update { id, text } => {
            if text.trim().is_empty() {
                anyhow::bail!("`text` must not be empty");
            }
            let res = engine.update(id, &text).await?;
            let new_ids: Vec<i64> = res.memories.iter().map(|m| m.memory.id).collect();
            println!(
                "Superseded memory #{} -> new memories {:?} ({} ms)",
                id, new_ids, res.latency_ms
            );
        }
        Commands::Forget { id } => {
            let ok = engine.forget(id)?;
            println!("Tombstoned memory #{}: {}", id, ok);
        }
        Commands::List {
            limit,
            offset,
            json,
        } => {
            if limit == 0 || limit > 500 {
                anyhow::bail!("`--limit` must be between 1 and 500 (got {limit})");
            }
            let memories = engine.list_memories(limit, offset)?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "count": memories.len(),
                        "limit": limit,
                        "offset": offset,
                        "memories": memories
                    }))?
                );
            } else if memories.is_empty() {
                println!("No active memories found (limit={limit}, offset={offset}).");
            } else {
                println!(
                    "Active memories ({} shown, limit={}, offset={}):",
                    memories.len(),
                    limit,
                    offset
                );
                for m in &memories {
                    let subj = m
                        .subject
                        .as_deref()
                        .map(|s| format!(" | subj={s}"))
                        .unwrap_or_default();
                    let et = m
                        .event_time
                        .as_deref()
                        .map(|s| format!(" | event={s}"))
                        .unwrap_or_default();
                    println!(
                        "  [#{id} | {kind}{subj}{et}] {summary} | KWs: {kws:?}",
                        id = m.id,
                        kind = m.memory_kind.as_str(),
                        summary = m.summary_content,
                        kws = m.keywords
                    );
                }
            }
        }
        Commands::Compact => {
            let rep = engine.compact()?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
        }
        Commands::Stats => {
            let st = engine.stats()?;
            println!("{}", serde_json::to_string_pretty(&st)?);
        }
        Commands::Sync => {
            if engine.config().sync_dir.is_none() {
                eprintln!(
                    "Hint: `sync_dir` is not configured. Pass `--sync-dir <path>` or set `\"sync_dir\"` in `~/.haro/config.json`."
                );
            }
            let rep = engine.sync()?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
        }
        Commands::ExportFeedback => {
            let out = engine.export_feedback_jsonl()?;
            if !out.is_empty() {
                println!("{out}");
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parses_list_subcommand_defaults_and_flags() {
        let cli_def = Cli::try_parse_from(["haro", "list"]).unwrap();
        match cli_def.command {
            Commands::List {
                limit,
                offset,
                json,
            } => {
                assert_eq!(limit, 20);
                assert_eq!(offset, 0);
                assert!(!json);
            }
            _ => panic!("expected Commands::List"),
        }

        let cli_custom =
            Cli::try_parse_from(["haro", "list", "--limit", "50", "--offset", "10", "--json"])
                .unwrap();
        match cli_custom.command {
            Commands::List {
                limit,
                offset,
                json,
            } => {
                assert_eq!(limit, 50);
                assert_eq!(offset, 10);
                assert!(json);
            }
            _ => panic!("expected Commands::List"),
        }
    }
}
