use std::fmt;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use haro_mem_core::storage::{expand_tilde_with_home, expand_user_path, user_home_dir};
use haro_mem_core::{HaroConfig, ProfileScanPolicy, TraversalMode};
use serde::Deserialize;

fn redacted_opt(opt: &Option<String>) -> Option<&'static str> {
    opt.as_ref().map(|_| "[REDACTED]")
}

/// Optional JSON configuration file schema shared by `haro-mcp` and `haro` CLI
/// (`~/.haro/config.json` or `--config`). Uses `deny_unknown_fields` so typos like
/// `baseUrl`, `apiKey`, or `model` fail fast with an actionable hint.
#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HaroFileConfig {
    pub db: Option<String>,
    pub base_url: Option<String>,
    pub api_key: Option<String>,
    pub writer_model: Option<String>,
    pub compare_model: Option<String>,
    pub namespace: Option<String>,
    pub fallback_mode: Option<String>,
    pub disable_thinking: Option<bool>,
    pub comparison_context_window: Option<usize>,
    pub latency_token_budget: Option<usize>,
    pub main_model_injection_budget: Option<usize>,
    pub summary_block_token_limit: Option<usize>,
    pub profile_block_token_limit: Option<usize>,
    pub profile_scan_policy: Option<ProfileScanPolicy>,
    pub parallel_profile_scan: Option<bool>,
    pub max_profile_blocks_per_recall: Option<usize>,
    pub max_aggregation_sweep_blocks: Option<usize>,
    pub aggregation_min_confidence: Option<f32>,
    pub max_output_tokens: Option<usize>,
    pub enable_conflict_resolution: Option<bool>,
    pub enable_write_semantic_recall: Option<bool>,
    pub max_forget_per_call: Option<usize>,
    pub enable_multihop_recall: Option<bool>,
    pub expand_session_siblings: Option<bool>,
    pub expose_admin_tools: Option<bool>,
    pub sync_dir: Option<String>,
    pub device_id: Option<String>,
}

impl fmt::Debug for HaroFileConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HaroFileConfig")
            .field("db", &self.db)
            .field("base_url", &self.base_url.as_deref().map(redact_url_for_log))
            .field("api_key", &redacted_opt(&self.api_key))
            .field("writer_model", &self.writer_model)
            .field("compare_model", &self.compare_model)
            .field("namespace", &self.namespace)
            .field("fallback_mode", &self.fallback_mode)
            .field("disable_thinking", &self.disable_thinking)
            .field("comparison_context_window", &self.comparison_context_window)
            .field("latency_token_budget", &self.latency_token_budget)
            .field("main_model_injection_budget", &self.main_model_injection_budget)
            .field("summary_block_token_limit", &self.summary_block_token_limit)
            .field("profile_block_token_limit", &self.profile_block_token_limit)
            .field("profile_scan_policy", &self.profile_scan_policy)
            .field("parallel_profile_scan", &self.parallel_profile_scan)
            .field("max_profile_blocks_per_recall", &self.max_profile_blocks_per_recall)
            .field("max_aggregation_sweep_blocks", &self.max_aggregation_sweep_blocks)
            .field("aggregation_min_confidence", &self.aggregation_min_confidence)
            .field("max_output_tokens", &self.max_output_tokens)
            .field("enable_conflict_resolution", &self.enable_conflict_resolution)
            .field(
                "enable_write_semantic_recall",
                &self.enable_write_semantic_recall,
            )
            .field("max_forget_per_call", &self.max_forget_per_call)
            .field("enable_multihop_recall", &self.enable_multihop_recall)
            .field("expand_session_siblings", &self.expand_session_siblings)
            .field("expose_admin_tools", &self.expose_admin_tools)
            .field("sync_dir", &self.sync_dir)
            .field("device_id", &self.device_id)
            .finish()
    }
}

/// CLI flag overrides passed into `resolve_config_with`.
#[derive(Default, Clone)]
pub struct ConfigOverrides {
    pub config: Option<PathBuf>,
    pub db: Option<PathBuf>,
    pub base_url: Option<String>,
    pub api_key: Option<String>,
    pub writer_model: Option<String>,
    pub compare_model: Option<String>,
    pub namespace: Option<String>,
    pub fallback_mode: Option<String>,
    pub disable_thinking: Option<bool>,
    pub expose_admin_tools: Option<bool>,
    pub sync_dir: Option<String>,
    pub device_id: Option<String>,
}

impl fmt::Debug for ConfigOverrides {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ConfigOverrides")
            .field("config", &self.config)
            .field("db", &self.db)
            .field("base_url", &self.base_url.as_deref().map(redact_url_for_log))
            .field("api_key", &redacted_opt(&self.api_key))
            .field("writer_model", &self.writer_model)
            .field("compare_model", &self.compare_model)
            .field("namespace", &self.namespace)
            .field("fallback_mode", &self.fallback_mode)
            .field("disable_thinking", &self.disable_thinking)
            .field("expose_admin_tools", &self.expose_admin_tools)
            .field("sync_dir", &self.sync_dir)
            .field("device_id", &self.device_id)
            .finish()
    }
}

pub const EXAMPLE_CONFIG_JSON: &str = r#"{
  "db": "~/.haro/memory.db",
  "base_url": "http://127.0.0.1:8000/v1",
  "writer_model": "gpt-4o-mini",
  "compare_model": "gpt-4o-mini",
  "namespace": "default",
  "fallback_mode": "full"
}"#;

pub struct ResolvedHaroConfig {
    pub loaded_config_path: Option<PathBuf>,
    pub db: PathBuf,
    pub base_url: String,
    pub api_key: Option<String>,
    pub writer_model: String,
    pub compare_model: String,
    pub disable_thinking: bool,
    pub expose_admin_tools: bool,
    pub core_cfg: HaroConfig,
}

pub fn redact_url_for_log(raw: &str) -> String {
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

impl fmt::Debug for ResolvedHaroConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResolvedHaroConfig")
            .field("loaded_config_path", &self.loaded_config_path)
            .field("db", &self.db)
            .field("base_url", &redact_url_for_log(&self.base_url))
            .field("api_key", &redacted_opt(&self.api_key))
            .field("writer_model", &self.writer_model)
            .field("compare_model", &self.compare_model)
            .field("disable_thinking", &self.disable_thinking)
            .field("expose_admin_tools", &self.expose_admin_tools)
            .field("core_cfg", &self.core_cfg)
            .finish()
    }
}

fn non_empty_str(opt: Option<String>) -> Option<String> {
    opt.map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

fn expand_tilde_checked(raw: &str) -> Result<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        anyhow::bail!("path must not be empty");
    }
    if trimmed == "~" || trimmed.starts_with("~/") || trimmed.starts_with("~\\") {
        let home = user_home_dir().ok_or_else(|| {
            anyhow::anyhow!(
                "Cannot expand `~` in path `{trimmed}` because neither HOME nor USERPROFILE is set."
            )
        })?;
        Ok(expand_tilde_with_home(trimmed, Some(&home)))
    } else {
        Ok(PathBuf::from(trimmed))
    }
}

fn expand_pathbuf_checked(p: &Path) -> Result<PathBuf> {
    if p.as_os_str().is_empty() {
        anyhow::bail!("path must not be empty");
    }
    if let Some(s) = p.to_str() {
        return expand_tilde_checked(s);
    }
    Ok(expand_user_path(p))
}

pub fn default_config_path() -> PathBuf {
    let home = user_home_dir();
    expand_tilde_with_home("~/.haro/config.json", home.as_deref())
}

pub fn default_db_path() -> PathBuf {
    let home = user_home_dir();
    expand_tilde_with_home("~/.haro/memory.db", home.as_deref())
}

/// Detect whether an OpenAI-compatible `base_url` points to a local loopback server
/// (e.g., `127.0.0.1`, `localhost`, `::1`, `0.0.0.0`), where single-GPU inference servers
/// like `oMLX` / `llama-server` typically run with concurrency=1 and benefit from sequential
/// profile scanning rather than parallel HTTP fan-out.
pub fn is_local_loopback(base_url: &str) -> bool {
    let Ok(parsed) = reqwest::Url::parse(base_url) else {
        return false;
    };
    let Some(host) = parsed.host_str() else {
        return false;
    };
    let lower = host.trim_end_matches('.').to_ascii_lowercase();
    if lower == "localhost"
        || lower == "localhost.localdomain"
        || (lower.len() > ".localhost".len() && lower.ends_with(".localhost"))
    {
        return true;
    }
    let clean = host.trim_start_matches('[').trim_end_matches(']');
    if let Ok(ip) = clean.parse::<std::net::IpAddr>() {
        return match ip {
            std::net::IpAddr::V4(v4) => v4.is_loopback() || v4.is_unspecified(),
            std::net::IpAddr::V6(v6) => {
                v6.is_loopback()
                    || v6.is_unspecified()
                    || v6
                        .to_ipv4_mapped()
                        .is_some_and(|v4| v4.is_loopback() || v4.is_unspecified())
            }
        };
    }
    false
}

fn parse_env_bool(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

pub fn resolve_config(overrides: &ConfigOverrides) -> Result<ResolvedHaroConfig> {
    resolve_config_with(overrides, &default_config_path(), |k| {
        std::env::var(k).ok().filter(|v| !v.trim().is_empty())
    })
}

/// Resolution precedence (highest to lowest):
/// 1. Explicit CLI flags (`--db`, `--base-url`, ...)
/// 2. JSON config file (`--config <path>`, else `HARO_CONFIG`, else default `~/.haro/config.json` if present)
/// 3. Environment variables (`HARO_DB`, `HARO_BASE_URL`, ...) — used for fields omitted from CLI & JSON config
/// 4. Built-in defaults (`~/.haro/memory.db`, `http://127.0.0.1:8000/v1`, `gpt-4o-mini`, ...)
pub fn resolve_config_with<F>(
    overrides: &ConfigOverrides,
    default_cfg_path: &PathBuf,
    get_env: F,
) -> Result<ResolvedHaroConfig>
where
    F: Fn(&str) -> Option<String>,
{
    let explicit_cfg = match overrides.config.as_ref() {
        Some(p) => Some(expand_pathbuf_checked(p).context("Invalid `--config` path")?),
        None => match get_env("HARO_CONFIG") {
            Some(p) => Some(expand_tilde_checked(&p).context("Invalid `HARO_CONFIG` path")?),
            None => None,
        },
    };

    let (loaded_config_path, file_cfg): (Option<PathBuf>, HaroFileConfig) = match explicit_cfg {
        Some(path) => {
            let raw = std::fs::read_to_string(&path).with_context(|| {
                format!(
                    "Cannot read HaroMemory config file `{}`.\nCheck that the path exists and is readable, or create it with:\n{}",
                    path.display(),
                    EXAMPLE_CONFIG_JSON
                )
            })?;
            let parsed = serde_json::from_str(&raw).with_context(|| {
                format!(
                    "Invalid HaroMemory config file `{}` (check JSON syntax and field names).\nExpected schema example:\n{}",
                    path.display(),
                    EXAMPLE_CONFIG_JSON
                )
            })?;
            (Some(path), parsed)
        }
        None if default_cfg_path.is_file() => {
            let raw = std::fs::read_to_string(default_cfg_path).with_context(|| {
                format!(
                    "Cannot read default HaroMemory config file `{}`.",
                    default_cfg_path.display()
                )
            })?;
            let parsed = serde_json::from_str(&raw).with_context(|| {
                format!(
                    "Invalid default HaroMemory config file `{}` (check JSON syntax and field names).\nExpected schema example:\n{}",
                    default_cfg_path.display(),
                    EXAMPLE_CONFIG_JSON
                )
            })?;
            (Some(default_cfg_path.clone()), parsed)
        }
        None => (None, HaroFileConfig::default()),
    };

    let cfg_source = loaded_config_path
        .as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "CLI flags / HARO_* env".to_string());

    let db = if let Some(ref p) = overrides.db {
        expand_pathbuf_checked(p).context("Invalid `--db` CLI path")?
    } else if let Some(ref s) = file_cfg.db {
        expand_tilde_checked(s).with_context(|| format!("Invalid `db` path in {cfg_source}"))?
    } else if let Some(ref s) = get_env("HARO_DB") {
        expand_tilde_checked(s).context("Invalid `HARO_DB` path")?
    } else {
        expand_tilde_checked("~/.haro/memory.db")
            .context("Cannot resolve default DB path (pass `--db` or set `HARO_DB`)")?
    };

    let (base_url, base_url_src) = if let Some(v) = non_empty_str(overrides.base_url.clone()) {
        (v, "CLI `--base-url`".to_string())
    } else if let Some(v) = non_empty_str(file_cfg.base_url) {
        (v, cfg_source.clone())
    } else if let Some(v) = non_empty_str(get_env("HARO_BASE_URL")) {
        (v, "env `HARO_BASE_URL`".to_string())
    } else {
        ("http://127.0.0.1:8000/v1".to_string(), "built-in default".to_string())
    };

    let api_key = non_empty_str(overrides.api_key.clone())
        .or_else(|| non_empty_str(file_cfg.api_key))
        .or_else(|| non_empty_str(get_env("HARO_API_KEY")));

    let writer_model = non_empty_str(overrides.writer_model.clone())
        .or_else(|| non_empty_str(file_cfg.writer_model))
        .or_else(|| non_empty_str(get_env("HARO_WRITER_MODEL")))
        .unwrap_or_else(|| "gpt-4o-mini".to_string());

    let compare_model = non_empty_str(overrides.compare_model.clone())
        .or_else(|| non_empty_str(file_cfg.compare_model))
        .or_else(|| non_empty_str(get_env("HARO_COMPARE_MODEL")))
        .unwrap_or_else(|| writer_model.clone());

    let namespace = non_empty_str(overrides.namespace.clone())
        .or_else(|| non_empty_str(file_cfg.namespace))
        .or_else(|| non_empty_str(get_env("HARO_NAMESPACE")))
        .unwrap_or_else(|| "default".to_string());

    let (fallback_mode, fallback_src) =
        if let Some(v) = non_empty_str(overrides.fallback_mode.clone()) {
            (v, "CLI `--fallback-mode`".to_string())
        } else if let Some(v) = non_empty_str(file_cfg.fallback_mode) {
            (v, cfg_source.clone())
        } else if let Some(v) = non_empty_str(get_env("HARO_FALLBACK_MODE")) {
            (v, "env `HARO_FALLBACK_MODE`".to_string())
        } else {
            ("full".to_string(), "built-in default".to_string())
        };

    let sync_dir = non_empty_str(overrides.sync_dir.clone())
        .or_else(|| non_empty_str(file_cfg.sync_dir))
        .or_else(|| non_empty_str(get_env("HARO_SYNC_DIR")));

    let device_id = non_empty_str(overrides.device_id.clone())
        .or_else(|| non_empty_str(file_cfg.device_id))
        .or_else(|| non_empty_str(get_env("HARO_DEVICE_ID")));

    let env_disable_thinking = match get_env("HARO_DISABLE_THINKING") {
        Some(raw) => match parse_env_bool(&raw) {
            Some(b) => Some(b),
            None => anyhow::bail!(
                "Invalid `HARO_DISABLE_THINKING` value ({raw:?}): expected true/false/1/0/yes/no/on/off."
            ),
        },
        None => None,
    };
    let disable_thinking = overrides
        .disable_thinking
        .or(file_cfg.disable_thinking)
        .or(env_disable_thinking)
        .unwrap_or(true);

    let env_expose_admin_tools = match get_env("HARO_EXPOSE_ADMIN_TOOLS") {
        Some(raw) => match parse_env_bool(&raw) {
            Some(b) => Some(b),
            None => anyhow::bail!(
                "Invalid `HARO_EXPOSE_ADMIN_TOOLS` value ({raw:?}): expected true/false/1/0/yes/no/on/off."
            ),
        },
        None => None,
    };
    let expose_admin_tools = overrides
        .expose_admin_tools
        .or(file_cfg.expose_admin_tools)
        .or(env_expose_admin_tools)
        .unwrap_or(false);

    // Friendly upfront validation so misconfigurations fail fast with clear fix hints
    let parsed_base_url = reqwest::Url::parse(&base_url).ok();
    let valid_base_url = parsed_base_url.as_ref().is_some_and(|u| {
        (u.scheme() == "http" || u.scheme() == "https") && u.host_str().is_some()
    });
    if !valid_base_url {
        anyhow::bail!(
            "Invalid `base_url` ({:?}) in {base_url_src}: must start with `http://` or `https://` and include a valid host (e.g. `http://127.0.0.1:8000/v1`).",
            redact_url_for_log(&base_url)
        );
    }
    if let Some(ref key) = api_key {
        if key.chars().any(|c| c.is_control()) {
            anyhow::bail!("Invalid `api_key`: must not contain ASCII control characters.");
        }
    }
    if namespace.len() > 128
        || namespace.contains("::")
        || namespace.chars().any(|c| c.is_control())
    {
        anyhow::bail!(
            "Invalid `namespace`: must be <= 128 bytes, contain no control characters, and not contain '::'."
        );
    }
    if fallback_mode != "full" && fallback_mode != "early-stop" {
        anyhow::bail!(
            "Invalid `fallback_mode` ({fallback_mode:?}) in {fallback_src}: must be `\"full\"` or `\"early-stop\"`."
        );
    }
    for (field, val) in [
        ("comparison_context_window", file_cfg.comparison_context_window),
        ("latency_token_budget", file_cfg.latency_token_budget),
        ("main_model_injection_budget", file_cfg.main_model_injection_budget),
        ("summary_block_token_limit", file_cfg.summary_block_token_limit),
        ("profile_block_token_limit", file_cfg.profile_block_token_limit),
    ] {
        if let Some(n) = val {
            if !(256..=10_000_000).contains(&n) {
                anyhow::bail!(
                    "Invalid `{field}` ({n}) in {cfg_source}: must be >= 256 tokens (and <= 10000000)."
                );
            }
        }
    }
    if let Some(n) = file_cfg.max_forget_per_call {
        if n > 32 {
            anyhow::bail!("Invalid `max_forget_per_call` ({n}) in {cfg_source}: must be <= 32.");
        }
    }
    if let Some(n) = file_cfg.max_profile_blocks_per_recall {
        if n > 64 {
            anyhow::bail!(
                "Invalid `max_profile_blocks_per_recall` ({n}) in {cfg_source}: must be <= 64."
            );
        }
    }
    if let Some(n) = file_cfg.max_aggregation_sweep_blocks {
        if n > 64 {
            anyhow::bail!(
                "Invalid `max_aggregation_sweep_blocks` ({n}) in {cfg_source}: must be <= 64."
            );
        }
    }
    if let Some(n) = file_cfg.max_output_tokens {
        if !(512..=1_048_576).contains(&n) {
            anyhow::bail!(
                "Invalid `max_output_tokens` ({n}) in {cfg_source}: must be between 512 and 1048576 tokens."
            );
        }
    }
    if let Some(v) = file_cfg.aggregation_min_confidence {
        if !v.is_finite() || !(0.0..=1.0).contains(&v) {
            anyhow::bail!(
                "Invalid `aggregation_min_confidence` ({v}) in {cfg_source}: must be a finite number in [0.0, 1.0]."
            );
        }
    }

    let mut core_cfg = HaroConfig {
        namespace,
        model_version: compare_model.clone(),
        sync_dir,
        device_id,
        ..Default::default()
    };
    if let Some(w) = file_cfg.comparison_context_window {
        core_cfg.comparison_context_window = w;
    }
    if let Some(b) = file_cfg.latency_token_budget {
        core_cfg.latency_token_budget = b;
        core_cfg.cost_token_budget = b;
    }
    if let Some(b) = file_cfg.main_model_injection_budget {
        core_cfg.main_model_injection_budget = b;
    }
    if let Some(l) = file_cfg.summary_block_token_limit {
        core_cfg.summary_block_token_limit = l;
    }
    if let Some(l) = file_cfg.profile_block_token_limit {
        core_cfg.profile_block_token_limit = l;
    }
    if let Some(p) = file_cfg.profile_scan_policy {
        core_cfg.profile_scan_policy = p;
    }
    core_cfg.parallel_profile_scan = file_cfg
        .parallel_profile_scan
        .unwrap_or_else(|| !is_local_loopback(&base_url));
    if let Some(n) = file_cfg.max_profile_blocks_per_recall {
        core_cfg.max_profile_blocks_per_recall = n;
    }
    if let Some(n) = file_cfg.max_aggregation_sweep_blocks {
        core_cfg.max_aggregation_sweep_blocks = n;
    }
    if let Some(v) = file_cfg.aggregation_min_confidence {
        core_cfg.aggregation_min_confidence = v;
    }
    if let Some(m) = file_cfg.max_output_tokens {
        core_cfg.max_output_tokens = m;
    }
    if let Some(v) = file_cfg.enable_conflict_resolution {
        core_cfg.enable_conflict_resolution = v;
    }
    if let Some(v) = file_cfg.enable_write_semantic_recall {
        core_cfg.enable_write_semantic_recall = v;
    }
    if let Some(n) = file_cfg.max_forget_per_call {
        core_cfg.max_forget_per_call = n;
    }
    if let Some(v) = file_cfg.enable_multihop_recall {
        core_cfg.enable_multihop_recall = v;
    }
    if let Some(v) = file_cfg.expand_session_siblings {
        core_cfg.expand_session_siblings = v;
    }
    core_cfg.fallback_mode = if fallback_mode == "early-stop" {
        TraversalMode::BudgetEarlyStop {
            target_count: 5,
            max_context_tokens: core_cfg.main_model_injection_budget,
            early_stop_confidence: 0.95,
        }
    } else {
        TraversalMode::FullRecall { timeout_ms: None }
    };

    Ok(ResolvedHaroConfig {
        loaded_config_path,
        db,
        base_url,
        api_key,
        writer_model,
        compare_model,
        disable_thinking,
        expose_admin_tools,
        core_cfg,
    })
}
