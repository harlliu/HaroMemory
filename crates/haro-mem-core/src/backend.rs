use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{HaroError, Result};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TokenUsage {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
}

#[derive(Debug, Clone)]
pub struct CompletionRequest {
    /// Static/append-only fixed prefix (mapped to `system` message for exact KV cache prefix reuse).
    pub system_prefix: String,
    /// Dynamic query suffix (mapped to `user` message).
    pub user_suffix: String,
    /// Optional cache key hint for engines supporting explicit KV slot/prefix persistence.
    pub prefix_cache_key: Option<String>,
    pub temperature: f32,
    pub max_tokens: usize,
}

#[derive(Debug, Clone)]
pub struct CompletionResponse {
    pub text: String,
    pub usage: TokenUsage,
    pub latency_ms: u64,
}

/// Pluggable LLM backend trait (Dependency Inversion boundary for `haro-mem-core`).
///
/// `haro-mem-core` itself has **zero HTTP / TLS / network dependencies**. Upper layers supply
/// concrete implementations:
/// - `haro_mem_mcp::OpenAiCompatBackend` (HTTP adapter for oMLX, llama-server, vLLM, SGLang, DeepSeek)
/// - `haro_mem_ffi::FfiLlmBackend` (UniFFI callback interface implemented by iOS Swift / Android Kotlin / Python host apps)
/// - `MockBackend` for deterministic unit tests
#[async_trait]
pub trait LlmBackend: Send + Sync {
    fn model_id(&self) -> &str;

    async fn complete(&self, req: CompletionRequest) -> Result<CompletionResponse>;

    /// Optional hint to asynchronously pre-warm/prefetch a block's prefix KV cache from disk/RAM into VRAM.
    async fn prefetch_prefix(&self, _prefix_cache_key: &str, _system_prefix: &str) {
        // Default no-op; native llama.cpp / LMCache / oMLX engines can override for overlapped I/O prefetch.
    }
}

fn try_parse_direct_or_fenced_json_object(s: &str) -> Option<Value> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        if v.is_object() {
            return Some(v);
        }
    }
    // Strip a single outer markdown code fence (e.g. ```json\n{...}\n```)
    if let Some(rest) = trimmed.strip_prefix("```") {
        if let Some(nl) = rest.find('\n') {
            let body = rest[nl + 1..].trim_end();
            if let Some(inner) = body.strip_suffix("```") {
                if let Ok(v) = serde_json::from_str::<Value>(inner.trim()) {
                    if v.is_object() {
                        return Some(v);
                    }
                }
            }
        }
    }
    None
}

/// Find the first valid balanced JSON object in `s` that starts strictly before `pos` and spans past `pos`.
fn find_json_object_spanning(s: &str, pos: usize) -> Option<Value> {
    const MAX_SCAN_ATTEMPTS: usize = 64;
    let bytes = s.as_bytes();
    let limit = pos.min(bytes.len());
    let mut attempts = 0usize;
    for idx in 0..limit {
        if bytes[idx] == b'{' {
            attempts += 1;
            if attempts > MAX_SCAN_ATTEMPTS {
                break;
            }
            let mut depth = 0usize;
            let mut in_str = false;
            let mut escape = false;
            for (j, &b) in bytes[idx..].iter().enumerate() {
                if in_str {
                    if escape {
                        escape = false;
                    } else if b == b'\\' {
                        escape = true;
                    } else if b == b'"' {
                        in_str = false;
                    }
                } else {
                    match b {
                        b'"' => in_str = true,
                        b'{' => depth += 1,
                        b'}' => {
                            depth = depth.saturating_sub(1);
                            if depth == 0 {
                                let end = idx + j;
                                if end > pos {
                                    if let Ok(v) = serde_json::from_str::<Value>(&s[idx..=end]) {
                                        if v.is_object() {
                                            return Some(v);
                                        }
                                    }
                                }
                                break;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    None
}

fn try_parse_json_object(trimmed: &str) -> Option<Value> {
    if let Some(v) = try_parse_direct_or_fenced_json_object(trimmed) {
        return Some(v);
    }
    // Outermost `{ ... }`
    if let (Some(start), Some(end)) = (trimmed.find('{'), trimmed.rfind('}')) {
        if end > start {
            let slice = &trimmed[start..=end];
            if let Ok(v) = serde_json::from_str::<Value>(slice) {
                if v.is_object() {
                    return Some(v);
                }
            }
        }
    }
    // Balanced `{ ... }` scan (handles `{x}` prose before/after the JSON, bounded against O(N²) DoS)
    const MAX_SCAN_ATTEMPTS: usize = 64;
    let bytes = trimmed.as_bytes();
    let mut idx = 0usize;
    let mut attempts = 0usize;
    while idx < bytes.len() {
        if bytes[idx] == b'{' {
            attempts += 1;
            if attempts > MAX_SCAN_ATTEMPTS {
                break;
            }
            let mut depth = 0usize;
            let mut in_str = false;
            let mut escape = false;
            for (j, &b) in bytes[idx..].iter().enumerate() {
                if in_str {
                    if escape {
                        escape = false;
                    } else if b == b'\\' {
                        escape = true;
                    } else if b == b'"' {
                        in_str = false;
                    }
                } else {
                    match b {
                        b'"' => in_str = true,
                        b'{' => depth += 1,
                        b'}' => {
                            depth = depth.saturating_sub(1);
                            if depth == 0 {
                                let cand = &trimmed[idx..=idx + j];
                                if let Ok(v) = serde_json::from_str::<Value>(cand) {
                                    if v.is_object() {
                                        return Some(v);
                                    }
                                }
                                break;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        idx += 1;
    }
    None
}

/// Robustly strip `<think>...</think>` blocks (including chat-template-prefilled orphan `</think>`
/// tags) and markdown code fences, then extract the JSON object.
pub fn extract_json_object(raw: &str) -> Result<Value> {
    // 0. If the raw text (direct or outer markdown fenced) is already a valid JSON object,
    //    return immediately so literal `<think>` / `</think>` mentions inside JSON strings are never altered.
    if let Some(v) = try_parse_direct_or_fenced_json_object(raw) {
        return Ok(v);
    }

    // 1. Remove paired `<think>...</think>` blocks (bounded iterations against adversarial repetition),
    //    stopping if the remaining text is already valid JSON or `<think>` lies inside a valid JSON object.
    const MAX_THINK_ITERS: usize = 32;
    let mut cleaned = raw.to_string();
    let mut think_iters = 0usize;
    while let Some(s) = cleaned.find("<think>") {
        think_iters += 1;
        if think_iters > MAX_THINK_ITERS {
            break;
        }
        if let Some(v) = try_parse_direct_or_fenced_json_object(&cleaned) {
            return Ok(v);
        }
        if s > 0 {
            if let Some(v) = find_json_object_spanning(&cleaned, s) {
                return Ok(v);
            }
        }
        let after_open = s + "<think>".len();
        if let Some(rel_e) = cleaned[after_open..].find("</think>") {
            let e = after_open + rel_e + "</think>".len();
            cleaned.replace_range(s..e, "");
        } else {
            break;
        }
    }

    // 1b. Handle chat-template-prefilled reasoning where only a closing `</think>` appears before JSON.
    //     First scan left-to-right for a strict direct/fenced JSON object so the real prefilled `</think>`
    //     wins over any literal `</think>` inside JSON string values.
    if !cleaned.contains("<think>") {
        for (pos, _) in cleaned.match_indices("</think>").take(MAX_THINK_ITERS) {
            let after_close = cleaned[pos + "</think>".len()..].trim();
            if let Some(v) = try_parse_direct_or_fenced_json_object(after_close) {
                return Ok(v);
            }
        }
        if let Some(last_close) = cleaned.rfind("</think>") {
            if find_json_object_spanning(&cleaned, last_close).is_none() {
                let after_close = cleaned[last_close + "</think>".len()..].trim();
                if let Some(v) = try_parse_json_object(after_close) {
                    return Ok(v);
                }
            }
        }
    }

    let trimmed = cleaned.trim();
    if let Some(v) = try_parse_json_object(trimmed) {
        return Ok(v);
    }

    Err(HaroError::ModelParse(format!(
        "failed to extract JSON object from model output: {}",
        trimmed.chars().take(200).collect::<String>()
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_json_after_think_tags_and_fences() {
        let raw = "<think>let me check keywords</think>\n```json\n{\"kw_ids\": [1, 3], \"keywords\": [\"Rust\"]}\n```";
        let v = extract_json_object(raw).unwrap();
        assert_eq!(v["kw_ids"][0], 1);
        assert_eq!(v["keywords"][0], "Rust");
    }

    #[test]
    fn extract_json_handles_utf8_errors_nested_braces_and_prose() {
        // 1. Long Chinese non-JSON error MUST NOT panic on char boundary!
        let chinese_err = "很抱歉，模型输出了非结构化中文说明文本。".repeat(25);
        let err = extract_json_object(&chinese_err).unwrap_err();
        assert!(err.to_string().contains("failed to extract JSON object"));

        // 2. Multiple <think> blocks + prose before/after + braces inside string value
        let messy = "<think>step 1</think>Sure! <think>step 2</think> Here is JSON: {\"detail\": \"Use format!(\\\"{x}\\\") in Rust\", \"ok\": true} hope this helps!";
        let v = extract_json_object(messy).unwrap();
        assert_eq!(v["ok"], true);
        assert!(v["detail"].as_str().unwrap().contains("{x}"));

        // 3. Chat-template-prefilled orphan `</think>` + prose with `{x}` before JSON
        let prefilled = "thinking about {braces}...\n</think>\nSure: {\"ok\": true}";
        let v2 = extract_json_object(prefilled).unwrap();
        assert_eq!(v2["ok"], true);

        // 4. Literal `<think>` / `</think>` inside fenced & prefixed JSON string values must be preserved!
        let fenced_think = "```json\n{\"detail\": \"Model emits <think>CoT</think> tags\", \"summary\": \"Handles </think>\"}\n```";
        let v3 = extract_json_object(fenced_think).unwrap();
        assert_eq!(v3["detail"], "Model emits <think>CoT</think> tags");
        assert_eq!(v3["summary"], "Handles </think>");

        let prefixed_and_literal = "reasoning...\n</think>\n{\"memories\": [{\"detail\": \"Use </think> tag\", \"summary\": \"s1\"}, {\"detail\": \"Second\", \"summary\": \"s2\"}]}";
        let v4 = extract_json_object(prefixed_and_literal).unwrap();
        assert_eq!(v4["memories"].as_array().unwrap().len(), 2);
        assert_eq!(v4["memories"][0]["detail"], "Use </think> tag");

        // 5. Empty string & unclosed braces return ModelParse cleanly
        assert!(extract_json_object("").is_err());
        assert!(extract_json_object("{broken json").is_err());
        assert!(extract_json_object("<think>unclosed think only").is_err());
    }
}
