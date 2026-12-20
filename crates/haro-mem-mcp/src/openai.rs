use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use haro_mem_core::{
    CompletionRequest, CompletionResponse, HaroError, LlmBackend, Result, TokenUsage,
};
use serde_json::{json, Value};

/// OpenAI-compatible HTTP LLM backend living in the MCP/desktop transport layer
/// (works with official OpenAI, Azure OpenAI, DeepSeek, Groq, Mistral, Gemini OpenAI-compat,
/// Ollama, llama-server, vLLM, SGLang, oMLX, etc.).
///
/// Kept intentionally out of `haro-mem-core` and `haro-mem-ffi` so the embedded core and
/// mobile SDK binaries carry zero HTTP/TLS dependencies.
#[derive(Clone)]
pub struct OpenAiCompatBackend {
    client: reqwest::Client,
    base_url: String,
    api_key: Option<String>,
    model: String,
    disable_thinking: bool,
    /// Latches `true` if the upstream endpoint rejects provider thinking-disable parameters
    /// (`chat_template_kwargs` or DeepSeek `thinking`) with HTTP 400/422, ensuring seamless
    /// compatibility with strict OpenAI-compatible APIs without wasted retries.
    chat_template_kwargs_rejected: Arc<AtomicBool>,
}

impl fmt::Debug for OpenAiCompatBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAiCompatBackend")
            .field("base_url", &crate::config::redact_url_for_log(&self.base_url))
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("model", &self.model)
            .field("disable_thinking", &self.disable_thinking)
            .field(
                "chat_template_kwargs_rejected",
                &self.chat_template_kwargs_rejected.load(Ordering::Relaxed),
            )
            .finish()
    }
}

fn normalized_host(base_url: &str) -> Option<String> {
    let parsed = reqwest::Url::parse(base_url).ok()?;
    let host = parsed.host_str()?;
    Some(host.trim_end_matches('.').to_ascii_lowercase())
}

fn is_strict_cloud_openai_host(base_url: &str) -> bool {
    let Some(host) = normalized_host(base_url) else {
        return false;
    };
    matches!(
        host.as_str(),
        "api.openai.com"
            | "api.groq.com"
            | "generativelanguage.googleapis.com"
            | "api.mistral.ai"
            | "api.anthropic.com"
            | "openai.azure.com"
    ) || host.ends_with(".openai.azure.com")
}

fn is_deepseek_official_host(base_url: &str) -> bool {
    normalized_host(base_url).as_deref() == Some("api.deepseek.com")
}

fn build_completions_url(base_url: &str) -> String {
    if let Ok(mut parsed) = reqwest::Url::parse(base_url) {
        let base_path = parsed.path().trim_end_matches('/');
        let new_path = if base_path.is_empty() {
            "/chat/completions".to_string()
        } else {
            format!("{base_path}/chat/completions")
        };
        parsed.set_path(&new_path);
        return parsed.into();
    }
    format!("{}/chat/completions", base_url.trim_end_matches('/'))
}

fn is_insufficient_quota_error(body: &str) -> bool {
    body.to_ascii_lowercase().contains("insufficient_quota")
}

fn is_chat_template_kwargs_rejection(status_code: u16, body: &str) -> bool {
    if status_code != 400 && status_code != 422 {
        return false;
    }
    let lower = body.to_ascii_lowercase();
    lower.contains("chat_template_kwargs")
        || lower.contains("thinking")
        || lower.contains("unrecognized request argument")
        || lower.contains("extra_forbidden")
        || lower.contains("unknown parameter")
        || lower.contains("unknown field")
}

fn parse_retry_after_ms(headers: &reqwest::header::HeaderMap) -> Option<u64> {
    let raw = headers.get(reqwest::header::RETRY_AFTER)?.to_str().ok()?;
    let secs = raw.trim().parse::<u64>().ok()?;
    Some(secs.min(60) * 1000)
}

fn build_http_client(timeout: Duration) -> reqwest::Client {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .timeout(timeout)
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .expect("reqwest client")
}

async fn read_bounded_response_text(mut resp: reqwest::Response, max_bytes: usize) -> std::result::Result<String, String> {
    let mut buf: Vec<u8> = Vec::new();
    while let Some(chunk) = resp.chunk().await.map_err(|e| format!("http body read error: {}", e.without_url()))? {
        if buf.len().saturating_add(chunk.len()) > max_bytes {
            return Err(format!("http response body exceeded {max_bytes} byte limit"));
        }
        buf.extend_from_slice(&chunk);
    }
    String::from_utf8(buf).map_err(|e| format!("http response invalid UTF-8: {e}"))
}

impl OpenAiCompatBackend {
    pub fn new(base_url: impl Into<String>, model: impl Into<String>) -> Self {
        let raw = base_url.into();
        let trimmed = raw.trim();
        let base_url = if trimmed.contains('?') {
            trimmed.to_string()
        } else {
            trimmed.trim_end_matches('/').to_string()
        };
        let pre_rejected = is_strict_cloud_openai_host(&base_url);
        Self {
            client: build_http_client(Duration::from_secs(120)),
            base_url,
            api_key: None,
            model: model.into(),
            disable_thinking: true,
            chat_template_kwargs_rejected: Arc::new(AtomicBool::new(pre_rejected)),
        }
    }

    pub fn with_api_key(mut self, key: impl Into<String>) -> Self {
        let k = key.into();
        let trimmed = k.trim();
        if !trimmed.is_empty() {
            self.api_key = Some(trimmed.to_string());
        }
        self
    }

    pub fn with_disable_thinking(mut self, disable: bool) -> Self {
        self.disable_thinking = disable;
        self
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.client = build_http_client(timeout);
        self
    }

    fn build_request_payload(
        &self,
        req: &CompletionRequest,
        send_thinking_kwargs: bool,
    ) -> Value {
        let mut payload = json!({
            "model": self.model,
            "messages": [
                { "role": "system", "content": req.system_prefix },
                { "role": "user", "content": req.user_suffix }
            ],
            "temperature": req.temperature,
            "max_tokens": req.max_tokens,
            "stream": false
        });
        if send_thinking_kwargs {
            if let Some(obj) = payload.as_object_mut() {
                if is_deepseek_official_host(&self.base_url) {
                    obj.insert("thinking".to_string(), json!({ "type": "disabled" }));
                } else {
                    obj.insert(
                        "chat_template_kwargs".to_string(),
                        json!({ "enable_thinking": false }),
                    );
                }
            }
        }
        payload
    }
}

#[async_trait]
impl LlmBackend for OpenAiCompatBackend {
    fn model_id(&self) -> &str {
        &self.model
    }

    async fn complete(&self, req: CompletionRequest) -> Result<CompletionResponse> {
        let url = build_completions_url(&self.base_url);

        let started = Instant::now();
        let mut last_err: Option<HaroError> = None;
        let mut body_opt: Option<Value> = None;
        let mut next_delay_ms: Option<u64> = None;
        let mut fell_back_thinking = false;
        let mut transient_attempts = 0u32;

        loop {
            if let Some(delay_ms) = next_delay_ms.take() {
                if delay_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                }
            }

            let send_thinking_kwargs = self.disable_thinking
                && !self.chat_template_kwargs_rejected.load(Ordering::Relaxed);
            let payload = self.build_request_payload(&req, send_thinking_kwargs);

            let mut builder = self.client.post(&url).json(&payload);
            if let Some(ref key) = self.api_key {
                builder = builder.bearer_auth(key);
            }

            match builder.send().await {
                Ok(resp) => {
                    const MAX_HTTP_BODY_BYTES: usize = 4 * 1024 * 1024;
                    let status = resp.status();
                    let retry_after = parse_retry_after_ms(resp.headers());
                    let raw_text = match read_bounded_response_text(resp, MAX_HTTP_BODY_BYTES).await {
                        Ok(t) => t,
                        Err(err_msg) => {
                            last_err = Some(HaroError::Backend(err_msg));
                            if transient_attempts + 1 >= 5 {
                                break;
                            }
                            next_delay_ms = Some(backoff_ms(transient_attempts));
                            transient_attempts += 1;
                            continue;
                        }
                    };

                    if status.is_success() {
                        match serde_json::from_str::<Value>(&raw_text) {
                            Ok(v) => {
                                // Guard against proxies that return HTTP 200 with `{"error": ...}`
                                if let Some(err_val) = v.get("error").filter(|e| !e.is_null()) {
                                    let err_str = err_val.to_string();
                                    let lower = err_str.to_ascii_lowercase();
                                    last_err = Some(HaroError::Backend(format!(
                                        "upstream error in HTTP 200 body: {}",
                                        err_str.chars().take(240).collect::<String>()
                                    )));
                                    if !is_insufficient_quota_error(&err_str)
                                        && (lower.contains("rate")
                                            || lower.contains("overload")
                                            || lower.contains("timeout")
                                            || lower.contains("busy"))
                                    {
                                        if transient_attempts + 1 >= 5 {
                                            break;
                                        }
                                        next_delay_ms = Some(backoff_ms(transient_attempts));
                                        transient_attempts += 1;
                                        continue;
                                    }
                                    return Err(last_err.unwrap());
                                }
                                body_opt = Some(v);
                                break;
                            }
                            Err(e) => {
                                last_err = Some(HaroError::Backend(format!(
                                    "JSON parse error: {e} | body={}",
                                    raw_text.chars().take(200).collect::<String>()
                                )));
                                if transient_attempts + 1 >= 5 {
                                    break;
                                }
                                next_delay_ms = Some(backoff_ms(transient_attempts));
                                transient_attempts += 1;
                            }
                        }
                    } else if send_thinking_kwargs
                        && !fell_back_thinking
                        && is_chat_template_kwargs_rejection(status.as_u16(), &raw_text)
                    {
                        // Endpoint rejected provider thinking-disable parameter (`chat_template_kwargs`
                        // or DeepSeek `thinking`): remember this and retry immediately without it.
                        // Does not consume a transient retry slot (at most 1 fallback per call).
                        self.chat_template_kwargs_rejected
                            .store(true, Ordering::Relaxed);
                        fell_back_thinking = true;
                        last_err = Some(HaroError::Backend(format!(
                            "HTTP {status}: {}",
                            raw_text.chars().take(240).collect::<String>()
                        )));
                        next_delay_ms = Some(0);
                        continue;
                    } else if status.as_u16() == 429 && is_insufficient_quota_error(&raw_text) {
                        return Err(HaroError::Backend(format!(
                            "HTTP {status}: {}",
                            raw_text.chars().take(240).collect::<String>()
                        )));
                    } else if status.as_u16() == 408
                        || status.as_u16() == 429
                        || status.is_server_error()
                    {
                        last_err = Some(HaroError::Backend(format!(
                            "HTTP {status}: {}",
                            raw_text.chars().take(240).collect::<String>()
                        )));
                        if transient_attempts + 1 >= 5 {
                            break;
                        }
                        next_delay_ms =
                            Some(retry_after.unwrap_or_else(|| backoff_ms(transient_attempts)));
                        transient_attempts += 1;
                        continue;
                    } else {
                        return Err(HaroError::Backend(format!(
                            "HTTP {status}: {}",
                            raw_text.chars().take(240).collect::<String>()
                        )));
                    }
                }
                Err(e) => {
                    last_err = Some(HaroError::Backend(format!(
                        "http transport error: {}",
                        e.without_url()
                    )));
                    if transient_attempts + 1 >= 5 {
                        break;
                    }
                    next_delay_ms = Some(backoff_ms(transient_attempts));
                    transient_attempts += 1;
                }
            }
        }

        let body = match body_opt {
            Some(v) => v,
            None => {
                return Err(last_err.unwrap_or_else(|| {
                    HaroError::Backend("LLM request failed after retries".to_string())
                }))
            }
        };
        let latency_ms = started.elapsed().as_millis() as u64;

        let choices = body["choices"].as_array().ok_or_else(|| {
            HaroError::Backend(format!(
                "missing `choices` array in LLM response: {}",
                body.to_string().chars().take(240).collect::<String>()
            ))
        })?;
        let first = choices.first().ok_or_else(|| {
            HaroError::Backend("empty `choices` array in LLM response".to_string())
        })?;
        let text = match first["message"]["content"].as_str() {
            Some(s) => s.to_string(),
            None => {
                let reason = first["finish_reason"].as_str().unwrap_or("unknown");
                return Err(HaroError::Backend(format!(
                    "missing/null `choices[0].message.content` (finish_reason={reason})"
                )));
            }
        };

        let usage_val = &body["usage"];
        let prompt_tokens = usage_val["prompt_tokens"].as_u64().unwrap_or(0) as usize;
        let completion_tokens = usage_val["completion_tokens"].as_u64().unwrap_or(0) as usize;

        // Extract cached_tokens across OpenAI / Anthropic-compat / vLLM / SGLang / oMLX / DeepSeek / llama.cpp
        let cached_tokens = usage_val["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .or_else(|| usage_val["cached_tokens"].as_u64())
            .or_else(|| usage_val["prompt_cache_hit_tokens"].as_u64())
            .or_else(|| usage_val["cache_read_input_tokens"].as_u64())
            .or_else(|| body["timings"]["cache_n"].as_u64())
            .unwrap_or(0) as usize;

        Ok(CompletionResponse {
            text,
            usage: TokenUsage {
                prompt_tokens,
                cached_tokens,
                completion_tokens,
            },
            latency_ms,
        })
    }
}

fn backoff_ms(attempt: u32) -> u64 {
    let base = 400u64.saturating_mul(1u64 << attempt.min(4));
    // Deterministic lightweight jitter derived from subsec nanos to avoid thundering herd
    let jitter = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| (d.subsec_nanos() as u64) % 150)
        .unwrap_or(0);
    base + jitter
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    async fn spawn_mock_http_server(
        responses: Vec<(&'static str, &'static str)>,
    ) -> (String, Arc<AtomicUsize>, Arc<std::sync::Mutex<Vec<String>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let captured = Arc::new(std::sync::Mutex::new(Vec::new()));
        let calls_c = calls.clone();
        let cap_c = captured.clone();

        tokio::spawn(async move {
            for (status, body) in responses {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = vec![0u8; 8192];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                cap_c
                    .lock()
                    .unwrap()
                    .push(String::from_utf8_lossy(&buf[..n]).to_string());
                calls_c.fetch_add(1, Ordering::SeqCst);
                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.shutdown().await;
            }
        });

        (format!("http://{addr}/v1"), calls, captured)
    }

    #[tokio::test]
    async fn http_backend_retries_on_429_and_503_then_extracts_cached_tokens() {
        let ok_body = r#"{
            "choices": [{"message": {"content": "{\"kw_ids\": [1]}"}}],
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 12,
                "prompt_tokens_details": {"cached_tokens": 920}
            }
        }"#;
        let (base_url, calls, captured) = spawn_mock_http_server(vec![
            ("429 Too Many Requests", r#"{"error":"rate_limit"}"#),
            ("503 Service Unavailable", r#"{"error":"overloaded"}"#),
            ("200 OK", ok_body),
        ])
        .await;

        let backend = OpenAiCompatBackend::new(&base_url, "test-model")
            .with_api_key("mock-test-token")
            .with_disable_thinking(true);

        let resp = backend
            .complete(CompletionRequest {
                system_prefix: "sys".into(),
                user_suffix: "usr".into(),
                prefix_cache_key: None,
                temperature: 0.0,
                max_tokens: 64,
            })
            .await
            .unwrap();

        assert_eq!(calls.load(Ordering::SeqCst), 3);
        assert_eq!(resp.usage.prompt_tokens, 1000);
        assert_eq!(resp.usage.cached_tokens, 920);
        assert_eq!(resp.usage.completion_tokens, 12);
        let req0 = &captured.lock().unwrap()[0];
        assert!(
            req0.contains("authorization: Bearer mock-test-token")
                || req0.contains("Authorization: Bearer mock-test-token")
        );
        assert!(req0.contains("enable_thinking"));
    }

    #[tokio::test]
    async fn http_backend_fails_fast_on_400_without_retrying() {
        let (base_url, calls, _) = spawn_mock_http_server(vec![
            ("400 Bad Request", r#"{"error":"invalid_request"}"#),
            ("200 OK", r#"{"choices":[{"message":{"content":"{}"}}]}"#),
        ])
        .await;

        let backend = OpenAiCompatBackend::new(&base_url, "test-model");
        let res = backend
            .complete(CompletionRequest {
                system_prefix: "sys".into(),
                user_suffix: "usr".into(),
                prefix_cache_key: None,
                temperature: 0.0,
                max_tokens: 64,
            })
            .await;

        assert!(res.is_err());
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "generic 400 client error must NOT be retried"
        );
    }

    #[tokio::test]
    async fn http_backend_auto_falls_back_when_chat_template_kwargs_rejected() {
        let (base_url, calls, captured) = spawn_mock_http_server(vec![
            (
                "400 Bad Request",
                r#"{"error":{"message":"Unrecognized request argument supplied: chat_template_kwargs"}}"#,
            ),
            ("200 OK", r#"{"choices":[{"message":{"content":"{\"ok\":true}"}}]}"#),
            ("200 OK", r#"{"choices":[{"message":{"content":"{\"ok\":true}"}}]}"#),
        ])
        .await;

        let backend = OpenAiCompatBackend::new(&base_url, "gpt-4o-mini").with_disable_thinking(true);
        let r1 = backend
            .complete(CompletionRequest {
                system_prefix: "sys".into(),
                user_suffix: "usr".into(),
                prefix_cache_key: None,
                temperature: 0.0,
                max_tokens: 32,
            })
            .await
            .unwrap();
        assert_eq!(r1.text, r#"{"ok":true}"#);

        // Second call must skip `chat_template_kwargs` immediately (only 1 HTTP call!)
        let r2 = backend
            .complete(CompletionRequest {
                system_prefix: "sys".into(),
                user_suffix: "usr2".into(),
                prefix_cache_key: None,
                temperature: 0.0,
                max_tokens: 32,
            })
            .await
            .unwrap();
        assert_eq!(r2.text, r#"{"ok":true}"#);
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        let reqs = captured.lock().unwrap();
        assert!(reqs[0].contains("chat_template_kwargs"));
        assert!(!reqs[1].contains("chat_template_kwargs"));
        assert!(!reqs[2].contains("chat_template_kwargs"));
    }

    #[tokio::test]
    async fn http_backend_parses_alternative_cached_token_schemas_and_200_error_body() {
        let deepseek_schema = r#"{
            "choices": [{"message": {"content": "{\"ok\": true}"}}],
            "usage": {"prompt_tokens": 500, "completion_tokens": 5, "prompt_cache_hit_tokens": 440}
        }"#;
        let llamacpp_schema = r#"{
            "choices": [{"message": {"content": "{\"ok\": true}"}}],
            "usage": {"prompt_tokens": 500, "completion_tokens": 5},
            "timings": {"cache_n": 410}
        }"#;
        let error_in_200 = r#"{"error":{"message":"invalid api key"}}"#;
        let (base_url, _, _) = spawn_mock_http_server(vec![
            ("200 OK", deepseek_schema),
            ("200 OK", llamacpp_schema),
            ("200 OK", error_in_200),
        ])
        .await;

        let backend = OpenAiCompatBackend::new(&base_url, "test-model");
        let r1 = backend
            .complete(CompletionRequest {
                system_prefix: "s".into(),
                user_suffix: "u".into(),
                prefix_cache_key: None,
                temperature: 0.0,
                max_tokens: 32,
            })
            .await
            .unwrap();
        assert_eq!(r1.usage.cached_tokens, 440);

        let r2 = backend
            .complete(CompletionRequest {
                system_prefix: "s".into(),
                user_suffix: "u".into(),
                prefix_cache_key: None,
                temperature: 0.0,
                max_tokens: 32,
            })
            .await
            .unwrap();
        assert_eq!(r2.usage.cached_tokens, 410);

        let r3 = backend
            .complete(CompletionRequest {
                system_prefix: "s".into(),
                user_suffix: "u".into(),
                prefix_cache_key: None,
                temperature: 0.0,
                max_tokens: 32,
            })
            .await;
        assert!(r3.is_err());
        assert!(r3.unwrap_err().to_string().contains("invalid api key"));
    }

    #[test]
    fn host_matching_and_completions_url_handle_ports_paths_queries_and_spoofs() {
        assert!(is_deepseek_official_host("https://api.deepseek.com/v1"));
        assert!(is_deepseek_official_host("https://API.DEEPSEEK.COM:443/v1/"));
        assert!(is_deepseek_official_host("https://api.deepseek.com./v1"));
        // Proxy paths, query strings, and lookalike suffixes must NOT match DeepSeek official
        assert!(!is_deepseek_official_host(
            "http://127.0.0.1:8000/proxy/api.deepseek.com/v1"
        ));
        assert!(!is_deepseek_official_host(
            "http://127.0.0.1:8000/v1?upstream=api.deepseek.com"
        ));
        assert!(!is_deepseek_official_host(
            "https://api.deepseek.com.example.com/v1"
        ));
        assert!(!is_deepseek_official_host("https://not-api.deepseek.com/v1"));

        // Strict cloud hosts (exact + Azure subdomain)
        assert!(is_strict_cloud_openai_host("https://api.openai.com/v1"));
        assert!(is_strict_cloud_openai_host(
            "https://my-resource.openai.azure.com/openai/deployments/gpt4?api-version=2024-06-01"
        ));
        assert!(is_strict_cloud_openai_host(
            "https://generativelanguage.googleapis.com/v1beta/openai"
        ));
        assert!(!is_strict_cloud_openai_host(
            "https://api.openai.com.local/v1"
        ));
        assert!(!is_strict_cloud_openai_host(
            "http://127.0.0.1:8000/proxy/api.openai.com/v1"
        ));

        // Completion URL builder preserves query strings and avoids double slashes
        assert_eq!(
            build_completions_url("https://api.deepseek.com/v1/"),
            "https://api.deepseek.com/v1/chat/completions"
        );
        assert_eq!(
            build_completions_url(
                "https://my-res.openai.azure.com/openai/deployments/m1?api-version=2024-06-01"
            ),
            "https://my-res.openai.azure.com/openai/deployments/m1/chat/completions?api-version=2024-06-01"
        );
    }

    #[test]
    fn request_payload_selects_thinking_toggle_per_provider() {
        let req = CompletionRequest {
            system_prefix: "sys".into(),
            user_suffix: "usr".into(),
            prefix_cache_key: None,
            temperature: 0.0,
            max_tokens: 16_384,
        };

        // DeepSeek official -> `"thinking": {"type": "disabled"}`
        let ds = OpenAiCompatBackend::new("https://api.deepseek.com/v1", "deepseek-flash")
            .with_disable_thinking(true);
        let p_ds = ds.build_request_payload(&req, true);
        assert_eq!(p_ds["thinking"], json!({ "type": "disabled" }));
        assert!(p_ds.get("chat_template_kwargs").is_none());

        // Local/OpenAI-compat proxy -> `"chat_template_kwargs": {"enable_thinking": false}`
        let local = OpenAiCompatBackend::new("http://127.0.0.1:8000/v1", "qwen3-8b")
            .with_disable_thinking(true);
        let p_local = local.build_request_payload(&req, true);
        assert_eq!(
            p_local["chat_template_kwargs"],
            json!({ "enable_thinking": false })
        );
        assert!(p_local.get("thinking").is_none());

        // Strict cloud OpenAI host -> pre-rejected so neither toggle is sent
        let oai = OpenAiCompatBackend::new("https://api.openai.com/v1", "gpt-4o-mini")
            .with_disable_thinking(true);
        assert!(oai.chat_template_kwargs_rejected.load(Ordering::Relaxed));
        let p_oai = oai.build_request_payload(&req, false);
        assert!(p_oai.get("thinking").is_none());
        assert!(p_oai.get("chat_template_kwargs").is_none());
    }

    #[tokio::test]
    async fn http_backend_auto_falls_back_on_422_thinking_rejection_and_latches() {
        let (base_url, calls, captured) = spawn_mock_http_server(vec![
            (
                "422 Unprocessable Entity",
                r#"{"error":{"message":"unknown parameter: thinking"}}"#,
            ),
            ("200 OK", r#"{"choices":[{"message":{"content":"{\"ok\":1}"}}]}"#),
            ("200 OK", r#"{"choices":[{"message":{"content":"{\"ok\":2}"}}]}"#),
        ])
        .await;

        let backend = OpenAiCompatBackend::new(&base_url, "deepseek-flash").with_disable_thinking(true);
        let r1 = backend
            .complete(CompletionRequest {
                system_prefix: "s".into(),
                user_suffix: "u1".into(),
                prefix_cache_key: None,
                temperature: 0.0,
                max_tokens: 64,
            })
            .await
            .unwrap();
        assert_eq!(r1.text, r#"{"ok":1}"#);
        assert!(backend.chat_template_kwargs_rejected.load(Ordering::Relaxed));

        let r2 = backend
            .complete(CompletionRequest {
                system_prefix: "s".into(),
                user_suffix: "u2".into(),
                prefix_cache_key: None,
                temperature: 0.0,
                max_tokens: 64,
            })
            .await
            .unwrap();
        assert_eq!(r2.text, r#"{"ok":2}"#);
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        let reqs = captured.lock().unwrap();
        assert!(reqs[0].contains("chat_template_kwargs"));
        assert!(!reqs[1].contains("chat_template_kwargs"));
        assert!(!reqs[2].contains("chat_template_kwargs"));
    }

    #[tokio::test]
    async fn http_backend_fails_fast_on_429_insufficient_quota_case_insensitively() {
        for (status, body, expected_substr) in [
            (
                "429 Too Many Requests",
                r#"{"error":{"type":"insufficient_quota","message":"quota exceeded"}}"#,
                "429",
            ),
            (
                "429 Too Many Requests",
                r#"{"error":{"type":"INSUFFICIENT_QUOTA","message":"billing limit reached"}}"#,
                "429",
            ),
            (
                "200 OK",
                r#"{"error":{"type":"INSUFFICIENT_QUOTA","message":"rate limit / quota exhausted"}}"#,
                "INSUFFICIENT_QUOTA",
            ),
        ] {
            let (base_url, calls, _) = spawn_mock_http_server(vec![
                (status, body),
                ("200 OK", r#"{"choices":[{"message":{"content":"{}"}}]}"#),
            ])
            .await;

            let backend = OpenAiCompatBackend::new(&base_url, "test-model")
                .with_api_key("sk-super-secret-never-echo");
            let err = backend
                .complete(CompletionRequest {
                    system_prefix: "s".into(),
                    user_suffix: "u".into(),
                    prefix_cache_key: None,
                    temperature: 0.0,
                    max_tokens: 64,
                })
                .await
                .unwrap_err()
                .to_string();

            assert_eq!(
                calls.load(Ordering::SeqCst),
                1,
                "insufficient_quota ({status}) must fail fast in 1 HTTP call"
            );
            assert!(err.contains(expected_substr));
            assert!(!err.contains("sk-super-secret"));
        }
    }

    #[tokio::test]
    async fn http_backend_thinking_fallback_still_executes_after_four_transient_retries() {
        // Use Retry-After: 0 on 503s so test runs instantaneously while exercising attempt #4 fallback!
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_c = calls.clone();

        tokio::spawn(async move {
            let responses = [
                ("503 Service Unavailable", "Retry-After: 0\r\n", r#"{"error":"busy"}"#),
                ("503 Service Unavailable", "Retry-After: 0\r\n", r#"{"error":"busy"}"#),
                ("503 Service Unavailable", "Retry-After: 0\r\n", r#"{"error":"busy"}"#),
                ("503 Service Unavailable", "Retry-After: 0\r\n", r#"{"error":"busy"}"#),
                (
                    "400 Bad Request",
                    "",
                    r#"{"error":{"message":"unknown parameter: chat_template_kwargs"}}"#,
                ),
                ("200 OK", "", r#"{"choices":[{"message":{"content":"{\"recovered\":true}"}}]}"#),
            ];
            for (status, extra_hdr, body) in responses {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = vec![0u8; 8192];
                let _ = sock.read(&mut buf).await;
                calls_c.fetch_add(1, Ordering::SeqCst);
                let resp = format!(
                    "HTTP/1.1 {status}\r\n{extra_hdr}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.shutdown().await;
            }
        });

        let backend = OpenAiCompatBackend::new(format!("http://{addr}/v1"), "test-model")
            .with_disable_thinking(true);
        let resp = backend
            .complete(CompletionRequest {
                system_prefix: "s".into(),
                user_suffix: "u".into(),
                prefix_cache_key: None,
                temperature: 0.0,
                max_tokens: 64,
            })
            .await
            .unwrap();
        assert_eq!(resp.text, r#"{"recovered":true}"#);
        assert_eq!(calls.load(Ordering::SeqCst), 6);
    }
}
