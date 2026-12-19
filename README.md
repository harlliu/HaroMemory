# HaroMemory (`haro-mem`)

**Vectorless, Prefix-KV-Cached Long-Term Memory Engine & MCP Server for AI Agents**

[![CI](https://github.com/harlliu/HaroMemory/actions/workflows/ci.yml/badge.svg)](https://github.com/harlliu/HaroMemory/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/harlliu/HaroMemory)](https://github.com/harlliu/HaroMemory/releases)
[![MCP Registry](https://img.shields.io/badge/MCP_Registry-io.github.harlliu%2Fharomemory-0ea5e9)](https://registry.modelcontextprotocol.io/v0.1/servers?search=haromemory)
[![Glama MCP Server](https://glama.ai/mcp/servers/harlliu/HaroMemory/badges/score.svg)](https://glama.ai/mcp/servers/harlliu/HaroMemory)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Rust](https://img.shields.io/badge/Rust-Core_%2B_UniFFI-orange.svg)](#workspace-crates)

**English** | [简体中文](./README.zh-CN.md)

> **Zero vector database. Zero embedding model. Zero Docker required. Single SQLite file. `529 KB` iOS arm64 library. Prefix-KV-Cache native.**

HaroMemory is a Rust-native long-term memory engine and [Model Context Protocol (MCP)](https://modelcontextprotocol.io) server for local and on-device AI agents (Claude Code, Cursor, Codex, OpenMinis, iOS/Android). Instead of relying on dense vector embeddings—which lose precision on indirect semantics, temporal state changes, and domain metaphors—HaroMemory combines **three-layer structured plaintext storage** in a single SQLite file with **strictly append-only Prefix KV Caching** and **return-size-driven adaptive granularity routing**.

<p align="center">
  <img src="./docs/architecture.svg" alt="HaroMemory Architecture: Vectorless 3-Layer SQLite + Append-Only Prefix KV Cache + Adaptive Routing" width="100%">
</p>

---

## How HaroMemory Compares

| Capability | **HaroMemory (`haro-mem`)** | Mem0 | Zep / Graphiti | Letta (MemGPT) | Classic Vector RAG |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Vector / Graph DB Required** | **None** (single SQLite file) | Vector DB (+ optional Graph DB) | Graph DB (Neo4j / FalkorDB) | Postgres / SQLite + embeddings | Vector DB + embedding model |
| **Docker / Server Stack** | **None** (single native binary) | Usually / Cloud | Yes / Cloud | Yes (server daemon) | Usually |
| **Prefix KV Cache Native** | **Yes** (append-only, up to 95% hit) | No | No | Partial (in-context) | No |
| **Mobile / Edge Footprint** | **`529 KB`** iOS arm64 UniFFI dylib | Python / Cloud API | Server-side | Python server | Heavy (embed runtime + index) |
| **Zero-Server Multi-Device Sync** | **Yes** (iCloud / Syncthing Op-Log) | Cloud / self-hosted | Cloud / self-hosted | Server-centralized | Manual |
| **MCP Server Distribution** | **Native binary + GHCR + MCP Registry** | Available | Available | Available | Varies |

---

## MCP Quick Start (Under 1 Minute)

Works out of the box with **Claude Code**, **Cursor**, **Codex**, **Windsurf**, **OpenMinis**, and any MCP stdio client.

### 1. Install `haro-mcp` & `haro` CLI

**Option A — One-line installer (macOS & Linux, verifies SHA-256):**

```bash
curl -fsSL https://raw.githubusercontent.com/harlliu/HaroMemory/main/install.sh | sh
```

**Option B — Docker / GHCR (`linux/amd64` + `linux/arm64`, published on the Official MCP Registry):**

```bash
docker run -i --rm \
  -v ~/.haro:/data \
  -e HARO_BASE_URL="https://api.deepseek.com/v1" \
  -e HARO_API_KEY="your-api-key" \
  -e HARO_WRITER_MODEL="deepseek-chat" \
  ghcr.io/harlliu/haromemory:latest
```

**Option C — Windows / Manual Release / Build from Source:**
- Download prebuilt binaries (macOS arm64/x64, Linux glibc & static `musl`, Windows x64, iOS XCFramework) from [GitHub Releases](https://github.com/harlliu/HaroMemory/releases).
- Or build from source: `cargo build --release -p haro-mem-mcp -p haro-mem-cli`

### 2. Configure Your LLM Backend (`~/.haro/config.json`)

Works with any OpenAI-compatible API (**DeepSeek**, **OpenAI**, **OpenRouter**, or local **Ollama** / **oMLX** / **vLLM**):

```json
{
  "db": "~/.haro/memory.db",
  "base_url": "https://api.deepseek.com/v1",
  "api_key": "your-api-key",
  "writer_model": "deepseek-chat",
  "compare_model": "deepseek-chat",
  "namespace": "default",
  "fallback_mode": "full",
  "disable_thinking": true,
  "enable_conflict_resolution": true,
  "enable_multihop_recall": false
}
```

*(On Windows: `%USERPROFILE%\.haro\config.json`. Precedence: CLI flags > JSON config file > `HARO_*` env vars > defaults. Local servers like Ollama/oMLX can omit `api_key`.)*

### 3. Register in Your MCP Client

```json
{
  "mcpServers": {
    "haro-memory": {
      "command": "haro-mcp"
    }
  }
}
```

> **9 Exposed MCP Tools**: `haro_remember`, `haro_remember_structured` (~1 ms zero-LLM write), `haro_recall`, `haro_update`, `haro_forget`, `haro_list`, `haro_sync`, `haro_stats`, `haro_compact`.
> Browse tools & test online with [Glama MCP Inspector](https://glama.ai/mcp/servers/harlliu/HaroMemory) or find `io.github.harlliu/haromemory` on the [Official MCP Registry](https://registry.modelcontextprotocol.io/v0.1/servers?search=haromemory).

<details>
<summary><strong>Optional: Zero-Server Multi-Device Sync (iCloud Drive / Syncthing / Dropbox) &amp; Advanced Config</strong></summary>

Add `sync_dir` to `~/.haro/config.json` to enable conflict-free, **single-writer append-only Op-Log sync** (`<sync_dir>/<device_id>/ops-XXXXXX.jsonl`). Remote inserts append strictly to each device's local active tail block without invalidating sealed blocks or Prefix KV caches. Give each device a unique `device_id` (or omit it to auto-generate a persistent random ID per database):

```json
{
  "sync_dir": "~/Library/Mobile Documents/com~apple~CloudDocs/HaroMemory/oplog",
  "device_id": "macbook-pro"
}
```

Optional advanced keys in `config.json`: `max_output_tokens` (default `16384`), `expand_session_siblings` (default `true`), `comparison_context_window`, `latency_token_budget`, `main_model_injection_budget`, `summary_block_token_limit`.

</details>

---

## Authoritative Benchmarks: LongMemEval-S (ICLR 2025) & LoCoMo (ACL 2024)

Evaluated via `haro_eval` (`crates/haro-mem-bench/src/bin/haro_eval.rs`) against **100% untruncated** **BM25 (Top-5)** and **multi-chunk Dense Vector RAG (`BAAI/bge-small-en-v1.5`, Top-5)** under identical LLM (`deepseek-flash`), unlimited answer context, and official judging rubrics:

### 1. Official LongMemEval-S (ICLR 2025 — 60 Stratified Questions across All 6 Categories)

| System | Evidence Recall | **Overall QA (60)** | `knowledge-update` | `single-session-assistant` | `temporal-reasoning` | `single-session-user` | `single-session-preference` | `multi-session` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 RAG (Top-5, untruncated) | 50/60 (83.3%) | 47/60 (78.3%) | 9/10 | **10/10** | 9/10 | **9/10** | 8/10 | 2/10 |
| Dense Vector RAG (`bge-small-en-v1.5`, Top-5) | 50/60 (83.3%) | 49/60 (81.7%) | **10/10** | **10/10** | 7/10 | 8/10 | **9/10** | 5/10 |
| **HaroMemory v0.3 (`haro-mem`)** | **55/60 (91.7%)** | **52/60 (86.7%)** | **10/10 (100%)** | **10/10 (100%)** | **10/10 (100%)** | **9/10 (90%)** | 7/10 | **6/10 (60%)** |

- **+8.4 pp Evidence Recall** over both baselines and **+5.0 pp / +8.4 pp QA** using only a fast Flash model and **zero vector DB**.
- **100% (10/10)** simultaneously on `knowledge-update`, `single-session-assistant`, and `temporal-reasoning` (**+30 pp** over Dense RAG), plus **3× BM25** on `multi-session`.

### 2. Official LoCoMo (ACL 2024 — All 10 Conversations, 310 Stratified QA)

| System | Evidence Recall (All) | **Overall QA (310)** | Multi-hop (Cat 1) | Temporal (Cat 2) | Open-domain (Cat 3) | Single-hop (Cat 4) | Prefix KV Cache Hit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 RAG (Top-5, untruncated) | 188/310 (60.6%) | 167/310 (53.9%) | 25/80 (31.2%) | 55/80 (68.8%) | 21/70 (30.0%) | **66/80 (82.5%)** | N/A |
| Dense Vector RAG (`bge-small-en-v1.5`, Top-5) | 164/310 (52.9%) | 167/310 (53.9%) | 32/80 (40.0%) | 45/80 (56.2%) | **28/70 (40.0%)** | 62/80 (77.5%) | N/A |
| **HaroMemory v0.3 (`haro-mem`)** | **251/310 (81.0%)** | **204/310 (65.8%)** | **54/80 (67.5%)** | **63/80 (78.8%)** | 25/70 (35.7%) | 62/80 (77.5%) | **26.6% cloud** *(1.32M cached, peak 95%)* |

- **+28.1 pp Recall vs Dense RAG** (`+20.4 pp` vs BM25) and **+11.9 pp End-to-End QA** over both baselines; **67.5% Multi-hop (2.16× BM25)** and **78.8% Temporal**, reusing **1,317,885 / 4,954,272** cached prompt tokens (up to **95%** per-query KV cache hit).

<details>
<summary><strong>Benchmark Methodology &amp; Full Reproduction Commands</strong></summary>

- **Fairness setup**: 60 stratified LongMemEval-S questions (10 per official category, ~48 sessions/question, ~50 KB verbatim text/query) and all 10 official LoCoMo conversations (310 stratified QA). Both **BM25** and **Dense Vector RAG (`BAAI/bge-small-en-v1.5`, unlimited overlapping multi-chunk indexing)** receive **100% untruncated verbatim sessions** and unlimited answer context (`--answer-ctx-chars 0`). HaroMemory runs recall-aware atomic `remember()`, lossless `turn_indices` grounding, timestamp-safe LSM conflict resolution (`ADD/UPDATE/SKIP`), 1-hop multi-hop recall, and zero-LLM active session sibling expansion (`disable_thinking=true` for memory engine). All 3 systems share identical `deepseek-flash` (`--judge-thinking`) and official rubrics. On single-query fresh LongMemEval-S DBs, Hop-2 multi-hop recall still hit **163,456 / 703,017 cached prompt tokens (23.3%)**.

```bash
# Download official datasets (Hugging Face / upstream)
# LongMemEval-S: https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned
# LoCoMo:        https://github.com/snap-research/locomo (data/locomo10.json)
# Optional ModelScope mirror (fast in mainland China):
#   uvx --from modelscope-hub modelscope download --dataset evalscope/locomo --local_dir ./data/locomo
#   uvx --from modelscope-hub modelscope download --dataset evalscope/longmemeval-cleaned --include 'longmemeval_s_cleaned.json' --local_dir ./data/longmemeval

# Optional: start local embedding server for Dense Vector RAG baseline
uv run --with sentence-transformers --with fastapi --with uvicorn \
  python3 scripts/embed_server.py --model BAAI/bge-small-en-v1.5 --port 8098

# Run LongMemEval-S evaluation (60 stratified questions across all 6 official types)
HARO_API_KEY="your-api-key" cargo run --release -p haro-mem-bench --bin haro_eval -- \
  --base-url https://api.example.com/v1 --model deepseek-flash --judge-thinking \
  --embed-url http://127.0.0.1:8098/v1 --embed-model BAAI/bge-small-en-v1.5 --concurrency 16 \
  longmemeval --file data/longmemeval/longmemeval_s_cleaned.json --per-category 10

# Run LoCoMo evaluation (all 10 conversations, 310 stratified QA)
HARO_API_KEY="your-api-key" cargo run --release -p haro-mem-bench --bin haro_eval -- \
  --base-url https://api.example.com/v1 --model deepseek-flash --judge-thinking \
  --embed-url http://127.0.0.1:8098/v1 --embed-model BAAI/bge-small-en-v1.5 --concurrency 16 \
  locomo --file data/locomo/locomo10.json --convs 10 --per-category 8
```

</details>

---

## Why HaroMemory?

| Problem in Traditional Agent Memory / RAG | How HaroMemory Solves It |
| :--- | :--- |
| Dense embeddings miss metaphors, implicit state & rare domain terms | **Vectorless semantic routing**: a fast LLM selects keywords directly over the global keyword registry |
| Re-prefilling thousands of keywords/summaries is too slow | **Append-only Prefix KV Cache**: strictly fixed token-boundary-isolated prefix (`system`) + dynamic query (`user`), updated *only* at the tail on new keywords |
| Fixed `Index -> Summary -> Full` pipeline adds latency when few items match | **Size-Aware Adaptive Granularity Router**: `S_detail <= T_th` goes **Detail-Direct** (1 pass, zero loss); `S_detail > T_th` drops to **Summary-First** screening |
| Keyword misses or false positives fail silently | **Chunked Sealed-Block Summary Fallback**: historical summary blocks are sealed read-only (immutable KV cache, zero write amplification), scanned in descending hit-rate order with LSM tombstone filtering |
| Hard to ship on iPhone / Android / Mac simultaneously | **Pure Rust Core + Optional Bundled SQLite + UniFFI Dependency Inversion**: compiles to a **`529 KB` iOS arm64 library** with zero HTTP/TLS/Tokio dependencies |

---

## Workspace Crates

- **`crates/haro-mem-core`**: **100% offline, runtime-agnostic, zero-HTTP/zero-TLS** Rust memory kernel (`rusqlite` with optional `bundled-sqlite` feature, `serde`/`serde_json`, `thiserror`, `async-trait` — zero `chrono`, zero `tokio`), implementing append-only prefix building, recall-aware atomic `remember()` with lossless `turn_indices` grounding + timestamp-safe LSM conflict resolution, zero-LLM `remember_structured()`, two-phase atomic `update()`, size-aware routing, hit-rate-ordered sealed-block fallback, 1-hop multi-hop recall, zero-LLM active session sibling expansion, optional single-writer Op-Log multi-device sync (`sync_dir`), and the pure `LlmBackend` dependency-inversion trait.
- **`crates/haro-mem-mcp`**: HTTP transport layer (`OpenAiCompatBackend` with 429/5xx exponential backoff retry, native DeepSeek & vLLM/oMLX thinking-toggle support, and multi-engine `cached_tokens` telemetry) + standards-compliant **Model Context Protocol (MCP) stdio server** (`haro-mcp`) exposing 9 tools (`haro_remember`, `haro_remember_structured`, `haro_recall`, `haro_update`, `haro_forget`, `haro_list`, `haro_sync`, `haro_stats`, `haro_compact`).
- **`crates/haro-mem-ffi`**: **Zero-HTTP/zero-TLS/zero-Tokio** UniFFI mobile SDK (`529 KB` stripped iOS arm64 dylib / `263 KB` gzipped linking system `libsqlite3`, or `2.8 MB` with `bundled-sqlite`) powered by `futures-executor` + **Dependency Inversion** (`FfiLlmBackend` callback interface) for **Swift (macOS/iOS)**, **Kotlin (Android)**, and **Python**.
- **`crates/haro-mem-cli`**: Ready-to-use `haro` CLI (`remember`, `remember-structured`, `recall`, `update`, `forget`, `compact`, `stats`, `sync`, `export-feedback`).
- **`crates/haro-mem-bench`**: Head-to-head benchmark harness comparing **HaroMemory** vs **BM25 Lexical RAG** vs **Dense Vector RAG** vs **Naive Uncached LLM Scan**.

<details>
<summary><strong>CLI &amp; Local Development Quick Reference</strong></summary>

```bash
# 1. Run all deterministic unit & stability tests (no GPU or API key required)
cargo test --workspace

# 2. Store a note or multi-turn session via unified `remember`
export HARO_BASE_URL="https://api.example.com/v1"   # or http://127.0.0.1:8000/v1
export HARO_API_KEY="your-api-key"                  # omit for local servers
export HARO_WRITER_MODEL="your-model-id"
export HARO_COMPARE_MODEL="your-model-id"

haro remember \
  "Resolved PostgreSQL connection pool exhaustion in Order Service by deploying PgBouncer in transaction pooling mode with default_pool_size=60."

# 2b. Multi-turn conversation JSON via stdin or --file
echo '[{"role":"user","content":"I graduated with a Business Administration degree and adopted a golden retriever named Milo."}]' | \
  haro remember --session-time "2026-12-17 16:00" --source-id "session_42" --max-memories 8

# 2c. Direct zero-LLM structured write (~1 ms)
haro remember-structured \
  --detail "PgBouncer transaction pooling fixed Postgres pool exhaustion." \
  --summary "Fixed Postgres pool exhaustion with PgBouncer." \
  --keywords "PostgreSQL,PgBouncer,pooling"

# 3. Recall relevant memories with full KV Cache telemetry
haro recall "How did we fix peak-hour database connection pool exhaustion?"

# 4. Run bidirectional Op-Log sync (when sync_dir is configured)
haro sync
```

</details>

---

## Cross-Platform Mobile Bindings (iOS Swift / Android Kotlin)

`crates/haro-mem-ffi` has **zero HTTP / TLS / Tokio dependencies** and gives callers full control over SQLite linking via Cargo features + `[profile.mobile]`:

- **iOS arm64 (`--profile mobile --no-default-features`)**: **`529 KB`** Mach-O dylib (**`263 KB`** gzipped IPA delta) — links only `/usr/lib/libsqlite3.dylib` (`libsqlite3.tbd`) and `/usr/lib/libSystem.B.dylib`.
- **Prebuilt XCFramework**: Download `HaroMemoryFFI-<tag>.xcframework.zip` (`aarch64-apple-ios` + `aarch64-apple-ios-sim` + generated `haro_mem_ffi.swift`) directly from [GitHub Releases](https://github.com/harlliu/HaroMemory/releases).
- **Android (Kotlin)**: Build via `cargo-ndk` for `arm64-v8a` and implement `FfiLlmBackend` with `llama.cpp` Vulkan, Android AICore, or `OkHttp`.

<details>
<summary><strong>Swift Host Example &amp; Mobile Build Commands</strong></summary>

```bash
# Install iOS target once via rustup
rustup target add aarch64-apple-ios

# Reproduce the 529 KB iOS arm64 library linking system libsqlite3
cargo rustc --profile mobile --target aarch64-apple-ios \
  -p haro-mem-ffi --no-default-features --lib --crate-type=cdylib -- -C link-arg=-lsqlite3

# Or build a static library (.a) for XCFramework / Xcode linking
cargo build --profile mobile --target aarch64-apple-ios \
  -p haro-mem-ffi --no-default-features
```

```swift
// Swift (iOS / macOS) host implementation — plug in MLX Swift, llama.cpp Metal, or URLSession
final class LocalMlxBackend: FfiLlmBackend {
    func modelId() -> String { "local-mlx-model" }
    func complete(request: FfiCompletionRequest) throws -> FfiCompletionResponse {
        // Run on-device inference (reusing Prefix KV Cache on `request.systemPrefix`)
        return FfiCompletionResponse(
            text: generatedText,
            promptTokens: promptTokens,
            cachedTokens: cachedTokens,
            completionTokens: completionTokens,
            latencyMs: latencyMs
        )
    }
    func prefetchPrefix(cacheKey: String, prefixText: String) {
        // Optional async pre-warming for sealed summary blocks
    }
}

let memory = try HaroMemory(
    cfg: FfiConfig(
        dbPath: dbPath,
        namespace: "default",
        comparisonContextWindow: 32_768,
        latencyTokenBudget: 4_096,
        summaryBlockTokenLimit: 1_536,
        fullRecallMode: true,
        earlyStopTargetCount: 5,
        enableConflictResolution: true,
        enableMultihopRecall: false,
        syncDir: nil,
        deviceId: nil
    ),
    writerBackend: LocalMlxBackend(),
    comparisonBackend: LocalMlxBackend()
)
```

</details>

---

## License & Patent Notice

HaroMemory (`haro-mem`) is open-source software licensed under the **Apache License, Version 2.0** ([LICENSE](./LICENSE)), designed for zero-friction adoption across on-device apps, local agents, and enterprise infrastructure.

See [NOTICE.md](./NOTICE.md) for attribution and patent notice details regarding **Chinese Invention Patent Application No. `2026120425789`** (including the Apache-2.0 Section 3 patent license grant and retaliation clause).
