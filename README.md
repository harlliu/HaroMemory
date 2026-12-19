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

> **9 Exposed MCP Tools**: `haro_remember` (dual-stream episodic + profile extraction), `haro_remember_structured` (~1 ms zero-LLM write, supports `memory_kind: "episodic" | "profile"` & `subject`), `haro_recall`, `haro_update`, `haro_forget`, `haro_list`, `haro_sync`, `haro_stats`, `haro_compact`.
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

Optional advanced keys in `config.json`: `profile_scan_policy` (`"auto"` [default] | `"always_parallel"` | `"off"`), `parallel_profile_scan` (auto-enabled for remote APIs, `false` for local loopback servers), `profile_block_token_limit` (default `4096`), `max_profile_blocks_per_recall` (default `3`), `max_output_tokens` (default `16384`), `expand_session_siblings` (default `true`), `comparison_context_window`, `latency_token_budget`, `main_model_injection_budget`, `summary_block_token_limit`.

</details>

---

## Authoritative Benchmarks: LongMemEval-S (ICLR 2025) & LoCoMo (ACL 2024)

Evaluated via `haro_eval` (`crates/haro-mem-bench/src/bin/haro_eval.rs`) against **100% untruncated** **BM25 (Top-5)** and **multi-chunk Dense Vector RAG (`BAAI/bge-small-en-v1.5`, Top-5)** under a **single category-blind answer prompt** (zero question-type branching in answering), identical LLM (`deepseek-flash`), unlimited answer context, and official judging rubrics:

### 1. Official LongMemEval-S (ICLR 2025 — 60 Stratified Questions across All 6 Categories + 10q Abstention)

| System | Evidence Recall | **Overall QA (60)** | Avg Ctx Tok | `single-session-preference` | `single-session-user` | `temporal-reasoning` | `knowledge-update` | `single-session-assistant` | `multi-session` | `abstention` (10q) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 RAG (Top-5, untruncated) | 50/60 (83.3%) | 46/60 (76.7%) | 15,529 | 5/10 (50%) | **10/10** | 9/10 | 8/10 | **10/10** | 4/10 | **10/10** |
| Dense Vector RAG (`bge-small-en-v1.5`, Top-5) | 50/60 (83.3%) | 47/60 (78.3%) | 15,983 | 5/10 (50%) | 9/10 | 7/10 | **10/10** | **10/10** | **6/10** | **10/10** |
| **HaroMemory v0.4 (`haro-mem`)** | **55/60 (91.7%)** | **53/60 (88.3%)** | **5,281 (3× smaller)** | **9/10 (90%)** | **10/10 (100%)** | **10/10 (100%)** | 9/10 | 9/10 | **6/10** | **10/10 (100%)** |

- **+40 pp on `single-session-preference`** (`9/10` vs `5/10` for both BM25 & Dense RAG) and **+10.0 pp Overall QA** (`88.3%` vs `78.3%`) while injecting **3× fewer tokens** (`5,281` vs `15,983` tokens) and achieving **10/10 (100%) zero-hallucination abstention**.

### 2. Official LoCoMo (ACL 2024 — All 10 Conversations, 310 Stratified QA, Official `blip_caption`)

| System | Evidence Recall (All) | **Overall QA (310)** | Avg Ctx Tok | Multi-hop (Cat 1) | Temporal (Cat 2) | Open-domain (Cat 3) | Single-hop (Cat 4) | Prefix KV Cache Hit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 RAG (Top-5, untruncated) | 191/310 (61.6%) | 193/310 (62.3%) | 4,513 | 33/80 (41.3%) | 55/80 (68.8%) | 31/70 (44.3%) | **74/80 (92.5%)** | N/A |
| Dense Vector RAG (`bge-small-en-v1.5`, Top-5) | 169/310 (54.5%) | 181/310 (58.4%) | 4,611 | 40/80 (50.0%) | 48/80 (60.0%) | 28/70 (40.0%) | 65/80 (81.3%) | N/A |
| **HaroMemory v0.4 (`haro-mem`)** | **262/310 (84.5%)** | **236/310 (76.1%)** | **2,556 (-45%)** | **61/80 (76.3%)** | **67/80 (83.8%)** | **37/70 (52.9%)** *(rec 77.1%)* | 71/80 (88.8%) | **36.3% cloud** *(1.57M cached, peak 94%)* |

- **+30.0 pp Evidence Recall vs Dense RAG** (`84.5%` vs `54.5%`) and **+17.7 pp End-to-End QA** (`76.1%` vs `58.4%`, surpassing published Mem0/Mem0g arXiv paper baselines of `66.9%` / `68.4%` with **zero vector DB** and **45% fewer context tokens**).
- On **Cat 3 Open-domain**, HaroMemory v0.4 reaches **77.1% evidence session recall (`54/70`)** vs Dense RAG's `47.1%` (`33/70`); when paired with a frontier reasoning main agent (keeping Haro's memory engine on `deepseek-flash`), blinded 310-question LoCoMo accuracy climbs to **81.9% overall** (**81.3% Multi-hop**, **83.8% Temporal**, **74.3% Open-domain**, **87.5% Single-hop** vs Dense RAG's `61.0%` / BM25's `69.7%`).

<details>
<summary><strong>Benchmark Methodology &amp; Full Reproduction Commands</strong></summary>

- **Fairness setup**: 60 stratified LongMemEval-S questions (10 per official category, ~48 sessions/question, ~50 KB verbatim text/query) + 10 dedicated `*_abs` abstention items, and all 10 official LoCoMo conversations (310 stratified QA including official multimodal `blip_caption` descriptions identically for all 3 systems). Both **BM25** and **Dense Vector RAG (`BAAI/bge-small-en-v1.5`, unlimited overlapping multi-chunk indexing)** receive **100% untruncated verbatim sessions** and unlimited answer context (`--answer-ctx-chars 0`). All 3 systems share ONE category-blind answer prompt, identical `deepseek-flash` (non-thinking) answering/judging, and official judging rubrics. HaroMemory v0.4 runs single-pass dual-stream (`Episodic` + `Profile`) ingestion, VRAM-pinned append-only `BlockKind::Profile` prefix scanning (`ProfileScanPolicy::Auto`, 0% RPM tax on factual queries), Zero-LLM SQL Subject-Profile Join, non-subject cross-stream conflict resolution, Pass-2 Hub-Intersection, and Turn-1 coherent sibling expansion.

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
  --base-url https://api.example.com/v1 --model deepseek-flash \
  --embed-url http://127.0.0.1:8098/v1 --embed-model BAAI/bge-small-en-v1.5 --concurrency 8 \
  longmemeval --file data/longmemeval/longmemeval_s_cleaned.json --per-category 10

# Run LoCoMo evaluation (all 10 conversations, 310 stratified QA)
HARO_API_KEY="your-api-key" cargo run --release -p haro-mem-bench --bin haro_eval -- \
  --base-url https://api.example.com/v1 --model deepseek-flash \
  --embed-url http://127.0.0.1:8098/v1 --embed-model BAAI/bge-small-en-v1.5 --concurrency 8 \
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

# 2c. Direct zero-LLM structured write (~1 ms, supports --kind episodic|profile & --subject)
haro remember-structured \
  --kind profile --subject user \
  --detail "User prefers concise safe Rust with zero unsafe and SQLite WAL mode." \
  --summary "Prefers safe concise Rust and SQLite WAL." \
  --keywords "Rust,SQLite,WAL,preferences"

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
