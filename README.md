# HaroMemory (`haro-mem`)

**Vectorless, Prefix-KV-Cached Hierarchical Memory Engine for On-Device AI Agents (Mac, iOS, Android)**

[![CI](https://github.com/harlliu/HaroMemory/actions/workflows/ci.yml/badge.svg)](https://github.com/harlliu/HaroMemory/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/harlliu/HaroMemory)](https://github.com/harlliu/HaroMemory/releases)
[![Glama MCP Server](https://glama.ai/mcp/servers/harlliu/HaroMemory/badges/score.svg)](https://glama.ai/mcp/servers/harlliu/HaroMemory)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Patent Pending](https://img.shields.io/badge/Patent-CN2026120425789-green.svg)](./NOTICE.md)
[![Rust](https://img.shields.io/badge/Rust-Core_%2B_UniFFI-orange.svg)](#architecture)

**English** | [简体中文](./README.zh-CN.md)

> **Zero vector database. Zero embedding model. Single SQLite file. `529 KB` iOS arm64 library. Prefix-KV-Cache native.**

HaroMemory is a Rust-native long-term memory engine for AI Agents. Instead of relying on dense vector embeddings (which lose precision on indirect semantics, complex task states, and domain metaphors), HaroMemory combines **three-layer structured plaintext storage** with **append-only Prefix KV Caching** and **return-size-driven adaptive granularity routing**.

---

## Authoritative Benchmarks: LongMemEval-S (ICLR 2025) & LoCoMo (ACL 2024)

Evaluated via `haro_eval` (`crates/haro-mem-bench/src/bin/haro_eval.rs`) directly against the official **LongMemEval-S** (`evalscope/longmemeval-cleaned`) and **LoCoMo** (`evalscope/locomo`) datasets against **BM25 (Top-5)** and **Dense Vector RAG (`BAAI/bge-small-en-v1.5`, Top-5)**:

### 1. Official LongMemEval-S (ICLR 2025 — 60 Stratified Questions across All 6 Official Types, DeepSeek Flash)

- **Setup**: 60 stratified questions (10 per official category, ~48 sessions/question, ~50 KB verbatim text/query). To keep the comparison 100% fair, **BM25** and **Dense Vector RAG (`BAAI/bge-small-en-v1.5`, unlimited overlapping multi-chunk indexing)** receive **100% untruncated verbatim sessions** and unlimited answer context (`--answer-ctx-chars 0`). HaroMemory v0.3 runs recall-aware atomic `remember()` with lossless `turn_indices` grounding, timestamp-safe LSM conflict resolution (`ADD/UPDATE/SKIP`), 1-hop multi-hop recall, and zero-LLM active session sibling expansion (`disable_thinking=true` for memory engine). All 3 systems share identical `deepseek-flash` (`--judge-thinking`) and official LongMemEval per-category rubrics for answering & judging.

| System | Evidence Session Recall | **Overall QA (60)** | `knowledge-update` | `single-session-assistant` | `temporal-reasoning` | `single-session-user` | `single-session-preference` | `multi-session` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 RAG (Top-5, untruncated) | 50/60 (83.3%) | 47/60 (78.3%) | 9/10 | **10/10** | 9/10 | **9/10** | 8/10 | 2/10 |
| Dense Vector RAG (`bge-small-en-v1.5`, Multi-Chunk Top-5) | 50/60 (83.3%) | 49/60 (81.7%) | **10/10** | **10/10** | 7/10 | 8/10 | **9/10** | 5/10 |
| **HaroMemory v0.3 (`haro-mem`)** | **55/60 (91.7%)** | **52/60 (86.7%)** | **10/10 (100%)** | **10/10 (100%)** | **10/10 (100%)** | **9/10 (90%)** | 7/10 | **6/10 (60%)** |

> **Key Highlights**:
> - Even when BM25 and multi-chunk Dense Vector RAG are given **100% untruncated full sessions**, HaroMemory v0.3 reaches **91.7% Evidence Session Recall (55/60, +8.4 pp vs both baselines)** and **86.7% End-to-End QA (52/60, +8.4 pp vs BM25, +5.0 pp vs Dense RAG)** using only a fast Flash model and **zero vector DB**!
> - Achieves **100% (10/10)** on **three** categories simultaneously — **`knowledge-update`** (timestamp-safe LSM conflict resolution), **`single-session-assistant`** (lossless `turn_indices` grounding), and **`temporal-reasoning`** (**+30 pp** over Dense Vector RAG!) — plus **90% (9/10)** on **`single-session-user`** and **60% (6/10)** on **`multi-session`** (**3× BM25**, beating Dense RAG)!
> - Even on single-query fresh databases, Hop-2 multi-hop recall automatically hit **163,456 / 703,017 cached prompt tokens (23.3%)** by reusing Pass 1's cached keyword pool prefix KV.

### 2. Official LoCoMo (ACL 2024 — All 10 Conversations, 310 Stratified QA across 4 Categories, DeepSeek Flash)

| System | Evidence Session Recall (All) | **End-to-End QA (310)** | Multi-hop (Cat 1) | Temporal (Cat 2) | Open-domain (Cat 3) | Single-hop (Cat 4) | Prefix KV Cache Hit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 RAG (Top-5, untruncated) | 188/310 (60.6%) | 167/310 (53.9%) | 25/80 (31.2%) | 55/80 (68.8%) | 21/70 (30.0%) | **66/80 (82.5%)** | N/A |
| Dense Vector RAG (`bge-small-en-v1.5`, Multi-Chunk Top-5) | 164/310 (52.9%) | 167/310 (53.9%) | 32/80 (40.0%) | 45/80 (56.2%) | **28/70 (40.0%)** | 62/80 (77.5%) | N/A |
| **HaroMemory v0.3 (`haro-mem`)** | **251/310 (81.0%)** | **204/310 (65.8%)** | **54/80 (67.5%)** | **63/80 (78.8%)** | 25/70 (35.7%) | 62/80 (77.5%) | **26.6% cloud** *(1.32M cached, peak 95%)* |

> Across all 10 official LoCoMo conversations (with 100% untruncated full sessions for BM25 and unlimited multi-chunk Dense Vector RAG), HaroMemory v0.3 reaches **81.0% Evidence Session Recall (+28.1 pp vs Dense, +20.4 pp vs BM25)** and **65.8% End-to-End QA (+11.9 pp vs both BM25 and Dense RAG)**, scoring **67.5% on Multi-hop (2.16× BM25, +27.5 pp vs Dense)**, **78.8% on Temporal (+10.0 pp vs BM25, +22.6 pp vs Dense)**, and **77.5% on Single-hop**, with **1,317,885 / 4,954,272 cached prompt tokens** (up to **95%** per-query KV cache hit).

### Reproduce Authoritative Benchmarks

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

---

## Why HaroMemory?

| Problem in Traditional Agent Memory / RAG | How HaroMemory Solves It |
| :--- | :--- |
| Dense embeddings miss metaphors, implicit state & rare domain terms | **Vectorless semantic routing**: long-context small LLM selects keywords directly over the global keyword registry |
| Re-prefilling thousands of keywords/summaries is too slow | **Append-only Prefix KV Cache**: strictly fixed token-boundary-isolated prefix (`system`) + dynamic query (`user`), updated *only* at the tail on new keywords |
| Fixed `Index -> Summary -> Full` pipeline adds extra latency when only 2 items match | **Size-Aware Adaptive Granularity Router**: `S_detail <= T_th` goes **Detail-Direct** (1 pass, zero detail loss); `S_detail > T_th` drops to **Summary-First** screening |
| Keyword misses or false positives fail silently | **Chunked Sealed-Block Summary Fallback**: historical summary blocks are sealed read-only (immutable KV cache, zero write amplification), scanned in descending recent hit-rate order with LSM tombstone filtering |
| Hard to deploy on iPhone / Android / Mac simultaneously | **Pure Rust Core + Optional Bundled SQLite + UniFFI Dependency Inversion**: compiles to a **`529 KB` iOS arm64 library** with zero HTTP/TLS/Tokio dependencies |

---

## Architecture

```text
Write Path (remember / remember_structured / update / forget):
  Turns / Text ─► Recall-Aware Atomic Extraction (Detail + Verbatim turn_indices + Summary + Keywords)
                    ├─► Batch Conflict Resolution (Timestamp-safe ADD / UPDATE->LSM Tombstone / SKIP)
                    ├─► Detail Layer (SQLite, lossless verbatim source turns attached)
                    ├─► Summary Layer ──► Append to Tail Active Block Bk (Seal read-only when >= C_block)
                    └─► Keyword Layer ──► If new kw: Append strictly to Prefix Tail (Incremental Prefill!)
                                          Updates/Deletes use LSM Tombstones (Zero Sealed-Block Invalidation)

Read Path (recall):
  [First Fixed Prefix: Global Keyword Pool (KV Cache Hit!)] + [Dynamic Suffix: Query]
        │
        ▼ (Small Comparison Model or Main Model)
  Selected Keywords ──► Exact SQLite Inverted Index Lookup
        │
        ├─► S_detail <= T_th ──► Branch 1: Detail-Direct Comparison (Fast, Zero Detail Loss)
        ├─► S_detail >  T_th ──► Branch 2/3: Summary Screening ──► Sufficient? Return Summary : Load & Refine Detail
        │
        └─► 0 Keywords / 0 DB Hits / False-Positive Rejected:
              ▼
        Chunked Sealed-Block Summary Fallback:
          Order blocks by recent sliding-window hit rate H(Bi) descending
          For each block Bi: [Second Fixed Prefix: Summary Block Bi (KV Cache Hit!)] + [Query]
          Dual Modes: FullRecall (hot-block first + async cold prefetch + timeout) | BudgetEarlyStop
          Tombstone filter against SQLite
        │
        ▼ Optional 1-Hop Multi-Hop Completeness Check (reuses cached Keyword Pool Prefix KV!)
  Inject deduplicated memories into Main Reasoning Context
```

---

## Workspace Crates

- **`crates/haro-mem-core`**: **100% offline, runtime-agnostic, zero-HTTP/zero-TLS** Rust memory kernel (`rusqlite` with optional `bundled-sqlite` feature, `serde`/`serde_json`, `thiserror`, `async-trait` — zero `chrono`, zero `tokio`), implementing append-only prefix building, recall-aware atomic `remember()` with lossless `turn_indices` grounding + timestamp-safe LSM conflict resolution, zero-LLM `remember_structured()`, two-phase atomic `update()`, size-aware routing, hit-rate-ordered sealed-block fallback, 1-hop multi-hop recall, zero-LLM active session sibling expansion, optional single-writer Op-Log multi-device sync (`sync_dir`), and the pure `LlmBackend` dependency-inversion trait.
- **`crates/haro-mem-mcp`**: HTTP transport layer (`OpenAiCompatBackend` with 429/5xx exponential backoff retry, native DeepSeek & vLLM/oMLX thinking-toggle support, and multi-engine `cached_tokens` telemetry) + standards-compliant **Model Context Protocol (MCP) stdio server** (`haro-mcp`) with built-in proactive `initialize.instructions`, MCP tool annotations, `--config <file.json>` support, and 7 memory tools (`haro_remember`, `haro_remember_structured`, `haro_recall`, `haro_update`, `haro_forget`, `haro_stats`, `haro_compact`).
- **`crates/haro-mem-ffi`**: **Zero-HTTP/zero-TLS/zero-Tokio** UniFFI mobile SDK (`529 KB` stripped iOS arm64 dylib / `263 KB` gzipped linking system `libsqlite3`, or `2.8 MB` with `bundled-sqlite`) powered by `futures-executor` + **Dependency Inversion** (`FfiLlmBackend` callback interface) so **Swift (macOS/iOS)**, **Kotlin (Android)**, and **Python** host apps plug in their own local MLX / `llama.cpp` / Apple Foundation Models / `URLSession` / `OkHttp` backend directly.
- **`crates/haro-mem-cli`**: Ready-to-use `haro` CLI (`remember`, `remember-structured`, `recall`, `update`, `forget`, `compact`, `stats`, `sync`, `export-feedback`).
- **`crates/haro-mem-bench`**: Head-to-head benchmark harness comparing **HaroMemory** vs **BM25 Lexical RAG** vs **Dense Vector RAG** vs **Naive Uncached LLM Scan**.

---

## Quick Start

```bash
# 1. Run all 54 deterministic unit & stability tests (no GPU or API key required)
cargo test --workspace

# 2. Store a note or multi-turn session via unified `remember` (reads ~/.haro/config.json or HARO_* env vars)
export HARO_BASE_URL="https://api.example.com/v1"   # or http://127.0.0.1:8000/v1
export HARO_API_KEY="your-api-key"                  # omit for local servers
export HARO_WRITER_MODEL="your-model-id"
export HARO_COMPARE_MODEL="your-model-id"

cargo run -p haro-mem-cli -- remember \
  "Resolved PostgreSQL connection pool exhaustion in Order Service by deploying PgBouncer in transaction pooling mode with default_pool_size=60."

# 2b. Multi-turn conversation JSON via stdin or --file
echo '[{"role":"user","content":"I graduated with a Business Administration degree and adopted a golden retriever named Milo."}]' | \
  cargo run -p haro-mem-cli -- remember \
    --session-time "2026-12-17 16:00" \
    --source-id "session_42" \
    --max-memories 8

# 2c. Direct zero-LLM structured write (when the calling agent already extracted 3 layers)
cargo run -p haro-mem-cli -- remember-structured \
  --detail "PgBouncer transaction pooling fixed Postgres pool exhaustion." \
  --summary "Fixed Postgres pool exhaustion with PgBouncer." \
  --keywords "PostgreSQL,PgBouncer,pooling"

# 3. Recall relevant memories with full KV Cache telemetry
cargo run -p haro-mem-cli -- recall "How did we fix peak-hour database connection pool exhaustion?"
```

---

## MCP Server (`haro-mcp`) — Plug into Claude Code / Cursor / Agents

**Option A — Download Prebuilt Binary (recommended, no Rust required):**

Grab the prebuilt archive (includes both `haro-mcp` and `haro` CLI + `.sha256` checksums) from [GitHub Releases](https://github.com/harlliu/HaroMemory/releases) for **macOS Apple Silicon (`aarch64-apple-darwin`)**, **macOS Intel (`x86_64-apple-darwin`)**, **Linux (`x86_64` / `aarch64`, glibc & static `musl` for Alpine/containers)**, or **Windows (`x86_64-pc-windows-msvc`)**:

```bash
# Example: macOS Apple Silicon (replace version/target for Intel macOS or Linux)
curl -fLO https://github.com/harlliu/HaroMemory/releases/download/v0.3.1/haro-mcp-v0.3.1-aarch64-apple-darwin.tar.gz
tar -xzf haro-mcp-v0.3.1-aarch64-apple-darwin.tar.gz
rm -f /opt/homebrew/bin/haro-mcp && install -m 755 haro-mcp-v0.3.1-aarch64-apple-darwin/haro-mcp /opt/homebrew/bin/haro-mcp
```

**Option B — Build from Source:**

```bash
cargo build --release -p haro-mem-mcp
# Binary path: ./target/release/haro-mcp (Windows: .\target\release\haro-mcp.exe)
```

Both `haro-mcp` and the `haro` CLI automatically load **`~/.haro/config.json`** by default (cross-platform: `$HOME/.haro/config.json` on macOS/Linux, `%USERPROFILE%\.haro\config.json` on Windows; or a custom path via `--config <file.json>` / `HARO_CONFIG`), and fall back to `HARO_*` environment variables only for fields not present in the JSON config file (**precedence: CLI flags > JSON config file > `HARO_*` env vars > built-in defaults**).

Create `~/.haro/config.json` (on Windows: `%USERPROFILE%\.haro\config.json`):

```json
{
  "db": "~/.haro/memory.db",
  "base_url": "https://api.example.com/v1",
  "api_key": "your-api-key",
  "writer_model": "your-model-id",
  "compare_model": "your-model-id",
  "namespace": "default",
  "fallback_mode": "full",
  "disable_thinking": true,
  "enable_conflict_resolution": true,
  "enable_multihop_recall": false
}
```

Optional advanced keys in `config.json`: `max_output_tokens` (default `16384`), `expand_session_siblings` (default `true`), `comparison_context_window`, `latency_token_budget`, `main_model_injection_budget`, `summary_block_token_limit`.

> **Optional Multi-Device Sync (`sync_dir`)**: Disabled by default. Add `sync_dir` (e.g., an iCloud Drive, Syncthing, Dropbox, or WebDAV folder) to enable zero-server, conflict-free **single-writer append-only Op-Log sync** (`<sync_dir>/<device_id>/ops-XXXXXX.jsonl`). Remote inserts append strictly to each device's local active tail block without invalidating local sealed blocks or Prefix KV caches. Ensure `device_id` is **unique per device**, or omit it to auto-generate a persistent random ID per database:
>
> ```json
> {
>   "sync_dir": "/path/to/shared-folder/haro-oplog",
>   "device_id": "my-device-1"
> }
> ```

Then register `haro-mcp` in Claude Code / Cursor / your MCP client with zero extra args (or pass `--config /custom/path.json`):

```json
{
  "mcpServers": {
    "haro-memory": {
      "command": "/path/to/haro-mem/target/release/haro-mcp"
    }
  }
}
```

Exposed MCP tools (7): `haro_remember`, `haro_remember_structured`, `haro_recall`, `haro_update`, `haro_forget`, `haro_stats`, `haro_compact`.

You can also browse `haro-mcp`'s tools, quality score, and test it with [MCP Inspector](https://glama.ai/mcp/inspector) on the [Glama MCP Server listing](https://glama.ai/mcp/servers/harlliu/HaroMemory).

---

## Cross-Platform Mobile Bindings (iOS Swift / Android Kotlin — Dependency Inversion)

`crates/haro-mem-ffi` has **zero HTTP / TLS / Tokio dependencies** and gives callers full control over SQLite linking via Cargo features + the built-in `[profile.mobile]` size-optimized profile:

- **iOS arm64 (`--profile mobile --no-default-features`)**: **`529 KB`** Mach-O dylib (**`263 KB`** gzipped IPA delta) — links only `/usr/lib/libsqlite3.dylib` (`libsqlite3.tbd`) and `/usr/lib/libSystem.B.dylib`.
- **Bundled SQLite (`bundled-sqlite` default feature)**: `2.8 MB` dylib — statically bundles SQLite for standalone distribution.

Instead of bundling an HTTP client or hidden Rust thread pools into mobile apps, it runs on the caller's thread (`futures-executor`) and exports a UniFFI **Dependency-Inversion Callback Interface (`FfiLlmBackend`)** implemented by the host app:

```bash
# Install iOS target once via rustup
rustup target add aarch64-apple-ios

# Reproduce the 529 KB iOS arm64 library linking system libsqlite3
cargo rustc --profile mobile --target aarch64-apple-ios \
  -p haro-mem-ffi --no-default-features --lib --crate-type=cdylib -- -C link-arg=-lsqlite3

# Or build a static library (.a) for XCFramework / Xcode linking
cargo build --profile mobile --target aarch64-apple-ios \
  -p haro-mem-ffi --no-default-features

# Or build with statically bundled SQLite
cargo build --profile mobile --target aarch64-apple-ios -p haro-mem-ffi
```

```swift
// Swift (iOS / macOS) host implementation — plug in MLX Swift, llama.cpp Metal, or URLSession!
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

- **iOS / macOS (Swift)**: Download the prebuilt `HaroMemoryFFI-<tag>.xcframework.zip` (`aarch64-apple-ios` + `aarch64-apple-ios-sim` + generated `haro_mem_ffi.swift`) from [GitHub Releases](https://github.com/harlliu/HaroMemory/releases), or build from source via `cargo run -p haro-mem-ffi --features bindgen-cli --bin uniffi-bindgen`.
- **Android (Kotlin)**: Build via `cargo-ndk` for `arm64-v8a` and implement `FfiLlmBackend` with `llama.cpp` Vulkan, Android AICore, or `OkHttp`.

---

## License & Patent Notice

HaroMemory (`haro-mem`) is open-source software licensed under the **Apache License, Version 2.0** ([LICENSE](./LICENSE)), designed for zero-friction adoption across on-device apps, local agents, and enterprise infrastructure.

See [NOTICE.md](./NOTICE.md) for attribution and patent notice details regarding **Chinese Invention Patent Application No. `2026120425789`** (including the Apache-2.0 Section 3 patent license grant and retaliation clause).
