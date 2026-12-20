# HaroMemory (`haro-mem`)

**Vectorless, Prefix-KV-Cached Long-Term Memory Engine & MCP Server for AI Agents**

[![CI](https://github.com/harlliu/HaroMemory/actions/workflows/ci.yml/badge.svg)](https://github.com/harlliu/HaroMemory/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/harlliu/HaroMemory)](https://github.com/harlliu/HaroMemory/releases)
[![MCP Registry](https://img.shields.io/badge/MCP_Registry-io.github.harlliu%2Fharomemory-0ea5e9)](https://registry.modelcontextprotocol.io/v0.1/servers?search=haromemory)
[![Glama MCP Server](https://glama.ai/mcp/servers/harlliu/HaroMemory/badges/score.svg)](https://glama.ai/mcp/servers/harlliu/HaroMemory)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Rust](https://img.shields.io/badge/Rust-Core_%2B_UniFFI-orange.svg)](#workspace-crates)

**English** | [简体中文](./README.zh-CN.md)

> **Zero vector database. Zero embedding model. Zero Docker required. Single SQLite file. `886 KiB` iOS arm64 library (`475 KiB` gzipped). Prefix-KV-Cache native.**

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
| **Mobile / Edge Footprint** | **`886 KiB`** iOS arm64 UniFFI dylib (`475 KiB` gzipped) | Python / Cloud API | Server-side | Python server | Heavy (embed runtime + index) |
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

> **2 Autonomous Core MCP Tools (default)**: `haro_recall` and `haro_remember` (autonomously recalls related memories to handle multi-fact extraction, profile `MERGE`, conflict `UPDATE`, and explicit user `FORGET`/`REDACT` — zero raw memory IDs needed).
> **+4 Optional Admin MCP Tools** (via `--expose-admin-tools`, `HARO_EXPOSE_ADMIN_TOOLS=true`, or `"expose_admin_tools": true`): `haro_list`, `haro_stats`, `haro_compact`, `haro_sync`. Deterministic direct commands (`remember-structured`, `update`, `forget`) remain available in the `haro` CLI and Rust/UniFFI SDK.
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

Optional advanced keys in `config.json`: `expose_admin_tools` (default `false`), `enable_autonomous_forget` (default `true`), `max_forget_per_call` (default `3`), `profile_scan_policy` (`"auto"` [default] | `"always_parallel"` | `"off"`), `parallel_profile_scan` (auto-enabled for remote APIs, `false` for local loopback servers), `profile_block_token_limit` (default `4096`), `max_profile_blocks_per_recall` (default `3`), `max_output_tokens` (default `16384`), `expand_session_siblings` (default `true`), `comparison_context_window`, `latency_token_budget`, `main_model_injection_budget`, `summary_block_token_limit`.

</details>

---

## Authoritative Benchmarks: LongMemEval-S (ICLR 2025) & LoCoMo (ACL 2024)

Evaluated via `haro_eval` (`crates/haro-mem-bench/src/bin/haro_eval.rs`) on the exact `v0.5.0` release binary with **zero warmup (cold-start KV cache)**, **zero dataset-specific prompts**, a **single category-blind answer prompt**, **100% untruncated** **BM25 (Top-5)** baseline, and **0 ingestion / recall errors**:

### 1. Unified LongMemEval-S (ICLR 2025 — 70 Stratified Questions: 6 Official Categories × 10 + 10 `*_abs` Abstention)

| System | Recall@5 (60) | Recall (All, 60) | **6-Cat QA (60)** | **Abstention (10)** | **Unified QA (70)** | Avg Ctx Tok | Avg Sess |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 RAG (Top-5, untruncated) | 50/60 (83.3%) | 50/60 (83.3%) | 47/60 (78.3%) | 10/10 (100.0%) | 57/70 (81.4%) | 15,394 | 5.00 |
| **HaroMemory `v0.5.0` (`deepseek-flash`)** | **57/60 (95.0%)** | **57/60 (95.0%)** | **55/60 (91.7%)** | **10/10 (100.0%)** | **65/70 (92.9%)** | **4,662 (-69.7%)** | **1.91** |

- **Per-type QA accuracy (`Haro v0.5.0` vs `BM25`)**: `knowledge-update` **10/10** (vs 8/10), `single-session-assistant` **10/10** (vs 10/10), `single-session-preference` **9/10** (vs 6/10), `single-session-user` **9/10** (vs 10/10), `temporal-reasoning` **9/10** (vs 9/10), `multi-session` **8/10** (vs 4/10, **2×**), `abstention` **10/10** (vs 10/10).
- **Efficiency & cold-start telemetry**: `3,387` sessions ingested at **`575 ms/session`** (`16,004` memories, `0` errors); **`46.6%` cold-start Prefix KV Cache hit** (`691,072 / 1,484,100` tokens); `3.3×` leaner downstream context (`4,662` vs `15,394` tokens); recall latency Avg `3,449.5 ms` / P95 `6,766 ms` (`5.36` LLM calls/query).

### 2. Official LoCoMo (ACL 2024 — All 10 Conversations, 310 Stratified QA, `306` Non-Empty Gold Recall Denom)

| System & QA Model | Recall@5 (306) | Recall (All, 306) | **Overall QA (310)** | Multi-hop (80) | Temporal (80) | Open-domain (70) | Single-hop (80) | Avg Ctx Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 (Top-5) + `deepseek-flash` | 187/306 (61.1%) | 187/306 (61.1%) | 197/310 (63.5%) | 35/80 (43.8%) | 56/80 (70.0%) | 32/70 (45.7%) | 74/80 (92.5%) | 4,521 |
| **Haro `v0.5.0` + `deepseek-flash`** | **237/306 (77.5%)** | **258/306 (84.3%)** | **236/310 (76.1%)** | **62/80 (77.5%)** | **67/80 (83.8%)** | **36/70 (51.4%)** | 71/80 (88.8%) | **2,432 (-46.2%)** |
| BM25 (Top-5) + `Gemini Neon (High)` *(blinded A/B)* | 187/306 (61.1%) | 187/306 (61.1%) | 220/310 (71.0%) | 36/80 (45.0%) | 60/80 (75.0%) | 51/70 (72.9%) | 73/80 (91.2%) | 4,521 |
| **Haro `v0.5.0` + `Gemini Neon (High)`** *(blinded A/B)* | **237/306 (77.5%)** | **258/306 (84.3%)** | **266/310 (85.8%)** | **69/80 (86.2%)** | **70/80 (87.5%)** | **53/70 (75.7%)** | **74/80 (92.5%)** | **2,432 (-46.2%)** |

- **Strict Top-5 parity & frontier QA scaling**: Even at strict Top-5 parity (`Recall@5`), Haro leads BM25 by **+16.4 pp** (`77.5%` vs `61.1%`) and **+23.2 pp** overall (`84.3%`) while using **46.2% fewer context tokens** (`2,432` vs `4,521`; AvgSessions `5.77` vs `5.00`). Keeping Haro's memory engine on lightweight `deepseek-flash` while pairing the retrieved context with **`Gemini Neon (High)`** in a randomized-slot blinded A/B evaluation lifts overall LoCoMo accuracy to **85.8% (`266/310`, +14.8 pp vs BM25)** and wins **all 4 categories** (Multi-hop **86.2%**, +41.2 pp vs BM25).
- **Efficiency & cold-start telemetry**: `272` sessions ingested at **`692 ms/session`** (`1,784` memories, `0` errors); **`43.1%` cold-start Prefix KV Cache hit** (`1,992,960 / 4,628,668` tokens); recall latency Avg `3,318.9 ms` / P95 `7,099 ms` (`4.64` LLM calls/query).

<details>
<summary><strong>Transparent Methodology Disclosures &amp; Exact Reproduction Commands</strong></summary>

- **Subset & fairness disclosures**:
  1. **Stratified subsets**: LongMemEval-S evaluates 70/500 questions (10 per each of the 6 official categories + 10 `*_abs` abstention items) in a **single unified run**; LoCoMo evaluates 310/1,540 questions across all 10 official conversations (stratified `<= 8/cat`, official `blip_caption` included identically for all systems, with the 4 empty-gold items excluded from the recall denominator = `306`).
  2. **Judge disclosure**: Built-in `haro_eval` runs use `deepseek-flash` (non-thinking) for both memory/QA and judging under official rubrics. The LoCoMo frontier comparison uses **`Gemini Neon (High)`** on the exact same saved `v0.5.0` and BM25 retrieved contexts with randomized A/B slot blinding.
  3. **Latency vs. accuracy tradeoff**: Unlike `0 ms` lexical BM25, Haro trades `~3.3–3.4 s` average recall latency (`4.6–5.4` small-model calls, `43–47%` cold-start KV cache hit) for `46–70%` smaller downstream QA prompts and `+11.5 pp` to `+14.8 pp` higher end-to-end QA accuracy.
  4. **No cross-paper apples-to-oranges claims**: Main tables only compare baselines evaluated inside the same `haro_eval` harness on the identical subset, prompts, and judge.

```bash
# Download official datasets (Hugging Face / upstream)
# LongMemEval-S: https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned
# LoCoMo:        https://github.com/snap-research/locomo (data/locomo10.json)
# Optional ModelScope mirror (fast in mainland China):
#   uvx --from modelscope-hub modelscope download --dataset evalscope/locomo --local_dir ./data/locomo
#   uvx --from modelscope-hub modelscope download --dataset evalscope/longmemeval-cleaned --include 'longmemeval_s_cleaned.json' --local_dir ./data/longmemeval

# Reproduce Unified LongMemEval-S 70q (60 official + 10 abstention)
HARO_API_KEY="your-api-key" cargo run --release -p haro-mem-bench --bin haro_eval -- \
  --base-url https://api.example.com/v1 --model deepseek-flash --judge-model deepseek-flash --concurrency 8 \
  longmemeval --file data/longmemeval/longmemeval_s_cleaned.json --per-category 10 --abstention 10

# Reproduce Official LoCoMo 310q (all 10 conversations, saving retrieved contexts for cross-model QA)
HARO_API_KEY="your-api-key" cargo run --release -p haro-mem-bench --bin haro_eval -- \
  --base-url https://api.example.com/v1 --model deepseek-flash --judge-model deepseek-flash --concurrency 8 \
  locomo --file data/locomo/locomo10.json --convs 10 --per-category 8 --save-contexts locomo310_contexts.json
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
| Hard to ship on iPhone / Android / Mac simultaneously | **Pure Rust Core + Optional Bundled SQLite + UniFFI Dependency Inversion**: compiles to an **`886 KiB` iOS arm64 library** (`475 KiB` gzipped) with zero HTTP/TLS/Tokio dependencies |

---

## Workspace Crates

- **`crates/haro-mem-core`**: **100% offline, runtime-agnostic, zero-HTTP/zero-TLS** Rust memory kernel (`rusqlite` with optional `bundled-sqlite` feature, `serde`/`serde_json`, `thiserror`, `async-trait` — zero `chrono`, zero `tokio`), implementing append-only prefix building, recall-aware atomic `remember()` with lossless `turn_indices` grounding + timestamp-safe LSM conflict resolution, zero-LLM `remember_structured()`, two-phase atomic `update()`, size-aware routing, hit-rate-ordered sealed-block fallback, 1-hop multi-hop recall, zero-LLM active session sibling expansion, optional single-writer Op-Log multi-device sync (`sync_dir`), and the pure `LlmBackend` dependency-inversion trait.
- **`crates/haro-mem-mcp`**: HTTP transport layer (`OpenAiCompatBackend` with 429/5xx exponential backoff retry, native DeepSeek & vLLM/oMLX thinking-toggle support, no-redirect/4 MiB body hardening, and multi-engine `cached_tokens` telemetry) + standards-compliant **Model Context Protocol (MCP) stdio server** (`haro-mcp`) exposing 2 autonomous core tools by default (`haro_recall`, `haro_remember`) plus 4 optional admin tools via `--expose-admin-tools` (`haro_list`, `haro_stats`, `haro_compact`, `haro_sync`).
- **`crates/haro-mem-ffi`**: **Zero-HTTP/zero-TLS/zero-Tokio** UniFFI mobile SDK (`886 KiB` stripped iOS arm64 dylib / `475 KiB` gzipped linking system `libsqlite3`, or `bundled-sqlite` option) powered by `futures-executor` + **Dependency Inversion** (`FfiLlmBackend` callback interface) for **Swift (macOS/iOS)**, **Kotlin (Android)**, and **Python**.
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

- **iOS arm64 (`--profile mobile --no-default-features`)**: **`886 KiB`** stripped Mach-O dylib (**`475 KiB`** gzipped IPA delta) — links only `/usr/lib/libsqlite3.dylib` (`libsqlite3.tbd`) and `/usr/lib/libSystem.B.dylib`.
- **Prebuilt XCFramework**: Download `HaroMemoryFFI-<tag>.xcframework.zip` (`aarch64-apple-ios` + `aarch64-apple-ios-sim` + generated `haro_mem_ffi.swift`) directly from [GitHub Releases](https://github.com/harlliu/HaroMemory/releases).
- **Android (Kotlin)**: Build via `cargo-ndk` for `arm64-v8a` and implement `FfiLlmBackend` with `llama.cpp` Vulkan, Android AICore, or `OkHttp`.

<details>
<summary><strong>Swift Host Example &amp; Mobile Build Commands</strong></summary>

```bash
# Install iOS target once via rustup
rustup target add aarch64-apple-ios

# Reproduce the 886 KiB stripped iOS arm64 library linking system libsqlite3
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
