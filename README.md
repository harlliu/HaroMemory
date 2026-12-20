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
| **Prefix KV Cache Native** | **Yes** (append-only, up to `99.8%` local steady-state hit / `84.04×` TTFT speedup) | No | No | Partial (in-context) | No |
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

Optional advanced keys in `config.json`: `expose_admin_tools` (default `false`), `enable_write_semantic_recall` (default `true`), `max_forget_per_call` (default `3`; `0` disables autonomous erasure), `profile_scan_policy` (`"auto"` [default] | `"always_parallel"` | `"off"`), `parallel_profile_scan` (auto-enabled for remote APIs, `false` for local loopback servers), `profile_block_token_limit` (default `4096`), `max_profile_blocks_per_recall` (default `3`), `max_output_tokens` (default `16384`), `expand_session_siblings` (default `true`), `comparison_context_window`, `latency_token_budget`, `main_model_injection_budget`, `summary_block_token_limit`.

</details>

---

## Authoritative Benchmarks: Full LoCoMo (1,540 QA), Full LongMemEval-S (500 QA) & Hardware Scaling

All evaluations run unmodified `v0.5.0` `haro-mem-core` with **zero warmup (cold-start cloud KV cache)**, **zero dataset-specific prompts**, a **single category-blind answer prompt** (`--answer-ctx-chars 0`), **100% untruncated** retrieval baselines, and **0 ingestion / recall errors**. Cloud benchmarks use `deepseek-flash` (`DeepSeek-V4.1-Flash-1214`, 128K window, `T=0.0` routing/QA/judge, `T=0.1` extraction) and `BAAI/bge-m3` embeddings; cross-model blinded QA & independent judge audits use `Gemini Neon (High)`.

### 1. Full Official LoCoMo (ACL 2024 — All 10 Conversations, 1,540 Cat 1–4 QA, `1,536` Recall Denom)

| System (`deepseek-flash`) | Recall@5 (1,536) | Recall (All) | **Overall QA (1,540)** | Multi-hop (282) | Temporal (321) | Open-dom. (96) | Single-hop (841) | Avg Ctx Tok | Avg Sess | Ingest /Sess |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Mem0 v2.2.1 (`bge-m3`, Top-10) | — | — | 55.6% (856) | 34.4% | 56.1% | 31.3% | 65.3% | **466** | — | 16,036 ms |
| Dense RAG (`bge-m3`, Top-5) | 74.2% | 74.2% | 73.6% (1,134) | 53.5% | 67.0% | 46.9% | 86.0% | 4,617 | 5.00 | — |
| Full-Context (100% verbatim) | 100%* | 100%* | 75.8% (1,167) | 52.5% | 73.2% | 44.8% | 88.1% | 24,129 | All | — |
| BM25 RAG (Top-5) | 77.4% | 77.4% | 75.9% (1,169) | 45.0% | 69.2% | 46.9% | **92.2%** | 4,535 | 5.00 | — |
| **HaroMemory `v0.5.0`** | **86.8%** | **91.5%** | **84.4% (1,299)** | **79.8%** | **82.9%** | **49.0%** | 90.5% | 1,864 | **3.80** | **523 ms** |

*\*Full-Context injects 100% of all sessions by construction (not Top-5).*

- **Beating 100% Full-Context Stuffing (+8.6 pp with 12.9× fewer tokens)**: Even with zero retrieval loss and 97.3% provider KV cache hit on the 24,129-token verbatim history, Full-Context suffers severe attention dilution on Multi-hop (**52.5%**) and Temporal (**73.2%**). HaroMemory raises Multi-hop to **79.8% (+27.3 pp)** and Temporal to **82.9% (+9.7 pp)** using **92.3% fewer tokens** (`1,864` vs `24,129`).
- **Beating `BAAI/bge-m3` Dense RAG & Open-Source Mem0 v2.2.1**: Leads multi-chunk `bge-m3` Dense RAG by **+12.6 pp** at strict Top-5 recall (`86.8%` vs `74.2%`) and **+10.8 pp** QA (`84.4%` vs `73.6%`) with **59.6% fewer tokens**; leads open-source `mem0ai==2.2.1` (default Qdrant backend, Top-10, identical LLM & `bge-m3` embeddings, no optional Neo4j graph/reranker extras) by **+28.8 pp** while ingesting **30.7× faster** (`523 ms` vs `16,036 ms/session`).
- **Cold-start cloud telemetry**: `272` sessions ingested → `1,796` memories (`1,200` episodic, `596` profile), `0` errors; **`46.1%`** cold-start cloud Prefix KV Cache hit (`8.45M / 18.32M` routing prompt tokens, `11.9K`/query); `3.98` avg LLM calls/query; recall latency `2.67 s` avg / `6.10 s` p95.

### 2. Full Official LongMemEval-S (ICLR 2025 — All 500 QA: 470 Across 6 Categories + 30 `*_abs` Abstention)

| System (`deepseek-flash`) | **All (500)** | 6-Cat (470) | Pref. (30) | Multi (121) | Temp. (127) | Update (72) | User (64) | Asst. (56) | Abs. (30) | Avg Ctx Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 (Top-5) | 80.6% (403) | 80.0% | 66.7% | 62.8% | 77.2% | 88.9% | **96.9%** | **100.0%** | **90.0%** | 16,251 |
| Dense (`bge-m3`, Top-5) | 83.0% (415) | 82.6% | 66.7% | 74.4% | 70.9% | **97.2%** | **96.9%** | **100.0%** | **90.0%** | 16,119 |
| **HaroMemory `v0.5.0`** | **89.4% (447)** | **89.4%** | **86.7%** | **81.0%** | **87.4%** | 94.4% | 95.3% | **100.0%** | **90.0%** | **5,290** |

- **Largest gains on hard reasoning categories**: **+20.0 pp** on `single-session-preference` (**86.7%** vs `66.7%` for both BM25 & `bge-m3`), **+16.5 pp** over `bge-m3` on `temporal-reasoning` (**87.4%** vs `70.9%`) via pure-Rust proleptic Gregorian calendar grounding, and **+6.6 pp / +18.2 pp** on `multi-session` (**81.0%** vs `74.4%` / `62.8%`), while compressing context by **67.2% (3.05× leaner: `5,290` vs `16,119` tokens; `2.02` vs `5.00` avg sessions)**.
- **Full-scale telemetry**: `23,867` sessions ingested at **`824 ms/session`** → `112,753` memories (`87,828` episodic, `24,925` profile), `0` errors; strict `Recall@5 = 88.3%` / `Recall(All) = 88.7%` (vs `88.9%` Dense, `83.4%` BM25 — LSM tombstoning intentionally masks outdated `knowledge-update` sessions while sustaining `94.4%` update QA); **`46.9%`** cold-start Prefix KV Cache hit (`4.65M / 9.91M` tokens, `19.8K`/query across 500 isolated single-query DBs); `5.06` avg LLM calls; recall latency `3.97 s` avg / `9.00 s` p95.

### 3. Cross-Model Blinded QA & Independent Judge Audit (`Gemini Neon (High)`)

| System (`Gemini Neon (High)` 3-Way Blinded QA) | **Overall (310)** | Multi-hop (80) | Temporal (80) | Open-dom. (70) | Single-hop (80) | Avg Ctx Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 RAG (Top-5) | 69.7% (216) | 40.0% (32) | 75.0% (60) | 72.9% (51) | **91.3% (73)** | 4,521 |
| Dense RAG (`bge-m3`, Top-5) | 71.6% (222) | 55.0% (44) | 76.3% (61) | 67.1% (47) | 87.5% (70) | 4,589 |
| **HaroMemory `v0.5.0`** | **85.5% (265)** | **83.8% (67)** | **87.5% (70)** | **80.0% (56)** | 90.0% (72) | **2,357** |

- **Frontier QA scaling (same frozen contexts)**: On a category-balanced 310-question slice of our LoCoMo 1,540 contexts, pairing HaroMemory's lightweight `deepseek-flash` memory engine with blinded **`Gemini Neon (High)`** lifts overall accuracy to **85.5% (+13.9 pp vs `bge-m3`, +15.8 pp vs BM25)** while cutting context by **48.6%** vs Dense (`47.9%` vs BM25). On the exact same 70 frozen Open-domain contexts, accuracy leaps from **44.3% (`31/70`)** under `deepseek-flash` (overall `74.8%` vs `64.5%` Dense, `63.9%` BM25) to **80.0% (`56/70`, +12.9 pp vs `bge-m3`)**.
- **Independent Judge Agreement (`Cohen's κ = 0.9404`)**: Auditing 150 stratified LongMemEval-S items (450 blinded A/B/C predictions across BM25, `bge-m3`, and HaroMemory) with **`Gemini Neon (High)`** yields **98.44% raw agreement (`443/450`, `κ = 0.9404`)** with **100.0% agreement** on HaroMemory's 150 items (`90.7%` under both judges). Under the independent judge, HaroMemory's margin over `bge-m3` widens from `+8.7 pp` to **`+10.0 pp`** (`90.7%` vs `80.7%`; BM25 `81.3%`).

### 4. Real-Hardware Prefix KV Cache TTFT (Apple M4 Max), Local Offline Qwen3 & Systems Scaling

- **Isolated Apple M4 Max `oMLX` Prefix KV Cache TTFT (`Qwen3-30B-A3B-Instruct-2507-8bit`, zero background GPU load)**: Tail-only appends sustain **96.3–99.8%** steady-state KV cache hit rate from `N = 50` (`1,863` tok) to `N = 1,200` (`42,564` tok), delivering **6.91× → 84.04×** streaming TTFT speedup (**`1.15 s` vs `96.83 s`**, saving **95.7 s/query** at `42.6K` tokens) and **1.50×–1.94×** speedup (for `N ≥ 100`) even on the first query after a bulk 50–100% store expansion.
- **100% Local Offline End-to-End Feasibility (`Qwen3-30B-A3B-Instruct-2507-8bit`, LoCoMo Convs 0–1, `n = 56`, zero cloud calls)**: Extracts `229` memories (`151` episodic, `78` profile) with `0` errors; cuts context by **36.5%** (`2,884` vs `4,541` tok), raises overall evidence recall from `66.7%` to **`74.1%` (`40/54`, +7.4 pp)** across `6.41` vs `5.00` avg sessions (strict `Recall@5`: `63.0%` vs `66.7%`), and reaches **`71.4%` (`40/56`)** vs BM25 `66.1%` (`37/56`, +5.3 pp) while beating or tying BM25 across all 4 categories (`40.2%` cold-start local KV hit, peaking at `78–86%` on `DetailDirect`/`ProfileDirect` and `92%` on `SummaryFallbackScan`; `19.04 s` avg / `45.65 s` p95 recall at `--concurrency 1`).
- **Offline SQLite Storage, Durable Write Scaling & Op-Log Sync (`N = 100 → 10,000` on M4 Max SSD)**: **10,000 atomic memories occupy `7.84 MiB`** (`822 B/memory`); near-constant durable write latency **`5.01–5.12 ms p50`** (`6.48–7.06 ms p95`, including SQLite WAL commit + inline Op-Log JSONL emission & `sync_data()`); incremental `Sync Check` (`0` pending) takes `11.3 ms`; `Cold Sync Pull` replays all 10,000 ops onto a fresh device with zero duplicates in **`2.87 s`** (`~3,486 ops/s`).

<details>
<summary><strong>Detailed Hardware TTFT, SQLite Scaling &amp; Module Ablation Tables (LoCoMo 310)</strong></summary>

#### Isolated Apple M4 Max `oMLX 0.8.6rc2` Prefix KV Cache TTFT (`Qwen3-30B-A3B-Instruct-2507-8bit`)

| Memories (`N`) | Prompt Tok | Growth TTFT (Hit%) | Steady TTFT (Hit%) | Mutated TTFT (Hit%) | Steady Speedup | Growth Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 1,863 | 1,001.1 ms (0.0%) | **162.1 ms (96.3%)** | 1,120.3 ms (0.0%) | **6.91×** | 1.12× |
| 100 | 3,635 | 1,453.1 ms (49.3%) | **253.8 ms (98.7%)** | 2,784.4 ms (0.0%) | **10.97×** | 1.92× |
| 200 | 7,174 | 3,754.2 ms (50.0%) | **542.2 ms (96.4%)** | 6,493.0 ms (0.0%) | **11.98×** | 1.73× |
| 400 | 14,245 | 10,373.6 ms (48.5%) | **610.3 ms (98.9%)** | 16,522.7 ms (0.0%) | **27.07×** | 1.59× |
| 800 | 28,402 | 33,620.2 ms (49.6%) | **1,269.8 ms (99.2%)** | 50,351.2 ms (0.0%) | **39.65×** | 1.50× |
| 1,200 | 42,564 | 49,959.3 ms (66.2%) | **1,152.2 ms (99.8%)** | 96,833.4 ms (0.0%) | **84.04×** | **1.94×** |

#### Module Ablation Study & Tight-Budget Stress Test (Category-Balanced LoCoMo 310, `deepseek-flash`, Recall Denom = `306`)

| Variant | Rec@5 | Rec(All) | QA (310) | Multi-hop (80) | Open-dom. (70) | LLM Calls | Avg / p95 Lat. |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full HaroMemory `v0.5.0`** | 77.5% | 84.3% | 76.1% | 62/80 | 36/70 | 4.64 | 3.32 s / 7.10 s |
| Tight Budget (`T_th=256`, `summary-only`) | 74.5% (-3.0) | 83.3% (-1.0) | **73.2% (-2.9)** | 60/80 (-2) | **31/70 (-5)** | **11.82 (2.55×)** | **7.92 s / 23.09 s** |
| w/o Profile Prefix Channel (`no-profile`) | **73.5% (-4.0)** | 82.0% (-2.3) | 75.2% (-0.9) | 64/80 (+2) | 33/70 (-3) | 4.24 | 3.33 s / 7.31 s |
| w/o Aggregation Sweep (`no-agg-sweep`) | 75.2% (-2.3) | **81.7% (-2.6)** | 75.5% (-0.6) | 59/80 (-3) | 36/70 (0) | 4.26 | 3.69 s / 8.88 s |
| w/o Multi-hop & Siblings (`no-mh-sib.`) | 76.8% (-0.7) | 83.7% (-0.6) | 74.8% (-1.3) | **58/80 (-4)** | 34/70 (-2) | 2.94 | 2.36 s / 5.18 s |
| w/o Write Consolidation (`no-consol.`) | 75.5% (-2.0) | 83.3% (-1.0) | 76.8% (+0.7) | 64/80 (+2) | 36/70 (0) | 4.53 | 3.18 s / 6.77 s |

*(Note: Relative to full LoCoMo 1,540, LoCoMo 310 is category-balanced—upweighting Open-domain from 6.2% to 22.6% and downweighting Single-hop from 54.6% to 25.8%—so Full HaroMemory micro-averaged QA shifts from `84.4%` to `76.1%`. Bold in ablated rows marks the sharpest degradation per column.)*

#### Offline SQLite Storage, Durable Write Latency & Two-Device Op-Log Sync Scaling (Apple M4 Max SSD)

| Memories (`N`) | SQLite Size | Bytes/Mem | Write p50 / p95 | List-50 p50 | Sync Check | Cold Sync Pull |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 224.0 KiB | 2,294 | 5.01 / 6.91 ms | 0.33 ms | 0.8 ms | 30.3 ms |
| 500 | 572.0 KiB | 1,171 | 5.05 / 6.93 ms | 0.52 ms | 1.2 ms | 95.6 ms |
| 1,000 | 956.0 KiB | 979 | 5.04 / 6.52 ms | 0.87 ms | 1.8 ms | 169.7 ms |
| 5,000 | 3.98 MiB | 835 | 5.03 / 6.48 ms | 3.92 ms | 3.5 ms | 1,107.2 ms |
| **10,000** | **7.84 MiB** | **822** | **5.12 / 7.06 ms** | **7.22 ms** | **11.3 ms** | **2,869.0 ms** |

</details>

<details>
<summary><strong>Transparent Methodology Disclosures &amp; Exact Reproduction Commands</strong></summary>

- **Peer-review fairness disclosures**:
  1. **Complete official datasets**: LoCoMo evaluates all `1,540` answerable Cat 1–4 questions across all 10 conversations (official multimodal `blip_caption` included identically for all systems; 4 empty-gold items excluded from recall denominator = `1,536`). LongMemEval-S evaluates all `500` questions (`470` across all 6 official categories + `30` `*_abs` abstention items).
  2. **Models & judge integrity**: Main runs use `deepseek-flash` (`DeepSeek-V4.1-Flash-1214`, `T=0.0` routing/QA/judge, `T=0.1` extraction) and `BAAI/bge-m3` (`1,600`-char chunks / `1,200`-char stride, Top-5 untruncated; Mem0 `v2.2.1` default Qdrant, Top-10, `max_tokens=4096`). Self-judge bias is ruled out via randomized A/B/C blinded evaluation with `Gemini Neon (High)` (`98.44%` agreement, `Cohen's κ = 0.9404` across 450 predictions).
  3. **Asymmetric cost-tiering tradeoff**: Unlike `0 ms` lexical BM25, HaroMemory invokes `4.0–5.1` cheap, KV-cached comparison-model routing calls per recall (`2.7–4.0 s` avg on cloud APIs, `11.9K–19.8K` routing prompt tokens/query, `46–47%` cold-start cached) to cut expensive downstream QA context by `48–92%` on cloud benchmarks (`36.5%` offline) and raise accuracy by `+6.4` to `+15.8 pp` over strong retrieval/full-context baselines (`+5.3 pp` offline; `+28.8 pp` over Mem0 v2.2.1).
  4. **No cross-paper apples-to-oranges claims**: All tables compare baselines executed under identical models, prompts, and evaluators.

```bash
# Download official datasets (Hugging Face / upstream)
# LongMemEval-S: https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned
# LoCoMo:        https://github.com/snap-research/locomo (data/locomo10.json)
# Optional ModelScope mirror (fast in mainland China):
#   uvx --from modelscope-hub modelscope download --dataset evalscope/locomo --local_dir ./data/locomo
#   uvx --from modelscope-hub modelscope download --dataset evalscope/longmemeval-cleaned --include 'longmemeval_s_cleaned.json' --local_dir ./data/longmemeval

# Reproduce Full LoCoMo (1,540 Cat 1–4 QA across all 10 conversations)
HARO_BASE_URL="https://api.example.com/v1" HARO_API_KEY="your-api-key" \
cargo run --release -p haro-mem-bench --bin haro_eval -- \
  --model deepseek-flash --judge-model deepseek-flash \
  --embed-url http://127.0.0.1:8098/v1 --embed-model BAAI/bge-m3 \
  --concurrency 12 locomo --file data/locomo/locomo10.json \
  --convs 10 --per-category 1000

# Reproduce Full LongMemEval-S (500 QA: 470 across 6 categories + 30 abstention)
HARO_BASE_URL="https://api.example.com/v1" HARO_API_KEY="your-api-key" \
cargo run --release -p haro-mem-bench --bin haro_eval -- \
  --model deepseek-flash --judge-model deepseek-flash \
  --embed-url http://127.0.0.1:8098/v1 --embed-model BAAI/bge-m3 \
  --concurrency 8 longmemeval \
  --file data/longmemeval/longmemeval_s_cleaned.json \
  --per-category 200 --abstention 50

# Reproduce 100% Local Offline End-to-End Validation (Apple Silicon oMLX, LoCoMo Convs 0–1, n=56)
cargo run --release -p haro-mem-bench --bin haro_eval -- \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen3-30B-A3B-Instruct-2507-8bit --concurrency 1 \
  locomo --file data/locomo/locomo10.json --convs 2 --per-category 8
```

</details>

---

## Why HaroMemory?

| Problem in Traditional Agent Memory / RAG | How HaroMemory Solves It |
| :--- | :--- |
| Dense embeddings miss metaphors, implicit state & rare domain terms | **Vectorless semantic routing**: a fast LLM selects keywords directly over the global keyword registry |
| Re-prefilling thousands of keywords/summaries is too slow | **Append-only Prefix KV Cache**: strictly fixed token-boundary-isolated prefix (`system`) + dynamic query (`user`), updated *only* at the tail on new keywords |
| Fixed `Index -> Summary -> Full` pipeline adds latency when few items match | **Size-Aware Adaptive Granularity Router**: `S_detail <= T_th` goes **Detail-Direct** (1 pass, zero loss); `S_detail > T_th` drops to **Summary-First** screening |
| Keyword misses or false positives fail silently | **Chunked Sealed-Block Summary Fallback**: historical summary blocks are sealed read-only (immutable KV cache, avoiding in-place block rewrites during active sessions), scanned in descending hit-rate order with LSM tombstone filtering |
| Hard to ship on iPhone / Android / Mac simultaneously | **Rust Core + Optional Bundled SQLite + UniFFI Dependency Inversion**: compiles to an **`886 KiB` iOS arm64 library** (`475 KiB` gzipped) with zero HTTP/TLS/Tokio dependencies |

---

## Workspace Crates

- **`crates/haro-mem-core`**: **100% offline, runtime-agnostic, zero-HTTP/zero-TLS** Rust memory kernel (`rusqlite` with optional `bundled-sqlite` feature, `serde`/`serde_json`, `thiserror`, `async-trait` — zero `chrono`, zero `tokio`), implementing append-only prefix building, recall-aware atomic `remember()` with lossless `turn_indices` grounding + timestamp-safe LSM conflict resolution, zero-LLM `remember_structured()`, two-phase atomic `update()`, size-aware routing, hit-rate-ordered sealed-block fallback, 1-hop multi-hop recall, zero-LLM active session sibling expansion, optional single-writer Op-Log multi-device sync (`sync_dir`), and the pure `LlmBackend` dependency-inversion trait.
- **`crates/haro-mem-mcp`**: HTTP transport layer (`OpenAiCompatBackend` with 429/5xx exponential backoff retry, native DeepSeek & vLLM/oMLX thinking-toggle support, no-redirect/4 MiB body hardening, and multi-engine `cached_tokens` telemetry) + standards-compliant **Model Context Protocol (MCP) stdio server** (`haro-mcp`) exposing 2 autonomous core tools by default (`haro_recall`, `haro_remember`) plus 4 optional admin tools via `--expose-admin-tools` (`haro_list`, `haro_stats`, `haro_compact`, `haro_sync`).
- **`crates/haro-mem-ffi`**: **Zero-HTTP/zero-TLS/zero-Tokio** UniFFI mobile SDK (`886 KiB` stripped iOS arm64 dylib / `475 KiB` gzipped linking system `libsqlite3`, or `bundled-sqlite` option) powered by `futures-executor` + **Dependency Inversion** (`FfiLlmBackend` callback interface) for **Swift (macOS/iOS)**, **Kotlin (Android)**, and **Python**.
- **`crates/haro-mem-cli`**: Ready-to-use `haro` CLI (`remember`, `remember-structured`, `recall`, `list`, `update`, `forget`, `compact`, `stats`, `sync`, `export-feedback`).
- **`crates/haro-mem-bench`**: Official LoCoMo / LongMemEval-S & head-to-head benchmark harness comparing **HaroMemory** vs **BM25 Lexical RAG** vs **Dense Vector RAG** vs **Naive Uncached LLM Scan**.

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

# 2c. Direct zero-LLM structured write (~1 ms local WAL / ~5 ms durable with Op-Log sync; supports --kind episodic|profile & --subject)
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
