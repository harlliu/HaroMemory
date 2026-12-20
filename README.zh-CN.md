# HaroMemory (`haro-mem`)

**面向 AI Agent 的无向量、前缀 KV Cache 原生长期记忆引擎与 MCP Server**

[![CI](https://github.com/harlliu/HaroMemory/actions/workflows/ci.yml/badge.svg)](https://github.com/harlliu/HaroMemory/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/harlliu/HaroMemory)](https://github.com/harlliu/HaroMemory/releases)
[![MCP Registry](https://img.shields.io/badge/MCP_Registry-io.github.harlliu%2Fharomemory-0ea5e9)](https://registry.modelcontextprotocol.io/v0.1/servers?search=haromemory)
[![Glama MCP Server](https://glama.ai/mcp/servers/harlliu/HaroMemory/badges/score.svg)](https://glama.ai/mcp/servers/harlliu/HaroMemory)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Rust](https://img.shields.io/badge/Rust-Core_%2B_UniFFI-orange.svg)](#工作区模块说明)

[English](./README.md) | **简体中文**

> **零向量数据库 · 零 Embedding 模型 · 无需 Docker · 单文件 SQLite · iOS arm64 仅 `886 KiB`（gzip 后 `475 KiB`）· 前缀 KV Cache 原生架构**

HaroMemory 是一个用纯 Rust 编写的 AI Agent 长期记忆引擎与 [Model Context Protocol (MCP)](https://modelcontextprotocol.io) 服务器，面向本地及端侧 Agent（Claude Code、Cursor、Codex、OpenMinis、iOS/Android）。不同于依赖静态向量嵌入（在跨领域隐喻、时序状态演进与隐含语义上极易失真）的传统 RAG，HaroMemory 将**单文件 SQLite 三层结构化明文存储**、**严格尾追加的前缀 KV Cache 复用**与**返回数据量驱动的动态粒度路由**融为一体。

<p align="center">
  <img src="./docs/architecture.svg" alt="HaroMemory 架构图：无向量三层 SQLite + 尾追加前缀 KV Cache + 动态粒度路由" width="100%">
</p>

---

## 与主流 Agent 记忆框架对比

| 维度 | **HaroMemory (`haro-mem`)** | Mem0 | Zep / Graphiti | Letta (MemGPT) | 传统向量 RAG |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **向量库 / 图数据库依赖** | **无**（单文件 SQLite） | 向量库（+ 可选图库） | 图数据库（Neo4j / FalkorDB） | Postgres / SQLite + 向量 | 向量库 + Embedding 模型 |
| **Docker / 后台服务** | **无需**（单个原生二进制） | 通常需要 / 云端 | 需要 / 云端 | 需要（服务端常驻） | 通常需要 |
| **前缀 KV Cache 原生复用** | **是**（严格尾追加，峰值 95%） | 否 | 否 | 部分（上下文内） | 否 |
| **端侧 / 移动端体积** | **`886 KiB`** iOS arm64 动态库（gzip 后 `475 KiB`） | Python / 云端 API | 服务端部署 | Python 服务端 | 较重（推理运行时 + 索引） |
| **无服务器多端同步** | **支持**（iCloud / Syncthing Op-Log） | 云端 / 自托管 | 云端 / 自托管 | 服务端集中存储 | 需自行维护 |
| **MCP 分发方式** | **原生二进制 + GHCR + 官方 MCP Registry** | 支持 | 支持 | 支持 | 视实现而定 |

---

## MCP 快速上手（1 分钟接入）

开箱即用，支持 **Claude Code**、**Cursor**、**Codex**、**Windsurf**、**OpenMinis** 及所有 MCP stdio 客户端。

### 1. 安装 `haro-mcp` 与 `haro` CLI

**方式 A — 一键安装脚本（macOS & Linux，自动校验 SHA-256）：**

```bash
curl -fsSL https://raw.githubusercontent.com/harlliu/HaroMemory/main/install.sh | sh
```

**方式 B — Docker / GHCR（`linux/amd64` + `linux/arm64` 双架构，已上架官方 MCP Registry）：**

```bash
docker run -i --rm \
  -v ~/.haro:/data \
  -e HARO_BASE_URL="https://api.deepseek.com/v1" \
  -e HARO_API_KEY="your-api-key" \
  -e HARO_WRITER_MODEL="deepseek-chat" \
  ghcr.io/harlliu/haromemory:latest
```

**方式 C — Windows / 手动下载预编译包 / 源码编译：**
- 前往 [GitHub Releases](https://github.com/harlliu/HaroMemory/releases) 下载对应平台包（macOS arm64/x64、Linux glibc 与静态 `musl`、Windows x64、iOS XCFramework）。
- 或从源码编译：`cargo build --release -p haro-mem-mcp -p haro-mem-cli`

### 2. 配置模型接口（`~/.haro/config.json`）

兼容任何 OpenAI 协议接口（**DeepSeek**、**OpenAI**、**OpenRouter**，或本地 **Ollama** / **oMLX** / **vLLM**）：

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

*（Windows 路径为 `%USERPROFILE%\.haro\config.json`。优先级：CLI 参数 > JSON 配置文件 > `HARO_*` 环境变量 > 默认值。接入本地 Ollama/oMLX 时可省略 `api_key`。）*

### 3. 注册到你的 MCP 客户端

```json
{
  "mcpServers": {
    "haro-memory": {
      "command": "haro-mcp"
    }
  }
}
```

> **默认暴露 2 个自治核心 MCP 工具**：`haro_recall` 与 `haro_remember`（写入前自动召回相关旧记忆，自治完成事实拆分、画像合并 `MERGE`、冲突取代 `UPDATE` 与显式用户遗忘 `FORGET`/`REDACT`，调用方无需管理底层 `memory_id`）。
> **+4 个可选运维 MCP 工具**（通过 `--expose-admin-tools`、`HARO_EXPOSE_ADMIN_TOOLS=true` 或 `"expose_admin_tools": true` 开启）：`haro_list`、`haro_stats`、`haro_compact`、`haro_sync`。底层直写与维护命令（`remember-structured`、`update`、`forget`）继续在 `haro` CLI 与 Rust/UniFFI SDK 中保留。
> 可在 [Glama MCP 页面](https://glama.ai/mcp/servers/harlliu/HaroMemory) 在线测试工具，或在 [官方 MCP Registry](https://registry.modelcontextprotocol.io/v0.1/servers?search=haromemory) 检索 `io.github.harlliu/haromemory`。

<details>
<summary><strong>可选：零服务器多端同步（iCloud Drive / Syncthing / Dropbox）与高级参数</strong></summary>

在 `~/.haro/config.json` 中增加 `sync_dir`，即可启用无文件锁冲突的**单写者追加 Op-Log 同步**（`<sync_dir>/<device_id>/ops-XXXXXX.jsonl`）。远端记录严格追加到各端本地活跃尾部块，不破坏已封存块与 Prefix KV Cache。请确保每台设备的 `device_id` 唯一（或省略由数据库自动生成持久随机 ID）：

```json
{
  "sync_dir": "~/Library/Mobile Documents/com~apple~CloudDocs/HaroMemory/oplog",
  "device_id": "macbook-pro"
}
```

`config.json` 可选高级字段：`expose_admin_tools`（默认 `false`）、`enable_autonomous_forget`（默认 `true`）、`max_forget_per_call`（默认 `3`）、`profile_scan_policy`（`"auto"`[默认] | `"always_parallel"` | `"off"`）、`parallel_profile_scan`（远端 API 默认开启，本机回环服务默认关闭）、`profile_block_token_limit`（默认 `4096`）、`max_profile_blocks_per_recall`（默认 `3`）、`max_output_tokens`（默认 `16384`）、`expand_session_siblings`（默认 `true`）、`comparison_context_window`、`latency_token_budget`、`main_model_injection_budget`、`summary_block_token_limit`。

</details>

---

## 权威基准测试：LongMemEval-S (ICLR 2025) 与 LoCoMo (ACL 2024)

基于最终加固版 `v0.5.0` 同一二进制通过 `haro_eval`（`crates/haro-mem-bench/src/bin/haro_eval.rs`）统一实测：**零预热冷启动 KV Cache**、**零数据集先验提示词**、**单一无题型分支作答提示词**、与 **100% 未截断 BM25 (Top-5)** 同口径对照，全程 **`0` 写入错误 / `0` 召回错误**：

### 1. 统一版 LongMemEval-S（ICLR 2025 — 单次运行全 6 大官方类 × 10 + 10 题 `*_abs` 拒答 = 70 题）

| 系统 | Recall@5 (60) | Recall (All, 60) | **6 大官方类 (60)** | **拒答 Abstention (10)** | **统一总 QA (70)** | 平均注入上下文 | 平均会话数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 RAG (Top-5，未截断) | 50/60 (83.3%) | 50/60 (83.3%) | 47/60 (78.3%) | 10/10 (100.0%) | 57/70 (81.4%) | 15,394 tok | 5.00 |
| **HaroMemory `v0.5.0` (`deepseek-flash`)** | **57/60 (95.0%)** | **57/60 (95.0%)** | **55/60 (91.7%)** | **10/10 (100.0%)** | **65/70 (92.9%)** | **4,662 tok (-69.7%)** | **1.91** |

- **分题型准确率（`Haro v0.5.0` vs `BM25`）**：`knowledge-update` **10/10**（vs 8/10）、`single-session-assistant` **10/10**（vs 10/10）、`single-session-preference` **9/10**（vs 6/10）、`single-session-user` **9/10**（vs 10/10）、`temporal-reasoning` **9/10**（vs 9/10）、`multi-session` **8/10**（vs 4/10，**翻倍领先**）、`abstention` **10/10**（vs 10/10）。
- **效率与冷启动遥测**：`3,387` 个会话写入均耗 **`575 ms/session`**（提取 `16,004` 条记忆，`0` 错误）；**冷启动 Prefix KV Cache 命中率 `46.6%`**（`691,072 / 1,484,100`）；下游上下文瘦身 **3.3×**（`4,662` vs `15,394` tok）；召回均耗 `3,449.5 ms` / P95 `6,766 ms`（平均 `5.36` 次轻量 LLM 调用）。

### 2. 官方 LoCoMo（ACL 2024 — 全 10 段对话 / 310 题，排除 4 题无 gold 标注后召回分母 = 306）

| 系统与 QA 模型 | Recall@5 (306) | Recall (All, 306) | **端到端总 QA (310)** | Multi-hop (80) | Temporal (80) | Open-domain (70) | Single-hop (80) | 平均注入上下文 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 (Top-5) + `deepseek-flash` | 187/306 (61.1%) | 187/306 (61.1%) | 197/310 (63.5%) | 35/80 (43.8%) | 56/80 (70.0%) | 32/70 (45.7%) | 74/80 (92.5%) | 4,521 tok |
| **Haro `v0.5.0` + `deepseek-flash`** | **237/306 (77.5%)** | **258/306 (84.3%)** | **236/310 (76.1%)** | **62/80 (77.5%)** | **67/80 (83.8%)** | **36/70 (51.4%)** | 71/80 (88.8%) | **2,432 tok (-46.2%)** |
| BM25 (Top-5) + `Gemini Neon (High)` *(双盲 A/B)* | 187/306 (61.1%) | 187/306 (61.1%) | 220/310 (71.0%) | 36/80 (45.0%) | 60/80 (75.0%) | 51/70 (72.9%) | 73/80 (91.2%) | 4,521 tok |
| **Haro `v0.5.0` + `Gemini Neon (High)`** *(双盲 A/B)* | **237/306 (77.5%)** | **258/306 (84.3%)** | **266/310 (85.8%)** | **69/80 (86.2%)** | **70/80 (87.5%)** | **53/70 (75.7%)** | **74/80 (92.5%)** | **2,432 tok (-46.2%)** |

- **严格 Top-5 对比与前沿 QA 扩展性**：即便按严格 `Recall@5` 同口径对比，Haro 仍领先 BM25 **+16.4 个百分点**（`77.5%` vs `61.1%`），全命中召回达 **84.3%（+23.2 pp）** 且上下文缩减 **46.2%**（`2,432` vs `4,521` tok；平均会话 `5.77` vs `5.00`）。保持 Haro 底层记忆引擎运行在廉价 `deepseek-flash`，在同一份检索上下文上交由 **`Gemini Neon (High)`** 进行 A/B 随机洗牌双盲 QA 评测，总体准确率跃升至 **85.8%（266/310，领先 BM25 +14.8 pp）** 且**四大类全胜 BM25**（Multi-hop 高达 **86.2%**，领先 **+41.2 pp**）。
- **效率与冷启动遥测**：`272` 个会话写入均耗 **`692 ms/session`**（提取 `1,784` 条记忆，`0` 错误）；**冷启动 Prefix KV Cache 命中率 `43.1%`**（`1,992,960 / 4,628,668`）；召回均耗 `3,318.9 ms` / P95 `7,099 ms`（平均 `4.64` 次轻量 LLM 调用）。

<details>
<summary><strong>透明方法学披露与完整复现命令</strong></summary>

- **同行评审透明披露**：
  1. **分层抽样口径**：LongMemEval-S 单次统一运行 70/500 题（6 大官方类 × 10 + 10 题 `*_abs` 拒答）；LoCoMo 覆盖全部 10 段对话分层 310/1,540 题（每类 ≤ 8 题，所有系统同等拼入官方 `blip_caption`，召回率分母严格排除 4 题无 gold 标注 = `306`）。
  2. **评判模型口径**：`haro_eval` 内置组使用 `deepseek-flash`（非思考模式）执行作答与官方规则裁判；LoCoMo 前沿对照组在同一份导出的 `v0.5.0` 与 BM25 检索上下文上由 **`Gemini Neon (High)`** 执行 A/B 随机洗牌双盲作答与评判。
  3. **延迟与算力权衡**：相比 `0 ms` 词法 BM25，Haro 通过平均 `3.3–3.4 s` 的召回路由（`4.6–5.4` 次小模型调用、冷启动 `43–47%` KV Cache 命中）换取下游上下文缩减 `46–70%` 及端到端准确率 `+11.5 ~ +14.8 pp` 的提升。
  4. **不做跨论文不公平对比**：主表仅列出在同一评测框架、同一子集与同一裁判下实测的基线结果，不与不同模型/子集/裁判的第三方论文数据做跨口径对比。

```bash
# 下载官方数据集（Hugging Face / 官方上游）
# LongMemEval-S: https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned
# LoCoMo:        https://github.com/snap-research/locomo (data/locomo10.json)
# 可选 ModelScope 国内镜像加速：
#   uvx --from modelscope-hub modelscope download --dataset evalscope/locomo --local_dir ./data/locomo
#   uvx --from modelscope-hub modelscope download --dataset evalscope/longmemeval-cleaned --include 'longmemeval_s_cleaned.json' --local_dir ./data/longmemeval

# 复现统一版 LongMemEval-S 70 题（6 类 × 10 + 10 拒答）
HARO_API_KEY="your-api-key" cargo run --release -p haro-mem-bench --bin haro_eval -- \
  --base-url https://api.example.com/v1 --model deepseek-flash --judge-model deepseek-flash --concurrency 8 \
  longmemeval --file data/longmemeval/longmemeval_s_cleaned.json --per-category 10 --abstention 10

# 复现官方 LoCoMo 310 题（全 10 段对话，并导出检索上下文供跨模型 QA 对比）
HARO_API_KEY="your-api-key" cargo run --release -p haro-mem-bench --bin haro_eval -- \
  --base-url https://api.example.com/v1 --model deepseek-flash --judge-model deepseek-flash --concurrency 8 \
  locomo --file data/locomo/locomo10.json --convs 10 --per-category 8 --save-contexts locomo310_contexts.json
```

</details>

---

## 为什么选择 HaroMemory？

| 传统 Agent 记忆 / RAG 痛点 | HaroMemory 的解法 |
| :--- | :--- |
| 向量嵌入容易漏掉隐喻、隐含任务状态与冷门专业词 | **无向量语义路由**：用轻量模型直接扫描全局关键词池，按语义精准唤醒相关关键词 |
| 每次重算上万条关键词/摘要的 Prefill 太慢 | **严格尾追加前缀 KV Cache**：固定 Token 边界隔离前缀（`system`）+ 动态查询后缀（`user`），仅在新增关键词时追加到末尾 |
| 固定“索引 → 摘要 → 原文”流水线在候选很少时徒增延迟 | **返回大小驱动的动态粒度路由**：`S_detail <= T_th` 直接原文比对（单轮零损耗）；`S_detail > T_th` 自动降级走摘要初筛 |
| 关键词漏召回或误召回时静默失败 | **封块只读摘要兜底**：历史摘要块达到容量即只读封块（KV 永久不变、零写放大），按近期滑窗命中率降序扫描并配合 LSM 墓碑实时过滤 |
| 难以同时部署到 iPhone / Android / Mac 端侧 | **纯 Rust 内核 + 可选内置 SQLite + UniFFI 依赖倒置**：iOS arm64 仅 **`886 KiB`**（gzip 后 `475 KiB`），零 HTTP/TLS/Tokio 依赖 |

---

## 工作区模块说明

- **`crates/haro-mem-core`**：**100% 纯离线、运行时无关、零 HTTP/TLS** Rust 记忆内核（仅依赖可选内置的 `rusqlite`、`serde`/`serde_json`、`thiserror`、`async-trait`——零 `chrono`、零 `tokio`），完整实现尾追加前缀构建、回忆感知原子写入 `remember()`（含 `turn_indices` 原文溯源与时间戳安全 LSM 冲突消解）、零 LLM `remember_structured()`、两阶段原子事务 `update()`、动态粒度路由、按命中率降序的封块摘要兜底、1 跳多跳补召回、零 LLM 同会话邻近记忆扩展、可选单写者 Op-Log 多端同步（`sync_dir`），以及纯依赖倒置接口 `LlmBackend`。
- **`crates/haro-mem-mcp`**：HTTP 传输层（`OpenAiCompatBackend`，内置 429/5xx 指数退避重试、原生 DeepSeek 与 vLLM/oMLX 思考模式开关、禁重定向/4 MiB 响应上限加固及多引擎 `cached_tokens` 统计）+ 标准 **MCP stdio 服务器**（`haro-mcp`），默认暴露 2 个自治核心工具（`haro_recall`、`haro_remember`），可通过 `--expose-admin-tools` 开启 4 个运维工具（`haro_list`、`haro_stats`、`haro_compact`、`haro_sync`）。
- **`crates/haro-mem-ffi`**：**零 HTTP/TLS/Tokio** UniFFI 移动端 SDK（链接系统 `libsqlite3` 时 iOS arm64 剥离符号仅 **`886 KiB`**，gzip 压缩后 **`475 KiB`**；亦支持 `bundled-sqlite` 内置模式），基于 `futures-executor` 与**依赖倒置回调接口 `FfiLlmBackend`**，供 **Swift（macOS/iOS）**、**Kotlin（Android）** 与 **Python** 宿主应用直接集成。
- **`crates/haro-mem-cli`**：开箱即用的 `haro` 命令行工具（`remember`、`remember-structured`、`recall`、`update`、`forget`、`compact`、`stats`、`sync`、`export-feedback`）。
- **`crates/haro-mem-bench`**：官方 LoCoMo / LongMemEval-S 及对比 **BM25 词法 RAG** / **稠密向量 RAG** / **朴素无缓存 LLM 扫描** 的全套评测套件。

<details>
<summary><strong>CLI 与本地开发常用命令</strong></summary>

```bash
# 1. 运行全部确定性稳定与容错单测（无需 GPU 或 API Key）
cargo test --workspace

# 2. 通过统一 `remember` 接口写入单条文本或多轮会话
export HARO_BASE_URL="https://api.example.com/v1"   # 或 http://127.0.0.1:8000/v1
export HARO_API_KEY="your-api-key"                  # 本地服务可省略
export HARO_WRITER_MODEL="your-model-id"
export HARO_COMPARE_MODEL="your-model-id"

haro remember \
  "Resolved PostgreSQL connection pool exhaustion in Order Service by deploying PgBouncer in transaction pooling mode with default_pool_size=60."

# 2b. 通过 stdin 或 --file 写入多轮对话 JSON
echo '[{"role":"user","content":"我毕业于工商管理专业，最近领养了一只叫 Milo 的金毛。"}]' | \
  haro remember --session-time "2026-12-17 16:00" --source-id "session_42" --max-memories 8

# 2c. 零 LLM 延迟直写结构化三层记忆（约 1 ms，支持 --kind episodic|profile 与 --subject）
haro remember-structured \
  --kind profile --subject user \
  --detail "User prefers concise safe Rust with zero unsafe and SQLite WAL mode." \
  --summary "Prefers safe concise Rust and SQLite WAL." \
  --keywords "Rust,SQLite,WAL,preferences"

# 3. 召回相关记忆并查看 KV Cache 命中率
haro recall "高峰期数据库连接池耗尽是怎么解决的？"

# 4. 手动执行多端双向 Op-Log 同步（需配置 sync_dir）
haro sync
```

</details>

---

## 移动端跨平台绑定（iOS Swift / Android Kotlin）

`crates/haro-mem-ffi` **零 HTTP / 零 TLS / 零 Tokio 依赖**，通过 Cargo feature 与内置 `[profile.mobile]` 档位自由控制 SQLite 链接方式与体积：

- **iOS arm64 链接系统 SQLite（`--profile mobile --no-default-features`）**：**`886 KiB`** 剥离符号 Mach-O 动态库（IPA gzip 压缩增量约 **`475 KiB`**），仅链接 `/usr/lib/libsqlite3.dylib` 与 `/usr/lib/libSystem.B.dylib`；
- **预编译 XCFramework**：直接从 [GitHub Releases](https://github.com/harlliu/HaroMemory/releases) 下载 `HaroMemoryFFI-<tag>.xcframework.zip`（含 `aarch64-apple-ios` + `aarch64-apple-ios-sim` 双架构与 `haro_mem_ffi.swift` 绑定）；
- **Android（Kotlin）**：通过 `cargo-ndk` 编译 `arm64-v8a`，并用 `llama.cpp` Vulkan、Android AICore 或 `OkHttp` 实现 `FfiLlmBackend`。

<details>
<summary><strong>Swift 宿主接入示例与移动端编译命令</strong></summary>

```bash
# 安装 iOS 编译目标（一次性）
rustup target add aarch64-apple-ios

# 复现 886 KiB 剥离符号 iOS arm64 动态库（链接系统 libsqlite3）
cargo rustc --profile mobile --target aarch64-apple-ios \
  -p haro-mem-ffi --no-default-features --lib --crate-type=cdylib -- -C link-arg=-lsqlite3

# 或编译静态库 (.a) 供 XCFramework / Xcode 集成
cargo build --profile mobile --target aarch64-apple-ios \
  -p haro-mem-ffi --no-default-features
```

```swift
// Swift (iOS / macOS) 上层宿主实现 —— 自由接入 MLX Swift、llama.cpp Metal 或 URLSession
final class LocalMlxBackend: FfiLlmBackend {
    func modelId() -> String { "local-mlx-model" }
    func complete(request: FfiCompletionRequest) throws -> FfiCompletionResponse {
        // 在端侧执行推理（对 request.systemPrefix 复用 Prefix KV Cache）
        return FfiCompletionResponse(
            text: generatedText,
            promptTokens: promptTokens,
            cachedTokens: cachedTokens,
            completionTokens: completionTokens,
            latencyMs: latencyMs
        )
    }
    func prefetchPrefix(cacheKey: String, prefixText: String) {
        // 可选：异步预热历史封块摘要的 KV Cache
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

## 开源协议与专利声明

HaroMemory（`haro-mem`）采用 **Apache License, Version 2.0**（[LICENSE](./LICENSE)）开源，适合端侧应用、本地 Agent 与企业级基础设施无障碍集成。

关于 **中国发明专利申请（申请号：`2026120425789`）** 的版权归属、专利许可授予及反报复条款（Apache-2.0 第 3 条），请参阅 [NOTICE.md](./NOTICE.md)。
