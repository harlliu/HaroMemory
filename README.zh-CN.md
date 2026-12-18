# HaroMemory (`haro-mem`)

**面向端侧 AI Agent（Mac、iOS、Android）的无向量、前缀 KV Cache 原生分层记忆引擎**

[![CI](https://github.com/harlliu/HaroMemory/actions/workflows/ci.yml/badge.svg)](https://github.com/harlliu/HaroMemory/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/harlliu/HaroMemory)](https://github.com/harlliu/HaroMemory/releases)
[![Glama MCP Server](https://glama.ai/mcp/servers/harlliu/HaroMemory/badges/score.svg)](https://glama.ai/mcp/servers/harlliu/HaroMemory)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Patent Pending](https://img.shields.io/badge/Patent-CN2026120425789-green.svg)](./NOTICE.md)
[![Rust](https://img.shields.io/badge/Rust-Core_%2B_UniFFI-orange.svg)](#架构设计)

[English](./README.md) | **简体中文**

> **零向量数据库 · 零 Embedding 模型 · 单文件 SQLite · iOS arm64 仅 `529 KB` · 前缀 KV Cache 原生架构**

HaroMemory 是一个用纯 Rust 编写的 AI Agent 长期记忆引擎。不同于依赖静态向量嵌入（在跨领域隐喻、复杂任务状态与隐含语义上极易失真）的传统 RAG，HaroMemory 将**三层结构化明文存储**、**严格尾追加的前缀 KV Cache 复用**与**返回数据量驱动的动态粒度路由**融为一体。

---

## 权威基准测试：LongMemEval-S (ICLR 2025) 与 LoCoMo (ACL 2024)

使用内置评测器 `haro_eval`（`crates/haro-mem-bench/src/bin/haro_eval.rs`），直接在官方 **LongMemEval-S**（`evalscope/longmemeval-cleaned`）与 **LoCoMo**（`evalscope/locomo`）数据集上，与 **BM25 (Top-5)** 和 **稠密向量 RAG（`BAAI/bge-small-en-v1.5`, Top-5）** 同台对比：

### 1. 官方 LongMemEval-S（ICLR 2025 — 覆盖全部 6 大官方题型共 60 道分层题，DeepSeek Flash）

- **测试配置**：60 道分层抽样题（6 类 × 10 题，每题约 48 个长会话、约 50 KB 原始对话文本）。为确保 100% 公平对比，**BM25** 与 **稠密向量 RAG（`BAAI/bge-small-en-v1.5`，不限数量重叠多切片索引）** 均获得 **100% 未截断完整原始会话**与不限长度作答上下文（`--answer-ctx-chars 0`）。HaroMemory v0.3 启用回忆感知原子写入 `remember()` + `turn_indices` 原文无损溯源 + 时间戳安全 LSM 冲突消解（`ADD/UPDATE/SKIP`）+ 1 跳多跳补召回 + 零 LLM 同会话邻近记忆扩展（记忆引擎关闭思考保速）。三路系统共享同一 `deepseek-flash`（`--judge-thinking`）及 LongMemEval 官方分题型裁判标准。

| 系统 | 证据会话召回率 | **端到端总 QA (60题)** | `knowledge-update` | `single-session-assistant` | `temporal-reasoning` | `single-session-user` | `single-session-preference` | `multi-session` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 RAG (Top-5，未截断全会话) | 50/60 (83.3%) | 47/60 (78.3%) | 9/10 | **10/10** | 9/10 | **9/10** | 8/10 | 2/10 |
| 稠密向量 RAG (`bge-small-en-v1.5`, 多切片 Top-5) | 50/60 (83.3%) | 49/60 (81.7%) | **10/10** | **10/10** | 7/10 | 8/10 | **9/10** | 5/10 |
| **HaroMemory v0.3 (`haro-mem`)** | **55/60 (91.7%)** | **52/60 (86.7%)** | **10/10 (100%)** | **10/10 (100%)** | **10/10 (100%)** | **9/10 (90%)** | 7/10 | **6/10 (60%)** |

> **核心亮点**：
> - 即便 BM25 与多切片稠密向量 RAG 拿到 **100% 未截断完整原始会话**，仅靠轻量 Flash 模型与**零向量库**的 HaroMemory v0.3 仍取得 **91.7% 证据会话召回率（55/60，领先两路基线 +8.4 个百分点）** 与 **86.7% 端到端 QA 准确率（52/60，领先 BM25 +8.4 个百分点、领先稠密向量 RAG +5.0 个百分点）**；
> - 同时在**三类**官方题型拿到 **100%（10/10）满分**——**`knowledge-update`**（时间戳安全 LSM 冲突消解）、**`single-session-assistant`**（`turn_indices` 无损溯源）与 **`temporal-reasoning`**（领先稠密向量 RAG **+30 个百分点**）；在 **`single-session-user`** 上达 **90%（9/10）**，在最难的 **`multi-session`** 跨会话聚合上达 **60%（6/10，BM25 的 3 倍并超越稠密向量 RAG）**；
> - 即使在每题独立空库单次查询的极端场景下，二跳多跳召回仍自动复用首跳关键词池前缀 KV，命中 **163,456 / 703,017 Cached Prompt Token（23.3%）**。

### 2. 官方 LoCoMo（ACL 2024 — 全部 10 段对话 / 310 道分层题，DeepSeek Flash）

| 系统 | 证据会话召回率 (全命中) | **端到端总 QA (310题)** | Multi-hop (Cat 1) | Temporal (Cat 2) | Open-domain (Cat 3) | Single-hop (Cat 4) | Prefix KV Cache 命中 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 RAG (Top-5，未截断全会话) | 188/310 (60.6%) | 167/310 (53.9%) | 25/80 (31.2%) | 55/80 (68.8%) | 21/70 (30.0%) | **66/80 (82.5%)** | N/A |
| 稠密向量 RAG (`bge-small-en-v1.5`, 多切片 Top-5) | 164/310 (52.9%) | 167/310 (53.9%) | 32/80 (40.0%) | 45/80 (56.2%) | **28/70 (40.0%)** | 62/80 (77.5%) | N/A |
| **HaroMemory v0.3 (`haro-mem`)** | **251/310 (81.0%)** | **204/310 (65.8%)** | **54/80 (67.5%)** | **63/80 (78.8%)** | 25/70 (35.7%) | 62/80 (77.5%) | **26.6% 云端** *(132 万命中，峰值 95%)* |

> 在全部 10 段官方 LoCoMo 对话上（BM25 与不限数量多切片稠密向量 RAG 均获得 100% 未截断完整原始会话），HaroMemory v0.3 实现 **81.0% 证据会话召回率**（领先向量 RAG **+28.1 个百分点**、领先 BM25 **+20.4 个百分点**）与 **65.8% 端到端 QA 准确率**（同时领先 BM25 与向量 RAG **+11.9 个百分点**），其中 **Multi-hop 多跳达 67.5%（BM25 的 2.16 倍、领先向量 RAG +27.5 个百分点）**、**Temporal 达 78.8%（领先 BM25 +10.0 个百分点、领先向量 RAG +22.6 个百分点）**、**Single-hop 达 77.5%**，云端累计命中 **1,317,885 / 4,954,272 Cached Prompt Token**（单题最高达 **95%**）。

### 复现官方基准

```bash
# 下载官方数据集（Hugging Face / 官方上游）
# LongMemEval-S: https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned
# LoCoMo:        https://github.com/snap-research/locomo (data/locomo10.json)
# 可选 ModelScope 国内镜像加速：
#   uvx --from modelscope-hub modelscope download --dataset evalscope/locomo --local_dir ./data/locomo
#   uvx --from modelscope-hub modelscope download --dataset evalscope/longmemeval-cleaned --include 'longmemeval_s_cleaned.json' --local_dir ./data/longmemeval

# 可选：启动本地向量服务作为稠密向量 RAG 对照基线
uv run --with sentence-transformers --with fastapi --with uvicorn \
  python3 scripts/embed_server.py --model BAAI/bge-small-en-v1.5 --port 8098

# 运行 LongMemEval-S 评测（6 类 × 10 题 = 60 题）
HARO_API_KEY="your-api-key" cargo run --release -p haro-mem-bench --bin haro_eval -- \
  --base-url https://api.example.com/v1 --model deepseek-flash --judge-thinking \
  --embed-url http://127.0.0.1:8098/v1 --embed-model BAAI/bge-small-en-v1.5 --concurrency 16 \
  longmemeval --file data/longmemeval/longmemeval_s_cleaned.json --per-category 10

# 运行 LoCoMo 评测（全 10 段对话 = 310 题）
HARO_API_KEY="your-api-key" cargo run --release -p haro-mem-bench --bin haro_eval -- \
  --base-url https://api.example.com/v1 --model deepseek-flash --judge-thinking \
  --embed-url http://127.0.0.1:8098/v1 --embed-model BAAI/bge-small-en-v1.5 --concurrency 16 \
  locomo --file data/locomo/locomo10.json --convs 10 --per-category 8
```

---

## 为什么选择 HaroMemory？

| 传统 Agent 记忆 / RAG 痛点 | HaroMemory 的解法 |
| :--- | :--- |
| 向量嵌入容易漏掉隐喻、隐含任务状态与冷门专业词 | **无向量语义路由**：用长上下文小模型直接扫描全局关键词池，按语义精准唤醒相关关键词 |
| 每次重算上万条关键词/摘要的 Prefill 太慢 | **严格尾追加前缀 KV Cache**：固定 Token 边界隔离前缀（`system`）+ 动态查询后缀（`user`），仅在新增关键词时追加到末尾 |
| 固定“索引 → 摘要 → 原文”流水线在候选很少时徒增延迟 | **返回大小驱动的动态粒度路由**：`S_detail <= T_th` 直接原文比对（单轮零损耗）；`S_detail > T_th` 自动降级走摘要初筛 |
| 关键词漏召回或误召回时静默失败 | **封块只读摘要兜底**：历史摘要块达到容量即只读封块（KV 永久不变、零写放大），按近期滑窗命中率降序扫描并配合 LSM 墓碑实时过滤 |
| 难以同时部署到 iPhone / Android / Mac 端侧 | **纯 Rust 内核 + 可选内置 SQLite + UniFFI 依赖倒置**：iOS arm64 仅 **`529 KB`**，零 HTTP/TLS/Tokio 依赖 |

---

## 架构设计

```text
写入路径 (remember / remember_structured / update / forget):
  多轮对话 / 文本 ─► 回忆感知原子拆解 (详细事实 + 无损 turn_indices 原文 + 摘要 + 关键词)
                      ├─► 批量冲突消解 (时间戳安全 ADD / UPDATE→LSM 墓碑 / SKIP)
                      ├─► 详细内容层 (SQLite，挂接原始无损对话轮次)
                      ├─► 摘要层 ──► 追加至尾部活跃块 Bk (满 C_block 自动只读封块)
                      └─► 关键词层 ─► 新增关键词严格追加至前缀末尾 (增量 Prefill!)
                                      修改/删除仅打 LSM 墓碑 (零历史封块失效)

读取路径 (recall):
  [第一固定前缀: 全局关键词池 (KV Cache 命中!)] + [动态后缀: 查询文本]
        │
        ▼ (独立比对小模型 或 主模型)
  选出相关关键词 ──► SQLite 倒排索引精确检索
        │
        ├─► S_detail <= T_th ──► 分支 1: 详细内容直接比对 (极速、零细节损失)
        ├─► S_detail >  T_th ──► 分支 2/3: 摘要初筛 ──► 摘要已够用? 直接返回 : 拉取原文二次精筛
        │
        └─► 0 关键词 / 0 命中 / 误召回驳回:
              ▼
        分块封块摘要遍历兜底:
          按近期滑窗命中率 H(Bi) 降序调度各只读摘要块
          逐块执行: [第二固定前缀: 摘要分块 Bi (KV Cache 命中!)] + [查询文本]
          双模式: FullRecall (热块优先 + 冷块异步预取 + 超时熔断) | BudgetEarlyStop
          经 SQLite 墓碑过滤脏数据
        │
        ▼ 可选 1 跳多跳完备性复核 (直接复用已缓存的关键词池前缀 KV!)
  去重合并并按主模型预算注入上下文
```

---

## 工作区模块说明

- **`crates/haro-mem-core`**：**100% 纯离线、运行时无关、零 HTTP/TLS** Rust 记忆内核（仅依赖可选内置的 `rusqlite`、`serde`/`serde_json`、`thiserror`、`async-trait`——零 `chrono`、零 `tokio`），完整实现尾追加前缀构建、回忆感知原子写入 `remember()`（含 `turn_indices` 原文溯源与时间戳安全 LSM 冲突消解）、零 LLM `remember_structured()`、两阶段原子事务 `update()`、动态粒度路由、按命中率降序的封块摘要兜底、1 跳多跳补召回、零 LLM 同会话邻近记忆扩展、可选单写者 Op-Log 多端同步（`sync_dir`），以及纯依赖倒置接口 `LlmBackend`。
- **`crates/haro-mem-mcp`**：HTTP 传输层（`OpenAiCompatBackend`，内置 429/5xx 指数退避重试、原生 DeepSeek 与 vLLM/oMLX 思考模式开关及多引擎 `cached_tokens` 统计）+ 标准 **MCP stdio 服务器**（`haro-mcp`），内置主动记忆 `initialize.instructions` 与标准 MCP annotations，支持 `--config <file.json>` 与默认 `~/.haro/config.json`，暴露 7 个记忆工具（`haro_remember`、`haro_remember_structured`、`haro_recall`、`haro_update`、`haro_forget`、`haro_stats`、`haro_compact`）。
- **`crates/haro-mem-ffi`**：**零 HTTP/TLS/Tokio** UniFFI 移动端 SDK（链接系统 `libsqlite3` 时 iOS arm64 仅 **`529 KB`**，压缩后 **`263 KB`**；内置 SQLite 为 `2.8 MB`），基于 `futures-executor` 与**依赖倒置回调接口 `FfiLlmBackend`**，让 **Swift（macOS/iOS）**、**Kotlin（Android）** 与 **Python** 宿主应用直接接入自有本地 MLX / `llama.cpp` / Apple Foundation Models / `URLSession` / `OkHttp` 后端。
- **`crates/haro-mem-cli`**：开箱即用的 `haro` 命令行工具（`remember`、`remember-structured`、`recall`、`update`、`forget`、`compact`、`stats`、`sync`、`export-feedback`）。
- **`crates/haro-mem-bench`**：官方 LoCoMo / LongMemEval-S 及对比 **BM25 词法 RAG** / **稠密向量 RAG** / **朴素无缓存 LLM 扫描** 的全套评测套件。

---

## 快速开始

```bash
# 1. 运行全部 54 项确定性稳定与容错单测（无需 GPU 或 API Key）
cargo test --workspace

# 2. 通过统一 `remember` 接口写入单条文本或多轮会话（自动读取 ~/.haro/config.json 或 HARO_* 环境变量）
export HARO_BASE_URL="https://api.example.com/v1"   # 或 http://127.0.0.1:8000/v1
export HARO_API_KEY="your-api-key"                  # 本地服务可省略
export HARO_WRITER_MODEL="your-model-id"
export HARO_COMPARE_MODEL="your-model-id"

cargo run -p haro-mem-cli -- remember \
  "Resolved PostgreSQL connection pool exhaustion in Order Service by deploying PgBouncer in transaction pooling mode with default_pool_size=60."

# 2b. 通过 stdin 或 --file 写入多轮对话 JSON
echo '[{"role":"user","content":"我毕业于工商管理专业，最近领养了一只叫 Milo 的金毛。"}]' | \
  cargo run -p haro-mem-cli -- remember \
    --session-time "2026-12-17 16:00" \
    --source-id "session_42" \
    --max-memories 8

# 2c. 零 LLM 延迟直写结构化三层记忆
cargo run -p haro-mem-cli -- remember-structured \
  --detail "PgBouncer transaction pooling fixed Postgres pool exhaustion." \
  --summary "Fixed Postgres pool exhaustion with PgBouncer." \
  --keywords "PostgreSQL,PgBouncer,pooling"

# 3. 召回相关记忆并查看 KV Cache 命中率
cargo run -p haro-mem-cli -- recall "高峰期数据库连接池耗尽是怎么解决的？"
```

---

## MCP 服务器（`haro-mcp`）—— 接入 Claude Code / Cursor / Agent

**方式 A — 直接下载预编译二进制（推荐，无需安装 Rust）：**

前往 [GitHub Releases](https://github.com/harlliu/HaroMemory/releases) 下载对应平台的预编译包（内含 `haro-mcp`、`haro` CLI 及 `.sha256` 校验文件），支持 **macOS Apple Silicon（`aarch64-apple-darwin`）**、**macOS Intel（`x86_64-apple-darwin`）**、**Linux（`x86_64` / `aarch64`，含 Alpine/容器可用的静态 `musl` 版本）** 与 **Windows（`x86_64-pc-windows-msvc`）**：

```bash
# 示例：macOS Apple Silicon（Intel Mac 或 Linux 替换为对应平台包名即可）
curl -fLO https://github.com/harlliu/HaroMemory/releases/download/v0.3.1/haro-mcp-v0.3.1-aarch64-apple-darwin.tar.gz
tar -xzf haro-mcp-v0.3.1-aarch64-apple-darwin.tar.gz
rm -f /opt/homebrew/bin/haro-mcp && install -m 755 haro-mcp-v0.3.1-aarch64-apple-darwin/haro-mcp /opt/homebrew/bin/haro-mcp
```

**方式 B — 从源码编译：**

```bash
cargo build --release -p haro-mem-mcp
# 产物路径: ./target/release/haro-mcp (Windows: .\target\release\haro-mcp.exe)
```

`haro-mcp` 与 `haro` CLI 启动时均自动读取默认配置文件 **`~/.haro/config.json`**（跨平台兼容：macOS/Linux 为 `$HOME/.haro/config.json`，Windows 为 `%USERPROFILE%\.haro\config.json`；也可通过 `--config <file.json>` 或 `HARO_CONFIG` 指定），配置文件中缺失的字段才回退读取 `HARO_*` 环境变量（**优先级：CLI 参数 > JSON 配置文件 > `HARO_*` 环境变量 > 内置默认值**）。

创建 `~/.haro/config.json`（Windows 为 `%USERPROFILE%\.haro\config.json`）：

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

`config.json` 可选高级字段：`max_output_tokens`（默认 `16384`）、`expand_session_siblings`（默认 `true`）、`comparison_context_window`、`latency_token_budget`、`main_model_injection_budget`、`summary_block_token_limit`。

> **可选多端同步（`sync_dir`）**：默认关闭。配置 `sync_dir`（如 iCloud Drive、Syncthing、Dropbox 或 WebDAV 目录）后，将启用零服务器、无文件冲突的**单写者追加 Op-Log 同步**（`<sync_dir>/<device_id>/ops-XXXXXX.jsonl`）；远端记录严格追加到本机 Active 尾部块，不破坏各端已封存块与 Prefix KV Cache。请确保每台设备的 `device_id` **唯一**，或直接省略该字段以由本机数据库自动生成持久随机 ID：
>
> ```json
> {
>   "sync_dir": "/path/to/shared-folder/haro-oplog",
>   "device_id": "my-device-1"
> }
> ```

在 Claude Code / Cursor 的 MCP 配置中注册（零多余参数，或传入 `--config`）：

```json
{
  "mcpServers": {
    "haro-memory": {
      "command": "/path/to/haro-mem/target/release/haro-mcp"
    }
  }
}
```

对外暴露 7 个 MCP 工具：`haro_remember`、`haro_remember_structured`、`haro_recall`、`haro_update`、`haro_forget`、`haro_stats`、`haro_compact`。

也可以在 [Glama MCP Server 页面](https://glama.ai/mcp/servers/harlliu/HaroMemory) 浏览 `haro-mcp` 的工具列表与评分，并通过 [MCP Inspector](https://glama.ai/mcp/inspector) 在线测试。

---

## 移动端跨平台绑定（iOS Swift / Android Kotlin — 依赖倒置）

`crates/haro-mem-ffi` **零 HTTP / 零 TLS / 零 Tokio 依赖**，通过 Cargo feature 与内置 `[profile.mobile]` 档位自由控制 SQLite 链接方式与体积：

- **iOS arm64 链接系统 SQLite（`--profile mobile --no-default-features`）**：**`529 KB`** Mach-O 动态库（IPA 压缩增量约 **`263 KB`**），仅链接 `/usr/lib/libsqlite3.dylib` 与 `/usr/lib/libSystem.B.dylib`；
- **内置 SQLite（默认 `bundled-sqlite` feature）**：`2.8 MB` 动态库，开箱即用。

不在移动端塞入 HTTP 客户端或隐藏 Rust 线程池：内核通过 `futures-executor` 直接在调用方线程上运行，并导出 UniFFI **依赖倒置回调接口（`FfiLlmBackend`）** 供宿主应用实现：

```bash
# 安装 iOS 编译目标（一次性）
rustup target add aarch64-apple-ios

# 复现 529 KB iOS arm64 动态库（链接系统 libsqlite3）
cargo rustc --profile mobile --target aarch64-apple-ios \
  -p haro-mem-ffi --no-default-features --lib --crate-type=cdylib -- -C link-arg=-lsqlite3

# 或编译静态库 (.a) 供 XCFramework / Xcode 集成
cargo build --profile mobile --target aarch64-apple-ios \
  -p haro-mem-ffi --no-default-features

# 或开启内置 SQLite 编译
cargo build --profile mobile --target aarch64-apple-ios -p haro-mem-ffi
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

- **iOS / macOS（Swift）**：可直接从 [GitHub Releases](https://github.com/harlliu/HaroMemory/releases) 下载预编译 `HaroMemoryFFI-<tag>.xcframework.zip`（含 `aarch64-apple-ios` + `aarch64-apple-ios-sim` 双架构与 `haro_mem_ffi.swift` 绑定），或通过 `cargo run -p haro-mem-ffi --features bindgen-cli --bin uniffi-bindgen` 自行生成。
- **Android（Kotlin）**：通过 `cargo-ndk` 编译 `arm64-v8a`，并用 `llama.cpp` Vulkan、Android AICore 或 `OkHttp` 实现 `FfiLlmBackend`。

---

## 开源协议与专利声明

HaroMemory（`haro-mem`）采用 **Apache License, Version 2.0**（[LICENSE](./LICENSE)）开源，适合端侧应用、本地 Agent 与企业级基础设施无障碍集成。

关于 **中国发明专利申请（申请号：`2026120425789`）** 的版权归属、专利许可授予及反报复条款（Apache-2.0 第 3 条），请参阅 [NOTICE.md](./NOTICE.md)。
