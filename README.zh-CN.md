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

HaroMemory 是一个 Rust 原生的 AI Agent 长期记忆引擎与 [Model Context Protocol (MCP)](https://modelcontextprotocol.io) 服务器，面向本地及端侧 Agent（Claude Code、Cursor、Codex、OpenMinis、iOS/Android）。不同于依赖静态向量嵌入（在跨领域隐喻、时序状态演进与隐含语义上极易失真）的传统 RAG，HaroMemory 将**单文件 SQLite 三层结构化明文存储**、**严格尾追加的前缀 KV Cache 复用**与**返回数据量驱动的动态粒度路由**融为一体。

<p align="center">
  <img src="./docs/architecture.svg" alt="HaroMemory 架构图：无向量三层 SQLite + 尾追加前缀 KV Cache + 动态粒度路由" width="100%">
</p>

---

## 与主流 Agent 记忆框架对比

| 维度 | **HaroMemory (`haro-mem`)** | Mem0 | Zep / Graphiti | Letta (MemGPT) | 传统向量 RAG |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **向量库 / 图数据库依赖** | **无**（单文件 SQLite） | 向量库（+ 可选图库） | 图数据库（Neo4j / FalkorDB） | Postgres / SQLite + 向量 | 向量库 + Embedding 模型 |
| **Docker / 后台服务** | **无需**（单个原生二进制） | 通常需要 / 云端 | 需要 / 云端 | 需要（服务端常驻） | 通常需要 |
| **前缀 KV Cache 原生复用** | **是**（严格尾追加，本地稳态最高 `99.8%` 命中 / `84.04×` TTFT 加速） | 否 | 否 | 部分（上下文内） | 否 |
| **端侧 / 移动端体积** | **`886 KiB`** iOS arm64 UniFFI 动态库（gzip 后 `475 KiB`） | Python / 云端 API | 服务端部署 | Python 服务端 | 较重（推理运行时 + 索引） |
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

`config.json` 可选高级字段：`expose_admin_tools`（默认 `false`）、`enable_write_semantic_recall`（默认 `true`）、`max_forget_per_call`（默认 `3`，设为 `0` 关闭自治遗忘）、`profile_scan_policy`（`"auto"`[默认] | `"always_parallel"` | `"off"`）、`parallel_profile_scan`（远端 API 默认开启，本机回环服务默认关闭）、`profile_block_token_limit`（默认 `4096`）、`max_profile_blocks_per_recall`（默认 `3`）、`max_output_tokens`（默认 `16384`）、`expand_session_siblings`（默认 `true`）、`comparison_context_window`、`latency_token_budget`、`main_model_injection_budget`、`summary_block_token_limit`。

</details>

---

## 权威基准测试：全量 LoCoMo（1,540 题）、全量 LongMemEval-S（500 题）与真机扩展性

全部实验均基于未修改的 `v0.5.0` `haro-mem-core` 内核实测：**零预热冷启动云端 KV Cache**、**零数据集先验提示词**、**单一无题型分支作答提示词**（`--answer-ctx-chars 0`）、**100% 未截断**检索基线，全程 **`0` 写入错误 / `0` 召回错误**。云端评测统一采用 `deepseek-flash`（`DeepSeek-V4.1-Flash-1214`，128K 窗口，路由/作答/裁判 `T=0.0`，提取 `T=0.1`）与 `BAAI/bge-m3` 嵌入；跨模型三盲 QA 与独立裁判审计采用 `Gemini Neon (High)`。

### 1. 全量官方 LoCoMo（ACL 2024 — 全 10 段对话，1,540 道 Cat 1–4 题，召回分母 `1,536`）

| 系统（`deepseek-flash`） | Recall@5 (1,536) | Recall (All) | **总 QA (1,540)** | Multi-hop (282) | Temporal (321) | Open-dom. (96) | Single-hop (841) | 平均上下文 | 平均会话 | 写入/会话 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Mem0 v2.2.1（`bge-m3`, Top-10） | — | — | 55.6% (856) | 34.4% | 56.1% | 31.3% | 65.3% | **466 tok** | — | 16,036 ms |
| Dense RAG（`bge-m3`, Top-5） | 74.2% | 74.2% | 73.6% (1,134) | 53.5% | 67.0% | 46.9% | 86.0% | 4,617 tok | 5.00 | — |
| Full-Context（100% 全文塞入） | 100%* | 100%* | 75.8% (1,167) | 52.5% | 73.2% | 44.8% | 88.1% | 24,129 tok | All | — |
| BM25 RAG（Top-5） | 77.4% | 77.4% | 75.9% (1,169) | 45.0% | 69.2% | 46.9% | **92.2%** | 4,535 tok | 5.00 | — |
| **HaroMemory `v0.5.0`** | **86.8%** | **91.5%** | **84.4% (1,299)** | **79.8%** | **82.9%** | **49.0%** | 90.5% | 1,864 tok | **3.80** | **523 ms** |

*\*Full-Context 按定义注入全部会话原文（非 Top-5 限制）。*

- **反超 100% 全文塞入（+8.6 pp，Token 省 12.9×）**：即便全文塞入零信息丢失且服务端 KV 命中达 97.3%（`24,129` tok），轻量模型在多轮闲聊与相对日期噪声下仍严重注意力稀释（Multi-hop 仅 **52.5%**、Temporal 仅 **73.2%**）；HaroMemory 仅注入 **`1,864` tok（缩减 92.3%）** 就将 Multi-hop 拉升至 **79.8%（+27.3 pp）**、Temporal 拉升至 **82.9%（+9.7 pp）**。
- **全面领先 `BAAI/bge-m3` 向量 RAG 与开源 Mem0 v2.2.1**：对比无上限多切片 `bge-m3` Dense RAG，严格 `Recall@5` 领先 **+12.6 pp**（`86.8%` vs `74.2%`），总 QA 领先 **+10.8 pp**（`84.4%` vs `73.6%`）且上下文少 **59.6%**；对比同模型同嵌入的开源 `mem0ai==2.2.1`（默认 Qdrant 向量后端、Top-10、未启用可选 Neo4j 图/重排扩展），总 QA 领先 **+28.8 pp** 且入库快 **30.7×**（`523 ms` vs `16,036 ms/会话`）。
- **云端冷启动遥测**：`272` 个会话入库提取 `1,796` 条记忆（`1,200` 条情景 + `596` 条画像，`0` 错误）；**冷启动云端 Prefix KV Cache 命中 `46.1%`**（`8.45M / 18.32M` 路由提示词，均值 `11.9K`/题）；平均 `3.98` 次轻量调用；召回均耗 `2.67 s` / p95 `6.10 s`。

### 2. 全量官方 LongMemEval-S（ICLR 2025 — 全 500 题：6 大官方类 470 题 + 30 题 `*_abs` 拒答）

| 系统（`deepseek-flash`） | **总 QA (500)** | 6 大类 (470) | 偏好 Pref. (30) | 多会话 Multi (121) | 时序 Temp. (127) | 知识更新 (72) | 单轮用户 (64) | 单轮助手 (56) | 拒答 Abs. (30) | 平均上下文 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25（Top-5） | 80.6% (403) | 80.0% | 66.7% | 62.8% | 77.2% | 88.9% | **96.9%** | **100.0%** | **90.0%** | 16,251 tok |
| Dense（`bge-m3`, Top-5） | 83.0% (415) | 82.6% | 66.7% | 74.4% | 70.9% | **97.2%** | **96.9%** | **100.0%** | **90.0%** | 16,119 tok |
| **HaroMemory `v0.5.0`** | **89.4% (447)** | **89.4%** | **86.7%** | **81.0%** | **87.4%** | 94.4% | 95.3% | **100.0%** | **90.0%** | **5,290 tok** |

- **在最难推理大类大幅领先**：`single-session-preference` 达 **86.7%**（**+20.0 pp**，对比 BM25 与 `bge-m3` 的 `66.7%`）；纯 Rust 格里高利历锚定带动 `temporal-reasoning` 达 **87.4%**（**+16.5 pp** vs `bge-m3`）；`multi-session` 达 **81.0%**（**+6.6 pp** vs `bge-m3` / **+18.2 pp** vs BM25），同时将上下文压缩 **67.2%**（瘦身 **3.05×**：`5,290` vs `16,119` tok，平均仅注入 `2.02` vs `5.00` 个会话）。
- **全量规模遥测**：`23,867` 个会话入库均耗 **`824 ms/会话`**，提取 `112,753` 条记忆（`87,828` 条情景 + `24,925` 条画像，`0` 错误）；严格 `Recall@5 = 88.3%` / `Recall(All) = 88.7%`（对比 `bge-m3` `88.9%`、BM25 `83.4%`——LSM 墓碑机制会主动屏蔽已被取代的旧会话，知识更新 QA 仍达 `94.4%`）；**冷启动 Prefix KV Cache 命中 `46.9%`**（`4.65M / 9.91M`，500 个独立单次查询库均值 `19.8K`/题）；平均 `5.06` 次调用；召回均耗 `3.97 s` / p95 `9.00 s`。

### 3. 跨模型三盲 QA 与独立裁判一致性审计（`Gemini Neon (High)`）

| 系统（`Gemini Neon (High)` 三盲 QA） | **总 QA (310)** | Multi-hop (80) | Temporal (80) | Open-dom. (70) | Single-hop (80) | 平均上下文 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 RAG（Top-5） | 69.7% (216) | 40.0% (32) | 75.0% (60) | 72.9% (51) | **91.3% (73)** | 4,521 tok |
| Dense RAG（`bge-m3`, Top-5） | 71.6% (222) | 55.0% (44) | 76.3% (61) | 67.1% (47) | 87.5% (70) | 4,589 tok |
| **HaroMemory `v0.5.0`** | **85.5% (265)** | **83.8% (67)** | **87.5% (70)** | **80.0% (56)** | 90.0% (72) | **2,357 tok** |

- **前沿 QA 扩展性（同批冻结上下文）**：从全量 LoCoMo 1,540 上下文中抽取均衡 310 题交由 **`Gemini Neon (High)`** 进行 A/B/C 随机洗牌三盲作答与评判，底层仍用廉价 `deepseek-flash` 的 HaroMemory 总准确率达 **85.5%（领先 `bge-m3` +13.9 pp、领先 BM25 +15.8 pp）** 且上下文缩减 **48.6%**（对比 BM25 缩减 `47.9%`）。在严格相同的 70 题冻结 Open-domain 上下文上，准确率从 `deepseek-flash` 的 **44.3%**（`31/70`，整体 `74.8%` vs Dense `64.5%` / BM25 `63.9%`）跃升至 **80.0%**（`56/70`，领先 `bge-m3` **+12.9 pp**）。
- **独立裁判一致性审计（`Cohen's κ = 0.9404`）**：从全量 LongMemEval-S 7 个分桶分层抽样 150 题（三系统共 450 条盲测预测）交由 **`Gemini Neon (High)`** 按官方规则复判，与 `deepseek-flash` 原始一致率高达 **98.44%（443/450，`κ = 0.9404`）**，其中 HaroMemory 的 150 条一致率 **100.0%**（双裁判均 `90.7%`）；在独立裁判下 HaroMemory 领先 `bge-m3` 的优势由 `+8.7 pp` 进一步扩大至 **`+10.0 pp`**（`90.7%` vs `80.7%`，BM25 `81.3%`）。

### 4. Apple M4 Max 真机 KV Cache 加速、100% 离线 Qwen3 与系统微基准

- **Apple M4 Max 空载 GPU `oMLX` 前缀 KV Cache TTFT 加速（`Qwen3-30B-A3B-Instruct-2507-8bit`）**：尾追加布局在 `N = 50`（`1,863` tok）至 `N = 1,200`（`42,564` tok）规模下稳态 KV 命中率达 **96.3–99.8%**，流式 TTFT 加速 **6.91× → 84.04×**（`42.6K` tok 下 **`1.15 s` vs `96.83 s`**，单次查询立省 **95.7 秒**）；即便在批量扩容 50–100% 后的首次查询（`N ≥ 100`），仍保持 **1.50×–1.94×** 加速。
- **100% 本地离线端到端可行性验证（`Qwen3-30B-A3B-Instruct-2507-8bit`，LoCoMo 对话 0–1，`n = 56`，零云端调用）**：提取 `229` 条记忆（`151` 情景 + `78` 画像，`0` 错误）；上下文缩减 **36.5%**（`2,884` vs `4,541` tok），全证据召回率由 `66.7%` 提升至 **`74.1%`**（`40/54`，**+7.4 pp**，平均会话 `6.41` vs `5.00`，严格 `Recall@5` `63.0%` vs `66.7%`），总 QA 达 **`71.4%`**（`40/56`）领先本地 BM25 `66.1%`（`37/56`，**+5.3 pp**）且四大类全胜或打平（冷启动本地 KV 命中均值 `40.2%`，单题 `DetailDirect`/`ProfileDirect` 达 `78–86%`、`SummaryFallbackScan` 最高 `92%`；单并发召回均耗 `19.04 s` / p95 `45.65 s`）。
- **离线 SQLite 存储、持久化写入与双端 Op-Log 同步（`N = 100 → 10,000`，M4 Max SSD）**：**10,000 条原子记忆仅占 `7.84 MiB`**（`822 B/条`）；持久化写入延迟近恒定 **`5.01–5.12 ms p50`**（`6.48–7.06 ms p95`，已含 SQLite WAL 提交与同步 Op-Log JSONL `sync_data()` 落盘）；无待发记录时增量 `Sync Check` 耗时 `11.3 ms`；冷设备全量重放（`Cold Sync Pull`）10,000 条记录零重复仅需 **`2.87 s`**（约 **`3,486 ops/s`**）。

<details>
<summary><strong>展开查看详细真机 TTFT、SQLite 扩展性与模块消融数据表（LoCoMo 310）</strong></summary>

#### Apple M4 Max 空载 GPU `oMLX 0.8.6rc2` TTFT 扩展曲线（`Qwen3-30B-A3B-Instruct-2507-8bit`）

| 记忆规模 (`N`) | 提示词 Token | 扩容首次 TTFT (命中%) | 稳态 TTFT (命中%) | 破坏前缀 TTFT (命中%) | 稳态加速 | 扩容首次加速 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 1,863 | 1,001.1 ms (0.0%) | **162.1 ms (96.3%)** | 1,120.3 ms (0.0%) | **6.91×** | 1.12× |
| 100 | 3,635 | 1,453.1 ms (49.3%) | **253.8 ms (98.7%)** | 2,784.4 ms (0.0%) | **10.97×** | 1.92× |
| 200 | 7,174 | 3,754.2 ms (50.0%) | **542.2 ms (96.4%)** | 6,493.0 ms (0.0%) | **11.98×** | 1.73× |
| 400 | 14,245 | 10,373.6 ms (48.5%) | **610.3 ms (98.9%)** | 16,522.7 ms (0.0%) | **27.07×** | 1.59× |
| 800 | 28,402 | 33,620.2 ms (49.6%) | **1,269.8 ms (99.2%)** | 50,351.2 ms (0.0%) | **39.65×** | 1.50× |
| 1,200 | 42,564 | 49,959.3 ms (66.2%) | **1,152.2 ms (99.8%)** | 96,833.4 ms (0.0%) | **84.04×** | **1.94×** |

#### 模块消融实验与极紧容量预算压力测试（均衡 LoCoMo 310，`deepseek-flash`，召回分母 `306`）

| 变体 | Rec@5 | Rec(All) | QA (310) | Multi-hop (80) | Open-dom. (70) | 调用次数 | 均值 / p95 延迟 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **完整 HaroMemory `v0.5.0`** | 77.5% | 84.3% | 76.1% | 62/80 | 36/70 | 4.64 | 3.32 s / 7.10 s |
| 极紧预算压测（`T_th=256`, `summary-only`） | 74.5% (-3.0) | 83.3% (-1.0) | **73.2% (-2.9)** | 60/80 (-2) | **31/70 (-5)** | **11.82 (2.55×)** | **7.92 s / 23.09 s** |
| 关闭画像通道（`no-profile`） | **73.5% (-4.0)** | 82.0% (-2.3) | 75.2% (-0.9) | 64/80 (+2) | 33/70 (-3) | 4.24 | 3.33 s / 7.31 s |
| 关闭聚合扫描（`no-agg-sweep`） | 75.2% (-2.3) | **81.7% (-2.6)** | 75.5% (-0.6) | 59/80 (-3) | 36/70 (0) | 4.26 | 3.69 s / 8.88 s |
| 关闭多跳与同会话扩展（`no-mh-sib.`） | 76.8% (-0.7) | 83.7% (-0.6) | 74.8% (-1.3) | **58/80 (-4)** | 34/70 (-2) | 2.94 | 2.36 s / 5.18 s |
| 关闭写入整合（`no-consol.`） | 75.5% (-2.0) | 83.3% (-1.0) | 76.8% (+0.7) | 64/80 (+2) | 36/70 (0) | 4.53 | 3.18 s / 6.77 s |

*（注：相较全量 1,540 题，LoCoMo 310 均衡切片将较难的 Open-domain 权重由 6.2% 提高至 22.6%、Single-hop 由 54.6% 降至 25.8%，因此完整版微平均 QA 为 `76.1%`。消融行中加粗标注该列最显著退化项。）*

#### 离线 SQLite 存储体积、持久化写入延迟与双端 Op-Log 同步（Apple M4 Max SSD）

| 记忆规模 (`N`) | SQLite 体积 | 单条字节 | 写入 p50 / p95 | List-50 p50 | 增量 Sync Check | 冷设备全量 Pull |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 224.0 KiB | 2,294 | 5.01 / 6.91 ms | 0.33 ms | 0.8 ms | 30.3 ms |
| 500 | 572.0 KiB | 1,171 | 5.05 / 6.93 ms | 0.52 ms | 1.2 ms | 95.6 ms |
| 1,000 | 956.0 KiB | 979 | 5.04 / 6.52 ms | 0.87 ms | 1.8 ms | 169.7 ms |
| 5,000 | 3.98 MiB | 835 | 5.03 / 6.48 ms | 3.92 ms | 3.5 ms | 1,107.2 ms |
| **10,000** | **7.84 MiB** | **822** | **5.12 / 7.06 ms** | **7.22 ms** | **11.3 ms** | **2,869.0 ms** |

</details>

<details>
<summary><strong>同行评审透明方法学披露与完整复现命令</strong></summary>

- **公平性与透明披露**：
  1. **完整官方全量数据集**：LoCoMo 评测全部 10 段对话的所有 `1,540` 道可回答 Cat 1–4 题（所有系统同等拼入官方 `blip_caption`，召回分母排除 4 题无 gold 标注 = `1,536`）；LongMemEval-S 评测全部 `500` 题（6 大官方类共 `470` 题 + `30` 题 `*_abs` 拒答）。
  2. **统一模型与独立裁判核验**：主实验统一使用 `deepseek-flash`（`DeepSeek-V4.1-Flash-1214`，路由/作答/裁判 `T=0.0`，提取 `T=0.1`）及 `BAAI/bge-m3`（`1,600` 字符切片 / `1,200` 步长、Top-5 未截断；Mem0 `v2.2.1` 默认 Qdrant、Top-10、`max_tokens=4096`）。由 `Gemini Neon (High)` 对 450 条盲测预测复判排除自判偏差（一致率 `98.44%`，`Cohen's κ = 0.9404`）。
  3. **非对称成本分层与延迟权衡**：相比 `0 ms` 词法 BM25，HaroMemory 在召回阶段调用 `4.0–5.1` 次廉价 KV 缓存小模型（云端均耗 `2.7–4.0 s`，每次消耗 `11.9K–19.8K` 路由提示词且云端冷启动命中 `46–47%`），换取昂贵下游 QA 上下文缩减 `48–92%`（本地离线 `36.5%`）以及相对强检索/全文基线 `+6.4` 至 `+15.8 pp` 的准确率提升（离线 `+5.3 pp`；相对 Mem0 v2.2.1 `+28.8 pp`）。
  4. **不做跨论文不公平对比**：所有表格均在同一模型、同一提示词、同一裁判下公平对照。

```bash
# 下载官方数据集（Hugging Face / 官方上游）
# LongMemEval-S: https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned
# LoCoMo:        https://github.com/snap-research/locomo (data/locomo10.json)
# 可选 ModelScope 国内镜像加速：
#   uvx --from modelscope-hub modelscope download --dataset evalscope/locomo --local_dir ./data/locomo
#   uvx --from modelscope-hub modelscope download --dataset evalscope/longmemeval-cleaned --include 'longmemeval_s_cleaned.json' --local_dir ./data/longmemeval

# 复现全量官方 LoCoMo（全 10 段对话 1,540 道 Cat 1–4 题）
HARO_BASE_URL="https://api.example.com/v1" HARO_API_KEY="your-api-key" \
cargo run --release -p haro-mem-bench --bin haro_eval -- \
  --model deepseek-flash --judge-model deepseek-flash \
  --embed-url http://127.0.0.1:8098/v1 --embed-model BAAI/bge-m3 \
  --concurrency 12 locomo --file data/locomo/locomo10.json \
  --convs 10 --per-category 1000

# 复现全量官方 LongMemEval-S（500 题：6 大类 470 题 + 30 拒答）
HARO_BASE_URL="https://api.example.com/v1" HARO_API_KEY="your-api-key" \
cargo run --release -p haro-mem-bench --bin haro_eval -- \
  --model deepseek-flash --judge-model deepseek-flash \
  --embed-url http://127.0.0.1:8098/v1 --embed-model BAAI/bge-m3 \
  --concurrency 8 longmemeval \
  --file data/longmemeval/longmemeval_s_cleaned.json \
  --per-category 200 --abstention 50

# 复现 100% 本地离线端到端验证（Apple Silicon oMLX，LoCoMo 对话 0–1，n=56）
cargo run --release -p haro-mem-bench --bin haro_eval -- \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen3-30B-A3B-Instruct-2507-8bit --concurrency 1 \
  locomo --file data/locomo/locomo10.json --convs 2 --per-category 8
```

</details>

---

## 为什么选择 HaroMemory？

| 传统 Agent 记忆 / RAG 痛点 | HaroMemory 的解法 |
| :--- | :--- |
| 向量嵌入容易漏掉隐喻、隐含任务状态与冷门专业词 | **无向量语义路由**：用轻量模型直接扫描全局关键词池，按语义精准唤醒相关关键词 |
| 每次重算上万条关键词/摘要的 Prefill 太慢 | **严格尾追加前缀 KV Cache**：固定 Token 边界隔离前缀（`system`）+ 动态查询后缀（`user`），仅在新增关键词时追加到末尾 |
| 固定“索引 → 摘要 → 原文”流水线在候选很少时徒增延迟 | **返回大小驱动的动态粒度路由**：`S_detail <= T_th` 直接原文比对（单轮零损耗）；`S_detail > T_th` 自动降级走摘要初筛 |
| 关键词漏召回或误召回时静默失败 | **封块只读摘要兜底**：历史摘要块达到容量即只读封块（封存后 KV 不可变、活跃期零原地重写），按近期滑窗命中率降序扫描并配合 LSM 墓碑实时过滤 |
| 难以同时部署到 iPhone / Android / Mac 端侧 | **Rust 内核 + 可选内置 SQLite + UniFFI 依赖倒置**：iOS arm64 仅 **`886 KiB`**（gzip 后 `475 KiB`），零 HTTP/TLS/Tokio 依赖 |

---

## 工作区模块说明

- **`crates/haro-mem-core`**：**100% 纯离线、运行时无关、零 HTTP/TLS** Rust 记忆内核（仅依赖可选内置的 `rusqlite`、`serde`/`serde_json`、`thiserror`、`async-trait`——零 `chrono`、零 `tokio`），完整实现尾追加前缀构建、回忆感知原子写入 `remember()`（含 `turn_indices` 原文溯源与时间戳安全 LSM 冲突消解）、零 LLM `remember_structured()`、两阶段原子事务 `update()`、动态粒度路由、按命中率降序的封块摘要兜底、1 跳多跳补召回、零 LLM 同会话邻近记忆扩展、可选单写者 Op-Log 多端同步（`sync_dir`），以及纯依赖倒置接口 `LlmBackend`。
- **`crates/haro-mem-mcp`**：HTTP 传输层（`OpenAiCompatBackend`，内置 429/5xx 指数退避重试、原生 DeepSeek 与 vLLM/oMLX 思考模式开关、禁重定向/4 MiB 响应上限加固及多引擎 `cached_tokens` 统计）+ 标准 **MCP stdio 服务器**（`haro-mcp`），默认暴露 2 个自治核心工具（`haro_recall`、`haro_remember`），可通过 `--expose-admin-tools` 开启 4 个运维工具（`haro_list`、`haro_stats`、`haro_compact`、`haro_sync`）。
- **`crates/haro-mem-ffi`**：**零 HTTP/TLS/Tokio** UniFFI 移动端 SDK（链接系统 `libsqlite3` 时 iOS arm64 剥离符号仅 **`886 KiB`**，gzip 压缩后 **`475 KiB`**；亦支持 `bundled-sqlite` 内置模式），基于 `futures-executor` 与**依赖倒置回调接口 `FfiLlmBackend`**，供 **Swift（macOS/iOS）**、**Kotlin（Android）** 与 **Python** 宿主应用直接集成。
- **`crates/haro-mem-cli`**：开箱即用的 `haro` 命令行工具（`remember`、`remember-structured`、`recall`、`list`、`update`、`forget`、`compact`、`stats`、`sync`、`export-feedback`）。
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

# 2c. 零 LLM 延迟直写结构化三层记忆（本地 WAL 约 1 ms / 含 Op-Log 持久化约 5 ms，支持 --kind episodic|profile 与 --subject）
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
