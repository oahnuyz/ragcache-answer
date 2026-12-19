# RAGCache

[English](README.md) · 简体中文

RAGCache 逐页查找语义等价的历史问题，命中时直接返回已存答案，未命中时调用 RAG。维护时按证据集合组织缓存，找出同义问题并选留代表。去重由调用方显式启动。

## 离线演示

在仓库根目录使用 Python 3.9 或更高版本。核心只需标准库。要复现论文的精确检索计算路径，请使用带 NumPy 的 Python 环境。演示目录须为空或尚未创建。

```sh
python3 -m ragcache demo --directory runs/demo
python3 -m unittest discover
```

演示使用模拟模型和模拟 RAG，依次验证冷启动回源、命中复用和将 5 条缓存压缩为 2 条。详见[测试说明](VALIDATION.md)。

## 网关与默认配置

把 [RISE 配置示例](configs/rise.example.json) 复制为本地 `configs/rise.json`，填写网关地址、语料版本、文档清单、RISE 仓库和 BM25 索引目录。相对路径以配置文件为准。通过环境变量 `RAGCACHE_API_KEY` 提供密钥，不要把密钥写入文件、URL 或 Git。运行目录中的轨迹含问答原文，应限制访问。

| 组件 | 默认设置 |
|---|---|
| 推理 | `gpt-6-sol`, `xhigh`, `/v1/responses` |
| 向量 | `doubao-embedding-vision-251215`, 2048-D, L2, `/v1/embeddings` |
| 分页 | `page_size=30`, `max_pages=4`, 余弦 ≥ 0.30 |
| LNG | P2, 相邻节点扩展, 余弦 ≥ 0.30, 30 workers, `keep=1` |

网关需返回完成状态、匹配的模型名、推理强度和 Token 用量。兼容 Chat Completions 的服务可显式指定模型、预期模型名、推理强度及路径。[本地配置](configs/local.example.json)提供用于手动预载的示例文档，未配置真实回源。

## RISE 实时回源与完整流程

配置 `rise` 后，新查询在没有合格候选或模型看完末页仍未选中答案时调用 RISE。缓存命中时直接返回已存答案。未配置 `rise` 时，未命中会抛出 `CacheMiss`。模型输出格式错误时按重试规则处理。

升级时请移除旧配置中的 `baseline` 段。若保留该字段，程序会在打开缓存前报错，避免意外发起真实请求。

真实 RISE 需要 Linux、兼容的 RISE-BM25 仓库及其运行环境、`bwrap`、`rg`、已建索引和对应的 [JSONL 清单](examples/documents.jsonl)。填入真实文档 ID 和准备目录下的 `corpus/` 路径。默认最多 100 轮，耗尽后强制最终回答。以下演示从空库开始。

```sh
python3 -m ragcache --config configs/rise.json query "When did Project Atlas launch?" --request-id q1
python3 -m ragcache --config configs/rise.json query "What was the launch date of Project Atlas?" --request-id q2
python3 -m ragcache --config configs/rise.json stats
python3 -m ragcache --config configs/rise.json compact --mode one-hop --workers 30 --run-id merge1
python3 -m ragcache --config configs/rise.json stats
```

请把 Atlas 换成索引实际覆盖的主题。也可使用示例清单手动写入一条已核实的历史答案。

```sh
python3 -m ragcache --config configs/local.example.json put "When did Project Atlas launch?" \
  --answer "12 March 2025" --evidence atlas_launch --id atlas-launch
```

新请求使用新 ID。相同 ID 只用于恢复同一配置下的同一操作。去重会删除条目，请独占可写副本。

## 检索与维护规则

1. 编码查询并按余弦排序。额外探测 1 条候选用于判断截断。每次仅展示当前页的问题和查询内短编号，模型调用一次 `select_question`。空编号表示翻页，末页为空则回源。非法返回按协议重试。
2. 命中后原样返回已有答案。首屏命中刷新被选条目，深页命中还会写入新问法并继承答案和证据。正常未命中则保存 RAG 的答案与证据。
3. LNG 先在同一证据节点内识别同义组。每组用同一条临时代表参与所有符合条件的一度邻居比较。余弦剪枝缩小候选范围，模型判断问题是否同义。所有比较结束后，LNG 合并已确认的同义关系，再从每个最终组的全部原始成员中选留一条。详见[计划与恢复](docs/lng_compaction.md)。

### 向量存储与检索

SQLite 以小端 float32 存储向量。打开缓存或写入条目时，程序直接为向量字节建立只读视图。数据库结构和存储精度保持不变。使用 `store.vector_views[key]` 读取视图，需要兼容旧接口时用 `store.vectors[key]` 按需取得元组。

有 NumPy 时，首次检索按条目 ID 升序构建 float64 矩阵。每题执行矩阵与向量相乘，保留达到阈值的候选并按相似度稳定降序排列。默认第 121 条仅用于判断截断。新增条目在小矩阵中单独检索，两部分按分数和 ID 合并。删除条目或累计新增 256 条后，下次检索重建矩阵。没有 NumPy 时使用 `math.fsum` 逐条计算，浮点末位可能因计算路径而异。

连续只读查询建议复用同一实例。若计时不含矩阵初始化，可先调用 `store.vectors.prepare()`。以 2048 维为例，每条向量的二进制数据占 8 KiB，检索矩阵每行额外占 16 KiB，另有元数据开销。测量内存时应区分加载后和检索就绪两个阶段。LNG 直接读取 float32 视图，无需预建检索矩阵。

### 缓存写入与恢复（V2）

- **插入**时，SQLite 在同一事务中提交条目、向量、初始计数和准入记录。LNG 先用文档倒排索引缩小候选范围，再精确判断证据集合的包含关系。
- **命中**时，同一事务记录请求 ID、累计次数增量和命中页号的倒数。提交成功后，内存队列和计数表维护最近 200 次条目使用记录。重复提交相同请求和回执只计一次。
- **恢复**时，从最近的检查点重放后续日志，包含删除事件。每 1,000 条日志和正常关闭时保存窗口检查点。检查点缺失或校验失败时从头重放。删除条目会清除它在窗口中的全部记录，过期记录不会补位。

同一数据库使用一个写入进程，用完后关闭存储。新库采用 SQLite 结构版本 3。旧库可用 `read_only=True` 只读查看。如需继续写入，请保留旧库，按原始事件顺序和命中页号重建新库。断点恢复会核对源码指纹。未完成的任务请用原版本续跑，升级后新任务使用新 ID。

### 如何选留代表

准入时历史计数 H 从 1 开始。以后每次在第 j 页命中，H 加 1，U 加 1/j。R 是最近 200 次使用事件中出现的次数，含准入。同义组内分别归一化 H−R 与 R 得到 p、q。仅一侧有计数时直接将该侧作为 F，否则按下式计算，n 为使用窗口当前长度。

```text
TV = sum(abs(p - q)) / 2
w  = n / (n + 160 - 80 * TV)
F  = (1 - w) * p + w * q
S  = F * (1 + 0.2 * U / ((H - 1) + 2))
```

临时代表和最终保留条目使用同一套评分规则。最终按完整同义组重新计分，因此未当选临时代表的条目也可能胜出。距最高分不超过 1e−12 时，依次优先有命中、命中平均倒数页号更大、近期次数更多、稳定 ID 字典序更小的条目。

## 指标与评分

- `metrics.end_to_end_tokens` — 已接受请求的 Token，含向量请求和已报告的回源用量。总量未知时为 `null`。
- `metrics.end_to_end_seconds` — 单次查询或去重的实际运行时间，含重试。并发请求耗时不会相加。
- `stats.mean_pages` — 最近 200 条已完成查询的实际平均探索页数，包含零页回源，与使用事件窗口独立。

[评分提示词](prompts/judge.txt)独立于服务。按字面替换三个输入占位符，多个参考答案用 ` | ` 分隔。期望输出是含 0–4 整数分和理由的 JSON。

### 与论文实验对照

- 固定题序、模型参数、语料、向量和缓存快照。分页使用 `CacheConfig(page_size=30, max_pages=n)`，固定 Top-k 使用 `CacheConfig(page_size=k, max_pages=1)`。比较 `--mode node` 与 `--mode one-hop` 时，分别从同一初始库的独立副本开始。
- 论文使用独立评测程序、预编码的查询向量和只读缓存。评测程序统计排序、选答和取答案的耗时，未命中时计入已记录的 RISE 用量和耗时。在线 CLI 的实际耗时还包含向量请求和重试等开销。评分另计。有效命中要求实际复用缓存答案，且其得分达到同题、同语料、同模型下已验签 RISE 答案的最低分。
- 本仓库提供在线服务与去重维护实现。复算图表还需要实验负载、基线适配器、冻结响应、评分和计时记录。若实验快照有延迟生成的答案，需先在评测副本补齐。在线服务会拒绝待补评的占位答案。论文的 20 并发成本复测使用独立实验程序，公开 LNG 调度器使用 30 个工作线程。

## 模块索引

| [`ragcache/`](ragcache/) | 职责 |
|---|---|
| `__init__.py`, `types.py` | 公开接口、条目、文档、答案和查询结果。 |
| `__main__.py`, `cli.py`, `configuration.py` | 命令入口、命令解析、加载配置和组装服务。 |
| `documents.py`, `store.py` | 读取文档、绑定语料和向量版本、保存 SQLite 条目。 |
| `vectors.py` | 管理 float32 只读视图，支持 float64 矩阵检索和标准库逐条精确检索。 |
| `service.py`, `agent.py` | 协调回源、写入和复用，校验当页工具选择。 |
| `models.py`, `responses.py`, `prompts.py` | 向量与模型请求、Responses 流式解析、提示词。 |
| `adapters/__init__.py`, `adapters/rise.py` | 未命中时运行 RISE 工具循环，校验答案所引用的证据文档。 |
| `usage.py`, `scoring.py` | 记录准入、命中和删除，恢复近期窗口，评选代表。 |
| `lng.py`, `compaction_planning.py`, `compaction.py` | 证据图、向量剪枝与打包、并行判定和事务删除。 |
| `trace.py`, `demo.py` | 指标、断点与离线演示。 |
