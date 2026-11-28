# IR-Cache

一个问题到证据文档集合的 RAG 缓存模块。核心模块不依赖 RISE、BM25 或第三方 Python 包；RISE 接入单独放在 `ir_cache/adapters/rise.py`。

当前主流程覆盖分页检索、完整证据读取、回退与入库、有用历史问题计数、按边 LNG 去重、公共并发池、trace 和恢复。实验专用编排与产物不纳入此 Git 仓库。

按边调度、频次公式、初始化和恢复的完整约定见 [设计说明](docs/edge_compaction.md)；[方案三](docs/frequency_scheme3_alternative.md) 单独作为未启用备选。

## 本地运行

本分支支持 BRIGHT 历史答案复用。在配置文件的 `cache` 对象里设 `"reuse_mode": "history_answer"`，或在 Python 中使用 `CacheConfig(reuse_mode="history_answer")`。默认值为 `"evidence"`。

在历史答案模式下，模型逐题判断同义，再用 `read_answer(question_ids=[...])` 批量读取已展示问题的答案。最终只返回一个 `selected_question_id` 或 `null`。系统按 ID 原样复用所选答案，仅为该 ID 计一次使用。第一页命中直接返回，展示过第二页后命中则将所选条目的证据随答案写入当前查询的新条目。候选耗尽后按已有配置回源。

Python 3.9+，从项目根目录运行即可，不需要安装依赖：

```bash
python3 -B -m unittest tests.test_cache tests.test_cache_metrics tests.test_boundaries tests.test_compaction tests.test_lng tests.test_rise_adapter tests.test_usage tests.test_scoring tests.test_reference -v
python3 -m ir_cache demo --directory runs/my-first-demo
```

离线 demo 使用固定模型响应和两篇样例文档，展示冷启动回退、Cache 命中和去重。每次 demo 使用新目录，避免将上一次的状态误当成新实验。

使用真实模型运行同一个小样例：

```bash
export IR_CACHE_API_KEY='<你的 API Key>'
python3 -m ir_cache demo --live --directory runs/my-first-live-demo
```

`--live` 使用真实 embedding 和 LLM，但 **RAG 回退仍是明确标记的固定样例**，没有运行服务器上的 RISE。

API Key 只从环境变量读取，不进入配置、缓存记录或 trace。默认本地 API 地址是 `http://127.0.0.1:18081`，服务器配置使用 `http://127.0.0.1:8081`。

## 模型接口

请求模型名称固定为 `doubao-embedding-vision` 和 `deepseek-v4-flash`。本地网关已经实测：

| 项目 | 实际协议 |
| --- | --- |
| 文本 embedding | `POST /v1/embeddings` |
| embedding 输入 | `{"model":"doubao-embedding-vision","input":[{"type":"text","text":"问题"}]}` |
| embedding 输出 | 单个 `data.embedding`，当前为 2048 维 |
| Chat | `POST /v1/chat/completions`，支持工具调用 |
| 实测 embedding 版本 | `doubao-embedding-vision-251215` |
| 实测 Chat 版本 | `deepseek-v4-flash-ga-260731` |

每条问题单独请求 embedding，避免把多个文本融合成同一个向量。向量进行 L2 归一化，精确计算余弦相似度。模型身份、实际 embedding 版本和维度保存在索引级元信息中，不逐条重复保存。

配置示例固定了预期响应版本。若中转服务升级了实际模型，需要明确更新配置；embedding 版本变化应使用新缓存库。

不发送 `thinking`、`reasoning` 或 `reasoning_effort`。默认 `temperature=0`、单次输出上限 32000，保留模型返回的 `reasoning_content`。Cache 没有额外的总轮数、token 或耗时预算；HTTP 超时是请求层配置。

## 接口和模块

| 文件 | 职责 |
| --- | --- |
| `service.py` | `IRCache.query / put / delete / compact`，程序侧回退与入库规则 |
| `agent.py` | 问题分页、工具参数校验、证据读取和会话恢复 |
| `documents.py` | 文档 ID 到原始文件的映射，不复制正文 |
| `store.py` | SQLite 持久化、向量检索、提交凭据 |
| `lng.py` | 证据集合的直接包含关系图及增量维护 |
| `compaction.py` | 固定边、节点分块和合并、公共并发池、延迟逻辑删除与统一提交 |
| `usage.py` / `scoring.py` | 使用事件、FIFO、历史初始化和同义组频次排名 |
| `adapters/reference.py` | 兼容 baseline 全量复用；缺失或不兼容时记录原因并真实回源 |
| `models.py` | HTTP、embedding、Chat 和最多三次重试 |
| `trace.py` | 原始请求与响应、usage、计时、检查点 |
| `configuration.py` | 从实验配置组装模块，可替换 RAG 后端 |
| `adapters/rise.py` | 复用现有 RISE 检索和工具，实现支持证据输出 |

通过配置组装后使用：

```python
from ir_cache.configuration import open_cache

cache, rag = open_cache("configs/server214.example.json")
try:
    result = cache.query("用户问题", rag, request_id="qa-0001")

    # 外部 RAG 也可独立调用 put。
    cache.put(
        question="另一个用户问题",
        answer="RAG 答案",
        evidence=["实际文档 ID"],
        rag_total_tokens=1234,
    )

    # 由实验编排主动调用，不在 put 中自动触发。
    report = cache.compact(expand=True, workers=10, run_id="compact-0001")
finally:
    cache.store.close()
```

`DocumentProvider` 只要求 `contains(document_id)` 和 `read_many(document_ids)`。文件实现接受任意 ID 到路径映射；当前 RISE 直接复用语料中的文档 ID，因此映射是恒等映射。

RAG 后端只需实现：

```python
from ir_cache.types import RAGAnswer

class MyRAG:
    def answer(self, question, *, trace):
        answer, supporting_ids, total_tokens = run_my_rag(question)
        return RAGAnswer(
            answer=answer,
            evidence=tuple(supporting_ids),
            metadata={"total_tokens": total_tokens},
        )
```

可以在 `trace` 中记录后端的逐次请求；只提供总 token 时，统计为 `external_usage`，不会虚构 HTTP 请求数。消耗未知时使用 `None`。

回源必须返回非空的尽力回答和非空的真实证据文档 ID；资料不完整时应在回答中说明局限。RISE 适配器要求正常结束和轮次耗尽时均遵守此约定。`{"answer":null}` 只用于 cache 检索阶段表示需要回源，不是回源结果或单独的缓存类型。

## 已固定的行为

1. 查询先生成向量，按可选阈值筛选并取最多 60 条，固定本次候选快照。默认每页 10 条，最多六页，首轮直接显示第一页的问题 ID 和问题。
2. `read_evidence(question_ids)` 完整读取原文，合并重复文档。每篇文档的关联问题只来自当前工具参数。会话中已经读过的正文不再重复返回，但保留文档引用及本次关联问题。
3. 最后一页撤下 `next_page` 工具，并注入提示。候选不足 60 条时按实际页数结束；最后一页仍可继续读证据。
4. 成功输出为 `{"answer":"...","helpful_history_question_ids":["实际读取并有帮助的问题ID"]}`，未命中为 `{"answer":null}`，失败不输出有用 ID。看到第二页后，成功答案必须附实际支持答案的 `evidence` 文档 ID；程序检查这些 ID 确实已读。
5. LLM 提前拒答而仍有下一页时，程序继续展示下一页。没有下一页、无法获得更多相关证据且仍不能回答时，才正常回退。无候选时直接回退。
6. **第一页成功不 put；实际展示第二页后成功则 put；调用 RAG 返回有效结果后也 put。** 回源结果可以没有完整答案，但必须包含真实的支持或部分相关文档 ID；后端执行失败或返回空证据时不入库。
7. 查询向量可直接复用于这条问题的 put，避免重复 embedding 调用；trace 记录复用关系。
8. 不可用的模型输出重试当前轮，最多三次，即初次加三次共四次。先校验整轮输出，再执行工具，已成功的工具结果不会因为之后的模型错误而重做。Cache 耗尽重试后回退 RAG；LNG 保存断点、停止派发新请求且不提交本轮物理删除；RISE 对应 QA 失败。

LLM 对“问题等价”“证据相关”“证据足以支持答案”的语义判断仍需要实验评估，结构校验不能替代这部分判断。

## LNG 维护和去重

一个节点代表一个规范化、非空的证据 ID 集合。边表示直接严格包含关系；一度扩展包含入邻居和出邻居。

已有证据组合新增问题时，只更新问题挂载。新证据组合通过集合大小分桶和文档倒排表缩小检查范围，寻找最大真子集和最小真超集。问题删空节点后，利用局部父子节点与全图可达性修复边，避免菱形图产生多余的传递边。

每次瘦身固定初始证据节点、直接边和使用统计。每个节点先完成一次内部任务：问题数不超过 25 时一个请求，超过时按稳定 ID 分块并行，然后只做一次跨块合并。单问题节点不请求模型；已知同义组只展示最高分代表，快照保存隐藏成员，节点合并前不永久删除子块成员。

一条边的两个端点内部任务完成后，该边即可加入公共并发池，不等待所有节点。边只处理一次，不额外添加两度比较；空端点边正常跳过。公共池默认 10，并优先调度问题数较多的就绪请求。关联边可以并发；可能影响在途快照的删除暂缓，收到结果后合并语义组再选两条。

LLM 返回整数短编号同义组，程序校验、展开完整成员、按冻结频次计算当前组排名。每组保留两条，保持原证据不变。统计含入库和成功 Cache 有用归因；窗口 W=200。最终全部任务完成后，SQLite 一次提交删除、FIFO 清理和恢复凭据，再更新 LNG。

```bash
python3 -m ir_cache --config configs/local.example.json compact --mode node --run-id node-001
python3 -m ir_cache --config configs/local.example.json compact --mode one-hop --workers 10 --run-id hop-001
```

每次只执行一轮，不自动迭代到收敛。瘦身安排在实验阶段之间，期间暂停新的 query 和 put。当前一个缓存数据库由一个进程/实例管理；并行发生在公共池中的 LLM 请求，不是多个进程共同修改缓存。

SQLite 保存条目和向量；LNG 为内存派生结构，启动时从条目重建，运行中增量维护。后续规模评估再决定是否持久化图或引入专门的向量索引。旧库使用频次需先在副本中导入有来源的历史事件；不自动给未初始化条目补零。

## RISE 接入

适配参照用户仓库 [baseline_RISE-BM25](https://github.com/oahnuyz/baseline_RISE-BM25/tree/26fecbc14774b88b8a8a8cff1170041b3f1da2e3)。不复制、不修改服务器仓库；运行时导入其 `retrieval.py`、`tools.py` 和原始 RISE prompt。Linux 沙箱实现依据该仓库的 `adapters/experiment/runtime.py`，使用相同的 bubblewrap 挂载方式。

复用文档级 BM25、每子查询 top-1000、top-10 预览、100 字符片段、累积检索工作区、原始 read 与 bash 工具。按当前实验约定使用 100 次正常决策轮、可选一次强制最终回答，温度为 0；保留 3600 秒限制、level0 完整历史和单次输出上限 32000。历史 500 QA trace 使用的温度为 0.7，复用其结果时需保留这一配置差异。

适配中的明确变化：

- 最终一轮同时输出 JSON `answer` 和实际支持答案的文档路径；`answer` 保留 Explanation / Exact Answer / Confidence 格式。
- 原生最终回答轮和强制最终回答轮使用相同的证据输出要求，没有额外证据抽取 LLM 调用。
- 输出不可用时从当前模型轮重试三次，替代原 runner 的多层重试；真实失败消耗保留。
- 用适配层循环提供 trace 和检查点；检索、工作区累积及工具执行复用原实现。

证据路径必须属于已检索工作区并能映射回原始文档 ID。此检查能排除未知路径，不能机械证明 LLM 引用的内容确实支持答案；尤其 bash 可以以多种方式读取文本，不能把“文件已检索”当成“内容已被充分阅读”。

服务器运行需要现有 RISE Python 环境、`bwrap` 和 `rg`。默认配置使用 `/home/ZhangYunhao/rise/.venv` 对应的依赖环境，命令示例在项目迁移到服务器后执行：

```bash
export IR_CACHE_API_KEY='<你的 API Key>'
/home/ZhangYunhao/rise/.venv/bin/python -m ir_cache \
  --config configs/server214.example.json query '用户问题' --request-id qa-0001
```

配置中的文档清单、语料和索引路径已经只读核查。`documents.jsonl` 的 `path` 相对于 prepared 目录，已含 `corpus/`。RISE 原生 `load_index()` 使用当前 `index/` 下的文件，不依赖 `meta.json` 中过期的构建路径。

本地开发阶段没有执行服务器完整 RISE QA 或正式实验。已只读确认现有 RISE 虚拟环境、`/usr/bin/bwrap` 和 `/home/ZhangYunhao/rise/tools/rg` 存在，服务器配置已采用该 `rg` 路径；完整运行环境仍需在服务器联调时验证。

## Trace、计时和恢复

输出位于配置的 `run_directory`，按 queries、puts、compactions、deletions 分类，任务 ID 以 SHA256 形成目录名。

- `events.jsonl`：每次实际模型请求的完整 messages/tools/参数、响应、原始 usage、错误、重试、工具参数与返回、排序、去重保留/删除 ID。
- `query_state.json` / `cache_state.json` / `rag_state.json`：问题、候选快照、完整会话、待执行工具、已展示页数、已读文档和最终结果。
- `compact_state.json`：固定节点/边、冻结统计、任务依赖、尝试数、请求映射、已知同义组和逻辑删除 ID。
- `tasks/<hash>/`：每任务完整请求/响应和接受凭据；保存原长 ID 到短编号及隐藏成员映射。
- SQLite `compaction_commits`：与删除同事务提交的凭据，处理数据库已提交而检查点尚未完成的中断。

执行 trace 会保存当次工具返回的原文，供审计和恢复使用；DocumentProvider 始终从原始语料读取，缓存数据库不保存文档正文。

同一问题使用相同 `--request-id` 恢复；已经完成则直接返回已保存结果。瘦身使用相同 `--run-id` 恢复；已接受请求不重复调用。失败任务耗尽四次后，普通恢复不重置额度；诊断后显式 `--retry-failed` 才能授予新的有限窗口，先前实际成本仍保留。配置、代码或待瘦身快照变化时拒绝混用检查点，新实验应使用新运行 ID/目录。

统计包括查询/put embedding、向量检索、LLM、文档读取、存储和 LNG 更新；瘦身另外记录冻结快照、任务请求、接受结果、逻辑删除排名和整体活跃墙钟。

`known_total_tokens` 包含全部实际请求的已知成本，包含重试；同时提供接受与废弃响应成本。usage 缺失和中断请求标为未知，不用假 0 补齐。推理 token 不在 completion token 之外重复相加。后端只提供总 usage 时单列 `external_usage`。

`query_wall` / `compact_wall` 是本模块一次执行的端到端活跃墙钟时间。各阶段存在父子嵌套，**不能直接相加**；`api_seconds_sum` 是请求耗时之和，并行时不等于墙钟时间。恢复时合并实际执行段，排除两次运行之间的人工暂停。硬终止可能丢失最后一个未落盘计时段，其请求起点仍可在 trace 中识别。

这些是通用组件指标。baseline 回放通过 `rag_metadata` 保留原答案的评分、逻辑耗时及轮次，真实 Cache API 费用保持独立；实验汇总层应使用这些字段，不能把回放执行时间当原问答耗时。
