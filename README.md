# ragcache-answer

一个支持**原样复用历史答案**的 RAG 缓存。用户换一种问法时，系统先按问题向量检索历史条目。模型逐页比较题面，读取同义问题的历史答案，最终选出一个问题 ID。程序用这个 ID 取出已存答案并原样返回。找不到可复用答案时，查询交给配置的 RAG 后端。

Python 包名和命令入口均为 `ir_cache`。核心模块只用 Python 标准库。两种复用模式共享 SQLite 缓存、向量检索和 LNG 去重，可通过 `cache.reuse_mode` 切换。

| 模式 | 模型读什么 | 谁提供最终答案 |
| --- | --- | --- |
| `history_answer`（本分支的读答案模式，需显式启用） | 用 `read_answer` 批量读取同义历史问题的已存答案 | 模型选一个 ID，程序返回对应的答案原文 |
| `evidence`（配置省略时的默认值） | 用 `read_evidence` 读取同义历史问题关联的证据原文 | 模型依据所读材料生成新答案 |

## 快速开始

### 离线验证答案复用

从仓库根目录用 Python 3.9+ 运行。下面两条命令均可离线执行，无需 API 密钥。第一条专门验证批量读取、答案逐字复用、翻页后的证据继承和断点恢复，第二条运行全套测试。

```bash
python3 -B -m unittest tests.test_history_answer -v
python3 -B -m unittest discover -s tests -t .
```

### 用自己的模型网关运行一次

从自带的 Atlas 示例配置生成读答案配置。配置放在同一目录，使示例文档清单的相对路径继续有效。此示例使用单独的数据库和日志目录。

```bash
python3 - <<'PY'
import json
from pathlib import Path

example = Path("configs/local.example.json")
config = json.loads(example.read_text(encoding="utf-8"))
config["cache"]["reuse_mode"] = "history_answer"
config["database"] = "../runs/answer-example/cache.sqlite3"
config["run_directory"] = "../runs/answer-example"
example.with_name("answer.local.json").write_text(
    json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
PY
```

在当前终端设置环境变量 `IR_CACHE_API_KEY`，并在 `configs/answer.local.json` 中核对 `models.base_url`、模型名及预期响应版本。示例网关默认为 `http://127.0.0.1:18081`，需提供下文所列的 embedding 和 chat 接口。先存一条有答案的历史问题，再用另一种问法查询。

```bash
python3 -m ir_cache --config configs/answer.local.json put \
  "When did Project Atlas launch?" --id atlas-launch-date \
  --answer "12 March 2025" --evidence atlas_launch

python3 -m ir_cache --config configs/answer.local.json query \
  "On what date was Project Atlas launched?" --request-id atlas-date-001
```

首次运行时库里只有这一条。若模型选中它，CLI 返回的 `source` 为 `"cache"`，`answer` 为 `"12 March 2025"`，`helpful_history_question_ids` 为 `["atlas-launch-date"]`。这个示例没有配置回源后端，未命中时会抛出 `CacheMiss`。接入自己的后端后即可处理冷启动与未命中查询。已有的 `python3 -m ir_cache demo --directory runs/my-first-demo` 演示的是默认证据模式，使用固定模型响应和样例回退答案。

## 一次历史答案查询如何执行

1. **固定本次候选。** 系统为当前问题计算向量，按余弦相似度排序并应用配置的阈值。每页只向模型展示问题 ID 和题面。默认最多 60 条、每页 10 条。保持每页 10 条时，将 `max_candidates` 设为 50 或 60，分别对应最多 5 页或 6 页。
2. **先判断同义，再读答案。** 英文提示词要求逐条核对主问、主体、时间、版本、会改变答案的条件以及所有子问。能够确认同义后，模型可在一次 `read_answer` 里传入多个已展示、尚未读取的 ID。工具只返回这些 ID 和对应答案。空答案不可选。[完整英文提示词](ir_cache/history_answer_prompt.py)
3. **选择一个答案。** 如果某个答案只覆盖了部分内容，模型要重新比较两道题。若仍确认同义，该答案可以复用；若判断不同义，就丢弃该候选。当前批次有可用答案时，模型选择其中最适用的一条，返回 `{"selected_question_id":"所选ID"}`。程序按 ID 取出原文，保留空格和换行。
4. **处理翻页与回源。** 每次读取都会替换可选 ID 集合，翻页会清空它。例如先读 `[A, B]`，再读 `[C]`，此时提交 `B` 会触发校验重试。如果已展示题目里还有未读的同义问题，可以继续读取；否则可以翻页。模型返回 `{"selected_question_id":null}` 且仍有下一页时，程序自动翻页。候选耗尽仍无可用答案、起初没有候选，或模型调用耗尽重试时，进入回源流程。

| 查询结果 | 调用方拿到的答案和证据 | 入库及计数 |
| --- | --- | --- |
| 只展示第一页即命中 | 所选答案原文，`evidence` 为空 | 只给选中的历史条目计一次使用，当前题不新增条目 |
| 已展示第二页或更后页才命中 | 所选答案原文及该条目关联的证据 ID | 当前题以同一份答案和证据入库，所选历史条目计一次使用 |
| 回源成功 | 后端返回的答案及其证据 ID | 当前题按回源结果入库 |

入库取决于**实际展示过几页**。即使最终选中的历史问题出现在第一页，只要已经翻到第二页，就走第二行规则。读答案期间，模型看不到证据正文或证据 ID；由程序完成证据继承。公开接口返回历史问题 ID，便于评测程序关联已有评分，选择答案本身不触发评分。

## 模型接口

示例配置使用 `doubao-embedding-vision` 计算问题向量，使用 `deepseek-v4-flash` 进行工具调用。网关需要支持以下协议。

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
| [history_answer.py](ir_cache/history_answer.py) | 在共享分页流程中实现批量读答案、校验所选 ID、返回答案原文并继承证据 |
| [history_answer_prompt.py](ir_cache/history_answer_prompt.py) | 读答案模式的英文同义判据、最终选择格式和末页提示 |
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

用 Python 调用上面创建的读答案配置，可以直接取得答案和所选历史条目的 ID。

```python
from ir_cache.configuration import open_cache

cache, rag = open_cache("configs/answer.local.json")
try:
    result = cache.query("On what date was Project Atlas launched?", rag,
                         request_id="atlas-date-001")
    print(result.source, result.answer, result.helpful_history_question_ids)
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

回源后端须返回非空答案和至少一个有效的证据文档 ID。RISE 适配器在正常结束和轮次耗尽时都使用这份约定。入库时复用查询向量，避免为同一问题再次请求 embedding。

## 证据复用模式

将 `reuse_mode` 设为 `evidence` 时，模型通过 `read_evidence(question_ids)` 阅读同义问题关联的文档，并根据正文生成答案。工具合并重复文档，已显示过的正文保留文档引用和本次关联问题。

成功时模型返回 `answer` 和 `helpful_history_question_ids`。程序要求至少读过一篇证据，且有用问题 ID 必须来自已经读取的历史问题。实际展示第二页后，成功结果还必须附非空的 `evidence`，其中每个 ID 均须属于已读文档。仍无法作答时模型返回 `{"answer":null}`。两种模式都支持自动翻至下一页，以及对无效模型输出重试当前轮，最多三次重试。

## LNG 维护和去重

LNG 按证据组织历史问题。一个节点代表一个规范化、非空的证据 ID 集合，多道问题可以挂在同一节点上。边表示两个集合之间的直接严格包含关系。`node` 模式在同一节点内部判断问题是否同义。`one-hop` 还比较直接相连且证据恰好相差一篇的节点。两种方式都由调用方显式启动。[LNG 去重与调度设计](docs/edge_compaction.md)

已有证据组合新增问题时，只更新问题挂载。新证据组合通过集合大小分桶和文档倒排表缩小检查范围，寻找最大真子集和最小真超集。问题删空节点后，利用局部父子节点与全图可达性修复边，避免菱形图产生多余的传递边。

每次瘦身固定初始证据节点、直接边和使用统计。每个节点先完成一次内部任务：问题数不超过 25 时一个请求，超过时按稳定 ID 分块并行，然后只做一次跨块合并。单问题节点不请求模型；已知同义组只展示最高分代表，快照保存隐藏成员，节点合并前不永久删除子块成员。

一条边的两个端点内部任务完成后，该边即可加入公共并发池，不等待所有节点。边只处理一次，不额外添加两度比较；空端点边正常跳过。公共池默认 10，并优先调度问题数较多的就绪请求。关联边可以并发；可能影响在途快照的删除暂缓，收到结果后合并语义组再选两条。

模型返回同义成员的编号，程序校验后按冻结的使用频次排名。**公开分支的近期窗口为 200 次使用事件，每个同义组最多保留 2 条。** 使用事件包含入库和被查询实际采用。最近的 BRIGHT 218 题实验使用了窗口 400、每组保留 1 条的配置。公开分支的取值见 [scoring.py](ir_cache/scoring.py)。全部任务完成后，SQLite 一次提交删除、FIFO 清理和恢复凭据，再更新内存中的 LNG。

```bash
python3 -m ir_cache --config configs/answer.local.json compact --mode node --run-id node-001
python3 -m ir_cache --config configs/answer.local.json compact --mode one-hop --workers 10 --run-id hop-001
```

每次只执行一轮，不自动迭代到收敛。瘦身安排在实验阶段之间，期间暂停新的 query 和 put。当前一个缓存数据库由一个进程/实例管理；并行发生在公共池中的 LLM 请求，不是多个进程共同修改缓存。

SQLite 保存条目和向量；LNG 为内存派生结构，启动时从条目重建，运行中增量维护。后续规模评估再决定是否持久化图或引入专门的向量索引。旧库使用频次需先在副本中导入有来源的历史事件；不自动给未初始化条目补零。

## RISE 接入

需要真实回源时，适配器从指定的 RISE 仓库导入 `retrieval.py`、`tools.py` 和原始提示词，沿用其 Linux bubblewrap 沙箱。[适配所用的 RISE 版本](https://github.com/oahnuyz/baseline_RISE-BM25/tree/26fecbc14774b88b8a8a8cff1170041b3f1da2e3)

复用文档级 BM25、每子查询 top-1000、top-10 预览、100 字符片段、累积检索工作区、原始 read 与 bash 工具。按当前实验约定使用 100 次正常决策轮、可选一次强制最终回答，温度为 0；保留 3600 秒限制、level0 完整历史和单次输出上限 32000。历史 500 QA trace 使用的温度为 0.7，复用其结果时需保留这一配置差异。

适配中的明确变化：

- 最终一轮同时输出 JSON `answer` 和实际支持答案的文档路径；`answer` 保留 Explanation / Exact Answer / Confidence 格式。
- 原生最终回答轮和强制最终回答轮使用相同的证据输出要求，没有额外证据抽取 LLM 调用。
- 输出不可用时从当前模型轮重试三次，替代原 runner 的多层重试；真实失败消耗保留。
- 用适配层循环提供 trace 和检查点；检索、工作区累积及工具执行复用原实现。

证据路径必须属于已检索工作区并能映射回原始文档 ID。此检查能排除未知路径，不能机械证明 LLM 引用的内容确实支持答案；尤其 bash 可以以多种方式读取文本，不能把“文件已检索”当成“内容已被充分阅读”。

在 Linux 上接入时，需要 RISE 的 Python 环境、`bwrap` 和 `rg`。参考 [服务器配置示例](configs/server214.example.json)，将文档清单、RISE 仓库、索引和 `rg` 路径改为本机位置，并显式设置所需的 `cache.reuse_mode`。如需回放已有 baseline，可配置 [ReferenceBackend](ir_cache/adapters/reference.py)。它核对原问题和兼容性标识后返回保存的答案、证据、评分与成本。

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
