# 开发验证记录

## 本轮主流程重构（2026-11-13）

修改前先归档主流程 Git 提交 `364739f`；修改前 51 项离线测试通过。没有启动新实验，没有调用真实模型服务，没有安装系统依赖或修改服务器。

修改后 **97 项离线测试全部通过**。执行时同时拦截 `socket.socket.connect` 和 `HTTPTransport.post`，禁止网络及真实模型 HTTP 调用；固定样例 demo 也在临时目录内验证并自动清理。

```bash
python3 -B -m unittest tests.test_cache tests.test_cache_metrics tests.test_boundaries tests.test_compaction tests.test_lng tests.test_rise_adapter tests.test_usage tests.test_scoring tests.test_reference -v
```

本轮新增/更新覆盖：

- Cache 有用 ID 缺失、未读、重复、失败输出字段的严格校验与初次加三次重试；成功读取状态、共享文档归因、断点计数幂等。
- 入库计数与条目事务、200 个 ID 的 FIFO、删除不补窗/不转移历史、重启恢复、历史导入校验及回滚。
- p/q 组内归一化、D/κ 端点、全局 n、零分母回退、近期优先同分规则、冻结统计上重算新组。
- 固定边遍历、孤立/单问题跳过、长节点不阻塞无关边、关联边并发与合并后选留、空端点不补两度比较。
- 25 个一块、单次不限大小的最终合并、隐藏成员完整展开、每组保留两条、问题及证据不重写。
- 公共请求池上限、大请求优先、退避释放槽位、相同输入有限重试、不自动重置耗尽窗口。
- 成功任务/完整响应复用、条目和 usage 双 revision 冲突、最终提交后图更新中断恢复、无删除完成也幂等。
- baseline 答案/评分/成本/耗时统一复用、Cache 命中不复用、缺失/不兼容真实回退、配置文件缺失路径、未知费用保留 null。

测试采用标准库与模拟传输，无依赖安装。未在历史冻结库上运行新流程，未执行日志补计、真实 RISE、线上去重或评分。这些测试不能替代真实模型语义准确性和吞吐验证。

主流程 prompt 保留收紧版语义约束，改动范围为有用归因字段、同义组输出、短编号及跨分组说明。方案三单独保存于 `docs/frequency_scheme3_alternative.md`，当前不启用。

以下为归档前已有的历史验证记录，仅用于追溯，不代表新按边方案的实际模型效果。

---

# 开发验证记录

验证范围是本地 demo 与适配接口，没有执行 51 万文档上的正式 RISE 问答实验。

## 自动测试

命令：`python3 -m unittest discover -v`

结果：**41 项测试通过**。主要覆盖：

- LNG 在多种插入、删除顺序下，与全量集合包含关系计算的 Hasse 图一致。
- 菱形结构删除、证据组合复用、双向一度邻居和候选集合并行分组。
- 第一页成功不入库、第二页成功入库、冷启动回退、五页上限与相似度筛选。
- 文档全文读取、同会话去重及本次参数范围内的关联问题。
- 不可用输出三次重试、失败后回退、失败请求 token 保留、已完成工具不重做。
- 请求恢复、put 幂等、并行去重、删空中心跳过、去重保留原始证据集合。
- 数据库删除已提交而图更新尚未完成时的恢复。
- 未知 usage 与真实零消耗区分、外部 RAG 汇总 token、原始请求上下文快照。
- RISE 同轮支持证据输出、路径映射、最终轮重试和强制最终回答路径。

RISE 单元测试注入了模拟工具，不等同于完整原生 RISE 联调。

## 本地真实模型冒烟测试

API：`http://127.0.0.1:18081`。

请求模型：`doubao-embedding-vision`、`deepseek-v4-flash`。

响应版本：`doubao-embedding-vision-251215`、`deepseek-v4-flash-ga-260731`。

核心源码指纹：`01c757fae87026a56221cfd63142c46e6a4f21bb8de5b8b0a291098d0e668c7e`。

| 项目 | 观测结果 |
| --- | --- |
| embedding 协议 | `/v1/embeddings`，单条多模态文本输入，2048 维 |
| 冷启动 | 调用样例 RAG 并保存一条 cache |
| 后续问题 | Cache 第一页读取证据后成功回答 |
| 回答 | `12 March 2025` |
| LNG 瘦身 | 4 条记录减少到 2 条，保留两个不同问题 |
| 去重失败批次 | 0 |
| 命中问答已知 token | 2194，含查询 embedding 和两轮 Chat |
| 去重已知 token | 468 |

这里使用两篇固定样例文档。embedding、Cache 推理和 LNG 去重是真实模型调用，RAG 回退是明确标记的固定样例。该结果用于验证控制流程和 API 兼容性，不代表正式数据上的准确率或收益。

完整结果及 trace 位于 `runs/final-live-smoke/`，摘要为 `runs/final-live-smoke/summary.json`。离线 CLI 冒烟测试输出位于 `runs/final-offline-smoke/`。

## 服务器只读核验

- SSH 连接成功。
- `documents.jsonl` 与 `doc_ids.json` 均有 511,959 个唯一 ID，集合及排列顺序一致。
- 抽查 6 篇文档，文件可读且 SHA256 匹配。
- 现有 BM25 索引参数：`k1=1.5`、`b=0.75`，文档级索引。
- 已确认 `/home/ZhangYunhao/rise/.venv/bin/python`、`/usr/bin/bwrap` 和 `/home/ZhangYunhao/rise/tools/rg` 存在。
- 没有修改服务器代码、语料或索引，也没有安装系统依赖。

后续需要在服务器上验证原生 RISE 全流程，再确定负载、相似度阈值、瘦身时机与正式实验口径。
