# T05 混合检索｜合并两份排名，前五能多找齐几题？

> **用途：12 题混合检索实现与探索记录。** [返回项目总入口](../README.md) · [T11 召回方法实验卡](T11正式实验方案.md#卡-2召回方法与融合)

**中文直接取前五时，Hybrid 找齐 5/12 题，BM25 找齐 3/12 题，Dense 找齐 7/12 题。** 在同一批问题上，混合检索比关键词检索多找齐 2 题，比单用语义检索少找齐 2 题。给混合结果加上重排后，找齐的题数升到 7 题。

Hybrid 先从关键词和语义搜索各取最多 20 段，再根据两份排名合成一份新榜单。第 7 题含三个答案的段落在语义检索排第 1，合并后排第 8，重排又把它提到第 1。只给回答模型看前五段时，这个差别就会影响它能用到哪些证据。

[查看第 7 题原始两路排名](../data/retrieval/pilot-evidence-agent-v2/runs/retrieval/p1-hybrid-3818bd9ed396/questions/DEV-007.json) · [运行命令](#批量入口) · [总成绩表](试验矩阵验收.md) · [复制命令复算](试验矩阵验收.md#复制命令复现这张表) · [检测与逐题明细](检索评分报告.md)

## 手算与同分规则

一路中的第一个不同块名次为 1；同一路重复出现的块只采用首次名次；缺席一路的贡献为 0。单块融合分数为：

```text
RRF(chunk) = sum(1 / (60 + rank_channel))
```

当前实现按等权相加，因此两路都出现时与官方 RRF 公式一致，单路出现时保留该路原始贡献。排序依次使用：

1. `fusion_score` 降序；
2. 两路中最好的单路名次升序；
3. `chunk_id` 字典序升序。

手算 A/B/C 与 B/D/A：

| 块 | Dense 名次 | BM25 名次 | 贡献 | 融合分数 | 融合名次 |
|---|---:|---:|---|---:|---:|
| B | 2 | 1 | `1/62 + 1/61` | 0.032522475 | 1 |
| A | 1 | 3 | `1/61 + 1/63` | 0.032266459 | 2 |
| D | 缺席 | 2 | `0 + 1/62` | 0.016129032 | 3 |
| C | 3 | 缺席 | `1/63 + 0` | 0.015873016 | 4 |

每题结果同时保存融合前 20、完整并集和前 20 外的截断项。每个块记录两路原始分数、原始名次、各路贡献、融合分数、融合名次及是否留在前 20，便于不调用实现代码独立复算。

## 批量入口

```bat
cd /d E:\Myagent
.\.venv\Scripts\python.exe -X utf8 -m myagent retrieve-batch --method hybrid --split dev --from-id DEV-001 --to-id DEV-012 --output-dir runs/retrieval --dense-dir .cache/dense --model-dir models/bge-m3
```

运行目录为 `runs/retrieval/<运行 ID>/`，`questions/<题号>.json` 保存：

- 有效查询、查询快照、语料、BM25 与 Dense 索引版本；
- `channel_status`：Dense 和 BM25 各自成功、成功空或失败，错误不混在一起；
- `fusion.union`、`fusion.top20`、`fusion.truncated` 与稳定同分规则；
- `candidates` 与 `direct_top5`，包含原文、论文、行号、出处、原始分数和贡献；
- 单路回退时的实际候选，以及仍需重试的 `completed_degraded` 状态。

单通道失败时保留另一路结果供诊断，并把该题标为 `completed_degraded`。降级题计入待补，不当作两条通道均成功的正式组合；重试成功后会追加 `attempts.jsonl`，汇总仍按题号去重。两路均失败才记为 `failed`。单题查看入口为：

```bat
cd /d E:\Myagent
.\.venv\Scripts\python.exe -X utf8 -m myagent search "Self-RAG 怎样判断检索材料有没有帮助？" --mode hybrid --limit 5
```

## 12 道 P1 实测

2026-12-21 使用固定 BGE-M3 CPU INT8 索引和现有 BM25 索引运行 `p1-hybrid-de26fcccfbd1`。计划 12 题，完成 12、成功空结果 0、通道降级 0、失败 0、待补 0；再次执行处理 0 题、复用 12 题。运行版本为 `de26fcccfbd10ee0c2133b5520bddedbda9a1bae99bb762be37b73dc6187a5ac`。

| 题号 | 状态 | 完整并集 | 前 20 外截断 | 首位论文 | 首位 RRF | Dense 名次 | BM25 名次 |
|---|---|---:|---:|---|---:|---:|---:|
| DEV-001 | completed | 29 | 9 | selfrag | 0.030679157 | 10 | 1 |
| DEV-002 | completed | 31 | 11 | rap | 0.031746032 | 3 | 3 |
| DEV-003 | completed | 25 | 5 | anytool | 0.032522475 | 1 | 2 |
| DEV-004 | completed | 28 | 8 | promptbench | 0.032002048 | 3 | 2 |
| DEV-005 | completed | 37 | 17 | osworld | 0.029286927 | 2 | 16 |
| DEV-006 | completed | 20 | 0 | webarena | 0.016393443 | 1 | 缺席 |
| DEV-007 | completed | 33 | 13 | osworld | 0.031778058 | 5 | 1 |
| DEV-008 | completed | 31 | 11 | swebench | 0.032522475 | 2 | 1 |
| DEV-009 | completed | 35 | 15 | selfrefine | 0.032258065 | 2 | 2 |
| DEV-010 | completed | 30 | 10 | reflexion | 0.032786885 | 1 | 1 |
| DEV-011 | completed | 38 | 18 | selfrefine | 0.027212144 | 14 | 13 |
| DEV-012 | completed | 36 | 16 | swebench | 0.032002048 | 3 | 2 |

DEV-001 的首块在 Dense 排第 10、BM25 排第 1，融合后升到第 1，说明同一块可以靠另一路名次进入前列；DEV-006 的 BM25 成功返回空列表，Hybrid 沿用 Dense 顺序。

12 题在线热查询（首题加载模型后）的阶段耗时中位数 / P95 为：查询编码 62.46 / 84.26 ms，FAISS 搜索 1.44 / 1.84 ms，BM25 搜索 272.32 / 298.43 ms，RRF 融合 0.20 / 0.28 ms，端到端 324.68 / 379.71 ms。首题模型与索引加载合计 7,368.09 ms。12 题 P95 只作小样本诊断。

`runs/ticket-05-direct-matrix.json` 对账三路直接截取：BM25、Dense、Hybrid 各 12 题，共 36/36 个计划组合；逐题确认查询、语料指纹、前 20 候选和前 5 截取一致，并保存每份结果摘要。`runs/ticket-05-hybrid-verification.json` 记录 RRF 手算、重复块、截断与续跑检查。
