# 全量 AI 证据复核报告

- 划分：`dev`
- 规则版本：`evidence-review-v1`
- 复核版本：v2
- 候选池版本：`4c9930593a845bdefccb2ac839a0fb82fec411e53f5bd1f936a2e047100d518e`
- 源标注版本：v2
- 等价证据提案版本：v1
- 实际人工复核：0（本报告全部为 AI 标注，不声称人工盲审）

## 计数

| 指标 | 数量 |
|---|---:|
| 当前分母题块对 | 596 |
| 支持 | 62 |
| 已审无支持 | 534 |
| 待判定 | 0 |
| 待审 | 0 |
| 过期待重审 | 0 |
| 复用旧逐项记录 | 0 |
| 新逐项复核 | 596 |
| 相对 v2 改判 | 23 |
| 冲突已裁决 | 0 |
| 等价证据提案 | 7 |
| 与已确认判例一致 | 2 |
| 与已确认判例差异 | 0 |

## 覆盖率

- 原池题块对：596
- 原池完成逐项复核：596
- 原池逐项复核记录：596
- 新增候选：0
- 最终完成覆盖率：100.00%
- 逐项记录覆盖率：100.00%

## 逐题统计

| 题号 | 分母 | 支持 | 无支持 | 待判 | 待审 | 过期 | 复用 | 新审 | 改判 | 等价提案 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DEV-001 | 44 | 8 | 36 | 0 | 0 | 0 | 0 | 44 | 2 | 2 |
| DEV-002 | 58 | 4 | 54 | 0 | 0 | 0 | 0 | 58 | 0 | 0 |
| DEV-003 | 36 | 2 | 34 | 0 | 0 | 0 | 0 | 36 | 0 | 0 |
| DEV-004 | 51 | 2 | 49 | 0 | 0 | 0 | 0 | 51 | 1 | 1 |
| DEV-005 | 61 | 4 | 57 | 0 | 0 | 0 | 0 | 61 | 1 | 1 |
| DEV-006 | 50 | 7 | 43 | 0 | 0 | 0 | 0 | 50 | 0 | 0 |
| DEV-007 | 54 | 1 | 53 | 0 | 0 | 0 | 0 | 54 | 0 | 0 |
| DEV-008 | 44 | 4 | 40 | 0 | 0 | 0 | 0 | 44 | 1 | 0 |
| DEV-009 | 50 | 8 | 42 | 0 | 0 | 0 | 0 | 50 | 1 | 1 |
| DEV-010 | 43 | 5 | 38 | 0 | 0 | 0 | 0 | 43 | 4 | 1 |
| DEV-011 | 49 | 14 | 35 | 0 | 0 | 0 | 0 | 49 | 11 | 0 |
| DEV-012 | 56 | 3 | 53 | 0 | 0 | 0 | 0 | 56 | 2 | 1 |

## 改判样例

- `DEV-001/selfrag:1-introduction:l149-166:c5600-6600:3adc3a63897d`：[] → ['F2']；短引：self-assessment of whether the output is supported by the passage；理由：块内明确写模型对输出是否得到段落支持作自我评估，直接对应 F2。
- `DEV-001/selfrag:1-introduction:l52-68:c3200-4200:aa054999da78`：[] → ['F1']；短引：SELF-RAG concurrently processes multiple retrieved passages, evaluating their relevance；理由：块内说明 SELF-RAG 会并行处理检索段落并评估其相关性，直接对应 F1；后文只提事实性和整体质量，未说回答与材料的支持关系。
- `DEV-004/promptbench:unknown:l289-310:c6400-7400:e7f98fdc9a1e`：[] → ['F1']；短引：PromptBench comprises a wide array of tasks, currently supporting diverse challenges across 12 tasks；理由：块内明确写出 PromptBench 当前支持跨 12 种任务的多样挑战，支持 F1；块尾在 22 个公开数据集之前截断，F2 未出现。

## 待判定样例

- 无

## 等价证据提案

- `DEV-001/selfrag:1-introduction:l149-166:c5600-6600:3adc3a63897d`：[] → ['F2']；短引：self-assessment of whether the output is supported by the passage；理由：块内明确写模型对输出是否得到段落支持作自我评估，直接对应 F2。
- `DEV-001/selfrag:1-introduction:l52-68:c3200-4200:aa054999da78`：[] → ['F1']；短引：SELF-RAG concurrently processes multiple retrieved passages, evaluating their relevance；理由：块内说明 SELF-RAG 会并行处理检索段落并评估其相关性，直接对应 F1；后文只提事实性和整体质量，未说回答与材料的支持关系。
- `DEV-004/promptbench:unknown:l289-310:c6400-7400:e7f98fdc9a1e`：[] → ['F1']；短引：PromptBench comprises a wide array of tasks, currently supporting diverse challenges across 12 tasks；理由：块内明确写出 PromptBench 当前支持跨 12 种任务的多样挑战，支持 F1；块尾在 22 个公开数据集之前截断，F2 未出现。

## 已确认判例差异

- `DEV-001/selfrag:1-introduction:l149-166:c5600-6600:3adc3a63897d`：结论=一致；确认=['F2']；T16=['F2']
- `DEV-001/selfrag:1-introduction:l52-68:c3200-4200:aa054999da78`：结论=一致；确认=['F1']；T16=['F1']

## 限制

- 本报告只记录 AI 逐项复核，实际独立人工盲审为 0。
- 判断仅依据块内可见正文；截断内容不作跨块补全。
- 等价证据提案保存在独立 sidecar，未修改 v2 候选池或标注快照。
