# T03 跨语言检索｜中文提问能找到英文证据吗？

> **用途：5 段固定候选的模型小实验。** [返回项目总入口](../README.md) · [全库语义检索的实际结果](试验矩阵验收.md#12-种方案的成绩)

**在这道 Self-RAG 题的 5 段候选中，两段标准证据分别排第 1、第 2。** 同一论文的标题摘要排第 3。两个支持段落的相似度为 0.6434 和 0.6217，摘要为 0.6174，第二名与第三名只差约 0.0043。

这次小实验给定了 5 段材料。T04 将搜索范围扩大到全库 2,858 段。用中文直接做语义检索，在 12 题中找齐了 7 题的证据。

[5 段排名和耗时](#本机实测结果) · [复现命令和文件位置](#复现命令) · [全库建索引](检索实验流程.md#p1-dense-全库索引与批量查询) · [总成绩](试验矩阵验收.md)

## 固定模型与输入输出

| 项目 | 核对结果 |
|---|---|
| 导出来源 | `Xenova/bge-m3`，revision `4de13258303883538bd53b696b452bf8099f0858` |
| 权重 | `model_int8.onnx`，568,456,694 字节，SHA-256 `a206e10e995aa2a833924bcd725ba5dd6c3425cd34bac3cf2b5677cd2a1c51d6` |
| 分词器 | `tokenizer.json`，17,082,821 字节，SHA-256 `6710678b12670bc442b99edc952c4d996ae309a7020c1fa0096dd245c2faf790` |
| 推理配置 | CPUExecutionProvider，权重 INT8，ONNX Runtime 1.32.0，tokenizers 1.0.0 |
| ONNX 输入 | `input_ids`、`attention_mask`，形状为 `[batch_size, sequence_length]` |
| ONNX 输出 | 只有 `last_hidden_state`，形状为 `[batch_size, sequence_length, 1024]` |
| 池化 | BGE-M3 稠密表示取首个 token，即 `last_hidden_state[:, 0, :]`，对应 `ENCODING["pooling"]="CLS"`；分词器 CLS 为 `<s>`、token id 0，运行时逐条检查输入首 token |
| 归一化 | 查询和文档都转为 float32，按行做 L2 归一化，再写入 `FAISS IndexFlatIP` |
| 长度 | 上限 8,192 tokens；超限时报错，不静默截断 |
| 会话 | `intra_op_num_threads=4`，`inter_op_num_threads=1`，关闭 CPU 内存 arena |

模型文件在加载前逐一计算 SHA-256。权重也可从 `models/bge-m3/parts/*.bin` 按文件名顺序重组；程序先写临时文件并校验摘要，通过后才原子替换 `model_int8.onnx`。本项目现有 136 个分片共 568,456,694 字节，重组摘要与上表一致。

## 冒烟用例

问题取自 [DEV-001](../data/retrieval/dev/DEV-001.json) 的中文独立查询，共 30 tokens：

> Self-RAG 取回一段材料后，怎样判断它对问题有没有帮助？又怎样判断生成的回答有没有依据？

程序从当前块库和 DEV-001 原文映射中选择前两个支持块，再加入三个已知不支撑该题必需要点的对照块。对照块用于检查语义相近、同一论文或术语重叠时是否会挤掉支持证据；它们并不宣称与主题完全无关。

| 角色 | 论文与原始行号 | tokens | 块 ID |
|---|---|---:|---|
| support | Self-RAG 194–232 | 284 | `selfrag:2-related-work:l194-232:c8800-9800:a204f2204a4b` |
| support | Self-RAG 264–275 | 270 | `selfrag:3-1-problem-formalization-and-overview:l264-275:c12000-13000:3f2d039ccb1e` |
| distractor | Reflexion 226–241 | 230 | `reflexion:1-introduction:l226-241:c4800-5800:672b9b91b2b1` |
| distractor | Self-Refine 1–25 | 278 | `selfrefine:unknown:l1-25:c0-1000:ca65e4a2d57f` |
| distractor | Self-RAG 1–23 | 288 | `selfrag:unknown:l1-23:c0-1000:98f90869856e` |

本次最长为 288 tokens，低于 8,192，截断数为 0。两个支持块分别对应 `last_hidden_state` 的 CLS 位编码结果，并与三个对照块一起进入同一个精确内积索引。

## 复现命令

若权重尚未从分片恢复，先执行第一条；第二条运行真实模型并保存完整 JSON：

```bat
cd /d E:\Myagent
.\.venv\Scripts\python.exe -X utf8 -m myagent bge-smoke --assemble-parts --output runs/ticket-03-bge-m3-smoke.json
.\.venv\Scripts\python.exe -X utf8 -m myagent bge-smoke --output runs/ticket-03-bge-m3-smoke.json
.\.venv\Scripts\python.exe -X utf8 -m pytest -q tests/test_bge_m3.py
```

JSON 报告位于本机 `runs/ticket-03-bge-m3-smoke.json`；`runs/` 被版本控制忽略，上表列出的块 ID、模型版本、查询指纹和耗时均在报告中保留。

## 本机实测结果

运行环境为 Windows 10（AMD64，8 个逻辑核）、Python 3.11.15。以下为一次真实模型运行，不是模拟向量成绩。

| 名次 | 相关性分数 | 角色 | 论文与行号 |
|---:|---:|---|---|
| 1 | 0.643416 | support | Self-RAG 194–232 |
| 2 | 0.621704 | support | Self-RAG 264–275 |
| 3 | 0.617420 | distractor | Self-RAG 1–23 |
| 4 | 0.575706 | distractor | Reflexion 226–241 |
| 5 | 0.515858 | distractor | Self-Refine 1–25 |

两个支持块都在前两名，但同论文的标题摘要在语义空间中排第三，说明紧邻支持文本的对照块仍可能需要后续候选校准，不能只看第一名。

向量核对结果：

- 查询和 5 个文档块的输出均为 1024 维 float32，全部有限、非零，L2 范数落在 1.0，查询范数为 1.0。
- 使用同一批向量时，`FAISS IndexFlatIP` 与直接 `docs @ query` 余弦的块 ID 名次完全一致。
- 两者最大绝对分数差为 `5.960e-08`，低于 `1e-6` 验收阈值。
- 查询重复编码一次的最大分量差为 `0.0`，本次 CPU 推理结果可重复。

时间和资源记录：

| 阶段 | 实测 |
|---|---:|
| 模型校验与加载 | 6.324 秒 |
| 查询分词 | 0.002 秒 |
| 5 个文档分词 | 0.010 秒 |
| 5 个文档真实编码（批大小 4） | 3.967 秒 |
| 首次查询编码 | 0.081 秒 |
| 热查询编码 | 0.089 秒 |
| 5 块 FAISS 搜索 | 0.000131 秒 |
| 热查询编码加 FAISS 搜索 | 0.089 秒 |
| 进程峰值常驻内存 | 1,161.0 MiB |

这些数字只说明模型能在本机完成跨语言向量检索和精确对照；本次只有 5 个块，搜索耗时很短，不能外推到 2,858 块全库，也不能代替完整开发集的检索质量或延迟统计。

## 失败诊断与恢复

- 缺少权重或分词器：CLI 返回非零状态，错误中列出缺失路径，并提示用 `bge-smoke --assemble-parts` 从现有分片重建，或按固定 revision 重新获取文件后重试。
- 文件损坏或版本不符：加载前摘要校验会同时打印期望与实际 SHA-256，不把错误文件送入模型。
- 分片不完整：重组摘要不符时删除临时文件，不发布半成品，并提示核对全部分片后重试。
- 输出异常：模型输入名、输出名、张量形状、1024 维、有限值和非零范数都有独立检查；失败信息包含异常值和重试方向。

## 与模拟结果分开

项目早先的 `myagent.faiss_benchmark` 使用 2,858 条 384 维随机向量测量索引行为。那组数字只验证 `IndexFlatIP`、HNSW 的排序和相对耗时，不包含 BGE-M3 推理，也不代表语义检索质量。本页表格全部标注为 `real_model_cpu_int8`，没有把模拟结果并入真实模型成绩。
