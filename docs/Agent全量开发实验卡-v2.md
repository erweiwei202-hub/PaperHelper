# 论文 Agent 全量开发实验卡 v2

[项目入口](../README.md) · [Spec v2](../.scratch/paper-agent-evaluation/spec.md) · [实验方案](Agent实验方案.md) · [评测集设计](Agent评测集设计.md)

2026-12-23 · **用户已确认运行。** 用户在确认 80 元人民币总费用授权后，明确要求完成 Spec 中所有 Agent 实验，不再缩为 16 轮 QA-pilot。本卡覆盖完整开发侧 Q 60、D 20、F 18、C 32、N 复用 C 32、M1 32；独立验证侧仍是 130 条占位模板，不伪造、不运行，也不把开发结果写成验证结果。

## 做出的实验

同一份 `data/agent_eval/development-draft-v1.json` 按集合筛选后分别运行；M1 使用 `data/agent_eval/m1-draft-v1.json`。130 条开发记录均保留 `pending_review`，本卡不把自动评分、AI 注释或待审草稿升级为人工批准。

| 卡 | 计划分母 | 配置与唯一处理 | 数据 | 主指标 | 辅助证据 |
|---|---:|---|---|---|---|
| Q | 60 轮 | `zq1` 最多搜索 1 次；`zq2` 最多搜索 2 次 | `main_qa` | 遵守动作或必要点的严格成功数/60 | 四轮全对数/15、覆盖、未审、失败、费用和延迟 |
| D | 20 例 | `zd0` 固定决策前状态 | `decision` | 首个动作被允许的数/20 | 每类/5、动作混淆和解释 |
| F | 18 例 | `zf0` 自然返回；`zf1` 只注入一个计划故障 | `fault` | 实际触发且完整恢复数/18 | 触发子集、未触发原因、自然失败、正确停止和费用 |
| C-8k | 32 轮 | `zc8a` A 对照；`zc8b` B 增强组合 | `long_context` | 严格成功数/32 | 六个观察点、证据回查、裁剪与实际预算 |
| C-16k | 32 轮 | `zc16a` A 对照；`zc16b` B 增强组合 | `long_context` | 严格成功数/32 | 同 C-8k，另报实际触发 |
| N-8k | 32 轮 | `zn8` B 加预算触发的旧对话模型摘要 | `long_context` 复用 | 严格成功数/32 | 触发数、摘要调用、摘要 Token、费用和延迟 |
| N-16k | 32 轮 | `zn16` B 加预算触发的旧对话模型摘要 | `long_context` 复用 | 严格成功数/32 | 同 N-8k |
| M1 | 每配置 16，合计 32 | `shared` 与 `slot` 固定历史写入策略 | M1 六对及四控制 | 配对严格成功和新增/持平/丢失 | 有效条件、来源轮、控制题和估计 Token |

**N 的实际口径**　`N` 仍是 B 的目录、回查和分字段记忆，但当完整可见历史加固定提示超过主模型可用输入预算时，先对最近三轮以外的旧对话调用同一模型生成结构化摘要。摘要单独写入模型请求和 `native_summary` 证据字段，只作为背景，不取得任何证据或 `chunk_id` 引用资格。触发、接受、失败、Token 和调用都保留；未触发时如实记录，不声称执行了摘要。

**共同固定条件**　20 篇论文、当前 2,858 块固定索引、P1-DR 前 20 重排到至多 5、同一提示词与工具、同一模型 `deepseek-v4.1-flash-1214`、相同 token 估算及缓存策略。每轮最多 6 次被测模型调用、2 次搜索、5 次工具调用、90 秒；测试模型、独立裁判和费用使用同一上限。裁判请求是独立会话、无处理身份和配对结果，但当前与主模型使用同一端点和模型，存在同模型裁判偏差。

**主比较与归因**　Q、F、C 在相同卡内配对；C 的 B 是完整增强组合，不能把差值归给回查或记忆中的单独一项。N 是同模型的原生摘要整体参考，不能替代 C 的预设 A/B 主比较。D 描述固定状态下的选择。M1 只比较窗口外记忆写入。所有失败、超时、漏跑和待审均保留在计划分母。

**允许结论**　可报告这些完整开发集合上的实际生成、工具动作、恢复、上下文、摘要和记忆结果，并精确说明有效分母、待审、失败、未触发和费用。不得声称人工批准题库、独立验证集成绩、统计显著性、跨模型泛化或单项模块的独立因果效果。

## 怎样复现

每个新 PowerShell 会话先只载入模型环境变量，不在公开文档或命令输出中写密钥：

```powershell
foreach ($n in @('PAPERHELPER_BASE_URL','PAPERHELPER_API_KEY','PAPERHELPER_MODEL')) {
  Set-Item Env:$n ([Environment]::GetEnvironmentVariable($n,'User'))
}
```

从项目根目录依次执行以下命令；每卡内 2 并发，卡间串行，避免重复载入权重造成内存竞争。单价按 2026-12-23 查询的 1 元/百万输入 Token、4 元/百万输出 Token，以 `1 CNY = 0.14911 USD` 换算；程序不抵扣缓存命中价。

```powershell
./.venv/Scripts/python.exe -m myagent.evaluation.agent_eval run --card Q --dataset data/agent_eval/development-draft-v1.json --mode live --run-id q-live-20261223-001 --approve-live --workers 2 --max-cost-usd 3.00 --input-usd-per-million 0.14911 --output-usd-per-million 0.59644
./.venv/Scripts/python.exe -m myagent.evaluation.agent_eval run --card D --dataset data/agent_eval/development-draft-v1.json --mode live --run-id d-live-20261223-002 --approve-live --workers 2 --max-cost-usd 0.60 --input-usd-per-million 0.14911 --output-usd-per-million 0.59644
./.venv/Scripts/python.exe -m myagent.evaluation.agent_eval run --card F --dataset data/agent_eval/development-draft-v1.json --mode live --run-id f-live-20261223-001 --approve-live --workers 2 --max-cost-usd 1.20 --input-usd-per-million 0.14911 --output-usd-per-million 0.59644
./.venv/Scripts/python.exe -m myagent.evaluation.agent_eval run --card C-8k --dataset data/agent_eval/development-draft-v1.json --mode live --run-id c8-live-20261223-001 --approve-live --workers 2 --max-cost-usd 1.20 --input-usd-per-million 0.14911 --output-usd-per-million 0.59644
./.venv/Scripts/python.exe -m myagent.evaluation.agent_eval run --card C-16k --dataset data/agent_eval/development-draft-v1.json --mode live --run-id c16-live-20261223-001 --approve-live --workers 2 --max-cost-usd 1.20 --input-usd-per-million 0.14911 --output-usd-per-million 0.59644
./.venv/Scripts/python.exe -m myagent.evaluation.agent_eval run --card N-8k --dataset data/agent_eval/development-draft-v1.json --mode live --run-id n8-live-20261223-001 --approve-live --workers 2 --max-cost-usd 1.00 --input-usd-per-million 0.14911 --output-usd-per-million 0.59644
./.venv/Scripts/python.exe -m myagent.evaluation.agent_eval run --card N-16k --dataset data/agent_eval/development-draft-v1.json --mode live --run-id n16-live-20261223-001 --approve-live --workers 2 --max-cost-usd 1.00 --input-usd-per-million 0.14911 --output-usd-per-million 0.59644
./.venv/Scripts/python.exe -m myagent.evaluation.agent_eval run --card M1 --dataset data/agent_eval/m1-draft-v1.json --mode live --run-id m1-live-20261223-002 --approve-live --workers 2 --max-cost-usd 1.50 --input-usd-per-million 0.14911 --output-usd-per-million 0.59644
```

八卡硬上限合计 `10.70 USD`，约为 `71.75 CNY`；另有约 `0.054 USD` 的失败诊断费用，合计仍低于 80 元授权。预算耗尽时保留失败与证据，不自动增加上限；若需续跑，只对同一 run 使用 `--resume`，不覆盖旧运行。

**运行前提**　Live 前必须完成固定 BGE-M3 向量索引与 BGE reranker INT8 权重校验，并用真实 P1-DR 返回非空块和资源身份。前置检查不是替代正式运行。程序摘要或资源摘要变化时另开 run，不篡改旧记录。

## 结果放在哪里

每卡位于 `runs/paper-agent/<card>/<run_id>/`：

- `manifest.json`、`plan.json`、`budget.json`：模型、配置、计划分母、程序/数据/资源指纹和费用账本。
- `raw/`：每个配置下完整会话、逐次模型请求、工具原始/可见结果、建议尝试和追溯事件。
- `reviews/`：匿名映射、逐题评审、独立裁判原始响应及待审原因。
- `reports/units.jsonl`：逐配置逐单位的动作、证据、未审、严格成功、费用和原始证据位置。
- `reports/summary.json`、`reports/pairs.json`：保留计划分母、指标、失败与配对的新增/持平/丢失。

独立验证侧模板位于 `data/agent_eval/evaluation-template-v1.json`，当前没有运行结果，也没有冒充正式题库。最终成绩文档从 `进度.md` 链接，并在每卡结束后回填运行号、有效数、待审、失败、配对和实际费用。

## 怎样检测

每卡完成后在项目根目录执行：

```powershell
./.venv/Scripts/python.exe -m myagent.evaluation.agent_eval verify --run-dir runs/paper-agent/<card>/<run_id>
```

通过标准：`status=ok`；计划单位无重复/遗漏；所有已计分原始请求、尝试和裁判可回查；程序、数据、题库和资源摘要一致；同题分母、逐题明细、汇总与配对可由存档离线复算且零模型调用。失败、缺失、待审和未触发故障必须显式保留，不能为得到整分母结果而删除。

开发代码验收另行执行：

```powershell
./.venv/Scripts/python.exe -m pytest tests/agent tests/evaluation/test_agent_eval_v2.py tests/experiments/test_agent_evaluation.py -q -rs
```

## 怎样共同修正

先按同一批排名完成已存储结果的规则与语义检测。用户要求共同校准时，展示原题、可见原文、现有标注、裁判建议与试算影响，逐项裁决后再发布新版本；旧版、原裁判和变化记录保留，并按同一批题目重算。修改题面、证据、配置、模型、提示词、索引或程序后只能另开新 run，不能把新结果回写成旧卡。

