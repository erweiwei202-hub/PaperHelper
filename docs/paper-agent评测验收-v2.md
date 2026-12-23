# 论文 Agent 评测与记忆实验离线验收 v2

[项目入口](../README.md) · [Spec v2](../.scratch/paper-agent-evaluation/spec.md) · [QA-pilot 实验卡](Agent通用探索卡-QA-pilot.md) · [M1 实验卡](Agent记忆实验卡-M1.md)

2026-12-23。本文记录 Spec v2 第 1 至 5 阶段的**离线开发验收**，不是真实模型或独立人工盲审结果。题库 16 条通用记录和 M1 的 16 条记录仍全部为 `pending_review`；经用户逐卡确认模型、预算和范围后，才能按实验卡进行正式 live 测量。

## 1. 做出了什么

离线固定响应、本地分块工具、匿名固定裁判和可恢复编排已走通 QA-pilot 的 4 组 16 轮与 M1 的 2 配置各 16 轮；它证明数据隔离、执行、评分、恢复和复算正确，不能回答真实模型的表现或真实成本。

### 数据与成绩

QA-pilot 使用 `data/agent_eval/pilot-qa-draft-v3.json`：4 组各 4 轮，共 16 轮；其中 10 个应答轮包含 27 个必要项、3 个补充项，另有 2 轮澄清、2 轮能力说明、1 轮越界和 1 轮缺证；18 处证据绑定已通过论文归属、行号、原句和版本检查。本次计划 16、完成 16、执行失败 0、缺失 0、计分待审 0，实际计分分母 16。这里有别于题目的审核状态：题面本身仍是 16/16 `pending_review`。

| QA-pilot 配置 | 严格成功率 | 四轮全对会话 | 语义要点覆盖率 | 补充项覆盖 | 论断支持 | 有效分母 |
|---|---:|---:|---:|---:|---:|---:|
| `slot`（上下文 B） | 13/16 = 81.25% | 2/4 = 50.00% | 9.0833/10 = 90.83% | 1/3 = 33.33% | 34/34 = 100.00% | 16/16 |

3 个严格失败轮为 `qa-dev-01-r1`（必要项 1/3）、`qa-dev-01-r4`（1/2）和 `qa-dev-12-r1`（3/4），失败原因均为遗漏或错了必要要点。10 个应答轮的引用均有效且不缺引用。28 次“模型调用”和 12 次搜索均来自离线替身，服务返回用量不可得，真实外部调用为 0，费用保持 `null`。

M1 使用 `data/agent_eval/m1-draft-v1.json`：6 对固定历史、12 个配对目标轮和 4 个控制题；每个配置计划及完成 16、失败 0、缺失 0、计分待审 0，两个配置合计有效 32 个目标轮。两侧末问与最近三轮逐字相同，关键历史条件位于窗口外。

| M1 配置 | 严格成功率 | 配对成功 | 单侧成功 | 缺条件澄清 | 明确条件作答 |
|---|---:|---:|---:|---:|---:|
| `shared`（重建共享键基线） | 4/16 = 25.00% | 0/6 = 0.00% | 0/12 = 0.00% | 2/2 = 100.00% | 2/2 = 100.00% |
| `slot`（分字段候选） | 16/16 = 100.00% | 6/6 = 100.00% | 12/12 = 100.00% | 2/2 = 100.00% | 2/2 = 100.00% |

配对结果为新增 6 对、双过 0 对、双败 0 对、丢失 0 对，配对文件排除 0 对；12 个目标单元改善、4 个控制单元持平。按阶段诊断，`shared` 的 12 个配对目标轮在写入阶段已丢失必要条件，`slot` 的条件保持和首请求完整均为 12/14；4 个需要按最后更正反转答案的单元中，`slot` 更新 4/4、`shared` 0/4，两组“误用旧值”均 0/4（`shared` 多为澄清而未作答，不等于记住了更正）；最终证据命中为 2/14 对 14/14，缺引对应轮为 12/14 对 0/14。控制题单列，不混入 6 对主指标。

离线估算输入量为 `shared` 35,247 与 `slot` 97,517，后者增加 176.67%；该数字是字节估算而非服务用量，且费用未知。M1 拟进入自然长对话的 20% Token 门槛因此不能按本次数据判定为通过；建议在 live 前先确认用量口径和预算，不能据这组固定响应直接扩题或宣称真实收益。

### 一条失分怎样追到证据

取 `qa-dev-01-r1`。原问是“Self-RAG 的核心贡献是什么？”，实际回答只有“结合检索与自我反思，提高语言模型回答的质量与事实性。”。裁判检查完整回答而非只看 `claims`：第一项必要点覆盖，另外两项“根据需要自主检索”和“用反思标记评价检索段落及自身生成内容”缺失，故覆盖 1/3、严格失败；它引用 `selfrag:unknown:l250-266:c11200-12200:7c28ccee0cc9`，该引用经本轮可见正文验证，缺项不是错引。

从 `reports/units.jsonl` 搜索 `qa-dev-01-r1`，可由 `evidence_links` 定位 `raw/slot/sessions/s01.json` 中的 `a-qa-dev-01-r1-01` 与 `raw/slot/traces/s01.jsonl`；再在 `reviews/map.json` 搜索该题，得到盲审号 `blind-74c12484aa9105da`，在 `reviews/decisions/blind-74c12484aa9105da.json` 查看逐点理由。该决定同时保留 `raw_decision`、`decision`、裁判来源和样例摘要。

### 来源与复核量

生成来源为 `offline_fixed_response`，检索为 `offline_local_chunk_index`，裁判为 `offline-semantic-judge-v1`。报告字段 `review_accounting.ai_reviewed` 为 16/16（QA）和 32/32（M1），但来源是离线固定判例，不是模型裁判；人工抽查、争议裁决分别为 0，题库逐题裁决也为 0。服务 Token、延迟和费用不能由离线替身推得；延迟只反映本机固定流程，费用保持未知，不能补零。本地 HTTP 协议桩只验证工具回填、匿名裁判、`max_tokens`、硬费用上限、未知用量和超时处理，未产生 live 成绩。

## 2. 怎样复现

环境为项目根目录 `E:\Myagent`、PowerShell 和已有 `.venv`。本轮没有新增依赖。下列命令不会覆盖已验收目录：`qa-check` 与 `m1-check` 已存在，原样重跑必须使用 `--resume`；`score` 只写新的 `reports/versions/recalc-*`。

~~~powershell
./.venv/Scripts/python.exe -m myagent.evaluation.agent_eval run --card QA-pilot --dataset data/agent_eval/pilot-qa-draft-v3.json --mode offline --run-id qa-check --resume
./.venv/Scripts/python.exe -m myagent.evaluation.agent_eval score --run-dir runs/paper-agent/QA-pilot/qa-check
./.venv/Scripts/python.exe -m myagent.evaluation.agent_eval verify --run-dir runs/paper-agent/QA-pilot/qa-check
./.venv/Scripts/python.exe -m myagent.evaluation.agent_eval verify --run-dir runs/paper-agent/QA-pilot/qa-check --report-dir runs/paper-agent/QA-pilot/qa-check/reports/versions/recalc-001

./.venv/Scripts/python.exe -m myagent.evaluation.agent_eval run --card M1 --dataset data/agent_eval/m1-draft-v1.json --mode offline --run-id m1-check --resume
./.venv/Scripts/python.exe -m myagent.evaluation.agent_eval score --run-dir runs/paper-agent/M1/m1-check
./.venv/Scripts/python.exe -m myagent.evaluation.agent_eval verify --run-dir runs/paper-agent/M1/m1-check
./.venv/Scripts/python.exe -m myagent.evaluation.agent_eval verify --run-dir runs/paper-agent/M1/m1-check --report-dir runs/paper-agent/M1/m1-check/reports/versions/recalc-001
~~~

`run --resume` 读取现有清单、计划、会话存档、追踪和预算记录，只补未完成项；已完成运行复用完成结果。`score` 只读存档、评审与题库，重新计算逐题和汇总，不改写初始报告；`verify` 从计划、原始存档和裁决完整复算并核对摘要、分母、身份和跨配置隔离。此前两次 `score` 均报告 `model_calls: 0`。

要让另一台环境或新目录从零重建，请改用未占用的运行号，例如 `qa-repro-01` 和 `m1-repro-01`，去掉 `--resume`，并把后续 `--run-dir` 改成对应新路径。首次运行会在调用前校验题库、划分、证据和评分字段隔离，终端应显示 QA 计划 4 组/16 轮/10 应答轮/27 必要项/3 补充项，M1 计划 6 对/4 控制/32 个配置单位；本机实测终止计数均为完成数等于计划数、失败 0、缺失 0。

本次身份可在清单核对：运行目录中的 `inputs/dataset.json` 是执行快照，`inputs.dataset_content_sha256` 对 QA 为 `72620684...`、对 M1 为 `52204e80...`；共同程序清单 `program.name=paper-agent-evaluation-spec-v2`，摘要 `4904363e...`。实际首次执行使用 `--run-id qa-check`、`--run-id m1-check`，未传 `--approve-live`。

## 3. 结果在哪里

本次结果以 `runs/paper-agent/` 下的两个最终目录为准；旧的 `qa-debug-final`、`m1-debug6` 是源码冻结前诊断，不作为本报告证据。

| 要查看的内容 | 位置与定位字段 |
|---|---|
| QA 成绩、分母、成本与来源 | `runs/paper-agent/QA-pilot/qa-check/reports/summary.json`；看 `configs.slot`、`review_accounting`、`report_digest` |
| QA 逐题明细 | `runs/paper-agent/QA-pilot/qa-check/reports/units.jsonl`；搜索 `unit_id`，查看 `strict_success`、`required_covered/total`、`failure_reasons`、`evidence_links` |
| M1 两配置成绩与诊断 | `runs/paper-agent/M1/m1-check/reports/summary.json`；看 `configs.shared/slot.memory_update` |
| M1 配对得失 | `runs/paper-agent/M1/m1-check/reports/pairs.json`；看 `unit_comparison` 与 `memory_pairs` |
| 逐轮请求、工具和回答 | `raw/<config>/sessions/*.json`、`raw/<config>/traces/*.jsonl`；按 `attempt_id` 搜索，查看 `model_requests`、工具原始/可见返回、`answer`、`claims`、`citations` 和 `usage` |
| 匿名评审与人工记录 | `reviews/map.json` 用 `unit_id` 找 `review_id`；再查 `reviews/decisions/`、`samples/`、`manual_checks.json`、`adjudications.json` |
| 身份、隔离和预算 | `manifest.json`、`plan.json`、`budget.json` 与 `inputs/dataset.json` |
| 独立复算版本 | `reports/versions/recalc-001/`；与初始报告分别保存，摘要分别为 QA `2476f3c3...` 和 M1 `aec83227...` |

初始报告摘要为 QA `aa62f60d2e1b964f3762bde2024a683ed398752cf17837bd35637ed640c168a1`、M1 `6321284afaa8325c52827000791d115c10ee09f9d3e7a4803dbcf0690cca9290`。`verify` 会随程序源码摘要变化拒绝旧运行复核，因此改动任何纳入程序清单的源码后，应换新运行号重跑，不能继续把本报告称作当前源码的验收结果。

## 4. 怎样检测

本轮检测命令从项目根目录执行：

~~~powershell
./.venv/Scripts/python.exe -m compileall -q myagent
./.venv/Scripts/python.exe -m pytest tests/agent/test_agent_memory.py tests/evaluation/test_agent_eval_v2.py tests/experiments/test_agent_evaluation.py -q -rs
./.venv/Scripts/python.exe -m pytest tests/agent tests/evaluation/test_agent_eval.py tests/llm -q -rs
./.venv/Scripts/python.exe -m pytest -q -rs
git diff --check
~~~

实测为编译通过；本轮新增测试 23 passed；关联执行、评测和模型客户端 97 passed；全套 471 passed、2 skipped、0 failed。两项跳过是既有本地缺 BGE-M3 INT8 ONNX 权重与 opus-mt-zh-en 权重，与离线验收无关；准备对应权重后重跑原命令即可。QA 与 M1 的初始报告、独立复算版本均 `verify status=ok`，分别核对 16 和 32 个计划单位。

新增测试覆盖：题库计数与项目划分、跨集证据和错误原句拒绝、执行状态与首个合规完成尝试、预算与时间合规、完整回答逐句陈述审计、缺字段保持待审、人工裁决优先、禁止身份与成本泄漏、旧题兼容；还覆盖重复复算、伪造摘要、缺失历史、重复题号、跨配置串话，以及两次中断后的续跑。协议桩测试在 `tests/experiments/test_agent_evaluation.py`，验证真实客户端接口形状、工具结果回填、裁判独立调用、输入输出用量分列、未知用量、未知价格、硬费用上限和超时；它不访问外部服务，不构成 live 验收。

若 `run` 报目录已存在，保留现有目录并加 `--resume`；若报来源身份变化，核对清单中的题库、资源、配置与程序摘要，换新运行号重跑；若 `verify` 指出具体题号或文件，先按提示保留该目录和失败输入，再从清单定位原始记录，禁止覆盖旧版。`verify` 通过表示存内数据自洽，不代表题目已经人工批准或成绩具备外部效度。

## 5. 怎样共同修正

当前没有可据以发布正式新版本的逐项裁决。16 条 QA 记录与 16 条 M1 记录都应先由用户逐题核对原题、原文位置、现有必要/补充要点和证据绑定。共同校准时，一次展示一题的原文、当前标注、拟改内容与对受影响轮次/配对的试算影响；用户逐项裁决后，把决定写入 `reviews/adjudications.json` 或生成新题库版本，保留原裁判和旧运行。需要新分析时另立卡，不修改本报告依赖的初始卡、问题、主指标或原始证据。

待确认项是两张实验卡中的 live 范围：模型快照与采样参数、独立裁判会话及是否要求另行指定不同模型、服务输入/输出 Token 单价、美元费用上限、允许运行轮次与失败后的重试/评审范围。当前 CLI 的真实裁判使用独立客户端会话和提示词，但与被测模型共用 `PAPERHELPER_BASE_URL`、`PAPERHELPER_API_KEY`、`PAPERHELPER_MODEL`；若需要不同模型或端点，须先补配置和接口桩验证。QA-pilot 的 live 必须显式传 `--approve-live`、费用上限和两端单价；M1 另受 32 个目标轮首轮最多 192 次被测模型调用约束。上述确认完成前，本轮交付只支持离线开发结论。
