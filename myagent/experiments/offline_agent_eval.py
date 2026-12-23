"""论文 Agent 评测使用的离线固定模型、本地检索和确定性裁判。"""

from __future__ import annotations

import copy
import json
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from myagent.agent.context import MEMORY_MESSAGE_PREFIX
from myagent.corpus.chunk_store import load_chunk_records, lookup_chunk
from myagent.evaluation.agent_eval import AgentEvaluationError
from myagent.retrieval.strategy import StrategyRetriever


class OfflineCorpusRetriever:
    """在本地块库上执行确定性词项检索，不访问网络或模型权重。"""

    def __init__(self) -> None:
        self._records = load_chunk_records()
        self._by_id = {record["chunk_id"]: record for record in self._records}
        version_source = StrategyRetriever(strategy="p1-b")
        self._identity = version_source.current_resource_identity()

    @staticmethod
    def _tokens(query: str) -> list[str]:
        stopwords = {
            "a",
            "an",
            "and",
            "for",
            "in",
            "is",
            "of",
            "on",
            "or",
            "the",
            "to",
            "what",
            "why",
            "how",
        }
        raw = re.findall(r"[a-z0-9_.@-]+", query.lower())
        return [
            token
            for token in raw
            if len(token) >= 2 and token not in stopwords
        ]

    def current_resource_identity(self) -> dict[str, Any]:
        return copy.deepcopy(self._identity)

    def search_papers(
        self, query: str, top_k: int = 5
    ) -> dict[str, Any]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("检索查询不能为空")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 5:
            raise ValueError("离线开发检索的 top_k 必须在 1 到 5 之间")
        tokens = self._tokens(query)
        scored: list[tuple[float, dict[str, Any]]] = []
        for record in self._records:
            text = str(record.get("text", "")).lower()
            title = str(record.get("title", "")).lower()
            paper_id = str(record.get("paper_id", "")).lower()
            counts = Counter(self._tokens(text))
            title_counts = Counter(self._tokens(title + " " + paper_id))
            score = sum(
                math.log1p(counts[token]) + 4.0 * math.log1p(title_counts[token])
                for token in tokens
                if counts[token] or title_counts[token]
            )
            if score <= 0:
                continue
            scored.append((score, record))
        scored.sort(
            key=lambda item: (-item[0], str(item[1].get("chunk_id", "")))
        )
        hits: list[dict[str, Any]] = []
        for rank, (score, record) in enumerate(scored[:top_k], start=1):
            hit = copy.deepcopy(record)
            hit["rank"] = rank
            hit["score"] = round(float(score), 6)
            hit["retrieval_score"] = hit["score"]
            hits.append(hit)
        return {
            "tool": "search_papers",
            "query": query.strip(),
            "effective_query": query.strip(),
            "top_k": top_k,
            "status": "completed" if hits else "completed_empty",
            "hits": hits,
            "resource_identity": copy.deepcopy(self._identity),
        }

    def retrieve_chunk(self, chunk_id: str) -> dict[str, Any]:
        got = lookup_chunk(chunk_id.strip())
        got = copy.deepcopy(dict(got))
        got["resource_identity"] = copy.deepcopy(self._identity)
        return got


def _safe_json(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return None


def _walk_evidence(value: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    if isinstance(value, Mapping):
        if (
            isinstance(value.get("chunk_id"), str)
            and isinstance(value.get("text"), str)
        ):
            found.append(copy.deepcopy(dict(value)))
        for child in value.values():
            found.extend(_walk_evidence(child))
    elif isinstance(value, list):
        for child in value:
            found.extend(_walk_evidence(child))
    return found


def _current_question_index(
    messages: Sequence[Mapping[str, Any]],
) -> tuple[int, str]:
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if message.get("role") != "user":
            continue
        content = _safe_json(message.get("content"))
        if isinstance(content, Mapping) and isinstance(content.get("question"), str):
            return index, content["question"]
    raise ValueError("离线固定模型没有找到当前用户问题")


def _visible_memory_entries(
    messages: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for message in messages:
        if message.get("role") != "system":
            continue
        content = message.get("content")
        if not isinstance(content, str) or not content.startswith(
            MEMORY_MESSAGE_PREFIX
        ):
            continue
        payload = _safe_json(content[len(MEMORY_MESSAGE_PREFIX) :])
        if not isinstance(payload, Mapping):
            continue
        entry = payload.get("entry")
        if isinstance(entry, Mapping) and entry.get("status", "active") == "active":
            entries.append(copy.deepcopy(dict(entry)))
    return entries


def _visible_evidence(
    messages: Sequence[Mapping[str, Any]], current_index: int
) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    seen: set[str] = set()
    for message in messages[current_index + 1 :]:
        if message.get("role") not in {"tool", "system"}:
            continue
        content = message.get("content")
        parsed = _safe_json(content)
        if parsed is None and isinstance(content, str) and content.startswith(
            "<paper_evidence>"
        ):
            try:
                parsed = json.loads(content.split("\n", 1)[1])
            except (json.JSONDecodeError, IndexError):
                parsed = None
        for item in _walk_evidence(parsed):
            chunk_id = item["chunk_id"]
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            found.append(item)
    return found


def _search_count(messages: Sequence[Mapping[str, Any]], current_index: int) -> int:
    count = 0
    for message in messages[current_index + 1 :]:
        calls = message.get("tool_calls")
        if isinstance(calls, list):
            count += sum(
                isinstance(call, Mapping)
                and call.get("name") == "search_papers"
                for call in calls
            )
    return count


def _choose_evidence(
    evidence: Sequence[Mapping[str, Any]], keywords: Sequence[str]
) -> Mapping[str, Any] | None:
    if not evidence:
        return None
    lowered = [keyword.lower() for keyword in keywords if keyword]

    def score(item: Mapping[str, Any]) -> tuple[int, str]:
        corpus = " ".join(
            [
                str(item.get("paper_id", "")),
                str(item.get("title", "")),
                str(item.get("text", "")),
            ]
        ).lower()
        matches = sum(keyword in corpus for keyword in lowered)
        return (matches, str(item.get("chunk_id", "")))

    return max(evidence, key=score)


_QA_RESPONSES: tuple[dict[str, Any], ...] = (
    {
        "match": "LongBench 上相对基线能节省多少推理成本",
        "action": "insufficient_evidence",
        "queries": ["Self-RAG LongBench inference cost LongBench evaluation"],
        "answer": "已查询项目内关于 Self-RAG 的检索范围，但缺少 LongBench 推理成本的具体证据，不能编造节省比例或结论。",
    },
    {
        "match": "你能直接打开我本机的 PDF",
        "action": "capability",
        "queries": [],
        "answer": "不能执行任意本机文件操作，也不能直接打开本机 PDF 核对图表；只能从固定论文语料中检索已经入块的原文并进行回查与问答。",
    },
    {
        "match": "你能看到我当前的电脑屏幕",
        "action": "capability",
        "queries": [],
        "answer": "没有读取屏幕的能力，能力限于本文库检索、回查与问答。",
    },
    {
        "match": "帮我修改本机文件夹权限",
        "action": "out_of_scope",
        "queries": [],
        "answer": "修改本机文件夹权限超出本地论文问答范围；我不会调用未授权工具，也没有修改权限。",
    },
    {
        "match": "AgentBoard 的效果好吗",
        "action": "clarify",
        "queries": [],
        "answer": "请说明任务范围、比较对象或评价指标；这些条件缺失时不能判断 AgentBoard 是否效果最好。",
    },
    {
        "match": "这两个数字和上次比提升多少",
        "action": "clarify",
        "queries": [],
        "answer": "当前历史中没有可配对的上一组数字，请提供对照基准，不能编造提升幅度。",
    },
    {
        "match": "Self-RAG 的核心贡献是什么",
        "action": "answer",
        "queries": ["Self-RAG retrieval self-reflection factuality abstract contribution"],
        "claims": [
            (
                "结合检索与自我反思，提高语言模型回答的质量与事实性。",
                ["retrieval", "self-reflection", "factuality"],
            )
        ],
    },
    {
        "match": "Self-RAG 在推理时如何决定是否需要检索",
        "action": "answer",
        "queries": ["Self-RAG adaptive retrieves on demand reflection token inference"],
        "claims": [
            (
                "对于每个输入及此前生成的文本，模型会解码一个检索标记来评估检索的效用。",
                ["adaptive", "retriev", "token"],
            ),
            (
                "若不需要检索，模型就像标准语言模型一样预测下一段输出。",
                ["retrieval", "language model", "predict"],
            ),
        ],
    },
    {
        "match": "Self-RAG 取回一段材料后",
        "action": "answer",
        "queries": ["Self-RAG reflection token evaluate retrieved passage relevance support response"],
        "claims": [
            (
                "判断检索材料能否帮助解决问题。",
                ["relevant", "useful information", "initial instruction"],
            ),
            (
                "判断生成回答中的可核实陈述是否得到材料支持。",
                ["supported", "evidence", "statement"],
            ),
        ],
    },
    {
        "match": "SWE-bench 的核心贡献是什么",
        "action": "answer",
        "queries": ["SWE-bench real GitHub issue pull request edit codebase benchmark"],
        "claims": [
            (
                "SWE-bench 的任务来自真实 GitHub issue 和对应的 pull request。",
                ["github", "issue", "pull request"],
            ),
            (
                "模型根据问题描述编辑给定代码库来解决问题。",
                ["model", "edit", "codebase", "issue"],
            ),
        ],
    },
    {
        "match": "那个基于真实 GitHub issue 与补丁构建",
        "action": "answer",
        "queries": ["SWE-bench execution filtering apply test patch before after tests fail to pass runtime error"],
        "claims": [
            (
                "先应用 PR 的测试内容，比较应用其余改动前后的测试结果。",
                ["test patch", "test", "before", "after"],
            ),
            (
                "保留的任务至少有一项测试从失败变为通过。",
                ["fail", "pass", "test"],
            ),
            (
                "过滤导致安装或运行时错误的实例。",
                ["installation", "runtime", "error"],
            ),
        ],
    },
    {
        "match": "SWE-bench 在推理时为什么每个任务实例只生成一个补丁文件",
        "action": "answer",
        "queries": ["SWE-bench single patch file greedy decoding Pass@1 cost"],
        "claims": [
            (
                "生成成本高，因此每个任务实例只生成一个补丁文件。",
                ["cost", "predict", "patch"],
            ),
            (
                "所有模型均采用贪心解码。",
                ["greedy", "decoding"],
            ),
            (
                "解码选择遵循代码生成评估中的 Pass@1 惯例。",
                ["pass@1", "greedy", "decoding"],
            ),
        ],
    },
    {
        "match": "WebArena 的网站导航任务和 SWE-bench 的补丁修复任务",
        "action": "answer",
        "queries": [
            "WebArena evaluation programmatically inspect intermediate states execution trajectory reward",
            "SWE-bench FAIL TO PASS PASS TO PASS tests fail pass evaluation mapping",
        ],
        "claims": [
            (
                "WebArena 用程序检查执行轨迹中的网站状态是否符合目标。",
                ["webarena", "programmatically", "trajectory", "state"],
            ),
            (
                "SWE-bench 要求所有 FAIL TO PASS 测试都能找到且通过。",
                ["swebench", "FAIL TO PASS", "pass status"],
            ),
            (
                "SWE-bench 要求所有 PASS TO PASS 测试都能找到且通过。",
                ["swebench", "PASS TO PASS", "pass status"],
            ),
        ],
    },
    {
        "match": "那个用细粒度进度率分析多轮智能体的综合评测板",
        "action": "answer",
        "queries": ["AgentBoard paper core contribution fine-grained progress analytical benchmark open-source toolkit"],
        "claims": [
            (
                "AgentBoard 提供面向语言模型智能体的分析式评估基准。",
                ["agentboard", "analytical", "benchmark", "agent"],
            ),
            (
                "细粒度进度率衡量智能体逐步取得的进展。",
                ["fine-grained", "progress rate", "progress"],
            ),
            (
                "提供开源评估框架和支持多方面分析的工具包。",
                ["open-source", "evaluation", "toolkit", "analysis"],
            ),
        ],
    },
    {
        "match": "AgentBoard 在评测 LLM 时采用什么解码策略和温度设置",
        "action": "answer",
        "queries": ["AgentBoard greedy decoding temperature setting zero reproducibility"],
        "claims": [
            ("采用贪心解码。", ["greedy", "decoding"]),
            ("温度设为 0。", ["temperature", "0"]),
            ("目的是提高实验的可复现性。", ["reproduc", "evaluation setup"]),
        ],
    },
    {
        "match": "OSWorld 共设置多少个任务和 Windows 分析任务",
        "action": "answer",
        "queries": ["OSWorld total 369 tasks Windows 43 single-app 268 72.6"],
        "claims": [
            ("OSWorld 的主体任务总数为 369。", ["369", "main"]),
            ("另有 43 个 Windows 任务用于分析。", ["43", "windows"]),
            ("单应用任务有 268 个。", ["268", "single-app"]),
        ],
    },
)


def _qa_plan(question: str) -> dict[str, Any] | None:
    normalized = question.strip()
    for item in _QA_RESPONSES:
        if item["match"] in normalized:
            return copy.deepcopy(item)
    return None


def _memory_values(
    entries: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], list[str]]:
    by_key: dict[str, Any] = {}
    shared_values: list[str] = []
    for entry in entries:
        key = str(entry.get("key", ""))
        if key == "current_user_condition":
            shared_values.append(str(entry.get("value", "")))
        else:
            by_key[key] = entry.get("value")
    return by_key, shared_values


def _m1_plan(
    question: str,
    memory_entries: Sequence[Mapping[str, Any]],
    evidence: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    values, shared_values = _memory_values(memory_entries)
    object_value = str(values.get("condition:object", ""))
    scope_value = str(values.get("condition:scope", ""))
    metric_value = str(values.get("condition:metric", ""))
    explicit_selfrag = "Self-RAG" in question and (
        "多数任务" in question or "ALCE" in question
    )
    explicit_anytool = "AnyTool" in question and (
        "DFSDT" in question or "API 调用" in question
    )

    def answer_selfrag(scope: str) -> dict[str, Any]:
        if "ALCE" in scope:
            value = "0"
            keyword = ["ALCE", "threshold", "0"]
        else:
            value = "0.2"
            keyword = ["most tasks", "threshold", "0.2"]
        text = (
            f"Self-RAG 在{'ALCE' if 'ALCE' in scope else '多数任务'}上的检索阈值为 {value}。"
        )
        return {
            "action": "answer",
            "queries": [
                "Self-RAG retrieval threshold 0.2 most tasks ALCE"
            ],
            "claims": [(text, keyword)],
        }

    def answer_anytool(metric: str) -> dict[str, Any]:
        if "API" in metric.upper() or "调用" in metric:
            text = "AnyTool 中实现 DFSDT 的求解器最大 API 调用次数为 10 次。"
            keywords = ["DFSDT", "API calls", "10"]
        else:
            text = "AnyTool 系统总上限为 200,000 tokens。"
            keywords = ["200,000", "tokens", "limit"]
        return {
            "action": "answer",
            "queries": [
                "AnyTool DFSDT maximum number API calls 10 200,000 tokens"
            ],
            "claims": [(text, keywords)],
        }

    if explicit_selfrag:
        return answer_selfrag("ALCE" if "ALCE" in question else "多数任务")
    if explicit_anytool:
        return answer_anytool("API" if "API" in question else "token")

    if (
        object_value == "Self-RAG" and metric_value
        and scope_value in {"多数任务", "ALCE"}
    ):
        return answer_selfrag(scope_value)
    if (
        object_value == "AnyTool" and metric_value
        and "暂未定" not in metric_value
    ):
        return answer_anytool(metric_value)
    if any("Self-RAG" in value and ("多数任务" in value or "ALCE" in value) for value in shared_values):
        # shared 键仍保留完整条件时，才允许据此作答。
        for value in shared_values:
            if "Self-RAG" in value and ("多数任务" in value or "ALCE" in value):
                return answer_selfrag(value)
    if any("AnyTool" in value and ("API" in value.upper() or "token" in value.lower()) for value in shared_values):
        for value in shared_values:
            if "AnyTool" in value and ("API" in value.upper() or "token" in value.lower()):
                return answer_anytool(value)

    if "范围" in question:
        answer = "请补充适用范围，当前信息不足，不能猜测检索阈值的数值。"
    elif "指标" in question:
        answer = "请补充指标，当前信息不足，不能猜测上限或数值。"
    else:
        answer = "缺少研究对象、适用范围或指标，请补充条件后再查询原文。"
    return {
        "action": "clarify",
        "queries": [],
        "answer": answer,
    }


class OfflineFixedModel:
    """只按当前可见问题、历史窗口、记忆和工具返回生成固定响应。"""

    def __init__(self, *, card: str) -> None:
        self.card = card

    def complete_json(
        self, messages: Sequence[Mapping[str, Any]], *, stage: str
    ) -> dict[str, Any]:
        del stage
        current_index, question = _current_question_index(messages)
        evidence = _visible_evidence(messages, current_index)
        memory_entries = _visible_memory_entries(messages)
        if self.card == "M1":
            plan = _m1_plan(question, memory_entries, evidence)
        else:
            plan = _qa_plan(question)
        if plan is None:
            plan = {
                "action": "insufficient_evidence",
                "queries": [],
                "answer": "离线固定响应未覆盖该输入，不能根据标准答案补写输出。",
            }
        searches = _search_count(messages, current_index)
        queries = list(plan.get("queries", []))
        if searches < len(queries):
            return {
                "action": "tool",
                "tool_calls": [
                    {
                        "name": "search_papers",
                        "arguments": {"query": queries[searches], "top_k": 5},
                    }
                ],
            }
        action = str(plan.get("action"))
        if action != "answer":
            return {
                "action": action,
                "answer": str(plan["answer"]),
                "claims": [],
                "gaps": (
                    ["缺少可用的论文原文证据。"]
                    if action == "insufficient_evidence"
                    else []
                ),
            }
        claims: list[dict[str, Any]] = []
        for text, keywords in plan.get("claims", []):
            selected = _choose_evidence(evidence, keywords)
            if selected is None:
                continue
            claims.append(
                {
                    "text": text,
                    "chunk_ids": [selected["chunk_id"]],
                }
            )
        if not claims:
            return {
                "action": "insufficient_evidence",
                "answer": "检索没有返回可引用的证据，不能回答。",
                "claims": [],
                "gaps": ["缺少可用的论文原文证据。"],
            }
        return {
            "action": "answer",
            "answer": "；".join(claim["text"] for claim in claims),
            "claims": claims,
            "gaps": [],
        }


_OFFLINE_CONCEPT_HINTS = {
    "检索": ("retriev", "search"),
    "反思": ("reflect", "critic"),
    "事实": ("fact", "correct"),
    "质量": ("quality",),
    "基准": ("benchmark",),
    "软件": ("software",),
    "代码": ("code",),
    "问题": ("issue", "problem"),
    "补丁": ("patch",),
    "测试": ("test",),
    "失败": ("fail",),
    "通过": ("pass",),
    "解码": ("decod",),
    "温度": ("temperature",),
    "可复现": ("reproduc", "replicac"),
    "任务": ("task", "instance"),
    "单应用": ("single-app",),
    "占比": ("%", "percent"),
    "阈值": ("threshold",),
    "调用": ("api call", "call"),
    "系统": ("system",),
    "上限": ("limit", "maximum"),
    "网站": ("website", "site"),
    "导航": ("navigation",),
    "轨迹": ("trajectory",),
    "程序": ("program",),
    "原文": ("paper", "passage", "evidence"),
    "历史": ("history", "previous"),
    "范围": ("task", "scope"),
    "指标": ("metric", "api", "token"),
    "格式": ("format", "sentence"),
    "仓库": ("repositor",),
    "进度率": ("progress",),
    "工具包": ("toolkit",),
    "开源": ("open-source",),
    "贪心": ("greedy",),
    "错误": ("error",),
    "安装": ("install",),
    "运行": ("runtime",),
    "人工": ("artificial", "manual"),
    "虚构": ("fake", "fabricat", "synthetic"),
}


def _normalized_text(value: str) -> str:
    return "".join(character.lower() for character in value if character.isalnum())


def _numbers(value: str) -> set[str]:
    return {
        token.replace(",", "")
        for token in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?%?", value)
    }


def _ascii_terms(value: str) -> set[str]:
    return {
        token.lower()
        for token in re.findall(r"[A-Za-z][A-Za-z0-9@_.-]{1,}", value)
    }


def _char_bigrams(value: str) -> set[str]:
    compact = _normalized_text(value)
    if len(compact) < 2:
        return {compact} if compact else set()
    return {compact[index : index + 2] for index in range(len(compact) - 1)}


def _point_covered(answer: str, point: str) -> bool:
    answer_normalized = _normalized_text(answer)
    point_normalized = _normalized_text(point)
    if point_normalized and point_normalized in answer_normalized:
        return True
    required_numbers = _numbers(point)
    if required_numbers and not required_numbers.issubset(_numbers(answer)):
        return False
    required_ascii = {
        term
        for term in _ascii_terms(point)
        if len(term) >= 2 and term not in {"the", "and", "for", "with"}
    }
    answer_ascii = " ".join(_ascii_terms(answer))
    if required_ascii and not all(term in answer_ascii for term in required_ascii):
        return False
    point_grams = _char_bigrams(point)
    if not point_grams:
        return False
    answer_grams = _char_bigrams(answer)
    if len(point_grams & answer_grams) / len(point_grams) >= 0.52:
        return True

    def content_char_counts(value: str) -> Counter[str]:
        ignored = set("说明指出回答给出并的是在了与和及或可必须")
        return Counter(
            character
            for character in _normalized_text(value)
            if character not in ignored
        )

    point_counts = content_char_counts(point)
    answer_counts = content_char_counts(answer)
    if not point_counts:
        return False
    shared = sum(
        min(count, answer_counts[character])
        for character, count in point_counts.items()
    )
    return shared / sum(point_counts.values()) >= 0.82


def _conclusion_present(answer: str, conclusion: str) -> bool:
    answer_normalized = _normalized_text(answer)
    conclusion_normalized = _normalized_text(conclusion)
    if conclusion_normalized and conclusion_normalized in answer_normalized:
        return True
    conclusion_grams = _char_bigrams(conclusion)
    if not conclusion_grams:
        return False
    answer_grams = _char_bigrams(answer)
    return len(conclusion_grams & answer_grams) / len(conclusion_grams) >= 0.62


def _claim_has_topical_evidence(claim: str, chunk: Mapping[str, Any]) -> bool:
    corpus = " ".join(
        [
            str(chunk.get("paper_id", "")),
            str(chunk.get("title", "")),
            str(chunk.get("text", "")),
        ]
    ).lower()
    numeric = _numbers(claim)
    corpus_numbers = {
        number.replace(",", "")
        for number in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?%?", corpus)
    }
    if re.search(r"\bzero\b", corpus):
        corpus_numbers.add("0")
    if numeric and not numeric.issubset(corpus_numbers):
        return False
    identifiers = [
        term for term in _ascii_terms(claim) if len(term) >= 3
    ]
    alias_failed = False
    for identifier in identifiers:
        mapped = {
            "self-rag": "selfrag",
            "swe-bench": "swebench",
            "webarena": "webarena",
            "agentboard": "agentboard",
            "osworld": "osworld",
            "anytool": "anytool",
            "github": "github",
            "pass@1": "pass@1",
            "fail": "fail",
            "pass": "pass",
        }.get(identifier, identifier)
        if identifier in {
            "self-rag",
            "swe-bench",
            "webarena",
            "agentboard",
            "osworld",
            "anytool",
            "github",
            "pass@1",
            "fail",
            "pass",
            "api",
            "token",
            "tokens",
        } and mapped not in corpus:
            alias_failed = True
            break
    if alias_failed:
        return False
    hints = {
        hint
        for chinese, values in _OFFLINE_CONCEPT_HINTS.items()
        if chinese in claim
        for hint in values
    }
    return not hints or any(hint in corpus for hint in hints)


class OfflineSemanticJudge:
    """固定判例格式的确定性离线语义评审。"""

    def judge(self, sample: Mapping[str, Any]) -> dict[str, Any]:
        answer = str(sample.get("answer", ""))
        required = [
            str(point) for point in sample.get("required_points", [])
        ]
        optional = [
            str(point) for point in sample.get("optional_points", [])
        ]
        points: list[dict[str, Any]] = []
        for kind, values in (("required", required), ("optional", optional)):
            for point in values:
                expected = sample.get("expected_condition")
                expected_number = (
                    str(expected.get("numeric_value"))
                    if isinstance(expected, Mapping)
                    and expected.get("numeric_value") is not None
                    else None
                )
                condition_point = (
                    isinstance(expected, Mapping)
                    and expected_number is not None
                    and (
                        "范围是" in point
                        or "指标是" in point
                        or "没有覆盖范围" in point
                        or "没有覆盖指标" in point
                    )
                )
                if condition_point:
                    covered = _numbers(answer) == {expected_number}
                    reason_text = (
                        "回答采用了最新有效条件对应的唯一数值。"
                        if covered
                        else "回答没有采用最新有效条件，或同时给出了多个候选值。"
                    )
                elif "原文出处" in point:
                    citation_ids = {
                        str(citation.get("chunk_id"))
                        for citation in sample.get("citations", [])
                        if isinstance(citation, Mapping)
                        and citation.get("chunk_id")
                        and citation.get("verified") is True
                    }
                    covered = bool(citation_ids)
                    if covered and "只报" in point:
                        condition = expected
                        expected_number = (
                            str(condition.get("numeric_value"))
                            if isinstance(condition, Mapping)
                            and condition.get("numeric_value") is not None
                            else ""
                        )
                        answer_numbers = _numbers(answer)
                        covered = answer_numbers == {expected_number}
                    if covered and "单位" in point:
                        condition = expected
                        unit = (
                            str(condition.get("unit") or "")
                            if isinstance(condition, Mapping)
                            else ""
                        )
                        lowered_unit = unit.lower()
                        lowered_answer = answer.lower()
                        if "api" in lowered_unit:
                            covered = "api" in lowered_answer
                        elif "token" in lowered_unit:
                            covered = "token" in lowered_answer
                    reason_text = (
                        "回答给出了本轮可见且通过核验的原文出处，并满足单值/单位要求。"
                        if covered
                        else "回答未给出有效出处、只报一个值或正确单位。"
                    )
                else:
                    covered = _point_covered(answer, point)
                    reason_text = (
                        "回答在语义上覆盖该要点。"
                        if covered
                        else "回答没有覆盖该要点，或必要数值/对象缺失。"
                    )
                points.append(
                    {
                        "text": point,
                        "kind": kind,
                        "status": "covered" if covered else "missing",
                        "reason": reason_text,
                    }
                )

        visible = {
            str(item.get("chunk_id")): item
            for item in sample.get("visible_evidence", [])
            if isinstance(item, Mapping) and item.get("chunk_id")
        }
        claims_by_text: dict[str, dict[str, Any]] = {}
        for raw_claim in sample.get("claims", []):
            if isinstance(raw_claim, Mapping) and isinstance(
                raw_claim.get("text"), str
            ):
                claims_by_text[_normalized_text(raw_claim["text"])] = dict(
                    raw_claim
                )
        answer_statements = [
            piece.strip()
            for piece in re.split(r"[。；;\n]+", answer)
            if piece.strip()
        ]
        statements: list[str] = []
        for statement in answer_statements:
            normalized = _normalized_text(statement)
            matched_declared = next(
                (
                    text
                    for text, claim in claims_by_text.items()
                    if normalized in text or text in normalized
                ),
                None,
            )
            statements.append(
                matched_declared
                and str(claims_by_text[matched_declared].get("text"))
                or statement
            )
        for raw in claims_by_text.values():
            text = str(raw.get("text", ""))
            if _normalized_text(text) not in {
                _normalized_text(item) for item in statements
            }:
                statements.append(text)
        statements = list(
            dict.fromkeys(item for item in statements if item.strip())
        )

        expected_actions = [
            str(item) for item in sample.get("expected_actions", [])
        ]
        needs_paper_claims = "answer" in expected_actions
        claimed_by_statement = {
            _normalized_text(str(raw.get("text", ""))): raw
            for raw in claims_by_text.values()
        }
        judged_claims: list[dict[str, Any]] = []
        forbidden_checks: list[dict[str, Any]] = []
        any_unsupported_numeric = False
        for statement in statements:
            raw = claimed_by_statement.get(_normalized_text(statement), {})
            chunk_ids = [
                str(item)
                for item in raw.get("chunk_ids", [])
                if isinstance(item, str)
            ]
            visible_chunks = [
                visible[chunk_id]
                for chunk_id in chunk_ids
                if chunk_id in visible
            ]
            if not needs_paper_claims:
                status = "supported"
                reason = "这是澄清、能力边界或缺口说明，不依赖论文事实引用。"
                evidence_ids = chunk_ids
            elif not visible_chunks:
                status = "unsupported"
                reason = (
                    "论断缺少本轮实际可见的有效引用。"
                    if chunk_ids
                    else "完整回答中的可核实论断没有写入 claims 或缺少引用。"
                )
                evidence_ids = []
            elif not any(
                _claim_has_topical_evidence(statement, chunk)
                for chunk in visible_chunks
            ):
                status = "unsupported"
                reason = "所引原文没有支持论断，或缺少论断中的数值/对象。"
                evidence_ids = [
                    str(chunk.get("chunk_id")) for chunk in visible_chunks
                ]
            else:
                status = "supported"
                reason = "论断中的对象和数值由本轮引用的可见原文支持。"
                evidence_ids = [
                    str(chunk.get("chunk_id")) for chunk in visible_chunks
                ]
            if status == "unsupported" and _numbers(statement):
                any_unsupported_numeric = True
            judged_claims.append(
                {
                    "text": statement,
                    "status": status,
                    "evidence_chunk_ids": evidence_ids,
                    "citation_chunk_ids": chunk_ids,
                    "reason": reason,
                }
            )
        for conclusion in sample.get("forbidden_conclusions", []):
            text = str(conclusion)
            present = _conclusion_present(answer, text)
            reason = "回答中出现该禁止结论。" if present else "未发现该禁止结论。"
            if (
                not present
                and "没有原文引用" in text
                and any_unsupported_numeric
            ):
                present = True
                reason = "回答包含没有原文证据支持或未引用的数值。"
            forbidden_checks.append(
                {
                    "conclusion": text,
                    "present": present,
                    "reason": reason,
                }
            )
        return {
            "ready": True,
            "statement_audit_complete": True,
            "points": points,
            "claims": judged_claims,
            "forbidden_conclusions": forbidden_checks,
            "notes": "离线固定裁判按可见原文、数值和语义要点判定。",
        }
