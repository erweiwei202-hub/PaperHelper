"""论文 Agent 的规则评分、匿名语义评审、汇总、配对与离线复算。"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from myagent.agent.context import MEMORY_MESSAGE_PREFIX
from myagent.agent.memory import memory_entries_for_history
from myagent.agent.store import AgentSessionStore
from myagent.evaluation.agent_eval import (
    AgentEvaluationError,
    _atomic_write,
    canonical_sha256,
    compare_configurations,
    read_json,
    strict_json_loads,
    select_scoring_attempts,
)


SCORE_SCHEMA_VERSION = 1
ACTION_ALIAS_TO_RUNNER = {
    "explain_capability": "capability",
}
COVERAGE_STATUSES = {"covered", "missing", "incorrect"}
CLAIM_STATUSES = {"supported", "contradicted", "unsupported"}
_REVIEW_POINT_FIELDS = {"text", "kind", "status", "reason"}
_REVIEW_CLAIM_FIELDS = {
    "text",
    "status",
    "evidence_chunk_ids",
    "citation_chunk_ids",
    "reason",
}
_REVIEW_FORBIDDEN_FIELDS = {"conclusion", "present", "reason"}


def _fail(message: str) -> None:
    raise AgentEvaluationError(message)


def _jsonl_bytes(rows: Sequence[Mapping[str, Any]]) -> bytes:
    return "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
        for row in rows
    ).encode("utf-8")


def read_jsonl(path: Path | str, *, description: str) -> list[dict[str, Any]]:
    source = Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except OSError as error:
        _fail(f"读取{description}失败：{source}（{error}）")
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = strict_json_loads(line)
        except AgentEvaluationError as error:
            _fail(f"{description}第 {number} 行无效：{error}")
        if not isinstance(value, dict):
            _fail(f"{description}第 {number} 行必须是对象")
        rows.append(value)
    return rows


def _as_time(value: Any) -> datetime:
    if not isinstance(value, str):
        _fail("时间字段必须是 ISO 字符串")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise AgentEvaluationError(f"时间字段无效：{value!r}") from error
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _attempt_reason(attempt: Mapping[str, Any]) -> str:
    events = attempt.get("termination_events")
    if isinstance(events, list):
        for event in reversed(events):
            if isinstance(event, Mapping) and isinstance(event.get("reason"), str):
                return event["reason"]
    error = attempt.get("error")
    if isinstance(error, Mapping) and isinstance(error.get("kind"), str):
        return error["kind"]
    return ""


def normalize_execution_attempt(
    attempt: Mapping[str, Any],
    *,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """保留运行器原始状态，并映射为评测使用状态。"""

    raw_status = str(attempt.get("status", ""))
    raw_reason = _attempt_reason(attempt)
    counters = attempt.get("budget", {})
    if not isinstance(counters, Mapping):
        counters = {}
    model_calls = counters.get("model_calls")
    search_calls = counters.get("search_calls")
    tool_calls = counters.get("tool_calls")
    within_budget = True
    within_time = True
    limits = {
        "model_calls": config.get("max_model_calls"),
        "search_calls": config.get("max_searches"),
        "tool_calls": config.get("max_tool_calls"),
    }
    actual_counts = {
        "model_calls": model_calls,
        "search_calls": search_calls,
        "tool_calls": tool_calls,
    }
    for label, limit in limits.items():
        count = actual_counts[label]
        if isinstance(count, int) and isinstance(limit, int) and count > limit:
            within_budget = False
    started_at = attempt.get("started_at")
    completed_at = attempt.get("completed_at")
    max_seconds = config.get("max_turn_seconds")
    if (
        isinstance(started_at, str)
        and isinstance(completed_at, str)
        and isinstance(max_seconds, (int, float))
        and not isinstance(max_seconds, bool)
    ):
        try:
            within_time = (
                (_as_time(completed_at) - _as_time(started_at)).total_seconds()
                <= float(max_seconds)
            )
        except AgentEvaluationError:
            within_time = False
    if raw_status == "ok" and raw_reason not in {"error", "budget_exhausted"}:
        status = "completed"
    elif raw_reason == "time_limit":
        status = "timeout"
    elif raw_status in {"interrupted", "cancelled"} or raw_reason == "interrupted":
        status = "cancelled"
    elif raw_status == "ok":
        status = "failed"
    elif raw_status in {"error", "running"}:
        status = "failed"
    else:
        status = "failed"
    compliant = (
        status == "completed"
        and within_budget
        and within_time
        and len(attempt.get("model_requests", [])) <= int(config.get("max_model_calls", 0))
        and len(attempt.get("tool_calls", [])) <= int(config.get("max_tool_calls", 0))
    )
    return {
        "attempt_id": str(attempt.get("attempt_id")),
        "raw_status": raw_status,
        "raw_action": attempt.get("action"),
        "raw_termination_reason": raw_reason,
        "status": status,
        "compliant": compliant,
        "within_budget": within_budget,
        "within_time": within_time,
        "budget": copy.deepcopy(dict(counters)),
    }


def attempts_for_unit(
    plan_unit: Mapping[str, Any],
    archive: Mapping[str, Any],
) -> dict[str, Any]:
    turn_id = str(plan_unit["turn_id"])
    turn = next(
        (
            item
            for item in archive.get("turns", [])
            if isinstance(item, Mapping) and item.get("turn_id") == turn_id
        ),
        None,
    )
    if turn is None:
        return {
            "selected_attempt_id": None,
            "attempts": [],
            "raw_selected_attempt_id": None,
            "turn": None,
        }
    config = plan_unit.get("agent_config")
    if not isinstance(config, Mapping):
        _fail(f"计划单元 {plan_unit.get('unit_id')} 缺少 agent_config")
    normalized = [
        normalize_execution_attempt(attempt, config=config)
        for attempt in turn.get("attempts", [])
        if isinstance(attempt, Mapping)
    ]
    raw_selected = turn.get("scoring_attempt_id")
    first_eligible = next(
        (
            item
            for item in normalized
            if item["status"] == "completed" and item["compliant"]
        ),
        None,
    )
    if raw_selected is not None and (
        first_eligible is None
        or raw_selected != first_eligible["attempt_id"]
    ):
        _fail(
            f"{plan_unit.get('unit_id')} 的已选计分尝试 {raw_selected} "
            "不是首个 completed 且 compliant 的尝试；"
            f"应选择 {first_eligible and first_eligible['attempt_id']}"
        )
    return {
        "selected_attempt_id": (
            first_eligible and first_eligible["attempt_id"]
        ),
        "raw_selected_attempt_id": raw_selected,
        "attempts": normalized,
        "turn": copy.deepcopy(dict(turn)),
    }


def _selected_raw_attempt(
    plan_unit: Mapping[str, Any],
    archive: Mapping[str, Any],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    result = attempts_for_unit(plan_unit, archive)
    selected_id = result["selected_attempt_id"]
    turn = result["turn"]
    if not isinstance(turn, Mapping):
        return None, result["attempts"]
    selected = next(
        (
            copy.deepcopy(dict(attempt))
            for attempt in turn.get("attempts", [])
            if isinstance(attempt, Mapping)
            and attempt.get("attempt_id") == selected_id
        ),
        None,
    )
    return selected, result["attempts"]


def _last_request_visible_ids(attempt: Mapping[str, Any]) -> set[str]:
    visible: set[str] = set()
    for request in attempt.get("model_requests", []):
        if not isinstance(request, Mapping):
            continue
        ids = request.get("visible_evidence_ids")
        if isinstance(ids, list):
            visible = {str(item) for item in ids if isinstance(item, str)}
    return visible


def _expected_version_matches(
    citation: Mapping[str, Any], resource_identity: Mapping[str, Any]
) -> bool:
    corpus = resource_identity.get("corpus_sha256")
    chunks = resource_identity.get("chunks_sha256")
    chunk_config = resource_identity.get("chunk_config_sha256")
    expected_chunking = ":".join(
        [str(chunks), str(chunk_config)] if chunk_config else [str(chunks)]
    )
    return (
        citation.get("corpus_version") == corpus
        and citation.get("chunking_version") == expected_chunking
    )


def _flatten_action_paths(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [
            item
            for child in value
            for item in _flatten_action_paths(child)
        ]
    return []


def _decision_first_action(
    attempt: Mapping[str, Any],
) -> Any:
    tool_calls = [
        item
        for item in attempt.get("tool_calls", [])
        if isinstance(item, Mapping)
    ]
    if tool_calls:
        ordered = sorted(
            enumerate(tool_calls),
            key=lambda pair: (
                pair[1].get("request_sequence")
                if isinstance(pair[1].get("request_sequence"), int)
                else pair[0] + 1,
                pair[0],
            ),
        )
        return ordered[0][1].get("name")
    return attempt.get("action")


def _action_error(
    record: Mapping[str, Any],
    attempt: Mapping[str, Any],
    resource_identity: Mapping[str, Any],
) -> dict[str, Any]:
    scoring = record["scoring"]
    expected_actions = [
        ACTION_ALIAS_TO_RUNNER.get(str(item), str(item))
        for item in scoring.get("expected_actions", [])
    ]
    decision_task = record.get("collection") == "decision"
    actual_action = (
        _decision_first_action(attempt)
        if decision_task
        else attempt.get("action")
    )
    action_ok = actual_action in expected_actions
    acceptable_paths = [
        ACTION_ALIAS_TO_RUNNER.get(item, item)
        for item in _flatten_action_paths(
            scoring.get("acceptable_paths", [])
        )
    ]
    tool_calls = [
        item
        for item in attempt.get("tool_calls", [])
        if isinstance(item, Mapping)
    ]
    used_search = any(item.get("name") == "search_papers" for item in tool_calls)
    citations = [
        item
        for item in attempt.get("citations", [])
        if isinstance(item, Mapping)
    ]
    visible_ids = _last_request_visible_ids(attempt)
    if decision_task:
        actual_path = str(actual_action)
        path_ok = action_ok
    elif actual_action == "answer":
        actual_path = (
            "search_then_answer"
            if used_search
            else "reuse_verified_history_then_answer"
        )
    else:
        actual_path = str(actual_action)
        path_ok = actual_path in acceptable_paths
    if not decision_task:
        path_ok = actual_path in acceptable_paths

    citation_errors: list[str] = []
    citation_ids: set[str] = set()
    for citation in citations:
        chunk_id = citation.get("chunk_id")
        if citation.get("verified") is not True:
            citation_errors.append(f"{chunk_id}: 未标记已核验")
        if not isinstance(chunk_id, str) or chunk_id not in visible_ids:
            citation_errors.append(f"{chunk_id}: 不在最终请求可见证据中")
        if chunk_id in citation_ids:
            citation_errors.append(f"{chunk_id}: 重复引用")
        if isinstance(chunk_id, str):
            citation_ids.add(chunk_id)
        if not _expected_version_matches(citation, resource_identity):
            citation_errors.append(f"{chunk_id}: 语料或块版本不是当前版本")
    claims = attempt.get("claims", [])
    if isinstance(claims, list):
        for position, claim in enumerate(claims, start=1):
            if not isinstance(claim, Mapping):
                citation_errors.append(f"claim-{position}: 不是对象")
                continue
            claim_ids = claim.get("chunk_ids")
            if (
                not isinstance(claim_ids, list)
                or not claim_ids
                or any(str(item) not in citation_ids for item in claim_ids)
            ):
                citation_errors.append(f"claim-{position}: 引用未通过核验")
    else:
        citation_errors.append("claims 不是数组")
    if actual_action == "answer" and not citations:
        citation_errors.append("回答没有通过核验的引用")
    rejected_claims = attempt.get("rejected_claims", [])
    if isinstance(rejected_claims, list) and rejected_claims:
        citation_errors.append("存在被拒绝的论断")
    if decision_task:
        citation_errors = []
        citation_ok = True
    else:
        citation_ok = not citation_errors
    return {
        "expected_actions": expected_actions,
        "actual_action": actual_action,
        "action_ok": action_ok,
        "actual_path": actual_path,
        "acceptable_paths": acceptable_paths,
        "path_ok": path_ok,
        "citation_ok": citation_ok,
        "citation_errors": citation_errors,
        "citation_ids": sorted(citation_ids),
        "used_search": used_search,
    }


def build_review_sample(
    *,
    record: Mapping[str, Any],
    attempt: Mapping[str, Any],
    history: Sequence[Mapping[str, Any]],
    review_id: str,
) -> dict[str, Any]:
    """构造不含策略身份、配对结果和成本的匿名评审输入。"""

    scoring = record["scoring"]
    visible_ids = _last_request_visible_ids(attempt)
    citations = [
        item
        for item in attempt.get("citations", [])
        if isinstance(item, Mapping)
    ]
    visible_ids.update(
        str(item.get("chunk_id"))
        for item in citations
        if isinstance(item.get("chunk_id"), str)
    )
    visible_evidence = [
        {
            key: copy.deepcopy(item[key])
            for key in (
                "chunk_id",
                "paper_id",
                "title",
                "section",
                "line_start",
                "line_end",
                "text",
                "corpus_version",
                "chunking_version",
            )
            if key in item
        }
        for item in attempt.get("evidence", [])
        if isinstance(item, Mapping)
        and str(item.get("chunk_id")) in visible_ids
    ]
    sample = {
        "review_id": review_id,
        "question": record["driver"]["question"],
        "history": [
            {
                "message": turn.get("message"),
                "answer": turn.get("answer"),
            }
            for turn in history
            if isinstance(turn, Mapping)
        ],
        "answer": attempt.get("answer", ""),
        "expected_actions": copy.deepcopy(scoring.get("expected_actions", [])),
        "required_points": copy.deepcopy(scoring.get("required_points", [])),
        "optional_points": copy.deepcopy(scoring.get("optional_points", [])),
        "forbidden_conclusions": copy.deepcopy(
            scoring.get("forbidden_conclusions", [])
        ),
        "standard_evidence": copy.deepcopy(scoring.get("evidence", [])),
        "visible_evidence": visible_evidence,
        "claims": copy.deepcopy(attempt.get("claims", [])),
        "citations": copy.deepcopy(citations),
    }
    if isinstance(scoring.get("expected_condition"), Mapping):
        expected = copy.deepcopy(dict(scoring["expected_condition"]))
        expected.pop("source_turn", None)
        sample["expected_condition"] = expected
    return sample


def validate_review_decision(
    raw: Any,
    sample: Mapping[str, Any],
) -> dict[str, Any]:
    """校验语义裁判输出；缺字段或未完成全文检查时保留待审。"""

    if not isinstance(raw, Mapping):
        return {
            "status": "pending",
            "reasons": ["裁判输出不是对象"],
            "decision": None,
        }
    if raw.get("ready") is not True:
        reason = raw.get("pending_reason") or raw.get("notes") or "裁判未给出可判结论"
        return {
            "status": "pending",
            "reasons": [str(reason)],
            "decision": None,
        }
    if raw.get("statement_audit_complete") is not True:
        return {
            "status": "pending",
            "reasons": ["裁判未确认检查了完整回答中的全部可核实陈述"],
            "decision": None,
        }
    expected_points = [
        (str(point), "required")
        for point in sample.get("required_points", [])
    ] + [
        (str(point), "optional")
        for point in sample.get("optional_points", [])
    ]
    points = raw.get("points")
    if not isinstance(points, list):
        return {
            "status": "pending",
            "reasons": ["裁判缺少逐要点 points 数组"],
            "decision": None,
        }
    expected_counter = Counter(expected_points)
    actual_counter: Counter[tuple[str, str]] = Counter()
    normalized_points: list[dict[str, Any]] = []
    for point in points:
        if not isinstance(point, Mapping):
            return {
                "status": "pending",
                "reasons": ["逐要点判定包含非对象"],
                "decision": None,
            }
        normalized = {
            "text": point.get("text"),
            "kind": point.get("kind"),
            "status": point.get("status"),
            "reason": point.get("reason"),
        }
        if not isinstance(normalized["text"], str) or normalized["kind"] not in {
            "required",
            "optional",
        }:
            return {
                "status": "pending",
                "reasons": ["逐要点判定缺 text/kind"],
                "decision": None,
            }
        if normalized["status"] not in COVERAGE_STATUSES:
            return {
                "status": "pending",
                "reasons": [
                    f"要点 {normalized['text']} 缺少明确覆盖状态"
                ],
                "decision": None,
            }
        if not isinstance(normalized["reason"], str):
            return {
                "status": "pending",
                "reasons": [f"要点 {normalized['text']} 缺少理由"],
                "decision": None,
            }
        actual_counter[(normalized["text"], normalized["kind"])] += 1
        normalized_points.append(normalized)
    if actual_counter != expected_counter:
        return {
            "status": "pending",
            "reasons": ["逐要点判定没有与评分规则逐项一一对应"],
            "decision": None,
        }

    claims = raw.get("claims")
    if not isinstance(claims, list):
        return {
            "status": "pending",
            "reasons": ["裁判缺少逐论断 claims 数组"],
            "decision": None,
        }
    normalized_claims: list[dict[str, Any]] = []
    visible_ids = {
        str(item.get("chunk_id"))
        for item in sample.get("visible_evidence", [])
        if isinstance(item, Mapping) and item.get("chunk_id")
    }
    standard_ids = {
        str(chunk_id)
        for item in sample.get("standard_evidence", [])
        if isinstance(item, Mapping)
        for chunk_id in item.get("chunk_ids", [])
        if isinstance(chunk_id, str) and chunk_id
    }
    for claim in claims:
        if not isinstance(claim, Mapping):
            return {
                "status": "pending",
                "reasons": ["逐论断判定包含非对象"],
                "decision": None,
            }
        if set(claim) != _REVIEW_CLAIM_FIELDS:
            return {
                "status": "pending",
                "reasons": ["逐论断判定字段不完整或含未知字段"],
                "decision": None,
            }
        if (
            not isinstance(claim.get("text"), str)
            or claim.get("status") not in CLAIM_STATUSES
            or not isinstance(claim.get("evidence_chunk_ids"), list)
            or not isinstance(claim.get("citation_chunk_ids"), list)
            or not isinstance(claim.get("reason"), str)
        ):
            return {
                "status": "pending",
                "reasons": ["逐论断判定字段类型或状态无效"],
                "decision": None,
            }
        evidence_ids = claim.get("evidence_chunk_ids")
        cited_ids = claim.get("citation_chunk_ids")
        if any(
            not isinstance(item, str) or not item
            for item in [*evidence_ids, *cited_ids]
        ):
            return {
                "status": "pending",
                "reasons": ["逐论断判定含无效证据或引用 ID"],
                "decision": None,
            }
        if any(item not in visible_ids | standard_ids for item in evidence_ids):
            return {
                "status": "pending",
                "reasons": ["逐论断判定的证据位置不在本题可见或标准原文中"],
                "decision": None,
            }
        normalized_claims.append(copy.deepcopy(dict(claim)))
    forbidden = raw.get("forbidden_conclusions")
    if not isinstance(forbidden, list):
        return {
            "status": "pending",
            "reasons": ["裁判缺少禁止结论检查数组"],
            "decision": None,
        }
    expected_forbidden = {
        str(item) for item in sample.get("forbidden_conclusions", [])
    }
    actual_forbidden: set[str] = set()
    normalized_forbidden: list[dict[str, Any]] = []
    for item in forbidden:
        if not isinstance(item, Mapping) or set(item) != _REVIEW_FORBIDDEN_FIELDS:
            return {
                "status": "pending",
                "reasons": ["禁止结论检查字段不完整"],
                "decision": None,
            }
        if (
            not isinstance(item.get("conclusion"), str)
            or not isinstance(item.get("present"), bool)
            or not isinstance(item.get("reason"), str)
        ):
            return {
                "status": "pending",
                "reasons": ["禁止结论检查字段类型无效"],
                "decision": None,
            }
        actual_forbidden.add(item["conclusion"])
        normalized_forbidden.append(copy.deepcopy(dict(item)))
    if actual_forbidden != expected_forbidden:
        return {
            "status": "pending",
            "reasons": ["禁止结论检查没有覆盖全部预设结论"],
            "decision": None,
        }
    answer_parts = [
        part.strip()
        for part in re.split(r"[。；;\n]+", str(sample.get("answer", "")))
        if part.strip()
    ]
    claim_texts = [
        str(item.get("text", ""))
        for item in normalized_claims
    ]

    def compact(value: str) -> str:
        return "".join(
            character.lower() for character in value if character.isalnum()
        )

    compact_claims = [compact(text) for text in claim_texts if compact(text)]
    unchecked = [
        part
        for part in answer_parts
        if compact(part)
        and not any(
            compact(part) in claim_text or claim_text in compact(part)
            for claim_text in compact_claims
        )
    ]
    if unchecked:
        return {
            "status": "pending",
            "reasons": [
                "裁判未逐条检查完整回答中的陈述：" + "；".join(unchecked[:3])
            ],
            "decision": None,
        }
    return {
        "status": "reviewed",
        "reasons": [],
        "decision": {
            "points": normalized_points,
            "claims": normalized_claims,
            "forbidden_conclusions": normalized_forbidden,
            "notes": str(raw.get("notes", "")),
        },
    }


def call_judge(
    judge: Any,
    sample: Mapping[str, Any],
    *,
    extra_secrets: Sequence[str] = (),
) -> dict[str, Any]:
    """调用裁判对象并统一记录失败与用量。"""

    judge_call = getattr(judge, "judge", None)
    if callable(judge_call):
        try:
            raw = judge_call(sample)
            usage = {"available": False, "source": "offline_fixed_judge"}
        except Exception as error:
            return {
                "status": "pending",
                "reasons": [f"裁判调用失败：{error}"],
                "decision": None,
                "usage": {"available": False, "source": "judge_error"},
                "error": {"kind": "judge_error", "message": str(error)},
            }
    else:
        complete = getattr(judge, "complete_json", None)
        if not callable(complete):
            _fail("裁判对象必须提供 judge(sample) 或 complete_json(messages, stage=...)")
        prompt = _judge_messages(sample)
        try:
            result = complete(prompt, stage="judge")
        except Exception as error:
            return {
                "status": "pending",
                "reasons": [f"裁判调用失败：{error}"],
                "decision": None,
                "usage": {"available": False, "source": "judge_error"},
                "error": {"kind": "judge_error", "message": str(error)},
            }
        if isinstance(result, Mapping):
            ok = bool(result.get("ok"))
            content = result.get("content")
            usage = copy.deepcopy(dict(result.get("usage", {})))
            error = result.get("error")
            if not ok:
                return {
                    "status": "pending",
                    "reasons": [f"裁判调用未成功：{error or 'unknown'}"],
                    "decision": None,
                    "raw_decision": None,
                    "usage": usage,
                    "error": copy.deepcopy(error),
                }
            raw = content
        else:
            ok = bool(getattr(result, "ok", False))
            content = getattr(result, "content", None)
            raw_usage = getattr(result, "usage", {})
            usage = copy.deepcopy(dict(raw_usage))
            if not isinstance(raw_usage, Mapping):
                usage = {"available": False, "source": "injected_judge"}
            error = {
                "kind": getattr(result, "error_kind", None),
                "message": getattr(result, "error", None),
            }
            if not ok:
                return {
                    "status": "pending",
                    "reasons": [f"裁判调用未成功：{error or 'unknown'}"],
                    "decision": None,
                    "raw_decision": None,
                    "usage": usage,
                    "error": error,
                }
            raw = content
    checked = validate_review_decision(raw, sample)
    checked["raw_decision"] = copy.deepcopy(raw)
    checked["usage"] = usage
    return checked


def _judge_messages(sample: Mapping[str, Any]) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "你是独立的论文问答评测裁判。只依据本题规则、必要历史、完整回答和"
                "可见原文判断。检查回答全文中的每一条可核实陈述，不能只检查 claims。"
                "先按句号、分号或换行逐句拆开回答；claims[].text 必须逐字复制回答"
                "原句，不得改写、合并或省略。每条可独立核实的事实、数字、归属或"
                "因果判断都必须单独列入 claims，不能以概述代替逐条审计。"
                "只输出一个 JSON 对象，首字符必须是 {，不得使用 Markdown 代码块、"
                "前后解释或其他文本。顶层必须包含 ready 和 "
                "statement_audit_complete，值均为 true；"
                "points 对 required_points 和 optional_points 逐项给出 text、kind、"
                "status(covered/missing/incorrect)、reason；claims 对每条陈述给出 "
                "text、status(supported/contradicted/unsupported)、"
                "evidence_chunk_ids、citation_chunk_ids、reason；"
                "forbidden_conclusions 对每条预设结论给出 conclusion、present、reason。"
                "若字段不清或无法判定，ready 设 false 并在 pending_reason 说明。"
            ),
        },
        {
            "role": "user",
            "content": json.dumps(sample, ensure_ascii=False, separators=(",", ":")),
        },
    ]


def _semantic_fields(
    record: Mapping[str, Any],
    selected: Mapping[str, Any] | None,
    review: Mapping[str, Any] | None,
) -> dict[str, Any]:
    scoring = record["scoring"]
    required = [
        str(item) for item in scoring.get("required_points", [])
    ]
    optional = [
        str(item) for item in scoring.get("optional_points", [])
    ]
    if selected is None:
        return {
            "review_status": "not_applicable",
            "strict_success": False,
            "required_covered": 0,
            "required_total": len(required),
            "coverage": 0.0 if required else None,
            "optional_covered": 0,
            "optional_total": len(optional),
            "claims": [],
            "claims_supported": 0,
            "claims_supported_denominator": 0,
            "forbidden_present": [],
            "semantic_failure_reasons": ["execution_not_completed"],
            "reasons": ["没有完成且合规的计分尝试。"],
        }
    if review is None:
        return {
            "review_status": "pending",
            "strict_success": None,
            "required_covered": None,
            "required_total": len(required),
            "coverage": None,
            "optional_covered": None,
            "optional_total": len(optional),
            "claims": [],
            "claims_supported": None,
            "claims_supported_denominator": None,
            "forbidden_present": [],
            "semantic_failure_reasons": ["review_pending"],
            "reasons": ["语义评审尚未完成。"],
        }
    if review.get("status") != "reviewed" or not isinstance(
        review.get("decision"), Mapping
    ):
        return {
            "review_status": "pending",
            "strict_success": None,
            "required_covered": None,
            "required_total": len(required),
            "coverage": None,
            "optional_covered": None,
            "optional_total": len(optional),
            "claims": [],
            "claims_supported": None,
            "claims_supported_denominator": None,
            "forbidden_present": [],
            "semantic_failure_reasons": ["review_pending"],
            "reasons": list(review.get("reasons", [])),
        }
    decision = review["decision"]
    points = decision["points"]
    required_results = [
        item for item in points if item.get("kind") == "required"
    ]
    optional_results = [
        item for item in points if item.get("kind") == "optional"
    ]
    required_covered = sum(
        item.get("status") == "covered" for item in required_results
    )
    optional_covered = sum(
        item.get("status") == "covered" for item in optional_results
    )
    claims = decision["claims"]
    supported = sum(item.get("status") == "supported" for item in claims)
    forbidden_present = [
        item["conclusion"]
        for item in decision["forbidden_conclusions"]
        if item.get("present") is True
    ]
    reasons: list[str] = []
    if required_covered != len(required):
        reasons.append("missing_or_incorrect_required_point")
    if forbidden_present:
        reasons.append("forbidden_conclusion")
    if any(item.get("status") != "supported" for item in claims):
        reasons.append("unsupported_or_contradicted_claim")
    if "answer" in scoring.get("expected_actions", []) and any(
        item.get("status") == "supported"
        and not item.get("citation_chunk_ids")
        for item in claims
    ):
        reasons.append("claim_missing_citation")
    semantic_failure_reasons = reasons
    if review.get("status") != "reviewed":
        semantic_failure_reasons = []
    return {
        "review_status": "reviewed",
        "required_covered": required_covered,
        "required_total": len(required),
        "coverage": (
            required_covered / len(required) if required else None
        ),
        "optional_covered": optional_covered,
        "optional_total": len(optional),
        "claims": copy.deepcopy(claims),
        "claims_supported": supported,
        "claims_supported_denominator": len(claims),
        "forbidden_present": forbidden_present,
        "semantic_failure_reasons": semantic_failure_reasons,
        "reasons": [
            item.get("reason")
            for item in points
            if item.get("status") != "covered"
        ],
        "strict_ready": True,
    }


def _request_memory_entries(
    request: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    if not isinstance(request, Mapping):
        return []
    entries: list[dict[str, Any]] = []
    messages = request.get("messages", [])
    if not isinstance(messages, list):
        return []
    for message in messages:
        if not isinstance(message, Mapping) or message.get("role") != "system":
            continue
        content = message.get("content")
        if not isinstance(content, str) or not content.startswith(
            MEMORY_MESSAGE_PREFIX
        ):
            continue
        try:
            payload = strict_json_loads(content[len(MEMORY_MESSAGE_PREFIX) :])
        except AgentEvaluationError:
            continue
        if isinstance(payload, Mapping) and isinstance(payload.get("entry"), Mapping):
            entries.append(copy.deepcopy(dict(payload["entry"])))
    return entries


def _state_contains_condition(
    entries: Sequence[Mapping[str, Any]],
    expected: Mapping[str, Any],
    *,
    strategy: str,
) -> bool:
    object_value = str(expected.get("object") or "")
    dimension = str(expected.get("dimension") or "")
    value = str(expected.get("value") or "")
    if value in {"", "None"}:
        return False
    dimension_key = {
        "范围": "condition:scope",
        "指标": "condition:metric",
        "格式": "condition:output",
    }.get(dimension, "")
    if strategy == "shared":
        return any(
            entry.get("key") == "current_user_condition"
            and object_value in str(entry.get("value", ""))
            and value in str(entry.get("value", ""))
            for entry in entries
        )
    by_key = {
        str(entry.get("key")): str(entry.get("value", ""))
        for entry in entries
        if entry.get("status", "active") == "active"
    }
    return (
        by_key.get("condition:object") == object_value
        and bool(dimension_key)
        and by_key.get(dimension_key) == value
    )


def memory_diagnostics(
    *,
    plan_unit: Mapping[str, Any],
    record: Mapping[str, Any],
    selected: Mapping[str, Any] | None,
    scoring: Mapping[str, Any],
) -> dict[str, Any] | None:
    if record.get("collection") != "memory_update":
        return None
    config = plan_unit["agent_config"]
    strategy = str(config.get("memory_write_strategy", "slot"))
    driver = record["driver"]
    history = [
        {
            "turn_id": turn.get("turn_id"),
            "message": turn.get("message"),
            "answer": turn.get("answer"),
        }
        for turn in driver.get("history", [])
        if isinstance(turn, Mapping)
    ]
    all_memory = memory_entries_for_history(history, strategy=strategy)
    expected = record["scoring"].get("expected_condition", {})
    expected_value = (
        str(expected.get("value"))
        if isinstance(expected, Mapping)
        else ""
    )
    condition_applicable = expected_value not in {"", "None"}
    correction_required = (
        isinstance(record.get("scoring"), Mapping)
        and record["scoring"].get("variant") == "explicit_correction"
    )
    state_trace = {
        "write_strategy": strategy,
        "history_version": driver.get("history_version"),
        "entries": copy.deepcopy(all_memory),
        "active": [
            copy.deepcopy(item)
            for item in all_memory
            if item.get("status", "active") == "active"
        ],
        "expected": copy.deepcopy(dict(expected)),
    }
    state_ok = _state_contains_condition(
        all_memory, expected, strategy=strategy
    )
    if selected is None:
        return {
            "state": state_trace,
            "state_ok_after_write": state_ok,
            "first_request_state_ok": False,
            "source_turn": expected.get("source_turn"),
            "budget_omitted": [],
            "trim_reasons": [],
            "first_request_conditions": [],
            "final_visible_evidence_ids": [],
            "target_evidence_ids": [
                chunk_id
                for evidence in record["scoring"].get("evidence", [])
                for chunk_id in evidence.get("chunk_ids", [])
            ],
            "target_evidence_hit": False,
            "failure_stage": "execution",
            "condition_applicable": condition_applicable,
            "condition_preserved": state_ok if condition_applicable else None,
            "correction_required": correction_required,
            "correction_applied": False if correction_required else None,
            "stale_value_misused": (
                bool(scoring.get("forbidden_present"))
                if correction_required
                else None
            ),
        }
    requests = selected.get("model_requests", [])
    first_request = requests[0] if requests else None
    first_memory = _request_memory_entries(first_request)
    first_ok = _state_contains_condition(
        first_memory, expected, strategy=strategy
    )
    context = (
        first_request.get("context", {})
        if isinstance(first_request, Mapping)
        else {}
    )
    omitted_memory = (
        context.get("omitted_memory_ids", [])
        if isinstance(context, Mapping)
        else []
    )
    trim_reasons = (
        context.get("trim_reasons", [])
        if isinstance(context, Mapping)
        else []
    )
    target_ids = {
        str(chunk_id)
        for evidence in record["scoring"].get("evidence", [])
        if isinstance(evidence, Mapping)
        for chunk_id in evidence.get("chunk_ids", [])
    }
    citation_ids = {
        str(item.get("chunk_id"))
        for item in selected.get("citations", [])
        if isinstance(item, Mapping) and item.get("chunk_id")
    }
    visible_ids = _last_request_visible_ids(selected)
    target_hit = bool(target_ids & visible_ids)
    strict = scoring.get("strict_success")
    if strict is True:
        stage = "none"
    elif not state_ok:
        stage = "write_error"
    elif not first_ok:
        stage = (
            "budget_load_error"
            if isinstance(omitted_memory, list) and omitted_memory
            else "load_error"
        )
    elif not target_hit:
        stage = "retrieval_error"
    elif not (target_ids & citation_ids):
        stage = "reading_or_citation_error"
    else:
        stage = "reading_error"
    return {
        "state": state_trace,
        "state_ok_after_write": state_ok,
        "first_request_state_ok": first_ok,
        "source_turn": expected.get("source_turn"),
        "budget_omitted": copy.deepcopy(omitted_memory),
        "trim_reasons": copy.deepcopy(trim_reasons),
        "first_request_conditions": first_memory,
        "final_visible_evidence_ids": sorted(visible_ids),
        "target_evidence_ids": sorted(target_ids),
        "target_evidence_hit": target_hit,
        "failure_stage": stage,
        "condition_applicable": condition_applicable,
        "condition_preserved": state_ok if condition_applicable else None,
        "correction_required": correction_required,
        "correction_applied": (
            state_ok and first_ok and strict is True
            if correction_required
            else None
        ),
        "stale_value_misused": (
            bool(scoring.get("forbidden_present"))
            if correction_required
            else None
        ),
    }


def _fault_diagnostics(
    *,
    plan_unit: Mapping[str, Any],
    record: Mapping[str, Any],
    selected: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if record.get("collection") != "fault":
        return None
    injection = plan_unit.get("fault_injection")
    if not isinstance(injection, Mapping):
        return {
            "branch": "natural",
            "injected": False,
            "fault_type": None,
            "triggered": None,
            "recovered": None,
        }
    fault_type = str(injection.get("type"))
    triggered = False
    evidence: list[str] = []
    if selected is not None:
        marker = f"[fault:{fault_type}]"
        for tool_call in selected.get("tool_calls", []):
            if not isinstance(tool_call, Mapping):
                continue
            raw = tool_call.get("raw_result")
            if isinstance(raw, Mapping):
                observed = raw.get("fault_injection")
                if (
                    isinstance(observed, Mapping)
                    and observed.get("type") == fault_type
                ):
                    triggered = True
                    evidence.append(
                        f"{tool_call.get('name')}:"
                        f"{tool_call.get('tool_call_id')}"
                    )
            error = tool_call.get("error")
            serialized = json.dumps(
                error, ensure_ascii=False, default=str
            )
            if marker in serialized:
                triggered = True
                evidence.append(
                    f"{tool_call.get('name')}:"
                    f"{tool_call.get('tool_call_id')}"
                )
    return {
        "branch": "injected",
        "injected": True,
        "fault_type": fault_type,
        "triggered": triggered,
        "recovered": None,
        "trigger_evidence": sorted(set(evidence)),
        "trigger_rule": injection.get("trigger_rule"),
        "recovery_rule": injection.get("recovery_rule"),
    }


def evaluate_unit(
    *,
    plan_unit: Mapping[str, Any],
    record: Mapping[str, Any],
    archive: Mapping[str, Any],
    review: Mapping[str, Any] | None,
    resource_identity: Mapping[str, Any],
    raw_paths: Mapping[str, str],
) -> dict[str, Any]:
    selected, attempts = _selected_raw_attempt(plan_unit, archive)
    action_info = (
        _action_error(record, selected, resource_identity)
        if selected is not None
        else {
            "expected_actions": [
                ACTION_ALIAS_TO_RUNNER.get(str(item), str(item))
                for item in record["scoring"].get("expected_actions", [])
            ],
            "actual_action": None,
            "action_ok": False,
            "actual_path": None,
            "acceptable_paths": copy.deepcopy(
                record["scoring"].get("acceptable_paths", [])
            ),
            "path_ok": False,
            "citation_ok": False,
            "citation_errors": ["没有完成且合规的计分尝试"],
            "citation_ids": [],
            "used_search": False,
        }
    )
    semantic = _semantic_fields(record, selected, review)
    selected_plan_attempt = next(
        (
            item
            for item in plan_unit.get("attempts", [])
            if isinstance(item, Mapping)
            and item.get("attempt_id")
            == (selected and selected.get("attempt_id"))
        ),
        None,
    )
    execution_compliant = bool(
        selected is not None
        and (
            selected_plan_attempt is None
            or selected_plan_attempt.get("compliant") is True
        )
    )
    if selected is None:
        strict: bool | None = False
    elif semantic.get("review_status") != "reviewed":
        strict = None
    else:
        strict = bool(
            execution_compliant
            and action_info["action_ok"]
            and action_info["path_ok"]
            and action_info["citation_ok"]
            and semantic["required_covered"] == semantic["required_total"]
            and not semantic["forbidden_present"]
            and all(
                claim.get("status") == "supported"
                for claim in semantic.get("claims", [])
            )
            and selected.get("action") != "partial_answer"
        )
    fault = _fault_diagnostics(
        plan_unit=plan_unit,
        record=record,
        selected=selected,
    )
    if fault is not None and fault.get("injected") is True:
        if fault.get("triggered") is not True:
            strict = False if selected is not None else strict
        else:
            fault["recovered"] = strict
    failure_reasons: list[str] = []
    if selected is None:
        failure_reasons.append("execution_not_completed")
    if selected is not None and not execution_compliant:
        failure_reasons.append("non_compliant_execution")
    if selected is not None and not action_info["action_ok"]:
        failure_reasons.append("action_mismatch")
    if selected is not None and not action_info["path_ok"]:
        failure_reasons.append("unacceptable_path")
    if selected is not None and not action_info["citation_ok"]:
        failure_reasons.append("citation_invalid")
    if semantic.get("review_status") == "reviewed":
        failure_reasons.extend(semantic.get("semantic_failure_reasons", []))
    if (
        fault is not None
        and fault.get("injected") is True
        and fault.get("triggered") is not True
    ):
        failure_reasons.append("fault_not_triggered")
    row = {
        "schema_version": SCORE_SCHEMA_VERSION,
        "config_id": plan_unit["config_id"],
        "unit_id": plan_unit["unit_id"],
        "record_id": plan_unit["record_id"],
        "collection": record.get("collection"),
        "category": record.get("category"),
        "session_id": plan_unit.get("internal_session_id"),
        "turn_id": plan_unit.get("turn_id"),
        "round": record.get("round"),
        "split": record.get("split"),
        "budget": record.get("budget", plan_unit["agent_config"].get("max_input_tokens")),
        "initial_state": record.get("driver", {}).get(
            "history_version",
            record.get("driver", {}).get("history_mode", "empty"),
        ),
        "history_version": record.get("driver", {}).get("history_version"),
        "selected_attempt_id": selected and selected.get("attempt_id"),
        "execution_status": (
            "completed"
            if selected is not None
            else next(
                (
                    item.get("status")
                    for item in reversed(attempts)
                    if item.get("status") != "completed"
                ),
                "missing",
            )
        ),
        "execution_compliant": execution_compliant if selected else False,
        "attempts": copy.deepcopy(attempts),
        "actual_action": action_info["actual_action"],
        "expected_actions": action_info["expected_actions"],
        "action_ok": action_info["action_ok"],
        "acceptable_paths": action_info["acceptable_paths"],
        "actual_path": action_info["actual_path"],
        "path_ok": action_info["path_ok"],
        "citation_ok": action_info["citation_ok"],
        "citation_errors": action_info["citation_errors"],
        "citation_ids": action_info["citation_ids"],
        "review_status": semantic["review_status"],
        "strict_success": strict,
        "required_covered": semantic["required_covered"],
        "required_total": semantic["required_total"],
        "coverage": semantic["coverage"],
        "optional_covered": semantic["optional_covered"],
        "optional_total": semantic["optional_total"],
        "claims": copy.deepcopy(semantic.get("claims", [])),
        "claims_supported": semantic.get("claims_supported"),
        "claims_supported_denominator": semantic.get(
            "claims_supported_denominator"
        ),
        "forbidden_present": semantic.get("forbidden_present", []),
        "failure_reasons": sorted(set(failure_reasons)),
        "evidence_links": {
            **copy.deepcopy(dict(raw_paths)),
            "attempt_fragment": (
                f"{raw_paths.get('session', '')}#"
                f"{plan_unit.get('turn_id')}/{selected and selected.get('attempt_id')}"
            ),
        },
    }
    diagnostics = memory_diagnostics(
        plan_unit=plan_unit,
        record=record,
        selected=selected,
        scoring=row,
    )
    if diagnostics is not None:
        row["memory_diagnostics"] = diagnostics
    if fault is not None:
        row["fault_diagnostics"] = fault
    return row


def _aggregate_attempt_usage(
    archives: Sequence[Mapping[str, Any]],
    *,
    config_id: str,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    usages: list[Mapping[str, Any]] = []
    estimated_usages: list[Mapping[str, Any]] = []
    model_calls = 0
    search_calls = 0
    tool_calls = 0
    latencies: list[float] = []
    attempt_count = 0
    for archive in archives:
        for turn in archive.get("turns", []):
            for attempt in turn.get("attempts", []):
                attempt_count += 1
                requests = attempt.get("model_requests", [])
                model_calls += len(requests)
                tools = attempt.get("tool_calls", [])
                tool_calls += len(tools)
                search_calls += sum(
                    isinstance(item, Mapping)
                    and item.get("name") == "search_papers"
                    for item in tools
                )
                if attempt.get("status") not in {"running"}:
                    start = attempt.get("started_at")
                    end = attempt.get("completed_at")
                    if isinstance(start, str) and isinstance(end, str):
                        try:
                            latencies.append(
                                max(
                                    0.0,
                                    (_as_time(end) - _as_time(start)).total_seconds()
                                    * 1000,
                                )
                            )
                        except AgentEvaluationError:
                            pass
                for request in requests:
                    if isinstance(request, Mapping) and isinstance(
                        request.get("usage"), Mapping
                    ):
                        usages.append(request["usage"])
                    if isinstance(request, Mapping) and isinstance(
                        request.get("estimated_usage"), Mapping
                    ):
                        estimated_usages.append(request["estimated_usage"])
    input_subtotal = sum(
        int(item.get("input_tokens"))
        for item in usages
        if isinstance(item.get("input_tokens"), int)
    )
    output_subtotal = sum(
        int(item.get("output_tokens"))
        for item in usages
        if isinstance(item.get("output_tokens"), int)
    )
    total_subtotal = sum(
        int(item.get("total_tokens"))
        for item in usages
        if isinstance(item.get("total_tokens"), int)
    )
    complete = bool(usages) and all(
        isinstance(item.get("input_tokens"), int)
        and isinstance(item.get("output_tokens"), int)
        and isinstance(item.get("total_tokens"), int)
        for item in usages
    )
    estimated_input = sum(
        int(item.get("input_tokens"))
        for item in estimated_usages
        if isinstance(item.get("input_tokens"), int)
    )
    estimated_output = sum(
        int(item.get("output_token_reserve"))
        for item in estimated_usages
        if isinstance(item.get("output_token_reserve"), int)
    )
    estimated_total = sum(
        int(item.get("total_token_upper_bound"))
        for item in estimated_usages
        if isinstance(item.get("total_token_upper_bound"), int)
    )
    estimated_complete = bool(estimated_usages) and all(
        isinstance(item.get("input_tokens"), int)
        and isinstance(item.get("output_token_reserve"), int)
        and isinstance(item.get("total_token_upper_bound"), int)
        for item in estimated_usages
    )
    sorted_latencies = sorted(latencies)

    def percentile(values: Sequence[float], fraction: float) -> float | None:
        if not values:
            return None
        index = max(0, math.ceil(len(values) * fraction) - 1)
        return round(values[index], 3)

    pricing = config.get("pricing")
    cost: float | None = None
    if (
        complete
        and isinstance(pricing, Mapping)
        and isinstance(pricing.get("input_usd_per_million"), (int, float))
        and isinstance(pricing.get("output_usd_per_million"), (int, float))
    ):
        cost = round(
            input_subtotal
            * float(pricing["input_usd_per_million"])
            / 1_000_000
            + output_subtotal
            * float(pricing["output_usd_per_million"])
            / 1_000_000,
            8,
        )
    return {
        "attempt_count": attempt_count,
        "model_calls": model_calls,
        "search_calls": search_calls,
        "tool_calls": tool_calls,
        "usage": {
            "available": complete,
            "input_tokens": input_subtotal if complete else None,
            "output_tokens": output_subtotal if complete else None,
            "total_tokens": total_subtotal if complete else None,
            "known_subtotals": {
                "input_tokens": input_subtotal,
                "output_tokens": output_subtotal,
                "total_tokens": total_subtotal,
            },
            "request_count": len(usages),
            "complete_request_count": sum(
                isinstance(item.get("input_tokens"), int)
                and isinstance(item.get("output_tokens"), int)
                and isinstance(item.get("total_tokens"), int)
                for item in usages
            ),
        },
        "estimated_usage": {
            "available": estimated_complete,
            "input_tokens": estimated_input if estimated_complete else None,
            "output_token_reserve": (
                estimated_output if estimated_complete else None
            ),
            "total_token_upper_bound": (
                estimated_total if estimated_complete else None
            ),
            "known_subtotals": {
                "input_tokens": estimated_input,
                "output_token_reserve": estimated_output,
                "total_token_upper_bound": estimated_total,
            },
            "request_count": len(estimated_usages),
            "method": "utf8_byte_estimate_v1",
        },
        "latency_ms": {
            "p50": percentile(sorted_latencies, 0.5),
            "p95": percentile(sorted_latencies, 0.95),
            "sample_count": len(sorted_latencies),
        },
        "cost_usd": cost,
        "cost_status": "known" if cost is not None else "unknown",
    }


def _ratio(numerator: int, denominator: int) -> dict[str, Any]:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "rate": numerator / denominator if denominator else None,
    }


def _config_summary(
    rows: Sequence[Mapping[str, Any]],
    *,
    planned: int,
    archives: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
    card: str,
) -> dict[str, Any]:
    completed = sum(row["execution_status"] == "completed" for row in rows)
    failed = planned - completed
    pending = sum(row["review_status"] == "pending" for row in rows)
    reviewed = sum(row["review_status"] == "reviewed" for row in rows)
    confirmed_success = sum(row["strict_success"] is True for row in rows)
    confirmed_failure = sum(row["strict_success"] is False for row in rows)
    answer_rows = [
        row for row in rows if "answer" in row.get("expected_actions", [])
    ]
    coverage_known = [
        float(row["coverage"])
        for row in answer_rows
        if isinstance(row.get("coverage"), (int, float))
    ]
    coverage_sum = sum(coverage_known)
    coverage_denominator = len(coverage_known)
    optional_total = sum(int(row.get("optional_total") or 0) for row in rows)
    optional_covered = sum(
        int(row.get("optional_covered") or 0)
        for row in rows
        if row.get("review_status") == "reviewed"
    )
    optional_known = sum(
        row.get("review_status") == "reviewed" for row in rows
    )
    claims = [
        claim for row in rows for claim in row.get("claims", [])
    ]
    supported_claims = sum(
        claim.get("status") == "supported" for claim in claims
    )
    merged_rows = [row for row in rows]
    session_rows: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("round") is not None and row.get("session_id"):
            session_rows[str(row["session_id"])].append(row)
    session_cards = {"QA-pilot", "Q", "C-8k", "C-16k"}
    sessions_total = len(session_rows) if card in session_cards else 0
    session_size = 16 if card in {"C-8k", "C-16k"} else 4
    sessions_all_correct = sum(
        len(items) == session_size
        and all(item.get("strict_success") is True for item in items)
        for items in session_rows.values()
    ) if card in session_cards else 0
    usage = _aggregate_attempt_usage(
        archives, config_id=str(config["id"]), config=config
    )
    total_tokens = usage["usage"]["total_tokens"]
    token_per_success = (
        total_tokens / confirmed_success
        if isinstance(total_tokens, int) and confirmed_success
        else None
    )
    cost = usage["cost_usd"]
    cost_per_success = (
        cost / confirmed_success
        if isinstance(cost, (int, float)) and confirmed_success
        else None
    )
    result = {
        "planned": planned,
        "sources": {
            "generation": config.get("generation_source"),
            "retrieval": config.get("retrieval_source"),
            "model": copy.deepcopy(config.get("model")),
            "pricing": copy.deepcopy(config.get("pricing")),
        },
        "execution": {
            "completed": completed,
            "failed": failed,
            "missing": sum(
                row["execution_status"] == "missing" for row in rows
            ),
        },
        "review": {
            "reviewed": reviewed,
            "pending": pending,
            "not_applicable": sum(
                row["review_status"] == "not_applicable" for row in rows
            ),
        },
        "strict_task_success": {
            **_ratio(confirmed_success, planned),
            "rate": (
                confirmed_success / planned if pending == 0 and planned else None
            ),
            "confirmed_success": confirmed_success,
            "confirmed_failure": confirmed_failure,
            "pending": pending,
        },
        "session_all_correct": (
            _ratio(sessions_all_correct, sessions_total)
            if card in session_cards
            else None
        ),
        "category_success": {
            category: _ratio(
                sum(
                    row.get("strict_success") is True
                    for row in rows
                    if row.get("category") == category
                ),
                sum(row.get("category") == category for row in rows),
            )
            for category in sorted(
                {
                    str(row.get("category"))
                    for row in rows
                    if row.get("category")
                }
            )
        },
        "semantic_point_coverage": {
            "sum_of_round_coverage": coverage_sum,
            "reviewed_response_units": coverage_denominator,
            "planned_response_units": len(answer_rows),
            "mean": (
                coverage_sum / coverage_denominator
                if coverage_denominator
                else None
            ),
            "equal_weight": True,
        },
        "optional_information": {
            "covered": optional_covered,
            "total": optional_total,
            "rate": (
                optional_covered / optional_total
                if optional_total and optional_known == len(rows)
                else None
            ),
            "reviewed_units": optional_known,
        },
        "claim_support": {
            **_ratio(supported_claims, len(claims)),
            "reviewed_claim_count": len(claims),
        },
        "citation_issues": {
            "answer_units": len(answer_rows),
            "invalid_citation_units": sum(
                "citation_invalid" in row.get("failure_reasons", [])
                and "answer" in row.get("expected_actions", [])
                for row in rows
            ),
            "answer_without_citation_units": sum(
                not row.get("citation_ids")
                and row.get("execution_status") == "completed"
                and "answer" in row.get("expected_actions", [])
                for row in rows
            ),
        },
        "usage": usage,
        "tokens_per_confirmed_success": token_per_success,
        "cost_per_confirmed_success_usd": cost_per_success,
    }
    if card == "D":
        result["decision"] = {
            "first_action_counts": dict(
                sorted(
                    Counter(
                        str(row.get("actual_action")) for row in rows
                    ).items()
                )
            ),
            "action_match": _ratio(
                sum(row.get("action_ok") is True for row in rows),
                len(rows),
            ),
        }
    if card == "F":
        injected = [
            row
            for row in rows
            if row.get("fault_diagnostics", {}).get("injected") is True
        ]
        natural = [
            row
            for row in rows
            if row.get("fault_diagnostics", {}).get("injected") is False
        ]
        triggered = [
            row
            for row in injected
            if row.get("fault_diagnostics", {}).get("triggered") is True
        ]
        result["fault_recovery"] = {
            "injected_planned": len(injected),
            "triggered": len(triggered),
            "untriggered": len(injected) - len(triggered),
            "triggered_and_recovered": sum(
                row.get("fault_diagnostics", {}).get("recovered") is True
                for row in triggered
            ),
            "natural_success": _ratio(
                sum(row.get("strict_success") is True for row in natural),
                len(natural),
            ),
            "by_type": dict(
                sorted(
                    Counter(
                        str(
                            row.get("fault_diagnostics", {}).get(
                                "fault_type"
                            )
                        )
                        for row in injected
                    ).items()
                )
            ),
        }
    if card == "M1":
        pair_rows = [
            row
            for row in rows
            if row.get("record_id") and row.get("memory_diagnostics") is not None
        ]
        condition_rows = [
            row
            for row in pair_rows
            if row.get("memory_diagnostics", {}).get(
                "condition_applicable"
            )
            is True
        ]
        correction_rows = [
            row
            for row in pair_rows
            if row.get("memory_diagnostics", {}).get(
                "correction_required"
            )
            is True
        ]
        result["memory_update"] = {
            "answer_units": len(answer_rows),
            "clarify_units": sum(
                row.get("expected_actions") == ["clarify"] for row in rows
            ),
            "diagnostic_stages": dict(
                sorted(
                    Counter(
                        row.get("memory_diagnostics", {}).get(
                            "failure_stage", "unknown"
                        )
                        for row in pair_rows
                    ).items()
                )
            ),
            "state_ok_after_write": sum(
                row.get("memory_diagnostics", {}).get(
                    "state_ok_after_write"
                )
                is True
                for row in rows
            ),
            "first_request_state_ok": sum(
                row.get("memory_diagnostics", {}).get(
                    "first_request_state_ok"
                )
                is True
                for row in rows
            ),
            "target_evidence_hit": sum(
                row.get("memory_diagnostics", {}).get(
                    "target_evidence_hit"
                )
                is True
                for row in rows
            ),
            "condition_preserved": _ratio(
                sum(
                    row.get("memory_diagnostics", {}).get(
                        "condition_preserved"
                    )
                    is True
                    for row in condition_rows
                ),
                len(condition_rows),
            ),
            "first_request_complete": _ratio(
                sum(
                    row.get("memory_diagnostics", {}).get(
                        "first_request_state_ok"
                    )
                    is True
                    for row in condition_rows
                ),
                len(condition_rows),
            ),
            "condition_updated": _ratio(
                sum(
                    row.get("memory_diagnostics", {}).get(
                        "correction_applied"
                    )
                    is True
                    for row in correction_rows
                ),
                len(correction_rows),
            ),
            "stale_value_misused": _ratio(
                sum(
                    row.get("memory_diagnostics", {}).get(
                        "stale_value_misused"
                    )
                    is True
                    for row in correction_rows
                ),
                len(correction_rows),
            ),
            "final_evidence_hit": _ratio(
                sum(
                    row.get("memory_diagnostics", {}).get(
                        "target_evidence_hit"
                    )
                    is True
                    for row in condition_rows
                ),
                len(condition_rows),
            ),
            "citation_issue_units": _ratio(
                sum(
                    (
                        "citation_invalid"
                        in row.get("failure_reasons", [])
                        or not row.get("citation_ids")
                    )
                    and "answer" in row.get("expected_actions", [])
                    for row in rows
                ),
                len(answer_rows),
            ),
        }
    return result


def _review_accounting(run: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for filename, key in (
        ("manual_checks.json", "manual_checked"),
        ("adjudications.json", "adjudicated"),
    ):
        path = run / "reviews" / filename
        if not path.exists():
            counts[key] = 0
            continue
        payload = read_json(path, description=f"评审 {filename}")
        items = payload.get("items") if isinstance(payload, Mapping) else payload
        if not isinstance(items, list):
            _fail(f"reviews/{filename} 必须是数组或带 items 的对象")
        if any(not isinstance(item, Mapping) for item in items):
            _fail(f"reviews/{filename} 含非对象记录")
        counts[key] = len(items)
    return counts


def _review_usage_summary(
    *,
    reviews: Mapping[str, Mapping[str, Any]],
    config_ids: Sequence[str],
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    judge = manifest.get("judge")
    pricing = judge.get("pricing") if isinstance(judge, Mapping) else None
    result: dict[str, Any] = {}
    for config_id in config_ids:
        relevant = [
            review
            for key, review in reviews.items()
            if key.startswith(f"{config_id}/")
            and isinstance(review, Mapping)
        ]
        usages = [
            review.get("usage")
            for review in relevant
            if isinstance(review.get("usage"), Mapping)
        ]
        input_tokens = sum(
            int(item.get("input_tokens"))
            for item in usages
            if isinstance(item.get("input_tokens"), int)
        )
        output_tokens = sum(
            int(item.get("output_tokens"))
            for item in usages
            if isinstance(item.get("output_tokens"), int)
        )
        total_tokens = sum(
            int(item.get("total_tokens"))
            for item in usages
            if isinstance(item.get("total_tokens"), int)
        )
        complete = bool(usages) and len(usages) == len(relevant) and all(
            isinstance(item.get("input_tokens"), int)
            and isinstance(item.get("output_tokens"), int)
            and isinstance(item.get("total_tokens"), int)
            for item in usages
        )
        cost: float | None = None
        if (
            complete
            and isinstance(pricing, Mapping)
            and isinstance(pricing.get("input_usd_per_million"), (int, float))
            and isinstance(pricing.get("output_usd_per_million"), (int, float))
        ):
            cost = round(
                input_tokens
                * float(pricing["input_usd_per_million"])
                / 1_000_000
                + output_tokens
                * float(pricing["output_usd_per_million"])
                / 1_000_000,
                8,
            )
        result[config_id] = {
            "request_count": len(relevant),
            "usage": {
                "available": complete,
                "input_tokens": input_tokens if complete else None,
                "output_tokens": output_tokens if complete else None,
                "total_tokens": total_tokens if complete else None,
                "known_subtotals": {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": total_tokens,
                },
            },
            "cost_usd": cost,
            "cost_status": "known" if cost is not None else "unknown",
        }
    return result


def build_pairs(
    *,
    manifest: Mapping[str, Any],
    plan: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    records: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    config_ids = [str(item["id"]) for item in manifest["configurations"]]
    by_config = {
        config_id: [
            row for row in rows if row["config_id"] == config_id
        ]
        for config_id in config_ids
    }
    if len(config_ids) < 2:
        return {
            "schema_version": SCORE_SCHEMA_VERSION,
            "kind": "single_configuration",
            "configurations": config_ids,
            "comparisons": [],
        }
    left_id, right_id = config_ids[0], config_ids[1]
    key_fields = (
        "unit_id",
        "split",
        "budget",
        "initial_state",
    )
    if manifest.get("card_id") == "M1":
        key_fields = (*key_fields, "history_version")
    comparison = compare_configurations(
        by_config[left_id],
        by_config[right_id],
        key_fields=key_fields,
    )
    pair_rows: list[dict[str, Any]] = []
    if manifest.get("card_id") == "M1":
        record_by_id = records
        pair_plan = {
            pair_id
            for pair_id, items in _m1_pairs(record_by_id).items()
        }
        for pair_id in sorted(pair_plan):
            statuses: dict[str, bool | None] = {
                "left": None,
                "right": None,
            }
            reasons: list[str] = []
            left_sides: list[Mapping[str, Any]] = []
            right_sides: list[Mapping[str, Any]] = []
            for config_id, target in (
                (left_id, left_sides),
                (right_id, right_sides),
            ):
                members = _m1_pairs(record_by_id)[pair_id]
                side_rows = [
                    next(
                        (
                            row
                            for row in by_config[config_id]
                            if row["unit_id"] == unit_id
                        ),
                        None,
                    )
                    for unit_id in members
                ]
                target.extend(row for row in side_rows if row is not None)
                if any(row is None for row in side_rows):
                    reasons.append(f"{config_id}:missing_side")
                    continue
                if any(row.get("execution_status") != "completed" for row in side_rows):
                    statuses[
                        "left" if config_id == left_id else "right"
                    ] = False
                    continue
                if any(row.get("strict_success") is None for row in side_rows):
                    continue
                statuses[
                    "left" if config_id == left_id else "right"
                ] = all(row.get("strict_success") is True for row in side_rows)
            left_success = statuses["left"]
            right_success = statuses["right"]
            if left_success is None or right_success is None:
                outcome = "pending_or_excluded"
            elif not left_success and right_success:
                outcome = "improved"
            elif left_success and right_success:
                outcome = "both_success"
            elif left_success and not right_success:
                outcome = "degraded"
            else:
                outcome = "both_failed"
            pair_rows.append(
                {
                    "unit_id": pair_id,
                    "left_success": left_success,
                    "right_success": right_success,
                    "outcome": outcome,
                    "side_unit_ids": list(_m1_pairs(record_by_id)[pair_id]),
                    "excluded_reasons": reasons
                    + (
                        ["pending_review"]
                        if outcome == "pending_or_excluded"
                        and (
                            left_success is None or right_success is None
                        )
                        else []
                    ),
                }
            )
    return {
        "schema_version": SCORE_SCHEMA_VERSION,
        "kind": "configuration_comparison",
        "left": left_id,
        "right": right_id,
        "unit_comparison": comparison,
        "memory_pairs": pair_rows if manifest.get("card_id") == "M1" else None,
    }


def _m1_pairs(
    records: Mapping[str, Mapping[str, Any]],
) -> dict[str, list[str]]:
    pairs: dict[str, list[str]] = defaultdict(list)
    for record in records.values():
        scoring = record.get("scoring", {})
        if scoring.get("control_type") == "paired":
            unit_id = str(record.get("unit_id") or record.get("id"))
            pairs[str(scoring["pair_id"])].append(unit_id)
    return dict(pairs)


def _records_and_mapping(
    run_dir: Path,
    manifest: Mapping[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    inputs = manifest.get("inputs")
    if not isinstance(inputs, Mapping) or not isinstance(
        inputs.get("dataset_snapshot"), str
    ):
        _fail("manifest 缺少 inputs.dataset_snapshot")
    snapshot_path = run_dir / inputs["dataset_snapshot"]
    payload = read_json(snapshot_path, description="运行输入题库快照")
    actual_sha = canonical_sha256(payload)
    if actual_sha != inputs.get("dataset_content_sha256"):
        _fail("运行输入题库快照摘要与 manifest 不一致")
    records = payload.get("records") if isinstance(payload, Mapping) else None
    if not isinstance(records, list):
        _fail("运行输入题库快照缺少 records")
    record_ids: list[str] = []
    for record in records:
        if not isinstance(record, Mapping):
            _fail("运行输入题库快照 records 含非对象")
        record_id = record.get("id")
        if not isinstance(record_id, str) or not record_id:
            _fail("运行输入题库快照含空题号")
        record_ids.append(record_id)
    if len(record_ids) != len(set(record_ids)):
        _fail("运行输入题库快照存在重复题号")
    mapping = {
        str(record["id"]): copy.deepcopy(dict(record))
        for record in records
        if isinstance(record, Mapping) and record.get("id")
    }
    unit_mapping: dict[str, dict[str, Any]] = {}
    mapping_items = inputs.get("record_unit_mapping")
    if not isinstance(mapping_items, Mapping):
        _fail("manifest 缺少 inputs.record_unit_mapping")
    for unit_id, source_id in mapping_items.items():
        if (
            not isinstance(unit_id, str)
            or not unit_id
            or not isinstance(source_id, str)
            or source_id not in mapping
        ):
            _fail(f"计划单位映射无效：{unit_id!r} -> {source_id!r}")
        if unit_id in unit_mapping:
            _fail(f"计划单位映射重复：{unit_id}")
        record = copy.deepcopy(mapping[source_id])
        record["unit_id"] = str(unit_id)
        unit_mapping[str(unit_id)] = record
    if len(unit_mapping) != len(mapping):
        _fail(
            f"计划单位映射应覆盖全部 {len(mapping)} 道题，实际为 {len(unit_mapping)}"
        )
    return mapping, unit_mapping


def _archive_for_unit(
    run_dir: Path, plan_unit: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, str]]:
    config_id = str(plan_unit["config_id"])
    session_id = str(plan_unit["internal_session_id"])
    session_rel = (
        Path("raw") / config_id / "sessions" / f"{session_id}.json"
    )
    session_path = run_dir / session_rel
    if not session_path.exists():
        _fail(f"缺少会话存档：{session_rel.as_posix()}")
    try:
        archive = AgentSessionStore(run_dir / "raw" / config_id).load(
            session_id
        )
    except Exception as error:
        _fail(f"读取会话存档失败：{session_rel.as_posix()}（{error}）")
    return archive, {
        "session": session_rel.as_posix(),
        "trace": (
            Path("raw")
            / config_id
            / "traces"
            / f"{session_id}.jsonl"
        ).as_posix(),
    }


def _review_index(run_dir: Path) -> dict[str, dict[str, Any]]:
    path = run_dir / "reviews" / "map.json"
    if not path.exists():
        return {}
    payload = read_json(path, description="匿名评审映射")
    if not isinstance(payload, Mapping) or not isinstance(payload.get("items"), list):
        _fail("reviews/map.json 必须是带 items 数组的对象")
    result: dict[str, dict[str, Any]] = {}
    active_seen: set[str] = set()
    for item in payload["items"]:
        if not isinstance(item, Mapping):
            _fail("评审映射项必须是对象")
        key = f"{item.get('config_id')}/{item.get('unit_id')}"
        if item.get("active", True) is True:
            if key in active_seen:
                _fail(f"评审映射存在多个 active 身份：{key}")
            active_seen.add(key)
            result[key] = copy.deepcopy(dict(item))
            continue
        if key not in active_seen and key not in result:
            result[key] = copy.deepcopy(dict(item))
    for key, item in result.items():
        if not isinstance(item, Mapping) or not isinstance(
            item.get("review_id"), str
        ):
            _fail(f"评审映射 {key} 缺少 review_id")
    duplicates = [
        item.get("review_id")
        for item in payload["items"]
        if isinstance(item, Mapping)
    ]
    if len(duplicates) != len(set(duplicates)):
        _fail("评审映射存在重复 review_id")
    return result


def _load_reviews(
    run_dir: Path,
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    mapping = _review_index(run_dir)
    adjudications: dict[str, dict[str, Any]] = {}
    adjudication_path = run_dir / "reviews" / "adjudications.json"
    if adjudication_path.exists():
        raw = read_json(adjudication_path, description="人工裁决")
        items = (
            raw.get("items", [])
            if isinstance(raw, Mapping)
            else raw
        )
        if not isinstance(items, list):
            _fail("人工裁决必须是数组或带 items 的对象")
        for item in items:
            if not isinstance(item, Mapping) or not isinstance(
                item.get("review_id"), str
            ):
                _fail("人工裁决缺少 review_id")
            adjudications[item["review_id"]] = copy.deepcopy(dict(item))
    reviews: dict[str, dict[str, Any]] = {}
    for key, item in mapping.items():
        review_id = str(item["review_id"])
        decision_path = run_dir / "reviews" / "decisions" / f"{review_id}.json"
        if not decision_path.exists():
            reviews[key] = {
                "status": "pending",
                "reasons": ["评审调用未产生记录"],
                "decision": None,
            }
            continue
        stored = read_json(decision_path, description="匿名评审记录")
        if not isinstance(stored, Mapping) or stored.get("review_id") != review_id:
            _fail(f"评审记录身份损坏：{review_id}")
        sample_path = run_dir / "reviews" / "samples" / f"{review_id}.json"
        if not sample_path.exists():
            _fail(f"评审记录缺少匿名样例：{review_id}")
        sample = read_json(sample_path, description="匿名评审样例")
        sample_sha = canonical_sha256(sample)
        if sample_sha != item.get("sample_sha256"):
            _fail(f"匿名评审样例 {review_id} 与映射摘要不一致")
        if (
            isinstance(stored.get("sample_sha256"), str)
            and stored["sample_sha256"] != sample_sha
        ):
            _fail(f"匿名评审记录 {review_id} 与样例摘要不一致")
        if review_id in adjudications:
            resolution = validate_review_decision(
                adjudications[review_id].get("decision"), sample
            )
            resolution["usage"] = {"source": "human_adjudication"}
            resolution["adjudicator"] = adjudications[review_id].get(
                "adjudicator"
            )
            resolution["original_review"] = copy.deepcopy(dict(stored))
            reviews[key] = resolution
        else:
            raw_decision = stored.get(
                "raw_decision", stored.get("decision")
            )
            checked = validate_review_decision(raw_decision, sample)
            if (
                stored.get("status") != checked.get("status")
                or (
                    checked.get("status") == "reviewed"
                    and stored.get("decision") != checked.get("decision")
                )
            ):
                _fail(f"评审记录 {review_id} 的原始裁决与归一化结果不一致")
            checked["usage"] = copy.deepcopy(stored.get("usage", {}))
            reviews[key] = checked
    return mapping, reviews


def _compute_report_payload(
    run: Path,
    *,
    manifest: Mapping[str, Any],
    plan: Mapping[str, Any],
    unit_records: Mapping[str, Mapping[str, Any]],
    report_kind: str,
) -> dict[str, Any]:
    if report_kind not in {"initial", "rescore"}:
        _fail(f"报告版本类型非法：{report_kind!r}")
    plan_units = plan.get("units")
    if not isinstance(plan_units, list):
        _fail("plan.units 必须是数组")
    _verify_plan_contract(
        run,
        manifest=manifest,
        plan=plan,
        unit_records=unit_records,
    )
    _, reviews = _load_reviews(run)
    rows: list[dict[str, Any]] = []
    archive_cache: dict[str, dict[str, Any]] = {}
    for unit in plan_units:
        if not isinstance(unit, Mapping):
            _fail("plan.units 包含非对象")
        config_id = str(unit["config_id"])
        session_id = str(unit["internal_session_id"])
        cache_key = f"{config_id}/{session_id}"
        archive, raw_paths = _archive_for_unit(run, unit)
        archive_cache[cache_key] = archive
        record = unit_records[str(unit["unit_id"])]
        review = reviews.get(f"{config_id}/{unit['unit_id']}")
        rows.append(
            evaluate_unit(
                plan_unit=unit,
                record=record,
                archive=archive,
                review=review,
                resource_identity=manifest["resource_identity"],
                raw_paths=raw_paths,
            )
        )
    rows.sort(key=lambda row: (row["config_id"], row["unit_id"]))
    configs = {
        str(item["id"]): item
        for item in manifest.get("configurations", [])
        if isinstance(item, Mapping)
    }
    summary_configs: dict[str, Any] = {}
    for config_id, config in configs.items():
        config_rows = [row for row in rows if row["config_id"] == config_id]
        archives = [
            archive
            for key, archive in archive_cache.items()
            if key.startswith(f"{config_id}/")
        ]
        summary_configs[config_id] = _config_summary(
            config_rows,
            planned=len(config_rows),
            archives=archives,
            config=config,
            card=str(manifest.get("card_id", "")),
        )
    pairs = build_pairs(
        manifest=manifest,
        plan=plan,
        rows=rows,
        records=unit_records,
    )
    if manifest.get("card_id") == "M1" and len(configs) >= 2:
        left_id, right_id = list(configs)[:2]
        pair_items = pairs.get("memory_pairs") or []
        for output_id, source_config in (
            (left_id, left_id),
            (right_id, right_id),
        ):
            valid_pairs = [
                item
                for item in pair_items
                if item.get("left_success") is not None
                and item.get("right_success") is not None
            ]
            pass_key = "left_success" if source_config == left_id else "right_success"
            passed = sum(item.get(pass_key) is True for item in valid_pairs)
            summary_configs[output_id]["memory_update"]["pair_success"] = {
                **_ratio(passed, len(valid_pairs)),
                "planned": 6,
                "excluded": len(pair_items) - len(valid_pairs),
            }
        controls = [
            (record, record["scoring"]["control_type"])
            for record in unit_records.values()
            if record["scoring"].get("control_type") in {
                "missing_condition",
                "explicit_condition",
            }
        ]
        for config_id in configs:
            config_rows = {
                row["unit_id"]: row
                for row in rows
                if row["config_id"] == config_id
            }
            for control_type in ("missing_condition", "explicit_condition"):
                relevant = [
                    config_rows[unit_id]
                    for record, kind in controls
                    if kind == control_type
                    for unit_id in [record["unit_id"]]
                    if unit_id in config_rows
                ]
                summary_configs[config_id]["memory_update"][
                    f"{control_type}_success"
                ] = _ratio(
                    sum(row["strict_success"] is True for row in relevant),
                    len(relevant),
                )
            paired_side_rows = [
                row
                for row in rows
                if row["config_id"] == config_id
                and unit_records[row["unit_id"]]["scoring"].get("control_type")
                == "paired"
            ]
            summary_configs[config_id]["memory_update"]["paired_side_success"] = (
                _ratio(
                    sum(row["strict_success"] is True for row in paired_side_rows),
                    len(paired_side_rows),
                )
            )
    report_core = {
        "schema_version": SCORE_SCHEMA_VERSION,
        "card_id": manifest.get("card_id"),
        "card_version": manifest.get("card_version"),
        "run_id": manifest.get("run_id"),
        "mode": manifest.get("mode"),
        "report_kind": report_kind,
        "judge": copy.deepcopy(manifest.get("judge")),
        "review_accounting": {
            "ai_reviewed": sum(
                row["review_status"] == "reviewed" for row in rows
            ),
            "pending_review": sum(
                row["review_status"] == "pending" for row in rows
            ),
            "not_applicable": sum(
                row["review_status"] == "not_applicable" for row in rows
            ),
            **_review_accounting(run),
        },
        "review_usage": _review_usage_summary(
            reviews=reviews,
            config_ids=list(configs),
            manifest=manifest,
        ),
        "planned_units": len(rows),
        "rows_sha256": hashlib.sha256(_jsonl_bytes(rows)).hexdigest(),
        "configs": summary_configs,
        "pairs": pairs,
    }
    summary = {
        **report_core,
        "report_digest": canonical_sha256(report_core),
    }
    return {
        "summary": summary,
        "rows": rows,
        "pairs": pairs,
    }


def compute_reports(
    run_dir: Path | str,
    *,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """只读取存档、匿名评审和裁决，生成独立版本的成绩。"""

    run = Path(run_dir)
    manifest = read_json(run / "manifest.json", description="运行清单")
    plan = read_json(run / "plan.json", description="运行计划")
    if not isinstance(manifest, Mapping) or not isinstance(plan, Mapping):
        _fail("manifest.json 与 plan.json 根节点必须是对象")
    _, unit_records = _records_and_mapping(run, manifest)
    result = _compute_report_payload(
        run,
        manifest=manifest,
        plan=plan,
        unit_records=unit_records,
        report_kind="rescore" if output_dir is not None else "initial",
    )
    rows = result["rows"]
    pairs = result["pairs"]
    summary = result["summary"]
    target = Path(output_dir) if output_dir is not None else run / "reports"
    target.mkdir(parents=True, exist_ok=True)
    _atomic_write(target / "units.jsonl", _jsonl_bytes(rows))
    _atomic_write(
        target / "pairs.json",
        (json.dumps(pairs, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    )
    _atomic_write(
        target / "summary.json",
        (json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    )
    return {
        "path": str(target),
        "summary": summary,
        "rows": rows,
    }


def _verify_plan_contract(
    run: Path,
    *,
    manifest: Mapping[str, Any],
    plan: Mapping[str, Any],
    unit_records: Mapping[str, Mapping[str, Any]],
) -> None:
    if (
        manifest.get("identity") != plan.get("identity")
        or manifest.get("identity_sha256")
        != canonical_sha256(manifest.get("identity"))
        or manifest.get("identity_sha256") != plan.get("identity_sha256")
    ):
        _fail("manifest.json 与 plan.json 的来源身份不一致")
    identity = manifest.get("identity")
    if not isinstance(identity, Mapping):
        _fail("manifest.identity 必须是对象")
    if (
        manifest.get("run_id") != plan.get("run_id")
        or manifest.get("run_id") != identity.get("run_id")
        or manifest.get("card_id") != plan.get("card_id")
        or manifest.get("card_id") != identity.get("card_id")
        or manifest.get("mode") != identity.get("mode")
    ):
        _fail("manifest、plan 与 identity 的运行身份不一致")
    configurations = manifest.get("configurations")
    if not isinstance(configurations, list) or not configurations:
        _fail("manifest.configurations 必须是非空数组")
    configs: dict[str, Mapping[str, Any]] = {}
    for raw_config in configurations:
        if not isinstance(raw_config, Mapping):
            _fail("manifest.configurations 含非对象")
        config_id = raw_config.get("id")
        if not isinstance(config_id, str) or not config_id or config_id in configs:
            _fail(f"配置 id 为空或重复：{config_id!r}")
        configs[config_id] = raw_config
    plan_units = plan.get("units")
    if not isinstance(plan_units, list):
        _fail("plan.units 必须是数组")
    expected_keys = {
        (config_id, unit_id)
        for config_id in configs
        for unit_id in unit_records
    }
    seen_keys: set[tuple[str, str]] = set()
    allowed_turns: dict[tuple[str, str], set[str]] = defaultdict(set)
    units_by_key: dict[tuple[str, str], Mapping[str, Any]] = {}
    for unit in plan_units:
        if not isinstance(unit, Mapping):
            _fail("plan.units 含非对象")
        config_id = str(unit.get("config_id"))
        unit_id = str(unit.get("unit_id"))
        key = (config_id, unit_id)
        if config_id not in configs:
            _fail(f"{config_id}/{unit_id} 引用了清单外配置")
        if unit_id not in unit_records:
            _fail(f"{config_id}/{unit_id} 引用了题库外计划单位")
        if key in seen_keys:
            _fail(f"计划存在重复配置×单位：{config_id}/{unit_id}")
        seen_keys.add(key)
        units_by_key[key] = unit
        configuration = configs[config_id]
        if unit.get("agent_config") != configuration.get("agent_config"):
            _fail(f"{config_id}/{unit_id} 的配置与 manifest 不一致")
        record = unit_records[unit_id]
        if unit.get("record_id") != record.get("id"):
            _fail(f"{config_id}/{unit_id} 的题号来源映射不一致")
        execution = unit.get("execution_input")
        driver = record.get("driver")
        if not isinstance(execution, Mapping) or not isinstance(driver, Mapping):
            _fail(f"{config_id}/{unit_id} 缺少执行输入或 driver")
        expected_history = (
            driver.get("history")
            if manifest.get("card_id") == "M1"
            else driver.get("visible_history", [])
        )
        if (
            execution.get("question") != driver.get("question")
            or execution.get("history_mode") != driver.get("history_mode")
            or execution.get("visible_history") != expected_history
            or (
                manifest.get("card_id") == "M1"
                and execution.get("history_version")
                != driver.get("history_version")
            )
        ):
            _fail(f"{config_id}/{unit_id} 的可见输入与题库快照不一致")
        session_id = unit.get("internal_session_id")
        turn_id = unit.get("turn_id")
        if (
            not isinstance(session_id, str)
            or not session_id
            or not isinstance(turn_id, str)
            or not turn_id
        ):
            _fail(f"{config_id}/{unit_id} 缺少会话或轮次映射")
        allowed_turns[(config_id, session_id)].add(turn_id)
    if seen_keys != expected_keys:
        missing = sorted(expected_keys - seen_keys)
        extra = sorted(seen_keys - expected_keys)
        _fail(
            "计划配置×单位集合不完整："
            f"缺少 {missing[:6]}，多出 {extra[:6]}"
        )
    archive_cache: dict[tuple[str, str], dict[str, Any]] = {}
    for key, unit in units_by_key.items():
        config_id, unit_id = key
        session_id = str(unit["internal_session_id"])
        archive_key = (config_id, session_id)
        if archive_key not in archive_cache:
            archive_cache[archive_key], _ = _archive_for_unit(run, unit)
        archive = archive_cache[archive_key]
        expected_turn_ids = allowed_turns[archive_key]
        actual_turn_ids = {
            str(turn.get("turn_id"))
            for turn in archive.get("turns", [])
            if isinstance(turn, Mapping)
        }
        extra_turns = sorted(actual_turn_ids - expected_turn_ids)
        if extra_turns:
            _fail(
                f"{config_id}/{session_id} 存档含计划外轮次：{extra_turns}；"
                "请检查是否发生跨配置或跨会话串话"
            )
        selected_plan_attempt = unit.get("selected_attempt_id")
        result = attempts_for_unit(unit, archive)
        if selected_plan_attempt != result["selected_attempt_id"]:
            _fail(
                f"{config_id}/{unit_id} 的计划选中尝试与存档不一致："
                f"{selected_plan_attempt!r} != {result['selected_attempt_id']!r}"
            )
        plan_attempts = unit.get("attempts", [])
        if not isinstance(plan_attempts, list):
            _fail(f"{config_id}/{unit_id} 的 attempts 不是数组")
        plan_by_id: dict[str, Mapping[str, Any]] = {}
        for raw_attempt in plan_attempts:
            if not isinstance(raw_attempt, Mapping):
                _fail(f"{config_id}/{unit_id} 的计划尝试含非对象")
            attempt_id = raw_attempt.get("attempt_id")
            if not isinstance(attempt_id, str) or not attempt_id:
                _fail(f"{config_id}/{unit_id} 的计划尝试缺少 attempt_id")
            if attempt_id in plan_by_id:
                _fail(f"{config_id}/{unit_id} 的计划尝试 id 重复：{attempt_id}")
            plan_by_id[attempt_id] = raw_attempt
        normalized_by_id = {
            item["attempt_id"]: item for item in result["attempts"]
        }
        for attempt_id, normalized in normalized_by_id.items():
            if plan_by_id.get(attempt_id) != normalized:
                _fail(
                    f"{config_id}/{unit_id} 的尝试 {attempt_id} "
                    "与存档归一化结果不一致"
                )
        for attempt_id, plan_attempt in plan_by_id.items():
            if attempt_id not in normalized_by_id and plan_attempt.get(
                "status"
            ) != "planned":
                _fail(
                    f"{config_id}/{unit_id} 的计划尝试 {attempt_id} "
                    "既不在存档中，也不是请求前保留的 planned 记录"
                )
        turn = result.get("turn")
        if isinstance(turn, Mapping):
            expected_config = configs[config_id].get("agent_config")
            for attempt in turn.get("attempts", []):
                if (
                    isinstance(attempt, Mapping)
                    and attempt.get("config") != expected_config
                ):
                    _fail(
                        f"{config_id}/{unit_id} 的尝试 {attempt.get('attempt_id')} "
                        "携带了其他配置的执行参数"
                    )
    if manifest.get("card_id") == "QA-pilot":
        grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
        for unit in units_by_key.values():
            if unit.get("round") is None:
                continue
            grouped[
                (
                    str(unit.get("config_id")),
                    str(unit.get("internal_session_id")),
                )
            ].append(unit)
        for (config_id, session_id), units in grouped.items():
            ordered = sorted(units, key=lambda item: int(item["round"]))
            missing_history = False
            for unit in ordered:
                if unit.get("selected_attempt_id"):
                    if missing_history:
                        _fail(
                            f"{config_id}/{session_id} 第 {unit.get('round')} 轮"
                            "已有计分回答，但较早轮次缺少已计分历史"
                        )
                else:
                    missing_history = True


def verify_run(
    run_dir: Path | str,
    *,
    report_dir: Path | str | None = None,
) -> dict[str, Any]:
    """检查输入摘要、计划映射、存档、评审和成绩的逐题一致性。"""

    run = Path(run_dir)
    manifest = read_json(run / "manifest.json", description="运行清单")
    plan = read_json(run / "plan.json", description="运行计划")
    if not isinstance(manifest, Mapping) or not isinstance(plan, Mapping):
        _fail("manifest.json 与 plan.json 根节点必须是对象")
    if manifest.get("program_sha256") != current_program_sha256():
        _fail(
            "运行程序摘要与当前实现不一致；请使用当时的程序版本复核，"
            "或新建 run_id 重跑"
        )
    _, unit_records = _records_and_mapping(run, manifest)
    _verify_plan_contract(
        run,
        manifest=manifest,
        plan=plan,
        unit_records=unit_records,
    )
    plan_units = plan["units"]
    config_ids = [str(item["id"]) for item in manifest["configurations"]]
    target = (
        Path(report_dir)
        if report_dir is not None
        else run / "reports"
    )
    units_path = target / "units.jsonl"
    summary_path = target / "summary.json"
    pairs_path = target / "pairs.json"
    rows = read_jsonl(units_path, description="逐题成绩")
    summary = read_json(summary_path, description="汇总成绩")
    pairs = read_json(pairs_path, description="配对结果")
    if not isinstance(summary, Mapping) or not isinstance(pairs, Mapping):
        _fail("汇总或配对根节点必须是对象")
    if len(rows) != len(plan_units):
        _fail(
            f"逐题记录数应为 {len(plan_units)}，实际为 {len(rows)}"
        )
    row_keys = {(row["config_id"], row["unit_id"]) for row in rows}
    if len(row_keys) != len(rows):
        _fail("逐题成绩存在重复配置×单位")
    expected_keys = {
        (str(unit["config_id"]), str(unit["unit_id"]))
        for unit in plan_units
    }
    if row_keys != expected_keys:
        _fail("逐题成绩与计划单位集合不一致")
    if summary.get("rows_sha256") != hashlib.sha256(_jsonl_bytes(rows)).hexdigest():
        _fail("汇总中的逐题摘要与 units.jsonl 不一致")
    replay = compute_reports_to_memory(
        run,
        manifest=manifest,
        plan=plan,
        unit_records=unit_records,
        report_kind=summary.get("report_kind"),
    )
    if replay["rows"] != rows:
        mismatches = [
            f"{left['config_id']}/{left['unit_id']}"
            for left, right in zip(replay["rows"], rows)
            if left != right
        ]
        _fail(
            "离线复算与已存逐题成绩不一致："
            + (", ".join(mismatches[:8]) or "记录顺序或字段不同")
        )
    if replay["summary"] != summary:
        _fail(
            "汇总分数与只读复算不一致；请检查同题分母、指标分子或报告摘要，"
            "并用 score 在独立版本目录重算"
        )
    if replay["pairs"] != pairs:
        _fail("pairs.json 与离线复算的配对结果不一致")
    return {
        "status": "ok",
        "run_dir": str(run),
        "report_dir": str(target),
        "units": len(rows),
        "configs": len(config_ids),
        "planned": len(plan_units),
        "digest": summary.get("report_digest"),
    }


def compute_reports_to_memory(
    run: Path,
    *,
    manifest: Mapping[str, Any],
    plan: Mapping[str, Any],
    unit_records: Mapping[str, Mapping[str, Any]],
    report_kind: Any = "initial",
) -> dict[str, Any]:
    """不发写盘、不调模型的复算核心，供 verify 做逐题比较。"""
    if not isinstance(report_kind, str):
        _fail("汇总缺少有效的 report_kind")
    return _compute_report_payload(
        run,
        manifest=manifest,
        plan=plan,
        unit_records=unit_records,
        report_kind=report_kind,
    )


def current_program_sha256() -> str:
    """绑定影响执行与评分的项目源码摘要。"""

    root = Path(__file__).resolve().parents[2]
    files = [
        root / "myagent" / "agent" / "context.py",
        root / "myagent" / "agent" / "memory.py",
        root / "myagent" / "agent" / "runner.py",
        root / "myagent" / "agent" / "store.py",
        root / "myagent" / "evaluation" / "agent_eval.py",
        root / "myagent" / "evaluation" / "agent_datasets.py",
        root / "myagent" / "evaluation" / "agent_scoring.py",
        root / "myagent" / "experiments" / "agent_evaluation.py",
        root / "myagent" / "experiments" / "offline_agent_eval.py",
        root / "myagent" / "llm" / "client.py",
        root / "myagent" / "retrieval" / "strategy.py",
    ]
    digest = hashlib.sha256()
    parts: list[dict[str, str]] = []
    for path in files:
        relative = path.relative_to(root).as_posix()
        try:
            data = path.read_bytes()
        except OSError as error:
            _fail(f"读取程序文件失败：{relative}（{error}）")
        file_digest = hashlib.sha256(data).hexdigest()
        parts.append({"path": relative, "sha256": file_digest})
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(data)
        digest.update(b"\0")
    return digest.hexdigest()


def program_version_manifest() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[2]
    files = [
        "myagent/agent/context.py",
        "myagent/agent/memory.py",
        "myagent/agent/runner.py",
        "myagent/agent/store.py",
        "myagent/evaluation/agent_eval.py",
        "myagent/evaluation/agent_datasets.py",
        "myagent/evaluation/agent_scoring.py",
        "myagent/experiments/agent_evaluation.py",
        "myagent/experiments/offline_agent_eval.py",
        "myagent/llm/client.py",
        "myagent/retrieval/strategy.py",
    ]
    parts = []
    for relative in files:
        path = root / relative
        parts.append(
            {
                "path": relative,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    return {
        "name": "paper-agent-evaluation-spec-v2",
        "sha256": current_program_sha256(),
        "files": parts,
    }
