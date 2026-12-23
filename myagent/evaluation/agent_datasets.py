"""论文 Agent 通用评测与 M1 专项题库的校验。"""

from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from myagent.corpus.chunk_store import lookup_chunk
from myagent.evaluation.agent_eval import (
    AgentEvaluationError,
    COLLECTION_QUOTAS,
    canonical_sha256,
    read_json,
    validate_paper_split,
    validate_records,
)


M1_QUOTA = {
    "records": 16,
    "pairs": 6,
    "paired_records": 12,
    "controls": {"missing_condition": 2, "explicit_condition": 2},
    "clarify": 2,
    "answer": 14,
}
_M1_DRIVER_KEYS = frozenset(
    {"history_version", "history", "question", "history_mode"}
)
_M1_HIDDEN_WORDS = (
    "expected",
    "required_points",
    "optional_points",
    "forbidden",
    "pair_id",
    "branch",
    "control_type",
    "scoring",
    "evidence",
)


def _compact_text(value: str) -> str:
    return "".join(character.lower() for character in value if character.isalnum())


def load_dataset_payload(path: Path | str) -> dict[str, Any]:
    """读取题库对象，并分别保留文件摘要与规范化内容摘要。"""

    source = Path(path)
    payload = read_json(source, description="Agent 评测题库")
    if isinstance(payload, list):
        payload = {
            "schema_version": 1,
            "dataset_id": source.stem,
            "paper_split": load_project_paper_split(),
            "records": payload,
        }
    if not isinstance(payload, Mapping):
        raise AgentEvaluationError("题库根节点必须是对象或记录数组")
    try:
        file_bytes = source.read_bytes()
    except OSError as error:
        raise AgentEvaluationError(f"读取题库失败：{source}（{error}）") from error
    return {
        "payload": copy.deepcopy(dict(payload)),
        "path": str(source),
        "file_sha256": hashlib.sha256(file_bytes).hexdigest(),
        "content_sha256": canonical_sha256(payload),
    }


def load_project_paper_split(
    path: Path | str | None = None,
) -> dict[str, list[str]]:
    """读取项目唯一的论文划分，忽略种子等说明字段。"""

    source = (
        Path(path)
        if path is not None
        else Path(__file__).resolve().parents[2] / "data" / "split.json"
    )
    payload = read_json(source, description="项目论文划分")
    if not isinstance(payload, Mapping):
        raise AgentEvaluationError(
            f"项目论文划分 {source} 的根节点必须是对象"
        )
    split: dict[str, list[str]] = {}
    for name in ("dev", "val"):
        values = payload.get(name)
        if (
            not isinstance(values, list)
            or not values
            or any(not isinstance(item, str) or not item for item in values)
            or len(values) != len(set(values))
        ):
            raise AgentEvaluationError(
                f"项目论文划分 {source} 的 {name} 必须是非空且不重复的论文数组"
            )
        split[name] = list(values)
    overlap = sorted(set(split["dev"]) & set(split["val"]))
    if overlap:
        raise AgentEvaluationError(
            f"项目论文划分 {source} 两侧重叠：{', '.join(overlap)}"
        )
    return split


def _lookup_default(chunk_id: str) -> Mapping[str, Any]:
    return lookup_chunk(chunk_id)


def validate_evidence_bindings(
    record: Mapping[str, Any],
    *,
    chunk_loader: Any = _lookup_default,
    allow_additional_supports: bool = False,
) -> int:
    """核对证据原句、论文归属、行号范围及当前块正文。"""

    record_id = str(record.get("id") or "<unknown>")
    scoring = record.get("scoring")
    if not isinstance(scoring, Mapping):
        raise AgentEvaluationError(f"{record_id} 缺少 scoring 对象")
    evidence_items = scoring.get("evidence")
    if not isinstance(evidence_items, list):
        raise AgentEvaluationError(f"{record_id} 的 scoring.evidence 必须是数组")
    known_points = {
        point.strip()
        for field in ("required_points", "optional_points")
        for point in scoring.get(field, [])
        if isinstance(point, str) and point.strip()
    }
    mapped = 0
    for position, evidence in enumerate(evidence_items, start=1):
        label = f"{record_id}.scoring.evidence[{position}]"
        if not isinstance(evidence, Mapping):
            raise AgentEvaluationError(f"{label} 必须是对象")
        paper_id = evidence.get("paper_id")
        if not isinstance(paper_id, str) or not paper_id:
            raise AgentEvaluationError(f"{label}.paper_id 必须是非空字符串")
        start_line = evidence.get("start_line")
        end_line = evidence.get("end_line")
        if (
            isinstance(start_line, bool)
            or isinstance(end_line, bool)
            or not isinstance(start_line, int)
            or not isinstance(end_line, int)
            or start_line < 1
            or end_line < start_line
        ):
            raise AgentEvaluationError(f"{label} 的行号范围无效")
        quote = evidence.get("quote")
        if not isinstance(quote, str) or not quote.strip():
            raise AgentEvaluationError(f"{label}.quote 必须是非空字符串")
        chunk_ids = evidence.get("chunk_ids")
        if (
            not isinstance(chunk_ids, list)
            or not chunk_ids
            or any(not isinstance(item, str) or not item for item in chunk_ids)
        ):
            raise AgentEvaluationError(f"{label}.chunk_ids 必须是非空字符串数组")
        supports = evidence.get("supports", [])
        if not isinstance(supports, list):
            raise AgentEvaluationError(f"{label}.supports 必须是数组")
        for support in supports:
            if support not in known_points and not allow_additional_supports:
                raise AgentEvaluationError(
                    f"{record_id} 的证据 {position} 引用了未知要点：{support!r}"
                )
        compact_quote = _compact_text(quote)
        for chunk_id in chunk_ids:
            try:
                got = chunk_loader(chunk_id)
            except Exception as error:
                raise AgentEvaluationError(
                    f"{record_id} 的证据块无法读取：{chunk_id}（{error}）"
                ) from error
            if not isinstance(got, Mapping):
                raise AgentEvaluationError(
                    f"{record_id} 的证据块返回格式无效：{chunk_id}"
                )
            chunk = got.get("chunk")
            if not isinstance(chunk, Mapping):
                chunk = got
            actual_paper = chunk.get("paper_id")
            if actual_paper != paper_id:
                raise AgentEvaluationError(
                    f"{record_id} 的证据 {position} 跨错论文：声明 {paper_id}，"
                    f"块 {chunk_id} 实际属于 {actual_paper}"
                )
            chunk_start = chunk.get("line_start")
            chunk_end = chunk.get("line_end")
            if (
                isinstance(chunk_start, int)
                and isinstance(chunk_end, int)
                and not (chunk_start <= start_line and end_line <= chunk_end)
            ):
                raise AgentEvaluationError(
                    f"{record_id} 的证据 {position} 行号 {start_line}-{end_line} "
                    f"不在块 {chunk_id} 的 {chunk_start}-{chunk_end} 内"
                )
            chunk_text = chunk.get("text")
            if not isinstance(chunk_text, str) or compact_quote not in _compact_text(
                chunk_text
            ):
                raise AgentEvaluationError(
                    f"{record_id} 的证据 {position} 原句不在块 {chunk_id} 正文中"
                )
            mapped += 1
    return mapped


def validate_agent_development_dataset(
    payload: Mapping[str, Any],
    *,
    collection: str,
    paper_split: Mapping[str, Sequence[str]] | None = None,
    chunk_loader: Any = _lookup_default,
) -> dict[str, Any]:
    """校验 Q/D/F/C 开发集；允许待审草稿，但拒绝缺题、错配和越界证据。"""

    records = payload.get("records")
    if not isinstance(records, list) or not records:
        raise AgentEvaluationError("Agent 开发集 records 必须是非空数组")
    if collection not in {"main_qa", "decision", "fault", "long_context"}:
        raise AgentEvaluationError(f"未知 Agent 开发集：{collection!r}")
    effective_split = (
        payload.get("paper_split") if paper_split is None else paper_split
    )
    if effective_split is None:
        raise AgentEvaluationError("Agent 开发集必须声明 paper_split")
    summary = validate_records(
        records,
        require_complete=False,
        allow_pending=True,
        allowed_collections=(collection,),
        paper_split=effective_split,
    )
    quota = COLLECTION_QUOTAS[collection]["split"]["dev"]
    counts = Counter(record.get("category") for record in records)
    if len(records) != quota["total"]:
        raise AgentEvaluationError(
            f"{collection}/dev 应有 {quota['total']} 条，实际为 {len(records)}"
        )
    for category, expected in quota["categories"].items():
        if counts.get(category, 0) != expected:
            raise AgentEvaluationError(
                f"{collection}/dev/{category} 应有 {expected} 条，"
                f"实际为 {counts.get(category, 0)}"
            )
    if "rounds_per_session" in quota:
        sessions: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for record in records:
            sessions[str(record["session_id"])].append(record)
        if len(sessions) != quota["sessions"]:
            raise AgentEvaluationError(
                f"{collection}/dev 应有 {quota['sessions']} 个会话，"
                f"实际为 {len(sessions)}"
            )
        rounds = list(range(1, int(quota["rounds_per_session"]) + 1))
        for session_id, items in sorted(sessions.items()):
            actual = sorted(int(item["round"]) for item in items)
            if actual != rounds:
                raise AgentEvaluationError(
                    f"{collection}/dev/{session_id} 轮次不完整：{actual}"
                )
    evidence_bindings = 0
    for record in records:
        record_id = str(record.get("id"))
        try:
            evidence_bindings += validate_evidence_bindings(
                record,
                chunk_loader=chunk_loader,
                allow_additional_supports=True,
            )
        except AgentEvaluationError as error:
            raise AgentEvaluationError(
                f"{record_id} 证据校验失败：{error}"
            ) from error
        if collection == "fault":
            injection = record["scoring"].get("injection")
            if not isinstance(injection, Mapping):
                raise AgentEvaluationError(
                    f"{record_id} 缺少故障注入定义"
                )
            if injection.get("type") not in quota["categories"]:
                raise AgentEvaluationError(
                    f"{record_id} 的故障类型无效："
                    f"{injection.get('type')!r}"
                )
    response_rows = [
        record
        for record in records
        if "answer" in record["scoring"].get("expected_actions", [])
    ]
    response_points = sum(
        len(record["scoring"].get("required_points", []))
        for record in response_rows
    )
    optional_points = sum(
        len(record["scoring"].get("optional_points", []))
        for record in response_rows
    )
    return {
        **summary,
        "collection": collection,
        "group_count": int(quota.get("sessions", len(records))),
        "response_units": len(response_rows),
        "response_required_points": response_points,
        "response_optional_points": optional_points,
        "observations": sum(
            isinstance(record.get("scoring", {}).get("observation"), str)
            for record in records
        ),
        "evidence_bindings": evidence_bindings,
        "pending_review": sum(
            record.get("status") == "pending_review" for record in records
        ),
    }


def validate_qa_dataset(
    payload: Mapping[str, Any],
    *,
    paper_split: Mapping[str, Sequence[str]] | None = None,
    chunk_loader: Any = _lookup_default,
) -> dict[str, Any]:
    """校验通用探索题，并要求每个已选会话的四轮连续完整。"""

    records = payload.get("records")
    if not isinstance(records, list) or not records:
        raise AgentEvaluationError("通用题库 records 必须是非空数组")
    effective_paper_split = (
        payload.get("paper_split") if paper_split is None else paper_split
    )
    if effective_paper_split is None:
        raise AgentEvaluationError("通用题库必须声明 paper_split")
    try:
        validation = validate_records(
            records,
            require_complete=False,
            allow_pending=True,
            paper_split=effective_paper_split,
        )
    except AgentEvaluationError as error:
        raise AgentEvaluationError(f"通用题库校验失败：{error}") from error

    sessions: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        if record.get("collection") not in {"main_qa", "long_context"}:
            continue
        sessions[str(record["session_id"])].append(record)
    session_summary: dict[str, list[int]] = {}
    for session_id, items in sorted(sessions.items()):
        ordered = sorted(items, key=lambda item: int(item["round"]))
        rounds = [int(item["round"]) for item in ordered]
        sizes = {int(item["session_size"]) for item in ordered}
        if len(sizes) != 1 or len(rounds) != int(next(iter(sizes))):
            raise AgentEvaluationError(
                f"会话 {session_id} 的轮次不完整或 session_size 不一致：{rounds}"
            )
        expected = list(range(1, int(next(iter(sizes))) + 1))
        if rounds != expected:
            raise AgentEvaluationError(
                f"会话 {session_id} 的轮次必须唯一且连续，实际为 {rounds}，"
                f"应为 {expected}"
            )
        session_summary[session_id] = rounds

    evidence_bindings = 0
    response_required = 0
    response_optional = 0
    for record in records:
        record_id = str(record["id"])
        try:
            evidence_bindings += validate_evidence_bindings(
                record, chunk_loader=chunk_loader
            )
        except AgentEvaluationError as error:
            raise AgentEvaluationError(f"{record_id} 证据校验失败：{error}") from error
        required = [
            item
            for item in record["scoring"].get("required_points", [])
            if isinstance(item, str)
        ]
        optional = [
            item
            for item in record["scoring"].get("optional_points", [])
            if isinstance(item, str)
        ]
        supports = {
            point
            for evidence in record["scoring"].get("evidence", [])
            if isinstance(evidence, Mapping)
            for point in evidence.get("supports", [])
            if isinstance(point, str)
        }
        if "answer" in record["scoring"].get("expected_actions", []):
            response_required += len(required)
            response_optional += len(optional)
            missing_sources = [point for point in required if point not in supports]
            if missing_sources:
                raise AgentEvaluationError(
                    f"{record_id} 的必要要点缺少来源支持："
                    + "；".join(missing_sources)
                )
        driver = record.get("driver", {})
        if driver.get("history_mode") not in {"natural", "fixed"}:
            raise AgentEvaluationError(
                f"{record_id}.driver.history_mode 必须是 natural 或 fixed"
            )
        if not isinstance(driver.get("visible_history", []), list):
            raise AgentEvaluationError(
                f"{record_id}.driver.visible_history 必须是数组"
            )

    expected_actions = Counter(
        (
            tuple(record["scoring"].get("expected_actions", [])),
            "answer"
            if "answer" in record["scoring"].get("expected_actions", [])
            else "other",
        )
        for record in records
    )
    response_units = sum(
        "answer" in record["scoring"].get("expected_actions", [])
        for record in records
    )
    return {
        **validation,
        "group_count": len(sessions),
        "groups": session_summary,
        "response_units": response_units,
        "response_required_points": response_required,
        "response_optional_points": response_optional,
        "expected_action_counts": {
            "/".join(actions): count
            for (actions, _), count in sorted(expected_actions.items())
        },
        "evidence_bindings": evidence_bindings,
    }


def _m1_fail(record_id: str, message: str) -> None:
    raise AgentEvaluationError(f"{record_id}：{message}")


def _validate_m1_history(
    record: Mapping[str, Any],
) -> tuple[list[Mapping[str, Any]], list[str]]:
    record_id = str(record.get("id") or "<unknown>")
    driver = record.get("driver")
    if not isinstance(driver, Mapping):
        _m1_fail(record_id, "driver 必须是对象")
    extra = set(driver) - _M1_DRIVER_KEYS
    if extra:
        _m1_fail(record_id, f"执行端 driver 含未允许字段：{', '.join(sorted(extra))}")
    serialized = json.dumps(driver, ensure_ascii=False).lower()
    for word in _M1_HIDDEN_WORDS:
        if word in serialized:
            _m1_fail(record_id, f"driver 可能泄漏评分端标记：{word}")
    if driver.get("history_mode") != "fixed":
        _m1_fail(record_id, "M1 目标轮必须使用 fixed 历史")
    question = driver.get("question")
    if not isinstance(question, str) or not question.strip():
        _m1_fail(record_id, "driver.question 不能为空")
    history = driver.get("history")
    if not isinstance(history, list) or len(history) < 4:
        _m1_fail(record_id, "固定历史至少需要包含关键选择和最近三轮")
    turn_ids: list[str] = []
    for position, turn in enumerate(history, start=1):
        if not isinstance(turn, Mapping):
            _m1_fail(record_id, f"历史第 {position} 项必须是对象")
        if set(turn) != {"turn_id", "message", "answer"}:
            _m1_fail(
                record_id,
                f"历史第 {position} 项只能含 turn_id/message/answer",
            )
        turn_id = turn.get("turn_id")
        message = turn.get("message")
        answer = turn.get("answer")
        if not isinstance(turn_id, str) or not turn_id:
            _m1_fail(record_id, f"历史第 {position} 项 turn_id 无效")
        if turn_id in turn_ids:
            _m1_fail(record_id, f"历史 turn_id 重复：{turn_id}")
        if not isinstance(message, str) or not message.strip():
            _m1_fail(record_id, f"历史 {turn_id} 的 message 不能为空")
        if answer != "收到。":
            _m1_fail(record_id, f"历史 {turn_id} 的助手回复必须固定为“收到。”")
        turn_ids.append(turn_id)
    return history, turn_ids


def _history_signature(
    history: Sequence[Mapping[str, Any]],
) -> list[tuple[str, str, str]]:
    return [
        (
            str(turn["turn_id"]),
            str(turn["message"]),
            str(turn["answer"]),
        )
        for turn in history
    ]


def validate_m1_dataset(
    payload: Mapping[str, Any],
    *,
    paper_split: Mapping[str, Sequence[str]] | None = None,
    chunk_loader: Any = _lookup_default,
    require_quota: bool = True,
) -> dict[str, Any]:
    """校验 M1 固定历史、唯一条件维度、控制题和当前证据。"""

    records = payload.get("records")
    if not isinstance(records, list) or not records:
        raise AgentEvaluationError("M1 题库 records 必须是非空数组")
    effective_split = payload.get("paper_split") if paper_split is None else paper_split
    if effective_split is None:
        raise AgentEvaluationError("M1 题库必须声明 paper_split")
    seen_ids: set[str] = set()
    by_pair: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    controls: Counter[str] = Counter()
    actions: Counter[str] = Counter()
    histories: dict[str, tuple[list[Mapping[str, Any]], list[str]]] = {}
    bindings = 0

    for record in records:
        if not isinstance(record, Mapping):
            raise AgentEvaluationError("M1 记录必须是对象")
        record_id = str(record.get("id") or "<unknown>")
        if record.get("schema_version") != 1:
            _m1_fail(record_id, "schema_version 必须为 1")
        if not record_id or record_id in seen_ids:
            _m1_fail(record_id, "id 为空或重复")
        seen_ids.add(record_id)
        if record.get("collection") != "memory_update":
            _m1_fail(record_id, "collection 必须为 memory_update")
        if record.get("split") not in {"dev", "val"}:
            _m1_fail(record_id, "split 必须为 dev 或 val")
        if record.get("status") not in {"pending_review", "approved", "rejected"}:
            _m1_fail(record_id, "status 非法")
        scoring = record.get("scoring")
        if not isinstance(scoring, Mapping):
            _m1_fail(record_id, "缺少 scoring")
        history, turn_ids = _validate_m1_history(record)
        histories[record_id] = (history, turn_ids)
        actions_tuple = tuple(scoring.get("expected_actions", []))
        if actions_tuple not in {("answer",), ("clarify",)}:
            _m1_fail(record_id, f"M1 预期动作只能是 answer 或 clarify：{actions_tuple}")
        actions[actions_tuple[0]] += 1
        control_type = scoring.get("control_type")
        if control_type not in {"paired", "missing_condition", "explicit_condition"}:
            _m1_fail(record_id, f"control_type 非法：{control_type!r}")
        if control_type != "paired":
            controls[control_type] += 1
        pair_id = scoring.get("pair_id")
        branch = scoring.get("branch")
        if not isinstance(pair_id, str) or not pair_id:
            _m1_fail(record_id, "pair_id 必须是非空字符串")
        if not isinstance(branch, str) or not branch:
            _m1_fail(record_id, "branch 必须是非空字符串")
        if pair_id in by_pair and branch in by_pair[pair_id]:
            _m1_fail(record_id, f"配对 {pair_id} 的分支 {branch} 重复")
        by_pair[pair_id][branch] = record

        expected = scoring.get("expected_condition")
        contract = scoring.get("history_contract")
        if not isinstance(expected, Mapping) or not isinstance(contract, Mapping):
            _m1_fail(record_id, "缺少 expected_condition 或 history_contract")
        dimensions = contract.get("changed_dimensions")
        if (
            not isinstance(dimensions, list)
            or len(dimensions) != 1
            or not isinstance(dimensions[0], str)
        ):
            _m1_fail(record_id, "history_contract.changed_dimensions 必须恰有一个维度")
        allowed_changes = contract.get("allowed_changed_turns", [])
        if not isinstance(allowed_changes, list) or any(
            item not in turn_ids for item in allowed_changes
        ):
            _m1_fail(record_id, "allowed_changed_turns 含未知历史轮次")
        source_turn = expected.get("source_turn")
        recent_three = turn_ids[-3:]
        if scoring.get("control_type") == "paired":
            if source_turn not in turn_ids or source_turn in recent_three:
                _m1_fail(record_id, "关键选择必须位于最近三轮窗口之外")
        elif source_turn is not None and (
            source_turn not in turn_ids or source_turn in recent_three
        ):
            _m1_fail(record_id, "历史条件来源必须位于最近三轮窗口之外")
        if scoring.get("control_type") == "paired":
            same_dimension_markers = {
                "范围": ("范围", "任务", "数据集"),
                "指标": ("指标", "调用", "token", "延迟", "准确率"),
                "格式": ("输出", "格式", "一句话"),
            }
            dimension = dimensions[0]
            markers = same_dimension_markers.get(dimension, (dimension,))
            for turn_id in allowed_changes:
                message = next(
                    str(turn["message"])
                    for turn in history
                    if turn["turn_id"] == turn_id
                )
                if not any(marker in message for marker in markers):
                    _m1_fail(
                        record_id,
                        f"变化轮次 {turn_id} 不属于声明的唯一维度 {dimension}",
                    )
        bindings += validate_evidence_bindings(record, chunk_loader=chunk_loader)

    paired_pairs: dict[str, dict[str, Mapping[str, Any]]] = {}
    for pair_id, branches in by_pair.items():
        if any(record["scoring"]["control_type"] == "paired" for record in branches.values()):
            if set(branches) != {"left", "right"}:
                raise AgentEvaluationError(f"配对 {pair_id} 必须恰有 left 与 right 两侧")
            left, right = branches["left"], branches["right"]
            left_history, _ = histories[str(left["id"])]
            right_history, _ = histories[str(right["id"])]
            left_sig = _history_signature(left_history)
            right_sig = _history_signature(right_history)
            if len(left_sig) != len(right_sig):
                _m1_fail(str(left["id"]), f"配对 {pair_id} 的历史长度不同")
            if left["driver"]["question"] != right["driver"]["question"]:
                _m1_fail(str(left["id"]), f"配对 {pair_id} 的末问不一致")
            if left_sig[-3:] != right_sig[-3:]:
                _m1_fail(str(left["id"]), f"配对 {pair_id} 的最近三轮不一致")
            changed = {
                left_sig[index][0]
                for index, item in enumerate(left_sig)
                if item != right_sig[index]
            }
            allowed = set(
                left["scoring"]["history_contract"]["allowed_changed_turns"]
            )
            right_allowed = set(
                right["scoring"]["history_contract"]["allowed_changed_turns"]
            )
            if changed != allowed or changed != right_allowed:
                _m1_fail(
                    str(left["id"]),
                    f"配对 {pair_id} 的实际变化轮次 {sorted(changed)} "
                    f"与声明 {sorted(allowed)} 不一致",
                )
            if (
                left["scoring"]["history_contract"]["changed_dimensions"]
                != right["scoring"]["history_contract"]["changed_dimensions"]
            ):
                _m1_fail(str(left["id"]), f"配对 {pair_id} 的条件维度不一致")
            if (
                left["scoring"].get("variant") == "explicit_correction"
                and right["scoring"].get("variant") == "explicit_correction"
            ):
                left_expected = left["scoring"]["expected_condition"]
                right_expected = right["scoring"]["expected_condition"]
                left_value = str(left_expected.get("value") or "")
                right_value = str(right_expected.get("value") or "")
                changed_turns = list(
                    left["scoring"]["history_contract"].get(
                        "allowed_changed_turns", []
                    )
                )
                source_turn = left_expected.get("source_turn")
                if (
                    not left_value
                    or not right_value
                    or left_value == right_value
                    or len(changed_turns) < 2
                    or source_turn != changed_turns[-1]
                    or right_expected.get("source_turn") != changed_turns[-1]
                ):
                    _m1_fail(
                        str(left["id"]),
                        f"配对 {pair_id} 的最后更正没有形成反转后的不同答案",
                    )
                earlier_by_id = {
                    str(turn["turn_id"]): str(turn["message"])
                    for turn in left_history
                }
                earlier_left = earlier_by_id[changed_turns[-2]]
                earlier_right = {
                    str(turn["turn_id"]): str(turn["message"])
                    for turn in right_history
                }[changed_turns[-2]]
                final_left = earlier_by_id[changed_turns[-1]]
                final_right = {
                    str(turn["turn_id"]): str(turn["message"])
                    for turn in right_history
                }[changed_turns[-1]]
                if not (
                    left_value in final_left
                    and right_value in final_right
                    and right_value in earlier_left
                    and left_value in earlier_right
                    and "更正" in final_left
                    and "更正" in final_right
                ):
                    _m1_fail(
                        str(left["id"]),
                        f"配对 {pair_id} 的历史未按最后更正反转两侧答案",
                    )
            paired_pairs[pair_id] = branches

    try:
        validate_paper_split(records, paper_split=effective_split)
    except AgentEvaluationError as error:
        raise AgentEvaluationError(f"M1 论文划分校验失败：{error}") from error

    for record in records:
        record_id = str(record["id"])
        scoring = record["scoring"]
        required = [
            item
            for item in scoring.get("required_points", [])
            if isinstance(item, str)
        ]
        supports = {
            point
            for evidence in scoring.get("evidence", [])
            for point in evidence.get("supports", [])
            if isinstance(point, str)
        }
        if scoring.get("expected_actions") == ["answer"]:
            missing = [point for point in required if point not in supports]
            if missing:
                _m1_fail(
                    record_id,
                    "应答必要要点缺少来源支持：" + "；".join(missing),
                )

    actual = {
        "records": len(records),
        "pairs": len(paired_pairs),
        "paired_records": sum(len(item) for item in paired_pairs.values()),
        "missing_condition": controls["missing_condition"],
        "explicit_condition": controls["explicit_condition"],
        "clarify": actions["clarify"],
        "answer": actions["answer"],
    }
    if require_quota and actual != {
        "records": M1_QUOTA["records"],
        "pairs": M1_QUOTA["pairs"],
        "paired_records": M1_QUOTA["paired_records"],
        "missing_condition": M1_QUOTA["controls"]["missing_condition"],
        "explicit_condition": M1_QUOTA["controls"]["explicit_condition"],
        "clarify": M1_QUOTA["clarify"],
        "answer": M1_QUOTA["answer"],
    }:
        raise AgentEvaluationError(
            f"M1 配额不一致：实际 {actual}，要求 {M1_QUOTA}"
        )
    return {
        "unit_count": len(records),
        "pair_count": len(paired_pairs),
        "controls": dict(controls),
        "expected_actions": dict(actions),
        "evidence_bindings": bindings,
        "status_counts": dict(
            sorted(Counter(record["status"] for record in records).items())
        ),
    }
