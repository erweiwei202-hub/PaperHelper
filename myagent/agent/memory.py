"""用户条件的显式记忆写入策略。

这里只处理已经出现在用户历史中的原句，不读取题目 ID、标准答案或评分字段。
``slot`` 按对象、适用范围、指标和输出要求分字段保存；``shared`` 复现旧版
共用 ``current_user_condition`` 键的对照，用于 M1 的配对实验。
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from typing import Any

from myagent.agent.context import revoke_memory, update_memory


VALID_MEMORY_WRITE_STRATEGIES = ("slot", "shared")
SHARED_CONDITION_KEY = "current_user_condition"

_CORRECTION_MARKERS = (
    "不是",
    "纠正",
    "更正",
    "改为",
    "改成",
    "换成",
    "换为",
    "更新为",
    "调整为",
    "设置为",
    "准确地说",
    "正确的是",
    "理解错",
)
_ASSIGNMENT_MARKERS = (
    *_CORRECTION_MARKERS,
    "只比较",
    "只考虑",
    "仅限",
    "只要",
    "只输出",
    "只保留",
    "指标选",
    "范围选",
    "指标用",
    "范围用",
    "指标为",
    "范围为",
    "对象为",
    "对象是",
)
_REVOCATION_MARKERS = (
    "撤销",
    "取消",
    "不要限制",
    "不再限制",
    "不再要求",
    "不用再",
)
_DIMENSIONS = {
    "object": ("对象", "研究论文"),
    "scope": ("数据集", "任务", "适用范围", "范围", "只比较", "只考虑", "仅限"),
    "metric": ("指标", "准确率", "延迟", "成本"),
    "output": ("输出", "格式", "只要", "只输出", "只保留"),
}
_SHARED_CONDITION_MARKERS = (
    *_ASSIGNMENT_MARKERS,
    "论文",
    "对象",
    "指标",
    "适用范围",
    "范围",
    "任务",
    "数据集",
    "输出要求",
    "比较",
    "参数",
    "阈值",
    "API 调用",
    "token",
)


def condition_memory_for_message(
    message: str, *, turn_id: str = "history"
) -> tuple[dict[str, str], set[str], bool]:
    """从一条用户原句中提取明确的字段设置、更正与撤销。"""

    del turn_id
    condition_keys = {
        dimension: f"condition:{dimension}" for dimension in _DIMENSIONS
    }
    assignments: dict[str, str] = {}
    revocations: set[str] = set()
    clauses = [
        clause.strip()
        for clause in re.split(r"[，,；;。！？!?]", message)
        if clause.strip()
    ]
    correction = any(marker in message for marker in _CORRECTION_MARKERS)
    for clause in clauses:
        mentioned = [
            dimension
            for dimension, markers in _DIMENSIONS.items()
            if any(marker in clause for marker in markers)
        ]
        if any(marker in clause for marker in _REVOCATION_MARKERS):
            revocations.update(condition_keys[item] for item in mentioned)
            continue
        if not mentioned or not any(
            marker in clause for marker in _ASSIGNMENT_MARKERS
        ):
            continue
        value = clause
        if "而是" in value:
            value = value.rsplit("而是", 1)[1]
        else:
            for marker in sorted(_ASSIGNMENT_MARKERS, key=len, reverse=True):
                if marker in value:
                    value = value.split(marker, 1)[1]
                    break
        value = value.strip(" ：:，,。；;")
        if not value:
            continue
        for dimension in mentioned:
            assignments[dimension] = value
    keys = {condition_keys[dimension] for dimension in assignments}
    if "object" in assignments:
        revocations.update(set(condition_keys.values()) - keys)
        revocations.difference_update(keys)
    ambiguous = correction and not assignments and not revocations
    return assignments, revocations, ambiguous


def _slot_memory_for_message(
    entries: Sequence[Mapping[str, Any]],
    message: str,
    source_turn: str,
) -> list[dict[str, Any]]:
    updated = [
        copy.deepcopy(dict(item))
        for item in entries
        if isinstance(item, Mapping)
    ]
    assignments, revoked, ambiguous = condition_memory_for_message(
        message, turn_id=source_turn
    )
    if revoked:
        updated = revoke_memory(
            updated,
            keys=revoked,
            source_turn=source_turn,
            source_message=message,
        )
    if assignments:
        for dimension, value in assignments.items():
            updated = update_memory(
                updated,
                key=f"condition:{dimension}",
                kind="object" if dimension == "object" else "constraint",
                value=value,
                source_turn=source_turn,
                source_message=message,
            )
    elif ambiguous:
        updated = update_memory(
            updated,
            key=f"condition:unresolved:{source_turn}",
            kind="unresolved",
            value=message,
            source_turn=source_turn,
            source_message=message,
        )
    elif not revoked:
        updated = update_memory(
            updated,
            key=f"turn:{source_turn}",
            kind="unresolved",
            value=message,
            source_turn=source_turn,
            source_message=message,
        )
    return updated


def _shared_memory_for_message(
    entries: Sequence[Mapping[str, Any]],
    message: str,
    source_turn: str,
) -> list[dict[str, Any]]:
    updated = [
        copy.deepcopy(dict(item))
        for item in entries
        if isinstance(item, Mapping)
    ]
    if any(marker in message for marker in _REVOCATION_MARKERS):
        return revoke_memory(
            updated,
            keys=(SHARED_CONDITION_KEY,),
            source_turn=source_turn,
            source_message=message,
        )
    if any(marker in message for marker in _SHARED_CONDITION_MARKERS):
        return update_memory(
            updated,
            key=SHARED_CONDITION_KEY,
            kind="constraint",
            value=message,
            source_turn=source_turn,
            source_message=message,
        )
    return update_memory(
        updated,
        key=f"turn:{source_turn}",
        kind="unresolved",
        value=message,
        source_turn=source_turn,
        source_message=message,
    )


def memory_entries_for_history(
    history: Sequence[Mapping[str, Any]] | None,
    *,
    strategy: str = "slot",
) -> list[dict[str, Any]]:
    """按所选写入策略从实际用户历史重建结构化记忆。"""

    if strategy not in VALID_MEMORY_WRITE_STRATEGIES:
        raise ValueError(f"未知记忆写入策略：{strategy!r}")
    entries: list[dict[str, Any]] = []
    for position, turn in enumerate(history or (), start=1):
        if not isinstance(turn, Mapping):
            continue
        existing_memory = turn.get("memory_entries")
        if isinstance(existing_memory, list):
            entries.extend(
                copy.deepcopy(dict(item))
                for item in existing_memory
                if isinstance(item, Mapping)
            )
            continue
        message = turn.get("message")
        if not isinstance(message, str) or not message.strip():
            continue
        source_turn = str(turn.get("turn_id") or f"history-{position}")
        if strategy == "slot":
            entries = _slot_memory_for_message(entries, message, source_turn)
        else:
            entries = _shared_memory_for_message(entries, message, source_turn)
    return entries


def memory_update_for_message(
    entries: Sequence[Mapping[str, Any]],
    message: str,
    *,
    source_turn: str,
    strategy: str = "slot",
) -> list[dict[str, Any]]:
    """把一条新用户历史写入指定策略的记忆状态。"""

    if strategy == "slot":
        return _slot_memory_for_message(entries, message, source_turn)
    if strategy == "shared":
        return _shared_memory_for_message(entries, message, source_turn)
    raise ValueError(f"未知记忆写入策略：{strategy!r}")
