"""Agent 模型请求用量聚合。

只有全部请求的三个计数字段都已知时，汇总值才可作为总量使用。部分字段已知
时保留已知小计，未知汇总字段维持 ``None``，避免把缺失值写成零。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


_USAGE_FIELDS = ("input_tokens", "output_tokens", "total_tokens")


def _known_count(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def summarize_agent_usage(
    requests: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """按字段聚合请求用量，并分别保存完整汇总和已知小计。"""
    subtotals = {field: 0 for field in _USAGE_FIELDS}
    complete_requests = 0
    for request in requests:
        usage = request.get("usage")
        values = (
            {field: _known_count(usage.get(field)) for field in _USAGE_FIELDS}
            if isinstance(usage, Mapping)
            else {field: None for field in _USAGE_FIELDS}
        )
        for field, value in values.items():
            if value is not None:
                subtotals[field] += value
        if all(value is not None for value in values.values()):
            complete_requests += 1
    complete = bool(requests) and complete_requests == len(requests)
    totals = {
        field: subtotals[field] if complete else None
        for field in _USAGE_FIELDS
    }
    return {
        "available": complete,
        **totals,
        "known_subtotals": subtotals,
        "request_count": len(requests),
        "complete_request_count": complete_requests,
    }
