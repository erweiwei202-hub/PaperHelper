"""将问答结果和错误渲染为终端文本。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def format_chat_result(result: Mapping[str, Any]) -> str:
    """把单轮结果渲染为终端可读文本。"""
    lines: list[str] = []
    if result.get("session_id"):
        lines.append(f"会话：{result['session_id']}")
        lines.append(f"轮次：{result['turn_id']}")
    nlu = result.get("nlu")
    if isinstance(nlu, Mapping):
        lines.append(
            f"NLU：intent={nlu['intent']}；"
            f"standalone_query={nlu['standalone_query']}"
        )
        if nlu.get("retrieval_query"):
            lines.append(f"检索查询：{nlu['retrieval_query']}")
    action = result.get("action")
    if action == "clarify":
        lines.append(f"需要澄清：{result['answer']}")
    elif action == "out_of_scope":
        lines.append(f"超出范围：{result['answer']}")
    else:
        lines.append("回答：")
        lines.append(str(result["answer"]))

    claims = result.get("claims") or []
    if claims:
        lines.append("")
        lines.append("结论与引用：")
        for index, claim in enumerate(claims, start=1):
            ids = "、".join(claim.get("chunk_ids", []))
            lines.append(f"{index}. {claim['text']} [{ids}]")

    rejected = result.get("rejected_claims") or []
    if rejected:
        lines.append("")
        lines.append(
            f"引用校验：已拒绝 {len(rejected)} 条缺少引用或候选外 ID 的结论。"
        )

    citations = result.get("citations") or []
    if citations:
        lines.append("")
        lines.append("引用来源：")
        for citation in citations:
            lines.append(f"- 块 ID：{citation['chunk_id']}")
            lines.append(
                f"  论文：{citation['paper_id']}（{citation.get('title', '')}）"
            )
            lines.append(f"  章节：{citation['section']}")
            lines.append(
                f"  原始行号：{citation['line_start']}-{citation['line_end']}"
            )
            if citation.get("source_path"):
                lines.append(f"  来源：{citation['source_path']}")
    if result.get("insufficient_evidence"):
        lines.append("")
        lines.append("证据状态：证据不足，请补充条件或核对缺口。")
    return "\n".join(lines)


def format_chat_error(result: Mapping[str, Any]) -> str:
    """把失败结果格式化为带最早出错阶段的信息。"""
    error = result.get("error") or {}
    stage = error.get("stage", "未知")
    kind = error.get("kind", "unknown")
    message = error.get("message", "未知错误")
    return f"错误环节：{stage}；错误类型：{kind}；{message}"
