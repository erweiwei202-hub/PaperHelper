"""版本化轮次追踪：按会话追加 JSONL 记录，支持重启查看与脱敏。"""

from __future__ import annotations

import copy
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from myagent.corpus import PROJECT_ROOT
from myagent.common.safety import (
    known_secrets,
    normalize_session_id,
    safe_storage_path,
    sanitize_sensitive_text,
    sanitize_value,
)


TRACE_SCHEMA_VERSION = 1
TRACE_RECORD_TYPE = "turn_trace"
DEFAULT_TRACE_DIR = PROJECT_ROOT / "runs" / "traces"
DEFAULT_RECENT_TRACE_TURNS = 5
_LINE_SEPARATOR_ESCAPES = {
    "\u2028": "\\u2028",
    "\u2029": "\\u2029",
    "\x85": "\\u0085",
}

class TraceStoreError(RuntimeError):
    """追踪文件读取、校验或追加失败。"""

    def __init__(
        self,
        kind: str,
        message: str,
        *,
        session_id: str | None = None,
        path: Path | None = None,
    ) -> None:
        self.kind = kind
        self.message = message
        self.session_id = session_id
        self.path = Path(path) if path is not None else None
        super().__init__(message)


def _corrupt_error(path: Path, session_id: str, detail: str) -> TraceStoreError:
    return TraceStoreError(
        "corrupt_trace",
        f"追踪文件损坏：{path}（{detail}）；原追踪未改动。",
        session_id=session_id,
        path=path,
    )


def _serialize_jsonl_record(record: Mapping[str, Any]) -> str:
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
    for character, escaped in _LINE_SEPARATOR_ESCAPES.items():
        line = line.replace(character, escaped)
    return line


def _validate_record(
    payload: Any,
    *,
    expected_session_id: str,
    path: Path,
    position: int,
) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise _corrupt_error(
            path, expected_session_id, f"第 {position} 行必须是 JSON 对象"
        )
    version = payload.get("schema_version")
    if isinstance(version, bool) or not isinstance(version, int):
        raise _corrupt_error(
            path, expected_session_id, f"第 {position} 行缺少整数 schema_version"
        )
    if version != TRACE_SCHEMA_VERSION:
        raise TraceStoreError(
            "unsupported_version",
            (
                f"追踪文件版本不兼容：{path} 第 {position} 行 "
                f"schema_version={version}，当前仅支持 "
                f"{TRACE_SCHEMA_VERSION}；原追踪未改动。"
            ),
            session_id=expected_session_id,
            path=path,
        )
    session_id = payload.get("session_id")
    if session_id != expected_session_id:
        raise _corrupt_error(
            path,
            expected_session_id,
            f"第 {position} 行 session_id 与请求的会话不一致",
        )
    turn_id = payload.get("turn_id")
    if not isinstance(turn_id, str) or not turn_id.strip():
        raise _corrupt_error(
            path, expected_session_id, f"第 {position} 行缺少有效 turn_id"
        )
    return copy.deepcopy(dict(payload))


def earliest_failing_stage(record: Mapping[str, Any]) -> str | None:
    """返回轮次记录中最早失败的阶段名；全部成功或跳过时返回 None。"""
    stages = record.get("stages")
    if not isinstance(stages, list):
        stages = record.get("trace")
    if isinstance(stages, list):
        for stage in stages:
            if isinstance(stage, Mapping) and stage.get("status") == "error":
                name = stage.get("stage")
                return str(name) if name is not None else None
    error = record.get("error")
    if isinstance(error, Mapping) and error.get("stage"):
        return str(error["stage"])
    return None


def build_trace_record(
    result: Mapping[str, Any], *, session_id: str
) -> dict[str, Any]:
    """从单轮结果构建版本化追踪记录，区分用户轮次、模型请求与工具调用。"""
    stages = copy.deepcopy(result.get("trace", []))
    citation_validation: dict[str, Any] | None = None
    for stage in stages:
        if isinstance(stage, Mapping) and stage.get("stage") == "Generate":
            raw_validation = stage.get("citation_validation")
            if isinstance(raw_validation, Mapping):
                citation_validation = copy.deepcopy(dict(raw_validation))
            break
    history_message_count = 0
    for stage in stages:
        if isinstance(stage, Mapping) and stage.get("stage") == "NLU":
            stage_input = stage.get("input")
            if isinstance(stage_input, Mapping):
                history = stage_input.get("history")
                if isinstance(history, list):
                    history_message_count = len(history)
            break
    return {
        "schema_version": TRACE_SCHEMA_VERSION,
        "record_type": TRACE_RECORD_TYPE,
        "session_id": session_id,
        "turn_id": result.get("turn_id"),
        "created_at": result.get("created_at"),
        "completed_at": result.get("completed_at"),
        "elapsed_ms": result.get("elapsed_ms"),
        "status": result.get("status"),
        "action": result.get("action"),
        "message": result.get("message"),
        "user_turn": {
            "message": result.get("message"),
            "history_message_count": history_message_count,
        },
        "nlu": copy.deepcopy(result.get("nlu")),
        "retrieval": copy.deepcopy(result.get("retrieval")),
        "stages": stages,
        "trace": copy.deepcopy(stages),
        "evidence": copy.deepcopy(result.get("evidence", [])),
        "answer": result.get("answer", ""),
        "claims": copy.deepcopy(result.get("claims", [])),
        "citations": copy.deepcopy(result.get("citations", [])),
        "rejected_claims": copy.deepcopy(result.get("rejected_claims", [])),
        "insufficient_evidence": bool(
            result.get("insufficient_evidence", False)
        ),
        "citation_validation": citation_validation,
        "model_requests": copy.deepcopy(result.get("model_requests", [])),
        "tool_calls": copy.deepcopy(result.get("tool_calls", [])),
        "error": copy.deepcopy(result.get("error")),
    }


class TraceStore:
    """管理单个追踪目录内按会话拆分的版本化 JSONL 文件。"""

    def __init__(
        self, trace_dir: Path | str = DEFAULT_TRACE_DIR
    ) -> None:
        self.trace_dir = Path(trace_dir)

    def path_for(self, session_id: str) -> Path:
        normalized = normalize_session_id(session_id)
        return safe_storage_path(self.trace_dir, normalized, ".jsonl")

    def load(self, session_id: str) -> list[dict[str, Any]]:
        normalized = normalize_session_id(session_id)
        path = self.path_for(normalized)
        if not path.exists():
            return []
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError as error:
            raise TraceStoreError(
                "load_failed",
                f"读取追踪文件失败：{path}（{error}）；原追踪未改动。",
                session_id=normalized,
                path=path,
            ) from error
        records: list[dict[str, Any]] = []
        seen_turn_ids: set[str] = set()
        for position, line in enumerate(raw.split("\n"), start=1):
            if line.endswith("\r"):
                line = line[:-1]
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as error:
                raise _corrupt_error(
                    path, normalized, f"第 {position} 行不是合法 JSON：{error}"
                ) from error
            record = _validate_record(
                payload,
                expected_session_id=normalized,
                path=path,
                position=position,
            )
            turn_id = record["turn_id"]
            if turn_id in seen_turn_ids:
                raise _corrupt_error(
                    path, normalized, f"turn_id 重复：{turn_id}"
                )
            seen_turn_ids.add(turn_id)
            records.append(
                sanitize_value(record, known_secrets())
            )
        return records

    def recent(
        self,
        session_id: str,
        *,
        limit: int = DEFAULT_RECENT_TRACE_TURNS,
    ) -> list[dict[str, Any]]:
        records = self.load(session_id)
        if limit is None or limit <= 0:
            return []
        return records[-limit:]

    def append(
        self,
        session_id: str,
        record: Mapping[str, Any],
    ) -> Path:
        normalized = normalize_session_id(session_id)
        path = self.path_for(normalized)
        candidate = dict(record)
        candidate.setdefault("schema_version", TRACE_SCHEMA_VERSION)
        candidate.setdefault("record_type", TRACE_RECORD_TYPE)
        candidate["session_id"] = normalized
        validated = _validate_record(
            candidate,
            expected_session_id=normalized,
            path=path,
            position=1,
        )
        existing = self.load(normalized)
        if any(item["turn_id"] == validated["turn_id"] for item in existing):
            raise TraceStoreError(
                "duplicate_turn_id",
                (
                    f"会话 {normalized} 已存在轮次 "
                    f"{validated['turn_id']} 的追踪记录，未重复追加。"
                ),
                session_id=normalized,
                path=path,
            )
        cleaned = sanitize_value(validated, known_secrets())
        new_bytes = (
            _serialize_jsonl_record(cleaned) + "\n"
        ).encode("utf-8")
        existed = path.exists()
        temp_path: str | None = None
        fd: int | None = None
        try:
            existing_bytes = path.read_bytes() if existed else b""
            if existing_bytes and not existing_bytes.endswith(b"\n"):
                existing_bytes += b"\n"
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, temp_path = tempfile.mkstemp(
                prefix=f".{path.name}.",
                suffix=".tmp",
                dir=str(path.parent),
            )
            with os.fdopen(fd, "wb") as handle:
                fd = None
                handle.write(existing_bytes + new_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, path)
            temp_path = None
        except OSError as error:
            detail = (
                "原有追踪未改动。" if existed else "未生成追踪文件。"
            )
            raise TraceStoreError(
                "save_failed",
                f"保存追踪记录失败：{path}（{error}）；{detail}",
                session_id=normalized,
                path=path,
            ) from error
        finally:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            if temp_path is not None:
                try:
                    os.unlink(temp_path)
                except OSError:
                    pass
        return path

    def append_result(
        self,
        session_id: str,
        result: Mapping[str, Any],
    ) -> Path:
        return self.append(
            session_id,
            build_trace_record(result, session_id=session_id),
        )


def _truncate(text: Any, limit: int = 160) -> str:
    value = str(text if text is not None else "")
    value = " ".join(value.split())
    if len(value) <= limit:
        return value
    return value[: limit - 1] + "…"


def _format_usage(usage: Any, usage_known: Any = None) -> str:
    if not isinstance(usage, Mapping):
        return "未知"
    known = (
        bool(usage_known)
        if usage_known is not None
        else bool(usage.get("available"))
    )
    if not known:
        return "未知"
    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    total_tokens = usage.get("total_tokens")
    input_text = "未知" if input_tokens is None else str(input_tokens)
    output_text = "未知" if output_tokens is None else str(output_tokens)
    total_text = "未知" if total_tokens is None else str(total_tokens)
    return f"输入 {input_text} / 输出 {output_text} / 总计 {total_text}"


def _stage_input_summary(stage: Mapping[str, Any]) -> str | None:
    name = stage.get("stage")
    payload = stage.get("input")
    if not isinstance(payload, Mapping):
        return None
    if name == "NLU":
        history = payload.get("history")
        history_count = len(history) if isinstance(history, list) else 0
        return (
            f"原问={_truncate(payload.get('message'))}；"
            f"历史消息数={history_count}"
        )
    if name == "Retrieve":
        strategy = payload.get("strategy")
        strategy_text = f"策略={strategy}；" if strategy else ""
        return (
            f"{strategy_text}"
            f"工具={payload.get('tool')}；"
            f"查询={_truncate(payload.get('query'))}；"
            f"top_k={payload.get('top_k')}"
        )
    if name == "Generate":
        evidence = payload.get("evidence")
        evidence_count = len(evidence) if isinstance(evidence, list) else 0
        return (
            f"问题={_truncate(payload.get('question'))}；"
            f"证据数={evidence_count}"
        )
    return None


def _stage_output_summary(stage: Mapping[str, Any]) -> str | None:
    name = stage.get("stage")
    payload = stage.get("output")
    if not isinstance(payload, Mapping):
        return None
    if name == "NLU":
        entities = payload.get("entities")
        entity_text = (
            "、".join(str(item) for item in entities)
            if isinstance(entities, list) and entities
            else "（无）"
        )
        return (
            f"独立查询={_truncate(payload.get('standalone_query'))}；"
            f"检索查询={_truncate(payload.get('retrieval_query'))}；"
            f"意图={payload.get('intent')}；实体={entity_text}"
        )
    if name == "Retrieve":
        hits = payload.get("hits")
        hit_ids = (
            "、".join(str(hit.get("chunk_id")) for hit in hits if isinstance(hit, Mapping))
            if isinstance(hits, list)
            else ""
        )
        strategy = payload.get("strategy_label") or payload.get("strategy")
        strategy_text = f"策略={strategy}；" if strategy else ""
        change_summary = payload.get("candidate_change_summary")
        change_text = (
            f"候选变化={_truncate(change_summary, 240)}；"
            if change_summary
            else ""
        )
        return (
            f"{strategy_text}{change_text}"
            f"命中数={payload.get('hit_count', 0)}；"
            f"chunk_ids={_truncate(hit_ids, 240) or '（无）'}"
        )
    if name == "Generate":
        answer = payload.get("verified_answer") or payload.get("model_answer")
        claims = payload.get("claims")
        claim_count = len(claims) if isinstance(claims, list) else 0
        return (
            f"有效结论数={claim_count}；"
            f"回答={_truncate(answer)}"
        )
    return None


def _slowest_call_summary(record: Mapping[str, Any]) -> str | None:
    slowest_elapsed = -1.0
    slowest_label: str | None = None
    model_requests = record.get("model_requests")
    if isinstance(model_requests, list):
        for request in model_requests:
            if not isinstance(request, Mapping):
                continue
            elapsed = request.get("elapsed_ms")
            if not isinstance(elapsed, (int, float)):
                continue
            if float(elapsed) > slowest_elapsed:
                slowest_elapsed = float(elapsed)
                slowest_label = (
                    f"模型请求（阶段={request.get('stage')}，"
                    f"模型={request.get('model')}）"
                )
    tool_calls = record.get("tool_calls")
    if isinstance(tool_calls, list):
        for call in tool_calls:
            if not isinstance(call, Mapping):
                continue
            elapsed = call.get("elapsed_ms")
            if not isinstance(elapsed, (int, float)):
                continue
            if float(elapsed) > slowest_elapsed:
                slowest_elapsed = float(elapsed)
                slowest_label = (
                    f"工具调用（工具={call.get('tool')}，"
                    f"阶段={call.get('stage')}）"
                )
    if slowest_label is None:
        return None
    return f"最耗时调用：{slowest_label}，耗时 {slowest_elapsed:.3f}ms"


def format_trace_turn(record: Mapping[str, Any]) -> str:
    """把单轮追踪记录渲染为终端可读文本。"""
    lines: list[str] = []
    turn_id = record.get("turn_id", "未知")
    status = record.get("status", "未知")
    action = record.get("action", "未知")
    elapsed = record.get("elapsed_ms")
    elapsed_text = (
        f"{float(elapsed):.3f}ms" if isinstance(elapsed, (int, float)) else "未知"
    )
    lines.append(
        f"轮次 {turn_id}｜状态：{status}｜动作：{action}｜总耗时：{elapsed_text}"
    )
    user_turn = record.get("user_turn")
    message = (
        user_turn.get("message")
        if isinstance(user_turn, Mapping)
        else record.get("message")
    )
    lines.append(f"  原问：{message}")
    nlu = record.get("nlu")
    if isinstance(nlu, Mapping):
        entities = nlu.get("entities")
        entity_text = (
            "、".join(str(item) for item in entities)
            if isinstance(entities, list) and entities
            else "（无）"
        )
        lines.append(
            f"  NLU：意图={nlu.get('intent')}；"
            f"独立查询={nlu.get('standalone_query')}；"
            f"检索查询={nlu.get('retrieval_query')}；实体={entity_text}"
        )
    retrieval = record.get("retrieval")
    if isinstance(retrieval, Mapping) and retrieval.get("strategy"):
        strategy = retrieval.get("strategy")
        label = retrieval.get("strategy_label") or strategy
        lines.append(
            f"  检索策略：{label}（{strategy}）；"
            f"有效查询={retrieval.get('effective_query')}"
        )
        changes = retrieval.get("candidate_changes")
        rerank = retrieval.get("rerank")
        if isinstance(changes, Mapping):
            rerank_enabled = (
                isinstance(rerank, Mapping)
                and bool(rerank.get("enabled"))
                and rerank.get("status")
                not in {"not_enabled", "not_applicable"}
            )
            parts = [f"基础候选={changes.get('candidate_count')}"]
            if rerank_enabled:
                parts.append(
                    "重排="
                    f"{changes.get('candidate_count')}"
                    "（候选集"
                    + (
                        "保持"
                        if changes.get("candidate_set_preserved")
                        else "改变"
                    )
                    + "）"
                )
            else:
                parts.append("未重排")
            parts.append(f"最终={changes.get('final_count')}")
            entered = changes.get("entered_top_k")
            left = changes.get("left_top_k")
            if isinstance(entered, list) and entered:
                parts.append(
                    "进入前5="
                    + "、".join(
                        f"{item.get('chunk_id')}@{item.get('candidate_rank')}"
                        f"→{item.get('final_rank')}"
                        for item in entered[:5]
                        if isinstance(item, Mapping)
                    )
                )
            if isinstance(left, list) and left:
                parts.append(
                    "离开前5="
                    + "、".join(
                        f"{item.get('chunk_id')}@{item.get('candidate_rank')}"
                        for item in left[:5]
                        if isinstance(item, Mapping)
                    )
                )
            lines.append("  候选变化：" + "；".join(parts))

    stages = record.get("stages")
    if not isinstance(stages, list):
        stages = record.get("trace")
    if isinstance(stages, list):
        lines.append("  阶段：")
        for stage in stages:
            if not isinstance(stage, Mapping):
                continue
            name = stage.get("stage", "未知")
            stage_status = stage.get("status", "未知")
            stage_elapsed = stage.get("elapsed_ms")
            stage_elapsed_text = (
                f"{float(stage_elapsed):.3f}ms"
                if isinstance(stage_elapsed, (int, float))
                else "未知"
            )
            lines.append(
                f"    [{name}] 状态={stage_status} 耗时={stage_elapsed_text}"
            )
            if stage.get("skip_reason"):
                lines.append(f"      跳过原因：{stage['skip_reason']}")
            error = stage.get("error")
            if isinstance(error, Mapping):
                lines.append(
                    f"      异常：{error.get('kind', 'unknown')}："
                    f"{error.get('message', '')}"
                )
            input_summary = _stage_input_summary(stage)
            if input_summary:
                lines.append(f"      输入：{input_summary}")
            output_summary = _stage_output_summary(stage)
            if output_summary:
                lines.append(f"      输出：{output_summary}")

    evidence = record.get("evidence")
    if isinstance(evidence, list) and evidence:
        lines.append("  证据（Top-5）：")
        for item in evidence:
            if not isinstance(item, Mapping):
                continue
            lines.append(
                f"    {item.get('rank')}. score={item.get('score')} "
                f"chunk_id={item.get('chunk_id')} "
                f"paper={item.get('paper_id')} "
                f"section={item.get('section')} "
                f"lines={item.get('line_start')}-{item.get('line_end')} "
                f"text={_truncate(item.get('text'), 80)}"
            )
    else:
        lines.append("  证据（Top-5）：（无）")

    answer = record.get("answer")
    if answer:
        lines.append(f"  回答：{answer}")
    claims = record.get("claims")
    if isinstance(claims, list) and claims:
        lines.append("  结论与引用：")
        for index, claim in enumerate(claims, start=1):
            if not isinstance(claim, Mapping):
                continue
            ids = "、".join(str(item) for item in claim.get("chunk_ids", []))
            lines.append(f"    {index}. {claim.get('text')} [{ids}]")
    citations = record.get("citations")
    if isinstance(citations, list) and citations:
        lines.append("  引用来源：")
        for citation in citations:
            if not isinstance(citation, Mapping):
                continue
            lines.append(
                f"    - {citation.get('chunk_id')}｜"
                f"{citation.get('paper_id')}（{citation.get('title', '')}）｜"
                f"{citation.get('section')}｜"
                f"行 {citation.get('line_start')}-{citation.get('line_end')}"
            )
    rejected = record.get("rejected_claims")
    if isinstance(rejected, list) and rejected:
        lines.append(f"  已拒绝结论：{len(rejected)} 条")
        for item in rejected:
            if not isinstance(item, Mapping):
                continue
            lines.append(
                f"    - {item.get('reason')}：{item.get('message')}"
            )
    validation = record.get("citation_validation")
    if isinstance(validation, Mapping):
        lines.append(
            f"  引用校验：状态={validation.get('status')}；"
            f"候选={validation.get('candidate_count')}；"
            f"接受={validation.get('accepted_claim_count')}；"
            f"拒绝={validation.get('rejected_claim_count')}；"
            f"回查块={'、'.join(validation.get('resolved_chunk_ids', [])) or '（无）'}"
        )

    model_requests = record.get("model_requests")
    if isinstance(model_requests, list) and model_requests:
        lines.append("  模型请求：")
        for request in model_requests:
            if not isinstance(request, Mapping):
                continue
            lines.append(
                f"    - {request.get('request_id')}｜阶段={request.get('stage')}｜"
                f"模型={request.get('model')}｜"
                f"用量={_format_usage(request.get('usage'), request.get('usage_known'))}｜"
                f"耗时={request.get('elapsed_ms')}ms｜状态={request.get('status')}"
            )
            error = request.get("error")
            if isinstance(error, Mapping):
                lines.append(
                    f"      异常：{error.get('kind', 'unknown')}："
                    f"{error.get('message', '')}"
                )

    tool_calls = record.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        lines.append("  工具调用：")
        for call in tool_calls:
            if not isinstance(call, Mapping):
                continue
            summary = json.dumps(
                call.get("result_summary"),
                ensure_ascii=False,
                separators=(",", ":"),
            )
            arguments = json.dumps(
                call.get("arguments"),
                ensure_ascii=False,
                separators=(",", ":"),
            )
            lines.append(
                f"    - {call.get('call_id')}｜阶段={call.get('stage')}｜"
                f"工具={call.get('tool')}｜参数={_truncate(arguments, 200)}｜"
                f"结果={_truncate(summary, 240)}｜"
                f"耗时={call.get('elapsed_ms')}ms｜状态={call.get('status')}"
            )
            error = call.get("error")
            if isinstance(error, Mapping):
                lines.append(
                    f"      异常：{error.get('kind', 'unknown')}："
                    f"{error.get('message', '')}"
                )

    slowest_call = _slowest_call_summary(record)
    if slowest_call:
        lines.append(f"  {slowest_call}")

    failing_stage = earliest_failing_stage(record)
    if failing_stage:
        lines.append(f"  最早失败阶段：{failing_stage}")
    error = record.get("error")
    if isinstance(error, Mapping):
        lines.append(
            f"  错误：环节={error.get('stage', '未知')}；"
            f"类型={error.get('kind', 'unknown')}；"
            f"信息={error.get('message', '')}"
        )
    return sanitize_sensitive_text("\n".join(lines), known_secrets())


def format_trace_records(
    records: Sequence[Mapping[str, Any]],
    *,
    session_id: str,
    limit: int | None = DEFAULT_RECENT_TRACE_TURNS,
) -> str:
    """渲染当前会话最近的轮次追踪；无记录时给出明确提示。"""
    lines = [f"当前会话：{session_id}"]
    total = len(records)
    if not records:
        lines.append("暂无轮次追踪记录。")
        return "\n".join(lines)
    shown = list(records)
    if limit is not None and limit > 0 and len(shown) > limit:
        shown = shown[-limit:]
    range_note = (
        f"共 {total} 轮，显示最近 {len(shown)} 轮"
        if len(shown) < total
        else f"共 {total} 轮"
    )
    lines.append(f"追踪记录（{range_note}）：")
    for index, record in enumerate(shown, start=1):
        if index > 1:
            lines.append("")
        lines.append(format_trace_turn(record))
    return "\n".join(lines)
