"""统一论文 Agent 会话入口。

消息回填和逐次请求的结构借鉴 tyronnescott/nano-cc 的 agent.py 与
tool_registry.py（提交 567e557286b760ce74cf61bd97787fed9e637b66，
Apache-2.0）；本模块使用项目自己的受限论文工具、预算与引用校验。
"""

from __future__ import annotations

import copy
import json
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

from myagent.agent.context import (
    EvidenceLedger,
    build_context,
    make_evidence_message,
)
from myagent.agent.memory import (
    VALID_MEMORY_WRITE_STRATEGIES,
    condition_memory_for_message,
    memory_entries_for_history,
)
from myagent.agent.store import AgentSessionStore
from myagent.agent.usage import summarize_agent_usage
from myagent.llm.client import ModelResult, OpenAICompatibleClient, load_model_config
from myagent.llm.nano_cc_adapter import (
    AgentState,
    CompleteJsonModelAdapter,
    ToolDef,
    ToolRegistry,
)
from myagent.common.safety import known_secrets, normalize_session_id, sanitize_value


AGENT_SCHEMA_VERSION = 1
FINAL_ACTIONS = frozenset(
    {
        "answer",
        "clarify",
        "capability",
        "out_of_scope",
        "insufficient_evidence",
    }
)


class AgentInputError(ValueError):
    """统一入口收到的输入不满足契约。"""


class AgentSchemaError(ValueError):
    """模型动作不是允许的工具或终止动作。"""

    def __init__(self, kind: str, message: str) -> None:
        self.kind = kind
        self.message = message
        super().__init__(message)


@dataclass(frozen=True)
class AgentConfig:
    """单轮硬上限与上下文策略。"""

    max_model_calls: int = 6
    max_searches: int = 2
    max_tool_calls: int = 5
    max_input_tokens: int = 16_000
    max_turn_seconds: float = 90.0
    max_consecutive_errors: int = 2
    final_top_k: int = 5
    context_strategy: str = "B"
    recent_turns: int = 3
    reserve_output_tokens: int = 1_024
    memory_write_strategy: str = "slot"

    def __post_init__(self) -> None:
        for name in (
            "max_model_calls",
            "max_searches",
            "max_tool_calls",
            "max_input_tokens",
            "max_consecutive_errors",
            "final_top_k",
            "recent_turns",
            "reserve_output_tokens",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise AgentInputError(f"{name} 必须是大于 0 的整数")
        if self.final_top_k > 5:
            raise AgentInputError("每轮每次检索和最终证据不得超过 5 块")
        if (
            isinstance(self.max_turn_seconds, bool)
            or not isinstance(self.max_turn_seconds, (int, float))
            or self.max_turn_seconds <= 0
        ):
            raise AgentInputError("max_turn_seconds 必须大于 0")
        if self.context_strategy not in {"A", "B", "N"}:
            raise AgentInputError("context_strategy 只能是 A、B 或 N")
        if self.memory_write_strategy not in VALID_MEMORY_WRITE_STRATEGIES:
            raise AgentInputError("memory_write_strategy 只能是 slot 或 shared")
        if self.max_input_tokens <= self.reserve_output_tokens:
            raise AgentInputError("输入预算必须大于为输出预留的 Token")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _identifier(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex}"


def _elapsed_ms(started: float) -> float:
    return round(max(0.0, (time.perf_counter() - started) * 1000), 3)


def _estimate_tokens(value: Any) -> int:
    """没有模型分词器时提供保守估算，报告同时标明为估算值。"""
    if isinstance(value, str):
        text = value
    else:
        text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    # 中文通常约一字一 token，ASCII 平均约四字符一 token。
    non_ascii = sum(ord(character) > 127 for character in text)
    return max(1, non_ascii + (len(text) - non_ascii + 3) // 4)


def _model_result(raw: Any) -> ModelResult:
    if isinstance(raw, ModelResult):
        return raw
    if isinstance(raw, Mapping):
        usage = raw.get("usage")
        return ModelResult(
            stage=str(raw.get("stage", "Agent")),
            ok=bool(raw.get("ok", True)),
            content=copy.deepcopy(raw.get("content", raw)),
            model=str(raw.get("model", "unknown")),
            usage=copy.deepcopy(usage)
            if isinstance(usage, Mapping)
            else {},
            elapsed_ms=float(raw.get("elapsed_ms", 0.0)),
            status_code=raw.get("status_code"),
            error_kind=raw.get("error_kind"),
            error=raw.get("error"),
        )
    raise AgentSchemaError(
        "invalid_model_result", "模型适配器必须返回 ModelResult 或 JSON 对象"
    )


def _sum_usage(requests: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return summarize_agent_usage(requests)


def _paper_tool_registry() -> ToolRegistry:
    registry = ToolRegistry()
    definitions = [
        ToolDef(
            name="search_papers",
            schema={
                "name": "search_papers",
                "description": (
                    "查询本地 20 篇论文，返回至多 5 个证据块、来源和原文。"
                    "查询应能独立表达当前问题；跨篇比较可分别查询。"
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "top_k": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 5,
                        },
                    },
                    "required": ["query"],
                },
            },
        ),
        ToolDef(
            name="retrieve_chunk",
            schema={
                "name": "retrieve_chunk",
                "description": (
                    "从当前会话证据目录回查一个块。只有回查正文进入本轮模型输入后"
                    "才可引用。"
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {"chunk_id": {"type": "string"}},
                    "required": ["chunk_id"],
                },
            },
        ),
    ]
    for definition in definitions:
        registry.register(definition)
    return registry


PAPER_TOOL_REGISTRY = _paper_tool_registry()


def _tool_schemas() -> list[dict[str, Any]]:
    return PAPER_TOOL_REGISTRY.schemas()


def _system_messages(config: AgentConfig) -> list[dict[str, str]]:
    protocol = {
        "工具动作": {
            "action": "tool",
            "tool_calls": [
                {
                    "id": "可选调用 ID",
                    "name": "search_papers 或 retrieve_chunk",
                    "arguments": {"query": "...", "top_k": 5},
                }
            ],
        },
        "回答动作": {
            "action": "answer",
            "answer": "自然语言回答",
            "claims": [
                {"text": "一条可核验论断", "chunk_ids": ["实际看到的块 ID"]}
            ],
            "gaps": ["仍缺的证据或条件"],
        },
        "澄清动作": {
            "action": "clarify",
            "answer": "具体问题",
            "claims": [],
            "gaps": [],
        },
        "越界动作": {
            "action": "out_of_scope",
            "answer": "说明范围",
            "claims": [],
            "gaps": [],
        },
        "能力说明动作": {
            "action": "capability",
            "answer": "说明实际可用的论文工具和限制",
            "claims": [],
            "gaps": [],
        },
        "证据不足动作": {
            "action": "insufficient_evidence",
            "answer": "说明已确认内容和缺口",
            "claims": [],
            "gaps": ["缺失条件"],
        },
    }
    return [
        {
            "role": "system",
            "content": (
                "你是受限的科研论文问答 Agent，只能使用所提供的两个论文工具。"
                "根据已返回证据决定是否继续搜索、回查、澄清、说明范围或回答。"
                "不得编造块 ID、论文、章节或原句。每条论文事实必须写入 claims，"
                "并关联本轮实际提供且仍可核验的 chunk_ids。证据只覆盖部分问题时"
                "给出来源支持的部分与明确缺口。只输出一个 JSON 动作，不要输出"
                "Markdown 代码块。\n\n允许的工具："
                + json.dumps(_tool_schemas(), ensure_ascii=False, separators=(",", ":"))
                + "\n可选动作：每次只输出其中一个对象：\n"
                + "\n".join(
                    json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
                    for payload in protocol.values()
                )
                + f"\n硬上限：模型调用 {config.max_model_calls}，主动检索 "
                f"{config.max_searches}，工具调用总计 {config.max_tool_calls}。"
            ),
        }
    ]


def _normalize_hit(raw_hit: Mapping[str, Any], rank: int) -> dict[str, Any]:
    required = ("chunk_id", "paper_id", "title", "section", "line_start", "line_end", "text")
    missing = [key for key in required if key not in raw_hit]
    if missing:
        raise ValueError(f"检索结果缺少字段：{', '.join(missing)}")
    chunk_id = raw_hit["chunk_id"]
    text = raw_hit["text"]
    line_start = raw_hit["line_start"]
    line_end = raw_hit["line_end"]
    if not isinstance(chunk_id, str) or not chunk_id.strip():
        raise ValueError("证据块 chunk_id 非法")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"证据块 {chunk_id} 缺少正文")
    if (
        isinstance(line_start, bool)
        or not isinstance(line_start, int)
        or isinstance(line_end, bool)
        or not isinstance(line_end, int)
        or line_start < 1
        or line_end < line_start
    ):
        raise ValueError(f"证据块 {chunk_id} 行号非法")
    normalized = {
        "rank": rank,
        "chunk_id": chunk_id,
        "paper_id": str(raw_hit["paper_id"]),
        "title": str(raw_hit["title"]),
        "section": str(raw_hit["section"]),
        "line_start": line_start,
        "line_end": line_end,
        "text": text,
        "source_path": str(raw_hit.get("source_path", "")),
    }
    for key in ("corpus_version", "chunk_version", "version"):
        if key in raw_hit:
            normalized[key] = copy.deepcopy(raw_hit[key])
    return normalized


def _evidence_version(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        return {}
    identity = raw.get("resource_identity")
    if not isinstance(identity, Mapping):
        return {}
    corpus = identity.get("corpus_sha256") or identity.get(
        "corpus_fingerprint_sha256"
    )
    chunks = identity.get("chunks_sha256")
    chunk_config = identity.get("chunk_config_sha256")
    if not isinstance(corpus, str) or not corpus:
        return {}
    if not isinstance(chunks, str) or not chunks:
        return {}
    chunking_parts = [chunks]
    if isinstance(chunk_config, str) and chunk_config:
        chunking_parts.append(chunk_config)
    return {
        "corpus_version": corpus,
        "chunking_version": ":".join(chunking_parts),
    }


def _current_evidence_version(
    retriever: Any, raw: Any = None
) -> dict[str, Any]:
    """从本次返回或检索器当前块库取得版本，不沿用待核验历史值。"""
    from_raw = _evidence_version(raw)
    if from_raw:
        return from_raw
    getter = getattr(retriever, "current_resource_identity", None)
    if callable(getter):
        identity = getter()
        from_identity = _evidence_version({"resource_identity": identity})
        if from_identity:
            return from_identity
    dense = getattr(retriever, "_dense_retriever", None)
    if dense is not None:
        version = getattr(dense, "version", None)
        if isinstance(version, Mapping):
            identity = {
                "corpus_sha256": getattr(dense, "corpus", None),
                "chunks_sha256": version.get("chunks"),
                "chunk_config_sha256": version.get("chunk_config"),
            }
            from_identity = _evidence_version({"resource_identity": identity})
            if from_identity:
                return from_identity
    return {}


def _public_evidence(item: Mapping[str, Any]) -> dict[str, Any]:
    keys = (
        "rank",
        "chunk_id",
        "paper_id",
        "title",
        "section",
        "line_start",
        "line_end",
        "text",
        "source_path",
        "corpus_version",
        "chunking_version",
    )
    return {key: copy.deepcopy(item[key]) for key in keys if key in item}


def _search_result_messages(
    query: str, evidence: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    return {
        "tool": "search_papers",
        "query": query,
        "count": len(evidence),
        "hits": [_public_evidence(item) for item in evidence],
        "notice": "这些块的正文已在本次结果中提供；只可在仍通过来源校验时引用。",
    }


def _normalized_search(
    raw: Any, *, top_k: int, version: Mapping[str, Any]
) -> list[dict[str, Any]]:
    raw_hits = raw.get("hits") if isinstance(raw, Mapping) else raw
    if not isinstance(raw_hits, list):
        raise ValueError("search_papers 必须返回 hits 列表")
    ordered = sorted(
        enumerate(raw_hits, start=1),
        key=lambda pair: (
            pair[1].get("rank", pair[0])
            if isinstance(pair[1], Mapping)
            and isinstance(pair[1].get("rank", pair[0]), int)
            else pair[0],
            pair[0],
        ),
    )
    evidence: list[dict[str, Any]] = []
    seen: set[str] = set()
    for position, hit in ordered:
        if not isinstance(hit, Mapping):
            raise ValueError(f"第 {position} 条检索结果不是对象")
        normalized = _normalize_hit(hit, int(hit.get("rank", position)))
        if normalized["chunk_id"] in seen:
            continue
        seen.add(normalized["chunk_id"])
        if version:
            normalized.update(copy.deepcopy(dict(version)))
        evidence.append(normalized)
        if len(evidence) >= top_k:
            break
    return evidence


def _normalized_lookup(
    raw: Any,
    requested_id: str,
    *,
    actual_version: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError("retrieve_chunk 必须返回对象")
    chunk = raw.get("chunk")
    metadata = chunk if isinstance(chunk, Mapping) else raw
    normalized = _normalize_hit(metadata, 1)
    if normalized["chunk_id"] != requested_id:
        raise ValueError("回查返回了其他块")
    if actual_version:
        for key in ("corpus_version", "chunking_version"):
            if key in actual_version:
                normalized[key] = copy.deepcopy(actual_version[key])
    return normalized


def _same_evidence(recorded: Mapping[str, Any], current: Mapping[str, Any]) -> bool:
    keys = (
        "chunk_id",
        "paper_id",
        "title",
        "section",
        "line_start",
        "line_end",
        "text",
    )
    if not all(recorded.get(key) == current.get(key) for key in keys):
        return False
    return all(
        current.get(key) == recorded.get(key)
        for key in ("corpus_version", "chunking_version")
        if recorded.get(key) is not None
    )


def _validate_action(content: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(content, Mapping):
        raise AgentSchemaError("invalid_action", "模型动作必须是对象")
    wrapper_keys = {
        "工具动作",
        "回答动作",
        "澄清动作",
        "越界动作",
        "能力说明动作",
        "证据不足动作",
    }
    wrappers = [key for key in content if key in wrapper_keys]
    if len(wrappers) == 1 and len(content) == 1:
        wrapped = content[wrappers[0]]
        if isinstance(wrapped, Mapping):
            content = wrapped
    action = content.get("action")
    raw_tool_calls = content.get("tool_calls")
    if action in {"tool", "tools"} or (
        action is None and isinstance(raw_tool_calls, list) and raw_tool_calls
    ):
        if not isinstance(raw_tool_calls, list) or not raw_tool_calls:
            raise AgentSchemaError("invalid_tool_action", "工具动作缺少 tool_calls")
        calls: list[dict[str, Any]] = []
        for position, item in enumerate(raw_tool_calls, start=1):
            if not isinstance(item, Mapping):
                raise AgentSchemaError(
                    "invalid_tool_call", f"第 {position} 个工具调用不是对象"
                )
            name = item.get("name")
            arguments = item.get("arguments", item.get("input"))
            if not isinstance(name, str) or not PAPER_TOOL_REGISTRY.contains(name):
                raise AgentSchemaError(
                    "tool_not_allowed", f"工具 {name!r} 不在论文白名单中"
                )
            if not isinstance(arguments, Mapping):
                raise AgentSchemaError(
                    "invalid_tool_arguments", "工具参数必须是对象"
                )
            calls.append(
                {
                    "id": item.get("id"),
                    "name": str(name),
                    "arguments": copy.deepcopy(dict(arguments)),
                }
            )
        return {"action": "tool", "tool_calls": calls}
    if action in {"search", "retrieve"}:
        name = "search_papers" if action == "search" else "retrieve_chunk"
        return {
            "action": "tool",
            "tool_calls": [{"id": None, "name": name, "arguments": copy.deepcopy(dict(content))}],
        }
    if action not in FINAL_ACTIONS:
        raise AgentSchemaError(
            "invalid_action",
            f"action {action!r} 既不是论文工具也不是允许的终止动作",
        )
    answer = content.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise AgentSchemaError("missing_answer", "终止动作必须给出非空 answer")
    claims = content.get("claims", [])
    gaps = content.get("gaps", [])
    if not isinstance(claims, list) or not isinstance(gaps, list):
        raise AgentSchemaError(
            "invalid_claims_or_gaps", "claims 和 gaps 必须是数组"
        )
    return {
        "action": action,
        "answer": answer,
        "claims": copy.deepcopy(claims),
        "gaps": [str(item) for item in gaps],
    }


def _public_call(call: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": call.get("id"),
        "name": call.get("name"),
        "arguments": copy.deepcopy(call.get("arguments")),
    }


def _empty_result(
    *,
    turn_id: str,
    session_id: str,
    attempt_id: str,
    message: str,
    config: AgentConfig,
) -> dict[str, Any]:
    return {
        "schema_version": AGENT_SCHEMA_VERSION,
        "turn_id": turn_id,
        "session_id": session_id,
        "attempt_id": attempt_id,
        "message": message,
        "created_at": _utc_now(),
        "completed_at": None,
        "elapsed_ms": None,
        "status": "ok",
        "action": None,
        "answer": "",
        "claims": [],
        "citations": [],
        "rejected_claims": [],
        "gaps": [],
        "termination_reason": None,
        "evidence": [],
        "evidence_directory": [],
        "trace_id": _identifier("trace"),
        "model_requests": [],
        "tool_calls": [],
        "history_checks": [],
        "usage": {
            "available": False,
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
        },
        "counters": {
            "model_calls": 0,
            "search_calls": 0,
            "tool_calls": 0,
            "retrieve_calls": 0,
            "blocked_calls": 0,
        },
        "termination": None,
        "config": config.to_dict(),
        "error": None,
    }


def _known_secrets(model: Any) -> tuple[str, ...]:
    secrets: list[str] = list(known_secrets())
    config = getattr(model, "config", None)
    api_key = getattr(config, "api_key", None)
    if isinstance(api_key, str) and api_key:
        secrets.append(api_key)
    return tuple(dict.fromkeys(secrets))


def _finish(
    result: dict[str, Any],
    *,
    started: float,
    model: Any,
    action: str,
    reason: str,
) -> dict[str, Any]:
    result["action"] = action
    result["termination_reason"] = reason
    result["termination"] = {
        "action": action,
        "reason": reason,
        "counters": copy.deepcopy(result["counters"]),
        "completed_at": _utc_now(),
    }
    result["completed_at"] = _utc_now()
    result["elapsed_ms"] = _elapsed_ms(started)
    result["usage"] = _sum_usage(result["model_requests"])
    return sanitize_value(copy.deepcopy(result), _known_secrets(model))


def _check_final_claims(
    action: Mapping[str, Any],
    *,
    eligible: Mapping[str, Mapping[str, Any]],
    retriever: Any,
    actual_version: Mapping[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    citations: list[dict[str, Any]] = []
    gaps = list(action.get("gaps", []))
    seen_citations: set[str] = set()
    for position, raw_claim in enumerate(action.get("claims", []), start=1):
        if not isinstance(raw_claim, Mapping):
            rejected.append(
                {"position": position, "text": str(raw_claim), "reason": "invalid_claim"}
            )
            continue
        text = raw_claim.get("text")
        ids = raw_claim.get("chunk_ids")
        if not isinstance(text, str) or not text.strip() or not isinstance(ids, list):
            rejected.append(
                {"position": position, "text": str(text or ""), "reason": "invalid_claim"}
            )
            continue
        claim_citations: list[dict[str, Any]] = []
        invalid_ids: list[str] = []
        for raw_id in ids:
            chunk_id = str(raw_id)
            evidence = eligible.get(chunk_id)
            if evidence is None:
                invalid_ids.append(chunk_id)
                continue
            try:
                raw_lookup = retriever.retrieve_chunk(chunk_id)
                live_version = copy.deepcopy(dict(actual_version or {}))
                if not live_version:
                    live_version = _current_evidence_version(
                        retriever, raw_lookup
                    )
                if not live_version:
                    raise ValueError("无法取得当前语料和分块版本")
                verified = _normalized_lookup(
                    raw_lookup,
                    chunk_id,
                    actual_version=live_version,
                )
            except Exception:
                invalid_ids.append(chunk_id)
                continue
            if not _same_evidence(evidence, verified):
                invalid_ids.append(chunk_id)
                continue
            citation = _public_evidence(verified)
            citation["turn_id"] = evidence.get("turn_id")
            citation["source_session_id"] = evidence.get("source_session_id")
            citation["source_turn_id"] = evidence.get("source_turn_id") or evidence.get(
                "turn_id"
            )
            citation["verified"] = True
            claim_citations.append(citation)
            if chunk_id not in seen_citations:
                seen_citations.add(chunk_id)
                citations.append(copy.deepcopy(citation))
        if invalid_ids or not claim_citations:
            rejected.append(
                {
                    "position": position,
                    "text": text,
                    "chunk_ids": [str(item) for item in ids],
                    "reason": "citation_not_verified",
                    "invalid_chunk_ids": invalid_ids,
                }
            )
            gaps.append("有论断缺少本轮已提供且通过来源核验的证据。")
            continue
        accepted.append(
            {
                "position": position,
                "text": text,
                "chunk_ids": [item["chunk_id"] for item in claim_citations],
            }
        )
    return accepted, rejected, citations, list(dict.fromkeys(gaps))


def _history_evidence(
    history: Sequence[Mapping[str, Any]] | None,
    *,
    session_id: str,
) -> list[dict[str, Any]]:
    evidence: list[dict[str, Any]] = []
    for turn_position, turn in enumerate(history or (), start=1):
        if not isinstance(turn, Mapping):
            continue
        if turn.get("session_id") not in {None, session_id}:
            continue
        for item in turn.get("evidence", []) or []:
            if isinstance(item, Mapping):
                copied = copy.deepcopy(dict(item))
                source_session = copied.get("source_session_id")
                if (
                    source_session is not None
                    and source_session != session_id
                ):
                    continue
                copied.setdefault("turn_id", turn.get("turn_id"))
                copied.setdefault(
                    "turn_position",
                    turn.get("turn_position", turn_position),
                )
                copied.setdefault("source_turn_id", turn.get("turn_id"))
                copied.setdefault("source_session_id", session_id)
                evidence.append(copied)
    return evidence


_condition_memory_for_message = condition_memory_for_message


def _unavailable_tool(call_id: str, status: str, message: str) -> dict[str, Any]:
    return {
        "ok": False,
        "status": status,
        "error": {"kind": status, "message": message},
    }


NATIVE_SUMMARY_PREFIX = "<native_conversation_summary>\n"


def _native_summary_candidates(
    history: Sequence[Mapping[str, Any]] | None,
    *,
    recent_turns: int,
) -> list[dict[str, str]]:
    turns: list[dict[str, str]] = []
    for turn in history or ():
        if not isinstance(turn, Mapping):
            continue
        prior_message = turn.get("message")
        prior_answer = turn.get("answer")
        if not isinstance(prior_message, str) or not isinstance(prior_answer, str):
            continue
        turns.append({"user": prior_message, "assistant": prior_answer})
    return turns[: max(0, len(turns) - recent_turns)]


def _native_summary_prompt(
    older_turns: Sequence[Mapping[str, str]],
) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "你是会话压缩器。只压缩给定旧对话，供后续问答作为背景。"
                "保留用户约束、更正、指代、数值、单位、比较对象和未决问题；"
                "不得补充对话中没有的事实，不得把摘要当作论文证据。"
                '只输出 JSON：{"summary":"摘要正文"}。'
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "task": "压缩旧对话，最近若干轮不在此摘要范围内",
                    "history": list(older_turns),
                },
                ensure_ascii=False,
                separators=(",", ":"),
            ),
        },
    ]


def run_agent_turn(
    message: str,
    *,
    model: Any = None,
    retriever: Any = None,
    session_id: str | None = None,
    history: Sequence[Mapping[str, Any]] | None = None,
    config: AgentConfig | None = None,
    turn_id: str | None = None,
    attempt_id: str | None = None,
    store: AgentSessionStore | None = None,
    token_counter: Callable[[str], int] | None = None,
    initial_sources: Sequence[Mapping[str, Any]] = (),
    initial_catalog: Sequence[Mapping[str, Any]] = (),
    initial_system_messages: Sequence[str] = (),
) -> dict[str, Any]:
    """执行一次用户输入，允许模型在预算内多次调用论文工具。

    `model` 只需提供 `complete_json(messages, stage=...)`；返回
    `ModelResult` 或 JSON 对象。`retriever` 沿用 T14 的
    `search_papers` 与 `retrieve_chunk` 接口。
    """
    if not isinstance(message, str) or not message.strip():
        raise AgentInputError("消息不能为空")
    config = config or AgentConfig()
    session_id = normalize_session_id(session_id or _identifier("session"))
    requested_turn_id = turn_id
    if attempt_id is not None and requested_turn_id is None:
        raise AgentInputError("指定 attempt_id 时必须同时指定要恢复的 turn_id")
    turn_id = turn_id or _identifier("turn")
    attempt_id = attempt_id or _identifier("attempt")
    if model is None:
        model = OpenAICompatibleClient(load_model_config())
    if retriever is None:
        from myagent.retrieval_strategy import StrategyRetriever

        retriever = StrategyRetriever(strategy="p1-dr")

    model_adapter = CompleteJsonModelAdapter(model)
    secrets = _known_secrets(model)
    if store is not None:
        started_attempt = store.begin_attempt(
            session_id,
            message,
            config=config.to_dict(),
            budget={
                "max_input_tokens": config.max_input_tokens,
                "max_model_calls": config.max_model_calls,
                "max_searches": config.max_searches,
                "max_tool_calls": config.max_tool_calls,
                "max_turn_seconds": config.max_turn_seconds,
            },
            turn_id=requested_turn_id,
            attempt_id=attempt_id if requested_turn_id is not None else None,
            extra_secrets=secrets,
        )
        turn_id = started_attempt["turn_id"]
        attempt_id = started_attempt["attempt_id"]
        message = started_attempt["message"]

    started = time.perf_counter()
    result = _empty_result(
        turn_id=turn_id,
        session_id=session_id,
        attempt_id=attempt_id,
        message=message,
        config=config,
    )

    def finalize(*, action: str, reason: str) -> dict[str, Any]:
        if action in {"error", "budget_exhausted"}:
            result["status"] = "error"
        output = _finish(
            result,
            started=started,
            model=model,
            action=action,
            reason=reason,
        )
        if store is None:
            return output
        payload = {
            "status": output["status"],
            "action": output["action"],
            "answer": output["answer"],
            "claims": copy.deepcopy(output["claims"]),
            "gaps": copy.deepcopy(output["gaps"]),
            "evidence": copy.deepcopy(output["evidence"]),
            "citations": copy.deepcopy(output["citations"]),
            "rejected_claims": copy.deepcopy(output["rejected_claims"]),
            "citation_validation": {
                "accepted_claim_count": len(output["claims"]),
                "rejected_claim_count": len(output["rejected_claims"]),
                "resolved_chunk_ids": [
                    item["chunk_id"] for item in output["citations"]
                ],
            },
            "usage": copy.deepcopy(output["usage"]),
            "native_summary": copy.deepcopy(
                output.get("native_summary_events", [])
            ),
            "termination_events": [copy.deepcopy(output["termination"])],
            "error": copy.deepcopy(output["error"]),
            "budget": copy.deepcopy(output["counters"]),
        }
        completed = store.complete_attempt(
            session_id,
            turn_id,
            attempt_id,
            payload,
            select_scoring=(
                output["status"] == "ok"
                and output["counters"]["model_calls"]
                <= config.max_model_calls
                and output["counters"]["search_calls"]
                <= config.max_searches
                and output["counters"]["tool_calls"]
                <= config.max_tool_calls
                and output["elapsed_ms"]
                <= config.max_turn_seconds * 1000
            ),
            extra_secrets=secrets,
        )
        store.append_trace_event(
            session_id,
            "attempt_completed",
            {
                "action": output["action"],
                "termination_reason": output["termination_reason"],
                "usage": output["usage"],
            },
            turn_id=turn_id,
            attempt_id=attempt_id,
            extra_secrets=secrets,
        )
        output["persistence"] = {
            "session_path": str(store.path_for(session_id)),
            "trace_path": str(store.trace_path_for(session_id)),
            "scoring_attempt_id": (
                attempt_id
                if completed.get("selected_for_scoring") is True
                else None
            ),
        }
        return output

    def persist_model_request(
        record: Mapping[str, Any],
        *,
        status: str,
        response: Any,
    ) -> None:
        if store is None:
            return
        store.append_model_request(
            session_id,
            turn_id,
            attempt_id,
            {
                "request_id": record["request_id"],
                "sequence": record["attempt"],
                "status": status,
                "messages": copy.deepcopy(record["messages"]),
                "visible_evidence_ids": copy.deepcopy(
                    record["visible_evidence_ids"]
                ),
                "response": copy.deepcopy(response),
                "usage": copy.deepcopy(record["usage"]),
                "estimated_usage": copy.deepcopy(
                    record.get("estimated_usage", {})
                ),
                "elapsed_ms": record["elapsed_ms"],
                "tools": copy.deepcopy(record["tools"]),
                "context": copy.deepcopy(record["context"]),
            },
            extra_secrets=secrets,
        )
        store.append_trace_event(
            session_id,
            "model_request",
            {
                "request_id": record["request_id"],
                "status": status,
                "usage": record["usage"],
            },
            turn_id=turn_id,
            attempt_id=attempt_id,
            extra_secrets=secrets,
        )

    def persist_tool_call(
        record: Mapping[str, Any],
        *,
        request_sequence: int,
    ) -> None:
        if store is None:
            return
        store.record_tool_call(
            session_id,
            turn_id,
            attempt_id,
            {
                "tool_call_id": record["tool_call_id"],
                "request_sequence": request_sequence,
                "name": record["name"],
                "arguments": copy.deepcopy(record["arguments"]),
                "status": (
                    record["status"]
                    if record["status"] in {"ok", "error", "blocked"}
                    else "error"
                ),
                "raw_result": copy.deepcopy(
                    record.get("raw_result", record["original_result"])
                ),
                "visible_result": copy.deepcopy(record["visible_result"]),
                "elapsed_ms": record["elapsed_ms"],
                "error": copy.deepcopy(record["error"]),
                "permitted": record["permitted"],
                "visibility": record.get("visibility"),
            },
            extra_secrets=secrets,
        )
        store.append_trace_event(
            session_id,
            "tool_call",
            {
                "tool_call_id": record["tool_call_id"],
                "name": record["name"],
                "status": record["status"],
                "error": copy.deepcopy(record["error"]),
            },
            turn_id=turn_id,
            attempt_id=attempt_id,
            extra_secrets=secrets,
        )

    if store is not None:
        store.append_trace_event(
            session_id,
            "attempt_started",
            {
                "message": message,
                "config": config.to_dict(),
            },
            turn_id=turn_id,
            attempt_id=attempt_id,
            extra_secrets=secrets,
        )
    requests: list[dict[str, Any]] = result["model_requests"]
    summary_message: dict[str, str] | None = None
    result["native_summary_events"] = []
    result["counters"]["native_summary_calls"] = 0
    if config.context_strategy == "N":
        all_turns = _native_summary_candidates(history, recent_turns=0)
        older_turns = _native_summary_candidates(
            history, recent_turns=config.recent_turns
        )
        usable_input = config.max_input_tokens - config.reserve_output_tokens
        available_older_turns = len(older_turns)
        fitting_turns: list[dict[str, str]] = []
        for candidate in older_turns:
            trial = [*fitting_turns, candidate]
            if _estimate_tokens(_native_summary_prompt(trial)) <= usable_input:
                fitting_turns = trial
            else:
                break
        older_turns = fitting_turns
        estimated_history_tokens = _estimate_tokens(
            json.dumps(
                list(history or ()),
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )
        estimated_fixed_tokens = (
            _estimate_tokens(_system_messages(config))
            + _estimate_tokens(list(initial_system_messages))
            + _estimate_tokens(_tool_schemas())
            + _estimate_tokens(message)
            + 64
        )
        if (
            older_turns
            and estimated_history_tokens + estimated_fixed_tokens > usable_input
        ):
            result["counters"]["native_summary_calls"] += 1
            result["counters"]["model_calls"] += 1
            summary_messages = _native_summary_prompt(older_turns)
            summary_record: dict[str, Any] = {
                "request_id": f"{turn_id}:native-summary:1",
                "attempt": result["counters"]["model_calls"],
                "created_at": _utc_now(),
                "stage": "native_summary",
                "messages": summary_messages,
                "visible_evidence_ids": [],
                "tools": [],
                "context": {
                    "policy": "native_summary",
                    "estimated_full_history_tokens": (
                        estimated_history_tokens
                        + estimated_fixed_tokens
                    ),
                    "usable_input_tokens": usable_input,
                    "older_turn_count": len(older_turns),
                    "available_older_turn_count": available_older_turns,
                    "recent_turns_kept": config.recent_turns,
                },
                "estimated_usage": {
                    "available": True,
                    "input_tokens": _estimate_tokens(summary_messages),
                    "output_token_reserve": config.reserve_output_tokens,
                    "method": "utf8_estimate",
                },
                "elapsed_ms": 0.0,
                "usage": {},
                "model": "unknown",
                "raw_content": None,
                "status": "error",
                "response": None,
                "error": None,
            }
            summary_started = time.perf_counter()
            try:
                raw_summary_result = model_adapter.complete(
                    summary_messages,
                    stage="PaperAgent:native_summary",
                    timeout_seconds=max(
                        0.0,
                        started
                        + config.max_turn_seconds
                        - time.perf_counter(),
                    ),
                )
                summary_result = _model_result(raw_summary_result)
            except Exception as error:
                summary_result = ModelResult(
                    stage="PaperAgent:native_summary",
                    ok=False,
                    content=None,
                    model="unknown",
                    usage={},
                    elapsed_ms=_elapsed_ms(summary_started),
                    error_kind="model_exception",
                    error=str(error),
                )
            summary_record["elapsed_ms"] = summary_result.elapsed_ms
            summary_record["usage"] = copy.deepcopy(dict(summary_result.usage))
            summary_record["model"] = summary_result.model
            summary_record["raw_content"] = copy.deepcopy(summary_result.content)
            summary_text: str | None = None
            summary_error: str | None = None
            accepted = False
            if not summary_result.ok:
                summary_error = (
                    summary_result.error or "原生摘要模型调用失败"
                )
            elif not isinstance(summary_result.content, Mapping):
                summary_error = "原生摘要响应必须是 JSON 对象"
            else:
                candidate = summary_result.content.get(
                    "summary",
                    summary_result.content.get("摘要"),
                )
                if not isinstance(candidate, str) or not candidate.strip():
                    summary_error = "原生摘要响应缺少非空 summary"
                else:
                    summary_text = candidate.strip()
                    summary_limit = min(
                        2_048,
                        max(256, usable_input // 3),
                    )
                    if _estimate_tokens(summary_text) > summary_limit:
                        summary_error = (
                            f"原生摘要超过本档预留的 {summary_limit} Token 上限"
                        )
                    else:
                        accepted = True
            summary_record["status"] = "ok" if accepted else "error"
            summary_record["response"] = copy.deepcopy(
                summary_result.content
            )
            summary_record["error"] = (
                None
                if accepted
                else {
                    "kind": summary_result.error_kind or "invalid_summary",
                    "message": summary_error or "原生摘要未被接受",
                }
            )
            requests.append(summary_record)
            persist_model_request(
                summary_record,
                status=summary_record["status"],
                response=summary_record["response"],
            )
            result["native_summary_events"].append(
                {
                    "triggered": True,
                    "accepted": accepted,
                    "older_turn_count": len(older_turns),
                    "available_older_turn_count": available_older_turns,
                    "estimated_full_history_tokens": (
                        estimated_history_tokens
                        + estimated_fixed_tokens
                    ),
                    "usable_input_tokens": usable_input,
                    "summary": summary_text if accepted else None,
                    "estimated_summary_tokens": (
                        _estimate_tokens(summary_text)
                        if summary_text is not None
                        else None
                    ),
                    "error": copy.deepcopy(summary_record["error"]),
                }
            )
            if accepted and summary_text is not None:
                summary_message = {
                    "role": "system",
                    "content": NATIVE_SUMMARY_PREFIX
                    + json.dumps(
                        {
                            "summary": summary_text,
                            "scope": "older_conversation_only",
                            "status": "background_only_not_evidence",
                        },
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                }
    tools: list[dict[str, Any]] = result["tool_calls"]
    eligible: dict[str, dict[str, Any]] = {}
    directory: dict[str, dict[str, Any]] = {}
    directory_sources: dict[str, dict[str, Any]] = {}
    queries: dict[str, str] = {}
    used_tool_ids: set[str] = set()
    all_history = _history_evidence(history, session_id=session_id)

    recent_ids: set[str] = set()
    for item in all_history:
        turn_position = item.get("turn_position")
        if (
            isinstance(turn_position, int)
            and turn_position >= max(1, len(history or ()) - config.recent_turns + 1)
        ):
            recent_ids.add(str(item.get("chunk_id")))
        else:
            pass

    version_pairs = {
        (str(item.get("corpus_version")), str(item.get("chunking_version")))
        for item in all_history
        if isinstance(item.get("corpus_version"), str)
        and isinstance(item.get("chunking_version"), str)
        and item.get("corpus_version")
        and item.get("chunking_version")
    }
    live_history_version = (
        _current_evidence_version(retriever) if version_pairs else {}
    )
    history_stale = bool(
        version_pairs
        and live_history_version
        and any(
            (str(item.get("corpus_version")), str(item.get("chunking_version")))
            != (
                live_history_version.get("corpus_version"),
                live_history_version.get("chunking_version"),
            )
            for item in all_history
            if item.get("corpus_version") and item.get("chunking_version")
        )
    )
    ledger: EvidenceLedger | None = None
    if len(version_pairs) == 1 and not history_stale:
        corpus_version, chunking_version = next(iter(version_pairs))
        ledger = EvidenceLedger(corpus_version, chunking_version)

    for position, item in enumerate(all_history, start=1):
        chunk_id = str(item.get("chunk_id", ""))
        if not chunk_id or chunk_id in eligible:
            continue
        if history_stale:
            result["history_checks"].append(
                {
                    "chunk_id": chunk_id,
                    "kind": "history_version",
                    "turn_id": item.get("turn_id"),
                    "status": "rejected",
                    "reason": "corpus_or_chunking_version_changed",
                }
            )
            continue
        is_recent = chunk_id in recent_ids
        if is_recent:
            check = {
                "chunk_id": chunk_id,
                "kind": "recent_history",
                "turn_id": item.get("turn_id"),
                "status": "rejected",
            }
            try:
                raw_lookup = retriever.retrieve_chunk(chunk_id)
                actual_version = _current_evidence_version(
                    retriever, raw_lookup
                )
                if not actual_version:
                    raise ValueError("无法取得当前语料和分块版本")
                current = _normalized_lookup(
                    raw_lookup,
                    chunk_id,
                    actual_version=actual_version,
                )
                if _same_evidence(item, current):
                    current["turn_id"] = item.get("turn_id")
                    current["source_turn_id"] = item.get("turn_id")
                    current["source_session_id"] = session_id
                    current["origin"] = "history"
                    eligible[chunk_id] = current
                    directory.pop(chunk_id, None)
                    directory_sources.pop(chunk_id, None)
                    if ledger is not None:
                        try:
                            ledger.add(
                                current,
                                source_turn=str(item.get("turn_id") or "history"),
                                source_kind="history_verification",
                            )
                        except ValueError:
                            check["status"] = "rejected"
                            check["reason"] = "evidence_conflict"
                            eligible.pop(chunk_id, None)
                            continue
                    check["status"] = "verified"
                else:
                    check["reason"] = "text_or_location_changed"
            except Exception as error:
                check["reason"] = f"lookup_failed: {error}"
            result["history_checks"].append(check)
        else:
            directory_sources[chunk_id] = copy.deepcopy(item)
            directory[chunk_id] = {
                "chunk_id": chunk_id,
                "paper_id": item.get("paper_id"),
                "title": item.get("title"),
                "section": item.get("section"),
                "line_start": item.get("line_start"),
                "line_end": item.get("line_end"),
                "turn_id": item.get("turn_id"),
                "source_turn_id": item.get("source_turn_id") or item.get("turn_id"),
                "source_session_id": session_id,
            }
            if ledger is not None:
                try:
                    ledger.add(
                        item,
                        source_turn=str(item.get("turn_id") or "history"),
                        source_kind="history_directory",
                    )
                except ValueError:
                    directory.pop(chunk_id, None)
                    directory_sources.pop(chunk_id, None)
    # A 仍可从证据目录定位后重新搜索；B 才开放受限回查。
    if config.context_strategy == "A":
        directory.clear()
        result["evidence_directory"] = []
    else:
        result["evidence_directory"] = list(directory.values())
        result["evidence"] = [dict(item) for item in eligible.values()]

    def load_fixed_evidence(
        items: Sequence[Mapping[str, Any]],
        *,
        catalog_only: bool,
    ) -> None:
        nonlocal ledger
        for position, item in enumerate(items, start=1):
            if not isinstance(item, Mapping):
                raise AgentInputError(
                    f"初始证据第 {position} 项必须是对象"
                )
            chunk_ids = item.get("chunk_ids")
            if not isinstance(chunk_ids, list) or not chunk_ids:
                chunk_ids = [item.get("chunk_id")]
            for raw_chunk_id in chunk_ids:
                if not isinstance(raw_chunk_id, str) or not raw_chunk_id.strip():
                    raise AgentInputError(
                        f"初始证据第 {position} 项缺少 chunk_id"
                    )
                chunk_id = raw_chunk_id.strip()
                preload = (
                    getattr(retriever, "preload_chunk", None)
                    if catalog_only
                    else None
                )
                if callable(preload):
                    raw_lookup = preload(chunk_id)
                else:
                    raw_lookup = retriever.retrieve_chunk(chunk_id)
                actual_version = _current_evidence_version(
                    retriever, raw_lookup
                )
                if not actual_version:
                    raise AgentInputError(
                        f"无法取得初始证据 {chunk_id} 的语料版本"
                    )
                current = _normalized_lookup(
                    raw_lookup,
                    chunk_id,
                    actual_version=actual_version,
                )
                expected_paper = item.get("paper_id")
                if (
                    isinstance(expected_paper, str)
                    and expected_paper
                    and current.get("paper_id") != expected_paper
                ):
                    raise AgentInputError(
                        f"初始证据 {chunk_id} 的论文归属与题库不一致"
                    )
                current["turn_id"] = (
                    "decision-state" if catalog_only else "initial-source"
                )
                current["source_turn_id"] = current["turn_id"]
                current["source_session_id"] = session_id
                current["origin"] = (
                    "initial_catalog" if catalog_only else "initial_source"
                )
                if ledger is None:
                    ledger = EvidenceLedger(
                        str(current["corpus_version"]),
                        str(current["chunking_version"]),
                    )
                if ledger is not None:
                    ledger.add(
                        current,
                        source_turn=str(current["turn_id"]),
                        source_kind=str(current["origin"]),
                    )
                if catalog_only:
                    directory_sources[chunk_id] = copy.deepcopy(current)
                    directory[chunk_id] = {
                        "chunk_id": chunk_id,
                        "paper_id": current.get("paper_id"),
                        "title": current.get("title"),
                        "section": current.get("section"),
                        "line_start": current.get("line_start"),
                        "line_end": current.get("line_end"),
                        "turn_id": current.get("turn_id"),
                        "source_turn_id": current.get("turn_id"),
                        "source_session_id": session_id,
                    }
                else:
                    eligible[chunk_id] = current
                    directory.pop(chunk_id, None)
                    directory_sources.pop(chunk_id, None)

    load_fixed_evidence(initial_catalog, catalog_only=True)
    load_fixed_evidence(initial_sources, catalog_only=False)
    if config.context_strategy == "A":
        directory.clear()
        result["evidence_directory"] = []
    else:
        result["evidence_directory"] = list(directory.values())
        result["evidence"] = [dict(item) for item in eligible.values()]

    conversation: list[dict[str, Any]] = _system_messages(config)
    for content in initial_system_messages:
        if not isinstance(content, str) or not content.strip():
            raise AgentInputError("初始 system 消息必须是非空字符串")
        conversation.append({"role": "system", "content": content})
    if summary_message is not None:
        conversation.append(summary_message)
    for turn in (history or ())[-config.recent_turns :]:
        if not isinstance(turn, Mapping):
            continue
        prior_message = turn.get("message")
        prior_answer = turn.get("answer")
        if isinstance(prior_message, str) and isinstance(prior_answer, str):
            conversation.append({"role": "user", "content": prior_message})
            conversation.append({"role": "assistant", "content": prior_answer})

    state = {
        "session_id": session_id,
        "question": message,
        "usage_limits": {
            "searches_used": 0,
            "tool_calls_used": 0,
        },
    }
    conversation.append(
        {
            "role": "user",
            "content": json.dumps(
                {"question": message, "state": state},
                ensure_ascii=False,
                separators=(",", ":"),
            ),
        }
    )
    current_user_index = len(conversation) - 1
    if eligible:
        conversation.append(
            make_evidence_message(
                [item for item in eligible.values() if item.get("corpus_version")]
            )
        )

    memory_entries = memory_entries_for_history(
        history,
        strategy=config.memory_write_strategy,
    )

    loop_state = AgentState(messages=conversation)
    conversation = loop_state.messages
    consecutive_errors = 0
    deadline = started + config.max_turn_seconds
    while result["counters"]["model_calls"] < config.max_model_calls:
        remaining_time = deadline - time.perf_counter()
        if remaining_time <= 0:
            return finalize(action="error", reason="time_limit")

        result["counters"]["model_calls"] += 1
        request_id = f"{turn_id}:model:{result['counters']['model_calls']}"
        state["usage_limits"] = {
            "model_calls_used": result["counters"]["model_calls"] - 1,
            "searches_used": result["counters"]["search_calls"],
            "tool_calls_used": result["counters"]["tool_calls"],
        }
        conversation[current_user_index]["content"] = json.dumps(
            {
                "question": message,
                "state": state,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
        try:
            context = build_context(
                conversation,
                policy=config.context_strategy.lower(),
                input_budget_tokens=config.max_input_tokens,
                output_reserve_tokens=config.reserve_output_tokens,
                recent_turns=config.recent_turns,
                evidence_ledger=ledger,
                memory_entries=(
                    memory_entries
                    if config.context_strategy in {"B", "N"}
                    else ()
                ),
                tool_schemas=_tool_schemas(),
                token_counter=token_counter,
            )
        except ValueError as error:
            result["status"] = "error"
            result["error"] = {
                "kind": "context_error",
                "message": str(error),
            }
            return finalize(action="error", reason="context_error")
        if context.budget_exceeded:
            result["status"] = "error"
            result["error"] = {
                "kind": "context_budget_exceeded",
                "message": "当前必需消息、原问和工具调用超过输入预算。",
            }
            return finalize(action="error", reason="context_budget_exceeded")
        visible_ids = list(context.visible_evidence_ids)
        visible_now = {
            chunk_id: eligible[chunk_id]
            for chunk_id in visible_ids
            if chunk_id in eligible
        }
        request_messages = list(copy.deepcopy(context.messages))
        request_record: dict[str, Any] = {
            "request_id": request_id,
            "attempt": result["counters"]["model_calls"],
            "created_at": _utc_now(),
            "messages": request_messages,
            "visible_evidence_ids": visible_ids,
            "tools": _tool_schemas(),
            "context": {
                key: value
                for key, value in context.to_dict().items()
                if key != "messages"
            },
            "estimated_usage": {
                "available": True,
                "input_tokens": context.input_tokens,
                "output_token_reserve": config.reserve_output_tokens,
                "total_token_upper_bound": (
                    context.input_tokens + config.reserve_output_tokens
                ),
                "method": "utf8_byte_estimate_v1",
            },
            "model": getattr(getattr(model, "config", None), "model", None),
            "status": "pending",
            "usage": {
                "available": False,
                "input_tokens": None,
                "output_tokens": None,
                "total_tokens": None,
            },
            "elapsed_ms": None,
            "raw_content": None,
            "error": None,
        }
        requests.append(request_record)
        call_started = time.perf_counter()
        try:
            raw_model_result = model_adapter.complete(
                request_messages,
                stage=f"PaperAgent:{result['counters']['model_calls']}",
                timeout_seconds=max(0.0, deadline - time.perf_counter()),
            )
            model_result = _model_result(raw_model_result)
        except Exception as error:
            model_result = ModelResult(
                stage="PaperAgent",
                ok=False,
                content=None,
                model="unknown",
                usage={},
                elapsed_ms=_elapsed_ms(call_started),
                error_kind="model_exception",
                error=str(error),
            )
        request_record["elapsed_ms"] = model_result.elapsed_ms
        request_record["usage"] = copy.deepcopy(dict(model_result.usage))
        request_record["model"] = model_result.model
        request_record["raw_content"] = copy.deepcopy(model_result.content)
        if time.perf_counter() >= deadline:
            request_record["status"] = "ok" if model_result.ok else "error"
            request_record["response"] = copy.deepcopy(model_result.content)
            if not model_result.ok:
                request_record["error"] = {
                    "kind": model_result.error_kind or "model_error",
                    "message": model_result.error or "模型调用失败",
                }
            persist_model_request(
                request_record,
                status=request_record["status"],
                response=model_result.content,
            )
            result["status"] = "error"
            result["error"] = {
                "kind": "time_limit",
                "message": "模型返回时已超过本轮时限，不进入终止动作处理。",
            }
            return finalize(action="error", reason="time_limit")
        if not model_result.ok:
            request_record["status"] = "error"
            request_record["error"] = {
                "kind": model_result.error_kind or "model_error",
                "message": model_result.error or "模型调用失败",
            }
            persist_model_request(
                request_record, status="error", response=model_result.content
            )
            consecutive_errors += 1
            if consecutive_errors >= config.max_consecutive_errors:
                result["status"] = "error"
                result["error"] = copy.deepcopy(request_record["error"])
                return finalize(action="error", reason="model_error")
            continue
        consecutive_errors = 0
        try:
            action = _validate_action(model_result.content or {})
        except AgentSchemaError as error:
            request_record["status"] = "schema_error"
            request_record["error"] = {
                "kind": error.kind,
                "message": error.message,
            }
            persist_model_request(
                request_record,
                status="error",
                response=model_result.content,
            )
            conversation.append(
                {
                    "role": "system",
                    "content": (
                        "上一模型动作未通过协议校验："
                        f"{error.kind}。"
                        "请只返回允许的论文工具动作或终止动作 JSON。"
                    ),
                }
            )
            consecutive_errors += 1
            if consecutive_errors >= config.max_consecutive_errors:
                result["status"] = "error"
                result["error"] = copy.deepcopy(request_record["error"])
                return finalize(action="error", reason="model_schema_error")
            continue
        request_record["status"] = "ok"
        persist_model_request(
            request_record,
            status="ok",
            response=model_result.content,
        )

        if action["action"] == "tool":
            for position, raw_call in enumerate(
                action["tool_calls"], start=1
            ):
                candidate_id = raw_call.get("id")
                if (
                    not isinstance(candidate_id, str)
                    or not candidate_id.strip()
                    or candidate_id in used_tool_ids
                ):
                    candidate_id = f"{request_id}:tool:{position}"
                    suffix = 1
                    while candidate_id in used_tool_ids:
                        candidate_id = (
                            f"{request_id}:tool:{position}:{suffix}"
                        )
                        suffix += 1
                raw_call["id"] = candidate_id
                used_tool_ids.add(candidate_id)
            loop_state.append_assistant_tool_calls(
                json.dumps(
                    action,
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
                action["tool_calls"],
            )
            for position, raw_call in enumerate(action["tool_calls"], start=1):
                tool_id = str(
                    raw_call.get("id")
                    or f"{request_id}:tool:{position}"
                )
                name = raw_call["name"]
                arguments = copy.deepcopy(raw_call["arguments"])
                record = {
                    "tool_call_id": tool_id,
                    "request_id": request_id,
                    "name": name,
                    "arguments": arguments,
                    "permitted": True,
                    "status": "pending",
                    "raw_result": None,
                    "original_result": None,
                    "visible_result": None,
                    "elapsed_ms": None,
                    "error": None,
                }
                tools.append(record)
                tool_started = time.perf_counter()
                outcome: dict[str, Any]

                if time.perf_counter() - started > config.max_turn_seconds:
                    record["permitted"] = False
                    result["counters"]["blocked_calls"] += 1
                    outcome = _unavailable_tool(
                        tool_id,
                        "time_limit",
                        "本轮时限已到，未执行该工具调用",
                    )
                    record["status"] = "blocked"
                    record["error"] = copy.deepcopy(outcome["error"])
                elif not PAPER_TOOL_REGISTRY.contains(name):
                    record["permitted"] = False
                    result["counters"]["blocked_calls"] += 1
                    outcome = _unavailable_tool(
                        tool_id, "tool_not_allowed", f"工具 {name} 不允许"
                    )
                    record["status"] = "blocked"
                    record["error"] = copy.deepcopy(outcome["error"])
                elif result["counters"]["tool_calls"] >= config.max_tool_calls:
                    record["permitted"] = False
                    result["counters"]["blocked_calls"] += 1
                    outcome = _unavailable_tool(
                        tool_id, "tool_budget_exhausted", "工具总调用预算已耗尽"
                    )
                    record["status"] = "blocked"
                    record["error"] = copy.deepcopy(outcome["error"])
                elif name == "search_papers":
                    if result["counters"]["search_calls"] >= config.max_searches:
                        record["permitted"] = False
                        result["counters"]["blocked_calls"] += 1
                        outcome = _unavailable_tool(
                            tool_id, "search_budget_exhausted", "主动检索预算已耗尽"
                        )
                        record["status"] = "blocked"
                        record["error"] = copy.deepcopy(outcome["error"])
                    else:
                        result["counters"]["search_calls"] += 1
                        result["counters"]["tool_calls"] += 1
                        query = arguments.get("query")
                        requested_k = arguments.get("top_k", config.final_top_k)
                        query_key = query.strip().casefold() if isinstance(query, str) else ""
                        if not query_key:
                            outcome = _unavailable_tool(
                                tool_id, "invalid_query", "query 不能为空"
                            )
                            record["status"] = "error"
                            record["error"] = copy.deepcopy(outcome["error"])
                        elif (
                            query_key in queries
                            and queries[query_key] == "ok"
                        ):
                            outcome = _unavailable_tool(
                                tool_id,
                                "duplicate_query",
                                "同一查询已执行，未产生新证据；请调整问题或停止",
                            )
                            record["status"] = "error"
                            record["error"] = copy.deepcopy(outcome["error"])
                        else:
                            try:
                                if (
                                    isinstance(requested_k, bool)
                                    or not isinstance(requested_k, int)
                                    or requested_k < 1
                                ):
                                    raise ValueError("top_k 必须是正整数")
                                actual_k = min(requested_k, config.final_top_k)
                                raw = retriever.search_papers(query, top_k=actual_k)
                                record["raw_result"] = copy.deepcopy(raw)
                                versions = _evidence_version(raw)
                                evidence = _normalized_search(
                                    raw, top_k=actual_k, version=versions
                                )
                                if ledger is None and versions:
                                    ledger = EvidenceLedger(
                                        str(versions["corpus_version"]),
                                        str(versions["chunking_version"]),
                                    )
                                queries[query_key] = "ok" if evidence else "empty"
                                record["visibility"] = "new_search"
                                for item in evidence:
                                    item["turn_id"] = turn_id
                                    item["source_turn_id"] = turn_id
                                    item["source_session_id"] = session_id
                                    if ledger is not None:
                                        ledger.add(
                                            item,
                                            source_turn=turn_id,
                                            tool_call_id=tool_id,
                                            source_kind="search",
                                        )
                                    if item["chunk_id"] in eligible:
                                        # 已在本轮可见时更新全文，不重复计数。
                                        existing = eligible[item["chunk_id"]]
                                        original_source = {
                                            key: existing.get(key)
                                            for key in (
                                                "turn_id",
                                                "source_turn_id",
                                                "source_session_id",
                                            )
                                        }
                                        existing.update(item)
                                        existing.update(
                                            {
                                                key: value
                                                for key, value in original_source.items()
                                                if value is not None
                                            }
                                        )
                                    else:
                                        eligible[item["chunk_id"]] = item
                                outcome = {
                                    "ok": True,
                                    "status": "ok",
                                    "result": _search_result_messages(query, evidence),
                                }
                                record["status"] = "ok"
                            except Exception as error:
                                queries[query_key] = "error"
                                outcome = _unavailable_tool(
                                    tool_id, "retrieval_error", str(error)
                                )
                                record["status"] = "error"
                                record["error"] = copy.deepcopy(outcome["error"])
                else:
                    result["counters"]["tool_calls"] += 1
                    result["counters"]["retrieve_calls"] += 1
                    chunk_id = arguments.get("chunk_id")
                    if not isinstance(chunk_id, str) or not chunk_id.strip():
                        outcome = _unavailable_tool(
                            tool_id, "invalid_chunk_id", "chunk_id 不能为空"
                        )
                        record["status"] = "error"
                        record["error"] = copy.deepcopy(outcome["error"])
                    elif chunk_id not in eligible and chunk_id not in directory:
                        outcome = _unavailable_tool(
                            tool_id,
                            "chunk_not_available",
                            "该块不在当前会话证据目录或本轮已可见证据中",
                        )
                        record["status"] = "error"
                        record["error"] = copy.deepcopy(outcome["error"])
                    else:
                        try:
                            recorded = eligible.get(chunk_id) or directory_sources.get(
                                chunk_id
                            )
                            if (
                                isinstance(recorded, Mapping)
                                and recorded.get("source_session_id") is not None
                                and recorded.get("source_session_id") != session_id
                            ):
                                raise ValueError("不得回查其他会话的证据")
                            if ledger is not None:
                                if not ledger.is_valid(chunk_id):
                                    raise ValueError("证据账本中该块不存在或已失活")
                                raw_lookup: Any = None

                                def load_requested(requested: str) -> dict[str, Any]:
                                    nonlocal raw_lookup
                                    raw_lookup = retriever.retrieve_chunk(requested)
                                    actual_version = _current_evidence_version(
                                        retriever, raw_lookup
                                    )
                                    if not actual_version:
                                        raise ValueError(
                                            "无法取得当前语料和分块版本"
                                        )
                                    return _normalized_lookup(
                                        raw_lookup,
                                        requested,
                                        actual_version=actual_version,
                                    )

                                current = ledger.lookup_for_model(
                                    chunk_id,
                                    load_requested,
                                )
                                record["raw_result"] = copy.deepcopy(raw_lookup)
                            else:
                                raw_lookup = retriever.retrieve_chunk(chunk_id)
                                record["raw_result"] = copy.deepcopy(raw_lookup)
                                actual_version = _current_evidence_version(
                                    retriever, raw_lookup
                                )
                                if not actual_version:
                                    raise ValueError("无法取得当前语料和分块版本")
                                current = _normalized_lookup(
                                    raw_lookup,
                                    chunk_id,
                                    actual_version=actual_version,
                                )
                            if (
                                recorded is not None
                                and not _same_evidence(recorded, current)
                            ):
                                raise ValueError("块正文、行号或归属与目录记录不一致")
                            current["turn_id"] = (
                                recorded.get("turn_id")
                                if isinstance(recorded, Mapping)
                                else turn_id
                            )
                            current["source_turn_id"] = (
                                recorded.get("source_turn_id")
                                or recorded.get("turn_id")
                                if isinstance(recorded, Mapping)
                                else turn_id
                            )
                            current["source_session_id"] = session_id
                            current["origin"] = "history_retrieval"
                            eligible[chunk_id] = current
                            record["visibility"] = "retrieved_history"
                            outcome = {
                                "ok": True,
                                "status": "ok",
                                "result": {
                                    "tool": "retrieve_chunk",
                                    "hit": _public_evidence(current),
                                    "notice": "正文已重新提供，通过最终来源核验后可以引用。",
                                },
                            }
                            record["status"] = "ok"
                        except Exception as error:
                            outcome = _unavailable_tool(
                                tool_id, "chunk_lookup_failed", str(error)
                            )
                            record["status"] = "error"
                            record["error"] = copy.deepcopy(outcome["error"])

                record["original_result"] = copy.deepcopy(outcome)
                record["visible_result"] = copy.deepcopy(outcome)
                record["elapsed_ms"] = _elapsed_ms(tool_started)
                persist_tool_call(
                    record,
                    request_sequence=int(request_record["attempt"]),
                )
                loop_state.append_tool_result(
                    tool_call_id=tool_id,
                    name=name,
                    content=json.dumps(
                        outcome,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                )
            continue

        action_name = action["action"]
        accepted: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        citations: list[dict[str, Any]] = []
        gaps = list(action["gaps"])
        if action_name == "answer":
            live_version = _current_evidence_version(retriever)
            accepted, rejected, citations, gaps = _check_final_claims(
                action,
                eligible=visible_now,
                retriever=retriever,
                actual_version=live_version,
            )
            if not accepted:
                action_name = "insufficient_evidence"
                gaps.append("没有可核验的论断，不能给出有证据的回答。")
            elif rejected or gaps:
                action_name = "partial_answer"
            answer = (
                "；".join(claim["text"] for claim in accepted)
                if rejected or gaps
                else action["answer"]
            )
        elif action_name == "insufficient_evidence":
            # 明确说明缺口时，已通过核验的论断仍可保留。
            live_version = _current_evidence_version(retriever)
            accepted, rejected, citations, gaps = _check_final_claims(
                action,
                eligible=visible_now,
                retriever=retriever,
                actual_version=live_version,
            )
            answer = action["answer"]
        else:
            answer = action["answer"]
            if action.get("claims"):
                live_version = _current_evidence_version(retriever)
                accepted, rejected, citations, gaps = _check_final_claims(
                    action,
                    eligible=visible_now,
                    retriever=retriever,
                    actual_version=live_version,
                )
                if not accepted:
                    action_name = "insufficient_evidence"
                    answer = (
                        "证据不足：该动作中提出的论文论断未通过引用核验，"
                        "无法据此确认。"
                    )
                    gaps.append("动作附带论断缺少可见且可回查的论文证据。")
                elif rejected:
                    action_name = "partial_answer"
                    answer = "；".join(
                        claim["text"] for claim in accepted
                    )
        result.update(
            {
                "answer": answer,
                "claims": accepted,
                "citations": citations,
                "rejected_claims": rejected,
                "gaps": list(dict.fromkeys(gaps)),
                "evidence": [dict(item) for item in eligible.values()],
            }
        )
        return finalize(action=action_name, reason=action_name)

    result["status"] = "error"
    return finalize(
        action="budget_exhausted",
        reason="model_budget_exhausted",
    )


def format_agent_result(result: Mapping[str, Any]) -> str:
    """把统一入口结果格式化为终端可读文本。"""
    lines = [
        f"动作：{result.get('action')}（{result.get('termination_reason')}）",
        f"回答：{result.get('answer', '')}",
    ]
    gaps = result.get("gaps") or []
    if gaps:
        lines.append("缺口：" + "；".join(str(item) for item in gaps))
    citations = result.get("citations") or []
    if citations:
        lines.append("证据：")
        for citation in citations:
            lines.append(
                f"- [{citation.get('chunk_id')}] {citation.get('title')} "
                f"{citation.get('section')} L{citation.get('line_start')}-"
                f"{citation.get('line_end')} ({citation.get('turn_id')})"
            )
    lines.append(f"追踪：{result.get('session_id')} / {result.get('turn_id')}")
    return "\n".join(lines)


def history_from_session_archive(
    archive: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """从 Agent 会话存档恢复已选计分轮次可见历史。"""
    history: list[dict[str, Any]] = []
    for turn in archive.get("turns", []) or []:
        if not isinstance(turn, Mapping):
            continue
        scoring_id = turn.get("scoring_attempt_id")
        attempts = turn.get("attempts", []) or []
        selected = next(
            (
                attempt
                for attempt in attempts
                if isinstance(attempt, Mapping)
                and attempt.get("attempt_id") == scoring_id
            ),
            None,
        )
        if selected is None or selected.get("status") != "ok":
            continue
        history.append(
            {
                "turn_id": turn.get("turn_id"),
                "session_id": archive.get("session_id"),
                "turn_position": len(history) + 1,
                "message": turn.get("message"),
                "answer": selected.get("answer", ""),
                "evidence": copy.deepcopy(selected.get("evidence", [])),
                "attempt_id": selected.get("attempt_id"),
            }
        )
    return history
