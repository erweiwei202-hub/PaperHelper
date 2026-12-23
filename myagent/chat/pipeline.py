"""单轮论文问答编排：NLU → Retrieve → Generate 与引用校验。"""

from __future__ import annotations

import copy
import inspect
import json
import os
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from myagent.llm.client import (
    ModelResult,
    OpenAICompatibleClient,
    load_model_config,
    unknown_usage,
)
from myagent.retrieval.base import DEFAULT_TOP_K
from myagent.common.safety import known_secrets, sanitize_value
from myagent.chat.session import (
    SessionInputError,
    SessionStore,
    new_session_id,
    normalize_session_id,
)
from myagent.chat.trace import TraceStore


ALLOWED_INTENTS = ("answer", "clarify", "out_of_scope")
_INTENT_ALIASES = {
    "answer": "answer",
    "qa": "answer",
    "paper_qa": "answer",
    "paper_question": "answer",
    "paper_query": "answer",
    "clarify": "clarify",
    "clarification": "clarify",
    "needs_clarification": "clarify",
    "need_clarification": "clarify",
    "out_of_scope": "out_of_scope",
    "out-of-scope": "out_of_scope",
    "out_of_domain": "out_of_scope",
    "not_paper_qa": "out_of_scope",
    "refuse": "out_of_scope",
    "refusal": "out_of_scope",
}

_NLU_SYSTEM_PROMPT = """你是论文问答系统的 NLU 阶段。只输出一个 JSON 对象，不要输出 Markdown 或解释。
JSON 必须包含字段：
- standalone_query：把当前问题和历史补全后的独立、完整问题。
- retrieval_query：用于英文论文库 BM25 检索的查询，补充相关英文术语。
- intent：只能是 "answer"、"clarify" 或 "out_of_scope"。
- entities：字符串数组，列出论文名、方法名、数据集等关键实体。
- response：仅当 intent 为 clarify 或 out_of_scope 时填写给用户的简短中文说明。
规则：
1. 论文问答的 standalone_query 要补全“它”等指代。
2. intent=answer 时 standalone_query 与 retrieval_query 都必须非空。
3. 缺少比较对象、条件等关键信息时用 clarify，并说明缺失条件。
4. 非论文问答请求用 out_of_scope，并说明只支持论文问答。
5. 不输出任何 API 密钥、认证头或与本任务无关的信息。"""

_GENERATE_SYSTEM_PROMPT = """你是基于本地论文证据回答问题的生成器。只输出一个 JSON 对象，不要输出 Markdown 或解释。
JSON 必须包含字段：
- answer：中文回答；如果证据不足，明确说明缺口。
- claims：逐项结论数组，每项包含 text 和 chunk_ids（只能使用本轮 evidence 中出现的 chunk_id）。
- insufficient_evidence：布尔值，证据不足时为 true。
规则：
1. 每条事实结论都必须引用本轮候选证据块 ID，不得编造 ID。
2. 不得引用本轮 evidence 之外的 ID。
3. 零命中或证据不能支持结论时，不足结论标为 insufficient_evidence=true 并说明缺口。
4. 不输出任何 API 密钥、认证头或与本任务无关的信息。"""


class ChatInputError(ValueError):
    """本地输入校验失败，尚未调用模型。"""


class _SchemaError(ValueError):
    def __init__(self, kind: str, message: str) -> None:
        self.kind = kind
        self.message = message
        super().__init__(message)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _model_name(model: Any) -> str:
    for attribute in ("model_name", "model"):
        value = getattr(model, attribute, None)
        if isinstance(value, str) and value.strip():
            return value
    config = getattr(model, "config", None)
    value = getattr(config, "model", None)
    if isinstance(value, str) and value.strip():
        return value
    return "unknown"


def _known_secrets(model: Any) -> tuple[str, ...]:
    config = getattr(model, "config", None)
    configured = getattr(config, "api_key", None)
    return known_secrets(
        configured if isinstance(configured, str) else ""
    )


def _normalize_history(
    history: Sequence[Mapping[str, Any]] | None,
) -> list[dict[str, str]]:
    if history is None:
        return []
    normalized: list[dict[str, str]] = []
    for position, item in enumerate(history, start=1):
        if not isinstance(item, Mapping):
            raise ChatInputError(f"历史第 {position} 条必须是对象")
        role = item.get("role")
        content = item.get("content")
        if role not in {"user", "assistant"}:
            raise ChatInputError(
                f"历史第 {position} 条 role 必须是 user 或 assistant"
            )
        if not isinstance(content, str) or not content.strip():
            raise ChatInputError(f"历史第 {position} 条 content 不能为空")
        normalized.append({"role": role, "content": content})
    return normalized


def _complete_model(
    model: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    stage: str,
) -> ModelResult:
    start = time.monotonic()
    try:
        method = getattr(model, "complete_json", None)
        if method is None:
            method = getattr(model, "complete", None)
        if method is None and callable(model):
            method = model
        if method is None:
            raise AttributeError(
                "模型对象必须提供 complete_json(messages, stage=...) 或可调用"
            )
        try:
            parameters = inspect.signature(method).parameters
            accepts_stage = "stage" in parameters or any(
                parameter.kind
                == inspect.Parameter.VAR_KEYWORD
                for parameter in parameters.values()
            )
        except (TypeError, ValueError):
            accepts_stage = True
        if accepts_stage:
            raw_result = method(list(messages), stage=stage)
        else:
            raw_result = method(list(messages))
    except Exception as error:
        elapsed_ms = round((time.monotonic() - start) * 1000, 3)
        return ModelResult(
            stage=stage,
            ok=False,
            content=None,
            model=_model_name(model),
            usage=unknown_usage(),
            elapsed_ms=max(0.0, elapsed_ms),
            error_kind=f"exception:{type(error).__name__}",
            error=f"模型调用失败（{stage}）：{error}",
        )
    if isinstance(raw_result, ModelResult):
        return raw_result
    elapsed_ms = round((time.monotonic() - start) * 1000, 3)
    if isinstance(raw_result, Mapping):
        return ModelResult(
            stage=stage,
            ok=True,
            content=dict(raw_result),
            model=_model_name(model),
            usage=unknown_usage(),
            elapsed_ms=max(0.0, elapsed_ms),
        )
    return ModelResult(
        stage=stage,
        ok=False,
        content=None,
        model=_model_name(model),
        usage=unknown_usage(),
        elapsed_ms=max(0.0, elapsed_ms),
        error_kind="response_format",
        error=f"模型响应格式异常（{stage}）：返回值必须是 JSON 对象",
    )


def _model_trace(
    stage: str,
    *,
    started_at: str,
    result: ModelResult,
    input_payload: Any,
    output_payload: Any = None,
) -> dict[str, Any]:
    trace = {
        "stage": stage,
        "status": "ok" if result.ok else "error",
        "started_at": started_at,
        "elapsed_ms": result.elapsed_ms,
        "model": result.model,
        "usage": copy.deepcopy(result.usage),
        "input": input_payload,
        "output": output_payload,
        "error": None,
    }
    if not result.ok:
        trace["error"] = {
            "kind": result.error_kind or "model_error",
            "message": result.error or f"{stage} 模型调用失败",
            "status_code": result.status_code,
        }
    return trace


def _skipped_trace(stage: str, reason: str) -> dict[str, Any]:
    return {
        "stage": stage,
        "status": "skipped",
        "skip_reason": reason,
        "started_at": None,
        "elapsed_ms": 0.0,
        "input": None,
        "output": None,
        "error": None,
    }


def _model_request_record(
    request_id: str,
    stage: str,
    result: ModelResult,
) -> dict[str, Any]:
    usage = (
        copy.deepcopy(dict(result.usage))
        if isinstance(result.usage, Mapping)
        else unknown_usage()
    )
    return {
        "request_id": request_id,
        "stage": stage,
        "model": result.model,
        "usage": usage,
        "usage_known": bool(usage.get("available")),
        "elapsed_ms": result.elapsed_ms,
        "status": "ok" if result.ok else "error",
        "status_code": result.status_code,
        "error": (
            None
            if result.ok
            else {
                "kind": result.error_kind or "model_error",
                "message": result.error or f"{stage} 模型调用失败",
            }
        ),
    }


def _tool_call_record(
    call_id: str,
    stage: str,
    tool: str,
    arguments: Mapping[str, Any],
    *,
    status: str,
    elapsed_ms: float,
    result_summary: Mapping[str, Any] | None = None,
    error: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "call_id": call_id,
        "stage": stage,
        "tool": tool,
        "arguments": copy.deepcopy(dict(arguments)),
        "status": status,
        "elapsed_ms": round(max(0.0, elapsed_ms), 3),
        "result_summary": (
            copy.deepcopy(dict(result_summary))
            if result_summary is not None
            else None
        ),
        "error": copy.deepcopy(dict(error)) if error is not None else None,
    }


def _validate_nlu(content: Mapping[str, Any] | None) -> dict[str, Any]:
    if content is None:
        raise _SchemaError("nlu_schema", "NLU 输出为空")
    for key in ("standalone_query", "retrieval_query", "intent", "entities"):
        if key not in content:
            raise _SchemaError("nlu_schema", f"NLU 缺少字段：{key}")
    standalone = content.get("standalone_query")
    retrieval = content.get("retrieval_query")
    raw_intent = content.get("intent")
    entities = content.get("entities")
    if not isinstance(standalone, str):
        raise _SchemaError("nlu_schema", "standalone_query 必须是字符串")
    if not isinstance(retrieval, str):
        raise _SchemaError("nlu_schema", "retrieval_query 必须是字符串")
    if not isinstance(raw_intent, str):
        raise _SchemaError("nlu_schema", "intent 必须是字符串")
    intent = _INTENT_ALIASES.get(raw_intent.strip().lower())
    if intent is None:
        raise _SchemaError(
            "nlu_schema",
            "intent 必须是 answer、clarify 或 out_of_scope",
        )
    if not isinstance(entities, list):
        raise _SchemaError("nlu_schema", "entities 必须是数组")
    for position, entity in enumerate(entities, start=1):
        if isinstance(entity, str):
            if not entity.strip():
                raise _SchemaError(
                    "nlu_schema", f"entities 第 {position} 项不能为空"
                )
        elif isinstance(entity, Mapping):
            if not any(
                isinstance(entity.get(key), str) and entity[key].strip()
                for key in ("value", "text", "name")
            ):
                raise _SchemaError(
                    "nlu_schema",
                    f"entities 第 {position} 项缺少非空 value/text/name",
                )
        else:
            raise _SchemaError(
                "nlu_schema",
                f"entities 第 {position} 项必须是字符串或对象",
            )
    if intent == "answer":
        if not standalone.strip():
            raise _SchemaError(
                "nlu_schema", "论文问答必须提供非空 standalone_query"
            )
        if not retrieval.strip():
            raise _SchemaError(
                "nlu_schema", "论文问答必须提供非空 retrieval_query"
            )
    response: str | None = None
    response_keys = (
        ("response",)
        if intent == "answer"
        else (
            "response",
            "message",
            "clarification",
            "clarification_question",
            "scope_message",
        )
    )
    for response_key in response_keys:
        if response_key not in content or content[response_key] is None:
            continue
        raw_response = content[response_key]
        if not isinstance(raw_response, str):
            raise _SchemaError("nlu_schema", f"{response_key} 必须是字符串")
        if raw_response.strip():
            response = raw_response.strip()
            break
    normalized: dict[str, Any] = {
        "standalone_query": standalone.strip(),
        "retrieval_query": retrieval.strip(),
        "intent": intent,
        "entities": [
            entity.strip() if isinstance(entity, str) else copy.deepcopy(entity)
            for entity in entities
        ],
    }
    if response:
        normalized["response"] = response
    return normalized


def _nlu_messages(
    message: str, history: Sequence[Mapping[str, str]]
) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": _NLU_SYSTEM_PROMPT}]
    messages.extend(dict(item) for item in history)
    messages.append({"role": "user", "content": message})
    return messages


def _generate_messages(
    question: str,
    nlu: Mapping[str, Any],
    evidence: Sequence[Mapping[str, Any]],
) -> list[dict[str, str]]:
    payload = {
        "question": question,
        "nlu": dict(nlu),
        "evidence": [dict(item) for item in evidence],
    }
    return [
        {"role": "system", "content": _GENERATE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": json.dumps(payload, ensure_ascii=False),
        },
    ]


def _normalize_evidence(
    raw_result: Any, *, top_k: int
) -> list[dict[str, Any]]:
    if isinstance(raw_result, Mapping):
        raw_hits = raw_result.get("hits")
    else:
        raw_hits = raw_result
    if not isinstance(raw_hits, list):
        raise ValueError("search_papers 必须返回 hits 列表")
    ordered_raw: list[tuple[int, int, Any]] = []
    for position, raw_hit in enumerate(raw_hits, start=1):
        raw_rank = (
            raw_hit.get("rank", position)
            if isinstance(raw_hit, Mapping)
            else position
        )
        sort_rank = (
            raw_rank
            if isinstance(raw_rank, int)
            and not isinstance(raw_rank, bool)
            and raw_rank >= 1
            else position
        )
        ordered_raw.append((sort_rank, position, raw_hit))
    ordered_raw.sort(key=lambda item: (item[0], item[1]))
    normalized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for _, position, raw_hit in ordered_raw[:top_k]:
        if not isinstance(raw_hit, Mapping):
            raise ValueError(f"第 {position} 条候选证据必须是对象")
        required = (
            "chunk_id",
            "paper_id",
            "title",
            "section",
            "line_start",
            "line_end",
            "text",
            "score",
        )
        missing = [field for field in required if field not in raw_hit]
        if missing:
            raise ValueError(
                f"第 {position} 条候选证据缺少字段：{', '.join(missing)}"
            )
        rank = raw_hit.get("rank", position)
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
            raise ValueError(f"第 {position} 条候选证据 rank 非法")
        score = raw_hit["score"]
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError(f"第 {position} 条候选证据 score 非法")
        chunk_id = raw_hit["chunk_id"]
        paper_id = raw_hit["paper_id"]
        title = raw_hit["title"]
        section = raw_hit["section"]
        text = raw_hit["text"]
        if not all(
            isinstance(value, str)
            for value in (chunk_id, paper_id, title, section, text)
        ):
            raise ValueError(
                f"第 {position} 条候选证据的文本字段必须是字符串"
            )
        if not chunk_id.strip() or not paper_id.strip() or not text.strip():
            raise ValueError(
                f"第 {position} 条候选证据缺少 chunk_id、paper_id 或正文"
            )
        line_start = raw_hit["line_start"]
        line_end = raw_hit["line_end"]
        if (
            isinstance(line_start, bool)
            or not isinstance(line_start, int)
            or isinstance(line_end, bool)
            or not isinstance(line_end, int)
            or line_start < 1
            or line_end < line_start
        ):
            raise ValueError(f"第 {position} 条候选证据行号非法")
        if chunk_id in seen_ids:
            raise ValueError(f"候选证据 chunk_id 重复：{chunk_id}")
        seen_ids.add(chunk_id)
        normalized.append(
            {
                "rank": rank,
                "score": float(score),
                "chunk_id": chunk_id,
                "paper_id": paper_id,
                "title": title,
                "section": section,
                "line_start": line_start,
                "line_end": line_end,
                "text": text,
                "source_path": str(raw_hit.get("source_path", "")),
            }
        )
    normalized.sort(key=lambda hit: hit["rank"])
    ranks = [hit["rank"] for hit in normalized]
    if len(set(ranks)) != len(ranks):
        raise ValueError("候选证据 rank 不能重复")
    return normalized


def _compact_candidate(item: Any) -> dict[str, Any]:
    """压缩候选元数据，保留回查与排序来源，不重复存储完整正文。"""
    if not isinstance(item, Mapping):
        return {}
    keep = (
        "rank",
        "original_rank",
        "reranked_rank",
        "score",
        "retrieval_score",
        "rerank_score",
        "chunk_id",
        "paper_id",
        "title",
        "section",
        "line_start",
        "line_end",
        "source_path",
        "text_sha256",
        "text_chars",
        "snippet",
        "source_ranks",
        "ranks",
        "fusion_score",
        "channel_ranks",
        "channel_raw_scores",
    )
    compact = {
        key: copy.deepcopy(item[key])
        for key in keep
        if key in item
    }
    if "snippet" not in compact and isinstance(item.get("text"), str):
        text = str(item["text"])
        compact["snippet"] = text[:320] + ("…" if len(text) > 320 else "")
    return compact


def _fallback_candidate_changes(
    candidates: Sequence[Mapping[str, Any]],
    evidence: Sequence[Mapping[str, Any]],
    *,
    top_k: int,
) -> dict[str, Any]:
    candidate_ids = [str(item["chunk_id"]) for item in candidates]
    evidence_ids = [str(item["chunk_id"]) for item in evidence]
    evidence_set = set(evidence_ids)
    return {
        "candidate_depth": None,
        "candidate_count": len(candidates),
        "final_depth": top_k,
        "final_count": len(evidence),
        "candidate_set_preserved": True,
        "before_top_k": candidate_ids[:top_k],
        "after_top_k": evidence_ids,
        "entered_top_k": [],
        "left_top_k": [],
        "rank_changes": [],
        "truncated_candidate_ids": [
            chunk_id
            for chunk_id in candidate_ids
            if chunk_id not in evidence_set
        ],
    }


def _build_retrieval_summary(
    raw_retrieval: Any,
    evidence: Sequence[Mapping[str, Any]],
    *,
    query: str,
    top_k: int,
) -> dict[str, Any]:
    raw = (
        dict(raw_retrieval)
        if isinstance(raw_retrieval, Mapping)
        else {}
    )
    raw_candidates = raw.get("candidates")
    if isinstance(raw_candidates, list):
        candidates = [
            _compact_candidate(item) for item in raw_candidates
        ]
        candidates = [item for item in candidates if item]
    else:
        candidates = [_compact_candidate(item) for item in evidence]
    raw_reranked = raw.get("reranked_candidates")
    reranked = (
        [
            _compact_candidate(item)
            for item in raw_reranked
            if isinstance(item, Mapping)
        ]
        if isinstance(raw_reranked, list)
        else []
    )
    raw_changes = raw.get("candidate_changes")
    if isinstance(raw_changes, Mapping):
        candidate_changes = copy.deepcopy(dict(raw_changes))
    else:
        candidate_changes = _fallback_candidate_changes(
            candidates, evidence, top_k=top_k
        )
    resources = (
        copy.deepcopy(dict(raw["resource_identity"]))
        if isinstance(raw.get("resource_identity"), Mapping)
        else {}
    )
    for key in (
        "index_fingerprint_sha256",
        "corpus_fingerprint_sha256",
        "config_sha256",
    ):
        if raw.get(key) is not None and key not in resources:
            resources[key] = copy.deepcopy(raw[key])
    strategy = raw.get("strategy")
    label = raw.get("strategy_label") or strategy
    return {
        "strategy": strategy,
        "strategy_label": label,
        "strategy_description": raw.get("strategy_description"),
        "strategy_components": copy.deepcopy(
            raw.get("strategy_components")
        ),
        "effective_query": raw.get("effective_query") or query,
        "query_source": "nlu.retrieval_query",
        "candidate_depth": raw.get("candidate_depth"),
        "final_depth": raw.get("final_depth", top_k),
        "candidate_count": len(candidates),
        "status": raw.get("status"),
        "candidates": candidates,
        "reranked_candidates": reranked,
        "candidate_changes": candidate_changes,
        "rerank": copy.deepcopy(raw.get("rerank")),
        "channel_status": copy.deepcopy(raw.get("channel_status")),
        "resource_identity": resources,
        "timings_ms": copy.deepcopy(raw.get("timings_ms")),
        "final_chunk_ids": [
            str(item["chunk_id"]) for item in evidence
        ],
    }


def _format_candidate_change_line(retrieval: Mapping[str, Any]) -> str | None:
    changes = retrieval.get("candidate_changes")
    if not isinstance(changes, Mapping):
        return None
    candidate_count = changes.get("candidate_count")
    final_count = changes.get("final_count")
    rerank = retrieval.get("rerank")
    rerank_enabled = (
        isinstance(rerank, Mapping)
        and bool(rerank.get("enabled"))
        and rerank.get("status") not in {"not_enabled", "not_applicable"}
    )
    parts = [f"基础候选 {candidate_count}"]
    if rerank_enabled:
        preserved = changes.get("candidate_set_preserved")
        preserved_text = "候选集保持一致" if preserved else "候选集改变"
        parts.append(f"重排 {candidate_count}（{preserved_text}）")
    else:
        parts.append("未重排")
    parts.append(f"最终 {final_count}")
    summary = " → ".join(parts)
    entered = changes.get("entered_top_k")
    left = changes.get("left_top_k")
    if isinstance(entered, list) and entered:
        details = []
        for item in entered[:5]:
            if not isinstance(item, Mapping):
                continue
            details.append(
                f"{item.get('chunk_id')}@"
                f"{item.get('candidate_rank')}→{item.get('final_rank')}"
            )
        if len(entered) > 5:
            details.append(f"等 {len(entered)} 个")
        summary += "；进入前5：" + "、".join(details)
    if isinstance(left, list) and left:
        details = []
        for item in left[:5]:
            if not isinstance(item, Mapping):
                continue
            details.append(
                f"{item.get('chunk_id')}@"
                f"{item.get('candidate_rank')}"
            )
        if len(left) > 5:
            details.append(f"等 {len(left)} 个")
        summary += "；离开前5：" + "、".join(details)
    return summary


def _citation_from_lookup(
    chunk_id: str, lookup: Any
) -> dict[str, Any]:
    if not isinstance(lookup, Mapping):
        raise ValueError(f"引用回查结果必须是对象：{chunk_id}")
    chunk = lookup.get("chunk")
    paper = lookup.get("paper")
    chunk_data: Mapping[str, Any] = (
        chunk if isinstance(chunk, Mapping) else lookup
    )
    paper_data: Mapping[str, Any] = (
        paper if isinstance(paper, Mapping) else {}
    )
    resolved_paper_id = chunk_data.get("paper_id", paper_data.get("paper_id"))
    resolved_title = chunk_data.get(
        "title", paper_data.get("title", "")
    )
    resolved_section = chunk_data.get("section")
    resolved_line_start = chunk_data.get("line_start")
    resolved_line_end = chunk_data.get("line_end")
    if not isinstance(resolved_paper_id, str) or not resolved_paper_id.strip():
        raise ValueError(f"引用回查缺少 paper_id：{chunk_id}")
    if not isinstance(resolved_section, str) or not resolved_section.strip():
        raise ValueError(f"引用回查缺少 section：{chunk_id}")
    if not isinstance(resolved_title, str):
        resolved_title = str(resolved_title)
    if (
        isinstance(resolved_line_start, bool)
        or not isinstance(resolved_line_start, int)
        or isinstance(resolved_line_end, bool)
        or not isinstance(resolved_line_end, int)
        or resolved_line_start < 1
        or resolved_line_end < resolved_line_start
    ):
        raise ValueError(f"引用回查行号非法：{chunk_id}")
    citation: dict[str, Any] = {
        "chunk_id": chunk_id,
        "paper_id": resolved_paper_id,
        "title": resolved_title,
        "section": resolved_section,
        "line_start": resolved_line_start,
        "line_end": resolved_line_end,
        "source_path": str(lookup.get("source_path", "")),
    }
    source_lines = lookup.get("source_lines")
    if isinstance(source_lines, list):
        citation["source_lines"] = copy.deepcopy(source_lines)
    return citation


def _validate_generate_schema(
    content: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if content is None:
        raise _SchemaError("generate_schema", "Generate 输出为空")
    if "answer" not in content:
        raise _SchemaError("generate_schema", "Generate 缺少字段：answer")
    answer = content.get("answer")
    if "claims" in content:
        claims = content.get("claims")
    elif "citations" in content:
        raw_citations = content.get("citations")
        if not isinstance(raw_citations, list):
            raise _SchemaError("generate_schema", "citations 必须是数组")
        claims = []
        for item in raw_citations:
            if not isinstance(item, Mapping):
                raise _SchemaError(
                    "generate_schema", "citations 数组项必须是对象"
                )
            claim_text = item.get(
                "text",
                item.get(
                    "claim",
                    item.get("statement", item.get("conclusion")),
                ),
            )
            if "chunk_ids" in item:
                ids = item.get("chunk_ids")
            elif "chunk_id" in item:
                ids = [item.get("chunk_id")]
            elif "citations" in item:
                raw_ids = item.get("citations")
                if isinstance(raw_ids, str):
                    ids = [raw_ids]
                elif isinstance(raw_ids, list):
                    ids = [
                        (
                            sub.get("chunk_id")
                            if isinstance(sub, Mapping)
                            else sub
                        )
                        for sub in raw_ids
                    ]
                else:
                    ids = raw_ids
            else:
                ids = []
            claims.append({"text": claim_text, "chunk_ids": ids})
    else:
        raise _SchemaError("generate_schema", "Generate 缺少字段：claims")
    insufficient = (
        content.get("insufficient_evidence")
        if "insufficient_evidence" in content
        else content.get("insufficient")
    )
    if "insufficient_evidence" not in content and "insufficient" not in content:
        raise _SchemaError(
            "generate_schema", "Generate 缺少字段：insufficient_evidence"
        )
    if not isinstance(answer, str) or not answer.strip():
        raise _SchemaError("generate_schema", "answer 必须是非空字符串")
    if not isinstance(claims, list):
        raise _SchemaError("generate_schema", "claims 必须是数组")
    if not isinstance(insufficient, bool):
        raise _SchemaError(
            "generate_schema", "insufficient_evidence 必须是布尔值"
        )
    normalized_claims: list[dict[str, Any]] = []
    for position, claim in enumerate(claims, start=1):
        if not isinstance(claim, Mapping):
            raise _SchemaError(
                "generate_schema", f"claims 第 {position} 项必须是对象"
            )
        text = claim.get(
            "text",
            claim.get(
                "claim", claim.get("statement", claim.get("conclusion"))
            ),
        )
        if not isinstance(text, str) or not text.strip():
            raise _SchemaError(
                "generate_schema",
                f"claims 第 {position} 项 text 必须是非空字符串",
            )
        if "chunk_ids" in claim:
            raw_ids = claim.get("chunk_ids")
        elif "chunk_id" in claim:
            raw_ids = [claim.get("chunk_id")]
        elif "citations" in claim:
            raw_ids = claim.get("citations")
        else:
            raw_ids = []
        if raw_ids is None:
            raw_ids = []
        if isinstance(raw_ids, str):
            raw_ids = [raw_ids]
        if isinstance(raw_ids, list):
            raw_ids = [
                (
                    item.get("chunk_id")
                    if isinstance(item, Mapping)
                    else item
                )
                for item in raw_ids
            ]
        if not isinstance(raw_ids, list):
            raise _SchemaError(
                "generate_schema",
                f"claims 第 {position} 项 chunk_ids 必须是数组",
            )
        chunk_ids: list[str] = []
        for chunk_id in raw_ids:
            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise _SchemaError(
                    "generate_schema",
                    f"claims 第 {position} 项含非法 chunk_id",
                )
            if chunk_id.strip() not in chunk_ids:
                chunk_ids.append(chunk_id.strip())
        normalized_claims.append(
            {"text": text.strip(), "chunk_ids": chunk_ids}
        )
    return {
        "answer": answer.strip(),
        "claims": normalized_claims,
        "insufficient_evidence": insufficient,
    }


def _validate_citations(
    claims: Sequence[Mapping[str, Any]],
    evidence: Sequence[Mapping[str, Any]],
    retriever: Any,
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    turn_id: str = "",
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any] | None,
]:
    candidates = {hit["chunk_id"]: hit for hit in evidence}
    resolved: dict[str, dict[str, Any]] = {}
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    lookup_error: dict[str, Any] | None = None

    for position, claim in enumerate(claims, start=1):
        chunk_ids = list(claim["chunk_ids"])
        if not chunk_ids:
            rejected.append(
                {
                    "claim_index": position,
                    "text": claim["text"],
                    "chunk_ids": [],
                    "reason": "missing_citation",
                    "message": "结论缺少引用块 ID，已拒绝",
                }
            )
            continue
        outside = [
            chunk_id for chunk_id in chunk_ids if chunk_id not in candidates
        ]
        if outside:
            rejected.append(
                {
                    "claim_index": position,
                    "text": claim["text"],
                    "chunk_ids": chunk_ids,
                    "invalid_chunk_ids": outside,
                    "reason": "outside_turn_candidates",
                    "message": "引用块 ID 不在本轮候选证据中，已拒绝",
                }
            )
            continue
        claim_citations: list[dict[str, Any]] = []
        for chunk_id in chunk_ids:
            if chunk_id not in resolved:
                lookup_start = time.monotonic()
                try:
                    lookup = retriever.retrieve_chunk(chunk_id)
                    citation = _citation_from_lookup(chunk_id, lookup)
                except Exception as error:
                    lookup_elapsed_ms = (
                        time.monotonic() - lookup_start
                    ) * 1000
                    error_text = str(error)
                    invalid_id = isinstance(error, ValueError) and (
                        "未找到块 ID" in error_text
                        or "块 ID" in error_text
                    )
                    error_kind = (
                        "invalid_chunk_id"
                        if invalid_id
                        else "citation_lookup_error"
                    )
                    error_message = (
                        f"引用回查失败（chunk_id={chunk_id}）：{error}"
                    )
                    if tool_calls is not None:
                        tool_calls.append(
                            _tool_call_record(
                                f"{turn_id}:tool:{len(tool_calls) + 1}",
                                "Generate",
                                "retrieve_chunk",
                                {"chunk_id": chunk_id},
                                status="error",
                                elapsed_ms=lookup_elapsed_ms,
                                result_summary=None,
                                error={
                                    "kind": error_kind,
                                    "message": error_message,
                                },
                            )
                        )
                    lookup_error = {
                        "stage": "Generate",
                        "substage": "citation_validation",
                        "kind": error_kind,
                        "chunk_id": chunk_id,
                        "message": error_message,
                    }
                    break
                if tool_calls is not None:
                    tool_calls.append(
                        _tool_call_record(
                            f"{turn_id}:tool:{len(tool_calls) + 1}",
                            "Generate",
                            "retrieve_chunk",
                            {"chunk_id": chunk_id},
                            status="ok",
                            elapsed_ms=(time.monotonic() - lookup_start) * 1000,
                            result_summary={
                                "chunk_id": citation["chunk_id"],
                                "paper_id": citation["paper_id"],
                                "title": citation["title"],
                                "section": citation["section"],
                                "line_start": citation["line_start"],
                                "line_end": citation["line_end"],
                            },
                        )
                    )
                resolved[chunk_id] = citation
            claim_citations.append(copy.deepcopy(resolved[chunk_id]))
        if lookup_error is not None:
            break
        accepted.append(
            {
                "text": claim["text"],
                "chunk_ids": chunk_ids,
                "citations": claim_citations,
            }
        )
    citations = [copy.deepcopy(item) for item in resolved.values()]
    return accepted, rejected, citations, lookup_error


def _clarify_or_scope_response(nlu: Mapping[str, Any]) -> str:
    provided = nlu.get("response")
    if isinstance(provided, str) and provided.strip():
        return provided.strip()
    if nlu["intent"] == "clarify":
        return (
            "需要更多信息才能检索：请补充具体论文、方法、比较对象、"
            "数据集或评价指标等缺失条件。"
        )
    return (
        "当前只支持本地论文库问答：请询问论文中的方法、实验、结论"
        "或论文间比较。"
    )


def run_chat_turn(
    message: str,
    *,
    model: Any = None,
    retriever: Any = None,
    history: Sequence[Mapping[str, Any]] | None = None,
    session_id: str | None = None,
    session_store: SessionStore | None = None,
    session_dir: Path | str | None = None,
    trace_store: TraceStore | None = None,
    trace_dir: Path | str | None = None,
    top_k: int = DEFAULT_TOP_K,
    turn_id: str | None = None,
) -> dict[str, Any]:
    """执行一轮 NLU → Retrieve → Generate；模型和检索器均可在入口注入。"""
    if (
        session_store is not None
        or session_dir is not None
        or trace_store is not None
        or trace_dir is not None
    ):
        return chat(
            message,
            model=model,
            retriever=retriever,
            history=history,
            session_id=session_id,
            session_store=session_store,
            session_dir=session_dir,
            trace_store=trace_store,
            trace_dir=trace_dir,
            top_k=top_k,
            turn_id=turn_id,
        )
    if not isinstance(message, str):
        raise ChatInputError("消息必须是字符串")
    if not message.strip():
        raise ChatInputError("消息不能为空，请输入论文相关问题。")
    cleaned_message = message
    history_items = _normalize_history(history)
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ChatInputError("top_k 必须是大于 0 的整数")
    if top_k > DEFAULT_TOP_K:
        top_k = DEFAULT_TOP_K

    if model is None:
        model = OpenAICompatibleClient(load_model_config())
    if retriever is None:
        from myagent.retrieval_strategy import StrategyRetriever

        retriever = StrategyRetriever()

    secrets = _known_secrets(model)
    turn_id = turn_id or f"turn-{uuid.uuid4().hex}"
    created_at = _utc_now()
    turn_start = time.monotonic()
    trace: list[dict[str, Any]] = []
    model_requests: list[dict[str, Any]] = []
    tool_calls: list[dict[str, Any]] = []
    result: dict[str, Any] = {
        "turn_id": turn_id,
        "session_id": session_id,
        "created_at": created_at,
        "completed_at": None,
        "elapsed_ms": None,
        "status": "ok",
        "action": "answer",
        "message": cleaned_message,
        "nlu": None,
        "retrieval": None,
        "evidence": [],
        "answer": "",
        "claims": [],
        "citations": [],
        "rejected_claims": [],
        "insufficient_evidence": False,
        "trace": trace,
        "model_requests": model_requests,
        "tool_calls": tool_calls,
        "error": None,
    }

    def finish() -> dict[str, Any]:
        if result["completed_at"] is None:
            result["completed_at"] = _utc_now()
            result["elapsed_ms"] = round(
                max(0.0, (time.monotonic() - turn_start) * 1000), 3
            )
        for stage_trace in result["trace"]:
            stage_trace.setdefault("turn_id", turn_id)
            stage_trace.setdefault("session_id", session_id)
        return sanitize_value(result, secrets)

    nlu_started_at = _utc_now()
    nlu_messages = _nlu_messages(cleaned_message, history_items)
    nlu_model = _complete_model(model, nlu_messages, stage="NLU")
    nlu_request_id = f"{turn_id}:model:{len(model_requests) + 1}"
    model_requests.append(
        _model_request_record(nlu_request_id, "NLU", nlu_model)
    )
    nlu_input = {
        "message": cleaned_message,
        "history": copy.deepcopy(history_items),
    }
    nlu_trace = _model_trace(
        "NLU",
        started_at=nlu_started_at,
        result=nlu_model,
        input_payload=nlu_input,
    )
    nlu_trace["model_request_id"] = nlu_request_id
    if not nlu_model.ok:
        trace.append(nlu_trace)
        trace.append(_skipped_trace("Retrieve", "NLU 失败"))
        trace.append(_skipped_trace("Generate", "NLU 失败"))
        result["status"] = "error"
        result["action"] = "error"
        result["error"] = {
            "stage": "NLU",
            "kind": nlu_model.error_kind or "model_error",
            "message": nlu_model.error or "NLU 模型调用失败",
        }
        if nlu_model.status_code is not None:
            result["error"]["status_code"] = nlu_model.status_code
        return finish()
    try:
        nlu = _validate_nlu(nlu_model.content)
    except _SchemaError as error:
        nlu_trace["status"] = "error"
        nlu_trace["error"] = {"kind": error.kind, "message": error.message}
        trace.append(nlu_trace)
        trace.append(_skipped_trace("Retrieve", "NLU 校验失败"))
        trace.append(_skipped_trace("Generate", "NLU 校验失败"))
        result["status"] = "error"
        result["action"] = "error"
        result["error"] = {
            "stage": "NLU",
            "kind": error.kind,
            "message": error.message,
        }
        return finish()
    nlu_trace["output"] = copy.deepcopy(nlu)
    trace.append(nlu_trace)
    result["nlu"] = nlu

    if nlu["intent"] in {"clarify", "out_of_scope"}:
        response = _clarify_or_scope_response(nlu)
        reason = (
            "NLU 判定需要澄清"
            if nlu["intent"] == "clarify"
            else "NLU 判定超出论文问答范围"
        )
        trace.append(_skipped_trace("Retrieve", reason))
        trace.append(_skipped_trace("Generate", reason))
        result["action"] = nlu["intent"]
        result["answer"] = response
        return finish()

    retrieve_started_at = _utc_now()
    retrieve_start = time.monotonic()
    retrieve_input = {
        "tool": "search_papers",
        "query": nlu["retrieval_query"],
        "effective_query": nlu["retrieval_query"],
        "top_k": top_k,
        "strategy": getattr(retriever, "strategy", None),
    }
    retrieve_trace: dict[str, Any] = {
        "stage": "Retrieve",
        "status": "ok",
        "started_at": retrieve_started_at,
        "elapsed_ms": 0.0,
        "input": retrieve_input,
        "output": None,
        "error": None,
    }
    retrieve_call_id = f"{turn_id}:tool:{len(tool_calls) + 1}"
    retrieve_trace["tool_call_id"] = retrieve_call_id
    try:
        raw_retrieval = retriever.search_papers(
            nlu["retrieval_query"], top_k=top_k
        )
        evidence = _normalize_evidence(raw_retrieval, top_k=top_k)
        retrieval_summary = _build_retrieval_summary(
            raw_retrieval,
            evidence,
            query=nlu["retrieval_query"],
            top_k=top_k,
        )
    except Exception as error:
        retrieve_elapsed_ms = (time.monotonic() - retrieve_start) * 1000
        retrieve_trace["status"] = "error"
        retrieve_trace["elapsed_ms"] = round(retrieve_elapsed_ms, 3)
        message_text = f"检索失败（Retrieve）：{error}"
        retrieve_trace["error"] = {
            "kind": "retrieval_error",
            "message": message_text,
        }
        tool_calls.append(
            _tool_call_record(
                retrieve_call_id,
                "Retrieve",
                "search_papers",
                {
                    "query": nlu["retrieval_query"],
                    "top_k": top_k,
                },
                status="error",
                elapsed_ms=retrieve_elapsed_ms,
                result_summary={"hit_count": 0},
                error={
                    "kind": "retrieval_error",
                    "message": message_text,
                },
            )
        )
        trace.append(retrieve_trace)
        trace.append(_skipped_trace("Generate", "Retrieve 失败"))
        result["status"] = "error"
        result["action"] = "error"
        result["error"] = {
            "stage": "Retrieve",
            "kind": "retrieval_error",
            "message": message_text,
        }
        return finish()
    retrieve_elapsed_ms = (time.monotonic() - retrieve_start) * 1000
    retrieve_trace["elapsed_ms"] = round(retrieve_elapsed_ms, 3)
    change_line = _format_candidate_change_line(retrieval_summary)
    retrieve_trace["output"] = {
        "hit_count": len(evidence),
        "hits": copy.deepcopy(evidence),
        "strategy": retrieval_summary.get("strategy"),
        "strategy_label": retrieval_summary.get("strategy_label"),
        "effective_query": retrieval_summary.get("effective_query"),
        "query_source": retrieval_summary.get("query_source"),
        "candidate_count": retrieval_summary.get("candidate_count"),
        "candidate_changes": copy.deepcopy(
            retrieval_summary.get("candidate_changes")
        ),
        "rerank": copy.deepcopy(retrieval_summary.get("rerank")),
        "candidate_change_summary": change_line,
        "retrieval": copy.deepcopy(retrieval_summary),
    }
    tool_calls.append(
        _tool_call_record(
            retrieve_call_id,
            "Retrieve",
            "search_papers",
            {
                "query": nlu["retrieval_query"],
                "top_k": top_k,
            },
            status="ok",
            elapsed_ms=retrieve_elapsed_ms,
            result_summary={
                "hit_count": len(evidence),
                "chunk_ids": [hit["chunk_id"] for hit in evidence],
                "top_score": evidence[0]["score"] if evidence else None,
                "strategy": retrieval_summary.get("strategy"),
                "effective_query": retrieval_summary.get(
                    "effective_query"
                ),
                "candidate_count": retrieval_summary.get(
                    "candidate_count"
                ),
                "candidate_change_summary": change_line,
            },
        )
    )
    trace.append(retrieve_trace)
    result["retrieval"] = retrieval_summary
    result["evidence"] = evidence

    generate_started_at = _utc_now()
    generate_evidence = copy.deepcopy(evidence)
    generate_messages = _generate_messages(
        cleaned_message, nlu, generate_evidence
    )
    generate_model = _complete_model(
        model, generate_messages, stage="Generate"
    )
    generate_request_id = f"{turn_id}:model:{len(model_requests) + 1}"
    model_requests.append(
        _model_request_record(generate_request_id, "Generate", generate_model)
    )
    generate_input = {
        "question": cleaned_message,
        "nlu": copy.deepcopy(nlu),
        "evidence": copy.deepcopy(generate_evidence),
    }
    generate_trace = _model_trace(
        "Generate",
        started_at=generate_started_at,
        result=generate_model,
        input_payload=generate_input,
    )
    generate_trace["model_request_id"] = generate_request_id
    if not generate_model.ok:
        trace.append(generate_trace)
        result["status"] = "error"
        result["action"] = "error"
        result["error"] = {
            "stage": "Generate",
            "kind": generate_model.error_kind or "model_error",
            "message": generate_model.error or "Generate 模型调用失败",
        }
        if generate_model.status_code is not None:
            result["error"]["status_code"] = generate_model.status_code
        return finish()
    try:
        generated = _validate_generate_schema(generate_model.content)
    except _SchemaError as error:
        generate_trace["status"] = "error"
        generate_trace["error"] = {"kind": error.kind, "message": error.message}
        trace.append(generate_trace)
        result["status"] = "error"
        result["action"] = "error"
        result["error"] = {
            "stage": "Generate",
            "kind": error.kind,
            "message": error.message,
        }
        return finish()

    tool_count_before_citations = len(tool_calls)
    accepted_claims, rejected_claims, citations, lookup_error = (
        _validate_citations(
            generated["claims"],
            generate_evidence,
            retriever,
            tool_calls=tool_calls,
            turn_id=turn_id,
        )
    )
    generate_trace["tool_call_ids"] = [
        call["call_id"]
        for call in tool_calls[tool_count_before_citations:]
    ]
    citation_validation: dict[str, Any] = {
        "status": "ok" if lookup_error is None else "error",
        "candidate_count": len(generate_evidence),
        "candidate_chunk_ids": [
            hit["chunk_id"] for hit in generate_evidence
        ],
        "accepted_claim_count": len(accepted_claims),
        "rejected_claim_count": len(rejected_claims),
        "resolved_chunk_ids": [item["chunk_id"] for item in citations],
        "rejected_claims": copy.deepcopy(rejected_claims),
        "error": copy.deepcopy(lookup_error),
    }
    generate_trace["citation_validation"] = citation_validation
    if lookup_error is not None:
        generate_trace["status"] = "error"
        generate_trace["output"] = {
            "model_answer": generated["answer"],
            "claims": copy.deepcopy(generated["claims"]),
            "insufficient_evidence": generated["insufficient_evidence"],
        }
        generate_trace["error"] = {
            "kind": lookup_error["kind"],
            "message": lookup_error["message"],
        }
        trace.append(generate_trace)
        result["status"] = "error"
        result["action"] = "error"
        result["error"] = copy.deepcopy(lookup_error)
        result["claims"] = accepted_claims
        result["rejected_claims"] = rejected_claims
        result["citations"] = citations
        return finish()

    insufficient = bool(generated["insufficient_evidence"])
    if not generate_evidence:
        insufficient = True
        verified_answer = (
            "证据不足：本轮检索未找到候选证据，无法给出基于论文库的结论。"
        )
    elif insufficient:
        verified_answer = (
            "证据不足：现有候选证据不足以支持确定结论，需补充条件或证据。"
        )
    elif not accepted_claims:
        insufficient = True
        verified_answer = (
            "证据不足：模型未给出带有效引用的可核验结论，无法确认答案。"
        )
    elif rejected_claims:
        verified_answer = "；".join(
            claim["text"] for claim in accepted_claims
        )
    else:
        verified_answer = generated["answer"]

    generate_trace["output"] = {
        "model_answer": generated["answer"],
        "claims": copy.deepcopy(accepted_claims),
        "rejected_claims": copy.deepcopy(rejected_claims),
        "citations": copy.deepcopy(citations),
        "insufficient_evidence": insufficient,
        "verified_answer": verified_answer,
    }
    trace.append(generate_trace)
    result["claims"] = accepted_claims
    result["rejected_claims"] = rejected_claims
    result["citations"] = citations
    result["insufficient_evidence"] = insufficient
    result["answer"] = verified_answer
    if insufficient:
        result["action"] = "insufficient_evidence"
    else:
        result["action"] = "answer"
    return finish()


def chat(
    message: str,
    *,
    model: Any = None,
    retriever: Any = None,
    history: Sequence[Mapping[str, Any]] | None = None,
    session_id: str | None = None,
    session_store: SessionStore | None = None,
    session_dir: Path | str | None = None,
    trace_store: TraceStore | None = None,
    trace_dir: Path | str | None = None,
    top_k: int = DEFAULT_TOP_K,
    turn_id: str | None = None,
) -> dict[str, Any]:
    """`chat` 入口：执行三段问答，并可选写入会话存档与追踪 JSONL。"""
    if session_store is None and session_dir is not None:
        session_store = SessionStore(session_dir)
    if trace_store is None and trace_dir is not None:
        trace_store = TraceStore(trace_dir)
    if session_store is not None:
        if history is not None:
            raise ChatInputError("使用会话存档时不能同时传入 history。")
        if session_id is None:
            resolved_session_id = new_session_id()
        else:
            try:
                resolved_session_id = normalize_session_id(session_id)
            except SessionInputError as error:
                raise ChatInputError(str(error)) from error
        session = session_store.load(resolved_session_id)
        stored_history = session_store.history_for(session)
        result = run_chat_turn(
            message,
            model=model,
            retriever=retriever,
            history=stored_history,
            session_id=resolved_session_id,
            top_k=top_k,
            turn_id=turn_id,
        )
        session_path = session_store.path_for(resolved_session_id)
        session_snapshot = _capture_file_snapshot(session_path)
        trace_path: Path | None = None
        trace_snapshot: tuple[bool | None, bytes | None] | None = None
        if trace_store is not None:
            trace_path = trace_store.path_for(resolved_session_id)
            trace_snapshot = _capture_file_snapshot(trace_path)
        try:
            session_store.append_result(resolved_session_id, result)
            if trace_store is not None:
                trace_store.append_result(resolved_session_id, result)
        except Exception as error:
            rollback_problems: list[str] = []
            for path, snapshot in (
                (session_path, session_snapshot),
                (
                    trace_path,
                    trace_snapshot,
                ),
            ):
                if path is None or snapshot is None:
                    continue
                try:
                    _restore_if_changed(path, *snapshot)
                except OSError as rollback_error:
                    rollback_problems.append(
                        f"{path}：{rollback_error}"
                    )
            if rollback_problems:
                note = "；回滚失败：" + "；".join(rollback_problems)
                if hasattr(error, "message"):
                    error.message = f"{error.message}{note}"
                error.args = (f"{error}{note}",)
            raise
        return result
    trace_session_id = session_id
    if trace_store is not None:
        if trace_session_id is None:
            trace_session_id = new_session_id()
        else:
            try:
                trace_session_id = normalize_session_id(trace_session_id)
            except SessionInputError as error:
                raise ChatInputError(str(error)) from error
    result = run_chat_turn(
        message,
        model=model,
        retriever=retriever,
        history=history,
        session_id=trace_session_id,
        top_k=top_k,
        turn_id=turn_id,
    )
    if trace_store is not None and trace_session_id is not None:
        trace_store.append_result(trace_session_id, result)
    return result


def _capture_file_snapshot(
    path: Path,
) -> tuple[bool | None, bytes | None]:
    try:
        return True, path.read_bytes()
    except FileNotFoundError:
        return False, None
    except OSError:
        return None, None


def _restore_if_changed(
    path: Path, existed: bool | None, content: bytes | None
) -> None:
    if existed is None:
        return
    if existed and content is not None:
        try:
            if path.exists() and path.read_bytes() == content:
                return
        except OSError:
            pass
    else:
        try:
            if not path.exists():
                return
        except OSError:
            pass
    _restore_file_snapshot(path, existed, content)


def _restore_file_snapshot(
    path: Path, existed: bool | None, content: bytes | None
) -> None:
    if existed is None:
        return
    if not existed:
        try:
            path.unlink()
        except FileNotFoundError:
            return
        return
    if content is None:
        return
    fd: int | None = None
    temp_path: str | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_path = tempfile.mkstemp(
            prefix=f".{path.name}.",
            suffix=".rollback",
            dir=str(path.parent),
        )
        with os.fdopen(fd, "wb") as handle:
            fd = None
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        temp_path = None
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
    retrieval = result.get("retrieval")
    if isinstance(retrieval, Mapping) and retrieval.get("strategy"):
        strategy = retrieval.get("strategy")
        label = retrieval.get("strategy_label") or strategy
        lines.append(f"检索策略：{label}（{strategy}）")
        lines.append(
            f"有效查询：{retrieval.get('effective_query', '')}"
        )
        change_line = _format_candidate_change_line(retrieval)
        if change_line:
            lines.append(f"候选变化：{change_line}")
        rerank = retrieval.get("rerank")
        if (
            isinstance(rerank, Mapping)
            and rerank.get("enabled")
            and rerank.get("status") not in {"not_enabled", "not_applicable"}
        ):
            model = (rerank.get("reranker") or {}).get("model")
            model_text = f"{model}；" if model else ""
            lines.append(
                f"重排：{model_text}"
                f"实际打分 {rerank.get('scored_pairs', 0)} 对；"
                f"耗时 {rerank.get('inference_ms', 0)}ms"
            )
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
            excerpt = _citation_excerpt(citation)
            if excerpt:
                lines.append(f"  原文摘录：{excerpt}")
            if citation.get("source_path"):
                lines.append(f"  来源：{citation['source_path']}")
    if result.get("insufficient_evidence"):
        lines.append("")
        lines.append("证据状态：证据不足，请补充条件或核对缺口。")
    return "\n".join(lines)


def _citation_excerpt(
    citation: Mapping[str, Any], *, limit: int = 180
) -> str | None:
    source_lines = citation.get("source_lines")
    if not isinstance(source_lines, list):
        return None
    pieces = [
        str(item.get("text", "")).strip()
        for item in source_lines
        if isinstance(item, Mapping) and str(item.get("text", "")).strip()
    ]
    if not pieces:
        return None
    joined = " ".join(" ".join(pieces).split())
    if len(joined) <= limit:
        return joined
    return joined[: limit - 1] + "…"


def format_chat_error(result: Mapping[str, Any]) -> str:
    """把失败结果格式化为带最早出错阶段的信息。"""
    error = result.get("error") or {}
    stage = error.get("stage", "未知")
    kind = error.get("kind", "unknown")
    message = error.get("message", "未知错误")
    return f"错误环节：{stage}；错误类型：{kind}；{message}"
