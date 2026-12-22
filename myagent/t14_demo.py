"""T14 Agent 接入演示：真实 P1-DR 检索重排与固定离线 NLU/Generate 响应。"""

from __future__ import annotations

import argparse
import copy
import json
import platform
import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from myagent.bge import MODEL_DIR as DEFAULT_BGE_MODEL_DIR
from myagent.chat import chat, run_chat_turn
from myagent.chunk_store import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_STORE_MANIFEST_PATH,
    load_chunk_records,
)
from myagent.client import (
    ModelConfigurationError,
    ModelResult,
    load_model_config,
    unknown_usage,
)
from myagent.corpus import PROJECT_ROOT
from myagent.rerank import MODEL_DIR as DEFAULT_RERANK_MODEL_DIR
from myagent.retrieval_strategy import (
    DEFAULT_DENSE_DIR,
    DEFAULT_STRATEGY,
    STRATEGY_DEFINITIONS,
    StrategyRetriever,
    normalize_strategy,
)
from myagent.session import SessionStore
from myagent.trace import TraceStore


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "runs" / "t14-demo"
SINGLE_SESSION_ID = "t14-demo-single"
CROSS_SESSION_ID = "t14-demo-cross"
EMPTY_SESSION_ID = "t14-demo-empty"
MISSING_ASSETS_DIR = Path("missing-t14-assets")

SINGLE_MESSAGE = "Self-RAG 每一步都会检索吗？"
FOLLOWUP_MESSAGE = "它怎样判断自己生成得好不好？"
CROSS_MESSAGE = "Self-RAG 的反思机制和 Reflexion 的反思有什么区别？"
EMPTY_MESSAGE = "当论文库没有匹配证据时系统会怎样？"

SINGLE_NLU = {
    "standalone_query": SINGLE_MESSAGE,
    "retrieval_query": (
        "Self-RAG adaptive retrieval retrieval tokens when needed"
    ),
    "intent": "answer",
    "entities": ["Self-RAG"],
}
SINGLE_GENERATE = {
    "answer": (
        "Self-RAG 并非每一步都检索：它先判断检索是否有帮助，"
        "需要时才输出 retrieval token 调用检索器。"
    ),
    "claims": [
        {
            "text": (
                "SELF-RAG 先判断检索是否必要；不需要时继续生成，"
                "需要时输出 retrieval token 调用检索器。"
            ),
            "chunk_ranks": [1],
        },
        {
            "text": (
                "反思标记用于表示检索需求，并确认输出的相关性、"
                "支持度或完整性。"
            ),
            "chunk_ranks": [3],
        },
    ],
    "insufficient_evidence": False,
}

FOLLOWUP_NLU = {
    "standalone_query": "Self-RAG 怎样判断自己生成得好不好？",
    "retrieval_query": (
        "Self-RAG critique tokens factuality relevance "
        "supported generation quality"
    ),
    "intent": "answer",
    "entities": ["Self-RAG"],
}
FOLLOWUP_GENERATE = {
    "answer": (
        "Self-RAG 通过生成 critique tokens 评价自己输出的事实性与整体质量，"
        "并据此选择更好的结果。"
    ),
    "claims": [
        {
            "text": (
                "SELF-RAG 在推理时生成 critique tokens，从事实性与整体质量"
                "评价自己的输出并选出最佳结果。"
            ),
            "chunk_ranks": [3],
        },
        {
            "text": (
                "反思标记还可用于表示检索需求，并确认输出的相关性、"
                "支持度或完整性。"
            ),
            "chunk_ranks": [1],
        },
    ],
    "insufficient_evidence": False,
}

CROSS_NLU = {
    "standalone_query": CROSS_MESSAGE,
    "retrieval_query": (
        "Self-RAG reflection tokens Reflexion verbal reinforcement "
        "learning linguistic feedback"
    ),
    "intent": "answer",
    "entities": ["Self-RAG", "Reflexion"],
}
CROSS_GENERATE = {
    "answer": (
        "Self-RAG 用反思标记决定是否检索并自评生成质量；"
        "Reflexion 通过语言反馈进行反思，并把反思文本保存在情景记忆缓冲区中。"
    ),
    "claims": [
        {
            "text": "Self-RAG 使用反思标记决定检索需求并自评生成质量。",
            "paper_ids": ["selfrag"],
        },
        {
            "text": (
                "Reflexion 通过语言反馈进行反思，并将反思文本保存在"
                "情景记忆缓冲区中。"
            ),
            "paper_ids": ["reflexion"],
        },
    ],
    "insufficient_evidence": False,
}

EMPTY_NLU = {
    "standalone_query": EMPTY_MESSAGE,
    "retrieval_query": "t14 demo no matching evidence sentinel query",
    "intent": "answer",
    "entities": [],
}
EMPTY_GENERATE = {
    "answer": "没有找到证据。",
    "claims": [],
    "insufficient_evidence": True,
}

FAILURE_NLU = {
    "standalone_query": "T14 检索失败提示演示",
    "retrieval_query": "t14 failure injection probe",
    "intent": "answer",
    "entities": [],
}


class OfflineFixedModel:
    """按预设顺序返回固定 NLU 与 Generate 响应；不发起任何真实模型调用。"""

    def __init__(
        self,
        nlu_responses: Sequence[Mapping[str, Any]],
        generate_responses: Sequence[Mapping[str, Any]],
    ) -> None:
        self.nlu_responses = deque(
            copy.deepcopy(dict(item)) for item in nlu_responses
        )
        self.generate_responses = deque(
            copy.deepcopy(dict(item)) for item in generate_responses
        )
        self.calls: list[dict[str, Any]] = []

    def complete_json(
        self, messages: Sequence[Mapping[str, Any]], *, stage: str
    ) -> ModelResult:
        started = time.monotonic()
        self.calls.append(
            {"stage": stage, "messages": copy.deepcopy(list(messages))}
        )
        if stage == "NLU":
            if not self.nlu_responses:
                raise RuntimeError("T14 固定离线模型没有剩余 NLU 响应")
            content: Any = self.nlu_responses.popleft()
        elif stage == "Generate":
            if not self.generate_responses:
                raise RuntimeError("T14 固定离线模型没有剩余 Generate 响应")
            content = _resolve_generate(
                self.generate_responses.popleft(), messages
            )
        else:
            raise RuntimeError(f"T14 固定离线模型不支持阶段：{stage}")
        return ModelResult(
            stage=stage,
            ok=True,
            content=content,
            model="offline-fixed-model",
            usage=unknown_usage(),
            elapsed_ms=round((time.monotonic() - started) * 1000, 3),
        )


def _resolve_generate(
    response: Mapping[str, Any],
    messages: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    payload = json.loads(str(messages[-1]["content"]))
    evidence = payload.get("evidence", [])
    claims: list[dict[str, Any]] = []
    for claim in response.get("claims", []):
        chunk_ids: list[str] = []
        if isinstance(claim.get("chunk_ranks"), list):
            for rank in claim["chunk_ranks"]:
                if (
                    isinstance(rank, bool)
                    or not isinstance(rank, int)
                    or not 1 <= rank <= len(evidence)
                ):
                    raise ValueError(
                        f"固定 Generate 响应引用了不存在的证据排名：{rank}"
                    )
                chunk_ids.append(str(evidence[rank - 1]["chunk_id"]))
        if isinstance(claim.get("paper_ids"), list):
            for paper_id in claim["paper_ids"]:
                match = next(
                    (
                        hit
                        for hit in evidence
                        if hit.get("paper_id") == paper_id
                    ),
                    None,
                )
                if match is None:
                    raise ValueError(
                        f"固定 Generate 响应找不到论文 {paper_id} 的本轮证据"
                    )
                chunk_ids.append(str(match["chunk_id"]))
        if isinstance(claim.get("chunk_ids"), list):
            chunk_ids.extend(str(item) for item in claim["chunk_ids"])
        if not chunk_ids:
            raise ValueError(
                f"固定 Generate 结论缺少可用引用：{claim.get('text')}"
            )
        claims.append(
            {
                "text": str(claim.get("text", "")),
                "chunk_ids": chunk_ids,
            }
        )
    return {
        "answer": str(response.get("answer", "")),
        "claims": claims,
        "insufficient_evidence": bool(
            response.get("insufficient_evidence", False)
        ),
    }


class EmptyDenseRetriever:
    """注入空候选，用于固定演示空结果路径；不加载真实向量模型。"""

    def __init__(self) -> None:
        self.corpus = "0" * 64
        self.version = {"chunks": "0" * 64, "chunk_config": "0" * 64}

    def search_timed(
        self, query: str, *, bm25_options: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return {
            "hits": [],
            "status": "completed_empty",
            "timings": {
                "query_tokenize_ms": 0.0,
                "query_encode_ms": 0.0,
                "dense_search_ms": 0.0,
                "total_query_ms": 0.0,
            },
        }


class GuardReranker:
    """空候选时不应被调用；一旦调用就明确报错。"""

    identity = {"model": "guard-reranker-should-not-run"}

    def __init__(self) -> None:
        self.calls = 0

    def score_pairs(self, pairs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        self.calls += 1
        raise AssertionError("空候选场景不应调用重排推理")


class SingleHitDenseRetriever:
    """只返回一条真实块记录，用于在缺失重排模型时触发明确失败提示。"""

    def __init__(self, hit: Mapping[str, Any]) -> None:
        self.hit = copy.deepcopy(dict(hit))
        self.corpus = "0" * 64
        self.version = {"chunks": "0" * 64, "chunk_config": "0" * 64}

    def search_timed(
        self, query: str, *, bm25_options: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return {
            "hits": [copy.deepcopy(self.hit)],
            "status": "completed",
            "timings": {
                "query_tokenize_ms": 0.0,
                "query_encode_ms": 0.0,
                "dense_search_ms": 0.0,
                "total_query_ms": 0.0,
            },
        }


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _relative_path(path: Path, root: Path) -> str:
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()


def _resolve_source_path(
    source_path: Any, *, project_root: Path | None = None
) -> Path:
    path = Path(str(source_path or ""))
    if path.is_absolute():
        return path
    root = Path(PROJECT_ROOT if project_root is None else project_root)
    rooted = root / path
    if rooted.is_file() or not path.is_file():
        return rooted
    return path


def _hit_from_record(record: Mapping[str, Any], *, rank: int) -> dict[str, Any]:
    text = str(record["text"])
    return {
        "rank": rank,
        "score": 1.0,
        "chunk_id": str(record["chunk_id"]),
        "paper_id": str(record["paper_id"]),
        "title": str(record.get("title", "")),
        "section": str(record.get("section", "Unknown")),
        "line_start": int(record["line_start"]),
        "line_end": int(record["line_end"]),
        "text": text,
        "text_sha256": str(record.get("text_sha256", "")),
        "text_chars": len(text),
        "source_path": (
            f"reference/corpus/papers/text/{record['paper_id']}.txt"
        ),
    }


def _evidence_view(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    retrieval = result.get("retrieval")
    reranked_by_id = {}
    if isinstance(retrieval, Mapping):
        for item in retrieval.get("reranked_candidates", []):
            if isinstance(item, Mapping) and "chunk_id" in item:
                reranked_by_id[str(item["chunk_id"])] = item
    evidence: list[dict[str, Any]] = []
    for hit in result.get("evidence", []):
        if not isinstance(hit, Mapping):
            continue
        extra = reranked_by_id.get(str(hit.get("chunk_id")), {})
        item = {
            "rank": hit.get("rank"),
            "score": hit.get("score"),
            "chunk_id": hit.get("chunk_id"),
            "paper_id": hit.get("paper_id"),
            "section": hit.get("section"),
            "line_start": hit.get("line_start"),
            "line_end": hit.get("line_end"),
        }
        for key in ("original_rank", "reranked_rank", "rerank_score", "retrieval_score"):
            if key in extra:
                item[key] = extra[key]
        evidence.append(item)
    return evidence


def _citation_view(citation: Mapping[str, Any]) -> dict[str, Any]:
    source_lines = citation.get("source_lines")
    lines = source_lines if isinstance(source_lines, list) else []
    pieces = [
        str(item.get("text", "")).strip()
        for item in lines
        if isinstance(item, Mapping) and str(item.get("text", "")).strip()
    ]
    excerpt = " ".join(" ".join(pieces).split())
    return {
        "chunk_id": citation.get("chunk_id"),
        "paper_id": citation.get("paper_id"),
        "title": citation.get("title"),
        "section": citation.get("section"),
        "line_start": citation.get("line_start"),
        "line_end": citation.get("line_end"),
        "source_path": citation.get("source_path"),
        "source_line_count": len(lines),
        "source_excerpt": excerpt[:240] + ("…" if len(excerpt) > 240 else ""),
    }


def _summarize_turn(
    *,
    case_id: str,
    scenario: str,
    mode: str,
    result: Mapping[str, Any],
    output_dir: Path,
    session_store: SessionStore,
    trace_store: TraceStore,
    expected_papers: set[str] | None = None,
    expected_action: str = "answer",
    require_top_five: bool = True,
    extra_checks: Mapping[str, bool] | None = None,
) -> dict[str, Any]:
    retrieval = result.get("retrieval")
    retrieval_map = retrieval if isinstance(retrieval, Mapping) else {}
    changes = retrieval_map.get("candidate_changes")
    changes_map = changes if isinstance(changes, Mapping) else {}
    rerank = retrieval_map.get("rerank")
    rerank_map = rerank if isinstance(rerank, Mapping) else {}
    evidence = _evidence_view(result)
    final_ids = {str(item["chunk_id"]) for item in evidence}
    citations = [
        _citation_view(item)
        for item in result.get("citations", [])
        if isinstance(item, Mapping)
    ]
    if citations:
        citations_in_final = all(
            citation.get("chunk_id") in final_ids for citation in citations
        )
        citations_resolved = all(
            citation.get("source_line_count", 0) > 0
            and _resolve_source_path(citation.get("source_path")).is_file()
            for citation in citations
        )
    else:
        citations_in_final = expected_action == "insufficient_evidence"
        citations_resolved = expected_action == "insufficient_evidence"
    cited_papers = {
        str(citation.get("paper_id"))
        for citation in citations
        if citation.get("paper_id")
    }
    checks: dict[str, bool] = {
        "status_ok": result.get("status") == "ok",
        "expected_action": result.get("action") == expected_action,
        "citations_in_final_evidence": citations_in_final,
        "citations_resolved_to_original_lines": citations_resolved,
        "candidate_set_preserved": bool(
            changes_map.get("candidate_set_preserved", True)
        ),
    }
    if require_top_five:
        checks["candidate_depth_20"] = (
            retrieval_map.get("candidate_depth") == 20
            and changes_map.get("candidate_count") == 20
        )
        checks["final_top_five"] = (
            retrieval_map.get("final_depth") == 5
            and len(evidence) == 5
            and changes_map.get("final_count") == 5
        )
    else:
        checks["empty_evidence"] = evidence == []
        checks["no_rerank_inference"] = (
            rerank_map.get("scored_pairs") == 0
            and rerank_map.get("status") in {"not_applicable", "not_enabled"}
        )
    if expected_papers is not None:
        checks["expected_cited_papers"] = expected_papers <= cited_papers
    if extra_checks:
        checks.update(dict(extra_checks))
    session_id = str(result.get("session_id"))
    return {
        "id": case_id,
        "scenario": scenario,
        "mode": mode,
        "session_id": session_id,
        "turn_id": result.get("turn_id"),
        "query": result.get("message"),
        "standalone_query": (result.get("nlu") or {}).get("standalone_query"),
        "effective_query": retrieval_map.get("effective_query"),
        "strategy": retrieval_map.get("strategy"),
        "strategy_label": retrieval_map.get("strategy_label"),
        "strategy_components": copy.deepcopy(
            retrieval_map.get("strategy_components")
        ),
        "retrieval_status": retrieval_map.get("status"),
        "candidate_count": changes_map.get("candidate_count"),
        "final_count": changes_map.get("final_count"),
        "candidate_changes": copy.deepcopy(dict(changes_map)),
        "rerank": copy.deepcopy(dict(rerank_map)),
        "channel_status": copy.deepcopy(
            retrieval_map.get("channel_status")
        ),
        "resource_identity": copy.deepcopy(
            retrieval_map.get("resource_identity")
        ),
        "timings_ms": copy.deepcopy(retrieval_map.get("timings_ms")),
        "evidence": evidence,
        "citations": citations,
        "cited_papers": sorted(cited_papers),
        "action": result.get("action"),
        "insufficient_evidence": bool(
            result.get("insufficient_evidence", False)
        ),
        "answer": result.get("answer"),
        "claims": copy.deepcopy(result.get("claims", [])),
        "rejected_claims": copy.deepcopy(result.get("rejected_claims", [])),
        "model_calls": [
            {
                "stage": call.get("stage"),
                "model": call.get("model"),
            }
            for call in result.get("model_requests", [])
        ],
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "session_file": _relative_path(
            session_store.path_for(session_id), output_dir
        ),
        "trace_file": _relative_path(
            trace_store.path_for(session_id), output_dir
        ),
    }


def _probe_failure_hints(output_dir: Path) -> list[dict[str, Any]]:
    hints: list[dict[str, Any]] = []
    missing_root = output_dir / MISSING_ASSETS_DIR

    def probe(
        hint_id: str,
        trigger: str,
        expected_fragments: Sequence[str],
        action: Any,
    ) -> None:
        try:
            action()
        except Exception as error:
            message = str(error)
            hints.append(
                {
                    "id": hint_id,
                    "trigger": trigger,
                    "error_type": type(error).__name__,
                    "message": message,
                    "expected_fragments": list(expected_fragments),
                    "matched": all(
                        fragment in message
                        for fragment in expected_fragments
                    ),
                }
            )
        else:
            hints.append(
                {
                    "id": hint_id,
                    "trigger": trigger,
                    "error_type": None,
                    "message": "未触发预期异常",
                    "expected_fragments": list(expected_fragments),
                    "matched": False,
                }
            )

    probe(
        "missing_model_config",
        "未设置 PAPERHELPER_BASE_URL 与 PAPERHELPER_API_KEY",
        ["PAPERHELPER_BASE_URL", "PAPERHELPER_API_KEY"],
        lambda: load_model_config({}),
    )
    probe(
        "missing_dense_index",
        "Dense 索引目录不存在",
        ["缺少完整的向量索引"],
        lambda: StrategyRetriever(
            strategy="p1-d",
            dense_dir=missing_root / "dense",
        ).search_papers("t14 failure probe"),
    )
    probe(
        "missing_bge_model",
        "BGE-M3 模型目录不存在",
        ["缺少 BGE-M3 模型文件"],
        lambda: StrategyRetriever(
            strategy="p1-d",
            model_dir=missing_root / "bge-m3",
        ).search_papers("t14 failure probe"),
    )

    def probe_missing_reranker() -> None:
        records = load_chunk_records(DEFAULT_CHUNKS_PATH)
        single_hit = _hit_from_record(records[0], rank=1)
        StrategyRetriever(
            strategy="p1-dr",
            dense_retriever=SingleHitDenseRetriever(single_hit),
            reranker_model_dir=missing_root / "reranker",
        ).search_papers("t14 failure probe")

    probe(
        "missing_reranker_model",
        "重排模型目录不存在",
        ["重排模型未就绪"],
        probe_missing_reranker,
    )

    failure_model = OfflineFixedModel([FAILURE_NLU], [])
    failure_result = run_chat_turn(
        "T14 检索失败提示演示",
        model=failure_model,
        retriever=StrategyRetriever(
            strategy="p1-d",
            dense_dir=missing_root / "dense",
        ),
    )
    hints.append(
        {
            "id": "agent_retrieve_failure",
            "trigger": "Agent 流程遇到缺少 Dense 索引",
            "status": failure_result.get("status"),
            "error": copy.deepcopy(failure_result.get("error")),
            "model_call_stages": [
                call.get("stage") for call in failure_model.calls
            ],
            "stage_statuses": {
                str(stage.get("stage")): stage.get("status")
                for stage in failure_result.get("trace", [])
                if isinstance(stage, Mapping)
            },
            "skip_reasons": {
                str(stage.get("stage")): stage.get("skip_reason")
                for stage in failure_result.get("trace", [])
                if isinstance(stage, Mapping) and stage.get("skip_reason")
            },
            "matched": (
                failure_result.get("status") == "error"
                and (failure_result.get("error") or {}).get("stage")
                == "Retrieve"
                and [
                    call.get("stage") for call in failure_model.calls
                ]
                == ["NLU"]
                and (failure_result.get("trace") or [{}])[2].get("status")
                == "skipped"
            ),
        }
    )
    return hints


def run_t14_demo(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    strategy: str = DEFAULT_STRATEGY,
) -> dict[str, Any]:
    """执行单篇、跨篇、追问、空结果与失败提示演示，并写出汇总。"""
    output_dir = Path(output_dir)
    normalized = normalize_strategy(strategy)
    session_store = SessionStore(output_dir / "sessions")
    trace_store = TraceStore(output_dir / "traces")
    for session_id in (SINGLE_SESSION_ID, CROSS_SESSION_ID, EMPTY_SESSION_ID):
        for path in (
            session_store.path_for(session_id),
            trace_store.path_for(session_id),
        ):
            if path.exists():
                path.unlink()

    retriever = StrategyRetriever(strategy=normalized)
    cases: list[dict[str, Any]] = []

    single_model = OfflineFixedModel(
        [SINGLE_NLU, FOLLOWUP_NLU],
        [SINGLE_GENERATE, FOLLOWUP_GENERATE],
    )
    single_result = chat(
        SINGLE_MESSAGE,
        model=single_model,
        retriever=retriever,
        session_id=SINGLE_SESSION_ID,
        session_store=session_store,
        trace_store=trace_store,
    )
    followup_result = chat(
        FOLLOWUP_MESSAGE,
        model=single_model,
        retriever=retriever,
        session_id=SINGLE_SESSION_ID,
        session_store=session_store,
        trace_store=trace_store,
    )
    followup_history_ok = False
    if len(single_model.calls) >= 3:
        nlu_messages = single_model.calls[2]["messages"]
        followup_history_ok = any(
            message.get("role") == "user"
            and message.get("content") == SINGLE_MESSAGE
            for message in nlu_messages
        ) and any(
            message.get("role") == "assistant"
            and message.get("content") == single_result.get("answer")
            for message in nlu_messages
        )

    cases.append(
        _summarize_turn(
            case_id="single",
            scenario="单篇论文问答",
            mode="real_retrieval_and_rerank",
            result=single_result,
            output_dir=output_dir,
            session_store=session_store,
            trace_store=trace_store,
            expected_papers={"selfrag"},
        )
    )
    cases.append(
        _summarize_turn(
            case_id="followup",
            scenario="同一会话追问",
            mode="real_retrieval_and_rerank",
            result=followup_result,
            output_dir=output_dir,
            session_store=session_store,
            trace_store=trace_store,
            expected_papers={"selfrag"},
            extra_checks={
                "history_passed_to_nlu": followup_history_ok,
                "effective_query_changed": (
                    followup_result.get("retrieval", {}).get("effective_query")
                    != single_result.get("retrieval", {}).get("effective_query")
                ),
            },
        )
    )

    cross_model = OfflineFixedModel([CROSS_NLU], [CROSS_GENERATE])
    cross_result = chat(
        CROSS_MESSAGE,
        model=cross_model,
        retriever=retriever,
        session_id=CROSS_SESSION_ID,
        session_store=session_store,
        trace_store=trace_store,
    )
    cases.append(
        _summarize_turn(
            case_id="cross",
            scenario="跨论文比较",
            mode="real_retrieval_and_rerank",
            result=cross_result,
            output_dir=output_dir,
            session_store=session_store,
            trace_store=trace_store,
            expected_papers={"selfrag", "reflexion"},
        )
    )

    definition = STRATEGY_DEFINITIONS[normalized]
    empty_dense = EmptyDenseRetriever()
    guard_reranker = GuardReranker()
    if definition["base_method"] == "bm25":
        empty_retriever = StrategyRetriever(
            strategy=normalized,
            bm25_search=lambda *args, **kwargs: {
                "hits": [],
                "corpus_fingerprint_sha256": "0" * 64,
                "index_fingerprint_sha256": "0" * 64,
                "config_sha256": "0" * 64,
            },
        )
    else:
        empty_retriever = StrategyRetriever(
            strategy=normalized,
            dense_retriever=empty_dense,
            reranker=guard_reranker,
        )
    empty_model = OfflineFixedModel([EMPTY_NLU], [EMPTY_GENERATE])
    empty_result = chat(
        EMPTY_MESSAGE,
        model=empty_model,
        retriever=empty_retriever,
        session_id=EMPTY_SESSION_ID,
        session_store=session_store,
        trace_store=trace_store,
    )
    cases.append(
        _summarize_turn(
            case_id="empty",
            scenario="空结果返回证据不足",
            mode="injected_empty_candidates",
            result=empty_result,
            output_dir=output_dir,
            session_store=session_store,
            trace_store=trace_store,
            expected_action="insufficient_evidence",
            require_top_five=False,
            extra_checks={
                "no_fabricated_citation": empty_result.get("citations") == [],
                "empty_candidate_status": (
                    (empty_result.get("retrieval") or {}).get("status")
                    == "completed_empty"
                ),
                "reranker_not_invoked": guard_reranker.calls == 0,
            },
        )
    )

    failure_hints = _probe_failure_hints(output_dir)
    all_cases_passed = all(case["all_checks_passed"] for case in cases)
    expected_failure_hints = 5
    all_hints_matched = (
        len(failure_hints) == expected_failure_hints
        and all(hint["matched"] for hint in failure_hints)
    )
    summary = {
        "schema_version": 1,
        "report": "T14 Agent 接入演示",
        "generated_at": _utc_now(),
        "strategy": normalized,
        "strategy_label": definition["label"],
        "retrieval_mode": "real_bge_m3_faiss_and_bge_reranker",
        "model_mode": "offline_fixed_nlu_generate_no_llm_calls",
        "disclaimer": (
            "检索与重排使用本地固定 BGE-M3、FAISS 与 bge-reranker-v2-m3；"
            "NLU/Generate 为固定离线响应，不调用真实 LLM，"
            "不代表生成回答质量实测。空结果场景注入空候选。"
        ),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "project_root": str(PROJECT_ROOT),
            "dense_dir": str(DEFAULT_DENSE_DIR),
            "model_dir": str(DEFAULT_BGE_MODEL_DIR),
            "reranker_model_dir": str(DEFAULT_RERANK_MODEL_DIR),
            "chunks_path": str(DEFAULT_CHUNKS_PATH),
            "chunks_manifest_path": str(DEFAULT_STORE_MANIFEST_PATH),
        },
        "cases": cases,
        "failure_hints": failure_hints,
        "verification": {
            "total_cases": len(cases),
            "passed_cases": sum(
                1 for case in cases if case["all_checks_passed"]
            ),
            "total_failure_hints": len(failure_hints),
            "matched_failure_hints": sum(
                1 for hint in failure_hints if hint["matched"]
            ),
            "all_cases_passed": all_cases_passed,
            "all_failure_hints_matched": all_hints_matched,
            "all_passed": all_cases_passed and all_hints_matched,
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    summary["summary_path"] = str(summary_path)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m myagent.t14_demo",
        description=(
            "运行 T14 Agent 接入演示：真实 P1-DR 检索重排 + 固定离线 NLU/Generate"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="演示输出目录（保存 summary.json、sessions 与 traces）",
    )
    parser.add_argument(
        "--strategy",
        default=DEFAULT_STRATEGY,
        help="检索策略，默认 p1-dr（独立验证第一名）",
    )
    args = parser.parse_args(argv)
    try:
        normalized = normalize_strategy(args.strategy)
    except ValueError as error:
        parser.error(str(error))
    try:
        summary = run_t14_demo(args.output, strategy=normalized)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f"T14 演示失败：{error}", file=sys.stderr)
        return 1
    verification = summary["verification"]
    print(
        f"T14 演示完成：{verification['passed_cases']}/"
        f"{verification['total_cases']} 个场景通过；"
        f"失败提示 {verification['matched_failure_hints']}/"
        f"{verification['total_failure_hints']} 条匹配"
    )
    for case in summary["cases"]:
        print(
            f"  - {case['id']}（{case['scenario']}）："
            f"策略={case['strategy_label']}；"
            f"有效查询={case['effective_query']}；"
            f"候选={case['candidate_count']}→最终={case['final_count']}；"
            f"引用论文={'、'.join(case['cited_papers']) or '（无）'}；"
            f"检查={'全部通过' if case['all_checks_passed'] else '有失败'}"
        )
    print(f"汇总文件：{summary['summary_path']}")
    return 0 if verification["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
