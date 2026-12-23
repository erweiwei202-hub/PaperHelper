"""可续跑的 BM25 + Dense 混合检索批次，保存完整 RRF 可复算轨迹。"""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from myagent import bm25 as bm25_module
from myagent import hybrid as hybrid_module
from myagent import vector_store as vector_store_module
from myagent.bge import MODEL_DIR
from myagent.bm25 import (
    DEFAULT_BM25_CONFIG_PATH,
    DEFAULT_BM25_INDEX_PATH,
    DEFAULT_BM25_MANIFEST_PATH,
    search_bm25,
)
from myagent.chunking import DEFAULT_CONFIG_PATH as DEFAULT_CHUNK_CONFIG_PATH
from myagent.chunk_store import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_STORE_MANIFEST_PATH,
    load_chunk_records,
)
from myagent.corpus import (
    DEFAULT_METADATA_PATH,
    DEFAULT_TEXT_DIR,
    PROJECT_ROOT,
)
from myagent.dense_batch import _dense_resource_identity, _index_version
from myagent.hybrid import CANDIDATES, PaperRetriever, fuse_channel_results
from myagent.retrieval_batch import (
    FINAL_DEPTH,
    SCHEMA_VERSION,
    _append_attempt,
    _atomic_write_json,
    _canonical_sha256,
    _classify_error,
    _code_version,
    _file_sha256,
    _load_p2_snapshots,
    _read_attempt_counts,
    _read_json_object,
    _resource_identity,
    _result_matches_question,
    load_batch_questions,
)
from myagent.runtime import runtime_payload
from myagent.vector_store import snapshot


RUNNER_VERSION = "retrieval-batch-hybrid-v1"
DEFAULT_QUESTIONS_DIR = PROJECT_ROOT / "data" / "retrieval"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "runs" / "retrieval"
_IMPLEMENTATION_PATHS = (
    Path(__file__),
    Path(hybrid_module.__file__),
    Path(bm25_module.__file__),
    Path(vector_store_module.__file__),
)
_SUCCESS_STATES = {"completed", "completed_empty"}


def _question_plans(
    questions: Sequence[dict[str, Any]],
    *,
    protocol: str,
    rewrite_run_dir: Path | None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None]:
    snapshots: dict[str, dict[str, Any]] = {}
    rewrite_identity: dict[str, Any] | None = None
    if protocol == "P2":
        if rewrite_run_dir is None:
            raise ValueError("P2 检索必须指定 rewrite_run_dir")
        snapshots, rewrite_identity = _load_p2_snapshots(
            Path(rewrite_run_dir), questions
        )
    plans: dict[str, dict[str, Any]] = {}
    for question in questions:
        if protocol == "P1":
            plans[question["id"]] = {
                "available": True,
                "query": question["standalone_query"],
                "query_source": "standalone_query",
                "rewrite_snapshot": None,
                "rewrite_error_type": None,
                "rewrite_error": None,
            }
        else:
            snapshot_payload = snapshots[question["id"]]
            plans[question["id"]] = {
                "available": snapshot_payload["available"],
                "query": snapshot_payload["query"],
                "query_source": "auto_rewrite",
                "rewrite_snapshot": snapshot_payload["snapshot"],
                "rewrite_error_type": snapshot_payload["error_type"],
                "rewrite_error": snapshot_payload["error"],
            }
    return plans, rewrite_identity


def _run_identity(
    questions: Sequence[dict[str, Any]],
    resources: dict[str, Any],
    *,
    protocol: str,
    rewrite_identity: dict[str, Any] | None,
) -> tuple[str, str, str]:
    if protocol == "P1":
        question_snapshot = [
            {
                "id": question["id"],
                "split": question["split"],
                "standalone_query": question["standalone_query"],
                "question_version": question["question_version"],
            }
            for question in questions
        ]
    else:
        question_snapshot = [
            {
                "id": question["id"],
                "split": question["split"],
                "question_version": question["question_version"],
            }
            for question in questions
        ]
    payload = {
        "schema_version": SCHEMA_VERSION,
        "runner_version": RUNNER_VERSION,
        "protocol": protocol,
        "method": "hybrid",
        "question_snapshot": question_snapshot,
        "resources": resources,
    }
    if protocol == "P2":
        payload["rewrite"] = rewrite_identity
    digest = _canonical_sha256(payload)
    return (
        f"{protocol.lower()}-hybrid-{digest[:12]}",
        digest,
        _canonical_sha256(question_snapshot),
    )


def _safe_dense_resources(
    *,
    dense_dir: Path,
    model_dir: Path | None,
    chunks_path: Path,
    chunks_manifest_path: Path,
    chunk_config_path: Path,
    metadata_path: Path,
    text_dir: Path,
    store_version: dict[str, Any],
) -> dict[str, Any]:
    try:
        payload = _dense_resource_identity(
            dense_dir=dense_dir,
            model_dir=model_dir,
            chunks_path=chunks_path,
            chunks_manifest_path=chunks_manifest_path,
            chunk_config_path=chunk_config_path,
            metadata_path=metadata_path,
            text_dir=text_dir,
        )
        payload["resource_error"] = None
        return payload
    except Exception as error:
        return {
            "dense_dir": str(dense_dir),
            "dense_index_path": str(Path(dense_dir) / "index.zip"),
            "index_file_sha256": _file_sha256(
                Path(dense_dir) / "index.zip"
            ),
            "dense_index_manifest_sha256": None,
            "dense_index_vector_sha256": None,
            "version_sha256": _canonical_sha256(store_version),
            "encoder_config_sha256": _canonical_sha256(
                store_version["encoder"]
            ),
            "corpus_fingerprint_sha256": store_version["corpus"],
            "chunks_sha256": store_version["chunks"],
            "chunk_config_sha256": store_version["chunk_config"],
            "paper_count": store_version["paper_count"],
            "chunk_count": store_version["chunk_count"],
            "model_dir": str(
                model_dir if model_dir is not None else MODEL_DIR
            ),
            "model": store_version["encoder"],
            "resource_error": f"{type(error).__name__}: {error}",
        }


def _channel_payload(
    *,
    hits: Sequence[dict[str, Any]],
    error: Exception | None,
    elapsed_ms: float,
) -> dict[str, Any]:
    if error is not None:
        return {
            "status": "failed",
            "error_type": _classify_error(error),
            "error": f"{type(error).__name__}: {error}",
            "candidate_count": 0,
            "elapsed_ms": elapsed_ms,
        }
    return {
        "status": "completed" if hits else "completed_empty",
        "error_type": None,
        "error": None,
        "candidate_count": len(hits),
        "elapsed_ms": elapsed_ms,
    }


def _candidate_from_fusion(
    entry: dict[str, Any],
    hits_by_chunk_id: dict[str, dict[str, Any]],
    *,
    rank: int,
) -> dict[str, Any]:
    chunk_id = entry["chunk_id"]
    source_hit = hits_by_chunk_id[chunk_id]
    text = str(source_hit["text"])
    snippet = source_hit.get("snippet")
    if not isinstance(snippet, str) or not snippet:
        snippet = text[:320] + ("…" if len(text) > 320 else "")
    raw_bm25 = source_hit.get("raw_bm25")
    score_details: dict[str, Any] = {
        "dense": None,
        "bm25": (
            {
                "reported_score": entry["channel_raw_scores"]["bm25"],
                        "raw_bm25": (
                            float(raw_bm25)
                            if raw_bm25 is not None
                            else None
                        ),
            }
            if entry["channel_raw_scores"]["bm25"] is not None
            else None
        ),
    }
    return {
        "rank": rank,
        "fusion_rank": entry["fusion_rank"],
        "retained_in_top20": entry["retained_in_top20"],
        "chunk_id": chunk_id,
        "paper_id": source_hit["paper_id"],
        "title": source_hit["title"],
        "section": source_hit["section"],
        "section_heading_line": source_hit.get("section_heading_line"),
        "line_start": source_hit["line_start"],
        "line_end": source_hit["line_end"],
        "char_start": source_hit["char_start"],
        "char_end": source_hit["char_end"],
        "text_sha256": source_hit["text_sha256"],
        "text_chars": len(text),
        "source_path": source_hit.get("source_path", ""),
        "snippet": snippet,
        "text": text,
        "score": float(entry["fusion_score"]),
        "fusion_score": float(entry["fusion_score"]),
        "ranks": entry["ranks"],
        "source_ranks": entry["ranks"],
        "channel_ranks": entry["channel_ranks"],
        "channel_contributions": entry["channel_contributions"],
        "channel_raw_scores": entry["channel_raw_scores"],
        "channel_score_details": score_details,
        "best_channel_rank": entry["best_channel_rank"],
    }


def _fusion_payload(
    trace: dict[str, Any],
    hits_by_chunk_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    def enrich(entries: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            _candidate_from_fusion(
                entry,
                hits_by_chunk_id,
                rank=entry["fusion_rank"],
            )
            for entry in entries
        ]

    return {
        **trace,
        "top20": enrich(trace["top20"]),
        "union": enrich(trace["union"]),
        "truncated": enrich(trace["truncated"]),
    }


def _summary_payload(
    *,
    run_id: str,
    run_version: str,
    question_set_sha256: str,
    questions: Sequence[dict[str, Any]],
    resources: dict[str, Any],
    selection: dict[str, Any],
    run_dir: Path,
    processed_this_run: int,
    reused_this_run: int,
    protocol: str,
    rewrite_identity: dict[str, Any] | None,
) -> dict[str, Any]:
    statuses: dict[str, str] = {}
    entries: list[dict[str, Any]] = []
    elapsed_values: list[float] = []
    for question in questions:
        question_id = question["id"]
        result_path = run_dir / "questions" / f"{question_id}.json"
        if not result_path.is_file():
            statuses[question_id] = "pending"
            entries.append(
                {
                    "question_id": question_id,
                    "status": "pending",
                    "error_type": None,
                    "result_path": str(result_path),
                }
            )
            continue
        try:
            payload = _read_json_object(result_path, "题目运行结果")
        except (OSError, ValueError):
            statuses[question_id] = "failed"
            entries.append(
                {
                    "question_id": question_id,
                    "status": "failed",
                    "error_type": "corrupt_result",
                    "result_path": str(result_path),
                }
            )
            continue
        status = str(payload.get("status", "failed"))
        statuses[question_id] = status
        elapsed = payload.get("elapsed_ms")
        if isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool):
            elapsed_values.append(float(elapsed))
        entries.append(
            {
                "question_id": question_id,
                "status": status,
                "error_type": payload.get("error_type"),
                "result_path": str(result_path),
                "channel_status": payload.get("channel_status"),
            }
        )

    counts = Counter(statuses.values())
    completed = counts["completed"]
    empty = counts["completed_empty"]
    degraded = counts["completed_degraded"]
    failed = counts["failed"] + counts.get("corrupt_result", 0)
    pending = counts["pending"] + degraded
    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "runner_version": RUNNER_VERSION,
        "run_id": run_id,
        "run_version": run_version,
        "protocol": protocol,
        "method": "hybrid",
        "query_source": (
            "standalone_query" if protocol == "P1" else "auto_rewrite"
        ),
        "candidate_depth": CANDIDATES,
        "final_depth": FINAL_DEPTH,
        "rrf_k": 60,
        "tie_breaking": hybrid_module.TIE_BREAKING,
        "question_set_sha256": question_set_sha256,
        "selection": selection,
        "planned": len(questions),
        "planned_question_ids": [question["id"] for question in questions],
        "completed": completed,
        "empty": empty,
        "degraded": degraded,
        "failed": failed,
        "pending": pending,
        "finished": completed + empty,
        "processed_this_run": processed_this_run,
        "reused_this_run": reused_this_run,
        "status": (
            "complete"
            if failed == 0 and pending == 0
            else "incomplete"
        ),
        "index_version": {
            "bm25": resources.get("bm25", {}).get("index_fingerprint_sha256"),
            "dense": _index_version(resources.get("dense", {})),
        },
        "corpus_version": {
            "fingerprint_sha256": resources.get("bm25", {}).get(
                "corpus_fingerprint_sha256"
            ),
            "chunks_sha256": resources.get("bm25", {}).get(
                "chunks_sha256"
            ),
            "chunks_manifest_sha256": resources.get("bm25", {}).get(
                "chunks_manifest_sha256"
            ),
            "chunk_config_sha256": resources.get("bm25", {}).get(
                "chunk_config_sha256"
            ),
            "metadata_sha256": resources.get("bm25", {}).get(
                "metadata_sha256"
            ),
            "text_tree_sha256": resources.get("bm25", {}).get(
                "text_tree_sha256"
            ),
            "paper_count": resources.get("bm25", {}).get("paper_count"),
            "chunk_count": resources.get("bm25", {}).get("chunk_count"),
        },
        "model": resources.get("dense", {}).get("model"),
        "code_version": resources.get("code_version"),
        "implementation_sha256": resources.get("implementation_sha256"),
        "index_size_bytes": sum(
            int(value)
            for value in (
                resources.get("bm25", {}).get("index_size_bytes"),
                resources.get("dense", {}).get("index_size_bytes"),
            )
            if isinstance(value, (int, float))
        )
        or None,
        "runtime": runtime_payload(elapsed_values),
        "questions": entries,
    }
    if protocol == "P2":
        summary["rewrite"] = rewrite_identity
    return summary


def run_hybrid_batch(
    *,
    questions_dir: Path = DEFAULT_QUESTIONS_DIR,
    split: str,
    from_id: str | None = None,
    to_id: str | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    dense_dir: Path = PROJECT_ROOT / ".cache" / "dense",
    model_dir: Path | None = None,
    config_path: Path = DEFAULT_BM25_CONFIG_PATH,
    index_path: Path = DEFAULT_BM25_INDEX_PATH,
    manifest_path: Path = DEFAULT_BM25_MANIFEST_PATH,
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    chunks_manifest_path: Path = DEFAULT_STORE_MANIFEST_PATH,
    chunk_config_path: Path = DEFAULT_CHUNK_CONFIG_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    text_dir: Path = DEFAULT_TEXT_DIR,
    protocol: str = "P1",
    rewrite_run_dir: Path | None = None,
) -> dict[str, Any]:
    normalized_protocol = protocol.strip().upper()
    if normalized_protocol not in {"P1", "P2"}:
        raise ValueError("检索协议只能是 P1 或 P2")
    questions = load_batch_questions(
        Path(questions_dir),
        split=split,
        from_id=from_id,
        to_id=to_id,
    )
    plans, rewrite_identity = _question_plans(
        questions,
        protocol=normalized_protocol,
        rewrite_run_dir=rewrite_run_dir,
    )
    store_options = {
        "chunks_path": Path(chunks_path),
        "manifest_path": Path(chunks_manifest_path),
        "config_path": Path(chunk_config_path),
        "metadata_path": Path(metadata_path),
        "text_dir": Path(text_dir),
    }
    chunk_records, store_version = snapshot(store_options)
    bm25_resources = _resource_identity(
        config_path=Path(config_path),
        index_path=Path(index_path),
        manifest_path=Path(manifest_path),
        chunks_path=Path(chunks_path),
        chunks_manifest_path=Path(chunks_manifest_path),
        chunk_config_path=Path(chunk_config_path),
        metadata_path=Path(metadata_path),
        text_dir=Path(text_dir),
    )
    dense_resources = _safe_dense_resources(
        dense_dir=Path(dense_dir),
        model_dir=model_dir,
        chunks_path=Path(chunks_path),
        chunks_manifest_path=Path(chunks_manifest_path),
        chunk_config_path=Path(chunk_config_path),
        metadata_path=Path(metadata_path),
        text_dir=Path(text_dir),
        store_version=store_version,
    )
    resources: dict[str, Any] = {
        "bm25": bm25_resources,
        "dense": dense_resources,
        "code_version": _code_version(),
        "implementation_sha256": _canonical_sha256(
            [_file_sha256(path) for path in _IMPLEMENTATION_PATHS]
        ),
    }
    run_id, run_version, question_set_sha256 = _run_identity(
        questions,
        resources,
        protocol=normalized_protocol,
        rewrite_identity=rewrite_identity,
    )
    selection = {
        "questions_dir": str(Path(questions_dir)),
        "split": split.strip().lower(),
        "from_id": from_id,
        "to_id": to_id,
        "protocol": normalized_protocol,
        "rewrite_run_dir": (
            str(Path(rewrite_run_dir)) if rewrite_run_dir is not None else None
        ),
    }
    run_dir = Path(output_dir) / run_id
    questions_output_dir = run_dir / "questions"
    questions_output_dir.mkdir(parents=True, exist_ok=True)
    attempts_path = run_dir / "attempts.jsonl"
    attempt_counts = _read_attempt_counts(attempts_path)
    records_by_id = {
        record["chunk_id"]: record for record in chunk_records
    }
    retriever: PaperRetriever | None = None
    retriever_error: Exception | None = None
    processed = 0
    reused = 0
    for question in questions:
        plan = plans[question["id"]]
        rewrite_snapshot = plan["rewrite_snapshot"]
        rewrite_snapshot_sha256 = (
            rewrite_snapshot.get("sha256")
            if isinstance(rewrite_snapshot, dict)
            else None
        )
        result_path = questions_output_dir / f"{question['id']}.json"
        if result_path.is_file():
            try:
                existing = _read_json_object(result_path, "题目运行结果")
            except (OSError, ValueError):
                existing = None
            if existing is not None and _result_matches_question(
                existing,
                run_version=run_version,
                question=question,
                protocol=normalized_protocol,
                query=plan["query"],
                query_source=plan["query_source"],
                rewrite_snapshot_sha256=rewrite_snapshot_sha256,
            ):
                reused += 1
                continue

        processed += 1
        attempt_number = attempt_counts[question["id"]] + 1
        attempt_counts[question["id"]] += 1
        started = time.perf_counter_ns()
        base_payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "runner_version": RUNNER_VERSION,
            "run_id": run_id,
            "run_version": run_version,
            "protocol": normalized_protocol,
            "method": "hybrid",
            "question_id": question["id"],
            "split": question["split"],
            "question_version": question["question_version"],
            "question_source_path": str(question["source_path"]),
            "query": plan["query"],
            "query_source": plan["query_source"],
            "candidate_depth": CANDIDATES,
            "final_depth": FINAL_DEPTH,
            "attempt": attempt_number,
            "rrf": {
                "constant": hybrid_module.RRF_K,
                "weights": {"dense": 1.0, "bm25": 1.0},
                "first_rank": 1,
                "missing_contribution": 0.0,
                "tie_breaking": hybrid_module.TIE_BREAKING,
            },
            "model": dense_resources.get("model"),
            "index_version": {
                "bm25": {
                    key: bm25_resources.get(key)
                    for key in (
                        "index_fingerprint_sha256",
                        "config_sha256",
                        "chunks_sha256",
                        "corpus_fingerprint_sha256",
                        "index_file_sha256",
                        "bm25_manifest_sha256",
                    )
                },
                "dense": _index_version(dense_resources),
            },
            "corpus_version": {
                "fingerprint_sha256": bm25_resources.get(
                    "corpus_fingerprint_sha256"
                ),
                "chunks_sha256": bm25_resources.get("chunks_sha256"),
                "chunks_manifest_sha256": bm25_resources.get(
                    "chunks_manifest_sha256"
                ),
                "chunk_config_sha256": bm25_resources.get(
                    "chunk_config_sha256"
                ),
                "metadata_sha256": bm25_resources.get(
                    "metadata_sha256"
                ),
                "text_tree_sha256": bm25_resources.get(
                    "text_tree_sha256"
                ),
                "paper_count": bm25_resources.get("paper_count"),
                "chunk_count": bm25_resources.get("chunk_count"),
            },
        }
        if normalized_protocol == "P2":
            base_payload["rewrite_snapshot"] = rewrite_snapshot
        if not plan["available"]:
            elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000
            base_payload.update(
                {
                    "status": "failed",
                    "error_type": plan["rewrite_error_type"],
                    "error": plan["rewrite_error"],
                    "candidate_count": 0,
                    "candidates": [],
                    "direct_top5": [],
                    "elapsed_ms": elapsed_ms,
                    "channel_status": {},
                }
            )
        else:
            query = plan["query"]
            timings: dict[str, float] = {}
            dense_hits: list[dict[str, Any]] = []
            dense_error: Exception | None = None
            dense_started = time.perf_counter_ns()
            try:
                if retriever is None and retriever_error is None:
                    try:
                        retriever = PaperRetriever(
                            Path(dense_dir),
                            store_options,
                            model_dir=model_dir,
                        )
                    except Exception as error:
                        retriever_error = error
                if retriever_error is not None:
                    raise retriever_error
                assert retriever is not None
                dense_result = retriever.search_timed(query)
                dense_hits = dense_result["hits"]
                timings.update(dense_result.get("timings", {}))
            except Exception as error:
                dense_error = error
            dense_elapsed_ms = (
                time.perf_counter_ns() - dense_started
            ) / 1_000_000

            bm25_hits: list[dict[str, Any]] = []
            bm25_error: Exception | None = None
            bm25_started = time.perf_counter_ns()
            bm25_metadata: dict[str, Any] = {}
            try:
                bm25_result = search_bm25(
                    query,
                    limit=CANDIDATES,
                    config_path=Path(config_path),
                    index_path=Path(index_path),
                    manifest_path=Path(manifest_path),
                    chunks_path=Path(chunks_path),
                    chunks_manifest_path=Path(chunks_manifest_path),
                    chunk_config_path=Path(chunk_config_path),
                    metadata_path=Path(metadata_path),
                    text_dir=Path(text_dir),
                )
                if bm25_result["corpus_fingerprint_sha256"] != (
                    dense_resources["corpus_fingerprint_sha256"]
                ):
                    raise ValueError("两路语料版本不一致，请重新加载索引")
                bm25_hits = bm25_result["hits"]
                bm25_metadata = {
                    "tokens": bm25_result["tokens"],
                    "fts_query": bm25_result["fts_query"],
                    "tie_breaking": bm25_result["tie_breaking"],
                }
            except Exception as error:
                bm25_error = error
            bm25_elapsed_ms = (
                time.perf_counter_ns() - bm25_started
            ) / 1_000_000
            timings["bm25_search_ms"] = bm25_elapsed_ms
            timings["total_query_ms"] = (
                time.perf_counter_ns() - started
            ) / 1_000_000

            channel_status = {
                "dense": _channel_payload(
                    hits=dense_hits,
                    error=dense_error,
                    elapsed_ms=dense_elapsed_ms,
                ),
                "bm25": _channel_payload(
                    hits=bm25_hits,
                    error=bm25_error,
                    elapsed_ms=bm25_elapsed_ms,
                ),
            }
            if dense_error is not None and bm25_error is not None:
                elapsed_ms = (
                    time.perf_counter_ns() - started
                ) / 1_000_000
                base_payload.update(
                    {
                        "status": "failed",
                        "error_type": "channels_failed",
                        "error": (
                            "Dense 与 BM25 两路均失败："
                            f"dense={dense_error}；bm25={bm25_error}"
                        ),
                        "candidate_count": 0,
                        "candidates": [],
                        "direct_top5": [],
                        "channel_status": channel_status,
                        "timings_ms": timings,
                        "load_timings_ms": (
                            retriever.load_timings_ms
                            if retriever is not None
                            else None
                        ),
                        "elapsed_ms": elapsed_ms,
                    }
                )
            else:
                fusion_started = time.perf_counter_ns()
                trace = fuse_channel_results(dense_hits, bm25_hits)
                timings["fusion_ms"] = (
                    time.perf_counter_ns() - fusion_started
                ) / 1_000_000
                hits_by_chunk_id: dict[str, dict[str, Any]] = {}
                for hit in [*bm25_hits, *dense_hits]:
                    hits_by_chunk_id.setdefault(hit["chunk_id"], hit)
                for chunk_id, hit in hits_by_chunk_id.items():
                    if "text" not in hit:
                        hit = {**hit, **records_by_id[chunk_id]}
                        hits_by_chunk_id[chunk_id] = hit
                fusion = _fusion_payload(trace, hits_by_chunk_id)
                candidates = fusion["top20"]
                status = (
                    "completed_degraded"
                    if dense_error is not None or bm25_error is not None
                    else (
                        "completed" if candidates else "completed_empty"
                    )
                )
                elapsed_ms = (
                    time.perf_counter_ns() - started
                ) / 1_000_000
                base_payload.update(
                    {
                        "status": status,
                        "error_type": (
                            "channel_failed"
                            if status == "completed_degraded"
                            else None
                        ),
                        "error": (
                            "混合检索有一路通道失败，结果仅供诊断并需重试"
                            if status == "completed_degraded"
                            else None
                        ),
                        "candidate_count": len(candidates),
                        "candidates": candidates,
                        "direct_top5": candidates[:FINAL_DEPTH],
                        "fusion": fusion,
                        "channel_status": channel_status,
                        "channel_metadata": bm25_metadata,
                        "timings_ms": timings,
                        "load_timings_ms": (
                            retriever.load_timings_ms
                            if retriever is not None
                            else None
                        ),
                        "elapsed_ms": elapsed_ms,
                    }
                )

        _append_attempt(
            attempts_path,
            {
                "run_id": run_id,
                "question_id": question["id"],
                "attempt": attempt_number,
                "status": base_payload["status"],
                "error_type": base_payload["error_type"],
                "error": base_payload["error"],
                "elapsed_ms": base_payload["elapsed_ms"],
                "channel_status": base_payload.get("channel_status"),
            },
        )
        _atomic_write_json(result_path, base_payload)
        _atomic_write_json(
            run_dir / "summary.json",
            _summary_payload(
                run_id=run_id,
                run_version=run_version,
                question_set_sha256=question_set_sha256,
                questions=questions,
                resources=resources,
                selection=selection,
                run_dir=run_dir,
                processed_this_run=processed,
                reused_this_run=reused,
                protocol=normalized_protocol,
                rewrite_identity=rewrite_identity,
            ),
        )

    summary = _summary_payload(
        run_id=run_id,
        run_version=run_version,
        question_set_sha256=question_set_sha256,
        questions=questions,
        resources=resources,
        selection=selection,
        run_dir=run_dir,
        processed_this_run=processed,
        reused_this_run=reused,
        protocol=normalized_protocol,
        rewrite_identity=rewrite_identity,
    )
    _atomic_write_json(run_dir / "summary.json", summary)
    return {**summary, "run_dir": str(run_dir)}


def format_hybrid_batch_summary(summary: dict[str, Any]) -> str:
    lines = [
        f"Hybrid 批次运行：{summary['run_id']}",
        f"运行版本：{summary['run_version']}",
        (
            f"计划 {summary['planned']} 题，完成 {summary['completed']}，"
            f"空结果 {summary['empty']}，通道降级 {summary['degraded']}，"
            f"失败 {summary['failed']}，待补 {summary['pending']}；"
            f"本次处理 {summary['processed_this_run']}，"
            f"复用 {summary['reused_this_run']}"
        ),
        f"汇总文件：{Path(summary['run_dir']) / 'summary.json'}",
    ]
    for entry in summary["questions"]:
        line = f"{entry['question_id']}：{entry['status']}"
        if entry.get("error_type"):
            line += f"（{entry['error_type']}）"
        lines.append(line)
        result_path = Path(entry["result_path"])
        if entry["status"] not in _SUCCESS_STATES or not result_path.is_file():
            continue
        result = _read_json_object(result_path, "题目运行结果")
        fusion = result.get("fusion") or {}
        lines.append(
            f"  完整并集 {len(fusion.get('union', []))} 块，"
            f"前20截断 {len(fusion.get('truncated', []))} 块"
        )
        for candidate in result.get("direct_top5", []):
            ranks = candidate["channel_ranks"]
            contributions = candidate["channel_contributions"]
            snippet = " ".join(str(candidate.get("snippet", "")).split())
            if len(snippet) > 120:
                snippet = snippet[:120] + "…"
            lines.append(
                f"  {candidate['rank']}. {candidate['chunk_id']} "
                f"({candidate['paper_id']} 第 {candidate['line_start']}-"
                f"{candidate['line_end']} 行，"
                f"RRF={candidate['fusion_score']:.9f}，"
                f"dense={ranks['dense']}/"
                f"{contributions['dense']:.9f}，"
                f"bm25={ranks['bm25']}/"
                f"{contributions['bm25']:.9f})"
            )
            if snippet:
                lines.append(f"     {snippet}")
    return "\n".join(lines)
