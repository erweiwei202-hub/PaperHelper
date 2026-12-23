"""12 道固定查询的 Dense 批量运行，按版本复用索引和在线编码查询。"""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from myagent import hybrid as hybrid_module
from myagent import vector_store as vector_store_module
from myagent.bge import ENCODING, MODEL_DIR
from myagent.chunking import DEFAULT_CONFIG_PATH as DEFAULT_CHUNK_CONFIG_PATH
from myagent.chunk_store import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_STORE_MANIFEST_PATH,
)
from myagent.corpus import (
    DEFAULT_METADATA_PATH,
    DEFAULT_TEXT_DIR,
    PROJECT_ROOT,
)
from myagent.hybrid import PaperRetriever
from myagent.retrieval_batch import (
    CANDIDATE_DEPTH,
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
    _result_matches_question,
    _text_tree_sha256,
    load_batch_questions,
)
from myagent.runtime import runtime_payload
from myagent.vector_store import read_index_manifest, snapshot


RUNNER_VERSION = "retrieval-batch-dense-v1"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "runs" / "retrieval"
_IMPLEMENTATION_PATHS = (
    Path(__file__),
    Path(hybrid_module.__file__),
    Path(vector_store_module.__file__),
)


def _dense_resource_identity(
    *,
    dense_dir: Path,
    model_dir: Path | None,
    chunks_path: Path,
    chunks_manifest_path: Path,
    chunk_config_path: Path,
    metadata_path: Path,
    text_dir: Path,
) -> dict[str, Any]:
    store_options = {
        "chunks_path": chunks_path,
        "manifest_path": chunks_manifest_path,
        "config_path": chunk_config_path,
        "metadata_path": metadata_path,
        "text_dir": text_dir,
    }
    _, version = snapshot(store_options)
    manifest = read_index_manifest(dense_dir, version)
    return {
        "dense_dir": str(dense_dir),
        "dense_index_path": str(Path(dense_dir) / "index.zip"),
        "index_size_bytes": manifest.get("file_bytes"),
        "dense_index_file_bytes": manifest.get("file_bytes"),
        "index_file_sha256": manifest["file_sha256"],
        "dense_index_file_sha256": manifest["file_sha256"],
        "dense_index_manifest_sha256": manifest["manifest_sha256"],
        "dense_index_vector_sha256": manifest["index_sha256"],
        "version_sha256": _canonical_sha256(version),
        "encoder_config_sha256": _canonical_sha256(version["encoder"]),
        "corpus_fingerprint_sha256": version["corpus"],
        "chunks_sha256": version["chunks"],
        "chunk_config_sha256": version["chunk_config"],
        "paper_count": version["paper_count"],
        "chunk_count": version["chunk_count"],
        "chunks_path": str(chunks_path),
        "chunks_file_sha256": _file_sha256(chunks_path),
        "chunks_manifest_path": str(chunks_manifest_path),
        "chunks_manifest_sha256": _file_sha256(chunks_manifest_path),
        "chunk_config_path": str(chunk_config_path),
        "chunk_config_file_sha256": _file_sha256(chunk_config_path),
        "metadata_path": str(metadata_path),
        "metadata_sha256": _file_sha256(metadata_path),
        "text_dir": str(text_dir),
        "text_tree_sha256": _text_tree_sha256(text_dir),
        "model_dir": str(model_dir) if model_dir is not None else str(MODEL_DIR),
        "model": version["encoder"],
    }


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
    protocol: str = "P1",
    rewrite_identity: dict[str, Any] | None = None,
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
        "method": "dense",
        "question_snapshot": question_snapshot,
        "resources": resources,
    }
    if protocol == "P2":
        payload["rewrite"] = rewrite_identity
    digest = _canonical_sha256(payload)
    return (
        f"{protocol.lower()}-dense-{digest[:12]}",
        digest,
        _canonical_sha256(question_snapshot),
    )


def _index_version(resources: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "version_sha256",
        "encoder_config_sha256",
        "chunks_sha256",
        "corpus_fingerprint_sha256",
        "dense_index_manifest_sha256",
        "dense_index_vector_sha256",
        "dense_index_file_sha256",
        "index_file_sha256",
    )
    return {key: resources.get(key) for key in keys}


def _candidate_payload(hit: dict[str, Any], rank: int) -> dict[str, Any]:
    text = str(hit["text"])
    snippet = hit.get("snippet")
    if not isinstance(snippet, str) or not snippet:
        snippet = text[:320] + ("…" if len(text) > 320 else "")
    return {
        "rank": rank,
        "chunk_id": hit["chunk_id"],
        "paper_id": hit["paper_id"],
        "title": hit["title"],
        "section": hit["section"],
        "section_heading_line": hit.get("section_heading_line"),
        "line_start": hit["line_start"],
        "line_end": hit["line_end"],
        "char_start": hit["char_start"],
        "char_end": hit["char_end"],
        "text_sha256": hit["text_sha256"],
        "text_chars": hit.get("text_chars", len(text)),
        "source_path": hit.get("source_path", ""),
        "snippet": snippet,
        "score": float(hit["score"]),
        "source_ranks": hit.get("ranks", {"dense": rank}),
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
    protocol: str = "P1",
    rewrite_identity: dict[str, Any] | None = None,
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
            }
        )
    counts = Counter(statuses.values())
    completed = counts["completed"]
    empty = counts["completed_empty"]
    failed = counts["failed"] + counts.get("corrupt_result", 0)
    pending = counts["pending"]
    summary = {
        "schema_version": SCHEMA_VERSION,
        "runner_version": RUNNER_VERSION,
        "run_id": run_id,
        "run_version": run_version,
        "protocol": protocol,
        "method": "dense",
        "query_source": (
            "standalone_query" if protocol == "P1" else "auto_rewrite"
        ),
        "candidate_depth": CANDIDATE_DEPTH,
        "final_depth": FINAL_DEPTH,
        "question_set_sha256": question_set_sha256,
        "selection": selection,
        "planned": len(questions),
        "planned_question_ids": [question["id"] for question in questions],
        "completed": completed,
        "empty": empty,
        "failed": failed,
        "pending": pending,
        "finished": completed + empty,
        "processed_this_run": processed_this_run,
        "reused_this_run": reused_this_run,
        "status": "complete" if failed == 0 and pending == 0 else "incomplete",
        "index_version": _index_version(resources),
        "corpus_version": {
            "fingerprint_sha256": resources.get("corpus_fingerprint_sha256"),
            "chunks_sha256": resources.get("chunks_sha256"),
            "chunks_manifest_sha256": resources.get("chunks_manifest_sha256"),
            "chunk_config_sha256": resources.get("chunk_config_sha256"),
            "metadata_sha256": resources.get("metadata_sha256"),
            "text_tree_sha256": resources.get("text_tree_sha256"),
            "paper_count": resources.get("paper_count"),
            "chunk_count": resources.get("chunk_count"),
        },
        "model": resources.get("model"),
        "code_version": resources.get("code_version"),
        "implementation_sha256": resources.get("implementation_sha256"),
        "index_size_bytes": resources.get("index_size_bytes"),
        "runtime": runtime_payload(elapsed_values),
        "questions": entries,
    }
    if protocol == "P2":
        summary["rewrite"] = rewrite_identity
    return summary


def run_dense_batch(
    *,
    questions_dir: Path = PROJECT_ROOT / "data" / "retrieval",
    split: str,
    from_id: str | None = None,
    to_id: str | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    dense_dir: Path = PROJECT_ROOT / ".cache" / "dense",
    model_dir: Path | None = None,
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
    resources = _dense_resource_identity(
        dense_dir=Path(dense_dir),
        model_dir=model_dir,
        chunks_path=Path(chunks_path),
        chunks_manifest_path=Path(chunks_manifest_path),
        chunk_config_path=Path(chunk_config_path),
        metadata_path=Path(metadata_path),
        text_dir=Path(text_dir),
    )
    resources["code_version"] = _code_version()
    resources["implementation_sha256"] = _canonical_sha256(
        [_file_sha256(path) for path in _IMPLEMENTATION_PATHS]
    )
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
    store_options = {
        "chunks_path": Path(chunks_path),
        "manifest_path": Path(chunks_manifest_path),
        "config_path": Path(chunk_config_path),
        "metadata_path": Path(metadata_path),
        "text_dir": Path(text_dir),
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
            "method": "dense",
            "question_id": question["id"],
            "split": question["split"],
            "question_version": question["question_version"],
            "question_source_path": str(question["source_path"]),
            "query": plan["query"],
            "query_source": plan["query_source"],
            "candidate_depth": CANDIDATE_DEPTH,
            "final_depth": FINAL_DEPTH,
            "attempt": attempt_number,
            "model": ENCODING,
            "index_version": _index_version(resources),
            "corpus_version": {
                "fingerprint_sha256": resources.get(
                    "corpus_fingerprint_sha256"
                ),
                "chunks_sha256": resources.get("chunks_sha256"),
                "chunks_manifest_sha256": resources.get(
                    "chunks_manifest_sha256"
                ),
                "chunk_config_sha256": resources.get("chunk_config_sha256"),
                "metadata_sha256": resources.get("metadata_sha256"),
                "text_tree_sha256": resources.get("text_tree_sha256"),
                "paper_count": resources.get("paper_count"),
                "chunk_count": resources.get("chunk_count"),
            },
        }
        if normalized_protocol == "P2":
            base_payload["rewrite_snapshot"] = rewrite_snapshot
        try:
            if not plan["available"]:
                raise ValueError(plan["rewrite_error"] or "P2 改写快照不可用")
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
            search_result = retriever.search_timed(
                plan["query"]
            )
            hits = search_result["hits"]
            chunk_ids = [hit["chunk_id"] for hit in hits]
            if len(chunk_ids) != len(set(chunk_ids)):
                raise ValueError("Dense 返回了重复块 ID")
            candidates = [
                _candidate_payload(hit, rank)
                for rank, hit in enumerate(
                    hits[:CANDIDATE_DEPTH],
                    start=1,
                )
            ]
            status = "completed" if candidates else "completed_empty"
            elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000
            base_payload.update(
                {
                    "status": status,
                    "error_type": None,
                    "error": None,
                    "candidate_count": len(candidates),
                    "candidates": candidates,
                    "direct_top5": candidates[:FINAL_DEPTH],
                    "elapsed_ms": elapsed_ms,
                    "timings_ms": search_result["timings"],
                    "load_timings_ms": retriever.load_timings_ms,
                    "tie_breaking": (
                        "score 降序；同分保留 FAISS 插入的块库原始顺序"
                    ),
                    "online_encoding": (
                        "仅编码当前查询；论文块只从已发布索引读取"
                    ),
                }
            )
        except Exception as error:
            elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000
            base_payload.update(
                {
                    "status": "failed",
                    "error_type": _classify_error(error),
                    "error": f"{type(error).__name__}: {error}",
                    "candidate_count": 0,
                    "candidates": [],
                    "direct_top5": [],
                    "elapsed_ms": elapsed_ms,
                }
            )
            if not plan["available"]:
                base_payload["error_type"] = "rewrite_unavailable"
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


def format_dense_batch_summary(summary: dict[str, Any]) -> str:
    lines = [
        f"Dense 批次运行：{summary['run_id']}",
        f"运行版本：{summary['run_version']}",
        (
            f"计划 {summary['planned']} 题，完成 {summary['completed']}，"
            f"空结果 {summary['empty']}，失败 {summary['failed']}，"
            f"待补 {summary['pending']}；本次处理 "
            f"{summary['processed_this_run']}，复用 "
            f"{summary['reused_this_run']}"
        ),
        f"汇总文件：{Path(summary['run_dir']) / 'summary.json'}",
    ]
    for entry in summary["questions"]:
        line = f"{entry['question_id']}：{entry['status']}"
        if entry.get("error_type"):
            line += f"（{entry['error_type']}）"
        lines.append(line)
        result_path = Path(entry["result_path"])
        if entry["status"] not in {"completed", "completed_empty"}:
            continue
        result = _read_json_object(result_path, "题目运行结果")
        for candidate in result.get("direct_top5", []):
            snippet = " ".join(str(candidate.get("snippet", "")).split())
            if len(snippet) > 120:
                snippet = snippet[:120] + "…"
            lines.append(
                f"  {candidate['rank']}. {candidate['chunk_id']} "
                f"({candidate['paper_id']} 第 {candidate['line_start']}-"
                f"{candidate['line_end']} 行，score={candidate['score']:.6f})"
            )
            if snippet:
                lines.append(f"     {snippet}")
    return "\n".join(lines)
