"""复用直接检索候选快照的配对重排批次。"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from myagent.chunk_store import DEFAULT_CHUNKS_PATH, load_chunk_records
from myagent.corpus import PROJECT_ROOT
from myagent.rerank import PairScoreCache
from myagent.runtime import runtime_payload


SCHEMA_VERSION = 1
RUNNER_VERSION = "retrieval-rerank-batch-v1"
CANDIDATE_DEPTH = 20
FINAL_DEPTH = 5
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "runs" / "retrieval"
DEFAULT_CACHE_DIR = PROJECT_ROOT / ".cache" / "rerank"
_BASE_METHODS = {"bm25", "dense", "hybrid"}
_QUESTION_ID_RE = re.compile(r"^(?P<prefix>[A-Za-z]+)-(?P<number>\d+)$")


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    ).encode("utf-8")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _read_json_object(path: Path, description: str) -> dict[str, Any]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{description}不是合法 JSON：{path}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{description}必须是 JSON 对象：{path}")
    return payload


def _question_id_key(question_id: str) -> tuple[Any, ...]:
    match = _QUESTION_ID_RE.fullmatch(question_id)
    if match:
        return (
            match.group("prefix"),
            int(match.group("number")),
            question_id,
        )
    return (question_id, -1, question_id)


def _in_range(
    question_id: str, from_id: str | None, to_id: str | None
) -> bool:
    key = _question_id_key(question_id)
    if from_id is not None and key < _question_id_key(from_id):
        return False
    if to_id is not None and key > _question_id_key(to_id):
        return False
    return True


def _source_result_path(source_run_dir: Path, entry: Mapping[str, Any]) -> Path:
    question_id = str(entry.get("question_id") or "").strip()
    if not question_id:
        raise ValueError("源运行摘要含空题号")
    raw = entry.get("result_path")
    candidates: list[Path] = []
    if isinstance(raw, str) and raw.strip():
        path = Path(raw)
        if path.is_absolute():
            candidates.append(path)
        candidates.append(source_run_dir / path)
        if path.parent.name.lower() == "questions":
            candidates.append(source_run_dir / "questions" / path.name)
    candidates.append(source_run_dir / "questions" / f"{question_id}.json")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[-1]


def _load_source_run(source_run_dir: Path) -> dict[str, Any]:
    source_run_dir = Path(source_run_dir)
    summary_path = source_run_dir / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"直接检索批次摘要不存在：{summary_path}")
    summary = _read_json_object(summary_path, "直接检索批次摘要")
    method = str(summary.get("method") or "").strip().lower()
    if method not in _BASE_METHODS:
        raise ValueError(
            "重排输入必须是未重排的 BM25、Dense 或 Hybrid 批次，"
            f"实际 method={method!r}"
        )
    protocol = str(summary.get("protocol") or "").strip().upper()
    if protocol not in {"P1", "P2"}:
        raise ValueError(f"源批次协议无效：{protocol!r}")
    questions = summary.get("questions")
    if not isinstance(questions, list):
        raise ValueError("源批次摘要缺少 questions 列表")
    return {
        "summary": summary,
        "summary_path": summary_path,
        "summary_sha256": _file_sha256(summary_path),
        "method": method,
        "protocol": protocol,
        "questions": questions,
    }


def _validate_candidates(
    result: Mapping[str, Any],
    chunk_records_by_id: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    raw = result.get("candidates")
    if not isinstance(raw, list):
        raise ValueError(
            f"源结果 {result.get('question_id')} 的 candidates 必须是列表"
        )
    if len(raw) > CANDIDATE_DEPTH:
        raise ValueError(
            f"源结果 {result.get('question_id')} 超过 {CANDIDATE_DEPTH} 个候选"
        )
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    for position, item in enumerate(raw, start=1):
        if not isinstance(item, Mapping):
            raise ValueError("候选必须是 JSON 对象")
        chunk_id = item.get("chunk_id")
        text = item.get("text")
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError("候选缺少 chunk_id")
        if chunk_id in seen:
            raise ValueError(f"源候选含重复块 ID：{chunk_id}")
        seen.add(chunk_id)
        chunk_record = chunk_records_by_id.get(chunk_id)
        if chunk_record is not None:
            text = chunk_record.get("text")
            canonical_sha256 = chunk_record.get("text_sha256")
        else:
            text = item.get("text")
            canonical_sha256 = None
        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"候选 {chunk_id} 缺少可重排正文，且无法从当前块库回查"
            )
        actual_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
        declared = item.get("text_sha256")
        if declared is not None and declared != actual_sha256:
            raise ValueError(
                f"候选 {chunk_id} 的正文字段与 text_sha256 不一致"
            )
        if (
            canonical_sha256 is not None
            and canonical_sha256 != actual_sha256
        ):
            raise ValueError(f"块库 {chunk_id} 的正文摘要异常")
        declared_chars = item.get("text_chars")
        if declared_chars is not None and declared_chars != len(text):
            raise ValueError(f"候选 {chunk_id} 的 text_chars 与正文不一致")
        normalized = dict(item)
        normalized["rank"] = position
        normalized["text"] = text
        normalized["text_sha256"] = actual_sha256
        candidates.append(normalized)
    return candidates


def _validate_scores(
    scored: Mapping[str, Any], expected: int
) -> tuple[list[float], list[dict[str, Any]], dict[str, Any]]:
    raw_scores = scored.get("scores")
    if not isinstance(raw_scores, list) or len(raw_scores) != expected:
        raise ValueError("重排器返回的分数数量与请求配对数不一致")
    scores: list[float] = []
    for value in raw_scores:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("重排器返回了非数值分数")
        score = float(value)
        if not math.isfinite(score):
            raise ValueError("重排器返回了非有限分数")
        scores.append(score)
    raw_records = scored.get("token_records", [])
    if not isinstance(raw_records, list) or (
        raw_records and len(raw_records) != expected
    ):
        raise ValueError("重排器返回的 token 记录数量不一致")
    records = [dict(record) for record in raw_records if isinstance(record, Mapping)]
    stats = {
        "batch_size": scored.get("batch_size"),
        "actual_max_length": scored.get("actual_max_length"),
        "truncated_count": scored.get("truncated_count", 0),
        "token_records": records,
    }
    return scores, records, stats


def _rank_candidates(
    candidates: Sequence[dict[str, Any]], scores: Sequence[float]
) -> list[dict[str, Any]]:
    scored = []
    for original, score in zip(candidates, scores):
        item = dict(original)
        item["original_rank"] = original["rank"]
        item["rerank_score"] = score
        scored.append(item)
    scored.sort(
        key=lambda item: (
            -float(item["rerank_score"]),
            int(item["original_rank"]),
        )
    )
    for rank, item in enumerate(scored, start=1):
        item["reranked_rank"] = rank
        item["rank"] = int(item["original_rank"])
    return scored


def compare_rerank_cache(
    candidates: Sequence[dict[str, Any]],
    *,
    query: str,
    reranker: Any,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> dict[str, Any]:
    """在同一候选快照上比较关闭缓存、冷填充和命中缓存。"""
    normalized = _validate_candidates(
        {"candidates": list(candidates)},
        {},
    )

    def run_condition(
        cache: PairScoreCache | None, cache_mode: str
    ) -> dict[str, Any]:
        started = time.perf_counter_ns()
        scores, stats = _score_candidates(
            normalized,
            query=query,
            reranker=reranker,
            cache=cache,
            cache_mode=cache_mode,
        )
        ranked = _rank_candidates(normalized, scores)
        return {
            **stats,
            "elapsed_ms": (
                time.perf_counter_ns() - started
            ) / 1_000_000,
            "ranked_chunk_ids": [
                item["chunk_id"] for item in ranked
            ],
            "ranked_scores": [
                float(item["rerank_score"]) for item in ranked
            ],
            "top5_chunk_ids": [
                item["chunk_id"] for item in ranked[:FINAL_DEPTH]
            ],
        }

    disabled = run_condition(None, "disabled")
    cache_parent = Path(cache_dir)
    cache_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="cache-compare-", dir=cache_parent
    ) as temporary_cache:
        with PairScoreCache(
            Path(temporary_cache),
            cache_identity=(
                getattr(reranker, "cache_identity", None)
                or getattr(reranker, "identity", {})
            ),
        ) as cache:
            cold = run_condition(cache, "fill")
            warm = run_condition(cache, "fill")
    conditions = {
        "disabled": disabled,
        "cold_fill": cold,
        "warm_hit": warm,
    }
    baseline_ids = disabled["ranked_chunk_ids"]
    baseline_scores = disabled["ranked_scores"]
    score_differences = [
        abs(left - right)
        for left, right in zip(
            baseline_scores, cold["ranked_scores"]
        )
    ] + [
        abs(left - right)
        for left, right in zip(
            baseline_scores, warm["ranked_scores"]
        )
    ]
    return {
        "query": query,
        "conditions": conditions,
        "ranking_identical": all(
            condition["ranked_chunk_ids"] == baseline_ids
            for condition in conditions.values()
        ),
        "top5_identical": all(
            condition["top5_chunk_ids"]
            == disabled["top5_chunk_ids"]
            for condition in conditions.values()
        ),
        "max_score_abs_difference": max(
            score_differences, default=0.0
        ),
    }


def _score_candidates(
    candidates: Sequence[dict[str, Any]],
    *,
    query: Any,
    reranker: Any,
    cache: PairScoreCache | None,
    cache_mode: str,
) -> tuple[list[float], dict[str, Any]]:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("源检索结果缺少有效查询")
    resolved: list[float | None] = [None] * len(candidates)
    missing_positions: list[int] = []
    cache_hits = 0
    if cache is not None:
        for position, candidate in enumerate(candidates):
            cached = cache.lookup(
                query=query,
                chunk_id=candidate["chunk_id"],
                text_sha256=candidate["text_sha256"],
            )
            if cached is None:
                missing_positions.append(position)
            else:
                resolved[position] = cached
                cache_hits += 1
    else:
        missing_positions = list(range(len(candidates)))

    inference_ms = 0.0
    scored_stats: dict[str, Any] = {
        "batch_size": getattr(reranker, "batch_size", None),
        "actual_max_length": None,
        "truncated_count": 0,
        "token_records": [],
    }
    if missing_positions:
        pairs = [
            {
                "query": query,
                "chunk_id": candidates[position]["chunk_id"],
                "text": candidates[position]["text"],
                "text_sha256": candidates[position]["text_sha256"],
            }
            for position in missing_positions
        ]
        model_started = time.perf_counter_ns()
        scored = reranker.score_pairs(pairs)
        scores, _, scored_stats = _validate_scores(scored, len(pairs))
        if cache is not None:
            for position, score in zip(missing_positions, scores):
                candidate = candidates[position]
                cache.store(
                    query=query,
                    chunk_id=candidate["chunk_id"],
                    text_sha256=candidate["text_sha256"],
                    score=score,
                )
        for position, score in zip(missing_positions, scores):
            resolved[position] = score
        inference_ms = (
            time.perf_counter_ns() - model_started
        ) / 1_000_000

    final_scores = [
        float(score)
        for score in resolved
        if score is not None
    ]
    if len(final_scores) != len(candidates):
        raise ValueError("重排后仍有未解析的候选分数")
    requested = len(candidates)
    if requested == 0:
        condition = "not_applicable"
    elif cache_mode == "disabled":
        condition = "disabled"
    elif cache_hits == requested:
        condition = "warm_hit"
    elif cache_hits:
        condition = "partial_fill"
    else:
        condition = "cold_fill"
    stats = {
        "requested_pairs": requested,
        "scored_pairs": len(missing_positions),
        "cache_hits": cache_hits,
        "cache_condition": condition,
        "inference_ms": inference_ms,
        **scored_stats,
    }
    return final_scores, stats


def _run_identity(
    source: Mapping[str, Any],
    reranker: Any,
    *,
    cache_mode: str,
) -> tuple[str, str]:
    identity = {
        "schema_version": SCHEMA_VERSION,
        "runner_version": RUNNER_VERSION,
        "source_run_id": source["summary"].get("run_id"),
        "source_run_version": source["summary"].get("run_version"),
        "protocol": source["protocol"],
        "base_method": source["method"],
        "reranker": getattr(reranker, "identity", None),
        "cache_identity": getattr(reranker, "cache_identity", None),
        "cache_mode": cache_mode,
    }
    digest = _canonical_sha256(identity)
    run_id = (
        f"{source['protocol'].lower()}-{source['method']}-rerank-"
        f"{digest[:12]}"
    )
    return run_id, digest


def _append_attempt(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        )
        handle.write("\n")


def _attempt_count(path: Path, question_id: str) -> int:
    if not path.is_file():
        return 0
    count = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if payload.get("question_id") == question_id:
            count += 1
    return count


def _reuse_result(
    path: Path,
    *,
    run_version: str,
    question_id: str,
    source_result_sha256: str,
) -> bool:
    if not path.is_file():
        return False
    try:
        payload = _read_json_object(path, "已有重排结果")
    except (OSError, ValueError):
        return False
    return (
        payload.get("run_version") == run_version
        and payload.get("question_id") == question_id
        and payload.get("source_result_sha256") == source_result_sha256
        and payload.get("status") in {"completed", "completed_empty"}
    )


def _base_result(
    *,
    source_summary: Mapping[str, Any],
    source_result: Mapping[str, Any],
    source_result_sha256: str,
    run_id: str,
    run_version: str,
    attempt: int,
    reranker: Any,
) -> dict[str, Any]:
    base_method = str(source_summary["method"])
    result = dict(source_result)
    result.update(
        {
            "schema_version": SCHEMA_VERSION,
            "runner_version": RUNNER_VERSION,
            "run_id": run_id,
            "run_version": run_version,
            "method": f"{base_method}_rerank",
            "base_method": base_method,
            "rerank_enabled": True,
            "attempt": attempt,
            "source_run_id": source_summary.get("run_id"),
            "source_run_version": source_summary.get("run_version"),
            "source_result_sha256": source_result_sha256,
            "reranker": getattr(reranker, "identity", None),
        }
    )
    return result


def _summary_payload(
    *,
    source: Mapping[str, Any],
    run_id: str,
    run_version: str,
    run_dir: Path,
    reranker: Any,
    cache_mode: str,
    processed_this_run: int,
    reused_this_run: int,
    question_ids: Sequence[str],
) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    elapsed_values: list[float] = []
    counts = {"completed": 0, "empty": 0, "failed": 0, "pending": 0}
    for question_id in question_ids:
        result_path = run_dir / "questions" / f"{question_id}.json"
        if not result_path.is_file():
            status = "pending"
            error_type = None
        else:
            try:
                payload = _read_json_object(result_path, "重排结果")
            except (OSError, ValueError):
                status = "failed"
                error_type = "corrupt_result"
            else:
                status = str(payload.get("status") or "failed")
                error_type = payload.get("error_type")
                elapsed = payload.get("elapsed_ms")
                if isinstance(elapsed, (int, float)) and not isinstance(
                    elapsed, bool
                ):
                    elapsed_values.append(float(elapsed))
        if status == "completed":
            counts["completed"] += 1
        elif status == "completed_empty":
            counts["empty"] += 1
        elif status == "pending":
            counts["pending"] += 1
        else:
            counts["failed"] += 1
        entries.append(
            {
                "question_id": question_id,
                "status": status,
                "error_type": error_type,
                "result_path": str(result_path),
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "runner_version": RUNNER_VERSION,
        "run_id": run_id,
        "run_version": run_version,
        "protocol": source["protocol"],
        "method": f"{source['method']}_rerank",
        "base_method": source["method"],
        "rerank_enabled": True,
        "source_run": {
            "run_id": source["summary"].get("run_id"),
            "run_version": source["summary"].get("run_version"),
            "summary_path": str(source["summary_path"]),
            "summary_sha256": source["summary_sha256"],
        },
        "reranker": getattr(reranker, "identity", None),
        "cache": {
            "mode": cache_mode,
            "identity": getattr(reranker, "cache_identity", None),
        },
        "warmup": getattr(reranker, "warmup_report", None),
        "runtime": runtime_payload(elapsed_values),
        "index_size_bytes": source["summary"].get("index_size_bytes"),
        "build_elapsed_ms": source["summary"].get("build_elapsed_ms"),
        "rewrite": source["summary"].get("rewrite"),
        "planned": len(question_ids),
        "planned_question_ids": list(question_ids),
        "completed": counts["completed"],
        "empty": counts["empty"],
        "failed": counts["failed"],
        "pending": counts["pending"],
        "processed_this_run": processed_this_run,
        "reused_this_run": reused_this_run,
        "questions": entries,
    }


def run_rerank_batch(
    *,
    source_run_dir: Path,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    cache_mode: str = "fill",
    reranker: Any,
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    from_id: str | None = None,
    to_id: str | None = None,
) -> dict[str, Any]:
    """复用源候选快照进行重排，并按完整身份缓存有效原始分数。"""
    if cache_mode not in {"disabled", "fill"}:
        raise ValueError("cache_mode 只能是 disabled 或 fill")
    source = _load_source_run(Path(source_run_dir))
    chunk_records_path = Path(chunks_path)
    chunk_records_by_id = (
        {
            record["chunk_id"]: record
            for record in load_chunk_records(chunk_records_path)
        }
        if chunk_records_path.is_file()
        else {}
    )
    selected_questions = [
        entry
        for entry in source["questions"]
        if isinstance(entry, Mapping)
        and isinstance(entry.get("question_id"), str)
        and _in_range(entry["question_id"], from_id, to_id)
    ]
    if not selected_questions:
        raise ValueError("没有符合题号范围的重排输入")
    run_id, run_version = _run_identity(
        source, reranker, cache_mode=cache_mode
    )
    run_dir = Path(output_dir) / run_id
    questions_dir = run_dir / "questions"
    questions_dir.mkdir(parents=True, exist_ok=True)
    attempts_path = run_dir / "attempts.jsonl"
    processed = 0
    reused = 0
    question_ids: list[str] = []
    cache: PairScoreCache | None = None
    if cache_mode == "fill":
        cache = PairScoreCache(
            Path(cache_dir),
            cache_identity=(
                getattr(reranker, "cache_identity", None)
                or getattr(reranker, "identity", {})
            ),
        )
    try:
        for entry in selected_questions:
            question_id = str(entry["question_id"])
            question_ids.append(question_id)
            result_path = _source_result_path(Path(source_run_dir), entry)
            if not result_path.is_file():
                raise FileNotFoundError(
                    f"缺少题号 {question_id} 的源检索结果：{result_path}"
                )
            source_result = _read_json_object(result_path, "源检索结果")
            source_result_sha256 = _file_sha256(result_path)
            output_path = questions_dir / f"{question_id}.json"
            if _reuse_result(
                output_path,
                run_version=run_version,
                question_id=question_id,
                source_result_sha256=source_result_sha256,
            ):
                reused += 1
                continue

            processed += 1
            attempt = _attempt_count(attempts_path, question_id) + 1
            started = time.perf_counter_ns()
            result = _base_result(
                source_summary={
                    "method": source["method"],
                    "run_id": source["summary"].get("run_id"),
                    "run_version": source["summary"].get("run_version"),
                },
                source_result=source_result,
                source_result_sha256=source_result_sha256,
                run_id=run_id,
                run_version=run_version,
                attempt=attempt,
                reranker=reranker,
            )
            status = source_result.get("status")
            if status in {"failed", "completed_empty"}:
                result.update(
                    {
                        "reranked_candidates": [],
                        "reranked_top5": [],
                        "final_top5": [],
                        "rerank": {
                            "requested_pairs": 0,
                            "scored_pairs": 0,
                            "cache_hits": 0,
                            "cache_condition": (
                                "not_applicable"
                                if status == "completed_empty"
                                else "source_failed"
                            ),
                            "inference_ms": 0.0,
                            "candidate_set_preserved": True,
                        },
                    }
                )
            else:
                try:
                    candidates = _validate_candidates(
                        source_result, chunk_records_by_id
                    )
                    scores, score_stats = _score_candidates(
                        candidates,
                        query=source_result.get("query"),
                        reranker=reranker,
                        cache=cache,
                        cache_mode=cache_mode,
                    )
                except Exception as error:
                    elapsed_ms = (
                        time.perf_counter_ns() - started
                    ) / 1_000_000
                    result.update(
                        {
                            "status": "failed",
                            "error_type": "rerank_error",
                            "error": f"{type(error).__name__}: {error}",
                            "reranked_candidates": [],
                            "reranked_top5": [],
                            "final_top5": [],
                            "rerank": {
                                "requested_pairs": len(
                                    source_result.get("candidates") or []
                                ),
                                "scored_pairs": 0,
                                "cache_hits": 0,
                                "cache_condition": "failed",
                                "inference_ms": 0.0,
                                "candidate_set_preserved": False,
                            },
                            "elapsed_ms": float(
                                source_result.get("elapsed_ms", 0.0)
                            )
                            + elapsed_ms,
                        }
                    )
                    _append_attempt(
                        attempts_path,
                        {
                            "run_id": run_id,
                            "question_id": question_id,
                            "attempt": attempt,
                            "status": "failed",
                            "error_type": "rerank_error",
                            "error": result["error"],
                            "elapsed_ms": elapsed_ms,
                        },
                    )
                    _atomic_write_json(output_path, result)
                    continue
                ranked = _rank_candidates(candidates, scores)
                candidate_ids = [item["chunk_id"] for item in candidates]
                ranked_ids = [item["chunk_id"] for item in ranked]
                preserved = set(ranked_ids) == set(candidate_ids) and len(
                    ranked_ids
                ) == len(candidate_ids)
                if not preserved:
                    raise ValueError("重排改变了候选块 ID 集合")
                rerank_elapsed_ms = (
                    time.perf_counter_ns() - started
                ) / 1_000_000
                result.update(
                    {
                        "status": (
                            "completed"
                            if candidates
                            else "completed_empty"
                        ),
                        "error_type": None,
                        "error": None,
                        "candidate_count": len(candidates),
                        "candidates": candidates,
                        "direct_top5": candidates[:FINAL_DEPTH],
                        "reranked_candidates": ranked,
                        "reranked_top5": ranked[:FINAL_DEPTH],
                        "final_top5": ranked[:FINAL_DEPTH],
                        "rerank": {
                            **score_stats,
                            "rerank_elapsed_ms": rerank_elapsed_ms,
                            "candidate_set_preserved": preserved,
                            "original_candidate_ids": candidate_ids,
                            "reranked_candidate_ids": ranked_ids,
                            "candidate_snapshot_sha256": _canonical_sha256(
                                [
                                    {
                                        "chunk_id": item["chunk_id"],
                                        "text_sha256": item["text_sha256"],
                                    }
                                    for item in candidates
                                ]
                            ),
                        },
                        "elapsed_ms": float(
                            source_result.get("elapsed_ms", 0.0)
                        )
                        + rerank_elapsed_ms,
                        "timings_ms": {
                            **(source_result.get("timings_ms") or {}),
                            "rerank_inference_ms": score_stats[
                                "inference_ms"
                            ],
                            "rerank_total_ms": rerank_elapsed_ms,
                        },
                    }
                )
            elapsed_ms = (
                time.perf_counter_ns() - started
            ) / 1_000_000
            _append_attempt(
                attempts_path,
                {
                    "run_id": run_id,
                    "question_id": question_id,
                    "attempt": attempt,
                    "status": result["status"],
                    "error_type": result.get("error_type"),
                    "error": result.get("error"),
                    "elapsed_ms": elapsed_ms,
                },
            )
            _atomic_write_json(output_path, result)
    finally:
        if cache is not None:
            cache.close()

    summary = _summary_payload(
        source=source,
        run_id=run_id,
        run_version=run_version,
        run_dir=run_dir,
        reranker=reranker,
        cache_mode=cache_mode,
        processed_this_run=processed,
        reused_this_run=reused,
        question_ids=question_ids,
    )
    _atomic_write_json(run_dir / "summary.json", summary)
    return {**summary, "run_dir": str(run_dir)}


def run_rerank_batches(
    *,
    source_run_dirs: Sequence[Path],
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    cache_mode: str = "fill",
    reranker: Any,
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    from_id: str | None = None,
    to_id: str | None = None,
) -> dict[str, Any]:
    if not source_run_dirs:
        raise ValueError("至少需要一个直接检索批次")
    if hasattr(reranker, "warmup") and getattr(
        reranker, "warmup_report", None
    ) is None:
        reranker.warmup()
    runs = [
        run_rerank_batch(
            source_run_dir=Path(source_run_dir),
            output_dir=Path(output_dir),
            cache_dir=Path(cache_dir),
            cache_mode=cache_mode,
            reranker=reranker,
            chunks_path=chunks_path,
            from_id=from_id,
            to_id=to_id,
        )
        for source_run_dir in source_run_dirs
    ]
    matrix_identity = {
        "schema_version": SCHEMA_VERSION,
        "runner_version": RUNNER_VERSION,
        "runs": [
            {
                "run_id": run["run_id"],
                "run_version": run["run_version"],
                "source_run": run["source_run"],
            }
            for run in runs
        ],
        "reranker": getattr(reranker, "identity", None),
        "cache_mode": cache_mode,
        "from_id": from_id,
        "to_id": to_id,
    }
    matrix_sha256 = _canonical_sha256(matrix_identity)
    matrix_path = (
        Path(output_dir) / f"rerank-matrix-{matrix_sha256[:12]}.json"
    )
    matrix_runtime = runtime_payload([])
    online_summaries = [
        (run.get("runtime") or {}).get("online_elapsed_ms") or {}
        for run in runs
    ]
    online_sample_size = sum(
        int(summary.get("sample_size") or 0)
        for summary in online_summaries
    )
    online_totals = [
        float(summary["total_ms"])
        for summary in online_summaries
        if isinstance(summary.get("total_ms"), (int, float))
    ]
    matrix_runtime["online_elapsed_ms"] = {
        "sample_size": online_sample_size,
        "total_ms": sum(online_totals) if online_totals else None,
        "p50_ms": None,
        "p95_ms": None,
        "note": "跨批次仅汇总样本数与总耗时；分位数见各批次 summary",
    }
    matrix = {
        "schema_version": SCHEMA_VERSION,
        "runner_version": RUNNER_VERSION,
        "matrix_id": f"rerank-matrix-{matrix_sha256[:12]}",
        "matrix_version": matrix_sha256,
        "reranker": getattr(reranker, "identity", None),
        "cache_mode": cache_mode,
        "warmup": getattr(reranker, "warmup_report", None),
        "runtime": matrix_runtime,
        "planned": sum(int(run["planned"]) for run in runs),
        "completed": sum(int(run["completed"]) for run in runs),
        "empty": sum(int(run["empty"]) for run in runs),
        "failed": sum(int(run["failed"]) for run in runs),
        "pending": sum(int(run["pending"]) for run in runs),
        "runs": [
            {
                "run_id": run["run_id"],
                "run_version": run["run_version"],
                "run_dir": run["run_dir"],
                "source_run": run["source_run"],
                "method": run["method"],
                "planned": run["planned"],
                "completed": run["completed"],
                "empty": run["empty"],
                "failed": run["failed"],
                "pending": run["pending"],
            }
            for run in runs
        ],
    }
    _atomic_write_json(matrix_path, matrix)
    return {
        **matrix,
        "matrix_path": str(matrix_path),
        "runs": runs,
    }


def format_rerank_summary(summary: Mapping[str, Any]) -> str:
    lines = [
        f"重排批次：{summary['run_id']}",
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
    return "\n".join(lines)
