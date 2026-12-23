"""固定重排器的精度、截断、批量与缓存验收工具。"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from myagent.chunk_store import DEFAULT_CHUNKS_PATH, load_chunk_records
from myagent.rerank import CrossEncoderReranker
from myagent.runtime import hardware_payload, peak_working_set_bytes


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"验收输入必须是 JSON 对象：{path}")
    return payload


def _source_result_path(
    run_dir: Path, entry: Mapping[str, Any]
) -> Path:
    question_id = str(entry["question_id"])
    raw = entry.get("result_path")
    candidates: list[Path] = []
    if isinstance(raw, str) and raw:
        path = Path(raw)
        if path.is_absolute():
            candidates.append(path)
        candidates.append(run_dir / path)
        if path.parent.name.lower() == "questions":
            candidates.append(run_dir / "questions" / path.name)
    candidates.append(run_dir / "questions" / f"{question_id}.json")
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"缺少题号 {question_id} 的源结果：{run_dir}"
    )


def load_validation_pairs(
    source_run_dirs: Sequence[Path],
    *,
    question_id: str = "DEV-001",
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    per_run: int = 6,
    max_pairs: int = 12,
) -> list[dict[str, Any]]:
    """从真实留存结果中选择同一题的中英文查询与英文证据配对。"""
    if per_run <= 0 or max_pairs <= 0:
        raise ValueError("每批配对数和总配对数必须大于 0")
    chunk_records = {
        record["chunk_id"]: record
        for record in load_chunk_records(chunks_path)
    }
    pairs: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for run_dir in map(Path, source_run_dirs):
        summary_path = run_dir / "summary.json"
        if not summary_path.is_file():
            continue
        summary = _read_json(summary_path)
        entry = next(
            (
                item
                for item in summary.get("questions", [])
                if isinstance(item, Mapping)
                and item.get("question_id") == question_id
            ),
            None,
        )
        if entry is None:
            continue
        result = _read_json(_source_result_path(run_dir, entry))
        if result.get("status") != "completed":
            continue
        query = result.get("query")
        if not isinstance(query, str) or not query.strip():
            continue
        added = 0
        for candidate in result.get("candidates", []):
            if added >= per_run or len(pairs) >= max_pairs:
                break
            chunk_id = candidate.get("chunk_id")
            if not isinstance(chunk_id, str):
                continue
            record = chunk_records.get(chunk_id)
            text = (
                record.get("text")
                if record is not None
                else candidate.get("text")
            )
            if not isinstance(text, str) or not text.strip():
                continue
            text_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
            declared = candidate.get("text_sha256")
            if declared is not None and declared != text_sha256:
                raise ValueError(f"候选 {chunk_id} 的正文摘要不一致")
            key = (query, chunk_id)
            if key in seen:
                continue
            seen.add(key)
            pairs.append(
                {
                    "query": query,
                    "chunk_id": chunk_id,
                    "text": text,
                    "text_sha256": text_sha256,
                    "source_run_id": result.get("run_id"),
                    "source_protocol": result.get("protocol"),
                }
            )
            added += 1
        if len(pairs) >= max_pairs:
            break
    if not pairs:
        raise ValueError(
            f"无法从源检索结果构造 {question_id} 的真实中英文配对"
        )
    return pairs


def _group_indices(
    pairs: Sequence[Mapping[str, Any]]
) -> list[list[int]]:
    groups: dict[str, list[int]] = {}
    for index, pair in enumerate(pairs):
        groups.setdefault(str(pair["query"]), []).append(index)
    return list(groups.values())


def _rank_group(
    indices: Sequence[int], scores: Sequence[float]
) -> list[int]:
    return sorted(
        indices,
        key=lambda index: (-float(scores[index]), index),
    )


def compare_score_runs(
    pairs: Sequence[Mapping[str, Any]],
    *,
    low_scores: Sequence[float],
    high_scores: Sequence[float],
    low_identity: Mapping[str, Any],
    high_identity: Mapping[str, Any],
) -> dict[str, Any]:
    if len(low_scores) != len(pairs) or len(high_scores) != len(pairs):
        raise ValueError("两组分数数量必须与配对数一致")
    differences = [
        abs(float(low) - float(high))
        for low, high in zip(low_scores, high_scores)
    ]
    rank_order_equal = True
    top5_set_equal = True
    top5_order_equal = True
    changed_top5_queries: list[str] = []
    per_query: list[dict[str, Any]] = []
    rank_changes: list[dict[str, Any]] = []
    for indices in _group_indices(pairs):
        query = str(pairs[indices[0]]["query"])
        low_order = _rank_group(indices, low_scores)
        high_order = _rank_group(indices, high_scores)
        low_rank = {
            pairs[index]["chunk_id"]: rank
            for rank, index in enumerate(low_order, start=1)
        }
        high_rank = {
            pairs[index]["chunk_id"]: rank
            for rank, index in enumerate(high_order, start=1)
        }
        low_ids = [pairs[index]["chunk_id"] for index in low_order]
        high_ids = [pairs[index]["chunk_id"] for index in high_order]
        low_top5 = low_ids[:5]
        high_top5 = high_ids[:5]
        same_rank = low_ids == high_ids
        same_set = set(low_top5) == set(high_top5)
        same_order = low_top5 == high_top5
        rank_order_equal = rank_order_equal and same_rank
        top5_set_equal = top5_set_equal and same_set
        top5_order_equal = top5_order_equal and same_order
        if not same_order:
            changed_top5_queries.append(query)
        for chunk_id in low_ids:
            if low_rank[chunk_id] != high_rank[chunk_id]:
                rank_changes.append(
                    {
                        "query": query,
                        "chunk_id": chunk_id,
                        "low_rank": low_rank[chunk_id],
                        "high_rank": high_rank[chunk_id],
                    }
                )
        per_query.append(
            {
                "query_sha256": hashlib.sha256(
                    query.encode("utf-8")
                ).hexdigest(),
                "pair_count": len(indices),
                "low_ranked_chunk_ids": low_ids,
                "high_ranked_chunk_ids": high_ids,
                "low_top5": low_top5,
                "high_top5": high_top5,
                "rank_order_equal": same_rank,
                "top5_set_equal": same_set,
                "top5_order_equal": same_order,
            }
        )
    return {
        "pair_count": len(pairs),
        "query_count": len({str(pair["query"]) for pair in pairs}),
        "low_precision": dict(low_identity),
        "high_precision": dict(high_identity),
        "score_difference": {
            "max_abs": max(differences, default=0.0),
            "mean_abs": (
                sum(differences) / len(differences)
                if differences
                else 0.0
            ),
        },
        "max_score_abs_difference": max(differences, default=0.0),
        "mean_score_abs_difference": (
            sum(differences) / len(differences)
            if differences
            else 0.0
        ),
        "rank_order_equal": rank_order_equal,
        "top5_set_equal": top5_set_equal,
        "top5_order_equal": top5_order_equal,
        "changed_top5_queries": changed_top5_queries,
        "rank_changes": rank_changes,
        "per_query": per_query,
    }


def check_batch_consistency(
    reranker: CrossEncoderReranker,
    pairs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    normalized = [dict(pair) for pair in pairs]
    batched = reranker.score_pairs(normalized)
    single_scores: list[float] = []
    for pair in normalized:
        single_scores.append(reranker.score_pairs([pair])["scores"][0])
    comparison = compare_score_runs(
        normalized,
        low_scores=batched["scores"],
        high_scores=single_scores,
        low_identity={"mode": "batch", "batch_size": reranker.batch_size},
        high_identity={"mode": "single", "batch_size": 1},
    )
    return {
        "pair_count": len(normalized),
        "batch_size": batched["batch_size"],
        "actual_max_length": batched["actual_max_length"],
        "truncated_count": batched["truncated_count"],
        "max_score_abs_difference": comparison[
            "max_score_abs_difference"
        ],
        "rank_order_equal": comparison["rank_order_equal"],
        "top5_order_equal": comparison["top5_order_equal"],
        "top5_set_equal": comparison["top5_set_equal"],
        "score_comparison": comparison,
    }


def run_truncation_probe(
    reranker: CrossEncoderReranker,
    *,
    query: str,
    document: str,
) -> dict[str, Any]:
    long_document = " ".join([document] * 4)
    feature = reranker.tokenize_pair(query, long_document)
    scored = reranker.score_pairs(
        [{"query": query, "text": long_document}]
    )
    return {
        "method": "repeat-real-evidence-4x-v1",
        "tokenization": feature["record"],
        "score": scored["scores"][0],
        "score_finite": math.isfinite(scored["scores"][0]),
        "scored_actual_max_length": scored["actual_max_length"],
    }


def validation_environment() -> dict[str, Any]:
    return {
        "hardware": hardware_payload(),
        "peak_working_set_bytes": peak_working_set_bytes(),
    }
