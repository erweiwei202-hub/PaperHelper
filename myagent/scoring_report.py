"""按统一已审池重放留存排名，生成可追溯的检索评测报告。"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from myagent.review_common import (
    canonical_sha256 as _canonical_sha256,
    normalized_file_sha256,
    read_json_object,
    validate_question_text_fields,
)


MAX_CANDIDATES = 20
FINAL_DEPTH = 5
REPORT_SCHEMA_VERSION = 1
REPORT_VERSION = "retrieval-scoring-report-v1"
VALID_STAGES = ("pilot", "dev", "validation")
SUCCESS_EXECUTION_STATUSES = {"completed", "completed_empty"}


def _ordered_ids(items: Sequence[str], label: str, limit: int) -> list[str]:
    result = [str(item) for item in items]
    if len(result) > limit:
        raise ValueError(f"{label}最多 {limit} 块")
    if len(set(result)) != len(result):
        raise ValueError(f"{label}中的块 ID 不能重复")
    return result


def _covered_facets(
    ids: Sequence[str], reviewed_pool: Mapping[str, Iterable[str]]
) -> set[str]:
    return set().union(*(set(reviewed_pool[key]) for key in ids))


def _dcg(gains: Sequence[float]) -> float:
    return sum(
        gain / math.log2(rank + 1)
        for rank, gain in enumerate(gains, start=1)
    )


def _empty_metrics() -> dict[str, Any]:
    return {
        "facet_recall_at_20": 0.0,
        "facet_recall_at_5": 0.0,
        "complete_evidence_hit_at_5": 0.0,
        "ndcg_at_5": 0.0,
        "first_complete_rank": None,
        "observed_depth": 0,
        "covered_facets_at_20": [],
        "missing_facets_at_20": [],
        "covered_facets_at_5": [],
        "missing_facets_at_5": [],
    }


def score_question_ranking(
    question: Mapping[str, Any],
    reviewed_pool: Mapping[str, Sequence[str]],
    pending_ids: Iterable[str],
    candidate_ids: Sequence[str],
    final_ids: Sequence[str],
    *,
    execution_status: str = "completed",
    error_type: str | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    """对一题的一份原始排名计分；未完成或审核不全时不冒充有效分数。"""
    required = set(question.get("facets", {}))
    if not required:
        raise ValueError("题目没有必需要点")
    candidates = _ordered_ids(candidate_ids, "候选", MAX_CANDIDATES)
    final = _ordered_ids(final_ids, "最终证据", FINAL_DEPTH)
    if not set(final).issubset(candidates):
        raise ValueError("最终证据包含候选集以外的块")
    normalized_pool: dict[str, set[str]] = {}
    for chunk_id, facets in reviewed_pool.items():
        normalized = set(facets)
        if not normalized.issubset(required):
            raise ValueError(f"块 {chunk_id} 含有本题以外的要点")
        normalized_pool[str(chunk_id)] = normalized

    base: dict[str, Any] = {
        "question_id": question.get("id"),
        "required_facets": sorted(required),
        "candidate_ids": candidates,
        "final_ids": final,
        "execution_status": execution_status,
        "error_type": error_type,
        "error": error,
        "pending_ids": sorted(set(map(str, pending_ids))),
    }
    if execution_status not in {"completed", "completed_empty"}:
        return {
            **base,
            "scoring_status": "run_failed",
            **_empty_metrics(),
        }
    if not candidates and not final:
        return {
            **base,
            "scoring_status": "scored_empty",
            **_empty_metrics(),
        }

    reviewed_keys = set(normalized_pool)
    unreviewed = [
        chunk_id for chunk_id in candidates if chunk_id not in reviewed_keys
    ]
    pending = sorted(set(base["pending_ids"]) | set(unreviewed))
    if pending:
        return {
            **base,
            "scoring_status": "pending_review",
            "pending_ids": pending,
            **_empty_metrics(),
            "observed_depth": len(candidates),
        }

    gains = {
        chunk_id: len(facets) / len(required)
        for chunk_id, facets in normalized_pool.items()
    }
    ideal = _dcg(sorted(gains.values(), reverse=True)[:FINAL_DEPTH])
    if ideal <= 0:
        return {
            **base,
            "scoring_status": "missing_ideal_positives",
            **_empty_metrics(),
            "observed_depth": len(candidates),
            "covered_facets_at_20": sorted(
                _covered_facets(candidates, normalized_pool)
            ),
            "missing_facets_at_20": sorted(
                required - _covered_facets(candidates, normalized_pool)
            ),
        }

    covered_20 = _covered_facets(candidates, normalized_pool)
    covered_5 = _covered_facets(final, normalized_pool)
    accumulated: set[str] = set()
    first_complete_rank = None
    for rank, chunk_id in enumerate(candidates, start=1):
        accumulated.update(normalized_pool[chunk_id])
        if accumulated == required:
            first_complete_rank = rank
            break
    final_gains = [gains.get(chunk_id, 0.0) for chunk_id in final]
    return {
        **base,
        "scoring_status": "scored",
        "facet_recall_at_20": len(covered_20) / len(required),
        "facet_recall_at_5": len(covered_5) / len(required),
        "complete_evidence_hit_at_5": float(covered_5 == required),
        "ndcg_at_5": _dcg(final_gains) / ideal,
        "first_complete_rank": first_complete_rank,
        "observed_depth": len(candidates),
        "covered_facets_at_20": sorted(covered_20),
        "missing_facets_at_20": sorted(required - covered_20),
        "covered_facets_at_5": sorted(covered_5),
        "missing_facets_at_5": sorted(required - covered_5),
    }


def _read_json_object(path: Path, description: str) -> dict[str, Any]:
    return read_json_object(Path(path), description)


def _file_sha256(path: Path) -> str | None:
    path = Path(path)
    if not path.is_file():
        return None
    return normalized_file_sha256(path)


def _atomic_write_json(path: Path, payload: Any) -> None:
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
        if temporary_path.exists():
            temporary_path.unlink()


def load_question_catalog(question_root: Path) -> dict[str, dict[str, Any]]:
    """读取开发、验证题目目录，避免把冻结快照重复计入。"""
    question_root = Path(question_root)
    paths: list[Path] = []
    for split in ("dev", "val"):
        directory = question_root / split
        if directory.is_dir():
            paths.extend(sorted(directory.glob("*.json")))
    if not paths and question_root.is_dir():
        paths.extend(sorted(question_root.glob("*.json")))
    catalog: dict[str, dict[str, Any]] = {}
    for path in paths:
        payload = _read_json_object(path, "题目文件")
        question_id = str(payload.get("id", "")).strip()
        if not question_id:
            raise ValueError(f"题目文件缺少 id：{path}")
        validate_question_text_fields(payload, f"题目 {question_id}")
        if question_id in catalog:
            raise ValueError(f"题号重复：{question_id}")
        catalog[question_id] = payload
    return catalog


def _load_annotations(
    annotations: Path | Mapping[str, Any],
) -> dict[str, Any]:
    source_sha256 = None
    if isinstance(annotations, (str, Path)):
        path = Path(annotations)
        payload = _read_json_object(path, "已审池")
        source_sha256 = _file_sha256(path)
    else:
        payload = dict(annotations)
    version = payload.get(
        "annotation_version", payload.get("version")
    )
    if version is None and isinstance(payload.get("questions"), Mapping):
        version = payload.get("annotation_version")
    if "reviewed_pool" in payload:
        reviewed = payload["reviewed_pool"]
    elif isinstance(payload.get("questions"), Mapping):
        reviewed = {
            question_id: item.get("reviewed_pool", {})
            for question_id, item in payload["questions"].items()
        }
    else:
        reviewed = payload
    if not isinstance(reviewed, Mapping):
        raise ValueError("已审池缺少 reviewed_pool")

    def normalize_groups(key: str) -> dict[str, list[str]]:
        raw = payload.get(key, {}) if isinstance(payload, Mapping) else {}
        if isinstance(payload.get("questions"), Mapping):
            raw = {
                question_id: item.get(key, [])
                for question_id, item in payload["questions"].items()
            }
        if not isinstance(raw, Mapping):
            return {}
        return {
            str(question_id): sorted(map(str, ids))
            for question_id, ids in raw.items()
        }

    raw_provenance = payload.get("reviewed_provenance", {})
    if isinstance(payload.get("questions"), Mapping):
        raw_provenance = {
            question_id: item.get("reviewed_provenance", {})
            for question_id, item in payload["questions"].items()
        }
    reviewed_provenance: dict[str, dict[str, dict[str, Any]]] = {}
    if isinstance(raw_provenance, Mapping):
        for question_id, pairs in raw_provenance.items():
            if not isinstance(pairs, Mapping):
                continue
            reviewed_provenance[str(question_id)] = {
                str(chunk_id): dict(metadata)
                for chunk_id, metadata in pairs.items()
                if isinstance(metadata, Mapping)
            }
    actual_human_reviewed = 0
    ai_accepted_pairs = 0
    user_waived_ai_pairs = 0
    ai_agent_adjudicated_pairs = 0
    ai_agent_screen_accepted_pairs = 0
    ai_evidence_review_pairs = 0
    user_confirmed_case_pairs = 0
    for pairs in reviewed_provenance.values():
        for metadata in pairs.values():
            final = metadata.get("final")
            source = metadata.get("final_source")
            if source is None and isinstance(final, Mapping):
                source = final.get("source")
            source_text = str(source or "")
            if source_text.startswith("human_"):
                actual_human_reviewed += 1
            elif source_text == "ai_initial":
                ai_accepted_pairs += 1
            elif source_text == "user_waived_ai":
                user_waived_ai_pairs += 1
            elif source_text == "ai_agent_adjudicated":
                ai_agent_adjudicated_pairs += 1
            elif source_text == "ai_agent_screen_accepted":
                ai_agent_screen_accepted_pairs += 1
            elif source_text == "ai_evidence_review":
                ai_evidence_review_pairs += 1
            elif source_text == "user_confirmed_case":
                user_confirmed_case_pairs += 1

    return {
        "version": version,
        "pool_version": payload.get("pool_version"),
        "source_sha256": source_sha256,
        "reviewed_pool": {
            str(question_id): {
                str(chunk_id): sorted(map(str, facets))
                for chunk_id, facets in pairs.items()
            }
            for question_id, pairs in reviewed.items()
        },
        "pending": normalize_groups("pending"),
        "disputed": normalize_groups("disputed"),
        "reviewed_provenance": reviewed_provenance,
        "actual_human_reviewed_pairs": actual_human_reviewed,
        "ai_accepted_pairs": ai_accepted_pairs,
        "user_waived_ai_pairs": user_waived_ai_pairs,
        "user_ai_waiver": (
            dict(payload["user_ai_waiver"])
            if isinstance(payload.get("user_ai_waiver"), Mapping)
            else None
        ),
        "ai_agent_adjudicated_pairs": ai_agent_adjudicated_pairs,
        "ai_agent_screen_accepted_pairs": ai_agent_screen_accepted_pairs,
        "ai_evidence_review_pairs": ai_evidence_review_pairs,
        "user_confirmed_case_pairs": user_confirmed_case_pairs,
        "ai_agent_labeled_pairs": (
            ai_agent_adjudicated_pairs
            + ai_agent_screen_accepted_pairs
            + ai_evidence_review_pairs
            + user_confirmed_case_pairs
        ),
        "ai_agent_labeling": (
            dict(payload["ai_agent_labeling"])
            if isinstance(payload.get("ai_agent_labeling"), Mapping)
            else None
        ),
    }


def _ordered_chunk_ids(raw: Any, label: str) -> list[str]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError(f"{label}必须是列表")
    result: list[str] = []
    for item in raw:
        if isinstance(item, Mapping):
            chunk_id = item.get("chunk_id", item.get("id"))
        else:
            chunk_id = item
        if not isinstance(chunk_id, str) or not chunk_id:
            raise ValueError(f"{label}含无效块 ID")
        result.append(chunk_id)
    return result


def _extract_ranking(
    result: Mapping[str, Any], *, rerank_enabled: bool = False
) -> tuple[list[str], list[str]]:
    candidates = _ordered_ids(
        _ordered_chunk_ids(result.get("candidates", []), "候选排名"),
        "候选",
        MAX_CANDIDATES,
    )
    final: list[str] | None = None
    for key in (
        "final_top5",
        "reranked_top5",
        "final_candidates",
        "reranked_candidates",
    ):
        if result.get(key) is not None:
            final = _ordered_chunk_ids(result[key], "最终排名")[:FINAL_DEPTH]
            break
    if final is None and isinstance(result.get("rerank"), Mapping):
        rerank = result["rerank"]
        for key in ("top5", "ranked", "candidates"):
            if rerank.get(key) is not None:
                final = _ordered_chunk_ids(
                    rerank[key], "重排最终排名"
                )[:FINAL_DEPTH]
                break
    if final is None and rerank_enabled:
        raise ValueError("重排运行缺少重排后的前五排名")
    if final is None and result.get("direct_top5") is not None:
        final = _ordered_chunk_ids(
            result["direct_top5"], "直接截取前五"
        )[:FINAL_DEPTH]
    if final is None:
        final = candidates[:FINAL_DEPTH]
    final = _ordered_ids(final, "最终证据", FINAL_DEPTH)
    if not set(final).issubset(candidates):
        raise ValueError("重排或直接截取的前五包含候选集以外的块")
    return candidates, final


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _extract_cost(source: Mapping[str, Any]) -> float | None:
    for key in ("cost_usd", "total_cost_usd", "total_cost", "cost"):
        value = _number(source.get(key))
        if value is not None:
            return value
    costs = source.get("costs")
    if isinstance(costs, Mapping):
        for key in ("total_usd", "total", "cost_usd"):
            value = _number(costs.get(key))
            if value is not None:
                return value
    return None


def _config_payload(summary: Mapping[str, Any], run_dir: Path) -> dict[str, Any]:
    rerank = summary.get("rerank", summary.get("reranker"))
    rerank_enabled = bool(
        summary.get("rerank_enabled") is True
        or rerank
        or str(summary.get("method", "")).endswith("_rerank")
    )
    return {
        "run_id": str(summary.get("run_id") or run_dir.name),
        "run_version": summary.get("run_version"),
        "protocol": summary.get("protocol"),
        "method": summary.get("method"),
        "rerank_enabled": rerank_enabled,
        "rerank_model": rerank if isinstance(rerank, Mapping) else None,
        "run_dir": str(run_dir),
    }


def _mean(values: Sequence[float | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    if not present:
        return None
    return sum(present) / len(present)


def _percentile(values: Sequence[float], fraction: float) -> float | None:
    present = sorted(float(value) for value in values)
    if not present:
        return None
    position = (len(present) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return present[lower]
    weight = position - lower
    return present[lower] * (1 - weight) + present[upper] * weight


def _latency_distribution(values: Sequence[float]) -> dict[str, Any]:
    return {
        "sample_size": len(values),
        "p50": _percentile(values, 0.50),
        "p95": _percentile(values, 0.95),
    }


def _first_number(source: Mapping[str, Any], keys: Sequence[str]) -> float | None:
    for key in keys:
        value = _number(source.get(key))
        if value is not None:
            return value
    return None


def _extract_rerank_stats(
    result: Mapping[str, Any], *, rerank_enabled: bool
) -> dict[str, Any] | None:
    raw = result.get("rerank", result.get("rerank_stats"))
    if not isinstance(raw, Mapping):
        if not rerank_enabled:
            return None
        raw = {}
    condition = raw.get("cache_condition", raw.get("cache_state"))
    if not isinstance(condition, str) or not condition.strip():
        condition = "unknown" if rerank_enabled else "not_applicable"
    return {
        "requested_pairs": _first_number(
            raw,
            ("requested_pairs", "requested_pair_count", "pair_count"),
        ),
        "scored_pairs": _first_number(
            raw,
            (
                "scored_pairs",
                "actual_scored_pairs",
                "actual_scored_pair_count",
            ),
        ),
        "cache_hits": _first_number(
            raw, ("cache_hits", "cache_hit_count")
        ),
        "cache_condition": condition,
        "inference_ms": _first_number(
            raw, ("inference_ms", "rerank_elapsed_ms")
        ),
    }


def _extract_stage_timings(result: Mapping[str, Any]) -> dict[str, float]:
    for key in ("stage_timings_ms", "timings_ms", "timings"):
        raw = result.get(key)
        if not isinstance(raw, Mapping):
            continue
        stages: dict[str, float] = {}
        for stage, value in raw.items():
            number = _number(value)
            if number is None and isinstance(value, Mapping):
                number = _first_number(
                    value,
                    ("elapsed_ms", "total_ms", "duration_ms", "ms"),
                )
            if number is not None:
                stages[str(stage)] = number
        if stages:
            return stages
    return {}


def _facet_locations(question: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    locations: dict[str, list[dict[str, Any]]] = {}
    for evidence in question.get("evidence", []):
        if not isinstance(evidence, Mapping):
            continue
        location = {
            "paper_id": evidence.get("paper_id"),
            "start_line": evidence.get("start_line"),
            "end_line": evidence.get("end_line"),
            "quote": evidence.get("quote"),
            "mapped_chunk_ids": evidence.get("mapped_chunk_ids", []),
        }
        for facet in evidence.get("facets", []):
            locations.setdefault(str(facet), []).append(location)
    return locations


def _candidate_locations(result: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    locations: dict[str, dict[str, Any]] = {}
    raw = result.get("candidates", [])
    if not isinstance(raw, list):
        return locations
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        chunk_id = item.get("chunk_id", item.get("id"))
        if not isinstance(chunk_id, str) or not chunk_id:
            continue
        locations[chunk_id] = {
            "paper_id": item.get("paper_id"),
            "title": item.get("title"),
            "section": item.get("section"),
            "line_start": item.get("line_start"),
            "line_end": item.get("line_end"),
            "source_path": item.get("source_path"),
            "text_sha256": item.get("text_sha256"),
            "score": item.get("score"),
        }
    return locations


def _summary_resources(
    summary: Mapping[str, Any],
) -> dict[str, Any]:
    def lookup(paths: Sequence[str]) -> tuple[Any, str | None]:
        for path in paths:
            current: Any = summary
            present = True
            for key in path.split("."):
                if not isinstance(current, Mapping) or key not in current:
                    present = False
                    break
                current = current[key]
            if present and current is not None:
                return current, path
        return None, None

    def evidence(
        source: str | None,
        *,
        missing_reason: str,
        status: str | None = None,
    ) -> dict[str, Any]:
        if source is None:
            return {
                "status": "missing",
                "source": None,
                "reason": missing_reason,
            }
        return {
            "status": status or "available",
            "source": source,
            "reason": None,
        }

    hardware, hardware_source = lookup(
        ("hardware", "runtime.hardware", "resources.hardware")
    )
    if not isinstance(hardware, Mapping) or not hardware:
        hardware = None
        hardware_source = None
    peak_bytes_raw, peak_bytes_source = lookup(
        (
            "peak_working_set_bytes",
            "runtime.peak_working_set_bytes",
            "resources.peak_working_set_bytes",
            "peak_memory_bytes",
            "runtime.peak_memory_bytes",
        )
    )
    peak_mb_raw, peak_mb_source = lookup(
        (
            "peak_memory_mb",
            "peak_rss_mb",
            "runtime.peak_memory_mb",
            "runtime.peak_rss_mb",
        )
    )
    peak_bytes = _number(peak_bytes_raw)
    peak_mb = _number(peak_mb_raw)
    if peak_mb is None and peak_bytes is not None:
        peak_mb = peak_bytes / (1024 * 1024)
    if peak_bytes is None and peak_mb is not None:
        peak_bytes = peak_mb * 1024 * 1024
    peak_source = peak_mb_source or peak_bytes_source
    if peak_source is not None and peak_mb_source is None:
        peak_source = peak_bytes_source
    peak_mb_evidence = evidence(
        peak_source,
        missing_reason="运行摘要未记录峰值内存",
    )
    if (
        peak_mb_evidence["status"] == "available"
        and peak_mb_source is None
        and peak_bytes_source is not None
    ):
        peak_mb_evidence["conversion"] = (
            f"{peak_bytes_source} / 1048576"
        )
    peak_bytes_evidence = evidence(
        peak_bytes_source
        or (
            peak_mb_source
            if peak_mb_source is not None
            else None
        ),
        missing_reason="运行摘要未记录峰值内存字节数",
    )
    if (
        peak_bytes_evidence["status"] == "available"
        and peak_bytes_source is None
        and peak_mb_source is not None
    ):
        peak_bytes_evidence["conversion"] = (
            f"{peak_mb_source} * 1048576"
        )

    index_size_raw, index_size_source = lookup(
        (
            "index_size_bytes",
            "index_bytes",
            "index.file_bytes",
            "index_metadata.file_bytes",
            "resources.index_file_bytes",
            "index_version.index_file_bytes",
            "resource_evidence.index_size_bytes",
        )
    )
    index_size_bytes = _number(index_size_raw)
    build_elapsed_raw, build_elapsed_source = lookup(
        (
            "build_elapsed_ms",
            "build_ms",
            "timings_ms.build_elapsed_ms",
            "timings_ms.build_ms",
            "timings.build_elapsed_ms",
            "timings.build_ms",
            "resources.build_elapsed_ms",
        )
    )
    build_elapsed_ms = _number(build_elapsed_raw)
    if build_elapsed_ms is None:
        build_seconds_raw, build_seconds_source = lookup(
            (
                "timings.build_seconds",
                "timings.index_build_seconds",
                "timings_ms.build_seconds",
            )
        )
        build_seconds = _number(build_seconds_raw)
        if build_seconds is not None:
            build_elapsed_ms = build_seconds * 1000.0
            build_elapsed_source = build_seconds_source

    retrieval_model = summary.get("model")
    reranker_model = summary.get("reranker")
    if reranker_model is None:
        reranker_model = summary.get("rerank")
    rewriter_model = summary.get("rewrite")
    if rewriter_model is None:
        rewriter_model = summary.get("rewriter")
    if isinstance(rewriter_model, Mapping) and rewriter_model.get("model"):
        rewriter_value: Any = rewriter_model.get("model")
    else:
        rewriter_value = rewriter_model
    models = {
        "retrieval": retrieval_model,
        "reranker": reranker_model,
        "rewriter": rewriter_value,
    }
    model_value = models if any(value is not None for value in models.values()) else None
    model_sources = [
        name
        for name, value in models.items()
        if value is not None
    ]
    cost, cost_source = lookup(("costs", "cost"))
    online_elapsed, online_source = lookup(
        ("online_elapsed_ms", "runtime.online_elapsed_ms")
    )

    field_evidence = {
        "hardware": evidence(
            hardware_source,
            missing_reason="运行摘要未记录 hardware 或 runtime.hardware",
        ),
        "peak_memory_mb": peak_mb_evidence,
        "peak_memory_bytes": peak_bytes_evidence,
        "index_size_bytes": evidence(
            index_size_source,
            missing_reason="运行摘要未记录索引文件字节数",
        ),
        "build_elapsed_ms": evidence(
            build_elapsed_source,
            missing_reason="运行摘要未记录建库/建索引耗时",
        ),
        "model": evidence(
            ",".join(model_sources) if model_sources else None,
            missing_reason="运行摘要未记录检索、重排或改写模型身份",
        ),
        "cost": evidence(
            cost_source,
            missing_reason="运行摘要未记录成本字段",
        ),
        "online_elapsed_ms": evidence(
            online_source,
            missing_reason=(
                "运行摘要未内嵌在线耗时；评分报告按逐题 elapsed_ms 聚合"
            ),
        ),
    }
    missing_fields = sorted(
        field
        for field in (
            "hardware",
            "peak_memory_mb",
            "peak_memory_bytes",
            "index_size_bytes",
            "build_elapsed_ms",
            "model",
        )
        if field_evidence[field]["status"] == "missing"
    )
    return {
        "hardware": dict(hardware) if hardware is not None else None,
        "peak_memory_mb": peak_mb,
        "peak_memory_bytes": peak_bytes,
        "index_size_bytes": index_size_bytes,
        "build_elapsed_ms": build_elapsed_ms,
        "model": model_value,
        "cost": cost,
        "online_elapsed_ms": online_elapsed,
        "runtime": summary.get("runtime"),
        "field_evidence": field_evidence,
        "missing_fields": missing_fields,
    }


def _input_identity(inputs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "run_id": item.get("run_id"),
            "run_version": item.get("run_version"),
            "summary_sha256": item.get("summary_sha256"),
            "result_sha256": item.get("result_sha256"),
        }
        for item in inputs
    ]


def _aggregate_timing(
    records: Sequence[Mapping[str, Any]], config: Mapping[str, Any]
) -> dict[str, Any]:
    successful = [
        record
        for record in records
        if record["execution_status"] in SUCCESS_EXECUTION_STATUSES
    ]
    latency_values = [
        float(record["latency_ms"])
        for record in successful
        if record.get("latency_ms") is not None
    ]
    costs = [
        float(record["cost_usd"])
        for record in successful
        if record.get("cost_usd") is not None
    ]
    result: dict[str, Any] = {
        "latency_ms": _latency_distribution(latency_values),
        "stage_timings_ms": {},
        "cost_usd": {
            "sample_size": len(costs),
            "total": sum(costs) if costs else None,
        },
    }
    stage_values: dict[str, list[float]] = {}
    for record in successful:
        for stage, value in (record.get("stage_timings_ms") or {}).items():
            stage_values.setdefault(stage, []).append(float(value))
    result["stage_timings_ms"] = {
        stage: _latency_distribution(values)
        for stage, values in sorted(stage_values.items())
    }
    if not config.get("rerank_enabled"):
        result["rerank"] = None
        return result
    requested = 0.0
    scored = 0.0
    hits = 0.0
    any_requested = False
    any_scored = False
    any_hits = False
    by_condition: dict[str, dict[str, list[float]]] = {}
    for record in successful:
        stats = record.get("rerank_stats") or {}
        status = str(stats.get("cache_condition") or "unknown")
        bucket = by_condition.setdefault(
            status,
            {"latency": [], "inference": []},
        )
        if record.get("latency_ms") is not None:
            bucket["latency"].append(float(record["latency_ms"]))
        if stats.get("inference_ms") is not None:
            bucket["inference"].append(float(stats["inference_ms"]))
        if stats.get("requested_pairs") is not None:
            any_requested = True
            requested += float(stats["requested_pairs"])
        if stats.get("scored_pairs") is not None:
            any_scored = True
            scored += float(stats["scored_pairs"])
        if stats.get("cache_hits") is not None:
            any_hits = True
            hits += float(stats["cache_hits"])
    result["rerank"] = {
        "requested_pairs": requested if any_requested else None,
        "scored_pairs": scored if any_scored else None,
        "cache_hits": hits if any_hits else None,
        "cache_conditions": {
            condition: {
                "sample_size": len(values["latency"]),
                "latency_ms": _latency_distribution(values["latency"]),
                "inference_ms": _latency_distribution(values["inference"]),
            }
            for condition, values in sorted(by_condition.items())
        },
    }
    return result


def _aggregate_records(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    status_counts = Counter(
        record["scoring_status"] for record in records
    )
    valid = [
        record
        for record in records
        if record["scoring_status"] in {"scored", "scored_empty"}
    ]
    scored = [
        record for record in valid if record["scoring_status"] == "scored"
    ]
    rank_distribution = Counter(
        str(record["first_complete_rank"])
        for record in scored
        if record["first_complete_rank"] is not None
    )
    observed_depths = Counter(
        str(record["observed_depth"]) for record in valid
    )
    covered_count = sum(
        record["first_complete_rank"] is not None for record in valid
    )
    return {
        "planned": len(records),
        "valid_count": len(valid),
        "scoring_status_counts": dict(status_counts),
        "metrics": {
            "facet_recall_at_20": _mean(
                [record.get("facet_recall_at_20") for record in valid]
            ),
            "facet_recall_at_5": _mean(
                [record.get("facet_recall_at_5") for record in valid]
            ),
            "complete_evidence_hit_at_5": _mean(
                [
                    record.get("complete_evidence_hit_at_5")
                    for record in valid
                ]
            ),
            "ndcg_at_5": _mean(
                [record.get("ndcg_at_5") for record in valid]
            ),
        },
        "first_complete_rank": {
            "sample_size": len(valid),
            "covered_count": covered_count,
            "uncovered_count": len(valid) - covered_count,
            "distribution": dict(sorted(rank_distribution.items())),
            "observed_depths": dict(sorted(observed_depths.items())),
        },
    }


def _group_aggregates(
    records: Sequence[dict[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    grouped: dict[str, dict[str, dict[str, Any]]] = {
        "type": {},
        "paper_hint": {},
    }
    for field in grouped:
        values = sorted(
            {str(record["question"].get(field, "unknown")) for record in records}
        )
        for value in values:
            selected = [
                record
                for record in records
                if str(record["question"].get(field, "unknown")) == value
            ]
            grouped[field][value] = _aggregate_records(selected)
    return grouped


def _pair_metric_direction(
    left_value: float | None, right_value: float | None
) -> str | None:
    if left_value is None or right_value is None:
        return None
    delta = right_value - left_value
    if abs(delta) <= 1e-12:
        return "tied"
    return "improved" if delta > 0 else "regressed"


def _timing_condition(record: Mapping[str, Any]) -> str:
    config = record.get("config") or {}
    if not config.get("rerank_enabled"):
        return "not_applicable"
    stats = record.get("rerank_stats") or {}
    return str(stats.get("cache_condition") or "unknown")


def _paired_timing(
    common: Sequence[str],
    left_records: Mapping[str, Mapping[str, Any]],
    right_records: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    matched: list[str] = []
    unmatched: dict[str, dict[str, str]] = {}
    for question_id in common:
        left_condition = _timing_condition(left_records[question_id])
        right_condition = _timing_condition(right_records[question_id])
        if left_condition == right_condition:
            matched.append(question_id)
        else:
            unmatched[question_id] = {
                "left": left_condition,
                "right": right_condition,
            }
    latency_pairs = [
        (
            float(left_records[question_id]["latency_ms"]),
            float(right_records[question_id]["latency_ms"]),
        )
        for question_id in matched
        if left_records[question_id].get("latency_ms") is not None
        and right_records[question_id].get("latency_ms") is not None
    ]
    left_latencies = _latency_distribution(
        [left_value for left_value, _ in latency_pairs]
    )
    right_latencies = _latency_distribution(
        [right_value for _, right_value in latency_pairs]
    )
    cost_pairs = [
        (
            float(left_records[question_id]["cost_usd"]),
            float(right_records[question_id]["cost_usd"]),
        )
        for question_id in matched
        if left_records[question_id].get("cost_usd") is not None
        and right_records[question_id].get("cost_usd") is not None
    ]
    left_cost = sum(left_value for left_value, _ in cost_pairs)
    right_cost = sum(right_value for _, right_value in cost_pairs)
    return {
        "matched_question_ids": matched,
        "unmatched": unmatched,
        "latency_ms": {
            "sample_size": len(latency_pairs),
            "left": left_latencies,
            "right": right_latencies,
            "delta_p50": (
                right_latencies["p50"] - left_latencies["p50"]
                if right_latencies["p50"] is not None
                and left_latencies["p50"] is not None
                else None
            ),
            "delta_p95": (
                right_latencies["p95"] - left_latencies["p95"]
                if right_latencies["p95"] is not None
                and left_latencies["p95"] is not None
                else None
            ),
        },
        "cost_usd": {
            "sample_size": len(cost_pairs),
            "left_total": left_cost if cost_pairs else None,
            "right_total": right_cost if cost_pairs else None,
            "delta_total": right_cost - left_cost if cost_pairs else None,
        },
    }


def _build_pair_comparisons(
    configs: Sequence[Mapping[str, Any]],
    flat_results: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    by_run: dict[str, dict[str, Mapping[str, Any]]] = {
        str(config["run_id"]): {} for config in configs
    }
    for record in flat_results:
        by_run[str(record["config"]["run_id"])][
            str(record["question_id"])
        ] = record
    comparisons: list[dict[str, Any]] = []
    metric_names = (
        "complete_evidence_hit_at_5",
        "facet_recall_at_5",
        "facet_recall_at_20",
        "ndcg_at_5",
    )
    valid_statuses = {"scored", "scored_empty"}
    for left_index, left in enumerate(configs):
        for right in configs[left_index + 1:]:
            left_id = str(left["run_id"])
            right_id = str(right["run_id"])
            left_records = by_run[left_id]
            right_records = by_run[right_id]
            planned_ids = sorted(
                set(left.get("planned_question_ids", []))
                | set(right.get("planned_question_ids", []))
            )
            common = sorted(
                question_id
                for question_id in set(left_records) & set(right_records)
                if left_records[question_id]["scoring_status"]
                in valid_statuses
                and right_records[question_id]["scoring_status"]
                in valid_statuses
            )
            unpaired: dict[str, dict[str, str]] = {}
            for question_id in planned_ids:
                if question_id in common:
                    continue
                unpaired[question_id] = {
                    "left": (
                        str(left_records[question_id]["scoring_status"])
                        if question_id in left_records
                        else "not_planned"
                    ),
                    "right": (
                        str(right_records[question_id]["scoring_status"])
                        if question_id in right_records
                        else "not_planned"
                    ),
                }
            per_question: list[dict[str, Any]] = []
            directions = {
                metric: Counter() for metric in metric_names
            }
            for question_id in common:
                left_record = left_records[question_id]
                right_record = right_records[question_id]
                deltas: dict[str, float | None] = {}
                for metric in metric_names:
                    left_value = left_record.get(metric)
                    right_value = right_record.get(metric)
                    direction = _pair_metric_direction(
                        left_value, right_value
                    )
                    if direction is not None:
                        directions[metric][direction] += 1
                    deltas[metric] = (
                        float(right_value) - float(left_value)
                        if left_value is not None and right_value is not None
                        else None
                    )
                per_question.append(
                    {
                        "question_id": question_id,
                        "left_metrics": {
                            metric: left_record.get(metric)
                            for metric in metric_names
                        },
                        "right_metrics": {
                            metric: right_record.get(metric)
                            for metric in metric_names
                        },
                        "deltas": deltas,
                        "complete_hit_direction": (
                            _pair_metric_direction(
                                left_record.get(
                                    "complete_evidence_hit_at_5"
                                ),
                                right_record.get(
                                    "complete_evidence_hit_at_5"
                                ),
                            )
                        ),
                    }
                )
            primary = directions["complete_evidence_hit_at_5"]
            gained = [
                item["question_id"]
                for item in per_question
                if item["complete_hit_direction"] == "improved"
            ]
            lost = [
                item["question_id"]
                for item in per_question
                if item["complete_hit_direction"] == "regressed"
            ]
            comparisons.append(
                {
                    "left_run_id": left_id,
                    "right_run_id": right_id,
                    "planned_count": len(planned_ids),
                    "common_valid_count": len(common),
                    "common_valid_question_ids": common,
                    "unpaired_reasons": unpaired,
                    "primary_metric": "complete_evidence_hit_at_5",
                    "improved": primary["improved"],
                    "tied": primary["tied"],
                    "regressed": primary["regressed"],
                    "complete_hits_gained": gained,
                    "complete_hits_lost": lost,
                    "metric_directions": {
                        metric: {
                            "improved": counts["improved"],
                            "tied": counts["tied"],
                            "regressed": counts["regressed"],
                        }
                        for metric, counts in directions.items()
                    },
                    "per_question": per_question,
                    "timing": _paired_timing(
                        common, left_records, right_records
                    ),
                }
            )
    return comparisons


def build_retrieval_report(
    run_dirs: Sequence[Path],
    *,
    question_root: Path,
    annotations: Path | Mapping[str, Any],
    stage: str,
) -> dict[str, Any]:
    """读取留存排名和指定标注版本，逐题重放并生成配置级汇总。"""
    normalized_stage = str(stage).strip().lower()
    if normalized_stage not in VALID_STAGES:
        raise ValueError(
            f"阶段必须为 {', '.join(VALID_STAGES)} 之一"
        )
    if not run_dirs:
        raise ValueError("至少需要一个运行目录")
    catalog = load_question_catalog(Path(question_root))
    annotation = _load_annotations(annotations)
    annotation_content_payload: dict[str, Any] = {
        "reviewed_pool": annotation["reviewed_pool"],
        "pending": annotation["pending"],
        "disputed": annotation["disputed"],
    }
    if annotation.get("reviewed_provenance"):
        annotation_content_payload["reviewed_provenance"] = annotation[
            "reviewed_provenance"
        ]
    annotation_content_sha256 = _canonical_sha256(
        annotation_content_payload
    )
    configs: list[dict[str, Any]] = []
    flat_results: list[dict[str, Any]] = []
    seen_run_ids: set[str] = set()
    implementation_sha256 = _file_sha256(Path(__file__))

    for run_dir in map(Path, run_dirs):
        summary_path = run_dir / "summary.json"
        summary = _read_json_object(summary_path, "运行摘要")
        config = _config_payload(summary, run_dir)
        if config["run_id"] in seen_run_ids:
            raise ValueError(f"运行 ID 重复：{config['run_id']}")
        seen_run_ids.add(config["run_id"])
        summary_cost = _extract_cost(summary)
        planned_ids = list(
            summary.get("planned_question_ids")
            or [item["question_id"] for item in summary.get("questions", [])]
        )
        if not planned_ids:
            raise ValueError(f"运行摘要没有计划题号：{summary_path}")
        records: list[dict[str, Any]] = []
        for question_id in sorted(map(str, planned_ids)):
            if question_id not in catalog:
                raise ValueError(f"题库中找不到运行题号：{question_id}")
            question = catalog[question_id]
            result_path = run_dir / "questions" / f"{question_id}.json"
            result_sha256 = _file_sha256(result_path)
            execution_status = "failed"
            error_type = "missing_result_file"
            error = f"缺少运行结果：{result_path}"
            candidate_ids: list[str] = []
            final_ids: list[str] = []
            if result_path.is_file():
                try:
                    result = _read_json_object(
                        result_path, "题目运行结果"
                    )
                except (OSError, ValueError) as result_error:
                    result = {}
                    execution_status = "failed"
                    error_type = "invalid_result_json"
                    error = str(result_error)
                else:
                    execution_status = str(
                        result.get("status", "failed")
                    )
                    error_type = result.get("error_type")
                    error = result.get("error")
                    if execution_status in SUCCESS_EXECUTION_STATUSES:
                        try:
                            candidate_ids, final_ids = _extract_ranking(
                                result,
                                rerank_enabled=bool(
                                    config["rerank_enabled"]
                                ),
                            )
                        except ValueError as ranking_error:
                            execution_status = "failed"
                            error_type = "invalid_ranking"
                            error = str(ranking_error)
            else:
                result = {}
            reviewed_pool = annotation["reviewed_pool"].get(question_id, {})
            pending_ids = set(annotation["pending"].get(question_id, []))
            pending_ids.update(
                annotation["disputed"].get(question_id, [])
            )
            scored = score_question_ranking(
                question,
                reviewed_pool,
                pending_ids,
                candidate_ids,
                final_ids,
                execution_status=execution_status,
                error_type=error_type,
                error=error,
            )
            record = {
                **scored,
                "question": {
                    "id": question_id,
                    "type": question.get("type"),
                    "paper_hint": question.get("paper_hint"),
                    "paper_ids": question.get("paper_ids", []),
                    "evidence_scope": question.get("evidence_scope"),
                    "requires_numeric": question.get("requires_numeric"),
                    "version": question.get("version"),
                    "standalone_query": question.get("standalone_query"),
                },
                "config": config,
                "result_path": str(result_path),
                "result_sha256": result_sha256,
                "latency_ms": _number(
                    result.get("elapsed_ms")
                    or result.get("total_elapsed_ms")
                ),
                "cost_usd": _extract_cost(result),
                "stage_timings_ms": _extract_stage_timings(result),
                "rerank_stats": _extract_rerank_stats(
                    result,
                    rerank_enabled=bool(config["rerank_enabled"]),
                ),
                "facet_evidence": _facet_locations(question),
                "candidate_locations": _candidate_locations(result),
            }
            records.append(record)
            flat_results.append(record)

        aggregate = _aggregate_records(records)
        timing = _aggregate_timing(records, config)
        if (
            timing["cost_usd"]["sample_size"] == 0
            and summary_cost is not None
        ):
            timing["cost_usd"] = {
                "sample_size": 1,
                "total": summary_cost,
                "basis": "run_summary",
            }
        configs.append(
            {
                **config,
                "planned_question_ids": [
                    record["question_id"] for record in records
                ],
                **{
                    key: value
                    for key, value in aggregate.items()
                    if key != "planned"
                },
                "planned": aggregate["planned"],
                "groups": _group_aggregates(records),
                "resources": _summary_resources(summary),
                **timing,
            }
        )

    report = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "report_version": REPORT_VERSION,
        "implementation_sha256": implementation_sha256,
        "stage": normalized_stage,
        "annotation": {
            "version": annotation["version"],
            "pool_version": annotation["pool_version"],
            "source_sha256": annotation["source_sha256"],
            "content_sha256": annotation_content_sha256,
            "actual_human_reviewed_pairs": annotation[
                "actual_human_reviewed_pairs"
            ],
            "ai_accepted_pairs": annotation["ai_accepted_pairs"],
            "user_waived_ai_pairs": annotation[
                "user_waived_ai_pairs"
            ],
            "user_ai_waiver": annotation["user_ai_waiver"],
            "ai_agent_adjudicated_pairs": annotation[
                "ai_agent_adjudicated_pairs"
            ],
            "ai_agent_screen_accepted_pairs": annotation[
                "ai_agent_screen_accepted_pairs"
            ],
            "ai_evidence_review_pairs": annotation[
                "ai_evidence_review_pairs"
            ],
            "user_confirmed_case_pairs": annotation[
                "user_confirmed_case_pairs"
            ],
            "ai_agent_labeled_pairs": annotation[
                "ai_agent_labeled_pairs"
            ],
            "ai_agent_labeling": annotation["ai_agent_labeling"],
        },
        "inputs": [
            {
                "run_id": config["run_id"],
                "run_version": config["run_version"],
                "run_dir": config["run_dir"],
                "summary_sha256": _file_sha256(
                    Path(config["run_dir"]) / "summary.json"
                ),
                "result_sha256": {
                    record["question_id"]: record["result_sha256"]
                    for record in flat_results
                    if record["config"]["run_id"] == config["run_id"]
                },
            }
            for config in configs
        ],
        "configs": configs,
        "question_results": flat_results,
        "pair_comparisons": _build_pair_comparisons(configs, flat_results),
        "trace": {
            "rankings_replayed": True,
            "ranking_scores_rescaled": False,
            "metric_cache_used": False,
        },
    }
    report["report_id"] = _canonical_sha256(
        {
            "report_version": REPORT_VERSION,
            "implementation_sha256": implementation_sha256,
            "stage": normalized_stage,
            "annotation_version": annotation["version"],
            "pool_version": annotation["pool_version"],
            "annotation_sha256": annotation_content_sha256,
            "inputs": _input_identity(report["inputs"]),
        }
    )
    return report


def write_retrieval_report(
    report: Mapping[str, Any],
    *,
    output_root: Path,
    output: Path | None = None,
) -> dict[str, str]:
    """写入不可变报告目录；同一输入幂等覆盖，新标注版本保留旧目录。"""
    report_id = str(report.get("report_id", ""))
    if not report_id:
        raise ValueError("报告缺少 report_id")
    if output is not None:
        report_path = Path(output)
        report_dir = report_path.parent
        manifest_path = report_dir / f"{report_path.stem}.manifest.json"
    else:
        report_dir = Path(output_root) / f"report-{report_id[:16]}"
        report_path = report_dir / "report.json"
        manifest_path = report_dir / "manifest.json"
        _atomic_write_json(
            report_dir / "question-results.json",
            report.get("question_results", []),
        )
        _atomic_write_json(
            report_dir / "pair-comparisons.json",
            report.get("pair_comparisons", []),
        )
    manifest = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "report_version": report.get("report_version"),
        "report_id": report_id,
        "stage": report.get("stage"),
        "annotation_version": (report.get("annotation") or {}).get(
            "version"
        ),
        "pool_version": (report.get("annotation") or {}).get(
            "pool_version"
        ),
        "inputs": report.get("inputs", []),
        "ranking_inputs_replayed": bool(
            (report.get("trace") or {}).get("rankings_replayed")
        ),
        "report_sha256": _canonical_sha256(report),
    }
    _atomic_write_json(report_path, report)
    _atomic_write_json(manifest_path, manifest)
    return {
        "report_id": report_id,
        "report_path": str(report_path),
        "report_dir": str(report_dir),
        "manifest_path": str(manifest_path),
    }


def format_retrieval_report(report: Mapping[str, Any]) -> str:
    annotation = report.get("annotation") or {}
    lines = [
        (
            f"检索评测报告 {str(report.get('report_id', ''))[:12]}"
            f"（{report.get('stage')}）"
        ),
        (
            f"标注 v{annotation.get('version')}，"
            f"候选池 {annotation.get('pool_version')}"
        ),
    ]
    for config in report.get("configs", []):
        metrics = config.get("metrics") or {}
        first = config.get("first_complete_rank") or {}
        lines.append(
            f"{config.get('run_id')}：计划 {config.get('planned')}，"
            f"有效 {config.get('valid_count')}；"
            f"Complete Hit@5={metrics.get('complete_evidence_hit_at_5')}，"
            f"Facet Recall@5={metrics.get('facet_recall_at_5')}，"
            f"首次完整覆盖 {first.get('covered_count', 0)}，"
            f"未覆盖 {first.get('uncovered_count', 0)}"
        )
    comparisons = report.get("pair_comparisons", [])
    lines.append(f"配对比较 {len(comparisons)} 组")
    return "\n".join(lines)
