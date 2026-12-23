"""正式开发/验证集证据包的四张实验卡分析汇总。"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from myagent.review_common import raw_file_sha256, read_json_object


SCHEMA_VERSION = 1
ANALYSIS_VERSION = "formal-card-analysis-v1"
VALID_SCORING_STATUSES = {"scored", "scored_empty"}
SUCCESS_EXECUTION_STATUSES = {"completed", "completed_empty"}
CONFIG_ORDER = (
    "P1-B",
    "P1-BR",
    "P1-D",
    "P1-DR",
    "P1-H",
    "P1-HR",
    "P2-B",
    "P2-BR",
    "P2-D",
    "P2-DR",
    "P2-H",
    "P2-HR",
)
BASE_LABELS = ("P1-B", "P1-D", "P1-H", "P2-B", "P2-D", "P2-H")


def _read_json(path: Path) -> dict[str, Any]:
    return read_json_object(Path(path), "正式分析输入")


def _config_label(config: Mapping[str, Any]) -> str:
    protocol = str(config.get("protocol") or "").strip().upper()
    method = str(config.get("method") or "").strip().lower()
    rerank = method.endswith("_rerank") or config.get("rerank_enabled") is True
    base_method = method.removesuffix("_rerank")
    code = {"bm25": "B", "dense": "D", "hybrid": "H"}.get(base_method)
    if protocol not in {"P1", "P2"} or code is None:
        raise ValueError(f"无法识别配置：{protocol}-{method}")
    return f"{protocol}-{code}{'R' if rerank else ''}"


def _mean(values: Sequence[float | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    return sum(present) / len(present) if present else None


def _reranker_identity(model: Any) -> dict[str, Any] | None:
    if not isinstance(model, Mapping):
        return None
    result = {
        key: model.get(key)
        for key in (
            "model",
            "conversion_repository",
            "revision",
            "precision",
            "max_length",
            "batch_size",
            "threads",
            "input_format",
            "onnxruntime",
            "tokenizers",
        )
        if model.get(key) is not None
    }
    files = model.get("files")
    if isinstance(files, Mapping):
        model_file = files.get("onnx/model_int8.onnx")
        if isinstance(model_file, Mapping):
            result["model_file"] = {
                "path": "onnx/model_int8.onnx",
                "size": model_file.get("size"),
                "sha256": model_file.get("sha256"),
            }
    return result


def _ordered_chunk_ids(items: Any, label: str) -> list[str]:
    if not isinstance(items, list):
        raise ValueError(f"{label}必须是列表")
    result: list[str] = []
    for item in items:
        chunk_id = item.get("chunk_id") if isinstance(item, Mapping) else item
        if not isinstance(chunk_id, str) or not chunk_id:
            raise ValueError(f"{label}含无效块 ID")
        result.append(chunk_id)
    return result


def first_complete_rank(
    candidate_ids: Sequence[str],
    reviewed_pool: Mapping[str, Sequence[str]],
    required_facets: Sequence[str],
) -> int | None:
    """按给定候选顺序返回第一次覆盖全部必需要点的名次。"""
    required = set(map(str, required_facets))
    accumulated: set[str] = set()
    for rank, chunk_id in enumerate(candidate_ids, start=1):
        accumulated.update(reviewed_pool.get(str(chunk_id), []))
        if accumulated == required:
            return rank
    return None


def _rank_summary(
    records: Sequence[Mapping[str, Any]],
    first_ranks: Mapping[tuple[str, str], int | None],
    run_id: str,
) -> dict[str, Any]:
    valid = [
        record
        for record in records
        if record.get("scoring_status") in VALID_SCORING_STATUSES
    ]
    distribution = Counter(
        str(first_ranks[(run_id, str(record["question_id"]))])
        for record in valid
        if first_ranks[(run_id, str(record["question_id"]))] is not None
    )
    covered = sum(
        first_ranks[(run_id, str(record["question_id"]))] is not None
        for record in valid
    )
    return {
        "sample_size": len(valid),
        "covered_count": covered,
        "uncovered_count": len(valid) - covered,
        "distribution": dict(sorted(distribution.items())),
    }


def _load_report_orders(
    package_dir: Path,
    report: Mapping[str, Any],
    annotations: Mapping[str, Any],
) -> tuple[
    dict[tuple[str, str], list[str]],
    dict[tuple[str, str], int | None],
]:
    records_by_run: dict[str, dict[str, Mapping[str, Any]]] = {}
    for record in report.get("question_results") or []:
        run_id = str((record.get("config") or {}).get("run_id") or "")
        records_by_run.setdefault(run_id, {})[str(record["question_id"])] = record

    orders: dict[tuple[str, str], list[str]] = {}
    first_ranks: dict[tuple[str, str], int | None] = {}
    questions = annotations.get("questions") or {}
    for raw_config in report.get("configs") or []:
        config = raw_config
        label = _config_label(config)
        run_id = str(config["run_id"])
        rerank = bool(config.get("rerank_enabled"))
        run_dir = package_dir / "runs" / "retrieval" / run_id
        for question_id in sorted(records_by_run.get(run_id, {})):
            record = records_by_run[run_id][question_id]
            payload = _read_json(
                run_dir / "questions" / f"{question_id}.json"
            )
            candidates = _ordered_chunk_ids(
                payload.get("candidates", []), f"{label} 原始候选"
            )
            recorded_candidates = list(record.get("candidate_ids") or [])
            if candidates != recorded_candidates:
                raise ValueError(
                    f"证据包中 {label} 的 {question_id} 候选顺序"
                    "与评分记录不一致"
                )
            if rerank:
                order = _ordered_chunk_ids(
                    payload.get("reranked_candidates", []),
                    f"{label} 重排候选",
                )
                if len(order) != len(candidates) or set(order) != set(candidates):
                    raise ValueError(
                        f"证据包中 {label} 的 {question_id} 重排候选集合"
                        "与原始候选不一致"
                    )
            else:
                order = candidates
            orders[(run_id, question_id)] = order
            question_annotation = questions.get(question_id) or {}
            reviewed_pool = question_annotation.get("reviewed_pool") or {}
            computed_rank = first_complete_rank(
                order,
                reviewed_pool,
                record.get("required_facets") or [],
            )
            if not rerank and computed_rank != record.get("first_complete_rank"):
                raise ValueError(
                    f"证据包中 {label} 的 {question_id} 首次完整覆盖位置"
                    "与评分记录不一致"
                )
            first_ranks[(run_id, question_id)] = computed_rank
    return orders, first_ranks


def _config_summary(
    package_dir: Path,
    config: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    first_ranks: Mapping[tuple[str, str], int | None],
) -> dict[str, Any]:
    run_id = str(config["run_id"])
    execution_counts = Counter(
        str(record.get("execution_status") or "failed")
        for record in records
    )
    scoring_counts = Counter(
        str(record.get("scoring_status") or "unknown")
        for record in records
    )
    summary = _read_json(
        package_dir / "runs" / "retrieval" / run_id / "summary.json"
    )
    source = summary.get("source_run") or {}
    return {
        "label": _config_label(config),
        "run_id": run_id,
        "run_version": config.get("run_version"),
        "protocol": config.get("protocol"),
        "method": config.get("method"),
        "rerank_enabled": bool(config.get("rerank_enabled")),
        "code_version": summary.get("code_version"),
        "summary_counts": {
            key: summary.get(key)
            for key in (
                "planned",
                "completed",
                "empty",
                "failed",
                "pending",
            )
            if key in summary
        },
        "planned": len(records),
        "executed": sum(
            execution_counts[status]
            for status in SUCCESS_EXECUTION_STATUSES
        ),
        "completed": execution_counts["completed"],
        "completed_empty": execution_counts["completed_empty"],
        "failed": sum(
            count
            for status, count in execution_counts.items()
            if status not in SUCCESS_EXECUTION_STATUSES
        ),
        "valid_count": sum(
            count
            for status, count in scoring_counts.items()
            if status in VALID_SCORING_STATUSES
        ),
        "scoring_status_counts": dict(sorted(scoring_counts.items())),
        "metrics": config.get("metrics"),
        "first_complete_rank_report_order": config.get(
            "first_complete_rank"
        ),
        "first_complete_rank_ranking_order": _rank_summary(
            records, first_ranks, run_id
        ),
        "latency_ms": config.get("latency_ms"),
        "stage_timings_ms": config.get("stage_timings_ms"),
        "cost_usd": config.get("cost_usd"),
        "rerank": config.get("rerank"),
        "rerank_model": _reranker_identity(config.get("rerank_model")),
        "resources": config.get("resources"),
        "source_run": {
            "run_id": source.get("run_id"),
            "run_version": source.get("run_version"),
            "summary_sha256": source.get("summary_sha256"),
        }
        if source
        else None,
    }


def _pair_summary(
    report: Mapping[str, Any],
    left_label: str,
    right_label: str,
    first_ranks: Mapping[tuple[str, str], int | None],
) -> dict[str, Any]:
    label_to_id = {
        _config_label(config): str(config["run_id"])
        for config in report.get("configs") or []
    }
    left_id = label_to_id[left_label]
    right_id = label_to_id[right_label]
    by_run: dict[str, dict[str, Mapping[str, Any]]] = {}
    for record in report.get("question_results") or []:
        run_id = str((record.get("config") or {}).get("run_id") or "")
        by_run.setdefault(run_id, {})[str(record["question_id"])] = record
    left_records = by_run.get(left_id, {})
    right_records = by_run.get(right_id, {})
    common = sorted(
        question_id
        for question_id in set(left_records) & set(right_records)
        if left_records[question_id].get("scoring_status")
        in VALID_SCORING_STATUSES
        and right_records[question_id].get("scoring_status")
        in VALID_SCORING_STATUSES
    )
    metric_names = (
        "complete_evidence_hit_at_5",
        "facet_recall_at_5",
        "facet_recall_at_20",
        "ndcg_at_5",
    )
    gained: list[str] = []
    lost: list[str] = []
    facet5_improved: list[str] = []
    facet5_regressed: list[str] = []
    facet20_improved: list[str] = []
    facet20_regressed: list[str] = []
    rank_improved: list[str] = []
    rank_regressed: list[str] = []
    rank_became_covered: list[str] = []
    rank_became_uncovered: list[str] = []
    both_uncovered: list[str] = []
    deltas: dict[str, list[float]] = {name: [] for name in metric_names}
    for question_id in common:
        left = left_records[question_id]
        right = right_records[question_id]
        for metric in metric_names:
            deltas[metric].append(
                float(right.get(metric) or 0.0)
                - float(left.get(metric) or 0.0)
            )
        left_hit = float(left.get("complete_evidence_hit_at_5") or 0.0)
        right_hit = float(right.get("complete_evidence_hit_at_5") or 0.0)
        if right_hit > left_hit:
            gained.append(question_id)
        elif right_hit < left_hit:
            lost.append(question_id)
        for metric, improved, regressed in (
            ("facet_recall_at_5", facet5_improved, facet5_regressed),
            ("facet_recall_at_20", facet20_improved, facet20_regressed),
        ):
            left_value = float(left.get(metric) or 0.0)
            right_value = float(right.get(metric) or 0.0)
            if right_value > left_value:
                improved.append(question_id)
            elif right_value < left_value:
                regressed.append(question_id)
        left_rank = first_ranks[(left_id, question_id)]
        right_rank = first_ranks[(right_id, question_id)]
        if left_rank is None and right_rank is not None:
            rank_became_covered.append(question_id)
        elif left_rank is not None and right_rank is None:
            rank_became_uncovered.append(question_id)
        elif left_rank is not None and right_rank is not None:
            if right_rank < left_rank:
                rank_improved.append(question_id)
            elif right_rank > left_rank:
                rank_regressed.append(question_id)
        elif left_rank is None and right_rank is None:
            both_uncovered.append(question_id)
    planned = max(len(left_records), len(right_records))
    return {
        "left": left_label,
        "right": right_label,
        "planned_count": planned,
        "common_valid_count": len(common),
        "unpaired_count": planned - len(common),
        "gained_count": len(gained),
        "tied_count": len(common) - len(gained) - len(lost),
        "lost_count": len(lost),
        "gained_question_ids": gained,
        "lost_question_ids": lost,
        "mean_delta": {
            metric: _mean(values) for metric, values in deltas.items()
        },
        "facet_recall_at_5": {
            "improved_count": len(facet5_improved),
            "tied_count": len(common)
            - len(facet5_improved)
            - len(facet5_regressed),
            "regressed_count": len(facet5_regressed),
            "improved_question_ids": facet5_improved,
            "regressed_question_ids": facet5_regressed,
        },
        "facet_recall_at_20": {
            "improved_count": len(facet20_improved),
            "tied_count": len(common)
            - len(facet20_improved)
            - len(facet20_regressed),
            "regressed_count": len(facet20_regressed),
            "improved_question_ids": facet20_improved,
            "regressed_question_ids": facet20_regressed,
        },
        "first_complete_rank": {
            "improved_count": len(rank_improved),
            "tied_count": len(common)
            - len(rank_improved)
            - len(rank_regressed)
            - len(rank_became_covered)
            - len(rank_became_uncovered)
            - len(both_uncovered),
            "regressed_count": len(rank_regressed),
            "became_covered_count": len(rank_became_covered),
            "became_uncovered_count": len(rank_became_uncovered),
            "both_uncovered_count": len(both_uncovered),
            "improved_question_ids": rank_improved,
            "regressed_question_ids": rank_regressed,
            "became_covered_question_ids": rank_became_covered,
            "became_uncovered_question_ids": rank_became_uncovered,
            "both_uncovered_question_ids": both_uncovered,
        },
    }


def _union_diagnostic(
    report: Mapping[str, Any],
    annotations: Mapping[str, Any],
) -> dict[str, Any]:
    label_to_id = {
        _config_label(config): str(config["run_id"])
        for config in report.get("configs") or []
    }
    by_run: dict[str, dict[str, Mapping[str, Any]]] = {}
    for record in report.get("question_results") or []:
        run_id = str((record.get("config") or {}).get("run_id") or "")
        by_run.setdefault(run_id, {})[str(record["question_id"])] = record
    questions = annotations.get("questions") or {}
    results: dict[str, Any] = {}
    for protocol in ("P1", "P2"):
        b_records = by_run[label_to_id[f"{protocol}-B"]]
        d_records = by_run[label_to_id[f"{protocol}-D"]]
        h_records = by_run[label_to_id[f"{protocol}-H"]]
        rows: dict[str, list[str]] = {
            "union_full": [],
            "union_incomplete": [],
            "fusion_truncated": [],
            "union_full_hybrid_top5_incomplete": [],
            "complementary": [],
            "hybrid_candidate_full": [],
            "hybrid_top5_complete": [],
        }
        sizes: list[int] = []
        for question_id in sorted(b_records):
            b = b_records[question_id]
            d = d_records[question_id]
            h = h_records[question_id]
            required = set(map(str, b.get("required_facets") or []))
            reviewed_pool = (
                (questions.get(question_id) or {}).get("reviewed_pool") or {}
            )

            def covered(ids: Sequence[str]) -> set[str]:
                facets: set[str] = set()
                for chunk_id in ids:
                    facets.update(reviewed_pool.get(str(chunk_id), []))
                return facets

            b_ids = list(b.get("candidate_ids") or [])
            d_ids = list(d.get("candidate_ids") or [])
            h_ids = list(h.get("candidate_ids") or [])
            union_ids: list[str] = []
            seen: set[str] = set()
            for chunk_id in b_ids + d_ids:
                if chunk_id not in seen:
                    seen.add(chunk_id)
                    union_ids.append(chunk_id)
            sizes.append(len(union_ids))
            union_cov = covered(union_ids)
            h_cov = covered(h_ids)
            h5_cov = set(map(str, h.get("covered_facets_at_5") or []))
            if union_cov == required:
                rows["union_full"].append(question_id)
                if h_cov != required:
                    rows["fusion_truncated"].append(question_id)
                if h5_cov != required:
                    rows[
                        "union_full_hybrid_top5_incomplete"
                    ].append(question_id)
                if covered(b_ids) != required and covered(d_ids) != required:
                    rows["complementary"].append(question_id)
            else:
                rows["union_incomplete"].append(question_id)
            if h_cov == required:
                rows["hybrid_candidate_full"].append(question_id)
            if h5_cov == required:
                rows["hybrid_top5_complete"].append(question_id)
        results[protocol] = {
            "union_size": {
                "min": min(sizes) if sizes else None,
                "max": max(sizes) if sizes else None,
                "mean": _mean(sizes),
            },
            "counts": {key: len(value) for key, value in rows.items()},
            "questions": rows,
        }
    return results


def _loss_stages(
    report: Mapping[str, Any],
) -> dict[str, Any]:
    label_to_id = {
        _config_label(config): str(config["run_id"])
        for config in report.get("configs") or []
    }
    by_run: dict[str, dict[str, Mapping[str, Any]]] = {}
    for record in report.get("question_results") or []:
        run_id = str((record.get("config") or {}).get("run_id") or "")
        by_run.setdefault(run_id, {})[str(record["question_id"])] = record
    result: dict[str, Any] = {}
    for label in BASE_LABELS:
        direct = by_run[label_to_id[label]]
        rerank = by_run[label_to_id[label + "R"]]
        stages: dict[str, list[str]] = {
            "empty_results": [],
            "gained_by_rerank": [],
            "lost_by_rerank": [],
            "both_complete": [],
            "candidates_cover_all_but_neither_top5": [],
            "candidates_do_not_cover_all_nonempty": [],
        }
        for question_id in sorted(direct):
            drec = direct[question_id]
            rrec = rerank[question_id]
            required = set(map(str, drec.get("required_facets") or []))
            direct_complete = (
                set(map(str, drec.get("covered_facets_at_5") or []))
                == required
            )
            rerank_complete = (
                set(map(str, rrec.get("covered_facets_at_5") or []))
                == required
            )
            candidate_complete = (
                set(map(str, drec.get("covered_facets_at_20") or []))
                == required
            )
            if not drec.get("candidate_ids") and not rrec.get("candidate_ids"):
                stages["empty_results"].append(question_id)
            elif rerank_complete and not direct_complete:
                stages["gained_by_rerank"].append(question_id)
            elif direct_complete and not rerank_complete:
                stages["lost_by_rerank"].append(question_id)
            elif direct_complete and rerank_complete:
                stages["both_complete"].append(question_id)
            elif candidate_complete:
                stages[
                    "candidates_cover_all_but_neither_top5"
                ].append(question_id)
            else:
                stages[
                    "candidates_do_not_cover_all_nonempty"
                ].append(question_id)
        result[label + "R"] = {
            "direct": label,
            "counts": {key: len(value) for key, value in stages.items()},
            "candidate_stage_gaps": (
                stages["empty_results"]
                + stages["candidates_do_not_cover_all_nonempty"]
            ),
            "questions": stages,
        }
    return result


def _candidate_invariants(
    package_dir: Path,
    report: Mapping[str, Any],
) -> dict[str, Any]:
    label_to_config = {
        _config_label(config): config
        for config in report.get("configs") or []
    }
    checks: list[dict[str, Any]] = []
    reranker_identities: set[str] = set()
    source_code_versions: set[str] = set()
    question_checks = 0
    for label in CONFIG_ORDER:
        config = label_to_config[label]
        if not config.get("rerank_enabled"):
            continue
        run_id = str(config["run_id"])
        run_dir = package_dir / "runs" / "retrieval" / run_id
        summary = _read_json(run_dir / "summary.json")
        source_run = summary.get("source_run") or {}
        source_id = str(source_run.get("run_id") or "")
        source_dir = package_dir / "runs" / "retrieval" / source_id
        source_summary_path = source_dir / "summary.json"
        source_summary = _read_json(source_summary_path)
        source_code_version = source_summary.get("code_version")
        if source_code_version is not None:
            source_code_versions.add(
                json.dumps(
                    source_code_version,
                    ensure_ascii=False,
                    sort_keys=True,
                )
                if isinstance(source_code_version, Mapping)
                else str(source_code_version)
            )
        candidate_set_mismatches: list[str] = []
        order_mismatches: list[str] = []
        reranked_set_mismatches: list[str] = []
        reordered_questions: list[str] = []
        planned_ids = summary.get("planned_question_ids") or []
        question_checks += len(planned_ids)
        for question_id in planned_ids:
            rerank_payload = _read_json(
                run_dir / "questions" / f"{question_id}.json"
            )
            source_payload = _read_json(
                source_dir / "questions" / f"{question_id}.json"
            )
            rerank_candidates = _ordered_chunk_ids(
                rerank_payload.get("candidates", []), "重排原始候选"
            )
            source_candidates = _ordered_chunk_ids(
                source_payload.get("candidates", []), "来源原始候选"
            )
            reranked = _ordered_chunk_ids(
                rerank_payload.get("reranked_candidates", []), "重排候选"
            )
            if set(rerank_candidates) != set(source_candidates):
                candidate_set_mismatches.append(question_id)
            if rerank_candidates != source_candidates:
                order_mismatches.append(question_id)
            if len(reranked) != len(rerank_candidates) or set(reranked) != set(
                rerank_candidates
            ):
                reranked_set_mismatches.append(question_id)
            if reranked != rerank_candidates:
                reordered_questions.append(question_id)
        reranker_identities.add(
            json.dumps(
                summary.get("reranker") or {},
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        checks.append(
            {
                "label": label,
                "run_id": run_id,
                "source_run_id": source_id,
                "source_summary_sha256_match": (
                    source_run.get("summary_sha256")
                    == raw_file_sha256(source_summary_path)
                ),
                "source_code_version": source_code_version,
                "candidate_set_mismatches": candidate_set_mismatches,
                "order_mismatches": order_mismatches,
                "reranked_set_mismatches": reranked_set_mismatches,
                "reordered_question_count": len(reordered_questions),
            }
        )
    return {
        "rerank_config_count": len(checks),
        "question_checks": question_checks,
        "reranker_identity_count": len(reranker_identities),
        "source_code_versions": sorted(source_code_versions),
        "checks": checks,
    }


def _cache_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for config in report.get("configs") or []:
        if not config.get("rerank_enabled"):
            continue
        label = _config_label(config)
        run_id = str(config["run_id"])
        conditions: Counter[str] = Counter()
        for record in report.get("question_results") or []:
            if str((record.get("config") or {}).get("run_id")) != run_id:
                continue
            stats = record.get("rerank_stats") or {}
            conditions[str(stats.get("cache_condition") or "unknown")] += 1
        rerank = config.get("rerank") or {}
        result[label] = {
            "run_id": run_id,
            "requested_pairs": rerank.get("requested_pairs"),
            "scored_pairs": rerank.get("scored_pairs"),
            "cache_hits": rerank.get("cache_hits"),
            "condition_question_counts": dict(sorted(conditions.items())),
            "cache_conditions": rerank.get("cache_conditions"),
            "latency_ms": config.get("latency_ms"),
            "online_elapsed_ms": (config.get("resources") or {}).get(
                "online_elapsed_ms"
            ),
        }
    return result


def build_formal_analysis(package_dir: Path) -> dict[str, Any]:
    """仅凭正式证据包生成卡 0～3 的确定性分析 JSON。"""
    package_dir = Path(package_dir)
    manifest_path = package_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"正式证据包缺少清单：{manifest_path}")
    manifest = _read_json(manifest_path)
    report_rel = (manifest.get("report") or {}).get("report")
    if not report_rel:
        raise ValueError("正式证据包清单缺少评分报告路径")
    report = _read_json(package_dir / report_rel)
    annotation_rel = (manifest.get("review") or {}).get("annotation")
    if not annotation_rel:
        raise ValueError("正式证据包清单缺少标注路径")
    annotations = _read_json(package_dir / annotation_rel)
    _orders, first_ranks = _load_report_orders(
        package_dir, report, annotations
    )

    configs = sorted(
        report.get("configs") or [],
        key=lambda item: CONFIG_ORDER.index(_config_label(item)),
    )
    records_by_run: dict[str, list[Mapping[str, Any]]] = {}
    for record in report.get("question_results") or []:
        run_id = str((record.get("config") or {}).get("run_id") or "")
        records_by_run.setdefault(run_id, []).append(record)

    return {
        "schema_version": SCHEMA_VERSION,
        "analysis_version": ANALYSIS_VERSION,
        "stage": report.get("stage"),
        "report_id": report.get("report_id"),
        "report_version": report.get("report_version"),
        "annotation": report.get("annotation"),
        "configs": [
            _config_summary(
                package_dir,
                config,
                records_by_run.get(str(config["run_id"]), []),
                first_ranks,
            )
            for config in configs
        ],
        "card_1_p1_vs_p2": [
            _pair_summary(
                report, "P1-" + suffix, "P2-" + suffix, first_ranks
            )
            for suffix in ("B", "D", "H", "BR", "DR", "HR")
        ],
        "card_2_pairs": [
            _pair_summary(
                report, protocol + "-" + left, protocol + "-" + right, first_ranks
            )
            for protocol in ("P1", "P2")
            for left, right in (
                ("B", "D"),
                ("D", "H"),
                ("B", "H"),
                ("BR", "DR"),
                ("DR", "HR"),
                ("BR", "HR"),
            )
        ],
        "card_2_union_diagnostic": _union_diagnostic(report, annotations),
        "card_3_pairs": [
            _pair_summary(report, base, base + "R", first_ranks)
            for base in BASE_LABELS
        ],
        "card_3_loss_stages": _loss_stages(report),
        "card_3_candidate_invariants": _candidate_invariants(
            package_dir, report
        ),
        "card_3_cache": _cache_summary(report),
    }


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="仅凭正式证据包生成卡 0～3 分析 JSON"
    )
    parser.add_argument("package_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    analysis = build_formal_analysis(args.package_dir)
    text = json.dumps(analysis, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8", newline="\n")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
