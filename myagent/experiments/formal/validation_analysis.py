"""T13 独立验证集证据包的确定性分析汇总。"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from myagent.formal_evidence import (
    load_formal_manifest,
    replay_formal_evidence,
)
from myagent.review_common import (
    canonical_sha256,
    raw_file_sha256,
    read_json_object,
)


SCHEMA_VERSION = 1
ANALYSIS_VERSION = "t13-validation-analysis-v1"
CONFIG_ORDER = ("P1-B", "P1-DR", "P2-H", "P2-HR")
PAIR_ORDER = (
    ("P1-B", "P1-DR"),
    ("P1-B", "P2-H"),
    ("P1-B", "P2-HR"),
    ("P1-DR", "P2-H"),
    ("P1-DR", "P2-HR"),
    ("P2-H", "P2-HR"),
)
VALID_SCORING_STATUSES = {"scored", "scored_empty"}
SUCCESS_EXECUTION_STATUSES = {"completed", "completed_empty"}
METRIC_NAMES = (
    "complete_evidence_hit_at_5",
    "facet_recall_at_5",
    "facet_recall_at_20",
    "ndcg_at_5",
)
PRIMARY_CAUSE_LABELS = {
    "empty_result": "查询未命中或成功空结果（无候选）",
    "initial_recall_gap": "非空结果的前 20 候选未覆盖全部必需要点",
    "fusion_truncation": "BM25∪Dense 并集覆盖全部，但 Hybrid 融合前 20 丢要点",
    "ranking_error": "前 20 候选覆盖全部，但前 5 排序未覆盖全部要点",
}
PRIMARY_CAUSE_CATEGORY = {
    "empty_result": "recall",
    "initial_recall_gap": "recall",
    "fusion_truncation": "fusion",
    "ranking_error": "ranking",
}
SECONDARY_CAUSE_LABELS = {
    "evidence_redundancy": "前 5 内出现支持要点集合完全相同的重复块",
    "chunk_truncation": "原始块在关键要素处截断或相邻重叠块未被召回",
    "query_rewrite_degeneration": "P2 改写丢失论文名/术语或明显误译",
}
SECONDARY_CAUSE_CATEGORY = {
    "evidence_redundancy": "redundancy",
    "chunk_truncation": "chunk",
    "query_rewrite_degeneration": "query",
}
FAILURE_CAUSE_POLICY = {
    "primary_causes": PRIMARY_CAUSE_LABELS,
    "secondary_causes": SECONDARY_CAUSE_LABELS,
    "primary_cause_rule": (
        "只按可观察阶段自动登记一个主因：scored_empty 或无候选→empty_result；"
        "否则先看 covered_facets_at_20 是否覆盖全部要点；"
        "Hybrid 且属于同候选对照的 fusion_truncated 题→fusion_truncation；"
        "其余候选未覆盖→initial_recall_gap；候选已覆盖但前 5 未覆盖→"
        "ranking_error。"
    ),
    "secondary_cause_rule": (
        "次因仅在存在原文、排名或复核证据时登记，不把相关异常写成已证因果；"
        "evidence_redundancy 只在候选已覆盖但排序失败且前 5 有重复要点集合时"
        "自动登记；chunk_truncation 与 query_rewrite_degeneration 仅在验证题"
        "逐例核实后登记，本分析不自动从阶段数组推断。"
    ),
    "not_auto_inferred": (
        "查询错误、分块错误、标注错误与生成错误不能仅凭阶段数组自动判定；"
        "需要原题、原文位置、排名与复核证据逐例登记；生成错误只在完整问答中"
        "判定。"
    ),
    "empty_result_warning": (
        "scored_empty 的 missing_facets_at_5/20 可能为空数组 []，"
        "不能用该空数组判断已覆盖；分析同时记录 covered 与 "
        "uncovered_required_facets。"
    ),
    "categories": {
        "query": (
            "证据支持的 query_rewrite_degeneration"
            "（次因；空结果不自动归因于查询错误）"
        ),
        "chunk": "证据支持的 chunk_truncation（逐例核实登记）",
        "recall": "initial_recall_gap",
        "fusion": "fusion_truncation",
        "ranking": "ranking_error",
        "redundancy": "证据支持的 evidence_redundancy（次因）",
        "annotation": "需原文与复核证据逐例登记，不从阶段自动推断",
        "generation": "本轮不评价完整问答生成",
    },
    "policy": (
        "主因按可观察阶段登记：空结果、初始召回缺口、Hybrid 融合截断、"
        "前 5 排序错误。次因仅在证据可核对时登记；不把候选未覆盖归为重排失败，"
        "也不自动把每个 P2 失败归因于改写退化。"
    ),
}


def _read_json(path: Path) -> dict[str, Any]:
    return read_json_object(Path(path), "T13 分析输入")


def _config_label(config: Mapping[str, Any]) -> str:
    protocol = str(config.get("protocol") or "").strip().upper()
    method = str(config.get("method") or "").strip().lower()
    rerank = method.endswith("_rerank") or config.get("rerank_enabled") is True
    base_method = method.removesuffix("_rerank")
    code = {"bm25": "B", "dense": "D", "hybrid": "H"}.get(base_method)
    if protocol not in {"P1", "P2"} or code is None:
        raise ValueError(f"无法识别配置：{protocol}-{method}")
    return f"{protocol}-{code}{'R' if rerank else ''}"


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


def _covered(ids: Sequence[str], reviewed_pool: Mapping[str, Sequence[str]]) -> set[str]:
    facets: set[str] = set()
    for chunk_id in ids:
        facets.update(map(str, reviewed_pool.get(str(chunk_id), [])))
    return facets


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


def _load_first_complete_ranks(
    package_dir: Path,
    report: Mapping[str, Any],
    annotations: Mapping[str, Any],
) -> dict[tuple[str, str], int | None]:
    records_by_run: dict[str, dict[str, Mapping[str, Any]]] = {}
    for record in report.get("question_results") or []:
        run_id = str((record.get("config") or {}).get("run_id") or "")
        records_by_run.setdefault(run_id, {})[str(record["question_id"])] = record

    first_ranks: dict[tuple[str, str], int | None] = {}
    questions = annotations.get("questions") or {}
    for config in report.get("configs") or []:
        label = _config_label(config)
        run_id = str(config["run_id"])
        rerank = bool(config.get("rerank_enabled"))
        run_dir = package_dir / "runs" / "retrieval" / run_id
        for question_id in sorted(records_by_run.get(run_id, {})):
            record = records_by_run[run_id][question_id]
            payload = _read_json(run_dir / "questions" / f"{question_id}.json")
            candidates = _ordered_chunk_ids(
                payload.get("candidates", []), f"{label} 原始候选"
            )
            if candidates != list(record.get("candidate_ids") or []):
                raise ValueError(
                    f"证据包中 {label} 的 {question_id} 候选顺序与评分记录不一致"
                )
            if rerank:
                order = _ordered_chunk_ids(
                    payload.get("reranked_candidates", []),
                    f"{label} 重排候选",
                )
                if len(order) != len(candidates) or set(order) != set(candidates):
                    raise ValueError(
                        f"证据包中 {label} 的 {question_id} 重排候选集合与原始候选不一致"
                    )
            else:
                order = candidates
            reviewed_pool = (
                (questions.get(question_id) or {}).get("reviewed_pool") or {}
            )
            first_ranks[(run_id, question_id)] = first_complete_rank(
                order,
                reviewed_pool,
                record.get("required_facets") or [],
            )
    return first_ranks


def _compute_union_diagnostic(
    package_dir: Path,
    report: Mapping[str, Any],
    annotations: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    label_to_id = {
        _config_label(config): str(config["run_id"])
        for config in report.get("configs") or []
    }
    by_run: dict[str, dict[str, Mapping[str, Any]]] = {}
    for record in report.get("question_results") or []:
        run_id = str((record.get("config") or {}).get("run_id") or "")
        by_run.setdefault(run_id, {})[str(record["question_id"])] = record
    support_ids = {
        str(run.get("config_label")): str(run["run_id"])
        for run in manifest.get("support_runs") or []
    }
    reviewed_questions = annotations.get("questions") or {}
    result: dict[str, Any] = {}

    p1_b_id = label_to_id["P1-B"]
    p1_d_id = support_ids.get("P1-D")
    p1_rows = {
        key: []
        for key in (
            "union_full",
            "union_incomplete",
            "complementary",
            "fusion_truncated",
        )
    }
    p1_sizes: list[int] = []
    for question_id in sorted(by_run[p1_b_id]):
        b_rec = by_run[p1_b_id][question_id]
        d_payload = _read_json(
            package_dir / "runs" / "retrieval" / str(p1_d_id)
            / "questions" / f"{question_id}.json"
        ) if p1_d_id else {}
        b_ids = list(b_rec.get("candidate_ids") or [])
        d_ids = _ordered_chunk_ids(
            d_payload.get("candidates", []), "P1-D 候选"
        ) if d_payload else []
        union_ids: list[str] = []
        seen: set[str] = set()
        for chunk_id in b_ids + d_ids:
            if chunk_id not in seen:
                seen.add(chunk_id)
                union_ids.append(chunk_id)
        p1_sizes.append(len(union_ids))
        required = set(map(str, b_rec.get("required_facets") or []))
        pool = (
            (reviewed_questions.get(question_id) or {}).get("reviewed_pool") or {}
        )
        if _covered(union_ids, pool) == required:
            p1_rows["union_full"].append(question_id)
            if _covered(b_ids, pool) != required and _covered(d_ids, pool) != required:
                p1_rows["complementary"].append(question_id)
        else:
            p1_rows["union_incomplete"].append(question_id)
    result["P1"] = {
        "source_configs": ["P1-B", "P1-D"],
        "union_size": {
            "min": min(p1_sizes) if p1_sizes else None,
            "max": max(p1_sizes) if p1_sizes else None,
            "mean": sum(p1_sizes) / len(p1_sizes) if p1_sizes else None,
        },
        "counts": {key: len(value) for key, value in p1_rows.items()},
        "questions": p1_rows,
    }

    # P2 只有 Hybrid 计分运行；其 fusion.union 保留了截断前的两路并集。
    p2_h_id = label_to_id["P2-H"]
    p2_rows = {
        key: []
        for key in (
            "union_full",
            "union_incomplete",
            "complementary",
            "fusion_truncated",
        )
    }
    p2_sizes: list[int] = []
    for question_id in sorted(by_run[p2_h_id]):
        record = by_run[p2_h_id][question_id]
        payload = _read_json(
            package_dir / "runs" / "retrieval" / p2_h_id
            / "questions" / f"{question_id}.json"
        )
        fusion = payload.get("fusion") or {}
        union_items = fusion.get("union") or []
        union_ids = _ordered_chunk_ids(union_items, "P2 Hybrid 并集")
        candidate_ids = list(record.get("candidate_ids") or [])
        p2_sizes.append(len(union_ids))
        required = set(map(str, record.get("required_facets") or []))
        pool = (
            (reviewed_questions.get(question_id) or {}).get("reviewed_pool") or {}
        )
        if _covered(union_ids, pool) == required:
            p2_rows["union_full"].append(question_id)
            if _covered(candidate_ids, pool) != required:
                p2_rows["fusion_truncated"].append(question_id)
            bm25_ids = [
                str(item.get("chunk_id"))
                for item in union_items
                if isinstance(item, Mapping)
                and isinstance(item.get("channel_ranks"), Mapping)
                and item["channel_ranks"].get("bm25") is not None
            ]
            dense_ids = [
                str(item.get("chunk_id"))
                for item in union_items
                if isinstance(item, Mapping)
                and isinstance(item.get("channel_ranks"), Mapping)
                and item["channel_ranks"].get("dense") is not None
            ]
            if _covered(bm25_ids, pool) != required and _covered(dense_ids, pool) != required:
                p2_rows["complementary"].append(question_id)
        else:
            p2_rows["union_incomplete"].append(question_id)
    result["P2"] = {
        "source_configs": ["P2-H (fusion.union)"],
        "union_size": {
            "min": min(p2_sizes) if p2_sizes else None,
            "max": max(p2_sizes) if p2_sizes else None,
            "mean": sum(p2_sizes) / len(p2_sizes) if p2_sizes else None,
        },
        "counts": {key: len(value) for key, value in p2_rows.items()},
        "questions": p2_rows,
    }
    return result


def _classify_failures(
    report: Mapping[str, Any],
    annotations: Mapping[str, Any],
    union_diagnostic: Mapping[str, Any],
    first_ranks: Mapping[tuple[str, str], int | None],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    configs = report.get("configs") or []
    label_to_id = {
        _config_label(config): str(config["run_id"]) for config in configs
    }
    by_run: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for record in report.get("question_results") or []:
        run_id = str((record.get("config") or {}).get("run_id") or "")
        by_run[run_id][str(record["question_id"])] = record
    fusion_truncated = set(
        ((union_diagnostic.get("P2") or {}).get("questions") or {}).get(
            "fusion_truncated", []
        )
    )
    reviewed_questions = annotations.get("questions") or {}
    registry: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    primary_totals: Counter[str] = Counter()
    secondary_totals: Counter[str] = Counter()
    total_records = 0

    for label in CONFIG_ORDER:
        config = next(
            item for item in configs if _config_label(item) == label
        )
        records = by_run[label_to_id[label]]
        total_records += len(records)
        label_primary: Counter[str] = Counter()
        label_secondary: Counter[str] = Counter()
        hit_count = 0
        valid_count = 0
        for question_id in sorted(records):
            record = records[question_id]
            if record.get("scoring_status") not in VALID_SCORING_STATUSES:
                continue
            valid_count += 1
            if float(record.get("complete_evidence_hit_at_5") or 0.0) >= 1.0:
                hit_count += 1
                continue
            required = set(map(str, record.get("required_facets") or []))
            covered20 = set(map(str, record.get("covered_facets_at_20") or []))
            covered5 = set(map(str, record.get("covered_facets_at_5") or []))
            candidate_ids = list(record.get("candidate_ids") or [])
            final_ids = list(record.get("final_ids") or [])
            if record.get("scoring_status") == "scored_empty" or not candidate_ids:
                primary = "empty_result"
            elif not required.issubset(covered20):
                if (
                    str(config.get("method") or "").startswith("hybrid")
                    and question_id in fusion_truncated
                ):
                    primary = "fusion_truncation"
                else:
                    primary = "initial_recall_gap"
            else:
                primary = "ranking_error"

            secondary: list[str] = []
            notes: list[str] = []
            pool = (
                (reviewed_questions.get(question_id) or {}).get("reviewed_pool") or {}
            )
            if primary == "ranking_error":
                support_sets = [
                    tuple(sorted(map(str, pool.get(chunk_id, []))))
                    for chunk_id in final_ids
                ]
                repeated = sorted(
                    {
                        support_set
                        for support_set, count in Counter(
                            item for item in support_sets if item
                        ).items()
                        if count > 1
                    }
                )
                if repeated:
                    secondary.append("evidence_redundancy")
                    notes.append(
                        "前5重复支持集合："
                        + "；".join(",".join(item) for item in repeated)
                    )
            if primary == "fusion_truncation":
                notes.append(
                    "BM25∪Dense 并集覆盖全部必需要点，但 Hybrid 融合前20未覆盖。"
                )
            if primary == "empty_result":
                notes.append("成功空结果或零候选；按约定计零分，不当作执行失败。")

            ideal_by_facet = {
                facet: sorted(
                    chunk_id
                    for chunk_id, facets in pool.items()
                    if facet in set(map(str, facets))
                )
                for facet in sorted(required - covered20)
            }
            registry.append(
                {
                    "label": label,
                    "run_id": label_to_id[label],
                    "question_id": question_id,
                    "scoring_status": record.get("scoring_status"),
                    "primary_cause": primary,
                    "primary_cause_label": PRIMARY_CAUSE_LABELS[primary],
                    "primary_category": PRIMARY_CAUSE_CATEGORY[primary],
                    "secondary_causes": secondary,
                    "secondary_cause_labels": [
                        SECONDARY_CAUSE_LABELS[item] for item in secondary
                    ],
                    "secondary_categories": [
                        SECONDARY_CAUSE_CATEGORY[item] for item in secondary
                    ],
                    "candidate_count": len(candidate_ids),
                    "final_count": len(final_ids),
                    "required_facets": sorted(required),
                    "covered_facets_at_20": sorted(covered20),
                    "covered_facets_at_5": sorted(covered5),
                    "uncovered_required_facets_at_20": sorted(required - covered20),
                    "uncovered_required_facets_at_5": sorted(required - covered5),
                    "raw_missing_facets_at_20": list(
                        record.get("missing_facets_at_20") or []
                    ),
                    "raw_missing_facets_at_5": list(
                        record.get("missing_facets_at_5") or []
                    ),
                    "uncovered_facet_ideal_chunks": ideal_by_facet,
                    "first_complete_rank_ranking_order": first_ranks.get(
                        (label_to_id[label], question_id)
                    ),
                    "facet_recall_at_5": record.get("facet_recall_at_5"),
                    "facet_recall_at_20": record.get("facet_recall_at_20"),
                    "ndcg_at_5": record.get("ndcg_at_5"),
                    "final_ids": final_ids,
                    "evidence_notes": notes,
                }
            )
            label_primary[primary] += 1
            primary_totals[primary] += 1
            for item in secondary:
                label_secondary[item] += 1
                secondary_totals[item] += 1

        failure_count = valid_count - hit_count
        if sum(label_primary.values()) != failure_count:
            raise ValueError(f"{label} 失败主因计数与有效失败题数不一致")
        summary[label] = {
            "total_records": len(records),
            "valid_count": valid_count,
            "hit_count": hit_count,
            "failure_count": failure_count,
            "primary_causes": {
                cause: label_primary.get(cause, 0)
                for cause in PRIMARY_CAUSE_LABELS
            },
            "secondary_causes": {
                cause: label_secondary.get(cause, 0)
                for cause in SECONDARY_CAUSE_LABELS
            },
        }

    totals = {
        "total_records": total_records,
        "failure_count": len(registry),
        "primary_causes": {
            cause: primary_totals.get(cause, 0)
            for cause in PRIMARY_CAUSE_LABELS
        },
        "secondary_causes": {
            cause: secondary_totals.get(cause, 0)
            for cause in SECONDARY_CAUSE_LABELS
        },
    }
    return registry, summary, totals


def _candidate_invariants(
    package_dir: Path,
    manifest: Mapping[str, Any],
    report: Mapping[str, Any],
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    reranker_identities: set[str] = set()
    source_code_versions: set[str] = set()
    question_checks = 0
    for config in report.get("configs") or []:
        label = _config_label(config)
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
        planned_ids = list(summary.get("planned_question_ids") or [])
        question_checks += len(planned_ids)
        candidate_set_mismatches: list[str] = []
        order_mismatches: list[str] = []
        reranked_set_mismatches: list[str] = []
        reordered_questions: list[str] = []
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
                summary.get("reranker") or summary.get("rerank") or {},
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
                "reordered_question_ids": reordered_questions,
            }
        )
    return {
        "rerank_config_count": len(checks),
        "question_checks": question_checks,
        "reranker_identity_count": len(reranker_identities),
        "source_code_versions": sorted(source_code_versions),
        "checks": checks,
    }


def _cache_summary(
    report: Mapping[str, Any],
) -> dict[str, Any]:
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
        condition_stats = rerank.get("cache_conditions") or {}
        warm_p95 = ((condition_stats.get("warm_hit") or {}).get("latency_ms") or {}).get("p95")
        cold_p95 = ((condition_stats.get("cold_fill") or {}).get("latency_ms") or {}).get("p95")
        result[label] = {
            "run_id": run_id,
            "requested_pairs": rerank.get("requested_pairs"),
            "scored_pairs": rerank.get("scored_pairs"),
            "cache_hits": rerank.get("cache_hits"),
            "condition_question_counts": dict(sorted(conditions.items())),
            "cache_conditions": condition_stats,
            "latency_ms": config.get("latency_ms"),
            "online_elapsed_ms": (config.get("resources") or {}).get(
                "online_elapsed_ms"
            ),
            "targets": {
                "warm_hit_online_p95_target_ms": 2000,
                "warm_hit_p95_meets_target": (
                    warm_p95 <= 2000 if warm_p95 is not None else None
                ),
                "cold_fill_target_ms": 16000,
                "cold_fill_p95_meets_target": (
                    cold_p95 <= 16000 if cold_p95 is not None else None
                ),
            },
        }
    return result


def _config_summary(
    package_dir: Path,
    config: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    first_ranks: Mapping[tuple[str, str], int | None],
    failure_summary: Mapping[str, Any],
) -> dict[str, Any]:
    label = _config_label(config)
    run_id = str(config["run_id"])
    run_dir = package_dir / "runs" / "retrieval" / run_id
    summary = _read_json(run_dir / "summary.json")
    execution_counts = Counter(
        str(record.get("execution_status") or "failed")
        for record in records
    )
    scoring_counts = Counter(
        str(record.get("scoring_status") or "unknown")
        for record in records
    )
    valid_records = [
        record
        for record in records
        if record.get("scoring_status") in VALID_SCORING_STATUSES
    ]
    hit_count = sum(
        float(record.get("complete_evidence_hit_at_5") or 0.0) >= 1.0
        for record in valid_records
    )
    metrics = {
        name: config["metrics"].get(name)
        for name in (
            "complete_evidence_hit_at_5",
            "facet_recall_at_5",
            "facet_recall_at_20",
            "ndcg_at_5",
        )
    } if isinstance(config.get("metrics"), Mapping) else {}
    source = summary.get("source_run") or {}
    return {
        "label": label,
        "run_id": run_id,
        "run_version": config.get("run_version"),
        "protocol": config.get("protocol"),
        "method": config.get("method"),
        "rerank_enabled": bool(config.get("rerank_enabled")),
        "planned": len(records),
        "valid_count": len(valid_records),
        "completed": execution_counts["completed"],
        "completed_empty": execution_counts["completed_empty"],
        "failed": sum(
            count
            for status, count in execution_counts.items()
            if status not in SUCCESS_EXECUTION_STATUSES
        ),
        "pending": 0,
        "scoring_status_counts": dict(sorted(scoring_counts.items())),
        "complete_evidence_hit_at_5_count": hit_count,
        "complete_evidence_hit_at_5_denominator": len(valid_records),
        "metrics": metrics,
        "groups": config.get("groups"),
        "first_complete_rank_report_order": config.get("first_complete_rank"),
        "first_complete_rank_ranking_order": _rank_summary(
            records, first_ranks, run_id
        ),
        "latency_ms": config.get("latency_ms"),
        "stage_timings_ms": config.get("stage_timings_ms"),
        "cost_usd": config.get("cost_usd"),
        "resources": config.get("resources"),
        "rerank": config.get("rerank"),
        "rerank_model": config.get("rerank_model"),
        "source_run": {
            "run_id": source.get("run_id"),
            "run_version": source.get("run_version"),
            "summary_sha256": source.get("summary_sha256"),
        }
        if source
        else None,
        "code_version": summary.get("code_version"),
        "implementation_sha256": summary.get("implementation_sha256"),
        "failure_counts": failure_summary.get(label),
    }


def _pair_summary(
    report: Mapping[str, Any],
    label_to_id: Mapping[str, str],
    left_label: str,
    right_label: str,
    first_ranks: Mapping[tuple[str, str], int | None],
) -> dict[str, Any]:
    left_id = label_to_id[left_label]
    right_id = label_to_id[right_label]
    pair = next(
        (
            item
            for item in report.get("pair_comparisons") or []
            if item.get("left_run_id") == left_id
            and item.get("right_run_id") == right_id
        ),
        None,
    )
    if pair is None:
        raise ValueError(f"验证报告缺少配对：{left_label} → {right_label}")
    per_question = pair.get("per_question") or []
    mean_delta = {
        metric: (
            sum(float(row["deltas"][metric]) for row in per_question)
            / len(per_question)
            if per_question
            else None
        )
        for metric in METRIC_NAMES
    }
    by_run: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for record in report.get("question_results") or []:
        run_id = str((record.get("config") or {}).get("run_id") or "")
        by_run[run_id][str(record["question_id"])] = record
    common = list(pair.get("common_valid_question_ids") or [])
    rank_changes = {
        "improved": [],
        "regressed": [],
        "became_covered": [],
        "became_uncovered": [],
        "both_uncovered": [],
        "tied": [],
    }
    for question_id in common:
        left_rank = first_ranks.get((left_id, question_id))
        right_rank = first_ranks.get((right_id, question_id))
        if left_rank is None and right_rank is not None:
            rank_changes["became_covered"].append(question_id)
        elif left_rank is not None and right_rank is None:
            rank_changes["became_uncovered"].append(question_id)
        elif left_rank is None and right_rank is None:
            rank_changes["both_uncovered"].append(question_id)
        elif right_rank < left_rank:
            rank_changes["improved"].append(question_id)
        elif right_rank > left_rank:
            rank_changes["regressed"].append(question_id)
        else:
            rank_changes["tied"].append(question_id)
    return {
        "left": left_label,
        "right": right_label,
        "left_run_id": left_id,
        "right_run_id": right_id,
        "comparison_scope": (
            "pure_rerank_switch"
            if (left_label, right_label) == ("P2-H", "P2-HR")
            else "multi_component_change"
        ),
        "planned_count": pair.get("planned_count"),
        "common_valid_count": pair.get("common_valid_count"),
        "unpaired_count": pair.get("planned_count", 0) - pair.get("common_valid_count", 0),
        "unpaired_reasons": pair.get("unpaired_reasons") or {},
        "gained_count": pair.get("improved"),
        "tied_count": pair.get("tied"),
        "lost_count": pair.get("regressed"),
        "gained_question_ids": list(pair.get("complete_hits_gained") or []),
        "lost_question_ids": list(pair.get("complete_hits_lost") or []),
        "mean_delta": mean_delta,
        "metric_directions": pair.get("metric_directions") or {},
        "first_complete_rank_changes": {
            key: value for key, value in rank_changes.items()
        },
    }


def build_validation_analysis(package_dir: Path) -> dict[str, Any]:
    """仅凭验证集永久证据包生成 T13 的确定性汇总。"""
    package_dir = Path(package_dir)
    manifest = load_formal_manifest(package_dir)
    if str(manifest.get("stage") or "").strip().lower() != "validation":
        raise ValueError("验证集分析只能用于 stage=validation 的证据包")
    report = replay_formal_evidence(package_dir)
    annotation_rel = str(
        (manifest.get("review") or {}).get("annotation")
        or "review/annotation.json"
    )
    annotations = _read_json(package_dir / annotation_rel)
    first_ranks = _load_first_complete_ranks(
        package_dir, report, annotations
    )
    labels_in_report = {
        _config_label(config): config
        for config in report.get("configs") or []
    }
    if set(labels_in_report) != set(CONFIG_ORDER):
        raise ValueError(
            "验证集报告配置与冻结四配置不一致："
            + "、".join(sorted(labels_in_report))
        )
    label_to_id = {
        label: str(config["run_id"])
        for label, config in labels_in_report.items()
    }
    union_diagnostic = _compute_union_diagnostic(
        package_dir, report, annotations, manifest
    )
    failure_registry, failure_summary, failure_totals = _classify_failures(
        report, annotations, union_diagnostic, first_ranks
    )
    records_by_run: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in report.get("question_results") or []:
        run_id = str((record.get("config") or {}).get("run_id") or "")
        records_by_run[run_id].append(record)
    configs = [
        _config_summary(
            package_dir,
            labels_in_report[label],
            records_by_run[label_to_id[label]],
            first_ranks,
            failure_summary,
        )
        for label in CONFIG_ORDER
    ]
    pairs = [
        _pair_summary(
            report, label_to_id, left_label, right_label, first_ranks
        )
        for left_label, right_label in PAIR_ORDER
    ]
    cache_summary = _cache_summary(report)
    invariants = _candidate_invariants(package_dir, manifest, report)
    costs = {
        config["label"]: {
            "cost_usd": config.get("cost_usd"),
            "build_elapsed_ms": (config.get("resources") or {}).get(
                "build_elapsed_ms"
            ),
        }
        for config in configs
    }
    body = {
        "schema_version": SCHEMA_VERSION,
        "analysis_version": ANALYSIS_VERSION,
        "stage": "validation",
        "report_id": report.get("report_id"),
        "report_version": report.get("report_version"),
        "annotation": report.get("annotation"),
        "inputs": {
            "formal_evidence": {
                "manifest_sha256": raw_file_sha256(
                    package_dir / "manifest.json"
                ),
                "package_version": manifest.get("package_version"),
                "question_count": manifest.get("question_count"),
                "run_count": manifest.get("run_count"),
                "support_run_count": manifest.get("support_run_count"),
                "question_ids": manifest.get("question_ids"),
                "expected_report_id": manifest.get("expected_report_id"),
            }
        },
        "configs": configs,
        "pair_comparisons": pairs,
        "pairing_family": [
            {
                "left": left,
                "right": right,
                "comparison_scope": (
                    "pure_rerank_switch"
                    if (left, right) == ("P2-H", "P2-HR")
                    else "multi_component_change"
                ),
            }
            for left, right in PAIR_ORDER
        ],
        "recall_and_fusion": union_diagnostic,
        "failure_taxonomy": FAILURE_CAUSE_POLICY,
        "failure_summary": failure_summary,
        "failure_totals": failure_totals,
        "failure_registry": failure_registry,
        "candidate_invariants": invariants,
        "cache_summary": cache_summary,
        "cost_summary": costs,
        "ranking_orders_replayed": True,
        "limitations": [
            "标注由 AI 逐项复核与 AI 裁决完成，独立人工盲审 0、人工抽查 0，"
            "人机一致率无样本；不是人工真值。",
            "候选池只来自 4 个计分运行与 VAL 初始证据映射；P1-D 仅用于"
            "P1-DR 来源与 P1 并集诊断，不进入计分报告。",
            "60 道验证题上的差值只作描述性报告，不宣称统计显著或普遍优越。",
            "P2-H 与 P2-HR 的差异是唯一纯重排开关配对；其余配对同时改变"
            "协议、检索、融合或重排中的多个成分，不能单独归因。",
            "P1-DR 与 P2-HR 共用独立 fill 缓存运行，实际缓存条件按题记录；"
            "不能把运行顺序带来的缓存命中差异当作算法本身差异。",
            "cost_usd.total=null，build_elapsed_ms 缺失；不能把缺失写成零成本。",
            "只评价检索证据，不评价生成回答质量；任何验证后调参必须另立"
            "探索性版本。",
        ],
    }
    analysis_id = canonical_sha256(body)
    return {
        "schema_version": body["schema_version"],
        "analysis_version": body["analysis_version"],
        "analysis_id": analysis_id,
        **{
            key: value
            for key, value in body.items()
            if key not in {"schema_version", "analysis_version"}
        },
    }


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="仅凭 T13 验证集证据包生成确定性分析 JSON"
    )
    parser.add_argument("package_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    analysis = build_validation_analysis(args.package_dir)
    text = json.dumps(analysis, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8", newline="\n")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
