"""对照 v2、T15 修订版与 T18 合并冻结版，按固定排名统一重算并解释变化。"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from myagent.pilot_label_corrections import (
    COMPARED_RECORD_FIELDS,
    _canonical_sha256,
    _config_label,
    _file_sha256,
    _load_evidence_runs,
    _sorted_facets,
    load_json_object,
)
from myagent.scoring_report import build_retrieval_report


SCHEMA_VERSION = 1
RESCORE_REPORT_VERSION = "label-freeze-rescore-v1"
MAIN_METRICS = (
    "complete_evidence_hit_at_5",
    "facet_recall_at_5",
    "facet_recall_at_20",
    "ndcg_at_5",
)
VALID_SCORING_STATUSES = {"scored", "scored_empty"}
VERSION_KEYS = ("v2", "v3", "merged")
VERSION_LABELS = {
    "v2": "v2（原始 AI 标注）",
    "v3": "v3（T15 仅修两项）",
    "merged": "merged（T18 合并冻结版）",
}


def _atomic_write_bytes(path: Path, encoded: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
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


def _json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    ).encode("utf-8")


def _text_bytes(text: str) -> bytes:
    return text.replace("\r\n", "\n").encode("utf-8")


def _relative_path(path: Path) -> str:
    resolved = Path(path).resolve()
    try:
        from myagent.corpus import PROJECT_ROOT

        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except (ValueError, ImportError):
        return resolved.as_posix()


def _load_annotation_payload(
    value: Path | str | Mapping[str, Any], description: str
) -> tuple[dict[str, Any], Path | None]:
    if isinstance(value, Mapping):
        return copy.deepcopy(dict(value)), None
    path = Path(value)
    return load_json_object(path, description), path


def _annotation_pool(
    payload: Mapping[str, Any],
) -> dict[str, dict[str, list[str]]]:
    raw_questions = payload.get("questions")
    if not isinstance(raw_questions, Mapping):
        raise ValueError("标注缺少 questions，无法比较已审池")
    pool: dict[str, dict[str, list[str]]] = {}
    for question_id, item in raw_questions.items():
        if not isinstance(item, Mapping):
            raise ValueError(f"标注题目不是对象：{question_id}")
        raw_pairs = item.get("reviewed_pool")
        if not isinstance(raw_pairs, Mapping):
            raise ValueError(f"标注题目缺少 reviewed_pool：{question_id}")
        pool[str(question_id)] = {
            str(chunk_id): _sorted_facets(facets)
            for chunk_id, facets in raw_pairs.items()
        }
    return pool


def _annotation_provenance(
    payload: Mapping[str, Any],
) -> dict[str, dict[str, dict[str, Any]]]:
    raw_questions = payload.get("questions")
    if not isinstance(raw_questions, Mapping):
        return {}
    result: dict[str, dict[str, dict[str, Any]]] = {}
    for question_id, item in raw_questions.items():
        if not isinstance(item, Mapping):
            continue
        raw_pairs = item.get("reviewed_provenance")
        if not isinstance(raw_pairs, Mapping):
            continue
        result[str(question_id)] = {
            str(chunk_id): copy.deepcopy(dict(meta))
            for chunk_id, meta in raw_pairs.items()
            if isinstance(meta, Mapping)
        }
    return result


def diff_annotation_pairs(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    *,
    question_ids: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """按题块对比较两份标注的最终要点，并记录变化来源。"""
    before_pool = _annotation_pool(before)
    after_pool = _annotation_pool(after)
    before_provenance = _annotation_provenance(before)
    after_provenance = _annotation_provenance(after)
    allowed_questions = (
        {str(question_id) for question_id in question_ids}
        if question_ids is not None
        else None
    )
    changes: list[dict[str, Any]] = []
    for question_id in sorted(set(before_pool) | set(after_pool)):
        if (
            allowed_questions is not None
            and question_id not in allowed_questions
        ):
            continue
        before_pairs = before_pool.get(question_id, {})
        after_pairs = after_pool.get(question_id, {})
        for chunk_id in sorted(set(before_pairs) | set(after_pairs)):
            before_facets = before_pairs.get(chunk_id)
            after_facets = after_pairs.get(chunk_id)
            if before_facets == after_facets:
                continue
            if before_facets is None:
                change_type = "pair_added"
            elif after_facets is None:
                change_type = "pair_removed"
            elif not before_facets and after_facets:
                change_type = "empty_to_support"
            elif before_facets and not after_facets:
                change_type = "support_to_empty"
            else:
                change_type = "support_changed"
            before_meta = before_provenance.get(question_id, {}).get(
                chunk_id, {}
            )
            after_meta = after_provenance.get(question_id, {}).get(
                chunk_id, {}
            )
            before_final = (
                before_meta.get("final")
                if isinstance(before_meta.get("final"), Mapping)
                else {}
            )
            after_final = (
                after_meta.get("final")
                if isinstance(after_meta.get("final"), Mapping)
                else {}
            )
            changes.append(
                {
                    "question_id": question_id,
                    "chunk_id": chunk_id,
                    "change_type": change_type,
                    "before_facets": before_facets,
                    "after_facets": after_facets,
                    "before_source": (
                        before_final.get("source")
                        or before_meta.get("final_source")
                    ),
                    "after_source": (
                        after_final.get("source")
                        or after_meta.get("final_source")
                    ),
                    "after_confirmed_case_id": after_final.get(
                        "confirmed_case_id"
                    ),
                    "after_rationale": after_final.get("rationale"),
                }
            )
    return changes


def _metrics_block(metrics: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(metrics, Mapping):
        return {key: None for key in MAIN_METRICS}
    return {key: metrics.get(key) for key in MAIN_METRICS}


def _metric_deltas(
    before: Mapping[str, Any], after: Mapping[str, Any]
) -> dict[str, float | None]:
    deltas: dict[str, float | None] = {}
    for key in MAIN_METRICS:
        left = before.get(key)
        right = after.get(key)
        deltas[key] = (
            float(right) - float(left)
            if left is not None and right is not None
            else None
        )
    return deltas


def _record_snapshot(record: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if record is None:
        return None
    return {
        "scoring_status": record.get("scoring_status"),
        "facet_recall_at_20": record.get("facet_recall_at_20"),
        "facet_recall_at_5": record.get("facet_recall_at_5"),
        "complete_evidence_hit_at_5": record.get(
            "complete_evidence_hit_at_5"
        ),
        "ndcg_at_5": record.get("ndcg_at_5"),
        "first_complete_rank": record.get("first_complete_rank"),
        "covered_facets_at_20": list(
            record.get("covered_facets_at_20") or []
        ),
        "covered_facets_at_5": list(
            record.get("covered_facets_at_5") or []
        ),
        "missing_facets_at_5": list(
            record.get("missing_facets_at_5") or []
        ),
        "observed_depth": record.get("observed_depth"),
    }


def _config_view(
    config: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    metrics = config.get("metrics") or {}
    valid_ids = sorted(
        str(record["question_id"])
        for record in records
        if record.get("scoring_status") in VALID_SCORING_STATUSES
    )
    complete_ids = sorted(
        str(record["question_id"])
        for record in records
        if record.get("complete_evidence_hit_at_5") == 1
    )
    return {
        "run_id": str(config.get("run_id")),
        "run_version": config.get("run_version"),
        "config_label": _config_label(
            config.get("protocol"), config.get("method")
        ),
        "protocol": config.get("protocol"),
        "method": config.get("method"),
        "planned": config.get("planned"),
        "valid_count": config.get("valid_count"),
        "valid_question_ids": valid_ids,
        "planned_question_ids": sorted(
            map(str, config.get("planned_question_ids") or [])
        ),
        "complete_hits": len(complete_ids),
        "complete_hit_question_ids": complete_ids,
        "scoring_status_counts": dict(
            config.get("scoring_status_counts") or {}
        ),
        "metrics": _metrics_block(metrics),
        "first_complete_rank": copy.deepcopy(
            config.get("first_complete_rank")
        ),
    }


def _pair_view(comparison: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "left_run_id": str(comparison.get("left_run_id")),
        "right_run_id": str(comparison.get("right_run_id")),
        "planned_count": comparison.get("planned_count"),
        "common_valid_count": comparison.get("common_valid_count"),
        "improved": comparison.get("improved"),
        "tied": comparison.get("tied"),
        "regressed": comparison.get("regressed"),
        "complete_hits_gained": list(
            comparison.get("complete_hits_gained") or []
        ),
        "complete_hits_lost": list(
            comparison.get("complete_hits_lost") or []
        ),
        "metric_directions": copy.deepcopy(
            comparison.get("metric_directions") or {}
        ),
    }


def _version_summary(
    key: str,
    label: str,
    annotation_payload: Mapping[str, Any],
    source_path: Path | None,
    report: Mapping[str, Any],
) -> dict[str, Any]:
    records_by_run: dict[str, list[Mapping[str, Any]]] = {}
    for record in report.get("question_results", []):
        records_by_run.setdefault(
            str(record["config"]["run_id"]), []
        ).append(record)
    configs = [
        _config_view(
            config, records_by_run.get(str(config.get("run_id")), [])
        )
        for config in report.get("configs", [])
    ]
    paired_ids: set[str] | None = None
    for config in configs:
        valid = set(config["valid_question_ids"])
        paired_ids = valid if paired_ids is None else paired_ids & valid
    status_counts = Counter(
        str(record.get("scoring_status"))
        for record in report.get("question_results", [])
    )
    annotation = report.get("annotation") or {}
    pair_comparisons = [
        _pair_view(item) for item in report.get("pair_comparisons", [])
    ]
    return {
        "key": key,
        "label": label,
        "annotation_version": annotation.get("version"),
        "pool_version": annotation.get("pool_version"),
        "source_path": (
            _relative_path(source_path)
            if source_path is not None
            else None
        ),
        "source_sha256": annotation.get("source_sha256"),
        "content_sha256": annotation.get("content_sha256"),
        "report_id": report.get("report_id"),
        "annotation_summary": {
            "actual_human_reviewed_pairs": annotation.get(
                "actual_human_reviewed_pairs"
            ),
            "ai_agent_labeled_pairs": annotation.get("ai_agent_labeled_pairs"),
            "ai_agent_adjudicated_pairs": annotation.get(
                "ai_agent_adjudicated_pairs"
            ),
            "ai_agent_screen_accepted_pairs": annotation.get(
                "ai_agent_screen_accepted_pairs"
            ),
            "ai_agent_labeling": copy.deepcopy(
                annotation.get("ai_agent_labeling")
            ),
            "label_freeze_counts": copy.deepcopy(
                (annotation_payload.get("label_freeze") or {}).get("counts")
            ),
        },
        "record_count": len(report.get("question_results", [])),
        "config_count": len(configs),
        "question_count": len(
            {
                str(record.get("question_id"))
                for record in report.get("question_results", [])
            }
        ),
        "paired_across_configs_question_ids": sorted(paired_ids or set()),
        "paired_across_configs_count": len(paired_ids or set()),
        "scoring_status_counts": dict(status_counts),
        "configs": configs,
        "pair_comparisons_count": len(pair_comparisons),
        "pair_comparisons_sha256": _canonical_sha256(pair_comparisons),
        "pair_comparisons": pair_comparisons,
    }


def _record_key(record: Mapping[str, Any]) -> tuple[str, str]:
    return (
        str(record["config"]["run_id"]),
        str(record["question_id"]),
    )


def _compare_versions(
    before_key: str,
    before_report: Mapping[str, Any],
    before_summary: Mapping[str, Any],
    after_key: str,
    after_report: Mapping[str, Any],
    after_summary: Mapping[str, Any],
    annotation_changes: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    before_records = {
        _record_key(record): record
        for record in before_report.get("question_results", [])
    }
    after_records = {
        _record_key(record): record
        for record in after_report.get("question_results", [])
    }
    all_keys = sorted(set(before_records) | set(after_records))
    changes_by_question: dict[str, list[dict[str, Any]]] = {}
    for item in annotation_changes:
        changes_by_question.setdefault(
            str(item["question_id"]), []
        ).append(copy.deepcopy(dict(item)))

    before_configs = {
        str(config["run_id"]): config
        for config in before_summary.get("configs", [])
    }
    after_configs = {
        str(config["run_id"]): config
        for config in after_summary.get("configs", [])
    }
    config_rows: list[dict[str, Any]] = []
    changed_records: list[dict[str, Any]] = []
    ranking_differences: list[dict[str, Any]] = []
    denominator_differences: list[dict[str, Any]] = []
    for config in before_summary.get("configs", []):
        run_id = str(config["run_id"])
        after_config = after_configs.get(run_id)
        if after_config is None:
            denominator_differences.append(
                {
                    "run_id": run_id,
                    "reason": "after_missing_config",
                }
            )
            continue
        planned_ids = sorted(
            set(config.get("planned_question_ids") or [])
            | set(after_config.get("planned_question_ids") or [])
        )
        complete_before = set(config.get("complete_hit_question_ids") or [])
        complete_after = set(
            after_config.get("complete_hit_question_ids") or []
        )
        gained = sorted(complete_after - complete_before)
        lost = sorted(complete_before - complete_after)
        changed_question_ids: list[str] = []
        for question_id in planned_ids:
            left = before_records.get((run_id, question_id))
            right = after_records.get((run_id, question_id))
            if left is None or right is None:
                denominator_differences.append(
                    {
                        "run_id": run_id,
                        "question_id": question_id,
                        "reason": (
                            "missing_before" if left is None else "missing_after"
                        ),
                    }
                )
                continue
            if (
                left.get("candidate_ids") != right.get("candidate_ids")
                or left.get("final_ids") != right.get("final_ids")
            ):
                ranking_differences.append(
                    {
                        "run_id": run_id,
                        "question_id": question_id,
                        "before_candidate_ids": left.get("candidate_ids"),
                        "after_candidate_ids": right.get("candidate_ids"),
                        "before_final_ids": left.get("final_ids"),
                        "after_final_ids": right.get("final_ids"),
                    }
                )
            changed_fields = [
                field
                for field in COMPARED_RECORD_FIELDS
                if left.get(field) != right.get(field)
            ]
            if not changed_fields:
                continue
            changed_question_ids.append(question_id)
            final_ids = list(left.get("final_ids") or [])
            candidate_ids = list(left.get("candidate_ids") or [])
            question_changes = changes_by_question.get(question_id, [])
            changed_pairs_in_final = [
                item["chunk_id"]
                for item in question_changes
                if item["chunk_id"] in final_ids
            ]
            changed_pairs_in_candidates = [
                item["chunk_id"]
                for item in question_changes
                if item["chunk_id"] in candidate_ids
            ]
            changed_records.append(
                {
                    "run_id": run_id,
                    "config_label": config["config_label"],
                    "protocol": config.get("protocol"),
                    "method": config.get("method"),
                    "question_id": question_id,
                    "changed_fields": changed_fields,
                    "before": _record_snapshot(left),
                    "after": _record_snapshot(right),
                    "candidate_ids": candidate_ids,
                    "final_ids": final_ids,
                    "changed_pairs_in_final_top5": changed_pairs_in_final,
                    "changed_pairs_in_candidates": changed_pairs_in_candidates,
                    "annotation_changes": question_changes,
                }
            )
        metrics_before = copy.deepcopy(config.get("metrics") or {})
        metrics_after = copy.deepcopy(after_config.get("metrics") or {})
        config_rows.append(
            {
                "run_id": run_id,
                "config_label": config["config_label"],
                "protocol": config.get("protocol"),
                "method": config.get("method"),
                "valid_count_before": config.get("valid_count"),
                "valid_count_after": after_config.get("valid_count"),
                "complete_hits_before": config.get("complete_hits"),
                "complete_hits_after": after_config.get("complete_hits"),
                "complete_hits_delta": (
                    int(after_config.get("complete_hits", 0))
                    - int(config.get("complete_hits", 0))
                ),
                "complete_hits_gained_question_ids": gained,
                "complete_hits_lost_question_ids": lost,
                "changed_question_ids": sorted(changed_question_ids),
                "metrics_before": metrics_before,
                "metrics_after": metrics_after,
                "metrics_delta": _metric_deltas(
                    metrics_before, metrics_after
                ),
            }
        )

    before_pairs = {
        (item["left_run_id"], item["right_run_id"]): item
        for item in before_summary.get("pair_comparisons", [])
    }
    after_pairs = {
        (item["left_run_id"], item["right_run_id"]): item
        for item in after_summary.get("pair_comparisons", [])
    }
    pair_keys = sorted(set(before_pairs) | set(after_pairs))
    pair_changes: list[dict[str, Any]] = []
    pair_secondary_only_changes: list[dict[str, Any]] = []
    for pair_key in pair_keys:
        left = before_pairs.get(pair_key)
        right = after_pairs.get(pair_key)
        if left == right:
            continue
        left_improved = (left or {}).get("improved")
        right_improved = (right or {}).get("improved")
        left_tied = (left or {}).get("tied")
        right_tied = (right or {}).get("tied")
        left_regressed = (left or {}).get("regressed")
        right_regressed = (right or {}).get("regressed")
        entry = {
            "left_run_id": pair_key[0],
            "right_run_id": pair_key[1],
            "before": {
                "improved": left_improved,
                "tied": left_tied,
                "regressed": left_regressed,
                "complete_hits_gained": list(
                    (left or {}).get("complete_hits_gained") or []
                ),
                "complete_hits_lost": list(
                    (left or {}).get("complete_hits_lost") or []
                ),
                "metric_directions": copy.deepcopy(
                    (left or {}).get("metric_directions") or {}
                ),
            },
            "after": {
                "improved": right_improved,
                "tied": right_tied,
                "regressed": right_regressed,
                "complete_hits_gained": list(
                    (right or {}).get("complete_hits_gained") or []
                ),
                "complete_hits_lost": list(
                    (right or {}).get("complete_hits_lost") or []
                ),
                "metric_directions": copy.deepcopy(
                    (right or {}).get("metric_directions") or {}
                ),
            },
        }
        primary_changed = (
            left_improved != right_improved
            or left_tied != right_tied
            or left_regressed != right_regressed
            or list((left or {}).get("complete_hits_gained") or [])
            != list((right or {}).get("complete_hits_gained") or [])
            or list((left or {}).get("complete_hits_lost") or [])
            != list((right or {}).get("complete_hits_lost") or [])
        )
        if primary_changed:
            pair_changes.append(entry)
        else:
            pair_secondary_only_changes.append(entry)

    changed_question_ids = sorted(
        {str(item["question_id"]) for item in changed_records}
    )
    changed_config_count = sum(
        1
        for row in config_rows
        if row["changed_question_ids"]
    )
    return {
        "from": before_key,
        "to": after_key,
        "valid_count_identical": all(
            row["valid_count_before"] == row["valid_count_after"]
            for row in config_rows
        ),
        "ranking_differences": ranking_differences,
        "ranking_identical": not ranking_differences,
        "denominator_differences": denominator_differences,
        "configs": config_rows,
        "changed_config_count": changed_config_count,
        "changed_record_count": len(changed_records),
        "changed_question_ids": changed_question_ids,
        "changed_records": changed_records,
        "pair_comparisons_total": len(pair_keys),
        "pair_comparisons_changed_count": len(pair_changes),
        "pair_comparisons_any_changed_count": (
            len(pair_changes) + len(pair_secondary_only_changes)
        ),
        "pair_comparisons_changed": pair_changes,
        "pair_comparisons_secondary_only_changed": (
            pair_secondary_only_changes
        ),
        "annotation_changes": copy.deepcopy(
            list(annotation_changes)
        ),
        "annotation_change_count": len(annotation_changes),
    }


def _check(
    name: str,
    expected: Any,
    actual: Any,
    ok: bool,
    explanation: str,
) -> dict[str, Any]:
    return {
        "name": name,
        "expected": expected,
        "actual": actual,
        "ok": bool(ok),
        "explanation": explanation,
    }


def build_label_freeze_rescore(
    *,
    evidence_package: Path,
    v2_annotation: Path | str | Mapping[str, Any],
    v3_annotation: Path | str | Mapping[str, Any],
    merged_annotation: Path | str | Mapping[str, Any],
    stage: str = "pilot",
    verify_repeatability: bool = True,
) -> dict[str, Any]:
    """固定证据包排名，重算 v2、v3 与合并冻结版并核对结构一致性。"""
    payloads: dict[str, dict[str, Any]] = {}
    sources: dict[str, Path | None] = {}
    for key, value, description in (
        ("v2", v2_annotation, "v2 标注"),
        ("v3", v3_annotation, "T15 修订标注"),
        ("merged", merged_annotation, "T18 冻结标注"),
    ):
        payload, path = _load_annotation_payload(value, description)
        payloads[key] = payload
        sources[key] = path

    manifest, run_dirs, question_root = _load_evidence_runs(
        Path(evidence_package)
    )
    reports: dict[str, dict[str, Any]] = {}
    for key in VERSION_KEYS:
        reports[key] = build_retrieval_report(
            run_dirs,
            question_root=question_root,
            annotations=payloads[key],
            stage=stage,
        )

    repeatability: dict[str, Any] = {
        "checked": bool(verify_repeatability),
        "identical": None,
        "report_ids": {
            key: reports[key].get("report_id") for key in VERSION_KEYS
        },
        "repeat_report_ids": {},
    }
    if verify_repeatability:
        repeat_reports: dict[str, dict[str, Any]] = {}
        for key in VERSION_KEYS:
            repeat_reports[key] = build_retrieval_report(
                run_dirs,
                question_root=question_root,
                annotations=payloads[key],
                stage=stage,
            )
            repeatability["repeat_report_ids"][key] = repeat_reports[key].get(
                "report_id"
            )
        repeatability["identical"] = all(
            repeat_reports[key].get("report_id")
            == reports[key].get("report_id")
            and _canonical_sha256(repeat_reports[key])
            == _canonical_sha256(reports[key])
            for key in VERSION_KEYS
        )

    summaries = {
        key: _version_summary(
            key,
            VERSION_LABELS[key],
            payloads[key],
            sources[key],
            reports[key],
        )
        for key in VERSION_KEYS
    }
    scored_question_ids = sorted(
        {
            str(record["question_id"])
            for record in reports["v2"].get("question_results", [])
        }
    )
    annotation_diffs = {
        "v2_to_v3": diff_annotation_pairs(
            payloads["v2"],
            payloads["v3"],
            question_ids=scored_question_ids,
        ),
        "v3_to_merged": diff_annotation_pairs(
            payloads["v3"],
            payloads["merged"],
            question_ids=scored_question_ids,
        ),
        "v2_to_merged": diff_annotation_pairs(
            payloads["v2"],
            payloads["merged"],
            question_ids=scored_question_ids,
        ),
    }
    version_comparisons = {
        "v2_to_v3": _compare_versions(
            "v2",
            reports["v2"],
            summaries["v2"],
            "v3",
            reports["v3"],
            summaries["v3"],
            annotation_diffs["v2_to_v3"],
        ),
        "v3_to_merged": _compare_versions(
            "v3",
            reports["v3"],
            summaries["v3"],
            "merged",
            reports["merged"],
            summaries["merged"],
            annotation_diffs["v3_to_merged"],
        ),
        "v2_to_merged": _compare_versions(
            "v2",
            reports["v2"],
            summaries["v2"],
            "merged",
            reports["merged"],
            summaries["merged"],
            annotation_diffs["v2_to_merged"],
        ),
    }

    # 固定排名：三版本逐记录的候选与前五排名必须完全一致。
    record_maps = {
        key: {
            _record_key(record): record
            for record in reports[key].get("question_results", [])
        }
        for key in VERSION_KEYS
    }
    record_keys_equal = (
        set(record_maps["v2"]) == set(record_maps["v3"]) == set(record_maps["merged"])
    )
    all_record_keys = sorted(
        set(record_maps["v2"])
        | set(record_maps["v3"])
        | set(record_maps["merged"])
    )
    ranking_differences: list[dict[str, Any]] = []
    for record_key in all_record_keys:
        baseline = record_maps["v2"].get(record_key)
        ranking_identity: dict[str, dict[str, Any] | None] = {}
        for key in VERSION_KEYS:
            record = record_maps[key].get(record_key)
            ranking_identity[key] = (
                {
                    "candidate_ids": list(record.get("candidate_ids") or []),
                    "final_ids": list(record.get("final_ids") or []),
                }
                if record is not None
                else None
            )
        baseline_identity = ranking_identity["v2"]
        if baseline is not None and any(
            ranking_identity[key] != baseline_identity
            for key in VERSION_KEYS
        ):
            ranking_differences.append(
                {
                    "run_id": record_key[0],
                    "question_id": record_key[1],
                    "versions": ranking_identity,
                }
            )

    # 共同有效分母：每个配置在三版本中的有效题及其交集。
    config_ids_by_version = {
        key: [config["run_id"] for config in summaries[key]["configs"]]
        for key in VERSION_KEYS
    }
    config_ids_identical = (
        config_ids_by_version["v2"]
        == config_ids_by_version["v3"]
        == config_ids_by_version["merged"]
    )
    common_valid_rows: list[dict[str, Any]] = []
    unpaired_total = 0
    denominators_identical = True
    for config in summaries["v2"]["configs"]:
        run_id = config["run_id"]
        per_version_valid: dict[str, list[str]] = {}
        per_version_planned: dict[str, list[str]] = {}
        for key in VERSION_KEYS:
            match = next(
                (
                    item
                    for item in summaries[key]["configs"]
                    if item["run_id"] == run_id
                ),
                None,
            )
            per_version_valid[key] = (
                list(match.get("valid_question_ids") or [])
                if match is not None
                else []
            )
            per_version_planned[key] = (
                list(match.get("planned_question_ids") or [])
                if match is not None
                else []
            )
        planned_union = sorted(
            set().union(*map(set, per_version_planned.values()))
        )
        valid_sets = {
            key: set(per_version_valid[key]) for key in VERSION_KEYS
        }
        if any(
            per_version_valid[key] != per_version_valid["v2"]
            or per_version_planned[key] != per_version_planned["v2"]
            for key in VERSION_KEYS
        ):
            denominators_identical = False
        common = sorted(set.intersection(*valid_sets.values()))
        unpaired_ids = sorted(set(planned_union) - set(common))
        unpaired_total += len(unpaired_ids)
        common_valid_rows.append(
            {
                "run_id": run_id,
                "config_label": config["config_label"],
                "planned_question_ids": planned_union,
                "valid_question_ids_by_version": per_version_valid,
                "common_valid_question_ids": common,
                "common_valid_count": len(common),
                "unpaired_question_ids": unpaired_ids,
            }
        )

    annotation_versions = {
        key: summaries[key]["annotation_version"] for key in VERSION_KEYS
    }
    versions_increasing = (
        annotation_versions["v2"] is not None
        and annotation_versions["v3"] is not None
        and annotation_versions["merged"] is not None
        and annotation_versions["v2"]
        < annotation_versions["v3"]
        < annotation_versions["merged"]
    )
    pool_versions = {
        key: summaries[key]["pool_version"] for key in VERSION_KEYS
    }
    pool_versions_identical = (
        len(set(pool_versions.values())) == 1
        and pool_versions["v2"] is not None
    )
    record_counts = {
        key: summaries[key]["record_count"] for key in VERSION_KEYS
    }
    record_counts_identical = len(set(record_counts.values())) == 1
    config_counts = {
        key: summaries[key]["config_count"] for key in VERSION_KEYS
    }
    expected_pair_count = {
        key: (
            config_counts[key] * (config_counts[key] - 1) // 2
            if config_counts[key] >= 0
            else 0
        )
        for key in VERSION_KEYS
    }
    pair_counts_ok = all(
        summaries[key]["pair_comparisons_count"]
        == expected_pair_count[key]
        for key in VERSION_KEYS
    ) and len(set(config_counts.values())) == 1
    repeatable_ok = (
        repeatability["identical"] is True
        if verify_repeatability
        else True
    )

    checks = [
        _check(
            "annotation_versions_strictly_increasing",
            "v2 < v3 < merged",
            annotation_versions,
            versions_increasing,
            (
                f"标注版本：v2=v{annotation_versions['v2']}，"
                f"v3=v{annotation_versions['v3']}，"
                f"merged=v{annotation_versions['merged']}。"
            ),
        ),
        _check(
            "pool_versions_identical",
            pool_versions["v2"],
            pool_versions,
            pool_versions_identical,
            "三份标注必须基于同一候选池版本，避免把候选变化误当成标注变化。",
        ),
        _check(
            "record_counts_identical",
            record_counts["v2"],
            record_counts,
            record_counts_identical and record_keys_equal,
            (
                f"三版本逐题记录数：{record_counts}；"
                f"记录键集合一致：{record_keys_equal}。"
            ),
        ),
        _check(
            "fixed_rankings_identical_across_versions",
            0,
            len(ranking_differences),
            not ranking_differences and len(all_record_keys) > 0,
            (
                f"三版本共 {len(all_record_keys)} 条记录的 candidate_ids "
                "与 final_ids 完全一致，排名未改变。"
                if not ranking_differences
                else "存在排名差异，固定排名重算不允许修改候选或最终排名。"
            ),
        ),
        _check(
            "common_valid_denominator",
            {
                "unpaired": 0,
                "config_counts": list(config_counts.values()),
                "common_valid_counts": sorted(
                    {row["common_valid_count"] for row in common_valid_rows}
                ),
            },
            {
                "unpaired": unpaired_total,
                "config_ids_identical": config_ids_identical,
                "denominators_identical": denominators_identical,
                "common_valid_counts": [
                    row["common_valid_count"] for row in common_valid_rows
                ],
            },
            config_ids_identical
            and denominators_identical
            and unpaired_total == 0,
            (
                "三版本使用同一批配置与有效题；每个配置的共同有效题："
                + "、".join(
                    f"{row['config_label']}={row['common_valid_count']}"
                    for row in common_valid_rows
                )
                + f"；未配对 {unpaired_total} 条。"
            ),
        ),
        _check(
            "pair_comparisons_count",
            expected_pair_count,
            {
                key: summaries[key]["pair_comparisons_count"]
                for key in VERSION_KEYS
            },
            pair_counts_ok,
            "三版本各自生成 C(配置数, 2) 对方案比较，12 组配置即 66 对。",
        ),
        _check(
            "repeatable_rescore",
            True,
            repeatability,
            repeatable_ok,
            (
                "同一输入重复重算得到完全相同的报告 ID 与内容。"
                if repeatable_ok
                else "重复重算结果不一致，请检查缓存或非确定性字段。"
            ),
        ),
    ]
    all_ok = all(check["ok"] for check in checks)
    deviations = [
        {
            "name": check["name"],
            "expected": check["expected"],
            "actual": check["actual"],
            "explanation": check["explanation"],
        }
        for check in checks
        if not check["ok"]
    ]

    # 三版本对照总表：每个配置一行，列出三版完整命中与主指标。
    config_table: list[dict[str, Any]] = []
    for base_config in summaries["v2"]["configs"]:
        run_id = base_config["run_id"]
        row: dict[str, Any] = {
            "run_id": run_id,
            "config_label": base_config["config_label"],
            "protocol": base_config.get("protocol"),
            "method": base_config.get("method"),
        }
        for key in VERSION_KEYS:
            match = next(
                (
                    item
                    for item in summaries[key]["configs"]
                    if item["run_id"] == run_id
                ),
                None,
            )
            row[key] = (
                {
                    "valid_count": match.get("valid_count"),
                    "complete_hits": match.get("complete_hits"),
                    "complete_hit_question_ids": list(
                        match.get("complete_hit_question_ids") or []
                    ),
                    "metrics": copy.deepcopy(match.get("metrics") or {}),
                }
                if match is not None
                else None
            )
        row["complete_hits_delta_v2_to_v3"] = (
            int(row["v3"]["complete_hits"] or 0)
            - int(row["v2"]["complete_hits"] or 0)
            if row["v3"] and row["v2"]
            else None
        )
        row["complete_hits_delta_v3_to_merged"] = (
            int(row["merged"]["complete_hits"] or 0)
            - int(row["v3"]["complete_hits"] or 0)
            if row["merged"] and row["v3"]
            else None
        )
        row["complete_hits_delta_v2_to_merged"] = (
            int(row["merged"]["complete_hits"] or 0)
            - int(row["v2"]["complete_hits"] or 0)
            if row["merged"] and row["v2"]
            else None
        )
        config_table.append(row)

    implementation_sha256 = _file_sha256(Path(__file__))
    manifest_runs = manifest.get("runs") or []
    report_core: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "report_version": RESCORE_REPORT_VERSION,
        "implementation_sha256": implementation_sha256,
        "stage": stage,
        "evidence_package": {
            "path": _relative_path(Path(evidence_package)),
            "manifest_sha256": _file_sha256(
                Path(evidence_package) / "manifest.json"
            ),
            "run_count": len(manifest_runs),
            "question_count": manifest.get("question_count"),
        },
        "fixed_rankings": {
            "run_ids": [
                str(item.get("run_id"))
                for item in manifest_runs
                if isinstance(item, Mapping)
            ],
            "config_count": config_counts["v2"],
            "question_count": summaries["v2"]["question_count"],
            "record_count": record_counts["v2"],
            "rankings_identical_across_versions": not ranking_differences,
            "ranking_differences": ranking_differences,
            "record_count_by_version": record_counts,
        },
        "annotation_inputs": {
            key: {
                "label": VERSION_LABELS[key],
                "version": summaries[key]["annotation_version"],
                "pool_version": summaries[key]["pool_version"],
                "path": summaries[key]["source_path"],
                "source_sha256": summaries[key]["source_sha256"],
                "content_sha256": summaries[key]["content_sha256"],
                "report_id": summaries[key]["report_id"],
                "annotation_summary": summaries[key]["annotation_summary"],
            }
            for key in VERSION_KEYS
        },
        "versions": summaries,
        "config_table": config_table,
        "common_valid_denominator": {
            "compared_question_ids": scored_question_ids,
            "configs": common_valid_rows,
            "common_valid_counts": [
                row["common_valid_count"] for row in common_valid_rows
            ],
            "unpaired_total": unpaired_total,
            "denominators_identical": denominators_identical,
        },
        "annotation_changes": annotation_diffs,
        "version_comparisons": version_comparisons,
        "repeatability": repeatability,
        "checks": checks,
        "deviations": deviations,
        "all_ok": all_ok,
        "limitations": [
            "只重放证据包内的固定排名，不重新运行检索、重排或改写模型。",
            "三个版本共用同一候选池与排名，不改变候选集合或索引。",
            "本比较只覆盖试验开发划分 12 题；不能据此冻结正式检索路径、参数或提示词。",
            "独立人工盲审为 0，AI 标注与确认判例不等于独立人工真值。",
            "正式 T11 实验尚未实现；本报告只提供冻结标注的对照重算结果。",
        ],
        "trace": {
            "rankings_replayed": True,
            "ranking_scores_rescaled": False,
            "metric_cache_used": False,
            "old_versions_preserved": True,
        },
    }
    report_id = _canonical_sha256(
        {
            "report_version": RESCORE_REPORT_VERSION,
            "implementation_sha256": implementation_sha256,
            "stage": stage,
            "evidence_manifest_sha256": report_core["evidence_package"][
                "manifest_sha256"
            ],
            "annotation_content_sha256": {
                key: report_core["annotation_inputs"][key]["content_sha256"]
                for key in VERSION_KEYS
            },
            "version_report_ids": {
                key: report_core["annotation_inputs"][key]["report_id"]
                for key in VERSION_KEYS
            },
        }
    )
    report = {
        "schema_version": SCHEMA_VERSION,
        "report_version": RESCORE_REPORT_VERSION,
        "report_id": report_id,
        **report_core,
    }
    return {
        "ok": all_ok,
        "report": report,
        "version_reports": reports,
    }


def _format_percentage(value: Any) -> str:
    if value is None:
        return "—"
    return f"{float(value) * 100:.1f}%"


def _format_metrics_cell(section: Mapping[str, Any] | None) -> str:
    if not section:
        return "—"
    metrics = section.get("metrics") or {}
    return (
        f"{section.get('complete_hits')}/{section.get('valid_count')} "
        f"({_format_percentage(metrics.get('complete_evidence_hit_at_5'))})"
    )


def render_rescore_markdown(report: Mapping[str, Any]) -> str:
    """生成中文 Markdown 对照报告。"""
    fixed = report["fixed_rankings"]
    comparisons = report["version_comparisons"]
    common = report["common_valid_denominator"]
    lines = [
        f"# 标注冻结三版本固定排名重算 {str(report['report_id'])[:16]}",
        "",
        f"- 报告 ID：`{report['report_id']}`",
        f"- 证据包：`{report['evidence_package']['path']}`",
        f"- 固定排名：{fixed['config_count']} 组配置 × "
        f"{fixed['question_count']} 题 = {fixed['record_count']} 条记录；"
        f"排名未改变：`{fixed['rankings_identical_across_versions']}`",
        f"- 共同有效分母："
        + "、".join(
            f"{row['config_label']}={row['common_valid_count']}"
            for row in common["configs"]
        )
        + f"；未配对 {common['unpaired_total']} 条",
        f"- 全部检查通过：`{report['all_ok']}`",
        "",
        "## 三版本成绩",
        "",
        "每格为“完整命中题数/有效题数（Complete Hit@5）”，分母为共同有效题数。",
        "",
        "| 配置 | v2 | v3（T15 仅修两项） | 合并冻结版 | Δ(v2→v3) | Δ(v3→合并) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in report["config_table"]:
        lines.append(
            f"| {row['config_label']} | {_format_metrics_cell(row.get('v2'))} | "
            f"{_format_metrics_cell(row.get('v3'))} | "
            f"{_format_metrics_cell(row.get('merged'))} | "
            f"{row.get('complete_hits_delta_v2_to_v3')} | "
            f"{row.get('complete_hits_delta_v3_to_merged')} |"
        )
    lines.extend(["", "## 变化来源", ""])
    for key, title in (
        ("v2_to_v3", "v2 → v3（T15 仅修两项）"),
        ("v3_to_merged", "v3 → 合并冻结版"),
        ("v2_to_merged", "v2 → 合并冻结版"),
    ):
        comparison = comparisons[key]
        lines.extend(
            [
                f"### {title}",
                "",
                f"- 标注改动的题块对：{comparison['annotation_change_count']} 项",
                f"- 指标变化的配置数：{comparison['changed_config_count']} / {len(comparison['configs'])}",
                f"- 指标变化的逐配置记录：{comparison['changed_record_count']} 条",
                f"- 变化题号：{', '.join(comparison['changed_question_ids']) or '无'}",
                f"- 66 对方案比较中主指标变化：{comparison['pair_comparisons_changed_count']} / {comparison['pair_comparisons_total']}"
                f"（含次要指标变化共 {comparison['pair_comparisons_any_changed_count']} 对）",
                "",
            ]
        )
        for row in comparison["configs"]:
            if not row["changed_question_ids"]:
                continue
            lines.append(
                f"- {row['config_label']}：完整命中 "
                f"{row['complete_hits_before']} → {row['complete_hits_after']}；"
                f"变化题号 {', '.join(row['changed_question_ids'])}"
            )
        changed_records = comparison["changed_records"]
        if changed_records:
            lines.extend(
                [
                    "",
                    "| 配置 | 题号 | 变化字段 | 命中前五中的改动块 |",
                    "|---|---|---|---|",
                ]
            )
            for record in changed_records:
                lines.append(
                    f"| {record['config_label']} | {record['question_id']} | "
                    f"{', '.join(record['changed_fields'])} | "
                    f"{', '.join(record['changed_pairs_in_final_top5']) or '无'} |"
                )
        lines.append("")
    lines.extend(["## 检查与偏差", ""])
    for check in report["checks"]:
        status = "通过" if check["ok"] else "失败"
        lines.append(
            f"- `{check['name']}`：{status}。{check['explanation']}"
        )
    lines.append("")
    if report.get("deviations"):
        lines.append("### 偏差")
        for item in report["deviations"]:
            lines.append(
                f"- `{item['name']}`：{item['explanation']}"
            )
        lines.append("")
    lines.extend(["## 限制", ""])
    for limitation in report.get("limitations", []):
        lines.append(f"- {limitation}")
    lines.append("")
    return "\n".join(lines)


def _compact_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "report_version": RESCORE_REPORT_VERSION,
        "report_id": report["report_id"],
        "evidence_package": report["evidence_package"],
        "fixed_rankings": report["fixed_rankings"],
        "annotation_inputs": report["annotation_inputs"],
        "config_table": report["config_table"],
        "common_valid_denominator": report["common_valid_denominator"],
        "change_summary": {
            key: {
                "annotation_change_count": comparison[
                    "annotation_change_count"
                ],
                "changed_config_count": comparison["changed_config_count"],
                "changed_record_count": comparison["changed_record_count"],
                "changed_question_ids": comparison["changed_question_ids"],
                "pair_comparisons_changed_count": comparison[
                    "pair_comparisons_changed_count"
                ],
                "pair_comparisons_any_changed_count": comparison[
                    "pair_comparisons_any_changed_count"
                ],
                "pair_comparisons_total": comparison[
                    "pair_comparisons_total"
                ],
            }
            for key, comparison in report["version_comparisons"].items()
        },
        "checks": [
            {
                "name": check["name"],
                "ok": check["ok"],
                "explanation": check["explanation"],
            }
            for check in report["checks"]
        ],
        "all_ok": report["all_ok"],
        "limitations": report["limitations"],
    }


def write_label_rescore_results(
    result: Mapping[str, Any],
    *,
    output_root: Path,
    summary_path: Path | None = None,
) -> dict[str, Any]:
    """写出完整重算报告、三版本评分报告、Markdown 与可选摘要。"""
    report = result["report"]
    report_id = str(report["report_id"])
    output_dir = Path(output_root) / f"label-freeze-rescore-{report_id[:16]}"
    version_reports = result.get("version_reports") or {}
    files: dict[str, bytes] = {
        "rescore-report.json": _json_bytes(report),
        "rescore-report.md": _text_bytes(
            render_rescore_markdown(report)
        ),
        "summary.json": _json_bytes(_compact_summary(report)),
    }
    for key in VERSION_KEYS:
        version_report = version_reports.get(key)
        if version_report is None:
            continue
        annotation_version = int(
            (version_report.get("annotation") or {}).get("version") or 0
        )
        files[
            f"versions/{key}-review-v{annotation_version:04d}.json"
        ] = _json_bytes(version_report)
    file_entries = []
    for relative_name, encoded in files.items():
        path = output_dir / relative_name
        _atomic_write_bytes(path, encoded)
        file_entries.append(
            {
                "path": relative_name,
                "bytes": len(encoded),
                "sha256": hashlib.sha256(encoded).hexdigest(),
            }
        )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "report_version": RESCORE_REPORT_VERSION,
        "report_id": report_id,
        "all_ok": report.get("all_ok"),
        "files": file_entries,
    }
    manifest_path = output_dir / "manifest.json"
    _atomic_write_bytes(manifest_path, _json_bytes(manifest))
    summary_written = None
    if summary_path is not None:
        summary_path = Path(summary_path)
        _atomic_write_bytes(
            summary_path, _json_bytes(_compact_summary(report))
        )
        summary_written = str(summary_path)
    return {
        "report_id": report_id,
        "output_dir": str(output_dir),
        "report_path": str(output_dir / "rescore-report.json"),
        "markdown_path": str(output_dir / "rescore-report.md"),
        "summary_path": summary_written,
        "manifest_path": str(manifest_path),
        "files": file_entries,
    }


def format_rescore_result(result: Mapping[str, Any]) -> str:
    report = result["report"]
    lines = [
        f"三版本固定排名重算：{report['report_id']}",
        (
            f"固定 {report['fixed_rankings']['config_count']} 组 × "
            f"{report['fixed_rankings']['question_count']} 题 = "
            f"{report['fixed_rankings']['record_count']} 条；"
            f"排名一致：{report['fixed_rankings']['rankings_identical_across_versions']}"
        ),
    ]
    for row in report["config_table"]:
        v2 = row.get("v2") or {}
        v3 = row.get("v3") or {}
        merged = row.get("merged") or {}
        lines.append(
            f"{row['config_label']}：v2 {v2.get('complete_hits')}/"
            f"{v2.get('valid_count')} → v3 {v3.get('complete_hits')}/"
            f"{v3.get('valid_count')} → 合并 "
            f"{merged.get('complete_hits')}/{merged.get('valid_count')}"
        )
    for key, title in (
        ("v2_to_v3", "v2→v3"),
        ("v3_to_merged", "v3→合并"),
        ("v2_to_merged", "v2→合并"),
    ):
        comparison = report["version_comparisons"][key]
        lines.append(
            f"{title}：改动题块对 {comparison['annotation_change_count']}，"
            f"变化题号 {len(comparison['changed_question_ids'])}，"
            f"变化配置 {comparison['changed_config_count']}，"
            f"配对比较主指标变化 {comparison['pair_comparisons_changed_count']}/"
            f"{comparison['pair_comparisons_total']}（含次要指标 "
            f"{comparison['pair_comparisons_any_changed_count']}/"
            f"{comparison['pair_comparisons_total']}）"
        )
    for check in report["checks"]:
        lines.append(
            f"[{'通过' if check['ok'] else '失败'}] {check['name']}："
            f"{check['explanation']}"
        )
    return "\n".join(lines)
