"""正式开发集证据包的预检、归档、校验与重放。"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from myagent.review_common import (
    canonical_sha256,
    normalized_file_sha256,
    raw_file_sha256,
    read_json_object,
)
from myagent.scoring_report import (
    build_retrieval_report,
    load_question_catalog,
)


SCHEMA_VERSION = 1
PACKAGE_VERSION = "formal-evidence-v1"
MANIFEST_NAME = "manifest.json"
DEV_CONFIG_LABELS = (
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
VALIDATION_CONFIG_LABELS = ("P1-B", "P1-DR", "P2-H", "P2-HR")
VALIDATION_SUPPORT_CONFIG_LABELS = ("P1-D",)
EXPECTED_CONFIG_LABELS = DEV_CONFIG_LABELS
STAGE_PROFILES = {
    "dev": {
        "report_stage": "dev",
        "question_prefix": "DEV-",
        "expected_config_labels": DEV_CONFIG_LABELS,
        "support_config_labels": (),
    },
    "validation": {
        "report_stage": "validation",
        "question_prefix": "VAL-",
        "expected_config_labels": VALIDATION_CONFIG_LABELS,
        "support_config_labels": VALIDATION_SUPPORT_CONFIG_LABELS,
    },
}
BASE_METHODS = ("bm25", "dense", "hybrid")
SUCCESS_STATUSES = {"completed", "completed_empty"}
REMOVED_BODY_FIELDS = ("text", "snippet")


def _normalize_stage(stage: str | None) -> str:
    normalized = str(stage or "dev").strip().lower()
    if normalized == "val":
        normalized = "validation"
    if normalized not in STAGE_PROFILES:
        raise ValueError(f"不支持的正式证据阶段：{stage!r}")
    return normalized


def _stage_profile(stage: str | None) -> tuple[str, dict[str, Any]]:
    normalized = _normalize_stage(stage)
    return normalized, STAGE_PROFILES[normalized]


def _json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    ).encode("utf-8")


def _write_bytes(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _write_json(path: Path, payload: Any) -> None:
    _write_bytes(path, _json_bytes(payload))


def _parse_method(method: Any) -> tuple[str, bool]:
    value = str(method or "").strip().lower()
    rerank = value.endswith("_rerank")
    base_method = value.removesuffix("_rerank")
    if base_method not in BASE_METHODS:
        raise ValueError(f"未知检索方法：{method or '<empty>'}")
    return base_method, rerank


def _config_label(protocol: str, method: str) -> str:
    base_method, rerank = _parse_method(method)
    code = {"bm25": "B", "dense": "D", "hybrid": "H"}[base_method]
    return f"{protocol}-{code}{'R' if rerank else ''}"


def _load_catalog_for_ids(
    question_root: Path, question_ids: Sequence[str]
) -> dict[str, dict[str, Any]]:
    catalog = load_question_catalog(Path(question_root))
    missing = [question_id for question_id in question_ids if question_id not in catalog]
    if missing:
        raise ValueError(
            "题库中缺少运行计划题号：" + "、".join(sorted(missing))
        )
    return {
        question_id: catalog[question_id]
        for question_id in sorted(question_ids)
    }


def _locate_question_file(
    question_root: Path, question_id: str
) -> tuple[Path, str | None]:
    root = Path(question_root)
    for split in ("dev", "val"):
        candidate = root / split / f"{question_id}.json"
        if candidate.is_file():
            return candidate, split
    candidate = root / f"{question_id}.json"
    if candidate.is_file():
        return candidate, None
    raise FileNotFoundError(f"题库中未找到题目 {question_id}：{root}")


def _strip_body_fields(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            key: _strip_body_fields(item)
            for key, item in value.items()
            if key not in REMOVED_BODY_FIELDS
        }
    if isinstance(value, list):
        return [_strip_body_fields(item) for item in value]
    return value


def _body_field_paths(value: Any, prefix: str = "") -> list[str]:
    paths: list[str] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if key in REMOVED_BODY_FIELDS:
                paths.append(path)
                continue
            paths.extend(_body_field_paths(item, path))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            if isinstance(item, (Mapping, list)):
                paths.extend(_body_field_paths(item, f"{prefix}[{index}]"))
    return paths


def _chunk_ids(items: Any, label: str) -> list[str]:
    if not isinstance(items, list):
        raise ValueError(f"{label}必须是列表")
    result: list[str] = []
    for item in items:
        chunk_id = item.get("chunk_id") if isinstance(item, Mapping) else item
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError(f"{label}含无效块 ID")
        result.append(chunk_id)
    if len(result) != len(set(result)):
        raise ValueError(f"{label}含重复块 ID")
    return result


def _result_top5(result: Mapping[str, Any], *, rerank: bool) -> list[str]:
    if rerank:
        for key in ("final_top5", "reranked_top5"):
            if result.get(key) is not None:
                return _chunk_ids(result[key], f"重排 {key}")[:5]
        if isinstance(result.get("reranked_candidates"), list):
            return _chunk_ids(
                result["reranked_candidates"], "重排候选"
            )[:5]
        return []
    for key in ("direct_top5", "final_top5"):
        if result.get(key) is not None:
            return _chunk_ids(result[key], f"直接 {key}")[:5]
    return _chunk_ids(result.get("candidates", []), "候选")[:5]


def _summary_count(summary: Mapping[str, Any], key: str) -> int | None:
    value = summary.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _read_run_record(
    run_dir: Path,
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    summary_path = run_dir / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"运行缺少 summary.json：{run_dir}")
    summary = read_json_object(summary_path, "运行摘要")
    run_id = str(summary.get("run_id") or run_dir.name).strip()
    if not run_id:
        raise ValueError(f"运行缺少 run_id：{run_dir}")
    protocol = str(summary.get("protocol") or "").strip().upper()
    if protocol not in {"P1", "P2"}:
        raise ValueError(f"运行协议无效：{run_id} = {protocol!r}")
    method = str(summary.get("method") or "").strip().lower()
    base_method, rerank = _parse_method(method)
    rerank_flag = (
        summary.get("rerank_enabled") is True
        or summary.get("reranker") is not None
        or rerank
    )
    if rerank and not rerank_flag:
        raise ValueError(f"重排运行缺少 rerank_enabled：{run_id}")
    planned_raw = summary.get("planned_question_ids")
    if not isinstance(planned_raw, list) or not planned_raw:
        raise ValueError(f"运行摘要缺少 planned_question_ids：{run_id}")
    planned_ids = [str(item) for item in planned_raw]
    if len(planned_ids) != len(set(planned_ids)):
        raise ValueError(f"运行计划题号重复：{run_id}")
    return {
        "run_dir": run_dir,
        "summary_path": summary_path,
        "summary": summary,
        "summary_sha256": raw_file_sha256(summary_path),
        "run_id": run_id,
        "run_version": summary.get("run_version"),
        "protocol": protocol,
        "method": method,
        "base_method": base_method,
        "rerank_enabled": bool(rerank_flag),
        "config_label": _config_label(protocol, method),
        "planned_question_ids": planned_ids,
    }


def _read_rewrite_identity(
    rewrite_run_dir: Path,
    question_ids: Sequence[str],
) -> dict[str, Any]:
    rewrite_run_dir = Path(rewrite_run_dir)
    summary_path = rewrite_run_dir / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"P2 改写批次摘要不存在：{summary_path}")
    summary = read_json_object(summary_path, "P2 改写批次摘要")
    if str(summary.get("protocol") or "").strip().upper() != "P2":
        raise ValueError("改写批次不是 P2 协议")
    run_id = str(summary.get("run_id") or "").strip()
    if not run_id:
        raise ValueError("P2 改写摘要缺少 run_id")
    snapshots: dict[str, dict[str, Any]] = {}
    for question_id in question_ids:
        path = rewrite_run_dir / "questions" / f"{question_id}.json"
        if not path.is_file():
            raise FileNotFoundError(
                f"P2 改写快照不存在：{question_id}（{path}）"
            )
        payload = read_json_object(path, "P2 查询快照")
        query = payload.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"P2 改写快照缺少有效查询：{question_id}")
        snapshots[question_id] = {
            "path": path,
            "sha256": raw_file_sha256(path),
            "query": query,
            "status": payload.get("status"),
        }
    return {
        "run_dir": rewrite_run_dir,
        "summary_path": summary_path,
        "summary": summary,
        "summary_sha256": raw_file_sha256(summary_path),
        "run_id": run_id,
        "run_version": summary.get("run_version"),
        "snapshots": snapshots,
    }


def inspect_formal_runs(
    run_dirs: Sequence[Path],
    *,
    question_root: Path,
    rewrite_run_dir: Path,
    stage: str = "dev",
) -> dict[str, Any]:
    """核对阶段配置、题目覆盖、P2 快照与重排来源；失败时给出可读错误。"""
    normalized_stage, profile = _stage_profile(stage)
    expected_labels = tuple(profile["expected_config_labels"])
    support_labels = tuple(profile["support_config_labels"])
    approved_labels = set(expected_labels) | set(support_labels)
    run_paths = [Path(path) for path in run_dirs]
    errors: list[str] = []
    warnings: list[str] = []
    all_records: list[dict[str, Any]] = []
    seen_run_ids: set[str] = set()
    for run_path in run_paths:
        try:
            record = _read_run_record(run_path)
        except (OSError, ValueError) as error:
            errors.append(f"{run_path}：{error}")
            continue
        if record["run_id"] in seen_run_ids:
            errors.append(f"运行 ID 重复：{record['run_id']}")
            continue
        seen_run_ids.add(record["run_id"])
        all_records.append(record)

    labels = Counter(str(record["config_label"]) for record in all_records)
    label_issues = [
        f"{label}（{labels.get(label, 0)} 个）"
        for label in expected_labels
        if labels.get(label, 0) != 1
    ]
    support_issues = [
        f"{label}（{labels.get(label, 0)} 个）"
        for label in support_labels
        if labels.get(label, 0) != 1
    ]
    unexpected = sorted(set(labels) - approved_labels)
    if label_issues:
        errors.append(
            f"配置未达到 {len(expected_labels)} 组且每组唯一："
            + "、".join(label_issues)
        )
    if support_issues:
        errors.append(
            f"支持运行未达到 {len(support_labels)} 组且每组唯一："
            + "、".join(support_issues)
        )
    if unexpected:
        errors.append("出现未批准配置：" + "、".join(unexpected))

    records = [
        record
        for record in all_records
        if record["config_label"] in set(expected_labels)
    ]
    support_records = [
        record
        for record in all_records
        if record["config_label"] in set(support_labels)
    ]
    planned_sets = {
        tuple(sorted(record["planned_question_ids"]))
        for record in all_records
    }
    if len(planned_sets) > 1:
        errors.append("各运行的计划题号集合不一致")
    question_ids = (
        list(next(iter(planned_sets)))
        if planned_sets
        else []
    )
    question_prefix = str(profile["question_prefix"])
    wrong_prefix = sorted(
        question_id
        for question_id in question_ids
        if not question_id.startswith(question_prefix)
    )
    if wrong_prefix:
        errors.append(
            f"题号前缀不符合 {normalized_stage} 阶段（{question_prefix}）："
            + "、".join(wrong_prefix[:10])
        )
    catalog: dict[str, dict[str, Any]] = {}
    if question_ids:
        try:
            catalog = _load_catalog_for_ids(question_root, question_ids)
        except (OSError, ValueError) as error:
            errors.append(str(error))

    try:
        rewrite = _read_rewrite_identity(rewrite_run_dir, question_ids)
    except (OSError, ValueError) as error:
        rewrite = None
        errors.append(str(error))

    records_by_id = {record["run_id"]: record for record in all_records}
    results_by_run: dict[str, dict[str, dict[str, Any]]] = {}
    result_paths: dict[tuple[str, str], Path] = {}
    for record in all_records:
        run_id = record["run_id"]
        run_dir: Path = record["run_dir"]
        summary = record["summary"]
        result_map: dict[str, dict[str, Any]] = {}
        status_counts: Counter[str] = Counter()
        missing_questions: list[str] = []
        for question_id in record["planned_question_ids"]:
            path = run_dir / "questions" / f"{question_id}.json"
            if not path.is_file():
                missing_questions.append(question_id)
                continue
            try:
                payload = read_json_object(path, "题目运行结果")
            except (OSError, ValueError) as error:
                errors.append(
                    f"运行 {run_id} 的 {question_id} 结果无法读取：{error}"
                )
                continue
            if payload.get("question_id") not in (None, question_id):
                errors.append(
                    f"运行 {run_id} 的 {question_id} 结果题号不一致："
                    f"{payload.get('question_id')}"
                )
            if payload.get("run_id") not in (None, run_id):
                errors.append(
                    f"运行 {run_id} 的 {question_id} 结果运行 ID 不一致："
                    f"{payload.get('run_id')}"
                )
            status = str(payload.get("status") or "failed")
            status_counts[status] += 1
            result_map[question_id] = payload
            result_paths[(run_id, question_id)] = path
            if status not in SUCCESS_STATUSES:
                errors.append(
                    f"运行 {run_id} 的 {question_id} 未完成：status={status}"
                )
                continue
            try:
                candidates = _chunk_ids(
                    payload.get("candidates", []), "候选排名"
                )
                if len(candidates) > 20:
                    raise ValueError("候选排名超过 20 块")
                top5 = _result_top5(
                    payload, rerank=record["rerank_enabled"]
                )
                if len(top5) > 5:
                    raise ValueError("最终排名超过 5 块")
                if not set(top5).issubset(candidates):
                    raise ValueError("最终排名包含候选集以外的块")
                if status == "completed_empty" and (candidates or top5):
                    raise ValueError("空结果却含候选或最终排名")
                if record["rerank_enabled"]:
                    ranked = _chunk_ids(
                        payload.get("reranked_candidates", []),
                        "重排候选",
                    )
                    if set(ranked) != set(candidates) or len(ranked) != len(candidates):
                        raise ValueError("重排改变了候选集合")
                    if ranked[:5] != top5:
                        raise ValueError("重排最终前五与重排候选前五不一致")
                    rerank_info = payload.get("rerank") or {}
                    if (
                        isinstance(rerank_info, Mapping)
                        and rerank_info.get("candidate_set_preserved") is False
                    ):
                        raise ValueError("重排结果声明候选集合未保留")
            except ValueError as error:
                errors.append(
                    f"运行 {run_id} 的 {question_id} 排名无效：{error}"
                )
        if missing_questions:
            errors.append(
                f"运行 {run_id} 缺少结果文件："
                + "、".join(missing_questions)
            )
        actual_counts = {
            "completed": status_counts.get("completed", 0),
            "empty": status_counts.get("completed_empty", 0),
            "failed": sum(
                value
                for status, value in status_counts.items()
                if status not in SUCCESS_STATUSES
            ),
            "pending": 0,
        }
        for summary_key, actual_value in actual_counts.items():
            declared = _summary_count(summary, summary_key)
            if declared is not None and declared != actual_value:
                errors.append(
                    f"运行 {run_id} 摘要 {summary_key}={declared} "
                    f"与逐题结果 {actual_value} 不一致"
                )
        planned_declared = _summary_count(summary, "planned")
        if planned_declared is not None and planned_declared != len(
            record["planned_question_ids"]
        ):
            errors.append(
                f"运行 {run_id} 摘要 planned={planned_declared} "
                f"与 planned_question_ids 数量 {len(record['planned_question_ids'])} 不一致"
            )
        record["status_counts"] = dict(status_counts)
        results_by_run[run_id] = result_map

    # P1 查询必须是题目原独立问句；P2 必须共用固定改写快照。
    for record in all_records:
        run_id = record["run_id"]
        for question_id in record["planned_question_ids"]:
            payload = results_by_run.get(run_id, {}).get(question_id)
            if payload is None or payload.get("status") not in SUCCESS_STATUSES:
                continue
            question = catalog.get(question_id)
            query = payload.get("query")
            if not isinstance(query, str) or not query.strip():
                errors.append(
                    f"运行 {run_id} 的 {question_id} 缺少有效查询"
                )
                continue
            if record["protocol"] == "P1":
                expected_query = (
                    question.get("standalone_query")
                    if isinstance(question, Mapping)
                    else None
                )
                if expected_query is not None and query != expected_query:
                    errors.append(
                        f"运行 {run_id} 的 {question_id} 查询偏离题目独立原问"
                    )
                if payload.get("rewrite_snapshot") is not None:
                    errors.append(
                        f"P1 运行 {run_id} 不应包含改写快照：{question_id}"
                    )
            elif rewrite is not None:
                snapshot = payload.get("rewrite_snapshot")
                expected_snapshot = rewrite["snapshots"][question_id]
                if not isinstance(snapshot, Mapping):
                    errors.append(
                        f"P2 运行 {run_id} 的 {question_id} 缺少改写快照"
                    )
                    continue
                if snapshot.get("sha256") != expected_snapshot["sha256"]:
                    errors.append(
                        f"P2 运行 {run_id} 的 {question_id} 改写快照摘要"
                        "与改写批次不一致"
                    )
                if snapshot.get("run_id") not in (
                    None,
                    expected_snapshot.get("run_id"),
                    rewrite["run_id"],
                ):
                    errors.append(
                        f"P2 运行 {run_id} 的 {question_id} 改写运行 ID 不一致"
                    )
                if query != expected_snapshot["query"]:
                    errors.append(
                        f"P2 运行 {run_id} 的 {question_id} 查询"
                        "与改写快照不一致"
                    )

    # 重排来源与候选不变量。
    rerank_source_checks = 0
    for record in all_records:
        if not record["rerank_enabled"]:
            continue
        run_id = record["run_id"]
        source_info = record["summary"].get("source_run") or {}
        source_run_id = str(
            source_info.get("run_id")
            or next(
                (
                    str(payload.get("source_run_id"))
                    for payload in results_by_run.get(run_id, {}).values()
                    if payload.get("source_run_id")
                ),
                "",
            )
        ).strip()
        source_record = records_by_id.get(source_run_id)
        if source_record is None:
            errors.append(
                f"重排运行 {run_id} 的来源运行不在本次阶段运行中："
                f"{source_run_id or '<empty>'}"
            )
            continue
        if source_record["rerank_enabled"]:
            errors.append(
                f"重排运行 {run_id} 的来源也是重排运行：{source_run_id}"
            )
            continue
        if (
            source_record["protocol"] != record["protocol"]
            or source_record["base_method"] != record["base_method"]
        ):
            errors.append(
                f"重排运行 {run_id} 的来源配置不匹配：{source_run_id}"
            )
            continue
        expected_summary_sha = raw_file_sha256(
            source_record["summary_path"]
        )
        declared_summary_sha = source_info.get("summary_sha256")
        if declared_summary_sha not in (None, expected_summary_sha):
            errors.append(
                f"重排运行 {run_id} 的来源摘要不一致："
                f"{source_run_id}"
            )
        for question_id in record["planned_question_ids"]:
            rerank_payload = results_by_run.get(run_id, {}).get(question_id)
            source_payload = results_by_run.get(source_run_id, {}).get(
                question_id
            )
            source_path = result_paths.get((source_run_id, question_id))
            if (
                rerank_payload is None
                or source_payload is None
                or source_path is None
            ):
                continue
            if rerank_payload.get("source_run_id") not in (
                None,
                source_run_id,
            ):
                errors.append(
                    f"重排运行 {run_id} 的 {question_id} 来源运行 ID 不一致"
                )
            if rerank_payload.get("source_run_version") not in (
                None,
                source_record["run_version"],
            ):
                errors.append(
                    f"重排运行 {run_id} 的 {question_id} 来源版本不一致"
                )
            actual_source_sha = raw_file_sha256(source_path)
            if rerank_payload.get("source_result_sha256") != actual_source_sha:
                errors.append(
                    f"重排运行 {run_id} 的 {question_id} 来源结果摘要不一致"
                )
            rerank_candidates = _chunk_ids(
                rerank_payload.get("candidates", []), "重排候选排名"
            )
            source_candidates = _chunk_ids(
                source_payload.get("candidates", []), "直接候选排名"
            )
            if rerank_candidates != source_candidates:
                errors.append(
                    f"重排运行 {run_id} 的 {question_id} 改变了来源候选集合或顺序"
                )
            rerank_source_checks += 1

    # 配对检查：每个重排配置都应有对应的直接检索来源。
    all_labels = {record["config_label"] for record in all_records}
    for label in expected_labels:
        if not label.endswith("R"):
            continue
        direct_label = label[:-1]
        if label in labels and direct_label not in all_labels:
            errors.append(
                f"重排配置 {label} 缺少直接检索配置 {direct_label}"
            )

    question_ids_sorted = sorted(question_ids)
    config_order = expected_labels + support_labels

    def record_sort_key(item: Mapping[str, Any]) -> tuple[int, str]:
        label = str(item["config_label"])
        return (
            config_order.index(label)
            if label in config_order
            else len(config_order),
            str(item["run_id"]),
        )

    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "stage": normalized_stage,
        "question_root": Path(question_root),
        "question_ids": question_ids_sorted,
        "catalog": catalog,
        "rewrite": rewrite,
        "records": sorted(records, key=record_sort_key),
        "support_records": sorted(support_records, key=record_sort_key),
        "results_by_run": results_by_run,
        "result_paths": result_paths,
        "rerank_source_checks": rerank_source_checks,
        "config_count": len(records),
        "expected_config_count": len(expected_labels),
        "support_count": len(support_records),
        "expected_support_count": len(support_labels),
    }


def preflight_formal_evidence(
    run_dirs: Sequence[Path],
    *,
    question_root: Path,
    rewrite_run_dir: Path,
    stage: str = "dev",
) -> dict[str, Any]:
    return inspect_formal_runs(
        run_dirs,
        question_root=question_root,
        rewrite_run_dir=rewrite_run_dir,
        stage=stage,
    )


def format_preflight(preflight: Mapping[str, Any]) -> str:
    question_ids = list(preflight.get("question_ids") or [])
    expected_configs = int(
        preflight.get("expected_config_count")
        or preflight.get("config_count")
        or 0
    )
    support_text = ""
    expected_support = int(preflight.get("expected_support_count") or 0)
    if expected_support:
        support_text = (
            f"，支持运行 {preflight.get('support_count', 0)}/"
            f"{expected_support}"
        )
    lines = [
        (
            f"正式证据预检：{'通过' if preflight.get('ok') else '失败'}；"
            f"配置 {preflight.get('config_count', 0)}/{expected_configs}"
            f"{support_text}；"
            f"题目 {len(question_ids)} 道"
        )
    ]
    if question_ids:
        lines.append(
            f"题号范围：{question_ids[0]}～{question_ids[-1]}"
        )
    for record in preflight.get("records") or []:
        counts = record.get("status_counts") or {}
        lines.append(
            f"- {record.get('config_label')} "
            f"{record.get('run_id')}："
            f"计划 {len(record.get('planned_question_ids') or [])}，"
            f"完成 {counts.get('completed', 0)}，"
            f"空 {counts.get('completed_empty', 0)}，"
            f"失败 {sum(value for key, value in counts.items() if key not in SUCCESS_STATUSES)}"
        )
    for record in preflight.get("support_records") or []:
        counts = record.get("status_counts") or {}
        lines.append(
            f"- 支持运行 {record.get('config_label')} "
            f"{record.get('run_id')}："
            f"计划 {len(record.get('planned_question_ids') or [])}，"
            f"完成 {counts.get('completed', 0)}，"
            f"空 {counts.get('completed_empty', 0)}，"
            f"失败 {sum(value for key, value in counts.items() if key not in SUCCESS_STATUSES)}"
        )
    lines.append(
        f"P2 改写快照核对：{'通过' if preflight.get('rewrite') else '失败'}；"
        f"重排来源核对 {preflight.get('rerank_source_checks', 0)} 个题号"
    )
    for warning in preflight.get("warnings") or []:
        lines.append(f"提示：{warning}")
    for error in preflight.get("errors") or []:
        lines.append(f"错误：{error}")
    return "\n".join(lines)


def _load_annotation_payload(path: Path) -> tuple[bytes, dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"标注文件不存在：{path}")
    data = path.read_bytes()
    try:
        payload = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"标注文件不是合法 JSON：{path}") from error
    if not isinstance(payload, dict) or not isinstance(
        payload.get("questions"), Mapping
    ):
        raise ValueError(f"标注文件缺少 questions：{path}")
    return data, payload


def _compacted_pool_files(
    review_pool_root: Path,
) -> tuple[dict[str, bytes], dict[str, Any]]:
    root = Path(review_pool_root)
    pool_path = root / "pool" / "pool.json"
    manifest_path = root / "pool" / "manifest.json"
    if not pool_path.is_file():
        raise FileNotFoundError(f"候选池不存在：{pool_path}")
    pool = read_json_object(pool_path, "候选池")
    pool_manifest = (
        read_json_object(manifest_path, "候选池清单")
        if manifest_path.is_file()
        else {}
    )
    original_sha = raw_file_sha256(pool_path)
    compacted = _strip_body_fields(pool)
    if isinstance(compacted, dict):
        compacted["compaction_note"] = (
            "已去除块正文与摘录字段；pool_version 保留原始值，"
            "原始完整候选池摘要见正式证据包清单。"
        )
    files = {
        "review/pool/pool.json": _json_bytes(compacted),
        "review/pool/manifest.json": _json_bytes(pool_manifest),
    }
    metadata = {
        "pool_included": True,
        "pool": "review/pool/pool.json",
        "pool_manifest": "review/pool/manifest.json",
        "pool_version": pool.get("pool_version"),
        "source_pool_sha256": original_sha,
        "source_pool_manifest_sha256": (
            raw_file_sha256(manifest_path)
            if manifest_path.is_file()
            else None
        ),
        "source_question_count": len(pool.get("questions") or {}),
    }
    return files, metadata


def build_formal_evidence_package(
    output_dir: Path,
    *,
    run_dirs: Sequence[Path],
    question_root: Path,
    annotations: Path,
    rewrite_run_dir: Path,
    review_pool_root: Path | None = None,
    approvals: Path | None = None,
    stage: str = "dev",
    overwrite: bool = False,
) -> dict[str, Any]:
    """把阶段配置运行、题目、P2 快照、标注与评分归档为不可变证据包。"""
    normalized_stage, profile = _stage_profile(stage)
    report_stage = str(profile["report_stage"])
    output_dir = Path(output_dir)
    approvals_record: dict[str, Any] | None = None
    approvals_files: dict[str, bytes] = {}
    if approvals is not None:
        approvals_path = Path(approvals)
        if not approvals_path.is_file():
            raise FileNotFoundError(f"批准记录不存在：{approvals_path}")
        approvals_bytes = approvals_path.read_bytes()
        approvals_files["approvals.json"] = approvals_bytes
        approvals_record = {
            "path": "approvals.json",
            "file_sha256": hashlib.sha256(approvals_bytes).hexdigest(),
        }
    if output_dir.exists() and any(output_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"证据包目录已存在且非空：{output_dir}；"
                "如确认覆盖请使用 overwrite=True"
            )
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    question_root = Path(question_root)
    preflight = inspect_formal_runs(
        run_dirs,
        question_root=question_root,
        rewrite_run_dir=rewrite_run_dir,
        stage=normalized_stage,
    )
    if not preflight["ok"]:
        raise ValueError(
            "正式证据预检失败：" + "；".join(preflight["errors"][:10])
        )
    question_ids = list(preflight["question_ids"])
    records = list(preflight["records"])
    support_records = list(preflight["support_records"])
    rewrite = preflight["rewrite"]
    assert rewrite is not None
    annotation_bytes, annotation_payload = _load_annotation_payload(
        annotations
    )

    question_files: dict[str, bytes] = {}
    question_rel_by_id: dict[str, str] = {}
    for question_id in question_ids:
        source, split = _locate_question_file(question_root, question_id)
        relative = (
            f"questions/{split}/{question_id}.json"
            if split
            else f"questions/{question_id}.json"
        )
        question_files[relative] = source.read_bytes()
        question_rel_by_id[question_id] = relative

    rewrite_run_id = str(rewrite["run_id"])
    rewrite_summary_rel = f"rewrites/{rewrite_run_id}/summary.json"
    rewrite_attempts_rel = f"rewrites/{rewrite_run_id}/attempts.jsonl"
    rewrite_files: dict[str, bytes] = {
        rewrite_summary_rel: rewrite["summary_path"].read_bytes(),
        **{
            f"rewrites/{rewrite_run_id}/questions/{question_id}.json": (
                rewrite["snapshots"][question_id]["path"].read_bytes()
            )
            for question_id in question_ids
        },
    }
    attempts_path = Path(rewrite["run_dir"]) / "attempts.jsonl"
    if attempts_path.is_file():
        rewrite_files[rewrite_attempts_rel] = attempts_path.read_bytes()

    run_files: dict[str, bytes] = {}
    def archive_run_record(record: Mapping[str, Any]) -> dict[str, Any]:
        run_id = str(record["run_id"])
        base = f"runs/retrieval/{run_id}"
        run_files[f"{base}/summary.json"] = Path(
            record["summary_path"]
        ).read_bytes()
        attempts = Path(record["run_dir"]) / "attempts.jsonl"
        attempts_rel = f"{base}/attempts.jsonl"
        if attempts.is_file():
            run_files[attempts_rel] = attempts.read_bytes()
        result_files: dict[str, str] = {}
        for question_id in question_ids:
            source_path = preflight["result_paths"][(run_id, question_id)]
            payload = copy.deepcopy(
                preflight["results_by_run"][run_id][question_id]
            )
            snapshot = payload.get("rewrite_snapshot")
            if isinstance(snapshot, dict):
                snapshot["path"] = (
                    f"rewrites/{rewrite_run_id}/questions/"
                    f"{question_id}.json"
                )
            compacted = _strip_body_fields(payload)
            relative = f"{base}/questions/{question_id}.json"
            run_files[relative] = _json_bytes(compacted)
            result_files[question_id] = relative
        return {
            "run_id": run_id,
            "run_version": record["run_version"],
            "config_label": record["config_label"],
            "protocol": record["protocol"],
            "method": record["method"],
            "base_method": record["base_method"],
            "rerank_enabled": record["rerank_enabled"],
            "summary": f"{base}/summary.json",
            "attempts": (
                attempts_rel if attempts.is_file() else None
            ),
            "question_ids": question_ids,
            "result_files": result_files,
            "source_run_id": (
                (record["summary"].get("source_run") or {}).get(
                    "run_id"
                )
                if record["rerank_enabled"]
                else None
            ),
        }

    run_records = [
        archive_run_record(record) for record in records
    ]
    support_run_records = [
        archive_run_record(record) for record in support_records
    ]

    review_metadata: dict[str, Any] = {
        "pool_included": False,
        "pool": None,
        "pool_manifest": None,
        "pool_version": annotation_payload.get("pool_version"),
        "annotation": "review/annotation.json",
        "annotation_version": annotation_payload.get(
            "annotation_version", annotation_payload.get("version")
        ),
        "annotation_content_sha256": canonical_sha256(
            annotation_payload
        ),
        "annotation_file_sha256": None,
    }
    review_files: dict[str, bytes] = {
        "review/annotation.json": annotation_bytes,
    }
    if review_pool_root is not None:
        pool_files, pool_metadata = _compacted_pool_files(
            Path(review_pool_root)
        )
        review_files.update(pool_files)
        review_metadata.update(pool_metadata)
        pool_version = str(
            pool_metadata.get("pool_version") or ""
        ).strip()
        annotation_pool_version = str(
            annotation_payload.get("pool_version") or ""
        ).strip()
        if pool_version and annotation_pool_version != pool_version:
            raise ValueError(
                "标注 pool_version 与候选池不一致："
                f"{annotation_pool_version} != {pool_version}"
            )

    for relative, data in {
        **question_files,
        **run_files,
        **rewrite_files,
        **review_files,
        **approvals_files,
    }.items():
        _write_bytes(output_dir / relative, data)

    package_run_dirs = [
        output_dir / "runs" / "retrieval" / str(record["run_id"])
        for record in run_records
    ]
    report = build_retrieval_report(
        package_run_dirs,
        question_root=output_dir / "questions",
        annotations=output_dir / "review" / "annotation.json",
        stage=report_stage,
    )
    report_id = str(report["report_id"])
    report_rel = f"reports/report-{report_id[:16]}"
    _write_json(output_dir / report_rel / "report.json", report)
    _write_json(
        output_dir / report_rel / "question-results.json",
        report.get("question_results", []),
    )
    _write_json(
        output_dir / report_rel / "pair-comparisons.json",
        report.get("pair_comparisons", []),
    )
    report_manifest = {
        "schema_version": SCHEMA_VERSION,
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
        "report_sha256": canonical_sha256(report),
    }
    _write_json(
        output_dir / report_rel / "manifest.json", report_manifest
    )

    file_entries: list[dict[str, Any]] = []
    for path in sorted(output_dir.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(output_dir).as_posix()
        if relative == MANIFEST_NAME:
            continue
        data = path.read_bytes()
        file_entries.append(
            {
                "path": relative,
                "bytes": len(data),
                "sha256": raw_file_sha256(path),
            }
        )

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "package_version": PACKAGE_VERSION,
        "stage": report_stage,
        "question_count": len(question_ids),
        "question_ids": question_ids,
        "run_count": len(run_records),
        "runs": run_records,
        "support_run_count": len(support_run_records),
        "support_runs": support_run_records,
        "rewrite_run_ids": [rewrite_run_id],
        "rewrites": [
            {
                "run_id": rewrite_run_id,
                "run_version": rewrite["run_version"],
                "summary": rewrite_summary_rel,
                "attempts": (
                    rewrite_attempts_rel
                    if attempts_path.is_file()
                    else None
                ),
                "question_ids": question_ids,
            }
        ],
        "review": review_metadata,
        "approvals": approvals_record,
        "preflight": {
            "config_count": preflight["config_count"],
            "expected_config_count": preflight[
                "expected_config_count"
            ],
            "support_count": preflight["support_count"],
            "expected_support_count": preflight[
                "expected_support_count"
            ],
            "question_count": len(question_ids),
            "rerank_source_checks": preflight[
                "rerank_source_checks"
            ],
        },
        "compaction": {
            "removed_fields": list(REMOVED_BODY_FIELDS),
            "note": (
                "运行结果和候选池去除块正文与摘录字段，保留块身份、"
                "定位、分数与重排字段；题目、改写快照和标注原样保存。"
            ),
        },
        "expected_report_id": report_id,
        "report": {
            "report_id": report_id,
            "report_dir": report_rel,
            "report": f"{report_rel}/report.json",
            "question_results": (
                f"{report_rel}/question-results.json"
            ),
            "pair_comparisons": (
                f"{report_rel}/pair-comparisons.json"
            ),
            "manifest": f"{report_rel}/manifest.json",
        },
        "files": file_entries,
    }
    _write_json(output_dir / MANIFEST_NAME, manifest)
    verification = verify_formal_evidence(output_dir)
    if not verification["ok"]:
        raise ValueError(
            "正式证据包自检失败："
            + "；".join(verification["errors"][:10])
        )
    return {
        "package_dir": str(output_dir),
        "manifest_path": str(output_dir / MANIFEST_NAME),
        "package_version": PACKAGE_VERSION,
        "question_count": len(question_ids),
        "run_count": len(run_records),
        "file_count": len(file_entries),
        "total_bytes": sum(entry["bytes"] for entry in file_entries),
        "expected_report_id": report_id,
        "report_dir": str(output_dir / report_rel),
        "verified": True,
    }


def load_formal_manifest(package_dir: Path) -> dict[str, Any]:
    package_dir = Path(package_dir)
    manifest_path = package_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"正式证据包缺少清单：{manifest_path}")
    manifest = read_json_object(manifest_path, "正式证据包清单")
    if manifest.get("package_version") != PACKAGE_VERSION:
        raise ValueError(
            "不支持的正式证据包版本："
            f"{manifest.get('package_version')}"
        )
    return manifest


def _rebuild_selection_report(
    package_dir: Path, manifest: Mapping[str, Any]
) -> dict[str, Any]:
    runs = manifest.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError("正式证据包清单缺少 runs")
    run_dirs = [
        package_dir / "runs" / "retrieval" / str(run["run_id"])
        for run in runs
    ]
    review = manifest.get("review") or {}
    annotation_rel = str(
        review.get("annotation") or "review/annotation.json"
    )
    return build_retrieval_report(
        run_dirs,
        question_root=package_dir / "questions",
        annotations=package_dir / annotation_rel,
        stage=str(
            _stage_profile(manifest.get("stage") or "dev")[1][
                "report_stage"
            ]
        ),
    )


def verify_formal_evidence(
    package_dir: Path, *, rebuild_report: bool = True
) -> dict[str, Any]:
    package_dir = Path(package_dir)
    manifest = load_formal_manifest(package_dir)
    errors: list[str] = []
    listed: dict[str, Mapping[str, Any]] = {}
    for entry in manifest.get("files", []):
        if not isinstance(entry, Mapping):
            errors.append("清单 files 含非对象条目")
            continue
        relative = str(entry.get("path") or "")
        if not relative:
            errors.append("清单 files 条目缺少 path")
            continue
        if relative in listed:
            errors.append(f"清单路径重复：{relative}")
            continue
        listed[relative] = entry
        path = package_dir / relative
        if not path.is_file():
            errors.append(f"缺少文件：{relative}")
            continue
        actual_bytes = path.stat().st_size
        if actual_bytes != entry.get("bytes"):
            errors.append(
                f"文件字节数不一致：{relative}；"
                f"期望 {entry.get('bytes')}，实际 {actual_bytes}"
            )
        actual_sha = raw_file_sha256(path)
        if actual_sha != entry.get("sha256"):
            errors.append(
                f"文件哈希不一致：{relative}；"
                f"期望 {entry.get('sha256')}，实际 {actual_sha}"
            )
    for path in sorted(package_dir.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(package_dir).as_posix()
        if relative == MANIFEST_NAME:
            continue
        if relative not in listed:
            errors.append(f"清单外文件：{relative}")

    question_count = int(manifest.get("question_count") or 0)
    run_count = int(manifest.get("run_count") or 0)
    normalized_stage, profile = _stage_profile(
        manifest.get("stage") or "dev"
    )
    expected_labels = set(profile["expected_config_labels"])
    support_labels = set(profile["support_config_labels"])
    labels = {
        str(run.get("config_label"))
        for run in manifest.get("runs", [])
        if isinstance(run, Mapping)
    }
    support_runs = manifest.get("support_runs") or []
    support_labels_seen = {
        str(run.get("config_label"))
        for run in support_runs
        if isinstance(run, Mapping)
    }
    if question_count < 1:
        errors.append("清单题目数量无效")
    if run_count != len(expected_labels):
        errors.append(
            f"清单计分运行数量应为 {len(expected_labels)}，实际 {run_count}"
        )
    if labels != expected_labels:
        errors.append(
            f"清单未覆盖 {normalized_stage} 阶段的全部批准配置"
        )
    if support_labels:
        if support_labels_seen != support_labels:
            errors.append(
                f"清单支持运行应为 {sorted(support_labels)}，"
                f"实际 {sorted(support_labels_seen)}"
            )
    elif support_runs or int(manifest.get("support_run_count") or 0):
        errors.append("开发集证据包不应包含支持运行")
    question_ids = list(manifest.get("question_ids") or [])
    question_prefix = str(profile["question_prefix"])
    wrong_prefix = sorted(
        question_id
        for question_id in question_ids
        if not str(question_id).startswith(question_prefix)
    )
    if wrong_prefix:
        errors.append(
            f"清单题号前缀不符合 {normalized_stage} 阶段："
            + "、".join(wrong_prefix[:10])
        )

    # 检查运行结果和候选池未泄漏正文。
    for run in list(manifest.get("runs", [])) + list(support_runs):
        if not isinstance(run, Mapping):
            continue
        for relative in (run.get("result_files") or {}).values():
            path = package_dir / str(relative)
            if not path.is_file():
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            leaked = _body_field_paths(payload)
            if leaked:
                errors.append(
                    f"紧凑结果残留正文字段：{relative} "
                    f"含 {','.join(leaked[:3])}"
                )
    pool_rel = (manifest.get("review") or {}).get("pool")
    if pool_rel:
        pool_path = package_dir / str(pool_rel)
        if pool_path.is_file():
            payload = json.loads(pool_path.read_text(encoding="utf-8"))
            leaked = _body_field_paths(payload)
            if leaked:
                errors.append(
                    "候选池残留正文字段：" + ",".join(leaked[:3])
                )

    actual_report_id: str | None = None
    if rebuild_report:
        try:
            report = _rebuild_selection_report(package_dir, manifest)
            actual_report_id = str(report.get("report_id") or "")
            if actual_report_id != manifest.get("expected_report_id"):
                errors.append(
                    "重放报告 ID 不一致：期望 "
                    f"{manifest.get('expected_report_id')}，"
                    f"实际 {actual_report_id}"
                )
            expected_records = question_count * run_count
            if len(report.get("question_results") or []) != expected_records:
                errors.append(
                    "逐题评分记录数不一致：期望 "
                    f"{expected_records}，实际 "
                    f"{len(report.get('question_results') or [])}"
                )
            if str(report.get("stage") or "") != normalized_stage:
                errors.append(
                    f"重放报告阶段应为 {normalized_stage}，"
                    f"实际 {report.get('stage')}"
                )
            if len(report.get("configs") or []) != run_count:
                errors.append(
                    f"重放报告配置数应为 {run_count}，"
                    f"实际 {len(report.get('configs') or [])}"
                )
            for config in report.get("configs") or []:
                if int(config.get("planned") or 0) != question_count:
                    errors.append(
                        f"配置 {config.get('run_id')} 计划题数不是 {question_count}"
                    )
                if int(config.get("valid_count") or 0) != question_count:
                    errors.append(
                        f"配置 {config.get('run_id')} 有效题数不是 {question_count}"
                    )
        except Exception as error:  # noqa: BLE001 - 汇总到校验结果
            errors.append(
                f"重放报告失败：{type(error).__name__}: {error}"
            )

    report_rel = (manifest.get("report") or {}).get("report")
    if report_rel:
        report_path = package_dir / str(report_rel)
        if report_path.is_file():
            saved = read_json_object(report_path, "归档评分报告")
            if saved.get("report_id") != manifest.get("expected_report_id"):
                errors.append("归档评分报告的 report_id 与清单不一致")
            if len(saved.get("question_results") or []) != (
                question_count * run_count
            ):
                errors.append("归档评分报告逐题记录数不完整")

    return {
        "ok": not errors,
        "package_dir": str(package_dir),
        "package_version": manifest.get("package_version"),
        "expected_report_id": manifest.get("expected_report_id"),
        "actual_report_id": actual_report_id,
        "report_id_match": actual_report_id
        == manifest.get("expected_report_id"),
        "file_count": len(listed),
        "total_bytes": sum(
            int(entry.get("bytes") or 0)
            for entry in listed.values()
        ),
        "question_count": question_count,
        "run_count": run_count,
        "support_run_count": len(support_runs),
        "errors": errors,
    }


def replay_formal_evidence(
    package_dir: Path, *, check_report_id: bool = True
) -> dict[str, Any]:
    package_dir = Path(package_dir)
    manifest = load_formal_manifest(package_dir)
    report = _rebuild_selection_report(package_dir, manifest)
    expected = manifest.get("expected_report_id")
    if check_report_id and report.get("report_id") != expected:
        raise ValueError(
            "重放报告 ID 与清单不一致：期望 "
            f"{expected}，实际 {report.get('report_id')}"
        )
    return report


def format_formal_verification(
    verification: Mapping[str, Any],
) -> str:
    status = "通过" if verification.get("ok") else "失败"
    lines = [
        f"正式证据包校验：{status}",
        f"证据包：{verification.get('package_dir')}",
        (
            f"文件 {verification.get('file_count')} 个，"
            f"共 {verification.get('total_bytes')} 字节"
        ),
        (
            f"题目 {verification.get('question_count')} 道，"
            f"配置 {verification.get('run_count')} 组"
        ),
    ]
    if int(verification.get("support_run_count") or 0):
        lines.append(
            f"支持运行 {verification.get('support_run_count')} 组"
        )
    lines.extend(
        [
            f"期望报告 ID：{verification.get('expected_report_id')}",
            f"重放报告 ID：{verification.get('actual_report_id')}",
        ]
    )
    for error in verification.get("errors", []):
        lines.append(f"错误：{error}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="formal-evidence",
        description="正式开发/验证集证据包预检、构建、校验与重放",
    )
    actions = parser.add_subparsers(dest="action", required=True)

    preflight = actions.add_parser(
        "preflight", help="核对阶段配置、题目覆盖、改写快照与重排来源"
    )
    preflight.add_argument("--question-root", type=Path, required=True)
    preflight.add_argument("--rewrite-run-dir", type=Path, required=True)
    preflight.add_argument(
        "--run", dest="run_dirs", action="append", type=Path, required=True
    )
    preflight.add_argument("--stage", default="dev")

    build = actions.add_parser(
        "build", help="生成正式开发/验证集证据包并自检"
    )
    build.add_argument("--output-dir", type=Path, required=True)
    build.add_argument("--question-root", type=Path, required=True)
    build.add_argument("--rewrite-run-dir", type=Path, required=True)
    build.add_argument(
        "--run", dest="run_dirs", action="append", type=Path, required=True
    )
    build.add_argument("--annotations", type=Path, required=True)
    build.add_argument("--review-pool-root", type=Path, default=None)
    build.add_argument("--approvals", type=Path, default=None)
    build.add_argument("--stage", default="dev")
    build.add_argument("--overwrite", action="store_true")

    verify = actions.add_parser("verify", help="校验证据包完整性与重放一致性")
    verify.add_argument("package_dir", type=Path)

    replay = actions.add_parser("replay", help="仅凭证据包重放统一评分报告")
    replay.add_argument("package_dir", type=Path)

    analyze = actions.add_parser(
        "analyze", help="仅凭证据包生成确定性分析汇总"
    )
    analyze.add_argument("package_dir", type=Path)
    analyze.add_argument("--output", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.action == "preflight":
            result = preflight_formal_evidence(
                args.run_dirs,
                question_root=args.question_root,
                rewrite_run_dir=args.rewrite_run_dir,
                stage=args.stage,
            )
            if not result["ok"]:
                print(format_preflight(result))
                for error in result.get("errors") or []:
                    print(f"错误：{error}", file=sys.stderr)
                raise SystemExit(1)
            print(format_preflight(result))
            return 0
        if args.action == "build":
            result = build_formal_evidence_package(
                args.output_dir,
                run_dirs=args.run_dirs,
                question_root=args.question_root,
                annotations=args.annotations,
                rewrite_run_dir=args.rewrite_run_dir,
                review_pool_root=args.review_pool_root,
                approvals=args.approvals,
                stage=args.stage,
                overwrite=args.overwrite,
            )
            print(
                f"正式证据包：{result['package_dir']}；"
                f"题目 {result['question_count']}，"
                f"配置 {result['run_count']}，"
                f"文件 {result['file_count']}，"
                f"报告 {result['expected_report_id']}"
            )
            return 0
        if args.action == "verify":
            result = verify_formal_evidence(args.package_dir)
            print(format_formal_verification(result))
            return 0 if result["ok"] else 1
        if args.action == "replay":
            report = replay_formal_evidence(args.package_dir)
            print(
                f"重放报告：{report.get('report_id')}；"
                f"配置 {len(report.get('configs') or [])}，"
                f"逐题 {len(report.get('question_results') or [])}"
            )
            return 0
        if args.action == "analyze":
            manifest = load_formal_manifest(args.package_dir)
            normalized_stage = _normalize_stage(
                manifest.get("stage") or "dev"
            )
            if normalized_stage == "validation":
                from myagent.validation_analysis import (
                    build_validation_analysis,
                )

                analysis = build_validation_analysis(args.package_dir)
                label = "验证集分析"
            else:
                from myagent.formal_analysis import build_formal_analysis

                analysis = build_formal_analysis(args.package_dir)
                label = "卡片分析"
            text = (
                json.dumps(analysis, ensure_ascii=False, indent=2) + "\n"
            )
            if args.output is not None:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(
                    text, encoding="utf-8", newline="\n"
                )
                print(
                    f"{label}：{args.output}；"
                    f"报告 {analysis.get('report_id')}"
                )
            else:
                print(text, end="")
            return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
