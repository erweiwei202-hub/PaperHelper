"""试验矩阵证据包的构建、完整性校验与跨目录重放。"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from myagent.pilot_matrix import (
    CONFIG_COUNT,
    QUESTION_COUNT,
    build_pilot_matrix_report,
)


SCHEMA_VERSION = 1
PACKAGE_VERSION = "pilot-evidence-v1"
MANIFEST_NAME = "manifest.json"
CANDIDATE_FIELDS = (
    "rank",
    "chunk_id",
    "paper_id",
    "title",
    "section",
    "section_heading_line",
    "line_start",
    "line_end",
    "char_start",
    "char_end",
    "text_sha256",
    "text_chars",
    "source_path",
    "score",
)
RERANK_CANDIDATE_FIELDS = (
    "original_rank",
    "reranked_rank",
    "rerank_score",
)
COMPACTED_CANDIDATE_KEYS = (
    "candidates",
    "direct_top5",
    "reranked_candidates",
    "reranked_top5",
    "final_top5",
)
REMOVED_BODY_FIELDS = ("text", "snippet")


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path, description: str) -> dict[str, Any]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{description}不是合法 JSON：{path}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{description}必须是 JSON 对象：{path}")
    return payload


def _write_bytes(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    ).encode("utf-8")


def _compact_candidate(item: Any) -> Any:
    if not isinstance(item, Mapping):
        return item
    compact = {
        key: item[key]
        for key in CANDIDATE_FIELDS
        if key in item
    }
    for key in RERANK_CANDIDATE_FIELDS:
        if key in item:
            compact[key] = item[key]
    return compact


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


def _compact_result(result: Mapping[str, Any]) -> dict[str, Any]:
    compacted = _strip_body_fields(result)
    for key in COMPACTED_CANDIDATE_KEYS:
        value = compacted.get(key)
        if isinstance(value, list):
            compacted[key] = [
                _compact_candidate(item) for item in value
            ]
    return compacted


def _compact_pool(
    pool: Mapping[str, Any],
    *,
    run_ids_by_source: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    compacted = json.loads(
        json.dumps(pool, ensure_ascii=False)
    )
    mapping = dict(run_ids_by_source or {})

    def _package_run_dir(item: dict[str, Any]) -> None:
        if "run_dir" not in item:
            return
        run_id = str(item.get("run_id") or "")
        package_run_id = mapping.get(run_id, run_id)
        if package_run_id:
            item["run_dir"] = f"runs/retrieval/{package_run_id}"

    source_runs = compacted.get("source_runs")
    if isinstance(source_runs, list):
        for item in source_runs:
            if isinstance(item, dict):
                _package_run_dir(item)
    questions = compacted.get("questions")
    if not isinstance(questions, Mapping):
        return compacted
    for question in questions.values():
        if not isinstance(question, Mapping):
            continue
        pairs = question.get("pairs")
        if not isinstance(pairs, Mapping):
            continue
        for pair in pairs.values():
            if not isinstance(pair, dict):
                continue
            for field in REMOVED_BODY_FIELDS:
                pair.pop(field, None)
            sources = pair.get("sources")
            if isinstance(sources, list):
                for source in sources:
                    if isinstance(source, dict):
                        _package_run_dir(source)
    return compacted


def _locate_question_file(
    question_root: Path, question_id: str
) -> tuple[Path, str | None]:
    for split in ("dev", "val"):
        candidate = question_root / split / f"{question_id}.json"
        if candidate.is_file():
            return candidate, split
    candidate = question_root / f"{question_id}.json"
    if candidate.is_file():
        return candidate, None
    raise FileNotFoundError(
        f"题库中未找到题目 {question_id}：{question_root}"
    )


def _snapshot_source_candidates(
    snapshot: Mapping[str, Any],
    question_id: str,
    run_dir: Path,
    rewrite_root: Path | None,
) -> list[Path]:
    rewrite_run_id = str(snapshot.get("run_id") or "")
    candidates: list[Path] = []
    if rewrite_root is not None:
        root = Path(rewrite_root)
        if rewrite_run_id:
            candidates.append(
                root / rewrite_run_id / "questions" / f"{question_id}.json"
            )
        candidates.append(root / "questions" / f"{question_id}.json")
        candidates.append(root / f"{question_id}.json")
    raw_path = snapshot.get("path")
    if not raw_path:
        return candidates
    original = Path(str(raw_path))
    if original.is_absolute():
        candidates.append(original)
    else:
        candidates.append(original)
        for ancestor in (run_dir, *run_dir.parents):
            candidates.append(ancestor / original)
    return candidates


def _resolve_snapshot_source(
    snapshot: Mapping[str, Any],
    question_id: str,
    run_dir: Path,
    rewrite_root: Path | None,
) -> Path:
    candidates = _snapshot_source_candidates(
        snapshot, question_id, run_dir, rewrite_root
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    tried = "、".join(str(path) for path in candidates) or "<无候选路径>"
    raise FileNotFoundError(
        f"未找到改写快照 {question_id}，已尝试：{tried}；"
        "可通过 --rewrite-root 指定包含改写运行的目录"
    )


def _rewrite_run_id(snapshot: Mapping[str, Any], source: Path) -> str:
    explicit = str(snapshot.get("run_id") or "").strip()
    if explicit:
        return explicit
    if source.parent.name == "questions":
        return source.parent.parent.name
    return "shared"


def _relative_role(relative_path: str) -> str:
    if relative_path.startswith("questions/"):
        return "question"
    if relative_path.startswith("runs/retrieval/"):
        parts = relative_path.split("/")
        if parts[-1] == "summary.json":
            return "run_summary"
        if parts[-1] == "attempts.jsonl":
            return "run_attempts"
        if len(parts) >= 2 and parts[-2] == "questions":
            return "run_question_result"
        return "run_file"
    if relative_path.startswith("rewrites/"):
        parts = relative_path.split("/")
        if parts[-1] == "summary.json":
            return "rewrite_summary"
        if parts[-1] == "attempts.jsonl":
            return "rewrite_attempts"
        if len(parts) >= 2 and parts[-2] == "questions":
            return "rewrite_snapshot"
        return "rewrite_file"
    if relative_path == "review/annotation.json":
        return "review_annotation"
    if relative_path == "review/pool/pool.json":
        return "review_pool"
    if relative_path == "review/pool/manifest.json":
        return "review_pool_manifest"
    return "file"


def _prepare_runs(
    run_dirs: Sequence[Path],
) -> tuple[list[dict[str, Any]], list[str]]:
    run_paths = [Path(path) for path in run_dirs]
    if len(run_paths) != CONFIG_COUNT:
        raise ValueError(
            f"证据包需要 {CONFIG_COUNT} 个配置运行，实际 {len(run_paths)}"
        )
    runs: list[dict[str, Any]] = []
    question_ids: set[str] = set()
    seen_run_ids: set[str] = set()
    for run_dir in run_paths:
        summary_path = run_dir / "summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(f"运行缺少 summary.json：{run_dir}")
        summary = _read_json(summary_path, "运行摘要")
        run_id = str(summary.get("run_id") or run_dir.name)
        if run_id in seen_run_ids:
            raise ValueError(f"运行 ID 重复：{run_id}")
        seen_run_ids.add(run_id)
        planned = [
            str(item) for item in summary.get("planned_question_ids", [])
        ]
        if not planned:
            raise ValueError(f"运行摘要缺少 planned_question_ids：{run_id}")
        question_ids.update(planned)
        runs.append(
            {
                "run_dir": run_dir,
                "run_id": run_id,
                "run_version": summary.get("run_version"),
                "protocol": summary.get("protocol"),
                "method": summary.get("method"),
                "summary_bytes": summary_path.read_bytes(),
                "attempts_bytes": (
                    (run_dir / "attempts.jsonl").read_bytes()
                    if (run_dir / "attempts.jsonl").is_file()
                    else None
                ),
                "question_ids": planned,
            }
        )
    if len(question_ids) != QUESTION_COUNT:
        raise ValueError(
            f"证据包需要 {QUESTION_COUNT} 道计划题，实际 {len(question_ids)}"
        )
    runs.sort(key=lambda item: item["run_id"])
    return runs, sorted(question_ids)


def _prepare_annotations(
    annotations: Path | Mapping[str, Any],
) -> bytes:
    if isinstance(annotations, Mapping):
        return _json_bytes(dict(annotations))
    path = Path(annotations)
    if not path.is_file():
        raise FileNotFoundError(f"标注文件不存在：{path}")
    return path.read_bytes()


def _prepare_review_pool(
    review_root: Path | None,
    run_ids_by_source: Mapping[str, str],
) -> dict[str, Any]:
    if review_root is None:
        return {
            "pool_included": False,
            "pool": None,
            "pool_manifest": None,
            "pool_version": None,
            "files": {},
        }
    review_root = Path(review_root)
    pool_path = review_root / "pool" / "pool.json"
    manifest_path = review_root / "pool" / "manifest.json"
    if not pool_path.is_file() or not manifest_path.is_file():
        return {
            "pool_included": False,
            "pool": None,
            "pool_manifest": None,
            "pool_version": None,
            "files": {},
        }
    pool = _read_json(pool_path, "候选池")
    manifest = _read_json(manifest_path, "候选池清单")
    compacted_pool = _compact_pool(
        pool, run_ids_by_source=run_ids_by_source
    )
    rewritten_manifest = json.loads(
        json.dumps(manifest, ensure_ascii=False)
    )
    rewritten_manifest["pool_path"] = "review/pool/pool.json"
    source_runs = rewritten_manifest.get("source_runs")
    if isinstance(source_runs, list):
        for item in source_runs:
            if not isinstance(item, dict):
                continue
            run_id = str(item.get("run_id") or "")
            package_run_id = run_ids_by_source.get(run_id, run_id)
            if package_run_id:
                item["run_dir"] = f"runs/retrieval/{package_run_id}"
    return {
        "pool_included": True,
        "pool": "review/pool/pool.json",
        "pool_manifest": "review/pool/manifest.json",
        "pool_version": compacted_pool.get("pool_version"),
        "files": {
            "review/pool/pool.json": _json_bytes(compacted_pool),
            "review/pool/manifest.json": _json_bytes(rewritten_manifest),
        },
    }


def _package_report(
    package_dir: Path, manifest: Mapping[str, Any]
) -> dict[str, Any]:
    runs = manifest.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError("证据包清单缺少 runs")
    run_dirs = [
        package_dir / "runs" / "retrieval" / str(run["run_id"])
        for run in runs
    ]
    review = manifest.get("review") or {}
    review_root = (
        package_dir / "review"
        if review.get("pool_included")
        else None
    )
    return build_pilot_matrix_report(
        run_dirs,
        question_root=package_dir / "questions",
        annotations=package_dir / "review" / "annotation.json",
        review_root=review_root,
        snapshot_root=package_dir,
    )


def build_pilot_evidence_package(
    output_dir: Path,
    *,
    run_dirs: Sequence[Path],
    question_root: Path,
    annotations: Path | Mapping[str, Any],
    review_root: Path | None = None,
    rewrite_root: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """把 12 配置运行、题目、改写快照与盲审材料压成可重放证据包。"""
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"证据包目录已存在且非空：{output_dir}；"
                "如确认覆盖请使用 overwrite=True 或 --overwrite"
            )
        if output_dir.is_dir():
            shutil.rmtree(output_dir)

    question_root = Path(question_root)
    runs, question_ids = _prepare_runs(run_dirs)
    files: dict[str, bytes] = {}
    run_records: list[dict[str, Any]] = []
    run_ids_by_source: dict[str, str] = {}

    for question_id in question_ids:
        source, split = _locate_question_file(question_root, question_id)
        package_rel = (
            f"questions/{split}/{question_id}.json"
            if split
            else f"questions/{question_id}.json"
        )
        files[package_rel] = source.read_bytes()

    rewrite_records: dict[str, dict[str, Any]] = {}
    for run in runs:
        run_id = run["run_id"]
        run_ids_by_source[run_id] = run_id
        run_dir: Path = run["run_dir"]
        base = f"runs/retrieval/{run_id}"
        files[f"{base}/summary.json"] = run["summary_bytes"]
        attempts_rel = None
        if run["attempts_bytes"] is not None:
            attempts_rel = f"{base}/attempts.jsonl"
            files[attempts_rel] = run["attempts_bytes"]
        result_files: dict[str, str] = {}
        for question_id in run["question_ids"]:
            source_path = run_dir / "questions" / f"{question_id}.json"
            if not source_path.is_file():
                raise FileNotFoundError(
                    f"运行 {run_id} 缺少题目结果：{source_path}"
                )
            result = _read_json(source_path, "题目运行结果")
            snapshot = result.get("rewrite_snapshot")
            if isinstance(snapshot, Mapping):
                snapshot_source = _resolve_snapshot_source(
                    snapshot,
                    question_id,
                    run_dir,
                    rewrite_root,
                )
                snapshot_bytes = snapshot_source.read_bytes()
                expected_sha = snapshot.get("sha256")
                actual_sha = _sha256_bytes(snapshot_bytes)
                if expected_sha and actual_sha != expected_sha:
                    raise ValueError(
                        f"改写快照哈希不一致：{snapshot_source}；"
                        f"期望 {expected_sha}，实际 {actual_sha}"
                    )
                rewrite_run_id = _rewrite_run_id(
                    snapshot, snapshot_source
                )
                snapshot_rel = (
                    f"rewrites/{rewrite_run_id}/questions/"
                    f"{question_id}.json"
                )
                files[snapshot_rel] = snapshot_bytes
                record = rewrite_records.setdefault(
                    rewrite_run_id,
                    {
                        "run_id": rewrite_run_id,
                        "question_ids": [],
                        "summary": None,
                        "attempts": None,
                    },
                )
                if question_id not in record["question_ids"]:
                    record["question_ids"].append(question_id)
                rewrite_run_dir = (
                    snapshot_source.parent.parent
                    if snapshot_source.parent.name == "questions"
                    else None
                )
                if rewrite_run_dir is not None:
                    rewrite_summary = (
                        rewrite_run_dir / "summary.json"
                    )
                    if rewrite_summary.is_file():
                        summary_rel = (
                            f"rewrites/{rewrite_run_id}/summary.json"
                        )
                        files[summary_rel] = rewrite_summary.read_bytes()
                        record["summary"] = summary_rel
                    rewrite_attempts = (
                        rewrite_run_dir / "attempts.jsonl"
                    )
                    if rewrite_attempts.is_file():
                        attempts_path = (
                            f"rewrites/{rewrite_run_id}/attempts.jsonl"
                        )
                        files[attempts_path] = (
                            rewrite_attempts.read_bytes()
                        )
                        record["attempts"] = attempts_path
                compact_snapshot = dict(snapshot)
                compact_snapshot["path"] = snapshot_rel
                result = {**result, "rewrite_snapshot": compact_snapshot}
            compacted = _compact_result(result)
            result_rel = f"{base}/questions/{question_id}.json"
            files[result_rel] = _json_bytes(compacted)
            result_files[question_id] = result_rel
        run_records.append(
            {
                "run_id": run_id,
                "run_version": run["run_version"],
                "protocol": run["protocol"],
                "method": run["method"],
                "summary": f"{base}/summary.json",
                "attempts": attempts_rel,
                "question_ids": list(run["question_ids"]),
                "result_files": result_files,
            }
        )

    annotation_bytes = _prepare_annotations(annotations)
    files["review/annotation.json"] = annotation_bytes
    review_record = _prepare_review_pool(
        review_root, run_ids_by_source
    )
    files.update(review_record.pop("files"))

    for relative_path, data in files.items():
        _write_bytes(output_dir / relative_path, data)

    rewrite_list = sorted(
        rewrite_records.values(),
        key=lambda item: item["run_id"],
    )
    for record in rewrite_list:
        record["question_ids"].sort()

    preliminary_manifest = {
        "runs": [
            {"run_id": run["run_id"]} for run in run_records
        ],
        "review": {
            "pool_included": review_record["pool_included"]
        },
    }
    report = _package_report(output_dir, preliminary_manifest)

    file_entries = [
        {
            "path": relative_path,
            "role": _relative_role(relative_path),
            "bytes": len(data),
            "sha256": _sha256_bytes(data),
        }
        for relative_path, data in sorted(files.items())
    ]
    annotation_payload = json.loads(
        annotation_bytes.decode("utf-8")
    )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "package_version": PACKAGE_VERSION,
        "question_count": len(question_ids),
        "question_ids": question_ids,
        "run_count": len(run_records),
        "runs": run_records,
        "rewrite_run_ids": [
            record["run_id"] for record in rewrite_list
        ],
        "rewrites": rewrite_list,
        "review": {
            **review_record,
            "annotation": "review/annotation.json",
            "annotation_version": annotation_payload.get(
                "annotation_version", annotation_payload.get("version")
            ),
            "annotation_content_sha256": _canonical_sha256(
                annotation_payload
            ),
        },
        "compaction": {
            "removed_fields": list(REMOVED_BODY_FIELDS),
            "candidate_fields": list(CANDIDATE_FIELDS),
            "rerank_candidate_fields": list(
                RERANK_CANDIDATE_FIELDS
            ),
            "note": (
                "运行结果与候选池去除正文和摘录，保留块身份、行号、"
                "哈希与分数；候选池 source run_dir 改写为包内相对路径，"
                "原 pool_version 保留；题目与改写快照原样保留。"
            ),
        },
        "expected_report_id": report["report_id"],
        "expected_report_summary": {
            "reconciliation": report["reconciliation"],
            "review_gate": report["review_gate"],
            "candidate_pool": (
                {
                    key: value
                    for key, value in report["candidate_pool"].items()
                    if key not in {"pool_path", "manifest_path"}
                }
                if report.get("candidate_pool")
                else None
            ),
        },
        "files": file_entries,
    }
    _write_bytes(
        output_dir / MANIFEST_NAME, _json_bytes(manifest)
    )

    verification = verify_pilot_evidence(output_dir)
    if not verification["ok"]:
        raise ValueError(
            "证据包自检失败：" + "；".join(verification["errors"])
        )
    return {
        "package_dir": str(output_dir),
        "manifest_path": str(output_dir / MANIFEST_NAME),
        "package_version": PACKAGE_VERSION,
        "expected_report_id": report["report_id"],
        "file_count": len(file_entries),
        "total_bytes": sum(entry["bytes"] for entry in file_entries),
        "question_count": len(question_ids),
        "run_count": len(run_records),
        "rewrite_run_ids": manifest["rewrite_run_ids"],
        "reconciliation": report["reconciliation"],
        "review_gate": report["review_gate"],
        "verified": True,
    }


def load_evidence_manifest(package_dir: Path) -> dict[str, Any]:
    package_dir = Path(package_dir)
    manifest_path = package_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"证据包缺少清单：{manifest_path}")
    manifest = _read_json(manifest_path, "证据包清单")
    if manifest.get("package_version") != PACKAGE_VERSION:
        raise ValueError(
            "不支持的证据包版本："
            f"{manifest.get('package_version')}"
        )
    return manifest


def verify_pilot_evidence(
    package_dir: Path,
    *,
    rebuild_report: bool = True,
) -> dict[str, Any]:
    """校验证据包文件哈希、紧凑约束与报告 ID 可复算性。"""
    package_dir = Path(package_dir)
    manifest = load_evidence_manifest(package_dir)
    errors: list[str] = []
    listed: dict[str, Mapping[str, Any]] = {}
    for entry in manifest.get("files", []):
        if not isinstance(entry, Mapping):
            errors.append("清单 files 含非对象条目")
            continue
        relative_path = str(entry.get("path") or "")
        if not relative_path:
            errors.append("清单 files 条目缺少 path")
            continue
        if relative_path in listed:
            errors.append(f"清单路径重复：{relative_path}")
            continue
        listed[relative_path] = entry
        path = package_dir / relative_path
        if not path.is_file():
            errors.append(f"缺少文件：{relative_path}")
            continue
        actual_bytes = path.stat().st_size
        if actual_bytes != entry.get("bytes"):
            errors.append(
                f"文件字节数不一致：{relative_path}；"
                f"期望 {entry.get('bytes')}，实际 {actual_bytes}"
            )
        actual_sha = _file_sha256(path)
        if actual_sha != entry.get("sha256"):
            errors.append(
                f"文件哈希不一致：{relative_path}；"
                f"期望 {entry.get('sha256')}，实际 {actual_sha}"
            )

    for path in sorted(package_dir.rglob("*")):
        if not path.is_file():
            continue
        relative_path = path.relative_to(package_dir).as_posix()
        if relative_path == MANIFEST_NAME:
            continue
        if relative_path not in listed:
            errors.append(f"清单外文件：{relative_path}")

    compact_errors = _compactness_errors(package_dir, manifest)
    errors.extend(compact_errors)

    actual_report_id: str | None = None
    if rebuild_report:
        try:
            report = _package_report(package_dir, manifest)
            actual_report_id = str(report.get("report_id") or "")
            if actual_report_id != manifest.get("expected_report_id"):
                errors.append(
                    "重放报告 ID 不一致：期望 "
                    f"{manifest.get('expected_report_id')}，"
                    f"实际 {actual_report_id}"
                )
        except Exception as error:  # noqa: BLE001 - 汇总到校验结果
            errors.append(
                f"重放报告失败：{type(error).__name__}: {error}"
            )

    return {
        "ok": not errors,
        "package_dir": str(package_dir),
        "package_version": manifest.get("package_version"),
        "expected_report_id": manifest.get("expected_report_id"),
        "actual_report_id": actual_report_id,
        "report_id_match": (
            actual_report_id == manifest.get("expected_report_id")
        ),
        "file_count": len(listed),
        "total_bytes": sum(
            int(entry.get("bytes") or 0)
            for entry in listed.values()
        ),
        "errors": errors,
    }


def _compactness_errors(
    package_dir: Path,
    manifest: Mapping[str, Any],
) -> list[str]:
    errors: list[str] = []
    runs = manifest.get("runs") or []
    for run in runs:
        run_id = str(run.get("run_id") or "")
        for result_rel in (run.get("result_files") or {}).values():
            path = package_dir / str(result_rel)
            if not path.is_file():
                continue
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            leaked_paths = _body_field_paths(payload)
            if leaked_paths:
                errors.append(
                    f"紧凑结果残留正文字段：{result_rel} "
                    f"含 {','.join(leaked_paths[:3])}"
                )
    review = manifest.get("review") or {}
    pool_rel = review.get("pool")
    if pool_rel:
        pool_path = package_dir / str(pool_rel)
        if pool_path.is_file():
            pool = json.loads(pool_path.read_text(encoding="utf-8"))
            leaked_paths = _body_field_paths(pool)
            if leaked_paths:
                errors.append(
                    "候选池残留正文字段：" + ",".join(leaked_paths[:3])
                )
    return errors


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
                paths.extend(
                    _body_field_paths(item, f"{prefix}[{index}]")
                )
    return paths


def replay_pilot_evidence(
    package_dir: Path,
    *,
    check_report_id: bool = True,
) -> dict[str, Any]:
    """仅凭证据包内的运行、题目、快照与标注重放试验矩阵报告。"""
    package_dir = Path(package_dir)
    manifest = load_evidence_manifest(package_dir)
    report = _package_report(package_dir, manifest)
    expected = manifest.get("expected_report_id")
    if check_report_id and report.get("report_id") != expected:
        raise ValueError(
            "重放报告 ID 与清单不一致：期望 "
            f"{expected}，实际 {report.get('report_id')}"
        )
    return report


def format_pilot_evidence_verification(
    verification: Mapping[str, Any],
) -> str:
    status = "通过" if verification.get("ok") else "失败"
    lines = [
        f"证据包校验：{status}",
        f"证据包：{verification.get('package_dir')}",
        (
            f"文件 {verification.get('file_count')} 个，"
            f"共 {verification.get('total_bytes')} 字节"
        ),
        f"期望报告 ID：{verification.get('expected_report_id')}",
        f"重放报告 ID：{verification.get('actual_report_id')}",
    ]
    for error in verification.get("errors", []):
        lines.append(f"错误：{error}")
    return "\n".join(lines)
