from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

from myagent.scoring_report import (
    build_retrieval_report,
    load_question_catalog,
)


SCHEMA_VERSION = 1
RESCORE_REPORT_VERSION = "pilot-label-corrections-rescore-v1"
METHOD_LABELS = {
    "bm25": "BM25 直接",
    "bm25_rerank": "BM25 重排",
    "dense": "Dense 直接",
    "dense_rerank": "Dense 重排",
    "hybrid": "Hybrid 直接",
    "hybrid_rerank": "Hybrid 重排",
}
MAIN_METRICS = (
    "facet_recall_at_20",
    "facet_recall_at_5",
    "complete_evidence_hit_at_5",
)
COMPARED_RECORD_FIELDS = (
    "scoring_status",
    "facet_recall_at_20",
    "facet_recall_at_5",
    "complete_evidence_hit_at_5",
    "ndcg_at_5",
    "first_complete_rank",
    "covered_facets_at_20",
    "covered_facets_at_5",
    "missing_facets_at_5",
    "observed_depth",
)


def _read_json_object(path: Path, description: str) -> dict[str, Any]:
    path = Path(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{description}不是合法 JSON：{path}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{description}必须是 JSON 对象：{path}")
    return payload


def load_json_object(path: Path, description: str) -> dict[str, Any]:
    return _read_json_object(Path(path), description)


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


def _atomic_write_text(path: Path, content: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(
            descriptor, "w", encoding="utf-8", newline="\n"
        ) as handle:
            handle.write(content)
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _normalize_space(text: Any) -> str:
    return " ".join(str(text or "").split())


def _sorted_facets(value: Any) -> list[str]:
    return sorted({str(item) for item in (value or [])})


def load_chunks(path: Path) -> dict[str, dict[str, Any]]:
    """读取块库 JSONL，按块 ID 建立索引。"""
    chunks: dict[str, dict[str, Any]] = {}
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"块库第 {line_number} 行不是合法 JSON：{path}"
                ) from error
            if not isinstance(row, dict):
                raise ValueError(
                    f"块库第 {line_number} 行必须是 JSON 对象：{path}"
                )
            chunk_id = str(row.get("chunk_id", "")).strip()
            if not chunk_id:
                raise ValueError(
                    f"块库第 {line_number} 行缺少 chunk_id：{path}"
                )
            if chunk_id in chunks:
                raise ValueError(f"块库块 ID 重复：{chunk_id}")
            chunks[chunk_id] = row
    return chunks


def question_fingerprint(question: Mapping[str, Any]) -> str:
    """计算与原题、要点和独立查询绑定的稳定指纹。"""
    selected = {
        "id": question.get("id"),
        "version": question.get("version"),
        "question": question.get("question"),
        "standalone_query": question.get("standalone_query"),
        "facets": dict(question.get("facets") or {}),
        "paper_ids": list(question.get("paper_ids") or []),
    }
    return _canonical_sha256(selected)


def _annotation_version(annotation: Mapping[str, Any]) -> int | None:
    value = annotation.get("annotation_version", annotation.get("version"))
    if value is None:
        return None
    return int(value)


def _normalized_questions(
    annotation: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    if isinstance(annotation.get("questions"), Mapping):
        raw_questions = annotation["questions"]
        return {
            str(question_id): {
                "reviewed_pool": {
                    str(chunk_id): _sorted_facets(facets)
                    for chunk_id, facets in (
                        item.get("reviewed_pool") or {}
                    ).items()
                },
                "reviewed_provenance": copy.deepcopy(
                    dict(item.get("reviewed_provenance") or {})
                ),
                "pending": sorted(map(str, item.get("pending") or [])),
                "disputed": sorted(map(str, item.get("disputed") or [])),
            }
            for question_id, item in raw_questions.items()
        }
    if isinstance(annotation.get("reviewed_pool"), Mapping):
        reviewed = annotation["reviewed_pool"]
        provenance = annotation.get("reviewed_provenance") or {}
        pending = annotation.get("pending") or {}
        disputed = annotation.get("disputed") or {}
        return {
            str(question_id): {
                "reviewed_pool": {
                    str(chunk_id): _sorted_facets(facets)
                    for chunk_id, facets in pairs.items()
                },
                "reviewed_provenance": copy.deepcopy(
                    dict(provenance.get(question_id) or {})
                ),
                "pending": sorted(
                    map(str, pending.get(question_id) or [])
                ),
                "disputed": sorted(
                    map(str, disputed.get(question_id) or [])
                ),
            }
            for question_id, pairs in reviewed.items()
        }
    raise ValueError("标注缺少 questions 或 reviewed_pool")


def _add_conflict(
    conflicts: list[dict[str, Any]],
    kind: str,
    message: str,
    **fields: Any,
) -> None:
    conflicts.append({"kind": kind, "message": message, **fields})


def _required_case_fields() -> tuple[str, ...]:
    return (
        "case_id",
        "question_id",
        "chunk_id",
        "paper_id",
        "chunk_line_start",
        "chunk_line_end",
        "chunk_text_sha256",
        "base_facets",
        "target_facets",
        "rationale",
        "source_line_start",
        "source_line_end",
        "source_quote",
    )


def validate_confirmed_cases(
    cases_payload: Mapping[str, Any],
    *,
    base_annotation: Mapping[str, Any],
    question_root: Path,
    chunks_path: Path,
    pool_path: Path | None = None,
    paper_text_root: Path | None = None,
    require_paper_text: bool = False,
    expect_applied: bool = False,
) -> dict[str, Any]:
    """核对判例的题目、块正文、原文引句、基础标注与汇总覆盖。"""
    if not isinstance(cases_payload, Mapping):
        raise ValueError("判例输入必须是 JSON 对象")
    raw_cases = cases_payload.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("判例输入缺少非空 cases 数组")
    expected_base_version = int(
        cases_payload.get("base_annotation_version", 2)
    )
    revision_version = int(
        cases_payload.get(
            "revision_annotation_version", expected_base_version + 1
        )
    )
    expected_version = (
        revision_version if expect_applied else expected_base_version
    )
    actual_version = _annotation_version(base_annotation)
    conflicts: list[dict[str, Any]] = []
    if actual_version != expected_version:
        _add_conflict(
            conflicts,
            "annotation_version",
            (
                f"原标注版本不匹配：期望 v{expected_version}，"
                f"实际 v{actual_version}"
            ),
            question_id=None,
            chunk_id=None,
            field="annotation_version",
            expected=expected_version,
            actual=actual_version,
        )

    payload_pool_version = cases_payload.get("pool_version")
    actual_pool_version = base_annotation.get("pool_version")
    if (
        payload_pool_version
        and actual_pool_version
        and str(payload_pool_version) != str(actual_pool_version)
    ):
        _add_conflict(
            conflicts,
            "pool_version_mismatch",
            "候选池版本与判例输入不一致",
            question_id=None,
            chunk_id=None,
            field="pool_version",
            expected=payload_pool_version,
            actual=actual_pool_version,
        )

    chunks = load_chunks(Path(chunks_path))
    catalog = load_question_catalog(Path(question_root))
    base_questions = _normalized_questions(base_annotation)
    pool = (
        _read_json_object(Path(pool_path), "候选池")
        if pool_path is not None
        else None
    )
    if pool is not None and payload_pool_version:
        if str(pool.get("pool_version")) != str(payload_pool_version):
            _add_conflict(
                conflicts,
                "pool_version_mismatch",
                "候选池文件版本与判例输入不一致",
                question_id=None,
                chunk_id=None,
                field="pool_version",
                expected=payload_pool_version,
                actual=pool.get("pool_version"),
            )

    question_snapshots = cases_payload.get("questions") or {}
    case_reports: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    target_facets_union: set[str] = set()
    required_facets_union: set[str] = set()
    paper_checks: list[bool] = []
    paper_checked_count = 0

    for raw_case in raw_cases:
        if not isinstance(raw_case, Mapping):
            _add_conflict(
                conflicts,
                "invalid_case",
                "判例条目必须是 JSON 对象",
            )
            continue
        case = dict(raw_case)
        missing_fields = [
            field for field in _required_case_fields() if field not in case
        ]
        question_id = str(case.get("question_id", ""))
        chunk_id = str(case.get("chunk_id", ""))
        case_id = str(case.get("case_id", ""))
        if missing_fields:
            _add_conflict(
                conflicts,
                "case_missing_fields",
                f"判例 {case_id or '?'} 缺少字段：{', '.join(missing_fields)}",
                case_id=case_id or None,
                question_id=question_id or None,
                chunk_id=chunk_id or None,
                field=", ".join(missing_fields),
            )
            continue

        base_facets = _sorted_facets(case.get("base_facets"))
        target_facets = _sorted_facets(case.get("target_facets"))
        case_report: dict[str, Any] = {
            "case_id": case_id,
            "question_id": question_id,
            "chunk_id": chunk_id,
            "base_facets": base_facets,
            "target_facets": target_facets,
            "supports_single_facet": False,
            "checks": {},
        }
        case_reports.append(case_report)
        question_ok = True
        chunk_ok = True
        paper_ok = True

        pair_key = (question_id, chunk_id)
        if pair_key in seen_pairs:
            _add_conflict(
                conflicts,
                "duplicate_case",
                f"判例重复指向同一题块对：{question_id} / {chunk_id}",
                case_id=case_id,
                question_id=question_id,
                chunk_id=chunk_id,
            )
        seen_pairs.add(pair_key)

        question = catalog.get(question_id)
        snapshot = question_snapshots.get(question_id)
        if not isinstance(snapshot, Mapping):
            question_ok = False
            _add_conflict(
                conflicts,
                "question_snapshot_missing",
                f"判例输入缺少题目快照：{question_id}",
                case_id=case_id,
                question_id=question_id,
                chunk_id=chunk_id,
                field="questions",
                expected=question_id,
                actual=None,
            )
        if question is None:
            question_ok = False
            _add_conflict(
                conflicts,
                "question_not_found",
                f"题库中找不到题目：{question_id}",
                case_id=case_id,
                question_id=question_id,
                chunk_id=chunk_id,
                field="id",
                expected=question_id,
                actual=None,
            )
        required_facets = sorted((question or {}).get("facets") or {})
        required_facets_union.update(required_facets)
        target_facets_union.update(target_facets)
        case_report["supports_single_facet"] = (
            len(target_facets) == 1
            and target_facets[0] in set(required_facets)
        )
        if not set(target_facets).issubset(set(required_facets)):
            _add_conflict(
                conflicts,
                "invalid_target_facets",
                f"判例目标要点超出题目必需要点：{target_facets}",
                case_id=case_id,
                question_id=question_id,
                chunk_id=chunk_id,
                field="target_facets",
                expected=required_facets,
                actual=target_facets,
            )

        if question is not None and isinstance(snapshot, Mapping):
            actual_snapshot = {
                "question_id": question.get("id"),
                "version": question.get("version"),
                "question": question.get("question"),
                "standalone_query": question.get("standalone_query"),
                "facets": dict(question.get("facets") or {}),
                "paper_ids": list(question.get("paper_ids") or []),
                "fingerprint": question_fingerprint(question),
            }
            snapshot_fields = (
                "question_id",
                "version",
                "question",
                "standalone_query",
                "facets",
                "paper_ids",
                "fingerprint",
            )
            for field in snapshot_fields:
                if field not in snapshot:
                    continue
                if snapshot[field] != actual_snapshot[field]:
                    question_ok = False
                    _add_conflict(
                        conflicts,
                        "question_mismatch",
                        (
                            f"题目 {question_id} 的 {field} 与判例快照不一致"
                        ),
                        case_id=case_id,
                        question_id=question_id,
                        chunk_id=chunk_id,
                        field=field,
                        expected=snapshot[field],
                        actual=actual_snapshot[field],
                    )
        case_report["checks"]["question"] = {
            "ok": question_ok,
            "fingerprint": (
                question_fingerprint(question)
                if question is not None
                else None
            ),
        }

        question_entry = base_questions.get(question_id)
        actual_facets: list[str] | None = None
        if question_entry is None:
            _add_conflict(
                conflicts,
                "base_question_missing",
                f"原标注中找不到题目：{question_id}",
                case_id=case_id,
                question_id=question_id,
                chunk_id=chunk_id,
                field="question_id",
                expected=question_id,
                actual=None,
            )
        else:
            pairs = question_entry["reviewed_pool"]
            if chunk_id not in pairs:
                _add_conflict(
                    conflicts,
                    "base_pair_missing",
                    f"原标注中找不到题块对：{question_id} / {chunk_id}",
                    case_id=case_id,
                    question_id=question_id,
                    chunk_id=chunk_id,
                    field="chunk_id",
                    expected=chunk_id,
                    actual=None,
                )
            else:
                actual_facets = _sorted_facets(pairs[chunk_id])
                expected_facets = (
                    target_facets if expect_applied else base_facets
                )
                if actual_facets != expected_facets:
                    _add_conflict(
                        conflicts,
                        "base_facets_mismatch",
                        (
                            f"原标注 {question_id} / {chunk_id} 的要点与判例"
                            f"预期不一致：期望 {expected_facets}，"
                            f"实际 {actual_facets}"
                        ),
                        case_id=case_id,
                        question_id=question_id,
                        chunk_id=chunk_id,
                        field="facets",
                        expected=expected_facets,
                        actual=actual_facets,
                    )
        case_report["checks"]["base_annotation"] = {
            "ok": actual_facets is not None,
            "facets": actual_facets,
        }

        chunk = chunks.get(chunk_id)
        quote_matched = False
        if chunk is None:
            chunk_ok = False
            _add_conflict(
                conflicts,
                "chunk_missing",
                f"块库中找不到块：{chunk_id}",
                case_id=case_id,
                question_id=question_id,
                chunk_id=chunk_id,
                field="chunk_id",
                expected=chunk_id,
                actual=None,
            )
        else:
            field_pairs = (
                ("paper_id", case.get("paper_id"), chunk.get("paper_id")),
                (
                    "line_start",
                    case.get("chunk_line_start"),
                    chunk.get("line_start"),
                ),
                (
                    "line_end",
                    case.get("chunk_line_end"),
                    chunk.get("line_end"),
                ),
                (
                    "text_sha256",
                    case.get("chunk_text_sha256"),
                    chunk.get("text_sha256"),
                ),
            )
            for field, expected, actual in field_pairs:
                if expected != actual:
                    chunk_ok = False
                    _add_conflict(
                        conflicts,
                        "chunk_mismatch",
                        (
                            f"块 {chunk_id} 的 {field} 与判例输入不一致："
                            f"期望 {expected}，实际 {actual}"
                        ),
                        case_id=case_id,
                        question_id=question_id,
                        chunk_id=chunk_id,
                        field=field,
                        expected=expected,
                        actual=actual,
                    )
            quote_matched = _normalize_space(
                case.get("source_quote")
            ) in _normalize_space(chunk.get("text"))
            if not quote_matched:
                chunk_ok = False
                _add_conflict(
                    conflicts,
                    "chunk_quote_missing",
                    f"块 {chunk_id} 正文未包含判例引句",
                    case_id=case_id,
                    question_id=question_id,
                    chunk_id=chunk_id,
                    field="source_quote",
                    expected=case.get("source_quote"),
                    actual=_normalize_space(chunk.get("text"))[:300],
                )
        case_report["checks"]["chunk"] = {
            "ok": chunk_ok,
            "text_sha256": (
                chunk.get("text_sha256") if chunk is not None else None
            ),
            "quote_matched": quote_matched,
        }

        paper_checked = False
        if paper_text_root is not None:
            paper_file = (
                Path(paper_text_root) / f"{case.get('paper_id')}.txt"
            )
            if paper_file.is_file():
                paper_checked = True
                paper_checked_count += 1
                paper_lines = paper_file.read_text(
                    encoding="utf-8"
                ).splitlines()
                start = int(case.get("source_line_start", 0))
                end = int(case.get("source_line_end", 0))
                if (
                    start < 1
                    or end < start
                    or end > len(paper_lines)
                ):
                    paper_ok = False
                    _add_conflict(
                        conflicts,
                        "paper_text_range_invalid",
                        (
                            f"原文 {paper_file.name} 行范围无效："
                            f"{start}-{end}（共 {len(paper_lines)} 行）"
                        ),
                        case_id=case_id,
                        question_id=question_id,
                        chunk_id=chunk_id,
                        field="source_line_range",
                        expected=[start, end],
                        actual=len(paper_lines),
                    )
                else:
                    excerpt = " ".join(paper_lines[start - 1 : end])
                    if _normalize_space(case.get("source_quote")) not in _normalize_space(
                        excerpt
                    ):
                        paper_ok = False
                        _add_conflict(
                            conflicts,
                            "paper_text_quote_missing",
                            (
                                f"原文 {paper_file.name} 第 {start}～{end} 行"
                                "未包含判例引句"
                            ),
                            case_id=case_id,
                            question_id=question_id,
                            chunk_id=chunk_id,
                            field="source_quote",
                            expected=case.get("source_quote"),
                            actual=_normalize_space(excerpt),
                        )
            elif require_paper_text:
                paper_ok = False
                _add_conflict(
                    conflicts,
                    "paper_text_missing",
                    f"找不到原文文件：{paper_file}",
                    case_id=case_id,
                    question_id=question_id,
                    chunk_id=chunk_id,
                    field="source_text",
                    expected=str(paper_file),
                    actual=None,
                )
        if paper_checked or require_paper_text:
            paper_checks.append(paper_ok)
        case_report["checks"]["paper_text"] = {
            "ok": paper_ok,
            "checked": paper_checked,
            "file": (
                str(Path(paper_text_root) / f"{case.get('paper_id')}.txt")
                if paper_text_root is not None
                else None
            ),
            "line_start": case.get("source_line_start"),
            "line_end": case.get("source_line_end"),
        }

        pool_ok = True
        if pool is not None:
            pool_question = (pool.get("questions") or {}).get(
                question_id, {}
            )
            pool_pairs = pool_question.get("pairs") or {}
            pool_pair = pool_pairs.get(chunk_id)
            if not isinstance(pool_pair, Mapping):
                pool_ok = False
                _add_conflict(
                    conflicts,
                    "pool_chunk_missing",
                    f"候选池中找不到题块对：{question_id} / {chunk_id}",
                    case_id=case_id,
                    question_id=question_id,
                    chunk_id=chunk_id,
                    field="chunk_id",
                    expected=chunk_id,
                    actual=None,
                )
            elif (
                chunk is not None
                and pool_pair.get("text_sha256")
                != case.get("chunk_text_sha256")
            ):
                pool_ok = False
                _add_conflict(
                    conflicts,
                    "pool_chunk_mismatch",
                    f"候选池题块正文摘要与判例输入不一致：{chunk_id}",
                    case_id=case_id,
                    question_id=question_id,
                    chunk_id=chunk_id,
                    field="text_sha256",
                    expected=case.get("chunk_text_sha256"),
                    actual=pool_pair.get("text_sha256"),
                )
        case_report["checks"]["pool"] = {"ok": pool_ok}

    paper_text_checked = (
        bool(case_reports)
        and paper_checked_count == len(case_reports)
        and len(paper_checks) == len(case_reports)
        and all(paper_checks)
    )
    summary = {
        "case_count": len(case_reports),
        "question_ids": sorted(
            {item["question_id"] for item in case_reports}
        ),
        "base_pair_count": sum(
            len(item["reviewed_pool"])
            for item in base_questions.values()
        ),
        "affected_pair_count": len(seen_pairs),
        "required_facets": sorted(required_facets_union),
        "target_facets_union": sorted(target_facets_union),
        "combined_covers_all_facets": required_facets_union.issubset(
            target_facets_union
        ),
        "independent_human_blind_review_count": int(
            cases_payload.get("independent_human_blind_review_count", 0)
        ),
    }
    return {
        "ok": not conflicts,
        "conflicts": conflicts,
        "cases": case_reports,
        "summary": summary,
        "paper_text_checked": paper_text_checked,
        "paper_text_root": (
            str(paper_text_root)
            if paper_text_root is not None
            else None
        ),
        "confirmation_source": cases_payload.get("confirmation_source"),
        "confirmed_at": cases_payload.get("confirmed_at"),
        "base_annotation_version": actual_version,
        "pool_version": actual_pool_version,
    }


def diff_annotations(
    base_annotation: Mapping[str, Any],
    revised_annotation: Mapping[str, Any],
) -> dict[str, Any]:
    """按题号和块 ID 逐项对比两份标注，只把题块要点差异计为标注变化。"""
    base_questions = _normalized_questions(base_annotation)
    revised_questions = _normalized_questions(revised_annotation)
    question_ids = sorted(
        set(base_questions) | set(revised_questions)
    )
    label_changes: list[dict[str, Any]] = []
    structural_changes: list[dict[str, Any]] = []
    pending_changes: list[dict[str, Any]] = []
    disputed_changes: list[dict[str, Any]] = []
    unchanged_pair_count = 0
    compared_pair_count = 0

    for question_id in question_ids:
        base_item = base_questions.get(question_id) or {}
        revised_item = revised_questions.get(question_id) or {}
        base_pool = base_item.get("reviewed_pool") or {}
        revised_pool = revised_item.get("reviewed_pool") or {}
        for chunk_id in sorted(set(base_pool) | set(revised_pool)):
            compared_pair_count += 1
            in_base = chunk_id in base_pool
            in_revised = chunk_id in revised_pool
            before = (
                _sorted_facets(base_pool.get(chunk_id))
                if in_base
                else None
            )
            after = (
                _sorted_facets(revised_pool.get(chunk_id))
                if in_revised
                else None
            )
            if not in_base or not in_revised:
                structural_changes.append(
                    {
                        "question_id": question_id,
                        "chunk_id": chunk_id,
                        "before": before,
                        "after": after,
                    }
                )
                label_changes.append(
                    {
                        "question_id": question_id,
                        "chunk_id": chunk_id,
                        "before": before,
                        "after": after,
                    }
                )
            elif before != after:
                label_changes.append(
                    {
                        "question_id": question_id,
                        "chunk_id": chunk_id,
                        "before": before,
                        "after": after,
                    }
                )
            else:
                unchanged_pair_count += 1
        base_pending = base_item.get("pending") or []
        revised_pending = revised_item.get("pending") or []
        if base_pending != revised_pending:
            pending_changes.append(
                {
                    "question_id": question_id,
                    "before": base_pending,
                    "after": revised_pending,
                }
            )
        base_disputed = base_item.get("disputed") or []
        revised_disputed = revised_item.get("disputed") or []
        if base_disputed != revised_disputed:
            disputed_changes.append(
                {
                    "question_id": question_id,
                    "before": base_disputed,
                    "after": revised_disputed,
                }
            )

    label_changes.sort(
        key=lambda item: (item["question_id"], item["chunk_id"])
    )
    return {
        "base_annotation_version": _annotation_version(base_annotation),
        "revised_annotation_version": _annotation_version(
            revised_annotation
        ),
        "compared_pair_count": compared_pair_count,
        "label_change_count": len(label_changes),
        "unchanged_pair_count": unchanged_pair_count,
        "label_changes": label_changes,
        "changed_question_ids": sorted(
            {
                item["question_id"]
                for item in label_changes
                if item["question_id"]
            }
        ),
        "changed_pair_ids": [
            f"{item['question_id']}::{item['chunk_id']}"
            for item in label_changes
        ],
        "structural_changes": structural_changes,
        "pending_changes": pending_changes,
        "disputed_changes": disputed_changes,
    }


def _build_correction_metadata(
    cases_payload: Mapping[str, Any],
    base_annotation: Mapping[str, Any],
    *,
    expected_base_version: int,
    diff: Mapping[str, Any],
) -> dict[str, Any]:
    case_by_pair = {
        (case["question_id"], case["chunk_id"]): case["case_id"]
        for case in cases_payload["cases"]
    }
    changes = [
        {
            **item,
            "case_id": case_by_pair.get(
                (item["question_id"], item["chunk_id"])
            ),
        }
        for item in diff["label_changes"]
    ]
    return {
        "correction_set_id": cases_payload.get("correction_set_id"),
        "base_annotation_version": expected_base_version,
        "base_annotation_sha256": _canonical_sha256(
            dict(base_annotation)
        ),
        "confirmed_cases_sha256": _canonical_sha256(
            dict(cases_payload)
        ),
        "confirmation_source": cases_payload.get("confirmation_source"),
        "confirmed_at": cases_payload.get("confirmed_at"),
        "independent_human_blind_review_count": int(
            cases_payload.get("independent_human_blind_review_count", 0)
        ),
        "human_review_note": cases_payload.get("human_review_note"),
        "changed_pair_count": diff["label_change_count"],
        "unchanged_pair_count": diff["unchanged_pair_count"],
        "total_pair_count": diff["compared_pair_count"],
        "changed_question_ids": list(diff["changed_question_ids"]),
        "changes": changes,
    }


def _refresh_ai_agent_labeling_counts(
    revised: Mapping[str, Any],
    base_annotation: Mapping[str, Any],
    cases_payload: Mapping[str, Any],
) -> dict[str, Any] | None:
    """按修订后的题块对刷新 AI 标注汇总，并保留 v2 原始计数。"""
    base_labeling = base_annotation.get("ai_agent_labeling")
    if not isinstance(base_labeling, Mapping):
        return None
    normalized = _normalized_questions(revised)
    positive_pairs = 0
    empty_pairs = 0
    for item in normalized.values():
        for facets in item["reviewed_pool"].values():
            if facets:
                positive_pairs += 1
            else:
                empty_pairs += 1
    labeling = copy.deepcopy(dict(base_labeling))
    labeling["base_positive_pairs"] = base_labeling.get("positive_pairs")
    labeling["base_empty_pairs"] = base_labeling.get("empty_pairs")
    labeling["positive_pairs"] = positive_pairs
    labeling["empty_pairs"] = empty_pairs
    if "total_pairs" in base_labeling:
        labeling["total_pairs"] = positive_pairs + empty_pairs
    labeling["user_confirmed_correction_pairs"] = len(
        list(cases_payload.get("cases") or [])
    )
    labeling["correction_set_id"] = cases_payload.get("correction_set_id")
    labeling["independent_human_blind_review_count"] = int(
        cases_payload.get("independent_human_blind_review_count", 0)
    )
    labeling["correction_note"] = (
        "在 v2 AI 标注基础上应用用户已确认判例：正例 "
        f"{base_labeling.get('positive_pairs')} → {positive_pairs}，"
        f"空集 {base_labeling.get('empty_pairs')} → {empty_pairs}；"
        "逐项复核与初筛接受的 AI 来源计数保持不变，"
        "独立人工盲审仍按实际记录。"
    )
    return labeling


def build_revised_annotation(
    cases_payload: Mapping[str, Any],
    *,
    base_annotation: Mapping[str, Any],
    question_root: Path,
    chunks_path: Path,
    pool_path: Path | None = None,
    paper_text_root: Path | None = None,
    require_paper_text: bool = False,
) -> dict[str, Any]:
    """从 v2 生成独立修订快照；重复应用到修订版时保持幂等。"""
    expected_base_version = int(
        cases_payload.get("base_annotation_version", 2)
    )
    revision_version = int(
        cases_payload.get(
            "revision_annotation_version", expected_base_version + 1
        )
    )
    actual_version = _annotation_version(base_annotation)
    if actual_version not in {expected_base_version, revision_version}:
        conflicts = [
            {
                "kind": "annotation_version",
                "message": (
                    f"原标注版本不支持修订：期望 v{expected_base_version}"
                    f"（或已修订的 v{revision_version}），"
                    f"实际 v{actual_version}"
                ),
                "field": "annotation_version",
                "expected": expected_base_version,
                "actual": actual_version,
            }
        ]
        return {
            "ok": False,
            "status": "conflict",
            "conflicts": conflicts,
            "changes": [],
            "annotation": None,
            "diff": None,
            "validation": None,
        }

    already_applied = actual_version == revision_version
    validation = validate_confirmed_cases(
        cases_payload,
        base_annotation=base_annotation,
        question_root=question_root,
        chunks_path=chunks_path,
        pool_path=pool_path,
        paper_text_root=paper_text_root,
        require_paper_text=require_paper_text,
        expect_applied=already_applied,
    )
    if not validation["ok"]:
        return {
            "ok": False,
            "status": "conflict",
            "conflicts": validation["conflicts"],
            "changes": [],
            "annotation": None,
            "diff": None,
            "validation": validation,
        }
    if already_applied:
        unchanged_diff = diff_annotations(
            base_annotation, base_annotation
        )
        return {
            "ok": True,
            "status": "already_applied",
            "conflicts": [],
            "changes": [],
            "annotation": copy.deepcopy(dict(base_annotation)),
            "diff": unchanged_diff,
            "validation": validation,
        }

    revised = copy.deepcopy(dict(base_annotation))
    if not isinstance(revised.get("questions"), Mapping):
        revised["questions"] = copy.deepcopy(
            _normalized_questions(base_annotation)
        )
    revised["schema_version"] = revised.get(
        "schema_version", SCHEMA_VERSION
    )
    revised["annotation_version"] = revision_version
    revised["created_sequence"] = int(
        revised.get("created_sequence", 0)
    ) + 1
    revised["reason"] = cases_payload.get("revision_reason") or (
        "应用用户已确认判例修正；其余题块对保持不变。"
    )
    revised["base_annotation_version"] = expected_base_version
    revised["base_annotation_sha256"] = _canonical_sha256(
        dict(base_annotation)
    )

    base_questions = _normalized_questions(base_annotation)
    for case in cases_payload["cases"]:
        question_id = str(case["question_id"])
        chunk_id = str(case["chunk_id"])
        target_facets = _sorted_facets(case["target_facets"])
        question_entry = revised["questions"].setdefault(
            question_id,
            {
                "reviewed_pool": {},
                "reviewed_provenance": {},
                "pending": [],
                "disputed": [],
            },
        )
        old_facets = _sorted_facets(
            base_questions[question_id]["reviewed_pool"][chunk_id]
        )
        question_entry.setdefault("reviewed_pool", {})[chunk_id] = (
            target_facets
        )
        provenance = question_entry.setdefault(
            "reviewed_provenance", {}
        )
        pair_provenance = copy.deepcopy(
            dict(provenance.get(chunk_id) or {})
        )
        old_final = copy.deepcopy(
            dict(
                pair_provenance.get("final")
                or {"facets": old_facets}
            )
        )
        new_final = copy.deepcopy(old_final)
        new_final["facets"] = target_facets
        new_final["rationale"] = case["rationale"]
        pair_provenance["final"] = new_final
        if "final_source" not in pair_provenance:
            pair_provenance["final_source"] = (
                old_final.get("source") or "ai_agent_screen_accepted"
            )
        if "reviewer_id" not in pair_provenance:
            pair_provenance["reviewer_id"] = (
                old_final.get("reviewer_id") or "codex-agent"
            )
        pair_provenance["correction"] = {
            "case_id": case["case_id"],
            "correction_set_id": cases_payload.get("correction_set_id"),
            "status": "user_confirmed_correction",
            "facets_before": old_facets,
            "facets_after": target_facets,
            "rationale": case["rationale"],
            "rule_ref": case.get("rule_ref"),
            "confirmation_source": cases_payload.get(
                "confirmation_source"
            ),
            "confirmed_at": cases_payload.get("confirmed_at"),
            "independent_human_blind_review": False,
            "source_quote": case.get("source_quote"),
            "source_text": case.get("source_text"),
            "source_line_start": case.get("source_line_start"),
            "source_line_end": case.get("source_line_end"),
            "doc_refs": list(case.get("doc_refs") or []),
            "previous_final": old_final,
        }
        provenance[chunk_id] = pair_provenance

    diff = diff_annotations(base_annotation, revised)
    if diff["label_change_count"] != len(cases_payload["cases"]):
        return {
            "ok": False,
            "status": "conflict",
            "conflicts": [
                {
                    "kind": "unexpected_diff_count",
                    "message": (
                        "修订后的题块对变化数与确认判例数不一致："
                        f"判例 {len(cases_payload['cases'])} 项，"
                        f"实际变化 {diff['label_change_count']} 项"
                    ),
                    "expected": len(cases_payload["cases"]),
                    "actual": diff["label_change_count"],
                }
            ],
            "changes": [],
            "annotation": None,
            "diff": diff,
            "validation": validation,
        }
    revised["label_corrections"] = _build_correction_metadata(
        cases_payload,
        base_annotation,
        expected_base_version=expected_base_version,
        diff=diff,
    )
    refreshed_labeling = _refresh_ai_agent_labeling_counts(
        revised, base_annotation, cases_payload
    )
    if refreshed_labeling is not None:
        revised["ai_agent_labeling"] = refreshed_labeling
    case_by_pair = {
        (case["question_id"], case["chunk_id"]): case["case_id"]
        for case in cases_payload["cases"]
    }
    changes = [
        {
            **item,
            "case_id": case_by_pair.get(
                (item["question_id"], item["chunk_id"])
            ),
        }
        for item in diff["label_changes"]
    ]
    return {
        "ok": True,
        "status": "applied",
        "conflicts": [],
        "changes": changes,
        "annotation": revised,
        "diff": diff,
        "validation": validation,
    }


def _config_label(protocol: Any, method: Any) -> str:
    method_text = METHOD_LABELS.get(str(method), str(method))
    return f"{protocol} {method_text}"


def _load_evidence_runs(
    evidence_package: Path,
) -> tuple[dict[str, Any], list[Path], Path]:
    package_dir = Path(evidence_package)
    manifest = _read_json_object(
        package_dir / "manifest.json", "证据包清单"
    )
    raw_runs = manifest.get("runs")
    if not isinstance(raw_runs, list) or not raw_runs:
        raise ValueError("证据包清单缺少 runs")
    run_dirs: list[Path] = []
    for item in raw_runs:
        run_id = str(item.get("run_id", "")).strip()
        if not run_id:
            raise ValueError("证据包运行缺少 run_id")
        run_dirs.append(package_dir / "runs" / "retrieval" / run_id)
    return manifest, run_dirs, package_dir / "questions"


def _metric_value(metrics: Mapping[str, Any] | None, key: str) -> Any:
    if not isinstance(metrics, Mapping):
        return None
    return metrics.get(key)


def _metrics_block(metrics: Mapping[str, Any] | None) -> dict[str, Any]:
    return {
        key: _metric_value(metrics, key)
        for key in (*MAIN_METRICS, "ndcg_at_5")
    }


def _metric_deltas(
    before: Mapping[str, Any], after: Mapping[str, Any]
) -> dict[str, float | None]:
    deltas: dict[str, float | None] = {}
    for key in (*MAIN_METRICS, "ndcg_at_5"):
        left = before.get(key)
        right = after.get(key)
        deltas[key] = (
            float(right) - float(left)
            if left is not None and right is not None
            else None
        )
    return deltas


def _record_snapshot(record: Mapping[str, Any]) -> dict[str, Any]:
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
            record.get("covered_facets_at_20", [])
        ),
        "covered_facets_at_5": list(
            record.get("covered_facets_at_5", [])
        ),
        "missing_facets_at_5": list(
            record.get("missing_facets_at_5", [])
        ),
        "observed_depth": record.get("observed_depth"),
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


def compare_fixed_ranking_rescores(
    evidence_package: Path,
    *,
    base_annotation: Path | Mapping[str, Any],
    revised_annotation: Path | Mapping[str, Any],
    cases_payload: Mapping[str, Any],
) -> dict[str, Any]:
    """固定证据包中的 12 组排名，对 v2 与修订版逐条重算并核对预期。"""
    manifest, run_dirs, question_root = _load_evidence_runs(
        evidence_package
    )
    before_report = build_retrieval_report(
        run_dirs,
        question_root=question_root,
        annotations=base_annotation,
        stage="pilot",
    )
    after_report = build_retrieval_report(
        run_dirs,
        question_root=question_root,
        annotations=revised_annotation,
        stage="pilot",
    )
    catalog = load_question_catalog(question_root)
    expected = dict(cases_payload.get("expected_rescore") or {})

    def records_by_key(
        report: Mapping[str, Any],
    ) -> dict[tuple[str, str], Mapping[str, Any]]:
        return {
            (
                str(record["config"]["run_id"]),
                str(record["question_id"]),
            ): record
            for record in report.get("question_results", [])
        }

    before_records = records_by_key(before_report)
    after_records = records_by_key(after_report)
    if set(before_records) != set(after_records):
        raise ValueError("修订前后逐题记录集合不一致，无法固定排名比较")

    before_configs = {
        str(config["run_id"]): config
        for config in before_report.get("configs", [])
    }
    after_configs = {
        str(config["run_id"]): config
        for config in after_report.get("configs", [])
    }
    if set(before_configs) != set(after_configs):
        raise ValueError("修订前后配置集合不一致")

    fixed_identical = True
    ranking_differences: list[dict[str, Any]] = []
    for key in sorted(before_records):
        left = before_records[key]
        right = after_records[key]
        if (
            left.get("candidate_ids") != right.get("candidate_ids")
            or left.get("final_ids") != right.get("final_ids")
        ):
            fixed_identical = False
            ranking_differences.append(
                {
                    "run_id": key[0],
                    "question_id": key[1],
                    "before_candidate_ids": left.get("candidate_ids"),
                    "after_candidate_ids": right.get("candidate_ids"),
                    "before_final_ids": left.get("final_ids"),
                    "after_final_ids": right.get("final_ids"),
                }
            )

    config_summaries: list[dict[str, Any]] = []
    changed_records: list[dict[str, Any]] = []
    record_order: list[tuple[str, str]] = []
    for config in before_report.get("configs", []):
        run_id = str(config["run_id"])
        after_config = after_configs[run_id]
        planned_ids = sorted(
            map(str, config.get("planned_question_ids") or [])
        )
        before_rows = [
            before_records[(run_id, question_id)]
            for question_id in planned_ids
        ]
        after_rows = [
            after_records[(run_id, question_id)]
            for question_id in planned_ids
        ]
        complete_before = sum(
            1
            for row in before_rows
            if row.get("complete_evidence_hit_at_5") == 1
        )
        complete_after = sum(
            1
            for row in after_rows
            if row.get("complete_evidence_hit_at_5") == 1
        )
        changed_question_ids: list[str] = []
        changed_complete_question_ids: list[str] = []
        for question_id in planned_ids:
            left = before_records[(run_id, question_id)]
            right = after_records[(run_id, question_id)]
            record_order.append((run_id, question_id))
            changed_fields = [
                field
                for field in COMPARED_RECORD_FIELDS
                if left.get(field) != right.get(field)
            ]
            if changed_fields:
                changed_question_ids.append(question_id)
                changed_records.append(
                    {
                        "run_id": run_id,
                        "config_label": _config_label(
                            config.get("protocol"), config.get("method")
                        ),
                        "protocol": config.get("protocol"),
                        "method": config.get("method"),
                        "question_id": question_id,
                        "changed_fields": changed_fields,
                        "before": _record_snapshot(left),
                        "after": _record_snapshot(right),
                        "candidate_ids": list(left.get("candidate_ids", [])),
                        "final_ids": list(left.get("final_ids", [])),
                    }
                )
            if left.get("complete_evidence_hit_at_5") != right.get(
                "complete_evidence_hit_at_5"
            ):
                changed_complete_question_ids.append(question_id)
        metrics_before = _metrics_block(config.get("metrics"))
        metrics_after = _metrics_block(after_config.get("metrics"))
        config_summaries.append(
            {
                "run_id": run_id,
                "config_label": _config_label(
                    config.get("protocol"), config.get("method")
                ),
                "protocol": config.get("protocol"),
                "method": config.get("method"),
                "valid_count_before": int(config.get("valid_count", 0)),
                "valid_count_after": int(
                    after_config.get("valid_count", 0)
                ),
                "complete_hits_before": complete_before,
                "complete_hits_after": complete_after,
                "complete_hits_delta": complete_after - complete_before,
                "complete_hit_changed_question_ids": (
                    changed_complete_question_ids
                ),
                "changed_question_ids": changed_question_ids,
                "metrics_before": metrics_before,
                "metrics_after": metrics_after,
                "metrics_delta": _metric_deltas(
                    metrics_before, metrics_after
                ),
            }
        )

    actual_changed_question_ids = sorted(
        {
            str(item["question_id"])
            for item in changed_records
            if item.get("changed_fields")
        }
    )
    expected_affected = (
        sorted(
            map(str, expected.get("affected_question_ids") or [])
        )
        if expected.get("affected_question_ids")
        else sorted(
            {
                str(case["question_id"])
                for case in cases_payload.get("cases", [])
            }
        )
    )
    affected_set = set(expected_affected)
    other_changed_records = [
        item
        for item in changed_records
        if str(item["question_id"]) not in affected_set
    ]
    other_checked_records = sum(
        1
        for _, question_id in record_order
        if question_id not in affected_set
    )

    affected_questions: list[dict[str, Any]] = []
    for question_id in sorted(
        affected_set | set(actual_changed_question_ids)
    ):
        question = catalog.get(question_id) or {}
        required_facets = sorted(question.get("facets") or {})
        chunk_items: list[dict[str, Any]] = []
        for case in cases_payload.get("cases", []):
            if str(case.get("question_id")) != question_id:
                continue
            rankings: dict[str, dict[str, Any]] = {}
            for summary in config_summaries:
                run_id = summary["run_id"]
                record = before_records.get((run_id, question_id)) or {}
                candidate_ids = list(record.get("candidate_ids", []))
                final_ids = list(record.get("final_ids", []))
                chunk_id = str(case.get("chunk_id"))
                rankings[run_id] = {
                    "config_label": summary["config_label"],
                    "candidate_rank": (
                        candidate_ids.index(chunk_id) + 1
                        if chunk_id in candidate_ids
                        else None
                    ),
                    "final_rank": (
                        final_ids.index(chunk_id) + 1
                        if chunk_id in final_ids
                        else None
                    ),
                    "in_final_top5": chunk_id in final_ids,
                }
            chunk_items.append(
                {
                    "case_id": case.get("case_id"),
                    "chunk_id": case.get("chunk_id"),
                    "paper_id": case.get("paper_id"),
                    "chunk_line_start": case.get("chunk_line_start"),
                    "chunk_line_end": case.get("chunk_line_end"),
                    "chunk_text_sha256": case.get("chunk_text_sha256"),
                    "facets_before": _sorted_facets(
                        case.get("base_facets")
                    ),
                    "facets_after": _sorted_facets(
                        case.get("target_facets")
                    ),
                    "rationale": case.get("rationale"),
                    "rule_ref": case.get("rule_ref"),
                    "source_text": case.get("source_text"),
                    "source_line_start": case.get("source_line_start"),
                    "source_line_end": case.get("source_line_end"),
                    "source_quote": case.get("source_quote"),
                    "doc_refs": list(case.get("doc_refs") or []),
                    "rankings": rankings,
                }
            )
        affected_questions.append(
            {
                "question_id": question_id,
                "question": question.get("question"),
                "required_facets": required_facets,
                "changed_config_labels": sorted(
                    {
                        item["config_label"]
                        for item in changed_records
                        if str(item["question_id"]) == question_id
                    }
                ),
                "chunks": chunk_items,
            }
        )

    checks: list[dict[str, Any]] = []
    expected_record_count = int(
        expected.get("expected_record_count", 144)
    )
    actual_record_count = {
        "before": len(before_report.get("question_results", [])),
        "after": len(after_report.get("question_results", [])),
    }
    records_ok = all(
        value == expected_record_count
        for value in actual_record_count.values()
    )
    checks.append(
        _check(
            "fixed_record_count",
            expected_record_count,
            actual_record_count,
            records_ok,
            (
                f"固定 12 组排名逐题记录：修订前 {actual_record_count['before']} 条，"
                f"修订后 {actual_record_count['after']} 条，要求 {expected_record_count} 条。"
            ),
        )
    )
    expected_config_count = int(
        expected.get("expected_config_count", 12)
    )
    actual_config_count = {
        "before": len(before_report.get("configs", [])),
        "after": len(after_report.get("configs", [])),
    }
    config_count_ok = all(
        value == expected_config_count
        for value in actual_config_count.values()
    )
    checks.append(
        _check(
            "fixed_config_count",
            expected_config_count,
            actual_config_count,
            config_count_ok,
            (
                f"配置数量：修订前 {actual_config_count['before']} 组，"
                f"修订后 {actual_config_count['after']} 组，"
                f"要求 {expected_config_count} 组。"
            ),
        )
    )
    checks.append(
        _check(
            "fixed_rankings_identical",
            True,
            fixed_identical,
            fixed_identical,
            (
                "修订前后 144 条记录的 candidate_ids 与 final_ids 完全一致。"
                if fixed_identical
                else (
                    f"有 {len(ranking_differences)} 条记录的候选或最终排名"
                    "发生变化；固定排名重算不允许修改排名。"
                )
            ),
        )
    )

    by_config_key = {
        (item["protocol"], item["method"]): item
        for item in config_summaries
    }
    expected_change_keys: set[tuple[Any, Any]] = set()
    for spec in expected.get("complete_hit_changes") or []:
        protocol = spec.get("protocol")
        method = spec.get("method")
        expected_change_keys.add((protocol, method))
        expected_spec = {
            key: spec[key]
            for key in ("valid_count", "before", "after")
            if key in spec
        }
        summary = by_config_key.get((protocol, method))
        if summary is None:
            actual_spec = None
            ok = False
            explanation = (
                f"找不到预期配置 {protocol} / {method}，无法核对完整命中变化。"
            )
        else:
            actual_spec = {
                "valid_count": summary["valid_count_after"],
                "before": summary["complete_hits_before"],
                "after": summary["complete_hits_after"],
            }
            ok = all(
                actual_spec.get(key) == value
                for key, value in expected_spec.items()
            )
            if ok:
                explanation = (
                    f"{_config_label(protocol, method)} 完整命中 "
                    f"{summary['complete_hits_before']}/{summary['valid_count_before']}"
                    f" → {summary['complete_hits_after']}/{summary['valid_count_after']}，"
                    "与试算预期一致。"
                )
            else:
                explanation = (
                    f"{_config_label(protocol, method)} 完整命中期望 "
                    f"{expected_spec.get('before')}→{expected_spec.get('after')}，"
                    f"实测 {summary['complete_hits_before']}→"
                    f"{summary['complete_hits_after']}；请核对判例块是否进入该配置前五、"
                    "基础标注是否仍为 v2，以及是否改动了其他题块对。"
                )
        checks.append(
            _check(
                f"complete_hit:{protocol}:{method}",
                expected_spec,
                actual_spec,
                ok,
                explanation,
            )
        )

    unchanged_configs = [
        item
        for item in config_summaries
        if item["complete_hits_before"] == item["complete_hits_after"]
    ]
    expected_unchanged = int(
        expected.get(
            "unchanged_complete_hit_configs",
            max(0, len(config_summaries) - len(expected_change_keys)),
        )
    )
    unexpected_changes = [
        item
        for item in config_summaries
        if (item["protocol"], item["method"])
        not in expected_change_keys
        and item["complete_hits_before"] != item["complete_hits_after"]
    ]
    unchanged_ok = len(unchanged_configs) == expected_unchanged
    checks.append(
        _check(
            "unchanged_complete_hit_configs",
            expected_unchanged,
            len(unchanged_configs),
            unchanged_ok,
            (
                f"除 {len(expected_change_keys)} 个预期变化配置外，"
                f"其余 {len(unchanged_configs)} 组完整命中题数相同。"
                if unchanged_ok
                else (
                    f"期望 {expected_unchanged} 组完整命中题数不变，"
                    f"实测 {len(unchanged_configs)} 组；"
                    "请逐组核对完整命中是否在非预期配置上发生变化。"
                )
            ),
        )
    )
    affected_ok = actual_changed_question_ids == expected_affected
    checks.append(
        _check(
            "affected_question_ids",
            expected_affected,
            actual_changed_question_ids,
            affected_ok,
            (
                f"得分变化只出现在预期题目：{expected_affected}。"
                if affected_ok
                else (
                    f"期望变化题号为 {expected_affected}，"
                    f"实测为 {actual_changed_question_ids}；"
                    "请核对是否修改了预期题之外的标注。"
                )
            ),
        )
    )
    other_expected = bool(expected.get("other_questions_identical", True))
    other_identical = len(other_changed_records) == 0
    checks.append(
        _check(
            "other_questions_identical",
            other_expected,
            other_identical,
            other_identical == other_expected,
            (
                f"其余 {other_checked_records} 条非预期题目记录的三项主指标、"
                "nDCG@5、覆盖要点与首次完整位置完全一致。"
                if other_identical
                else (
                    f"其余题目中有 {len(other_changed_records)} 条记录发生变化，"
                    "已逐条列入偏差说明；请核对是否误改了其他题块对。"
                )
            ),
        )
    )

    deviations: list[dict[str, Any]] = [
        {
            "name": check["name"],
            "expected": check["expected"],
            "actual": check["actual"],
            "explanation": check["explanation"],
        }
        for check in checks
        if not check["ok"]
    ]
    for record in other_changed_records:
        deviations.append(
            {
                "name": (
                    f"other_question_changed:{record['run_id']}:"
                    f"{record['question_id']}"
                ),
                "expected": "unchanged",
                "actual": {
                    "before": record["before"],
                    "after": record["after"],
                },
                "explanation": (
                    f"题目 {record['question_id']} 在配置 "
                    f"{record['config_label']} 的得分发生变化，"
                    "超出已确认判例范围；请核对该题标注或排名是否被改动。"
                ),
            }
        )
    for config_summary in unexpected_changes:
        deviations.append(
            {
                "name": (
                    f"unexpected_complete_hit_change:"
                    f"{config_summary['protocol']}:{config_summary['method']}"
                ),
                "expected": {
                    "before": config_summary["complete_hits_before"],
                    "after": config_summary["complete_hits_before"],
                },
                "actual": {
                    "before": config_summary["complete_hits_before"],
                    "after": config_summary["complete_hits_after"],
                },
                "explanation": (
                    f"{config_summary['config_label']} 不在预期变化配置中，"
                    f"但完整命中由 {config_summary['complete_hits_before']} "
                    f"变为 {config_summary['complete_hits_after']}；"
                    "请检查修正块在该配置中的名次与覆盖要点。"
                ),
            }
        )

    all_ok = all(check["ok"] for check in checks)
    implementation_sha256 = _file_sha256(Path(__file__))
    report_id = _canonical_sha256(
        {
            "report_version": RESCORE_REPORT_VERSION,
            "correction_set_id": cases_payload.get("correction_set_id"),
            "fixed_rankings": {
                "run_ids": [
                    str(item.get("run_id")) for item in manifest["runs"]
                ],
                "record_count": actual_record_count,
                "config_count": actual_config_count,
            },
            "base_report_id": before_report.get("report_id"),
            "revised_report_id": after_report.get("report_id"),
            "implementation_sha256": implementation_sha256,
        }
    )
    comparison = {
        "schema_version": SCHEMA_VERSION,
        "report_version": RESCORE_REPORT_VERSION,
        "report_id": report_id,
        "implementation_sha256": implementation_sha256,
        "correction_set_id": cases_payload.get("correction_set_id"),
        "fixed_rankings": {
            "evidence_package": str(evidence_package),
            "run_ids": [
                str(item.get("run_id")) for item in manifest["runs"]
            ],
            "config_count": actual_config_count["before"],
            "question_count": len(
                {
                    question_id
                    for _, question_id in record_order
                }
            ),
            "record_count": len(before_report.get("question_results", [])),
            "before_records": len(
                before_report.get("question_results", [])
            ),
            "after_records": len(
                after_report.get("question_results", [])
            ),
            "rankings_identical": fixed_identical,
        },
        "base_annotation": {
            "version": before_report["annotation"].get("version"),
            "pool_version": before_report["annotation"].get(
                "pool_version"
            ),
            "content_sha256": before_report["annotation"].get(
                "content_sha256"
            ),
            "report_id": before_report.get("report_id"),
        },
        "revised_annotation": {
            "version": after_report["annotation"].get("version"),
            "pool_version": after_report["annotation"].get(
                "pool_version"
            ),
            "content_sha256": after_report["annotation"].get(
                "content_sha256"
            ),
            "report_id": after_report.get("report_id"),
        },
        "corrections": {
            "cases": copy.deepcopy(
                list(cases_payload.get("cases") or [])
            ),
            "affected_question_ids": expected_affected,
            "independent_human_blind_review_count": int(
                cases_payload.get(
                    "independent_human_blind_review_count", 0
                )
            ),
            "confirmation_source": cases_payload.get(
                "confirmation_source"
            ),
        },
        "configs": config_summaries,
        "changed_records": changed_records,
        "other_question_records": {
            "expected_unchanged": other_expected,
            "checked_records": other_checked_records,
            "changed_records": other_changed_records,
            "identical": other_identical,
        },
        "affected_questions": affected_questions,
        "checks": checks,
        "deviations": deviations,
        "all_ok": all_ok,
        "trace": {
            "fixed_rankings_replayed": True,
            "ranking_scores_rescaled": False,
            "metric_cache_used": False,
            "before_report_id": before_report.get("report_id"),
            "after_report_id": after_report.get("report_id"),
        },
    }
    return {
        "comparison": comparison,
        "before_report": before_report,
        "after_report": after_report,
    }


def _format_percentage(value: Any) -> str:
    if value is None:
        return "待计分"
    return f"{float(value):.2%}"


def _format_count(value: Any, valid: Any) -> str:
    if value is None or valid in (None, 0):
        return "待计分"
    return f"{int(round(float(value)))}/{int(valid)}"


def _format_rank(value: Any) -> str:
    if value is None:
        return "未完整"
    return str(value)


def _format_chunk_ranking(item: Mapping[str, Any]) -> str:
    candidate_rank = item.get("candidate_rank")
    final_rank = item.get("final_rank")
    if candidate_rank is None:
        return "未进入候选"
    if final_rank is None:
        return f"候选第 {candidate_rank} / 前五未进入"
    return f"候选第 {candidate_rank} / 前五第 {final_rank}"


def render_rescore_markdown(result: Mapping[str, Any]) -> str:
    comparison = result["comparison"]
    lines = [
        f"# 标注修正重算结果 {comparison['report_id'][:16]}",
        "",
        (
            f"- 修正集：`{comparison['correction_set_id']}`；"
            f"修复版本 v{comparison['revised_annotation']['version']}，"
            f"原版 v{comparison['base_annotation']['version']}。"
        ),
        (
            f"- 固定排名：{comparison['fixed_rankings']['config_count']} 组配置 × "
            f"{comparison['fixed_rankings']['question_count']} 题 = "
            f"{comparison['fixed_rankings']['record_count']} 条记录；"
            f"排名逐条一致：{comparison['fixed_rankings']['rankings_identical']}。"
        ),
        f"- 全部预期核对：{'通过' if comparison['all_ok'] else '存在偏差'}。",
        "",
        "## 12 组配置前后成绩",
        "",
        "| 配置 | 有效题（前/后） | 前20要点召回率（前→后） | 前5要点召回率（前→后） | 完整命中率（前→后） | 完整命中题数（前→后） |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for item in comparison["configs"]:
        before = item["metrics_before"]
        after = item["metrics_after"]
        lines.append(
            f"| {item['config_label']} | "
            f"{item['valid_count_before']}/{item['valid_count_after']} | "
            f"{_format_percentage(before.get('facet_recall_at_20'))} → "
            f"{_format_percentage(after.get('facet_recall_at_20'))} | "
            f"{_format_percentage(before.get('facet_recall_at_5'))} → "
            f"{_format_percentage(after.get('facet_recall_at_5'))} | "
            f"{_format_percentage(before.get('complete_evidence_hit_at_5'))} → "
            f"{_format_percentage(after.get('complete_evidence_hit_at_5'))} | "
            f"{_format_count(item['complete_hits_before'], item['valid_count_before'])} → "
            f"{_format_count(item['complete_hits_after'], item['valid_count_after'])} |"
        )
    lines.extend(["", "## 受影响的题目与原文", ""])
    for question in comparison["affected_questions"]:
        lines.append(f"### {question['question_id']}")
        if question.get("question"):
            lines.append("")
            lines.append(f"> {question['question']}")
        for chunk in question["chunks"]:
            lines.extend(
                [
                    "",
                    (
                        f"- 块 `{chunk['chunk_id']}`：第 "
                        f"{chunk['chunk_line_start']}～{chunk['chunk_line_end']} 行，"
                        f"要点 {chunk['facets_before']} → {chunk['facets_after']}。"
                    ),
                    f"- 原文引句（{chunk.get('source_text')} 第 "
                    f"{chunk.get('source_line_start')}～{chunk.get('source_line_end')} 行）：",
                    f"  > {chunk.get('source_quote')}",
                    f"- 判断依据：{chunk.get('rationale')}",
                ]
            )
            if chunk.get("doc_refs"):
                lines.append(
                    "- 判例记录："
                    + "、".join(f"`{ref}`" for ref in chunk["doc_refs"])
                )
            if chunk.get("source_text"):
                lines.append(
                    f"- 原文位置：`{chunk['source_text']}#L"
                    f"{chunk.get('source_line_start')}`"
                )
            ranking_bits = [
                f"{item['config_label']}="
                + _format_chunk_ranking(item)
                for item in chunk.get("rankings", {}).values()
            ]
            lines.append("- 固定排名：" + "；".join(ranking_bits))

    lines.extend(
        [
            "",
            "## 受影响的逐条记录",
            "",
            "| 配置 | 题号 | 前5要点召回率（前→后） | 完整命中（前→后） | 首次完整位置（前→后） | 前五覆盖要点（后） |",
            "|---|---|---:|---:|---:|---|",
        ]
    )
    for record in comparison["changed_records"]:
        before = record["before"]
        after = record["after"]
        lines.append(
            f"| {record['config_label']} | {record['question_id']} | "
            f"{_format_percentage(before.get('facet_recall_at_5'))} → "
            f"{_format_percentage(after.get('facet_recall_at_5'))} | "
            f"{_format_percentage(before.get('complete_evidence_hit_at_5'))} → "
            f"{_format_percentage(after.get('complete_evidence_hit_at_5'))} | "
            f"{_format_rank(before.get('first_complete_rank'))} → "
            f"{_format_rank(after.get('first_complete_rank'))} | "
            f"{after.get('covered_facets_at_5')} |"
        )

    lines.extend(
        [
            "",
            "## 核对结果",
            "",
            "| 检查项 | 预期 | 实测 | 结果 | 说明 |",
            "|---|---|---|---|---|",
        ]
    )
    for check in comparison["checks"]:
        lines.append(
            f"| `{check['name']}` | {check['expected']} | "
            f"{check['actual']} | {'通过' if check['ok'] else '偏差'} | "
            f"{check['explanation']} |"
        )
    if comparison["deviations"]:
        lines.extend(["", "### 偏差逐项解释", ""])
        for deviation in comparison["deviations"]:
            lines.append(
                f"- `{deviation['name']}`：预期 {deviation['expected']}，"
                f"实测 {deviation['actual']}。{deviation['explanation']}"
            )
    else:
        lines.extend(
            [
                "",
                (
                    f"其余 {comparison['other_question_records']['checked_records']} "
                    "条非预期题目记录完全一致，无偏差。"
                ),
            ]
        )
    return "\n".join(lines) + "\n"


def write_rescore_results(
    result: Mapping[str, Any],
    *,
    output_root: Path,
) -> dict[str, Any]:
    """写出修订前后逐题明细、比较报告与检测清单。"""
    comparison = result["comparison"]
    report_id = str(comparison["report_id"])
    output_dir = (
        Path(output_root) / f"label-corrections-{report_id[:16]}"
    )
    comparison_path = output_dir / "comparison.json"
    before_path = output_dir / "before-question-results.json"
    after_path = output_dir / "after-question-results.json"
    results_path = output_dir / "results.md"
    manifest_path = output_dir / "manifest.json"

    _atomic_write_json(comparison_path, comparison)
    _atomic_write_json(
        before_path,
        result["before_report"].get("question_results", []),
    )
    _atomic_write_json(
        after_path,
        result["after_report"].get("question_results", []),
    )
    _atomic_write_text(
        results_path, render_rescore_markdown(result)
    )
    files = []
    for name, path in (
        ("comparison.json", comparison_path),
        ("before-question-results.json", before_path),
        ("after-question-results.json", after_path),
        ("results.md", results_path),
    ):
        files.append(
            {
                "path": name,
                "bytes": path.stat().st_size,
                "sha256": _file_sha256(path),
            }
        )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "report_version": RESCORE_REPORT_VERSION,
        "report_id": report_id,
        "correction_set_id": comparison.get("correction_set_id"),
        "base_report_id": comparison["trace"].get(
            "before_report_id"
        ),
        "revised_report_id": comparison["trace"].get(
            "after_report_id"
        ),
        "all_ok": bool(comparison.get("all_ok")),
        "files": files,
    }
    _atomic_write_json(manifest_path, manifest)
    return {
        "report_id": report_id,
        "output_dir": str(output_dir),
        "comparison_path": str(comparison_path),
        "results_path": str(results_path),
        "manifest_path": str(manifest_path),
        "before_questions_path": str(before_path),
        "after_questions_path": str(after_path),
        "all_ok": bool(comparison.get("all_ok")),
    }


def _as_payload(
    value: Mapping[str, Any] | Path,
    description: str,
) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    return _read_json_object(Path(value), description)


def apply_confirmed_cases(
    cases_payload: Mapping[str, Any] | Path,
    *,
    base_annotation: Mapping[str, Any] | Path,
    question_root: Path,
    chunks_path: Path,
    output_path: Path,
    pool_path: Path | None = None,
    paper_text_root: Path | None = None,
    require_paper_text: bool = False,
) -> dict[str, Any]:
    """应用已确认判例到独立快照；目标已一致时不再改写，冲突时保留原文件。"""
    cases = _as_payload(cases_payload, "判例输入")
    base = _as_payload(base_annotation, "原标注")
    built = build_revised_annotation(
        cases,
        base_annotation=base,
        question_root=question_root,
        chunks_path=chunks_path,
        pool_path=pool_path,
        paper_text_root=paper_text_root,
        require_paper_text=require_paper_text,
    )
    output_path = Path(output_path)
    result = {
        **built,
        "written": False,
        "output_path": str(output_path),
    }
    if not built["ok"]:
        return result
    if output_path.exists():
        existing = _read_json_object(output_path, "目标修订标注")
        if _canonical_sha256(existing) == _canonical_sha256(
            built["annotation"]
        ):
            status = (
                "already_applied"
                if built["status"] == "already_applied"
                else "already_present"
            )
            return {
                **result,
                "status": status,
                "written": False,
            }
        diff = diff_annotations(existing, built["annotation"])
        return {
            **result,
            "ok": False,
            "status": "conflict",
            "written": False,
            "diff": diff,
            "conflicts": [
                {
                    "kind": "output_conflict",
                    "message": (
                        f"目标修订文件已存在且内容不同：{output_path}；"
                        "已保留原文件，请逐项核对差异后再处理。"
                    ),
                    "field": "output_path",
                    "expected": "与判例应用结果一致",
                    "actual": "目标文件内容不同",
                    "diff": diff,
                }
            ],
        }
    _atomic_write_json(output_path, built["annotation"])
    return {
        **result,
        "written": True,
    }


def verify_confirmed_revision(
    cases_payload: Mapping[str, Any] | Path,
    *,
    base_annotation: Mapping[str, Any] | Path,
    revised_annotation: Mapping[str, Any] | Path,
    question_root: Path,
    chunks_path: Path,
    pool_path: Path | None = None,
    paper_text_root: Path | None = None,
    require_paper_text: bool = False,
) -> dict[str, Any]:
    """核验已有修订快照是否恰为 v2 应用确认判例后的结果。"""
    cases = _as_payload(cases_payload, "判例输入")
    base = _as_payload(base_annotation, "原标注")
    revised = _as_payload(revised_annotation, "修订标注")
    built = build_revised_annotation(
        cases,
        base_annotation=base,
        question_root=question_root,
        chunks_path=chunks_path,
        pool_path=pool_path,
        paper_text_root=paper_text_root,
        require_paper_text=require_paper_text,
    )
    validation = built.get("validation") or {}
    validation_fields = {
        key: validation.get(key)
        for key in (
            "cases",
            "summary",
            "paper_text_checked",
            "paper_text_root",
            "confirmation_source",
            "confirmed_at",
            "base_annotation_version",
            "pool_version",
        )
    }
    if not built["ok"]:
        return {
            **built,
            **validation_fields,
            "revision_match": False,
            "revision_diff": None,
            "revised_annotation": revised,
        }
    expected = built["annotation"]
    match = _canonical_sha256(revised) == _canonical_sha256(expected)
    diff = diff_annotations(revised, expected)
    revision_conflicts: list[dict[str, Any]] = []
    if not match:
        for key in (
            "annotation_version",
            "pool_version",
            "base_annotation_version",
            "base_annotation_sha256",
            "reason",
            "label_corrections",
            "ai_agent_labeling",
        ):
            if revised.get(key) != expected.get(key):
                revision_conflicts.append(
                    {
                        "kind": "revised_annotation_mismatch",
                        "message": f"修订文件的 {key} 与判例应用结果不一致",
                        "field": key,
                        "expected": expected.get(key),
                        "actual": revised.get(key),
                    }
                )
        if diff["label_change_count"]:
            revision_conflicts.append(
                {
                    "kind": "revised_annotation_mismatch",
                    "message": (
                        "修订文件的题块要点与判例应用结果不一致："
                        f"差异 {diff['label_change_count']} 项"
                    ),
                    "field": "reviewed_pool",
                    "expected": expected,
                    "actual": revised,
                    "diff": diff,
                }
            )
        if not revision_conflicts:
            revision_conflicts.append(
                {
                    "kind": "revised_annotation_mismatch",
                    "message": "修订文件与判例应用结果整体内容不一致",
                    "field": "content_sha256",
                    "expected": _canonical_sha256(expected),
                    "actual": _canonical_sha256(revised),
                }
            )
    return {
        **built,
        **validation_fields,
        "ok": not revision_conflicts,
        "status": "verified" if match else "conflict",
        "conflicts": revision_conflicts,
        "revision_match": match,
        "revision_diff": diff,
        "revised_annotation": revised,
    }


def format_confirmed_validation(result: Mapping[str, Any]) -> str:
    summary = result.get("summary") or {}
    status = "校验通过" if result.get("ok") else "校验失败"
    lines = [
        f"判例校验：{status}",
        (
            f"判例 {summary.get('case_count', 0)} 项，题号 "
            f"{summary.get('question_ids', [])}；"
            f"受影响题块对 {summary.get('affected_pair_count', 0)} 项；"
            f"独立人工盲审 {summary.get('independent_human_blind_review_count', 0)} 项。"
        ),
        (
            f"确认来源：{result.get('confirmation_source') or '未记录'}"
            f"（确认日期：{result.get('confirmed_at') or '未记录'}）。"
        ),
        (
            f"目标要点 {summary.get('target_facets_union', [])}，"
            f"必需要点 {summary.get('required_facets', [])}，"
            "合并覆盖全部要点："
            f"{'是' if summary.get('combined_covers_all_facets') else '否'}。"
        ),
        (
            "原文文件核对："
            + (
                "通过"
                if result.get("paper_text_checked")
                else "未全部核对（未指定 --paper-text-root 或缺少原文文件）"
            )
        ),
    ]
    for item in result.get("cases", []):
        checks = item.get("checks") or {}
        lines.append(
            f"- {item.get('case_id')} {item.get('question_id')} / "
            f"{item.get('chunk_id')}：{item.get('base_facets')} → "
            f"{item.get('target_facets')}；单要点支持="
            f"{item.get('supports_single_facet')}，题目校验="
            f"{(checks.get('question') or {}).get('ok')}，块校验="
            f"{(checks.get('chunk') or {}).get('ok')}，引句匹配="
            f"{(checks.get('chunk') or {}).get('quote_matched')}"
        )
    if "revision_match" in result:
        lines.append(
            "修订文件核对："
            + ("通过" if result.get("revision_match") else "不一致")
        )
    if result.get("conflicts"):
        lines.append("冲突与差异：")
        for conflict in result["conflicts"]:
            lines.append(
                f"- [{conflict.get('kind')}] {conflict.get('message')}"
            )
    return "\n".join(lines)


def format_apply_result(result: Mapping[str, Any]) -> str:
    status = result.get("status")
    if not result.get("ok"):
        lines = ["修订应用：存在冲突，未写入目标文件。"]
        for conflict in result.get("conflicts", []):
            lines.append(
                f"- [{conflict.get('kind')}] {conflict.get('message')}"
            )
        return "\n".join(lines)
    diff = result.get("diff") or {}
    lines: list[str] = []
    if result.get("written"):
        lines.append(f"修订已写入：{result.get('output_path')}")
    elif status == "already_applied":
        lines.append(
            f"重复应用幂等：修订版本已包含全部确认判例，未改写 {result.get('output_path')}"
        )
    elif status == "already_present":
        lines.append(
            f"目标修订文件已存在且内容一致，未改写 {result.get('output_path')}"
        )
    else:
        lines.append(f"未改写：{result.get('output_path')}")
    lines.append(
        f"逐项对比：共 {diff.get('compared_pair_count', 0)} 个题块对，"
        f"修改 {diff.get('label_change_count', 0)} 项，"
        f"未变化 {diff.get('unchanged_pair_count', 0)} 项。"
    )
    for change in result.get("changes", []):
        lines.append(
            f"- {change.get('case_id') or ''} {change.get('question_id')} / "
            f"{change.get('chunk_id')}：{change.get('before')} → "
            f"{change.get('after')}"
        )
    return "\n".join(lines)


def format_rescore_result(result: Mapping[str, Any]) -> str:
    comparison = result["comparison"]
    lines = [
        (
            f"固定排名重算：{comparison['fixed_rankings']['config_count']} 组配置 × "
            f"{comparison['fixed_rankings']['question_count']} 题 = "
            f"{comparison['fixed_rankings']['record_count']} 条记录；"
            f"排名逐条一致：{comparison['fixed_rankings']['rankings_identical']}"
        )
    ]
    for item in comparison["configs"]:
        lines.append(
            f"{item['config_label']}：有效 "
            f"{item['valid_count_before']}/{item['valid_count_after']}；"
            f"完整命中 "
            f"{item['complete_hits_before']}/{item['valid_count_before']} → "
            f"{item['complete_hits_after']}/{item['valid_count_after']}"
        )
    lines.append(
        "预期核对："
        + ("通过" if comparison.get("all_ok") else "存在偏差")
    )
    for deviation in comparison.get("deviations", []):
        lines.append(
            f"- {deviation['name']}：预期 {deviation['expected']}，"
            f"实测 {deviation['actual']}；{deviation['explanation']}"
        )
    other = comparison["other_question_records"]
    lines.append(
        f"其余题目记录：检查 {other['checked_records']} 条，"
        f"完全一致：{other['identical']}"
    )
    return "\n".join(lines)
