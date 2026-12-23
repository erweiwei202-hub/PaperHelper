"""合并已确认判例与全量 AI 复核，冻结可回查标注并统一重算固定排名。"""

from __future__ import annotations

import copy
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from myagent.evaluation.evidence_review import (
    decisions_payload as build_decisions_payload,
    review_snapshot as build_review_snapshot,
)
from myagent.experiments.pilot.label_corrections import (
    COMPARED_RECORD_FIELDS,
    MAIN_METRICS,
    METHOD_LABELS,
    _sorted_facets,
    build_revised_annotation,
    load_chunks,
    question_fingerprint,
)
from myagent.common.review_common import (
    canonical_sha256 as _canonical_sha256,
    normalize_match_text,
    normalize_quotes,
    normalized_file_bytes,
    normalized_file_sha256 as _file_sha256,
    normalized_text_bytes,
    normalized_text_sha256,
    pair_identity_sha256,
    pair_source_metadata,
    question_identity_sha256,
    read_json_object,
    strict_json_load,
    text_sha256,
    validate_question_text_fields,
)
from myagent.evaluation.scoring_report import (
    build_retrieval_report,
    load_question_catalog,
)


SCHEMA_VERSION = 1
FREEZE_REPORT_VERSION = "label-freeze-quality-report-v1"
RESCORE_REPORT_VERSION = "label-freeze-rescore-v1"
EXPECTED_RULE_VERSION = "evidence-review-v1"
SOURCE_PROFILES = {"pilot", "formal"}
_FORMAL_DEV_SELECTION_REASON = (
    "本次冻结只覆盖当前正式划分的统一标注；默认检索路径、参数与"
    "提示词仍需 T12 决策，独立验证需 T13 单独建池、冻结并运行。"
)
_FORMAL_VAL_SELECTION_REASON = (
    "本次冻结覆盖独立验证集（VAL）的统一标注；只用于按已冻结配置和"
    "实验卡重算 T13 结果，不得用验证集成绩回头调整默认路径、参数或提示词。"
)
_FORMAL_DEV_FOURTH_LIMITATION = (
    "正式开发集结果不构成独立验证；T12 选择与 T13 验证须分别记录。"
)
_FORMAL_VAL_FOURTH_LIMITATION = (
    "本冻结覆盖独立验证集；若题面、证据映射或标注随后修订，"
    "必须保留旧版并另建版本，不能据此宣称完全未触碰验证集。"
)
_FORMAL_VAL_LEGACY_SELECTION_REASON = _FORMAL_DEV_SELECTION_REASON
_FORMAL_VAL_LEGACY_FOURTH_LIMITATION = _FORMAL_DEV_FOURTH_LIMITATION
FINAL_REVIEW_STATUSES = {"supported", "reviewed_no_support"}
BLOCKING_REVIEW_STATUSES = {
    "pending": "待审",
    "stale": "过期",
    "unresolved": "待判定",
}


def _read_json_object(path: Path, description: str) -> dict[str, Any]:
    return read_json_object(Path(path), description)


def _as_payload(
    value: Mapping[str, Any] | Path | None, description: str
) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        return copy.deepcopy(dict(value))
    return _read_json_object(Path(value), description)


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
    return normalized_text_bytes(text)


def _add_conflict(
    conflicts: list[dict[str, Any]],
    kind: str,
    message: str,
    **fields: Any,
) -> None:
    conflicts.append({"kind": kind, "message": message, **fields})


def _normalize_split(split: str) -> str:
    value = str(split).strip().lower()
    if not value or any(
        character not in "abcdefghijklmnopqrstuvwxyz0123456789_-"
        for character in value
    ):
        raise ValueError(f"划分名称无效：{split}")
    return value


def _load_pool(pool_root: Path) -> tuple[dict[str, Any], Path]:
    root = Path(pool_root)
    path = root if root.is_file() else root / "pool" / "pool.json"
    if not path.is_file():
        raise FileNotFoundError(f"候选池不存在：{path}")
    pool = _read_json_object(path, "候选池")
    if pool.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("候选池 schema_version 不受支持")
    if not str(pool.get("pool_version", "")).strip():
        raise ValueError("候选池缺少 pool_version")
    if not isinstance(pool.get("questions"), dict):
        raise ValueError("候选池缺少 questions")
    return pool, path


def _question_core(question: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": question.get("id"),
        "version": question.get("version"),
        "question": question.get("question"),
        "standalone_query": question.get("standalone_query"),
        "facets": dict(question.get("facets") or {}),
        "paper_ids": list(question.get("paper_ids") or []),
    }


def _question_snapshot_core(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": snapshot.get("id"),
        "version": snapshot.get("version"),
        "question": snapshot.get("question"),
        "facets": dict(snapshot.get("facets") or {}),
        "paper_ids": list(snapshot.get("paper_ids") or []),
    }


def _question_snapshot_matches(
    snapshot: Mapping[str, Any], question: Mapping[str, Any]
) -> bool:
    """比较候选池/复核快照与题库中的题目核心字段。"""
    actual = _question_snapshot_core(snapshot)
    expected = {
        "id": question.get("id"),
        "version": question.get("version"),
        "question": question.get("question"),
        "facets": dict(question.get("facets") or {}),
        "paper_ids": list(question.get("paper_ids") or []),
    }
    if actual != expected:
        return False
    if "standalone_query" in snapshot and (
        snapshot.get("standalone_query") != question.get("standalone_query")
    ):
        return False
    return True


def _selected_pool_questions(
    pool: Mapping[str, Any], split: str
) -> dict[str, dict[str, Any]]:
    selected: dict[str, dict[str, Any]] = {}
    for question_id, question in pool["questions"].items():
        question_split = str(question.get("split", "")).strip().lower()
        if question_split == split:
            selected[str(question_id)] = question
    return selected


def _normalize_annotation_parts(
    annotation: Mapping[str, Any],
) -> tuple[dict[str, dict[str, list[str]]], dict[str, dict[str, Any]]]:
    raw_questions = annotation.get("questions")
    if not isinstance(raw_questions, Mapping):
        raise ValueError("标注缺少 questions")
    pools: dict[str, dict[str, list[str]]] = {}
    provenance: dict[str, dict[str, Any]] = {}
    for question_id, item in raw_questions.items():
        if not isinstance(item, Mapping):
            raise ValueError(f"标注题目不是对象：{question_id}")
        pairs = item.get("reviewed_pool")
        if not isinstance(pairs, Mapping):
            raise ValueError(f"标注题目缺少 reviewed_pool：{question_id}")
        pools[str(question_id)] = {
            str(chunk_id): _sorted_facets(facets)
            for chunk_id, facets in pairs.items()
        }
        provenance[str(question_id)] = copy.deepcopy(
            dict(item.get("reviewed_provenance") or {})
        )
    return pools, provenance


def _chunk_quote_in_text(quote: str, text: str) -> bool:
    return normalize_match_text(quote) in normalize_match_text(text)


def _is_proposal_origin(pair: Mapping[str, Any]) -> bool:
    return (
        str(pair.get("candidate_origin", "")).strip()
        == "equivalent_evidence_proposal"
        or isinstance(pair.get("equivalent_evidence_proposal"), Mapping)
    )


def _load_pool_manifest(pool_path: Path) -> dict[str, Any]:
    manifest_path = Path(pool_path).parent / "manifest.json"
    if not manifest_path.is_file():
        return {}
    return _read_json_object(manifest_path, "候选池清单")


def _review_source_annotation_present(state: Mapping[str, Any]) -> bool:
    return any(
        state.get(field) not in (None, "", 0)
        for field in (
            "source_annotation_path",
            "source_annotation_version",
            "source_annotation_sha256",
            "source_annotation_pool_version",
        )
    )


def _review_snapshot_differences(
    existing: Mapping[str, Any],
    expected: Mapping[str, Any],
) -> tuple[bool, list[str], bool]:
    """比较当前复核快照；仅兼容旧快照缺少新增元数据字段。"""
    if _canonical_sha256(existing) == _canonical_sha256(expected):
        return True, [], False
    if "source_annotation_pool_version" not in existing:
        compatible = copy.deepcopy(dict(expected))
        compatible.pop("source_annotation_pool_version", None)
        if _canonical_sha256(existing) == _canonical_sha256(compatible):
            return True, [], True
    differing_fields = sorted(
        field
        for field in set(existing) | set(expected)
        if existing.get(field) != expected.get(field)
    )
    return False, differing_fields, False


def _old_versions_preserved(
    *,
    review_split_dir: Path,
    review_version: Any,
    annotation_version: int,
    base_annotation_path: Path | None,
    base_version: int,
    confirmed_annotation_path: Path | None,
    confirmed_version: int | None,
) -> bool:
    if base_annotation_path is None or not base_annotation_path.is_file():
        return False
    if base_version >= annotation_version:
        return False
    if confirmed_annotation_path is not None:
        if not confirmed_annotation_path.is_file():
            return False
        if confirmed_version is None or confirmed_version >= annotation_version:
            return False
    try:
        current_review_version = int(review_version)
    except (TypeError, ValueError):
        return False
    if current_review_version < 1:
        return False
    return all(
        (
            review_split_dir
            / "versions"
            / f"review-v{version:04d}.json"
        ).is_file()
        for version in range(1, current_review_version + 1)
    )


def _annotation_version(annotation: Mapping[str, Any]) -> int:
    return int(
        annotation.get("annotation_version", annotation.get("version", 0))
        or 0
    )


def _relative_path(path: Path) -> str:
    resolved = Path(path).resolve()
    try:
        from myagent.corpus import PROJECT_ROOT

        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except (ValueError, ImportError):
        return resolved.as_posix()


def _source_fingerprints(
    *,
    pool: Mapping[str, Any],
    pool_path: Path,
    base_annotation: Mapping[str, Any],
    base_annotation_path: Path | None,
    confirmed_cases: Mapping[str, Any] | None,
    confirmed_cases_path: Path | None,
    confirmed_annotation: Mapping[str, Any] | None,
    confirmed_annotation_path: Path | None,
    review_state: Mapping[str, Any],
    review_state_path: Path,
    chunks: Mapping[str, Any],
    chunks_path: Path,
    proposals: Mapping[str, Any] | None,
    proposals_path: Path | None,
) -> dict[str, Any]:
    return {
        "pool_version": pool.get("pool_version"),
        "pool_path": _relative_path(pool_path),
        "pool_canonical_sha256": _canonical_sha256(pool),
        "pool_file_sha256": _file_sha256(pool_path),
        "base_annotation_version": _annotation_version(base_annotation),
        "base_annotation_pool_version": base_annotation.get("pool_version"),
        "base_annotation_path": (
            _relative_path(base_annotation_path)
            if base_annotation_path is not None
            else None
        ),
        "base_annotation_canonical_sha256": _canonical_sha256(
            base_annotation
        ),
        "base_annotation_file_sha256": (
            _file_sha256(base_annotation_path)
            if base_annotation_path is not None
            else None
        ),
        "confirmed_cases_sha256": (
            _canonical_sha256(confirmed_cases)
            if confirmed_cases is not None
            else None
        ),
        "confirmed_cases_path": (
            _relative_path(confirmed_cases_path)
            if confirmed_cases_path is not None
            else None
        ),
        "confirmed_annotation_version": (
            _annotation_version(confirmed_annotation)
            if confirmed_annotation is not None
            else None
        ),
        "confirmed_annotation_sha256": (
            _canonical_sha256(confirmed_annotation)
            if confirmed_annotation is not None
            else None
        ),
        "confirmed_annotation_path": (
            _relative_path(confirmed_annotation_path)
            if confirmed_annotation_path is not None
            else None
        ),
        "review_version": review_state.get("review_version"),
        "review_rule_version": review_state.get("rule_version"),
        "source_annotation_version": review_state.get(
            "source_annotation_version"
        ),
        "source_annotation_pool_version": review_state.get(
            "source_annotation_pool_version"
        ),
        "source_annotation_sha256": review_state.get(
            "source_annotation_sha256"
        ),
        "review_path": _relative_path(review_state_path),
        "review_state_canonical_sha256": _canonical_sha256(review_state),
        "review_state_file_sha256": _file_sha256(review_state_path),
        "proposals_version": (
            proposals.get("version") if proposals is not None else None
        ),
        "proposals_sha256": (
            _canonical_sha256(proposals)
            if proposals is not None
            else None
        ),
        "proposals_path": (
            _relative_path(proposals_path)
            if proposals_path is not None
            else None
        ),
        "chunks_path": _relative_path(chunks_path),
        "chunks_file_sha256": _file_sha256(chunks_path),
        "chunk_count": len(chunks),
    }


def build_frozen_annotation(
    *,
    pool_root: Path,
    question_root: Path,
    chunks_path: Path,
    base_annotation: Path | Mapping[str, Any],
    confirmed_cases: Path | Mapping[str, Any] | None,
    review_root: Path,
    split: str = "dev",
    confirmed_annotation: Path | Mapping[str, Any] | None = None,
    annotation_version: int = 4,
    frozen_at: str | None = None,
    evidence_package: Path | None = None,
    run_dirs: Sequence[Path] | None = None,
    evidence_question_root: Path | None = None,
    evidence_stage: str = "pilot",
    expected_rule_version: str = EXPECTED_RULE_VERSION,
    source_profile: str = "pilot",
) -> dict[str, Any]:
    """核验输入、合并 T15 判例与 T16 复核、生成不可变冻结标注与质量报告。"""
    split = _normalize_split(split)
    annotation_version = int(annotation_version)
    if annotation_version < 1:
        raise ValueError("标注版本号必须大于 0")
    if not str(expected_rule_version).strip():
        raise ValueError("复核规则版本不能为空")
    profile = str(source_profile).strip().lower()
    if profile not in SOURCE_PROFILES:
        raise ValueError(
            f"未知标注冻结配置：{source_profile}；"
            f"可选 {sorted(SOURCE_PROFILES)}"
        )

    conflicts: list[dict[str, Any]] = []
    blocked: dict[str, Any] = {
        "missing_questions": [],
        "missing_pairs": [],
        "pending_pairs": [],
        "stale_pairs": [],
        "unresolved_pairs": [],
        "missing_ideal_positive_questions": [],
        "uncovered_required_facets_questions": [],
        "affected_configs": [],
    }

    pool, pool_path = _load_pool(Path(pool_root))
    pool_version = str(pool["pool_version"])
    pool_canonical_sha = _canonical_sha256(pool)
    pool_manifest = _load_pool_manifest(pool_path)
    allowed_source_pool_versions = {pool_version}
    derived_from_pool_version = str(
        pool_manifest.get("derived_from_pool_version", "")
    ).strip()
    if derived_from_pool_version:
        manifest_pool_version = str(
            pool_manifest.get("pool_version", "")
        ).strip()
        if manifest_pool_version and manifest_pool_version != pool_version:
            _add_conflict(
                conflicts,
                "pool_version_mismatch",
                "候选池清单的 pool_version 与候选池文件不一致",
                field="pool_version",
                expected=pool_version,
                actual=manifest_pool_version,
            )
        allowed_source_pool_versions.add(derived_from_pool_version)
    selected_questions = _selected_pool_questions(pool, split)
    if not selected_questions:
        raise ValueError(f"候选池中没有 {split} 划分题目")

    catalog = load_question_catalog(Path(question_root))
    chunks = load_chunks(Path(chunks_path))

    base_payload = _as_payload(base_annotation, "基础标注")
    assert base_payload is not None
    base_annotation_path = (
        Path(base_annotation)
        if isinstance(base_annotation, (str, os.PathLike))
        else None
    )
    base_version = _annotation_version(base_payload)
    base_pool_version = str(base_payload.get("pool_version", "")).strip()
    if base_pool_version not in allowed_source_pool_versions:
        _add_conflict(
            conflicts,
            "pool_version_mismatch",
            (
                f"基础标注 pool_version 与候选池不一致："
                f"期望 {sorted(allowed_source_pool_versions)}，"
                f"实际 {base_payload.get('pool_version')}"
            ),
            field="pool_version",
            expected=sorted(allowed_source_pool_versions),
            actual=base_payload.get("pool_version"),
        )
    base_pools, base_provenance = _normalize_annotation_parts(base_payload)

    confirmed_payload = _as_payload(confirmed_cases, "确认判例")
    confirmed_path = (
        Path(confirmed_cases)
        if isinstance(confirmed_cases, (str, os.PathLike))
        else None
    )
    expected_base_version = (
        int(confirmed_payload.get("base_annotation_version", base_version))
        if confirmed_payload is not None
        else base_version
    )
    if base_version != expected_base_version:
        _add_conflict(
            conflicts,
            "annotation_version",
            (
                f"基础标注版本不匹配：期望 v{expected_base_version}，"
                f"实际 v{base_version}"
            ),
            field="annotation_version",
            expected=expected_base_version,
            actual=base_version,
        )
    if confirmed_payload is not None:
        if confirmed_payload.get("pool_version") not in (
            None,
            *allowed_source_pool_versions,
        ):
            _add_conflict(
                conflicts,
                "pool_version_mismatch",
                "确认判例的 pool_version 与候选池不一致",
                field="pool_version",
                expected=sorted(allowed_source_pool_versions),
                actual=confirmed_payload.get("pool_version"),
            )

    # 校验候选池题目、块正文与题库快照。
    proposal_origin_keys: set[tuple[str, str]] = set()
    for question_id, question in sorted(selected_questions.items()):
        catalog_question = catalog.get(question_id)
        if catalog_question is None:
            _add_conflict(
                conflicts,
                "question_not_found",
                f"题库中找不到题目：{question_id}",
                question_id=question_id,
            )
        else:
            snapshot = question.get("question_snapshot")
            if not isinstance(snapshot, Mapping) or not _question_snapshot_matches(
                snapshot, catalog_question
            ):
                _add_conflict(
                    conflicts,
                    "question_mismatch",
                    f"候选池题目快照与题库不一致：{question_id}",
                    question_id=question_id,
                    expected=_question_core(catalog_question),
                    actual=copy.deepcopy(question.get("question_snapshot")),
                )
        pair_keys = set(question.get("pairs", {}))
        raw_pairs = question.get("pairs", {})
        for chunk_id, raw_pair in raw_pairs.items():
            if isinstance(raw_pair, Mapping) and _is_proposal_origin(raw_pair):
                proposal_origin_keys.add((question_id, str(chunk_id)))
        base_pairs = base_pools.get(question_id)
        all_proposal_origin = bool(raw_pairs) and all(
            isinstance(raw_pair, Mapping)
            and _is_proposal_origin(raw_pair)
            for raw_pair in raw_pairs.values()
        )
        if base_pairs is None:
            if not all_proposal_origin:
                _add_conflict(
                    conflicts,
                    "base_question_missing",
                    f"基础标注缺少题目：{question_id}",
                    question_id=question_id,
                )
        else:
            missing_base = sorted(
                chunk_id
                for chunk_id in pair_keys - set(base_pairs)
                if (question_id, str(chunk_id)) not in proposal_origin_keys
            )
            extra_base = sorted(set(base_pairs) - pair_keys)
            for chunk_id in missing_base:
                _add_conflict(
                    conflicts,
                    "base_pair_missing",
                    f"基础标注缺少题块对：{question_id}/{chunk_id}",
                    question_id=question_id,
                    chunk_id=chunk_id,
                )
            for chunk_id in extra_base:
                _add_conflict(
                    conflicts,
                    "base_pair_extra",
                    f"基础标注含候选池外题块对：{question_id}/{chunk_id}",
                    question_id=question_id,
                    chunk_id=chunk_id,
                )
        for chunk_id, pair in sorted(question.get("pairs", {}).items()):
            if not isinstance(pair, Mapping):
                _add_conflict(
                    conflicts,
                    "chunk_mismatch",
                    f"候选池题块元数据无效：{question_id}/{chunk_id}",
                    question_id=question_id,
                    chunk_id=chunk_id,
                )
                continue
            chunk = chunks.get(str(chunk_id))
            if chunk is None:
                _add_conflict(
                    conflicts,
                    "chunk_missing",
                    f"块库中找不到块：{chunk_id}",
                    question_id=question_id,
                    chunk_id=chunk_id,
                )
                continue
            pair_text = str(pair.get("text", ""))
            declared_text_sha = str(pair.get("text_sha256", "")).strip()
            actual_text_sha = text_sha256(pair_text) if pair_text else ""
            if not declared_text_sha:
                _add_conflict(
                    conflicts,
                    "chunk_mismatch",
                    f"候选池题块缺少 text_sha256：{question_id}/{chunk_id}",
                    question_id=question_id,
                    chunk_id=chunk_id,
                    field="text_sha256",
                    expected=actual_text_sha or None,
                    actual=None,
                )
            elif pair_text and declared_text_sha != actual_text_sha:
                _add_conflict(
                    conflicts,
                    "chunk_mismatch",
                    f"候选池块正文摘要不匹配：{question_id}/{chunk_id}",
                    question_id=question_id,
                    chunk_id=chunk_id,
                    field="text_sha256",
                    expected=actual_text_sha,
                    actual=declared_text_sha,
                )
            chunk_text = str(chunk.get("text", ""))
            declared_chunk_sha = str(chunk.get("text_sha256", "")).strip()
            actual_chunk_sha = text_sha256(chunk_text) if chunk_text else ""
            if (
                declared_chunk_sha
                and chunk_text
                and declared_chunk_sha != actual_chunk_sha
            ):
                _add_conflict(
                    conflicts,
                    "chunk_mismatch",
                    f"块库正文摘要不匹配：{question_id}/{chunk_id}",
                    question_id=question_id,
                    chunk_id=chunk_id,
                    field="text_sha256",
                    expected=actual_chunk_sha,
                    actual=declared_chunk_sha,
                )
            checked_fields = (
                ("text_sha256", pair.get("text_sha256"), chunk.get("text_sha256")),
                ("paper_id", pair.get("paper_id"), chunk.get("paper_id")),
                ("line_start", pair.get("line_start"), chunk.get("line_start")),
                ("line_end", pair.get("line_end"), chunk.get("line_end")),
            )
            for field, expected, actual in checked_fields:
                if expected is not None and expected != actual:
                    _add_conflict(
                        conflicts,
                        "chunk_mismatch",
                        f"候选池与块库不一致：{question_id}/{chunk_id} ({field})",
                        question_id=question_id,
                        chunk_id=chunk_id,
                        field=field,
                        expected=expected,
                        actual=actual,
                    )
            declared_pair_identity = str(
                pair.get("pair_identity_sha256", "")
            ).strip()
            if declared_pair_identity:
                try:
                    expected_pair_identity = pair_identity_sha256(
                        pair,
                        text_sha=declared_text_sha
                        or str(chunk.get("text_sha256", "")),
                    )
                except ValueError:
                    expected_pair_identity = None
                if (
                    expected_pair_identity is not None
                    and declared_pair_identity != expected_pair_identity
                ):
                    _add_conflict(
                        conflicts,
                        "chunk_mismatch",
                        f"候选池题块身份摘要不匹配：{question_id}/{chunk_id}",
                        question_id=question_id,
                        chunk_id=chunk_id,
                        field="pair_identity_sha256",
                        expected=expected_pair_identity,
                        actual=declared_pair_identity,
                    )
            if (
                "text" in pair
                and "text" in chunk
                and pair_text != chunk_text
            ):
                _add_conflict(
                    conflicts,
                    "chunk_mismatch",
                    f"候选池块正文与块库不一致：{question_id}/{chunk_id}",
                    question_id=question_id,
                    chunk_id=chunk_id,
                    field="text",
                )

    # 校验并收集 T15 已确认判例。
    confirmations: dict[tuple[str, str], dict[str, Any]] = {}
    ignored_confirmed_cases: list[dict[str, Any]] = []
    if confirmed_payload is not None:
        raw_cases = confirmed_payload.get("cases")
        if not isinstance(raw_cases, list) or not raw_cases:
            _add_conflict(
                conflicts,
                "confirmed_cases_invalid",
                "确认判例缺少非空 cases 数组",
            )
            raw_cases = []
        case_question_snapshots = (
            confirmed_payload.get("questions") or {}
        )
        for raw_case in raw_cases:
            if not isinstance(raw_case, Mapping):
                _add_conflict(
                    conflicts,
                    "confirmed_case_invalid",
                    "确认判例条目必须是 JSON 对象",
                )
                continue
            case = copy.deepcopy(dict(raw_case))
            question_id = str(case.get("question_id", "")).strip()
            chunk_id = str(case.get("chunk_id", "")).strip()
            case_id = str(case.get("case_id", "")).strip()
            if question_id not in selected_questions:
                ignored_confirmed_cases.append(
                    {
                        "case_id": case_id or None,
                        "question_id": question_id or None,
                        "reason": "其他划分或候选池外题目",
                    }
                )
                continue
            key = (question_id, chunk_id)
            if key in confirmations:
                _add_conflict(
                    conflicts,
                    "duplicate_confirmed_case",
                    f"确认判例重复指向同一题块对：{question_id}/{chunk_id}",
                    case_id=case_id or None,
                    question_id=question_id,
                    chunk_id=chunk_id,
                )
                continue
            required_fields = (
                "case_id",
                "question_id",
                "chunk_id",
                "chunk_text_sha256",
                "base_facets",
                "target_facets",
                "rationale",
                "source_quote",
            )
            missing_fields = [
                field for field in required_fields if field not in case
            ]
            if missing_fields:
                _add_conflict(
                    conflicts,
                    "confirmed_case_missing_fields",
                    f"确认判例 {case_id or key} 缺少字段：{', '.join(missing_fields)}",
                    case_id=case_id or None,
                    question_id=question_id,
                    chunk_id=chunk_id,
                )
                continue
            question = selected_questions[question_id]
            snapshot = question.get("question_snapshot") or {}
            required_facets = set(snapshot.get("facets") or {})
            catalog_question = catalog.get(question_id)
            case_snapshot = case_question_snapshots.get(question_id)
            if catalog_question is not None and isinstance(case_snapshot, Mapping):
                expected_fingerprint = question_fingerprint(catalog_question)
                if case_snapshot.get("fingerprint") not in (
                    None,
                    expected_fingerprint,
                ):
                    _add_conflict(
                        conflicts,
                        "confirmed_case_question_mismatch",
                        f"确认判例题目指纹与题库不一致：{question_id}",
                        question_id=question_id,
                        expected=expected_fingerprint,
                        actual=case_snapshot.get("fingerprint"),
                    )
            base_pair = base_pools.get(question_id, {}).get(chunk_id)
            if base_pair is None:
                _add_conflict(
                    conflicts,
                    "confirmed_case_pair_missing",
                    f"确认判例题块对不在基础标注中：{question_id}/{chunk_id}",
                    question_id=question_id,
                    chunk_id=chunk_id,
                )
                continue
            base_facets = _sorted_facets(case.get("base_facets"))
            target_facets = _sorted_facets(case.get("target_facets"))
            if base_facets != base_pair:
                _add_conflict(
                    conflicts,
                    "base_facets_mismatch",
                    (
                        f"确认判例的基础要点与基础标注不一致："
                        f"{question_id}/{chunk_id}"
                    ),
                    question_id=question_id,
                    chunk_id=chunk_id,
                    expected=base_facets,
                    actual=base_pair,
                )
            if not set(target_facets).issubset(required_facets):
                _add_conflict(
                    conflicts,
                    "invalid_target_facets",
                    f"确认判例目标要点超出题目必需要点：{target_facets}",
                    question_id=question_id,
                    chunk_id=chunk_id,
                    expected=sorted(required_facets),
                    actual=target_facets,
                )
            chunk = chunks.get(chunk_id)
            if chunk is not None:
                if (
                    case.get("chunk_text_sha256") is not None
                    and case.get("chunk_text_sha256") != chunk.get("text_sha256")
                ):
                    _add_conflict(
                        conflicts,
                        "confirmed_case_chunk_mismatch",
                        f"确认判例块正文摘要与块库不一致：{question_id}/{chunk_id}",
                        question_id=question_id,
                        chunk_id=chunk_id,
                        expected=case.get("chunk_text_sha256"),
                        actual=chunk.get("text_sha256"),
                    )
                if not _chunk_quote_in_text(
                    str(case.get("source_quote", "")), str(chunk.get("text", ""))
                ):
                    _add_conflict(
                        conflicts,
                        "confirmed_case_quote_missing",
                        f"确认判例引句不在块正文中：{question_id}/{chunk_id}",
                        question_id=question_id,
                        chunk_id=chunk_id,
                    )
            confirmations[key] = {
                "case": case,
                "base_facets": base_facets,
                "target_facets": target_facets,
            }

    # 校验可选的 T15 独立修订快照。
    confirmed_annotation_payload = _as_payload(
        confirmed_annotation, "T15 修订标注"
    )
    confirmed_annotation_path = (
        Path(confirmed_annotation)
        if isinstance(confirmed_annotation, (str, os.PathLike))
        else None
    )
    if confirmed_annotation_payload is not None:
        expected_revision_version = (
            int(
                confirmed_payload.get(
                    "revision_annotation_version",
                    expected_base_version + 1,
                )
            )
            if confirmed_payload is not None
            else expected_base_version + 1
        )
        revision_version = _annotation_version(
            confirmed_annotation_payload
        )
        if revision_version != expected_revision_version:
            _add_conflict(
                conflicts,
                "annotation_version",
                (
                    f"T15 修订标注版本不匹配：期望 v{expected_revision_version}，"
                    f"实际 v{revision_version}"
                ),
                field="annotation_version",
                expected=expected_revision_version,
                actual=revision_version,
            )
        if confirmed_annotation_payload.get("pool_version") not in (
            None,
            *allowed_source_pool_versions,
        ):
            _add_conflict(
                conflicts,
                "pool_version_mismatch",
                "T15 修订标注的 pool_version 与候选池不一致",
                field="pool_version",
                expected=sorted(allowed_source_pool_versions),
                actual=confirmed_annotation_payload.get("pool_version"),
            )
        expected_annotation: dict[str, Any] | None = None
        if confirmed_payload is None:
            _add_conflict(
                conflicts,
                "confirmed_annotation_build_failed",
                "提供 T15 修订标注时缺少确认判例，无法重建期望版本",
            )
        else:
            confirmed_cases_pool_version = str(
                confirmed_payload.get("pool_version")
                or base_pool_version
            ).strip()
            selected_confirmed_payload = copy.deepcopy(
                dict(confirmed_payload)
            )
            rebuild_pool_version = str(
                base_payload.get("pool_version") or ""
            ).strip()
            if (
                confirmed_cases_pool_version
                and rebuild_pool_version
                and confirmed_cases_pool_version != rebuild_pool_version
                and confirmed_cases_pool_version
                in allowed_source_pool_versions
                and rebuild_pool_version in allowed_source_pool_versions
            ):
                selected_confirmed_payload["pool_version"] = (
                    rebuild_pool_version
                )
            raw_confirmed_cases = selected_confirmed_payload.get("cases")
            selected_confirmed_cases: list[dict[str, Any]] = []
            if isinstance(raw_confirmed_cases, list):
                selected_confirmed_cases = [
                    copy.deepcopy(dict(case))
                    for case in raw_confirmed_cases
                    if isinstance(case, Mapping)
                    and str(case.get("question_id", "")).strip()
                    in selected_questions
                ]
                selected_confirmed_payload["cases"] = (
                    selected_confirmed_cases
                )
            raw_confirmed_questions = selected_confirmed_payload.get(
                "questions"
            )
            if isinstance(raw_confirmed_questions, Mapping):
                selected_confirmed_payload["questions"] = {
                    str(question_id): copy.deepcopy(dict(question_snapshot))
                    for question_id, question_snapshot in (
                        raw_confirmed_questions.items()
                    )
                    if str(question_id) in selected_questions
                    and isinstance(question_snapshot, Mapping)
                }
            if not selected_confirmed_cases:
                expected_annotation = copy.deepcopy(base_payload)
            else:
                rebuild_pool_version = str(
                    selected_confirmed_payload.get("pool_version")
                    or base_payload.get("pool_version")
                    or ""
                ).strip()
                rebuilt = build_revised_annotation(
                    selected_confirmed_payload,
                    base_annotation=base_payload,
                    question_root=Path(question_root),
                    chunks_path=Path(chunks_path),
                    pool_path=(
                        pool_path
                        if rebuild_pool_version == pool_version
                        else None
                    ),
                )
                if rebuilt.get("ok") and isinstance(
                    rebuilt.get("annotation"), Mapping
                ):
                    expected_annotation = copy.deepcopy(
                        dict(rebuilt["annotation"])
                    )
                else:
                    _add_conflict(
                        conflicts,
                        "confirmed_annotation_build_failed",
                        "无法由基础标注与确认判例重建 T15 修订标注",
                        nested_conflicts=copy.deepcopy(
                            list(rebuilt.get("conflicts") or [])
                        ),
                    )
        if expected_annotation is None:
            _add_conflict(
                conflicts,
                "confirmed_annotation_mismatch",
                "T15 修订标注无法与基础标注+确认判例的期望版本核对",
                expected_sha256=None,
                actual_sha256=_canonical_sha256(
                    confirmed_annotation_payload
                ),
            )
        else:
            expected_questions = expected_annotation.get("questions")
            actual_questions = confirmed_annotation_payload.get("questions")
            expected_selected = {
                question_id: (
                    copy.deepcopy(expected_questions.get(question_id))
                    if isinstance(expected_questions, Mapping)
                    else None
                )
                for question_id in sorted(selected_questions)
            }
            actual_selected = {
                question_id: (
                    copy.deepcopy(actual_questions.get(question_id))
                    if isinstance(actual_questions, Mapping)
                    else None
                )
                for question_id in sorted(selected_questions)
            }
            if _canonical_sha256(
                expected_selected
            ) != _canonical_sha256(actual_selected):
                differing_questions = sorted(
                    question_id
                    for question_id in selected_questions
                    if _canonical_sha256(
                        expected_selected.get(question_id)
                    )
                    != _canonical_sha256(
                        actual_selected.get(question_id)
                    )
                )
                _add_conflict(
                    conflicts,
                    "confirmed_annotation_mismatch",
                    "T15 修订标注与基础标注+当前划分确认判例的期望结果不一致",
                    question_ids=differing_questions,
                    expected_sha256=_canonical_sha256(
                        expected_selected
                    ),
                    actual_sha256=_canonical_sha256(
                        actual_selected
                    ),
                )

    # 读取并校验 T16 复核状态。
    review_split_dir = Path(review_root) / "splits" / split
    review_state_path = review_split_dir / "review_state.json"
    if not review_state_path.is_file():
        raise FileNotFoundError(f"T16 复核状态不存在：{review_state_path}")
    review_state = _read_json_object(review_state_path, "T16 复核状态")
    if review_state.get("split") != split:
        _add_conflict(
            conflicts,
            "review_split_mismatch",
            (
                f"T16 复核状态划分不匹配：期望 {split}，"
                f"实际 {review_state.get('split')}"
            ),
            field="split",
            expected=split,
            actual=review_state.get("split"),
        )
    if review_state.get("pool_version") != pool_version:
        _add_conflict(
            conflicts,
            "pool_version_mismatch",
            "T16 复核状态的 pool_version 与候选池不一致",
            field="pool_version",
            expected=pool_version,
            actual=review_state.get("pool_version"),
        )
    if review_state.get("source_pool_sha256") not in (
        None,
        pool_canonical_sha,
    ):
        _add_conflict(
            conflicts,
            "pool_hash_mismatch",
            "T16 复核状态的源候选池摘要与当前候选池不一致",
            field="source_pool_sha256",
            expected=pool_canonical_sha,
            actual=review_state.get("source_pool_sha256"),
        )
    if _review_source_annotation_present(review_state):
        state_annotation_pool_version = str(
            review_state.get("source_annotation_pool_version") or ""
        ).strip()
        if not state_annotation_pool_version:
            _add_conflict(
                conflicts,
                "source_annotation_pool_version_missing",
                "T16 复核状态缺少源标注的 pool_version",
                field="source_annotation_pool_version",
                expected=sorted(allowed_source_pool_versions),
                actual=None,
            )
        elif state_annotation_pool_version not in allowed_source_pool_versions:
            _add_conflict(
                conflicts,
                "source_annotation_pool_version_mismatch",
                "T16 复核状态记录的源标注 pool_version 不在允许的来源版本中",
                field="source_annotation_pool_version",
                expected=sorted(allowed_source_pool_versions),
                actual=state_annotation_pool_version,
            )
    if review_state.get("source_annotation_version") not in (
        None,
        base_version,
    ):
        _add_conflict(
            conflicts,
            "annotation_version",
            (
                f"T16 复核所依据的基础标注版本不匹配：期望 v{base_version}，"
                f"实际 v{review_state.get('source_annotation_version')}"
            ),
            field="annotation_version",
            expected=base_version,
            actual=review_state.get("source_annotation_version"),
        )
    if review_state.get("source_annotation_sha256") not in (
        None,
        _canonical_sha256(base_payload),
    ):
        _add_conflict(
            conflicts,
            "annotation_hash_mismatch",
            "T16 复核所依据的基础标注摘要与当前基础标注不一致",
            field="source_annotation_sha256",
            expected=_canonical_sha256(base_payload),
            actual=review_state.get("source_annotation_sha256"),
        )
    if review_state.get("rule_version") != expected_rule_version:
        _add_conflict(
            conflicts,
            "rule_version_mismatch",
            (
                f"T16 复核规则版本不匹配：期望 {expected_rule_version}，"
                f"实际 {review_state.get('rule_version')}"
            ),
            field="rule_version",
            expected=expected_rule_version,
            actual=review_state.get("rule_version"),
        )
    if review_state.get("human_review_claimed") is True:
        _add_conflict(
            conflicts,
            "human_review_claimed",
            "T16 复核状态声称人工复核，与当前 AI 流程记录不一致",
        )

    review_questions = review_state.get("questions")
    if not isinstance(review_questions, Mapping):
        raise ValueError("T16 复核状态缺少 questions")
    extra_review_questions = sorted(
        set(review_questions) - set(selected_questions)
    )
    for question_id in extra_review_questions:
        _add_conflict(
            conflicts,
            "review_extra_question",
            f"T16 复核状态含当前候选池外的题目：{question_id}",
            question_id=question_id,
        )

    review_version = review_state.get("review_version")
    try:
        review_version_number = int(review_version)
    except (TypeError, ValueError):
        review_version_number = None
    if review_version_number is None or review_version_number < 1:
        _add_conflict(
            conflicts,
            "review_snapshot_mismatch",
            "T16 复核状态缺少有效的 review_version",
            field="review_version",
            expected="正整数",
            actual=review_version,
        )
    else:
        snapshot_path = (
            review_split_dir
            / "versions"
            / f"review-v{review_version_number:04d}.json"
        )
        if not snapshot_path.is_file():
            _add_conflict(
                conflicts,
                "review_snapshot_missing",
                f"缺少当前复核版本的不可变快照：{snapshot_path}",
                field="review_version",
                expected=snapshot_path.as_posix(),
                actual=None,
            )
        else:
            snapshot = _read_json_object(
                snapshot_path, "T16 不可变复核快照"
            )
            expected_snapshot = build_review_snapshot(review_state)
            snapshot_matches, differing_fields, legacy_compatible = (
                _review_snapshot_differences(snapshot, expected_snapshot)
            )
            if not snapshot_matches:
                _add_conflict(
                    conflicts,
                    "review_snapshot_mismatch",
                    "T16 当前复核版本快照与复核状态投影不一致",
                    question_id=None,
                    chunk_id=None,
                    differing_fields=differing_fields,
                    expected_sha256=_canonical_sha256(expected_snapshot),
                    actual_sha256=_canonical_sha256(snapshot),
                    legacy_compatible=legacy_compatible,
                )

    reviews: dict[tuple[str, str], dict[str, Any]] = {}
    for question_id, pool_question in sorted(selected_questions.items()):
        review_question = review_questions.get(question_id)
        if not isinstance(review_question, Mapping):
            blocked["missing_questions"].append(
                {"question_id": question_id, "reason": "复核状态缺少题目"}
            )
            for chunk_id in sorted(pool_question.get("pairs", {})):
                blocked["missing_pairs"].append(
                    {
                        "question_id": question_id,
                        "chunk_id": chunk_id,
                        "reason": "复核状态缺少题目",
                    }
                )
            continue
        review_snapshot = review_question.get("question_snapshot")
        if isinstance(review_snapshot, Mapping):
            catalog_question = catalog.get(question_id)
            if (
                catalog_question is not None
                and not _question_snapshot_matches(
                    review_snapshot, catalog_question
                )
            ):
                _add_conflict(
                    conflicts,
                    "question_mismatch",
                    f"T16 复核题目快照与题库不一致：{question_id}",
                    question_id=question_id,
                    expected=_question_core(catalog_question),
                    actual=copy.deepcopy(review_snapshot),
                )
            expected_identity = _canonical_sha256(
                {"id": question_id, "snapshot": dict(review_snapshot)}
            )
            if review_question.get("question_identity_sha256") not in (
                None,
                expected_identity,
            ):
                _add_conflict(
                    conflicts,
                    "question_mismatch",
                    f"T16 复核题目身份摘要不一致：{question_id}",
                    question_id=question_id,
                    expected=expected_identity,
                    actual=review_question.get("question_identity_sha256"),
                )
        review_pairs = review_question.get("pairs")
        if not isinstance(review_pairs, Mapping):
            blocked["missing_questions"].append(
                {"question_id": question_id, "reason": "复核状态缺少 pairs"}
            )
            continue
        pool_pair_keys = set(pool_question.get("pairs", {}))
        extra_review_pairs = sorted(set(review_pairs) - pool_pair_keys)
        for chunk_id in extra_review_pairs:
            _add_conflict(
                conflicts,
                "review_extra_pair",
                f"T16 复核状态含当前候选池外题块对：{question_id}/{chunk_id}",
                question_id=question_id,
                chunk_id=chunk_id,
            )
        for chunk_id, pool_pair in sorted(
            pool_question.get("pairs", {}).items()
        ):
            key = (question_id, chunk_id)
            pair_state = review_pairs.get(chunk_id)
            if not isinstance(pair_state, Mapping):
                blocked["missing_pairs"].append(
                    {
                        "question_id": question_id,
                        "chunk_id": chunk_id,
                        "reason": "复核状态缺少题块对",
                    }
                )
                continue
            declared_text_sha = str(
                pair_state.get("text_sha256", "")
            ).strip()
            if not declared_text_sha:
                _add_conflict(
                    conflicts,
                    "chunk_mismatch",
                    f"T16 复核记录缺少块正文摘要：{question_id}/{chunk_id}",
                    question_id=question_id,
                    chunk_id=chunk_id,
                    field="text_sha256",
                    expected=pool_pair.get("text_sha256"),
                    actual=None,
                )
            elif declared_text_sha != str(
                pool_pair.get("text_sha256", "")
            ).strip():
                _add_conflict(
                    conflicts,
                    "chunk_mismatch",
                    f"T16 复核记录的块正文摘要与候选池不一致：{question_id}/{chunk_id}",
                    question_id=question_id,
                    chunk_id=chunk_id,
                    field="text_sha256",
                    expected=pool_pair.get("text_sha256"),
                    actual=declared_text_sha,
                )
            expected_pair_identity: str | None = None
            try:
                expected_pair_identity = pair_identity_sha256(
                    pool_pair,
                    text_sha=str(
                        pool_pair.get("text_sha256", "")
                    ).strip()
                    or None,
                )
            except ValueError:
                expected_pair_identity = None
            declared_pair_identity = str(
                pair_state.get("pair_identity_sha256", "")
            ).strip()
            if not declared_pair_identity:
                _add_conflict(
                    conflicts,
                    "chunk_mismatch",
                    f"T16 复核记录缺少题块身份摘要：{question_id}/{chunk_id}",
                    question_id=question_id,
                    chunk_id=chunk_id,
                    field="pair_identity_sha256",
                    expected=expected_pair_identity,
                    actual=None,
                )
            elif (
                expected_pair_identity is not None
                and declared_pair_identity != expected_pair_identity
            ):
                _add_conflict(
                    conflicts,
                    "chunk_mismatch",
                    f"T16 复核记录的题块身份摘要不一致：{question_id}/{chunk_id}",
                    question_id=question_id,
                    chunk_id=chunk_id,
                    field="pair_identity_sha256",
                    expected=expected_pair_identity,
                    actual=declared_pair_identity,
                )
            status = str(
                pair_state.get("review_status", "pending")
            ).strip()
            if status not in FINAL_REVIEW_STATUSES:
                bucket = {
                    "pending": blocked["pending_pairs"],
                    "stale": blocked["stale_pairs"],
                    "unresolved": blocked["unresolved_pairs"],
                }.get(status)
                if bucket is None:
                    _add_conflict(
                        conflicts,
                        "review_status_invalid",
                        f"未知复核状态：{question_id}/{chunk_id} = {status}",
                        question_id=question_id,
                        chunk_id=chunk_id,
                        actual=status,
                    )
                else:
                    bucket.append(
                        {
                            "question_id": question_id,
                            "chunk_id": chunk_id,
                            "status": status,
                            "reason": BLOCKING_REVIEW_STATUSES.get(
                                status, status
                            ),
                        }
                    )
                continue
            review = pair_state.get("review")
            if not isinstance(review, Mapping):
                _add_conflict(
                    conflicts,
                    "review_missing",
                    f"复核状态标记为已完成但缺少 review：{question_id}/{chunk_id}",
                    question_id=question_id,
                    chunk_id=chunk_id,
                )
                continue
            facets = _sorted_facets(review.get("facets"))
            required_facets = set(
                (pool_question.get("question_snapshot") or {}).get("facets")
                or {}
            )
            if not set(facets).issubset(required_facets):
                _add_conflict(
                    conflicts,
                    "invalid_facets",
                    f"复核要点超出题目必需要点：{question_id}/{chunk_id}",
                    question_id=question_id,
                    chunk_id=chunk_id,
                    expected=sorted(required_facets),
                    actual=facets,
                )
            if status == "supported" and not facets:
                _add_conflict(
                    conflicts,
                    "review_facets_inconsistent",
                    f"支持项没有要点：{question_id}/{chunk_id}",
                    question_id=question_id,
                    chunk_id=chunk_id,
                )
            if status == "reviewed_no_support" and facets:
                _add_conflict(
                    conflicts,
                    "review_facets_inconsistent",
                    f"无支持项却包含要点：{question_id}/{chunk_id}",
                    question_id=question_id,
                    chunk_id=chunk_id,
                    actual=facets,
                )
            rationale = str(review.get("rationale", "")).strip()
            if not rationale:
                _add_conflict(
                    conflicts,
                    "review_rationale_missing",
                    f"复核记录缺少理由：{question_id}/{chunk_id}",
                    question_id=question_id,
                    chunk_id=chunk_id,
                )
            if review.get("human_review_claimed") is True:
                _add_conflict(
                    conflicts,
                    "human_review_claimed",
                    f"AI 复核记录声称人工复核：{question_id}/{chunk_id}",
                    question_id=question_id,
                    chunk_id=chunk_id,
                )
            pool_pair = pool_question["pairs"][chunk_id]
            try:
                normalize_quotes(
                    review,
                    text=str(pool_pair.get("text", "")),
                    supported_facets=facets,
                    all_facets=required_facets,
                    strict_supported=status == "supported",
                )
            except ValueError as error:
                detail = str(error)
                kind = (
                    "review_quote_missing"
                    if "不可见" in detail
                    else "review_quote_invalid"
                )
                _add_conflict(
                    conflicts,
                    kind,
                    (
                        f"复核短引校验失败：{question_id}/{chunk_id}"
                        f"（{detail}）"
                    ),
                    question_id=question_id,
                    chunk_id=chunk_id,
                    detail=detail,
                )
            reviews[key] = {
                "status": status,
                "facets": facets,
                "review": copy.deepcopy(dict(review)),
                "pair_state": pair_state,
            }

    # 校验可选的 T16 决策导出与等价证据提案。
    decisions_path = review_split_dir / "decisions.json"
    duplicate_decision_pairs = 0
    actual_human_reviewed_pairs = 0
    if decisions_path.is_file():
        decisions_payload = _read_json_object(decisions_path, "T16 复核决策")
        if decisions_payload.get("human_review_claimed") is True:
            _add_conflict(
                conflicts,
                "human_review_claimed",
                "T16 决策文件声称人工复核，与当前 AI 流程记录不一致",
            )
        actual_human_reviewed_pairs = int(
            decisions_payload.get("actual_human_reviewed_pairs", 0) or 0
        )
        expected_decisions_payload = build_decisions_payload(review_state)
        for field in (
            "schema_version",
            "rule_version",
            "split",
            "review_version",
            "pool_version",
            "source_annotation_version",
        ):
            if decisions_payload.get(field) != expected_decisions_payload.get(
                field
            ):
                _add_conflict(
                    conflicts,
                    "review_decision_metadata_mismatch",
                    f"T16 决策文件的 {field} 与复核状态不一致",
                    field=field,
                    expected=expected_decisions_payload.get(field),
                    actual=decisions_payload.get(field),
                )
        if _canonical_sha256(
            decisions_payload.get("counts")
        ) != _canonical_sha256(expected_decisions_payload.get("counts")):
            _add_conflict(
                conflicts,
                "review_decision_metadata_mismatch",
                "T16 决策文件的 counts 与复核状态投影不一致",
                field="counts",
                expected=expected_decisions_payload.get("counts"),
                actual=decisions_payload.get("counts"),
            )
        expected_rows = {
            (
                str(row.get("question_id", "")).strip(),
                str(row.get("chunk_id", "")).strip(),
            ): row
            for row in expected_decisions_payload.get("decisions", [])
        }
        raw_decisions = decisions_payload.get("decisions")
        if not isinstance(raw_decisions, list):
            _add_conflict(
                conflicts,
                "review_decisions_invalid",
                "T16 决策文件的 decisions 必须是数组",
                field="decisions",
                expected="array",
                actual=type(raw_decisions).__name__,
            )
            raw_decisions = []
        seen_decision_pairs: dict[tuple[str, str], dict[str, Any]] = {}
        for index, entry in enumerate(raw_decisions):
            if not isinstance(entry, Mapping):
                _add_conflict(
                    conflicts,
                    "review_decision_invalid",
                    f"T16 决策文件第 {index} 项必须是 JSON 对象",
                    index=index,
                )
                continue
            key = (
                str(entry.get("question_id", "")).strip(),
                str(entry.get("chunk_id", "")).strip(),
            )
            if key in seen_decision_pairs:
                if _canonical_sha256(
                    seen_decision_pairs[key]
                ) == _canonical_sha256(entry):
                    duplicate_decision_pairs += 1
                    continue
                _add_conflict(
                    conflicts,
                    "duplicate_review_decision",
                    (
                        "T16 决策文件重复记录同一题块对且内容不一致："
                        f"{key[0]}/{key[1]}"
                    ),
                    question_id=key[0],
                    chunk_id=key[1],
                )
                continue
            seen_decision_pairs[key] = copy.deepcopy(dict(entry))
            expected_row = expected_rows.get(key)
            if expected_row is None:
                _add_conflict(
                    conflicts,
                    "review_decision_unknown_pair",
                    f"T16 决策文件含复核状态之外的题块对：{key[0]}/{key[1]}",
                    question_id=key[0],
                    chunk_id=key[1],
                )
                continue
            missing_fields = sorted(
                set(expected_row) - set(entry)
            )
            extra_fields = sorted(set(entry) - set(expected_row))
            if missing_fields:
                _add_conflict(
                    conflicts,
                    "review_decision_missing_fields",
                    (
                        "T16 决策条目缺少字段："
                        f"{key[0]}/{key[1]}（{', '.join(missing_fields)}）"
                    ),
                    question_id=key[0],
                    chunk_id=key[1],
                    fields=missing_fields,
                )
            if extra_fields:
                _add_conflict(
                    conflicts,
                    "review_decision_extra_fields",
                    (
                        "T16 决策条目含未知字段："
                        f"{key[0]}/{key[1]}（{', '.join(extra_fields)}）"
                    ),
                    question_id=key[0],
                    chunk_id=key[1],
                    fields=extra_fields,
                )
            differing_fields = sorted(
                field
                for field in set(expected_row) & set(entry)
                if entry.get(field) != expected_row.get(field)
            )
            if differing_fields:
                _add_conflict(
                    conflicts,
                    "review_decision_mismatch",
                    (
                        "T16 决策条目与复核状态投影不一致："
                        f"{key[0]}/{key[1]}（{', '.join(differing_fields)}）"
                    ),
                    question_id=key[0],
                    chunk_id=key[1],
                    fields=differing_fields,
                    expected={
                        field: copy.deepcopy(expected_row.get(field))
                        for field in differing_fields
                    },
                    actual={
                        field: copy.deepcopy(entry.get(field))
                        for field in differing_fields
                    },
                )
        for key in sorted(set(expected_rows) - set(seen_decision_pairs)):
            _add_conflict(
                conflicts,
                "review_decision_missing_pair",
                f"T16 决策文件缺少题块对：{key[0]}/{key[1]}",
                question_id=key[0],
                chunk_id=key[1],
            )

    proposals_path = review_split_dir / "equivalent_evidence_proposals.json"
    proposals_payload = (
        _read_json_object(proposals_path, "等价证据提案")
        if proposals_path.is_file()
        else None
    )
    proposal_map: dict[tuple[str, str], dict[str, Any]] = {}
    ignored_proposals: list[dict[str, Any]] = []
    ignored_proposal_keys: set[tuple[str, str]] = set()
    duplicate_proposal_pairs = 0
    proposals_new_candidates = 0
    if proposals_payload is not None:
        raw_ignored = proposals_payload.get("ignored_proposals", [])
        if not isinstance(raw_ignored, list):
            _add_conflict(
                conflicts,
                "proposal_invalid",
                "等价证据提案的 ignored_proposals 必须是数组",
            )
            raw_ignored = []
        for raw_ignored_item in raw_ignored:
            if not isinstance(raw_ignored_item, Mapping):
                _add_conflict(
                    conflicts,
                    "proposal_invalid",
                    "ignored_proposals 条目必须是 JSON 对象",
                )
                continue
            ignored_item = copy.deepcopy(dict(raw_ignored_item))
            ignored_question_id = str(
                ignored_item.get("question_id", "")
            ).strip()
            ignored_chunk_id = str(
                ignored_item.get("chunk_id", "")
            ).strip()
            ignored_key = (ignored_question_id, ignored_chunk_id)
            if ignored_key not in ignored_proposal_keys:
                ignored_proposals.append(ignored_item)
                ignored_proposal_keys.add(ignored_key)

        raw_proposals = proposals_payload.get("proposals", [])
        if not isinstance(raw_proposals, list):
            _add_conflict(
                conflicts,
                "proposal_invalid",
                "等价证据提案的 proposals 必须是数组",
            )
            raw_proposals = []
        for raw_proposal in raw_proposals:
            if not isinstance(raw_proposal, Mapping):
                _add_conflict(
                    conflicts,
                    "proposal_invalid",
                    "等价证据提案条目必须是 JSON 对象",
                )
                continue
            proposal = copy.deepcopy(dict(raw_proposal))
            question_id = str(proposal.get("question_id", "")).strip()
            chunk_id = str(proposal.get("chunk_id", "")).strip()
            key = (question_id, chunk_id)
            if question_id not in selected_questions:
                if key not in ignored_proposal_keys:
                    ignored_proposals.append(
                        {
                            "question_id": question_id or None,
                            "chunk_id": chunk_id or None,
                            "reason": "other_split_or_outside_pool",
                            "proposal": copy.deepcopy(proposal),
                        }
                    )
                    ignored_proposal_keys.add(key)
                continue
            if key in proposal_map:
                if _canonical_sha256(proposal_map[key]) == _canonical_sha256(
                    proposal
                ):
                    duplicate_proposal_pairs += 1
                    continue
                _add_conflict(
                    conflicts,
                    "duplicate_proposal",
                    f"等价证据提案重复且内容不一致：{question_id}/{chunk_id}",
                    question_id=question_id,
                    chunk_id=chunk_id,
                )
                continue
            pool_pair = (
                selected_questions[question_id]
                .get("pairs", {})
                .get(chunk_id)
            )
            if pool_pair is None:
                proposals_new_candidates += 1
                _add_conflict(
                    conflicts,
                    "proposal_pair_not_in_pool",
                    f"等价证据提案不在当前候选池：{question_id}/{chunk_id}",
                    question_id=question_id,
                    chunk_id=chunk_id,
                )
                continue
            quote = str(proposal.get("quote", ""))
            if quote and not _chunk_quote_in_text(
                quote, str(pool_pair.get("text", ""))
            ):
                _add_conflict(
                    conflicts,
                    "proposal_quote_missing",
                    f"等价证据提案短引不在块正文中：{question_id}/{chunk_id}",
                    question_id=question_id,
                    chunk_id=chunk_id,
                )
            proposal_map[key] = proposal

    legacy_audit_path = review_split_dir / "legacy_audit.json"
    legacy_audit = (
        _read_json_object(legacy_audit_path, "旧记录审计")
        if legacy_audit_path.is_file()
        else None
    )
    confirmed_diff_path = review_split_dir / "confirmed_case_differences.json"
    confirmed_differences = (
        _read_json_object(confirmed_diff_path, "确认判例差异")
        if confirmed_diff_path.is_file()
        else None
    )

    # 合并：按题号和块 ID 去重，T15 已确认判例优先。
    merged_questions: dict[str, dict[str, Any]] = {}
    pending_by_question: dict[str, list[str]] = {}
    conflicts_t15_t16: list[dict[str, Any]] = []
    summary_counts: dict[str, Any] = {
        "question_count": 0,
        "total_pairs": 0,
        "unique_pairs": 0,
        "duplicate_pairs": duplicate_decision_pairs
        + duplicate_proposal_pairs,
        "duplicate_decision_pairs": duplicate_decision_pairs,
        "duplicate_proposal_pairs": duplicate_proposal_pairs,
        "positive_pairs": 0,
        "empty_pairs": 0,
        "ai_item_reviewed_pairs": 0,
        "ai_supported_pairs": 0,
        "ai_no_support_pairs": 0,
        "ai_changed_from_v2_pairs": 0,
        "ai_changes_empty_to_support": 0,
        "ai_changes_support_to_empty": 0,
        "ai_changes_support_changed": 0,
        "ai_adjudication_pairs": 0,
        "ai_conflict_pairs": 0,
        "new_ai_review_pairs": 0,
        "reused_legacy_pairs": 0,
        "findings_total": 0,
        "legacy_screen_accepted_pairs": 0,
        "legacy_adjudicated_pairs": 0,
        "legacy_reusable_pairs": 0,
        "reused_screen_pairs": 0,
        "user_confirmed_case_pairs": 0,
        "user_confirmed_case_matches_t16": 0,
        "user_confirmed_case_conflicts_t16": 0,
        "confirmed_case_ignored_other_split": 0,
        "equivalent_evidence_proposals": 0,
        "equivalent_evidence_confirmed_matches": 0,
        "equivalent_evidence_new_proposals": 0,
        "proposals_already_in_pool": 0,
        "proposals_new_candidates": proposals_new_candidates,
        "ignored_proposals": len(ignored_proposals),
        "new_pool_version_required": proposals_new_candidates > 0,
        "new_index_required": proposals_new_candidates > 0,
        "independent_human_blind_review_pairs": 0,
        "human_spot_check_pairs": 0,
        "human_ai_agreement": None,
        "human_ai_agreement_status": "无样本",
        "missing_questions": 0,
        "missing_pairs": 0,
        "pending_pairs": 0,
        "stale_pairs": 0,
        "unresolved_pairs": 0,
        "missing_ideal_positive_questions": 0,
        "uncovered_required_facets_questions": 0,
        "completed_review_coverage": 0.0,
    }
    question_rows: dict[str, dict[str, Any]] = {}

    for question_id, pool_question in sorted(selected_questions.items()):
        snapshot = pool_question.get("question_snapshot") or {}
        required_facets = set(snapshot.get("facets") or {})
        reviewed_pool: dict[str, list[str]] = {}
        reviewed_provenance: dict[str, dict[str, Any]] = {}
        pending_ids: list[str] = []
        question_row = {
            "total_pairs": 0,
            "supported_pairs": 0,
            "empty_pairs": 0,
            "confirmed_case_pairs": 0,
            "ai_changed_from_v2_pairs": 0,
            "proposal_pairs": 0,
        }
        covered_facets: set[str] = set()
        positive_count = 0
        for chunk_id, pool_pair in sorted(
            pool_question.get("pairs", {}).items()
        ):
            key = (question_id, chunk_id)
            question_row["total_pairs"] += 1
            summary_counts["total_pairs"] += 1
            base_question_pairs = base_pools.get(question_id)
            base_pair_present = (
                isinstance(base_question_pairs, Mapping)
                and chunk_id in base_question_pairs
            )
            if base_pair_present:
                base_facets: list[str] | None = list(
                    base_question_pairs[chunk_id]
                )
            elif key in proposal_origin_keys:
                base_facets = None
            else:
                base_facets = []
            base_meta = (base_provenance.get(question_id) or {}).get(
                chunk_id, {}
            )
            base_final = base_meta.get("final") if isinstance(
                base_meta.get("final"), Mapping
            ) else {}
            review_entry = reviews.get(key)
            confirmation = confirmations.get(key)
            proposal = proposal_map.get(key)

            if review_entry is not None:
                t16_facets = review_entry["facets"]
                if base_facets is not None and t16_facets != base_facets:
                    question_row["ai_changed_from_v2_pairs"] += 1
                    summary_counts["ai_changed_from_v2_pairs"] += 1
                    if not base_facets and t16_facets:
                        summary_counts["ai_changes_empty_to_support"] += 1
                    elif base_facets and not t16_facets:
                        summary_counts["ai_changes_support_to_empty"] += 1
                    else:
                        summary_counts["ai_changes_support_changed"] += 1
                summary_counts[
                    "ai_supported_pairs"
                    if review_entry["status"] == "supported"
                    else "ai_no_support_pairs"
                ] += 1
                summary_counts["ai_item_reviewed_pairs"] += 1
            if confirmation is not None:
                question_row["confirmed_case_pairs"] += 1
                summary_counts["user_confirmed_case_pairs"] += 1
                if review_entry is not None:
                    if review_entry["facets"] == confirmation["target_facets"]:
                        summary_counts["user_confirmed_case_matches_t16"] += 1
                    else:
                        summary_counts["user_confirmed_case_conflicts_t16"] += 1
                        conflict = {
                            "kind": "confirmed_case_t16_conflict",
                            "message": (
                                "T15 已确认判例与 T16 复核结论不同，"
                                "按规则优先保留 T15 确认判例"
                            ),
                            "question_id": question_id,
                            "chunk_id": chunk_id,
                            "case_id": confirmation["case"].get("case_id"),
                            "t15_facets": confirmation["target_facets"],
                            "t16_facets": review_entry["facets"],
                            "final_facets": confirmation["target_facets"],
                            "resolution": "keep_t15_confirmed_case",
                            "rationale": (
                                "T15 判例来自用户共同校准确认；"
                                "T16 复核作为 AI 判断保留在回查链中。"
                            ),
                        }
                        conflicts_t15_t16.append(conflict)
            if proposal is not None:
                question_row["proposal_pairs"] += 1
                summary_counts["equivalent_evidence_proposals"] += 1
                if (
                    confirmation is not None
                    and _sorted_facets(proposal.get("proposed_facets"))
                    == confirmation["target_facets"]
                ):
                    summary_counts["equivalent_evidence_confirmed_matches"] += 1
                else:
                    summary_counts["equivalent_evidence_new_proposals"] += 1

            if review_entry is None:
                # 缺失、待审、过期或待判：不写入最终已审池，留待补审续跑。
                pending_ids.append(chunk_id)
                continue

            if confirmation is not None:
                final_facets = confirmation["target_facets"]
                final_source = "user_confirmed_case"
                final_rationale = str(
                    confirmation["case"].get("rationale", "")
                )
                final_reviewer = "user_confirmed_case"
            else:
                final_facets = review_entry["facets"]
                final_source = "ai_evidence_review"
                final_rationale = str(
                    review_entry["review"].get("rationale", "")
                )
                final_reviewer = str(
                    review_entry["review"].get("reviewer_id", "")
                )
            reviewed_pool[chunk_id] = final_facets
            if final_facets:
                positive_count += 1
                question_row["supported_pairs"] += 1
                summary_counts["positive_pairs"] += 1
                covered_facets.update(final_facets)
            else:
                question_row["empty_pairs"] += 1
                summary_counts["empty_pairs"] += 1
            if review_entry["review"].get("adjudication"):
                summary_counts["ai_adjudication_pairs"] += 1
            if review_entry["review"].get("conflict"):
                summary_counts["ai_conflict_pairs"] += 1
            summary_counts["findings_total"] += len(
                review_entry["review"].get("findings") or []
            )
            if review_entry["review"].get("review_source") == "reused_legacy":
                summary_counts["reused_legacy_pairs"] += 1
            else:
                summary_counts["new_ai_review_pairs"] += 1

            adjudication: dict[str, Any] | None = None
            if review_entry["review"].get("adjudication"):
                adjudication = copy.deepcopy(
                    review_entry["review"]["adjudication"]
                )
            elif confirmation is not None and (
                review_entry["facets"] != confirmation["target_facets"]
            ):
                adjudication = {
                    "type": "t15_t16_conflict",
                    "resolution": "keep_t15_confirmed_case",
                    "rationale": (
                        "优先保留 T15 用户已确认判例，T16 结论保留供回查。"
                    ),
                }

            reviewed_provenance[chunk_id] = {
                "initial_screen": {
                    "v2_facets": base_facets,
                    "v2_source": base_final.get("source")
                    or base_meta.get("final_source"),
                    "v2_rationale": base_final.get("rationale"),
                },
                "ai_review": {
                    "status": review_entry["status"],
                    "facets": review_entry["facets"],
                    "quotes": copy.deepcopy(
                        review_entry["review"].get("quotes") or []
                    ),
                    "rationale": review_entry["review"].get("rationale"),
                    "checks": copy.deepcopy(
                        review_entry["review"].get("checks") or {}
                    ),
                    "findings": copy.deepcopy(
                        review_entry["review"].get("findings") or []
                    ),
                    "review_source": review_entry["review"].get(
                        "review_source"
                    ),
                    "review_item_id": review_entry["pair_state"].get(
                        "review_item_id"
                    ),
                    "reviewer_id": review_entry["review"].get("reviewer_id"),
                    "model": review_entry["review"].get("model"),
                    "prompt_version": review_entry["review"].get(
                        "prompt_version"
                    ),
                    "rule_version": review_entry["review"].get(
                        "rule_version"
                    ),
                    "reviewed_at": review_entry["review"].get("reviewed_at"),
                    "text_sha256": review_entry["review"].get("text_sha256"),
                    "blind_review": copy.deepcopy(
                        review_entry["review"].get("blind_review")
                    ),
                    "conflict": copy.deepcopy(
                        review_entry["review"].get("conflict")
                    ),
                },
                "adjudication": adjudication,
                "confirmed_case": (
                    copy.deepcopy(confirmation["case"])
                    if confirmation is not None
                    else None
                ),
                "equivalent_evidence_proposal": (
                    copy.deepcopy(proposal)
                    if proposal is not None
                    else None
                ),
                "final": {
                    "facets": final_facets,
                    "source": final_source,
                    "rationale": final_rationale,
                    "reviewer_id": final_reviewer,
                    "rule_version": review_entry["review"].get(
                        "rule_version"
                    ),
                    "review_item_id": review_entry["pair_state"].get(
                        "review_item_id"
                    ),
                    "confirmed_case_id": (
                        confirmation["case"].get("case_id")
                        if confirmation is not None
                        else None
                    ),
                    "human_review_claimed": False,
                    "independent_human_blind_review": False,
                },
                "human_review_claimed": False,
                "independent_human_blind_review": False,
            }

        if not pending_ids and positive_count == 0:
            blocked["missing_ideal_positive_questions"].append(
                {
                    "question_id": question_id,
                    "reason": "没有覆盖任何必需要点的正例",
                }
            )
        if not pending_ids and not required_facets.issubset(covered_facets):
            blocked["uncovered_required_facets_questions"].append(
                {
                    "question_id": question_id,
                    "missing_facets": sorted(required_facets - covered_facets),
                }
            )
        pending_by_question[question_id] = sorted(pending_ids)
        question_rows[question_id] = question_row
        merged_questions[question_id] = {
            "reviewed_pool": reviewed_pool,
            "reviewed_provenance": reviewed_provenance,
            "pending": sorted(pending_ids),
            "disputed": [],
        }

    # 缺失、待审、过期、待判均进入 blocked，复用评分器定位受影响配置。
    for bucket_name in ("missing_pairs", "pending_pairs", "stale_pairs", "unresolved_pairs"):
        for item in blocked[bucket_name]:
            blocked["affected_configs"].append(
                {
                    "question_id": item["question_id"],
                    "chunk_id": item.get("chunk_id"),
                    "status": item.get("status", bucket_name),
                    "configs": [],
                }
            )

    if blocked["missing_pairs"] or blocked["pending_pairs"] or blocked[
        "stale_pairs"
    ] or blocked["unresolved_pairs"]:
        # 先用部分标注重放排名，列出真正受影响的配置。
        resolved_runs = _resolve_evidence_runs(
            evidence_package=evidence_package,
            run_dirs=run_dirs,
            question_root=evidence_question_root,
        )
        if resolved_runs is not None:
            runs, runs_question_root, _ = resolved_runs
            provisional = {
                "schema_version": SCHEMA_VERSION,
                "annotation_version": annotation_version,
                "pool_version": pool_version,
                "questions": copy.deepcopy(merged_questions),
            }
            try:
                provisional_report = build_retrieval_report(
                    runs,
                    question_root=runs_question_root,
                    annotations=provisional,
                    stage=evidence_stage,
                )
            except Exception:
                provisional_report = None
            if provisional_report is not None:
                _attach_affected_configs(
                    blocked, provisional_report
                )

    # 统计人工与旧记录分项。
    legacy_summary = (
        copy.deepcopy(legacy_audit.get("summary") or {})
        if legacy_audit is not None
        else {}
    )
    summary_counts["legacy_screen_accepted_pairs"] = int(
        legacy_summary.get("legacy_screen_accepted", 0)
    )
    summary_counts["legacy_adjudicated_pairs"] = int(
        legacy_summary.get("legacy_adjudicated", 0)
    )
    summary_counts["legacy_reusable_pairs"] = int(
        legacy_summary.get("reusable", 0)
    )
    state_human_pairs = int(
        review_state.get("actual_human_reviewed_pairs", 0) or 0
    )
    if (
        state_human_pairs
        and actual_human_reviewed_pairs
        and state_human_pairs != actual_human_reviewed_pairs
    ):
        _add_conflict(
            conflicts,
            "human_review_count_mismatch",
            "复核状态与决策文件记录的人工复核数量不一致",
            expected=state_human_pairs,
            actual=actual_human_reviewed_pairs,
        )
    summary_counts["independent_human_blind_review_pairs"] = max(
        state_human_pairs, actual_human_reviewed_pairs
    )
    if summary_counts["independent_human_blind_review_pairs"] != 0:
        _add_conflict(
            conflicts,
            "human_review_count_mismatch",
            "当前流程未进行独立人工盲审，但复核状态记录了人工复核数量",
            expected=0,
            actual=summary_counts["independent_human_blind_review_pairs"],
        )
    summary_counts["human_spot_check_pairs"] = 0
    summary_counts["human_ai_agreement"] = None
    summary_counts["human_ai_agreement_status"] = "无样本"

    summary_counts["unique_pairs"] = len(
        {
            (question_id, chunk_id)
            for question_id, question in merged_questions.items()
            for chunk_id in question["reviewed_pool"]
        }
    )
    summary_counts["missing_questions"] = len(blocked["missing_questions"])
    summary_counts["missing_pairs"] = len(blocked["missing_pairs"])
    summary_counts["pending_pairs"] = len(blocked["pending_pairs"])
    summary_counts["stale_pairs"] = len(blocked["stale_pairs"])
    summary_counts["unresolved_pairs"] = len(blocked["unresolved_pairs"])
    summary_counts["missing_ideal_positive_questions"] = len(
        blocked["missing_ideal_positive_questions"]
    )
    summary_counts["uncovered_required_facets_questions"] = len(
        blocked["uncovered_required_facets_questions"]
    )
    summary_counts["completed_review_coverage"] = (
        round(
            summary_counts["ai_item_reviewed_pairs"]
            / summary_counts["total_pairs"],
            6,
        )
        if summary_counts["total_pairs"]
        else 0.0
    )
    summary_counts["proposals_already_in_pool"] = len(proposal_map)
    summary_counts["question_count"] = len(selected_questions)
    summary_counts["confirmed_case_ignored_other_split"] = len(
        ignored_confirmed_cases
    )

    all_conflicts = conflicts + conflicts_t15_t16
    has_blocking = bool(
        blocked["missing_pairs"]
        or blocked["pending_pairs"]
        or blocked["stale_pairs"]
        or blocked["unresolved_pairs"]
        or blocked["missing_ideal_positive_questions"]
        or blocked["uncovered_required_facets_questions"]
    )
    # 仅 T15/T16 冲突按规则已裁决时仍可冻结；其余输入冲突阻断冻结。
    unresolved_conflicts = list(conflicts)
    if unresolved_conflicts:
        status = "conflict"
        ok = False
    elif has_blocking:
        status = "blocked"
        ok = False
    else:
        status = "frozen"
        ok = True

    resolved_frozen_at = (
        str(frozen_at).strip()
        if frozen_at is not None and str(frozen_at).strip()
        else str(review_state.get("updated_at") or "")
    )
    if not resolved_frozen_at:
        resolved_frozen_at = "unknown"

    source_versions = _source_fingerprints(
        pool=pool,
        pool_path=pool_path,
        base_annotation=base_payload,
        base_annotation_path=base_annotation_path,
        confirmed_cases=confirmed_payload,
        confirmed_cases_path=confirmed_path,
        confirmed_annotation=confirmed_annotation_payload,
        confirmed_annotation_path=confirmed_annotation_path,
        review_state=review_state,
        review_state_path=review_state_path,
        chunks=chunks,
        chunks_path=Path(chunks_path),
        proposals=proposals_payload,
        proposals_path=proposals_path,
    )
    summary = dict(summary_counts)
    old_versions_preserved = _old_versions_preserved(
        review_split_dir=review_split_dir,
        review_version=review_version,
        annotation_version=annotation_version,
        base_annotation_path=base_annotation_path,
        base_version=base_version,
        confirmed_annotation_path=confirmed_annotation_path,
        confirmed_version=(
            _annotation_version(confirmed_annotation_payload)
            if confirmed_annotation_payload is not None
            else None
        ),
    )
    annotation_core = {
        "schema_version": SCHEMA_VERSION,
        "annotation_version": annotation_version,
        "status": status,
        "pool_version": pool_version,
        "created_sequence": int(
            review_state.get("sequence", 0)
        )
        + 1,
        "reason": (
            (
                "合并题库初始证据基线与全量 AI 逐项复核，"
                "按题号和块 ID 去重；旧版本保持不变。"
            )
            if profile == "formal"
            else (
                "合并 T15 用户已确认判例与 T16 全量 AI 逐项复核，"
                "按题号和块 ID 去重；确认判例优先，旧版本保持不变。"
            )
        ),
        "questions": merged_questions,
        "ai_agent_labeling": {
            "pool_version": pool_version,
            "reviewer_id": review_state.get("reviewer_id"),
            "model": review_state.get("model"),
            "policy": (
                "用户选择由 AI 逐项复核与争议裁决；"
                "独立人工盲审与随机抽查不作为发布条件。"
            ),
            "labeled_at": resolved_frozen_at,
            "decision": "ai_label_without_human_review",
            "scope": "all_pairs_in_pool",
            "total_pairs": summary["total_pairs"],
            "reviewed_pairs": summary["ai_item_reviewed_pairs"],
            "screen_accepted_pairs": 0,
            "reused_screen_pairs": 0,
            "positive_pairs": summary["positive_pairs"],
            "empty_pairs": summary["empty_pairs"],
            "human_review_claim": False,
            "independent_human_blind_review_count": 0,
            "human_spot_check_pairs": 0,
            "human_ai_agreement": None,
            "user_confirmed_correction_pairs": summary[
                "user_confirmed_case_pairs"
            ],
            "note": (
                "分项记录 AI 逐项复核、沿用初筛、确认判例与独立人工量；"
                "人工抽查为 0 时人机一致率记为无样本。"
            ),
        },
        "label_freeze": {
            "freeze_version": 1,
            "status": status,
            "split": split,
            "annotation_version": annotation_version,
            "frozen_at": resolved_frozen_at,
            "rule_version": expected_rule_version,
            "source": source_versions,
            "counts": summary,
            "conflicts": all_conflicts,
            "ignored_confirmed_cases": ignored_confirmed_cases,
            "ignored_proposals": copy.deepcopy(ignored_proposals),
        },
    }
    if profile == "formal":
        annotation_core["label_freeze"]["source_profile"] = profile
    annotation_core["label_freeze"]["freeze_id"] = _canonical_sha256(
        {
            "freeze_version": 1,
            "annotation_version": annotation_version,
            "pool_version": pool_version,
            "source": {
                "pool_canonical_sha256": source_versions[
                    "pool_canonical_sha256"
                ],
                "base_annotation_canonical_sha256": source_versions[
                    "base_annotation_canonical_sha256"
                ],
                "confirmed_cases_sha256": source_versions[
                    "confirmed_cases_sha256"
                ],
                "confirmed_annotation_sha256": source_versions[
                    "confirmed_annotation_sha256"
                ],
                "review_state_canonical_sha256": source_versions[
                    "review_state_canonical_sha256"
                ],
                "proposals_sha256": source_versions["proposals_sha256"],
            },
            "questions": merged_questions,
            "ai_agent_labeling": annotation_core["ai_agent_labeling"],
            "conflicts": all_conflicts,
        }
    )

    if profile == "formal":
        acceptance = {
            "policy": (
                "用户选定的 AI 判定流程：AI 负责逐项复核与争议裁决；"
                "独立人工盲审与随机抽查不作为发布条件。"
            ),
            "ai_acceptance": "accepted" if ok else "blocked",
            "pilot_freeze_accepted": False,
            "formal_annotation_freeze_accepted": ok,
            "accepted_for": (
                ["formal_annotation_freeze", "formal_fixed_ranking_rescore"]
                if ok
                else []
            ),
            "annotation_scope": split,
            "formal_selection_ready": False,
            "formal_selection_reason": (
                _FORMAL_VAL_SELECTION_REASON
                if split == "val"
                else _FORMAL_DEV_SELECTION_REASON
            ),
            "user_confirmed_case_pairs": summary[
                "user_confirmed_case_pairs"
            ],
            "ai_item_reviewed_pairs": summary["ai_item_reviewed_pairs"],
            "reused_legacy_screen_pairs": summary[
                "legacy_reusable_pairs"
            ],
            "independent_human_blind_review_pairs": 0,
            "human_spot_check_pairs": 0,
            "human_ai_agreement": None,
            "human_ai_agreement_status": "无样本",
            "human_review_required_for_release": False,
            "human_spot_check_required_for_release": False,
        }
        limitations = [
            "本冻结只覆盖当前正式划分的已复核题块对，不代表独立人工盲审真值。",
            "判断仅依据块内可见正文；截断内容不跨块补全。",
            "人工抽查与独立人工盲审均为 0，人机一致率记为无样本。",
            (
                _FORMAL_VAL_FOURTH_LIMITATION
                if split == "val"
                else _FORMAL_DEV_FOURTH_LIMITATION
            ),
        ]
    else:
        acceptance = {
            "policy": (
                "用户选定的 AI 判定流程：AI 负责逐项复核与争议裁决；"
                "独立人工盲审与随机抽查不作为发布条件。"
            ),
            "ai_acceptance": "accepted" if ok else "blocked",
            "pilot_freeze_accepted": ok,
            "accepted_for": (
                ["pilot_annotation_freeze", "pilot_fixed_ranking_rescore"]
                if ok
                else []
            ),
            "formal_selection_ready": False,
            "formal_selection_reason": (
                "本冻结只覆盖试验划分；正式选型需在完整开发集独立建池、复核并冻结，"
                "且需 T11 实验卡批准。"
            ),
            "user_confirmed_case_pairs": summary[
                "user_confirmed_case_pairs"
            ],
            "ai_item_reviewed_pairs": summary["ai_item_reviewed_pairs"],
            "reused_legacy_screen_pairs": summary[
                "legacy_reusable_pairs"
            ],
            "independent_human_blind_review_pairs": 0,
            "human_spot_check_pairs": 0,
            "human_ai_agreement": None,
            "human_ai_agreement_status": "无样本",
            "human_review_required_for_release": False,
            "human_spot_check_required_for_release": False,
        }
        limitations = [
            "本冻结只覆盖当前划分的已复核题块对，不代表独立人工盲审真值。",
            "判断仅依据块内可见正文；截断内容不跨块补全。",
            "人工抽查与独立人工盲审均为 0，人机一致率记为无样本。",
            "试验池验收与后续正式开发集、验证集运行解耦；正式运行须各自建池并重新冻结。",
        ]
    quality_report = {
        "schema_version": SCHEMA_VERSION,
        "report_version": FREEZE_REPORT_VERSION,
        "freeze_id": annotation_core["label_freeze"]["freeze_id"],
        "annotation_sha256": _canonical_sha256(annotation_core),
        "status": status,
        "ok": ok,
        "split": split,
        "annotation_version": annotation_version,
        "frozen_at": resolved_frozen_at,
        "source_versions": source_versions,
        "summary": summary,
        "acceptance": acceptance,
        "question_breakdown": question_rows,
        "conflicts": all_conflicts,
        "unresolved_conflicts": unresolved_conflicts,
        "resolved_conflicts": conflicts_t15_t16,
        "blocked": blocked,
        "legacy_audit_summary": legacy_summary,
        "confirmed_case_differences": confirmed_differences,
        "ignored_proposals": copy.deepcopy(ignored_proposals),
        "limitations": limitations,
        "trace": {
            "rankings_replayed": False,
            "metric_cache_used": False,
            "old_versions_preserved": old_versions_preserved,
        },
    }
    if profile == "formal":
        quality_report["source_profile"] = profile
    return {
        "ok": ok,
        "status": status,
        "annotation": annotation_core,
        "quality_report": quality_report,
        "conflicts": unresolved_conflicts,
        "resolved_conflicts": conflicts_t15_t16,
        "blocked": blocked,
    }


def build_pool_baseline_annotation(
    pool_root: Path,
    *,
    split: str = "dev",
    annotation_version: int = 1,
    output_root: Path | None = None,
    question_root: Path | None = None,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """由候选池初始证据映射生成正式流程的基础标注快照。

    该快照只记录候选池的 initial_facets，供逐项 AI 复核作为基础版本；
    它不代表 AI 逐项复核、用户确认判例或独立人工盲审。
    """
    split = _normalize_split(split)
    annotation_version = int(annotation_version)
    if annotation_version < 1:
        raise ValueError("基础标注版本号必须大于 0")
    pool, pool_path = _load_pool(Path(pool_root))
    selected = _selected_pool_questions(pool, split)
    if not selected:
        raise ValueError(f"候选池中没有 {split} 划分题目")
    catalog = (
        load_question_catalog(Path(question_root))
        if question_root is not None
        else None
    )
    questions: dict[str, dict[str, Any]] = {}
    pair_count = 0
    positive_pairs = 0
    for question_id, question in sorted(selected.items()):
        snapshot = question.get("question_snapshot")
        required_facets = set(
            (snapshot or {}).get("facets") or {}
        )
        if catalog is not None:
            catalog_question = catalog.get(question_id)
            if catalog_question is None:
                raise ValueError(
                    f"题库中找不到题目：{question_id}"
                )
            if not isinstance(snapshot, Mapping) or not _question_snapshot_matches(
                snapshot, catalog_question
            ):
                raise ValueError(
                    f"候选池题目快照与题库不一致：{question_id}"
                )
        reviewed_pool: dict[str, list[str]] = {}
        reviewed_provenance: dict[str, dict[str, Any]] = {}
        for chunk_id, pair in sorted(
            (question.get("pairs") or {}).items()
        ):
            if not isinstance(pair, Mapping):
                raise ValueError(
                    f"候选池题块元数据无效：{question_id}/{chunk_id}"
                )
            facets = _sorted_facets(pair.get("initial_facets"))
            if not set(facets).issubset(required_facets):
                raise ValueError(
                    f"初始证据要点超出题目必需要点："
                    f"{question_id}/{chunk_id}"
                )
            reviewed_pool[str(chunk_id)] = facets
            if facets:
                positive_pairs += 1
            reviewed_provenance[str(chunk_id)] = {
                "initial_screen": {
                    "facets": copy.deepcopy(facets),
                    "source": "pool_initial_evidence_mapping",
                    "initial_positive": bool(
                        pair.get("initial_positive", bool(facets))
                    ),
                    "initial_facets": copy.deepcopy(facets),
                },
                "final": {
                    "facets": copy.deepcopy(facets),
                    "source": "pool_initial_evidence_mapping",
                    "rationale": (
                        "由候选池初始证据映射生成；仅作为 AI 逐项复核的基础版本，"
                        "不是人工或 AI 逐项复核结论。"
                    ),
                    "reviewer_id": "system-pool-initial-baseline",
                    "human_review_claimed": False,
                    "independent_human_blind_review": False,
                },
                "human_review_claimed": False,
                "independent_human_blind_review": False,
            }
            pair_count += 1
        questions[question_id] = {
            "reviewed_pool": reviewed_pool,
            "reviewed_provenance": reviewed_provenance,
            "pending": [],
            "disputed": [],
        }
    timestamp = (
        str(generated_at).strip()
        if generated_at is not None and str(generated_at).strip()
        else datetime.now(timezone.utc).isoformat()
    )
    payload = {
        "schema_version": SCHEMA_VERSION,
        "annotation_version": annotation_version,
        "version": annotation_version,
        "pool_version": pool["pool_version"],
        "split": split,
        "source_profile": "formal_initial_baseline",
        "source_pool_path": _relative_path(pool_path),
        "source_pool_canonical_sha256": _canonical_sha256(pool),
        "source_pool_file_sha256": _file_sha256(pool_path),
        "generated_at": timestamp,
        "description": (
            "由候选池 initial_facets 生成的初始证据映射基线；"
            "不是 AI 逐项复核或人工盲审结论。"
        ),
        "questions": questions,
    }
    target_root = (
        Path(output_root) if output_root is not None else Path(pool_root)
    )
    annotation_path = (
        target_root
        / "annotations"
        / f"review-v{annotation_version:04d}.json"
    )
    current_path = target_root / "current_annotations.json"
    for path in (annotation_path, current_path):
        allowed, _ = _immutable_json(path, payload)
        if not allowed:
            raise ValueError(
                f"基础标注目标已存在且内容不同：{path}"
            )
    _atomic_write_bytes(annotation_path, _json_bytes(payload))
    _atomic_write_bytes(current_path, _json_bytes(payload))
    return {
        "ok": True,
        "annotation_version": annotation_version,
        "pool_version": pool["pool_version"],
        "split": split,
        "question_count": len(questions),
        "pair_count": pair_count,
        "positive_pairs": positive_pairs,
        "non_positive_pairs": pair_count - positive_pairs,
        "annotation_path": str(annotation_path),
        "current_path": str(current_path),
        "source_pool_canonical_sha256": _canonical_sha256(pool),
    }


def _resolve_evidence_runs(
    *,
    evidence_package: Path | None,
    run_dirs: Sequence[Path] | None,
    question_root: Path | None,
) -> tuple[list[Path], Path, dict[str, Any] | None] | None:
    if evidence_package is not None:
        package_dir = Path(evidence_package)
        manifest_path = package_dir / "manifest.json"
        if not manifest_path.is_file():
            return None
        manifest = _read_json_object(manifest_path, "证据包清单")
        raw_runs = manifest.get("runs") or []
        runs = [
            package_dir / "runs" / "retrieval" / str(item["run_id"])
            for item in raw_runs
            if isinstance(item, Mapping) and item.get("run_id")
        ]
        if not runs:
            return None
        return runs, package_dir / "questions", manifest
    if run_dirs and question_root is not None:
        runs = [Path(item) for item in run_dirs]
        if runs:
            return runs, Path(question_root), None
    return None


def _attach_affected_configs(
    blocked: dict[str, Any], report: Mapping[str, Any]
) -> None:
    by_question: dict[str, list[dict[str, Any]]] = {}
    for record in report.get("question_results", []):
        status = record.get("scoring_status")
        pending_ids = list(record.get("pending_ids") or [])
        if status not in {
            "pending_review",
            "missing_ideal_positives",
            "run_failed",
        } and not pending_ids:
            continue
        config = record.get("config") or {}
        row = {
            "run_id": config.get("run_id"),
            "protocol": config.get("protocol"),
            "method": config.get("method"),
            "config_label": _config_label(
                config.get("protocol"), config.get("method")
            ),
            "scoring_status": status,
            "pending_chunk_ids": pending_ids,
        }
        by_question.setdefault(str(record.get("question_id")), []).append(
            row
        )
    for entry in blocked["affected_configs"]:
        rows = by_question.get(entry["question_id"], [])
        chunk_id = entry.get("chunk_id")
        if chunk_id:
            entry["configs"] = [
                row
                for row in rows
                if chunk_id in (row.get("pending_chunk_ids") or [])
            ]
        else:
            entry["configs"] = rows
    blocked["affected_configs_by_question"] = by_question


def _config_label(protocol: Any, method: Any) -> str:
    method_text = METHOD_LABELS.get(str(method), str(method))
    return f"{protocol} {method_text}"


def _immutable_text(path: Path, text: str) -> tuple[bool, str]:
    """返回 (是否可写, 状态)：已一致则幂等，不同则拒绝覆盖。"""
    path = Path(path)
    if not path.exists():
        return True, "write"
    existing = path.read_text(encoding="utf-8")
    if existing == text:
        return True, "unchanged"
    return False, "conflict"


def _immutable_json(path: Path, payload: Any) -> tuple[bool, str]:
    path = Path(path)
    if not path.exists():
        return True, "write"
    existing = _read_json_object(path, "不可变文件")
    if _canonical_sha256(existing) == _canonical_sha256(payload):
        return True, "unchanged"
    return False, "conflict"


def write_frozen_artifacts(
    result: Mapping[str, Any],
    *,
    output_root: Path,
) -> dict[str, Any]:
    """写出不可变标注、质量报告与清单；冲突时保留已有文件。"""
    output_root = Path(output_root)
    quality_report = copy.deepcopy(dict(result["quality_report"]))
    status_path = output_root / "freeze-status.json"

    if not result.get("ok"):
        blocked_path = output_root / "blocked-report.json"
        _atomic_write_bytes(blocked_path, _json_bytes(quality_report))
        existing_status: dict[str, Any] = {}
        if status_path.is_file():
            try:
                existing_status = _read_json_object(
                    status_path, "冻结状态"
                )
            except ValueError:
                existing_status = {}
        if existing_status.get("status") != "frozen":
            _atomic_write_bytes(
                status_path,
                _json_bytes(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "status": quality_report.get("status"),
                        "ok": False,
                        "freeze_id": quality_report.get("freeze_id"),
                        "conflicts": len(
                            quality_report.get("conflicts") or []
                        ),
                        "blocked": {
                            key: len(value)
                            for key, value in (
                                quality_report.get("blocked") or {}
                            ).items()
                            if isinstance(value, list)
                        },
                        "blocked_report_path": str(blocked_path),
                    }
                ),
            )
        return {
            "ok": False,
            "status": quality_report.get("status"),
            "written": True,
            "freeze_id": quality_report.get("freeze_id"),
            "blocked_report_path": str(blocked_path),
            "status_path": (
                str(status_path)
                if existing_status.get("status") != "frozen"
                else None
            ),
            "conflicts": copy.deepcopy(
                list(quality_report.get("conflicts") or [])
            ),
        }

    annotation = result["annotation"]
    version = int(
        annotation.get("annotation_version", quality_report["annotation_version"])
    )
    annotation_path = (
        output_root / "annotations" / f"review-v{version:04d}.json"
    )
    report_path = output_root / "quality-report.json"
    markdown_path = output_root / "quality-report.md"
    manifest_path = output_root / "manifest.json"

    annotation_text = (
        json.dumps(annotation, ensure_ascii=False, indent=2) + "\n"
    )
    report_text = (
        json.dumps(quality_report, ensure_ascii=False, indent=2) + "\n"
    )
    markdown_text = render_freeze_markdown(quality_report)
    file_texts = {
        "annotations": (annotation_path, annotation_text, "annotation"),
        "quality_report": (report_path, report_text, "quality_report"),
        "quality_markdown": (markdown_path, markdown_text, "quality_markdown"),
    }
    conflicts: list[dict[str, Any]] = []
    states: dict[str, str] = {}
    for key, (path, text, _) in file_texts.items():
        allowed, state = _immutable_text(path, text)
        states[key] = state
        if not allowed:
            conflicts.append(
                {
                    "kind": "immutable_conflict",
                    "message": f"不可变文件已存在且内容不同：{path}",
                    "path": str(path),
                    "expected": "与当前输入重算结果一致",
                    "actual": "已有文件内容不同",
                }
            )
    if not conflicts:
        files = []
        for key, (path, text, role) in file_texts.items():
            encoded = _text_bytes(text)
            files.append(
                {
                    "path": path.relative_to(output_root).as_posix(),
                    "role": role,
                    "bytes": len(encoded),
                    "sha256": normalized_text_sha256(text),
                }
            )
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "report_version": FREEZE_REPORT_VERSION,
            "freeze_id": quality_report["freeze_id"],
            "annotation_version": version,
            "pool_version": annotation.get("pool_version"),
            "source_versions": quality_report["source_versions"],
            "files": files,
        }
        if quality_report.get("source_profile") == "formal":
            manifest["source_profile"] = "formal"
        allowed, state = _immutable_json(manifest_path, manifest)
        if not allowed:
            conflicts.append(
                {
                    "kind": "immutable_conflict",
                    "message": f"不可变清单已存在且内容不同：{manifest_path}",
                    "path": str(manifest_path),
                }
            )
        else:
            states["manifest"] = state
    if conflicts:
        return {
            "ok": False,
            "status": "conflict",
            "written": False,
            "freeze_id": quality_report.get("freeze_id"),
            "annotation_path": str(annotation_path),
            "quality_report_path": str(report_path),
            "manifest_path": str(manifest_path),
            "conflicts": conflicts,
        }

    written = False
    for key, (path, text, _) in file_texts.items():
        if states[key] == "write":
            _atomic_write_bytes(path, _text_bytes(text))
            written = True
    if states.get("manifest") == "write":
        _atomic_write_bytes(manifest_path, _json_bytes(manifest))
        written = True
    _atomic_write_bytes(
        status_path,
        _json_bytes(
            {
                "schema_version": SCHEMA_VERSION,
                "status": "frozen",
                "ok": True,
                "freeze_id": quality_report["freeze_id"],
                "annotation_version": version,
                "frozen_at": quality_report.get("frozen_at"),
                "annotation_path": str(annotation_path),
                "quality_report_path": str(report_path),
                "quality_markdown_path": str(markdown_path),
                "manifest_path": str(manifest_path),
            }
        ),
    )
    return {
        "ok": True,
        "status": "frozen",
        "written": written,
        "freeze_id": quality_report["freeze_id"],
        "annotation_path": str(annotation_path),
        "quality_report_path": str(report_path),
        "quality_markdown_path": str(markdown_path),
        "manifest_path": str(manifest_path),
        "status_path": str(status_path),
        "conflicts": [],
    }


def render_freeze_markdown(report: Mapping[str, Any]) -> str:
    summary = report["summary"]
    acceptance = report["acceptance"]
    profile = str(report.get("source_profile", "pilot"))
    accepted_label = (
        "正式标注冻结验收" if profile == "formal" else "试验冻结验收"
    )
    accepted_value = (
        acceptance.get("formal_annotation_freeze_accepted", False)
        if profile == "formal"
        else acceptance.get("pilot_freeze_accepted", False)
    )
    change_from_base_label = (
        "AI 相对初始证据基线改判"
        if profile == "formal"
        else "AI 相对 v2 改判"
    )
    legacy_screen_label = (
        "旧初筛记录"
        if profile == "formal"
        else "任一旧初筛记录（v2 存档）"
    )
    lines = [
        "# 标注冻结质量报告",
        "",
        f"- 状态：`{report['status']}`",
        f"- 划分：`{report['split']}`",
    ]
    if profile == "formal":
        lines.append(f"- 来源配置：`{profile}`")
    lines.extend([
        f"- 冻结 ID：`{report['freeze_id']}`",
        f"- 标注版本：v{report['annotation_version']}",
        f"- 候选池版本：`{report['source_versions']['pool_version']}`",
        f"- 规则版本：`{report['source_versions']['review_rule_version']}`",
        f"- 冻结时间：`{report['frozen_at']}`",
        "",
        "## 分项统计",
        "",
        "| 指标 | 数量 |",
        "|---|---:|",
        f"| 当前分母题块对 | {summary['total_pairs']} |",
        f"| 去重后已审题块对 | {summary['unique_pairs']} |",
        f"| 最终支持 | {summary['positive_pairs']} |",
        f"| 最终空集 | {summary['empty_pairs']} |",
        f"| AI 逐项复核 | {summary['ai_item_reviewed_pairs']} |",
        f"| 其中 AI 支持 / 无支持 | {summary['ai_supported_pairs']} / {summary['ai_no_support_pairs']} |",
        f"| {change_from_base_label} | {summary['ai_changed_from_v2_pairs']} |",
        f"| {legacy_screen_label} | {summary['legacy_screen_accepted_pairs']} |",
        f"| 本次沿用旧逐项/初筛 | {summary['reused_legacy_pairs']} |",
        f"| 用户已确认判例 | {summary['user_confirmed_case_pairs']} |",
        f"| 确认判例与 T16 一致 | {summary['user_confirmed_case_matches_t16']} |",
        f"| 独立人工盲审 | {summary['independent_human_blind_review_pairs']} |",
        f"| 人工抽查 | {summary['human_spot_check_pairs']} |",
        f"| 人机一致率 | {summary['human_ai_agreement_status']} |",
        f"| 等价证据提案 | {summary['equivalent_evidence_proposals']} |",
        f"| 待审 / 过期 / 待判 / 缺失 | {summary['pending_pairs']} / {summary['stale_pairs']} / {summary['unresolved_pairs']} / {summary['missing_pairs']} |",
        f"| 缺失理想正例题目 | {summary['missing_ideal_positive_questions']} |",
        "",
        "## 验收状态",
        "",
        f"- 验收策略：{acceptance['policy']}",
        f"- AI 验收：`{acceptance['ai_acceptance']}`",
        f"- {accepted_label}：`{accepted_value}`",
        f"- 正式选型可用：`{acceptance['formal_selection_ready']}`（{acceptance['formal_selection_reason']}）",
        f"- 独立人工盲审 {acceptance['independent_human_blind_review_pairs']} 项，人工抽查 {acceptance['human_spot_check_pairs']} 项，人机一致率：{acceptance['human_ai_agreement_status']}。",
        "",
        "## 冲突与限制",
        "",
    ])
    if report.get("conflicts"):
        for conflict in report["conflicts"]:
            lines.append(
                f"- `{conflict.get('kind')}`：{conflict.get('message')}"
            )
    else:
        lines.append("- 无未决冲突。")
    for limitation in report.get("limitations", []):
        lines.append(f"- {limitation}")
    lines.append("")
    return "\n".join(lines)


def read_frozen_timestamp(output_root: Path) -> str | None:
    """读取已冻结产物中的冻结时间，供 verify 按同一时间戳重建比较。"""
    output_root = Path(output_root)
    status_path = output_root / "freeze-status.json"
    if status_path.is_file():
        status = _read_json_object(status_path, "冻结状态")
        frozen_at = status.get("frozen_at")
        if isinstance(frozen_at, str) and frozen_at.strip():
            return frozen_at
    report_path = output_root / "quality-report.json"
    if report_path.is_file():
        report = _read_json_object(report_path, "冻结质量报告")
        frozen_at = report.get("frozen_at")
        if isinstance(frozen_at, str) and frozen_at.strip():
            return frozen_at
    manifest_path = output_root / "manifest.json"
    if manifest_path.is_file():
        manifest = _read_json_object(manifest_path, "冻结清单")
        frozen_at = manifest.get("frozen_at")
        if isinstance(frozen_at, str) and frozen_at.strip():
            return frozen_at
        raw_files = manifest.get("files") or []
        for entry in raw_files if isinstance(raw_files, list) else []:
            if not isinstance(entry, Mapping):
                continue
            if entry.get("role") == "annotation" or str(
                entry.get("path", "")
            ).startswith("annotations/"):
                path = output_root / str(entry.get("path"))
                if path.is_file():
                    annotation = _read_json_object(path, "冻结标注")
                    frozen_at = (
                        annotation.get("label_freeze") or {}
                    ).get("frozen_at")
                    if isinstance(frozen_at, str) and frozen_at.strip():
                        return frozen_at
    return None


def _formal_val_legacy_report(
    report: Mapping[str, Any],
) -> dict[str, Any] | None:
    if (
        report.get("source_profile") != "formal"
        or report.get("split") != "val"
    ):
        return None
    acceptance = report.get("acceptance")
    limitations = report.get("limitations")
    if (
        not isinstance(acceptance, Mapping)
        or acceptance.get("formal_selection_reason")
        != _FORMAL_VAL_SELECTION_REASON
        or not isinstance(limitations, list)
        or len(limitations) != 4
        or limitations[3] != _FORMAL_VAL_FOURTH_LIMITATION
    ):
        return None
    legacy = copy.deepcopy(dict(report))
    legacy["acceptance"]["formal_selection_reason"] = (
        _FORMAL_VAL_LEGACY_SELECTION_REASON
    )
    legacy["limitations"][3] = _FORMAL_VAL_LEGACY_FOURTH_LIMITATION
    return legacy


def verify_frozen_artifacts(
    result: Mapping[str, Any],
    *,
    output_root: Path,
    allow_legacy_split_wording: bool = False,
) -> dict[str, Any]:
    """核对不可变冻结产物、清单摘要与当前输入重建结果。"""
    output_root = Path(output_root)
    checks: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []

    def add_check(
        name: str,
        ok: bool,
        explanation: str,
        *,
        expected: Any = None,
        actual: Any = None,
    ) -> None:
        checks.append(
            {
                "name": name,
                "ok": bool(ok),
                "explanation": explanation,
                "expected": expected,
                "actual": actual,
            }
        )
        if not ok:
            conflicts.append(
                {
                    "kind": "verify_failed",
                    "check": name,
                    "message": explanation,
                    "expected": expected,
                    "actual": actual,
                }
            )

    manifest_path = output_root / "manifest.json"
    report_path = output_root / "quality-report.json"
    markdown_path = output_root / "quality-report.md"
    quality_report = result.get("quality_report") or {}
    annotation = result.get("annotation") or {}
    version = int(
        annotation.get(
            "annotation_version",
            quality_report.get("annotation_version", 0),
        )
        or 0
    )
    annotation_path = (
        output_root / "annotations" / f"review-v{version:04d}.json"
    )
    for path in (manifest_path, report_path, markdown_path, annotation_path):
        add_check(
            f"exists:{path.relative_to(output_root).as_posix()}",
            path.is_file(),
            f"冻结产物存在：{path}",
            expected=True,
            actual=path.is_file(),
        )
    if conflicts:
        return {
            "ok": False,
            "checks": checks,
            "conflicts": conflicts,
            "freeze_id": quality_report.get("freeze_id"),
        }

    manifest = _read_json_object(manifest_path, "冻结清单")
    expected_manifest_entries = {
        "annotation": (
            annotation_path.relative_to(output_root).as_posix(),
            annotation_path,
        ),
        "quality_report": (
            report_path.relative_to(output_root).as_posix(),
            report_path,
        ),
        "quality_markdown": (
            markdown_path.relative_to(output_root).as_posix(),
            markdown_path,
        ),
    }
    raw_manifest_files = manifest.get("files")
    manifest_files_valid = isinstance(raw_manifest_files, list) and all(
        isinstance(entry, Mapping) for entry in raw_manifest_files
    )
    add_check(
        "manifest_files_list",
        isinstance(raw_manifest_files, list),
        "冻结清单的 files 必须是数组",
        expected="array",
        actual=type(raw_manifest_files).__name__,
    )
    add_check(
        "manifest_files_objects",
        manifest_files_valid,
        "冻结清单的每个文件条目都必须是 JSON 对象",
        expected=True,
        actual=manifest_files_valid,
    )
    manifest_entries = (
        [entry for entry in raw_manifest_files if isinstance(entry, Mapping)]
        if isinstance(raw_manifest_files, list)
        else []
    )
    manifest_paths = [
        str(entry.get("path", "")).strip() for entry in manifest_entries
    ]
    manifest_roles = [
        str(entry.get("role", "")).strip() for entry in manifest_entries
    ]
    duplicate_manifest_paths = sorted(
        {path for path in manifest_paths if path and manifest_paths.count(path) > 1}
    )
    empty_manifest_paths = sum(1 for path in manifest_paths if not path)
    add_check(
        "manifest_unique_paths",
        not duplicate_manifest_paths and not empty_manifest_paths,
        "冻结清单文件路径无空值且无重复",
        expected={"duplicates": [], "empty_count": 0},
        actual={
            "duplicates": duplicate_manifest_paths,
            "empty_count": empty_manifest_paths,
        },
    )
    expected_paths = {
        relative_name
        for relative_name, _ in expected_manifest_entries.values()
    }
    expected_roles = set(expected_manifest_entries)
    add_check(
        "manifest_roles_exact",
        set(manifest_roles) == expected_roles
        and len(manifest_roles) == len(expected_roles),
        "冻结清单精确包含 annotation、quality_report、quality_markdown 三个角色",
        expected=sorted(expected_roles),
        actual=sorted(manifest_roles),
    )
    add_check(
        "manifest_paths_exact",
        set(manifest_paths) == expected_paths
        and len(manifest_paths) == len(expected_paths),
        "冻结清单精确覆盖三个产物路径",
        expected=sorted(expected_paths),
        actual=sorted(manifest_paths),
    )
    role_path_mismatches: list[dict[str, Any]] = []
    for role, (expected_relative, _) in sorted(
        expected_manifest_entries.items()
    ):
        matching = [
            entry
            for entry in manifest_entries
            if str(entry.get("role", "")).strip() == role
        ]
        if (
            len(matching) != 1
            or str(matching[0].get("path", "")).strip()
            != expected_relative
        ):
            role_path_mismatches.append(
                {
                    "role": role,
                    "expected_path": expected_relative,
                    "actual_paths": [
                        str(entry.get("path", "")) for entry in matching
                    ],
                }
            )
    add_check(
        "manifest_role_paths_exact",
        not role_path_mismatches,
        "冻结清单的角色与路径一一对应",
        expected={
            role: relative_name
            for role, (relative_name, _) in expected_manifest_entries.items()
        },
        actual=role_path_mismatches,
    )
    manifest_by_path = {
        str(entry.get("path", "")).strip(): entry
        for entry in manifest_entries
    }
    for _, (relative_name, path) in sorted(
        expected_manifest_entries.items(),
        key=lambda item: item[1][0],
    ):
        entry = manifest_by_path.get(relative_name)
        actual_bytes = (
            len(normalized_file_bytes(path)) if path.is_file() else None
        )
        actual_sha = (
            _file_sha256(path) if path.is_file() else None
        )
        entry_bytes = entry.get("bytes") if entry is not None else None
        entry_sha = entry.get("sha256") if entry is not None else None
        add_check(
            f"manifest_bytes:{relative_name}",
            entry is not None and entry_bytes == actual_bytes,
            f"清单记录的 {relative_name} 字节数与磁盘规范 LF 文本一致",
            expected=actual_bytes,
            actual=entry_bytes,
        )
        add_check(
            f"manifest_sha256:{relative_name}",
            entry is not None and actual_sha == entry_sha,
            f"清单记录的 {relative_name} 摘要与磁盘文件一致",
            expected=actual_sha,
            actual=entry_sha,
        )
    for extra_path in sorted(set(manifest_paths) - expected_paths):
        add_check(
            f"manifest_unknown_path:{extra_path}",
            False,
            f"冻结清单包含未知产物路径：{extra_path}",
            expected=sorted(expected_paths),
            actual=extra_path,
        )
    add_check(
        "manifest_annotation_version",
        manifest.get("annotation_version") == version,
        "清单 annotation_version 与重建结果一致",
        expected=version,
        actual=manifest.get("annotation_version"),
    )
    add_check(
        "manifest_source_profile",
        manifest.get("source_profile", "pilot")
        == quality_report.get("source_profile", "pilot"),
        "清单 source_profile 与重建结果一致",
        expected=quality_report.get("source_profile", "pilot"),
        actual=manifest.get("source_profile", "pilot"),
    )
    add_check(
        "manifest_pool_version",
        manifest.get("pool_version") == annotation.get("pool_version"),
        "清单 pool_version 与重建标注一致",
        expected=annotation.get("pool_version"),
        actual=manifest.get("pool_version"),
    )
    add_check(
        "manifest_source_versions",
        _canonical_sha256(manifest.get("source_versions"))
        == _canonical_sha256(quality_report.get("source_versions")),
        "清单 source_versions 与重建质量报告一致",
        expected=quality_report.get("source_versions"),
        actual=manifest.get("source_versions"),
    )
    add_check(
        "manifest_freeze_id",
        manifest.get("freeze_id") == quality_report.get("freeze_id"),
        "清单 freeze_id 与重建质量报告一致",
        expected=quality_report.get("freeze_id"),
        actual=manifest.get("freeze_id"),
    )

    existing_report = _read_json_object(report_path, "冻结质量报告")
    existing_annotation = _read_json_object(annotation_path, "冻结标注")
    existing_report_sha = _canonical_sha256(existing_report)
    rebuilt_report_sha = _canonical_sha256(quality_report)
    report_matches = existing_report_sha == rebuilt_report_sha
    markdown_text = markdown_path.read_text(encoding="utf-8")
    existing_markdown = markdown_text.replace("\r\n", "\n")
    rebuilt_markdown = render_freeze_markdown(quality_report).replace(
        "\r\n", "\n"
    )
    markdown_matches = existing_markdown == rebuilt_markdown
    legacy_wording_applied = False
    if allow_legacy_split_wording and not (
        report_matches and markdown_matches
    ):
        legacy_report = _formal_val_legacy_report(quality_report)
        if legacy_report is not None:
            legacy_report_matches = (
                existing_report_sha == _canonical_sha256(legacy_report)
            )
            legacy_markdown_matches = (
                existing_markdown
                == render_freeze_markdown(legacy_report).replace(
                    "\r\n", "\n"
                )
            )
            if legacy_report_matches and legacy_markdown_matches:
                report_matches = True
                markdown_matches = True
                legacy_wording_applied = True
    report_explanation = "已有质量报告与当前输入按同一冻结时间重建的结果一致"
    markdown_explanation = "已有 Markdown 报告与重建渲染结果一致"
    if legacy_wording_applied:
        suffix = (
            "（按 --allow-legacy-split-wording 精确匹配已知正式验证集旧文案）"
        )
        report_explanation += suffix
        markdown_explanation += suffix
    add_check(
        "quality_report_matches_rebuild",
        report_matches,
        report_explanation,
        expected=quality_report.get("freeze_id"),
        actual=existing_report.get("freeze_id"),
    )
    add_check(
        "annotation_matches_rebuild",
        _canonical_sha256(existing_annotation)
        == _canonical_sha256(annotation),
        "已有冻结标注与当前输入重建的标注一致",
        expected=quality_report.get("annotation_sha256"),
        actual=_canonical_sha256(existing_annotation),
    )
    add_check(
        "markdown_matches_render",
        markdown_matches,
        markdown_explanation,
    )
    existing_sources = existing_report.get("source_versions") or {}
    rebuilt_sources = quality_report.get("source_versions") or {}
    source_fields = (
        "pool_version",
        "pool_canonical_sha256",
        "base_annotation_version",
        "base_annotation_pool_version",
        "base_annotation_canonical_sha256",
        "confirmed_cases_sha256",
        "confirmed_annotation_version",
        "confirmed_annotation_sha256",
        "review_version",
        "review_state_canonical_sha256",
        "source_annotation_version",
        "source_annotation_pool_version",
        "source_annotation_sha256",
        "proposals_sha256",
        "chunks_file_sha256",
    )
    source_differences = [
        field
        for field in source_fields
        if existing_sources.get(field) != rebuilt_sources.get(field)
    ]
    add_check(
        "source_versions_unchanged",
        not source_differences,
        (
            "v2、T15 判例与修订、T16 复核状态、提案和块库均未在冻结后变化。"
            if not source_differences
            else f"冻结后输入发生变化：{', '.join(source_differences)}"
        ),
        expected=existing_sources,
        actual=rebuilt_sources,
    )
    return {
        "ok": all(check["ok"] for check in checks),
        "checks": checks,
        "conflicts": conflicts,
        "freeze_id": quality_report.get("freeze_id"),
    }


def list_frozen_versions(output_root: Path) -> dict[str, Any]:
    """列出输出目录中已存在的不可变冻结标注版本。"""
    output_root = Path(output_root)
    annotations_dir = output_root / "annotations"
    versions: list[dict[str, Any]] = []
    if annotations_dir.is_dir():
        for path in sorted(annotations_dir.glob("review-v*.json")):
            try:
                annotation = _read_json_object(path, "冻结标注")
            except ValueError:
                continue
            freeze_meta = annotation.get("label_freeze") or {}
            counts = freeze_meta.get("counts") or {}
            versions.append(
                {
                    "annotation_version": _annotation_version(annotation),
                    "freeze_id": freeze_meta.get("freeze_id"),
                    "status": freeze_meta.get("status"),
                    "split": freeze_meta.get("split"),
                    "frozen_at": freeze_meta.get("frozen_at"),
                    "pool_version": annotation.get("pool_version"),
                    "path": _relative_path(path),
                    "positive_pairs": counts.get("positive_pairs"),
                    "empty_pairs": counts.get("empty_pairs"),
                    "total_pairs": counts.get("total_pairs"),
                    "ai_item_reviewed_pairs": counts.get(
                        "ai_item_reviewed_pairs"
                    ),
                    "user_confirmed_case_pairs": counts.get(
                        "user_confirmed_case_pairs"
                    ),
                    "independent_human_blind_review_pairs": counts.get(
                        "independent_human_blind_review_pairs"
                    ),
                    "human_ai_agreement_status": counts.get(
                        "human_ai_agreement_status"
                    ),
                }
            )
    manifest_path = output_root / "manifest.json"
    manifest = (
        _read_json_object(manifest_path, "冻结清单")
        if manifest_path.is_file()
        else None
    )
    return {
        "output_root": _relative_path(output_root),
        "manifest_path": (
            _relative_path(manifest_path)
            if manifest_path.is_file()
            else None
        ),
        "freeze_id": (manifest or {}).get("freeze_id"),
        "versions": versions,
    }


def format_freeze_result(
    result: Mapping[str, Any],
    written: Mapping[str, Any] | None = None,
) -> str:
    report = result.get("quality_report") or {}
    summary = report.get("summary") or {}
    acceptance = report.get("acceptance") or {}
    profile = str(report.get("source_profile", "pilot"))
    change_from_base_label = (
        "相对初始证据基线改判"
        if profile == "formal"
        else "相对 v2 改判"
    )
    legacy_screen_label = (
        "旧初筛"
        if profile == "formal"
        else "v2 存档初筛"
    )
    acceptance_line = (
        f"AI 验收 {acceptance.get('ai_acceptance')}；"
        f"正式标注冻结验收 "
        f"{acceptance.get('formal_annotation_freeze_accepted')}；"
        f"正式选型可用 {acceptance.get('formal_selection_ready')}"
        if profile == "formal"
        else (
            f"AI 验收 {acceptance.get('ai_acceptance')}；"
            f"正式选型可用 {acceptance.get('formal_selection_ready')}"
        )
    )
    lines = [
        f"标注冻结：status={result.get('status')} ok={result.get('ok')}",
        f"冻结 ID：{report.get('freeze_id')}",
        (
            f"版本 v{report.get('annotation_version')}；划分 {report.get('split')}；"
            f"题块对 {summary.get('unique_pairs')}/{summary.get('total_pairs')}"
        ),
        (
            f"最终支持 {summary.get('positive_pairs')}，空集 {summary.get('empty_pairs')}；"
            f"AI 逐项复核 {summary.get('ai_item_reviewed_pairs')}，"
            f"{change_from_base_label} {summary.get('ai_changed_from_v2_pairs')}"
        ),
        (
            f"确认判例 {summary.get('user_confirmed_case_pairs')}"
            f"（与 T16 一致 {summary.get('user_confirmed_case_matches_t16')}，"
            f"冲突 {summary.get('user_confirmed_case_conflicts_t16')}）；"
            f"沿用旧初筛 {summary.get('reused_legacy_pairs')}，"
            f"{legacy_screen_label} {summary.get('legacy_screen_accepted_pairs')}"
        ),
        (
            f"独立人工盲审 {summary.get('independent_human_blind_review_pairs')}，"
            f"人工抽查 {summary.get('human_spot_check_pairs')}，"
            f"人机一致率 {summary.get('human_ai_agreement_status')}"
        ),
        (
            f"待审 / 过期 / 待判 / 缺审 / 缺失理想正例："
            f"{summary.get('pending_pairs')} / {summary.get('stale_pairs')} / "
            f"{summary.get('unresolved_pairs')} / {summary.get('missing_pairs')} / "
            f"{summary.get('missing_ideal_positive_questions')}"
        ),
        (
            f"等价证据提案 {summary.get('equivalent_evidence_proposals')}，"
            f"均在原池 {summary.get('proposals_already_in_pool')}，"
            f"新增候选 {summary.get('proposals_new_candidates')}"
        ),
        acceptance_line,
    ]
    conflicts = list(result.get("conflicts") or [])
    if conflicts:
        lines.append(f"阻断冲突 {len(conflicts)} 项：")
        for item in conflicts[:10]:
            lines.append(
                f"- {item.get('kind')}：{item.get('message')}"
            )
    resolved = list(result.get("resolved_conflicts") or [])
    if resolved:
        lines.append(f"已裁决 T15/T16 冲突 {len(resolved)} 项（保留 T15 判例）。")
    blocked = report.get("blocked") or {}
    if blocked.get("affected_configs"):
        lines.append(
            f"受影响题块对 {len(blocked['affected_configs'])} 项："
        )
        for item in blocked["affected_configs"][:10]:
            configs = [
                row.get("config_label")
                for row in item.get("configs") or []
                if row.get("config_label")
            ]
            lines.append(
                f"- {item.get('question_id')}/{item.get('chunk_id')} "
                f"({item.get('status')})："
                f"{', '.join(configs) or '未提供证据包，无法定位配置'}"
            )
    if written:
        lines.append(f"状态文件：{written.get('status_path')}")
        if written.get("annotation_path"):
            lines.append(f"冻结标注：{written.get('annotation_path')}")
        if written.get("quality_report_path"):
            lines.append(
                f"质量报告：{written.get('quality_report_path')}"
            )
        if written.get("quality_markdown_path"):
            lines.append(
                f"Markdown：{written.get('quality_markdown_path')}"
            )
        if written.get("manifest_path"):
            lines.append(f"清单：{written.get('manifest_path')}")
    return "\n".join(lines)


def format_verify_result(result: Mapping[str, Any]) -> str:
    lines = [
        f"冻结产物校验：ok={result.get('ok')}，freeze_id={result.get('freeze_id')}"
    ]
    for check in result.get("checks") or []:
        lines.append(
            f"[{'通过' if check.get('ok') else '失败'}] "
            f"{check.get('name')}：{check.get('explanation')}"
        )
    return "\n".join(lines)
