"""全量 AI 证据复核：盲审、合规审计、版本化导入与等价证据提案。"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from myagent.corpus import PROJECT_ROOT
from myagent.review_common import (
    canonical_sha256 as _canonical_sha256,
    normalize_match_text as _normalize_match_text,
    normalize_quotes as _normalize_quotes_common,
    pair_identity_sha256 as _pair_identity_sha256,
    pair_source_metadata as _pair_source_metadata,
    question_identity_sha256 as _question_identity_sha256,
    question_snapshot as _question_snapshot,
    read_json_object as _strict_read_json_object,
    read_jsonl_objects as _read_jsonl_objects,
    text_sha256 as _text_sha256,
    validate_question_text_fields as _validate_question_text_fields,
)


SCHEMA_VERSION = 1
RULE_VERSION = "evidence-review-v1"
DEFAULT_EVIDENCE_REVIEW_ROOT = (
    PROJECT_ROOT / "data" / "retrieval" / "evidence-review"
)
STATE_FILENAME = "review_state.json"
LEGACY_AUDIT_FILENAME = "legacy_audit.json"
CURRENT_REVIEW_FILENAME = "current_review.json"
DECISIONS_FILENAME = "decisions.json"
REPORT_JSON_FILENAME = "report.json"
REPORT_MD_FILENAME = "report.md"
VERSIONS_DIR = "versions"
PROPOSALS_FILENAME = "equivalent_evidence_proposals.json"
PROPOSAL_VERSIONS_DIR = "proposal_versions"
CONFIRMED_DIFF_FILENAME = "confirmed_case_differences.json"

STATUS_PENDING = "pending"
STATUS_STALE = "stale"
STATUS_SUPPORTED = "supported"
STATUS_REVIEWED_NO_SUPPORT = "reviewed_no_support"
STATUS_UNRESOLVED = "unresolved"
FINAL_STATUSES = {STATUS_SUPPORTED, STATUS_REVIEWED_NO_SUPPORT}

BLIND_HIDDEN_FIELDS = (
    "chunk_id",
    "sources",
    "method",
    "protocol",
    "run_id",
    "run_dir",
    "rank",
    "score",
    "initial_facets",
    "initial_positive",
    "prior_conclusion",
    "final_facets",
    "legacy_labels",
    "standard_mapping",
)
REQUIRED_BLIND_HIDDEN_FIELDS = frozenset(
    {
        "chunk_id",
        "sources",
        "method",
        "rank",
        "score",
        "initial_facets",
        "prior_conclusion",
        "standard_mapping",
    }
)

LEGACY_TEMPLATE_RATIONALES = (
    "逐项复核语义灰区题块，只有文本直接支持要点时才保留支持。",
    "复核高置信边界题块，只为文本直接支持的要点评分。",
    "逐项复核题目原始证据映射对应块，按块内实际支持要点确认。",
    "补查该题全部 AI 正例；只为文本直接支持的要点保留支持。",
)

DEFAULT_CHECKS = {
    "visible_text_only": True,
    "truncation_checked": True,
    "numeric_unit_checked": True,
    "table_header_checked": True,
    "cross_paper_checked": True,
    "equivalent_evidence_checked": True,
}
ISSUE_TYPES = {
    "missed_label",
    "false_positive",
    "equivalent_evidence",
    "numeric_unit",
    "table_header",
    "cross_paper",
    "truncated",
    "other",
}

def _read_json(path: Path, label: str) -> dict[str, Any]:
    return _strict_read_json_object(path, label)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
    ).encode("utf-8")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _write_immutable_json(path: Path, payload: Any) -> None:
    path = Path(path)
    if path.exists():
        existing = _read_json(path, "不可变版本")
        if _canonical_sha256(existing) != _canonical_sha256(payload):
            raise ValueError(f"不可变版本文件已存在且内容不同：{path}")
        return
    _atomic_write_json(path, payload)


def _now(now: str | None) -> str:
    value = str(now).strip() if now is not None else ""
    return value or datetime.now(timezone.utc).isoformat()


def _normalize_split(split: str) -> str:
    value = str(split).strip().lower()
    if not value or any(
        character not in "abcdefghijklmnopqrstuvwxyz0123456789_-"
        for character in value
    ):
        raise ValueError(f"划分名称无效：{split}")
    return value


def _path_to_record(path: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _record_to_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _split_dir(output_root: Path, split: str) -> Path:
    return Path(output_root) / "splits" / _normalize_split(split)


def evidence_item_id(question_id: str, chunk_id: str) -> str:
    """生成不直接暴露块 ID 的稳定盲审别名。"""
    digest = hashlib.sha256(
        f"{question_id}\0{chunk_id}".encode("utf-8")
    ).hexdigest()
    return f"er-{digest[:16]}"


def _load_pool(pool_root: Path) -> tuple[dict[str, Any], Path]:
    root = Path(pool_root)
    path = root if root.is_file() else root / "pool" / "pool.json"
    if not path.is_file():
        raise FileNotFoundError(f"候选池不存在：{path}")
    pool = _read_json(path, "候选池")
    if pool.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("候选池 schema_version 不受支持")
    if not str(pool.get("pool_version", "")).strip():
        raise ValueError("候选池缺少 pool_version")
    if not isinstance(pool.get("questions"), dict):
        raise ValueError("候选池缺少 questions")
    return pool, path


def _find_annotation_path(pool_root: Path) -> Path | None:
    root = Path(pool_root)
    if root.is_file():
        root = root.parent
    current = root / "current_annotations.json"
    if current.is_file():
        return current
    annotations_dir = root / "annotations"
    if annotations_dir.is_dir():
        candidates = sorted(annotations_dir.glob("review-v*.json"))
        if candidates:
            return candidates[-1]
    return None


def _read_annotations(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    payload = _read_json(path, "标注快照")
    if not isinstance(payload.get("questions"), dict):
        raise ValueError(f"标注快照缺少 questions：{path}")
    return payload


def _load_question_bank(question_root: Path) -> dict[str, dict[str, Any]]:
    root = Path(question_root)
    if not root.is_dir():
        raise FileNotFoundError(f"题库目录不存在：{root}")
    questions: dict[str, dict[str, Any]] = {}
    direct_paths = [
        path
        for split_dir in (root / "dev", root / "val")
        if split_dir.is_dir()
        for path in sorted(split_dir.glob("*.json"))
    ]
    paths = direct_paths or [
        path
        for path in sorted(root.rglob("*.json"))
        if path.parent.name in {"dev", "val"}
    ]
    for path in paths:
        payload = _read_json(path, "题目")
        question_id = str(payload.get("id", "")).strip()
        if not question_id:
            raise ValueError(f"题目缺少 id：{path}")
        _validate_question_text_fields(payload, f"题目 {question_id}")
        if question_id in questions:
            raise ValueError(f"题号重复：{question_id}")
        questions[question_id] = payload
    if not questions:
        raise ValueError(f"题库目录中没有 dev/val 题目：{question_root}")
    return questions


def _load_chunk_records(
    chunks: Sequence[Mapping[str, Any]] | Path | None,
) -> dict[str, dict[str, Any]] | None:
    if chunks is None:
        return None
    records: list[Any]
    if isinstance(chunks, (str, os.PathLike)):
        path = Path(chunks)
        records = _read_jsonl_objects(path, "块库")
    else:
        records = list(chunks)
    index: dict[str, dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, Mapping):
            raise ValueError("块记录必须是对象")
        chunk_id = str(record.get("chunk_id", "")).strip()
        if not chunk_id:
            raise ValueError("块记录缺少 chunk_id")
        if chunk_id in index:
            raise ValueError(f"块 ID 重复：{chunk_id}")
        index[chunk_id] = dict(record)
    if not index:
        raise ValueError("块文件为空")
    return index


def _validate_questions_input(
    selected: Mapping[str, Mapping[str, Any]],
    question_root: Path | None,
) -> dict[str, str]:
    hashes: dict[str, str] = {}
    if question_root is None:
        return hashes
    loaded = _load_question_bank(question_root)
    for question_id, question in selected.items():
        source = loaded.get(question_id)
        if source is None:
            raise ValueError(f"题库中缺少题目：{question_id}")
        snapshot = _question_snapshot(question)
        expected = {
            "id": str(source.get("id", "")),
            "split": str(source.get("split", "")),
            "version": int(source.get("version", 1)),
            "type": str(source.get("type", "")),
            "question": str(source.get("question", "")).strip(),
            "facets": deepcopy(source.get("facets", {})),
        }
        actual = {
            "id": str(snapshot.get("id", "")),
            "split": str(question.get("split", "")),
            "version": int(snapshot.get("version", 1)),
            "type": str(snapshot.get("type", "")),
            "question": str(snapshot.get("question", "")).strip(),
            "facets": deepcopy(snapshot.get("facets", {})),
        }
        if actual != expected:
            diffs = [
                field
                for field in expected
                if actual[field] != expected[field]
            ]
            raise ValueError(
                f"题目快照与题库不一致：{question_id}（{', '.join(diffs)}）"
            )
        if "standalone_query" in snapshot and (
            str(snapshot.get("standalone_query"))
            != str(source.get("standalone_query"))
        ):
            raise ValueError(
                f"题目快照与题库不一致：{question_id}（standalone_query）"
            )
        hashes[question_id] = _canonical_sha256(expected)
    return hashes


def _validate_chunks_input(
    selected: Mapping[str, Mapping[str, Any]],
    chunks: Sequence[Mapping[str, Any]] | Path | None,
) -> None:
    index = _load_chunk_records(chunks)
    if index is None:
        return
    for question_id, question in selected.items():
        for chunk_id, pair in question["pairs"].items():
            record = index.get(chunk_id)
            if record is None:
                raise ValueError(
                    f"块库缺少候选块：{question_id}/{chunk_id}"
                )
            record_text = str(record.get("text", ""))
            if not record_text:
                raise ValueError(
                    f"块库缺少块正文：{question_id}/{chunk_id}"
                )
            if record_text != str(pair["text"]):
                raise ValueError(
                    f"候选池正文与块库不一致：{question_id}/{chunk_id}"
                )
            record_sha = _text_sha256(record_text)
            declared_record_sha = str(record.get("text_sha256", "")).strip()
            if declared_record_sha and declared_record_sha != record_sha:
                raise ValueError(
                    f"块库正文摘要不匹配：{question_id}/{chunk_id}"
                )
            if record_sha != str(pair["text_sha256"]):
                raise ValueError(
                    f"候选池正文摘要与块库不一致：{question_id}/{chunk_id}"
                )


def _prepare_selected_questions(
    pool: Mapping[str, Any], split: str
) -> dict[str, dict[str, Any]]:
    selected: dict[str, dict[str, Any]] = {}
    for source_id, question in pool["questions"].items():
        if not isinstance(question, Mapping):
            raise ValueError(f"候选池题目必须是对象：{source_id}")
        if str(question.get("split", "")).strip() != split:
            continue
        question_id = str(question.get("question_id", source_id)).strip()
        if not question_id:
            raise ValueError("候选池题目缺少 question_id")
        pairs = question.get("pairs")
        if not isinstance(pairs, Mapping):
            raise ValueError(f"{question_id} 缺少 pairs")
        normalized_pairs: dict[str, dict[str, Any]] = {}
        for chunk_id, pair in pairs.items():
            chunk_id = str(chunk_id).strip()
            if not chunk_id:
                raise ValueError(f"{question_id} 存在空 chunk_id")
            if not isinstance(pair, Mapping):
                raise ValueError(f"{question_id}/{chunk_id} 的块元数据无效")
            text = str(pair.get("text", ""))
            if not text:
                raise ValueError(f"{question_id}/{chunk_id} 缺少块正文")
            actual_sha = _text_sha256(text)
            declared_sha = str(pair.get("text_sha256", "")).strip()
            if not declared_sha:
                raise ValueError(
                    f"候选池块缺少 text_sha256：{question_id}/{chunk_id}"
                )
            if declared_sha != actual_sha:
                raise ValueError(
                    f"候选池块正文摘要不匹配：{question_id}/{chunk_id}"
                )
            normalized_pair = dict(pair)
            normalized_pair["text"] = text
            normalized_pair["text_sha256"] = actual_sha
            pair_identity = _pair_identity_sha256(
                normalized_pair, text_sha=actual_sha
            )
            declared_pair_identity = str(
                pair.get("pair_identity_sha256", "")
            ).strip()
            if (
                declared_pair_identity
                and declared_pair_identity != pair_identity
            ):
                raise ValueError(
                    f"候选池题块身份摘要不匹配：{question_id}/{chunk_id}"
                )
            normalized_pair["pair_identity_sha256"] = pair_identity
            normalized_pairs[chunk_id] = normalized_pair
        snapshot = _question_snapshot(question)
        question_identity = _question_identity_sha256(question_id, snapshot)
        declared_question_identity = str(
            question.get("question_identity_sha256", "")
        ).strip()
        if (
            declared_question_identity
            and declared_question_identity != question_identity
        ):
            raise ValueError(
                f"候选池题目身份摘要不匹配：{question_id}"
            )
        selected[question_id] = {
            "question_id": question_id,
            "split": split,
            "question_version": int(snapshot.get("version", 1)),
            "question_snapshot": snapshot,
            "question_identity_sha256": question_identity,
            "pairs": normalized_pairs,
        }
    if not selected:
        raise ValueError(f"候选池中没有 {split} 划分题目")
    return selected


def _new_pair_state(
    question_id: str, chunk_id: str, pair: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        "review_item_id": evidence_item_id(question_id, chunk_id),
        "text_sha256": str(pair["text_sha256"]),
        "pair_identity_sha256": str(pair["pair_identity_sha256"]),
        **_pair_source_metadata(pair),
        "review_status": STATUS_PENDING,
        "review": None,
        "stale_reason": None,
        "history": [],
    }


def _pair_state_from_pool(
    question_id: str, chunk_id: str, pair: Mapping[str, Any]
) -> dict[str, Any]:
    return _new_pair_state(question_id, chunk_id, pair)


def _load_state_file(path: Path) -> dict[str, Any]:
    state = _read_json(path, "复核状态")
    if state.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("复核状态 schema_version 不受支持")
    if not isinstance(state.get("questions"), dict):
        raise ValueError("复核状态缺少 questions")
    return state


def load_review_state(output_root: Path, split: str) -> dict[str, Any]:
    path = _split_dir(output_root, split) / STATE_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"复核尚未初始化：{path}")
    state = _load_state_file(path)
    if state.get("split") != _normalize_split(split):
        raise ValueError(f"复核状态划分不匹配：{path}")
    return state


def _load_pool_for_state(state: Mapping[str, Any]) -> dict[str, Any]:
    path = _record_to_path(str(state.get("source_pool_path", "")))
    pool, _ = _load_pool(path)
    if pool["pool_version"] != state.get("pool_version"):
        raise ValueError(
            "源候选池版本与复核状态不一致，请先运行 init 同步或重审"
        )
    if _canonical_sha256(pool) != state.get("source_pool_sha256"):
        raise ValueError(
            "源候选池内容已变化但未更新 pool_version，请生成新版本后同步"
        )
    selected = _prepare_selected_questions(pool, str(state.get("split", "")))
    if set(state.get("questions", {})) != set(selected):
        raise ValueError("复核状态题目集合与源候选池不一致，请先运行 init 同步")
    for question_id, selected_question in selected.items():
        question_state = state["questions"][question_id]
        snapshot = question_state.get("question_snapshot")
        if (
            not isinstance(snapshot, Mapping)
            or _canonical_sha256(snapshot)
            != _canonical_sha256(selected_question["question_snapshot"])
        ):
            raise ValueError(
                f"复核状态题目快照与源候选池不一致：{question_id}"
            )
        declared_question_identity = str(
            question_state.get("question_identity_sha256", "")
        ).strip()
        if not declared_question_identity:
            raise ValueError(
                f"复核状态缺少 question_identity_sha256：{question_id}"
            )
        if (
            declared_question_identity
            != selected_question["question_identity_sha256"]
        ):
            raise ValueError(
                f"复核状态题目身份摘要不一致：{question_id}"
            )
        state_pairs = question_state.get("pairs")
        if not isinstance(state_pairs, Mapping) or set(state_pairs) != set(
            selected_question["pairs"]
        ):
            raise ValueError(
                f"复核状态题块集合与源候选池不一致：{question_id}"
            )
        for chunk_id, selected_pair in selected_question["pairs"].items():
            pair_state = state_pairs[chunk_id]
            declared_text_sha = str(
                pair_state.get("text_sha256", "")
            ).strip()
            if not declared_text_sha:
                raise ValueError(
                    f"复核状态缺少 text_sha256：{question_id}/{chunk_id}"
                )
            if declared_text_sha != selected_pair["text_sha256"]:
                raise ValueError(
                    f"复核状态块正文摘要不一致：{question_id}/{chunk_id}"
                )
            declared_pair_identity = str(
                pair_state.get("pair_identity_sha256", "")
            ).strip()
            if not declared_pair_identity:
                raise ValueError(
                    f"复核状态缺少 pair_identity_sha256：{question_id}/{chunk_id}"
                )
            if (
                declared_pair_identity
                != selected_pair["pair_identity_sha256"]
            ):
                raise ValueError(
                    f"复核状态题块身份摘要不一致：{question_id}/{chunk_id}"
                )
    return pool


def _question_and_pair_maps(
    state: Mapping[str, Any], pool: Mapping[str, Any]
) -> tuple[
    dict[str, dict[str, Any]],
    dict[tuple[str, str], dict[str, Any]],
    dict[str, tuple[str, str]],
]:
    question_snapshots: dict[str, dict[str, Any]] = {}
    pair_metadata: dict[tuple[str, str], dict[str, Any]] = {}
    item_index: dict[str, tuple[str, str]] = {}
    for question_id, question_state in state["questions"].items():
        question = pool["questions"].get(question_id)
        if not isinstance(question, Mapping):
            raise ValueError(f"源候选池缺少题目：{question_id}")
        question_snapshots[question_id] = deepcopy(
            question_state["question_snapshot"]
        )
        for chunk_id, pair_state in question_state["pairs"].items():
            pair = question["pairs"].get(chunk_id)
            if not isinstance(pair, Mapping):
                raise ValueError(
                    f"源候选池缺少题块对：{question_id}/{chunk_id}"
                )
            pair_metadata[(question_id, chunk_id)] = dict(pair)
            item_index[pair_state["review_item_id"]] = (question_id, chunk_id)
    return question_snapshots, pair_metadata, item_index


def _count_pair_reviews(pairs: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    counts = {
        "total_pairs": 0,
        "supported_pairs": 0,
        "reviewed_no_support_pairs": 0,
        "unresolved_pairs": 0,
        "pending_pairs": 0,
        "stale_pairs": 0,
        "reused_legacy_pairs": 0,
        "new_review_pairs": 0,
        "resolved_conflict_pairs": 0,
    }
    for pair in pairs:
        counts["total_pairs"] += 1
        status = pair.get("review_status", STATUS_PENDING)
        review = pair.get("review")
        if status == STATUS_SUPPORTED:
            counts["supported_pairs"] += 1
        elif status == STATUS_REVIEWED_NO_SUPPORT:
            counts["reviewed_no_support_pairs"] += 1
        elif status == STATUS_UNRESOLVED:
            counts["unresolved_pairs"] += 1
        elif status == STATUS_STALE:
            counts["stale_pairs"] += 1
        else:
            counts["pending_pairs"] += 1
        if review and status in FINAL_STATUSES | {STATUS_UNRESOLVED}:
            if review.get("review_source") == "reused_legacy":
                counts["reused_legacy_pairs"] += 1
            else:
                counts["new_review_pairs"] += 1
        if review and isinstance(review.get("adjudication"), Mapping):
            counts["resolved_conflict_pairs"] += 1
    return counts


def _summarize_state(state: Mapping[str, Any]) -> dict[str, Any]:
    counts = _count_pair_reviews(
        pair
        for question in state["questions"].values()
        for pair in question["pairs"].values()
    )
    counts["completed_review_pairs"] = (
        counts["supported_pairs"] + counts["reviewed_no_support_pairs"]
    )
    counts["item_review_record_pairs"] = (
        counts["completed_review_pairs"] + counts["unresolved_pairs"]
    )
    total = counts["total_pairs"]
    if total:
        counts["completed_review_coverage"] = round(
            counts["completed_review_pairs"] / total, 6
        )
        counts["item_review_record_coverage"] = round(
            counts["item_review_record_pairs"] / total, 6
        )
    return counts


def _review_snapshot(state: Mapping[str, Any]) -> dict[str, Any]:
    counts = _summarize_state(state)
    questions: dict[str, Any] = {}
    for question_id, question in state["questions"].items():
        pairs: dict[str, Any] = {}
        for chunk_id, pair in question["pairs"].items():
            review = pair.get("review")
            status = pair.get("review_status", STATUS_PENDING)
            pairs[chunk_id] = {
                "chunk_id": chunk_id,
                "review_item_id": pair["review_item_id"],
                "text_sha256": pair["text_sha256"],
                "paper_id": pair.get("paper_id", ""),
                "title": pair.get("title", ""),
                "section": pair.get("section", ""),
                "line_start": pair.get("line_start"),
                "line_end": pair.get("line_end"),
                "source_path": pair.get("source_path", ""),
                "status": status,
                "facets": (
                    deepcopy(review.get("facets", []))
                    if review and status in FINAL_STATUSES
                    else None
                ),
                "quotes": deepcopy(review.get("quotes", [])) if review else None,
                "rationale": review.get("rationale") if review else None,
                "review_source": (
                    review.get("review_source") if review else None
                ),
                "conflict": deepcopy(review.get("conflict")) if review else None,
                "adjudication": (
                    deepcopy(review.get("adjudication")) if review else None
                ),
                "findings": deepcopy(review.get("findings", [])) if review else [],
                "last_review": deepcopy(review),
                "stale_reason": deepcopy(pair.get("stale_reason")),
            }
        questions[question_id] = {
            "question_id": question_id,
            "question_version": question.get("question_version"),
            "question_snapshot": deepcopy(question["question_snapshot"]),
            "pairs": pairs,
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "rule_version": state["rule_version"],
        "split": state["split"],
        "review_version": state["review_version"],
        "pool_version": state["pool_version"],
        "source_annotation_version": state.get("source_annotation_version", 0),
        "source_annotation_pool_version": state.get(
            "source_annotation_pool_version"
        ),
        "source_annotation_path": state.get("source_annotation_path"),
        "source_annotation_sha256": state.get("source_annotation_sha256"),
        "source_pool_path": state.get("source_pool_path"),
        "source_pool_sha256": state.get("source_pool_sha256"),
        "created_at": state.get("created_at"),
        "updated_at": state.get("updated_at"),
        "human_review_claimed": False,
        "actual_human_reviewed_pairs": 0,
        "counts": counts,
        "questions": questions,
    }


def review_snapshot(state: Mapping[str, Any]) -> dict[str, Any]:
    return _review_snapshot(state)


def _decisions_payload(state: Mapping[str, Any]) -> dict[str, Any]:
    counts = _summarize_state(state)
    decisions: list[dict[str, Any]] = []
    for question_id, question in state["questions"].items():
        for chunk_id, pair in question["pairs"].items():
            review = pair.get("review")
            decisions.append(
                {
                    "question_id": question_id,
                    "chunk_id": chunk_id,
                    "review_item_id": pair["review_item_id"],
                    "status": pair.get("review_status"),
                    "facets": (
                        deepcopy(review.get("facets", [])) if review else []
                    ),
                    "quotes": deepcopy(review.get("quotes", []))
                    if review
                    else [],
                    "rationale": review.get("rationale") if review else "",
                    "checks": deepcopy(review.get("checks", {}))
                    if review
                    else {},
                    "findings": deepcopy(review.get("findings", []))
                    if review
                    else [],
                    "review_source": review.get("review_source")
                    if review
                    else None,
                    "reviewer_id": review.get("reviewer_id")
                    if review
                    else None,
                    "model": review.get("model") if review else None,
                    "prompt_version": review.get("prompt_version")
                    if review
                    else None,
                    "rule_version": review.get("rule_version")
                    if review
                    else state["rule_version"],
                    "conflict": deepcopy(review.get("conflict"))
                    if review
                    else None,
                    "adjudication": deepcopy(review.get("adjudication"))
                    if review
                    else None,
                    "text_sha256": pair["text_sha256"],
                    "pair_identity_sha256": pair.get(
                        "pair_identity_sha256"
                    ),
                    "reviewed_at": review.get("reviewed_at")
                    if review
                    else None,
                }
            )
    return {
        "schema_version": SCHEMA_VERSION,
        "rule_version": state["rule_version"],
        "split": state["split"],
        "review_version": state["review_version"],
        "pool_version": state["pool_version"],
        "source_annotation_version": state.get("source_annotation_version", 0),
        "human_review_claimed": False,
        "actual_human_reviewed_pairs": 0,
        "counts": counts,
        "decisions": decisions,
    }


def decisions_payload(state: Mapping[str, Any]) -> dict[str, Any]:
    return _decisions_payload(state)


def _update_root_manifest(
    output_root: Path, split: str, state: Mapping[str, Any]
) -> None:
    path = Path(output_root) / "manifest.json"
    manifest = _read_json(path, "复核根清单") if path.is_file() else {}
    manifest["schema_version"] = SCHEMA_VERSION
    manifest["rule_version"] = state["rule_version"]
    splits = manifest.setdefault("splits", {})
    counts = _summarize_state(state)
    splits[split] = {
        "state_path": f"splits/{split}/{STATE_FILENAME}",
        "current_review_path": f"splits/{split}/{CURRENT_REVIEW_FILENAME}",
        "decisions_path": f"splits/{split}/{DECISIONS_FILENAME}",
        "legacy_audit_path": f"splits/{split}/{LEGACY_AUDIT_FILENAME}",
        "report_path": f"splits/{split}/{REPORT_JSON_FILENAME}",
        "pool_version": state["pool_version"],
        "source_annotation_version": state.get("source_annotation_version", 0),
        "question_count": len(state["questions"]),
        "pair_count": counts["total_pairs"],
        "completed_review_pairs": counts["completed_review_pairs"],
        "review_version": state["review_version"],
        "updated_at": state.get("updated_at"),
    }
    manifest["splits"] = dict(sorted(splits.items()))
    manifest["updated_at"] = state.get("updated_at")
    _atomic_write_json(path, manifest)


def _persist_state(output_root: Path, state: dict[str, Any]) -> dict[str, Any]:
    split_dir = _split_dir(output_root, state["split"])
    split_dir.mkdir(parents=True, exist_ok=True)
    snapshot = _review_snapshot(state)
    _atomic_write_json(split_dir / STATE_FILENAME, state)
    _write_immutable_json(
        split_dir / VERSIONS_DIR / f"review-v{state['review_version']:04d}.json",
        snapshot,
    )
    _atomic_write_json(split_dir / CURRENT_REVIEW_FILENAME, snapshot)
    _atomic_write_json(split_dir / DECISIONS_FILENAME, _decisions_payload(state))
    _update_root_manifest(output_root, state["split"], state)
    return snapshot


def _state_summary(
    state: Mapping[str, Any],
    *,
    state_changed: bool,
    candidate_added_pairs: int = 0,
    stale_marked_pairs: int = 0,
) -> dict[str, Any]:
    counts = _summarize_state(state)
    return {
        "split": state["split"],
        "pool_version": state["pool_version"],
        "review_version": state["review_version"],
        "state_changed": state_changed,
        "candidate_added_pairs": candidate_added_pairs,
        "stale_pairs": stale_marked_pairs if state_changed else counts["stale_pairs"],
        **counts,
    }


def _read_source_annotation_identity(
    pool_root: Path, pool: Mapping[str, Any]
) -> dict[str, Any]:
    path = _find_annotation_path(pool_root)
    if path is None:
        return {
            "source_annotation_path": None,
            "source_annotation_version": 0,
            "source_annotation_sha256": None,
            "source_annotation_pool_version": None,
        }
    annotations = _read_annotations(path)
    assert annotations is not None
    annotation_version = int(annotations.get("annotation_version", 0))
    annotation_pool_version = str(annotations.get("pool_version", "")).strip()
    if not annotation_pool_version:
        raise ValueError(f"源标注快照缺少 pool_version：{path}")
    if annotation_pool_version != str(pool["pool_version"]):
        raise ValueError(
            "源标注快照的 pool_version 与候选池不一致，请生成匹配版本后再初始化复核"
        )
    return {
        "source_annotation_path": _path_to_record(path),
        "source_annotation_version": annotation_version,
        "source_annotation_sha256": _canonical_sha256(annotations),
        "source_annotation_pool_version": annotation_pool_version,
    }


def _new_question_state(
    question: Mapping[str, Any],
) -> dict[str, Any]:
    question_id = question["question_id"]
    return {
        "question_id": question_id,
        "split": question["split"],
        "question_version": question["question_version"],
        "question_snapshot": deepcopy(question["question_snapshot"]),
        "question_identity_sha256": question["question_identity_sha256"],
        "pairs": {
            chunk_id: _new_pair_state(question_id, chunk_id, pair)
            for chunk_id, pair in question["pairs"].items()
        },
    }


def initialize_review(
    pool_root: Path,
    output_root: Path = DEFAULT_EVIDENCE_REVIEW_ROOT,
    *,
    split: str = "dev",
    question_root: Path | None = None,
    chunks: Sequence[Mapping[str, Any]] | Path | None = None,
    reviewer_id: str = "codex-ai-reviewer",
    model: str = "codex",
    rule_version: str = RULE_VERSION,
    now: str | None = None,
) -> dict[str, Any]:
    """初始化或同步某一划分的独立复核状态。

    重复执行保持幂等；候选池版本变化时保留已审项，标记新增项和过期项，
    旧版本快照保持不可变。
    """
    split = _normalize_split(split)
    pool_root = Path(pool_root)
    output_root = Path(output_root)
    pool, pool_path = _load_pool(pool_root)
    selected = _prepare_selected_questions(pool, split)
    question_hashes = _validate_questions_input(selected, question_root)
    _validate_chunks_input(selected, chunks)
    annotation_identity = _read_source_annotation_identity(pool_root, pool)
    pool_sha = _canonical_sha256(pool)
    timestamp = _now(now)
    split_dir = _split_dir(output_root, split)
    state_path = split_dir / STATE_FILENAME

    if not state_path.is_file():
        questions = {
            question_id: _new_question_state(question)
            for question_id, question in selected.items()
        }
        state = {
            "schema_version": SCHEMA_VERSION,
            "rule_version": rule_version,
            "split": split,
            "reviewer_id": str(reviewer_id).strip() or "codex-ai-reviewer",
            "model": str(model).strip() or "codex",
            "source_pool_root": _path_to_record(pool_root),
            "source_pool_path": _path_to_record(pool_path),
            "source_pool_sha256": pool_sha,
            "pool_version": pool["pool_version"],
            "question_root": _path_to_record(question_root)
            if question_root is not None
            else None,
            "source_question_hashes": question_hashes,
            "chunks_path": _path_to_record(Path(chunks))
            if isinstance(chunks, (str, os.PathLike))
            else None,
            **annotation_identity,
            "created_at": timestamp,
            "updated_at": timestamp,
            "review_version": 1,
            "sequence": 0,
            "pool_version_history": [],
            "retired_pairs": {},
            "events": [
                {
                    "event": "review_initialized",
                    "review_version": 1,
                    "at": timestamp,
                    "pool_version": pool["pool_version"],
                    "question_count": len(questions),
                    "pair_count": sum(
                        len(question["pairs"]) for question in questions.values()
                    ),
                }
            ],
            "questions": questions,
        }
        _persist_state(output_root, state)
        return _state_summary(
            state,
            state_changed=True,
            candidate_added_pairs=sum(
                len(question["pairs"]) for question in questions.values()
            ),
        )

    state = _load_state_file(state_path)
    if state.get("split") != split:
        raise ValueError(f"复核状态划分不匹配：{state_path}")
    if state.get("rule_version") != rule_version:
        raise ValueError("复核规则版本不一致，请使用新输出目录重新开始")

    previous_pool_version = str(state.get("pool_version", ""))
    previous_pool_sha = str(state.get("source_pool_sha256", ""))
    if previous_pool_version == pool["pool_version"] and previous_pool_sha != pool_sha:
        raise ValueError(
            "候选池内容已变化但未更新 pool_version，请生成新版本后再同步"
        )

    old_questions = state["questions"]
    new_questions: dict[str, Any] = {}
    retired_pairs = deepcopy(state.get("retired_pairs", {}))
    added = 0
    stale_marked = 0
    structural_changes = 0
    question_added = 0

    for question_id, question in selected.items():
        old_question = old_questions.get(question_id)
        if old_question is None:
            new_questions[question_id] = _new_question_state(question)
            added += len(question["pairs"])
            structural_changes += 1
            question_added += 1
            state.setdefault("events", []).append(
                {
                    "event": "question_added",
                    "question_id": question_id,
                    "pair_count": len(question["pairs"]),
                    "at": timestamp,
                }
            )
            continue

        updated_question = deepcopy(old_question)
        question_changed = (
            old_question.get("question_identity_sha256")
            != question["question_identity_sha256"]
        )
        if question_changed:
            structural_changes += 1
            state.setdefault("events", []).append(
                {
                    "event": "question_snapshot_changed",
                    "question_id": question_id,
                    "old_version": old_question.get("question_version"),
                    "new_version": question["question_version"],
                    "at": timestamp,
                }
            )
        updated_question["question_version"] = question["question_version"]
        updated_question["question_snapshot"] = deepcopy(
            question["question_snapshot"]
        )
        updated_question["question_identity_sha256"] = question[
            "question_identity_sha256"
        ]
        old_pairs = old_question["pairs"]
        updated_pairs: dict[str, Any] = {}

        for chunk_id, pair in question["pairs"].items():
            if chunk_id not in old_pairs:
                updated_pairs[chunk_id] = _new_pair_state(
                    question_id, chunk_id, pair
                )
                added += 1
                structural_changes += 1
                updated_pairs[chunk_id]["history"].append(
                    {
                        "event": "candidate_added",
                        "at": timestamp,
                        "review_version": state["review_version"],
                    }
                )
                continue

            old_pair = deepcopy(old_pairs[chunk_id])
            content_changed = (
                old_pair.get("pair_identity_sha256")
                != pair["pair_identity_sha256"]
            )
            if content_changed or question_changed:
                previous_status = old_pair.get("review_status")
                reason_code = (
                    "question_changed"
                    if question_changed
                    else "text_or_source_changed"
                )
                if previous_status in {
                    STATUS_SUPPORTED,
                    STATUS_REVIEWED_NO_SUPPORT,
                    STATUS_UNRESOLVED,
                }:
                    stale_reason = {
                        "code": reason_code,
                        "detail": (
                            "题目快照变化，需按新题意重新复核。"
                            if reason_code == "question_changed"
                            else "块正文或出处元数据变化，需按新文本重新复核。"
                        ),
                        "detected_at": timestamp,
                        "previous_status": previous_status,
                        "previous_facets": deepcopy(
                            (old_pair.get("review") or {}).get("facets", [])
                        ),
                        "previous_text_sha256": old_pair.get("text_sha256"),
                        "current_text_sha256": pair["text_sha256"],
                    }
                    if question_changed:
                        stale_reason["previous_question_version"] = (
                            old_question.get("question_version")
                        )
                        stale_reason["current_question_version"] = question[
                            "question_version"
                        ]
                        stale_reason["previous_question_identity_sha256"] = (
                            old_question.get("question_identity_sha256")
                        )
                        stale_reason["current_question_identity_sha256"] = (
                            question["question_identity_sha256"]
                        )
                    old_pair["review_status"] = STATUS_STALE
                    old_pair["stale_reason"] = stale_reason
                    stale_marked += 1
                    old_pair.setdefault("history", []).append(
                        {
                            "event": "review_marked_stale",
                            "at": timestamp,
                            "reason": stale_reason,
                        }
                    )
                if content_changed:
                    structural_changes += 1
            old_pair["review_item_id"] = evidence_item_id(
                question_id, chunk_id
            )
            old_pair["text_sha256"] = pair["text_sha256"]
            old_pair["pair_identity_sha256"] = pair["pair_identity_sha256"]
            for key, value in _pair_source_metadata(pair).items():
                old_pair[key] = deepcopy(value)
            updated_pairs[chunk_id] = old_pair

        for chunk_id, old_pair in old_pairs.items():
            if chunk_id in updated_pairs:
                continue
            retired_key = f"{question_id}\0{chunk_id}"
            retired_pairs[retired_key] = {
                "question_id": question_id,
                "chunk_id": chunk_id,
                "retired_at": timestamp,
                "reason": "removed_from_pool",
                "review_status": old_pair.get("review_status"),
                "review": deepcopy(old_pair.get("review")),
            }
            structural_changes += 1
            state.setdefault("events", []).append(
                {
                    "event": "pair_retired",
                    "question_id": question_id,
                    "chunk_id": chunk_id,
                    "at": timestamp,
                }
            )
        updated_question["pairs"] = updated_pairs
        new_questions[question_id] = updated_question

    for question_id, old_question in old_questions.items():
        if question_id in new_questions:
            continue
        for chunk_id, old_pair in old_question["pairs"].items():
            retired_key = f"{question_id}\0{chunk_id}"
            retired_pairs[retired_key] = {
                "question_id": question_id,
                "chunk_id": chunk_id,
                "retired_at": timestamp,
                "reason": "question_removed_from_pool",
                "review_status": old_pair.get("review_status"),
                "review": deepcopy(old_pair.get("review")),
            }
            structural_changes += 1
        state.setdefault("events", []).append(
            {
                "event": "question_retired",
                "question_id": question_id,
                "at": timestamp,
            }
        )

    metadata_changed = any(
        [
            state.get("pool_version") != pool["pool_version"],
            state.get("source_pool_sha256") != pool_sha,
            state.get("source_annotation_version")
            != annotation_identity["source_annotation_version"],
            state.get("source_annotation_sha256")
            != annotation_identity["source_annotation_sha256"],
            state.get("source_annotation_pool_version")
            != annotation_identity["source_annotation_pool_version"],
        ]
    )
    state_changed = bool(structural_changes or metadata_changed)
    if not state_changed:
        return _state_summary(
            state,
            state_changed=False,
            candidate_added_pairs=0,
            stale_marked_pairs=0,
        )

    if previous_pool_version != pool["pool_version"]:
        state.setdefault("pool_version_history", []).append(
            {
                "from": previous_pool_version,
                "to": pool["pool_version"],
                "at": timestamp,
                "previous_review_version": state.get("review_version"),
            }
        )
    state["questions"] = new_questions
    state["retired_pairs"] = retired_pairs
    state["pool_version"] = pool["pool_version"]
    state["source_pool_sha256"] = pool_sha
    state["source_pool_root"] = _path_to_record(pool_root)
    state["source_pool_path"] = _path_to_record(pool_path)
    state["source_question_hashes"] = question_hashes
    state["question_root"] = (
        _path_to_record(question_root)
        if question_root is not None
        else state.get("question_root")
    )
    if isinstance(chunks, (str, os.PathLike)):
        state["chunks_path"] = _path_to_record(Path(chunks))
    state.update(annotation_identity)
    state["reviewer_id"] = str(reviewer_id).strip() or state.get(
        "reviewer_id", "codex-ai-reviewer"
    )
    state["model"] = str(model).strip() or state.get("model", "codex")
    state["review_version"] = int(state.get("review_version", 1)) + 1
    state["updated_at"] = timestamp
    state.setdefault("events", []).append(
        {
            "event": "pool_synced",
            "review_version": state["review_version"],
            "at": timestamp,
            "pool_version": pool["pool_version"],
            "added_pairs": added,
            "stale_pairs": stale_marked,
            "question_added": question_added,
        }
    )
    _persist_state(output_root, state)
    return _state_summary(
        state,
        state_changed=True,
        candidate_added_pairs=added,
        stale_marked_pairs=stale_marked,
    )


def _blind_question_view(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    facets = snapshot.get("facets", {})
    return {
        "question_id": str(snapshot.get("id", "")),
        "type": str(snapshot.get("type", "")),
        "question": str(snapshot.get("question", "")),
        "facets": {
            str(key): str(value) for key, value in sorted(facets.items())
        },
        "version": int(snapshot.get("version", 1)),
    }


def export_blind_view(
    output_root: Path,
    split: str,
    *,
    question_id: str | None = None,
    question_ids: Sequence[str] | None = None,
    pending_only: bool = False,
    output: Path | None = None,
) -> dict[str, Any]:
    """导出只含题意、要点、块正文与出处的盲审视图。"""
    split = _normalize_split(split)
    state = load_review_state(output_root, split)
    pool = _load_pool_for_state(state)
    if question_id is not None and question_id not in state["questions"]:
        raise ValueError(f"复核状态中没有题目：{question_id}")

    if question_id is not None:
        selected_ids = [question_id]
    elif question_ids is not None:
        normalized_ids = sorted(
            {str(item).strip() for item in question_ids if str(item).strip()}
        )
        if not normalized_ids:
            raise ValueError("按题号导出时至少需要一个题号")
        missing_ids = [
            item for item in normalized_ids if item not in state["questions"]
        ]
        if missing_ids:
            raise ValueError(
                "复核状态中没有题目：" + "、".join(missing_ids)
            )
        selected_ids = normalized_ids
    else:
        selected_ids = sorted(state["questions"])
    views: dict[str, Any] = {}
    all_items: list[dict[str, Any]] = []
    for qid in selected_ids:
        question_state = state["questions"][qid]
        pool_question = pool["questions"][qid]
        items: list[dict[str, Any]] = []
        for chunk_id, pair_state in question_state["pairs"].items():
            status = pair_state.get("review_status", STATUS_PENDING)
            if pending_only and status not in {STATUS_PENDING, STATUS_STALE}:
                continue
            pair = pool_question["pairs"][chunk_id]
            metadata = _pair_source_metadata(pair)
            items.append(
                {
                    "review_item_id": pair_state["review_item_id"],
                    "text": str(pair["text"]),
                    "source": {
                        **metadata,
                        "text_sha256": str(pair["text_sha256"]),
                    },
                }
            )
        items.sort(key=lambda item: item["review_item_id"])
        all_items.extend(items)
        views[qid] = {
            "question": _blind_question_view(
                question_state["question_snapshot"]
            ),
            "items": items,
        }

    if question_id is not None:
        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "rule_version": state["rule_version"],
            "split": split,
            "question": views[question_id]["question"],
            "items": views[question_id]["items"],
            "pending_only": pending_only,
        }
    else:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "rule_version": state["rule_version"],
            "split": split,
            "questions": [views[qid]["question"] for qid in selected_ids],
            "items": all_items,
            "by_question": views,
            "pending_only": pending_only,
        }
    if output is not None:
        _atomic_write_json(Path(output), payload)
    return payload


def _split_question_ids(
    question_ids: Sequence[str], batch_count: int
) -> list[list[str]]:
    if batch_count < 1:
        raise ValueError("批次数量必须大于 0")
    total = len(question_ids)
    if batch_count > total:
        raise ValueError(
            f"批次数量 {batch_count} 超过题目数量 {total}"
        )
    base, remainder = divmod(total, batch_count)
    batches: list[list[str]] = []
    start = 0
    for index in range(batch_count):
        size = base + (1 if index < remainder else 0)
        batches.append(list(question_ids[start : start + size]))
        start += size
    return batches


def _decision_format_examples(rule_version: str) -> list[dict[str, Any]]:
    checks = {
        "visible_text_only": True,
        "truncation_checked": True,
        "numeric_unit_checked": True,
        "table_header_checked": True,
        "cross_paper_checked": True,
        "equivalent_evidence_checked": True,
    }
    return [
        {
            "review_item_id": "EXAMPLE-NOT-A-REAL-ID-1",
            "status": "supported",
            "facets": ["F1"],
            "quotes": [
                {
                    "facet": "F1",
                    "quote": "从块内正文逐字复制的短引",
                }
            ],
            "rationale": "块内……一句具体说明该短引如何支持 F1，不能使用旧模板句。",
            "rule_version": rule_version,
            "reviewer_id": "codex-ai-reviewer",
            "model": "codex",
            "checks": checks,
            "findings": [],
        },
        {
            "review_item_id": "EXAMPLE-NOT-A-REAL-ID-2",
            "status": "reviewed_no_support",
            "facets": [],
            "quotes": [],
            "rationale": "块内……具体说明为何没有直接支持任何必需要点。",
            "rule_version": rule_version,
            "reviewer_id": "codex-ai-reviewer",
            "model": "codex",
            "checks": checks,
            "findings": [],
        },
    ]


def _batch_readme(
    *,
    split: str,
    output_root: Path,
    state: Mapping[str, Any],
    batch_summaries: Sequence[Mapping[str, Any]],
) -> str:
    lines = [
        "# 正式证据复核盲审批次",
        "",
        f"- 划分：`{split}`",
        f"- 复核规则版本：`{state.get('rule_version')}`",
        f"- 候选池版本：`{state.get('pool_version')}`",
        f"- 复核状态版本：`v{state.get('review_version')}`",
        f"- 批次数量：{len(batch_summaries)}",
        "",
        "## 输入文件",
        "",
        "每个批次目录包含：",
        "",
        "- `batch.json`：该批次全部题目与候选项（不含检索来源、排名、分数与旧结论）。",
        "- `questions/<题号>.json`：单题输入，含 `question` 与 `items`，便于逐题读取。",
        "- `question-ids.json`：该批次题号列表，与其它批次互不重叠。",
        "",
        "| 批次 | 题号范围 | 题目数 | 题块对数 |",
        "|---|---|---:|---:|",
    ]
    for batch in batch_summaries:
        lines.append(
            f"| {batch['batch_id']} | {batch['first_question_id']}～"
            f"{batch['last_question_id']} | {batch['question_count']} | "
            f"{batch['item_count']} |"
        )
    lines.extend(
        [
            "",
            "## 判定规则",
            "",
            "1. 只依据块内可见正文判断，不跨块补全，不引用外部知识补齐。",
            "2. `status` 只能是 `supported` 或 `reviewed_no_support`；"
            "确实无法判定时用 `unresolved`，但 `unresolved` 会阻断冻结，需复核后改为终态。",
            "3. `supported` 必须给出 `facets`（题目必需要点的子集），"
            "并为每个要点给出 `quotes`：`quote` 必须是对应块正文中的连续原文片段，"
            "归一化后长度不少于 4。",
            "4. `reviewed_no_support` 的 `facets` 必须为空数组，`quotes` 可为空。",
            "5. `rationale` 必须写出块内具体依据，长度不少于 6 个归一化字符，"
            "不能使用旧模板句。",
            "6. 不得声称人工复核；`human_review_claimed` 禁止为 true。",
            "7. `checks` 缺省为全部 true；如某项未检查或发现问题，"
            "按实际情况填写布尔值，并在 `findings` 记录"
            "（`type` 取 `missed_label`、`false_positive`、`equivalent_evidence`、"
            "`numeric_unit`、`table_header`、`cross_paper`、`truncated`、`other`）。",
            "8. 每个 `review_item_id` 只输出一条决策；输出为 JSON 数组，"
            "或形如 `{\"decisions\": [...]}` 的对象。",
            "",
            "## 输出格式样例",
            "",
            "见 `decision-format-example.json`。样例中的 `review_item_id` 是占位值，"
            "**禁止直接导入**；请复制结构并替换为输入文件里的真实 `review_item_id`。",
            "",
            "## 导入前校验（不写状态）",
            "",
            "```powershell",
            "E:/Myagent/.venv/Scripts/python.exe -X utf8 -m myagent evidence-review import `",
            f"  --input <批次决策JSON> --output-root {Path(output_root)} `",
            f"  --split {split} --dry-run",
            "```",
            "",
            "校验通过后由汇总方正式导入并生成复核报告。",
            "",
        ]
    )
    return "\n".join(lines)


def export_blind_batches(
    output_root: Path,
    split: str,
    *,
    output_dir: Path,
    batch_count: int = 2,
) -> dict[str, Any]:
    """按题号把盲审视图切分为互不重叠的批次，并写出格式样例。"""
    split = _normalize_split(split)
    state = load_review_state(output_root, split)
    question_ids = sorted(state["questions"])
    batches = _split_question_ids(question_ids, int(batch_count))
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    batch_summaries: list[dict[str, Any]] = []
    seen_item_ids: set[str] = set()
    for index, batch_ids in enumerate(batches, start=1):
        batch_id = f"batch-{index}"
        batch_dir = target / batch_id
        view = export_blind_view(
            output_root, split, question_ids=batch_ids
        )
        batch_payload = {
            "schema_version": SCHEMA_VERSION,
            "rule_version": state["rule_version"],
            "split": split,
            "batch_id": batch_id,
            "batch_count": len(batches),
            "question_ids": batch_ids,
            "questions": view["questions"],
            "by_question": view["by_question"],
        }
        _atomic_write_json(batch_dir / "batch.json", batch_payload)
        _atomic_write_json(batch_dir / "question-ids.json", batch_ids)
        for qid in batch_ids:
            _atomic_write_json(
                batch_dir / "questions" / f"{qid}.json",
                {
                    "question": view["by_question"][qid]["question"],
                    "items": view["by_question"][qid]["items"],
                },
            )
        item_ids = [item["review_item_id"] for item in view["items"]]
        if len(item_ids) != len(set(item_ids)):
            raise ValueError(f"批次 {batch_id} 存在重复 review_item_id")
        duplicate = seen_item_ids & set(item_ids)
        if duplicate:
            raise ValueError(
                f"批次 {batch_id} 与其它批次重叠：{sorted(duplicate)[:5]}"
            )
        seen_item_ids.update(item_ids)
        batch_summaries.append(
            {
                "batch_id": batch_id,
                "batch_dir": str(batch_dir),
                "question_ids": batch_ids,
                "question_count": len(batch_ids),
                "item_count": len(view["items"]),
                "first_question_id": batch_ids[0],
                "last_question_id": batch_ids[-1],
            }
        )
    expected_items = sum(
        len(question["pairs"])
        for question in state["questions"].values()
    )
    if len(seen_item_ids) != expected_items:
        raise ValueError(
            f"批次覆盖不完整：{len(seen_item_ids)} != {expected_items}"
        )
    _atomic_write_json(
        target / "decision-format-example.json",
        _decision_format_examples(str(state["rule_version"])),
    )
    readme = _batch_readme(
        split=split,
        output_root=Path(output_root),
        state=state,
        batch_summaries=batch_summaries,
    )
    (target / "README.md").write_text(
        readme, encoding="utf-8", newline="\n"
    )
    return {
        "split": split,
        "output_dir": str(target),
        "batch_count": len(batches),
        "question_count": len(question_ids),
        "item_count": len(seen_item_ids),
        "batches": batch_summaries,
    }


def _normalize_status(raw_status: Any, facets: Sequence[str]) -> str:
    status = str(raw_status or "").strip().lower()
    aliases = {
        "": STATUS_SUPPORTED if facets else STATUS_REVIEWED_NO_SUPPORT,
        "supported": STATUS_SUPPORTED,
        "ai_reviewed": STATUS_SUPPORTED,
        "reviewed_no_support": STATUS_REVIEWED_NO_SUPPORT,
        "ai_reviewed_empty": STATUS_REVIEWED_NO_SUPPORT,
        "no_support": STATUS_REVIEWED_NO_SUPPORT,
        "empty": STATUS_REVIEWED_NO_SUPPORT,
        "unresolved": STATUS_UNRESOLVED,
        "pending": STATUS_PENDING,
        "undetermined": STATUS_UNRESOLVED,
    }
    if status not in aliases:
        raise ValueError(f"不支持的复核状态：{raw_status}")
    return aliases[status]


def _normalize_facets(
    raw_facets: Any, snapshot: Mapping[str, Any]
) -> list[str]:
    if raw_facets is None:
        return []
    if not isinstance(raw_facets, list) or any(
        not isinstance(item, str) for item in raw_facets
    ):
        raise ValueError("要点必须是字符串列表")
    facets = sorted(set(item.strip() for item in raw_facets if item.strip()))
    allowed = set(snapshot.get("facets", {}))
    unknown = set(facets) - allowed
    if unknown:
        raise ValueError(f"包含未知要点：{sorted(unknown)}")
    return facets


def _is_template_rationale(rationale: str) -> bool:
    normalized = _normalize_match_text(rationale)
    for template in LEGACY_TEMPLATE_RATIONALES:
        if normalized == template or normalized.startswith(f"{template} "):
            return True
    return False


def _is_concrete_rationale(rationale: str) -> bool:
    normalized = _normalize_match_text(rationale)
    if len(normalized) < 6:
        return False
    return not _is_template_rationale(normalized)


def _normalize_quotes(
    decision: Mapping[str, Any],
    *,
    text: str,
    supported_facets: Sequence[str],
    all_facets: set[str],
    strict_supported: bool,
) -> list[dict[str, Any]]:
    return _normalize_quotes_common(
        decision,
        text=text,
        supported_facets=supported_facets,
        all_facets=all_facets,
        strict_supported=strict_supported,
    )


def _normalize_checks(raw_checks: Any) -> dict[str, bool]:
    checks = dict(DEFAULT_CHECKS)
    if raw_checks is None:
        return checks
    if not isinstance(raw_checks, Mapping):
        raise ValueError("checks 必须是对象")
    for key, value in raw_checks.items():
        if key not in checks:
            raise ValueError(f"未知检查字段：{key}")
        if not isinstance(value, bool):
            raise ValueError(f"检查字段必须是布尔值：{key}")
        checks[key] = value
    if checks["visible_text_only"] is not True:
        raise ValueError("复核必须仅依据块内可见正文")
    return checks


def _normalize_findings(raw_findings: Any) -> list[dict[str, Any]]:
    if raw_findings is None:
        return []
    if not isinstance(raw_findings, list):
        raise ValueError("findings 必须是数组")
    findings: list[dict[str, Any]] = []
    for item in raw_findings:
        if isinstance(item, str):
            finding = {"type": "other", "detail": item.strip()}
        elif isinstance(item, Mapping):
            finding = {
                "type": str(item.get("type", "other")).strip(),
                "detail": str(item.get("detail", "")).strip(),
            }
        else:
            raise ValueError("findings 条目必须是字符串或对象")
        if finding["type"] not in ISSUE_TYPES:
            raise ValueError(f"未知检查发现类型：{finding['type']}")
        if not finding["detail"]:
            raise ValueError("检查发现必须填写具体说明")
        findings.append(finding)
    return findings


def _normalize_adjudication(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError("adjudication 必须是对象")
    if raw.get("reread_original_text") is not True:
        raise ValueError("冲突裁决必须重新阅读原文并设置 reread_original_text=true")
    rationale = str(raw.get("rationale", "")).strip()
    if not _is_concrete_rationale(rationale):
        raise ValueError("冲突裁决必须记录具体理由")
    normalized = dict(raw)
    normalized["reread_original_text"] = True
    normalized["rationale"] = rationale
    return normalized


def _normalize_decision(
    decision: Mapping[str, Any],
    *,
    question_id: str,
    chunk_id: str,
    snapshot: Mapping[str, Any],
    text: str,
    review_item_id: str,
    default_reviewer_id: str,
    default_model: str,
    rule_version: str,
    timestamp: str,
) -> dict[str, Any]:
    raw_facets = decision.get("facets", [])
    facets = _normalize_facets(raw_facets, snapshot)
    status = _normalize_status(decision.get("status"), facets)
    if status == STATUS_SUPPORTED and not facets:
        raise ValueError("支持项必须至少包含一个要点")
    if status != STATUS_SUPPORTED and facets:
        raise ValueError("非支持项不能填写支持要点")

    rationale = str(decision.get("rationale", "")).strip()
    if not _is_concrete_rationale(rationale):
        if _is_template_rationale(rationale):
            raise ValueError("理由不能使用旧模板句，必须写出块内具体依据")
        raise ValueError("必须填写具体复核理由")

    all_facets = set(snapshot.get("facets", {}))
    quotes = _normalize_quotes(
        decision,
        text=text,
        supported_facets=facets,
        all_facets=all_facets,
        strict_supported=status == STATUS_SUPPORTED,
    )
    checks = _normalize_checks(decision.get("checks"))
    findings = _normalize_findings(decision.get("findings"))
    adjudication = _normalize_adjudication(decision.get("adjudication"))
    conflict = decision.get("conflict")
    if isinstance(conflict, str):
        conflict = conflict.strip() or None
    elif conflict is not None and not isinstance(conflict, Mapping):
        conflict = {"type": str(conflict).strip() or "unspecified"}

    if decision.get("human_review_claimed") is True:
        raise ValueError("AI 复核不得声称人工复核")

    decision_rule_version = str(
        decision.get("rule_version")
        or decision.get("prompt_version")
        or rule_version
    ).strip()
    if decision_rule_version != rule_version:
        raise ValueError(
            f"规则版本不一致：{decision_rule_version} != {rule_version}"
        )
    reviewer_id = str(
        decision.get("reviewer_id") or default_reviewer_id
    ).strip()
    if not reviewer_id:
        raise ValueError("必须填写 reviewer_id")
    model = str(decision.get("model") or default_model).strip()
    reviewed_at = str(decision.get("reviewed_at") or timestamp).strip()

    return {
        "status": status,
        "facets": facets,
        "quotes": quotes,
        "rationale": rationale,
        "checks": checks,
        "findings": findings,
        "review_source": "new_ai_review",
        "reviewer_id": reviewer_id,
        "reviewer_kind": "ai_agent",
        "model": model,
        "prompt_version": decision_rule_version,
        "rule_version": decision_rule_version,
        "reviewed_at": reviewed_at,
        "human_review_claimed": False,
        "blind_review": {
            "visible_fields_only": True,
            "hidden_fields": list(BLIND_HIDDEN_FIELDS),
            "blind_item_alias": review_item_id,
        },
        "text_sha256": _text_sha256(text),
        "conflict": deepcopy(conflict),
        "adjudication": adjudication,
    }


def _review_core(payload: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: deepcopy(payload.get(key))
        for key in (
            "status",
            "facets",
            "quotes",
            "rationale",
            "checks",
            "findings",
            "reviewer_id",
            "model",
            "prompt_version",
            "rule_version",
            "conflict",
            "adjudication",
            "review_source",
        )
    }


def _decision_input_fingerprint(
    key: tuple[str, str], raw_decision: Mapping[str, Any]
) -> str:
    comparable = {
        field: deepcopy(raw_decision.get(field))
        for field in (
            "status",
            "facets",
            "quotes",
            "facet_quotes",
            "rationale",
            "checks",
            "findings",
            "reviewer_id",
            "model",
            "prompt_version",
            "rule_version",
            "conflict",
            "adjudication",
        )
    }
    comparable["question_id"] = key[0]
    comparable["chunk_id"] = key[1]
    return _canonical_sha256(comparable)


def import_review_decisions(
    output_root: Path,
    split: str,
    decisions: Sequence[Mapping[str, Any]],
    *,
    reviewer_id: str = "codex-ai-reviewer",
    model: str = "codex",
    rule_version: str = RULE_VERSION,
    now: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """导入逐项 AI 复核决策；重复项只计一次，冲突更新要求再读裁决。

    ``dry_run=True`` 时按同样规则完整校验并汇总变化，但不写回状态文件。
    """
    split = _normalize_split(split)
    output_root = Path(output_root)
    state = load_review_state(output_root, split)
    if state.get("rule_version") != rule_version:
        raise ValueError("复核规则版本与状态不一致")
    pool = _load_pool_for_state(state)
    _, pair_metadata, item_index = _question_and_pair_maps(state, pool)
    timestamp = _now(now)

    seen: dict[tuple[str, str], str] = {}
    batches: list[dict[str, Any]] = []
    changed = 0
    unchanged = 0
    duplicate_ignored = 0

    for raw in decisions:
        if not isinstance(raw, Mapping):
            raise ValueError("复核决策必须是对象数组")
        raw_review_item_id = str(raw.get("review_item_id", "")).strip()
        raw_question_id = str(raw.get("question_id", "")).strip()
        raw_chunk_id = str(raw.get("chunk_id", "")).strip()
        if raw_review_item_id:
            if raw_review_item_id not in item_index:
                raise ValueError(
                    f"盲审 ID 不在当前复核集合：{raw_review_item_id}"
                )
            question_id, chunk_id = item_index[raw_review_item_id]
            if raw_question_id and raw_question_id != question_id:
                raise ValueError(
                    f"盲审 ID 与题号不匹配：{raw_review_item_id}"
                )
            if raw_chunk_id and raw_chunk_id != chunk_id:
                raise ValueError(
                    f"盲审 ID 与块 ID 不匹配：{raw_review_item_id}"
                )
        else:
            if not raw_question_id or not raw_chunk_id:
                raise ValueError("复核决策必须提供 review_item_id 或 question_id+chunk_id")
            question_id, chunk_id = raw_question_id, raw_chunk_id
            if (question_id, chunk_id) not in pair_metadata:
                raise ValueError(
                    f"题块对不在当前复核集合：{question_id}/{chunk_id}"
                )

        key = (question_id, chunk_id)
        fingerprint = _decision_input_fingerprint(key, raw)
        if key in seen:
            if seen[key] != fingerprint:
                raise ValueError(
                    f"同一题块对在同一批中出现冲突决策：{question_id}/{chunk_id}"
                )
            duplicate_ignored += 1
            continue
        seen[key] = fingerprint

        question_state = state["questions"][question_id]
        pair_state = question_state["pairs"][chunk_id]
        pair = pair_metadata[key]
        normalized = _normalize_decision(
            raw,
            question_id=question_id,
            chunk_id=chunk_id,
            snapshot=question_state["question_snapshot"],
            text=str(pair["text"]),
            review_item_id=pair_state["review_item_id"],
            default_reviewer_id=reviewer_id,
            default_model=model,
            rule_version=rule_version,
            timestamp=timestamp,
        )
        normalized["reviewed_at"] = str(
            raw.get("reviewed_at") or timestamp
        ).strip()

        existing_review = pair_state.get("review")
        existing_status = pair_state.get("review_status", STATUS_PENDING)
        is_same = False
        if existing_review is not None and existing_status != STATUS_STALE:
            compare_existing = deepcopy(existing_review)
            compare_new = deepcopy(normalized)
            if "reviewed_at" not in raw and compare_existing.get("reviewed_at"):
                compare_new["reviewed_at"] = compare_existing["reviewed_at"]
            is_same = (
                _canonical_sha256(_review_core(compare_existing))
                == _canonical_sha256(_review_core(compare_new))
            )
        if is_same:
            unchanged += 1
            continue

        if (
            existing_review is not None
            and existing_status != STATUS_STALE
            and normalized.get("adjudication") is None
        ):
            raise ValueError(
                "更新已有复核必须提供 adjudication（再读原文后的裁决理由）"
            )

        previous_review = deepcopy(existing_review)
        if existing_status == STATUS_STALE and existing_review is not None:
            pair_state.setdefault("history", []).append(
                {
                    "event": "superseded_stale_review",
                    "at": timestamp,
                    "previous_review": previous_review,
                    "stale_reason": deepcopy(pair_state.get("stale_reason")),
                }
            )
        event_name = (
            "review_updated"
            if existing_review is not None and existing_status != STATUS_STALE
            else "review_imported"
        )
        state["sequence"] = int(state.get("sequence", 0)) + 1
        pair_state["review"] = normalized
        pair_state["review_status"] = normalized["status"]
        pair_state["stale_reason"] = None
        pair_state.setdefault("history", []).append(
            {
                "event": event_name,
                "sequence": state["sequence"],
                "at": timestamp,
                "status": normalized["status"],
                "facets": list(normalized["facets"]),
                "reviewer_id": normalized["reviewer_id"],
                "previous_review": previous_review,
                "adjudication": deepcopy(normalized.get("adjudication")),
            }
        )
        changed += 1
        batches.append(
            {
                "question_id": question_id,
                "chunk_id": chunk_id,
                "status": normalized["status"],
                "event": event_name,
            }
        )

    if changed:
        state["review_version"] = int(state.get("review_version", 1)) + 1
        state["updated_at"] = timestamp
        state.setdefault("events", []).append(
            {
                "event": "decisions_imported",
                "review_version": state["review_version"],
                "at": timestamp,
                "processed": len(seen),
                "changed": changed,
                "unchanged": unchanged,
                "duplicate_ignored": duplicate_ignored,
            }
        )
        if not dry_run:
            _persist_state(output_root, state)

    counts = _summarize_state(state)
    return {
        "split": split,
        "processed": len(seen),
        "changed": changed,
        "unchanged": unchanged,
        "duplicate_ignored": duplicate_ignored,
        "counts": counts,
        "review_version": state["review_version"],
        "pool_version": state["pool_version"],
        "changed_items": batches,
        "dry_run": bool(dry_run),
    }


def _normalize_legacy_quotes(
    decision: Mapping[str, Any],
    text: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    quotes: list[dict[str, Any]] = []
    errors: list[str] = []
    facet_quotes = decision.get("facet_quotes")
    if isinstance(facet_quotes, Mapping):
        for facet, value in facet_quotes.items():
            for item in value if isinstance(value, list) else [value]:
                quotes.append({"facet": str(facet), "quote": str(item).strip()})
    raw_quotes = decision.get("quotes")
    if isinstance(raw_quotes, list):
        for item in raw_quotes:
            if isinstance(item, str):
                quotes.append({"facet": None, "quote": item.strip()})
            elif isinstance(item, Mapping):
                quotes.append(
                    {
                        "facet": item.get("facet"),
                        "quote": str(item.get("quote", "")).strip(),
                    }
                )
    normalized_text = _normalize_match_text(text)
    valid: list[dict[str, Any]] = []
    for quote in quotes:
        quote_text = str(quote.get("quote", "")).strip()
        if not quote_text:
            continue
        normalized_quote = _normalize_match_text(quote_text)
        if normalized_quote not in normalized_text:
            errors.append("quote_not_visible_in_chunk")
            continue
        valid.append({"facet": quote.get("facet"), "quote": quote_text})
    return valid, errors


def audit_legacy_annotations(
    pool_root: Path,
    *,
    output_root: Path | None = None,
    split: str | None = None,
    rule_version: str = RULE_VERSION,
) -> dict[str, Any]:
    """逐项审计旧标注，判断哪些记录可复用；初筛沿用不能充当逐项复核。"""
    pool_root = Path(pool_root)
    pool, _ = _load_pool(pool_root)
    annotation_path = _find_annotation_path(pool_root)
    if annotation_path is None:
        raise FileNotFoundError(f"未找到源标注快照：{pool_root}")
    annotations = _read_annotations(annotation_path)
    assert annotations is not None
    if annotations.get("pool_version") and annotations.get(
        "pool_version"
    ) != pool["pool_version"]:
        raise ValueError("源标注快照与候选池版本不一致")

    decisions_path = pool_root / "agent_review_decisions.json"
    legacy_decisions: dict[tuple[str, str], dict[str, Any]] = {}
    if decisions_path.is_file():
        raw_decisions = _read_json(decisions_path, "旧逐项决策")
        for item in raw_decisions.get("decisions", []):
            if not isinstance(item, Mapping):
                continue
            qid = str(item.get("question_id", "")).strip()
            cid = str(item.get("chunk_id", "")).strip()
            if qid and cid:
                legacy_decisions[(qid, cid)] = dict(item)

    selected = _prepare_selected_questions(
        pool, _normalize_split(split)
    ) if split is not None else {
        qid: {
            **question,
            "pairs": question["pairs"],
        }
        for qid, question in _prepare_all_questions(pool).items()
    }

    items: list[dict[str, Any]] = []
    failure_counts: Counter[str] = Counter()
    counts = {
        "total_pairs": 0,
        "legacy_screen_accepted": 0,
        "legacy_adjudicated": 0,
        "missing_legacy_records": 0,
        "reusable": 0,
        "new_review_required": 0,
    }

    for question_id in sorted(selected):
        question = selected[question_id]
        snapshot = _question_snapshot(question)
        annotation_question = annotations["questions"].get(question_id, {})
        reviewed_pool = annotation_question.get("reviewed_pool", {})
        provenance = annotation_question.get("reviewed_provenance", {})
        for chunk_id in sorted(question["pairs"]):
            pair = question["pairs"][chunk_id]
            counts["total_pairs"] += 1
            prov = provenance.get(chunk_id, {})
            final = prov.get("final") if isinstance(prov, Mapping) else {}
            if not isinstance(final, Mapping):
                final = {}
            ann_source = str(final.get("source", "")).strip()
            if chunk_id in reviewed_pool:
                ann_facets = sorted(str(item) for item in reviewed_pool[chunk_id])
            else:
                ann_facets = sorted(
                    str(item) for item in final.get("facets", [])
                )
            legacy_decision = legacy_decisions.get((question_id, chunk_id))
            failure_codes: list[str] = []
            failure_details: list[str] = []

            if ann_source.startswith("ai_agent_screen_accepted"):
                category = "screen_accepted"
                counts["legacy_screen_accepted"] += 1
                failure_codes.append("screen_accepted_not_item_review")
                failure_details.append(
                    "旧记录沿用初筛结果，未提供逐项块内判定，不能充当逐项复核。"
                )
            elif legacy_decision is not None or ann_source.startswith(
                "ai_agent_adjudicated"
            ):
                category = "adjudicated"
                if not ann_source.startswith("ai_agent_adjudicated"):
                    failure_codes.append("annotation_source_not_adjudicated")
                    failure_details.append(
                        f"标注来源不是逐项复核：{ann_source or '缺失'}"
                    )
                if legacy_decision is None:
                    counts["missing_legacy_records"] += 1
                    failure_codes.append("missing_item_review_decision")
                    failure_details.append("缺少对应的旧逐项决策记录。")
                else:
                    counts["legacy_adjudicated"] += 1
                    decision_facets = sorted(
                        str(item)
                        for item in legacy_decision.get("facets", [])
                    )
                    if decision_facets != ann_facets:
                        failure_codes.append("facets_mismatch_with_annotation")
                        failure_details.append(
                            "旧逐项决策与标注快照的要点集合不一致。"
                        )
                    decision_rule = str(
                        legacy_decision.get("rule_version", "")
                    ).strip()
                    if not decision_rule:
                        failure_codes.append("missing_rule_version")
                        failure_details.append("旧记录缺少规则版本。")
                    elif decision_rule != rule_version:
                        failure_codes.append("rule_version_mismatch")
                        failure_details.append(
                            f"旧规则版本 {decision_rule} 与当前 {rule_version} 不一致。"
                        )
                    blind = legacy_decision.get("blind_review")
                    if (
                        not isinstance(blind, Mapping)
                        or blind.get("visible_fields_only") is not True
                        or not REQUIRED_BLIND_HIDDEN_FIELDS.issubset(
                            set(blind.get("hidden_fields", []))
                        )
                    ):
                        failure_codes.append("missing_blind_attestation")
                        failure_details.append(
                            "旧记录未声明仅使用盲审可见字段并隐藏检索来源、排名、分数、先前结论与标准块映射。"
                        )
                    decision_text_sha = str(
                        legacy_decision.get("text_sha256", "")
                    ).strip()
                    if not decision_text_sha:
                        failure_codes.append("missing_text_hash_attestation")
                        failure_details.append("旧记录未绑定所复核正文的摘要。")
                    elif decision_text_sha != pair["text_sha256"]:
                        failure_codes.append("text_hash_mismatch")
                        failure_details.append("旧记录所绑定正文摘要与当前块不一致。")
                    rationale = str(
                        legacy_decision.get("rationale", "")
                    ).strip()
                    if _is_template_rationale(rationale):
                        failure_codes.append("template_rationale")
                        failure_details.append("旧理由为模板句，缺少块内具体依据。")
                    elif not _is_concrete_rationale(rationale):
                        failure_codes.append("missing_concrete_rationale")
                        failure_details.append("旧记录缺少可核验的具体理由。")
                    valid_quotes, quote_errors = _normalize_legacy_quotes(
                        legacy_decision, str(pair["text"])
                    )
                    if not valid_quotes and not quote_errors:
                        failure_codes.append("missing_quotes")
                        failure_details.append("旧记录未提供块内短引。")
                    for error_code in sorted(set(quote_errors)):
                        failure_codes.append(error_code)
                        failure_details.append("旧记录短引在块内不可见。")
                    if ann_facets:
                        covered = {
                            quote.get("facet")
                            for quote in valid_quotes
                            if quote.get("facet") in ann_facets
                        }
                        if not set(ann_facets).issubset(covered):
                            failure_codes.append("missing_facet_quotes")
                            failure_details.append(
                                "旧记录的支持要点缺少逐要点短引。"
                            )
                    if legacy_decision.get("human_review_claimed") is True:
                        failure_codes.append("human_review_claimed")
                        failure_details.append(
                            "旧记录声称人工复核，不能作为本次 AI 复核复用。"
                        )
            else:
                category = "missing"
                counts["missing_legacy_records"] += 1
                failure_codes.append("missing_item_review_decision")
                failure_details.append("缺少旧逐项复核记录。")

            reusable = category == "adjudicated" and not failure_codes
            if reusable:
                counts["reusable"] += 1
            else:
                counts["new_review_required"] += 1
            for code in sorted(set(failure_codes)):
                failure_counts[code] += 1
            items.append(
                {
                    "question_id": question_id,
                    "chunk_id": chunk_id,
                    "review_item_id": evidence_item_id(question_id, chunk_id),
                    "text_sha256": pair["text_sha256"],
                    "legacy_source": ann_source or "missing",
                    "legacy_category": category,
                    "legacy_facets": ann_facets,
                    "legacy_rationale": (
                        str(legacy_decision.get("rationale", ""))
                        if legacy_decision is not None
                        else str(final.get("rationale", ""))
                    ),
                    "legacy_rule_version": (
                        legacy_decision.get("rule_version")
                        if legacy_decision is not None
                        else None
                    ),
                    "has_legacy_decision": legacy_decision is not None,
                    "reusable": reusable,
                    "new_review_required": not reusable,
                    "failure_codes": sorted(set(failure_codes)),
                    "failure_details": failure_details,
                }
            )

    annotation_version = int(annotations.get("annotation_version", 0))
    payload = {
        "schema_version": SCHEMA_VERSION,
        "rule_version": rule_version,
        "split": split,
        "source_pool_version": pool["pool_version"],
        "source_annotation_version": annotation_version,
        "source_annotation_path": _path_to_record(annotation_path),
        "source_annotation_sha256": _canonical_sha256(annotations),
        "source_legacy_decisions_path": _path_to_record(decisions_path)
        if decisions_path.is_file()
        else None,
        "human_review_claimed": False,
        "summary": {
            **counts,
            "failure_counts": dict(sorted(failure_counts.items())),
        },
        "items": items,
    }
    if output_root is not None:
        target_split = (
            _normalize_split(split)
            if split is not None
            else _infer_common_split(pool)
        )
        split_dir = _split_dir(Path(output_root), target_split)
        split_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(split_dir / LEGACY_AUDIT_FILENAME, payload)
    return payload


def _prepare_all_questions(
    pool: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for source_id, question in pool["questions"].items():
        question_id = str(question.get("question_id", source_id)).strip()
        pairs: dict[str, dict[str, Any]] = {}
        for chunk_id, pair in question["pairs"].items():
            pair = dict(pair)
            text = str(pair.get("text", ""))
            pair["text"] = text
            pair["text_sha256"] = _text_sha256(text)
            pair["pair_identity_sha256"] = _pair_identity_sha256(
                pair, text_sha=pair["text_sha256"]
            )
            pairs[str(chunk_id)] = pair
        snapshot = _question_snapshot(question)
        result[question_id] = {
            **question,
            "question_id": question_id,
            "question_snapshot": snapshot,
            "question_identity_sha256": _question_identity_sha256(
                question_id, snapshot
            ),
            "pairs": pairs,
        }
    return result


def _infer_common_split(pool: Mapping[str, Any]) -> str:
    splits = {
        _normalize_split(str(question.get("split", "")))
        for question in pool["questions"].values()
        if str(question.get("split", "")).strip()
    }
    if len(splits) != 1:
        raise ValueError("候选池包含多个划分，请显式指定 split")
    return next(iter(splits))


def apply_reusable_legacy_reviews(
    output_root: Path,
    split: str,
    *,
    pool_root: Path,
    audit: Mapping[str, Any] | None = None,
    now: str | None = None,
) -> dict[str, Any]:
    """只复用通过合规审计的旧逐项记录，其余保持待审。"""
    split = _normalize_split(split)
    output_root = Path(output_root)
    pool_root = Path(pool_root)
    state = load_review_state(output_root, split)
    if audit is None:
        audit_path = _split_dir(output_root, split) / LEGACY_AUDIT_FILENAME
        if audit_path.is_file():
            audit = _read_json(audit_path, "旧记录审计")
        else:
            audit = audit_legacy_annotations(
                pool_root, output_root=output_root, split=split
            )
    reusable_items = {
        (item["question_id"], item["chunk_id"]): item
        for item in audit.get("items", [])
        if item.get("reusable") is True
    }
    decisions_path = pool_root / "agent_review_decisions.json"
    legacy_decisions: dict[tuple[str, str], dict[str, Any]] = {}
    if decisions_path.is_file():
        raw_decisions = _read_json(decisions_path, "旧逐项决策")
        for item in raw_decisions.get("decisions", []):
            if not isinstance(item, Mapping):
                continue
            key = (
                str(item.get("question_id", "")).strip(),
                str(item.get("chunk_id", "")).strip(),
            )
            legacy_decisions[key] = dict(item)

    pool = _load_pool_for_state(state)
    timestamp = _now(now)
    reused = 0
    skipped_existing = 0

    for key, audit_item in reusable_items.items():
        question_id, chunk_id = key
        question_state = state["questions"].get(question_id)
        if question_state is None or chunk_id not in question_state["pairs"]:
            skipped_existing += 1
            continue
        pair_state = question_state["pairs"][chunk_id]
        if pair_state.get("review_status") not in {STATUS_PENDING, STATUS_STALE}:
            skipped_existing += 1
            continue
        legacy = legacy_decisions.get(key)
        if legacy is None:
            continue
        pair = pool["questions"][question_id]["pairs"][chunk_id]
        snapshot = question_state["question_snapshot"]
        facets = _normalize_facets(legacy.get("facets", []), snapshot)
        status = STATUS_SUPPORTED if facets else STATUS_REVIEWED_NO_SUPPORT
        valid_quotes, _ = _normalize_legacy_quotes(legacy, str(pair["text"]))
        normalized_review = {
            "status": status,
            "facets": facets,
            "quotes": valid_quotes,
            "rationale": str(legacy.get("rationale", "")).strip(),
            "checks": _normalize_checks(legacy.get("checks")),
            "findings": _normalize_findings(legacy.get("findings")),
            "review_source": "reused_legacy",
            "reviewer_id": str(legacy.get("reviewer_id") or "legacy-ai"),
            "reviewer_kind": "ai_agent",
            "model": str(legacy.get("model", "")),
            "prompt_version": str(
                legacy.get("prompt_version")
                or legacy.get("rule_version")
                or state["rule_version"]
            ),
            "rule_version": str(legacy.get("rule_version")),
            "reviewed_at": str(legacy.get("reviewed_at") or timestamp),
            "human_review_claimed": False,
            "blind_review": deepcopy(legacy.get("blind_review")),
            "text_sha256": str(pair["text_sha256"]),
            "conflict": deepcopy(legacy.get("conflict")),
            "adjudication": deepcopy(legacy.get("adjudication")),
        }
        state["sequence"] = int(state.get("sequence", 0)) + 1
        pair_state["review"] = normalized_review
        pair_state["review_status"] = status
        pair_state["stale_reason"] = None
        pair_state.setdefault("history", []).append(
            {
                "event": "legacy_review_reused",
                "sequence": state["sequence"],
                "at": timestamp,
                "status": status,
                "facets": list(facets),
                "audit_failure_codes": list(audit_item.get("failure_codes", [])),
            }
        )
        reused += 1

    if reused:
        state["review_version"] = int(state.get("review_version", 1)) + 1
        state["updated_at"] = timestamp
        state.setdefault("events", []).append(
            {
                "event": "reusable_legacy_applied",
                "review_version": state["review_version"],
                "at": timestamp,
                "reused": reused,
                "skipped_existing": skipped_existing,
            }
        )
        _persist_state(output_root, state)
    return {
        "split": split,
        "reused": reused,
        "skipped_existing": skipped_existing,
        "review_version": state["review_version"],
        "counts": _summarize_state(state),
    }


def _load_base_v2_facets(
    output_root: Path,
    split: str,
    state: Mapping[str, Any],
) -> dict[tuple[str, str], list[str]]:
    audit_path = _split_dir(output_root, split) / LEGACY_AUDIT_FILENAME
    if audit_path.is_file():
        audit = _read_json(audit_path, "旧记录审计")
        return {
            (item["question_id"], item["chunk_id"]): list(
                item.get("legacy_facets", [])
            )
            for item in audit.get("items", [])
        }
    pool_root = _record_to_path(str(state["source_pool_root"]))
    annotation_path = _find_annotation_path(pool_root)
    annotations = _read_annotations(annotation_path)
    if annotations is None:
        return {}
    result: dict[tuple[str, str], list[str]] = {}
    for question_id, question in annotations.get("questions", {}).items():
        reviewed_pool = question.get("reviewed_pool", {})
        for chunk_id, facets in reviewed_pool.items():
            result[(question_id, chunk_id)] = sorted(str(item) for item in facets)
    return result


def _resolve_proposal_target(
    raw: Mapping[str, Any],
    state: Mapping[str, Any],
) -> tuple[str, str]:
    question_id = str(raw.get("question_id", "")).strip()
    chunk_id = str(raw.get("chunk_id", "")).strip()
    review_item_id = str(raw.get("review_item_id", "")).strip()
    if review_item_id:
        for qid, question in state["questions"].items():
            for cid, pair in question["pairs"].items():
                if pair["review_item_id"] == review_item_id:
                    if question_id and question_id != qid:
                        raise ValueError("等价证据盲审 ID 与题号不匹配")
                    if chunk_id and chunk_id != cid:
                        raise ValueError("等价证据盲审 ID 与块 ID 不匹配")
                    return qid, cid
        raise ValueError(f"等价证据盲审 ID 不在当前复核集合：{review_item_id}")
    if not question_id or not chunk_id:
        raise ValueError("等价证据必须提供 question_id+chunk_id 或 review_item_id")
    return question_id, chunk_id


def _normalize_proposal_quote(raw: Mapping[str, Any]) -> str:
    value = raw.get("quote")
    if isinstance(value, str) and value.strip():
        return value.strip()
    if "quote" in raw and value is not None:
        raise ValueError("等价证据提案 quote 必须是非空字符串")
    quotes = raw.get("quotes")
    if isinstance(quotes, list) and quotes:
        first = quotes[0]
        if isinstance(first, str) and first.strip():
            return first.strip()
        if (
            isinstance(first, Mapping)
            and isinstance(first.get("quote"), str)
            and first["quote"].strip()
        ):
            return str(first["quote"]).strip()
    raise ValueError("等价证据提案必须提供块内短引 quote")


def _proposal_semantic_payload(proposal: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: deepcopy(proposal.get(key))
        for key in (
            "question_id",
            "chunk_id",
            "review_item_id",
            "proposed_facets",
            "base_v2_facets",
            "quote",
            "quote_sha256",
            "rationale",
            "source_review_version",
            "base_pool_version",
            "base_annotation_version",
            "status",
            "confirmed_case_ref",
            "in_current_pool",
            "candidate_origin",
            "chunk_text_sha256",
        )
    }


def _resolve_state_question_root(
    state: Mapping[str, Any], question_root: Path | None
) -> Path | None:
    if question_root is not None:
        return Path(question_root)
    value = state.get("question_root")
    return _record_to_path(str(value)) if value else None


def _resolve_state_chunks(
    state: Mapping[str, Any],
    chunks: Sequence[Mapping[str, Any]] | Path | None,
) -> Sequence[Mapping[str, Any]] | Path | None:
    if chunks is not None:
        return chunks
    value = state.get("chunks_path")
    return _record_to_path(str(value)) if value else None


def _question_snapshot_from_bank(
    question_id: str, question: Mapping[str, Any]
) -> dict[str, Any]:
    _validate_question_text_fields(question, f"题库题目 {question_id}")
    facets = question.get("facets")
    if not isinstance(facets, Mapping) or not facets:
        raise ValueError(f"题库题目 {question_id} 缺少要点定义")
    return {
        "id": question_id,
        "type": str(question.get("type", "")),
        "question": str(question["question"]),
        "facets": deepcopy(dict(facets)),
        "paper_ids": list(question.get("paper_ids") or []),
        "paper_hint": question.get("paper_hint"),
        "version": int(question.get("version", 1)),
    }


def _validate_chunk_text(chunk: Mapping[str, Any], chunk_id: str) -> tuple[str, str]:
    text = str(chunk.get("text", ""))
    if not text:
        raise ValueError(f"块库缺少块正文：{chunk_id}")
    actual_sha = _text_sha256(text)
    declared_sha = str(chunk.get("text_sha256", "")).strip()
    if declared_sha and declared_sha != actual_sha:
        raise ValueError(f"块库正文摘要不匹配：{chunk_id}")
    return text, actual_sha


def _validate_proposal_quote(quote: str, text: str) -> None:
    normalized_quote = _normalize_match_text(quote)
    if len(normalized_quote) < 4:
        raise ValueError(f"等价证据短引过短，无法核验：{quote}")
    if normalized_quote not in _normalize_match_text(text):
        raise ValueError(f"等价证据短引在块内不可见：{quote}")


def add_equivalent_evidence_proposals(
    output_root: Path,
    split: str,
    proposals: Sequence[Mapping[str, Any]],
    *,
    reviewer_id: str = "codex-ai-reviewer",
    confirmed_cases: Sequence[Mapping[str, Any]] | None = None,
    question_root: Path | None = None,
    chunks: Sequence[Mapping[str, Any]] | Path | None = None,
    now: str | None = None,
) -> dict[str, Any]:
    """保存可追溯的等价证据提案 sidecar，不修改源候选池或 v2 快照。"""
    split = _normalize_split(split)
    output_root = Path(output_root)
    state = load_review_state(output_root, split)
    pool = _load_pool_for_state(state)
    _, pair_metadata, _ = _question_and_pair_maps(state, pool)
    v2_map = _load_base_v2_facets(output_root, split, state)
    split_dir = _split_dir(output_root, split)
    store_path = split_dir / PROPOSALS_FILENAME
    if store_path.is_file():
        store = _read_json(store_path, "等价证据提案")
    else:
        store = {
            "schema_version": SCHEMA_VERSION,
            "rule_version": state["rule_version"],
            "split": split,
            "version": 0,
            "human_review_claimed": False,
            "proposals": [],
            "ignored_proposals": [],
        }
    timestamp = _now(now)
    confirmed_map: dict[tuple[str, str], Mapping[str, Any]] = {}
    if confirmed_cases is not None:
        for case in confirmed_cases:
            if not isinstance(case, Mapping):
                raise ValueError("已确认判例必须是对象数组")
            key = (
                str(case.get("question_id", "")).strip(),
                str(case.get("chunk_id", "")).strip(),
            )
            if not key[0] or not key[1]:
                raise ValueError("已确认判例缺少 question_id 或 chunk_id")
            confirmed_map[key] = case

    existing = {
        (item["question_id"], item["chunk_id"]): deepcopy(item)
        for item in store.get("proposals", [])
        if isinstance(item, Mapping)
        and str(item.get("question_id", "")).strip()
        and str(item.get("chunk_id", "")).strip()
    }
    ignored_map: dict[tuple[str, str], dict[str, Any]] = {
        (
            str(item.get("question_id", "")).strip(),
            str(item.get("chunk_id", "")).strip(),
        ): deepcopy(dict(item))
        for item in store.get("ignored_proposals", [])
        if isinstance(item, Mapping)
        and str(item.get("question_id", "")).strip()
        and str(item.get("chunk_id", "")).strip()
    }
    candidate_map = deepcopy(existing)
    resolved_question_root = _resolve_state_question_root(state, question_root)
    resolved_chunks = _resolve_state_chunks(state, chunks)
    question_bank: dict[str, dict[str, Any]] | None = None
    chunk_index: dict[str, dict[str, Any]] | None = None

    def load_question_bank() -> dict[str, dict[str, Any]]:
        nonlocal question_bank
        if question_bank is None:
            if resolved_question_root is None:
                raise ValueError("池外提案需要题库目录才能校验题目")
            question_bank = _load_question_bank(resolved_question_root)
        return question_bank

    def load_chunk_index() -> dict[str, dict[str, Any]]:
        nonlocal chunk_index
        if chunk_index is None:
            if resolved_chunks is None:
                raise ValueError("池外提案需要块库才能校验块正文")
            loaded = _load_chunk_records(resolved_chunks)
            assert loaded is not None
            chunk_index = loaded
        return chunk_index

    for raw in proposals:
        if not isinstance(raw, Mapping):
            raise ValueError("等价证据提案必须是对象数组")
        question_id, chunk_id = _resolve_proposal_target(raw, state)
        in_current_pool = (
            question_id in state["questions"]
            and chunk_id in state["questions"][question_id]["pairs"]
        )
        if in_current_pool:
            snapshot = state["questions"][question_id]["question_snapshot"]
            text = str(pair_metadata[(question_id, chunk_id)]["text"])
            text_digest = _text_sha256(text)
            review_item_id = state["questions"][question_id]["pairs"][chunk_id][
                "review_item_id"
            ]
        else:
            bank = load_question_bank()
            bank_question = bank.get(question_id)
            if bank_question is None:
                raise ValueError(f"等价证据提案引用了题库外题目：{question_id}")
            bank_split = str(bank_question.get("split", "")).strip().lower()
            if bank_split != split:
                ignored_map[(question_id, chunk_id)] = {
                    "question_id": question_id,
                    "chunk_id": chunk_id,
                    "reason": "other_split",
                    "split": bank_split,
                }
                continue
            chunk = load_chunk_index().get(chunk_id)
            if chunk is None:
                raise ValueError(f"等价证据提案引用了块库外块：{chunk_id}")
            snapshot = _question_snapshot_from_bank(
                question_id, bank_question
            )
            text, text_digest = _validate_chunk_text(chunk, chunk_id)
            declared_chunk_sha = str(
                raw.get("chunk_text_sha256", "")
            ).strip()
            if declared_chunk_sha and declared_chunk_sha != text_digest:
                raise ValueError(
                    f"等价证据提案的块正文摘要不匹配：{chunk_id}"
                )
            review_item_id = None
        proposed_facets = _normalize_facets(
            raw.get("proposed_facets", raw.get("facets", [])), snapshot
        )
        if not proposed_facets:
            raise ValueError("等价证据提案必须给出至少一个支持要点")
        quote = _normalize_proposal_quote(raw)
        _validate_proposal_quote(quote, text)
        rationale = str(raw.get("rationale", "")).strip()
        if not _is_concrete_rationale(rationale):
            raise ValueError("等价证据提案必须填写具体理由")
        review_owner = str(
            raw.get("reviewer_id") or reviewer_id
        ).strip()
        if not review_owner:
            raise ValueError("等价证据提案必须填写 reviewer_id")
        if raw.get("human_review_claimed") is True:
            raise ValueError("等价证据提案不得声称人工复核")
        if in_current_pool:
            base_v2_facets = sorted(
                str(item)
                for item in raw.get(
                    "base_v2_facets", v2_map.get((question_id, chunk_id), [])
                )
            )
        else:
            base_v2_facets = []
        key = (question_id, chunk_id)
        existing_item = existing.get(key)
        status = "proposed"
        confirmed_case_ref: dict[str, Any] | None = None
        if key in confirmed_map:
            case = confirmed_map[key]
            confirmed_facets = sorted(
                str(item) for item in case.get("confirmed_facets", [])
            )
            same = proposed_facets == confirmed_facets
            status = (
                "confirmed_case_match" if same else "confirmed_case_difference"
            )
            confirmed_case_ref = {
                "confirmed_facets": confirmed_facets,
                "source": str(case.get("source", "")),
                "note": str(case.get("note", "")),
            }
        elif existing_item is not None and confirmed_cases is None:
            status = str(existing_item.get("status", "proposed"))
            confirmed_case_ref = deepcopy(existing_item.get("confirmed_case_ref"))

        candidate_map[key] = {
            "question_id": question_id,
            "chunk_id": chunk_id,
            "review_item_id": review_item_id,
            "in_current_pool": in_current_pool,
            "candidate_origin": "equivalent_evidence_proposal",
            "chunk_text_sha256": text_digest,
            "proposed_facets": proposed_facets,
            "base_v2_facets": base_v2_facets,
            "is_new_equivalent": proposed_facets != base_v2_facets,
            "quote": quote,
            "quote_sha256": hashlib.sha256(quote.encode("utf-8")).hexdigest(),
            "rationale": rationale,
            "reviewer_id": review_owner,
            "human_review_claimed": False,
            "source_review_version": state["review_version"],
            "base_pool_version": state["pool_version"],
            "base_annotation_version": state.get("source_annotation_version", 0),
            "status": status,
            "confirmed_case_ref": confirmed_case_ref,
        }

    changed_items: list[tuple[str, str]] = []
    for key, item in candidate_map.items():
        old_item = existing.get(key)
        if old_item is None or _canonical_sha256(
            _proposal_semantic_payload(old_item)
        ) != _canonical_sha256(_proposal_semantic_payload(item)):
            changed_items.append(key)
    changed_set = set(changed_items)
    ignored_list = [
        ignored_map[key]
        for key in sorted(ignored_map)
        if key not in candidate_map
    ]
    ignored_changed = _canonical_sha256(ignored_list) != _canonical_sha256(
        list(store.get("ignored_proposals", []))
    )
    new_version = (
        int(store.get("version", 0)) + 1
        if changed_items or ignored_changed
        else int(store.get("version", 0))
    )
    for key, item in candidate_map.items():
        previous_version = (existing.get(key) or {}).get("proposal_version")
        if key in changed_set:
            item["proposal_version"] = new_version
        elif previous_version is not None:
            item["proposal_version"] = previous_version
        else:
            item["proposal_version"] = new_version
    if changed_items or ignored_changed:
        store_payload = {
            "schema_version": SCHEMA_VERSION,
            "rule_version": state["rule_version"],
            "split": split,
            "version": new_version,
            "updated_at": timestamp,
            "reviewer_id": str(reviewer_id).strip() or "codex-ai-reviewer",
            "human_review_claimed": False,
            "base_pool_version": state["pool_version"],
            "base_annotation_version": state.get("source_annotation_version", 0),
            "source_review_version": state["review_version"],
            "proposals": [
                candidate_map[key] for key in sorted(candidate_map)
            ],
            "ignored_proposals": ignored_list,
        }
        _write_immutable_json(
            split_dir
            / PROPOSAL_VERSIONS_DIR
            / f"equivalence-v{new_version:04d}.json",
            store_payload,
        )
        _atomic_write_json(store_path, store_payload)
        store = store_payload
    else:
        store["proposals"] = [
            candidate_map[key] for key in sorted(candidate_map)
        ]
        store["ignored_proposals"] = ignored_list

    differences_payload: dict[str, Any] | None = None
    if confirmed_cases is not None:
        confirmed_rows: list[dict[str, Any]] = []
        matches = 0
        differences = 0
        for key in sorted(confirmed_map):
            question_id, chunk_id = key
            case = confirmed_map[key]
            confirmed_facets = sorted(
                str(item) for item in case.get("confirmed_facets", [])
            )
            question_state = state["questions"].get(question_id)
            pair_state = (
                question_state["pairs"].get(chunk_id)
                if question_state is not None
                else None
            )
            proposal = candidate_map.get(key)
            if pair_state is None:
                status = "not_in_pool"
                t16_facets: list[str] | None = None
                quotes: list[dict[str, Any]] = []
                rationale = ""
                same = False
                difference = "chunk_not_in_pool"
                proposal_status = "not_proposed"
            else:
                status = pair_state.get("review_status", STATUS_PENDING)
                review = pair_state.get("review") or {}
                t16_facets = (
                    sorted(review.get("facets", []))
                    if status in FINAL_STATUSES
                    else None
                )
                quotes = deepcopy(review.get("quotes", []))
                rationale = str(review.get("rationale", ""))
                if status == STATUS_SUPPORTED and t16_facets == confirmed_facets:
                    same = True
                    difference = ""
                elif status == STATUS_REVIEWED_NO_SUPPORT:
                    same = False
                    difference = "t16_review_does_not_support"
                elif status == STATUS_SUPPORTED:
                    same = False
                    difference = "t16_review_supports_different_facets"
                else:
                    same = False
                    difference = f"t16_status_{status}"
                if proposal is None:
                    proposal_status = "not_proposed"
                elif proposal.get("proposed_facets") == confirmed_facets:
                    proposal_status = "proposed_match"
                else:
                    proposal_status = "proposed_conflict"
            matches += int(same)
            differences += int(not same)
            confirmed_rows.append(
                {
                    "question_id": question_id,
                    "chunk_id": chunk_id,
                    "review_item_id": evidence_item_id(question_id, chunk_id)
                    if pair_state is not None
                    else None,
                    "confirmed_facets": confirmed_facets,
                    "confirmed_source": str(case.get("source", "")),
                    "confirmed_note": str(case.get("note", "")),
                    "t16_status": status,
                    "t16_facets": t16_facets,
                    "t16_quotes": quotes,
                    "t16_rationale": rationale,
                    "proposal_status": proposal_status,
                    "same": same,
                    "difference": difference,
                }
            )
        extra_proposals = [
            deepcopy(proposal)
            for key, proposal in sorted(candidate_map.items())
            if key not in confirmed_map
        ]
        differences_payload = {
            "schema_version": SCHEMA_VERSION,
            "rule_version": state["rule_version"],
            "split": split,
            "proposal_version": store.get("version", 0),
            "source_review_version": state["review_version"],
            "base_pool_version": state["pool_version"],
            "base_annotation_version": state.get("source_annotation_version", 0),
            "summary": {
                "confirmed_cases": len(confirmed_map),
                "matches": matches,
                "differences": differences,
                "extra_proposals": len(extra_proposals),
                "total_proposals": len(candidate_map),
                "ignored_proposals": len(ignored_list),
            },
            "confirmed_cases": confirmed_rows,
            "extra_proposals": extra_proposals,
        }
        _atomic_write_json(
            split_dir / CONFIRMED_DIFF_FILENAME, differences_payload
        )

    return {
        "split": split,
        "version": store.get("version", 0),
        "changed": len(changed_items),
        "total_proposals": len(candidate_map),
        "in_pool_proposals": sum(
            1 for item in candidate_map.values() if item.get("in_current_pool") is not False
        ),
        "out_of_pool_proposals": sum(
            1 for item in candidate_map.values() if item.get("in_current_pool") is False
        ),
        "ignored": len(ignored_list),
        "ignored_proposals": deepcopy(ignored_list),
        "confirmed_case_summary": (
            differences_payload["summary"]
            if differences_payload is not None
            else None
        ),
    }


def _promotion_pair_metadata(
    chunk: Mapping[str, Any],
    *,
    text: str,
    text_digest: str,
    proposal: Mapping[str, Any],
    proposal_version: int,
) -> dict[str, Any]:
    missing = [
        field
        for field in (
            "paper_id",
            "line_start",
            "line_end",
            "char_start",
            "char_end",
        )
        if field not in chunk
    ]
    if missing:
        raise ValueError(
            f"块库缺少提升等价证据所需字段：{chunk.get('chunk_id')}（{', '.join(missing)}）"
        )
    paper_id = str(chunk["paper_id"])
    metadata = {
        "paper_id": paper_id,
        "title": str(chunk.get("title", "")),
        "section": str(chunk.get("section", "")),
        "section_heading_line": chunk.get("section_heading_line"),
        "line_start": chunk["line_start"],
        "line_end": chunk["line_end"],
        "char_start": chunk["char_start"],
        "char_end": chunk["char_end"],
        "source_path": str(
            chunk.get(
                "source_path",
                f"reference/corpus/papers/text/{paper_id}.txt",
            )
        ),
        "text": text,
        "text_sha256": text_digest,
        "sources": [
            {
                "run_dir": "manual",
                "run_id": "equivalent-evidence-proposal",
                "run_version": f"proposal-v{proposal_version}",
                "protocol": "manual",
                "method": "equivalent_evidence_proposal",
                "rank": None,
                "score": None,
            }
        ],
        "initial_positive": False,
        "initial_facets": [],
        "candidate_origin": "equivalent_evidence_proposal",
        "equivalent_evidence_proposal": deepcopy(dict(proposal)),
    }
    metadata["pair_identity_sha256"] = _pair_identity_sha256(
        metadata, text_sha=text_digest
    )
    return metadata


def promote_equivalent_evidence_proposals(
    output_root: Path,
    split: str,
    *,
    output_pool_root: Path,
    question_root: Path | None = None,
    chunks: Sequence[Mapping[str, Any]] | Path | None = None,
    now: str | None = None,
) -> dict[str, Any]:
    """把池外等价证据提案消费为独立的新候选池版本，不覆盖旧池。"""
    split = _normalize_split(split)
    output_root = Path(output_root)
    output_pool_root = Path(output_pool_root)
    state = load_review_state(output_root, split)
    pool = _load_pool_for_state(state)
    source_pool_path = _record_to_path(str(state["source_pool_path"]))
    if (
        output_pool_root.resolve()
        == source_pool_path.parent.parent.resolve()
    ):
        raise ValueError("新候选池必须写入独立目录，不能覆盖源候选池")

    store_path = _split_dir(output_root, split) / PROPOSALS_FILENAME
    if not store_path.is_file():
        raise FileNotFoundError(f"等价证据提案 sidecar 不存在：{store_path}")
    store = _read_json(store_path, "等价证据提案")
    resolved_question_root = _resolve_state_question_root(state, question_root)
    resolved_chunks = _resolve_state_chunks(state, chunks)
    if resolved_question_root is None:
        raise ValueError("提升等价证据提案需要题库目录")
    if resolved_chunks is None:
        raise ValueError("提升等价证据提案需要块库")
    question_bank = _load_question_bank(resolved_question_root)
    chunk_index = _load_chunk_records(resolved_chunks)
    assert chunk_index is not None
    ignored_keys = {
        (
            str(item.get("question_id", "")).strip(),
            str(item.get("chunk_id", "")).strip(),
        )
        for item in store.get("ignored_proposals", [])
        if isinstance(item, Mapping)
    }
    pending: list[dict[str, Any]] = []
    for raw in store.get("proposals", []):
        if not isinstance(raw, Mapping):
            raise ValueError("等价证据提案必须是对象数组")
        question_id = str(raw.get("question_id", "")).strip()
        chunk_id = str(raw.get("chunk_id", "")).strip()
        if not question_id or not chunk_id:
            raise ValueError("等价证据提案缺少 question_id 或 chunk_id")
        key = (question_id, chunk_id)
        if key in ignored_keys:
            continue
        if (
            question_id in pool["questions"]
            and chunk_id in pool["questions"][question_id].get("pairs", {})
        ):
            continue
        bank_question = question_bank.get(question_id)
        if bank_question is None:
            raise ValueError(f"等价证据提案引用了题库外题目：{question_id}")
        bank_split = str(bank_question.get("split", "")).strip().lower()
        if bank_split != split:
            raise ValueError(
                f"等价证据提案不属于 {split} 划分：{question_id}"
            )
        chunk = chunk_index.get(chunk_id)
        if chunk is None:
            raise ValueError(f"等价证据提案引用了块库外块：{chunk_id}")
        snapshot = _question_snapshot_from_bank(question_id, bank_question)
        proposed_facets = _normalize_facets(
            raw.get("proposed_facets", raw.get("facets", [])), snapshot
        )
        if not proposed_facets:
            raise ValueError("等价证据提案必须给出至少一个支持要点")
        text, text_digest = _validate_chunk_text(chunk, chunk_id)
        declared_chunk_sha = str(raw.get("chunk_text_sha256", "")).strip()
        if declared_chunk_sha and declared_chunk_sha != text_digest:
            raise ValueError(
                f"等价证据提案的块正文摘要不匹配：{chunk_id}"
            )
        quote = _normalize_proposal_quote(raw)
        _validate_proposal_quote(quote, text)
        rationale = str(raw.get("rationale", "")).strip()
        if not _is_concrete_rationale(rationale):
            raise ValueError("等价证据提案必须填写具体理由")
        if raw.get("human_review_claimed") is True:
            raise ValueError("等价证据提案不得声称人工复核")
        pending.append(
            {
                "proposal": deepcopy(dict(raw)),
                "question_id": question_id,
                "chunk_id": chunk_id,
                "question": bank_question,
                "snapshot": snapshot,
                "chunk": chunk,
                "text": text,
                "text_sha256": text_digest,
            }
        )

    if not pending:
        return {
            "changed": False,
            "source_pool_version": pool["pool_version"],
            "pool_version": pool["pool_version"],
            "added_pairs": [],
            "added_questions": [],
            "output_pool_root": None,
            "pool_path": None,
            "manifest_path": None,
        }

    timestamp = _now(now)
    proposal_version = int(store.get("version", 0) or 0)
    updated_questions = deepcopy(pool["questions"])
    added_pairs: list[dict[str, Any]] = []
    added_questions: list[str] = []
    for entry in sorted(
        pending, key=lambda item: (item["question_id"], item["chunk_id"])
    ):
        question_id = entry["question_id"]
        chunk_id = entry["chunk_id"]
        if question_id not in updated_questions:
            snapshot = entry["snapshot"]
            added_questions.append(question_id)
            updated_questions[question_id] = {
                "question_id": question_id,
                "split": split,
                "question": snapshot["question"],
                "question_version": int(snapshot.get("version", 1)),
                "question_snapshot": snapshot,
                "candidate_rows": 0,
                "deduplicated_candidates": 0,
                "initial_positive_count": 0,
                "initial_positives_outside_pool": 0,
                "pairs": {},
            }
        question = updated_questions[question_id]
        pair = _promotion_pair_metadata(
            entry["chunk"],
            text=entry["text"],
            text_digest=entry["text_sha256"],
            proposal=entry["proposal"],
            proposal_version=proposal_version,
        )
        question.setdefault("pairs", {})[chunk_id] = pair
        added_pairs.append(
            {
                "question_id": question_id,
                "chunk_id": chunk_id,
                "text_sha256": entry["text_sha256"],
                "pair_identity_sha256": pair["pair_identity_sha256"],
            }
        )

    identity_payload = {
        "schema_version": pool.get("schema_version", SCHEMA_VERSION),
        "source_runs": deepcopy(pool.get("source_runs", [])),
        "questions": updated_questions,
    }
    new_pool_version = _canonical_sha256(identity_payload)
    new_pool = {**identity_payload, "pool_version": new_pool_version}
    source_manifest_path = source_pool_path.parent / "manifest.json"
    source_manifest = (
        _read_json(source_manifest_path, "源候选池清单")
        if source_manifest_path.is_file()
        else {}
    )
    pool_dir = output_pool_root / "pool"
    pool_path = pool_dir / "pool.json"
    version_path = pool_dir / f"{new_pool_version}.json"
    manifest_path = pool_dir / "manifest.json"
    manifest = {
        **{
            key: deepcopy(value)
            for key, value in source_manifest.items()
            if key
            not in {
                "pool_version",
                "pool_path",
                "question_count",
                "candidate_rows",
                "deduplicated_candidates",
                "initial_positives_outside_pool",
                "pair_count",
                "equivalent_evidence_added_pairs",
                "derived_from_pool_version",
                "proposal_version",
            }
        },
        "schema_version": pool.get("schema_version", SCHEMA_VERSION),
        "pool_version": new_pool_version,
        "pool_path": _path_to_record(pool_path),
        "question_count": len(updated_questions),
        "candidate_rows": sum(
            int(item.get("candidate_rows", 0))
            for item in updated_questions.values()
        ),
        "deduplicated_candidates": sum(
            int(item.get("deduplicated_candidates", 0))
            for item in updated_questions.values()
        ),
        "initial_positives_outside_pool": sum(
            int(item.get("initial_positives_outside_pool", 0))
            for item in updated_questions.values()
        ),
        "pair_count": sum(
            len(item.get("pairs", {})) for item in updated_questions.values()
        ),
        "equivalent_evidence_added_pairs": len(added_pairs),
        "derived_from_pool_version": pool["pool_version"],
        "proposal_version": proposal_version,
        "source_runs": deepcopy(pool.get("source_runs", [])),
        "promoted_at": timestamp,
    }
    _write_immutable_json(version_path, new_pool)
    _write_immutable_json(pool_path, new_pool)
    _write_immutable_json(manifest_path, manifest)
    return {
        "changed": True,
        "source_pool_version": pool["pool_version"],
        "pool_version": new_pool_version,
        "added_pairs": added_pairs,
        "added_questions": sorted(added_questions),
        "output_pool_root": str(output_pool_root),
        "pool_path": str(pool_path),
        "manifest_path": str(manifest_path),
        "proposal_version": proposal_version,
    }


def _load_optional_json(path: Path, label: str) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return _read_json(path, label)


def _load_previous_review_snapshot(
    output_root: Path, split: str, version: int
) -> dict[str, Any] | None:
    path = (
        _split_dir(output_root, split)
        / VERSIONS_DIR
        / f"review-v{version:04d}.json"
    )
    if not path.is_file():
        return None
    return _read_json(path, "复核版本")


def _version_diff(
    previous: Mapping[str, Any] | None,
    current: Mapping[str, Any],
) -> dict[str, Any] | None:
    if previous is None:
        return None
    previous_pairs: dict[tuple[str, str], Mapping[str, Any]] = {}
    for question_id, question in previous.get("questions", {}).items():
        for chunk_id, pair in question.get("pairs", {}).items():
            previous_pairs[(question_id, chunk_id)] = pair
    changed: list[dict[str, Any]] = []
    added = 0
    removed = 0
    current_keys: set[tuple[str, str]] = set()
    for question_id, question in current.get("questions", {}).items():
        for chunk_id, pair in question.get("pairs", {}).items():
            key = (question_id, chunk_id)
            current_keys.add(key)
            old = previous_pairs.get(key)
            if old is None:
                added += 1
                continue
            old_facets = old.get("facets")
            new_facets = pair.get("facets")
            if old.get("status") != pair.get("status") or old_facets != new_facets:
                changed.append(
                    {
                        "question_id": question_id,
                        "chunk_id": chunk_id,
                        "from_status": old.get("status"),
                        "to_status": pair.get("status"),
                        "from_facets": old_facets,
                        "to_facets": new_facets,
                    }
                )
    removed = len(set(previous_pairs) - current_keys)
    return {
        "from_review_version": previous.get("review_version"),
        "to_review_version": current.get("review_version"),
        "changed": len(changed),
        "added": added,
        "removed": removed,
        "changes": changed,
    }


def _pair_source_for_sample(
    pair: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "paper_id": pair.get("paper_id", ""),
        "title": pair.get("title", ""),
        "section": pair.get("section", ""),
        "line_start": pair.get("line_start"),
        "line_end": pair.get("line_end"),
        "source_path": pair.get("source_path", ""),
    }


def _load_source_annotation_facets(
    state: Mapping[str, Any],
) -> dict[tuple[str, str], list[str]]:
    raw_path = str(state.get("source_annotation_path") or "").strip()
    if not raw_path:
        return {}
    path = _record_to_path(raw_path)
    if not path.is_file():
        return {}
    payload = _read_json(path, "源标注快照")
    questions = payload.get("questions")
    if not isinstance(questions, Mapping):
        return {}
    facets_map: dict[tuple[str, str], list[str]] = {}
    for question_id, question in questions.items():
        if not isinstance(question, Mapping):
            continue
        reviewed = question.get("reviewed_pool")
        if not isinstance(reviewed, Mapping):
            continue
        for chunk_id, facets in reviewed.items():
            if not isinstance(facets, list):
                continue
            facets_map[(str(question_id), str(chunk_id))] = sorted(
                str(facet) for facet in facets
            )
    return facets_map


def _build_review_report(
    output_root: Path,
    split: str,
) -> dict[str, Any]:
    state = load_review_state(output_root, split)
    current = _review_snapshot(state)
    counts = _summarize_state(state)
    split_dir = _split_dir(output_root, split)
    legacy_audit = _load_optional_json(
        split_dir / LEGACY_AUDIT_FILENAME, "旧记录审计"
    )
    proposals = _load_optional_json(
        split_dir / PROPOSALS_FILENAME, "等价证据提案"
    )
    confirmed_differences = _load_optional_json(
        split_dir / CONFIRMED_DIFF_FILENAME, "确认判例差异"
    )
    legacy_map = {
        (item["question_id"], item["chunk_id"]): item
        for item in (legacy_audit or {}).get("items", [])
    }
    source_annotation_map = (
        {} if legacy_map else _load_source_annotation_facets(state)
    )
    if legacy_map:
        change_comparison_source = "legacy_v2"
    elif source_annotation_map:
        change_comparison_source = "source_annotation"
    else:
        change_comparison_source = None

    changed_rows: list[dict[str, Any]] = []
    supported_samples: list[dict[str, Any]] = []
    unresolved_samples: list[dict[str, Any]] = []
    conflict_samples: list[dict[str, Any]] = []
    finding_samples: list[dict[str, Any]] = []
    question_breakdown: dict[str, dict[str, Any]] = {}

    for question_id in sorted(state["questions"]):
        question = state["questions"][question_id]
        pair_counts = _count_pair_reviews(question["pairs"].values())
        breakdown = {
            "total_pairs": pair_counts["total_pairs"],
            "supported_pairs": pair_counts["supported_pairs"],
            "reviewed_no_support_pairs": pair_counts[
                "reviewed_no_support_pairs"
            ],
            "unresolved_pairs": pair_counts["unresolved_pairs"],
            "pending_pairs": pair_counts["pending_pairs"],
            "stale_pairs": pair_counts["stale_pairs"],
            "reused_legacy_pairs": pair_counts["reused_legacy_pairs"],
            "new_review_pairs": pair_counts["new_review_pairs"],
            "changed_from_v2_pairs": 0,
            "equivalent_evidence_proposals": 0,
        }
        for chunk_id, pair in question["pairs"].items():
            status = pair.get("review_status", STATUS_PENDING)
            review = pair.get("review") or {}
            legacy = legacy_map.get((question_id, chunk_id))
            v2_facets = (
                sorted(legacy.get("legacy_facets", []))
                if legacy is not None
                else None
            )
            if v2_facets is None and source_annotation_map:
                v2_facets = source_annotation_map.get(
                    (question_id, chunk_id)
                )
            if status == STATUS_SUPPORTED:
                if len(supported_samples) < 3:
                    supported_samples.append(
                        {
                            "question_id": question_id,
                            "chunk_id": chunk_id,
                            "review_item_id": pair["review_item_id"],
                            "facets": list(review.get("facets", [])),
                            "quotes": deepcopy(review.get("quotes", [])),
                            "rationale": review.get("rationale", ""),
                            "source": _pair_source_for_sample(pair),
                        }
                    )
            elif status == STATUS_REVIEWED_NO_SUPPORT:
                pass
            elif status == STATUS_UNRESOLVED:
                if len(unresolved_samples) < 3:
                    unresolved_samples.append(
                        {
                            "question_id": question_id,
                            "chunk_id": chunk_id,
                            "review_item_id": pair["review_item_id"],
                            "rationale": review.get("rationale", ""),
                            "source": _pair_source_for_sample(pair),
                        }
                    )
            if review and isinstance(review.get("adjudication"), Mapping):
                if len(conflict_samples) < 3:
                    conflict_samples.append(
                        {
                            "question_id": question_id,
                            "chunk_id": chunk_id,
                            "review_item_id": pair["review_item_id"],
                            "v2_facets": v2_facets,
                            "t16_facets": list(review.get("facets", [])),
                            "adjudication": deepcopy(review.get("adjudication")),
                            "rationale": review.get("rationale", ""),
                        }
                    )
            if review and review.get("findings"):
                for finding in review["findings"]:
                    if len(finding_samples) < 6:
                        finding_samples.append(
                            {
                                "question_id": question_id,
                                "chunk_id": chunk_id,
                                "review_item_id": pair["review_item_id"],
                                "type": finding.get("type"),
                                "detail": finding.get("detail"),
                            }
                        )
            if (
                review is not None
                and status in FINAL_STATUSES
                and v2_facets is not None
                and sorted(review.get("facets", [])) != v2_facets
            ):
                t16_facets = sorted(review.get("facets", []))
                if not v2_facets and t16_facets:
                    change_type = "empty_to_support"
                elif v2_facets and not t16_facets:
                    change_type = "support_to_empty"
                else:
                    change_type = "support_facets_changed"
                breakdown["changed_from_v2_pairs"] += 1
                changed_rows.append(
                    {
                        "question_id": question_id,
                        "chunk_id": chunk_id,
                        "review_item_id": pair["review_item_id"],
                        "change_type": change_type,
                        "v2_facets": v2_facets,
                        "t16_facets": t16_facets,
                        "quotes": deepcopy(review.get("quotes", [])),
                        "rationale": review.get("rationale", ""),
                        "source": _pair_source_for_sample(pair),
                        "adjudication": deepcopy(review.get("adjudication")),
                    }
                )
        question_breakdown[question_id] = breakdown

    if proposals:
        for proposal in proposals.get("proposals", []):
            qid = proposal.get("question_id")
            if qid in question_breakdown:
                question_breakdown[qid]["equivalent_evidence_proposals"] += 1

    proposal_list = list((proposals or {}).get("proposals", []))
    ignored_proposal_list = list(
        (proposals or {}).get("ignored_proposals", [])
    )
    confirmed_summary = (confirmed_differences or {}).get("summary", {})
    legacy_summary = (legacy_audit or {}).get("summary", {})
    original_pool_pairs = legacy_summary.get("total_pairs", counts["total_pairs"])
    original_pool_ids = set(legacy_map)
    original_completed = 0
    original_records = 0
    for question_id, question in state["questions"].items():
        for chunk_id, pair in question["pairs"].items():
            if (question_id, chunk_id) not in original_pool_ids:
                continue
            status = pair.get("review_status")
            if status in FINAL_STATUSES:
                original_completed += 1
            if pair.get("review") is not None and status in {
                STATUS_SUPPORTED,
                STATUS_REVIEWED_NO_SUPPORT,
                STATUS_UNRESOLVED,
            }:
                original_records += 1

    previous_version = int(state.get("review_version", 1)) - 1
    previous_snapshot = (
        _load_previous_review_snapshot(output_root, split, previous_version)
        if previous_version >= 1
        else None
    )
    report = {
        "schema_version": SCHEMA_VERSION,
        "rule_version": state["rule_version"],
        "split": split,
        "generated_at": _now(None),
        "human_review_claimed": False,
        "actual_human_reviewed_pairs": 0,
        "source_versions": {
            "rule_version": state["rule_version"],
            "review_version": state["review_version"],
            "pool_version": state["pool_version"],
            "source_pool_sha256": state.get("source_pool_sha256"),
            "source_annotation_version": state.get("source_annotation_version", 0),
            "source_annotation_sha256": state.get("source_annotation_sha256"),
            "change_comparison_source": change_comparison_source,
            "proposal_version": (proposals or {}).get("version", 0),
            "confirmed_case_difference_summary": confirmed_summary,
        },
        "summary": {
            **counts,
            "changed_from_v2_pairs": len(changed_rows),
            "equivalent_evidence_proposals": len(proposal_list),
            "out_of_pool_proposals": sum(
                1
                for item in proposal_list
                if isinstance(item, Mapping)
                and item.get("in_current_pool") is False
            ),
            "ignored_proposals": len(ignored_proposal_list),
            "confirmed_case_matches": int(confirmed_summary.get("matches", 0)),
            "confirmed_case_differences": int(
                confirmed_summary.get("differences", 0)
            ),
            "actual_human_reviewed_pairs": 0,
            "ai_reviewed_pairs": counts["completed_review_pairs"],
        },
        "coverage": {
            "legacy_original_pool_pairs": original_pool_pairs,
            "original_pool_completed_review_pairs": original_completed,
            "original_pool_item_review_records": original_records,
            "original_pool_completed_review_coverage": round(
                original_completed / original_pool_pairs, 6
            )
            if original_pool_pairs
            else 0.0,
            "incremental_new_pairs": max(
                0, counts["total_pairs"] - original_pool_pairs
            ),
            "final_denominator_pairs": counts["total_pairs"],
            "completed_review_pairs": counts["completed_review_pairs"],
            "item_review_record_pairs": counts["item_review_record_pairs"],
            "final_completed_review_pairs": counts["completed_review_pairs"],
            "final_item_review_records": counts["item_review_record_pairs"],
            "completed_review_coverage": counts["completed_review_coverage"],
            "item_review_record_coverage": counts["item_review_record_coverage"],
        },
        "legacy_audit_summary": legacy_summary,
        "version_diff": _version_diff(previous_snapshot, current),
        "question_breakdown": question_breakdown,
        "changed_from_v2": changed_rows,
        "equivalent_evidence_proposals": proposal_list,
        "ignored_proposals": ignored_proposal_list,
        "confirmed_case_differences": confirmed_differences,
        "samples": {
            "supported": supported_samples,
            "changed": changed_rows[:3],
            "resolved_conflicts": conflict_samples,
            "unresolved": unresolved_samples,
            "findings": finding_samples,
            "equivalent_evidence_proposals": proposal_list[:3],
            "ignored_proposals": ignored_proposal_list[:3],
        },
    }
    return report


def _format_review_report_markdown(report: Mapping[str, Any]) -> str:
    summary = report["summary"]
    coverage = report["coverage"]
    source = report["source_versions"]
    source_version = int(source.get("source_annotation_version") or 0)
    comparison_source = source.get("change_comparison_source")
    if comparison_source == "legacy_v2":
        change_label = "相对 v2 改判"
    elif comparison_source == "source_annotation":
        change_label = (
            "相对初始证据基线改判"
            if source_version == 1
            else f"相对源标注 v{source_version} 改判"
        )
    else:
        change_label = "改判"
    lines = [
        "# 全量 AI 证据复核报告",
        "",
        f"- 划分：`{report['split']}`",
        f"- 规则版本：`{source['rule_version']}`",
        f"- 复核版本：v{source['review_version']}",
        f"- 候选池版本：`{source['pool_version']}`",
        f"- 源标注版本：v{source['source_annotation_version']}",
        f"- 等价证据提案版本：v{source['proposal_version']}",
        "- 实际人工复核：0（本报告全部为 AI 标注，不声称人工盲审）",
        "",
        "## 计数",
        "",
        "| 指标 | 数量 |",
        "|---|---:|",
        f"| 当前分母题块对 | {summary['total_pairs']} |",
        f"| 支持 | {summary['supported_pairs']} |",
        f"| 已审无支持 | {summary['reviewed_no_support_pairs']} |",
        f"| 待判定 | {summary['unresolved_pairs']} |",
        f"| 待审 | {summary['pending_pairs']} |",
        f"| 过期待重审 | {summary['stale_pairs']} |",
        f"| 复用旧逐项记录 | {summary['reused_legacy_pairs']} |",
        f"| 新逐项复核 | {summary['new_review_pairs']} |",
        f"| {change_label} | {summary['changed_from_v2_pairs']} |",
        f"| 冲突已裁决 | {summary['resolved_conflict_pairs']} |",
        f"| 等价证据提案 | {summary['equivalent_evidence_proposals']} |",
        f"| 与已确认判例一致 | {summary['confirmed_case_matches']} |",
        f"| 与已确认判例差异 | {summary['confirmed_case_differences']} |",
        "",
        "## 覆盖率",
        "",
        f"- 原池题块对：{coverage['legacy_original_pool_pairs']}",
        f"- 原池完成逐项复核：{coverage['original_pool_completed_review_pairs']}",
        f"- 原池逐项复核记录：{coverage['original_pool_item_review_records']}",
        f"- 新增候选：{coverage['incremental_new_pairs']}",
        f"- 最终完成覆盖率：{coverage['completed_review_coverage']:.2%}",
        f"- 逐项记录覆盖率：{coverage['item_review_record_coverage']:.2%}",
        "",
        "## 逐题统计",
        "",
        "| 题号 | 分母 | 支持 | 无支持 | 待判 | 待审 | 过期 | 复用 | 新审 | 改判 | 等价提案 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for question_id, row in report["question_breakdown"].items():
        lines.append(
            "| {qid} | {total} | {support} | {empty} | {unresolved} | {pending} | {stale} | {reused} | {new} | {changed} | {proposals} |".format(
                qid=question_id,
                total=row["total_pairs"],
                support=row["supported_pairs"],
                empty=row["reviewed_no_support_pairs"],
                unresolved=row["unresolved_pairs"],
                pending=row["pending_pairs"],
                stale=row["stale_pairs"],
                reused=row["reused_legacy_pairs"],
                new=row["new_review_pairs"],
                changed=row["changed_from_v2_pairs"],
                proposals=row["equivalent_evidence_proposals"],
            )
        )
    lines.extend(["", "## 改判样例", ""])
    changed_samples = report["samples"]["changed"]
    if changed_samples:
        for item in changed_samples:
            quote_text = item["quotes"][0]["quote"] if item["quotes"] else ""
            lines.append(
                f"- `{item['question_id']}/{item['chunk_id']}`："
                f"{item['v2_facets']} → {item['t16_facets']}；"
                f"短引：{quote_text or '无'}；理由：{item['rationale']}"
            )
    else:
        lines.append("- 无")
    lines.extend(["", "## 待判定样例", ""])
    unresolved = report["samples"]["unresolved"]
    if unresolved:
        for item in unresolved:
            lines.append(
                f"- `{item['question_id']}/{item['chunk_id']}`：{item['rationale']}"
            )
    else:
        lines.append("- 无")
    lines.extend(["", "## 等价证据提案", ""])
    proposal_samples = report["samples"]["equivalent_evidence_proposals"]
    if proposal_samples:
        for item in proposal_samples:
            lines.append(
                f"- `{item['question_id']}/{item['chunk_id']}`："
                f"{item['base_v2_facets']} → {item['proposed_facets']}；"
                f"短引：{item['quote']}；理由：{item['rationale']}"
            )
    else:
        lines.append("- 无")
    lines.extend(["", "## 已确认判例差异", ""])
    differences = report.get("confirmed_case_differences") or {}
    if differences.get("confirmed_cases"):
        for item in differences["confirmed_cases"]:
            lines.append(
                f"- `{item['question_id']}/{item['chunk_id']}`："
                f"结论={item['difference'] or '一致'}；"
                f"确认={item['confirmed_facets']}；T16={item['t16_facets']}"
            )
    else:
        lines.append("- 尚未提供已确认判例。")
    lines.extend(
        [
            "",
            "## 限制",
            "",
            "- 本报告只记录 AI 逐项复核，实际独立人工盲审为 0。",
            "- 判断仅依据块内可见正文；截断内容不作跨块补全。",
            (
                "- 等价证据提案保存在独立 sidecar，未修改源候选池或"
                f"标注快照（源标注 v{source_version}）。"
            ),
            "",
        ]
    )
    return "\n".join(lines)


def write_review_report(
    output_root: Path,
    split: str,
) -> dict[str, Any]:
    """生成并保存当前划分的复核统计报告。"""
    split = _normalize_split(split)
    report = _build_review_report(Path(output_root), split)
    split_dir = _split_dir(Path(output_root), split)
    _atomic_write_json(split_dir / REPORT_JSON_FILENAME, report)
    (split_dir / REPORT_MD_FILENAME).write_text(
        _format_review_report_markdown(report),
        encoding="utf-8",
        newline="\n",
    )
    return report


def resume_review(output_root: Path, split: str) -> dict[str, Any]:
    """返回断点恢复所需的待审、过期和待判定项。"""
    split = _normalize_split(split)
    state = load_review_state(output_root, split)
    pending: list[dict[str, Any]] = []
    stale: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    for question_id in sorted(state["questions"]):
        for chunk_id in sorted(state["questions"][question_id]["pairs"]):
            pair = state["questions"][question_id]["pairs"][chunk_id]
            status = pair.get("review_status", STATUS_PENDING)
            row = {
                "question_id": question_id,
                "review_item_id": pair["review_item_id"],
            }
            if status == STATUS_PENDING:
                pending.append(row)
            elif status == STATUS_STALE:
                stale.append({**row, "stale_reason": deepcopy(pair.get("stale_reason"))})
            elif status == STATUS_UNRESOLVED:
                unresolved.append(
                    {
                        **row,
                        "rationale": (pair.get("review") or {}).get("rationale", ""),
                    }
                )
    return {
        "split": split,
        "review_version": state["review_version"],
        "pool_version": state["pool_version"],
        "counts": _summarize_state(state),
        "pending": pending,
        "stale": stale,
        "unresolved": unresolved,
    }


def load_review_version(
    output_root: Path, split: str, version: int
) -> dict[str, Any]:
    version = int(version)
    if version < 1:
        raise ValueError("复核版本号必须大于 0")
    path = (
        _split_dir(output_root, split)
        / VERSIONS_DIR
        / f"review-v{version:04d}.json"
    )
    if not path.is_file():
        raise FileNotFoundError(f"复核版本不存在：v{version}")
    return _read_json(path, "复核版本")


def list_review_versions(output_root: Path, split: str) -> list[dict[str, Any]]:
    split_dir = _split_dir(output_root, split)
    versions_dir = split_dir / VERSIONS_DIR
    if not versions_dir.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    for path in sorted(versions_dir.glob("review-v*.json")):
        payload = _read_json(path, "复核版本")
        rows.append(
            {
                "version": payload.get("review_version"),
                "pool_version": payload.get("pool_version"),
                "counts": payload.get("counts", {}),
                "updated_at": payload.get("updated_at"),
            }
        )
    return rows
