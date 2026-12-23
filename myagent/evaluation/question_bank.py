"""检索题库的分层读取、质量校验与不可变快照冻结。"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Sequence

from myagent.corpus.chunk_store import (
    DEFAULT_STORE_MANIFEST_PATH,
    load_chunk_records,
)
from myagent.corpus import DEFAULT_SPLIT_PATH, DEFAULT_TEXT_DIR, PROJECT_ROOT, display_path
from myagent.evaluation.facet_eval import map_evidence
from myagent.common.review_common import (
    read_json_object as _shared_read_json_object,
    strict_json_loads,
)


RETRIEVAL_ROOT = PROJECT_ROOT / "data" / "retrieval"
DEFAULT_QUESTION_ROOT = RETRIEVAL_ROOT
DEFAULT_FROZEN_ROOT = RETRIEVAL_ROOT / "frozen"
DEFAULT_REPORT_ROOT = RETRIEVAL_ROOT / "reports"
DEFAULT_BANK_MANIFEST_PATH = RETRIEVAL_ROOT / "bank_manifest.json"
VALID_SPLITS = ("dev", "val")
QUESTION_TYPES = (
    "fact_lookup",
    "mechanism",
    "semantic_paraphrase",
    "experimental_result",
    "multi_evidence",
    "cross_paper",
)
EXPECTED_QUESTION_COUNT = 60
EXPECTED_PER_TYPE = 10
MIN_IMPLICIT_HINTS = 10
MAX_IMPLICIT_HINTS = 14
NEAR_DUPLICATE_THRESHOLD = 0.92
FROZEN_AT = "2026-12-21"


class QuestionBankError(ValueError):
    """题库内容失效、过期或冻结快照不一致。"""


def _atomic_write_text(path: Path, text: str) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(text.encode("utf-8"))
        os.replace(temporary_path, destination)
    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()
        raise


def _write_json(path: Path, payload: object) -> None:
    _atomic_write_text(
        path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    )


def _canonical_line(question: dict[str, Any]) -> str:
    return json.dumps(
        question, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _split_prefix(split: str) -> str:
    if split not in VALID_SPLITS:
        raise QuestionBankError(f"未知题库划分：{split!r}，只允许 dev 或 val")
    return "DEV" if split == "dev" else "VAL"


def _safe_version(version: str) -> str:
    if (
        not version
        or Path(version).name != version
        or version in {".", ".."}
        or any(char in version for char in ('/', "\\", ":"))
    ):
        raise QuestionBankError(f"题库版本名无效：{version!r}")
    return version


def _read_json_object(path: Path, label: str) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise QuestionBankError(f"{label}不存在：{display_path(path)}")
    try:
        return _shared_read_json_object(path, label)
    except ValueError as error:
        raise QuestionBankError(
            f"{label}读取失败：{display_path(path)}（{error}）"
        ) from error


def load_split_questions(
    split: str,
    *,
    question_root: Path = DEFAULT_QUESTION_ROOT,
) -> list[dict[str, Any]]:
    """只读取指定划分目录，不接触另一划分的文件。"""
    prefix = _split_prefix(split)
    directory = Path(question_root) / split
    if not directory.is_dir():
        raise QuestionBankError(f"题库划分目录不存在：{display_path(directory)}")
    questions: list[dict[str, Any]] = []
    for path in sorted(directory.glob(f"{prefix}-*.json")):
        question = _read_json_object(path, "题目")
        if question.get("id") != path.stem or not str(question.get("id", "")).startswith(
            f"{prefix}-"
        ):
            raise QuestionBankError(
                f"题目文件与题号不一致：{display_path(path)}"
            )
        questions.append(question)
    if not questions:
        raise QuestionBankError(f"题库划分 {split} 没有题目")
    return questions


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def _question_similarity(left: str, right: str) -> float:
    return SequenceMatcher(None, _normalize_text(left), _normalize_text(right)).ratio()


def _number_tokens(text: str) -> list[str]:
    numbers = [
        token.rstrip("%").replace(",", "")
        for token in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?%?", text)
    ]
    word_numbers = {
        "zero": "0",
        "one": "1",
        "two": "2",
        "three": "3",
        "four": "4",
        "five": "5",
        "six": "6",
        "seven": "7",
        "eight": "8",
        "nine": "9",
        "ten": "10",
        "eleven": "11",
        "twelve": "12",
        "thirteen": "13",
        "fourteen": "14",
        "fifteen": "15",
        "sixteen": "16",
        "seventeen": "17",
        "eighteen": "18",
        "nineteen": "19",
        "twenty": "20",
        "thirty": "30",
        "forty": "40",
        "fifty": "50",
        "sixty": "60",
        "seventy": "70",
        "eighty": "80",
        "ninety": "90",
    }
    for word in re.findall(r"[a-z]+", text.casefold()):
        if word in word_numbers:
            numbers.append(word_numbers[word])
    return numbers


def _load_split_payload(split_path: Path) -> tuple[dict[str, str], list[str]]:
    payload = _read_json_object(split_path, "论文划分")
    paper_to_split: dict[str, str] = {}
    for split in VALID_SPLITS:
        values = payload.get(split)
        if not isinstance(values, list) or not values:
            raise QuestionBankError(f"论文划分缺少 {split} 列表")
        for value in values:
            if not isinstance(value, str) or not value:
                raise QuestionBankError(f"论文划分 {split} 含无效论文 ID")
            if value in paper_to_split:
                raise QuestionBankError(f"论文划分重复：{value}")
            paper_to_split[value] = split
    return paper_to_split, sorted(paper_to_split)


def _validate_question(
    question: dict[str, Any],
    *,
    split: str,
    paper_to_split: dict[str, str],
    chunks: Sequence[dict[str, Any]],
    corpus_fingerprint: str,
    source_lines: dict[str, list[str]],
    text_dir: Path = DEFAULT_TEXT_DIR,
) -> tuple[list[str], dict[str, Any]]:
    prefix = _split_prefix(split)
    text_dir = Path(text_dir)
    question_id = str(question.get("id", "<无题号>"))
    errors: list[str] = []

    def fail(message: str) -> None:
        errors.append(f"{question_id}：{message}")

    if not re.fullmatch(rf"{prefix}-\d{{3}}", question_id):
        fail("题号格式应为 {0}-三位数字".format(prefix))
    if question.get("split") != split:
        fail(f"split 字段应为 {split}")
    if question.get("type") not in QUESTION_TYPES:
        fail("题型不在六类题中")
    for field in ("question", "standalone_query"):
        if not isinstance(question.get(field), str) or not question[field].strip():
            fail(f"{field} 不能为空")
    if question.get("question") != question.get("standalone_query"):
        fail("question 与 standalone_query 必须一致")
    if question.get("corpus_fingerprint") != corpus_fingerprint:
        fail("语料指纹与当前块库不一致")
    if question.get("language") != "zh":
        fail("独立查询语言必须为 zh")
    if question.get("paper_hint") not in {"explicit", "implicit"}:
        fail("paper_hint 必须为 explicit 或 implicit")
    if not isinstance(question.get("requires_numeric"), bool):
        fail("requires_numeric 必须为布尔值")

    paper_ids = question.get("paper_ids")
    if not isinstance(paper_ids, list) or not paper_ids:
        paper_ids = []
        fail("paper_ids 不能为空")
    elif len(paper_ids) != len(set(paper_ids)):
        fail("paper_ids 不能重复")
    for paper_id in paper_ids:
        if paper_id not in paper_to_split:
            fail(f"论文 ID 不存在：{paper_id}")
        elif paper_to_split[paper_id] != split:
            fail(f"论文 {paper_id} 属于 {paper_to_split[paper_id]}，不能出现在 {split} 划分")
        if paper_id not in source_lines:
            path = text_dir / f"{paper_id}.txt"
            source_lines[paper_id] = (
                path.read_text(encoding="utf-8").splitlines()
                if path.is_file()
                else []
            )
    if len(paper_ids) > 1 and question.get("evidence_scope") != "cross_paper":
        fail("多论文题必须标记为 cross_paper")
    if question.get("type") == "cross_paper" and len(paper_ids) < 2:
        fail("跨论文题至少需要两篇目标论文")

    facets = question.get("facets")
    if not isinstance(facets, dict) or not facets:
        facets = {}
        fail("facets 至少包含一个必需要点")
    required = set(facets)

    evidence = question.get("evidence")
    if not isinstance(evidence, list) or not evidence:
        evidence = []
        fail("evidence 至少包含一处原文摘录")
    evidence_papers: set[str] = set()
    facet_support: Counter[str] = Counter()
    numeric_facet_count = 0
    leakage_hits: list[str] = []
    mapped_question: dict[str, set[str]] = {}
    try:
        mapped_question = map_evidence(question, chunks, text_dir=text_dir)
    except (KeyError, TypeError, ValueError) as error:
        fail(f"原文映射失败：{error}")

    normal_query = _normalize_text(str(question.get("question", "")))
    for position, item in enumerate(evidence):
        label = f"evidence[{position}]"
        if not isinstance(item, dict):
            fail(f"{label} 必须是对象")
            continue
        paper_id = item.get("paper_id")
        if paper_id not in paper_ids:
            fail(f"{label} 的 paper_id 不在题目目标论文中")
        else:
            evidence_papers.add(paper_id)
        lines = source_lines.get(str(paper_id), [])
        start, end = item.get("start_line"), item.get("end_line")
        quote = item.get("quote")
        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, int)
            or not isinstance(end, int)
            or not 1 <= start <= end <= len(lines)
        ):
            fail(f"{label} 的原文行号越界")
        elif not isinstance(quote, str) or not quote.strip():
            fail(f"{label} 缺少摘录")
        elif quote not in "\n".join(lines[start - 1 : end]):
            fail(f"{label} 的摘录与原文第 {start}～{end} 行不符")
        item_facets = item.get("facets")
        if (
            not isinstance(item_facets, list)
            or not item_facets
            or not set(item_facets).issubset(required)
        ):
            fail(f"{label} 的要点无效")
            item_facets = []
        facet_support.update(item_facets)
        single_question = {
            "paper_ids": [paper_id],
            "facets": {key: facets[key] for key in item_facets},
            "evidence": [item],
        }
        try:
            single_mapping = map_evidence(
                single_question, chunks, text_dir=text_dir
            )
        except (KeyError, TypeError, ValueError):
            single_mapping = {}
        stored_mapping = item.get("mapped_chunk_ids")
        if stored_mapping is not None and sorted(stored_mapping) != sorted(single_mapping):
            fail(f"{label} 的 mapped_chunk_ids 与当前块库不一致")
        if isinstance(quote, str):
            quote_normal = _normalize_text(quote)
            for size in (24,):
                grams = {
                    quote_normal[index : index + size]
                    for index in range(max(0, len(quote_normal) - size + 1))
                }
                if any(gram in normal_query for gram in grams):
                    leakage_hits.append(f"{label} 的 {size} 字符原文片段出现在查询中")
        for facet_id in item_facets:
            facet_text = str(facets.get(facet_id, ""))
            if len(facet_text) >= 6 and _normalize_text(facet_text) in normal_query:
                leakage_hits.append(f"{label} 直接泄露要点 {facet_id}")
            numbers = _number_tokens(facet_text)
            if numbers:
                numeric_facet_count += 1
                quote_numbers = set(_number_tokens(str(quote or "")))
                missing = sorted(set(numbers) - quote_numbers)
                if missing:
                    fail(f"{label} 与要点 {facet_id} 的数值不一致：{', '.join(missing)}")

    if evidence_papers and evidence_papers != set(paper_ids):
        fail("并非每个目标论文都有原文证据")
    missing_facets = required - set(facet_support)
    if missing_facets:
        fail(f"以下必需要点没有原文证据：{sorted(missing_facets)}")
    for hit in leakage_hits[:2]:
        fail(f"疑似答案泄漏：{hit}")

    coverage_cases = question.get("coverage_cases")
    all_cases_verified = isinstance(coverage_cases, list) and bool(coverage_cases)
    if not all_cases_verified:
        fail("至少需要一个可验算的 coverage_cases")
        coverage_cases = []
    for case_index, case in enumerate(coverage_cases):
        label = f"coverage_cases[{case_index}]"
        if not isinstance(case, dict):
            fail(f"{label} 必须是对象")
            all_cases_verified = False
            continue
        indices = case.get("evidence_indices")
        expected = case.get("facets")
        expected_complete = case.get("complete")
        if (
            not isinstance(indices, list)
            or not indices
            or any(
                isinstance(index, bool)
                or not isinstance(index, int)
                or index < 0
                or index >= len(evidence)
                for index in indices
            )
        ):
            fail(f"{label} 的 evidence_indices 无效")
            all_cases_verified = False
            continue
        actual = set()
        for index in indices:
            item = evidence[index]
            if isinstance(item, dict) and isinstance(item.get("facets"), list):
                actual.update(item["facets"])
        if not isinstance(expected, list) or set(expected) != actual:
            fail(f"{label} 的 facets 与所列证据不符")
            all_cases_verified = False
        if expected_complete is not bool(actual == required):
            fail(f"{label} 的 complete 与要点覆盖结果不符")
            all_cases_verified = False
    if question.get("type") == "cross_paper":
        has_incomplete_cross_case = False
        for case in coverage_cases:
            if not isinstance(case, dict) or not isinstance(
                case.get("evidence_indices"), list
            ):
                continue
            covered_papers = {
                evidence[index].get("paper_id")
                for index in case["evidence_indices"]
                if 0 <= index < len(evidence) and isinstance(evidence[index], dict)
            }
            if set(paper_ids).difference(covered_papers):
                has_incomplete_cross_case = True
                break
        if not has_incomplete_cross_case:
            fail("跨论文题缺少“缺一方即不完整”的覆盖判例")

    equivalence_count = sum(1 for count in facet_support.values() if count >= 2)
    return errors, {
        "mapped": mapped_question,
        "coverage_cases_verified": all_cases_verified,
        "equivalent_facet_count": equivalence_count,
        "numeric_facet_count": numeric_facet_count,
        "leakage_hits": leakage_hits,
    }


def validate_questions(
    split: str,
    questions: Sequence[dict[str, Any]],
    *,
    chunks: Sequence[dict[str, Any]] | None = None,
    corpus_fingerprint: str | None = None,
    split_path: Path = DEFAULT_SPLIT_PATH,
    text_dir: Path = DEFAULT_TEXT_DIR,
    expected_count: int | None = EXPECTED_QUESTION_COUNT,
    expected_per_type: int | None = EXPECTED_PER_TYPE,
) -> dict[str, Any]:
    """按公开题库契约校验一个划分；发现问题时汇总后一次报错。"""
    _split_prefix(split)
    paper_to_split, _ = _load_split_payload(split_path)
    split_papers = {
        paper_id for paper_id, owner in paper_to_split.items() if owner == split
    }
    if chunks is None or corpus_fingerprint is None:
        manifest = _read_json_object(DEFAULT_STORE_MANIFEST_PATH, "块库清单")
        if chunks is None:
            chunks = load_chunk_records()
        if corpus_fingerprint is None:
            corpus_fingerprint = str(
                manifest.get("corpus", {}).get("fingerprint_sha256", "")
            )
            if not corpus_fingerprint:
                raise QuestionBankError("块库清单缺少语料指纹")

    errors: list[str] = []
    source_lines: dict[str, list[str]] = {}
    details_by_question: list[dict[str, Any]] = []
    id_counts = Counter(str(question.get("id", "")) for question in questions)
    for question_id, count in sorted(id_counts.items()):
        if count > 1:
            errors.append(f"重复题号：{question_id}（{count} 次）")
    for question in questions:
        question_errors, details = _validate_question(
            question,
            split=split,
            paper_to_split=paper_to_split,
            chunks=chunks,
            corpus_fingerprint=corpus_fingerprint,
            source_lines=source_lines,
            text_dir=Path(text_dir),
        )
        errors.extend(question_errors)
        details_by_question.append(details)

    type_counts = Counter(str(question.get("type")) for question in questions)
    paper_counts = Counter(
        paper_id
        for question in questions
        for paper_id in question.get("paper_ids", [])
        if isinstance(paper_id, str)
    )
    hint_counts = Counter(str(question.get("paper_hint")) for question in questions)
    difficulty_counts = Counter(
        str(question.get("difficulty", "unspecified")) for question in questions
    )
    if expected_count is not None and len(questions) != expected_count:
        errors.append(f"{split} 题数应为 {expected_count}，实际为 {len(questions)}")
    if expected_per_type is not None:
        expected_types = {kind: expected_per_type for kind in QUESTION_TYPES}
        if dict(type_counts) != expected_types:
            errors.append(
                f"{split} 六类题应各 {expected_per_type} 道，实际为 "
                + "，".join(f"{kind}={type_counts[kind]}" for kind in QUESTION_TYPES)
            )
    if expected_count == EXPECTED_QUESTION_COUNT and not (
        MIN_IMPLICIT_HINTS <= hint_counts["implicit"] <= MAX_IMPLICIT_HINTS
    ):
        errors.append(
            f"{split} 隐含线索题应约为 12 道，实际为 {hint_counts['implicit']}"
        )
    if expected_count == EXPECTED_QUESTION_COUNT and set(paper_counts) != split_papers:
        errors.append(
            f"{split} 目标论文覆盖不完整：缺少 {sorted(split_papers - set(paper_counts))}，"
            f"多出 {sorted(set(paper_counts) - split_papers)}"
        )

    normalized_queries: dict[str, str] = {}
    for question in questions:
        key = _normalize_text(str(question.get("question", "")))
        if key in normalized_queries:
            errors.append(
                f"近义重复查询：{normalized_queries[key]} 与 {question.get('id')}"
            )
        else:
            normalized_queries[key] = str(question.get("id"))
    highest_similarity = 0.0
    closest_pair: list[str] | None = None
    for left_index, left in enumerate(questions):
        for right in questions[left_index + 1 :]:
            score = _question_similarity(
                str(left.get("question", "")), str(right.get("question", ""))
            )
            if score > highest_similarity:
                highest_similarity = score
                closest_pair = [
                    str(left.get("id", "")),
                    str(right.get("id", "")),
                ]
            if score >= NEAR_DUPLICATE_THRESHOLD:
                errors.append(
                    f"近义重复查询：{left.get('id')} 与 {right.get('id')} "
                    f"相似度 {score:.3f}，达到阈值 {NEAR_DUPLICATE_THRESHOLD:.2f}"
                )

    if errors:
        raise QuestionBankError("\n".join(errors))

    mapped_flags: list[bool] = []
    coverage_flags: list[bool] = []
    equivalent_questions = 0
    numeric_facets = 0
    for details in details_by_question:
        mapped_flags.append(bool(details["mapped"]))
        coverage_flags.append(bool(details["coverage_cases_verified"]))
        equivalent_questions += int(details["equivalent_facet_count"] > 0)
        numeric_facets += int(details["numeric_facet_count"])

    return {
        "schema_version": 1,
        "split": split,
        "question_count": len(questions),
        "question_ids": [str(question["id"]) for question in questions],
        "paper_ids": sorted(paper_counts),
        "paper_counts": dict(sorted(paper_counts.items())),
        "type_counts": {
            kind: type_counts[kind] for kind in sorted(QUESTION_TYPES)
        },
        "hint_counts": {
            hint: hint_counts[hint] for hint in ("explicit", "implicit")
        },
        "implicit_hint_ratio": round(
            hint_counts["implicit"] / len(questions), 4
        ),
        "difficulty_counts": dict(sorted(difficulty_counts.items())),
        "corpus_fingerprint": corpus_fingerprint,
        "chunk_count": len(chunks),
        "all_evidence_mapped": all(mapped_flags),
        "all_coverage_cases_verified": all(coverage_flags),
        "equivalent_evidence_question_count": equivalent_questions,
        "numeric_facet_count": numeric_facets,
        "duplicate_check": {
            "question_pairs_checked": len(questions) * (len(questions) - 1) // 2,
            "threshold": NEAR_DUPLICATE_THRESHOLD,
            "highest_similarity": round(highest_similarity, 6),
            "closest_pair": closest_pair,
        },
        "answer_leakage_check": {
            "checked_questions": len(questions),
            "violations": 0,
        },
        "numeric_and_header_check": {
            "checked_facets": numeric_facets,
            "violations": 0,
        },
        "cross_paper_missing_side_check": {
            "checked_questions": type_counts["cross_paper"],
            "violations": 0,
        },
    }


def validate_split(
    split: str,
    *,
    question_root: Path = DEFAULT_QUESTION_ROOT,
    split_path: Path = DEFAULT_SPLIT_PATH,
    text_dir: Path = DEFAULT_TEXT_DIR,
) -> dict[str, Any]:
    questions = load_split_questions(split, question_root=question_root)
    return validate_questions(
        split,
        questions,
        split_path=split_path,
        text_dir=text_dir,
    )


def freeze_split(
    split: str,
    *,
    version: str,
    question_root: Path = DEFAULT_QUESTION_ROOT,
    frozen_root: Path = DEFAULT_FROZEN_ROOT,
    report_root: Path = DEFAULT_REPORT_ROOT,
    text_dir: Path = DEFAULT_TEXT_DIR,
) -> dict[str, Any]:
    """冻结一个划分；同一版本内容变化时拒绝覆盖。"""
    version = _safe_version(version)
    report = validate_split(
        split,
        question_root=question_root,
        text_dir=text_dir,
    )
    questions = load_split_questions(split, question_root=question_root)
    version_dir = Path(frozen_root) / version
    snapshot_path = version_dir / f"{split}.jsonl"
    manifest_path = version_dir / f"{split}.manifest.json"
    frozen_text = "".join(_canonical_line(question) + "\n" for question in questions)
    frozen_bytes = frozen_text.encode("utf-8")
    frozen_sha256 = _sha256_bytes(frozen_bytes)

    if snapshot_path.exists():
        existing_bytes = snapshot_path.read_bytes()
        if existing_bytes != frozen_bytes:
            raise QuestionBankError(
                f"冻结版本 {version}/{split} 已存在且内容不同；"
                "请保留旧版并改用新的版本名"
            )
        existing_manifest = _read_json_object(manifest_path, "冻结清单")
        if existing_manifest.get("frozen_sha256") != frozen_sha256:
            raise QuestionBankError(f"冻结版本 {version}/{split} 的清单校验失败")
        return existing_manifest

    if manifest_path.exists():
        raise QuestionBankError(
            f"冻结版本 {version}/{split} 缺少快照，现有清单不可用"
        )

    manifest = {
        "schema_version": 1,
        "bank_version": version,
        "split": split,
        "status": "frozen",
        "frozen_at": FROZEN_AT,
        "question_count": len(questions),
        "question_ids": [question["id"] for question in questions],
        "frozen_path": display_path(snapshot_path),
        "frozen_sha256": frozen_sha256,
        "corpus_fingerprint": report["corpus_fingerprint"],
        "chunk_count": report["chunk_count"],
        "type_counts": report["type_counts"],
        "hint_counts": report["hint_counts"],
        "validation_summary": {
            "all_evidence_mapped": True,
            "all_coverage_cases_verified": True,
            "duplicate_check": report["duplicate_check"],
        },
    }
    _atomic_write_text(snapshot_path, frozen_text)
    _write_json(manifest_path, manifest)
    report_path = Path(report_root) / f"{split}-quality.json"
    _write_json(report_path, {**report, "bank_version": version, "status": "frozen"})
    if (
        Path(frozen_root).resolve() == DEFAULT_FROZEN_ROOT.resolve()
        and Path(report_root).resolve() == DEFAULT_REPORT_ROOT.resolve()
    ):
        _refresh_bank_manifest(version, Path(frozen_root), Path(report_root))
    return manifest


def _refresh_bank_manifest(
    version: str,
    frozen_root: Path,
    report_root: Path,
) -> dict[str, Any] | None:
    split_manifests = {
        split: frozen_root / version / f"{split}.manifest.json"
        for split in VALID_SPLITS
    }
    if not all(path.is_file() for path in split_manifests.values()):
        return None
    splits: dict[str, Any] = {}
    total = 0
    for split in VALID_SPLITS:
        manifest = _read_json_object(split_manifests[split], "冻结清单")
        report = _read_json_object(
            report_root / f"{split}-quality.json", "题库质量报告"
        )
        total += int(manifest["question_count"])
        splits[split] = {
            "question_count": manifest["question_count"],
            "frozen_path": manifest["frozen_path"],
            "frozen_sha256": manifest["frozen_sha256"],
            "manifest_path": display_path(split_manifests[split]),
            "quality_report_path": display_path(
                report_root / f"{split}-quality.json"
            ),
            "type_counts": manifest["type_counts"],
            "hint_counts": manifest["hint_counts"],
            "paper_counts": report["paper_counts"],
            "difficulty_counts": report["difficulty_counts"],
        }
    payload = {
        "schema_version": 1,
        "bank_version": version,
        "status": "frozen",
        "frozen_at": FROZEN_AT,
        "total_question_count": total,
        "split_count": len(VALID_SPLITS),
        "corpus_fingerprint": report["corpus_fingerprint"],
        "chunk_count": report["chunk_count"],
        "splits": splits,
        "review_ledger_path": display_path(RETRIEVAL_ROOT / "review_ledger.json"),
    }
    _write_json(DEFAULT_BANK_MANIFEST_PATH, payload)
    return payload


def load_frozen_split(
    version: str,
    split: str,
    *,
    frozen_root: Path = DEFAULT_FROZEN_ROOT,
) -> list[dict[str, Any]]:
    version = _safe_version(version)
    _split_prefix(split)
    version_dir = Path(frozen_root) / version
    manifest_path = version_dir / f"{split}.manifest.json"
    manifest = _read_json_object(manifest_path, "冻结清单")
    if manifest.get("bank_version") != version or manifest.get("split") != split:
        raise QuestionBankError("冻结清单版本或划分不匹配")
    snapshot_path = version_dir / f"{split}.jsonl"
    if not snapshot_path.is_file():
        raise QuestionBankError(f"冻结快照不存在：{display_path(snapshot_path)}")
    payload = snapshot_path.read_bytes()
    if _sha256_bytes(payload) != manifest.get("frozen_sha256"):
        raise QuestionBankError(f"冻结快照校验失败：{display_path(snapshot_path)}")
    try:
        records = [
            strict_json_loads(
                line,
                description="冻结快照",
                path=snapshot_path,
                line_number=line_number,
            )
            for line_number, line in enumerate(
                payload.decode("utf-8").splitlines(), start=1
            )
            if line.strip()
        ]
    except (UnicodeDecodeError, ValueError) as error:
        raise QuestionBankError("冻结快照不是合法 UTF-8 JSONL") from error
    if any(not isinstance(record, dict) for record in records):
        raise QuestionBankError("冻结快照必须是 JSON 对象行")
    if (
        len(records) != manifest.get("question_count")
        or [record.get("id") for record in records] != manifest.get("question_ids")
    ):
        raise QuestionBankError("冻结快照的题数或题号与清单不一致")
    return records
