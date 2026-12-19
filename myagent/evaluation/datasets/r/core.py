"""D03 参考 R 题库：证据映射、固定查询与数据集校验。"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

from myagent.corpus.chunk_store import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_STORE_MANIFEST_PATH,
    load_chunk_records,
    validate_chunk_records,
)
from myagent.corpus.chunking import clean_document
from myagent.corpus.catalog import (
    DEFAULT_METADATA_PATH,
    DEFAULT_SPLIT_PATH,
    DEFAULT_TEXT_DIR,
    PROJECT_ROOT,
    SPLIT_SEED,
    display_path,
    load_metadata,
    split_paper_ids,
)


DEFAULT_R_SOURCE_PATH = (
    PROJECT_ROOT / "reference" / "eval" / "data" / "R.jsonl"
)
DEFAULT_R_CANDIDATE_PATH = PROJECT_ROOT / "data" / "R.jsonl"
DEFAULT_R_MAPPING_REPORT_PATH = (
    PROJECT_ROOT / "data" / "t08_r_mapping_report.json"
)
DEFAULT_R_VALIDATION_REPORT_PATH = (
    PROJECT_ROOT / "data" / "t08_r_validation_report.json"
)
DEFAULT_R_KEYWORD_PROPOSALS_PATH = (
    PROJECT_ROOT / "data" / "t08_r_keyword_proposals.json"
)
DEFAULT_OLD_CHUNKS_PATH = (
    PROJECT_ROOT / "reference" / "corpus" / "chunks.jsonl"
)
DEFAULT_R_FROZEN_PATH = PROJECT_ROOT / "data" / "R100.jsonl"
DEFAULT_R100_QUERIES_PATH = PROJECT_ROOT / "data" / "t09_r100_queries.jsonl"
DEFAULT_R_FREEZE_REPORT_PATH = (
    PROJECT_ROOT / "data" / "t09_r100_freeze_report.json"
)
DEFAULT_R100_VALIDATION_REPORT_PATH = (
    PROJECT_ROOT / "data" / "t09_r100_validation_report.json"
)
DEFAULT_T09_SIMULATION_DIR = PROJECT_ROOT / "data" / "t09_simulation"
DEFAULT_R_HANDWRITTEN_PATH = PROJECT_ROOT / "data" / "r_handwritten.jsonl"
DEFAULT_R_HUMAN_REVIEWS_PATH = PROJECT_ROOT / "data" / "r_human_reviews.jsonl"
DEFAULT_T09_REFERENCE_REVISIONS_PATH = (
    PROJECT_ROOT / "data" / "t09_reference_revisions.json"
)
SCHEMA_VERSION = 1
TASK_NAME = "D03 T08"
MAPPING_RULE_VERSION = "t08_v1"
MAPPING_RULE = (
    "support_quote 先按折叠空白精确匹配；未命中时仅拼接两个字母数字字符之间的"
    "行尾连字符与换行；定位到的清洗文本区间再映射到当前块库。"
)
KEYWORDS_REVIEW_STATUS = "model_proposed_pending_learner_review"
KEYWORDS_REVIEW_STATUS_SIM_APPROVED = (
    "simulated_human_reviewer_approved_pending_learner_review"
)
KEYWORDS_REVIEW_STATUS_SIM_REVISED = (
    "simulated_human_reviewer_revised_pending_learner_review"
)
REVIEW_STATUS = "model_assisted_pending_human_review"
REVIEW_STATUS_SIM_APPROVED = (
    "simulated_human_reviewer_approved_pending_learner_review"
)
REVIEW_STATUS_SIM_REVISION_APPLIED = (
    "simulated_human_reviewer_revision_applied_pending_learner_review"
)
REVIEW_STATUS_LEARNER_REVIEWED_EDITS = (
    "learner_reviewed_with_t09_edits_pending_learner_review"
)
REVIEW_STATUS_LEARNER_WRITTEN_REVIEWED = "learner_written_and_reviewed"
SIMULATED_WRITER_AGENT = "simulated_human_writer_agent"
SIMULATED_REVIEWER_AGENT = "simulated_human_reviewer_agent"
FROZEN_DATASET_REVISION = "t09_frozen_v1"
FREEZE_MAPPING_RULE_VERSION = "t09_freeze_v1"
FREEZE_MAPPING_RULE = (
    "冻结版以 T08 候选映射为基础，应用歧义裁决、参考题修订、关键词复核与"
    "手写题合并；定位器先折叠空白精确匹配，再按与 clean_document 一致的"
    "换行连字符规则修复（仅在字母后接小写字母时去掉行尾连字符，保留 "
    "GPT-4 与 SELF-RAG 的连字符），并保留旧连字符规则作为兼容回退。"
)
FROZEN_REFERENCE_COUNT = 90
FROZEN_HANDWRITTEN_COUNT = 10
KEYWORD_MIN_TOKENS = 5
KEYWORD_MAX_TOKENS = 10
FROZEN_REVIEW_STATUSES = {
    REVIEW_STATUS,
    REVIEW_STATUS_SIM_APPROVED,
    REVIEW_STATUS_SIM_REVISION_APPLIED,
    REVIEW_STATUS_LEARNER_REVIEWED_EDITS,
    REVIEW_STATUS_LEARNER_WRITTEN_REVIEWED,
}
FROZEN_SIMULATED_REVIEW_STATUSES = {
    REVIEW_STATUS_SIM_APPROVED,
    REVIEW_STATUS_SIM_REVISION_APPLIED,
}
FROZEN_LEARNER_REVIEW_STATUSES = {
    REVIEW_STATUS_LEARNER_REVIEWED_EDITS,
    REVIEW_STATUS_LEARNER_WRITTEN_REVIEWED,
}
FROZEN_KEYWORD_REVIEW_STATUSES = {
    KEYWORDS_REVIEW_STATUS,
    KEYWORDS_REVIEW_STATUS_SIM_APPROVED,
    KEYWORDS_REVIEW_STATUS_SIM_REVISED,
}
MAPPING_STATUSES = ("unique", "multiple", "cross_block", "unlocated")
MATCH_MODES = ("exact", "hyphen_repair", "unlocated")
EVIDENCE_ROLE_INDEPENDENT = "independent_support"
EVIDENCE_ROLE_JOINT = "joint_required"
EVIDENCE_ROLES = (EVIDENCE_ROLE_INDEPENDENT, EVIDENCE_ROLE_JOINT)
EVIDENCE_ADDED_STAGE = "t09_freeze"
QUOTA_PER_PAPER = 5
EXPECTED_PAPER_COUNT = 20
EXPECTED_DEV_RECORDS = 50
EXPECTED_VAL_RECORDS = 50


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def normalize_question(text: str) -> str:
    normalized = re.sub(
        r"\s+", " ", unicodedata.normalize("NFKC", text)
    ).strip().casefold()
    return normalized.rstrip("?？。.!！")


def _load_json(path: Path, label: str) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{label}不存在：{path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{label}不是合法 JSON：{error.msg}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{label}必须是 JSON 对象")
    return payload


def _load_jsonl_with_lines(path: Path, label: str) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{label}不存在：{path}")
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"{label}第 {line_number} 行不是合法 JSON：{error.msg}"
            ) from error
        if not isinstance(record, dict):
            raise ValueError(f"{label}第 {line_number} 行必须是 JSON 对象")
        records.append({"_line": line_number, **record})
    return records


def _source_records(path: Path, label: str) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{label}不存在：{path}")
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"{label}第 {line_number} 行不是合法 JSON：{error.msg}"
            ) from error
        if not isinstance(record, dict):
            raise ValueError(f"{label}第 {line_number} 行必须是 JSON 对象")
        record["_line"] = line_number
        records.append(record)
    return records


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(
        Path(path).read_text(encoding="utf-8").encode("utf-8")
    ).hexdigest()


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


def _write_json_atomic(path: Path, payload: object) -> None:
    _atomic_write_text(
        path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    )


def _write_jsonl_atomic(path: Path, records: Sequence[dict[str, Any]]) -> None:
    _atomic_write_text(
        path,
        "".join(
            json.dumps(record, ensure_ascii=False) + "\n"
            for record in records
        ),
    )


def _is_ascii_alnum(char: str) -> bool:
    return char.isascii() and char.isalnum()


class _PaperTextIndex:
    """把原始 TXT 的行列位置、清洗文本位置和查询定位对齐起来。"""

    def __init__(self, paper_id: str, raw_text: str) -> None:
        self.paper_id = paper_id
        self.raw_text = raw_text
        self.raw_lines = raw_text.splitlines()
        self.norm_lines: list[tuple[int, str]] = []
        for line_number, raw_line in enumerate(self.raw_lines, start=1):
            normalized = normalize_whitespace(raw_line)
            if normalized:
                self.norm_lines.append((line_number, normalized))

        expected_clean = clean_document(paper_id, raw_text).text
        self.clean_text, self.clean_locs = self._build_clean_alignment()
        if self.clean_text != expected_clean:
            raise ValueError(
                f"论文 {paper_id} 的原文与清洗文本对齐失败，无法可靠映射证据"
            )
        self.loc_to_clean = {
            loc: index
            for index, loc in enumerate(self.clean_locs)
            if loc is not None
        }
        self.exact_haystack = self._build_haystack(mode="exact")
        self.clean_repair_haystack = self._build_haystack(
            mode="clean_repair"
        )
        self.legacy_repair_haystack = self._build_haystack(
            mode="legacy_repair"
        )

    def _build_clean_alignment(
        self,
    ) -> tuple[str, list[tuple[int, int] | None]]:
        normalized_by_line = dict(self.norm_lines)
        chars: list[str] = []
        locs: list[tuple[int, int] | None] = []
        pending: list[int] = []

        def flush() -> None:
            paragraph_chars: list[str] = []
            paragraph_locs: list[tuple[int, int] | None] = []
            for line_number in pending:
                line_text = normalized_by_line[line_number]
                if paragraph_chars:
                    previous = paragraph_chars[-1]
                    next_char = line_text[0]
                    if previous == "-":
                        if (
                            len(paragraph_chars) >= 2
                            and paragraph_chars[-2].isascii()
                            and paragraph_chars[-2].isalpha()
                            and next_char.isascii()
                            and next_char.islower()
                        ):
                            paragraph_chars.pop()
                            paragraph_locs.pop()
                    else:
                        paragraph_chars.append(" ")
                        paragraph_locs.append(None)
                for column, char in enumerate(line_text):
                    paragraph_chars.append(char)
                    paragraph_locs.append((line_number, column))
            if paragraph_chars:
                if chars:
                    chars.append(" ")
                    locs.append(None)
                chars.extend(paragraph_chars)
                locs.extend(paragraph_locs)

        for line_number, raw_line in enumerate(self.raw_lines, start=1):
            if raw_line.strip():
                pending.append(line_number)
            else:
                flush()
                pending = []
        flush()
        return "".join(chars), locs

    def _build_haystack(
        self, *, mode: str
    ) -> tuple[str, list[tuple[int, int] | None]]:
        chars: list[str] = []
        locs: list[tuple[int, int] | None] = []
        previous: str | None = None
        for line_number, line_text in self.norm_lines:
            if previous is not None:
                if mode == "exact":
                    chars.append(" ")
                    locs.append(None)
                elif mode == "clean_repair":
                    if previous.endswith("-"):
                        if (
                            len(previous) >= 2
                            and previous[-2].isascii()
                            and previous[-2].isalpha()
                            and line_text[0].isascii()
                            and line_text[0].islower()
                        ):
                            chars.pop()
                            locs.pop()
                    else:
                        chars.append(" ")
                        locs.append(None)
                elif mode == "legacy_repair":
                    if (
                        previous.endswith("-")
                        and len(previous) >= 2
                        and _is_ascii_alnum(previous[-2])
                        and _is_ascii_alnum(line_text[0])
                    ):
                        chars.pop()
                        locs.pop()
                    else:
                        chars.append(" ")
                        locs.append(None)
                else:
                    raise ValueError(f"未知 haystack 模式：{mode}")
            for column, char in enumerate(line_text):
                chars.append(char)
                locs.append((line_number, column))
            previous = line_text
        return "".join(chars), locs

    @staticmethod
    def _find_all(haystack: str, needle: str) -> list[int]:
        positions: list[int] = []
        start = 0
        while True:
            index = haystack.find(needle, start)
            if index < 0:
                break
            positions.append(index)
            start = index + 1
        return positions

    def locate(self, quote: str) -> dict[str, Any]:
        normalized_quote = normalize_whitespace(quote)
        if not normalized_quote:
            return {
                "match_mode": "unlocated",
                "occurrences_in_source": 0,
                "positions": [],
            }
        candidates = (
            ("exact", self.exact_haystack),
            ("hyphen_repair", self.clean_repair_haystack),
            ("hyphen_repair", self.legacy_repair_haystack),
        )
        match_mode = "unlocated"
        haystack: str = ""
        locs: list[tuple[int, int] | None] = []
        positions: list[int] = []
        for candidate_mode, (candidate_haystack, candidate_locs) in candidates:
            found = self._find_all(candidate_haystack, normalized_quote)
            if found:
                match_mode = candidate_mode
                haystack = candidate_haystack
                locs = candidate_locs
                positions = found
                break
        if not positions:
            return {
                "match_mode": "unlocated",
                "occurrences_in_source": 0,
                "positions": [],
            }
        spans: list[dict[str, int]] = []
        for position in positions:
            matched_locs = [
                loc
                for loc in locs[position : position + len(normalized_quote)]
                if loc is not None
            ]
            if not matched_locs:
                continue
            first_loc = matched_locs[0]
            last_loc = matched_locs[-1]
            spans.append(
                {
                    "line_start": first_loc[0],
                    "line_end": last_loc[0],
                    "clean_char_start": self.loc_to_clean[first_loc],
                    "clean_char_end": self.loc_to_clean[last_loc] + 1,
                }
            )
        return {
            "match_mode": match_mode,
            "occurrences_in_source": len(spans),
            "positions": spans,
        }


def _chunk_sort_key(chunk: dict[str, Any]) -> tuple[int, int]:
    return (
        int(chunk.get("chunk_index", 0)),
        int(chunk.get("char_start", 0)),
    )


def _classify_evidence(
    paper_chunks: Sequence[dict[str, Any]], located: dict[str, Any]
) -> dict[str, Any]:
    if located["match_mode"] == "unlocated":
        return {
            "occurrences_in_source": 0,
            "source_line_start": None,
            "source_line_end": None,
            "clean_char_start": None,
            "clean_char_end": None,
            "source_positions": [],
            "mapping_status": "unlocated",
            "candidate_new_chunk_ids": [],
            "overlap_new_chunk_ids": [],
        }

    occurrences = located["occurrences_in_source"]
    ordered_chunks = sorted(paper_chunks, key=_chunk_sort_key)
    candidate_chunks: dict[str, dict[str, Any]] = {}
    overlap_chunks: dict[str, dict[str, Any]] = {}
    for span in located["positions"]:
        start = span["clean_char_start"]
        end = span["clean_char_end"]
        for chunk in ordered_chunks:
            chunk_start = int(chunk["char_start"])
            chunk_end = int(chunk["char_end"])
            if chunk_start < end and start < chunk_end:
                overlap_chunks[str(chunk["chunk_id"])] = chunk
            if chunk_start <= start and end <= chunk_end:
                candidate_chunks[str(chunk["chunk_id"])] = chunk

    ordered_candidates = [
        str(chunk["chunk_id"])
        for chunk in sorted(candidate_chunks.values(), key=_chunk_sort_key)
    ]
    ordered_overlaps = [
        str(chunk["chunk_id"])
        for chunk in sorted(overlap_chunks.values(), key=_chunk_sort_key)
    ]
    if occurrences > 1:
        status = "multiple"
    elif len(ordered_candidates) == 1:
        status = "unique"
    elif len(ordered_candidates) > 1:
        status = "multiple"
    elif len(ordered_overlaps) >= 2:
        status = "cross_block"
    else:
        status = "unlocated"

    first_span = located["positions"][0] if occurrences == 1 else None
    return {
        "occurrences_in_source": occurrences,
        "source_line_start": (
            first_span["line_start"] if first_span else None
        ),
        "source_line_end": first_span["line_end"] if first_span else None,
        "clean_char_start": (
            first_span["clean_char_start"] if first_span else None
        ),
        "clean_char_end": (
            first_span["clean_char_end"] if first_span else None
        ),
        "source_positions": located["positions"],
        "mapping_status": status,
        "candidate_new_chunk_ids": (
            ordered_candidates if status in {"unique", "multiple"} else []
        ),
        "overlap_new_chunk_ids": ordered_overlaps,
    }


def _overall_mapping_status(statuses: Sequence[str]) -> str:
    if "unlocated" in statuses:
        return "unlocated"
    if "cross_block" in statuses:
        return "cross_block"
    if "multiple" in statuses:
        return "multiple"
    return "unique"


def _load_split(path: Path) -> tuple[dict[str, str], dict[str, Any]]:
    split = _load_json(path, "论文划分")
    dev = list(split.get("dev", []))
    val = list(split.get("val", []))
    paper_split: dict[str, str] = {}
    for paper_id in dev:
        paper_split[str(paper_id)] = "dev"
    for paper_id in val:
        paper_split[str(paper_id)] = "val"
    return paper_split, split


def _load_old_chunks(path: Path) -> dict[str, dict[str, Any]]:
    records = _load_jsonl_with_lines(path, "旧块库")
    mapping: dict[str, dict[str, Any]] = {}
    for record in records:
        chunk_id = record.get("chunk_id")
        if not isinstance(chunk_id, str) or not chunk_id:
            raise ValueError(
                f"旧块库第 {record['_line']} 行缺少 chunk_id"
            )
        mapping[chunk_id] = record
    return mapping


def _load_keyword_proposals(path: Path) -> tuple[dict[str, str], dict[str, Any]]:
    payload = _load_json(path, "英文关键词提案")
    proposals = payload.get("proposals")
    if not isinstance(proposals, dict):
        raise ValueError("英文关键词提案缺少 proposals 对象")
    normalized = {
        str(key): str(value).strip()
        for key, value in proposals.items()
    }
    return normalized, payload


def _empty_counter(keys: Sequence[str]) -> dict[str, int]:
    return {key: 0 for key in keys}


def map_r_dataset(
    *,
    source_path: Path = DEFAULT_R_SOURCE_PATH,
    old_chunks_path: Path = DEFAULT_OLD_CHUNKS_PATH,
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    chunks_manifest_path: Path = DEFAULT_STORE_MANIFEST_PATH,
    split_path: Path = DEFAULT_SPLIT_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    text_dir: Path = DEFAULT_TEXT_DIR,
    keyword_proposals_path: Path = DEFAULT_R_KEYWORD_PROPOSALS_PATH,
    output_path: Path = DEFAULT_R_CANDIDATE_PATH,
    report_path: Path = DEFAULT_R_MAPPING_REPORT_PATH,
) -> dict[str, Any]:
    source_records = _source_records(source_path, "参考 R 题库")
    old_chunks = _load_old_chunks(old_chunks_path)
    current_chunks = load_chunk_records(chunks_path)
    validate_chunk_records(current_chunks)
    chunks_by_paper: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for chunk in current_chunks:
        chunks_by_paper[str(chunk["paper_id"])].append(chunk)
    paper_split, split_payload = _load_split(split_path)
    keyword_proposals, keyword_payload = _load_keyword_proposals(
        keyword_proposals_path
    )
    manifest = _load_json(chunks_manifest_path, "块库清单")

    text_indexes: dict[str, _PaperTextIndex] = {}
    mapped_records: list[dict[str, Any]] = []
    status_counts = _empty_counter(MAPPING_STATUSES)
    mode_counts = _empty_counter(MATCH_MODES)
    split_status_counts: dict[str, dict[str, int]] = {
        "dev": _empty_counter(MAPPING_STATUSES),
        "val": _empty_counter(MAPPING_STATUSES),
    }
    split_record_counts = {"dev": 0, "val": 0}
    per_paper: dict[str, dict[str, Any]] = {}
    ambiguous_items: list[dict[str, Any]] = []
    review_counts: Counter[str] = Counter()
    keywords_review_counts: Counter[str] = Counter()
    multi_evidence_count = 0

    for source in source_records:
        line_number = int(source["_line"])
        record_id = str(source.get("id", "")).strip()
        if not record_id:
            raise ValueError(f"参考 R 题库第 {line_number} 行缺少 id")
        old_ids = source.get("ground_truth_chunk_ids")
        if not isinstance(old_ids, list) or not old_ids:
            raise ValueError(
                f"参考 R 题库第 {line_number} 行（{record_id}）缺少旧证据 ID"
            )
        old_ids = [str(item) for item in old_ids]
        prefixes = {old_id.split(":", 1)[0] for old_id in old_ids}
        if len(prefixes) != 1:
            raise ValueError(
                f"参考 R 题库第 {line_number} 行（{record_id}）的旧证据 ID "
                f"不属于同一篇论文：{', '.join(old_ids)}"
            )
        paper_id = next(iter(prefixes))
        if paper_id not in paper_split:
            raise ValueError(
                f"参考 R 题库第 {line_number} 行（{record_id}）的论文 "
                f"{paper_id} 不在固定划分中"
            )
        split_name = paper_split[paper_id]
        quote = str(source.get("support_quote", ""))
        if not normalize_whitespace(quote):
            raise ValueError(
                f"参考 R 题库第 {line_number} 行（{record_id}）缺少 support_quote"
            )
        if not isinstance(keyword_proposals.get(record_id), str) or not (
            keyword_proposals.get(record_id, "").strip()
        ):
            raise ValueError(
                f"英文关键词提案缺少 {record_id}（第 {line_number} 行）"
            )
        keywords = keyword_proposals[record_id].strip()
        query = str(source.get("query", ""))
        if not query.strip():
            raise ValueError(
                f"参考 R 题库第 {line_number} 行（{record_id}）缺少 query"
            )

        if paper_id not in text_indexes:
            txt_path = Path(text_dir) / f"{paper_id}.txt"
            if not txt_path.is_file():
                raise FileNotFoundError(f"缺少论文 TXT：{txt_path}")
            text_indexes[paper_id] = _PaperTextIndex(
                paper_id, txt_path.read_text(encoding="utf-8")
            )
        located = text_indexes[paper_id].locate(quote)

        evidence_records: list[dict[str, Any]] = []
        for evidence_index, old_id in enumerate(old_ids):
            old_chunk = old_chunks.get(old_id)
            if old_chunk is None:
                raise ValueError(
                    f"参考 R 题库第 {line_number} 行（{record_id}）引用了"
                    f"旧块库中不存在的旧证据 ID：{old_id}"
                )
            old_paper_id = str(
                old_chunk.get("paper_id", old_id.split(":", 1)[0])
            )
            if old_paper_id != paper_id:
                raise ValueError(
                    f"参考 R 题库第 {line_number} 行（{record_id}）的旧证据 "
                    f"{old_id} 属于论文 {old_paper_id}，与 {paper_id} 不一致"
                )
            if normalize_whitespace(quote) not in normalize_whitespace(
                str(old_chunk.get("text", ""))
            ):
                raise ValueError(
                    f"参考 R 题库第 {line_number} 行（{record_id}）的 "
                    f"support_quote 不在旧证据 {old_id} 的正文中"
                )
            classification = _classify_evidence(
                chunks_by_paper.get(paper_id, []), located
            )
            evidence_records.append(
                {
                    "evidence_index": evidence_index,
                    "old_chunk_id": old_id,
                    "old_chunk_paper_id": old_paper_id,
                    "support_quote": quote,
                    "match_mode": located["match_mode"],
                    **classification,
                }
            )

        standard_ids: list[str] = []
        for evidence in evidence_records:
            if evidence["mapping_status"] == "unique":
                for chunk_id in evidence["candidate_new_chunk_ids"]:
                    if chunk_id not in standard_ids:
                        standard_ids.append(chunk_id)
        statuses = [
            evidence["mapping_status"] for evidence in evidence_records
        ]
        overall_status = _overall_mapping_status(statuses)
        is_multi_evidence = (
            len(evidence_records) > 1 or len(standard_ids) > 1
        )
        if is_multi_evidence:
            multi_evidence_count += 1
        queries = {
            "A_zh_original": query,
            "B_zh_plus_en_keywords": f"{query} {keywords}",
            "english_keywords": keywords,
            "keywords_review_status": KEYWORDS_REVIEW_STATUS,
            "keywords_human_reviewed": False,
        }
        record = {
            "schema_version": SCHEMA_VERSION,
            "id": record_id,
            "paper_id": paper_id,
            "split": split_name,
            "query": query,
            "queries": queries,
            "reference_answer": str(source.get("reference_answer", "")),
            "support_quote": quote,
            "evidence": evidence_records,
            "ground_truth_chunk_ids": standard_ids,
            "source": {
                "dataset": display_path(source_path),
                "source_id": record_id,
                "old_ground_truth_chunk_ids": old_ids,
                "provenance": str(source.get("provenance", "")),
                "synthetic": bool(source.get("synthetic", False)),
                "annotation_status": str(
                    source.get("annotation_status", "")
                ),
            },
            "mapping": {
                "revision": 1,
                "rule_version": MAPPING_RULE_VERSION,
                "rule": MAPPING_RULE,
                "overall_status": overall_status,
                "requires_human_review": True,
            },
            "review": {
                "status": REVIEW_STATUS,
                "human_reviewed": False,
                "human_reviewed_scope": None,
                "learner_handwritten": False,
                "notes": (
                    "来自参考 R 草稿的自动证据映射；问题、答案、引句、关键词"
                    "和证据映射均未经过学习者人工复核。"
                ),
            },
        }
        mapped_records.append(record)

        status_counts[overall_status] += 1
        mode_counts[located["match_mode"]] += 1
        split_status_counts[split_name][overall_status] += 1
        split_record_counts[split_name] += 1
        review_counts[REVIEW_STATUS] += 1
        keywords_review_counts[KEYWORDS_REVIEW_STATUS] += 1
        paper_summary = per_paper.setdefault(
            paper_id,
            {
                "split": split_name,
                "record_count": 0,
                "statuses": _empty_counter(MAPPING_STATUSES),
            },
        )
        paper_summary["record_count"] += 1
        paper_summary["statuses"][overall_status] += 1
        if overall_status != "unique":
            ambiguous_items.append(
                {
                    "id": record_id,
                    "paper_id": paper_id,
                    "split": split_name,
                    "mapping_status": overall_status,
                    "match_mode": located["match_mode"],
                    "occurrences_in_source": located[
                        "occurrences_in_source"
                    ],
                    "candidate_new_chunk_ids": evidence_records[0][
                        "candidate_new_chunk_ids"
                    ],
                    "overlap_new_chunk_ids": evidence_records[0][
                        "overlap_new_chunk_ids"
                    ],
                }
            )

    _write_jsonl_atomic(output_path, mapped_records)
    report = {
        "schema_version": SCHEMA_VERSION,
        "task": TASK_NAME,
        "status": "mapped",
        "mapping_revision": 1,
        "rule_version": MAPPING_RULE_VERSION,
        "rule": MAPPING_RULE,
        "inputs": {
            "source_r": {
                "path": display_path(source_path),
                "sha256": _sha256_file(source_path),
                "record_count": len(source_records),
            },
            "old_chunks": {
                "path": display_path(old_chunks_path),
                "sha256": _sha256_file(old_chunks_path),
                "chunk_count": len(old_chunks),
            },
            "current_chunks": {
                "path": display_path(chunks_path),
                "sha256": _sha256_file(chunks_path),
                "chunk_count": len(current_chunks),
                "policy_id": manifest.get("policy", {}).get("policy_id"),
                "corpus_fingerprint_sha256": manifest.get("corpus", {}).get(
                    "fingerprint_sha256"
                ),
            },
            "split": {
                "path": display_path(split_path),
                "seed": split_payload.get("seed"),
                "dev_paper_count": len(split_payload.get("dev", [])),
                "val_paper_count": len(split_payload.get("val", [])),
            },
            "keyword_proposals": {
                "path": display_path(keyword_proposals_path),
                "sha256": _sha256_file(keyword_proposals_path),
                "status": str(
                    keyword_payload.get(
                        "status", "model_proposed_pending_learner_review"
                    )
                ),
                "human_reviewed": bool(
                    keyword_payload.get("human_reviewed", False)
                ),
            },
        },
        "outputs": {
            "candidate_dataset": display_path(output_path),
            "report": display_path(report_path),
        },
        "summary": {
            "record_count": len(mapped_records),
            "paper_count": len(per_paper),
            "split_record_counts": split_record_counts,
            "mapping_statuses": status_counts,
            "quote_match_modes": mode_counts,
            "standard_evidence_records": sum(
                1 for record in mapped_records if record["ground_truth_chunk_ids"]
            ),
            "ambiguous_record_count": len(ambiguous_items),
            "multi_evidence_item_count": multi_evidence_count,
            "review_status_counts": dict(review_counts),
            "keywords_review_status_counts": dict(keywords_review_counts),
        },
        "mapping_statuses_by_split": split_status_counts,
        "per_paper": {
            paper_id: per_paper[paper_id] for paper_id in sorted(per_paper)
        },
        "ambiguous_items": ambiguous_items,
    }
    _write_json_atomic(report_path, report)
    return report


class RValidationError(ValueError):
    def __init__(self, errors: Sequence[dict[str, Any]]) -> None:
        self.errors = list(errors)
        super().__init__("\n".join(str(error["location"]) for error in errors))


def _format_error_location(
    dataset_label: str,
    line: int | None,
    record_id: str | None,
    path: str,
    message: str,
) -> str:
    path_suffix = f" {path}" if path else ""
    if line is not None:
        id_suffix = f"（{record_id}）" if record_id else ""
        return (
            f"{dataset_label} 第 {line} 行{id_suffix}{path_suffix}：{message}"
        )
    return f"{dataset_label} 整体{path_suffix}：{message}"


def _strip_letter_hyphens(text: str) -> str:
    return re.sub(r"-(?=[A-Za-z])", "", text)


def _quote_in_text(quote: str, text: str) -> str | None:
    normalized_quote = normalize_whitespace(quote)
    normalized_text = normalize_whitespace(text)
    if normalized_quote in normalized_text:
        return "exact"
    if _strip_letter_hyphens(normalized_quote) in _strip_letter_hyphens(
        normalized_text
    ):
        return "hyphen_normalized"
    return None


def _keyword_tokens(keywords: str) -> list[str]:
    return keywords.split()


def validate_r_dataset(
    *,
    dataset_path: Path = DEFAULT_R_CANDIDATE_PATH,
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    chunks_manifest_path: Path = DEFAULT_STORE_MANIFEST_PATH,
    split_path: Path = DEFAULT_SPLIT_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    text_dir: Path = DEFAULT_TEXT_DIR,
    old_chunks_path: Path = DEFAULT_OLD_CHUNKS_PATH,
    report_path: Path | None = None,
    stage: str = "auto",
) -> dict[str, Any]:
    if stage not in {"auto", "candidate", "frozen"}:
        raise ValueError(f"未知校验阶段：{stage!r}")
    dataset_label = display_path(dataset_path)
    errors: list[dict[str, Any]] = []
    error_categories: set[str] = set()

    def add_error(
        category: str,
        path: str,
        message: str,
        *,
        line: int | None = None,
        record_id: str | None = None,
    ) -> None:
        error_categories.add(category)
        errors.append(
            {
                "category": category,
                "line": line,
                "id": record_id,
                "path": path,
                "message": message,
                "location": _format_error_location(
                    dataset_label, line, record_id, path, message
                ),
            }
        )

    current_chunks = load_chunk_records(chunks_path)
    validate_chunk_records(current_chunks)
    chunk_by_id = {
        str(chunk["chunk_id"]): chunk for chunk in current_chunks
    }
    chunks_by_paper: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for chunk in current_chunks:
        chunks_by_paper[str(chunk["paper_id"])].append(chunk)

    manifest = _load_json(chunks_manifest_path, "块库清单")
    chunks_sha256 = _sha256_file(chunks_path)
    manifest_store = manifest.get("store", {})
    if not isinstance(manifest_store, dict) or manifest_store.get(
        "chunks_sha256"
    ) != chunks_sha256:
        add_error(
            "chunk_existence",
            "chunks",
            "块文件摘要与块库清单不一致，当前块库可能已过期或被修改",
        )
    if manifest_store.get("chunk_count") != len(current_chunks):
        add_error(
            "chunk_existence",
            "chunks",
            "块文件块数与块库清单不一致",
        )

    split = _load_json(split_path, "论文划分")
    dev_papers = [str(item) for item in split.get("dev", [])]
    val_papers = [str(item) for item in split.get("val", [])]
    paper_to_split: dict[str, str] = {}
    for paper_id in dev_papers:
        paper_to_split[paper_id] = "dev"
    for paper_id in val_papers:
        paper_to_split[paper_id] = "val"
    split_seed = split.get("seed")
    if split_seed != SPLIT_SEED:
        add_error(
            "split_50_50",
            "split.seed",
            f"固定划分 seed 应为 {SPLIT_SEED}，实际为 {split_seed}",
        )
    if len(dev_papers) != 10 or len(val_papers) != 10:
        add_error(
            "split_50_50",
            "split",
            f"固定划分应为开发 10 篇、验证 10 篇，实际为 "
            f"{len(dev_papers)} / {len(val_papers)} 篇",
        )
    shared_papers = sorted(set(dev_papers) & set(val_papers))
    if shared_papers:
        add_error(
            "split_disjoint",
            "split",
            f"开发与验证论文划分不互斥：{', '.join(shared_papers)}",
        )
    all_split_papers = sorted(set(dev_papers) | set(val_papers))
    if len(all_split_papers) != EXPECTED_PAPER_COUNT:
        add_error(
            "split_50_50",
            "split",
            f"固定划分应覆盖 {EXPECTED_PAPER_COUNT} 篇论文，实际为 "
            f"{len(all_split_papers)} 篇",
        )
    if (
        split_seed == SPLIT_SEED
        and len(all_split_papers) == EXPECTED_PAPER_COUNT
        and not shared_papers
    ):
        expected_split = split_paper_ids(
            all_split_papers, seed=SPLIT_SEED, dev_count=10
        )
        if sorted(expected_split["dev"]) != sorted(dev_papers) or sorted(
            expected_split["val"]
        ) != sorted(val_papers):
            add_error(
                "split_fixed",
                "split",
                "开发/验证划分与 random.Random(20261117) 洗牌结果不一致",
            )

    metadata_ids = {
        str(record["paper_id"]) for record in load_metadata(metadata_path)
    }
    if metadata_ids != set(all_split_papers):
        add_error(
            "paper_ownership",
            "metadata",
            "论文元数据中的论文集合与固定划分不一致",
        )
    chunk_paper_ids = set(chunks_by_paper)
    if chunk_paper_ids != metadata_ids:
        add_error(
            "paper_ownership",
            "chunks",
            "当前块库的论文集合与元数据不一致",
        )

    old_chunks = _load_old_chunks(old_chunks_path)
    records = _source_records(dataset_path, dataset_label)
    if stage == "auto":
        stage = (
            "frozen"
            if any(
                str(record.get("dataset_revision", "")).startswith("t09_")
                or (
                    isinstance(record.get("source"), dict)
                    and record["source"].get("record_kind") == "handwritten"
                )
                for record in records
            )
            else "candidate"
        )
    is_frozen = stage == "frozen"
    text_indexes: dict[str, _PaperTextIndex] = {}

    def text_index(paper_id: str) -> _PaperTextIndex:
        if paper_id not in text_indexes:
            txt_path = Path(text_dir) / f"{paper_id}.txt"
            if not txt_path.is_file():
                raise FileNotFoundError(f"缺少论文 TXT：{txt_path}")
            text_indexes[paper_id] = _PaperTextIndex(
                paper_id, txt_path.read_text(encoding="utf-8")
            )
        return text_indexes[paper_id]

    required_fields = (
        "schema_version",
        "id",
        "paper_id",
        "split",
        "query",
        "queries",
        "reference_answer",
        "support_quote",
        "evidence",
        "ground_truth_chunk_ids",
        "source",
        "mapping",
        "review",
    )
    seen_ids: dict[str, int] = {}
    seen_questions: dict[str, tuple[str, int]] = {}
    paper_counts: Counter[str] = Counter()
    record_kind_counts: Counter[str] = Counter()
    reference_kind_by_split: Counter[str] = Counter()
    handwritten_kind_by_split: Counter[str] = Counter()
    handwritten_kind_by_paper: Counter[str] = Counter()
    handwritten_origin_counts: Counter[str] = Counter()
    split_counts = {"dev": 0, "val": 0}
    mapping_status_counts = _empty_counter(MAPPING_STATUSES)
    match_mode_counts = _empty_counter(MATCH_MODES)
    review_counts: Counter[str] = Counter()
    keywords_review_counts: Counter[str] = Counter()
    keyword_token_histogram: Counter[int] = Counter()
    keyword_out_of_range_ids: list[str] = []
    human_reviewed_count = 0
    simulated_reviewed_count = 0
    learner_handwritten_count = 0
    multi_evidence_ids: list[str] = []
    independent_evidence_ids: list[str] = []
    resolution_counts: Counter[str] = Counter()
    multi_evidence_count = 0

    for record in records:
        line = int(record["_line"])
        record_id = str(record.get("id", "")).strip()
        missing = [
            field for field in required_fields if field not in record
        ]
        if missing:
            add_error(
                "schema",
                missing[0],
                f"缺少必填字段：{', '.join(missing)}",
                line=line,
                record_id=record_id,
            )
            continue
        if record.get("schema_version") != SCHEMA_VERSION:
            add_error(
                "schema",
                "schema_version",
                f"schema_version 应为 {SCHEMA_VERSION}",
                line=line,
                record_id=record_id,
            )
        if is_frozen and record.get("dataset_revision") != FROZEN_DATASET_REVISION:
            add_error(
                "schema",
                "dataset_revision",
                f"冻结数据集 dataset_revision 应为 {FROZEN_DATASET_REVISION}",
                line=line,
                record_id=record_id,
            )
        if not record_id:
            add_error(
                "unique_ids",
                "id",
                "题号不能为空",
                line=line,
                record_id=record_id,
            )
        elif record_id in seen_ids:
            add_error(
                "unique_ids",
                "id",
                f"题号重复：{record_id}（首次出现在第 {seen_ids[record_id]} 行）",
                line=line,
                record_id=record_id,
            )
        else:
            seen_ids[record_id] = line

        query = record.get("query")
        if not isinstance(query, str) or not query.strip():
            add_error(
                "schema",
                "query",
                "query 必须是非空字符串",
                line=line,
                record_id=record_id,
            )
            query = ""
        else:
            normalized_question = normalize_question(query)
            previous = seen_questions.get(normalized_question)
            if previous is not None:
                previous_id, previous_line = previous
                add_error(
                    "normalized_duplicate_questions",
                    "query",
                    f"归一化问题与 {previous_id}（第 {previous_line} 行）"
                    f"重复：{normalized_question}",
                    line=line,
                    record_id=record_id,
                )
            else:
                seen_questions[normalized_question] = (record_id, line)

        paper_id = str(record.get("paper_id", "")).strip()
        split_name = str(record.get("split", "")).strip()
        if paper_id not in paper_to_split:
            add_error(
                "paper_ownership",
                "paper_id",
                f"论文 {paper_id!r} 不在固定划分中",
                line=line,
                record_id=record_id,
            )
        else:
            paper_counts[paper_id] += 1
            expected_split = paper_to_split[paper_id]
            if split_name != expected_split:
                add_error(
                    "paper_ownership",
                    "split",
                    f"题目 split={split_name!r}，但论文 {paper_id} 在固定划分中属于 "
                    f"{expected_split!r}",
                    line=line,
                    record_id=record_id,
                )
        if split_name not in {"dev", "val"}:
            add_error(
                "split_50_50",
                "split",
                f"split 必须是 dev 或 val，实际为 {split_name!r}",
                line=line,
                record_id=record_id,
            )
        else:
            split_counts[split_name] += 1

        queries = record.get("queries")
        keywords_value = ""
        if not isinstance(queries, dict):
            add_error(
                "schema",
                "queries",
                "queries 必须是 JSON 对象",
                line=line,
                record_id=record_id,
            )
        else:
            a_query = queries.get("A_zh_original")
            b_query = queries.get("B_zh_plus_en_keywords")
            keywords = queries.get("english_keywords")
            if a_query != query:
                add_error(
                    "query_pairs",
                    "queries.A_zh_original",
                    "A 组查询必须与中文原问 query 完全一致",
                    line=line,
                    record_id=record_id,
                )
            if not isinstance(keywords, str) or not keywords.strip():
                add_error(
                    "query_pairs",
                    "queries.english_keywords",
                    "english_keywords 必须是非空字符串",
                    line=line,
                    record_id=record_id,
                )
            else:
                keywords_value = keywords
                if not re.search(r"[A-Za-z]", keywords):
                    add_error(
                        "query_pairs",
                        "queries.english_keywords",
                        "english_keywords 至少应包含英文字符",
                        line=line,
                        record_id=record_id,
                    )
                if re.search(r"[\u4e00-\u9fff]", keywords):
                    add_error(
                        "query_pairs",
                        "queries.english_keywords",
                        "english_keywords 不应包含中文字符",
                        line=line,
                        record_id=record_id,
                    )
                expected_b = f"{query} {keywords.strip()}"
                if b_query != expected_b:
                    add_error(
                        "query_pairs",
                        "queries.B_zh_plus_en_keywords",
                        "B 组查询必须是中文原问追加英文关键词",
                        line=line,
                        record_id=record_id,
                    )
                if is_frozen:
                    tokens = _keyword_tokens(keywords.strip())
                    keyword_token_histogram[len(tokens)] += 1
                    if not (
                        KEYWORD_MIN_TOKENS
                        <= len(tokens)
                        <= KEYWORD_MAX_TOKENS
                    ):
                        keyword_out_of_range_ids.append(record_id)
                        add_error(
                            "keyword_range",
                            "queries.english_keywords",
                            f"冻结版英文关键词应为 {KEYWORD_MIN_TOKENS}～"
                            f"{KEYWORD_MAX_TOKENS} 个空白分隔词，实际为 "
                            f"{len(tokens)} 个：{keywords!r}",
                            line=line,
                            record_id=record_id,
                        )
                    declared_token_count = queries.get(
                        "keywords_token_count"
                    )
                    if declared_token_count != len(tokens):
                        add_error(
                            "keyword_range",
                            "queries.keywords_token_count",
                            f"keywords_token_count 应为 {len(tokens)}，"
                            f"实际为 {declared_token_count!r}",
                            line=line,
                            record_id=record_id,
                        )
                    keywords_review = queries.get("keywords_review")
                    if not isinstance(keywords_review, dict):
                        add_error(
                            "keyword_records",
                            "queries.keywords_review",
                            "冻结版必须记录关键词保留/修改/提议决策对象",
                            line=line,
                            record_id=record_id,
                        )
                    else:
                        decision = keywords_review.get("decision")
                        before = keywords_review.get("before")
                        after = keywords_review.get("after")
                        reviewer = keywords_review.get("reviewer")
                        simulation = keywords_review.get("simulation")
                        if decision not in {"pass", "revise", "proposed"}:
                            add_error(
                                "keyword_records",
                                "queries.keywords_review.decision",
                                f"关键词决策必须是 pass/revise/proposed，"
                                f"实际为 {decision!r}",
                                line=line,
                                record_id=record_id,
                            )
                        if after != keywords:
                            add_error(
                                "keyword_records",
                                "queries.keywords_review.after",
                                "keywords_review.after 必须等于当前 english_keywords",
                                line=line,
                                record_id=record_id,
                            )
                        if decision == "pass":
                            if before != after:
                                add_error(
                                    "keyword_records",
                                    "queries.keywords_review.before",
                                    "pass 决策的 before 必须等于 after",
                                    line=line,
                                    record_id=record_id,
                                )
                        elif decision == "revise":
                            if (
                                not isinstance(before, str)
                                or not before.strip()
                                or before == after
                            ):
                                add_error(
                                    "keyword_records",
                                    "queries.keywords_review.before",
                                    "revise 决策必须保留与 after 不同的原关键词",
                                    line=line,
                                    record_id=record_id,
                                )
                        elif decision == "proposed":
                            if before not in (None, ""):
                                add_error(
                                    "keyword_records",
                                    "queries.keywords_review.before",
                                    "proposed 决策的 before 必须为空",
                                    line=line,
                                    record_id=record_id,
                                )
                        for field_name in ("reason", "source_artifact"):
                            if not isinstance(
                                keywords_review.get(field_name), str
                            ) or not keywords_review.get(field_name, "").strip():
                                add_error(
                                    "keyword_records",
                                    f"queries.keywords_review.{field_name}",
                                    f"{field_name} 不能为空",
                                    line=line,
                                    record_id=record_id,
                                )
                        keywords_human_reviewed = queries.get(
                            "keywords_human_reviewed"
                        )
                        if reviewer == SIMULATED_REVIEWER_AGENT:
                            if simulation is not True:
                                add_error(
                                    "review_honesty",
                                    "queries.keywords_review.simulation",
                                    "模拟复核关键词必须标记 simulation=true",
                                    line=line,
                                    record_id=record_id,
                                )
                            if keywords_human_reviewed is not False:
                                add_error(
                                    "review_honesty",
                                    "queries.keywords_human_reviewed",
                                    "模拟复核关键词不能冒充真实人工复核，"
                                    "keywords_human_reviewed 必须为 false",
                                    line=line,
                                    record_id=record_id,
                                )
                        elif reviewer == "learner":
                            if simulation is not False:
                                add_error(
                                    "review_honesty",
                                    "queries.keywords_review.simulation",
                                    "真实学习者复核关键词必须标记 simulation=false",
                                    line=line,
                                    record_id=record_id,
                                )
                            if keywords_human_reviewed is not True:
                                add_error(
                                    "review_honesty",
                                    "queries.keywords_human_reviewed",
                                    "真实学习者复核关键词应标记 keywords_human_reviewed=true",
                                    line=line,
                                    record_id=record_id,
                                )
                        elif reviewer is None:
                            if decision != "proposed" or simulation is not False:
                                add_error(
                                    "review_honesty",
                                    "queries.keywords_review.reviewer",
                                    "无复核人的关键词提议必须为 proposed 且 simulation=false",
                                    line=line,
                                    record_id=record_id,
                                )
                            if keywords_human_reviewed is not False:
                                add_error(
                                    "review_honesty",
                                    "queries.keywords_human_reviewed",
                                    "未复核关键词 keywords_human_reviewed 必须为 false",
                                    line=line,
                                    record_id=record_id,
                                )
                        else:
                            add_error(
                                "review_honesty",
                                "queries.keywords_review.reviewer",
                                f"未知关键词复核身份：{reviewer!r}",
                                line=line,
                                record_id=record_id,
                            )
                        expected_statuses = {
                            (
                                "pass",
                                SIMULATED_REVIEWER_AGENT,
                            ): KEYWORDS_REVIEW_STATUS_SIM_APPROVED,
                            (
                                "revise",
                                SIMULATED_REVIEWER_AGENT,
                            ): KEYWORDS_REVIEW_STATUS_SIM_REVISED,
                            ("proposed", None): KEYWORDS_REVIEW_STATUS,
                        }
                        status = queries.get("keywords_review_status")
                        if reviewer == "learner":
                            if not isinstance(
                                status, str
                            ) or not status.startswith("learner_"):
                                add_error(
                                    "review_honesty",
                                    "queries.keywords_review_status",
                                    "真实学习者复核关键词的状态应以 learner_ 开头",
                                    line=line,
                                    record_id=record_id,
                                )
                        elif (decision, reviewer) in expected_statuses:
                            expected_status = expected_statuses[
                                (decision, reviewer)
                            ]
                            if status != expected_status:
                                add_error(
                                    "review_honesty",
                                    "queries.keywords_review_status",
                                    f"关键词状态应为 {expected_status}，"
                                    f"实际为 {status!r}",
                                    line=line,
                                    record_id=record_id,
                                )
                        if queries.get("keywords_simulation") is not simulation:
                            add_error(
                                "review_honesty",
                                "queries.keywords_simulation",
                                "keywords_simulation 必须与 keywords_review.simulation 一致",
                                line=line,
                                record_id=record_id,
                            )
            if not is_frozen:
                if (
                    queries.get("keywords_review_status")
                    != KEYWORDS_REVIEW_STATUS
                ):
                    add_error(
                        "review_honesty",
                        "queries.keywords_review_status",
                        f"自动提案关键词必须标记为 {KEYWORDS_REVIEW_STATUS}",
                        line=line,
                        record_id=record_id,
                    )
                if queries.get("keywords_human_reviewed") is not False:
                    add_error(
                        "review_honesty",
                        "queries.keywords_human_reviewed",
                        "关键词尚未人工复核，keywords_human_reviewed 必须为 false",
                        line=line,
                        record_id=record_id,
                    )
            keywords_review_counts[
                str(queries.get("keywords_review_status", ""))
            ] += 1

        review = record.get("review")
        if not isinstance(review, dict):
            add_error(
                "schema",
                "review",
                "review 必须是 JSON 对象",
                line=line,
                record_id=record_id,
            )
        elif not is_frozen:
            if review.get("status") != REVIEW_STATUS:
                add_error(
                    "review_honesty",
                    "review.status",
                    f"未完成人工复核时 review.status 必须为 {REVIEW_STATUS}",
                    line=line,
                    record_id=record_id,
                )
            if review.get("human_reviewed") is not False:
                add_error(
                    "review_honesty",
                    "review.human_reviewed",
                    "本批候选数据尚未人工复核，human_reviewed 必须为 false",
                    line=line,
                    record_id=record_id,
                )
            if review.get("learner_handwritten") is not False:
                add_error(
                    "review_honesty",
                    "review.learner_handwritten",
                    "参考 R 草稿不能冒充学习者手写题，learner_handwritten 必须为 false",
                    line=line,
                    record_id=record_id,
                )
            review_counts[str(review.get("status", ""))] += 1
        else:
            review_status = review.get("status")
            human_reviewed = review.get("human_reviewed")
            reviewer = review.get("reviewer")
            simulation = review.get("simulation")
            learner_handwritten = review.get("learner_handwritten")
            if review_status not in FROZEN_REVIEW_STATUSES:
                add_error(
                    "review_honesty",
                    "review.status",
                    f"冻结版复核状态未知：{review_status!r}",
                    line=line,
                    record_id=record_id,
                )
            if human_reviewed is True:
                human_reviewed_count += 1
                if review_status not in FROZEN_LEARNER_REVIEW_STATUSES:
                    add_error(
                        "review_honesty",
                        "review.status",
                        "human_reviewed=true 时 review.status 必须对应真实学习者复核记录",
                        line=line,
                        record_id=record_id,
                    )
                if reviewer != "learner":
                    add_error(
                        "review_honesty",
                        "review.reviewer",
                        "human_reviewed=true 时 reviewer 必须为 learner，不能冒充真实人工",
                        line=line,
                        record_id=record_id,
                    )
                if simulation is not False:
                    add_error(
                        "review_honesty",
                        "review.simulation",
                        "真实学习者复核必须标记 simulation=false",
                        line=line,
                        record_id=record_id,
                    )
                if not str(review.get("reviewed_at") or "").strip():
                    add_error(
                        "review_honesty",
                        "review.reviewed_at",
                        "真实学习者复核必须记录 reviewed_at",
                        line=line,
                        record_id=record_id,
                    )
            elif human_reviewed is False:
                if reviewer == "learner":
                    add_error(
                        "review_honesty",
                        "review.reviewer",
                        "human_reviewed=false 时 reviewer 不能标为 learner",
                        line=line,
                        record_id=record_id,
                    )
                if review_status in FROZEN_LEARNER_REVIEW_STATUSES:
                    add_error(
                        "review_honesty",
                        "review.status",
                        "learner 复核状态与 human_reviewed=false 矛盾",
                        line=line,
                        record_id=record_id,
                    )
            else:
                add_error(
                    "review_honesty",
                    "review.human_reviewed",
                    "review.human_reviewed 必须是布尔值",
                    line=line,
                    record_id=record_id,
                )
            if review_status in FROZEN_SIMULATED_REVIEW_STATUSES:
                simulated_reviewed_count += 1
                if human_reviewed is not False:
                    add_error(
                        "review_honesty",
                        "review.human_reviewed",
                        "模拟人类复核不能声明 human_reviewed=true，不能冒充真实人工",
                        line=line,
                        record_id=record_id,
                    )
                if reviewer != SIMULATED_REVIEWER_AGENT:
                    add_error(
                        "review_honesty",
                        "review.reviewer",
                        f"模拟复核记录 reviewer 必须为 {SIMULATED_REVIEWER_AGENT}",
                        line=line,
                        record_id=record_id,
                    )
                if simulation is not True:
                    add_error(
                        "review_honesty",
                        "review.simulation",
                        "模拟人类复核必须显式标记 simulation=true",
                        line=line,
                        record_id=record_id,
                    )
                simulated_decision = review.get(
                    "simulated_reviewer_decision"
                )
                expected_simulated_decision = (
                    "revise"
                    if review_status == REVIEW_STATUS_SIM_REVISION_APPLIED
                    else "pass"
                )
                if simulated_decision != expected_simulated_decision:
                    add_error(
                        "review_honesty",
                        "review.simulated_reviewer_decision",
                        f"review.status={review_status} 时 "
                        f"simulated_reviewer_decision 应为 "
                        f"{expected_simulated_decision}",
                        line=line,
                        record_id=record_id,
                    )
                if review.get("simulated_reviewer") not in (
                    None,
                    SIMULATED_REVIEWER_AGENT,
                ):
                    add_error(
                        "review_honesty",
                        "review.simulated_reviewer",
                        f"simulated_reviewer 必须为 {SIMULATED_REVIEWER_AGENT}",
                        line=line,
                        record_id=record_id,
                    )
            elif review_status == REVIEW_STATUS:
                if reviewer not in (None, ""):
                    add_error(
                        "review_honesty",
                        "review.reviewer",
                        "未复核记录不应填写复核人",
                        line=line,
                        record_id=record_id,
                    )
                if simulation is not False:
                    add_error(
                        "review_honesty",
                        "review.simulation",
                        "未复核记录 simulation 必须为 false",
                        line=line,
                        record_id=record_id,
                    )
            if review_status == REVIEW_STATUS_LEARNER_REVIEWED_EDITS:
                if not review.get("post_review_edits"):
                    add_error(
                        "review_honesty",
                        "review.post_review_edits",
                        "真实学习者复核后又有 T09 修改时，必须列出 post_review_edits",
                        line=line,
                        record_id=record_id,
                    )
                if not review.get("pending_learner_review"):
                    add_error(
                        "review_honesty",
                        "review.pending_learner_review",
                        "存在复核后修改时必须列出 pending_learner_review",
                        line=line,
                        record_id=record_id,
                    )
            if review_status == REVIEW_STATUS_LEARNER_WRITTEN_REVIEWED:
                if learner_handwritten is not True:
                    add_error(
                        "review_honesty",
                        "review.learner_handwritten",
                        "真实学习者手写复核通过时 learner_handwritten 必须为 true",
                        line=line,
                        record_id=record_id,
                    )
            if learner_handwritten is True and (
                review_status in FROZEN_SIMULATED_REVIEW_STATUSES
                or review.get("simulation") is True
            ):
                add_error(
                    "review_honesty",
                    "review.learner_handwritten",
                    "模拟人类产物不能冒充学习者手写，learner_handwritten 必须为 false",
                    line=line,
                    record_id=record_id,
                )
            if learner_handwritten not in (True, False):
                add_error(
                    "review_honesty",
                    "review.learner_handwritten",
                    "review.learner_handwritten 必须是布尔值",
                    line=line,
                    record_id=record_id,
                )
            review_counts[str(review_status or "")] += 1

        mapping = record.get("mapping")
        if not isinstance(mapping, dict):
            add_error(
                "schema",
                "mapping",
                "mapping 必须是 JSON 对象",
                line=line,
                record_id=record_id,
            )
            mapping = {}
        if (
            isinstance(mapping.get("revision"), bool)
            or not isinstance(mapping.get("revision"), int)
            or mapping.get("revision", 0) < (2 if is_frozen else 1)
        ):
            add_error(
                "schema",
                "mapping.revision",
                (
                    "冻结版 mapping.revision 必须是不小于 2 的整数"
                    if is_frozen
                    else "mapping.revision 必须是正整数"
                ),
                line=line,
                record_id=record_id,
            )
        if is_frozen:
            if mapping.get("rule_version") != FREEZE_MAPPING_RULE_VERSION:
                add_error(
                    "schema",
                    "mapping.rule_version",
                    f"冻结版 mapping.rule_version 应为 {FREEZE_MAPPING_RULE_VERSION}",
                    line=line,
                    record_id=record_id,
                )
            if mapping.get("base_rule_version") != MAPPING_RULE_VERSION:
                add_error(
                    "schema",
                    "mapping.base_rule_version",
                    f"冻结版 mapping.base_rule_version 应为 {MAPPING_RULE_VERSION}",
                    line=line,
                    record_id=record_id,
                )
        elif mapping.get("rule_version") != MAPPING_RULE_VERSION:
            add_error(
                "schema",
                "mapping.rule_version",
                f"mapping.rule_version 应为 {MAPPING_RULE_VERSION}",
                line=line,
                record_id=record_id,
            )

        source = record.get("source")
        if not isinstance(source, dict):
            add_error(
                "schema",
                "source",
                "source 必须是 JSON 对象",
                line=line,
                record_id=record_id,
            )
            source = {}
        if source.get("source_id") != record_id:
            add_error(
                "schema",
                "source.source_id",
                f"source.source_id 应保持为来源题号 {record_id}",
                line=line,
                record_id=record_id,
            )
        if not str(source.get("provenance", "")).strip():
            add_error(
                "schema",
                "source.provenance",
                "source.provenance 不能为空",
                line=line,
                record_id=record_id,
            )
        if not str(source.get("annotation_status", "")).strip():
            add_error(
                "schema",
                "source.annotation_status",
                "source.annotation_status 不能为空",
                line=line,
                record_id=record_id,
            )
        record_kind = str(source.get("record_kind") or "reference")
        if is_frozen:
            if record_kind not in {"reference", "handwritten"}:
                add_error(
                    "schema",
                    "source.record_kind",
                    f"未知记录类型：{record_kind!r}",
                    line=line,
                    record_id=record_id,
                )
            if record_kind == "reference" and not re.fullmatch(
                r"R-\d{3}", record_id
            ):
                add_error(
                    "record_id_format",
                    "id",
                    f"参考题题号格式应为 R-000，实际为 {record_id!r}",
                    line=line,
                    record_id=record_id,
                )
            if record_kind == "handwritten" and not re.fullmatch(
                r"R-H\d{2}", record_id
            ):
                add_error(
                    "record_id_format",
                    "id",
                    f"手写题题号格式应为 R-H00，实际为 {record_id!r}",
                    line=line,
                    record_id=record_id,
                )
        record_kind_counts[record_kind] += 1
        if split_name in {"dev", "val"}:
            if record_kind == "handwritten":
                handwritten_kind_by_split[split_name] += 1
                handwritten_kind_by_paper[paper_id] += 1
            else:
                reference_kind_by_split[split_name] += 1
        old_ids = source.get("old_ground_truth_chunk_ids")
        if record_kind == "handwritten":
            if not isinstance(old_ids, list):
                add_error(
                    "schema",
                    "source.old_ground_truth_chunk_ids",
                    "手写题的旧证据 ID 列表必须为空列表",
                    line=line,
                    record_id=record_id,
                )
                old_ids = []
            elif old_ids:
                add_error(
                    "quote_source_consistency",
                    "source.old_ground_truth_chunk_ids",
                    "手写题没有旧块证据，old_ground_truth_chunk_ids 必须为空",
                    line=line,
                    record_id=record_id,
                )
        elif not isinstance(old_ids, list) or not old_ids:
            add_error(
                "quote_source_consistency",
                "source.old_ground_truth_chunk_ids",
                "必须保留非空的旧证据 ID 列表",
                line=line,
                record_id=record_id,
            )
            old_ids = []
        old_ids = [str(item) for item in old_ids]

        if is_frozen:
            origin = source.get("handwritten_origin")
            source_simulation = source.get("simulation")
            if record_kind == "handwritten":
                if origin not in {"learner", SIMULATED_WRITER_AGENT}:
                    add_error(
                        "review_honesty",
                        "source.handwritten_origin",
                        f"手写题来源必须是 learner 或 {SIMULATED_WRITER_AGENT}，"
                        f"实际为 {origin!r}",
                        line=line,
                        record_id=record_id,
                    )
                else:
                    handwritten_origin_counts[str(origin)] += 1
                if isinstance(review, dict):
                    if origin == "learner":
                        if source_simulation is not False:
                            add_error(
                                "review_honesty",
                                "source.simulation",
                                "真实学习者手写题不能标记为模拟产物",
                                line=line,
                                record_id=record_id,
                            )
                        if review.get("learner_handwritten") is not True:
                            add_error(
                                "review_honesty",
                                "review.learner_handwritten",
                                "真实学习者手写题必须标记 learner_handwritten=true",
                                line=line,
                                record_id=record_id,
                            )
                        learner_handwritten_count += 1
                    elif origin == SIMULATED_WRITER_AGENT:
                        if source_simulation is not True:
                            add_error(
                                "review_honesty",
                                "source.simulation",
                                "模拟人类写题代理产物必须显式标记 simulation=true",
                                line=line,
                                record_id=record_id,
                            )
                        if source.get("simulated_writer_agent") != (
                            SIMULATED_WRITER_AGENT
                        ):
                            add_error(
                                "review_honesty",
                                "source.simulated_writer_agent",
                                f"模拟写题身份必须为 {SIMULATED_WRITER_AGENT}",
                                line=line,
                                record_id=record_id,
                            )
                        if source.get("simulated_reviewer_agent") != (
                            SIMULATED_REVIEWER_AGENT
                        ):
                            add_error(
                                "review_honesty",
                                "source.simulated_reviewer_agent",
                                f"模拟复核身份必须为 {SIMULATED_REVIEWER_AGENT}",
                                line=line,
                                record_id=record_id,
                            )
                        if review.get("human_reviewed") is not False:
                            add_error(
                                "review_honesty",
                                "review.human_reviewed",
                                "模拟人类写题产物不能冒充真实人工复核，"
                                "human_reviewed 必须为 false",
                                line=line,
                                record_id=record_id,
                            )
                        if review.get("learner_handwritten") is not False:
                            add_error(
                                "review_honesty",
                                "review.learner_handwritten",
                                "模拟人类写题产物不能冒充学习者手写，"
                                "learner_handwritten 必须为 false",
                                line=line,
                                record_id=record_id,
                            )
                        if review.get("reviewer") != SIMULATED_REVIEWER_AGENT:
                            add_error(
                                "review_honesty",
                                "review.reviewer",
                                f"模拟人类写题产物的复核人必须为 "
                                f"{SIMULATED_REVIEWER_AGENT}",
                                line=line,
                                record_id=record_id,
                            )
            else:
                if origin not in (None, ""):
                    add_error(
                        "review_honesty",
                        "source.handwritten_origin",
                        "参考题不能标记手写来源",
                        line=line,
                        record_id=record_id,
                    )
                if source_simulation is not False:
                    add_error(
                        "review_honesty",
                        "source.simulation",
                        "参考题记录 source.simulation 必须为 false",
                        line=line,
                        record_id=record_id,
                    )
                if isinstance(review, dict) and review.get(
                    "learner_handwritten"
                ) is not False:
                    add_error(
                        "review_honesty",
                        "review.learner_handwritten",
                        "参考题不能冒充学习者手写题，learner_handwritten 必须为 false",
                        line=line,
                        record_id=record_id,
                    )

        quote = record.get("support_quote")
        if not isinstance(quote, str) or not normalize_whitespace(quote):
            add_error(
                "quote_source_consistency",
                "support_quote",
                "support_quote 必须是非空字符串",
                line=line,
                record_id=record_id,
            )
            quote = ""

        evidence_list = record.get("evidence")
        if not isinstance(evidence_list, list) or not evidence_list:
            add_error(
                "schema",
                "evidence",
                "evidence 必须是非空列表",
                line=line,
                record_id=record_id,
            )
            evidence_list = []

        evidence_old_ids: list[str] = []
        evidence_statuses: list[str] = []
        expected_standard_ids: list[str] = []
        allowed_resolution_ids: set[str] = set()
        quote_intervals: list[tuple[int, int]] = []
        evidence_role_entries: list[dict[str, Any]] = []
        for index, evidence in enumerate(evidence_list):
            prefix = f"evidence[{index}]"
            if not isinstance(evidence, dict):
                add_error(
                    "schema",
                    prefix,
                    "证据条目必须是 JSON 对象",
                    line=line,
                    record_id=record_id,
                )
                continue
            old_chunk_id_raw = evidence.get("old_chunk_id")
            old_chunk_id = (
                "" if old_chunk_id_raw is None else str(old_chunk_id_raw)
            )
            is_added_evidence = (
                "added_in_stage" in evidence
                or (
                    record_kind != "handwritten"
                    and old_chunk_id_raw is None
                )
            )
            if old_chunk_id_raw not in (None, ""):
                evidence_old_ids.append(old_chunk_id)
            if is_frozen:
                evidence_role = evidence.get("evidence_role")
                if evidence_role not in EVIDENCE_ROLES:
                    add_error(
                        "multi_evidence_items",
                        f"{prefix}.evidence_role",
                        "冻结版每条证据必须标明 evidence_role="
                        "independent_support 或 joint_required，"
                        f"实际为 {evidence_role!r}",
                        line=line,
                        record_id=record_id,
                    )
                if is_added_evidence:
                    if evidence.get("added_in_stage") != EVIDENCE_ADDED_STAGE:
                        add_error(
                            "multi_evidence_items",
                            f"{prefix}.added_in_stage",
                            "补充独立证据 added_in_stage 必须为 "
                            f"{EVIDENCE_ADDED_STAGE}",
                            line=line,
                            record_id=record_id,
                        )
                    if old_chunk_id_raw is not None:
                        add_error(
                            "multi_evidence_items",
                            f"{prefix}.old_chunk_id",
                            "补充独立证据不来自旧块，old_chunk_id 必须为 null",
                            line=line,
                            record_id=record_id,
                        )
                    if evidence_role != EVIDENCE_ROLE_INDEPENDENT:
                        add_error(
                            "multi_evidence_items",
                            f"{prefix}.evidence_role",
                            "补充独立证据必须标记为 independent_support",
                            line=line,
                            record_id=record_id,
                        )
                    if evidence.get("annotator") != SIMULATED_REVIEWER_AGENT:
                        add_error(
                            "review_honesty",
                            f"{prefix}.annotator",
                            "补充独立证据必须标明由 "
                            f"{SIMULATED_REVIEWER_AGENT} 模拟核对",
                            line=line,
                            record_id=record_id,
                        )
                    if evidence.get("simulation") is not True:
                        add_error(
                            "review_honesty",
                            f"{prefix}.simulation",
                            "补充独立证据必须显式标记 simulation=true",
                            line=line,
                            record_id=record_id,
                        )
                    if evidence.get("human_reviewed") is not False:
                        add_error(
                            "review_honesty",
                            f"{prefix}.human_reviewed",
                            "补充独立证据不能冒充真实人工复核，"
                            "human_reviewed 必须为 false",
                            line=line,
                            record_id=record_id,
                        )
                    if evidence.get("pending_learner_review") is not True:
                        add_error(
                            "review_honesty",
                            f"{prefix}.pending_learner_review",
                            "补充独立证据必须标记 pending_learner_review=true",
                            line=line,
                            record_id=record_id,
                        )
                    if (
                        evidence.get("review_decision")
                        != "add_independent_evidence"
                    ):
                        add_error(
                            "multi_evidence_items",
                            f"{prefix}.review_decision",
                            "补充独立证据 review_decision 必须为 "
                            "add_independent_evidence",
                            line=line,
                            record_id=record_id,
                        )
                    for field_name in (
                        "rationale",
                        "source_artifact",
                        "source_sha256",
                    ):
                        if not str(evidence.get(field_name) or "").strip():
                            add_error(
                                "multi_evidence_items",
                                f"{prefix}.{field_name}",
                                f"补充独立证据缺少 {field_name}",
                                line=line,
                                record_id=record_id,
                            )
                elif "human_reviewed" in evidence:
                    if not isinstance(evidence.get("human_reviewed"), bool):
                        add_error(
                            "review_honesty",
                            f"{prefix}.human_reviewed",
                            "证据条目的 human_reviewed 必须是布尔值",
                            line=line,
                            record_id=record_id,
                        )
                    elif evidence.get("human_reviewed") is True:
                        review_payload = record.get("review")
                        if not (
                            isinstance(review_payload, dict)
                            and review_payload.get("human_reviewed") is True
                        ):
                            add_error(
                                "review_honesty",
                                f"{prefix}.human_reviewed",
                                "模拟复核或未复核记录的证据条目不能声明 "
                                "human_reviewed=true，不能冒充真实人工复核",
                                line=line,
                                record_id=record_id,
                            )
            evidence_quote = evidence.get("support_quote", quote)
            if not isinstance(evidence_quote, str) or not normalize_whitespace(
                evidence_quote
            ):
                add_error(
                    "quote_source_consistency",
                    f"{prefix}.support_quote",
                    "证据条目的 support_quote 必须非空",
                    line=line,
                    record_id=record_id,
                )
                evidence_quote = ""
            if index == 0 and evidence_quote != quote:
                add_error(
                    "quote_source_consistency",
                    f"{prefix}.support_quote",
                    "证据条目 support_quote 与题目 support_quote 不一致",
                    line=line,
                    record_id=record_id,
                )
            normalized_evidence_quote = normalize_whitespace(evidence_quote)

            if record_kind == "handwritten":
                if old_chunk_id_raw not in (None, ""):
                    add_error(
                        "quote_source_consistency",
                        f"{prefix}.old_chunk_id",
                        "手写题 evidence 不应引用旧块证据",
                        line=line,
                        record_id=record_id,
                    )
            elif not is_added_evidence:
                old_chunk = old_chunks.get(old_chunk_id)
                if old_chunk is None:
                    add_error(
                        "quote_source_consistency",
                        f"{prefix}.old_chunk_id",
                        f"旧证据 ID 不存在于旧块库：{old_chunk_id}",
                        line=line,
                        record_id=record_id,
                    )
                else:
                    old_paper_id = str(
                        old_chunk.get(
                            "paper_id", old_chunk_id.split(":", 1)[0]
                        )
                    )
                    if old_paper_id != paper_id:
                        add_error(
                            "paper_ownership",
                            f"{prefix}.old_chunk_id",
                            f"旧证据 {old_chunk_id} 属于论文 {old_paper_id}，"
                            f"与题目论文 {paper_id} 不一致",
                            line=line,
                            record_id=record_id,
                        )
                    if (
                        normalized_evidence_quote
                        and _quote_in_text(
                            normalized_evidence_quote,
                            str(old_chunk.get("text", "")),
                        )
                        is None
                    ):
                        add_error(
                            "quote_source_consistency",
                            f"{prefix}.support_quote",
                            f"support_quote 不在旧证据 {old_chunk_id} 的正文中",
                            line=line,
                            record_id=record_id,
                        )

            candidate_ids = evidence.get("candidate_new_chunk_ids", [])
            overlap_ids = evidence.get("overlap_new_chunk_ids", [])
            if not isinstance(candidate_ids, list):
                add_error(
                    "schema",
                    f"{prefix}.candidate_new_chunk_ids",
                    "candidate_new_chunk_ids 必须是列表",
                    line=line,
                    record_id=record_id,
                )
                candidate_ids = []
            if not isinstance(overlap_ids, list):
                add_error(
                    "schema",
                    f"{prefix}.overlap_new_chunk_ids",
                    "overlap_new_chunk_ids 必须是列表",
                    line=line,
                    record_id=record_id,
                )
                overlap_ids = []

            for field_name, id_list in (
                ("candidate_new_chunk_ids", candidate_ids),
                ("overlap_new_chunk_ids", overlap_ids),
            ):
                for id_index, chunk_id in enumerate(id_list):
                    chunk_id = str(chunk_id)
                    allowed_resolution_ids.add(chunk_id)
                    chunk = chunk_by_id.get(chunk_id)
                    if chunk is None:
                        add_error(
                            "chunk_existence",
                            f"{prefix}.{field_name}[{id_index}]",
                            f"块 ID 不存在于当前块库：{chunk_id}",
                            line=line,
                            record_id=record_id,
                        )
                    elif str(chunk["paper_id"]) != paper_id:
                        add_error(
                            "paper_ownership",
                            f"{prefix}.{field_name}[{id_index}]",
                            f"块 {chunk_id} 属于论文 {chunk['paper_id']}，"
                            f"与题目论文 {paper_id} 不一致",
                            line=line,
                            record_id=record_id,
                        )

            status = str(evidence.get("mapping_status", ""))
            if status not in MAPPING_STATUSES:
                add_error(
                    "schema",
                    f"{prefix}.mapping_status",
                    f"未知映射状态：{status!r}",
                    line=line,
                    record_id=record_id,
                )
            evidence_statuses.append(status)
            if is_frozen:
                evidence_role_entries.append(
                    {
                        "index": index,
                        "role": evidence.get("evidence_role"),
                        "status": status,
                        "candidate_ids": [
                            str(item) for item in candidate_ids
                        ],
                        "is_added": is_added_evidence,
                    }
                )
            if status == "unique":
                for chunk_id in candidate_ids:
                    if str(chunk_id) not in expected_standard_ids:
                        expected_standard_ids.append(str(chunk_id))

            if paper_id in set(chunks_by_paper) and paper_id in metadata_ids:
                try:
                    located = text_index(paper_id).locate(evidence_quote)
                    expected = _classify_evidence(
                        chunks_by_paper[paper_id], located
                    )
                except FileNotFoundError as error:
                    add_error(
                        "paper_ownership",
                        "paper_id",
                        str(error),
                        line=line,
                        record_id=record_id,
                    )
                else:
                    expected_mode = located["match_mode"]
                    if evidence.get("match_mode") != expected_mode:
                        add_error(
                            "quote_source_consistency",
                            f"{prefix}.match_mode",
                            f"match_mode 应为 {expected_mode}，"
                            f"实际为 {evidence.get('match_mode')!r}",
                            line=line,
                            record_id=record_id,
                        )
                    for field_name, expected_value in (
                        (
                            "occurrences_in_source",
                            expected["occurrences_in_source"],
                        ),
                        ("mapping_status", expected["mapping_status"]),
                        (
                            "candidate_new_chunk_ids",
                            expected["candidate_new_chunk_ids"],
                        ),
                        (
                            "overlap_new_chunk_ids",
                            expected["overlap_new_chunk_ids"],
                        ),
                    ):
                        if evidence.get(field_name) != expected_value:
                            add_error(
                                "quote_source_consistency",
                                f"{prefix}.{field_name}",
                                f"{field_name} 与按 support_quote 重算的结果不一致",
                                line=line,
                                record_id=record_id,
                            )
                    if expected["occurrences_in_source"] == 1:
                        for field_name in (
                            "source_line_start",
                            "source_line_end",
                            "clean_char_start",
                            "clean_char_end",
                        ):
                            if evidence.get(field_name) != expected[field_name]:
                                add_error(
                                    "quote_source_consistency",
                                    f"{prefix}.{field_name}",
                                    f"{field_name} 与按 support_quote 重算的原文位置不一致",
                                    line=line,
                                    record_id=record_id,
                                )
                    elif evidence.get("source_positions") != expected[
                        "source_positions"
                    ]:
                        add_error(
                            "quote_source_consistency",
                            f"{prefix}.source_positions",
                            "source_positions 与按 support_quote 重算的原始位置不一致",
                            line=line,
                            record_id=record_id,
                        )
                    if (
                        expected["occurrences_in_source"] == 1
                        and expected["clean_char_start"] is not None
                        and expected["clean_char_end"] is not None
                    ):
                        quote_intervals.append(
                            (
                                int(expected["clean_char_start"]),
                                int(expected["clean_char_end"]),
                            )
                        )

        if (
            record_kind != "handwritten"
            and old_ids
            and evidence_old_ids
            and old_ids != evidence_old_ids
        ):
            add_error(
                "quote_source_consistency",
                "source.old_ground_truth_chunk_ids",
                "source.old_ground_truth_chunk_ids 与 evidence 中的旧证据 ID 不一致",
                line=line,
                record_id=record_id,
            )

        standard_ids = record.get("ground_truth_chunk_ids")
        if not isinstance(standard_ids, list):
            add_error(
                "schema",
                "ground_truth_chunk_ids",
                "ground_truth_chunk_ids 必须是列表",
                line=line,
                record_id=record_id,
            )
            standard_ids = []
        for id_index, chunk_id in enumerate(standard_ids):
            chunk = chunk_by_id.get(str(chunk_id))
            if chunk is None:
                add_error(
                    "chunk_existence",
                    f"ground_truth_chunk_ids[{id_index}]",
                    f"块 ID 不存在于当前块库：{chunk_id}",
                    line=line,
                    record_id=record_id,
                )
            elif str(chunk["paper_id"]) != paper_id:
                add_error(
                    "paper_ownership",
                    f"ground_truth_chunk_ids[{id_index}]",
                    f"块 {chunk_id} 属于论文 {chunk['paper_id']}，"
                    f"与题目论文 {paper_id} 不一致",
                    line=line,
                    record_id=record_id,
                )
        standard_id_strings = [str(item) for item in standard_ids]
        if is_frozen:
            resolution_payload = mapping.get("resolution")
            resolution_decision = (
                resolution_payload.get("decision")
                if isinstance(resolution_payload, dict)
                else None
            )
            resolution_ids: list[str] = []
            if isinstance(resolution_payload, dict):
                resolved_ids = resolution_payload.get(
                    "resolved_ground_truth_chunk_ids"
                )
                if isinstance(resolved_ids, list):
                    resolution_ids = [str(item) for item in resolved_ids]
            independent_support_pairs: list[tuple[int, str]] = []
            independent_support_chunk_ids: list[str] = []
            added_evidence_chunk_ids: list[str] = []
            joint_role_count = 0
            for role_entry in evidence_role_entries:
                evidence_index = int(role_entry["index"])
                prefix = f"evidence[{evidence_index}]"
                role = role_entry["role"]
                status = role_entry["status"]
                candidate_ids_for_role = role_entry["candidate_ids"]
                is_added = bool(role_entry["is_added"])
                if role == EVIDENCE_ROLE_INDEPENDENT:
                    support_chunk_id: str | None = None
                    if status == "unique":
                        if len(candidate_ids_for_role) != 1:
                            add_error(
                                "multi_evidence_items",
                                f"{prefix}.candidate_new_chunk_ids",
                                "独立证据必须唯一映射到恰好 1 个标准块",
                                line=line,
                                record_id=record_id,
                            )
                        else:
                            support_chunk_id = candidate_ids_for_role[0]
                    elif status == "multiple":
                        if (
                            resolution_decision == "keep_single"
                            and len(standard_id_strings) == 1
                            and standard_id_strings[0]
                            in candidate_ids_for_role
                        ):
                            support_chunk_id = standard_id_strings[0]
                        else:
                            add_error(
                                "multi_evidence_items",
                                f"{prefix}.mapping_status",
                                "独立证据存在多个重叠候选块时，必须有 "
                                "keep_single 裁决并选定唯一标准块",
                                line=line,
                                record_id=record_id,
                            )
                    else:
                        add_error(
                            "multi_evidence_items",
                            f"{prefix}.evidence_role",
                            f"映射状态为 {status} 的证据不能标记为 "
                            "independent_support",
                            line=line,
                            record_id=record_id,
                        )
                    if support_chunk_id is not None:
                        if support_chunk_id not in standard_id_strings:
                            add_error(
                                "multi_evidence_items",
                                f"{prefix}.candidate_new_chunk_ids",
                                f"独立支持块 {support_chunk_id} 不在该题 "
                                "ground_truth_chunk_ids 中",
                                line=line,
                                record_id=record_id,
                            )
                        independent_support_chunk_ids.append(
                            support_chunk_id
                        )
                        independent_support_pairs.append(
                            (evidence_index, support_chunk_id)
                        )
                        if is_added:
                            added_evidence_chunk_ids.append(
                                support_chunk_id
                            )
                elif role == EVIDENCE_ROLE_JOINT:
                    joint_role_count += 1
                    if (
                        resolution_decision != "keep_joint"
                        or len(resolution_ids) < 2
                        or status == "unique"
                    ):
                        add_error(
                            "multi_evidence_items",
                            f"{prefix}.evidence_role",
                            "joint_required 证据必须属于至少 2 块的联合裁决，"
                            "不能当作独立证据",
                            line=line,
                            record_id=record_id,
                        )
            seen_support_indices: dict[str, int] = {}
            for evidence_index, chunk_id in independent_support_pairs:
                prefix = f"evidence[{evidence_index}]"
                if chunk_id in seen_support_indices:
                    add_error(
                        "multi_evidence_items",
                        f"{prefix}.candidate_new_chunk_ids",
                        "独立证据支持块必须彼此不同："
                        f"{chunk_id} 与 "
                        f"evidence[{seen_support_indices[chunk_id]}] 重复",
                        line=line,
                        record_id=record_id,
                    )
                    continue
                current_chunk = chunk_by_id.get(chunk_id)
                if current_chunk is not None:
                    current_start = int(current_chunk["char_start"])
                    current_end = int(current_chunk["char_end"])
                    for (
                        other_chunk_id,
                        other_index,
                    ) in seen_support_indices.items():
                        other_chunk = chunk_by_id.get(other_chunk_id)
                        if other_chunk is None:
                            continue
                        if (
                            current_start
                            < int(other_chunk["char_end"])
                            and int(other_chunk["char_start"])
                            < current_end
                        ):
                            add_error(
                                "multi_evidence_items",
                                f"{prefix}.candidate_new_chunk_ids",
                                "独立证据块字符区间不能重叠："
                                f"{chunk_id} 与 evidence[{other_index}] 的 "
                                f"{other_chunk_id}",
                                line=line,
                                record_id=record_id,
                            )
                seen_support_indices[chunk_id] = evidence_index
            if len(evidence_list) > 1 and not independent_support_pairs:
                add_error(
                    "multi_evidence_items",
                    "evidence",
                    "多证据题至少需要 1 条独立支持证据，"
                    "不能全部依赖联合拼接",
                    line=line,
                    record_id=record_id,
                )
            if not independent_support_pairs:
                joint_only_ok = (
                    joint_role_count > 0
                    and resolution_decision == "keep_joint"
                    and len(standard_id_strings) >= 2
                )
                if not joint_only_ok:
                    add_error(
                        "multi_evidence_items",
                        "evidence",
                        "冻结版每道题必须有独立支持证据，"
                        "或由至少 2 块联合证据完整支持",
                        line=line,
                        record_id=record_id,
                    )
            if len(set(independent_support_chunk_ids)) >= 2:
                independent_evidence_ids.append(record_id)
            review_payload = record.get("review")
            independent_review = (
                review_payload.get("independent_evidence_review")
                if isinstance(review_payload, dict)
                else None
            )
            if added_evidence_chunk_ids:
                if not isinstance(independent_review, dict):
                    add_error(
                        "review_honesty",
                        "review.independent_evidence_review",
                        "存在补充独立证据时必须记录 "
                        "review.independent_evidence_review",
                        line=line,
                        record_id=record_id,
                    )
                else:
                    if (
                        independent_review.get("reviewer")
                        != SIMULATED_REVIEWER_AGENT
                    ):
                        add_error(
                            "review_honesty",
                            "review.independent_evidence_review.reviewer",
                            f"独立证据模拟复核人必须为 "
                            f"{SIMULATED_REVIEWER_AGENT}",
                            line=line,
                            record_id=record_id,
                        )
                    if independent_review.get("simulation") is not True:
                        add_error(
                            "review_honesty",
                            "review.independent_evidence_review.simulation",
                            "独立证据模拟复核必须标记 simulation=true",
                            line=line,
                            record_id=record_id,
                        )
                    if independent_review.get("human_reviewed") is not False:
                        add_error(
                            "review_honesty",
                            "review.independent_evidence_review.human_reviewed",
                            "独立证据模拟复核不能冒充真实人工，"
                            "human_reviewed 必须为 false",
                            line=line,
                            record_id=record_id,
                        )
                    if (
                        independent_review.get("pending_learner_review")
                        is not True
                    ):
                        add_error(
                            "review_honesty",
                            "review.independent_evidence_review."
                            "pending_learner_review",
                            "独立证据模拟复核必须标记待学习者复核",
                            line=line,
                            record_id=record_id,
                        )
                    if (
                        independent_review.get("decision")
                        != "add_independent_evidence"
                    ):
                        add_error(
                            "review_honesty",
                            "review.independent_evidence_review.decision",
                            "独立证据模拟复核 decision 必须为 "
                            "add_independent_evidence",
                            line=line,
                            record_id=record_id,
                        )
                    if independent_review.get(
                        "added_evidence_chunk_ids"
                    ) != added_evidence_chunk_ids:
                        add_error(
                            "review_honesty",
                            "review.independent_evidence_review."
                            "added_evidence_chunk_ids",
                            "independent_evidence_review 记录的新增证据块"
                            "必须与实际补充证据一致",
                            line=line,
                            record_id=record_id,
                        )
                    for field_name in ("source_artifact", "source_sha256"):
                        if not str(
                            independent_review.get(field_name) or ""
                        ).strip():
                            add_error(
                                "review_honesty",
                                "review.independent_evidence_review."
                                f"{field_name}",
                                f"independent_evidence_review 缺少 "
                                f"{field_name}",
                                line=line,
                                record_id=record_id,
                            )
                if isinstance(review_payload, dict):
                    pending = review_payload.get(
                        "pending_learner_review"
                    )
                    if (
                        not isinstance(pending, list)
                        or "independent_evidence" not in pending
                    ):
                        add_error(
                            "review_honesty",
                            "review.pending_learner_review",
                            "存在补充独立证据时，review.pending_learner_review "
                            "必须包含 independent_evidence",
                            line=line,
                            record_id=record_id,
                        )
            elif independent_review is not None:
                add_error(
                    "review_honesty",
                    "review.independent_evidence_review",
                    "没有补充独立证据时不应声明 "
                    "independent_evidence_review",
                    line=line,
                    record_id=record_id,
                )
        if is_frozen:
            if not standard_id_strings:
                add_error(
                    "mapping_resolution",
                    "ground_truth_chunk_ids",
                    "冻结版每道题必须至少有 1 个标准块",
                    line=line,
                    record_id=record_id,
                )
            resolution = mapping.get("resolution")
            if resolution is not None:
                if not isinstance(resolution, dict):
                    add_error(
                        "mapping_resolution",
                        "mapping.resolution",
                        "mapping.resolution 必须是 JSON 对象或 null",
                        line=line,
                        record_id=record_id,
                    )
                else:
                    decision = resolution.get("decision")
                    base_status = resolution.get("base_mapping_status")
                    resolved = resolution.get(
                        "resolved_ground_truth_chunk_ids"
                    )
                    resolver_role = resolution.get("resolver_role")
                    simulation = resolution.get("simulation")
                    if decision not in {"keep_single", "keep_joint"}:
                        add_error(
                            "mapping_resolution",
                            "mapping.resolution.decision",
                            f"裁决 decisions 必须是 keep_single/keep_joint，"
                            f"实际为 {decision!r}",
                            line=line,
                            record_id=record_id,
                        )
                    if base_status not in MAPPING_STATUSES:
                        add_error(
                            "mapping_resolution",
                            "mapping.resolution.base_mapping_status",
                            f"未知原始映射状态：{base_status!r}",
                            line=line,
                            record_id=record_id,
                        )
                    if not isinstance(resolved, list) or not resolved:
                        add_error(
                            "mapping_resolution",
                            "mapping.resolution.resolved_ground_truth_chunk_ids",
                            "裁决必须给出非空的 resolved_ground_truth_chunk_ids",
                            line=line,
                            record_id=record_id,
                        )
                        resolved = []
                    resolved = [str(item) for item in resolved]
                    if resolved != standard_id_strings:
                        add_error(
                            "mapping_resolution",
                            "mapping.resolution.resolved_ground_truth_chunk_ids",
                            "裁决的 resolved_ground_truth_chunk_ids 必须与 "
                            "ground_truth_chunk_ids 完全一致",
                            line=line,
                            record_id=record_id,
                        )
                    if resolver_role == SIMULATED_REVIEWER_AGENT:
                        if simulation is not True:
                            add_error(
                                "review_honesty",
                                "mapping.resolution.simulation",
                                "模拟复核裁决必须标记 simulation=true",
                                line=line,
                                record_id=record_id,
                            )
                    elif resolver_role == "learner":
                        if simulation is not False:
                            add_error(
                                "review_honesty",
                                "mapping.resolution.simulation",
                                "真实学习者裁决必须标记 simulation=false",
                                line=line,
                                record_id=record_id,
                            )
                    else:
                        add_error(
                            "review_honesty",
                            "mapping.resolution.resolver_role",
                            f"未知裁决身份：{resolver_role!r}",
                            line=line,
                            record_id=record_id,
                        )
                    for field_name in ("reason", "source_artifact"):
                        if not isinstance(
                            resolution.get(field_name), str
                        ) or not resolution.get(field_name, "").strip():
                            add_error(
                                "mapping_resolution",
                                f"mapping.resolution.{field_name}",
                                f"{field_name} 不能为空",
                                line=line,
                                record_id=record_id,
                            )
                    for chunk_id in resolved:
                        if chunk_id not in allowed_resolution_ids:
                            add_error(
                                "mapping_resolution",
                                "mapping.resolution.resolved_ground_truth_chunk_ids",
                                f"裁决块 {chunk_id} 不在该题候选/相交块中",
                                line=line,
                                record_id=record_id,
                            )
                    if decision == "keep_single":
                        resolution_counts["keep_single"] += 1
                        if len(resolved) != 1:
                            add_error(
                                "mapping_resolution",
                                "mapping.resolution.decision",
                                "keep_single 必须恰好给出 1 个标准块",
                                line=line,
                                record_id=record_id,
                            )
                        if (
                            expected_standard_ids
                            and resolved != expected_standard_ids
                        ):
                            add_error(
                                "mapping_resolution",
                                "mapping.resolution.resolved_ground_truth_chunk_ids",
                                "原文可唯一定位时，keep_single 必须选自动唯一块",
                                line=line,
                                record_id=record_id,
                            )
                    elif decision == "keep_joint":
                        resolution_counts["keep_joint"] += 1
                        if len(resolved) < 2:
                            add_error(
                                "mapping_resolution",
                                "mapping.resolution.decision",
                                "keep_joint 必须给出至少 2 个联合标准块",
                                line=line,
                                record_id=record_id,
                            )
                        if quote_intervals:
                            quote_start = min(
                                start for start, _ in quote_intervals
                            )
                            quote_end = max(end for _, end in quote_intervals)
                            clipped: list[tuple[int, int]] = []
                            for chunk_id in resolved:
                                chunk = chunk_by_id.get(chunk_id)
                                if chunk is None:
                                    continue
                                chunk_start = int(chunk["char_start"])
                                chunk_end = int(chunk["char_end"])
                                if (
                                    chunk_start < quote_end
                                    and quote_start < chunk_end
                                ):
                                    clipped.append(
                                        (
                                            max(chunk_start, quote_start),
                                            min(chunk_end, quote_end),
                                        )
                                    )
                                else:
                                    add_error(
                                        "mapping_resolution",
                                        "mapping.resolution."
                                        "resolved_ground_truth_chunk_ids",
                                        f"联合裁决块 {chunk_id} 与引句不相交",
                                        line=line,
                                        record_id=record_id,
                                    )
                            clipped.sort()
                            covered = quote_start
                            for start, end in clipped:
                                if start > covered:
                                    break
                                covered = max(covered, end)
                            if covered < quote_end:
                                add_error(
                                    "mapping_resolution",
                                    "mapping.resolution."
                                    "resolved_ground_truth_chunk_ids",
                                    "联合裁决块未能连续覆盖完整引句",
                                    line=line,
                                    record_id=record_id,
                                )
            else:
                if standard_id_strings != expected_standard_ids:
                    add_error(
                        "quote_source_consistency",
                        "ground_truth_chunk_ids",
                        "无裁决时标准块 ID 必须与自动唯一映射结果一致",
                        line=line,
                        record_id=record_id,
                    )
        elif standard_id_strings != expected_standard_ids:
            add_error(
                "quote_source_consistency",
                "ground_truth_chunk_ids",
                "标准块 ID 与各证据的自动映射结果不一致（只有 uniquely "
                "contained 的块才进入标准 ID）",
                line=line,
                record_id=record_id,
            )

        if is_frozen:
            if len(standard_ids) > 1 or len(evidence_list) > 1:
                multi_evidence_count += 1
                multi_evidence_ids.append(record_id)
        elif (
            not isinstance(standard_ids, list)
            or len(evidence_list) > 1
            or len(standard_ids) > 1
        ):
            multi_evidence_count += 1

        if is_frozen:
            revisions = record.get("revisions")
            if not isinstance(revisions, list):
                add_error(
                    "revision_records",
                    "revisions",
                    "冻结版必须提供逐项修改记录列表 revisions",
                    line=line,
                    record_id=record_id,
                )
            else:
                expected_revision_values = {
                    "support_quote": quote,
                    "query": query,
                    "reference_answer": record.get("reference_answer"),
                    "queries.english_keywords": keywords_value,
                }
                for revision_index, revision in enumerate(revisions):
                    revision_prefix = f"revisions[{revision_index}]"
                    if not isinstance(revision, dict):
                        add_error(
                            "revision_records",
                            revision_prefix,
                            "修改记录必须是 JSON 对象",
                            line=line,
                            record_id=record_id,
                        )
                        continue
                    field = revision.get("field")
                    if not isinstance(field, str) or not field.strip():
                        add_error(
                            "revision_records",
                            f"{revision_prefix}.field",
                            "修改记录必须注明 field",
                            line=line,
                            record_id=record_id,
                        )
                    for field_name in ("reason", "stage", "changed_by"):
                        if not isinstance(
                            revision.get(field_name), str
                        ) or not revision.get(field_name, "").strip():
                            add_error(
                                "revision_records",
                                f"{revision_prefix}.{field_name}",
                                f"{field_name} 不能为空",
                                line=line,
                                record_id=record_id,
                            )
                    if not isinstance(
                        revision.get("simulation_basis"), bool
                    ):
                        add_error(
                            "revision_records",
                            f"{revision_prefix}.simulation_basis",
                            "修改记录必须显式标注 simulation_basis 布尔值",
                            line=line,
                            record_id=record_id,
                        )
                    before = revision.get("before")
                    after = revision.get("after")
                    if before == after:
                        add_error(
                            "revision_records",
                            revision_prefix,
                            "修改记录的 before 与 after 不能相同",
                            line=line,
                            record_id=record_id,
                        )
                    if (
                        field in expected_revision_values
                        and after != expected_revision_values[field]
                    ):
                        add_error(
                            "revision_records",
                            f"{revision_prefix}.after",
                            f"修改记录的 after 与当前字段 {field} 不一致",
                            line=line,
                            record_id=record_id,
                        )

        expected_overall = _overall_mapping_status(
            evidence_statuses or ["unlocated"]
        )
        if mapping.get("overall_status") != expected_overall:
            add_error(
                "quote_source_consistency",
                "mapping.overall_status",
                f"overall_status 应为 {expected_overall}，"
                f"实际为 {mapping.get('overall_status')!r}",
                line=line,
                record_id=record_id,
            )
        mapping_status_counts[
            str(mapping.get("overall_status", ""))
        ] += 1
        match_mode_counts[
            str(
                evidence_list[0].get("match_mode", "unlocated")
                if evidence_list
                else "unlocated"
            )
        ] += 1

    for paper_id in sorted(paper_to_split):
        count = paper_counts.get(paper_id, 0)
        if count != QUOTA_PER_PAPER:
            add_error(
                "five_per_paper_quota",
                f"quota[{paper_id}]",
                f"论文 {paper_id} 有 {count} 题，应为 {QUOTA_PER_PAPER} 题",
            )

    if split_counts["dev"] != EXPECTED_DEV_RECORDS or split_counts[
        "val"
    ] != EXPECTED_VAL_RECORDS:
        add_error(
            "split_50_50",
            "records",
            f"题目数目应为开发 {EXPECTED_DEV_RECORDS}、验证 "
            f"{EXPECTED_VAL_RECORDS}，实际为开发 {split_counts['dev']}、"
            f"验证 {split_counts['val']}",
        )
    if len(records) != EXPECTED_DEV_RECORDS + EXPECTED_VAL_RECORDS:
        add_error(
            "five_per_paper_quota",
            "records",
            f"总题数应为 {EXPECTED_DEV_RECORDS + EXPECTED_VAL_RECORDS}，"
            f"实际为 {len(records)}",
        )

    if is_frozen:
        total_reference = record_kind_counts.get("reference", 0)
        total_handwritten = record_kind_counts.get("handwritten", 0)
        if (
            total_reference != FROZEN_REFERENCE_COUNT
            or total_handwritten != FROZEN_HANDWRITTEN_COUNT
        ):
            add_error(
                "frozen_composition",
                "records",
                f"冻结版应由 {FROZEN_REFERENCE_COUNT} 道参考题 + "
                f"{FROZEN_HANDWRITTEN_COUNT} 道手写题组成，实际为 "
                f"{total_reference} + {total_handwritten}",
            )
        if (
            reference_kind_by_split["dev"] != 40
            or reference_kind_by_split["val"] != 50
            or handwritten_kind_by_split["dev"] != 10
            or handwritten_kind_by_split["val"] != 0
        ):
            add_error(
                "frozen_composition",
                "split",
                f"冻结版应为开发 40 参考 + 10 手写、验证 50 参考 + 0 手写；"
                f"实际为开发 {reference_kind_by_split['dev']} 参考 + "
                f"{handwritten_kind_by_split['dev']} 手写、验证 "
                f"{reference_kind_by_split['val']} 参考 + "
                f"{handwritten_kind_by_split['val']} 手写",
            )
        for paper_id in sorted(paper_to_split):
            paper_split = paper_to_split[paper_id]
            expected_handwritten = 1 if paper_split == "dev" else 0
            actual_handwritten = handwritten_kind_by_paper.get(paper_id, 0)
            if actual_handwritten != expected_handwritten:
                add_error(
                    "frozen_composition",
                    f"handwritten_quota[{paper_id}]",
                    f"论文 {paper_id}（{paper_split}）应有 "
                    f"{expected_handwritten} 道手写题，实际为 "
                    f"{actual_handwritten} 道",
                )

    def check(category: str, detail: str, *, count: int | None = None) -> dict:
        payload: dict[str, Any] = {
            "passed": category not in error_categories,
            "detail": detail,
        }
        if count is not None:
            payload["count"] = count
        return payload

    warnings: list[str] = []
    if is_frozen:
        warnings.append(
            "冻结版含 9 道 simulated_human_writer_agent / "
            "simulated_human_reviewer_agent 标注的手写题，以及 simulated 复核"
            "标记的参考题修订与关键词复核；这些均非真实人工，仍需学习者复核。"
        )
        if human_reviewed_count < len(records):
            warnings.append(
                f"真实学习者已复核 {human_reviewed_count}/"
                f"{len(records)} 题；其余仍为待学习者复核或模拟复核标记。"
            )
        if independent_evidence_ids:
            warnings.append(
                f"独立支持多证据题 {len(independent_evidence_ids)} 道"
                f"（{'、'.join(independent_evidence_ids)}）由 "
                f"{SIMULATED_REVIEWER_AGENT} 补充并模拟核对，"
                "不是真实人工复核，仍需学习者复核。"
            )
    elif multi_evidence_count == 0:
        warnings.append(
            "当前候选数据没有多证据题（参考 R100 每条仅 1 个旧证据 ID）；"
            "计划要求的至少 1 道多证据题需由学习者在手写题/人工复核阶段补充，本任务未伪造。"
        )
    if not errors and not is_frozen:
        warnings.append(
            "100 条参考题均为 model_assisted_pending_human_review；"
            "A/B 查询中的英文关键词为 model_proposed_pending_learner_review，"
            "均需学习者逐题复核。"
        )

    if report_path is None:
        report_path = (
            DEFAULT_R100_VALIDATION_REPORT_PATH
            if is_frozen
            else DEFAULT_R_VALIDATION_REPORT_PATH
        )

    papers_with_five = sum(
        1
        for pid in paper_to_split
        if paper_counts.get(pid, 0) == QUOTA_PER_PAPER
    )
    independent_evidence_id_set = set(independent_evidence_ids)
    joint_evidence_ids = [
        record_id
        for record_id in multi_evidence_ids
        if record_id not in independent_evidence_id_set
    ]
    independent_ids_text = "、".join(independent_evidence_ids) or "无"
    joint_ids_text = "、".join(joint_evidence_ids) or "无"

    report = {
        "schema_version": SCHEMA_VERSION,
        "task": TASK_NAME if not is_frozen else "D03 T09",
        "status": "passed" if not errors else "failed",
        "stage": stage,
        "report_path": display_path(report_path),
        "dataset": {
            "path": dataset_label,
            "sha256": (
                _sha256_file(dataset_path)
                if Path(dataset_path).is_file()
                else None
            ),
            "record_count": len(records),
        },
        "chunks": {
            "path": display_path(chunks_path),
            "sha256": chunks_sha256,
            "chunk_count": len(current_chunks),
            "policy_id": manifest.get("policy", {}).get("policy_id"),
            "corpus_fingerprint_sha256": manifest.get("corpus", {}).get(
                "fingerprint_sha256"
            ),
        },
        "split": {
            "path": display_path(split_path),
            "seed": split_seed,
            "dev_papers": dev_papers,
            "val_papers": val_papers,
        },
        "summary": {
            "stage": stage,
            "record_count": len(records),
            "paper_count": len(paper_counts),
            "split_record_counts": split_counts,
            "record_kind_counts": dict(record_kind_counts),
            "dev_record_kind_counts": {
                "reference": reference_kind_by_split["dev"],
                "handwritten": handwritten_kind_by_split["dev"],
            },
            "val_record_kind_counts": {
                "reference": reference_kind_by_split["val"],
                "handwritten": handwritten_kind_by_split["val"],
            },
            "handwritten_origin_counts": dict(handwritten_origin_counts),
            "per_paper_record_counts": {
                paper_id: paper_counts.get(paper_id, 0)
                for paper_id in sorted(paper_to_split)
            },
            "mapping_statuses": mapping_status_counts,
            "quote_match_modes": match_mode_counts,
            "multi_evidence_item_count": multi_evidence_count,
            "multi_evidence_item_ids": multi_evidence_ids,
            "independent_evidence_item_count": len(
                independent_evidence_ids
            ),
            "independent_evidence_item_ids": independent_evidence_ids,
            "resolution_counts": dict(resolution_counts),
            "review_status_counts": dict(review_counts),
            "keywords_review_status_counts": dict(keywords_review_counts),
            "keyword_token_histogram": {
                str(key): value
                for key, value in sorted(keyword_token_histogram.items())
            },
            "keywords_out_of_range_count": len(keyword_out_of_range_ids),
            "keywords_out_of_range_ids": keyword_out_of_range_ids,
            "human_reviewed_count": human_reviewed_count,
            "simulated_reviewed_count": simulated_reviewed_count,
            "learner_handwritten_count": learner_handwritten_count,
        },
        "checks": {
            "unique_ids": check(
                "unique_ids", f"{len(seen_ids)} 个题号唯一"
            ),
            "normalized_duplicate_questions": check(
                "normalized_duplicate_questions",
                f"{len(seen_questions)} 条归一化问题互不重复",
            ),
            "paper_ownership": check(
                "paper_ownership",
                "题目、旧证据、新块与固定论文划分的归属一致",
            ),
            "chunk_existence": check(
                "chunk_existence",
                f"所有引用的新块均存在于当前 {len(current_chunks)} 块块库",
            ),
            "quote_source_consistency": check(
                "quote_source_consistency",
                "support_quote、旧块原文、定位方式和当前块映射一致",
            ),
            "five_per_paper_quota": check(
                "five_per_paper_quota",
                f"{papers_with_five}"
                f"/{len(paper_to_split)} 篇论文各 {QUOTA_PER_PAPER} 题",
            ),
            "split_50_50": check(
                "split_50_50",
                f"开发 {split_counts['dev']} 题 / 验证 {split_counts['val']} 题",
            ),
            "split_disjoint": check(
                "split_disjoint",
                "开发 10 篇与验证 10 篇论文互斥",
            ),
            "split_fixed": check(
                "split_fixed",
                "划分与 random.Random(20261117) 洗牌结果一致",
            ),
            "query_pairs": check(
                "query_pairs",
                "A 中文原问与 B 中文原问追加英文关键词成对固定",
            ),
            "review_honesty": check(
                "review_honesty",
                (
                    "真实学习者复核、模拟复核与待复核身份显式区分，"
                    "未冒充真实人工"
                    if is_frozen
                    else "复核状态与关键词状态均明确标为待学习者/人工复核"
                ),
            ),
            "multi_evidence_items": check(
                "multi_evidence_items",
                (
                    f"发现 {multi_evidence_count} 道多证据题"
                    f"（独立证据 {len(independent_evidence_ids)} 道："
                    f"{independent_ids_text}；联合证据 "
                    f"{len(joint_evidence_ids)} 道：{joint_ids_text}），"
                    "已逐条校验"
                    if multi_evidence_count
                    else (
                        "未发现多证据题（冻结版应至少 1 道）"
                        if is_frozen
                        else "未发现多证据题（参考 R100 均为单证据草稿）"
                    )
                ),
                count=multi_evidence_count,
            ),
            "record_id_format": check(
                "record_id_format",
                "冻结版题号按参考题 R-000 / 手写题 R-H00 格式校验",
            ),
            "frozen_composition": check(
                "frozen_composition",
                "90 参考题 + 10 手写题；开发 40 参考 + 10 手写、"
                "验证 50 参考；每篇开发论文恰好 1 道手写题",
            ),
            "keyword_range": check(
                "keyword_range",
                f"冻结版每题英文关键词均为 {KEYWORD_MIN_TOKENS}～"
                f"{KEYWORD_MAX_TOKENS} 个空白分隔词",
            ),
            "keyword_records": check(
                "keyword_records",
                "逐题保留关键词 pass/revise/proposed 决策与 before/after",
            ),
            "mapping_resolution": check(
                "mapping_resolution",
                "多块联合与单块选择裁决均已逐题校验，并与标准块一致",
            ),
            "revision_records": check(
                "revision_records",
                "冻结版逐题修改记录包含 before/after、reason、stage 与 simulation 标记",
            ),
        },
        "warnings": warnings,
        "errors": errors,
    }
    if report_path is not None:
        _write_json_atomic(report_path, report)
    if errors:
        raise RValidationError(errors)
    return report
