"""确定性的 20 篇论文块库：章节、位置、稳定 ID 与指纹校验。"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from myagent.corpus.chunking import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_TEXT_DIR,
    ChunkingPolicy,
    chunk_document,
    clean_document,
    load_chunking_policy,
)
from myagent.corpus.catalog import (
    DEFAULT_METADATA_PATH,
    PROJECT_ROOT,
    display_path,
    load_metadata,
)


DEFAULT_CHUNKS_PATH = PROJECT_ROOT / "corpus" / "chunks.jsonl"
DEFAULT_STORE_MANIFEST_PATH = PROJECT_ROOT / "corpus" / "manifest.json"
UNKNOWN_SECTION = "Unknown"
SCHEMA_VERSION = 1
TASK_NAME = "D02 T06"

_NUMBER_ONLY_RE = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,2})$")
_NUMBER_INLINE_RE = re.compile(
    r"^(\d{1,2}(?:\.\d{1,2}){0,2})\.?\s+(\S.*)$"
)
_SPECIAL_HEADINGS = {
    "references": "References",
    "appendix": "Appendix",
    "acknowledgments": "Acknowledgments",
    "acknowledgements": "Acknowledgments",
}
_STOP_HEADINGS = {"References", "Appendix"}


@dataclass(frozen=True)
class SectionHeading:
    line_number: int
    label: str


def sha256_normalized_file(path: Path) -> str:
    text = Path(path).read_text(encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _valid_heading_title(title: str) -> str | None:
    normalized = " ".join(title.split()).strip()
    if not normalized or len(normalized) > 110 or normalized[0].islower():
        return None
    if normalized[-1] in ".?!;,":
        return None
    if len([char for char in normalized if char.isalpha()]) < 2:
        return None
    if re.search(r"[=→←?;]", normalized) or ". " in normalized:
        return None
    return normalized


def _advance_number_state(
    state: tuple[int | None, int, int], number: str
) -> tuple[int | None, int, int] | None:
    parts = [int(part) for part in number.split(".")]
    major, minor, patch = state
    if len(parts) == 1:
        next_major = parts[0]
        if (major is None and next_major == 1) or (
            major is not None and next_major == major + 1
        ):
            return (next_major, 0, 0)
    elif len(parts) == 2:
        if major is not None and parts[0] == major and parts[1] == minor + 1:
            return (major, parts[1], 0)
    elif len(parts) == 3:
        if (
            major is not None
            and parts[0] == major
            and parts[1] == minor
            and parts[2] == patch + 1
        ):
            return (major, minor, parts[2])
    return None


def detect_section_headings(raw_lines: Sequence[str]) -> list[SectionHeading]:
    lines = [line.strip() for line in raw_lines]
    headings: list[SectionHeading] = []
    state: tuple[int | None, int, int] = (None, 0, 0)
    abstract_seen = False
    stopped_for_special = False

    for index, line in enumerate(lines):
        lowered = line.lower()
        blank_around = (
            (index == 0 or lines[index - 1] == "")
            and (index + 1 >= len(lines) or lines[index + 1] == "")
        )

        if (
            lowered == "abstract"
            and not abstract_seen
            and state[0] is None
            and index < 200
        ):
            headings.append(SectionHeading(index + 1, "Abstract"))
            abstract_seen = True
            continue

        appendix_without_leading_blank = (
            lowered == "appendix"
            and (index + 1 >= len(lines) or lines[index + 1] == "")
        )
        if lowered in _SPECIAL_HEADINGS and (
            blank_around or appendix_without_leading_blank
        ):
            label = _SPECIAL_HEADINGS[lowered]
            if label in _STOP_HEADINGS:
                stopped_for_special = True
            if not any(heading.label == label for heading in headings):
                headings.append(SectionHeading(index + 1, label))
            continue

        if stopped_for_special:
            continue

        candidate: tuple[str, str, int] | None = None
        number_only = _NUMBER_ONLY_RE.fullmatch(line)
        if number_only and index + 2 < len(lines):
            header = lines[index + 1]
            if header and lines[index + 2] == "":
                next_index = index + 3
                while next_index < len(lines) and lines[next_index] == "":
                    next_index += 1
                next_content = lines[next_index] if next_index < len(lines) else ""
                short_content_ok = (
                    not next_content
                    or len(next_content) >= 30
                    or next_content[0].isupper()
                    or next_content.startswith(line + ".")
                )
                if short_content_ok:
                    title = _valid_heading_title(header)
                    if title:
                        candidate = (line, title, index + 1)
        else:
            inline = _NUMBER_INLINE_RE.match(line)
            if inline and (index == 0 or lines[index - 1] == ""):
                title = _valid_heading_title(inline.group(2))
                if title:
                    candidate = (inline.group(1), title, index)

        if candidate is None:
            continue
        number, title, zero_based_line = candidate
        next_state = _advance_number_state(state, number)
        if next_state is None:
            continue
        state = next_state
        headings.append(
            SectionHeading(zero_based_line + 1, f"{number} {title}")
        )

    return headings


def _section_states(
    line_count: int, headings: Sequence[SectionHeading]
) -> list[tuple[str, int | None]]:
    by_line = {heading.line_number: heading for heading in headings}
    states: list[tuple[str, int | None]] = [
        (UNKNOWN_SECTION, None)
    ] * (line_count + 1)
    current: tuple[str, int | None] = (UNKNOWN_SECTION, None)
    for line_number in range(1, line_count + 1):
        heading = by_line.get(line_number)
        if heading is not None:
            current = (heading.label, line_number)
        states[line_number] = current
    return states


def _chunk_section(
    states: Sequence[tuple[str, int | None]], line_start: int, line_end: int
) -> tuple[str, int | None, list[str]]:
    unique_states: list[tuple[str, int | None]] = []
    candidates: list[str] = []
    for line_number in range(line_start, line_end + 1):
        state = states[line_number]
        if state not in unique_states:
            unique_states.append(state)
        if state[0] not in candidates:
            candidates.append(state[0])
    if len(unique_states) == 1:
        section, heading_line = unique_states[0]
        return section, heading_line, candidates
    return UNKNOWN_SECTION, None, candidates


def section_slug(section: str) -> str:
    normalized = (
        unicodedata.normalize("NFKD", section)
        .encode("ascii", "ignore")
        .decode("ascii")
        .lower()
    )
    slug = re.sub(r"[^a-z0-9]+", "-", normalized).strip("-")
    return slug or "unknown"


def make_chunk_id(
    paper_id: str,
    *,
    section: str,
    line_start: int,
    line_end: int,
    char_start: int,
    char_end: int,
    text: str,
) -> str:
    text_digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return (
        f"{paper_id}:{section_slug(section)}:"
        f"l{line_start}-{line_end}:c{char_start}-{char_end}:{text_digest[:12]}"
    )


def _corpus_fingerprint(
    metadata_sha256: str, sources: Sequence[dict[str, Any]]
) -> str:
    payload = {
        "metadata_sha256": metadata_sha256,
        "papers": [
            {
                "paper_id": source["paper_id"],
                "title": source["title"],
                "text_sha256": source["text_sha256"],
            }
            for source in sorted(
                sources, key=lambda source: str(source["paper_id"])
            )
        ],
    }
    canonical = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _load_sources(
    metadata_path: Path, text_dir: Path
) -> tuple[list[dict[str, Any]], str]:
    metadata_records = load_metadata(metadata_path)
    if not metadata_records:
        raise ValueError("语料为空：元数据中没有论文记录")

    paper_ids = [str(record["paper_id"]).strip() for record in metadata_records]
    duplicates = sorted(
        paper_id for paper_id, count in Counter(paper_ids).items() if count > 1
    )
    if duplicates:
        raise ValueError(f"论文 ID 重复：{', '.join(duplicates)}")

    text_root = Path(text_dir)
    if not text_root.is_dir():
        raise FileNotFoundError(f"TXT 目录不存在：{text_root}")

    sources: list[dict[str, Any]] = []
    for record in sorted(
        metadata_records, key=lambda item: str(item["paper_id"]).strip()
    ):
        paper_id = str(record["paper_id"]).strip()
        txt_path = text_root / f"{paper_id}.txt"
        if not txt_path.is_file():
            raise FileNotFoundError(f"缺少论文 TXT：{paper_id}（{txt_path}）")
        raw_text = txt_path.read_text(encoding="utf-8")
        text_sha256 = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
        if (
            record.get("text_sha256") not in (None, "")
            and record.get("text_sha256") != text_sha256
        ):
            raise ValueError(f"论文 {paper_id} 的 TXT 校验值不匹配")
        if (
            record.get("text_chars") is not None
            and record.get("text_chars") != len(raw_text)
        ):
            raise ValueError(f"论文 {paper_id} 的 TXT 字符数不匹配")
        sources.append(
            {
                "paper_id": paper_id,
                "title": str(record.get("title") or "").strip(),
                "raw_text": raw_text,
                "text_path": txt_path,
                "text_chars": len(raw_text),
                "text_sha256": text_sha256,
            }
        )
    return sources, sha256_normalized_file(metadata_path)


def _build_records_for_paper(
    source: dict[str, Any], policy: ChunkingPolicy
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    paper_id = source["paper_id"]
    document = clean_document(paper_id, source["raw_text"])
    chunks = chunk_document(document, policy)
    if not chunks:
        raise ValueError(
            f"论文 {paper_id} 没有产生任何块（TXT 为空或清洗后没有文本）"
        )

    headings = detect_section_headings(document.raw_lines)
    states = _section_states(len(document.raw_lines), headings)
    records: list[dict[str, Any]] = []
    for chunk in chunks:
        section, heading_line, candidates = _chunk_section(
            states, chunk.line_start, chunk.line_end
        )
        text_sha256 = hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()
        chunk_id = make_chunk_id(
            paper_id,
            section=section,
            line_start=chunk.line_start,
            line_end=chunk.line_end,
            char_start=chunk.char_start,
            char_end=chunk.char_end,
            text=chunk.text,
        )
        records.append(
            {
                "chunk_id": chunk_id,
                "chunk_index": chunk.index,
                "paper_id": paper_id,
                "title": source["title"],
                "section": section,
                "section_heading_line": heading_line,
                "section_candidates": candidates,
                "line_start": chunk.line_start,
                "line_end": chunk.line_end,
                "char_start": chunk.char_start,
                "char_end": chunk.char_end,
                "text_sha256": text_sha256,
                "text": chunk.text,
            }
        )

    lengths = [len(record["text"]) for record in records]
    paper_entry = {
        "paper_id": paper_id,
        "title": source["title"],
        "text_path": display_path(source["text_path"]),
        "text_chars": source["text_chars"],
        "text_sha256": source["text_sha256"],
        "chunk_count": len(records),
        "chunk_chars_min": min(lengths),
        "chunk_chars_max": max(lengths),
        "headings": [
            {"line": heading.line_number, "section": heading.label}
            for heading in headings
        ],
    }
    return records, paper_entry


def validate_chunk_records(records: Sequence[dict[str, Any]]) -> None:
    if not records:
        raise ValueError("块记录为空：没有可校验的块")
    seen_ids: set[str] = set()
    seen_indexes: set[tuple[str, int]] = set()
    required_fields = (
        "chunk_id",
        "chunk_index",
        "paper_id",
        "title",
        "section",
        "line_start",
        "line_end",
        "char_start",
        "char_end",
        "text",
        "text_sha256",
    )
    for position, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise ValueError(f"第 {position} 条块记录必须是 JSON 对象")
        missing = [field for field in required_fields if field not in record]
        chunk_id = record.get("chunk_id")
        if (
            "chunk_id" in missing
            or not isinstance(chunk_id, str)
            or not chunk_id.strip()
        ):
            raise ValueError(f"第 {position} 条块记录缺少 chunk_id")
        if missing:
            raise ValueError(
                f"第 {position} 条块记录缺少字段：{', '.join(missing)}"
            )
        if chunk_id in seen_ids:
            raise ValueError(f"块 ID 冲突/重复：{chunk_id}")
        seen_ids.add(chunk_id)
        paper_id = record["paper_id"]
        chunk_index = record["chunk_index"]
        if not isinstance(paper_id, str) or not paper_id:
            raise ValueError(f"第 {position} 条块记录缺少 paper_id")
        if (
            isinstance(chunk_index, bool)
            or not isinstance(chunk_index, int)
            or chunk_index < 0
        ):
            raise ValueError(
                f"第 {position} 条块记录的 chunk_index 必须是非负整数"
            )
        if not isinstance(record["title"], str):
            raise ValueError(f"第 {position} 条块记录的 title 必须是字符串")
        if (
            not isinstance(record["section"], str)
            or not record["section"].strip()
        ):
            raise ValueError(f"第 {position} 条块记录的 section 不能为空")
        index_key = (paper_id, chunk_index)
        if index_key in seen_indexes:
            raise ValueError(
                f"论文 {paper_id} 的块序号重复：{chunk_index}"
            )
        seen_indexes.add(index_key)
        line_start = record["line_start"]
        line_end = record["line_end"]
        char_start = record["char_start"]
        char_end = record["char_end"]
        if (
            any(
                isinstance(value, bool) or not isinstance(value, int)
                for value in (line_start, line_end, char_start, char_end)
            )
            or line_start < 1
            or line_end < line_start
            or char_start < 0
            or char_end <= char_start
        ):
            raise ValueError(f"块 {chunk_id} 的原始位置非法")
        text = record["text"]
        if not isinstance(text, str) or not text:
            raise ValueError(f"块 {chunk_id} 的正文为空")
        if len(text) != char_end - char_start:
            raise ValueError(f"块 {chunk_id} 的字符范围与正文长度不一致")
        text_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if record["text_sha256"] != text_sha256:
            raise ValueError(f"块 {chunk_id} 的 text_sha256 与正文不一致")
        expected_id = make_chunk_id(
            paper_id,
            section=str(record["section"]),
            line_start=line_start,
            line_end=line_end,
            char_start=char_start,
            char_end=char_end,
            text=text,
        )
        if chunk_id != expected_id:
            raise ValueError(
                f"块 ID 与内容不一致：{chunk_id}（应为 {expected_id}）"
            )


def _serialize_chunks(records: Sequence[dict[str, Any]]) -> str:
    return "".join(
        json.dumps(record, ensure_ascii=False) + "\n" for record in records
    )


def _write_files_atomically(entries: Sequence[tuple[Path, bytes]]) -> None:
    temporary_files: list[tuple[Path, Path]] = []
    try:
        for destination, payload in entries:
            destination.parent.mkdir(parents=True, exist_ok=True)
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{destination.name}.",
                suffix=".tmp",
                dir=destination.parent,
            )
            temporary_path = Path(temporary_name)
            try:
                with os.fdopen(descriptor, "wb") as handle:
                    handle.write(payload)
            except Exception:
                if temporary_path.exists():
                    temporary_path.unlink()
                raise
            temporary_files.append((temporary_path, destination))
        for temporary_path, destination in temporary_files:
            os.replace(temporary_path, destination)
    except Exception:
        for temporary_path, _ in temporary_files:
            if temporary_path.exists():
                temporary_path.unlink()
        raise


def write_chunk_store(
    chunks_path: Path,
    manifest_path: Path,
    records: Sequence[dict[str, Any]],
    manifest: dict[str, Any],
) -> None:
    chunks_path = Path(chunks_path)
    manifest_path = Path(manifest_path)
    if chunks_path.resolve() == manifest_path.resolve():
        raise ValueError("块文件与清单文件不能是同一路径")
    validate_chunk_records(records)
    chunks_text = _serialize_chunks(records)
    chunks_digest = hashlib.sha256(chunks_text.encode("utf-8")).hexdigest()
    store_meta = manifest.get("store")
    if not isinstance(store_meta, dict):
        raise ValueError("清单缺少 store 信息")
    if store_meta.get("chunks_sha256") != chunks_digest:
        raise ValueError("清单中的 chunks_sha256 与实际块文件不一致")
    if store_meta.get("chunk_count") != len(records):
        raise ValueError("清单中的 chunk_count 与实际块数不一致")
    manifest_text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    _write_files_atomically(
        [
            (chunks_path, chunks_text.encode("utf-8")),
            (manifest_path, manifest_text.encode("utf-8")),
        ]
    )


def build_chunk_store(
    *,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    text_dir: Path = DEFAULT_TEXT_DIR,
    config_path: Path = DEFAULT_CONFIG_PATH,
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    manifest_path: Path = DEFAULT_STORE_MANIFEST_PATH,
) -> dict[str, Any]:
    metadata_path = Path(metadata_path)
    text_dir = Path(text_dir)
    config_path = Path(config_path)
    policy = load_chunking_policy(config_path)
    sources, metadata_sha256 = _load_sources(metadata_path, text_dir)

    all_records: list[dict[str, Any]] = []
    paper_entries: list[dict[str, Any]] = []
    for source in sources:
        records, paper_entry = _build_records_for_paper(source, policy)
        all_records.extend(records)
        paper_entries.append(paper_entry)

    duplicate_ids = sorted(
        chunk_id
        for chunk_id, count in Counter(
            record["chunk_id"] for record in all_records
        ).items()
        if count > 1
    )
    if duplicate_ids:
        raise ValueError(f"块 ID 冲突/重复：{', '.join(duplicate_ids)}")

    chunks_text = _serialize_chunks(all_records)
    chunks_sha256 = hashlib.sha256(chunks_text.encode("utf-8")).hexdigest()
    lengths = [len(record["text"]) for record in all_records]
    papers_without_chunks = [
        entry["paper_id"] for entry in paper_entries if entry["chunk_count"] == 0
    ]
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "task": TASK_NAME,
        "policy": {
            "policy_id": policy.policy_id,
            "method": policy.method,
            "window_size": policy.window_size,
            "overlap": policy.overlap,
            "step": policy.step,
            "config_path": display_path(config_path),
            "config_sha256": sha256_normalized_file(config_path),
        },
        "corpus": {
            "metadata_path": display_path(metadata_path),
            "metadata_sha256": metadata_sha256,
            "text_dir": display_path(text_dir),
            "fingerprint_sha256": _corpus_fingerprint(
                metadata_sha256, sources
            ),
            "paper_count": len(paper_entries),
            "paper_ids": [entry["paper_id"] for entry in paper_entries],
            "text_chars_total": sum(
                source["text_chars"] for source in sources
            ),
            "papers": paper_entries,
        },
        "store": {
            "chunks_sha256": chunks_sha256,
            "chunk_count": len(all_records),
            "paper_count_with_chunks": sum(
                1 for entry in paper_entries if entry["chunk_count"] > 0
            ),
            "papers_without_chunks": papers_without_chunks,
            "chunk_chars_min": min(lengths),
            "chunk_chars_max": max(lengths),
            "unknown_section_chunks": sum(
                1
                for record in all_records
                if record["section"] == UNKNOWN_SECTION
            ),
            "cross_section_chunks": sum(
                1
                for record in all_records
                if len(record["section_candidates"]) > 1
            ),
        },
        "id_rule": {
            "format": (
                "{paper_id}:{section_slug}:l{line_start}-{line_end}:"
                "c{char_start}-{char_end}:{text_sha256_prefix_12}"
            ),
            "digest": "sha256(chunk.text encoded as utf-8)",
            "section_slug": (
                "NFKD -> ASCII lowercase -> non-alphanumeric runs collapsed to '-'"
            ),
        },
    }
    write_chunk_store(chunks_path, manifest_path, all_records, manifest)
    return manifest


def _load_json_object(path: Path, label: str) -> dict[str, Any]:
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


def load_chunk_records(chunks_path: Path = DEFAULT_CHUNKS_PATH) -> list[dict[str, Any]]:
    chunks_path = Path(chunks_path)
    if not chunks_path.is_file():
        raise FileNotFoundError(f"块文件不存在：{chunks_path}")
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        chunks_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"块文件第 {line_number} 行不是合法 JSON：{error.msg}"
            ) from error
        if not isinstance(record, dict):
            raise ValueError(f"块文件第 {line_number} 行必须是 JSON 对象")
        records.append(record)
    return records


def _snapshot_sources(
    metadata_path: Path, text_dir: Path
) -> tuple[list[dict[str, Any]], str]:
    metadata_records = load_metadata(metadata_path)
    paper_ids = [str(record["paper_id"]).strip() for record in metadata_records]
    duplicates = sorted(
        paper_id for paper_id, count in Counter(paper_ids).items() if count > 1
    )
    if duplicates:
        raise ValueError(f"论文 ID 重复：{', '.join(duplicates)}")
    text_root = Path(text_dir)
    sources: list[dict[str, Any]] = []
    for record in sorted(
        metadata_records, key=lambda item: str(item["paper_id"]).strip()
    ):
        paper_id = str(record["paper_id"]).strip()
        txt_path = text_root / f"{paper_id}.txt"
        exists = txt_path.is_file()
        raw_text = txt_path.read_text(encoding="utf-8") if exists else None
        sources.append(
            {
                "paper_id": paper_id,
                "title": str(record.get("title") or "").strip(),
                "raw_text": raw_text,
                "text_path": txt_path,
                "text_chars": len(raw_text) if raw_text is not None else None,
                "text_sha256": (
                    hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
                    if raw_text is not None
                    else None
                ),
                "exists": exists,
            }
        )
    return sources, sha256_normalized_file(metadata_path)


def _validate_manifest_shape(manifest: dict[str, Any]) -> None:
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("块库清单的 schema_version 不受支持")
    for key in ("policy", "corpus", "store"):
        if not isinstance(manifest.get(key), dict):
            raise ValueError(f"块库清单缺少 {key} 信息")
    papers = manifest["corpus"].get("papers")
    if not isinstance(papers, list) or not papers:
        raise ValueError("块库清单没有论文记录")


def check_chunk_store(
    *,
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    manifest_path: Path = DEFAULT_STORE_MANIFEST_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    text_dir: Path = DEFAULT_TEXT_DIR,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> dict[str, Any]:
    chunks_path = Path(chunks_path)
    manifest_path = Path(manifest_path)
    metadata_path = Path(metadata_path)
    text_dir = Path(text_dir)
    config_path = Path(config_path)

    manifest = _load_json_object(manifest_path, "块库清单")
    _validate_manifest_shape(manifest)
    records = load_chunk_records(chunks_path)
    validate_chunk_records(records)

    chunks_text = chunks_path.read_text(encoding="utf-8")
    actual_chunks_sha = hashlib.sha256(
        chunks_text.encode("utf-8")
    ).hexdigest()
    store_meta = manifest["store"]
    if store_meta.get("chunks_sha256") != actual_chunks_sha:
        raise ValueError(
            "块文件摘要与清单不一致（chunks_sha256 不匹配），请重建块库"
        )
    if store_meta.get("chunk_count") != len(records):
        raise ValueError("清单中的 chunk_count 与实际块数不一致，请重建块库")

    current_config_sha = sha256_normalized_file(config_path)
    if current_config_sha != manifest["policy"].get("config_sha256"):
        raise ValueError(
            "分块配置已变更，块库已过期（stale）："
            f"配置指纹 {current_config_sha} 与清单 "
            f"{manifest['policy'].get('config_sha256')} 不一致；"
            "请运行 `python -m myagent chunks build` 重建。"
        )
    policy = load_chunking_policy(config_path)
    policy_fields = {
        "policy_id": policy.policy_id,
        "method": policy.method,
        "window_size": policy.window_size,
        "overlap": policy.overlap,
        "step": policy.step,
    }
    for key, value in policy_fields.items():
        if manifest["policy"].get(key) != value:
            raise ValueError(
                f"清单中的分块参数 {key} 与配置文件不一致，块库已过期；"
                "请运行 `python -m myagent chunks build` 重建。"
            )

    sources, metadata_sha256 = _snapshot_sources(metadata_path, text_dir)
    manifest_corpus = manifest["corpus"]
    manifest_papers = {
        str(entry["paper_id"]): entry
        for entry in manifest_corpus["papers"]
    }
    current_papers = {source["paper_id"]: source for source in sources}
    missing_papers = sorted(set(manifest_papers) - set(current_papers))
    added_papers = sorted(set(current_papers) - set(manifest_papers))
    missing_text = sorted(
        paper_id
        for paper_id in manifest_papers
        if paper_id in current_papers
        and not current_papers[paper_id]["exists"]
    )
    changed_text = sorted(
        paper_id
        for paper_id in manifest_papers
        if paper_id in current_papers
        and current_papers[paper_id]["exists"]
        and current_papers[paper_id]["text_sha256"]
        != manifest_papers[paper_id].get("text_sha256")
    )
    metadata_changed = metadata_sha256 != manifest_corpus.get(
        "metadata_sha256"
    )
    current_fingerprint = _corpus_fingerprint(
        metadata_sha256,
        [
            {
                **source,
                "text_sha256": source["text_sha256"] or "",
            }
            for source in sources
        ],
    )
    problems: list[str] = []
    if metadata_changed:
        problems.append("元数据已变化")
    if missing_papers:
        problems.append(f"缺少论文：{', '.join(missing_papers)}")
    if added_papers:
        problems.append(f"新增论文：{', '.join(added_papers)}")
    if missing_text:
        problems.append(f"缺少 TXT：{', '.join(missing_text)}")
    if changed_text:
        problems.append(f"文本已变化：{', '.join(changed_text)}")
    if not problems and current_fingerprint != manifest_corpus.get(
        "fingerprint_sha256"
    ):
        problems.append("语料指纹不一致")
    if problems:
        raise ValueError(
            "块库已过期（stale）：语料发生变化（"
            + "；".join(problems)
            + "）；请运行 `python -m myagent chunks build` 重建。"
        )

    if any(
        not source["exists"] for source in sources
    ):  # 与上方的 missing_text 检查保持一致，防御性兜底
        raise ValueError(
            "块库已过期（stale）：部分论文 TXT 缺失；请运行 "
            "`python -m myagent chunks build` 重建。"
        )

    expected_records: list[dict[str, Any]] = []
    expected_entries: list[dict[str, Any]] = []
    for source in sources:
        built, entry = _build_records_for_paper(source, policy)
        expected_records.extend(built)
        expected_entries.append(entry)
    if [record["chunk_id"] for record in expected_records] != [
        record["chunk_id"] for record in records
    ] or expected_records != records:
        raise ValueError(
            "块记录与当前文本/配置的确定性重建结果不一致，请重建块库"
        )
    if expected_entries != manifest["corpus"]["papers"]:
        raise ValueError(
            "清单中的论文块统计与确定性重建结果不一致，请重建块库"
        )

    actual_counts = Counter(record["paper_id"] for record in records)
    papers_without_chunks = sorted(
        paper_id
        for paper_id in current_papers
        if actual_counts[paper_id] == 0
    )
    if papers_without_chunks:
        raise ValueError(
            "块库校验失败：以下论文没有块："
            + ", ".join(papers_without_chunks)
        )
    unknown_papers = sorted(set(actual_counts) - set(current_papers))
    if unknown_papers:
        raise ValueError(
            "块库校验失败：块记录包含未知论文："
            + ", ".join(unknown_papers)
        )
    for paper_id, entry in manifest_papers.items():
        if actual_counts[paper_id] != entry.get("chunk_count"):
            raise ValueError(
                f"清单中论文 {paper_id} 的 chunk_count 与实际块数不一致"
            )

    lengths = [len(record["text"]) for record in records]
    return {
        "policy_id": manifest["policy"]["policy_id"],
        "paper_count": len(current_papers),
        "chunk_count": len(records),
        "config_sha256": current_config_sha,
        "corpus_fingerprint_sha256": manifest_corpus[
            "fingerprint_sha256"
        ],
        "chunks_sha256": actual_chunks_sha,
        "papers_without_chunks": papers_without_chunks,
        "chunk_chars_min": min(lengths),
        "chunk_chars_max": max(lengths),
        "unknown_section_chunks": sum(
            1
            for record in records
            if record["section"] == UNKNOWN_SECTION
        ),
        "cross_section_chunks": sum(
            1
            for record in records
            if len(record.get("section_candidates", [])) > 1
        ),
    }


def lookup_chunk(
    chunk_id: str,
    *,
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    manifest_path: Path = DEFAULT_STORE_MANIFEST_PATH,
) -> dict[str, Any]:
    manifest = _load_json_object(manifest_path, "块库清单")
    _validate_manifest_shape(manifest)
    records = load_chunk_records(chunks_path)
    validate_chunk_records(records)
    record = next(
        (item for item in records if item["chunk_id"] == chunk_id), None
    )
    if record is None:
        raise ValueError(f"未找到块 ID：{chunk_id}")

    paper = next(
        (
            entry
            for entry in manifest["corpus"]["papers"]
            if entry["paper_id"] == record["paper_id"]
        ),
        None,
    )
    if paper is None:
        raise ValueError(
            f"清单中缺少论文 {record['paper_id']} 的来源信息，请重建块库"
        )
    source_path = Path(str(paper["text_path"]))
    if not source_path.is_absolute():
        source_path = PROJECT_ROOT / source_path
    if not source_path.is_file():
        raise FileNotFoundError(f"来源 TXT 不存在：{source_path}")
    raw_text = source_path.read_text(encoding="utf-8")
    raw_lines = raw_text.splitlines()
    line_start = record["line_start"]
    line_end = record["line_end"]
    if line_start < 1 or line_end > len(raw_lines):
        raise ValueError(
            f"块 {chunk_id} 的原始行号超出 TXT 范围，请重建块库"
        )
    document = clean_document(record["paper_id"], raw_text)
    char_start = record["char_start"]
    char_end = record["char_end"]
    if (
        char_end > len(document.text)
        or document.text[char_start:char_end] != record["text"]
    ):
        raise ValueError(
            f"块 {chunk_id} 与当前 TXT 清洗结果不一致，请重建块库"
        )
    return {
        "chunk": record,
        "paper": paper,
        "source_path": display_path(source_path),
        "source_lines": [
            {"line": line_number, "text": raw_lines[line_number - 1]}
            for line_number in range(line_start, line_end + 1)
        ],
    }
