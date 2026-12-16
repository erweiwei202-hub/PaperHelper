"""论文文本清洗与分块。"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEXT_DIR = PROJECT_ROOT / "reference" / "corpus" / "papers" / "text"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "chunking.json"
DEFAULT_WINDOW_SIZE = 1000
DEFAULT_OVERLAP = 200


@dataclass(frozen=True)
class CleanParagraph:
    text: str
    line_start: int
    line_end: int
    char_start: int
    char_end: int


@dataclass(frozen=True)
class CleanDocument:
    paper_id: str
    raw_lines: tuple[str, ...]
    paragraphs: tuple[CleanParagraph, ...]
    text: str
    provenance: tuple[int, ...]


@dataclass(frozen=True)
class LineSpan:
    line_number: int
    start: int
    end: int


@dataclass(frozen=True)
class Chunk:
    index: int
    text: str
    char_start: int
    char_end: int
    line_start: int
    line_end: int
    line_spans: tuple[LineSpan, ...]


@dataclass(frozen=True)
class ChunkingPolicy:
    method: str = "window"
    window_size: int = DEFAULT_WINDOW_SIZE
    overlap: int = DEFAULT_OVERLAP

    def __post_init__(self) -> None:
        if self.method not in {"window", "paragraph"}:
            raise ValueError(f"不支持的切块方法：{self.method}")
        if (
            isinstance(self.window_size, bool)
            or not isinstance(self.window_size, int)
            or self.window_size <= 0
        ):
            raise ValueError("window_size 必须大于 0")
        if (
            isinstance(self.overlap, bool)
            or not isinstance(self.overlap, int)
            or self.overlap < 0
            or self.overlap >= self.window_size
        ):
            raise ValueError("overlap 必须满足 0 <= overlap < window_size")

    @property
    def policy_id(self) -> str:
        if self.method == "paragraph":
            return "paragraph"
        return f"window_{self.window_size}_{self.overlap}"

    @property
    def step(self) -> int:
        return self.window_size - self.overlap


def _is_ascii_letter(char: str) -> bool:
    return char.isascii() and char.isalpha()


def _join_line_records(
    records: list[tuple[int, str]],
) -> tuple[list[str], list[int]]:
    chars: list[str] = []
    provenance: list[int] = []
    for line_number, original in records:
        normalized = re.sub(r"\s+", " ", original.strip())
        if not normalized:
            continue
        if chars:
            previous = chars[-1]
            next_char = normalized[0]
            if previous == "-":
                if (
                    len(chars) >= 2
                    and _is_ascii_letter(chars[-2])
                    and next_char.isascii()
                    and next_char.islower()
                ):
                    chars.pop()
                    provenance.pop()
            else:
                chars.append(" ")
                provenance.append(line_number)
        for char in normalized:
            chars.append(char)
            provenance.append(line_number)
    while chars and chars[-1] == " ":
        chars.pop()
        provenance.pop()
    return chars, provenance


def clean_document(paper_id: str, raw_text: str) -> CleanDocument:
    raw_lines = tuple(raw_text.splitlines())
    paragraphs: list[CleanParagraph] = []
    stream_chars: list[str] = []
    stream_provenance: list[int] = []
    pending: list[tuple[int, str]] = []

    def flush_paragraph() -> None:
        nonlocal pending
        if not pending:
            return
        chars, provenance = _join_line_records(pending)
        pending = []
        if not chars:
            return
        line_ids = [
            line_number
            for char, line_number in zip(chars, provenance)
            if not char.isspace()
        ]
        if stream_chars:
            stream_chars.append(" ")
            stream_provenance.append(paragraphs[-1].line_end)
        char_start = len(stream_chars)
        stream_chars.extend(chars)
        stream_provenance.extend(provenance)
        char_end = len(stream_chars)
        paragraphs.append(
            CleanParagraph(
                text="".join(chars),
                line_start=min(line_ids),
                line_end=max(line_ids),
                char_start=char_start,
                char_end=char_end,
            )
        )

    for line_number, raw_line in enumerate(raw_lines, start=1):
        if raw_line.strip():
            pending.append((line_number, raw_line))
        else:
            flush_paragraph()
    flush_paragraph()

    return CleanDocument(
        paper_id=paper_id,
        raw_lines=raw_lines,
        paragraphs=tuple(paragraphs),
        text="".join(stream_chars),
        provenance=tuple(stream_provenance),
    )


def load_document(paper_id: str, text_dir: Path = DEFAULT_TEXT_DIR) -> CleanDocument:
    raw_text = (Path(text_dir) / f"{paper_id}.txt").read_text(encoding="utf-8")
    return clean_document(paper_id, raw_text)


def clean_fragment(fragment: str) -> str:
    records = list(enumerate(fragment.splitlines(), start=1))
    chars, _ = _join_line_records(records)
    return "".join(chars)


def _build_line_spans(
    provenance: tuple[int, ...], char_start: int, char_end: int
) -> tuple[LineSpan, ...]:
    spans: list[LineSpan] = []
    if char_start >= char_end:
        return ()
    span_line = provenance[char_start]
    span_start = 0
    for offset, line_number in enumerate(provenance[char_start:char_end]):
        if line_number != span_line:
            spans.append(LineSpan(span_line, span_start, offset))
            span_line = line_number
            span_start = offset
    spans.append(LineSpan(span_line, span_start, char_end - char_start))
    return tuple(spans)


def _make_chunk(
    document: CleanDocument,
    index: int,
    char_start: int,
    char_end: int,
) -> Chunk:
    text = document.text[char_start:char_end]
    line_ids = [
        line_number
        for char, line_number in zip(text, document.provenance[char_start:char_end])
        if not char.isspace()
    ]
    if line_ids:
        line_start = min(line_ids)
        line_end = max(line_ids)
    else:
        line_start = document.provenance[char_start]
        line_end = document.provenance[char_end - 1]
    return Chunk(
        index=index,
        text=text,
        char_start=char_start,
        char_end=char_end,
        line_start=line_start,
        line_end=line_end,
        line_spans=_build_line_spans(document.provenance, char_start, char_end),
    )


def _paragraph_chunks(document: CleanDocument) -> list[Chunk]:
    chunks: list[Chunk] = []
    for paragraph in document.paragraphs:
        chunk = _make_chunk(
            document,
            len(chunks),
            paragraph.char_start,
            paragraph.char_end,
        )
        if chunk.text:
            chunks.append(chunk)
    return chunks


def _window_chunks(document: CleanDocument, policy: ChunkingPolicy) -> list[Chunk]:
    chunks: list[Chunk] = []
    text_length = len(document.text)
    start = 0
    while start < text_length:
        end = min(start + policy.window_size, text_length)
        chunks.append(_make_chunk(document, len(chunks), start, end))
        if end == text_length:
            break
        start += policy.step
    return chunks


def chunk_document(
    document: CleanDocument, policy: ChunkingPolicy = ChunkingPolicy()
) -> list[Chunk]:
    if policy.method == "paragraph":
        return _paragraph_chunks(document)
    return _window_chunks(document, policy)


def load_chunking_policy(path: Path = DEFAULT_CONFIG_PATH) -> ChunkingPolicy:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("分块配置必须是 JSON 对象")
    policy = ChunkingPolicy(
        method=str(payload.get("method", "")),
        window_size=payload.get("window_size", DEFAULT_WINDOW_SIZE),
        overlap=payload.get("overlap", DEFAULT_OVERLAP),
    )
    stored_policy_id = payload.get("policy_id")
    if stored_policy_id is not None and stored_policy_id != policy.policy_id:
        raise ValueError(
            f"配置中的 policy_id={stored_policy_id!r} 与实际参数 "
            f"{policy.policy_id!r} 不一致"
        )
    return policy
