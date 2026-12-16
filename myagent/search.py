from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
import re


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS_DIR = PROJECT_ROOT / "reference" / "corpus" / "papers" / "text"
DEFAULT_PAPER_IDS = ("selfrag", "reflexion")
_SENTENCE_END = re.compile(r'[.!?]["\')\]]*(?=\s|$)')


@dataclass(frozen=True)
class SearchHit:
    rank: int
    paper_id: str
    start_line: int
    end_line: int
    sentence: str
    previous_line: str | None
    next_line: str | None


def search_papers(
    query: str,
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    paper_ids: tuple[str, ...] = DEFAULT_PAPER_IDS,
    limit: int = 10,
) -> list[SearchHit]:
    terms = query.strip().split()
    if not terms:
        raise ValueError("检索词不能为空")
    if limit < 1:
        raise ValueError("返回条数必须大于 0")

    pattern = re.compile(r"\s+".join(re.escape(term) for term in terms), re.IGNORECASE)
    hits: list[SearchHit] = []

    for paper_id in paper_ids:
        text = (corpus_dir / f"{paper_id}.txt").read_text(encoding="utf-8")
        lines = text.splitlines()
        line_starts = [0]
        for line in lines:
            line_starts.append(line_starts[-1] + len(line) + 1)

        seen_sentences: set[tuple[int, int]] = set()
        for match in pattern.finditer(text):
            sentence_start, sentence_end = _sentence_span(text, match.start(), match.end())
            sentence_span = (sentence_start, sentence_end)
            if sentence_span in seen_sentences:
                continue
            seen_sentences.add(sentence_span)

            start_line = _line_number(line_starts, sentence_start)
            end_line = _line_number(line_starts, sentence_end - 1)
            previous_line = lines[start_line - 2].strip() if start_line > 1 else None
            next_line = lines[end_line].strip() if end_line < len(lines) else None
            hits.append(
                SearchHit(
                    rank=len(hits) + 1,
                    paper_id=paper_id,
                    start_line=start_line,
                    end_line=end_line,
                    sentence=text[sentence_start:sentence_end].strip(),
                    previous_line=previous_line or None,
                    next_line=next_line or None,
                )
            )
            if len(hits) == limit:
                return hits

    return hits


def _sentence_span(text: str, match_start: int, match_end: int) -> tuple[int, int]:
    boundaries = list(_SENTENCE_END.finditer(text, 0, match_start))
    sentence_start = boundaries[-1].end() if boundaries else 0
    while sentence_start < match_start and text[sentence_start].isspace():
        sentence_start += 1

    ending = _SENTENCE_END.search(text, match_end)
    sentence_end = ending.end() if ending else len(text)
    return sentence_start, sentence_end


def _line_number(line_starts: list[int], offset: int) -> int:
    return bisect_right(line_starts, offset)


def format_hits(query: str, hits: list[SearchHit]) -> str:
    if not hits:
        return f"未找到匹配结果：{query}"

    blocks: list[str] = []
    for hit in hits:
        block = [
            f"{hit.rank}. {hit.paper_id}（第 {hit.start_line}-{hit.end_line} 行）",
            f"   命中句：{hit.sentence}",
        ]
        if hit.previous_line is not None:
            block.append(f"   上一行：{hit.previous_line}")
        if hit.next_line is not None:
            block.append(f"   下一行：{hit.next_line}")
        blocks.append("\n".join(block))
    return "\n\n".join(blocks)

