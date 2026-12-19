"""对比段落拼接与滑窗分块的事实完整度。"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from myagent.corpus.chunking import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_TEXT_DIR,
    Chunk,
    ChunkingPolicy,
    CleanDocument,
    chunk_document,
    clean_fragment,
    load_chunking_policy,
    load_document,
)
from myagent.corpus.catalog import PROJECT_ROOT, DEFAULT_SPLIT_PATH, display_path, write_json


DEFAULT_FACTS_PATH = PROJECT_ROOT / "data" / "t05_facts.json"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "data" / "t05_chunk_comparison.json"
ANCHOR_GROUPS = ("主体", "条件", "结论")


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha256_text_file(path: Path) -> str:
    text = Path(path).read_text(encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def find_anchor_spans(text: str, anchor: str) -> list[tuple[int, int]]:
    pattern = re.compile(re.escape(anchor), flags=re.IGNORECASE)
    return [(match.start(), match.end()) for match in pattern.finditer(text)]


def _validate_anchors(anchors: object) -> dict[str, list[str]]:
    if not isinstance(anchors, dict):
        raise ValueError("anchors 必须是按主体、条件、结论分组的对象")
    if set(anchors) != set(ANCHOR_GROUPS):
        raise ValueError(
            f"anchors 必须且只能包含三组：{', '.join(ANCHOR_GROUPS)}"
        )
    normalized: dict[str, list[str]] = {}
    for group in ANCHOR_GROUPS:
        phrases = anchors[group]
        if (
            not isinstance(phrases, list)
            or not phrases
            or not all(isinstance(phrase, str) and phrase.strip() for phrase in phrases)
        ):
            raise ValueError(f"锚点组 {group!r} 必须是非空字符串列表")
        normalized[group] = phrases
    return normalized


def summarize_chunks(
    clean_quote: str,
    anchors: dict[str, list[str]],
    chunks: list[Chunk],
    quote_span: tuple[int, int] | None = None,
) -> dict[str, Any]:
    normalized_anchors = _validate_anchors(anchors)
    if not clean_quote:
        raise ValueError("clean_quote 不能为空")

    complete_chunks: list[dict[str, Any]] = []
    partial_chunks: list[dict[str, Any]] = []
    for chunk in chunks:
        matched: list[dict[str, str]] = []
        missing: list[dict[str, str]] = []
        for group in ANCHOR_GROUPS:
            for anchor in normalized_anchors[group]:
                item = {"group": group, "anchor": anchor}
                if find_anchor_spans(chunk.text, anchor):
                    matched.append(item)
                else:
                    missing.append(item)
        is_complete = not missing
        contains_clean_quote = clean_quote.casefold() in chunk.text.casefold()
        if is_complete != contains_clean_quote:
            raise ValueError(
                f"块 #{chunk.index} 的锚点完整性与整句包含性不一致："
                f"anchors_complete={is_complete}, "
                f"contains_clean_quote={contains_clean_quote}"
            )
        overlap_chars = 0
        if quote_span is not None:
            overlap_chars = max(
                0,
                min(chunk.char_end, quote_span[1])
                - max(chunk.char_start, quote_span[0]),
            )
        entry: dict[str, Any] = {
            "chunk_index": chunk.index,
            "line_start": chunk.line_start,
            "line_end": chunk.line_end,
            "char_start": chunk.char_start,
            "char_end": chunk.char_end,
            "contains_clean_quote": contains_clean_quote,
        }
        if is_complete:
            complete_chunks.append(entry)
        elif quote_span is not None and overlap_chars > 0:
            partial_chunks.append(
                {
                    **entry,
                    "overlap_chars": overlap_chars,
                    "missing_anchors": missing,
                }
            )

    return {
        "chunk_count": len(chunks),
        "complete_chunk_count": len(complete_chunks),
        "complete_chunk_ids": [
            entry["chunk_index"] for entry in complete_chunks
        ],
        "extra_duplicate_blocks": max(0, len(complete_chunks) - 1),
        "complete_chunks": complete_chunks,
        "partial_chunks": partial_chunks,
    }


def extract_fact_quote(
    document: CleanDocument, fact: dict[str, Any]
) -> tuple[str, str]:
    fact_id = str(fact.get("fact_id", "<unknown>"))
    start_line = fact.get("start_line")
    end_line = fact.get("end_line")
    if (
        isinstance(start_line, bool)
        or isinstance(end_line, bool)
        or not isinstance(start_line, int)
        or not isinstance(end_line, int)
        or not (1 <= start_line <= end_line <= len(document.raw_lines))
    ):
        raise ValueError(
            f"{fact_id}: start_line/end_line 超出原文行范围 {len(document.raw_lines)}"
        )
    start_marker = fact.get("start_marker")
    end_marker = fact.get("end_marker")
    if not isinstance(start_marker, str) or not start_marker:
        raise ValueError(f"{fact_id}: start_marker 不能为空")
    if not isinstance(end_marker, str) or not end_marker:
        raise ValueError(f"{fact_id}: end_marker 不能为空")

    selected_lines = document.raw_lines[start_line - 1 : end_line]
    raw_fragment = "\n".join(selected_lines)
    start_position = raw_fragment.find(start_marker)
    if start_position < 0:
        raise ValueError(f"{fact_id}: 在指定行范围内未找到 start_marker")
    end_position = raw_fragment.find(end_marker, start_position)
    if end_position < 0:
        raise ValueError(f"{fact_id}: 在指定行范围内未找到 end_marker")
    raw_quote = raw_fragment[
        start_position : end_position + len(end_marker)
    ]
    return raw_quote, clean_fragment(raw_quote)


def evaluate_fact(
    document: CleanDocument,
    fact: dict[str, Any],
    chunks_by_method: dict[str, list[Chunk]],
) -> dict[str, Any]:
    fact_id = str(fact.get("fact_id", "<unknown>"))
    anchors = _validate_anchors(fact.get("anchors"))
    raw_quote, clean_quote = extract_fact_quote(document, fact)

    for group in ANCHOR_GROUPS:
        for anchor in anchors[group]:
            if not find_anchor_spans(document.text, anchor):
                raise ValueError(
                    f"{fact_id}: 锚点未在清洗文本中命中：{anchor!r}"
                )
    quote_positions = find_anchor_spans(document.text, clean_quote)
    if len(quote_positions) != 1:
        raise ValueError(
            f"{fact_id}: 清洗后引句在全文定位次数应为 1，实际为 {len(quote_positions)}"
        )
    quote_start, quote_end = quote_positions[0]
    quote_line_ids = [
        line_number
        for char, line_number in zip(
            document.text[quote_start:quote_end],
            document.provenance[quote_start:quote_end],
        )
        if not char.isspace()
    ]
    if not quote_line_ids:
        raise ValueError(f"{fact_id}: 清洗后引句没有原文行位置")

    methods = {
        method_name: summarize_chunks(
            clean_quote,
            anchors,
            chunks,
            quote_span=(quote_start, quote_end),
        )
        for method_name, chunks in chunks_by_method.items()
    }
    return {
        "fact_id": fact_id,
        "paper_id": fact.get("paper_id"),
        "source_line_start": fact.get("start_line"),
        "source_line_end": fact.get("end_line"),
        "quote_line_start": min(quote_line_ids),
        "quote_line_end": max(quote_line_ids),
        "raw_quote": raw_quote,
        "clean_quote": clean_quote,
        "clean_quote_chars": len(clean_quote),
        "quote_span": {"char_start": quote_start, "char_end": quote_end},
        "anchors": anchors,
        "review": fact.get("review", {}),
        "methods": methods,
    }


def evaluate_comparison(
    facts_payload: dict[str, Any],
    *,
    split_payload: dict[str, Any],
    policy: ChunkingPolicy,
    config_payload: dict[str, Any] | None = None,
    facts_source: str = "data/t05_facts.json",
    facts_sha256: str | None = None,
    config_source: str = "configs/chunking.json",
    config_sha256: str | None = None,
    split_source: str = "data/split.json",
    split_sha256: str | None = None,
    text_dir: Path = DEFAULT_TEXT_DIR,
) -> dict[str, Any]:
    if not isinstance(facts_payload, dict):
        raise ValueError("事实文件必须是 JSON 对象")
    facts = facts_payload.get("facts")
    if not isinstance(facts, list) or not facts:
        raise ValueError("事实文件必须包含非空 facts 列表")
    dev_ids = split_payload.get("dev")
    if (
        not isinstance(dev_ids, list)
        or not dev_ids
        or not all(isinstance(paper_id, str) and paper_id for paper_id in dev_ids)
    ):
        raise ValueError("划分文件必须包含非空 dev 论文列表")
    dev_id_set = set(dev_ids)

    window_policy = (
        policy
        if policy.method == "window"
        else ChunkingPolicy(method="window")
    )
    documents: dict[str, CleanDocument] = {}
    paragraph_chunks: dict[str, list[Chunk]] = {}
    window_chunks: dict[str, list[Chunk]] = {}
    for paper_id in dev_ids:
        document = load_document(paper_id, text_dir)
        documents[paper_id] = document
        paragraph_chunks[paper_id] = chunk_document(
            document, ChunkingPolicy(method="paragraph")
        )
        window_chunks[paper_id] = chunk_document(document, window_policy)

    fact_entries: list[dict[str, Any]] = []
    seen_fact_ids: set[str] = set()
    for fact in facts:
        if not isinstance(fact, dict):
            raise ValueError("每条事实必须是 JSON 对象")
        fact_id = fact.get("fact_id")
        paper_id = fact.get("paper_id")
        if not isinstance(fact_id, str) or not fact_id:
            raise ValueError("事实缺少 fact_id")
        if fact_id in seen_fact_ids:
            raise ValueError(f"事实 ID 重复：{fact_id}")
        seen_fact_ids.add(fact_id)
        if not isinstance(paper_id, str) or paper_id not in dev_id_set:
            raise ValueError(
                f"{fact_id}: 论文 {paper_id!r} 不在开发集划分中"
            )
        fact_entries.append(
            evaluate_fact(
                documents[paper_id],
                fact,
                {
                    "paragraph": paragraph_chunks[paper_id],
                    window_policy.policy_id: window_chunks[paper_id],
                },
            )
        )

    method_names = ("paragraph", window_policy.policy_id)
    methods_summary: dict[str, dict[str, Any]] = {}
    for method_name in method_names:
        complete_ids = [
            entry["fact_id"]
            for entry in fact_entries
            if entry["methods"][method_name]["complete_chunk_count"] > 0
        ]
        incomplete_ids = [
            entry["fact_id"]
            for entry in fact_entries
            if entry["methods"][method_name]["complete_chunk_count"] == 0
        ]
        extra_duplicates = sum(
            entry["methods"][method_name]["extra_duplicate_blocks"]
            for entry in fact_entries
        )
        methods_summary[method_name] = {
            "policy_id": method_name,
            "complete_facts": len(complete_ids),
            "total_facts": len(fact_entries),
            "complete_fact_ids": complete_ids,
            "incomplete_fact_ids": incomplete_ids,
            "extra_duplicate_blocks": extra_duplicates,
        }

    paragraph_total = sum(len(chunks) for chunks in paragraph_chunks.values())
    window_total = sum(len(chunks) for chunks in window_chunks.values())
    all_paragraph_chunks = [
        chunk for chunks in paragraph_chunks.values() for chunk in chunks
    ]
    all_window_chunks = [
        chunk for chunks in window_chunks.values() for chunk in chunks
    ]
    chosen_policy: dict[str, Any] = {
        "policy_id": policy.policy_id,
        "method": policy.method,
        "window_size": policy.window_size,
        "overlap": policy.overlap,
        "step": policy.step,
        "config_path": config_source,
        "config_sha256": config_sha256,
    }
    if isinstance(config_payload, dict):
        for key in (
            "selected_option",
            "selected_by",
            "selected_on",
            "decision",
            "cleaning_rules",
        ):
            if key in config_payload:
                chosen_policy[key] = config_payload[key]

    return {
        "schema_version": 1,
        "task": "D02 T05",
        "facts_source": facts_source,
        "facts_sha256": facts_sha256,
        "split_source": split_source,
        "split_sha256": split_sha256,
        "dev_papers": list(dev_ids),
        "dev_corpus_stats": {
            "paper_count": len(dev_ids),
            "paragraph_chunks": paragraph_total,
            "window_policy_id": window_policy.policy_id,
            "window_chunks": window_total,
            "max_paragraph_chunk_chars": max(
                (len(chunk.text) for chunk in all_paragraph_chunks),
                default=0,
            ),
            "min_window_chunk_chars": min(
                (len(chunk.text) for chunk in all_window_chunks),
                default=0,
            ),
            "max_window_chunk_chars": max(
                (len(chunk.text) for chunk in all_window_chunks),
                default=0,
            ),
        },
        "window_policy": {
            "policy_id": window_policy.policy_id,
            "method": "window",
            "window_size": window_policy.window_size,
            "overlap": window_policy.overlap,
            "step": window_policy.step,
        },
        "chosen_policy": chosen_policy,
        "review_summary": facts_payload.get("review_summary", {}),
        "methodology": {
            "complete_definition": (
                "单个块同时包含主体、条件、结论三组全部锚点"
                "（忽略大小写的精确子串）才计完整"
            ),
            "quote_cross_check": (
                "每个块同时核对是否包含清洗后的完整引句；"
                "锚点完整性与整句包含性必须一致，不一致即报错"
            ),
            "extra_duplicate_blocks_definition": (
                "对每个事实计 max(0, 完整覆盖该事实的块数 - 1)，"
                "再对全部事实求和"
            ),
        },
        "summary": {
            "fact_count": len(fact_entries),
            "chosen_method": policy.policy_id,
            "methods": methods_summary,
        },
        "facts": fact_entries,
    }


def run_chunk_comparison(
    *,
    facts_path: Path = DEFAULT_FACTS_PATH,
    config_path: Path = DEFAULT_CONFIG_PATH,
    split_path: Path = DEFAULT_SPLIT_PATH,
    output_path: Path = DEFAULT_REPORT_PATH,
    text_dir: Path = DEFAULT_TEXT_DIR,
) -> dict[str, Any]:
    facts_payload = _read_json(facts_path)
    config_payload = _read_json(config_path)
    split_payload = _read_json(split_path)
    policy = load_chunking_policy(config_path)
    report = evaluate_comparison(
        facts_payload,
        split_payload=split_payload,
        policy=policy,
        config_payload=config_payload,
        facts_source=display_path(Path(facts_path)),
        facts_sha256=_sha256_text_file(facts_path),
        config_source=display_path(Path(config_path)),
        config_sha256=_sha256_text_file(config_path),
        split_source=display_path(Path(split_path)),
        split_sha256=_sha256_text_file(split_path),
        text_dir=text_dir,
    )
    write_json(output_path, report)
    return report
