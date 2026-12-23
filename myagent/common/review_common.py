"""复核与标注模块共用的严格 JSON、哈希、身份与短引校验。"""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping, Sequence


_DASH_TRANSLATION = str.maketrans(
    {
        "\u00a0": " ",
        "\u00ad": "",
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
    }
)


def canonical_sha256(payload: Any) -> str:
    """计算与键顺序、空白无关的 JSON 规范摘要。"""
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def normalize_newlines(text: str) -> str:
    return str(text).replace("\r\n", "\n").replace("\r", "\n")


def normalized_text_bytes(text: str) -> bytes:
    """把文本统一为 LF 行尾后编码为 UTF-8。"""
    return normalize_newlines(text).encode("utf-8")


def normalized_text_sha256(text: str) -> str:
    return hashlib.sha256(normalized_text_bytes(text)).hexdigest()


def raw_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized_file_bytes(path: Path) -> bytes:
    """按 UTF-8 文本读取并统一 LF 行尾，避免跨平台哈希漂移。"""
    text = Path(path).read_text(encoding="utf-8")
    return normalized_text_bytes(text)


def normalized_file_sha256(path: Path) -> str:
    return hashlib.sha256(normalized_file_bytes(Path(path))).hexdigest()


def _reject_duplicate_keys(
    pairs: list[tuple[str, Any]], description: str, path: Path
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"{description}存在重复键：{key}（{path}）")
        result[key] = value
    return result


def strict_json_load(path: Path, description: str) -> Any:
    """读取 JSON 并拒绝重复对象键，缺失文件保持 FileNotFoundError。"""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise
    except UnicodeDecodeError as error:
        raise ValueError(f"{description}不是合法 UTF-8：{path}") from error
    try:
        return json.loads(
            text,
            object_pairs_hook=lambda pairs: _reject_duplicate_keys(
                pairs, description, path
            ),
        )
    except json.JSONDecodeError as error:
        raise ValueError(f"{description}不是合法 JSON：{path}") from error


def read_json_object(path: Path, description: str) -> dict[str, Any]:
    payload = strict_json_load(path, description)
    if not isinstance(payload, dict):
        raise ValueError(f"{description}必须是 JSON 对象：{path}")
    return payload


def strict_json_loads(
    text: str, *, description: str, path: Path, line_number: int | None = None
) -> Any:
    location = (
        f"{path} 第 {line_number} 行" if line_number is not None else str(path)
    )
    try:
        return json.loads(
            text,
            object_pairs_hook=lambda pairs: _reject_duplicate_keys(
                pairs, description, Path(location)
            ),
        )
    except json.JSONDecodeError as error:
        raise ValueError(f"{description}不是合法 JSON：{location}") from error


def read_jsonl_objects(path: Path, description: str) -> list[dict[str, Any]]:
    path = Path(path)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        raise
    except UnicodeDecodeError as error:
        raise ValueError(f"{description}不是合法 UTF-8：{path}") from error
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        payload = strict_json_loads(
            line,
            description=description,
            path=path,
            line_number=line_number,
        )
        if not isinstance(payload, dict):
            raise ValueError(
                f"{description}第 {line_number} 行必须是 JSON 对象：{path}"
            )
        records.append(payload)
    return records


def normalize_match_text(value: Any) -> str:
    """归一化空白、NBSP、软连字符和各类破折号，供短引核验使用。"""
    return " ".join(str(value).translate(_DASH_TRANSLATION).split())


def text_sha256(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def validate_question_text_fields(
    question: Mapping[str, Any], description: str = "题目"
) -> str:
    """校验题干与独立查询均非空且完全一致。"""
    question_text = question.get("question")
    standalone_query = question.get("standalone_query")
    if not isinstance(question_text, str) or not question_text.strip():
        raise ValueError(f"{description}缺少非空 question")
    if not isinstance(standalone_query, str) or not standalone_query.strip():
        raise ValueError(f"{description}缺少非空 standalone_query")
    if question_text != standalone_query:
        raise ValueError(f"{description}的 question 与 standalone_query 必须一致")
    return question_text


def question_snapshot(question: Mapping[str, Any]) -> dict[str, Any]:
    raw = question.get("question_snapshot")
    snapshot = deepcopy(dict(raw)) if isinstance(raw, Mapping) else {}
    question_id = str(question.get("question_id", snapshot.get("id", ""))).strip()
    if not question_id:
        raise ValueError("候选池题目缺少 question_id")
    snapshot["id"] = question_id
    snapshot.setdefault("question", str(question.get("question", "")).strip())
    snapshot.setdefault("facets", deepcopy(question.get("facets", {})))
    snapshot.setdefault("version", int(question.get("question_version", 1)))
    if not isinstance(snapshot.get("facets"), Mapping) or not snapshot["facets"]:
        raise ValueError(f"{question_id} 缺少要点定义")
    if not str(snapshot.get("question", "")).strip():
        raise ValueError(f"{question_id} 缺少题目正文")
    if "standalone_query" in snapshot:
        validate_question_text_fields(
            snapshot, f"候选池题目快照 {question_id}"
        )
    for field in ("question", "standalone_query"):
        if field in snapshot and field in question:
            if str(snapshot[field]) != str(question[field]):
                raise ValueError(
                    f"{question_id} 的题目快照 {field} 与候选池题目不一致"
                )
    return snapshot


def question_identity_sha256(
    question_id: str, snapshot: Mapping[str, Any]
) -> str:
    return canonical_sha256({"id": question_id, "snapshot": snapshot})


def pair_source_metadata(pair: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "paper_id": str(pair.get("paper_id", "")),
        "title": str(pair.get("title", "")),
        "section": str(pair.get("section", "")),
        "section_heading_line": pair.get("section_heading_line"),
        "line_start": pair.get("line_start"),
        "line_end": pair.get("line_end"),
        "char_start": pair.get("char_start"),
        "char_end": pair.get("char_end"),
        "source_path": str(pair.get("source_path", "")),
    }


def pair_identity_sha256(
    pair: Mapping[str, Any], *, text_sha: str | None = None
) -> str:
    digest = str(text_sha if text_sha is not None else pair.get("text_sha256", "")).strip()
    if not digest:
        raise ValueError("题块缺少 text_sha256，无法计算身份摘要")
    metadata = pair_source_metadata(pair)
    metadata["text_sha256"] = digest
    return canonical_sha256(metadata)


def _quote_list_items(
    decision: Mapping[str, Any],
) -> list[tuple[str | None, str]]:
    items: list[tuple[str | None, str]] = []
    facet_quotes = decision.get("facet_quotes")
    if facet_quotes is not None:
        if not isinstance(facet_quotes, Mapping):
            raise ValueError("facet_quotes 必须是对象")
        for facet, value in facet_quotes.items():
            facet_id = str(facet).strip()
            if not facet_id:
                raise ValueError("facet_quotes 的要点 ID 不能为空")
            if isinstance(value, str):
                values = [value]
            elif isinstance(value, list) and all(
                isinstance(item, str) for item in value
            ):
                values = value
            else:
                raise ValueError(
                    "facet_quotes 的要点值必须是字符串或字符串数组"
                )
            for item in values:
                if not item.strip():
                    raise ValueError("短引必须是非空字符串")
                items.append((facet_id, item.strip()))

    if "quotes" in decision and decision.get("quotes") is not None:
        raw_quotes = decision.get("quotes")
        if not isinstance(raw_quotes, list):
            raise ValueError("quotes 必须是数组")
        for item in raw_quotes:
            if isinstance(item, str):
                if not item.strip():
                    raise ValueError("短引必须是非空字符串")
                items.append((None, item.strip()))
            elif isinstance(item, Mapping):
                raw_facet = item.get("facet")
                if raw_facet is not None and not isinstance(raw_facet, str):
                    raise ValueError("短引 facet 必须是字符串或 null")
                facet_id = raw_facet.strip() if isinstance(raw_facet, str) else None
                if raw_facet is not None and not facet_id:
                    raise ValueError("短引 facet 不能为空字符串")
                raw_quote = item.get("quote")
                if not isinstance(raw_quote, str) or not raw_quote.strip():
                    raise ValueError("短引条目缺少非空 quote 字符串")
                items.append((facet_id, raw_quote.strip()))
            else:
                raise ValueError("quotes 条目必须是字符串或对象")
    return items


def normalize_quotes(
    decision: Mapping[str, Any],
    *,
    text: str,
    supported_facets: Sequence[str] = (),
    all_facets: set[str] | None = None,
    strict_supported: bool = True,
) -> list[dict[str, Any]]:
    """严格校验短引类型、可见性、最短长度与支持要点覆盖。"""
    allowed_facets = set(all_facets or ())
    raw_items = _quote_list_items(decision)
    quotes: list[dict[str, Any]] = []
    for facet_id, quote_text in raw_items:
        if facet_id is not None and allowed_facets and facet_id not in allowed_facets:
            raise ValueError(f"引用包含未知要点：{facet_id}")
        quotes.append({"facet": facet_id, "quote": quote_text})

    supported = [str(facet) for facet in supported_facets]
    if len(supported) == 1 and all(quote["facet"] is None for quote in quotes):
        for quote in quotes:
            quote["facet"] = supported[0]

    normalized_text = normalize_match_text(text)
    deduplicated: list[dict[str, Any]] = []
    seen: set[tuple[str | None, str]] = set()
    for quote in quotes:
        quote_text = str(quote["quote"]).strip()
        key = (quote["facet"], quote_text)
        if key in seen:
            continue
        seen.add(key)
        normalized_quote = normalize_match_text(quote_text)
        if len(normalized_quote) < 4:
            raise ValueError(f"短引过短，无法核验：{quote_text}")
        if normalized_quote not in normalized_text:
            raise ValueError(f"短引在块内不可见：{quote_text}")
        deduplicated.append({"facet": quote["facet"], "quote": quote_text})

    if strict_supported and supported:
        covered = {
            quote["facet"]
            for quote in deduplicated
            if quote["facet"] in supported
        }
        if not deduplicated:
            raise ValueError("支持项必须提供可核验短引")
        missing = set(supported) - covered
        if missing:
            raise ValueError(f"支持项缺少可核验短引：{sorted(missing)}")
    return deduplicated


def normalized_text_list(value: Any, label: str) -> list[str]:
    if not isinstance(value, list) or any(
        not isinstance(item, str) for item in value
    ):
        raise ValueError(f"{label}必须是字符串列表")
    return sorted(set(item.strip() for item in value if item.strip()))


def deep_copy_json_value(value: Any) -> Any:
    return deepcopy(value)
