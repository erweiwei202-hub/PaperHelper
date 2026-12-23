"""论文 Agent 的上下文预算、证据生命周期与结构化记忆。

本模块不调用模型，也不执行检索。它只处理已经取得、待注入上下文的数据，
并明确区分三件事：

* 会话外部保存的完整证据；
* 这次模型请求实际可见的消息与正文；
* 当前请求中允许模型引用并接受来源核验的块 ID。

因此，旧证据目录或结构化记忆即使包含某个块的 ID，也不能单独获得引用资格。
只有原文随最终消息重新提供给模型后，该块才可引用。
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


EVIDENCE_MESSAGE_PREFIX = "<paper_evidence>\n"
MEMORY_MESSAGE_PREFIX = "<paper_agent_memory>\n"
DIRECTORY_MESSAGE_PREFIX = "<paper_evidence_directory>\n"

POLICY_A = "a"
POLICY_B = "b"
POLICY_N = "n"
_VALID_POLICIES = {POLICY_A, POLICY_B, POLICY_N}
_VALID_MEMORY_KINDS = {
    "constraint",
    "correction",
    "object",
    "unresolved",
}
_EVIDENCE_PUBLIC_FIELDS = (
    "chunk_id",
    "paper_id",
    "title",
    "section",
    "line_start",
    "line_end",
    "text",
    "corpus_version",
    "chunking_version",
    "source_path",
    "rank",
    "score",
    "source_start",
    "source_end",
)
_MESSAGE_OVERHEAD_TOKENS = 4


class ContextInputError(ValueError):
    """调用方提供了不符合上下文契约的数据。"""


class EvidenceConflictError(ContextInputError):
    """同一身份的证据出现不同正文或来源位置。"""


class StaleEvidenceError(ContextInputError):
    """证据所属语料或分块版本与当前会话不一致。"""


class EvidenceLookupError(ContextInputError):
    """旧证据回查失败，或回查结果与目录记录不一致。"""


def _json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def estimate_tokens(text: str) -> int:
    """用保守的字符估算替代尚未冻结的实验分词器。

    英文约每三至四个字节一个 Token，中文通常约一个字一个 Token。按 UTF-8
    字节数除以三并向上取整，在没有实验分词器时不会仅按字符数明显低估中文。
    正式模型实验必须注入模型实际使用的分词计数器。
    """
    if not isinstance(text, str):
        raise ContextInputError("token 计数输入必须是字符串")
    return max(0, math.ceil(len(text.encode("utf-8")) / 3))


def _required_nonempty_string(
    value: Any,
    field_name: str,
    *,
    context: str,
) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContextInputError(f"{context} 缺少有效 {field_name}")
    return value


def _required_positive_int(
    value: Any,
    field_name: str,
    *,
    context: str,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ContextInputError(f"{context} 的 {field_name} 必须是正整数")
    return value


def normalize_evidence(
    item: Mapping[str, Any],
    *,
    corpus_version: str | None = None,
    chunking_version: str | None = None,
) -> dict[str, Any]:
    """校验并规范化一条可回查证据，缺失的版本只在显式提供时补齐。"""
    if not isinstance(item, Mapping):
        raise ContextInputError("证据项必须是对象")
    chunk_id = _required_nonempty_string(
        item.get("chunk_id"), "chunk_id", context="证据"
    )
    paper_id = _required_nonempty_string(
        item.get("paper_id"), "paper_id", context=f"证据 {chunk_id}"
    )
    text = _required_nonempty_string(
        item.get("text"), "text", context=f"证据 {chunk_id}"
    )
    line_start = _required_positive_int(
        item.get("line_start"), "line_start", context=f"证据 {chunk_id}"
    )
    line_end = _required_positive_int(
        item.get("line_end"), "line_end", context=f"证据 {chunk_id}"
    )
    if line_end < line_start:
        raise ContextInputError(f"证据 {chunk_id} 的结束行不能早于开始行")
    resolved_corpus = item.get("corpus_version") or corpus_version
    resolved_chunking = item.get("chunking_version") or chunking_version
    resolved_corpus = _required_nonempty_string(
        resolved_corpus,
        "corpus_version",
        context=f"证据 {chunk_id}",
    )
    resolved_chunking = _required_nonempty_string(
        resolved_chunking,
        "chunking_version",
        context=f"证据 {chunk_id}",
    )
    record: dict[str, Any] = {
        "chunk_id": chunk_id,
        "paper_id": paper_id,
        "title": str(item.get("title", "")),
        "section": str(item.get("section", "")),
        "line_start": line_start,
        "line_end": line_end,
        "text": text,
        "corpus_version": resolved_corpus,
        "chunking_version": resolved_chunking,
    }
    for optional_text in ("source_path",):
        raw = item.get(optional_text)
        if raw is not None:
            if not isinstance(raw, str):
                raise ContextInputError(
                    f"证据 {chunk_id} 的 {optional_text} 必须是字符串"
                )
            record[optional_text] = raw
    for optional_number in ("rank", "score"):
        raw = item.get(optional_number)
        if raw is None:
            continue
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ContextInputError(
                f"证据 {chunk_id} 的 {optional_number} 必须是数字"
            )
        if optional_number == "rank":
            if not isinstance(raw, int) or raw < 1:
                raise ContextInputError(f"证据 {chunk_id} 的 rank 必须是正整数")
            record[optional_number] = raw
        else:
            record[optional_number] = float(raw)
    start = item.get("source_start")
    end = item.get("source_end")
    if (start is None) != (end is None):
        raise ContextInputError(
            f"证据 {chunk_id} 的 source_start 与 source_end 必须同时出现"
        )
    if start is not None:
        if (
            isinstance(start, bool)
            or not isinstance(start, int)
            or isinstance(end, bool)
            or not isinstance(end, int)
            or start < 0
            or end < start
        ):
            raise ContextInputError(f"证据 {chunk_id} 的原文偏移非法")
        if end - start != len(text):
            raise ContextInputError(
                f"证据 {chunk_id} 的原文偏移长度与正文长度不一致"
            )
        record["source_start"] = start
        record["source_end"] = end
    return record


def _evidence_identity(record: Mapping[str, Any]) -> tuple[str, str, str]:
    return (
        str(record["chunk_id"]),
        str(record["corpus_version"]),
        str(record["chunking_version"]),
    )


def _same_source(record_a: Mapping[str, Any], record_b: Mapping[str, Any]) -> bool:
    required_equal = (
        "chunk_id",
        "paper_id",
        "line_start",
        "line_end",
        "text",
        "corpus_version",
        "chunking_version",
    )
    if any(record_a.get(name) != record_b.get(name) for name in required_equal):
        return False
    for optional in ("source_start", "source_end"):
        if optional in record_a and record_a.get(optional) != record_b.get(optional):
            return False
    return True


def deduplicate_evidence(
    records: Sequence[Mapping[str, Any]],
    *,
    corpus_version: str | None = None,
    chunking_version: str | None = None,
) -> list[dict[str, Any]]:
    """按块身份去重，同时保留每次出现所对应的轮次、调用与排名。

    同一块 ID、语料版本和分块版本出现不同正文或位置时直接报错，不能用后一次
    结果静默覆盖旧证据。
    """
    output: dict[tuple[str, str, str], dict[str, Any]] = {}
    occurrences: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for position, raw in enumerate(records, start=1):
        record = normalize_evidence(
            raw,
            corpus_version=corpus_version,
            chunking_version=chunking_version,
        )
        key = _evidence_identity(record)
        existing = output.get(key)
        if existing is not None and not _same_source(existing, record):
            raise EvidenceConflictError(
                f"同一块身份出现冲突正文或位置：{record['chunk_id']}"
            )
        occurrence: dict[str, Any] = {
            "position": position,
            "source_turn": raw.get("source_turn"),
            "tool_call_id": raw.get("tool_call_id"),
            "source_kind": raw.get("source_kind"),
            "rank": record.get("rank"),
        }
        inherited = raw.get("occurrences")
        if isinstance(inherited, Sequence) and not isinstance(
            inherited, (str, bytes, bytearray)
        ):
            for item in inherited:
                if isinstance(item, Mapping):
                    occurrences[key].append(copy.deepcopy(dict(item)))
        occurrences[key].append(occurrence)
        if existing is None:
            public = _public_evidence(record)
            public["occurrences"] = occurrences[key]
            output[key] = public
        else:
            existing["occurrences"] = occurrences[key]
    return list(output.values())


def _public_evidence(record: Mapping[str, Any]) -> dict[str, Any]:
    return {
        name: copy.deepcopy(record[name])
        for name in _EVIDENCE_PUBLIC_FIELDS
        if name in record
    }


def _stable_id(prefix: str, payload: Mapping[str, Any]) -> str:
    digest = hashlib.sha256(_json_text(payload).encode("utf-8")).hexdigest()
    return f"{prefix}-{digest[:24]}"


def merge_overlapping_excerpts(
    records: Sequence[Mapping[str, Any]],
    *,
    corpus_version: str | None = None,
    chunking_version: str | None = None,
) -> list[dict[str, Any]]:
    """合并真正重叠的原文摘录，并保留每个原始块到合并区间的位置映射。

    只有同一论文、同一语料和分块版本、存在字符偏移、区间重叠，且重叠处字符
    完全一致时才合并。相邻但不重叠、没有偏移或版本不同的记录保持分开。
    """
    deduplicated = deduplicate_evidence(
        records,
        corpus_version=corpus_version,
        chunking_version=chunking_version,
    )
    mergeable: list[dict[str, Any]] = []
    separate: list[dict[str, Any]] = []
    for raw in deduplicated:
        if "source_start" not in raw:
            separate.append(_span_for_single(raw))
        else:
            mergeable.append(raw)
    mergeable.sort(
        key=lambda item: (
            item["paper_id"],
            item["corpus_version"],
            item["chunking_version"],
            item["source_start"],
            item["chunk_id"],
        )
    )
    merged: list[dict[str, Any]] = []
    groups: list[list[dict[str, Any]]] = []
    current_group: list[dict[str, Any]] = []
    current_key: tuple[str, str, str] | None = None
    current_start = 0
    current_end = 0
    group_text = ""
    for record in mergeable:
        key = (
            record["paper_id"],
            record["corpus_version"],
            record["chunking_version"],
        )
        start = int(record["source_start"])
        end = int(record["source_end"])
        if not current_group:
            current_group = [record]
            current_key = key
            current_start = start
            current_end = end
            group_text = str(record["text"])
            continue
        if key == current_key and start < current_end:
            overlap_start = max(start, current_start)
            overlap_end = min(end, current_end)
            current_offset = overlap_start - current_start
            incoming_offset = overlap_start - start
            overlap_length = overlap_end - overlap_start
            left = group_text[current_offset : current_offset + overlap_length]
            right = str(record["text"])[
                incoming_offset : incoming_offset + overlap_length
            ]
            if left != right:
                raise EvidenceConflictError(
                    f"重叠原文不一致，不能合并：{record['chunk_id']}"
                )
            if end > current_end:
                extension = str(record["text"])[
                    current_end - start :
                ]
                group_text += extension
                current_end = end
            current_group.append(record)
            continue
        groups.append(current_group)
        current_group = [record]
        current_key = key
        current_start = start
        current_end = end
        group_text = str(record["text"])
    if current_group:
        groups.append(current_group)
    for group in groups:
        merged.append(_span_for_group(group))
    merged.extend(separate)
    merged.sort(
        key=lambda item: (
            item["paper_id"],
            item.get("source_start", -1),
            tuple(item["chunk_ids"]),
        )
    )
    return merged


def _span_for_single(record: Mapping[str, Any]) -> dict[str, Any]:
    return _span_for_group([dict(record)])


def _span_for_group(group: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    first = group[0]
    texts = [str(item["text"]) for item in group]
    if len(group) == 1:
        merged_text = texts[0]
    else:
        starts = [int(item["source_start"]) for item in group]
        base = min(starts)
        ends = [int(item["source_end"]) for item in group]
        limit = max(ends)
        characters: list[str | None] = [None] * (limit - base)
        for item in group:
            start = int(item["source_start"]) - base
            for offset, character in enumerate(str(item["text"])):
                position = start + offset
                if characters[position] is not None and characters[position] != character:
                    raise EvidenceConflictError(
                        f"重叠原文不一致：{item['chunk_id']}"
                    )
                characters[position] = character
        if any(character is None for character in characters):
            raise EvidenceConflictError("合并区间出现无法核验的空洞")
        merged_text = "".join(str(character) for character in characters)
    mappings = [
        {
            "chunk_id": item["chunk_id"],
            "source_start": item.get("source_start"),
            "source_end": item.get("source_end"),
            "line_start": item["line_start"],
            "line_end": item["line_end"],
            "rank": item.get("rank"),
            "occurrences": copy.deepcopy(item.get("occurrences", [])),
        }
        for item in group
    ]
    payload = {
        "paper_id": first["paper_id"],
        "line_start": min(int(item["line_start"]) for item in group),
        "line_end": max(int(item["line_end"]) for item in group),
        "text": merged_text,
        "corpus_version": first["corpus_version"],
        "chunking_version": first["chunking_version"],
        "chunk_ids": [str(item["chunk_id"]) for item in group],
        "mappings": mappings,
    }
    if all("source_start" in item and "source_end" in item for item in group):
        payload["source_start"] = min(int(item["source_start"]) for item in group)
        payload["source_end"] = max(int(item["source_end"]) for item in group)
    payload["span_id"] = _stable_id("span", payload)
    return payload


@dataclass
class EvidenceLedger:
    """保存单个会话隐藏的完整证据，并生成不含正文的目录。"""

    corpus_version: str
    chunking_version: str
    _records: dict[str, dict[str, Any]] = field(default_factory=dict, init=False)
    _invalid: dict[str, str] = field(default_factory=dict, init=False)
    _archived: list[dict[str, Any]] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self.corpus_version = _required_nonempty_string(
            self.corpus_version, "corpus_version", context="证据账本"
        )
        self.chunking_version = _required_nonempty_string(
            self.chunking_version, "chunking_version", context="证据账本"
        )

    def _check_current_versions(self, record: Mapping[str, Any]) -> None:
        if (
            record["corpus_version"] != self.corpus_version
            or record["chunking_version"] != self.chunking_version
        ):
            raise StaleEvidenceError(
                f"证据版本与当前会话不一致：{record['chunk_id']}"
            )

    def add(
        self,
        evidence: Mapping[str, Any],
        *,
        source_turn: str,
        tool_call_id: str | None = None,
        source_kind: str = "search",
    ) -> dict[str, Any]:
        """登记一次实际取得的证据；重复块只追加出现记录，不覆盖原文。"""
        source_turn = _required_nonempty_string(
            source_turn, "source_turn", context="证据登记"
        )
        record = normalize_evidence(
            evidence,
            corpus_version=self.corpus_version,
            chunking_version=self.chunking_version,
        )
        self._check_current_versions(record)
        chunk_id = record["chunk_id"]
        occurrence = {
            "source_turn": source_turn,
            "tool_call_id": tool_call_id,
            "source_kind": source_kind,
            "rank": record.get("rank"),
        }
        existing = self._records.get(chunk_id)
        if existing is not None:
            if not _same_source(existing, record):
                self._invalid[chunk_id] = "evidence_conflict"
                raise EvidenceConflictError(
                    f"证据 {chunk_id} 在同一版本下出现冲突正文或位置"
                )
            existing.setdefault("occurrences", []).append(occurrence)
            return _public_evidence(existing)
        stored = record
        stored["occurrences"] = [occurrence]
        self._records[chunk_id] = stored
        self._invalid.pop(chunk_id, None)
        return _public_evidence(stored)

    def invalidate_stale(
        self,
        corpus_version: str,
        chunking_version: str,
    ) -> list[str]:
        """语料或分块版本变化后归档旧记录，随后只接收新版本证据。"""
        corpus_version = _required_nonempty_string(
            corpus_version, "corpus_version", context="版本更新"
        )
        chunking_version = _required_nonempty_string(
            chunking_version, "chunking_version", context="版本更新"
        )
        if (
            corpus_version == self.corpus_version
            and chunking_version == self.chunking_version
        ):
            return []
        changed: list[str] = []
        for chunk_id, record in self._records.items():
            archived = copy.deepcopy(record)
            archived["valid"] = False
            archived["invalid_reason"] = "stale_version"
            self._archived.append(archived)
            changed.append(chunk_id)
        self._records.clear()
        self._invalid.clear()
        self.corpus_version = corpus_version
        self.chunking_version = chunking_version
        return changed

    def is_valid(self, chunk_id: str) -> bool:
        return chunk_id in self._records and chunk_id not in self._invalid

    def invalidate(self, chunk_id: str, reason: str) -> None:
        if chunk_id not in self._records:
            raise EvidenceLookupError(f"未知证据块：{chunk_id}")
        if not reason.strip():
            raise ContextInputError("失活原因不能为空")
        self._invalid[chunk_id] = reason

    def directory(self) -> list[dict[str, Any]]:
        """返回窗口外可回查的目录，不包含任何论文正文或摘录。"""
        entries: list[dict[str, Any]] = []
        for chunk_id, record in self._records.items():
            if chunk_id in self._invalid:
                continue
            occurrences = record.get("occurrences", [])
            entries.append(
                {
                    "chunk_id": chunk_id,
                    "paper_id": record["paper_id"],
                    "title": record.get("title", ""),
                    "section": record.get("section", ""),
                    "line_start": record["line_start"],
                    "line_end": record["line_end"],
                    "corpus_version": record["corpus_version"],
                    "chunking_version": record["chunking_version"],
                    "source_turn": (
                        occurrences[-1].get("source_turn")
                        if occurrences
                        else None
                    ),
                }
            )
        entries.sort(
            key=lambda item: (
                item["paper_id"],
                item["line_start"],
                item["chunk_id"],
            )
        )
        return entries

    def snapshot(self, *, include_text: bool = True) -> list[dict[str, Any]]:
        """导出外部追踪快照；``include_text=False`` 时只返回目录元数据。"""
        if not include_text:
            return self.directory()
        output: list[dict[str, Any]] = copy.deepcopy(self._archived)
        for chunk_id, record in self._records.items():
            item = _public_evidence(record)
            item["occurrences"] = copy.deepcopy(record.get("occurrences", []))
            item["valid"] = chunk_id not in self._invalid
            if chunk_id in self._invalid:
                item["invalid_reason"] = self._invalid[chunk_id]
            output.append(item)
        return output

    def lookup_for_model(
        self,
        chunk_id: str,
        loader: Callable[[str], Mapping[str, Any]],
    ) -> dict[str, Any]:
        """按目录回查正文；只有位置与正文完全一致才重新获得可引用记录。"""
        if chunk_id not in self._records:
            raise EvidenceLookupError(f"目录中没有证据块：{chunk_id}")
        if chunk_id in self._invalid:
            raise EvidenceLookupError(
                f"证据块已失效：{chunk_id}（{self._invalid[chunk_id]}）"
            )
        try:
            loaded = loader(chunk_id)
        except Exception as error:
            self._invalid[chunk_id] = "lookup_failed"
            raise EvidenceLookupError(f"证据回查失败：{chunk_id}") from error
        if not isinstance(loaded, Mapping):
            self._invalid[chunk_id] = "lookup_invalid"
            raise EvidenceLookupError(f"证据回查返回非对象：{chunk_id}")
        try:
            candidate = normalize_evidence(
                loaded,
                corpus_version=self.corpus_version,
                chunking_version=self.chunking_version,
            )
        except ContextInputError as error:
            self._invalid[chunk_id] = "lookup_invalid"
            raise EvidenceLookupError(f"证据回查结果不完整：{chunk_id}") from error
        original = self._records[chunk_id]
        if not _same_source(original, candidate):
            self._invalid[chunk_id] = "lookup_mismatch"
            raise EvidenceLookupError(f"证据回查结果与目录原文不一致：{chunk_id}")
        original.setdefault("occurrences", []).append(
            {
                "source_turn": None,
                "tool_call_id": None,
                "source_kind": "retrieve",
                "rank": original.get("rank"),
            }
        )
        return _public_evidence(original)

    def can_cite(self, chunk_id: str, request: "ContextResult") -> bool:
        return self.is_valid(chunk_id) and chunk_id in request.visible_evidence_ids


def make_evidence_message(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """生成由 Harness 注入、可供模型核对原文的系统消息。"""
    normalized = [
        _public_evidence(normalize_evidence(item)) for item in records
    ]
    payload = {"kind": "paper_evidence", "evidence": normalized}
    return {
        "role": "system",
        "content": EVIDENCE_MESSAGE_PREFIX + _json_text(payload),
    }


def make_directory_message(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """生成不含正文的证据目录消息。"""
    safe_entries = copy.deepcopy([dict(entry) for entry in entries])
    for entry in safe_entries:
        for forbidden in ("text", "excerpt", "content"):
            entry.pop(forbidden, None)
    return {
        "role": "system",
        "content": DIRECTORY_MESSAGE_PREFIX
        + _json_text({"kind": "paper_evidence_directory", "entries": safe_entries}),
    }


def update_memory(
    entries: Sequence[Mapping[str, Any]],
    *,
    key: str,
    kind: str,
    value: Any,
    source_turn: str,
    source_message: str,
    evidence_ids: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """新增或更正一项结构化记忆，并保留被替代版本和原始用户表述。

    本函数不做语义归纳。可能改变含义的比较指标、对象或条件由上层提供明确的
    新值；无法确定时保存完整原句并使用 ``kind='unresolved'``。
    """
    key = _required_nonempty_string(key, "key", context="结构化记忆")
    if kind not in _VALID_MEMORY_KINDS:
        raise ContextInputError(f"未知结构化记忆类型：{kind}")
    source_turn = _required_nonempty_string(
        source_turn, "source_turn", context="结构化记忆"
    )
    source_message = _required_nonempty_string(
        source_message, "source_message", context="结构化记忆"
    )
    try:
        _json_text(value)
    except (TypeError, ValueError) as error:
        raise ContextInputError("结构化记忆值必须可序列化为 JSON") from error
    evidence_list = [
        _required_nonempty_string(item, "evidence_id", context="结构化记忆")
        for item in evidence_ids
    ]
    payload = {
        "key": key,
        "kind": kind,
        "value": value,
        "source_turn": source_turn,
        "source_message": source_message,
        "evidence_ids": evidence_list,
    }
    entry_id = _stable_id("memory", payload)
    existing = [copy.deepcopy(dict(item)) for item in entries]
    if any(item.get("id") == entry_id for item in existing):
        return existing
    predecessors: list[str] = []
    for item in existing:
        if item.get("key") == key and item.get("status", "active") == "active":
            previous_id = str(item.get("id", ""))
            if previous_id:
                predecessors.append(previous_id)
            item["status"] = "superseded"
            item["superseded_by"] = entry_id
    new_entry = {
        "id": entry_id,
        **copy.deepcopy(payload),
        "status": "active",
        "supersedes": predecessors,
    }
    existing.append(new_entry)
    return existing


def revoke_memory(
    entries: Sequence[Mapping[str, Any]],
    *,
    keys: Iterable[str],
    source_turn: str,
    source_message: str,
) -> list[dict[str, Any]]:
    """撤销指定条件，保留被撤销版本及其原始来源。"""
    revoked_keys = {
        _required_nonempty_string(
            key, "key", context="撤销结构化记忆"
        )
        for key in keys
    }
    source_turn = _required_nonempty_string(
        source_turn, "source_turn", context="撤销结构化记忆"
    )
    source_message = _required_nonempty_string(
        source_message,
        "source_message",
        context="撤销结构化记忆",
    )
    existing = [copy.deepcopy(dict(item)) for item in entries]
    for item in existing:
        if (
            item.get("key") in revoked_keys
            and item.get("status", "active") == "active"
        ):
            item["status"] = "revoked"
            item["revoked_by_source_turn"] = source_turn
    for key in sorted(revoked_keys):
        payload = {
            "key": key,
            "value": None,
            "source_turn": source_turn,
            "source_message": source_message,
        }
        existing.append(
            {
                "id": _stable_id("memory-revoked", payload),
                **payload,
                "kind": "constraint",
                "status": "revoked",
                "reason": "explicit_user_revocation",
            }
        )
    return existing


def active_memory(entries: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        copy.deepcopy(dict(entry))
        for entry in entries
        if entry.get("status", "active") == "active"
    ]


def make_memory_message(entry: Mapping[str, Any]) -> dict[str, Any]:
    safe_entry = copy.deepcopy(dict(entry))
    return {
        "role": "system",
        "content": MEMORY_MESSAGE_PREFIX
        + _json_text({"kind": "paper_agent_memory", "entry": safe_entry}),
    }


@dataclass(frozen=True)
class ContextResult:
    """一次模型请求的最终可见上下文及审计计数。"""

    messages: tuple[dict[str, Any], ...]
    policy: str
    input_budget_tokens: int
    output_reserve_tokens: int
    usable_input_tokens: int
    input_tokens: int
    message_tokens: int
    tool_schema_tokens: int
    within_budget: bool
    budget_exceeded: bool
    triggered: bool
    trim_reasons: tuple[str, ...]
    pruned_tool_call_ids: tuple[str, ...]
    removed_group_count: int
    omitted_directory_ids: tuple[str, ...]
    omitted_memory_ids: tuple[str, ...]
    visible_evidence_ids: tuple[str, ...]
    counter_name: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "policy": self.policy,
            "messages": [copy.deepcopy(item) for item in self.messages],
            "input_budget_tokens": self.input_budget_tokens,
            "output_reserve_tokens": self.output_reserve_tokens,
            "usable_input_tokens": self.usable_input_tokens,
            "input_tokens": self.input_tokens,
            "breakdown": {
                "messages": self.message_tokens,
                "tool_schemas": self.tool_schema_tokens,
            },
            "within_budget": self.within_budget,
            "budget_exceeded": self.budget_exceeded,
            "triggered": self.triggered,
            "trim_reasons": list(self.trim_reasons),
            "pruned_tool_call_ids": list(self.pruned_tool_call_ids),
            "removed_group_count": self.removed_group_count,
            "omitted_directory_ids": list(self.omitted_directory_ids),
            "omitted_memory_ids": list(self.omitted_memory_ids),
            "visible_evidence_ids": list(self.visible_evidence_ids),
            "counter_name": self.counter_name,
        }


def _api_message(message: Mapping[str, Any]) -> dict[str, Any]:
    role = message.get("role")
    if role not in {"system", "user", "assistant", "tool"}:
        raise ContextInputError(f"消息角色非法：{role}")
    content = message.get("content", "")
    if not isinstance(content, (str, list)):
        raise ContextInputError("消息 content 必须是字符串或内容块数组")
    result: dict[str, Any] = {"role": role, "content": copy.deepcopy(content)}
    if role == "tool":
        result["tool_call_id"] = message.get("tool_call_id")
        if message.get("name") is not None:
            result["name"] = message.get("name")
    if role == "assistant" and message.get("tool_calls") is not None:
        if not isinstance(message["tool_calls"], list):
            raise ContextInputError("assistant.tool_calls 必须是数组")
        result["tool_calls"] = copy.deepcopy(message["tool_calls"])
    return result


def _tool_call_ids(message: Mapping[str, Any]) -> list[str]:
    if message.get("role") != "assistant":
        return []
    calls = message.get("tool_calls")
    if not isinstance(calls, list):
        return []
    identifiers: list[str] = []
    for call in calls:
        if not isinstance(call, Mapping):
            continue
        raw_id = call.get("id")
        if isinstance(raw_id, str) and raw_id.strip():
            identifiers.append(raw_id)
    return identifiers


def _is_injected_message(message: Mapping[str, Any]) -> bool:
    content = message.get("content")
    return (
        message.get("role") == "system"
        and isinstance(content, str)
        and content.startswith(
            (
                EVIDENCE_MESSAGE_PREFIX,
                DIRECTORY_MESSAGE_PREFIX,
                MEMORY_MESSAGE_PREFIX,
            )
        )
    )


def _message_token_cost(
    message: Mapping[str, Any],
    token_counter: Callable[[str], int],
) -> int:
    return token_counter(_json_text(message)) + _MESSAGE_OVERHEAD_TOKENS


def _measure_messages(
    messages: Sequence[Mapping[str, Any]],
    token_counter: Callable[[str], int],
) -> int:
    return sum(_message_token_cost(item, token_counter) for item in messages)


def _split_message_groups(
    messages: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[list[dict[str, Any]]]]:
    persistent: list[dict[str, Any]] = []
    groups: list[list[dict[str, Any]]] = []
    seen_user = False
    for raw in messages:
        message = _api_message(raw)
        if not seen_user and message["role"] == "system":
            persistent.append(message)
            continue
        if message["role"] == "user":
            seen_user = True
            groups.append([message])
            continue
        if not seen_user:
            raise ContextInputError("首个用户消息之前只允许 system 指令")
        groups[-1].append(message)
    if not groups:
        raise ContextInputError("上下文至少需要一个用户消息")
    return persistent, groups


def _stub_tool_results(
    group: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str], bool]:
    output: list[dict[str, Any]] = []
    pruned: list[str] = []
    changed = False
    for message in group:
        if _is_injected_message(message):
            changed = True
            continue
        if message.get("role") == "tool":
            call_id = message.get("tool_call_id")
            if isinstance(call_id, str):
                pruned.append(call_id)
            placeholder = {
                "role": "tool",
                "tool_call_id": call_id,
                "content": (
                    "[旧工具结果已裁剪；原文不再可见。"
                    f"tool_call_id={call_id!r}；需要时重新检索或回查。]"
                ),
            }
            if message.get("name") is not None:
                placeholder["name"] = message["name"]
            output.append(placeholder)
            changed = True
            continue
        output.append(message)
    return output, pruned, changed


def _walk_evidence_objects(value: Any) -> Iterable[Mapping[str, Any]]:
    if isinstance(value, Mapping):
        if "chunk_id" in value and "text" in value:
            yield value
        else:
            for nested in value.values():
                yield from _walk_evidence_objects(nested)
    elif isinstance(value, list):
        for nested in value:
            yield from _walk_evidence_objects(nested)


def _deduplicate_visible_evidence(
    messages: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """在实际渲染消息中保留同版本块的第一份正文。"""
    seen: dict[tuple[str, str, str], str] = {}
    rendered: list[dict[str, Any]] = []
    for position, message in enumerate(messages, start=1):
        item = copy.deepcopy(dict(message))
        role = item.get("role")
        content = item.get("content")
        if not isinstance(content, str):
            rendered.append(item)
            continue
        prefix = ""
        if role == "system" and content.startswith(EVIDENCE_MESSAGE_PREFIX):
            prefix = EVIDENCE_MESSAGE_PREFIX
        elif role != "tool":
            rendered.append(item)
            continue
        try:
            payload = json.loads(content[len(prefix) :])
        except json.JSONDecodeError:
            rendered.append(item)
            continue
        source = (
            f"tool:{item.get('tool_call_id')}"
            if role == "tool"
            else f"message:{position}"
        )

        def visit(value: Any) -> tuple[Any, bool]:
            if isinstance(value, Mapping):
                if (
                    isinstance(value.get("chunk_id"), str)
                    and isinstance(value.get("text"), str)
                ):
                    key = (
                        str(value["chunk_id"]),
                        str(value.get("corpus_version", "")),
                        str(value.get("chunking_version", "")),
                    )
                    if key in seen:
                        duplicate = dict(value)
                        duplicate.pop("text", None)
                        duplicate["body_omitted"] = "duplicate"
                        duplicate["body_seen_in"] = seen[key]
                        return duplicate, True
                    seen[key] = source
                changed = False
                output: dict[str, Any] = {}
                for key, child in value.items():
                    rendered_child, child_changed = visit(child)
                    output[key] = rendered_child
                    changed = changed or child_changed
                return output, changed
            if isinstance(value, list):
                changed = False
                output_list: list[Any] = []
                for child in value:
                    rendered_child, child_changed = visit(child)
                    output_list.append(rendered_child)
                    changed = changed or child_changed
                return output_list, changed
            return copy.deepcopy(value), False

        deduplicated, changed = visit(payload)
        if changed:
            item["content"] = prefix + _json_text(deduplicated)
        rendered.append(item)
    return rendered


def _visible_evidence_ids(
    messages: Sequence[Mapping[str, Any]],
    ledger: EvidenceLedger,
) -> tuple[str, ...]:
    visible: set[str] = set()
    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if not isinstance(content, str):
            continue
        payloads: list[Any] = []
        if role == "system" and content.startswith(EVIDENCE_MESSAGE_PREFIX):
            try:
                payloads.append(json.loads(content[len(EVIDENCE_MESSAGE_PREFIX) :]))
            except json.JSONDecodeError:
                continue
        elif role == "tool":
            try:
                payloads.append(json.loads(content))
            except json.JSONDecodeError:
                continue
        else:
            continue
        for payload in payloads:
            for candidate in _walk_evidence_objects(payload):
                try:
                    record = normalize_evidence(
                        candidate,
                        corpus_version=ledger.corpus_version,
                        chunking_version=ledger.chunking_version,
                    )
                except ContextInputError:
                    continue
                chunk_id = record["chunk_id"]
                if not ledger.is_valid(chunk_id):
                    continue
                expected = ledger._records.get(chunk_id)
                if expected is not None and _same_source(expected, record):
                    visible.add(chunk_id)
    return tuple(sorted(visible))


def _tool_schema_tokens(
    schemas: Any,
    token_counter: Callable[[str], int],
) -> int:
    if schemas is None or schemas == ():
        return 0
    return token_counter(_json_text(schemas))


def build_context(
    messages: Sequence[Mapping[str, Any]],
    *,
    policy: str = POLICY_B,
    input_budget_tokens: int,
    output_reserve_tokens: int = 512,
    recent_turns: int = 1,
    evidence_ledger: EvidenceLedger | None = None,
    memory_entries: Sequence[Mapping[str, Any]] = (),
    tool_schemas: Any = (),
    token_counter: Callable[[str], int] | None = None,
) -> ContextResult:
    """按预算构造下一次模型请求，并审计实际可见、移出与保留的块。

    ``input_budget_tokens`` 是输入与输出共用的模型窗口档位；
    ``output_reserve_tokens`` 从该档位中为输出预留。硬上限以内先裁剪窗口外
    的旧工具正文，再按完整用户轮次从旧到新移出历史。当前用户组及其工具调用
    永不裁剪；它若仍超限，返回 ``budget_exceeded=True`` 而不伪造共同历史。
    """
    if policy not in _VALID_POLICIES:
        raise ContextInputError(f"未知上下文策略：{policy}")
    if (
        isinstance(input_budget_tokens, bool)
        or not isinstance(input_budget_tokens, int)
        or input_budget_tokens < 1
    ):
        raise ContextInputError("input_budget_tokens 必须是正整数")
    if (
        isinstance(output_reserve_tokens, bool)
        or not isinstance(output_reserve_tokens, int)
        or output_reserve_tokens < 0
    ):
        raise ContextInputError("output_reserve_tokens 必须是非负整数")
    if (
        isinstance(recent_turns, bool)
        or not isinstance(recent_turns, int)
        or recent_turns < 0
    ):
        raise ContextInputError("recent_turns 必须是非负整数")
    usable_input = input_budget_tokens - output_reserve_tokens
    if usable_input < 1:
        raise ContextInputError("为输出预留后没有可用输入预算")
    if token_counter is None:
        counter = estimate_tokens
        counter_name = "utf8_bytes_div_3"
    else:
        counter = token_counter
        counter_name = getattr(token_counter, "__name__", "custom")
    if any(
        not isinstance(item, Mapping) for item in messages
    ):
        raise ContextInputError("messages 的每一项都必须是对象")
    persistent, groups = _split_message_groups(messages)
    schema_tokens = _tool_schema_tokens(tool_schemas, counter)
    reasons: list[str] = []
    pruned_ids: list[str] = []
    removed_groups = 0
    triggered = False

    def total(current_groups: Sequence[Sequence[Mapping[str, Any]]]) -> int:
        combined: list[Mapping[str, Any]] = [*persistent]
        for group in current_groups:
            combined.extend(group)
        return schema_tokens + _measure_messages(combined, counter)

    current_tokens = total(groups)
    # 先保护最近窗口：窗口外旧工具正文先裁，随后才移出窗口外的完整轮次。
    boundary = max(0, len(groups) - 1 - recent_turns)
    if current_tokens > usable_input and boundary > 0:
        for index in range(boundary):
            stubbed, ids, changed = _stub_tool_results(groups[index])
            if changed:
                groups[index] = stubbed
                pruned_ids.extend(ids)
                triggered = True
        if triggered:
            reasons.append("old_tool_results_pruned")
        current_tokens = total(groups)
    if current_tokens > usable_input and boundary > 0:
        del groups[:boundary]
        removed_groups += boundary
        triggered = True
        reasons.append("complete_old_turns_removed")
        current_tokens = total(groups)
    # 若最近窗口本身仍放不下，从最旧的近期轮次开始裁正文，再移出完整轮次。
    while current_tokens > usable_input and len(groups) > 1:
        stubbed, ids, changed = _stub_tool_results(groups[0])
        if changed:
            groups[0] = stubbed
            pruned_ids.extend(ids)
            triggered = True
            reasons.append("recent_tool_results_pruned")
            current_tokens = total(groups)
            if current_tokens <= usable_input:
                break
        groups.pop(0)
        removed_groups += 1
        triggered = True
        reasons.append("recent_complete_turns_removed")
        current_tokens = total(groups)

    omitted_directory: list[str] = []
    omitted_memory: list[str] = []
    runtime_messages: list[dict[str, Any]] = []
    if policy in {POLICY_B, POLICY_N} and current_tokens <= usable_input:
        visible_before_b = set(
            _visible_evidence_ids(
                [*persistent, *[item for group in groups for item in group]],
                evidence_ledger,
            )
        ) if evidence_ledger is not None else set()
        # 条件更正直接影响后续回答，优先于只帮助定位的目录。
        for entry in reversed(active_memory(memory_entries)):
            message = make_memory_message(entry)
            cost = _message_token_cost(message, counter)
            if current_tokens + cost <= usable_input:
                runtime_messages.append(message)
                current_tokens += cost
            else:
                omitted_memory.append(str(entry.get("id", "")))
        if evidence_ledger is not None:
            for entry in evidence_ledger.directory():
                if entry["chunk_id"] in visible_before_b:
                    continue
                message = make_directory_message([entry])
                cost = _message_token_cost(message, counter)
                if current_tokens + cost <= usable_input:
                    runtime_messages.append(message)
                    current_tokens += cost
                else:
                    omitted_directory.append(entry["chunk_id"])
        if omitted_directory or omitted_memory:
            triggered = True
            reasons.append("context_sections_omitted_for_budget")
    final_list = [
        *persistent,
        *runtime_messages,
        *[item for group in groups for item in group],
    ]
    final_list = _deduplicate_visible_evidence(final_list)
    message_tokens = _measure_messages(final_list, counter)
    input_tokens = message_tokens + schema_tokens
    within_budget = input_tokens <= usable_input
    budget_exceeded = not within_budget
    if budget_exceeded:
        reasons.append("required_context_exceeds_budget")
    visible_ids: tuple[str, ...] = ()
    if evidence_ledger is not None:
        visible_ids = _visible_evidence_ids(final_list, evidence_ledger)
    # 相同裁剪原因只记一次并保持发生顺序。
    deduplicated_reasons = tuple(dict.fromkeys(reasons))
    return ContextResult(
        messages=tuple(_api_message(item) for item in final_list),
        policy=policy,
        input_budget_tokens=input_budget_tokens,
        output_reserve_tokens=output_reserve_tokens,
        usable_input_tokens=usable_input,
        input_tokens=input_tokens,
        message_tokens=message_tokens,
        tool_schema_tokens=schema_tokens,
        within_budget=within_budget,
        budget_exceeded=budget_exceeded,
        triggered=triggered,
        trim_reasons=deduplicated_reasons,
        pruned_tool_call_ids=tuple(pruned_ids),
        removed_group_count=removed_groups,
        omitted_directory_ids=tuple(omitted_directory),
        omitted_memory_ids=tuple(omitted_memory),
        visible_evidence_ids=visible_ids,
        counter_name=counter_name,
    )

