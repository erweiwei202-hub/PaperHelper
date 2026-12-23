"""论文 Agent 评测集的契约、冻结与配对统计。

本模块只构建和校验评测结构，不生成已经完成人工复核的题目。模板中的
``pending_review`` 状态是刻意保留的：只有完成复核并明确批准后，记录才能
进入冻结快照。
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1
DEFAULT_EVALUATION_ROOT = Path("data") / "agent-evaluation"
VALID_SPLITS = ("dev", "val")
VALID_REVIEW_STATUSES = ("pending_review", "approved", "rejected")

COLLECTION_ORDER = ("main_qa", "decision", "fault", "long_context")

# 配额来自 docs/Agent评测集设计.md。主问答的分类配额按“轮”计算；
# cross_paper 与 insufficient_evidence 是可与主分类重叠的标签。
COLLECTION_QUOTAS: dict[str, dict[str, Any]] = {
    "main_qa": {
        "total": 120,
        "split": {
            "dev": {
                "total": 60,
                "categories": {
                    "new_retrieval": 21,
                    "followup": 20,
                    "clarify": 7,
                    "capability": 3,
                    "out_of_scope": 9,
                },
                "tags": {"cross_paper": 6, "insufficient_evidence": 3},
                "sessions": 15,
                "rounds_per_session": 4,
            },
            "val": {
                "total": 60,
                "categories": {
                    "new_retrieval": 21,
                    "followup": 20,
                    "clarify": 7,
                    "capability": 3,
                    "out_of_scope": 9,
                },
                "tags": {"cross_paper": 6, "insufficient_evidence": 3},
                "sessions": 15,
                "rounds_per_session": 4,
            },
        },
    },
    "decision": {
        "total": 40,
        "split": {
            "dev": {
                "total": 20,
                "categories": {
                    "tool_choice": 5,
                    "decomposition": 5,
                    "targeted_followup": 5,
                    "stop_or_clarify": 5,
                },
                "tags": {},
            },
            "val": {
                "total": 20,
                "categories": {
                    "tool_choice": 5,
                    "decomposition": 5,
                    "targeted_followup": 5,
                    "stop_or_clarify": 5,
                },
                "tags": {},
            },
        },
    },
    "fault": {
        "total": 36,
        "split": {
            "dev": {
                "total": 18,
                "categories": {
                    "first_empty": 3,
                    "missing_target_paper": 3,
                    "timeout": 3,
                    "duplicate_chunk": 3,
                    "stale_history": 3,
                    "similar_paper": 3,
                },
                "tags": {},
            },
            "val": {
                "total": 18,
                "categories": {
                    "first_empty": 3,
                    "missing_target_paper": 3,
                    "timeout": 3,
                    "duplicate_chunk": 3,
                    "stale_history": 3,
                    "similar_paper": 3,
                },
                "tags": {},
            },
        },
    },
    "long_context": {
        "total": 64,
        "split": {
            "dev": {
                "total": 32,
                "categories": {"long_context": 32},
                "tags": {},
                "sessions": 2,
                "rounds_per_session": 16,
            },
            "val": {
                "total": 32,
                "categories": {"long_context": 32},
                "tags": {},
                "sessions": 2,
                "rounds_per_session": 16,
            },
        },
    },
}

HIDDEN_KEYS = frozenset(
    {
        "expected_actions",
        "required_points",
        "optional_points",
        "forbidden_conclusions",
        "acceptable_paths",
        "evidence",
        "grading_rules",
        "injection",
        "fault_rule",
        "judge_prompt",
    }
)


class AgentEvaluationError(ValueError):
    """评测记录、冻结快照或统计输入不符合契约。"""


def _fail(message: str) -> None:
    raise AgentEvaluationError(message)


def _json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    ).encode("utf-8")


def canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise AgentEvaluationError(f"JSON 对象包含重复键：{key!r}")
        result[key] = value
    return result


def strict_json_loads(text: str) -> Any:
    """解析 JSON，并拒绝重复键。"""
    try:
        return json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise AgentEvaluationError(f"不是合法 JSON：{error}") from error


def read_json(path: Path | str, *, description: str = "JSON 文件") -> Any:
    source = Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except OSError as error:
        raise AgentEvaluationError(f"读取{description}失败：{source}（{error}）") from error
    try:
        return strict_json_loads(text)
    except AgentEvaluationError as error:
        raise AgentEvaluationError(f"{description}无效：{source}（{error}）") from error


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        for attempt in range(1, 6):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.05 * attempt)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise


def _safe_version(version: str) -> str:
    if (
        not isinstance(version, str)
        or not version
        or Path(version).name != version
        or version in {".", ".."}
        or any(character in version for character in ("/", "\\", ":"))
    ):
        _fail(f"评测集版本名无效：{version!r}")
    return version


def _nonempty_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail(f"{label}必须是非空字符串")
    return value.strip()


def _validate_source(record: Mapping[str, Any], record_id: str) -> None:
    provenance = record.get("provenance")
    if not isinstance(provenance, Mapping):
        _fail(f"{record_id} 缺少 provenance 对象")
    derived_from = provenance.get("derived_from")
    if derived_from is None:
        return
    if not isinstance(derived_from, Mapping):
        _fail(f"{record_id} 的 provenance.derived_from 必须是对象")
    for key in ("collection", "split", "source_id"):
        _nonempty_string(
            derived_from.get(key), f"{record_id} 的 derived_from.{key}"
        )


def _hidden_paths(value: Any, prefix: tuple[str, ...] = ()) -> list[str]:
    paths: list[str] = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            path = (*prefix, str(key))
            if key in HIDDEN_KEYS:
                paths.append(".".join(path))
            paths.extend(_hidden_paths(child, path))
    elif isinstance(value, list):
        for position, child in enumerate(value):
            paths.extend(_hidden_paths(child, (*prefix, str(position))))
    return paths


def _validate_record(record: Any) -> dict[str, Any]:
    if not isinstance(record, Mapping):
        _fail("评测单位必须是 JSON 对象")
    item = dict(record)
    if item.get("schema_version") != SCHEMA_VERSION:
        _fail(
            f"评测单位 schema_version 必须为 {SCHEMA_VERSION}：{item.get('id')!r}"
        )
    record_id = _nonempty_string(item.get("id"), "评测单位 id")
    collection = _nonempty_string(item.get("collection"), f"{record_id}.collection")
    if collection not in COLLECTION_QUOTAS:
        _fail(f"{record_id} 的 collection 未定义：{collection!r}")
    split = _nonempty_string(item.get("split"), f"{record_id}.split")
    if split not in VALID_SPLITS:
        _fail(f"{record_id} 的 split 必须是 dev 或 val")
    category = _nonempty_string(item.get("category"), f"{record_id}.category")
    expected_categories = COLLECTION_QUOTAS[collection]["split"][split][
        "categories"
    ]
    if category not in expected_categories:
        _fail(f"{record_id} 的 category 不在 {collection}/{split} 配额内")

    driver = item.get("driver")
    scoring = item.get("scoring")
    if not isinstance(driver, Mapping):
        _fail(f"{record_id}.driver 必须是对象")
    if not isinstance(scoring, Mapping):
        _fail(f"{record_id}.scoring 必须是对象")
    _nonempty_string(driver.get("question"), f"{record_id}.driver.question")
    leaked = _hidden_paths(driver)
    if leaked:
        _fail(f"{record_id}.driver 泄漏评分端字段：{', '.join(leaked)}")

    # 评分字段保持为列表，使空标注也无法伪装成已经完成评审。
    for key in (
        "expected_actions",
        "required_points",
        "forbidden_conclusions",
        "acceptable_paths",
        "evidence",
    ):
        if not isinstance(scoring.get(key), list):
            _fail(f"{record_id}.scoring.{key} 必须是数组")

    # 旧题缺省补充项，读取时保留原始字段以兼容已冻结快照。
    optional = scoring.get("optional_points", [])
    if not isinstance(optional, list):
        _fail(f"{record_id}.scoring.optional_points 必须是数组")
    if optional:
        seen_points = {
            point.strip() for point in scoring["required_points"] if isinstance(point, str)
        }
        for point in optional:
            value = _nonempty_string(point, f"{record_id}.scoring.optional_points")
            if value in seen_points:
                _fail(f"{record_id} 补充要点与已有要点重复：{value}")
            seen_points.add(value)

    tags = item.get("tags")
    if tags is None:
        item["tags"] = []
    elif not isinstance(tags, list) or not all(
        isinstance(tag, str) and tag.strip() for tag in tags
    ):
        _fail(f"{record_id}.tags 必须是非空字符串数组")
    else:
        item["tags"] = sorted(set(tag.strip() for tag in tags))

    _nonempty_string(item.get("status"), f"{record_id}.status")
    _validate_source(item, record_id)

    if collection in {"main_qa", "long_context"}:
        session_id = _nonempty_string(
            item.get("session_id"), f"{record_id}.session_id"
        )
        session_size = item.get("session_size")
        round_number = item.get("round")
        if (
            isinstance(session_size, bool)
            or not isinstance(session_size, int)
            or session_size < 1
        ):
            _fail(f"{record_id}.session_size 必须是正整数")
        if (
            isinstance(round_number, bool)
            or not isinstance(round_number, int)
            or not 1 <= round_number <= session_size
        ):
            _fail(f"{record_id}.round 必须在 1..session_size")
        expected_size = COLLECTION_QUOTAS[collection]["split"][split][
            "rounds_per_session"
        ]
        if session_size != expected_size:
            _fail(
                f"{record_id}.session_size 必须为 {expected_size}"
            )
    elif "session_size" in item or "round" in item:
        _fail(f"{record_id} 不属于连续会话集合，不应设置 session_size/round")

    return copy.deepcopy(item)


def _validate_review(record: Mapping[str, Any]) -> None:
    status = record["status"]
    if status not in VALID_REVIEW_STATUSES:
        _fail(
            f"{record['id']} 的 status 必须是 "
            + "/".join(VALID_REVIEW_STATUSES)
        )
    provenance_status = record.get("provenance", {}).get("review_status")
    if provenance_status is not None and provenance_status != status:
        _fail(
            f"{record['id']} 的 status 与 provenance.review_status 不一致"
        )
    if status == "approved":
        scoring = record["scoring"]
        for key in ("expected_actions", "required_points"):
            if not scoring.get(key):
                _fail(
                    f"{record['id']} 已批准但 scoring.{key} 为空，"
                    "不能把空模板当作人工复核结果"
                )


def validate_records(
    records: Sequence[Mapping[str, Any]],
    *,
    require_complete: bool = False,
    allow_pending: bool = True,
    allowed_collections: Sequence[str] | None = None,
    paper_split: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """校验记录集合；完整模式同时核对 260 个单位的全部配额。"""
    validated = [_validate_record(record) for record in records]
    seen: set[str] = set()
    for item in validated:
        record_id = item["id"]
        if record_id in seen:
            _fail(f"评测单位 id 重复：{record_id}")
        seen.add(record_id)
        _validate_review(item)
        if not allow_pending and item["status"] != "approved":
            _fail(f"冻结要求 approved，但 {record_id} 当前为 {item['status']}")

    by_collection: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in validated:
        by_collection[item["collection"]].append(item)
    if allowed_collections is not None:
        unknown = set(by_collection) - set(allowed_collections)
        if unknown:
            _fail(f"出现未允许的集合：{', '.join(sorted(unknown))}")

    for collection in COLLECTION_ORDER:
        items = by_collection.get(collection, [])
        if require_complete and not items:
            _fail(f"完整评测集缺少集合：{collection}")
        _validate_collection_complete(
            collection,
            items,
            require_complete=require_complete,
        )
    validate_source_inheritance(validated)
    if paper_split is not None:
        validate_paper_split(validated, paper_split=paper_split)
    return {
        "unit_count": len(validated),
        "collection_counts": {
            name: len(by_collection.get(name, [])) for name in COLLECTION_ORDER
        },
        "split_counts": dict(
            sorted(Counter(item["split"] for item in validated).items())
        ),
        "status_counts": dict(
            sorted(Counter(item["status"] for item in validated).items())
        ),
        "complete": _is_complete(by_collection),
    }


def _validate_collection_complete(
    collection: str,
    items: Sequence[Mapping[str, Any]],
    *,
    require_complete: bool,
) -> None:
    by_split: dict[str, list[Mapping[str, Any]]] = {
        split: [item for item in items if item["split"] == split]
        for split in VALID_SPLITS
    }
    for split, split_items in by_split.items():
        quota = COLLECTION_QUOTAS[collection]["split"][split]
        if require_complete and len(split_items) != quota["total"]:
            _fail(
                f"{collection}/{split} 数量应为 {quota['total']}，"
                f"实际为 {len(split_items)}"
            )
        counts = Counter(item["category"] for item in split_items)
        for category, expected in quota["categories"].items():
            if require_complete and counts.get(category, 0) != expected:
                _fail(
                    f"{collection}/{split}/{category} 数量应为 {expected}，"
                    f"实际为 {counts.get(category, 0)}"
                )
        for tag, expected in quota.get("tags", {}).items():
            actual = sum(tag in item.get("tags", []) for item in split_items)
            if require_complete and actual != expected:
                _fail(
                    f"{collection}/{split} 标签 {tag} 数量应为 {expected}，"
                    f"实际为 {actual}"
                )
        _validate_sessions(collection, split, split_items, require_complete)


def _validate_sessions(
    collection: str,
    split: str,
    items: Sequence[Mapping[str, Any]],
    require_complete: bool,
) -> None:
    quota = COLLECTION_QUOTAS[collection]["split"][split]
    if "rounds_per_session" not in quota:
        return
    sessions: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for item in items:
        sessions[item["session_id"]].append(item)
    if require_complete and len(sessions) != quota["sessions"]:
        _fail(
            f"{collection}/{split} 会话数应为 {quota['sessions']}，"
            f"实际为 {len(sessions)}"
        )
    for session_id, rounds in sessions.items():
        ordered = sorted(rounds, key=lambda row: row["round"])
        numbers = [row["round"] for row in ordered]
        expected = list(range(1, quota["rounds_per_session"] + 1))
        if require_complete and numbers != expected:
            _fail(
                f"{collection}/{split}/{session_id} 轮次必须连续且唯一，"
                f"实际为 {numbers}"
            )


def _is_complete(by_collection: Mapping[str, Sequence[Mapping[str, Any]]]) -> bool:
    try:
        for collection in COLLECTION_ORDER:
            items = by_collection.get(collection, [])
            if len(items) != COLLECTION_QUOTAS[collection]["total"]:
                return False
            _validate_collection_complete(
                collection, items, require_complete=True
            )
    except AgentEvaluationError:
        return False
    return True


def validate_source_inheritance(
    records: Sequence[Mapping[str, Any]], *, strict: bool = True
) -> int:
    """校验派生样例继承来源集合与划分，返回已解析的派生关系数。"""
    validated = [_validate_record(record) for record in records]
    index = {item["id"]: item for item in validated}
    resolved = 0
    for item in validated:
        derived = item.get("provenance", {}).get("derived_from")
        if derived is None:
            continue
        source_id = derived["source_id"]
        source = index.get(source_id)
        if source is None:
            if strict:
                _fail(f"{item['id']} 的来源 {source_id} 不存在")
            continue
        if source["split"] != derived["split"] or item["split"] != source["split"]:
            _fail(
                f"{item['id']} 与其来源 {source_id} 必须位于同一划分"
            )
        if source["collection"] != derived["collection"]:
            _fail(f"{item['id']} 的来源集合与来源记录不一致")
        if derived["split"] != item["split"]:
            _fail(f"{item['id']} 的声明划分与来源划分不一致")
        resolved += 1
    return resolved


def validate_paper_split(
    records: Sequence[Mapping[str, Any]],
    *,
    paper_split: Mapping[str, Sequence[str]],
) -> None:
    """核验题目标注的论文都来自声明划分，防止答案素材跨侧泄漏。"""
    normalized = _normalize_paper_split(paper_split)
    dev = set(normalized["dev"])
    val = set(normalized["val"])
    if dev & val:
        _fail("论文划分自身存在交叉")
    for record in records:
        paper_ids = record.get("paper_ids", [])
        if not isinstance(paper_ids, list) or not all(
            isinstance(value, str) and value for value in paper_ids
        ):
            _fail(f"{record.get('id')} 的 paper_ids 必须是字符串数组")
        allowed = dev if record.get("split") == "dev" else val
        # 评分证据可能包含题面没有列出的第二篇论文，逐条核对来源。
        referenced = set(paper_ids)
        for evidence in record.get("scoring", {}).get("evidence", []):
            if not isinstance(evidence, Mapping):
                _fail(f"{record.get('id')} 的评分证据必须是对象")
            paper_id = _nonempty_string(
                evidence.get("paper_id"), f"{record.get('id')}.scoring.evidence.paper_id"
            )
            referenced.add(paper_id)
        wrong = referenced - allowed
        if wrong:
            _fail(
                f"{record.get('id')} 的论文不属于 {record.get('split')}："
                + ", ".join(sorted(wrong))
            )


def _normalize_paper_split(
    paper_split: Mapping[str, Sequence[str]],
) -> dict[str, list[str]]:
    if not isinstance(paper_split, Mapping):
        _fail("paper_split 必须是对象")
    unknown = set(paper_split) - set(VALID_SPLITS)
    if unknown:
        _fail("paper_split 包含未知划分：" + ", ".join(sorted(unknown)))
    normalized: dict[str, list[str]] = {}
    for split in VALID_SPLITS:
        values = paper_split.get(split, [])
        if not isinstance(values, list) or any(
            not isinstance(value, str) or not value
            for value in values
        ):
            _fail(f"paper_split.{split} 必须是非空字符串数组")
        if len(values) != len(set(values)):
            _fail(f"paper_split.{split} 存在重复论文")
        normalized[split] = list(values)
    return normalized


def validate_empty_scoring(record: Mapping[str, Any]) -> bool:
    """判断记录是否是尚未填写评分依据的模板。"""
    scoring = record.get("scoring", {})
    return not any(
        scoring.get(key, [])
        for key in (
            "expected_actions",
            "required_points",
            "optional_points",
            "forbidden_conclusions",
            "acceptable_paths",
            "evidence",
        )
    )


def build_template(
    collection: str | None = None,
    *,
    version: str = "draft-v1",
) -> dict[str, Any]:
    """构建配额完整但显式待复核的草稿模板。

    模板只证明结构可构建；其中占位文本不能直接用于正式实验。
    """
    _safe_version(version)
    if collection is not None and collection not in COLLECTION_QUOTAS:
        _fail(f"未知评测集合：{collection!r}")
    collections = (
        (collection,) if collection is not None else COLLECTION_ORDER
    )
    records: list[dict[str, Any]] = []
    for name in collections:
        for split in VALID_SPLITS:
            quota = COLLECTION_QUOTAS[name]["split"][split]
            for category_index, (category, count) in enumerate(
                quota["categories"].items()
            ):
                for number in range(1, count + 1):
                    ordinal = (
                        sum(
                            1
                            for row in records
                            if row["collection"] == name
                            and row["split"] == split
                        )
                        + 1
                    )
                    record_id = f"{name}-{split}-{ordinal:03d}"
                    record: dict[str, Any] = {
                        "schema_version": SCHEMA_VERSION,
                        "id": record_id,
                        "collection": name,
                        "split": split,
                        "category": category,
                        "tags": [],
                        "status": "pending_review",
                        "driver": {
                            "question": f"[待编写：{name}/{split}/{category}]",
                            "history_mode": "natural",
                            "visible_history": [],
                        },
                        "scoring": {
                            "expected_actions": [],
                            "required_points": [],
                            "optional_points": [],
                            "forbidden_conclusions": [],
                            "acceptable_paths": [],
                            "evidence": [],
                        },
                        "provenance": {
                            "source": "template",
                            "review_status": "pending_review",
                        },
                    }
                    if name == "main_qa":
                        if ordinal <= 6:
                            record["tags"] = ["cross_paper"]
                        elif ordinal <= 9:
                            record["tags"] = ["insufficient_evidence"]
                    if "rounds_per_session" in quota:
                        rounds = quota["rounds_per_session"]
                        session_number = (ordinal - 1) // rounds + 1
                        round_number = (ordinal - 1) % rounds + 1
                        record.update(
                            {
                                "session_id": f"{name}-{split}-{session_number:02d}",
                                "session_size": rounds,
                                "round": round_number,
                            }
                        )
                    records.append(record)
    validate_records(records, require_complete=collection is None)
    return {
        "schema_version": SCHEMA_VERSION,
        "version": version,
        "status": "draft",
        "records": records,
    }


def summarize_records(
    records: Sequence[Mapping[str, Any]],
    *,
    require_complete: bool = False,
    paper_split: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """返回不改变计划分母的配额摘要。"""
    validation = validate_records(
        records,
        require_complete=require_complete,
        paper_split=paper_split,
    )
    counts: dict[str, Any] = {}
    for collection in COLLECTION_ORDER:
        collection_items = [
            item for item in records if item.get("collection") == collection
        ]
        counts[collection] = {
            split: {
                "total": len(
                    [
                        item
                        for item in collection_items
                        if item.get("split") == split
                    ]
                ),
                "categories": dict(
                    sorted(
                        Counter(
                            item["category"]
                            for item in collection_items
                            if item.get("split") == split
                        ).items()
                    )
                ),
            }
            for split in VALID_SPLITS
        }
    return {**validation, "collections": counts}


def build_manifest(
    records: Sequence[Mapping[str, Any]],
    *,
    version: str,
    approved_only: bool = True,
    paper_split: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """生成绑定记录顺序与内容摘要的评测集清单。"""
    version = _safe_version(version)
    validation = validate_records(
        records,
        require_complete=False,
        allow_pending=not approved_only,
        paper_split=paper_split,
    )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "version": version,
        "dataset_sha256": canonical_sha256(list(records)),
        "unit_count": validation["unit_count"],
        "collection_counts": validation["collection_counts"],
        "split_counts": validation["split_counts"],
        "status_counts": validation["status_counts"],
        "complete": validation["complete"],
        "frozen": True,
        "approved_only": approved_only,
    }
    if paper_split is not None:
        normalized_split = _normalize_paper_split(paper_split)
        manifest["paper_split"] = normalized_split
        manifest["paper_split_sha256"] = canonical_sha256(normalized_split)
    return manifest


def freeze_dataset(
    records: Sequence[Mapping[str, Any]],
    *,
    version: str,
    output_root: Path | str = DEFAULT_EVALUATION_ROOT,
    allow_pending: bool = False,
    require_complete: bool = True,
    paper_split: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """不可变写出评测集快照；同版本冲突时拒绝覆盖。"""
    version = _safe_version(version)
    validate_records(
        records,
        require_complete=require_complete,
        allow_pending=allow_pending,
        paper_split=paper_split,
    )
    # validate_records 返回摘要，保留原始顺序并再次统一深拷贝。
    frozen_records = [_validate_record(record) for record in records]
    snapshot_bytes = _json_bytes(frozen_records)
    manifest = build_manifest(
        frozen_records,
        version=version,
        approved_only=not allow_pending,
        paper_split=paper_split,
    )
    manifest["snapshot_sha256"] = hashlib.sha256(snapshot_bytes).hexdigest()
    manifest["allow_pending"] = allow_pending
    root = Path(output_root) / version
    snapshot_path = root / "records.json"
    manifest_path = root / "manifest.json"
    if root.exists():
        existing = load_frozen_dataset(root, expected_version=version)
        if (
            existing["manifest"]["dataset_sha256"]
            != manifest["dataset_sha256"]
            or existing["manifest"]["snapshot_sha256"]
            != manifest["snapshot_sha256"]
            or existing["manifest"].get("paper_split_sha256")
            != manifest.get("paper_split_sha256")
        ):
            _fail(f"冻结版本 {version} 已存在且内容不同，拒绝覆盖")
        return existing["manifest"]
    root.mkdir(parents=True, exist_ok=False)
    _atomic_write(snapshot_path, snapshot_bytes)
    _atomic_write(manifest_path, _json_bytes(manifest))
    return manifest


def load_frozen_dataset(
    dataset_dir: Path | str,
    *,
    expected_version: str | None = None,
) -> dict[str, Any]:
    """读取冻结快照，核对清单、摘要、顺序和记录契约。"""
    root = Path(dataset_dir)
    snapshot_path = root / "records.json"
    manifest_path = root / "manifest.json"
    manifest = read_json(manifest_path, description="评测集清单")
    if not isinstance(manifest, dict):
        _fail("评测集清单根节点必须是对象")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        _fail("评测集清单版本不兼容")
    version = _nonempty_string(manifest.get("version"), "清单 version")
    if root.name != version:
        _fail(f"清单版本 {version} 与目录名 {root.name} 不一致")
    if expected_version is not None and version != expected_version:
        _fail(f"期望版本 {expected_version}，实际为 {version}")
    try:
        snapshot_bytes = snapshot_path.read_bytes()
    except OSError as error:
        _fail(f"读取冻结快照失败：{snapshot_path}（{error}）")
    if hashlib.sha256(snapshot_bytes).hexdigest() != manifest.get(
        "snapshot_sha256"
    ):
        _fail("冻结快照文件摘要与清单不一致")
    snapshot_records = strict_json_loads(snapshot_bytes.decode("utf-8"))
    if not isinstance(snapshot_records, list):
        _fail("冻结快照根节点必须是数组")
    validation = validate_records(
        snapshot_records,
        require_complete=False,
        allow_pending=bool(manifest.get("allow_pending")),
        paper_split=manifest.get("paper_split"),
    )
    if canonical_sha256(snapshot_records) != manifest.get("dataset_sha256"):
        _fail("冻结快照内容摘要与清单不一致")
    expected_manifest = build_manifest(
        snapshot_records,
        version=version,
        approved_only=not bool(manifest.get("allow_pending")),
        paper_split=manifest.get("paper_split"),
    )
    for key, value in expected_manifest.items():
        if manifest.get(key) != value:
            _fail(f"清单字段 {key} 与冻结内容重算不一致")
    if validation["unit_count"] != manifest.get("unit_count"):
        _fail("清单单位数与冻结内容不一致")
    return {
        "manifest": copy.deepcopy(manifest),
        "records": copy.deepcopy(snapshot_records),
        "path": str(root),
    }


def _attempt_order_key(attempt: Mapping[str, Any], position: int) -> tuple[Any, ...]:
    sequence = attempt.get("sequence", position)
    if isinstance(sequence, bool) or not isinstance(sequence, int):
        _fail("尝试记录 sequence 必须是整数")
    return (sequence, position)


def select_scoring_attempts(
    plan_ids: Sequence[str],
    attempts: Sequence[Mapping[str, Any]],
    *,
    config_ids: Sequence[str],
) -> dict[str, Any]:
    """保留全部尝试，并为每个配置×计划单位选择首个合规完成尝试。

    ``status=completed`` 表示执行完成，并不表示答案正确。评分端仍须把
    严格成功和失败都计入计划分母。
    """
    if not plan_ids or len(set(plan_ids)) != len(plan_ids):
        _fail("计划单位列表必须非空且 id 唯一")
    if not config_ids or len(set(config_ids)) != len(config_ids):
        _fail("配置列表必须非空且 id 唯一")
    if any(not isinstance(unit_id, str) or not unit_id for unit_id in plan_ids):
        _fail("计划单位 id 必须是非空字符串")
    if any(not isinstance(config, str) or not config for config in config_ids):
        _fail("配置 id 必须是非空字符串")
    plan = set(plan_ids)
    configs = set(config_ids)
    seen_attempts: set[str] = set()
    normalized_attempts: list[dict[str, Any]] = []
    for position, raw in enumerate(attempts):
        if not isinstance(raw, Mapping):
            _fail("尝试记录必须是对象")
        attempt = copy.deepcopy(dict(raw))
        attempt_id = _nonempty_string(attempt.get("attempt_id"), "尝试 attempt_id")
        if attempt_id in seen_attempts:
            _fail(f"尝试 id 重复：{attempt_id}")
        seen_attempts.add(attempt_id)
        unit_id = _nonempty_string(attempt.get("unit_id"), f"{attempt_id}.unit_id")
        config_id = _nonempty_string(
            attempt.get("config_id"), f"{attempt_id}.config_id"
        )
        if unit_id not in plan:
            _fail(f"{attempt_id} 引用了计划外单位：{unit_id}")
        if config_id not in configs:
            _fail(f"{attempt_id} 引用了计划外配置：{config_id}")
        status = _nonempty_string(attempt.get("status"), f"{attempt_id}.status")
        if status not in {"completed", "failed", "timeout", "cancelled", "missing"}:
            _fail(f"{attempt_id} 的 status 非法：{status!r}")
        if not isinstance(attempt.get("compliant"), bool):
            _fail(f"{attempt_id}.compliant 必须是布尔值")
        _attempt_order_key(attempt, position)
        attempt["_position"] = position
        normalized_attempts.append(attempt)

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for attempt in normalized_attempts:
        grouped[(attempt["config_id"], attempt["unit_id"])].append(attempt)
    selected: dict[str, dict[str, str]] = {config: {} for config in config_ids}
    missing: dict[str, list[str]] = {config: [] for config in config_ids}
    for config_id in config_ids:
        for unit_id in plan_ids:
            candidates = sorted(
                grouped.get((config_id, unit_id), []),
                key=lambda item: _attempt_order_key(
                    item, int(item["_position"])
                ),
            )
            winner = next(
                (
                    attempt
                    for attempt in candidates
                    if attempt["status"] == "completed"
                    and attempt["compliant"]
                ),
                None,
            )
            if winner is None:
                missing[config_id].append(unit_id)
            else:
                selected[config_id][unit_id] = winner["attempt_id"]
    for attempt in normalized_attempts:
        attempt.pop("_position", None)
    return {
        "selected": selected,
        "missing": missing,
        "attempts": normalized_attempts,
        "plan_count": len(plan_ids),
        "per_config": {
            config_id: {
                "selected": len(selected[config_id]),
                "missing": len(missing[config_id]),
                "failed_execution_attempts": sum(
                    attempt["config_id"] == config_id
                    and attempt["status"] != "completed"
                    for attempt in normalized_attempts
                ),
            }
            for config_id in config_ids
        },
    }


def compare_configurations(
    left_results: Sequence[Mapping[str, Any]],
    right_results: Sequence[Mapping[str, Any]],
    *,
    key_fields: Sequence[str] = ("unit_id", "split", "budget", "initial_state"),
) -> dict[str, Any]:
    """仅在上下文相同的共同有效单位上比较严格成功。

    ``strict_success=None`` 表示尚未评审，不进入配对分母。结果保留双方独有、
    待审、双方失败以及逐单位的新增/持平/丢失集合。
    """
    if not key_fields:
        _fail("key_fields 不能为空")
    key_fields = tuple(key_fields)

    def index_results(
        rows: Sequence[Mapping[str, Any]], label: str
    ) -> dict[tuple[Any, ...], Mapping[str, Any]]:
        indexed: dict[tuple[Any, ...], Mapping[str, Any]] = {}
        for row in rows:
            if not isinstance(row, Mapping):
                _fail(f"{label}结果必须是对象")
            missing = [field for field in key_fields if field not in row]
            if missing:
                _fail(f"{label}结果缺少配对字段：{', '.join(missing)}")
            key = tuple(row[field] for field in key_fields)
            if any(value is None or value == "" for value in key):
                _fail(f"{label}结果的配对字段不能为空")
            if key in indexed:
                _fail(f"{label}结果存在重复配对身份：{key}")
            index = indexed
            index[key] = row
        return indexed

    left = index_results(left_results, "左组")
    right = index_results(right_results, "右组")
    left_keys, right_keys = set(left), set(right)
    common = left_keys & right_keys
    valid: list[tuple[Any, ...]] = []
    pending: list[tuple[Any, ...]] = []
    improved: list[Any] = []
    tied_success: list[Any] = []
    degraded: list[Any] = []
    both_failed: list[Any] = []
    for key in sorted(common, key=repr):
        left_success = left[key].get("strict_success")
        right_success = right[key].get("strict_success")
        if left_success is not None and not isinstance(left_success, bool):
            _fail(f"左组 {key!r} 的 strict_success 必须是布尔值或 null")
        if right_success is not None and not isinstance(right_success, bool):
            _fail(f"右组 {key!r} 的 strict_success 必须是布尔值或 null")
        if left_success is None or right_success is None:
            pending.append(key)
            continue
        valid.append(key)
        unit_id = left[key].get("unit_id", key)
        if not left_success and right_success:
            improved.append(unit_id)
        elif left_success and not right_success:
            degraded.append(unit_id)
        elif left_success and right_success:
            tied_success.append(unit_id)
        else:
            both_failed.append(unit_id)
    return {
        "key_fields": list(key_fields),
        "planned_left": len(left),
        "planned_right": len(right),
        "common": len(common),
        "valid_pairs": len(valid),
        "pending_pairs": len(pending),
        "left_only": sorted(
            (left[key].get("unit_id", key) for key in left_keys - right_keys),
            key=repr,
        ),
        "right_only": sorted(
            (right[key].get("unit_id", key) for key in right_keys - left_keys),
            key=repr,
        ),
        "improved": improved,
        "tied_success": tied_success,
        "degraded": degraded,
        "both_failed": both_failed,
        "left_success": sum(
            left[key].get("strict_success") is True for key in valid
        ),
        "right_success": sum(
            right[key].get("strict_success") is True for key in valid
        ),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m myagent.agent_eval",
        description="论文 Agent 评测集模板、校验与冻结",
    )
    actions = parser.add_subparsers(dest="action", required=True)
    template = actions.add_parser("template", help="输出配额完整的待复核模板")
    template.add_argument(
        "--collection", choices=COLLECTION_ORDER, default=None
    )
    template.add_argument("--version", default="draft-v1")
    template.add_argument("--output", type=Path, required=True)

    validate = actions.add_parser("validate", help="校验已填写记录")
    validate.add_argument("path", type=Path)
    validate.add_argument("--complete", action="store_true")

    freeze = actions.add_parser("freeze", help="不可变冻结已批准记录")
    freeze.add_argument("path", type=Path)
    freeze.add_argument("--version", required=True)
    freeze.add_argument("--output-root", type=Path, default=DEFAULT_EVALUATION_ROOT)
    freeze.add_argument(
        "--allow-pending",
        action="store_true",
        help="仅用于草稿归档，不能当作已评审冻结集",
    )

    run = actions.add_parser(
        "run",
        help="运行可用 Agent 实验卡，保存计划、原始存档、评审与报告",
    )
    run.add_argument(
        "--card",
        choices=(
            "QA-pilot",
            "Q",
            "D",
            "F",
            "C-8k",
            "C-16k",
            "N-8k",
            "N-16k",
            "M1",
        ),
        required=True,
    )
    run.add_argument("--dataset", type=Path, required=True)
    run.add_argument("--mode", choices=("offline", "live"), default="offline")
    run.add_argument("--run-id", required=False)
    run.add_argument("--resume", action="store_true")
    run.add_argument(
        "--runs-root",
        type=Path,
        default=Path("runs") / "paper-agent",
    )
    run.add_argument(
        "--approve-live",
        action="store_true",
        help="确认该次 live 运行的卡、模型、预算和结论范围",
    )
    run.add_argument("--max-cost-usd", type=float, default=None)
    run.add_argument(
        "--input-usd-per-million", type=float, default=None
    )
    run.add_argument(
        "--output-usd-per-million", type=float, default=None
    )
    run.add_argument(
        "--workers",
        type=int,
        default=1,
        help="并行执行相互独立的会话链；同一自然会话仍按轮次串行",
    )

    score = actions.add_parser(
        "score", help="只读存档与裁决，在独立版本目录重算成绩"
    )
    score.add_argument("--run-dir", type=Path, required=True)
    score.add_argument("--output-dir", type=Path, default=None)

    verify = actions.add_parser(
        "verify", help="核对摘要、计划映射、存档、复算和汇总一致性"
    )
    verify.add_argument("--run-dir", type=Path, required=True)
    verify.add_argument("--report-dir", type=Path, default=None)
    return parser


def _records_from_cli_payload(payload: Any) -> list[Any]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, Mapping) and isinstance(payload.get("records"), list):
        return payload["records"]
    _fail("评测记录根节点必须是数组或带 records 数组的模板对象")
    return []


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.action == "template":
            result = build_template(args.collection, version=args.version)
            _atomic_write(args.output, _json_bytes(result))
            print(
                json.dumps(
                    {
                        "path": str(args.output),
                        "unit_count": len(result["records"]),
                        "status": result["status"],
                    },
                    ensure_ascii=False,
                )
            )
            return 0
        if args.action == "validate":
            payload = read_json(args.path, description="评测记录")
            records = _records_from_cli_payload(payload)
            paper_split = (
                payload.get("paper_split")
                if isinstance(payload, Mapping)
                else None
            )
            print(
                json.dumps(
                    summarize_records(
                        records,
                        require_complete=args.complete,
                        paper_split=paper_split,
                    ),
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0
        if args.action == "freeze":
            payload = read_json(args.path, description="评测记录")
            records = _records_from_cli_payload(payload)
            paper_split = (
                payload.get("paper_split")
                if isinstance(payload, Mapping)
                else None
            )
            manifest = freeze_dataset(
                records,
                version=args.version,
                output_root=args.output_root,
                allow_pending=args.allow_pending,
                paper_split=paper_split,
            )
            print(json.dumps(manifest, ensure_ascii=False, indent=2))
            return 0
        if args.action == "run":
            from myagent.experiments.agent_evaluation import run_evaluation

            result = run_evaluation(
                card=args.card,
                dataset_path=args.dataset,
                mode=args.mode,
                run_id=args.run_id,
                resume=args.resume,
                runs_root=args.runs_root,
                live_approved=args.approve_live,
                max_cost_usd=args.max_cost_usd,
                input_usd_per_million=args.input_usd_per_million,
                output_usd_per_million=args.output_usd_per_million,
                workers=args.workers,
            )
            print(
                json.dumps(
                    result,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        if args.action == "score":
            from myagent.experiments.agent_evaluation import rescore_run

            result = rescore_run(
                args.run_dir,
                output_dir=args.output_dir,
            )
            print(
                json.dumps(
                    result,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        if args.action == "verify":
            from myagent.experiments.agent_evaluation import verify_evaluation

            result = verify_evaluation(
                args.run_dir,
                report_dir=args.report_dir,
            )
            print(
                json.dumps(
                    result,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
    except AgentEvaluationError as error:
        print(f"错误：{error}")
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
