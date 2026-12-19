"""检索评测运行器：按题保存预测，再读取标准答案评分并汇总。"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from myagent.retrieval.bm25 import (
    DEFAULT_BM25_CONFIG_PATH,
    DEFAULT_BM25_INDEX_PATH,
    DEFAULT_BM25_MANIFEST_PATH,
    load_bm25_config,
    search_bm25,
)
from myagent.corpus.chunk_store import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_STORE_MANIFEST_PATH,
    sha256_normalized_file,
)
from myagent.corpus.chunking import DEFAULT_CONFIG_PATH as DEFAULT_CHUNK_CONFIG_PATH
from myagent.corpus.catalog import (
    DEFAULT_METADATA_PATH,
    DEFAULT_SPLIT_PATH,
    DEFAULT_TEXT_DIR,
    PROJECT_ROOT,
)
from myagent.evaluation.metrics import score_ranking


SCHEMA_VERSION = 1
TASK_NAME = "D03 T10"
TOP_K = 5
GROUP_A = "A"
GROUP_B = "B"
VALID_GROUPS = (GROUP_A, GROUP_B)

DEFAULT_QUESTIONS_PATH = PROJECT_ROOT / "data" / "R100.jsonl"
FALLBACK_QUESTIONS_PATH = PROJECT_ROOT / "data" / "R.jsonl"
DEFAULT_RUN_ROOT = PROJECT_ROOT / "runs"


def resolve_default_questions_path() -> Path:
    """优先用冻结的 R100，其次用 T08 生成的 data/R.jsonl。"""
    for candidate in (DEFAULT_QUESTIONS_PATH, FALLBACK_QUESTIONS_PATH):
        if candidate.is_file():
            return candidate
    return DEFAULT_QUESTIONS_PATH


class Retriever(Protocol):
    """检索器适配接口；T08/T11 或后续方法可按此接入。"""

    method: str

    def fingerprint(self) -> dict[str, Any]:
        ...

    def retrieve(self, query: str, limit: int) -> Sequence[Any]:
        ...


@dataclass(frozen=True)
class PredictionTask:
    question_id: str
    split: str
    paper_id: str | None
    query_a: str
    query_b: str | None

    def query_for_group(self, group: str) -> str:
        if group == GROUP_A:
            return self.query_a
        if group == GROUP_B:
            if not self.query_b:
                raise ValueError(
                    f"题 {self.question_id} 缺少 B 组的固定英文关键词或 query_b"
                )
            return self.query_b
        raise ValueError(f"不支持的查询组：{group}")


@dataclass(frozen=True)
class Annotation:
    question_id: str
    gold_chunk_ids: tuple[str, ...]
    graded_pool: dict[str, int] | None
    pool_fully_graded: bool


def _canonical_json(payload: Any) -> str:
    return json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def _read_jsonl_records(path: Path) -> list[tuple[int, dict[str, Any]]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"文件不存在：{path}")
    records: list[tuple[int, dict[str, Any]]] = []
    for line_no, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"{path} 第 {line_no} 行不是合法 JSON：{error.msg}"
            ) from error
        if not isinstance(payload, dict):
            raise ValueError(f"{path} 第 {line_no} 行必须是 JSON 对象")
        records.append((line_no, payload))
    return records


def _question_id(record: Mapping[str, Any], path: Path, line_no: int) -> str:
    for key in ("id", "question_id", "qid"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise ValueError(f"{path} 第 {line_no} 行缺少题号（id/question_id）")


def _extract_text(
    record: Mapping[str, Any], keys: Sequence[str]
) -> str | None:
    for key in keys:
        if key not in record or record[key] is None:
            continue
        value = record[key]
        if not isinstance(value, str):
            raise ValueError(f"字段 {key} 必须是字符串")
        text = value.strip()
        if text:
            return text
    return None


def _query_text_from_sources(
    sources: Sequence[Mapping[str, Any]], keys: Sequence[str]
) -> str | None:
    for source in sources:
        value = _extract_text(source, keys)
        if value is not None:
            return value
    return None


def _extract_keywords(record: Mapping[str, Any]) -> str | None:
    keys = ("english_keywords", "keywords", "terms", "search_terms")
    for key in keys:
        if key not in record or record[key] is None:
            continue
        value = record[key]
        if isinstance(value, str):
            text = value.strip()
            return text or None
        if isinstance(value, (list, tuple)):
            parts = [
                str(item).strip()
                for item in value
                if str(item).strip()
            ]
            return " ".join(parts) or None
        raise ValueError(f"字段 {key} 必须是字符串或字符串列表")
    return None


def _keywords_from_sources(
    sources: Sequence[Mapping[str, Any]],
) -> str | None:
    for source in sources:
        value = _extract_keywords(source)
        if value is not None:
            return value
    return None


def _nested_queries(
    record: Mapping[str, Any], question_id: str
) -> Mapping[str, Any]:
    value = record.get("queries")
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"题 {question_id} 的 queries 字段必须是对象")
    return value


def _gold_from_record(record: Mapping[str, Any]) -> list[str] | None:
    keys = (
        "ground_truth_chunk_ids",
        "gold_chunk_ids",
        "gold_ids",
        "standard_chunk_ids",
        "evidence_chunk_ids",
        "gold",
    )
    for key in keys:
        if key not in record:
            continue
        value = record[key]
        if isinstance(value, str):
            return [value.strip()] if value.strip() else []
        if isinstance(value, (list, tuple)):
            gold: list[str] = []
            for item in value:
                if not isinstance(item, str) or not item.strip():
                    raise ValueError(f"字段 {key} 的块 ID 必须是非空字符串")
                gold.append(item.strip())
            return gold
        raise ValueError(f"字段 {key} 必须是字符串或字符串列表")
    return None


def _derive_paper_id(record: Mapping[str, Any]) -> str | None:
    for key in ("paper_id", "paper"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    gold = _gold_from_record(record)
    if gold:
        prefix = gold[0].split(":", 1)[0].strip()
        if prefix:
            return prefix
    return None


def _load_split_map(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"论文划分文件不存在：{path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(
            f"论文划分文件不是合法 JSON：{path}（{error.msg}）"
        ) from error
    if not isinstance(payload, dict):
        raise ValueError(f"论文划分文件必须是 JSON 对象：{path}")
    mapping: dict[str, str] = {}
    for split_name in ("dev", "val"):
        paper_ids = payload.get(split_name)
        if not isinstance(paper_ids, list):
            raise ValueError(f"论文划分文件缺少 {split_name} 列表")
        for paper_id in paper_ids:
            if not isinstance(paper_id, str) or not paper_id.strip():
                raise ValueError(f"{split_name} 中存在非法论文 ID")
            paper_id = paper_id.strip()
            if paper_id in mapping and mapping[paper_id] != split_name:
                raise ValueError(
                    f"论文 {paper_id} 同时出现在 dev 与 val"
                )
            mapping[paper_id] = split_name
    return mapping


def _load_queries(
    queries_path: Path | None,
) -> dict[str, dict[str, Any]]:
    if queries_path is None:
        return {}
    queries_path = Path(queries_path)
    queries: dict[str, dict[str, Any]] = {}
    for line_no, record in _read_jsonl_records(queries_path):
        question_id = _question_id(record, queries_path, line_no)
        if question_id in queries:
            raise ValueError(
                f"查询文件题号重复：{question_id}（{queries_path}）"
            )
        queries[question_id] = record
    return queries


def load_prediction_tasks(
    questions_path: Path,
    *,
    split: str,
    queries_path: Path | None = None,
    split_path: Path | None = DEFAULT_SPLIT_PATH,
) -> list[PredictionTask]:
    """只读取预测所需字段；标准答案在预测落盘后才由 load_annotations 读取。"""
    questions_path = Path(questions_path)
    queries = _load_queries(queries_path)
    split_map: dict[str, str] | None = None
    tasks: list[PredictionTask] = []
    seen_ids: set[str] = set()

    for line_no, record in _read_jsonl_records(questions_path):
        question_id = _question_id(record, questions_path, line_no)
        if question_id in seen_ids:
            raise ValueError(
                f"题库题号重复：{question_id}（{questions_path}）"
            )
        seen_ids.add(question_id)

        paper_id = _derive_paper_id(record)
        split_value = record.get("split")
        if split_value is not None:
            if not isinstance(split_value, str) or not split_value.strip():
                raise ValueError(f"题 {question_id} 的 split 必须是非空字符串")
            split_value = split_value.strip()
        else:
            if paper_id is None:
                raise ValueError(
                    f"题 {question_id} 缺少 split 且无法从 paper_id/块 ID 推断"
                )
            if split_map is None:
                split_map = _load_split_map(split_path)
            split_value = split_map.get(paper_id)
            if split_value is None:
                raise ValueError(
                    f"题 {question_id} 的论文 {paper_id} 不在论文划分文件中"
                )

        if split_value != split:
            continue

        query_record: Mapping[str, Any] = {}
        if queries_path is not None:
            if question_id not in queries:
                raise ValueError(
                    f"查询文件缺少题 {question_id}：{Path(queries_path)}"
                )
            query_record = queries[question_id]

        question_sources: list[Mapping[str, Any]] = [
            _nested_queries(record, question_id),
            record,
        ]
        query_sources: list[Mapping[str, Any]] = []
        if query_record:
            query_sources = [
                query_record,
                _nested_queries(query_record, question_id),
            ]

        query_a = _query_text_from_sources(
            query_sources + question_sources,
            (
                "query_a",
                "A_zh_original",
                "original_query",
                "query",
                "a",
                "zh_query",
                "question",
                "query_zh",
            ),
        )
        if query_a is None:
            raise ValueError(f"题 {question_id} 缺少 A 组中文原问")

        b_keys = (
            "query_b",
            "B_zh_plus_en_keywords",
            "b_query",
            "b",
        )
        if query_sources:
            explicit_b = _query_text_from_sources(query_sources, b_keys)
            keywords = _keywords_from_sources(query_sources)
        else:
            explicit_b = _query_text_from_sources(
                question_sources, b_keys
            )
            keywords = _keywords_from_sources(question_sources)
        if query_sources and explicit_b is None and keywords is None:
            keywords = _keywords_from_sources(question_sources)
            if keywords is None:
                explicit_b = _query_text_from_sources(
                    question_sources, b_keys
                )
        if explicit_b is not None:
            query_b = explicit_b
        elif keywords:
            query_b = f"{query_a} {keywords}".strip()
        else:
            query_b = None

        tasks.append(
            PredictionTask(
                question_id=question_id,
                split=split_value,
                paper_id=paper_id,
                query_a=query_a,
                query_b=query_b,
            )
        )

    return sorted(tasks, key=lambda task: task.question_id)


def _normalize_graded_pool(
    value: Any, question_id: str
) -> dict[str, int]:
    items: Iterable[tuple[Any, Any]]
    if isinstance(value, Mapping):
        items = value.items()
    elif isinstance(value, list):
        pairs: list[tuple[Any, Any]] = []
        for item in value:
            if isinstance(item, Mapping):
                chunk_id = item.get("chunk_id", item.get("id"))
                grade = item.get(
                    "grade", item.get("relevance", item.get("label"))
                )
                pairs.append((chunk_id, grade))
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                pairs.append((item[0], item[1]))
            else:
                raise ValueError(
                    f"题 {question_id} 的分级候选池条目必须是对象或二元组"
                )
        items = pairs
    else:
        raise ValueError(
            f"题 {question_id} 的分级候选池必须是映射或列表"
        )

    pool: dict[str, int] = {}
    for chunk_id, grade in items:
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError(f"题 {question_id} 的分级候选池块 ID 非法")
        chunk_id = chunk_id.strip()
        if isinstance(grade, bool) or not isinstance(grade, int):
            raise ValueError(
                f"题 {question_id} 的块 {chunk_id} 等级必须是整数 0、1 或 2"
            )
        if grade not in (0, 1, 2):
            raise ValueError(
                f"题 {question_id} 的块 {chunk_id} 等级必须在 0、1、2 中"
            )
        if chunk_id in pool:
            raise ValueError(
                f"题 {question_id} 的分级候选池块 ID 重复：{chunk_id}"
            )
        pool[chunk_id] = grade
    return pool


def load_annotations(
    questions_path: Path,
    question_ids: Iterable[str] | None = None,
) -> dict[str, Annotation]:
    questions_path = Path(questions_path)
    records: dict[str, dict[str, Any]] = {}
    for line_no, record in _read_jsonl_records(questions_path):
        question_id = _question_id(record, questions_path, line_no)
        if question_id in records:
            raise ValueError(
                f"题库题号重复：{question_id}（{questions_path}）"
            )
        records[question_id] = record

    selected_ids = (
        sorted(records)
        if question_ids is None
        else [str(question_id) for question_id in question_ids]
    )
    annotations: dict[str, Annotation] = {}
    for question_id in selected_ids:
        if question_id not in records:
            raise ValueError(f"题库缺少题 {question_id} 的标准答案")
        record = records[question_id]
        gold = _gold_from_record(record)
        if gold is None:
            raise ValueError(
                f"题 {question_id} 缺少标准块 ID 字段"
                "（ground_truth_chunk_ids/gold_chunk_ids/gold_ids 等）"
            )

        pool_value: Any = None
        has_pool = False
        for key in (
            "graded_pool",
            "pool_grades",
            "candidate_pool_grades",
            "pool_annotations",
        ):
            if key in record:
                has_pool = True
                pool_value = record[key]
                break

        complete_flag: bool | None = None
        for key in (
            "pool_fully_graded",
            "pool_complete",
            "graded_pool_complete",
        ):
            if key in record:
                flag = record[key]
                if not isinstance(flag, bool):
                    raise ValueError(
                        f"题 {question_id} 的 {key} 必须是布尔值"
                    )
                complete_flag = flag
                break

        if complete_flag is False:
            graded_pool = None
            pool_fully_graded = False
        elif has_pool and pool_value is not None:
            graded_pool = _normalize_graded_pool(pool_value, question_id)
            pool_fully_graded = True
        elif complete_flag is True:
            raise ValueError(
                f"题 {question_id} 标记候选池已完整分级，但缺少分级映射"
            )
        else:
            graded_pool = None
            pool_fully_graded = False

        annotations[question_id] = Annotation(
            question_id=question_id,
            gold_chunk_ids=tuple(gold),
            graded_pool=graded_pool,
            pool_fully_graded=pool_fully_graded,
        )
    return annotations


class Bm25Retriever:
    """把现有 SQLite FTS5 BM25 检索接到评测运行器。"""

    method = "bm25"

    def __init__(
        self,
        *,
        config_path: Path = DEFAULT_BM25_CONFIG_PATH,
        index_path: Path = DEFAULT_BM25_INDEX_PATH,
        manifest_path: Path = DEFAULT_BM25_MANIFEST_PATH,
        chunks_path: Path = DEFAULT_CHUNKS_PATH,
        chunks_manifest_path: Path = DEFAULT_STORE_MANIFEST_PATH,
        chunk_config_path: Path = DEFAULT_CHUNK_CONFIG_PATH,
        metadata_path: Path = DEFAULT_METADATA_PATH,
        text_dir: Path = DEFAULT_TEXT_DIR,
    ) -> None:
        self.config_path = Path(config_path)
        self.index_path = Path(index_path)
        self.manifest_path = Path(manifest_path)
        self.chunks_path = Path(chunks_path)
        self.chunks_manifest_path = Path(chunks_manifest_path)
        self.chunk_config_path = Path(chunk_config_path)
        self.metadata_path = Path(metadata_path)
        self.text_dir = Path(text_dir)
        self._fingerprint: dict[str, Any] | None = None

    def fingerprint(self) -> dict[str, Any]:
        if self._fingerprint is not None:
            return dict(self._fingerprint)
        config = load_bm25_config(self.config_path)
        if not self.manifest_path.is_file():
            raise FileNotFoundError(
                f"BM25 索引清单不存在：{self.manifest_path}；"
                "请先运行 `python -m myagent index --method bm25`。"
            )
        try:
            manifest = json.loads(
                self.manifest_path.read_text(encoding="utf-8")
            )
        except json.JSONDecodeError as error:
            raise ValueError(
                f"BM25 索引清单不是合法 JSON：{self.manifest_path}"
            ) from error
        if not isinstance(manifest, dict):
            raise ValueError("BM25 索引清单必须是 JSON 对象")
        config_info = manifest.get("config")
        corpus_info = manifest.get("corpus")
        index_info = manifest.get("index")
        if not (
            isinstance(config_info, dict)
            and isinstance(corpus_info, dict)
            and isinstance(index_info, dict)
            and isinstance(index_info.get("fingerprint_sha256"), str)
        ):
            raise ValueError("BM25 索引清单缺少 config/corpus/index 指纹")
        self._fingerprint = {
            "method": self.method,
            "config_sha256": config.sha256,
            "manifest_config_sha256": config_info.get("sha256"),
            "index_fingerprint_sha256": index_info["fingerprint_sha256"],
            "corpus_fingerprint_sha256": corpus_info.get(
                "corpus_fingerprint_sha256"
            ),
            "chunks_sha256": corpus_info.get("chunks_sha256"),
            "tie_breaking": config_info.get("tie_breaking"),
            "tokenizer": config_info.get("tokenizer"),
            "query_composition": config_info.get("query_composition"),
            "score": config_info.get("score"),
        }
        return dict(self._fingerprint)

    def retrieve(self, query: str, limit: int) -> Sequence[Any]:
        result = search_bm25(
            query,
            limit=limit,
            config_path=self.config_path,
            index_path=self.index_path,
            manifest_path=self.manifest_path,
            chunks_path=self.chunks_path,
            chunks_manifest_path=self.chunks_manifest_path,
            chunk_config_path=self.chunk_config_path,
            metadata_path=self.metadata_path,
            text_dir=self.text_dir,
        )
        return result["hits"]


def _atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(
        path,
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
    )


def _write_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    lines = [
        json.dumps(record, ensure_ascii=False, sort_keys=True)
        for record in records
    ]
    _atomic_write_text(path, ("\n".join(lines) + "\n") if lines else "")


def _append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def _prediction_key(record: Mapping[str, Any]) -> tuple[str, str, str] | None:
    version = record.get("version")
    group = record.get("group")
    question_id = record.get("question_id")
    if not (
        isinstance(version, str)
        and version
        and isinstance(group, str)
        and group
        and isinstance(question_id, str)
        and question_id
    ):
        return None
    return (version, group, question_id)


def _load_existing_predictions(
    path: Path,
) -> tuple[dict[tuple[str, str, str], dict[str, Any]], dict[str, int]]:
    existing: dict[tuple[str, str, str], dict[str, Any]] = {}
    ordered: list[dict[str, Any]] = []
    malformed_lines = 0
    duplicate_keys = 0
    if not path.is_file():
        return existing, {
            "malformed_lines_ignored": 0,
            "duplicate_keys_dropped": 0,
        }
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            malformed_lines += 1
            continue
        if not isinstance(record, dict):
            malformed_lines += 1
            continue
        key = _prediction_key(record)
        if key is None:
            malformed_lines += 1
            continue
        if (
            not isinstance(record.get("method"), str)
            or not isinstance(record.get("query"), str)
            or record.get("status") not in ("ok", "empty", "error")
            or not isinstance(record.get("hits"), list)
        ):
            malformed_lines += 1
            continue
        if key in existing:
            duplicate_keys += 1
            continue
        existing[key] = record
        ordered.append(record)
    if malformed_lines or duplicate_keys:
        _write_jsonl(path, ordered)
    return existing, {
        "malformed_lines_ignored": malformed_lines,
        "duplicate_keys_dropped": duplicate_keys,
    }


def _normalize_hits(raw_hits: Any, limit: int) -> list[dict[str, Any]]:
    if raw_hits is None:
        return []
    if not isinstance(raw_hits, (list, tuple)):
        raise TypeError("检索器返回值必须是命中列表")
    hits: list[dict[str, Any]] = []
    for index, item in enumerate(list(raw_hits)[:limit], start=1):
        if isinstance(item, str):
            if not item.strip():
                raise ValueError("检索器返回了空块 ID")
            hits.append(
                {"rank": index, "chunk_id": item.strip(), "score": None}
            )
            continue
        if not isinstance(item, Mapping):
            raise TypeError("命中条目必须是块 ID 字符串或对象")
        chunk_id = item.get("chunk_id", item.get("id"))
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError("命中条目缺少有效 chunk_id")
        rank = item.get("rank", index)
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
            raise ValueError("命中条目的 rank 必须是大于 0 的整数")
        score = item.get("score")
        if score is not None:
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise ValueError("命中条目的 score 必须是数字或 null")
            score = float(score)
        hit: dict[str, Any] = {
            "rank": rank,
            "chunk_id": chunk_id.strip(),
            "score": score,
        }
        paper_id = item.get("paper_id")
        if isinstance(paper_id, str) and paper_id:
            hit["paper_id"] = paper_id
        hits.append(hit)
    return hits


def _compute_version(
    method: str,
    fingerprint: Mapping[str, Any],
    split: str,
    tasks: Sequence[PredictionTask],
) -> tuple[str, str]:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "task": TASK_NAME,
        "method": method,
        "split": split,
        "top_k": TOP_K,
        "retriever": dict(fingerprint),
        "queries": [
            {
                "question_id": task.question_id,
                "query_a": task.query_a,
                "query_b": task.query_b,
            }
            for task in tasks
        ],
    }
    digest = hashlib.sha256(
        _canonical_json(payload).encode("utf-8")
    ).hexdigest()
    return f"{method}-{digest[:12]}", digest


def _predict_one(
    *,
    retriever: Any,
    method: str,
    version: str,
    split: str,
    group: str,
    task: PredictionTask,
    query: str,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "version": version,
        "method": method,
        "group": group,
        "question_id": task.question_id,
        "split": split,
        "paper_id": task.paper_id,
        "query": query,
        "top_k": TOP_K,
        "status": "ok",
        "hits": [],
        "error": None,
    }
    try:
        raw_hits = retriever.retrieve(query, TOP_K)
        hits = _normalize_hits(raw_hits, TOP_K)
    except Exception as error:
        record["status"] = "error"
        record["error"] = {
            "type": type(error).__name__,
            "message": str(error),
        }
        return record
    record["hits"] = hits
    record["status"] = "ok" if hits else "empty"
    return record


def _score_prediction(
    prediction: Mapping[str, Any], annotation: Annotation
) -> dict[str, Any]:
    base: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "version": prediction["version"],
        "method": prediction["method"],
        "group": prediction["group"],
        "question_id": prediction["question_id"],
        "split": prediction["split"],
        "status": prediction["status"],
        "error": prediction.get("error"),
        "gold_chunk_ids": list(annotation.gold_chunk_ids),
        "pool_fully_graded": annotation.pool_fully_graded,
        "valid": prediction["status"] != "error",
    }
    if not base["valid"]:
        base.update(
            {
                "hit_at_5": None,
                "recall_at_5": None,
                "ndcg_at_5": None,
                "graded_metrics_available": False,
                "empty_predictions": False,
                "empty_gold": len(annotation.gold_chunk_ids) == 0,
                "empty_relevant_pool": None,
                "zero_ideal_dcg": None,
                "relevant_pool_size": None,
                "relevant_hits_in_top_k": None,
                "duplicate_prediction_ids": [],
                "ungraded_prediction_ids": [],
            }
        )
        return base

    predicted_ids = [hit["chunk_id"] for hit in prediction["hits"]]
    graded_available = bool(
        annotation.pool_fully_graded and annotation.graded_pool is not None
    )
    metrics = score_ranking(
        predicted_ids,
        annotation.gold_chunk_ids,
        annotation.graded_pool if graded_available else None,
        k=TOP_K,
    )
    base.update(
        {
            "hit_at_5": metrics["hit_at_5"],
            "recall_at_5": metrics["recall_at_5"],
            "ndcg_at_5": metrics["ndcg_at_5"],
            "graded_metrics_available": graded_available,
            "empty_predictions": metrics["empty_predictions"],
            "empty_gold": metrics["empty_gold"],
            "empty_relevant_pool": metrics["empty_relevant_pool"],
            "zero_ideal_dcg": metrics["zero_ideal_dcg"],
            "relevant_pool_size": metrics["relevant_pool_size"],
            "relevant_hits_in_top_k": metrics["relevant_hits_in_top_k"],
            "duplicate_prediction_ids": metrics["duplicate_prediction_ids"],
            "ungraded_prediction_ids": metrics["ungraded_prediction_ids"],
        }
    )
    return base


def _mean_or_none(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _summarize_group(
    *,
    method: str,
    version: str,
    group: str,
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    planned = len(rows)
    valid_rows = [row for row in rows if row["valid"]]
    error_rows = [row for row in rows if not row["valid"]]
    empty_rows = [
        row for row in valid_rows if row["status"] == "empty"
    ]
    hit_count = sum(
        1 for row in valid_rows if row["hit_at_5"] == 1.0
    )
    hit_valid = hit_count / len(valid_rows) if valid_rows else None
    hit_planned = hit_count / planned if planned else None

    graded_planned_rows = [
        row for row in rows if row["pool_fully_graded"]
    ]
    graded_valid_rows = [
        row for row in valid_rows if row["pool_fully_graded"]
    ]
    graded_recall = [
        float(row["recall_at_5"])
        for row in graded_valid_rows
        if row["recall_at_5"] is not None
    ]
    graded_ndcg = [
        float(row["ndcg_at_5"])
        for row in graded_valid_rows
        if row["ndcg_at_5"] is not None
    ]
    graded_hit_count = sum(
        1 for row in graded_valid_rows if row["hit_at_5"] == 1.0
    )
    empty_relevant_pool_ids = sorted(
        row["question_id"]
        for row in graded_valid_rows
        if row["empty_relevant_pool"] is True
    )
    zero_ideal_ids = sorted(
        row["question_id"]
        for row in graded_valid_rows
        if row["zero_ideal_dcg"] is True
    )
    graded = {
        "covered_planned": len(graded_planned_rows),
        "covered_valid": len(graded_valid_rows),
        "ungraded_planned_count": planned - len(graded_planned_rows),
        "coverage_of_valid": (
            len(graded_valid_rows) / len(valid_rows)
            if valid_rows
            else None
        ),
        "valid_with_relevant_pool": sum(
            1
            for row in graded_valid_rows
            if row["empty_relevant_pool"] is False
        ),
        "empty_relevant_pool_count": len(empty_relevant_pool_ids),
        "empty_relevant_pool_ids": empty_relevant_pool_ids,
        "zero_ideal_dcg_count": len(zero_ideal_ids),
        "zero_ideal_dcg_ids": zero_ideal_ids,
        "hit_count": graded_hit_count,
        "hit_at_5_valid": (
            graded_hit_count / len(graded_valid_rows)
            if graded_valid_rows
            else None
        ),
        "recall_at_5_valid": _mean_or_none(graded_recall),
        "ndcg_at_5_valid": _mean_or_none(graded_ndcg),
    }

    errors = [
        {
            "question_id": row["question_id"],
            "type": (row.get("error") or {}).get("type"),
            "message": (row.get("error") or {}).get("message"),
        }
        for row in error_rows
    ]
    status_counts = {
        "ok": sum(1 for row in rows if row["status"] == "ok"),
        "empty": len(empty_rows),
        "error": len(error_rows),
    }
    return {
        "method": method,
        "version": version,
        "group": group,
        "planned_denominator": planned,
        "valid_denominator": len(valid_rows),
        "error_count": len(error_rows),
        "error_ids": sorted(row["question_id"] for row in error_rows),
        "errors": errors,
        "empty_result_count": len(empty_rows),
        "empty_result_ids": sorted(
            row["question_id"] for row in empty_rows
        ),
        "hit_count": hit_count,
        "hit_at_5_valid": hit_valid,
        "hit_at_5_planned": hit_planned,
        "status_counts": status_counts,
        "graded": graded,
    }


def _paired_summary(
    *,
    rows_a: Sequence[Mapping[str, Any]],
    rows_b: Sequence[Mapping[str, Any]],
    group_summary_a: Mapping[str, Any],
    group_summary_b: Mapping[str, Any],
    planned_ids: Sequence[str],
) -> dict[str, Any]:
    by_a = {row["question_id"]: row for row in rows_a}
    by_b = {row["question_id"]: row for row in rows_b}
    questions: list[dict[str, Any]] = []
    paired_valid_ids: list[str] = []
    incomparable: list[dict[str, Any]] = []
    gained_ids: list[str] = []
    lost_ids: list[str] = []
    both_hit_ids: list[str] = []
    both_miss_ids: list[str] = []
    paired_graded_ids: list[str] = []

    for question_id in planned_ids:
        row_a = by_a[question_id]
        row_b = by_b[question_id]
        valid_pair = bool(row_a["valid"] and row_b["valid"])
        hit_a = row_a["hit_at_5"] if valid_pair else None
        hit_b = row_b["hit_at_5"] if valid_pair else None
        hit_delta = (
            float(hit_b) - float(hit_a) if valid_pair else None
        )
        recall_a = row_a["recall_at_5"] if valid_pair else None
        recall_b = row_b["recall_at_5"] if valid_pair else None
        recall_delta = (
            float(recall_b) - float(recall_a)
            if valid_pair
            and recall_a is not None
            and recall_b is not None
            else None
        )
        ndcg_a = row_a["ndcg_at_5"] if valid_pair else None
        ndcg_b = row_b["ndcg_at_5"] if valid_pair else None
        ndcg_delta = (
            float(ndcg_b) - float(ndcg_a)
            if valid_pair
            and ndcg_a is not None
            and ndcg_b is not None
            else None
        )
        questions.append(
            {
                "question_id": question_id,
                "status_a": row_a["status"],
                "status_b": row_b["status"],
                "valid_pair": valid_pair,
                "hit_at_5_a": hit_a,
                "hit_at_5_b": hit_b,
                "hit_delta": hit_delta,
                "recall_at_5_a": recall_a,
                "recall_at_5_b": recall_b,
                "recall_delta": recall_delta,
                "ndcg_at_5_a": ndcg_a,
                "ndcg_at_5_b": ndcg_b,
                "ndcg_delta": ndcg_delta,
                "graded_pair": bool(
                    valid_pair
                    and row_a["pool_fully_graded"]
                    and row_b["pool_fully_graded"]
                ),
            }
        )
        if not valid_pair:
            incomparable.append(
                {
                    "question_id": question_id,
                    "status_a": row_a["status"],
                    "status_b": row_b["status"],
                }
            )
            continue
        paired_valid_ids.append(question_id)
        if row_a["hit_at_5"] == 0.0 and row_b["hit_at_5"] == 1.0:
            gained_ids.append(question_id)
        elif row_a["hit_at_5"] == 1.0 and row_b["hit_at_5"] == 0.0:
            lost_ids.append(question_id)
        elif row_a["hit_at_5"] == 1.0 and row_b["hit_at_5"] == 1.0:
            both_hit_ids.append(question_id)
        else:
            both_miss_ids.append(question_id)
        if row_a["pool_fully_graded"] and row_b["pool_fully_graded"]:
            paired_graded_ids.append(question_id)

    paired_valid_rows = [by_a[qid] for qid in paired_valid_ids]
    hit_a_paired = (
        sum(1 for row in paired_valid_rows if row["hit_at_5"] == 1.0)
        / len(paired_valid_rows)
        if paired_valid_rows
        else None
    )
    hit_b_paired = (
        sum(
            1
            for qid in paired_valid_ids
            if by_b[qid]["hit_at_5"] == 1.0
        )
        / len(paired_valid_rows)
        if paired_valid_rows
        else None
    )
    delta_paired = (
        (hit_b_paired - hit_a_paired) * 100
        if hit_a_paired is not None and hit_b_paired is not None
        else None
    )
    a_planned = group_summary_a["hit_at_5_planned"]
    b_planned = group_summary_b["hit_at_5_planned"]
    delta_planned = (
        (b_planned - a_planned) * 100
        if a_planned is not None and b_planned is not None
        else None
    )

    paired_graded_rows = [by_a[qid] for qid in paired_graded_ids]
    recall_a = _mean_or_none(
        [float(by_a[qid]["recall_at_5"]) for qid in paired_graded_ids]
    )
    recall_b = _mean_or_none(
        [float(by_b[qid]["recall_at_5"]) for qid in paired_graded_ids]
    )
    ndcg_a = _mean_or_none(
        [float(by_a[qid]["ndcg_at_5"]) for qid in paired_graded_ids]
    )
    ndcg_b = _mean_or_none(
        [float(by_b[qid]["ndcg_at_5"]) for qid in paired_graded_ids]
    )
    graded = {
        "paired_valid_denominator": len(paired_graded_rows),
        "recall_at_5_a": recall_a,
        "recall_at_5_b": recall_b,
        "recall_at_5_delta": (
            recall_b - recall_a
            if recall_a is not None and recall_b is not None
            else None
        ),
        "ndcg_at_5_a": ndcg_a,
        "ndcg_at_5_b": ndcg_b,
        "ndcg_at_5_delta": (
            ndcg_b - ndcg_a
            if ndcg_a is not None and ndcg_b is not None
            else None
        ),
    }
    return {
        "groups": [GROUP_A, GROUP_B],
        "planned_denominator": len(planned_ids),
        "paired_valid_denominator": len(paired_valid_ids),
        "paired_planned_denominator": len(planned_ids),
        "hit_at_5_a_paired_valid": hit_a_paired,
        "hit_at_5_b_paired_valid": hit_b_paired,
        "hit_at_5_delta_valid_pp": delta_paired,
        "hit_at_5_a_planned": a_planned,
        "hit_at_5_b_planned": b_planned,
        "hit_at_5_delta_planned_pp": delta_planned,
        "gained_ids": gained_ids,
        "lost_ids": lost_ids,
        "both_hit_ids": both_hit_ids,
        "both_miss_ids": both_miss_ids,
        "incomparable_ids": [
            entry["question_id"] for entry in incomparable
        ],
        "incomparable": incomparable,
        "graded": graded,
        "questions": questions,
    }


def _parse_group_list(groups: Sequence[str]) -> tuple[str, ...]:
    normalized: list[str] = []
    for group in groups:
        value = str(group).strip()
        if not value:
            continue
        if value not in VALID_GROUPS:
            raise ValueError(f"不支持的查询组：{value}；仅支持 A、B")
        if value in normalized:
            raise ValueError(f"查询组重复：{value}")
        normalized.append(value)
    if not normalized:
        raise ValueError("至少需要一个查询组")
    return tuple(normalized)


def _parse_method_list(methods: Sequence[str]) -> tuple[str, ...]:
    normalized: list[str] = []
    for method in methods:
        value = str(method).strip()
        if not value:
            continue
        if value in normalized:
            raise ValueError(f"检索方法重复：{value}")
        normalized.append(value)
    if not normalized:
        raise ValueError("至少需要一个检索方法")
    return tuple(normalized)


def _select_prediction_tasks(
    all_tasks: Sequence[PredictionTask],
    *,
    split: str,
    limit: int | None,
    question_ids: Sequence[str] | None,
) -> tuple[list[PredictionTask], dict[str, Any]]:
    """在当前划分内选择试跑/追踪子集；绝不跨划分选题。"""
    if limit is not None and question_ids is not None:
        raise ValueError("limit 与 question_ids 不能同时使用")
    requested: list[str] | None = None
    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit 必须是大于 0 的整数")
        selected = list(all_tasks)[:limit]
        mode = "limit"
    elif question_ids is not None:
        requested = [str(item).strip() for item in question_ids]
        if not requested or any(not item for item in requested):
            raise ValueError("question_ids 不能为空且不能包含空题号")
        duplicates = sorted(
            {
                item
                for item in requested
                if requested.count(item) > 1
            }
        )
        if duplicates:
            raise ValueError(
                "question_ids 存在重复项：" + "、".join(duplicates)
            )
        available = {task.question_id for task in all_tasks}
        unknown = [item for item in requested if item not in available]
        if unknown:
            raise ValueError(
                f"以下题号不在当前 split={split} 的计划题中："
                + "、".join(unknown)
            )
        requested_set = set(requested)
        selected = [
            task for task in all_tasks if task.question_id in requested_set
        ]
        mode = "question_ids"
    else:
        selected = list(all_tasks)
        mode = "full"

    selected_ids = {task.question_id for task in selected}
    deferred_ids = [
        task.question_id
        for task in all_tasks
        if task.question_id not in selected_ids
    ]
    selection = {
        "mode": mode,
        "limit": limit,
        "requested_question_ids": requested,
        "split_question_count": len(all_tasks),
        "selected_question_count": len(selected),
        "selected_question_ids": [task.question_id for task in selected],
        "deferred_split_question_ids": deferred_ids,
    }
    return selected, selection


def _compute_progress(
    *,
    planned_ids: Sequence[str],
    method_names: Sequence[str],
    group_names: Sequence[str],
    method_versions: Mapping[str, Mapping[str, str]],
    existing: Mapping[tuple[str, str, str], Mapping[str, Any]],
) -> dict[str, Any]:
    completed_ids = [
        question_id
        for question_id in planned_ids
        if all(
            (
                method_versions[method]["version"],
                group,
                question_id,
            )
            in existing
            for method in method_names
            for group in group_names
        )
    ]
    completed_set = set(completed_ids)
    remaining_ids = [
        question_id
        for question_id in planned_ids
        if question_id not in completed_set
    ]
    return {
        "selected_question_count": len(planned_ids),
        "completed_question_count": len(completed_ids),
        "completed_question_ids": completed_ids,
        "remaining_question_ids": remaining_ids,
    }


def run_retrieval_evaluation(
    *,
    questions_path: Path,
    split: str,
    run_dir: Path,
    methods: Sequence[str] = ("bm25",),
    groups: Sequence[str] = ("A", "B"),
    queries_path: Path | None = None,
    split_path: Path | None = DEFAULT_SPLIT_PATH,
    retrievers: Mapping[str, Any] | None = None,
    limit: int | None = None,
    question_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """先逐题保存预测，再读取标准答案评分，最后写出汇总。"""
    questions_path = Path(questions_path)
    run_dir = Path(run_dir)
    method_names = _parse_method_list(methods)
    group_names = _parse_group_list(groups)
    if not isinstance(split, str) or not split.strip():
        raise ValueError("split 不能为空")
    split = split.strip()

    all_tasks = load_prediction_tasks(
        questions_path,
        split=split,
        queries_path=queries_path,
        split_path=split_path,
    )
    tasks, selection = _select_prediction_tasks(
        all_tasks, split=split, limit=limit, question_ids=question_ids
    )
    planned_ids = [task.question_id for task in tasks]

    if retrievers is None:
        selected: dict[str, Any] = {}
        for method in method_names:
            if method == "bm25":
                selected[method] = Bm25Retriever()
            else:
                raise ValueError(
                    f"不支持的检索方法：{method}；当前支持 bm25"
                )
        retrievers = selected

    method_fingerprints: dict[str, dict[str, Any]] = {}
    method_versions: dict[str, dict[str, str]] = {}
    for method in method_names:
        if method not in retrievers:
            raise ValueError(f"缺少检索方法 {method} 的适配器")
        retriever = retrievers[method]
        if getattr(retriever, "method", method) != method:
            raise ValueError(
                f"检索器 {retriever.method} 与请求的方法 {method} 不一致"
            )
        if not callable(getattr(retriever, "fingerprint", None)):
            raise ValueError(f"检索方法 {method} 缺少 fingerprint()")
        if not callable(getattr(retriever, "retrieve", None)):
            raise ValueError(f"检索方法 {method} 缺少 retrieve()")
        fingerprint = retriever.fingerprint()
        if not isinstance(fingerprint, Mapping):
            raise ValueError(
                f"检索方法 {method} 的 fingerprint() 必须返回映射"
            )
        fingerprint = dict(fingerprint)
        version, digest = _compute_version(
            method, fingerprint, split, all_tasks
        )
        method_fingerprints[method] = fingerprint
        method_versions[method] = {
            "version": version,
            "digest": digest,
        }

    for group in group_names:
        if group == GROUP_B:
            missing = [
                task.question_id for task in tasks if not task.query_b
            ]
            if missing:
                raise ValueError(
                    "以下题目缺少 B 组固定英文关键词或 query_b："
                    + ", ".join(missing)
                )

    run_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = run_dir / "predictions.jsonl"
    scores_path = run_dir / "scores.jsonl"
    summary_path = run_dir / "summary.json"
    manifest_path = run_dir / "manifest.json"

    existing, load_stats = _load_existing_predictions(predictions_path)
    initial_existing_count = len(existing)
    progress = _compute_progress(
        planned_ids=planned_ids,
        method_names=method_names,
        group_names=group_names,
        method_versions=method_versions,
        existing=existing,
    )
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "task": TASK_NAME,
        "split": split,
        "top_k": TOP_K,
        "methods": list(method_names),
        "groups": list(group_names),
        "questions_path": str(questions_path),
        "queries_path": str(queries_path) if queries_path else None,
        "questions_sha256": sha256_normalized_file(questions_path),
        "queries_sha256": (
            sha256_normalized_file(Path(queries_path))
            if queries_path
            else None
        ),
        "split_path": str(split_path) if split_path else None,
        "selection": selection,
        "planned_question_count": len(tasks),
        "planned_question_ids": planned_ids,
        "progress": progress,
        "versions": {
            method: {
                "version": method_versions[method]["version"],
                "digest": method_versions[method]["digest"],
                "fingerprint": method_fingerprints[method],
            }
            for method in method_names
        },
        "outputs": {
            "predictions": "predictions.jsonl",
            "scores": "scores.jsonl",
            "summary": "summary.json",
        },
    }
    _write_json(manifest_path, manifest)

    reused = 0
    executed = 0
    try:
        for method in method_names:
            version = method_versions[method]["version"]
            retriever = retrievers[method]
            for group in group_names:
                for task in tasks:
                    query = task.query_for_group(group)
                    key = (version, group, task.question_id)
                    if key in existing:
                        record = existing[key]
                        if (
                            record.get("method") != method
                            or record.get("query") != query
                        ):
                            raise ValueError(
                                "续跑记录与当前版本/组别/题号的查询不一致："
                                f"{version}/{group}/{task.question_id}"
                            )
                        reused += 1
                        continue
                    record = _predict_one(
                        retriever=retriever,
                        method=method,
                        version=version,
                        split=split,
                        group=group,
                        task=task,
                        query=query,
                    )
                    _append_jsonl(predictions_path, record)
                    existing[key] = record
                    executed += 1
    finally:
        manifest["progress"] = _compute_progress(
            planned_ids=planned_ids,
            method_names=method_names,
            group_names=group_names,
            method_versions=method_versions,
            existing=existing,
        )
        _write_json(manifest_path, manifest)
    progress = manifest["progress"]

    annotations = load_annotations(questions_path, planned_ids)

    score_entries: list[tuple[tuple[int, int, str], dict[str, Any]]] = []
    rows_by_method_group: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for method in method_names:
        method_order = method_names.index(method)
        version = method_versions[method]["version"]
        for group in group_names:
            group_order = group_names.index(group)
            group_rows: list[dict[str, Any]] = []
            for task in tasks:
                prediction = existing[(version, group, task.question_id)]
                score_row = _score_prediction(
                    prediction, annotations[task.question_id]
                )
                group_rows.append(score_row)
                score_entries.append(
                    (
                        (method_order, group_order, task.question_id),
                        score_row,
                    )
                )
            rows_by_method_group[(method, group)] = group_rows
    score_rows = [
        row
        for _, row in sorted(score_entries, key=lambda entry: entry[0])
    ]
    _write_jsonl(scores_path, score_rows)

    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "task": TASK_NAME,
        "split": split,
        "top_k": TOP_K,
        "groups": list(group_names),
        "selection": selection,
        "planned_questions": len(tasks),
        "planned_question_ids": planned_ids,
        "completed_question_ids": progress["completed_question_ids"],
        "remaining_question_ids": progress["remaining_question_ids"],
        "methods": {},
    }
    for method in method_names:
        version = method_versions[method]["version"]
        group_summaries: dict[str, Any] = {}
        for group in group_names:
            group_summaries[group] = _summarize_group(
                method=method,
                version=version,
                group=group,
                rows=rows_by_method_group[(method, group)],
            )
        paired = None
        if GROUP_A in group_names and GROUP_B in group_names:
            paired = _paired_summary(
                rows_a=rows_by_method_group[(method, GROUP_A)],
                rows_b=rows_by_method_group[(method, GROUP_B)],
                group_summary_a=group_summaries[GROUP_A],
                group_summary_b=group_summaries[GROUP_B],
                planned_ids=planned_ids,
            )
        summary["methods"][method] = {
            "method": method,
            "version": version,
            "version_digest": method_versions[method]["digest"],
            "fingerprint": method_fingerprints[method],
            "planned_questions": len(tasks),
            "groups": group_summaries,
            "paired": paired,
        }
    _write_json(summary_path, summary)

    manifest["resume"] = {
        "existing_records": initial_existing_count,
        "reused": reused,
        "executed": executed,
        **load_stats,
    }
    manifest["progress"] = _compute_progress(
        planned_ids=planned_ids,
        method_names=method_names,
        group_names=group_names,
        method_versions=method_versions,
        existing=existing,
    )
    _write_json(manifest_path, manifest)
    return summary


def _format_rate(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100:.2f}%"


def _format_pp(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value:+.2f} 个百分点"


def _format_delta_ratio_as_pp(value: float | None) -> str:
    if value is None:
        return "N/A"
    return _format_pp(value * 100)


def _format_ids(ids: Sequence[str]) -> str:
    return "、".join(ids) if ids else "无"


def format_retrieval_summary(summary: Mapping[str, Any]) -> str:
    lines = [
        f"检索评测完成：split={summary['split']}，"
        f"计划题数={summary['planned_questions']}，"
        f"Top-{summary['top_k']}"
    ]
    selection = summary.get("selection")
    if isinstance(selection, Mapping):
        if selection.get("mode") == "full":
            lines.append(
                f"  范围：全部 {selection['split_question_count']} 道 "
                f"{summary['split']} 题"
            )
        else:
            lines.append(
                f"  试跑范围：{selection['selected_question_count']}/"
                f"{selection['split_question_count']} 道 {summary['split']} 题"
                f"（模式 {selection['mode']}）；本划分未覆盖题号："
                f"{_format_ids(selection['deferred_split_question_ids'])}"
            )
    if (
        "completed_question_ids" in summary
        and "remaining_question_ids" in summary
    ):
        lines.append(
            f"  进度：已完成 {len(summary['completed_question_ids'])}/"
            f"{summary['planned_questions']} 题；本次剩余题号："
            f"{_format_ids(summary['remaining_question_ids'])}"
        )
    for method, method_summary in summary["methods"].items():
        lines.append(
            f"方法 {method}（版本 {method_summary['version']}）"
        )
        for group, group_summary in method_summary["groups"].items():
            lines.append(
                f"  {group} 组：命中 {group_summary['hit_count']}"
                f"/{group_summary['planned_denominator']}；"
                f"有效分母 {group_summary['valid_denominator']}；"
                f"计划分母 {group_summary['planned_denominator']}；"
                f"Hit@5（有效）{_format_rate(group_summary['hit_at_5_valid'])}；"
                f"Hit@5（计划）{_format_rate(group_summary['hit_at_5_planned'])}；"
                f"空结果 {group_summary['empty_result_count']}"
                f"（{_format_ids(group_summary['empty_result_ids'])}）；"
                f"异常 {group_summary['error_count']}"
            )
            if group_summary["error_ids"]:
                lines.append(
                    f"    异常题号：{_format_ids(group_summary['error_ids'])}"
                )
            graded = group_summary["graded"]
            if graded["covered_planned"]:
                lines.append(
                    f"    {group} 组池内指标：已完整分级 "
                    f"{graded['covered_planned']}/"
                    f"{group_summary['planned_denominator']} 题"
                    f"（有效 {graded['covered_valid']}）；"
                    f"池内 Recall@5（有效）"
                    f"{_format_rate(graded['recall_at_5_valid'])}；"
                    f"nDCG@5（有效）"
                    f"{_format_rate(graded['ndcg_at_5_valid'])}；"
                    f"空相关池 {graded['empty_relevant_pool_count']}；"
                    f"零理想收益 {graded['zero_ideal_dcg_count']}"
                )
            else:
                lines.append(
                    f"    {group} 组池内指标：无完整分级候选池（N/A）"
                )

        paired = method_summary.get("paired")
        if paired is not None:
            lines.append(
                f"  配对 A→B：有效配对 "
                f"{paired['paired_valid_denominator']}/"
                f"{paired['planned_denominator']} 题；"
                f"Hit@5 有效 {_format_rate(paired['hit_at_5_a_paired_valid'])}"
                f" → {_format_rate(paired['hit_at_5_b_paired_valid'])}"
                f"（{_format_pp(paired['hit_at_5_delta_valid_pp'])}）；"
                f"按计划 {_format_rate(paired['hit_at_5_a_planned'])}"
                f" → {_format_rate(paired['hit_at_5_b_planned'])}"
                f"（{_format_pp(paired['hit_at_5_delta_planned_pp'])}）"
            )
            lines.append(
                f"    好转：{_format_ids(paired['gained_ids'])}；"
                f"退步：{_format_ids(paired['lost_ids'])}；"
                f"持平命中：{_format_ids(paired['both_hit_ids'])}；"
                f"均未命中：{_format_ids(paired['both_miss_ids'])}；"
                f"不可比：{_format_ids(paired['incomparable_ids'])}"
            )
            graded_pair = paired["graded"]
            if graded_pair["paired_valid_denominator"]:
                lines.append(
                    f"    池内配对（{graded_pair['paired_valid_denominator']} 题）："
                    f"Recall@5 "
                    f"{_format_rate(graded_pair['recall_at_5_a'])} → "
                    f"{_format_rate(graded_pair['recall_at_5_b'])}"
                    f"（{_format_delta_ratio_as_pp(graded_pair['recall_at_5_delta'])}）；"
                    f"nDCG@5 "
                    f"{_format_rate(graded_pair['ndcg_at_5_a'])} → "
                    f"{_format_rate(graded_pair['ndcg_at_5_b'])}"
                    f"（{_format_delta_ratio_as_pp(graded_pair['ndcg_at_5_delta'])}）"
                )
    return "\n".join(lines)
