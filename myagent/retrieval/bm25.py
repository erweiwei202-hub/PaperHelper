"""基于 SQLite FTS5 的 BM25 索引与检索。"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from myagent.corpus.chunk_store import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_STORE_MANIFEST_PATH,
    load_chunk_records,
    sha256_normalized_file,
    validate_chunk_records,
)
from myagent.corpus.chunking import (
    DEFAULT_CONFIG_PATH as DEFAULT_CHUNK_CONFIG_PATH,
    load_chunking_policy,
)
from myagent.corpus.catalog import (
    DEFAULT_METADATA_PATH,
    DEFAULT_TEXT_DIR,
    PROJECT_ROOT,
    display_path,
    load_metadata,
)


CJK_START = "\u4e00"
CJK_END = "\u9fff"
SCHEMA_VERSION = 1
TASK_NAME = "D02 T07"
METHOD = "bm25"
INDEX_BACKEND = "sqlite_fts5"

DEFAULT_BM25_CONFIG_PATH = PROJECT_ROOT / "configs" / "bm25.json"
DEFAULT_BM25_INDEX_PATH = PROJECT_ROOT / "corpus" / "bm25.sqlite"
DEFAULT_BM25_MANIFEST_PATH = PROJECT_ROOT / "corpus" / "bm25_manifest.json"

EXPECTED_BM25_PARAMETERS = {
    "implementation": "sqlite_fts5_bm25",
    "k1": 1.2,
    "b": 0.75,
    "idf_floor": 1e-6,
}
EXPECTED_TIE_BREAKING = ["score desc", "chunk_id asc"]


@dataclass(frozen=True)
class Bm25Config:
    schema_version: int
    method: str
    index_backend: str
    tokenizer_name: str
    remove_diacritics: int
    default_top_k: int
    raw: dict[str, Any]
    sha256: str

    @property
    def tokenize_options(self) -> dict[str, bool]:
        return {"remove_diacritics": bool(self.remove_diacritics)}


def _strip_diacritics(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(
        char for char in normalized if not unicodedata.combining(char)
    )


def tokenize_query(
    query: str,
    *,
    remove_diacritics: bool = True,
    deduplicate: bool = True,
) -> list[str]:
    if not isinstance(query, str):
        raise ValueError("检索词必须是字符串")
    text = query.lower()
    if remove_diacritics:
        text = _strip_diacritics(text)

    raw_tokens: list[str] = []
    buffer: list[str] = []
    buffer_kind: str | None = None

    def flush() -> None:
        nonlocal buffer, buffer_kind
        if buffer:
            raw_tokens.append("".join(buffer))
            buffer = []
            buffer_kind = None

    for char in text:
        if CJK_START <= char <= CJK_END:
            kind = "cjk"
        elif char.isalnum():
            kind = "word"
        else:
            kind = None
        if kind is None:
            flush()
            continue
        if buffer_kind is not None and kind != buffer_kind:
            flush()
        buffer.append(char)
        buffer_kind = kind
    flush()

    if not deduplicate:
        return raw_tokens
    tokens: list[str] = []
    seen: set[str] = set()
    for token in raw_tokens:
        if token not in seen:
            seen.add(token)
            tokens.append(token)
    return tokens


def compose_fts5_query(tokens: list[str] | tuple[str, ...]) -> str:
    if not tokens:
        raise ValueError("检索词不能为空：没有可检索的词元")
    return " OR ".join(f'"{token}"' for token in tokens)


def _config_error(detail: str) -> ValueError:
    return ValueError(
        f"BM25 配置不兼容（incompatible）：{detail}；"
        "请检查 configs/bm25.json 后重新运行 "
        "`python -m myagent index --method bm25`。"
    )


def load_bm25_config(
    config_path: Path = DEFAULT_BM25_CONFIG_PATH,
) -> Bm25Config:
    config_path = Path(config_path)
    if not config_path.is_file():
        raise FileNotFoundError(f"BM25 配置文件不存在：{config_path}")
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise _config_error(f"不是合法 JSON（{error.msg}）") from error
    if not isinstance(payload, dict):
        raise _config_error("顶层必须是 JSON 对象")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise _config_error("schema_version 不受支持")
    if payload.get("method") != METHOD:
        raise _config_error("method 必须为 bm25")
    if payload.get("index_backend") != INDEX_BACKEND:
        raise _config_error("index_backend 必须为 sqlite_fts5")

    tokenizer = payload.get("tokenizer")
    if not isinstance(tokenizer, dict) or tokenizer.get("fts5") != "unicode61":
        raise _config_error("仅支持 SQLite FTS5 unicode61 分词器")
    remove_diacritics = tokenizer.get("remove_diacritics")
    if (
        isinstance(remove_diacritics, bool)
        or remove_diacritics not in (0, 1)
    ):
        raise _config_error("tokenizer.remove_diacritics 只能为 0 或 1")

    query_tokenizer = payload.get("query_tokenizer")
    if not isinstance(query_tokenizer, dict):
        raise _config_error("缺少 query_tokenizer")
    if query_tokenizer.get("case_fold") != "lower":
        raise _config_error("query_tokenizer.case_fold 只支持 lower")

    composition = payload.get("query_composition")
    if not isinstance(composition, dict):
        raise _config_error("缺少 query_composition")
    if (
        composition.get("deduplicate") is not True
        or composition.get("quote_tokens") is not True
        or composition.get("operator") != "OR"
    ):
        raise _config_error(
            "查询组合仅支持去重、逐词加双引号并以 OR 连接"
        )

    bm25 = payload.get("bm25")
    if not isinstance(bm25, dict):
        raise _config_error("缺少 bm25 参数说明")
    for key, expected in EXPECTED_BM25_PARAMETERS.items():
        if bm25.get(key) != expected:
            raise _config_error(
                f"bm25.{key} 必须为 {expected}（SQLite FTS5 bm25() 固定参数）"
            )

    score = payload.get("score")
    if not isinstance(score, dict):
        raise _config_error("缺少 score 说明")
    if (
        score.get("raw_direction") != "negative_is_better"
        or score.get("reported_direction") != "higher_is_better"
        or score.get("reported_formula") != "-bm25(chunks_fts)"
    ):
        raise _config_error(
            "score 必须记录 SQLite bm25() 负向原始分与取负后的正向分数"
        )

    if payload.get("tie_breaking") != EXPECTED_TIE_BREAKING:
        raise _config_error("tie_breaking 必须为 score desc, chunk_id asc")

    default_top_k = payload.get("default_top_k")
    if (
        isinstance(default_top_k, bool)
        or not isinstance(default_top_k, int)
        or default_top_k < 1
    ):
        raise _config_error("default_top_k 必须是大于 0 的整数")

    return Bm25Config(
        schema_version=SCHEMA_VERSION,
        method=METHOD,
        index_backend=INDEX_BACKEND,
        tokenizer_name="unicode61",
        remove_diacritics=remove_diacritics,
        default_top_k=default_top_k,
        raw=payload,
        sha256=sha256_normalized_file(config_path),
    )


def _canonical_json(payload: Any) -> str:
    return json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def _load_chunk_store_manifest(path: Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"块库清单不存在：{path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"块库清单不是合法 JSON：{error.msg}") from error
    if not isinstance(payload, dict):
        raise ValueError("块库清单必须是 JSON 对象")
    for key in ("schema_version", "policy", "corpus", "store"):
        if key not in payload:
            raise ValueError(f"块库清单缺少 {key}")
    schema_version = payload.get("schema_version")
    if isinstance(schema_version, bool) or schema_version != SCHEMA_VERSION:
        raise ValueError("块库清单的 schema_version 不受支持")
    for key in ("policy", "corpus", "store"):
        if not isinstance(payload.get(key), dict):
            raise ValueError(f"块库清单的 {key} 必须是 JSON 对象")
    corpus = payload["corpus"]
    papers = corpus.get("papers")
    if not isinstance(papers, list):
        raise ValueError("块库清单的 corpus.papers 必须是 JSON 对象数组")
    seen_paper_ids: set[str] = set()
    for position, entry in enumerate(papers, start=1):
        if not isinstance(entry, dict):
            raise ValueError(
                f"块库清单的 corpus.papers 第 {position} 项必须是 JSON 对象"
            )
        paper_id = entry.get("paper_id")
        if not isinstance(paper_id, str) or not paper_id.strip():
            raise ValueError(
                f"块库清单的 corpus.papers 第 {position} 项缺少有效 paper_id"
            )
        normalized_paper_id = paper_id.strip()
        if normalized_paper_id in seen_paper_ids:
            raise ValueError(
                "块库清单的 corpus.papers 存在重复 paper_id："
                f"{normalized_paper_id}"
            )
        seen_paper_ids.add(normalized_paper_id)
    paper_count = corpus.get("paper_count")
    if (
        isinstance(paper_count, bool)
        or not isinstance(paper_count, int)
        or paper_count < 0
    ):
        raise ValueError("块库清单的 corpus.paper_count 必须是非负整数")
    if paper_count != len(papers):
        raise ValueError(
            "块库清单的 corpus.paper_count 与 papers 数量不一致："
            f"{paper_count} != {len(papers)}"
        )
    return payload


def _stale_chunk_store_error(detail: str) -> ValueError:
    return ValueError(
        f"BM25 索引已过期（stale）：块库已过期（{detail}）；"
        "请先运行 `python -m myagent chunks build`，再运行 "
        "`python -m myagent index --method bm25` 重建索引。"
    )


def _stale_index_error(detail: str) -> ValueError:
    return ValueError(
        f"BM25 索引已过期（stale）：{detail}；请运行 "
        "`python -m myagent index --method bm25` 重建索引。"
    )


def _incompatible_index_error(detail: str) -> ValueError:
    return ValueError(
        f"BM25 索引不兼容或已损坏（incompatible）：{detail}；"
        "请重新运行 `python -m myagent index --method bm25` 重建索引。"
    )


def _corpus_fingerprint(
    metadata_sha256: str, papers: Sequence[dict[str, Any]]
) -> str:
    payload = {
        "metadata_sha256": metadata_sha256,
        "papers": [
            {
                "paper_id": paper["paper_id"],
                "title": paper["title"],
                "text_sha256": paper["text_sha256"],
            }
            for paper in sorted(
                papers, key=lambda item: str(item["paper_id"])
            )
        ],
    }
    return hashlib.sha256(
        _canonical_json(payload).encode("utf-8")
    ).hexdigest()


def _verify_chunk_store_state(
    *,
    chunks_path: Path,
    chunks_manifest_path: Path,
    chunk_config_path: Path,
    metadata_path: Path,
    text_dir: Path,
) -> dict[str, Any]:
    chunks_path = Path(chunks_path)
    chunks_manifest_path = Path(chunks_manifest_path)
    chunk_config_path = Path(chunk_config_path)
    metadata_path = Path(metadata_path)
    text_dir = Path(text_dir)

    chunk_manifest = _load_chunk_store_manifest(chunks_manifest_path)
    if not chunks_path.is_file():
        raise FileNotFoundError(
            f"块文件不存在：{chunks_path}；请先运行 "
            "`python -m myagent chunks build`。"
        )
    chunks_text = chunks_path.read_text(encoding="utf-8")
    actual_chunks_sha = hashlib.sha256(
        chunks_text.encode("utf-8")
    ).hexdigest()
    if actual_chunks_sha != chunk_manifest["store"].get("chunks_sha256"):
        raise _stale_chunk_store_error(
            f"块文件摘要不一致（{display_path(chunks_path)}）"
        )
    actual_chunk_count = sum(
        1 for line in chunks_text.splitlines() if line.strip()
    )
    if actual_chunk_count != chunk_manifest["store"].get("chunk_count"):
        raise _stale_chunk_store_error("块文件实际块数与块库清单不一致")

    if not chunk_config_path.is_file():
        raise FileNotFoundError(f"分块配置文件不存在：{chunk_config_path}")
    current_chunk_config_sha = sha256_normalized_file(chunk_config_path)
    manifest_policy = chunk_manifest["policy"]
    if current_chunk_config_sha != manifest_policy.get("config_sha256"):
        raise _stale_chunk_store_error("分块配置已变化")
    policy = load_chunking_policy(chunk_config_path)
    policy_fields = {
        "policy_id": policy.policy_id,
        "method": policy.method,
        "window_size": policy.window_size,
        "overlap": policy.overlap,
        "step": policy.step,
    }
    for key, value in policy_fields.items():
        if manifest_policy.get(key) != value:
            raise _stale_chunk_store_error(
                f"分块参数 {key} 与块库清单不一致"
            )

    if not metadata_path.is_file():
        raise FileNotFoundError(f"论文元数据不存在：{metadata_path}")
    if not text_dir.is_dir():
        raise FileNotFoundError(f"TXT 目录不存在：{text_dir}")
    metadata_records = load_metadata(metadata_path)
    paper_ids = [str(record["paper_id"]).strip() for record in metadata_records]
    duplicates = sorted(
        paper_id for paper_id, count in Counter(paper_ids).items() if count > 1
    )
    if duplicates:
        raise ValueError(f"论文 ID 重复：{', '.join(duplicates)}")
    metadata_sha256 = sha256_normalized_file(metadata_path)

    record_by_id = {
        str(record["paper_id"]).strip(): record for record in metadata_records
    }
    sources: list[dict[str, Any]] = []
    for paper_id in sorted(record_by_id):
        txt_path = text_dir / f"{paper_id}.txt"
        exists = txt_path.is_file()
        text_sha256 = ""
        if exists:
            raw_text = txt_path.read_text(encoding="utf-8")
            text_sha256 = hashlib.sha256(
                raw_text.encode("utf-8")
            ).hexdigest()
        sources.append(
            {
                "paper_id": paper_id,
                "title": str(record_by_id[paper_id].get("title") or "").strip(),
                "text_sha256": text_sha256,
                "exists": exists,
            }
        )

    manifest_corpus = chunk_manifest["corpus"]
    manifest_papers = {
        str(entry["paper_id"]): entry
        for entry in manifest_corpus.get("papers", [])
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
    problems: list[str] = []
    if metadata_sha256 != manifest_corpus.get("metadata_sha256"):
        problems.append("元数据已变化")
    if missing_papers:
        problems.append(f"缺少论文：{', '.join(missing_papers)}")
    if added_papers:
        problems.append(f"新增论文：{', '.join(added_papers)}")
    if missing_text:
        problems.append(f"缺少 TXT：{', '.join(missing_text)}")
    if changed_text:
        problems.append(f"文本已变化：{', '.join(changed_text)}")
    current_fingerprint = _corpus_fingerprint(metadata_sha256, sources)
    if not problems and current_fingerprint != manifest_corpus.get(
        "fingerprint_sha256"
    ):
        problems.append("语料指纹不一致")
    if problems:
        raise _stale_chunk_store_error(
            "语料发生变化（" + "；".join(problems) + "）"
        )

    return {
        "chunk_manifest": chunk_manifest,
        "chunks_sha256": actual_chunks_sha,
        "chunk_count": actual_chunk_count,
        "paper_count": int(manifest_corpus.get("paper_count", 0)),
        "corpus_fingerprint_sha256": current_fingerprint,
        "chunking_config_sha256": current_chunk_config_sha,
        "store_manifest_sha256": sha256_normalized_file(chunks_manifest_path),
    }


def _verify_index_state(
    *,
    config_path: Path,
    index_path: Path,
    manifest_path: Path,
    chunks_path: Path,
    chunks_manifest_path: Path,
    chunk_config_path: Path,
    metadata_path: Path,
    text_dir: Path,
) -> dict[str, Any]:
    config = load_bm25_config(config_path)
    manifest = _load_index_manifest(manifest_path)
    config_info = manifest.get("config")
    corpus_info = manifest.get("corpus")
    index_info = manifest.get("index")
    if not (
        isinstance(config_info, dict)
        and isinstance(corpus_info, dict)
        and isinstance(index_info, dict)
    ):
        raise _incompatible_index_error("索引清单缺少 config/corpus/index")

    if config_info.get("sha256") != config.sha256:
        raise _stale_index_error(
            f"BM25 配置已变化（当前 {config.sha256} 与索引清单 "
            f"{config_info.get('sha256')} 不一致）"
        )

    state = _verify_chunk_store_state(
        chunks_path=chunks_path,
        chunks_manifest_path=chunks_manifest_path,
        chunk_config_path=chunk_config_path,
        metadata_path=metadata_path,
        text_dir=text_dir,
    )

    mismatches: list[str] = []
    for key in (
        "chunks_sha256",
        "corpus_fingerprint_sha256",
        "chunking_config_sha256",
        "store_manifest_sha256",
        "chunk_count",
        "paper_count",
    ):
        if corpus_info.get(key) != state[key]:
            mismatches.append(key)
    if mismatches:
        raise _stale_index_error(
            "索引与当前块库/语料指纹不一致（"
            + ", ".join(mismatches)
            + "）"
        )

    index_path = Path(index_path)
    if not index_path.is_file():
        raise FileNotFoundError(
            f"BM25 索引不存在：{index_path}；请先运行 "
            "`python -m myagent index --method bm25` 构建索引。"
        )

    try:
        connection = sqlite3.connect(index_path)
    except sqlite3.Error as error:
        raise _incompatible_index_error(
            f"无法打开 SQLite 索引：{error}"
        ) from error
    try:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type IN ('table', 'view')"
            ).fetchall()
        }
        for required in ("chunks", "chunks_fts", "index_meta"):
            if required not in tables:
                raise _incompatible_index_error(f"索引缺少表 {required}")
        fts_row = connection.execute(
            "SELECT sql FROM sqlite_master WHERE name = 'chunks_fts'"
        ).fetchone()
        fts_sql = str(fts_row[0]) if fts_row and fts_row[0] else ""
        if (
            "unicode61" not in fts_sql
            or f"remove_diacritics {config.remove_diacritics}" not in fts_sql
        ):
            raise _incompatible_index_error(
                "FTS5 表的分词器配置与当前 BM25 配置不一致"
            )

        try:
            meta = dict(
                connection.execute(
                    "SELECT key, value FROM index_meta"
                ).fetchall()
            )
        except sqlite3.Error as error:
            raise _incompatible_index_error(
                f"读取索引元数据失败：{error}"
            ) from error
        expected_meta = {
            "schema_version": str(SCHEMA_VERSION),
            "task": TASK_NAME,
            "method": METHOD,
            "index_backend": INDEX_BACKEND,
            "config_sha256": config.sha256,
            "chunks_sha256": state["chunks_sha256"],
            "corpus_fingerprint_sha256": state[
                "corpus_fingerprint_sha256"
            ],
            "index_fingerprint_sha256": index_info.get(
                "fingerprint_sha256"
            ),
            "row_count": str(state["chunk_count"]),
        }
        for key, value in expected_meta.items():
            if meta.get(key) != value:
                raise _incompatible_index_error(
                    f"index_meta.{key} 与索引清单不一致"
                )

        try:
            connection.execute(
                "INSERT INTO chunks_fts(chunks_fts) VALUES('integrity-check')"
            )
        except sqlite3.Error as error:
            raise _incompatible_index_error(
                f"FTS5 integrity-check 失败：{error}"
            ) from error

        actual_row_count = connection.execute(
            "SELECT COUNT(*) FROM chunks"
        ).fetchone()[0]
        if (
            actual_row_count != state["chunk_count"]
            or actual_row_count != index_info.get("row_count")
        ):
            raise _incompatible_index_error(
                "索引行数与索引清单或块库不一致"
            )
        expected_fingerprint = _compute_index_fingerprint(
            connection, config.sha256
        )
        if expected_fingerprint != index_info.get(
            "fingerprint_sha256"
        ):
            raise _incompatible_index_error(
                "索引内容指纹与索引清单不一致"
            )
    except sqlite3.Error as error:
        raise _incompatible_index_error(
            f"读取或校验 SQLite 索引失败：{error}"
        ) from error
    finally:
        connection.close()

    return {
        "config": config,
        "manifest": manifest,
        "state": state,
    }


def verify_chunk_store_state(
    *,
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    chunks_manifest_path: Path = DEFAULT_STORE_MANIFEST_PATH,
    chunk_config_path: Path = DEFAULT_CHUNK_CONFIG_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    text_dir: Path = DEFAULT_TEXT_DIR,
) -> dict[str, Any]:
    """公开块库与语料状态校验，供检索与本地诊断复用同一口径。"""
    return _verify_chunk_store_state(
        chunks_path=chunks_path,
        chunks_manifest_path=chunks_manifest_path,
        chunk_config_path=chunk_config_path,
        metadata_path=metadata_path,
        text_dir=text_dir,
    )


def verify_index_state(
    *,
    config_path: Path = DEFAULT_BM25_CONFIG_PATH,
    index_path: Path = DEFAULT_BM25_INDEX_PATH,
    manifest_path: Path = DEFAULT_BM25_MANIFEST_PATH,
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    chunks_manifest_path: Path = DEFAULT_STORE_MANIFEST_PATH,
    chunk_config_path: Path = DEFAULT_CHUNK_CONFIG_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    text_dir: Path = DEFAULT_TEXT_DIR,
) -> dict[str, Any]:
    """公开 BM25 索引校验，完整核对语料、块库、配置与索引指纹。"""
    return _verify_index_state(
        config_path=config_path,
        index_path=index_path,
        manifest_path=manifest_path,
        chunks_path=chunks_path,
        chunks_manifest_path=chunks_manifest_path,
        chunk_config_path=chunk_config_path,
        metadata_path=metadata_path,
        text_dir=text_dir,
    )


def _load_verified_chunk_records(
    chunks_path: Path, chunks_manifest_path: Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    chunks_path = Path(chunks_path)
    chunks_manifest_path = Path(chunks_manifest_path)
    chunk_manifest = _load_chunk_store_manifest(chunks_manifest_path)
    if not chunks_path.is_file():
        raise FileNotFoundError(f"块文件不存在：{chunks_path}")

    chunks_text = chunks_path.read_text(encoding="utf-8")
    actual_chunks_sha = hashlib.sha256(chunks_text.encode("utf-8")).hexdigest()
    expected_chunks_sha = chunk_manifest["store"].get("chunks_sha256")
    if actual_chunks_sha != expected_chunks_sha:
        raise ValueError(
            "BM25 索引已过期（stale）：块文件摘要与块库清单不一致"
            f"（{display_path(chunks_path)}）；请先运行 "
            "`python -m myagent chunks build`，再运行 "
            "`python -m myagent index --method bm25` 重建索引。"
        )

    records = load_chunk_records(chunks_path)
    validate_chunk_records(records)
    if len(records) != chunk_manifest["store"].get("chunk_count"):
        raise ValueError(
            "BM25 索引已过期（stale）：块文件实际块数与块库清单不一致；"
            "请先运行 `python -m myagent chunks build`，再运行 "
            "`python -m myagent index --method bm25` 重建索引。"
        )
    return records, chunk_manifest


def _compute_vocab_stats(connection: sqlite3.Connection) -> tuple[int, int]:
    connection.execute(
        "CREATE VIRTUAL TABLE fts5_vocab USING fts5vocab(chunks_fts, row)"
    )
    row = connection.execute(
        "SELECT COALESCE(SUM(cnt), 0), COUNT(*) FROM fts5_vocab"
    ).fetchone()
    connection.execute("DROP TABLE fts5_vocab")
    token_count = int(row[0]) if row else 0
    vocab_size = int(row[1]) if row else 0
    return token_count, vocab_size


def _database_rows_for_fingerprint(
    connection: sqlite3.Connection,
) -> list[dict[str, Any]]:
    rows = connection.execute(
        """
        SELECT rowid, chunk_id, chunk_index, paper_id, title, section,
               section_heading_line, line_start, line_end, char_start,
               char_end, text_sha256, text_chars, text
        FROM chunks
        ORDER BY rowid
        """
    ).fetchall()
    columns = (
        "rowid",
        "chunk_id",
        "chunk_index",
        "paper_id",
        "title",
        "section",
        "section_heading_line",
        "line_start",
        "line_end",
        "char_start",
        "char_end",
        "text_sha256",
        "text_chars",
        "text",
    )
    return [dict(zip(columns, row)) for row in rows]


def _compute_index_fingerprint(
    connection: sqlite3.Connection, config_sha256: str
) -> str:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "method": METHOD,
        "index_backend": INDEX_BACKEND,
        "config_sha256": config_sha256,
        "documents": _database_rows_for_fingerprint(connection),
    }
    return hashlib.sha256(
        _canonical_json(payload).encode("utf-8")
    ).hexdigest()


def _create_index_schema(
    connection: sqlite3.Connection, config: Bm25Config
) -> None:
    connection.executescript(
        f"""
        CREATE TABLE chunks (
            rowid INTEGER PRIMARY KEY,
            chunk_id TEXT NOT NULL UNIQUE,
            chunk_index INTEGER NOT NULL,
            paper_id TEXT NOT NULL,
            title TEXT NOT NULL,
            section TEXT NOT NULL,
            section_heading_line INTEGER,
            line_start INTEGER NOT NULL,
            line_end INTEGER NOT NULL,
            char_start INTEGER NOT NULL,
            char_end INTEGER NOT NULL,
            text_sha256 TEXT NOT NULL,
            text_chars INTEGER NOT NULL,
            text TEXT NOT NULL
        );
        CREATE VIRTUAL TABLE chunks_fts USING fts5(
            chunk_id UNINDEXED,
            text,
            content='chunks',
            content_rowid='rowid',
            tokenize='unicode61 remove_diacritics {config.remove_diacritics}'
        );
        CREATE TABLE index_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        """
    )


def _write_sqlite_index(
    temp_index_path: Path,
    records: Sequence[dict[str, Any]],
    config: Bm25Config,
    chunk_manifest: dict[str, Any],
) -> tuple[str, int, int, int]:
    ordered_records = sorted(records, key=lambda record: record["chunk_id"])
    connection = sqlite3.connect(temp_index_path)
    try:
        _create_index_schema(connection, config)
        rows = []
        for rowid, record in enumerate(ordered_records, start=1):
            rows.append(
                (
                    rowid,
                    record["chunk_id"],
                    record["chunk_index"],
                    record["paper_id"],
                    record["title"],
                    record["section"],
                    record.get("section_heading_line"),
                    record["line_start"],
                    record["line_end"],
                    record["char_start"],
                    record["char_end"],
                    record["text_sha256"],
                    len(record["text"]),
                    record["text"],
                )
            )
        connection.executemany(
            """
            INSERT INTO chunks(
                rowid, chunk_id, chunk_index, paper_id, title, section,
                section_heading_line, line_start, line_end, char_start,
                char_end, text_sha256, text_chars, text
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        connection.execute(
            """
            INSERT INTO chunks_fts(rowid, chunk_id, text)
            SELECT rowid, chunk_id, text FROM chunks
            """
        )
        fingerprint = _compute_index_fingerprint(connection, config.sha256)
        token_count, vocab_size = _compute_vocab_stats(connection)
        meta = {
            "schema_version": str(SCHEMA_VERSION),
            "task": TASK_NAME,
            "method": METHOD,
            "index_backend": INDEX_BACKEND,
            "sqlite_version": sqlite3.sqlite_version,
            "config_sha256": config.sha256,
            "chunks_sha256": chunk_manifest["store"]["chunks_sha256"],
            "corpus_fingerprint_sha256": chunk_manifest["corpus"][
                "fingerprint_sha256"
            ],
            "index_fingerprint_sha256": fingerprint,
            "row_count": str(len(ordered_records)),
        }
        connection.executemany(
            "INSERT INTO index_meta(key, value) VALUES (?, ?)",
            sorted(meta.items()),
        )
        connection.execute(
            "INSERT INTO chunks_fts(chunks_fts) VALUES('integrity-check')"
        )
        connection.commit()
    except sqlite3.Error as error:
        raise ValueError(f"SQLite FTS5 索引构建失败：{error}") from error
    finally:
        connection.close()
    return fingerprint, token_count, vocab_size, os.path.getsize(temp_index_path)


def _atomic_replace_files(
    entries: Sequence[tuple[Path, bytes]],
) -> None:
    temporary_files: list[tuple[Path, Path]] = []
    try:
        for destination, payload in entries:
            destination = Path(destination)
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


def build_bm25_index(
    *,
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    chunks_manifest_path: Path = DEFAULT_STORE_MANIFEST_PATH,
    chunk_config_path: Path = DEFAULT_CHUNK_CONFIG_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    text_dir: Path = DEFAULT_TEXT_DIR,
    config_path: Path = DEFAULT_BM25_CONFIG_PATH,
    index_path: Path = DEFAULT_BM25_INDEX_PATH,
    manifest_path: Path = DEFAULT_BM25_MANIFEST_PATH,
) -> dict[str, Any]:
    chunks_path = Path(chunks_path)
    chunks_manifest_path = Path(chunks_manifest_path)
    config_path = Path(config_path)
    index_path = Path(index_path)
    manifest_path = Path(manifest_path)
    if index_path.resolve() == manifest_path.resolve():
        raise ValueError("BM25 索引文件与清单文件不能是同一路径")

    config = load_bm25_config(config_path)
    _verify_chunk_store_state(
        chunks_path=chunks_path,
        chunks_manifest_path=chunks_manifest_path,
        chunk_config_path=chunk_config_path,
        metadata_path=metadata_path,
        text_dir=text_dir,
    )
    records, chunk_manifest = _load_verified_chunk_records(
        chunks_path, chunks_manifest_path
    )

    paper_chars: dict[str, int] = {}
    for record in records:
        paper_chars[record["paper_id"]] = max(
            paper_chars.get(record["paper_id"], 0), record["char_end"]
        )
    chunk_chars_total = sum(len(record["text"]) for record in records)
    chunk_chars_unique = sum(paper_chars.values())

    index_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_index_name = tempfile.mkstemp(
        prefix=f".{index_path.name}.",
        suffix=".tmp",
        dir=index_path.parent,
    )
    os.close(descriptor)
    temp_index_path = Path(temp_index_name)
    try:
        fingerprint, token_count, vocab_size, index_size = (
            _write_sqlite_index(
                temp_index_path, records, config, chunk_manifest
            )
        )
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "task": TASK_NAME,
            "method": METHOD,
            "index_backend": INDEX_BACKEND,
            "sqlite_version": sqlite3.sqlite_version,
            "config": {
                "path": display_path(config_path),
                "sha256": config.sha256,
                "tokenizer": config.raw["tokenizer"],
                "query_tokenizer": config.raw["query_tokenizer"],
                "query_composition": config.raw["query_composition"],
                "bm25": config.raw["bm25"],
                "score": config.raw["score"],
                "tie_breaking": config.raw["tie_breaking"],
                "default_top_k": config.default_top_k,
            },
            "corpus": {
                "chunks_path": display_path(chunks_path),
                "chunks_manifest_path": display_path(chunks_manifest_path),
                "chunking_config_path": display_path(chunk_config_path),
                "chunking_config_sha256": chunk_manifest["policy"][
                    "config_sha256"
                ],
                "chunks_sha256": chunk_manifest["store"]["chunks_sha256"],
                "store_manifest_sha256": sha256_normalized_file(
                    chunks_manifest_path
                ),
                "corpus_fingerprint_sha256": chunk_manifest["corpus"][
                    "fingerprint_sha256"
                ],
                "chunk_count": len(records),
                "paper_count": chunk_manifest["corpus"]["paper_count"],
                "chunk_chars_total": chunk_chars_total,
                "chunk_chars_unique": chunk_chars_unique,
                "overlap_chars": chunk_chars_total - chunk_chars_unique,
            },
            "index": {
                "row_count": len(records),
                "fingerprint_sha256": fingerprint,
                "index_size_bytes": index_size,
                "token_count": token_count,
                "vocab_size": vocab_size,
                "external_content": True,
                "tables": ["chunks", "chunks_fts", "index_meta"],
            },
        }
        manifest_bytes = (
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
        ).encode("utf-8")
        index_bytes = temp_index_path.read_bytes()
        _atomic_replace_files(
            [
                (index_path, index_bytes),
                (manifest_path, manifest_bytes),
            ]
        )
    finally:
        if temp_index_path.exists():
            temp_index_path.unlink()
    return manifest


def _load_index_manifest(path: Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"BM25 索引清单不存在：{path}；请先运行 "
            "`python -m myagent index --method bm25` 构建索引。"
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(
            "BM25 索引不兼容（incompatible）：索引清单不是合法 JSON；"
            "请重新运行 `python -m myagent index --method bm25`。"
        ) from error
    if not isinstance(payload, dict):
        raise ValueError(
            "BM25 索引不兼容（incompatible）：索引清单必须是 JSON 对象。"
        )
    if (
        payload.get("schema_version") != SCHEMA_VERSION
        or payload.get("method") != METHOD
        or payload.get("index_backend") != INDEX_BACKEND
    ):
        raise ValueError(
            "BM25 索引不兼容（incompatible）：schema_version、method 或 "
            "index_backend 不受支持；请重新运行 "
            "`python -m myagent index --method bm25`。"
        )
    return payload


def _make_snippet(text: str, matched_terms: Sequence[str], width: int = 320) -> str:
    if not matched_terms:
        snippet = text[:width]
        return snippet + ("…" if len(text) > width else "")
    folded_chars: list[str] = []
    folded_positions: list[int] = []
    for index, char in enumerate(text):
        folded = _strip_diacritics(char.lower())
        for folded_char in folded:
            folded_chars.append(folded_char)
            folded_positions.append(index)
    folded_text = "".join(folded_chars)
    match_positions = [
        folded_text.find(term.lower())
        for term in matched_terms
        if folded_text.find(term.lower()) >= 0
    ]
    if not match_positions:
        snippet = text[:width]
        return snippet + ("…" if len(text) > width else "")
    folded_first = min(match_positions)
    first = folded_positions[folded_first]
    start = max(0, first - width // 3)
    end = min(len(text), start + width)
    if end - start < width:
        start = max(0, end - width)
    snippet = text[start:end]
    if start > 0:
        snippet = "…" + snippet
    if end < len(text):
        snippet = snippet + "…"
    return snippet


def _matched_terms(
    text: str,
    query_tokens: Sequence[str],
    *,
    remove_diacritics: bool,
) -> list[str]:
    document_tokens = set(
        tokenize_query(text, remove_diacritics=remove_diacritics)
    )
    return [token for token in query_tokens if token in document_tokens]


def _source_path_map(
    chunk_manifest: dict[str, Any], text_dir: Path
) -> dict[str, str]:
    source_paths: dict[str, str] = {}
    for paper in chunk_manifest.get("corpus", {}).get("papers", []):
        paper_id = str(paper.get("paper_id", ""))
        if paper.get("text_path"):
            source_paths[paper_id] = str(paper["text_path"])
    for paper_id in chunk_manifest.get("corpus", {}).get("paper_ids", []):
        if paper_id not in source_paths:
            source_paths[paper_id] = display_path(
                Path(text_dir) / f"{paper_id}.txt"
            )
    return source_paths


def _run_fts5_query(
    connection: sqlite3.Connection, fts_query: str, limit: int
) -> list[tuple[Any, ...]]:
    return connection.execute(
        """
        SELECT c.chunk_id, c.paper_id, c.title, c.section,
               c.section_heading_line, c.line_start, c.line_end,
               c.char_start, c.char_end, c.text_sha256, c.text,
               bm25(chunks_fts) AS raw_score
        FROM chunks_fts
        JOIN chunks AS c ON c.rowid = chunks_fts.rowid
        WHERE chunks_fts MATCH ?
        ORDER BY bm25(chunks_fts) ASC, c.chunk_id ASC
        LIMIT ?
        """,
        (fts_query, limit),
    ).fetchall()


def search_bm25(
    query: str,
    *,
    limit: int | None = None,
    config_path: Path = DEFAULT_BM25_CONFIG_PATH,
    index_path: Path = DEFAULT_BM25_INDEX_PATH,
    manifest_path: Path = DEFAULT_BM25_MANIFEST_PATH,
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    chunks_manifest_path: Path = DEFAULT_STORE_MANIFEST_PATH,
    chunk_config_path: Path = DEFAULT_CHUNK_CONFIG_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    text_dir: Path = DEFAULT_TEXT_DIR,
) -> dict[str, Any]:
    if limit is None:
        limit = load_bm25_config(config_path).default_top_k
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("返回条数必须大于 0")

    config = load_bm25_config(config_path)
    tokens = tokenize_query(
        query, remove_diacritics=bool(config.remove_diacritics)
    )
    fts_query = compose_fts5_query(tokens)

    verified = _verify_index_state(
        config_path=config_path,
        index_path=index_path,
        manifest_path=manifest_path,
        chunks_path=chunks_path,
        chunks_manifest_path=chunks_manifest_path,
        chunk_config_path=chunk_config_path,
        metadata_path=metadata_path,
        text_dir=text_dir,
    )
    config = verified["config"]
    manifest = verified["manifest"]
    state = verified["state"]
    source_paths = _source_path_map(state["chunk_manifest"], text_dir)

    connection = sqlite3.connect(index_path)
    try:
        try:
            rows = _run_fts5_query(connection, fts_query, limit)
        except sqlite3.Error as error:
            raise ValueError(
                f"BM25 索引不兼容或已损坏（incompatible）：{error}；"
                "请重新运行 `python -m myagent index --method bm25`。"
            ) from error
    finally:
        connection.close()

    hits: list[dict[str, Any]] = []
    for rank, row in enumerate(rows, start=1):
        (
            chunk_id,
            paper_id,
            title,
            section,
            section_heading_line,
            line_start,
            line_end,
            char_start,
            char_end,
            text_sha256,
            text,
            raw_score,
        ) = row
        matched = _matched_terms(
            text,
            tokens,
            remove_diacritics=bool(config.remove_diacritics),
        )
        hits.append(
            {
                "rank": rank,
                "score": -float(raw_score),
                "raw_bm25": float(raw_score),
                "chunk_id": chunk_id,
                "paper_id": paper_id,
                "title": title,
                "section": section,
                "section_heading_line": section_heading_line,
                "line_start": line_start,
                "line_end": line_end,
                "char_start": char_start,
                "char_end": char_end,
                "text_sha256": text_sha256,
                "text_chars": len(text),
                "source_path": source_paths.get(
                    paper_id, str(Path(text_dir) / f"{paper_id}.txt")
                ),
                "text": text,
                "matched_terms": matched,
                "snippet": _make_snippet(text, matched),
            }
        )

    return {
        "query": query,
        "tokens": tokens,
        "fts_query": fts_query,
        "score_direction": {
            "raw": "negative_is_better",
            "reported": "higher_is_better",
        },
        "tie_breaking": manifest["config"]["tie_breaking"],
        "index_fingerprint_sha256": manifest["index"]["fingerprint_sha256"],
        "config_sha256": manifest["config"]["sha256"],
        "corpus_fingerprint_sha256": manifest["corpus"][
            "corpus_fingerprint_sha256"
        ],
        "hits": hits,
    }


def format_bm25_results(result: dict[str, Any]) -> str:
    lines = [
        f"BM25 检索：{result['query']}",
        f"词元：{', '.join(result['tokens'])}",
        f"FTS5 查询：{result['fts_query']}",
        "计分：score=-bm25(chunks_fts)，越高越相关；同分按 chunk_id 升序",
        f"索引指纹：{result['index_fingerprint_sha256']}",
    ]
    hits = result["hits"]
    if not hits:
        lines.append(f"未找到匹配结果：{result['query']}")
        return "\n".join(lines)

    blocks: list[str] = []
    for hit in hits:
        heading_line = hit.get("section_heading_line")
        if heading_line is None:
            section_label = f"{hit['section']}（无可靠标题行）"
        else:
            section_label = f"{hit['section']}（标题行 {heading_line}）"
        matched = (
            ", ".join(hit["matched_terms"])
            if hit["matched_terms"]
            else "（无）"
        )
        blocks.append(
            "\n".join(
                [
                    f"{hit['rank']}. score={hit['score']:.6f}（越高越相关）",
                    f"   chunk_id：{hit['chunk_id']}",
                    f"   论文：{hit['paper_id']}（{hit['title']}）",
                    f"   章节：{section_label}",
                    (
                        f"   来源：{hit['source_path']}（第 "
                        f"{hit['line_start']}-{hit['line_end']} 行；清洗字符 "
                        f"{hit['char_start']}-{hit['char_end']}）"
                    ),
                    f"   命中词：{matched}",
                    f"   正文节选：{hit['snippet']}",
                ]
            )
        )
    lines.append("")
    lines.append("\n\n".join(blocks))
    return "\n".join(lines)
