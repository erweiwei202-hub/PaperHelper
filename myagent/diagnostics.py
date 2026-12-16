"""本地语料与 BM25 索引可用性诊断：只读文件与清单，不调用模型。"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

from myagent.bm25 import (
    DEFAULT_BM25_CONFIG_PATH,
    DEFAULT_BM25_INDEX_PATH,
    DEFAULT_BM25_MANIFEST_PATH,
    load_bm25_config,
)
from myagent.chunk_store import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_STORE_MANIFEST_PATH,
    sha256_normalized_file,
)
from myagent.chunking import DEFAULT_CONFIG_PATH as DEFAULT_CHUNK_CONFIG_PATH
from myagent.corpus import DEFAULT_TEXT_DIR, display_path


def _sha256_text_file(path: Path) -> str:
    return hashlib.sha256(
        path.read_text(encoding="utf-8").encode("utf-8")
    ).hexdigest()


def _read_json_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("根节点必须是 JSON 对象")
    return payload


def infer_retriever_paths(retriever: Any) -> dict[str, Path]:
    """从 PaperRetriever 读取配置路径；注入的假检索器使用项目默认路径。"""
    defaults = {
        "chunks_path": DEFAULT_CHUNKS_PATH,
        "chunks_manifest_path": DEFAULT_STORE_MANIFEST_PATH,
        "bm25_index_path": DEFAULT_BM25_INDEX_PATH,
        "bm25_manifest_path": DEFAULT_BM25_MANIFEST_PATH,
        "chunk_config_path": DEFAULT_CHUNK_CONFIG_PATH,
        "bm25_config_path": DEFAULT_BM25_CONFIG_PATH,
        "text_dir": DEFAULT_TEXT_DIR,
    }
    mappings = {
        "chunks_path": "chunks_path",
        "chunks_manifest_path": "chunks_manifest_path",
        "bm25_index_path": "index_path",
        "bm25_manifest_path": "manifest_path",
        "chunk_config_path": "chunk_config_path",
        "bm25_config_path": "config_path",
        "text_dir": "text_dir",
    }
    resolved: dict[str, Path] = {}
    for key, attribute in mappings.items():
        value = getattr(retriever, attribute, None)
        resolved[key] = (
            Path(value) if isinstance(value, (str, Path)) else defaults[key]
        )
    return resolved


def _inspect_corpus(
    *,
    chunks_path: Path,
    chunks_manifest_path: Path,
    chunk_config_path: Path,
    text_dir: Path,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "available": False,
        "paper_count": 0,
        "chunk_count": 0,
        "fingerprint": None,
        "path": display_path(chunks_path),
        "reason": None,
        "chunks_sha256": None,
        "manifest_sha256": None,
    }
    if not chunks_path.is_file():
        result["reason"] = f"块文件不存在：{display_path(chunks_path)}"
        return result
    if not chunks_manifest_path.is_file():
        result["reason"] = (
            f"块库清单不存在：{display_path(chunks_manifest_path)}"
        )
        return result
    try:
        manifest = _read_json_object(chunks_manifest_path)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        result["reason"] = f"块库清单无法读取：{error}"
        return result
    corpus = manifest.get("corpus")
    store = manifest.get("store")
    policy = manifest.get("policy")
    if not (
        isinstance(corpus, dict)
        and isinstance(store, dict)
        and isinstance(policy, dict)
    ):
        result["reason"] = "块库清单缺少 corpus/store/policy"
        return result
    result["paper_count"] = int(corpus.get("paper_count", 0) or 0)
    result["chunk_count"] = int(store.get("chunk_count", 0) or 0)
    result["fingerprint"] = corpus.get("fingerprint_sha256")
    result["manifest_sha256"] = sha256_normalized_file(chunks_manifest_path)
    try:
        line_count = sum(
            1
            for line in chunks_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
        actual_chunks_sha = _sha256_text_file(chunks_path)
    except OSError as error:
        result["reason"] = f"读取块文件失败：{error}"
        return result
    result["chunks_sha256"] = actual_chunks_sha
    if int(manifest.get("schema_version", 0) or 0) != 1:
        result["reason"] = "块库清单 schema_version 不受支持"
        return result
    if line_count != result["chunk_count"]:
        result["reason"] = (
            f"块数与清单不一致（实际 {line_count}，清单 "
            f"{result['chunk_count']}）"
        )
        return result
    if actual_chunks_sha != store.get("chunks_sha256"):
        result["reason"] = "块文件内容与清单摘要不一致（已过期）"
        return result
    if not chunk_config_path.is_file():
        result["reason"] = (
            f"分块配置不存在：{display_path(chunk_config_path)}"
        )
        return result
    try:
        config_sha = sha256_normalized_file(chunk_config_path)
    except OSError as error:
        result["reason"] = f"分块配置无法读取：{error}"
        return result
    if config_sha != policy.get("config_sha256"):
        result["reason"] = "分块配置已变化（stale）"
        return result
    papers = corpus.get("papers")
    if not isinstance(papers, list) or not papers:
        result["reason"] = "块库清单没有论文记录"
        return result
    if not text_dir.is_dir():
        result["reason"] = (
            f"论文 TXT 目录不存在：{display_path(text_dir)}"
        )
        return result
    missing: list[str] = []
    changed: list[str] = []
    for paper in papers:
        if not isinstance(paper, dict):
            result["reason"] = "块库清单论文记录格式非法"
            return result
        paper_id = str(paper.get("paper_id", ""))
        text_path = text_dir / f"{paper_id}.txt"
        if not text_path.is_file():
            missing.append(paper_id)
            continue
        try:
            text_sha = _sha256_text_file(text_path)
        except OSError:
            missing.append(paper_id)
            continue
        if text_sha != paper.get("text_sha256"):
            changed.append(paper_id)
    if missing:
        result["reason"] = f"论文 TXT 缺失：{', '.join(missing[:5])}"
        return result
    if changed:
        result["reason"] = f"论文 TXT 已变化（stale）：{', '.join(changed[:5])}"
        return result
    result["available"] = True
    return result


def _inspect_index(
    *,
    corpus_status: dict[str, Any],
    bm25_index_path: Path,
    bm25_manifest_path: Path,
    bm25_config_path: Path,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "available": False,
        "row_count": 0,
        "fingerprint": None,
        "path": display_path(bm25_index_path),
        "reason": None,
    }
    if not bm25_index_path.is_file():
        result["reason"] = (
            f"BM25 索引不存在：{display_path(bm25_index_path)}"
        )
        return result
    if not bm25_manifest_path.is_file():
        result["reason"] = (
            f"BM25 索引清单不存在：{display_path(bm25_manifest_path)}"
        )
        return result
    try:
        manifest = _read_json_object(bm25_manifest_path)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        result["reason"] = f"BM25 索引清单无法读取：{error}"
        return result
    if (
        manifest.get("schema_version") != 1
        or manifest.get("method") != "bm25"
        or manifest.get("index_backend") != "sqlite_fts5"
    ):
        result["reason"] = "BM25 索引清单版本或后端不受支持"
        return result
    index_info = manifest.get("index")
    corpus_info = manifest.get("corpus")
    config_info = manifest.get("config")
    if not (
        isinstance(index_info, dict)
        and isinstance(corpus_info, dict)
        and isinstance(config_info, dict)
    ):
        result["reason"] = "BM25 索引清单缺少 config/corpus/index"
        return result
    result["row_count"] = int(index_info.get("row_count", 0) or 0)
    result["fingerprint"] = index_info.get("fingerprint_sha256")
    try:
        config = load_bm25_config(bm25_config_path)
    except (OSError, ValueError) as error:
        result["reason"] = f"BM25 配置不可用：{error}"
        return result
    if config.sha256 != config_info.get("sha256"):
        result["reason"] = "BM25 配置已变化（stale）"
        return result
    if (
        corpus_info.get("chunks_sha256") != corpus_status.get("chunks_sha256")
        and corpus_status.get("chunks_sha256") is not None
    ):
        result["reason"] = "BM25 索引与当前块文件摘要不一致（stale）"
        return result
    if (
        corpus_status.get("manifest_sha256") is not None
        and corpus_info.get("store_manifest_sha256")
        != corpus_status.get("manifest_sha256")
    ):
        result["reason"] = "BM25 索引与当前块库清单不一致（stale）"
        return result
    if (
        corpus_status.get("chunk_count")
        and corpus_info.get("chunk_count") != corpus_status.get("chunk_count")
    ):
        result["reason"] = "BM25 索引块数与当前块库不一致（stale）"
        return result
    try:
        connection = sqlite3.connect(bm25_index_path)
    except sqlite3.Error as error:
        result["reason"] = f"无法打开 SQLite 索引：{error}"
        return result
    try:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type IN ('table', 'view')"
            ).fetchall()
        }
        missing_tables = [
            name for name in ("chunks", "chunks_fts", "index_meta")
            if name not in tables
        ]
        if missing_tables:
            result["reason"] = (
                f"索引缺少表：{', '.join(missing_tables)}"
            )
            return result
        actual_rows = int(
            connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        )
    except sqlite3.Error as error:
        result["reason"] = f"读取 SQLite 索引失败：{error}"
        return result
    finally:
        connection.close()
    if actual_rows != result["row_count"]:
        result["reason"] = (
            f"索引行数与清单不一致（实际 {actual_rows}，清单 "
            f"{result['row_count']}）"
        )
        return result
    if not corpus_status.get("available"):
        result["reason"] = (
            "语料不可用："
            + str(corpus_status.get("reason") or "块库或论文原文缺失")
        )
        return result
    result["available"] = True
    return result


def inspect_corpus_status(
    *,
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    chunks_manifest_path: Path = DEFAULT_STORE_MANIFEST_PATH,
    bm25_index_path: Path = DEFAULT_BM25_INDEX_PATH,
    bm25_manifest_path: Path = DEFAULT_BM25_MANIFEST_PATH,
    chunk_config_path: Path = DEFAULT_CHUNK_CONFIG_PATH,
    bm25_config_path: Path = DEFAULT_BM25_CONFIG_PATH,
    text_dir: Path = DEFAULT_TEXT_DIR,
) -> dict[str, Any]:
    """检查块库、论文原文与 BM25 索引是否可用于检索。"""
    chunks_path = Path(chunks_path)
    chunks_manifest_path = Path(chunks_manifest_path)
    bm25_index_path = Path(bm25_index_path)
    bm25_manifest_path = Path(bm25_manifest_path)
    chunk_config_path = Path(chunk_config_path)
    bm25_config_path = Path(bm25_config_path)
    text_dir = Path(text_dir)
    corpus_status = _inspect_corpus(
        chunks_path=chunks_path,
        chunks_manifest_path=chunks_manifest_path,
        chunk_config_path=chunk_config_path,
        text_dir=text_dir,
    )
    index_status = _inspect_index(
        corpus_status=corpus_status,
        bm25_index_path=bm25_index_path,
        bm25_manifest_path=bm25_manifest_path,
        bm25_config_path=bm25_config_path,
    )
    return {
        "corpus": {
            "available": corpus_status["available"],
            "paper_count": corpus_status["paper_count"],
            "chunk_count": corpus_status["chunk_count"],
            "fingerprint": corpus_status["fingerprint"],
            "path": corpus_status["path"],
            "reason": corpus_status["reason"],
        },
        "index": index_status,
    }


def format_corpus_status(status: dict[str, Any]) -> str:
    """把语料与索引可用性渲染为终端文本。"""
    corpus = status.get("corpus")
    index = status.get("index")
    lines: list[str] = []
    if not isinstance(corpus, dict):
        corpus = {"available": False, "reason": "缺少语料状态信息"}
    if not isinstance(index, dict):
        index = {"available": False, "reason": "缺少索引状态信息"}
    if corpus.get("available"):
        lines.append(
            "语料状态：可用（"
            f"{corpus.get('paper_count', 0)} 篇论文，"
            f"{corpus.get('chunk_count', 0)} 块，"
            f"指纹 {corpus.get('fingerprint') or '未知'}）；"
            f"路径：{corpus.get('path', 'corpus/chunks.jsonl')}"
        )
    else:
        lines.append(
            "语料状态：不可用（"
            f"{corpus.get('reason') or '原因未知'}）；"
            f"路径：{corpus.get('path', 'corpus/chunks.jsonl')}"
        )
    if index.get("available"):
        lines.append(
            "索引状态：可用（BM25 / SQLite FTS5，"
            f"{index.get('row_count', 0)} 行，"
            f"指纹 {index.get('fingerprint') or '未知'}）；"
            f"路径：{index.get('path', 'corpus/bm25.sqlite')}"
        )
    else:
        lines.append(
            "索引状态：不可用（"
            f"{index.get('reason') or '原因未知'}）；"
            f"路径：{index.get('path', 'corpus/bm25.sqlite')}"
        )
    return "\n".join(lines)
