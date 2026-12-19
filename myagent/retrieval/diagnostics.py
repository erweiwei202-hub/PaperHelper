"""本地语料与 BM25 索引可用性诊断：复用 BM25 校验，只读文件与清单。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from myagent.retrieval.bm25 import (
    DEFAULT_BM25_CONFIG_PATH,
    DEFAULT_BM25_INDEX_PATH,
    DEFAULT_BM25_MANIFEST_PATH,
    verify_chunk_store_state,
    verify_index_state,
)
from myagent.corpus.chunk_store import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_STORE_MANIFEST_PATH,
)
from myagent.corpus.chunking import DEFAULT_CONFIG_PATH as DEFAULT_CHUNK_CONFIG_PATH
from myagent.corpus.catalog import (
    DEFAULT_METADATA_PATH,
    DEFAULT_TEXT_DIR,
    display_path,
)


def infer_retriever_paths(retriever: Any) -> dict[str, Path]:
    """从 PaperRetriever 读取配置路径；注入的假检索器使用项目默认路径。"""
    defaults = {
        "chunks_path": DEFAULT_CHUNKS_PATH,
        "chunks_manifest_path": DEFAULT_STORE_MANIFEST_PATH,
        "bm25_index_path": DEFAULT_BM25_INDEX_PATH,
        "bm25_manifest_path": DEFAULT_BM25_MANIFEST_PATH,
        "chunk_config_path": DEFAULT_CHUNK_CONFIG_PATH,
        "bm25_config_path": DEFAULT_BM25_CONFIG_PATH,
        "metadata_path": DEFAULT_METADATA_PATH,
        "text_dir": DEFAULT_TEXT_DIR,
    }
    mappings = {
        "chunks_path": "chunks_path",
        "chunks_manifest_path": "chunks_manifest_path",
        "bm25_index_path": "index_path",
        "bm25_manifest_path": "manifest_path",
        "chunk_config_path": "chunk_config_path",
        "bm25_config_path": "config_path",
        "metadata_path": "metadata_path",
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
    metadata_path: Path,
    text_dir: Path,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "available": False,
        "paper_count": 0,
        "chunk_count": 0,
        "fingerprint": None,
        "path": display_path(chunks_path),
        "reason": None,
    }
    try:
        state = verify_chunk_store_state(
            chunks_path=chunks_path,
            chunks_manifest_path=chunks_manifest_path,
            chunk_config_path=chunk_config_path,
            metadata_path=metadata_path,
            text_dir=text_dir,
        )
    except (OSError, ValueError) as error:
        result["reason"] = str(error) or "块库与语料校验失败"
        return result
    result["available"] = True
    result["paper_count"] = int(state["paper_count"])
    result["chunk_count"] = int(state["chunk_count"])
    result["fingerprint"] = state["corpus_fingerprint_sha256"]
    return result


def _inspect_index(
    *,
    corpus_status: dict[str, Any],
    chunks_path: Path,
    chunks_manifest_path: Path,
    chunk_config_path: Path,
    metadata_path: Path,
    text_dir: Path,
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
    if not corpus_status.get("available"):
        result["reason"] = (
            "语料不可用："
            + str(corpus_status.get("reason") or "块库或论文原文缺失")
        )
        return result
    try:
        verified = verify_index_state(
            config_path=bm25_config_path,
            index_path=bm25_index_path,
            manifest_path=bm25_manifest_path,
            chunks_path=chunks_path,
            chunks_manifest_path=chunks_manifest_path,
            chunk_config_path=chunk_config_path,
            metadata_path=metadata_path,
            text_dir=text_dir,
        )
    except (OSError, ValueError) as error:
        result["reason"] = str(error) or "BM25 索引校验失败"
        return result
    index_info = verified["manifest"].get("index", {})
    result["available"] = True
    result["row_count"] = int(index_info.get("row_count", 0) or 0)
    result["fingerprint"] = index_info.get("fingerprint_sha256")
    return result


def inspect_corpus_status(
    *,
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    chunks_manifest_path: Path = DEFAULT_STORE_MANIFEST_PATH,
    bm25_index_path: Path = DEFAULT_BM25_INDEX_PATH,
    bm25_manifest_path: Path = DEFAULT_BM25_MANIFEST_PATH,
    chunk_config_path: Path = DEFAULT_CHUNK_CONFIG_PATH,
    bm25_config_path: Path = DEFAULT_BM25_CONFIG_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    text_dir: Path = DEFAULT_TEXT_DIR,
) -> dict[str, Any]:
    """检查元数据、论文集合、块库与 BM25 索引是否可用于检索。"""
    chunks_path = Path(chunks_path)
    chunks_manifest_path = Path(chunks_manifest_path)
    bm25_index_path = Path(bm25_index_path)
    bm25_manifest_path = Path(bm25_manifest_path)
    chunk_config_path = Path(chunk_config_path)
    bm25_config_path = Path(bm25_config_path)
    metadata_path = Path(metadata_path)
    text_dir = Path(text_dir)
    corpus_status = _inspect_corpus(
        chunks_path=chunks_path,
        chunks_manifest_path=chunks_manifest_path,
        chunk_config_path=chunk_config_path,
        metadata_path=metadata_path,
        text_dir=text_dir,
    )
    index_status = _inspect_index(
        corpus_status=corpus_status,
        chunks_path=chunks_path,
        chunks_manifest_path=chunks_manifest_path,
        chunk_config_path=chunk_config_path,
        metadata_path=metadata_path,
        text_dir=text_dir,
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
