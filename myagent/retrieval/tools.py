"""只读论文检索工具：复用 BM25 与稳定块回查。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from myagent.retrieval.bm25 import (
    DEFAULT_BM25_CONFIG_PATH,
    DEFAULT_BM25_INDEX_PATH,
    DEFAULT_BM25_MANIFEST_PATH,
    search_bm25,
)
from myagent.corpus.chunk_store import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_STORE_MANIFEST_PATH,
    lookup_chunk,
)
from myagent.corpus.chunking import DEFAULT_CONFIG_PATH as DEFAULT_CHUNK_CONFIG_PATH
from myagent.corpus.catalog import DEFAULT_METADATA_PATH, DEFAULT_TEXT_DIR


DEFAULT_TOP_K = 5
MAX_TOP_K = 5


def _validate_top_k(top_k: int) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise ValueError("top_k 必须是整数")
    if top_k < 1:
        raise ValueError("top_k 必须大于 0")
    if top_k > MAX_TOP_K:
        raise ValueError(f"top_k 不能超过 {MAX_TOP_K}")
    return top_k


def _normalize_hit(hit: Mapping[str, Any], rank: int) -> dict[str, Any]:
    required = (
        "chunk_id",
        "paper_id",
        "title",
        "section",
        "line_start",
        "line_end",
        "text",
        "score",
    )
    missing = [field for field in required if field not in hit]
    if missing:
        raise ValueError(f"BM25 命中缺少字段：{', '.join(missing)}")
    return {
        "rank": rank,
        "score": float(hit["score"]),
        "chunk_id": str(hit["chunk_id"]),
        "paper_id": str(hit["paper_id"]),
        "title": str(hit["title"]),
        "section": str(hit["section"]),
        "line_start": int(hit["line_start"]),
        "line_end": int(hit["line_end"]),
        "text": str(hit["text"]),
        "source_path": str(hit.get("source_path", "")),
    }


def search_papers(
    query: str,
    top_k: int = DEFAULT_TOP_K,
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
    """只读工具 search_papers：复用 SQLite FTS5 BM25 返回至多五块。"""
    top_k = _validate_top_k(top_k)
    if not isinstance(query, str) or not query.strip():
        raise ValueError("检索查询不能为空")
    result = search_bm25(
        query.strip(),
        limit=top_k,
        config_path=config_path,
        index_path=index_path,
        manifest_path=manifest_path,
        chunks_path=chunks_path,
        chunks_manifest_path=chunks_manifest_path,
        chunk_config_path=chunk_config_path,
        metadata_path=metadata_path,
        text_dir=text_dir,
    )
    hits = [
        _normalize_hit(hit, position)
        for position, hit in enumerate(result["hits"][:top_k], start=1)
    ]
    return {
        "tool": "search_papers",
        "query": result["query"],
        "top_k": top_k,
        "index_fingerprint_sha256": result.get("index_fingerprint_sha256"),
        "hits": hits,
    }


def retrieve_chunk(
    chunk_id: str,
    *,
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    manifest_path: Path = DEFAULT_STORE_MANIFEST_PATH,
) -> dict[str, Any]:
    """只读工具 retrieve_chunk：按稳定块 ID 回查论文与原始行。"""
    if not isinstance(chunk_id, str) or not chunk_id.strip():
        raise ValueError("块 ID 不能为空")
    return lookup_chunk(
        chunk_id.strip(),
        chunks_path=chunks_path,
        manifest_path=manifest_path,
    )


class PaperRetriever:
    """把现有 BM25 索引和块库适配为可注入的只读工具。"""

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

    def search_papers(
        self, query: str, top_k: int = DEFAULT_TOP_K
    ) -> dict[str, Any]:
        return search_papers(
            query,
            top_k,
            config_path=self.config_path,
            index_path=self.index_path,
            manifest_path=self.manifest_path,
            chunks_path=self.chunks_path,
            chunks_manifest_path=self.chunks_manifest_path,
            chunk_config_path=self.chunk_config_path,
            metadata_path=self.metadata_path,
            text_dir=self.text_dir,
        )

    def retrieve_chunk(self, chunk_id: str) -> dict[str, Any]:
        return retrieve_chunk(
            chunk_id,
            chunks_path=self.chunks_path,
            manifest_path=self.chunks_manifest_path,
        )
