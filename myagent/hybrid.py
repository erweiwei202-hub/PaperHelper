"""论文向量召回与 BM25 倒数排名融合。"""

import json
import time
from pathlib import Path

from myagent.bge import MODEL_DIR, BgeEncoder
from myagent.bm25 import search_bm25
from myagent.vector_store import load_index, snapshot


CANDIDATES = 20
RRF_K = 60


def reciprocal_rank_fusion(dense_ids: list[str], bm25_ids: list[str]) -> list[dict]:
    """各路从 1 开始计名次，同一块在每路只计首次出现。"""
    ranks = {}
    for source, ids in (("dense", dense_ids), ("bm25", bm25_ids)):
        for rank, key in enumerate(ids[:CANDIDATES], start=1):
            ranks.setdefault(key, {}).setdefault(source, rank)
    hits = []
    for key, positions in ranks.items():
        score = sum(1 / (RRF_K + rank) for rank in positions.values())
        hits.append({"chunk_id": key, "score": score, "ranks": positions})
    return sorted(hits, key=lambda hit: (-hit["score"], hit["chunk_id"]))[:CANDIDATES]


class PaperRetriever:
    """一次加载块、索引和模型，供同一进程的多轮查询复用。"""

    def __init__(
        self,
        directory: Path,
        store_options: dict,
        *,
        model_dir: Path | None = None,
        encoder: BgeEncoder | None = None,
    ):
        load_started = time.perf_counter()
        snapshot_started = time.perf_counter()
        records, version = snapshot(store_options)
        snapshot_seconds = time.perf_counter() - snapshot_started
        index_started = time.perf_counter()
        self.index = load_index(directory, version)
        index_load_seconds = time.perf_counter() - index_started
        self.chunks = {row["chunk_id"]: row for row in records}
        manifest = json.loads(
            Path(store_options["manifest_path"]).read_text(encoding="utf-8")
        )
        self.source_paths = {
            str(paper["paper_id"]): str(paper.get("text_path", ""))
            for paper in manifest.get("corpus", {}).get("papers", [])
        }
        model_started = time.perf_counter()
        self.encoder = encoder or BgeEncoder(
            model_dir if model_dir is not None else MODEL_DIR
        )
        model_load_seconds = time.perf_counter() - model_started
        self.store_options = store_options
        self.corpus = version["corpus"]
        self.version = version
        self.load_timings_ms = {
            "chunk_store_check_ms": snapshot_seconds * 1000,
            "index_load_ms": index_load_seconds * 1000,
            "model_load_ms": model_load_seconds * 1000,
            "total_load_ms": (time.perf_counter() - load_started) * 1000,
        }

    def search_timed(
        self,
        query: str,
        *,
        bm25_options: dict | None = None,
    ) -> dict:
        """返回候选与各阶段耗时，在线只编码当前查询。"""
        started = time.perf_counter()
        tokenize_started = time.perf_counter()
        query_tokens = self.encoder.tokenize(query)
        tokenize_ms = (time.perf_counter() - tokenize_started) * 1000
        encode_started = time.perf_counter()
        encoded = self.encoder.encode([query_tokens])
        encode_ms = (time.perf_counter() - encode_started) * 1000
        dense_started = time.perf_counter()
        dense = self.index.search(encoded[0], limit=CANDIDATES)
        dense_ms = (time.perf_counter() - dense_started) * 1000
        timings = {
            "query_tokenize_ms": tokenize_ms,
            "query_encode_ms": encode_ms,
            "dense_search_ms": dense_ms,
        }
        if bm25_options is None:
            hits = [
                {"chunk_id": key, "score": score, "ranks": {"dense": rank}}
                for rank, (key, score) in enumerate(dense, start=1)
            ]
        else:
            options = self.store_options
            bm25_started = time.perf_counter()
            result = search_bm25(
                query, limit=CANDIDATES,
                chunks_path=options["chunks_path"],
                chunks_manifest_path=options["manifest_path"],
                chunk_config_path=options["config_path"],
                metadata_path=options["metadata_path"],
                text_dir=options["text_dir"],
                **bm25_options,
            )
            timings["bm25_search_ms"] = (
                time.perf_counter() - bm25_started
            ) * 1000
            if result["corpus_fingerprint_sha256"] != self.corpus:
                raise ValueError("两路语料版本不一致，请重新加载索引")
            fusion_started = time.perf_counter()
            hits = reciprocal_rank_fusion(
                [key for key, _ in dense], [hit["chunk_id"] for hit in result["hits"]]
            )
            timings["fusion_ms"] = (
                time.perf_counter() - fusion_started
            ) * 1000
        timings["total_query_ms"] = (time.perf_counter() - started) * 1000
        enriched = []
        for rank, hit in enumerate(hits, start=1):
            record = self.chunks[hit["chunk_id"]]
            text = record["text"]
            snippet = text[:320] + ("…" if len(text) > 320 else "")
            enriched.append(
                {
                    **record,
                    **hit,
                    "rank": rank,
                    "source_path": self.source_paths.get(
                        record["paper_id"], ""
                    ),
                    "text_chars": len(text),
                    "snippet": snippet,
                }
            )
        return {"hits": enriched, "timings": timings}

    def search(self, query: str, *, bm25_options: dict | None = None) -> list[dict]:
        """兼容只关心候选的调用方。"""
        return self.search_timed(
            query,
            bm25_options=bm25_options,
        )["hits"]
