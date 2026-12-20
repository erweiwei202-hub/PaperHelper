"""论文向量召回与 BM25 倒数排名融合。"""

from pathlib import Path

from myagent.bge import BgeEncoder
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

    def __init__(self, directory: Path, store_options: dict):
        records, version = snapshot(store_options)
        self.index = load_index(directory, version)
        self.chunks = {row["chunk_id"]: row for row in records}
        self.encoder = BgeEncoder()
        self.store_options = store_options
        self.corpus = version["corpus"]

    def search(self, query: str, *, bm25_options: dict | None = None) -> list[dict]:
        encoded = self.encoder.encode([self.encoder.tokenize(query)])
        dense = self.index.search(encoded[0], limit=CANDIDATES)
        if bm25_options is None:
            hits = [
                {"chunk_id": key, "score": score, "ranks": {"dense": rank}}
                for rank, (key, score) in enumerate(dense, start=1)
            ]
        else:
            options = self.store_options
            result = search_bm25(
                query, limit=CANDIDATES,
                chunks_path=options["chunks_path"],
                chunks_manifest_path=options["manifest_path"],
                chunk_config_path=options["config_path"],
                metadata_path=options["metadata_path"],
                text_dir=options["text_dir"],
                **bm25_options,
            )
            if result["corpus_fingerprint_sha256"] != self.corpus:
                raise ValueError("两路语料版本不一致，请重新加载索引")
            hits = reciprocal_rank_fusion(
                [key for key, _ in dense], [hit["chunk_id"] for hit in result["hits"]]
            )
        return [
            {**self.chunks[hit["chunk_id"]], **hit, "rank": rank}
            for rank, hit in enumerate(hits, start=1)
        ]
