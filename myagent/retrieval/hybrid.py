"""论文向量召回与 BM25 倒数排名融合。"""

import json
import time
from pathlib import Path
from typing import Any, Sequence

from myagent.retrieval.bge import MODEL_DIR, BgeEncoder
from myagent.retrieval.bm25 import search_bm25
from myagent.retrieval.vector_store import load_index, snapshot


CANDIDATES = 20
RRF_K = 60
TIE_BREAKING = "fusion_score desc; best channel rank asc; chunk_id asc"


def _first_unique_channel_entries(
    hits: Sequence[dict[str, Any]],
) -> tuple[list[tuple[int, dict[str, Any]]], dict[str, int]]:
    """按原始名次保留每路前 20 个不同块，并统计输入规模。"""
    seen: set[str] = set()
    used: list[tuple[int, dict[str, Any]]] = []
    unique_count = 0
    for raw_rank, hit in enumerate(hits, start=1):
        chunk_id = str(hit["chunk_id"])
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        unique_count += 1
        if len(used) < CANDIDATES:
            used.append((raw_rank, hit))
    return used, {
        "received": len(hits),
        "unique": unique_count,
        "used": len(used),
    }


def fuse_channel_results(
    dense_hits: Sequence[dict[str, Any]],
    bm25_hits: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """融合两路有序结果，同时保留完整并集、各处贡献和截断项。"""
    channels = {"dense": dense_hits, "bm25": bm25_hits}
    used_by_channel: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    channel_counts: dict[str, dict[str, int]] = {}
    union: dict[str, dict[str, Any]] = {}
    for source, hits in channels.items():
        used, counts = _first_unique_channel_entries(hits)
        used_by_channel[source] = used
        channel_counts[source] = counts
        for rank, hit in used:
            chunk_id = str(hit["chunk_id"])
            entry = union.setdefault(
                chunk_id,
                {
                    "chunk_id": chunk_id,
                    "fusion_score": 0.0,
                    "channel_ranks": {"dense": None, "bm25": None},
                    "channel_raw_scores": {"dense": None, "bm25": None},
                    "channel_contributions": {"dense": 0.0, "bm25": 0.0},
                    "ranks": {},
                },
            )
            entry["channel_ranks"][source] = rank
            entry["channel_raw_scores"][source] = float(hit["score"])
            entry["channel_contributions"][source] = 1 / (RRF_K + rank)
            entry["ranks"][source] = rank

    for entry in union.values():
        entry["fusion_score"] = sum(entry["channel_contributions"].values())
        present_ranks = [
            rank
            for rank in entry["channel_ranks"].values()
            if rank is not None
        ]
        entry["best_channel_rank"] = min(present_ranks)

    ordered = sorted(
        union.values(),
        key=lambda entry: (
            -entry["fusion_score"],
            entry["best_channel_rank"],
            entry["chunk_id"],
        ),
    )
    for fusion_rank, entry in enumerate(ordered, start=1):
        entry["fusion_rank"] = fusion_rank
        entry["retained_in_top20"] = fusion_rank <= CANDIDATES
    top20 = ordered[:CANDIDATES]
    truncated = ordered[CANDIDATES:]
    return {
        "top20": top20,
        "union": ordered,
        "truncated": truncated,
        "channel_counts": channel_counts,
        "rrf_k": RRF_K,
        "channel_limit": CANDIDATES,
        "tie_breaking": TIE_BREAKING,
    }


def reciprocal_rank_fusion(
    dense_ids: list[str],
    bm25_ids: list[str],
) -> list[dict[str, Any]]:
    """兼容旧调用：返回前 20 个融合块及其名次。"""
    trace = fuse_channel_results(
        [
            {"chunk_id": chunk_id, "score": 1.0}
            for chunk_id in dense_ids
        ],
        [
            {"chunk_id": chunk_id, "score": 1.0}
            for chunk_id in bm25_ids
        ],
    )
    return [
        {
            "chunk_id": entry["chunk_id"],
            "score": entry["fusion_score"],
            "ranks": entry["ranks"],
        }
        for entry in trace["top20"]
    ]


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
        """返回候选、融合轨迹和各阶段耗时，在线只编码当前查询。"""
        started = time.perf_counter()
        timings: dict[str, float] = {}
        dense: list[tuple[str, float]] = []
        dense_error: Exception | None = None
        hybrid = bm25_options is not None
        try:
            tokenize_started = time.perf_counter()
            query_tokens = self.encoder.tokenize(query)
            timings["query_tokenize_ms"] = (
                time.perf_counter() - tokenize_started
            ) * 1000
            encode_started = time.perf_counter()
            encoded = self.encoder.encode([query_tokens])
            timings["query_encode_ms"] = (
                time.perf_counter() - encode_started
            ) * 1000
            dense_started = time.perf_counter()
            dense = self.index.search(encoded[0], limit=CANDIDATES)
            timings["dense_search_ms"] = (
                time.perf_counter() - dense_started
            ) * 1000
        except Exception as error:
            if not hybrid:
                raise
            dense_error = error

        if not hybrid:
            hits = [
                {
                    "chunk_id": key,
                    "score": score,
                    "ranks": {"dense": rank},
                    "fusion_score": score,
                    "channel_ranks": {"dense": rank, "bm25": None},
                    "channel_raw_scores": {
                        "dense": float(score),
                        "bm25": None,
                    },
                    "channel_contributions": {
                        "dense": 0.0,
                        "bm25": 0.0,
                    },
                }
                for rank, (key, score) in enumerate(dense, start=1)
            ]
            timings["total_query_ms"] = (
                time.perf_counter() - started
            ) * 1000
            return {
                "hits": self._enrich(hits),
                "timings": timings,
                "status": "completed" if hits else "completed_empty",
                "channel_status": {
                    "dense": {
                        "status": "completed" if dense else "completed_empty",
                        "error_type": None,
                        "error": None,
                    }
                },
            }

        bm25_hits: list[dict[str, Any]] = []
        bm25_error: Exception | None = None
        try:
            options = self.store_options
            bm25_started = time.perf_counter()
            result = search_bm25(
                query,
                limit=CANDIDATES,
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
            bm25_hits = result["hits"]
        except Exception as error:
            bm25_error = error

        def channel_status(
            hits: list,
            error: Exception | None,
        ) -> dict[str, Any]:
            if error is not None:
                return {
                    "status": "failed",
                    "error_type": "execution_error",
                    "error": f"{type(error).__name__}: {error}",
                }
            return {
                "status": "completed" if hits else "completed_empty",
                "error_type": None,
                "error": None,
            }

        channel_statuses = {
            "dense": channel_status(dense, dense_error),
            "bm25": channel_status(bm25_hits, bm25_error),
        }
        if dense_error is not None and bm25_error is not None:
            raise RuntimeError(
                "Dense 与 BM25 两路检索均失败："
                f"Dense={dense_error}；BM25={bm25_error}"
            )
        fusion_started = time.perf_counter()
        trace = fuse_channel_results(
            [
                {"chunk_id": key, "score": score}
                for key, score in dense
            ],
            bm25_hits,
        )
        timings["fusion_ms"] = (
            time.perf_counter() - fusion_started
        ) * 1000
        timings["total_query_ms"] = (
            time.perf_counter() - started
        ) * 1000
        hits = [
            {
                **entry,
                "rank": entry["fusion_rank"],
                "score": entry["fusion_score"],
            }
            for entry in trace["top20"]
        ]
        degraded = dense_error is not None or bm25_error is not None
        if degraded:
            status = "completed_degraded"
        else:
            status = "completed" if hits else "completed_empty"
        return {
            "hits": self._enrich(hits),
            "timings": timings,
            "status": status,
            "channel_status": channel_statuses,
            "fusion": trace,
        }

    def _enrich(self, hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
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
        return enriched

    def search(self, query: str, *, bm25_options: dict | None = None) -> list[dict]:
        """兼容只关心候选的调用方。"""
        return self.search_timed(
            query,
            bm25_options=bm25_options,
        )["hits"]
