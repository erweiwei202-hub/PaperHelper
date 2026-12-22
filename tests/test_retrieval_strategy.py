import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest


def fake_hit(
    rank: int,
    *,
    chunk_id: str | None = None,
    paper_id: str | None = None,
    score: float | None = None,
) -> dict[str, Any]:
    text = f"Evidence block {rank} for retrieval strategy tests."
    return {
        "rank": rank,
        "score": float(score if score is not None else 1.0 - rank * 0.01),
        "chunk_id": chunk_id or f"toy:{rank:02d}:l{rank}-{rank + 1}:c{rank * 10}-{rank * 10 + 10}",
        "paper_id": paper_id or ("selfrag" if rank <= 10 else "reflexion"),
        "title": f"Paper {rank}",
        "section": "1 INTRODUCTION",
        "line_start": rank,
        "line_end": rank + 1,
        "text": text,
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "text_chars": len(text),
        "source_path": "reference/corpus/papers/text/toy.txt",
        "ranks": {"dense": rank},
        "fusion_score": 1.0 - rank * 0.001,
        "channel_ranks": {"dense": rank, "bm25": rank},
    }


class FakeDenseRetriever:
    def __init__(
        self,
        hits: list[dict[str, Any]],
        *,
        status: str | None = None,
        channel_status: dict[str, Any] | None = None,
        fusion: dict[str, Any] | None = None,
    ) -> None:
        self.hits = copy.deepcopy(hits)
        self.status = status
        self.channel_status = copy.deepcopy(channel_status)
        self.fusion = copy.deepcopy(fusion)
        self.calls: list[dict[str, Any]] = []
        self.corpus = "f" * 64
        self.version = {
            "chunks": "a" * 64,
            "chunk_config": "b" * 64,
        }

    def search_timed(
        self, query: str, *, bm25_options: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "query": query,
                "bm25_options": copy.deepcopy(bm25_options),
            }
        )
        if self.status is not None:
            status = self.status
        else:
            status = "completed" if self.hits else "completed_empty"
        payload: dict[str, Any] = {
            "hits": copy.deepcopy(self.hits),
            "status": status,
            "timings": {"dense_search_ms": 1.5, "total_query_ms": 2.0},
        }
        if self.channel_status is not None:
            payload["channel_status"] = copy.deepcopy(self.channel_status)
        if self.fusion is not None:
            payload["fusion"] = copy.deepcopy(self.fusion)
        return payload


class FakeReranker:
    identity = {
        "model": "fake-reranker",
        "precision": "int8",
        "max_length": 1024,
        "batch_size": 1,
        "threads": 4,
        "score_semantics": "raw logits; higher is more relevant",
    }

    def __init__(self, scores: list[float] | None = None) -> None:
        self.scores = scores
        self.calls: list[list[dict[str, Any]]] = []

    def score_pairs(
        self, pairs: list[dict[str, Any]]
    ) -> dict[str, Any]:
        self.calls.append(copy.deepcopy(pairs))
        if self.scores is not None:
            scores = list(self.scores[: len(pairs)])
        else:
            scores = [float(position) for position in range(len(pairs))]
        return {
            "scores": scores,
            "actual_max_length": 64,
            "truncated_count": 0,
        }


def build_toy_store(tmp_path: Path) -> dict[str, Path]:
    from myagent.chunk_store import build_chunk_store

    metadata_path = tmp_path / "papers_meta.jsonl"
    metadata_path.write_text(
        "\n".join(
            json.dumps(
                {"paper_id": f"toy-{index:02d}", "title": f"Toy Paper {index:02d}"},
                ensure_ascii=False,
            )
            for index in range(20)
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    text_dir = tmp_path / "text"
    text_dir.mkdir()
    for index in range(20):
        (text_dir / f"toy-{index:02d}.txt").write_text(
            f"Retrieval evidence for toy paper {index:02d}.\n",
            encoding="utf-8",
            newline="\n",
        )
    chunk_config_path = tmp_path / "chunking.json"
    chunk_config_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "policy_id": "window_1000_200",
                "method": "window",
                "window_size": 1000,
                "overlap": 200,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    chunks_path = tmp_path / "store" / "chunks.jsonl"
    chunks_manifest_path = tmp_path / "store" / "manifest.json"
    build_chunk_store(
        metadata_path=metadata_path,
        text_dir=text_dir,
        config_path=chunk_config_path,
        chunks_path=chunks_path,
        manifest_path=chunks_manifest_path,
    )
    return {
        "metadata_path": metadata_path,
        "text_dir": text_dir,
        "chunk_config_path": chunk_config_path,
        "chunks_path": chunks_path,
        "chunks_manifest_path": chunks_manifest_path,
    }


def build_toy_dense_archive(
    store: dict[str, Path], dense_dir: Path
) -> None:
    from myagent.dense import DenseIndex
    from myagent.vector_store import _archive_payload, snapshot

    _, version = snapshot(
        {
            "chunks_path": store["chunks_path"],
            "manifest_path": store["chunks_manifest_path"],
            "config_path": store["chunk_config_path"],
            "metadata_path": store["metadata_path"],
            "text_dir": store["text_dir"],
        }
    )
    vectors = np.random.default_rng(20261222).normal(
        size=(len(version["chunk_ids"]), 1024)
    ).astype(np.float32)
    index = DenseIndex(version["chunk_ids"], vectors)
    payload, _ = _archive_payload(version, index)
    dense_dir.mkdir(parents=True, exist_ok=True)
    (dense_dir / "index.zip").write_bytes(payload)


def test_default_strategy_is_p1_dr_and_unknown_strategy_is_rejected() -> None:
    from myagent.retrieval_strategy import (
        DEFAULT_STRATEGY,
        STRATEGY_CHOICES,
        StrategyRetriever,
    )

    retriever = StrategyRetriever()

    assert DEFAULT_STRATEGY == "p1-dr"
    assert retriever.strategy == "p1-dr"
    assert retriever.strategy_label == "P1-DR"
    assert "p1-b" in STRATEGY_CHOICES
    assert "p1-dr" in STRATEGY_CHOICES
    with pytest.raises(ValueError, match="不支持的检索策略"):
        StrategyRetriever(strategy="p2-dev-best")


def test_p1_dr_reranks_twenty_candidates_without_changing_candidate_set() -> None:
    from myagent.retrieval_strategy import StrategyRetriever

    hits = [fake_hit(rank) for rank in range(1, 21)]
    dense = FakeDenseRetriever(hits)
    reranker = FakeReranker()
    retriever = StrategyRetriever(
        strategy="p1-dr",
        dense_retriever=dense,
        reranker=reranker,
    )

    result = retriever.search_papers("selfrag adaptive retrieval", top_k=5)

    assert result["strategy"] == "p1-dr"
    assert result["strategy_label"] == "P1-DR"
    assert result["status"] == "completed"
    assert result["candidate_depth"] == 20
    assert result["final_depth"] == 5
    assert len(result["candidates"]) == 20
    assert len(result["reranked_candidates"]) == 20
    assert len(result["hits"]) == 5
    assert dense.calls == [
        {"query": "selfrag adaptive retrieval", "bm25_options": None}
    ]
    assert len(reranker.calls) == 1
    assert len(reranker.calls[0]) == 20
    assert [pair["chunk_id"] for pair in reranker.calls[0]] == [
        hit["chunk_id"] for hit in hits
    ]
    assert all(
        pair["text_sha256"] == hit["text_sha256"]
        for pair, hit in zip(reranker.calls[0], hits)
    )

    changes = result["candidate_changes"]
    assert changes["candidate_set_preserved"] is True
    assert changes["candidate_count"] == 20
    assert changes["final_count"] == 5
    assert [item["chunk_id"] for item in changes["left_top_k"]] == [
        hit["chunk_id"] for hit in hits[:5]
    ]
    assert [item["candidate_rank"] for item in changes["entered_top_k"]] == [
        20,
        19,
        18,
        17,
        16,
    ]
    assert [hit["chunk_id"] for hit in result["hits"]] == [
        hit["chunk_id"] for hit in reversed(hits[15:])
    ]
    assert [hit["original_rank"] for hit in result["hits"]] == [
        20,
        19,
        18,
        17,
        16,
    ]
    assert [hit["rank"] for hit in result["hits"]] == [1, 2, 3, 4, 5]
    assert [hit["reranked_rank"] for hit in result["hits"]] == [
        1,
        2,
        3,
        4,
        5,
    ]
    assert result["rerank"]["requested_pairs"] == 20
    assert result["rerank"]["scored_pairs"] == 20
    assert result["rerank"]["cache_condition"] == "disabled"
    assert result["rerank"]["candidate_set_preserved"] is True
    assert result["rerank"]["reranker"]["model"] == "fake-reranker"
    assert result["hits"][0]["score"] == result["hits"][0]["rerank_score"]
    assert result["hits"][0]["retrieval_score"] == hits[19]["score"]


def test_p1_b_uses_bm25_top20_and_respects_requested_top_k() -> None:
    from myagent.retrieval_strategy import StrategyRetriever

    calls: list[dict[str, Any]] = []

    def fake_bm25(query: str, **kwargs: Any) -> dict[str, Any]:
        calls.append({"query": query, **kwargs})
        return {
            "hits": [fake_hit(rank) for rank in range(1, 21)],
            "corpus_fingerprint_sha256": "c" * 64,
            "index_fingerprint_sha256": "d" * 64,
            "config_sha256": "e" * 64,
        }

    dense = FakeDenseRetriever([])
    reranker = FakeReranker()
    retriever = StrategyRetriever(
        strategy="p1-b",
        bm25_search=fake_bm25,
        dense_retriever=dense,
        reranker=reranker,
    )

    result = retriever.search_papers("retrieval", top_k=3)

    assert len(calls) == 1
    assert calls[0]["query"] == "retrieval"
    assert calls[0]["limit"] == 20
    assert dense.calls == []
    assert reranker.calls == []
    assert result["strategy"] == "p1-b"
    assert len(result["candidates"]) == 20
    assert len(result["hits"]) == 3
    assert result["candidates"][0]["source_ranks"] == {"bm25": 1}
    assert result["rerank"]["status"] == "not_enabled"
    assert result["candidate_changes"]["entered_top_k"] == []
    assert result["candidate_changes"]["left_top_k"] == []
    assert len(result["candidate_changes"]["truncated_candidate_ids"]) == 17
    assert result["resource_identity"]["bm25_index_fingerprint_sha256"] == (
        "d" * 64
    )


def test_p1_d_skips_reranker_and_keeps_dense_order() -> None:
    from myagent.retrieval_strategy import StrategyRetriever

    hits = [fake_hit(rank) for rank in range(1, 21)]
    reranker = FakeReranker()
    retriever = StrategyRetriever(
        strategy="p1-d",
        dense_retriever=FakeDenseRetriever(hits),
        reranker=reranker,
    )

    result = retriever.search_papers("dense only", top_k=5)

    assert result["strategy"] == "p1-d"
    assert reranker.calls == []
    assert [hit["chunk_id"] for hit in result["hits"]] == [
        hit["chunk_id"] for hit in hits[:5]
    ]
    assert result["candidate_changes"]["rank_changes"] == []
    assert result["rerank"]["enabled"] is False


def test_p2_hybrid_paths_use_both_channels_and_keep_explicit_no_rewrite_note() -> None:
    from myagent.retrieval_strategy import StrategyRetriever

    hits = [fake_hit(rank) for rank in range(1, 21)]
    dense = FakeDenseRetriever(
        hits,
        channel_status={
            "dense": {"status": "completed"},
            "bm25": {"status": "completed"},
        },
        fusion={
            "rrf_k": 60,
            "channel_limit": 20,
            "channel_counts": {
                "dense": {"used": 20},
                "bm25": {"used": 20},
            },
            "top20": hits,
            "union": hits,
            "truncated": [],
        },
    )
    reranker = FakeReranker()
    retriever = StrategyRetriever(
        strategy="p2-hr",
        dense_retriever=dense,
        reranker=reranker,
    )

    result = retriever.search_papers("hybrid explicit", top_k=5)

    assert len(dense.calls) == 1
    assert dense.calls[0]["bm25_options"]["config_path"].name == "bm25.json"
    assert dense.calls[0]["bm25_options"]["index_path"].name == "bm25.sqlite"
    assert len(reranker.calls) == 1
    assert result["strategy"] == "p2-hr"
    assert "无自动改写" in result["strategy_label"]
    assert result["strategy_components"]["auto_rewrite"] is False
    assert result["resource_identity"]["fusion"]["rrf_k"] == 60
    assert result["candidate_changes"]["candidate_set_preserved"] is True


def test_hybrid_degraded_status_is_reported_as_retrieval_failure() -> None:
    from myagent.retrieval_strategy import StrategyRetriever

    dense = FakeDenseRetriever(
        [fake_hit(1)],
        status="completed_degraded",
        channel_status={
            "dense": {"status": "failed", "error": "dense failed"},
            "bm25": {"status": "completed"},
        },
    )
    retriever = StrategyRetriever(
        strategy="p2-h",
        dense_retriever=dense,
    )

    with pytest.raises(RuntimeError, match="Hybrid 检索有一路失败"):
        retriever.search_papers("hybrid degraded")


def test_empty_candidates_are_successful_empty_without_rerank_inference() -> None:
    from myagent.retrieval_strategy import StrategyRetriever

    reranker = FakeReranker()
    retriever = StrategyRetriever(
        strategy="p1-dr",
        dense_retriever=FakeDenseRetriever([]),
        reranker=reranker,
    )

    result = retriever.search_papers("no hit query", top_k=5)

    assert result["status"] == "completed_empty"
    assert result["hits"] == []
    assert result["candidates"] == []
    assert result["reranked_candidates"] == []
    assert result["candidate_changes"]["candidate_count"] == 0
    assert result["candidate_changes"]["final_count"] == 0
    assert result["rerank"]["enabled"] is True
    assert result["rerank"]["status"] == "not_applicable"
    assert result["rerank"]["scored_pairs"] == 0
    assert reranker.calls == []


def test_missing_dense_index_and_reranker_models_fail_clearly(
    tmp_path: Path,
) -> None:
    from myagent.retrieval_strategy import StrategyRetriever

    store = build_toy_store(tmp_path)
    missing_dense = tmp_path / "missing-dense"
    retriever = StrategyRetriever(
        strategy="p1-d",
        dense_dir=missing_dense,
        **store,
    )

    with pytest.raises(ValueError, match="缺少完整的向量索引"):
        retriever.search_papers("retrieval")

    missing_reranker = tmp_path / "missing-reranker"
    retriever_rerank = StrategyRetriever(
        strategy="p1-dr",
        dense_retriever=FakeDenseRetriever([fake_hit(1)]),
        reranker_model_dir=missing_reranker,
        **store,
    )
    with pytest.raises(FileNotFoundError, match="重排模型未就绪"):
        retriever_rerank.search_papers("retrieval")


def test_missing_bge_model_fails_after_valid_dense_index(
    tmp_path: Path,
) -> None:
    from myagent.retrieval_strategy import StrategyRetriever

    store = build_toy_store(tmp_path)
    dense_dir = tmp_path / "dense"
    build_toy_dense_archive(store, dense_dir)
    missing_model = tmp_path / "missing-bge"
    retriever = StrategyRetriever(
        strategy="p1-d",
        dense_dir=dense_dir,
        model_dir=missing_model,
        **store,
    )

    with pytest.raises(FileNotFoundError, match="缺少 BGE-M3 模型文件"):
        retriever.search_papers("retrieval")
