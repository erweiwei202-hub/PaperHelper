"""验证后检索策略适配：候选深度 20、固定重排与可追踪候选变化。"""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from myagent.retrieval.bge import MODEL_DIR as DEFAULT_BGE_MODEL_DIR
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
from myagent.corpus import (
    DEFAULT_METADATA_PATH,
    DEFAULT_TEXT_DIR,
    PROJECT_ROOT,
)
from myagent.retrieval.hybrid import PaperRetriever as DenseHybridRetriever
from myagent.retrieval.rerank import (
    DEFAULT_CACHE_DIR as DEFAULT_RERANK_CACHE_DIR,
    MODEL_DIR as DEFAULT_RERANK_MODEL_DIR,
    CrossEncoderReranker,
)


CANDIDATE_DEPTH = 20
DEFAULT_TOP_K = 5
MAX_TOP_K = 5
DEFAULT_DENSE_DIR = PROJECT_ROOT / ".cache" / "dense"
DEFAULT_STRATEGY = "p1-dr"

STRATEGY_DEFINITIONS: dict[str, dict[str, Any]] = {
    "p1-b": {
        "label": "P1-B",
        "base_method": "bm25",
        "rerank": False,
        "protocol": "P1",
        "description": "BM25 前 20 直接截取前 5；T13 最简基线。",
    },
    "p1-d": {
        "label": "P1-D",
        "base_method": "dense",
        "rerank": False,
        "protocol": "P1",
        "description": "Dense 前 20 直接截取前 5；P1-DR 的无重排来源路径。",
    },
    "p1-dr": {
        "label": "P1-DR",
        "base_method": "dense",
        "rerank": True,
        "protocol": "P1",
        "description": (
            "Dense 前 20 → 固定 BAAI/bge-reranker-v2-m3 重排 → 前 5；"
            "T13 独立验证第一名，作为默认策略。"
        ),
    },
    "p2-h": {
        "label": "P2-H（无自动改写）",
        "base_method": "hybrid",
        "rerank": False,
        "protocol": "P2_explicit_hybrid",
        "description": (
            "BM25＋Dense 等权 RRF 前 20 直接截取前 5；"
            "Agent 入口使用当前有效查询，不执行 P2 自动改写。"
        ),
    },
    "p2-hr": {
        "label": "P2-HR（无自动改写）",
        "base_method": "hybrid",
        "rerank": True,
        "protocol": "P2_explicit_hybrid",
        "description": (
            "BM25＋Dense 等权 RRF 前 20 → 固定重排 → 前 5；"
            "Agent 入口使用当前有效查询，不执行 P2 自动改写。"
        ),
    },
}
STRATEGY_CHOICES = tuple(STRATEGY_DEFINITIONS)


def normalize_strategy(strategy: str) -> str:
    """校验并规范化策略名；未识别策略明确拒绝，不静默回退。"""
    if not isinstance(strategy, str) or not strategy.strip():
        raise ValueError(
            f"检索策略不能为空；可选：{', '.join(STRATEGY_CHOICES)}"
        )
    normalized = strategy.strip().lower()
    if normalized not in STRATEGY_DEFINITIONS:
        raise ValueError(
            f"不支持的检索策略：{strategy!r}；"
            f"可选：{', '.join(STRATEGY_CHOICES)}"
        )
    return normalized


def _validate_top_k(top_k: int) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise ValueError("top_k 必须是整数")
    if top_k < 1:
        raise ValueError("top_k 必须大于 0")
    if top_k > MAX_TOP_K:
        raise ValueError(f"top_k 不能超过 {MAX_TOP_K}")
    return top_k


def _finite_score(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} 必须是数值")
    score = float(value)
    if not math.isfinite(score):
        raise ValueError(f"{label} 必须是有限数值")
    return score


def _normalize_candidate(
    hit: Mapping[str, Any],
    *,
    rank: int,
    base_method: str,
) -> dict[str, Any]:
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
        raise ValueError(f"{base_method} 候选缺少字段：{', '.join(missing)}")
    chunk_id = hit["chunk_id"]
    text = hit["text"]
    if not isinstance(chunk_id, str) or not chunk_id.strip():
        raise ValueError(f"{base_method} 候选缺少 chunk_id")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{base_method} 候选 {chunk_id} 缺少正文")
    source_ranks = hit.get("source_ranks")
    if isinstance(source_ranks, Mapping) and source_ranks:
        source_ranks = dict(source_ranks)
    elif base_method == "hybrid":
        channel_ranks = hit.get("channel_ranks")
        if isinstance(channel_ranks, Mapping):
            source_ranks = {
                str(channel): int(channel_rank)
                for channel, channel_rank in channel_ranks.items()
                if isinstance(channel_rank, int)
                and not isinstance(channel_rank, bool)
            }
        else:
            ranks = hit.get("ranks")
            source_ranks = (
                dict(ranks) if isinstance(ranks, Mapping) and ranks else {}
            )
        if not source_ranks:
            source_ranks = {base_method: rank}
    else:
        source_ranks = {base_method: rank}
    score = _finite_score(hit["score"], label=f"{base_method} 候选分数")
    normalized = copy.deepcopy(dict(hit))
    normalized["rank"] = int(rank)
    normalized["score"] = score
    normalized["retrieval_score"] = score
    normalized["source_ranks"] = copy.deepcopy(dict(source_ranks))
    return normalized


def _compact_reranker_identity(reranker: Any) -> dict[str, Any] | None:
    identity = getattr(reranker, "identity", None)
    if not isinstance(identity, Mapping):
        return None
    keys = (
        "model",
        "conversion_repository",
        "revision",
        "precision",
        "max_length",
        "batch_size",
        "threads",
        "input_format",
        "truncation",
        "score_semantics",
    )
    compact = {
        key: copy.deepcopy(identity[key])
        for key in keys
        if key in identity
    }
    return compact or None


def _build_candidate_changes(
    candidates: Sequence[Mapping[str, Any]],
    reranked: Sequence[Mapping[str, Any]] | None,
    final_hits: Sequence[Mapping[str, Any]],
    *,
    top_k: int,
) -> dict[str, Any]:
    before_ranks = {
        str(item["chunk_id"]): int(item["rank"]) for item in candidates
    }
    before_top = [str(item["chunk_id"]) for item in candidates[:top_k]]
    after_top = [str(item["chunk_id"]) for item in final_hits]
    final_ranks = {
        str(item["chunk_id"]): int(item["rank"]) for item in final_hits
    }
    entered_top_k = [
        {
            "chunk_id": chunk_id,
            "candidate_rank": before_ranks[chunk_id],
            "final_rank": final_ranks[chunk_id],
        }
        for chunk_id in after_top
        if chunk_id not in before_top
    ]
    left_top_k = [
        {
            "chunk_id": chunk_id,
            "candidate_rank": before_ranks[chunk_id],
        }
        for chunk_id in before_top
        if chunk_id not in final_ranks
    ]
    rank_changes: list[dict[str, Any]] = []
    if reranked is not None:
        for item in reranked:
            original_rank = int(item["original_rank"])
            reranked_rank = int(item["reranked_rank"])
            if original_rank != reranked_rank:
                rank_changes.append(
                    {
                        "chunk_id": str(item["chunk_id"]),
                        "candidate_rank": original_rank,
                        "reranked_rank": reranked_rank,
                        "delta": original_rank - reranked_rank,
                    }
                )
    return {
        "candidate_depth": CANDIDATE_DEPTH,
        "candidate_count": len(candidates),
        "final_depth": top_k,
        "final_count": len(final_hits),
        "candidate_set_preserved": (
            set(before_ranks)
            == {str(item["chunk_id"]) for item in reranked}
            if reranked is not None
            else True
        ),
        "before_top_k": before_top,
        "after_top_k": after_top,
        "entered_top_k": entered_top_k,
        "left_top_k": left_top_k,
        "rank_changes": rank_changes,
        "truncated_candidate_ids": [
            str(item["chunk_id"]) for item in candidates[top_k:]
        ],
    }


class StrategyRetriever:
    """把 T13 检索与重排路径适配成问答流程可注入的只读工具。"""

    def __init__(
        self,
        *,
        strategy: str = DEFAULT_STRATEGY,
        dense_dir: Path = DEFAULT_DENSE_DIR,
        model_dir: Path = DEFAULT_BGE_MODEL_DIR,
        reranker_model_dir: Path = DEFAULT_RERANK_MODEL_DIR,
        rerank_cache_dir: Path = DEFAULT_RERANK_CACHE_DIR,
        config_path: Path = DEFAULT_BM25_CONFIG_PATH,
        index_path: Path = DEFAULT_BM25_INDEX_PATH,
        manifest_path: Path = DEFAULT_BM25_MANIFEST_PATH,
        chunks_path: Path = DEFAULT_CHUNKS_PATH,
        chunks_manifest_path: Path = DEFAULT_STORE_MANIFEST_PATH,
        chunk_config_path: Path = DEFAULT_CHUNK_CONFIG_PATH,
        metadata_path: Path = DEFAULT_METADATA_PATH,
        text_dir: Path = DEFAULT_TEXT_DIR,
        bm25_search: Callable[..., dict[str, Any]] | None = None,
        dense_retriever: Any = None,
        reranker: Any = None,
    ) -> None:
        self.strategy = normalize_strategy(strategy)
        self.strategy_definition = copy.deepcopy(
            STRATEGY_DEFINITIONS[self.strategy]
        )
        self.dense_dir = Path(dense_dir)
        self.model_dir = Path(model_dir)
        self.reranker_model_dir = Path(reranker_model_dir)
        self.rerank_cache_dir = Path(rerank_cache_dir)
        self.config_path = Path(config_path)
        self.index_path = Path(index_path)
        self.manifest_path = Path(manifest_path)
        self.chunks_path = Path(chunks_path)
        self.chunks_manifest_path = Path(chunks_manifest_path)
        self.chunk_config_path = Path(chunk_config_path)
        self.metadata_path = Path(metadata_path)
        self.text_dir = Path(text_dir)
        self._bm25_search = bm25_search or search_bm25
        self._dense_retriever = dense_retriever
        self._reranker = reranker
        self._dense_loaded = dense_retriever is not None
        self._reranker_loaded = reranker is not None
        self._load_timings_ms: dict[str, float] = {}

    @property
    def strategy_label(self) -> str:
        return str(self.strategy_definition["label"])

    def _store_options(self) -> dict[str, Path]:
        return {
            "chunks_path": self.chunks_path,
            "manifest_path": self.chunks_manifest_path,
            "config_path": self.chunk_config_path,
            "metadata_path": self.metadata_path,
            "text_dir": self.text_dir,
        }

    def _get_dense_retriever(self) -> Any:
        if self._dense_retriever is None:
            started = time.perf_counter()
            self._dense_retriever = DenseHybridRetriever(
                self.dense_dir,
                self._store_options(),
                model_dir=self.model_dir,
            )
            self._dense_loaded = True
            self._load_timings_ms["dense_retriever_load_ms"] = (
                time.perf_counter() - started
            ) * 1000
        return self._dense_retriever

    def _get_reranker(self) -> Any:
        if self._reranker is None:
            started = time.perf_counter()
            self._reranker = CrossEncoderReranker(self.reranker_model_dir)
            self._reranker_loaded = True
            self._load_timings_ms["reranker_load_ms"] = (
                time.perf_counter() - started
            ) * 1000
        return self._reranker

    def _channel_status(
        self,
        method: str,
        hits: Sequence[Mapping[str, Any]],
        raw_status: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if isinstance(raw_status, Mapping) and raw_status:
            return copy.deepcopy(dict(raw_status))
        return {
            method: {
                "status": (
                    "completed" if hits else "completed_empty"
                ),
                "error_type": None,
                "error": None,
            }
        }

    def _bm25_candidates(
        self, query: str
    ) -> tuple[list[dict[str, Any]], dict[str, float], dict[str, Any], dict[str, Any]]:
        started = time.perf_counter()
        raw = self._bm25_search(
            query,
            limit=CANDIDATE_DEPTH,
            config_path=self.config_path,
            index_path=self.index_path,
            manifest_path=self.manifest_path,
            chunks_path=self.chunks_path,
            chunks_manifest_path=self.chunks_manifest_path,
            chunk_config_path=self.chunk_config_path,
            metadata_path=self.metadata_path,
            text_dir=self.text_dir,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000
        raw_hits = raw.get("hits")
        if not isinstance(raw_hits, list):
            raise ValueError("BM25 检索必须返回 hits 列表")
        candidates = [
            _normalize_candidate(hit, rank=position, base_method="bm25")
            for position, hit in enumerate(
                raw_hits[:CANDIDATE_DEPTH], start=1
            )
        ]
        timings = {"bm25_search_ms": round(elapsed_ms, 3)}
        channel_status = self._channel_status("bm25", candidates)
        resource_identity = {
            "corpus_fingerprint_sha256": raw.get(
                "corpus_fingerprint_sha256"
            ),
            "bm25_index_fingerprint_sha256": raw.get(
                "index_fingerprint_sha256"
            ),
            "bm25_config_sha256": raw.get("config_sha256"),
        }
        return candidates, timings, channel_status, resource_identity

    def _dense_candidates(
        self, query: str
    ) -> tuple[list[dict[str, Any]], dict[str, float], dict[str, Any], dict[str, Any]]:
        retriever = self._get_dense_retriever()
        raw = retriever.search_timed(query, bm25_options=None)
        status = raw.get("status", "completed")
        if status not in {"completed", "completed_empty"}:
            raise RuntimeError(f"Dense 检索未成功完成：status={status}")
        raw_hits = raw.get("hits")
        if not isinstance(raw_hits, list):
            raise ValueError("Dense 检索必须返回 hits 列表")
        candidates = [
            _normalize_candidate(hit, rank=position, base_method="dense")
            for position, hit in enumerate(
                raw_hits[:CANDIDATE_DEPTH], start=1
            )
        ]
        timings = {
            f"retriever_{key}": round(float(value), 3)
            for key, value in (raw.get("timings") or {}).items()
            if isinstance(value, (int, float))
            and not isinstance(value, bool)
        }
        channel_status = self._channel_status(
            "dense", candidates, raw.get("channel_status")
        )
        version = getattr(retriever, "version", {})
        resource_identity = {
            "corpus_fingerprint_sha256": getattr(retriever, "corpus", None),
            "chunks_sha256": (
                version.get("chunks")
                if isinstance(version, Mapping)
                else None
            ),
            "chunk_config_sha256": (
                version.get("chunk_config")
                if isinstance(version, Mapping)
                else None
            ),
        }
        return candidates, timings, channel_status, resource_identity

    def _hybrid_candidates(
        self, query: str
    ) -> tuple[list[dict[str, Any]], dict[str, float], dict[str, Any], dict[str, Any]]:
        retriever = self._get_dense_retriever()
        raw = retriever.search_timed(
            query,
            bm25_options={
                "config_path": self.config_path,
                "index_path": self.index_path,
                "manifest_path": self.manifest_path,
            },
        )
        status = raw.get("status", "completed")
        if status == "completed_degraded":
            channel_status = raw.get("channel_status")
            raise RuntimeError(
                "Hybrid 检索有一路失败，未将降级结果当作配置成功结果："
                f"{channel_status}"
            )
        if status not in {"completed", "completed_empty"}:
            raise RuntimeError(f"Hybrid 检索未成功完成：status={status}")
        raw_hits = raw.get("hits")
        if not isinstance(raw_hits, list):
            raise ValueError("Hybrid 检索必须返回 hits 列表")
        candidates = [
            _normalize_candidate(hit, rank=position, base_method="hybrid")
            for position, hit in enumerate(
                raw_hits[:CANDIDATE_DEPTH], start=1
            )
        ]
        timings = {
            f"retriever_{key}": round(float(value), 3)
            for key, value in (raw.get("timings") or {}).items()
            if isinstance(value, (int, float))
            and not isinstance(value, bool)
        }
        channel_status = self._channel_status(
            "hybrid", candidates, raw.get("channel_status")
        )
        version = getattr(retriever, "version", {})
        resource_identity = {
            "corpus_fingerprint_sha256": getattr(retriever, "corpus", None),
            "chunks_sha256": (
                version.get("chunks")
                if isinstance(version, Mapping)
                else None
            ),
            "chunk_config_sha256": (
                version.get("chunk_config")
                if isinstance(version, Mapping)
                else None
            ),
        }
        fusion = raw.get("fusion")
        if isinstance(fusion, Mapping):
            resource_identity["fusion"] = {
                "rrf_k": fusion.get("rrf_k"),
                "channel_limit": fusion.get("channel_limit"),
                "channel_counts": copy.deepcopy(
                    fusion.get("channel_counts")
                ),
                "union_count": len(fusion.get("union") or []),
                "top20_count": len(fusion.get("top20") or []),
                "truncated_count": len(fusion.get("truncated") or []),
            }
        return candidates, timings, channel_status, resource_identity

    def _rerank_candidates(
        self,
        query: str,
        candidates: Sequence[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if not candidates:
            return [], {
                "enabled": True,
                "status": "not_applicable",
                "requested_pairs": 0,
                "scored_pairs": 0,
                "cache_condition": "disabled",
                "inference_ms": 0.0,
                "rerank_total_ms": 0.0,
                "candidate_set_preserved": True,
                "reranker": _compact_reranker_identity(
                    self._reranker
                )
                if self._reranker is not None
                else None,
            }
        reranker = self._get_reranker()
        pairs = [
            {
                "query": query,
                "text": str(item["text"]),
                "chunk_id": str(item["chunk_id"]),
                "text_sha256": item.get("text_sha256"),
            }
            for item in candidates
        ]
        inference_started = time.perf_counter()
        scored = reranker.score_pairs(pairs)
        inference_ms = (time.perf_counter() - inference_started) * 1000
        raw_scores = scored.get("scores") if isinstance(scored, Mapping) else None
        if not isinstance(raw_scores, list) or len(raw_scores) != len(candidates):
            raise ValueError("重排器返回的分数数量与候选数量不一致")
        scores = [
            _finite_score(value, label="重排分数")
            for value in raw_scores
        ]
        reranked: list[dict[str, Any]] = []
        for original, score in zip(candidates, scores):
            item = copy.deepcopy(original)
            item["original_rank"] = int(original["rank"])
            item["rerank_score"] = score
            item["score"] = score
            item["retrieval_score"] = float(
                original.get("retrieval_score", original["score"])
            )
            reranked.append(item)
        reranked.sort(
            key=lambda item: (
                -float(item["rerank_score"]),
                int(item["original_rank"]),
            )
        )
        for rank, item in enumerate(reranked, start=1):
            item["reranked_rank"] = rank
            item["rank"] = int(item["original_rank"])
        original_ids = [str(item["chunk_id"]) for item in candidates]
        reranked_ids = [str(item["chunk_id"]) for item in reranked]
        preserved = (
            len(original_ids) == len(reranked_ids)
            and set(original_ids) == set(reranked_ids)
        )
        if not preserved:
            raise ValueError("重排改变了候选块 ID 集合")
        metadata = {
            "enabled": True,
            "status": "completed",
            "requested_pairs": len(candidates),
            "scored_pairs": len(candidates),
            "cache_condition": "disabled",
            "inference_ms": round(inference_ms, 3),
            "rerank_total_ms": round(inference_ms, 3),
            "candidate_set_preserved": preserved,
            "actual_max_length": scored.get("actual_max_length"),
            "truncated_count": scored.get("truncated_count", 0),
            "reranker": _compact_reranker_identity(reranker),
        }
        return reranked, metadata

    def search_papers(
        self, query: str, top_k: int = DEFAULT_TOP_K
    ) -> dict[str, Any]:
        """按策略执行候选处理，再截取至多前五；保留完整候选变化轨迹。"""
        top_k = _validate_top_k(top_k)
        if not isinstance(query, str) or not query.strip():
            raise ValueError("检索查询不能为空")
        effective_query = query.strip()
        definition = self.strategy_definition
        base_method = str(definition["base_method"])
        started = time.perf_counter()

        if base_method == "bm25":
            candidates, timings, channel_status, resources = (
                self._bm25_candidates(effective_query)
            )
        elif base_method == "dense":
            candidates, timings, channel_status, resources = (
                self._dense_candidates(effective_query)
            )
        elif base_method == "hybrid":
            candidates, timings, channel_status, resources = (
                self._hybrid_candidates(effective_query)
            )
        else:
            raise ValueError(f"未知检索基础方法：{base_method}")

        rerank_enabled = bool(definition["rerank"])
        reranked: list[dict[str, Any]] | None = None
        rerank_metadata: dict[str, Any] = {
            "enabled": False,
            "status": "not_enabled",
            "requested_pairs": 0,
            "scored_pairs": 0,
            "cache_condition": "not_enabled",
            "inference_ms": 0.0,
            "rerank_total_ms": 0.0,
            "candidate_set_preserved": True,
            "reranker": None,
        }
        if rerank_enabled:
            reranked, rerank_metadata = self._rerank_candidates(
                effective_query, candidates
            )
            ranked = reranked
        else:
            ranked = candidates

        final_hits: list[dict[str, Any]] = []
        for final_rank, item in enumerate(ranked[:top_k], start=1):
            hit = copy.deepcopy(item)
            hit["rank"] = final_rank
            hit["score"] = float(item["score"])
            hit["retrieval_score"] = float(
                item.get("retrieval_score", item["score"])
            )
            if rerank_enabled:
                hit["rerank_score"] = float(item["rerank_score"])
            final_hits.append(hit)
        changes = _build_candidate_changes(
            candidates,
            reranked,
            final_hits,
            top_k=top_k,
        )
        if rerank_enabled:
            rerank_metadata["candidate_set_preserved"] = bool(
                changes["candidate_set_preserved"]
            )
        load_timings = self._load_timings_ms
        self._load_timings_ms = {}
        timings.update(
            {
                f"load_{key}": round(float(value), 3)
                for key, value in load_timings.items()
            }
        )
        timings["rerank_inference_ms"] = float(
            rerank_metadata["inference_ms"]
        )
        timings["rerank_total_ms"] = float(
            rerank_metadata["rerank_total_ms"]
        )
        timings["total_ms"] = round(
            (time.perf_counter() - started) * 1000, 3
        )
        resources["reranker"] = rerank_metadata.get("reranker")
        return {
            "tool": "search_papers",
            "query": effective_query,
            "effective_query": effective_query,
            "query_source": "search_input",
            "strategy": self.strategy,
            "strategy_label": definition["label"],
            "strategy_description": definition["description"],
            "strategy_components": {
                "protocol": definition["protocol"],
                "base_method": base_method,
                "candidate_depth": CANDIDATE_DEPTH,
                "rerank_enabled": rerank_enabled,
                "final_depth": top_k,
                "auto_rewrite": False,
            },
            "top_k": top_k,
            "candidate_depth": CANDIDATE_DEPTH,
            "final_depth": top_k,
            "status": "completed" if final_hits else "completed_empty",
            "hits": final_hits,
            "candidates": candidates,
            "reranked_candidates": reranked or [],
            "candidate_changes": changes,
            "rerank": rerank_metadata,
            "channel_status": channel_status,
            "resource_identity": resources,
            "timings_ms": timings,
        }

    def retrieve_chunk(self, chunk_id: str) -> dict[str, Any]:
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError("块 ID 不能为空")
        return lookup_chunk(
            chunk_id.strip(),
            chunks_path=self.chunks_path,
            manifest_path=self.chunks_manifest_path,
        )

    def current_resource_identity(self) -> dict[str, Any]:
        """从当前块库和分块配置重新计算版本，不依赖历史记录中的期望值。"""
        from myagent.vector_store import snapshot

        _records, version = snapshot(self._store_options())
        return {
            "corpus_sha256": version["corpus"],
            "chunks_sha256": version["chunks"],
            "chunk_config_sha256": version["chunk_config"],
        }
