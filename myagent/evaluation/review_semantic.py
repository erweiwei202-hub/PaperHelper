"""基于固定 BGE-M3 向量与余弦分数的语义初审。

该模块只读取题意中的 facet 文本与候选块正文/块向量，不读取
``initial_facets``、``evidence`` 或检索来源。固定阈值来自开发试验池的
离线校准，随后冻结在代码中；逐项推理不再调整阈值。
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

from myagent import bge
from myagent.retrieval.bge import BgeEncoder
from myagent.corpus.chunking import DEFAULT_CONFIG_PATH as DEFAULT_CHUNK_CONFIG_PATH
from myagent.corpus.chunk_store import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_STORE_MANIFEST_PATH,
)
from myagent.corpus import (
    DEFAULT_METADATA_PATH,
    DEFAULT_TEXT_DIR,
    PROJECT_ROOT,
)
from myagent.retrieval.vector_store import load_index, read_index_manifest, snapshot


PROMPT_VERSION = "review-semantic-bge-m3-v1"
INPUT_FORMAT = "facet-text-query-vs-chunk-text-bge-m3-cls-cosine-v1"
SUPPORT_THRESHOLD = 0.64
EMPTY_THRESHOLD = 0.55
UNCERTAIN_INTERVAL = [EMPTY_THRESHOLD, SUPPORT_THRESHOLD]
THRESHOLDS = {
    "support": SUPPORT_THRESHOLD,
    "empty": EMPTY_THRESHOLD,
}
CALIBRATION = {
    "version": "pilot-12q-596-pairs-v1",
    "scope": "12 道试验题的 596 个题块对",
    "method": (
        "仅用初始证据映射做离线分布校准并冻结阈值；逐项推理不读取"
        " initial_facets、evidence、sources 或排名。"
    ),
    "support_threshold": SUPPORT_THRESHOLD,
    "empty_threshold": EMPTY_THRESHOLD,
    "uncertain_interval": UNCERTAIN_INTERVAL,
}
DEFAULT_DENSE_DIR = PROJECT_ROOT / ".cache" / "dense"
DEFAULT_STORE_OPTIONS = {
    "chunks_path": DEFAULT_CHUNKS_PATH,
    "manifest_path": DEFAULT_STORE_MANIFEST_PATH,
    "config_path": DEFAULT_CHUNK_CONFIG_PATH,
    "metadata_path": DEFAULT_METADATA_PATH,
    "text_dir": DEFAULT_TEXT_DIR,
}


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class SemanticFacetScorer(Protocol):
    identity: Mapping[str, Any]

    def score_pair(
        self,
        *,
        facet_texts: Mapping[str, str],
        chunk_id: str,
        text: str,
    ) -> dict[str, float]:
        """返回该候选块对每个 facet 的语义支持分数。"""


class BgeDenseSemanticScorer:
    """复用已发布 Dense 索引的 BGE-M3 块向量，仅在线编码 facet 文本。"""

    def __init__(
        self,
        *,
        dense_dir: Path | None = None,
        model_dir: Path | None = None,
        store_options: Mapping[str, Path] | None = None,
        encoder: BgeEncoder | None = None,
    ) -> None:
        dense_dir = Path(dense_dir or DEFAULT_DENSE_DIR)
        options = {
            key: Path(value)
            for key, value in (
                store_options or DEFAULT_STORE_OPTIONS
            ).items()
        }
        _, version = snapshot(options)
        manifest = read_index_manifest(dense_dir, version)
        index = load_index(dense_dir, version)
        self._vectors = np.asarray(
            index.index.reconstruct_n(0, index.index.ntotal),
            dtype=np.float32,
        )
        self._positions = {
            chunk_id: position
            for position, chunk_id in enumerate(index.chunk_ids)
        }
        self._encoder = encoder or BgeEncoder(
            Path(model_dir) if model_dir is not None else bge.MODEL_DIR
        )
        self._facet_vectors: dict[str, np.ndarray] = {}
        self.identity = {
            "model": bge.MODEL_NAME,
            "revision": bge.REVISION,
            "files": dict(bge.FILES),
            "pooling": bge.ENCODING["pooling"],
            "pooling_rule": bge.ENCODING["pooling_rule"],
            "dimension": bge.DIMENSION,
            "max_length": bge.MAX_LENGTH,
            "truncation": bge.ENCODING["truncation"],
            "onnxruntime": bge.ENCODING["onnxruntime"],
            "tokenizers": bge.ENCODING["tokenizers"],
            "score_type": "cosine",
            "input_format": INPUT_FORMAT,
            "chunk_vector_source": "dense_index",
            "dense_dir": str(dense_dir),
            "dense_index_file_sha256": manifest["file_sha256"],
            "dense_index_file_bytes": manifest["file_bytes"],
            "dense_index_manifest_sha256": manifest["manifest_sha256"],
            "dense_index_vector_sha256": manifest["index_sha256"],
            "store_version_sha256": _canonical_sha256(version),
            "corpus_fingerprint_sha256": version["corpus"],
            "chunks_sha256": version["chunks"],
            "chunk_count": version["chunk_count"],
            "thresholds": dict(THRESHOLDS),
            "uncertain_interval": list(UNCERTAIN_INTERVAL),
        }

    def _facet_vector(self, text: str) -> np.ndarray:
        normalized = text.strip()
        if not normalized:
            raise ValueError("facet 文本不能为空")
        cached = self._facet_vectors.get(normalized)
        if cached is not None:
            return cached
        vector = self._encoder.encode(
            [self._encoder.tokenize(normalized)]
        )[0]
        self._facet_vectors[normalized] = vector
        return vector

    def score_pair(
        self,
        *,
        facet_texts: Mapping[str, str],
        chunk_id: str,
        text: str,
    ) -> dict[str, float]:
        del text
        position = self._positions.get(chunk_id)
        if position is None:
            raise ValueError(f"候选块不在已校验 Dense 索引中：{chunk_id}")
        chunk_vector = self._vectors[position]
        scores: dict[str, float] = {}
        for facet_id, facet_text in facet_texts.items():
            if not isinstance(facet_text, str) or not facet_text.strip():
                raise ValueError(f"facet 文本无效：{facet_id}")
            score = float(
                np.dot(
                    self._facet_vector(facet_text),
                    chunk_vector,
                )
            )
            if not math.isfinite(score):
                raise ValueError(
                    f"语义分数非有限：{chunk_id}/{facet_id}"
                )
            scores[str(facet_id)] = score
        return scores


def semantic_decision(
    *,
    facet_scores: Mapping[str, float],
    thresholds: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """只依据模型分数与冻结阈值生成支持、空集或争议决策。"""
    active_thresholds = dict(thresholds or THRESHOLDS)
    support = float(active_thresholds["support"])
    empty = float(active_thresholds["empty"])
    if not 0 <= empty < support <= 1:
        raise ValueError("语义阈值必须满足 0 <= empty < support <= 1")
    if not facet_scores:
        raise ValueError("至少需要一个 facet 分数")
    normalized: dict[str, float] = {}
    for facet_id, raw_score in facet_scores.items():
        score = float(raw_score)
        if not math.isfinite(score):
            raise ValueError(f"facet 分数非有限：{facet_id}")
        normalized[str(facet_id)] = score
    max_score = max(normalized.values())
    uncertain_facets = sorted(
        facet_id
        for facet_id, score in normalized.items()
        if empty <= score < support
    )
    if max_score >= support:
        facets = sorted(
            facet_id
            for facet_id, score in normalized.items()
            if score >= support
        )
        uncertain = False
        confidence = (
            "high" if max_score >= support + 0.03 else "medium"
        )
        decision_kind = "supported"
    elif max_score < empty:
        facets = []
        uncertain = False
        confidence = (
            "high" if max_score <= empty - 0.03 else "medium"
        )
        decision_kind = "empty"
    else:
        facets = []
        uncertain = True
        confidence = "low"
        decision_kind = "uncertain"
    interval = [empty, support]
    return {
        "facets": facets,
        "confidence": confidence,
        "uncertain": uncertain,
        "decision_kind": decision_kind,
        "max_facet_score": max_score,
        "facet_scores": normalized,
        "uncertain_facets": uncertain_facets,
        "uncertain_interval": list(interval),
        "thresholds": {"support": support, "empty": empty},
        "score_margin_to_support": max_score - support,
        "score_margin_to_empty": max_score - empty,
    }


def decide_with_scorer(
    *,
    scorer: SemanticFacetScorer,
    facet_texts: Mapping[str, str],
    chunk_id: str,
    text: str,
) -> dict[str, Any]:
    facet_scores = scorer.score_pair(
        facet_texts=facet_texts,
        chunk_id=chunk_id,
        text=text,
    )
    return semantic_decision(facet_scores=facet_scores)


def semantic_review_decision(
    *,
    question_id: str,
    review_item_id: str,
    facet_texts: Mapping[str, str],
    chunk_id: str,
    text: str,
    scorer: SemanticFacetScorer,
) -> dict[str, Any]:
    result = decide_with_scorer(
        scorer=scorer,
        facet_texts=facet_texts,
        chunk_id=chunk_id,
        text=text,
    )
    max_score = float(result["max_facet_score"])
    if result["decision_kind"] == "supported":
        rationale = (
            f"BGE-M3 要点-块余弦最高分 {max_score:.4f} 达到支持阈值 "
            f"{SUPPORT_THRESHOLD:.2f}，支持 {result['facets']}。"
        )
    elif result["decision_kind"] == "empty":
        rationale = (
            f"BGE-M3 要点-块余弦最高分 {max_score:.4f} 低于空集阈值 "
            f"{EMPTY_THRESHOLD:.2f}，初筛为无支持。"
        )
    else:
        rationale = (
            f"BGE-M3 要点-块余弦最高分 {max_score:.4f} 落在不确定区间 "
            f"[{EMPTY_THRESHOLD:.2f}, {SUPPORT_THRESHOLD:.2f})，交人工裁决。"
        )
    return {
        "question_id": question_id,
        "review_item_id": review_item_id,
        "facets": result["facets"],
        "confidence": result["confidence"],
        "uncertain": result["uncertain"],
        "rationale": rationale,
        "reviewer_id": "bge_m3_semantic_screen",
        "model": str(scorer.identity.get("model", bge.MODEL_NAME)),
        "prompt_version": PROMPT_VERSION,
        "model_identity": dict(scorer.identity),
        "input_format": INPUT_FORMAT,
        "score_type": "cosine",
        "thresholds": result["thresholds"],
        "facet_scores": result["facet_scores"],
        "max_facet_score": max_score,
        "uncertain_facets": result["uncertain_facets"],
        "uncertain_interval": result["uncertain_interval"],
        "score_margin_to_support": result["score_margin_to_support"],
        "score_margin_to_empty": result["score_margin_to_empty"],
        "decision_kind": result["decision_kind"],
        "calibration": dict(CALIBRATION),
    }
