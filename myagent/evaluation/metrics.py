"""检索指标：Hit@5、池内 Recall@5 与 nDCG@5。"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any


def _validate_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k 必须是大于 0 的整数")


def _validate_graded_pool(
    graded_pool: Mapping[str, int],
) -> dict[str, int]:
    if not isinstance(graded_pool, Mapping):
        raise ValueError("分级候选池必须是 chunk_id 到等级的映射")
    normalized: dict[str, int] = {}
    for chunk_id, grade in graded_pool.items():
        if not isinstance(chunk_id, str) or not chunk_id:
            raise ValueError("分级候选池的 chunk_id 必须是非空字符串")
        if isinstance(grade, bool) or not isinstance(grade, int):
            raise ValueError(f"块 {chunk_id} 的等级必须是整数")
        if grade < 0:
            raise ValueError(f"块 {chunk_id} 的等级不能为负数")
        normalized[chunk_id] = grade
    return normalized


def _top_k_unique(
    predicted_ids: Sequence[str], k: int
) -> list[tuple[str, int]]:
    seen: set[str] = set()
    unique: list[tuple[str, int]] = []
    for rank, chunk_id in enumerate(list(predicted_ids)[:k], start=1):
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        unique.append((chunk_id, rank))
    return unique


def hit_at_k(
    predicted_ids: Sequence[str], gold_ids: Iterable[str], k: int = 5
) -> float:
    """前 k 名至少出现一个标准块 ID 时记 1，否则记 0。"""
    _validate_k(k)
    gold = {
        chunk_id
        for chunk_id in gold_ids
        if isinstance(chunk_id, str) and chunk_id
    }
    if not gold:
        return 0.0
    return 1.0 if any(
        chunk_id in gold for chunk_id in list(predicted_ids)[:k]
    ) else 0.0


def relevant_pool_ids(graded_pool: Mapping[str, int]) -> set[str]:
    pool = _validate_graded_pool(graded_pool)
    return {
        chunk_id for chunk_id, grade in pool.items() if grade >= 1
    }


def pool_recall_at_k(
    predicted_ids: Sequence[str],
    graded_pool: Mapping[str, int],
    k: int = 5,
) -> float:
    """前 k 名中的不同相关块数 ÷ 全池相关块数；空相关池记 0。"""
    _validate_k(k)
    pool = _validate_graded_pool(graded_pool)
    relevant = relevant_pool_ids(pool)
    if not relevant:
        return 0.0
    fetched = {
        chunk_id
        for chunk_id, _ in _top_k_unique(predicted_ids, k)
        if chunk_id in relevant
    }
    return len(fetched) / len(relevant)


def _dcg_from_unique(
    unique_hits: Sequence[tuple[str, int]], pool: Mapping[str, int]
) -> float:
    total = 0.0
    for chunk_id, rank in unique_hits:
        grade = pool.get(chunk_id, 0)
        if grade >= 1:
            total += (2**grade - 1) / math.log2(rank + 1)
    return total


def ideal_dcg_at_k(
    graded_pool: Mapping[str, int], k: int = 5
) -> float:
    """全池按等级降序排列后的前 k 理想累计收益。"""
    _validate_k(k)
    pool = _validate_graded_pool(graded_pool)
    grades = sorted(
        (grade for grade in pool.values() if grade >= 1), reverse=True
    )
    total = 0.0
    for rank, grade in enumerate(grades[:k], start=1):
        total += (2**grade - 1) / math.log2(rank + 1)
    return total


def ndcg_at_k(
    predicted_ids: Sequence[str],
    graded_pool: Mapping[str, int],
    k: int = 5,
) -> float:
    """收益为 2^等级−1，折损为 log2(名次+1)；理想收益为零时记 0。"""
    _validate_k(k)
    pool = _validate_graded_pool(graded_pool)
    ideal = ideal_dcg_at_k(pool, k)
    if ideal <= 0:
        return 0.0
    actual = _dcg_from_unique(_top_k_unique(predicted_ids, k), pool)
    return actual / ideal


def score_ranking(
    predicted_ids: Sequence[str],
    gold_ids: Iterable[str],
    graded_pool: Mapping[str, int] | None = None,
    *,
    k: int = 5,
) -> dict[str, Any]:
    """计算一组排名的全部指标，并显式返回空集与退化标记。"""
    _validate_k(k)
    gold = [chunk_id for chunk_id in gold_ids if isinstance(chunk_id, str)]
    predictions = list(predicted_ids)[:k]
    duplicates = sorted(
        {
            chunk_id
            for chunk_id in predictions
            if predictions.count(chunk_id) > 1
        }
    )
    result: dict[str, Any] = {
        "k": k,
        f"hit_at_{k}": hit_at_k(predictions, gold, k),
        "empty_predictions": len(predictions) == 0,
        "empty_gold": len(gold) == 0,
        "duplicate_prediction_ids": duplicates,
    }
    if graded_pool is None:
        result[f"recall_at_{k}"] = None
        result[f"ndcg_at_{k}"] = None
        result["graded_metrics_available"] = False
        result["empty_relevant_pool"] = False
        result["zero_ideal_dcg"] = False
        result["relevant_pool_size"] = None
        result["relevant_hits_in_top_k"] = None
        result["ungraded_prediction_ids"] = []
        return result

    pool = _validate_graded_pool(graded_pool)
    relevant = relevant_pool_ids(pool)
    unique_hits = _top_k_unique(predictions, k)
    fetched_relevant = {
        chunk_id for chunk_id, _ in unique_hits if chunk_id in relevant
    }
    ideal = ideal_dcg_at_k(pool, k)
    result.update(
        {
            f"recall_at_{k}": pool_recall_at_k(predictions, pool, k),
            f"ndcg_at_{k}": ndcg_at_k(predictions, pool, k),
            "graded_metrics_available": True,
            "empty_relevant_pool": len(relevant) == 0,
            "zero_ideal_dcg": ideal <= 0,
            "relevant_pool_size": len(relevant),
            "relevant_hits_in_top_k": len(fetched_relevant),
            "ungraded_prediction_ids": [
                chunk_id
                for chunk_id in predictions
                if chunk_id not in pool
            ],
        }
    )
    return result
