"""检索排名指标回归测试。"""

import math

import pytest


def toy_graded_pool() -> dict[str, int]:
    """10 个相关块（1 个 2 级、9 个 1 级）与 15 个 0 级无关块。"""
    pool = {"rel-1": 2}
    for index in range(2, 11):
        pool[f"rel-{index}"] = 1
    for index in range(1, 16):
        pool[f"irr-{index}"] = 0
    return pool


IDEAL_DCG_AT_5 = 4.948459118879392


def test_five_toy_rankings_match_hand_calculations() -> None:
    from myagent.evaluation.metrics import score_ranking

    pool = toy_graded_pool()
    cases = [
        (
            "首位命中",
            ["rel-1", "irr-1", "irr-2", "irr-3", "irr-4"],
            1.0,
            0.1,
            0.6062493248765826,
        ),
        (
            "第五位命中",
            ["irr-1", "irr-2", "irr-3", "irr-4", "rel-1"],
            1.0,
            0.1,
            0.23452925321255158,
        ),
        (
            "多段相关",
            ["rel-1", "rel-2", "irr-1", "irr-2", "irr-3"],
            1.0,
            0.2,
            0.7337495705923308,
        ),
        (
            "空结果",
            [],
            0.0,
            0.0,
            0.0,
        ),
        (
            "重复 ID",
            ["rel-1", "rel-1", "irr-1", "irr-2", "irr-3"],
            1.0,
            0.1,
            0.6062493248765826,
        ),
    ]

    for name, predictions, expected_hit, expected_recall, expected_ndcg in cases:
        result = score_ranking(predictions, ["rel-1"], pool)
        assert result["hit_at_5"] == expected_hit, name
        assert result["recall_at_5"] == pytest.approx(
            expected_recall, rel=0, abs=1e-15
        ), name
        assert result["ndcg_at_5"] == pytest.approx(
            expected_ndcg, rel=0, abs=1e-15
        ), name

    assert score_ranking([], ["rel-1"], pool)["empty_predictions"] is True
    assert (
        score_ranking(
            ["rel-1", "rel-1", "irr-1", "irr-2", "irr-3"], ["rel-1"], pool
        )["ndcg_at_5"]
        == score_ranking(
            ["rel-1", "irr-1", "irr-2", "irr-3", "irr-4"], ["rel-1"], pool
        )["ndcg_at_5"]
    )


def test_ideal_dcg_matches_hand_formula() -> None:
    from myagent.evaluation.metrics import ideal_dcg_at_k

    assert ideal_dcg_at_k(toy_graded_pool()) == pytest.approx(
        IDEAL_DCG_AT_5, rel=0, abs=1e-15
    )


def test_graded_metrics_are_optional_without_a_pool() -> None:
    from myagent.evaluation.metrics import score_ranking

    result = score_ranking(["rel-1", "irr-1"], ["rel-1"], None)

    assert result["hit_at_5"] == 1.0
    assert result["recall_at_5"] is None
    assert result["ndcg_at_5"] is None
    assert result["graded_metrics_available"] is False


def test_empty_and_degenerate_inputs_are_safe() -> None:
    from myagent.evaluation.metrics import score_ranking

    empty_pool = score_ranking(["rel-1"], ["rel-1"], {})
    assert empty_pool["hit_at_5"] == 1.0
    assert empty_pool["recall_at_5"] == 0.0
    assert empty_pool["ndcg_at_5"] == 0.0
    assert empty_pool["graded_metrics_available"] is True
    assert empty_pool["empty_relevant_pool"] is True
    assert empty_pool["zero_ideal_dcg"] is True

    zero_grade_pool = score_ranking(
        ["irr-1"], [], {"irr-1": 0, "irr-2": 0}
    )
    assert zero_grade_pool["hit_at_5"] == 0.0
    assert zero_grade_pool["empty_gold"] is True
    assert zero_grade_pool["recall_at_5"] == 0.0
    assert zero_grade_pool["ndcg_at_5"] == 0.0
    assert zero_grade_pool["empty_relevant_pool"] is True

    no_predictions_no_gold = score_ranking([], [], {"irr-1": 0})
    assert no_predictions_no_gold["hit_at_5"] == 0.0
    assert no_predictions_no_gold["empty_predictions"] is True
    assert no_predictions_no_gold["empty_gold"] is True


def test_hit_requires_at_least_one_gold_id_in_top_five() -> None:
    from myagent.evaluation.metrics import hit_at_k

    assert hit_at_k(["irr-1", "rel-1"], ["rel-1", "rel-2"], 5) == 1.0
    assert hit_at_k(["irr-1", "irr-2"], ["rel-1", "rel-2"], 5) == 0.0
    assert hit_at_k(
        ["irr-1", "irr-2", "irr-3", "irr-4", "rel-2", "rel-1"],
        ["rel-1"],
        5,
    ) == 0.0
    assert hit_at_k([], ["rel-1"], 5) == 0.0
    assert hit_at_k(["rel-1"], [], 5) == 0.0


def test_duplicate_ids_count_once_in_recall_and_gain() -> None:
    from myagent.evaluation.metrics import ndcg_at_k, pool_recall_at_k

    pool = toy_graded_pool()
    duplicated = ["rel-1", "rel-1", "rel-2", "rel-2"]

    assert pool_recall_at_k(duplicated, pool, 5) == pytest.approx(
        0.2, rel=0, abs=1e-15
    )

    # 第 1 名 rel-1（2 级）计 3；第 2 名重复 ID 收益 0；
    # 第 3 名 rel-2（1 级）计 1/log2(4)=0.5；第 4 名重复 ID 收益 0。
    expected_dcg = 3.0 + 0.5
    assert ndcg_at_k(duplicated, pool, 5) == pytest.approx(
        expected_dcg / IDEAL_DCG_AT_5, rel=0, abs=1e-15
    )


def test_gains_use_two_to_the_grade_minus_one_and_log_discount() -> None:
    from myagent.evaluation.metrics import ndcg_at_k

    pool = {"rel-1": 0, "rel-2": 1, "rel-3": 2}
    predictions = ["rel-2", "rel-3", "irr-1"]

    expected_dcg = 1.0 / 1.0 + 3.0 / math.log2(3)
    expected_ideal = 3.0 / 1.0 + 1.0 / math.log2(3)
    assert ndcg_at_k(predictions, pool, 5) == pytest.approx(
        expected_dcg / expected_ideal, rel=0, abs=1e-15
    )


def test_invalid_k_or_negative_grade_raises_value_error() -> None:
    from myagent.evaluation.metrics import hit_at_k, ndcg_at_k

    with pytest.raises(ValueError):
        hit_at_k(["a"], ["a"], 0)
    with pytest.raises(ValueError):
        ndcg_at_k(["a"], {"a": -1}, 5)
