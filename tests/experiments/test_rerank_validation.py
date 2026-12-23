import pytest

from myagent.rerank_validation import compare_score_runs


def test_compare_score_runs_reports_bias_rank_and_top5_changes():
    pairs = [
        {"query": "q1", "chunk_id": "a", "text": "a", "text_sha256": "a" * 64},
        {"query": "q1", "chunk_id": "b", "text": "b", "text_sha256": "b" * 64},
        {"query": "q1", "chunk_id": "c", "text": "c", "text_sha256": "c" * 64},
        {"query": "q2", "chunk_id": "d", "text": "d", "text_sha256": "d" * 64},
    ]
    report = compare_score_runs(
        pairs,
        low_scores=[3.0, 2.0, 1.0, 0.5],
        high_scores=[3.02, 1.98, 1.01, 0.49],
        low_identity={"precision": "int8"},
        high_identity={"precision": "fp16"},
    )

    assert report["pair_count"] == 4
    assert report["max_score_abs_difference"] == pytest.approx(0.02)
    assert report["mean_score_abs_difference"] == pytest.approx(0.015)
    assert report["rank_order_equal"] is True
    assert report["top5_set_equal"] is True
    assert report["top5_order_equal"] is True
    assert report["low_precision"] == {"precision": "int8"}
    assert report["high_precision"] == {"precision": "fp16"}


def test_compare_score_runs_detects_top5_and_order_change():
    pairs = [
        {"query": "q", "chunk_id": f"c{index}", "text": "x", "text_sha256": "a" * 64}
        for index in range(6)
    ]
    report = compare_score_runs(
        pairs,
        low_scores=[6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
        high_scores=[6.0, 5.0, 4.0, 3.0, 0.5, 7.0],
        low_identity={"precision": "int8"},
        high_identity={"precision": "fp16"},
    )
    assert report["rank_order_equal"] is False
    assert report["top5_set_equal"] is False
    assert report["top5_order_equal"] is False
    assert report["changed_top5_queries"] == ["q"]
