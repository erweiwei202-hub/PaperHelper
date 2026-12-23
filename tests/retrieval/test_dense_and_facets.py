import json
import math

import numpy as np
import pytest

from myagent.chunk_store import load_chunk_records
from myagent.corpus import PROJECT_ROOT
from myagent.dense import DenseIndex
from myagent.facet_eval import map_evidence, score_ranking


def test_faiss_cosine_keeps_block_ids_and_limits_short_results():
    vectors = np.array([[10, 10], [1, 0], [-1, 0]], dtype=np.float32)
    index = DenseIndex(["b", "a", "c"], vectors)
    hits = index.search(np.array([2, 0]))
    assert [key for key, _ in hits] == ["a", "b", "c"]
    assert [score for _, score in hits] == pytest.approx([1, 1 / math.sqrt(2), -1])
    assert vectors[0, 0] == 10
    with pytest.raises(ValueError, match="范数"):
        index.search(np.zeros(2))


def test_dev001_mapping_and_complementary_evidence(dev001_text_dir):
    path = PROJECT_ROOT / "data/retrieval/dev/DEV-001.json"
    question = json.loads(path.read_text(encoding="utf-8"))
    chunks = load_chunk_records()
    mapped = map_evidence(question, chunks, text_dir=dev001_text_dir)
    by_start = {
        chunk["line_start"]: mapped[chunk["chunk_id"]]
        for chunk in chunks if chunk["chunk_id"] in mapped
    }
    required = set(question["facets"])
    assert by_start == {
        194: required, 264: required, 1522: required,
        2459: {"F1"}, 2493: {"F2"},
    }
    pool = {"C": by_start[2459], "D": by_start[2493], "X": set()}
    scores = score_ranking(required, pool, ["C", "X", "D"], ["C", "D", "X"])
    assert all(value == 1 for value in scores.values())


def test_duplicate_support_and_unreviewed_candidates():
    pool = {"A": {"F1", "F2"}, "C": {"F1"}, "E": {"F1"}}
    scores = score_ranking({"F1", "F2"}, pool, ["C", "E"], ["C", "E"])
    assert scores["facet_recall_at_5"] == scores["facet_recall_at_20"] == 0.5
    assert scores["complete_evidence_hit_at_5"] == 0
    expected = (0.5 + 0.5 / math.log2(3)) / (1 + 0.5 / math.log2(3) + 0.25)
    assert scores["ndcg_at_5"] == pytest.approx(expected)
    with pytest.raises(ValueError, match="待审"):
        score_ranking({"F1", "F2"}, pool, ["X"], ["X"])
