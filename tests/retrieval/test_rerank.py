import math
from types import SimpleNamespace

import numpy as np
import pytest

from myagent.rerank import (
    CrossEncoderReranker,
    PairScoreCache,
    ensure_model_files,
)


class _Encoding:
    def __init__(self, ids):
        self.ids = ids


class _FakeTokenizer:
    def __init__(self, token_map):
        self.token_map = token_map

    def encode(self, text, *, add_special_tokens=False):
        assert add_special_tokens is False
        return _Encoding(list(self.token_map[text]))


class _FakeSession:
    def __init__(self):
        self.feeds = []

    def run(self, output_names, feed):
        assert output_names == ["logits"]
        self.feeds.append(feed)
        ids = feed["input_ids"]
        mask = feed["attention_mask"]
        scores = (ids * mask).sum(axis=1, dtype=np.float64)
        return [scores.reshape((-1, 1))]


def _tokenizer_reranker(max_length=16, batch_size=2):
    reranker = object.__new__(CrossEncoderReranker)
    reranker.tokenizer = _FakeTokenizer(
        {
            "query": [10, 11],
            "doc-a": [20, 21, 22],
            "doc-b": [30],
            "doc-c": [40, 41, 42, 43],
        }
    )
    reranker.cls_token_id = 0
    reranker.pad_token_id = 1
    reranker.sep_token_id = 2
    reranker.max_length = max_length
    reranker.batch_size = batch_size
    reranker.inputs = ["input_ids", "attention_mask", "token_type_ids"]
    reranker.outputs = ["logits"]
    reranker.output_name = "logits"
    reranker.session = _FakeSession()
    return reranker


def test_ensure_model_files_reports_retryable_download_hint(tmp_path):
    with pytest.raises(FileNotFoundError) as error:
        ensure_model_files(tmp_path, precision="int8")
    message = str(error.value)
    assert "onnx/model_int8.onnx" in message
    assert "download_if_missing=True" in message
    assert "precision='int8'" in message


def test_pair_score_cache_invalidates_every_identity_input(tmp_path):
    cache_identity = {
        "model": "model-a",
        "precision": "int8",
        "text_sha256": "a" * 64,
    }
    with PairScoreCache(
        tmp_path / "cache-a", cache_identity=cache_identity
    ) as cache:
        cache.store(
            query="query-a",
            chunk_id="chunk-a",
            text_sha256="1" * 64,
            score=0.75,
        )
        assert (
            cache.lookup(
                query="query-a",
                chunk_id="chunk-a",
                text_sha256="1" * 64,
            )
            == 0.75
        )
        assert (
            cache.lookup(
                query="query-b",
                chunk_id="chunk-a",
                text_sha256="1" * 64,
            )
            is None
        )
        assert (
            cache.lookup(
                query="query-a",
                chunk_id="chunk-b",
                text_sha256="1" * 64,
            )
            is None
        )
        assert (
            cache.lookup(
                query="query-a",
                chunk_id="chunk-a",
                text_sha256="2" * 64,
            )
            is None
        )
    with PairScoreCache(
        tmp_path / "cache-a",
        cache_identity={**cache_identity, "model": "model-b"},
    ) as changed:
        assert (
            changed.lookup(
                query="query-a",
                chunk_id="chunk-a",
                text_sha256="1" * 64,
            )
            is None
        )
    with PairScoreCache(
        tmp_path / "cache-a",
        cache_identity={**cache_identity, "batch_size": 1},
    ) as changed_batch:
        assert (
            changed_batch.lookup(
                query="query-a",
                chunk_id="chunk-a",
                text_sha256="1" * 64,
            )
            is None
        )


@pytest.mark.parametrize("bad_score", [math.nan, math.inf, -math.inf])
def test_pair_score_cache_never_stores_nonfinite_scores(tmp_path, bad_score):
    with PairScoreCache(
        tmp_path / "cache",
        cache_identity={"model": "model-a"},
    ) as cache:
        with pytest.raises(ValueError):
            cache.store(
                query="query",
                chunk_id="chunk",
                text_sha256="a" * 64,
                score=bad_score,
            )
        assert (
            cache.lookup(
                query="query",
                chunk_id="chunk",
                text_sha256="a" * 64,
            )
            is None
        )


def test_tokenize_pair_preserves_query_and_truncates_document_tail():
    reranker = _tokenizer_reranker(max_length=12)
    reranker.tokenizer = _FakeTokenizer(
        {
            "query": [10, 11],
            "doc": list(range(100, 120)),
        }
    )
    feature = reranker.tokenize_pair("query", "doc")
    assert feature["input_ids"] == [
        0,
        10,
        11,
        2,
        2,
        100,
        101,
        102,
        103,
        104,
        105,
        2,
    ]
    assert feature["record"] == {
        "query_tokens": 2,
        "document_tokens": 20,
        "original_tokens": 22,
        "input_tokens": 12,
        "kept_query_tokens": 2,
        "kept_document_tokens": 6,
        "truncated_query_tokens": 0,
        "truncated_document_tokens": 14,
        "truncated_tokens": 14,
        "truncated_side": "document",
        "first_dropped_position": 6,
        "truncation_positions": {
            "query": None,
            "document": 6,
        },
    }


def test_tokenize_pair_records_both_sides_when_query_and_document_overflow():
    reranker = _tokenizer_reranker(max_length=8)
    reranker.tokenizer = _FakeTokenizer(
        {
            "query": list(range(10, 18)),
            "doc": [20, 21, 22],
        }
    )
    record = reranker.tokenize_pair("query", "doc")["record"]
    assert record["query_tokens"] == 8
    assert record["document_tokens"] == 3
    assert record["input_tokens"] == 8
    assert record["kept_query_tokens"] == 4
    assert record["kept_document_tokens"] == 0
    assert record["truncated_query_tokens"] == 4
    assert record["truncated_document_tokens"] == 3
    assert record["truncated_tokens"] == 7
    assert record["truncated_side"] == "both"
    assert record["truncation_positions"] == {
        "query": 4,
        "document": 0,
    }


def test_batch_scores_match_single_pair_scores_and_padding_contract():
    reranker = _tokenizer_reranker(max_length=24, batch_size=2)
    pairs = [
        {"query": "query", "text": "doc-a"},
        {"query": "query", "text": "doc-b"},
        {"query": "query", "text": "doc-c"},
    ]
    batched = reranker.score_pairs(pairs)
    assert batched["scores"] == [
        float(sum([0, 10, 11, 2, 2, 20, 21, 22, 2])),
        float(sum([0, 10, 11, 2, 2, 30, 2])),
        float(sum([0, 10, 11, 2, 2, 40, 41, 42, 43, 2])),
    ]
    assert batched["batch_size"] == 2
    assert batched["actual_max_length"] == 10
    assert len(reranker.session.feeds) == 2
    first_feed = reranker.session.feeds[0]
    assert first_feed["input_ids"].shape == (2, 9)
    assert first_feed["attention_mask"][0].tolist() == [1] * 9
    assert first_feed["attention_mask"][1].tolist() == [1] * 7 + [0] * 2
    assert first_feed["input_ids"][0, 8] == 2
    assert first_feed["input_ids"][1, 7] == 1
    assert np.all(first_feed["token_type_ids"] == 0)

    single = [
        reranker.score_pairs([pair])["scores"][0]
        for pair in pairs
    ]
    assert batched["scores"] == single
