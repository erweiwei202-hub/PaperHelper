"""BM25 六文档玩具手算与文档加长演示。"""

from __future__ import annotations

import hashlib
import math
import sqlite3
from pathlib import Path
from typing import Any

from myagent.retrieval.bm25 import (
    DEFAULT_BM25_CONFIG_PATH,
    EXPECTED_BM25_PARAMETERS,
    _create_index_schema,
    _run_fts5_query,
    compose_fts5_query,
    load_bm25_config,
    tokenize_query,
)
from myagent.corpus import PROJECT_ROOT


DEFAULT_TOY_REPORT_PATH = PROJECT_ROOT / "data" / "t07_toy_bm25.json"
SCHEMA_VERSION = 1
TASK_NAME = "D02 T07"

TOY_DOCUMENTS_BEFORE = {
    "toy-doc1": "episodic memory memory",
    "toy-doc2": "episodic memory buffer",
    "toy-doc3": "reflection tokens",
    "toy-doc4": "reflection tokens reflection tokens",
    "toy-doc5": "alpha beta gamma",
    "toy-doc6": "delta epsilon zeta",
}
TOY_FILLER = "filler one two three four five six seven eight nine ten eleven"
TOY_DOCUMENTS_AFTER = {
    **TOY_DOCUMENTS_BEFORE,
    "toy-doc1": TOY_DOCUMENTS_BEFORE["toy-doc1"] + " " + TOY_FILLER,
}
TOY_QUERIES = ("memory memory", "episodic memory", "reflection tokens")


def _build_toy_connection(
    documents: dict[str, str], config: Any
) -> sqlite3.Connection:
    connection = sqlite3.connect(":memory:")
    _create_index_schema(connection, config)
    rows = []
    for rowid, (doc_id, text) in enumerate(
        sorted(documents.items()), start=1
    ):
        rows.append(
            (
                rowid,
                doc_id,
                0,
                doc_id,
                doc_id,
                "Toy",
                None,
                1,
                1,
                0,
                len(text),
                hashlib.sha256(text.encode("utf-8")).hexdigest(),
                len(text),
                text,
            )
        )
    connection.executemany(
        """
        INSERT INTO chunks(
            rowid, chunk_id, chunk_index, paper_id, title, section,
            section_heading_line, line_start, line_end, char_start,
            char_end, text_sha256, text_chars, text
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    connection.execute(
        """
        INSERT INTO chunks_fts(rowid, chunk_id, text)
        SELECT rowid, chunk_id, text FROM chunks
        """
    )
    return connection


def _formula_calculation(
    documents: dict[str, str],
    tokens: list[str],
    *,
    remove_diacritics: bool,
) -> dict[str, Any]:
    tokenized_documents = {
        doc_id: tokenize_query(
            text,
            remove_diacritics=remove_diacritics,
            deduplicate=False,
        )
        for doc_id, text in documents.items()
    }
    document_lengths = {
        doc_id: len(doc_tokens)
        for doc_id, doc_tokens in tokenized_documents.items()
    }
    document_count = len(tokenized_documents)
    total_tokens = sum(document_lengths.values())
    avgdl = total_tokens / document_count
    k1 = EXPECTED_BM25_PARAMETERS["k1"]
    b = EXPECTED_BM25_PARAMETERS["b"]
    idf_floor = EXPECTED_BM25_PARAMETERS["idf_floor"]

    terms: dict[str, Any] = {}
    for term in tokens:
        doc_ids = sorted(
            doc_id
            for doc_id, doc_tokens in tokenized_documents.items()
            if term in doc_tokens
        )
        df = len(doc_ids)
        idf = max(
            math.log(
                (document_count - df + 0.5) / (df + 0.5)
            ),
            idf_floor,
        )
        terms[term] = {"df": df, "doc_ids": doc_ids, "idf": idf}

    scores: dict[str, float] = {}
    details: dict[str, Any] = {}
    for doc_id, doc_tokens in tokenized_documents.items():
        dl = document_lengths[doc_id]
        tf_map: dict[str, int] = {}
        components: dict[str, Any] = {}
        score = 0.0
        for term in tokens:
            tf = doc_tokens.count(term)
            if tf == 0:
                continue
            idf = terms[term]["idf"]
            tf_part = (tf * (k1 + 1)) / (
                tf + k1 * (1 - b + b * dl / avgdl)
            )
            contribution = idf * tf_part
            score += contribution
            tf_map[term] = tf
            components[term] = {
                "tf": tf,
                "dl": dl,
                "idf": idf,
                "tf_part": tf_part,
                "contribution": contribution,
            }
        if tf_map:
            scores[doc_id] = score
            details[doc_id] = {
                "tf": tf_map,
                "dl": dl,
                "term_components": components,
            }

    return {
        "document_count": document_count,
        "total_tokens": total_tokens,
        "avgdl": avgdl,
        "document_lengths": document_lengths,
        "terms": terms,
        "scores": scores,
        "details": details,
    }


def _evaluate_documents(
    documents: dict[str, str],
    tokens: list[str],
    *,
    config: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    formula = _formula_calculation(
        documents,
        tokens,
        remove_diacritics=bool(config.remove_diacritics),
    )
    connection = _build_toy_connection(documents, config)
    try:
        rows = _run_fts5_query(
            connection, compose_fts5_query(tokens), len(documents)
        )
    finally:
        connection.close()

    hits: list[dict[str, Any]] = []
    for rank, row in enumerate(rows, start=1):
        doc_id = row[0]
        raw_score = float(row[11])
        reported_score = -raw_score
        expected_score = formula["scores"][doc_id]
        tolerance = 1e-9 * max(1.0, abs(expected_score))
        matches = abs(reported_score - expected_score) <= tolerance
        if not matches:
            raise ValueError(
                f"玩具 BM25 校验失败：{doc_id} 的 FTS5 分数 "
                f"{reported_score} 与手算公式 {expected_score} 不一致"
            )
        detail = formula["details"][doc_id]
        hits.append(
            {
                "rank": rank,
                "doc_id": doc_id,
                "score": reported_score,
                "raw_bm25": raw_score,
                "dl": detail["dl"],
                "tf": detail["tf"],
                "term_components": detail["term_components"],
                "formula_score": expected_score,
                "formula_matches_fts5": matches,
            }
        )

    formula_order = sorted(
        formula["scores"],
        key=lambda doc_id: (-formula["scores"][doc_id], doc_id),
    )
    fts_order = [hit["doc_id"] for hit in hits]
    if formula_order != fts_order:
        raise ValueError(
            f"玩具 BM25 排序失败：FTS5 顺序 {fts_order} 与手算公式 "
            f"{formula_order} 不一致"
        )

    section = {
        "avgdl": formula["avgdl"],
        "total_tokens": formula["total_tokens"],
        "formula_matches_fts5": True,
        "rank_order": fts_order,
        "hits": hits,
    }
    return section, formula


def _build_query_report(
    query: str, config: Any
) -> dict[str, Any]:
    remove_diacritics = bool(config.remove_diacritics)
    occurrence_tokens = tokenize_query(
        query,
        remove_diacritics=remove_diacritics,
        deduplicate=False,
    )
    tokens = tokenize_query(
        query, remove_diacritics=remove_diacritics
    )
    occurrences: dict[str, int] = {}
    for token in occurrence_tokens:
        occurrences[token] = occurrences.get(token, 0) + 1
    fts_query = compose_fts5_query(tokens)

    before, formula_before = _evaluate_documents(
        TOY_DOCUMENTS_BEFORE, tokens, config=config
    )
    after, _ = _evaluate_documents(
        TOY_DOCUMENTS_AFTER, tokens, config=config
    )

    all_doc_ids = sorted(
        set(before["rank_order"]) | set(after["rank_order"])
    )
    rank_changes: dict[str, Any] = {}
    for doc_id in all_doc_ids:
        before_rank = (
            before["rank_order"].index(doc_id) + 1
            if doc_id in before["rank_order"]
            else None
        )
        after_rank = (
            after["rank_order"].index(doc_id) + 1
            if doc_id in after["rank_order"]
            else None
        )
        if before_rank != after_rank:
            rank_changes[doc_id] = {
                "before": before_rank,
                "after": after_rank,
            }

    return {
        "query": query,
        "query_occurrences": occurrences,
        "query_tokens": tokens,
        "fts_query": fts_query,
        "terms": formula_before["terms"],
        "before": before,
        "after": after,
        "rank_changes": rank_changes,
    }


def build_toy_bm25_report(
    config_path: Path = DEFAULT_BM25_CONFIG_PATH,
) -> dict[str, Any]:
    config = load_bm25_config(config_path)
    before_stats = {
        "document_count": len(TOY_DOCUMENTS_BEFORE),
        "total_tokens": sum(
            len(
                tokenize_query(
                    text,
                    remove_diacritics=bool(config.remove_diacritics),
                    deduplicate=False,
                )
            )
            for text in TOY_DOCUMENTS_BEFORE.values()
        ),
    }
    before_stats["avgdl"] = (
        before_stats["total_tokens"] / before_stats["document_count"]
    )
    after_stats = {
        "document_count": len(TOY_DOCUMENTS_AFTER),
        "total_tokens": sum(
            len(
                tokenize_query(
                    text,
                    remove_diacritics=bool(config.remove_diacritics),
                    deduplicate=False,
                )
            )
            for text in TOY_DOCUMENTS_AFTER.values()
        ),
    }
    after_stats["avgdl"] = (
        after_stats["total_tokens"] / after_stats["document_count"]
    )
    document_lengths = {
        "before": {
            doc_id: len(
                tokenize_query(
                    text,
                    remove_diacritics=bool(config.remove_diacritics),
                    deduplicate=False,
                )
            )
            for doc_id, text in sorted(TOY_DOCUMENTS_BEFORE.items())
        },
        "after": {
            doc_id: len(
                tokenize_query(
                    text,
                    remove_diacritics=bool(config.remove_diacritics),
                    deduplicate=False,
                )
            )
            for doc_id, text in sorted(TOY_DOCUMENTS_AFTER.items())
        },
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "task": TASK_NAME,
        "purpose": (
            "用 6 篇玩具文档手算 TF/DF 与 BM25；加长第一篇文档，"
            "观察长度归一化如何改变排名"
        ),
        "config": {
            "sha256": config.sha256,
            "tokenizer": config.raw["tokenizer"],
            "query_composition": config.raw["query_composition"],
            "bm25": config.raw["bm25"],
        },
        "formula": {
            "idf": "ln((N - df + 0.5) / (df + 0.5))，小于 1e-6 时截断到 1e-6",
            "score": (
                "sum_t idf(t) * (tf * (k1 + 1)) / "
                "(tf + k1 * (1 - b + b * dl / avgdl))"
            ),
            "k1": EXPECTED_BM25_PARAMETERS["k1"],
            "b": EXPECTED_BM25_PARAMETERS["b"],
            "idf_floor": EXPECTED_BM25_PARAMETERS["idf_floor"],
            "raw_direction": "negative_is_better",
            "reported_score": "-bm25(chunks_fts)，越大越相关",
        },
        "documents": {
            "before": TOY_DOCUMENTS_BEFORE,
            "lengthened_document_id": "toy-doc1",
            "appended_filler": TOY_FILLER,
            "after": TOY_DOCUMENTS_AFTER,
        },
        "corpus_stats": {
            "before": before_stats,
            "after": after_stats,
        },
        "document_lengths": document_lengths,
        "queries": [
            _build_query_report(query, config) for query in TOY_QUERIES
        ],
    }
