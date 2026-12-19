import json
from pathlib import Path

import pytest


def build_toy_retriever(tmp_path: Path):
    from myagent.retrieval.bm25 import build_bm25_index
    from myagent.corpus.chunk_store import build_chunk_store
    from myagent.retrieval import PaperRetriever

    texts = {
        "toy-a": ("Paper A", "retrieval retrieval retrieval\n"),
        "toy-b": ("Paper B", "retrieval retrieval\n"),
        "toy-c": ("Paper C", "retrieval reflection\n"),
        "toy-d": ("Paper D", "retrieval memory\n"),
        "toy-e": ("Paper E", "retrieval buffer\n"),
        "toy-f": ("Paper F", "retrieval tokens\n"),
    }
    metadata_path = tmp_path / "papers_meta.jsonl"
    metadata_path.write_text(
        "\n".join(
            json.dumps({"paper_id": paper_id, "title": title}, ensure_ascii=False)
            for paper_id, (title, _) in texts.items()
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    text_dir = tmp_path / "text"
    text_dir.mkdir()
    for paper_id, (_, text) in texts.items():
        (text_dir / f"{paper_id}.txt").write_text(
            text, encoding="utf-8", newline="\n"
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
    bm25_config_path = tmp_path / "bm25.json"
    bm25_config_path.write_text(
        Path("configs/bm25.json").read_text(encoding="utf-8"),
        encoding="utf-8",
        newline="\n",
    )
    index_path = tmp_path / "index" / "bm25.sqlite"
    manifest_path = tmp_path / "index" / "bm25_manifest.json"
    build_bm25_index(
        chunks_path=chunks_path,
        chunks_manifest_path=chunks_manifest_path,
        chunk_config_path=chunk_config_path,
        metadata_path=metadata_path,
        text_dir=text_dir,
        config_path=bm25_config_path,
        index_path=index_path,
        manifest_path=manifest_path,
    )
    return PaperRetriever(
        config_path=bm25_config_path,
        index_path=index_path,
        manifest_path=manifest_path,
        chunks_path=chunks_path,
        chunks_manifest_path=chunks_manifest_path,
        chunk_config_path=chunk_config_path,
        metadata_path=metadata_path,
        text_dir=text_dir,
    )


def test_search_papers_reuses_bm25_and_returns_top_five_evidence_blocks(
    tmp_path: Path,
) -> None:
    retriever = build_toy_retriever(tmp_path)

    result = retriever.search_papers("retrieval", top_k=5)

    assert result["tool"] == "search_papers"
    assert result["query"] == "retrieval"
    assert result["top_k"] == 5
    hits = result["hits"]
    assert len(hits) == 5
    assert [hit["rank"] for hit in hits] == [1, 2, 3, 4, 5]
    required_fields = {
        "rank",
        "score",
        "chunk_id",
        "paper_id",
        "title",
        "section",
        "line_start",
        "line_end",
        "text",
    }
    for hit in hits:
        assert required_fields <= set(hit)
        assert hit["score"] > 0
        assert hit["text"].startswith("retrieval")


def test_retrieve_chunk_resolves_a_bm25_candidate_to_source_lines(
    tmp_path: Path,
) -> None:
    retriever = build_toy_retriever(tmp_path)
    hit = retriever.search_papers("reflection", top_k=1)["hits"][0]

    resolved = retriever.retrieve_chunk(hit["chunk_id"])

    assert resolved["chunk"]["chunk_id"] == hit["chunk_id"]
    assert resolved["chunk"]["paper_id"] == hit["paper_id"] == "toy-c"
    assert resolved["chunk"]["section"] == hit["section"]
    assert resolved["chunk"]["line_start"] == hit["line_start"]
    assert resolved["chunk"]["line_end"] == hit["line_end"]
    assert resolved["paper"]["title"] == hit["title"] == "Paper C"
    assert resolved["source_lines"] == [
        {"line": 1, "text": "retrieval reflection"}
    ]


def test_search_papers_returns_empty_hits_and_rejects_more_than_top_five(
    tmp_path: Path,
) -> None:
    retriever = build_toy_retriever(tmp_path)

    empty = retriever.search_papers("zzqxjv", top_k=5)

    assert empty["hits"] == []

    with pytest.raises(ValueError, match="不能超过 5"):
        retriever.search_papers("retrieval", top_k=6)


def test_retrieve_chunk_rejects_unknown_id_in_toy_store(
    tmp_path: Path,
) -> None:
    retriever = build_toy_retriever(tmp_path)

    with pytest.raises(ValueError, match="未找到块 ID"):
        retriever.retrieve_chunk("toy:missing:l1-1:c0-1:000000000000")


def test_retrieve_chunk_reports_missing_store_files(tmp_path: Path) -> None:
    from myagent.retrieval import PaperRetriever

    retriever = PaperRetriever(
        chunks_path=tmp_path / "missing-chunks.jsonl",
        manifest_path=tmp_path / "missing-manifest.json",
    )

    with pytest.raises(FileNotFoundError):
        retriever.retrieve_chunk("not-a-real-chunk")


def test_corpus_status_validates_fresh_toy_store_and_index(
    tmp_path: Path,
) -> None:
    from myagent.retrieval.diagnostics import infer_retriever_paths, inspect_corpus_status

    retriever = build_toy_retriever(tmp_path)
    paths = infer_retriever_paths(retriever)
    status = inspect_corpus_status(**paths)

    assert status["corpus"]["available"] is True
    assert status["corpus"]["paper_count"] == 6
    assert status["corpus"]["chunk_count"] > 0
    assert status["corpus"]["fingerprint"]
    assert status["index"]["available"] is True
    assert status["index"]["row_count"] == status["corpus"]["chunk_count"]
    assert status["index"]["fingerprint"]
    search = retriever.search_papers("retrieval", top_k=1)
    assert (
        status["index"]["fingerprint"]
        == search["index_fingerprint_sha256"]
    )


def test_corpus_status_detects_metadata_change_as_stale(
    tmp_path: Path,
) -> None:
    from myagent.retrieval.diagnostics import infer_retriever_paths, inspect_corpus_status

    retriever = build_toy_retriever(tmp_path)
    paths = infer_retriever_paths(retriever)
    metadata_path = paths["metadata_path"]
    original = metadata_path.read_text(encoding="utf-8")
    metadata_path.write_text(
        original.replace("Paper A", "Paper A revised"),
        encoding="utf-8",
        newline="\n",
    )

    status = inspect_corpus_status(**paths)

    assert status["corpus"]["available"] is False
    assert "stale" in status["corpus"]["reason"]
    assert "元数据" in status["corpus"]["reason"]
    assert status["index"]["available"] is False
    assert "语料不可用" in status["index"]["reason"]


def test_corpus_status_detects_added_paper_in_metadata(
    tmp_path: Path,
) -> None:
    from myagent.retrieval.diagnostics import infer_retriever_paths, inspect_corpus_status

    retriever = build_toy_retriever(tmp_path)
    paths = infer_retriever_paths(retriever)
    metadata_path = paths["metadata_path"]
    metadata_path.write_text(
        metadata_path.read_text(encoding="utf-8")
        + json.dumps({"paper_id": "toy-g", "title": "Paper G"})
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (paths["text_dir"] / "toy-g.txt").write_text(
        "retrieval extra\n", encoding="utf-8", newline="\n"
    )

    status = inspect_corpus_status(**paths)

    assert status["corpus"]["available"] is False
    assert "新增论文" in status["corpus"]["reason"]


def test_corpus_status_detects_corpus_manifest_fingerprint_tampering(
    tmp_path: Path,
) -> None:
    from myagent.retrieval.diagnostics import infer_retriever_paths, inspect_corpus_status

    retriever = build_toy_retriever(tmp_path)
    paths = infer_retriever_paths(retriever)
    manifest_path = paths["chunks_manifest_path"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["corpus"]["fingerprint_sha256"] = "0" * 64
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    status = inspect_corpus_status(**paths)

    assert status["corpus"]["available"] is False
    assert "指纹" in status["corpus"]["reason"]


def test_corpus_status_detects_index_content_fingerprint_tampering(
    tmp_path: Path,
) -> None:
    import sqlite3
    from myagent.retrieval.diagnostics import infer_retriever_paths, inspect_corpus_status

    retriever = build_toy_retriever(tmp_path)
    paths = infer_retriever_paths(retriever)
    connection = sqlite3.connect(paths["bm25_index_path"])
    try:
        connection.execute(
            "UPDATE chunks SET text = text || ' tampered' WHERE rowid = 1"
        )
        connection.commit()
    finally:
        connection.close()

    status = inspect_corpus_status(**paths)

    assert status["corpus"]["available"] is True
    assert status["index"]["available"] is False
    assert "指纹" in status["index"]["reason"]


@pytest.mark.parametrize(
    "case",
    [
        "store_not_object",
        "policy_not_object",
        "corpus_not_object",
        "papers_not_object_list",
        "paper_entry_without_id",
        "paper_count_boolean",
        "paper_count_string",
        "paper_count_negative",
        "paper_count_mismatch",
    ],
)
def test_malformed_chunk_manifest_is_reported_as_structured_unavailable(
    tmp_path: Path, case: str
) -> None:
    from myagent.retrieval.diagnostics import infer_retriever_paths, inspect_corpus_status

    retriever = build_toy_retriever(tmp_path)
    paths = infer_retriever_paths(retriever)
    manifest_path = paths["chunks_manifest_path"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if case == "store_not_object":
        manifest["store"] = []
    elif case == "policy_not_object":
        manifest["policy"] = []
    elif case == "corpus_not_object":
        manifest["corpus"] = []
    elif case == "papers_not_object_list":
        manifest["corpus"]["papers"] = ["toy-a"]
    elif case == "paper_entry_without_id":
        manifest["corpus"]["papers"][0] = {"title": "Paper A"}
    elif case == "paper_count_boolean":
        manifest["corpus"]["paper_count"] = True
    elif case == "paper_count_string":
        manifest["corpus"]["paper_count"] = "6"
    elif case == "paper_count_negative":
        manifest["corpus"]["paper_count"] = -1
    elif case == "paper_count_mismatch":
        manifest["corpus"]["paper_count"] = 5
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    status = inspect_corpus_status(**paths)

    assert status["corpus"]["available"] is False
    assert "块库清单" in status["corpus"]["reason"]
    assert status["index"]["available"] is False
    assert "语料不可用" in status["index"]["reason"]
    with pytest.raises(ValueError, match="块库清单"):
        retriever.search_papers("retrieval", top_k=1)
