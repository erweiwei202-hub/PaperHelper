import json
from pathlib import Path

import pytest


def test_clean_document_repairs_conservative_line_end_hyphen_and_tracks_lines() -> None:
    from myagent.corpus.chunking import clean_document

    raw_text = (
        "We reinforce agents not by updating weights, but in-\n"
        "stead through linguistic feedback.\n"
        "We build SELF-\n"
        "RAG on a\n"
        "standard LM.\n"
        "\n"
        "Second paragraph\n"
        "continues here.\n"
    )

    document = clean_document("toy", raw_text)

    assert document.text == (
        "We reinforce agents not by updating weights, but instead through "
        "linguistic feedback. We build SELF-RAG on a standard LM. "
        "Second paragraph continues here."
    )
    assert len(document.provenance) == len(document.text)
    instead_start = document.text.index("instead")
    assert document.provenance[instead_start] == 1
    assert document.provenance[instead_start + len("instead") - 1] == 2
    assert document.provenance[document.text.index("SELF-RAG")] == 3
    assert document.provenance[document.text.index("SELF-RAG") + 5] == 4
    assert [
        (paragraph.text, paragraph.line_start, paragraph.line_end)
        for paragraph in document.paragraphs
    ] == [
        (
            "We reinforce agents not by updating weights, but instead through "
            "linguistic feedback. We build SELF-RAG on a standard LM.",
            1,
            5,
        ),
        ("Second paragraph continues here.", 7, 8),
    ]


def test_clean_document_keeps_letter_range_hyphens_and_normalizes_whitespace() -> None:
    from myagent.corpus.chunking import clean_document

    raw_text = "SELF-\nRAG with\tspaces 123-\nbased foo-\nbar\n"

    document = clean_document("toy", raw_text)

    assert document.text == "SELF-RAG with spaces 123-based foobar"
    assert len(document.provenance) == len(document.text)
    self_rag_start = document.text.index("SELF-RAG")
    assert document.provenance[self_rag_start : self_rag_start + 5] == (1,) * 5
    assert document.provenance[self_rag_start + 5 : self_rag_start + 8] == (2,) * 3
    based_start = document.text.index("123-based")
    assert document.provenance[based_start + 4] == 3
    foobar_start = document.text.index("foobar")
    assert document.provenance[foobar_start] == 3
    assert document.provenance[foobar_start + 5] == 4


def test_reflexion_cleaning_turns_in_stead_into_instead() -> None:
    from myagent.corpus.chunking import clean_document, load_document

    raw_text = Path("reference/corpus/papers/text/reflexion.txt").read_text(
        encoding="utf-8"
    )
    document = clean_document("reflexion", raw_text)

    sentence = (
        "not by updating weights, but instead through linguistic feedback"
    )
    sentence_start = document.text.index(sentence)
    instead_start = sentence_start + sentence.index("instead")
    instead_end = instead_start + len("instead")

    assert "in- stead" not in document.text
    assert set(document.provenance[instead_start:instead_end]) == {34, 35}
    assert document.raw_lines[33].rstrip().endswith("in-")
    assert document.raw_lines[34].lstrip().startswith("stead")

    loaded = load_document("reflexion")
    assert loaded.text == document.text
    assert loaded.provenance == document.provenance


def test_paragraph_chunks_keep_paragraph_boundaries_and_line_provenance() -> None:
    from myagent.corpus.chunking import ChunkingPolicy, chunk_document, clean_document

    document = clean_document(
        "toy",
        "First line\nsecond line.\n\nThird paragraph.\n",
    )

    chunks = chunk_document(document, ChunkingPolicy(method="paragraph"))

    assert [chunk.text for chunk in chunks] == [
        "First line second line.",
        "Third paragraph.",
    ]
    assert [
        (chunk.index, chunk.char_start, chunk.char_end, chunk.line_start, chunk.line_end)
        for chunk in chunks
    ] == [
        (0, 0, 23, 1, 2),
        (1, 24, 40, 4, 4),
    ]
    assert [
        (span.line_number, chunks[0].text[span.start : span.end])
        for span in chunks[0].line_spans
    ] == [(1, "First line"), (2, " second line.")]


def test_window_chunks_are_deterministic_with_overlap_tail_and_line_provenance() -> None:
    from myagent.corpus.chunking import ChunkingPolicy, chunk_document, clean_document

    document = clean_document(
        "toy",
        "abcdefghij\nklmnopqrst\nuvwxyz\n",
    )
    policy = ChunkingPolicy(method="window", window_size=10, overlap=3)

    first = chunk_document(document, policy)
    second = chunk_document(document, policy)

    assert first == second
    assert [chunk.text for chunk in first] == [
        "abcdefghij",
        "hij klmnop",
        "nopqrst uv",
        " uvwxyz",
    ]
    assert [
        (chunk.index, chunk.char_start, chunk.char_end, chunk.line_start, chunk.line_end)
        for chunk in first
    ] == [
        (0, 0, 10, 1, 1),
        (1, 7, 17, 1, 2),
        (2, 14, 24, 2, 3),
        (3, 21, 28, 3, 3),
    ]
    assert first[1].text[:3] == "hij"
    assert [
        (span.line_number, first[1].text[span.start : span.end])
        for span in first[1].line_spans
    ] == [(1, "hij"), (2, " klmnop")]
    assert policy.policy_id == "window_10_3"
    assert policy.step == 7


def test_empty_document_and_invalid_window_policy_are_handled() -> None:
    from myagent.corpus.chunking import ChunkingPolicy, chunk_document, clean_document

    empty = clean_document("empty", "")
    assert chunk_document(empty, ChunkingPolicy()) == []
    assert chunk_document(empty, ChunkingPolicy(method="paragraph")) == []

    with pytest.raises(ValueError, match="overlap"):
        ChunkingPolicy(method="window", window_size=100, overlap=100)
    with pytest.raises(ValueError, match="overlap"):
        ChunkingPolicy(method="window", window_size=100, overlap=-1)
    with pytest.raises(ValueError, match="window_size"):
        ChunkingPolicy(method="window", window_size=0, overlap=0)
    with pytest.raises(ValueError):
        ChunkingPolicy(method="unknown")


def test_project_chunking_policy_selects_window_1000_200(tmp_path: Path) -> None:
    from myagent.corpus.chunking import ChunkingPolicy, load_chunking_policy

    policy = load_chunking_policy()

    assert policy == ChunkingPolicy(method="window", window_size=1000, overlap=200)
    assert policy.policy_id == "window_1000_200"
    assert policy.step == 800

    config_path = tmp_path / "chunking.json"
    config_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "policy_id": "window_1000_200",
                "method": "window",
                "window_size": 1000,
                "overlap": 200,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    assert load_chunking_policy(config_path) == ChunkingPolicy(
        method="window", window_size=1000, overlap=200
    )
