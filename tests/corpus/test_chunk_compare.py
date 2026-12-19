import json
import subprocess
import sys
from pathlib import Path


EXPECTED_FACT_IDS = [
    "F1_reflexion_linguistic_feedback",
    "F2_selfrag_then_retrieve",
    "F3_selfrefine_bbh_gain",
    "F4_agentboard_final_success_metric",
    "F5_webarena_information_seeking",
]


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "myagent", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def test_t05_facts_artifact_has_five_ai_proposed_facts_with_honest_review() -> None:
    split = json.loads(Path("data/split.json").read_text(encoding="utf-8"))
    payload = json.loads(Path("data/t05_facts.json").read_text(encoding="utf-8"))

    assert payload["schema_version"] == 1
    assert payload["review_summary"]["independent_per_fact_human_annotation"] is False
    facts = payload["facts"]
    assert [fact["fact_id"] for fact in facts] == EXPECTED_FACT_IDS
    assert [fact["paper_id"] for fact in facts] == [
        "reflexion",
        "selfrag",
        "selfrefine",
        "agentboard",
        "webarena",
    ]
    for fact in facts:
        assert fact["paper_id"] in split["dev"]
        assert set(fact["anchors"]) == {"主体", "条件", "结论"}
        assert all(fact["anchors"].values())
        assert fact["review"]["origin"] == "ai_proposed"
        assert fact["review"]["per_fact_human_verified"] is False
        assert fact["review"]["accepted_as_policy_basis"] is True
        assert "未逐条" in fact["review"]["note"]


def test_duplicate_complete_blocks_are_counted_in_overlap_region() -> None:
    from myagent.corpus.chunking import ChunkingPolicy, chunk_document, clean_document
    from myagent.corpus.chunk_compare import summarize_chunks

    document = clean_document("toy", "XX alpha beta YY\n")
    chunks = chunk_document(
        document, ChunkingPolicy(method="window", window_size=14, overlap=11)
    )
    summary = summarize_chunks(
        "alpha beta",
        {"主体": ["alpha"], "条件": ["beta"], "结论": ["alpha beta"]},
        chunks,
    )

    assert summary["complete_chunk_count"] == 2
    assert summary["complete_chunk_ids"] == [0, 1]
    assert summary["extra_duplicate_blocks"] == 1


def test_live_comparison_reproduces_exploration_counts_and_decisive_cases(
    tmp_path: Path,
) -> None:
    from myagent.corpus.chunk_compare import run_chunk_comparison

    report = run_chunk_comparison(output_path=tmp_path / "comparison.json")

    assert report["schema_version"] == 1
    assert report["summary"]["fact_count"] == 5
    paragraph = report["summary"]["methods"]["paragraph"]
    window = report["summary"]["methods"]["window_1000_200"]
    assert (paragraph["complete_facts"], paragraph["extra_duplicate_blocks"]) == (2, 0)
    assert (window["complete_facts"], window["extra_duplicate_blocks"]) == (4, 0)
    assert paragraph["complete_fact_ids"] == [
        "F1_reflexion_linguistic_feedback",
        "F2_selfrag_then_retrieve",
    ]
    assert window["complete_fact_ids"] == [
        "F2_selfrag_then_retrieve",
        "F3_selfrefine_bbh_gain",
        "F4_agentboard_final_success_metric",
        "F5_webarena_information_seeking",
    ]
    assert window["incomplete_fact_ids"] == ["F1_reflexion_linguistic_feedback"]

    chosen = report["chosen_policy"]
    assert chosen["policy_id"] == "window_1000_200"
    assert chosen["selected_option"] == "A"
    assert chosen["selected_by"] == "learner"
    assert len(chosen["config_sha256"]) == 64
    assert len(report["facts_sha256"]) == 64
    assert len(report["split_sha256"]) == 64
    assert report["dev_corpus_stats"]["paper_count"] == 10
    assert report["dev_corpus_stats"]["paragraph_chunks"] == 6898
    assert report["dev_corpus_stats"]["window_chunks"] == 1315
    assert report["dev_corpus_stats"]["max_window_chunk_chars"] == 1000

    facts = {fact["fact_id"]: fact for fact in report["facts"]}
    assert facts["F1_reflexion_linguistic_feedback"]["clean_quote_chars"] == 330
    assert facts["F1_reflexion_linguistic_feedback"]["quote_line_start"] == 33
    assert facts["F1_reflexion_linguistic_feedback"]["quote_line_end"] == 37
    f1 = facts["F1_reflexion_linguistic_feedback"]
    assert "instead" in f1["clean_quote"]
    assert "in- stead" not in f1["clean_quote"]
    assert f1["methods"]["paragraph"]["complete_chunk_ids"] == [10]
    assert f1["methods"]["window_1000_200"]["complete_chunk_ids"] == []
    assert [
        (chunk["chunk_index"], chunk["overlap_chars"])
        for chunk in f1["methods"]["window_1000_200"]["partial_chunks"]
    ] == [(0, 276), (1, 254)]

    expected = {
        "F2_selfrag_then_retrieve": (550, [65], [15]),
        "F3_selfrefine_bbh_gain": (452, [], [22]),
        "F4_agentboard_final_success_metric": (498, [], [6]),
        "F5_webarena_information_seeking": (356, [], [25]),
    }
    for fact_id, (quote_chars, paragraph_ids, window_ids) in expected.items():
        fact = facts[fact_id]
        assert fact["clean_quote_chars"] == quote_chars
        assert fact["methods"]["paragraph"]["complete_chunk_ids"] == paragraph_ids
        assert fact["methods"]["window_1000_200"]["complete_chunk_ids"] == window_ids
        assert fact["methods"]["paragraph"]["extra_duplicate_blocks"] == 0
        assert fact["methods"]["window_1000_200"]["extra_duplicate_blocks"] == 0
        for method in ("paragraph", "window_1000_200"):
            for chunk in fact["methods"][method]["complete_chunks"]:
                assert chunk["contains_clean_quote"] is True

    f3 = facts["F3_selfrefine_bbh_gain"]
    assert "gains with\n\nSELF-REFINE" in f3["raw_quote"]
    assert "gains with SELF-REFINE" in f3["clean_quote"]
    assert [
        chunk["chunk_index"]
        for chunk in f3["methods"]["paragraph"]["partial_chunks"]
    ] == [93, 94]


def test_chunk_compare_cli_is_repeatable_and_matches_saved_artifact(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"

    run_first = run_cli("chunk-compare", "--output", str(first))
    run_second = run_cli("chunk-compare", "--output", str(second))

    assert run_first.returncode == 0, run_first.stderr
    assert run_second.returncode == 0, run_second.stderr
    assert first.read_bytes() == second.read_bytes()
    saved_artifact = Path("data/t05_chunk_comparison.json")
    assert first.read_text(encoding="utf-8") == saved_artifact.read_text(
        encoding="utf-8"
    )
    assert "段落拼接：完整 2/5，额外重复块 0" in run_first.stdout
    assert "滑窗 1000/200：完整 4/5，额外重复块 0" in run_first.stdout
    assert "window_1000_200" in run_first.stdout
    assert "对照报告已写入" in run_first.stdout
    assert str(first) in run_first.stdout
