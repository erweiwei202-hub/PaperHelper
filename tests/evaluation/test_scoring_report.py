import json
import subprocess
import sys
from pathlib import Path

import pytest


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _worked_question() -> dict:
    return {
        "id": "DEV-001",
        "type": "mechanism",
        "paper_hint": "explicit",
        "paper_ids": ["paper"],
        "facets": {
            "F1": "要点一",
            "F2": "要点二",
        },
    }


def _worked_pool() -> dict[str, list[str]]:
    pool = {
        "E1": ["F1", "F2"],
        "E2": ["F1", "F2"],
        "E3": ["F1", "F2"],
        "H1": ["F1"],
        "H2": ["F2"],
    }
    pool.update({f"I{index}": [] for index in range(1, 19)})
    return pool


def test_worked_example_reports_first_complete_rank_and_ndcg_change() -> None:
    from myagent.scoring_report import score_question_ranking

    irrelevant = [f"I{index}" for index in range(1, 19)]
    before_candidates = ["H1", *irrelevant[:4], "H2", *irrelevant[4:]]
    after_candidates = ["H1", "H2", *irrelevant]

    before = score_question_ranking(
        _worked_question(),
        _worked_pool(),
        set(),
        before_candidates,
        before_candidates[:5],
    )
    after = score_question_ranking(
        _worked_question(),
        _worked_pool(),
        set(),
        after_candidates,
        after_candidates[:5],
    )

    assert before["scoring_status"] == "scored"
    assert before["first_complete_rank"] == 6
    assert before["observed_depth"] == 20
    assert before["facet_recall_at_5"] == 0.5
    assert before["complete_evidence_hit_at_5"] == 0
    assert before["ndcg_at_5"] == pytest.approx(0.197, abs=0.001)

    assert after["first_complete_rank"] == 2
    assert after["facet_recall_at_5"] == 1
    assert after["complete_evidence_hit_at_5"] == 1
    assert after["ndcg_at_5"] == pytest.approx(0.321, abs=0.001)


def _question(
    question_id: str,
    *,
    question_type: str,
    paper_hint: str,
    facets: list[str],
) -> dict:
    question_text = f"{question_id} 的测试问题是什么？"
    return {
        "id": question_id,
        "type": question_type,
        "question": question_text,
        "standalone_query": question_text,
        "paper_hint": paper_hint,
        "paper_ids": ["paper"],
        "facets": {facet: f"要点 {facet}" for facet in facets},
        "evidence": [],
    }


def _write_questions(root: Path) -> None:
    _write_json(
        root / "dev" / "DEV-001.json",
        _question(
            "DEV-001",
            question_type="mechanism",
            paper_hint="explicit",
            facets=["F1", "F2"],
        ),
    )
    _write_json(
        root / "dev" / "DEV-002.json",
        _question(
            "DEV-002",
            question_type="cross_paper",
            paper_hint="implicit",
            facets=["F1"],
        ),
    )


def _write_run(
    root: Path,
    *,
    run_id: str,
    protocol: str,
    method: str,
    questions: dict[str, dict],
    rerank: dict | None = None,
    planned_ids: list[str] | None = None,
) -> Path:
    summary = {
        "schema_version": 1,
        "run_id": run_id,
        "run_version": f"version-{run_id}",
        "protocol": protocol,
        "method": method,
        "planned": len(planned_ids or questions),
        "planned_question_ids": sorted(planned_ids or questions),
    }
    if rerank is not None:
        summary["rerank"] = rerank
    _write_json(root / "summary.json", summary)
    for question_id, result in questions.items():
        _write_json(root / "questions" / f"{question_id}.json", result)
    return root


def _reviewed_annotations(root: Path) -> Path:
    path = root / "reviewed_pool.json"
    _write_json(
        path,
        {
            "annotation_version": 2,
            "pool_version": "pool-v2",
            "reviewed_pool": {
                "DEV-001": {
                    "A": ["F1", "F2"],
                    "B": ["F1"],
                    "C": ["F2"],
                    "X": [],
                },
                "DEV-002": {"Y": []},
            },
            "pending": {
                "DEV-001": [],
                "DEV-002": ["U"],
            },
            "disputed": {"DEV-001": [], "DEV-002": []},
        },
    )
    return path


def test_report_scores_valid_questions_groups_metadata_and_marks_pending(
    tmp_path: Path,
) -> None:
    from myagent.scoring_report import build_retrieval_report

    questions_root = tmp_path / "questions"
    _write_questions(questions_root)
    annotations = _reviewed_annotations(tmp_path)
    run = _write_run(
        tmp_path / "runs" / "bm25",
        run_id="p1-bm25-run",
        protocol="P1",
        method="bm25",
        questions={
            "DEV-001": {
                "question_id": "DEV-001",
                "status": "completed",
                "candidates": [
                    {"rank": 1, "chunk_id": "B", "score": 0.9},
                    {"rank": 2, "chunk_id": "X", "score": 0.5},
                    {"rank": 3, "chunk_id": "C", "score": 0.2},
                ],
                "direct_top5": [
                    {"rank": 1, "chunk_id": "B"},
                    {"rank": 2, "chunk_id": "X"},
                    {"rank": 3, "chunk_id": "C"},
                ],
                "elapsed_ms": 10.0,
            },
            "DEV-002": {
                "question_id": "DEV-002",
                "status": "completed",
                "candidates": [
                    {"rank": 1, "chunk_id": "U", "score": 1.0}
                ],
                "direct_top5": [{"rank": 1, "chunk_id": "U"}],
                "elapsed_ms": 20.0,
            },
        },
    )

    report = build_retrieval_report(
        [run],
        question_root=questions_root,
        annotations=annotations,
        stage="pilot",
    )

    assert report["stage"] == "pilot"
    assert report["annotation"]["version"] == 2
    config = report["configs"][0]
    assert config["run_id"] == "p1-bm25-run"
    assert config["planned"] == 2
    assert config["valid_count"] == 1
    assert config["scoring_status_counts"] == {
        "pending_review": 1,
        "scored": 1,
    }
    assert config["metrics"]["facet_recall_at_5"] == 1
    assert config["metrics"]["complete_evidence_hit_at_5"] == 1
    assert config["first_complete_rank"]["distribution"] == {"3": 1}
    assert config["groups"]["type"]["mechanism"]["valid_count"] == 1
    assert config["groups"]["paper_hint"]["implicit"]["valid_count"] == 0

    records = {
        item["question_id"]: item
        for item in report["question_results"]
        if item["config"]["run_id"] == "p1-bm25-run"
    }
    assert records["DEV-001"]["first_complete_rank"] == 3
    assert records["DEV-002"]["scoring_status"] == "pending_review"
    assert records["DEV-002"]["pending_ids"] == ["U"]


def test_pair_comparison_uses_only_common_valid_questions(tmp_path: Path) -> None:
    from myagent.scoring_report import build_retrieval_report

    questions_root = tmp_path / "questions"
    for question_id, question_type, facets in (
        ("DEV-001", "mechanism", ["F1", "F2"]),
        ("DEV-002", "multi_evidence", ["F1", "F2"]),
        ("DEV-003", "fact_lookup", ["F1"]),
    ):
        _write_json(
            questions_root / "dev" / f"{question_id}.json",
            _question(
                question_id,
                question_type=question_type,
                paper_hint="explicit",
                facets=facets,
            ),
        )
    annotations = tmp_path / "pair-reviewed.json"
    _write_json(
        annotations,
        {
            "annotation_version": 3,
            "pool_version": "pool-v3",
            "reviewed_pool": {
                "DEV-001": {"B": ["F1"], "C": ["F2"], "X": []},
                "DEV-002": {
                    "H1": ["F1"],
                    "H2": ["F2"],
                    "I1": [],
                    "I2": [],
                    "I3": [],
                    "I4": [],
                },
                "DEV-003": {"Z": ["F1"]},
            },
            "pending": {},
            "disputed": {},
        },
    )
    direct_results = {
        "DEV-001": {
            "status": "completed",
            "candidates": [
                {"chunk_id": "B"},
                {"chunk_id": "X"},
                {"chunk_id": "C"},
            ],
            "direct_top5": [
                {"chunk_id": "B"},
                {"chunk_id": "X"},
                {"chunk_id": "C"},
            ],
            "elapsed_ms": 10,
        },
        "DEV-002": {
            "status": "completed",
            "candidates": [
                {"chunk_id": "H1"},
                {"chunk_id": "I1"},
                {"chunk_id": "I2"},
                {"chunk_id": "I3"},
                {"chunk_id": "I4"},
                {"chunk_id": "H2"},
            ],
            "direct_top5": [
                {"chunk_id": "H1"},
                {"chunk_id": "I1"},
                {"chunk_id": "I2"},
                {"chunk_id": "I3"},
                {"chunk_id": "I4"},
            ],
            "elapsed_ms": 20,
        },
        "DEV-003": {
            "status": "completed",
            "candidates": [{"chunk_id": "Z"}],
            "direct_top5": [{"chunk_id": "Z"}],
            "elapsed_ms": 30,
        },
    }
    reranked_results = {
        "DEV-001": {
            "status": "completed",
            "candidates": direct_results["DEV-001"]["candidates"],
            "final_top5": [
                {"chunk_id": "C"},
                {"chunk_id": "B"},
                {"chunk_id": "X"},
            ],
            "elapsed_ms": 12,
            "rerank": {
                "requested_pairs": 3,
                "scored_pairs": 3,
                "cache_hits": 0,
                "cache_condition": "disabled",
            },
        },
        "DEV-002": {
            "status": "completed",
            "candidates": direct_results["DEV-002"]["candidates"],
            "final_top5": [
                {"chunk_id": "H1"},
                {"chunk_id": "H2"},
                {"chunk_id": "I1"},
                {"chunk_id": "I2"},
                {"chunk_id": "I3"},
            ],
            "elapsed_ms": 25,
            "rerank": {
                "requested_pairs": 6,
                "scored_pairs": 6,
                "cache_hits": 0,
                "cache_condition": "cold",
            },
        },
    }
    direct_run = _write_run(
        tmp_path / "runs" / "direct",
        run_id="p1-bm25",
        protocol="P1",
        method="bm25",
        questions=direct_results,
    )
    rerank_run = _write_run(
        tmp_path / "runs" / "rerank",
        run_id="p1-bm25-rerank",
        protocol="P1",
        method="bm25",
        questions=reranked_results,
        rerank={"model": "fixed-reranker"},
        planned_ids=["DEV-001", "DEV-002", "DEV-003"],
    )

    report = build_retrieval_report(
        [direct_run, rerank_run],
        question_root=questions_root,
        annotations=annotations,
        stage="pilot",
    )

    assert len(report["pair_comparisons"]) == 1
    pair = report["pair_comparisons"][0]
    assert pair["left_run_id"] == "p1-bm25"
    assert pair["right_run_id"] == "p1-bm25-rerank"
    assert pair["planned_count"] == 3
    assert pair["common_valid_question_ids"] == ["DEV-001", "DEV-002"]
    assert pair["improved"] == 1
    assert pair["tied"] == 1
    assert pair["regressed"] == 0
    assert pair["complete_hits_gained"] == ["DEV-002"]
    assert pair["complete_hits_lost"] == []
    assert pair["unpaired_reasons"]["DEV-003"]["left"] == "scored"
    assert pair["unpaired_reasons"]["DEV-003"]["right"] == "run_failed"


def test_report_splits_latency_by_cache_condition_and_totals_rerank_cost(
    tmp_path: Path,
) -> None:
    from myagent.scoring_report import build_retrieval_report

    questions_root = tmp_path / "questions"
    run_questions: dict[str, dict] = {}
    reviewed: dict[str, dict[str, list[str]]] = {}
    for index, condition in enumerate(("hit", "cold", "disabled"), start=1):
        question_id = f"DEV-00{index}"
        _write_json(
            questions_root / "dev" / f"{question_id}.json",
            _question(
                question_id,
                question_type="fact_lookup",
                paper_hint="explicit",
                facets=["F1"],
            ),
        )
        reviewed[question_id] = {"A": ["F1"]}
        run_questions[question_id] = {
            "status": "completed",
            "candidates": [{"chunk_id": "A"}],
            "final_top5": [{"chunk_id": "A"}],
            "elapsed_ms": index * 10,
            "cost_usd": index * 0.01,
            "stage_timings_ms": {
                "recall": index * 2,
                "rerank": index * 4,
            },
            "rerank": {
                "requested_pairs": index,
                "scored_pairs": index - (1 if condition == "hit" else 0),
                "cache_hits": 1 if condition == "hit" else 0,
                "cache_condition": condition,
                "inference_ms": index * 4,
            },
        }
    annotations = tmp_path / "timing-reviewed.json"
    _write_json(
        annotations,
        {
            "annotation_version": 4,
            "pool_version": "pool-v4",
            "reviewed_pool": reviewed,
            "pending": {},
            "disputed": {},
        },
    )
    run = _write_run(
        tmp_path / "runs" / "rerank",
        run_id="p1-bm25-rerank",
        protocol="P1",
        method="bm25",
        questions=run_questions,
        rerank={"model": "fixed-reranker"},
    )

    report = build_retrieval_report(
        [run],
        question_root=questions_root,
        annotations=annotations,
        stage="pilot",
    )
    config = report["configs"][0]

    assert config["latency_ms"]["sample_size"] == 3
    assert config["latency_ms"]["p50"] == pytest.approx(20)
    assert config["latency_ms"]["p95"] == pytest.approx(29)
    assert config["cost_usd"]["sample_size"] == 3
    assert config["cost_usd"]["total"] == pytest.approx(0.06)
    assert config["rerank"]["requested_pairs"] == 6
    assert config["rerank"]["scored_pairs"] == 5
    assert config["rerank"]["cache_hits"] == 1
    assert set(config["rerank"]["cache_conditions"]) == {
        "hit",
        "cold",
        "disabled",
    }
    hit = config["rerank"]["cache_conditions"]["hit"]
    assert hit["sample_size"] == 1
    assert hit["latency_ms"]["p50"] == 10
    assert hit["inference_ms"]["p50"] == 4
    assert config["stage_timings_ms"]["recall"]["p50"] == 4
    assert config["stage_timings_ms"]["rerank"]["p50"] == 8


def test_pair_comparison_only_uses_matched_timing_conditions(
    tmp_path: Path,
) -> None:
    from myagent.scoring_report import build_retrieval_report

    questions_root = tmp_path / "questions"
    _write_json(
        questions_root / "dev" / "DEV-001.json",
        _question(
            "DEV-001",
            question_type="fact_lookup",
            paper_hint="explicit",
            facets=["F1"],
        ),
    )
    annotations = tmp_path / "timing-pair.json"
    _write_json(
        annotations,
        {
            "annotation_version": 5,
            "pool_version": "pool-v5",
            "reviewed_pool": {"DEV-001": {"A": ["F1"]}},
            "pending": {},
            "disputed": {},
        },
    )
    result = {
        "status": "completed",
        "candidates": [{"chunk_id": "A"}],
        "direct_top5": [{"chunk_id": "A"}],
    }
    left = _write_run(
        tmp_path / "runs" / "left",
        run_id="left",
        protocol="P1",
        method="bm25",
        questions={
            "DEV-001": {**result, "elapsed_ms": 10, "cost_usd": 0.01}
        },
    )
    right = _write_run(
        tmp_path / "runs" / "right",
        run_id="right",
        protocol="P1",
        method="bm25",
        questions={
            "DEV-001": {**result, "elapsed_ms": 20, "cost_usd": 0.02}
        },
    )

    report = build_retrieval_report(
        [left, right],
        question_root=questions_root,
        annotations=annotations,
        stage="pilot",
    )
    timing = report["pair_comparisons"][0]["timing"]

    assert timing["matched_question_ids"] == ["DEV-001"]
    assert timing["unmatched"] == {}
    assert timing["latency_ms"]["left"]["p50"] == 10
    assert timing["latency_ms"]["right"]["p50"] == 20
    assert timing["latency_ms"]["delta_p50"] == 10
    assert timing["cost_usd"]["delta_total"] == pytest.approx(0.01)


def test_annotation_update_writes_new_immutable_report_and_preserves_old(
    tmp_path: Path,
) -> None:
    from myagent.scoring_report import (
        build_retrieval_report,
        write_retrieval_report,
    )

    questions_root = tmp_path / "questions"
    _write_json(
        questions_root / "dev" / "DEV-001.json",
        _question(
            "DEV-001",
            question_type="mechanism",
            paper_hint="explicit",
            facets=["F1", "F2"],
        ),
    )
    annotations = tmp_path / "reviewed.json"
    annotation_payload = {
        "annotation_version": 2,
        "pool_version": "pool-v2",
        "reviewed_pool": {
            "DEV-001": {"A": ["F1"], "B": ["F2"], "H1": ["F1"], "H2": []}
        },
        "pending": {},
        "disputed": {},
    }
    _write_json(annotations, annotation_payload)
    run = _write_run(
        tmp_path / "runs" / "bm25",
        run_id="p1-bm25",
        protocol="P1",
        method="bm25",
        questions={
            "DEV-001": {
                "status": "completed",
                "candidates": [
                    {"chunk_id": "A"},
                    {"chunk_id": "B"},
                ],
                "direct_top5": [
                    {"chunk_id": "A"},
                    {"chunk_id": "B"},
                ],
                "elapsed_ms": 10,
            }
        },
    )

    first = build_retrieval_report(
        [run],
        question_root=questions_root,
        annotations=annotations,
        stage="pilot",
    )
    output_root = tmp_path / "reports"
    first_written = write_retrieval_report(
        first, output_root=output_root
    )
    first_path = Path(first_written["report_path"])
    first_bytes = first_path.read_bytes()

    annotation_payload["annotation_version"] = 3
    annotation_payload["pool_version"] = "pool-v3"
    annotation_payload["reviewed_pool"]["DEV-001"]["H2"] = ["F2"]
    _write_json(annotations, annotation_payload)
    second = build_retrieval_report(
        [run],
        question_root=questions_root,
        annotations=annotations,
        stage="pilot",
    )
    second_written = write_retrieval_report(
        second, output_root=output_root
    )

    assert second["report_id"] != first["report_id"]
    assert first_path.is_file()
    assert first_path.read_bytes() == first_bytes
    assert Path(second_written["report_path"]).is_file()
    assert first_written["report_dir"] != second_written["report_dir"]
    manifest = json.loads(
        Path(first_written["manifest_path"]).read_text(encoding="utf-8")
    )
    assert manifest["annotation_version"] == 2
    assert manifest["ranking_inputs_replayed"] is True


def test_score_report_cli_writes_traceable_artifacts(tmp_path: Path) -> None:
    questions_root = tmp_path / "questions"
    _write_json(
        questions_root / "dev" / "DEV-001.json",
        _question(
            "DEV-001",
            question_type="fact_lookup",
            paper_hint="explicit",
            facets=["F1"],
        ),
    )
    annotations = tmp_path / "reviewed.json"
    _write_json(
        annotations,
        {
            "annotation_version": 2,
            "pool_version": "pool-v2",
            "reviewed_pool": {"DEV-001": {"A": ["F1"]}},
            "pending": {},
            "disputed": {},
        },
    )
    run = _write_run(
        tmp_path / "runs" / "bm25",
        run_id="p1-bm25",
        protocol="P1",
        method="bm25",
        questions={
            "DEV-001": {
                "status": "completed",
                "candidates": [{"chunk_id": "A"}],
                "direct_top5": [{"chunk_id": "A"}],
                "elapsed_ms": 10,
            }
        },
    )
    output_root = tmp_path / "reports"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "myagent",
            "score-report",
            "--run",
            str(run),
            "--question-root",
            str(questions_root),
            "--annotations",
            str(annotations),
            "--stage",
            "pilot",
            "--output-root",
            str(output_root),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "pilot" in completed.stdout
    assert "有效 1" in completed.stdout
    report_files = sorted(output_root.glob("report-*/report.json"))
    assert len(report_files) == 1
    report = json.loads(report_files[0].read_text(encoding="utf-8"))
    assert report["stage"] == "pilot"
    assert report["configs"][0]["run_id"] == "p1-bm25"


def _real_question(question_id: str) -> tuple[dict, dict[str, list[str]]]:
    path = (
        Path(__file__).parents[2]
        / "data"
        / "retrieval"
        / "dev"
        / f"{question_id}.json"
    )
    question = json.loads(path.read_text(encoding="utf-8"))
    pool: dict[str, set[str]] = {}
    for evidence in question["evidence"]:
        for chunk_id in evidence["mapped_chunk_ids"]:
            pool.setdefault(chunk_id, set()).update(evidence["facets"])
    return question, {
        chunk_id: sorted(facets) for chunk_id, facets in pool.items()
    }


def test_real_question_cases_deduplicate_facets_and_keep_partial_hit_incomplete() -> None:
    from myagent.scoring_report import score_question_ranking

    dev003, dev003_pool = _real_question("DEV-003")
    dev003_ids = list(dev003_pool)
    dev003_score = score_question_ranking(
        dev003,
        dev003_pool,
        set(),
        dev003_ids,
        dev003_ids,
    )
    assert dev003_score["facet_recall_at_20"] == 1
    assert dev003_score["facet_recall_at_5"] == 1
    assert dev003_score["first_complete_rank"] == 1

    dev009, dev009_pool = _real_question("DEV-009")
    table_and_ablation = [
        chunk_id
        for chunk_id, facets in dev009_pool.items()
        if facets == ["F3", "F4", "F5"]
    ]
    assert len(table_and_ablation) == 2
    dev009_score = score_question_ranking(
        dev009,
        dev009_pool,
        set(),
        table_and_ablation,
        table_and_ablation,
    )
    assert dev009_score["facet_recall_at_20"] == 0.5
    assert dev009_score["facet_recall_at_5"] == 0.5
    assert dev009_score["complete_evidence_hit_at_5"] == 0
    assert dev009_score["missing_facets_at_5"] == ["F1", "F2", "F6"]

    cross_paper, cross_paper_pool = _real_question("DEV-011")
    selfrefine_only = [
        chunk_id
        for chunk_id in cross_paper_pool
        if chunk_id.startswith("selfrefine:")
    ]
    cross_score = score_question_ranking(
        cross_paper,
        cross_paper_pool,
        set(),
        selfrefine_only,
        selfrefine_only,
    )
    assert cross_score["facet_recall_at_5"] == pytest.approx(1 / 3)
    assert cross_score["complete_evidence_hit_at_5"] == 0
    assert cross_score["first_complete_rank"] is None


def test_empty_pending_missing_ideal_and_failed_states_are_distinct() -> None:
    from myagent.scoring_report import score_question_ranking

    question = _question(
        "DEV-001",
        question_type="fact_lookup",
        paper_hint="explicit",
        facets=["F1"],
    )
    empty = score_question_ranking(
        question,
        {},
        set(),
        [],
        [],
        execution_status="completed_empty",
    )
    pending = score_question_ranking(
        question,
        {},
        {"U"},
        ["U"],
        ["U"],
    )
    missing = score_question_ranking(
        question,
        {"X": []},
        set(),
        ["X"],
        ["X"],
    )
    failed = score_question_ranking(
        question,
        {},
        set(),
        [],
        [],
        execution_status="failed",
        error_type="model_error",
        error="模型失败",
    )

    assert empty["scoring_status"] == "scored_empty"
    assert empty["complete_evidence_hit_at_5"] == 0
    assert pending["scoring_status"] == "pending_review"
    assert pending["pending_ids"] == ["U"]
    assert missing["scoring_status"] == "missing_ideal_positives"
    assert failed["scoring_status"] == "run_failed"
    assert failed["error_type"] == "model_error"


def test_rerank_run_without_explicit_final_ranking_is_not_scored_as_direct(
    tmp_path: Path,
) -> None:
    from myagent.scoring_report import build_retrieval_report

    questions_root = tmp_path / "questions"
    _write_json(
        questions_root / "dev" / "DEV-001.json",
        _question(
            "DEV-001",
            question_type="fact_lookup",
            paper_hint="explicit",
            facets=["F1"],
        ),
    )
    annotations = tmp_path / "reviewed.json"
    _write_json(
        annotations,
        {
            "annotation_version": 1,
            "pool_version": "pool-v1",
            "reviewed_pool": {"DEV-001": {"A": ["F1"]}},
            "pending": {},
            "disputed": {},
        },
    )
    run = _write_run(
        tmp_path / "runs" / "rerank",
        run_id="p1-bm25-rerank",
        protocol="P1",
        method="bm25",
        rerank={"model": "fixed-reranker"},
        questions={
            "DEV-001": {
                "status": "completed",
                "candidates": [{"chunk_id": "A"}],
                "direct_top5": [{"chunk_id": "A"}],
            }
        },
    )

    report = build_retrieval_report(
        [run],
        question_root=questions_root,
        annotations=annotations,
        stage="pilot",
    )
    record = report["question_results"][0]

    assert record["scoring_status"] == "run_failed"
    assert record["error_type"] == "invalid_ranking"
    assert "重排后的" in record["error"]


def test_corrupt_question_result_is_reported_as_run_failure(
    tmp_path: Path,
) -> None:
    from myagent.scoring_report import build_retrieval_report

    questions_root = tmp_path / "questions"
    _write_json(
        questions_root / "dev" / "DEV-001.json",
        _question(
            "DEV-001",
            question_type="fact_lookup",
            paper_hint="explicit",
            facets=["F1"],
        ),
    )
    annotations = tmp_path / "reviewed.json"
    _write_json(
        annotations,
        {
            "annotation_version": 1,
            "pool_version": "pool-v1",
            "reviewed_pool": {},
            "pending": {},
            "disputed": {},
        },
    )
    run = _write_run(
        tmp_path / "runs" / "broken",
        run_id="broken",
        protocol="P1",
        method="bm25",
        questions={},
        planned_ids=["DEV-001"],
    )
    (run / "questions").mkdir(parents=True, exist_ok=True)
    (run / "questions" / "DEV-001.json").write_text(
        "{not-json", encoding="utf-8"
    )

    report = build_retrieval_report(
        [run],
        question_root=questions_root,
        annotations=annotations,
        stage="pilot",
    )
    record = report["question_results"][0]

    assert record["scoring_status"] == "run_failed"
    assert record["error_type"] == "invalid_result_json"


def test_summary_resources_reads_nested_runtime_and_marks_missing() -> None:
    from myagent.scoring_report import _summary_resources

    rich_summary = {
        "runtime": {
            "hardware": {
                "platform": "Windows-10",
                "logical_cpus": 8,
            },
            "peak_working_set_bytes": 104857600,
        },
        "reranker": {
            "model": "BAAI/bge-reranker-v2-m3",
            "revision": "fixed-revision",
            "precision": "int8",
        },
        "rewrite": {
            "model": {
                "model": "Xenova/opus-mt-zh-en",
                "revision": "rewrite-revision",
            }
        },
        "index_size_bytes": 1234567,
        "timings_ms": {"build_elapsed_ms": 250.0},
    }
    resources = _summary_resources(rich_summary)

    assert resources["hardware"] == {
        "platform": "Windows-10",
        "logical_cpus": 8,
    }
    assert resources["peak_memory_bytes"] == 104857600
    assert resources["peak_memory_mb"] == pytest.approx(100.0)
    assert resources["index_size_bytes"] == 1234567
    assert resources["build_elapsed_ms"] == pytest.approx(250.0)
    assert (
        resources["model"]["reranker"]["model"]
        == "BAAI/bge-reranker-v2-m3"
    )
    assert (
        resources["model"]["rewriter"]["model"]
        == "Xenova/opus-mt-zh-en"
    )
    assert resources["field_evidence"]["hardware"]["status"] == "available"
    assert (
        resources["field_evidence"]["hardware"]["source"]
        == "runtime.hardware"
    )
    assert (
        resources["field_evidence"]["peak_memory_mb"]["source"]
        == "runtime.peak_working_set_bytes"
    )
    assert (
        resources["field_evidence"]["index_size_bytes"]["status"]
        == "available"
    )
    assert (
        resources["field_evidence"]["build_elapsed_ms"]["source"]
        == "timings_ms.build_elapsed_ms"
    )
    assert resources["missing_fields"] == []

    empty = _summary_resources({})
    assert empty["hardware"] is None
    assert empty["peak_memory_mb"] is None
    assert empty["index_size_bytes"] is None
    assert empty["build_elapsed_ms"] is None
    assert {
        "hardware",
        "peak_memory_mb",
        "index_size_bytes",
        "build_elapsed_ms",
        "model",
    }.issubset(set(empty["missing_fields"]))
    assert empty["field_evidence"]["hardware"]["status"] == "missing"
    assert "未记录" in empty["field_evidence"]["hardware"]["reason"]
    assert (
        empty["field_evidence"]["build_elapsed_ms"]["status"] == "missing"
    )
