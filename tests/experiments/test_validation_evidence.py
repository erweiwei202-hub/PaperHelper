import json
from pathlib import Path

import pytest

from myagent.hybrid import fuse_channel_results
from myagent.query_rewrite import run_rewrite_batch
from myagent.rerank_batch import run_rerank_batch
from myagent.retrieval_batch import _load_p2_snapshots
from tests.retrieval.test_query_rewrite import StubRewriter
from tests.experiments.test_rerank_batch import FakeReranker, _candidate, _write_json


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _validation_matrix(root: Path):
    questions = root / "val"
    plans = []
    for number in range(1, 3):
        question_id = f"VAL-{number:03d}"
        path = questions / f"{question_id}.json"
        _write_json(
            path,
            {
                "id": question_id,
                "split": "val",
                "version": 1,
                "question": "论文的发现与证据？",
                "standalone_query": "论文的发现与证据？",
                "facets": {"F1": "发现", "F2": "证据"},
                "paper_ids": ["paper-a"],
            },
        )
        plans.append(
            {
                "id": question_id,
                "question_version": 1,
                "source_path": path,
            }
        )

    rewrite_dir = Path(
        run_rewrite_batch(
            questions_dir=questions,
            split="val",
            output_dir=root / "rewrite",
            rewriter=StubRewriter(),
        )["run_dir"]
    )
    snapshots, identity = _load_p2_snapshots(rewrite_dir, plans)

    all_candidates = [
        _candidate(1, "c1"),
        _candidate(2, "c2"),
        _candidate(3, "c3"),
    ]
    runs: dict[str, Path] = {}
    for code, protocol, method in (
        ("P1-B", "P1", "bm25"),
        ("P1-D", "P1", "dense"),
        ("P2-H", "P2", "hybrid"),
    ):
        run = root / code
        runs[code] = run
        common = {
            "run_id": code,
            "run_version": f"{code}-v1",
            "protocol": protocol,
            "method": method,
            "candidate_depth": 20,
            "final_depth": 5,
            "corpus_version": {"chunks_sha256": "chunks"},
            "index_version": {"index_fingerprint_sha256": "index"},
            "rewrite": identity if code.startswith("P2") else None,
        }
        entries = []
        for plan in plans:
            question_id = plan["id"]
            candidates = [dict(item) for item in all_candidates]
            status = "completed"
            direct_top5 = candidates[:2]
            if code == "P1-B" and question_id == "VAL-002":
                candidates = []
                direct_top5 = []
                status = "completed_empty"
            elif code == "P2-H" and question_id == "VAL-002":
                candidates = [dict(all_candidates[0])]
                direct_top5 = candidates
            result = {
                **common,
                "question_id": question_id,
                "split": "val",
                "question_version": 1,
                "query": "论文的发现与证据？",
                "query_source": "standalone_query",
                "status": status,
                "error_type": None,
                "error": None,
                "candidate_count": len(candidates),
                "elapsed_ms": 1.5,
            }
            if code.startswith("P2"):
                snapshot = snapshots[question_id]
                result.update(
                    query=snapshot["query"],
                    query_source="auto_rewrite",
                    rewrite_snapshot=snapshot["snapshot"],
                )
            if method == "hybrid":
                fusion = fuse_channel_results(
                    [all_candidates[1], all_candidates[0]],
                    [all_candidates[0], all_candidates[1]],
                )
                if question_id == "VAL-002":
                    fusion = {
                        **fusion,
                        "top20": [dict(all_candidates[0])],
                    }
                result["fusion"] = fusion
            result.update(
                candidates=candidates,
                direct_top5=direct_top5,
            )
            _write_json(
                run / "questions" / f"{question_id}.json", result
            )
            entries.append(
                {
                    "question_id": question_id,
                    "status": status,
                    "error_type": None,
                    "result_path": f"questions/{question_id}.json",
                }
            )
        _write_json(
            run / "summary.json",
            {
                **common,
                "planned": len(plans),
                "completed": sum(
                    entry["status"] == "completed" for entry in entries
                ),
                "empty": sum(
                    entry["status"] == "completed_empty"
                    for entry in entries
                ),
                "failed": 0,
                "pending": 0,
                "planned_question_ids": [plan["id"] for plan in plans],
                "questions": entries,
            },
        )

    reranker = FakeReranker(
        {"c1": 0.5, "c2": 0.9, "c3": 0.1}
    )
    for source_code, label in (
        ("P1-D", "P1-DR"),
        ("P2-H", "P2-HR"),
    ):
        reranked = run_rerank_batch(
            source_run_dir=runs[source_code],
            output_dir=root / f"rerank-{label}",
            cache_dir=root / "cache",
            chunks_path=root / "absent",
            reranker=reranker,
        )
        runs[label] = Path(reranked["run_dir"])
    return questions, runs, rewrite_dir


def _annotations() -> dict:
    return {
        "annotation_version": 1,
        "pool_version": "pool-val-v1",
        "questions": {
            "VAL-001": {
                "reviewed_pool": {"c1": ["F1"], "c2": ["F2"], "c3": []},
                "reviewed_provenance": {},
                "pending": [],
                "disputed": [],
            },
            "VAL-002": {
                "reviewed_pool": {"c1": ["F1"], "c2": ["F2"], "c3": []},
                "reviewed_provenance": {},
                "pending": [],
                "disputed": [],
            },
        },
    }


def test_validation_preflight_requires_four_scoring_and_p1_d_support(
    tmp_path,
):
    from myagent.formal_evidence import inspect_formal_runs

    questions, runs, rewrite = _validation_matrix(tmp_path)
    preflight = inspect_formal_runs(
        list(runs.values()),
        question_root=questions,
        rewrite_run_dir=rewrite,
        stage="validation",
        formal=False,
    )
    assert preflight["ok"] is True, preflight["errors"]
    assert preflight["stage"] == "validation"
    assert preflight["config_count"] == 4
    assert preflight["support_count"] == 1
    assert {
        record["config_label"] for record in preflight["records"]
    } == {"P1-B", "P1-DR", "P2-H", "P2-HR"}
    assert [
        record["config_label"] for record in preflight["support_records"]
    ] == ["P1-D"]

    missing_support = inspect_formal_runs(
        [runs[label] for label in ("P1-B", "P2-H", "P2-HR", "P1-DR")],
        question_root=questions,
        rewrite_run_dir=rewrite,
        stage="validation",
        formal=False,
    )
    assert missing_support["ok"] is False
    assert any("P1-D" in error for error in missing_support["errors"])


def test_validation_evidence_build_verify_and_analysis(tmp_path):
    from myagent.formal_evidence import (
        build_formal_evidence_package,
        verify_formal_evidence,
    )
    from myagent.validation_analysis import build_validation_analysis

    questions, runs, rewrite = _validation_matrix(tmp_path)
    annotations = tmp_path / "annotations.json"
    _write_json(annotations, _annotations())
    package_dir = tmp_path / "validation-package"
    built = build_formal_evidence_package(
        package_dir,
        run_dirs=list(runs.values()),
        question_root=questions,
        annotations=annotations,
        rewrite_run_dir=rewrite,
        stage="validation",
        overwrite=True,
        formal=False,
    )
    assert built["verified"] is True
    assert built["question_count"] == 2
    assert built["run_count"] == 4

    manifest = _read(package_dir / "manifest.json")
    assert manifest["stage"] == "validation"
    assert manifest["support_run_count"] == 1
    assert [
        run["config_label"] for run in manifest["support_runs"]
    ] == ["P1-D"]

    verification = verify_formal_evidence(package_dir, formal=False)
    assert verification["ok"] is True, verification["errors"]
    assert verification["run_count"] == 4
    assert verification["support_run_count"] == 1

    analysis = build_validation_analysis(package_dir)
    assert analysis["analysis_version"] == "t13-validation-analysis-v1"
    assert [item["label"] for item in analysis["configs"]] == [
        "P1-B",
        "P1-DR",
        "P2-H",
        "P2-HR",
    ]
    assert len(analysis["pair_comparisons"]) == 6
    assert analysis["failure_summary"]["P1-B"]["primary_causes"][
        "empty_result"
    ] == 1
    assert analysis["failure_summary"]["P2-H"]["primary_causes"][
        "fusion_truncation"
    ] == 1
    assert analysis["recall_and_fusion"]["P1"]["counts"][
        "union_full"
    ] == 2
    assert analysis["candidate_invariants"]["rerank_config_count"] == 2
    assert analysis["candidate_invariants"]["question_checks"] == 4
    assert set(analysis["cache_summary"]) == {"P1-DR", "P2-HR"}
    p1_b_pairs = [
        item
        for item in analysis["pair_comparisons"]
        if item["left"] == "P1-B" and item["right"] == "P1-DR"
    ]
    assert p1_b_pairs[0]["gained_question_ids"] == ["VAL-002"]


def test_cli_formal_evidence_validation_analyze_branch(
    tmp_path, capsys
):
    from myagent.cli import main
    from myagent.formal_evidence import build_formal_evidence_package

    questions, runs, rewrite = _validation_matrix(tmp_path)
    annotations = tmp_path / "annotations.json"
    _write_json(annotations, _annotations())
    package_dir = tmp_path / "validation-package"
    build_formal_evidence_package(
        package_dir,
        run_dirs=list(runs.values()),
        question_root=questions,
        annotations=annotations,
        rewrite_run_dir=rewrite,
        stage="validation",
        overwrite=True,
        formal=False,
    )

    output = tmp_path / "analysis.json"
    assert main(
        [
            "formal-evidence",
            "analyze",
            str(package_dir),
            "--output",
            str(output),
        ]
    ) == 0
    assert "验证集分析" in capsys.readouterr().out
    payload = _read(output)
    assert payload["analysis_version"] == "t13-validation-analysis-v1"
    assert len(payload["configs"]) == 4


def test_validation_stage_rejects_dev_question_prefix(tmp_path):
    from tests.evaluation.test_formal_evidence import matrix

    from myagent.formal_evidence import inspect_formal_runs

    questions, runs, rewrite = matrix(tmp_path, 1)
    preflight = inspect_formal_runs(
        list(runs.values()),
        question_root=questions,
        rewrite_run_dir=rewrite,
        stage="validation",
        formal=False,
    )
    assert preflight["ok"] is False
    assert any(
        "DEV-001" in error and "VAL-" in error
        for error in preflight["errors"]
    )


def test_validation_formal_preflight_requires_sixty_questions(tmp_path):
    from myagent.formal_evidence import inspect_formal_runs

    questions, runs, rewrite = _validation_matrix(tmp_path)
    preflight = inspect_formal_runs(
        list(runs.values()),
        question_root=questions,
        rewrite_run_dir=rewrite,
        stage="validation",
    )
    assert preflight["ok"] is False
    assert any("VAL-060" in error for error in preflight["errors"])
