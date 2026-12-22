import json
from pathlib import Path

import pytest

from myagent.hybrid import fuse_channel_results
from myagent.query_rewrite import run_rewrite_batch
from myagent.rerank_batch import run_rerank_batch
from myagent.retrieval_batch import _load_p2_snapshots
from test_query_rewrite import StubRewriter
from test_rerank_batch import FakeReranker, _candidate, _write_json


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def matrix(root, count, split="dev"):
    questions = root / split
    plans = []
    for number in range(1, count + 1):
        question_id = f"{split.upper()}-{number:03}"
        path = questions / f"{question_id}.json"
        _write_json(path, {
            "id": question_id, "split": split, "version": 1,
            "question": "论文的发现？", "standalone_query": "论文的发现？",
            "facets": {"F1": "发现"}, "paper_ids": ["paper-a"],
        })
        plans.append({"id": question_id, "question_version": 1, "source_path": path})
    rewrite = None
    runs = {}
    configs = ["P1-B"] if split == "val" else ["P1-B", "P1-D", "P1-H", "P2-B", "P2-D", "P2-H"]
    if split == "dev":
        rewrite = Path(run_rewrite_batch(
            questions_dir=questions, split=split, output_dir=root / "rewrite", rewriter=StubRewriter()
        )["run_dir"])
        snapshots, identity = _load_p2_snapshots(rewrite, plans)
    for code in configs:
        run = root / code
        runs[code] = run
        method = {"B": "bm25", "D": "dense", "H": "hybrid"}[code[-1]]
        common = {
            "run_id": code, "run_version": f"{code}-v1", "protocol": code[:2],
            "method": method, "candidate_depth": 20, "final_depth": 5,
            "corpus_version": {"chunks_sha256": "chunks"},
            "index_version": {"index_fingerprint_sha256": "index"},
        }
        entries = []
        for plan in plans:
            question_id = plan["id"]
            candidate = _candidate(1, "block")
            result = {
                **common, "question_id": question_id, "split": split, "question_version": 1,
                "query": "论文的发现？", "query_source": "standalone_query",
                "status": "completed", "candidate_count": 1, "elapsed_ms": 1.5,
            }
            if code.startswith("P2"):
                snapshot = snapshots[question_id]
                result.update(query=snapshot["query"], query_source="auto_rewrite",
                              rewrite_snapshot=snapshot["snapshot"])
            if method == "hybrid":
                fusion = fuse_channel_results([candidate], [candidate])
                candidate.update(fusion["union"][0], score=2 / 61)
                result["fusion"] = {**fusion, "top20": [candidate], "union": [candidate]}
            result.update(candidates=[candidate], direct_top5=[candidate])
            _write_json(run / "questions" / f"{question_id}.json", result)
            entries.append({"question_id": question_id, "status": "completed"})
        _write_json(run / "summary.json", {
            **common, "planned": count, "completed": count, "pending": 0, "failed": 0,
            "planned_question_ids": [plan["id"] for plan in plans], "questions": entries,
            "rewrite": identity if code.startswith("P2") else None,
        })
        if split == "dev":
            reranked = run_rerank_batch(
                source_run_dir=run, output_dir=root / "rerank", cache_dir=root / "cache",
                chunks_path=root / "absent", reranker=FakeReranker({"block": 1.0}),
            )
            runs[code + "R"] = Path(reranked["run_dir"])
    return questions, runs, rewrite


def test_preflight_checks_one_question_and_twelve_configurations(tmp_path, capsys):
    from myagent.formal_evidence import main

    questions, runs, rewrite = matrix(tmp_path, 1)
    args = ["preflight", "--question-root", str(questions), "--rewrite-run-dir", str(rewrite)]
    for run in runs.values():
        args.extend(["--run", str(run)])
    assert main(args) == 0
    output = capsys.readouterr().out
    assert "DEV-001" in output and "12/12" in output
    path = runs["P2-HR"] / "questions/DEV-001.json"
    _write_json(path, {**read(path), "source_result_sha256": "wrong"})
    with pytest.raises(SystemExit):
        main(args)
    assert "来源" in capsys.readouterr().err


def test_build_verify_replay_keeps_approvals_and_compacts_results(tmp_path):
    from myagent.formal_evidence import (
        build_formal_evidence_package,
        replay_formal_evidence,
        verify_formal_evidence,
    )

    questions, runs, rewrite = matrix(tmp_path, 1)
    annotations = tmp_path / "annotations.json"
    _write_json(annotations, {
        "annotation_version": 2,
        "pool_version": "pool-v1",
        "questions": {
            "DEV-001": {
                "reviewed_pool": {"block": ["F1"]},
                "reviewed_provenance": {},
                "pending": [],
                "disputed": [],
            }
        },
    })
    pool_root = tmp_path / "pool"
    _write_json(pool_root / "pool" / "pool.json", {
        "pool_version": "pool-v1",
        "questions": {
            "DEV-001": {
                "candidates": [
                    {"chunk_id": "block", "text": "完整正文", "snippet": "摘录"}
                ]
            }
        },
    })
    _write_json(pool_root / "pool" / "manifest.json", {
        "pool_version": "pool-v1",
    })

    package_dir = tmp_path / "formal-package"
    package_dir.mkdir()
    approvals = package_dir / "approvals.json"
    _write_json(approvals, {"schema_version": 1, "approved": True})

    built = build_formal_evidence_package(
        package_dir,
        run_dirs=list(runs.values()),
        question_root=questions,
        annotations=annotations,
        rewrite_run_dir=rewrite,
        review_pool_root=pool_root,
        approvals=approvals,
        overwrite=True,
    )
    assert built["verified"] is True
    assert built["question_count"] == 1
    assert built["run_count"] == 12

    verification = verify_formal_evidence(package_dir)
    assert verification["ok"] is True, verification["errors"]
    assert verification["report_id_match"] is True
    assert verification["question_count"] == 1
    assert verification["run_count"] == 12

    report = replay_formal_evidence(package_dir)
    assert len(report["configs"]) == 12
    assert len(report["question_results"]) == 12
    assert report["report_id"] == built["expected_report_id"]

    manifest = read(package_dir / "manifest.json")
    assert manifest["approvals"]["path"] == "approvals.json"
    assert (package_dir / "approvals.json").is_file()
    archived = read(package_dir / "runs/retrieval/P1-B/questions/DEV-001.json")
    assert "text" not in archived["candidates"][0]
    assert "snippet" not in archived["candidates"][0]
    pooled = read(package_dir / "review/pool/pool.json")
    assert "text" not in pooled["questions"]["DEV-001"]["candidates"][0]

    _write_json(package_dir / "extra.json", {"unexpected": True})
    verification = verify_formal_evidence(package_dir)
    assert verification["ok"] is False
    assert any("清单外文件" in error for error in verification["errors"])


def test_first_complete_rank_uses_supplied_candidate_order():
    from myagent.formal_analysis import first_complete_rank

    pool = {"A": ["F1"], "B": ["F2"], "X": []}
    assert (
        first_complete_rank(["X", "A", "B"], pool, ["F1", "F2"])
        == 3
    )
    assert (
        first_complete_rank(["B", "A", "X"], pool, ["F1", "F2"])
        == 2
    )
    assert (
        first_complete_rank(["X", "A"], pool, ["F1", "F2"])
        is None
    )


def test_formal_analysis_builds_all_card_summaries_from_package(
    tmp_path,
):
    from myagent.formal_analysis import build_formal_analysis
    from myagent.formal_evidence import build_formal_evidence_package

    questions, runs, rewrite = matrix(tmp_path, 1)
    annotations = tmp_path / "annotations.json"
    _write_json(annotations, {
        "annotation_version": 2,
        "pool_version": "pool-v1",
        "questions": {
            "DEV-001": {
                "reviewed_pool": {"block": ["F1"]},
                "reviewed_provenance": {},
                "pending": [],
                "disputed": [],
            }
        },
    })
    package_dir = tmp_path / "formal-package"
    build_formal_evidence_package(
        package_dir,
        run_dirs=list(runs.values()),
        question_root=questions,
        annotations=annotations,
        rewrite_run_dir=rewrite,
        overwrite=True,
    )

    analysis = build_formal_analysis(package_dir)
    assert analysis["report_id"]
    assert len(analysis["configs"]) == 12
    assert all(
        config["valid_count"] == 1
        and config["first_complete_rank_ranking_order"]["covered_count"] == 1
        for config in analysis["configs"]
    )
    assert len(analysis["card_1_p1_vs_p2"]) == 6
    assert len(analysis["card_2_pairs"]) == 12
    assert len(analysis["card_3_pairs"]) == 6
    assert analysis["card_2_union_diagnostic"]["P1"]["counts"][
        "union_full"
    ] == 1
    invariants = analysis["card_3_candidate_invariants"]
    assert invariants["question_checks"] == 6
    assert invariants["reranker_identity_count"] == 1
    assert all(
        check["source_summary_sha256_match"]
        and not check["candidate_set_mismatches"]
        and not check["reranked_set_mismatches"]
        for check in invariants["checks"]
    )
