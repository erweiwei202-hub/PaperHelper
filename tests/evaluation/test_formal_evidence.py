import hashlib
import json
import shutil
from pathlib import Path

import pytest

from myagent.hybrid import fuse_channel_results
from myagent.query_rewrite import run_rewrite_batch
from myagent.rerank_batch import run_rerank_batch
from myagent.retrieval_batch import _load_p2_snapshots
from tests.retrieval.test_query_rewrite import StubRewriter
from tests.experiments.test_rerank_batch import FakeReranker, _candidate, _write_json


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _rewrite_listed_json(package_dir, relative, payload):
    path = package_dir / relative
    data = (
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    ).encode("utf-8")
    path.write_bytes(data)
    manifest_path = package_dir / "manifest.json"
    manifest = read(manifest_path)
    for entry in manifest["files"]:
        if entry["path"] == relative:
            entry["bytes"] = len(data)
            entry["sha256"] = hashlib.sha256(data).hexdigest()
            break
    _write_json(manifest_path, manifest)


def _build_small_package(tmp_path):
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
    approvals = tmp_path / "approvals.json"
    _write_json(approvals, {"schema_version": 1, "approved": True})
    package_dir = tmp_path / "formal-package"
    build_formal_evidence_package(
        package_dir,
        run_dirs=list(runs.values()),
        question_root=questions,
        annotations=annotations,
        rewrite_run_dir=rewrite,
        review_pool_root=pool_root,
        approvals=approvals,
        overwrite=True,
        formal=False,
    )
    return package_dir, questions, runs, rewrite, annotations, pool_root, approvals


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
    with pytest.raises(SystemExit):
        main(args)
    assert "DEV-060" in capsys.readouterr().err
    args.append("--allow-non-formal")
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
        formal=False,
    )
    assert built["verified"] is True
    assert built["question_count"] == 1
    assert built["run_count"] == 12

    verification = verify_formal_evidence(package_dir, formal=False)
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
    verification = verify_formal_evidence(package_dir, formal=False)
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
        formal=False,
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


def test_formal_build_requires_full_coverage_approvals_and_pool(tmp_path):
    from myagent.formal_evidence import (
        build_formal_evidence_package,
        inspect_formal_runs,
    )

    questions, runs, rewrite = matrix(tmp_path, 1)
    annotations = tmp_path / "annotations.json"
    _write_json(annotations, {
        "annotation_version": 2,
        "pool_version": "pool-v1",
        "questions": {"DEV-001": {"reviewed_pool": {"block": ["F1"]}}},
    })
    with pytest.raises(ValueError, match="批准记录与原始候选池"):
        build_formal_evidence_package(
            tmp_path / "missing-formal-inputs",
            run_dirs=list(runs.values()),
            question_root=questions,
            annotations=annotations,
            rewrite_run_dir=rewrite,
        )
    pool_root = tmp_path / "pool"
    _write_json(pool_root / "pool" / "pool.json", {
        "pool_version": "pool-v1",
        "questions": {"DEV-001": {"candidates": []}},
    })
    _write_json(pool_root / "pool" / "manifest.json", {
        "pool_version": "pool-v1",
    })
    approvals = tmp_path / "approvals.json"
    _write_json(approvals, {"schema_version": 1, "approved": True})
    with pytest.raises(ValueError, match="DEV-060"):
        build_formal_evidence_package(
            tmp_path / "short-formal-package",
            run_dirs=list(runs.values()),
            question_root=questions,
            annotations=annotations,
            rewrite_run_dir=rewrite,
            review_pool_root=pool_root,
            approvals=approvals,
        )
    strict = inspect_formal_runs(
        list(runs.values()),
        question_root=questions,
        rewrite_run_dir=rewrite,
    )
    assert strict["ok"] is False
    assert any("DEV-060" in error for error in strict["errors"])


def test_formal_overwrite_guard_and_failed_rebuild_preserves_package(
    tmp_path,
):
    from myagent.formal_evidence import (
        build_formal_evidence_package,
        verify_formal_evidence,
    )

    (
        package_dir,
        questions,
        runs,
        rewrite,
        annotations,
        pool_root,
        approvals,
    ) = _build_small_package(tmp_path)
    kwargs = {
        "run_dirs": list(runs.values()),
        "question_root": questions,
        "annotations": annotations,
        "rewrite_run_dir": rewrite,
        "review_pool_root": pool_root,
        "approvals": approvals,
        "overwrite": True,
        "formal": False,
    }
    with pytest.raises(FileExistsError, match="拒绝覆盖"):
        build_formal_evidence_package(package_dir, **kwargs)
    build_formal_evidence_package(
        package_dir,
        **kwargs,
        allow_formal_overwrite=True,
    )
    assert verify_formal_evidence(package_dir, formal=False)["ok"] is True
    original_manifest = (package_dir / "manifest.json").read_bytes()
    summary_path = runs["P1-B"] / "summary.json"
    broken = read(summary_path)
    broken["planned_question_ids"] = []
    _write_json(summary_path, broken)
    with pytest.raises(ValueError, match="预检失败"):
        build_formal_evidence_package(
            package_dir,
            **kwargs,
            allow_formal_overwrite=True,
        )
    assert (package_dir / "manifest.json").read_bytes() == original_manifest
    assert verify_formal_evidence(package_dir, formal=False)["ok"] is True
    assert not list(tmp_path.glob(".formal-package.staging-*"))


def test_verify_detects_manifest_run_rewrite_and_source_tampering(
    tmp_path,
):
    from myagent.formal_evidence import verify_formal_evidence

    base, *_ = _build_small_package(tmp_path)
    manifest = read(base / "manifest.json")

    duplicate = tmp_path / "duplicate-question"
    shutil.copytree(base, duplicate)
    target_manifest = read(duplicate / "manifest.json")
    target_manifest["question_ids"] = ["DEV-001", "DEV-001"]
    _write_json(duplicate / "manifest.json", target_manifest)
    result = verify_formal_evidence(duplicate, formal=False)
    assert result["ok"] is False
    assert any("重复题号" in error for error in result["errors"])

    missing_approval = tmp_path / "missing-approval"
    shutil.copytree(base, missing_approval)
    target_manifest = read(missing_approval / "manifest.json")
    target_manifest["approvals"] = None
    _write_json(missing_approval / "manifest.json", target_manifest)
    result = verify_formal_evidence(missing_approval, formal=True)
    assert result["ok"] is False
    assert any("批准记录" in error for error in result["errors"])

    run_version = tmp_path / "run-version"
    shutil.copytree(base, run_version)
    summary_rel = manifest["runs"][0]["summary"]
    summary = read(run_version / summary_rel)
    summary["run_version"] = "tampered"
    _rewrite_listed_json(run_version, summary_rel, summary)
    result = verify_formal_evidence(run_version, formal=False)
    assert result["ok"] is False
    assert any("run_version 不一致" in error for error in result["errors"])

    rewrite_summary = tmp_path / "rewrite-summary"
    shutil.copytree(base, rewrite_summary)
    rewrite_rel = manifest["rewrites"][0]["summary"]
    rewrite_payload = read(rewrite_summary / rewrite_rel)
    rewrite_payload["run_version"] = "tampered"
    _rewrite_listed_json(rewrite_summary, rewrite_rel, rewrite_payload)
    result = verify_formal_evidence(rewrite_summary, formal=False)
    assert result["ok"] is False
    assert any(
        "改写摘要" in error and "run_version 不一致" in error
        for error in result["errors"]
    )

    source_version = tmp_path / "source-version"
    shutil.copytree(base, source_version)
    rerank_record = next(
        run for run in manifest["runs"] if run["rerank_enabled"]
    )
    rerank_rel = rerank_record["result_files"]["DEV-001"]
    rerank_payload = read(source_version / rerank_rel)
    rerank_payload["source_run_version"] = "tampered"
    _rewrite_listed_json(source_version, rerank_rel, rerank_payload)
    result = verify_formal_evidence(source_version, formal=False)
    assert result["ok"] is False
    assert any("来源版本不一致" in error for error in result["errors"])

    missing_pool = tmp_path / "missing-pool"
    shutil.copytree(base, missing_pool)
    target_manifest = read(missing_pool / "manifest.json")
    target_manifest["review"]["pool_included"] = False
    target_manifest["review"]["pool"] = None
    target_manifest["review"]["pool_manifest"] = None
    _write_json(missing_pool / "manifest.json", target_manifest)
    result = verify_formal_evidence(missing_pool, formal=True)
    assert result["ok"] is False
    assert any("缺少候选池" in error for error in result["errors"])
