import hashlib
import json
from pathlib import Path
import shutil


QUESTION_IDS = [f"DEV-{number:03d}" for number in range(1, 13)]
PROTOCOLS = ("P1", "P2")
METHODS = (
    "bm25",
    "dense",
    "hybrid",
    "bm25_rerank",
    "dense_rerank",
    "hybrid_rerank",
)


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def build_pilot_fixture(
    tmp_path: Path,
    *,
    fail_p2_question: str | None = None,
) -> tuple[Path, Path, list[Path]]:
    question_root = tmp_path / "questions"
    annotation_questions = {}
    snapshots: dict[str, tuple[Path, str]] = {}
    for number, question_id in enumerate(QUESTION_IDS, start=1):
        chunk_ids = [f"chunk-{number:03d}-a", f"chunk-{number:03d}-b"]
        snapshot_path = (
            tmp_path / "rewrites" / f"{question_id}.json"
        )
        write_json(
            snapshot_path,
            {
                "question_id": question_id,
                "query": f"P2 English query {number}",
                "status": "completed",
            },
        )
        snapshot_sha256 = hashlib.sha256(
            snapshot_path.read_bytes()
        ).hexdigest()
        snapshots[question_id] = (snapshot_path, snapshot_sha256)
        write_json(
            question_root / "dev" / f"{question_id}.json",
            {
                "id": question_id,
                "split": "dev",
                "type": "fact",
                "question": f"P1 查询 {number}",
                "standalone_query": f"P1 查询 {number}",
                "paper_ids": ["selfrag"],
                "paper_hint": "explicit",
                "evidence_scope": "single",
                "requires_numeric": False,
                "facets": {"F1": f"要点 {number}"},
                "version": 1,
                "evidence": [],
            },
        )
        annotation_questions[question_id] = {
            "reviewed_pool": {
                chunk_ids[0]: ["F1"],
                chunk_ids[1]: ["F1"],
            },
            "pending": [],
            "disputed": [],
        }
    annotation_path = tmp_path / "annotations.json"
    write_json(
        annotation_path,
        {
            "annotation_version": 1,
            "pool_version": "pilot-test-pool",
            "questions": annotation_questions,
        },
    )

    run_dirs: list[Path] = []
    for protocol in PROTOCOLS:
        for method in METHODS:
            rerank = method.endswith("_rerank")
            config_id = (
                f"{protocol.lower()}-"
                f"{method.removesuffix('_rerank')}-rerank"
                if rerank
                else f"{protocol.lower()}-{method}"
            )
            run_dir = tmp_path / "runs" / config_id
            write_json(
                run_dir / "summary.json",
                {
                    "run_id": config_id,
                    "run_version": f"version-{config_id}",
                    "protocol": protocol,
                    "method": method,
                    "rerank_enabled": rerank,
                    "planned_question_ids": QUESTION_IDS,
                    "planned": 12,
                    "completed": 12,
                    "empty": 0,
                    "failed": 0,
                    "pending": 0,
                },
            )
            for number, question_id in enumerate(QUESTION_IDS, start=1):
                snapshot_path, snapshot_sha256 = snapshots[question_id]
                chunk_ids = [
                    f"chunk-{number:03d}-a",
                    f"chunk-{number:03d}-b",
                ]
                status = "completed"
                candidates = [
                    {
                        "rank": rank,
                        "chunk_id": chunk_id,
                        "score": 2.0 / rank,
                        "text_sha256": "test-sha",
                        "text_chars": 20,
                    }
                    for rank, chunk_id in enumerate(chunk_ids, start=1)
                ]
                final_top5 = (
                    list(reversed(candidates)) if rerank else candidates
                )
                reranked_candidates = [
                    {
                        **candidate,
                        "original_rank": candidate["rank"],
                        "rerank_score": float(candidate["rank"]),
                        "reranked_rank": position,
                    }
                    for position, candidate in enumerate(
                        reversed(candidates), start=1
                    )
                ]
                result = {
                    "run_id": config_id,
                    "run_version": f"version-{config_id}",
                    "protocol": protocol,
                    "method": method,
                    "rerank_enabled": rerank,
                    "question_id": question_id,
                    "status": status,
                    "error_type": None,
                    "error": None,
                    "candidate_depth": 20,
                    "final_depth": 5,
                    "query": (
                        f"P1 查询 {number}"
                        if protocol == "P1"
                        else f"P2 English query {number}"
                    ),
                    "query_source": (
                        "standalone_query"
                        if protocol == "P1"
                        else "auto_rewrite"
                    ),
                    "rewrite_snapshot": (
                        None
                        if protocol == "P1"
                        else {
                            "path": str(snapshot_path),
                            "sha256": snapshot_sha256,
                            "question_id": question_id,
                        }
                    ),
                    "candidates": candidates,
                    "direct_top5": candidates[:5],
                    "elapsed_ms": 1.0,
                }
                if rerank:
                    result["final_top5"] = final_top5[:5]
                    result["reranked_candidates"] = reranked_candidates
                    result["reranked_top5"] = reranked_candidates[:5]
                    result["reranker"] = {
                        "model": "BAAI/bge-reranker-v2-m3",
                        "revision": "test-revision",
                        "precision": "int8",
                        "batch_size": 1,
                        "max_length": 1024,
                    }
                    result["rerank"] = {
                        "requested_pairs": len(candidates),
                        "scored_pairs": len(candidates),
                        "cache_hits": 0,
                        "cache_condition": "cold_fill",
                        "candidate_set_preserved": True,
                    }
                if fail_p2_question == question_id and protocol == "P2":
                    result.update(
                        {
                            "status": "failed",
                            "error_type": "rewrite_unavailable",
                            "error": "测试注入 P2 失败",
                            "candidates": [],
                            "direct_top5": [],
                            "final_top5": [],
                        }
                    )
                write_json(
                    run_dir / "questions" / f"{question_id}.json",
                    result,
                )
            run_dirs.append(run_dir)
    return question_root, annotation_path, run_dirs


def test_pilot_matrix_reconciles_144_combinations_and_protocol_invariants(
    tmp_path: Path,
) -> None:
    from myagent.pilot_matrix import build_pilot_matrix_report

    question_root, annotation_path, run_dirs = build_pilot_fixture(tmp_path)
    report = build_pilot_matrix_report(
        run_dirs,
        question_root=question_root,
        annotations=annotation_path,
    )

    assert report["stage"] == "pilot"
    assert report["reconciliation"]["planned"] == 144
    assert report["reconciliation"]["executed"] == 144
    assert report["reconciliation"]["failed"] == 0
    assert report["reconciliation"]["scoreable"] == 144
    assert report["reconciliation"]["pending_review"] == 0
    assert len(report["config_summaries"]) == 12
    assert len(report["plan_matrix"]) == 144
    assert len(report["question_details"]) == 144
    assert all(
        item["candidate_set_preserved"]
        for item in report["candidate_consistency"]
    )
    assert report["protocol_invariants"]["P1"]["query_consistent"] is True
    assert report["protocol_invariants"]["P2"]["query_consistent"] is True
    assert (
        report["protocol_invariants"]["P2"][
            "rewrite_snapshot_consistent"
        ]
        is True
    )
    assert report["calibration_questions"] == ["DEV-001"]
    assert report["empty_result_cases"] == []
    assert len(report["ranking_changes"]) == 72
    assert all(
        item["order_changed"] for item in report["ranking_changes"]
    )
    invariants = report["retrieval_invariants"]
    assert invariants["candidate_depth"] == 20
    assert invariants["final_depth"] == 5
    assert invariants["reranked_rows_checked"] == 72
    assert invariants["depth_violations"] == []
    assert invariants["candidate_violations"] == []
    assert invariants["final_violations"] == []
    assert invariants["ordering_violations"] == []
    assert invariants["reranker_violations"] == []
    assert invariants["nonfinite_score_violations"] == []
    assert invariants["reranker_model_consistent"] is True
    assert invariants["reranker_identity_consistent"] is True
    assert (
        invariants["reranker_models"]
        == ["BAAI/bge-reranker-v2-m3"]
    )
    assert (
        report["protocol_invariants"]["P1"][
            "catalog_query_consistent"
        ]
        is True
    )
    assert (
        report["protocol_invariants"]["P2"][
            "rewrite_snapshot_content_consistent"
        ]
        is True
    )
    separation = report["protocol_query_separation"]
    assert separation["questions_compared"] == 12
    assert separation["same_query_question_ids"] == []
    assert separation["queries_distinct"] is True


def test_pilot_matrix_p2_failure_scope_is_six_combinations(
    tmp_path: Path,
) -> None:
    from myagent.pilot_matrix import build_pilot_matrix_report

    question_root, annotation_path, run_dirs = build_pilot_fixture(
        tmp_path,
        fail_p2_question="DEV-001",
    )
    report = build_pilot_matrix_report(
        run_dirs,
        question_root=question_root,
        annotations=annotation_path,
    )

    assert report["reconciliation"]["planned"] == 144
    assert report["reconciliation"]["executed"] == 138
    assert report["reconciliation"]["failed"] == 6
    assert report["protocol_counts"]["P1"]["failed"] == 0
    assert report["protocol_counts"]["P2"]["failed"] == 6
    assert report["failure_scope"]["combinations_by_question"] == {
        "DEV-001": 6
    }
    assert report["failure_scope"]["affected_protocols"] == ["P2"]
    assert report["failure_scope"]["non_p2_combinations_affected"] == 0
    assert report["reconciliation"]["unpaired"] == 6

    healthy_root = tmp_path / "healthy"
    _, _, healthy_runs = build_pilot_fixture(healthy_root)
    healthy_by_name = {
        run_dir.name: run_dir for run_dir in healthy_runs
    }
    for run_dir in run_dirs:
        if not run_dir.name.startswith("p2-"):
            continue
        healthy_result = (
            healthy_by_name[run_dir.name]
            / "questions"
            / "DEV-001.json"
        )
        (run_dir / "questions" / "DEV-001.json").write_bytes(
            healthy_result.read_bytes()
        )
    repaired = build_pilot_matrix_report(
        run_dirs,
        question_root=question_root,
        annotations=annotation_path,
    )
    assert repaired["reconciliation"]["executed"] == 144
    assert repaired["reconciliation"]["failed"] == 0
    assert repaired["protocol_counts"]["P1"]["executed"] == 72
    assert repaired["protocol_counts"]["P2"]["executed"] == 72

    original_annotations = json.loads(
        annotation_path.read_text(encoding="utf-8")
    )
    pending_annotations = json.loads(
        json.dumps(original_annotations, ensure_ascii=False)
    )
    pending_annotations["questions"]["DEV-001"]["reviewed_pool"] = {}
    pending_annotations["questions"]["DEV-001"]["pending"] = [
        "chunk-001-a",
        "chunk-001-b",
    ]
    write_json(annotation_path, pending_annotations)
    pending = build_pilot_matrix_report(
        run_dirs,
        question_root=question_root,
        annotations=annotation_path,
    )
    assert pending["reconciliation"]["pending_review"] == 12
    assert pending["reconciliation"]["unpaired"] == 12
    assert pending["review_gate"]["human_reviewed_pairs"] == 22
    assert pending["review_gate"]["formal_selection_ready"] is False
    assert all(
        pair["unpaired_reasons"]["DEV-001"]["left"] == "pending_review"
        and pair["unpaired_reasons"]["DEV-001"]["right"]
        == "pending_review"
        for pair in pending["pair_comparisons"]
    )
    write_json(annotation_path, original_annotations)
    restored = build_pilot_matrix_report(
        run_dirs,
        question_root=question_root,
        annotations=annotation_path,
    )
    assert restored["reconciliation"]["executed"] == 144
    assert restored["reconciliation"]["failed"] == 0
    assert restored["reconciliation"]["scoreable"] == 144
    assert restored["reconciliation"]["pending_review"] == 0


def test_pilot_matrix_flags_depth_order_reranker_and_snapshot_violations(
    tmp_path: Path,
) -> None:
    from myagent.pilot_matrix import build_pilot_matrix_report

    question_root, annotation_path, run_dirs = build_pilot_fixture(tmp_path)
    p1_rerank = tmp_path / "runs" / "p1-bm25-rerank"
    p1_direct = tmp_path / "runs" / "p1-bm25"

    p1_result_path = p1_rerank / "questions" / "DEV-001.json"
    p1_result = json.loads(p1_result_path.read_text(encoding="utf-8"))
    p1_result["candidate_depth"] = 30
    p1_result["reranked_candidates"] = list(
        reversed(p1_result["reranked_candidates"])
    )
    p1_result["reranker"]["model"] = "other/reranker"
    write_json(p1_result_path, p1_result)

    direct_path = p1_direct / "questions" / "DEV-002.json"
    direct_result = json.loads(direct_path.read_text(encoding="utf-8"))
    direct_result["direct_top5"] = list(reversed(direct_result["direct_top5"]))
    write_json(direct_path, direct_result)

    snapshot_path = tmp_path / "rewrites" / "DEV-003.json"
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    snapshot["query"] = "篡改后的查询"
    write_json(snapshot_path, snapshot)

    report = build_pilot_matrix_report(
        run_dirs,
        question_root=question_root,
        annotations=annotation_path,
    )
    invariants = report["retrieval_invariants"]
    assert "P1-BR:DEV-001" in invariants["depth_violations"]
    assert "P1-BR:DEV-001" in invariants["ordering_violations"]
    assert "P1-B:DEV-002" in invariants["ordering_violations"]
    assert "P1-BR:DEV-001" in invariants["reranker_violations"]
    assert invariants["reranker_model_consistent"] is False
    assert (
        report["protocol_invariants"]["P2"][
            "rewrite_snapshot_content_consistent"
        ]
        is False
    )
    assert "DEV-003" in (
        report["protocol_invariants"]["P2"][
            "rewrite_snapshot_content_mismatch_question_ids"
        ]
    )


def test_write_pilot_matrix_report_is_content_addressed(
    tmp_path: Path,
) -> None:
    from myagent.pilot_matrix import (
        build_pilot_matrix_report,
        write_pilot_matrix_report,
    )

    question_root, annotation_path, run_dirs = build_pilot_fixture(tmp_path)
    report = build_pilot_matrix_report(
        run_dirs,
        question_root=question_root,
        annotations=annotation_path,
    )
    written = write_pilot_matrix_report(
        report,
        output_root=tmp_path / "reports",
    )
    second = write_pilot_matrix_report(
        report,
        output_root=tmp_path / "reports",
    )

    assert written["report_id"] == report["report_id"]
    assert written["report_path"] == second["report_path"]
    assert Path(written["report_path"]).is_file()
    assert Path(written["manifest_path"]).is_file()


def test_pilot_matrix_cli_reports_plan_and_pending_gate(
    tmp_path: Path,
) -> None:
    from tests.experiments.test_retrieval_batch import run_cli

    question_root, annotation_path, run_dirs = build_pilot_fixture(tmp_path)
    output_root = tmp_path / "reports"
    run_args: list[str] = []
    for run_dir in run_dirs:
        run_args.extend(["--run", str(run_dir)])
    result = run_cli(
        "pilot-matrix",
        *run_args,
        "--question-root",
        str(question_root),
        "--annotations",
        str(annotation_path),
        "--review-root",
        str(tmp_path / "review"),
        "--output-root",
        str(output_root),
    )

    assert result.returncode == 0, result.stderr
    assert "计划 144，执行 144" in result.stdout
    assert "P1-B：" in result.stdout
    assert "P2-HR：" in result.stdout
    reports = list(output_root.glob("pilot-matrix-*/pilot-matrix.json"))
    assert len(reports) == 1


def test_pilot_matrix_report_id_is_stable_across_directories(
    tmp_path: Path,
) -> None:
    from myagent.pilot_matrix import build_pilot_matrix_report

    source_root = tmp_path / "a"
    question_root, annotation_path, run_dirs = build_pilot_fixture(
        source_root
    )
    first = build_pilot_matrix_report(
        run_dirs,
        question_root=question_root,
        annotations=annotation_path,
    )

    target_root = tmp_path / "b"
    shutil.copytree(source_root, target_root)
    second = build_pilot_matrix_report(
        [
            target_root / "runs" / run_dir.name
            for run_dir in run_dirs
        ],
        question_root=target_root / "questions",
        annotations=target_root / "annotations.json",
    )

    assert first["report_id"] == second["report_id"]
    assert first["inputs"] != second["inputs"]


def test_pilot_matrix_resolves_relative_snapshot_against_snapshot_root(
    tmp_path: Path,
) -> None:
    from myagent.pilot_matrix import build_pilot_matrix_report

    question_root, annotation_path, run_dirs = build_pilot_fixture(tmp_path)
    for run_dir in run_dirs:
        if not run_dir.name.startswith("p2-"):
            continue
        for result_path in (run_dir / "questions").glob("*.json"):
            result = json.loads(result_path.read_text(encoding="utf-8"))
            snapshot = result.get("rewrite_snapshot")
            if not isinstance(snapshot, dict):
                continue
            snapshot["path"] = (
                f"rewrites/{result['question_id']}.json"
            )
            write_json(result_path, result)

    report = build_pilot_matrix_report(
        run_dirs,
        question_root=question_root,
        annotations=annotation_path,
        snapshot_root=tmp_path,
    )

    assert (
        report["protocol_invariants"]["P2"][
            "rewrite_snapshot_content_consistent"
        ]
        is True
    )
    assert (
        report["protocol_invariants"]["P2"][
            "rewrite_snapshot_file_missing_question_ids"
        ]
        == []
    )
