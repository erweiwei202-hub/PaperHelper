import json
import shutil
from pathlib import Path

from tests.experiments.test_pilot_matrix import (
    QUESTION_IDS,
    build_pilot_fixture,
    write_json,
)


BODY_MARKER = "BODY_TEXT_SHOULD_NOT_APPEAR"
SNIPPET_MARKER = "SNIPPET_SHOULD_NOT_APPEAR"
POOL_TEXT_MARKER = "POOL_TEXT_SHOULD_NOT_APPEAR"


def build_evidence_fixture(
    tmp_path: Path,
) -> tuple[Path, Path, Path, list[Path]]:
    source_root = tmp_path / "src"
    question_root, annotation_path, run_dirs = build_pilot_fixture(
        source_root
    )
    first_run = next(
        run_dir for run_dir in run_dirs if run_dir.name == "p1-bm25"
    )
    for result_path in sorted((first_run / "questions").glob("*.json")):
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        for item in payload.get("candidates", []):
            item["text"] = BODY_MARKER
            item["snippet"] = SNIPPET_MARKER
        for item in payload.get("direct_top5", []):
            item["text"] = BODY_MARKER
            item["snippet"] = SNIPPET_MARKER
        payload["fusion"] = {
            "top20": [
                {
                    "chunk_id": "chunk-001-a",
                    "fusion_rank": 1,
                    "text": BODY_MARKER,
                    "snippet": SNIPPET_MARKER,
                }
            ],
            "union": [],
            "truncated": [],
        }
        write_json(result_path, payload)

    review_root = source_root / "review"
    pool_questions = {}
    for number, question_id in enumerate(QUESTION_IDS, start=1):
        chunk_ids = [
            f"chunk-{number:03d}-a",
            f"chunk-{number:03d}-b",
        ]
        first_run = run_dirs[0]
        pool_questions[question_id] = {
            "question_id": question_id,
            "split": "dev",
            "question": f"问题 {number}",
            "question_version": 1,
            "candidate_rows": len(chunk_ids),
            "deduplicated_candidates": len(chunk_ids),
            "initial_positive_count": 0,
            "initial_positives_outside_pool": 0,
            "pairs": {
                chunk_id: {
                    "paper_id": "selfrag",
                    "title": "Self-RAG",
                    "section": "Appendix",
                    "section_heading_line": 1,
                    "line_start": 1,
                    "line_end": 2,
                    "char_start": 0,
                    "char_end": 100,
                    "source_path": "reference/corpus/papers/text/selfrag.txt",
                    "text": POOL_TEXT_MARKER,
                    "text_sha256": "test-sha",
                    "sources": [
                        {
                            "run_dir": str(first_run),
                            "run_id": first_run.name,
                            "method": "bm25",
                            "rank": 1,
                        }
                    ],
                    "initial_positive": False,
                    "initial_facets": [],
                }
                for chunk_id in chunk_ids
            },
        }
    pool_version = "pilot-evidence-test-pool"
    write_json(
        review_root / "pool" / "pool.json",
        {
            "schema_version": 1,
            "source_runs": [
                {
                    "run_id": run_dir.name,
                    "run_dir": str(run_dir),
                }
                for run_dir in run_dirs
            ],
            "questions": pool_questions,
            "pool_version": pool_version,
        },
    )
    write_json(
        review_root / "pool" / "manifest.json",
        {
            "schema_version": 1,
            "pool_version": pool_version,
            "pool_path": str(review_root / "pool" / "pool.json"),
            "question_count": len(QUESTION_IDS),
            "candidate_rows": 24,
            "deduplicated_candidates": 24,
            "initial_positives_outside_pool": 0,
            "source_runs": [
                {
                    "run_id": run_dir.name,
                    "run_dir": str(run_dir),
                    "protocol": (
                        "P1"
                        if run_dir.name.startswith("p1-")
                        else "P2"
                    ),
                    "method": run_dir.name.split("-")[1],
                }
                for run_dir in run_dirs
            ],
        },
    )
    annotations = json.loads(
        annotation_path.read_text(encoding="utf-8")
    )
    annotations["pool_version"] = pool_version
    write_json(annotation_path, annotations)
    return question_root, annotation_path, review_root, run_dirs


def test_evidence_package_build_compacts_body_and_rewrites_snapshot_paths(
    tmp_path: Path,
) -> None:
    from myagent.pilot_evidence import build_pilot_evidence_package

    question_root, annotation_path, review_root, run_dirs = (
        build_evidence_fixture(tmp_path)
    )
    package_dir = tmp_path / "package"
    built = build_pilot_evidence_package(
        package_dir,
        run_dirs=run_dirs,
        question_root=question_root,
        annotations=annotation_path,
        review_root=review_root,
    )

    assert built["verified"] is True
    assert built["run_count"] == 12
    assert built["question_count"] == 12
    assert built["file_count"] > 0
    manifest = json.loads(
        (package_dir / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["package_version"] == "pilot-evidence-v1"
    assert manifest["expected_report_id"] == built["expected_report_id"]
    assert manifest["review"]["pool_included"] is True
    assert manifest["review"]["pool_version"] == "pilot-evidence-test-pool"

    for result_path in (
        package_dir / "runs" / "retrieval"
    ).rglob("questions/*.json"):
        text = result_path.read_text(encoding="utf-8")
        assert BODY_MARKER not in text
        assert SNIPPET_MARKER not in text
        payload = json.loads(text)
        for key in (
            "candidates",
            "direct_top5",
            "reranked_candidates",
            "reranked_top5",
            "final_top5",
        ):
            for item in payload.get(key, []):
                assert "text" not in item
                assert "snippet" not in item
        if payload.get("fusion"):
            assert payload["fusion"]["top20"] == [
                {
                    "chunk_id": "chunk-001-a",
                    "fusion_rank": 1,
                }
            ]

    pool_text = (
        package_dir / "review" / "pool" / "pool.json"
    ).read_text(encoding="utf-8")
    assert POOL_TEXT_MARKER not in pool_text
    assert str(tmp_path) not in pool_text
    compacted_pool = json.loads(pool_text)
    assert all(
        item["run_dir"] == f"runs/retrieval/{item['run_id']}"
        for item in compacted_pool["source_runs"]
    )
    first_pair = next(
        iter(
            next(
                iter(compacted_pool["questions"].values())
            )["pairs"].values()
        )
    )
    assert first_pair["sources"][0]["run_dir"] == (
        f"runs/retrieval/{run_dirs[0].name}"
    )

    p2_result = json.loads(
        (
            package_dir
            / "runs"
            / "retrieval"
            / "p2-bm25"
            / "questions"
            / "DEV-001.json"
        ).read_text(encoding="utf-8")
    )
    snapshot = p2_result["rewrite_snapshot"]
    assert snapshot["path"] == "rewrites/shared/questions/DEV-001.json"
    snapshot_path = package_dir / snapshot["path"]
    assert snapshot_path.is_file()
    assert (
        snapshot_path.read_bytes()
        == (
            tmp_path / "src" / "rewrites" / "DEV-001.json"
        ).read_bytes()
    )


def test_evidence_verify_and_replay_survive_directory_move(
    tmp_path: Path,
) -> None:
    from myagent.pilot_evidence import (
        build_pilot_evidence_package,
        replay_pilot_evidence,
        verify_pilot_evidence,
    )

    question_root, annotation_path, review_root, run_dirs = (
        build_evidence_fixture(tmp_path)
    )
    package_dir = tmp_path / "package"
    built = build_pilot_evidence_package(
        package_dir,
        run_dirs=run_dirs,
        question_root=question_root,
        annotations=annotation_path,
        review_root=review_root,
    )
    verification = verify_pilot_evidence(package_dir)
    assert verification["ok"] is True
    assert (
        verification["actual_report_id"]
        == built["expected_report_id"]
    )

    moved = tmp_path / "moved" / "package"
    shutil.copytree(package_dir, moved)
    moved_verification = verify_pilot_evidence(moved)
    assert moved_verification["ok"] is True
    report = replay_pilot_evidence(moved)
    assert report["report_id"] == built["expected_report_id"]
    assert (
        report["protocol_invariants"]["P2"][
            "rewrite_snapshot_content_consistent"
        ]
        is True
    )
    assert report["review_gate"]["formal_selection_ready"] is False
    assert report["review_gate"]["actual_human_reviewed_pairs"] == 0


def test_evidence_verify_detects_tampering(tmp_path: Path) -> None:
    from myagent.pilot_evidence import (
        build_pilot_evidence_package,
        verify_pilot_evidence,
    )

    question_root, annotation_path, review_root, run_dirs = (
        build_evidence_fixture(tmp_path)
    )
    package_dir = tmp_path / "package"
    build_pilot_evidence_package(
        package_dir,
        run_dirs=run_dirs,
        question_root=question_root,
        annotations=annotation_path,
        review_root=review_root,
    )
    target = (
        package_dir
        / "runs"
        / "retrieval"
        / "p1-bm25"
        / "questions"
        / "DEV-001.json"
    )
    target.write_text(
        target.read_text(encoding="utf-8") + " ",
        encoding="utf-8",
    )
    verification = verify_pilot_evidence(package_dir)
    assert verification["ok"] is False
    assert any(
        "文件字节数不一致" in error or "文件哈希不一致" in error
        for error in verification["errors"]
    )


def test_evidence_verify_detects_leaked_body_fields(
    tmp_path: Path,
) -> None:
    from myagent.pilot_evidence import (
        build_pilot_evidence_package,
        verify_pilot_evidence,
    )

    question_root, annotation_path, review_root, run_dirs = (
        build_evidence_fixture(tmp_path)
    )
    package_dir = tmp_path / "package"
    build_pilot_evidence_package(
        package_dir,
        run_dirs=run_dirs,
        question_root=question_root,
        annotations=annotation_path,
        review_root=review_root,
    )
    target = (
        package_dir
        / "runs"
        / "retrieval"
        / "p1-bm25"
        / "questions"
        / "DEV-001.json"
    )
    payload = json.loads(target.read_text(encoding="utf-8"))
    payload["fusion"] = {
        "top20": [{"chunk_id": "chunk-001-a", "text": BODY_MARKER}]
    }
    write_json(target, payload)
    verification = verify_pilot_evidence(package_dir)
    assert verification["ok"] is False
    assert any(
        "残留正文字段" in error
        for error in verification["errors"]
    )


def test_pilot_evidence_cli_build_verify_replay(tmp_path: Path) -> None:
    from tests.experiments.test_retrieval_batch import run_cli

    question_root, annotation_path, review_root, run_dirs = (
        build_evidence_fixture(tmp_path)
    )
    package_dir = tmp_path / "package"
    output_root = tmp_path / "reports"
    run_args: list[str] = []
    for run_dir in run_dirs:
        run_args.extend(["--run", str(run_dir)])

    build_result = run_cli(
        "pilot-evidence",
        "build",
        *run_args,
        "--question-root",
        str(question_root),
        "--annotations",
        str(annotation_path),
        "--review-root",
        str(review_root),
        "--output",
        str(package_dir),
    )
    assert build_result.returncode == 0, build_result.stderr
    assert "证据包自检：通过" in build_result.stdout

    verify_result = run_cli(
        "pilot-evidence", "verify", str(package_dir)
    )
    assert verify_result.returncode == 0, verify_result.stderr
    assert "证据包校验：通过" in verify_result.stdout

    replay_result = run_cli(
        "pilot-evidence",
        "replay",
        str(package_dir),
        "--output-root",
        str(output_root),
    )
    assert replay_result.returncode == 0, replay_result.stderr
    assert "试验矩阵报告：" in replay_result.stdout
    summary = next(output_root.glob("pilot-matrix-*/results.md"))
    table = summary.read_text(encoding="utf-8")
    assert "前5完整命中率" in table
    rows = [
        line for line in table.splitlines()
        if line.startswith(("| 中文", "| 英文改写"))
    ]
    assert len(rows) == 12
    assert all(row in replay_result.stdout for row in rows)
    assert "| 中文 | BM25 | 否 | 12/12 | 100.00% | 100.00% | 100.00% | 12/12 |" in rows
    assert len(
        list(output_root.glob("pilot-matrix-*/pilot-matrix.json"))
    ) == 1
