import json
import subprocess
import sys
from pathlib import Path


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def chunk(chunk_id: str, text: str, paper_id: str = "paper") -> dict:
    return {
        "chunk_id": chunk_id,
        "paper_id": paper_id,
        "title": "Paper",
        "section": "1 Introduction",
        "section_heading_line": 1,
        "line_start": 1,
        "line_end": 3,
        "char_start": 0,
        "char_end": len(text),
        "source_path": "reference/corpus/papers/text/paper.txt",
        "text": text,
        "text_sha256": f"sha-{chunk_id}",
    }


def build_fixture(tmp_path: Path) -> tuple[list[Path], Path, list[dict]]:
    chunks = [
        chunk("A", "alpha text", "a"),
        chunk("B", "beta text", "b"),
        chunk("C", "gamma text", "c"),
        chunk("D", "delta text", "d"),
    ]
    question = {
        "id": "DEV-001",
        "split": "dev",
        "question": "问题",
        "standalone_query": "问题",
        "facets": {"F1": "要点一", "F2": "要点二"},
        "evidence": [
            {
                "paper_id": "c",
                "facets": ["F1"],
                "mapped_chunk_ids": ["C"],
            },
            {
                "paper_id": "d",
                "facets": ["F2"],
                "mapped_chunk_ids": ["D"],
            },
        ],
        "version": 1,
    }
    questions = tmp_path / "questions"
    write_json(questions / "dev" / "DEV-001.json", question)

    run_a = tmp_path / "runs" / "run-a"
    write_json(
        run_a / "questions" / "DEV-001.json",
        {
            "question_id": "DEV-001",
            "run_id": "run-a",
            "run_version": "version-a",
            "protocol": "P1",
            "method": "bm25",
            "status": "completed",
            "candidates": [
                {"rank": 1, "chunk_id": "A", "score": 9.0},
                {"rank": 2, "chunk_id": "B", "score": 8.0},
            ],
        },
    )
    run_b = tmp_path / "runs" / "run-b"
    write_json(
        run_b / "questions" / "DEV-001.json",
        {
            "question_id": "DEV-001",
            "run_id": "run-b",
            "run_version": "version-b",
            "protocol": "P2",
            "method": "dense",
            "status": "completed",
            "candidates": [
                {"rank": 1, "chunk_id": "B", "score": 0.9},
                {"rank": 2, "chunk_id": "C", "score": 0.8},
            ],
        },
    )
    return [run_a, run_b], questions, chunks


def test_build_pool_deduplicates_repeated_runs_and_keeps_initial_positives(
    tmp_path: Path,
) -> None:
    from myagent.review_pool import build_candidate_pool

    runs, questions, chunks = build_fixture(tmp_path)
    output = tmp_path / "review"

    first = build_candidate_pool(
        run_dirs=[runs[0], runs[0], runs[1]],
        question_root=questions,
        output_root=output,
        chunks=chunks,
    )
    second = build_candidate_pool(
        run_dirs=runs,
        question_root=questions,
        output_root=output,
        chunks=chunks,
    )

    assert first["pool_version"] == second["pool_version"]
    question = first["questions"]["DEV-001"]
    assert question["candidate_rows"] == 4
    assert question["deduplicated_candidates"] == 3
    assert question["initial_positive_count"] == 2
    assert question["initial_positives_outside_pool"] == 1
    pairs = question["pairs"]
    assert list(pairs) == ["A", "B", "C", "D"]
    assert len(pairs["B"]["sources"]) == 2
    assert {
        source["method"] for source in pairs["B"]["sources"]
    } == {"bm25", "dense"}
    assert pairs["D"]["sources"] == []
    assert pairs["D"]["initial_facets"] == ["F2"]
    assert pairs["D"]["text"] == "delta text"


def _all_keys(value: object) -> set[str]:
    if isinstance(value, dict):
        keys = set(value)
        for item in value.values():
            keys.update(_all_keys(item))
        return keys
    if isinstance(value, list):
        keys: set[str] = set()
        for item in value:
            keys.update(_all_keys(item))
        return keys
    return set()


def test_blind_view_hides_methods_scores_ranks_and_ai_opinions(
    tmp_path: Path,
) -> None:
    from myagent.review_pool import (
        apply_ai_reviews,
        build_blind_view,
        build_candidate_pool,
        review_item_id,
    )

    runs, questions, chunks = build_fixture(tmp_path)
    output = tmp_path / "review"
    pool = build_candidate_pool(
        run_dirs=runs,
        question_root=questions,
        output_root=output,
        chunks=chunks,
    )
    item = lambda chunk_id: review_item_id(
        pool["pool_version"], "DEV-001", chunk_id
    )
    summary = apply_ai_reviews(
        output,
        [
            {
                "question_id": "DEV-001",
                "review_item_id": item("A"),
                "facets": ["F1"],
                "confidence": "high",
                "uncertain": False,
                "rationale": "A",
            },
            {
                "question_id": "DEV-001",
                "review_item_id": item("B"),
                "facets": [],
                "confidence": "high",
                "uncertain": False,
                "rationale": "B",
            },
            {
                "question_id": "DEV-001",
                "review_item_id": item("C"),
                "facets": ["F1", "F2"],
                "confidence": "medium",
                "uncertain": False,
                "rationale": "C",
            },
            {
                "question_id": "DEV-001",
                "review_item_id": item("D"),
                "facets": ["F2"],
                "confidence": "medium",
                "uncertain": True,
                "rationale": "D",
            },
        ],
    )

    assert summary["ai_reviewed"] == 4
    view = build_blind_view(output, "DEV-001")
    assert view["question"]["facets"] == {
        "F1": "要点一",
        "F2": "要点二",
    }
    assert len(view["items"]) == 4
    keys = _all_keys(view)
    assert not keys.intersection(
        {"method", "score", "rank", "sources", "run_id", "chunk_id", "ai"}
    )
    by_text = {entry["text"]: entry for entry in view["items"]}
    assert by_text["alpha text"]["source"] == {
        "paper_id": "a",
        "title": "Paper",
        "section": "1 Introduction",
        "line_start": 1,
        "line_end": 3,
        "source_path": "reference/corpus/papers/text/paper.txt",
    }
    assert by_text["beta text"]["review_status"] == "pending_human"
    assert by_text["delta text"]["review_status"] == "disputed"
    assert by_text["delta text"]["final_facets"] is None
    revealed = build_blind_view(output, "DEV-001", include_ai=True)
    revealed_by_text = {entry["text"]: entry for entry in revealed["items"]}
    assert revealed_by_text["delta text"]["ai_review"]["facets"] == ["F2"]


def test_sampling_agreement_and_systematic_expansion(tmp_path: Path) -> None:
    from myagent.review_pool import (
        apply_ai_reviews,
        apply_human_reviews,
        build_blind_view,
        build_candidate_pool,
        build_review_queue_view,
        create_human_review_queue,
        review_item_id,
    )

    runs, questions, chunks = build_fixture(tmp_path)
    output = tmp_path / "review"
    pool = build_candidate_pool(
        run_dirs=runs,
        question_root=questions,
        output_root=output,
        chunks=chunks,
    )
    item = lambda chunk_id: review_item_id(
        pool["pool_version"], "DEV-001", chunk_id
    )
    apply_ai_reviews(
        output,
        [
            {
                "question_id": "DEV-001",
                "review_item_id": item(chunk_id),
                "facets": facets,
                "uncertain": chunk_id == "D",
                "rationale": chunk_id,
            }
            for chunk_id, facets in (
                ("A", ["F1"]),
                ("B", []),
                ("C", ["F1", "F2"]),
                ("D", ["F2"]),
            )
        ],
    )
    queue = create_human_review_queue(
        output, seed=17, fraction=0.1, expand_fraction=1.0
    )
    sampling = queue["sampling"]
    assert sampling["seed"] == 17
    assert sampling["dispute_count"] == 1
    assert sampling["requested_sample_count"] == 1
    assert sampling["sample_count"] == 1
    assert len(queue["items"]) == 2
    assert "ai_review" not in _all_keys(queue)

    sample_id = sampling["sample_item_ids"][0]
    revealed = build_blind_view(output, "DEV-001", include_ai=True)
    sample_ai = next(
        entry["ai_review"]["facets"]
        for entry in revealed["items"]
        if entry["review_item_id"] == sample_id
    )
    opposite = [] if sample_ai else ["F1"]
    human = apply_human_reviews(
        output,
        [
            {
                "question_id": "DEV-001",
                "review_item_id": sample_id,
                "facets": opposite,
                "reviewer_id": "human-1",
                "rationale": "抽查分歧",
            },
            {
                "question_id": "DEV-001",
                "review_item_id": item("D"),
                "facets": ["F2"],
                "reviewer_id": "human-1",
                "rationale": "裁决",
            },
        ],
        agreement_threshold=0.8,
        min_sample_reviews=1,
    )

    assert human["actual_human_reviewed_pairs"] == 2
    assert human["completed_sample_pairs"] == 1
    assert human["sample_agreement_rate"] == 0
    assert human["systematic_expansion_triggered"] is True
    after = create_human_review_queue(output)
    assert after["sampling"]["expansion_rounds"][0]["added_count"] == 2
    assert len(after["items"]) == 4
    queue_view = build_review_queue_view(output, hide_ai=True)
    assert "ai_review" not in _all_keys(queue_view)
    assert {
        entry["review_status"] for entry in queue_view["items"]
    } == {"pending_human", "disputed", "reviewed"}


def test_equivalent_evidence_creates_new_version_and_preserves_old_pool(
    tmp_path: Path,
) -> None:
    from myagent.review_pool import (
        add_equivalent_evidence,
        apply_ai_reviews,
        apply_human_reviews,
        build_blind_view,
        build_candidate_pool,
        create_human_review_queue,
        export_reviewed_pool,
        load_annotation_version,
        review_item_id,
    )

    runs, questions, chunks = build_fixture(tmp_path)
    extra_chunk = chunk("E", "epsilon equivalent", "e")
    output = tmp_path / "review"
    pool = build_candidate_pool(
        run_dirs=runs,
        question_root=questions,
        output_root=output,
        chunks=chunks,
    )
    item = lambda chunk_id: review_item_id(
        pool["pool_version"], "DEV-001", chunk_id
    )
    apply_ai_reviews(
        output,
        [
            {
                "question_id": "DEV-001",
                "review_item_id": item(chunk_id),
                "facets": facets,
                "uncertain": chunk_id == "D",
                "rationale": chunk_id,
            }
            for chunk_id, facets in (
                ("A", ["F1"]),
                ("B", []),
                ("C", ["F1", "F2"]),
                ("D", ["F2"]),
            )
        ],
    )
    create_human_review_queue(output, seed=5, fraction=0)
    apply_human_reviews(
        output,
        [
            {
                "question_id": "DEV-001",
                "review_item_id": item("D"),
                "facets": ["F2"],
                "reviewer_id": "human-1",
                "rationale": "确认争议",
            }
        ],
    )
    version_one = load_annotation_version(output, 1)
    assert "E" not in version_one["questions"]["DEV-001"]["reviewed_pool"]

    added = add_equivalent_evidence(
        output,
        question_id="DEV-001",
        chunk_id="E",
        facets=["F2"],
        reviewer_id="human-1",
        rationale="另一处独立支持 F2",
        chunks=[*chunks, extra_chunk],
    )

    assert added["annotation_version"] == 2
    assert added["pool_changed"] is True
    version_one_again = load_annotation_version(output, 1)
    version_two = load_annotation_version(output, 2)
    assert "E" not in version_one_again["questions"]["DEV-001"]["reviewed_pool"]
    assert version_two["questions"]["DEV-001"]["reviewed_pool"]["E"] == ["F2"]
    current = export_reviewed_pool(output)
    assert current["reviewed_pool"]["DEV-001"]["E"] == ["F2"]
    assert set(current["pending"]["DEV-001"]) == {"A", "B", "C"}
    view = build_blind_view(output, "DEV-001")
    by_text = {entry["text"]: entry for entry in view["items"]}
    assert by_text["delta text"]["equivalent_evidence"] is True
    assert by_text["epsilon equivalent"]["equivalent_evidence"] is True
    assert by_text["delta text"]["final_facets"] == ["F2"]


def test_review_pool_cli_runs_from_blind_queue_to_shared_pool(
    tmp_path: Path,
) -> None:
    runs, questions, chunks = build_fixture(tmp_path)
    all_chunks = [*chunks, chunk("E", "epsilon equivalent", "e")]
    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text(
        "\n".join(json.dumps(item) for item in all_chunks) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    output = tmp_path / "review"
    view_path = tmp_path / "view.json"
    export_path = tmp_path / "reviewed.json"

    def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "myagent", *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )

    built = run_cli(
        "review-pool",
        "build",
        "--run",
        str(runs[0]),
        "--run",
        str(runs[1]),
        "--question-root",
        str(questions),
        "--output-root",
        str(output),
        "--chunks",
        str(chunks_path),
    )
    assert built.returncode == 0, built.stderr
    screened = run_cli(
        "review-pool",
        "ai-screen",
        "--output-root",
        str(output),
    )
    assert screened.returncode == 0, screened.stderr
    queued = run_cli(
        "review-pool",
        "queue",
        "--output-root",
        str(output),
        "--seed",
        "42",
        "--fraction",
        "0.1",
    )
    assert queued.returncode == 0, queued.stderr
    viewed = run_cli(
        "review-pool",
        "view",
        "--output-root",
        str(output),
        "--queue",
        "--output",
        str(view_path),
    )
    assert viewed.returncode == 0, viewed.stderr
    view = json.loads(view_path.read_text(encoding="utf-8"))
    assert view["items"]
    assert "ai_review" not in _all_keys(view)
    first = view["items"][0]
    decision_path = tmp_path / "human.json"
    write_json(
        decision_path,
        {
            "decisions": [
                {
                    "question_id": first["question_id"],
                    "review_item_id": first["review_item_id"],
                    "facets": [],
                    "reviewer_id": "cli-test-demo",
                    "rationale": "测试队列记录",
                }
            ]
        },
    )
    recorded = run_cli(
        "review-pool",
        "record",
        "--input",
        str(decision_path),
        "--min-sample-reviews",
        "999",
        "--output-root",
        str(output),
    )
    assert recorded.returncode == 0, recorded.stderr
    added = run_cli(
        "review-pool",
        "add-equivalent",
        "--question",
        "DEV-001",
        "--chunk-id",
        "E",
        "--facets",
        "F2",
        "--reviewer-id",
        "cli-test-demo",
        "--rationale",
        "测试补入等价证据",
        "--chunks",
        str(chunks_path),
        "--output-root",
        str(output),
    )
    assert added.returncode == 0, added.stderr
    exported = run_cli(
        "review-pool",
        "export",
        "--output-root",
        str(output),
        "--output",
        str(export_path),
    )
    assert exported.returncode == 0, exported.stderr
    shared = json.loads(export_path.read_text(encoding="utf-8"))
    assert shared["reviewed_pool"]["DEV-001"]["E"] == ["F2"]
    assert "E" not in shared["pending"]["DEV-001"]
