import json
from pathlib import Path

import pytest

from myagent.corpus import PROJECT_ROOT


RETRIEVAL_ROOT = PROJECT_ROOT / "data" / "retrieval"


def _merge_same_line_fragment(existing: str, fragment: str) -> str:
    if not existing:
        return fragment
    if not fragment:
        return existing
    if fragment in existing:
        return existing
    if existing in fragment:
        return fragment
    if (
        existing.endswith(fragment)
        or fragment.endswith(existing)
        or existing.startswith(fragment)
        or fragment.startswith(existing)
    ):
        return existing if len(existing) >= len(fragment) else fragment
    return f"{existing} {fragment}"


def _build_question_text_dir(
    tmp_path: Path, question_paths: list[Path]
) -> Path:
    """用题目摘录构造最小正文，避免测试依赖被忽略的本机语料。"""
    expanded_paths: list[Path] = []
    for path in question_paths:
        if path.is_dir():
            expanded_paths.extend(sorted(path.glob("*.json")))
        else:
            expanded_paths.append(path)

    fragments: dict[tuple[str, int], dict[str, list[str]]] = {}
    for path in expanded_paths:
        question = json.loads(path.read_text(encoding="utf-8"))
        for item in question.get("evidence", []):
            parts = item["quote"].split("\n")
            start = int(item["start_line"])
            end = int(item["end_line"])
            for offset, line_number in enumerate(range(start, end + 1)):
                part = parts[offset] if offset < len(parts) else ""
                if line_number == start and line_number < end:
                    category = "start"
                elif line_number == end and line_number > start:
                    category = "end"
                else:
                    category = "single"
                fragments.setdefault(
                    (str(item["paper_id"]), line_number), {}
                ).setdefault(category, []).append(part)

    lines_by_paper: dict[str, dict[int, str]] = {}
    for (paper_id, line_number), categories in fragments.items():
        merged = ""
        for category in ("end", "single", "start"):
            for fragment in categories.get(category, []):
                merged = _merge_same_line_fragment(merged, fragment)
        lines_by_paper.setdefault(paper_id, {})[line_number] = merged

    text_dir = tmp_path / "text"
    text_dir.mkdir(parents=True, exist_ok=True)
    for paper_id, lines_by_number in lines_by_paper.items():
        length = max(lines_by_number) + 1
        lines = [""] * length
        for line_number, text in lines_by_number.items():
            lines[line_number - 1] = text
        (text_dir / f"{paper_id}.txt").write_text(
            "\n".join(lines) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    return text_dir


@pytest.fixture(scope="session")
def bank_text_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _build_question_text_dir(
        tmp_path_factory.mktemp("bank-text"),
        [RETRIEVAL_ROOT / "dev", RETRIEVAL_ROOT / "val"],
    )


@pytest.fixture(scope="session")
def val_v2_text_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _build_question_text_dir(
        tmp_path_factory.mktemp("val-v2-text"),
        [RETRIEVAL_ROOT / "val-v2" / "val"],
    )


@pytest.fixture(scope="session")
def dev001_text_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _build_question_text_dir(
        tmp_path_factory.mktemp("dev001-text"),
        [RETRIEVAL_ROOT / "dev" / "DEV-001.json"],
    )
