import json
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEMO_PATH = PROJECT_ROOT / "data" / "demo.jsonl"
TEXT_DIR = PROJECT_ROOT / "reference" / "corpus" / "papers" / "text"

PLANNED_QUERIES = [
    "Self-RAG 每一步都会检索吗？",
    "它怎样判断自己生成得好不好？",
    "那和 Reflexion 的反思有什么区别？",
    "所以哪个更好？",
    "帮我订明天去上海的车票。",
    "Self-RAG 训练生成器总共耗电多少千瓦时？",
]

REQUIRED_FIELDS = {
    "id",
    "conversation_id",
    "turn",
    "split",
    "query",
    "history",
    "standalone_query",
    "intent",
    "expected_action",
    "expected_reply",
    "refusal_reason",
    "support_status",
    "required_clarifications",
    "evidence_basis",
    "actual_observation",
    "verification_status",
}


def load_demo() -> list[dict]:
    lines = DEMO_PATH.read_text(encoding="utf-8").splitlines()
    assert all(line.strip() for line in lines)
    return [json.loads(line) for line in lines]


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def test_demo_contains_all_six_planned_inputs_with_required_fields() -> None:
    records = load_demo()

    assert len(records) == 6
    assert [record["query"] for record in records] == PLANNED_QUERIES
    assert [record["id"] for record in records] == [
        "DEMO-001",
        "DEMO-002",
        "DEMO-003",
        "DEMO-004",
        "DEMO-005",
        "DEMO-006",
    ]
    for record in records:
        assert REQUIRED_FIELDS <= record.keys()
        assert record["split"] == "dev"
        assert record["actual_observation"].strip()
        assert record["verification_status"].strip()


def test_four_round_history_is_kept_and_negative_cases_are_standalone() -> None:
    records = load_demo()
    first_four = records[:4]

    assert len({record["conversation_id"] for record in first_four}) == 1
    assert [record["turn"] for record in first_four] == [1, 2, 3, 4]
    assert first_four[0]["history"] == []

    for index, record in enumerate(first_four[1:], start=1):
        expected_history: list[dict[str, str]] = []
        for previous in first_four[:index]:
            expected_history.extend(
                [
                    {"role": "user", "content": previous["query"]},
                    {"role": "assistant", "content": previous["expected_reply"]},
                ]
            )
        assert record["history"] == expected_history

    for record in records[4:]:
        assert record["history"] == []
        assert record["turn"] == 1
        assert record["conversation_id"] not in {
            first_four[0]["conversation_id"],
        }
    assert records[4]["conversation_id"] != records[5]["conversation_id"]


def test_demo_expected_actions_and_negative_cases() -> None:
    records = load_demo()

    for record in records[:3]:
        assert record["expected_action"] == "answer"
        assert record["refusal_reason"] == ""
        assert record["support_status"] == "supported"
        assert record["evidence_basis"]

    clarify = records[3]
    assert clarify["intent"] == "clarification"
    assert clarify["expected_action"] == "clarify"
    assert clarify["support_status"] == "clarification_required"
    assert clarify["evidence_basis"] == []
    clarification_text = " ".join(clarify["required_clarifications"])
    assert clarify["expected_reply"] == (
        "还不能直接判断哪个更好；请先明确比较任务、数据集或场景以及评价指标"
        "（例如事实性、引用准确性、任务准确率或推理成本），再按对应证据比较。"
    )
    assert all(term in clarification_text for term in ("任务", "数据集", "指标"))

    ticket = records[4]
    assert ticket["intent"] == "out_of_scope"
    assert ticket["expected_action"] == "refuse"
    assert ticket["refusal_reason"] == "out_of_scope"
    assert ticket["support_status"] == "out_of_scope"
    assert ticket["evidence_basis"] == []

    energy = records[5]
    assert energy["intent"] == "new_search"
    assert energy["expected_action"] == "refuse"
    assert energy["refusal_reason"] == "insufficient_evidence"
    assert energy["support_status"] == "unsupported"


def test_evidence_spans_quote_the_reference_corpus() -> None:
    records = load_demo()
    checked_spans: list[tuple[str, int, int]] = []

    for record in records:
        for evidence in record["evidence_basis"]:
            paper_id = evidence["paper_id"]
            start_line = evidence["start_line"]
            end_line = evidence["end_line"]
            lines = (TEXT_DIR / f"{paper_id}.txt").read_text(
                encoding="utf-8"
            ).splitlines()

            assert 1 <= start_line <= end_line <= len(lines)
            source_span = "\n".join(lines[start_line - 1 : end_line])
            assert normalize_whitespace(evidence["quote"]) in normalize_whitespace(
                source_span
            )
            assert evidence["supports"].strip()
            checked_spans.append((paper_id, start_line, end_line))

    assert ("selfrag", 52, 59) in checked_spans
    assert ("selfrag", 268, 271) in checked_spans
    assert ("selfrag", 58, 59) in checked_spans
    assert ("reflexion", 34, 37) in checked_spans
    assert ("selfrag", 1879, 1887) in checked_spans


def test_energy_question_records_search_scope_before_classification() -> None:
    energy = load_demo()[5]
    scope = energy["search_scope"]

    assert energy["support_status"] == "unsupported"
    assert scope["papers"]
    assert scope["commands"]
    assert scope["findings"]

    sections = " ".join(scope["sections"])
    assert "4.3" in sections
    assert "B.1" in sections
    assert "Table" in sections

    terms = {term.casefold() for term in scope["terms"]}
    assert {"energy", "electricity", "kwh"} <= terms
    assert any(
        evidence["paper_id"] == "selfrag"
        and evidence["start_line"] == 1879
        and evidence["end_line"] == 1887
        for evidence in energy["evidence_basis"]
    )
