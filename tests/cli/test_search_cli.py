"""短语检索命令行回归测试。"""

import subprocess
import sys


def run_search(query: str, *extra_args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "myagent", "search", query, *extra_args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def test_search_is_case_insensitive_and_returns_selfrag_source() -> None:
    result = run_search("Reflection Tokens", "--limit", "1")

    assert result.returncode == 0
    assert "selfrag" in result.stdout
    assert "第 24-26 行" in result.stdout
    assert "special tokens, called reflection tokens" in result.stdout


def test_search_matches_a_phrase_split_across_source_lines() -> None:
    result = run_search("episodic memory", "--limit", "1")

    assert result.returncode == 0
    assert "reflexion" in result.stdout
    assert "第 35-37 行" in result.stdout
    assert "episodic\nmemory buffer" in result.stdout


def test_search_reports_no_match_as_a_normal_result() -> None:
    query = "zz_d01_nohit_71"
    result = run_search(query)

    assert result.returncode == 0
    assert result.stdout.strip() == f"未找到匹配结果：{query}"
    assert result.stderr == ""


def test_search_shows_source_context_covering_selfrag_judgment_range() -> None:
    result = run_search("retrieval token", "--limit", "1")

    assert result.returncode == 0
    assert "1. selfrag（第 55-56 行）" in result.stdout
    assert "原文上下文（第 52-59 行）：" in result.stdout
    assert "    54 | given an input prompt and preceding generations, SELF-RAG first determines if augmenting the" in result.stdout
    assert "    55 | continued generation with retrieved passages would be helpful. If so, it outputs a retrieval token that" in result.stdout
    assert "    58 | 2). It then generates critique tokens to criticize its own output and choose best one (Step 3) in terms" in result.stdout
    assert "    59 | of factuality and overall quality. This process differs from conventional RAG (Figure 1 left), which" in result.stdout


def test_search_shows_reflexion_feedback_context_across_lines() -> None:
    result = run_search("linguistic feedback", "--limit", "1")

    assert result.returncode == 0
    assert "1. reflexion（第 33-35 行）" in result.stdout
    assert "原文上下文（第 30-38 行）：" in result.stdout
    assert "    34 | novel framework to reinforce language agents not by updating weights, but in-" in result.stdout
    assert "    35 | stead through linguistic feedback. Concretely, Reflexion agents verbally reflect" in result.stdout
    assert "    37 | memory buffer to induce better decision-making in subsequent trials. Reflexion is" in result.stdout


def test_search_context_window_is_configurable() -> None:
    result = run_search("retrieval token", "--limit", "1", "--context", "1")

    assert result.returncode == 0
    assert "原文上下文（第 54-57 行）：" in result.stdout
    assert "would be helpful" in result.stdout
    assert "critique tokens" not in result.stdout


def test_truncated_context_loses_decisive_condition() -> None:
    truncated_reflexion = run_search(
        "episodic memory", "--limit", "1", "--context", "0"
    )
    full_reflexion = run_search("episodic memory", "--limit", "1")

    assert truncated_reflexion.returncode == 0
    assert "maintain their own reflective text in an episodic" in truncated_reflexion.stdout
    assert "not by updating weights" not in truncated_reflexion.stdout
    assert "linguistic feedback" not in truncated_reflexion.stdout
    assert "原文上下文" not in truncated_reflexion.stdout
    assert "not by updating weights" in full_reflexion.stdout
    assert "stead through linguistic feedback." in full_reflexion.stdout

    truncated_selfrag = run_search("retrieval token", "--limit", "1", "--context", "0")
    full_selfrag = run_search("retrieval token", "--limit", "1")

    assert truncated_selfrag.returncode == 0
    assert "If so, it outputs a retrieval token that" in truncated_selfrag.stdout
    assert "would be helpful" not in truncated_selfrag.stdout
    assert "determines if augmenting" not in truncated_selfrag.stdout
    assert "would be helpful" in full_selfrag.stdout
    assert "determines if augmenting" in full_selfrag.stdout
