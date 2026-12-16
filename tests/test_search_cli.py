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
