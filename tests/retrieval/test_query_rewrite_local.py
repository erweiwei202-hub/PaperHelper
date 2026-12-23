import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


class LocalPromptStubRewriter:
    identity = {
        "provider": "local_onnx_seq2seq",
        "model": "local-test",
        "revision": "rev-local",
        "prompt_version": "p2-local-visible-v1",
        "prompt_sha256": "template-sha",
    }

    def __init__(self) -> None:
        self.calls: list[list[dict[str, str]]] = []

    def complete(self, messages: list[dict[str, str]]):
        from myagent.query_rewrite import RewriteModelResult

        self.calls.append(messages)
        return RewriteModelResult(
            ok=True,
            raw_output='{"query":"How does the model judge relevance?"}',
            native_output="How does the model judge relevance?",
            model="local-test",
            usage={
                "available": True,
                "input_tokens": 9,
                "output_tokens": 7,
                "total_tokens": 16,
            },
            elapsed_ms=18.0,
            cost={
                "available": False,
                "amount": None,
                "currency": "USD",
                "reason": "本地推理无 API 单价",
            },
            metadata={
                "translation_source": "模型怎样判断相关性？",
                "output_adapter": "json-envelope-v1",
            },
        )


def write_question(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def test_local_model_missing_files_reports_pinned_retry(
    tmp_path: Path,
) -> None:
    from myagent.query_rewrite import (
        LocalModelConfigurationError,
        load_local_rewriter,
    )

    with pytest.raises(LocalModelConfigurationError) as raised:
        load_local_rewriter(tmp_path, download_if_missing=False)

    message = str(raised.value)
    assert "Xenova/opus-mt-zh-en" in message
    assert "39d480d52a9ea3065a1f117adfe4dbc55de10e6f" in message
    assert "onnx/encoder_model_quantized.onnx" in message
    assert "onnx/decoder_model_merged_quantized.onnx" in message
    assert "--download-model" in message


def test_local_backend_cli_does_not_require_api_credentials(
    tmp_path: Path,
) -> None:
    from myagent.query_rewrite import PROJECT_ROOT

    environment = os.environ.copy()
    for name in (
        "PAPERHELPER_BASE_URL",
        "PAPERHELPER_API_KEY",
        "PAPERHELPER_MODEL",
    ):
        environment.pop(name, None)
    result = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            "-m",
            "myagent",
            "rewrite-batch",
            "--backend",
            "local-onnx",
            "--model-dir",
            str(tmp_path / "missing-model"),
            "--split",
            "dev",
            "--from-id",
            "DEV-001",
            "--to-id",
            "DEV-001",
        ],
        cwd=PROJECT_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )

    assert result.returncode == 2
    assert "本地 P2 改写模型未就绪" in result.stderr
    assert "--download-model" in result.stderr
    assert "PAPERHELPER_BASE_URL" not in result.stderr


def test_local_prompt_contract_and_native_output_are_recorded(
    tmp_path: Path,
) -> None:
    from myagent.query_rewrite import run_rewrite_batch

    questions_dir = tmp_path / "questions"
    write_question(
        questions_dir / "DEV-001.json",
        {
            "id": "DEV-001",
            "split": "dev",
            "question": "模型怎样判断相关性？",
            "facets": ["hidden-facet"],
        },
    )
    rewriter = LocalPromptStubRewriter()

    summary = run_rewrite_batch(
        questions_dir=questions_dir,
        split="dev",
        output_dir=tmp_path / "runs",
        rewriter=rewriter,
    )

    assert summary["prompt_version"] == "p2-local-visible-v1"
    assert summary["prompt_sha256"] == "template-sha"
    snapshot = json.loads(
        (
            Path(summary["run_dir"]) / "questions" / "DEV-001.json"
        ).read_text(encoding="utf-8")
    )
    assert snapshot["prompt_version"] == "p2-local-visible-v1"
    assert snapshot["prompt_sha256"] == "template-sha"
    assert snapshot["raw_output"] == (
        '{"query":"How does the model judge relevance?"}'
    )
    assert snapshot["native_output"] == (
        "How does the model judge relevance?"
    )
    assert snapshot["output_adapter"] == "json-envelope-v1"
    assert snapshot["translation_source"] == "模型怎样判断相关性？"
    visible_text = "\n".join(
        message["content"] for message in rewriter.calls[0]
    )
    assert "hidden-facet" not in visible_text


def test_real_opus_model_translates_a_visible_chinese_question() -> None:
    from myagent.query_rewrite import (
        PROJECT_ROOT,
        build_rewrite_messages,
        load_local_rewriter,
        parse_rewrite_output,
    )

    model_dir = PROJECT_ROOT / "models" / "opus-mt-zh-en"
    if not (
        model_dir / "onnx" / "encoder_model_quantized.onnx"
    ).is_file():
        pytest.skip("本机未准备 opus-mt-zh-en 权重")

    rewriter = load_local_rewriter(model_dir, threads=4)
    result = rewriter.complete(
        build_rewrite_messages(
            {
                "question": "它怎样判断自己生成得好不好？",
                "history": [],
            }
        )
    )

    assert result.ok is True
    assert result.native_output
    assert result.raw_output
    assert parse_rewrite_output(result.raw_output) == result.native_output
    assert "How" in result.native_output
    assert "generated" in result.native_output.lower()
    assert result.usage["available"] is True
    assert result.usage["input_tokens"] > 0
    assert result.usage["output_tokens"] > 0
    assert result.cost["available"] is False
    assert result.metadata["output_adapter"] == "json-envelope-v1"
    assert result.metadata["translation_source"] == (
        "它怎样判断自己生成得好不好？"
    )
    assert rewriter.identity["provider"] == "local_onnx_seq2seq"
    assert rewriter.identity["revision"] == (
        "39d480d52a9ea3065a1f117adfe4dbc55de10e6f"
    )
    for rel, file_info in rewriter.identity["files"].items():
        path = model_dir / rel
        assert path.stat().st_size == file_info["size"]
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest()
            == file_info["sha256"]
        )
