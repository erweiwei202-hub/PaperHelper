import json
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Iterator

import pytest


@contextmanager
def stub_openai_server(
    responder: Callable[[dict[str, Any], dict[str, str], str], tuple[int, bytes, float]],
) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    captured: list[dict[str, Any]] = []

    class QuietServer(ThreadingHTTPServer):
        daemon_threads = True

        def handle_error(
            self, request: Any, client_address: tuple[str, int]
        ) -> None:
            return

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            payload = json.loads(raw_body.decode("utf-8"))
            headers = {key: value for key, value in self.headers.items()}
            captured.append(
                {"path": self.path, "headers": headers, "body": payload}
            )
            status, response_body, delay = responder(payload, headers, self.path)
            if delay:
                time.sleep(delay)
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response_body)))
            self.end_headers()
            try:
                self.wfile.write(response_body)
            except OSError:
                pass

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = QuietServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", captured
    finally:
        server.shutdown()
        server.server_close()


def openai_response(
    content: str,
    *,
    model: str = "stub-model",
    usage: dict[str, Any] | None = None,
) -> bytes:
    payload: dict[str, Any] = {
        "id": "chatcmpl-stub",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
            }
        ],
    }
    if usage is not None:
        payload["usage"] = usage
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def test_model_config_reads_environment_and_hides_api_key() -> None:
    from myagent.client import DEFAULT_MODEL, load_model_config

    config = load_model_config(
        {
            "PAPERHELPER_BASE_URL": "http://127.0.0.1:9000/v1/",
            "PAPERHELPER_API_KEY": "sk-secret-value",
        }
    )

    assert config.base_url == "http://127.0.0.1:9000/v1"
    assert config.model == DEFAULT_MODEL == "deepseek-v4.1-flash-1214"
    assert config.endpoint == "http://127.0.0.1:9000/v1/chat/completions"
    assert "sk-secret-value" not in repr(config)
    assert "sk-secret-value" not in str(config)


def test_missing_model_config_names_required_environment_variables() -> None:
    from myagent.client import ModelConfigurationError, load_model_config

    with pytest.raises(ModelConfigurationError) as error:
        load_model_config({})

    message = str(error.value)
    assert "PAPERHELPER_BASE_URL" in message
    assert "PAPERHELPER_API_KEY" in message


def test_client_sends_chat_completion_and_records_usage_without_secrets() -> None:
    from myagent.client import ModelConfig, OpenAICompatibleClient

    def responder(
        payload: dict[str, Any], headers: dict[str, str], path: str
    ) -> tuple[int, bytes, float]:
        content = json.dumps(
            {"answer": "按需检索", "claims": [], "insufficient_evidence": False},
            ensure_ascii=False,
        )
        return (
            200,
            openai_response(
                content,
                model="stub-model-1",
                usage={
                    "prompt_tokens": 12,
                    "completion_tokens": 7,
                    "total_tokens": 19,
                },
            ),
            0.0,
        )

    with stub_openai_server(responder) as (base_url, captured):
        client = OpenAICompatibleClient(
            ModelConfig(
                base_url=base_url,
                api_key="sk-secret-value",
                model="test-model",
                timeout_seconds=2.0,
            )
        )
        result = client.complete_json(
            [{"role": "user", "content": "你好"}], stage="NLU"
        )

    assert result.ok is True
    assert result.stage == "NLU"
    assert result.content == {
        "answer": "按需检索",
        "claims": [],
        "insufficient_evidence": False,
    }
    assert result.model == "stub-model-1"
    assert result.usage == {
        "available": True,
        "input_tokens": 12,
        "output_tokens": 7,
        "total_tokens": 19,
    }
    assert result.elapsed_ms >= 0
    assert captured[0]["path"] == "/v1/chat/completions"
    assert captured[0]["headers"]["Authorization"] == "Bearer sk-secret-value"
    assert captured[0]["body"]["model"] == "test-model"
    assert captured[0]["body"]["messages"] == [
        {"role": "user", "content": "你好"}
    ]
    assert captured[0]["body"]["response_format"] == {
        "type": "json_object"
    }
    assert captured[0]["body"]["enable_thinking"] is False
    serialized = json.dumps(result.to_trace(), ensure_ascii=False)
    assert "sk-secret-value" not in serialized
    assert "Authorization" not in serialized


def test_client_marks_missing_usage_unknown_and_parses_fenced_json() -> None:
    from myagent.client import ModelConfig, OpenAICompatibleClient

    def responder(
        payload: dict[str, Any], headers: dict[str, str], path: str
    ) -> tuple[int, bytes, float]:
        content = '```json\n{"answer": "证据不足", "claims": [], "insufficient_evidence": true}\n```'
        return 200, openai_response(content, usage=None), 0.0

    with stub_openai_server(responder) as (base_url, _):
        client = OpenAICompatibleClient(
            ModelConfig(
                base_url=base_url,
                api_key="sk-secret-value",
                model="test-model",
            )
        )
        result = client.complete_json(
            [{"role": "user", "content": "测试"}], stage="Generate"
        )

    assert result.ok is True
    assert result.content == {
        "answer": "证据不足",
        "claims": [],
        "insufficient_evidence": True,
    }
    assert result.usage == {
        "available": False,
        "input_tokens": None,
        "output_tokens": None,
        "total_tokens": None,
    }


def test_client_reports_http_error_and_redacts_echoed_credentials() -> None:
    from myagent.client import ModelConfig, OpenAICompatibleClient

    def responder(
        payload: dict[str, Any], headers: dict[str, str], path: str
    ) -> tuple[int, bytes, float]:
        body = json.dumps(
            {
                "error": "bad credential sk-secret-value",
                "authorization": headers.get("Authorization", ""),
            },
            ensure_ascii=False,
        ).encode("utf-8")
        return 500, body, 0.0

    with stub_openai_server(responder) as (base_url, _):
        client = OpenAICompatibleClient(
            ModelConfig(
                base_url=base_url,
                api_key="sk-secret-value",
                model="test-model",
            )
        )
        result = client.complete_json(
            [{"role": "user", "content": "测试"}], stage="Generate"
        )

    assert result.ok is False
    assert result.error_kind == "http_error"
    assert result.status_code == 500
    assert "HTTP 500" in (result.error or "")
    assert "Generate" in (result.error or "")
    serialized = json.dumps(result.to_trace(), ensure_ascii=False)
    assert "sk-secret-value" not in serialized
    assert "Bearer " not in serialized
    assert "Authorization" not in serialized


def test_client_reports_timeout_at_the_requested_stage() -> None:
    from myagent.client import ModelConfig, OpenAICompatibleClient

    def responder(
        payload: dict[str, Any], headers: dict[str, str], path: str
    ) -> tuple[int, bytes, float]:
        return 200, openai_response('{"answer": "late"}'), 0.5

    with stub_openai_server(responder) as (base_url, _):
        client = OpenAICompatibleClient(
            ModelConfig(
                base_url=base_url,
                api_key="sk-secret-value",
                model="test-model",
                timeout_seconds=0.1,
            )
        )
        result = client.complete_json(
            [{"role": "user", "content": "测试"}], stage="NLU"
        )

    assert result.ok is False
    assert result.error_kind == "timeout"
    assert "超时" in (result.error or "")
    assert "NLU" in (result.error or "")
    assert result.elapsed_ms >= 0


def test_client_reports_malformed_model_content_as_format_error() -> None:
    from myagent.client import ModelConfig, OpenAICompatibleClient

    def responder(
        payload: dict[str, Any], headers: dict[str, str], path: str
    ) -> tuple[int, bytes, float]:
        return 200, openai_response("{not-json"), 0.0

    with stub_openai_server(responder) as (base_url, _):
        client = OpenAICompatibleClient(
            ModelConfig(
                base_url=base_url,
                api_key="sk-secret-value",
                model="test-model",
            )
        )
        result = client.complete_json(
            [{"role": "user", "content": "测试"}], stage="Generate"
        )

    assert result.ok is False
    assert result.error_kind == "response_format"
    assert "响应格式异常" in (result.error or "")
    assert "Generate" in (result.error or "")
    assert result.usage["available"] is False


def test_client_redacts_unknown_auth_schemes_distinct_from_configured_key() -> None:
    import base64
    from myagent.client import ModelConfig, OpenAICompatibleClient

    configured_key = "sk-env-configured-111"
    unknown_bearer = "sk-unknown-bearer-222"
    unknown_basic = base64.b64encode(b"user:unknown-pass-333").decode("ascii")

    def responder(
        payload: dict[str, Any], headers: dict[str, str], path: str
    ) -> tuple[int, bytes, float]:
        body = json.dumps(
            {
                "error": (
                    f"rejected Authorization: Bearer {unknown_bearer} "
                    f"/ {configured_key}"
                ),
                "authorization": f"Authorization: Bearer {unknown_bearer}",
                "proxy": f"Proxy-Authorization: Basic {unknown_basic}",
                "basic": f"Basic {unknown_basic}",
                "api_key": "unknown-scoped-key-444",
            },
            ensure_ascii=False,
        ).encode("utf-8")
        return 401, body, 0.0

    with stub_openai_server(responder) as (base_url, _):
        client = OpenAICompatibleClient(
            ModelConfig(
                base_url=base_url,
                api_key=configured_key,
                model="test-model",
            )
        )
        result = client.complete_json(
            [{"role": "user", "content": "测试"}], stage="Generate"
        )

    assert result.ok is False
    serialized = json.dumps(result.to_trace(), ensure_ascii=False)
    for forbidden in (
        configured_key,
        unknown_bearer,
        unknown_basic,
        "Authorization",
        "Proxy-Authorization",
        "Basic ",
        "Bearer ",
        "unknown-scoped-key-444",
    ):
        assert forbidden not in serialized


def _capture_server(responder):
    captured: list[dict[str, Any]] = []

    class QuietServer(ThreadingHTTPServer):
        daemon_threads = True

        def handle_error(
            self, request: Any, client_address: tuple[str, int]
        ) -> None:
            return

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self._handle()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            self._handle(raw_body)

        def _handle(self, raw_body: bytes = b"") -> None:
            captured.append(
                {
                    "path": self.path,
                    "headers": {
                        key: value for key, value in self.headers.items()
                    },
                    "body": raw_body,
                }
            )
            status, response_body, extra_headers = responder(self.path)
            self.send_response(status)
            for name, value in extra_headers.items():
                self.send_header(name, value)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response_body)))
            self.end_headers()
            self.wfile.write(response_body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = QuietServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, captured


@pytest.mark.parametrize("target_kind", ["port", "host", "scheme"])
def test_client_rejects_cross_origin_redirect_without_forwarding_authorization(
    target_kind: str,
) -> None:
    from myagent.client import ModelConfig, OpenAICompatibleClient

    secret = "sk-redirect-secret-555"
    target_server, target_captured = _capture_server(
        lambda path: (
            200,
            openai_response('{"answer": "不应到达"}'),
            {},
        )
    )
    try:
        target_port = target_server.server_port
        if target_kind == "port":
            target_url = f"http://127.0.0.1:{target_port}/v1/chat/completions"
        elif target_kind == "host":
            target_url = f"http://localhost:{target_port}/v1/chat/completions"
        else:
            target_url = f"https://127.0.0.1:{target_port}/v1/chat/completions"

        redirect_server, redirect_captured = _capture_server(
            lambda path: (302, b"", {"Location": target_url})
        )
        try:
            base_url = (
                f"http://127.0.0.1:{redirect_server.server_port}/v1"
            )
            client = OpenAICompatibleClient(
                ModelConfig(
                    base_url=base_url,
                    api_key=secret,
                    model="test-model",
                    timeout_seconds=2.0,
                )
            )
            result = client.complete_json(
                [{"role": "user", "content": "测试"}], stage="NLU"
            )
        finally:
            redirect_server.shutdown()
            redirect_server.server_close()
    finally:
        target_server.shutdown()
        target_server.server_close()

    assert result.ok is False
    assert result.error_kind == "http_redirect"
    assert "重定向" in (result.error or "")
    assert target_captured == []
    assert redirect_captured
    assert redirect_captured[0]["headers"]["Authorization"] == (
        f"Bearer {secret}"
    )
    assert secret not in json.dumps(result.to_trace(), ensure_ascii=False)


def test_client_follows_same_origin_redirect() -> None:
    from myagent.client import ModelConfig, OpenAICompatibleClient

    def responder(path: str) -> tuple[int, bytes, dict[str, str]]:
        if path == "/v1/chat/completions":
            return 302, b"", {"Location": "/v1/redirected/chat/completions"}
        return (
            200,
            openai_response('{"answer": "同源重定向成功"}'),
            {},
        )

    server, captured = _capture_server(responder)
    try:
        client = OpenAICompatibleClient(
            ModelConfig(
                base_url=f"http://127.0.0.1:{server.server_port}/v1",
                api_key="sk-same-origin-secret",
                model="test-model",
                timeout_seconds=2.0,
            )
        )
        result = client.complete_json(
            [{"role": "user", "content": "测试"}], stage="NLU"
        )
    finally:
        server.shutdown()
        server.server_close()

    assert result.ok is True
    assert result.content == {"answer": "同源重定向成功"}
    assert [item["path"] for item in captured] == [
        "/v1/chat/completions",
        "/v1/redirected/chat/completions",
    ]


def test_openai_client_uses_standard_tool_call_messages() -> None:
    from myagent.agent.runner import run_agent_turn
    from myagent.llm.client import ModelConfig, OpenAICompatibleClient

    class Retriever:
        def search_papers(self, query: str, *, top_k: int = 5):
            return {"hits": []}

    responses = [
        {
            "action": "tool",
            "tool_calls": [
                {
                    "id": "s1",
                    "name": "search_papers",
                    "arguments": {"query": "Self-RAG"},
                }
            ],
        },
        {
            "action": "clarify",
            "answer": "需要补充条件。",
            "claims": [],
            "gaps": [],
        },
    ]

    def responder(payload, headers, path):
        for message in payload["messages"]:
            for call in message.get("tool_calls", []):
                if (
                    call.get("type") != "function"
                    or not isinstance(call.get("function"), dict)
                    or not isinstance(call["function"].get("arguments"), str)
                ):
                    return 400, json.dumps({"error": "invalid tool_calls"}).encode(), 0
        return 200, openai_response(json.dumps(responses[len(captured) - 1])), 0

    with stub_openai_server(responder) as (base_url, captured):
        client = OpenAICompatibleClient(
            ModelConfig(
                base_url=base_url,
                api_key="local-stub-key",
                model="local-stub",
                timeout_seconds=2,
            )
        )
        result = run_agent_turn(
            "Self-RAG 如何检索？",
            model=client,
            retriever=Retriever(),
        )

    assert result["status"] == "ok"
    assert len(captured) == 2
    call = captured[1]["body"]["messages"][-2]["tool_calls"][0]
    assert call["id"] == "s1"
    assert call["type"] == "function"
    assert call["function"]["name"] == "search_papers"
    assert json.loads(call["function"]["arguments"]) == {"query": "Self-RAG"}
