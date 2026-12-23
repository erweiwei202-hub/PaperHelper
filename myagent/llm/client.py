"""OpenAI 兼容聊天补全客户端：配置、结构化 JSON、用量与脱敏。"""

from __future__ import annotations

import json
import os
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from myagent.common.safety import API_KEY_ENV, sanitize_sensitive_text


BASE_URL_ENV = "PAPERHELPER_BASE_URL"
MODEL_ENV = "PAPERHELPER_MODEL"
TIMEOUT_ENV = "PAPERHELPER_TIMEOUT_SECONDS"
DEFAULT_MODEL = "deepseek-v4.1-flash-1214"
DEFAULT_TIMEOUT_SECONDS = 30.0


class ModelConfigurationError(ValueError):
    """模型环境变量缺失或非法。"""

    def __init__(self, variables: Sequence[str], detail: str = "") -> None:
        self.variables = tuple(variables)
        names = "、".join(self.variables)
        message = f"缺少或无效的模型配置：{names}。"
        if detail:
            message += detail
        message += (
            f" 请设置 {BASE_URL_ENV}、{API_KEY_ENV}；"
            f"{MODEL_ENV} 可选，默认 {DEFAULT_MODEL}。"
        )
        super().__init__(message)


@dataclass(frozen=True)
class ModelConfig:
    base_url: str
    api_key: str = field(repr=False)
    model: str = DEFAULT_MODEL
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        normalized_url = self.base_url.strip().rstrip("/")
        if not normalized_url:
            raise ModelConfigurationError([BASE_URL_ENV])
        parsed = urllib.parse.urlparse(normalized_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ModelConfigurationError(
                [BASE_URL_ENV], f"{BASE_URL_ENV} 必须是 http/https URL。"
            )
        if parsed.username or parsed.password:
            raise ModelConfigurationError(
                [BASE_URL_ENV],
                f"{BASE_URL_ENV} 不能包含用户名或密码，请使用 {API_KEY_ENV}。",
            )
        if not self.api_key.strip():
            raise ModelConfigurationError([API_KEY_ENV])
        if not self.model.strip():
            raise ValueError("模型名称不能为空")
        if self.timeout_seconds <= 0:
            raise ValueError("模型请求超时时间必须大于 0")
        object.__setattr__(self, "base_url", normalized_url)
        object.__setattr__(self, "api_key", self.api_key.strip())
        object.__setattr__(self, "model", self.model.strip())

    @property
    def endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"


def _parse_timeout(raw: str | None) -> float:
    if raw is None or not raw.strip():
        return DEFAULT_TIMEOUT_SECONDS
    try:
        value = float(raw)
    except ValueError as error:
        raise ModelConfigurationError(
            [TIMEOUT_ENV], f"{TIMEOUT_ENV} 必须是大于 0 的数字。"
        ) from error
    if value <= 0:
        raise ModelConfigurationError(
            [TIMEOUT_ENV], f"{TIMEOUT_ENV} 必须是大于 0 的数字。"
        )
    return value


def load_model_config(
    environ: Mapping[str, str] | None = None,
) -> ModelConfig:
    """从环境变量读取模型配置；不把密钥写入异常或记录。"""
    source = os.environ if environ is None else environ
    missing = [
        name
        for name in (BASE_URL_ENV, API_KEY_ENV)
        if not str(source.get(name, "")).strip()
    ]
    if missing:
        raise ModelConfigurationError(missing)
    model = str(source.get(MODEL_ENV, "")).strip() or DEFAULT_MODEL
    timeout = _parse_timeout(source.get(TIMEOUT_ENV))
    return ModelConfig(
        base_url=str(source[BASE_URL_ENV]),
        api_key=str(source[API_KEY_ENV]),
        model=model,
        timeout_seconds=timeout,
    )


def unknown_usage() -> dict[str, Any]:
    return {
        "available": False,
        "input_tokens": None,
        "output_tokens": None,
        "total_tokens": None,
    }


def _token_value(usage: Mapping[str, Any], keys: Sequence[str]) -> int | None:
    for key in keys:
        value = usage.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, int) and value >= 0:
            return value
    return None


def _normalize_usage(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        return unknown_usage()
    input_tokens = _token_value(raw, ("prompt_tokens", "input_tokens"))
    output_tokens = _token_value(raw, ("completion_tokens", "output_tokens"))
    total_tokens = _token_value(raw, ("total_tokens",))
    available = any(
        value is not None
        for value in (input_tokens, output_tokens, total_tokens)
    )
    return {
        "available": available,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }


def _chat_completion_messages(
    messages: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """把 Harness 内部消息转换为 Chat Completions 服务协议。"""
    rendered: list[dict[str, Any]] = []
    for message in messages:
        item = dict(message)
        raw_calls = item.get("tool_calls")
        if item.get("role") == "assistant" and isinstance(raw_calls, list):
            calls: list[dict[str, Any]] = []
            for raw_call in raw_calls:
                if not isinstance(raw_call, Mapping):
                    raise ValueError("assistant.tool_calls 的每项必须是对象")
                if raw_call.get("type") == "function" and isinstance(
                    raw_call.get("function"), Mapping
                ):
                    calls.append(dict(raw_call))
                    continue
                name = raw_call.get("name")
                if not isinstance(name, str) or not name.strip():
                    raise ValueError("工具调用缺少 function.name")
                arguments = raw_call.get("arguments", {})
                if not isinstance(arguments, str):
                    arguments = json.dumps(
                        arguments,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                calls.append(
                    {
                        "id": str(raw_call.get("id", "")),
                        "type": "function",
                        "function": {"name": name, "arguments": arguments},
                    }
                )
            item["tool_calls"] = calls
        rendered.append(item)
    return rendered


@dataclass(frozen=True)
class ModelResult:
    stage: str
    ok: bool
    content: dict[str, Any] | None
    model: str
    usage: dict[str, Any]
    elapsed_ms: float
    status_code: int | None = None
    error_kind: str | None = None
    error: str | None = None

    def to_trace(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "model": self.model,
            "usage": dict(self.usage),
            "elapsed_ms": self.elapsed_ms,
            "status": "ok" if self.ok else "error",
            "status_code": self.status_code,
            "error_kind": self.error_kind,
            "error": self.error,
        }


def _parse_json_object(content: str) -> dict[str, Any]:
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    candidates = [text]
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace >= 0 and last_brace > first_brace:
        candidates.append(text[first_brace : last_brace + 1])
    last_error: json.JSONDecodeError | None = None
    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError as error:
            last_error = error
            continue
        if not isinstance(payload, dict):
            raise ValueError("模型返回的 JSON 必须是对象")
        return payload
    raise ValueError(
        f"模型返回内容不是合法 JSON 对象：{last_error.msg if last_error else '空内容'}"
    )


class _CrossOriginRedirectError(RuntimeError):
    """检测到跨源重定向，拒绝继续发送凭据。"""


def _url_origin(url: str) -> tuple[str, str, int] | None:
    try:
        parsed = urllib.parse.urlsplit(url)
        scheme = parsed.scheme.lower()
        if scheme not in {"http", "https"} or not parsed.hostname:
            return None
        if parsed.username or parsed.password:
            return None
        port = parsed.port
    except ValueError:
        return None
    if port is None:
        port = 443 if scheme == "https" else 80
    return (scheme, parsed.hostname.lower().rstrip("."), port)


class _SameOriginRedirectHandler(urllib.request.HTTPRedirectHandler):
    """只允许同源重定向，拒绝跨 scheme、host、port 的重定向。"""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        old_origin = _url_origin(req.full_url)
        new_origin = _url_origin(newurl)
        if (
            old_origin is None
            or new_origin is None
            or old_origin != new_origin
        ):
            raise _CrossOriginRedirectError(
                f"跨源目标 {new_origin or newurl} 与原目标 "
                f"{old_origin or req.full_url} 不一致"
            )
        new_request = super().redirect_request(
            req, fp, code, msg, headers, newurl
        )
        return new_request


class OpenAICompatibleClient:
    """标准库实现的 OpenAI 兼容 chat/completions 客户端。"""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self._opener = urllib.request.build_opener(
            _SameOriginRedirectHandler()
        )

    def _result(
        self,
        *,
        stage: str,
        start: float,
        ok: bool,
        content: dict[str, Any] | None = None,
        model: str | None = None,
        usage: dict[str, Any] | None = None,
        status_code: int | None = None,
        error_kind: str | None = None,
        error: str | None = None,
    ) -> ModelResult:
        elapsed_ms = round((time.monotonic() - start) * 1000, 3)
        return ModelResult(
            stage=stage,
            ok=ok,
            content=content,
            model=model or self.config.model,
            usage=usage or unknown_usage(),
            elapsed_ms=max(0.0, elapsed_ms),
            status_code=status_code,
            error_kind=error_kind,
            error=(
                sanitize_sensitive_text(error, [self.config.api_key])
                if error is not None
                else None
            ),
        )

    def complete_json(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        stage: str,
        timeout_seconds: float | None = None,
        max_tokens: int | None = None,
    ) -> ModelResult:
        """发送一次聊天补全请求，并把内容解析为 JSON 对象。"""
        start = time.monotonic()
        if (
            max_tokens is not None
            and (
                isinstance(max_tokens, bool)
                or not isinstance(max_tokens, int)
                or max_tokens < 1
            )
        ):
            raise ValueError("max_tokens 必须是正整数")
        payload = {
            "model": self.config.model,
            "messages": _chat_completion_messages(messages),
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "enable_thinking": False,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        request_timeout = self.config.timeout_seconds
        if timeout_seconds is not None:
            request_timeout = min(request_timeout, max(0.001, timeout_seconds))
        request = urllib.request.Request(
            self.config.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.api_key}",
            },
            method="POST",
        )
        try:
            with self._opener.open(
                request, timeout=request_timeout
            ) as response:
                status_code = int(getattr(response, "status", 200))
                raw_body = response.read()
        except _CrossOriginRedirectError as error:
            return self._result(
                stage=stage,
                start=start,
                ok=False,
                error_kind="http_redirect",
                error=f"模型服务重定向被拒绝（{stage}）：{error}",
            )
        except urllib.error.HTTPError as error:
            detail = ""
            try:
                detail = error.read(1200).decode("utf-8", errors="replace")
            except OSError:
                detail = ""
            detail = " ".join(detail.split())[:500]
            message = f"模型服务返回 HTTP {error.code}（{stage}）"
            if detail:
                message += f"：{detail}"
            return self._result(
                stage=stage,
                start=start,
                ok=False,
                status_code=error.code,
                error_kind="http_error",
                error=message,
            )
        except (TimeoutError, socket.timeout):
            return self._result(
                stage=stage,
                start=start,
                ok=False,
                error_kind="timeout",
                error=(
                    f"模型请求超时（{stage}，"
                    f"{self.config.timeout_seconds:g} 秒）"
                ),
            )
        except urllib.error.URLError as error:
            reason = error.reason
            if isinstance(reason, (TimeoutError, socket.timeout)):
                return self._result(
                    stage=stage,
                    start=start,
                    ok=False,
                    error_kind="timeout",
                    error=(
                        f"模型请求超时（{stage}，"
                        f"{self.config.timeout_seconds:g} 秒）"
                    ),
                )
            return self._result(
                stage=stage,
                start=start,
                ok=False,
                error_kind="connection_error",
                error=f"模型服务连接失败（{stage}）：{reason}",
            )
        except OSError as error:
            return self._result(
                stage=stage,
                start=start,
                ok=False,
                error_kind="connection_error",
                error=f"模型服务连接失败（{stage}）：{error}",
            )

        try:
            envelope = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            return self._result(
                stage=stage,
                start=start,
                ok=False,
                status_code=status_code,
                error_kind="response_format",
                error=f"模型响应格式异常（{stage}）：响应体不是合法 JSON（{error}）",
            )
        if not isinstance(envelope, dict):
            return self._result(
                stage=stage,
                start=start,
                ok=False,
                status_code=status_code,
                error_kind="response_format",
                error=f"模型响应格式异常（{stage}）：响应体必须是 JSON 对象",
            )
        choices = envelope.get("choices")
        if not isinstance(choices, list) or not choices:
            return self._result(
                stage=stage,
                start=start,
                ok=False,
                status_code=status_code,
                error_kind="response_format",
                error=f"模型响应格式异常（{stage}）：缺少 choices",
            )
        first_choice = choices[0]
        message = (
            first_choice.get("message")
            if isinstance(first_choice, dict)
            else None
        )
        content_text = (
            message.get("content") if isinstance(message, dict) else None
        )
        if isinstance(content_text, list):
            parts = [
                str(part.get("text"))
                for part in content_text
                if isinstance(part, dict)
                and isinstance(part.get("text"), str)
            ]
            if parts:
                content_text = "".join(parts)
        if not isinstance(content_text, str):
            return self._result(
                stage=stage,
                start=start,
                ok=False,
                status_code=status_code,
                error_kind="response_format",
                error=(
                    f"模型响应格式异常（{stage}）："
                    "缺少 choices[0].message.content"
                ),
            )
        try:
            content = _parse_json_object(content_text)
        except ValueError as error:
            return self._result(
                stage=stage,
                start=start,
                ok=False,
                status_code=status_code,
                error_kind="response_format",
                error=f"模型响应格式异常（{stage}）：{error}",
            )
        model = envelope.get("model")
        if not isinstance(model, str) or not model.strip():
            model = self.config.model
        return self._result(
            stage=stage,
            start=start,
            ok=True,
            content=content,
            model=model,
            usage=_normalize_usage(envelope.get("usage")),
            status_code=status_code,
        )
