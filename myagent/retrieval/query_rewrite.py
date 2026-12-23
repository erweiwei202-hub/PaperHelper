"""P2 查询改写快照：严格隔离输入、复用结果并保存失败尝试。"""

from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from myagent.corpus import PROJECT_ROOT


SCHEMA_VERSION = 1
RUNNER_VERSION = "query-rewrite-batch-v1"
PROMPT_VERSION = "p2-zh-en-v1"
PROTOCOL = "P2"
DEFAULT_QUESTIONS_DIR = PROJECT_ROOT / "data" / "retrieval"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "runs" / "retrieval" / "rewrites"
DEFAULT_LOCAL_MODEL_DIR = PROJECT_ROOT / "models" / "opus-mt-zh-en"
BASE_URL_ENV = "PAPERHELPER_BASE_URL"
API_KEY_ENV = "PAPERHELPER_API_KEY"
MODEL_ENV = "PAPERHELPER_MODEL"
MODEL_REVISION_ENV = "PAPERHELPER_MODEL_REVISION"
TIMEOUT_ENV = "PAPERHELPER_TIMEOUT_SECONDS"
INPUT_PRICE_ENV = "PAPERHELPER_INPUT_USD_PER_MILLION"
OUTPUT_PRICE_ENV = "PAPERHELPER_OUTPUT_USD_PER_MILLION"
DEFAULT_MODEL = "deepseek-v4.1-flash-1214"
DEFAULT_TIMEOUT_SECONDS = 30.0
OPUS_MODEL_ID = "Xenova/opus-mt-zh-en"
OPUS_MODEL_REVISION = "39d480d52a9ea3065a1f117adfe4dbc55de10e6f"
OPUS_MODEL_URL = (
    f"https://huggingface.co/{OPUS_MODEL_ID}/resolve/"
    f"{OPUS_MODEL_REVISION}/"
)
OPUS_MODEL_FILES = {
    "config.json": (
        1389,
        "293d318fce41dbf04114eac45037bb88a32d7c4ee21011a75e24a8b98ca45ad1",
    ),
    "generation_config.json": (
        293,
        "8dc29fef0fe82109f94ef3c2e6ea6bded3215d357b226c34cf7b4630726766c9",
    ),
    "quantize_config.json": (
        3124,
        "c4778282349f504c7075f51468ca181d88580fbdc149ed9fcb921db61be4a2eb",
    ),
    "special_tokens_map.json": (
        74,
        "5e4d1f5e759d74cb1c2fe1d165cfc62b5237aa904de759380cd6f43042eec723",
    ),
    "tokenizer.json": (
        6381339,
        "b306d0301cf280bfd647d7067b5ade2a97b987e6d678df110703c002433643ff",
    ),
    "tokenizer_config.json": (
        282,
        "08849acc0a539c4749d8665e9d6217735503a97871ccebeea8a762d5fba1acf7",
    ),
    "vocab.json": (
        1747906,
        "08a119a1defd522fa047cb5e3bfe3e89633e96caa38ced0dc9cee7ef1021a011",
    ),
    "source.spm": (
        804677,
        "e27a3a1b539f4959ec72ea60e453f49156289f95d4e6000b29332efc45616203",
    ),
    "target.spm": (
        806530,
        "6a881f4717cd7265f53fea54fd3dc689c767c05338fac7a4590f3088cb2d7855",
    ),
    "onnx/encoder_model_quantized.onnx": (
        52899742,
        "84d5e171b626bc8b6b220d022ac58696e9528c25deeacca62b5cbf4364547a99",
    ),
    "onnx/decoder_model_merged_quantized.onnx": (
        60212804,
        "c6b7f04ff1ba0fbd1bf6852599b4c0cad6fe512d57cd887f44ef36cf705424cb",
    ),
}
LOCAL_PROMPT_VERSION = "p2-local-visible-v1"
LOCAL_INPUT_RENDERING = "history-then-question-newline-v1"
LOCAL_OUTPUT_ADAPTER = "json-envelope-v1"
SYSTEM_PROMPT = (
    "你是论文检索查询改写器。将用户的中文问题改写成一条英文检索查询。"
    "只使用用户问题和明确给出的必要历史。"
    "保留实体、缩写、数字、单位、条件、比较和限制。"
    "不要回答问题，不要加入用户可见输入中没有出现的论文名、术语、关键词或限制。"
    '只输出 JSON 对象：{"query":"..."}。'
)
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_QUESTION_ID_RE = re.compile(r"^(?P<prefix>[A-Za-z]+)-(?P<number>\d+)$")
_QUESTION_FILE_RE = re.compile(r"^[A-Za-z]+-\d+\.json$")
_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9])\d[\d,]*(?:\.\d+)?%?(?![A-Za-z0-9])"
)
_ASCII_ENTITY_RE = re.compile(
    r"(?<![A-Za-z0-9])[A-Za-z][A-Za-z0-9]*(?:[._-][A-Za-z0-9]+)*(?![A-Za-z0-9])"
)
_SOURCE_PRONOUN_RE = re.compile(
    r"它们|它|其|这个|该|上述|前者|后者|这种|这项"
)
_TARGET_PRONOUN_RE = re.compile(
    r"\b(?:it|they|them|this|that|these|those|former|latter|such)\b",
    re.IGNORECASE,
)
_SOURCE_CONSTRAINT_RE = re.compile(
    r"最多|至少|不超过|不少于|大于|小于|仅|只|除|除外|非|"
    r"不能|不可|不得|上限|下限|阈值|预算|限制"
)
_TARGET_CONSTRAINT_RE = re.compile(
    r"\b(?:at most|at least|no more than|not more than|"
    r"no less than|not less than|more than|less than|only|except|"
    r"excluding|without|not|never|cannot|can't|maximum|minimum|"
    r"limit|limited|budget|threshold|upper bound|lower bound)\b",
    re.IGNORECASE,
)


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    ).encode("utf-8")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _read_json_object(path: Path, description: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{description}不是合法 JSON：{path}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{description}必须是 JSON 对象：{path}")
    return payload


@dataclass(frozen=True)
class RewriteModelResult:
    """一次模型调用结果；失败结果也可保留原始输出与诊断。"""

    ok: bool
    raw_output: str | None
    model: str
    usage: dict[str, Any]
    elapsed_ms: float
    cost: dict[str, Any]
    status_code: int | None = None
    error_kind: str | None = None
    error: str | None = None
    native_output: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class ModelConfigurationError(ValueError):
    """模型环境变量缺失或格式错误。"""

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
    revision: str = "unspecified"

    def __post_init__(self) -> None:
        normalized_url = self.base_url.strip().rstrip("/")
        parsed = urllib.parse.urlparse(normalized_url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.netloc
            or parsed.username
            or parsed.password
        ):
            raise ModelConfigurationError(
                [BASE_URL_ENV],
                f"{BASE_URL_ENV} 必须是不含用户名密码的 http/https URL。",
            )
        if not self.api_key.strip():
            raise ModelConfigurationError([API_KEY_ENV])
        if not self.model.strip():
            raise ModelConfigurationError([MODEL_ENV])
        if self.timeout_seconds <= 0:
            raise ModelConfigurationError(
                [TIMEOUT_ENV], "超时秒数必须大于 0。"
            )
        if not self.revision.strip():
            raise ModelConfigurationError([MODEL_REVISION_ENV])
        object.__setattr__(self, "base_url", normalized_url)
        object.__setattr__(self, "api_key", self.api_key.strip())
        object.__setattr__(self, "model", self.model.strip())
        object.__setattr__(self, "revision", self.revision.strip())

    @property
    def endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    @property
    def origin(self) -> str:
        parsed = urllib.parse.urlparse(self.base_url)
        return f"{parsed.scheme}://{parsed.netloc}"


def _parse_positive_float(value: str | None, variable: str) -> float | None:
    if value is None or not value.strip():
        return None
    try:
        number = float(value)
    except ValueError as error:
        raise ModelConfigurationError(
            [variable], f"{variable} 必须是大于 0 的数字。"
        ) from error
    if number <= 0:
        raise ModelConfigurationError(
            [variable], f"{variable} 必须是大于 0 的数字。"
        )
    return number


def load_model_config(
    environ: Mapping[str, str] | None = None,
) -> ModelConfig:
    """从环境变量读取模型配置；错误与快照不记录密钥。"""
    source = os.environ if environ is None else environ
    missing = [
        name
        for name in (BASE_URL_ENV, API_KEY_ENV)
        if not str(source.get(name, "")).strip()
    ]
    if missing:
        raise ModelConfigurationError(missing)
    timeout = _parse_positive_float(
        source.get(TIMEOUT_ENV), TIMEOUT_ENV
    )
    return ModelConfig(
        base_url=str(source[BASE_URL_ENV]),
        api_key=str(source[API_KEY_ENV]),
        model=str(source.get(MODEL_ENV, "")).strip() or DEFAULT_MODEL,
        timeout_seconds=timeout or DEFAULT_TIMEOUT_SECONDS,
        revision=(
            str(source.get(MODEL_REVISION_ENV, "")).strip()
            or "unspecified"
        ),
    )


def _unknown_usage() -> dict[str, Any]:
    return {
        "available": False,
        "input_tokens": None,
        "output_tokens": None,
        "total_tokens": None,
    }


def _usage_token(usage: Mapping[str, Any], names: Sequence[str]) -> int | None:
    for name in names:
        value = usage.get(name)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return None


def _normalize_usage(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        return _unknown_usage()
    input_tokens = _usage_token(raw, ("prompt_tokens", "input_tokens"))
    output_tokens = _usage_token(raw, ("completion_tokens", "output_tokens"))
    total_tokens = _usage_token(raw, ("total_tokens",))
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens
    return {
        "available": any(
            value is not None
            for value in (input_tokens, output_tokens, total_tokens)
        ),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }


def _cost_payload(
    usage: Mapping[str, Any],
    *,
    input_usd_per_million: float | None,
    output_usd_per_million: float | None,
) -> dict[str, Any]:
    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    if input_usd_per_million is None or output_usd_per_million is None:
        return {
            "available": False,
            "amount": None,
            "currency": "USD",
            "reason": (
                f"未同时配置 {INPUT_PRICE_ENV} 与 {OUTPUT_PRICE_ENV}"
            ),
        }
    if input_tokens is None or output_tokens is None:
        return {
            "available": False,
            "amount": None,
            "currency": "USD",
            "reason": "服务未返回完整输入与输出 token 用量",
        }
    amount = (
        input_tokens * input_usd_per_million
        + output_tokens * output_usd_per_million
    ) / 1_000_000
    return {
        "available": True,
        "amount": amount,
        "currency": "USD",
        "input_usd_per_million": input_usd_per_million,
        "output_usd_per_million": output_usd_per_million,
        "estimated_from_tokens": True,
    }


def _url_origin(url: str) -> tuple[str, str, int] | None:
    try:
        parsed = urllib.parse.urlsplit(url)
        port = parsed.port
    except ValueError:
        return None
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or not parsed.hostname:
        return None
    if parsed.username or parsed.password:
        return None
    if port is None:
        port = 443 if scheme == "https" else 80
    return scheme, parsed.hostname.lower().rstrip("."), port


class _CrossOriginRedirectError(RuntimeError):
    pass


class _SameOriginRedirectHandler(urllib.request.HTTPRedirectHandler):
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
            raise _CrossOriginRedirectError("拒绝跨源重定向")
        return super().redirect_request(
            req, fp, code, msg, headers, newurl
        )


def _sanitize_error(message: str, secret: str) -> str:
    return message.replace(secret, "[已脱敏]") if secret else message


class OpenAICompatibleRewriter:
    """通过 OpenAI 兼容 chat/completions 接口生成单条英文查询。"""

    def __init__(
        self,
        config: ModelConfig,
        *,
        temperature: float = 0.0,
        max_tokens: int = 128,
        input_usd_per_million: float | None = None,
        output_usd_per_million: float | None = None,
    ) -> None:
        if temperature < 0:
            raise ValueError("temperature 不能小于 0")
        if max_tokens < 1:
            raise ValueError("max_tokens 必须大于 0")
        if (
            input_usd_per_million is not None
            and input_usd_per_million <= 0
        ):
            raise ValueError("输入单价必须大于 0")
        if (
            output_usd_per_million is not None
            and output_usd_per_million <= 0
        ):
            raise ValueError("输出单价必须大于 0")
        self.config = config
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.input_usd_per_million = input_usd_per_million
        self.output_usd_per_million = output_usd_per_million
        self.identity = {
            "provider": "openai_compatible",
            "model": config.model,
            "revision": config.revision,
            "endpoint_origin": config.origin,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "input_format": "chat-messages-v1",
            "output_format": "json-object",
        }
        self._opener = urllib.request.build_opener(
            _SameOriginRedirectHandler()
        )

    def _failure(
        self,
        *,
        started: float,
        error_kind: str,
        error: str,
        status_code: int | None = None,
    ) -> RewriteModelResult:
        return RewriteModelResult(
            ok=False,
            raw_output=None,
            model=self.config.model,
            usage=_unknown_usage(),
            elapsed_ms=max(0.0, (time.monotonic() - started) * 1000),
            cost={
                "available": False,
                "amount": None,
                "currency": "USD",
                "reason": "模型调用失败",
            },
            status_code=status_code,
            error_kind=error_kind,
            error=_sanitize_error(error, self.config.api_key),
        )

    def complete(
        self, messages: Sequence[Mapping[str, str]]
    ) -> RewriteModelResult:
        started = time.monotonic()
        normalized_messages = []
        for message in messages:
            role = message.get("role")
            content = message.get("content")
            if role not in {"system", "user", "assistant"} or not isinstance(
                content, str
            ):
                raise ValueError("messages 必须包含合法 role 与字符串 content")
            normalized_messages.append({"role": role, "content": content})
        payload = {
            "model": self.config.model,
            "messages": normalized_messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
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
                request, timeout=self.config.timeout_seconds
            ) as response:
                status_code = int(getattr(response, "status", 200))
                raw_body = response.read()
        except _CrossOriginRedirectError as error:
            return self._failure(
                started=started,
                error_kind="http_redirect",
                error=f"模型服务重定向被拒绝：{error}",
            )
        except urllib.error.HTTPError as error:
            detail = ""
            try:
                detail = error.read(1200).decode("utf-8", errors="replace")
            except OSError:
                detail = ""
            detail = " ".join(detail.split())[:500]
            message = f"模型服务返回 HTTP {error.code}"
            if detail:
                message += f"：{detail}"
            return self._failure(
                started=started,
                error_kind="http_error",
                error=message,
                status_code=error.code,
            )
        except (TimeoutError, socket.timeout):
            return self._failure(
                started=started,
                error_kind="timeout",
                error=(
                    f"模型请求超时（{self.config.timeout_seconds:g} 秒）"
                ),
            )
        except urllib.error.URLError as error:
            reason = error.reason
            error_kind = (
                "timeout"
                if isinstance(reason, (TimeoutError, socket.timeout))
                else "connection_error"
            )
            return self._failure(
                started=started,
                error_kind=error_kind,
                error=f"模型服务连接失败：{reason}",
            )
        except OSError as error:
            return self._failure(
                started=started,
                error_kind="connection_error",
                error=f"模型服务连接失败：{error}",
            )

        try:
            envelope = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            return self._failure(
                started=started,
                error_kind="response_format",
                error=f"模型响应体不是合法 JSON：{error}",
                status_code=status_code,
            )
        if not isinstance(envelope, Mapping):
            return self._failure(
                started=started,
                error_kind="response_format",
                error="模型响应体必须是 JSON 对象",
                status_code=status_code,
            )
        choices = envelope.get("choices")
        if not isinstance(choices, list) or not choices:
            return self._failure(
                started=started,
                error_kind="response_format",
                error="模型响应缺少 choices",
                status_code=status_code,
            )
        first_choice = choices[0]
        message = (
            first_choice.get("message")
            if isinstance(first_choice, Mapping)
            else None
        )
        content = (
            message.get("content") if isinstance(message, Mapping) else None
        )
        if isinstance(content, list):
            parts = [
                part.get("text")
                for part in content
                if isinstance(part, Mapping)
                and isinstance(part.get("text"), str)
            ]
            content = "".join(parts)
        if not isinstance(content, str):
            return self._failure(
                started=started,
                error_kind="response_format",
                error="模型响应缺少 choices[0].message.content",
                status_code=status_code,
            )
        usage = _normalize_usage(envelope.get("usage"))
        served_model = envelope.get("model")
        model = (
            served_model.strip()
            if isinstance(served_model, str) and served_model.strip()
            else self.config.model
        )
        return RewriteModelResult(
            ok=True,
            raw_output=content,
            model=model,
            usage=usage,
            elapsed_ms=max(0.0, (time.monotonic() - started) * 1000),
            cost=_cost_payload(
                usage,
                input_usd_per_million=self.input_usd_per_million,
                output_usd_per_million=self.output_usd_per_million,
            ),
            status_code=status_code,
        )


def load_rewriter_from_env(
    environ: Mapping[str, str] | None = None,
) -> OpenAICompatibleRewriter:
    source = os.environ if environ is None else environ
    config = load_model_config(source)
    return OpenAICompatibleRewriter(
        config,
        input_usd_per_million=_parse_positive_float(
            source.get(INPUT_PRICE_ENV), INPUT_PRICE_ENV
        ),
        output_usd_per_million=_parse_positive_float(
            source.get(OUTPUT_PRICE_ENV), OUTPUT_PRICE_ENV
        ),
    )


class LocalModelConfigurationError(ValueError):
    """本地 ONNX 改写权重缺失、损坏或运行环境不满足要求。"""

    def __init__(
        self,
        model_dir: Path,
        detail: str,
        *,
        retry_download: bool = True,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.detail = detail
        message = (
            f"本地 P2 改写模型未就绪：{self.model_dir}。"
            f"固定模型 {OPUS_MODEL_ID}@{OPUS_MODEL_REVISION}；{detail}。"
        )
        if retry_download:
            message += (
                " 可在项目根目录重试："
                "python -X utf8 -m myagent rewrite-batch "
                "--backend local-onnx --download-model "
                f"--model-dir \"{self.model_dir}\""
            )
        super().__init__(message)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _opus_file_issues(model_dir: Path) -> list[str]:
    issues: list[str] = []
    for relative_path, (expected_size, expected_sha256) in (
        OPUS_MODEL_FILES.items()
    ):
        path = Path(model_dir) / relative_path
        if not path.is_file():
            issues.append(f"{relative_path} 缺失")
            continue
        if path.stat().st_size != expected_size:
            issues.append(
                f"{relative_path} 大小不符"
                f"（应为 {expected_size}，实际 {path.stat().st_size}）"
            )
            continue
        actual_sha256 = _file_sha256(path)
        if actual_sha256 != expected_sha256:
            issues.append(
                f"{relative_path} SHA-256 不符"
                f"（应为 {expected_sha256}，实际 {actual_sha256}）"
            )
    return issues


def ensure_opus_model_files(
    model_dir: Path = DEFAULT_LOCAL_MODEL_DIR,
    *,
    download_if_missing: bool = False,
    timeout_seconds: float = 120.0,
) -> dict[str, dict[str, Any]]:
    """校验固定修订权重；允许显式按清单下载并原子替换。"""
    model_dir = Path(model_dir)
    issues = _opus_file_issues(model_dir)
    if issues and not download_if_missing:
        raise LocalModelConfigurationError(
            model_dir,
            "；".join(issues),
        )
    if timeout_seconds <= 0:
        raise ValueError("下载超时秒数必须大于 0")
    if issues:
        model_dir.mkdir(parents=True, exist_ok=True)
        for relative_path, (expected_size, expected_sha256) in (
            OPUS_MODEL_FILES.items()
        ):
            destination = model_dir / relative_path
            if (
                destination.is_file()
                and destination.stat().st_size == expected_size
                and _file_sha256(destination) == expected_sha256
            ):
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(
                f".{destination.name}.part"
            )
            url = OPUS_MODEL_URL + urllib.parse.quote(
                relative_path, safe="/"
            )
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "paper-agent-local-rewrite/1"},
            )
            try:
                with urllib.request.urlopen(
                    request, timeout=timeout_seconds
                ) as response, temporary.open("wb") as handle:
                    while True:
                        block = response.read(1024 * 1024)
                        if not block:
                            break
                        handle.write(block)
                if temporary.stat().st_size != expected_size:
                    raise ValueError(
                        f"{relative_path} 下载大小不符"
                        f"（应为 {expected_size}，"
                        f"实际 {temporary.stat().st_size}）"
                    )
                actual_sha256 = _file_sha256(temporary)
                if actual_sha256 != expected_sha256:
                    raise ValueError(
                        f"{relative_path} 下载 SHA-256 不符"
                        f"（应为 {expected_sha256}，"
                        f"实际 {actual_sha256}）"
                    )
                os.replace(temporary, destination)
            except (
                OSError,
                urllib.error.URLError,
                TimeoutError,
                ValueError,
            ) as error:
                if temporary.exists():
                    temporary.unlink()
                raise LocalModelConfigurationError(
                    model_dir,
                    f"下载或校验 {relative_path} 失败：{error}",
                ) from error
        remaining_issues = _opus_file_issues(model_dir)
        if remaining_issues:
            raise LocalModelConfigurationError(
                model_dir, "；".join(remaining_issues)
            )
    return {
        relative_path: {
            "size": expected_size,
            "sha256": expected_sha256,
        }
        for relative_path, (expected_size, expected_sha256) in (
            OPUS_MODEL_FILES.items()
        )
    }


def render_local_translation_source(
    visible_input: Mapping[str, Any],
) -> str:
    """把白名单可见输入排成翻译器输入；不接触题目私有字段。"""
    question = visible_input.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("本地改写输入缺少 question")
    history = visible_input.get("history", [])
    if not isinstance(history, list):
        raise ValueError("本地改写输入 history 必须是列表")
    parts: list[str] = []
    for item in history[-8:]:
        if not isinstance(item, Mapping):
            raise ValueError("本地改写 history 项必须是对象")
        role = item.get("role")
        content = item.get("content")
        if role not in {"user", "assistant"}:
            raise ValueError("本地改写 history.role 只能是 user 或 assistant")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("本地改写 history.content 不能为空")
        parts.append(content.strip())
    parts.append(question.strip())
    return "\n".join(parts)


def _visible_input_from_messages(
    messages: Sequence[Mapping[str, str]],
) -> dict[str, Any]:
    user_contents = [
        message.get("content")
        for message in messages
        if message.get("role") == "user"
    ]
    if not user_contents or not isinstance(user_contents[-1], str):
        raise ValueError("本地改写消息缺少 user JSON 输入")
    try:
        payload = json.loads(user_contents[-1])
    except json.JSONDecodeError as error:
        raise ValueError("本地改写 user 消息不是合法 JSON") from error
    if not isinstance(payload, dict):
        raise ValueError("本地改写 user 消息必须是 JSON 对象")
    if set(payload) - {"question", "history"}:
        raise ValueError("本地改写 user 消息包含白名单外字段")
    visible_input = build_visible_input(payload)
    render_local_translation_source(visible_input)
    return visible_input


class LocalONNXRewriter:
    """固定修订的 Opus-MT 中文→英文 ONNX 贪心翻译改写器。"""

    def __init__(
        self,
        model_dir: Path = DEFAULT_LOCAL_MODEL_DIR,
        *,
        download_if_missing: bool = False,
        threads: int = 4,
        max_input_tokens: int = 256,
        max_new_tokens: int = 64,
    ) -> None:
        if threads < 1:
            raise ValueError("本地模型线程数必须大于 0")
        if max_input_tokens < 2:
            raise ValueError("本地模型输入 token 上限至少为 2")
        if max_new_tokens < 1:
            raise ValueError("本地模型输出 token 上限必须大于 0")
        self.model_dir = Path(model_dir).resolve()
        files = ensure_opus_model_files(
            self.model_dir,
            download_if_missing=download_if_missing,
        )
        try:
            import onnxruntime as ort
            import sentencepiece as spm
        except ImportError as error:
            raise LocalModelConfigurationError(
                self.model_dir,
                f"缺少本地推理依赖：{error}",
                retry_download=False,
            ) from error

        config_path = self.model_dir / "config.json"
        generation_path = self.model_dir / "generation_config.json"
        tokenizer_path = self.model_dir / "tokenizer.json"
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            generation = json.loads(
                generation_path.read_text(encoding="utf-8")
            )
            tokenizer_payload = json.loads(
                tokenizer_path.read_text(encoding="utf-8")
            )
            vocab_rows = tokenizer_payload["model"]["vocab"]
            self._vocab = {
                str(piece): index
                for index, (piece, _score) in enumerate(vocab_rows)
            }
            self._inverse_vocab = {
                index: piece for piece, index in self._vocab.items()
            }
            self._source_sp = spm.SentencePieceProcessor(
                model_file=str(self.model_dir / "source.spm")
            )
            self._target_sp = spm.SentencePieceProcessor(
                model_file=str(self.model_dir / "target.spm")
            )
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise LocalModelConfigurationError(
                self.model_dir,
                f"模型清单或分词器不合法：{error}",
                retry_download=False,
            ) from error

        self.threads = int(threads)
        self.max_input_tokens = int(max_input_tokens)
        self.max_new_tokens = int(max_new_tokens)
        self._decoder_layers = int(config["decoder_layers"])
        self._attention_heads = int(config["decoder_attention_heads"])
        self._hidden_size = int(config["d_model"])
        if self._hidden_size % self._attention_heads != 0:
            raise LocalModelConfigurationError(
                self.model_dir,
                "模型隐藏维度不能整除注意力头数",
                retry_download=False,
            )
        self._head_dim = self._hidden_size // self._attention_heads
        self._decoder_start_id = int(
            generation.get("decoder_start_token_id", 65000)
        )
        self._eos_token_id = int(generation.get("eos_token_id", 0))
        self._pad_token_id = int(generation.get("pad_token_id", 65000))

        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = self.threads
        session_options.inter_op_num_threads = 1
        try:
            self._encoder = ort.InferenceSession(
                str(
                    self.model_dir
                    / "onnx"
                    / "encoder_model_quantized.onnx"
                ),
                sess_options=session_options,
                providers=["CPUExecutionProvider"],
            )
            self._decoder = ort.InferenceSession(
                str(
                    self.model_dir
                    / "onnx"
                    / "decoder_model_merged_quantized.onnx"
                ),
                sess_options=session_options,
                providers=["CPUExecutionProvider"],
            )
        except Exception as error:
            raise LocalModelConfigurationError(
                self.model_dir,
                f"ONNX Runtime 加载失败：{error}",
                retry_download=False,
            ) from error
        self._decoder_output_names = [
            output.name for output in self._decoder.get_outputs()
        ]
        self.identity = {
            "provider": "local_onnx_seq2seq",
            "model": OPUS_MODEL_ID,
            "revision": OPUS_MODEL_REVISION,
            "onnxruntime_version": ort.__version__,
            "provider_name": "CPUExecutionProvider",
            "intra_op_num_threads": self.threads,
            "inter_op_num_threads": 1,
            "precision": "QInt8 quantized ONNX weights",
            "decoder_strategy": "greedy",
            "max_input_tokens": self.max_input_tokens,
            "max_new_tokens": self.max_new_tokens,
            "truncation": "right-drop-source-pieces",
            "input_format": "sentencepiece-source-shared-vocab-v1",
            "output_format": "sentencepiece-target-metaspace-v1",
            "output_adapter": LOCAL_OUTPUT_ADAPTER,
            "prompt_version": LOCAL_PROMPT_VERSION,
            "prompt_sha256": _text_sha256(
                f"{LOCAL_PROMPT_VERSION}\n{LOCAL_INPUT_RENDERING}"
            ),
            "input_rendering": LOCAL_INPUT_RENDERING,
            "cost_model": "local_offline_no_api_price",
            "files": files,
        }

    def _failure(
        self,
        *,
        started: float,
        error_kind: str,
        error: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> RewriteModelResult:
        return RewriteModelResult(
            ok=False,
            raw_output=None,
            model=OPUS_MODEL_ID,
            usage={
                "available": False,
                "input_tokens": None,
                "output_tokens": None,
                "total_tokens": None,
            },
            elapsed_ms=max(0.0, (time.perf_counter() - started) * 1000),
            cost={
                "available": False,
                "amount": None,
                "currency": "USD",
                "reason": "本地离线推理无 API 单价",
            },
            error_kind=error_kind,
            error=error,
            metadata=dict(metadata or {}),
        )

    def _decode_target(self, token_ids: Sequence[int]) -> str:
        pieces = [
            self._inverse_vocab[token_id]
            for token_id in token_ids
            if token_id not in {self._eos_token_id, self._pad_token_id}
            and token_id in self._inverse_vocab
        ]
        target_ids = [
            self._target_sp.piece_to_id(piece) for piece in pieces
        ]
        return self._target_sp.decode(target_ids).strip()

    def complete(
        self, messages: Sequence[Mapping[str, str]]
    ) -> RewriteModelResult:
        started = time.perf_counter()
        metadata: dict[str, Any] = {
            "output_adapter": LOCAL_OUTPUT_ADAPTER,
            "input_rendering": LOCAL_INPUT_RENDERING,
        }
        try:
            visible_input = _visible_input_from_messages(messages)
            translation_source = render_local_translation_source(
                visible_input
            )
        except ValueError as error:
            return self._failure(
                started=started,
                error_kind="visible_input",
                error=str(error),
                metadata=metadata,
            )
        metadata["translation_source"] = translation_source
        try:
            import numpy as np
        except ImportError as error:
            return self._failure(
                started=started,
                error_kind="local_dependency",
                error=f"缺少 numpy：{error}",
                metadata=metadata,
            )

        source_pieces = self._source_sp.encode(
            translation_source, out_type=str
        )
        source_token_count_before_truncation = len(source_pieces)
        allowed_pieces = self.max_input_tokens - 1
        input_truncated = (
            len(source_pieces) > allowed_pieces
        )
        source_pieces = source_pieces[:allowed_pieces]
        input_ids = [
            self._vocab.get(piece, 2) for piece in source_pieces
        ]
        input_ids.append(self._eos_token_id)
        encoder_ids = np.asarray([input_ids], dtype=np.int64)
        encoder_mask = np.ones_like(encoder_ids, dtype=np.int64)
        metadata.update(
            {
                "source_piece_count": len(source_pieces),
                "source_piece_count_before_truncation": (
                    source_token_count_before_truncation
                ),
                "input_truncated": input_truncated,
            }
        )

        try:
            encoder_hidden_states = self._encoder.run(
                None,
                {
                    "input_ids": encoder_ids,
                    "attention_mask": encoder_mask,
                },
            )[0]
            past: dict[str, Any] = {}
            for layer in range(self._decoder_layers):
                for cache_kind in ("decoder", "encoder"):
                    for key_or_value in ("key", "value"):
                        past[
                            f"past_key_values.{layer}."
                            f"{cache_kind}.{key_or_value}"
                        ] = np.empty(
                            (
                                1,
                                self._attention_heads,
                                0,
                                self._head_dim,
                            ),
                            dtype=np.float32,
                        )
            generated_ids: list[int] = []
            next_token_id = self._decoder_start_id
            terminated_by_eos = False
            for step in range(self.max_new_tokens):
                input_feed = {
                    "input_ids": np.asarray(
                        [[next_token_id]], dtype=np.int64
                    ),
                    "encoder_hidden_states": encoder_hidden_states,
                    "encoder_attention_mask": encoder_mask,
                    "use_cache_branch": np.asarray(
                        [step > 0], dtype=np.bool_
                    ),
                }
                input_feed.update(past)
                outputs = self._decoder.run(None, input_feed)
                logits = outputs[0][0, -1].copy()
                logits[self._pad_token_id] = -np.inf
                next_token_id = int(np.argmax(logits))
                generated_ids.append(next_token_id)
                if step == 0:
                    for name, value in zip(
                        self._decoder_output_names[1:], outputs[1:]
                    ):
                        past[
                            name.replace(
                                "present.", "past_key_values."
                            )
                        ] = value
                else:
                    for name, value in zip(
                        self._decoder_output_names[1:], outputs[1:]
                    ):
                        if ".decoder." in name:
                            past[
                                name.replace(
                                    "present.", "past_key_values."
                                )
                            ] = value
                if next_token_id == self._eos_token_id:
                    terminated_by_eos = True
                    break
        except Exception as error:
            return self._failure(
                started=started,
                error_kind="local_inference",
                error=f"{type(error).__name__}: {error}",
                metadata=metadata,
            )

        native_output = self._decode_target(generated_ids)
        metadata.update(
            {
                "generated_token_ids": generated_ids,
                "terminated_by_eos": terminated_by_eos,
                "generated_token_count": len(generated_ids),
                "decoded_text_token_count": len(
                    [
                        token_id
                        for token_id in generated_ids
                        if token_id
                        not in {
                            self._eos_token_id,
                            self._pad_token_id,
                        }
                    ]
                ),
            }
        )
        if not native_output:
            return RewriteModelResult(
                ok=False,
                raw_output=None,
                native_output=native_output,
                model=OPUS_MODEL_ID,
                usage={
                    "available": True,
                    "input_tokens": len(input_ids),
                    "output_tokens": len(generated_ids),
                    "total_tokens": len(input_ids)
                    + len(generated_ids),
                },
                elapsed_ms=max(
                    0.0, (time.perf_counter() - started) * 1000
                ),
                cost={
                    "available": False,
                    "amount": None,
                    "currency": "USD",
                    "reason": "本地离线推理无 API 单价",
                },
                error_kind="empty_output",
                error="本地模型未生成可解码的英文 token",
                metadata=metadata,
            )
        raw_output = json.dumps(
            {"query": native_output},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return RewriteModelResult(
            ok=True,
            raw_output=raw_output,
            native_output=native_output,
            model=OPUS_MODEL_ID,
            usage={
                "available": True,
                "input_tokens": len(input_ids),
                "output_tokens": len(generated_ids),
                "total_tokens": len(input_ids) + len(generated_ids),
            },
            elapsed_ms=max(
                0.0, (time.perf_counter() - started) * 1000
            ),
            cost={
                "available": False,
                "amount": None,
                "currency": "USD",
                "reason": "本地离线推理无 API 单价",
            },
            metadata=metadata,
        )


def load_local_rewriter(
    model_dir: Path = DEFAULT_LOCAL_MODEL_DIR,
    *,
    download_if_missing: bool = False,
    threads: int = 4,
    max_input_tokens: int = 256,
    max_new_tokens: int = 64,
) -> LocalONNXRewriter:
    return LocalONNXRewriter(
        model_dir,
        download_if_missing=download_if_missing,
        threads=threads,
        max_input_tokens=max_input_tokens,
        max_new_tokens=max_new_tokens,
    )


def _normalize_history(value: Any) -> list[dict[str, str]]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError("history 必须是列表")
    normalized: list[dict[str, str]] = []
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise ValueError(f"history[{index}] 必须是对象")
        role = item.get("role")
        content = item.get("content")
        if role not in {"user", "assistant"}:
            raise ValueError(
                f"history[{index}].role 只能是 user 或 assistant"
            )
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"history[{index}].content 不能为空")
        normalized.append({"role": str(role), "content": content})
    return normalized


def build_visible_input(question_payload: Mapping[str, Any]) -> dict[str, Any]:
    """按白名单构造改写器唯一可见的输入，禁止附带标注与检索线索。"""
    question = question_payload.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("题目缺少原始问题 question")
    return {
        "question": question,
        "history": _normalize_history(question_payload.get("history")),
    }


def build_rewrite_messages(
    visible_input: Mapping[str, Any],
) -> list[dict[str, str]]:
    """把白名单输入放入固定提示词，不拼接题目 JSON 的其他字段。"""
    visible = {
        "question": visible_input["question"],
        "history": visible_input["history"],
    }
    encoded = json.dumps(visible, ensure_ascii=False, separators=(",", ":"))
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": encoded},
    ]


def parse_rewrite_output(raw_output: str) -> str:
    """只接受含一条英文查询的 JSON 对象，并保留原始输出供追溯。"""
    if not isinstance(raw_output, str) or not raw_output.strip():
        raise ValueError("模型未返回改写内容")
    text = raw_output.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError("改写输出不是合法 JSON") from error
    if not isinstance(payload, dict):
        raise ValueError("改写输出必须是 JSON 对象")
    query = payload.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("改写输出缺少非空 query")
    normalized = " ".join(query.split())
    if len(normalized) > 1000:
        raise ValueError("改写查询超过 1000 字符")
    if re.search(r"[A-Za-z]", normalized) is None:
        raise ValueError("改写查询不含英文字母")
    if _CJK_RE.search(normalized):
        raise ValueError("改写查询仍包含中文字符")
    return normalized


def _code_version() -> dict[str, Any]:
    import subprocess

    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
    except OSError:
        return {"revision": "unknown", "dirty": None}
    return {
        "revision": (
            revision.stdout.strip() if revision.returncode == 0 else "unknown"
        ),
        "dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
    }


def _model_identity(rewriter: Any) -> dict[str, Any]:
    identity = getattr(rewriter, "identity", None)
    if not isinstance(identity, Mapping) or not identity:
        raise ValueError("改写器缺少 identity")
    model = identity.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("改写器 identity 缺少模型名称")
    return json.loads(
        json.dumps(dict(identity), ensure_ascii=False, sort_keys=True)
    )


def _prompt_contract(
    model_identity: Mapping[str, Any],
) -> tuple[str, str]:
    version = model_identity.get("prompt_version")
    digest = model_identity.get("prompt_sha256")
    if isinstance(version, str) and version.strip():
        prompt_version = version.strip()
    else:
        prompt_version = PROMPT_VERSION
    if isinstance(digest, str) and digest.strip():
        prompt_sha256 = digest.strip()
    else:
        prompt_sha256 = _text_sha256(SYSTEM_PROMPT)
    return prompt_version, prompt_sha256


def _question_selection(
    questions_dir: Path,
    *,
    split: str,
    from_id: str | None,
    to_id: str | None,
) -> list[dict[str, Any]]:
    questions_dir = Path(questions_dir)
    if not questions_dir.is_dir():
        raise FileNotFoundError(f"题库目录不存在：{questions_dir}")
    normalized_split = split.strip().lower()
    if not normalized_split:
        raise ValueError("题库划分不能为空")

    def id_key(question_id: str) -> tuple[Any, ...]:
        match = _QUESTION_ID_RE.fullmatch(question_id)
        if match:
            return (
                match.group("prefix"),
                int(match.group("number")),
                question_id,
            )
        return (question_id, -1, question_id)

    def in_range(question_id: str) -> bool:
        key = id_key(question_id)
        if from_id is not None and key < id_key(from_id):
            return False
        if to_id is not None and key > id_key(to_id):
            return False
        return True

    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for path in sorted(questions_dir.rglob("*.json")):
        if not _QUESTION_FILE_RE.fullmatch(path.name):
            continue
        payload = _read_json_object(path, "题目文件")
        question_id = str(payload.get("id", "")).strip()
        question_split = str(payload.get("split", "")).strip().lower()
        if not question_id:
            raise ValueError(f"题目文件缺少 id：{path}")
        if question_id in seen_ids:
            raise ValueError(f"题号重复：{question_id}")
        seen_ids.add(question_id)
        if question_split != normalized_split or not in_range(question_id):
            continue
        annotation = payload.get("annotation")
        annotation_version = (
            annotation.get("version")
            if isinstance(annotation, Mapping)
            else None
        )
        question_version = payload.get(
            "version",
            annotation_version if annotation_version is not None else 1,
        )
        selected.append(
            {
                "id": question_id,
                "split": question_split,
                "question_version": question_version,
                "source_path": path,
            }
        )

    selected.sort(key=lambda item: id_key(item["id"]))
    if not selected:
        raise ValueError(
            f"没有符合条件的 {normalized_split} 题目"
            f"（from={from_id or '起始'}，to={to_id or '末尾'}）"
        )
    return selected


def _snapshot_matches(
    payload: Mapping[str, Any],
    *,
    run_version: str,
    question_id: str,
    question_version: Any,
    visible_input_sha256: str,
) -> bool:
    return (
        payload.get("run_version") == run_version
        and payload.get("protocol") == PROTOCOL
        and payload.get("question_id") == question_id
        and payload.get("question_version") == question_version
        and payload.get("visible_input_sha256") == visible_input_sha256
        and payload.get("status") == "completed"
        and isinstance(payload.get("query"), str)
        and bool(payload["query"].strip())
    )


def _append_attempt(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        )
        handle.write("\n")


def _read_attempt_counts(path: Path) -> Counter[str]:
    counts: Counter[str] = Counter()
    if not path.is_file():
        return counts
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        question_id = payload.get("question_id")
        if isinstance(question_id, str):
            counts[question_id] += 1
    return counts


def _summary_payload(
    *,
    run_id: str,
    run_version: str,
    question_set_sha256: str,
    questions: Sequence[dict[str, Any]],
    model_identity: Mapping[str, Any],
    selection: Mapping[str, Any],
    run_dir: Path,
    processed_this_run: int,
    reused_this_run: int,
) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    statuses: Counter[str] = Counter()
    for question in questions:
        result_path = run_dir / "questions" / f"{question['id']}.json"
        status = "pending"
        error_type = None
        if result_path.is_file():
            try:
                snapshot = _read_json_object(result_path, "P2 查询快照")
                status = str(snapshot.get("status", "failed"))
                error_type = snapshot.get("error_type")
            except (OSError, ValueError):
                status = "failed"
                error_type = "corrupt_snapshot"
        statuses[status] += 1
        entries.append(
            {
                "question_id": question["id"],
                "status": status,
                "error_type": error_type,
                "snapshot_path": str(result_path),
            }
        )
    failed = statuses["failed"] + statuses.get("corrupt_snapshot", 0)
    pending = statuses["pending"]
    prompt_version, prompt_sha256 = _prompt_contract(model_identity)
    return {
        "schema_version": SCHEMA_VERSION,
        "runner_version": RUNNER_VERSION,
        "run_id": run_id,
        "run_version": run_version,
        "protocol": PROTOCOL,
        "prompt_version": prompt_version,
        "prompt_sha256": prompt_sha256,
        "model": dict(model_identity),
        "question_set_sha256": question_set_sha256,
        "selection": dict(selection),
        "planned": len(questions),
        "planned_question_ids": [question["id"] for question in questions],
        "completed": statuses["completed"],
        "failed": failed,
        "pending": pending,
        "processed_this_run": processed_this_run,
        "reused_this_run": reused_this_run,
        "status": "complete" if failed == 0 and pending == 0 else "incomplete",
        "code_version": _code_version(),
        "questions": entries,
    }


def run_rewrite_batch(
    *,
    questions_dir: Path = DEFAULT_QUESTIONS_DIR,
    split: str,
    from_id: str | None = None,
    to_id: str | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    rewriter: Any,
) -> dict[str, Any]:
    """生成或复用 P2 快照；单题失败不阻断其他题。"""
    questions = _question_selection(
        questions_dir,
        split=split,
        from_id=from_id,
        to_id=to_id,
    )
    model_identity = _model_identity(rewriter)
    prompt_version, prompt_sha256 = _prompt_contract(model_identity)
    prepared: list[dict[str, Any]] = []
    for question in questions:
        source_payload = _read_json_object(question["source_path"], "题目文件")
        visible_input = build_visible_input(source_payload)
        visible_sha256 = _canonical_sha256(visible_input)
        prepared.append(
            {
                **question,
                "visible_input": visible_input,
                "visible_input_sha256": visible_sha256,
            }
        )

    question_set_snapshot = [
        {
            "id": question["id"],
            "split": question["split"],
            "question_version": question["question_version"],
            "visible_input_sha256": question["visible_input_sha256"],
        }
        for question in prepared
    ]
    identity_payload = {
        "schema_version": SCHEMA_VERSION,
        "runner_version": RUNNER_VERSION,
        "protocol": PROTOCOL,
        "prompt_version": prompt_version,
        "prompt_sha256": prompt_sha256,
        "model": model_identity,
        "question_snapshot": question_set_snapshot,
    }
    run_version = _canonical_sha256(identity_payload)
    run_id = f"p2-rewrite-{run_version[:12]}"
    question_set_sha256 = _canonical_sha256(question_set_snapshot)
    selection = {
        "questions_dir": str(Path(questions_dir)),
        "split": split.strip().lower(),
        "from_id": from_id,
        "to_id": to_id,
    }
    run_dir = Path(output_dir) / run_id
    questions_output_dir = run_dir / "questions"
    questions_output_dir.mkdir(parents=True, exist_ok=True)
    attempts_path = run_dir / "attempts.jsonl"
    attempt_counts = _read_attempt_counts(attempts_path)
    processed = 0
    reused = 0

    for question in prepared:
        result_path = questions_output_dir / f"{question['id']}.json"
        if result_path.is_file():
            try:
                existing = _read_json_object(result_path, "P2 查询快照")
            except (OSError, ValueError):
                existing = None
            if existing is not None and _snapshot_matches(
                existing,
                run_version=run_version,
                question_id=question["id"],
                question_version=question["question_version"],
                visible_input_sha256=question["visible_input_sha256"],
            ):
                reused += 1
                continue

        processed += 1
        attempt_number = attempt_counts[question["id"]] + 1
        attempt_counts[question["id"]] += 1
        messages = build_rewrite_messages(question["visible_input"])
        started = time.perf_counter_ns()
        try:
            result = rewriter.complete(messages)
            if not isinstance(result, RewriteModelResult):
                raise TypeError("改写器 complete 必须返回 RewriteModelResult")
        except Exception as error:
            result = RewriteModelResult(
                ok=False,
                raw_output=None,
                model=str(model_identity["model"]),
                usage={
                    "available": False,
                    "input_tokens": None,
                    "output_tokens": None,
                    "total_tokens": None,
                },
                elapsed_ms=(
                    time.perf_counter_ns() - started
                )
                / 1_000_000,
                cost={
                    "available": False,
                    "amount": None,
                    "currency": "USD",
                    "reason": "模型调用失败",
                },
                error_kind="client_error",
                error=f"{type(error).__name__}: {error}",
            )

        status = "failed"
        query: str | None = None
        error_kind = result.error_kind if not result.ok else None
        error_message = result.error if not result.ok else None
        if result.ok:
            try:
                query = parse_rewrite_output(result.raw_output or "")
                status = "completed"
            except ValueError as error:
                error_kind = "invalid_output"
                error_message = str(error)

        snapshot: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "runner_version": RUNNER_VERSION,
            "run_id": run_id,
            "run_version": run_version,
            "protocol": PROTOCOL,
            "question_id": question["id"],
            "split": question["split"],
            "question_version": question["question_version"],
            "question_source_path": str(question["source_path"]),
            "visible_input": question["visible_input"],
            "visible_input_sha256": question["visible_input_sha256"],
            "input_isolation": {
                "policy": "allowlist-v1",
                "allowed": ["question", "history[].role", "history[].content"],
                "excluded": [
                    "standalone_query",
                    "paper_ids",
                    "paper_hint",
                    "facets",
                    "evidence",
                    "annotation",
                    "ranking",
                ],
            },
            "prompt_version": prompt_version,
            "prompt_sha256": prompt_sha256,
            "model": str(model_identity["model"]),
            "model_identity": dict(model_identity),
            "attempt": attempt_number,
            "status": status,
            "query": query,
            "raw_output": result.raw_output,
            "native_output": result.native_output,
            "output_adapter": result.metadata.get("output_adapter"),
            "translation_source": result.metadata.get(
                "translation_source"
            ),
            "model_output_details": dict(result.metadata),
            "usage": dict(result.usage),
            "cost": dict(result.cost),
            "elapsed_ms": result.elapsed_ms,
            "error_kind": error_kind,
            "error": error_message,
        }
        _append_attempt(
            attempts_path,
            {
                "run_id": run_id,
                "question_id": question["id"],
                "attempt": attempt_number,
                "status": status,
                "error_kind": error_kind,
                "error": error_message,
                "native_output": result.native_output,
                "output_adapter": result.metadata.get(
                    "output_adapter"
                ),
                "elapsed_ms": result.elapsed_ms,
                "usage": dict(result.usage),
                "cost": dict(result.cost),
            },
        )
        _atomic_write_json(result_path, snapshot)
        _atomic_write_json(
            run_dir / "summary.json",
            _summary_payload(
                run_id=run_id,
                run_version=run_version,
                question_set_sha256=question_set_sha256,
                questions=prepared,
                model_identity=model_identity,
                selection=selection,
                run_dir=run_dir,
                processed_this_run=processed,
                reused_this_run=reused,
            ),
        )

    summary = _summary_payload(
        run_id=run_id,
        run_version=run_version,
        question_set_sha256=question_set_sha256,
        questions=prepared,
        model_identity=model_identity,
        selection=selection,
        run_dir=run_dir,
        processed_this_run=processed,
        reused_this_run=reused,
    )
    _atomic_write_json(run_dir / "summary.json", summary)
    return {**summary, "run_dir": str(run_dir)}


def format_rewrite_summary(summary: Mapping[str, Any]) -> str:
    lines = [
        f"P2 改写批次：{summary['run_id']}",
        f"模型：{summary['model']['model']}，提示词：{summary['prompt_version']}",
        (
            f"计划 {summary['planned']} 题，完成 {summary['completed']}，"
            f"失败 {summary['failed']}，待补 {summary['pending']}；"
            f"本次处理 {summary['processed_this_run']}，"
            f"复用 {summary['reused_this_run']}"
        ),
        f"汇总文件：{Path(summary['run_dir']) / 'summary.json'}",
    ]
    for entry in summary["questions"]:
        line = f"{entry['question_id']}：{entry['status']}"
        if entry.get("error_type"):
            line += f"（{entry['error_type']}）"
        lines.append(line)
    return "\n".join(lines)


def _unique_in_order(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _missing_in_order(
    source_values: Sequence[str],
    target_values: Sequence[str],
    *,
    case_insensitive: bool = False,
) -> list[str]:
    if case_insensitive:
        target_set = {value.casefold() for value in target_values}
        return _unique_in_order(
            [
                value
                for value in source_values
                if value.casefold() not in target_set
            ]
        )
    target_set = set(target_values)
    return _unique_in_order(
        [value for value in source_values if value not in target_set]
    )


def _numbers(text: str) -> list[str]:
    return _unique_in_order(_NUMBER_RE.findall(text))


def _ascii_entities(text: str) -> list[str]:
    candidates = _ASCII_ENTITY_RE.findall(text)
    return _unique_in_order(
        [
            candidate
            for candidate in candidates
            if any(char.isupper() or char.isdigit() for char in candidate)
        ]
    )


def analyze_rewrite_surface(
    source_text: str,
    rewritten_query: str | None,
    *,
    history_count: int = 0,
) -> dict[str, Any]:
    """检查可见字面线索；警告只提示待复核，不冒充语义判定。"""
    target = rewritten_query or ""
    source_numbers = _numbers(source_text)
    target_numbers = _numbers(target)
    target_number_set = {value.replace(",", "") for value in target_numbers}
    numeric_missing = _unique_in_order(
        [
            value
            for value in source_numbers
            if value.replace(",", "") not in target_number_set
        ]
    )
    source_entities = _ascii_entities(source_text)
    target_entities = _ascii_entities(target)
    entity_missing = _missing_in_order(
        source_entities,
        target_entities,
        case_insensitive=True,
    )
    source_pronouns = _unique_in_order(_SOURCE_PRONOUN_RE.findall(source_text))
    target_pronouns = _unique_in_order(_TARGET_PRONOUN_RE.findall(target))
    source_constraints = _unique_in_order(
        _SOURCE_CONSTRAINT_RE.findall(source_text)
    )
    target_constraints = _unique_in_order(
        _TARGET_CONSTRAINT_RE.findall(target)
    )
    constraint_warning = bool(source_constraints) and not target_constraints
    warnings: list[str] = []
    if rewritten_query is None:
        warnings.append("rewrite_unavailable")
    if numeric_missing:
        warnings.append("numeric_missing")
    if entity_missing:
        warnings.append("ascii_entity_missing")
    if source_pronouns and history_count == 0:
        warnings.append("pronoun_reference_requires_review")
    if constraint_warning:
        warnings.append("constraint_missing_signal")
    return {
        "source_numbers": source_numbers,
        "target_numbers": target_numbers,
        "numeric_missing": numeric_missing,
        "source_ascii_entities": source_entities,
        "target_ascii_entities": target_entities,
        "ascii_entity_missing": entity_missing,
        "source_pronouns": source_pronouns,
        "target_pronouns": target_pronouns,
        "source_constraints": source_constraints,
        "target_constraints": target_constraints,
        "constraint_warning": constraint_warning,
        "warnings": warnings,
        "semantic_review_required": True,
        "review_note": "字面检查只提示疑似丢失；实体改写、语义和约束仍需人工复核。",
    }


def _ranking_diff(
    p1_candidates: Sequence[Mapping[str, Any]],
    p2_candidates: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    p1_ids = [str(item["chunk_id"]) for item in p1_candidates]
    p2_ids = [str(item["chunk_id"]) for item in p2_candidates]
    p1_set = set(p1_ids)
    p2_set = set(p2_ids)
    p1_top5 = p1_ids[:5]
    p2_top5 = p2_ids[:5]
    p1_top5_set = set(p1_top5)
    p2_top5_set = set(p2_top5)

    def added(source: Sequence[str], target: Sequence[str]) -> list[str]:
        source_set = set(source)
        return [item for item in target if item not in source_set]

    def removed(source: Sequence[str], target: Sequence[str]) -> list[str]:
        target_set = set(target)
        return [item for item in source if item not in target_set]

    common_order = [item for item in p1_ids if item in p2_set]
    same_candidates_same_order = p1_ids == p2_ids
    return {
        "candidate_added": added(p1_ids, p2_ids),
        "candidate_removed": removed(p1_ids, p2_ids),
        "candidate_overlap_count": len(p1_set & p2_set),
        "same_candidates_same_order": same_candidates_same_order,
        "common_candidates_in_p2_order_changed": (
            common_order
            != [item for item in p2_ids if item in p1_set]
        ),
        "top5_added": added(p1_top5, p2_top5),
        "top5_removed": removed(p1_top5, p2_top5),
        "top5_changed": p1_top5 != p2_top5,
    }


def _retrieval_config(summary: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "method": summary.get("method"),
        "candidate_depth": summary.get("candidate_depth"),
        "final_depth": summary.get("final_depth"),
        "index_version": summary.get("index_version"),
        "corpus_version": summary.get("corpus_version"),
    }


def compare_rewrite_runs(
    p1_run_dir: Path,
    p2_run_dir: Path,
    *,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """对照同一冻结检索配置下的 P1/P2 BM25 留存排名。"""
    p1_run_dir = Path(p1_run_dir)
    p2_run_dir = Path(p2_run_dir)
    p1_summary_path = p1_run_dir / "summary.json"
    p2_summary_path = p2_run_dir / "summary.json"
    p1_summary = _read_json_object(p1_summary_path, "P1 检索摘要")
    p2_summary = _read_json_object(p2_summary_path, "P2 检索摘要")
    if p1_summary.get("protocol") != "P1":
        raise ValueError("p1-run 必须是 P1 检索批次")
    if p2_summary.get("protocol") != "P2":
        raise ValueError("p2-run 必须是 P2 检索批次")
    p1_config = _retrieval_config(p1_summary)
    p2_config = _retrieval_config(p2_summary)
    compatible = p1_config == p2_config
    p1_ids = list(p1_summary.get("planned_question_ids", []))
    p2_ids = list(p2_summary.get("planned_question_ids", []))
    if p1_ids != p2_ids:
        raise ValueError("P1 与 P2 的计划题号集合或顺序不一致")

    items: list[dict[str, Any]] = []
    unpaired: list[dict[str, Any]] = []
    for question_id in p1_ids:
        p1_path = p1_run_dir / "questions" / f"{question_id}.json"
        p2_path = p2_run_dir / "questions" / f"{question_id}.json"
        if not p1_path.is_file() or not p2_path.is_file():
            unpaired.append(
                {
                    "question_id": question_id,
                    "reason": "missing_result",
                }
            )
            continue
        p1_result = _read_json_object(p1_path, "P1 题目结果")
        p2_result = _read_json_object(p2_path, "P2 题目结果")
        p1_ok = p1_result.get("status") in {"completed", "completed_empty"}
        p2_ok = p2_result.get("status") in {"completed", "completed_empty"}
        if not (p1_ok and p2_ok):
            reasons = []
            if not p1_ok:
                reasons.append(
                    f"p1:{p1_result.get('error_type') or p1_result.get('status')}"
                )
            if not p2_ok:
                reasons.append(
                    f"p2:{p2_result.get('error_type') or p2_result.get('status')}"
                )
            unpaired.append(
                {
                    "question_id": question_id,
                    "reason": ",".join(reasons),
                    "p1_status": p1_result.get("status"),
                    "p2_status": p2_result.get("status"),
                }
            )
            continue

        snapshot: dict[str, Any] = {}
        snapshot_pointer = p2_result.get("rewrite_snapshot")
        if isinstance(snapshot_pointer, Mapping):
            snapshot_path = snapshot_pointer.get("path")
            if isinstance(snapshot_path, str) and Path(snapshot_path).is_file():
                snapshot = _read_json_object(
                    Path(snapshot_path), "P2 查询快照"
                )
        visible_input = snapshot.get("visible_input")
        original_question = (
            visible_input.get("question")
            if isinstance(visible_input, Mapping)
            else None
        )
        if not isinstance(original_question, str):
            source_path = p2_result.get("question_source_path")
            if isinstance(source_path, str) and Path(source_path).is_file():
                source = _read_json_object(Path(source_path), "题目文件")
                original_question = source.get("question")
        if not isinstance(original_question, str):
            original_question = ""
        history = (
            visible_input.get("history", [])
            if isinstance(visible_input, Mapping)
            else []
        )
        p1_candidates = p1_result.get("candidates", [])
        p2_candidates = p2_result.get("candidates", [])
        surface = analyze_rewrite_surface(
            original_question,
            p2_result.get("query"),
            history_count=len(history) if isinstance(history, list) else 0,
        )
        items.append(
            {
                "question_id": question_id,
                "original_question": original_question,
                "p1_query": p1_result.get("query"),
                "p2_query": p2_result.get("query"),
                "raw_output": snapshot.get("raw_output"),
                "p1": {
                    "status": p1_result.get("status"),
                    "candidate_count": len(p1_candidates),
                    "top5_chunk_ids": [
                        item["chunk_id"] for item in p1_candidates[:5]
                    ],
                },
                "p2": {
                    "status": p2_result.get("status"),
                    "candidate_count": len(p2_candidates),
                    "top5_chunk_ids": [
                        item["chunk_id"] for item in p2_candidates[:5]
                    ],
                },
                "ranking": _ranking_diff(p1_candidates, p2_candidates),
                "surface_checks": surface,
            }
        )

    report = {
        "schema_version": SCHEMA_VERSION,
        "comparator_version": "rewrite-bm25-compare-v1",
        "protocols": {"p1": "P1", "p2": "P2"},
        "p1_run": str(p1_run_dir),
        "p2_run": str(p2_run_dir),
        "retrieval_config_compatible": compatible,
        "retrieval_config": {
            "p1": p1_config,
            "p2": p2_config,
        },
        "implementation_sha256": {
            "p1": p1_summary.get("implementation_sha256"),
            "p2": p2_summary.get("implementation_sha256"),
        },
        "planned": len(p1_ids),
        "paired_valid": len(items),
        "unpaired_count": len(unpaired),
        "unpaired": unpaired,
        "ranking_changed_top5": sum(
            1 for item in items if item["ranking"]["top5_changed"]
        ),
        "questions": items,
    }
    if output_path is not None:
        _atomic_write_json(Path(output_path), report)
    return report


def format_rewrite_comparison(report: Mapping[str, Any]) -> str:
    lines = [
        f"P1 / P2 BM25 对照：计划 {report['planned']} 题，"
        f"配对有效 {report['paired_valid']}，未配对 {report['unpaired_count']}",
        (
            "冻结检索配置一致"
            if report["retrieval_config_compatible"]
            else "警告：冻结检索配置不一致"
        ),
        f"前五发生变化的题目数：{report['ranking_changed_top5']}",
    ]
    for item in report["questions"]:
        lines.append(
            f"\n{item['question_id']} {item['p1_query']} -> {item['p2_query']}"
        )
        lines.append(
            "  新增前五："
            + (", ".join(item["ranking"]["top5_added"]) or "无")
        )
        lines.append(
            "  丢失前五："
            + (", ".join(item["ranking"]["top5_removed"]) or "无")
        )
        warnings = item["surface_checks"]["warnings"]
        lines.append("  字面检查：" + (", ".join(warnings) or "未发现"))
        lines.append(f"  原始模型输出：{item.get('raw_output')}")
    for item in report["unpaired"]:
        lines.append(f"\n{item['question_id']} 未配对：{item['reason']}")
    return "\n".join(lines)
