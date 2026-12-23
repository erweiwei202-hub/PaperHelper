"""nano-cc 论文边界适配层。

工具定义、注册表、消息状态和“工具结果回填后再请求”的接口取自
tyronnescott/nano-cc 的 agent.py 与 tool_registry.py（提交
567e557286b760ce74cf61bd97787fed9e637b66，Apache-2.0），并按本项目
的论文白名单、结构化动作协议和可注入模型接口改写。
"""

from __future__ import annotations

import copy
import inspect
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ToolDef:
    """单个受限论文工具的定义。"""

    name: str
    schema: dict[str, Any]
    func: Callable[[dict[str, Any], dict[str, Any]], str] | None = None
    read_only: bool = True
    concurrent_safe: bool = False


class ToolRegistry:
    """实例化工具注册表，避免全局注册表把其他工具带入论文进程。"""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDef] = {}

    def register(self, tool: ToolDef) -> None:
        if tool.name in self._tools:
            raise ValueError(f"工具重复注册：{tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> ToolDef | None:
        return self._tools.get(name)

    def contains(self, name: str) -> bool:
        return name in self._tools

    def schemas(self) -> list[dict[str, Any]]:
        return [copy.deepcopy(tool.schema) for tool in self._tools.values()]

    def execute(
        self,
        name: str,
        arguments: Mapping[str, Any],
        config: Mapping[str, Any],
    ) -> str:
        tool = self.get(name)
        if tool is None:
            raise ValueError(f"工具不在论文白名单中：{name}")
        if tool.func is None:
            raise RuntimeError(f"工具 {name} 只注册了模式，未绑定执行函数")
        return tool.func(copy.deepcopy(dict(arguments)), dict(config))


@dataclass
class AgentState:
    """跨模型请求和工具回填的会话消息状态。"""

    messages: list[dict[str, Any]] = field(default_factory=list)
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    turn_count: int = 0

    def append_assistant_tool_calls(
        self,
        content: str,
        tool_calls: Sequence[Mapping[str, Any]],
    ) -> None:
        self.messages.append(
            {
                "role": "assistant",
                "content": content,
                "tool_calls": copy.deepcopy(list(tool_calls)),
            }
        )

    def append_tool_result(
        self,
        *,
        tool_call_id: str,
        name: str,
        content: str,
    ) -> None:
        self.messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "name": name,
                "content": content,
            }
        )


class CompleteJsonModelAdapter:
    """把项目可注入模型适配到 nano-cc 风格的一次请求接口。"""

    def __init__(self, model: Any) -> None:
        self.model = model
        self._accepts_timeout = (
            "timeout_seconds"
            in inspect.signature(model.complete_json).parameters
        )

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        stage: str,
        timeout_seconds: float | None = None,
    ) -> Any:
        if timeout_seconds is not None and self._accepts_timeout:
            return self.model.complete_json(
                messages,
                stage=stage,
                timeout_seconds=timeout_seconds,
            )
        return self.model.complete_json(messages, stage=stage)
