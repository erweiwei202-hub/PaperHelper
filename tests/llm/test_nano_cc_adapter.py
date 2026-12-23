from __future__ import annotations

from myagent.nano_cc_adapter import AgentState, ToolDef, ToolRegistry


def test_tool_registry_exports_only_registered_schemas_and_executes() -> None:
    registry = ToolRegistry()
    registry.register(
        ToolDef(
            name="search_papers",
            schema={"name": "search_papers", "input_schema": {"type": "object"}},
            func=lambda arguments, config: f"{config['tag']}:{arguments['query']}",
        )
    )

    assert registry.contains("search_papers")
    assert not registry.contains("Bash")
    assert registry.schemas()[0]["name"] == "search_papers"
    assert registry.execute(
        "search_papers", {"query": "Self-RAG"}, {"tag": "paper"}
    ) == "paper:Self-RAG"


def test_agent_state_keeps_tool_call_id_pairs() -> None:
    state = AgentState()
    state.messages.append({"role": "system", "content": "论文工具"})
    state.append_assistant_tool_calls(
        '{"action":"tool"}',
        [
            {
                "id": "call-1",
                "name": "search_papers",
                "arguments": {"query": "Self-RAG"},
            }
        ],
    )
    state.append_tool_result(
        tool_call_id="call-1",
        name="search_papers",
        content='{"ok":true}',
    )

    assert state.messages[-2]["tool_calls"][0]["id"] == "call-1"
    assert state.messages[-1]["tool_call_id"] == "call-1"
