"""tau: runtime plugin discovery, capabilities/models/tools и tool loop."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.request import Request, urlopen

from hellen_runtime.main import ready_payload
from hellen_runtime.runtime import Runtime


async def test_runtime_discovers_echo_model_and_tool(tmp_path: Path) -> None:
    runtime = Runtime(tmp_path)
    info = await runtime.start()
    try:
        assert runtime._agent is not None
        assert runtime._agent.model_registry is not None
        assert runtime._agent.tool_registry is not None
        assert runtime._agent.tool_loop is not None
        assert [item["key"] for item in info.models] == ["echo/echo-1"]
        tool_names = {item["name"] for item in info.tools}
        assert {"echo", "archive", "workspace.read", "workspace.write"} <= tool_names
        assert "models" in info.capabilities
        assert "tools" in info.capabilities

        ready = ready_payload(info)
        ready_models = ready["models"]
        ready_tools = ready["tools"]
        assert isinstance(ready_models, list)
        assert isinstance(ready_tools, list)
        assert ready_models[0]["key"] == "echo/echo-1"
        assert "echo" in {item["name"] for item in ready_tools}

        headers = {
            "Authorization": f"Bearer {info.token}",
            "X-Hellen-Api": "1",
        }
        request = Request(
            info.api_url + "/api/v1/capabilities",
            headers=headers,
        )
        with urlopen(request, timeout=5) as response:
            capabilities = json.load(response)
        assert capabilities["models"][0]["key"] == "echo/echo-1"
        assert "echo" in {item["name"] for item in capabilities["tools"]}

        sessions = await runtime._agent.list_sessions()
        assert sessions
        result = await runtime._agent.send(sessions[0].id, "hello")
        assert result.agent_turn.text == "echo: hello"
        assert result.tool_loop is not None
    finally:
        runtime.stop()
