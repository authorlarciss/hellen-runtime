"""Композиция agent + Agora + UI в один локальный sidecar."""

from __future__ import annotations

import secrets
import threading
from dataclasses import dataclass
from http.server import ThreadingHTTPServer
from pathlib import Path

from hellen_agent.alpha.public.roles import RoleSpec
from hellen_agent.gamma.public.http_server import serve as serve_agent
from hellen_agent.psi.bootstrap import build_runtime
from hellen_agent.psi.core import AgentRuntime
from hellen_agora.gamma.public.http_server import serve as serve_agora
from hellen_agora.psi.bootstrap import build_api
from hellen_ui.gamma.public.app import build_app
from hellen_ui.gamma.public.server import serve as serve_ui


@dataclass(frozen=True, slots=True)
class RuntimeInfo:
    """Что shell должен знать о запущенном sidecar."""

    url: str
    token: str
    data_dir: Path


class Runtime:
    """Один процесс: агент, Агора и UI на свободных loopback-портах."""

    def __init__(self, data_dir: Path, host: str = "127.0.0.1") -> None:
        self.data_dir = Path(data_dir).expanduser().resolve()
        self.host = host
        self.token = secrets.token_urlsafe(32)
        self._servers: list[ThreadingHTTPServer] = []
        self._threads: list[threading.Thread] = []
        self._agent: AgentRuntime | None = None
        self.info: RuntimeInfo | None = None

    async def start(self) -> RuntimeInfo:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        ledger_root = self.data_dir / "ledger"
        model_root = self.data_dir / "model"
        ledger_root.mkdir(parents=True, exist_ok=True)
        model_root.mkdir(parents=True, exist_ok=True)

        self._agent = await build_runtime(ledger_root, model_root)
        if not await self._agent.list_roles():
            await self._agent.put_role(
                RoleSpec(
                    id="role-assistant",
                    model="echo",
                    persona="Hellen assistant",
                )
            )
        if not await self._agent.list_sessions():
            await self._agent.create_session("role-assistant", cwd=str(Path.home()))

        agent_server = serve_agent(self._agent, host=self.host, port=0, token=self.token)
        agent_port = int(agent_server.server_address[1])
        agora_api = build_api(ledger_root)
        agora_server = serve_agora(agora_api, host=self.host, port=0)
        agora_port = int(agora_server.server_address[1])

        agent_url = f"http://{self.host}:{agent_port}"
        agora_url = f"http://{self.host}:{agora_port}"
        ui_app = build_app(agora_url=agora_url, agent_url=agent_url, agent_token=self.token)
        ui_server = serve_ui(ui_app, host=self.host, port=0)
        ui_port = int(ui_server.server_address[1])

        for server in (agent_server, agora_server, ui_server):
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            self._servers.append(server)
            self._threads.append(thread)

        self.info = RuntimeInfo(
            url=f"http://{self.host}:{ui_port}/",
            token=self.token,
            data_dir=self.data_dir,
        )
        return self.info

    def stop(self) -> None:
        for server in self._servers:
            server.shutdown()
            server.server_close()
        for thread in self._threads:
            thread.join(timeout=2)
        self._servers.clear()
        self._threads.clear()
        self._agent = None


__all__ = ["Runtime", "RuntimeInfo"]
