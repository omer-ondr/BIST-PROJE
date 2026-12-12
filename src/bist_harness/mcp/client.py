"""Bounded MCP client supporting both in-process and stdio subprocess transports."""

from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Any, Protocol

from ..schemas import ToolResult
from .server import call_tool as _direct_call, list_tools as _direct_list


class MCPTransport(Protocol):
    def list_tools(self) -> list[dict[str, Any]]: ...
    def call_tool(self, name: str, arguments: dict[str, Any], timeout: float) -> ToolResult: ...
    def close(self) -> None: ...


class InProcessMCPTransport:
    """Thread-bounded direct MCP server transport for deterministic unit/harness runs."""

    def list_tools(self) -> list[dict[str, Any]]:
        return _direct_list()

    def call_tool(self, name: str, arguments: dict[str, Any], timeout: float = 60.0) -> ToolResult:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(_direct_call, name, arguments)
            try:
                return future.result(timeout=timeout)
            except FuturesTimeoutError as exc:
                raise TimeoutError(f"MCP tool {name} exceeded {timeout}s timeout") from exc

    def close(self) -> None:
        return None


class StdioMCPTransport:
    """Real subprocess JSON-RPC 2.0 stdio transport to bist_harness.mcp.server."""

    def __init__(self, python_executable: str = sys.executable):
        import os

        env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
        self._proc = subprocess.Popen(
            [python_executable, "-m", "bist_harness.mcp.server"],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        self._next_id = 1
        self._initialized = False

    def _rpc(self, method: str, params: dict[str, Any] | None = None, timeout: float = 60.0) -> dict[str, Any]:
        if self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("stdio pipes are closed")
        req_id = self._next_id
        self._next_id += 1
        payload = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}}
        self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()

        def _readline() -> str:
            line = self._proc.stdout.readline()
            if not line:
                err = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(f"MCP server closed stdout unexpectedly: {err}")
            return line

        with ThreadPoolExecutor(max_workers=1) as pool:
            line = pool.submit(_readline).result(timeout=timeout)
        response = json.loads(line)
        if "error" in response:
            raise RuntimeError(f"MCP JSON-RPC error: {response['error']}")
        return response["result"]

    def ensure_initialized(self, timeout: float = 15.0) -> None:
        if self._initialized:
            return
        self._rpc("initialize", {"clientInfo": {"name": "bist-harness-client", "version": "0.1.0"}}, timeout=timeout)
        if self._proc.stdin:
            self._proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
            self._proc.stdin.flush()
        self._initialized = True

    def list_tools(self) -> list[dict[str, Any]]:
        self.ensure_initialized()
        return self._rpc("tools/list")["tools"]

    def call_tool(self, name: str, arguments: dict[str, Any], timeout: float = 60.0) -> ToolResult:
        self.ensure_initialized()
        res = self._rpc("tools/call", {"name": name, "arguments": arguments}, timeout=timeout)
        content = res.get("content", [])
        if not content:
            raise RuntimeError(f"empty MCP response for {name}")
        return ToolResult.model_validate_json(content[0]["text"])

    def close(self) -> None:
        if self._proc.poll() is None:
            if self._proc.stdin:
                self._proc.stdin.close()
            self._proc.wait(timeout=5)


class MCPClient:
    """Bounded client with 60s default timeout and explicit permission/argument enforcement."""

    def __init__(self, transport: MCPTransport | None = None, timeout_seconds: float = 60.0, max_retries: int = 2):
        self.transport = transport or InProcessMCPTransport()
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

    def list_tools(self) -> list[dict[str, Any]]:
        return self.transport.list_tools()

    def call(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        allowed: set[str] | None = None,
    ) -> ToolResult:
        if allowed is not None and tool_name not in allowed:
            raise PermissionError(f"tool {tool_name} is not permitted in current harness state")
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return self.transport.call_tool(tool_name, arguments, timeout=self.timeout_seconds)
            except TimeoutError:
                raise
            except Exception as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    break
        return ToolResult(
            tool_name=tool_name,
            arguments=arguments,
            payload={"error": str(last_exc)},
            source_ids=[],
            warnings=["MCP_TRANSPORT_ERROR"],
            status="ERROR",
        )

    def close(self) -> None:
        self.transport.close()
