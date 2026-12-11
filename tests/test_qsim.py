"""Unit tests for harness/qsim.py covering MCP streams, multi-server, plan validation, and batch resilience."""

import asyncio
from contextlib import asynccontextmanager
import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "harness"))

import qsim


class _FakeResult:
    def __init__(self, payload: dict, is_error: bool = False):
        self._payload = payload
        self.isError = is_error

    def model_dump(self, mode: str = "json"):
        return self._payload


class _FakeSession:
    def __init__(self, handler):
        self._handler = handler
        self.initialized = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def initialize(self):
        self.initialized = True

    async def list_tools(self):
        return _FakeResult({"tools": [{"name": "ping"}, {"name": "submit_final_answer"}]})

    async def call_tool(self, name: str, arguments: dict):
        return self._handler(name, arguments)


def _patch_mcp(monkeypatch, handler, stream_arity: int = 2):
    seen_urls: list[str] = []

    @asynccontextmanager
    async def fake_client(url: str):
        seen_urls.append(url)
        if stream_arity == 2:
            yield ("reader", "writer")
        else:
            yield ("reader", "writer", lambda: "sid-1")

    def fake_session_cls(reader, writer):
        assert (reader, writer) == ("reader", "writer")
        return _FakeSession(handler)

    monkeypatch.setattr(qsim, "_session_factory", lambda: (fake_client, fake_session_cls))
    return seen_urls


@pytest.mark.parametrize("stream_arity", [2, 3])
def test_qsim_list_and_call_support_mcp_v1_and_v2_streams(monkeypatch, capsys, stream_arity):
    servers = [{"name": "qsim", "transport": "streamable-http", "url": "http://mock/mcp"}]
    monkeypatch.setenv("QIQC_MCP_SERVERS", json.dumps(servers))

    def handler(name, args):
        if name == "fail_me":
            return _FakeResult(
                {"isError": True, "content": [{"type": "text", "text": "bad input"}]},
                is_error=True,
            )
        return _FakeResult({"ok": True, "tool": name, "args": args})

    seen_urls = _patch_mcp(monkeypatch, handler, stream_arity=stream_arity)

    rc = asyncio.run(qsim.main(["list"]))
    assert rc == 0
    listed = json.loads(capsys.readouterr().out)
    assert [t["name"] for t in listed["tools"]] == ["ping", "submit_final_answer"]

    rc = asyncio.run(qsim.main(["call", "ping", '{"n": 3}']))
    assert rc == 0
    called = json.loads(capsys.readouterr().out)
    assert called == {"ok": True, "tool": "ping", "args": {"n": 3}}

    rc = asyncio.run(qsim.main(["call", "fail_me", "{}"]))
    assert rc == 1
    assert seen_urls == ["http://mock/mcp"] * 3


def test_qsim_multi_server_selection(monkeypatch, capsys):
    servers = [
        {"name": "alpha", "transport": "streamable-http", "url": "http://alpha/mcp"},
        {"name": "beta", "transport": "streamable-http", "url": "http://beta/mcp"},
    ]
    monkeypatch.setenv("QIQC_MCP_SERVERS", json.dumps(servers))
    seen_urls = _patch_mcp(monkeypatch, lambda n, a: _FakeResult({"tool": n}))

    with pytest.raises(SystemExit) as exc:
        asyncio.run(qsim.main(["list"]))
    assert exc.value.code != 0
    assert "--server" in capsys.readouterr().err

    rc = asyncio.run(qsim.main(["--server", "beta", "list"]))
    assert rc == 0
    assert seen_urls == ["http://beta/mcp"]


def test_qsim_batch_validates_plan_before_connecting(monkeypatch, tmp_path, capsys):
    """Codex P2#3 counterexample: malformed step must fail upfront without connecting."""
    servers = [{"name": "qsim", "transport": "streamable-http", "url": "http://mock/mcp"}]
    monkeypatch.setenv("QIQC_MCP_SERVERS", json.dumps(servers))
    seen_urls = _patch_mcp(monkeypatch, lambda n, a: _FakeResult({"tool": n}))

    plan_path = tmp_path / "bad_plan.json"
    plan_path.write_text(json.dumps([{"tool": "ping"}, {}, {"tool": "ping"}]))

    with pytest.raises(SystemExit) as exc:
        asyncio.run(qsim.main(["batch", str(plan_path)]))
    assert exc.value.code != 0
    assert "batch step 1" in capsys.readouterr().err
    assert seen_urls == []  # never opened MCP connection


def test_qsim_batch_resilience_and_disconnect_handling(monkeypatch, tmp_path, capsys):
    servers = [{"name": "qsim", "transport": "streamable-http", "url": "http://mock/mcp"}]
    monkeypatch.setenv("QIQC_MCP_SERVERS", json.dumps(servers))

    def handler(name, args):
        if name == "recoverable_err":
            raise RuntimeError("transient tool error")
        if name == "soft_err":
            return _FakeResult(
                {"isError": True, "content": [{"type": "text", "text": "invalid flux"}]},
                is_error=True,
            )
        return _FakeResult({"echo": args})

    _patch_mcp(monkeypatch, handler)

    plan_path = tmp_path / "plan.json"
    out_path = tmp_path / "nested" / "results.jsonl"
    plan_path.write_text(
        json.dumps(
            [
                {"tool": "ok_one", "arguments": {"i": 1}},
                {"tool": "recoverable_err", "arguments": {"i": 2}},
                {"tool": "soft_err", "arguments": {"i": 3}},
                {"tool": "ok_two", "arguments": {"i": 4}},
            ]
        )
    )

    rc = asyncio.run(qsim.main(["--out", str(out_path), "batch", str(plan_path)]))
    assert rc == 1

    stdout_lines = capsys.readouterr().out.strip().splitlines()
    assert len(stdout_lines) == 4
    assert "ok_one: ok" in stdout_lines[0]
    assert "recoverable_err: error (RuntimeError: transient tool error" in stdout_lines[1]
    assert "soft_err: error" in stdout_lines[2] and "invalid flux" in stdout_lines[2]
    assert "ok_two: ok" in stdout_lines[3]

    rows = [json.loads(line) for line in out_path.read_text().splitlines()]
    assert [r["tool"] for r in rows] == ["ok_one", "recoverable_err", "soft_err", "ok_two"]
    assert rows[3]["result"] == {"echo": {"i": 4}}

    # Fatal transport disconnect must mark remaining steps skipped without calling them.
    called_after_drop: list[str] = []

    def drop_handler(name, args):
        called_after_drop.append(name)
        if name == "drop_here":
            raise ConnectionResetError("peer reset")
        return _FakeResult({"ok": True})

    _patch_mcp(monkeypatch, drop_handler)
    drop_plan = tmp_path / "drop_plan.json"
    drop_out = tmp_path / "drop_out.jsonl"
    drop_plan.write_text(
        json.dumps([{"tool": "first"}, {"tool": "drop_here"}, {"tool": "must_not_run"}])
    )
    rc2 = asyncio.run(qsim.main(["--out", str(drop_out), "batch", str(drop_plan)]))
    assert rc2 == 1
    assert called_after_drop == ["first", "drop_here"]
    drop_rows = [json.loads(line) for line in drop_out.read_text().splitlines()]
    assert len(drop_rows) == 3
    assert drop_rows[2]["skipped"] is True


def test_qsim_fatal_transport_classifier_handles_mcp_and_httpx_errors():
    class _ErrData:
        code = -32000

    class McpError(Exception):
        def __init__(self):
            self.error = _ErrData()

    class RemoteProtocolError(Exception):
        pass

    assert qsim._is_fatal_transport_error(McpError())
    assert qsim._is_fatal_transport_error(RemoteProtocolError("server disconnected"))
    assert not qsim._is_fatal_transport_error(RuntimeError("tool logic error"))
    # Wrapped transport cause and ExceptionGroup should also be recognized
    wrapper = RuntimeError("call failed")
    wrapper.__cause__ = RemoteProtocolError("stream reset")
    assert qsim._is_fatal_transport_error(wrapper)
    eg = ExceptionGroup("subtasks failed", [ValueError("x"), RemoteProtocolError("eof")])
    assert qsim._is_fatal_transport_error(eg)
