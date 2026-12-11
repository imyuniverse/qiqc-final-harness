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


def test_qsim_budget_footer_and_spillover_guard(monkeypatch, tmp_path, capsys):
    servers = [{"name": "qsim", "transport": "streamable-http", "url": "http://mock/mcp"}]
    monkeypatch.setenv("QIQC_MCP_SERVERS", json.dumps(servers))
    monkeypatch.setenv("QIQC_OUT_DIR", str(tmp_path / "spill"))
    monkeypatch.setenv("QIQC_START_EPOCH", "1000.0")
    monkeypatch.setenv("QIQC_DEADLINE_EPOCH", "2000.0")

    big_payload = {"data": list(range(200)), "meta": {"tag": "huge"}}
    _patch_mcp(monkeypatch, lambda n, a: _FakeResult(big_payload))

    rc = asyncio.run(qsim.main(["--max-chars", "200", "call", "heavy_tool", "{}"]))
    assert rc == 0
    captured = capsys.readouterr()
    # stdout remains strict JSON summary; budget footer lives on stderr only
    assert "[budget]" not in captured.out
    assert "[budget]" in captured.err
    summary = json.loads(captured.out)
    assert summary["truncated"] is True
    assert summary["bytes"] > 200
    assert "data" in summary["top_keys"]
    spilled = pathlib.Path(summary["saved_to"])
    assert spilled.is_file()
    assert json.loads(spilled.read_text()) == big_payload

    # format_budget_status phase transitions
    assert "solve/characterize" in (qsim.format_budget_status(now=1200.0) or "")
    assert "milestone" in (qsim.format_budget_status(now=1650.0) or "")
    assert "STOP new long jobs" in (qsim.format_budget_status(now=1850.0) or "")
    assert "OVER BUDGET" in (qsim.format_budget_status(now=2100.0) or "")


def test_qsim_schema_action(monkeypatch, capsys):
    servers = [{"name": "qsim", "transport": "streamable-http", "url": "http://mock/mcp"}]
    monkeypatch.setenv("QIQC_MCP_SERVERS", json.dumps(servers))
    monkeypatch.delenv("QIQC_START_EPOCH", raising=False)
    monkeypatch.delenv("QIQC_DEADLINE_EPOCH", raising=False)

    rich_tools = {
        "tools": [
            {
                "name": "run_sim",
                "description": "Execute a quantum circuit simulation.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "shots": {"type": "integer"},
                        "seed": {"type": "integer"},
                    },
                    "required": ["shots"],
                },
            },
            {"name": "submit_answer", "description": "Submit final answer."},
        ]
    }

    class _SchemaSession(_FakeSession):
        async def list_tools(self):
            return _FakeResult(rich_tools)

    @asynccontextmanager
    async def fake_client(url: str):
        yield ("r", "w")

    monkeypatch.setattr(qsim, "_session_factory", lambda: (fake_client, lambda r, w: _SchemaSession(None)))

    rc = asyncio.run(qsim.main(["schema"]))
    assert rc == 0
    out = capsys.readouterr().out
    assert "run_sim(shots: integer (req), seed: integer (opt))" in out
    assert "submit_answer()" in out

    rc_one = asyncio.run(qsim.main(["schema", "run_sim"]))
    assert rc_one == 0
    out_one = capsys.readouterr().out
    assert "run_sim(" in out_one and "submit_answer" not in out_one

    rc_miss = asyncio.run(qsim.main(["schema", "no_such_tool"]))
    assert rc_miss == 1
    assert "not found" in capsys.readouterr().err


def test_qsim_run_job_artifact_resolution_and_concurrency(monkeypatch, tmp_path, capsys):
    servers = [{"name": "qsim", "transport": "streamable-http", "url": "http://mock/mcp"}]
    monkeypatch.setenv("QIQC_MCP_SERVERS", json.dumps(servers))
    log_dir = tmp_path / "qsim_logs"
    (log_dir / "jobs").mkdir(parents=True)
    (log_dir / "jobs" / "j1.json").write_text(json.dumps({"data": {"probs": [0.1, 0.9]}}))
    monkeypatch.setenv("QIQC_LOG_DIR", str(log_dir))

    poll_counts: dict[str, int] = {}

    def handler(name, args):
        if name == "start_job":
            jid = f"job-{args['k']}"
            return _FakeResult({"content": [{"type": "text", "text": json.dumps({"job_id": jid})}]})
        if name == "start_fail":
            return _FakeResult({"content": [{"type": "text", "text": json.dumps({"job_id": "bad-1"})}]})
        if name == "inline_tool":
            return _FakeResult({"content": [{"type": "text", "text": json.dumps({"status": "complete", "data": {"v": 42}})}]})
        if name == "get_job_result":
            jid = args["job_id"]
            poll_counts[jid] = poll_counts.get(jid, 0) + 1
            if jid == "bad-1":
                return _FakeResult({"content": [{"type": "text", "text": json.dumps({"status": "failed", "error": "boom"})}]})
            if poll_counts[jid] == 1:
                return _FakeResult({"content": [{"type": "text", "text": json.dumps({"status": "running"})}]})
            if jid == "job-1":
                body = {
                    "status": "complete",
                    "data": None,
                    "metadata": {"result_artifact": {"relative_path": "jobs/j1.json"}},
                }
            else:
                body = {"status": "complete", "data": {"k": int(jid.split("-")[1]) * 10}}
            return _FakeResult({"content": [{"type": "text", "text": json.dumps(body)}]})
        raise AssertionError(f"unexpected tool {name}")

    _patch_mcp(monkeypatch, handler)

    # CLI run-job polls through running -> complete and resolves /qsim_logs artifact
    rc = asyncio.run(qsim.main(["--poll-interval", "0.001", "run-job", "start_job", '{"k": 1}']))
    assert rc == 0
    res = json.loads(capsys.readouterr().out)
    assert res["data"] == {"probs": [0.1, 0.9]}
    assert res["_resolved_artifact"].endswith("jobs/j1.json")

    # Failed job exits 1 cleanly with JSON error payload
    rc_fail = asyncio.run(qsim.main(["--poll-interval", "0.001", "run-job", "start_fail", "{}"]))
    assert rc_fail == 1
    err_out = json.loads(capsys.readouterr().out)
    assert "failed" in err_out["error"]

    # Inline complete result needs zero polling
    rc_inline = asyncio.run(qsim.main(["run-job", "inline_tool", "{}"]))
    assert rc_inline == 0
    assert json.loads(capsys.readouterr().out)["data"] == {"v": 42}

    # Persistent QSimClient.run_jobs_concurrent preserves exact order via job_id
    async def _run_many():
        async with qsim.QSimClient() as client:
            steps = [{"tool": "start_job", "arguments": {"k": k}} for k in (2, 3, 4, 5)]
            return await client.run_jobs_concurrent(steps, max_concurrency=3, poll_interval=0.001)

    many = asyncio.run(_run_many())
    assert [r["data"]["k"] for r in many] == [20, 30, 40, 50]


def test_qsim_submission_log_recording(monkeypatch, tmp_path):
    servers = [{"name": "qsim", "transport": "streamable-http", "url": "http://mock/mcp"}]
    sub_log = tmp_path / "submissions.jsonl"
    monkeypatch.setenv("QIQC_MCP_SERVERS", json.dumps(servers))
    monkeypatch.setenv("QIQC_SUBMISSION_LOG", str(sub_log))

    def handler(name, args):
        if name == "submit_bad_answer":
            return _FakeResult({"isError": True}, is_error=True)
        if name in ("submit_job", "submit_circuit", "submit_pulse"):
            return _FakeResult({"content": [{"type": "text", "text": json.dumps({"job_id": "j1"})}]})
        if name == "get_job_result":
            return _FakeResult(
                {"content": [{"type": "text", "text": json.dumps({"status": "complete", "data": {"ok": 1}})}]}
            )
        return _FakeResult({"ok": True})

    _patch_mcp(monkeypatch, handler)

    # Non-final job/circuit/pulse submission tools and run-job must NEVER write to QIQC_SUBMISSION_LOG
    assert asyncio.run(qsim.main(["call", "ping", "{}"])) == 0
    assert asyncio.run(qsim.main(["call", "submit_job", "{}"])) == 0
    assert asyncio.run(qsim.main(["call", "submit_circuit", "{}"])) == 0
    assert asyncio.run(qsim.main(["call", "submit_pulse", "{}"])) == 0
    assert asyncio.run(qsim.main(["--poll-interval", "0.001", "run-job", "submit_job", "{}"])) == 0
    assert asyncio.run(qsim.main(["call", "submit_bad_answer", "{}"])) == 1
    assert not sub_log.exists()

    # Final answer submission IS recorded
    assert asyncio.run(qsim.main(["call", "submit_final_answer", "{}"])) == 0
    lines = [json.loads(line) for line in sub_log.read_text().splitlines()]
    assert len(lines) == 1
    assert lines[0]["tool"] == "submit_final_answer"
    assert lines[0]["ok"] is True
    assert lines[0]["final"] is True


def test_qsim_client_aenter_cleans_up_on_initialize_failure(monkeypatch):
    """P1#2 regression: transport and session must be exited immediately if initialize() raises."""
    events: list[str] = []

    @asynccontextmanager
    async def tracked_transport(url: str):
        events.append("transport_enter")
        try:
            yield ("r", "w")
        finally:
            events.append("transport_exit")

    class _FailInitSession:
        async def __aenter__(self):
            events.append("session_enter")
            return self

        async def __aexit__(self, exc_type, exc, tb):
            events.append("session_exit")
            return False

        async def initialize(self):
            raise RuntimeError("handshake failed")

    monkeypatch.setattr(
        qsim, "_session_factory", lambda: (tracked_transport, lambda r, w: _FailInitSession())
    )

    async def _run():
        with pytest.raises(RuntimeError, match="handshake failed"):
            async with qsim.QSimClient(url="http://mock/mcp"):
                pass
        # Check cleanup happened inside the coroutine before event-loop shutdown/GC
        assert events == ["transport_enter", "session_enter", "session_exit", "transport_exit"]

    asyncio.run(_run())


