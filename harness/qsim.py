#!/usr/bin/env python3
"""Agent-side access to the original task's MCP service; no proxy or scorer.

Supports both CLI actions (`list`, `schema`, `call`, `batch`, `run-job`) and
reusable Python async client (`QSimClient`) over a single persistent MCP session.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import pathlib
import re
import sys
import time
from typing import Any


def _session_factory():
    from mcp import ClientSession

    try:  # newer mcp 1.x / 2.x export streamable_http_client (returns 2- or 3-tuple)
        from mcp.client.streamable_http import streamable_http_client as client
    except ImportError:  # older mcp 1.x
        from mcp.client.streamable_http import streamablehttp_client as client

    return client, ClientSession


def _select_server(
    servers: list[dict], name: str | None = None, parser: argparse.ArgumentParser | None = None
) -> dict:
    def _fail(msg: str) -> None:
        if parser is not None:
            parser.error(msg)
        raise ValueError(msg)

    if not isinstance(servers, list):
        _fail("QIQC_MCP_SERVERS must be a JSON array")
    if name:
        matches = [s for s in servers if isinstance(s, dict) and s.get("name") == name]
        if len(matches) != 1:
            available = ", ".join(
                str(s.get("name", "<unnamed>")) if isinstance(s, dict) else "<invalid>"
                for s in servers
            ) or "(none)"
            _fail(f"MCP server {name!r} not found (available: {available})")
        server = matches[0]
    else:
        if len(servers) != 1 or not isinstance(servers[0], dict):
            available = ", ".join(
                str(s.get("name", "<unnamed>")) if isinstance(s, dict) else "<invalid>"
                for s in servers
            ) or "(none)"
            _fail(
                f"Expected one task MCP service from the runner (found {len(servers)}: {available}); "
                "pass --server NAME to select one"
            )
        server = servers[0]
    if server.get("transport") != "streamable-http" or not server.get("url"):
        _fail("Selected MCP service must use streamable-http transport with a url")
    return server


def _validate_plan(plan: object, parser: argparse.ArgumentParser) -> list[dict]:
    if not isinstance(plan, list):
        parser.error("batch plan must be a JSON array")
    for idx, step in enumerate(plan):
        if not isinstance(step, dict):
            parser.error(f"batch step {idx} must be a JSON object")
        tool_name = step.get("tool")
        if not isinstance(tool_name, str) or not tool_name:
            parser.error(f"batch step {idx} must include a non-empty string 'tool'")
        step_args = step.get("arguments")
        if step_args is not None and not isinstance(step_args, dict):
            parser.error(f"batch step {idx} 'arguments' must be a JSON object")
    return plan


def _is_fatal_transport_error(exc: BaseException, _depth: int = 0) -> bool:
    if _depth > 4:
        return False
    if isinstance(exc, (ConnectionError, EOFError, BrokenPipeError)):
        return True
    if type(exc).__name__ in (
        "ClosedResourceError",
        "BrokenResourceError",
        "EndOfStream",
        "RemoteProtocolError",
        "ReadError",
        "WriteError",
        "ConnectError",
        "NetworkError",
    ):
        return True
    # MCP SDK McpError/MCPError carries ErrorData(code=CONNECTION_CLOSED == -32000)
    # or exposes .code == -32000 directly in MCP 2.x.
    err_data = getattr(exc, "error", None)
    if getattr(err_data, "code", None) == -32000 or getattr(exc, "code", None) == -32000:
        return True
    sub_excs = getattr(exc, "exceptions", None)
    if isinstance(sub_excs, tuple):
        if any(_is_fatal_transport_error(sub, _depth + 1) for sub in sub_excs):
            return True
    for linked in (getattr(exc, "__cause__", None), getattr(exc, "__context__", None)):
        if linked is not None and linked is not exc and _is_fatal_transport_error(linked, _depth + 1):
            return True
    return False


def _error_preview(payload: dict, limit: int = 120) -> str:
    content = payload.get("content")
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("text"):
                text = " ".join(str(block["text"]).split())
                return text[:limit] + ("..." if len(text) > limit else "")
    return ""


def extract_tool_data(payload: dict) -> Any:
    """Extract parsed JSON (or text) from a dumped MCP CallToolResult payload."""
    content = payload.get("content")
    if not isinstance(content, list) or not content:
        return payload
    out = []
    for block in content:
        if isinstance(block, dict):
            text = block.get("text")
            if text is None:
                out.append(block)
                continue
            try:
                out.append(json.loads(text))
            except ValueError:
                out.append(text)
        else:
            out.append(block)
    return out[0] if len(out) == 1 else out


def resolve_result_artifact(res: dict) -> dict:
    """Load inline data from /qsim_logs/<relative_path> when data is null with a pointer."""
    if not isinstance(res, dict) or res.get("data") is not None:
        return res
    pointer = (res.get("metadata") or {}).get("result_artifact")
    if not isinstance(pointer, dict) or not pointer.get("relative_path"):
        return res
    rel = pointer["relative_path"]
    roots = [pathlib.Path(os.environ.get("QIQC_LOG_DIR", "/qsim_logs")), pathlib.Path(".")]
    for root in roots:
        candidate = root / rel
        if candidate.is_file():
            loaded = json.loads(candidate.read_text())
            merged = dict(res)
            merged["data"] = loaded.get("data", loaded) if isinstance(loaded, dict) else loaded
            merged["_resolved_artifact"] = str(candidate)
            return merged
    raise FileNotFoundError(f"Result artifact not readable: {rel}")


_NON_FINAL_SUBMIT_PREFIXES = (
    "job",
    "circuit",
    "pulse",
    "batch",
    "run",
    "sim",
    "experiment",
    "measure",
    "probe",
    "sweep",
    "shot",
    "workflow",
)
_FINAL_SUBMIT_TOKENS = (
    "final",
    "answer",
    "solution",
    "submission",
    "prediction",
    "estimate",
    "verdict",
    "report",
)


def is_final_submission_tool(tool_name: str) -> bool:
    """Return True only for final-answer submission tools, excluding async job launchers."""
    low = str(tool_name or "").strip().lower()
    if not low.startswith("submit"):
        return False
    tokens = [tok for tok in re.split(r"[^a-z0-9]+", low) if tok]
    if any(
        tok.startswith(prefix)
        for tok in tokens
        for prefix in _NON_FINAL_SUBMIT_PREFIXES
    ):
        return False
    return low == "submit" or any(tok in _FINAL_SUBMIT_TOKENS for tok in tokens)


def _record_submission(tool_name: str, is_error: bool, payload: dict | None = None) -> None:
    if is_error or not is_final_submission_tool(tool_name):
        return
    if payload is not None:
        data = extract_tool_data(payload)
        if isinstance(data, dict) and data.get("job_id"):
            status = str(data.get("status", "")).lower()
            if status not in {"accepted", "submitted", "complete", "completed", "succeeded", "done"}:
                return
    log_path = os.environ.get("QIQC_SUBMISSION_LOG")
    if not log_path:
        return
    try:
        path = pathlib.Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as sink:
            sink.write(
                json.dumps({"ts": time.time(), "tool": tool_name, "ok": True, "final": True}) + "\n"
            )
    except OSError:
        pass


def format_budget_status(now: float | None = None) -> str | None:
    """Return a concise live wall-clock budget status line when runtime epochs are set."""
    raw_start = os.environ.get("QIQC_START_EPOCH")
    raw_deadline = os.environ.get("QIQC_DEADLINE_EPOCH")
    if not raw_start or not raw_deadline:
        return None
    try:
        start_ts = float(raw_start)
        deadline_ts = float(raw_deadline)
    except ValueError:
        return None
    if not (math.isfinite(start_ts) and math.isfinite(deadline_ts) and deadline_ts > start_ts):
        return None
    cur = time.time() if now is None else now
    total = deadline_ts - start_ts
    elapsed = max(0.0, cur - start_ts)
    remaining = deadline_ts - cur
    pct = min(100.0, max(0.0, (elapsed / total) * 100.0))
    if remaining <= 0:
        phase = "OVER BUDGET — submit immediately"
    elif pct >= 80.0:
        phase = "STOP new long jobs; submit best answer now"
    elif pct >= 60.0:
        phase = "milestone: lock/submit baseline and refine"
    else:
        phase = "solve/characterize"
    return (
        f"[budget] {int(round(elapsed))}/{int(round(total))}s ({pct:.0f}%) elapsed, "
        f"{max(0, int(round(remaining)))}s left — {phase}"
    )


def _emit_payload(payload: Any, label: str, max_chars: int) -> None:
    raw = json.dumps(payload)
    if max_chars > 0 and len(raw) > max_chars:
        out_dir = pathlib.Path(os.environ.get("QIQC_OUT_DIR", "/tmp/qsim-out"))
        out_dir.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", label)[:48] or "payload"
        spill = out_dir / f"{safe}_{int(time.time() * 1000)}_{os.getpid()}.json"
        spill.write_text(raw)
        summary: dict[str, Any] = {
            "truncated": True,
            "saved_to": str(spill),
            "bytes": len(raw.encode("utf-8")),
        }
        if isinstance(payload, dict):
            summary["top_keys"] = list(payload.keys())[:20]
        summary["preview"] = raw[:300] + "..."
        print(json.dumps(summary))
        return
    print(raw)


def format_tool_schema(tool: dict) -> str:
    """Format a single MCP tool schema into a compact, token-efficient summary."""
    name = tool.get("name", "<unnamed>")
    desc = " ".join(str(tool.get("description") or "").split())
    schema = tool.get("inputSchema") or {}
    props = schema.get("properties") if isinstance(schema, dict) else {}
    required = set(schema.get("required") or []) if isinstance(schema, dict) else set()
    params = []
    if isinstance(props, dict):
        for pname, spec in props.items():
            ptype = spec.get("type", "any") if isinstance(spec, dict) else "any"
            if isinstance(ptype, list):
                ptype = "|".join(str(x) for x in ptype)
            tag = "req" if pname in required else "opt"
            params.append(f"{pname}: {ptype} ({tag})")
    sig = f"{name}({', '.join(params)})"
    if desc:
        if len(desc) > 160:
            desc = desc[:157] + "..."
        return f"{sig}\n  {desc}"
    return sig


class QSimClient:
    """Reusable persistent MCP client for agent scripts (supports async job polling)."""

    def __init__(self, url: str | None = None, server_name: str | None = None):
        if url is None:
            servers = json.loads(os.environ.get("QIQC_MCP_SERVERS", "[]"))
            url = _select_server(servers, server_name)["url"]
        self.url = url
        self._transport_cm = None
        self._session_cm = None
        self.session = None

    async def __aenter__(self) -> QSimClient:
        client, ClientSession = _session_factory()
        transport_cm = client(self.url)
        streams = await transport_cm.__aenter__()
        self._transport_cm = transport_cm
        try:
            reader, writer = streams[0], streams[1]
            session_cm = ClientSession(reader, writer)
            self.session = await session_cm.__aenter__()
            self._session_cm = session_cm
            await self.session.initialize()
            return self
        except BaseException:
            await self.__aexit__(*sys.exc_info())
            raise

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        try:
            if self._session_cm is not None:
                await self._session_cm.__aexit__(exc_type, exc, tb)
        finally:
            if self._transport_cm is not None:
                await self._transport_cm.__aexit__(exc_type, exc, tb)
            self.session = None
            self._session_cm = None
            self._transport_cm = None
        return False

    async def list_tools(self) -> dict:
        result = await self.session.list_tools()
        return result.model_dump(mode="json")

    async def call_tool(
        self,
        name: str,
        arguments: dict | None = None,
        *,
        record_submission: bool = True,
    ) -> tuple[dict, bool]:
        result = await self.session.call_tool(name, arguments or {})
        payload = result.model_dump(mode="json")
        is_error = bool(getattr(result, "isError", False))
        if record_submission:
            _record_submission(name, is_error, payload=payload)
        return payload, is_error

    async def wait_job(
        self,
        job_id: str,
        *,
        poll_tool: str = "get_job_result",
        poll_interval: float = 0.2,
        timeout: float = 900.0,
    ) -> dict:
        deadline = time.monotonic() + timeout
        terminal_ok = {"complete", "completed", "succeeded", "done"}
        terminal_err = {"failed", "error", "cancelled", "canceled"}
        while True:
            payload, is_err = await self.call_tool(
                poll_tool, {"job_id": job_id}, record_submission=False
            )
            if is_err:
                raise RuntimeError(f"{poll_tool} returned error for {job_id}: {payload}")
            data = extract_tool_data(payload)
            if isinstance(data, str):
                data = json.loads(data)
            status = str(data.get("status", "")).lower() if isinstance(data, dict) else ""
            if status in terminal_ok:
                return resolve_result_artifact(data)
            if status in terminal_err:
                raise RuntimeError(f"job {job_id} ended with status={status!r}: {data}")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"timed out waiting for job {job_id} after {timeout:.1f}s")
            await asyncio.sleep(poll_interval)

    async def run_job(
        self,
        tool: str,
        arguments: dict | None = None,
        *,
        poll_tool: str = "get_job_result",
        poll_interval: float = 0.2,
        timeout: float = 900.0,
    ) -> dict:
        payload, is_err = await self.call_tool(tool, arguments or {}, record_submission=False)
        if is_err:
            raise RuntimeError(f"{tool} returned error: {payload}")
        started = extract_tool_data(payload)
        if isinstance(started, str):
            try:
                started = json.loads(started)
            except ValueError:
                return {"result": started}
        if isinstance(started, dict):
            status = str(started.get("status", "")).lower()
            if status in {"complete", "completed", "succeeded", "done"}:
                return resolve_result_artifact(started)
            if status in {"failed", "error", "cancelled", "canceled"}:
                raise RuntimeError(f"{tool} ended with status={status!r}: {started}")
            if started.get("job_id"):
                return await self.wait_job(
                    str(started["job_id"]),
                    poll_tool=poll_tool,
                    poll_interval=poll_interval,
                    timeout=timeout,
                )
            return resolve_result_artifact(started)
        return {"result": started}

    async def run_jobs_concurrent(
        self,
        steps: list[dict],
        *,
        max_concurrency: int = 8,
        poll_tool: str = "get_job_result",
        poll_interval: float = 0.2,
        timeout: float = 900.0,
    ) -> list[dict]:
        """Submit and poll independent async jobs with explicit job_id correlation."""
        sem = asyncio.Semaphore(max(1, int(max_concurrency)))

        async def _one(step: dict) -> dict:
            async with sem:
                return await self.run_job(
                    step["tool"],
                    step.get("arguments") or {},
                    poll_tool=poll_tool,
                    poll_interval=poll_interval,
                    timeout=timeout,
                )

        return list(await asyncio.gather(*(_one(step) for step in steps)))


async def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", help="MCP server name when multiple servers are configured")
    parser.add_argument("--out", help="Output JSONL path for batch mode (overrides QIQC_BATCH_OUT)")
    parser.add_argument(
        "--max-chars",
        type=int,
        default=None,
        help="Spill call/run-job stdout larger than N chars to a file (0 disables; default QIQC_MAX_STDOUT_CHARS or 16384)",
    )
    parser.add_argument("--poll-tool", default="get_job_result", help="Polling tool for run-job")
    parser.add_argument("--poll-interval", type=float, default=0.2, help="Polling interval (s) for run-job")
    parser.add_argument("--job-timeout", type=float, default=900.0, help="Job timeout (s) for run-job")
    parser.add_argument("action", choices=("list", "schema", "call", "batch", "run-job"))
    parser.add_argument("tool", nargs="?")
    parser.add_argument("arguments", nargs="?", default="{}")
    args = parser.parse_args(argv)

    servers = json.loads(os.environ.get("QIQC_MCP_SERVERS", "[]"))
    server = _select_server(servers, args.server, parser)
    if args.action in ("call", "batch", "run-job") and not args.tool:
        parser.error(args.action + " requires a tool name or a plan file")
    parameters = json.loads(args.arguments)
    if not isinstance(parameters, dict):
        parser.error("tool arguments must be a JSON object")
    plan = None
    if args.action == "batch":
        plan = _validate_plan(json.loads(pathlib.Path(args.tool).read_text()), parser)

    if args.max_chars is not None:
        max_chars = args.max_chars
    else:
        max_chars = int(os.environ.get("QIQC_MAX_STDOUT_CHARS", "16384"))

    rc = 0
    try:
        async with QSimClient(url=server["url"]) as client:
            if args.action == "list":
                print(json.dumps(await client.list_tools()))
            elif args.action == "schema":
                listed = await client.list_tools()
                tools = listed.get("tools") or []
                if args.tool:
                    tools = [t for t in tools if isinstance(t, dict) and t.get("name") == args.tool]
                    if not tools:
                        print(f"Tool {args.tool!r} not found", file=sys.stderr)
                        rc = 1
                for tool in tools:
                    if isinstance(tool, dict):
                        print(format_tool_schema(tool))
            elif args.action == "call":
                payload, is_err = await client.call_tool(args.tool, parameters)
                _emit_payload(payload, args.tool, max_chars)
                if is_err:
                    rc = 1
            elif args.action == "run-job":
                try:
                    res = await client.run_job(
                        args.tool,
                        parameters,
                        poll_tool=args.poll_tool,
                        poll_interval=args.poll_interval,
                        timeout=args.job_timeout,
                    )
                    _emit_payload(res, f"job_{args.tool}", max_chars)
                except Exception as exc:
                    print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
                    rc = 1
            elif args.action == "batch":
                out_path = pathlib.Path(
                    args.out or os.environ.get("QIQC_BATCH_OUT", "/tmp/qsim-batch.jsonl")
                )
                out_path.parent.mkdir(parents=True, exist_ok=True)
                failures = 0
                with out_path.open("w") as sink:
                    for idx, step in enumerate(plan):
                        tool_name = step["tool"]
                        try:
                            payload, failed = await client.call_tool(
                                tool_name, step.get("arguments") or {}
                            )
                        except Exception as exc:
                            failures += 1
                            err_text = f"{type(exc).__name__}: {exc}"
                            sink.write(
                                json.dumps({"tool": tool_name, "call": step, "error": err_text})
                                + "\n"
                            )
                            sink.flush()
                            print(f"{tool_name}: error ({err_text} -> {out_path})", flush=True)
                            if _is_fatal_transport_error(exc):
                                for rem in plan[idx + 1 :]:
                                    failures += 1
                                    rem_tool = rem["tool"]
                                    sink.write(
                                        json.dumps(
                                            {
                                                "tool": rem_tool,
                                                "call": rem,
                                                "skipped": True,
                                                "error": "skipped after transport disconnect",
                                            }
                                        )
                                        + "\n"
                                    )
                                    sink.flush()
                                    print(
                                        f"{rem_tool}: skipped (transport disconnected -> {out_path})",
                                        flush=True,
                                    )
                                break
                            continue
                        payload_json = json.dumps(payload)
                        sink.write(
                            json.dumps({"tool": tool_name, "call": step, "result": payload}) + "\n"
                        )
                        sink.flush()
                        failures += int(failed)
                        preview = _error_preview(payload) if failed else ""
                        detail = f": {preview}" if preview else ""
                        print(
                            f"{tool_name}: {'error' if failed else 'ok'} "
                            f"({len(payload_json)} B -> {out_path}){detail}",
                            flush=True,
                        )
                rc = 1 if failures else 0
    finally:
        status = format_budget_status()
        if status:
            print(status, file=sys.stderr, flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
