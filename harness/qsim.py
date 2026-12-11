#!/usr/bin/env python3
"""Agent-side access to the original task's MCP service; no proxy or scorer."""

import argparse
import asyncio
import json
import os
import pathlib


def _session_factory():
    from mcp import ClientSession

    try:  # newer mcp 1.x / 2.x export streamable_http_client (returns 2- or 3-tuple)
        from mcp.client.streamable_http import streamable_http_client as client
    except ImportError:  # older mcp 1.x
        from mcp.client.streamable_http import streamablehttp_client as client

    return client, ClientSession


def _select_server(servers: list[dict], name: str | None, parser: argparse.ArgumentParser) -> dict:
    if not isinstance(servers, list):
        parser.error("QIQC_MCP_SERVERS must be a JSON array")
    if name:
        matches = [s for s in servers if isinstance(s, dict) and s.get("name") == name]
        if len(matches) != 1:
            available = ", ".join(
                str(s.get("name", "<unnamed>")) if isinstance(s, dict) else "<invalid>"
                for s in servers
            ) or "(none)"
            parser.error(f"MCP server {name!r} not found (available: {available})")
        server = matches[0]
    else:
        if len(servers) != 1 or not isinstance(servers[0], dict):
            available = ", ".join(
                str(s.get("name", "<unnamed>")) if isinstance(s, dict) else "<invalid>"
                for s in servers
            ) or "(none)"
            parser.error(
                f"Expected one task MCP service from the runner (found {len(servers)}: {available}); "
                "pass --server NAME to select one"
            )
        server = servers[0]
    if server.get("transport") != "streamable-http" or not server.get("url"):
        parser.error("Selected MCP service must use streamable-http transport with a url")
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
    # MCP SDK McpError carries ErrorData(code=CONNECTION_CLOSED == -32000).
    err_data = getattr(exc, "error", None)
    if getattr(err_data, "code", None) == -32000:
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


async def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", help="MCP server name when multiple servers are configured")
    parser.add_argument("--out", help="Output JSONL path for batch mode (overrides QIQC_BATCH_OUT)")
    parser.add_argument("action", choices=("list", "call", "batch"))
    parser.add_argument("tool", nargs="?")
    parser.add_argument("arguments", nargs="?", default="{}")
    args = parser.parse_args(argv)
    servers = json.loads(os.environ.get("QIQC_MCP_SERVERS", "[]"))
    server = _select_server(servers, args.server, parser)
    if args.action in ("call", "batch") and not args.tool:
        parser.error(args.action + " requires a tool name or a plan file")
    parameters = json.loads(args.arguments)
    if not isinstance(parameters, dict):
        parser.error("tool arguments must be a JSON object")
    plan = None
    if args.action == "batch":
        plan = _validate_plan(json.loads(pathlib.Path(args.tool).read_text()), parser)

    client, ClientSession = _session_factory()
    async with client(server["url"]) as streams:
        reader, writer = streams[0], streams[1]
        async with ClientSession(reader, writer) as session:
            await session.initialize()
            if args.action == "batch":
                # One connection for a whole plan; payloads go to a file so the
                # transcript keeps only short summaries.
                out_path = pathlib.Path(
                    args.out or os.environ.get("QIQC_BATCH_OUT", "/tmp/qsim-batch.jsonl")
                )
                out_path.parent.mkdir(parents=True, exist_ok=True)
                failures = 0
                with out_path.open("w") as sink:
                    for idx, step in enumerate(plan):
                        tool_name = step["tool"]
                        try:
                            result = await session.call_tool(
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
                        payload = result.model_dump(mode="json")
                        payload_json = json.dumps(payload)
                        sink.write(
                            json.dumps({"tool": tool_name, "call": step, "result": payload}) + "\n"
                        )
                        sink.flush()
                        failed = bool(getattr(result, "isError", False))
                        failures += int(failed)
                        preview = _error_preview(payload) if failed else ""
                        detail = f": {preview}" if preview else ""
                        print(
                            f"{tool_name}: {'error' if failed else 'ok'} "
                            f"({len(payload_json)} B -> {out_path}){detail}",
                            flush=True,
                        )
                return 1 if failures else 0
            result = (await session.list_tools() if args.action == "list"
                      else await session.call_tool(args.tool, parameters))
            print(json.dumps(result.model_dump(mode="json")))
            if getattr(result, "isError", False):
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
