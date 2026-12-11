"""Unit tests for harness/terminal.py."""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "harness"))

from terminal import successful_terminal


def test_codex_terminal_events():
    assert successful_terminal("codex", [{"type": "turn.completed"}])
    assert not successful_terminal("codex", [])
    assert not successful_terminal(
        "codex", [{"type": "turn.completed"}, {"type": "turn.failed"}]
    )
    assert not successful_terminal(
        "codex", [{"type": "turn.completed"}, {"type": "error"}]
    )


def test_deepseek_terminal_events():
    assert successful_terminal("deepseek-harness", [{"type": "final", "text": "done"}])
    assert not successful_terminal("deepseek-harness", [{"type": "final", "text": ""}])
    assert not successful_terminal(
        "deepseek-harness",
        [{"type": "final", "text": "done"}, {"type": "error", "message": "502"}],
    )


def test_pi_agent_terminal_events():
    assert successful_terminal(
        "pi-agent",
        [{"type": "agent_settled", "aborted": False, "message": {"stopReason": "stop"}}],
    )
    assert not successful_terminal(
        "pi-agent", [{"type": "agent_settled", "aborted": True}]
    )
    assert not successful_terminal(
        "pi-agent",
        [
            {"type": "agent_settled", "aborted": False},
            {"type": "turn", "messages": [{"stopReason": "error"}]},
        ],
    )
    assert not successful_terminal(
        "pi-agent",
        [
            {"type": "agent_settled", "aborted": False},
            {"type": "turn", "message": {"stopReason": "aborted"}},
        ],
    )


def test_unknown_runtime_returns_false():
    assert not successful_terminal("unknown", [{"type": "final", "text": "ok"}])
