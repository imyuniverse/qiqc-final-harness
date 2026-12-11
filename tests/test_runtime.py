"""End-to-end tests for harness/runtime.py and adapter/run.sh using stub CLIs."""

import json
import os
import pathlib
import shutil
import stat
import subprocess

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
RUN_SH = REPO_ROOT / "adapter" / "run.sh"


def _make_stub_cli(bin_dir: pathlib.Path, name: str, lines: list[str], exit_code: int = 0) -> None:
    script = bin_dir / name
    body = ["#!/usr/bin/env python3", "import json, sys"]
    body.append("argv_log = " + repr(str(bin_dir / f"{name}.argv.json")))
    body.append("open(argv_log, 'w').write(json.dumps(sys.argv[1:]))")
    for line in lines:
        body.append(f"print({line!r}, flush=True)")
    body.append(f"raise SystemExit({exit_code})")
    script.write_text("\n".join(body) + "\n")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)


def _base_env(tmp_path: pathlib.Path, bin_dir: pathlib.Path) -> dict[str, str]:
    task_file = tmp_path / "task.md"
    task_file.write_text("Solve the test quantum task.\n")
    env = os.environ.copy()
    for inherited in ("CODEX_HOME", "DSH_HOME", "PI_CODING_AGENT_DIR"):
        env.pop(inherited, None)
    env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
    env["QIQC_TASK_INPUT"] = str(task_file)
    env["QIQC_MODEL_URL"] = "https://gateway.test/v1/chat/completions"
    env["QIQC_MODEL_TOKEN"] = "secret-test-token"
    env["QIQC_MODEL"] = "deepseek-v4"
    env["QIQC_AGENT_TIMEOUT"] = "60"
    env["QIQC_RUNTIME_STATE"] = str(tmp_path / "state")
    env["QIQC_OUTPUT"] = str(tmp_path / "out" / "answer.txt")
    env["QIQC_TRAJECTORY"] = str(tmp_path / "out" / "trajectory.jsonl")
    env["QIQC_MCP_SERVERS"] = json.dumps(
        [{"name": "qsim", "transport": "streamable-http", "url": "http://127.0.0.1:9999/mcp"}]
    )
    return env


def _stage_harness_copy(tmp_path: pathlib.Path, runtime_name: str) -> pathlib.Path:
    root = tmp_path / f"repo_{runtime_name}"
    shutil.copytree(REPO_ROOT / "adapter", root / "adapter")
    shutil.copytree(REPO_ROOT / "harness", root / "harness")
    (root / "harness.json").write_text(json.dumps({"runtime": runtime_name}) + "\n")
    return root / "adapter" / "run.sh"


def test_runtime_deepseek_happy_path(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _make_stub_cli(bin_dir, "dsh", [json.dumps({"type": "final", "text": "submitted"})])

    env = _base_env(tmp_path, bin_dir)
    proc = subprocess.run(["sh", str(RUN_SH)], env=env, capture_output=True, text=True)

    assert proc.returncode == 0, proc.stderr
    out_data = json.loads(pathlib.Path(env["QIQC_OUTPUT"]).read_text())
    assert out_data["exit_code"] == 0
    assert out_data["trajectory"] == env["QIQC_TRAJECTORY"]

    cfg_path = tmp_path / "state" / "deepseek-harness" / "profiles" / "headless" / "cordis.patch.yml"
    cfg_text = cfg_path.read_text()
    assert "secret-test-token" not in cfg_text
    cfg = json.loads(cfg_text)
    provider = cfg[1]["config"]["providers"]["qiqc"]
    assert provider["baseURL"] == "https://gateway.test/v1"
    assert provider["apiKeyEnv"] == "QIQC_MODEL_TOKEN"

    argv = json.loads((bin_dir / "dsh.argv.json").read_text())
    prompt = argv[-1]
    assert "Solve the test quantum task." in prompt
    assert "qsim.py" in prompt
    assert "60 second budget" in prompt


def test_runtime_deepseek_event_order_final_vs_error(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()

    # Final BEFORE trailing provider error -> scientific outcome scored (exit 0)
    _make_stub_cli(
        bin_dir,
        "dsh",
        [
            json.dumps({"type": "final", "text": "done"}),
            json.dumps({"type": "error", "message": "gateway 502 after finish"}),
        ],
    )
    env = _base_env(tmp_path, bin_dir)
    proc = subprocess.run(["sh", str(RUN_SH)], env=env, capture_output=True, text=True)
    assert proc.returncode == 0
    assert "reached final before a provider error" in proc.stderr

    # Codex P2#4 counterexample: error BEFORE final -> infrastructure failure (exit 1)
    _make_stub_cli(
        bin_dir,
        "dsh",
        [
            json.dumps({"type": "error", "message": "upstream 503 mid-run"}),
            json.dumps({"type": "final", "text": "partial"}),
        ],
    )
    proc2 = subprocess.run(["sh", str(RUN_SH)], env=env, capture_output=True, text=True)
    assert proc2.returncode == 1
    assert "model/provider error" in proc2.stderr


def test_runtime_deepseek_provider_error_without_final_fails_infra(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _make_stub_cli(bin_dir, "dsh", [json.dumps({"type": "error", "message": "upstream 503"})])

    env = _base_env(tmp_path, bin_dir)
    proc = subprocess.run(["sh", str(RUN_SH)], env=env, capture_output=True, text=True)
    assert proc.returncode == 1
    assert "model/provider error" in proc.stderr


@pytest.mark.parametrize("bad_timeout", [None, "", "-5", "0", "nan", "inf", "-inf", "1e999", "abc"])
def test_runtime_invalid_or_non_finite_timeout_rejected(tmp_path, bad_timeout):
    """Codex P1#7 counterexample: nan, inf, 1e999 and non-positive timeouts must fail cleanly."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _make_stub_cli(bin_dir, "dsh", [json.dumps({"type": "final", "text": "ok"})])

    env = _base_env(tmp_path, bin_dir)
    if bad_timeout is None:
        del env["QIQC_AGENT_TIMEOUT"]
    else:
        env["QIQC_AGENT_TIMEOUT"] = bad_timeout
    proc = subprocess.run(["sh", str(RUN_SH)], env=env, capture_output=True, text=True)
    assert proc.returncode != 0
    assert not (bin_dir / "dsh.argv.json").exists()


def test_runtime_codex_and_pi_agent_end_to_end(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()

    # Codex stub
    codex_run_sh = _stage_harness_copy(tmp_path, "codex")
    _make_stub_cli(bin_dir, "codex", [json.dumps({"type": "turn.completed"})])
    env_c = _base_env(tmp_path, bin_dir)
    proc_c = subprocess.run(["sh", str(codex_run_sh)], env=env_c, capture_output=True, text=True)
    assert proc_c.returncode == 0, proc_c.stderr
    cfg_toml = (tmp_path / "state" / "codex" / "config.toml").read_text()
    assert "secret-test-token" not in cfg_toml
    assert 'mcp_servers."qsim"' in cfg_toml

    # Pi-agent stub (happy path + aborted error path)
    pi_run_sh = _stage_harness_copy(tmp_path, "pi")
    _make_stub_cli(
        bin_dir,
        "pi",
        [json.dumps({"type": "agent_settled", "aborted": False, "message": {"stopReason": "stop"}})],
    )
    env_p = _base_env(tmp_path, bin_dir)
    proc_p = subprocess.run(["sh", str(pi_run_sh)], env=env_p, capture_output=True, text=True)
    assert proc_p.returncode == 0, proc_p.stderr

    _make_stub_cli(
        bin_dir,
        "pi",
        [json.dumps({"type": "turn", "message": {"stopReason": "error"}})],
    )
    proc_p_err = subprocess.run(["sh", str(pi_run_sh)], env=env_p, capture_output=True, text=True)
    assert proc_p_err.returncode == 1
