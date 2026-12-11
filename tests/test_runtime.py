"""End-to-end tests for harness/runtime.py and adapter/run.sh using stub CLIs."""

import json
import os
import pathlib
import stat
import subprocess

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

    # Token must be referenced by env var name, never written literally into config.
    cfg_path = tmp_path / "state" / "deepseek-harness" / "profiles" / "headless" / "cordis.patch.yml"
    cfg_text = cfg_path.read_text()
    assert "secret-test-token" not in cfg_text
    cfg = json.loads(cfg_text)
    provider = cfg[1]["config"]["providers"]["qiqc"]
    assert provider["baseURL"] == "https://gateway.test/v1"
    assert provider["apiKeyEnv"] == "QIQC_MODEL_TOKEN"

    # Prompt passed to CLI should contain task statement, qsim helper, and budget table.
    argv = json.loads((bin_dir / "dsh.argv.json").read_text())
    prompt = argv[-1]
    assert "Solve the test quantum task." in prompt
    assert "qsim.py" in prompt
    assert "60 second budget" in prompt


def test_runtime_deepseek_final_before_provider_error_scores_scientifically(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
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


def test_runtime_deepseek_provider_error_without_final_fails_infra(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _make_stub_cli(
        bin_dir,
        "dsh",
        [json.dumps({"type": "error", "message": "upstream 503"})],
    )

    env = _base_env(tmp_path, bin_dir)
    proc = subprocess.run(["sh", str(RUN_SH)], env=env, capture_output=True, text=True)
    assert proc.returncode == 1
    assert "model/provider error" in proc.stderr


def test_runtime_missing_or_invalid_timeout_fails_cleanly(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _make_stub_cli(bin_dir, "dsh", [json.dumps({"type": "final", "text": "ok"})])

    env = _base_env(tmp_path, bin_dir)
    del env["QIQC_AGENT_TIMEOUT"]
    proc = subprocess.run(["sh", str(RUN_SH)], env=env, capture_output=True, text=True)
    assert proc.returncode != 0
    assert "QIQC_AGENT_TIMEOUT is required" in proc.stderr

    env["QIQC_AGENT_TIMEOUT"] = "-5"
    proc2 = subprocess.run(["sh", str(RUN_SH)], env=env, capture_output=True, text=True)
    assert proc2.returncode != 0
    assert "positive number" in proc2.stderr
