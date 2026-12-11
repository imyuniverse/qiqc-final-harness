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


def test_runtime_budget_epochs_dynamic_cz_routing_and_tight_budget(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()

    # Stub dumps selected env vars + argv so we can verify exported epochs and prompt routing.
    script = bin_dir / "dsh"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        f"open({str(bin_dir / 'dsh.env.json')!r}, 'w').write(json.dumps({{\n"
        "  'start': os.environ.get('QIQC_START_EPOCH'),\n"
        "  'deadline': os.environ.get('QIQC_DEADLINE_EPOCH'),\n"
        "  'sublog': os.environ.get('QIQC_SUBMISSION_LOG'),\n"
        "  'prompt': sys.argv[-1],\n"
        "}))\n"
        "print(json.dumps({'type': 'final', 'text': 'done'}), flush=True)\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)

    # 1. Generic non-CZ task with 1800s budget -> no cz_agent.py, has qlib.py + tight-budget + concrete milestones
    env = _base_env(tmp_path, bin_dir)
    env["QIQC_AGENT_TIMEOUT"] = "1800"
    pathlib.Path(env["QIQC_TASK_INPUT"]).write_text("Estimate molecular ground state energy.\n")
    proc = subprocess.run(["sh", str(RUN_SH)], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    seen = json.loads((bin_dir / "dsh.env.json").read_text())
    assert float(seen["deadline"]) - float(seen["start"]) == pytest.approx(1800.0, abs=0.05)
    assert seen["sublog"].endswith("submissions.jsonl")
    assert "cz_agent.py" not in seen["prompt"]
    assert "qlib.py" in seen["prompt"]
    assert "Tight-budget numerical modeling discipline" in seen["prompt"]
    assert "1080s" in seen["prompt"] and "1260s" in seen["prompt"] and "1440s" in seen["prompt"]

    # 2. CZ task with 3600s budget -> injects cz_agent.py, omits tight-budget block
    env["QIQC_AGENT_TIMEOUT"] = "3600"
    pathlib.Path(env["QIQC_TASK_INPUT"]).write_text(
        "Calibrate the tunable_coupler_cz net-zero flux pulse with a cryoscope.\n"
    )
    proc2 = subprocess.run(["sh", str(RUN_SH)], env=env, capture_output=True, text=True)
    assert proc2.returncode == 0, proc2.stderr
    seen2 = json.loads((bin_dir / "dsh.env.json").read_text())
    assert "cz_agent.py" in seen2["prompt"]
    assert "Tight-budget numerical modeling discipline" not in seen2["prompt"]


def test_runtime_pi_reasoning_toggle(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    pi_run_sh = _stage_harness_copy(tmp_path, "pi")
    _make_stub_cli(
        bin_dir,
        "pi",
        [json.dumps({"type": "agent_settled", "aborted": False, "message": {"stopReason": "stop"}})],
    )
    env = _base_env(tmp_path, bin_dir)
    proc = subprocess.run(["sh", str(pi_run_sh)], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    cfg_default = json.loads((tmp_path / "state" / "pi-agent" / "models.json").read_text())
    assert cfg_default["providers"]["qiqc"]["models"][0]["reasoning"] is False

    env["QIQC_PI_REASONING"] = "1"
    proc2 = subprocess.run(["sh", str(pi_run_sh)], env=env, capture_output=True, text=True)
    assert proc2.returncode == 0, proc2.stderr
    cfg_on = json.loads((tmp_path / "state" / "pi-agent" / "models.json").read_text())
    assert cfg_on["providers"]["qiqc"]["models"][0]["reasoning"] is True


def test_runtime_submission_log_guards_trailing_provider_error(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    codex_run_sh = _stage_harness_copy(tmp_path, "codex")

    # Stub logs an accepted MCP submission during the run, then hits a provider turn.failed
    script = bin_dir / "codex"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, time\n"
        "if os.environ.get('WRITE_SUB') == '1':\n"
        "    with open(os.environ['QIQC_SUBMISSION_LOG'], 'a') as f:\n"
        "        f.write(json.dumps({'ts': time.time(), 'tool': 'submit_final_answer', 'ok': True}) + '\\n')\n"
        "print(json.dumps({'type': 'turn.failed', 'message': 'gateway 502'}), flush=True)\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)

    env = _base_env(tmp_path, bin_dir)
    # Without submission log entry -> infrastructure failure (exit 1)
    env["WRITE_SUB"] = "0"
    stale_log = tmp_path / "state" / "codex" / "submissions.jsonl"
    stale_log.parent.mkdir(parents=True, exist_ok=True)
    stale_log.write_text(json.dumps({"ts": 100.0, "tool": "submit_old", "ok": True}) + "\n")
    proc_fail = subprocess.run(["sh", str(codex_run_sh)], env=env, capture_output=True, text=True)
    assert proc_fail.returncode == 1

    # With a fresh accepted final submission during this run -> exit 0 so verifier scores it
    env["WRITE_SUB"] = "1"
    proc_ok = subprocess.run(["sh", str(codex_run_sh)], env=env, capture_output=True, text=True)
    assert proc_ok.returncode == 0, proc_ok.stderr
    assert "Accepted MCP submission was logged" in proc_ok.stderr


def test_runtime_submit_job_does_not_mask_provider_error(tmp_path):
    """P0 regression: calling submit_job via qsim followed by provider 502 error must exit 1."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "dsh"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys, time\n"
        f"sys.path.insert(0, {str(REPO_ROOT / 'harness')!r})\n"
        "import qsim\n"
        "# Even if qsim._record_submission is invoked for submit_job with a job_id payload,\n"
        "# it must not write a final submission record.\n"
        "qsim._record_submission('submit_job', False, {'content': [{'type': 'text', 'text': json.dumps({'job_id': 'j1'})}]})\n"
        "# Even if a legacy/external caller wrote a submit_job entry directly to the log,\n"
        "# runtime._has_accepted_submission must reject non-final submission tool names.\n"
        "with open(os.environ['QIQC_SUBMISSION_LOG'], 'a') as f:\n"
        "    f.write(json.dumps({'ts': time.time(), 'tool': 'submit_job', 'ok': True}) + '\\n')\n"
        "print(json.dumps({'type': 'error', 'message': '502'}), flush=True)\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)

    env = _base_env(tmp_path, bin_dir)
    proc = subprocess.run(["sh", str(RUN_SH)], env=env, capture_output=True, text=True)
    assert proc.returncode == 1
    assert "model/provider error" in proc.stderr


