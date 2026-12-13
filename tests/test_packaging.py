"""Tests for scripts/package_harness.py deterministic packaging and frozen-artifact guards."""

import json
import pathlib
import stat
import sys
import zipfile

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import package_harness


def test_package_harness_deterministic_verified_and_sha256_manifest(tmp_path, capsys):
    out1 = tmp_path / "build1.zip"
    out2 = tmp_path / "build2.zip"
    sha_file = tmp_path / "SHA256SUMS.v2.txt"

    rc1 = package_harness.main(["--out", str(out1), "--sha256", str(sha_file), "--verify"])
    assert rc1 == 0
    summary1 = json.loads(capsys.readouterr().out)
    assert summary1["verified"] is True
    assert summary1["member_count"] == len(package_harness.RUNTIME_MEMBERS)

    rc2 = package_harness.main(["--out", str(out2), "--verify"])
    assert rc2 == 0
    summary2 = json.loads(capsys.readouterr().out)

    # Bit-for-bit deterministic archives
    assert out1.read_bytes() == out2.read_bytes()
    assert summary1["sha256"] == summary2["sha256"]

    # Check archive contents, permissions, and manifest digests
    with zipfile.ZipFile(out1, "r") as zf:
        assert sorted(zf.namelist()) == sorted(package_harness.RUNTIME_MEMBERS)
        run_info = zf.getinfo("adapter/run.sh")
        assert (run_info.external_attr >> 16) & stat.S_IXUSR
        assert zf.read("harness/qlib.py") == (REPO_ROOT / "harness" / "qlib.py").read_bytes()

    lines = sha_file.read_text().strip().splitlines()
    assert len(lines) == 1 + len(package_harness.RUNTIME_MEMBERS)
    assert lines[0].startswith(summary1["sha256"] + "  ")
    for line in lines[1:]:
        digest, rel = line.split("  ", 1)
        assert package_harness.sha256_file(REPO_ROOT / rel) == digest


def test_package_harness_refuses_to_overwrite_frozen_v1_artifacts(tmp_path):
    frozen_zip = REPO_ROOT / "artifacts" / "qiqc-final-deepseek.zip"
    frozen_sha = REPO_ROOT / "SHA256SUMS.txt"

    with pytest.raises(SystemExit, match="Refusing to overwrite frozen competition artifact"):
        package_harness.main(["--out", str(frozen_zip)])

    with pytest.raises(SystemExit, match="Refusing to overwrite frozen competition artifact"):
        package_harness.main(["--out", str(tmp_path / "ok.zip"), "--sha256", str(frozen_sha)])
