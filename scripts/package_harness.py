#!/usr/bin/env python3
"""Build a deterministic QIQC runtime submission archive without touching frozen v1.0.0 artifacts.

Usage:
    python3 scripts/package_harness.py --out dist/qiqc-harness-v2.zip --sha256 dist/SHA256SUMS.txt --verify
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import stat
import zipfile

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

RUNTIME_MEMBERS: tuple[str, ...] = (
    "adapter/run.sh",
    "harness.json",
    "harness/PLAYBOOK.md",
    "harness/README.md",
    "harness/cz_agent.py",
    "harness/qlib.py",
    "harness/qsim.py",
    "harness/runtime.py",
    "harness/terminal.py",
)

PROTECTED_PATHS: tuple[pathlib.Path, ...] = (
    (REPO_ROOT / "artifacts" / "qiqc-final-deepseek.zip").resolve(),
    (REPO_ROOT / "SHA256SUMS.txt").resolve(),
)

FIXED_ZIP_TIME = (2026, 1, 1, 0, 0, 0)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    return sha256_bytes(path.read_bytes())


def _guard_protected(target: pathlib.Path) -> None:
    resolved = target.resolve()
    for protected in PROTECTED_PATHS:
        if resolved == protected:
            raise SystemExit(
                f"Refusing to overwrite frozen competition artifact: {protected}"
            )


def build_archive(
    out_path: pathlib.Path,
    *,
    root: pathlib.Path = REPO_ROOT,
    members: tuple[str, ...] = RUNTIME_MEMBERS,
) -> dict:
    """Create a deterministic ZIP archive of the runtime harness files."""
    _guard_protected(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Validate manifest JSON and member presence upfront.
    manifest_path = root / "harness.json"
    manifest = json.loads(manifest_path.read_text())
    if not isinstance(manifest, dict) or not (
        manifest.get("runtime") or manifest.get("adapter")
    ):
        raise ValueError("harness.json must specify 'runtime' (or legacy 'adapter')")

    member_hashes: dict[str, str] = {}
    with zipfile.ZipFile(
        out_path,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
    ) as zf:
        for rel in sorted(members):
            src = root / rel
            if not src.is_file():
                raise FileNotFoundError(f"Missing required runtime file: {src}")
            data = src.read_bytes()
            member_hashes[rel] = sha256_bytes(data)

            info = zipfile.ZipInfo(filename=rel, date_time=FIXED_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3  # Unix
            src_mode = src.stat().st_mode
            is_exec = bool(src_mode & stat.S_IXUSR) or rel == "adapter/run.sh"
            perm = 0o755 if is_exec else 0o644
            info.external_attr = (stat.S_IFREG | perm) << 16
            zf.writestr(info, data)

    archive_hash = sha256_file(out_path)
    return {
        "archive": str(out_path),
        "bytes": out_path.stat().st_size,
        "sha256": archive_hash,
        "members": member_hashes,
    }


def verify_archive(
    archive_path: pathlib.Path,
    *,
    root: pathlib.Path = REPO_ROOT,
    members: tuple[str, ...] = RUNTIME_MEMBERS,
) -> None:
    """Verify archive member list, byte-for-byte identity with tree, and adapter/run.sh mode."""
    expected = sorted(members)
    with zipfile.ZipFile(archive_path, mode="r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupt ZIP member: {bad}")
        actual = sorted(zf.namelist())
        if actual != expected:
            raise RuntimeError(f"Archive member mismatch: expected {expected}, got {actual}")
        for rel in expected:
            zbytes = zf.read(rel)
            tbytes = (root / rel).read_bytes()
            if zbytes != tbytes:
                raise RuntimeError(f"Byte mismatch for archive member: {rel}")
        run_info = zf.getinfo("adapter/run.sh")
        run_mode = (run_info.external_attr >> 16) & 0o777
        if not (run_mode & stat.S_IXUSR):
            raise RuntimeError(
                f"adapter/run.sh inside archive is not executable (mode={oct(run_mode)})"
            )
        manifest = json.loads(zf.read("harness.json").decode("utf-8"))
        if not isinstance(manifest, dict) or not (
            manifest.get("runtime") or manifest.get("adapter")
        ):
            raise RuntimeError("Invalid harness.json inside archive")


def write_sha256_manifest(sha_path: pathlib.Path, report: dict, archive_label: str) -> None:
    _guard_protected(sha_path)
    sha_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{report['sha256']}  {archive_label}"]
    for rel, digest in sorted(report["members"].items()):
        lines.append(f"{digest}  {rel}")
    sha_path.write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        required=True,
        help="Destination ZIP archive path (frozen competition artifacts are protected)",
    )
    parser.add_argument(
        "--sha256",
        help="Optional output path for shasum-compatible SHA-256 manifest",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Re-open and verify archive byte-identity and permissions after building",
    )
    args = parser.parse_args(argv)

    out_path = pathlib.Path(args.out)
    report = build_archive(out_path)
    if args.verify:
        verify_archive(out_path)
    if args.sha256:
        try:
            label = str(out_path.resolve().relative_to(REPO_ROOT))
        except ValueError:
            label = out_path.name
        write_sha256_manifest(pathlib.Path(args.sha256), report, label)
    print(
        json.dumps(
            {
                "archive": report["archive"],
                "bytes": report["bytes"],
                "sha256": report["sha256"],
                "member_count": len(report["members"]),
                "verified": bool(args.verify),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
