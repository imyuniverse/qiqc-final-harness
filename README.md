# qiqc-final-harness

QIQC Challenge 2026 final submission harness.
Team **Universal** · entrant **Ma Yuzhe**.

Full evaluation: **26 / 39 tasks**, average 3356 s per task.
Public tasks: 3 / 5 (logical CNOT decoder, Hamiltonian learning, net-zero CZ).

The evaluated archive is frozen in `artifacts/` and tagged at `v1.0.0` (every
runtime file in `v1.0.0` is byte-identical to the archive; check it via
`git checkout v1.0.0 && shasum -a 256 -c SHA256SUMS.txt`). Subsequent commits
beyond `v1.0.0` contain post-competition bug fixes and local tests. See
[SUBMISSION.md](SUBMISSION.md) for the archive SHA-256 and inventory.

## Design

The harness has two layers.

**General layer** — identical for every task. `harness/runtime.py` builds the
task prompt (dynamically routing the CZ solver only to CZ tasks, injecting live
`QIQC_START_EPOCH`/`QIQC_DEADLINE_EPOCH` budget clocks and tight-budget
numerical-modeling milestones, and protecting accepted MCP submissions against
trailing provider errors), launches the native CLI named by `harness.json`, and
enforces the wall-clock budget. `harness/qsim.py` gives the agent a small client
for the task's MCP service (`list`, `schema`, `call`, `run-job`, `batch`, plus
persistent `QSimClient`, automatic stdout spillover guard, `/qsim_logs` artifact
resolution, and live stderr budget status). `harness/qlib.py` provides a pure
`numpy`/`scipy` quantum physics and numerical fitting toolkit (dense & sparse
operators/ground states, PWC/sparse PWC & fixed/adaptive Lindblad propagators,
Choi/PTM/QPT channels, subspace fidelity, 4-projection Ramsey uncertainty,
separable damped-cosine fitting, bootstrap CIs, and benchmarked parallel map).

**Solver layer** — task-specific physics. Only one task has a dedicated
solver: `harness/cz_agent.py`, a measured-in-situ chain for the
tunable-coupler net-zero CZ task (cryoscope fit of the flux-line settling,
|11>-|02> chevron for the coupling, mirrored net-zero trajectory with
rational-inverse predistortion, adaptive multi-profile pulse recovery on DAC
saturation or leakage failure, shot-measured conditional-phase loop to pi,
verification, submission). `harness/PLAYBOOK.md` documents the physics.

Everything else runs on the general agent. That split is why failures are
diagnosable: a task either lacks a solver, or the delivery layer lost the
answer.

## Layout

```
adapter/run.sh                entrypoint (executes harness/runtime.py)
harness.json                  runtime selector (deepseek)
harness/runtime.py            prompt assembly, live budget injection, CLI launch, submission guards
harness/qsim.py               MCP client: list / schema / call / run-job / batch + QSimClient
harness/qlib.py               reusable numpy/scipy dense/sparse dynamics, Lindblad, QPT, fitting & budget
harness/cz_agent.py           net-zero CZ solver with adaptive multi-profile pulse recovery
harness/terminal.py           terminal-event validation for the native CLI
harness/PLAYBOOK.md           physics and acceptance checks of the CZ solver
scripts/package_harness.py    deterministic v2 archive builder & verifier (protects frozen v1.0.0)
.github/workflows/ci.yml      CI matrix (MCP 1.x/2.x, ruff, pytest, v1.0.0 archive integrity)
tests/                        local mock, physics, and packaging test suite (pytest)
artifacts/                    the frozen archive that was evaluated (19,831 bytes)
SUBMISSION.md                 checksum and inventory of that archive
SHA256SUMS.txt                machine-checkable checksums of the archive and tree
BUILD.md                      requirements, entrypoint, environment contract, packaging
CHANGES.md                    differences from the upstream starter harness
NOTICE                        licensing: AGPL-3.0-only plus upstream MIT retention
LICENSE                       AGPL-3.0 full text
```

## Running

See [BUILD.md](BUILD.md). There is no compile step; the entrypoint is
`sh adapter/run.sh` and the platform supplies the environment variables.

## License

Team additions and modifications are released under **AGPL-3.0-only**
(see `LICENSE`). Files derived from the MIT-licensed Quantum-Harbor starter
harness keep their original MIT terms and are not relicensed; the split is
described in `NOTICE`.

## Note on evaluation data

This repository contains no hidden task materials and no private evaluation
records.
