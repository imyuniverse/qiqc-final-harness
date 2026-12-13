# Changes relative to the Quantum-Harbor starter harness

## Added files

- `harness/cz_agent.py` — measured-in-situ solver for the tunable-coupler
  net-zero CZ task: square-step cryoscope fit of the flux-line settling
  poles, 2-D |11>-|02> chevron for alpha_2 and J, mirrored net-zero
  trajectory with rational-inverse predistortion, adaptive multi-profile
  pulse recovery (DAC pre-flight + physics-guided `_design_recovery_profiles`
  using the two-level `_predict_two_level_cz` leakage model, static
  `PULSE_PROFILES` as last resort, on saturation/leakage failure), shot-measured conditional-phase loop to pi, verification,
  and submission through the task's own `submit_final_answer`.
- `harness/PLAYBOOK.md` — documentation of the solver's physics and
  acceptance checks.
- `harness/qlib.py` — zero-extra-dependency (`numpy`/`scipy`) quantum
  physics and numerical primitives library: dense & sparse operators
  (`paulis`, `boson_ops`, `transmon_hamiltonian`, `kron_all`, `embed_op`,
  `sparse_paulis`, `sparse_boson_ops`, `sparse_kron_all`,
  `sparse_embed_op`, `ground_state_sparse`), dynamics & fidelity
  (`propagate_pwc`, `propagate_sparse_pwc`, `propagate_lindblad_rk4`,
  `propagate_lindblad_adaptive`, `state_fidelity`,
  `process_fidelity_subspace`), quantum channels & QPT (`kraus_to_choi`,
  `apply_choi`, `choi_to_ptm`, `process_fidelity_choi`,
  `project_choi_cptp`, `reconstruct_choi_qpt`), fitting & uncertainty
  (`ramsey_4proj_phase`, `fit_with_uncertainty`, `fit_damped_cosine`,
  `bootstrap_ci`), and budget/parallel helpers (`remaining_budget_s`,
  `budget_fraction`, `benchmark_and_map`).
- `scripts/package_harness.py` — deterministic runtime ZIP packager and
  verifier that refuses to overwrite frozen `v1.0.0` artifacts.
- `.github/workflows/ci.yml` — GitHub Actions CI testing MCP 1.x/2.x
  matrix, `ruff`, `pytest`, `v1.0.0` archive integrity, and deterministic
  packaging.
- `tests/` — local pytest verification suite covering `cz_agent.py`,
  `qlib.py`, `qsim.py`, `runtime.py`, `terminal.py`, and
  `package_harness.py`.

## Modified files

### `harness/runtime.py`

- Dynamic task-facing prompt routing: injects the `cz_agent.py` solver
  guidance only for tunable-coupler net-zero CZ tasks, and exposes the
  compact `qlib.py` toolkit index to all runtimes.
- Live wall-clock budget awareness: exports `QIQC_START_EPOCH`,
  `QIQC_DEADLINE_EPOCH`, and `QIQC_SUBMISSION_LOG`; injects concrete
  second milestones (`50%/60%/65%/70%/80%`) and tight-budget (`<=2400s`)
  numerical-modeling discipline (benchmark one evaluation first,
  vectorize/parallelize, submit an early baseline).
- Terminal-event and submission-log handling: a DeepSeek run that
  already emitted `final` before an `error`, or any runtime with an
  accepted MCP submission recorded in `QIQC_SUBMISSION_LOG`, is not
  converted into an infrastructure failure by a trailing provider error.
- Optional `QIQC_PI_REASONING` toggle for `pi-agent` (default `False`).
- Prompt guidance for `qsim.py` (`schema`, `call`, `run-job`, `batch`,
  stdout spillover guard, and live `[budget]` stderr clock).

### `harness/qsim.py`

- New `schema [TOOL_NAME]` action for token-efficient tool signature
  inspection.
- New `run-job TOOL 'JSON'` action and reusable async `QSimClient`
  (persistent session, `wait_job`, `run_job`, `run_jobs_concurrent`, and
  automatic `/qsim_logs` `result_artifact` resolution).
- New `batch` action with upfront plan validation and fatal transport
  disconnect handling (marking remaining steps skipped).
- Automatic stdout spillover guard (`--max-chars` /
  `QIQC_MAX_STDOUT_CHARS`, default 16 KB -> `QIQC_OUT_DIR`), live
  `[budget]` status line on `stderr`, and `QIQC_SUBMISSION_LOG` tracking
  for accepted final-answer submission calls (excluding async job/circuit
  launchers such as `submit_job` and `run-job`).
- Supports both MCP Python SDK 1.x (3-tuple) and 2.x (2-tuple) streams.

### `harness.json`

- `runtime` set to `deepseek`.
- Added `name` and `description`.

## Unchanged upstream files

`adapter/run.sh`, `harness/terminal.py`, `harness/README.md`.
