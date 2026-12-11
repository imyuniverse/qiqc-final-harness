# Changes relative to the Quantum-Harbor starter harness

## Added files

- `harness/cz_agent.py` — measured-in-situ solver for the tunable-coupler
  net-zero CZ task: square-step cryoscope fit of the flux-line settling
  poles, 2-D |11>-|02> chevron for alpha_2 and J, mirrored net-zero
  trajectory with rational-inverse predistortion, shot-measured
  conditional-phase loop to pi, verification, and submission through the
  task's own `submit_final_answer`.
- `harness/PLAYBOOK.md` — documentation of the solver's physics and
  acceptance checks.
- `harness/qlib.py` — zero-extra-dependency (`numpy`/`scipy`) quantum
  physics and numerical primitives library: operators (`paulis`,
  `boson_ops`, `transmon_hamiltonian`, `kron_all`, `embed_op`),
  dynamics & fidelity (`propagate_pwc`, `propagate_lindblad_rk4`,
  `state_fidelity`, `process_fidelity_subspace`), fitting & uncertainty
  (`ramsey_4proj_phase`, `fit_with_uncertainty`, `fit_damped_cosine`,
  `bootstrap_ci`), and budget/parallel helpers (`remaining_budget_s`,
  `budget_fraction`, `benchmark_and_map`).
- `tests/` — local pytest verification suite covering `cz_agent.py`,
  `qlib.py`, `qsim.py`, `runtime.py`, and `terminal.py`.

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
