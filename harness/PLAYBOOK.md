# Net-zero CZ solver — what it does and what it measured

`cz_agent.py` is a measured-in-situ solver for the tunable-coupler CZ task. It talks
to the task's own MCP service (the URL the runner puts in `QIQC_MCP_SERVERS`) and
assumes nothing about the device: every value in the answer is measured on the
current cooldown, the same way a lab would.

Run the whole campaign:

```sh
python3 harness/cz_agent.py all
```

Stages can be re-run alone (`idle`, `cryo`, `chevron`, `rabi`, `tune`, `verify`,
`submit`); each writes its raw data to `$QIQC_CZ_STATE` (default `/tmp/qiqc-cz`),
so a later stage reuses earlier measurements instead of re-spending shots.

## Stage 1 — coupler decoupling null (`idle`)

Static-ZZ Ramsey: q1 in `|+>`, q2 in `|0>` or `|1>`, a 2 µs idle, four projections
per branch. Scan the coupler flux over [0.245, 0.290], refine the highest-SNR
zero crossing(s) on the signed ZZ curve (with a signed quadratic fallback if ZZ
does not change sign), and confirm the refined bias with a measurement. This
directly constrains the bias where static ZZ (`zeta`) vanishes (the idle parking
spot; `J_eff = 0` is implied by the coupler model rather than measured separately).

## Stage 2 — flux-line settling (`cryo`)

Square-step cryoscope on the quadratic sweet-spot arc: q1 in `|+>`, N samples of
0.20 Φ₀, then `ry(+π/2)` / `rx(+π/2)`; dense consecutive samples (`N = 1…20/30/40`
depending on `QIQC_AGENT_TIMEOUT`) plus a sparse tail extending to `N ≈ 160`
(`~64 ns`) so both fast and slow poles remain identifiable even under 600 s budgets.
A least-squares circle fit on the two quadratures fixes the readout center
(falling back to the mean on degenerate arcs, while rejecting zero-visibility data),
slope-extrapolated unwrapping recovers `θ(N)` across the sparse tail, and a
separable non-linear least squares fits two discrete first-order poles

    s[n] = 1 - Σ_k A_k (1 - α_k)^n ,  α_k = Δt / (τ_k + Δt),  Δt = 0.4 ns

with the model weight pinned to one (the transient is linear in `A_k`, so a free
weight is degenerate with a common amplitude scale). The fit enforces a stable
minimum-phase inverse (nonzero leading tap `b[0]` and all numerator roots strictly
inside the unit circle).

## Stage 3 — `|11>-|02>` crossing (`chevron`) and the gap (`rabi`)

A 2-D chevron: prepare `|11>`, hold a predistorted square flux pulse across a
non-uniform duration schedule (6…104 ns, alias-free up to high coupling), read the
`q2 -> 2` population, over 5–9 fluxes spanning [0.264, 0.274]. Under the two-level
coupling Hamiltonian `H/h = [[δ, √2 J], [√2 J, 0]]`, a 2-D global grid + TRF fit of
`P(t) = V · (8J²/Ω²) · (½ - ½cos(2πΩt))` with `Ω(Φ) = sqrt((ω₁(Φ) - ω₂ - α₂)² + 8J²)`
returns the crossing (hence `α₂`, `Φ_cross`) and a cross-check on `J`, rejecting
grossly misfit curves (`rms > 0.15`). A predistorted smooth-ramp Rabi at the
crossing then samples a multi-rate non-uniform hold schedule (2 ns early spacing,
alias-free up to 80 MHz / `J ≤ 28 MHz`), initializes baseline/amplitude/phase via
a separable linear frequency scan, and measures the resonant `|11>-|02>` rate
directly, `J = f / (2√2)`, matching the avoided-crossing gap `2√2 J`.

## Stage 4 — pulse design and adaptive recovery

Mirrored (net-zero by construction) fast-adiabatic trajectory: a raised-cosine
ramp to a hold at `ω_cross + δ_hold`, then the same half with the flux sign
flipped, nominally 2 ns ramp / 22 ns hold per half (52 ns total). The programmed
DAC array is the exact rational inverse of the recovered settling (same recursion
with numerator and denominator swapped), quantised on the 16-bit / 0.4 ns AWG and
checked for ±0.70 Φ₀ DAC saturation, realized waveform residual, and net-zero area.
In `all` mode, `tune_and_verify_with_recovery` first tries the nominal
`(2, 22)` profile (no extra cost on the normal path). Only if the DAC pre-flight
(`profile_dac_feasible`) rejects it, or tune/verify raises (saturation, residual,
or `|11>` leakage above the acceptance gate), it designs recovery profiles once
via `_design_recovery_profiles`: for each ramp in `(4, 6, 8, 12)` ns it scans the
hold, locates the odd-π conditional-phase root with the fast two-level
`|11>`/`|02>` model `_predict_two_level_cz` (measured `J`, `α₂`), and ranks
DAC-feasible candidates by predicted leakage at that root — avoiding the
constructive Landau–Zener–Stückelberg interference peaks that make fixed
fallbacks unreliable. The static list `(4, 18) → (6, 22) → (8, 28) → (12, 36)`
is appended as a last resort. Production acceptance gates are unchanged; every
attempt is logged in `verify.json["recovery_attempts"]`, and the selected
`(t_ramp_ns, t_hold_ns)` is persisted in `tune.json` and bound into the
`verify.json` SHA-256 fingerprint (legacy `tune.json` defaults to `(2, 22)`).

## Stage 5 — conditional-phase loop (`tune`)

`φ₂Q` is measured, not predicted: q1 in `|+>`, q2 in `|0>` or `|1>`, four
projections per branch, and `φ₂Q = φ(q2=1) - φ(q2=0)`. The four-projection
estimator `atan2(B-D, C-A)` cancels the readout offset and visibility exactly,
so no separate readout calibration is needed. The coarse scan centers its
`δ_hold` window on the adiabatic `1π` CZ estimate from measured `J` (at least
`[0, 0.045] GHz`, shifting upward for high `J` so the low-leakage adiabatic
branch is selected), with up to two automatic midpoint-refinement passes if no
bracket or near-root is found. Preferring the highest-`δ_hold` odd-`π` bracket
(`φ₂Q ≡ π mod 2π`), guarded secant/bisection lands on it; two independent
confirmation measurements must satisfy circular-mean error `≤ 0.05 rad` and max
single-shot error `≤ 0.10 rad` before saving `tune.json`.

Because the hold frequency is measured through a fitted crossing, the phase is
*not* assumed to be a linear function of `δ_hold` — the loop closes on the shot
data itself, which is what makes it robust to a ±10 MHz error in `α₂`.

## Stage 6 — verification and submission (`verify`, `submit`)

Checks DAC saturation, predistortion residual, net-zero realized area, leakage
from the four computational inputs (`q2 -> 2` channel, enforcing avg `≤ 1%` and
`|11> ≤ 3%`), `φ₂Q` (recording raw sample(s) and enforcing circular-mean error
`≤ 0.05 rad` and max single-sample error `≤ 0.10 rad`), the two single-qubit
phases (`φ₀₁`, `φ₁₀`) that become the virtual-Z corrections, and the static ZZ
at the idle bias, recording a SHA-256 fingerprint of the device, gate bias,
calibration, and waveform in `verify.json`. `submit` re-verifies schema version,
fingerprint, raw phase samples, leakage thresholds, and `cz_verified` before
assembling `stage_a` / `stage_b` / `stage_c` and calling `submit_final_answer`.

## Changing the runtime

`harness.json` carries only `runtime`. It is set to `deepseek`; change the single
value to `codex` or `pi` to run the same solver on another native CLI. The solver
is plain Python 3 + numpy + scipy, so it runs under any of them.
