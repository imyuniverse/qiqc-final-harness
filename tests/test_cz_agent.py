"""Unit and independent-physics end-to-end tests for harness/cz_agent.py."""

import json
import math
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "harness"))

import cz_agent


# ------------------------------------------------ independent physics reference


def ref_dac_and_flux_line(
    programmed: np.ndarray,
    amps: list[float],
    taus_ns: list[float],
    dt: float = 0.4,
    bits: int = 16,
    full_scale: float = 0.70,
) -> np.ndarray:
    """Independent reference 16-bit DAC + state-space two-pole settling simulator.

    Does NOT call cz_agent.line_coeffs, cz_agent.quantize_dac, or cz_agent.realized_flux.
    """
    levels = (1 << bits) - 1
    x = np.clip(np.asarray(programmed, dtype=float), -full_scale, full_scale)
    codes = np.round((x + full_scale) / (2.0 * full_scale) * levels)
    x_q = codes / levels * (2.0 * full_scale) - full_scale

    feed = 1.0 - sum(amps)
    alphas = [dt / (tau + dt) for tau in taus_ns]
    betas = [1.0 - a for a in alphas]
    states = [0.0 for _ in amps]
    out = np.empty_like(x_q)
    for n, sample in enumerate(x_q):
        val = feed * sample
        for k in range(len(amps)):
            states[k] = betas[k] * states[k] + alphas[k] * sample
            val += amps[k] * states[k]
        out[n] = val
    return out


def ref_evolve_11_02(
    deltas_ghz: np.ndarray,
    j_ghz: float,
    dt: float = 0.4,
) -> tuple[float, float]:
    """Independent 2-level Schrodinger propagator for H/h = [[delta(t), sqrt(2)*J], [sqrt(2)*J, 0]].

    Returns (phi_2q_rad, leakage_02) for an initial |11> state, where phi_2q_rad is the
    conditional phase relative to the bare |11> phase exp(-i*2*pi*sum(delta)*dt).
    """
    g = math.sqrt(2.0) * j_ghz
    psi0 = 1.0 + 0.0j  # |11>
    psi1 = 0.0 + 0.0j  # |02>
    bare_phase = 0.0
    for delta in deltas_ghz:
        omega = math.hypot(delta, 2.0 * g)
        theta = math.pi * omega * dt
        c = math.cos(theta)
        s = math.sin(theta)
        glb = complex(math.cos(-math.pi * delta * dt), math.sin(-math.pi * delta * dt))
        if omega > 0.0:
            dz = delta / omega
            dx = (2.0 * g) / omega
        else:
            dz = dx = 0.0
        u00 = glb * complex(c, -dz * s)
        u01 = glb * complex(0.0, -dx * s)
        u10 = u01
        u11 = glb * complex(c, +dz * s)
        psi0, psi1 = u00 * psi0 + u01 * psi1, u10 * psi0 + u11 * psi1
        bare_phase += -2.0 * math.pi * delta * dt
    bare_conj = complex(math.cos(-bare_phase), math.sin(-bare_phase))
    phi_2q = float(math.atan2((psi0 * bare_conj).imag, (psi0 * bare_conj).real))
    leakage = float(abs(psi1) ** 2)
    return phi_2q, leakage


class SyntheticCZDevice:
    """Deterministic mock MCP service where EVERY pulse goes through DAC + flux line + 2-level evolution."""

    def __init__(
        self,
        *,
        idle_null: float = 0.2683,
        idle_slope_khz: float = 1800.0,
        amps: tuple[float, float] = (0.22, 0.10),
        taus_ns: tuple[float, float] = (1.4, 11.5),
        alpha_2_mhz: float = -315.0,
        j_mhz: float = 10.5,
        readout_offset: float = 0.04,
        readout_vis: float = 0.88,
        seed: int = 2026,
        artifact_dir: pathlib.Path | None = None,
    ):
        self.idle_null = idle_null
        self.idle_slope_khz = idle_slope_khz
        self.amps = list(amps)
        self.taus_ns = list(taus_ns)
        self.alpha_2_mhz = alpha_2_mhz
        self.j_mhz = j_mhz
        self.readout_offset = readout_offset
        self.readout_vis = readout_vis
        self.rng = np.random.default_rng(seed)
        self.artifact_dir = artifact_dir
        self._jobs: dict[str, dict] = {}
        self._job_counter = 0
        self.submitted: list[dict] = []

    def _sample_single(self, p1: float, shots: int) -> list[str]:
        p1 = float(np.clip(p1, 0.0, 1.0))
        n1 = int(self.rng.binomial(shots, p1))
        return ["1"] * n1 + ["0"] * (shots - n1)

    def _sample_two_qubit(self, p_leak_q2: float, shots: int) -> list[str]:
        p_leak_q2 = float(np.clip(p_leak_q2, 0.0, 1.0))
        n2 = int(self.rng.binomial(shots, p_leak_q2))
        return ["02"] * n2 + ["11"] * (shots - n2)

    def _zz_khz(self, coupler_flux: float) -> float:
        d = coupler_flux - self.idle_null
        return self.idle_slope_khz * d + 4000.0 * d * d

    def _project_ramsey(self, phi_rad: float, post: list[dict]) -> float:
        o, v = self.readout_offset, self.readout_vis
        axis = post[0]["axis"]
        angle = post[0]["angle_rad"]
        if axis == "y":
            return o + v * (1.0 + math.copysign(1.0, angle) * math.cos(phi_rad)) / 2.0
        if axis == "x":
            return o + v * (1.0 - math.copysign(1.0, angle) * math.sin(phi_rad)) / 2.0
        raise ValueError(f"Unexpected post axis: {axis}")

    def _simulate_pulse(self, args: dict) -> list[str]:
        coupler_flux = float(args["coupler_flux"])
        programmed = np.asarray(args["programmed_flux_q1"], dtype=float)
        dt = float(args["sample_dt_ns"])
        prep = args.get("prep_ops") or []
        post = args.get("post_ops") or []
        idle_ns = float(args.get("idle_ns", 0.0))
        measure = tuple(args.get("measure_qubits") or (1, 2))
        shots = int(args["shots"])

        prep_map = {(op["qubit"], op["axis"]): op["angle_rad"] for op in prep}
        q1_super = (1, "y") in prep_map
        q2_super = (2, "y") in prep_map
        q1_pi = (1, "x") in prep_map
        q2_pi = (2, "x") in prep_map

        # 1) Static ZZ Ramsey (no flux pulse, non-zero idle)
        if len(programmed) == 0 and idle_ns > 0.0:
            zz_ghz = self._zz_khz(coupler_flux) * 1e-6
            base_phi = 0.25
            phi = base_phi + (2 * math.pi * zz_ghz * idle_ns if q2_pi else 0.0)
            return self._sample_single(self._project_ramsey(phi, post), shots)

        # ALL pulses (cryo, chevron, Rabi, net-zero CZ) go through the same DAC + settling line.
        realized = ref_dac_and_flux_line(programmed, self.amps, self.taus_ns, dt=dt)
        omegas = cz_agent.OMEGA_MAX * np.sqrt(np.abs(np.cos(np.pi * realized)))
        omega_cross = cz_agent.OMEGA_2 + self.alpha_2_mhz * 1e-3
        deltas = omegas - omega_cross
        j_eff_ghz = (self.j_mhz * 1e-3) if abs(coupler_flux - cz_agent.GATE_FLUX) < 0.05 else 0.0

        # 2) Single-qubit cryoscope or conditional-phase Ramsey
        if post and measure == (1,) and q1_super:
            theta_rot = float(2 * math.pi * np.sum(omegas - cz_agent.OMEGA_MAX) * dt)
            phi = -theta_rot
            if q2_pi and j_eff_ghz > 0.0:
                phi_2q, _ = ref_evolve_11_02(deltas, j_eff_ghz, dt=dt)
                phi += phi_2q
            return self._sample_single(self._project_ramsey(phi, post), shots)

        if post and measure == (2,) and q2_super:
            phi_q2 = 0.37 + (0.12 if q1_pi else 0.0)
            return self._sample_single(self._project_ramsey(phi_q2, post), shots)

        # 3) Population transfer / leakage measurements driven by exact realized 2-level evolution
        if not post and measure == (1, 2):
            if not (q1_pi and q2_pi):
                return self._sample_two_qubit(2e-4, shots)
            _, p02 = ref_evolve_11_02(deltas, j_eff_ghz, dt=dt)
            return self._sample_two_qubit(p02, shots)

        raise ValueError(f"Unhandled pulse query: measure={measure}, prep={prep}, post={post}")

    def call(self, name: str, args: dict | None = None):
        args = args or {}
        if name == "run_flux_pulse":
            self._job_counter += 1
            job_id = f"job-{self._job_counter}"
            outcomes = self._simulate_pulse(args)
            self._jobs[job_id] = {"outcomes": [outcomes]}
            return {"job_id": job_id}
        if name == "get_job_result":
            job_id = args["job_id"]
            data = self._jobs[job_id]
            if self.artifact_dir is not None and int(job_id.split("-")[1]) % 5 == 0:
                rel = f"jobs/{job_id}.json"
                full = self.artifact_dir / rel
                full.parent.mkdir(parents=True, exist_ok=True)
                full.write_text(json.dumps({"data": data}))
                return {
                    "status": "complete",
                    "data": None,
                    "metadata": {"result_artifact": {"relative_path": rel}},
                }
            return {"status": "complete", "data": data}
        if name == "submit_final_answer":
            self.submitted.append(args)
            return {"status": "accepted", "task_id": args["task_id"]}
        raise ValueError(f"Unknown MCP tool: {name}")


@pytest.fixture(autouse=True)
def _restore_budget_after_test():
    yield
    cz_agent.configure_budget(9000.0)


def _bind_device(monkeypatch, tmp_path: pathlib.Path, device: SyntheticCZDevice, budget_s: float):
    monkeypatch.setattr(cz_agent, "STATE", tmp_path / "cz_state")
    monkeypatch.setattr(cz_agent, "call", device.call)
    cz_agent.configure_budget(budget_s)


# --------------------------------------------------------- unit & regression tests


def test_dac_quantization_exact_codes_and_reference_line():
    fs = cz_agent.DAC_FULL_SCALE
    levels = (1 << cz_agent.DAC_BITS) - 1
    lsb = (2.0 * fs) / levels
    # Test zero, exact codes, half-codes, and out-of-range saturation against integer codes.
    raw = np.array([-1.2, -fs, -fs + 0.4 * lsb, -fs + 0.6 * lsb, 0.0, fs - 0.6 * lsb, fs, 1.5])
    q = cz_agent.quantize_dac(raw)
    codes = np.round((q + fs) / (2.0 * fs) * levels).astype(int)
    # 0.0 maps to 32767.5 -> np.round banker's rounding picks even 32768
    expected_codes = np.array([0, 0, 0, 1, 32768, levels - 1, levels, levels])
    assert np.array_equal(codes, expected_codes)

    line = ([0.22, 0.10], [1.4, 11.5])
    assert cz_agent.is_minimum_phase(*line)
    assert cz_agent.is_minimum_phase([0.60, 0.41], [0.4, 4.0])
    assert not cz_agent.is_minimum_phase([0.70, 0.70], [4.0, 20.0])

    cz_agent.STATE_DATA["alpha_2_mhz"] = -315.0
    intended = cz_agent.intended_netzero(0.010)
    assert abs(float(np.sum(intended))) < 1e-12
    raw_prog = cz_agent.predistort(intended, line)
    # Compare production realized_flux against independent ref_dac_and_flux_line on UNQUANTIZED input
    real_prod = cz_agent.realized_flux(raw_prog, line)
    real_ref = ref_dac_and_flux_line(raw_prog, *line)
    assert np.allclose(real_prod, real_ref, atol=1e-12)
    assert float(np.max(np.abs(real_ref - intended))) < 1e-4


def test_fit_poles_recovers_truth_including_sparse_tail_and_codex_counterexamples():
    def synth_theta(amps, taus, ns):
        n_top = int(np.max(ns))
        real = ref_dac_and_flux_line(np.full(n_top, cz_agent.CRYO_AMP), list(amps), list(taus))
        omegas = cz_agent.OMEGA_MAX * np.sqrt(np.abs(np.cos(np.pi * real)))
        cum = 2 * math.pi * np.cumsum(omegas - cz_agent.OMEGA_MAX) * cz_agent.DT + 0.42
        return cum[np.asarray(ns, dtype=int) - 1]

    # Short-budget non-uniform schedule (30 points extending to N=160 = 64 ns)
    cz_agent.configure_budget(600.0)
    ns_short = list(range(1, cz_agent.CRYO_N + 1)) + list(cz_agent.CRYO_TAIL)
    th_short = synth_theta([0.22, 0.10], [1.4, 11.5], ns_short)
    raw_wrapped = np.angle(np.exp(1j * th_short))
    unwrapped = cz_agent._unwrap_cryo_phase(np.array(ns_short), raw_wrapped)
    amps_s, taus_s, cost_s = cz_agent.fit_poles(unwrapped, cz_agent.CRYO_AMP, ns_short)
    assert cost_s < 1e-4
    assert np.allclose(amps_s, [0.22, 0.10], atol=2e-3)
    assert np.allclose(taus_s, [1.4, 11.5], atol=0.1)

    # Strong slow pole unwrapping check (A=[0.30, 0.30], tau=[1.5, 30.0])
    th_slow = synth_theta([0.30, 0.30], [1.5, 30.0], ns_short)
    unw_slow = cz_agent._unwrap_cryo_phase(np.array(ns_short), np.angle(np.exp(1j * th_slow)))
    amps_sl, taus_sl, cost_sl = cz_agent.fit_poles(unw_slow, cz_agent.CRYO_AMP, ns_short)
    assert cost_sl < 1e-4
    assert np.allclose(amps_sl, [0.30, 0.30], atol=3e-3)
    assert np.allclose(taus_sl, [1.5, 30.0], atol=0.2)

    # Codex Round-1 P1#3 counterexamples
    ns64 = np.arange(1, 65)
    amps_gt1, taus_gt1, cost_gt1 = cz_agent.fit_poles(
        synth_theta([0.60, 0.41], [0.4, 4.0], ns64), cz_agent.CRYO_AMP, 64
    )
    assert cz_agent.is_minimum_phase(amps_gt1, taus_gt1)
    assert cost_gt1 < 1e-4
    assert np.allclose(amps_gt1, [0.60, 0.41], atol=5e-3)

    amps_hi, taus_hi, cost_hi = cz_agent.fit_poles(
        synth_theta([0.30, 0.699], [6.0, 40.0], ns64), cz_agent.CRYO_AMP, 64
    )
    assert cz_agent.is_minimum_phase(amps_hi, taus_hi)
    assert cost_hi < 1e-4
    assert np.allclose(amps_hi, [0.30, 0.699], atol=1e-2)


def test_quadrature_center_and_zero_visibility_cryo_rejected(monkeypatch, tmp_path):
    with pytest.raises(ValueError):
        cz_agent._quadrature_center(np.array([]), np.array([]))

    cx, cy = cz_agent._quadrature_center(np.array([0.8, 0.8, 0.8]), np.array([0.6, 0.6, 0.6]))
    assert abs(cx - 0.7) < 1e-9 and abs(cy - 0.7) < 1e-9

    angles = np.array([-0.02, 0.0, 0.02])
    pc = 0.5 + 0.4 * np.cos(angles)
    ps = 0.5 + 0.4 * np.sin(angles)
    pc[1] -= 0.001
    cx_t, cy_t = cz_agent._quadrature_center(pc, ps)
    expected_mean = 0.5 * (pc.mean() + ps.mean())
    assert abs(cx_t - expected_mean) < 1e-9 and abs(cy_t - expected_mean) < 1e-9

    # Codex Round-2 P2#1 counterexample: flat 0.5 probabilities (zero visibility) must fail stage_cryo
    monkeypatch.setattr(cz_agent, "STATE", tmp_path / "flat_cryo")
    monkeypatch.setattr(cz_agent, "cryo_point", lambda n, amp, axis, cf: 0.5)
    with pytest.raises(RuntimeError, match="visibility"):
        cz_agent.stage_cryo(0.2683)

    # Codex Round-3 counterexample: constant (0.8, 0.6) has apparent radius 0.1414 but zero variation
    monkeypatch.setattr(
        cz_agent, "cryo_point", lambda n, amp, axis, cf: 0.8 if axis == "y" else 0.6
    )
    with pytest.raises(RuntimeError, match="variation"):
        cz_agent.stage_cryo(0.2683)


def test_refine_idle_null_and_stage_idle_fluke_reranking(monkeypatch, tmp_path):
    null_true = 0.2683
    xs = np.linspace(0.245, 0.290, 7)
    rows_cross = [[float(x), 1800.0 * (x - null_true) + 3000.0 * (x - null_true) ** 2] for x in xs]
    est = cz_agent._refine_idle_null(rows_cross)
    assert est is not None and abs(est - null_true) < 1e-4

    # Noisy multi-crossing prefers high-SNR bracket near 0.260
    rows_noisy = [[0.245, -40.0], [0.255, -8.0], [0.265, 8.0], [0.275, -0.1], [0.285, 12.0]]
    est_noisy = cz_agent._refine_idle_null(rows_noisy)
    assert est_noisy is not None and 0.255 <= est_noisy <= 0.265

    # Codex Round-2 P2#2 counterexample: +245 -> -245 kHz wrap jump at 2 us must NOT beat true zero!
    rows_wrap = [
        [0.245, -20.0],
        [0.255, 20.0],   # genuine zero crossing at 0.250
        [0.265, 245.0],
        [0.275, -245.0], # 2 us Ramsey wrap-around jump (500 kHz alias)
        [0.285, -180.0],
    ]
    est_wrap = cz_agent._refine_idle_null(rows_wrap, idle_ns=2000.0)
    assert est_wrap is not None and abs(est_wrap - 0.250) < 1e-3

    # Codex Round-3 counterexample: [0, 8, 1, 0.2, 2] where first point re-measures 100 kHz -> must pick 0.2 kHz
    monkeypatch.setattr(cz_agent, "STATE", tmp_path / "idle_fluke")
    monkeypatch.setattr(cz_agent, "IDLE_STEP", 0.011)
    first_seen = {"p0": False}
    grid_vals = [0.0, 8.0, 1.0, 0.2, 2.0]
    grid_pts = [round(float(x), 4) for x in np.arange(0.245, 0.2905, 0.011)]

    def fake_idle_zz(flux: float, idle_ns: float = 2000.0, shots: int = 8000) -> float:
        idx = min(range(len(grid_pts)), key=lambda i: abs(grid_pts[i] - flux))
        if idx == 0 and abs(flux - grid_pts[0]) < 1e-5:
            if not first_seen["p0"]:
                first_seen["p0"] = True
                return 0.0
            return 100.0
        return grid_vals[idx]

    monkeypatch.setattr(cz_agent, "idle_zz_khz", fake_idle_zz)
    out_idle = cz_agent.stage_idle()
    assert abs(out_idle["idle_zz_khz"]) < 1.0
    assert abs(out_idle["coupler_idle_flux"] - grid_pts[3]) < 0.005


def test_stage_rabi_high_j_nonuniform_and_uniform_counterexamples(monkeypatch, tmp_path):
    monkeypatch.setattr(cz_agent, "STATE", tmp_path / "rabi_state")
    cz_agent.STATE_DATA.clear()
    crossing = cz_agent.freq_to_flux(cz_agent.OMEGA_2 - 0.315)
    n_ramp = int(round(cz_agent.T_RAMP / cz_agent.DT))

    def make_pulse_stub(f_true: float, phase_true: float, off_true: float, amp_true: float = 0.9):
        def fake_pulse(coupler_flux, programmed, prep, post, shots=8000, measure=(1, 2)):
            n_hold = len(programmed) - 2 * n_ramp
            t_ns = n_hold * cz_agent.DT
            p02 = off_true + amp_true * math.sin(math.pi * f_true * 1e-3 * t_ns + phase_true) ** 2
            return {"02": p02, "11": 1.0 - p02}
        return fake_pulse

    monkeypatch.setattr(cz_agent, "pulse", make_pulse_stub(29.90, math.pi / 4.0, 0.0))
    out_hi = cz_agent.stage_rabi(crossing, durations=list(range(0, 105, 15)))
    assert abs(out_hi["f_mhz"] - 29.90) < 0.1

    monkeypatch.setattr(cz_agent, "pulse", make_pulse_stub(5.0, 0.2, 0.05))
    out_lo = cz_agent.stage_rabi(crossing, durations=list(range(0, 105, 15)))
    assert abs(out_lo["f_mhz"] - 5.0) < 0.1
    assert out_lo["low_identifiability"] is True

    cz_agent.configure_budget(600.0)
    f_j20 = 20.0 * 2.0 * math.sqrt(2.0)
    monkeypatch.setattr(cz_agent, "pulse", make_pulse_stub(f_j20, 0.35, 0.02))
    out_j20 = cz_agent.stage_rabi(crossing)
    assert abs(out_j20["j_mhz"] - 20.0) < 0.05
    assert out_j20["boundary_hit"] is False


def test_stage_tune_near_root_midpoint_refinement_and_confirmation_gate(monkeypatch, tmp_path):
    monkeypatch.setattr(cz_agent, "STATE", tmp_path / "tune_state")
    monkeypatch.setattr(cz_agent, "TUNE_GRID", 5)
    cz_agent.STATE_DATA.clear()

    def near_root_at_zero(dh: float, previous: float | None = None):
        true_phi = math.pi - 0.001 - 5.0 * dh
        raw = cz_agent.wrap(true_phi)
        unwrapped = raw if previous is None else previous + cz_agent.wrap(raw - previous)
        return raw, float(unwrapped)

    monkeypatch.setattr(cz_agent, "measure_at", near_root_at_zero)
    out_zero = cz_agent.stage_tune()
    assert abs(out_zero["delta_hold"] - 0.0) < 1e-6
    assert abs(cz_agent.wrap(out_zero["phi_2q_tuned"] - math.pi)) < 0.01

    # Round-2 & Round-3 counterexamples: 5-point 2*pi step for BOTH +0.25 rad and -1.0 rad initial phases
    for phi0 in (0.25, -1.0):
        def aliased_2pi_grid(dh: float, previous: float | None = None, _p0: float = phi0):
            slope = 2.0 * math.pi / 0.01125
            true_phi = _p0 + slope * dh
            raw = cz_agent.wrap(true_phi)
            unwrapped = raw if previous is None else previous + cz_agent.wrap(raw - previous)
            return raw, float(unwrapped)

        monkeypatch.setattr(cz_agent, "measure_at", aliased_2pi_grid)
        out_mid = cz_agent.stage_tune()
        assert abs(cz_agent.wrap(out_mid["phi_2q_tuned"] - math.pi)) < 0.02

    calls = {"count": 0}
    def bad_confirm(dh: float, previous: float | None = None):
        calls["count"] += 1
        if previous is None and calls["count"] > cz_agent.TUNE_GRID:
            raw = cz_agent.wrap(math.pi + 0.20)
            return raw, float(raw)
        true_phi = math.pi - 80.0 * (dh - 0.012)
        raw = cz_agent.wrap(true_phi)
        unwrapped = raw if previous is None else previous + cz_agent.wrap(raw - previous)
        return raw, float(unwrapped)

    monkeypatch.setattr(cz_agent, "measure_at", bad_confirm)
    with pytest.raises(RuntimeError, match="confirmation shots"):
        cz_agent.stage_tune()


def test_verify_and_submit_gates_saturation_leakage_opposing_phases_gate_flux_and_legacy_rabi(
    monkeypatch, tmp_path
):
    # 1) DAC saturation rejected in verify
    monkeypatch.setattr(cz_agent, "STATE", tmp_path / "sat_state")
    cz_agent.STATE_DATA.clear()
    cz_agent.STATE_DATA.update(
        {
            "coupler_idle_flux": 0.2683,
            "amplitudes": [0.30, 0.699],
            "taus_ns": [6.0, 40.0],
            "alpha_2_mhz": -315.0,
        }
    )
    with pytest.raises(RuntimeError, match="DAC saturation"):
        cz_agent.stage_verify(0.010)

    # 2) Run up through tune on normal device
    device = SyntheticCZDevice(seed=101)
    _bind_device(monkeypatch, tmp_path, device, budget_s=600.0)
    for stage in ("idle", "cryo", "chevron", "rabi", "tune"):
        assert cz_agent.main([stage]) == 0

    # 3) Round-3 P1#2 counterexample: opposing phase errors (pi - 1) and (-pi + 1) whose circular mean is pi!
    seq = iter([math.pi - 1.0, -math.pi + 1.0])
    monkeypatch.setattr(cz_agent, "phi2q", lambda prog: next(seq))
    with pytest.raises(RuntimeError, match="conditional phase out of tolerance"):
        cz_agent.main(["verify"])

    # 4) Round-2 P1#5: phi_2Q = 0 rejected
    monkeypatch.setattr(cz_agent, "phi2q", lambda prog: 0.0)
    with pytest.raises(RuntimeError, match="conditional phase out of tolerance"):
        cz_agent.main(["verify"])

    # 5) Round-3 P1#1 counterexample: high |11> leakage (75%) rejected in verify
    monkeypatch.undo()
    _bind_device(monkeypatch, tmp_path, device, budget_s=600.0)
    orig_pulse = cz_agent.pulse

    def high_leak_pulse(coupler_flux, programmed, prep=None, post=None, idle_ns=0.0, shots=4096, measure=(1, 2)):
        if not post and measure == (1, 2) and prep and len(prep) == 2:
            return {"02": 0.75, "11": 0.25}
        return orig_pulse(coupler_flux, programmed, prep, post, idle_ns=idle_ns, shots=shots, measure=measure)

    monkeypatch.setattr(cz_agent, "pulse", high_leak_pulse)
    with pytest.raises(RuntimeError, match="verification leakage out of tolerance"):
        cz_agent.main(["verify"])

    # Restore clean pulse and run verify
    monkeypatch.undo()
    _bind_device(monkeypatch, tmp_path, device, budget_s=600.0)
    assert cz_agent.main(["verify"]) == 0

    # 6) Tampering verify.json with opposing raw phase samples, mismatched phi_2q, or high leakage must fail submit
    v_path = cz_agent.STATE / "verify.json"
    v_good = json.loads(v_path.read_text())
    v_bad_phi = dict(v_good, phi_2q_samples=[math.pi - 1.0, -math.pi + 1.0], phi_2q=math.pi)
    v_path.write_text(json.dumps(v_bad_phi))
    with pytest.raises(RuntimeError, match="CZ acceptance check"):
        cz_agent.main(["submit"])

    v_mismatch_phi = dict(v_good, phi_2q=0.0)
    v_path.write_text(json.dumps(v_mismatch_phi))
    with pytest.raises(RuntimeError, match="CZ acceptance check"):
        cz_agent.main(["submit"])

    v_bad_leak = dict(v_good, leakage=0.19, leakage_per_input={"00": 0.0, "01": 0.0, "10": 0.0, "11": 0.76})
    v_path.write_text(json.dumps(v_bad_leak))
    with pytest.raises(RuntimeError, match="CZ acceptance check"):
        cz_agent.main(["submit"])
    v_path.write_text(json.dumps(v_good))

    # 7) Mutating GATE_FLUX after verify invalidates fingerprint
    monkeypatch.setattr(cz_agent, "GATE_FLUX", 0.37)
    with pytest.raises(RuntimeError, match="re-run verify before submit"):
        cz_agent.main(["submit"])
    monkeypatch.setattr(cz_agent, "GATE_FLUX", 0.36)

    # 8) Legacy 81120ee rabi.json recomputed cleanly on submit
    rabi_path = cz_agent.STATE / "rabi.json"
    rabi_path.write_text(json.dumps({"f_mhz": 20.0 * math.sqrt(2.0), "j_mhz": 20.0, "rows": []}))
    assert cz_agent.main(["submit"]) == 0
    sub_a = device.submitted[-1]["answer"]["stage_a"]
    assert abs(sub_a["coupling_j_mhz_raw"] - 10.0) < 1e-6
    assert abs(sub_a["avoided_crossing_gap_mhz_raw"] - 20.0 * math.sqrt(2.0)) < 1e-6


@pytest.mark.parametrize("j_true", [10.5, 20.0])
def test_short_budget_600s_end_to_end_all_pulses_through_flux_line(monkeypatch, tmp_path, j_true):
    """Codex Round-2 & Round-3 core regressions: production 600s budget for J=10.5 AND J=20.0 MHz,
    with ALL pulses through independent DAC + flux line, asserting BOTH J accuracy AND low leakage."""
    log_dir = tmp_path / f"qsim_logs_{j_true}"
    monkeypatch.setenv("QIQC_LOG_DIR", str(log_dir))
    device = SyntheticCZDevice(j_mhz=j_true, seed=2026, artifact_dir=log_dir)
    _bind_device(monkeypatch, tmp_path / f"run_{j_true}", device, budget_s=600.0)

    assert cz_agent.main(["all"]) == 0
    assert len(device.submitted) == 1

    answer = device.submitted[0]["answer"]
    stage_a = answer["stage_a"]
    stage_b = answer["stage_b"]
    stage_c = answer["stage_c"]
    verify_saved = json.loads((cz_agent.STATE / "verify.json").read_text())

    assert abs(stage_a["coupler_decoupling_flux_raw"] - device.idle_null) < 0.003
    assert abs(stage_a["alpha_2_mhz_raw"] - device.alpha_2_mhz) < 4.0
    assert abs(stage_a["coupling_j_mhz_raw"] - j_true) < 0.6
    assert abs(
        stage_a["avoided_crossing_gap_mhz_raw"] - 2.0 * math.sqrt(2.0) * stage_a["coupling_j_mhz_raw"]
    ) < 1e-9
    assert cz_agent.is_minimum_phase(
        stage_a["short_settling_amplitudes_raw"], stage_a["short_settling_tau_ns_raw"]
    )
    assert abs(sum(stage_b["intended_flux_samples"])) < 1e-10
    assert max(abs(x) for x in stage_b["programmed_dac_samples"]) <= 0.70
    assert stage_b["net_zero_satisfied"] is True
    assert abs(cz_agent.wrap(stage_c["measured_conditional_phase_rad_raw"] - math.pi)) < 0.05
    # Strict low-leakage assertion for BOTH J=10.5 and J=20.0 MHz!
    assert stage_c["measured_leakage_raw"] < 2e-3
    assert verify_saved["leakage_per_input"]["11"] < 5e-3
    assert stage_c["predistortion_residual_raw"] < 2e-4
    assert list((log_dir / "jobs").glob("*.json"))


def test_adaptive_pulse_recovery_handles_dac_saturation_and_high_leakage(monkeypatch, tmp_path):
    """Severe settling (DAC saturation on default 2 ns ramp) and high-leakage 52 ns pulses
    must automatically recover via smoother/longer net-zero pulse profiles and pass submit."""
    # 1) Severe settling where default (2.0, 22.0) clips DAC in pre-flight (peak > 0.70),
    #    while smoother fallback profile passes with 0 clipping and submits cleanly.
    severe_device = SyntheticCZDevice(
        amps=(0.50, 0.42),
        taus_ns=(1.8, 15.0),
        j_mhz=10.5,
        seed=2026,
        artifact_dir=tmp_path / "logs_severe",
    )
    monkeypatch.setenv("QIQC_LOG_DIR", str(tmp_path / "logs_severe"))
    _bind_device(monkeypatch, tmp_path / "run_severe", severe_device, budget_s=600.0)
    cz_agent.STATE_DATA.clear()
    cz_agent.STATE_DATA.update(
        {
            "coupler_idle_flux": severe_device.idle_null,
            "idle_zz_khz_stage_a": 0.2,
            "amplitudes": list(severe_device.amps),
            "taus_ns": list(severe_device.taus_ns),
            "alpha_2_mhz": severe_device.alpha_2_mhz,
            "crossing_flux": cz_agent.freq_to_flux(cz_agent.OMEGA_2 + severe_device.alpha_2_mhz * 1e-3),
            "j_chevron_mhz": severe_device.j_mhz,
            "j_mhz": severe_device.j_mhz,
        }
    )

    tune_out, verify_out = cz_agent.tune_and_verify_with_recovery()
    assert tune_out["t_ramp_ns"] > cz_agent.T_RAMP
    assert verify_out["dac_clipped_samples"] == 0
    assert verify_out["net_zero_satisfied"] is True
    assert verify_out["cz_verified"] is True
    assert verify_out["recovery_attempts"][0]["status"] == "skipped"
    assert verify_out["recovery_attempts"][-1]["status"] == "verified"
    cz_agent.stage_submit()
    assert len(severe_device.submitted) == 1
    assert severe_device.submitted[0]["answer"]["stage_b"]["net_zero_satisfied"] is True

    # Tampering t_ramp_ns in STATE_DATA/tune after verify must invalidate fingerprint in submit
    cz_agent.STATE_DATA["t_ramp_ns"] = 2.0
    with pytest.raises(RuntimeError, match="re-run verify before submit"):
        cz_agent.stage_submit()

    # 2) High-leakage failure on 52 ns pulses triggers automatic recovery to smoother 68 ns profile
    monkeypatch.undo()
    leak_device = SyntheticCZDevice(j_mhz=10.5, seed=2027, artifact_dir=tmp_path / "logs_leak")
    monkeypatch.setenv("QIQC_LOG_DIR", str(tmp_path / "logs_leak"))
    _bind_device(monkeypatch, tmp_path / "run_leak", leak_device, budget_s=600.0)
    cz_agent.STATE_DATA.clear()
    cz_agent.STATE_DATA.update(
        {
            "coupler_idle_flux": leak_device.idle_null,
            "idle_zz_khz_stage_a": 0.2,
            "amplitudes": list(leak_device.amps),
            "taus_ns": list(leak_device.taus_ns),
            "alpha_2_mhz": leak_device.alpha_2_mhz,
            "crossing_flux": cz_agent.freq_to_flux(cz_agent.OMEGA_2 + leak_device.alpha_2_mhz * 1e-3),
            "j_chevron_mhz": leak_device.j_mhz,
            "j_mhz": leak_device.j_mhz,
        }
    )
    orig_pulse = cz_agent.pulse

    def leaky_short_pulse(coupler_flux, programmed, prep=None, post=None, idle_ns=0.0, shots=4096, measure=(1, 2)):
        # Simulate severe non-adiabatic |11> leakage on 52 ns pulses (130 samples) only
        if len(programmed) <= 130 and not post and measure == (1, 2) and prep and len(prep) == 2:
            return {"02": 0.25, "11": 0.75}
        return orig_pulse(coupler_flux, programmed, prep, post, idle_ns=idle_ns, shots=shots, measure=measure)

    monkeypatch.setattr(cz_agent, "pulse", leaky_short_pulse)
    tune2, verify2 = cz_agent.tune_and_verify_with_recovery()
    assert tune2["t_ramp_ns"] > cz_agent.T_RAMP
    assert verify2["gate_time_ns"] > 52.0
    assert verify2["leakage_per_input"]["11"] < 5e-3
    assert verify2["cz_verified"] is True
    assert any(a["status"] == "failed" and "leakage" in a["reason"] for a in verify2["recovery_attempts"])
    cz_agent.stage_submit()
    assert len(leak_device.submitted) == 1

