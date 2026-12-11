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
    """Deterministic mock MCP service backed by the independent reference physics above."""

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

        # 3) Population transfer / leakage measurements driven by exact 2-level evolution
        if not post and measure == (1, 2):
            if not (q1_pi and q2_pi):
                return self._sample_two_qubit(2e-4, shots)
            # For unipolar chevron/Rabi characterization pulses, evolve the programmed square/ramp
            # pulse directly; for net-zero pulses, evolve the realized (distorted + predistorted) waveform.
            is_netzero = len(programmed) >= 20 and np.min(programmed) < -0.05 and np.max(programmed) > 0.05
            if is_netzero:
                _, leak = ref_evolve_11_02(deltas, j_eff_ghz, dt=dt)
                return self._sample_two_qubit(leak, shots)
            omegas_ideal = cz_agent.OMEGA_MAX * np.sqrt(np.abs(np.cos(np.pi * programmed)))
            _, p02 = ref_evolve_11_02(omegas_ideal - omega_cross, j_eff_ghz, dt=dt)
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


def _configure_fast_campaign(monkeypatch, tmp_path: pathlib.Path, device: SyntheticCZDevice):
    monkeypatch.setattr(cz_agent, "STATE", tmp_path / "cz_state")
    monkeypatch.setattr(cz_agent, "call", device.call)
    monkeypatch.setattr(cz_agent, "CRYO_N", 48)
    monkeypatch.setattr(cz_agent, "CRYO_SHOTS", 4096)
    monkeypatch.setattr(cz_agent, "GATE_SHOTS", 8000)
    monkeypatch.setattr(cz_agent, "IDLE_STEP", 0.008)
    monkeypatch.setattr(cz_agent, "CHEVRON_FLUXES", 7)
    monkeypatch.setattr(cz_agent, "CHEVRON_STEP", 15)
    monkeypatch.setattr(cz_agent, "RABI_STEP", 10)
    monkeypatch.setattr(cz_agent, "TUNE_GRID", 9)


# --------------------------------------------------------- unit & regression tests


def test_predistort_matches_independent_reference_and_stability_rules():
    line = ([0.22, 0.10], [1.4, 11.5])
    assert cz_agent.is_minimum_phase(*line)
    # Codex P1#3 counterexample: sum(A) = 1.01 > 1 yet inverse IS strictly stable!
    assert cz_agent.is_minimum_phase([0.60, 0.41], [0.4, 4.0])
    # Genuine unstable inverse (negative b[0] / root outside unit circle) must be rejected.
    assert not cz_agent.is_minimum_phase([0.70, 0.70], [4.0, 20.0])

    cz_agent.STATE_DATA["alpha_2_mhz"] = -315.0
    intended = cz_agent.intended_netzero(0.010)
    assert abs(float(np.sum(intended))) < 1e-12

    raw_prog = cz_agent.predistort(intended, line)
    programmed = cz_agent.quantize_dac(raw_prog)
    real_prod = cz_agent.realized_flux(programmed, line)
    real_ref = ref_dac_and_flux_line(programmed, *line)
    assert np.allclose(real_prod, real_ref, atol=1e-12)
    assert float(np.max(np.abs(real_ref - intended))) < 1e-4


def test_fit_poles_recovers_truth_including_codex_counterexamples():
    def synth_theta(amps, taus, n_max=64):
        real = ref_dac_and_flux_line(np.full(n_max, cz_agent.CRYO_AMP), list(amps), list(taus))
        omegas = cz_agent.OMEGA_MAX * np.sqrt(np.abs(np.cos(np.pi * real)))
        return 2 * math.pi * np.cumsum(omegas - cz_agent.OMEGA_MAX) * cz_agent.DT + 0.42

    # Standard case
    amps, taus, cost = cz_agent.fit_poles(synth_theta([0.22, 0.10], [1.4, 11.5]), cz_agent.CRYO_AMP, 64)
    assert cz_agent.is_minimum_phase(amps, taus)
    assert cost < 1e-4
    assert np.allclose(amps, [0.22, 0.10], atol=2e-3)
    assert np.allclose(taus, [1.4, 11.5], atol=0.1)

    # Codex P1#3 counterexample 1: stable bank with sum(A) = 1.01 > 1.0
    amps_gt1, taus_gt1, cost_gt1 = cz_agent.fit_poles(
        synth_theta([0.60, 0.41], [0.4, 4.0]), cz_agent.CRYO_AMP, 64
    )
    assert cz_agent.is_minimum_phase(amps_gt1, taus_gt1)
    assert cost_gt1 < 1e-4
    assert np.allclose(amps_gt1, [0.60, 0.41], atol=5e-3)
    assert np.allclose(taus_gt1, [0.4, 4.0], atol=0.1)

    # Codex P1#3 counterexample 2: high-amplitude / slow-tau corner
    amps_hi, taus_hi, cost_hi = cz_agent.fit_poles(
        synth_theta([0.30, 0.699], [6.0, 40.0]), cz_agent.CRYO_AMP, 64
    )
    assert cz_agent.is_minimum_phase(amps_hi, taus_hi)
    assert cost_hi < 1e-4
    assert np.allclose(amps_hi, [0.30, 0.699], atol=1e-2)
    assert np.allclose(taus_hi, [6.0, 40.0], atol=1.0)


def test_quadrature_center_rejects_degenerate_inputs():
    with pytest.raises(ValueError):
        cz_agent._quadrature_center(np.array([]), np.array([]))

    # Codex P2#1 counterexample 1: three identical points (0.8, 0.6) -> fallback to mean 0.7
    cx, cy = cz_agent._quadrature_center(np.array([0.8, 0.8, 0.8]), np.array([0.6, 0.6, 0.6]))
    assert abs(cx - 0.7) < 1e-9 and abs(cy - 0.7) < 1e-9

    # Codex P2#1 counterexample 2: tiny arc [-0.02, 0, +0.02] with 0.001 perturbation
    angles = np.array([-0.02, 0.0, 0.02])
    pc = 0.5 + 0.4 * np.cos(angles)
    ps = 0.5 + 0.4 * np.sin(angles)
    pc[1] -= 0.001
    cx_t, cy_t = cz_agent._quadrature_center(pc, ps)
    # Must fall back to mean instead of jumping to ~0.934
    expected_mean = 0.5 * (pc.mean() + ps.mean())
    assert abs(cx_t - expected_mean) < 1e-9 and abs(cy_t - expected_mean) < 1e-9


def test_refine_idle_null_handles_signed_tangential_and_noisy_multi_crossing():
    null_true = 0.2683
    xs = np.linspace(0.245, 0.290, 7)
    rows_cross = [[float(x), 1800.0 * (x - null_true) + 3000.0 * (x - null_true) ** 2] for x in xs]
    est = cz_agent._refine_idle_null(rows_cross)
    assert est is not None and abs(est - null_true) < 1e-4

    rows_tang = [[float(x), 20000.0 * (x - null_true) ** 2 + 0.5] for x in xs]
    est_tang = cz_agent._refine_idle_null(rows_tang)
    assert est_tang is not None and abs(est_tang - null_true) < 1e-4

    # Codex P2#2 counterexample: noisy multi-crossing must prioritize high-SNR crossing near 0.260
    rows_noisy = [
        [0.245, -40.0],
        [0.255, -8.0],
        [0.265, 8.0],
        [0.275, -0.1],
        [0.285, 12.0],
    ]
    est_noisy = cz_agent._refine_idle_null(rows_noisy)
    assert est_noisy is not None
    assert 0.255 <= est_noisy <= 0.265


def test_stage_rabi_recovers_high_freq_nonzero_phase_and_baseline(monkeypatch, tmp_path):
    """Codex P1#1 counterexamples: 29.90 MHz + pi/4 at 15 ns step, and 5 MHz + 0.05 baseline."""
    monkeypatch.setattr(cz_agent, "STATE", tmp_path / "rabi_state")
    monkeypatch.setattr(cz_agent, "RABI_STEP", 15)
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

    # Counterexample A: f = 29.90 MHz, phase = pi/4, 15 ns step, no chevron seed
    monkeypatch.setattr(cz_agent, "pulse", make_pulse_stub(29.90, math.pi / 4.0, 0.0))
    out_hi = cz_agent.stage_rabi(crossing)
    assert abs(out_hi["f_mhz"] - 29.90) < 0.1
    assert abs(out_hi["j_mhz"] - 29.90 / (2.0 * math.sqrt(2.0))) < 0.05

    # Counterexample B: f = 5.0 MHz with 0.05 population baseline
    monkeypatch.setattr(cz_agent, "pulse", make_pulse_stub(5.0, 0.2, 0.05))
    out_lo = cz_agent.stage_rabi(crossing)
    assert abs(out_lo["f_mhz"] - 5.0) < 0.1
    assert out_lo["low_identifiability"] is True


def test_stage_tune_signs_endpoints_bounds_and_confirmation_gate(monkeypatch, tmp_path):
    monkeypatch.setattr(cz_agent, "STATE", tmp_path / "tune_state")
    monkeypatch.setattr(cz_agent, "TUNE_GRID", 9)

    def make_linear_measure(dh_root: float, slope: float):
        def fake_measure(dh: float, previous: float | None = None):
            true_phi = math.pi + slope * (dh - dh_root)
            raw = cz_agent.wrap(true_phi)
            unwrapped = raw if previous is None else previous + cz_agent.wrap(raw - previous)
            return raw, float(unwrapped)
        return fake_measure

    # Both sign conventions (+pi crossing and -pi crossing)
    for slope in (-100.0, +100.0):
        monkeypatch.setattr(cz_agent, "measure_at", make_linear_measure(0.0096, slope))
        out = cz_agent.stage_tune()
        assert abs(out["delta_hold"] - 0.0096) < 2e-4
        assert abs(cz_agent.wrap(out["phi_2q_tuned"] - math.pi)) < 0.01

    # Codex P1#4 counterexamples: root at 0.0002 (below old 0.0005 clamp) and 0.040 (above old 0.032)
    for root in (0.0002, 0.040):
        monkeypatch.setattr(cz_agent, "measure_at", make_linear_measure(root, -80.0))
        out = cz_agent.stage_tune()
        assert abs(out["delta_hold"] - root) < 2e-4

    # Codex P1#4 counterexample: confirmation shots off by +0.2 rad must fail instead of saving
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


def test_dac_saturation_rejected_by_verify(monkeypatch, tmp_path):
    """Codex P1#5 counterexample: A=[0.30, 0.699], tau=[6, 40] saturates DAC and must fail verify."""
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
    intended = cz_agent.intended_netzero(0.010)
    raw_prog = cz_agent.predistort(intended, ([0.30, 0.699], [6.0, 40.0]))
    prog = cz_agent.quantize_dac(raw_prog)
    diag = cz_agent.waveform_diagnostics(intended, raw_prog, prog, ([0.30, 0.699], [6.0, 40.0]))
    assert diag["dac_clipped_samples"] > 0
    assert diag["predistortion_residual"] > 0.1
    assert diag["net_zero_satisfied"] is False

    with pytest.raises(RuntimeError, match="DAC saturation"):
        cz_agent.stage_verify(0.010)


def test_stale_verify_rejected_on_submit(monkeypatch, tmp_path):
    """Codex P1#6 counterexample: changing tune.json after verify must block submit."""
    device = SyntheticCZDevice(seed=101)
    _configure_fast_campaign(monkeypatch, tmp_path, device)

    for stage in ("idle", "cryo", "chevron", "rabi", "tune", "verify"):
        assert cz_agent.main([stage]) == 0

    # Mutate tune.json to simulate re-running tune without re-running verify
    tune_path = cz_agent.STATE / "tune.json"
    tune_data = json.loads(tune_path.read_text())
    tune_data["delta_hold"] += 0.003
    tune_path.write_text(json.dumps(tune_data))

    with pytest.raises(RuntimeError, match="re-run verify before submit"):
        cz_agent.main(["submit"])
    assert device.submitted == []


def test_single_stage_cli_progression_on_fresh_state(monkeypatch, tmp_path):
    device = SyntheticCZDevice(seed=101)
    _configure_fast_campaign(monkeypatch, tmp_path, device)

    for stage in ("idle", "cryo", "chevron", "rabi", "tune", "verify", "submit"):
        assert cz_agent.main([stage]) == 0

    assert len(device.submitted) == 1
    answer = device.submitted[0]["answer"]
    assert abs(answer["stage_a"]["coupler_decoupling_flux_raw"] - device.idle_null) < 0.0025
    assert abs(answer["stage_a"]["alpha_2_mhz_raw"] - device.alpha_2_mhz) < 3.0
    assert abs(answer["stage_a"]["coupling_j_mhz_raw"] - device.j_mhz) < 0.5
    assert abs(
        answer["stage_a"]["avoided_crossing_gap_mhz_raw"]
        - 2.0 * math.sqrt(2.0) * answer["stage_a"]["coupling_j_mhz_raw"]
    ) < 1e-9


def test_full_end_to_end_pipeline_with_artifact_pointer(monkeypatch, tmp_path):
    log_dir = tmp_path / "qsim_logs"
    monkeypatch.setenv("QIQC_LOG_DIR", str(log_dir))
    device = SyntheticCZDevice(seed=2026, artifact_dir=log_dir)
    _configure_fast_campaign(monkeypatch, tmp_path, device)

    assert cz_agent.main(["all"]) == 0
    assert len(device.submitted) == 1

    answer = device.submitted[0]["answer"]
    stage_a = answer["stage_a"]
    stage_b = answer["stage_b"]
    stage_c = answer["stage_c"]

    assert abs(stage_a["coupler_decoupling_flux_raw"] - device.idle_null) < 0.0025
    assert abs(stage_a["alpha_2_mhz_raw"] - device.alpha_2_mhz) < 3.0
    assert abs(stage_a["coupling_j_mhz_raw"] - device.j_mhz) < 0.5
    assert cz_agent.is_minimum_phase(
        stage_a["short_settling_amplitudes_raw"], stage_a["short_settling_tau_ns_raw"]
    )
    assert abs(sum(stage_b["intended_flux_samples"])) < 1e-10
    assert max(abs(x) for x in stage_b["programmed_dac_samples"]) <= 0.70
    assert stage_b["net_zero_satisfied"] is True
    assert abs(cz_agent.wrap(stage_c["measured_conditional_phase_rad_raw"] - math.pi)) < 0.05
    assert stage_c["predistortion_residual_raw"] < 2e-4
    assert list((log_dir / "jobs").glob("*.json"))
