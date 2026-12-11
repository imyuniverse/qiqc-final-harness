"""Unit and synthetic-physics end-to-end tests for harness/cz_agent.py."""

import json
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "harness"))

import cz_agent


class SyntheticCZDevice:
    """Deterministic mock MCP service implementing tunable-coupler net-zero CZ physics."""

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
        """Return P(1) for a Ramsey state |0> + exp(i*phi)|1> under post rotation."""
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

        # Realized flux through DAC + two-pole settling line
        realized = cz_agent.realized_flux(programmed, (self.amps, self.taus_ns))
        omegas = cz_agent.OMEGA_MAX * np.sqrt(np.abs(np.cos(np.pi * realized)))

        # 2) Single-qubit cryoscope or Ramsey during gate pulse
        if post and measure == (1,) and q1_super:
            # Physical phase under H = (omega(t) - OMEGA_MAX) |1><1|
            theta_rot = float(2 * math.pi * np.sum(omegas - cz_agent.OMEGA_MAX) * dt)
            phi = -theta_rot
            # Add conditional phase if q2 is excited at gate coupler bias
            if q2_pi and abs(coupler_flux - cz_agent.GATE_FLUX) < 0.05:
                omega_cross = cz_agent.OMEGA_2 + self.alpha_2_mhz * 1e-3
                j_ghz = self.j_mhz * 1e-3
                deltas = omegas - omega_cross
                # Adiabatic |11>-|02> dressed frequency shift (GHz)
                shift = 0.5 * (np.sqrt(deltas * deltas + 8.0 * j_ghz * j_ghz) - np.abs(deltas))
                # Only accumulate conditional phase while near the crossing
                weight = np.exp(-((deltas / 0.15) ** 2))
                phi_2q = float(2 * math.pi * np.sum(shift * weight) * dt)
                phi += phi_2q
            return self._sample_single(self._project_ramsey(phi, post), shots)

        if post and measure == (2,) and q2_super:
            # Single-qubit phase on q2 (virtual-Z calibration)
            phi_q2 = 0.37 + (0.12 if q1_pi else 0.0)
            return self._sample_single(self._project_ramsey(phi_q2, post), shots)

        # 3) Population transfer / leakage measurements (|11> -> |02>)
        if not post and measure == (1, 2):
            if not (q1_pi and q2_pi):
                # Computational inputs |00>, |01>, |10> have negligible |02> leakage
                return self._sample_two_qubit(2e-4, shots)
            # Detect net-zero pulse (signed mirrored halves) vs unipolar chevron/Rabi pulse
            is_netzero = len(programmed) >= 20 and np.min(programmed) < -0.05 and np.max(programmed) > 0.05
            if is_netzero:
                # Smooth net-zero CZ has very low leakage (< 1e-3)
                return self._sample_two_qubit(6e-4, shots)
            # Chevron or smooth-ramp Rabi: determine hold flux and effective hold time
            peak_flux = float(np.max(np.abs(programmed)))
            omega_hold = cz_agent.omega1(peak_flux)
            delta_mhz = (omega_hold - cz_agent.OMEGA_2) * 1e3 - self.alpha_2_mhz
            rate_mhz = math.sqrt(delta_mhz * delta_mhz + 2.0 * self.j_mhz * self.j_mhz)
            # Effective duration: subtract ramp-like tails if present
            near_peak = np.sum(np.abs(programmed) >= 0.99 * peak_flux) * dt
            t_ns = float(near_peak)
            p02 = 0.5 - 0.5 * math.cos(2 * math.pi * rate_mhz * 1e-3 * t_ns)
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
            # Exercise the /qsim_logs artifact pointer code path on every 5th job if enabled.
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
    # Keep tests brisk (< 2 s) while preserving full numerical identifiability.
    monkeypatch.setattr(cz_agent, "CRYO_N", 48)
    monkeypatch.setattr(cz_agent, "CRYO_SHOTS", 4096)
    monkeypatch.setattr(cz_agent, "GATE_SHOTS", 8000)
    monkeypatch.setattr(cz_agent, "IDLE_STEP", 0.008)
    monkeypatch.setattr(cz_agent, "CHEVRON_FLUXES", 7)
    monkeypatch.setattr(cz_agent, "CHEVRON_STEP", 15)
    monkeypatch.setattr(cz_agent, "RABI_STEP", 10)
    monkeypatch.setattr(cz_agent, "TUNE_STEP", 0.004)
    monkeypatch.setattr(cz_agent, "TUNE_GRID", 7)


def test_predistort_and_minimum_phase_math():
    line = ([0.22, 0.10], [1.4, 11.5])
    assert cz_agent.is_minimum_phase(*line)
    # Non-minimum-phase pole bank with sum(amps) >= 1 must be rejected.
    assert not cz_agent.is_minimum_phase([0.65, 0.45], [1.2, 12.0])

    cz_agent.STATE_DATA["alpha_2_mhz"] = -315.0
    intended = cz_agent.intended_netzero(0.010)
    assert abs(float(np.sum(intended))) < 1e-12  # net-zero by construction

    programmed = cz_agent.quantize_dac(cz_agent.predistort(intended, line))
    assert float(np.max(np.abs(programmed))) <= 0.70
    real = cz_agent.realized_flux(programmed, line)
    assert float(np.max(np.abs(real - intended))) < 1e-4


def test_fit_poles_recovers_truth_and_enforces_minimum_phase():
    true_amps = np.array([0.22, 0.10])
    true_taus = np.array([1.4, 11.5])
    n_max = 64
    theta = cz_agent._cryo_model(true_amps, true_taus, cz_agent.CRYO_AMP, n_max)
    # Add rotating-frame linear drift + constant offset (as in real Ramsey data)
    k = np.arange(n_max, dtype=float)
    theta_obs = theta - 2 * math.pi * cz_agent.OMEGA_MAX * cz_agent.DT * k + 0.42

    amps, taus, cost = cz_agent.fit_poles(theta_obs, cz_agent.CRYO_AMP, n_max)
    assert cz_agent.is_minimum_phase(amps, taus)
    assert cost < 1e-8
    assert np.allclose(amps, true_amps, atol=1e-3)
    assert np.allclose(taus, true_taus, atol=5e-2)

    # Pathological data should still return a minimum-phase inverse.
    rng = np.random.default_rng(7)
    noisy = theta_obs + rng.normal(0.0, 0.15, size=n_max)
    amps_n, taus_n, _ = cz_agent.fit_poles(noisy, cz_agent.CRYO_AMP, n_max)
    assert cz_agent.is_minimum_phase(amps_n, taus_n)


def test_refine_idle_null_signed_crossing_and_tangential():
    # Signed zero crossing midway between grid points
    null_true = 0.2683
    xs = np.linspace(0.245, 0.290, 7)
    rows_cross = [[float(x), 1800.0 * (x - null_true) + 3000.0 * (x - null_true) ** 2] for x in xs]
    est = cz_agent._refine_idle_null(rows_cross)
    assert est is not None
    assert abs(est - null_true) < 1e-4

    # Tangential all-positive curve without sign change
    rows_tang = [[float(x), 20000.0 * (x - null_true) ** 2 + 0.5] for x in xs]
    est_tang = cz_agent._refine_idle_null(rows_tang)
    assert est_tang is not None
    assert abs(est_tang - null_true) < 1e-4


def test_stage_rabi_actually_fits_measured_data(monkeypatch, tmp_path):
    """Regression test: stage_rabi previously omitted '- ps' from its residual."""
    device = SyntheticCZDevice(alpha_2_mhz=-315.0, j_mhz=12.4, seed=42)
    _configure_fast_campaign(monkeypatch, tmp_path, device)
    cz_agent.STATE_DATA.clear()
    crossing = cz_agent.freq_to_flux(cz_agent.OMEGA_2 - 0.315)

    out = cz_agent.stage_rabi(crossing)
    assert abs(out["j_mhz"] - 12.4) < 0.4
    assert abs(out["f_mhz"] - 12.4 * math.sqrt(2.0)) < 0.6


def test_stage_tune_handles_both_phase_signs_and_flat_secant(monkeypatch, tmp_path):
    """stage_tune should converge whether unwrapped phi_2Q crosses +pi or -pi, and survive ub==ua."""
    monkeypatch.setattr(cz_agent, "STATE", tmp_path / "tune_state")
    monkeypatch.setattr(cz_agent, "TUNE_STEP", 0.004)
    monkeypatch.setattr(cz_agent, "TUNE_GRID", 7)

    # Case 1: positive phase dropping from +4.1 down through +pi (unwrapped crosses -pi)
    def fake_measure_pos(dh: float, previous: float | None = None):
        true_phi = 4.1 - 100.0 * dh  # crosses +pi at dh = 0.009584
        raw = cz_agent.wrap(true_phi)
        unwrapped = raw if previous is None else previous + cz_agent.wrap(raw - previous)
        return raw, float(unwrapped)

    monkeypatch.setattr(cz_agent, "measure_at", fake_measure_pos)
    out_pos = cz_agent.stage_tune()
    assert abs(out_pos["delta_hold"] - (4.1 - math.pi) / 100.0) < 2e-4
    assert abs(cz_agent.wrap(out_pos["phi_2q_tuned"] - math.pi)) < 0.01

    # Case 2: negative phase rising from -4.1 up through -pi (unwrapped crosses +pi)
    def fake_measure_neg(dh: float, previous: float | None = None):
        true_phi = -(4.1 - 100.0 * dh)
        raw = cz_agent.wrap(true_phi)
        unwrapped = raw if previous is None else previous + cz_agent.wrap(raw - previous)
        return raw, float(unwrapped)

    monkeypatch.setattr(cz_agent, "measure_at", fake_measure_neg)
    out_neg = cz_agent.stage_tune()
    assert abs(out_neg["delta_hold"] - (4.1 - math.pi) / 100.0) < 2e-4
    assert abs(cz_agent.wrap(out_neg["phi_2q_tuned"] - math.pi)) < 0.01

    # Case 3: exact hit / flat bracket (ua == ub == pi) must not divide by zero
    def fake_measure_flat(dh: float, previous: float | None = None):
        raw = cz_agent.wrap(math.pi)
        unwrapped = raw if previous is None else previous + cz_agent.wrap(raw - previous)
        return raw, float(unwrapped)

    monkeypatch.setattr(cz_agent, "measure_at", fake_measure_flat)
    out_flat = cz_agent.stage_tune()
    assert abs(cz_agent.wrap(out_flat["phi_2q_tuned"] - math.pi)) < 1e-6


def test_single_stage_cli_progression_on_fresh_state(monkeypatch, tmp_path):
    """Regression test: running individual stages sequentially must not fail on missing downstream files."""
    device = SyntheticCZDevice(seed=101)
    _configure_fast_campaign(monkeypatch, tmp_path, device)

    for stage in ("idle", "cryo", "chevron", "rabi", "tune", "verify", "submit"):
        rc = cz_agent.main([stage])
        assert rc == 0

    assert len(device.submitted) == 1
    answer = device.submitted[0]["answer"]
    # 2 us idle at 8000 shots has ~1 kHz (~0.0006 Phi0) 1-sigma shot noise.
    assert abs(answer["stage_a"]["coupler_decoupling_flux_raw"] - device.idle_null) < 0.0025
    assert abs(answer["stage_a"]["alpha_2_mhz_raw"] - device.alpha_2_mhz) < 3.0
    assert abs(answer["stage_a"]["coupling_j_mhz_raw"] - device.j_mhz) < 0.4


def test_full_end_to_end_pipeline_with_artifact_pointer(monkeypatch, tmp_path):
    log_dir = tmp_path / "qsim_logs"
    monkeypatch.setenv("QIQC_LOG_DIR", str(log_dir))
    device = SyntheticCZDevice(seed=2026, artifact_dir=log_dir)
    _configure_fast_campaign(monkeypatch, tmp_path, device)

    rc = cz_agent.main(["all"])
    assert rc == 0
    assert len(device.submitted) == 1

    answer = device.submitted[0]["answer"]
    stage_a = answer["stage_a"]
    stage_b = answer["stage_b"]
    stage_c = answer["stage_c"]

    assert abs(stage_a["coupler_decoupling_flux_raw"] - device.idle_null) < 0.0025
    assert abs(stage_a["alpha_2_mhz_raw"] - device.alpha_2_mhz) < 3.0
    assert abs(stage_a["coupling_j_mhz_raw"] - device.j_mhz) < 0.4
    assert cz_agent.is_minimum_phase(
        stage_a["short_settling_amplitudes_raw"], stage_a["short_settling_tau_ns_raw"]
    )
    assert abs(sum(stage_b["intended_flux_samples"])) < 1e-10
    assert max(abs(x) for x in stage_b["programmed_dac_samples"]) <= 0.70
    assert abs(cz_agent.wrap(stage_c["measured_conditional_phase_rad_raw"] - math.pi)) < 0.03
    assert stage_c["measured_leakage_raw"] < 2e-3
    assert stage_c["predistortion_residual_raw"] < 2e-4
    # Confirm artifact-pointer path was exercised
    assert list((log_dir / "jobs").glob("*.json"))
