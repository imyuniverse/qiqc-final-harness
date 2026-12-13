"""Analytical and numerical verification tests for harness/qlib.py."""

import math
import pathlib
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "harness"))

import qlib


def _slow_square(x: int) -> int:
    time.sleep(0.005)
    return x * x


def test_operators_commutators_and_embedding():
    p = qlib.paulis()
    # [X, Y] = 2i Z, sm|1> = |0>, sp|0> = |1>
    assert np.allclose(p["X"] @ p["Y"] - p["Y"] @ p["X"], 2.0j * p["Z"])
    assert np.allclose(p["sm"] @ np.array([0.0, 1.0]), np.array([1.0, 0.0]))
    assert np.allclose(p["sp"] @ np.array([1.0, 0.0]), np.array([0.0, 1.0]))

    a, adag, n = qlib.boson_ops(5)
    comm = a @ adag - adag @ a
    # Exact canonical commutator on truncated Fock space up to level d-2
    assert np.allclose(comm[:4, :4], np.eye(4))
    assert np.allclose(np.diag(n), np.arange(5))

    h_tr = qlib.transmon_hamiltonian(5.1, -0.315, dim=4)
    expected_levels = np.array([0.0, 5.1, 2 * 5.1 - 0.315, 3 * 5.1 - 3 * 0.315])
    assert np.allclose(np.diag(h_tr), expected_levels)

    # Big-endian embedding: embed(Z, 0, [2, 3]) == kron(Z, I_3)
    emb0 = qlib.embed_op(p["Z"], 0, [2, 3])
    assert np.allclose(emb0, qlib.kron_all(p["Z"], np.eye(3)))
    emb1 = qlib.embed_op(n[:3, :3], 1, [2, 3])
    assert np.allclose(emb1, qlib.kron_all(np.eye(2), n[:3, :3]))

    with pytest.raises(ValueError):
        qlib.boson_ops(1)
    with pytest.raises(IndexError):
        qlib.embed_op(p["X"], 2, [2, 2])


def test_propagate_pwc_matches_exact_rabi_flopping():
    p = qlib.paulis()
    # H = (Omega/2) X -> P_1(t) = sin^2(pi * Omega * t)
    omega_ghz = 0.025  # 25 MHz
    dt = 0.5  # ns
    n_steps = 40  # total 20 ns = half period -> P_1 = 1
    h_stack = np.broadcast_to(0.5 * omega_ghz * p["X"], (n_steps, 2, 2)).copy()

    psi0 = np.array([1.0, 0.0], dtype=np.complex128)
    psi_final = qlib.propagate_pwc(h_stack, dt, psi0=psi0)
    assert abs(psi_final[1]) ** 2 == pytest.approx(1.0, abs=1e-12)

    # Full propagator consistency & unitarity
    u_tot = qlib.propagate_pwc(list(h_stack[:15]), dt)
    assert np.allclose(u_tot.conj().T @ u_tot, np.eye(2), atol=1e-12)
    t_15 = 15 * dt
    p1_num = abs((u_tot @ psi0)[1]) ** 2
    p1_exact = math.sin(math.pi * omega_ghz * t_15) ** 2
    assert p1_num == pytest.approx(p1_exact, abs=1e-12)


def test_propagate_lindblad_rk4_matches_exact_t1_t2_decay():
    p = qlib.paulis()
    t1_ns = 40.0
    tphi_ns = 60.0
    detuning_ghz = 0.05  # 50 MHz

    # Pure dephasing collapse rate: L_phi = sqrt(1 / (2 * T_phi)) * Z
    # Gives total coherence decay rate 1/T2 = 1/(2*T1) + 1/T_phi.
    gamma1 = 1.0 / t1_ns
    gamma_phi = 1.0 / tphi_ns
    t2_expected = 1.0 / (0.5 * gamma1 + gamma_phi)

    h_mat = 0.5 * detuning_ghz * p["Z"]
    c_ops = [
        math.sqrt(gamma1) * p["sm"],
        math.sqrt(0.5 * gamma_phi) * p["Z"],
    ]
    psi_plus = np.array([1.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
    t_grid = np.linspace(0.0, 40.0, 401)
    traj = qlib.propagate_lindblad_rk4(h_mat, c_ops, psi_plus, t_grid)

    # Trace preservation and Hermiticity along trajectory
    traces = np.real(np.trace(traj, axis1=1, axis2=2))
    assert np.allclose(traces, 1.0, atol=1e-9)
    assert np.allclose(traj, np.swapaxes(traj.conj(), -1, -2), atol=1e-12)

    # Analytical P_1(t) = 0.5 * exp(-t / T1)
    p1_num = np.real(traj[:, 1, 1])
    p1_exact = 0.5 * np.exp(-t_grid / t1_ns)
    assert np.allclose(p1_num, p1_exact, atol=1e-7)

    # Analytical |rho_01(t)| = 0.5 * exp(-t / T2) and Ramsey X expectation
    coh_num = np.abs(traj[:, 0, 1])
    coh_exact = 0.5 * np.exp(-t_grid / t2_expected)
    assert np.allclose(coh_num, coh_exact, atol=1e-7)

    # Time-dependent Hamiltonian callable also works
    traj_td = qlib.propagate_lindblad_rk4(lambda _t: h_mat, c_ops, psi_plus, t_grid[:21])
    assert np.allclose(traj_td, traj[:21], atol=1e-12)


def test_state_and_subspace_process_fidelity():
    psi0 = np.array([1.0, 0.0], dtype=np.complex128)
    psi_plus = np.array([1.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
    rho_mix = 0.5 * np.eye(2, dtype=np.complex128)

    assert qlib.state_fidelity(psi0, psi0) == pytest.approx(1.0, abs=1e-12)
    assert qlib.state_fidelity(psi0, psi_plus) == pytest.approx(0.5, abs=1e-12)
    assert qlib.state_fidelity(psi0, rho_mix) == pytest.approx(0.5, abs=1e-12)
    assert qlib.state_fidelity(rho_mix, rho_mix) == pytest.approx(1.0, abs=1e-12)
    assert qlib.state_fidelity(np.outer(psi0, psi0.conj()), rho_mix) == pytest.approx(0.5, abs=1e-12)

    # 3-level unitary where |0> stays ideal, |1> leaks into |2> by angle theta
    theta = 0.2
    u_full = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(theta), -math.sin(theta)],
            [0.0, math.sin(theta), math.cos(theta)],
        ],
        dtype=np.complex128,
    )
    f_avg, leak = qlib.process_fidelity_subspace(u_full, np.eye(2), comp_indices=[0, 1])
    # Exact analytical Pedersen values for U_c = diag(1, cos(theta)):
    # |Tr(U_c)|^2 = (1 + cos(theta))^2, Tr(U_c^dag U_c) = 1 + cos^2(theta)
    expected_leak = 0.5 * math.sin(theta) ** 2
    expected_favg = ((1.0 + math.cos(theta)) ** 2 + (1.0 + math.cos(theta) ** 2)) / 6.0
    assert leak == pytest.approx(expected_leak, abs=1e-12)
    assert f_avg == pytest.approx(expected_favg, abs=1e-12)


def test_ramsey_4proj_phase_and_shot_noise_matches_monte_carlo():
    phi_true = 1.15
    vis = 0.88
    p_xp = 0.5 + 0.5 * vis * math.cos(phi_true)
    p_xm = 0.5 - 0.5 * vis * math.cos(phi_true)
    p_yp = 0.5 + 0.5 * vis * math.sin(phi_true)
    p_ym = 0.5 - 0.5 * vis * math.sin(phi_true)

    phi_est, sig_est = qlib.ramsey_4proj_phase(p_ym, p_yp, p_xm, p_xp, shots=2000)
    assert phi_est == pytest.approx(phi_true, abs=1e-12)
    assert sig_est is not None and sig_est > 0

    rng = np.random.default_rng(12345)
    n_mc = 4000
    s_xp = rng.binomial(2000, p_xp, size=n_mc) / 2000.0
    s_xm = rng.binomial(2000, p_xm, size=n_mc) / 2000.0
    s_yp = rng.binomial(2000, p_yp, size=n_mc) / 2000.0
    s_ym = rng.binomial(2000, p_ym, size=n_mc) / 2000.0
    mc_phis = np.arctan2(s_yp - s_ym, s_xp - s_xm)
    mc_std = float(np.std(mc_phis, ddof=1))
    assert sig_est == pytest.approx(mc_std, rel=0.06)

    # Zero-contrast degenerate point returns nan uncertainty cleanly
    _, sig_nan = qlib.ramsey_4proj_phase(0.5, 0.5, 0.5, 0.5, shots=1000)
    assert math.isnan(sig_nan)


def test_fit_with_uncertainty_matches_exact_ols_and_damped_cosine():
    rng = np.random.default_rng(42)
    x = np.linspace(0.0, 10.0, 50)
    sigma_true = 0.25
    y = 1.5 + 2.3 * x + rng.normal(0.0, sigma_true, size=x.size)

    fit = qlib.fit_with_uncertainty(
        lambda p: (p[0] + p[1] * x) - y,
        x0=[0.0, 0.0],
        sigma_y=sigma_true,
    )
    design = np.column_stack([np.ones_like(x), x])
    cov_exact = (sigma_true**2) * np.linalg.inv(design.T @ design)
    assert fit["success"]
    assert np.allclose(fit["cov"], cov_exact, rtol=1e-5, atol=1e-7)
    assert np.allclose(fit["sigma"], np.sqrt(np.diag(cov_exact)), rtol=1e-5)

    # Damped cosine recovery on noisy Ramsey data with nonzero t0 and phase
    ts = np.linspace(4.0, 204.0, 101)
    true_off, true_amp, true_f, true_phi, true_t2 = 0.48, 0.44, 0.037, -0.85, 95.0
    ys = (
        true_off
        + true_amp * np.exp(-ts / true_t2) * np.cos(2.0 * np.pi * true_f * ts + true_phi)
        + rng.normal(0.0, 0.008, size=ts.size)
    )
    dc = qlib.fit_damped_cosine(ts, ys, sigma_y=0.008)
    assert dc["success"]
    assert dc["freq"] == pytest.approx(true_f, abs=5e-4)
    assert dc["t2"] == pytest.approx(true_t2, rel=0.08)
    assert dc["amp"] == pytest.approx(true_amp, abs=0.03)
    assert dc["phi"] == pytest.approx(true_phi, abs=0.08)
    assert dc["sigma"]["freq"] > 0 and dc["sigma"]["t2"] > 0


def test_bootstrap_ci_budget_and_benchmark_and_map(monkeypatch):
    rng = np.random.default_rng(7)
    samples = rng.normal(loc=5.0, scale=1.0, size=400)
    ci = qlib.bootstrap_ci(samples, np.mean, n_boot=600, ci=0.95, seed=1)
    assert ci["estimate"] == pytest.approx(float(np.mean(samples)), abs=1e-12)
    assert ci["low"] < ci["estimate"] < ci["high"]
    sem = float(np.std(samples, ddof=1) / math.sqrt(samples.size))
    assert ci["std"] == pytest.approx(sem, rel=0.15)
    assert (ci["high"] - ci["low"]) == pytest.approx(2.0 * 1.96 * sem, rel=0.15)

    # Budget helpers
    monkeypatch.delenv("QIQC_START_EPOCH", raising=False)
    monkeypatch.delenv("QIQC_DEADLINE_EPOCH", raising=False)
    assert qlib.remaining_budget_s() is None
    assert qlib.budget_fraction() is None

    monkeypatch.setenv("QIQC_START_EPOCH", "1000.0")
    monkeypatch.setenv("QIQC_DEADLINE_EPOCH", "2000.0")
    assert qlib.remaining_budget_s(now=1250.0) == pytest.approx(750.0)
    assert qlib.budget_fraction(now=1250.0) == pytest.approx(0.25)
    assert qlib.remaining_budget_s(now=2500.0) == 0.0
    assert qlib.budget_fraction(now=2500.0) == 1.0

    # benchmark_and_map: unpicklable closure falls back to sequential cleanly
    res_seq, stats_seq = qlib.benchmark_and_map(lambda v: v + 10, [1, 2, 3, 4, 5], max_workers=2)
    assert res_seq == [11, 12, 13, 14, 15]
    assert stats_seq["parallel"] is False
    assert stats_seq["n_items"] == 5

    # Picklable top-level function with nontrivial work runs parallel and preserves order
    res_par, stats_par = qlib.benchmark_and_map(
        _slow_square, [2, 3, 4, 5, 6], max_workers=2, min_parallel_items=4, min_item_time_s=0.001
    )
    assert res_par == [4, 9, 16, 25, 36]
    assert stats_par["n_items"] == 5
    assert stats_par["first_s"] >= 0.001


def _fail_on_three(x: int) -> int:
    time.sleep(0.005)
    if x == 3:
        raise ValueError("business failure on 3")
    return x * 2


def test_p1_regressions_dof_negative_ts_business_exc_and_rk4_stability():
    from scipy.integrate import solve_ivp
    from scipy.linalg import expm

    # P1#3: dof <= 0 without absolute_sigma must report true dof and NaN cov/sigma
    fit_eq = qlib.fit_with_uncertainty(lambda p: np.array([p[0] - 1.0, p[1] - 2.0]), [0.0, 0.0])
    assert fit_eq["dof"] == 0
    assert math.isnan(fit_eq["chi2_red"])
    assert np.all(np.isnan(fit_eq["cov"]))
    assert np.all(np.isnan(fit_eq["sigma"]))

    # With known sigma_y (absolute_sigma=True) and m == p, covariance is still well-defined
    fit_abs = qlib.fit_with_uncertainty(
        lambda p: np.array([p[0] - 1.0, p[1] - 2.0]), [0.0, 0.0], sigma_y=0.5
    )
    assert fit_abs["dof"] == 0
    assert np.allclose(fit_abs["sigma"], [0.5, 0.5], atol=1e-6)

    # Underdetermined m < p is always NaN
    fit_under = qlib.fit_with_uncertainty(lambda p: np.array([p[0] + p[1] - 3.0]), [0.0, 0.0], sigma_y=0.5)
    assert fit_under["dof"] == -1
    assert np.all(np.isnan(fit_under["sigma"]))

    # P1#4: fit_damped_cosine on negative start times converts amp and sigma["amp"] back to t=0
    rng = np.random.default_rng(99)
    ts_neg = np.linspace(-10.0, 40.0, 121)
    true_off, true_amp0, true_f, true_phi, true_t2 = 0.5, 0.4, 0.05, 0.3, 50.0
    ys_neg = (
        true_off
        + true_amp0 * np.exp(-ts_neg / true_t2) * np.cos(2.0 * np.pi * true_f * ts_neg + true_phi)
        + rng.normal(0.0, 0.002, size=ts_neg.size)
    )
    dc_neg = qlib.fit_damped_cosine(ts_neg, ys_neg, sigma_y=0.002)
    assert dc_neg["success"]
    assert dc_neg["amp"] == pytest.approx(true_amp0, abs=0.01)
    assert dc_neg["t2"] == pytest.approx(true_t2, rel=0.05)
    assert math.isfinite(dc_neg["sigma"]["amp"]) and dc_neg["sigma"]["amp"] > 0

    # P1#5: benchmark_and_map must propagate business exceptions directly (not swallow & rerun serially)
    with pytest.raises(ValueError, match="business failure on 3"):
        qlib.benchmark_and_map(
            _fail_on_three, [1, 2, 3, 4, 5], max_workers=2, min_parallel_items=4, min_item_time_s=0.001
        )

    # P1#6a: propagate_lindblad_rk4 raises FloatingPointError on stiff large-step instability
    p = qlib.paulis()
    with pytest.raises(FloatingPointError):
        qlib.propagate_lindblad_rk4(
            0.5 * p["Z"],
            [math.sqrt(50.0) * p["sm"]],
            np.array([0.0, 1.0], dtype=np.complex128),
            np.linspace(0.0, 5.0, 6),
        )

    # P1#6b: Cross-check time-dependent h_func(t) & non-uniform t_grid against scipy solve_ivp DOP853
    c_ops = [math.sqrt(1.0 / 30.0) * p["sm"], math.sqrt(1.0 / 80.0) * p["Z"]]

    def h_td(t_ns: float) -> np.ndarray:
        return 0.04 * math.cos(0.15 * t_ns) * p["Z"] + 0.03 * math.sin(0.2 * t_ns) * p["X"]

    psi0 = np.array([math.cos(0.4), math.sin(0.4) * np.exp(0.5j)], dtype=np.complex128)
    rho0 = np.outer(psi0, psi0.conj())
    # Strictly increasing non-uniform grid
    t_grid = np.concatenate([np.linspace(0.0, 4.0, 81), np.linspace(4.0, 12.0, 121)[1:]])
    traj_rk4 = qlib.propagate_lindblad_rk4(h_td, c_ops, rho0, t_grid)

    def _ode_rhs(t_val: float, y_flat: np.ndarray) -> np.ndarray:
        r = y_flat.reshape((2, 2))
        h_m = h_td(t_val)
        dr = -1.0j * 2.0 * np.pi * (h_m @ r - r @ h_m)
        for c in c_ops:
            cd = c.conj().T
            cdc = cd @ c
            dr = dr + c @ r @ cd - 0.5 * (cdc @ r + r @ cdc)
        return dr.ravel()

    sol = solve_ivp(
        _ode_rhs,
        (float(t_grid[0]), float(t_grid[-1])),
        rho0.ravel(),
        method="DOP853",
        t_eval=t_grid,
        rtol=1e-11,
        atol=1e-13,
    )
    assert sol.success
    traj_dop = sol.y.T.reshape((-1, 2, 2))
    assert np.max(np.abs(traj_rk4 - traj_dop)) < 1e-7

    # Independent scipy.linalg.expm cross-check for propagate_pwc with time-varying non-commuting slices
    dt_ns = 0.25
    h_slices = np.array([h_td(k * dt_ns) for k in range(40)], dtype=np.complex128)
    u_pwc = qlib.propagate_pwc(h_slices, dt_ns)
    u_expm = np.eye(2, dtype=np.complex128)
    for h_m in h_slices:
        u_expm = expm(-1.0j * 2.0 * np.pi * h_m * dt_ns) @ u_expm
    assert np.max(np.abs(u_pwc - u_expm)) < 1e-13


def test_sparse_operators_ground_state_and_pwc_evolution():
    sp_p = qlib.sparse_paulis()
    a_sp, adag_sp, n_sp = qlib.sparse_boson_ops(4)
    a_dn, adag_dn, n_dn = qlib.boson_ops(4)
    assert np.allclose(a_sp.toarray(), a_dn)
    assert np.allclose(adag_sp.toarray(), adag_dn)
    assert np.allclose(n_sp.toarray(), n_dn)

    # 6-qubit transverse-field Ising model (dim = 64 -> exercises Lanczos eigsh path)
    n_q = 6
    dims = [2] * n_q
    h_ising = sum(
        -0.5 * (qlib.sparse_embed_op(sp_p["Z"], i, dims) @ qlib.sparse_embed_op(sp_p["Z"], i + 1, dims))
        for i in range(n_q - 1)
    ) + sum(-0.35 * qlib.sparse_embed_op(sp_p["X"], i, dims) for i in range(n_q))

    evals_sp, evecs_sp = qlib.ground_state_sparse(h_ising, k=3, which="SA")
    evals_dn, _ = np.linalg.eigh(h_ising.toarray())
    assert np.allclose(evals_sp, evals_dn[:3], atol=1e-9)
    # Verify eigenvector equation H|v> = E|v>
    for j in range(3):
        resid = h_ising @ evecs_sp[:, j] - evals_sp[j] * evecs_sp[:, j]
        assert np.linalg.norm(resid) < 1e-9

    # Small system dense fallback (dim = 4) and non-Hermitian rejection
    h_small = qlib.sparse_kron_all(sp_p["Z"], sp_p["Z"]) + 0.2 * qlib.sparse_kron_all(sp_p["X"], sp_p["I"])
    ev_s, _ = qlib.ground_state_sparse(h_small, k=2)
    assert np.allclose(ev_s, np.linalg.eigvalsh(h_small.toarray())[:2], atol=1e-12)
    with pytest.raises(ValueError, match="Hermitian"):
        qlib.ground_state_sparse(sp_p["sm"], k=1)

    # 5-qubit (dim=32) time-varying non-commuting sparse PWC evolution vs dense propagate_pwc
    dims5 = [2] * 5
    hx = sum(qlib.sparse_embed_op(sp_p["X"], i, dims5) for i in range(5))
    hzz = sum(
        qlib.sparse_embed_op(sp_p["Z"], i, dims5) @ qlib.sparse_embed_op(sp_p["Z"], i + 1, dims5)
        for i in range(4)
    )
    h_slices_sp = [0.02 * math.cos(0.3 * k) * hx + 0.03 * math.sin(0.2 * k) * hzz for k in range(12)]
    psi0 = np.zeros(32, dtype=np.complex128)
    psi0[0] = 1.0
    psi_sp = qlib.propagate_sparse_pwc(h_slices_sp, 0.4, psi0)
    psi_dn = qlib.propagate_pwc([h.toarray() for h in h_slices_sp], 0.4, psi0)
    assert np.allclose(psi_sp, psi_dn, atol=1e-11)

    # 10-qubit (dim=1024) sparse evolution preserves norm cleanly without forming dense 1024x1024
    dims10 = [2] * 10
    h10 = 0.01 * qlib.sparse_embed_op(sp_p["X"], 0, dims10) + 0.02 * (
        qlib.sparse_embed_op(sp_p["Z"], 0, dims10) @ qlib.sparse_embed_op(sp_p["Z"], 9, dims10)
    )
    psi10 = np.zeros(1024, dtype=np.complex128)
    psi10[0] = 1.0
    out10 = qlib.propagate_sparse_pwc([h10, h10], 0.5, psi10)
    assert np.linalg.norm(out10) == pytest.approx(1.0, abs=1e-12)


def test_propagate_lindblad_adaptive_stiff_bdf_and_time_dependent_rk45():
    p = qlib.paulis()
    # Stiff system where fixed-step RK4 on dt=1 ns explodes: BDF solves it accurately!
    gamma = 50.0  # ns^-1
    t_grid = np.array([0.0, 0.02, 0.1, 1.0, 5.0])
    traj_bdf = qlib.propagate_lindblad_adaptive(
        0.5 * p["Z"],
        [math.sqrt(gamma) * p["sm"]],
        np.array([0.0, 1.0], dtype=np.complex128),
        t_grid,
        method="BDF",
        rtol=1e-8,
        atol=1e-10,
    )
    p1_exact = np.exp(-gamma * t_grid)
    assert np.allclose(np.real(traj_bdf[:, 1, 1]), p1_exact, atol=1e-6)
    assert np.allclose(np.real(np.trace(traj_bdf, axis1=1, axis2=2)), 1.0, atol=1e-8)

    # Time-dependent h_func(t) with RK45 agrees with fine-grid RK4
    c_ops = [math.sqrt(1.0 / 35.0) * p["sm"], math.sqrt(1.0 / 90.0) * p["Z"]]
    h_td = lambda t: 0.04 * math.cos(0.15 * t) * p["Z"] + 0.03 * math.sin(0.2 * t) * p["X"]
    psi0 = np.array([math.cos(0.3), math.sin(0.3) * np.exp(0.4j)], dtype=np.complex128)
    t_fine = np.linspace(0.0, 10.0, 201)
    traj_rk4 = qlib.propagate_lindblad_rk4(h_td, c_ops, psi0, t_fine)
    traj_rk45 = qlib.propagate_lindblad_adaptive(h_td, c_ops, psi0, t_fine, method="RK45", rtol=1e-8, atol=1e-10)
    assert np.max(np.abs(traj_rk4 - traj_rk45)) < 1e-6


def test_choi_ptm_process_fidelity_and_qpt_cptp_reconstruction():
    p = qlib.paulis()

    # 1) Depolarizing channel E(rho) = (1 - p_err) rho + p_err * I/2
    p_err = 0.12
    kraus_dep = [
        math.sqrt(1.0 - 0.75 * p_err) * p["I"],
        math.sqrt(0.25 * p_err) * p["X"],
        math.sqrt(0.25 * p_err) * p["Y"],
        math.sqrt(0.25 * p_err) * p["Z"],
    ]
    choi_dep = qlib.kraus_to_choi(kraus_dep)
    rho_test = np.array([[0.7, 0.2 - 0.15j], [0.2 + 0.15j, 0.3]], dtype=np.complex128)
    out_choi = qlib.apply_choi(choi_dep, rho_test)
    out_kraus = sum(k @ rho_test @ k.conj().T for k in kraus_dep)
    assert np.allclose(out_choi, out_kraus, atol=1e-13)

    f_ent, f_avg = qlib.process_fidelity_choi(choi_dep, p["I"])
    assert f_ent == pytest.approx(1.0 - 0.75 * p_err, abs=1e-12)
    assert f_avg == pytest.approx(1.0 - 0.5 * p_err, abs=1e-12)

    ptm_dep = qlib.choi_to_ptm(choi_dep)
    assert np.allclose(ptm_dep, np.diag([1.0, 1.0 - p_err, 1.0 - p_err, 1.0 - p_err]), atol=1e-12)

    # 2) PTM composition identity R(E2 o E1) == R(E2) @ R(E1) with amplitude damping + Rx rotation
    theta = 0.7
    u_rx = math.cos(theta / 2.0) * p["I"] - 1.0j * math.sin(theta / 2.0) * p["X"]
    gamma = 0.15
    k_ad = [
        np.array([[1.0, 0.0], [0.0, math.sqrt(1.0 - gamma)]], dtype=np.complex128),
        np.array([[0.0, math.sqrt(gamma)], [0.0, 0.0]], dtype=np.complex128),
    ]
    choi_rx = qlib.kraus_to_choi([u_rx])
    choi_ad = qlib.kraus_to_choi(k_ad)
    choi_comp = qlib.kraus_to_choi([k @ u_rx for k in k_ad])
    assert np.allclose(
        qlib.choi_to_ptm(choi_comp),
        qlib.choi_to_ptm(choi_ad) @ qlib.choi_to_ptm(choi_rx),
        atol=1e-12,
    )

    # 3) QPT reconstruction on 6 Pauli eigenstates with synthetic noise + Dykstra CPTP projection
    probes = [
        np.array([1.0, 0.0], dtype=np.complex128),
        np.array([0.0, 1.0], dtype=np.complex128),
        np.array([1.0, 1.0], dtype=np.complex128) / math.sqrt(2.0),
        np.array([1.0, -1.0], dtype=np.complex128) / math.sqrt(2.0),
        np.array([1.0, 1.0j], dtype=np.complex128) / math.sqrt(2.0),
        np.array([1.0, -1.0j], dtype=np.complex128) / math.sqrt(2.0),
    ]
    rng = np.random.default_rng(2026)
    noisy_outs = []
    for psi in probes:
        clean = qlib.apply_choi(choi_comp, psi)
        noise = rng.normal(0.0, 0.008, size=(2, 2)) + 1.0j * rng.normal(0.0, 0.008, size=(2, 2))
        noise = 0.5 * (noise + noise.conj().T)
        noisy_outs.append(clean + noise)

    qpt = qlib.reconstruct_choi_qpt(probes, noisy_outs, project_cptp=True)
    assert qpt["cp_min_eig"] >= -1e-10
    assert qpt["tp_err"] < 1e-7
    f_rec, _ = qlib.process_fidelity_choi(qpt["choi"], choi_comp)
    assert f_rec > 0.995

    # Rank-deficient probe set must be rejected
    with pytest.raises(ValueError, match="rank-deficient"):
        qlib.reconstruct_choi_qpt([probes[0]] * 4, noisy_outs[:4])


