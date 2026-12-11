#!/usr/bin/env python3
"""Reusable zero-extra-dependency quantum physics & numerical primitives for QIQC agents.

Dependencies: Python 3.10+, numpy, scipy only.

Conventions:
  - Tensor ordering: big-endian ``|q0 q1 ... q_{n-1}>`` (``kron(op0, op1, ...)``).
  - Units: frequencies in GHz, times in ns (so ``f * t`` is dimensionless).
  - Unitary evolution: ``U(dt) = exp(-i 2*pi * H * dt)`` with ``H`` in GHz.
  - Lindblad master equation:
      ``d(rho)/dt = -i 2*pi [H, rho] + sum_k (L_k rho L_k^dag - 0.5 {L_k^dag L_k, rho})``
    where collapse operators ``L_k`` have units of ``ns^(-1/2)`` (e.g. ``sqrt(1/T1) * sm``).
"""

from __future__ import annotations

import concurrent.futures
import math
import os
import pickle
import time
from typing import Any, Callable, Iterable, Sequence

import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares


# ---------------------------------------------------------------------------
# Operators & Hilbert space helpers
# ---------------------------------------------------------------------------


def paulis() -> dict[str, np.ndarray]:
    """Return single-qubit Pauli and ladder operators in the {|0>, |1>} basis."""
    return {
        "I": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128),
        "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
        "Y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
        "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
        "sm": np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128),
        "sp": np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128),
    }


def boson_ops(dim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return truncated bosonic (a, a_dag, n) operators of dimension ``dim >= 2``."""
    if dim < 2:
        raise ValueError(f"dim must be >= 2, got {dim}")
    off = np.sqrt(np.arange(1, dim, dtype=np.float64))
    a = np.diag(off, k=1).astype(np.complex128)
    adag = a.conj().T
    n = np.diag(np.arange(dim, dtype=np.float64)).astype(np.complex128)
    return a, adag, n


def transmon_hamiltonian(omega_ghz: float, alpha_ghz: float, dim: int = 3) -> np.ndarray:
    """Duffing transmon Hamiltonian H/h = omega * n + (alpha/2) * a^dag a^dag a a (GHz)."""
    a, adag, n = boson_ops(dim)
    return omega_ghz * n + 0.5 * alpha_ghz * (adag @ adag @ a @ a)


def kron_all(*ops: np.ndarray) -> np.ndarray:
    """Big-endian Kronecker product of one or more operators/state vectors."""
    if not ops:
        raise ValueError("kron_all requires at least one array")
    out = np.asarray(ops[0], dtype=np.complex128)
    for op in ops[1:]:
        out = np.kron(out, np.asarray(op, dtype=np.complex128))
    return out


def embed_op(op: np.ndarray, target: int, dims: Sequence[int]) -> np.ndarray:
    """Embed local operator ``op`` on subsystem ``target`` in big-endian space ``dims``."""
    dims_list = [int(d) for d in dims]
    if not dims_list or any(d < 1 for d in dims_list):
        raise ValueError(f"dims must be positive integers, got {dims}")
    if target < 0 or target >= len(dims_list):
        raise IndexError(f"target {target} out of range for {len(dims_list)} subsystems")
    op_arr = np.asarray(op, dtype=np.complex128)
    expected = (dims_list[target], dims_list[target])
    if op_arr.shape != expected:
        raise ValueError(f"op shape {op_arr.shape} does not match target dim {expected}")
    factors = [
        op_arr if idx == target else np.eye(d, dtype=np.complex128)
        for idx, d in enumerate(dims_list)
    ]
    return kron_all(*factors)


# ---------------------------------------------------------------------------
# Quantum dynamics & fidelity metrics
# ---------------------------------------------------------------------------


def _slice_propagator(h_mat: np.ndarray, dt: float) -> np.ndarray:
    if np.allclose(h_mat, h_mat.conj().T, atol=1e-12, rtol=1e-12):
        evals, evecs = np.linalg.eigh(h_mat)
        phases = np.exp(-1.0j * 2.0 * np.pi * evals * dt)
        return (evecs * phases) @ evecs.conj().T
    return expm(-1.0j * 2.0 * np.pi * h_mat * dt)


def propagate_pwc(
    h_list: np.ndarray | Iterable[np.ndarray],
    dt: float,
    psi0: np.ndarray | None = None,
) -> np.ndarray:
    """Piecewise-constant propagator ``U = U_{N-1} ... U_0`` with ``U_k = exp(-i 2pi H_k dt)``.

    Args:
        h_list: Sequence or 3D array ``(N, d, d)`` of Hamiltonians in GHz.
        dt: Slice duration in ns.
        psi0: Optional initial state vector ``(d,)`` or column batch ``(d, m)``.
            If omitted, returns the total ``(d, d)`` propagator ``U``.
    """
    if isinstance(h_list, np.ndarray) and h_list.ndim == 3:
        h_arr = np.asarray(h_list, dtype=np.complex128)
        n_steps, dim, dim2 = h_arr.shape
        if dim != dim2:
            raise ValueError(f"Hamiltonian slices must be square, got {h_arr.shape}")
        if n_steps == 0:
            eye = np.eye(dim, dtype=np.complex128)
            return eye if psi0 is None else eye @ np.asarray(psi0, dtype=np.complex128)
        # Fast vectorized eigendecomposition when all slices are Hermitian.
        is_herm = np.allclose(h_arr, np.swapaxes(h_arr.conj(), -1, -2), atol=1e-12, rtol=1e-12)
        if is_herm:
            evals, evecs = np.linalg.eigh(h_arr)
            phases = np.exp(-1.0j * 2.0 * np.pi * evals * dt)
            unitaries = np.einsum("nij,nj,nkj->nik", evecs, phases, evecs.conj(), optimize=True)
        else:
            unitaries = np.array(
                [expm(-1.0j * 2.0 * np.pi * h_arr[k] * dt) for k in range(n_steps)],
                dtype=np.complex128,
            )
        if psi0 is None:
            u_tot = np.eye(dim, dtype=np.complex128)
            for k in range(n_steps):
                u_tot = unitaries[k] @ u_tot
            return u_tot
        state = np.asarray(psi0, dtype=np.complex128).copy()
        for k in range(n_steps):
            state = unitaries[k] @ state
        return state

    slices = [np.asarray(h, dtype=np.complex128) for h in h_list]
    if not slices:
        if psi0 is None:
            raise ValueError("h_list is empty and psi0 was not provided")
        return np.asarray(psi0, dtype=np.complex128).copy()
    dim = slices[0].shape[0]
    if psi0 is None:
        u_tot = np.eye(dim, dtype=np.complex128)
        for h_mat in slices:
            u_tot = _slice_propagator(h_mat, dt) @ u_tot
        return u_tot
    state = np.asarray(psi0, dtype=np.complex128).copy()
    for h_mat in slices:
        state = _slice_propagator(h_mat, dt) @ state
    return state


def propagate_lindblad_rk4(
    h_func: np.ndarray | Callable[[float], np.ndarray],
    c_ops: Sequence[np.ndarray],
    rho0: np.ndarray,
    t_grid: Sequence[float] | np.ndarray,
    *,
    check_physical: bool = True,
    trace_tol: float = 1e-3,
    eig_tol: float = 1e-3,
) -> np.ndarray:
    """Evolve density matrix ``rho0`` under the Lindblad master equation via 4th-order RK4.

    Args:
        h_func: Constant ``(d, d)`` Hamiltonian (GHz) or callable ``h_func(t_ns) -> (d, d)``.
        c_ops: Sequence of collapse operators ``L_k`` in units of ``ns^(-1/2)``.
        rho0: Initial density matrix ``(d, d)`` or pure state vector ``(d,)``.
        t_grid: 1D strictly increasing time grid in ns.
        check_physical: When True, raise ``FloatingPointError`` if the density matrix
            becomes non-finite, drifts in trace beyond ``trace_tol``, or develops a
            negative eigenvalue below ``-eig_tol`` (indicating RK4 step instability).
        trace_tol: Maximum allowed absolute trace drift from ``Tr(rho0)``.
        eig_tol: Maximum allowed negative eigenvalue magnitude.

    Returns:
        Density matrix trajectory of shape ``(len(t_grid), d, d)``.
    """
    ts = np.asarray(t_grid, dtype=np.float64)
    if ts.ndim != 1 or ts.size == 0:
        raise ValueError("t_grid must be a non-empty 1D array")
    if ts.size > 1 and np.any(np.diff(ts) <= 0):
        raise ValueError("t_grid must be strictly increasing")

    rho_init = np.asarray(rho0, dtype=np.complex128)
    if rho_init.ndim == 1:
        rho = np.outer(rho_init, rho_init.conj())
    elif rho_init.ndim == 2 and rho_init.shape[0] == rho_init.shape[1]:
        rho = rho_init.copy()
    else:
        raise ValueError(f"rho0 must be (d,) or (d, d), got {rho_init.shape}")

    dim = rho.shape[0]
    tr0 = float(np.real(np.trace(rho)))
    c_arrs = [np.asarray(c, dtype=np.complex128) for c in c_ops]
    c_dags = [c.conj().T for c in c_arrs]
    half_cdagc = sum(
        (0.5 * (cd @ c) for c, cd in zip(c_arrs, c_dags)),
        np.zeros((dim, dim), dtype=np.complex128),
    )

    if callable(h_func):
        get_h = lambda t: np.asarray(h_func(float(t)), dtype=np.complex128)
    else:
        h_const = np.asarray(h_func, dtype=np.complex128)
        get_h = lambda _t: h_const

    def _rhs(t_val: float, r_mat: np.ndarray) -> np.ndarray:
        h_mat = get_h(t_val)
        dr = -1.0j * 2.0 * np.pi * (h_mat @ r_mat - r_mat @ h_mat)
        if c_arrs:
            dr = dr - (half_cdagc @ r_mat + r_mat @ half_cdagc)
            for c_op, c_dag in zip(c_arrs, c_dags):
                dr = dr + (c_op @ r_mat @ c_dag)
        return dr

    traj = np.empty((ts.size, dim, dim), dtype=np.complex128)
    traj[0] = rho
    for idx in range(ts.size - 1):
        t0 = float(ts[idx])
        dt = float(ts[idx + 1] - ts[idx])
        k1 = _rhs(t0, rho)
        k2 = _rhs(t0 + 0.5 * dt, rho + 0.5 * dt * k1)
        k3 = _rhs(t0 + 0.5 * dt, rho + 0.5 * dt * k2)
        k4 = _rhs(t0 + dt, rho + dt * k3)
        rho = rho + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        rho = 0.5 * (rho + rho.conj().T)
        if not np.all(np.isfinite(rho)):
            raise FloatingPointError(
                f"propagate_lindblad_rk4 diverged to non-finite values at step {idx + 1} "
                f"(t={ts[idx + 1]:.6g}, dt={dt:.6g}); refine t_grid"
            )
        if check_physical:
            tr = float(np.real(np.trace(rho)))
            if abs(tr - tr0) > trace_tol:
                raise FloatingPointError(
                    f"propagate_lindblad_rk4 trace drift |{tr:.6g} - {tr0:.6g}| > {trace_tol:g} "
                    f"at step {idx + 1} (t={ts[idx + 1]:.6g}, dt={dt:.6g}); refine t_grid"
                )
            min_eig = float(np.min(np.linalg.eigvalsh(rho)))
            if min_eig < -eig_tol:
                raise FloatingPointError(
                    f"propagate_lindblad_rk4 lost positivity (min_eig={min_eig:.6g} < -{eig_tol:g}) "
                    f"at step {idx + 1} (t={ts[idx + 1]:.6g}, dt={dt:.6g}); refine t_grid"
                )
        traj[idx + 1] = rho
    return traj


def _psd_sqrt(mat: np.ndarray) -> np.ndarray:
    herm = 0.5 * (mat + mat.conj().T)
    evals, evecs = np.linalg.eigh(herm)
    evals = np.clip(evals, 0.0, None)
    return (evecs * np.sqrt(evals)) @ evecs.conj().T


def state_fidelity(a: np.ndarray, b: np.ndarray) -> float:
    """Quantum state fidelity F(a, b) in [0, 1] for pure states or density matrices."""
    arr_a = np.asarray(a, dtype=np.complex128)
    arr_b = np.asarray(b, dtype=np.complex128)
    if arr_a.ndim == 1 and arr_b.ndim == 1:
        val = float(abs(np.vdot(arr_a, arr_b)) ** 2)
    elif arr_a.ndim == 1 and arr_b.ndim == 2:
        val = float(np.real(np.vdot(arr_a, arr_b @ arr_a)))
    elif arr_a.ndim == 2 and arr_b.ndim == 1:
        val = float(np.real(np.vdot(arr_b, arr_a @ arr_b)))
    elif arr_a.ndim == 2 and arr_b.ndim == 2:
        sqrt_a = _psd_sqrt(arr_a)
        inner = sqrt_a @ arr_b @ sqrt_a
        inner = 0.5 * (inner + inner.conj().T)
        evals = np.clip(np.linalg.eigvalsh(inner), 0.0, None)
        val = float(np.sum(np.sqrt(evals)) ** 2)
    else:
        raise ValueError(f"Unsupported shapes for state_fidelity: {arr_a.shape}, {arr_b.shape}")
    return float(np.clip(val, 0.0, 1.0))


def process_fidelity_subspace(
    u_full: np.ndarray,
    u_target: np.ndarray,
    comp_indices: Sequence[int] | None = None,
) -> tuple[float, float]:
    """Average gate fidelity and leakage on a computational subspace (Pedersen et al. 2007).

    Returns:
        ``(avg_gate_fidelity, leakage)`` where
        ``F_avg = (|Tr(U_target^dag U_c)|^2 + Tr(U_c^dag U_c)) / (d * (d + 1))``
        and ``leakage = 1 - Tr(U_c^dag U_c) / d``.
    """
    u_f = np.asarray(u_full, dtype=np.complex128)
    u_t = np.asarray(u_target, dtype=np.complex128)
    if comp_indices is not None:
        idx = list(comp_indices)
        u_c = u_f[np.ix_(idx, idx)]
    else:
        u_c = u_f
    if u_c.shape != u_t.shape or u_c.ndim != 2 or u_c.shape[0] != u_c.shape[1]:
        raise ValueError(f"Subspace unitary {u_c.shape} does not match target {u_t.shape}")
    dim = u_t.shape[0]
    overlap = float(abs(np.trace(u_t.conj().T @ u_c)) ** 2)
    subspace_norm = float(np.real(np.trace(u_c.conj().T @ u_c)))
    f_avg = (overlap + subspace_norm) / (dim * (dim + 1))
    leakage = max(0.0, 1.0 - subspace_norm / dim)
    return float(np.clip(f_avg, 0.0, 1.0)), float(leakage)


# ---------------------------------------------------------------------------
# Calibration, nonlinear fitting & uncertainty quantification
# ---------------------------------------------------------------------------


def ramsey_4proj_phase(
    p_ym: float,
    p_yp: float,
    p_xm: float,
    p_xp: float,
    shots: int | tuple[int, int, int, int] | None = None,
) -> tuple[float, float | None]:
    """Extract Ramsey phase ``atan2(p_yp - p_ym, p_xp - p_xm)`` and 1-sigma shot noise.

    Args:
        p_ym, p_yp, p_xm, p_xp: Measured excited-state probabilities for the four
            tomography projections (-Y, +Y, -X, +X).
        shots: Optional shot count per projection (scalar or 4-tuple).

    Returns:
        ``(phi_rad, sigma_phi_rad)``; ``sigma_phi_rad`` is ``None`` when ``shots`` is omitted.
    """
    sx = float(p_xp) - float(p_xm)
    sy = float(p_yp) - float(p_ym)
    phi = float(math.atan2(sy, sx))
    if shots is None:
        return phi, None
    if isinstance(shots, (tuple, list)):
        if len(shots) != 4:
            raise ValueError("shots tuple must have length 4: (n_ym, n_yp, n_xm, n_xp)")
        n_ym, n_yp, n_xm, n_xp = (int(n) for n in shots)
    else:
        n_ym = n_yp = n_xm = n_xp = int(shots)
    if min(n_ym, n_yp, n_xm, n_xp) <= 0:
        raise ValueError("shots must be positive")
    r2 = sx * sx + sy * sy
    if r2 <= 0.0:
        return phi, float("nan")

    def _bvar(p: float, n: int) -> float:
        pc = min(1.0, max(0.0, float(p)))
        return pc * (1.0 - pc) / n

    var_sx = _bvar(p_xp, n_xp) + _bvar(p_xm, n_xm)
    var_sy = _bvar(p_yp, n_yp) + _bvar(p_ym, n_ym)
    var_phi = (sy * sy * var_sx + sx * sx * var_sy) / (r2 * r2)
    return phi, float(math.sqrt(max(0.0, var_phi)))


def fit_with_uncertainty(
    resid_fn: Callable[[np.ndarray], np.ndarray],
    x0: Sequence[float] | np.ndarray,
    *,
    bounds: tuple[Any, Any] = (-np.inf, np.inf),
    sigma_y: float | np.ndarray | None = None,
    absolute_sigma: bool | None = None,
    rcond: float = 1e-12,
    **lsq_kwargs: Any,
) -> dict[str, Any]:
    """Nonlinear least-squares fit with SVD-stabilized Jacobian covariance & 1-sigma errors."""
    x0_arr = np.asarray(x0, dtype=np.float64)
    if sigma_y is not None:
        sig_arr = np.asarray(sigma_y, dtype=np.float64)
        if np.any(sig_arr <= 0):
            raise ValueError("sigma_y must be strictly positive")
        wrapped = lambda x: np.asarray(resid_fn(x), dtype=np.float64) / sig_arr
    else:
        wrapped = lambda x: np.asarray(resid_fn(x), dtype=np.float64)

    res = least_squares(wrapped, x0_arr, bounds=bounds, **lsq_kwargs)
    m = int(res.fun.size)
    p = int(res.x.size)
    dof = m - p
    raw_resid = np.asarray(resid_fn(res.x), dtype=np.float64)
    rms = float(np.sqrt(np.mean(raw_resid**2))) if raw_resid.size else float("nan")
    chi2_red = float((2.0 * res.cost) / dof) if dof > 0 else float("nan")

    jac = np.asarray(res.jac, dtype=np.float64)
    _, svals, vt = np.linalg.svd(jac, full_matrices=False)
    thresh = rcond * svals[0] if svals.size and svals[0] > 0 else 0.0
    inv_s2 = np.where(svals > thresh, 1.0 / np.maximum(svals, 1e-300) ** 2, 0.0)
    jtj_inv = (vt.T * inv_s2) @ vt

    use_abs = (sigma_y is not None) if absolute_sigma is None else bool(absolute_sigma)
    if m < p or (dof <= 0 and not use_abs):
        cov = np.full((p, p), np.nan, dtype=np.float64)
        sigma = np.full(p, np.nan, dtype=np.float64)
    else:
        scale = 1.0 if use_abs else chi2_red
        cov = jtj_inv * scale
        sigma = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    return {
        "x": res.x,
        "sigma": sigma,
        "cov": cov,
        "rms": rms,
        "chi2_red": chi2_red,
        "cost": float(res.cost),
        "dof": dof,
        "success": bool(res.success),
        "message": str(res.message),
        "nfev": int(res.nfev),
    }


def fit_damped_cosine(
    ts: Sequence[float] | np.ndarray,
    ys: Sequence[float] | np.ndarray,
    *,
    f_min: float | None = None,
    f_max: float | None = None,
    sigma_y: float | np.ndarray | None = None,
    n_grid: int = 400,
) -> dict[str, Any]:
    """Fit ``offset + amp * exp(-t / t2) * cos(2*pi*f*t + phi)`` via separable scan + TRF.

    Uses a linear cos/sin frequency scan to avoid local-minimum aliasing before
    polishing with bounded nonlinear least squares (parameterized by ``gamma = 1/t2 >= 0``).
    """
    t_arr = np.asarray(ts, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)
    if t_arr.ndim != 1 or y_arr.ndim != 1 or t_arr.size != y_arr.size or t_arr.size < 5:
        raise ValueError("ts and ys must be 1D arrays of equal length >= 5")

    order = np.argsort(t_arr)
    t_sorted = t_arr[order]
    y_sorted = y_arr[order]
    span = float(t_sorted[-1] - t_sorted[0])
    if span <= 0:
        raise ValueError("ts must span a positive interval")
    diffs = np.diff(t_sorted)
    pos_diffs = diffs[diffs > 0]
    med_dt = float(np.median(pos_diffs)) if pos_diffs.size else span / t_sorted.size

    lo_f = float(f_min) if f_min is not None else max(1e-6, 0.25 / span)
    hi_f = float(f_max) if f_max is not None else max(lo_f * 2.0, 0.48 / med_dt)
    if hi_f <= lo_f:
        raise ValueError(f"f_max ({hi_f}) must exceed f_min ({lo_f})")

    freqs = np.linspace(lo_f, hi_f, max(64, int(n_grid)))
    ones = np.ones_like(t_arr)
    scores = np.empty(freqs.size, dtype=np.float64)
    lin_params: list[tuple[float, float, float]] = []
    for idx, freq in enumerate(freqs):
        ang = 2.0 * np.pi * freq * t_arr
        design = np.column_stack([ones, np.cos(ang), np.sin(ang)])
        coef, *_ = np.linalg.lstsq(design, y_arr, rcond=None)
        resid = y_arr - design @ coef
        scores[idx] = float(np.dot(resid, resid))
        lin_params.append((float(coef[0]), float(coef[1]), float(coef[2])))

    # Pick up to 3 well-separated candidate frequencies from the linear scan.
    min_sep = max(1, freqs.size // 40)
    cand_indices: list[int] = []
    for idx in np.argsort(scores):
        i = int(idx)
        if all(abs(i - prev) >= min_sep for prev in cand_indices):
            cand_indices.append(i)
            if len(cand_indices) >= 3:
                break

    # Rough decay-rate guess from first-half vs second-half amplitude.
    half = t_sorted.size // 2
    std_first = float(np.std(y_sorted[:half])) if half >= 2 else 1.0
    std_second = float(np.std(y_sorted[half:])) if (t_sorted.size - half) >= 2 else std_first
    if std_first > 0 and 0 < std_second < std_first:
        gamma_guess = min(5.0 / span, max(0.0, math.log(std_first / std_second) / (0.5 * span)))
    else:
        gamma_guess = 0.1 / span

    gamma_ub = 20.0 / max(med_dt, 1e-9)
    t_offset = 0.0 if t_sorted[0] >= 0.0 else float(t_sorted[0])

    def _model(p: np.ndarray) -> np.ndarray:
        off, amp, freq, phi, gamma = p
        return off + amp * np.exp(-gamma * (t_arr - t_offset)) * np.cos(
            2.0 * np.pi * freq * t_arr + phi
        )

    def _resid(p: np.ndarray) -> np.ndarray:
        return _model(p) - y_arr

    lb = np.array([-np.inf, 0.0, lo_f, -2.0 * np.pi, 0.0], dtype=np.float64)
    ub = np.array([np.inf, np.inf, hi_f, 2.0 * np.pi, gamma_ub], dtype=np.float64)

    best_fit: dict[str, Any] | None = None
    for ci in cand_indices:
        c0, cc, cs = lin_params[ci]
        amp0 = max(1e-6, math.hypot(cc, cs))
        phi0 = math.atan2(-cs, cc)
        x0 = np.array([c0, amp0, float(freqs[ci]), phi0, gamma_guess], dtype=np.float64)
        fit = fit_with_uncertainty(_resid, x0, bounds=(lb, ub), sigma_y=sigma_y, max_nfev=2000)
        if best_fit is None or fit["cost"] < best_fit["cost"]:
            best_fit = fit

    assert best_fit is not None
    off, amp_shifted, freq, phi, gamma = [float(v) for v in best_fit["x"]]
    # Wrap phase to (-pi, pi]
    phi = float((phi + math.pi) % (2.0 * math.pi) - math.pi)
    s_off, s_amp_shifted, s_freq, s_phi, s_gamma = [float(v) for v in best_fit["sigma"]]
    if t_offset < 0.0:
        # Convert internal shifted amplitude amp_shifted * exp(-gamma * (t - t_offset))
        # back to t = 0: amp = amp_shifted * exp(gamma * t_offset) (gamma*t_offset <= 0, no overflow).
        scale = math.exp(gamma * t_offset)
        amp = amp_shifted * scale
        cov_ag = best_fit["cov"][np.ix_([1, 4], [1, 4])]
        if np.all(np.isfinite(cov_ag)):
            grad = np.array([scale, amp * t_offset], dtype=np.float64)
            s_amp = float(math.sqrt(max(0.0, float(grad @ cov_ag @ grad))))
        else:
            s_amp = float("nan")
    else:
        amp = amp_shifted
        s_amp = s_amp_shifted
    t2 = float(1.0 / gamma) if gamma > 1e-12 else float("inf")
    s_t2 = float(s_gamma / (gamma * gamma)) if gamma > 1e-12 else float("inf")
    return {
        "offset": off,
        "amp": amp,
        "freq": freq,
        "phi": phi,
        "gamma": gamma,
        "t2": t2,
        "sigma": {
            "offset": s_off,
            "amp": s_amp,
            "freq": s_freq,
            "phi": s_phi,
            "gamma": s_gamma,
            "t2": s_t2,
        },
        "rms": best_fit["rms"],
        "chi2_red": best_fit["chi2_red"],
        "success": best_fit["success"],
    }


def bootstrap_ci(
    samples: Sequence[Any] | np.ndarray,
    stat_fn: Callable[[np.ndarray], float],
    *,
    n_boot: int = 500,
    ci: float = 0.95,
    seed: int = 0,
) -> dict[str, float]:
    """Non-parametric percentile bootstrap confidence interval over axis 0 of ``samples``."""
    arr = np.asarray(samples)
    if arr.shape[0] < 2:
        raise ValueError("bootstrap_ci requires at least 2 samples")
    if not (0.0 < ci < 1.0):
        raise ValueError(f"ci must be in (0, 1), got {ci}")
    rng = np.random.default_rng(seed)
    n = arr.shape[0]
    est = float(stat_fn(arr))
    boot = np.empty(int(n_boot), dtype=np.float64)
    for k in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        boot[k] = float(stat_fn(arr[idx]))
    alpha = 0.5 * (1.0 - ci)
    lo, hi = np.quantile(boot, [alpha, 1.0 - alpha])
    return {
        "estimate": est,
        "low": float(lo),
        "high": float(hi),
        "std": float(np.std(boot, ddof=1)),
        "ci": float(ci),
        "n_boot": int(n_boot),
    }


# ---------------------------------------------------------------------------
# Live wall-clock budget & benchmarked parallel map
# ---------------------------------------------------------------------------


def remaining_budget_s(now: float | None = None) -> float | None:
    """Return remaining seconds until ``QIQC_DEADLINE_EPOCH`` (or ``None`` if unset)."""
    raw = os.environ.get("QIQC_DEADLINE_EPOCH")
    if not raw:
        return None
    try:
        deadline = float(raw)
    except ValueError:
        return None
    if not math.isfinite(deadline):
        return None
    cur = time.time() if now is None else float(now)
    return max(0.0, deadline - cur)


def budget_fraction(now: float | None = None) -> float | None:
    """Return elapsed fraction of the run budget in ``[0.0, 1.0]`` (or ``None`` if unset)."""
    raw_s = os.environ.get("QIQC_START_EPOCH")
    raw_d = os.environ.get("QIQC_DEADLINE_EPOCH")
    if not raw_s or not raw_d:
        return None
    try:
        start_ts = float(raw_s)
        deadline_ts = float(raw_d)
    except ValueError:
        return None
    if not (math.isfinite(start_ts) and math.isfinite(deadline_ts) and deadline_ts > start_ts):
        return None
    cur = time.time() if now is None else float(now)
    return float(min(1.0, max(0.0, (cur - start_ts) / (deadline_ts - start_ts))))


def benchmark_and_map(
    fn: Callable[[Any], Any],
    items: Sequence[Any],
    *,
    max_workers: int | None = None,
    min_parallel_items: int = 4,
    min_item_time_s: float = 0.002,
) -> tuple[list[Any], dict[str, Any]]:
    """Benchmark ``fn(items[0])``, estimate runtime, and map across processes when worthwhile.

    Falls back safely to sequential execution when the workload is tiny or ``fn``/items
    are not picklable (e.g. closures or lambdas).
    """
    seq = list(items)
    n = len(seq)
    if n == 0:
        return [], {
            "n_items": 0,
            "first_s": 0.0,
            "est_serial_s": 0.0,
            "total_s": 0.0,
            "workers": 1,
            "parallel": False,
        }

    t_start = time.perf_counter()
    first_res = fn(seq[0])
    first_s = time.perf_counter() - t_start
    est_serial_s = first_s * n

    if n == 1:
        return [first_res], {
            "n_items": 1,
            "first_s": first_s,
            "est_serial_s": est_serial_s,
            "total_s": first_s,
            "workers": 1,
            "parallel": False,
        }

    cpu_count = os.cpu_count() or 1
    workers = min(n - 1, max(1, int(max_workers) if max_workers is not None else cpu_count))
    use_parallel = workers > 1 and n >= int(min_parallel_items) and first_s >= float(min_item_time_s)
    if use_parallel:
        try:
            pickle.dumps(fn)
            for item in seq[1:]:
                pickle.dumps(item)
        except (pickle.PicklingError, TypeError, AttributeError):
            use_parallel = False

    if use_parallel:
        try:
            pool = concurrent.futures.ProcessPoolExecutor(max_workers=workers)
        except (OSError, PermissionError):
            use_parallel = False
            workers = 1
            rest = [fn(item) for item in seq[1:]]
        else:
            try:
                with pool:
                    rest = list(pool.map(fn, seq[1:]))
            except (
                pickle.PicklingError,
                concurrent.futures.process.BrokenProcessPool,
            ):
                use_parallel = False
                workers = 1
                rest = [fn(item) for item in seq[1:]]
    else:
        workers = 1
        rest = [fn(item) for item in seq[1:]]

    total_s = time.perf_counter() - t_start
    return [first_res, *rest], {
        "n_items": n,
        "first_s": first_s,
        "est_serial_s": est_serial_s,
        "total_s": total_s,
        "workers": workers,
        "parallel": use_parallel,
    }
