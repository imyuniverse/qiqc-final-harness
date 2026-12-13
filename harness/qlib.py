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
from scipy import sparse as sp
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.optimize import least_squares
from scipy.sparse.linalg import eigsh, expm_multiply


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


# ---------------------------------------------------------------------------
# Sparse Hamiltonians, large-system evolution & adaptive Lindblad solver
# ---------------------------------------------------------------------------


def sparse_paulis() -> dict[str, sp.csc_matrix]:
    """Return single-qubit Pauli and ladder operators as sparse ``csc_matrix``."""
    return {name: sp.csc_matrix(mat) for name, mat in paulis().items()}


def sparse_boson_ops(dim: int) -> tuple[sp.csc_matrix, sp.csc_matrix, sp.csc_matrix]:
    """Return truncated bosonic ``(a, a_dag, n)`` as sparse ``csc_matrix``."""
    if dim < 2:
        raise ValueError(f"dim must be >= 2, got {dim}")
    off = np.sqrt(np.arange(1, dim, dtype=np.float64))
    a = sp.diags([off], offsets=[1], shape=(dim, dim), format="csc", dtype=np.complex128)
    adag = a.conj().T.tocsc()
    n = sp.diags([np.arange(dim, dtype=np.float64)], offsets=[0], shape=(dim, dim), format="csc", dtype=np.complex128)
    return a, adag, n


def sparse_kron_all(*ops: Any) -> sp.csc_matrix:
    """Big-endian sparse Kronecker product of one or more operators."""
    if not ops:
        raise ValueError("sparse_kron_all requires at least one operator")
    out = ops[0] if sp.issparse(ops[0]) else sp.csc_matrix(np.asarray(ops[0], dtype=np.complex128))
    out = out.astype(np.complex128).tocsc()
    for op in ops[1:]:
        cur = op if sp.issparse(op) else sp.csc_matrix(np.asarray(op, dtype=np.complex128))
        out = sp.kron(out, cur.astype(np.complex128), format="csc")
    return out


def sparse_embed_op(op: Any, target: int, dims: Sequence[int]) -> sp.csc_matrix:
    """Embed local operator ``op`` on subsystem ``target`` in big-endian sparse space ``dims``."""
    dims_list = [int(d) for d in dims]
    if not dims_list or any(d < 1 for d in dims_list):
        raise ValueError(f"dims must be positive integers, got {dims}")
    if target < 0 or target >= len(dims_list):
        raise IndexError(f"target {target} out of range for {len(dims_list)} subsystems")
    op_sp = op if sp.issparse(op) else sp.csc_matrix(np.asarray(op, dtype=np.complex128))
    op_sp = op_sp.astype(np.complex128).tocsc()
    expected = (dims_list[target], dims_list[target])
    if op_sp.shape != expected:
        raise ValueError(f"op shape {op_sp.shape} does not match target dim {expected}")
    factors = [
        op_sp if idx == target else sp.eye(d, format="csc", dtype=np.complex128)
        for idx, d in enumerate(dims_list)
    ]
    return sparse_kron_all(*factors)


def ground_state_sparse(
    h_sparse: Any,
    k: int = 1,
    *,
    which: str = "SA",
    tol: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the ``k`` extremal eigenpairs of a Hermitian sparse matrix.

    Uses ``scipy.sparse.linalg.eigsh`` for large spaces and falls back to dense
    ``np.linalg.eigh`` when ``dim <= max(16, k + 2)`` so small systems never hit
    Lanczos dimension limits.

    Returns:
        ``(evals, evecs)`` where ``evecs[:, j]`` is the normalized eigenvector for ``evals[j]``.
    """
    h_mat = h_sparse if sp.issparse(h_sparse) else sp.csc_matrix(np.asarray(h_sparse, dtype=np.complex128))
    if h_mat.ndim != 2 or h_mat.shape[0] != h_mat.shape[1]:
        raise ValueError(f"h_sparse must be square, got {h_mat.shape}")
    dim = h_mat.shape[0]
    k_int = int(k)
    if k_int < 1 or k_int > dim:
        raise ValueError(f"k must satisfy 1 <= k <= {dim}, got {k}")
    if which not in ("SA", "LA"):
        raise ValueError(f"which must be 'SA' or 'LA', got {which!r}")
    asym = h_mat - h_mat.conj().T
    if asym.nnz > 0 and float(np.max(np.abs(asym.data))) > 1e-8:
        raise ValueError("h_sparse must be Hermitian")
    h_mat = 0.5 * (h_mat + h_mat.conj().T)

    if dim <= max(16, k_int + 2):
        dense = h_mat.toarray()
        dense = 0.5 * (dense + dense.conj().T)
        evals, evecs = np.linalg.eigh(dense)
        if which == "LA":
            evals = evals[::-1][:k_int]
            evecs = evecs[:, ::-1][:, :k_int]
        else:
            evals = evals[:k_int]
            evecs = evecs[:, :k_int]
        return np.asarray(evals, dtype=np.float64), np.asarray(evecs, dtype=np.complex128)

    evals, evecs = eigsh(h_mat, k=k_int, which=which, tol=tol)
    order = np.argsort(evals) if which == "SA" else np.argsort(evals)[::-1]
    return np.asarray(evals[order], dtype=np.float64), np.asarray(evecs[:, order], dtype=np.complex128)


def propagate_sparse_pwc(
    h_list: Iterable[Any],
    dt: float,
    psi0: np.ndarray,
) -> np.ndarray:
    """Evolve state vector ``psi0`` under piecewise-constant sparse Hamiltonians via ``expm_multiply``.

    Each slice applies ``exp(-i 2*pi * H_k * dt)`` directly to the state without forming
    a dense ``(d, d)`` propagator, scaling cleanly to 10-14+ qubits.
    """
    state = np.asarray(psi0, dtype=np.complex128).copy()
    if state.ndim not in (1, 2):
        raise ValueError(f"psi0 must be 1D (d,) or 2D (d, m), got {state.shape}")
    prefactor = -1.0j * 2.0 * np.pi * float(dt)
    for h_slice in h_list:
        h_sp = h_slice if sp.issparse(h_slice) else sp.csc_matrix(np.asarray(h_slice, dtype=np.complex128))
        if h_sp.shape != (state.shape[0], state.shape[0]):
            raise ValueError(f"Hamiltonian slice shape {h_sp.shape} does not match state dim {state.shape[0]}")
        state = expm_multiply(prefactor * h_sp, state)
    return np.asarray(state, dtype=np.complex128)


def propagate_lindblad_adaptive(
    h_func: np.ndarray | Callable[[float], np.ndarray],
    c_ops: Sequence[np.ndarray],
    rho0: np.ndarray,
    t_grid: Sequence[float] | np.ndarray,
    *,
    method: str = "RK45",
    rtol: float = 1e-7,
    atol: float = 1e-9,
    max_step: float = np.inf,
    check_physical: bool = True,
    trace_tol: float = 1e-3,
    eig_tol: float = 1e-3,
) -> np.ndarray:
    """Adaptive-step Lindblad master equation solver wrapping ``scipy.integrate.solve_ivp``.

    Use ``method='BDF'`` or ``'Radau'`` for stiff dissipative systems where fixed-step RK4
    would diverge or require impractically tiny time steps.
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
    if ts.size == 1:
        return rho.reshape((1, dim, dim))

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

    def _ode_rhs(t_val: float, y_flat: np.ndarray) -> np.ndarray:
        r_mat = y_flat.reshape((dim, dim))
        h_mat = get_h(t_val)
        dr = -1.0j * 2.0 * np.pi * (h_mat @ r_mat - r_mat @ h_mat)
        if c_arrs:
            dr = dr - (half_cdagc @ r_mat + r_mat @ half_cdagc)
            for c_op, c_dag in zip(c_arrs, c_dags):
                dr = dr + (c_op @ r_mat @ c_dag)
        return dr.ravel()

    sol = solve_ivp(
        _ode_rhs,
        (float(ts[0]), float(ts[-1])),
        rho.ravel(),
        method=method,
        t_eval=ts,
        rtol=rtol,
        atol=atol,
        max_step=max_step,
    )
    if not sol.success or sol.y.shape[1] != ts.size:
        raise FloatingPointError(f"propagate_lindblad_adaptive ({method}) failed: {sol.message}")

    traj = sol.y.T.reshape((ts.size, dim, dim))
    traj = 0.5 * (traj + np.swapaxes(traj.conj(), -1, -2))
    if not np.all(np.isfinite(traj)):
        raise FloatingPointError(f"propagate_lindblad_adaptive ({method}) produced non-finite values")
    if check_physical:
        for idx in range(ts.size):
            r_cur = traj[idx]
            tr = float(np.real(np.trace(r_cur)))
            if abs(tr - tr0) > trace_tol:
                raise FloatingPointError(
                    f"propagate_lindblad_adaptive trace drift |{tr:.6g} - {tr0:.6g}| > {trace_tol:g} at t={ts[idx]:.6g}"
                )
            min_eig = float(np.min(np.linalg.eigvalsh(r_cur)))
            if min_eig < -eig_tol:
                raise FloatingPointError(
                    f"propagate_lindblad_adaptive lost positivity (min_eig={min_eig:.6g} < -{eig_tol:g}) at t={ts[idx]:.6g}"
                )
    return traj


# ---------------------------------------------------------------------------
# Quantum channels, Choi matrices, Pauli transfer matrix & QPT
# ---------------------------------------------------------------------------


def kraus_to_choi(kraus_ops: Sequence[np.ndarray]) -> np.ndarray:
    """Convert Kraus operators ``{K_k}`` to the unnormalized Choi matrix ``Lambda``.

    Convention (``H_in (x) H_out``):
        ``Lambda = sum_{i,j} |i><j|_in (x) E(|i><j|)_out = sum_k |K_k>><<K_k|``
        where ``|K_k>> = K_k.T.reshape(-1)`` (column-stacking).
        Trace preservation corresponds to ``Tr_out(Lambda) = I_in`` and ``Tr(Lambda) = d_in``.
    """
    ops = [np.asarray(k, dtype=np.complex128) for k in kraus_ops]
    if not ops:
        raise ValueError("kraus_ops must be non-empty")
    shape = ops[0].shape
    if len(shape) != 2 or any(k.shape != shape for k in ops):
        raise ValueError("All Kraus operators must be 2D matrices of identical shape")
    d_out, d_in = shape
    choi = np.zeros((d_in * d_out, d_in * d_out), dtype=np.complex128)
    for k_op in ops:
        vec = k_op.T.reshape(-1)
        choi += np.outer(vec, vec.conj())
    return choi


def apply_choi(
    choi: np.ndarray,
    rho: np.ndarray,
    *,
    d_in: int | None = None,
    d_out: int | None = None,
) -> np.ndarray:
    """Apply Choi matrix ``choi`` (convention ``H_in (x) H_out``) to input density matrix ``rho``."""
    rho_arr = np.asarray(rho, dtype=np.complex128)
    if rho_arr.ndim == 1:
        rho_arr = np.outer(rho_arr, rho_arr.conj())
    if rho_arr.ndim != 2 or rho_arr.shape[0] != rho_arr.shape[1]:
        raise ValueError(f"rho must be square or 1D state vector, got {rho_arr.shape}")
    choi_arr = np.asarray(choi, dtype=np.complex128)
    if choi_arr.ndim != 2 or choi_arr.shape[0] != choi_arr.shape[1]:
        raise ValueError(f"choi must be square, got {choi_arr.shape}")
    in_dim = rho_arr.shape[0] if d_in is None else int(d_in)
    if in_dim != rho_arr.shape[0]:
        raise ValueError(f"rho dim {rho_arr.shape[0]} does not match d_in={in_dim}")
    if choi_arr.shape[0] % in_dim != 0:
        raise ValueError(f"choi dim {choi_arr.shape[0]} not divisible by d_in={in_dim}")
    out_dim = choi_arr.shape[0] // in_dim if d_out is None else int(d_out)
    if in_dim * out_dim != choi_arr.shape[0]:
        raise ValueError(f"choi shape {choi_arr.shape} incompatible with d_in={in_dim}, d_out={out_dim}")
    choi_4d = choi_arr.reshape((in_dim, out_dim, in_dim, out_dim))
    return np.einsum("ij,iajb->ab", rho_arr, choi_4d)


def _n_qubit_pauli_basis(n_qubits: int) -> list[np.ndarray]:
    p = paulis()
    single = [p["I"], p["X"], p["Y"], p["Z"]]
    basis = single
    for _ in range(n_qubits - 1):
        basis = [np.kron(a, b) for a in basis for b in single]
    return basis


def choi_to_ptm(choi: np.ndarray) -> np.ndarray:
    """Convert an ``n``-qubit Choi matrix (dim ``4^n x 4^n``) to the real Pauli Transfer Matrix.

    ``R_{ij} = (1 / d) * Tr(P_i E(P_j))`` with ``P_0 = I^{x n}``.
    """
    choi_arr = np.asarray(choi, dtype=np.complex128)
    if choi_arr.ndim != 2 or choi_arr.shape[0] != choi_arr.shape[1]:
        raise ValueError(f"choi must be square, got {choi_arr.shape}")
    dim_sq = choi_arr.shape[0]
    dim = int(round(math.sqrt(dim_sq)))
    if dim * dim != dim_sq or (dim & (dim - 1)) != 0 or dim < 2:
        raise ValueError(f"choi_to_ptm requires n-qubit dimension 4^n, got {choi_arr.shape}")
    n_qubits = int(round(math.log2(dim)))
    basis = _n_qubit_pauli_basis(n_qubits)
    m = len(basis)
    choi_4d = choi_arr.reshape((dim, dim, dim, dim))
    ptm = np.empty((m, m), dtype=np.float64)
    for j, pj in enumerate(basis):
        epj = np.einsum("ab,acbd->cd", pj, choi_4d)
        for i, pi_mat in enumerate(basis):
            ptm[i, j] = float(np.real(np.trace(pi_mat @ epj))) / dim
    return ptm


def process_fidelity_choi(
    choi: np.ndarray,
    target: np.ndarray,
) -> tuple[float, float]:
    """Return ``(entanglement_fidelity, avg_gate_fidelity)`` for a ``(d^2, d^2)`` Choi matrix.

    Args:
        choi: Channel Choi matrix of shape ``(d^2, d^2)`` in ``H_in (x) H_out`` convention.
        target: Either a target unitary ``U`` of shape ``(d, d)`` or a target Choi matrix
            of shape ``(d^2, d^2)``.
    """
    choi_arr = np.asarray(choi, dtype=np.complex128)
    tgt_arr = np.asarray(target, dtype=np.complex128)
    if choi_arr.ndim != 2 or choi_arr.shape[0] != choi_arr.shape[1]:
        raise ValueError(f"choi must be square, got {choi_arr.shape}")
    dim_sq = choi_arr.shape[0]
    dim = int(round(math.sqrt(dim_sq)))
    if dim * dim != dim_sq:
        raise ValueError(f"choi dimension must be a perfect square d^2, got {dim_sq}")

    if tgt_arr.shape == (dim, dim):
        vec_u = tgt_arr.T.reshape(-1)
        f_ent = float(np.real(np.vdot(vec_u, choi_arr @ vec_u))) / (dim * dim)
    elif tgt_arr.shape == (dim_sq, dim_sq):
        f_ent = state_fidelity(choi_arr / dim, tgt_arr / dim)
    else:
        raise ValueError(
            f"target must have shape ({dim}, {dim}) or ({dim_sq}, {dim_sq}), got {tgt_arr.shape}"
        )
    f_ent = float(np.clip(f_ent, 0.0, 1.0))
    tr_norm = float(np.real(np.trace(choi_arr))) / dim
    f_avg = float(np.clip((dim * f_ent + tr_norm) / (dim + 1), 0.0, 1.0))
    return f_ent, f_avg


def project_choi_cptp(
    choi: np.ndarray,
    *,
    d_in: int | None = None,
    max_iter: int = 200,
    tol: float = 1e-10,
) -> np.ndarray:
    """Project a Hermitian matrix onto the nearest CPTP Choi matrix via Dykstra's algorithm."""
    x = np.asarray(choi, dtype=np.complex128)
    if x.ndim != 2 or x.shape[0] != x.shape[1]:
        raise ValueError(f"choi must be square, got {x.shape}")
    x = 0.5 * (x + x.conj().T)
    n = x.shape[0]
    if d_in is None:
        in_dim = int(round(math.sqrt(n)))
        if in_dim * in_dim != n:
            raise ValueError(f"Specify d_in explicitly for non-square channel dim {n}")
    else:
        in_dim = int(d_in)
    if n % in_dim != 0:
        raise ValueError(f"choi dim {n} not divisible by d_in={in_dim}")
    out_dim = n // in_dim
    eye_in = np.eye(in_dim, dtype=np.complex128)
    eye_out = np.eye(out_dim, dtype=np.complex128)

    def _proj_cp(mat: np.ndarray) -> np.ndarray:
        h = 0.5 * (mat + mat.conj().T)
        evals, evecs = np.linalg.eigh(h)
        evals = np.clip(evals, 0.0, None)
        return (evecs * evals) @ evecs.conj().T

    def _proj_tp(mat: np.ndarray) -> np.ndarray:
        tr_out = np.einsum("iaja->ij", mat.reshape((in_dim, out_dim, in_dim, out_dim)))
        return mat + np.kron(eye_in - tr_out, eye_out) / out_dim

    p_inc = np.zeros_like(x)
    q_inc = np.zeros_like(x)
    for _ in range(int(max_iter)):
        x_prev = x
        y = _proj_cp(x + p_inc)
        p_inc = x + p_inc - y
        x = _proj_tp(y + q_inc)
        q_inc = y + q_inc - x
        scale = max(1.0, float(np.linalg.norm(x)))
        if max(float(np.linalg.norm(x - x_prev)), float(np.linalg.norm(x - y))) <= tol * scale:
            break
    # Final CP pass ensures strict PSD up to machine precision while keeping TP within tol.
    x = _proj_cp(x)
    tr_out = np.einsum("iaja->ij", x.reshape((in_dim, out_dim, in_dim, out_dim)))
    if np.linalg.norm(tr_out - eye_in) > 1e-6:
        x = _proj_tp(x)
        x = 0.5 * (x + x.conj().T)
    return x


def reconstruct_choi_qpt(
    rho_in_list: Sequence[np.ndarray],
    rho_out_list: Sequence[np.ndarray],
    *,
    project_cptp: bool = True,
) -> dict[str, Any]:
    """Linear-inversion Quantum Process Tomography with optional Dykstra CPTP projection.

    Args:
        rho_in_list: Sequence of ``M >= d_in^2`` input density matrices (or pure state vectors).
        rho_out_list: Corresponding measured output density matrices.
        project_cptp: When True, project the least-squares Choi estimate onto CPTP.

    Returns:
        Dict with ``choi``, ``choi_raw``, ``residual_rms``, ``cond_input``, ``cp_min_eig``, ``tp_err``.
    """
    if len(rho_in_list) != len(rho_out_list) or len(rho_in_list) == 0:
        raise ValueError("rho_in_list and rho_out_list must have equal non-zero length")

    ins = []
    outs = []
    for r_in, r_out in zip(rho_in_list, rho_out_list):
        ri = np.asarray(r_in, dtype=np.complex128)
        if ri.ndim == 1:
            ri = np.outer(ri, ri.conj())
        ro = np.asarray(r_out, dtype=np.complex128)
        if ro.ndim == 1:
            ro = np.outer(ro, ro.conj())
        ins.append(ri)
        outs.append(ro)

    d_in = ins[0].shape[0]
    d_out = outs[0].shape[0]
    if any(r.shape != (d_in, d_in) for r in ins) or any(r.shape != (d_out, d_out) for r in outs):
        raise ValueError("Inconsistent matrix dimensions across QPT input/output sets")
    if len(ins) < d_in * d_in:
        raise ValueError(f"QPT requires at least d_in^2={d_in * d_in} input states, got {len(ins)}")

    design = np.stack([r.reshape(-1) for r in ins], axis=0)
    targets = np.stack([r.reshape(-1) for r in outs], axis=0)
    svals = np.linalg.svd(design, compute_uv=False)
    cond = float(svals[0] / svals[-1]) if svals.size and svals[-1] > 0 else float("inf")
    if not math.isfinite(cond) or cond > 1e12:
        raise ValueError(f"QPT input probe set is rank-deficient / ill-conditioned (cond={cond:.2e})")

    sol, *_ = np.linalg.lstsq(design, targets, rcond=None)
    choi_raw = (
        sol.reshape((d_in, d_in, d_out, d_out))
        .transpose((0, 2, 1, 3))
        .reshape((d_in * d_out, d_in * d_out))
    )
    choi_raw = 0.5 * (choi_raw + choi_raw.conj().T)
    choi = project_choi_cptp(choi_raw, d_in=d_in) if project_cptp else choi_raw

    resids = [apply_choi(choi, ri, d_in=d_in, d_out=d_out) - ro for ri, ro in zip(ins, outs)]
    rms = float(np.sqrt(np.mean([np.mean(np.abs(d) ** 2) for d in resids])))
    min_eig = float(np.min(np.linalg.eigvalsh(0.5 * (choi + choi.conj().T))))
    tr_out = np.einsum("iaja->ij", choi.reshape((d_in, d_out, d_in, d_out)))
    tp_err = float(np.linalg.norm(tr_out - np.eye(d_in)))
    return {
        "choi": choi,
        "choi_raw": choi_raw,
        "residual_rms": rms,
        "cond_input": cond,
        "cp_min_eig": min_eig,
        "tp_err": tp_err,
    }
