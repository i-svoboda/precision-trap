"""Analytical precision-dissipation laws for low-precision continual adaptation.

Implements the closed-form and quadrature expressions from Section 2:
  - ``benford_cauchy_erasure_prob``: parameter-free RTN dead-zone erasure (Proposition 3, Eq. 6).
  - ``coordinate_pareto_mse``: two-point local-cell MSE tradeoff (Theorem 1(a), Eq. 2).
  - ``expected_sr_subspace_leakage``: expected squared Frobenius leakage under independent
    unbiased stochastic rounding (Theorem 1(b), Eq. 3).
"""
from __future__ import annotations

import math
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

__all__ = [
    "benford_cauchy_erasure_prob",
    "coordinate_pareto_mse",
    "expected_sr_subspace_leakage",
]

# 16-point Gauss-Legendre nodes/weights on [0, 1] for Eq. 6 (analytic integrand, < 1e-15 error)
_BC_M: tuple[float, ...] = (
    0.005299532504175031, 0.0277124884633837, 0.06718439880608412, 0.1222977958224985,
    0.19106187779867811, 0.2709916111713863, 0.35919822461037054, 0.4524937450811813,
    0.5475062549188188, 0.6408017753896295, 0.7290083888286136, 0.8089381222013219,
    0.8777022041775016, 0.9328156011939159, 0.9722875115366163, 0.994700467495825,
)
_BC_W: tuple[float, ...] = (
    0.012403331720769146, 0.027817427993083777, 0.04094801365886101, 0.050995935888694825,
    0.05767801299851932, 0.06111822353910494, 0.06169511287246277, 0.05989718392143082,
    0.056219666135319986, 0.05110665355263597, 0.0449279193263648, 0.0379770217823224,
    0.030480140203519388, 0.022609027634007937, 0.014495005407781475, 0.006251095732702797,
)


def benford_cauchy_erasure_prob(tau: float) -> float:
    """Phase-averaged Benford-Cauchy RTN dead-zone erasure probability (Proposition 3, Eq. 6).

    Computes::

        (1 / ln 2) * int_0^1 (2 / pi) * arctan(tau / (2 * (1 + m))) / (1 + m) dm

    for a non-negative grid-to-update ratio ``tau = 2^{-p} * sigma_W / sigma_Delta``.

    Args:
        tau: Dimensionless ULP-to-signal ratio (``tau >= 0``).

    Returns:
        Predicted fraction of coordinates rounded to zero under RTN in ``[0.0, 1.0]``.
    """
    t = float(tau)
    if math.isnan(t) or t < 0.0:
        raise ValueError(f"tau must be >= 0, got {tau}.")
    if t == 0.0:
        return 0.0
    if math.isinf(t):
        return 1.0

    return float(sum(w * math.atan(t / (2.0 * (1.0 + m))) for m, w in zip(_BC_M, _BC_W)))


def coordinate_pareto_mse(delta: float, ulp: float, alpha: float = 1.0) -> float:
    """Local two-point coordinate MSE identity (Theorem 1(a), Eq. 2).

    Evaluates::

        delta**2 + alpha * |delta| * (ulp - 2 * |delta|)

    for a memoryless quantizer with retention ``alpha = q * ulp / |delta|`` where
    ``q in [0, 1]`` is the jump probability to ``sgn(delta) * ulp``. Setting ``alpha = 0``
    recovers RTN erasure (``delta**2``) and ``alpha = 1`` recovers unbiased stochastic
    rounding (``|delta| * (ulp - |delta|)``).

    Args:
        delta: Coordinate update magnitude (``0 <= |delta| <= ulp``).
        ulp: Local floating-point grid spacing (``ulp >= 0``).
        alpha: Effective retention factor (``0 <= alpha * |delta| <= ulp``).

    Returns:
        Expected squared quantization error ``E[(delta_hat - delta)^2]``.
    """
    d = abs(float(delta))
    u = float(ulp)
    a = float(alpha)
    if not (math.isfinite(d) and math.isfinite(u) and math.isfinite(a)):
        raise ValueError("delta, ulp, and alpha must be finite numbers.")
    if u < 0.0:
        raise ValueError(f"ulp must be >= 0, got {ulp}.")
    if a < 0.0:
        raise ValueError(f"alpha must be >= 0, got {alpha}.")
    tol = 1e-12 * max(1.0, u)
    if d > u + tol:
        raise ValueError(f"|delta|={d} exceeds local grid spacing ulp={u}.")
    if a * d > u + tol:
        raise ValueError(f"alpha * |delta|={a * d} exceeds ulp={u} (jump probability > 1).")
    return float(d * d + a * d * (u - 2.0 * d))


def expected_sr_subspace_leakage(
    delta_w: "torch.Tensor",
    ulp: "torch.Tensor | float",
    u0: "torch.Tensor",
) -> float:
    """Expected squared Frobenius leakage into ``u0`` under independent SR (Theorem 1(b), Eq. 3).

    Evaluates::

        E[||delta_w_hat @ u0||_F^2] = sum_{i,j} |delta_w_{ij}| * (u_{ij} - |delta_w_{ij}|) * ||(u0)_{j,:}||_2^2

    for an orthogonal update (``delta_w @ u0 = 0``) with sub-ULP entries
    (``|delta_w_{ij}| <= u_{ij}``). Any entries exceeding local spacing ``u_{ij}`` are
    clamped to ``u_{ij}`` so per-entry variances remain non-negative. Accepts either
    PyTorch tensors or NumPy arrays.

    Args:
        delta_w: Update matrix of shape ``[d_out, d_in]``.
        ulp: Scalar or broadcastable local grid spacing tensor/array ``u_{ij} >= 0``.
        u0: Orthonormal protected subspace basis of shape ``[d_in, k0]``.

    Returns:
        Expected squared Frobenius norm leakage ``E[||delta_w_hat @ u0||_F^2]``.
    """
    torch_mod = sys.modules.get("torch")
    use_torch = torch_mod is not None and any(
        isinstance(obj, torch_mod.Tensor) for obj in (delta_w, ulp, u0)
    )
    if use_torch:
        assert torch_mod is not None
        dw_t = (
            delta_w.detach()
            if isinstance(delta_w, torch_mod.Tensor)
            else torch_mod.as_tensor(delta_w)
        )
        u0_t = u0.detach() if isinstance(u0, torch_mod.Tensor) else torch_mod.as_tensor(u0)
        if dw_t.ndim != 2 or u0_t.ndim != 2:
            raise ValueError(
                f"Expected 2D tensors delta_w [d_out, d_in] and u0 [d_in, k0], "
                f"got {tuple(dw_t.shape)} and {tuple(u0_t.shape)}."
            )
        if dw_t.shape[1] != u0_t.shape[0]:
            raise ValueError(
                f"Inner dimension mismatch: delta_w has d_in={dw_t.shape[1]}, "
                f"u0 has {u0_t.shape[0]} rows."
            )
        dev = dw_t.device
        dw_f64 = dw_t.to(device=dev, dtype=torch_mod.float64)
        u0_f64 = u0_t.to(device=dev, dtype=torch_mod.float64)
        if isinstance(ulp, torch_mod.Tensor):
            u_t = ulp.detach().to(device=dev, dtype=torch_mod.float64)
        else:
            u_t = torch_mod.as_tensor(ulp, device=dev, dtype=torch_mod.float64)
        if not bool(torch_mod.isfinite(dw_f64).all().item()):
            raise ValueError("delta_w must contain only finite values.")
        if not bool(torch_mod.isfinite(u_t).all().item()):
            raise ValueError("ulp must contain only finite values.")
        if not bool(torch_mod.isfinite(u0_f64).all().item()):
            raise ValueError("u0 must contain only finite values.")
        if u_t.ndim > 2:
            raise ValueError(f"ulp must have at most 2 dimensions, got shape {tuple(u_t.shape)}.")
        try:
            u_b = torch_mod.broadcast_to(u_t, dw_f64.shape)
        except (RuntimeError, ValueError) as exc:
            raise ValueError(
                f"ulp shape {tuple(u_t.shape)} is not broadcastable to delta_w shape {tuple(dw_f64.shape)}."
            ) from exc
        if bool((u_b < 0.0).any().item()) or bool((u_t < 0.0).any().item()):
            raise ValueError("ulp spacing must be non-negative.")
        abs_dw = dw_f64.abs()
        abs_c = torch_mod.minimum(abs_dw, u_b)
        coord_var = abs_c * (u_b - abs_c)
        row_lev = (u0_f64 * u0_f64).sum(dim=1)
        return float((coord_var.sum(dim=0) * row_lev).sum().item())

    import numpy as np

    dw_np = np.asarray(delta_w, dtype=np.float64)
    u0_np = np.asarray(u0, dtype=np.float64)
    if dw_np.ndim != 2 or u0_np.ndim != 2:
        raise ValueError(
            f"Expected 2D arrays delta_w [d_out, d_in] and u0 [d_in, k0], "
            f"got {dw_np.shape} and {u0_np.shape}."
        )
    if dw_np.shape[1] != u0_np.shape[0]:
        raise ValueError(
            f"Inner dimension mismatch: delta_w has d_in={dw_np.shape[1]}, "
            f"u0 has {u0_np.shape[0]} rows."
        )
    u_np = np.asarray(ulp, dtype=np.float64)
    if not np.all(np.isfinite(dw_np)):
        raise ValueError("delta_w must contain only finite values.")
    if not np.all(np.isfinite(u_np)):
        raise ValueError("ulp must contain only finite values.")
    if not np.all(np.isfinite(u0_np)):
        raise ValueError("u0 must contain only finite values.")
    if u_np.ndim > 2:
        raise ValueError(f"ulp must have at most 2 dimensions, got shape {u_np.shape}.")
    try:
        u_b_np = np.broadcast_to(u_np, dw_np.shape)
    except ValueError as exc:
        raise ValueError(
            f"ulp shape {u_np.shape} is not broadcastable to delta_w shape {dw_np.shape}."
        ) from exc
    if np.any(u_b_np < 0.0) or np.any(u_np < 0.0):
        raise ValueError("ulp spacing must be non-negative.")
    abs_dw = np.abs(dw_np)
    abs_c = np.minimum(abs_dw, u_b_np)
    coord_var = abs_c * (u_b_np - abs_c)
    row_lev = np.sum(u0_np * u0_np, axis=1)
    return float(np.sum(np.sum(coord_var, axis=0) * row_lev))
