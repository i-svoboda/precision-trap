"""Streaming Frequent Directions C_0, factored softmax GGN-MC Fisher G_0,
and Gauss-Hermite gate-modulated K-FAC capability anchoring.

Includes:
  - Masked (``attention_mask == 1``) streaming Frequent Directions sketches for input
    covariance ``C_0_bar`` and output Fisher ``G_{0,T}``, stored as ``O(d * m)`` low-rank
    plus isotropic factors ``M = U diag(Lambda) U^T + (sigma_tail^2 + damp) I``.
  - Factored softmax GGN-MC pullback (default ``T = 3.0``) using an input-embedding grad
    hook so base weight gradients are not allocated.
  - 3-point Gauss-Hermite expected squared gate factor and K-FAC KL potential.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .adapter_state import (
    AdapterBankState,
    ModuleSpec,
    discover_target_modules,
    resolve_text_backbone_and_head,
)
from .bank_adapter import BankAdapterController, UnfoldedBankLinear
from .ledger import (
    DEFAULT_TARGET_MODULES,
    EXCLUDED_MULTIMODAL_SUBMODULES,
    atomic_torch_save,
    derive_seed,
    make_torch_rng,
)


KFAC_CACHE_SCHEMA_VERSION = "precision_trap_kfac_ggnmc_v2"
SUPPORTED_KFAC_CACHE_SCHEMAS = ("precision_trap_kfac_ggnmc_v2",)


def is_supported_kfac_cache_schema(schema_ver: Any) -> bool:
    """Return True for current or backward-compatible serialized K-FAC cache schemas."""
    return isinstance(schema_ver, str) and schema_ver.endswith(("_kfac_cache_v1", "_kfac_ggnmc_v2"))


@dataclass
class CapabilityAnchorConfig:
    """Explicit regularization configuration separating replay-free K-FAC from unlabeled logit-KL anchoring."""

    beta_kfac: float = 1.0
    gate_modulated: bool = True
    lambda_d0_unlabeled_anchor: float = 0.0

    def __post_init__(self) -> None:
        if self.beta_kfac < 0.0:
            raise ValueError(f"beta_kfac must be >= 0, got {self.beta_kfac}.")
        if self.lambda_d0_unlabeled_anchor < 0.0:
            raise ValueError(f"lambda_d0_unlabeled_anchor must be >= 0, got {self.lambda_d0_unlabeled_anchor}.")

    @property
    def is_replay_free(self) -> bool:
        return self.lambda_d0_unlabeled_anchor == 0.0

    @property
    def regularization_label(self) -> str:
        if self.is_replay_free:
            return "replay_free_gh_kfac" if self.gate_modulated else "replay_free_ungated_kfac"
        return (
            "gh_kfac_plus_unlabeled_d0_logit_kl_anchor"
            if self.gate_modulated
            else "ungated_kfac_plus_unlabeled_d0_logit_kl_anchor"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "beta_kfac": float(self.beta_kfac),
            "gate_modulated": bool(self.gate_modulated),
            "lambda_d0_unlabeled_anchor": float(self.lambda_d0_unlabeled_anchor),
            "is_replay_free": self.is_replay_free,
            "regularization_label": self.regularization_label,
        }


@dataclass
class LowRankIsotropicMetric:
    """Symmetric PSD operator ``M = U diag(eigvals) U^T + (tail_var + damp) I_d``.

    ``U`` has orthonormal columns in ``R^{d x k}``, ``eigvals >= 0``, and
    ``iso_floor = tail_var + damp > 0``. Supports ``O(d * k * r)`` application of
    ``M``, ``M^{1/2}``, and ``M^{-1/2}``.
    """

    U: torch.Tensor              # [d, k], fp32 orthonormal columns
    eigvals: torch.Tensor        # [k], fp32 >= 0
    tail_var: float              # residual tail variance floor sigma_tail^2 >= 0
    damp: float                  # Tikhonov damping > 0
    dim: int
    total_trace_exact: float = 0.0

    def __post_init__(self) -> None:
        if self.U.dtype != torch.float32 or self.eigvals.dtype != torch.float32:
            self.U = self.U.float()
            self.eigvals = self.eigvals.float()
        if self.tail_var < 0.0:
            raise ValueError(f"tail_var must be >= 0, got {self.tail_var}.")
        if self.damp <= 0.0 and self.tail_var <= 0.0:
            raise ValueError("LowRankIsotropicMetric requires tail_var + damp > 0 for SPD invertibility.")

    @property
    def iso_floor(self) -> float:
        return float(self.tail_var) + float(self.damp)

    @property
    def rank(self) -> int:
        return int(self.U.shape[1])

    @property
    def device(self) -> torch.device:
        return self.U.device

    def to(self, device: torch.device | str) -> "LowRankIsotropicMetric":
        dev = torch.device(device)
        return LowRankIsotropicMetric(
            U=self.U.to(device=dev, dtype=torch.float32),
            eigvals=self.eigvals.to(device=dev, dtype=torch.float32),
            tail_var=self.tail_var,
            damp=self.damp,
            dim=self.dim,
            total_trace_exact=self.total_trace_exact,
        )

    def apply(self, X: torch.Tensor) -> torch.Tensor:
        """Compute M @ X in O(d * k * r) for X of shape [d] or [d, r]."""
        mu = self.iso_floor
        U = self.U.to(device=X.device, dtype=torch.float32)
        ev = self.eigvals.to(device=X.device, dtype=torch.float32)
        xf = X.float()
        if xf.ndim == 1:
            if U.shape[1] == 0:
                return mu * xf
            return U @ (ev * (U.T @ xf)) + mu * xf
        if U.shape[1] == 0:
            return mu * xf
        return U @ (ev.unsqueeze(1) * (U.T @ xf)) + mu * xf

    def apply_sqrt(self, X: torch.Tensor) -> torch.Tensor:
        """Compute symmetric square root ``M^{1/2} @ X`` in ``O(d * k * r)``."""
        mu = self.iso_floor
        s_mu = math.sqrt(mu)
        U = self.U.to(device=X.device, dtype=torch.float32)
        ev = self.eigvals.to(device=X.device, dtype=torch.float32)
        xf = X.float()
        if U.shape[1] == 0:
            return s_mu * xf
        coeff = torch.sqrt((ev + mu).clamp(min=1e-30)) - s_mu
        if xf.ndim == 1:
            return U @ (coeff * (U.T @ xf)) + s_mu * xf
        return U @ (coeff.unsqueeze(1) * (U.T @ xf)) + s_mu * xf

    def apply_inv_sqrt(self, X: torch.Tensor) -> torch.Tensor:
        """Compute symmetric inverse square root ``M^{-1/2} @ X`` in ``O(d * k * r)``."""
        mu = self.iso_floor
        inv_s_mu = 1.0 / math.sqrt(mu)
        U = self.U.to(device=X.device, dtype=torch.float32)
        ev = self.eigvals.to(device=X.device, dtype=torch.float32)
        xf = X.float()
        if U.shape[1] == 0:
            return inv_s_mu * xf
        coeff = (1.0 / torch.sqrt((ev + mu).clamp(min=1e-30))) - inv_s_mu
        if xf.ndim == 1:
            return U @ (coeff * (U.T @ xf)) + inv_s_mu * xf
        return U @ (coeff.unsqueeze(1) * (U.T @ xf)) + inv_s_mu * xf

    def quad_form_vec(self, v: torch.Tensor) -> torch.Tensor:
        """Differentiable quadratic form v^T M v in O(d * k)."""
        mu = self.iso_floor
        U = self.U.to(device=v.device, dtype=torch.float32)
        ev = self.eigvals.to(device=v.device, dtype=torch.float32)
        vf = v.float()
        base = mu * torch.dot(vf, vf)
        if U.shape[1] == 0:
            return base
        proj = U.T @ vf
        return base + torch.sum(ev * (proj * proj))

    def top_subspace(self, k0: int) -> torch.Tensor:
        """Return top-k0 orthonormal eigenvectors [d, min(k0, k)] for protected subspace U_0."""
        k_use = min(int(k0), int(self.U.shape[1]))
        return self.U[:, :k_use].contiguous()

    def to_dense(self) -> torch.Tensor:
        """Materialize dense d x d matrix (intended for unit tests / small dimensions)."""
        eye = torch.eye(self.dim, dtype=torch.float32, device=self.device)
        if self.U.shape[1] == 0:
            return self.iso_floor * eye
        return (self.U * self.eigvals.unsqueeze(0)) @ self.U.T + self.iso_floor * eye

    def state_dict(self) -> dict[str, Any]:
        return {
            "U": self.U.detach().cpu(),
            "eigvals": self.eigvals.detach().cpu(),
            "tail_var": float(self.tail_var),
            "damp": float(self.damp),
            "dim": int(self.dim),
            "total_trace_exact": float(self.total_trace_exact),
        }

    @classmethod
    def from_state_dict(cls, d: dict[str, Any], device: torch.device | str = "cpu") -> "LowRankIsotropicMetric":
        dev = torch.device(device)
        return cls(
            U=d["U"].to(device=dev, dtype=torch.float32),
            eigvals=d["eigvals"].to(device=dev, dtype=torch.float32),
            tail_var=float(d["tail_var"]),
            damp=float(d["damp"]),
            dim=int(d["dim"]),
            total_trace_exact=float(d.get("total_trace_exact", 0.0)),
        )


class FrequentDirectionsSketch:
    """Streaming Frequent Directions covariance sketch (Liberty 2013; Ghashami et al. 2016).

    Tracks the running trace to form the residual tail-variance floor ``sigma_tail^2``
    while keeping ``S^T S <= X^T X`` in ``O(n * m * d)`` time.
    """

    def __init__(self, dim: int, sketch_rank: int, device: torch.device | str = "cpu") -> None:
        self.dim = int(dim)
        self.sketch_rank = max(1, min(int(sketch_rank), self.dim))
        self.device = torch.device(device)
        self._S = torch.zeros(0, self.dim, dtype=torch.float32, device=self.device)
        self.total_weight: float = 0.0
        self.trace_sum: float = 0.0

    @torch.no_grad()
    def update(self, rows: torch.Tensor, *, weight_count: float | None = None) -> None:
        """Stream a batch of valid (attention_mask == 1) rows [n, d] into the sketch."""
        if rows.numel() == 0:
            return
        X = rows.detach().to(device=self.device, dtype=torch.float32)
        if X.ndim != 2 or X.shape[1] != self.dim:
            raise ValueError(f"Expected 2D tensor [n, {self.dim}], got shape {tuple(X.shape)}.")
        n = X.shape[0]
        self.total_weight += float(n) if weight_count is None else float(weight_count)
        self.trace_sum += float((X * X).sum().item())

        # Process in bounded row blocks to keep SVD O(n * m * d) and low peak memory
        block = max(2 * self.sketch_rank, 64)
        for start in range(0, n, block):
            chunk = X[start : start + block]
            B = chunk if self._S.shape[0] == 0 else torch.cat([self._S, chunk], dim=0)
            self._S = self._compress_matrix(B)

    def _compress_matrix(self, B: torch.Tensor) -> torch.Tensor:
        _, S_vals, Vh = torch.linalg.svd(B, full_matrices=False)
        m = self.sketch_rank
        if S_vals.shape[0] <= m:
            nz = S_vals > 0.0
            return (S_vals[nz].unsqueeze(1) * Vh[nz, :]).contiguous()
        delta = float(S_vals[m].item() ** 2)
        sq_shrunk = (S_vals[:m] ** 2 - delta).clamp(min=0.0)
        nz = sq_shrunk > 0.0
        if not bool(nz.any().item()):
            return torch.zeros(0, self.dim, dtype=torch.float32, device=self.device)
        return (torch.sqrt(sq_shrunk[nz]).unsqueeze(1) * Vh[:m][nz, :]).contiguous()

    @torch.no_grad()
    def finalize(self, *, damp: float = 1e-3, denom_override: float | None = None) -> LowRankIsotropicMetric:
        """Finalize sketch into `LowRankIsotropicMetric`:
          C_hat = U diag(Lambda) U^T,
          sigma_tail^2 = max(0, tau_0 - tr(C_hat)) / max(1, d - m_kept),
          C_bar = C_hat + (sigma_tail^2 + damp) I_d.
        """
        denom = float(denom_override) if denom_override is not None else max(1.0, float(self.total_weight))
        tau_exact = float(self.trace_sum) / denom
        if self._S.shape[0] == 0:
            tail = max(0.0, tau_exact) / float(max(1, self.dim))
            return LowRankIsotropicMetric(
                U=torch.zeros(self.dim, 0, dtype=torch.float32, device=self.device),
                eigvals=torch.zeros(0, dtype=torch.float32, device=self.device),
                tail_var=tail,
                damp=float(damp),
                dim=self.dim,
                total_trace_exact=tau_exact,
            )
        _, S_vals, Vh = torch.linalg.svd(self._S, full_matrices=False)
        k = min(self.sketch_rank, int(S_vals.shape[0]))
        eigvals = (S_vals[:k] ** 2) / denom
        U = Vh[:k, :].T.contiguous()
        sketch_trace = float(eigvals.sum().item())
        rem_dims = self.dim - k
        tail_var = (max(0.0, tau_exact - sketch_trace) / float(rem_dims)) if rem_dims > 0 else 0.0
        return LowRankIsotropicMetric(
            U=U,
            eigvals=eigvals,
            tail_var=tail_var,
            damp=float(damp),
            dim=self.dim,
            total_trace_exact=tau_exact,
        )


@dataclass
class ModuleKfacStats:
    """Complete dense-free per-module calibration statistics."""

    name: str
    d_in: int
    d_out: int
    C_metric: LowRankIsotropicMetric         # C_0_bar (d_in)
    G_metric: LowRankIsotropicMetric         # G_{0,T} (d_out)
    norm_mean: torch.Tensor                  # mu_bar_0 [d_in], fp32 (normalized residual stream mean)
    norm_second_metric: LowRankIsotropicMetric  # Centered Sigma_0 (v2) or uncentered E[x_bar x_bar^T] (v1)
    norm_cov_is_centered: bool = False       # True for Chan-1979 centered caches; False for uncentered caches
    _centered_psd_cache: tuple[torch.Tensor, torch.Tensor] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def _get_centered_psd_factors(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Lazy one-time QR <= (m_norm+1) x (m_norm+1) Frobenius-nearest PSD projection of
        (M_2 - mu mu^T) inside span(U, mu) for uncentered FD-shrunk caches.
        """
        if self._centered_psd_cache is not None and self._centered_psd_cache[0].device == device:
            return self._centered_psd_cache
        with torch.no_grad():
            mu = self.norm_mean.detach().to(device=device, dtype=torch.float32)
            m = self.norm_second_metric
            iso = float(m.iso_floor)
            U = m.U.detach().to(device=device, dtype=torch.float32)
            ev = m.eigvals.detach().to(device=device, dtype=torch.float32)
            mu_n = float(torch.linalg.norm(mu).item())
            if U.shape[1] == 0:
                Q = (
                    (mu / mu_n).unsqueeze(1)
                    if mu_n > 1e-12
                    else torch.zeros((self.d_in, 0), dtype=torch.float32, device=device)
                )
            else:
                mu_rem = mu - U @ (U.T @ mu)
                rem_n = float(torch.linalg.norm(mu_rem).item())
                if rem_n > 1e-4 * max(1.0, mu_n):
                    Q = torch.cat([U, (mu_rem / rem_n).unsqueeze(1)], dim=1)
                else:
                    Q = U
            if Q.shape[1] == 0:
                q_eig = Q
                evals_tot = torch.zeros((0,), dtype=torch.float32, device=device)
            else:
                QtU = Q.T @ U
                Qtmu = Q.T @ mu
                A = (QtU * ev.unsqueeze(0)) @ QtU.T - torch.outer(Qtmu, Qtmu)
                A = 0.5 * (A + A.T)
                evals_f64, evecs_f64 = torch.linalg.eigh(A.double())
                evals_tot = (evals_f64 + iso).clamp(min=0.0).to(dtype=torch.float32)
                q_eig = (Q.double() @ evecs_f64).to(dtype=torch.float32).contiguous()
            self._centered_psd_cache = (q_eig, evals_tot)
            return self._centered_psd_cache

    def norm_cov_quad_form(self, w_route: torch.Tensor) -> torch.Tensor:
        """Differentiable ``O(d_in * m_norm)`` PSD quadratic form ``w^T Sigma_0 w >= 0``."""
        wf = w_route.float()
        if self.norm_cov_is_centered:
            return self.norm_second_metric.quad_form_vec(wf).clamp(min=0.0)
        iso = float(self.norm_second_metric.iso_floor)
        q_eig, evals_tot = self._get_centered_psd_factors(wf.device)
        if q_eig.shape[1] == 0:
            return (iso * torch.dot(wf, wf)).clamp(min=0.0)
        proj = q_eig.T @ wf
        w_perp_sq = (torch.dot(wf, wf) - torch.dot(proj, proj)).clamp(min=0.0)
        return (torch.sum(evals_tot * (proj * proj)) + iso * w_perp_sq).clamp(min=0.0)

    def to(self, device: torch.device | str) -> "ModuleKfacStats":
        dev = torch.device(device)
        return ModuleKfacStats(
            name=self.name,
            d_in=self.d_in,
            d_out=self.d_out,
            C_metric=self.C_metric.to(dev),
            G_metric=self.G_metric.to(dev),
            norm_mean=self.norm_mean.to(device=dev, dtype=torch.float32),
            norm_second_metric=self.norm_second_metric.to(dev),
            norm_cov_is_centered=self.norm_cov_is_centered,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "d_in": self.d_in,
            "d_out": self.d_out,
            "C_metric": self.C_metric.state_dict(),
            "G_metric": self.G_metric.state_dict(),
            "norm_mean": self.norm_mean.detach().cpu(),
            "norm_second_metric": self.norm_second_metric.state_dict(),
            "norm_cov_is_centered": bool(self.norm_cov_is_centered),
        }

    @classmethod
    def from_state_dict(cls, d: dict[str, Any], device: torch.device | str = "cpu") -> "ModuleKfacStats":
        dev = torch.device(device)
        return cls(
            name=str(d["name"]),
            d_in=int(d["d_in"]),
            d_out=int(d["d_out"]),
            C_metric=LowRankIsotropicMetric.from_state_dict(d["C_metric"], device=dev),
            G_metric=LowRankIsotropicMetric.from_state_dict(d["G_metric"], device=dev),
            norm_mean=d["norm_mean"].to(device=dev, dtype=torch.float32),
            norm_second_metric=LowRankIsotropicMetric.from_state_dict(d["norm_second_metric"], device=dev),
            norm_cov_is_centered=bool(d.get("norm_cov_is_centered", False)),
        )


@dataclass
class KfacCalibrationCache:
    """Reusable serialized calibration cache for C_0_bar, G_{0,T}, and pre-gate moments."""

    modules: dict[str, ModuleKfacStats]
    metadata: dict[str, Any] = field(default_factory=dict)

    def get_u0_subspace(self, module_name: str, k0: int) -> torch.Tensor:
        """Return top-k0 orthonormal input subspace U_0 [d_in, k0]."""
        return self.modules[module_name].C_metric.top_subspace(k0)

    def to(self, device: torch.device | str) -> "KfacCalibrationCache":
        return KfacCalibrationCache(
            modules={n: st.to(device) for n, st in self.modules.items()},
            metadata=dict(self.metadata),
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": KFAC_CACHE_SCHEMA_VERSION,
            "metadata": dict(self.metadata),
            "modules": {n: st.state_dict() for n, st in self.modules.items()},
        }

    def save_atomic(self, path: str | Path) -> Path:
        return atomic_torch_save(self.state_dict(), path)

    @classmethod
    def load(cls, path: str | Path, *, device: torch.device | str = "cpu") -> "KfacCalibrationCache":
        data = torch.load(path, map_location="cpu", weights_only=False)
        if not is_supported_kfac_cache_schema(data.get("schema_version")):
            raise ValueError(f"Unsupported KfacCalibrationCache schema: {data.get('schema_version')!r}")
        mods = {
            str(n): ModuleKfacStats.from_state_dict(st, device=device)
            for n, st in data["modules"].items()
        }
        return cls(modules=mods, metadata=dict(data.get("metadata", {})))


def _resolve_target_linear_modules(
    model: nn.Module,
    target_modules: tuple[str, ...] = DEFAULT_TARGET_MODULES,
    *,
    exclude_multimodal: bool = True,
    excluded_submodules: tuple[str, ...] = EXCLUDED_MULTIMODAL_SUBMODULES,
) -> dict[str, tuple[nn.Module, ModuleSpec]]:
    specs = discover_target_modules(
        model,
        target_modules=target_modules,
        exclude_multimodal=exclude_multimodal,
        excluded_submodules=excluded_submodules,
    )
    mod_lookup = dict(model.named_modules())
    out: dict[str, tuple[nn.Module, ModuleSpec]] = {}
    for s in specs:
        m = mod_lookup[s.name]
        # Hook the underlying nn.Linear so calibration sees exact base W_0 inputs & grad_outputs
        hook_mod = m.base_linear if isinstance(m, UnfoldedBankLinear) else m
        out[s.name] = (hook_mod, s)
    return out


def _factored_softmax_ggn_probe(
    logits: torch.Tensor,
    valid_mask_2d: torch.Tensor,
    *,
    fisher_temp: float,
    rng: torch.Generator,
    seq_chunk: int = 128,
    scale_by_inv_temp: bool = True,
) -> torch.Tensor:
    """Compute the factored softmax GGN-MC probe vector masked to valid positions:

        p_T = softmax(z / T),   v = sqrt(p_T) * u - p_T * (sqrt(p_T)^T u),   u ~ {+-1}^V

    Computes softmax and sqrt in fp32 per ``seq_chunk`` slice, optionally scales by
    ``1 / T``, and writes ``v_out`` directly in ``logits.dtype``.
    """
    B, L, V = logits.shape
    dev = logits.device
    out_dtype = logits.dtype
    v_out = torch.zeros((B, L, V), dtype=out_dtype, device=dev)
    inv_t = 1.0 / max(1e-4, float(fisher_temp))
    post_scale = inv_t if scale_by_inv_temp else 1.0

    with torch.no_grad():
        for s0 in range(0, L, seq_chunk):
            s1 = min(L, s0 + seq_chunk)
            z_blk = logits[:, s0:s1, :].detach().float() * inv_t
            p_blk = F.softmax(z_blk, dim=-1)
            sp_blk = torch.sqrt(p_blk.clamp(min=0.0))
            if rng.device == dev:
                u_blk = (torch.randint(0, 2, p_blk.shape, generator=rng, device=dev, dtype=torch.int8) * 2 - 1).float()
            else:
                u_blk = (torch.randint(0, 2, p_blk.shape, generator=rng, device=rng.device, dtype=torch.int8) * 2 - 1).to(
                    device=dev, dtype=torch.float32
                )
            su = sp_blk * u_blk
            v_blk = su - p_blk * su.sum(dim=-1, keepdim=True)
            mask_blk = valid_mask_2d[:, s0:s1].to(device=dev, dtype=torch.float32).unsqueeze(-1)
            v_out[:, s0:s1, :] = (v_blk * (mask_blk * post_scale)).to(dtype=out_dtype)
    return v_out


def calibrate_kfac_ggnmc(
    model: nn.Module,
    batches: Iterable[dict[str, torch.Tensor]],
    *,
    controller: BankAdapterController | None = None,
    target_modules: tuple[str, ...] = DEFAULT_TARGET_MODULES,
    exclude_multimodal: bool = True,
    excluded_submodules: tuple[str, ...] = EXCLUDED_MULTIMODAL_SUBMODULES,
    fisher_temp: float = 3.0,
    n_mc: int = 4,
    m_C: int = 32,
    m_G: int = 32,
    m_norm: int = 16,
    damp_C: float = 1e-3,
    damp_G: float = 1e-4,
    seq_chunk: int = 128,
    use_gradient_checkpointing: bool = False,
    seed: int = 42,
    sketch_device: torch.device | str | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> KfacCalibrationCache:
    """One-time unlabeled calibration of K-FAC statistics and pre-gate moments.

    Collects masked Frequent Directions sketches for ``C_0_bar`` (with residual tail floor),
    temperature-scaled factored softmax GGN-MC Fisher ``G_{0,T}``, and normalized
    residual-stream moments ``(mu_bar_0, Sigma_bar_0)``. Base weight gradients are not
    allocated; backward passes propagate through an input-embedding grad hook.
    """
    if fisher_temp <= 0.0:
        raise ValueError(f"fisher_temp must be > 0, got {fisher_temp}.")
    if n_mc < 1:
        raise ValueError(f"n_mc must be >= 1, got {n_mc}.")

    resolved = _resolve_target_linear_modules(
        model,
        target_modules=target_modules,
        exclude_multimodal=exclude_multimodal,
        excluded_submodules=excluded_submodules,
    )
    model_dev = next(model.parameters()).device
    sk_dev = model_dev if sketch_device is None else torch.device(sketch_device)

    c_sketches = {n: FrequentDirectionsSketch(sp.d_in, m_C, device=sk_dev) for n, (_, sp) in resolved.items()}
    g_sketches = {n: FrequentDirectionsSketch(sp.d_out, m_G, device=sk_dev) for n, (_, sp) in resolved.items()}
    norm_sketches = {n: FrequentDirectionsSketch(sp.d_in, m_norm, device=sk_dev) for n, (_, sp) in resolved.items()}
    norm_sums = {n: torch.zeros(sp.d_in, dtype=torch.float64, device=sk_dev) for n, (_, sp) in resolved.items()}
    norm_counts = {n: 0 for n in resolved}

    state_box: dict[str, Any] = {"valid_mask_1d": None, "collect_fwd": False, "collect_bwd": False}

    fwd_handles = []
    bwd_handles = []
    for name, (lin_mod, spec) in resolved.items():
        def _mk_fwd(nm: str, d_in: int):
            def _hook(_m: nn.Module, inp: tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
                if not state_box["collect_fwd"]:
                    return
                x = inp[0].detach().reshape(-1, d_in)
                vm: torch.Tensor = state_box["valid_mask_1d"]
                x_valid = x[vm].float()
                if x_valid.shape[0] == 0:
                    return
                c_sketches[nm].update(x_valid)
                x_norm = x_valid * torch.rsqrt(x_valid.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                # 1-pass Chan (1979) online centered scatter update
                x_norm_f64 = x_norm.to(device=sk_dev, dtype=torch.float64)
                n_cur = int(x_norm_f64.shape[0])
                n_prev = int(norm_counts[nm])
                mu_b = x_norm_f64.mean(dim=0)
                x_centered = x_norm_f64 - mu_b.unsqueeze(0)
                if n_prev > 0:
                    mu_prev = norm_sums[nm] / float(n_prev)
                    bridge_scale = math.sqrt((float(n_prev) * float(n_cur)) / float(n_prev + n_cur))
                    bridge_row = (bridge_scale * (mu_b - mu_prev)).unsqueeze(0)
                    feed_rows = torch.cat([x_centered, bridge_row], dim=0).to(dtype=torch.float32)
                else:
                    feed_rows = x_centered.to(dtype=torch.float32)
                norm_sketches[nm].update(feed_rows, weight_count=float(n_cur))
                norm_sums[nm].add_(x_norm_f64.sum(dim=0))
                norm_counts[nm] = n_prev + n_cur
            return _hook

        def _mk_bwd(nm: str, d_out: int):
            def _hook(_m: nn.Module, _gi: Any, go: tuple[torch.Tensor | None, ...]) -> None:
                if not state_box["collect_bwd"] or go[0] is None:
                    return
                g = go[0].detach().reshape(-1, d_out)
                vm: torch.Tensor = state_box["valid_mask_1d"]
                g_valid = g[vm].float()
                if g_valid.shape[0] == 0:
                    return
                g_sketches[nm].update(g_valid)
            return _hook

        fwd_handles.append(lin_mod.register_forward_hook(_mk_fwd(name, spec.d_in)))
        bwd_handles.append(lin_mod.register_full_backward_hook(_mk_bwd(name, spec.d_out)))

    saved_req = {n: p.requires_grad for n, p in model.named_parameters()}
    for p in model.parameters():
        p.requires_grad_(False)

    emb_hook = None
    if hasattr(model, "get_input_embeddings") and model.get_input_embeddings() is not None:
        emb_hook = model.get_input_embeddings().register_forward_hook(
            lambda _m, _i, out: out.requires_grad_(True) if (torch.is_grad_enabled() and isinstance(out, torch.Tensor)) else out
        )

    was_training = model.training
    if hasattr(model, "is_activation_checkpointing"):
        was_gc_enabled = bool(model.is_activation_checkpointing)
    else:
        was_gc_enabled = bool(getattr(model, "is_gradient_checkpointing", False))
    prev_use_cache = getattr(getattr(model, "config", None), "use_cache", None)
    cfg_root = getattr(model, "config", None)
    txt_cfg = (
        cfg_root.get_text_config()
        if (cfg_root is not None and hasattr(cfg_root, "get_text_config"))
        else getattr(cfg_root, "text_config", None)
    )
    prev_txt_use_cache = getattr(txt_cfg, "use_cache", None) if txt_cfg is not None else None
    if prev_use_cache is not None:
        model.config.use_cache = False
    if txt_cfg is not None and prev_txt_use_cache is not None:
        txt_cfg.use_cache = False

    if use_gradient_checkpointing and not was_gc_enabled:
        if hasattr(model, "activation_checkpointing_enable"):
            try:
                model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                try:
                    model.activation_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                except TypeError:
                    model.activation_checkpointing_enable()
        elif hasattr(model, "gradient_checkpointing_enable"):
            try:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                model.gradient_checkpointing_enable()

    model.eval()
    prev_adapter_en = controller.enabled if controller is not None else None
    if controller is not None:
        controller.set_adapter_enabled(False)

    rng = make_torch_rng(derive_seed(seed, "kfac_ggnmc", f"{fisher_temp:.4g}"), device=model_dev)
    total_valid_tokens = 0
    total_batches = 0

    try:
        for batch in batches:
            input_ids = batch["input_ids"].to(model_dev)
            if "attention_mask" in batch and batch["attention_mask"] is not None:
                attention_mask = batch["attention_mask"].to(model_dev)
            else:
                attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=model_dev)

            valid_2d = attention_mask.to(torch.bool)
            n_val = int(valid_2d.sum().item())
            if n_val == 0:
                continue
            state_box["valid_mask_1d"] = valid_2d.reshape(-1)
            total_valid_tokens += n_val
            total_batches += 1

            # 1. Forward-only pass collecting masked C_0 and pre-gate normalized moments
            state_box["collect_fwd"] = True
            state_box["collect_bwd"] = False
            model.eval()
            with torch.no_grad():
                backbone, _, _ = resolve_text_backbone_and_head(model)
                if backbone is not None:
                    _ = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                else:
                    _ = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            state_box["collect_fwd"] = False

            # 2. n_mc Factored Softmax GGN-MC backward passes at temperature T
            state_box["collect_bwd"] = True
            if use_gradient_checkpointing:
                model.train(True)
            for _mc in range(int(n_mc)):
                with torch.enable_grad():
                    out_g = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                    v_probe = _factored_softmax_ggn_probe(
                        out_g.logits,
                        valid_2d,
                        fisher_temp=fisher_temp,
                        rng=rng,
                        seq_chunk=seq_chunk,
                        scale_by_inv_temp=True,
                    )
                    out_g.logits.backward(gradient=v_probe)
                del v_probe, out_g
                model.zero_grad(set_to_none=True)
            state_box["collect_bwd"] = False
            model.eval()
    finally:
        for h in fwd_handles:
            h.remove()
        for h in bwd_handles:
            h.remove()
        if emb_hook is not None:
            emb_hook.remove()
        for n, p in model.named_parameters():
            p.requires_grad_(saved_req[n])
        if use_gradient_checkpointing and not was_gc_enabled:
            if hasattr(model, "activation_checkpointing_disable"):
                model.activation_checkpointing_disable()
            elif hasattr(model, "gradient_checkpointing_disable"):
                model.gradient_checkpointing_disable()
        if prev_use_cache is not None:
            model.config.use_cache = prev_use_cache
        if txt_cfg is not None and prev_txt_use_cache is not None:
            txt_cfg.use_cache = prev_txt_use_cache
        if controller is not None and prev_adapter_en is not None:
            controller.set_adapter_enabled(prev_adapter_en)
        model.train(was_training)

    if total_valid_tokens == 0:
        raise ValueError("Calibration received 0 valid tokens (attention_mask == 1).")

    dead_mods = [n for n in resolved if norm_counts[n] == 0]
    if dead_mods:
        raise RuntimeError(
            f"K-FAC calibration saw 0 tokens on {len(dead_mods)} module(s) (e.g. {dead_mods[:4]}): "
            "verify vision/multimodal towers are excluded from target_modules."
        )

    mod_stats: dict[str, ModuleKfacStats] = {}
    for name, (_, spec) in resolved.items():
        c_met = c_sketches[name].finalize(damp=damp_C)
        g_met = g_sketches[name].finalize(damp=damp_G, denom_override=float(total_valid_tokens * n_mc))
        cnt = max(1, norm_counts[name])
        mu_bar = (norm_sums[name] / float(cnt)).to(dtype=torch.float32)
        norm_cov = norm_sketches[name].finalize(damp=1e-8)
        mod_stats[name] = ModuleKfacStats(
            name=name,
            d_in=spec.d_in,
            d_out=spec.d_out,
            C_metric=c_met,
            G_metric=g_met,
            norm_mean=mu_bar,
            norm_second_metric=norm_cov,
            norm_cov_is_centered=True,
        )

    meta = {
        "fisher_temp": float(fisher_temp),
        "n_mc": int(n_mc),
        "m_C": int(m_C),
        "m_G": int(m_G),
        "m_norm": int(m_norm),
        "damp_C": float(damp_C),
        "damp_G": float(damp_G),
        "total_valid_tokens": int(total_valid_tokens),
        "total_batches": int(total_batches),
        "seed": int(seed),
    }
    if extra_metadata:
        meta.update(extra_metadata)
    return KfacCalibrationCache(modules=mod_stats, metadata=meta)


def compute_gauss_hermite_gate_sq(
    b_gate: torch.Tensor,
    w_route: torch.Tensor,
    mod_stats: ModuleKfacStats,
) -> torch.Tensor:
    """Differentiable 3-point Gauss-Hermite expected squared gate factor.

    Evaluates ``(1/6) sig(mu - sqrt(3) sd)^2 + (2/3) sig(mu)^2 + (1/6) sig(mu + sqrt(3) sd)^2``
    without replay forward passes.
    """
    inv_sqrt_d = 1.0 / math.sqrt(float(mod_stats.d_in))
    mu_norm = mod_stats.norm_mean.to(device=w_route.device, dtype=torch.float32)
    mu_z = b_gate.float() + inv_sqrt_d * torch.dot(w_route.float(), mu_norm)
    var_z = mod_stats.norm_cov_quad_form(w_route) / float(mod_stats.d_in)
    sd_z = torch.sqrt(var_z + 1e-6)
    s3 = math.sqrt(3.0)
    return (
        (1.0 / 6.0) * torch.sigmoid(mu_z - s3 * sd_z).pow(2)
        + (2.0 / 3.0) * torch.sigmoid(mu_z).pow(2)
        + (1.0 / 6.0) * torch.sigmoid(mu_z + s3 * sd_z).pow(2)
    )


def compute_kfac_capability_kl(
    bank: AdapterBankState,
    cache: KfacCalibrationCache,
    *,
    gate_modulated: bool = True,
    include_bank: bool = False,
) -> torch.Tensor:
    """Replay-free gate-modulated Kronecker capability-KL potential.

    Evaluates ``sum_m gamma_2_bar_m * 0.5 * tr((B^T G_{0,T} B) (A C_0_bar A^T))``
    in ``O((d_out * m_G + d_in * m_C) * r + r^3)``.
    """
    first_mod = next(iter(bank.modules.values()))
    total = torch.zeros((), dtype=torch.float32, device=first_mod.device)

    for name, mod in bank.modules.items():
        if name not in cache.modules or mod.mode == "off":
            continue
        st = cache.modules[name]

        if mod.rank > 0:
            GB = st.G_metric.apply(mod.B)          # [d_out, r]
            BtGB = mod.B.T @ GB                    # [r, r]
            CAt = st.C_metric.apply(mod.A.T)       # [d_in, r]
            ACAt = mod.A @ CAt                     # [r, r]
            q_act = 0.5 * (mod.scale ** 2) * torch.sum(BtGB * ACAt)
            if gate_modulated and mod.mode == "gated":
                g2 = compute_gauss_hermite_gate_sq(mod.b_gate, mod.w_route, st)
                total = total + g2 * q_act
            else:
                total = total + q_act

        if include_bank and mod.bank_rank > 0:
            B_bk = mod.bank_B * mod.bank_scales.unsqueeze(0)
            GB_bk = st.G_metric.apply(B_bk)
            BtGB_bk = B_bk.T @ GB_bk
            CAt_bk = st.C_metric.apply(mod.bank_A.T)
            ACAt_bk = mod.bank_A @ CAt_bk
            total = total + 0.5 * torch.sum(BtGB_bk * ACAt_bk)

    return total


def compute_unlabeled_d0_logit_kl(
    controller: BankAdapterController,
    bank: AdapterBankState,
    d0_batch: dict[str, torch.Tensor],
    anchor_cfg: CapabilityAnchorConfig,
) -> torch.Tensor:
    """Unlabeled-D0 logit-KL anchor (active only when ``lambda_d0_unlabeled_anchor > 0``)."""
    if anchor_cfg.is_replay_free:
        raise RuntimeError("compute_unlabeled_d0_logit_kl called when anchor_cfg.lambda_d0_unlabeled_anchor == 0.0.")

    dev = controller.device
    input_ids = d0_batch["input_ids"].to(dev)
    attention_mask = d0_batch.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(dev)
        valid = attention_mask.to(torch.bool)
    else:
        valid = torch.ones_like(input_ids, dtype=torch.bool, device=dev)

    with torch.no_grad():
        with controller.base_only():
            ref_logits = controller.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits.float()
        ref_logp = F.log_softmax(ref_logits, dim=-1)
        ref_p = torch.exp(ref_logp)

    with controller.using_bank(bank, enabled=True):
        cur_logits = controller.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits.float()
    cur_logp = F.log_softmax(cur_logits, dim=-1)
    tok_kl = (ref_p * (ref_logp - cur_logp)).sum(dim=-1)
    denom = valid.float().sum().clamp(min=1.0)
    return (tok_kl * valid.float()).sum() / denom
