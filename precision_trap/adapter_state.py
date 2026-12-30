"""Unfolded fp32 adapter bank state, sub-architecture metadata, and input-conditioned gates.

Includes:
  - Target module discovery for ``ForCausalLM`` (Qwen2, Qwen3, Llama, Mistral) and
    ``ForConditionalGeneration`` (Qwen3.5, Gemma4, Mistral3 / Ministral-3) text backbones.
  - ``ModuleAdapterState`` and ``AdapterBankState`` holding fp32 residual banks and active
    low-rank factors initialized at zero perturbation (``B = 0``, ``w_route = 0``, orthonormal ``A``).
  - Thin QR-SVD factorization (``_dense_free_qr_svd_factors``) for rank resizing and
    fixed-rank fp32 bank consolidation in ``O((d_out + d_in) r^2)``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Literal, TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ledger import (
    DEFAULT_TARGET_MODULES,
    EXCLUDED_MULTIMODAL_SUBMODULES,
    derive_seed,
    is_excluded_multimodal_module,
    make_torch_rng,
)

if TYPE_CHECKING:
    from .kfac import KfacCalibrationCache


GatingMode = Literal["off", "static", "gated"]
VALID_GATING_MODES: tuple[GatingMode, ...] = ("off", "static", "gated")
DEFAULT_ALLOWED_RANKS: tuple[int, ...] = (0, 2, 4, 6, 8, 12, 16, 24, 32)
_FULL_ATTN_PROJ_TYPES = frozenset({"q_proj", "k_proj", "v_proj", "o_proj"})
_DELTANET_PROJ_TYPES = frozenset({"in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"})
_LAYER_IDX_RE = re.compile(r"\.layers\.(\d+)\.")


@dataclass(frozen=True)
class ModuleSpec:
    """Immutable shape/topology metadata for one adapted linear projection."""

    name: str
    d_in: int
    d_out: int
    layer_idx: int
    proj_type: str


def _parse_layer_idx(module_name: str) -> int:
    m = _LAYER_IDX_RE.search(f".{module_name}.")
    return int(m.group(1)) if m else -1


def resolve_text_backbone_and_head(
    model: nn.Module,
) -> tuple[nn.Module | None, nn.Module | None, float | None]:
    """Return ``(text_backbone, lm_head, final_logit_softcapping)`` for CausalLM and VLM wrappers.

    For standard ``ForCausalLM`` models, returns ``(model.model, model.lm_head, softcap)``.
    For multimodal ``ForConditionalGeneration`` models, returns the inner text transformer
    ``model.model.language_model`` and reads ``final_logit_softcapping`` from the text config.
    """
    lm_head = getattr(model, "lm_head", None)
    if not isinstance(lm_head, nn.Module):
        lm_head = None

    backbone: nn.Module | None = None
    inner = getattr(model, "model", None)
    if isinstance(inner, nn.Module):
        lm_inner = getattr(inner, "language_model", None)
        if isinstance(lm_inner, nn.Module):
            backbone = lm_inner
        else:
            backbone = inner
    elif isinstance(getattr(model, "language_model", None), nn.Module):
        lm_top = getattr(model, "language_model")
        backbone = getattr(lm_top, "model", lm_top)
        if lm_head is None and isinstance(getattr(lm_top, "lm_head", None), nn.Module):
            lm_head = getattr(lm_top, "lm_head")

    softcap: float | None = None
    cfg = getattr(model, "config", None)
    if cfg is not None:
        txt_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else getattr(cfg, "text_config", cfg)
        raw_sc = getattr(txt_cfg, "final_logit_softcapping", None)
        if raw_sc is not None:
            softcap = float(raw_sc)

    return backbone, lm_head, softcap


def apply_final_logit_softcapping(logits: torch.Tensor, softcap: float | None) -> torch.Tensor:
    """Apply Gemma-style ``softcap * tanh(logits / softcap)`` when ``softcap`` is set."""
    if softcap is None:
        return logits
    sc = float(softcap)
    return torch.tanh(logits / sc) * sc


def discover_target_modules(
    model: nn.Module,
    target_modules: tuple[str, ...] = DEFAULT_TARGET_MODULES,
    *,
    exclude_multimodal: bool = True,
    excluded_submodules: tuple[str, ...] = EXCLUDED_MULTIMODAL_SUBMODULES,
    min_proj_dim: int = 4,
) -> list[ModuleSpec]:
    """Discover target text-backbone linear modules in CausalLM and VLM wrappers.

    Filters out vision, audio, and multimodal projector towers when ``exclude_multimodal``
    is enabled. Works both before and after ``UnfoldedBankLinear`` wrapping.
    """
    target_set = set(target_modules)
    specs: list[ModuleSpec] = []
    seen: set[str] = set()
    for name, mod in model.named_modules():
        if exclude_multimodal and is_excluded_multimodal_module(name, excluded_submodules=excluded_submodules):
            continue
        leaf = name.split(".")[-1]
        if leaf not in target_set:
            continue
        if hasattr(mod, "base_linear") and isinstance(mod.base_linear, nn.Linear):
            lin = mod.base_linear
        elif isinstance(mod, nn.Linear):
            if name.endswith(".base_linear"):
                continue
            lin = mod
        else:
            continue
        if min_proj_dim > 0 and min(int(lin.in_features), int(lin.out_features)) < int(min_proj_dim):
            continue
        if name in seen:
            continue
        seen.add(name)
        specs.append(
            ModuleSpec(
                name=name,
                d_in=int(lin.in_features),
                d_out=int(lin.out_features),
                layer_idx=_parse_layer_idx(name),
                proj_type=leaf,
            )
        )
    if not specs:
        raise ValueError(f"No matching target linear modules found for targets={target_modules}.")
    return specs


def _orthonormal_rows(
    n_rows: int,
    d_in: int,
    *,
    existing_rows: torch.Tensor | None = None,
    avoid_basis: torch.Tensor | None = None,
    rng: torch.Generator | None = None,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Generate `n_rows` orthonormal fp32 row vectors in R^{n_rows x d_in},
    double-Gram-Schmidt orthogonalized against `existing_rows` and optional
    `avoid_basis` (e.g., top eigenvectors U_C of C_0).
    """
    if n_rows <= 0:
        return torch.zeros(0, d_in, dtype=torch.float32, device=device)
    gen_dev = "cpu" if rng is None else rng.device
    raw = torch.randn(d_in, n_rows, generator=rng, dtype=torch.float32, device=gen_dev).to(device)

    # Double Gram-Schmidt against protected top-C_0 basis first (if d_in allows)
    if avoid_basis is not None and avoid_basis.numel() > 0 and avoid_basis.shape[1] < d_in:
        U_av = avoid_basis.to(device=device, dtype=torch.float32)
        for _ in range(2):
            raw = raw - U_av @ (U_av.T @ raw)

    # Double Gram-Schmidt against already-active rows
    if existing_rows is not None and existing_rows.numel() > 0:
        Q_ex, _ = torch.linalg.qr(existing_rows.to(device=device, dtype=torch.float32).T, mode="reduced")
        for _ in range(2):
            raw = raw - Q_ex @ (Q_ex.T @ raw)

    # Fallback if projection zeroed any columns (e.g., tiny d_in in unit tests)
    col_norms = torch.linalg.norm(raw, dim=0)
    if bool((col_norms < 1e-6).any().item()):
        fallback = torch.randn(d_in, n_rows, generator=rng, dtype=torch.float32, device=gen_dev).to(device)
        if existing_rows is not None and existing_rows.numel() > 0:
            Q_ex, _ = torch.linalg.qr(existing_rows.to(device=device, dtype=torch.float32).T, mode="reduced")
            fallback = fallback - Q_ex @ (Q_ex.T @ fallback)
        raw = torch.where(col_norms.unsqueeze(0) < 1e-6, fallback, raw)

    Q, _ = torch.linalg.qr(raw, mode="reduced")
    if Q.shape[1] < n_rows:
        pad = torch.zeros(d_in, n_rows - Q.shape[1], dtype=torch.float32, device=device)
        Q = torch.cat([Q, pad], dim=1)
    return Q[:, :n_rows].T.contiguous()


def _dense_free_qr_svd_factors(
    B: torch.Tensor,
    A: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the thin SVD of ``B @ A`` in ``O((d_out + d_in) r^2)`` without forming the dense matrix.

    Returns ``(U [d_out, k], S [k], Vh [k, d_in])``.
    """
    d_out = B.shape[0]
    d_in = A.shape[1]
    if B.shape[1] == 0 or A.shape[0] == 0:
        return (
            torch.zeros(d_out, 0, dtype=torch.float32, device=B.device),
            torch.zeros(0, dtype=torch.float32, device=B.device),
            torch.zeros(0, d_in, dtype=torch.float32, device=A.device),
        )
    Bf = B.float()
    AfT = A.float().T
    b_scale = float(Bf.abs().max().item()) if Bf.numel() > 0 else 0.0
    a_scale = float(AfT.abs().max().item()) if AfT.numel() > 0 else 0.0
    if b_scale == 0.0 or a_scale == 0.0 or not math.isfinite(b_scale) or not math.isfinite(a_scale):
        k_z = min(int(Bf.shape[0]), int(Bf.shape[1]), int(AfT.shape[0]), int(AfT.shape[1]))
        return (
            torch.eye(d_out, k_z, dtype=torch.float32, device=B.device),
            torch.zeros(k_z, dtype=torch.float32, device=B.device),
            torch.eye(k_z, d_in, dtype=torch.float32, device=A.device),
        )
    Qb, Rb_s = torch.linalg.qr(Bf / b_scale, mode="reduced")
    Qa, Ra_s = torch.linalg.qr(AfT / a_scale, mode="reduced")
    # Scale-normalized fp64 SVD prevents LAPACK fp32 sgesdd denormal underflow NaNs
    core_s = Rb_s.double() @ Ra_s.double().T
    c_scale = float(core_s.abs().max().item()) if core_s.numel() > 0 else 0.0
    if c_scale > 0.0 and math.isfinite(c_scale):
        Uc64, S64, Vhc64 = torch.linalg.svd(core_s / c_scale, full_matrices=False)
        Uc = Uc64.to(dtype=torch.float32)
        S = (S64 * (c_scale * b_scale * a_scale)).to(dtype=torch.float32)
        Vhc = Vhc64.to(dtype=torch.float32)
    else:
        k_c = min(int(core_s.shape[0]), int(core_s.shape[1]))
        Uc = torch.eye(int(core_s.shape[0]), k_c, dtype=torch.float32, device=B.device)
        S = torch.zeros(k_c, dtype=torch.float32, device=B.device)
        Vhc = torch.eye(k_c, int(core_s.shape[1]), dtype=torch.float32, device=A.device)
    U = Qb @ Uc
    Vh = Vhc @ Qa.T
    return U, S, Vh


@dataclass
class SubArchitecture:
    """Discrete sub-architecture specification A = (r, m) with rank and parameter caps."""

    ranks: dict[str, int]
    modes: dict[str, GatingMode]
    rank_budget: int
    allowed_ranks: tuple[int, ...] = DEFAULT_ALLOWED_RANKS
    min_rank: int = 2
    param_cap: int | None = None
    cost_weights: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.min_rank < 2:
            raise ValueError(
                f"Active modules require min_rank >= 2, got min_rank={self.min_rank}."
            )
        self.allowed_ranks = tuple(sorted(set(int(r) for r in self.allowed_ranks)))
        for name, md in self.modes.items():
            if md not in VALID_GATING_MODES:
                raise ValueError(f"Invalid gating mode {md!r} for {name!r}; expected one of {VALID_GATING_MODES}.")

    def total_rank(self) -> int:
        return sum(int(r) for r in self.ranks.values())

    def weighted_rank(self) -> float:
        return sum(float(self.cost_weights.get(n, 1.0)) * int(r) for n, r in self.ranks.items())

    def total_params(self, specs: dict[str, ModuleSpec]) -> int:
        total = 0
        for name, spec in specs.items():
            r = int(self.ranks.get(name, 0))
            md = self.modes.get(name, "off")
            if md == "off" or r <= 0:
                continue
            total += r * (spec.d_in + spec.d_out)
            if md == "gated":
                total += spec.d_in + 1
        return total

    def validate(self, specs: dict[str, ModuleSpec]) -> None:
        for name in specs:
            r = int(self.ranks[name])
            md = self.modes[name]
            if md not in VALID_GATING_MODES:
                raise ValueError(f"Invalid mode {md!r} on {name!r}.")
            if md == "off" and r != 0:
                raise ValueError(f"Module {name!r} has mode='off' but nonzero rank={r}.")
            if md != "off" and r < self.min_rank:
                raise ValueError(
                    f"Active module {name!r} (mode={md!r}) violates min_rank >= {self.min_rank}: rank={r}."
                )
        if self.weighted_rank() > self.rank_budget + 1e-6:
            raise ValueError(f"Rank budget violated: {self.weighted_rank()} > {self.rank_budget}.")
        if self.param_cap is not None:
            p = self.total_params(specs)
            if p > self.param_cap:
                raise ValueError(f"Param cap P_max violated: {p} > {self.param_cap}.")

    def clone(self) -> "SubArchitecture":
        return SubArchitecture(
            ranks=dict(self.ranks),
            modes=dict(self.modes),
            rank_budget=int(self.rank_budget),
            allowed_ranks=tuple(self.allowed_ranks),
            min_rank=int(self.min_rank),
            param_cap=None if self.param_cap is None else int(self.param_cap),
            cost_weights=dict(self.cost_weights),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "ranks": dict(self.ranks),
            "modes": dict(self.modes),
            "rank_budget": int(self.rank_budget),
            "allowed_ranks": list(self.allowed_ranks),
            "min_rank": int(self.min_rank),
            "param_cap": self.param_cap,
            "cost_weights": dict(self.cost_weights),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SubArchitecture":
        return cls(
            ranks={str(k): int(v) for k, v in d["ranks"].items()},
            modes={str(k): str(v) for k, v in d["modes"].items()},  # type: ignore[arg-type]
            rank_budget=int(d["rank_budget"]),
            allowed_ranks=tuple(int(x) for x in d.get("allowed_ranks", DEFAULT_ALLOWED_RANKS)),
            min_rank=int(d.get("min_rank", 2)),
            param_cap=None if d.get("param_cap") is None else int(d["param_cap"]),
            cost_weights={str(k): float(v) for k, v in d.get("cost_weights", {}).items()},
        )


@dataclass
class ModuleAdapterState:
    """Unfolded fp32 residual bank and active low-rank adapter state for one linear module."""

    name: str
    d_in: int
    d_out: int
    rank: int
    mode: GatingMode
    scale_mult: float
    A: torch.Tensor              # [rank, d_in], fp32
    B: torch.Tensor              # [d_out, rank], fp32
    b_gate: torch.Tensor         # scalar [], fp32 (default +1.0 for gated)
    w_route: torch.Tensor        # [d_in], fp32 (init 0.0 -> zero step-0 perturbation)
    bank_A: torch.Tensor         # [R_bank, d_in], fp32
    bank_B: torch.Tensor         # [d_out, R_bank], fp32
    bank_scales: torch.Tensor    # [R_bank], fp32
    layer_idx: int = -1
    proj_type: str = ""
    _zero_b_cache_key: tuple[int, int] | None = field(default=None, init=False, repr=False, compare=False)
    _zero_b_cache_val: bool = field(default=False, init=False, repr=False, compare=False)
    _fused_aw_cache_key: tuple[int, int, int, int] | None = field(default=None, init=False, repr=False, compare=False)
    _fused_aw_cache_val: torch.Tensor | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.mode not in VALID_GATING_MODES:
            raise ValueError(f"Invalid mode {self.mode!r}; expected {VALID_GATING_MODES}.")
        for attr in ("A", "B", "b_gate", "w_route", "bank_A", "bank_B", "bank_scales"):
            t = getattr(self, attr)
            if t.dtype != torch.float32:
                raise TypeError(f"Unfolded fp32 invariant violated: ModuleAdapterState.{attr} must be fp32, got {t.dtype}.")

    @property
    def scale(self) -> float:
        return float(self.scale_mult) / math.sqrt(float(max(1, self.rank)))

    @property
    def device(self) -> torch.device:
        return self.A.device

    @property
    def bank_rank(self) -> int:
        return int(self.bank_B.shape[1])

    def clear_inference_cache(self) -> None:
        self._fused_aw_cache_key = None
        self._fused_aw_cache_val = None

    def invalidate_zero_cache(self) -> None:
        self._zero_b_cache_key = None
        self._zero_b_cache_val = False
        self.clear_inference_cache()

    def _get_fused_A_w_fast(self, *, no_grad: bool) -> torch.Tensor:
        """Return stacked `[A; w_route / sqrt(d_in)]` ([rank + 1, d_in], fp32) for single-GEMM forward."""
        inv_sqrt_d = 1.0 / math.sqrt(float(self.d_in))
        if no_grad:
            a_ver = -1 if self.A.is_inference() else int(self.A._version)
            w_ver = -1 if self.w_route.is_inference() else int(self.w_route._version)
            key = (id(self.A), a_ver, id(self.w_route), w_ver)
            if self._fused_aw_cache_key == key and self._fused_aw_cache_val is not None:
                return self._fused_aw_cache_val
            aw = torch.cat([self.A, (self.w_route * inv_sqrt_d).unsqueeze(0)], dim=0)
            self._fused_aw_cache_key = key
            self._fused_aw_cache_val = aw
            return aw
        return torch.cat([self.A, (self.w_route * inv_sqrt_d).unsqueeze(0)], dim=0)

    def _is_zero_B_fast(self) -> bool:
        """O(1) version-keyed zero-B check (0 CUDA syncs on cache hit; safe under torch.inference_mode)."""
        if self.mode == "off" or self.rank <= 0:
            return True
        if self.bank_rank > 0:
            return False
        b_ver = -1 if self.B.is_inference() else int(self.B._version)
        key = (id(self.B), b_ver)
        if self._zero_b_cache_key == key:
            return self._zero_b_cache_val
        val = not bool(self.B.detach().any().item())
        self._zero_b_cache_key = key
        self._zero_b_cache_val = val
        return val

    def compute_gate(self, x_fp32: torch.Tensor) -> torch.Tensor | float:
        """Compute input-conditioned gate from hidden state ``x_m``:

            gamma_m(x_m) = sigmoid(b_gate + <w_route, RMSNorm(x_m)> / sqrt(d_in))

        Factored as ``<w_route, x_m> * (inv_rms / sqrt(d_in))`` to avoid allocating
        ``[B, L, d_in]`` fp32 temporaries.
        """
        if self.mode == "off" or self.rank <= 0:
            return 0.0
        if self.mode == "static":
            return 1.0
        inv_rms = torch.rsqrt(x_fp32.square().mean(dim=-1, keepdim=True) + 1e-6)
        route_term = F.linear(x_fp32, self.w_route.unsqueeze(0)) * (inv_rms * (1.0 / math.sqrt(float(self.d_in))))
        return torch.sigmoid(self.b_gate + route_term)

    def active_param_count(self) -> int:
        if self.mode == "off" or self.rank <= 0:
            return 0
        p = int(self.rank) * (int(self.d_in) + int(self.d_out))
        if self.mode == "gated":
            p += int(self.d_in) + 1
        return p

    def set_requires_grad(self, flag: bool, *, train_A: bool = True, train_gates: bool = True) -> None:
        active = bool(flag and self.mode != "off" and self.rank > 0)
        self.B.requires_grad_(active)
        self.A.requires_grad_(active and bool(train_A))
        gate_active = bool(active and train_gates and self.mode == "gated")
        self.b_gate.requires_grad_(gate_active)
        self.w_route.requires_grad_(gate_active)
        # Historical unfolded bank is always frozen during active task training
        self.bank_A.requires_grad_(False)
        self.bank_B.requires_grad_(False)
        self.bank_scales.requires_grad_(False)

    def parameters(self, *, train_A: bool = True, train_gates: bool = True) -> list[torch.Tensor]:
        if self.mode == "off" or self.rank <= 0:
            return []
        ps: list[torch.Tensor] = [self.B]
        if train_A:
            ps.append(self.A)
        if train_gates and self.mode == "gated":
            ps.append(self.b_gate)
            ps.append(self.w_route)
        return ps

    def named_parameters(self, *, train_A: bool = True, train_gates: bool = True) -> list[tuple[str, torch.Tensor]]:
        if self.mode == "off" or self.rank <= 0:
            return []
        ps: list[tuple[str, torch.Tensor]] = [(f"{self.name}.B", self.B)]
        if train_A:
            ps.append((f"{self.name}.A", self.A))
        if train_gates and self.mode == "gated":
            ps.append((f"{self.name}.b_gate", self.b_gate))
            ps.append((f"{self.name}.w_route", self.w_route))
        return ps

    @torch.no_grad()
    def spectral_energy(self, *, include_bank: bool = False) -> float:
        """Compute ``||Delta W_m||_F^2`` in ``O(r^2 (d_in + d_out))`` without forming a dense matrix."""
        B_eff, A_eff = self.effective_factor_pair(include_bank=include_bank)
        if B_eff.shape[1] == 0:
            return 0.0
        BtB = B_eff.T @ B_eff
        AAt = A_eff @ A_eff.T
        return float(torch.sum(BtB * AAt).item())

    @torch.no_grad()
    def b_frobenius_norm_sq(self) -> float:
        val = 0.0
        if self.mode != "off" and self.rank > 0:
            val += float((self.B.float() ** 2).sum().item())
        if self.bank_rank > 0:
            val += float(((self.bank_B.float() * self.bank_scales.unsqueeze(0)) ** 2).sum().item())
        return val

    def effective_factor_pair(
        self,
        *,
        include_bank: bool = False,
        apply_static_gate_bias: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return factored (B_eff [d_out, r_eff], A_eff [r_eff, d_in]) such that
        B_eff @ A_eff == Delta W_m without materializing d_out x d_in.
        """
        B_parts: list[torch.Tensor] = []
        A_parts: list[torch.Tensor] = []
        if include_bank and self.bank_rank > 0:
            B_parts.append(self.bank_B.float() * self.bank_scales.float().unsqueeze(0))
            A_parts.append(self.bank_A.float())
        if self.mode != "off" and self.rank > 0:
            g = float(torch.sigmoid(self.b_gate).item()) if (apply_static_gate_bias and self.mode == "gated") else 1.0
            B_parts.append((g * self.scale) * self.B.float())
            A_parts.append(self.A.float())
        if not B_parts:
            return (
                torch.zeros(self.d_out, 0, dtype=torch.float32, device=self.device),
                torch.zeros(0, self.d_in, dtype=torch.float32, device=self.device),
            )
        return torch.cat(B_parts, dim=1), torch.cat(A_parts, dim=0)

    @torch.no_grad()
    def delta_w_dense(self, *, include_bank: bool = True, apply_static_gate_bias: bool = False) -> torch.Tensor:
        """Materialize dense fp32 Delta W_m [d_out, d_in] for tests and explicit folding comparisons."""
        B_eff, A_eff = self.effective_factor_pair(
            include_bank=include_bank,
            apply_static_gate_bias=apply_static_gate_bias,
        )
        if B_eff.shape[1] == 0:
            return torch.zeros(self.d_out, self.d_in, dtype=torch.float32, device=self.device)
        return B_eff @ A_eff

    def clone(self, *, requires_grad: bool = False, train_A: bool = True, train_gates: bool = True) -> "ModuleAdapterState":
        st = ModuleAdapterState(
            name=self.name,
            d_in=self.d_in,
            d_out=self.d_out,
            rank=self.rank,
            mode=self.mode,
            scale_mult=self.scale_mult,
            A=self.A.detach().clone(),
            B=self.B.detach().clone(),
            b_gate=self.b_gate.detach().clone(),
            w_route=self.w_route.detach().clone(),
            bank_A=self.bank_A.detach().clone(),
            bank_B=self.bank_B.detach().clone(),
            bank_scales=self.bank_scales.detach().clone(),
            layer_idx=self.layer_idx,
            proj_type=self.proj_type,
        )
        if requires_grad:
            st.set_requires_grad(True, train_A=train_A, train_gates=train_gates)
        return st

    def to(self, device: torch.device | str) -> "ModuleAdapterState":
        dev = torch.device(device)
        self.A = self.A.to(device=dev, dtype=torch.float32)
        self.B = self.B.to(device=dev, dtype=torch.float32)
        self.b_gate = self.b_gate.to(device=dev, dtype=torch.float32)
        self.w_route = self.w_route.to(device=dev, dtype=torch.float32)
        self.bank_A = self.bank_A.to(device=dev, dtype=torch.float32)
        self.bank_B = self.bank_B.to(device=dev, dtype=torch.float32)
        self.bank_scales = self.bank_scales.to(device=dev, dtype=torch.float32)
        self.invalidate_zero_cache()
        return self

    @torch.no_grad()
    def relocate_in_place(self, device: torch.device | str) -> "ModuleAdapterState":
        """Relocate adapter tensors to `device` in-place preserving Python tensor identity
        so persistent AdamW `param_groups` and `optimizer.state` remain bound to the same objects.
        """
        dev = torch.device(device)
        for attr in ("A", "B", "b_gate", "w_route"):
            t = getattr(self, attr)
            if t.device != dev or t.dtype != torch.float32:
                t.data = t.data.to(device=dev, dtype=torch.float32)
                if t.grad is not None:
                    t.grad = t.grad.detach().to(device=dev, dtype=torch.float32)
        for attr in ("bank_A", "bank_B", "bank_scales"):
            t = getattr(self, attr)
            if t.device != dev or t.dtype != torch.float32:
                setattr(self, attr, t.detach().to(device=dev, dtype=torch.float32))
        self.invalidate_zero_cache()
        return self

    @torch.no_grad()
    def resize_rank_nondestructive(
        self,
        new_rank: int,
        *,
        min_rank: int = 2,
        avoid_c0_basis: torch.Tensor | None = None,
        rng: torch.Generator | None = None,
    ) -> None:
        """Resize active adapter rank without materializing dense matrices.

        Enforces ``new_rank == 0`` (off) or ``new_rank >= min_rank``. Growing preserves
        the current ``Delta W`` by rescaling ``B`` and appending zero columns with
        orthonormal ``A`` rows; shrinking uses thin QR-SVD Eckart-Young truncation.
        """
        new_rank = int(new_rank)
        if new_rank < 0:
            raise ValueError(f"Rank must be >= 0, got {new_rank}.")
        if 0 < new_rank < min_rank:
            raise ValueError(f"Active rank {new_rank} violates min_rank >= {min_rank} on {self.name!r}.")
        if new_rank == self.rank:
            return

        dev = self.device
        old_rank = self.rank
        old_scale = self.scale

        if new_rank == 0:
            self.rank = 0
            self.mode = "off"
            self.A = torch.zeros(0, self.d_in, dtype=torch.float32, device=dev)
            self.B = torch.zeros(self.d_out, 0, dtype=torch.float32, device=dev)
            self.invalidate_zero_cache()
            return

        new_scale = float(self.scale_mult) / math.sqrt(float(new_rank))
        ratio = old_scale / new_scale

        if old_rank == 0:
            if self.mode == "off":
                self.mode = "gated"
            self.A = _orthonormal_rows(new_rank, self.d_in, avoid_basis=avoid_c0_basis, rng=rng, device=dev)
            self.B = torch.zeros(self.d_out, new_rank, dtype=torch.float32, device=dev)
            self.rank = new_rank
            self.invalidate_zero_cache()
            return

        if new_rank > old_rank:
            extra = new_rank - old_rank
            A_ext = _orthonormal_rows(
                extra,
                self.d_in,
                existing_rows=self.A.detach(),
                avoid_basis=avoid_c0_basis,
                rng=rng,
                device=dev,
            )
            B_ext = torch.zeros(self.d_out, extra, dtype=torch.float32, device=dev)
            self.A = torch.cat([self.A.detach(), A_ext], dim=0).contiguous()
            self.B = torch.cat([self.B.detach() * ratio, B_ext], dim=1).contiguous()
            self.rank = new_rank
            self.invalidate_zero_cache()
            return

        # Shrink (0 < new_rank < old_rank): dense-free thin QR-SVD Eckart-Young minimal perturbation
        b_norm = float(torch.linalg.norm(self.B.detach()).item())
        if b_norm <= 1e-12:
            self.A = self.A.detach()[:new_rank, :].contiguous()
            self.B = torch.zeros(self.d_out, new_rank, dtype=torch.float32, device=dev)
            self.rank = new_rank
            self.invalidate_zero_cache()
            return

        U, S, Vh = _dense_free_qr_svd_factors(self.B.detach() * ratio, self.A.detach())
        k_keep = min(new_rank, int(S.shape[0]))
        B_keep = U[:, :k_keep] * S[:k_keep].unsqueeze(0)
        A_keep = Vh[:k_keep, :]
        # Guard against zero singular slots losing orthonormal A basis
        zero_slots = S[:k_keep] <= 1e-12
        if bool(zero_slots.any().item()):
            nz_mask = ~zero_slots
            n_zero = int(zero_slots.sum().item())
            A_nz = A_keep[nz_mask]
            A_rep = _orthonormal_rows(n_zero, self.d_in, existing_rows=A_nz if A_nz.shape[0] > 0 else None, avoid_basis=avoid_c0_basis, rng=rng, device=dev)
            A_keep = A_keep.clone()
            B_keep = B_keep.clone()
            A_keep[zero_slots] = A_rep
            B_keep[:, zero_slots] = 0.0
        if k_keep < new_rank:
            extra = new_rank - k_keep
            A_pad = _orthonormal_rows(extra, self.d_in, existing_rows=A_keep, avoid_basis=avoid_c0_basis, rng=rng, device=dev)
            B_pad = torch.zeros(self.d_out, extra, dtype=torch.float32, device=dev)
            A_keep = torch.cat([A_keep, A_pad], dim=0)
            B_keep = torch.cat([B_keep, B_pad], dim=1)
        self.A = A_keep.contiguous()
        self.B = B_keep.contiguous()
        self.rank = new_rank
        self.invalidate_zero_cache()

    @torch.no_grad()
    def commit_to_unfolded_bank(self, max_bank_rank: int | None = None) -> None:
        """Append active fp32 factors to the unfolded fp32 bank and reset ``B`` to zero.

        If ``max_bank_rank`` is set and the bank rank exceeds it, compresses the bank in
        fp32 via thin QR-SVD.
        """
        if self.mode == "off" or self.rank == 0:
            return
        g = float(torch.sigmoid(self.b_gate).item()) if self.mode == "gated" else 1.0
        eff_scale = g * self.scale
        col_scales = torch.full((self.rank,), eff_scale, dtype=torch.float32, device=self.device)
        self.bank_A = torch.cat([self.bank_A, self.A.detach().clone()], dim=0)
        self.bank_B = torch.cat([self.bank_B, self.B.detach().clone()], dim=1)
        self.bank_scales = torch.cat([self.bank_scales, col_scales], dim=0)
        self.B.zero_()

        if max_bank_rank is not None and self.bank_rank > max_bank_rank:
            B_eff = self.bank_B * self.bank_scales.unsqueeze(0)
            U, S, Vh = _dense_free_qr_svd_factors(B_eff, self.bank_A)
            k = min(int(max_bank_rank), int(S.shape[0]))
            sh = torch.sqrt(S[:k].clamp(min=0.0))
            self.bank_B = (U[:, :k] * sh.unsqueeze(0)).contiguous()
            self.bank_A = (sh.unsqueeze(1) * Vh[:k, :]).contiguous()
            self.bank_scales = torch.ones(k, dtype=torch.float32, device=self.device)
        self.invalidate_zero_cache()

    def state_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "d_in": self.d_in,
            "d_out": self.d_out,
            "rank": self.rank,
            "mode": self.mode,
            "scale_mult": self.scale_mult,
            "layer_idx": self.layer_idx,
            "proj_type": self.proj_type,
            "A": self.A.detach().cpu(),
            "B": self.B.detach().cpu(),
            "b_gate": self.b_gate.detach().cpu(),
            "w_route": self.w_route.detach().cpu(),
            "bank_A": self.bank_A.detach().cpu(),
            "bank_B": self.bank_B.detach().cpu(),
            "bank_scales": self.bank_scales.detach().cpu(),
        }

    @classmethod
    def from_state_dict(cls, d: dict[str, Any], device: torch.device | str = "cpu") -> "ModuleAdapterState":
        dev = torch.device(device)
        return cls(
            name=str(d["name"]),
            d_in=int(d["d_in"]),
            d_out=int(d["d_out"]),
            rank=int(d["rank"]),
            mode=str(d["mode"]),  # type: ignore[arg-type]
            scale_mult=float(d["scale_mult"]),
            layer_idx=int(d.get("layer_idx", -1)),
            proj_type=str(d.get("proj_type", "")),
            A=d["A"].to(device=dev, dtype=torch.float32).clone(),
            B=d["B"].to(device=dev, dtype=torch.float32).clone(),
            b_gate=d["b_gate"].to(device=dev, dtype=torch.float32).clone(),
            w_route=d["w_route"].to(device=dev, dtype=torch.float32).clone(),
            bank_A=d["bank_A"].to(device=dev, dtype=torch.float32).clone(),
            bank_B=d["bank_B"].to(device=dev, dtype=torch.float32).clone(),
            bank_scales=d["bank_scales"].to(device=dev, dtype=torch.float32).clone(),
        )


@dataclass
class AdapterBankState:
    """Sub-architecture specification and unfolded fp32 adapter bank state across target modules."""

    modules: dict[str, ModuleAdapterState]
    arch: SubArchitecture
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def module_names(self) -> list[str]:
        return list(self.modules.keys())

    def specs(self) -> dict[str, ModuleSpec]:
        return {
            n: ModuleSpec(name=n, d_in=m.d_in, d_out=m.d_out, layer_idx=m.layer_idx, proj_type=m.proj_type)
            for n, m in self.modules.items()
        }

    def sync_arch_from_modules(self) -> None:
        self.arch.ranks = {n: int(m.rank) for n, m in self.modules.items()}
        self.arch.modes = {n: m.mode for n, m in self.modules.items()}

    def total_rank(self) -> int:
        return sum(int(m.rank) for m in self.modules.values())

    def total_active_params(self) -> int:
        return sum(m.active_param_count() for m in self.modules.values())

    def set_requires_grad(self, flag: bool, *, train_A: bool = True, train_gates: bool = True) -> None:
        for m in self.modules.values():
            m.set_requires_grad(flag, train_A=train_A, train_gates=train_gates)

    def parameters(self, *, train_A: bool = True, train_gates: bool = True) -> list[torch.Tensor]:
        ps: list[torch.Tensor] = []
        for m in self.modules.values():
            ps.extend(m.parameters(train_A=train_A, train_gates=train_gates))
        return ps

    def named_parameters(self, *, train_A: bool = True, train_gates: bool = True) -> list[tuple[str, torch.Tensor]]:
        ps: list[tuple[str, torch.Tensor]] = []
        for m in self.modules.values():
            ps.extend(m.named_parameters(train_A=train_A, train_gates=train_gates))
        return ps

    @property
    def device(self) -> torch.device:
        for m in self.modules.values():
            return m.device
        return torch.device("cpu")

    def to(self, device: torch.device | str) -> "AdapterBankState":
        for m in self.modules.values():
            m.to(device)
        return self

    @torch.no_grad()
    def relocate_in_place(self, device: torch.device | str) -> "AdapterBankState":
        """Move all module tensors to `device` in-place preserving Python parameter identity for AdamW."""
        dev = torch.device(device)
        for m in self.modules.values():
            m.relocate_in_place(dev)
        return self

    def clone(self, *, requires_grad: bool = False, train_A: bool = True, train_gates: bool = True) -> "AdapterBankState":
        return AdapterBankState(
            modules={
                n: m.clone(requires_grad=requires_grad, train_A=train_A, train_gates=train_gates)
                for n, m in self.modules.items()
            },
            arch=self.arch.clone(),
            metadata=dict(self.metadata),
        )

    @torch.no_grad()
    def clear_inference_caches(self) -> None:
        for m in self.modules.values():
            m.clear_inference_cache()

    @torch.no_grad()
    def invalidate_zero_cache(self) -> None:
        for m in self.modules.values():
            m.invalidate_zero_cache()

    @torch.no_grad()
    def refresh_zero_cache(self) -> bool:
        """Refresh per-module zero-B flags in one batched sync and clear fused ``A_w`` caches.

        Returns True if every module produces an identically zero adapter update.
        """
        by_dev: dict[torch.device, list[ModuleAdapterState]] = {}
        all_zero = True
        for m in self.modules.values():
            m.clear_inference_cache()
            if m.mode == "off":
                m._zero_b_cache_key = None
                m._zero_b_cache_val = True
                continue
            if m.bank_rank > 0:
                b_ver = -1 if m.B.is_inference() else int(m.B._version)
                m._zero_b_cache_key = (id(m.B), b_ver)
                m._zero_b_cache_val = False
                all_zero = False
                continue
            if m.rank <= 0:
                m._zero_b_cache_key = None
                m._zero_b_cache_val = True
                continue
            by_dev.setdefault(m.B.device, []).append(m)

        for mods in by_dev.values():
            nz_flags = torch.stack([m.B.detach().any() for m in mods]).tolist()
            for m, is_nz in zip(mods, nz_flags):
                is_z = not bool(is_nz)
                b_ver = -1 if m.B.is_inference() else int(m.B._version)
                m._zero_b_cache_key = (id(m.B), b_ver)
                m._zero_b_cache_val = is_z
                if not is_z:
                    all_zero = False
        return all_zero

    @torch.no_grad()
    def is_identically_zero(self, *, refresh: bool = True) -> bool:
        """Return True if every active module has an empty bank and zero ``B``."""
        if refresh:
            return self.refresh_zero_cache()
        return all(m.mode == "off" or (m.bank_rank == 0 and m._is_zero_B_fast()) for m in self.modules.values())

    @torch.no_grad()
    def total_delta_norm_sq(self, *, include_bank: bool = True) -> float:
        return sum(m.spectral_energy(include_bank=include_bank) for m in self.modules.values())

    @torch.no_grad()
    def b_frobenius_norm(self) -> float:
        return math.sqrt(max(0.0, sum(m.b_frobenius_norm_sq() for m in self.modules.values())))

    @torch.no_grad()
    def commit_to_unfolded_bank(self, max_bank_rank: int | None = None) -> None:
        for m in self.modules.values():
            m.commit_to_unfolded_bank(max_bank_rank=max_bank_rank)

    def arch_summary(self, *, kfac_cache: "KfacCalibrationCache | None" = None) -> dict[str, Any]:
        """Return 3-way component rank & gate telemetry (`full_attn` vs `deltanet` vs `mlp`)."""
        per_layer: dict[int, int] = {}
        per_layer_full_attn: dict[int, int] = {}
        per_layer_deltanet: dict[int, int] = {}
        per_layer_mlp: dict[int, int] = {}
        full_attn_rank = 0
        deltanet_rank = 0
        mlp_rank = 0
        n_gated = 0
        n_static = 0
        n_off = 0
        gate_biases: list[float] = []
        route_norms: list[float] = []
        full_attn_gate_vars: list[float] = []
        deltanet_gate_vars: list[float] = []
        ranks: list[int] = []
        for n, m in self.modules.items():
            r_i = int(m.rank)
            per_layer[m.layer_idx] = per_layer.get(m.layer_idx, 0) + r_i
            if m.proj_type in _FULL_ATTN_PROJ_TYPES:
                full_attn_rank += r_i
                per_layer_full_attn[m.layer_idx] = per_layer_full_attn.get(m.layer_idx, 0) + r_i
            elif m.proj_type in _DELTANET_PROJ_TYPES:
                deltanet_rank += r_i
                per_layer_deltanet[m.layer_idx] = per_layer_deltanet.get(m.layer_idx, 0) + r_i
            else:
                mlp_rank += r_i
                per_layer_mlp[m.layer_idx] = per_layer_mlp.get(m.layer_idx, 0) + r_i
            ranks.append(r_i)
            if m.mode == "off" or r_i == 0:
                n_off += 1
            elif m.mode == "gated":
                n_gated += 1
                gate_biases.append(float(torch.sigmoid(m.b_gate).item()))
                rn = float(torch.linalg.norm(m.w_route).item())
                route_norms.append(rn)
                if kfac_cache is not None and n in kfac_cache.modules:
                    st = kfac_cache.modules[n]
                    g_var = float(st.norm_cov_quad_form(m.w_route).item()) / float(max(1, st.d_in))
                else:
                    g_var = (rn * rn) / float(max(1, m.d_in))
                if m.proj_type in _FULL_ATTN_PROJ_TYPES:
                    full_attn_gate_vars.append(g_var)
                elif m.proj_type in _DELTANET_PROJ_TYPES:
                    deltanet_gate_vars.append(g_var)
            else:
                n_static += 1

        tot = max(1, sum(ranks))
        p = torch.tensor([r / float(tot) for r in ranks if r > 0], dtype=torch.float64)
        r_ent = float(-(p * torch.log(p.clamp(min=1e-12))).sum().item()) if p.numel() > 0 else 0.0
        return {
            "total_rank": sum(ranks),
            "rank_budget": int(self.arch.rank_budget),
            "total_active_params": self.total_active_params(),
            "param_cap": self.arch.param_cap,
            "n_gated": n_gated,
            "n_static": n_static,
            "n_off": n_off,
            "attn_rank_frac": round((full_attn_rank + deltanet_rank) / float(tot), 4),
            "full_attn_rank_frac": round(full_attn_rank / float(tot), 4),
            "deltanet_rank_frac": round(deltanet_rank / float(tot), 4),
            "mlp_rank_frac": round(mlp_rank / float(tot), 4),
            "per_layer_ranks": {str(k): v for k, v in sorted(per_layer.items())},
            "per_layer_full_attn_ranks": {str(k): v for k, v in sorted(per_layer_full_attn.items())},
            "per_layer_deltanet_ranks": {str(k): v for k, v in sorted(per_layer_deltanet.items())},
            "per_layer_mlp_ranks": {str(k): v for k, v in sorted(per_layer_mlp.items())},
            "rank_entropy": round(r_ent, 4),
            "mean_gate_sigmoid": round(sum(gate_biases) / max(1, len(gate_biases)), 4),
            "mean_route_norm": round(sum(route_norms) / max(1, len(route_norms)), 5),
            "full_attn_gate_var": round(sum(full_attn_gate_vars) / max(1, len(full_attn_gate_vars)), 6) if full_attn_gate_vars else 0.0,
            "deltanet_gate_var": round(sum(deltanet_gate_vars) / max(1, len(deltanet_gate_vars)), 6) if deltanet_gate_vars else 0.0,
        }

    def state_dict(self) -> dict[str, Any]:
        self.sync_arch_from_modules()
        return {
            "arch": self.arch.to_dict(),
            "metadata": dict(self.metadata),
            "modules": {n: m.state_dict() for n, m in self.modules.items()},
        }

    @classmethod
    def from_state_dict(cls, d: dict[str, Any], device: torch.device | str = "cpu") -> "AdapterBankState":
        arch = SubArchitecture.from_dict(d["arch"])
        mods = {str(n): ModuleAdapterState.from_state_dict(md, device=device) for n, md in d["modules"].items()}
        return cls(
            modules=mods,
            arch=arch,
            metadata=dict(d.get("metadata", {})),
        )


def init_zero_adapter_bank(
    specs: list[ModuleSpec],
    *,
    rank: int = 16,
    rank_budget: int | None = None,
    param_cap: int | None = None,
    mode: GatingMode = "static",
    init_gate_logit: float = 1.0,
    scale_mult: float = 1.0,
    min_rank: int = 2,
    allowed_ranks: tuple[int, ...] = DEFAULT_ALLOWED_RANKS,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> AdapterBankState:
    """Create a zero-perturbation ``AdapterBankState`` for the given module specs.

    Initializes ``B = 0``, ``w_route = 0``, ``b_gate = init_gate_logit`` (in gated mode),
    and orthonormal fp32 rows for ``A`` via QR decomposition. When ``param_cap`` is given,
    reduces ranks greedily from the largest modules until total active parameters fit.
    """
    if mode not in VALID_GATING_MODES:
        raise ValueError(f"Invalid mode {mode!r}.")
    if min_rank < 2:
        raise ValueError(f"Active modules require min_rank >= 2, got {min_rank}.")
    allowed = tuple(sorted(set(int(r) for r in allowed_ranks)))
    active_allowed = tuple(r for r in allowed if r >= min_rank)
    if mode != "off" and not active_allowed:
        raise ValueError(f"No allowed_ranks >= min_rank={min_rank} in {allowed}.")

    r_init = 0 if mode == "off" else int(rank)
    if mode != "off" and r_init < min_rank:
        raise ValueError(f"Initial active rank {r_init} violates min_rank >= {min_rank}.")
    if r_init not in allowed:
        allowed = tuple(sorted(set(allowed) | {r_init}))
        active_allowed = tuple(r for r in allowed if r >= min_rank)

    ranks = {s.name: r_init for s in specs}
    modes: dict[str, GatingMode] = {s.name: mode for s in specs}
    spec_map = {s.name: s for s in specs}

    if param_cap is not None and mode != "off":
        def _cur_params() -> int:
            tot = 0
            for s in specs:
                r = ranks[s.name]
                if r > 0:
                    tot += r * (s.d_in + s.d_out) + (s.d_in + 1 if modes[s.name] == "gated" else 0)
            return tot

        while _cur_params() > param_cap:
            shrinkable = [s for s in specs if ranks[s.name] > active_allowed[0]]
            if not shrinkable:
                raise ValueError(
                    f"Cannot satisfy param_cap={param_cap} even at min_rank={active_allowed[0]} "
                    f"(required={_cur_params()})."
                )
            victim = max(shrinkable, key=lambda s: (ranks[s.name], s.d_in + s.d_out, s.name))
            idx = active_allowed.index(ranks[victim.name])
            ranks[victim.name] = active_allowed[idx - 1]

    budget = sum(ranks.values()) if rank_budget is None else int(rank_budget)
    if sum(ranks.values()) > budget:
        raise ValueError(f"Initial total rank {sum(ranks.values())} exceeds rank_budget={budget}.")

    dev = torch.device(device)
    _seed_tag: str = "blue"
    modules: dict[str, ModuleAdapterState] = {}
    for idx, s in enumerate(specs):
        r = ranks[s.name]
        md = modes[s.name]
        rng_m = make_torch_rng(derive_seed(seed, _seed_tag, "init_mod", idx, s.name), device="cpu")
        if r > 0 and md != "off":
            A = _orthonormal_rows(r, s.d_in, rng=rng_m, device=dev)
            B = torch.zeros(s.d_out, r, dtype=torch.float32, device=dev)
        else:
            A = torch.zeros(0, s.d_in, dtype=torch.float32, device=dev)
            B = torch.zeros(s.d_out, 0, dtype=torch.float32, device=dev)
        b_val = float(init_gate_logit) if md == "gated" else (4.0 if md == "static" else -10.0)
        modules[s.name] = ModuleAdapterState(
            name=s.name,
            d_in=s.d_in,
            d_out=s.d_out,
            rank=r,
            mode=md,
            scale_mult=float(scale_mult),
            A=A,
            B=B,
            b_gate=torch.tensor(b_val, dtype=torch.float32, device=dev),
            w_route=torch.zeros(s.d_in, dtype=torch.float32, device=dev),
            bank_A=torch.zeros(0, s.d_in, dtype=torch.float32, device=dev),
            bank_B=torch.zeros(s.d_out, 0, dtype=torch.float32, device=dev),
            bank_scales=torch.zeros(0, dtype=torch.float32, device=dev),
            layer_idx=s.layer_idx,
            proj_type=s.proj_type,
        )

    arch = SubArchitecture(
        ranks=ranks,
        modes=modes,
        rank_budget=budget,
        allowed_ranks=allowed,
        min_rank=int(min_rank),
        param_cap=param_cap,
    )
    arch.validate(spec_map)
    return AdapterBankState(
        modules=modules,
        arch=arch,
        metadata={
            "init_gate_logit": float(init_gate_logit),
            "init_B_std": 0.0,
            "init_route_w_norm": 0.0,
        },
    )
