"""Unfolded fp32 residual bank wrappers and low-precision folding primitives.

Includes:
  - ``UnfoldedBankLinear`` wrappers for target linear projections that leave frozen base
    weights ``W_0`` untouched:
      y = W_0 x + fl_dtype(B_bank^{fp32}(A_bank^{fp32} x^{fp32}) + gamma_m(x) * s_m B_m^{fp32}(A_m^{fp32} x^{fp32}))
  - O(1) adapter toggling (``set_adapter_enabled``, ``base_only``) and state switching
    (``set_active_bank``, ``using_bank``).
  - Base-weight SHA-256 verification (``assert_base_weights_unmodified``).
  - Floating-point mantissa RTN and SR quantization (``quantize_mantissa_rne``,
    ``quantize_mantissa_sr``) and folding helpers (``fold_bf16_rtn``,
    ``fold_bf16_faircast_sr``, ``fold_fp16_rtn``, ``apply_folded_ablation_context``).
"""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
import hashlib
import math
from typing import Any, Iterator, Literal
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F

from .adapter_state import (
    AdapterBankState,
    DEFAULT_ALLOWED_RANKS,
    GatingMode,
    ModuleAdapterState,
    ModuleSpec,
    discover_target_modules,
    init_zero_adapter_bank,
    resolve_text_backbone_and_head,
)
from .ledger import (
    DEFAULT_TARGET_MODULES,
    EXCLUDED_MULTIMODAL_SUBMODULES,
    derive_seed,
    make_torch_rng,
)


PrecisionRegime = Literal["unfolded_fp32", "bf16_rtn", "bf16_faircast_sr", "fp16_rtn"]
_NON_SIBLING_PROJ_TYPES = frozenset({"o_proj", "down_proj", "out_proj"})


def _tensor_sha256(t: torch.Tensor) -> str:
    """Compute the SHA-256 digest of a tensor's raw bytes via a zero-copy buffer."""
    tc = t.detach().contiguous().cpu()
    nbytes = tc.numel() * tc.element_size()
    if nbytes == 0:
        return hashlib.sha256(b"").hexdigest()
    buf = (ctypes.c_ubyte * nbytes).from_address(tc.data_ptr())
    return hashlib.sha256(buf).hexdigest()


@torch.no_grad()
def _fast_weight_signature(t: torch.Tensor) -> tuple[int, tuple[int, ...], str, int, int, int]:
    """On-device structural and strided byte checksum for fast inner-loop checks."""
    td = t.detach()
    u8 = td.view(torch.uint8).reshape(-1) if td.is_contiguous() else td.contiguous().view(torch.uint8).reshape(-1)
    s1 = int(u8.sum(dtype=torch.int64).item())
    s2 = int(u8[::17].sum(dtype=torch.int64).item())
    s3 = int(u8[1::19].sum(dtype=torch.int64).item())
    return (int(td.data_ptr()), tuple(int(d) for d in td.shape), str(td.dtype), s1, s2, s3)


def _resolve_parent_module(root: nn.Module, qualified_name: str) -> tuple[nn.Module, str]:
    parts = qualified_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    return parent, parts[-1]


class UnfoldedBankLinear(nn.Module):
    """Unfolded fp32 residual bank wrapper around a frozen ``nn.Linear`` layer.

    Reads the active adapter bank and enabled flag from its owning
    ``BankAdapterController`` without mutating ``base_linear.weight``.
    """

    def __init__(self, module_name: str, base_linear: nn.Linear, controller: "BankAdapterController") -> None:
        super().__init__()
        self.module_name = module_name
        self.base_linear = base_linear
        # Store controller outside nn.Module._modules to avoid cyclic module graphs
        self.__dict__["_controller"] = controller

    @property
    def in_features(self) -> int:
        return int(self.base_linear.in_features)

    @property
    def out_features(self) -> int:
        return int(self.base_linear.out_features)

    @property
    def weight(self) -> torch.Tensor:
        return self.base_linear.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base_linear.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.base_linear.weight
        if x.dtype != w.dtype:
            # Compute mixed-dtype matmul (e.g. fp16 weights under bf16 activations > 65504)
            # in fp32 so activations do not overflow fp16 while preserving fp16 weight values.
            b = self.base_linear.bias
            y = F.linear(x.float(), w.float(), None if b is None else b.float()).to(x.dtype)
        else:
            y = self.base_linear(x)
        ctrl: BankAdapterController = self.__dict__["_controller"]
        if not ctrl.enabled or ctrl.active_bank is None:
            return y

        state: ModuleAdapterState | None = ctrl.active_bank.modules.get(self.module_name)
        if state is None or state.mode == "off":
            return y
        if state.rank == 0 and state.bank_rank == 0:
            return y
        # Inference fast path: skip adapter ops when grad is off, bank is empty, and B is zero.
        if (
            not torch.is_grad_enabled()
            and ctrl._record_gate_sink is None
            and state.bank_rank == 0
            and state._is_zero_B_fast()
        ):
            return y

        need_inv_rms = state.rank > 0 and state.mode == "gated"
        cache_for_siblings = state.proj_type not in _NON_SIBLING_PROJ_TYPES
        xf, inv_rms = ctrl._get_xf_and_inv_rms(
            x, need_inv_rms=need_inv_rms, cache_for_siblings=cache_for_siblings
        )

        h_bank: torch.Tensor | None = None
        if state.bank_rank > 0:
            h_bank = F.linear(xf, state.bank_A) * state.bank_scales

        h_act: torch.Tensor | None = None
        if state.rank > 0:
            # Pack [A; w_route / sqrt(d_in)] into one GEMM on xf and apply scalar/gate
            # scaling in low-rank space before up-projecting to d_out.
            if state.mode == "gated":
                A_w = state._get_fused_A_w_fast(no_grad=not torch.is_grad_enabled())
                hw = F.linear(xf, A_w)
                assert inv_rms is not None
                gate = torch.sigmoid(state.b_gate + hw[..., state.rank :] * inv_rms)
                if ctrl._record_gate_sink is not None:
                    g_sq = gate.squeeze(-1)
                    tm = ctrl._record_gate_token_mask
                    tgt = ctrl._record_gate_target
                    if tm is not None and g_sq.ndim == 2 and tuple(tm.shape) == tuple(g_sq.shape):
                        m_f = tm.to(device=g_sq.device, dtype=g_sq.dtype)
                        cnt = float(m_f.sum().detach().item())
                        g_sum = (g_sq * m_f).sum()
                        g_err = ((g_sq - float(tgt)).pow(2) * m_f).sum() if tgt is not None else None
                    else:
                        cnt = float(g_sq.numel())
                        g_sum = g_sq.sum()
                        g_err = (g_sq - float(tgt)).pow(2).sum() if tgt is not None else None
                    ctrl._record_gate_sink.append((g_sum, g_err, cnt))
                h_act = hw[..., : state.rank] * (state.scale * gate)
            else:
                h_act = F.linear(xf, state.A)
                if state.scale != 1.0:
                    h_act = h_act * state.scale

        if h_bank is None and h_act is None:
            return y

        # Inference-only memory-safe up-projection (`not torch.is_grad_enabled()`):
        #  - Long sequences (`L > 1024`): chunk `bank_B` + `B` up-projections along seq dim (`chunk=512`),
        #    summing fp32 residual before casting to `y.dtype` and accumulating in-place into fresh `y`.
        #  - Shorter sequences (`L <= 1024`): in-place `y.add_(delta.to(y.dtype))` avoids full output copy.
        #  - Training (`torch.is_grad_enabled()`): out-of-place `y + delta.to(y.dtype)`.
        if not torch.is_grad_enabled():
            if y.ndim >= 3 and int(y.shape[1]) > 1024:
                seq_len = int(y.shape[1])
                chunk = 512
                for s in range(0, seq_len, chunk):
                    e = min(seq_len, s + chunk)
                    d_chunk: torch.Tensor | None = None
                    if h_bank is not None:
                        d_chunk = F.linear(h_bank[:, s:e], state.bank_B)
                    if h_act is not None:
                        d_act_c = F.linear(h_act[:, s:e], state.B)
                        d_chunk = d_act_c if d_chunk is None else (d_chunk + d_act_c)
                    if d_chunk is not None:
                        y[:, s:e].add_(d_chunk.to(y.dtype))
                return y
            delta_ng: torch.Tensor | None = None
            if h_bank is not None:
                delta_ng = F.linear(h_bank, state.bank_B)
            if h_act is not None:
                d_act_ng = F.linear(h_act, state.B)
                delta_ng = d_act_ng if delta_ng is None else (delta_ng + d_act_ng)
            if delta_ng is not None:
                y.add_(delta_ng.to(y.dtype))
            return y

        delta: torch.Tensor | None = None
        if h_bank is not None:
            delta = F.linear(h_bank, state.bank_B)
        if h_act is not None:
            d_act = F.linear(h_act, state.B)
            delta = d_act if delta is None else (delta + d_act)
        if delta is None:
            return y
        # Unfolded residual update: y = W_0 x + fl_{dtype}(delta^{fp32})
        return y + delta.to(y.dtype)


class BankAdapterController:
    """Controller managing unfolded fp32 residual banks attached to an HF backbone."""

    def __init__(
        self,
        model: nn.Module,
        wrapped_modules: dict[str, UnfoldedBankLinear],
        specs: list[ModuleSpec],
        *,
        record_fingerprints: bool = True,
    ) -> None:
        self.model = model
        self.wrapped_modules = wrapped_modules
        self.specs = specs
        self.spec_map: dict[str, ModuleSpec] = {s.name: s for s in specs}
        self.enabled: bool = True
        self.active_bank: AdapterBankState | None = None
        self._input_grad_hook: Any = None
        self._base_fingerprints: dict[str, str] = {}
        self._base_fast_sigs: dict[str, tuple[int, tuple[int, ...], str, int, int, int]] = {}
        # 1-slot ephemeral weakref sibling cache for shared-input projections (q/k/v, gate/up, in_proj_*)
        self._sib_x_ref: weakref.ReferenceType[torch.Tensor] | None = None
        self._sib_key: tuple[int, bool] | None = None
        self._sib_xf: torch.Tensor | None = None
        self._sib_inv_rms: torch.Tensor | None = None
        # Training-only / diagnostic-only gate activation recorder
        self._record_gate_sink: list[tuple[torch.Tensor, torch.Tensor | None, float]] | None = None
        self._record_gate_token_mask: torch.Tensor | None = None
        self._record_gate_target: float | None = None
        if record_fingerprints:
            self.refresh_base_fingerprints()

    def _clear_sibling_cache(self) -> None:
        self._sib_x_ref = None
        self._sib_key = None
        self._sib_xf = None
        self._sib_inv_rms = None

    def _get_xf_and_inv_rms(
        self,
        x: torch.Tensor,
        *,
        need_inv_rms: bool,
        cache_for_siblings: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        grad_en = torch.is_grad_enabled()
        x_inf = x.is_inference()
        x_ver = -1 if x_inf else int(x._version)
        hit = (
            self._sib_x_ref is not None
            and self._sib_x_ref() is x
            and self._sib_key == (x_ver, grad_en)
            and self._sib_xf is not None
        )
        if hit:
            xf = self._sib_xf
            assert xf is not None
            inv_rms = self._sib_inv_rms
            if need_inv_rms and inv_rms is None:
                inv_rms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + 1e-6)
                if cache_for_siblings:
                    self._sib_inv_rms = inv_rms
            if not cache_for_siblings:
                self._clear_sibling_cache()
            return xf, inv_rms

        xf = x if x.dtype == torch.float32 else x.to(torch.float32)
        inv_rms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + 1e-6) if need_inv_rms else None
        if cache_for_siblings:
            self._sib_x_ref = weakref.ref(x)
            self._sib_key = (x_ver, grad_en)
            self._sib_xf = xf
            self._sib_inv_rms = inv_rms
        else:
            self._clear_sibling_cache()
        return xf, inv_rms

    @property
    def device(self) -> torch.device:
        first = next(iter(self.wrapped_modules.values()))
        return first.base_linear.weight.device

    @property
    def base_dtype(self) -> torch.dtype:
        first = next(iter(self.wrapped_modules.values()))
        return first.base_linear.weight.dtype

    def refresh_base_fingerprints(self) -> None:
        self._base_fingerprints = {
            name: _tensor_sha256(mod.base_linear.weight)
            for name, mod in self.wrapped_modules.items()
        }
        self._base_fast_sigs = {
            name: _fast_weight_signature(mod.base_linear.weight)
            for name, mod in self.wrapped_modules.items()
        }

    def assert_base_weights_unmodified(self, *, fast_gpu_check: bool = False) -> None:
        """Verify that no wrapped base weight ``W_0`` has been modified in place.

        When ``fast_gpu_check=True``, checks the on-device byte checksum first and falls
        back to SHA-256 on any mismatch to report the affected module.
        """
        if not self._base_fingerprints:
            raise RuntimeError("Base fingerprints were not recorded; call refresh_base_fingerprints() first.")
        if fast_gpu_check and self._base_fast_sigs:
            mismatch_found = False
            for name, expected_sig in self._base_fast_sigs.items():
                if _fast_weight_signature(self.wrapped_modules[name].base_linear.weight) != expected_sig:
                    mismatch_found = True
                    break
            if not mismatch_found:
                return
        for name, expected in self._base_fingerprints.items():
            cur = _tensor_sha256(self.wrapped_modules[name].base_linear.weight)
            if cur != expected:
                raise AssertionError(
                    f"Base weight W_0 modified in place on module {name!r} "
                    f"(expected={expected[:12]}, got={cur[:12]})."
                )

    def set_adapter_enabled(self, enabled: bool) -> None:
        """Toggle between the base model and the unfolded fp32 residual adapter."""
        self.enabled = bool(enabled)
        self._clear_sibling_cache()
        if self.enabled and self.active_bank is not None:
            self.active_bank.refresh_zero_cache()

    def set_active_bank(self, bank: AdapterBankState | None) -> None:
        """Switch the active ``AdapterBankState`` bound to the shared frozen backbone."""
        if self.active_bank is not None and self.active_bank is not bank:
            self.active_bank.clear_inference_caches()
        self._clear_sibling_cache()
        self.active_bank = bank
        if bank is not None and self.enabled:
            bank.refresh_zero_cache()

    @contextmanager
    def base_only(self) -> Iterator[None]:
        """Context manager that temporarily evaluates the frozen base backbone alone."""
        prev = self.enabled
        self.enabled = False
        self._clear_sibling_cache()
        try:
            yield
        finally:
            self._clear_sibling_cache()
            self.enabled = prev

    @contextmanager
    def record_gate_activations(
        self,
        *,
        token_mask: torch.Tensor | None = None,
        target: float | None = None,
    ) -> Iterator[list[tuple[torch.Tensor, torch.Tensor | None, float]]]:
        """Context manager capturing per-module gate sums and optional target MSE."""
        prev_sink = self._record_gate_sink
        prev_mask = self._record_gate_token_mask
        prev_tgt = self._record_gate_target
        sink: list[tuple[torch.Tensor, torch.Tensor | None, float]] = []
        self._record_gate_sink = sink
        self._record_gate_token_mask = token_mask
        self._record_gate_target = target
        try:
            yield sink
        finally:
            self._record_gate_sink = prev_sink
            self._record_gate_token_mask = prev_mask
            self._record_gate_target = prev_tgt

    @contextmanager
    def using_bank(self, bank: AdapterBankState | None, *, enabled: bool = True) -> Iterator[None]:
        """Context manager that temporarily binds ``bank`` onto the shared backbone.

        If ``bank`` resides on another device (e.g. CPU offload), moves it in place to
        ``self.device`` on entry and restores its original device on exit while preserving
        parameter object identity for AdamW.
        """
        prev_bank = self.active_bank
        prev_en = self.enabled
        staged_from_dev: torch.device | None = None
        if bank is not None and bool(enabled):
            target_dev = self.device
            orig_dev = bank.device
            if orig_dev != target_dev:
                bank.relocate_in_place(target_dev)
                staged_from_dev = orig_dev
        self.active_bank = bank
        self.enabled = bool(enabled)
        self._clear_sibling_cache()
        if bank is not None and self.enabled:
            bank.refresh_zero_cache()
        try:
            yield
        finally:
            self._clear_sibling_cache()
            if bank is not None and bank is not prev_bank:
                bank.clear_inference_caches()
            self.active_bank = prev_bank
            self.enabled = prev_en
            if staged_from_dev is not None and bank is not None and bank is not prev_bank:
                bank.relocate_in_place(staged_from_dev)

    def init_bank(
        self,
        *,
        rank: int = 16,
        mode: GatingMode = "static",
        init_gate_logit: float = 1.0,
        rank_budget: int | None = None,
        param_cap: int | None = None,
        scale_mult: float = 1.0,
        min_rank: int = 2,
        allowed_ranks: tuple[int, ...] = DEFAULT_ALLOWED_RANKS,
        seed: int = 42,
        device: torch.device | str | None = None,
    ) -> AdapterBankState:
        """Initialize a zero-perturbation ``AdapterBankState`` matching the attached backbone."""
        dev = self.device if device is None else torch.device(device)
        return init_zero_adapter_bank(
            self.specs,
            rank=rank,
            rank_budget=rank_budget,
            param_cap=param_cap,
            mode=mode,
            init_gate_logit=init_gate_logit,
            scale_mult=scale_mult,
            min_rank=min_rank,
            allowed_ranks=allowed_ranks,
            seed=seed,
            device=dev,
        )

    def enable_gradient_checkpointing(self) -> None:
        """Enable non-reentrant gradient checkpointing + input-embedding grad hook for frozen backbones."""
        if hasattr(self.model, "activation_checkpointing_enable"):
            try:
                self.model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                try:
                    self.model.activation_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                except TypeError:
                    self.model.activation_checkpointing_enable()
        elif hasattr(self.model, "gradient_checkpointing_enable"):
            try:
                self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                self.model.gradient_checkpointing_enable()
        if hasattr(self.model, "config") and self.model.config is not None:
            if hasattr(self.model.config, "use_cache"):
                self.model.config.use_cache = False
            txt_cfg = (
                self.model.config.get_text_config()
                if hasattr(self.model.config, "get_text_config")
                else getattr(self.model.config, "text_config", None)
            )
            if txt_cfg is not None and hasattr(txt_cfg, "use_cache"):
                txt_cfg.use_cache = False
        if hasattr(self.model, "enable_input_require_grads"):
            self.model.enable_input_require_grads()
        elif self._input_grad_hook is None and hasattr(self.model, "get_input_embeddings"):
            emb = self.model.get_input_embeddings()
            if emb is not None:
                self._input_grad_hook = emb.register_forward_hook(
                    lambda _m, _i, out: out.requires_grad_(True) if isinstance(out, torch.Tensor) else out
                )

    def detach(self) -> None:
        """Restore all original ``nn.Linear`` modules on the model."""
        if self._input_grad_hook is not None:
            self._input_grad_hook.remove()
            self._input_grad_hook = None
        for name, wrapped in list(self.wrapped_modules.items()):
            parent, leaf = _resolve_parent_module(self.model, name)
            setattr(parent, leaf, wrapped.base_linear)
        self.wrapped_modules.clear()
        self.active_bank = None


def attach_unfolded_bank_adapters(
    model: nn.Module,
    *,
    target_modules: tuple[str, ...] = DEFAULT_TARGET_MODULES,
    exclude_multimodal: bool = True,
    excluded_submodules: tuple[str, ...] = EXCLUDED_MULTIMODAL_SUBMODULES,
    freeze_base: bool = True,
    record_fingerprints: bool = True,
) -> BankAdapterController:
    """Attach ``UnfoldedBankLinear`` wrappers to target text-backbone linear layers."""
    if freeze_base:
        for p in model.parameters():
            p.requires_grad_(False)

    specs = discover_target_modules(
        model,
        target_modules=target_modules,
        exclude_multimodal=exclude_multimodal,
        excluded_submodules=excluded_submodules,
    )
    wrapped: dict[str, UnfoldedBankLinear] = {}
    ctrl = BankAdapterController(model, wrapped, specs, record_fingerprints=False)
    text_bb, _, _ = resolve_text_backbone_and_head(model)
    ctrl.text_backbone = text_bb  # type: ignore[attr-defined]
    ctrl.is_multimodal_vlm = bool(
        hasattr(model, "model") and hasattr(model.model, "language_model")
    )  # type: ignore[attr-defined]

    for spec in specs:
        parent, leaf = _resolve_parent_module(model, spec.name)
        orig = getattr(parent, leaf)
        if isinstance(orig, UnfoldedBankLinear):
            orig.__dict__["_controller"] = ctrl
            wrapped[spec.name] = orig
        elif isinstance(orig, nn.Linear):
            if freeze_base:
                orig.weight.requires_grad_(False)
                if orig.bias is not None:
                    orig.bias.requires_grad_(False)
            w_mod = UnfoldedBankLinear(spec.name, orig, ctrl)
            setattr(parent, leaf, w_mod)
            wrapped[spec.name] = w_mod
        else:
            raise TypeError(f"Expected nn.Linear at {spec.name!r}, found {type(orig)}.")

    if record_fingerprints:
        ctrl.refresh_base_fingerprints()
    return ctrl


@torch.no_grad()
def assert_nonzero_update(
    bank: AdapterBankState,
    *,
    min_b_fro: float = 1e-6,
    min_dw_fro: float = 1e-8,
) -> dict[str, float]:
    """Verify that a trained adapter bank satisfies ``||B||_F > min_b_fro`` and ``||Delta W||_F > min_dw_fro``."""
    b_fro = bank.b_frobenius_norm()
    dw_fro = math.sqrt(max(0.0, bank.total_delta_norm_sq(include_bank=True)))
    if not math.isfinite(b_fro) or b_fro <= float(min_b_fro):
        raise AssertionError(f"Zero or frozen checkpoint detected: ||B||_F={b_fro:.3e} <= {min_b_fro:.3e}")
    if not math.isfinite(dw_fro) or dw_fro <= float(min_dw_fro):
        raise AssertionError(f"Zero perturbation detected: ||Delta W||_F={dw_fro:.3e} <= {min_dw_fro:.3e}")
    return {"b_fro_norm": b_fro, "delta_w_fro_norm": dw_fro}


# ---------------------------------------------------------------------------
# Folding and Quantization Primitives
# ---------------------------------------------------------------------------


@torch.no_grad()
def quantize_mantissa_rne(x: torch.Tensor, mantissa_bits: int) -> torch.Tensor:
    """Round-to-nearest-even (RTN) quantization onto a p-bit mantissa floating-point grid.

    Uses native ``torch.bfloat16`` for ``p == 7``, ``torch.float16`` for ``p == 10``,
    and fp32 identity for ``p >= 23``.
    """
    p = int(mantissa_bits)
    if p >= 23:
        return x.float().clone()
    if p == 7:
        return x.float().to(torch.bfloat16).float()
    if p == 10:
        return x.float().to(torch.float16).float()
    xf = x.float()
    mant, exp = torch.frexp(xf)
    scale = float(2 ** (p + 1))
    mant_q = torch.round(mant * scale) / scale
    out = torch.ldexp(mant_q, exp)
    return torch.where(xf == 0.0, torch.zeros_like(out), out)


@torch.no_grad()
def quantize_mantissa_sr(
    x: torch.Tensor,
    mantissa_bits: int,
    *,
    rng: torch.Generator | None = None,
    seed: int | None = None,
) -> torch.Tensor:
    """Unbiased coordinate-wise stochastic rounding onto a p-bit mantissa grid (E[SR(x)] = x)."""
    p = int(mantissa_bits)
    if p >= 23:
        return x.float().clone()
    xf = x.float()
    ax = xf.abs()
    mant, exp = torch.frexp(ax)
    scale = float(2 ** (p + 1))
    scaled = mant * scale
    lo_m = torch.floor(scaled)
    frac = (scaled - lo_m).clamp(0.0, 1.0)

    if rng is not None and rng.device == xf.device:
        u = torch.rand(xf.shape, generator=rng, dtype=torch.float32, device=xf.device)
    elif rng is not None:
        # Preserve determinism if caller passed a CPU generator for a CUDA tensor
        u = torch.rand(xf.shape, generator=rng, dtype=torch.float32, device=rng.device).to(xf.device)
    elif seed is not None:
        g_loc = make_torch_rng(seed, device=xf.device)
        u = torch.rand(xf.shape, generator=g_loc, dtype=torch.float32, device=xf.device)
    else:
        g_loc = make_torch_rng(
            derive_seed(0, "quantize_mantissa_sr_default", p, tuple(int(d) for d in xf.shape)),
            device=xf.device,
        )
        u = torch.rand(xf.shape, generator=g_loc, dtype=torch.float32, device=xf.device)

    step_up = (u < frac).to(torch.float32)
    mant_q = (lo_m + step_up) / scale
    out_abs = torch.ldexp(mant_q, exp)
    out = torch.sign(xf) * out_abs
    return torch.where(xf == 0.0, torch.zeros_like(out), out)


@torch.no_grad()
def fold_bf16_rtn(w_base: torch.Tensor, delta_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold fp32 ``delta_w`` into bf16 ``w_base`` via RTN.

    Returns ``(w_folded_bf16, effective_delta_w_fp32)`` without modifying inputs.
    """
    w0_bf16 = w_base.to(torch.bfloat16)
    w_folded = (w0_bf16.float() + delta_w.to(device=w_base.device, dtype=torch.float32)).to(torch.bfloat16)
    eff_dw = w_folded.float() - w0_bf16.float()
    return w_folded, eff_dw


@torch.no_grad()
def fold_bf16_faircast_sr(
    w_base: torch.Tensor,
    delta_w: torch.Tensor,
    *,
    rng: torch.Generator | None = None,
    seed: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold fp32 ``delta_w`` into bf16 ``w_base`` via unbiased stochastic rounding (p = 7).

    Returns ``(w_folded_bf16, effective_delta_w_fp32)`` without modifying inputs.
    """
    w0_bf16 = w_base.to(torch.bfloat16)
    w_sum = w0_bf16.float() + delta_w.to(device=w_base.device, dtype=torch.float32)
    w_sr_fp32 = quantize_mantissa_sr(w_sum, mantissa_bits=7, rng=rng, seed=seed)
    w_folded = w_sr_fp32.to(torch.bfloat16)
    eff_dw = w_folded.float() - w0_bf16.float()
    return w_folded, eff_dw


@torch.no_grad()
def fold_fp16_rtn(w_base: torch.Tensor, delta_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold fp32 ``delta_w`` into fp16 ``w_base`` via RTN.

    Returns ``(w_folded_fp16, effective_delta_w_fp32)`` without modifying inputs.
    """
    w0_fp16 = w_base.to(torch.float16)
    w_folded = (w0_fp16.float() + delta_w.to(device=w_base.device, dtype=torch.float32)).to(torch.float16)
    eff_dw = w_folded.float() - w0_fp16.float()
    return w_folded, eff_dw


@torch.no_grad()
def measure_precision_dissipation(
    w_base: torch.Tensor,
    delta_w: torch.Tensor,
    *,
    regime: PrecisionRegime,
    u0_basis: torch.Tensor | None = None,
    rng: torch.Generator | None = None,
    seed: int | None = None,
) -> dict[str, float]:
    """Measure dimensionless grid-to-update ratio tau_p, zeroed fraction, signal retention alpha,
    raw null-space leak D_raw, surviving-signal dissipation D_surv, and null-space suppression.
    """
    dw = delta_w.to(device=w_base.device, dtype=torch.float32)
    dw_fro_sq = float((dw ** 2).sum().item())
    dw_rms = float(torch.sqrt((dw ** 2).mean()).item())

    if regime == "bf16_rtn":
        p = 7
        w0_ref = w_base.to(torch.bfloat16).float()
        _, eff_dw = fold_bf16_rtn(w_base, dw)
    elif regime == "bf16_faircast_sr":
        p = 7
        w0_ref = w_base.to(torch.bfloat16).float()
        _, eff_dw = fold_bf16_faircast_sr(w_base, dw, rng=rng, seed=seed)
    elif regime == "fp16_rtn":
        p = 10
        w0_ref = w_base.to(torch.float16).float()
        _, eff_dw = fold_fp16_rtn(w_base, dw)
    elif regime == "unfolded_fp32":
        p = 23
        w0_ref = w_base.to(torch.bfloat16).float()
        eff_dw = dw
    else:
        raise ValueError(f"Unknown precision regime: {regime!r}")

    w_rms = float(torch.sqrt((w0_ref ** 2).mean()).item())
    eps_p = float(2.0 ** (-p))
    tau_p = eps_p * w_rms / max(dw_rms, 1e-30)

    eff_fro_sq = float((eff_dw ** 2).sum().item())
    zero_frac = float(((eff_dw == 0.0) & (dw.abs() > 0.0)).float().mean().item())
    dot = float((eff_dw * dw).sum().item())
    alpha = dot / max(dw_fro_sq, 1e-30)
    cos_ret = dot / max(math.sqrt(eff_fro_sq * dw_fro_sq), 1e-30)

    out: dict[str, float] = {
        "mantissa_bits": float(p),
        "w_rms": w_rms,
        "dw_rms": dw_rms,
        "tau_p": tau_p,
        "zero_frac": zero_frac,
        "mean_retention_alpha": alpha,
        "cosine_retention": cos_ret,
        "dw_fro_sq": dw_fro_sq,
        "eff_dw_fro_sq": eff_fro_sq,
    }

    if u0_basis is not None and u0_basis.numel() > 0:
        U0 = u0_basis.to(device=w_base.device, dtype=torch.float32)
        d_in, k0 = U0.shape
        iso_raw = (float(k0) / float(d_in)) * dw_fro_sq
        iso_surv = (float(k0) / float(d_in)) * eff_fro_sq
        u0_leak_sq = float(((eff_dw @ U0) ** 2).sum().item())
        d_raw = u0_leak_sq / max(iso_raw, 1e-30)
        d_surv = (u0_leak_sq / max(iso_surv, 1e-30)) if eff_fro_sq > 1e-30 else 0.0
        out["u0_leak_sq"] = u0_leak_sq
        out["D_raw"] = d_raw
        out["D_surv"] = d_surv
        out["u0_suppression"] = (1.0 / max(d_surv, 1e-30)) if eff_fro_sq > 1e-30 else 0.0
        out["raw_u0_leak_ratio"] = iso_raw / max(u0_leak_sq, 1e-30)
    return out


@contextmanager
def apply_folded_ablation_context(
    controller: BankAdapterController,
    bank: AdapterBankState,
    regime: PrecisionRegime,
    *,
    seed: int = 42,
    backup_device: torch.device | str = "cpu",
    u0_map: dict[str, torch.Tensor] | None = None,
) -> Iterator[dict[str, Any]]:
    """Temporarily evaluate a precision regime and restore original ``W_0`` weights on exit."""
    if regime == "unfolded_fp32":
        stats: dict[str, dict[str, float]] = {}
        with torch.no_grad():
            for name, wrapped in controller.wrapped_modules.items():
                if name not in bank.modules:
                    continue
                mg = bank.modules[name]
                if mg.mode == "off" or (mg.rank == 0 and mg.bank_rank == 0):
                    continue
                dw = mg.delta_w_dense(include_bank=True, apply_static_gate_bias=(mg.mode == "gated"))
                u0 = u0_map.get(name) if u0_map is not None else None
                stats[name] = measure_precision_dissipation(
                    wrapped.base_linear.weight, dw, regime="unfolded_fp32", u0_basis=u0
                )
        with controller.using_bank(bank, enabled=True):
            yield {"regime": regime, "per_module": stats}
        return

    saved_weights: dict[str, tuple[torch.Tensor, torch.dtype]] = {}
    stats = {}
    prev_enabled = controller.enabled
    prev_bank = controller.active_bank
    try:
        with torch.no_grad():
            controller.set_adapter_enabled(False)
            for idx, (name, wrapped) in enumerate(controller.wrapped_modules.items()):
                if name not in bank.modules:
                    continue
                mg = bank.modules[name]
                if mg.mode == "off" or (mg.rank == 0 and mg.bank_rank == 0):
                    continue
                w_orig = wrapped.base_linear.weight
                orig_dtype = w_orig.dtype
                saved_weights[name] = (w_orig.detach().to(device=backup_device).clone(), orig_dtype)

                dw = mg.delta_w_dense(include_bank=True, apply_static_gate_bias=(mg.mode == "gated"))
                u0 = u0_map.get(name) if u0_map is not None else None
                _fold_seed_tag: str = "law2_fold"
                mod_seed = derive_seed(seed, _fold_seed_tag, regime, idx, name)

                if regime == "bf16_rtn":
                    w_folded, _ = fold_bf16_rtn(w_orig, dw)
                elif regime == "bf16_faircast_sr":
                    w_folded, _ = fold_bf16_faircast_sr(w_orig, dw, seed=mod_seed)
                elif regime == "fp16_rtn":
                    w_folded, _ = fold_fp16_rtn(w_orig, dw)
                else:
                    raise ValueError(f"Unsupported precision regime: {regime!r}")

                stats[name] = measure_precision_dissipation(
                    w_orig, dw, regime=regime, u0_basis=u0, seed=mod_seed
                )
                if w_folded.dtype == orig_dtype:
                    w_orig.data.copy_(w_folded)
                else:
                    wrapped.base_linear.weight.data = w_folded.to(device=w_orig.device)
        yield {"regime": regime, "per_module": stats}
    finally:
        with torch.no_grad():
            for name, (w_bak, orig_dtype) in saved_weights.items():
                wrapped = controller.wrapped_modules[name]
                dev = wrapped.base_linear.weight.device
                if wrapped.base_linear.weight.dtype != orig_dtype:
                    wrapped.base_linear.weight.data = w_bak.to(device=dev, dtype=orig_dtype)
                else:
                    wrapped.base_linear.weight.data.copy_(w_bak.to(device=dev, dtype=orig_dtype))
        controller.set_active_bank(prev_bank)
        controller.set_adapter_enabled(prev_enabled)


@torch.no_grad()
def project_folded_step_onto_bank(
    controller: BankAdapterController,
    bank: AdapterBankState,
    regime: PrecisionRegime,
    *,
    seed: int = 42,
) -> dict[str, float]:
    """Project a quantized step ``Q(W_0 + dW) - W_0`` back onto the active rank-r row space.

    Evaluates the folding loss of ``regime`` (``bf16_rtn``, ``bf16_faircast_sr``, or
    ``fp16_rtn``) after an optimizer step without mutating frozen base weights ``W_0``.
    """
    if regime == "unfolded_fp32":
        return {"mean_zero_frac": 0.0, "n_modules_folded": 0.0}

    zero_fracs: list[float] = []
    n_folded = 0
    for idx, (name, wrapped) in enumerate(controller.wrapped_modules.items()):
        mg = bank.modules.get(name)
        if mg is None or mg.mode == "off" or mg.rank <= 0:
            continue
        scale = float(mg.scale)
        if abs(scale) < 1e-12:
            continue
        w0 = wrapped.base_linear.weight
        dw = scale * (mg.B.detach().float() @ mg.A.detach().float())
        dw_nonzero_mask = dw.abs() > 0.0
        if not bool(dw_nonzero_mask.any().item()):
            continue

        mod_seed = derive_seed(seed, "step_fold", regime, idx, name)
        if regime == "bf16_rtn":
            _, eff_dw = fold_bf16_rtn(w0, dw)
        elif regime == "bf16_faircast_sr":
            _, eff_dw = fold_bf16_faircast_sr(w0, dw, seed=mod_seed)
        elif regime == "fp16_rtn":
            _, eff_dw = fold_fp16_rtn(w0, dw)
        else:
            raise ValueError(f"Unsupported step-fold regime: {regime!r}")

        zero_frac = float(((eff_dw == 0.0) & dw_nonzero_mask).float().mean().item())
        zero_fracs.append(zero_frac)
        n_folded += 1

        if float(eff_dw.abs().max().item()) == 0.0:
            mg.B.zero_()
        else:
            a_f = mg.A.detach().float()
            q_a, _ = torch.linalg.qr(a_f.T, mode="reduced")  # [d_in, r]
            b_new = (eff_dw.to(device=a_f.device, dtype=torch.float32) @ q_a) / scale
            mg.A.copy_(q_a.T.to(device=mg.A.device, dtype=mg.A.dtype))
            mg.B.copy_(b_new.to(device=mg.B.device, dtype=mg.B.dtype))

    bank.clear_inference_caches()
    return {
        "mean_zero_frac": float(sum(zero_fracs) / len(zero_fracs)) if zero_fracs else 0.0,
        "n_modules_folded": float(n_folded),
    }
