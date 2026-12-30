"""Unfolded fp32 adapter banks and low-precision rounding analysis."""
from __future__ import annotations

from typing import Any

__version__ = "1.0.0"

from .laws import (
    benford_cauchy_erasure_prob,
    coordinate_pareto_mse,
    expected_sr_subspace_leakage,
)

_TORCH_EXPORTS: tuple[str, ...] = (
    "AdapterBankState",
    "ModuleAdapterState",
    "ModuleSpec",
    "BankAdapterController",
    "UnfoldedBankLinear",
    "attach_unfolded_bank_adapters",
    "init_zero_adapter_bank",
    "PrecisionRegime",
    "quantize_mantissa_rne",
    "quantize_mantissa_sr",
    "fold_bf16_rtn",
    "fold_bf16_faircast_sr",
    "measure_precision_dissipation",
    "KfacCalibrationCache",
    "calibrate_kfac_ggnmc",
)

try:
    import torch as _torch
except ModuleNotFoundError as _exc:
    if _exc.name != "torch":
        raise
    _HAS_TORCH = False
else:
    del _torch
    _HAS_TORCH = True

if _HAS_TORCH:
    from .adapter_state import (
        AdapterBankState,
        ModuleAdapterState,
        ModuleSpec,
        init_zero_adapter_bank,
    )
    from .bank_adapter import (
        BankAdapterController,
        PrecisionRegime,
        UnfoldedBankLinear,
        attach_unfolded_bank_adapters,
        fold_bf16_faircast_sr,
        fold_bf16_rtn,
        measure_precision_dissipation,
        quantize_mantissa_rne,
        quantize_mantissa_sr,
    )
    from .kfac import (
        KfacCalibrationCache,
        calibrate_kfac_ggnmc,
    )

    __all__ = [
        "__version__",
        "benford_cauchy_erasure_prob",
        "coordinate_pareto_mse",
        "expected_sr_subspace_leakage",
        *_TORCH_EXPORTS,
    ]
else:
    __all__ = [
        "__version__",
        "benford_cauchy_erasure_prob",
        "coordinate_pareto_mse",
        "expected_sr_subspace_leakage",
    ]

    def __getattr__(name: str) -> Any:
        if name in _TORCH_EXPORTS:
            raise ImportError(
                f"{name!r} requires PyTorch. Install package dependencies with `pip install -e .`."
            )
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
