"""Minimal CPU walkthrough of precision_trap primitives on a synthetic 2-layer transformer block."""
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import torch
except ModuleNotFoundError as exc:
    raise SystemExit(
        "PyTorch is required for quickstart_unfolded_bank.py; install with `pip install -e .`."
    ) from exc
import torch.nn as nn
import torch.nn.functional as F
from precision_trap import (
    attach_unfolded_bank_adapters, benford_cauchy_erasure_prob,
    expected_sr_subspace_leakage, fold_bf16_faircast_sr, fold_bf16_rtn,
)


class TinyBlock(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False, dtype=torch.bfloat16)
        self.o_proj = nn.Linear(d, d, bias=False, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.o_proj(F.silu(self.q_proj(x)))


def _orth_update(d: int, r: int, u0: torch.Tensor, rms: float, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    a_raw = torch.randn(d, r, generator=g)
    a_raw -= u0 @ (u0.T @ a_raw)
    a_raw -= u0 @ (u0.T @ a_raw)
    a = torch.linalg.qr(a_raw, mode="reduced")[0].T.contiguous()
    b = torch.randn(d, r, generator=g)
    return b * (rms / float((b @ a).pow(2).mean().sqrt().item())), a


@torch.no_grad()
def main() -> None:
    d, k0, r, tau = 256, 32, 16, 15.0
    g = torch.Generator().manual_seed(42)
    model = nn.Sequential(TinyBlock(d), TinyBlock(d))
    for p in model.parameters():
        p.copy_(torch.randn(p.shape, generator=g).mul(0.02).to(torch.bfloat16))
    u0 = torch.linalg.qr(torch.randn(d, k0, generator=g), mode="reduced")[0]

    # 1. Sub-ULP RTN dead-zone erasure vs. Benford-Cauchy theory (Eq. 6)
    w0 = model[0].q_proj.weight.detach()
    b_t, a_t = _orth_update(d, r, u0, (2.0 ** -7) * float(w0.float().pow(2).mean().sqrt().item()) / tau, g)
    dw = b_t @ a_t
    _, eff_rtn = fold_bf16_rtn(w0, dw)
    rtn_zero = float(((eff_rtn == 0.0) & (dw.abs() > 0.0)).float().mean().item())
    print(f"[1/3] bf16 RTN (tau_7={tau:.0f}): erasure={100 * rtn_zero:.2f}%, Benford-Cauchy={100 * benford_cauchy_erasure_prob(tau):.2f}%")

    # 2. Stochastic rounding retention and protected-subspace leakage (Theorem 1(b))
    ulp = torch.ldexp(torch.ones_like(w0, dtype=torch.float32), torch.frexp(w0.float().abs().clamp(min=1e-30))[1] - 8)
    pred_leak, dw_sq = expected_sr_subspace_leakage(dw, ulp, u0), float(dw.pow(2).sum().item())
    sr_runs = [fold_bf16_faircast_sr(w0, dw, seed=s)[1] for s in range(8)]
    alpha = sum(float((e * dw).sum().item()) / dw_sq for e in sr_runs) / len(sr_runs)
    emp_leak = sum(float((e @ u0).pow(2).sum().item()) for e in sr_runs) / len(sr_runs)
    print(f"[2/3] bf16 SR: alpha={alpha:.3f}, ||dW_hat U_0||_F^2={emp_leak:.3e} (theory={pred_leak:.3e})")

    # 3. Unfolded fp32 adapter bank with fixed-rank QR-SVD consolidation across two tasks
    controller = attach_unfolded_bank_adapters(model)
    bank = controller.init_bank(rank=r, mode="static", scale_mult=1.0, seed=42)
    for _ in range(2):
        for st in bank.modules.values():
            w_rms = float(controller.wrapped_modules[st.name].base_linear.weight.float().pow(2).mean().sqrt().item())
            b_k, a_k = _orth_update(d, r, u0, (2.0 ** -7) * w_rms / tau, g)
            st.A.copy_(a_k)
            st.B.copy_(b_k / st.scale)
        bank.commit_to_unfolded_bank(max_bank_rank=r)
    controller.assert_base_weights_unmodified()
    q_st = bank.modules["0.q_proj"]
    unfolded_u0 = (q_st.bank_B * q_st.bank_scales.unsqueeze(0)) @ (q_st.bank_A @ u0)
    rel_leak = float(unfolded_u0.pow(2).sum().item()) / q_st.spectral_energy(include_bank=True)
    with controller.using_bank(bank, enabled=True):
        _ = model((torch.randn(4, k0, generator=g) @ u0.T).to(torch.bfloat16))
    print(f"[3/3] Unfolded fp32 bank (2 tasks -> rank {q_st.bank_rank}): U_0 leakage={rel_leak:.2e} (D_raw={rel_leak / (k0 / d):.2e}), base W_0 SHA-256 OK")


if __name__ == "__main__":
    main()
