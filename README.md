# The Precision Trap in Continual Low-Precision Adaptation

**Igor Svoboda** · Igor Sikorsky Kyiv Polytechnic Institute · [arXiv:2612.48059](https://arxiv.org/abs/2612.48059) ([PDF](https://arxiv.org/pdf/2612.48059)) · [Quickstart](#installation--quickstart) · [Main Results](#main-results) · [Reproduce](#reproducing-paper-tables--figures-cpu-20s) · [Lean 4](#lean-4-formalization) · [Experiments](#running-llm-experiments) · [Citation](#citation)

Orthogonal continual learning prevents interference when $\Delta W U_0 = 0$, yet AdamW LoRA steps on 7B–9B models are tens to hundreds of times smaller than one `bf16` or `FP8` grid step ($41\times$ in `bf16` and $651\times$ in `FP8` near typical weights). Folding these updates onto the base grid triggers a two-sided trap: round-to-nearest erases sub-half-ULP entries, while stochastic rounding jumps full grid steps and injects noise into the protected subspace $U_0$. Keeping updates in a parallel `fp32` bank ($r=16$) consolidated via QR-SVD escapes both failure modes and holds $U_0$ leakage near $10^{-15}$ at ${\sim}1.2\%$ extra `bf16` memory (`2.4%` in `FP8`).

<p align="center"><img src="assets/fig1_hero.png" width="100%" alt="The Precision Trap in Continual Low-Precision Adaptation"></p>

*Figure 1:* **(a)** Around frozen base weight $W_0$, round-to-nearest (RTN) snaps sub-half-ULP updates back to $W_0$, stochastic rounding (SR) jumps to a neighboring grid point and leaks into $U_0$, and an unfolded `fp32` bank moves along $U_0^\perp$ with ${\sim}10^{-15}$ leakage. **(b)** Near a typical 8B weight ($|W_{ij}| \approx 0.02$), an AdamW LoRA step ($3 \times 10^{-6}$) is $41\times$ smaller than a `bf16` ULP and $651\times$ smaller than an `FP8-E4M3` ULP, while the `fp32` grid is $1{,}611\times$ finer.

## Installation & Quickstart

```bash
git clone https://github.com/i-svoboda/precision-trap.git
cd precision-trap
pip install -e .          # Core library, PyTorch CPU/CUDA quickstart, tables, and figures
pip install -e ".[hf]"    # Optional: HuggingFace runners for 7B-9B LLM benchmarks
```

Attach an unfolded `fp32` bank to a `bfloat16` model, run an AdamW step on the active adapter, and consolidate the update without modifying frozen base weights:

```python
from collections import OrderedDict
import torch
from precision_trap import attach_unfolded_bank_adapters, benford_cauchy_erasure_prob
# Works identically on AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct", torch_dtype=torch.bfloat16)
model = torch.nn.Sequential(OrderedDict(
    q_proj=torch.nn.Linear(64, 64, bias=False, dtype=torch.bfloat16),
    o_proj=torch.nn.Linear(64, 64, bias=False, dtype=torch.bfloat16),
))
controller = attach_unfolded_bank_adapters(model)
bank = controller.init_bank(rank=16)
bank.set_requires_grad(True, train_A=False)
opt = torch.optim.AdamW(bank.parameters(train_A=False), lr=1e-2)
x, target = torch.randn(4, 64, dtype=torch.bfloat16), torch.randn(4, 64, dtype=torch.bfloat16)
with controller.using_bank(bank):
    torch.nn.functional.mse_loss(model(x), target).backward()
    opt.step()
bank.commit_to_unfolded_bank(max_bank_rank=16)
controller.assert_base_weights_unmodified()
print(f"RTN erasure (tau=40): {benford_cauchy_erasure_prob(40.0):.1%} | bank rank: {bank.modules['q_proj'].bank_rank}")
```

Run the self-contained CPU walkthrough (~3s) that compares RTN dead-zone erasure, stochastic-rounding leakage, and two-task QR-SVD consolidation in an unfolded `fp32` bank:

```bash
python examples/quickstart_unfolded_bank.py
```

## Main Results

- **Dead-zone erasure (Section 3):** Across 858 layers of four 7B–9B LLMs, nearest rounding follows a zero-parameter Benford–Cauchy curve ($R^2 \ge 0.9906$); AdamW LoRA steps lose 92.0–92.8% in `bf16` and 99.3–99.5% in `FP8`.
- **Stochastic leakage (Sections 2–3):** Unbiased stochastic rounding restores small updates but amplifies $U_0$ leakage $17.6\text{--}19.4\times$ in `bf16` and $288.9\text{--}317.1\times$ in `FP8`; block-correlated quantizers retain over half this variance at width 128.
- **FP8 export drift (Section 4):** Under `fp32` activations, stochastic `FP8` master exports inflate vocabulary KL $9.7\text{--}12.4\times$ over 100 synthetic steps (up to $15.7\times$ with error feedback or frozen dithering).

`PM-*` baselines maintain a persistent `fp32` master copy of adapted weights and export `bf16` or `FP8` serving weights; `Dolly-15k` reports 3-model min–max ranges and other columns report 3-model means across `Qwen2.5-7B`, `Llama-3.1-8B`, and `Qwen3.5-9B`.

| Method | Dolly-15k NLL Gain (`bf16`, % of `r=128`) ↑ | Dolly `U_0` Leak ↓ | FP8 CL4 Acc (Δ pp) ↑ | FP8 CL4 `U_0` Leak ↓ | FP8 MMLU 4-way KL ↓ | Extra VRAM (Train / Serve) ↓ |
|---|---|---|---|---|---|---|
| Zero-shot `FP8` base | — | — | 82.44% (+0.00) | 0 | 0 | 0% / 0% |
| Per-step RTN | 69.7–85.2% | 3.64e-2 | 86.57% (+4.13) | 1.49e-2 | 0.0078 | 0% / 0% |
| Per-step SR | 98.8–99.9% | 3.45e-1 | 88.93% (+6.48) | 3.85 | 0.1484 | 0% / 0% |
| Task-boundary RTN | 98.8–99.7% | 4.09e-2 | 87.33% (+4.89) | 5.51e-2 | 0.0235 | 0% / 0% |
| Task-boundary SR | 98.8–99.6% | 1.06e-1 | 87.89% (+5.44) | 2.22 | 0.1500 | 0% / 0% |
| PM-RTN (`FP8`) | — | — | 88.98% (+6.54) | 1.21e-1 | 0.0867 | 400% / 0% |
| PM-SR (Fair Cast) | 98.6–99.7% | 1.68e-2 | 88.46% (+6.02) | 1.04 | 0.1434 | 200–400% / 0% |
| **Unfolded `r=16` SVD (ours)** | **96.5–98.4%** | **1.88e-15** | **88.94% (+6.50)** | **3.16e-15** | **0.1124** | **1.2–2.4% / 1.2–2.4%** |

On `FP8 CL4`, the unfolded `fp32` bank matches `PM-RTN`, outperforms `PM-SR` on all three models without a `400%` master copy, and cuts $U_0$ leakage by over $10^{12}\times$ across all baselines (over $10^{13}\times$ relative to persistent-master exports). On A100 `bf16` backbones, the `r=16` bank adds `153–160 MiB` (`1.16–1.24%` of adapted linear weights) and `+21.8–24.9%` compiled single-token latency on `Qwen2.5-7B` and `Llama-3.1-8B` (`+1.4%` on `Qwen3.5-9B`, where unfused causal-convolution layers dominate the base step; Table 13).

## Reproducing Paper Tables & Figures (CPU, ~20s)

All 12 data-driven tables and 10 PDF/PNG figures build deterministically on CPU from the 24 verified JSON artifacts in `results/`. These scripts need no GPU and also run in torch-free environments with `numpy`, `scipy`, and `matplotlib`:

```bash
python scripts/verify_results_sha256.py   # Verify 24/24 JSON artifacts in results/
python scripts/build_tables.py            # Write 12 LaTeX tables to generated/tables/
python scripts/build_figures.py           # Write 10 PDF/PNG figures to generated/figures/
```

## Lean 4 Formalization

The four-module `PrecisionTrap` package in `lean4/` (Lean `v4.37.0`, Mathlib `v4.37.0`) formalizes Theorem 1(a–c), Theorem 2, and the half-ULP sharpness control across 35 theorem and lemma declarations with `autoImplicit = false`, zero `sorry`, and standard axioms (`propext`, `Classical.choice`, `Quot.sound`). Module and declaration names in `PrecisionTrap/Theorem3_PrecisionDissipation.lean` and `PrecisionTrap/Sanity.lean` match Table 4 of the preprint verbatim.

```bash
cd lean4
lake exe cache get
lake build
lake env lean scripts/check_precision_trap_axioms.lean
```

## Running LLM Experiments

Every runner imports from `precision_trap`, exposes `--help`, and runs from the repository root after `pip install -e ".[hf]"`.

| Script | Paper Section & Scope | Hardware |
|---|---|---|
| `experiments/calibrate_subspaces.py` | FineWeb-Edu protected-subspace ($U_0/C_0/G_0$) calibration with 13-gram decontamination (App. B.1) | A100-40GB / CPU `--dry-run` |
| `experiments/run_weight_laws.py` | Section 3 (858-layer Benford–Cauchy, AdamW steps, Eq. (5) floor) and `FP8` sweeps | A100-40GB |
| `experiments/run_correlated_rounding.py` | Section 3 (unbiased Gram–Schmidt Walk and sequential greedy coupling) | CPU (uses $U_0$ caches from `calibrate_subspaces.py`) |
| `experiments/run_activation_isolation.py` | Section 4 (`fp32`-activation isolation, `bf16` $K=500$) and Section 5 (`Dolly-15k` core) | A100-40GB |
| `experiments/run_fp8_exports.py` | Section 4 (`FP8` $K=100$ exports: residual error feedback and frozen dithering) | A100-40GB |
| `experiments/run_continual_benchmarks.py` | Section 4 (`bf16`/`FP8` master baselines) and Section 5 (`Dolly-15k`, `CL4`, `torch.compile` latency) | A100-40GB |

```bash
# 1. Calibrate protected subspaces (add --dry-run for a fast CPU check)
python experiments/calibrate_subspaces.py --models qwen7b,llama8b,qwen35_9b --out-dir results --resume
# 2. Run the 858-layer Benford-Cauchy and spectral-floor sweep
python experiments/run_weight_laws.py --model qwen7b --out-dir runs/weight_laws --calib-dir results/calib_cache --tasks all_layers
# 3. Run 3-seed CL4 and Dolly-15k continual adaptation
python experiments/run_continual_benchmarks.py --models qwen7b --out-dir runs/continual --calib-dir results/calib_cache --seeds 42,43,44 --resume
```

## Repository Structure

```text
precision-trap/
├── assets/           # README hero figure (Figure 1)
├── examples/         # Self-contained CPU quickstart walkthrough
├── precision_trap/   # Core library: unfolded fp32 bank, QR-SVD, K-FAC, analytical laws
├── experiments/      # CLI runners for calibration, weight laws, isolation, and continual suites
├── scripts/          # SHA-256 verification, 12-table LaTeX builder, and 10-figure generator
├── results/          # 24 verified JSONs (isolation_and_dolly, stress_and_latency, continual_dolly,
│                     # continual_cl4, weight_laws, correlated_rounding, fp8_exports) + SHA256SUMS.txt
├── lean4/            # Lean v4.37.0 PrecisionTrap package (Basic, Theorem3_PrecisionDissipation, Sanity)
└── pyproject.toml    # PEP 621 metadata and [hf] extras (plus requirements.txt, CITATION.cff, LICENSE)
```

## Citation

Structured citation metadata is provided in [CITATION.cff](CITATION.cff).

```bibtex
@misc{svoboda2026precisiontrap,
  title         = {The Precision Trap in Continual Low-Precision Adaptation},
  author        = {Igor Svoboda},
  year          = {2026},
  month         = {dec},
  eprint        = {2612.48059},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2612.48059},
  url           = {https://arxiv.org/abs/2612.48059}
}
```

## License

Released under the [Apache 2.0 License](LICENSE).
