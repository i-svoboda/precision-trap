"""Deterministic Benchmark Evaluators and Weight-Backup Helpers.

Provides:
  - Held-out WikiText-2 `test` block loader and sequence-chunked perplexity evaluator.
  - Deterministic stratified MMLU-1000 loader (single-space choice tokenization), last-token
    logit/log-probability evaluator, and exact 4-way / full-vocabulary KL divergence calculator.
  - CPU weight snapshot/restore utilities (`backup_base_weights_cpu`, `_restore_dtype_and_weights`)
    and exact fp16 weight-grid forward context (`_ExactFp16LinearForwardContext`).
  - Null-space unit adapter construction and folding helpers.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from precision_trap.adapter_state import (  # noqa: E402
    AdapterBankState,
    apply_final_logit_softcapping,
    resolve_text_backbone_and_head,
)
from precision_trap.bank_adapter import (  # noqa: E402
    BankAdapterController,
    fold_bf16_faircast_sr,
    fold_bf16_rtn,
    fold_fp16_rtn,
)
from precision_trap.kfac import KfacCalibrationCache  # noqa: E402
from experiments.common_utils import (  # noqa: E402
    iter_target_linears,
    make_generator,
    safe_ratio,
    sha256_bytes,
    tokenizer_needs_explicit_bos,
)


# ---------------------------------------------------------------------------
# Held-Out Benchmark Loaders: WikiText-2 test & Stratified MMLU-1000
# ---------------------------------------------------------------------------

def load_wikitext2_test_blocks(
    tokenizer: Any,
    seq_len: int = 1024,
    max_blocks: int = 0,
    dry_run: bool = False,
    *,
    model_key: Optional[str] = None,
    prepend_bos_token: Optional[bool] = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Load exact held-out WikiText-2 `test` split packed into non-overlapping `[N, seq_len]` blocks.

    Automatically prepends `bos_token_id` to every block on Gemma-4 / Ministral-3 tokenizers
    (`add_bos_token=False`) while packing `seq_len - 1` body tokens per block.
    """
    use_bos = (
        tokenizer_needs_explicit_bos(tokenizer, model_key=model_key)
        if prepend_bos_token is None
        else bool(prepend_bos_token)
    )
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if use_bos:
        if bos_id is None:
            raise ValueError("prepend_bos_token=True requires tokenizer.bos_token_id to be set.")
        if int(seq_len) < 2:
            raise ValueError(f"seq_len must be >= 2 when prepending <bos>, got {seq_len}")
    pack_len = int(seq_len) - 1 if use_bos else int(seq_len)

    if dry_run:
        rng = np.random.default_rng(101)
        n_blk = 4
        vocab = getattr(tokenizer, "vocab_size", 512)
        toks = torch.tensor(rng.integers(3, vocab, size=(n_blk, pack_len)), dtype=torch.long)
        if use_bos:
            assert bos_id is not None
            toks = torch.cat([torch.full((n_blk, 1), int(bos_id), dtype=torch.long), toks], dim=1)
        return toks, {
            "source": "dry_run_synthetic_wt2",
            "n_blocks": n_blk,
            "seq_len": seq_len,
            "n_tokens": n_blk * seq_len,
            "bos_prepended": bool(use_bos),
            "bos_token_id": (int(bos_id) if (use_bos and bos_id is not None) else None),
        }

    from datasets import load_dataset  # type: ignore
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    full_text = "\n\n".join(row["text"] for row in ds if row.get("text", "").strip())
    all_ids = tokenizer.encode(full_text, add_special_tokens=False)
    n_blk = len(all_ids) // pack_len
    if max_blocks > 0:
        n_blk = min(n_blk, max_blocks)
    if n_blk < 1:
        raise RuntimeError(f"WikiText-2 test yielded 0 blocks of length {pack_len} (total tokens={len(all_ids)})")
    blocks = torch.tensor(all_ids[: n_blk * pack_len], dtype=torch.long).view(n_blk, pack_len)
    if use_bos:
        assert bos_id is not None
        bos_col = torch.full((n_blk, 1), int(bos_id), dtype=torch.long)
        blocks = torch.cat([bos_col, blocks], dim=1)
        assert blocks.shape == (n_blk, int(seq_len))
        assert bool((blocks[:, 0] == int(bos_id)).all().item())
    return blocks, {
        "source": "Salesforce/wikitext:wikitext-2-raw-v1:test",
        "n_blocks": int(n_blk),
        "seq_len": int(seq_len),
        "n_tokens": int(n_blk * seq_len),
        "bos_prepended": bool(use_bos),
        "bos_token_id": (int(bos_id) if (use_bos and bos_id is not None) else None),
        "blocks_sha256": sha256_bytes(blocks.numpy().tobytes()),
    }


def _resolve_mmlu_choice_token_ids(tokenizer: Any, dry_run: bool = False) -> list[int]:
    """Resolve exact single-space choice token IDs for [" A", " B", " C", " D"]
    strictly paired with prompts ending in "Answer:" (no double-space drift).
    """
    if dry_run:
        return [10, 11, 12, 13]
    ids: list[int] = []
    for ch in (" A", " B", " C", " D"):
        enc = tokenizer.encode(ch, add_special_tokens=False)
        if len(enc) != 1:
            enc_no_sp = tokenizer.encode(ch.strip(), add_special_tokens=False)
            assert len(enc_no_sp) == 1, f"Tokenizer could not encode MMLU choice '{ch}' as single token: {enc}"
            ids.append(int(enc_no_sp[0]))
        else:
            ids.append(int(enc[0]))
    assert len(set(ids)) == 4, f"MMLU choice token IDs are not distinct: {ids}"
    return ids


def load_mmlu_1000_stratified(
    tokenizer: Any,
    n_items: int = 1000,
    max_len: int = 1024,
    seed: int = 42,
    dry_run: bool = False,
    *,
    model_key: Optional[str] = None,
    prepend_bos_token: Optional[bool] = None,
) -> tuple[list[dict[str, Any]], list[int], dict[str, Any]]:
    """Load deterministic stratified MMLU-1000 from `cais/mmlu` `test` split.
    Format ends strictly with `"Answer:"` (single space comes from choice token `" A"`..`" D"`).
    Prepends `bos_token_id` (without double-BOS) when `tokenizer_needs_explicit_bos` is True.
    """
    use_bos = (
        tokenizer_needs_explicit_bos(tokenizer, model_key=model_key)
        if prepend_bos_token is None
        else bool(prepend_bos_token)
    )
    bos_id = getattr(tokenizer, "bos_token_id", None)

    def _encode_prompt(prompt_txt: str) -> list[int]:
        ids_raw = list(tokenizer.encode(prompt_txt, add_special_tokens=True))
        if use_bos and bos_id is not None:
            if not ids_raw or int(ids_raw[0]) != int(bos_id):
                ids_raw = [int(bos_id)] + ids_raw
            if len(ids_raw) > max_len:
                ids_raw = [int(bos_id)] + ids_raw[-(max_len - 1) :]
        elif len(ids_raw) > max_len:
            ids_raw = ids_raw[-max_len:]
        return ids_raw

    choice_ids = _resolve_mmlu_choice_token_ids(tokenizer, dry_run=dry_run)
    if dry_run:
        items = []
        for i in range(16):
            prompt = (
                f"Question {i}: Which of the following conservation laws holds in system {i}?\n"
                f"A. Law alpha\nB. Law beta\nC. Law gamma\nD. Law delta\nAnswer:"
            )
            assert not prompt.endswith("Answer: "), "Double-space MMLU prompt guard triggered"
            ids = _encode_prompt(prompt)
            items.append({
                "idx": i,
                "subject": f"subj_{i % 4}",
                "input_ids": ids,
                "answer_idx": i % 4,
            })
        return items, choice_ids, {
            "source": "dry_run_synthetic_mmlu",
            "n_items": len(items),
            "choice_token_ids": choice_ids,
            "bos_prepended": bool(use_bos),
            "bos_token_id": (int(bos_id) if (use_bos and bos_id is not None) else None),
        }

    from datasets import load_dataset  # type: ignore
    ds = load_dataset("cais/mmlu", "all", split="test")
    by_subj: dict[str, list[dict[str, Any]]] = {}
    for idx, row in enumerate(ds):
        subj = str(row.get("subject", "unknown"))
        by_subj.setdefault(subj, []).append({"orig_idx": idx, **row})

    subjects = sorted(by_subj.keys())
    rng = np.random.default_rng(seed)
    total_avail = sum(len(v) for v in by_subj.values())
    n_target = min(int(n_items), total_avail)
    quotas: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    assigned = 0
    for s in subjects:
        exact_q = n_target * (len(by_subj[s]) / total_avail)
        q = min(len(by_subj[s]), max(1, int(math.floor(exact_q))))
        quotas[s] = q
        assigned += q
        remainders.append((exact_q - math.floor(exact_q), s))

    remainders.sort(reverse=True)
    while assigned < n_target:
        for _, s in remainders:
            if assigned >= n_target:
                break
            if quotas[s] < len(by_subj[s]):
                quotas[s] += 1
                assigned += 1
    while assigned > n_target:
        for _, s in reversed(remainders):
            if assigned <= n_target:
                break
            if quotas[s] > 1:
                quotas[s] -= 1
                assigned -= 1

    selected: list[dict[str, Any]] = []
    for s in subjects:
        rows = by_subj[s]
        perm = rng.permutation(len(rows))[: quotas[s]]
        for p_i in sorted(int(x) for x in perm):
            r = rows[p_i]
            ch = r["choices"]
            prompt = (
                f"The following is a multiple choice question about {s.replace('_', ' ')}.\n\n"
                f"{r['question'].strip()}\n"
                f"A. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\n"
                f"Answer:"
            )
            assert not prompt.endswith("Answer: "), "Double-space MMLU prompt guard triggered"
            ids = _encode_prompt(prompt)
            selected.append({
                "idx": len(selected),
                "orig_idx": int(r["orig_idx"]),
                "subject": s,
                "input_ids": ids,
                "answer_idx": int(r["answer"]),
            })

    orig_order_sha = sha256_bytes(json.dumps([x["orig_idx"] for x in selected]).encode("utf-8"))
    return selected, choice_ids, {
        "source": "cais/mmlu:all:test",
        "n_items": len(selected),
        "n_subjects": len(subjects),
        "seed": seed,
        "choice_token_ids": choice_ids,
        "selected_orig_idx_sha256": orig_order_sha,
    }


# ---------------------------------------------------------------------------
# Deterministic Evaluators: WikiText-2 test PPL & MMLU-1000 Logits/KL/Acc
# ---------------------------------------------------------------------------

@torch.inference_mode()
def eval_wikitext2_ppl(
    model: nn.Module,
    blocks: torch.Tensor,
    batch_size: int,
    device: torch.device,
    logit_chunk_toks: int = 64,
) -> dict[str, Any]:
    """Evaluate exact WikiText-2 test NLL & PPL using `deterministic_chunked(q_chunk=256)` and
    sequence-chunked `lm_head` (`logit_chunk_toks=64`) for bounded peak memory and bit-exact NLL.
    """
    n_blocks, seq_len = blocks.shape
    mask_template = torch.ones((batch_size, seq_len), dtype=torch.long, device=device)
    pos_template = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0).expand(batch_size, -1)
    block_nlls: list[float] = []
    tot_nll = 0.0
    tot_toks = 0
    try:
        backbone, lm_head, softcap = resolve_text_backbone_and_head(model)
        use_split_head = backbone is not None and lm_head is not None
    except Exception:
        backbone, lm_head, softcap = None, None, None
        use_split_head = False

    for start in range(0, n_blocks, batch_size):
        end = min(start + batch_size, n_blocks)
        cur = blocks[start:end].to(device)
        orig_n = cur.shape[0]
        if orig_n < batch_size:
            rep = batch_size - orig_n
            cur = torch.cat([cur, cur[:1].repeat(rep, 1)], dim=0)

        if use_split_head and backbone is not None and lm_head is not None:
            hidden = backbone(
                input_ids=cur,
                attention_mask=mask_template,
                position_ids=pos_template,
                use_cache=False,
            ).last_hidden_state[:orig_n, :-1, :]  # [orig_n, seq_len - 1, H]
            shift_labels = cur[:orig_n, 1:]       # [orig_n, seq_len - 1]
            blk_sum = torch.zeros((orig_n,), dtype=torch.float64, device=device)
            n_pos = seq_len - 1
            for s0 in range(0, n_pos, logit_chunk_toks):
                s1 = min(n_pos, s0 + logit_chunk_toks)
                logits_c = apply_final_logit_softcapping(lm_head(hidden[:, s0:s1, :]).float(), softcap)
                labels_c = shift_labels[:, s0:s1]
                per_tok_c = F.cross_entropy(
                    logits_c.reshape(-1, logits_c.shape[-1]),
                    labels_c.reshape(-1),
                    reduction="none",
                ).view(orig_n, s1 - s0)
                blk_sum.add_(per_tok_c.double().sum(dim=1))
                del logits_c, per_tok_c
            per_blk = (blk_sum / float(n_pos)).cpu().tolist()
            block_nlls.extend(float(v) for v in per_blk)
            tot_nll += float(blk_sum.sum().item())
            tot_toks += int(orig_n * n_pos)
            del hidden, blk_sum
        else:
            out = model(
                input_ids=cur,
                attention_mask=mask_template,
                position_ids=pos_template,
                use_cache=False,
            )
            shift_logits = out.logits[:orig_n, :-1, :].float()
            shift_labels = cur[:orig_n, 1:]
            per_tok = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.shape[-1]),
                shift_labels.reshape(-1),
                reduction="none",
            ).view(orig_n, seq_len - 1)
            per_blk = per_tok.mean(dim=1).cpu().tolist()
            block_nlls.extend(float(v) for v in per_blk)
            tot_nll += float(per_tok.sum().item())
            tot_toks += int(orig_n * (seq_len - 1))
            del out, shift_logits, per_tok

    mean_nll = tot_nll / max(1, tot_toks)
    ppl = math.exp(min(mean_nll, 80.0))
    return {
        "mean_nll": round(mean_nll, 7),
        "ppl": round(ppl, 6),
        "n_blocks": n_blocks,
        "n_scored_tokens": tot_toks,
        "per_block_nll": [round(x, 6) for x in block_nlls],
    }


@torch.inference_mode()
def eval_mmlu_logits(
    model: nn.Module,
    items: list[dict[str, Any]],
    choice_ids: list[int],
    pad_token_id: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate deterministic MMLU-1000 last-token log-probabilities (`[N, 4]` choice + `[N, V]` fp16
    log_probs stored in CPU RAM for exact full-vocab KL without extra GPU VRAM).
    """
    n = len(items)
    order = sorted(range(n), key=lambda i: len(items[i]["input_ids"]))
    choice_logits_all = torch.zeros((n, 4), dtype=torch.float32)
    full_logp_all: Optional[torch.Tensor] = None
    correct_vec = [0] * n
    choice_idx_t = torch.tensor(choice_ids, dtype=torch.long, device=device)
    try:
        backbone, lm_head, softcap = resolve_text_backbone_and_head(model)
        use_split_head = backbone is not None and lm_head is not None
    except Exception:
        backbone, lm_head, softcap = None, None, None
        use_split_head = False

    for start in range(0, n, batch_size):
        batch_ord = order[start : start + batch_size]
        orig_n = len(batch_ord)
        max_l = max(len(items[i]["input_ids"]) for i in batch_ord)
        ids_rows: list[list[int]] = []
        mask_rows: list[list[int]] = []
        for idx in batch_ord:
            seq = items[idx]["input_ids"]
            pad_n = max_l - len(seq)
            ids_rows.append([pad_token_id] * pad_n + seq)
            mask_rows.append([0] * pad_n + [1] * len(seq))
        while len(ids_rows) < batch_size:
            ids_rows.append(ids_rows[0])
            mask_rows.append(mask_rows[0])

        b_ids = torch.tensor(ids_rows, dtype=torch.long, device=device)
        b_mask = torch.tensor(mask_rows, dtype=torch.long, device=device)
        b_pos = (b_mask.long().cumsum(-1) - 1).clamp(min=0)
        if use_split_head and backbone is not None and lm_head is not None:
            hidden_last = backbone(
                input_ids=b_ids,
                attention_mask=b_mask,
                position_ids=b_pos,
                use_cache=False,
            ).last_hidden_state[:orig_n, -1, :]
            last_f = apply_final_logit_softcapping(lm_head(hidden_last).float(), softcap)
            del hidden_last
        else:
            out = model(
                input_ids=b_ids,
                attention_mask=b_mask,
                position_ids=b_pos,
                use_cache=False,
            )
            last_f = out.logits[:orig_n, -1, :].float()
            del out
        logp_full = F.log_softmax(last_f, dim=-1)
        if full_logp_all is None:
            full_logp_all = torch.empty((n, logp_full.shape[-1]), dtype=torch.float16)

        c_logits = last_f.index_select(dim=-1, index=choice_idx_t)
        preds = torch.argmax(c_logits, dim=-1).cpu().tolist()

        for local_j, global_i in enumerate(batch_ord):
            choice_logits_all[global_i] = c_logits[local_j].cpu()
            full_logp_all[global_i] = logp_full[local_j].to(torch.float16).cpu()
            correct_vec[global_i] = int(preds[local_j] == items[global_i]["answer_idx"])

        del last_f, logp_full, c_logits

    assert full_logp_all is not None
    acc = float(sum(correct_vec)) / max(1, n)
    return {
        "acc": round(acc, 6),
        "n_correct": int(sum(correct_vec)),
        "n_items": n,
        "correct_vec": correct_vec,
        "choice_logits": choice_logits_all,
        "full_logp_fp16": full_logp_all,
    }


def compute_mmlu_kl_metrics(ref: dict[str, Any], cur: dict[str, Any]) -> dict[str, Any]:
    """Compute exact 4-way choice KL and exact full-vocab last-token KL: KL(p_ref || p_cur)."""
    lp_ref4 = F.log_softmax(ref["choice_logits"].float(), dim=-1)
    lp_cur4 = F.log_softmax(cur["choice_logits"].float(), dim=-1)
    p_ref4 = lp_ref4.exp()
    kl4_vec = (p_ref4 * (lp_ref4 - lp_cur4)).sum(dim=-1).clamp(min=0.0)

    n = ref["full_logp_fp16"].shape[0]
    klv_list: list[torch.Tensor] = []
    for s in range(0, n, 128):
        lr = ref["full_logp_fp16"][s : s + 128].float()
        lc = cur["full_logp_fp16"][s : s + 128].float()
        lr = lr - torch.logsumexp(lr, dim=-1, keepdim=True)
        lc = lc - torch.logsumexp(lc, dim=-1, keepdim=True)
        klv_list.append((lr.exp() * (lr - lc)).sum(dim=-1).clamp(min=0.0))
    klv_vec = torch.cat(klv_list, dim=0)

    return {
        "kl_4way_mean": round(float(kl4_vec.mean().item()), 8),
        "kl_4way_median": round(float(kl4_vec.median().item()), 8),
        "kl_vocab_mean": round(float(klv_vec.mean().item()), 8),
        "kl_vocab_median": round(float(klv_vec.median().item()), 8),
        "delta_acc": round(float(cur["acc"] - ref["acc"]), 6),
        "kl_4way_per_item": [round(float(x), 7) for x in kl4_vec.tolist()],
        "kl_vocab_per_item": [round(float(x), 7) for x in klv_vec.tolist()],
    }


# ---------------------------------------------------------------------------
# Weight Backup, Restore, and Exact IEEE fp16 Linear Forward Context
# ---------------------------------------------------------------------------

@torch.no_grad()
def backup_base_weights_cpu(linears: list[tuple[str, nn.Linear]]) -> dict[str, torch.Tensor]:
    """Snapshot frozen base weights to host CPU RAM (zero extra GPU VRAM)."""
    return {name: mod.weight.detach().cpu().clone() for name, mod in linears}


def _restore_dtype_and_weights(linears: list[tuple[str, nn.Linear]], backup_cpu: dict[str, torch.Tensor]) -> None:
    """Restore exact original dtype (bf16/fp32) and exact weight values from CPU backup."""
    for name, mod in linears:
        src = backup_cpu[name]
        mod.weight.data = src.to(device=mod.weight.device, dtype=src.dtype).clone()


class _ExactFp16LinearForwardContext:
    """Executes base projections with exact IEEE fp16 (10-bit mantissa) weights without
    truncating 10-bit weights back to 7-bit bf16 and without fp16 activation overflow.

    On CUDA with bf16 activations, uses exact power-of-two exponent scaling (`scale = 2^k`
    when `max|x| > 256`) so normal 7-bit bf16 activations map losslessly into 10-bit fp16
    Tensor Cores (fp32 accumulator), with an automatic `torch.isfinite(y).all()` fp32 fallback.
    """

    def __init__(self, target_modules: list[tuple[str, nn.Module]]):
        self.target_modules = target_modules
        self.orig_forwards: dict[str, Any] = {}

    def __enter__(self) -> "_ExactFp16LinearForwardContext":
        for name, mod in self.target_modules:
            self.orig_forwards[name] = mod.forward
            lin = mod.base_linear if hasattr(mod, "base_linear") else mod

            def _make_fwd(m_ref: nn.Linear):
                def _fp16_weight_forward(x: torch.Tensor) -> torch.Tensor:
                    w = m_ref.weight
                    b = m_ref.bias
                    if x.is_cuda and w.dtype == torch.float16 and x.dtype == torch.bfloat16:
                        amax = float(x.abs().amax().item())
                        if amax > 256.0:
                            exp_shift = math.ceil(math.log2(amax / 256.0))
                            scale = float(2.0 ** exp_shift)
                            inv_scale = 1.0 / scale
                            x_h = (x * inv_scale).to(torch.float16)
                            b_h = None if b is None else (b.float() * inv_scale).to(torch.float16)
                            y_h = F.linear(x_h, w, b_h)
                            y = y_h.to(x.dtype) * scale
                        else:
                            x_h = x.to(torch.float16)
                            b_h = None if b is None else b.to(torch.float16)
                            y = F.linear(x_h, w, b_h).to(x.dtype)
                        if bool(torch.isfinite(y).all().item()):
                            return y
                    b_f = b.float() if b is not None else None
                    y = F.linear(x.float(), w.float(), b_f)
                    return y.to(x.dtype)
                return _fp16_weight_forward

            mod.forward = _make_fwd(lin)  # type: ignore[method-assign]
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for name, mod in self.target_modules:
            mod.forward = self.orig_forwards[name]  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# Null-Space Unit Adapters and Multi-Step Folding Helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_nullspace_unit_adapters(
    model: nn.Module,
    calib_cache: KfacCalibrationCache,
    rank: int = 16,
    k0: int = 128,
    seed: int = 42,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Construct exact rank-r unit-RMS null-space adapters `(B_unit, A_null)` for every adapted
    linear module using FineWeb-Edu `U_0` from `KfacCalibrationCache.get_u0_subspace(...)`.
    """
    linears = iter_target_linears(model)
    rng = make_generator(seed, device="cpu")
    adapters: dict[str, dict[str, Any]] = {}
    max_null_leak = 0.0
    w_rms_list: list[float] = []

    for name, mod in linears:
        U0 = calib_cache.get_u0_subspace(name, k0=k0).float().cpu()  # [d_in, k0_eff]
        d_out, d_in = int(mod.out_features), int(mod.in_features)
        r_use = min(rank, max(1, d_in - U0.shape[1] - 1), d_out)

        A_raw = torch.randn(d_in, r_use, generator=rng, dtype=torch.float32)
        for _ in range(2):
            A_raw = A_raw - U0 @ (U0.T @ A_raw)
        Q_A, _ = torch.linalg.qr(A_raw, mode="reduced")
        A_null = Q_A.T.contiguous()  # [r_use, d_in], orthonormal rows

        null_leak = float(torch.linalg.norm(A_null @ U0).item())
        assert null_leak < 1e-4, f"Null-space orthogonalization failed on {name}: ||A U_0||_F = {null_leak}"
        max_null_leak = max(max_null_leak, null_leak)

        B_raw = torch.randn(d_out, r_use, generator=rng, dtype=torch.float32)
        fro_sq = float((B_raw * B_raw).sum().item())
        rms_ba = math.sqrt(fro_sq / float(d_out * d_in))
        B_unit = (B_raw / max(rms_ba, 1e-30)).contiguous()

        w_bf16 = mod.weight.detach().float()
        sigma_w = float(torch.sqrt((w_bf16 * w_bf16).mean()).item())
        w_rms_list.append(sigma_w)

        adapters[name] = {
            "A_null": A_null,
            "B_unit": B_unit,
            "rank": r_use,
            "d_out": d_out,
            "d_in": d_in,
            "k0": int(U0.shape[1]),
            "sigma_w": sigma_w,
            "null_leak_fro": null_leak,
        }

    meta = {
        "n_modules": len(adapters),
        "rank": rank,
        "k0_requested": k0,
        "max_A_U0_fro_err": float(f"{max_null_leak:.3e}"),
        "mean_sigma_W": round(float(np.mean(w_rms_list)), 6),
        "min_sigma_W": round(float(np.min(w_rms_list)), 6),
        "max_sigma_W": round(float(np.max(w_rms_list)), 6),
    }
    return adapters, meta


@torch.no_grad()
def build_unfolded_adapter_bank(
    controller: BankAdapterController,
    adapters: dict[str, dict[str, Any]],
    tau7_target: float,
    scale_mult: float = 1.0,
    device: torch.device | str = "cpu",
) -> AdapterBankState:
    """Build an `AdapterBankState` (`mode="static"`, `scale_mult = sqrt(rank)` so `state.scale == 1.0`)
    holding the null-space unfolded `fp32` residual factors `(A_null, B_unit * sigma_d)`.
    """
    dev = torch.device(device)
    ranks = {int(adapters[sp.name]["rank"]) for sp in controller.specs}
    r_common = min(ranks)
    bank = controller.init_bank(
        rank=r_common,
        mode="static",
        init_gate_logit=2.0,
        scale_mult=math.sqrt(float(max(1, r_common))),
        min_rank=2,
        allowed_ranks=tuple(sorted({0, 2, 4, 6, 8, 12, 16, r_common})),
        seed=42,
        device=dev,
    )
    for spec in controller.specs:
        ad = adapters[spec.name]
        mg = bank.modules[spec.name]
        r_use = int(ad["rank"])
        sigma_d = (2.0 ** (-7)) * ad["sigma_w"] / float(tau7_target) * float(scale_mult)
        A = ad["A_null"][:r_common].to(device=dev, dtype=torch.float32)
        B = (ad["B_unit"][:, :r_common] * sigma_d).to(device=dev, dtype=torch.float32)
        mg.rank = r_common
        mg.scale_mult = math.sqrt(float(max(1, r_common)))
        mg.A.data.copy_(A)
        mg.B.data.copy_(B)
        if r_use != r_common:
            raise ValueError(f"Expected uniform adapter rank across modules, got {r_use} vs {r_common} on {spec.name}")
    bank.metadata.update({"source": "nullspace_exact", "tau7_target": float(tau7_target), "scale_mult": float(scale_mult)})
    return bank


@torch.no_grad()
def apply_folded_weights_in_place(
    linears: list[tuple[str, nn.Linear]],
    backup_cpu: dict[str, torch.Tensor],
    adapters: dict[str, dict[str, Any]],
    tau7_target: float,
    regime: str,
    seed: int = 42,
    n_steps: int = 1,
) -> dict[str, Any]:
    """Apply a folded precision regime across all adapted modules cleanly from `backup_cpu`."""
    zero_fracs: list[float] = []
    alphas: list[float] = []
    coss: list[float] = []
    tot_dw_sq = 0.0
    tot_eff_sq = 0.0

    for idx, (name, mod) in enumerate(linears):
        dev = mod.weight.device
        ad = adapters[name]
        w0_f = backup_cpu[name].to(device=dev, dtype=torch.float32)
        A_null = ad["A_null"].to(device=dev, dtype=torch.float32)
        sigma_d = (2.0 ** (-7)) * ad["sigma_w"] / float(tau7_target)
        B_step = (ad["B_unit"] * sigma_d).to(device=dev, dtype=torch.float32)
        dW_step = B_step @ A_null

        if regime == "folded_bf16_rtn":
            w_cur = w0_f.to(torch.bfloat16)
            w_init = w_cur.float()
            for _ in range(n_steps):
                w_cur, _ = fold_bf16_rtn(w_cur, dW_step)
            dW_tot = dW_step * float(n_steps)
            dW_eff = w_cur.float() - w_init
            mod.weight.data = w_cur.to(dtype=backup_cpu[name].dtype)

        elif regime == "folded_bf16_faircast_sr":
            rng = make_generator(seed + idx * 1009, device=dev)
            w_cur = w0_f.to(torch.bfloat16)
            w_init = w_cur.float()
            for _ in range(n_steps):
                w_cur, _ = fold_bf16_faircast_sr(w_cur, dW_step, rng=rng)
            dW_tot = dW_step * float(n_steps)
            dW_eff = w_cur.float() - w_init
            mod.weight.data = w_cur.to(dtype=backup_cpu[name].dtype)

        elif regime == "folded_fp16_rtn":
            w_cur = w0_f.to(torch.float16)
            w_init = w_cur.float()
            for _ in range(n_steps):
                w_cur, _ = fold_fp16_rtn(w_cur, dW_step)
            dW_tot = dW_step * float(n_steps)
            dW_eff = w_cur.float() - w_init
            mod.weight.data = w_cur.to(torch.float16)

        else:
            raise ValueError(f"Unsupported folded regime: {regime}")

        dw_sq = float((dW_tot * dW_tot).sum().item())
        eff_sq = float((dW_eff * dW_eff).sum().item())
        dot = float((dW_eff * dW_tot).sum().item())
        tot_dw_sq += dw_sq
        tot_eff_sq += eff_sq
        zero_fracs.append(float(((dW_eff == 0.0) & (dW_tot.abs() > 0.0)).float().mean().item()))
        alphas.append(dot / max(dw_sq, 1e-30))
        c, _ = safe_ratio(dot, math.sqrt(max(eff_sq * dw_sq, 0.0)), eps=1e-30)
        coss.append(0.0 if c is None else c)

        del w0_f, A_null, B_step, dW_step, w_cur, w_init, dW_tot, dW_eff

    return {
        "n_modules_folded": len(linears),
        "n_steps": n_steps,
        "mean_zero_frac": round(float(np.mean(zero_fracs)), 6),
        "mean_alpha": round(float(np.mean(alphas)), 6),
        "mean_cos": round(float(np.mean(coss)), 6),
        "total_dw_fro_sq": float(f"{tot_dw_sq:.4e}"),
        "total_eff_fro_sq": float(f"{tot_eff_sq:.4e}"),
    }
