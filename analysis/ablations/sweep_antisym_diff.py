#!/usr/bin/env python3
"""Fast (~9 min) 2-stage hyperparameter sweep for the frozen ESM3 antisym_diff probe:
    ddG_hat(m) = sum_k [ g(h_MT[p_k]) - g(h_WT[p_k]) ]

Uses the pre-extracted 2.44 GB per-position frozen embedding cache (pLDDT=one, bf16)
and exact MegaScale splits_oct06_capped + noisy-floor Tobit NLL (+ optional ListMLE).
Strictly selects winning hyperparameters on MegaScale validation (no test/OOD peeking).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from esm_msr import censoring, epi_metrics, stats, val_stats
from esm_msr.losses import ListMLELoss, tobit_regression_loss

from frozen_wt_mt_mlp import TOBIT_PARAMS, evaluate_model


class AntisymDiffMLP(nn.Module):
    def __init__(self, hidden_dim: int = 512, depth: int = 2, dropout: float = 0.0):
        super().__init__()
        self.depth = depth
        self.in_norm = nn.LayerNorm(1536)
        self.fc1 = nn.Linear(1536, hidden_dim)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)
        if depth == 3:
            self.fc2 = nn.Linear(hidden_dim, hidden_dim)
            self.drop2 = nn.Dropout(dropout)
            self.norm2 = nn.LayerNorm(hidden_dim)
        else:
            self.fc2 = None
        self.out = nn.Linear(hidden_dim, 1)
        nn.init.normal_(self.out.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.out.bias)

    def _potential(self, h: torch.Tensor) -> torch.Tensor:
        x = self.norm1(self.drop1(self.act(self.fc1(self.in_norm(h.float())))))
        if self.fc2 is not None:
            x = self.norm2(x + self.drop2(self.act(self.fc2(x))))
        return self.out(x).squeeze(-1)

    def forward(self, h_wt: torch.Tensor, h_mt: torch.Tensor, wt_aa: torch.Tensor, mt_aa: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        g_wt = self._potential(h_wt)
        g_mt = self._potential(h_mt)
        return ((g_mt - g_wt) * mask.float()).sum(dim=1)


def _listmle_chunked(crit: ListMLELoss, preds: torch.Tensor, ddg: torch.Tensor, cens: torch.Tensor, list_size: int = 16) -> torch.Tensor:
    n = int(preds.numel())
    if n < 2:
        return preds.sum() * 0.0
    perm = torch.randperm(n, device=preds.device)
    n_lists = max(1, n // list_size)
    usable = n_lists * list_size
    if usable < 2:
        p = preds.unsqueeze(0)
        y = ddg.unsqueeze(0)
        c = cens.unsqueeze(0)
        m = torch.ones_like(p, dtype=torch.bool)
        return crit.forward_censored(p, y, m, c)
    idx = perm[:usable].view(n_lists, list_size)
    p = preds[idx]
    y = ddg[idx]
    c = cens[idx]
    m = torch.ones_like(p, dtype=torch.bool)
    return crit.forward_censored(p, y, m, c)


def run_one(
    data: dict,
    train_libs: list[dict],
    device: torch.device,
    *,
    tag: str,
    hidden_dim: int = 512,
    depth: int = 2,
    dropout: float = 0.0,
    weight_decay: float = 0.0,
    lr: float = 1e-3,
    lambda_rank: float = 0.0,
    epochs: int = 20,
    warmup_steps: int = 125,
    pair_weight: float = 0.38,
    seed: int = 1,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = AntisymDiffMLP(hidden_dim=hidden_dim, depth=depth, dropout=dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Apply weight decay only to Linear weights (never LayerNorm weights or biases)
    decay_p, no_decay_p = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and "norm" not in name:
            decay_p.append(p)
        else:
            no_decay_p.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": weight_decay}, {"params": no_decay_p, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.999),
    )

    total_steps = epochs * len(train_libs)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max(1e-4, step / float(warmup_steps))
        prog = min(1.0, max(0.0, (step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)
    crit_rank = ListMLELoss() if lambda_rank > 0 else None

    rng = np.random.default_rng(seed)
    t0 = time.time()
    best_rho = -1.0
    best_m = None
    last_m = None

    for ep in range(epochs):
        model.train()
        for idx in rng.permutation(len(train_libs)):
            lib = train_libs[idx]
            opt.zero_grad(set_to_none=True)
            preds = model(
                lib["h_wt"].to(device, non_blocking=True),
                lib["h_mt"].to(device, non_blocking=True),
                lib["wt_aa"].to(device, non_blocking=True),
                lib["mt_aa"].to(device, non_blocking=True),
                lib["mask"].to(device, non_blocking=True),
            )
            dg_wt = lib["dg_wt"].to(device, non_blocking=True)
            ddg = lib["ddg"].to(device, non_blocking=True)
            cens_r = lib["cens_range"].to(device, non_blocking=True)
            cens_all = lib["cens"].to(device, non_blocking=True)
            bnd = lib["bound"].to(device, non_blocking=True)
            pred_dg = dg_wt + preds
            tgt_dg = dg_wt + ddg
            bnd_dg = dg_wt + bnd

            loss = torch.tensor(0.0, device=device)
            if lib["sing"].any():
                sm = lib["sing"].to(device, non_blocking=True)
                loss = loss + 15.0 * tobit_regression_loss(pred_dg[sm], tgt_dg[sm], bnd_dg[sm], cens_r[sm], **TOBIT_PARAMS).mean()
                if crit_rank is not None:
                    loss = loss + lambda_rank * _listmle_chunked(crit_rank, preds[sm], ddg[sm], cens_all[sm])
            if pair_weight > 0 and lib["dbl"].any():
                dm = lib["dbl"].to(device, non_blocking=True)
                l_d = 15.0 * tobit_regression_loss(pred_dg[dm], tgt_dg[dm], bnd_dg[dm], cens_r[dm], **TOBIT_PARAMS).mean()
                if crit_rank is not None:
                    l_d = l_d + lambda_rank * _listmle_chunked(crit_rank, preds[dm], ddg[dm], cens_all[dm])
                loss = loss + pair_weight * l_d

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            sched.step()

        m = evaluate_model(model, data, device)
        m["epoch"] = ep
        last_m = dict(m)
        if m["val_rho_combined_avg"] > best_rho:
            best_rho = m["val_rho_combined_avg"]
            best_m = dict(m)

    dt = time.time() - t0
    print(
        f"[{tag:<28}] params={n_params:>9,d} | best@ep{best_m['epoch']:02d}: "
        f"val_rho={best_m['val_rho_combined_avg']:.4f} (sing={best_m['val_rho_singles_avg']:.4f}) "
        f"rmse={best_m['val_rmse_combined_avg']:.4f} "
        f"epi_beyond={best_m['epi_beyond_rho_comb']:.4f} epi_cell={best_m['epi_cell_mag_comb']:.4f} | "
        f"ep19_rho={last_m['val_rho_combined_avg']:.4f} | "
        f"s461={best_m.get('ext_s461_rho', float('nan')):.4f} ssym={best_m.get('ext_ssym_rho', float('nan')):.4f} ptmuld={best_m.get('ext_ptmuld_rho', float('nan')):.4f} ({dt:.0f}s)",
        flush=True,
    )
    return {
        "tag": tag,
        "config": dict(hidden_dim=hidden_dim, depth=depth, dropout=dropout, weight_decay=weight_decay, lr=lr, lambda_rank=lambda_rank, epochs=epochs),
        "params": n_params,
        "best": best_m,
        "last": last_m,
    }


def main() -> int:
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.90)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    emb_cache = Path("/home/sareeves/playground/esm-msr-devel/tmp/frozen_wt_mt_perpos_cache_c6.pt")
    print(f"Loading cached embeddings: {emb_cache}", flush=True)
    data = torch.load(emb_cache, map_location="cpu", weights_only=False)

    train_libs = []
    for lib_name, rec in data["train"].items():
        dg_wt = rec["dG_wt"].float()
        ddg = rec["ddG"].float()
        cens = rec["cens"].long()
        cens_src = rec["cens_src"].long()
        bound = rec["bound"].float()
        n_mut = rec["n_mut"].long()
        cens_range = torch.where(cens_src == censoring.SRC_RANGE, cens, torch.zeros_like(cens))
        ok = torch.isfinite(dg_wt) & (torch.isfinite(ddg) | ((cens_range != 0) & torch.isfinite(bound)))
        sing_mask = ok & (n_mut == 1)
        dbl_mask = ok & (n_mut == 2)
        if int(sing_mask.sum()) == 0 and int(dbl_mask.sum()) == 0:
            continue
        train_libs.append({
            "name": lib_name,
            "h_wt": rec["h_wt"],
            "h_mt": rec["h_mt"],
            "wt_aa": rec["wt_aa"].long(),
            "mt_aa": rec["mt_aa"].long(),
            "mask": rec["mask"],
            "dg_wt": dg_wt,
            "ddg": torch.nan_to_num(ddg, nan=0.0),
            "cens": cens,
            "cens_range": cens_range,
            "bound": bound,
            "sing": sing_mask,
            "dbl": dbl_mask,
        })

    print("\n=== STAGE 1: Regularization & LR Sweep (hidden=512, depth=2, 20 ep, seed=1) ===", flush=True)
    stage1_grid = [
        ("s1_base_d0_wd0_lr1e3",     dict(hidden_dim=512, depth=2, dropout=0.0, weight_decay=0.0,  lr=1e-3)),
        ("s1_d01_wd1e2_lr1e3",       dict(hidden_dim=512, depth=2, dropout=0.1, weight_decay=1e-2, lr=1e-3)),
        ("s1_d02_wd1e2_lr1e3",       dict(hidden_dim=512, depth=2, dropout=0.2, weight_decay=1e-2, lr=1e-3)),
        ("s1_d03_wd1e2_lr1e3",       dict(hidden_dim=512, depth=2, dropout=0.3, weight_decay=1e-2, lr=1e-3)),
        ("s1_d02_wd5e2_lr1e3",       dict(hidden_dim=512, depth=2, dropout=0.2, weight_decay=5e-2, lr=1e-3)),
        ("s1_d02_wd1e2_lr3e4",       dict(hidden_dim=512, depth=2, dropout=0.2, weight_decay=1e-2, lr=3e-4)),
        ("s1_d03_wd5e2_lr3e4",       dict(hidden_dim=512, depth=2, dropout=0.3, weight_decay=5e-2, lr=3e-4)),
        ("s1_d02_wd1e3_lr3e4",       dict(hidden_dim=512, depth=2, dropout=0.2, weight_decay=1e-3, lr=3e-4)),
    ]
    results = []
    for tag, kw in stage1_grid:
        results.append(run_one(data, train_libs, device, tag=tag, **kw))

    # Pick Stage 1 winner strictly on MegaScale val_rho_combined_avg
    best_s1 = max(results, key=lambda r: r["best"]["val_rho_combined_avg"])
    w_cfg = best_s1["config"]
    print(f"\n>>> Stage 1 winner (by MegaScale val_rho): {best_s1['tag']} (val_rho={best_s1['best']['val_rho_combined_avg']:.4f})", flush=True)

    print("\n=== STAGE 2: Capacity, Depth & ListMLE Sweep around Stage 1 Winner ===", flush=True)
    stage2_grid = [
        ("s2_h256",       dict(hidden_dim=256,  depth=2, dropout=w_cfg["dropout"], weight_decay=w_cfg["weight_decay"], lr=w_cfg["lr"])),
        ("s2_h1024",      dict(hidden_dim=1024, depth=2, dropout=w_cfg["dropout"], weight_decay=w_cfg["weight_decay"], lr=w_cfg["lr"])),
        ("s2_depth3_512", dict(hidden_dim=512,  depth=3, dropout=w_cfg["dropout"], weight_decay=w_cfg["weight_decay"], lr=w_cfg["lr"])),
        ("s2_plus_rank",  dict(hidden_dim=512,  depth=2, dropout=w_cfg["dropout"], weight_decay=w_cfg["weight_decay"], lr=w_cfg["lr"], lambda_rank=0.5)),
    ]
    for tag, kw in stage2_grid:
        results.append(run_one(data, train_libs, device, tag=tag, **kw))

    out_path = Path("/home/sareeves/playground/esm-msr-devel/distributed_train/local_runs/frozen_wt_mt_mlp/antisym_diff_sweep.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    overall_best = max(results, key=lambda r: r["best"]["val_rho_combined_avg"])
    print(f"\n=== OVERALL SWEEP WINNER: {overall_best['tag']} | val_rho={overall_best['best']['val_rho_combined_avg']:.4f} | rmse={overall_best['best']['val_rmse_combined_avg']:.4f} | epi_beyond={overall_best['best']['epi_beyond_rho_comb']:.4f} | epi_cell={overall_best['best']['epi_cell_mag_comb']:.4f} ===", flush=True)
    print(f"Saved sweep summary -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
