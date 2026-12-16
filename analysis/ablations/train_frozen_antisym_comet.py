#!/usr/bin/env python3
"""Train frozen ESM3 antisym_diff probe to epoch 50 with exact ESM-MSR loss and Comet logging every 2 epochs.

Exact ESM-MSR (configs/recipe.yaml) loss controls:
  - Noisy-floor Tobit NLL: lambda_reg=15.0, sigma_y=0.28, mu_f=-0.14, sigma_f=0.50 (range bounds included)
  - Censored ListMLE: ~80-member lists (4 positions x 20 AAs, matching block_list_rows=4),
    rescaled by rank_list_size / n_valid (norm_to=16), rank_censor_threshold=-1.0,
    including WT identity anchor cell (pred=0, y=0, cens=0)
  - Domain steps: 1 step per MegaScale library, doubles weighted by block_pair_weight=0.38
"""
from __future__ import annotations

import argparse
import configparser
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from esm_msr import censoring
from esm_msr.losses import ListMLELoss, tobit_regression_loss

from frozen_wt_mt_mlp import TOBIT_PARAMS, evaluate_model
from sweep_antisym_diff import AntisymDiffMLP


def _comet_api_key() -> str | None:
    key = os.environ.get("COMET_API_KEY")
    if key:
        return key
    try:
        cfg = configparser.ConfigParser()
        cfg.read(os.path.expanduser("~/.comet.config"))
        return cfg.get("comet", "api_key", fallback=None)
    except Exception:
        return None


def _msr_listmle_loss(
    crit: ListMLELoss,
    preds: torch.Tensor,
    ddg: torch.Tensor,
    cens: torch.Tensor,
    *,
    group_size: int = 80,
    norm_to: int = 16,
) -> torch.Tensor:
    """Exact ESM-MSR ListMLE: batched ~80-item lists (block_list_rows=4) with WT identity cell, rescaled by norm_to / list_len."""
    n = int(preds.numel())
    if n < 2:
        return preds.sum() * 0.0
    dev = preds.device
    perm = torch.randperm(n, device=dev)
    n_groups = max(1, -(-n // group_size))
    pad = n_groups * group_size - n
    if pad > 0:
        idx = torch.cat([perm, torch.zeros(pad, dtype=torch.long, device=dev)]).view(n_groups, group_size)
        valid_m = torch.ones(n_groups * group_size, dtype=torch.bool, device=dev)
        valid_m[n:] = False
        valid_m = valid_m.view(n_groups, group_size)
    else:
        idx = perm.view(n_groups, group_size)
        valid_m = torch.ones((n_groups, group_size), dtype=torch.bool, device=dev)

    # Append WT identity anchor cell (pred=0, ddG=0, cens=0, mask=True) to every list
    z_f = torch.zeros((n_groups, 1), device=dev, dtype=preds.dtype)
    z_y = torch.zeros((n_groups, 1), device=dev, dtype=ddg.dtype)
    z_c = torch.zeros((n_groups, 1), device=dev, dtype=cens.dtype)
    t_m = torch.ones((n_groups, 1), device=dev, dtype=torch.bool)

    p = torch.cat([preds[idx], z_f], dim=1)
    y = torch.cat([ddg[idx], z_y], dim=1)
    c = torch.cat([cens[idx], z_c], dim=1)
    m = torch.cat([valid_m, t_m], dim=1)
    mean_len = float(m.float().sum(dim=1).mean().item())
    return crit.forward_censored(p, y, m, c) * (float(norm_to) / max(1.0, mean_len))


def run_train(
    data: dict,
    train_libs: list[dict],
    device: torch.device,
    *,
    exp_name: str,
    hidden_dim: int = 512,
    depth: int = 2,
    dropout: float = 0.3,
    weight_decay: float = 5e-2,
    lr: float = 3e-4,
    lambda_reg: float = 15.0,
    lambda_rank: float = 0.5,
    rank_list_size: int = 16,
    list_group_size: int = 80,
    pair_weight: float = 0.38,
    epochs: int = 50,
    eval_every: int = 2,
    warmup_steps: int = 125,
    seed: int = 1,
    comet_project: str = "revision-ablations",
    out_dir: Path | None = None,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = AntisymDiffMLP(hidden_dim=hidden_dim, depth=depth, dropout=dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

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

    exp = None
    api_key = _comet_api_key()
    if api_key:
        import comet_ml
        exp = comet_ml.start(api_key=api_key, project_name=comet_project)
        exp.set_name(exp_name)
        exp.add_tags(["authoritative", "frozen_antisym", f"e{epochs}", f"rank{lambda_rank}"])
        exp.log_parameters({
            "experiment_name": exp_name,
            "arch": "antisym_diff",
            "freeze_backbone": True,
            "plddt_mode": "one",
            "hidden_dim": hidden_dim,
            "depth": depth,
            "dropout": dropout,
            "weight_decay": weight_decay,
            "learning_rate": lr,
            "lambda_reg": lambda_reg,
            "lambda_rank": lambda_rank,
            "rank_list_size": rank_list_size,
            "list_group_size": list_group_size,
            "block_pair_weight": pair_weight,
            "num_epochs": epochs,
            "eval_every": eval_every,
            "seed": seed,
            "trainable_params": n_params,
            **TOBIT_PARAMS,
        })
        print(f"[COMET] Logging {exp_name} -> {exp.url}", flush=True)
    else:
        print("[COMET] No API key found; logging locally only.", flush=True)

    def _log_eval(m: dict, epoch: int, step: int, train_loss: float | None = None, cur_lr: float | None = None):
        payload = {
            "val_unmasked_rho_combined_avg": m["val_rho_combined_avg"],
            "val_unmasked_rho_singles_wt_avg": m["val_rho_singles_avg"],
            "val_unmasked_rmse_combined_avg": m["val_rmse_combined_avg"],
            "val_unmasked_epi_beyond_rho_comb": m["epi_beyond_rho_comb"],
            "val_unmasked_epi_cell_mag_comb": m["epi_cell_mag_comb"],
            "val_unmasked_rho_combined/s461": m.get("ext_s461_rho", float("nan")),
            "val_unmasked_rho_combined/ssym": m.get("ext_ssym_rho", float("nan")),
            "val_unmasked_rho_combined/ptmuld": m.get("ext_ptmuld_rho", float("nan")),
        }
        if train_loss is not None:
            payload["train/loss"] = train_loss
        if cur_lr is not None:
            payload["lr/mlp"] = cur_lr
        if exp is not None:
            exp.log_metrics({k: v for k, v in payload.items() if np.isfinite(v)}, step=step, epoch=epoch)

    print(f"\n=== {exp_name} (h={hidden_dim}, d={dropout}, wd={weight_decay}, lr={lr}, reg={lambda_reg}, rank={lambda_rank}, list_grp={list_group_size}, norm_to={rank_list_size}, epochs={epochs}) ===", flush=True)
    # Epoch 0 pre-train check
    m0 = evaluate_model(model, data, device)
    _log_eval(m0, epoch=0, step=0)

    rng = np.random.default_rng(seed)
    t0 = time.time()
    best_rho = -1.0
    best_m = None
    best_state = None
    history = []
    global_step = 0

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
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
                loss = loss + lambda_reg * tobit_regression_loss(pred_dg[sm], tgt_dg[sm], bnd_dg[sm], cens_r[sm], **TOBIT_PARAMS).mean()
                if crit_rank is not None:
                    loss = loss + lambda_rank * _msr_listmle_loss(
                        crit_rank, preds[sm], ddg[sm], cens_all[sm],
                        group_size=list_group_size, norm_to=rank_list_size,
                    )
            if pair_weight > 0 and lib["dbl"].any():
                dm = lib["dbl"].to(device, non_blocking=True)
                l_d = lambda_reg * tobit_regression_loss(pred_dg[dm], tgt_dg[dm], bnd_dg[dm], cens_r[dm], **TOBIT_PARAMS).mean()
                if crit_rank is not None:
                    l_d = l_d + lambda_rank * _msr_listmle_loss(
                        crit_rank, preds[dm], ddg[dm], cens_all[dm],
                        group_size=list_group_size, norm_to=rank_list_size,
                    )
                loss = loss + pair_weight * l_d

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())
            global_step += 1

        avg_loss = ep_loss / max(1, len(train_libs))
        cur_lr = float(opt.param_groups[0]["lr"])

        if ep % eval_every == 0 or ep == epochs:
            m = evaluate_model(model, data, device)
            m["epoch"] = ep
            m["step"] = global_step
            m["train_loss"] = avg_loss
            m["lr"] = cur_lr
            history.append(m)
            _log_eval(m, epoch=ep, step=global_step, train_loss=avg_loss, cur_lr=cur_lr)

            if m["val_rho_combined_avg"] > best_rho:
                best_rho = m["val_rho_combined_avg"]
                best_m = dict(m)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            print(
                f"  ep {ep:02d}/{epochs} | lr={cur_lr:.2e} loss={avg_loss:.3f} | "
                f"val_rho={m['val_rho_combined_avg']:.4f} (sing={m['val_rho_singles_avg']:.4f}) "
                f"rmse={m['val_rmse_combined_avg']:.4f} | "
                f"epi_beyond={m['epi_beyond_rho_comb']:.4f} epi_cell={m['epi_cell_mag_comb']:.4f} | "
                f"s461={m.get('ext_s461_rho', float('nan')):.4f} ssym={m.get('ext_ssym_rho', float('nan')):.4f} ptm={m.get('ext_ptmuld_rho', float('nan')):.4f}",
                flush=True,
            )

    dt = time.time() - t0
    comet_url = exp.url if exp is not None else None
    if exp is not None:
        exp.end()

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": best_state, "best": best_m, "last": history[-1], "comet_url": comet_url}, out_dir / f"{exp_name}_best.pt")
        (out_dir / f"{exp_name}_history.json").write_text(json.dumps({"best": best_m, "last": history[-1], "comet_url": comet_url, "history": history}, indent=2) + "\n")

    print(
        f"DONE {exp_name} in {dt:.1f}s | BEST@ep{best_m['epoch']:02d}: val_rho={best_m['val_rho_combined_avg']:.4f} rmse={best_m['val_rmse_combined_avg']:.4f} "
        f"epi_beyond={best_m['epi_beyond_rho_comb']:.4f} epi_cell={best_m['epi_cell_mag_comb']:.4f} | "
        f"LAST@ep{history[-1]['epoch']:02d}: val_rho={history[-1]['val_rho_combined_avg']:.4f} rmse={history[-1]['val_rmse_combined_avg']:.4f} "
        f"epi_beyond={history[-1]['epi_beyond_rho_comb']:.4f} epi_cell={history[-1]['epi_cell_mag_comb']:.4f}",
        flush=True,
    )
    return {"exp_name": exp_name, "best": best_m, "last": history[-1], "comet_url": comet_url}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--emb_cache", type=str, default="/home/sareeves/playground/esm-msr-devel/tmp/frozen_wt_mt_perpos_cache_c6.pt")
    parser.add_argument("--out_dir", type=str, default="/home/sareeves/playground/esm-msr-devel/distributed_train/local_runs/frozen_antisym_e50")
    parser.add_argument("--lambda_ranks", type=str, default="0.5,1.0")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--eval_every", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.90)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = torch.load(args.emb_cache, map_location="cpu", weights_only=False)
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

    out_dir = Path(args.out_dir)
    for lrk in [float(x.strip()) for x in args.lambda_ranks.split(",") if x.strip()]:
        rtag = f"r{int(round(lrk * 10)):02d}"
        run_train(
            data, train_libs, device,
            exp_name=f"FINAL_p0_frozen_antisym_e{args.epochs}_{rtag}_s{args.seed}",
            lambda_rank=lrk,
            epochs=args.epochs,
            eval_every=args.eval_every,
            seed=args.seed,
            out_dir=out_dir,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
