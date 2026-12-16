#!/usr/bin/env python3
"""Frozen ESM3 per-mutated-residue embedding MLP probe suite (Run 2 & Run 3).

Pre-extracts per-mutated-position frozen ESM3 embeddings (h_WT[p_k], h_MT[p_k]) ONCE in
no_grad() bf16 (pLDDT=one, ~6-8 min on RTX 5090), then trains & compares multiple MLP
readouts in ~15s each on exact MegaScale splits_oct06_capped + noisy-floor Tobit NLL
(sigma_y=0.28, mu_f=-0.14, sigma_f=0.50, block_pair_weight=0.38, no ListMLE):

  1. ``concat``:       MLP(concat([sum_k h_WT[p_k], sum_k h_MT[p_k]])) -> scalar ddG (3072 -> H -> 1)
  2. ``dual_aa20``:    Dual-view learned 20-AA sequence heads (1536 -> H -> 20):
                         0.5 * sum_k (f_wt(h_WT[p_k])[mt] - f_wt(h_WT[p_k])[wt])
                       + 0.5 * sum_k (f_mt(h_MT[p_k])[mt] - f_mt(h_MT[p_k])[wt])
  3. ``shared_aa20``:  Single shared learned 20-AA head (1536 -> H -> 20) averaged across WT + MT views
  4. ``antisym_diff``: Strictly antisymmetric per-position scalar difference (1536 -> H -> 1):
                         sum_k (g(h_MT[p_k]) - g(h_WT[p_k]))
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from tqdm import tqdm

from esm.models.esm3 import ESM3
from esm.pretrained import ESM3_sm_open_v0

from esm_msr import censoring, epi_metrics, stats, val_stats
from esm_msr.data import MutationStabilityDataset
from esm_msr.losses import tobit_regression_loss
from esm_msr.plddt import resolve_plddt_tensors
from esm_msr.preprocess_megascale import read_manifest


TOBIT_PARAMS = dict(sigma_y=0.28, mu_f=-0.14, sigma_f=0.50)
# ESM3 canonical 20 AA token IDs are 4..23 -> map to 0..19 cleanly
CANON_OFFSET = 4


def _mlp_block(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    net = nn.Sequential(
        nn.LayerNorm(in_dim),
        nn.Linear(in_dim, hidden_dim),
        nn.GELU(),
        nn.LayerNorm(hidden_dim),
        nn.Linear(hidden_dim, out_dim),
    )
    nn.init.normal_(net[-1].weight, mean=0.0, std=0.02)
    nn.init.zeros_(net[-1].bias)
    return net


class FrozenProbeHead(nn.Module):
    def __init__(self, arch: str, hidden_dim: int = 1024):
        super().__init__()
        self.arch = arch
        if arch == "concat":
            self.net = _mlp_block(3072, hidden_dim, 1)
        elif arch == "dual_aa20":
            self.net_wt = _mlp_block(1536, hidden_dim, 20)
            self.net_mt = _mlp_block(1536, hidden_dim, 20)
        elif arch == "shared_aa20":
            self.net = _mlp_block(1536, hidden_dim, 20)
        elif arch == "antisym_diff":
            self.net = _mlp_block(1536, hidden_dim, 1)
        else:
            raise ValueError(f"Unknown arch: {arch}")

    def forward(self, h_wt: torch.Tensor, h_mt: torch.Tensor, wt_aa: torch.Tensor, mt_aa: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        h_wt, h_mt: [N, K, 1536] (zero-padded where mask == False)
        wt_aa, mt_aa: [N, K] in 0..19 (clamped safe on padded slots)
        mask: [N, K] bool
        """
        m_f = mask.float()
        if self.arch == "concat":
            e_wt = (h_wt.float() * m_f.unsqueeze(-1)).sum(dim=1)
            e_mt = (h_mt.float() * m_f.unsqueeze(-1)).sum(dim=1)
            return self.net(torch.cat([e_wt, e_mt], dim=-1)).squeeze(-1)

        if self.arch == "antisym_diff":
            # g(h_MT[p_k]) - g(h_WT[p_k]) summed across mutated positions
            g_wt = self.net(h_wt.float()).squeeze(-1)
            g_mt = self.net(h_mt.float()).squeeze(-1)
            return ((g_mt - g_wt) * m_f).sum(dim=1)

        if self.arch == "dual_aa20":
            out_wt = self.net_wt(h_wt.float())  # [N, K, 20]
            out_mt = self.net_mt(h_mt.float())  # [N, K, 20]
        else:  # shared_aa20
            out_wt = self.net(h_wt.float())
            out_mt = self.net(h_mt.float())

        wt_idx = wt_aa.clamp(0, 19).unsqueeze(-1)
        mt_idx = mt_aa.clamp(0, 19).unsqueeze(-1)
        diff_wt = (out_wt.gather(-1, mt_idx) - out_wt.gather(-1, wt_idx)).squeeze(-1)
        diff_mt = (out_mt.gather(-1, mt_idx) - out_mt.gather(-1, wt_idx)).squeeze(-1)
        pred_wt = (diff_wt * m_f).sum(dim=1)
        pred_mt = (diff_mt * m_f).sum(dim=1)
        return 0.5 * pred_wt + 0.5 * pred_mt


def _prep_coords(arr) -> torch.Tensor | None:
    if arr is None:
        return None
    t = torch.as_tensor(arr, dtype=torch.float32)
    if t.dim() == 3:
        t = t.unsqueeze(0)
    while t.dim() > 4 and t.shape[1] == 1:
        t = t.squeeze(1)
    return t


def _prep_struct(arr) -> torch.Tensor | None:
    if arr is None:
        return None
    t = torch.as_tensor(arr, dtype=torch.long)
    if t.dim() == 1:
        t = t.unsqueeze(0)
    while t.dim() > 2 and t.shape[1] == 1:
        t = t.squeeze(1)
    return t


def _mut_key_str(pdb: str, mutations) -> str:
    parts = mutations.split(":") if isinstance(mutations, str) else mutations
    key = []
    for q in parts:
        if isinstance(q, (list, tuple)) and len(q) >= 3:
            key.append((str(pdb), int(q[1]), str(q[2])))
        else:
            s = str(q)
            key.append((str(pdb), int(s[1:-1]), s[-1]))
    return json.dumps(key)


@torch.inference_mode()
def extract_library_embeddings(
    model: ESM3,
    ds: MutationStabilityDataset,
    lib_name: str,
    device: torch.device,
    batch_size: int = 128,
) -> dict:
    """Extract per-mutated-position (h_WT[p_k], h_MT[p_k]) in bf16 for every item in a dataset."""
    n = len(ds)
    items = [ds[i] for i in range(n)]
    max_k = max(len(np.asarray(it["mut_pos"]).reshape(-1)) for it in items)

    groups: dict[tuple, list[int]] = defaultdict(list)
    for idx, it in enumerate(items):
        wt_bytes = np.asarray(it["wt_sequence_tokens"], dtype=np.int64).tobytes()
        groups[(str(it.get("pdb", lib_name)), wt_bytes)].append(idx)

    h_wt_all = torch.zeros((n, max_k, 1536), dtype=torch.bfloat16)
    h_mt_all = torch.zeros((n, max_k, 1536), dtype=torch.bfloat16)
    wt_aa_all = torch.zeros((n, max_k), dtype=torch.int8)
    mt_aa_all = torch.zeros((n, max_k), dtype=torch.int8)
    mask_all = torch.zeros((n, max_k), dtype=torch.bool)

    for (_, _), idxs in groups.items():
        it0 = items[idxs[0]]
        wt_seq = torch.as_tensor(it0["wt_sequence_tokens"], dtype=torch.long, device=device).unsqueeze(0)
        L = int(wt_seq.shape[1])
        coords = _prep_coords(it0.get("coords_orig"))
        struct_tok = _prep_struct(it0.get("structure_tokens_orig"))
        if coords is not None:
            coords = coords.to(device=device)
        if struct_tok is not None:
            struct_tok = struct_tok.to(device=device)
        plddt, avg_plddt = resolve_plddt_tensors("one", coords, None)

        # 1. Single unmasked WT forward pass
        fwd_wt = dict(
            sequence_tokens=wt_seq,
            structure_coords=coords,
            structure_tokens=struct_tok,
            per_res_plddt=plddt,
        )
        if avg_plddt is not None:
            fwd_wt["average_plddt"] = avg_plddt
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_wt = model(**fwd_wt).embeddings[0]  # [L, 1536]

        for idx in idxs:
            pos = torch.as_tensor(items[idx]["mut_pos"], dtype=torch.long, device=device).reshape(-1)
            w_ids = np.asarray(items[idx]["wt_id"], dtype=np.int64).reshape(-1) - CANON_OFFSET
            m_ids = np.asarray(items[idx]["mt_id"], dtype=np.int64).reshape(-1) - CANON_OFFSET
            k = int(pos.numel())
            h_wt_all[idx, :k] = h_wt[pos].to("cpu", dtype=torch.bfloat16)
            wt_aa_all[idx, :k] = torch.from_numpy(np.clip(w_ids, 0, 19).astype(np.int8))
            mt_aa_all[idx, :k] = torch.from_numpy(np.clip(m_ids, 0, 19).astype(np.int8))
            mask_all[idx, :k] = True

        # Conservative dynamic batch sizing for longer sequences
        eff_bs = batch_size if L <= 128 else max(4, min(batch_size, int(batch_size * (128.0 / L) ** 1.5)))

        # 2. Batched unmasked MT forward passes
        for st in range(0, len(idxs), eff_bs):
            chunk = idxs[st : st + eff_bs]
            B = len(chunk)
            mt_seqs = torch.stack(
                [torch.as_tensor(items[i]["mt_sequence_tokens"], dtype=torch.long) for i in chunk], dim=0
            ).to(device=device)
            c_b = coords.expand(B, -1, -1, -1) if coords is not None else None
            s_b = struct_tok.expand(B, -1) if struct_tok is not None else None
            p_b = plddt.expand(B, -1) if plddt is not None else None
            a_b = avg_plddt.expand(B) if avg_plddt is not None else None
            fwd_mt = dict(
                sequence_tokens=mt_seqs,
                structure_coords=c_b,
                structure_tokens=s_b,
                per_res_plddt=p_b,
            )
            if a_b is not None:
                fwd_mt["average_plddt"] = a_b
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_mt = model(**fwd_mt).embeddings  # [B, L, 1536]
            for j, idx in enumerate(chunk):
                pos = torch.as_tensor(items[idx]["mut_pos"], dtype=torch.long, device=device).reshape(-1)
                k = int(pos.numel())
                h_mt_all[idx, :k] = h_mt[j, pos].to("cpu", dtype=torch.bfloat16)

        if L > 200:
            torch.cuda.empty_cache()

    ddg = np.array([float(it.get("ddG", np.nan)) for it in items], dtype=np.float32)
    dddg = np.array([float(it.get("dddG", np.nan)) for it in items], dtype=np.float32)
    dg_wt = np.array([float(it.get("dG_wt", np.nan)) for it in items], dtype=np.float32)
    dg_meas = np.array([float(it.get("dG_meas", np.nan)) for it in items], dtype=np.float32)
    cens = np.array([int(it.get("cens", 0)) for it in items], dtype=np.int8)
    cens_src = np.array([int(it.get("cens_src", 0)) for it in items], dtype=np.int8)
    bound = np.array([float(it.get("cens_bound", np.nan)) for it in items], dtype=np.float32)
    n_mut = np.array([len(np.asarray(it["mut_pos"]).reshape(-1)) for it in items], dtype=np.int8)
    subset_type = [str(it.get("subset_type", "single")) for it in items]
    mut_keys = [_mut_key_str(str(it.get("pdb", lib_name)), it["mutations"]) for it in items]

    return {
        "name": lib_name,
        "h_wt": h_wt_all,
        "h_mt": h_mt_all,
        "wt_aa": wt_aa_all,
        "mt_aa": mt_aa_all,
        "mask": mask_all,
        "ddG": torch.from_numpy(ddg),
        "dddG": torch.from_numpy(dddg),
        "dG_wt": torch.from_numpy(dg_wt),
        "dG_meas": torch.from_numpy(dg_meas),
        "cens": torch.from_numpy(cens),
        "cens_src": torch.from_numpy(cens_src),
        "bound": torch.from_numpy(bound),
        "n_mut": torch.from_numpy(n_mut),
        "subset_type": subset_type,
        "mut_keys": mut_keys,
    }


def extract_all(cache_path: str, emb_cache_path: Path, batch_size: int = 128) -> dict:
    if emb_cache_path.is_file():
        print(f"[CACHE] Loading pre-extracted per-position embeddings from {emb_cache_path}", flush=True)
        return torch.load(emb_cache_path, map_location="cpu", weights_only=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[EXTRACT] Loading frozen ESM3_sm_open_v0 on {device} (bf16, pLDDT=one)...", flush=True)
    t0 = time.time()
    esm3 = ESM3_sm_open_v0().to(device=device, dtype=torch.bfloat16)
    esm3.eval()
    for p in esm3.parameters():
        p.requires_grad_(False)

    manifest = read_manifest(cache_path, "c6")
    common = dict(label_native_cond=False, censor_range=True, cache_version="c6", censor_threshold=-1.0)

    out: dict[str, dict[str, dict]] = {"train": {}, "val": {}, "benchmarks": {}}
    total_variants = 0

    for split_key, subsets in (("train", ("single", "double")), ("val", ("single", "double", "native_cond"))):
        codes = list(manifest[split_key])
        for code in tqdm(codes, desc=f"Extracting {split_key} ({len(codes)} libs)"):
            ds = MutationStabilityDataset(code, cache_path, "ddG_ML", subsets=subsets, **common)
            if len(ds) == 0:
                continue
            rec = extract_library_embeddings(esm3, ds, code, device, batch_size=batch_size)
            out[split_key][code] = rec
            total_variants += len(ds)

    for bname in manifest.get("benchmarks", []):
        ds = MutationStabilityDataset(bname, cache_path, "ddG", subsets=("single", "double"), cache_version="c6", censor_threshold=None)
        if len(ds) == 0:
            continue
        print(f"[EXTRACT] Benchmark {bname} (n={len(ds)})...", flush=True)
        rec = extract_library_embeddings(esm3, ds, bname, device, batch_size=min(32, batch_size))
        out["benchmarks"][bname] = rec
        total_variants += len(ds)

    elapsed = time.time() - t0
    print(f"[EXTRACT] Done: {total_variants:,} variants across {len(out['train'])} train + {len(out['val'])} val + {len(out['benchmarks'])} bench in {elapsed:.1f}s", flush=True)

    emb_cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = emb_cache_path.with_suffix(".pt.tmp")
    torch.save(out, tmp_path)
    os.replace(tmp_path, emb_cache_path)
    print(f"[EXTRACT] Saved cache -> {emb_cache_path} ({emb_cache_path.stat().st_size / 1e9:.2f} GB)", flush=True)
    del esm3
    torch.cuda.empty_cache()
    return out


@torch.no_grad()
def evaluate_model(model: FrozenProbeHead, data: dict, device: torch.device) -> dict:
    model.eval()
    obs_link = val_stats.tobit_link(**TOBIT_PARAMS)

    rhos_comb, rhos_singles, rmses_comb = [], [], []
    pooled = defaultdict(list)

    for lib_name, rec in data["val"].items():
        preds = model(
            rec["h_wt"].to(device),
            rec["h_mt"].to(device),
            rec["wt_aa"].to(device=device, dtype=torch.long),
            rec["mt_aa"].to(device=device, dtype=torch.long),
            rec["mask"].to(device),
        ).cpu().numpy().astype(np.float64)

        ddg = rec["ddG"].numpy().astype(np.float64)
        dddg = rec["dddG"].numpy().astype(np.float64)
        dg_wt = rec["dG_wt"].numpy().astype(np.float64)
        cens = rec["cens"].numpy().astype(int)
        cens_src = rec["cens_src"].numpy().astype(int)
        n_mut = rec["n_mut"].numpy().astype(int)
        st = rec["subset_type"]
        mkeys = [tuple(tuple(t) for t in json.loads(k)) for k in rec["mut_keys"]]

        canon = (cens_src != censoring.SRC_RANGE) & np.isfinite(ddg) & np.isfinite(preds)
        if canon.sum() >= 5:
            r_all = stats.safe_spearman(preds[canon], ddg[canon])
            if np.isfinite(r_all):
                rhos_comb.append(r_all)
            obs_pred = np.where(np.isfinite(dg_wt), obs_link(dg_wt + preds) - dg_wt, preds)
            rmses_comb.append(float(np.sqrt(np.mean((obs_pred[canon] - ddg[canon]) ** 2))))

        sing = canon & (n_mut == 1)
        if sing.sum() >= 5:
            r_s = stats.safe_spearman(preds[sing], ddg[sing])
            if np.isfinite(r_s):
                rhos_singles.append(r_s)

        single_lookup = {mkeys[i][0]: preds[i] for i in range(len(preds)) if len(mkeys[i]) == 1}
        wt_add = np.copy(preds)
        for i, mk in enumerate(mkeys):
            if len(mk) == 2 and mk[0] in single_lookup and mk[1] in single_lookup:
                wt_add[i] = single_lookup[mk[0]] + single_lookup[mk[1]]

        keep_idx = np.flatnonzero(cens_src != censoring.SRC_RANGE)
        for i in keep_idx:
            pooled["mut_key"].append(mkeys[i])
            pooled["subset_type"].append(st[i])
            pooled["cens"].append(cens[i])
            pooled["cens_src"].append(cens_src[i])
            pooled["ddG"].append(ddg[i])
            pooled["dddG"].append(dddg[i])
            pooled["dG_wt"].append(dg_wt[i])
            pooled["wt"].append(wt_add[i])
            pooled["mt"].append(2.0 * preds[i] - wt_add[i])
            pooled["comb"].append(preds[i])

    scored = {
        k: (v if k in ("mut_key", "subset_type") else np.asarray(v))
        for k, v in pooled.items()
    }
    tbl = epi_metrics.Table(scored, obs_link)
    epi_res = epi_metrics.compute(tbl)

    bench_rhos = {}
    for bname, rec in data["benchmarks"].items():
        preds = model(
            rec["h_wt"].to(device),
            rec["h_mt"].to(device),
            rec["wt_aa"].to(device=device, dtype=torch.long),
            rec["mt_aa"].to(device=device, dtype=torch.long),
            rec["mask"].to(device),
        ).cpu().numpy().astype(np.float64)
        ddg = rec["ddG"].numpy().astype(np.float64)
        ok = np.isfinite(ddg) & np.isfinite(preds)
        bench_rhos[bname] = float(spearmanr(preds[ok], ddg[ok])[0]) if ok.sum() >= 5 else float("nan")

    return {
        "val_rho_combined_avg": float(np.mean(rhos_comb)),
        "val_rho_singles_avg": float(np.mean(rhos_singles)),
        "val_rmse_combined_avg": float(np.mean(rmses_comb)),
        "epi_beyond_rho_comb": float(epi_res.get("epi_beyond_rho_comb", float("nan"))),
        "epi_cell_mag_comb": float(epi_res.get("epi_cell_mag_comb", float("nan"))),
        **{f"ext_{k}_rho": v for k, v in bench_rhos.items()},
    }


def train_probe(
    data: dict,
    *,
    arch: str = "concat",
    hidden_dim: int = 1024,
    epochs: int = 20,
    lr: float = 1e-3,
    warmup_steps: int = 125,
    pair_weight: float = 0.38,
    seed: int = 1,
    out_dir: Path | None = None,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = FrozenProbeHead(arch=arch, hidden_dim=hidden_dim).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Keep per-library tensors on CPU pinned-like / transfer per domain step to keep VRAM minimal (~0.5 GB!)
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
            "cens_range": cens_range,
            "bound": bound,
            "sing": sing_mask,
            "dbl": dbl_mask,
        })

    n_steps_per_epoch = len(train_libs)
    total_steps = epochs * n_steps_per_epoch
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=0.0)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max(1e-4, step / float(warmup_steps))
        prog = min(1.0, max(0.0, (step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)

    print(f"\n=== Training FrozenProbeHead (arch={arch}, hidden={hidden_dim}, params={n_params:,}, epochs={epochs}, lr={lr}, pair_w={pair_weight}) ===", flush=True)
    history = []
    best_rho = -1.0
    best_state = None
    best_metrics = None

    rng = np.random.default_rng(seed)
    t_start = time.time()
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(train_libs))
        ep_loss = 0.0
        for idx in order:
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
            bnd = lib["bound"].to(device, non_blocking=True)
            pred_dg = dg_wt + preds
            tgt_dg = dg_wt + ddg
            bnd_dg = dg_wt + bnd

            loss = torch.tensor(0.0, device=device)
            if lib["sing"].any():
                sm = lib["sing"].to(device, non_blocking=True)
                loss = loss + 15.0 * tobit_regression_loss(pred_dg[sm], tgt_dg[sm], bnd_dg[sm], cens_r[sm], **TOBIT_PARAMS).mean()
            if pair_weight > 0 and lib["dbl"].any():
                dm = lib["dbl"].to(device, non_blocking=True)
                loss = loss + (15.0 * pair_weight) * tobit_regression_loss(pred_dg[dm], tgt_dg[dm], bnd_dg[dm], cens_r[dm], **TOBIT_PARAMS).mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())

        metrics = evaluate_model(model, data, device)
        metrics["epoch"] = ep
        metrics["train_loss"] = ep_loss / max(1, len(train_libs))
        metrics["lr"] = float(opt.param_groups[0]["lr"])
        history.append(metrics)
        if metrics["val_rho_combined_avg"] > best_rho:
            best_rho = metrics["val_rho_combined_avg"]
            best_metrics = dict(metrics)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep in (0, 4, 9, 14, epochs - 1) or metrics["val_rho_combined_avg"] == best_rho:
            print(
                f"  ep {ep:02d} | loss={metrics['train_loss']:.3f} | "
                f"val_rho={metrics['val_rho_combined_avg']:.4f} (sing={metrics['val_rho_singles_avg']:.4f}) | "
                f"rmse={metrics['val_rmse_combined_avg']:.4f} | "
                f"epi_beyond_rho={metrics['epi_beyond_rho_comb']:.4f} | "
                f"epi_cell_mag={metrics['epi_cell_mag_comb']:.4f} | "
                f"s461={metrics.get('ext_s461_rho', float('nan')):.4f} ssym={metrics.get('ext_ssym_rho', float('nan')):.4f} ptmuld={metrics.get('ext_ptmuld_rho', float('nan')):.4f}",
                flush=True,
            )

    elapsed = time.time() - t_start
    print(f"Finished {arch} (h={hidden_dim}) in {elapsed:.1f}s | BEST ep {best_metrics['epoch']}: val_rho={best_metrics['val_rho_combined_avg']:.4f}, rmse={best_metrics['val_rmse_combined_avg']:.4f}, epi_beyond_rho={best_metrics['epi_beyond_rho_comb']:.4f}, epi_cell_mag={best_metrics['epi_cell_mag_comb']:.4f}", flush=True)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        tag = f"frozen_{arch}_h{hidden_dim}_e{epochs}_s{seed}"
        torch.save({"state_dict": best_state, "config": dict(arch=arch, hidden_dim=hidden_dim, epochs=epochs, lr=lr, seed=seed, params=n_params), "best_metrics": best_metrics}, out_dir / f"{tag}_best.pt")
        (out_dir / f"{tag}_history.json").write_text(json.dumps({"best": best_metrics, "history": history}, indent=2) + "\n")

    return {"best": best_metrics, "history": history, "params": n_params}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_path", type=str, default="/home/sareeves/playground/esm-msr-devel/cache_c6_ready")
    parser.add_argument("--emb_cache", type=str, default="/home/sareeves/playground/esm-msr-devel/tmp/frozen_wt_mt_perpos_cache_c6.pt")
    parser.add_argument("--out_dir", type=str, default="/home/sareeves/playground/esm-msr-devel/distributed_train/local_runs/frozen_wt_mt_mlp")
    parser.add_argument("--archs", type=str, default="concat,dual_aa20,shared_aa20,antisym_diff")
    parser.add_argument("--hidden_dim", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.90)

    data = extract_all(args.cache_path, Path(args.emb_cache), batch_size=args.batch_size)
    out_dir = Path(args.out_dir)
    for arch in [a.strip() for a in args.archs.split(",") if a.strip()]:
        train_probe(data, arch=arch, hidden_dim=args.hidden_dim, epochs=args.epochs, lr=args.lr, seed=args.seed, out_dir=out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
