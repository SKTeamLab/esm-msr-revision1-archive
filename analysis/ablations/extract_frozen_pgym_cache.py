#!/usr/bin/env python3
"""
Sharded Frozen ESM3-small-open ProteinGym Embedding Extractor & Instant Scorer.

Designed to run as a 10-way H100 (80 GB) Slurm job array on DRAC (nibi) using
LPT cost-balanced sharding so ALL 217 ProteinGym assays (ALL 2,465,767 rows:
singles + multi-mutants) finish within the fast 3-hour `b1` bracket.

Outputs one compact bf16 .pt cache per DMS assay (~24 GB total across 217 files)
matching the exact tensor schema of extract_and_score_frozen_eval.py, plus a
`score` mode that writes pgym_runner.py-compatible per-DMS CSVs + summary.csv
for any frozen-backbone readout checkpoint in seconds.
"""
from __future__ import annotations

import argparse
import gc
import os
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parents[2]
_SRC = str(REPO_ROOT / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from esm_msr import inference, models  # noqa: E402


def atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    try:
        torch.save(obj, tmp_name)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def safe_batch_size_for_gpu(seq_len: int, vram_gb: float) -> int:
    """Length-aware bf16 batch sizing tuned for 80 GB H100 vs 32–40 GB GPUs."""
    if vram_gb >= 70.0:
        if seq_len <= 128: return 512
        if seq_len <= 256: return 256
        if seq_len <= 400: return 192
        if seq_len <= 550: return 128
        if seq_len <= 800: return 64
        if seq_len <= 1200: return 32
        if seq_len <= 1800: return 16
        if seq_len <= 2500: return 8
        return 2
    if seq_len <= 100: return 256
    if seq_len <= 200: return 128
    if seq_len <= 350: return 64
    if seq_len <= 500: return 32
    if seq_len <= 800: return 16
    if seq_len <= 1200: return 8
    if seq_len <= 2000: return 4
    return 1


def build_frozen_esm3(device: torch.device, weights_root: Optional[Path] = None) -> models.MSRModel:
    """Load frozen ESM3-small-open (plddt_mode='one', bf16) using HF cache or local weights_root."""
    saved_cwd = os.getcwd()
    try:
        if weights_root is not None and (weights_root / "data" / "weights" / "esm3_sm_open_v1.pth").is_file():
            os.environ["INFRA_PROVIDER"] = "1"
            os.chdir(weights_root)
        elif (REPO_ROOT / "data" / "weights" / "esm3_sm_open_v1.pth").is_file():
            os.environ["INFRA_PROVIDER"] = "1"
            os.chdir(REPO_ROOT)
        lora_cfg = {
            "wt_config": {"lora_rank": 1, "lora_alpha": 0, "lora_dropout": 0.0, "target_mode": "baseline",
                          "use_dora": False, "incl_structure_encoder": False, "last_n_layers": 1,
                          "incl_sequence_head": False, "unfreeze_layernorms": False},
            "mt_config": {"lora_rank": 1, "lora_alpha": 0, "lora_dropout": 0.0, "target_mode": "baseline",
                          "use_dora": False, "incl_structure_encoder": False, "last_n_layers": 1,
                          "incl_sequence_head": False, "unfreeze_layernorms": False},
        }
        model = models.MSRModel(
            lora_config=lora_cfg,
            shared_scale_init=1.0,
            shared_bias_init=0.0,
            inference_mode=True,
            plddt_mode="one",
            model_dtype=torch.bfloat16,
            adapter_mode="fused",
            disable_calibration=True,
            mlp_head=True,
            mlp_hidden_dim=512,
            mlp_raw_output=True,
            mlp_antisym_diff=True,
            freeze_backbone=True,
        ).to(device)
        model.eval()
        return model
    finally:
        os.chdir(saved_cwd)


def assign_lpt_shards(manifest: pd.DataFrame, num_shards: int) -> Dict[int, List[str]]:
    """Deterministic greedy LPT bin-packing across `num_shards` by estimated H100 compute cost."""
    items = []
    for _, r in manifest.iterrows():
        did = str(r["DMS_id"])
        L = int(r["seq_len_struct"])
        n = int(r["n_mapped"])
        cost = float(n) * (float(L) + (float(L) ** 2) / 1024.0)
        items.append((cost, did))
    items.sort(key=lambda x: (-x[0], x[1]))

    bins: Dict[int, List[str]] = {i: [] for i in range(num_shards)}
    loads = [0.0] * num_shards
    for cost, did in items:
        s_idx = int(np.argmin(loads))
        bins[s_idx].append(did)
        loads[s_idx] += cost
    return bins


def _resolve_pdb_path(pdb_val: str, pg_root: Optional[Path]) -> str:
    if os.path.isabs(pdb_val) and os.path.isfile(pdb_val):
        return pdb_val
    if pg_root is not None:
        cand = (pg_root / pdb_val).resolve()
        if cand.is_file():
            return str(cand)
        cand2 = (pg_root / "ProteinGym_AF2_structures" / Path(pdb_val).name).resolve()
        if cand2.is_file():
            return str(cand2)
    raise FileNotFoundError(f"Could not resolve PDB '{pdb_val}' under pg_root='{pg_root}'")


@torch.no_grad()
def extract_single_dms(
    model: models.MSRModel,
    did: str,
    pgym_dir: Path,
    pg_root: Optional[Path],
    out_dir: Path,
    device: torch.device,
    vram_gb: float,
    overwrite: bool = False,
    row_checkpoint_interval: int = 120_000,
) -> Path:
    out_path = out_dir / f"{did}.pt"
    if out_path.is_file() and not overwrite:
        sz_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"[PGYM-EXTRACT] SKIP {did} ({sz_mb:.1f} MB exists)", flush=True)
        return out_path

    t0 = time.time()
    df = pd.read_csv(pgym_dir / f"{did}.csv")
    pdb_path = _resolve_pdb_path(str(df["pdb_file"].iloc[0]), pg_root)
    chain = str(df["chain"].iloc[0])
    df["pdb_file"] = pdb_path

    seq_toks, coords, plddt, struct_toks, wt_seq_str = inference.preprocess_structure(
        model, pdb_path, chain, device, backbone_mutation=None, assert_wt=True, mask_struct_only=False
    )
    wt_len = len(wt_seq_str)
    vocab = model.vocab

    # Deterministic unique mutation list (skip_additive=True matches esm_msr_testing.py --protein_gym)
    seen = set()
    muts_list: List[Tuple[Tuple[str, int, str], ...]] = []
    mut_strs: List[str] = []
    for renum_str in df["mut_type_renumbered"].astype(str).tolist():
        if renum_str in seen:
            continue
        muts = []
        valid = True
        for m_str in renum_str.split(":"):
            if len(m_str) < 3:
                valid = False
                break
            w, m = m_str[0], m_str[-1]
            pos = int(m_str[1:-1])
            if pos < 1 or pos > wt_len or m not in vocab or w not in vocab:
                raise IndexError(f"{did}: invalid mutation {m_str} for L={wt_len}")
            muts.append((w, pos, m))
        if valid and muts:
            seen.add(renum_str)
            muts_list.append(tuple(muts))
            mut_strs.append(renum_str)

    n_uniq = len(muts_list)
    seq_len = int(seq_toks.shape[1])

    # 1. WT pass (once per protein!)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out_wt = model._get_esm3_outputs(seq_toks, coords, struct_toks, plddt)
        h_wt_full = out_wt.embeddings[0].detach()  # [L+2, 1536]

    uniq_pos_sorted = sorted({p for tup in muts_list for (_, p, _) in tup})
    pos_to_local = {p: idx for idx, p in enumerate(uniq_pos_sorted)}
    wt_pos_t = torch.tensor(uniq_pos_sorted, dtype=torch.long, device=device)
    wt_emb_cpu = h_wt_full[wt_pos_t].to(dtype=torch.bfloat16, device="cpu")
    del out_wt, h_wt_full

    # Build flat metadata arrays
    total_sites = sum(len(t) for t in muts_list)
    wt_idx_arr = np.empty(total_sites, dtype=np.int32)
    wt_aa_arr = np.empty(total_sites, dtype=np.int16)
    mt_aa_arr = np.empty(total_sites, dtype=np.int16)
    mut_pos_arr = np.empty(total_sites, dtype=np.int16)
    offsets_arr = np.empty(n_uniq + 1, dtype=np.int64)
    offsets_arr[0] = 0
    cur = 0
    for i, tup in enumerate(muts_list):
        for (w, p, m) in tup:
            wt_idx_arr[cur] = pos_to_local[p]
            wt_aa_arr[cur] = vocab[w]
            mt_aa_arr[cur] = vocab[m]
            mut_pos_arr[cur] = p
            cur += 1
        offsets_arr[i + 1] = cur

    # 2. MT passes with optional resumable chunk checkpoints for giant assays (> row_checkpoint_interval)
    bs = safe_batch_size_for_gpu(seq_len, vram_gb)
    use_chunks = n_uniq > row_checkpoint_interval
    chunk_dir = out_dir / f".chunks_{did}"
    if use_chunks:
        chunk_dir.mkdir(parents=True, exist_ok=True)
        chunk_ranges = [(s, min(s + row_checkpoint_interval, n_uniq)) for s in range(0, n_uniq, row_checkpoint_interval)]
    else:
        chunk_ranges = [(0, n_uniq)]

    mt_chunk_tensors: List[torch.Tensor] = []
    for c_idx, (c_start, c_end) in enumerate(chunk_ranges):
        c_file = chunk_dir / f"chunk_{c_idx:03d}.pt" if use_chunks else None
        if c_file is not None and c_file.is_file() and not overwrite:
            mt_part = torch.load(c_file, map_location="cpu", weights_only=False)
            mt_chunk_tensors.append(mt_part)
            print(f"  [{did}] loaded existing chunk {c_idx+1}/{len(chunk_ranges)} ({c_start:,}..{c_end:,})", flush=True)
            continue

        c_sites = int(offsets_arr[c_end] - offsets_arr[c_start])
        mt_part = torch.empty((c_sites, int(wt_emb_cpu.shape[-1])), dtype=torch.bfloat16)
        write_cur = 0
        pos_cur = c_start
        t_c = time.time()
        next_log = c_start + 50_000

        while pos_cur < c_end:
            end = min(pos_cur + bs, c_end)
            curr_b = end - pos_cur
            try:
                chunk_seq = seq_toks.expand(curr_b, -1).clone()
                flat_b = []
                flat_p = []
                for j_loc in range(curr_b):
                    for (_, p, m) in muts_list[pos_cur + j_loc]:
                        chunk_seq[j_loc, p] = vocab[m]
                        flat_b.append(j_loc)
                        flat_p.append(p)
                b_idx_t = torch.tensor(flat_b, dtype=torch.long, device=device)
                p_idx_t = torch.tensor(flat_p, dtype=torch.long, device=device)

                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out_mt = model._get_esm3_outputs(
                        chunk_seq,
                        coords.expand(curr_b, -1, -1, -1),
                        struct_toks.expand(curr_b, -1),
                        plddt.expand(curr_b, -1),
                    )
                    emb_sel = out_mt.embeddings[b_idx_t, p_idx_t].detach().to(dtype=torch.bfloat16, device="cpu")
                n_sel = int(emb_sel.shape[0])
                mt_part[write_cur : write_cur + n_sel] = emb_sel
                write_cur += n_sel
                pos_cur = end
                del chunk_seq, out_mt, emb_sel, b_idx_t, p_idx_t

                if pos_cur >= next_log:
                    rate = (pos_cur - c_start) / max(1e-3, time.time() - t_c)
                    print(f"  [{did}] {pos_cur:,}/{n_uniq:,} muts (L={wt_len}, bs={bs}, {rate:.0f} mut/s)", flush=True)
                    next_log += 50_000
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if bs <= 1:
                    raise
                bs = max(1, bs // 2)
                print(f"  [OOM fallback] {did} (L={wt_len}): reducing batch_size -> {bs}", flush=True)

        assert write_cur == c_sites
        if c_file is not None:
            atomic_torch_save(mt_part, c_file)
            print(f"  [{did}] saved chunk {c_idx+1}/{len(chunk_ranges)} in {time.time()-t_c:.1f}s", flush=True)
        mt_chunk_tensors.append(mt_part)

    mt_emb_cpu = torch.cat(mt_chunk_tensors, dim=0) if len(mt_chunk_tensors) > 1 else mt_chunk_tensors[0]
    del mt_chunk_tensors

    payload = {
        "dataset": f"pgym_{did}",
        "dms_id": did,
        "plddt_mode": "one",
        "dtype": "bfloat16",
        "prot_keys": [(pdb_path, did, chain, "")],
        "wt_emb": wt_emb_cpu,
        "mt_emb": mt_emb_cpu,
        "wt_idx": torch.from_numpy(wt_idx_arr),
        "wt_aa": torch.from_numpy(wt_aa_arr),
        "mt_aa": torch.from_numpy(mt_aa_arr),
        "mut_pos": torch.from_numpy(mut_pos_arr),
        "offsets": torch.from_numpy(offsets_arr),
        "mut_prot_idx": torch.zeros((n_uniq,), dtype=torch.int32),
        "mut_strs": mut_strs,
    }
    atomic_torch_save(payload, out_path)
    del payload, wt_emb_cpu, mt_emb_cpu
    gc.collect()
    torch.cuda.empty_cache()

    if use_chunks and chunk_dir.is_dir():
        for p in chunk_dir.glob("chunk_*.pt"):
            try:
                p.unlink()
            except OSError:
                pass
        try:
            chunk_dir.rmdir()
        except OSError:
            pass

    sz_mb = out_path.stat().st_size / (1024 * 1024)
    dt = time.time() - t0
    print(
        f"[PGYM-EXTRACT] DONE {did}: L={wt_len} uniq={n_uniq:,} sites={total_sites:,} "
        f"bs={bs} size={sz_mb:.1f} MB time={dt:.1f}s ({n_uniq/max(1e-3, dt):.0f} mut/s)",
        flush=True,
    )
    return out_path


def score_pgym_from_cache(
    pgym_dir: Path,
    cache_dir: Path,
    out_dir: Path,
    ckpt_path: Path,
    device: torch.device,
    dms_list: Optional[List[str]] = None,
    overwrite: bool = False,
) -> None:
    """Score all cached PGym DMS assays for one frozen-backbone checkpoint in seconds."""
    # Import FrozenHeadBundle lazily from sibling script
    sys.path.insert(0, str(SCRIPT_PATH.parent))
    from extract_and_score_frozen_eval import FrozenHeadBundle, atomic_write_csv

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(pgym_dir / "manifest.csv")
    all_dms = sorted(manifest["DMS_id"].astype(str).tolist())
    if dms_list:
        all_dms = [d for d in all_dms if d in set(dms_list)]

    bundle = FrozenHeadBundle(ckpt_path, device)
    pred_col = "combined_pred" if bundle.mlp_antisym_diff else "wt_lora_pred"
    summary_rows = []
    t0 = time.time()

    for did in all_dms:
        cpath = cache_dir / f"{did}.pt"
        if not cpath.is_file():
            print(f"[PGYM-SCORE] MISSING cache {cpath.name}, skipping.", flush=True)
            continue
        out_csv = out_dir / f"{did}.csv"
        df = pd.read_csv(pgym_dir / f"{did}.csv")
        if out_csv.is_file() and not overwrite:
            prev = pd.read_csv(out_csv)
            rho = float(spearmanr(prev[pred_col], prev["DMS_score"], nan_policy="omit")[0])
            summary_rows.append({"DMS_id": did, "n": len(prev), "spearman_combined": rho, "status": "skipped"})
            continue

        cache = torch.load(cpath, map_location="cpu", weights_only=False)
        wt_arr, mt_arr, comb_arr = bundle.score_cache_payload(cache)
        pmap = {m: (float(wt_arr[i]), float(mt_arr[i]), float(comb_arr[i])) for i, m in enumerate(cache["mut_strs"])}

        renums = df["mut_type_renumbered"].astype(str).tolist()
        wt_v, mt_v, cb_v, epi_v, mt_dddg_v = [], [], [], [], []
        for r in renums:
            w, m, c = pmap[r]
            is_multi = ":" in r
            wt_v.append(w)
            mt_v.append(m)
            cb_v.append(c)
            epi_v.append((c - w) if is_multi else 0.0)
            mt_dddg_v.append((m - w) if is_multi else 0.0)

        res = df[["code", "chain", "mut_type_renumbered"]].reset_index(drop=True).copy()
        res["wt_lora_pred"] = wt_v
        res["mt_lora_pred"] = mt_v
        res["combined_pred"] = cb_v
        res["combined_dddg_pred"] = epi_v
        res["epi_pred"] = epi_v
        res["mt_lora_dddg_pred"] = mt_dddg_v
        res["DMS_id"] = did
        res["mutant"] = df["mutant"].values
        res["DMS_score"] = df["DMS_score"].values
        atomic_write_csv(res, out_csv, index=False)

        rho = float(spearmanr(res[pred_col], res["DMS_score"], nan_policy="omit")[0])
        summary_rows.append({"DMS_id": did, "n": len(res), "spearman_combined": rho, "status": "done"})

    sum_df = pd.DataFrame(summary_rows)
    atomic_write_csv(sum_df, out_dir / "summary.csv", index=False)
    mean_rho = sum_df["spearman_combined"].mean() if len(sum_df) else float("nan")
    print(f"[PGYM-SCORE] DONE {ckpt_path} -> {out_dir} ({len(sum_df)} DMS, mean_rho={mean_rho:.4f}) in {time.time()-t0:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sharded frozen ESM3 ProteinGym extractor & scorer.")
    parser.add_argument("--mode", choices=["extract", "score", "plan"], required=True)
    parser.add_argument("--pgym_dir", type=str, required=True)
    parser.add_argument("--pdb_root", type=str, default=None, help="Directory containing ProteinGym_AF2_structures/")
    parser.add_argument("--cache_dir", type=str, required=True)
    parser.add_argument("--num_shards", type=int, default=10)
    parser.add_argument("--shard_idx", type=int, default=0)
    parser.add_argument("--dms", type=str, default=None, help="Optional explicit comma-separated DMS IDs (overrides shard).")
    parser.add_argument("--weights_root", type=str, default=None)
    parser.add_argument("--ckpt", type=str, default=None, help="Checkpoint path for --mode score")
    parser.add_argument("--out_dir", type=str, default=None, help="Output dir for --mode score")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    pgym_dir = Path(args.pgym_dir).resolve()
    manifest = pd.read_csv(pgym_dir / "manifest.csv")
    pg_root = Path(args.pdb_root).resolve() if args.pdb_root else (
        Path(str(manifest["proteingym_dir"].iloc[0])) if "proteingym_dir" in manifest.columns else None
    )
    cache_dir = Path(args.cache_dir).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "plan":
        bins = assign_lpt_shards(manifest, args.num_shards)
        cmap = {
            str(r["DMS_id"]): (int(r["n_mapped"]), int(r["seq_len_struct"]))
            for _, r in manifest.iterrows()
        }
        for s_idx, dids in bins.items():
            tot_r = sum(cmap[d][0] for d in dids)
            cost = sum(cmap[d][0] * (cmap[d][1] + cmap[d][1] ** 2 / 1024.0) for d in dids)
            est_h = cost / 4.2e4 / 3600.0  # H100 80GB estimate
            print(f"Shard {s_idx:2d}: n_dms={len(dids):3d}  rows={tot_r:7,}  est_H100={est_h:.2f}h  top={dids[:3]}")
        return

    device = torch.device(args.device)
    if args.mode == "score":
        assert args.ckpt and args.out_dir, "--ckpt and --out_dir are required for --mode score"
        dms_sel = [d.strip() for d in args.dms.split(",") if d.strip()] if args.dms else None
        score_pgym_from_cache(pgym_dir, cache_dir, Path(args.out_dir), Path(args.ckpt), device, dms_sel, args.overwrite)
        return

    # Extract mode
    if args.dms:
        todo_dms = [d.strip() for d in args.dms.split(",") if d.strip()]
    else:
        bins = assign_lpt_shards(manifest, args.num_shards)
        todo_dms = bins[args.shard_idx]

    need = [d for d in todo_dms if args.overwrite or not (cache_dir / f"{d}.pt").is_file()]
    print(f"[PGYM-EXTRACT] shard={args.shard_idx}/{args.num_shards} assigned={len(todo_dms)} pending={len(need)}", flush=True)
    if not need:
        print("[PGYM-EXTRACT] All assigned DMS caches already exist. Exiting cleanly.", flush=True)
        return

    vram_gb = (
        torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
        if device.type == "cuda"
        else 0.0
    )
    print(f"[GPU] device={device} name={torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu'} vram={vram_gb:.1f} GiB", flush=True)

    wroot = Path(args.weights_root) if args.weights_root else None
    model = build_frozen_esm3(device, weights_root=wroot)
    for idx, did in enumerate(need, 1):
        print(f"--- [{idx}/{len(need)}] {did} ---", flush=True)
        extract_single_dms(model, did, pgym_dir, pg_root, cache_dir, device, vram_gb, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
