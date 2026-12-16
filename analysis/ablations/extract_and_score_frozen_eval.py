#!/usr/bin/env python3
"""
Frozen ESM3-small-open Evaluation Embedding Extractor & Instant Multi-Seed Scorer.

Extracts unmasked frozen ESM3-small-open (plddt_mode='one', bf16) per-mutated-position
embeddings ONCE across all evaluation benchmarks:
  - External 12: s571, s783, s2648, s8754, s669, s461, ssym, q3421, k3822, k2369, PTMUL, ptmuld
  - MegaScale:   splits_oct06_capped-val, splits_oct06_capped-test
  - Domainome:   domainome
  - Rocklin:     rocklin_rdenovo
  - MGnify:      mgnify_all

Stores compact bf16 caches (~6.8 GB total) in /mnt/g/esm_msr_frozen_eval_cache/
(symlinked at /home/sareeves/playground/esm-msr-devel/frozen_esm3_eval_cache), then scores
any frozen-backbone readout checkpoint (e.g. FINAL_p0_frozen_antisym s1..s3, or future
MLP / linear / concat / 20-way probes) across all datasets in seconds without re-running ESM3.

Output CSV/CSV.GZ/stats schemas match inference_scripts/esm_msr_testing.py exactly.
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import multiprocessing as mp
import os
import sys
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from scipy.stats import pearsonr, spearmanr
from tqdm import tqdm

from esm.utils.constants import esm3 as C
from esm.utils.structure.protein_chain import ProteinChain

warnings.filterwarnings("ignore")

# Ensure worktree src/ and inference_scripts/ are on sys.path ahead of any other copy
SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parents[2]
_SRC = str(REPO_ROOT / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
_INF = str(REPO_ROOT / "inference_scripts")
if _INF not in sys.path:
    sys.path.insert(0, _INF)

from esm_msr import inference, models, preprocess_megascale, utils  # noqa: E402
from esm_msr.models import CalibrationHead, MLPProbeHead, combine_predictions  # noqa: E402
from esm_msr.plddt import is_experimental_pdb  # noqa: E402

MSR_ROOT = Path("/home/sareeves/playground/esm-msr-devel")
DEFAULT_CACHE_DIR = MSR_ROOT / "frozen_esm3_eval_cache"
DATA_DIR = REPO_ROOT / "data" / "preprocessed"
LOCAL_STRUCTURES = "/home/sareeves/software/esm-msr/data/structures"
TSUBOYAMA_DIR = Path("/home/sareeves/software/esm-msr/data/tsuboyama")
DOMAINOME_TABLE = Path("/home/sareeves/software/esm-msr/data/domainome1/domainome_mapped_2026.csv")
MGNIFY_DIR = MSR_ROOT / "repo" / "data" / "mgnify"
MGNIFY_TABLE = MGNIFY_DIR / "mgnify_mapped.csv"

EXTERNAL_NAMES = [
    "s571", "s783", "s2648", "s8754", "s669", "s461",
    "ssym", "q3421", "k3822", "k2369", "ptmul", "ptmuld",
]
MEGASCALE_NAMES = ["splits_oct06_capped-val", "splits_oct06_capped-test"]
ALL_DATASETS = (
    [("PTMUL" if n == "ptmul" else n) for n in EXTERNAL_NAMES]
    + MEGASCALE_NAMES
    + ["domainome", "rocklin_rdenovo", "mgnify_all"]
)

CANONICAL_AAS = list("ACDEFGHIKLMNPQRSTVWY")


def resolve_dataset_list(spec: str) -> List[str]:
    tokens = [t.strip() for t in spec.split(",") if t.strip()]
    out: List[str] = []
    for t in tokens:
        tl = t.lower()
        if tl == "all":
            cand = ALL_DATASETS
        elif tl == "gamut":
            cand = [("PTMUL" if n == "ptmul" else n) for n in EXTERNAL_NAMES] + MEGASCALE_NAMES + ["domainome"]
        elif tl == "external":
            cand = [("PTMUL" if n == "ptmul" else n) for n in EXTERNAL_NAMES]
        elif tl == "megascale":
            cand = MEGASCALE_NAMES
        elif tl == "rocklin":
            cand = ["rocklin_rdenovo"]
        elif tl == "mgnify":
            cand = ["mgnify_all"]
        elif tl == "ptmul":
            cand = ["PTMUL"]
        else:
            cand = [t]
        for c in cand:
            if c not in ALL_DATASETS:
                raise ValueError(f"Unknown dataset '{c}'. Valid: {ALL_DATASETS}")
            if c not in out:
                out.append(c)
    return out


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


def atomic_write_csv(df: pd.DataFrame, path: Path, index: bool = True, compression: Optional[str] = None, **kw) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    try:
        df.to_csv(tmp_name, index=index, compression=compression, **kw)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def safe_batch_size_for_len(seq_len: int) -> int:
    """Conservative sequence-length batch sizing for RTX 5090 (bf16, 90% VRAM cap)."""
    if seq_len <= 100:
        return 256
    if seq_len <= 200:
        return 128
    if seq_len <= 350:
        return 64
    if seq_len <= 500:
        return 32
    if seq_len <= 800:
        return 16
    if seq_len <= 1200:
        return 8
    if seq_len <= 2000:
        return 4
    return 1


# ---------------------------------------------------------------------------
# Dataset loaders mirroring inference_scripts/esm_msr_testing.py verbatim
# ---------------------------------------------------------------------------

_MEGASCALE_CACHE: Optional[Dict[str, pd.DataFrame]] = None


def _get_megascale_splits() -> Dict[str, pd.DataFrame]:
    global _MEGASCALE_CACHE
    if _MEGASCALE_CACHE is None:
        split_file = REPO_ROOT / "data" / "splits_oct06_capped.pkl"
        ds = preprocess_megascale.MegaScaleDatasetPreprocessor(
            data_file=str(TSUBOYAMA_DIR / "Tsuboyama2023_Dataset2_Dataset3_20230416.csv"),
            af_model_folder=str(TSUBOYAMA_DIR / "AlphaFold_model_PDBs"),
        )
        ds.create_training_splits(str(split_file), -1)
        _MEGASCALE_CACHE = ds.split_dfs
    return _MEGASCALE_CACHE


def iter_dataset_groups(dataset: str):
    """Yield (group_meta, full_group_df, unique_std_df, skip_additive) matching esm_msr_testing.py.

    group_meta = dict(pdb_file=..., code=..., chain=..., backbone_mutation=..., id_prefix=...)
    """
    ext_lower = dataset.lower()
    if ext_lower in EXTERNAL_NAMES:
        df_true = pd.read_csv(DATA_DIR / f"{ext_lower}_mapped.csv")
        df_true["pdb_file"] = df_true["pdb_file"].str.replace(
            "/home/sareeves/software/esm-msr/data/structures", LOCAL_STRUCTURES, regex=False
        )
        if ext_lower in ["s669", "s461", "ssym", "q3421", "k3822", "k2369", "s571", "s783", "s2648", "s8754"]:
            df_true = df_true.reset_index()
            df_true["position_pdb"] = df_true["position"]
            df_true["position"] = df_true["seq_pos"]
            df_true["mut_type"] = df_true["wild_type"] + df_true["position"].astype(int).astype(str) + df_true["mutation"]
            df_true["id"] = df_true["code"] + df_true["chain"] + "_" + df_true["mut_type"]
            df_true = df_true.set_index("id")
            if "dTm" in df_true.columns:
                df_true["ddG"] = df_true["dTm"]
        else:
            df_true = df_true.reset_index()
            df_true = utils.sort_mutations_by_position(df_true, "mut_info_seq_pos", "mut_type")
            df_true["id"] = df_true["code"] + df_true["chain"] + "_" + df_true["mut_type"]
            df_true = df_true.set_index("id")
            df_true = utils.parse_multimutant_column(df_true, "mut_type", max_mutations=10)

        for (pdb, code, chain), data in df_true.groupby(["pdb_file", "code", "chain"]):
            unique_data = data[~data.index.duplicated(keep="first")]
            input_data = inference.standardize_input_df(unique_data, quiet=True)
            yield (
                {"pdb_file": pdb, "code": code, "chain": chain, "backbone_mutation": None, "id_prefix": f"{code}{chain}_"},
                data,
                input_data,
                True,
            )
        return

    if dataset in MEGASCALE_NAMES:
        scaffold_ = "val" if dataset.endswith("-val") else "test"
        data_scaffold = _get_megascale_splits()[scaffold_].copy()
        data_scaffold = utils.parse_multimutant_column(data_scaffold, "mut_type")
        data_scaffold["id"] = data_scaffold["code"] + "_" + data_scaffold["mut_type"]
        data_scaffold = data_scaffold.sort_values("id")

        for code in data_scaffold["code_wt"].unique():
            df_true = data_scaffold.loc[data_scaffold["code_wt"] == code].copy()
            df_true["pdb_file"] = df_true["pdb_file"].str.replace(
                "/home/sareeves/software/esm-msr/data/structures", LOCAL_STRUCTURES, regex=False
            )
            df_true["mut_structure"] = df_true["mut_structure"].fillna("-")
            for mut_structure, data in df_true.groupby("mut_structure"):
                bb = mut_structure if mut_structure != "-" else None
                data = data.set_index("id")
                data = utils.sum_individual_mutation_scores(data, "ddG_ML", new_score_column="ddG_additive_ML")
                data["dddG_ML"] = data["ddG_ML"] - data["ddG_additive_ML"]
                unique_data = data[~data.index.duplicated(keep="first")]
                input_data = inference.standardize_input_df(unique_data, backbone_mutation=bb, quiet=True)
                id_prefix = code + ("_" if bb is None else f"_{bb}_")
                pdb = input_data["pdb_file"].iloc[0]
                chain = input_data["chain"].iloc[0]
                yield (
                    {"pdb_file": pdb, "code": code, "chain": chain, "backbone_mutation": bb, "id_prefix": id_prefix},
                    data,
                    input_data,
                    False,
                )
        return

    if dataset == "domainome":
        df = pd.read_csv(DOMAINOME_TABLE)
        df["pdb_file"] = df["pdb_file"].str.replace(
            "/home/sareeves/software/esm-msr/data/structures", LOCAL_STRUCTURES, regex=False
        )
        df["code"] = df["domain_ID"].apply(lambda x: x.replace("/", "_"))
        df["ddG_ML"] = df["scaled_fitness"]
        df = df.dropna(subset=["pdb_file", "position"])
        df = df[["code", "mut_type", "uniprot_ID", "pdb_file", "ddG_ML"]]
        for prot in df["code"].unique():
            df_true = df.loc[df["code"] == prot].copy()
            df_true["id"] = df_true["code"] + "_" + df_true["mut_type"]
            df_true["chain"] = "A"
            df_true = df_true.set_index("id")
            unique_data = df_true[~df_true.index.duplicated(keep="first")]
            input_data = inference.standardize_input_df(unique_data, quiet=True)
            pdb = input_data["pdb_file"].iloc[0]
            yield (
                {"pdb_file": pdb, "code": prot, "chain": "A", "backbone_mutation": None, "id_prefix": f"{prot}_"},
                df_true,
                input_data,
                True,
            )
        return

    if dataset in ("rocklin_rdenovo", "mgnify_all"):
        src_filter = "rocklin_denovo" if dataset == "rocklin_rdenovo" else "mgnify"
        df = pd.read_csv(MGNIFY_TABLE, low_memory=False)
        df = df[df["source"].astype(str) == src_filter].copy()
        has_pdb = df["pdb_file"].notna() & (df["pdb_file"].astype(str).str.strip() != "")
        df = df[has_pdb].copy()
        if "chain" not in df.columns:
            df["chain"] = "A"
        if "backbone_mutation" not in df.columns:
            df["backbone_mutation"] = ""
        df["backbone_mutation"] = df["backbone_mutation"].fillna("").astype(str)
        df["pdb_file"] = df["pdb_file"].astype(str).apply(
            lambda p: p if os.path.isabs(p) else str((MGNIFY_DIR / p).resolve())
        )
        unique_pdbs = df["pdb_file"].unique()
        existing_pdbs = {p for p in unique_pdbs if os.path.isfile(p)}
        if len(existing_pdbs) < len(unique_pdbs):
            df = df[df["pdb_file"].isin(existing_pdbs)].copy()

        group_cols = ["code", "pdb_file", "chain", "backbone_mutation"]
        for (code, pdb, chain, bb_mut), grp in df.groupby(group_cols, sort=False, dropna=False):
            bb_arg = bb_mut if bb_mut else None
            has_pre_cols = (
                "mut_type_renumbered" in grp.columns
                and "mut_type_pdb" in grp.columns
                and grp["mut_type_renumbered"].notna().all()
                and grp["mut_type_pdb"].notna().all()
            )
            input_data = grp if has_pre_cols else inference.standardize_input_df(grp, backbone_mutation=bb_arg, quiet=True)
            yield (
                {"pdb_file": pdb, "code": code, "chain": chain, "backbone_mutation": bb_arg, "id_prefix": None},
                grp,
                input_data,
                False,
            )
        return

    raise ValueError(f"Unsupported dataset: {dataset}")


# ---------------------------------------------------------------------------
# Frozen ESM3 Embedding Extraction
# ---------------------------------------------------------------------------

def build_frozen_esm3(device: torch.device) -> models.MSRModel:
    """Load frozen ESM3-small-open with plddt_mode='one' in bf16 (no LoRAs, no MLP weights needed)."""
    os.environ["INFRA_PROVIDER"] = "1"
    saved_cwd = os.getcwd()
    try:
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


def _parse_unique_muts_for_group(
    input_data: pd.DataFrame,
    wt_seq_str: str,
    vocab: Dict[str, int],
    skip_additive: bool,
) -> List[Tuple[Tuple[str, int, str], ...]]:
    """Return deterministic list of unique mutation tuples (plus constituent singles if not skip_additive)."""
    wt_len = len(wt_seq_str)
    renum_col = input_data["mut_type_renumbered"].astype(str).tolist()
    seen = set()
    ordered: List[Tuple[Tuple[str, int, str], ...]] = []
    for renum_str in renum_col:
        muts = []
        valid = True
        for m_str in renum_str.split(":"):
            if len(m_str) < 3:
                valid = False
                break
            w, m = m_str[0], m_str[-1]
            pos = int(m_str[1:-1])
            if pos < 1 or pos > wt_len or m not in vocab or w not in vocab:
                raise IndexError(f"Invalid mutation {m_str} against seq len {wt_len}")
            muts.append((w, pos, m))
        if valid and muts:
            tup = tuple(muts)
            if tup not in seen:
                seen.add(tup)
                ordered.append(tup)
            if not skip_additive and len(tup) > 1:
                for sm in tup:
                    st = (sm,)
                    if st not in seen:
                        seen.add(st)
                        ordered.append(st)
    return ordered


@torch.no_grad()
def _extract_group_embeddings(
    model: models.MSRModel,
    meta: Dict[str, Any],
    input_data: pd.DataFrame,
    skip_additive: bool,
    device: torch.device,
) -> Dict[str, Any]:
    """Run 1 WT pass + batched MT passes for one protein group; return compact CPU bf16 arrays."""
    seq_toks, coords, plddt, struct_toks, wt_seq_str = inference.preprocess_structure(
        model,
        meta["pdb_file"],
        meta["chain"],
        device,
        meta["backbone_mutation"],
        assert_wt=True,
        mask_struct_only=False,
    )
    muts_list = _parse_unique_muts_for_group(input_data, wt_seq_str, model.vocab, skip_additive)
    if not muts_list:
        return {}

    # 1. WT forward pass (once per structure!)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out_wt = model._get_esm3_outputs(seq_toks, coords, struct_toks, plddt)
        h_wt_full = out_wt.embeddings[0].detach()  # [L+2, 1536]

    # Collect unique mutated positions in this protein
    uniq_pos_sorted = sorted({p for tup in muts_list for (_, p, _) in tup})
    pos_to_local = {p: idx for idx, p in enumerate(uniq_pos_sorted)}
    wt_pos_t = torch.tensor(uniq_pos_sorted, dtype=torch.long, device=device)
    wt_emb_cpu = h_wt_full[wt_pos_t].to(dtype=torch.bfloat16, device="cpu")  # [U, 1536]
    del out_wt, h_wt_full

    # 2. Batched MT forward passes (only extracting embeddings at each mutant's mutated positions!)
    seq_len = int(seq_toks.shape[1])
    bs = safe_batch_size_for_len(seq_len)
    n_muts_total = len(muts_list)
    total_sites = sum(len(t) for t in muts_list)
    d_model = int(wt_emb_cpu.shape[-1])

    mt_emb_cpu = torch.empty((total_sites, d_model), dtype=torch.bfloat16)
    wt_local_idx = np.empty(total_sites, dtype=np.int32)
    wt_aa_arr = np.empty(total_sites, dtype=np.int16)
    mt_aa_arr = np.empty(total_sites, dtype=np.int16)
    mut_pos_arr = np.empty(total_sites, dtype=np.int16)
    lengths = np.empty(n_muts_total, dtype=np.int32)
    mut_strs: List[str] = []

    site_cursor = 0
    for i, tup in enumerate(muts_list):
        lengths[i] = len(tup)
        mut_strs.append(":".join(f"{w}{p}{m}" for (w, p, m) in tup))
        for (w, p, m) in tup:
            wt_local_idx[site_cursor] = pos_to_local[p]
            wt_aa_arr[site_cursor] = model.vocab[w]
            mt_aa_arr[site_cursor] = model.vocab[m]
            mut_pos_arr[site_cursor] = p
            site_cursor += 1

    # Run MT chunks with OOM halving safety net
    start = 0
    write_cursor = 0
    while start < n_muts_total:
        end = min(start + bs, n_muts_total)
        chunk = muts_list[start:end]
        curr_b = len(chunk)
        try:
            chunk_seq = seq_toks.expand(curr_b, -1).clone()
            flat_b = []
            flat_p = []
            for j, tup in enumerate(chunk):
                for (_, p, m) in tup:
                    chunk_seq[j, p] = model.vocab[m]
                    flat_b.append(j)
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
            mt_emb_cpu[write_cursor : write_cursor + n_sel] = emb_sel
            write_cursor += n_sel
            start = end
            del chunk_seq, out_mt, emb_sel, b_idx_t, p_idx_t
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs <= 1:
                raise
            bs = max(1, bs // 2)
            print(f"    [OOM fallback] {meta['code']} (L={seq_len}): reducing batch_size -> {bs}", flush=True)

    assert write_cursor == total_sites
    return {
        "prot_key": (meta["pdb_file"], meta["code"], meta["chain"], meta["backbone_mutation"] or ""),
        "wt_emb": wt_emb_cpu,
        "mt_emb": mt_emb_cpu,
        "wt_local_idx": wt_local_idx,
        "wt_aa": wt_aa_arr,
        "mt_aa": mt_aa_arr,
        "mut_pos": mut_pos_arr,
        "lengths": lengths,
        "mut_strs": mut_strs,
        "skip_additive": skip_additive,
    }


def _pack_groups_to_payload(dataset: str, group_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Pack a list of per-protein extraction records into one compact tensor dictionary."""
    wt_chunks = []
    mt_chunks = []
    wt_idx_chunks = []
    wt_aa_chunks = []
    mt_aa_chunks = []
    mut_pos_chunks = []
    offsets_list = [0]
    prot_keys = []
    mut_prot_idx = []
    mut_strs_all = []

    wt_offset = 0
    site_offset = 0
    for p_idx, rec in enumerate(group_records):
        prot_keys.append(rec["prot_key"])
        wt_chunks.append(rec["wt_emb"])
        mt_chunks.append(rec["mt_emb"])
        wt_idx_chunks.append(rec["wt_local_idx"].astype(np.int32) + wt_offset)
        wt_aa_chunks.append(rec["wt_aa"])
        mt_aa_chunks.append(rec["mt_aa"])
        mut_pos_chunks.append(rec["mut_pos"])
        for ln in rec["lengths"]:
            site_offset += int(ln)
            offsets_list.append(site_offset)
        mut_prot_idx.extend([p_idx] * len(rec["mut_strs"]))
        mut_strs_all.extend(rec["mut_strs"])
        wt_offset += int(rec["wt_emb"].shape[0])

    return {
        "dataset": dataset,
        "plddt_mode": "one",
        "dtype": "bfloat16",
        "prot_keys": prot_keys,
        "wt_emb": torch.cat(wt_chunks, dim=0) if wt_chunks else torch.empty((0, 1536), dtype=torch.bfloat16),
        "mt_emb": torch.cat(mt_chunks, dim=0) if mt_chunks else torch.empty((0, 1536), dtype=torch.bfloat16),
        "wt_idx": torch.from_numpy(np.concatenate(wt_idx_chunks)) if wt_idx_chunks else torch.empty((0,), dtype=torch.int32),
        "wt_aa": torch.from_numpy(np.concatenate(wt_aa_chunks)) if wt_aa_chunks else torch.empty((0,), dtype=torch.int16),
        "mt_aa": torch.from_numpy(np.concatenate(mt_aa_chunks)) if mt_aa_chunks else torch.empty((0,), dtype=torch.int16),
        "mut_pos": torch.from_numpy(np.concatenate(mut_pos_chunks)) if mut_pos_chunks else torch.empty((0,), dtype=torch.int16),
        "offsets": torch.tensor(offsets_list, dtype=torch.int64),
        "mut_prot_idx": torch.tensor(mut_prot_idx, dtype=torch.int32),
        "mut_strs": mut_strs_all,
    }


def _parse_pdb_chunk(tasks: List[Tuple[str, str]]) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, str]]:
    """CPU worker (spawned, no CUDA): parse a chunk of single-chain PDBs in one IPC roundtrip."""
    out = []
    for pdb_path, chain in tasks:
        pc = ProteinChain.from_pdb(pdb_path, chain, is_predicted=not is_experimental_pdb(pdb_path))
        coords, plddt, res_idx = pc.to_structure_encoder_inputs()
        out.append((coords.numpy(), plddt.numpy(), res_idx.numpy(), pc.sequence))
    return out


@torch.no_grad()
def _extract_shard_batched(
    model: models.MSRModel,
    chunk_groups: List[Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame, bool]],
    parsed_pdbs: List[Tuple[np.ndarray, np.ndarray, np.ndarray, str]],
    device: torch.device,
    batch_size: int = 256,
) -> List[Dict[str, Any]]:
    """Exact-length cross-scaffold batched extraction (zero padding, 100% GPU utilization).

    Groups scaffolds with identical sequence length L so structure_encoder.encode and frozen ESM3
    both run at full batch_size (default 256) across scaffolds, then reassembles per-scaffold
    records in exact original order.
    """
    n_scaf = len(chunk_groups)
    records_out: List[Optional[Dict[str, Any]]] = [None] * n_scaf

    # Bucket scaffolds by exact WT sequence length (single-chain only; multi-chain falls back)
    by_len: Dict[int, List[int]] = {}
    fallback_indices: List[int] = []
    for i, (meta, _grp, _inp, _sa) in enumerate(chunk_groups):
        ch = meta["chain"]
        if isinstance(ch, str) and "," in ch:
            fallback_indices.append(i)
            continue
        L = len(parsed_pdbs[i][3])
        by_len.setdefault(L, []).append(i)

    for i in fallback_indices:
        meta, _grp, input_data, skip_add = chunk_groups[i]
        rec = _extract_group_embeddings(model, meta, input_data, skip_add, device)
        if rec:
            records_out[i] = rec

    vocab = model.vocab
    for L, idxs in by_len.items():
        m = len(idxs)
        # 1. Batched structure_encoder.encode across all m scaffolds of exact length L
        coords_np = np.concatenate([parsed_pdbs[i][0] for i in idxs], axis=0)  # [m, L, 37, 3]
        plddt_np = np.concatenate([parsed_pdbs[i][1] for i in idxs], axis=0)   # [m, L]
        ridx_np = np.concatenate([parsed_pdbs[i][2] for i in idxs], axis=0)    # [m, L]

        struct_tok_parts = []
        enc_bs = min(batch_size, 256)
        for st in range(0, m, enc_bs):
            en = min(st + enc_bs, m)
            c_enc = torch.from_numpy(coords_np[st:en]).to(device, dtype=torch.float32)
            r_enc = torch.from_numpy(ridx_np[st:en]).to(device)
            _, st_tok = model.structure_encoder.encode(c_enc, residue_index=r_enc)
            struct_tok_parts.append(st_tok)
            del c_enc, r_enc
        struct_toks_all = torch.cat(struct_tok_parts, dim=0)  # [m, L]
        struct_toks_all = F.pad(struct_toks_all, (1, 1), value=C.STRUCTURE_PAD_TOKEN)
        struct_toks_all[:, 0] = C.STRUCTURE_BOS_TOKEN
        struct_toks_all[:, -1] = C.STRUCTURE_EOS_TOKEN

        coords_all = F.pad(
            torch.from_numpy(coords_np).to(device, dtype=model.dtype),
            (0, 0, 0, 0, 1, 1),
            value=torch.inf,
        )  # [m, L+2, 37, 3]
        plddt_all = F.pad(
            torch.from_numpy(plddt_np).to(device, dtype=torch.float32),
            (1, 1),
            value=0.0,
        )  # [m, L+2]

        # 2. Apply any backbone_mutation, tokenize WT sequences, and gather all WT + MT tasks
        wt_seq_rows = []
        scaf_info = []
        # Unified sequence queue for this length bucket:
        # each item is (local_scaf_idx, seq_tokens_1d_list, read_positions_list, is_wt, mut_site_start)
        flat_scaf_idx: List[int] = []
        flat_seqs: List[List[int]] = []
        flat_read_pos: List[List[int]] = []
        flat_target_tag: List[Tuple[bool, int, int]] = []  # (is_wt, local_scaf_idx, site_offset_in_scaf)

        for loc_k, orig_i in enumerate(idxs):
            meta, _grp, input_data, skip_add = chunk_groups[orig_i]
            raw_seq = parsed_pdbs[orig_i][3]
            bb = meta["backbone_mutation"]
            if bb:
                c_1 = coords_all[loc_k : loc_k + 1]
                s_1 = struct_toks_all[loc_k : loc_k + 1]
                wt_seq_str, c_1, s_1 = inference._handle_mutated_backbone(
                    raw_seq, c_1, s_1, bb, assert_wt=True, mask_ctx=False, mask_struct_only=False
                )
                coords_all[loc_k : loc_k + 1] = c_1
                struct_toks_all[loc_k : loc_k + 1] = s_1
            else:
                wt_seq_str = raw_seq

            wt_toks = model.sequence_tokenizer.encode(wt_seq_str)
            muts_list = _parse_unique_muts_for_group(input_data, wt_seq_str, vocab, skip_add)
            if not muts_list:
                scaf_info.append(None)
                continue

            uniq_pos_sorted = sorted({p for tup in muts_list for (_, p, _) in tup})
            pos_to_local = {p: idx for idx, p in enumerate(uniq_pos_sorted)}
            total_sites = sum(len(t) for t in muts_list)
            wt_local_idx = np.empty(total_sites, dtype=np.int32)
            wt_aa_arr = np.empty(total_sites, dtype=np.int16)
            mt_aa_arr = np.empty(total_sites, dtype=np.int16)
            mut_pos_arr = np.empty(total_sites, dtype=np.int16)
            lengths = np.empty(len(muts_list), dtype=np.int32)
            mut_strs: List[str] = []

            # Enqueue WT pass
            flat_scaf_idx.append(loc_k)
            flat_seqs.append(wt_toks)
            flat_read_pos.append(uniq_pos_sorted)
            flat_target_tag.append((True, loc_k, 0))

            site_cursor = 0
            for j_m, tup in enumerate(muts_list):
                lengths[j_m] = len(tup)
                mut_strs.append(":".join(f"{w}{p}{mt}" for (w, p, mt) in tup))
                mt_toks = list(wt_toks)
                read_ps = []
                for (w, p, mt) in tup:
                    mt_toks[p] = vocab[mt]
                    read_ps.append(p)
                    wt_local_idx[site_cursor] = pos_to_local[p]
                    wt_aa_arr[site_cursor] = vocab[w]
                    mt_aa_arr[site_cursor] = vocab[mt]
                    mut_pos_arr[site_cursor] = p
                    site_cursor += 1
                flat_scaf_idx.append(loc_k)
                flat_seqs.append(mt_toks)
                flat_read_pos.append(read_ps)
                flat_target_tag.append((False, loc_k, site_cursor - len(tup)))

            scaf_info.append({
                "orig_i": orig_i,
                "meta": meta,
                "skip_additive": skip_add,
                "wt_emb": torch.empty((len(uniq_pos_sorted), 1536), dtype=torch.bfloat16),
                "mt_emb": torch.empty((total_sites, 1536), dtype=torch.bfloat16),
                "wt_local_idx": wt_local_idx,
                "wt_aa": wt_aa_arr,
                "mt_aa": mt_aa_arr,
                "mut_pos": mut_pos_arr,
                "lengths": lengths,
                "mut_strs": mut_strs,
            })

        # 3. Blast through frozen ESM3 at full batch_size across all WT + MT rows of length L
        n_items = len(flat_seqs)
        bs = min(batch_size, safe_batch_size_for_len(L + 2))
        start = 0
        while start < n_items:
            end = min(start + bs, n_items)
            curr_b = end - start
            try:
                s_idx_t = torch.tensor(flat_scaf_idx[start:end], dtype=torch.long, device=device)
                seq_t = torch.tensor(flat_seqs[start:end], dtype=torch.long, device=device)
                c_b = coords_all[s_idx_t]
                st_b = struct_toks_all[s_idx_t]
                p_b = plddt_all[s_idx_t]

                flat_b = []
                flat_p = []
                for j_loc in range(curr_b):
                    for p in flat_read_pos[start + j_loc]:
                        flat_b.append(j_loc)
                        flat_p.append(p)
                b_idx_t = torch.tensor(flat_b, dtype=torch.long, device=device)
                p_idx_t = torch.tensor(flat_p, dtype=torch.long, device=device)

                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out = model._get_esm3_outputs(seq_t, c_b, st_b, p_b)
                    emb_sel = out.embeddings[b_idx_t, p_idx_t].detach().to(dtype=torch.bfloat16, device="cpu")

                # Scatter extracted site embeddings back into each scaffold's preallocated buffer
                cur = 0
                for j_loc in range(curr_b):
                    is_wt, loc_k, off = flat_target_tag[start + j_loc]
                    n_p = len(flat_read_pos[start + j_loc])
                    info = scaf_info[loc_k]
                    if is_wt:
                        info["wt_emb"][0:n_p] = emb_sel[cur : cur + n_p]
                    else:
                        info["mt_emb"][off : off + n_p] = emb_sel[cur : cur + n_p]
                    cur += n_p

                del s_idx_t, seq_t, c_b, st_b, p_b, b_idx_t, p_idx_t, out, emb_sel
                start = end
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if bs <= 1:
                    raise
                bs = max(1, bs // 2)
                print(f"    [OOM fallback] bucket L={L}: reducing batch_size -> {bs}", flush=True)

        for info in scaf_info:
            if info is None:
                continue
            meta = info["meta"]
            records_out[info["orig_i"]] = {
                "prot_key": (meta["pdb_file"], meta["code"], meta["chain"], meta["backbone_mutation"] or ""),
                "wt_emb": info["wt_emb"],
                "mt_emb": info["mt_emb"],
                "wt_local_idx": info["wt_local_idx"],
                "wt_aa": info["wt_aa"],
                "mt_aa": info["mt_aa"],
                "mut_pos": info["mut_pos"],
                "lengths": info["lengths"],
                "mut_strs": info["mut_strs"],
                "skip_additive": info["skip_additive"],
            }

        del coords_all, struct_toks_all, plddt_all

    return [r for r in records_out if r is not None]


def extract_dataset(
    model: models.MSRModel,
    dataset: str,
    cache_dir: Path,
    device: torch.device,
    overwrite: bool = False,
    shard_size: int = 2000,
    num_pdb_workers: int = 6,
) -> Path:
    out_path = cache_dir / f"{dataset}.pt"
    if out_path.is_file() and not overwrite:
        sz_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"[EXTRACT] {dataset}: cache exists ({out_path.name}, {sz_mb:.1f} MB), skipping.", flush=True)
        return out_path

    t0 = time.time()
    print(f"[EXTRACT] Starting {dataset} -> {out_path}", flush=True)

    # For large scaffold datasets (mgnify_all, rocklin_rdenovo), checkpoint per-shard .pt files
    # using exact-length cross-scaffold GPU batching + overlapped parallel CPU PDB parsing.
    use_shards = dataset in ("mgnify_all", "rocklin_rdenovo")
    shard_dir = cache_dir / f".shards_{dataset}"
    if use_shards:
        shard_dir.mkdir(parents=True, exist_ok=True)
        groups = list(iter_dataset_groups(dataset))
        n_groups = len(groups)
        n_shards = (n_groups + shard_size - 1) // shard_size
        shard_files: List[Path] = [shard_dir / f"shard_{i:04d}.pt" for i in range(n_shards)]
        pending_shards = [
            i for i, sp in enumerate(shard_files) if overwrite or not sp.is_file()
        ]
        if pending_shards:
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=num_pdb_workers, mp_context=ctx) as pool:
                def _submit_shard_parse(s_idx: int):
                    s_start = s_idx * shard_size
                    chunk = groups[s_start : s_start + shard_size]
                    tasks = [(m["pdb_file"], m["chain"]) for (m, _, _, _) in chunk]
                    # Chunk into ~64 PDBs per worker future to minimize IPC overhead
                    sub_chunks = [tasks[k : k + 64] for k in range(0, len(tasks), 64)]
                    futs = [pool.submit(_parse_pdb_chunk, sc) for sc in sub_chunks]
                    return chunk, futs

                # Prefetch first pending shard
                cur_chunk, cur_futs = _submit_shard_parse(pending_shards[0])

                for pos, s_idx in enumerate(pending_shards):
                    ts = time.time()
                    # Wait for current shard's parallel PDB parse
                    parsed_pdbs = [item for f in cur_futs for item in f.result()]
                    t_io = time.time() - ts

                    # Immediately kick off NEXT shard's CPU PDB parsing while GPU runs current shard!
                    if pos + 1 < len(pending_shards):
                        cur_chunk_next, cur_futs_next = _submit_shard_parse(pending_shards[pos + 1])
                    else:
                        cur_chunk_next, cur_futs_next = None, None

                    t_gpu0 = time.time()
                    recs = _extract_shard_batched(model, cur_chunk, parsed_pdbs, device, batch_size=256)
                    payload_s = _pack_groups_to_payload(f"{dataset}_shard{s_idx}", recs)
                    atomic_torch_save(payload_s, shard_files[s_idx])
                    t_gpu = time.time() - t_gpu0
                    print(
                        f"  [{dataset}] shard {s_idx}/{n_shards - 1} ({len(recs)} scaffolds, "
                        f"{len(payload_s['mut_strs']):,} uniq muts) saved in {time.time() - ts:.1f}s "
                        f"(pdb_wait={t_io:.1f}s, gpu+save={t_gpu:.1f}s)",
                        flush=True,
                    )
                    del recs, payload_s, parsed_pdbs
                    cur_chunk, cur_futs = cur_chunk_next, cur_futs_next
            torch.cuda.empty_cache()

        # Merge shards into final dataset .pt
        print(f"  [{dataset}] merging {len(shard_files)} shards -> {out_path.name} ...", flush=True)
        wt_chunks, mt_chunks, wt_idx_chunks = [], [], []
        wt_aa_chunks, mt_aa_chunks, mut_pos_chunks = [], [], []
        offsets_parts = [torch.tensor([0], dtype=torch.int64)]
        prot_keys_all: List[Any] = []
        mut_prot_idx_chunks = []
        mut_strs_all: List[str] = []
        wt_off, site_off, prot_off = 0, 0, 0
        for sp in shard_files:
            sd = torch.load(sp, map_location="cpu", weights_only=False)
            prot_keys_all.extend(sd["prot_keys"])
            wt_chunks.append(sd["wt_emb"])
            mt_chunks.append(sd["mt_emb"])
            wt_idx_chunks.append(sd["wt_idx"] + wt_off)
            wt_aa_chunks.append(sd["wt_aa"])
            mt_aa_chunks.append(sd["mt_aa"])
            mut_pos_chunks.append(sd["mut_pos"])
            offsets_parts.append(sd["offsets"][1:] + site_off)
            mut_prot_idx_chunks.append(sd["mut_prot_idx"] + prot_off)
            mut_strs_all.extend(sd["mut_strs"])
            wt_off += int(sd["wt_emb"].shape[0])
            site_off += int(sd["mt_emb"].shape[0])
            prot_off += len(sd["prot_keys"])
            del sd

        merged = {
            "dataset": dataset,
            "plddt_mode": "one",
            "dtype": "bfloat16",
            "prot_keys": prot_keys_all,
            "wt_emb": torch.cat(wt_chunks, dim=0),
            "mt_emb": torch.cat(mt_chunks, dim=0),
            "wt_idx": torch.cat(wt_idx_chunks, dim=0),
            "wt_aa": torch.cat(wt_aa_chunks, dim=0),
            "mt_aa": torch.cat(mt_aa_chunks, dim=0),
            "mut_pos": torch.cat(mut_pos_chunks, dim=0),
            "offsets": torch.cat(offsets_parts, dim=0),
            "mut_prot_idx": torch.cat(mut_prot_idx_chunks, dim=0),
            "mut_strs": mut_strs_all,
        }
        atomic_torch_save(merged, out_path)
        del merged, wt_chunks, mt_chunks
        gc.collect()
        # Remove temporary shards once merged atomically
        for sp in shard_files:
            try:
                sp.unlink()
            except OSError:
                pass
        try:
            shard_dir.rmdir()
        except OSError:
            pass
    else:
        recs = []
        groups = list(iter_dataset_groups(dataset))
        for meta, _grp, input_data, skip_add in tqdm(groups, desc=f"Extract {dataset}", leave=False):
            rec = _extract_group_embeddings(model, meta, input_data, skip_add, device)
            if rec:
                recs.append(rec)
            # Clear allocator between variable-length proteins (especially external PDBs up to >1000aa)
            if len(groups) <= 600:
                torch.cuda.empty_cache()
        payload = _pack_groups_to_payload(dataset, recs)
        atomic_torch_save(payload, out_path)
        del payload, recs
        gc.collect()
        torch.cuda.empty_cache()

    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[EXTRACT] DONE {dataset}: {out_path.name} ({sz_mb:.1f} MB) in {time.time() - t0:.1f}s", flush=True)
    return out_path


# ---------------------------------------------------------------------------
# Instant Multi-Seed Scoring from Cached Frozen Embeddings
# ---------------------------------------------------------------------------

class FrozenHeadBundle:
    """Lightweight (~2 MB) readout bundle loaded directly from checkpoint + hparams.yaml (no ESM3 needed)."""

    def __init__(self, ckpt_path: Path, device: torch.device):
        self.ckpt_path = ckpt_path
        hparams_path = ckpt_path.parent / "hparams.yaml"
        if not hparams_path.is_file():
            raise FileNotFoundError(f"hparams.yaml not found next to {ckpt_path}")
        with open(hparams_path, "r") as f:
            self.hparams = yaml.safe_load(f)

        self.mlp_antisym_diff = bool(self.hparams.get("mlp_antisym_diff", False))
        self.mlp_head = bool(self.hparams.get("mlp_head", False)) or self.mlp_antisym_diff
        self.mlp_hidden_dim = int(self.hparams.get("mlp_hidden_dim", 512))
        self.mlp_raw_output = bool(self.hparams.get("mlp_raw_output", False)) or self.mlp_antisym_diff
        self.disable_calibration = bool(self.hparams.get("disable_calibration", False))
        self.freeze_backbone = bool(self.hparams.get("freeze_backbone", False))
        self.fused_antisymmetric = bool(self.hparams.get("fused_antisymmetric", False))
        self.epistasis_weight = float(self.hparams.get("epistasis_weight", 0.5))
        self.per_mutation_bias = bool(self.hparams.get("per_mutation_bias", True))
        self.adapter_mode = "fused" if (bool(self.hparams.get("shared_adapter", False)) or self.freeze_backbone) else self.hparams.get("adapter_mode", "dual")

        if not self.freeze_backbone:
            raise ValueError(f"Checkpoint {ckpt_path} has freeze_backbone=False; cannot score from frozen ESM3 cache.")

        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ck.get("state_dict", ck)
        # Strip leading 'model.' prefix if present
        clean_sd = {(k[6:] if k.startswith("model.") else k): v for k, v in sd.items()}

        d_model = int(clean_sd["mlp_head_fused.net.0.weight"].shape[0])
        out_dim = int(clean_sd["mlp_head_fused.net.4.weight"].shape[0])
        self.head = MLPProbeHead(d_model=d_model, output_dim=out_dim, hidden_dim=self.mlp_hidden_dim)
        head_sd = {k[len("mlp_head_fused."):]: v for k, v in clean_sd.items() if k.startswith("mlp_head_fused.")}
        self.head.load_state_dict(head_sd, strict=True)
        self.head.to(device).eval()

        self.cal_head: Optional[CalibrationHead] = None
        if not self.disable_calibration:
            cal_sd = {k[len("calibration_head_fused."):]: v for k, v in clean_sd.items() if k.startswith("calibration_head_fused.")}
            if cal_sd:
                self.cal_head = CalibrationHead(
                    init_scale=1.0,
                    init_bias=0.0 if "bias" in cal_sd else None,
                    requires_grad=False,
                    per_mutation=self.per_mutation_bias,
                )
                self.cal_head.load_state_dict(cal_sd, strict=True)
                self.cal_head.to(device).eval()

        self.device = device

    @torch.no_grad()
    def score_cache_payload(self, cache: Dict[str, Any], mt_autocast_bf16: bool = False, chunk_size: int = 131072) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (wt_pred, mt_pred, combined_pred) numpy float64 arrays aligned to cache['mut_strs']."""
        wt_emb = cache["wt_emb"]  # [N_wt, 1536] bf16 CPU
        mt_emb = cache["mt_emb"]  # [N_sites, 1536] bf16 CPU
        wt_idx = cache["wt_idx"].long()  # [N_sites]
        offsets = cache["offsets"].long()  # [N_muts + 1]
        n_muts = int(offsets.numel()) - 1
        n_sites = int(mt_emb.shape[0])

        # Build segment IDs [N_sites] mapping each site -> mutant index [0..n_muts-1]
        counts = offsets[1:] - offsets[:-1]
        seg_ids = torch.repeat_interleave(torch.arange(n_muts, dtype=torch.long), counts)

        if self.mlp_antisym_diff:
            # 1. Score unique WT positions
            g_wt_parts = []
            for st in range(0, wt_emb.shape[0], chunk_size):
                x = wt_emb[st : st + chunk_size].to(self.device)
                g_wt_parts.append(self.head(x).squeeze(-1).float().cpu())
            g_wt = torch.cat(g_wt_parts, dim=0)  # [N_wt]

            # 2. Score all MT mutated sites
            g_mt_parts = []
            for st in range(0, n_sites, chunk_size):
                x = mt_emb[st : st + chunk_size].to(self.device)
                if mt_autocast_bf16 and self.device.type == "cuda":
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        out = self.head(x).squeeze(-1).float()
                else:
                    out = self.head(x).squeeze(-1).float()
                g_mt_parts.append(out.cpu())
            g_mt = torch.cat(g_mt_parts, dim=0)  # [N_sites]

            # Per-site signed potentials: WT = -g(h_WT), MT = +g(h_MT) (exact match to models.py:1085-1088)
            site_wt = -g_wt[wt_idx]
            site_mt = g_mt

            wt_raw = torch.zeros(n_muts, dtype=torch.float32)
            mt_raw = torch.zeros(n_muts, dtype=torch.float32)
            wt_raw.scatter_add_(0, seg_ids, site_wt)
            mt_raw.scatter_add_(0, seg_ids, site_mt)

            if self.cal_head is not None and not self.disable_calibration:
                n_mut_dev = counts.to(self.device)
                wt_cal = self.cal_head(wt_raw.to(self.device), n_mut_dev).cpu()
                mt_cal = self.cal_head(mt_raw.to(self.device), n_mut_dev).cpu()
            else:
                wt_cal, mt_cal = wt_raw, mt_raw

            comb = mt_cal + wt_cal
            return wt_cal.numpy().astype(np.float64), mt_cal.numpy().astype(np.float64), comb.numpy().astype(np.float64)

        # Standard 64-dim MLP head (LLR readout: out[mt_aa] - out[wt_aa])
        wt_aa = cache["wt_aa"].long()
        mt_aa = cache["mt_aa"].long()

        # Score unique WT embeddings -> gather per site
        wt_logits_parts = []
        for st in range(0, wt_emb.shape[0], chunk_size):
            x = wt_emb[st : st + chunk_size].to(self.device)
            wt_logits_parts.append(self.head(x).float().cpu())
        wt_logits = torch.cat(wt_logits_parts, dim=0)
        site_wt = wt_logits[wt_idx, mt_aa] - wt_logits[wt_idx, wt_aa]

        wt_raw = torch.zeros(n_muts, dtype=torch.float32)
        wt_raw.scatter_add_(0, seg_ids, site_wt)
        # Note: in models.py:772, freeze_backbone without mlp_antisym_diff sets mt_out = wt_out
        if self.cal_head is not None and not self.disable_calibration:
            n_mut_dev = counts.to(self.device)
            wt_cal = self.cal_head(wt_raw.to(self.device), n_mut_dev).cpu()
        else:
            wt_cal = wt_raw
        mt_cal = wt_cal.clone()
        comb = combine_predictions(wt_cal, mt_cal, epistasis_weight=self.epistasis_weight)
        return wt_cal.numpy().astype(np.float64), mt_cal.numpy().astype(np.float64), comb.numpy().astype(np.float64)


def _mgnify_corr_row(sub: pd.DataFrame, true_col: str, pred_col: str, regime: str, subset_name: str) -> dict:
    if true_col not in sub.columns or pred_col not in sub.columns:
        return {}
    valid = sub[[true_col, pred_col]].dropna()
    n = len(valid)
    if n < 2 or valid[true_col].nunique() < 2 or valid[pred_col].nunique() < 2:
        rho, pr = float("nan"), float("nan")
    else:
        rho = float(spearmanr(valid[pred_col], valid[true_col])[0])
        pr = float(pearsonr(valid[pred_col], valid[true_col])[0])
    if n > 0:
        err = valid[pred_col].to_numpy(dtype=float) - valid[true_col].to_numpy(dtype=float)
        rmse = float(np.sqrt(np.mean(err ** 2)))
        mae = float(np.mean(np.abs(err)))
    else:
        rmse, mae = float("nan"), float("nan")
    return {
        "regime": regime,
        "subset": subset_name,
        "true_col": true_col,
        "pred_col": pred_col,
        "n": int(n),
        "spearman_r": rho,
        "pearson_r": pr,
        "rmse": rmse,
        "mae": mae,
    }


def _build_pred_df_for_group(
    meta: Dict[str, Any],
    input_data: pd.DataFrame,
    preds_map: Dict[str, Tuple[float, float, float]],
    skip_additive: bool,
) -> pd.DataFrame:
    """Reproduce inference.py lines 467-516 verbatim for one protein group."""
    renum_col = input_data["mut_type_renumbered"].astype(str).tolist()
    pdb_col = input_data["mut_type_pdb"].astype(str).tolist()
    rows = []
    for renum_str, pdb_str in zip(renum_col, pdb_col):
        parts = renum_str.split(":")
        wt_tot, mt_tot, comb_tot = preds_map[renum_str]
        d = {
            "pdb_file": meta["pdb_file"],
            "code": meta["code"],
            "chain": meta["chain"],
            "mut_type_renumbered": renum_str,
            "mut_type_pdb": pdb_str,
        }
        if skip_additive or len(parts) == 1:
            epi_tot = (comb_tot - wt_tot) if len(parts) > 1 else 0.0
            mt_dddg = (mt_tot - wt_tot) if len(parts) > 1 else 0.0
            d.update({
                "wt_lora_pred": wt_tot,
                "mt_lora_pred": mt_tot,
                "combined_pred": comb_tot,
                "combined_dddg_pred": epi_tot,
                "epi_pred": epi_tot,
                "mt_lora_dddg_pred": mt_dddg,
            })
        else:
            wt_add = sum(preds_map[p][0] for p in parts)
            mt_add = sum(preds_map[p][1] for p in parts)
            comb_add = sum(preds_map[p][2] for p in parts)
            epi_tot = comb_tot - wt_tot
            mt_dddg = mt_tot - wt_tot
            d.update({
                "wt_lora_pred_additive": wt_add,
                "wt_lora_dddg_pred": wt_tot - wt_add,
                "wt_lora_pred": wt_tot,
                "mt_lora_pred_additive": mt_add,
                "mt_lora_dddg_pred": mt_dddg,
                "mt_lora_pred": mt_tot,
                "combined_pred_additive": comb_add,
                "combined_dddg_pred": comb_tot - comb_add,
                "combined_pred": comb_tot,
                "epi_pred": epi_tot,
            })
        rows.append(d)
    out = pd.DataFrame(rows)
    out = out.dropna(how="all", axis=1)
    return out


def _write_mgnify_outputs(res_df: pd.DataFrame, out_dir: Path, table_path: Path, n_scaffolds: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_out_gz = out_dir / "predictions.csv.gz"
    atomic_write_csv(res_df, pred_out_gz, index=False, compression="gzip")

    if "n_mut" not in res_df.columns:
        res_df["n_mut"] = res_df["mut_type_renumbered"].astype(str).str.count(":") + 1
    if "has_all_singles" not in res_df.columns:
        res_df["has_all_singles"] = res_df["dddG_ML"].notna() if "dddG_ML" in res_df.columns else False

    if "cens" in res_df.columns:
        in_range_mask = res_df["cens"].isin([0, "0", "default"])
    elif "in_range_1_5" in res_df.columns:
        in_range_mask = res_df["in_range_1_5"].astype(bool)
    else:
        in_range_mask = pd.Series(True, index=res_df.index)

    pred_cols = ["wt_lora_pred", "mt_lora_pred", "combined_pred"]
    subsets = {
        "all": pd.Series(True, index=res_df.index),
        "singles": res_df["n_mut"] == 1,
        "doubles": res_df["n_mut"] == 2,
        "higher_order": res_df["n_mut"] >= 3,
        "all_multis": res_df["n_mut"] >= 2,
        "multis_with_singles": (res_df["n_mut"] >= 2) & res_df["has_all_singles"].astype(bool),
        "multis_without_singles": (res_df["n_mut"] >= 2) & ~res_df["has_all_singles"].astype(bool),
    }

    stats_rows = []
    for regime_name, rmask in [("in_range_1_5", in_range_mask), ("all_rows", pd.Series(True, index=res_df.index))]:
        for sub_name, smask in subsets.items():
            sub = res_df.loc[rmask & smask]
            if sub.empty:
                continue
            for pcol in pred_cols:
                row = _mgnify_corr_row(sub, "ddG_ML", pcol, regime_name, sub_name)
                if row:
                    stats_rows.append(row)
        if "dddG_ML" in res_df.columns and res_df["dddG_ML"].notna().any():
            epi_sub = res_df.loc[rmask & (res_df["n_mut"] >= 2) & res_df["dddG_ML"].notna()]
            if not epi_sub.empty:
                for ep_col in ["wt_lora_dddg_pred", "mt_lora_dddg_pred", "combined_dddg_pred"]:
                    row = _mgnify_corr_row(epi_sub, "dddG_ML", ep_col, regime_name, "epistasis_dddG")
                    if row:
                        stats_rows.append(row)

    for sp_col in ("mgnify_split", "wt_split"):
        if sp_col in res_df.columns:
            for sp_val, grp_sp in res_df.loc[in_range_mask].groupby(sp_col, dropna=False):
                for pcol in pred_cols:
                    row = _mgnify_corr_row(grp_sp, "ddG_ML", pcol, f"in_range_{sp_col}", str(sp_val))
                    if row:
                        stats_rows.append(row)

    per_scaf_rhos = {}
    in_df = res_df.loc[in_range_mask]
    vc = in_df["code"].value_counts()
    ge10_codes = vc[vc >= 10].index
    in_ge10 = in_df[in_df["code"].isin(ge10_codes)]
    for pcol in pred_cols:
        rhos = []
        for _c, g_c in in_ge10.groupby("code"):
            v = g_c[["ddG_ML", pcol]].dropna()
            if len(v) >= 10 and v["ddG_ML"].nunique() >= 2 and v[pcol].nunique() >= 2:
                rhos.append(float(spearmanr(v[pcol], v["ddG_ML"])[0]))
        per_scaf_rhos[pcol] = {
            "n_scaffolds_ge10": len(rhos),
            "mean_spearman": float(np.mean(rhos)) if rhos else float("nan"),
            "median_spearman": float(np.median(rhos)) if rhos else float("nan"),
        }

    stats_df = pd.DataFrame(stats_rows)
    stats_csv = out_dir / "stats.csv"
    atomic_write_csv(stats_df, stats_csv, index=False, float_format="%.6f")

    summary = {
        "table_path": str(table_path),
        "n_scaffolds": int(n_scaffolds),
        "n_rows": int(len(res_df)),
        "n_in_range": int(in_range_mask.sum()),
        "n_mut_counts": {str(k): int(v) for k, v in res_df["n_mut"].value_counts().sort_index().items()},
        "per_scaffold_ge10_in_range": per_scaf_rhos,
        "stats_csv": str(stats_csv),
        "predictions_csv_gz": str(pred_out_gz),
    }
    tmp_json = out_dir / ".summary.json.tmp"
    tmp_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    tmp_json.replace(out_dir / "summary.json")


def score_dataset_for_checkpoints(
    dataset: str,
    cache_dir: Path,
    targets: List[Tuple[str, int, Path]],
    device: torch.device,
    mt_autocast_bf16: bool = False,
    overwrite: bool = False,
    verify_only: bool = False,
) -> None:
    """Load dataset cache ONCE and score all requested (family, seed, ckpt_path) targets."""
    cache_path = cache_dir / f"{dataset}.pt"
    if not cache_path.is_file():
        raise FileNotFoundError(f"Missing cache file: {cache_path}. Run extract mode first.")

    # Filter out already-written targets unless overwrite or verify_only
    pending = []
    for fam, seed, ckpt_path in targets:
        if verify_only:
            pending.append((fam, seed, ckpt_path))
            continue
        if dataset in ("rocklin_rdenovo", "mgnify_all"):
            sub = "rdenovo" if dataset == "rocklin_rdenovo" else "all"
            out_file = MSR_ROOT / "final_mgnify" / fam / f"s{seed}" / sub / "predictions.csv.gz"
            stats_file = MSR_ROOT / "final_mgnify" / fam / f"s{seed}" / sub / "stats.csv"
            if out_file.is_file() and stats_file.is_file() and not overwrite:
                print(f"[SCORE] {dataset} {fam}/s{seed}: already exists, skipping.", flush=True)
                continue
        else:
            out_file = (
                MSR_ROOT / "final_bench" / "predictions" / dataset / "final_checkpoints"
                / fam / f"s{seed}" / "best.ckpt_sigma1.0_unmasked_predictions.csv"
            )
            if out_file.is_file() and not overwrite:
                print(f"[SCORE] {dataset} {fam}/s{seed}: already exists, skipping.", flush=True)
                continue
        pending.append((fam, seed, ckpt_path))

    if not pending:
        return

    t0 = time.time()
    print(f"[SCORE] Loading cache {cache_path.name} for {len(pending)} checkpoint(s)...", flush=True)
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    prot_keys = cache["prot_keys"]
    mut_prot_idx = cache["mut_prot_idx"].numpy()
    mut_strs = cache["mut_strs"]

    prot_key_to_pidx = {pk: i for i, pk in enumerate(prot_keys)}

    if dataset in ("rocklin_rdenovo", "mgnify_all"):
        # Fast vectorized path (avoids 180K pandas groupby/concat calls on mgnify_all!)
        src_filter = "rocklin_denovo" if dataset == "rocklin_rdenovo" else "mgnify"
        base_df = pd.read_csv(MGNIFY_TABLE, low_memory=False)
        base_df = base_df[base_df["source"].astype(str) == src_filter].copy()
        has_pdb = base_df["pdb_file"].notna() & (base_df["pdb_file"].astype(str).str.strip() != "")
        base_df = base_df[has_pdb].copy()
        if "chain" not in base_df.columns:
            base_df["chain"] = "A"
        if "backbone_mutation" not in base_df.columns:
            base_df["backbone_mutation"] = ""
        base_df["backbone_mutation"] = base_df["backbone_mutation"].fillna("").astype(str)
        base_df["pdb_file"] = base_df["pdb_file"].astype(str).apply(
            lambda p: p if os.path.isabs(p) else str((MGNIFY_DIR / p).resolve())
        )
        uniq_pdbs = base_df["pdb_file"].unique()
        exist_pdbs = {p for p in uniq_pdbs if os.path.isfile(p)}
        if len(exist_pdbs) < len(uniq_pdbs):
            base_df = base_df[base_df["pdb_file"].isin(exist_pdbs)].copy()
        base_df = base_df.reset_index(drop=True)

        # Precompute row -> prot_idx and mut_type_renumbered lists once for all checkpoints
        n_rows = len(base_df)
        row_pidx = [
            prot_key_to_pidx[(p, c, ch, bb)]
            for p, c, ch, bb in zip(
                base_df["pdb_file"].tolist(),
                base_df["code"].tolist(),
                base_df["chain"].tolist(),
                base_df["backbone_mutation"].tolist(),
            )
        ]
        row_muts = base_df["mut_type_renumbered"].astype(str).tolist()
        n_scaffolds = len(prot_keys)
        u_pidx_list = mut_prot_idx.tolist()

        for fam, seed, ckpt_path in pending:
            ts = time.time()
            bundle = FrozenHeadBundle(ckpt_path, device)
            wt_arr, mt_arr, comb_arr = bundle.score_cache_payload(cache, mt_autocast_bf16=mt_autocast_bf16)

            # Build flat (p_idx, mut_str) -> (wt, mt, comb) dict once
            lookup = {
                (p_i, ms): (float(wt_arr[u]), float(mt_arr[u]), float(comb_arr[u]))
                for u, (p_i, ms) in enumerate(zip(u_pidx_list, mut_strs))
            }

            wt_v = np.empty(n_rows, dtype=np.float64)
            mt_v = np.empty(n_rows, dtype=np.float64)
            cb_v = np.empty(n_rows, dtype=np.float64)
            cb_dddg_v = np.empty(n_rows, dtype=np.float64)
            epi_v = np.empty(n_rows, dtype=np.float64)
            mt_dddg_v = np.empty(n_rows, dtype=np.float64)
            wt_add_v = np.full(n_rows, np.nan, dtype=np.float64)
            wt_dddg_v = np.full(n_rows, np.nan, dtype=np.float64)
            mt_add_v = np.full(n_rows, np.nan, dtype=np.float64)
            cb_add_v = np.full(n_rows, np.nan, dtype=np.float64)

            for r_i in range(n_rows):
                p_i = row_pidx[r_i]
                ms = row_muts[r_i]
                w_tot, m_tot, c_tot = lookup[(p_i, ms)]
                wt_v[r_i] = w_tot
                mt_v[r_i] = m_tot
                cb_v[r_i] = c_tot
                if ":" in ms:
                    parts = ms.split(":")
                    w_a = m_a = c_a = 0.0
                    for sp in parts:
                        sw, sm, sc = lookup[(p_i, sp)]
                        w_a += sw
                        m_a += sm
                        c_a += sc
                    wt_add_v[r_i] = w_a
                    wt_dddg_v[r_i] = w_tot - w_a
                    mt_add_v[r_i] = m_a
                    mt_dddg_v[r_i] = m_tot - w_tot
                    cb_add_v[r_i] = c_a
                    cb_dddg_v[r_i] = c_tot - c_a
                    epi_v[r_i] = c_tot - w_tot
                else:
                    cb_dddg_v[r_i] = 0.0
                    epi_v[r_i] = 0.0
                    mt_dddg_v[r_i] = 0.0

            res_df = base_df.copy()
            res_df["wt_lora_pred"] = wt_v
            res_df["mt_lora_pred"] = mt_v
            res_df["combined_pred"] = cb_v
            res_df["combined_dddg_pred"] = cb_dddg_v
            res_df["epi_pred"] = epi_v
            res_df["mt_lora_dddg_pred"] = mt_dddg_v
            res_df["wt_lora_pred_additive"] = wt_add_v
            res_df["wt_lora_dddg_pred"] = wt_dddg_v
            res_df["mt_lora_pred_additive"] = mt_add_v
            res_df["combined_pred_additive"] = cb_add_v

            sub = "rdenovo" if dataset == "rocklin_rdenovo" else "all"
            out_dir = MSR_ROOT / "final_mgnify" / fam / f"s{seed}" / sub
            _write_mgnify_outputs(res_df, out_dir, MGNIFY_TABLE, n_scaffolds=n_scaffolds)
            print(f"[SCORE] Wrote {dataset} {fam}/s{seed} ({len(res_df):,} rows) -> {out_dir} in {time.time() - ts:.1f}s", flush=True)
            del bundle, res_df, lookup
        del cache, base_df
        gc.collect()
        print(f"[SCORE] Finished {dataset} in {time.time() - t0:.1f}s", flush=True)
        return

    # Pre-materialize dataset groups once for all seeds (External 12 / MegaScale / Domainome)
    groups = list(iter_dataset_groups(dataset))

    # Pre-index per-protein slice bounds inside cache arrays
    pidx_to_mut_indices: Dict[int, List[int]] = {}
    for u_idx, p_idx in enumerate(mut_prot_idx):
        pidx_to_mut_indices.setdefault(int(p_idx), []).append(u_idx)

    for fam, seed, ckpt_path in pending:
        ts = time.time()
        bundle = FrozenHeadBundle(ckpt_path, device)
        wt_arr, mt_arr, comb_arr = bundle.score_cache_payload(cache, mt_autocast_bf16=mt_autocast_bf16)

        res_parts = []
        for meta, full_grp, input_data, skip_add in groups:
            pk = (meta["pdb_file"], meta["code"], meta["chain"], meta["backbone_mutation"] or "")
            p_idx = prot_key_to_pidx[pk]
            preds_map = {
                mut_strs[u]: (float(wt_arr[u]), float(mt_arr[u]), float(comb_arr[u]))
                for u in pidx_to_mut_indices[p_idx]
            }
            pred_df = _build_pred_df_for_group(meta, input_data, preds_map, skip_add)

            if dataset in ("rocklin_rdenovo", "mgnify_all"):
                assert len(pred_df) == len(full_grp), f"Length mismatch on {meta['code']}"
                extra_cols = [c for c in pred_df.columns if c not in full_grp.columns]
                merged = pd.concat([full_grp.reset_index(drop=True), pred_df[extra_cols].reset_index(drop=True)], axis=1)
                res_parts.append(merged)
            else:
                pred_df["id"] = meta["id_prefix"] + pred_df["mut_type_renumbered"]
                pred_df = pred_df.set_index("id")
                overlap_cols = list(set(full_grp.columns).intersection(set(pred_df.columns)))
                res_partial = full_grp.join(pred_df.drop(overlap_cols, axis=1))
                res_parts.append(res_partial)

        res_df = pd.concat(res_parts, axis=0, ignore_index=(dataset in ("rocklin_rdenovo", "mgnify_all")))

        if verify_only:
            ref_path = (
                MSR_ROOT / "final_bench" / "predictions" / dataset / "final_checkpoints"
                / fam / f"s{seed}" / "best.ckpt_sigma1.0_unmasked_predictions.csv"
            )
            ref_df = pd.read_csv(ref_path, index_col=0)
            assert len(res_df) == len(ref_df), f"Row count mismatch {len(res_df)} vs {len(ref_df)}"
            for col in ("wt_lora_pred", "mt_lora_pred", "combined_pred", "combined_dddg_pred"):
                if col in ref_df.columns and col in res_df.columns:
                    a = res_df[col].to_numpy(dtype=float)
                    b = ref_df[col].to_numpy(dtype=float)
                    mask = np.isfinite(a) & np.isfinite(b)
                    diff = np.abs(a[mask] - b[mask])
                    rho_diff = abs(spearmanr(a[mask], b[mask])[0] - 1.0) if mask.sum() > 2 else 0.0
                    print(
                        f"  [VERIFY] {dataset} {fam}/s{seed} {col}: "
                        f"max|diff|={diff.max():.6f}, mean|diff|={diff.mean():.6f}, 1-rho={rho_diff:.2e} "
                        f"(n={mask.sum():,})",
                        flush=True,
                    )
        elif dataset in ("rocklin_rdenovo", "mgnify_all"):
            sub = "rdenovo" if dataset == "rocklin_rdenovo" else "all"
            out_dir = MSR_ROOT / "final_mgnify" / fam / f"s{seed}" / sub
            _write_mgnify_outputs(res_df, out_dir, MGNIFY_TABLE, n_scaffolds=len(groups))
            print(f"[SCORE] Wrote {dataset} {fam}/s{seed} ({len(res_df):,} rows) -> {out_dir} in {time.time() - ts:.1f}s", flush=True)
        else:
            out_path = (
                MSR_ROOT / "final_bench" / "predictions" / dataset / "final_checkpoints"
                / fam / f"s{seed}" / "best.ckpt_sigma1.0_unmasked_predictions.csv"
            )
            atomic_write_csv(res_df, out_path, index=True)
            print(f"[SCORE] Wrote {dataset} {fam}/s{seed} ({len(res_df):,} rows) -> {out_path} in {time.time() - ts:.1f}s", flush=True)

        del bundle, res_df, res_parts
    del cache
    gc.collect()
    print(f"[SCORE] Finished {dataset} in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frozen ESM3 eval embeddings & score frozen-backbone checkpoints.")
    parser.add_argument("--mode", choices=["extract", "score", "both"], required=True)
    parser.add_argument("--datasets", type=str, default="all", help="Comma-separated datasets or aliases: all, gamut, external, megascale, domainome, rocklin, mgnify")
    parser.add_argument("--cache_dir", type=str, default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--family", type=str, default="FINAL_p0_frozen_antisym")
    parser.add_argument("--seeds", type=str, default="1,2,3")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verify_only", action="store_true", help="Compare scored predictions against existing final_bench CSVs without writing.")
    parser.add_argument("--mt_autocast_bf16", action="store_true", help="Match esm_msr_testing.py's accidental bf16 linear autocast on MT readout (for exact 0-diff verification).")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--vram_fraction", type=float, default=0.90)
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(float(args.vram_fraction), device=device)
        print(f"[GPU] Enforced per-process CUDA memory cap: {args.vram_fraction * 100:.0f}% on {device}", flush=True)

    datasets = resolve_dataset_list(args.datasets)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"[PLAN] mode={args.mode} datasets={datasets} cache_dir={cache_dir}", flush=True)

    if args.mode in ("extract", "both"):
        # Only load ESM3 if at least one requested dataset needs extraction
        need_extract = [ds for ds in datasets if args.overwrite or not (cache_dir / f"{ds}.pt").is_file()]
        if need_extract:
            model = build_frozen_esm3(device)
            for ds in need_extract:
                extract_dataset(model, ds, cache_dir, device, overwrite=args.overwrite)
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        else:
            print("[EXTRACT] All requested dataset caches already exist!", flush=True)

    if args.mode in ("score", "both"):
        families = [f.strip() for f in args.family.split(",") if f.strip()]
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        targets = []
        for fam in families:
            for s in seeds:
                ckpt = MSR_ROOT / "final_checkpoints" / fam / f"s{s}" / "best.ckpt"
                if not ckpt.is_file():
                    raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
                targets.append((fam, s, ckpt))
        for ds in datasets:
            score_dataset_for_checkpoints(
                dataset=ds,
                cache_dir=cache_dir,
                targets=targets,
                device=device,
                mt_autocast_bf16=args.mt_autocast_bf16,
                overwrite=args.overwrite,
                verify_only=args.verify_only,
            )


if __name__ == "__main__":
    main()
