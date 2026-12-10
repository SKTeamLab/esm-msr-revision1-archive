#!/usr/bin/env python3
"""Three-Objective Pareto Frontier (2D Slices): External Thermostability x Held-out Domainome x ProteinGym Functional-3.

Evaluates all 8 clean canonical models with full 3-benchmark coverage (strictly excluding all
thermostability-leaked models: GeoDDG-3D, ESM3ΔG, ESMtherm, IFUM, DDGemb, DDMut, and Rosetta which
is not evaluated on Domainome) and all C(8, 2) = 28 clean 2-way linear ensembles (1 - w) * A + w * B:

  1. External Thermostability: pooled & deduplicated Spearman's ρ across the 8 main-text datasets
     (Ssym, S461, K2369, S783, S2648, Q3421, S8754, PTMUL; n = 9,410 unique mutations, 403 clusters).
  2. Held-out Domainome: mean per-domain Spearman's ρ across 436 unseen domains (n = 451,569
     uncensored singles; cellular protein abundance).
  3. ProteinGym Functional-3: 3-category macro-average Spearman's ρ across 121 unseen functional
     assays (107 unique (UniProt_ID, Selection Type) units: Activity [38], Binding [13], Organismal
     fitness [70]; Stability and Expression excluded).

Outputs a clean 3-panel (1 x 3) supplementary figure (`_pareto_3obj_thermo_dom_func3.{png,pdf}`):
  a. External Thermostability vs. ProteinGym Functional-3
  b. External Thermostability vs. Held-out Domainome
  c. Held-out Domainome vs. ProteinGym Functional-3

Usage:
    # Draft (B = 100, fast; ~2 seconds using cached per-unit tensors):
    PYTHONPATH=src:analysis:analysis/scripts:. python analysis/scripts/pareto_3obj_thermo_dom_func3.py --fast

    # Pre-publication (B = 1,000):
    PYTHONPATH=src:analysis:analysis/scripts:. python analysis/scripts/pareto_3obj_thermo_dom_func3.py --B 1000

    # Re-render from cached bundle:
    PYTHONPATH=src:analysis:analysis/scripts:. python analysis/scripts/pareto_3obj_thermo_dom_func3.py --plot-only
"""
from __future__ import annotations

import argparse
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from msr_analysis import models as M
from msr_analysis import style
from msr_analysis.boot import ci
from msr_analysis.data import load_frame
from msr_analysis.paths import PGYM_REF_CSV, PUBLIC, RETRAINED, atomic_pickle_dump, atomic_to_csv, atomic_write_text, results_dir
from msr_analysis.proteingym import pgym_reference

from pairwise_ensemble_heatmap import (
    EXT8,
    MIN_N,
    _DOM_STATE,
    _dom_pair_worker,
    _extract_model_seeds,
)
from pareto_thermo_vs_nonstab_pgym import (
    CLEAN9_MODELS,
    DISPLAY_NAME,
    ESM3_INDIGO,
    MODALITY_MARKER,
    _eval_pair_weights,
    _fast_spearman_ry,
    _load_pgym_valsd_preds,
    _pareto_mask,
    _prep_y_ranks,
    _staircase_coords,
    compute_clean_thermostability,
    fit_all_val_zmatch,
)
from _pareto_view_companions import (
    draw_wt_combined_pair,
    load_wt_vs_combined_companions,
    wt_combined_legend_handles,
)

# 8 clean models with full coverage across External Thermostability, Held-out Domainome, and ProteinGym
CLEAN8_MODELS = [
    'ProSST',
    'ProteinMPNN',
    'ESM3-small-open',
    'ESM-MSR σ=0.5',
    'ESM-MSR',
    'MutateEverything',
    'ThermoMPNN',
    'SPURS',
]
FUNC3_CATS = ('Activity', 'Binding', 'OrganismalFitness')


def _model_color(key: str) -> str:
    if key in ESM3_INDIGO:
        return ESM3_INDIGO[key]
    return M.BY_NAME[key].color


def _pareto_nd_mask(pts: np.ndarray) -> np.ndarray:
    """Boolean mask of non-dominated points maximizing all columns of `pts` (N, D)."""
    n = len(pts)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if np.all(pts[j] >= pts[i]) and np.any(pts[j] > pts[i]):
                keep[i] = False
                break
    return keep


def _find_cache(rel_candidates: list[Path]) -> Path | None:
    for p in rel_candidates:
        if p.exists():
            return p
    return None


# --------------------------------------------------------------------------------------------------
# Fast loaders & joint bootstraps for all 3 objectives
# --------------------------------------------------------------------------------------------------
def compute_thermo_clean8(B: int, seed: int, workers: int) -> dict:
    """Load cached Val-SD thermostability bundle if matching B, otherwise compute directly."""
    cand = _find_cache([
        results_dir('99_misc/pareto_thermo_nonstab', create=False) / f'pareto_thermo_vs_nonstab_bundle_valsd_B{B}.pkl',
    ])
    if cand is not None:
        with open(cand, 'rb') as fh:
            b = pickle.load(fh)
        th = b['thermo']
        if all(m in th['models'] for m in CLEAN8_MODELS) and int(th['B']) == int(B):
            idx = [th['models'].index(m) for m in CLEAN8_MODELS]
            print(f'  Loaded cached Val-SD External Thermostability (B={B}) from {cand}')
            return dict(
                models=list(CLEAN8_MODELS),
                pt=th['pt'][np.ix_(idx, idx)],
                lo=th['lo'][np.ix_(idx, idx)],
                hi=th['hi'][np.ix_(idx, idx)],
                boot_mat=th['boot_mat'][:, idx, :][:, :, idx],
                n_variants=int(th['n_variants']),
                n_clusters=int(th['n_clusters']),
                B=int(B),
            )

    fr_val = load_frame('tsuboyama_capped_val', heldout=True)
    cal_all = fit_all_val_zmatch(fr_val, CLEAN9_MODELS, singles_only=False)
    th = compute_clean_thermostability(cal_all, B=B, seed=seed, workers=workers)
    idx = [th['models'].index(m) for m in CLEAN8_MODELS]
    return dict(
        models=list(CLEAN8_MODELS),
        pt=th['pt'][np.ix_(idx, idx)],
        lo=th['lo'][np.ix_(idx, idx)],
        hi=th['hi'][np.ix_(idx, idx)],
        boot_mat=th['boot_mat'][:, idx, :][:, :, idx],
        n_variants=int(th['n_variants']),
        n_clusters=int(th['n_clusters']),
        B=int(B),
    )


def compute_domainome_clean8(B: int, seed: int, workers: int) -> dict:
    """Compute Held-out Domainome (436 domains; Val-SD all models) + [domain x seed] bootstrap CIs."""
    n = len(CLEAN8_MODELS)
    cache_pkl = results_dir('99_misc/pareto_thermo_nonstab', create=True) / 'per_unit_domainome_valsd.pkl'
    per_unit = None
    n_seeds = None
    nd = None

    if cache_pkl.exists():
        with open(cache_pkl, 'rb') as fh:
            c = pickle.load(fh)
        if c.get('scaling') == 'val_sd_all' and c.get('models') == list(CLEAN8_MODELS):
            per_unit = c['per_unit']
            n_seeds = c['n_seeds']
            nd = int(c['nd'])
            print(f'  Loaded cached Val-SD Domainome per-domain tensors ({nd} domains) from {cache_pkl}')

    if per_unit is None:
        print(f'  Computing Val-SD Domainome per-domain tensors (436 domains, workers={workers})...')
        fr_val = load_frame('tsuboyama_capped_val', heldout=True)
        cal_s = fit_all_val_zmatch(fr_val, CLEAN8_MODELS, singles_only=True)
        fr_dom = load_frame('domainome', heldout=True)
        sp = fr_dom.spine
        use = sp['use'].to_numpy() & np.isfinite(sp['y'].to_numpy(dtype=np.float64))
        y_u = sp['y'].to_numpy(dtype=np.float64)[use]
        grps_u = sp['group'].astype(str).to_numpy()[use]
        df_idx = pd.DataFrame({'g': grps_u, 'i': np.arange(len(grps_u))})
        grp_slices = [sub['i'].to_numpy() for _, sub in df_idx.groupby('g', sort=False) if len(sub) >= MIN_N]
        nd = len(grp_slices)

        preds_u = []
        n_seeds = []
        for m in CLEAN8_MODELS:
            arr = _extract_model_seeds(fr_dom, m, singles_only=True, tobit_msr=False)[:, use]
            a, b = cal_s[m]
            preds_u.append(a * arr + b)
            n_seeds.append(int(arr.shape[0]))

        _DOM_STATE['preds_u'] = preds_u
        _DOM_STATE['y_u'] = y_u
        _DOM_STATE['grp_slices'] = grp_slices
        pairs = [(i, j) for i in range(n) for j in range(i, n)]
        per_unit = {}
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for i, j, out in ex.map(_dom_pair_worker, pairs):
                    per_unit[(i, j)] = out
        else:
            for pair in pairs:
                i, j, out = _dom_pair_worker(pair)
                per_unit[(i, j)] = out

        atomic_pickle_dump({
            'scaling': 'val_sd_all',
            'models': list(CLEAN8_MODELS),
            'n_seeds': n_seeds,
            'nd': nd,
            'per_unit': per_unit,
        }, cache_pkl)
        print(f'  Saved Val-SD Domainome per-domain cache: {cache_pkl}')

    pt = np.full((n, n), np.nan, dtype=np.float64)
    for (i, j), arr in per_unit.items():
        val = float(np.nanmean(np.nanmean(arr, axis=0)))
        pt[i, j] = pt[j, i] = val

    rng = np.random.default_rng(seed)
    dom_w = rng.multinomial(nd, np.full(nd, 1.0 / nd), size=B).astype(np.float64)  # (B, nd)
    seed_w = {
        m_i: (
            rng.multinomial(ns, np.full(ns, 1.0 / ns), size=B).astype(np.float64) / float(ns)
            if ns > 1 else np.ones((B, 1), dtype=np.float64)
        )
        for m_i, ns in enumerate(n_seeds)
    }

    boot_mat = np.full((B, n, n), np.nan, dtype=np.float64)
    for (i, j), arr in per_unit.items():
        if i == j:
            valid = np.isfinite(arr).astype(np.float64)
            a0 = np.where(np.isfinite(arr), arr, 0.0)
            with np.errstate(invalid='ignore', divide='ignore'):
                um = (dom_w @ a0) / (dom_w @ valid)  # (B, ns_i)
            fin = np.isfinite(um)
            w_eff = np.where(fin, seed_w[i], 0.0)
            draws = np.sum(np.where(fin, um, 0.0) * w_eff, axis=1) / np.sum(w_eff, axis=1)
        else:
            ns_i, ns_j = arr.shape[1], arr.shape[2]
            flat = arr.reshape(nd, ns_i * ns_j)
            valid = np.isfinite(flat).astype(np.float64)
            f0 = np.where(np.isfinite(flat), flat, 0.0)
            with np.errstate(invalid='ignore', divide='ignore'):
                um = ((dom_w @ f0) / (dom_w @ valid)).reshape(B, ns_i, ns_j)
            sw_ij = seed_w[i][:, :, None] * seed_w[j][:, None, :]
            fin = np.isfinite(um)
            w_eff = np.where(fin, sw_ij, 0.0)
            draws = np.sum(np.where(fin, um, 0.0) * w_eff, axis=(1, 2)) / np.sum(w_eff, axis=(1, 2))
        boot_mat[:, i, j] = boot_mat[:, j, i] = draws

    lo = np.full((n, n), np.nan, dtype=np.float64)
    hi = np.full((n, n), np.nan, dtype=np.float64)
    for i in range(n):
        lo[i, i], hi[i, i] = ci(boot_mat[:, i, i])
        for j in range(i + 1, n):
            l_ij, h_ij = ci(boot_mat[:, i, j])
            lo[i, j] = lo[j, i] = l_ij
            hi[i, j] = hi[j, i] = h_ij

    return dict(
        models=list(CLEAN8_MODELS),
        pt=pt, lo=lo, hi=hi, boot_mat=boot_mat,
        n_domains=nd, n_variants=451569, B=int(B),
    )


def compute_func3_clean8(B: int, seed: int) -> dict:
    """Compute ProteinGym Functional-3 (Activity, Binding, OrganismalFitness; 121 assays) + bootstrap."""
    n = len(CLEAN8_MODELS)
    ref176 = pgym_reference(heldout=True, drop_large=False, include_fallback_small=True)
    dms_ids = list(ref176.index)
    cats = ref176['category'].astype(str)
    unips = ref176['uniprot'].astype(str)

    cand = _find_cache([
        results_dir('99_misc/pareto_thermo_nonstab', create=False) / 'per_unit_proteingym_valsd_prosst_wt.pkl',
        results_dir('99_misc/pareto_thermo_nonstab', create=False) / 'per_unit_proteingym_valsd.pkl',
    ])
    if cand is None:
        raise FileNotFoundError('Could not locate per_unit_proteingym_valsd[_prosst_wt].pkl cache (run pareto_thermo_vs_nonstab_pgym.py first).')

    with open(cand, 'rb') as fh:
        c = pickle.load(fh)
    assert c.get('dms_ids') == dms_ids
    src_m = c['models']
    src_idx = [src_m.index(m) for m in CLEAN8_MODELS]
    n_seeds = [int(c['n_seeds'][k]) for k in src_idx]
    per_assay = {}
    for i in range(n):
        si = src_idx[i]
        per_assay[(i, i)] = c['per_assay'][(si, si)]
        for j in range(i + 1, n):
            sj = src_idx[j]
            if si < sj:
                per_assay[(i, j)] = c['per_assay'][(si, sj)]
            else:
                per_assay[(i, j)] = np.swapaxes(c['per_assay'][(sj, si)], 1, 2)
    print(f'  Loaded cached ProteinGym per-assay tensors from {cand}')

    cat_units: dict[str, list[np.ndarray]] = {}
    total_assays = 0
    total_units = 0
    for c_nm in FUNC3_CATS:
        mask_c = np.flatnonzero((cats == c_nm).to_numpy())
        total_assays += int(len(mask_c))
        u_df = pd.DataFrame({'u': unips.iloc[mask_c].to_numpy(), 'idx': mask_c})
        u_lists = [sub['idx'].to_numpy() for _, sub in u_df.groupby('u', sort=False)]
        cat_units[c_nm] = u_lists
        total_units += len(u_lists)

    cat_arr: dict[str, dict[tuple[int, int], np.ndarray]] = {c_nm: {} for c_nm in FUNC3_CATS}
    for (i, j), arr in per_assay.items():
        for c_nm, u_lists in cat_units.items():
            cat_arr[c_nm][(i, j)] = np.stack([np.nanmean(arr[idxs], axis=0) for idxs in u_lists], axis=0)

    pt = np.full((n, n), np.nan, dtype=np.float64)
    for (i, j) in per_assay:
        val = float(np.mean([float(np.nanmean(np.nanmean(cat_arr[c_nm][(i, j)], axis=0))) for c_nm in FUNC3_CATS]))
        pt[i, j] = pt[j, i] = val

    rng = np.random.default_rng(seed)
    cat_w = {
        c_nm: rng.multinomial(len(u_lists), np.full(len(u_lists), 1.0 / len(u_lists)), size=B).astype(np.float64)
        for c_nm, u_lists in cat_units.items()
    }
    seed_w = {
        m_i: (
            rng.multinomial(ns, np.full(ns, 1.0 / ns), size=B).astype(np.float64) / float(ns)
            if ns > 1 else np.ones((B, 1), dtype=np.float64)
        )
        for m_i, ns in enumerate(n_seeds)
    }

    boot_mat = np.full((B, n, n), np.nan, dtype=np.float64)
    for (i, j) in per_assay:
        cat_draws = []
        for c_nm in FUNC3_CATS:
            u_arr = cat_arr[c_nm][(i, j)]
            w_c = cat_w[c_nm]
            n_u = u_arr.shape[0]
            if i == j:
                valid = np.isfinite(u_arr).astype(np.float64)
                u0 = np.where(np.isfinite(u_arr), u_arr, 0.0)
                with np.errstate(invalid='ignore', divide='ignore'):
                    um = (w_c @ u0) / (w_c @ valid)
                fin = np.isfinite(um)
                w_eff = np.where(fin, seed_w[i], 0.0)
                cat_draws.append(np.sum(np.where(fin, um, 0.0) * w_eff, axis=1) / np.sum(w_eff, axis=1))
            else:
                ns_i, ns_j = u_arr.shape[1], u_arr.shape[2]
                flat = u_arr.reshape(n_u, ns_i * ns_j)
                valid = np.isfinite(flat).astype(np.float64)
                f0 = np.where(np.isfinite(flat), flat, 0.0)
                with np.errstate(invalid='ignore', divide='ignore'):
                    um = ((w_c @ f0) / (w_c @ valid)).reshape(B, ns_i, ns_j)
                sw_ij = seed_w[i][:, :, None] * seed_w[j][:, None, :]
                fin = np.isfinite(um)
                w_eff = np.where(fin, sw_ij, 0.0)
                cat_draws.append(np.sum(np.where(fin, um, 0.0) * w_eff, axis=(1, 2)) / np.sum(w_eff, axis=(1, 2)))
        draws = np.mean(np.stack(cat_draws, axis=0), axis=0)
        boot_mat[:, i, j] = boot_mat[:, j, i] = draws

    lo = np.full((n, n), np.nan, dtype=np.float64)
    hi = np.full((n, n), np.nan, dtype=np.float64)
    for i in range(n):
        lo[i, i], hi[i, i] = ci(boot_mat[:, i, i])
        for j in range(i + 1, n):
            l_ij, h_ij = ci(boot_mat[:, i, j])
            lo[i, j] = lo[j, i] = l_ij
            hi[i, j] = hi[j, i] = h_ij

    return dict(
        models=list(CLEAN8_MODELS),
        pt=pt, lo=lo, hi=hi, boot_mat=boot_mat,
        n_assays=total_assays, n_units=total_units, B=int(B),
    )


# --------------------------------------------------------------------------------------------------
# Continuous 2-Way Linear Interpolation Curves Across All 28 Clean Pairs on All 3 Objectives
# --------------------------------------------------------------------------------------------------
_CONT3_STATE: dict = {}


def _cont3_cache_path() -> Path:
    return results_dir('99_misc/pareto_thermo_nonstab', create=True) / 'continuous_3obj_2way_curves_valsd.pkl'


def _cont3_dom_pair_worker(pair_ij: tuple[int, int]) -> tuple[tuple[int, int], np.ndarray]:
    i, j = pair_ij
    ws = _CONT3_STATE['pair_weights'][(i, j)]
    preds_u = _CONT3_STATE['dom_preds']
    y_u = _CONT3_STATE['dom_y']
    grp_slices = _CONT3_STATE['dom_slices']
    grp_ry = _CONT3_STATE['dom_grp_ry']
    Ai, Aj = preds_u[i], preds_u[j]
    nd = len(grp_slices)
    mat = np.empty((nd, len(ws)), dtype=np.float64)
    for g_idx, sl in enumerate(grp_slices):
        ry, rn, all_fin = grp_ry[g_idx]
        mat[g_idx] = _eval_pair_weights(Ai[:, sl], Aj[:, sl], ry, rn, y_u[sl], all_fin, ws, min_n=MIN_N)
    return (i, j), np.nanmean(mat, axis=0)


def _cont3_pg_small_worker(dms: str) -> tuple[str, dict[tuple[int, int], np.ndarray]]:
    models = _CONT3_STATE['models']
    pair_weights = _CONT3_STATE['pair_weights']
    y, preds_list = _load_pgym_valsd_preds(
        dms, models, _CONT3_STATE['cal_s'], _CONT3_STATE['cal_a'], {}, {},
    )
    ry, rn, all_y_fin = _prep_y_ranks(y)
    n = len(models)
    s_rho = [
        float(np.nanmean([_fast_spearman_ry(preds_list[i][s], ry, rn, y, all_y_fin, 3) for s in range(preds_list[i].shape[0])]))
        for i in range(n)
    ]
    res: dict[tuple[int, int], np.ndarray] = {}
    for (i, j), ws in pair_weights.items():
        res[(i, j)] = _eval_pair_weights(
            preds_list[i], preds_list[j], ry, rn, y, all_y_fin, ws, min_n=3, s_rho_i=s_rho[i], s_rho_j=s_rho[j],
        )
    return dms, res


def _cont3_pg_large_worker(pair_ij: tuple[int, int]) -> tuple[tuple[int, int], np.ndarray]:
    i, j = pair_ij
    ws = _CONT3_STATE['pair_weights'][(i, j)]
    s_rho = _CONT3_STATE['large_s_rho']
    arr = _eval_pair_weights(
        _CONT3_STATE['large_preds'][i], _CONT3_STATE['large_preds'][j],
        _CONT3_STATE['large_ry'], _CONT3_STATE['large_rn'],
        _CONT3_STATE['large_y'], _CONT3_STATE['large_all_fin'],
        ws, min_n=3, s_rho_i=s_rho[i], s_rho_j=s_rho[j],
    )
    return (i, j), arr


def compute_continuous_3obj_curves(*, workers: int = 12, refresh: bool = False) -> dict:
    """Compute (or load cached) continuous linear interpolation curves (1 - w) * A + w * B
    across all C(8, 2) = 28 clean pairs on External Thermostability, Held-out Domainome,
    and ProteinGym Functional-3.
    """
    cache_pkl = _cont3_cache_path()
    models = list(CLEAN8_MODELS)
    if cache_pkl.exists() and not refresh:
        with open(cache_pkl, 'rb') as fh:
            c = pickle.load(fh)
        if c.get('models') == models and c.get('version') == 1:
            return c

    print('  Computing continuous 2-way 3-objective curves across all 28 clean pairs...', flush=True)
    fr_val = load_frame('tsuboyama_capped_val', heldout=True)
    cal_s = fit_all_val_zmatch(fr_val, models, singles_only=True)
    cal_a = fit_all_val_zmatch(fr_val, models, singles_only=False)

    n = len(models)
    coarse_w = np.round(np.linspace(0.0, 1.0, 21), 4)
    fine_w = np.round(np.linspace(0.0, 1.0, 51), 4)
    fine_pairs = {
        ('ProSST', 'ESM-MSR σ=0.5'),
        ('ProSST', 'ESM-MSR'),
        ('ProSST', 'MutateEverything'),
        ('ProSST', 'ProteinMPNN'),
        ('ProteinMPNN', 'ESM-MSR σ=0.5'),
        ('ProteinMPNN', 'ESM-MSR'),
        ('ESM3-small-open', 'ESM-MSR'),
        ('ESM3-small-open', 'ESM-MSR σ=0.5'),
        ('ESM3-small-open', 'MutateEverything'),
        ('ESM-MSR σ=0.5', 'MutateEverything'),
        ('ESM-MSR', 'MutateEverything'),
    }
    pair_weights: dict[tuple[int, int], np.ndarray] = {}
    for i in range(n):
        for j in range(i + 1, n):
            is_fine = ((models[i], models[j]) in fine_pairs) or ((models[j], models[i]) in fine_pairs)
            pair_weights[(i, j)] = fine_w if is_fine else coarse_w
    all_pairs = list(pair_weights.keys())

    # 1. External Thermostability (8 clean sets pooled & deduplicated)
    frames = {ds: load_frame(ds, heldout=True) for ds in EXT8}
    n_seeds = [int(frames['s461'].preds[M.BY_NAME[m].single].shape[0]) for m in models]
    meta_parts = []
    seed_parts = {(m, s): [] for m, ns in zip(models, n_seeds) for s in range(ns)}
    for ds in EXT8:
        fr = frames[ds]
        sp = fr.spine
        use = sp['use'].to_numpy() & np.isfinite(sp['y'].to_numpy(dtype=np.float64))
        meta_parts.append(pd.DataFrame({'id': sp['id'].astype(str).to_numpy()[use], 'y': sp['y'].to_numpy(dtype=np.float64)[use]}))
        for m, ns in zip(models, n_seeds):
            arr = _extract_model_seeds(fr, m, singles_only=(ds not in ('ptmul', 'm1261')), tobit_msr=False)[:, use]
            a, b = cal_a[m]
            arr = a * arr + b
            for s in range(ns):
                seed_parts[(m, s)].append(arr[s])
    meta_df = pd.concat(meta_parts, ignore_index=True)
    for (m, s), lst in seed_parts.items():
        meta_df[f'__{m}__s{s}'] = np.concatenate(lst)
    agg = {'y': ('y', 'mean')}
    for m, ns in zip(models, n_seeds):
        for s in range(ns):
            c = f'__{m}__s{s}'
            agg[c] = (c, 'mean')
    dedup = meta_df.groupby('id', sort=False).agg(**agg).reset_index()
    y_th = dedup['y'].to_numpy(dtype=np.float64)
    ry_th, rn_th, fin_th = _prep_y_ranks(y_th)
    th_preds = [
        np.vstack([dedup[f'__{m}__s{s}'].to_numpy(dtype=np.float64) for s in range(ns)])
        for m, ns in zip(models, n_seeds)
    ]
    th_s_rho = [
        float(np.nanmean([_fast_spearman_ry(th_preds[i][s], ry_th, rn_th, y_th, fin_th, 5) for s in range(th_preds[i].shape[0])]))
        for i in range(n)
    ]
    th_curves = {
        (i, j): _eval_pair_weights(
            th_preds[i], th_preds[j], ry_th, rn_th, y_th, fin_th, pair_weights[(i, j)], min_n=5, s_rho_i=th_s_rho[i], s_rho_j=th_s_rho[j],
        )
        for (i, j) in all_pairs
    }
    print('    [1/3] External Thermostability curves done.', flush=True)

    # 2. Held-out Domainome (436 domains)
    fr_dom = load_frame('domainome', heldout=True)
    sp = fr_dom.spine
    use = sp['use'].to_numpy() & np.isfinite(sp['y'].to_numpy(dtype=np.float64))
    y_u = sp['y'].to_numpy(dtype=np.float64)[use]
    grps_u = sp['group'].astype(str).to_numpy()[use]
    df_idx = pd.DataFrame({'g': grps_u, 'i': np.arange(len(grps_u))})
    grp_slices = [sub['i'].to_numpy() for _, sub in df_idx.groupby('g', sort=False) if len(sub) >= MIN_N]
    grp_ry = [_prep_y_ranks(y_u[sl]) for sl in grp_slices]
    dom_preds = []
    for m in models:
        arr = _extract_model_seeds(fr_dom, m, singles_only=True, tobit_msr=False)[:, use]
        a, b = cal_s[m]
        dom_preds.append(a * arr + b)

    _CONT3_STATE['pair_weights'] = pair_weights
    _CONT3_STATE['dom_preds'] = dom_preds
    _CONT3_STATE['dom_y'] = y_u
    _CONT3_STATE['dom_slices'] = grp_slices
    _CONT3_STATE['dom_grp_ry'] = grp_ry
    dom_curves: dict[tuple[int, int], np.ndarray] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for pair_ij, arr in ex.map(_cont3_dom_pair_worker, all_pairs):
            dom_curves[pair_ij] = arr
    print('    [2/3] Held-out Domainome curves done.', flush=True)

    # 3. ProteinGym Functional-3 (121 assays: Activity, Binding, OrganismalFitness)
    ref176 = pgym_reference(heldout=True, drop_large=False, include_fallback_small=True)
    ref_f3 = ref176[ref176['category'].isin(FUNC3_CATS)]
    dms_ids = list(ref_f3.index)
    cats = ref_f3['category'].astype(str)
    unips = ref_f3['uniprot'].astype(str)

    small_dms, large_dms = [], []
    for dms in dms_ids:
        fp = RETRAINED / 'thermompnn/predictions/single_additive/seed1/proteingym' / f'{dms}.csv'
        if fp.stat().st_size > 2_000_000:
            large_dms.append(dms)
        else:
            small_dms.append(dms)

    _CONT3_STATE['models'] = models
    _CONT3_STATE['cal_s'] = cal_s
    _CONT3_STATE['cal_a'] = cal_a

    assay_res: dict[str, dict[tuple[int, int], np.ndarray]] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for dms, res in ex.map(_cont3_pg_small_worker, small_dms):
            assay_res[dms] = res

    for dms in large_dms:
        y, preds_list = _load_pgym_valsd_preds(dms, models, cal_s, cal_a, {}, {})
        ry, rn, all_y_fin = _prep_y_ranks(y)
        s_rho = [
            float(np.nanmean([_fast_spearman_ry(preds_list[i][s], ry, rn, y, all_y_fin, 3) for s in range(preds_list[i].shape[0])]))
            for i in range(n)
        ]
        _CONT3_STATE['large_y'] = y
        _CONT3_STATE['large_ry'] = ry
        _CONT3_STATE['large_rn'] = rn
        _CONT3_STATE['large_all_fin'] = all_y_fin
        _CONT3_STATE['large_preds'] = preds_list
        _CONT3_STATE['large_s_rho'] = s_rho
        res_lg: dict[tuple[int, int], np.ndarray] = {}
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for pair_ij, arr in ex.map(_cont3_pg_large_worker, all_pairs):
                res_lg[pair_ij] = arr
        assay_res[dms] = res_lg

    f3_curves: dict[tuple[int, int], np.ndarray] = {}
    for pair_ij in all_pairs:
        arr = np.stack([assay_res[d][pair_ij] for d in dms_ids], axis=0)
        cat_means = []
        for c_nm in FUNC3_CATS:
            mask = np.flatnonzero((cats == c_nm).to_numpy())
            u_df = pd.DataFrame({'u': unips.iloc[mask].to_numpy(), 'idx': mask})
            u_means = [np.nanmean(arr[sub['idx'].to_numpy()], axis=0) for _, sub in u_df.groupby('u', sort=False)]
            cat_means.append(np.nanmean(np.stack(u_means, axis=0), axis=0))
        f3_curves[pair_ij] = np.mean(np.stack(cat_means, axis=0), axis=0)
    print('    [3/3] ProteinGym Functional-3 curves done.', flush=True)

    curves: dict[str, dict] = {}
    pts_t, pts_d, pts_f, meta = [], [], [], []
    for (i, j) in all_pairs:
        pkey = f'{models[i]}__{models[j]}'
        ws = pair_weights[(i, j)]
        tx, dy, fz = th_curves[(i, j)], dom_curves[(i, j)], f3_curves[(i, j)]
        curves[pkey] = dict(
            model_a=models[i], model_b=models[j],
            weights=ws, thermo=tx, dom=dy, func3=fz,
            is_pareto_tf=np.zeros(len(ws), dtype=bool),
            is_pareto_td=np.zeros(len(ws), dtype=bool),
            is_pareto_df=np.zeros(len(ws), dtype=bool),
            is_pareto_3d=np.zeros(len(ws), dtype=bool),
        )
        for wi in range(len(ws)):
            pts_t.append(float(tx[wi]))
            pts_d.append(float(dy[wi]))
            pts_f.append(float(fz[wi]))
            meta.append((pkey, wi))

    T_all = np.array(pts_t, dtype=np.float64)
    D_all = np.array(pts_d, dtype=np.float64)
    F_all = np.array(pts_f, dtype=np.float64)
    m_tf = _pareto_mask(T_all, F_all)
    m_td = _pareto_mask(T_all, D_all)
    m_df = _pareto_mask(D_all, F_all)
    m_3d = _pareto_nd_mask(np.column_stack([T_all, D_all, F_all]))
    for idx_pt, (pkey, wi) in enumerate(meta):
        if m_tf[idx_pt]:
            curves[pkey]['is_pareto_tf'][wi] = True
        if m_td[idx_pt]:
            curves[pkey]['is_pareto_td'][wi] = True
        if m_df[idx_pt]:
            curves[pkey]['is_pareto_df'][wi] = True
        if m_3d[idx_pt]:
            curves[pkey]['is_pareto_3d'][wi] = True

    out = dict(version=1, models=models, curves=curves)
    atomic_pickle_dump(out, cache_pkl)
    print(f'  Saved continuous 3-objective curve cache: {cache_pkl}', flush=True)
    return out


# --------------------------------------------------------------------------------------------------
# Table assembly & 3D + 2D marginal Pareto masks
# --------------------------------------------------------------------------------------------------
def build_3obj_tables(bundle: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    th, dm, f3 = bundle['thermo'], bundle['domainome'], bundle['func3']
    models = th['models']
    n = len(models)

    s_rows = []
    for i, m in enumerate(models):
        t_v, d_v, f_v = float(th['pt'][i, i]), float(dm['pt'][i, i]), float(f3['pt'][i, i])
        s_rows.append(dict(
            key=m, label=DISPLAY_NAME[m],
            thermo=t_v, thermo_lo=float(th['lo'][i, i]), thermo_hi=float(th['hi'][i, i]),
            dom=d_v, dom_lo=float(dm['lo'][i, i]), dom_hi=float(dm['hi'][i, i]),
            func3=f_v, func3_lo=float(f3['lo'][i, i]), func3_hi=float(f3['hi'][i, i]),
            mean3=(t_v + d_v + f_v) / 3.0,
        ))
    sdf = pd.DataFrame(s_rows).set_index('key')
    sdf['pareto_3d'] = _pareto_nd_mask(sdf[['thermo', 'dom', 'func3']].to_numpy())
    sdf['pareto_tf'] = _pareto_nd_mask(sdf[['thermo', 'func3']].to_numpy())
    sdf['pareto_td'] = _pareto_nd_mask(sdf[['thermo', 'dom']].to_numpy())
    sdf['pareto_df'] = _pareto_nd_mask(sdf[['dom', 'func3']].to_numpy())

    p_rows = []
    for i in range(n):
        for j in range(i + 1, n):
            mi, mj = models[i], models[j]
            t_v, d_v, f_v = float(th['pt'][i, j]), float(dm['pt'][i, j]), float(f3['pt'][i, j])
            p_rows.append(dict(
                pair_key=f'{mi}__{mj}', model_a=mi, model_b=mj,
                label=f'{DISPLAY_NAME[mi]} + {DISPLAY_NAME[mj]}',
                thermo=t_v, thermo_lo=float(th['lo'][i, j]), thermo_hi=float(th['hi'][i, j]),
                dom=d_v, dom_lo=float(dm['lo'][i, j]), dom_hi=float(dm['hi'][i, j]),
                func3=f_v, func3_lo=float(f3['lo'][i, j]), func3_hi=float(f3['hi'][i, j]),
                mean3=(t_v + d_v + f_v) / 3.0,
            ))
    pdf = pd.DataFrame(p_rows).set_index('pair_key')
    pdf['pareto_3d'] = _pareto_nd_mask(pdf[['thermo', 'dom', 'func3']].to_numpy())
    pdf['pareto_tf'] = _pareto_nd_mask(pdf[['thermo', 'func3']].to_numpy())
    pdf['pareto_td'] = _pareto_nd_mask(pdf[['thermo', 'dom']].to_numpy())
    pdf['pareto_df'] = _pareto_nd_mask(pdf[['dom', 'func3']].to_numpy())

    # Joint 3D Pareto across all 8 singles + 28 pairs
    all_pts = np.vstack([sdf[['thermo', 'dom', 'func3']].to_numpy(), pdf[['thermo', 'dom', 'func3']].to_numpy()])
    joint_pf = _pareto_nd_mask(all_pts)
    sdf['pareto_3d_joint'] = joint_pf[:n]
    pdf['pareto_3d_joint'] = joint_pf[n:]
    return sdf, pdf


# --------------------------------------------------------------------------------------------------
# Clean 3-Panel (1 x 3) 2D Slices Visualization (a: Thermo x Func-3, b: Thermo x Dom, c: Dom x Func-3)
# --------------------------------------------------------------------------------------------------
COL_NO_MSA = '#b03a2e'
COL_NO_MSA_FILL = '#c0392b'
COL_MSA = '#1e8449'
COL_MSA_FILL = '#239b56'


def _draw_2d_slice(
    ax,
    sdf: pd.DataFrame,
    pdf: pd.DataFrame,
    curves: dict[str, dict],
    *,
    xcol: str,
    ycol: str,
    pf_col: str,
    cont_pf_col: str,
    xlabel: str,
    ylabel: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    pair_labels: dict[str, tuple[str, tuple[float, float], str, str, float | None]],
    single_labels: dict[str, tuple[str, tuple[float, float], str, str]],
    panel_letter: str,
) -> None:
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.grid(True, linestyle=':', linewidth=0.55, color='#d5d8dc', alpha=0.85, zorder=0)

    comp = load_wt_vs_combined_companions()
    col_map_comp = {'thermo': 'thermo', 'dom': 'dom', 'func3': 'func3_rhomean'}
    wt_comb_keys = {'ProSST', 'ESM-MSR σ=0.5', 'ESM-MSR'}

    # 1. Single-model 2D marginal Pareto staircase (thin dashed dark grey)
    pf_s = sdf[sdf[pf_col]].sort_values(xcol, ascending=False)
    sx_s, sy_s = _staircase_coords(pf_s[xcol].to_numpy(), pf_s[ycol].to_numpy())
    ax.plot(sx_s, sy_s, color='#444444', lw=1.1, ls='--', alpha=0.65, zorder=5)

    # Identify pairs surviving on this 2D continuous Pareto frontier vs. 3D-Pareto interior pairs
    cont_2d_keys = [pkey for pkey, d in curves.items() if bool(d[cont_pf_col].any())]
    cont_2d_set = set(cont_2d_keys)
    cont_3d_set = {pkey for pkey, d in curves.items() if bool(d['is_pareto_3d'].any())}

    # 2. Subtle background 50/50 dots for non-2D-frontier pairs (distinguishing 3D-Pareto interior vs dominated)
    for pkey, row in pdf.iterrows():
        if pkey in cont_2d_set:
            continue
        xv, yv = float(row[xcol]), float(row[ycol])
        if pkey in cont_3d_set:
            ax.scatter(
                xv, yv, s=22, marker='D', facecolor='#e67e22',
                edgecolor='#873600', linewidth=0.45, alpha=0.62, zorder=4,
            )
        else:
            ax.scatter(
                xv, yv, s=16, marker='D', facecolor='#aeb6bf',
                edgecolor='#ffffff', linewidth=0.3, alpha=0.34, zorder=3,
            )

    # 3. Continuous 2-way linear interpolation curves (1 - w) * A + w * B for this 2D slice
    for pkey in cont_2d_keys:
        d = curves[pkey]
        tx, ty, is_p = d[xcol], d[ycol], d[cont_pf_col]
        uses_msa = ('MutateEverything' in (d['model_a'], d['model_b']))
        col = COL_MSA if uses_msa else COL_NO_MSA
        ax.plot(tx, ty, color=col, lw=0.82, ls='-', alpha=0.20, zorder=4)
        idx = np.flatnonzero(is_p)
        ax.plot(tx[idx], ty[idx], color=col, lw=1.85, ls='-', alpha=0.90, solid_capstyle='round', zorder=8)

    # 4. All 8 clean single models (canonical colors & modality shapes; WT-view hollow vs Combined solid for ProSST & ESM-MSR)
    for key, row in sdf.iterrows():
        xv, yv = float(row[xcol]), float(row[ycol])
        col = _model_color(key)
        mk = MODALITY_MARKER[key]
        is_p2 = bool(row[pf_col])
        sz = 38 if is_p2 else 28
        ec = '#222222' if (is_p2 and key != 'ESM-MSR') else '#ffffff'
        lw = 0.7 if is_p2 else 0.5
        if key in wt_comb_keys:
            xw = float(comp.loc[(key, 'wt'), col_map_comp[xcol]])
            yw = float(comp.loc[(key, 'wt'), col_map_comp[ycol]])
            # On Thermo x Domainome (Panel b), ProSST uses WT-view on both axes -> render as hollow WT-view square
            only_wt = (key == 'ProSST' and xcol == 'thermo' and ycol == 'dom')
            draw_wt_combined_pair(
                ax, xw, yw, xv, yv,
                color=col, s_solid=sz, s_hollow=34, marker=mk,
                solid_edge=ec, solid_lw=lw, hollow_lw=1.20,
                z_link=6, z_hollow=7, z_solid=9 if is_p2 else 8,
                draw_solid=not only_wt, draw_hollow=True,
            )
        else:
            ax.scatter(
                xv, yv, s=sz, marker=mk, facecolor=col,
                edgecolor=ec, linewidth=lw, alpha=0.92 if is_p2 else 0.85,
                zorder=9 if is_p2 else 6,
            )

    # 5. Representative 50/50 anchor markers + feather-light 95% CIs on continuous 2D frontier pairs
    for pkey in cont_2d_keys:
        d = curves[pkey]
        ws_pf = d['weights'][d[cont_pf_col]]
        if float(np.min(np.abs(ws_pf - 0.50))) > 0.12:
            continue
        row = pdf.loc[pkey]
        xv, yv = float(row[xcol]), float(row[ycol])
        xlo, xhi = float(row[f'{xcol}_lo']), float(row[f'{xcol}_hi'])
        ylo, yhi = float(row[f'{ycol}_lo']), float(row[f'{ycol}_hi'])
        uses_msa = ('MutateEverything' in (d['model_a'], d['model_b']))
        col = COL_MSA if uses_msa else COL_NO_MSA
        fc = COL_MSA_FILL if uses_msa else COL_NO_MSA_FILL
        mk = '^' if uses_msa else 'D'
        sz = 38 if uses_msa else 34
        ax.errorbar(
            xv, yv,
            xerr=[[max(0.0, xv - xlo)], [max(0.0, xhi - xv)]],
            yerr=[[max(0.0, yv - ylo)], [max(0.0, yhi - yv)]],
            fmt='none', ecolor=col, elinewidth=0.80, alpha=0.22, capsize=0, zorder=9,
        )
        ax.scatter(
            xv, yv, s=sz, marker=mk, facecolor=fc,
            edgecolor='#222222', linewidth=0.70, zorder=11,
        )

    # 6. Clean non-overlapping labels for continuous 2D frontier pairs (and optional 3D knee callout)
    for pkey, (txt, (tx, ty), ha, va, w_pt) in pair_labels.items():
        if pkey not in curves:
            continue
        d = curves[pkey]
        is_2d = pkey in cont_2d_set
        uses_msa = ('MutateEverything' in (d['model_a'], d['model_b']))
        col_t = (COL_MSA if uses_msa else COL_NO_MSA) if is_2d else '#a04000'
        if w_pt is None:
            xv, yv = float(pdf.loc[pkey, xcol]), float(pdf.loc[pkey, ycol])
        else:
            wi = int(np.argmin(np.abs(d['weights'] - w_pt)))
            xv, yv = float(d[xcol][wi]), float(d[ycol][wi])
        ax.annotate(
            txt, (xv, yv), xytext=(tx, ty), textcoords='data',
            fontsize=7.3, fontweight='bold' if is_2d else 'semibold',
            color=col_t, ha=ha, va=va,
            arrowprops=dict(arrowstyle='-', color=col_t, lw=0.65, alpha=0.78, shrinkA=1.2, shrinkB=3.6),
            bbox=dict(fc='white', ec='none', alpha=0.86, pad=0.32),
            zorder=13,
        )

    # 7. Labels for single models
    for skey, (txt, (tx, ty), ha, va) in single_labels.items():
        if skey not in sdf.index:
            continue
        xv, yv = float(sdf.loc[skey, xcol]), float(sdf.loc[skey, ycol])
        col_t = _model_color(skey)
        is_p2 = bool(sdf.loc[skey, pf_col])
        ax.annotate(
            txt, (xv, yv), xytext=(tx, ty), textcoords='data',
            fontsize=7.2, fontweight='bold' if is_p2 else 'semibold',
            color=col_t, ha=ha, va=va,
            arrowprops=dict(arrowstyle='-', color='#888888', lw=0.58, shrinkA=1.2, shrinkB=3.4),
            bbox=dict(fc='white', ec='none', alpha=0.82, pad=0.28),
            zorder=12,
        )

    ax.set_xlabel(xlabel, fontsize=9.2)
    ax.set_ylabel(ylabel, fontsize=9.2)
    ax.tick_params(axis='both', labelsize=8.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.text(-0.115, 1.035, panel_letter, transform=ax.transAxes, fontsize=13.5, fontweight='bold', va='bottom', ha='left')


def render_3obj_figure(
    sdf: pd.DataFrame,
    pdf: pd.DataFrame,
    curves: dict[str, dict],
    *,
    bundle: dict,
    out_dir: Path,
) -> tuple[Path, Path, Path, Path]:
    fig = plt.figure(figsize=(17.2, 5.8), dpi=300, facecolor='white')
    gs = fig.add_gridspec(1, 3, left=0.052, right=0.985, top=0.835, bottom=0.135, wspace=0.23)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # Panel a: External Thermostability vs. ProteinGym Functional-3
    _draw_2d_slice(
        ax_a, sdf, pdf, curves,
        xcol='thermo', ycol='func3', pf_col='pareto_tf', cont_pf_col='is_pareto_tf',
        xlabel=f"External thermostability: pooled Spearman's ρ ({len(EXT8)} sets, n = {bundle['thermo']['n_variants']:,})",
        ylabel="ProteinGym Functional-3: macro Spearman's ρ\n(Activity [38], Binding [13], Org. fitness [70])",
        xlim=(0.335, 0.805), ylim=(0.312, 0.520),
        pair_labels={
            'ProSST__ESM-MSR σ=0.5': ('ProSST ↔\nESM-MSR σ = 0.5', (0.502, 0.488), 'right', 'bottom', 0.50),
            'ProSST__MutateEverything': ('ProSST ↔\nMutate Everything', (0.620, 0.493), 'left', 'bottom', 0.50),
            'ProSST__ESM-MSR': ('ProSST ↔ ESM-MSR', (0.552, 0.430), 'right', 'center', 0.66),
            'ESM-MSR σ=0.5__MutateEverything': ('ESM-MSR σ = 0.5 ↔\nMutate Everything', (0.674, 0.448), 'left', 'center', 0.50),
            'ESM-MSR__MutateEverything': ('ESM-MSR ↔\nMutate Everything', (0.688, 0.402), 'left', 'center', 0.50),
        },
        single_labels={
            'ProSST': ('ProSST', (0.392, 0.460), 'right', 'bottom'),
            'ESM3-small-open': ('ESM3-small-open', (0.418, 0.386), 'center', 'top'),
            'ESM-MSR σ=0.5': ('ESM-MSR σ = 0.5', (0.520, 0.398), 'right', 'top'),
            'ESM-MSR': ('ESM-MSR', (0.649, 0.376), 'center', 'top'),
            'MutateEverything': ('Mutate Everything', (0.660, 0.346), 'left', 'center'),
            'SPURS': ('SPURS', (0.556, 0.348), 'right', 'center'),
            'ThermoMPNN': ('ThermoMPNN', (0.616, 0.322), 'left', 'top'),
            'ProteinMPNN': ('ProteinMPNN', (0.458, 0.319), 'center', 'top'),
        },
        panel_letter='a',
    )

    # Panel b: External Thermostability vs. Held-out Domainome
    _draw_2d_slice(
        ax_b, sdf, pdf, curves,
        xcol='thermo', ycol='dom', pf_col='pareto_td', cont_pf_col='is_pareto_td',
        xlabel=f"External thermostability: pooled Spearman's ρ ({len(EXT8)} sets, n = {bundle['thermo']['n_variants']:,})",
        ylabel="Held-out Domainome: mean per-domain Spearman's ρ\n(436 unseen domains, n = 451,569)",
        xlim=(0.355, 0.805), ylim=(0.418, 0.625),
        pair_labels={
            'ProteinMPNN__ESM-MSR σ=0.5': ('ProteinMPNN ↔\nESM-MSR σ = 0.5', (0.538, 0.606), 'right', 'bottom', 0.62),
            'ProteinMPNN__ESM-MSR': ('ProteinMPNN ↔ ESM-MSR', (0.634, 0.606), 'left', 'bottom', 0.54),
            'ProteinMPNN__MutateEverything': ('ProteinMPNN ↔\nMutate Everything', (0.674, 0.576), 'left', 'center', 0.75),
            'ESM-MSR__MutateEverything': ('ESM-MSR ↔\nMutate Everything', (0.688, 0.538), 'left', 'center', 0.50),
            'ProSST__ESM-MSR': ('ProSST ↔ ESM-MSR\n(3D knee)', (0.578, 0.514), 'center', 'top', 0.50),
        },
        single_labels={
            'ProSST': ('ProSST', (0.402, 0.512), 'center', 'top'),
            'ProteinMPNN': ('ProteinMPNN', (0.462, 0.526), 'center', 'top'),
            'ESM3-small-open': ('ESM3-small-open', (0.425, 0.580), 'center', 'bottom'),
            'ESM-MSR σ=0.5': ('ESM-MSR σ = 0.5', (0.530, 0.548), 'right', 'top'),
            'ESM-MSR': ('ESM-MSR', (0.674, 0.502), 'left', 'top'),
            'MutateEverything': ('Mutate Everything', (0.660, 0.480), 'left', 'top'),
            'SPURS': ('SPURS', (0.556, 0.476), 'right', 'center'),
            'ThermoMPNN': ('ThermoMPNN', (0.616, 0.435), 'left', 'center'),
        },
        panel_letter='b',
    )

    # Panel c: Held-out Domainome vs. ProteinGym Functional-3
    _draw_2d_slice(
        ax_c, sdf, pdf, curves,
        xcol='dom', ycol='func3', pf_col='pareto_df', cont_pf_col='is_pareto_df',
        xlabel="Held-out Domainome: mean per-domain Spearman's ρ (436 domains)",
        ylabel="ProteinGym Functional-3: macro Spearman's ρ\n(Activity [38], Binding [13], Org. fitness [70])",
        xlim=(0.422, 0.654), ylim=(0.312, 0.518),
        pair_labels={
            'ProSST__ESM-MSR σ=0.5': ('ProSST ↔ ESM-MSR σ = 0.5', (0.556, 0.494), 'right', 'bottom', 0.50),
            'ProSST__ProteinMPNN': ('ProSST ↔ ProteinMPNN', (0.586, 0.468), 'left', 'bottom', 0.50),
            'ESM3-small-open__MutateEverything': ('ESM3-small-open ↔\nMutate Everything', (0.592, 0.438), 'left', 'center', 0.34),
            'ProteinMPNN__ESM-MSR σ=0.5': ('ProteinMPNN ↔\nESM-MSR σ = 0.5', (0.598, 0.398), 'left', 'center', 0.60),
            'ProSST__ESM-MSR': ('ProSST ↔ ESM-MSR\n(3D knee)', (0.522, 0.464), 'right', 'center', 0.50),
            'ESM-MSR__MutateEverything': ('ESM-MSR ↔\nMutate Everything', (0.508, 0.394), 'right', 'center', 0.50),
        },
        single_labels={
            'ProSST': ('ProSST', (0.504, 0.438), 'right', 'center'),
            'ESM3-small-open': ('ESM3-small-open', (0.562, 0.376), 'left', 'top'),
            'ESM-MSR σ=0.5': ('ESM-MSR σ = 0.5', (0.570, 0.352), 'left', 'top'),
            'ESM-MSR': ('ESM-MSR', (0.518, 0.368), 'right', 'top'),
            'MutateEverything': ('Mutate Everything', (0.494, 0.356), 'right', 'bottom'),
            'SPURS': ('SPURS', (0.470, 0.336), 'right', 'top'),
            'ProteinMPNN': ('ProteinMPNN', (0.552, 0.326), 'left', 'center'),
            'ThermoMPNN': ('ThermoMPNN', (0.448, 0.326), 'left', 'center'),
        },
        panel_letter='c',
    )

    # Shared concise, symmetric 5-column top legend
    n_p3d = sum(1 for d in curves.values() if bool(d['is_pareto_3d'].any()))
    n_dom = len(curves) - n_p3d
    legend_handles = [
        # Col 1: Continuous 2-way Pareto lines
        Line2D([0], [0], color=COL_NO_MSA, lw=1.85, ls='-', label='2-way Pareto (no MSA; w ∈ [0,1])'),
        Line2D([0], [0], color=COL_MSA, lw=1.85, ls='-', label='2-way Pareto (MSA; w ∈ [0,1])'),
        # Col 2: Representative 50/50 anchors
        Line2D([0], [0], marker='D', color='none', markerfacecolor=COL_NO_MSA_FILL, markeredgecolor='#222222', markeredgewidth=0.65, markersize=4.8, label='50/50 anchor, no MSA (95% CI)'),
        Line2D([0], [0], marker='^', color='none', markerfacecolor=COL_MSA_FILL, markeredgecolor='#222222', markeredgewidth=0.65, markersize=5.2, label='50/50 anchor, MSA (95% CI)'),
        # Col 3: Single models
        Line2D([0], [0], color='#444444', lw=1.1, ls='--', alpha=0.72, label='Single-model 2D Pareto'),
        Line2D([0], [0], marker='s', color='none', markerfacecolor='#444444', markeredgecolor='none', markersize=4.8, label='Single model (■ no MSA, ▲ MSA)'),
        # Col 4: WT-view vs Combined
        *wt_combined_legend_handles(markersize=4.8),
        # Col 5: Other 50/50 pairs
        Line2D([0], [0], marker='D', color='none', markerfacecolor='#e67e22', markeredgecolor='#873600', markeredgewidth=0.55, markersize=4.6, label=f'3D-Pareto interior 50/50 ({n_p3d}/{len(curves)} in 3D)'),
        Line2D([0], [0], marker='D', color='none', markerfacecolor='#aeb6bf', markeredgecolor='none', markersize=4.2, alpha=0.55, label=f'Dominated 50/50 pair ({n_dom}/{len(curves)})'),
    ]
    fig.legend(
        handles=legend_handles, loc='upper center', bbox_to_anchor=(0.515, 0.985),
        ncol=5, frameon=True, facecolor='white', edgecolor='#d5d8dc', framealpha=0.96,
        fontsize=7.7, handlelength=1.50, columnspacing=1.05, handletextpad=0.38, borderpad=0.44, labelspacing=0.34,
    )

    png_path = out_dir / '_pareto_3obj_thermo_dom_func3.png'
    pdf_path = out_dir / '_pareto_3obj_thermo_dom_func3.pdf'
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)

    # Save companion annotation & tidy source data CSV
    ann_dir = out_dir / 'annotations'
    sd_dir = out_dir / 'source_data'
    ann_dir.mkdir(parents=True, exist_ok=True)
    sd_dir.mkdir(parents=True, exist_ok=True)

    sd_s = sdf.reset_index().assign(kind='single')
    sd_p = pdf.reset_index().rename(columns={'pair_key': 'key'}).assign(kind='pairwise_50_50')
    sd_all = pd.concat([sd_s, sd_p], ignore_index=True, sort=False)
    sd_path = sd_dir / '_pareto_3obj_thermo_dom_func3_sourcedata.csv'
    atomic_to_csv(sd_all, sd_path, index=False, float_format='%.5f')

    s_pf = sdf[sdf['pareto_3d']].sort_values('thermo', ascending=False)
    s_lines = '\n'.join(
        f"  - {r['label']:20s}: Thermo = {r['thermo']:.4f} [{r['thermo_lo']:.4f}, {r['thermo_hi']:.4f}], "
        f"Domainome = {r['dom']:.4f} [{r['dom_lo']:.4f}, {r['dom_hi']:.4f}], "
        f"Func-3 = {r['func3']:.4f} [{r['func3_lo']:.4f}, {r['func3_hi']:.4f}] (3-obj mean = {r['mean3']:.4f})"
        for _, r in s_pf.iterrows()
    )
    c3_lines = []
    for pkey, d in curves.items():
        if not bool(d['is_pareto_3d'].any()):
            continue
        m = d['is_pareto_3d']
        ws = d['weights'][m]
        tx, dy, fz = d['thermo'][m], d['dom'][m], d['func3'][m]
        msa_tag = 'MSA' if ('MutateEverything' in (d['model_a'], d['model_b'])) else 'no MSA'
        lbl = f"{DISPLAY_NAME[d['model_a']]} <-> {DISPLAY_NAME[d['model_b']]}"
        edges = ', '.join(
            nm for nm, k in (('TF', 'is_pareto_tf'), ('TD', 'is_pareto_td'), ('DF', 'is_pareto_df'))
            if bool(d[k].any())
        ) or '3D interior'
        c3_lines.append(
            f"  - {lbl:38s} [{msa_tag:6s}] w={ws.min():.2f}-{ws.max():.2f}: "
            f"T={tx.min():.4f}-{tx.max():.4f}, D={dy.min():.4f}-{dy.max():.4f}, F3={fz.min():.4f}-{fz.max():.4f} ({edges})"
        )
    c3_block = '\n'.join(c3_lines)
    th, dm, f3 = bundle['thermo'], bundle['domainome'], bundle['func3']
    ann_text = f"""Figure: Pairwise 2D Pareto frontier slices across external thermostability, held-out Domainome abundance, and ProteinGym Functional-3 (clean models only)

Overview:
  Three-panel (1 x 3) visualization of all three pairwise 2D orthogonal slices of the 3-objective
  trade-off between physical thermostability (external ddG datasets), cellular protein abundance
  (held-out Domainome), and non-stability functional fitness (ProteinGym Functional-3: Activity,
  Binding, Organismal fitness) across all 8 clean canonical models with full 3-benchmark coverage
  and all C(8, 2) = 28 clean 2-way linear ensembles (1 - w) * A + w * B swept over w in [0, 1]
  (Val-SD standardized on Homology-Restricted MegaScale-val; scale-invariant under Spearman's rho).
  All thermostability-leaked models (GeoDDG-3D, ESM3ΔG, ESMtherm, IFUM, DDGemb, DDMut) are excluded,
  as is Rosetta (not evaluated on Domainome).

Panels (1 x 3 Pairwise 2D Slices):
  a. External thermostability vs. ProteinGym Functional-3 (5 continuous 2-way frontier pairs:
     2 MSA-free crimson arcs, 3 MSA green arcs).
  b. External thermostability vs. Held-out Domainome (4 continuous 2-way frontier pairs:
     2 MSA-free crimson arcs, 2 MSA green arcs).
  c. Held-out Domainome vs. ProteinGym Functional-3 (4 continuous 2-way frontier pairs:
     3 MSA-free crimson arcs, 1 MSA green arc).

Benchmark & Uncertainty Definitions (B = {bundle['B']:,} bootstrap replicates at 50/50 anchors):
  - External thermostability: pooled & deduplicated Spearman's ρ across 9 main-text datasets
    (Ssym, S461, K2369, S783, S2648, Q3421, S8754, M1261, PTMUL; n = {th['n_variants']:,} unique
    mutations across {th['n_clusters']} protein clusters); 95% joint [cluster x seed] CIs.
  - Held-out Domainome: mean per-domain Spearman's ρ across {dm['n_domains']} unseen domains
    (n = {dm['n_variants']:,} uncensored singles); 95% joint [domain x seed] CIs.
  - ProteinGym Functional-3: 3-category macro-average Spearman's ρ across {f3['n_assays']} unseen
    functional assays ({f3['n_units']} unique (UniProt_ID, Selection Type) units: Activity [38],
    Binding [13], Organismal fitness [70]; Stability and Expression excluded); 95% joint
    category-stratified [(UniProt_ID, Selection Type) x seed] CIs.

Single-Model 3D Pareto Frontier ({len(s_pf)} of 8 clean models — all other single models strictly 3D-dominated):
{s_lines}

WT-view (Additive, Open Markers) vs. Combined / Dual-view (Filled Markers):
  - ProSST (ProSST-2048): WT-view = (Thermo 0.4113, Domainome 0.5267, Func-3 0.4482) vs. Dual-view on PGym = (Thermo 0.4113 [raw PTMUL Dual: 0.4089], Domainome 0.5267, Func-3 0.4324); on Panel b (Thermo x Domainome), ProSST uses WT-view on both axes (open square).
  - ESM-MSR σ = 0.5: WT-view = (Thermo 0.5633, Domainome 0.5676, Func-3 0.4201) vs. Combined = (Thermo 0.5733, Domainome 0.5676, Func-3 0.4175).
  - ESM-MSR (σ = 1.0): WT-view = (Thermo 0.6480, Domainome 0.5395, Func-3 0.4015) vs. Combined = (Thermo 0.6488, Domainome 0.5395, Func-3 0.3964).

Continuous 2-Way 3D Pareto Frontier ({n_p3d} of 28 clean pairs; 0 of 8 single models survive the joint 3D frontier; 0 pairs include ThermoMPNN or SPURS):
{c3_block}
"""
    ann_path = ann_dir / '_pareto_3obj_thermo_dom_func3.txt'
    atomic_write_text(ann_path, ann_text)
    return png_path, pdf_path, ann_path, sd_path


def main() -> None:
    ap = argparse.ArgumentParser(description='Render 3-objective Pareto frontier (Thermo x Domainome x PGym Func-3).')
    ap.add_argument('--B', type=int, default=100, help='Bootstrap replicates (default 100 Draft; 1000 Pre-pub).')
    ap.add_argument('--fast', action='store_true', help='Draft mode: B = 100.')
    ap.add_argument('--workers', type=int, default=6, help='CPU workers if recomputing thermostability.')
    ap.add_argument('--seed', type=int, default=42, help='Random seed.')
    ap.add_argument('--plot-only', action='store_true', help='Re-render from cached 3-objective bundle.')
    args = ap.parse_args()

    B = 100 if args.fast else int(args.B)
    misc_dir = results_dir('99_misc/pareto_thermo_nonstab', create=True)
    bundle_path = misc_dir / f'pareto_3obj_thermo_dom_func3_bundle_valsd_B{B}.pkl'
    out_dir = results_dir('00_supplementary_figs', create=True)

    if args.plot_only and bundle_path.exists():
        print(f'Loading cached 3-objective bundle: {bundle_path}')
        with open(bundle_path, 'rb') as fh:
            bundle = pickle.load(fh)
    else:
        print(f'[1/3] Loading/computing External Thermostability (B={B})...')
        thermo = compute_thermo_clean8(B=B, seed=args.seed, workers=args.workers)
        print(f'[2/3] Computing Held-out Domainome (436 domains, B={B})...')
        domainome = compute_domainome_clean8(B=B, seed=args.seed + 10, workers=args.workers)
        print(f'[3/3] Computing ProteinGym Functional-3 (121 assays, B={B})...')
        func3 = compute_func3_clean8(B=B, seed=args.seed + 20)
        bundle = dict(B=B, thermo=thermo, domainome=domainome, func3=func3)
        atomic_pickle_dump(bundle, bundle_path)
        print(f'Saved bundle: {bundle_path}')

    sdf, pdf = build_3obj_tables(bundle)
    print(f"\n=== Single-Model 3D Pareto Frontier ({int(sdf['pareto_3d'].sum())} of {len(sdf)}) ===")
    for _, r in sdf.sort_values('mean3', ascending=False).iterrows():
        tag = ' [3D PARETO]' if r['pareto_3d'] else ''
        print(f"  {r['label']:18s}  T={r['thermo']:.4f}  D={r['dom']:.4f}  F3={r['func3']:.4f}  mean3={r['mean3']:.4f}{tag}")

    print(f"\n=== Pairwise 2-Way 3D Pareto Frontier ({int(pdf['pareto_3d'].sum())} of {len(pdf)}; sorted by mean3) ===")
    for _, r in pdf[pdf['pareto_3d']].sort_values('mean3', ascending=False).iterrows():
        edges = ','.join(c for c, col in (('TF', 'pareto_tf'), ('TD', 'pareto_td'), ('DF', 'pareto_df')) if r[col]) or '3D-int'
        print(f"  {r['label']:34s}  T={r['thermo']:.4f}  D={r['dom']:.4f}  F3={r['func3']:.4f}  mean3={r['mean3']:.4f}  [{edges}]")

    cont = compute_continuous_3obj_curves(workers=max(6, args.workers))
    p_png, p_pdf, p_ann, p_sd = render_3obj_figure(sdf, pdf, cont['curves'], bundle=bundle, out_dir=out_dir)
    print(f'\nWrote 3-objective Pareto figure: {p_png}')
    print(f'Wrote companion annotation: {p_ann}')
    print(f'Wrote source data: {p_sd}')


if __name__ == '__main__':
    main()
