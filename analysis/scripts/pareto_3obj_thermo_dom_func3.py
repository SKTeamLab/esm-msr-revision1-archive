#!/usr/bin/env python3
"""Three-Objective Pareto Frontier: External Thermostability x Held-out Domainome x ProteinGym Functional-3.

Evaluates all 8 clean canonical models with full 3-benchmark coverage (strictly excluding all
thermostability-leaked models: GeoDDG-3D, ESM3ΔG, ESMtherm, IFUM, DDGemb, DDMut, and Rosetta which
is not evaluated on Domainome) and all C(8, 2) = 28 clean equal-weight 2-way calibrated ensembles:

  1. External Thermostability: pooled & deduplicated Spearman's ρ across the 8 main-text datasets
     (Ssym, S461, K2369, S783, S2648, Q3421, S8754, PTMUL; n = 9,410 unique mutations, 403 clusters).
  2. Held-out Domainome: mean per-domain Spearman's ρ across 436 unseen domains (n = 451,569
     uncensored singles; cellular protein abundance).
  3. ProteinGym Functional-3: 3-category macro-average Spearman's ρ across 121 unseen functional
     assays (107 unique (UniProt_ID, Selection Type) units: Activity [38], Binding [13], Organismal
     fitness [70]; Stability and Expression excluded).

Outputs a clean 4-panel (2 x 2) supplementary figure (`_pareto_3obj_thermo_dom_func3.{png,pdf}`):
  a. 2D projection: External Thermostability vs. ProteinGym Functional-3
  b. 2D projection: External Thermostability vs. Held-out Domainome
  c. 2D projection: Held-out Domainome vs. ProteinGym Functional-3
  d. 3D Pareto surface in (Thermostability, Domainome, Functional-3) space comparing the
     3-point single-model 3D Pareto hull against the 11-point pairwise 2-way 3D Pareto surface.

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
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import Delaunay

from msr_analysis import models as M
from msr_analysis import style
from msr_analysis.boot import ci
from msr_analysis.data import load_frame
from msr_analysis.paths import atomic_pickle_dump, atomic_to_csv, atomic_write_text, results_dir
from msr_analysis.proteingym import pgym_reference

from pairwise_ensemble_heatmap import (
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
    _staircase_coords,
    compute_clean_thermostability,
    fit_all_val_zmatch,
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
        results_dir('99_misc/pareto_thermo_nonstab', create=False) / 'per_unit_proteingym_valsd.pkl',
    ])
    if cand is None:
        raise FileNotFoundError('Could not locate per_unit_proteingym_valsd.pkl cache (run pareto_thermo_vs_nonstab_pgym.py first).')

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
# Multi-view 4-panel (2 x 2) Visualization
# --------------------------------------------------------------------------------------------------
def _draw_2d_projection(
    ax,
    sdf: pd.DataFrame,
    pdf: pd.DataFrame,
    *,
    xcol: str,
    ycol: str,
    pf_col: str,
    xlabel: str,
    ylabel: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    pair_labels: dict[str, tuple[str, tuple[float, float], str, str]],
    single_labels: dict[str, tuple[str, tuple[float, float], str, str]],
    panel_letter: str,
) -> None:
    ax.grid(True, linestyle=':', linewidth=0.55, color='#d5d8dc', alpha=0.85, zorder=0)

    # 1. Single-model 2D marginal Pareto staircase (dashed dark grey)
    pf_s = sdf[sdf[pf_col]].sort_values(xcol, ascending=False)
    sx_s, sy_s = _staircase_coords(pf_s[xcol].to_numpy(), pf_s[ycol].to_numpy())
    ax.plot(sx_s, sy_s, color='#333333', lw=1.55, ls='--', alpha=0.82, zorder=5)

    # 2. Pairwise 2D marginal Pareto staircase (solid crimson)
    pf_p = pdf[pdf[pf_col]].sort_values(xcol, ascending=False)
    sx_p, sy_p = _staircase_coords(pf_p[xcol].to_numpy(), pf_p[ycol].to_numpy())
    ax.plot(sx_p, sy_p, color='#b03a2e', lw=2.0, ls='-', alpha=0.92, zorder=6)

    # 3. Non-3D-Pareto pairs (light cool grey diamonds)
    non3d = pdf[~pdf['pareto_3d']]
    ax.scatter(
        non3d[xcol], non3d[ycol], s=32, marker='D', facecolor='#aeb6bf',
        edgecolor='#ffffff', linewidth=0.4, alpha=0.45, zorder=3,
    )

    # 4. 3D-Pareto pairs NOT on this 2D marginal frontier (amber/ochre diamonds — interior in 2D, undominated in 3D!)
    in3d_only = pdf[pdf['pareto_3d'] & (~pdf[pf_col])]
    ax.scatter(
        in3d_only[xcol], in3d_only[ycol], s=50, marker='D', facecolor='#e67e22',
        edgecolor='#6e2c00', linewidth=0.75, alpha=0.88, zorder=7,
    )

    # 5. All 8 clean single models (canonical colors & modality shapes)
    for key, row in sdf.iterrows():
        xv, yv = float(row[xcol]), float(row[ycol])
        col = _model_color(key)
        mk = MODALITY_MARKER[key]
        is_p3 = bool(row['pareto_3d'])
        ax.scatter(
            xv, yv, s=66 if is_p3 else 50, marker=mk, facecolor=col,
            edgecolor='#111111' if (is_p3 and key != 'ESM-MSR') else '#ffffff',
            linewidth=0.95 if is_p3 else 0.65, alpha=0.95 if is_p3 else 0.85,
            zorder=8 if is_p3 else 6,
        )

    # 6. 2D marginal Pareto pairs (vivid crimson diamonds + 95% bootstrap whiskers)
    for key, row in pf_p.iterrows():
        xv, yv = float(row[xcol]), float(row[ycol])
        xlo, xhi = float(row[f'{xcol}_lo']), float(row[f'{xcol}_hi'])
        ylo, yhi = float(row[f'{ycol}_lo']), float(row[f'{ycol}_hi'])
        ax.errorbar(
            xv, yv,
            xerr=[[max(0.0, xv - xlo)], [max(0.0, xhi - xv)]],
            yerr=[[max(0.0, yv - ylo)], [max(0.0, yhi - yv)]],
            fmt='none', ecolor='#b03a2e', elinewidth=1.2, alpha=0.40, capsize=0, zorder=9,
        )
        ax.scatter(
            xv, yv, s=74, marker='D', facecolor='#c0392b',
            edgecolor='#111111', linewidth=1.0, zorder=11,
        )

    # 7. Labels for 2D Pareto pairs
    for pkey, (txt, (tx, ty), ha, va) in pair_labels.items():
        if pkey not in pdf.index:
            continue
        xv, yv = float(pdf.loc[pkey, xcol]), float(pdf.loc[pkey, ycol])
        is_2d = bool(pdf.loc[pkey, pf_col])
        col_t = '#922b21' if is_2d else '#a04000'
        ax.annotate(
            txt, (xv, yv), xytext=(tx, ty), textcoords='data',
            fontsize=7.3, fontweight='bold' if is_2d else 'semibold',
            color=col_t, ha=ha, va=va,
            arrowprops=dict(arrowstyle='-', color=col_t, lw=0.72, shrinkA=1.2, shrinkB=4.5),
            bbox=dict(fc='white', ec='none', alpha=0.86, pad=0.4),
            zorder=13,
        )

    # 8. Labels for key single models
    for skey, (txt, (tx, ty), ha, va) in single_labels.items():
        if skey not in sdf.index:
            continue
        xv, yv = float(sdf.loc[skey, xcol]), float(sdf.loc[skey, ycol])
        col_t = _model_color(skey)
        is_p3 = bool(sdf.loc[skey, 'pareto_3d'])
        ax.annotate(
            txt, (xv, yv), xytext=(tx, ty), textcoords='data',
            fontsize=7.3, fontweight='bold' if is_p3 else 'semibold',
            color=col_t, ha=ha, va=va,
            arrowprops=dict(arrowstyle='-', color='#888888', lw=0.6, shrinkA=1.2, shrinkB=4.0),
            bbox=dict(fc='white', ec='none', alpha=0.82, pad=0.35),
            zorder=12,
        )

    ax.set_xlabel(xlabel, fontsize=9.1)
    ax.set_ylabel(ylabel, fontsize=9.1)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.text(-0.11, 1.04, panel_letter, transform=ax.transAxes, fontsize=13.0, fontweight='bold', va='bottom', ha='left')


def _draw_3d_surface(ax3d, sdf: pd.DataFrame, pdf: pd.DataFrame, panel_letter: str) -> None:
    """Draw 3D Pareto surface comparing the 3-point single-model hull vs. 11-point pairwise surface."""
    # Set clean light panes & grid
    for axis in (ax3d.xaxis, ax3d.yaxis, ax3d.zaxis):
        axis.pane.fill = True
        axis.pane.set_facecolor((0.975, 0.980, 0.985, 0.95))
        axis.pane.set_edgecolor('#d5d8dc')
        axis._axinfo['grid']['color'] = '#d5d8dc'
        axis._axinfo['grid']['linewidth'] = 0.5
        axis._axinfo['grid']['linestyle'] = ':'

    z_floor = 0.315

    # 1. Single-model 3D Pareto triangle (ProSST, ESM-MSR σ=0.5, ESM-MSR)
    pf_s = sdf[sdf['pareto_3d']]
    s_tri = [list(zip(pf_s['thermo'], pf_s['dom'], pf_s['func3']))]
    poly_s = Poly3DCollection(s_tri, facecolor='#555555', edgecolor='#222222', linewidth=1.35, linestyle='--', alpha=0.22, zorder=4)
    ax3d.add_collection3d(poly_s)

    # 2. Pairwise 3D Pareto triangulated surface (Delaunay in 2D orthogonal projection onto (Thermo - Func3, Dom))
    pf_p = pdf[pdf['pareto_3d']].copy()
    px = pf_p['thermo'].to_numpy()
    py = pf_p['dom'].to_numpy()
    pz = pf_p['func3'].to_numpy()
    # Parameterize onto simplex tangent plane (normalize axes to [0,1] then project onto plane normal (1,1,1))
    nx = (px - px.min()) / max(1e-9, np.ptp(px))
    ny = (py - py.min()) / max(1e-9, np.ptp(py))
    nz = (pz - pz.min()) / max(1e-9, np.ptp(pz))
    u = (nx - nz) / np.sqrt(2.0)
    v = (nx + nz - 2.0 * ny) / np.sqrt(6.0)
    tri = Delaunay(np.column_stack([u, v]))
    verts = [
        [(px[a], py[a], pz[a]), (px[b], py[b], pz[b]), (px[c], py[c], pz[c])]
        for a, b, c in tri.simplices
    ]
    poly_p = Poly3DCollection(verts, facecolor='#c0392b', edgecolor='#922b21', linewidth=0.75, alpha=0.20, zorder=6)
    ax3d.add_collection3d(poly_p)

    # 3. Non-Pareto single models & pairs (subtle background)
    non_s = sdf[~sdf['pareto_3d']]
    for key, row in non_s.iterrows():
        ax3d.scatter(
            [row['thermo']], [row['dom']], [row['func3']],
            s=36, marker=MODALITY_MARKER[key], color=_model_color(key),
            edgecolors='#ffffff', linewidths=0.5, alpha=0.75, depthshade=False, zorder=5,
        )
    non_p = pdf[~pdf['pareto_3d']]
    ax3d.scatter(
        non_p['thermo'], non_p['dom'], non_p['func3'],
        s=18, marker='D', color='#aeb6bf', alpha=0.35, depthshade=False, zorder=3,
    )

    # 4. 3D-Pareto single models + vertical drop-lines
    for key, row in pf_s.iterrows():
        xv, yv, zv = float(row['thermo']), float(row['dom']), float(row['func3'])
        ax3d.plot([xv, xv], [yv, yv], [z_floor, zv], color='#666666', lw=0.7, ls=':', alpha=0.55)
        ax3d.scatter(
            [xv], [yv], [zv], s=66, marker=MODALITY_MARKER[key], color=_model_color(key),
            edgecolors='#111111' if key != 'ESM-MSR' else '#ffffff', linewidths=0.95,
            depthshade=False, zorder=9,
        )

    # 5. 3D-Pareto pairwise models (corner & balanced-knee highlighted) + subtle vertical drop-lines on apexes
    apex_keys = {
        'ESM-MSR__MutateEverything': ('ESM-MSR +\nMutate Everything', (0.022, -0.020, 0.008), 'left'),
        'ProteinMPNN__ESM-MSR σ=0.5': ('ProteinMPNN +\nESM-MSR σ = 0.5', (-0.018, 0.020, 0.016), 'right'),
        'ProSST__ESM-MSR σ=0.5': ('ProSST +\nESM-MSR σ = 0.5', (-0.022, 0.008, 0.020), 'right'),
        'ProSST__ESM-MSR': ('ProSST + ESM-MSR\n(balanced knee)', (0.018, 0.008, 0.020), 'left'),
    }
    for key, row in pf_p.iterrows():
        xv, yv, zv = float(row['thermo']), float(row['dom']), float(row['func3'])
        is_apex = key in apex_keys
        if is_apex:
            ax3d.plot([xv, xv], [yv, yv], [z_floor, zv], color='#b03a2e', lw=0.75, ls=':', alpha=0.50)
        ax3d.scatter(
            [xv], [yv], [zv], s=72 if is_apex else 46, marker='D',
            color='#c0392b' if is_apex else '#e67e22',
            edgecolors='#111111' if is_apex else '#6e2c00', linewidths=0.95 if is_apex else 0.7,
            depthshade=False, zorder=11 if is_apex else 10,
        )
        if is_apex:
            lbl, (dx, dy, dz), ha = apex_keys[key]
            ax3d.text(
                xv + dx, yv + dy, zv + dz, lbl,
                fontsize=6.9, fontweight='bold', color='#7b241c', ha=ha, va='center',
                bbox=dict(fc='white', ec='none', alpha=0.78, pad=0.3),
            )

    # Compact labels for the 3 single-model 3D Pareto points
    s_offsets = {
        'ProSST': ('ProSST', (-0.016, -0.010, 0.012), 'right'),
        'ESM-MSR σ=0.5': ('ESM-MSR σ = 0.5', (0.002, 0.006, -0.044), 'center'),
        'ESM-MSR': ('ESM-MSR', (0.018, -0.016, -0.022), 'left'),
    }
    for skey, (lbl, (dx, dy, dz), ha) in s_offsets.items():
        r = sdf.loc[skey]
        ax3d.text(
            float(r['thermo']) + dx, float(r['dom']) + dy, float(r['func3']) + dz, lbl,
            fontsize=6.9, fontweight='bold', color=_model_color(skey), ha=ha, va='center',
            bbox=dict(fc='white', ec='none', alpha=0.76, pad=0.25),
        )

    ax3d.set_xlabel('External thermostability ρ', fontsize=8.4, labelpad=6)
    ax3d.set_ylabel('Held-out Domainome ρ', fontsize=8.4, labelpad=6)
    ax3d.set_zlabel('PGym Functional-3 ρ', fontsize=8.4, labelpad=4)
    ax3d.set_xlim(0.39, 0.70)
    ax3d.set_ylim(0.425, 0.605)
    ax3d.set_zlim(z_floor, 0.485)
    ax3d.tick_params(axis='both', which='major', labelsize=7.5, pad=1)
    ax3d.tick_params(axis='z', which='major', labelsize=7.5, pad=2)
    ax3d.view_init(elev=23, azim=-128)
    ax3d.text2D(0.02, 0.99, panel_letter, transform=ax3d.transAxes, fontsize=13.0, fontweight='bold', va='top', ha='left')


def render_3obj_figure(
    sdf: pd.DataFrame,
    pdf: pd.DataFrame,
    *,
    bundle: dict,
    out_dir: Path,
) -> tuple[Path, Path, Path, Path]:
    fig = plt.figure(figsize=(13.4, 10.6), dpi=300)
    gs = fig.add_gridspec(2, 2, left=0.068, right=0.975, top=0.915, bottom=0.065, wspace=0.24, hspace=0.26)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1], projection='3d')

    # Panel a: External Thermostability vs. ProteinGym Functional-3
    _draw_2d_projection(
        ax_a, sdf, pdf,
        xcol='thermo', ycol='func3', pf_col='pareto_tf',
        xlabel="External thermostability: pooled Spearman's ρ (8 sets, n = 9,410)",
        ylabel="ProteinGym Functional-3: macro Spearman's ρ\n(Activity [38], Binding [13], Org. fitness [70])",
        xlim=(0.335, 0.775), ylim=(0.312, 0.525),
        pair_labels={
            'ProSST__ESM-MSR σ=0.5': ('ProSST +\nESM-MSR σ = 0.5', (0.506, 0.490), 'right', 'bottom'),
            'ProSST__ESM-MSR': ('ProSST + ESM-MSR', (0.592, 0.503), 'center', 'bottom'),
            'ProSST__MutateEverything': ('ProSST +\nMutate Everything', (0.654, 0.482), 'left', 'bottom'),
            'ESM3-small-open__MutateEverything': ('ESM3-small-open +\nMutate Everything', (0.530, 0.432), 'right', 'bottom'),
            'ESM-MSR σ=0.5__MutateEverything': ('ESM-MSR σ = 0.5 +\nMutate Everything', (0.674, 0.448), 'left', 'center'),
            'ESM-MSR__MutateEverything': ('ESM-MSR +\nMutate Everything', (0.690, 0.402), 'left', 'center'),
        },
        single_labels={
            'ProSST': ('ProSST', (0.411, 0.453), 'center', 'bottom'),
            'ESM3-small-open': ('ESM3-small-open', (0.418, 0.386), 'center', 'top'),
            'ESM-MSR σ=0.5': ('ESM-MSR σ = 0.5', (0.524, 0.404), 'right', 'top'),
            'ESM-MSR': ('ESM-MSR', (0.649, 0.376), 'center', 'top'),
            'MutateEverything': ('Mutate Everything', (0.662, 0.346), 'left', 'center'),
            'SPURS': ('SPURS', (0.556, 0.348), 'right', 'center'),
            'ThermoMPNN': ('ThermoMPNN', (0.618, 0.322), 'left', 'top'),
            'ProteinMPNN': ('ProteinMPNN', (0.458, 0.319), 'center', 'top'),
        },
        panel_letter='a',
    )

    # Panel b: External Thermostability vs. Held-out Domainome
    _draw_2d_projection(
        ax_b, sdf, pdf,
        xcol='thermo', ycol='dom', pf_col='pareto_td',
        xlabel="External thermostability: pooled Spearman's ρ (8 sets, n = 9,410)",
        ylabel="Held-out Domainome: mean per-domain Spearman's ρ\n(436 unseen domains, n = 451,569)",
        xlim=(0.355, 0.775), ylim=(0.418, 0.625),
        pair_labels={
            'ProteinMPNN__ESM-MSR σ=0.5': ('ProteinMPNN +\nESM-MSR σ = 0.5', (0.540, 0.606), 'right', 'bottom'),
            'ProteinMPNN__ESM-MSR': ('ProteinMPNN + ESM-MSR', (0.638, 0.606), 'left', 'bottom'),
            'ESM-MSR σ=0.5__MutateEverything': ('ESM-MSR σ = 0.5 +\nMutate Everything', (0.674, 0.576), 'left', 'center'),
            'ESM-MSR__MutateEverything': ('ESM-MSR +\nMutate Everything', (0.690, 0.538), 'left', 'center'),
            'ProSST__ESM-MSR': ('ProSST + ESM-MSR', (0.616, 0.519), 'left', 'top'),
        },
        single_labels={
            'ProSST': ('ProSST', (0.398, 0.514), 'right', 'top'),
            'ProteinMPNN': ('ProteinMPNN', (0.456, 0.526), 'center', 'top'),
            'ESM3-small-open': ('ESM3-small-open', (0.418, 0.580), 'center', 'bottom'),
            'ESM-MSR σ=0.5': ('ESM-MSR σ = 0.5', (0.530, 0.548), 'right', 'top'),
            'ESM-MSR': ('ESM-MSR', (0.676, 0.502), 'left', 'top'),
            'MutateEverything': ('Mutate Everything', (0.662, 0.482), 'left', 'top'),
            'SPURS': ('SPURS', (0.556, 0.476), 'right', 'center'),
            'ThermoMPNN': ('ThermoMPNN', (0.616, 0.435), 'left', 'center'),
        },
        panel_letter='b',
    )

    # Panel c: Held-out Domainome vs. ProteinGym Functional-3
    _draw_2d_projection(
        ax_c, sdf, pdf,
        xcol='dom', ycol='func3', pf_col='pareto_df',
        xlabel="Held-out Domainome: mean per-domain Spearman's ρ (436 domains)",
        ylabel="ProteinGym Functional-3: macro Spearman's ρ\n(Activity [38], Binding [13], Org. fitness [70])",
        xlim=(0.422, 0.640), ylim=(0.312, 0.518),
        pair_labels={
            'ProSST__ESM-MSR σ=0.5': ('ProSST + ESM-MSR σ = 0.5', (0.556, 0.494), 'right', 'bottom'),
            'ProSST__ProteinMPNN': ('ProSST + ProteinMPNN', (0.588, 0.464), 'left', 'bottom'),
            'ESM3-small-open__ESM-MSR': ('ESM3-small-open +\nESM-MSR', (0.594, 0.434), 'left', 'center'),
            'ProteinMPNN__ESM-MSR σ=0.5': ('ProteinMPNN +\nESM-MSR σ = 0.5', (0.600, 0.396), 'left', 'center'),
            'ProSST__ESM-MSR': ('ProSST + ESM-MSR', (0.525, 0.464), 'right', 'center'),
            'ESM-MSR__MutateEverything': ('ESM-MSR + Mutate Ev.', (0.516, 0.392), 'right', 'center'),
        },
        single_labels={
            'ProSST': ('ProSST', (0.504, 0.438), 'right', 'center'),
            'ESM3-small-open': ('ESM3-small-open', (0.554, 0.376), 'right', 'top'),
            'ESM-MSR σ=0.5': ('ESM-MSR σ = 0.5', (0.562, 0.354), 'left', 'top'),
            'ESM-MSR': ('ESM-MSR', (0.526, 0.366), 'right', 'top'),
            'MutateEverything': ('Mutate Everything', (0.494, 0.356), 'right', 'bottom'),
            'SPURS': ('SPURS', (0.470, 0.336), 'right', 'top'),
            'ProteinMPNN': ('ProteinMPNN', (0.552, 0.326), 'left', 'center'),
            'ThermoMPNN': ('ThermoMPNN', (0.448, 0.326), 'left', 'center'),
        },
        panel_letter='c',
    )

    # Panel d: 3D Pareto surface
    _draw_3d_surface(ax_d, sdf, pdf, panel_letter='d')

    # Shared clean top legend above panels (zero overlap with data!)
    n_s3d = int(sdf['pareto_3d'].sum())
    n_p3d = int(pdf['pareto_3d'].sum())
    n_dom = int((~pdf['pareto_3d']).sum())
    legend_handles = [
        Line2D([0], [0], color='#b03a2e', lw=2.0, ls='-', label='2-way 2D marginal Pareto frontier'),
        Line2D([0], [0], color='#333333', lw=1.55, ls='--', label=f'Single-model Pareto frontier ({n_s3d} of {len(sdf)} in 3D)'),
        Line2D([0], [0], marker='D', color='none', markerfacecolor='#c0392b', markeredgecolor='#111111', markeredgewidth=0.9, markersize=6.8, label=f'3D-Pareto 2-way pair (on 2D edge; {n_p3d} of {len(pdf)} total)'),
        Line2D([0], [0], marker='D', color='none', markerfacecolor='#e67e22', markeredgecolor='#6e2c00', markeredgewidth=0.75, markersize=6.2, label='3D-Pareto 2-way pair (interior in 2D)'),
        Line2D([0], [0], marker='D', color='none', markerfacecolor='#aeb6bf', markeredgecolor='none', markersize=5.6, alpha=0.65, label=f'Dominated 2-way pair ({n_dom} of {len(pdf)})'),
        Line2D([0], [0], marker='s', color='none', markerfacecolor='#444444', markeredgecolor='none', markersize=6.2, label='Single model (no MSA; △ = MSA)'),
    ]
    fig.legend(
        handles=legend_handles, loc='upper center', bbox_to_anchor=(0.52, 0.992),
        ncol=3, frameon=True, facecolor='white', edgecolor='#d5d8dc', framealpha=0.96,
        fontsize=8.2, handlelength=2.0, columnspacing=1.35, borderpad=0.5,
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
    sd_p = pdf.reset_index().rename(columns={'pair_key': 'key'}).assign(kind='pairwise')
    sd_all = pd.concat([sd_s, sd_p], ignore_index=True, sort=False)
    sd_path = sd_dir / '_pareto_3obj_thermo_dom_func3_sourcedata.csv'
    atomic_to_csv(sd_all, sd_path, index=False, float_format='%.5f')

    s_pf = sdf[sdf['pareto_3d']].sort_values('thermo', ascending=False)
    p_pf = pdf[pdf['pareto_3d']].sort_values('mean3', ascending=False)
    s_lines = '\n'.join(
        f"  - {r['label']:20s}: Thermo = {r['thermo']:.4f} [{r['thermo_lo']:.4f}, {r['thermo_hi']:.4f}], "
        f"Domainome = {r['dom']:.4f} [{r['dom_lo']:.4f}, {r['dom_hi']:.4f}], "
        f"Func-3 = {r['func3']:.4f} [{r['func3_lo']:.4f}, {r['func3_hi']:.4f}] (3-obj mean = {r['mean3']:.4f})"
        for _, r in s_pf.iterrows()
    )
    p_lines = '\n'.join(
        f"  - {r['label']:34s}: Thermo = {r['thermo']:.4f}, Domainome = {r['dom']:.4f}, "
        f"Func-3 = {r['func3']:.4f} (3-obj mean = {r['mean3']:.4f})"
        for _, r in p_pf.iterrows()
    )
    th, dm, f3 = bundle['thermo'], bundle['domainome'], bundle['func3']
    ann_text = f"""Figure: Three-objective Pareto frontier across external thermostability, held-out Domainome abundance, and ProteinGym Functional-3 (clean models and 2-way Val-SD ensembles)

Overview:
  Four-panel visualization of the 3-objective trade-off between physical thermostability
  (external ddG datasets), cellular protein abundance (held-out Domainome), and non-stability
  functional fitness (ProteinGym Functional-3: Activity, Binding, Organismal fitness) across all
  8 clean canonical models with full 3-benchmark coverage and all C(8, 2) = 28 clean equal-weight
  2-way SD-standardized ensembles (every model rescaled by its Homology-Restricted MegaScale
  validation set mean/SD so both constituents predict on the exact same kcal/mol standard deviation
  scale, with zero test-set leakage). All thermostability-leaked models (GeoDDG-3D, ESM3ΔG,
  ESMtherm, IFUM, DDGemb, DDMut) are excluded, as is Rosetta (not evaluated on Domainome).

Panels:
  a. 2D orthogonal projection: External thermostability vs. ProteinGym Functional-3.
  b. 2D orthogonal projection: External thermostability vs. Held-out Domainome.
  c. 2D orthogonal projection: Held-out Domainome vs. ProteinGym Functional-3.
  d. 3D Pareto surface comparing the {len(s_pf)}-point single-model 3D Pareto hull (dashed grey
     triangle) against the triangulated {len(p_pf)}-point pairwise 2-way 3D Pareto surface (red
     surface), which strictly dominates every single model in 3D space.

Benchmark & Uncertainty Definitions (B = {bundle['B']:,} bootstrap replicates):
  - External thermostability: pooled & deduplicated Spearman's ρ across 8 main-text datasets
    (Ssym, S461, K2369, S783, S2648, Q3421, S8754, PTMUL; n = {th['n_variants']:,} unique
    mutations across {th['n_clusters']} protein clusters); 95% joint [cluster x seed] CIs.
  - Held-out Domainome: mean per-domain Spearman's ρ across {dm['n_domains']} unseen domains
    (n = {dm['n_variants']:,} uncensored singles); 95% joint [domain x seed] CIs.
  - ProteinGym Functional-3: 3-category macro-average Spearman's ρ across {f3['n_assays']} unseen
    functional assays ({f3['n_units']} unique (UniProt_ID, Selection Type) units: Activity [38],
    Binding [13], Organismal fitness [70]; Stability and Expression excluded); 95% joint
    category-stratified [(UniProt_ID, Selection Type) x seed] CIs.

Single-Model 3D Pareto Frontier ({len(s_pf)} of 8 clean models — all other single models strictly 3D-dominated):
{s_lines}

Pairwise 2-Way 3D Pareto Frontier ({len(p_pf)} of 28 clean pairs — 0 of 8 single models survive the joint 3D frontier; sorted by 3-objective mean ρ):
{p_lines}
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

    p_png, p_pdf, p_ann, p_sd = render_3obj_figure(sdf, pdf, bundle=bundle, out_dir=out_dir)
    print(f'\nWrote 3-objective Pareto figure: {p_png}')
    print(f'Wrote companion annotation: {p_ann}')
    print(f'Wrote source data: {p_sd}')


if __name__ == '__main__':
    main()
