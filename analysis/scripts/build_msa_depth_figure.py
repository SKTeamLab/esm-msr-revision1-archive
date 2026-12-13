#!/usr/bin/env python3
"""Build the three MSA-depth supplementary figures (split from the original combined `_msa_depth`),
using exact OpenFold `num_alignments` (unique aligned sequences) from the MSAs generated for
Mutate Everything across all 16 benchmark datasets:

  1. `_msa_depth_distributions.{png,pdf}` (panels a–b):
     - a. MSA aligned sequences across the external thermostability benchmarks.
     - b. MSA aligned sequences across Homology-Restricted MegaScale splits & 4 held-out benchmarks.
  2. `_msa_depth_thermostability.{png,pdf}` (2x4 grid):
     - Per-protein Spearman's rho vs MSA aligned sequences across all 12 external thermostability
       sets (proteins with >= 5 mutations, exact twin of `_sequence_length` Panel c).
  3. `_msa_depth_mgnify_rocklin.{png,pdf}` (panels a–b):
     - a. Per-scaffold Spearman's rho (95% scaffold x seed bootstrap CIs) across the full
          4-order-of-magnitude MSA-depth spectrum on held-out Rocklin de novo (N=1) and MGnify
          (5 depth strata).
     - b. Paired advantage Δρ (ESM-MSR minus Mutate Everything, ThermoMPNN, and SPURS; 95% paired
          CIs) across those same MSA-depth strata, isolating the MSA-dependency penalty on orphan /
          shallow-MSA proteins.

Usage:
    PYTHONPATH=src:analysis:. python analysis/scripts/build_msa_depth_figure.py --B 1000
    PYTHONPATH=src:analysis:. python analysis/scripts/build_msa_depth_figure.py --from-cache
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

from audits.homology_and_splits.active_builders import set_overlap_matrix as som
from msr_analysis import heldout
from msr_analysis import models as M
from msr_analysis import style
from msr_analysis.boot import ci as boot_ci
from msr_analysis.registry import EXT13 as EXT12
from msr_analysis.data import load_frame
from msr_analysis.paths import (
    ESM3_ZS_CATALOG_CAL,
    FINAL_MGNIFY,
    MSR_ROOT,
    REFERENCE,
    TASKS,
    atomic_to_csv,
    atomic_write_text,
    results_dir,
)
from pipelines import p04_mgnify_rocklin as p04
from pipelines.p08_calibration_length import DEPLOYED_LEN_MODELS, MIN_PROT_N, _deployed_preds_for_frame

ME_DATA_ROOT = MSR_ROOT / 'baselines' / 'retrained' / 'mutate_everything' / 'data'
MGNIFY_DEPTH_CSV = REFERENCE / 'me_mgnify_rocklin_openfold_depths.csv.gz'
LOCAL_MSA_CACHE = REFERENCE / 'me_local_openfold_depths.csv'

ME_LOCAL_SUBS = (
    'external_test_feb',
    'additional_test_march',
    'm1261',
    's461',
    'oct06_capped_allbl',
    'domainome_oct06',
    'pgym_oct06',
)

DS_TO_ME = {
    'ssym': ('external_test_feb',),
    'ptmul': ('external_test_feb',),
    'ptmuld': ('external_test_feb',),
    'm1261': ('m1261',),
    's461': ('s461',),
    'k2369': ('external_test_feb', 'additional_test_march'),
    'k3822': ('external_test_feb', 'additional_test_march'),
    'q3421': ('external_test_feb',),
    's669': ('external_test_feb',),
    's571': ('additional_test_march', 'external_test_feb'),
    's783': ('additional_test_march', 'external_test_feb'),
    's2648': ('additional_test_march', 'external_test_feb'),
    's8754': ('additional_test_march', 'external_test_feb'),
    'train': ('oct06_capped_allbl',),
    'val': ('oct06_capped_allbl',),
    'test': ('oct06_capped_allbl',),
    'ProteinGym': ('pgym_oct06',),
    'Domainome': ('domainome_oct06',),
}

_TRANS = str.maketrans('', '', 'abcdefghijklmnopqrstuvwxyz\r\n \t')


def _count_a3m_one(args: tuple[str, Path]) -> tuple[str, str, int, int, str]:
    """Count OpenFold `num_alignments` (unique aligned sequences after stripping lowercase insertions)."""
    sub, p = args
    seen: set[str] = set()
    n_raw = 0
    buf: list[str] = []
    in_seq = False
    first = True
    qseq = ''
    with open(p, 'r', errors='ignore') as fh:
        for ln in fh:
            if not ln or ln[0] == '#':
                continue
            if ln[0] == '>':
                if in_seq:
                    s = ''.join(buf).translate(_TRANS)
                    if first:
                        qseq = s
                        first = False
                    seen.add(s)
                    buf = []
                n_raw += 1
                in_seq = True
            elif in_seq:
                buf.append(ln)
    if in_seq:
        s = ''.join(buf).translate(_TRANS)
        if first:
            qseq = s
        seen.add(s)
    return sub, p.stem, len(seen), n_raw, qseq


def load_local_me_depths(refresh: bool = False) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, int]]]:
    """Load or build exact OpenFold `num_alignments` for all local Mutate Everything `.a3m` files."""
    if LOCAL_MSA_CACHE.exists() and not refresh:
        df = pd.read_csv(LOCAL_MSA_CACHE)
    else:
        jobs = [(sub, p) for sub in ME_LOCAL_SUBS for p in sorted((ME_DATA_ROOT / sub / 'msa').glob('*/*.a3m'))]
        with ProcessPoolExecutor(max_workers=12) as ex:
            rows = list(ex.map(_count_a3m_one, jobs, chunksize=20))
        df = pd.DataFrame(rows, columns=['subset', 'stem', 'num_alignments', 'n_raw_headers', 'query_seq'])
        atomic_to_csv(df, LOCAL_MSA_CACHE, index=False)

    by_name: dict[str, dict[str, int]] = {s: {} for s in ME_LOCAL_SUBS}
    by_seq: dict[str, dict[str, int]] = {s: {} for s in ME_LOCAL_SUBS}
    for sub, stem, n_u, qseq in zip(df['subset'], df['stem'], df['num_alignments'], df['query_seq']):
        if sub in by_name:
            by_name[sub][str(stem)] = int(n_u)
            if isinstance(qseq, str) and qseq:
                by_seq[sub][qseq] = int(n_u)
    return by_name, by_seq


def load_mgnify_rocklin_depths() -> tuple[dict[str, int], dict[str, float]]:
    """Load exact OpenFold `num_alignments` for all 181,367 MGnify + Rocklin de novo MSAs."""
    df = pd.read_csv(MGNIFY_DEPTH_CSV)
    exact = dict(zip(df['item_id'].astype(str), df['num_alignments'].astype(int)))
    # Prefix fallback for mutated-backbone MGnify scaffolds (e.g., rocklin_batch2_10029_N63I -> rocklin_batch2_10029)
    mut_mask = df['item_id'].astype(str).str.count('_') >= 3
    sub_m = df[mut_mask & ~df['item_id'].astype(str).str.startswith('design_id_')].copy()
    sub_m['base'] = sub_m['item_id'].astype(str).str.rsplit('_', n=1).str[0]
    prefix_med = sub_m.groupby('base')['num_alignments'].median().to_dict()
    return exact, prefix_med


def _fmt_num(v: float) -> str:
    iv = int(round(v))
    if iv >= 100_000:
        return f'{iv / 1000:.0f}k'
    if iv >= 10_000:
        return f'{iv / 1000:.1f}k'
    return f'{iv:,}'


def _boot_strata_and_deltas(
    wt_ids: np.ndarray,
    strata: np.ndarray,
    per_wt_rhos: dict[str, np.ndarray],  # model -> (n_seeds, n_wts)
    strata_order: list[str],
    B: int = 100,
    seed: int = 20261,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Joint [scaffold x seed] bootstrap for per-stratum mean Spearman's rho and paired ESM-MSR deltas."""
    rng = np.random.default_rng(seed)
    models = list(per_wt_rhos.keys())
    seed_w3 = rng.multinomial(3, [1.0 / 3.0] * 3, size=B).astype(float) / 3.0

    stratum_rows = []
    delta_rows = []
    comparators = [m for m in ('Mutate Everything', 'SPURS', 'ThermoMPNN') if m in per_wt_rhos]

    for st in strata_order:
        mask = (strata == st)
        idx = np.flatnonzero(mask)
        n_st = len(idx)
        if n_st == 0:
            continue
        w_scaf = rng.multinomial(n_st, np.full(n_st, 1.0 / n_st), size=B).astype(float)  # (B, n_st)

        reps_by_m: dict[str, np.ndarray] = {}
        pt_by_m: dict[str, float] = {}
        for m in models:
            arr = per_wt_rhos[m][:, idx]  # (n_s, n_st)
            ns = arr.shape[0]
            seed_means = np.empty((B, ns), dtype=float)
            pt_seeds = []
            for s in range(ns):
                v = arr[s]
                ok = np.isfinite(v)
                pt_seeds.append(float(np.mean(v[ok])) if ok.any() else np.nan)
                if ok.all():
                    seed_means[:, s] = (w_scaf @ v) / n_st
                else:
                    w_ok = w_scaf[:, ok]
                    denom = np.maximum(w_ok.sum(axis=1), 1.0)
                    seed_means[:, s] = (w_ok @ v[ok]) / denom
            reps = np.sum(seed_means * seed_w3, axis=1) if ns == 3 else seed_means.mean(axis=1)
            pt = float(np.nanmean(pt_seeds))
            lo, hi = boot_ci(reps)
            reps_by_m[m] = reps
            pt_by_m[m] = pt
            stratum_rows.append(dict(stratum=st, n_scaffolds=n_st, model=m, rho=pt, lo=lo, hi=hi))

        for comp in comparators:
            diff_reps = reps_by_m['ESM-MSR'] - reps_by_m[comp]
            d_pt = pt_by_m['ESM-MSR'] - pt_by_m[comp]
            d_lo, d_hi = boot_ci(diff_reps)
            fin = diff_reps[np.isfinite(diff_reps)]
            p_one = float((np.sum(fin <= 0.0) + 1) / (len(fin) + 1)) if len(fin) else np.nan
            delta_rows.append(dict(
                stratum=st, n_scaffolds=n_st, comparator=comp,
                delta=d_pt, lo=d_lo, hi=d_hi, p_one_sided=p_one,
            ))

    return pd.DataFrame(stratum_rows), pd.DataFrame(delta_rows)


def compute_mgnify_rocklin_strata(
    mg_exact: dict[str, int],
    B: int = 100,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute per-scaffold Spearman's rho on held-out Rocklin (N=1) and MGnify across 5 MSA-depth bins."""
    # 1. Load held-out scorable Rocklin de novo & MGnify
    sources_data = []
    for src_tag, run_sub, ho_key, bl_src in (
        ('rocklin', 'rdenovo', 'rocklin_denovo', 'rocklin_denovo'),
        ('mgnify', 'all', 'mgnify', 'mgnify'),
    ):
        dfs = [
            pd.read_csv(
                FINAL_MGNIFY / 'FINAL_p0' / f's{s}' / run_sub / 'predictions.csv.gz',
                usecols=['uid', 'code_wt', 'n_mut', 'ddG_ML', 'in_range_1_5', 'wt_lora_pred', 'combined_pred'],
                low_memory=False,
            )
            for s in (1, 2, 3)
        ]
        base = dfs[0][['uid', 'code_wt', 'n_mut', 'ddG_ML', 'in_range_1_5']].copy()
        keep = heldout.keep_ids(ho_key)
        mask = base['in_range_1_5'].astype(bool) & base['code_wt'].astype(str).isin(keep)
        vc = base.loc[mask, 'code_wt'].astype(str).value_counts()
        scorable = set(vc[vc >= 10].index)
        mask = mask & base['code_wt'].astype(str).isin(scorable)
        idx = np.flatnonzero(mask.to_numpy())
        sp = base.iloc[idx].reset_index(drop=True)
        y = sp['ddG_ML'].to_numpy(float)
        wts = sp['code_wt'].astype(str).to_numpy()
        uid_arr = sp['uid'].astype(str).to_numpy()
        uid_s = sp['uid'].astype(str)

        preds_map: dict[str, np.ndarray] = {}
        preds_map['ESM-MSR'] = np.vstack([d['combined_pred'].to_numpy(float)[idx] for d in dfs])

        # Mutate Everything Stage 2 (3 seeds)
        me_a = []
        for sd in (1, 2, 3):
            if src_tag == 'rocklin':
                a = p04._read_me_rocklin(sd, uid_arr)
            else:
                a, _ = p04._read_me_mgnify(sd, uid_arr)
            if a is not None:
                me_a.append(a)
        if me_a:
            preds_map['Mutate Everything'] = np.vstack(me_a)

        # SPURS, ThermoMPNN, ProteinMPNN, ProSST
        for name, (tpl, col, seeds, _) in p04.BASELINES_CFG.items():
            arrs = []
            for sd in seeds:
                s_map = p04._read_chunks(tpl, sd, bl_src, col)
                if s_map is not None and len(s_map) > 0:
                    arrs.append(uid_s.map(s_map).to_numpy(float))
            if arrs:
                preds_map[name] = np.vstack(arrs)

        # ESM3-small-open independent true ZS
        p_e3 = ESM3_ZS_CATALOG_CAL.parent / 'esm3-small-open-true-zs' / 'independent' / 'mgnify' / 'predictions.csv.gz'
        if not p_e3.exists():
            p_e3 = ESM3_ZS_CATALOG_CAL / 'independent' / 'mgnify' / 'predictions.csv.gz'
        if p_e3.exists():
            d3 = pd.read_csv(p_e3, usecols=['uid', 'wt_lora_pred'])
            m3 = d3.drop_duplicates('uid').set_index(d3['uid'].astype(str))['wt_lora_pred']
            preds_map['ESM3-small-open'] = uid_s.map(m3).to_numpy(float)[None, :]

        # GeoDDG-3D
        a_geo = p04._read_harness('geoddg', uid_arr)
        if a_geo is not None:
            preds_map['GeoDDG-3D'] = a_geo[None, :]

        wt_groups = {wt: g.to_numpy() for wt, g in pd.Series(np.arange(len(wts))).groupby(wts)}
        wt_list = sorted(w for w in wt_groups if w in mg_exact)
        depths = np.array([mg_exact[w] for w in wt_list], dtype=float)

        per_wt: dict[str, np.ndarray] = {}
        for m, arr in preds_map.items():
            ns = arr.shape[0]
            mat = np.full((ns, len(wt_list)), np.nan, dtype=float)
            for j, wt in enumerate(wt_list):
                ii = wt_groups[wt]
                yi = y[ii]
                for s in range(ns):
                    ps = arr[s, ii]
                    ok = np.isfinite(ps) & np.isfinite(yi)
                    if ok.sum() >= 10:
                        mat[s, j] = spearmanr(ps[ok], yi[ok])[0]
            per_wt[m] = mat
        sources_data.append((src_tag, np.array(wt_list), depths, per_wt))

    # Combine Rocklin + MGnify into unified strata arrays
    strata_order = [
        'Rocklin*\n(de novo, 1)',
        'MGnify*\n1',
        'MGnify*\n2–10',
        'MGnify*\n11–100',
        'MGnify*\n101–1k',
        'MGnify*\n>1k',
    ]

    all_wts, all_strata, all_depths, all_src = [], [], [], []
    common_models = [
        m for m in ('ESM-MSR', 'Mutate Everything', 'ThermoMPNN', 'SPURS', 'ProSST', 'ProteinMPNN', 'ESM3-small-open', 'GeoDDG-3D')
        if all(m in sd[3] for sd in sources_data)
    ]
    comb_per_wt: dict[str, list[np.ndarray]] = {m: [] for m in common_models}

    for src_tag, wt_arr, depths, per_wt in sources_data:
        if src_tag == 'rocklin':
            st = np.full(len(wt_arr), strata_order[0], dtype=object)
        else:
            st = np.where(
                depths <= 1, strata_order[1],
                np.where(
                    depths <= 10, strata_order[2],
                    np.where(
                        depths <= 100, strata_order[3],
                        np.where(depths <= 1000, strata_order[4], strata_order[5]),
                    ),
                ),
            )
        all_wts.append(wt_arr)
        all_strata.append(st)
        all_depths.append(depths)
        all_src.append(np.full(len(wt_arr), src_tag, dtype=object))
        for m in common_models:
            comb_per_wt[m].append(per_wt[m])

    wts_all = np.concatenate(all_wts)
    strata_all = np.concatenate(all_strata)
    depths_all = np.concatenate(all_depths)
    src_all = np.concatenate(all_src)
    per_wt_all = {m: np.concatenate(comb_per_wt[m], axis=1) for m in common_models}

    df_strata, df_deltas = _boot_strata_and_deltas(wts_all, strata_all, per_wt_all, strata_order, B=B)

    # Also compute overall MGnify Spearman's rho(depth, per-scaffold rho) per model
    mg_mask = (src_all == 'mgnify')
    corr_rows = []
    for m in common_models:
        y_m = np.nanmean(per_wt_all[m][:, mg_mask], axis=0)
        d_m = depths_all[mg_mask]
        ok = np.isfinite(y_m) & np.isfinite(d_m)
        r_val, p_val = spearmanr(d_m[ok], y_m[ok])
        corr_rows.append(dict(model=m, n_scaffolds=int(ok.sum()), spearman_rho=float(r_val), p_value=float(p_val)))
    df_mg_corr = pd.DataFrame(corr_rows)
    return df_strata, df_deltas, df_mg_corr


def build_supp_msa_depth(B: int = 1000, from_cache: bool = False) -> tuple[Path, Path, Path]:
    out_supp = results_dir('supplementary_figs')
    src_dir = out_supp / 'source_data'
    src_dir.mkdir(parents=True, exist_ok=True)
    ann_dir = out_supp / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)

    print('[msa_depth] Loading exact OpenFold MSA depths (local + MGnify/Rocklin)...')
    by_name, by_seq = load_local_me_depths()
    mg_exact, mg_prefix = load_mgnify_rocklin_depths()

    # --- Figure 1 (a–b): exact 16 benchmark sets from set_overlap_matrix.members() ---
    sets, seqs, _pdbs = som.members()
    thermo_order = [
        ('ssym', 'Ssym'),
        ('ptmul', 'PTMUL'),
        ('m1261', 'M1261'),
        ('s461', 'S461†'),
        ('k2369', 'K2369'),
        ('q3421', 'Q3421'),
        ('s571', 'S571'),
        ('s783', 'S783'),
        ('s2648', 'S2648'),
        ('s8754', 'S8754'),
    ]
    other_order = [
        ('train', 'Train'),
        ('val', 'Validation'),
        ('test', 'Test'),
        ('ProteinGym', 'ProteinGym*'),
        ('Domainome', 'Domainome*'),
        ('MGnify', 'MGnify*'),
        ('Rocklin designs', 'Rocklin\ndesigns*'),
    ]

    def _resolve_som_item(ds_key: str, item: str) -> float:
        iid = item.split('::', 1)[1]
        if ds_key in ('MGnify', 'Rocklin designs'):
            if iid in mg_exact:
                return float(mg_exact[iid])
            if iid in mg_prefix:
                return float(mg_prefix[iid])
            return np.nan
        for sub in DS_TO_ME[ds_key]:
            d = by_name[sub]
            if ds_key in ('train', 'val', 'test'):
                if iid in d:
                    return float(d[iid])
                cands = [v for k, v in d.items() if k.startswith(iid + '_')]
                if cands:
                    return float(np.median(cands))
            elif ds_key == 'Domainome':
                for c in (iid + 'A', iid):
                    if c in d:
                        return float(d[c])
            elif ds_key == 'ProteinGym':
                parts = iid.split('_')
                for k in range(len(parts), 0, -1):
                    c = '_'.join(parts[:k])
                    if c in d:
                        return float(d[c])
            else:
                core = iid[5:] if iid.startswith('test_') else iid
                parts = core.split('_')
                cands = [core.replace('_', ''), core]
                if len(parts) >= 2:
                    cands.extend([parts[0] + parts[1], parts[0].upper() + parts[1].upper()])
                for c in cands:
                    if c in d:
                        return float(d[c])
        q = seqs[item].upper()
        for sub in list(DS_TO_ME[ds_key]) + list(ME_LOCAL_SUBS):
            if q in by_seq[sub]:
                return float(by_seq[sub][q])
        return np.nan

    depths_by_key: dict[str, np.ndarray] = {}
    summary_rows = []
    for panel_tag, group_list in (('a_thermostability', thermo_order), ('b_splits_and_benchmarks', other_order)):
        for ds_key, disp in group_list:
            raw = np.array([_resolve_som_item(ds_key, k) for k in sets[ds_key]], dtype=float)
            arr = raw[np.isfinite(raw)]
            depths_by_key[ds_key] = arr
            q25, med, q75 = np.percentile(arr, [25, 50, 75])
            summary_rows.append(dict(
                panel=panel_tag, dataset=ds_key, label=disp.replace('\n', ' '),
                n_total=int(len(raw)), n_matched=int(len(arr)),
                median=float(med), q25=float(q25), q75=float(q75),
                min=int(arr.min()), max=int(arr.max()),
                n_eq_1=int((arr == 1).sum()), n_le_10=int((arr <= 10).sum()),
            ))
    df_sum = pd.DataFrame(summary_rows)
    if not from_cache:
        atomic_to_csv(df_sum, src_dir / '_msa_depth_distribution_summary.csv', index=False, float_format='%.1f')

    # --- Figure 2: all EXT12 per-protein Spearman's rho vs MSA depth (exact twin of `_sequence_length` Panel c) ---
    p_ext12_csv = src_dir / '_msa_depth_ext12_per_protein.csv'
    p_bins_csv = src_dir / '_msa_depth_mgnify_rocklin_bins.csv'
    p_deltas_csv = src_dir / '_msa_depth_mgnify_rocklin_deltas.csv'
    p_corr_csv = src_dir / '_msa_depth_mgnify_correlations.csv'

    if from_cache and p_ext12_csv.exists():
        print(f'[msa_depth] Loading cached EXT12 per-protein data from {p_ext12_csv.name}...')
        D_c = pd.read_csv(p_ext12_csv)
    else:
        print('[msa_depth] Computing EXT12 8-model per-protein Spearman rho vs MSA depth...')
        frames_ext = {ds: load_frame(ds) for ds in EXT12}
        cl_depth: dict[str, dict[str, float]] = {}
        for ds in EXT12:
            t = pd.read_csv(TASKS / f'{ds}.csv.gz')
            fr = frames_ext[ds]
            sp = fr.spine
            code_col = 'wt_code' if 'wt_code' in t.columns else 'code'
            t_sub = t[['row_id', code_col, 'chain']].drop_duplicates('row_id').rename(columns={code_col: 't_code', 'chain': 't_chain'})
            m_df = sp[['row_id', 'cluster']].merge(t_sub, on='row_id', how='left')
            dmap: dict[str, float] = {}
            for cl, g in m_df.groupby('cluster'):
                c = str(g['t_code'].iloc[0]).strip()
                ch = str(g['t_chain'].iloc[0]).strip() if pd.notna(g['t_chain'].iloc[0]) else ''
                val = np.nan
                for src in list(DS_TO_ME[ds]) + ['external_test_feb', 'additional_test_march', 's461']:
                    d = by_name[src]
                    for cand in (f'{c}{ch}', f'{c.upper()}{ch.upper()}', c, c.upper()):
                        if cand in d:
                            val = float(d[cand])
                            break
                    if np.isfinite(val):
                        break
                dmap[cl] = val
            cl_depth[ds] = dmap

        rows_c = []
        for s_key, m_key, label, _col, _grp in DEPLOYED_LEN_MODELS:
            key_tag = s_key if s_key == m_key else f'{s_key}|{m_key}'
            for ds in EXT12:
                fr = frames_ext[ds]
                preds = _deployed_preds_for_frame(fr, s_key, m_key)
                if preds is None:
                    continue
                sp = fr.spine
                y = sp['y'].to_numpy(float)
                ok = sp['use'].to_numpy(bool) & np.isfinite(y) & np.isfinite(preds).all(axis=0)
                n_mut = sp['n_mut'].to_numpy()
                idx = np.flatnonzero(ok)
                cl = sp['cluster'].to_numpy()[idx]
                for c_nm in pd.unique(cl):
                    m_idx = idx[cl == c_nm]
                    if len(m_idx) < MIN_PROT_N:
                        continue
                    depth = cl_depth[ds].get(c_nm, np.nan)
                    if not np.isfinite(depth):
                        continue
                    rhos = [spearmanr(p[m_idx], y[m_idx])[0] for p in preds]
                    rho_val = float(np.nanmean(rhos))
                    if not np.isfinite(rho_val):
                        continue
                    rows_c.append(dict(
                        model=label, key=key_tag, dataset=ds, cluster=c_nm,
                        num_alignments=depth, n=len(m_idx), rho=rho_val,
                        has_multi=bool((n_mut[m_idx] > 1).any()),
                    ))
        D_c = pd.DataFrame(rows_c)
        atomic_to_csv(D_c, p_ext12_csv, index=False, float_format='%.4f')

    # --- Figure 3 (a–b): Rocklin de novo + MGnify held-out across 6 MSA-depth strata ---
    if from_cache and p_bins_csv.exists() and p_deltas_csv.exists() and p_corr_csv.exists():
        print('[msa_depth] Loading cached Rocklin + MGnify MSA-depth strata CSVs...')
        df_strata = pd.read_csv(p_bins_csv)
        df_deltas = pd.read_csv(p_deltas_csv)
        df_mg_corr = pd.read_csv(p_corr_csv)
    else:
        print(f'[msa_depth] Computing Rocklin + MGnify strata (B={B})...')
        df_strata, df_deltas, df_mg_corr = compute_mgnify_rocklin_strata(mg_exact, B=B)
        atomic_to_csv(df_strata, p_bins_csv, index=False, float_format='%.5f')
        atomic_to_csv(df_deltas, p_deltas_csv, index=False, float_format='%.5f')
        atomic_to_csv(df_mg_corr, p_corr_csv, index=False, float_format='%.5f')

    # =========================================================================
    # FIGURE 1: Benchmark MSA depth distributions (original Row 1: Panels a–b)
    # =========================================================================
    fig1 = plt.figure(figsize=(15.0, 5.1), facecolor='white')
    gs_top = fig1.add_gridspec(1, 2, width_ratios=[len(thermo_order), len(other_order)], wspace=0.055)
    ax_a = fig1.add_subplot(gs_top[0, 0])
    ax_b = fig1.add_subplot(gs_top[0, 1], sharey=ax_a)

    rng = np.random.default_rng(7)
    ylo, yhi = 0.52, 4.5e6

    def _plot_group(ax, items: list[tuple[str, str]], color_fn, title_txt: str) -> None:
        style.band_axis(ax, len(items))
        for i, (ds_key, _disp) in enumerate(items):
            arr = depths_by_key[ds_key]
            col = color_fn(ds_key)
            pts = rng.choice(arr, 1800, replace=False) if len(arr) > 2500 else arr
            jit = rng.uniform(-0.28, 0.28, size=len(pts))
            ax.scatter(
                i + jit, pts, s=6.5 if len(pts) < 600 else 3.5, color=col,
                alpha=0.52 if len(pts) < 600 else 0.22, lw=0, zorder=3, rasterized=True,
            )
            q25, med, q75 = np.percentile(arr, [25, 50, 75])
            ax.plot([i, i], [q25, q75], color='#111111', lw=1.6, zorder=5)
            ax.plot([i - 0.32, i + 0.32], [med, med], color='#111111', lw=2.3, zorder=6)
            n_str = f'{len(arr):,}' if len(arr) < 10_000 else f'{len(arr) / 1000:.1f}k'
            ax.text(
                i, 0.985, f'{_fmt_num(med)}\n({_fmt_num(arr.min())}–{_fmt_num(arr.max())})\nn={n_str}',
                transform=ax.get_xaxis_transform(), ha='center', va='top',
                fontsize=7.3, color='#222222', linespacing=1.16, zorder=7,
            )
        ax.set_yscale('log')
        ax.set_xlim(-0.55, len(items) - 0.45)
        ax.set_ylim(ylo, yhi)
        ax.set_yticks([1, 10, 100, 1_000, 10_000, 100_000])
        ax.set_xticks(range(len(items)))
        ax.set_xticklabels([disp for _, disp in items], rotation=26, ha='right', fontsize=9.2)
        ax.set_title(title_txt, fontsize=10.8, fontweight='bold', loc='left', pad=8)
        ax.grid(axis='y', color=style.GRID, lw=0.6, zorder=0)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    _plot_group(ax_a, thermo_order, lambda _k: '#4c86b8', 'Thermostability benchmarks')
    _plot_group(
        ax_b, other_order,
        lambda k: '#555555' if k in ('train', 'val', 'test') else '#1b8a6b',
        'MegaScale splits & held-out benchmarks',
    )
    ax_a.set_ylabel('MSA aligned sequences\n(unique sequences, log scale)', fontsize=10.2)
    ax_a.tick_params(axis='y', labelsize=9.2)
    ax_b.tick_params(axis='y', labelleft=False)

    fig1.subplots_adjust(left=0.065, right=0.988, top=0.885, bottom=0.185)
    fig1.canvas.draw()
    pa = ax_a.get_position()
    pb = ax_b.get_position()
    fig1.text(0.012, pa.y1 + 0.065, 'a', ha='left', va='top', fontsize=14, fontweight='bold')
    fig1.text(pb.x0 - 0.022, pb.y1 + 0.065, 'b', ha='left', va='top', fontsize=14, fontweight='bold')

    out_dist = out_supp / '_msa_depth_distributions'
    style.save(fig1, out_dist)
    plt.close(fig1)

    mg_row = df_sum[df_sum['dataset'] == 'MGnify'].iloc[0]
    rk_row = df_sum[df_sum['dataset'] == 'Rocklin designs'].iloc[0]
    note_dist = (
        'Supplementary Figure — Benchmark MSA depth distributions across all 16 datasets\n'
        '===============================================================================\n\n'
        'MSA depth is measured as the exact number of unique aligned sequences (`num_alignments`, after stripping '
        'lowercase insertion columns and deduplicating identical rows identically to OpenFold / Mutate Everything '
        '`make_msa_features`) in the `.a3m` MSAs generated for Mutate Everything.\n\n'
        'Horizontal bar = median, vertical line = interquartile range (IQR), and top annotations report median, '
        'min–max, and structure count n for each benchmark.\n\n'
        'a. External thermostability benchmarks (Ssym includes both wild-type and reverse-mutation structures; '
        '† S461 uses upstream Mutate Everything JackHMMER/HHblits MSAs [max 337k], whereas all other 15 sets use '
        'ColabFold MMseqs2 UniRef100+Env MSAs).\n'
        'b. Homology-Restricted MegaScale splits (grey: Train, Validation, Test — bimodal due to de novo domains '
        'at depth 1 vs natural domains at ~10^3–10^4) and reduced, held-out external benchmarks (teal): '
        f"ProteinGym* (176/217 assays), Domainome* (436/522 domains), MGnify* ({int(mg_row['n_matched']):,}/180,367 scaffolds; "
        f"1,800-point subsample plotted), and Rocklin designs* ({int(rk_row['n_matched'])}/1,000 synthetic de novo designs, "
        'all single-sequence depth 1).\n'
    )
    atomic_write_text(ann_dir / '_msa_depth_distributions.txt', note_dist)
    print(f'[msa_depth] Saved {out_dist}.{{png,pdf}}')

    # =========================================================================
    # FIGURE 2: External thermostability per-protein ρ vs MSA depth (orig Row 2)
    # =========================================================================
    fig2 = plt.figure(figsize=(14.6, 6.8), facecolor='white')
    gs_c = fig2.add_gridspec(2, 4, hspace=0.30, wspace=0.14)
    axes_c = np.empty((2, 4), dtype=object)
    for idx, (_sk, _mk, label, col, grp) in enumerate(DEPLOYED_LEN_MODELS):
        r_i, c_i = divmod(idx, 4)
        ax = fig2.add_subplot(
            gs_c[r_i, c_i],
            sharex=axes_c[0, 0] if idx > 0 else None,
            sharey=axes_c[0, 0] if idx > 0 else None,
        )
        axes_c[r_i, c_i] = ax
        dm = D_c[D_c['model'] == label]
        d_s = dm[~dm['has_multi']]
        d_m = dm[dm['has_multi']]

        ax.axhline(0.0, color='#cccccc', lw=0.8, ls=':', zorder=1)
        ax.scatter(d_s['num_alignments'], d_s['rho'], s=14, color=col, alpha=0.45, edgecolors='none', zorder=3, rasterized=True)
        ax.scatter(
            d_m['num_alignments'], d_m['rho'], s=25, color=col, alpha=0.82,
            edgecolors='#e31a1c', linewidths=0.9, zorder=4, rasterized=True,
        )
        ax.set_xscale('log')
        ax.set_xlim(0.65, 6e5)
        ax.set_ylim(-1.05, 1.08)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        r0 = float(spearmanr(dm['num_alignments'], dm['rho'])[0])
        ax.text(
            0.04, 0.05, f'ρ = {r0:+.2f}',
            transform=ax.transAxes, ha='left', va='bottom',
            fontsize=11.8, fontweight='bold', color='#111111', zorder=10,
            bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#cccccc', alpha=0.92),
        )
        ax.text(
            0.96, 0.05, grp,
            transform=ax.transAxes, ha='right', va='bottom',
            fontsize=8.6, color='#555555', zorder=10,
            bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='none', alpha=0.75),
        )
        ax.set_title(label, fontsize=10.6, fontweight='bold', pad=5)
        if c_i == 0:
            ax.set_ylabel("per-protein Spearman's ρ", fontsize=10.0)
        else:
            ax.tick_params(axis='y', labelleft=False)
        if r_i == 1:
            ax.set_xlabel('MSA aligned sequences (unique)', fontsize=9.8)
        else:
            ax.tick_params(axis='x', labelbottom=False)
        ax.tick_params(axis='both', labelsize=8.8)

    d_ref = D_c[D_c['model'] == DEPLOYED_LEN_MODELS[0][2]]
    n_single = int((~d_ref['has_multi']).sum())
    n_multi = int(d_ref['has_multi'].sum())
    c_handles = [
        Line2D([0], [0], marker='o', ls='', color='#444444', ms=4.8, alpha=0.55, label=f'Single-mutant protein (n = {n_single})'),
        Line2D([0], [0], marker='o', ls='', color='#444444', markeredgecolor='#e31a1c', markeredgewidth=0.95, ms=6.0, alpha=0.85, label=f'Contains multi-mutants: PTMUL / PTMUL-D / M1261 (n = {n_multi})'),
    ]
    fig2.subplots_adjust(left=0.062, right=0.988, top=0.875, bottom=0.095)
    fig2.legend(
        handles=c_handles, loc='upper center',
        bbox_to_anchor=(0.525, 0.985),
        ncol=2, fontsize=9.0, frameon=True, framealpha=0.94, edgecolor='#dddddd',
    )

    out_thermo = out_supp / '_msa_depth_thermostability'
    style.save(fig2, out_thermo)
    plt.close(fig2)

    note_thermo = (
        "Supplementary Figure — External thermostability per-protein Spearman's ρ versus MSA depth\n"
        '=========================================================================================\n\n'
        'MSA depth is measured as the exact number of unique aligned sequences (`num_alignments`, after stripping '
        'lowercase insertion columns and deduplicating identical rows identically to OpenFold / Mutate Everything '
        '`make_msa_features`) in the `.a3m` MSAs generated for Mutate Everything.\n\n'
        f"Per-protein Spearman's ρ versus MSA aligned sequences across all 12 external thermostability sets "
        f'(proteins with ≥ {MIN_PROT_N} mutations, n = {len(d_ref)}: {n_single} single-mutant proteins and {n_multi} '
        'proteins containing multi-mutants from PTMUL / PTMUL-D / M1261, red outline); deployed singles-for-singles / '
        'doubles-for-doubles readout (3-seed mean ρ for retrained models and ProteinMPNN; independent-masked true '
        'zero-shot for ESM3-small-open). Inset reports the Spearman correlation between MSA depth and per-protein '
        'performance for each model. Because external thermostability benchmarks consist overwhelmingly of deep-MSA '
        'natural proteins (Q25 > 3,000 on 8 of 9 sets), performance is essentially uncorrelated with MSA depth (|ρ| <= 0.07).\n'
    )
    atomic_write_text(ann_dir / '_msa_depth_thermostability.txt', note_thermo)
    print(f'[msa_depth] Saved {out_thermo}.{{png,pdf}}')

    # =========================================================================
    # FIGURE 3: Rocklin de novo & MGnify MSA-depth strata (orig Row 3: a–b)
    # =========================================================================
    fig3 = plt.figure(figsize=(15.0, 5.2), facecolor='white')
    gs_bot = fig3.add_gridspec(1, 2, width_ratios=[1.48, 1.0], wspace=0.20)
    ax_d = fig3.add_subplot(gs_bot[0, 0])
    ax_e = fig3.add_subplot(gs_bot[0, 1])

    strata_order = list(dict.fromkeys(df_strata['stratum']))
    xs_st = np.arange(len(strata_order), dtype=float)
    n_by_st = df_strata.drop_duplicates('stratum').set_index('stratum')['n_scaffolds'].to_dict()
    corr_map = df_mg_corr.set_index('model')['spearman_rho'].to_dict()

    model_order_d = [
        ('ESM-MSR', 'ESM-MSR', '#000000', 'D', 2.4, 6.2),
        ('SPURS', 'SPURS', '#d35400', 's', 1.8, 5.2),
        ('ThermoMPNN', 'ThermoMPNN', '#1f5f8b', 'p', 1.8, 5.6),
        ('Mutate Everything', 'Mutate Everything', '#1b8a4b', 'o', 2.1, 5.4),
        ('GeoDDG-3D', 'GeoDDG-3D', '#117a65', 'v', 1.5, 5.2),
        ('ProSST', 'ProSST', '#8e44ad', 'X', 1.5, 5.4),
        ('ESM3-small-open', 'ESM3-small-open', '#7f8c8d', '^', 1.5, 5.2),
        ('ProteinMPNN', 'ProteinMPNN', '#34495e', 'd', 1.5, 5.2),
    ]
    style.band_axis(ax_d, len(strata_order))
    ax_d.axvline(0.5, color='#888888', lw=1.1, ls='--', zorder=2)

    for idx_m, (m_key, lbl, col, mk, lw, ms) in enumerate(model_order_d):
        sub = df_strata[df_strata['model'] == m_key].set_index('stratum').reindex(strata_order)
        if sub['rho'].isna().all():
            continue
        yv = sub['rho'].to_numpy(float)
        lo = sub['lo'].to_numpy(float)
        hi = sub['hi'].to_numpy(float)
        r_mg = corr_map.get(m_key, np.nan)
        leg_lbl = f'{lbl} (ρ={r_mg:+.2f})' if np.isfinite(r_mg) else lbl
        x0_j = (idx_m - (len(model_order_d) - 1) / 2.0) * 0.038
        ax_d.errorbar(
            [xs_st[0] + x0_j], yv[0:1],
            yerr=[[max(yv[0] - lo[0], 0)], [max(hi[0] - yv[0], 0)]],
            fmt=mk, color=col, ms=ms, lw=0, elinewidth=1.2, capsize=2.2, zorder=7 if m_key in ('ESM-MSR', 'Mutate Everything') else 5,
        )
        ax_d.plot(xs_st[1:], yv[1:], color=col, lw=lw, marker=mk, ms=ms, label=leg_lbl, zorder=8 if m_key in ('ESM-MSR', 'Mutate Everything') else 6)
        ax_d.fill_between(xs_st[1:], lo[1:], hi[1:], color=col, alpha=0.11, lw=0, zorder=3)

    ax_d.set_xticks(xs_st)
    ax_d.set_xticklabels([f'{st}\n(n={n_by_st[st]:,})' for st in strata_order], fontsize=8.8)
    ax_d.set_xlim(-0.52, len(strata_order) - 0.45)
    ax_d.set_ylim(0.02, 0.84)
    ax_d.set_ylabel("Mean per-scaffold Spearman's ρ", fontsize=10.2)
    ax_d.set_xlabel('MSA aligned sequences stratum (held-out Rocklin de novo & MGnify)', fontsize=9.8)
    ax_d.grid(axis='y', color=style.GRID, lw=0.6, zorder=0)
    ax_d.spines['top'].set_visible(False)
    ax_d.spines['right'].set_visible(False)
    ax_d.legend(
        loc='upper left', ncol=2, fontsize=8.1, frameon=True, framealpha=0.92,
        edgecolor='#cccccc', borderpad=0.35, columnspacing=0.9,
        title='Model (MGnify ρ[depth, acc.])', title_fontsize=8.3,
    )

    # Panel b: Paired advantage Δρ (ESM-MSR minus Mutate Everything, ThermoMPNN, SPURS)
    style.band_axis(ax_e, len(strata_order))
    ax_e.axhline(0.0, color='#666666', lw=0.9, ls=':', zorder=2)
    ax_e.axvline(0.5, color='#888888', lw=1.1, ls='--', zorder=2)
    comp_styles = [
        ('Mutate Everything', 'vs. Mutate Everything (MSA)', '#1b8a4b', 'o', 2.2, 5.8),
        ('ThermoMPNN', 'vs. ThermoMPNN (MSA-free)', '#1f5f8b', 'p', 1.8, 5.6),
        ('SPURS', 'vs. SPURS (MSA-free)', '#d35400', 's', 1.8, 5.2),
    ]
    for idx_c, (comp, lbl, col, mk, lw, ms) in enumerate(comp_styles):
        sub = df_deltas[df_deltas['comparator'] == comp].set_index('stratum').reindex(strata_order)
        if sub['delta'].isna().all():
            continue
        dv = sub['delta'].to_numpy(float)
        lo = sub['lo'].to_numpy(float)
        hi = sub['hi'].to_numpy(float)
        x0_j = (idx_c - 1.0) * 0.085
        ax_e.errorbar(
            [xs_st[0] + x0_j], dv[0:1],
            yerr=[[max(dv[0] - lo[0], 0)], [max(hi[0] - dv[0], 0)]],
            fmt=mk, color=col, ms=ms, lw=0, elinewidth=1.3, capsize=2.5, zorder=7,
        )
        ax_e.plot(xs_st[1:], dv[1:], color=col, lw=lw, marker=mk, ms=ms, label=lbl, zorder=7)
        ax_e.fill_between(xs_st[1:], lo[1:], hi[1:], color=col, alpha=0.14, lw=0, zorder=3)

    ax_e.set_xticks(xs_st)
    ax_e.set_xticklabels([f'{st}\n(n={n_by_st[st]:,})' for st in strata_order], fontsize=8.4)
    ax_e.set_xlim(-0.52, len(strata_order) - 0.45)
    ax_e.set_ylim(-0.005, 0.145)
    ax_e.set_ylabel('Paired Δρ (ESM-MSR − comparator)', fontsize=10.2)
    ax_e.set_xlabel('MSA aligned sequences stratum (held-out Rocklin de novo & MGnify)', fontsize=9.8)
    ax_e.grid(axis='y', color=style.GRID, lw=0.6, zorder=0)
    ax_e.spines['top'].set_visible(False)
    ax_e.spines['right'].set_visible(False)
    ax_e.legend(loc='upper right', fontsize=8.3, frameon=True, framealpha=0.92, edgecolor='#cccccc', borderpad=0.35)

    fig3.subplots_adjust(left=0.062, right=0.988, top=0.925, bottom=0.185)
    fig3.canvas.draw()
    pd_pos = ax_d.get_position()
    pe_pos = ax_e.get_position()
    fig3.text(0.012, pd_pos.y1 + 0.055, 'a', ha='left', va='top', fontsize=14, fontweight='bold')
    fig3.text(pe_pos.x0 - 0.048, pe_pos.y1 + 0.055, 'b', ha='left', va='top', fontsize=14, fontweight='bold')

    out_mgnify = out_supp / '_msa_depth_mgnify_rocklin'
    style.save(fig3, out_mgnify)
    plt.close(fig3)

    me_d1 = df_deltas[(df_deltas['comparator'] == 'Mutate Everything') & (df_deltas['stratum'] == strata_order[1])].iloc[0]
    me_dgt = df_deltas[(df_deltas['comparator'] == 'Mutate Everything') & (df_deltas['stratum'] == strata_order[5])].iloc[0]
    note_mgnify = (
        'Supplementary Figure — MSA-depth dependence of stability prediction on held-out Rocklin de novo and MGnify scaffolds\n'
        '====================================================================================================================\n\n'
        'MSA depth is measured as the exact number of unique aligned sequences (`num_alignments`, after stripping '
        'lowercase insertion columns and deduplicating identical rows identically to OpenFold / Mutate Everything '
        '`make_msa_features`) in the `.a3m` MSAs generated for Mutate Everything.\n\n'
        f"a. Mean per-scaffold Spearman's ρ (95% joint scaffold x seed bootstrap CIs, B = {B}) across the full 4-order-of-magnitude "
        f'MSA-depth spectrum on held-out Rocklin de novo (n = {n_by_st[strata_order[0]]:,}, all depth 1) and held-out scorable '
        f'MGnify scaffolds (n = {sum(n_by_st[s] for s in strata_order[1:]):,} across 5 depth strata: 1, 2–10, 11–100, 101–1k, >1k). '
        'Legend reports overall MGnify per-scaffold Spearman correlation between MSA depth and model accuracy. '
        'All models—including MSA-free models—improve with MSA depth on MGnify (ρ = +0.29 to +0.41) due to correlated '
        'AF2 structure quality / fold naturalness, while MSA-dependent Mutate Everything exhibits the steepest depth '
        'dependence (ρ = +0.46) and falls behind both SPURS and ThermoMPNN on single-sequence orphans (N = 1).\n'
        f'b. Paired advantage Δρ (ESM-MSR minus comparator; 95% paired scaffold x seed bootstrap CIs, B = {B}) across the '
        'same strata. Against MSA-free SPURS and ThermoMPNN, ESM-MSR maintains a steady margin across depth; against '
        f'MSA-dependent Mutate Everything, ESM-MSR’s advantage peaks sharply on single-sequence MGnify orphans '
        f"(N = 1: Δρ = {me_d1['delta']:+.3f} [{me_d1['lo']:+.3f}, {me_d1['hi']:+.3f}]) while remaining substantial even on "
        f"deep families (>1k: Δρ = {me_dgt['delta']:+.3f} [{me_dgt['lo']:+.3f}, {me_dgt['hi']:+.3f}]).\n"
    )
    atomic_write_text(ann_dir / '_msa_depth_mgnify_rocklin.txt', note_mgnify)
    print(f'[msa_depth] Saved {out_mgnify}.{{png,pdf}}')

    return out_dist, out_thermo, out_mgnify


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--B', type=int, default=1000, help='Bootstrap replicates (default 1000 pre-publication)')
    ap.add_argument('--from-cache', action='store_true', help='Reuse existing source_data/_msa_depth_*.csv for instant re-rendering')
    args = ap.parse_args()
    build_supp_msa_depth(B=args.B, from_cache=args.from_cache)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
