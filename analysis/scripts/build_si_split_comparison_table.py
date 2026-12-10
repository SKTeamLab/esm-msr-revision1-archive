#!/usr/bin/env python3
"""Build Supplementary Table S5d: Paired Comparison of Homology-Restricted (HR) vs.
Canonical MegaScale (`mega_splits`) Training Splits on Mutually Held-Out Benchmarks.

Evaluates transfer-learned models on the EXACT SAME mutually held-out subsets
(strictly passing the four-part sequence + structure homology filter against BOTH
Homology-Restricted train+val [195 domains] and Canonical MegaScale train+val
[270 domains]) across:
  1. External Thermostability (Mutually Held-Out):
     - Main-text thermostability (8-set average: Ssym, S461, K2369, S783, S2648,
       Q3421, S8754, PTMUL)
     - External thermostability pooled & deduplicated (Figure 3d 12-set kcal/mol
       pool: 10,123 full unique variants -> mutually held-out subset)
  2. Held-Out Out-of-Distribution Benchmarks (Mutually Held-Out):
     - ProteinGym (all mutually held-out assays, Non-Stability 4 categories,
       each of the 5 functional categories [UniProt-grouped within category,
       matching official ProteinGym / Table S5c], and unweighted 5-category macro avg.)
     - Domainome (per-domain mean Spearman's rho)
     - MGnify Stability (per-WT mean Spearman's rho, >= 10 in-range variants)
     - Rocklin De Novo Designs (per-WT mean Spearman's rho, >= 10 in-range variants)

Produces:
  - analysis/results/00_supplementary_figs/tables/table_S5d_split_comparison_mutually_heldout.tex
  - analysis/results/00_supplementary_figs/source_data/_table_S5d_esm_msr_paired.csv
  - analysis/results/00_supplementary_figs/source_data/_table_S5d_all_models_paired.csv
  - analysis/cache/split_paired_mutually_heldout_v1.pkl (atomic cache of per-unit arrays)

Usage:
    # Draft (B = 100, mandatory first-time tier):
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      PYTHONPATH=src:analysis:analysis/scripts:. \
      python analysis/scripts/build_si_split_comparison_table.py --B 100

    # Pre-publication (B = 1,000, after draft approval):
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      PYTHONPATH=src:analysis:analysis/scripts:. \
      python analysis/scripts/build_si_split_comparison_table.py --B 1000
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (
    str(_REPO_ROOT / 'src'),
    str(_REPO_ROOT / 'analysis'),
    str(_REPO_ROOT / 'analysis' / 'scripts'),
    str(_REPO_ROOT),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis import data as D
from msr_analysis import proteingym as PG
from msr_analysis.paths import (
    CACHE,
    DATA_DIR,
    FINAL_MGNIFY,
    REFERENCE,
    TASKS,
    atomic_pickle_dump,
    atomic_to_csv,
    atomic_write_text,
    results_dir,
)
from pipelines import p04_mgnify_rocklin as p04
from pipelines.p10_splits_and_leakage import resolve_homology_pairs_csv
from _mega_splits_data import (
    FINAL_MGNIFY_S05,
    load_mega_ext_frame,
    load_mega_pgym_per_dms,
    mega_heldout_ids,
)
from pairwise_ensemble_heatmap import EXT8 as EXT12_DDG, MULTI_THERMO_SETS, canonical_thermo_id

MAIN_EXT8 = ['ssym', 's461', 'k2369', 's783', 's2648', 'q3421', 's8754', 'ptmul']
SEEDS = (1, 2, 3)
MODELS_ORDER = ['ESM-MSR', 'ESM-MSR σ=0.5', 'MutateEverything', 'ThermoMPNN', 'SPURS']
DISPLAY_NAME = {
    'ESM-MSR': 'ESM-MSR',
    'ESM-MSR σ=0.5': r'ESM-MSR ($\sigma=0.5$)',
    'MutateEverything': 'Mutate Everything',
    'ThermoMPNN': 'ThermoMPNN',
    'SPURS': 'SPURS',
}
PG_CATS_DISPLAY = [
    ('Stability', 'Stability'),
    ('Expression', 'Expression'),
    ('Activity', 'Activity'),
    ('Binding', 'Binding'),
    ('OrganismalFitness', 'Organismal Fitness'),
]
NONSTAB_CATS = ('Expression', 'Activity', 'Binding', 'OrganismalFitness')

# Extra audited homologous nodes among the 42 structures in S669/K3822/M1261 absent from
# all_by_all_long.csv (verified via MMseqs2 E<=1e-3, BLOSUM62 local id>0.40, Foldseek E<=1e-3 / TM>0.70
# against all 195 HR train+val and 270 Canonical MegaScale train+val domains):
#   - test_1SAN_A (M1261): 54.5% local id, MMseqs2 E=5.2e-12, Foldseek TM=0.93 to 1ENH (HR & Mega)
#   - test_1WY3_A (K3822): 97.1% local id, MMseqs2 E=4.6e-21, Foldseek TM=0.93 to 1YRF/3MYC (Mega)
#   - test_2TMA_A (M1261): 43.5% local id to 2LHC (Mega)
EXTRA_BAD_NODES_MUTUAL = frozenset({'test_1SAN_A', 'test_1WY3_A', 'test_2TMA_A'})

CACHE_PATH = CACHE / 'split_paired_mutually_heldout_v1.pkl'


def _safe_rho(a: np.ndarray, b: np.ndarray, min_n: int = 5) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if int(ok.sum()) < min_n:
        return np.nan
    av, bv = a[ok], b[ok]
    if np.ptp(av) == 0 or np.ptp(bv) == 0:
        return np.nan
    return float(spearmanr(av, bv)[0])


class _PreSortedRanks:
    """Pre-sorted index & tie structure for O(N) exact weighted Spearman across B draws."""

    def __init__(self, arr: np.ndarray) -> None:
        a = np.asarray(arr, dtype=np.float64)
        self.order = np.argsort(a, kind='mergesort')
        a_s = a[self.order]
        n = len(a_s)
        diff = np.empty(n + 1, dtype=bool)
        diff[0] = True
        diff[-1] = True
        if n > 1:
            diff[1:-1] = a_s[1:] != a_s[:-1]
        self.starts = np.flatnonzero(diff[:-1])
        self.ends = np.flatnonzero(diff[1:])
        self.counts = self.ends - self.starts + 1
        self.has_ties = bool(len(self.starts) < n)
        self.n = n

    def ranks(self, w: np.ndarray) -> np.ndarray:
        w_s = w[self.order]
        cs = np.cumsum(w_s)
        if not self.has_ties:
            r_s = cs - 0.5 * w_s
        else:
            lo = np.where(self.starts > 0, cs[np.maximum(self.starts - 1, 0)], 0.0)
            hi = cs[self.ends]
            r_s = np.repeat(0.5 * (lo + hi), self.counts)
        out = np.empty(self.n, dtype=np.float64)
        out[self.order] = r_s
        return out


def _weighted_spearman_presorted(px: _PreSortedRanks, py: _PreSortedRanks, w: np.ndarray) -> float:
    sw = float(w.sum())
    if sw < 5.0:
        return np.nan
    rx = px.ranks(w)
    ry = py.ranks(w)
    mx = float(np.dot(w, rx)) / sw
    my = float(np.dot(w, ry)) / sw
    dx = rx - mx
    dy = ry - my
    vx = float(np.dot(w, dx * dx))
    vy = float(np.dot(w, dy * dy))
    if vx <= 0.0 or vy <= 0.0:
        return np.nan
    return float(np.dot(w, dx * dy) / np.sqrt(vx * vy))


def _weighted_spearman(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y) & (w > 0)
    if int(ok.sum()) < 5:
        return np.nan
    xv, yv, wv = x[ok], y[ok], w[ok]
    if np.ptp(xv) == 0 or np.ptp(yv) == 0:
        return np.nan
    return _weighted_spearman_presorted(_PreSortedRanks(xv), _PreSortedRanks(yv), wv)


def _mutual_ext_bad_nodes() -> tuple[set[str], set[str]]:
    """Return (bad_nodes, all_known_nodes) violating 4-part homology against EITHER HR or MegaScale train+val."""
    nf_p = results_dir('supplementary_figs', create=False) / 'source_data' / '_mega_splits_ext8_node_flags.csv'
    nf = pd.read_csv(nf_p)
    all_nodes = set(nf['node'].astype(str))
    bad = set(nf.loc[nf['homologous'].astype(bool), 'node'].astype(str)) | set(EXTRA_BAD_NODES_MUTUAL)

    # Also check HR train+val directly in all_by_all_long.csv so mutual holdout is strictly symmetric
    with open(DATA_DIR / 'splits_oct06_capped.pkl', 'rb') as fh:
        hr_sp = pickle.load(fh)
    hr_tv = {str(x).replace('.pdb', '') for x in list(hr_sp['train']) + list(hr_sp['val'])}
    hp = pd.read_csv(resolve_homology_pairs_csv())
    m1 = hp['a'].astype(str).isin(hr_tv) & hp['b'].astype(str).str.startswith('test_')
    m2 = hp['b'].astype(str).isin(hr_tv) & hp['a'].astype(str).str.startswith('test_')
    sub = pd.concat([
        hp.loc[m1, ['b', 'seq_evalue', 'identity', 'struct_evalue', 'struct_tm_max']].rename(columns={'b': 'node'}),
        hp.loc[m2, ['a', 'seq_evalue', 'identity', 'struct_evalue', 'struct_tm_max']].rename(columns={'a': 'node'}),
    ], ignore_index=True)
    if len(sub):
        is_bad = (
            (sub['seq_evalue'].fillna(np.inf) <= 1e-3)
            | (sub['identity'].fillna(0.0) > 0.40)
            | (sub['struct_evalue'].fillna(np.inf) <= 1e-3)
            | (sub['struct_tm_max'].fillna(0.0) > 0.70)
        )
        bad |= set(sub.loc[is_bad, 'node'].astype(str))
    return bad, all_nodes


def _mutual_ext_clean_mask(ds: str, sp: pd.DataFrame, bad_nodes: set[str], all_nodes: set[str]) -> np.ndarray:
    t = pd.read_csv(TASKS / f'{ds}.csv.gz', usecols=lambda c: c in ('id', 'code', 'chain'), low_memory=False)
    code = t['code'].astype(str)
    chain = t['chain'].astype(str) if 'chain' in t.columns else pd.Series(['A'] * len(t))
    nk1 = 'test_' + code + '_' + chain
    nk2 = 'test_' + code.str[:4] + '_' + code.str[4:]
    nk = nk1 if nk1.isin(all_nodes).mean() >= nk2.isin(all_nodes).mean() else nk2
    id_to_bad = pd.Series(nk.isin(bad_nodes).to_numpy(dtype=bool), index=t['id'].astype(str))
    id_to_bad = id_to_bad[~id_to_bad.index.duplicated(keep='first')]
    is_bad = id_to_bad.reindex(sp['id'].astype(str)).fillna(False).to_numpy(dtype=bool)
    return ~is_bad


def _hr_heldout_ids(ds: str) -> set[str]:
    df = pd.read_csv(REFERENCE / 'tsuboyama_rule_flags.csv', dtype={'item_id': str})
    sub = df[df['dataset'] == ds]
    return set(sub.loc[~sub['homologous'].astype(bool), 'item_id'].astype(str))


def _extract_ext_seeds(fr: D.Frame, model: str, is_multi: bool) -> np.ndarray | None:
    if model == 'ESM-MSR':
        k = 'msrp0:comb' if is_multi else 'msrp0:wt'
    elif model == 'ESM-MSR σ=0.5':
        k = 'msrp0@0.5:comb' if is_multi else 'msrp0@0.5:wt'
    elif model == 'MutateEverything':
        k = 'me2' if is_multi else 'me1'
    elif model == 'ThermoMPNN':
        # Canonical convention: ThermoMPNN-D on PTMUL-D/M1261 if present, else singles additive on PTMUL
        if is_multi and 'tmpnnd' in fr.preds and np.isfinite(fr.preds['tmpnnd']).mean() > 0.8:
            k = 'tmpnnd'
        else:
            k = 'tmpnn'
    elif model == 'SPURS':
        k = 'spursm' if is_multi else 'spurs'
    else:
        raise KeyError(model)
    if k not in fr.preds:
        return None
    arr = np.asarray(fr.preds[k], dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]
    return arr


def _extract_all_data() -> dict:
    """Load and align all mutually held-out arrays for HR and Canonical MegaScale models."""
    print('[1/5] Loading mutually held-out External Thermostability (EXT8 + 12-set Figure 3d pool)...', flush=True)
    bad_nodes, all_nodes = _mutual_ext_bad_nodes()

    # Load all 12 kcal/mol datasets for both HR and Canonical MegaScale
    ext_per_ds: dict[str, dict] = {}
    pool12_rows: list[pd.DataFrame] = []
    pool12_preds: dict[tuple[str, str, int], list[np.ndarray]] = {}
    for split_k in ('hr', 'mg'):
        for m in MODELS_ORDER:
            for s in range(3):
                pool12_preds[(split_k, m, s)] = []

    for ds in EXT12_DDG:
        is_multi = ds in MULTI_THERMO_SETS
        fr_hr = D.load_frame(ds, refresh=False)
        fr_mg = load_mega_ext_frame(ds, holdout_clean=False)
        sp = fr_hr.spine
        keep_mut = _mutual_ext_clean_mask(ds, sp, bad_nodes, all_nodes)
        use = sp['use'].to_numpy(bool) & np.isfinite(sp['y'].to_numpy(float)) & keep_mut
        n_full = int((sp['use'].to_numpy(bool) & np.isfinite(sp['y'].to_numpy(float))).sum())
        n_kept = int(use.sum())

        y = sp['y'].to_numpy(float)[use]
        clusters = sp['cluster'].astype(str).to_numpy()[use]
        cid = canonical_thermo_id(sp['code'].to_numpy()[use], sp['mut'].to_numpy()[use])

        ds_entry = {
            'n_full': n_full,
            'n_kept': n_kept,
            'n_clusters': int(pd.Series(clusters).nunique()),
            'y': y,
            'clusters': clusters,
            'hr': {},
            'mg': {},
        }
        pool12_rows.append(pd.DataFrame({
            'id': cid,
            'cluster': clusters,
            'n_mut': sp['n_mut'].to_numpy()[use],
            'y': y,
            'ds': ds,
        }))

        for m in MODELS_ORDER:
            a_hr = _extract_ext_seeds(fr_hr, m, is_multi)
            a_mg = _extract_ext_seeds(fr_mg, m, is_multi)
            if a_hr is not None and a_hr.shape[0] == 3:
                ah = a_hr[:, use]
                ds_entry['hr'][m] = ah
                for s in range(3):
                    pool12_preds[('hr', m, s)].append(ah[s])
            else:
                for s in range(3):
                    pool12_preds[('hr', m, s)].append(np.full(n_kept, np.nan))
            if a_mg is not None and a_mg.shape[0] == 3:
                am = a_mg[:, use]
                ds_entry['mg'][m] = am
                for s in range(3):
                    pool12_preds[('mg', m, s)].append(am[s])
            else:
                for s in range(3):
                    pool12_preds[('mg', m, s)].append(np.full(n_kept, np.nan))

        ext_per_ds[ds] = ds_entry
        print(f'  {ds:7s}: kept {n_kept:4d}/{n_full:4d} ({ds_entry["n_clusters"]:3d} clusters)', flush=True)

    # Deduplicate 12-set pool identically to Figure 3d (mean y & mean per-seed pred per canonical id)
    meta12 = pd.concat(pool12_rows, ignore_index=True)
    agg_spec: dict[str, tuple[str, str]] = {
        'cluster': ('cluster', 'first'),
        'n_mut': ('n_mut', 'first'),
        'y': ('y', 'mean'),
    }
    for key, parts in pool12_preds.items():
        col = f'__{key[0]}__{key[1]}__s{key[2]}'
        meta12[col] = np.concatenate(parts)
        agg_spec[col] = (col, 'mean')
    dedup12 = meta12.groupby('id', sort=False).agg(**agg_spec).reset_index()

    pool12 = {
        'n_variants': len(dedup12),
        'n_singles': int((dedup12['n_mut'] == 1).sum()),
        'n_multi': int((dedup12['n_mut'] > 1).sum()),
        'n_clusters': int(dedup12['cluster'].nunique()),
        'y': dedup12['y'].to_numpy(float),
        'clusters': dedup12['cluster'].astype(str).to_numpy(),
        'hr': {},
        'mg': {},
    }
    for m in MODELS_ORDER:
        pool12['hr'][m] = np.vstack([dedup12[f'__hr__{m}__s{s}'].to_numpy(float) for s in range(3)])
        pool12['mg'][m] = np.vstack([dedup12[f'__mg__{m}__s{s}'].to_numpy(float) for s in range(3)])
    print(f'  Figure 3d 12-set pool mutually held-out: n={pool12["n_variants"]:,} '
          f'({pool12["n_singles"]:,} singles + {pool12["n_multi"]:,} multi) across {pool12["n_clusters"]} clusters', flush=True)

    # 2. ProteinGym mutually held-out
    print('[2/5] Loading mutually held-out ProteinGym...', flush=True)
    ref_all = PG.pgym_reference(heldout=False, drop_large=False, include_fallback_small=True)
    all_dms = list(ref_all.index)
    both_pg = [d for d in all_dms if (d in _hr_heldout_ids('proteingym')) and (d in mega_heldout_ids('proteingym'))]
    cats_pg = ref_all.loc[both_pg, 'category'].astype(str)
    ups_pg = PG.resolve_uniprots(cats_pg.index)

    _, hr_pg_seeds = PG.load_all_models_pgym(heldout=False, drop_large=False)
    mg_pg_seeds = load_mega_pgym_per_dms(both_pg)

    pg_data = {
        'dms_ids': both_pg,
        'categories': cats_pg,
        'uniprots': ups_pg,
        'hr': {m: hr_pg_seeds[m].reindex(both_pg).to_numpy(float) for m in MODELS_ORDER},
        'mg': {m: mg_pg_seeds[m].reindex(both_pg).to_numpy(float) for m in MODELS_ORDER},
    }
    print(f'  ProteinGym mutually held-out: {len(both_pg)} assays across {cats_pg.value_counts().to_dict()}', flush=True)

    # 3. Domainome mutually held-out
    print('[3/5] Loading mutually held-out Domainome...', flush=True)
    both_dom = _hr_heldout_ids('domainome') & mega_heldout_ids('domainome')
    fr_dom_hr = D.load_frame('domainome', refresh=False)
    fr_dom_mg = load_mega_ext_frame('domainome', holdout_clean=False)
    sp_d = fr_dom_hr.spine
    keep_d = sp_d['group'].astype(str).isin(both_dom).to_numpy(bool)
    sp_dk = sp_d.loc[keep_d].reset_index(drop=True)
    dom_list = sorted(sp_dk['group'].astype(str).unique())
    y_d = sp_dk['y'].to_numpy(float)
    g_d = sp_dk['group'].astype(str).to_numpy()
    dom_idx_map = [np.flatnonzero(g_d == dm) for dm in dom_list]

    def _dom_mat(fr: D.Frame, m: str) -> np.ndarray:
        arr = _extract_ext_seeds(fr, m, is_multi=False)
        out = np.full((len(dom_list), 3), np.nan)
        if arr is None:
            return out
        ak = arr[:, keep_d]
        for i, idx in enumerate(dom_idx_map):
            if len(idx) < 5:
                continue
            for s in range(min(3, ak.shape[0])):
                out[i, s] = _safe_rho(ak[s, idx], y_d[idx], min_n=5)
        return out

    dom_data = {
        'domains': dom_list,
        'n_variants': int(len(sp_dk)),
        'hr': {m: _dom_mat(fr_dom_hr, m) for m in MODELS_ORDER},
        'mg': {m: _dom_mat(fr_dom_mg, m) for m in MODELS_ORDER},
    }
    print(f'  Domainome mutually held-out: {len(dom_list)} domains ({len(sp_dk):,} variants)', flush=True)

    # 4 & 5. MGnify & Rocklin mutually held-out
    mg_rk_data = {}
    for label, run_key, hold_key, src_dir in (
        ('mgnify', 'all', 'mgnify', 'mgnify'),
        ('rocklin', 'rdenovo', 'rocklin_denovo', 'rocklin_denovo'),
    ):
        print(f'[4/5] Loading mutually held-out {label}...', flush=True)
        both_wt = _hr_heldout_ids(hold_key) & mega_heldout_ids(hold_key)
        p1 = FINAL_MGNIFY / 'FINAL_p0' / 's1' / run_key / 'predictions.csv.gz'
        use_c = ['uid', 'code_wt', 'n_mut', 'ddG_ML', 'in_range_1_5', 'wt_lora_pred', 'combined_pred']
        d0 = pd.read_csv(p1, usecols=use_c, low_memory=False)
        m_ok = d0['in_range_1_5'].astype(bool) & np.isfinite(d0['ddG_ML'].to_numpy(float)) & d0['code_wt'].astype(str).isin(both_wt)
        d = d0.loc[m_ok].copy()
        vc = d['code_wt'].astype(str).value_counts()
        ge10 = set(vc[vc >= 10].index)
        d = d[d['code_wt'].astype(str).isin(ge10)].reset_index(drop=True)
        ids = d['uid'].astype(str).to_numpy(dtype=object)
        y = d['ddG_ML'].to_numpy(float)
        n_mut = d['n_mut'].to_numpy()
        uniq_wts, code_idx = np.unique(d['code_wt'].astype(str).to_numpy(), return_inverse=True)
        n_wts = len(uniq_wts)

        def _load_msr_wt(base_dir: Path) -> np.ndarray:
            cols = []
            for sd in SEEDS:
                ps = base_dir / f's{sd}' / run_key / 'predictions.csv.gz'
                if ps == p1:
                    a = np.where(n_mut == 1, d['wt_lora_pred'].to_numpy(float), d['combined_pred'].to_numpy(float))
                else:
                    ds_df = pd.read_csv(ps, usecols=['uid', 'wt_lora_pred', 'combined_pred'], low_memory=False).drop_duplicates('uid').set_index('uid').reindex(ids)
                    a = np.where(n_mut == 1, ds_df['wt_lora_pred'].to_numpy(float), ds_df['combined_pred'].to_numpy(float))
                cols.append(p04._scaffold_rho_per_seed(code_idx, n_wts, a, y))
            return np.column_stack(cols)

        hr_mats: dict[str, np.ndarray | None] = {}
        mg_mats: dict[str, np.ndarray | None] = {}
        hr_mats['ESM-MSR'] = _load_msr_wt(FINAL_MGNIFY / 'FINAL_p0')
        mg_mats['ESM-MSR'] = _load_msr_wt(FINAL_MGNIFY / 'FINAL_p0_mega')
        hr_mats['ESM-MSR σ=0.5'] = _load_msr_wt(FINAL_MGNIFY_S05 / 'FINAL_p0')
        mg_mats['ESM-MSR σ=0.5'] = _load_msr_wt(FINAL_MGNIFY_S05 / 'FINAL_p0_mega')

        # ThermoMPNN & SPURS (note HR SPURS uses spurs_unfrozen_s{})
        for disp_m, hr_tpl, mg_tpl, col in (
            ('ThermoMPNN', 'thermompnn_s{}', 'thermompnn_mega_s{}', 'pred_combined'),
            ('SPURS', 'spurs_unfrozen_s{}', 'spurs_mega_s{}', 'SPURS_multi'),
        ):
            ha, ma = [], []
            for sd in SEEDS:
                sh = p04._read_chunks(hr_tpl, sd, src_dir, col)
                sm = p04._read_chunks(mg_tpl, sd, src_dir, col)
                if sh is not None and len(sh) > 0:
                    ha.append(p04._scaffold_rho_per_seed(code_idx, n_wts, sh.reindex(ids).to_numpy(float), y))
                if sm is not None and len(sm) > 0:
                    ma.append(p04._scaffold_rho_per_seed(code_idx, n_wts, sm.reindex(ids).to_numpy(float), y))
            hr_mats[disp_m] = np.column_stack(ha) if len(ha) == 3 else None
            mg_mats[disp_m] = np.column_stack(ma) if len(ma) == 3 else None

        # MutateEverything
        ha_me, ma_me = [], []
        for sd in SEEDS:
            for lst, pref in ((ha_me, f'me_st2_s{sd}'), (ma_me, f'me_mega_st2_s{sd}')):
                me_dir = FINAL_MGNIFY / 'baselines' / pref
                if run_key == 'rdenovo':
                    fp = me_dir / 'results_rocklin_denovo.csv'
                    if fp.exists():
                        dm = pd.read_csv(fp, usecols=['pdb_id', 'mut_info', 'scores'])
                        sm = pd.Series(dm['scores'].to_numpy(float), index=(dm['pdb_id'].astype(str) + '_' + dm['mut_info'].astype(str)).to_numpy())
                        lst.append(p04._scaffold_rho_per_seed(code_idx, n_wts, sm[~sm.index.duplicated()].reindex(ids).to_numpy(float), y))
                else:
                    fs = sorted(me_dir.glob('results_mgnify_*.csv'))
                    if len(fs) >= 80:
                        dm = pd.concat([pd.read_csv(f, usecols=['pdb_id', 'mut_info', 'scores']) for f in fs], ignore_index=True)
                        sm = pd.Series(dm['scores'].to_numpy(float), index=(dm['pdb_id'].astype(str) + '_' + dm['mut_info'].astype(str)).to_numpy())
                        lst.append(p04._scaffold_rho_per_seed(code_idx, n_wts, sm[~sm.index.duplicated()].reindex(ids).to_numpy(float), y))
        hr_mats['MutateEverything'] = np.column_stack(ha_me) if len(ha_me) == 3 else None
        mg_mats['MutateEverything'] = np.column_stack(ma_me) if len(ma_me) == 3 else None

        mg_rk_data[label] = {
            'n_wts': n_wts,
            'n_variants': int(len(d)),
            'hr': hr_mats,
            'mg': mg_mats,
        }
        print(f'  {label}: {n_wts:,d} scorable WTs ({len(d):,d} variants); available MG={[k for k,v in mg_mats.items() if v is not None]}', flush=True)

    bundle = {
        'ext_per_ds': ext_per_ds,
        'pool12': pool12,
        'pgym': pg_data,
        'domainome': dom_data,
        'mgnify': mg_rk_data['mgnify'],
        'rocklin': mg_rk_data['rocklin'],
    }
    atomic_pickle_dump(bundle, CACHE_PATH)
    print(f'[cache] Saved aligned mutually held-out arrays to {CACHE_PATH}', flush=True)
    return bundle


# ----------------------------------------------------------------------------------------------
# Paired Joint [Unit/Cluster × Independent-Seed] Bootstrap & Statistics
# ----------------------------------------------------------------------------------------------
def _paired_unit_seed_stats(
    mat_hr: np.ndarray,
    mat_mg: np.ndarray,
    *,
    B: int,
    seed: int,
    p_method: str = 'wilcoxon',
) -> dict:
    """Paired comparison on (n_units, 3) matrices with joint [unit × independent-seed] bootstrap."""
    mh = np.nanmean(mat_hr, axis=1)
    mm = np.nanmean(mat_mg, axis=1)
    ok = np.isfinite(mh) & np.isfinite(mm)
    ah = mat_hr[ok]
    am = mat_mg[ok]
    xh = mh[ok]
    xm = mm[ok]
    n = len(xh)
    if n < 3:
        return dict(n=n, hr=np.nan, mg=np.nan, delta=np.nan, lo=np.nan, hi=np.nan, win=np.nan, p=np.nan, p_boot=np.nan, p_wilc=np.nan)

    pt_hr = float(np.mean(xh))
    pt_mg = float(np.mean(xm))
    pt_d = pt_mg - pt_hr
    win = 100.0 * float(np.mean((xm - xh) > 0))

    try:
        p_wilc = float(wilcoxon(xm - xh).pvalue)
    except Exception:
        p_wilc = np.nan

    rng = np.random.default_rng(seed)
    # Vectorized unit multinomial counts + independent seed weights (shared unit draws -> paired)
    wh = rng.multinomial(3, [1.0 / 3.0] * 3, size=B) / 3.0  # (B, 3)
    wm = rng.multinomial(3, [1.0 / 3.0] * 3, size=B) / 3.0  # (B, 3)

    # Chunked matrix multiply handles B=10,000 x n=3,602 in <0.2s with low memory
    ah_f = np.where(np.isfinite(ah), ah, 0.0)
    am_f = np.where(np.isfinite(am), am, 0.0)
    ah_m = np.isfinite(ah).astype(np.float64)
    am_m = np.isfinite(am).astype(np.float64)
    reps_d = np.empty(B, dtype=float)
    chunk = 1000
    for b0 in range(0, B, chunk):
        b1 = min(B, b0 + chunk)
        cnts = rng.multinomial(n, [1.0 / n] * n, size=b1 - b0).astype(np.float64)  # (c, n)
        num_h = cnts @ ah_f
        den_h = cnts @ ah_m
        num_m = cnts @ am_f
        den_m = cnts @ am_m
        with np.errstate(invalid='ignore', divide='ignore'):
            mh_c = num_h / den_h
            mm_c = num_m / den_m
        rh_c = np.sum(wh[b0:b1] * mh_c, axis=1)
        rm_c = np.sum(wm[b0:b1] * mm_c, axis=1)
        reps_d[b0:b1] = rm_c - rh_c

    lo, hi = np.percentile(reps_d, [2.5, 97.5])
    p_boot = 2.0 * min(float(np.mean(reps_d <= 0.0)), float(np.mean(reps_d >= 0.0)))
    p_val = p_wilc if p_method == 'wilcoxon' else p_boot
    return dict(n=n, hr=pt_hr, mg=pt_mg, delta=pt_d, lo=float(lo), hi=float(hi), win=win, p=p_val, p_boot=p_boot, p_wilc=p_wilc)


def _paired_pgym_stats(pg: dict, model: str, B: int, seed: int) -> dict[str, dict]:
    """Compute official UniProt-grouped category stats + Non-Stab + Macro 5-cat + All (flat assay mean)."""
    cats = pg['categories']
    ups = pg['uniprots']
    hr_df = pd.DataFrame(pg['hr'][model], index=pg['dms_ids'], columns=['s1', 's2', 's3'])
    mg_df = pd.DataFrame(pg['mg'][model], index=pg['dms_ids'], columns=['s1', 's2', 's3'])

    # Collapse per (UniProt_ID, category) identically to PG.boot_pgym_categories
    u_hr, uidx_by_cat, _ = PG.collapse_by_uniprot_category(hr_df, cats, ups)
    u_mg, _, _ = PG.collapse_by_uniprot_category(mg_df, cats, ups)

    out: dict[str, dict] = {}
    # Per-category (UniProt-grouped)
    for ci_i, (cat_k, _) in enumerate(PG_CATS_DISPLAY):
        idx = uidx_by_cat[cat_k]
        st = _paired_unit_seed_stats(u_hr[idx], u_mg[idx], B=B, seed=seed + 10 + ci_i, p_method='wilcoxon')
        st['n_assays'] = int((cats == cat_k).sum())
        st['n_units'] = int(len(idx))
        out[cat_k] = st

    # Non-Stability (all unique (UniProt_ID, category) units across the 4 non-stability categories)
    ns_idx = np.concatenate([uidx_by_cat[c] for c in NONSTAB_CATS])
    st_ns = _paired_unit_seed_stats(u_hr[ns_idx], u_mg[ns_idx], B=B, seed=seed + 20, p_method='wilcoxon')
    st_ns['n_assays'] = int(cats.isin(NONSTAB_CATS).sum())
    st_ns['n_units'] = int(len(ns_idx))
    out['Non-Stability'] = st_ns

    # All (all unique (UniProt_ID, category) units across all 5 categories, + flat assay count)
    all_idx = np.concatenate([uidx_by_cat[c] for c, _ in PG_CATS_DISPLAY])
    st_all = _paired_unit_seed_stats(u_hr[all_idx], u_mg[all_idx], B=B, seed=seed + 21, p_method='wilcoxon')
    st_all['n_assays'] = int(len(cats))
    st_all['n_units'] = int(len(all_idx))
    out['All_units'] = st_all

    # Official Macro 5-category average (category-stratified paired [unit × independent-seed] bootstrap)
    rng = np.random.default_rng(seed + 30)
    wh = rng.multinomial(3, [1.0 / 3.0] * 3, size=B) / 3.0
    wm = rng.multinomial(3, [1.0 / 3.0] * 3, size=B) / 3.0
    cat_pts_hr, cat_pts_mg = [], []
    cat_reps_hr = np.zeros((B, len(PG_CATS_DISPLAY)), dtype=float)
    cat_reps_mg = np.zeros((B, len(PG_CATS_DISPLAY)), dtype=float)
    for ci_i, (cat_k, _) in enumerate(PG_CATS_DISPLAY):
        idx = uidx_by_cat[cat_k]
        ah = u_hr[idx]
        am = u_mg[idx]
        ok = np.isfinite(np.nanmean(ah, axis=1)) & np.isfinite(np.nanmean(am, axis=1))
        ah, am = ah[ok], am[ok]
        cat_pts_hr.append(float(np.mean(np.nanmean(ah, axis=1))))
        cat_pts_mg.append(float(np.mean(np.nanmean(am, axis=1))))
        picks = rng.integers(0, len(ah), size=(B, len(ah)))
        for b in range(B):
            p = picks[b]
            cat_reps_hr[b, ci_i] = float(np.dot(wh[b], np.nanmean(ah[p], axis=0)))
            cat_reps_mg[b, ci_i] = float(np.dot(wm[b], np.nanmean(am[p], axis=0)))

    reps_macro_d = cat_reps_mg.mean(axis=1) - cat_reps_hr.mean(axis=1)
    lo_m, hi_m = np.percentile(reps_macro_d, [2.5, 97.5])
    p_boot_m = 2.0 * min(float(np.mean(reps_macro_d <= 0.0)), float(np.mean(reps_macro_d >= 0.0)))
    # Win % across the 5 categories (and also store unit win %)
    cat_wins = 100.0 * float(np.mean(np.array(cat_pts_mg) > np.array(cat_pts_hr)))
    out['Macro_5cat'] = dict(
        n=int(len(all_idx)),
        n_assays=int(len(cats)),
        n_units=int(len(all_idx)),
        hr=float(np.mean(cat_pts_hr)),
        mg=float(np.mean(cat_pts_mg)),
        delta=float(np.mean(cat_pts_mg) - np.mean(cat_pts_hr)),
        lo=float(lo_m),
        hi=float(hi_m),
        win=st_all['win'],
        cat_wins=cat_wins,
        p=p_boot_m,
        p_boot=p_boot_m,
        p_wilc=st_all['p_wilc'],
    )
    return out


def _paired_ext8_avg_stats(ext_per_ds: dict, model: str, B: int, seed: int) -> dict:
    """8-set average across mutually held-out MAIN_EXT8 with shared protein-cluster × independent-seed bootstrap."""
    # Point estimates: 3-seed mean Spearman's rho per dataset, averaged across 8 sets
    pts_hr, pts_mg = [], []
    ds_arrays = []
    all_clusters: set[str] = set()
    for ds in MAIN_EXT8:
        entry = ext_per_ds[ds]
        ah = entry['hr'].get(model)
        am = entry['mg'].get(model)
        if ah is None or am is None:
            return dict(n=0, hr=np.nan, mg=np.nan, delta=np.nan, lo=np.nan, hi=np.nan, win=np.nan, p=np.nan, p_boot=np.nan, n_variants=0, n_clusters=0)
        y = entry['y']
        cl = entry['clusters']
        all_clusters.update(cl.tolist())
        rh = float(np.mean([_safe_rho(ah[s], y) for s in range(3)]))
        rm = float(np.mean([_safe_rho(am[s], y) for s in range(3)]))
        pts_hr.append(rh)
        pts_mg.append(rm)
        ds_arrays.append((ds, y, cl, ah, am))

    uniq_cl = sorted(all_clusters)
    cl_to_i = {c: i for i, c in enumerate(uniq_cl)}
    n_cl = len(uniq_cl)
    # Pre-map each dataset's cluster indices
    ds_cl_idx = [np.array([cl_to_i[c] for c in cl], dtype=int) for _, _, cl, _, _ in ds_arrays]

    # Pre-sort y and per-seed predictions ONCE per dataset for O(N) weighted Spearman across B draws
    ds_pre = []
    for (ds, y, _, ah, am), cidx in zip(ds_arrays, ds_cl_idx):
        ok = np.isfinite(y) & np.all(np.isfinite(ah), axis=0) & np.all(np.isfinite(am), axis=0)
        py = _PreSortedRanks(y[ok])
        pah = [_PreSortedRanks(ah[s, ok]) for s in range(3)]
        pam = [_PreSortedRanks(am[s, ok]) for s in range(3)]
        ds_pre.append((py, pah, pam, cidx[ok]))

    rng = np.random.default_rng(seed)
    # Shared cluster draws across all 8 datasets (accounts for overlapping ProTherm clusters!)
    cl_counts = rng.multinomial(n_cl, [1.0 / n_cl] * n_cl, size=B)  # (B, n_cl)
    wh = rng.multinomial(3, [1.0 / 3.0] * 3, size=B) / 3.0
    wm = rng.multinomial(3, [1.0 / 3.0] * 3, size=B) / 3.0

    reps_d = np.empty(B, dtype=float)
    for b in range(B):
        cc = cl_counts[b]
        rh_sum, rm_sum, k_ok = 0.0, 0.0, 0
        wh_b, wm_b = wh[b], wm[b]
        for py, pah, pam, cidx in ds_pre:
            w = cc[cidx].astype(np.float64)
            rh_b = sum(wh_b[s] * _weighted_spearman_presorted(pah[s], py, w) for s in range(3) if wh_b[s] > 0.0)
            rm_b = sum(wm_b[s] * _weighted_spearman_presorted(pam[s], py, w) for s in range(3) if wm_b[s] > 0.0)
            if np.isfinite(rh_b) and np.isfinite(rm_b):
                rh_sum += rh_b
                rm_sum += rm_b
                k_ok += 1
        reps_d[b] = (rm_sum - rh_sum) / k_ok if k_ok else np.nan

    lo, hi = np.percentile(reps_d, [2.5, 97.5])
    p_boot = 2.0 * min(float(np.mean(reps_d <= 0.0)), float(np.mean(reps_d >= 0.0)))
    n_wins = int(sum(m > h for h, m in zip(pts_hr, pts_mg)))
    return dict(
        n=8,
        n_variants=int(sum(ext_per_ds[ds]['n_kept'] for ds in MAIN_EXT8)),
        n_clusters=n_cl,
        hr=float(np.mean(pts_hr)),
        mg=float(np.mean(pts_mg)),
        delta=float(np.mean(pts_mg) - np.mean(pts_hr)),
        lo=float(lo),
        hi=float(hi),
        win=100.0 * n_wins / 8.0,
        n_wins=n_wins,
        p=p_boot,
        p_boot=p_boot,
        per_ds=dict(zip(MAIN_EXT8, zip(pts_hr, pts_mg))),
    )


def _paired_pool12_stats(pool12: dict, model: str, B: int, seed: int) -> dict:
    """Pooled & deduplicated 12-set Figure 3d thermostability with joint [cluster × independent-seed] bootstrap."""
    ah = pool12['hr'][model]
    am = pool12['mg'][model]
    y = pool12['y']
    cl = pool12['clusters']
    # Restrict to rows finite in BOTH HR and Canonical (for ME/ThermoMPNN/SPURS, M1261-only rows lack Canonical)
    ok = np.all(np.isfinite(ah), axis=0) & np.all(np.isfinite(am), axis=0) & np.isfinite(y)
    ah, am, y, cl = ah[:, ok], am[:, ok], y[ok], cl[ok]
    n_var = int(ok.sum())
    uniq_cl, inv_cl = np.unique(cl, return_inverse=True)
    n_cl = len(uniq_cl)

    pt_hr = float(np.mean([_safe_rho(ah[s], y) for s in range(3)]))
    pt_mg = float(np.mean([_safe_rho(am[s], y) for s in range(3)]))

    # Per-cluster Win % across clusters with >= 5 variants (informative secondary summary)
    cl_wins, cl_tot = 0, 0
    for ci in range(n_cl):
        m = (inv_cl == ci)
        if int(m.sum()) < 5:
            continue
        rh_c = float(np.mean([_safe_rho(ah[s, m], y[m]) for s in range(3)]))
        rm_c = float(np.mean([_safe_rho(am[s, m], y[m]) for s in range(3)]))
        if np.isfinite(rh_c) and np.isfinite(rm_c):
            cl_tot += 1
            if rm_c > rh_c:
                cl_wins += 1

    py = _PreSortedRanks(y)
    pah = [_PreSortedRanks(ah[s]) for s in range(3)]
    pam = [_PreSortedRanks(am[s]) for s in range(3)]

    rng = np.random.default_rng(seed)
    cl_counts = rng.multinomial(n_cl, [1.0 / n_cl] * n_cl, size=B)
    wh = rng.multinomial(3, [1.0 / 3.0] * 3, size=B) / 3.0
    wm = rng.multinomial(3, [1.0 / 3.0] * 3, size=B) / 3.0

    reps_d = np.empty(B, dtype=float)
    for b in range(B):
        w = cl_counts[b, inv_cl].astype(np.float64)
        wh_b, wm_b = wh[b], wm[b]
        rh_b = sum(wh_b[s] * _weighted_spearman_presorted(pah[s], py, w) for s in range(3) if wh_b[s] > 0.0)
        rm_b = sum(wm_b[s] * _weighted_spearman_presorted(pam[s], py, w) for s in range(3) if wm_b[s] > 0.0)
        reps_d[b] = rm_b - rh_b

    lo, hi = np.percentile(reps_d, [2.5, 97.5])
    p_boot = 2.0 * min(float(np.mean(reps_d <= 0.0)), float(np.mean(reps_d >= 0.0)))
    return dict(
        n=n_var,
        n_total_pool=int(pool12['n_variants']),
        n_clusters=n_cl,
        hr=pt_hr,
        mg=pt_mg,
        delta=pt_mg - pt_hr,
        lo=float(lo),
        hi=float(hi),
        win=(100.0 * cl_wins / cl_tot) if cl_tot else np.nan,
        cl_ge5=cl_tot,
        p=p_boot,
        p_boot=p_boot,
    )


def _fmt_p(p: float, B: int, is_boot: bool = False) -> str:
    if not np.isfinite(p):
        return '---'
    if is_boot:
        floor = 2.0 / B
        if p < floor:
            if B >= 10000:
                return r'$<2\times 10^{-4}$'
            if B >= 1000:
                return r'$<2\times 10^{-3}$'
            return rf'$<{floor:.2f}$'
        if p < 1e-3:
            exp = int(np.floor(np.log10(max(p, 1e-300))))
            mant = p / (10.0 ** exp)
            if round(mant, 1) >= 10.0:
                mant /= 10.0
                exp += 1
            return rf'${mant:.1f}\times 10^{{{exp}}}$'
        if p < 0.01:
            return f'{p:.4f}'
        return f'{p:.3f}'
    if p < 1e-3:
        exp = int(np.floor(np.log10(max(p, 1e-300))))
        mant = p / (10.0 ** exp)
        if round(mant, 1) >= 10.0:
            mant /= 10.0
            exp += 1
        return rf'${mant:.1f}\times 10^{{{exp}}}$'
    if p < 0.01:
        return f'{p:.4f}'
    return f'{p:.3f}'


def _append_dagger(p_str: str) -> str:
    if p_str.endswith('$'):
        return p_str[:-1] + r'^\dagger$'
    return p_str + r'$^\dagger$'


def _fmt_signed(v: float, digits: int = 4) -> str:
    if not np.isfinite(v):
        return '---'
    s = f'{v:+.{digits}f}'
    return s.replace('-', '$-$') if v < 0 else s


def _fmt_delta_cell(d: float, lo: float, hi: float, sig: bool = False) -> str:
    if not np.isfinite(d):
        return '---'
    d_str = _fmt_signed(d, 4)
    lo_str = _fmt_signed(lo, 4)
    hi_str = _fmt_signed(hi, 4)
    if sig:
        d_str = rf'\textbf{{{d_str}}}'
    return rf'{d_str} [{lo_str}, {hi_str}]'


def _stars(p: float, is_boot: bool = False, B: int = 100) -> str:
    if not np.isfinite(p):
        return ''
    if is_boot and B < 1000:
        if p < 0.02:
            return r'$^{*}$'
        if p < 0.05:
            return r'$^{*}$'
        return ''
    if p < 1e-3:
        return r'$^{***}$'
    if p < 1e-2:
        return r'$^{**}$'
    if p < 0.05:
        return r'$^{*}$'
    return ''


def build_tables(B: int = 100, refresh: bool = False) -> Path:
    if CACHE_PATH.exists() and not refresh:
        print(f'[cache] Loading cached mutually held-out arrays from {CACHE_PATH}', flush=True)
        with open(CACHE_PATH, 'rb') as fh:
            bundle = pickle.load(fh)
    else:
        bundle = _extract_all_data()

    print(f'[5/5] Computing paired HR vs. Canonical statistics (B = {B:,})...', flush=True)

    # Compute full stats for every transfer model
    all_stats: dict[str, dict[str, dict]] = {}
    for mi, m in enumerate(MODELS_ORDER):
        s_base = 1000 + mi * 100
        ext8_st = _paired_ext8_avg_stats(bundle['ext_per_ds'], m, B=B, seed=s_base + 1)
        pool12_st = _paired_pool12_stats(bundle['pool12'], m, B=B, seed=s_base + 2)
        pg_st = _paired_pgym_stats(bundle['pgym'], m, B=B, seed=s_base + 3)
        dom_st = _paired_unit_seed_stats(bundle['domainome']['hr'][m], bundle['domainome']['mg'][m], B=B, seed=s_base + 40, p_method='wilcoxon')
        dom_st['n_variants'] = bundle['domainome']['n_variants']

        mg_hr, mg_mg = bundle['mgnify']['hr'].get(m), bundle['mgnify']['mg'].get(m)
        if mg_hr is not None and mg_mg is not None:
            mgn_st = _paired_unit_seed_stats(mg_hr, mg_mg, B=B, seed=s_base + 50, p_method='wilcoxon')
            mgn_st['n_variants'] = bundle['mgnify']['n_variants']
        else:
            mgn_st = None

        rk_hr, rk_mg = bundle['rocklin']['hr'].get(m), bundle['rocklin']['mg'].get(m)
        if rk_hr is not None and rk_mg is not None:
            rk_st = _paired_unit_seed_stats(rk_hr, rk_mg, B=B, seed=s_base + 60, p_method='wilcoxon')
            rk_st['n_variants'] = bundle['rocklin']['n_variants']
        else:
            rk_st = None

        all_stats[m] = {
            'ext8_avg': ext8_st,
            'pool12': pool12_st,
            'pgym': pg_st,
            'domainome': dom_st,
            'mgnify': mgn_st,
            'rocklin': rk_st,
        }

    # Export machine-readable source data CSVs
    src_dir = results_dir('supplementary_figs', create=True) / 'source_data'
    msr = all_stats['ESM-MSR']
    rows_a = [
        ('External Thermostability', 'Main-text thermostability (8-set avg.)', f"8 sets ({msr['ext8_avg']['n_variants']:,} rows; {msr['ext8_avg']['n_clusters']} cl.)", msr['ext8_avg'], True),
        ('External Thermostability', 'External thermostability (Fig. 3d pooled, dedup.)', f"{msr['pool12']['n']:,} / 10,123 vars ({msr['pool12']['n_clusters']} cl.)", msr['pool12'], True),
        ('Held-Out OOD', 'ProteinGym (Macro 5-category avg.)', f"{msr['pgym']['Macro_5cat']['n_assays']} assays ({msr['pgym']['Macro_5cat']['n_units']} units)", {**msr['pgym']['Macro_5cat'], 'win': msr['pgym']['Macro_5cat']['cat_wins']}, True),
        ('Held-Out OOD', 'ProteinGym (All UniProt-cat units)', f"{msr['pgym']['All_units']['n_assays']} assays ({msr['pgym']['All_units']['n_units']} units)", msr['pgym']['All_units'], False),
        ('Held-Out OOD', '  — Non-Stability (4 categories)', f"{msr['pgym']['Non-Stability']['n_assays']} assays ({msr['pgym']['Non-Stability']['n_units']} units)", msr['pgym']['Non-Stability'], False),
        ('Held-Out OOD', '  — Stability', f"{msr['pgym']['Stability']['n_assays']} assays ({msr['pgym']['Stability']['n_units']} units)", msr['pgym']['Stability'], False),
        ('Held-Out OOD', '  — Expression', f"{msr['pgym']['Expression']['n_assays']} assays ({msr['pgym']['Expression']['n_units']} units)", msr['pgym']['Expression'], False),
        ('Held-Out OOD', '  — Activity', f"{msr['pgym']['Activity']['n_assays']} assays ({msr['pgym']['Activity']['n_units']} units)", msr['pgym']['Activity'], False),
        ('Held-Out OOD', '  — Binding', f"{msr['pgym']['Binding']['n_assays']} assays ({msr['pgym']['Binding']['n_units']} units)", msr['pgym']['Binding'], False),
        ('Held-Out OOD', '  — Organismal Fitness', f"{msr['pgym']['OrganismalFitness']['n_assays']} assays ({msr['pgym']['OrganismalFitness']['n_units']} units)", msr['pgym']['OrganismalFitness'], False),
        ('Held-Out OOD', 'Domainome (per-domain)', f"{msr['domainome']['n']:,} domains ({msr['domainome']['n_variants']:,} vars)", msr['domainome'], False),
        ('Held-Out OOD', 'MGnify Stability (per-WT)', f"{msr['mgnify']['n']:,} WTs ({msr['mgnify']['n_variants']:,} vars)", msr['mgnify'], False),
        ('Held-Out OOD', 'Rocklin De Novo Designs (per-WT)', f"{msr['rocklin']['n']:,} WTs ({msr['rocklin']['n_variants']:,} vars)", msr['rocklin'], False),
    ]
    df_a = pd.DataFrame([
        dict(
            section=sec, benchmark=bname, units=ustr,
            hr_rho=st['hr'], canonical_rho=st['mg'], delta=st['delta'],
            ci_lo=st['lo'], ci_hi=st['hi'], win_pct=st['win'],
            p_value=st['p'], p_boot=st.get('p_boot', np.nan), p_wilcoxon=st.get('p_wilc', np.nan),
            p_type=('paired_bootstrap' if is_b else 'paired_wilcoxon'), B=B,
        )
        for sec, bname, ustr, st, is_b in rows_a
    ])
    atomic_to_csv(df_a, src_dir / '_table_S5d_esm_msr_paired.csv', index=False)

    rows_b = []
    for m in MODELS_ORDER:
        stm = all_stats[m]
        for bkey, bdisp, st, is_b in [
            ('ext8_avg', 'Thermo 8-set avg.', stm['ext8_avg'], True),
            ('pool12', 'Thermo pooled (Fig. 3d)', stm['pool12'], True),
            ('pg_macro', 'ProteinGym (Macro 5-cat)', stm['pgym']['Macro_5cat'], True),
            ('pg_nonstab', 'ProteinGym (Non-Stab)', stm['pgym']['Non-Stability'], False),
            ('domainome', 'Domainome', stm['domainome'], False),
            ('mgnify', 'MGnify', stm['mgnify'], False),
            ('rocklin', 'Rocklin de novo', stm['rocklin'], False),
        ]:
            if st is None:
                rows_b.append(dict(model=m, benchmark=bkey, label=bdisp, n=0, hr_rho=np.nan, canonical_rho=np.nan, delta=np.nan, ci_lo=np.nan, ci_hi=np.nan, p_value=np.nan, p_type='not_eval', B=B))
            else:
                rows_b.append(dict(model=m, benchmark=bkey, label=bdisp, n=st['n'], hr_rho=st['hr'], canonical_rho=st['mg'], delta=st['delta'], ci_lo=st['lo'], ci_hi=st['hi'], p_value=st['p'], p_type=('paired_bootstrap' if is_b else 'paired_wilcoxon'), B=B))
    df_b = pd.DataFrame(rows_b)
    atomic_to_csv(df_b, src_dir / '_table_S5d_all_models_paired.csv', index=False)

    # Print console summary
    print('\n=== SUBTABLE A: ESM-MSR (HR vs. Canonical MegaScale on Mutually Held-Out Data) ===')
    print(df_a[['benchmark', 'units', 'hr_rho', 'canonical_rho', 'delta', 'ci_lo', 'ci_hi', 'win_pct', 'p_value']].to_string(index=False, float_format=lambda x: f'{x:.4f}' if abs(x) < 10 else f'{x:.1f}'))
    print('\n  Per-dataset breakdown of mutually held-out EXT8 for ESM-MSR:')
    for ds, (rh, rm) in msr['ext8_avg']['per_ds'].items():
        print(f'    {ds:7s}: HR={rh:.4f}, Canonical={rm:.4f}, delta={rm-rh:+.4f}')
    print('\n=== SUBTABLE B: ALL TRANSFER MODELS (delta = Canonical - HR) ===')
    piv = df_b.pivot(index='model', columns='label', values='delta').reindex(MODELS_ORDER)
    print(piv.to_string(float_format=lambda x: f'{x:+.4f}'))

    # ------------------------------------------------------------------------------------------
    # Build LaTeX: Subtable A (ESM-MSR full paired table) + Subtable B (All transfer models)
    # ------------------------------------------------------------------------------------------
    b_tex = f'{B:,}'.replace(',', '{,}')
    n_p12 = msr['pool12']['n']
    n_p12_cl = msr['pool12']['n_clusters']
    n_p12_s = bundle['pool12']['n_singles']
    n_p12_m = bundle['pool12']['n_multi']
    n_p12_cl5 = msr['pool12']['cl_ge5']
    n_e8_v = msr['ext8_avg']['n_variants']
    n_e8_cl = msr['ext8_avg']['n_clusters']
    n_e8_w = msr['ext8_avg']['n_wins']

    tex_a_lines = [
        r'\begin{table}[H]',
        r'\centering',
        (
            r'\caption{\textbf{Paired Comparison of Homology-Restricted vs.\ Canonical MegaScale Training Splits for ESM-MSR on Mutually Held-Out Benchmarks}. '
            r'Every benchmark is restricted to the exact intersection of units passing the four-part sequence + structure homology filter '
            r'(MMseqs2 $E \le 10^{-3}$, BLOSUM62 shorter-chain local identity $>0.40$, Foldseek $E \le 10^{-3}$, or Foldseek TM-score $>0.70$) '
            r'against \emph{both} Homology-Restricted (HR) train+validation (195 domains; 36.6\% natural) and Canonical MegaScale (\texttt{mega\_splits}) train+validation (270 domains; 61.5\% natural), '
            r"eliminating test-set composition and homology confounds. Both models use identical architecture, loss, and hyperparameters (triplicate-seed mean Spearman's $\rho$, deployed singles-for-singles / Dual-view-for-multi readout). "
            rf'\textbf{{External Thermostability}}: (i) unweighted average across the 8 main-text benchmarks (Ssym, S461, K2369, S783, S2648, Q3421, S8754, PTMUL; {n_e8_v:,} mutually held-out rows across {n_e8_cl} protein clusters), and '
            rf'(ii) the Figure~3d pooled and mean-deduplicated 12-set experimental $\Delta\Delta G$ benchmark (10,123 full unique variants reduced under mutual holdout to $n={n_p12:,}$ unique variants [{n_p12_s:,} singles + {n_p12_m:,} multi-mutants] across {n_p12_cl} protein clusters; Win~\%$^{{\ddagger}}$ is computed across the {n_p12_cl5} clusters with $\ge 5$ variants). '
            r"\textbf{Held-Out OOD}: ProteinGym aggregates assays sharing the same (\texttt{UniProt\_ID}, Selection Type) prior to category averaging, matching Table~\ref{tab:si_proteingym_all_models_categories}; Domainome, MGnify ($\ge 10$ in-range variants), and Rocklin de novo ($\ge 10$ in-range variants) report per-domain / per-WT mean Spearman's $\rho$. "
            rf'95\% confidence intervals for $\Delta = \rho_{{\text{{Canonical}}}} - \rho_{{\text{{HR}}}}$ are computed via paired joint [unit/cluster $\times$ independent training seed] bootstrap ($B={b_tex}$), propagating both unit and independent-seed variance. '
            r'Two-sided paired $p$-values use exact paired Wilcoxon signed-rank tests on per-unit triplicate means where per-unit scores are defined, and two-sided paired bootstrap ($^\dagger$) on dataset-averaged, pooled, and macro-averaged rows. '
            r'Bold $\Delta$ entries denote two-sided $p < 0.05$ (uncorrected).}'
        ),
        r'\label{tab:si_split_paired_esm_msr}',
        r'\resizebox{\textwidth}{!}{%',
        r'\begin{tabular}{llccccc}',
        r'\toprule',
        r'Benchmark & Mutually held-out units & HR ($\rho$) & Canonical ($\rho$) & $\Delta$ (Canonical $-$ HR) [95\% CI] & Win \% & Paired $p$ \\',
        r'\midrule',
        r'\multicolumn{7}{l}{\textbf{External Thermostability (Mutually Held-Out)}} \\',
        r'\midrule',
    ]

    def _add_row_a(label_tex: str, units_tex: str, st: dict, is_boot: bool, win_note: str = ''):
        sig = np.isfinite(st['p']) and (st['p'] < 0.05)
        hr_s = f"{st['hr']:.4f}"
        mg_s = f"{st['mg']:.4f}"
        if sig and st['delta'] > 0:
            mg_s = rf'\textbf{{{mg_s}}}'
        elif sig and st['delta'] < 0:
            hr_s = rf'\textbf{{{hr_s}}}'
        d_cell = _fmt_delta_cell(st['delta'], st['lo'], st['hi'], sig=sig)
        w_cell = f"{st['win']:.1f}\\%{win_note}" if np.isfinite(st['win']) else '---'
        p_raw = _fmt_p(st['p'], B=B, is_boot=is_boot)
        p_cell = _append_dagger(p_raw) if is_boot else p_raw
        tex_a_lines.append(f'{label_tex} & {units_tex} & {hr_s} & {mg_s} & {d_cell} & {w_cell} & {p_cell} \\\\')

    _add_row_a(
        r'Main-text thermostability (8-set avg.)',
        rf'8 sets ({n_e8_v:,} rows; {n_e8_cl} cl.)',
        msr['ext8_avg'], is_boot=True, win_note=f' ({n_e8_w}/8)',
    )
    _add_row_a(
        r'External thermostability (Fig.\ 3d pooled, dedup.)',
        rf'{n_p12:,} / 10,123 vars ({n_p12_cl} cl.)',
        msr['pool12'], is_boot=True, win_note=r'$^\ddagger$',
    )

    tex_a_lines.extend([
        r'\midrule',
        r'\multicolumn{7}{l}{\textbf{Held-Out Out-of-Distribution Benchmarks (Mutually Held-Out)}} \\',
        r'\midrule',
    ])

    pg = msr['pgym']
    _add_row_a(
        r'ProteinGym (Macro 5-category avg.)',
        rf"{pg['Macro_5cat']['n_assays']} assays ({pg['Macro_5cat']['n_units']} units)",
        {**pg['Macro_5cat'], 'win': pg['Macro_5cat']['cat_wins']}, is_boot=True,
        win_note=f" ({int(round(pg['Macro_5cat']['cat_wins'] * 5 / 100))}/5)",
    )
    _add_row_a(
        r'ProteinGym (All UniProt-cat.\ units)',
        rf"{pg['All_units']['n_assays']} assays ({pg['All_units']['n_units']} units)",
        pg['All_units'], is_boot=False,
    )
    _add_row_a(
        r'\quad --- Non-Stability (4 categories)',
        rf"{pg['Non-Stability']['n_assays']} assays ({pg['Non-Stability']['n_units']} units)",
        pg['Non-Stability'], is_boot=False,
    )
    for cat_k, cat_disp in PG_CATS_DISPLAY:
        _add_row_a(
            rf'\quad --- {cat_disp}',
            rf"{pg[cat_k]['n_assays']} assays ({pg[cat_k]['n_units']} units)",
            pg[cat_k], is_boot=False,
        )
    _add_row_a(
        r'Domainome (per-domain)',
        rf"{msr['domainome']['n']:,} domains ({msr['domainome']['n_variants']:,} vars)",
        msr['domainome'], is_boot=False,
    )
    _add_row_a(
        r'MGnify Stability (per-WT)',
        rf"{msr['mgnify']['n']:,} WTs ({msr['mgnify']['n_variants']:,} vars)",
        msr['mgnify'], is_boot=False,
    )
    _add_row_a(
        r'Rocklin De Novo Designs (per-WT)',
        rf"{msr['rocklin']['n']:,} WTs ({msr['rocklin']['n_variants']:,} vars)",
        msr['rocklin'], is_boot=False,
    )

    tex_a_lines.extend([
        r'\bottomrule',
        r'\end{tabular}',
        r'}',
        r'\end{table}',
    ])

    # Subtable B: All 5 transfer models across the 7 headline mutually held-out benchmarks
    n_me_p12 = all_stats['MutateEverything']['pool12']['n']
    n_pg_tot_u = msr['pgym']['All_units']['n']
    n_s05_u = all_stats['ESM-MSR σ=0.5']['pgym']['All_units']['n']
    n_me_u = all_stats['MutateEverything']['pgym']['All_units']['n']
    n_s05_a = int(np.isfinite(np.nanmean(bundle['pgym']['mg']['ESM-MSR σ=0.5'], axis=1)).sum())
    n_me_a = int(np.isfinite(np.nanmean(bundle['pgym']['mg']['MutateEverything'], axis=1)).sum())
    n_pg_tot_a = len(bundle['pgym']['dms_ids'])
    tex_b_lines = [
        r'\begin{table}[H]',
        r'\centering',
        (
            r'\caption{\textbf{Cross-Architecture Split Sensitivity Across All Transfer-Learned Models on Mutually Held-Out Benchmarks}. '
            r'Each cell reports $\Delta\rho = \rho_{\text{Canonical}} - \rho_{\text{HR}}$ (with HR $\rightarrow$ Canonical triplicate-seed means in parentheses) '
            r'on the exact same mutually held-out subsets as Table~\ref{tab:si_split_paired_esm_msr}. '
            r'Significance markers denote two-sided paired tests ($^{*}p<0.05$, $^{**}p<10^{-2}$, $^{***}p<10^{-3}$; paired Wilcoxon on per-unit columns, '
            rf'paired joint [cluster/unit $\times$ independent-seed] bootstrap at $B={b_tex}$ on Thermo 8-set avg., Thermo pooled, and ProteinGym Macro 5-cat.). '
            rf'On the Figure~3d 12-set pooled thermostability benchmark, Mutate Everything, ThermoMPNN, and SPURS cover \textsuperscript{{\textcolor{{orange!80!black}}{{\textbf{{11/12}}}}}} sets ({n_me_p12:,}/{n_p12:,} mutually held-out variants; M1261 lacks Canonical MegaScale baseline runs). '
            rf'On ProteinGym, ESM-MSR ($\sigma=0.5$) covers {n_s05_a}/{n_pg_tot_a} mutually held-out assays ({n_s05_u}/{n_pg_tot_u} units; missing long $>2{{,}}000$-aa assays) and Mutate Everything covers {n_me_a}/{n_pg_tot_a} assays ({n_me_u}/{n_pg_tot_u} units). '
            r'\textcolor{red!70!black}{\textit{[not eval.]}} marks MGnify for Mutate Everything (Canonical MegaScale checkpoint not evaluated on MGnify).}'
        ),
        r'\label{tab:si_split_paired_all_models}',
        r'\resizebox{\textwidth}{!}{%',
        r'\begin{tabular}{lccccccc}',
        r'\toprule',
        r'Model & Thermo (8-set avg.) & Thermo (Fig.\ 3d pool) & PGym (Macro 5-cat.) & PGym (Non-Stab.) & Domainome (275) & MGnify (3,602) & Rocklin (494) \\',
        r'\midrule',
    ]

    for m in MODELS_ORDER:
        stm = all_stats[m]
        cells = [DISPLAY_NAME[m]]
        for key_spec in [
            ('ext8_avg', stm['ext8_avg'], True, ''),
            ('pool12', stm['pool12'], True, (r'\,\textsuperscript{\textcolor{orange!80!black}{\textbf{11/12}}}' if stm['pool12']['n'] < n_p12 else '')),
            ('pg_macro', stm['pgym']['Macro_5cat'], True, ''),
            ('pg_nonstab', stm['pgym']['Non-Stability'], False, ''),
            ('domainome', stm['domainome'], False, ''),
            ('mgnify', stm['mgnify'], False, ''),
            ('rocklin', stm['rocklin'], False, ''),
        ]:
            _, st, is_b, badge = key_spec
            if st is None or not np.isfinite(st['delta']):
                cells.append(r'\textcolor{red!70!black}{\textit{[not eval.]}}')
                continue
            d_s = _fmt_signed(st['delta'], 3)
            st_s = _stars(st['p'], is_boot=is_b, B=B)
            if st_s:
                d_s = rf'\textbf{{{d_s}}}{st_s}'
            cells.append(rf"{d_s}{badge} \scriptsize{{({st['hr']:.3f}$\to${st['mg']:.3f})}}")
        tex_b_lines.append(' & '.join(cells) + r' \\')

    tex_b_lines.extend([
        r'\bottomrule',
        r'\end{tabular}',
        r'}',
        r'\end{table}',
    ])

    out_path = results_dir('supplementary_figs', create=True) / 'tables' / 'table_S5d_split_comparison_mutually_heldout.tex'
    atomic_write_text(out_path, '\n'.join(tex_a_lines) + '\n\n' + '\n'.join(tex_b_lines) + '\n')
    print(f'\nWrote LaTeX table: {out_path}')
    for m in MODELS_ORDER:
        print(f"  pool12 coverage {m:18s}: {all_stats[m]['pool12']['n']:,}/{n_p12:,}")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--B', type=int, default=100, help='Bootstrap replicate count (100 draft, 1000 pre-pub)')
    ap.add_argument('--refresh', action='store_true', help='Re-extract aligned arrays ignoring cache')
    args = ap.parse_args()
    build_tables(B=args.B, refresh=args.refresh)


if __name__ == '__main__':
    main()
