#!/usr/bin/env python3
"""Build Supplementary Figure _mega_splits_fig3: Canonical MegaScale (mega_splits)
recreation of Main-Text Figure 3 (panels a, b, c, d), with ALL external datasets
strictly filtered by the four-part homology holdout rule against `mega_splits` train + val
(270 parent domains).

Panels:
  a. External thermostability (8 sets filtered against mega_splits train+val, using PTMUL):
     Ssym, S461, K2369, S783, S2648, Q3421, S8754, PTMUL.
     All 10 models present, plus Berger (1982) p_IUT callouts where ESM-MSR beats all clean comparators.
  b. Held-out benchmarks (matching Main Fig. 3b 5-column layout):
     MegaScale test (28 test domains), MGnify avg. (held-out WTs), Rocklin avg. (held-out WTs),
     ProteinGym avg. (131 held-out assays), Domainome avg. (275 held-out domains).
     All canonical transfer models (including Mutate Everything on MGnify & Rocklin) complete.
  c. ProteinGym 5-category Δρ versus canonical independent-masked ESM3-small-open for σ = 0 -> 0.5 -> 1.0
     (131 held-out colored dots; 86 mega_splits train+val-homologous grey x; Holm-adjusted p-values).
  d. External Thermostability (pooled & deduplicated 8 held-out sets incl. PTMUL) vs. Non-Stability
     ProteinGym (125 held-out assays: Expr [18], Act [35], Bind [9], Org. fit. [63])
     continuous 2-way Pareto frontier across all 9 clean models + 36 pairs
     (scale-matched on canonical `tsuboyama_mega_val`).

Usage:
    PYTHONPATH=src:analysis:analysis/scripts:. python analysis/scripts/build_mega_splits_fig3.py --B 1000
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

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
from msr_analysis import models as M
from msr_analysis import proteingym as PG
from msr_analysis import style
from msr_analysis.boot import bootstrap_rho, ci
from msr_analysis.external import EXT_ORDER, seed_frame
from msr_analysis.mgnify import load_mgnify
from msr_analysis.paths import (
    ESM3_S0_PGYM_WT,
    FINAL_PGYM_WT,
    PUBLIC,
    REFERENCE,
    atomic_to_csv,
    atomic_write_text,
    results_dir,
)
from msr_analysis.registry import LABEL, MODELS
from msr_analysis.stats import boot_domain_seeds, holm, make_domain_seed_draws

from pipelines import p04_mgnify_rocklin as p04
from pipelines import p05_summary_main as p05
from _mega_splits_data import (
    FINAL_MGNIFY_S05,
    add_mega_sigma05_to_frame,
    load_mega_ext_frame,
    load_mega_mgnify_rocklin_msr,
    load_mega_pgym_assay_preds,
    load_mega_pgym_per_dms,
    mega_heldout_ids,
)
from _si_esm3_loaders import load_model_on_frame
from pairwise_ensemble_heatmap import EXT8, _extract_model_seeds, _safe_rho


def _weighted_spearman(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y) & (w > 0)
    if int(ok.sum()) < 3:
        return np.nan
    xv, yv, wv = x[ok], y[ok], w[ok]
    if np.ptp(xv) == 0 or np.ptp(yv) == 0:
        return np.nan
    # Weighted midranks via argsort + cumsum
    def _wrank(a: np.ndarray, wt: np.ndarray) -> np.ndarray:
        ord_i = np.argsort(a, kind='mergesort')
        a_s = a[ord_i]
        w_s = wt[ord_i]
        cs = np.cumsum(w_s)
        # Handle ties cleanly
        diff = np.empty(len(a_s) + 1, dtype=bool)
        diff[0] = True
        diff[-1] = True
        diff[1:-1] = a_s[1:] != a_s[:-1]
        starts = np.flatnonzero(diff[:-1])
        ends = np.flatnonzero(diff[1:])
        lo = np.where(starts > 0, cs[np.maximum(starts - 1, 0)], 0.0)
        hi = cs[ends]
        ranks_s = np.repeat(0.5 * (lo + hi), ends - starts + 1)
        out_r = np.empty(len(a_s), dtype=float)
        out_r[ord_i] = ranks_s
        return out_r

    rx = _wrank(xv, wv)
    ry = _wrank(yv, wv)
    sw = float(wv.sum())
    mx = float(np.dot(wv, rx)) / sw
    my = float(np.dot(wv, ry)) / sw
    dx, dy = rx - mx, ry - my
    vx = float(np.dot(wv, dx * dx))
    vy = float(np.dot(wv, dy * dy))
    if vx <= 0 or vy <= 0:
        return np.nan
    return float(np.dot(wv, dx * dy) / np.sqrt(vx * vy))

EXT8_LOW = ['ssym', 's461', 'k2369', 's783', 's2648', 'q3421', 's8754', 'ptmul']
NONSTAB_CATS = ('Expression', 'Activity', 'Binding', 'OrganismalFitness')
ALL5_CATS = ('Stability', 'Expression', 'Activity', 'Binding', 'OrganismalFitness')
CLEAN9_MODELS = [
    'ProSST', 'ProteinMPNN', 'ESM3-small-open',
    'ESM-MSR', 'ESM-MSR σ=0.5', 'MutateEverything', 'ThermoMPNN', 'SPURS', 'Rosetta',
]


def _fmt_piut(p: float) -> str:
    if p <= 1.5e-4:
        return '<10^{-4}'
    if p < 0.01:
        return f'={p:.4f}'
    return f'={p:.3f}'


def _paired_iut_from_reps(reps_by_m: dict[str, np.ndarray], clean_comps: list[str], target: str = 'ESM-MSR') -> float:
    """One-sided Berger (1982) intersection-union p-value: max_c P*(ESM-MSR <= c)."""
    if target not in reps_by_m:
        return np.nan
    r_tgt = np.asarray(reps_by_m[target], dtype=float)
    ps = []
    for c in clean_comps:
        if c == target or c not in reps_by_m:
            continue
        diff = r_tgt - np.asarray(reps_by_m[c], dtype=float)
        fin = diff[np.isfinite(diff)]
        if len(fin) == 0:
            continue
        ps.append(float((int(np.sum(fin <= 0.0)) + 1) / (len(fin) + 1)))
    return float(max(ps)) if ps else np.nan


def _p_to_stars(p: float) -> str:
    if not np.isfinite(p):
        return ''
    if p < 1e-4:
        return '****'
    if p < 1e-3:
        return '***'
    if p < 1e-2:
        return '**'
    if p < 0.05:
        return '*'
    return 'ns'


# ----------------------------------------------------------------------------------------------
# Panel a: External thermostability (8 sets held-out against mega_splits train+val)
# ----------------------------------------------------------------------------------------------
def compute_panel_a(B: int = 100) -> tuple[dict, dict[str, tuple[int, int]], dict[str, D.Frame]]:
    """Compute Panel a summary table on mega_splits train+val held-out EXT8."""
    leak_df = pd.read_csv(REFERENCE / 'leak_audit_matrix.csv')
    # Only GeoDDG-3D and ESM3ΔG carry training overlap after filtering mega_splits train+val!
    leak_pairs: set[tuple[str, str]] = set()
    for raw_m, disp_m in (('GeoDDG-3D', 'GeoDDG-3D'), ('ESM3dG', 'ESM3ΔG')):
        for r in leak_df[leak_df['model'] == raw_m].itertuples():
            sup = str(getattr(r, 'sup', '') or '').strip()
            if sup and sup != 'nan':
                leak_pairs.add((str(r.dataset).lower(), disp_m))

    frames_clean: dict[str, D.Frame] = {}
    counts_info: dict[str, tuple[int, int]] = {}
    iut_a: dict[str, float] = {}
    rows = []
    models_eval = [m for m in EXT_ORDER if m != 'ESM-MSR σ=0.5']

    for ds in EXT8_LOW:
        fr_full = D.load_frame(ds, refresh=False)
        n_orig = len(fr_full.spine)
        fr = load_mega_ext_frame(ds, holdout_clean=True)
        frames_clean[ds] = fr
        counts_info[ds] = (len(fr.spine), n_orig)
        fr_s, keys_used = seed_frame(ds, fr, models=models_eval)
        pt, rp = bootstrap_rho({ds: fr_s}, list(fr_s.preds), kind='mutation', B=B, seed=21, per_protein=False)
        clean_comps = [m for m in models_eval if m != 'ESM-MSR' and (ds, m) not in leak_pairs and m in rp[ds]]
        iut_a[ds] = _paired_iut_from_reps(rp[ds], clean_comps, target='ESM-MSR')
        for m in models_eval:
            if m not in pt[ds]:
                continue
            val = float(pt[ds][m][0])
            lo, hi = ci(rp[ds][m])
            k_used = keys_used.get(m, '')
            m_obj = M.BY_NAME[m]
            ver = ('singles' if m_obj.two_versions and k_used == m_obj.single
                   else ('doubles' if m_obj.two_versions else ''))
            rows.append(dict(
                dataset=ds, model=m, key=k_used, version=ver,
                rho=val, lo=float(lo), hi=float(hi),
                n_kept=len(fr.spine), n_orig=n_orig,
                leak_flag=((ds, m) in leak_pairs),
            ))

    S = pd.DataFrame(rows)
    msr_order = S[S['model'] == 'ESM-MSR'].set_index('dataset')['rho'].to_dict()
    sets = list(EXT8_LOW)  # Keep exact Main Figure 3a column order for direct comparison
    ymin = min(0.10, float(np.floor((np.nanmin(S['lo']) - 0.03) * 20) / 20))
    th = dict(S=S, sets=sets, val=msr_order, models=models_eval, ymin=ymin, iut=iut_a)
    return th, counts_info, frames_clean


# ----------------------------------------------------------------------------------------------
# Panel b: OOD benchmarks (MGnify, Rocklin, ProteinGym, Domainome) held-out vs mega_splits train+val
# ----------------------------------------------------------------------------------------------
def _compute_mgnify_rocklin_clean(B: int = 100) -> dict:
    """Compute per-WT mean Spearman's ρ on mega_splits train+val held-out MGnify & Rocklin
    for split-invariant models + canonical FINAL_p0_mega."""
    results: dict[str, tuple[int, dict]] = {}
    for ds_label, run_key, hold_key, src_dir in (
        ('MGnify', 'all', 'mgnify', 'mgnify'),
        ('Rocklin', 'rdenovo', 'rocklin_denovo', 'rocklin_denovo'),
    ):
        from msr_analysis.paths import FINAL_MGNIFY, MSR_ROOT
        clean_wts = mega_heldout_ids(hold_key)
        # Load FINAL_p0_mega predictions directly (contains uid, code_wt, n_mut, ddG_ML, in_range_1_5, cens)
        p1 = FINAL_MGNIFY / 'FINAL_p0_mega' / 's1' / run_key / 'predictions.csv.gz'
        use_c = ['uid', 'code_wt', 'n_mut', 'ddG_ML', 'in_range_1_5', 'wt_lora_pred', 'combined_pred']
        d0 = pd.read_csv(p1, usecols=use_c, low_memory=False)
        m_ok = d0['in_range_1_5'].astype(bool) & np.isfinite(d0['ddG_ML'].to_numpy(float)) & d0['code_wt'].astype(str).isin(clean_wts)
        d = d0.loc[m_ok].copy()
        vc = d['code_wt'].astype(str).value_counts()
        ge10 = set(vc[vc >= 10].index)
        d = d[d['code_wt'].astype(str).isin(ge10)].reset_index(drop=True)
        ids = d['uid'].astype(str).to_numpy(dtype=object)
        y = d['ddG_ML'].to_numpy(dtype=float)
        n_mut = d['n_mut'].to_numpy()
        codes_str = d['code_wt'].astype(str).to_numpy()
        uniq_wts, code_idx = np.unique(codes_str, return_inverse=True)
        n_wts = len(uniq_wts)

        # Build per-WT (n_wts x n_seeds) ρ matrices for available models
        wt_mats: dict[str, tuple[np.ndarray, bool]] = {}

        # 1. ESM-MSR (FINAL_p0_mega, σ = 1.0 and σ = 0.5, 3 seeds: WT on singles, Dual combined on multi)
        msr_arrs = [np.where(n_mut == 1, d['wt_lora_pred'].to_numpy(float), d['combined_pred'].to_numpy(float))]
        for sd in (2, 3):
            ps = FINAL_MGNIFY / 'FINAL_p0_mega' / f's{sd}' / run_key / 'predictions.csv.gz'
            ds_df = pd.read_csv(ps, usecols=['uid', 'wt_lora_pred', 'combined_pred'], low_memory=False).drop_duplicates('uid').set_index('uid').reindex(ids)
            msr_arrs.append(np.where(n_mut == 1, ds_df['wt_lora_pred'].to_numpy(float), ds_df['combined_pred'].to_numpy(float)))
        wt_mats['ESM-MSR'] = (
            np.column_stack([p04._scaffold_rho_per_seed(code_idx, n_wts, a, y) for a in msr_arrs]),
            False,
        )

        msr05_arrs = []
        for sd in (1, 2, 3):
            ps = FINAL_MGNIFY_S05 / 'FINAL_p0_mega' / f's{sd}' / run_key / 'predictions.csv.gz'
            if ps.exists():
                ds_df = pd.read_csv(ps, usecols=['uid', 'wt_lora_pred', 'combined_pred'], low_memory=False).drop_duplicates('uid').set_index('uid').reindex(ids)
                msr05_arrs.append(np.where(n_mut == 1, ds_df['wt_lora_pred'].to_numpy(float), ds_df['combined_pred'].to_numpy(float)))
        if len(msr05_arrs) == 3:
            wt_mats['ESM-MSR σ=0.5'] = (
                np.column_stack([p04._scaffold_rho_per_seed(code_idx, n_wts, a, y) for a in msr05_arrs]),
                False,
            )

        # 1b. Canonical mega_splits transfer baselines on MGnify & Rocklin: ThermoMPNN-D, SPURS-multi, Mutate Everything St2
        for disp_m, tpl, col in (
            ('ThermoMPNN', 'thermompnn_mega_s{}', 'pred_combined'),
            ('SPURS', 'spurs_mega_s{}', 'SPURS_multi'),
        ):
            bl_arrs = []
            for sd in (1, 2, 3):
                s_bl = p04._read_chunks(tpl, sd, src_dir, col)
                if s_bl is not None and len(s_bl) > 0:
                    bl_arrs.append(s_bl.reindex(ids).to_numpy(float))
            if bl_arrs:
                wt_mats[disp_m] = (
                    np.column_stack([p04._scaffold_rho_per_seed(code_idx, n_wts, a, y) for a in bl_arrs]),
                    False,
                )

        # Canonical Mutate Everything: Stage 1 (singles) + Stage 2 (multi) on Rocklin; Stage 2 (91/91 shards) on MGnify
        me_arrs = []
        is_sing_mr = (n_mut == 1)
        for sd in (1, 2, 3):
            me2_dir = FINAL_MGNIFY / 'baselines' / f'me_mega_st2_s{sd}'
            me1_dir = FINAL_MGNIFY / 'baselines' / f'me_mega_st1_s{sd}'
            if run_key == 'rdenovo':
                f2 = me2_dir / 'results_rocklin_denovo.csv'
                f1 = me1_dir / 'results_rocklin_denovo.csv'
                if f2.exists():
                    dm2 = pd.read_csv(f2, usecols=['pdb_id', 'mut_info', 'scores'])
                    sm2 = pd.Series(dm2['scores'].to_numpy(float), index=(dm2['pdb_id'].astype(str) + '_' + dm2['mut_info'].astype(str)).to_numpy())
                    a2 = sm2[~sm2.index.duplicated()].reindex(ids).to_numpy(float)
                    if f1.exists():
                        dm1 = pd.read_csv(f1, usecols=['pdb_id', 'mut_info', 'scores'])
                        sm1 = pd.Series(dm1['scores'].to_numpy(float), index=(dm1['pdb_id'].astype(str) + '_' + dm1['mut_info'].astype(str)).to_numpy())
                        a1 = sm1[~sm1.index.duplicated()].reindex(ids).to_numpy(float)
                        if np.isfinite(a1[is_sing_mr]).all():
                            a2 = np.where(is_sing_mr, a1, a2)
                    me_arrs.append(a2)
            else:
                fs_mg = sorted(me2_dir.glob('results_mgnify_*.csv'))
                if len(fs_mg) >= 80:
                    dm = pd.concat([pd.read_csv(f, usecols=['pdb_id', 'mut_info', 'scores']) for f in fs_mg], ignore_index=True)
                    sm = pd.Series(dm['scores'].to_numpy(float), index=(dm['pdb_id'].astype(str) + '_' + dm['mut_info'].astype(str)).to_numpy())
                    me_arrs.append(sm[~sm.index.duplicated()].reindex(ids).to_numpy(float))
        if me_arrs:
            wt_mats['MutateEverything'] = (
                np.column_stack([p04._scaffold_rho_per_seed(code_idx, n_wts, a, y) for a in me_arrs]),
                False,
            )

        # 2. Split-invariant Zero-shot: ProSST, ProteinMPNN, ESM3-small-open
        # ProSST: WT-view on MGnify, Dual-view on Rocklin (matching Main Fig 3b)
        ps_wt = p04._read_chunks('prosst', None, src_dir, 'prosst')
        if run_key == 'rdenovo':
            ps_cb = p04._read_prosst_multi_chunks(src_dir, 'comb_pred')
            if ps_cb is not None and ps_wt is not None:
                v_wt = ps_wt.reindex(ids).to_numpy(float)
                v_cb = ps_cb.reindex(ids).to_numpy(float)
                v_ps = np.where(n_mut == 1, v_wt, np.where(np.isfinite(v_cb), v_cb, v_wt))
                wt_mats['ProSST'] = (p04._scaffold_rho_per_seed(code_idx, n_wts, v_ps, y)[:, None], False)
        elif ps_wt is not None:
            v_ps = ps_wt.reindex(ids).to_numpy(float)
            wt_mats['ProSST'] = (p04._scaffold_rho_per_seed(code_idx, n_wts, v_ps, y)[:, None], False)

        # ProteinMPNN (3 seeds if available, else 1)
        pm_arrs = []
        for s_tag in (1, 2, 3):
            s_pm = p04._read_chunks(f'proteinmpnn_s{s_tag}', None, src_dir, 'mpnn_score')
            if s_pm is not None:
                pm_arrs.append(s_pm.reindex(ids).to_numpy(float))
        if not pm_arrs:
            s_pm = p04._read_chunks('proteinmpnn', None, src_dir, 'mpnn_score')
            if s_pm is not None:
                pm_arrs = [s_pm.reindex(ids).to_numpy(float)]
        if pm_arrs:
            wt_mats['ProteinMPNN'] = (
                np.column_stack([p04._scaffold_rho_per_seed(code_idx, n_wts, a, y) for a in pm_arrs]),
                False,
            )

        # ESM3-small-open (independent masking true zero-shot on MGnify/Rocklin)
        # Check catalog independent file first, fallback to _read_esm3_wt
        from msr_analysis.paths import MSR_ROOT
        esm3_ind_p = MSR_ROOT / 'esm3_zeroshot_catalog' / 'esm3-small-open-true-zs' / 'independent' / ('rocklin' if run_key == 'rdenovo' else 'mgnify') / 'predictions.csv.gz'
        if esm3_ind_p.exists():
            hdr_e = set(pd.read_csv(esm3_ind_p, nrows=0).columns)
            use_e = ['uid'] + [c for c in ('wt_lora_pred', 'mt_lora_pred', 'combined_pred') if c in hdr_e]
            de = pd.read_csv(esm3_ind_p, usecols=use_e, low_memory=False).drop_duplicates('uid').set_index('uid').reindex(ids)
            ew = de['wt_lora_pred'].to_numpy(float) if 'wt_lora_pred' in de else np.full(len(ids), np.nan)
            em = de['mt_lora_pred'].to_numpy(float) if 'mt_lora_pred' in de else (de['combined_pred'].to_numpy(float) if 'combined_pred' in de else ew)
            v_e3 = np.where(n_mut == 1, ew, np.where(np.isfinite(em), em, ew))
        else:
            v_e3 = p04._read_esm3_wt(ids)
        if v_e3 is not None and np.isfinite(v_e3).mean() > 0.8:
            wt_mats['ESM3-small-open'] = (p04._scaffold_rho_per_seed(code_idx, n_wts, v_e3, y)[:, None], False)

        # 3. Supervised: GeoDDG-3D, ESM3ΔG, Rosetta (Rocklin)
        for disp_m, hdir in (('GeoDDG-3D', 'geoddg'), ('ESM3ΔG', 'esm3dg')):
            vh = p04._read_harness(hdir, ids)
            if vh is not None and np.isfinite(vh).mean() > 0.8:
                wt_mats[disp_m] = (p04._scaffold_rho_per_seed(code_idx, n_wts, vh, y)[:, None], disp_m == 'ESM3ΔG')
        if run_key == 'rdenovo':
            ros_list = p04._read_rosetta_rocklin(ids)
            if ros_list is not None:
                wt_mats['Rosetta'] = (
                    np.column_stack([p04._scaffold_rho_per_seed(code_idx, n_wts, a, y) for a in ros_list]),
                    False,
                )

        # Joint WT x seed bootstrap (with shared d_cnt / s_w for paired Berger p_IUT)
        d_cnt, s_w = make_domain_seed_draws(n_wts, B=B, seed=41 if run_key == 'all' else 42, seed_counts=(3,))
        mod_stats = {}
        reps_map: dict[str, np.ndarray] = {}
        for m_name, (mat, is_ov) in wt_mats.items():
            # Restrict to WTs where this model is finite
            fin_wt = np.all(np.isfinite(mat), axis=1)
            cov = float(fin_wt.mean())
            if cov < 0.80:
                continue
            if fin_wt.all():
                pt_v, reps_v = boot_domain_seeds(mat, B=B, counts=d_cnt, seed_weights=s_w if mat.shape[1] > 1 else None)
            else:
                mat_sub = mat[fin_wt]
                dc_s, sw_s = make_domain_seed_draws(len(mat_sub), B=B, seed=43, seed_counts=(3,))
                pt_v, reps_v = boot_domain_seeds(mat_sub, B=B, counts=dc_s, seed_weights=sw_s if mat_sub.shape[1] > 1 else None)
            lo_v, hi_v = ci(reps_v)
            mod_stats[m_name] = (float(pt_v), float(lo_v), float(hi_v), int(fin_wt.sum()), cov, is_ov)
            if fin_wt.all():
                reps_map[m_name] = reps_v
        clean_comps = [m for m, (_, _, _, _, _, is_ov) in mod_stats.items() if not is_ov and m not in ('ESM-MSR', 'ESM-MSR σ=0.5')]
        p_iut_mr = _paired_iut_from_reps(reps_map, clean_comps, target='ESM-MSR')
        results[ds_label] = (n_wts, mod_stats, p_iut_mr)
    return results


def _compute_mega_test_panel_b(B: int = 100) -> tuple[dict[str, float], dict[str, tuple[float, float]], int, float]:
    """Per-domain mean Spearman's rho and paired Berger p_IUT on canonical `tsuboyama_mega_test` (28 domains)."""
    from pipelines._tsu_common import per_library, rho_fn

    fr_raw = add_mega_sigma05_to_frame('tsuboyama_mega_test', D.load_frame('tsuboyama_mega_test', refresh=False))
    sp = fr_raw.spine
    use = sp['use'].to_numpy(bool) & np.isfinite(sp['y'].to_numpy(float))
    is_dbl = sp['n_mut'].to_numpy() >= 2

    def _comp(k_s: str, k_d: str) -> np.ndarray | None:
        if k_s not in fr_raw.preds or k_d not in fr_raw.preds:
            return None
        out = fr_raw.preds[k_s].copy()
        out[:, is_dbl] = fr_raw.preds[k_d][:, is_dbl]
        return out

    preds_map = {
        'ProSST': fr_raw.preds.get('prosst'),
        'ProteinMPNN': fr_raw.preds.get('pmpnn'),
        'ESM3-small-open': _comp('msrrel@0:wt', 'msrrel@0:comb'),
        'ESM-MSR σ=0.5': _comp('msrp0@0.5:wt', 'msrp0@0.5:comb'),
        'ESM-MSR': _comp('msrp0:wt', 'msrp0:comb'),
        'MutateEverything': _comp('me1', 'me2'),
        'ThermoMPNN': _comp('tmpnn', 'tmpnnd'),
        'SPURS': _comp('spurs', 'spursm'),
        'GeoDDG-3D': fr_raw.preds.get('geoddg'),
        'Rosetta': fr_raw.preds.get('rosetta'),
        'ESM3ΔG': fr_raw.preds.get('esm3dg'),
    }
    preds_map = {k: v for k, v in preds_map.items() if v is not None}
    fr_all = D.Frame('tsu_mega_test', sp, preds_map)
    vmap = {m: per_library(fr_all, m, use, rho_fn, 3) for m in preds_map}
    common_d = sorted(set.intersection(*(set(v.index) for v in vmap.values())))
    d_cnt, s_w = make_domain_seed_draws(len(common_d), B=B, seed=101, seed_counts=(3,))
    pts, cis_out, reps_out = {}, {}, {}
    for m, df_v in vmap.items():
        arr = df_v.reindex(common_d).to_numpy(float)
        pt, reps = boot_domain_seeds(arr, B=B, counts=d_cnt, seed_weights=s_w if arr.shape[1] > 1 else None)
        pts[m] = float(pt)
        lo_v, hi_v = ci(reps)
        cis_out[m] = (float(lo_v), float(hi_v))
        reps_out[m] = reps
    clean_comps = [m for m in reps_out if m not in ('ESM-MSR', 'ESM-MSR σ=0.5', 'ESM3ΔG')]
    p_iut_ms = _paired_iut_from_reps(reps_out, clean_comps, target='ESM-MSR')
    return pts, cis_out, len(common_d), p_iut_ms


def compute_panel_b_and_c(B: int = 100) -> tuple[dict, pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Compute Panel b (4 OOD benchmarks) and Panel c (PGym σ=0 -> 1.0) on mega_splits train+val holdout."""
    # 1. ProteinGym: all 217 assays, flagged by mega_splits train+val holdout (131 kept, 86 excluded)
    ref_all = PG.pgym_reference(heldout=False, drop_large=False, include_fallback_small=True)
    all_dms = list(ref_all.index)
    clean_pg = mega_heldout_ids('proteingym')
    clean_dms = [d for d in all_dms if d in clean_pg]
    cats_clean = ref_all.loc[clean_dms, 'category']

    # Split-invariant PGym models (zero-shot + supervised)
    _, seeds_base = PG.load_all_models_pgym(heldout=False, drop_large=False)
    # Canonical mega_splits transfer models on PGym
    mega_pg_seeds = load_mega_pgym_per_dms(all_dms)

    seeds_clean: dict[str, pd.DataFrame] = {}
    for m in ('ProSST', 'ProteinMPNN', 'ESM3-small-open', 'GeoDDG-3D', 'Rosetta', 'ESM3ΔG'):
        if m in seeds_base:
            seeds_clean[m] = seeds_base[m].reindex(clean_dms)
    for m in ('ESM-MSR', 'ESM-MSR σ=0.5', 'MutateEverything', 'ThermoMPNN', 'SPURS'):
        seeds_clean[m] = mega_pg_seeds[m].reindex(clean_dms)

    pg_boot_df, pg_reps = PG.boot_pgym_categories(seeds_clean, cats_clean, B=B)
    pg_avg_reps = {m: cols['PG avg'] for m, cols in pg_reps.items() if isinstance(cols, dict) and 'PG avg' in cols}
    p_iut_pg = _paired_iut_from_reps(
        pg_avg_reps,
        [m for m in pg_avg_reps if m not in ('ESM-MSR', 'ESM-MSR σ=0.5', 'ESM3ΔG')],
        target='ESM-MSR',
    )

    # 2. Domainome (clean domains under mega_splits train+val holdout)
    fr_dom = load_mega_ext_frame('domainome', holdout_clean=True)
    dom_models = [m for m in M.ordered(M.UNIFIED + ['ESM-MSR σ=0.5']) if m != 'Rosetta']
    dom_s, _ = seed_frame('domainome', fr_dom, models=dom_models)
    pt_d, rp_d = bootstrap_rho({'domainome': dom_s}, list(dom_s.preds), kind='protein', B=B, seed=30, per_protein=True)
    n_dom = int(pt_d['domainome']['ESM-MSR'][3])
    p_iut_dom = _paired_iut_from_reps(
        rp_d['domainome'],
        [m for m in rp_d['domainome'] if m not in ('ESM-MSR', 'ESM-MSR σ=0.5', 'ESM3ΔG')],
        target='ESM-MSR',
    )

    # 3. MegaScale canonical test (28 domains) + MGnify & Rocklin (held-out vs mega_splits train+val)
    ms_pts, ms_cis, n_ms_dom, p_iut_ms = _compute_mega_test_panel_b(B=B)
    mg_rk = _compute_mgnify_rocklin_clean(B=B)

    # Assemble Panel b dictionary matching Main Figure 3b 5-column layout
    model_order_b = list(M.ordered(M.UNIFIED + ['ESM-MSR σ=0.5']))
    table_b: dict[tuple[str, str], float] = {}
    cis_b: dict[tuple[str, str], tuple[float, float]] = {}
    rings_b: set[tuple[str, str]] = set()
    hollow_b: set[tuple[str, str]] = set()

    for m, v in ms_pts.items():
        table_b[('MegaScale', m)] = v
        cis_b[('MegaScale', m)] = ms_cis[m]
    if ('MegaScale', 'ProSST') in table_b:
        hollow_b.add(('MegaScale', 'ProSST'))
    if ('MegaScale', 'ESM3ΔG') in table_b:
        rings_b.add(('MegaScale', 'ESM3ΔG'))

    n_mg, mg_stats, p_iut_mg = mg_rk['MGnify']
    n_rk, rk_stats, p_iut_rk = mg_rk['Rocklin']
    for m, (v, lo, hi, _ns, _cov, is_ov) in mg_stats.items():
        table_b[('x0', m)] = v
        cis_b[('x0', m)] = (lo, hi)
        if is_ov:
            rings_b.add(('x0', m))
    for m, (v, lo, hi, _ns, _cov, is_ov) in rk_stats.items():
        table_b[('x1', m)] = v
        cis_b[('x1', m)] = (lo, hi)
        if is_ov:
            rings_b.add(('x1', m))
    for r in pg_boot_df[pg_boot_df['column'] == 'PG avg'].itertuples():
        table_b[('PG avg', r.model)] = float(r.value)
        cis_b[('PG avg', r.model)] = (float(r.lo), float(r.hi))
    if ('PG avg', 'ProSST') in table_b:
        hollow_b.add(('PG avg', 'ProSST'))
    if ('PG avg', 'ESM3ΔG') in table_b:
        rings_b.add(('PG avg', 'ESM3ΔG'))

    for m in pt_d['domainome']:
        table_b[('Domainome', m)] = float(pt_d['domainome'][m][0])
        lo_d, hi_d = ci(rp_d['domainome'][m])
        cis_b[('Domainome', m)] = (float(lo_d), float(hi_d))
        if M.BY_NAME[m].two_versions:
            hollow_b.add(('Domainome', m))

    panel_b = dict(
        groups=['MegaScale', 'x0', 'x1', 'PG avg', 'Domainome'],
        labels=[
            f'MegaScale test\n({n_ms_dom} test\ndomains)',
            f'MGnify avg.\n({n_mg:,} held-out\nWTs)',
            f'Rocklin avg.\n({n_rk:,} held-out\nWTs)',
            f'ProteinGym avg.\n({len(clean_dms)} held-out\nassays)',
            f'Domainome avg.\n({n_dom} held-out\ndomains)',
        ],
        models=model_order_b,
        table=table_b,
        cis=cis_b,
        hollow=hollow_b,
        rings=rings_b,
        iut={
            'MegaScale': p_iut_ms,
            'x0': p_iut_mg,
            'x1': p_iut_rk,
            'PG avg': p_iut_pg,
            'Domainome': p_iut_dom,
        },
        n_ms=n_ms_dom,
        n_mg=n_mg,
        n_rk=n_rk,
        n_pg=len(clean_dms),
        n_dom=n_dom,
        has_me_mg=('x0', 'MutateEverything') in table_b,
    )

    # 4. Panel c: ProteinGym σ = 0 (independent-masked ESM3-small-open) -> σ = 0.5 -> σ = 1.0 (FINAL_p0_mega WT-view)
    s0_df = PG.load_final_pgym_seeds(family='FINAL_p0', mode='wt', sigma=0.0, dms_ids=all_dms, seeds=(1,), heldout=False)
    s0_ser = s0_df.iloc[:, 0]
    s05_df = mega_pg_seeds['ESM-MSR σ=0.5 (WT)'].reindex(all_dms)
    s05_mean = s05_df.mean(axis=1)
    s1_df = mega_pg_seeds['ESM-MSR (WT)'].reindex(all_dms)
    s1_mean = s1_df.mean(axis=1)

    t_c = pd.DataFrame({
        'DMS_id': all_dms,
        'category': ref_all['category'].to_numpy(),
        'uniprot': ref_all['uniprot'].to_numpy(),
        'homologous': ~ref_all.index.isin(clean_pg),
        'rho_s0': s0_ser.reindex(all_dms).to_numpy(float),
        'rho_s05': s05_mean.reindex(all_dms).to_numpy(float),
        'rho_s1': s1_mean.reindex(all_dms).to_numpy(float),
        'delta_s05': (s05_mean - s0_ser).reindex(all_dms).to_numpy(float),
        'delta_s1': (s1_mean - s0_ser).reindex(all_dms).to_numpy(float),
    }).set_index('DMS_id')

    # Paired UniProt-grouped x seed bootstrap p-values for Δρ(σ=0.5 vs 0) and Δρ(σ=1.0 vs 0) per category
    def _boot_cat_delta(sdf: pd.DataFrame, sub_ids: list[str], seed_i: int) -> tuple[float, float, int]:
        delta_mat = (sdf.reindex(sub_ids).to_numpy(float) - s0_ser.reindex(sub_ids).to_numpy(float)[:, None])
        unips = ref_all.loc[sub_ids, 'uniprot'].astype(str).to_numpy()
        df_u = pd.DataFrame(delta_mat, index=sub_ids)
        df_u['u'] = unips
        u_mat = df_u.groupby('u').mean().to_numpy(float)
        u_mat = u_mat[np.all(np.isfinite(u_mat), axis=1)]
        if len(u_mat) >= 2:
            dc_u, sw_u = make_domain_seed_draws(len(u_mat), B=B, seed=seed_i, seed_counts=(3,))
            pt_u, rep_u = boot_domain_seeds(u_mat, B=B, counts=dc_u, seed_weights=sw_u)
            p_two = min(
                1.0,
                2.0 * min(
                    float((int(np.sum(rep_u <= 0.0)) + 1) / (B + 1)),
                    float((int(np.sum(rep_u >= 0.0)) + 1) / (B + 1)),
                ),
            )
            return float(pt_u), float(p_two), len(u_mat)
        return (float(np.nanmean(u_mat)) if len(u_mat) else np.nan), np.nan, len(u_mat)

    p_rows = []
    for ci_idx, cat in enumerate(ALL5_CATS):
        sub_ids = [d for d in clean_dms if ref_all.loc[d, 'category'] == cat]
        pt05, p05_v, nu05 = _boot_cat_delta(s05_df, sub_ids, 61 + ci_idx)
        pt1, p1_v, nu1 = _boot_cat_delta(s1_df, sub_ids, 71 + ci_idx)
        p_rows.append(dict(
            category=cat, n_kept=len(sub_ids), n_total=int((ref_all['category'] == cat).sum()),
            n_uniprot_s05=nu05, mean_delta_s05=pt05, p_two_s05=p05_v,
            n_uniprot=nu1, mean_delta=pt1, p_two=p1_v,
        ))
    p_c = pd.DataFrame(p_rows).set_index('category')
    # Step-down Holm-Bonferroni correction per fixed sigma across the m = 5 categories (matching Main Fig. 3c)
    p_c['p_holm_s05'] = np.asarray(holm(p_c['p_two_s05']), dtype=float)
    p_c['p_holm'] = np.asarray(holm(p_c['p_two']), dtype=float)
    return panel_b, t_c, p_c, mega_pg_seeds


# ----------------------------------------------------------------------------------------------
# Panel d: EXT8 (held-out) vs Non-Stability PGym (125 held-out assays) 2-way Pareto frontier
# ----------------------------------------------------------------------------------------------
def compute_panel_d(
    frames_clean: dict[str, D.Frame],
    B: int = 100,
) -> dict:
    """Compute continuous 2-way Pareto frontier on mega_splits train+val held-out EXT8 & Non-Stab PGym."""
    # 1. Fit out-of-sample mean/SD standardization on canonical `tsuboyama_mega_val`!
    fr_val = D.load_frame('tsuboyama_mega_val', refresh=False)
    fr_val = add_mega_sigma05_to_frame('tsuboyama_mega_val', fr_val)
    sp_v = fr_val.spine
    use_v = sp_v['use'].to_numpy() & np.isfinite(sp_v['y'].to_numpy(float))
    sng_v = use_v & (sp_v['n_mut'].to_numpy() == 1)
    y_all_v = sp_v['y'].to_numpy(float)[use_v]
    y_sng_v = sp_v['y'].to_numpy(float)[sng_v]
    mu_y_all, sd_y_all = float(np.mean(y_all_v)), float(np.std(y_all_v))
    mu_y_sng, sd_y_sng = float(np.mean(y_sng_v)), float(np.std(y_sng_v))

    z_all: dict[str, tuple[float, float]] = {}
    z_sng: dict[str, tuple[float, float]] = {}
    models_d = CLEAN9_MODELS + ['ESM-MSR σ=0']

    def _fit_z(mat_v: np.ndarray, mask_v: np.ndarray, mu_y: float, sd_y: float) -> tuple[float, float]:
        arr = mat_v[:, mask_v]
        fin = arr[np.isfinite(arr)]
        mu_m, sd_m = float(np.mean(fin)), float(np.std(fin))
        scale = sd_y / max(sd_m, 1e-8)
        return scale, mu_y - scale * mu_m

    fr_val_cap = D.load_frame('tsuboyama_capped_val', refresh=False)
    sp_vc = fr_val_cap.spine
    use_vc = sp_vc['use'].to_numpy() & np.isfinite(sp_vc['y'].to_numpy(float))
    sng_vc = use_vc & (sp_vc['n_mut'].to_numpy() == 1)
    y_all_vc = sp_vc['y'].to_numpy(float)[use_vc]
    y_sng_vc = sp_vc['y'].to_numpy(float)[sng_vc]
    mu_y_all_c, sd_y_all_c = float(np.mean(y_all_vc)), float(np.std(y_all_vc))
    mu_y_sng_c, sd_y_sng_c = float(np.mean(y_sng_vc)), float(np.std(y_sng_vc))

    for m in models_d:
        if m == 'ESM-MSR σ=0':
            d_s0 = load_model_on_frame(fr_val, 'tsuboyama_mega_val', 'ESM-MSR σ=0')
            mat_a = d_s0['dep']
            mat_s = d_s0['wt']
            z_all[m] = _fit_z(mat_a, use_v, mu_y_all, sd_y_all)
            z_sng[m] = _fit_z(mat_s, sng_v, mu_y_sng, sd_y_sng)
        else:
            try:
                mat_a = _extract_model_seeds(fr_val, m, singles_only=False, tobit_msr=False)
                mat_s = _extract_model_seeds(fr_val, m, singles_only=True, tobit_msr=False)
                z_all[m] = _fit_z(mat_a, use_v, mu_y_all, sd_y_all)
                z_sng[m] = _fit_z(mat_s, sng_v, mu_y_sng, sd_y_sng)
            except KeyError:
                # Split-invariant physics baseline (Rosetta) not scored on mega_splits-val; fit scale on capped-val
                mat_a = _extract_model_seeds(fr_val_cap, m, singles_only=False, tobit_msr=False)
                mat_s = _extract_model_seeds(fr_val_cap, m, singles_only=True, tobit_msr=False)
                z_all[m] = _fit_z(mat_a, use_vc, mu_y_all_c, sd_y_all_c)
                z_sng[m] = _fit_z(mat_s, sng_vc, mu_y_sng_c, sd_y_sng_c)

    # 2. Build pooled & deduplicated held-out EXT8 matrix (8 clean sets)
    y_parts, cl_parts, id_parts = [], [], []
    per_ds_mats: dict[str, list[np.ndarray]] = {m: [] for m in models_d}
    for ds in EXT8_LOW:
        fr = frames_clean[ds]
        sp = fr.spine
        is_multi = (ds == 'ptmul')
        y_parts.append(sp['y'].to_numpy(float))
        cl_parts.append(sp['cluster'].astype(str).to_numpy())
        id_parts.append((sp['code'].astype(str) + ':' + sp['mut'].astype(str)).to_numpy())
        for m in models_d:
            if m == 'ESM-MSR σ=0':
                d_s0 = load_model_on_frame(fr, ds, 'ESM-MSR σ=0')
                arr = d_s0['comb'] if is_multi else d_s0['wt']
            else:
                arr = _extract_model_seeds(fr, m, singles_only=(not is_multi), tobit_msr=False)
            a_z, b_z = z_all[m] if is_multi else z_sng[m]
            arr_cal = a_z * arr + b_z
            if arr_cal.shape[0] == 1:
                arr_cal = np.repeat(arr_cal, 3, axis=0)
            per_ds_mats[m].append(arr_cal)

    y_cat = np.concatenate(y_parts)
    cl_cat = np.concatenate(cl_parts)
    id_cat = np.concatenate(id_parts)
    keep_dedup = ~pd.Index(id_cat).duplicated(keep='first') & np.isfinite(y_cat)
    y_ext = y_cat[keep_dedup]
    cl_ext = cl_cat[keep_dedup]
    ext_mats = {m: np.concatenate(per_ds_mats[m], axis=1)[:, keep_dedup] for m in models_d}
    uniq_cl, cl_idx = np.unique(cl_ext, return_inverse=True)
    n_ext_muts = len(y_ext)
    n_ext_cl = len(uniq_cl)

    # 3. Load held-out Non-Stability ProteinGym per-assay raw arrays (125 assays)
    from msr_analysis.paths import ESM3_S0_PGYM_COMB, MSR_ROOT, PGYM_REF_CSV
    ref_raw = pd.read_csv(PGYM_REF_CSV)
    dms_to_i = {d: i for i, d in enumerate(ref_raw['DMS_id'])}
    ro_p = PUBLIC / 'rosetta/raw_narval/proteingym_cartesian_preds_3iter.csv'
    ro_df = pd.read_csv(ro_p)
    if 'Unnamed: 0' in ro_df.columns:
        ro_df = ro_df.rename(columns={'Unnamed: 0': 'key'})
    elif 'protein' in ro_df.columns:
        ro_df = ro_df.rename(columns={'protein': 'key'})
    ro_df['i'] = ro_df['key'].str.extract(r'^P(\d+)_')[0].astype(int)
    ro_df['pm'] = ro_df['key'].str.split('_', n=1).str[1]
    ro_cols = [f'cartesian_ddg_{sd}' for sd in (1, 2, 3)]
    ro_by_i = {i: g.drop_duplicates('pm').set_index('pm')[ro_cols] for i, g in ro_df.groupby('i')}

    ref_all = PG.pgym_reference(heldout=False, drop_large=False, include_fallback_small=True)
    clean_pg = mega_heldout_ids('proteingym')
    ns_dms = [d for d in ref_all.index if d in clean_pg and ref_all.loc[d, 'category'] in NONSTAB_CATS]
    ns_cats = ref_all.loc[ns_dms, 'category']
    ns_units = (ref_all.loc[ns_dms, 'uniprot'].astype(str) + '|' + ns_cats.astype(str))

    def _map_s(fp: Path, kcol: str, vcol: str, target_s: pd.Series) -> np.ndarray:
        d_f = pd.read_csv(fp, usecols=[kcol, vcol]).drop_duplicates(kcol).set_index(kcol)[vcol]
        return target_s.map(d_f).to_numpy(dtype=float)

    pg_assay_data: dict[str, tuple[np.ndarray, dict[str, np.ndarray]]] = {}
    for dms in ns_dms:
        is_multi = PG.assay_has_multi(dms)[0]
        # Reference rows from FINAL_p0_mega WT file (has mutant, mut_type_renumbered, DMS_score, wt_lora_pred)
        p_m1 = FINAL_PGYM_WT / 'FINAL_p0_mega' / 's1' / f'{dms}.csv'
        d_ref = pd.read_csv(p_m1, usecols=['mutant', 'mut_type_renumbered', 'DMS_score', 'wt_lora_pred'])
        mut_s = d_ref['mutant'].astype(str)
        ren_s = d_ref['mut_type_renumbered'].astype(str)
        muts = mut_s.to_numpy(dtype=object)
        y_a = d_ref['DMS_score'].to_numpy(dtype=float)
        n_rows = len(d_ref)
        m_dict: dict[str, np.ndarray] = {}

        # Canonical mega_splits transfer models (Dual-view on multi-mutants for ALL transfer models incl. ESM-MSR σ=1.0 & 0.5)
        for m in ('ESM-MSR', 'ESM-MSR σ=0.5', 'MutateEverything', 'ThermoMPNN', 'SPURS'):
            a_z, b_z = z_all[m] if is_multi else z_sng[m]
            got = load_mega_pgym_assay_preds(dms, m)
            if got is None:
                continue
            m_src, _, raw_arr = got
            if len(m_src) == n_rows and np.array_equal(m_src, muts):
                arr = raw_arr
            else:
                s_idx = pd.Index(m_src, dtype=object)
                dup = ~s_idx.duplicated(keep='first')
                # Try matching against mut_s or ren_s (ME sometimes uses renumbered)
                t_idx = mut_s if pd.Series(m_src[:200]).isin(set(mut_s)).mean() >= pd.Series(m_src[:200]).isin(set(ren_s)).mean() else ren_s
                arr = np.vstack([
                    t_idx.map(pd.Series(raw_arr[s][dup], index=s_idx[dup])).to_numpy(float)
                    for s in range(raw_arr.shape[0])
                ])
            m_dict[m] = a_z * arr + b_z

        # Split-invariant zero-shot & Rosetta + ESM-MSR σ=0
        # ProSST
        pm_f = PUBLIC / 'prosst_multi/dual_unmasked/proteingym_multi' / f'{dms}.csv.gz'
        if is_multi and pm_f.exists():
            v_ps = _map_s(pm_f, 'mutant', 'comb_pred', mut_s)
        else:
            v_ps = _map_s(PUBLIC / 'proteingym_published' / f'{dms}.csv', 'mutant', 'ProSST-2048', mut_s)
        a_z, b_z = z_all['ProSST'] if is_multi else z_sng['ProSST']
        m_dict['ProSST'] = np.repeat((a_z * v_ps + b_z)[None, :], 3, axis=0)

        # ProteinMPNN
        pm_arrs = []
        for rdir in ('fast', 'fast_seed1', 'fast_seed2'):
            fp = PUBLIC / 'proteinmpnn/proteingym' / rdir / f'{dms}.csv'
            pm_arrs.append(_map_s(fp, 'mutant', 'mpnn_score', mut_s) if fp.exists() else np.full(n_rows, np.nan))
        a_z, b_z = z_all['ProteinMPNN'] if is_multi else z_sng['ProteinMPNN']
        m_dict['ProteinMPNN'] = a_z * np.vstack(pm_arrs) + b_z

        # ESM3-small-open (indep true ZS)
        e3_cb = ESM3_S0_PGYM_COMB / f'{dms}.csv'
        e3_wt = ESM3_S0_PGYM_WT / f'{dms}.csv'
        if is_multi and e3_cb.exists():
            v_e3 = _map_s(e3_cb, 'mut_type_renumbered', 'combined_pred', ren_s)
        elif e3_wt.exists():
            v_e3 = _map_s(e3_wt, 'mut_type_renumbered', 'wt_lora_pred', ren_s)
        else:
            v_e3 = np.full(n_rows, np.nan)
        a_z, b_z = z_all['ESM3-small-open'] if is_multi else z_sng['ESM3-small-open']
        m_dict['ESM3-small-open'] = np.repeat((a_z * v_e3 + b_z)[None, :], 3, axis=0)

        # ESM-MSR σ=0 (unmasked, pLDDT=0, cal.)
        s0_cb = MSR_ROOT / 'pgym_results/unmasked-esm-msr-small/sigma0.0_no_plddt' / f'{dms}.csv'
        s0_wt = MSR_ROOT / 'final_pgym_wt_sigma0_no_plddt/FINAL_p0/s1' / f'{dms}.csv'
        if is_multi and s0_cb.exists():
            v_s0 = _map_s(s0_cb, 'mut_type_renumbered', 'combined_pred', ren_s)
        elif s0_wt.exists():
            v_s0 = _map_s(s0_wt, 'mut_type_renumbered', 'wt_lora_pred', ren_s)
        else:
            v_s0 = np.full(n_rows, np.nan)
        a_z, b_z = z_all['ESM-MSR σ=0'] if is_multi else z_sng['ESM-MSR σ=0']
        m_dict['ESM-MSR σ=0'] = np.repeat((a_z * v_s0 + b_z)[None, :], 3, axis=0)

        # Rosetta (3-iter Cartesian, / 2.94)
        idx_i = dms_to_i.get(dms, -1)
        if idx_i in ro_by_i:
            rg = ro_by_i[idx_i]
            pm_s = mut_s.str.replace(r'(^|:)[A-Z]', r'\1', regex=True)
            arr_r = np.vstack([pm_s.map(rg[c]).to_numpy(float) / 2.94 for c in ro_cols])
            a_z, b_z = z_all['Rosetta'] if is_multi else z_sng['Rosetta']
            m_dict['Rosetta'] = a_z * arr_r + b_z

        pg_assay_data[dms] = (y_a, m_dict)

    # Helper: compute point (x_ext8, y_pgym4) and bootstrap CIs for any single or weighted pair
    rng_ext = np.random.default_rng(101)
    cl_counts = rng_ext.multinomial(n_ext_cl, np.full(n_ext_cl, 1.0 / n_ext_cl), size=B)
    seed_w_ext = np.array([rng_ext.multinomial(3, [1 / 3] * 3) / 3.0 for _ in range(B)])

    # Pre-group PGym units per category for fast bootstrap
    cat_units: dict[str, list[list[str]]] = {}
    cat_draws: dict[str, np.ndarray] = {}
    rng_pg = np.random.default_rng(202)
    for cat in NONSTAB_CATS:
        u_map: dict[str, list[str]] = {}
        for dms in ns_dms:
            if ns_cats.loc[dms] == cat:
                u_map.setdefault(str(ns_units.loc[dms]), []).append(dms)
        u_list = list(u_map.values())
        cat_units[cat] = u_list
        cat_draws[cat] = rng_pg.integers(0, len(u_list), size=(B, len(u_list)))
    seed_w_pg = np.array([rng_pg.multinomial(3, [1 / 3] * 3) / 3.0 for _ in range(B)])

    def _eval_combo(m1: str, m2: str | None = None, w: float = 1.0, need_ci: bool = False):
        # EXT8
        if m2 is None:
            P_e = ext_mats[m1]
        else:
            P_e = w * ext_mats[m1] + (1.0 - w) * ext_mats[m2]
        # Seed-mean point estimate
        rs_e = np.array([_safe_rho(P_e[s], y_ext) for s in range(3)], dtype=float)
        x_pt = float(np.nanmean(rs_e))
        x_lo = x_hi = np.nan
        if need_ci:
            xb = np.empty(B, dtype=float)
            for b in range(B):
                wt_row = cl_counts[b][cl_idx].astype(float)
                r_s = np.array([_weighted_spearman(P_e[s], y_ext, wt_row) for s in range(3)])
                xb[b] = float(np.dot(seed_w_ext[b], r_s))
            x_lo, x_hi = ci(xb)

        # PGym 4-cat macro average
        per_cat_u: dict[str, np.ndarray] = {}
        cat_pts = []
        for cat in NONSTAB_CATS:
            u_rows = []
            for dms_grp in cat_units[cat]:
                g_rhos = []
                for dms in dms_grp:
                    y_a, md = pg_assay_data[dms]
                    if m1 not in md or (m2 is not None and m2 not in md):
                        continue
                    P_a = md[m1] if m2 is None else (w * md[m1] + (1.0 - w) * md[m2])
                    g_rhos.append([_safe_rho(P_a[s], y_a) for s in range(3)])
                if g_rhos:
                    u_rows.append(np.nanmean(np.asarray(g_rhos, dtype=float), axis=0))
            if u_rows:
                u_arr = np.asarray(u_rows, dtype=float)
                per_cat_u[cat] = u_arr
                cat_pts.append(float(np.nanmean(np.nanmean(u_arr, axis=1))))
        y_pt = float(np.mean(cat_pts))
        y_lo = y_hi = np.nan
        if need_ci:
            yb = np.zeros(B, dtype=float)
            for cat in NONSTAB_CATS:
                u_arr = per_cat_u[cat]
                idx = np.clip(cat_draws[cat], 0, len(u_arr) - 1)
                # (B, n_u, 3) -> mean over n_u -> dot seed_w_pg
                cm = np.nanmean(u_arr[idx], axis=1)
                yb += np.sum(cm * seed_w_pg, axis=1) / len(NONSTAB_CATS)
            y_lo, y_hi = ci(yb)
        return dict(x=x_pt, x_lo=float(x_lo), x_hi=float(x_hi), y=y_pt, y_lo=float(y_lo), y_hi=float(y_hi))

    singles = {}
    for m in models_d:
        singles[m] = _eval_combo(m, None, 1.0, need_ci=True)

    pairs50 = {}
    for i, m1 in enumerate(CLEAN9_MODELS):
        for m2 in CLEAN9_MODELS[i + 1:]:
            pairs50[(m1, m2)] = _eval_combo(m1, m2, 0.5, need_ci=False)

    # Identify top Pareto pairs and compute continuous curves (w in 0..1) + CIs on key anchors
    w_grid = np.linspace(0.0, 1.0, 21)
    # Find pairs whose 50/50 point is near or on the upper-right Pareto frontier
    all_pts = [(k, v['x'], v['y']) for k, v in pairs50.items()]
    pf_pairs = []
    for k, xk, yk in all_pts:
        if not any((xo >= xk and yo >= yk and (xo > xk or yo > yk)) for _, xo, yo in all_pts):
            pf_pairs.append(k)
    # Also ensure key canonical pairs are computed continuously
    key_pairs = sorted(
        set(pf_pairs)
        | {('ProSST', 'ESM-MSR'), ('ProSST', 'ESM-MSR σ=0.5'), ('ESM-MSR', 'MutateEverything')}
    )
    curves = {}
    anchor_cis = {}
    for pair in key_pairs:
        m1, m2 = pair
        xs_c, ys_c = [], []
        for w in w_grid:
            r = _eval_combo(m1, m2, float(w), need_ci=False)
            xs_c.append(r['x'])
            ys_c.append(r['y'])
        curves[pair] = (np.array(xs_c), np.array(ys_c))
        anchor_cis[pair] = _eval_combo(m1, m2, 0.5, need_ci=True)

    cat_counts = {c: int((ns_cats == c).sum()) for c in NONSTAB_CATS}
    return dict(
        singles=singles, pairs50=pairs50, curves=curves, anchor_cis=anchor_cis,
        pf_pairs=pf_pairs, n_ext_muts=n_ext_muts, n_ext_cl=n_ext_cl,
        n_ns_dms=len(ns_dms), cat_counts=cat_counts,
    )


# ----------------------------------------------------------------------------------------------
# Drawing helpers & Figure 3 assembly
# ----------------------------------------------------------------------------------------------
def _draw_panel_c_mega(ax, t_c: pd.DataFrame, p_c: pd.DataFrame) -> None:
    """Draw Panel c: 5-category Δρ (σ = 0 → 0.5 → 1.0) for canonical FINAL_p0_mega."""
    cats = list(ALL5_CATS)
    short_hdr = {
        'Stability': 'Stability',
        'Expression': 'Expression',
        'Activity': 'Activity',
        'Binding': 'Binding',
        'OrganismalFitness': 'Org. fitness',
    }
    rng = np.random.default_rng(13)
    ax.axhline(0.0, color='#333333', lw=1.0, zorder=2)
    ax.grid(axis='y', color=style.GRID, lw=0.6, zorder=0)

    for i, cat in enumerate(cats):
        if i % 2 == 0:
            ax.axvspan(i - 0.5, i + 0.5, color='#000000', alpha=0.045, lw=0, zorder=0)
        sub = t_c[t_c['category'] == cat]
        col = M.CATEGORY_COLOR[cat]
        sub_clean = sub[~sub['homologous']]
        sub_hom = sub[sub['homologous']]
        x0, x05, x1 = i - 0.30, i - 0.02, i + 0.26

        # Homologous assays (grey trajectories + x marks)
        for v05, v1 in zip(sub_hom['delta_s05'].to_numpy(float), sub_hom['delta_s1'].to_numpy(float)):
            xs_p = [x0]
            ys_p = [0.0]
            if np.isfinite(v05):
                xs_p.append(x05); ys_p.append(v05)
            if np.isfinite(v1):
                xs_p.append(x1); ys_p.append(v1)
            if len(xs_p) > 1:
                ax.plot(xs_p, ys_p, color='#aaaaaa', lw=0.45, alpha=0.35, zorder=2)
        for xp, col_n in ((x05, 'delta_s05'), (x1, 'delta_s1')):
            vals_h = sub_hom[col_n].dropna().to_numpy(float)
            if len(vals_h):
                ax.scatter(
                    np.full(len(vals_h), xp) + rng.uniform(-0.035, 0.035, len(vals_h)), vals_h,
                    marker='x', s=13, color='#999999', lw=0.75, alpha=0.62, zorder=3,
                )

        # Held-out assays (colored trajectories + dots + IQR boxes + median/mean bars)
        for v05, v1 in zip(sub_clean['delta_s05'].to_numpy(float), sub_clean['delta_s1'].to_numpy(float)):
            xs_p = [x0]
            ys_p = [0.0]
            if np.isfinite(v05):
                xs_p.append(x05); ys_p.append(v05)
            if np.isfinite(v1):
                xs_p.append(x1); ys_p.append(v1)
            if len(xs_p) > 1:
                ax.plot(xs_p, ys_p, color=col, lw=0.55, alpha=0.32, zorder=3)
        for xp, col_n, mn_col in ((x05, 'delta_s05', 'mean_delta_s05'), (x1, 'delta_s1', 'mean_delta')):
            vals_c = sub_clean[col_n].dropna().to_numpy(float)
            if len(vals_c):
                ax.scatter(
                    np.full(len(vals_c), xp) + rng.uniform(-0.04, 0.04, len(vals_c)), vals_c,
                    s=13, color=col, alpha=0.75, edgecolors='none', zorder=4,
                )
                q25, med, q75 = np.percentile(vals_c, [25, 50, 75])
                ax.add_patch(plt.Rectangle((xp - 0.105, q25), 0.21, max(q75 - q25, 1e-4), fc=col, alpha=0.25, ec='none', zorder=4.5))
                ax.plot([xp - 0.105, xp + 0.105], [med, med], color='#111111', lw=2.0, zorder=5)
                mn_u = float(p_c.loc[cat, mn_col])
                if np.isfinite(mn_u):
                    ax.plot([xp - 0.095, xp + 0.095], [mn_u, mn_u], color='#111111', lw=1.0, ls='--', zorder=5.2)

        n_k = int(p_c.loc[cat, 'n_kept'])
        n_t = int(p_c.loc[cat, 'n_total'])
        hdr_txt = f'{short_hdr[cat]}\n({n_k} of {n_t})' if n_k < n_t else f'{short_hdr[cat]}\n({n_k})'
        ax.text(i, 1.025, hdr_txt, transform=ax.get_xaxis_transform(), ha='center', va='bottom',
                fontsize=12.4, fontweight='bold', color='#111111', linespacing=0.95)

    ax.set_xlim(-0.5, len(cats) - 0.5)
    ax.set_ylim(-0.50, 0.52)
    # Ensure per-sigma Holm-Bonferroni (m = 5 categories per fixed sigma) even when rendering from cache
    p_holm_05_map = pd.Series(np.asarray(holm(p_c['p_two_s05']), dtype=float), index=p_c.index)
    p_holm_10_map = pd.Series(np.asarray(holm(p_c['p_two']), dtype=float), index=p_c.index)
    xticks, xlabels = [], []
    for i, cat in enumerate(cats):
        xticks.extend([i - 0.30, i - 0.02, i + 0.26])
        star05 = _p_to_stars(float(p_holm_05_map.loc[cat]))
        star1 = _p_to_stars(float(p_holm_10_map.loc[cat]))
        xlabels.extend(['0', f'0.5\n{star05}', f'1\n{star1}'])
    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels, fontsize=10.4)
    ax.set_ylabel('Δρ versus ESM3-small-open', fontsize=14.6)
    ax.set_xlabel('σ (LoRA scale; Holm per σ: * p<0.05, ** <1e-2, *** <1e-3, **** <1e-4, ns ≥0.05)', fontsize=10.4, labelpad=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def _draw_panel_d_mega(ax, pd_data: dict) -> None:
    """Draw Panel d: EXT8 (held-out) vs Non-Stability PGym (125 held-out) 2-way Pareto frontier."""
    singles = pd_data['singles']
    pairs50 = pd_data['pairs50']
    curves = pd_data['curves']
    anchor_cis = pd_data['anchor_cis']

    # 1. Background 50/50 pairs
    for pair, v in pairs50.items():
        if pair in curves:
            continue
        ax.scatter(v['x'], v['y'], s=22, marker='D', color='#c8cdd3', alpha=0.65, edgecolors='none', zorder=2)

    # 2. Continuous 2-way curves
    for pair, (xs_c, ys_c) in curves.items():
        is_msa = ('MutateEverything' in pair)
        col_c = '#1b8a4b' if is_msa else '#a93226'
        ax.plot(xs_c, ys_c, color=col_c, lw=1.9, alpha=0.85, zorder=5)
        ac = anchor_cis[pair]
        mk_a = '^' if is_msa else 'D'
        ax.errorbar(
            ac['x'], ac['y'],
            xerr=[[max(ac['x'] - ac['x_lo'], 0)], [max(ac['x_hi'] - ac['x'], 0)]],
            yerr=[[max(ac['y'] - ac['y_lo'], 0)], [max(ac['y_hi'] - ac['y'], 0)]],
            fmt=mk_a, ms=7.0, color=col_c, ecolor=col_c, elinewidth=1.0, alpha=0.88, capsize=0, zorder=8,
        )

    # 3. Single-model Pareto staircase (among CLEAN9_MODELS)
    s_pts = sorted([(m, singles[m]['x'], singles[m]['y']) for m in CLEAN9_MODELS], key=lambda t: t[1])
    pf_s = []
    for m, xm, ym in s_pts:
        if not any((xo >= xm and yo >= ym and (xo > xm or yo > ym)) for _, xo, yo in s_pts):
            pf_s.append((m, xm, ym))
    pf_s.sort(key=lambda t: t[1])
    if len(pf_s) >= 2:
        ax.plot([t[1] for t in pf_s], [t[2] for t in pf_s], color='#666666', ls='--', lw=1.15, alpha=0.80, zorder=4)

    # 4. ESM3-small-open -> ESM-MSR σ=0.5 -> σ=1.0 dotted trajectory (ESM-MSR σ=0 omitted from figures)
    ax.plot(
        [singles['ESM3-small-open']['x'], singles['ESM-MSR σ=0.5']['x'], singles['ESM-MSR']['x']],
        [singles['ESM3-small-open']['y'], singles['ESM-MSR σ=0.5']['y'], singles['ESM-MSR']['y']],
        color='#555555', ls=':', lw=1.45, alpha=0.88, zorder=4,
    )

    # 5. Plot single models (unified Main Figure 3 class markers: ▲ Zero-shot, ■ Transfer, ● Supervised)
    disp_names = {
        'ProSST': 'ProSST', 'ProteinMPNN': 'ProteinMPNN', 'ESM3-small-open': 'ESM3-small-open',
        'ESM-MSR σ=0.5': 'ESM-MSR σ = 0.5', 'ESM-MSR': 'ESM-MSR',
        'MutateEverything': 'Mutate Everything', 'ThermoMPNN': 'ThermoMPNN',
        'SPURS': 'SPURS', 'Rosetta': 'Rosetta',
    }
    zs_models = {'ProSST', 'ProteinMPNN', 'ESM3-small-open'}
    sup_models = {'Rosetta', 'GeoDDG-3D', 'ESM3ΔG'}
    plot_singles = {m: v for m, v in singles.items() if m != 'ESM-MSR σ=0'}
    for m, v in plot_singles.items():
        col = M.BY_NAME[m].color
        mk = '^' if m in zs_models else ('o' if m in sup_models else 's')
        ax.scatter(
            v['x'], v['y'], s=62 if mk == '^' else 58, marker=mk,
            facecolor=col, edgecolor='white', linewidth=0.8, zorder=9,
        )
        # Clean non-overlapping offsets
        offs = {
            'ProSST': (0, 14),
            'ESM3-small-open': (-10, 12),
            'ESM-MSR σ=0.5': (-12, -18),
            'ProteinMPNN': (10, -14),
            'SPURS': (-18, 2),
            'ThermoMPNN': (12, -14),
            'Rosetta': (10, -4),
            'MutateEverything': (14, -14),
            'ESM-MSR': (-12, -20),
        }.get(m, (8, 8))
        ax.annotate(
            disp_names[m], (v['x'], v['y']), xytext=offs, textcoords='offset points',
            fontsize=11.4, fontweight='bold' if m in ('ESM-MSR', 'ESM-MSR σ=0.5', 'ProSST', 'MutateEverything') else 'semibold',
            color=col, ha='left' if offs[0] >= 0 else 'right', va='bottom' if offs[1] >= 0 else 'top',
            arrowprops=dict(arrowstyle='-', color='#888888', lw=0.6, shrinkA=1, shrinkB=4),
            bbox=dict(fc='white', ec='none', alpha=0.82, pad=0.4), zorder=11,
        )

    # Label top anchor ensembles (generous horizontal separation across top frontier)
    for pair, lbl, offs in (
        (('ProSST', 'ESM-MSR σ=0.5'), 'ProSST ↔ ESM-MSR σ=0.5', (-22, 22)),
        (('ProSST', 'ESM-MSR'), 'ProSST ↔ ESM-MSR', (0, 44)),
        (('ProSST', 'MutateEverything'), 'ProSST ↔ Mutate Everything', (22, 22)),
        (('ESM-MSR', 'MutateEverything'), 'ESM-MSR ↔ Mutate Everything', (16, 12)),
    ):
        if pair in anchor_cis:
            ac = anchor_cis[pair]
            col_c = '#1b8a4b' if 'MutateEverything' in pair else '#a93226'
            ax.annotate(
                lbl, (ac['x'], ac['y']), xytext=offs, textcoords='offset points',
                fontsize=11.8, fontweight='bold', color=col_c,
                ha='right' if offs[0] < 0 else ('center' if offs[0] == 0 else 'left'), va='bottom',
                arrowprops=dict(arrowstyle='-', color=col_c, lw=0.8, shrinkA=1, shrinkB=4),
                bbox=dict(fc='white', ec='none', alpha=0.85, pad=0.4), zorder=12,
            )

    cc = pd_data['cat_counts']
    ax.set_xlabel(f"Held-out external thermostability: pooled Spearman's ρ (8 clean sets, n = {pd_data['n_ext_muts']:,})", fontsize=14.6)
    ax.set_ylabel(
        f"Held-out non-stability ProteinGym: macro Spearman's ρ\n"
        f"(Expr. [{cc['Expression']}], Act. [{cc['Activity']}], Bind. [{cc['Binding']}], Org. fit. [{cc['OrganismalFitness']}])",
        fontsize=13.8,
    )
    ax.grid(color=style.GRID, lw=0.6, zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    xs_all = [v['x'] for v in plot_singles.values()] + [v['x'] for v in pairs50.values()]
    ys_all = [v['y'] for v in plot_singles.values()] + [v['y'] for v in pairs50.values()]
    ax.set_xlim(min(xs_all) - 0.055, max(xs_all) + 0.095)
    ax.set_ylim(min(ys_all) - 0.045, max(ys_all) + 0.072)

    handles = [
        Line2D([0], [0], color='#a93226', lw=2.0, label='2-way Pareto (no MSA; w ∈ [0,1])'),
        Line2D([0], [0], color='#1b8a4b', lw=2.0, label='2-way Pareto (MSA; w ∈ [0,1])'),
        Line2D([0], [0], color='#666666', ls='--', lw=1.2, label=f'Single-model Pareto ({len(pf_s)}/{len(CLEAN9_MODELS)})'),
        Line2D([0], [0], color='#555555', ls=':', lw=1.45, label='ESM3-small-open → ESM-MSR (σ = 0.5, 1.0)'),
        Line2D([0], [0], marker='D', ms=6.2, color='#a93226', ls='none', label='50/50 anchor, no MSA (95% CI)'),
        Line2D([0], [0], marker='^', ms=6.5, color='#1b8a4b', ls='none', label='50/50 anchor, MSA (95% CI)'),
        Line2D([0], [0], marker='D', ms=5.0, color='#c8cdd3', ls='none', label=f'Other 50/50 pair ({len(pairs50) - len(curves)}/{len(pairs50)})'),
        Line2D([0], [0], ls='none', label='▲ Zero-shot · ■ Transfer · ● Sup.'),
    ]
    ax.legend(handles=handles, loc='lower left', ncol=2, fontsize=10.4, frameon=True,
              facecolor='white', edgecolor='#cccccc', borderpad=0.35, columnspacing=0.9)


def build_mega_splits_fig3(B: int = 1000, from_cache: bool = False) -> Path:
    import pickle
    from msr_analysis.paths import CACHE, atomic_pickle_dump

    cache_p = CACHE / f'_mega_splits_fig3_B{B}.pkl'
    if from_cache and cache_p.exists():
        print(f'[mega_fig3] Loading cached B={B} data from {cache_p}...')
        with open(cache_p, 'rb') as fh:
            bundle = pickle.load(fh)
        th = bundle['th']
        ext8_counts = bundle['ext8_counts']
        pb = bundle['pb']
        t_c = bundle['t_c']
        p_c = bundle['p_c']
        pd_data = bundle['pd_data']
    else:
        print(f'[mega_fig3] Computing Panel a (EXT8 held-out vs mega_splits train+val, B={B})...')
        th, ext8_counts, frames_clean = compute_panel_a(B=B)

        print(f'[mega_fig3] Computing Panel b & c (OOD held-out vs mega_splits train+val, B={B})...')
        pb, t_c, p_c, _ = compute_panel_b_and_c(B=B)

        print(f'[mega_fig3] Computing Panel d (EXT8 vs Non-Stab PGym 2-way Pareto, B={B})...')
        pd_data = compute_panel_d(frames_clean, B=B)

        atomic_pickle_dump(
            dict(th=th, ext8_counts=ext8_counts, pb=pb, t_c=t_c, p_c=p_c, pd_data=pd_data),
            cache_p,
        )
        print(f'[mega_fig3] Cached B={B} bundle to {cache_p}')

    # Save summary source data CSVs
    supp_dir = results_dir('supplementary_figs')
    src_dir = supp_dir / 'source_data'
    src_dir.mkdir(parents=True, exist_ok=True)
    atomic_to_csv(th['S'], src_dir / '_mega_splits_fig3a_thermo_heldout.csv', index=False, float_format='%.5f')
    pb_rows = [
        dict(benchmark=g, model=m, rho=v, lo=pb['cis'][(g, m)][0], hi=pb['cis'][(g, m)][1],
             hollow=((g, m) in pb['hollow']), overlap=((g, m) in pb['rings']))
        for (g, m), v in pb['table'].items()
    ]
    atomic_to_csv(pd.DataFrame(pb_rows), src_dir / '_mega_splits_fig3b_ood_heldout.csv', index=False, float_format='%.5f')
    p_c_out = p_c.copy()
    p_c_out['p_holm_s05'] = np.asarray(holm(p_c_out['p_two_s05']), dtype=float)
    p_c_out['p_holm'] = np.asarray(holm(p_c_out['p_two']), dtype=float)
    atomic_to_csv(p_c_out.reset_index(), src_dir / '_mega_splits_fig3c_pgym_sigma_heldout.csv', index=False, float_format='%.5f')

    # Render Figure 3 (matching Main Figure 3's 3-row portrait layout: 16.8 x 20.4 in)
    fig3 = plt.figure(figsize=(16.8, 20.4), facecolor='white')
    axa = fig3.add_axes([0.068, 0.752, 0.918, 0.220])
    axb = fig3.add_axes([0.068, 0.422, 0.458, 0.232])
    axc = fig3.add_axes([0.600, 0.422, 0.386, 0.232])
    axd = fig3.add_axes([0.082, 0.050, 0.904, 0.274])

    # --- Panel a ---
    hs3 = p05._draw_thermo(axa, th, ylim=(th['ymin'], 1.24))
    axa.set_yticks([t for t in np.arange(np.ceil(th['ymin'] * 5) / 5, 1.0001, 0.2)])
    axa.set_xticklabels([
        f"{LABEL.get(d, d)}\n({ext8_counts[d][0]:,}/{ext8_counts[d][1]:,})"
        for d in th['sets']
    ], fontsize=11.8, linespacing=0.95)
    axa.legend(
        handles=hs3, loc='upper center', bbox_to_anchor=(0.5, 0.994), ncol=6, fontsize=11.6,
        frameon=True, facecolor='white', edgecolor='#cccccc', columnspacing=0.70, handletextpad=0.25, borderpad=0.28, labelspacing=0.22,
    )
    for i_ds, ds in enumerate(th['sets']):
        p_v = float(th['iut'].get(ds, np.nan))
        if np.isfinite(p_v) and p_v < 0.05:
            y_pos = 0.955 if ds in ('ptmul', 'm1261') else (th['ymin'] + 0.032)
            va_pos = 'top' if ds in ('ptmul', 'm1261') else 'bottom'
            axa.text(
                i_ds, y_pos, rf'$p_{{\mathrm{{IUT}}}}{_fmt_piut(p_v)}$',
                ha='center', va=va_pos, fontsize=11.8, fontweight='semibold', color='#111111',
                bbox=dict(boxstyle='round,pad=0.16', fc='white', ec='#cccccc', alpha=0.90),
                zorder=9,
            )

    # --- Panel b ---
    b_label_ov = {'ESM-MSR': 'ESM-MSR σ = 1.0', 'ESM-MSR σ=0.5': 'ESM-MSR σ = 0.5'}
    style.dot_panel(
        axb, pb['groups'], pb['models'], pb['table'], pb['cis'],
        highlight=['ESM-MSR', 'ESM-MSR σ=0.5'], highlight_scale=1.05, hollow=pb['hollow'],
        ylabel="Spearman's ρ\n(mean over WTs / assays / domains)",
        xlabels=pb['labels'], rot=0, size=5.2, spread=0.84, ylim=(0.04, 1.16),
    )
    axb.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    offs_b = np.linspace(-0.42, 0.42, len(pb['models']))
    ov_short = p05._overlap_short_labels()
    for (g, m) in sorted(pb['rings'], key=lambda k: pb['models'].index(k[1])):
        x_pt = pb['groups'].index(g) + offs_b[pb['models'].index(m)]
        y_pt = pb['table'][(g, m)]
        axb.plot(x_pt, y_pt, marker='o', ms=11.5, mfc='none', mec=style.RING, mew=1.1, ls='none', zorder=6)
        lbl = ov_short.get((g, m), 'train src' if g in ('x0', 'x1') else 'H')
        lo_ci, hi_ci = pb['cis'].get((g, m), (y_pt, y_pt))
        if g == 'x0':
            axb.annotate(
                lbl, (x_pt, y_pt), xytext=(x_pt - 0.28, hi_ci + 0.125), textcoords='data',
                ha='center', va='bottom', fontsize=10.2, fontweight='semibold', color=style.RING,
                linespacing=0.95,
                arrowprops=dict(arrowstyle='-', color=style.RING, lw=0.95, alpha=0.82, shrinkA=2.0, shrinkB=7.5),
                bbox=dict(fc='white', ec='none', alpha=0.78, pad=0.35), zorder=8,
            )
        else:
            y_txt, va_txt = ((hi_ci + 0.030, 'bottom') if g == 'MegaScale' else (lo_ci - 0.032, 'top'))
            axb.text(x_pt, y_txt, lbl, ha='center', va=va_txt, fontsize=10.2, fontweight='semibold', color=style.RING, zorder=8)

    for i_g, gk in enumerate(pb['groups']):
        p_v = float(pb['iut'].get(gk, np.nan))
        if np.isfinite(p_v) and p_v < 0.05:
            y_pos_b = 0.49 if gk == 'x1' else 0.068
            axb.text(
                i_g, y_pos_b, rf'$p_{{\mathrm{{IUT}}}}{_fmt_piut(p_v)}$',
                ha='center', va='bottom', fontsize=11.4, fontweight='semibold', color='#111111',
                bbox=dict(boxstyle='round,pad=0.16', fc='white', ec='#cccccc', alpha=0.90),
                zorder=9,
            )

    hs_b = [Line2D([0], [0], label=b_label_ov.get(m, MODELS[m]['label']), **style.marker_kwargs(m, size=6.8)) for m in pb['models']]
    hs_b.append(Line2D([0], [0], marker='o', ms=8.5, mfc='none', mec=style.RING, mew=1.1, ls='none', label='training overlap (ESM3ΔG)'))
    grey_v = '#555555'
    hs_b += [
        Line2D([0], [0], marker='s', ms=6.8, mfc=grey_v, mec=grey_v, ls='none', label='filled: singles + multi models'),
        Line2D([0], [0], marker='s', ms=6.8 * style.HOLLOW_SIZE, mfc='white', mec=grey_v, mew=style.HOLLOW_MEW, ls='none', label='hollow: singles / additive only'),
    ]
    axb.legend(
        handles=hs_b, loc='upper right', bbox_to_anchor=(0.994, 0.992), ncol=2, fontsize=9.8,
        frameon=True, facecolor='white', edgecolor='#cccccc', columnspacing=0.65, handletextpad=0.22, borderpad=0.28, labelspacing=0.22,
    )

    # --- Panel c ---
    _draw_panel_c_mega(axc, t_c, p_c)

    # --- Panel d ---
    _draw_panel_d_mega(axd, pd_data)

    # Polish typography (match Main Figure 3 overlap label legibility)
    axa.yaxis.label.set_fontsize(15.2)
    axa.tick_params(axis='y', labelsize=13.4)
    for t in axa.texts:
        if 'IUT' not in t.get_text():
            t.set_fontsize(10.8)
    axb.yaxis.label.set_fontsize(14.8)
    axb.tick_params(axis='y', labelsize=13.4)
    axb.tick_params(axis='x', labelsize=12.0)
    axc.tick_params(axis='y', labelsize=13.4)
    axd.tick_params(axis='both', labelsize=13.4)

    fig3.canvas.draw()
    for ax_x, lt, dx, dy in (
        (axa, 'a', -0.058, 0.022),
        (axb, 'b', -0.058, 0.048),
        (axc, 'c', -0.058, 0.048),
        (axd, 'd', -0.072, 0.026),
    ):
        pos = ax_x.get_position()
        fig3.text(pos.x0 + dx, pos.y1 + dy, lt, ha='left', va='top', fontsize=19.2, fontweight='bold')

    out_path = supp_dir / '_mega_splits_fig3'
    style.save(fig3, out_path)

    ext8_str = ', '.join(f'{LABEL.get(d, d)} ({ext8_counts[d][0]:,}/{ext8_counts[d][1]:,})' for d in th['sets'])
    cc = pd_data['cat_counts']
    ann_dir = supp_dir / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        ann_dir / '_mega_splits_fig3.txt',
        f"""Supplementary Figure — Canonical MegaScale Split (mega_splits) Recreation of Main Figure 3 (External Benchmarks Held Out Against mega_splits Train + Val)
=========================================================================================================================================================

Reproduction of Main Figure 3 (panels a–d) using transfer models trained on the canonical MegaScale split (`mega_splits`, 3 seeds each averaged; B = {B:,} bootstrap). Every external benchmark is strictly filtered using the canonical four-part sequence + structure homology rule (MMseqs2 E <= 1e-3, BLOSUM62 shorter-chain local identity > 0.40, Foldseek E <= 1e-3, or Foldseek TM-score > 0.70) against all 270 canonical `mega_splits` train + validation domains (239 train + 31 val).

a. External thermostability (pooled Spearman's rho, 95% mutation-level x seed bootstrap CIs) across the 8 sets (using PTMUL) after removing proteins homologous to `mega_splits` train+val: {ext8_str}. All 10 models are present; red rings mark documented external training overlap of GeoDDG-3D and ESM3ΔG; compact boxes show one-sided Berger (1982) intersection-union p_IUT (< 0.05) where ESM-MSR simultaneously beats all clean comparators.
b. Held-out benchmarks (per-domain / per-WT / per-assay mean Spearman's rho, 95% unit x seed bootstrap CIs) matching Main Figure 3b's 5-column layout: canonical MegaScale test ({pb['n_ms']} test domains), MGnify ({pb['n_mg']:,} of 6,066 scorable WTs retained), Rocklin de novo ({pb['n_rk']:,} scorable WTs retained), ProteinGym ({pb['n_pg']} of 217 assays retained: Stability 6/66, Expression 18/18, Activity 35/43, Binding 9/13, OrganismalFitness 63/77), and Domainome ({pb['n_dom']} of 522 domains retained). All canonical transfer models (including Mutate Everything across MGnify [91/91 Stage 2 shards] and Rocklin [Stage 1 singles + Stage 2 multi]) are complete.
c. ProteinGym per-category delta-rho versus canonical independent-masked ESM3-small-open for canonical ESM-MSR across sigma = 0, 0.5, and 1.0 (WT-view). Colored points/boxes show the {pb['n_pg']} held-out assays; grey x marks show the {217 - pb['n_pg']} assays homologous to `mega_splits` train+val (excluded from boxes, medians, UniProt-grouped means, and per-sigma Holm-Bonferroni adjusted [m = 5 categories per sigma] two-sided bootstrap p-value stars).
d. External thermostability (pooled & deduplicated 8 held-out sets including PTMUL, n = {pd_data['n_ext_muts']:,} unique variants across {pd_data['n_ext_cl']} protein clusters) versus Non-Stability ProteinGym ({pd_data['n_ns_dms']} held-out assays: Expression [{cc['Expression']}], Activity [{cc['Activity']}], Binding [{cc['Binding']}], Organismal fitness [{cc['OrganismalFitness']}]) continuous 2-way Pareto frontier across all 9 clean models (including ESM-MSR sigma = 0.5 and Dual-view multi-mutant ProteinGym) and C(9,2) = 36 pairwise ensembles (out-of-sample mean/SD matched on canonical `mega_splits` validation).

Completeness Notes (Canonical MegaScale Split):
  1. Canonical-split ESM-MSR (sigma = 1.0 and 0.5, Dual-view on multi-mutants), Mutate Everything, ThermoMPNN(-D), and SPURS(-multi) are complete across EXT8 (including PTMUL), MegaScale test, MGnify, Rocklin de novo, Domainome, and ProteinGym.
  2. Mutate Everything uses Stage 1 (singles) + Stage 2 (multi) on EXT8, MegaScale test, Rocklin de novo, and ProteinGym (lacking the same 2 >2,000-aa assays BRCA2 and POLG as HR), and Stage 2 (all 91/91 shards, 3 seeds) on MGnify.
  3. On ProteinGym, canonical ESM-MSR sigma = 0.5 covers 128/131 held-out WT assays (missing 3 >2,000-aa assays BRCA2, POLG, SCN5A) and 16/16 held-out multi-mutant assays. Panel c shows sigma in {{0, 0.5, 1.0}} (intermediate ticks 0.25 and 0.75 were not evaluated on the canonical split).
""",
    )
    print(f'[mega_fig3] Saved {out_path}.{{png,pdf}}')
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--B', type=int, default=1000)
    ap.add_argument('--from-cache', action='store_true', help='Reuse cached B-replicate bundle for instant layout tweaks')
    args = ap.parse_args()
    build_mega_splits_fig3(B=args.B, from_cache=args.from_cache)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
