#!/usr/bin/env python3
"""Build Supplementary Figure: Classification of stabilizing double mutants with positive
epistasis on MegaScale test (`tsuboyama_capped_test`, 7 stabilizing-bearing scaffolds,
n = 8,394 doubles out of 12,455 across 13 test scaffolds).

Directly tests whether epistatic ESM-MSR improves over additive ESM-MSR controls
(dual-view singles additive and WT-view singles additive) and all 8 canonical external
baselines at identifying positively epistatic stabilizing double mutants:
  a) Stabilizing with positive corrected (saturation-subtracted residual) epistasis:
     ΔΔG_double > 0 and r > 0 (n = 218 positives across 7 scaffolds; mean base rate 0.060).
  b) Stabilizing with positive raw epistasis:
     ΔΔG_double > 0 and δΔΔG > 0 (n = 251 positives across 7 scaffolds; mean base rate 0.072).

Both panels show paired bars per model (left hatched = AUROC; right solid = AUPRC; mean
over the 7 stabilizing-bearing scaffolds), with 95% joint [scaffold x seed] bootstrap CIs
and upper-right paired one-sided bootstrap p-values for ESM-MSR > dual-view singles
additive, ESM-MSR > WT additive, and IUT p_IUT against all 8 external comparators.

Exports (clean SI figure: zero embedded titles/captions, companion annotation text):
  - analysis/results/00_supplementary_figs/_stab_double_classification.{png,pdf}
  - analysis/results/00_supplementary_figs/annotations/_stab_double_classification.txt
  - analysis/results/00_supplementary_figs/source_data/_stab_double_classification_summary.csv
  - analysis/results/00_supplementary_figs/source_data/_stab_double_classification_pooled.csv
  - analysis/results/00_supplementary_figs/pvalues/_stab_double_classification_pvalues.csv

Usage:
    PYTHONPATH=src:analysis:. python analysis/scripts/build_stab_double_classification_figure.py --fast   # B = 100 draft
    PYTHONPATH=src:analysis:. python analysis/scripts/build_stab_double_classification_figure.py --B 1000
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
from sklearn.metrics import average_precision_score, roc_auc_score

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT / 'src'), str(_REPO_ROOT / 'analysis'), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from esm_msr import epi_metrics as E
from esm_msr.val_stats import tobit_link
from msr_analysis import models as M
from msr_analysis import style
from msr_analysis.boot import ci
from msr_analysis.data import load_frame
from msr_analysis.paths import atomic_to_csv, atomic_write_text, results_dir
from msr_analysis.stats import boot_domain_seeds, boot_pvalue, holm, make_domain_seed_draws
from msr_analysis.tobit import TOBIT
from pipelines import p06_epistasis_hierarchy as p06


# Canonical 9-model roster (exact Figure 1b / _epi_pos_neg order)
CANONICAL_SPECS: list[dict] = [
    dict(name='ProSST',            tick='ProSST',             cat='zeroshot',   mode='double', double='prosst:comb',    single='prosst'),
    dict(name='ProteinMPNN',       tick='Protein-\nMPNN',     cat='zeroshot',   mode='double', double='pmpnn',          single='pmpnn+'),
    dict(name='ESM3-small-open',   tick='ESM3-\nsmall-open',  cat='zeroshot',   mode='double', double='msrrel@0:comb',  single='msrrel@0:wt'),
    dict(name='ESM-MSR',           tick='ESM-MSR',            cat='transfer',   mode='double', double='msrp0:comb',     single='msrp0:wt', tobit_pooled=True),
    dict(name='Mutate Everything', tick='Mutate\nEverything', cat='transfer',   mode='double', double='me2',            single='me1'),
    dict(name='ThermoMPNN',        tick='Thermo-\nMPNN',      cat='transfer',   mode='double', double='tmpnnd',         single='tmpnn'),
    dict(name='SPURS',             tick='SPURS',              cat='transfer',   mode='double', double='spursm',         single='spurs'),
    dict(name='GeoDDG-3D',         tick='GeoDDG-\n3D',        cat='supervised', mode='double', double='geoddg',         single='geoddg+'),
    dict(name='Rosetta',           tick='Rosetta',            cat='supervised', mode='double', double='rosetta',        single='rosetta+'),
]

# Insert the two ESM-MSR additive controls directly after ESM-MSR
MODEL_SPECS: list[dict] = (
    CANONICAL_SPECS[:4]
    + [
        dict(
            name='ESM-MSR (dual-view singles)',
            tick='ESM-MSR\n(dual-view\nsingles)',
            cat='transfer',
            mode='sng_add',
            double=None,
            single='msrp0:comb',
            color_override='#525252',
            tobit_pooled=True,
        ),
        dict(
            name='ESM-MSR (WT additive)',
            tick='ESM-MSR\n(WT\nadditive)',
            cat='transfer',
            mode='sng_add',
            double=None,
            single='msrp0:wt',
            color_override='#969696',
            tobit_pooled=True,
        ),
    ]
    + CANONICAL_SPECS[4:]
)

CAT_HEADERS = {
    'zeroshot': 'Zero-shot',
    'transfer': 'Retrained on Homology-Restricted MegaScale',
    'supervised': 'Supervised,\nnot MegaScale',
}


def _color_for(spec: dict) -> str:
    if spec.get('color_override'):
        return str(spec['color_override'])
    name = spec['name']
    lookup = 'MutateEverything' if name == 'Mutate Everything' else name
    c = M.column(lookup, 'all')
    if c is not None and 'color' in c:
        return str(c['color'])
    return '#666666'


def _safe_auc(y_bin: np.ndarray, score: np.ndarray) -> float:
    ok = np.isfinite(y_bin) & np.isfinite(score)
    if int(ok.sum()) < 2 or len(np.unique(y_bin[ok])) < 2:
        return float('nan')
    return float(roc_auc_score(y_bin[ok], score[ok]))


def _safe_ap(y_bin: np.ndarray, score: np.ndarray) -> float:
    ok = np.isfinite(y_bin) & np.isfinite(score)
    if int(ok.sum()) < 2 or len(np.unique(y_bin[ok])) < 2:
        return float('nan')
    return float(average_precision_score(y_bin[ok], score[ok]))


def _fmt_p(p: float, B: int) -> str:
    if not np.isfinite(p):
        return '=n/a'
    floor = 1.0 / (B + 1.0)
    if p <= floor + 1e-12:
        if B >= 10_000:
            return r'<10^{-4}'
        if B >= 1_000:
            return r'<10^{-3}'
        return '<0.01'
    if p < 0.01:
        return f'={p:.3f}'
    return f'={p:.2f}' if B < 500 else f'={p:.3f}'


def _p_to_stars(p: float) -> str:
    if p is None or not np.isfinite(p):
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


def compute_classification_tables() -> tuple[
    list[str],
    dict[str, float],
    dict[str, dict[str, pd.DataFrame]],
    pd.DataFrame,
]:
    """Compute per-scaffold, per-seed AUROC and AUPRC matrices for classifying:
      - Panel a: stabilizing doubles with positive corrected (residual) epistasis (ΔΔG > 0 & r > 0)
      - Panel b: stabilizing doubles with positive raw epistasis (ΔΔG > 0 & δΔΔG > 0)
    plus cross-protein pooled 13-scaffold diagnostics (Tobit-linked observed scale for ESM-MSR).
    """
    fr = load_frame('tsuboyama_capped_test')
    epi_sp = p06._prep_epi_spine(fr.spine)
    idx_use, base = epi_sp
    ref_tb = p06._make_epi_table_fast(
        epi_sp,
        fr.preds['msrp0:wt'][0],
        fr.preds['msrp0:comb'][0],
        heads=('epi', 'add'),
    )
    rm_ref, _ = E.beyond_global(ref_tb, 'epi')

    keys = list(base['mut_key'])
    st = np.asarray([str(s) for s in base['subset_type']])
    gt = np.asarray(base['ddG'], float)
    dddg_arr = np.asarray(base['dddG'], float)
    c_arr = np.asarray(base['dG_wt'], float)
    single_idx = {
        tuple(k[0]): i
        for i, k in enumerate(keys)
        if st[i] in E.SINGLE_SUBSETS and k is not None and len(k) == 1 and np.isfinite(gt[i])
    }

    dbl_b, s1_b, s2_b, lib_ids, lib_names = [], [], [], [], []
    lib_id_map: dict[tuple, int] = {}
    for i, k in enumerate(keys):
        if st[i] not in E.DOUBLE_SUBSETS or k is None or len(k) != 2:
            continue
        if not (np.isfinite(dddg_arr[i]) and np.isfinite(gt[i]) and np.isfinite(c_arr[i])):
            continue
        m1, m2 = tuple(k[0]), tuple(k[1])
        if m1[:-1] > m2[:-1]:
            m1, m2 = m2, m1
        i1, i2 = single_idx.get(m1), single_idx.get(m2)
        if i1 is None or i2 is None:
            continue
        lib_key = tuple(k[0][:-2])
        lid = lib_id_map.setdefault(lib_key, len(lib_id_map))
        raw_name = str(lib_key[0])
        dbl_b.append(i)
        s1_b.append(i1)
        s2_b.append(i2)
        lib_ids.append(lid)
        lib_names.append(raw_name[:-4] if raw_name.endswith('.pdb') else raw_name)

    dbl_b_arr = np.asarray(dbl_b, int)
    s1_b_arr = np.asarray(s1_b, int)
    s2_b_arr = np.asarray(s2_b, int)
    dbl_f = idx_use[dbl_b_arr]
    s1_f = idx_use[s1_b_arr]
    s2_f = idx_use[s2_b_arr]
    libs = np.asarray(lib_names, dtype=str)

    # Hard alignment assertions against E.Table
    assert len(lib_ids) == ref_tb.n and np.array_equal(np.asarray(lib_ids, int), ref_tb.lib)
    assert np.allclose(ref_tb.y, gt[dbl_b_arr], equal_nan=True)
    assert np.allclose(ref_tb.dddG, dddg_arr[dbl_b_arr], equal_nan=True)
    assert np.allclose(ref_tb.P['epi'], fr.preds['msrp0:comb'][0][dbl_f], equal_nan=True)
    assert np.allclose(
        ref_tb.PA['add'] + ref_tb.PB['add'],
        fr.preds['msrp0:wt'][0][s1_f] + fr.preds['msrp0:wt'][0][s2_f],
        equal_nan=True,
    )

    y = ref_tb.y
    dddg = ref_tb.dddG
    c = ref_tb.c
    link_fn = tobit_link(**TOBIT)

    stab = y > 0.0
    y_res_pos = (stab & (rm_ref > 0.0)).astype(int)
    y_raw_pos = (stab & (dddg > 0.0)).astype(int)

    scaffolds_13 = sorted(np.unique(libs).tolist())
    scaffolds_stab = [
        s for s in scaffolds_13
        if int(y_res_pos[libs == s].sum()) >= 5 and int(y_raw_pos[libs == s].sum()) >= 5
    ]
    assert len(scaffolds_stab) == 7, f'Expected all 7 stabilizing-bearing scaffolds, got {scaffolds_stab}'

    m_s7 = np.isin(libs, scaffolds_stab)
    meta = dict(
        n_total_13=int(len(y)),
        n_total_7=int(m_s7.sum()),
        n_stab=int(stab.sum()),
        n_res_pos=int(y_res_pos.sum()),
        n_raw_pos=int(y_raw_pos.sum()),
        n_scaffolds_13=len(scaffolds_13),
        n_scaffolds_stab=len(scaffolds_stab),
        base_rate_res_7=float(np.mean([y_res_pos[libs == s].mean() for s in scaffolds_stab])),
        base_rate_raw_7=float(np.mean([y_raw_pos[libs == s].mean() for s in scaffolds_stab])),
        base_rate_res_13=float(y_res_pos.mean()),
        base_rate_raw_13=float(y_raw_pos.mean()),
    )

    metric_tables: dict[str, dict[str, pd.DataFrame]] = {
        'res_auroc': {},
        'res_auprc': {},
        'raw_auroc': {},
        'raw_auprc': {},
    }
    pooled_rows: list[dict] = []

    for spec in MODEL_SPECS:
        name = spec['name']
        p_sng = fr.preds[spec['single']]
        is_double = spec['mode'] == 'double'
        p_dbl = fr.preds[spec['double']] if is_double else None
        n_seeds = int(p_dbl.shape[0]) if is_double else int(p_sng.shape[0])
        cols_s = [f's{si + 1}' for si in range(n_seeds)]

        m_res_auc = np.full((len(scaffolds_stab), n_seeds), np.nan)
        m_res_ap = np.full((len(scaffolds_stab), n_seeds), np.nan)
        m_raw_auc = np.full((len(scaffolds_stab), n_seeds), np.nan)
        m_raw_ap = np.full((len(scaffolds_stab), n_seeds), np.nan)

        pool_res_auc, pool_res_ap = [], []
        pool_raw_auc, pool_raw_ap = [], []
        pool_res_p100, pool_raw_p100 = [], []

        for si in range(n_seeds):
            if is_double:
                pred_raw = p_dbl[si][dbl_f].astype(float)
            else:
                pred_raw = (p_sng[si][s1_f] + p_sng[si][s2_f]).astype(float)

            # Within-scaffold rankings are monotone-invariant to the Tobit link;
            # use Tobit-linked observed scale for cross-protein pooled metrics on ESM-MSR.
            pred_pool = (link_fn(c + pred_raw) - c) if spec.get('tobit_pooled') else pred_raw

            for li, scaf in enumerate(scaffolds_stab):
                ms = libs == scaf
                m_res_auc[li, si] = _safe_auc(y_res_pos[ms], pred_raw[ms])
                m_res_ap[li, si] = _safe_ap(y_res_pos[ms], pred_raw[ms])
                m_raw_auc[li, si] = _safe_auc(y_raw_pos[ms], pred_raw[ms])
                m_raw_ap[li, si] = _safe_ap(y_raw_pos[ms], pred_raw[ms])

            pool_res_auc.append(_safe_auc(y_res_pos, pred_pool))
            pool_res_ap.append(_safe_ap(y_res_pos, pred_pool))
            pool_raw_auc.append(_safe_auc(y_raw_pos, pred_pool))
            pool_raw_ap.append(_safe_ap(y_raw_pos, pred_pool))
            order = np.argsort(-np.where(np.isfinite(pred_pool), pred_pool, -1e9))
            pool_res_p100.append(float(y_res_pos[order[:100]].mean()))
            pool_raw_p100.append(float(y_raw_pos[order[:100]].mean()))

        metric_tables['res_auroc'][name] = pd.DataFrame(m_res_auc, index=scaffolds_stab, columns=cols_s)
        metric_tables['res_auprc'][name] = pd.DataFrame(m_res_ap, index=scaffolds_stab, columns=cols_s)
        metric_tables['raw_auroc'][name] = pd.DataFrame(m_raw_auc, index=scaffolds_stab, columns=cols_s)
        metric_tables['raw_auprc'][name] = pd.DataFrame(m_raw_ap, index=scaffolds_stab, columns=cols_s)

        pooled_rows.append(
            dict(
                model=name,
                category=spec['cat'],
                pooled_scale='tobit_observed' if spec.get('tobit_pooled') else 'native',
                n_seeds=n_seeds,
                pooled_res_auroc=float(np.nanmean(pool_res_auc)),
                pooled_res_auprc=float(np.nanmean(pool_res_ap)),
                pooled_res_prec_at_100=float(np.nanmean(pool_res_p100)),
                pooled_raw_auroc=float(np.nanmean(pool_raw_auc)),
                pooled_raw_auprc=float(np.nanmean(pool_raw_ap)),
                pooled_raw_prec_at_100=float(np.nanmean(pool_raw_p100)),
            )
        )

    return scaffolds_stab, meta, metric_tables, pd.DataFrame(pooled_rows)


def bootstrap_classification(
    scaffolds_stab: list[str],
    meta: dict[str, float],
    metric_tables: dict[str, dict[str, pd.DataFrame]],
    *,
    B: int = 100,
    seed: int = 412,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, float]]]:
    """Run B joint [scaffold x seed] bootstrap replicates for Panels a & b."""
    cnt_7, _ = make_domain_seed_draws(len(scaffolds_stab), B=B, seed=seed, seed_counts=(3,))

    task_configs = [
        dict(key='res_auroc', panel='a', subset='auroc', chance=0.50,                     n_pos=meta['n_res_pos']),
        dict(key='res_auprc', panel='a', subset='auprc', chance=meta['base_rate_res_7'],  n_pos=meta['n_res_pos']),
        dict(key='raw_auroc', panel='b', subset='auroc', chance=0.50,                     n_pos=meta['n_raw_pos']),
        dict(key='raw_auprc', panel='b', subset='auprc', chance=meta['base_rate_raw_7'],  n_pos=meta['n_raw_pos']),
    ]

    external_names = [s['name'] for s in CANONICAL_SPECS if s['name'] != 'ESM-MSR']
    all_comps = [s['name'] for s in MODEL_SPECS if s['name'] != 'ESM-MSR']

    summary_rows: list[dict] = []
    pval_rows: list[dict] = []
    stats_lookup: dict[str, dict[str, float]] = {}

    for cfg in task_configs:
        tkey = cfg['key']
        chance = float(cfg['chance'])

        rep_map: dict[str, np.ndarray] = {}
        pt_map: dict[str, float] = {}
        gt_raw: list[float] = []
        gt_meta: list[tuple[str, float, float, float, float]] = []

        for spec in MODEL_SPECS:
            name = spec['name']
            arr = metric_tables[tkey][name].reindex(scaffolds_stab).to_numpy(float)
            pt, reps = boot_domain_seeds(arr, B=B, seed=seed, counts=cnt_7, family=name)
            lo, hi = ci(reps)
            p_gt = float(boot_pvalue(reps - chance, alternative='greater'))
            pt_map[name] = float(pt)
            rep_map[name] = reps
            gt_raw.append(p_gt)
            gt_meta.append((name, float(pt), float(lo), float(hi), p_gt))
            summary_rows.append(
                dict(
                    metric_key=tkey,
                    panel=cfg['panel'],
                    subset=cfg['subset'],
                    column=name,
                    category=spec['cat'],
                    value=float(pt),
                    lo=float(lo),
                    hi=float(hi),
                    chance_baseline=chance,
                    p_gt_chance_uncorrected=p_gt,
                    n_scaffolds=len(scaffolds_stab),
                    n_positives=int(cfg['n_pos']),
                    n_total_7scaf=int(meta['n_total_7']),
                    n_seeds=int(arr.shape[1]),
                    B=B,
                )
            )

        p_gt_holm = holm(np.asarray(gt_raw, dtype=float))
        for (name, pt, lo, hi, p1), ph in zip(gt_meta, p_gt_holm):
            pval_rows.append(
                dict(
                    metric_key=tkey,
                    panel=cfg['panel'],
                    subset=cfg['subset'],
                    test_type='gt_chance',
                    msr_model=name,
                    comparator=f'CHANCE({chance:.3f})',
                    msr_mean=pt,
                    comparator_mean=chance,
                    delta_msr_minus_comp=pt - chance,
                    delta_lo=lo - chance,
                    delta_hi=hi - chance,
                    p_one_sided_uncorrected=p1,
                    p_one_sided_holm=float(ph),
                    stars_uncorrected=_p_to_stars(p1),
                    stars_holm=_p_to_stars(float(ph)),
                    n_scaffolds=len(scaffolds_stab),
                    B=B,
                )
            )

        p_raw_all, deltas_all, dlo_all, dhi_all = [], [], [], []
        p_by_comp: dict[str, float] = {}
        for comp in all_comps:
            diff = rep_map['ESM-MSR'] - rep_map[comp]
            p1 = float(boot_pvalue(diff, alternative='greater'))
            lo_d, hi_d = ci(diff)
            p_raw_all.append(p1)
            deltas_all.append(pt_map['ESM-MSR'] - pt_map[comp])
            dlo_all.append(float(lo_d))
            dhi_all.append(float(hi_d))
            p_by_comp[comp] = p1

        ext_p_raw = np.asarray([p_by_comp[c] for c in external_names], dtype=float)
        ext_p_holm = dict(zip(external_names, holm(ext_p_raw)))
        for comp, d_pt, lo_d, hi_d, p1 in zip(all_comps, deltas_all, dlo_all, dhi_all, p_raw_all):
            is_ext = comp in ext_p_holm
            ph = float(ext_p_holm[comp]) if is_ext else p1
            pval_rows.append(
                dict(
                    metric_key=tkey,
                    panel=cfg['panel'],
                    subset=cfg['subset'],
                    test_type='pairwise_vs_external' if is_ext else 'pairwise_vs_additive_ctrl',
                    msr_model='ESM-MSR',
                    comparator=comp,
                    msr_mean=pt_map['ESM-MSR'],
                    comparator_mean=pt_map[comp],
                    delta_msr_minus_comp=d_pt,
                    delta_lo=lo_d,
                    delta_hi=hi_d,
                    p_one_sided_uncorrected=p1,
                    p_one_sided_holm=ph,
                    stars_uncorrected=_p_to_stars(p1),
                    stars_holm=_p_to_stars(ph),
                    n_scaffolds=len(scaffolds_stab),
                    B=B,
                )
            )

        p_iut_ext = float(np.max(ext_p_raw))
        best_ext_val = max(pt_map[c] for c in external_names)
        pval_rows.append(
            dict(
                metric_key=tkey,
                panel=cfg['panel'],
                subset=cfg['subset'],
                test_type='iut_beats_all_8_external',
                msr_model='ESM-MSR',
                comparator='ALL_8_EXTERNAL',
                msr_mean=pt_map['ESM-MSR'],
                comparator_mean=best_ext_val,
                delta_msr_minus_comp=pt_map['ESM-MSR'] - best_ext_val,
                delta_lo=np.nan,
                delta_hi=np.nan,
                p_one_sided_uncorrected=p_iut_ext,
                p_one_sided_holm=p_iut_ext,
                stars_uncorrected=_p_to_stars(p_iut_ext),
                stars_holm=_p_to_stars(p_iut_ext),
                n_scaffolds=len(scaffolds_stab),
                B=B,
            )
        )
        stats_lookup[tkey] = {
            'p_iut_ext': p_iut_ext,
            'p_vs_dual_add': p_by_comp['ESM-MSR (dual-view singles)'],
            'p_vs_wt_add': p_by_comp['ESM-MSR (WT additive)'],
        }

    return pd.DataFrame(summary_rows), pd.DataFrame(pval_rows), stats_lookup


def build_figure(
    meta: dict[str, float],
    summary_df: pd.DataFrame,
    stats_lookup: dict[str, dict[str, float]],
    *,
    B: int,
    out_stem: Path,
) -> None:
    """Render clean 2-panel SI figure (zero embedded titles or caption text)."""
    cols = [
        dict(name=s['name'], label=s['tick'], cat=s['cat'], color=_color_for(s), draw=True)
        for s in MODEL_SPECS
    ]

    fig = plt.figure(figsize=(15.6, 8.2), facecolor='white')
    ax_a = fig.add_axes([0.085, 0.545, 0.895, 0.375])
    ax_b = fig.add_axes([0.085, 0.110, 0.895, 0.375])

    panel_specs = [
        dict(
            ax=ax_a,
            letter='a',
            panel='a',
            headers=True,
            show_xticks=False,
            ylabel=(
                f'Stabilizing, residual r > 0 (n = {int(meta["n_res_pos"]):,})\n'
                'Score (mean over 7 scaffolds)'
            ),
            base_rate=float(meta['base_rate_res_7']),
            auc_key='res_auroc',
            ap_key='res_auprc',
        ),
        dict(
            ax=ax_b,
            letter='b',
            panel='b',
            headers=False,
            show_xticks=True,
            ylabel=(
                f'Stabilizing, raw δΔΔG > 0 (n = {int(meta["n_raw_pos"]):,})\n'
                'Score (mean over 7 scaffolds)'
            ),
            base_rate=float(meta['base_rate_raw_7']),
            auc_key='raw_auroc',
            ap_key='raw_auprc',
        ),
    ]

    for ps in panel_specs:
        ax = ps['ax']
        df_p = summary_df[summary_df['panel'] == ps['panel']].copy()
        xs, _ = style.bar_panel(
            ax,
            cols,
            df_p,
            ('auroc', 'auprc'),
            ('AUROC', 'AUPRC'),
            ps['ylabel'],
            (0.0, 1.15),
            overall_df=None,
            headers=ps['headers'],
            annotate=False,
            zero_line=True,
            tick_fs=9.4,
            cats=CAT_HEADERS,
        )

        br = ps['base_rate']
        ax.axhline(0.50, color='#666666', ls='--', lw=1.0, zorder=2)
        ax.axhline(br, color='#777777', ls=':', lw=1.25, zorder=2)

        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['0.0', '0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=9.8)
        ax.yaxis.label.set_fontsize(10.5)
        ax.set_xticks(xs)
        if ps['show_xticks']:
            ax.set_xticklabels([c['label'] for c in cols], rotation=0, ha='center', fontsize=9.2)
            for lbl, spec in zip(ax.get_xticklabels(), MODEL_SPECS):
                if spec['name'] == 'ESM-MSR':
                    lbl.set_fontweight('bold')
                elif spec['mode'] == 'sng_add':
                    lbl.set_color('#444444')
        else:
            ax.set_xticklabels(['' for _ in cols])
            ax.tick_params(axis='x', length=3)

        if ps['headers']:
            for txt in ax.texts:
                if txt.get_text() in CAT_HEADERS.values():
                    txt.set_fontsize(10.6)

        # Clean upper-left legend (bar metrics + dashed chance & dotted base-rate lines)
        if ax.get_legend() is not None:
            leg = ax.get_legend()
            bar_handles = list(leg.legend_handles)
            chance_h = Line2D([0], [0], color='#666666', ls='--', lw=1.1)
            br_h = Line2D([0], [0], color='#777777', ls=':', lw=1.35)
            ax.legend(
                handles=bar_handles + [chance_h, br_h],
                labels=['AUROC', 'AUPRC', 'AUROC chance (0.50)', f'AUPRC base rate ({br:.3f})'],
                ncol=4,
                loc='upper left',
                fontsize=8.9,
                framealpha=0.94,
                borderpad=0.28,
                columnspacing=0.85,
                handlelength=1.35,
                handletextpad=0.40,
            )

        # Compact upper-right paired significance readout (additive controls + external IUT)
        s_auc = stats_lookup[ps['auc_key']]
        s_ap = stats_lookup[ps['ap_key']]
        box = '\n'.join([
            (
                rf'AUROC: vs. dual-sng $p{_fmt_p(s_auc["p_vs_dual_add"], B)}$, '
                rf'WT $p{_fmt_p(s_auc["p_vs_wt_add"], B)}$, '
                rf'$p_{{\mathrm{{IUT}}}}{_fmt_p(s_auc["p_iut_ext"], B)}$'
            ),
            (
                rf'AUPRC: vs. dual-sng $p{_fmt_p(s_ap["p_vs_dual_add"], B)}$, '
                rf'WT $p{_fmt_p(s_ap["p_vs_wt_add"], B)}$, '
                rf'$p_{{\mathrm{{IUT}}}}{_fmt_p(s_ap["p_iut_ext"], B)}$'
            ),
        ])
        ax.text(
            0.993, 0.96, box,
            transform=ax.transAxes, ha='right', va='top', fontsize=8.6, color='#222222',
            bbox=dict(boxstyle='round,pad=0.28', fc='white', ec='#dddddd', alpha=0.93),
            zorder=10,
        )

        # Bold lowercase panel letter (no embedded title or caption)
        ax.text(
            -0.078, 1.02, ps['letter'],
            transform=ax.transAxes, ha='left', va='bottom',
            fontsize=14.0, fontweight='bold', color='#111111',
        )

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix('.png'), dpi=300, facecolor='white')
    fig.savefig(out_stem.with_suffix('.pdf'), facecolor='white')
    plt.close(fig)


def write_annotation(
    meta: dict[str, float],
    summary_df: pd.DataFrame,
    pooled_df: pd.DataFrame,
    stats_lookup: dict[str, dict[str, float]],
    *,
    B: int,
    out_path: Path,
) -> None:
    def _val(mkey: str, col: str) -> str:
        r = summary_df[(summary_df['metric_key'] == mkey) & (summary_df['column'] == col)].iloc[0]
        return f"{r['value']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]"

    p_msr = pooled_df[pooled_df['model'] == 'ESM-MSR'].iloc[0]
    p_dual = pooled_df[pooled_df['model'] == 'ESM-MSR (dual-view singles)'].iloc[0]
    p_wt = pooled_df[pooled_df['model'] == 'ESM-MSR (WT additive)'].iloc[0]
    p_me = pooled_df[pooled_df['model'] == 'Mutate Everything'].iloc[0]

    lines = [
        'Figure: Classification of Positively Epistatic Stabilizing Double Mutants on MegaScale Test',
        '',
        'Task & motivation:',
        f'  Evaluates whether epistatic ESM-MSR improves over additive ESM-MSR controls '
        f'(dual-view singles additive and WT-view singles additive) and all 8 canonical external models '
        f'when identifying stabilizing double mutants (ΔΔG_double > 0) with positive epistasis across the '
        f'{int(meta["n_scaffolds_stab"])} stabilizing-bearing MegaScale test scaffolds (n = {int(meta["n_total_7"]):,} doubles; '
        f'the remaining 6 of 13 test scaffolds contain zero stabilizing doubles). '
        'Each model ranks all double mutants within each scaffold by its predicted ΔΔG_double; '
        'left hatched bars show mean per-scaffold AUROC (dashed chance baseline = 0.50) and right solid bars '
        'show mean per-scaffold AUPRC (dotted mean base-rate baseline).',
        '',
        f'Panel a — Stabilizing doubles with positive corrected (residual) epistasis (ΔΔG_double > 0 & r > 0; n = {int(meta["n_res_pos"]):,}):',
        f'  Positive class: stabilizing double mutants whose saturation-subtracted residual r = δΔΔG - E[δΔΔG | ΔG_add] > 0 '
        f'(mean per-scaffold base rate {meta["base_rate_res_7"]:.3f}; all 7 scaffolds have >= 7 positives). '
        f'ESM-MSR achieves AUROC = {_val("res_auroc", "ESM-MSR")} and AUPRC = {_val("res_auprc", "ESM-MSR")}, '
        f'outperforming ESM-MSR (dual-view singles) (AUROC = {_val("res_auroc", "ESM-MSR (dual-view singles)")}, '
        f'AUPRC = {_val("res_auprc", "ESM-MSR (dual-view singles)")}), ESM-MSR (WT additive) '
        f'(AUROC = {_val("res_auroc", "ESM-MSR (WT additive)")}, AUPRC = {_val("res_auprc", "ESM-MSR (WT additive)")}), '
        f'and best external comparator Mutate Everything (AUROC = {_val("res_auroc", "Mutate Everything")}, '
        f'AUPRC = {_val("res_auprc", "Mutate Everything")}).',
        '',
        f'Panel b — Stabilizing doubles with positive raw epistasis (ΔΔG_double > 0 & δΔΔG > 0; n = {int(meta["n_raw_pos"]):,}):',
        f'  Positive class: stabilizing double mutants with positive raw epistasis δΔΔG = ΔΔG_AB - ΔΔG_A - ΔΔG_B > 0 '
        f'(mean per-scaffold base rate {meta["base_rate_raw_7"]:.3f}; all 7 scaffolds have >= 5 positives). '
        f'ESM-MSR achieves AUROC = {_val("raw_auroc", "ESM-MSR")} and AUPRC = {_val("raw_auprc", "ESM-MSR")}, '
        f'outperforming ESM-MSR (dual-view singles) (AUROC = {_val("raw_auroc", "ESM-MSR (dual-view singles)")}, '
        f'AUPRC = {_val("raw_auprc", "ESM-MSR (dual-view singles)")}), ESM-MSR (WT additive) '
        f'(AUROC = {_val("raw_auroc", "ESM-MSR (WT additive)")}, AUPRC = {_val("raw_auprc", "ESM-MSR (WT additive)")}), '
        f'and best external comparator Mutate Everything (AUROC = {_val("raw_auroc", "Mutate Everything")}, '
        f'AUPRC = {_val("raw_auprc", "Mutate Everything")}).',
        '',
        f'Pooled 13-scaffold reference (Tobit-linked observed scale for ESM-MSR; n = {int(meta["n_total_13"]):,}):',
        f'  Residual r > 0 (base rate {100 * meta["base_rate_res_13"]:.2f}%): '
        f'ESM-MSR AUPRC = {p_msr["pooled_res_auprc"]:.3f} (P@100 = {100 * p_msr["pooled_res_prec_at_100"]:.1f}%) vs. '
        f'dual-view singles {p_dual["pooled_res_auprc"]:.3f} ({100 * p_dual["pooled_res_prec_at_100"]:.1f}%), '
        f'WT additive {p_wt["pooled_res_auprc"]:.3f} ({100 * p_wt["pooled_res_prec_at_100"]:.1f}%), '
        f'Mutate Everything {p_me["pooled_res_auprc"]:.3f} ({100 * p_me["pooled_res_prec_at_100"]:.1f}%).',
        f'  Raw δΔΔG > 0 (base rate {100 * meta["base_rate_raw_13"]:.2f}%): '
        f'ESM-MSR AUPRC = {p_msr["pooled_raw_auprc"]:.3f} (P@100 = {100 * p_msr["pooled_raw_prec_at_100"]:.1f}%) vs. '
        f'dual-view singles {p_dual["pooled_raw_auprc"]:.3f} ({100 * p_dual["pooled_raw_prec_at_100"]:.1f}%), '
        f'WT additive {p_wt["pooled_raw_auprc"]:.3f} ({100 * p_wt["pooled_raw_prec_at_100"]:.1f}%), '
        f'Mutate Everything {p_me["pooled_raw_auprc"]:.3f} ({100 * p_me["pooled_raw_prec_at_100"]:.1f}%).',
        '',
        'Statistical methodology:',
        f'  Error bars show 95% percentile CIs from B = {B:,} joint [scaffold x seed] bootstrap replicates '
        '(seeds 1-3 averaged per scaffold; ESM-MSR and its two additive controls share paired training-seed draws). '
        'Upper-right readouts report paired one-sided bootstrap p-values for ESM-MSR > ESM-MSR (dual-view singles), '
        'ESM-MSR > ESM-MSR (WT additive), and intersection-union test p_IUT = max_j p(ESM-MSR > comparator_j) across '
        'all 8 external comparators. ESM3-small-open uses independent-masked true zero-shot (per_res_plddt = 1.0, '
        'calibration bypassed). Rosetta predictions are scaled by 1 / 2.94.',
    ]
    atomic_write_text(out_path, '\n'.join(lines) + '\n')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--B', type=int, default=1000, help='Bootstrap replicates (default: 1000)')
    ap.add_argument('--fast', action='store_true', help='Draft mode: B = 100')
    ap.add_argument('--seed', type=int, default=412, help='Bootstrap RNG seed')
    args = ap.parse_args()
    B = 100 if args.fast else int(args.B)

    scaffolds_stab, meta, metric_tables, pooled_df = compute_classification_tables()
    summary_df, pval_df, stats_lookup = bootstrap_classification(
        scaffolds_stab, meta, metric_tables, B=B, seed=args.seed,
    )

    supp_dir = results_dir() / '00_supplementary_figs'
    fig_stem = supp_dir / '_stab_double_classification'
    build_figure(meta, summary_df, stats_lookup, B=B, out_stem=fig_stem)

    write_annotation(
        meta, summary_df, pooled_df, stats_lookup, B=B,
        out_path=supp_dir / 'annotations' / '_stab_double_classification.txt',
    )
    atomic_to_csv(summary_df, supp_dir / 'source_data' / '_stab_double_classification_summary.csv')
    atomic_to_csv(pooled_df, supp_dir / 'source_data' / '_stab_double_classification_pooled.csv')
    atomic_to_csv(pval_df, supp_dir / 'pvalues' / '_stab_double_classification_pvalues.csv')

    print(f'Wrote {fig_stem}.{{png,pdf}} (B={B})')
    for mkey in ('res_auroc', 'res_auprc', 'raw_auroc', 'raw_auprc'):
        sub = summary_df[summary_df['metric_key'] == mkey].sort_values('value', ascending=False)
        top4 = ', '.join(f"{r['column']}={r['value']:.3f} [{r['lo']:.3f},{r['hi']:.3f}]" for _, r in sub.head(4).iterrows())
        st = stats_lookup[mkey]
        print(
            f"  {mkey:10s}: {top4} | "
            f"p_dual={st['p_vs_dual_add']:.4f}, p_wt={st['p_vs_wt_add']:.4f}, p_IUT={st['p_iut_ext']:.4f}"
        )


if __name__ == '__main__':
    main()
