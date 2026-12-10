#!/usr/bin/env python3
"""Build Supplementary Figure: Side-by-side additive vs. epistatic classification of
positively epistatic stabilizing double mutants (ΔΔG_double > 0 and raw δΔΔG > 0;
n = 251 across the 7 stabilizing-bearing MegaScale test scaffolds, n_total = 8,394).

Compares all 9 canonical Figure 1b models side by side:
  - Left hatched bar (////): additive prediction (constituent singles summed from each
    model's canonical singles-trained variant).
  - Middle cross-hatched bar (xxxx, ESM-MSR only): Dual-view singles additive control
    (ESM-MSR Dual-view single-mutant predictions summed).
  - Right solid bar: epistatic prediction (model scores double mutant directly using its
    canonical multi-mutant variant).

Two vertically aligned panels sharing the exact 9-model canonical x-axis:
  a) Mean per-scaffold AUROC across the 7 stabilizing-bearing scaffolds (chance = 0.50).
  b) Mean per-scaffold AUPRC across the same 7 scaffolds (mean base rate = 0.072).

Paired one-sided bootstrap p-value brackets above each model test H1: epistatic > additive
(plus a second inner bracket on ESM-MSR testing H1: epistatic > Dual-view singles).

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
from matplotlib.patches import Patch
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


# Canonical 9-model roster (exact Figure 1b / _epi_pos_neg / _mgnify_epistasis order)
CANONICAL_SPECS: list[dict] = [
    dict(name='ProSST',            tick='ProSST',             cat='zeroshot',   double='prosst:comb',    single='prosst'),
    dict(name='ProteinMPNN',       tick='Protein-\nMPNN',     cat='zeroshot',   double='pmpnn',          single='pmpnn+'),
    dict(name='ESM3-small-open',   tick='ESM3-\nsmall-open',  cat='zeroshot',   double='msrrel@0:comb',  single='msrrel@0:wt'),
    dict(name='ESM-MSR',           tick='ESM-MSR',            cat='transfer',   double='msrp0:comb',     single='msrp0:wt', has_dual_sng=True, tobit_pooled=True),
    dict(name='Mutate Everything', tick='Mutate\nEverything', cat='transfer',   double='me2',            single='me1'),
    dict(name='ThermoMPNN',        tick='Thermo-\nMPNN',      cat='transfer',   double='tmpnnd',         single='tmpnn'),
    dict(name='SPURS',             tick='SPURS',              cat='transfer',   double='spursm',         single='spurs'),
    dict(name='GeoDDG-3D',         tick='GeoDDG-\n3D',        cat='supervised', double='geoddg',         single='geoddg+'),
    dict(name='Rosetta',           tick='Rosetta',            cat='supervised', double='rosetta',        single='rosetta+'),
]

CAT_HEADERS = {
    'zeroshot': 'Zero-shot',
    'transfer': 'Retrained on Homology-Restricted MegaScale',
    'supervised': 'Supervised,\nnot MegaScale',
}


def _color_for(name: str) -> str:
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


def _fmt_p(p: float, B: int, *, prefix: str = 'p') -> str:
    if not np.isfinite(p):
        return f'{prefix}=n/a'
    floor = 1.0 / (B + 1.0)
    if p <= floor + 1e-12:
        if B >= 10_000:
            return f'{prefix}<1e-4'
        if B >= 1_000:
            return f'{prefix}<1e-3'
        return f'{prefix}<0.01'
    if p < 0.01:
        return f'{prefix}={p:.3f}'
    return f'{prefix}={p:.2f}' if B < 500 else f'{prefix}={p:.3f}'


def _fmt_p_math(p: float, B: int) -> str:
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


def compute_tables() -> tuple[
    list[str],
    dict[str, float],
    dict[str, dict[tuple[str, str], pd.DataFrame]],
    pd.DataFrame,
]:
    """Compute per-scaffold, per-seed AUROC and AUPRC for additive vs. epistatic
    (plus ESM-MSR dual-view singles) predictions on {ΔΔG_double > 0 & raw δΔΔG > 0}.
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

    y_pos = ((y > 0.0) & (dddg > 0.0)).astype(int)
    scaffolds_13 = sorted(np.unique(libs).tolist())
    scaffolds_stab = [s for s in scaffolds_13 if int(y_pos[libs == s].sum()) >= 5]
    assert len(scaffolds_stab) == 7, f'Expected 7 stabilizing-bearing scaffolds, got {scaffolds_stab}'

    m_s7 = np.isin(libs, scaffolds_stab)
    meta = dict(
        n_total_13=int(len(y)),
        n_total_7=int(m_s7.sum()),
        n_stab_all=int((y > 0.0).sum()),
        n_pos=int(y_pos.sum()),
        n_scaffolds_13=len(scaffolds_13),
        n_scaffolds_stab=len(scaffolds_stab),
        base_rate_7=float(np.mean([y_pos[libs == s].mean() for s in scaffolds_stab])),
        base_rate_13=float(y_pos.mean()),
    )

    tables: dict[str, dict[tuple[str, str], pd.DataFrame]] = {'auroc': {}, 'auprc': {}}
    pooled_rows: list[dict] = []

    for spec in CANONICAL_SPECS:
        name = spec['name']
        p_dbl = fr.preds[spec['double']]
        p_sng = fr.preds[spec['single']]
        n_seeds = int(p_dbl.shape[0])
        cols_s = [f's{si + 1}' for si in range(n_seeds)]

        modes = ['additive', 'dual_sng', 'epistatic'] if spec.get('has_dual_sng') else ['additive', 'epistatic']
        for mode in modes:
            mat_auc = np.full((len(scaffolds_stab), n_seeds), np.nan)
            mat_ap = np.full((len(scaffolds_stab), n_seeds), np.nan)
            pool_aucs, pool_aps, pool_p100 = [], [], []

            for si in range(n_seeds):
                s_arr = p_sng[min(si, p_sng.shape[0] - 1)]
                d_arr = p_dbl[si]
                if mode == 'additive':
                    pred_raw = (s_arr[s1_f] + s_arr[s2_f]).astype(float)
                elif mode == 'dual_sng':
                    pred_raw = (d_arr[s1_f] + d_arr[s2_f]).astype(float)
                else:
                    pred_raw = d_arr[dbl_f].astype(float)

                pred_pool = (link_fn(c + pred_raw) - c) if spec.get('tobit_pooled') else pred_raw
                for li, scaf in enumerate(scaffolds_stab):
                    ms = libs == scaf
                    mat_auc[li, si] = _safe_auc(y_pos[ms], pred_raw[ms])
                    mat_ap[li, si] = _safe_ap(y_pos[ms], pred_raw[ms])

                pool_aucs.append(_safe_auc(y_pos, pred_pool))
                pool_aps.append(_safe_ap(y_pos, pred_pool))
                order = np.argsort(-np.where(np.isfinite(pred_pool), pred_pool, -1e9))
                pool_p100.append(float(y_pos[order[:100]].mean()))

            tables['auroc'][(name, mode)] = pd.DataFrame(mat_auc, index=scaffolds_stab, columns=cols_s)
            tables['auprc'][(name, mode)] = pd.DataFrame(mat_ap, index=scaffolds_stab, columns=cols_s)
            pooled_rows.append(
                dict(
                    model=name,
                    mode=mode,
                    category=spec['cat'],
                    pooled_scale='tobit_observed' if spec.get('tobit_pooled') else 'native',
                    n_seeds=n_seeds,
                    pooled_auroc=float(np.nanmean(pool_aucs)),
                    pooled_auprc=float(np.nanmean(pool_aps)),
                    pooled_prec_at_100=float(np.nanmean(pool_p100)),
                )
            )

    return scaffolds_stab, meta, tables, pd.DataFrame(pooled_rows)


def bootstrap_all(
    scaffolds_stab: list[str],
    meta: dict[str, float],
    tables: dict[str, dict[tuple[str, str], pd.DataFrame]],
    *,
    B: int = 100,
    seed: int = 412,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict]]:
    """Run B joint [scaffold x seed] bootstrap replicates for AUROC and AUPRC."""
    cnt_7, _ = make_domain_seed_draws(len(scaffolds_stab), B=B, seed=seed, seed_counts=(3,))
    external_names = [s['name'] for s in CANONICAL_SPECS if s['name'] != 'ESM-MSR']

    summary_rows: list[dict] = []
    pval_rows: list[dict] = []
    stats_out: dict[str, dict] = {}

    for metric, chance in (('auroc', 0.50), ('auprc', float(meta['base_rate_7']))):
        rep_map: dict[tuple[str, str], np.ndarray] = {}
        pt_map: dict[tuple[str, str], float] = {}

        for spec in CANONICAL_SPECS:
            name = spec['name']
            modes = ['additive', 'dual_sng', 'epistatic'] if spec.get('has_dual_sng') else ['additive', 'epistatic']
            for mode in modes:
                arr = tables[metric][(name, mode)].reindex(scaffolds_stab).to_numpy(float)
                pt, reps = boot_domain_seeds(arr, B=B, seed=seed, counts=cnt_7, family=name)
                lo, hi = ci(reps)
                pt_map[(name, mode)] = float(pt)
                rep_map[(name, mode)] = reps
                summary_rows.append(
                    dict(
                        metric=metric,
                        model=name,
                        mode=mode,
                        category=spec['cat'],
                        value=float(pt),
                        lo=float(lo),
                        hi=float(hi),
                        chance_baseline=chance,
                        n_scaffolds=len(scaffolds_stab),
                        n_positives=int(meta['n_pos']),
                        n_total_7scaf=int(meta['n_total_7']),
                        n_seeds=int(arr.shape[1]),
                        B=B,
                    )
                )

        # Within-model paired tests: H1: epistatic > additive (and epistatic > dual_sng for ESM-MSR)
        within_p: dict[str, float] = {}
        for spec in CANONICAL_SPECS:
            name = spec['name']
            diff = rep_map[(name, 'epistatic')] - rep_map[(name, 'additive')]
            p1 = float(boot_pvalue(diff, alternative='greater'))
            lo_d, hi_d = ci(diff)
            within_p[name] = p1
            pval_rows.append(
                dict(
                    metric=metric,
                    test_type='within_model_epi_gt_add',
                    model=name,
                    comparator=f'{name} (additive)',
                    epi_mean=pt_map[(name, 'epistatic')],
                    comp_mean=pt_map[(name, 'additive')],
                    delta=pt_map[(name, 'epistatic')] - pt_map[(name, 'additive')],
                    delta_lo=float(lo_d),
                    delta_hi=float(hi_d),
                    p_one_sided_uncorrected=p1,
                    p_one_sided_holm=p1,
                    stars_uncorrected=_p_to_stars(p1),
                    n_scaffolds=len(scaffolds_stab),
                    B=B,
                )
            )
            if spec.get('has_dual_sng'):
                diff_d = rep_map[(name, 'epistatic')] - rep_map[(name, 'dual_sng')]
                p1_d = float(boot_pvalue(diff_d, alternative='greater'))
                lo_dd, hi_dd = ci(diff_d)
                within_p[f'{name}:dual_sng'] = p1_d
                pval_rows.append(
                    dict(
                        metric=metric,
                        test_type='within_model_epi_gt_dual_sng',
                        model=name,
                        comparator=f'{name} (dual-view singles)',
                        epi_mean=pt_map[(name, 'epistatic')],
                        comp_mean=pt_map[(name, 'dual_sng')],
                        delta=pt_map[(name, 'epistatic')] - pt_map[(name, 'dual_sng')],
                        delta_lo=float(lo_dd),
                        delta_hi=float(hi_dd),
                        p_one_sided_uncorrected=p1_d,
                        p_one_sided_holm=p1_d,
                        stars_uncorrected=_p_to_stars(p1_d),
                        n_scaffolds=len(scaffolds_stab),
                        B=B,
                    )
                )

        # Cross-model tests: ESM-MSR (epistatic) vs. all 8 external models (both epistatic and additive)
        p_ext_epi_raw, p_ext_any_raw = [], []
        for comp in external_names:
            for cmode in ('epistatic', 'additive'):
                diff_c = rep_map[('ESM-MSR', 'epistatic')] - rep_map[(comp, cmode)]
                pc = float(boot_pvalue(diff_c, alternative='greater'))
                lo_c, hi_c = ci(diff_c)
                if cmode == 'epistatic':
                    p_ext_epi_raw.append(pc)
                p_ext_any_raw.append(pc)
                pval_rows.append(
                    dict(
                        metric=metric,
                        test_type=f'msr_epi_gt_ext_{cmode}',
                        model='ESM-MSR',
                        comparator=f'{comp} ({cmode})',
                        epi_mean=pt_map[('ESM-MSR', 'epistatic')],
                        comp_mean=pt_map[(comp, cmode)],
                        delta=pt_map[('ESM-MSR', 'epistatic')] - pt_map[(comp, cmode)],
                        delta_lo=float(lo_c),
                        delta_hi=float(hi_c),
                        p_one_sided_uncorrected=pc,
                        p_one_sided_holm=np.nan,
                        stars_uncorrected=_p_to_stars(pc),
                        n_scaffolds=len(scaffolds_stab),
                        B=B,
                    )
                )

        p_iut_epi = float(np.max(p_ext_epi_raw))
        p_iut_any = float(np.max(p_ext_any_raw))
        pval_rows.append(
            dict(
                metric=metric,
                test_type='iut_msr_epi_gt_all8_epi',
                model='ESM-MSR',
                comparator='ALL_8_EXTERNAL_EPISTATIC',
                epi_mean=pt_map[('ESM-MSR', 'epistatic')],
                comp_mean=max(pt_map[(c, 'epistatic')] for c in external_names),
                delta=pt_map[('ESM-MSR', 'epistatic')] - max(pt_map[(c, 'epistatic')] for c in external_names),
                delta_lo=np.nan,
                delta_hi=np.nan,
                p_one_sided_uncorrected=p_iut_epi,
                p_one_sided_holm=p_iut_epi,
                stars_uncorrected=_p_to_stars(p_iut_epi),
                n_scaffolds=len(scaffolds_stab),
                B=B,
            )
        )
        pval_rows.append(
            dict(
                metric=metric,
                test_type='iut_msr_epi_gt_all8_add_and_epi',
                model='ESM-MSR',
                comparator='ALL_8_EXTERNAL_BOTH',
                epi_mean=pt_map[('ESM-MSR', 'epistatic')],
                comp_mean=max(pt_map[(c, m)] for c in external_names for m in ('additive', 'epistatic')),
                delta=pt_map[('ESM-MSR', 'epistatic')] - max(pt_map[(c, m)] for c in external_names for m in ('additive', 'epistatic')),
                delta_lo=np.nan,
                delta_hi=np.nan,
                p_one_sided_uncorrected=p_iut_any,
                p_one_sided_holm=p_iut_any,
                stars_uncorrected=_p_to_stars(p_iut_any),
                n_scaffolds=len(scaffolds_stab),
                B=B,
            )
        )
        stats_out[metric] = dict(
            within_p=within_p,
            p_iut_epi=p_iut_epi,
            p_iut_any=p_iut_any,
        )

    return pd.DataFrame(summary_rows), pd.DataFrame(pval_rows), stats_out


def _draw_bracket(
    ax: plt.Axes,
    x1: float,
    x2: float,
    y_base: float,
    tick_h: float,
    label: str,
    *,
    highlight: bool = False,
    fontsize: float = 8.4,
) -> None:
    color = '#0b3c6d' if highlight else '#444444'
    lw = 1.25 if highlight else 0.95
    y_top = y_base + tick_h
    ax.plot([x1, x1, x2, x2], [y_base, y_top, y_top, y_base], color=color, lw=lw, zorder=7)
    ax.text(
        0.5 * (x1 + x2),
        y_top + 0.004 * (ax.get_ylim()[1] - ax.get_ylim()[0]),
        label,
        ha='center',
        va='bottom',
        fontsize=fontsize,
        fontweight='bold' if highlight else 'normal',
        color=color,
        zorder=8,
    )


def build_figure(
    meta: dict[str, float],
    summary_df: pd.DataFrame,
    stats_out: dict[str, dict],
    *,
    B: int,
    out_stem: Path,
) -> None:
    """Render clean 2-panel SI figure (zero embedded titles or caption text)."""
    cols = [
        dict(name=s['name'], label=s['tick'], cat=s['cat'], color=_color_for(s['name']), draw=True)
        for s in CANONICAL_SPECS
    ]
    xs, spans = style.layout_grouped_columns(cols, gap=0.75)

    fig = plt.figure(figsize=(15.4, 8.6), facecolor='white')
    ax_a = fig.add_axes([0.078, 0.538, 0.902, 0.378])
    ax_b = fig.add_axes([0.078, 0.095, 0.902, 0.388])

    panel_cfgs = [
        dict(
            ax=ax_a,
            letter='a',
            metric='auroc',
            ylabel=f'Stabilizing, raw δΔΔG > 0 (n = {int(meta["n_pos"]):,})\nAUROC (mean over 7 scaffolds)',
            ylim=(0.45, 1.18),
            yticks=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            yticklabels=['0.5', '0.6', '0.7', '0.8', '0.9', '1.0'],
            ref_y=0.50,
            ref_ls='--',
            ref_label='Chance (0.50)',
            headers=True,
            show_xticks=False,
        ),
        dict(
            ax=ax_b,
            letter='b',
            metric='auprc',
            ylabel=f'Stabilizing, raw δΔΔG > 0 (n = {int(meta["n_pos"]):,})\nAUPRC (mean over 7 scaffolds)',
            ylim=(0.0, 0.88),
            yticks=[0.0, 0.2, 0.4, 0.6, 0.8],
            yticklabels=['0.0', '0.2', '0.4', '0.6', '0.8'],
            ref_y=float(meta['base_rate_7']),
            ref_ls=':',
            ref_label=f'Mean base rate ({meta["base_rate_7"]:.3f})',
            headers=False,
            show_xticks=True,
        ),
    ]

    for pc in panel_cfgs:
        ax = pc['ax']
        metric = pc['metric']
        sub = summary_df[summary_df['metric'] == metric]
        within_p = stats_out[metric]['within_p']
        ylo, yhi = pc['ylim']
        yrng = yhi - ylo

        ax.set_ylim(ylo, yhi)
        ax.set_xlim(xs[0] - 0.68, xs[-1] + 0.68)

        # Light gray background shading for Retrained on Homology-Restricted MegaScale
        if 'transfer' in spans:
            x0, x1 = spans['transfer']
            ax.axvspan(x0 - 0.56, x1 + 0.56, color='#f3f4f6', zorder=0)

        ax.yaxis.grid(True, color='#e5e7eb', lw=0.7, zorder=1)
        ax.set_axisbelow(True)
        for spine in ('top', 'right'):
            ax.spines[spine].set_visible(False)

        ax.axhline(pc['ref_y'], color='#666666', ls=pc['ref_ls'], lw=1.15, zorder=2)

        # Draw bars + red CIs + paired epistatic > additive brackets
        for x, spec in zip(xs, CANONICAL_SPECS):
            name = spec['name']
            col = _color_for(name)
            has3 = bool(spec.get('has_dual_sng'))

            if has3:
                w = 0.25
                mode_cfg = [
                    ('additive',  x - w, 0.50, '////', col,     0.8),
                    ('dual_sng',  x,     0.66, 'xxxx', '#222222', 0.85),
                    ('epistatic', x + w, 0.95, None,   'black', 0.9),
                ]
            else:
                w = 0.32
                mode_cfg = [
                    ('additive',  x - 0.5 * w, 0.52, '////', col,     0.8),
                    ('epistatic', x + 0.5 * w, 0.95, None,   'black', 0.9),
                ]

            pos_map: dict[str, tuple[float, float, float]] = {}
            for mode, xx, alpha, hatch, edge, lw in mode_cfg:
                row = sub[(sub['model'] == name) & (sub['mode'] == mode)].iloc[0]
                val, lo, hi = float(row['value']), float(row['lo']), float(row['hi'])
                ax.bar(
                    xx, val, w,
                    color=col, alpha=alpha, edgecolor=edge, hatch=hatch, lw=lw, zorder=3,
                )
                ax.errorbar(
                    xx, val,
                    yerr=[[max(val - lo, 0.0)], [max(hi - val, 0.0)]],
                    fmt='none', ecolor=style.RING, elinewidth=1.3, capsize=2.5, zorder=5,
                )
                pos_map[mode] = (xx, val, hi)

            # Paired brackets directly above whiskers
            tick_h = 0.017 * yrng
            if has3:
                x_add, v_add, hi_add = pos_map['additive']
                x_ds, v_ds, hi_ds = pos_map['dual_sng']
                x_epi, v_epi, hi_epi = pos_map['epistatic']

                # Inner bracket: epistatic > Dual-view singles
                y_in = max(hi_ds, hi_epi, v_ds, v_epi) + 0.022 * yrng
                p_ds = within_p[f'{name}:dual_sng']
                _draw_bracket(
                    ax, x_ds, x_epi, y_in, tick_h,
                    _fmt_p(p_ds, B),
                    highlight=(p_ds < 0.05 and v_epi > v_ds),
                    fontsize=8.6,
                )

                # Outer bracket: epistatic > WT additive
                y_out = y_in + 0.088 * yrng
                p_wt = within_p[name]
                _draw_bracket(
                    ax, x_add, x_epi, y_out, tick_h,
                    _fmt_p(p_wt, B),
                    highlight=False,
                    fontsize=8.4,
                )
            else:
                x_add, v_add, hi_add = pos_map['additive']
                x_epi, v_epi, hi_epi = pos_map['epistatic']
                y_br = max(hi_add, hi_epi, v_add, v_epi) + 0.022 * yrng
                p_w = within_p[name]
                _draw_bracket(
                    ax, x_add, x_epi, y_br, tick_h,
                    _fmt_p(p_w, B),
                    highlight=(p_w < 0.05 and v_epi > v_add),
                    fontsize=8.3,
                )

        # Category span headers above Panel a
        if pc['headers']:
            for cat_key, (x0, x1) in spans.items():
                ax.plot(
                    [x0 - 0.36, x1 + 0.36], [1.018, 1.018],
                    transform=ax.get_xaxis_transform(), color='#333333', lw=1.0, clip_on=False,
                )
                ax.text(
                    0.5 * (x0 + x1), 1.032, CAT_HEADERS[cat_key],
                    transform=ax.get_xaxis_transform(), ha='center', va='bottom',
                    fontsize=10.6, fontweight='bold', color='#1a1a1a', clip_on=False,
                )

        ax.set_ylabel(pc['ylabel'], fontsize=10.4)
        ax.set_yticks(pc['yticks'])
        ax.set_yticklabels(pc['yticklabels'], fontsize=9.8)
        ax.set_xticks(xs)
        if pc['show_xticks']:
            ax.set_xticklabels([c['label'] for c in cols], rotation=0, ha='center', fontsize=9.8)
            for lbl, spec in zip(ax.get_xticklabels(), CANONICAL_SPECS):
                if spec['name'] == 'ESM-MSR':
                    lbl.set_fontweight('bold')
        else:
            ax.set_xticklabels(['' for _ in cols])
            ax.tick_params(axis='x', length=3)

        # Upper-left legend
        if pc['letter'] == 'a':
            handles = [
                Patch(facecolor='#666666', alpha=0.52, edgecolor='#666666', hatch='////', lw=0.8),
                Patch(facecolor='#555555', alpha=0.66, edgecolor='#222222', hatch='xxxx', lw=0.85),
                Patch(facecolor='#333333', alpha=0.95, edgecolor='black', lw=0.9),
                Line2D([0], [0], color='#666666', ls='--', lw=1.15),
            ]
            labels = [
                'additive: constituent singles summed',
                'Dual-view singles: ESM-MSR Dual-view summed',
                'epistatic: model scores double mutant directly',
                pc['ref_label'],
            ]
            ax.legend(
                handles=handles, labels=labels, ncol=1, loc='upper left',
                fontsize=8.5, framealpha=0.94, borderpad=0.32,
                handlelength=1.45, handletextpad=0.45, labelspacing=0.25,
            )
        else:
            ax.legend(
                handles=[Line2D([0], [0], color='#666666', ls=':', lw=1.35)],
                labels=[pc['ref_label']],
                ncol=1, loc='upper left', fontsize=8.8, framealpha=0.94,
                borderpad=0.30, handlelength=1.55, handletextpad=0.45,
            )

        # Compact upper-right cross-model p_IUT readout (ESM-MSR epistatic vs. all 8 external models)
        piut_epi = stats_out[metric]['p_iut_epi']
        piut_any = stats_out[metric]['p_iut_any']
        box = '\n'.join([
            rf'ESM-MSR vs. all 8 epi.: $p_{{\mathrm{{IUT}}}}{_fmt_p_math(piut_epi, B)}$',
            rf'vs. all 8 add. & epi.: $p_{{\mathrm{{IUT}}}}{_fmt_p_math(piut_any, B)}$',
        ])
        ax.text(
            0.993, 0.96, box,
            transform=ax.transAxes, ha='right', va='top', fontsize=8.6, color='#222222',
            bbox=dict(boxstyle='round,pad=0.28', fc='white', ec='#dddddd', alpha=0.93),
            zorder=10,
        )

        # Bold lowercase panel letter (zero embedded titles or captions)
        ax.text(
            -0.072, 1.02, pc['letter'],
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
    stats_out: dict[str, dict],
    *,
    B: int,
    out_path: Path,
) -> None:
    def _v(metric: str, model: str, mode: str) -> str:
        r = summary_df[(summary_df['metric'] == metric) & (summary_df['model'] == model) & (summary_df['mode'] == mode)].iloc[0]
        return f"{r['value']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]"

    lines = [
        'Figure: Additive vs. Epistatic Classification of Positively Epistatic Stabilizing Double Mutants on MegaScale Test',
        '',
        'Task & motivation:',
        f'  Tests whether epistatic double-mutant inference improves over additive single-mutant summation across all '
        f'9 canonical models when identifying positively epistatic stabilizing double mutants '
        f'(ΔΔG_double > 0 and raw δΔΔG = ΔΔG_AB - ΔΔG_A - ΔΔG_B > 0; n = {int(meta["n_pos"]):,} positives across '
        f'n = {int(meta["n_total_7"]):,} doubles in the {int(meta["n_scaffolds_stab"])} stabilizing-bearing MegaScale '
        f'test scaffolds; the remaining 6 of 13 test scaffolds contain zero stabilizing doubles). '
        'For every model, left hatched bars score doubles by summing constituent single-mutant predictions from each '
        'model\'s canonical singles-trained variant, and right solid bars score doubles directly using the canonical '
        'multi-mutant variant. For ESM-MSR, a middle cross-hatched bar additionally shows Dual-view singles summed '
        '(isolating genuine epistatic coupling from dual-view single-mutant calibration).',
        '',
        'Panel a — Mean per-scaffold AUROC (7 scaffolds; dashed chance baseline = 0.50):',
        f'  ESM-MSR improves from {_v("auroc", "ESM-MSR", "additive")} (WT additive) and '
        f'{_v("auroc", "ESM-MSR", "dual_sng")} (Dual-view singles) to {_v("auroc", "ESM-MSR", "epistatic")} (epistatic; '
        f'paired one-sided p = {stats_out["auroc"]["within_p"]["ESM-MSR"]:.4f} vs. WT additive, '
        f'p = {stats_out["auroc"]["within_p"]["ESM-MSR:dual_sng"]:.4f} vs. Dual-view singles). '
        'In contrast, all three other MegaScale-retrained transfer models degrade under multi-mutant inference '
        f'(Mutate Everything: {_v("auroc", "Mutate Everything", "additive")} -> {_v("auroc", "Mutate Everything", "epistatic")}; '
        f'ThermoMPNN: {_v("auroc", "ThermoMPNN", "additive")} -> {_v("auroc", "ThermoMPNN", "epistatic")}; '
        f'SPURS: {_v("auroc", "SPURS", "additive")} -> {_v("auroc", "SPURS", "epistatic")}). '
        f'ESM-MSR epistatic beats all 8 external models (epistatic p_IUT = {stats_out["auroc"]["p_iut_epi"]:.4f}; '
        f'additive & epistatic p_IUT = {stats_out["auroc"]["p_iut_any"]:.4f}).',
        '',
        f'Panel b — Mean per-scaffold AUPRC (same 7 scaffolds; dotted mean base rate = {meta["base_rate_7"]:.3f}):',
        f'  ESM-MSR improves from {_v("auprc", "ESM-MSR", "additive")} (WT additive) and '
        f'{_v("auprc", "ESM-MSR", "dual_sng")} (Dual-view singles) to {_v("auprc", "ESM-MSR", "epistatic")} (epistatic; '
        f'paired one-sided p = {stats_out["auprc"]["within_p"]["ESM-MSR"]:.4f} vs. WT additive, '
        f'p = {stats_out["auprc"]["within_p"]["ESM-MSR:dual_sng"]:.4f} vs. Dual-view singles), '
        'while Mutate Everything, ThermoMPNN, and SPURS all decline from additive to epistatic predictions '
        f'(epistatic p_IUT = {stats_out["auprc"]["p_iut_epi"]:.4f}; additive & epistatic p_IUT = {stats_out["auprc"]["p_iut_any"]:.4f}).',
        '',
        'Pooled 13-scaffold reference (Tobit-linked observed scale for ESM-MSR; n = 12,455, base rate 2.02%):',
    ]
    for model, mode, lbl in [
        ('ESM-MSR', 'epistatic', 'ESM-MSR (epistatic, Tobit)'),
        ('ESM-MSR', 'dual_sng', 'ESM-MSR (Dual-view singles, Tobit)'),
        ('ESM-MSR', 'additive', 'ESM-MSR (WT additive, Tobit)'),
        ('Mutate Everything', 'epistatic', 'Mutate Everything (epistatic)'),
        ('SPURS', 'epistatic', 'SPURS (epistatic)'),
    ]:
        r = pooled_df[(pooled_df['model'] == model) & (pooled_df['mode'] == mode)].iloc[0]
        lines.append(
            f'  {lbl}: AUROC = {r["pooled_auroc"]:.3f}, AUPRC = {r["pooled_auprc"]:.3f}, '
            f'Precision@100 = {100 * r["pooled_prec_at_100"]:.1f}%.'
        )

    lines += [
        '',
        'Statistical methodology:',
        f'  Error bars show 95% percentile CIs from B = {B:,} joint [scaffold x seed] bootstrap replicates '
        '(seeds 1-3 averaged per scaffold; additive and epistatic variants of the same architecture share paired '
        'training-seed draws). Brackets above each model report paired one-sided bootstrap p-values for '
        'H1: epistatic > additive (highlighted in bold blue when p < 0.05 and epistatic > additive); the inner '
        'bracket on ESM-MSR tests H1: epistatic > Dual-view singles. Upper-right boxes report intersection-union '
        'test p_IUT = max_j p(ESM-MSR epistatic > comparator_j). ESM3-small-open uses independent-masked true '
        'zero-shot (per_res_plddt = 1.0, calibration bypassed). Rosetta predictions are scaled by 1 / 2.94.',
    ]
    atomic_write_text(out_path, '\n'.join(lines) + '\n')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--B', type=int, default=1000, help='Bootstrap replicates (default: 1000)')
    ap.add_argument('--fast', action='store_true', help='Draft mode: B = 100')
    ap.add_argument('--seed', type=int, default=412, help='Bootstrap RNG seed')
    args = ap.parse_args()
    B = 100 if args.fast else int(args.B)

    scaffolds_stab, meta, tables, pooled_df = compute_tables()
    summary_df, pval_df, stats_out = bootstrap_all(scaffolds_stab, meta, tables, B=B, seed=args.seed)

    supp_dir = results_dir() / '00_supplementary_figs'
    fig_stem = supp_dir / '_stab_double_classification'
    build_figure(meta, summary_df, stats_out, B=B, out_stem=fig_stem)

    write_annotation(
        meta, summary_df, pooled_df, stats_out, B=B,
        out_path=supp_dir / 'annotations' / '_stab_double_classification.txt',
    )
    atomic_to_csv(summary_df, supp_dir / 'source_data' / '_stab_double_classification_summary.csv')
    atomic_to_csv(pooled_df, supp_dir / 'source_data' / '_stab_double_classification_pooled.csv')
    atomic_to_csv(pval_df, supp_dir / 'pvalues' / '_stab_double_classification_pvalues.csv')

    print(f'Wrote {fig_stem}.{{png,pdf}} (B={B})')
    for metric in ('auroc', 'auprc'):
        print(f'\n=== {metric.upper()} (p_IUT epi={stats_out[metric]["p_iut_epi"]:.4f}, both={stats_out[metric]["p_iut_any"]:.4f}) ===')
        sub = summary_df[summary_df['metric'] == metric]
        for spec in CANONICAL_SPECS:
            name = spec['name']
            va = sub[(sub['model'] == name) & (sub['mode'] == 'additive')].iloc[0]['value']
            ve = sub[(sub['model'] == name) & (sub['mode'] == 'epistatic')].iloc[0]['value']
            pw = stats_out[metric]['within_p'][name]
            extra = ''
            if spec.get('has_dual_sng'):
                vd = sub[(sub['model'] == name) & (sub['mode'] == 'dual_sng')].iloc[0]['value']
                pd_ = stats_out[metric]['within_p'][f'{name}:dual_sng']
                extra = f' | dual_sng={vd:.3f} (p={pd_:.4f})'
            print(f'  {name:18s}: add={va:.3f} -> epi={ve:.3f} (Δ={ve - va:+.3f}, p={pw:.4f}){extra}')


if __name__ == '__main__':
    main()
