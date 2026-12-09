#!/usr/bin/env python3
"""Build two standalone figures analyzing positive (r > 0) vs. negative (r < 0)
saturation-subtracted epistasis (floor-corrected residual r = δΔΔG - E[δΔΔG | ΔG_add]):

  1. Primary SI figure (`00_supplementary_figs/_epi_pos_neg.{png,pdf}`):
     Figure 1b-style comparative grouped bar plot across all 9 canonical models
     (left hatched bar = positive r > 0; right solid bar = negative r < 0; no overall bars),
     with 95% joint [scaffold x seed] bootstrap CIs (B = 10,000) and per-bar asterisks
     denoting one-sided bootstrap p-values for H1: mean Spearman's ρ > 0 (Holm-adjusted
     within each half; both raw and Holm-adjusted p-values saved in CSV).

  2. Detailed per-scaffold breakdown (`01_megascale/epistasis/_epi_pos_neg_by_scaffold.{png,pdf}`):
     Three aligned 13-scaffold × 9-model annotated heatmaps (Overall r, Positive r > 0,
     Negative r < 0) with bold boxed #1 scaffold winners, mean rank, and win counts.

Usage:
    PYTHONPATH=src:analysis:. python analysis/scripts/build_epi_pos_neg_scaffold_figure.py --B 10000
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT / 'src'), str(_REPO_ROOT / 'analysis'), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from esm_msr import epi_metrics as E
from msr_analysis import models as M
from msr_analysis import style
from msr_analysis.boot import ci
from msr_analysis.data import load_frame
from msr_analysis.paths import atomic_to_csv, atomic_write_text, results_dir
from msr_analysis.stats import boot_domain_seeds, boot_pvalue, holm, make_domain_seed_draws
from pipelines import p06_epistasis_hierarchy as p06


# Canonical 9-model Figure 1b roster & deployed (double, single) prediction keys on tsuboyama_capped_test
MODEL_SPECS: list[dict] = [
    dict(name='ProSST',            tick='ProSST',             cat='zeroshot',   double='prosst:comb',    single='prosst'),
    dict(name='ProteinMPNN',       tick='Protein-\nMPNN',     cat='zeroshot',   double='pmpnn',          single='pmpnn+'),
    dict(name='ESM3-small-open',   tick='ESM3-\nsmall-open',  cat='zeroshot',   double='msrrel@0:comb',  single='msrrel@0:wt'),
    dict(name='ESM-MSR',           tick='ESM-MSR',            cat='transfer',   double='msrp0:comb',     single='msrp0:wt'),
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


def _safe_rho(x: np.ndarray, y: np.ndarray, min_n: int = 3) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if int(ok.sum()) < min_n:
        return float('nan')
    xv, yv = x[ok], y[ok]
    if np.nanstd(xv) < 1e-12 or np.nanstd(yv) < 1e-12:
        return float('nan')
    return float(spearmanr(xv, yv).statistic)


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


def _fmt_piut(p: float, B: int) -> str:
    if not np.isfinite(p):
        return ''
    floor = 1.0 / (B + 1.0)
    if p <= floor * 1.5 and B >= 10000:
        return '<10^{-4}'
    if p <= floor * 1.5 and B >= 1000:
        return '<10^{-3}'
    if p < 0.001:
        return f'={p:.4f}'
    if p < 0.01:
        return f'={p:.4f}'
    return f'={p:.3f}'


def _fmt_cell(v: float) -> str:
    if not np.isfinite(v):
        return '—'
    s = f'{abs(v):.2f}'
    if s.startswith('0.'):
        s = s[1:]
    if v < -0.0049:
        return f'−{s}'
    if v > 0.0049:
        return f'+{s}'
    return '.00'


def compute_scaffold_tables() -> tuple[
    list[str],
    pd.DataFrame,
    dict[str, dict[str, pd.DataFrame]],
    dict[str, dict[str, pd.DataFrame]],
]:
    """Compute per-scaffold, per-seed Spearman's rho for overall / positive / negative
    saturation-subtracted epistasis residuals (global r > 0 vs. r < 0, plus scaffold-centered
    r_c > 0 vs. r_c < 0 sensitivity check).
    """
    fr = load_frame('tsuboyama_capped_test')
    epi_sp = p06._prep_epi_spine(fr.spine)

    ref_tb = p06._make_epi_table_fast(
        epi_sp,
        fr.preds['msrp0:wt'][0],
        fr.preds['msrp0:comb'][0],
        heads=('epi', 'add'),
    )
    rm_ref, _ = E.beyond_global(ref_tb, 'epi')

    # Reconstruct exact string scaffold names matching E.Table.lib row-for-row
    _, base = epi_sp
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
    lib_id_map: dict[tuple, int] = {}
    lib_names_list: list[str] = []
    lib_ids_check: list[int] = []
    for i, k in enumerate(keys):
        if st[i] not in E.DOUBLE_SUBSETS or k is None or len(k) != 2:
            continue
        if not (np.isfinite(dddg_arr[i]) and np.isfinite(gt[i]) and np.isfinite(c_arr[i])):
            continue
        m1, m2 = tuple(k[0]), tuple(k[1])
        if m1[:-1] > m2[:-1]:
            m1, m2 = m2, m1
        if single_idx.get(m1) is None or single_idx.get(m2) is None:
            continue
        lib_key = tuple(k[0][:-2])
        lid = lib_id_map.setdefault(lib_key, len(lib_id_map))
        lib_ids_check.append(lid)
        raw_name = str(lib_key[0])
        lib_names_list.append(raw_name[:-4] if raw_name.endswith('.pdb') else raw_name)

    assert len(lib_ids_check) == ref_tb.n and np.array_equal(np.asarray(lib_ids_check, int), ref_tb.lib), (
        'Scaffold name alignment mismatch with E.Table.lib'
    )
    libs = np.asarray(lib_names_list, dtype=str)
    scaffolds = sorted(np.unique(libs).tolist())

    rm_centered = np.full_like(rm_ref, np.nan)
    scaf_meta_rows = []
    for lib in scaffolds:
        m = (libs == lib) & np.isfinite(rm_ref)
        rm_centered[m] = rm_ref[m] - float(np.mean(rm_ref[m]))
        scaf_meta_rows.append(
            dict(
                scaffold=lib,
                n_total=int(m.sum()),
                n_pos=int((m & (rm_ref > 0)).sum()),
                n_neg=int((m & (rm_ref < 0)).sum()),
                n_pos_centered=int((m & (rm_centered > 0)).sum()),
                n_neg_centered=int((m & (rm_centered < 0)).sum()),
                mean_r=float(np.mean(rm_ref[m])),
                median_r=float(np.median(rm_ref[m])),
                dG_wt=float(np.nanmedian(ref_tb.c[m])),
            )
        )
    scaf_meta = pd.DataFrame(scaf_meta_rows).set_index('scaffold')

    per_scaf: dict[str, dict[str, pd.DataFrame]] = {s: {} for s in ('overall', 'positive', 'negative')}
    per_scaf_centered: dict[str, dict[str, pd.DataFrame]] = {s: {} for s in ('positive', 'negative')}

    for spec in MODEL_SPECS:
        name = spec['name']
        p_dbl = fr.preds[spec['double']]
        p_sng = fr.preds[spec['single']]
        n_seeds = int(p_dbl.shape[0])

        mat_ov = np.full((len(scaffolds), n_seeds), np.nan, dtype=float)
        mat_pos = np.full((len(scaffolds), n_seeds), np.nan, dtype=float)
        mat_neg = np.full((len(scaffolds), n_seeds), np.nan, dtype=float)
        mat_pos_c = np.full((len(scaffolds), n_seeds), np.nan, dtype=float)
        mat_neg_c = np.full((len(scaffolds), n_seeds), np.nan, dtype=float)

        for si in range(n_seeds):
            tb = p06._make_epi_table_fast(
                epi_sp,
                p_sng[min(si, p_sng.shape[0] - 1)],
                p_dbl[si],
                heads=('epi', 'add'),
            )
            rm, rp = E.beyond_global(tb, 'epi')
            for li, lib in enumerate(scaffolds):
                m_lib = (libs == lib) & np.isfinite(rm) & np.isfinite(rp)
                mat_ov[li, si] = _safe_rho(rp[m_lib], rm[m_lib])
                mat_pos[li, si] = _safe_rho(rp[m_lib & (rm > 0)], rm[m_lib & (rm > 0)])
                mat_neg[li, si] = _safe_rho(rp[m_lib & (rm < 0)], rm[m_lib & (rm < 0)])
                mat_pos_c[li, si] = _safe_rho(rp[m_lib & (rm_centered > 0)], rm[m_lib & (rm_centered > 0)])
                mat_neg_c[li, si] = _safe_rho(rp[m_lib & (rm_centered < 0)], rm[m_lib & (rm_centered < 0)])

        cols_s = [f's{si + 1}' for si in range(n_seeds)]
        per_scaf['overall'][name] = pd.DataFrame(mat_ov, index=scaffolds, columns=cols_s)
        per_scaf['positive'][name] = pd.DataFrame(mat_pos, index=scaffolds, columns=cols_s)
        per_scaf['negative'][name] = pd.DataFrame(mat_neg, index=scaffolds, columns=cols_s)
        per_scaf_centered['positive'][name] = pd.DataFrame(mat_pos_c, index=scaffolds, columns=cols_s)
        per_scaf_centered['negative'][name] = pd.DataFrame(mat_neg_c, index=scaffolds, columns=cols_s)

    return scaffolds, scaf_meta, per_scaf, per_scaf_centered


def bootstrap_summary_and_pvalues(
    scaffolds: list[str],
    scaf_meta: pd.DataFrame,
    per_scaf: dict[str, dict[str, pd.DataFrame]],
    *,
    B: int = 10_000,
    seed: int = 410,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Run B joint [scaffold x seed] bootstrap replicates for:
      1) Per-bar 95% CIs and one-sided tests of H1: mean Spearman's rho > 0
         (recording uncorrected p, within-half Holm-adjusted p across 9 models,
          and global Holm-adjusted p across all 18 pos/neg bars).
      2) Pairwise one-sided tests H1: ESM-MSR > comparator and IUT p-values.
    """
    d_cnt, _ = make_domain_seed_draws(len(scaffolds), B=B, seed=seed, seed_counts=(3,))
    n_map = {
        'overall': int(scaf_meta['n_total'].sum()),
        'positive': int(scaf_meta['n_pos'].sum()),
        'negative': int(scaf_meta['n_neg'].sum()),
    }

    summary_rows = []
    pval_rows = []
    iut_map: dict[str, float] = {}
    gt0_raw_by_sub: dict[str, list[tuple[str, float, float, float, float]]] = {}

    for sub in ('overall', 'positive', 'negative'):
        rep_map: dict[str, np.ndarray] = {}
        pt_map: dict[str, float] = {}
        gt0_raw: list[float] = []
        gt0_meta: list[tuple[str, float, float, float, float]] = []

        for spec in MODEL_SPECS:
            name = spec['name']
            arr = per_scaf[sub][name].reindex(scaffolds).to_numpy(float)
            pt, reps = boot_domain_seeds(arr, B=B, seed=seed, counts=d_cnt, family=name)
            lo, hi = ci(reps)
            p_gt0 = float(boot_pvalue(reps, alternative='greater'))
            pt_map[name] = float(pt)
            rep_map[name] = reps
            gt0_raw.append(p_gt0)
            gt0_meta.append((name, float(pt), float(lo), float(hi), p_gt0))

            summary_rows.append(
                dict(
                    column=name,
                    category=spec['cat'],
                    subset=sub,
                    value=float(pt),
                    lo=float(lo),
                    hi=float(hi),
                    p_gt0_uncorrected=p_gt0,
                    n_scaffolds=len(scaffolds),
                    n_variants=n_map[sub],
                    n_seeds=int(arr.shape[1]),
                    B=B,
                )
            )
        gt0_raw_by_sub[sub] = gt0_meta

        # Within-subset Holm across all 9 models for H1: rho > 0
        p_gt0_holm_9 = holm(np.asarray(gt0_raw, dtype=float))
        for (name, pt, lo, hi, p1), ph9 in zip(gt0_meta, p_gt0_holm_9):
            pval_rows.append(
                dict(
                    subset=sub,
                    test_type='gt_zero',
                    msr_model=name,
                    comparator='ZERO',
                    msr_mean=pt,
                    comparator_mean=0.0,
                    delta_msr_minus_comp=pt,
                    delta_lo=lo,
                    delta_hi=hi,
                    p_one_sided_uncorrected=p1,
                    p_one_sided_holm=float(ph9),
                    stars_uncorrected=_p_to_stars(p1),
                    stars_holm=_p_to_stars(float(ph9)),
                    n_scaffolds=len(scaffolds),
                    B=B,
                )
            )

        # Pairwise one-sided tests: H1: ESM-MSR > comparator
        comps = [spec['name'] for spec in MODEL_SPECS if spec['name'] != 'ESM-MSR']
        p_raw = []
        deltas, d_lo, d_hi = [], [], []
        for comp in comps:
            diff_reps = rep_map['ESM-MSR'] - rep_map[comp]
            p_one = float(boot_pvalue(diff_reps, alternative='greater'))
            lo_d, hi_d = ci(diff_reps)
            p_raw.append(p_one)
            deltas.append(pt_map['ESM-MSR'] - pt_map[comp])
            d_lo.append(float(lo_d))
            d_hi.append(float(hi_d))

        p_adj = holm(np.asarray(p_raw, dtype=float))
        for comp, d_pt, lo_d, hi_d, p1, ph in zip(comps, deltas, d_lo, d_hi, p_raw, p_adj):
            pval_rows.append(
                dict(
                    subset=sub,
                    test_type='pairwise_vs_msr',
                    msr_model='ESM-MSR',
                    comparator=comp,
                    msr_mean=pt_map['ESM-MSR'],
                    comparator_mean=pt_map[comp],
                    delta_msr_minus_comp=d_pt,
                    delta_lo=lo_d,
                    delta_hi=hi_d,
                    p_one_sided_uncorrected=p1,
                    p_one_sided_holm=float(ph),
                    stars_uncorrected=_p_to_stars(p1),
                    stars_holm=_p_to_stars(float(ph)),
                    n_scaffolds=len(scaffolds),
                    B=B,
                )
            )
        p_iut = float(np.max(p_raw))
        iut_map[sub] = p_iut
        pval_rows.append(
            dict(
                subset=sub,
                test_type='iut_beats_all',
                msr_model='ESM-MSR',
                comparator='ALL_8_COMPARATORS',
                msr_mean=pt_map['ESM-MSR'],
                comparator_mean=max(pt_map[c] for c in comps),
                delta_msr_minus_comp=pt_map['ESM-MSR'] - max(pt_map[c] for c in comps),
                delta_lo=np.nan,
                delta_hi=np.nan,
                p_one_sided_uncorrected=p_iut,
                p_one_sided_holm=p_iut,
                stars_uncorrected=_p_to_stars(p_iut),
                stars_holm=_p_to_stars(p_iut),
                n_scaffolds=len(scaffolds),
                B=B,
            )
        )

    summary_df = pd.DataFrame(summary_rows)
    pval_df = pd.DataFrame(pval_rows)

    # Also compute global Holm across all 18 positive+negative bars and attach to summary_df
    m18 = summary_df['subset'].isin(['positive', 'negative'])
    p_holm18 = holm(summary_df.loc[m18, 'p_gt0_uncorrected'].to_numpy(float))
    summary_df['p_gt0_holm_within_half'] = np.nan
    summary_df['p_gt0_holm_all18'] = np.nan
    summary_df.loc[m18, 'p_gt0_holm_all18'] = p_holm18
    for sub in ('overall', 'positive', 'negative'):
        ms = summary_df['subset'] == sub
        summary_df.loc[ms, 'p_gt0_holm_within_half'] = holm(summary_df.loc[ms, 'p_gt0_uncorrected'].to_numpy(float))
    summary_df['stars_gt0_uncorrected'] = summary_df['p_gt0_uncorrected'].map(_p_to_stars)
    summary_df['stars_gt0_holm_within_half'] = summary_df['p_gt0_holm_within_half'].map(_p_to_stars)
    summary_df['stars_gt0_holm_all18'] = summary_df['p_gt0_holm_all18'].map(_p_to_stars)

    return summary_df, pval_df, iut_map


def build_bars_si_figure(
    scaf_meta: pd.DataFrame,
    summary_df: pd.DataFrame,
    iut_map: dict[str, float],
    *,
    B: int,
    out_stem: Path,
) -> None:
    """Render standalone Primary SI Figure: Figure 1b-style positive vs. negative
    saturation-subtracted epistasis bars (no overall bars), with per-bar H1: rho > 0
    one-sided bootstrap asterisks above each individual bar.
    """
    cols_a = [
        dict(
            name=spec['name'],
            label=spec['tick'],
            cat=spec['cat'],
            color=_color_for(spec['name']),
            draw=True,
        )
        for spec in MODEL_SPECS
    ]
    sub_df = summary_df[summary_df['subset'].isin(['positive', 'negative'])].copy()
    n_pos = int(scaf_meta['n_pos'].sum())
    n_neg = int(scaf_meta['n_neg'].sum())

    fig = plt.figure(figsize=(15.4, 5.4), facecolor='white')
    ax = fig.add_axes([0.082, 0.145, 0.900, 0.755])

    xs, _ = style.bar_panel(
        ax,
        cols_a,
        sub_df,
        ('positive', 'negative'),
        (f'positive, r > 0 (n = {n_pos:,})', f'negative, r < 0 (n = {n_neg:,})'),
        "Saturation-subtracted epistasis\nSpearman's ρ (mean over 13 scaffolds)",
        (-0.10, 0.56),
        overall_df=None,
        headers=True,
        annotate=False,
        zero_line=True,
        tick_fs=10.5,
        cats=CAT_HEADERS,
    )
    ax.set_yticks([-0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_yticklabels(['−0.1', '0.0', '0.1', '0.2', '0.3', '0.4', '0.5'], fontsize=10.2)
    ax.yaxis.label.set_fontsize(11.4)

    # Centered horizontal model labels directly under each pair (offsets are -0.16, +0.16 when overall_df=None)
    ax.set_xticks(xs)
    ax.set_xticklabels([c['label'] for c in cols_a], rotation=0, ha='center', fontsize=10.2)
    for lbl, spec in zip(ax.get_xticklabels(), MODEL_SPECS):
        if spec['name'] == 'ESM-MSR':
            lbl.set_fontweight('bold')

    # Category headers typography
    for txt in ax.texts:
        txt.set_fontsize(10.8)

    # Place per-bar H1: rho > 0 asterisks directly above each individual bar's upper CI whisker
    # (bar_panel places subsets at offsets (-0.16, +0.16) when overall_df=None)
    bar_offsets = {'positive': -0.16, 'negative': +0.16}
    for x, spec in zip(xs, MODEL_SPECS):
        name = spec['name']
        for sub_key in ('positive', 'negative'):
            row = sub_df[(sub_df['column'] == name) & (sub_df['subset'] == sub_key)].iloc[0]
            star = str(row['stars_gt0_holm_within_half'])
            hi_y = max(float(row['hi']), float(row['value']), 0.0)
            is_ns = (star == 'ns')
            ax.text(
                x + bar_offsets[sub_key],
                hi_y + 0.015,
                star,
                ha='center',
                va='bottom',
                fontsize=9.6 if not is_ns else 8.8,
                fontweight='semibold' if not is_ns else 'normal',
                color='#1a1a1a' if not is_ns else '#777777',
                zorder=9,
            )

    # Clean legend at upper left
    if ax.get_legend() is not None:
        leg = ax.get_legend()
        ax.legend(
            handles=list(leg.legend_handles),
            labels=[t.get_text() for t in leg.get_texts()],
            ncol=2,
            loc='upper left',
            fontsize=10.0,
            framealpha=0.94,
            borderpad=0.35,
            columnspacing=1.0,
            handlelength=1.45,
            handletextpad=0.45,
        )

    # Compact upper-right p_IUT readout (ESM-MSR > all 8 comparators in positive and negative halves)
    piut_lines = [
        rf'$r > 0\ p_{{\mathrm{{IUT}}}}{_fmt_piut(iut_map["positive"], B)}$',
        rf'$r < 0\ p_{{\mathrm{{IUT}}}}{_fmt_piut(iut_map["negative"], B)}$',
    ]
    ax.text(
        0.992,
        0.96,
        '\n'.join(piut_lines),
        transform=ax.transAxes,
        ha='right',
        va='top',
        fontsize=9.8,
        color='#222222',
        bbox=dict(boxstyle='round,pad=0.30', fc='white', ec='#dddddd', alpha=0.92),
        zorder=10,
    )

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix('.png'), dpi=300, facecolor='white')
    fig.savefig(out_stem.with_suffix('.pdf'), facecolor='white')
    plt.close(fig)


def build_per_scaffold_breakdown_figure(
    scaf_meta: pd.DataFrame,
    per_scaf: dict[str, dict[str, pd.DataFrame]],
    *,
    out_stem: Path,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Render standalone second figure: 3 aligned 13-scaffold × 9-model annotated heatmaps."""
    msr_ov_by_scaf = per_scaf['overall']['ESM-MSR'].mean(axis=1)
    ordered_scaffolds = msr_ov_by_scaf.sort_values(ascending=False).index.tolist()

    n_scaf = len(ordered_scaffolds)
    n_mod = len(MODEL_SPECS)
    model_names = [s['name'] for s in MODEL_SPECS]
    msr_col = model_names.index('ESM-MSR')

    n_tot = int(scaf_meta['n_total'].sum())
    n_pos = int(scaf_meta['n_pos'].sum())
    n_neg = int(scaf_meta['n_neg'].sum())

    fig = plt.figure(figsize=(16.8, 7.6), facecolor='white')

    left_b = 0.145
    panel_w = 0.252
    gap_b = 0.017
    bot_b = 0.165
    ht_b = 0.745

    sub_specs = [
        ('overall',  f'Overall residual r (n = {n_tot:,})'),
        ('positive', f'Positive half, r > 0 (n = {n_pos:,})'),
        ('negative', f'Negative half, r < 0 (n = {n_neg:,})'),
    ]

    norm = TwoSlopeNorm(vmin=-0.42, vcenter=0.0, vmax=0.70)
    cmap = plt.get_cmap('RdBu_r')

    per_scaf_export_rows = []
    rank_stats: dict[str, dict[str, float]] = {}

    last_im = None
    for idx_s, (sub_key, sub_title) in enumerate(sub_specs):
        x0 = left_b + idx_s * (panel_w + gap_b)
        ax = fig.add_axes([x0, bot_b, panel_w, ht_b])

        mat = np.zeros((n_scaf, n_mod), dtype=float)
        ranks = np.zeros((n_scaf, n_mod), dtype=float)
        wins = np.zeros(n_mod, dtype=int)

        for ri, lib in enumerate(ordered_scaffolds):
            row_vals = np.array([float(per_scaf[sub_key][m].loc[lib].mean()) for m in model_names], dtype=float)
            mat[ri, :] = row_vals
            ranks[ri, :] = rankdata(-row_vals, method='average')
            best_val = float(np.nanmax(row_vals))
            for ci_m, v in enumerate(row_vals):
                if np.isfinite(v) and abs(v - best_val) < 1e-12:
                    wins[ci_m] += 1
                per_scaf_export_rows.append(
                    dict(
                        subset=sub_key,
                        scaffold=lib,
                        n_total=int(scaf_meta.loc[lib, 'n_total']),
                        n_pos=int(scaf_meta.loc[lib, 'n_pos']),
                        n_neg=int(scaf_meta.loc[lib, 'n_neg']),
                        mean_r=float(scaf_meta.loc[lib, 'mean_r']),
                        model=model_names[ci_m],
                        spearman_rho=float(v),
                        rank_within_scaffold=float(ranks[ri, ci_m]),
                        is_best_in_scaffold=bool(np.isfinite(v) and abs(v - best_val) < 1e-12),
                    )
                )

        mean_ranks = ranks.mean(axis=0)
        rank_stats[sub_key] = {
            'msr_wins': int(wins[msr_col]),
            'msr_mean_rank': float(mean_ranks[msr_col]),
            'second_best_mean_rank': float(np.min(np.delete(mean_ranks, msr_col))),
        }

        im = ax.imshow(
            mat,
            cmap=cmap,
            norm=norm,
            aspect='auto',
            extent=(-0.5, n_mod - 0.5, n_scaf - 0.5, -0.5),
            interpolation='nearest',
            zorder=1,
        )
        last_im = im

        ax.add_patch(Rectangle((-0.5, n_scaf - 0.5), n_mod, 1.0, fc='#f4f5f7', ec='none', zorder=1))
        ax.add_patch(Rectangle((-0.5, n_scaf + 0.5), n_mod, 1.0, fc='#eceef2', ec='none', zorder=1))

        for r_line in range(n_scaf):
            ax.axhline(r_line + 0.5, color='white', lw=0.6, zorder=2)
        for c_line in range(n_mod - 1):
            is_cat_break = MODEL_SPECS[c_line]['cat'] != MODEL_SPECS[c_line + 1]['cat']
            ax.axvline(
                c_line + 0.5,
                color='#333333' if is_cat_break else 'white',
                lw=1.3 if is_cat_break else 0.6,
                zorder=4 if is_cat_break else 2,
            )

        ax.axhline(n_scaf - 0.5, color='#222222', lw=1.4, zorder=5)
        ax.axhline(n_scaf + 0.5, color='#cccccc', lw=0.7, zorder=3)

        for ri in range(n_scaf):
            row_max = float(np.nanmax(mat[ri, :]))
            for ci_m in range(n_mod):
                v = mat[ri, ci_m]
                is_best = np.isfinite(v) and abs(v - row_max) < 1e-12
                txt_col = 'white' if (v >= 0.48 or v <= -0.28) else '#1a1a1a'
                ax.text(
                    ci_m,
                    ri,
                    _fmt_cell(v),
                    ha='center',
                    va='center',
                    fontsize=7.8,
                    fontweight='bold' if is_best else 'normal',
                    color=txt_col,
                    zorder=6,
                )
                if is_best:
                    ax.add_patch(
                        Rectangle(
                            (ci_m - 0.47, ri - 0.46),
                            0.94,
                            0.92,
                            fc='none',
                            ec='#111111',
                            lw=1.25,
                            zorder=7,
                        )
                    )

        best_rank = float(np.min(mean_ranks))
        best_wins = int(np.max(wins))
        for ci_m in range(n_mod):
            ax.text(
                ci_m,
                n_scaf,
                f'{mean_ranks[ci_m]:.1f}',
                ha='center',
                va='center',
                fontsize=8.1,
                fontweight='bold' if abs(mean_ranks[ci_m] - best_rank) < 1e-9 else 'normal',
                color='#111111' if abs(mean_ranks[ci_m] - best_rank) < 1e-9 else '#333333',
                zorder=6,
            )
            ax.text(
                ci_m,
                n_scaf + 1,
                f'{wins[ci_m]}',
                ha='center',
                va='center',
                fontsize=8.1,
                fontweight='bold' if wins[ci_m] == best_wins else 'normal',
                color='#111111' if wins[ci_m] == best_wins else '#333333',
                zorder=6,
            )

        ax.set_xlim(-0.5, n_mod - 0.5)
        ax.set_ylim(n_scaf + 1.5, -0.5)
        ax.set_title(sub_title, fontsize=10.8, fontweight='bold', pad=8, color='#222222')

        ax.set_xticks(range(n_mod))
        ax.set_xticklabels(
            model_names,
            rotation=40,
            ha='right',
            rotation_mode='anchor',
            fontsize=8.8,
        )
        for lbl, m in zip(ax.get_xticklabels(), model_names):
            if m == 'ESM-MSR':
                lbl.set_fontweight('bold')

        ax.set_yticks(list(range(n_scaf + 2)))
        if idx_s == 0:
            y_labels = [
                f'{lib}  (+{int(scaf_meta.loc[lib, "n_pos"])}/−{int(scaf_meta.loc[lib, "n_neg"])})'
                for lib in ordered_scaffolds
            ] + ['Mean rank (1 = best)', '#1 scaffold wins (of 13)']
            ax.set_yticklabels(y_labels, fontsize=8.9)
            for yi, lbl in enumerate(ax.get_yticklabels()):
                if yi >= n_scaf:
                    lbl.set_fontweight('bold')
                    lbl.set_color('#222222')
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis='y', length=0)

        for sp_name in ('top', 'right', 'bottom', 'left'):
            ax.spines[sp_name].set_color('#444444')
            ax.spines[sp_name].set_linewidth(0.8)

    cb_frac_bot = bot_b + ht_b * (2.0 / (n_scaf + 2.0))
    cb_frac_ht = ht_b * (n_scaf / (n_scaf + 2.0))
    cax = fig.add_axes([left_b + 3 * panel_w + 2 * gap_b + 0.012, cb_frac_bot, 0.013, cb_frac_ht])
    cb = fig.colorbar(last_im, cax=cax)
    cb.set_label("Per-scaffold Spearman's ρ", fontsize=10.0, labelpad=6)
    cb.set_ticks([-0.4, -0.2, 0.0, 0.2, 0.4, 0.6])
    cb.set_ticklabels(['−0.4', '−0.2', '0.0', '+0.2', '+0.4', '+0.6'], fontsize=9.0)

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix('.png'), dpi=300, facecolor='white')
    fig.savefig(out_stem.with_suffix('.pdf'), facecolor='white')
    plt.close(fig)

    return pd.DataFrame(per_scaf_export_rows), rank_stats


def write_si_bars_annotation(
    out_txt: Path,
    scaf_meta: pd.DataFrame,
    summary_df: pd.DataFrame,
    iut_map: dict[str, float],
    per_scaf_centered: dict[str, dict[str, pd.DataFrame]],
    *,
    B: int,
) -> None:
    """Write companion plain-text annotation for the primary SI bar figure `_epi_pos_neg`."""
    n_tot = int(scaf_meta['n_total'].sum())
    n_pos = int(scaf_meta['n_pos'].sum())
    n_neg = int(scaf_meta['n_neg'].sum())

    lines = [
        'Supplementary Figure: Positive vs. negative saturation-subtracted epistasis across MegaScale test scaffolds',
        f'File stem: _epi_pos_neg.{{png,pdf}} (B = {B:,} joint [scaffold x seed] bootstrap replicates)',
        '',
        'Description:',
        f'  Evaluates all 9 canonical models on the {n_tot:,} double mutants in tsuboyama_capped_test that have both',
        '  constituent single mutants measured (13 test scaffolds; every scaffold has >= 36 variants in each half).',
        '  Saturation-subtracted epistasis residuals follow the Main Figure 2 floor-corrected definition',
        "  (esm_msr.epi_metrics.beyond_global): r = δΔΔG − E[δΔΔG | ΔG_add] for measured epistasis and",
        "  r' = δΔΔG' − E[δΔΔG' | ΔG'_add] for each model's predicted epistasis, using 25-quantile-bin smoothers",
        '  on additive stability expectations (no Tobit linking).',
        f'  Bars show 3-seed mean per-scaffold Spearman\'s ρ split into positive (r > 0, hatched left bar, n = {n_pos:,})',
        f'  and negative (r < 0, solid right bar, n = {n_neg:,}) halves with 95% joint [scaffold x seed] bootstrap CIs.',
        '  Asterisks above each individual bar test the one-sided null hypothesis that the model\'s mean per-scaffold',
        '  Spearman\'s ρ is <= 0 (H1: ρ > 0), Holm-adjusted across the 9 models within each half',
        '  (**** p < 1e-4, *** p < 1e-3, ** p < 0.01, * p < 0.05, ns = not significant).',
        '  Top-right inset reports intersection-union test (IUT) p-values (max uncorrected one-sided p across all 8',
        f'  comparators for ESM-MSR > comparator): positive r > 0 p_IUT = {iut_map["positive"]:.4f},',
        f'  negative r < 0 p_IUT = {iut_map["negative"]:.4f}.',
        '',
        'Per-model summary (mean over 13 scaffolds [95% CI]; H1: rho > 0 p_raw / p_Holm9 / stars):',
    ]
    for spec in MODEL_SPECS:
        m = spec['name']
        po = summary_df[(summary_df['column'] == m) & (summary_df['subset'] == 'positive')].iloc[0]
        ne = summary_df[(summary_df['column'] == m) & (summary_df['subset'] == 'negative')].iloc[0]
        c_pos = float(per_scaf_centered['positive'][m].mean(axis=1).mean())
        c_neg = float(per_scaf_centered['negative'][m].mean(axis=1).mean())
        lines.append(
            f"  {m:18s} | pos(r>0): {po['value']:+.3f} [{po['lo']:+.3f},{po['hi']:+.3f}] "
            f"(p={po['p_gt0_uncorrected']:.4f}, Holm={po['p_gt0_holm_within_half']:.4f}, {po['stars_gt0_holm_within_half']})"
            f" | neg(r<0): {ne['value']:+.3f} [{ne['lo']:+.3f},{ne['hi']:+.3f}] "
            f"(p={ne['p_gt0_uncorrected']:.4f}, Holm={ne['p_gt0_holm_within_half']:.4f}, {ne['stars_gt0_holm_within_half']})"
            f" | centered rc>0/rc<0: {c_pos:+.3f}/{c_neg:+.3f}"
        )

    lines.extend([
        '',
        'Methodological note on scaffold-level offset & sensitivity check:',
        '  Splitting at r = 0 uses the global saturation-subtracted residual matching Main Figure 2 (epi_beyond_rho).',
        '  One scaffold (2KVS; dG_wt = 4.51 kcal/mol) carries a strong positive scaffold-level residual offset',
        f"  (mean r = {scaf_meta.loc['2KVS', 'mean_r']:+.3f}), leaving n = {int(scaf_meta.loc['2KVS', 'n_neg'])} negative-tail",
        '  variants (r < 0) where multiple top models correlate negatively. Splitting instead by scaffold-centered',
        '  residuals (r_c = r − mean_scaffold(r) > 0 vs. < 0) yields the same ranking and preserves ESM-MSR\'s lead',
        '  in both halves (reported per model above). Full per-scaffold breakdown is saved separately under',
        '  analysis/results/01_megascale/epistasis/_epi_pos_neg_by_scaffold.{png,pdf}.',
    ])
    atomic_write_text(out_txt, '\n'.join(lines) + '\n')


def write_breakdown_annotation(
    out_txt: Path,
    scaf_meta: pd.DataFrame,
    rank_stats: dict[str, dict[str, float]],
) -> None:
    """Write companion plain-text annotation for the standalone per-scaffold heatmap figure."""
    lines = [
        'Epistasis Diagnostic Figure: Per-scaffold saturation-subtracted epistasis ranking across all 13 MegaScale test scaffolds',
        'File stem: 01_megascale/epistasis/_epi_pos_neg_by_scaffold.{png,pdf}',
        '',
        'Description:',
        '  Three aligned 13-scaffold x 9-model annotated heatmaps showing exact 3-seed mean per-scaffold Spearman\'s ρ',
        '  for overall (left), positive r > 0 (middle), and negative r < 0 (right) saturation-subtracted epistasis.',
        '  Scaffolds are ordered by ESM-MSR overall Spearman\'s ρ descending; y-axis labels report each scaffold\'s',
        '  (+positive / −negative) variant counts. Bold boxed cells mark the #1 ranked model within each scaffold.',
        '  Bottom summary rows report each model\'s mean within-scaffold rank (1 = best, 9 = worst) and #1 win count',
        '  out of 13 scaffolds:',
        f"    - Overall (all r):  ESM-MSR wins {rank_stats['overall']['msr_wins']}/13 scaffolds "
        f"(mean rank {rank_stats['overall']['msr_mean_rank']:.2f} vs. next best {rank_stats['overall']['second_best_mean_rank']:.2f})",
        f"    - Positive (r > 0): ESM-MSR wins {rank_stats['positive']['msr_wins']}/13 scaffolds "
        f"(mean rank {rank_stats['positive']['msr_mean_rank']:.2f} vs. next best {rank_stats['positive']['second_best_mean_rank']:.2f})",
        f"    - Negative (r < 0): ESM-MSR wins {rank_stats['negative']['msr_wins']}/13 scaffolds "
        f"(mean rank {rank_stats['negative']['msr_mean_rank']:.2f} vs. next best {rank_stats['negative']['second_best_mean_rank']:.2f})",
    ]
    atomic_write_text(out_txt, '\n'.join(lines) + '\n')


def main() -> None:
    ap = argparse.ArgumentParser(description='Build positive vs. negative saturation-subtracted epistasis SI & breakdown figures.')
    ap.add_argument('--B', type=int, default=10_000, help='Bootstrap replicates (default 10,000).')
    ap.add_argument('--seed', type=int, default=410, help='Bootstrap RNG seed.')
    args = ap.parse_args()

    supp_dir = results_dir('supplementary_figs', create=True)
    epi_dir = results_dir('epistasis', split='capped', create=True)

    si_stem = supp_dir / '_epi_pos_neg'
    si_ann = supp_dir / 'annotations' / '_epi_pos_neg.txt'
    src_summary = supp_dir / 'source_data' / '_epi_pos_neg_summary.csv'
    pval_csv = supp_dir / 'pvalues' / '_epi_pos_neg_pvalues.csv'

    brk_stem = epi_dir / '_epi_pos_neg_by_scaffold'
    brk_ann = epi_dir / '_epi_pos_neg_by_scaffold.txt'
    brk_csv = epi_dir / '_epi_pos_neg_per_scaffold.csv'

    print(f'[epi_pos_neg] Computing per-scaffold residuals and B={args.B:,} joint [scaffold x seed] bootstraps...')
    scaffolds, scaf_meta, per_scaf, per_scaf_centered = compute_scaffold_tables()
    summary_df, pval_df, iut_map = bootstrap_summary_and_pvalues(
        scaffolds, scaf_meta, per_scaf, B=args.B, seed=args.seed
    )

    build_bars_si_figure(scaf_meta, summary_df, iut_map, B=args.B, out_stem=si_stem)
    per_scaf_export, rank_stats = build_per_scaffold_breakdown_figure(scaf_meta, per_scaf, out_stem=brk_stem)

    atomic_to_csv(summary_df, src_summary, index=False, float_format='%.5f')
    atomic_to_csv(pval_df, pval_csv, index=False, float_format='%.5f')
    atomic_to_csv(per_scaf_export, brk_csv, index=False, float_format='%.5f')

    write_si_bars_annotation(si_ann, scaf_meta, summary_df, iut_map, per_scaf_centered, B=args.B)
    write_breakdown_annotation(brk_ann, scaf_meta, rank_stats)

    print(f'[epi_pos_neg] Saved SI figure: {si_stem}.{{png,pdf}}')
    print(f'[epi_pos_neg] Saved breakdown figure: {brk_stem}.{{png,pdf}}')
    print(f'\n=== Per-bar > 0 results (B={args.B:,}) ===')
    for spec in MODEL_SPECS:
        m = spec['name']
        po = summary_df[(summary_df['column'] == m) & (summary_df['subset'] == 'positive')].iloc[0]
        ne = summary_df[(summary_df['column'] == m) & (summary_df['subset'] == 'negative')].iloc[0]
        print(
            f"  {m:18s} | pos={po['value']:+.3f} [{po['lo']:+.3f},{po['hi']:+.3f}] "
            f"p_raw={po['p_gt0_uncorrected']:.5f}({po['stars_gt0_uncorrected']:4s}) "
            f"p_h9={po['p_gt0_holm_within_half']:.5f}({po['stars_gt0_holm_within_half']:4s}) "
            f"p_h18={po['p_gt0_holm_all18']:.5f}({po['stars_gt0_holm_all18']:4s})"
            f" || neg={ne['value']:+.3f} [{ne['lo']:+.3f},{ne['hi']:+.3f}] "
            f"p_raw={ne['p_gt0_uncorrected']:.5f}({ne['stars_gt0_uncorrected']:4s}) "
            f"p_h9={ne['p_gt0_holm_within_half']:.5f}({ne['stars_gt0_holm_within_half']:4s}) "
            f"p_h18={ne['p_gt0_holm_all18']:.5f}({ne['stars_gt0_holm_all18']:4s})"
        )
    print(
        f"\nIUT p-values (ESM-MSR > all 8, B={args.B:,}): "
        f"positive={iut_map['positive']:.5f}, negative={iut_map['negative']:.5f}"
    )


if __name__ == '__main__':
    main()
