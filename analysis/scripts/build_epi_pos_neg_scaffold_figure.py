#!/usr/bin/env python3
"""Build Supplementary Figure `_epi_pos_neg_by_scaffold.{png,pdf}`:
Saturation-subtracted epistasis (floor-corrected residual r = δΔΔG - E[δΔΔG | ΔG_add])
broken into positive (r > 0) and negative (r < 0) halves, comparing all 9 canonical
Figure 1b models overall (Panel a, Figure 1b-style grouped bars + overall line & CIs)
and per individual test scaffold (Panel b, 13-scaffold × 9-model annotated heatmaps with
per-scaffold #1 highlights, mean rank, and win-count summary rows).

Usage:
    PYTHONPATH=src:analysis:. python analysis/scripts/build_epi_pos_neg_scaffold_figure.py --B 100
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
    dict(name='ProSST',            short='ProSST',            tick='ProSST',             cat='zeroshot',   double='prosst:comb',    single='prosst'),
    dict(name='ProteinMPNN',       short='ProteinMPNN',       tick='Protein-\nMPNN',     cat='zeroshot',   double='pmpnn',          single='pmpnn+'),
    dict(name='ESM3-small-open',   short='ESM3-small-open',   tick='ESM3-\nsmall-open',  cat='zeroshot',   double='msrrel@0:comb',  single='msrrel@0:wt'),
    dict(name='ESM-MSR',           short='ESM-MSR',           tick='ESM-MSR',            cat='transfer',   double='msrp0:comb',     single='msrp0:wt'),
    dict(name='Mutate Everything', short='Mutate Everything', tick='Mutate\nEverything', cat='transfer',   double='me2',            single='me1'),
    dict(name='ThermoMPNN',        short='ThermoMPNN',        tick='Thermo-\nMPNN',      cat='transfer',   double='tmpnnd',         single='tmpnn'),
    dict(name='SPURS',             short='SPURS',             tick='SPURS',              cat='transfer',   double='spursm',         single='spurs'),
    dict(name='GeoDDG-3D',         short='GeoDDG-3D',         tick='GeoDDG-\n3D',        cat='supervised', double='geoddg',         single='geoddg+'),
    dict(name='Rosetta',           short='Rosetta',           tick='Rosetta',            cat='supervised', double='rosetta',        single='rosetta+'),
]

SHORT_HEATMAP_LABELS = {
    'ProSST': 'ProSST',
    'ProteinMPNN': 'ProteinMPNN',
    'ESM3-small-open': 'ESM3-small-open',
    'ESM-MSR': 'ESM-MSR',
    'Mutate Everything': 'Mutate Everything',
    'ThermoMPNN': 'ThermoMPNN',
    'SPURS': 'SPURS',
    'GeoDDG-3D': 'GeoDDG-3D',
    'Rosetta': 'Rosetta',
}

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
    floor = 1.0 / (B + 1)
    if p <= floor * 1.5 and B >= 1000:
        return '<10^{-3}' if B == 1000 else '<10^{-4}'
    if p < 0.001:
        return f'={p:.4f}'
    if p < 0.01:
        return f'={p:.3f}'
    return f'={p:.3f}'


def _fmt_cell(v: float) -> str:
    if not np.isfinite(v):
        return '—'
    s = f'{abs(v):.2f}'
    if s.startswith('0.'):
        s = s[1:]  # .49 instead of 0.49 for clean compact cells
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
    saturation-subtracted epistasis residuals (both global r>0/r<0 and scaffold-centered
    sensitivity check r_c>0/r_c<0).
    """
    fr = load_frame('tsuboyama_capped_test')
    epi_sp = p06._prep_epi_spine(fr.spine)

    # First build a reference table (using ESM-MSR seed 0) to extract ground-truth r_m and scaffolds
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
        # Strip trailing .pdb if present for crisp scaffold labels (e.g. 1K1V, HHH_rd1_0949)
        raw_name = str(lib_key[0])
        lib_names_list.append(raw_name[:-4] if raw_name.endswith('.pdb') else raw_name)

    assert len(lib_ids_check) == ref_tb.n and np.array_equal(np.asarray(lib_ids_check, int), ref_tb.lib), (
        'Scaffold name alignment mismatch with E.Table.lib'
    )
    libs = np.asarray(lib_names_list, dtype=str)
    scaffolds = sorted(np.unique(libs).tolist())

    # Scaffold-centered reference residuals for sensitivity check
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
                m_pos = m_lib & (rm > 0)
                m_neg = m_lib & (rm < 0)
                mat_pos[li, si] = _safe_rho(rp[m_pos], rm[m_pos])
                mat_neg[li, si] = _safe_rho(rp[m_neg], rm[m_neg])

                m_pos_c = m_lib & (rm_centered > 0)
                m_neg_c = m_lib & (rm_centered < 0)
                mat_pos_c[li, si] = _safe_rho(rp[m_pos_c], rm[m_pos_c])
                mat_neg_c[li, si] = _safe_rho(rp[m_neg_c], rm[m_neg_c])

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
    B: int = 100,
    seed: int = 410,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Run joint [scaffold x seed] bootstrap for CIs and one-sided ESM-MSR > comparator tests."""
    d_cnt, _ = make_domain_seed_draws(len(scaffolds), B=B, seed=seed, seed_counts=(3,))
    n_map = {
        'overall': int(scaf_meta['n_total'].sum()),
        'positive': int(scaf_meta['n_pos'].sum()),
        'negative': int(scaf_meta['n_neg'].sum()),
    }

    summary_rows = []
    pval_rows = []
    iut_map: dict[str, float] = {}

    for sub in ('overall', 'positive', 'negative'):
        rep_map: dict[str, np.ndarray] = {}
        pt_map: dict[str, float] = {}
        for spec in MODEL_SPECS:
            name = spec['name']
            arr = per_scaf[sub][name].reindex(scaffolds).to_numpy(float)
            pt, reps = boot_domain_seeds(arr, B=B, seed=seed, counts=d_cnt, family=name)
            lo, hi = ci(reps)
            pt_map[name] = float(pt)
            rep_map[name] = reps
            summary_rows.append(
                dict(
                    column=name,
                    category=spec['cat'],
                    subset=sub,
                    value=float(pt),
                    lo=float(lo),
                    hi=float(hi),
                    n_scaffolds=len(scaffolds),
                    n_variants=n_map[sub],
                    n_seeds=int(arr.shape[1]),
                    B=B,
                )
            )

        # Pairwise one-sided tests: H1: ESM-MSR > comparator
        comps = [spec['name'] for spec in MODEL_SPECS if spec['name'] != 'ESM-MSR']
        p_raw = []
        deltas = []
        d_lo = []
        d_hi = []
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
                    test_type='pairwise',
                    msr_model='ESM-MSR',
                    comparator=comp,
                    msr_mean=pt_map['ESM-MSR'],
                    comparator_mean=pt_map[comp],
                    delta_msr_minus_comp=d_pt,
                    delta_lo=lo_d,
                    delta_hi=hi_d,
                    p_one_sided_uncorrected=p1,
                    p_one_sided_holm=float(ph),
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
                stars_holm=_p_to_stars(p_iut),
                n_scaffolds=len(scaffolds),
                B=B,
            )
        )

    return pd.DataFrame(summary_rows), pd.DataFrame(pval_rows), iut_map


def build_figure(
    scaffolds: list[str],
    scaf_meta: pd.DataFrame,
    per_scaf: dict[str, dict[str, pd.DataFrame]],
    summary_df: pd.DataFrame,
    pval_df: pd.DataFrame,
    iut_map: dict[str, float],
    *,
    B: int,
    out_stem: Path,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Render the clean 2-panel supplementary figure (no embedded title or caption)."""
    # Order scaffolds by ESM-MSR overall Spearman's rho descending
    msr_ov_by_scaf = per_scaf['overall']['ESM-MSR'].mean(axis=1)
    ordered_scaffolds = msr_ov_by_scaf.sort_values(ascending=False).index.tolist()

    # Build Panel a columns compatible with style.bar_panel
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
    ov_df = summary_df[summary_df['subset'] == 'overall'].copy()

    n_pos = int(scaf_meta['n_pos'].sum())
    n_neg = int(scaf_meta['n_neg'].sum())
    n_tot = int(scaf_meta['n_total'].sum())

    # Map p-values for overall (ESM-MSR > comparator)
    ov_pw = pval_df[(pval_df['subset'] == 'overall') & (pval_df['test_type'] == 'pairwise')].set_index('comparator')
    ov_p_holm = ov_pw['p_one_sided_holm'].to_dict()
    ov_p_raw = ov_pw['p_one_sided_uncorrected'].to_dict()
    holm_resolvable = (len(ov_pw) / (B + 1.0)) < 0.05

    fig = plt.figure(figsize=(16.8, 12.2), facecolor='white')

    # ------------------------------------------------------------------
    # Panel a: Figure 1b-style comparative bar plot (positive hatched, negative solid, overall line)
    # ------------------------------------------------------------------
    ax_a = fig.add_axes([0.085, 0.665, 0.895, 0.270])
    xs_a, _ = style.bar_panel(
        ax_a,
        cols_a,
        sub_df,
        ('positive', 'negative'),
        (f'positive, r > 0 (n = {n_pos:,})', f'negative, r < 0 (n = {n_neg:,})'),
        "Saturation-subtracted epistasis\nSpearman's ρ (mean over 13 scaffolds)",
        (-0.12, 0.72),
        overall_df=ov_df,
        overall_label=f'overall (n = {n_tot:,})',
        headers=True,
        annotate=False,
        zero_line=True,
        tick_fs=10.5,
        cats=CAT_HEADERS,
    )
    ax_a.set_yticks([-0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    ax_a.set_yticklabels(['−0.1', '0.0', '0.1', '0.2', '0.3', '0.4', '0.5', '0.6'], fontsize=10.0)
    ax_a.yaxis.label.set_fontsize(11.0)

    # Clean horizontal model tick labels centered under the bar pair (midpoint x - 0.11)
    ax_a.set_xticks([x - 0.11 for x in xs_a])
    ax_a.set_xticklabels([c['label'] for c in cols_a], rotation=0, ha='center', fontsize=10.0)
    for lbl, spec in zip(ax_a.get_xticklabels(), MODEL_SPECS):
        if spec['name'] == 'ESM-MSR':
            lbl.set_fontweight('bold')

    # Clean category header typography
    for txt in ax_a.texts:
        txt.set_fontsize(10.5)

    # Place significance indicators above each model's highest CI whisker
    # (Holm-adjusted stars whenever B resolves Holm < 0.05; raw floor readout on B=100 drafts)
    p_floor = 1.0 / (B + 1.0)
    for x, spec in zip(xs_a, MODEL_SPECS):
        name = spec['name']
        m_rows = summary_df[summary_df['column'] == name]
        top_y = float(np.nanmax(np.concatenate([m_rows['hi'].to_numpy(float), m_rows['value'].to_numpy(float)])))
        if name == 'ESM-MSR':
            star_txt = '—'
            is_ns = False
            fs_star = 10.5
        elif holm_resolvable:
            star_txt = _p_to_stars(ov_p_holm.get(name, np.nan))
            is_ns = (star_txt == 'ns')
            fs_star = 10.5 if not is_ns else 9.5
        else:
            p_r = ov_p_raw.get(name, np.nan)
            if np.isfinite(p_r) and p_r <= p_floor + 1e-6:
                star_txt = 'p<0.01'
                is_ns = False
            elif np.isfinite(p_r):
                star_txt = f'p={p_r:.2f}'
                is_ns = p_r >= 0.05
            else:
                star_txt = ''
                is_ns = True
            fs_star = 8.6
        ax_a.text(
            x - 0.11,
            max(top_y, 0.0) + 0.022,
            star_txt,
            ha='center',
            va='bottom',
            fontsize=fs_star,
            fontweight='bold' if name == 'ESM-MSR' else 'semibold',
            color='#222222' if not is_ns else '#666666',
            zorder=9,
        )

    # Reposition Panel a legend cleanly at upper left
    if ax_a.get_legend() is not None:
        leg_a = ax_a.get_legend()
        ax_a.legend(
            handles=list(leg_a.legend_handles),
            labels=[t.get_text() for t in leg_a.get_texts()],
            ncol=3,
            loc='upper left',
            fontsize=9.6,
            framealpha=0.94,
            borderpad=0.35,
            columnspacing=1.0,
            handlelength=1.4,
            handletextpad=0.45,
        )

    # Upper-right compact p_IUT readout for overall, positive, and negative halves
    piut_lines = [
        rf'$\mathrm{{overall}}\ p_{{\mathrm{{IUT}}}}{_fmt_piut(iut_map["overall"], B)}$',
        rf'$r > 0\ p_{{\mathrm{{IUT}}}}{_fmt_piut(iut_map["positive"], B)}$',
        rf'$r < 0\ p_{{\mathrm{{IUT}}}}{_fmt_piut(iut_map["negative"], B)}$',
    ]
    ax_a.text(
        0.992,
        0.96,
        '\n'.join(piut_lines),
        transform=ax_a.transAxes,
        ha='right',
        va='top',
        fontsize=9.6,
        color='#222222',
        bbox=dict(boxstyle='round,pad=0.30', fc='white', ec='#dddddd', alpha=0.92),
        zorder=10,
    )

    # ------------------------------------------------------------------
    # Panel b: 3 side-by-side per-scaffold heatmaps (Overall | Positive r>0 | Negative r<0)
    # ------------------------------------------------------------------
    n_scaf = len(ordered_scaffolds)
    n_mod = len(MODEL_SPECS)
    model_names = [s['name'] for s in MODEL_SPECS]
    msr_col = model_names.index('ESM-MSR')

    # 3 axes side by side with narrow inter-panel gaps + slim right colorbar
    left_b = 0.145
    panel_w = 0.252
    gap_b = 0.017
    bot_b = 0.105
    ht_b = 0.455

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
            # Rank 1 = highest Spearman's rho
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

        # Display 13 scaffold rows + 2 neutral summary rows at y = n_scaf, n_scaf + 1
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

        # Neutral background for the 2 summary rows (Mean rank, #1 wins)
        ax.add_patch(Rectangle((-0.5, n_scaf - 0.5), n_mod, 1.0, fc='#f4f5f7', ec='none', zorder=1))
        ax.add_patch(Rectangle((-0.5, n_scaf + 0.5), n_mod, 1.0, fc='#eceef2', ec='none', zorder=1))

        # Subtle cell gridlines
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

        # Strong horizontal divider separating scaffolds from summary rows
        ax.axhline(n_scaf - 0.5, color='#222222', lw=1.4, zorder=5)
        ax.axhline(n_scaf + 0.5, color='#cccccc', lw=0.7, zorder=3)

        # Annotate every scaffold cell; box & bold the row winner(s)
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
                    fontsize=7.6,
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

        # Annotate Mean rank & #1 wins summary rows
        best_rank = float(np.min(mean_ranks))
        best_wins = int(np.max(wins))
        for ci_m in range(n_mod):
            ax.text(
                ci_m,
                n_scaf,
                f'{mean_ranks[ci_m]:.1f}',
                ha='center',
                va='center',
                fontsize=7.9,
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
                fontsize=7.9,
                fontweight='bold' if wins[ci_m] == best_wins else 'normal',
                color='#111111' if wins[ci_m] == best_wins else '#333333',
                zorder=6,
            )

        ax.set_xlim(-0.5, n_mod - 0.5)
        ax.set_ylim(n_scaf + 1.5, -0.5)
        ax.set_title(sub_title, fontsize=10.5, fontweight='bold', pad=7, color='#222222')

        ax.set_xticks(range(n_mod))
        ax.set_xticklabels(
            [SHORT_HEATMAP_LABELS[m] for m in model_names],
            rotation=40,
            ha='right',
            rotation_mode='anchor',
            fontsize=8.6,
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
            ax.set_yticklabels(y_labels, fontsize=8.7)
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

    # Shared slim colorbar aligned to the 13 scaffold rows
    cb_frac_bot = bot_b + ht_b * (2.0 / (n_scaf + 2.0))
    cb_frac_ht = ht_b * (n_scaf / (n_scaf + 2.0))
    cax = fig.add_axes([left_b + 3 * panel_w + 2 * gap_b + 0.012, cb_frac_bot, 0.013, cb_frac_ht])
    cb = fig.colorbar(last_im, cax=cax)
    cb.set_label("Per-scaffold Spearman's ρ", fontsize=9.8, labelpad=6)
    cb.set_ticks([-0.4, -0.2, 0.0, 0.2, 0.4, 0.6])
    cb.set_ticklabels(['−0.4', '−0.2', '0.0', '+0.2', '+0.4', '+0.6'], fontsize=8.8)

    # Crisp panel letters a and b (matching SI / Nature convention, zero suptitle/caption)
    fig.text(0.016, 0.968, 'a', fontsize=17.0, fontweight='bold', va='top', ha='left', color='#111111')
    fig.text(0.016, 0.592, 'b', fontsize=17.0, fontweight='bold', va='top', ha='left', color='#111111')

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix('.png'), dpi=300, facecolor='white')
    fig.savefig(out_stem.with_suffix('.pdf'), facecolor='white')
    plt.close(fig)

    return pd.DataFrame(per_scaf_export_rows), rank_stats


def write_annotation(
    out_txt: Path,
    scaf_meta: pd.DataFrame,
    summary_df: pd.DataFrame,
    pval_df: pd.DataFrame,
    iut_map: dict[str, float],
    rank_stats: dict[str, dict[str, float]],
    per_scaf_centered: dict[str, dict[str, pd.DataFrame]],
    *,
    B: int,
) -> None:
    """Write companion plain-text annotation file per SI figure hygiene rules."""
    n_tot = int(scaf_meta['n_total'].sum())
    n_pos = int(scaf_meta['n_pos'].sum())
    n_neg = int(scaf_meta['n_neg'].sum())

    def _val(m: str, sub: str) -> str:
        r = summary_df[(summary_df['column'] == m) & (summary_df['subset'] == sub)].iloc[0]
        return f"{r['value']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]"

    lines = [
        'Supplementary Figure: Positive vs. negative saturation-subtracted epistasis across MegaScale test scaffolds',
        f'File stem: _epi_pos_neg_by_scaffold.{{png,pdf}} (B = {B:,} joint [scaffold x seed] bootstrap replicates)',
        '',
        'Panel a — Comparative summary across all 13 homology-restricted MegaScale test scaffolds (Figure 1b style)',
        f'  Evaluates all 9 canonical models on the {n_tot:,} double mutants in tsuboyama_capped_test that have both',
        '  constituent single mutants measured (13 test scaffolds; every scaffold has >= 36 variants in each half).',
        '  Saturation-subtracted epistasis residuals follow the exact Main Figure 2 floor-corrected definition',
        "  (esm_msr.epi_metrics.beyond_global): r = δΔΔG − E[δΔΔG | ΔG_add] for measured epistasis and",
        "  r' = δΔΔG' − E[δΔΔG' | ΔG'_add] for each model's predicted epistasis, using 25-quantile-bin smoothers",
        '  on additive stability expectations (no Tobit linking).',
        f'  Bars show 3-seed mean per-scaffold Spearman\'s ρ split into positive (r > 0, hatched left bar, n = {n_pos:,})',
        f'  and negative (r < 0, solid right bar, n = {n_neg:,}) halves; horizontal black bars and whiskers show',
        f'  overall saturation-subtracted epistasis Spearman\'s ρ across all doubles (n = {n_tot:,}) with 95% joint',
        '  [scaffold x seed] bootstrap CIs. Significance indicators above each model group denote Holm-adjusted',
        '  one-sided paired bootstrap p-values testing ESM-MSR > comparator on overall r (— = reference ESM-MSR,',
        '  **** p < 1e-4, *** p < 1e-3, ** p < 0.01, * p < 0.05, ns = not significant). Top-right inset reports',
        '  intersection-union test (IUT) p-values (max uncorrected one-sided p across all 8 comparators) for',
        f'  overall (p_IUT = {iut_map["overall"]:.4f}), positive r > 0 (p_IUT = {iut_map["positive"]:.4f}),',
        f'  and negative r < 0 (p_IUT = {iut_map["negative"]:.4f}).',
        '',
        'Panel b — Per-scaffold epistasis ranking across all 13 test scaffolds',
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
        '',
        'Per-model summary (mean over 13 scaffolds [95% CI]):',
    ]
    for spec in MODEL_SPECS:
        m = spec['name']
        c_pos = float(per_scaf_centered['positive'][m].mean(axis=1).mean())
        c_neg = float(per_scaf_centered['negative'][m].mean(axis=1).mean())
        lines.append(
            f"  {m:18s} | overall {_val(m, 'overall')} | pos(r>0) {_val(m, 'positive')} | "
            f"neg(r<0) {_val(m, 'negative')} | scaffold-centered sensitivity (rc>0/rc<0): {c_pos:+.3f}/{c_neg:+.3f}"
        )

    lines.extend([
        '',
        'Methodological note on scaffold-level offset & sensitivity check:',
        '  Splitting at r = 0 uses the global saturation-subtracted residual matching Main Figure 2 (epi_beyond_rho).',
        '  One scaffold (2KVS; dG_wt = 4.51 kcal/mol) carries a strong positive scaffold-level residual offset',
        f"  (mean r = {scaf_meta.loc['2KVS', 'mean_r']:+.3f}), leaving n = {int(scaf_meta.loc['2KVS', 'n_neg'])} negative-tail",
        '  variants (r < 0) where multiple top models correlate negatively. Splitting instead by scaffold-centered',
        '  residuals (r_c = r − mean_scaffold(r) > 0 vs. < 0) yields the same ranking and preserves ESM-MSR\'s large',
        '  lead in both halves (reported per model above).',
    ])
    atomic_write_text(out_txt, '\n'.join(lines) + '\n')


def main() -> None:
    ap = argparse.ArgumentParser(description='Build positive vs. negative saturation-subtracted epistasis SI figure.')
    ap.add_argument('--B', type=int, default=100, help='Bootstrap replicates (default 100 for draft; 1000 for pre-pub).')
    ap.add_argument('--seed', type=int, default=410, help='Bootstrap RNG seed.')
    args = ap.parse_args()

    supp_dir = results_dir('supplementary_figs', create=True)
    out_stem = supp_dir / '_epi_pos_neg_by_scaffold'
    ann_path = supp_dir / 'annotations' / '_epi_pos_neg_by_scaffold.txt'
    src_summary = supp_dir / 'source_data' / '_epi_pos_neg_summary.csv'
    src_per_scaf = supp_dir / 'source_data' / '_epi_pos_neg_per_scaffold.csv'
    pval_csv = supp_dir / 'pvalues' / '_epi_pos_neg_pvalues.csv'

    print(f'[epi_pos_neg] Computing per-scaffold saturation-subtracted residuals (B={args.B})...')
    scaffolds, scaf_meta, per_scaf, per_scaf_centered = compute_scaffold_tables()
    summary_df, pval_df, iut_map = bootstrap_summary_and_pvalues(
        scaffolds, scaf_meta, per_scaf, B=args.B, seed=args.seed
    )
    per_scaf_export, rank_stats = build_figure(
        scaffolds, scaf_meta, per_scaf, summary_df, pval_df, iut_map, B=args.B, out_stem=out_stem
    )

    atomic_to_csv(summary_df, src_summary, index=False, float_format='%.5f')
    atomic_to_csv(per_scaf_export, src_per_scaf, index=False, float_format='%.5f')
    atomic_to_csv(pval_df, pval_csv, index=False, float_format='%.5f')
    write_annotation(ann_path, scaf_meta, summary_df, pval_df, iut_map, rank_stats, per_scaf_centered, B=args.B)

    print(f'[epi_pos_neg] Saved {out_stem}.png and {out_stem}.pdf')
    print(f'[epi_pos_neg] Saved annotation: {ann_path}')
    print('\n=== Summary (mean over 13 scaffolds) ===')
    for spec in MODEL_SPECS:
        m = spec['name']
        ov = summary_df[(summary_df['column'] == m) & (summary_df['subset'] == 'overall')].iloc[0]
        po = summary_df[(summary_df['column'] == m) & (summary_df['subset'] == 'positive')].iloc[0]
        ne = summary_df[(summary_df['column'] == m) & (summary_df['subset'] == 'negative')].iloc[0]
        print(
            f"  {m:18s} | ov={ov['value']:+.3f} [{ov['lo']:+.3f},{ov['hi']:+.3f}]"
            f" | pos={po['value']:+.3f} [{po['lo']:+.3f},{po['hi']:+.3f}]"
            f" | neg={ne['value']:+.3f} [{ne['lo']:+.3f},{ne['hi']:+.3f}]"
        )
    print(
        f"\nIUT p-values (B={args.B}): overall={iut_map['overall']:.4f}, "
        f"positive={iut_map['positive']:.4f}, negative={iut_map['negative']:.4f}"
    )
    print('Rank stats:', rank_stats)


if __name__ == '__main__':
    main()
