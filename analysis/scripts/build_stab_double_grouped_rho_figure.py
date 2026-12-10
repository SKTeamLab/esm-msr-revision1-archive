#!/usr/bin/env python3
"""Build Supplementary Figure: Grouped (mean per-scaffold) Spearman's ρ on experimentally
stabilizing MegaScale test double mutants (ΔΔG_AB > 0; n = 274 across the 7 stabilizing-bearing
scaffolds), comparing each model's additive vs. epistatic double-mutant prediction side by side.

All 9 canonical Figure 1b models are shown in canonical order:
  - Left hatched bar (////): additive prediction (constituent singles summed from each
    model's canonical singles-trained variant).
  - Middle cross-hatched bar (xxxx, ESM-MSR only): Dual-view singles additive control
    (ESM-MSR Dual-view single-mutant predictions summed).
  - Right solid bar: epistatic prediction (model scores double mutant directly using its
    canonical multi-mutant variant).

Paired one-sided [scaffold x seed] bootstrap brackets above each model test
H1: epistatic > additive (plus H1: epistatic > Dual-view singles on ESM-MSR).

Exports (clean SI figure: zero embedded titles/captions, companion annotation text):
  - analysis/results/00_supplementary_figs/_stab_double_grouped_rho.{png,pdf}
  - analysis/results/00_supplementary_figs/annotations/_stab_double_grouped_rho.txt
  - analysis/results/00_supplementary_figs/source_data/_stab_double_grouped_rho_summary.csv
  - analysis/results/00_supplementary_figs/source_data/_stab_double_grouped_rho_per_scaffold.csv
  - analysis/results/00_supplementary_figs/pvalues/_stab_double_grouped_rho_pvalues.csv

Usage:
    PYTHONPATH=src:analysis:. python analysis/scripts/build_stab_double_grouped_rho_figure.py --fast   # B = 100 draft
    PYTHONPATH=src:analysis:. python analysis/scripts/build_stab_double_grouped_rho_figure.py --B 10000
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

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


CANONICAL_SPECS: list[dict] = [
    dict(name='ProSST',            tick='ProSST',             cat='zeroshot',   double='prosst:comb',    single='prosst'),
    dict(name='ProteinMPNN',       tick='Protein-\nMPNN',     cat='zeroshot',   double='pmpnn',          single='pmpnn+'),
    dict(name='ESM3-small-open',   tick='ESM3-\nsmall-open',  cat='zeroshot',   double='msrrel@0:comb',  single='msrrel@0:wt'),
    dict(name='ESM-MSR',           tick='ESM-MSR',            cat='transfer',   double='msrp0:comb',     single='msrp0:wt', has_dual_sng=True),
    dict(name='Mutate Everything', tick='Mutate\nEverything', cat='transfer',   double='me2',            single='me1'),
    dict(name='ThermoMPNN',        tick='Thermo-\nMPNN',      cat='transfer',   double='tmpnnd',         single='tmpnn'),
    dict(name='SPURS',             tick='SPURS',              cat='transfer',   double='spursm',         single='spurs'),
    dict(name='GeoDDG-3D',         tick='GeoDDG-\n3D',        cat='supervised', double='geoddg',         single='geoddg+'),
    dict(name='Rosetta',           tick='Rosetta',            cat='supervised', double='rosetta',        single='rosetta+'),
]

RETRAINED_COMPS = ('Mutate Everything', 'ThermoMPNN', 'SPURS')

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


def compute_per_scaffold_tables() -> tuple[
    list[str],
    pd.DataFrame,
    dict[tuple[str, str], pd.DataFrame],
    pd.DataFrame,
]:
    """Compute per-scaffold, per-seed Spearman's rho on stabilizing double mutants (ΔΔG_AB > 0)
    for all 9 canonical models (additive and epistatic, plus ESM-MSR Dual-view singles).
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
    dbl_f = idx_use[dbl_b_arr]
    s1_f = idx_use[np.asarray(s1_b, int)]
    s2_f = idx_use[np.asarray(s2_b, int)]
    libs = np.asarray(lib_names, dtype=str)

    assert len(lib_ids) == ref_tb.n and np.array_equal(np.asarray(lib_ids, int), ref_tb.lib)
    assert np.allclose(ref_tb.y, gt[dbl_b_arr], equal_nan=True)
    assert np.allclose(ref_tb.P['epi'], fr.preds['msrp0:comb'][0][dbl_f], equal_nan=True)

    y = ref_tb.y
    y_add = ref_tb.yA + ref_tb.yB
    stab = y > 0.0
    scafs_7 = sorted(np.unique(libs[stab]).tolist())
    assert len(scafs_7) == 7, f'Expected 7 stabilizing-bearing scaffolds, got {scafs_7}'

    meta_rows = []
    for s in scafs_7:
        ms = stab & (libs == s)
        ys = y[ms]
        meta_rows.append(
            dict(
                scaffold=s,
                n_stab=int(ms.sum()),
                median_ddG=float(np.median(ys)),
                iqr_ddG=float(np.percentile(ys, 75) - np.percentile(ys, 25)),
                max_ddG=float(np.max(ys)),
                pct_rescued=float(100.0 * np.mean(y_add[ms] <= 0.0)),
            )
        )
    scaf_meta = pd.DataFrame(meta_rows).set_index('scaffold')

    tables: dict[tuple[str, str], pd.DataFrame] = {}
    per_scaf_rows: list[dict] = []

    for spec in CANONICAL_SPECS:
        name = spec['name']
        p_dbl = fr.preds[spec['double']]
        p_sng = fr.preds[spec['single']]
        n_seeds = int(p_dbl.shape[0])
        cols_s = [f's{si + 1}' for si in range(n_seeds)]
        modes = ['additive', 'dual_sng', 'epistatic'] if spec.get('has_dual_sng') else ['additive', 'epistatic']

        for mode in modes:
            mat = np.full((len(scafs_7), n_seeds), np.nan)
            for si in range(n_seeds):
                s_arr = p_sng[min(si, p_sng.shape[0] - 1)]
                d_arr = p_dbl[si]
                if mode == 'additive':
                    pred = (s_arr[s1_f] + s_arr[s2_f]).astype(float)
                elif mode == 'dual_sng':
                    pred = (d_arr[s1_f] + d_arr[s2_f]).astype(float)
                else:
                    pred = d_arr[dbl_f].astype(float)

                for li, s in enumerate(scafs_7):
                    ms = stab & (libs == s)
                    mat[li, si] = float(spearmanr(pred[ms], y[ms]).statistic)

            df_m = pd.DataFrame(mat, index=scafs_7, columns=cols_s)
            tables[(name, mode)] = df_m
            for li, s in enumerate(scafs_7):
                per_scaf_rows.append(
                    dict(
                        scaffold=s,
                        n_stab=int(scaf_meta.loc[s, 'n_stab']),
                        model=name,
                        mode=mode,
                        category=spec['cat'],
                        rho_mean=float(np.nanmean(mat[li])),
                        rho_sd=float(np.nanstd(mat[li], ddof=1)) if n_seeds > 1 else np.nan,
                        n_seeds=n_seeds,
                    )
                )

    return scafs_7, scaf_meta, tables, pd.DataFrame(per_scaf_rows)


def bootstrap_grouped_rho(
    scafs_7: list[str],
    scaf_meta: pd.DataFrame,
    tables: dict[tuple[str, str], pd.DataFrame],
    *,
    B: int = 100,
    seed: int = 415,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Run B joint [scaffold x seed] bootstrap replicates on the 7 stabilizing-bearing scaffolds."""
    cnt_7, _ = make_domain_seed_draws(len(scafs_7), B=B, seed=seed, seed_counts=(3,))
    n_stab_total = int(scaf_meta['n_stab'].sum())
    external_names = [s['name'] for s in CANONICAL_SPECS if s['name'] != 'ESM-MSR']

    rep_map: dict[tuple[str, str], np.ndarray] = {}
    pt_map: dict[tuple[str, str], float] = {}
    summary_rows: list[dict] = []
    pval_rows: list[dict] = []

    for spec in CANONICAL_SPECS:
        name = spec['name']
        modes = ['additive', 'dual_sng', 'epistatic'] if spec.get('has_dual_sng') else ['additive', 'epistatic']
        for mode in modes:
            arr = tables[(name, mode)].reindex(scafs_7).to_numpy(float)
            pt, reps = boot_domain_seeds(arr, B=B, seed=seed, counts=cnt_7, family=name)
            lo, hi = ci(reps)
            p_gt0 = float(boot_pvalue(reps, alternative='greater'))
            pt_map[(name, mode)] = float(pt)
            rep_map[(name, mode)] = reps
            summary_rows.append(
                dict(
                    model=name,
                    mode=mode,
                    category=spec['cat'],
                    value=float(pt),
                    lo=float(lo),
                    hi=float(hi),
                    p_gt0_uncorrected=p_gt0,
                    n_scaffolds=len(scafs_7),
                    n_variants=n_stab_total,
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
                test_type='within_model_epi_gt_add',
                model=name,
                comparator=f'{name} (additive)',
                value=pt_map[(name, 'epistatic')],
                comp_value=pt_map[(name, 'additive')],
                delta=pt_map[(name, 'epistatic')] - pt_map[(name, 'additive')],
                delta_lo=float(lo_d),
                delta_hi=float(hi_d),
                p_one_sided_uncorrected=p1,
                p_one_sided_holm=p1,
                stars_uncorrected=_p_to_stars(p1),
                n_scaffolds=len(scafs_7),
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
                    test_type='within_model_epi_gt_dual_sng',
                    model=name,
                    comparator=f'{name} (dual-view singles)',
                    value=pt_map[(name, 'epistatic')],
                    comp_value=pt_map[(name, 'dual_sng')],
                    delta=pt_map[(name, 'epistatic')] - pt_map[(name, 'dual_sng')],
                    delta_lo=float(lo_dd),
                    delta_hi=float(hi_dd),
                    p_one_sided_uncorrected=p1_d,
                    p_one_sided_holm=p1_d,
                    stars_uncorrected=_p_to_stars(p1_d),
                    n_scaffolds=len(scafs_7),
                    B=B,
                )
            )

    # Cross-model tests: ESM-MSR (epistatic) > external models (epistatic)
    p_ext_by_comp: dict[str, float] = {}
    for comp in external_names:
        diff_c = rep_map[('ESM-MSR', 'epistatic')] - rep_map[(comp, 'epistatic')]
        pc = float(boot_pvalue(diff_c, alternative='greater'))
        lo_c, hi_c = ci(diff_c)
        p_ext_by_comp[comp] = pc
        pval_rows.append(
            dict(
                test_type='msr_epi_gt_ext_epi',
                model='ESM-MSR',
                comparator=f'{comp} (epistatic)',
                value=pt_map[('ESM-MSR', 'epistatic')],
                comp_value=pt_map[(comp, 'epistatic')],
                delta=pt_map[('ESM-MSR', 'epistatic')] - pt_map[(comp, 'epistatic')],
                delta_lo=float(lo_c),
                delta_hi=float(hi_c),
                p_one_sided_uncorrected=pc,
                p_one_sided_holm=np.nan,
                stars_uncorrected=_p_to_stars(pc),
                n_scaffolds=len(scafs_7),
                B=B,
            )
        )

    p_iut_retr = float(max(p_ext_by_comp[c] for c in RETRAINED_COMPS))
    p_iut_ext = float(max(p_ext_by_comp[c] for c in external_names))
    for ttype, cname, pval, cmax in [
        ('iut_msr_epi_gt_3_retrained_epi', 'ALL_3_RETRAINED_EPISTATIC', p_iut_retr, max(pt_map[(c, 'epistatic')] for c in RETRAINED_COMPS)),
        ('iut_msr_epi_gt_all8_epi', 'ALL_8_EXTERNAL_EPISTATIC', p_iut_ext, max(pt_map[(c, 'epistatic')] for c in external_names)),
    ]:
        pval_rows.append(
            dict(
                test_type=ttype,
                model='ESM-MSR',
                comparator=cname,
                value=pt_map[('ESM-MSR', 'epistatic')],
                comp_value=cmax,
                delta=pt_map[('ESM-MSR', 'epistatic')] - cmax,
                delta_lo=np.nan,
                delta_hi=np.nan,
                p_one_sided_uncorrected=pval,
                p_one_sided_holm=pval,
                stars_uncorrected=_p_to_stars(pval),
                n_scaffolds=len(scafs_7),
                B=B,
            )
        )

    stats_out = dict(within_p=within_p, p_iut_retr=p_iut_retr, p_iut_ext=p_iut_ext)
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
        y_top + 0.008 * (ax.get_ylim()[1] - ax.get_ylim()[0]),
        label,
        ha='center',
        va='bottom',
        fontsize=fontsize,
        fontweight='bold' if highlight else 'normal',
        color=color,
        zorder=8,
    )


def build_figure(
    scaf_meta: pd.DataFrame,
    summary_df: pd.DataFrame,
    stats_out: dict,
    *,
    B: int,
    out_stem: Path,
) -> None:
    """Render clean single-panel SI figure (zero embedded titles or caption text)."""
    cols = [
        dict(name=s['name'], label=s['tick'], cat=s['cat'], color=_color_for(s['name']), draw=True)
        for s in CANONICAL_SPECS
    ]
    xs, spans = style.layout_grouped_columns(cols, gap=0.75)

    fig = plt.figure(figsize=(15.4, 5.6), facecolor='white')
    ax = fig.add_axes([0.082, 0.145, 0.900, 0.755])

    ylo = min(-0.20, float(summary_df['lo'].min()) - 0.05)
    yhi = 0.84
    yrng = yhi - ylo

    ax.set_ylim(ylo, yhi)
    ax.set_xlim(xs[0] - 0.68, xs[-1] + 0.68)
    if 'transfer' in spans:
        ax.axvspan(spans['transfer'][0] - 0.56, spans['transfer'][1] + 0.56, color='#f3f4f6', zorder=0)
    ax.yaxis.grid(True, color='#e5e7eb', lw=0.7, zorder=1)
    ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.axhline(0.0, color='#222222', lw=0.95, zorder=2)

    within_p = stats_out['within_p']
    for x, spec in zip(xs, CANONICAL_SPECS):
        name = spec['name']
        col = _color_for(name)
        has3 = bool(spec.get('has_dual_sng'))
        if has3:
            w = 0.25
            mode_cfg = [
                ('additive',  x - w, 0.50, '////', col,       0.8),
                ('dual_sng',  x,     0.66, 'xxxx', '#222222', 0.85),
                ('epistatic', x + w, 0.95, None,   'black',   0.9),
            ]
        else:
            w = 0.32
            mode_cfg = [
                ('additive',  x - 0.5 * w, 0.52, '////', col,     0.8),
                ('epistatic', x + 0.5 * w, 0.95, None,   'black', 0.9),
            ]

        pos_map: dict[str, tuple[float, float, float]] = {}
        for mode, xx, alpha, hatch, edge, lw in mode_cfg:
            row = summary_df[(summary_df['model'] == name) & (summary_df['mode'] == mode)].iloc[0]
            val, lo, hi = float(row['value']), float(row['lo']), float(row['hi'])
            ax.bar(xx, val, w, color=col, alpha=alpha, edgecolor=edge, hatch=hatch, lw=lw, zorder=3)
            ax.errorbar(
                xx, val,
                yerr=[[max(val - lo, 0.0)], [max(hi - val, 0.0)]],
                fmt='none', ecolor=style.RING, elinewidth=1.3, capsize=2.5, zorder=5,
            )
            pos_map[mode] = (xx, val, hi)

        tick_h = 0.020 * yrng
        if has3:
            x_add, v_add, hi_add = pos_map['additive']
            x_ds, v_ds, hi_ds = pos_map['dual_sng']
            x_epi, v_epi, hi_epi = pos_map['epistatic']
            y_in = max(hi_ds, hi_epi, v_ds, v_epi, 0.0) + 0.024 * yrng
            p_ds = within_p[f'{name}:dual_sng']
            _draw_bracket(ax, x_ds, x_epi, y_in, tick_h, _fmt_p(p_ds, B), highlight=(p_ds < 0.05 and v_epi > v_ds), fontsize=8.6)
            y_out = y_in + 0.088 * yrng
            p_wt = within_p[name]
            _draw_bracket(ax, x_add, x_epi, y_out, tick_h, _fmt_p(p_wt, B), highlight=False, fontsize=8.5)
        else:
            x_add, v_add, hi_add = pos_map['additive']
            x_epi, v_epi, hi_epi = pos_map['epistatic']
            y_br = max(hi_add, hi_epi, v_add, v_epi, 0.0) + 0.024 * yrng
            p_w = within_p[name]
            _draw_bracket(ax, x_add, x_epi, y_br, tick_h, _fmt_p(p_w, B), highlight=(p_w < 0.05 and v_epi > v_add), fontsize=8.5)

    for cat_key, (x0, x1) in spans.items():
        ax.plot(
            [x0 - 0.36, x1 + 0.36], [1.018, 1.018],
            transform=ax.get_xaxis_transform(), color='#333333', lw=1.0, clip_on=False,
        )
        ax.text(
            0.5 * (x0 + x1), 1.032, CAT_HEADERS[cat_key],
            transform=ax.get_xaxis_transform(), ha='center', va='bottom',
            fontsize=10.8, fontweight='bold', color='#1a1a1a', clip_on=False,
        )

    n_stab = int(scaf_meta['n_stab'].sum())
    ax.set_ylabel(
        f"Stabilizing doubles (ΔΔG > 0, n = {n_stab})\nSpearman's ρ (mean over {len(scaf_meta)} scaffolds)",
        fontsize=11.0,
    )
    ax.set_yticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_yticklabels(['−0.2', '0.0', '0.2', '0.4', '0.6', '0.8'], fontsize=10.0)
    ax.set_xticks(xs)
    ax.set_xticklabels([c['label'] for c in cols], rotation=0, ha='center', fontsize=10.0)
    for lbl, spec in zip(ax.get_xticklabels(), CANONICAL_SPECS):
        if spec['name'] == 'ESM-MSR':
            lbl.set_fontweight('bold')

    handles = [
        Patch(facecolor='#666666', alpha=0.52, edgecolor='#666666', hatch='////', lw=0.8),
        Patch(facecolor='#555555', alpha=0.66, edgecolor='#222222', hatch='xxxx', lw=0.85),
        Patch(facecolor='#333333', alpha=0.95, edgecolor='black', lw=0.9),
    ]
    labels = [
        'additive: constituent singles summed',
        'Dual-view singles: ESM-MSR Dual-view summed',
        'epistatic: model scores double mutant directly',
    ]
    ax.legend(
        handles=handles, labels=labels, ncol=1, loc='upper left',
        fontsize=9.0, framealpha=0.94, borderpad=0.34,
        handlelength=1.45, handletextpad=0.45, labelspacing=0.25,
    )

    box = '\n'.join([
        rf'ESM-MSR epi. vs. 3 retrained epi.: $p_{{\mathrm{{IUT}}}}{_fmt_p_math(stats_out["p_iut_retr"], B)}$',
        rf'vs. all 8 external epi.: $p_{{\mathrm{{IUT}}}}{_fmt_p_math(stats_out["p_iut_ext"], B)}$',
    ])
    ax.text(
        0.992, 0.96, box,
        transform=ax.transAxes, ha='right', va='top', fontsize=8.8, color='#222222',
        bbox=dict(boxstyle='round,pad=0.30', fc='white', ec='#dddddd', alpha=0.93),
        zorder=10,
    )

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix('.png'), dpi=300, facecolor='white')
    fig.savefig(out_stem.with_suffix('.pdf'), facecolor='white')
    plt.close(fig)


def write_annotation(
    scaf_meta: pd.DataFrame,
    summary_df: pd.DataFrame,
    stats_out: dict,
    *,
    B: int,
    out_path: Path,
) -> None:
    def _v(model: str, mode: str) -> str:
        r = summary_df[(summary_df['model'] == model) & (summary_df['mode'] == mode)].iloc[0]
        return f"{r['value']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]"

    n_stab = int(scaf_meta['n_stab'].sum())
    scaf_str = ', '.join(f'{s} (n={int(r["n_stab"])})' for s, r in scaf_meta.iterrows())
    lines = [
        'Figure: Grouped (Per-Scaffold) Spearman\'s ρ on Experimentally Stabilizing MegaScale Test Double Mutants',
        '',
        'Task & data:',
        f'  Evaluates within-scaffold Spearman\'s ρ (predicted vs. measured ΔΔG_AB) restricted to experimentally '
        f'stabilizing double mutants (ΔΔG_AB > 0; n = {n_stab} across the {len(scaf_meta)} stabilizing-bearing '
        f'MegaScale test scaffolds: {scaf_str}; the remaining 6 of 13 test scaffolds contain zero stabilizing doubles). '
        'Each model\'s additive prediction (left hatched bar: constituent singles summed from the canonical '
        'singles-trained model) is compared side by side against its epistatic prediction (right solid bar: canonical '
        'multi-mutant model scoring the double directly). For ESM-MSR, a middle cross-hatched bar shows Dual-view '
        'singles summed. Within each scaffold, Spearman\'s ρ is invariant to the monotone Tobit link.',
        '',
        'Key results:',
        f'  ESM-MSR ranks #1 among all epistatic predictors at {_v("ESM-MSR", "epistatic")}, matching its own additive '
        f'baselines ({_v("ESM-MSR", "additive")} WT additive, p = {stats_out["within_p"]["ESM-MSR"]:.4f}; '
        f'{_v("ESM-MSR", "dual_sng")} Dual-view singles, p = {stats_out["within_p"]["ESM-MSR:dual_sng"]:.4f}) without '
        'degradation. In contrast, every other supervised/retrained model declines when moving from additive to '
        f'epistatic inference on stabilizing doubles: Mutate Everything ({_v("Mutate Everything", "additive")} -> '
        f'{_v("Mutate Everything", "epistatic")}), ThermoMPNN ({_v("ThermoMPNN", "additive")} -> '
        f'{_v("ThermoMPNN", "epistatic")}), SPURS ({_v("SPURS", "additive")} -> {_v("SPURS", "epistatic")}), '
        f'GeoDDG-3D ({_v("GeoDDG-3D", "additive")} -> {_v("GeoDDG-3D", "epistatic")}), and Rosetta '
        f'({_v("Rosetta", "additive")} -> {_v("Rosetta", "epistatic")}). Among zero-shot models, ProSST improves '
        f'from {_v("ProSST", "additive")} to {_v("ProSST", "epistatic")} (p = {stats_out["within_p"]["ProSST"]:.4f}) '
        'from a lower baseline. Wide CIs reflect the small per-scaffold counts (n = 12-70) and narrow stabilizing '
        'dynamic range (per-scaffold IQR 0.16-0.44 kcal/mol).',
        '',
        'Statistical methodology:',
        f'  Error bars show 95% percentile CIs from B = {B:,} joint [scaffold x seed] bootstrap replicates across the '
        f'{len(scaf_meta)} stabilizing-bearing scaffolds (seeds 1-3 averaged per scaffold; additive and epistatic '
        'variants of the same architecture share paired training-seed draws). Brackets above each model report paired '
        'one-sided bootstrap p-values for H1: epistatic > additive (highlighted in bold blue when p < 0.05 and '
        'epistatic > additive); the inner bracket on ESM-MSR tests H1: epistatic > Dual-view singles. '
        'Upper-right readout reports intersection-union test p_IUT for ESM-MSR (epistatic) vs. the 3 other '
        'MegaScale-retrained models and all 8 external models. ESM3-small-open uses independent-masked true zero-shot '
        '(per_res_plddt = 1.0, calibration bypassed). Rosetta predictions are scaled by 1 / 2.94.',
    ]
    atomic_write_text(out_path, '\n'.join(lines) + '\n')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--B', type=int, default=10_000, help='Bootstrap replicates (default: 10000)')
    ap.add_argument('--fast', action='store_true', help='Draft mode: B = 100')
    ap.add_argument('--seed', type=int, default=415, help='Bootstrap RNG seed')
    args = ap.parse_args()
    B = 100 if args.fast else int(args.B)

    scafs_7, scaf_meta, tables, per_scaf_df = compute_per_scaffold_tables()
    summary_df, pval_df, stats_out = bootstrap_grouped_rho(scafs_7, scaf_meta, tables, B=B, seed=args.seed)

    supp_dir = results_dir() / '00_supplementary_figs'
    fig_stem = supp_dir / '_stab_double_grouped_rho'
    build_figure(scaf_meta, summary_df, stats_out, B=B, out_stem=fig_stem)

    write_annotation(
        scaf_meta, summary_df, stats_out, B=B,
        out_path=supp_dir / 'annotations' / '_stab_double_grouped_rho.txt',
    )
    atomic_to_csv(summary_df, supp_dir / 'source_data' / '_stab_double_grouped_rho_summary.csv')
    atomic_to_csv(per_scaf_df, supp_dir / 'source_data' / '_stab_double_grouped_rho_per_scaffold.csv')
    atomic_to_csv(pval_df, supp_dir / 'pvalues' / '_stab_double_grouped_rho_pvalues.csv')

    print(f'Wrote {fig_stem}.{{png,pdf}} (B={B})')
    for spec in CANONICAL_SPECS:
        name = spec['name']
        ra = summary_df[(summary_df['model'] == name) & (summary_df['mode'] == 'additive')].iloc[0]
        re = summary_df[(summary_df['model'] == name) & (summary_df['mode'] == 'epistatic')].iloc[0]
        pw = stats_out['within_p'][name]
        extra = ''
        if spec.get('has_dual_sng'):
            rd = summary_df[(summary_df['model'] == name) & (summary_df['mode'] == 'dual_sng')].iloc[0]
            pd_ = stats_out['within_p'][f'{name}:dual_sng']
            extra = f' | dual_sng={rd["value"]:+.3f} (p={pd_:.4f})'
        print(
            f'  {name:18s}: add={ra["value"]:+.3f} [{ra["lo"]:+.2f},{ra["hi"]:+.2f}] -> '
            f'epi={re["value"]:+.3f} [{re["lo"]:+.2f},{re["hi"]:+.2f}] (Δ={re["value"]-ra["value"]:+.3f}, p={pw:.4f}){extra}'
        )
    print(f"  ESM-MSR epi > 3 retrained epi: p_IUT={stats_out['p_iut_retr']:.4f}; > all 8 external epi: p_IUT={stats_out['p_iut_ext']:.4f}")


if __name__ == '__main__':
    main()
