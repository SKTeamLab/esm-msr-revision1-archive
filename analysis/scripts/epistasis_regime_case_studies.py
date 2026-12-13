#!/usr/bin/env python3
"""Supplementary Figures — Three Epistasis-Regime Case Studies Across All Main-Text Models.

Generates three style-matched a/b figures spanning the global diminishing-returns to
specific-interaction spectrum across the 43 complete test site-pair blocks (n = 12,455
doubles, 13 domains) of the Homology-Restricted MegaScale test set:
  1. Most specific-interaction-dominated block: 2L09 T5-E7 (49.7% specific, 5.7% global; n = 359)
  2. Most global diminishing-returns-dominated block: 3DKM R15-T36 (77.4% global, 13.6% specific; n = 204)
  3. Representative median block: 1GYZ V9-F19 (43.1% global vs. median 43.2%; 18.3% specific vs.
     median 18.2%; n = 340)

Each figure has two panels:
  - a. 3-step measured decomposition (shared kcal/mol colorbar across all 3 columns so subtraction
       is visually 1:1): (1) Measured raw delta_ddG, (2) 1D global diminishing-returns curve
       f(dG_add), and (3) Measured double-centered specific residual R_ab.
  - b. Double-centered specific residual R_ab across Ground Truth and all 9 main-text epistasis
       models in a 2x5 grid:
         Row 1: Ground Truth, ESM-MSR, Mutate Everything, ThermoMPNN, SPURS
         Row 2: ESM3-small-open, ProteinMPNN, ProSST, GeoDDG-3D, Rosetta
       All 7 kcal/mol panels (Ground Truth, all 4 transfer models, GeoDDG-3D, Rosetta) share a
       common physical kcal/mol colorbar; the 3 uncalibrated zero-shot panels (ESM3-small-open,
       ProteinMPNN, ProSST) use symmetric own +/-3 SD scaling (explicitly labeled).

Outputs:
  - analysis/results/00_supplementary_figs/_epi_case_1_specific_2L09_T5_E7.{png,pdf}
  - analysis/results/00_supplementary_figs/_epi_case_2_global_3DKM_R15_T36.{png,pdf}
  - analysis/results/00_supplementary_figs/_epi_case_3_median_1GYZ_V9_F19.{png,pdf}
  - analysis/results/00_supplementary_figs/annotations/_epi_case_*.txt
  - analysis/results/01_megascale/epistasis/floor_compression/epistasis_regime_case_studies_summary.csv
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

_SCRIPT_DIR = Path(__file__).resolve().parent
_ANALYSIS_DIR = _SCRIPT_DIR.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
for _p in (str(_REPO_ROOT / 'src'), str(_ANALYSIS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from esm_msr import epi_metrics as E
from msr_analysis import style
from msr_analysis.data import load_frame
from msr_analysis.paths import (
    SUPPLEMENTARY_FIGS_DIR,
    atomic_to_csv,
    atomic_write_text,
    results_dir,
)


CASE_SPECS = [
    dict(
        stem='_epi_case_1_specific_2L09_T5_E7',
        code='2L09', pos1=5, pos2=7, wt1='T', wt2='E',
        regime='Most specific-interaction–dominated site pair (rank 1/43 by % specific)',
        v_a=1.0,
        v_b=0.75,
    ),
    dict(
        stem='_epi_case_2_global_3DKM_R15_T36',
        code='3DKM', pos1=15, pos2=36, wt1='R', wt2='T',
        regime='Most global diminishing-returns–dominated site pair (rank 1/43 by % global)',
        v_a=2.2,
        v_b=0.85,
    ),
    dict(
        stem='_epi_case_3_median_1GYZ_V9_F19',
        code='1GYZ', pos1=9, pos2=19, wt1='V', wt2='F',
        regime='Representative median site pair (closest of 43 blocks to 2D median: 43.2% global, 18.2% specific)',
        v_a=2.2,
        v_b=1.10,
    ),
]

# Panel b 2x5 roster: Ground Truth + ESM-MSR immediately adjacent + other transfer methods on Row 1;
# Zero-shot (3) + Supervised (2) on Row 2.
PANEL_B_MODELS = [
    # Row 1: Measured + all 4 transfer-learned models
    ('Ground Truth',      'measured',      'Measured',   True,  ''),
    ('ESM-MSR',           'msrp0:epi',     'Transfer',   True,  ''),
    ('Mutate Everything', 'me2:epi',       'Transfer',   True,  ''),
    ('ThermoMPNN',        'tmpnnd:epi',    'Transfer',   True,  ''),
    ('SPURS',             'spursm:epi',    'Transfer',   True,  ''),
    # Row 2: Zero-shot (uncalibrated) + Supervised
    ('ESM3-small-open',   'msrrel@0:epi',  'Zero-shot',  False, 'log-odds (±3σ)'),
    ('ProteinMPNN',       'pmpnn:epi',     'Zero-shot',  False, 'log-odds (±3σ)'),
    ('ProSST',            'prosst:epi',    'Zero-shot',  False, 'log-lik. (±3σ)'),
    ('GeoDDG-3D',         'geoddg:epi',    'Supervised', True,  ''),
    ('Rosetta',           'rosetta:epi',   'Supervised', True,  ''),
]


def _double_center(M: pd.DataFrame) -> pd.DataFrame:
    vals = M.to_numpy(dtype=float)
    grand = float(np.nanmean(vals))
    rm = np.nanmean(vals, axis=1, keepdims=True)
    cm = np.nanmean(vals, axis=0, keepdims=True)
    return pd.DataFrame(vals - rm - cm + grand, index=M.index, columns=M.columns)


def main() -> int:
    fr = load_frame('tsuboyama_capped_test')
    sp = fr.spine

    # Canonical uncensored singles + uncensored doubles (n = 12,455)
    s_df = sp[(sp['n_mut'] == 1) & (sp['cens'] == 0) & np.isfinite(sp['y'])].copy()
    s_meas = {(str(c), str(m)): float(y) for c, m, y in zip(s_df['code'], s_df['mut'], s_df['y'])}

    d_mask = (sp['n_mut'] == 2) & (sp['cens'] == 0) & np.isfinite(sp['dddG_ML']) & np.isfinite(sp['ddG_additive_ML'])
    idx_d = np.flatnonzero(d_mask)

    keep_idx, p1s, p2s, a1s, a2s, yas, ybs = [], [], [], [], [], [], []
    for i in idx_d:
        c = str(sp['code'].iat[i])
        m1, m2 = str(sp['mut'].iat[i]).split(':')
        ya = s_meas.get((c, m1))
        yb = s_meas.get((c, m2))
        if ya is None or yb is None:
            continue
        keep_idx.append(i)
        p1s.append(int(re.search(r'\d+', m1).group()))
        p2s.append(int(re.search(r'\d+', m2).group()))
        a1s.append(m1[-1])
        a2s.append(m2[-1])
        yas.append(ya)
        ybs.append(yb)

    keep_idx = np.asarray(keep_idx, dtype=int)
    sub = sp.iloc[keep_idx][['code', 'dG_wt', 'ddG_additive_ML', 'dddG_ML']].copy().reset_index(drop=True)
    sub['p1'] = p1s
    sub['p2'] = p2s
    sub['a1'] = a1s
    sub['a2'] = a2s
    sub['ya'] = yas
    sub['yb'] = ybs
    sub['x_exp'] = sub['dG_wt'].to_numpy(float) + sub['ddG_additive_ML'].to_numpy(float)
    sub['glob_exp'] = E.smooth_on(sub['x_exp'].to_numpy(float), sub['dddG_ML'].to_numpy(float), nbins=25)

    for _disp, key, _grp, _cal, _tag in PANEL_B_MODELS:
        if key == 'measured':
            continue
        sub[key] = np.mean(fr.preds[key], axis=0)[keep_idx]

    n_tot_all = len(sub)
    print(f'Loaded canonical MegaScale test doubles: n = {n_tot_all:,}')

    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#f0f0f0')

    SUPPLEMENTARY_FIGS_DIR.mkdir(parents=True, exist_ok=True)
    ann_dir = SUPPLEMENTARY_FIGS_DIR / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []

    for spec in CASE_SPECS:
        code, p1, p2 = spec['code'], spec['pos1'], spec['pos2']
        pair_lbl = f'{code} {spec["wt1"]}{p1}–{spec["wt2"]}{p2}'
        g = sub[(sub['code'] == code) & (sub['p1'] == p1) & (sub['p2'] == p2)].copy()
        n_b = len(g)

        # Sort rows by single-mutant ddG_A and columns by ddG_B
        ord_a = g.groupby('a1')['ya'].mean().sort_values(ascending=True).index.tolist()
        ord_b = g.groupby('a2')['yb'].mean().sort_values(ascending=True).index.tolist()

        M_raw = g.pivot(index='a1', columns='a2', values='dddG_ML').reindex(index=ord_a, columns=ord_b)
        M_glb = g.pivot(index='a1', columns='a2', values='glob_exp').reindex(index=ord_a, columns=ord_b)
        dc_exp = _double_center(M_raw - M_glb)

        y_vec = g['dddG_ML'].to_numpy(float)
        var_tot = float(np.var(y_vec))
        var_glob = max(0.0, var_tot - float(np.var(y_vec - g['glob_exp'].to_numpy(float))))
        var_spec = float(np.nanvar(dc_exp.to_numpy(float)))
        pct_glob = 100.0 * var_glob / var_tot
        pct_spec = 100.0 * var_spec / var_tot

        # Build clean a/b figure (no embedded suptitle or caption)
        fig = plt.figure(figsize=(14.4, 10.6), facecolor='white')

        # Panel a (top row): 3 equal square heatmaps + shared colorbar, centered horizontally
        gs_a = GridSpec(
            1, 4, figure=fig,
            left=0.145, right=0.875, top=0.942, bottom=0.615,
            width_ratios=[1.0, 1.0, 1.0, 0.055],
            wspace=0.15,
        )
        a_titles = [
            f'{pair_lbl}: Measured raw\n' + r'$\delta\Delta\Delta G$',
            'Global diminishing-returns\n' + r'$\hat{f}(\Delta G_{\mathrm{add}})$',
            'Measured specific residual\n' + r'$R_{ab}$ (double-centered)',
        ]
        v_a = spec['v_a']
        im_a = None
        for ci, (mat, ttl) in enumerate(zip((M_raw, M_glb, dc_exp), a_titles)):
            ax = fig.add_subplot(gs_a[0, ci])
            im_a = ax.imshow(
                mat.to_numpy(float), origin='lower', cmap=cmap,
                vmin=-v_a, vmax=v_a, aspect='equal', interpolation='nearest',
            )
            ax.set_xticks(np.arange(len(mat.columns)))
            ax.set_xticklabels(mat.columns, fontsize=6.6)
            ax.set_yticks(np.arange(len(mat.index)))
            if ci == 0:
                ax.set_yticklabels(mat.index, fontsize=6.6)
                ax.set_ylabel(r'Site A (sorted by $\Delta\Delta G_A$ $\rightarrow$)', fontsize=8.8)
                ax.text(
                    0.03, 0.96,
                    f'n = {n_b}\nGlobal: {pct_glob:.1f}%\nSpec.: {pct_spec:.1f}%',
                    transform=ax.transAxes, ha='left', va='top', fontsize=7.6, fontweight='semibold',
                    bbox=dict(boxstyle='round,pad=0.22', fc='white', ec='#bbbbbb', alpha=0.92),
                )
            else:
                ax.set_yticklabels([])
            ax.set_xlabel(r'Site B (sorted by $\Delta\Delta G_B$ $\rightarrow$)', fontsize=8.2)
            ax.set_title(ttl, fontsize=9.5, fontweight='bold', pad=7)

        cax_a = fig.add_subplot(gs_a[0, 3])
        cb_a = fig.colorbar(im_a, cax=cax_a)
        cb_a.set_label(f'Epistasis / residual\n(kcal/mol; ±{v_a:.1f})', fontsize=8.4)
        cb_a.ax.tick_params(labelsize=8.0)

        # Panel b (bottom 2x5 grid): Ground Truth + all 9 main-text models + shared kcal/mol colorbar
        gs_b = GridSpec(
            2, 6, figure=fig,
            left=0.055, right=0.955, top=0.515, bottom=0.052,
            width_ratios=[1.0, 1.0, 1.0, 1.0, 1.0, 0.065],
            wspace=0.13, hspace=0.24,
        )
        v_b = spec['v_b']
        im_b_cal = None
        dc_e_arr = dc_exp.to_numpy(float)

        model_notes = []
        for idx, (disp, key, grp, is_kcal, scale_tag) in enumerate(PANEL_B_MODELS):
            ri, ci = divmod(idx, 5)
            ax = fig.add_subplot(gs_b[ri, ci])
            if key == 'measured':
                mat_b = dc_exp
                rho_c = np.nan
            else:
                M_p = g.pivot(index='a1', columns='a2', values=key).reindex(index=ord_a, columns=ord_b)
                mat_b = _double_center(M_p)
                arr_p = mat_b.to_numpy(float)
                ok = np.isfinite(dc_e_arr) & np.isfinite(arr_p)
                rho_c = float(spearmanr(dc_e_arr[ok], arr_p[ok])[0]) if np.ptp(arr_p[ok]) > 1e-12 else 0.0
                sd_p = float(np.std(arr_p[ok]))
                summary_rows.append(dict(
                    case=spec['stem'], pair=pair_lbl, n=n_b,
                    pct_glob=pct_glob, pct_spec=pct_spec,
                    model=disp, group=grp, rho_cell=rho_c, sd_pred_spec=sd_p,
                    sd_meas_spec=float(np.sqrt(var_spec)),
                ))
                model_notes.append(f'{disp} ({rho_c:+.2f})')

            arr_b = mat_b.to_numpy(float)
            if is_kcal:
                vl = v_b
            else:
                sd_nz = float(np.nanstd(arr_b))
                vl = max(3.0 * sd_nz, 1e-3)

            im = ax.imshow(
                arr_b, origin='lower', cmap=cmap,
                vmin=-vl, vmax=vl, aspect='equal', interpolation='nearest',
            )
            if is_kcal:
                im_b_cal = im

            ax.set_xticks(np.arange(len(mat_b.columns)))
            ax.set_xticklabels(mat_b.columns, fontsize=5.8)
            ax.set_yticks(np.arange(len(mat_b.index)))
            if ci == 0:
                ax.set_yticklabels(mat_b.index, fontsize=5.8)
                ax.set_ylabel(r'Site A ($\Delta\Delta G_A$ $\rightarrow$)', fontsize=8.0)
            else:
                ax.set_yticklabels([])
            if ri == 1:
                ax.set_xlabel(r'Site B ($\Delta\Delta G_B$ $\rightarrow$)', fontsize=7.8)

            # Visual frame emphasis on Ground Truth (slate) and ESM-MSR (dark navy)
            if key == 'measured':
                for spn in ax.spines.values():
                    spn.set_edgecolor('#111111')
                    spn.set_linewidth(1.8)
            elif key == 'msrp0:epi':
                for spn in ax.spines.values():
                    spn.set_edgecolor('#1d4ed8')
                    spn.set_linewidth(1.8)

            ax.set_title(disp, fontsize=9.3, fontweight='bold', pad=5.5,
                         color='#1d4ed8' if key == 'msrp0:epi' else '#111111')

            # Subtle group badge (top-left)
            ax.text(
                0.03, 0.97, grp,
                transform=ax.transAxes, ha='left', va='top', fontsize=6.6, color='#444444',
                bbox=dict(boxstyle='round,pad=0.16', fc='white', ec='none', alpha=0.84),
            )
            if key != 'measured':
                ax.text(
                    0.97, 0.03, rf'$\rho_{{\mathrm{{cell}}}} = {rho_c:+.2f}$',
                    transform=ax.transAxes, ha='right', va='bottom', fontsize=7.2,
                    fontweight='bold' if key == 'msrp0:epi' else 'semibold',
                    color='#1d4ed8' if key == 'msrp0:epi' else '#111111',
                    bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='#cccccc', alpha=0.90),
                )
            if scale_tag:
                ax.text(
                    0.03, 0.03, scale_tag,
                    transform=ax.transAxes, ha='left', va='bottom', fontsize=6.3, color='#555555',
                    bbox=dict(boxstyle='round,pad=0.14', fc='white', ec='none', alpha=0.82),
                )

        cax_b = fig.add_subplot(gs_b[:, 5])
        cb_b = fig.colorbar(im_b_cal, cax=cax_b)
        cb_b.set_label(f'Specific residual $R_{{ab}}$\n(kcal/mol; ±{v_b:.2f}, calibrated models)', fontsize=8.6)
        cb_b.ax.tick_params(labelsize=8.0)

        fig.canvas.draw()
        fig.text(0.012, 0.968, 'a', ha='left', va='top', fontsize=18, fontweight='bold')
        fig.text(0.012, 0.545, 'b', ha='left', va='top', fontsize=18, fontweight='bold')

        supp_stem = SUPPLEMENTARY_FIGS_DIR / spec['stem']
        style.save(fig, supp_stem)

        ann_txt = f"""Supplementary Figure — Epistasis Decomposition & All-Model Specific Residual Comparison ({pair_lbl})
====================================================================================================

Case study: {spec['regime']} across the 43 complete test site-pair blocks (n = {n_tot_all:,} doubles,
13 domains) of the Homology-Restricted MegaScale test set. Block statistics for {pair_lbl}:
n = {n_b} uncensored doubles with both constituent singles uncensored; global diminishing-returns
variance share = {pct_glob:.1f}%; double-centered specific residual variance share = {pct_spec:.1f}%.

  - a. Measured 3-step decomposition on a single shared color scale (±{v_a:.1f} kcal/mol), with rows
       sorted by single-mutant ΔΔG_A and columns by ΔΔG_B so ΔG_add increases along the diagonal:
       (1) measured raw δΔΔG, (2) 1D global diminishing-returns curve f(ΔG_add) fitted across all
       12,455 test doubles, and (3) measured double-centered specific residual R_ab after subtracting
       f(ΔG_add) and row/column marginals.
  - b. Double-centered specific residual R_ab across Ground Truth and all 9 main-text epistasis models
       in a 2x5 layout placing ESM-MSR immediately adjacent to Ground Truth and grouping all four
       transfer-learned models on Row 1 (Ground Truth, ESM-MSR, Mutate Everything, ThermoMPNN, SPURS),
       followed by zero-shot and supervised models on Row 2 (ESM3-small-open, ProteinMPNN, ProSST,
       GeoDDG-3D, Rosetta). Calibrated kcal/mol models (Ground Truth, all 4 transfer models, GeoDDG-3D,
       Rosetta [scaled by 1/2.94]) share a common ±{v_b:.2f} kcal/mol colorbar; uncalibrated zero-shot
       models (ESM3-small-open, ProteinMPNN, ProSST) use symmetric own ±3 SD scaling.
       Per-model Spearman's ρ_cell on {pair_lbl}: {', '.join(model_notes)}.
"""
        atomic_write_text(ann_dir / f'{spec["stem"]}.txt', ann_txt)
        print(f'Saved {supp_stem}.{{png,pdf}} ({pair_lbl}: glob={pct_glob:.1f}%, spec={pct_spec:.1f}%)')

    out_local = results_dir('megascale', split='capped') / 'epistasis' / 'floor_compression'
    out_local.mkdir(parents=True, exist_ok=True)
    atomic_to_csv(
        pd.DataFrame(summary_rows),
        out_local / 'epistasis_regime_case_studies_summary.csv',
        index=False,
        float_format='%.5f',
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
