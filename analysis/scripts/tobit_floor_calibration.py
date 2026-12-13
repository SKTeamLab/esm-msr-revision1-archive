#!/usr/bin/env python3
"""Supplementary Figure — Empirical Calibration of the ESM-MSR Tobit Floor Parameters.

Evaluates the lower-tail cumulative numeric mean, SD, and floor-pathology shares of
measured stability dG_ML as a function of upper threshold tau on additive stability
expectation dG_add = dG_wt + ddG_A + ddG_B <= tau across all 52,575 Homology-Restricted
MegaScale training doubles with finite dG_add (cache_c6_ready, splits_oct06_capped train
split).

At tau = -3.0 kcal/mol (n_all = 1,434; n_num = 806; 43.8% tagged <-1; 56.2% numeric with
spurious positive epistasis delta_ddG > 2 kcal/mol), the cumulative numeric mean
(-0.1385 kcal/mol) and SD (0.5069 kcal/mol) sit directly at the knee of the
unfolded-state floor plateau and directly yield ESM-MSR's Tobit floor parameters
(mu_f = -0.14, sigma_f = 0.50 kcal/mol).

Outputs:
  - analysis/results/00_supplementary_figs/_tobit_floor_calibration.{png,pdf}
  - analysis/results/00_supplementary_figs/annotations/_tobit_floor_calibration.txt
  - analysis/results/01_megascale/epistasis/floor_compression/tobit_floor_calibration_cdf.csv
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

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_SCRIPT_DIR = Path(__file__).resolve().parent
_ANALYSIS_DIR = _SCRIPT_DIR.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
for _p in (str(_REPO_ROOT / 'src'), str(_ANALYSIS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis import style
from msr_analysis.paths import (
    DATA_DIR,
    MSR_ROOT,
    SUPPLEMENTARY_FIGS_DIR,
    atomic_to_csv,
    atomic_write_text,
    results_dir,
)


ANNOTATION_TEXT = """Supplementary Figure — Empirical Calibration of the ESM-MSR Tobit Unfolded Floor
================================================================================

Shows the cumulative (from lower) numeric mean, numeric standard deviation, uncensored
floor-epistasis share (δΔΔG > 2 kcal/mol), and lower-range censoring rate (< -1 kcal/mol)
of measured cDNA proteolysis stability (ΔG_ML) as a function of an upper threshold τ on
the additive stability expectation ΔG_add = ΔG_wt + ΔΔG_A + ΔΔG_B <= τ across all 52,575
Homology-Restricted MegaScale training double mutants with finite ΔG_add
(splits_oct06_capped train split, cache_c6_ready). No validation or test libraries are
used.

  - a. Cumulative numeric mean E[ΔG_ML | numeric, ΔG_add <= τ] (+/- 1.96 SE shaded).
       Below τ = -3.0 kcal/mol, the mean stays flat along the unfolded-state floor
       plateau near -0.14 kcal/mol; at τ = -3.0 kcal/mol (n_num = 806 numeric readings
       out of n_all = 1,434 doubles), the cumulative numeric mean is -0.1385 kcal/mol,
       directly matching ESM-MSR's Tobit floor mean μ_f = -0.14 kcal/mol (red dashed
       line) right at the inflection point before folded variants raise the mean linearly.
  - b. Cumulative numeric SD SD(ΔG_ML | numeric, ΔG_add <= τ) (+/- 1.96 approximate SE
       shaded). The SD settles onto a flat minimum plateau of ~0.50-0.51 kcal/mol across
       τ in [-3.0, -2.0] before climbing as folded variants enter; at τ = -3.0 kcal/mol,
       the cumulative numeric SD is 0.5069 kcal/mol, directly matching ESM-MSR's Tobit
       floor spread σ_f = 0.50 kcal/mol (red dashed line).
  - c. Cumulative share (% of all doubles with ΔG_add <= τ) that are either uncensored
       numeric readings with large apparent positive epistasis
       (δΔΔG = ΔG_ML - ΔG_add > 2 kcal/mol, blue solid line) or explicitly range-tagged
       below the assay lower bound (< -1 kcal/mol, orange dash-dot line). At
       τ = -3.0 kcal/mol, 43.8% (628/1,434) of doubles are tagged < -1 while the
       remaining 56.2% (806/1,434) stay uncensored numeric and all carry δΔΔG > 2
       kcal/mol (peaking at 60.1% near τ = -2.5 kcal/mol). Because MegaScale's lower
       numeric cutoff is ΔG_ML >= -1.0 kcal/mol, every untagged numeric double with
       ΔG_add <= -3.0 kcal/mol necessarily satisfies δΔΔG >= +2.0 kcal/mol, so the two
       shares sum identically to 100% for τ <= -3.0 and quantify how more than half of
       deeply unfolded doubles leak into standard training as spurious > 2 kcal/mol
       positive epistasis clamped at the assay floor.
"""


def load_train_doubles(npz_path: Path | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if npz_path is not None and npz_path.exists():
        z = np.load(npz_path)
        return z['dG_add'], z['dG_meas'], z['cens']

    split_pkl = DATA_DIR / 'splits_oct06_capped.pkl'
    cache_dir = MSR_ROOT / 'cache_c6_ready'
    sp = pickle.load(open(split_pkl, 'rb'))
    train_stems = {n.replace('.pdb', '') for n in sp['train']}

    dG_add, dG_meas, cens = [], [], []
    for p in sorted(cache_dir.glob('*_ddG_ML_c6.pkl')):
        stem = p.name.replace('_ddG_ML_c6.pkl', '')
        if stem not in train_stems:
            continue
        obj = pickle.load(open(p, 'rb'))
        for it in obj['items']:
            if it.get('subset_type') != 'double':
                continue
            dg_wt = float(it.get('dG_wt', np.nan))
            ddg_add = float(it.get('ddG_additive', np.nan))
            if np.isfinite(dg_wt) and np.isfinite(ddg_add):
                dG_add.append(dg_wt + ddg_add)
                dG_meas.append(float(it.get('dG_meas', np.nan)))
                cens.append(int(it.get('cens', 0)))

    return (
        np.asarray(dG_add, dtype=float),
        np.asarray(dG_meas, dtype=float),
        np.asarray(cens, dtype=np.int8),
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--npz', type=Path, default=None, help='Optional pre-extracted train doubles .npz cache.')
    args = ap.parse_args()

    dG_add, dG_meas, cens = load_train_doubles(args.npz)
    is_num = (cens == 0) & np.isfinite(dG_meas)
    is_lo = (cens == -1)
    dddg = np.where(is_num, dG_meas - dG_add, np.nan)
    is_epi_gt2 = is_num & (dddg > 2.0)

    grid = np.linspace(-4.5, 3.0, 751)
    means = np.empty_like(grid)
    sds = np.empty_like(grid)
    ses = np.empty_like(grid)
    n_nums = np.empty(len(grid), dtype=int)
    n_alls = np.empty(len(grid), dtype=int)
    n_epis = np.empty(len(grid), dtype=int)
    frac_los = np.empty_like(grid)
    frac_epi_alls = np.empty_like(grid)
    frac_epi_nums = np.empty_like(grid)

    order = np.argsort(dG_add)
    a_s = dG_add[order]
    y_s = np.where(is_num[order], dG_meas[order], 0.0)
    m_num = is_num[order].astype(np.int64)
    m_lo = is_lo[order].astype(np.int64)
    m_epi = is_epi_gt2[order].astype(np.int64)

    c_num = np.cumsum(m_num)
    c_lo = np.cumsum(m_lo)
    c_epi = np.cumsum(m_epi)
    c_y = np.cumsum(y_s)
    c_y2 = np.cumsum(y_s * y_s)

    idx = np.searchsorted(a_s, grid, side='right') - 1
    for i, k in enumerate(idx):
        if k < 0 or c_num[k] < 2:
            means[i] = sds[i] = ses[i] = np.nan
            frac_los[i] = frac_epi_alls[i] = frac_epi_nums[i] = np.nan
            n_nums[i] = 0
            n_alls[i] = 0
            n_epis[i] = 0
            continue
        nn = int(c_num[k])
        nl = int(c_lo[k])
        ne = int(c_epi[k])
        mu = c_y[k] / nn
        var = max(0.0, c_y2[k] / nn - mu * mu)
        sd = np.sqrt(var)
        means[i] = mu
        sds[i] = sd
        ses[i] = sd / np.sqrt(nn)
        n_nums[i] = nn
        n_alls[i] = k + 1
        n_epis[i] = ne
        denom_all = nn + nl
        frac_los[i] = nl / denom_all if denom_all > 0 else np.nan
        frac_epi_alls[i] = ne / denom_all if denom_all > 0 else np.nan
        frac_epi_nums[i] = ne / nn

    m3 = dG_add <= -3.0
    y3 = dG_meas[m3 & is_num]
    mu3, sd3 = float(y3.mean()), float(y3.std())
    n3_num, n3_all = int(len(y3)), int(m3.sum())
    n3_lo = int((m3 & is_lo).sum())
    n3_epi = int((m3 & is_epi_gt2).sum())
    denom3 = n3_num + n3_lo
    flo3 = float(n3_lo / denom3)
    fepi3_all = float(n3_epi / denom3)
    print(
        f'Exact at tau = -3.0: n_all={n3_all}, n_num={n3_num}, '
        f'frac_lo={flo3:.3f}, frac_epi>2(all)={fepi3_all:.3f}, '
        f'mean={mu3:+.4f}, sd={sd3:.4f}'
    )

    # Clean 3-row stacked figure (no embedded title or caption per supplementary figure convention)
    fig, (ax_m, ax_s, ax_c) = plt.subplots(
        3, 1, figsize=(9.6, 8.3), sharex=True, facecolor='white',
        gridspec_kw={'height_ratios': [1.30, 1.20, 1.05], 'hspace': 0.12},
    )
    fig.subplots_adjust(left=0.115, right=0.965, top=0.972, bottom=0.085)

    # Panel a: Cumulative numeric mean
    ax_m.fill_between(grid, means - 1.96 * ses, means + 1.96 * ses, color='#1f5f8b', alpha=0.18, zorder=2, label='±1.96 SE')
    ax_m.plot(
        grid, means, color='#1f5f8b', lw=2.3, zorder=3,
        label=r'Cumulative numeric mean  $\mathbb{E}[\Delta G_{\mathrm{ML}} \mid \mathrm{numeric},\ \Delta G_{\mathrm{add}} \leq \tau]$',
    )
    ax_m.axhline(-0.14, color='#c0392b', ls='--', lw=1.4, zorder=2, label=r'ESM-MSR floor  $\mu_f = -0.14$ kcal/mol')
    ax_m.axvline(-3.0, color='#555555', ls=':', lw=1.4, zorder=2)
    ax_m.scatter([-3.0], [mu3], color='#c0392b', s=52, zorder=5, edgecolor='white', linewidth=0.9)
    ax_m.annotate(
        f'τ = −3.0\nmean = {mu3:+.4f}'.replace('-', '−') + '\n' + r'($n_{\mathrm{num}}$ = ' + f'{n3_num:,})',
        xy=(-3.0, mu3), xytext=(-2.45, 0.35),
        fontsize=8.8, fontweight='semibold', color='#922b21',
        bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#c0392b', alpha=0.94),
        arrowprops=dict(arrowstyle='->', color='#c0392b', lw=1.2),
        zorder=6,
    )
    ax_m.set_ylabel('Cumulative numeric mean\n' + r'$\Delta G_{\mathrm{ML}}$ (kcal/mol)', fontsize=9.8)
    ax_m.set_ylim(-0.32, 1.35)
    ax_m.grid(True, color=style.GRID, lw=0.7)
    ax_m.legend(loc='upper left', fontsize=8.4, frameon=True, facecolor='white', framealpha=0.92)
    ax_m.spines['top'].set_visible(False)
    ax_m.spines['right'].set_visible(False)

    # Panel b: Cumulative numeric SD
    se_sd = sds / np.sqrt(2.0 * np.maximum(1, n_nums - 1))
    ax_s.fill_between(grid, sds - 1.96 * se_sd, sds + 1.96 * se_sd, color='#1b8a4b', alpha=0.18, zorder=2, label='±1.96 SE (approx.)')
    ax_s.plot(
        grid, sds, color='#1b8a4b', lw=2.3, zorder=3,
        label=r'Cumulative numeric SD  $\mathrm{SD}(\Delta G_{\mathrm{ML}} \mid \mathrm{numeric},\ \Delta G_{\mathrm{add}} \leq \tau)$',
    )
    ax_s.axhline(0.50, color='#c0392b', ls='--', lw=1.4, zorder=2, label=r'ESM-MSR floor  $\sigma_f = 0.50$ kcal/mol')
    ax_s.axvline(-3.0, color='#555555', ls=':', lw=1.4, zorder=2)
    ax_s.scatter([-3.0], [sd3], color='#c0392b', s=52, zorder=5, edgecolor='white', linewidth=0.9)
    ax_s.annotate(
        f'τ = −3.0\nSD = {sd3:.4f}',
        xy=(-3.0, sd3), xytext=(-2.35, 0.78),
        fontsize=8.8, fontweight='semibold', color='#922b21',
        bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#c0392b', alpha=0.94),
        arrowprops=dict(arrowstyle='->', color='#c0392b', lw=1.2),
        zorder=6,
    )
    ax_s.set_ylabel('Cumulative numeric SD\n' + r'$\Delta G_{\mathrm{ML}}$ (kcal/mol)', fontsize=9.8)
    ax_s.set_ylim(0.38, 1.12)
    ax_s.grid(True, color=style.GRID, lw=0.7)
    ax_s.legend(loc='upper left', fontsize=8.4, frameon=True, facecolor='white', framealpha=0.92)
    ax_s.spines['top'].set_visible(False)
    ax_s.spines['right'].set_visible(False)

    # Panel c: Cumulative share of all doubles numeric with dddG > 2 vs tagged <-1
    ax_c.plot(
        grid, 100.0 * frac_epi_alls, color='#5b8db8', lw=2.2, ls='-', zorder=4,
        label=r'Cumulative % of all doubles numeric with $\delta\Delta\Delta G > 2$ kcal/mol',
    )
    ax_c.plot(
        grid, 100.0 * frac_los, color='#d35400', lw=2.1, ls='-.', zorder=4,
        label=r'Cumulative % of all doubles tagged $< -1$ kcal/mol',
    )
    ax_c.axvline(-3.0, color='#555555', ls=':', lw=1.4, zorder=2)

    ax_c.scatter([-3.0], [100.0 * fepi3_all], color='#5b8db8', s=46, zorder=5, edgecolor='white', linewidth=0.8)
    ax_c.scatter([-3.0], [100.0 * flo3], color='#d35400', s=46, zorder=5, edgecolor='white', linewidth=0.8)

    ax_c.annotate(
        f'{100*fepi3_all:.1f}% numeric\n' + r'($\delta\Delta\Delta G > 2$)',
        xy=(-3.0, 100.0 * fepi3_all), xytext=(-2.40, 74.5),
        fontsize=8.3, fontweight='semibold', color='#2c5f8a', va='center',
        bbox=dict(boxstyle='round,pad=0.22', fc='white', ec='none', alpha=0.88),
        arrowprops=dict(arrowstyle='->', color='#4a82b0', lw=1.15, connectionstyle='arc3,rad=0.14'),
        zorder=6,
    )
    ax_c.annotate(
        f'{100*flo3:.1f}% tagged <−1',
        xy=(-3.0, 100.0 * flo3), xytext=(-2.35, 14.0),
        fontsize=8.3, fontweight='semibold', color='#a04000', va='center',
        bbox=dict(boxstyle='round,pad=0.22', fc='white', ec='none', alpha=0.88),
        arrowprops=dict(arrowstyle='->', color='#d35400', lw=1.15, connectionstyle='arc3,rad=-0.12'),
        zorder=6,
    )

    ax_c.set_ylabel('Cumulative share\n(% of all doubles)', fontsize=9.8)
    ax_c.set_ylim(-2, 86)
    ax_c.set_yticks([0, 20, 40, 60, 80])
    ax_c.grid(True, color=style.GRID, lw=0.7)
    ax_c.legend(loc='upper right', fontsize=8.3, frameon=True, facecolor='white', framealpha=0.94)
    ax_c.spines['top'].set_visible(False)
    ax_c.spines['right'].set_visible(False)

    ax_c.set_xlim(-4.5, 3.0)
    ax_c.set_xlabel(
        r'Upper threshold $\tau$ on additive expectation  $\Delta G_{\mathrm{add}} = \Delta G_{\mathrm{wt}} + \Delta\Delta G_A + \Delta\Delta G_B$  (kcal/mol)',
        fontsize=10.0,
    )

    fig.canvas.draw()
    for ax_p, letter in ((ax_m, 'a'), (ax_s, 'b'), (ax_c, 'c')):
        pos = ax_p.get_position()
        fig.text(pos.x0 - 0.102, pos.y1 + 0.008, letter, ha='left', va='top', fontsize=15, fontweight='bold')

    out_local = results_dir('megascale', split='capped') / 'epistasis' / 'floor_compression'
    out_local.mkdir(parents=True, exist_ok=True)
    df_out = pd.DataFrame({
        'tau_dG_add': np.round(grid, 4),
        'n_all': n_alls,
        'n_num': n_nums,
        'n_epi_gt2': n_epis,
        'frac_tagged_lt_m1': np.round(frac_los, 5),
        'frac_epi_gt2_all': np.round(frac_epi_alls, 5),
        'frac_epi_gt2_num': np.round(frac_epi_nums, 5),
        'cum_numeric_mean': np.round(means, 5),
        'cum_numeric_se': np.round(ses, 5),
        'cum_numeric_sd': np.round(sds, 5),
        'cum_numeric_sd_se': np.round(se_sd, 5),
    })
    atomic_to_csv(df_out, out_local / 'tobit_floor_calibration_cdf.csv', index=False)

    SUPPLEMENTARY_FIGS_DIR.mkdir(parents=True, exist_ok=True)
    ann_dir = SUPPLEMENTARY_FIGS_DIR / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)

    supp_stem = SUPPLEMENTARY_FIGS_DIR / '_tobit_floor_calibration'
    style.save(fig, supp_stem)
    atomic_write_text(ann_dir / '_tobit_floor_calibration.txt', ANNOTATION_TEXT)
    print(f'Saved supplementary figure to: {supp_stem}.png / .pdf')
    print(f'Saved annotation to: {ann_dir / "_tobit_floor_calibration.txt"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
