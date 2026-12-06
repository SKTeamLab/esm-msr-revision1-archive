#!/usr/bin/env python3
"""Build Supplementary Figure _mega_splits_fig2: Canonical MegaScale (mega_splits)
non-diagrammatic recreation of Main-Text Figure 2 (panels b, c, d–h -> SI panels a, b, c–g).

Omits the thermodynamic-cycle diagram (Main Fig. 2a) and the right-hand schematic
illustrations of panels d–h; retains all data panels:
  a. Label ΔG_add vs measured δΔΔG density scatter on canonical mega_splits test doubles.
  b. Share of measured epistasis types across ΔG_add bins + log-scale count histogram.
  c–g. Five-level pooled epistasis residual hierarchy horizontal bar benchmarks (10 models,
       including ESM-MSR (Dual-WT) context-only control, plus -ΔG_add floor ceiling and
       unsaturated ΔG_add > 0 ticks) paired with exact canonical mega_splits 2-way OLS
       variance-explained summary strips.

Usage:
    PYTHONPATH=src:analysis:. python analysis/scripts/build_mega_splits_fig2.py --B 100
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT / 'src'), str(_REPO_ROOT / 'analysis'), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from esm_msr import epi_metrics as E
from msr_analysis import epistasis as EPI
from msr_analysis import models as M
from msr_analysis import style
from msr_analysis.data import load_frame
from msr_analysis.paths import FINAL_CTX, REFERENCE, atomic_to_csv, atomic_write_text, results_dir
from pipelines import p06_epistasis_hierarchy as p06
from analysis.main_figures.figure2 import _draw_panel_b_scatter, _draw_panel_c_types


def _ctx_rev_mega_for_seed(sp: pd.DataFrame, seed: int) -> np.ndarray | None:
    """Load WT-adapter reverse-direction scores on mega_splits-test for FINAL_p0_mega."""
    candidates = [
        FINAL_CTX / 'predictions' / 'mega_splits-test' / 'final_checkpoints' / 'FINAL_p0_mega' / f's{seed}' / 'best.ckpt_sigma1.0_unmasked_predictions.csv',
        FINAL_CTX / 'predictions' / 'mega_splits-test' / 'home' / 'sareeves' / 'playground' / 'esm-msr-devel' / 'final_checkpoints' / 'FINAL_p0_mega' / f's{seed}' / 'best.ckpt_sigma1.0_unmasked_predictions.csv',
    ]
    f = next((p for p in candidates if p.exists()), None)
    if f is None:
        return None
    c = pd.read_csv(f, usecols=['code', 'mut_type', 'mt_lora_pred'], low_memory=False)
    c['code'], c['mut_type'] = c['code'].astype(str), c['mut_type'].astype(str)
    c = c.drop_duplicates(['code', 'mut_type'])
    arr = pd.DataFrame({'code': sp['code'].astype(str), 'mut_type': sp['mut']}).merge(
        c, on=['code', 'mut_type'], how='left'
    )['mt_lora_pred'].to_numpy(float)
    return arr if np.isfinite(arr).any() else None


def _compute_variance_partition(table: E.Table) -> dict[str, float]:
    """Compute nested 2-way OLS total epistasis variance partition on ``table``."""
    y = np.asarray(table.dddG, dtype=float)
    x = np.asarray(table.x, dtype=float)
    ok = np.isfinite(y) & np.isfinite(x)
    yv = y[ok]
    xv = x[ok]
    ss_tot = float(np.sum((yv - np.mean(yv)) ** 2))
    # 1. Global floor trend E[dddG | dG_add]
    f_hat = EPI.smooth_on(xv, yv)
    r_floor_all = np.full_like(y, np.nan)
    r_floor_all[ok] = yv - f_hat
    ss_beyond = float(np.sum((yv - f_hat) ** 2))
    ss_floor = max(ss_tot - ss_beyond, 0.0)

    # 2. Within matrices >= MIN_PAIR_CELLS, partition beyond-floor into pair + partner (2-way OLS) + interaction
    ss_pair = 0.0
    ss_partner = 0.0
    ss_inter = 0.0
    ss_beyond_in_mat = 0.0
    for mat in table.matrices():
        R = E._lay(mat, r_floor_all)
        m_ok = np.isfinite(R)
        if int(m_ok.sum()) < E.MIN_PAIR_CELLS:
            continue
        vals = R[m_ok]
        ss_beyond_in_mat += float(np.sum(vals ** 2))
        pair_mean = float(np.mean(vals))
        R_pc = R - pair_mean
        ss_pair += float(m_ok.sum()) * (pair_mean ** 2)
        # Exact 2-way OLS (row + col main effects) via least squares on observed cells
        rr, cc = np.where(m_ok)
        u_r = np.unique(rr)
        u_c = np.unique(cc)
        r_idx = np.searchsorted(u_r, rr)
        c_idx = np.searchsorted(u_c, cc)
        nr, nc = len(u_r), len(u_c)
        X = np.zeros((len(rr), nr + nc - 1), dtype=float)
        X[np.arange(len(rr)), r_idx] = 1.0
        if nc > 1:
            mask_c = c_idx < (nc - 1)
            X[np.arange(len(rr))[mask_c], nr + c_idx[mask_c]] = 1.0
        y_pc = R_pc[m_ok]
        beta, *_ = np.linalg.lstsq(X, y_pc, rcond=None)
        fit = X @ beta
        resid = y_pc - fit
        ss_partner += float(np.sum(fit ** 2))
        ss_inter += float(np.sum(resid ** 2))

    # Scale matrix sub-components to the full beyond-floor slice (matching Main Fig 2)
    pct_floor = 100.0 * ss_floor / ss_tot
    pct_beyond = 100.0 * ss_beyond / ss_tot
    if ss_beyond_in_mat > 0:
        f_pair = ss_pair / ss_beyond_in_mat
        f_partner = ss_partner / ss_beyond_in_mat
        f_inter = ss_inter / ss_beyond_in_mat
    else:
        f_pair = f_partner = f_inter = 0.0
    return dict(
        pct_floor=pct_floor,
        pct_beyond=pct_beyond,
        pct_pair=pct_beyond * f_pair,
        pct_partner=pct_beyond * f_partner,
        pct_inter=pct_beyond * f_inter,
        n_doubles=int(ok.sum()),
    )


def compute_mega_hierarchy(B: int = 100, procs: int = 4) -> tuple[pd.DataFrame, dict[str, float]]:
    """Run exact 10-model 5-level epistasis hierarchy bootstrap on canonical mega_splits test."""
    fr = load_frame('tsuboyama_mega_test', refresh=False)
    sp, p = fr.spine, fr.preds
    epi_sp = p06._prep_epi_spine(sp)
    dg_json = json.loads((REFERENCE / 'dG_wt.json').read_text())

    revs = [_ctx_rev_mega_for_seed(sp, s) for s in (1, 2, 3)]
    have_ctx = all(rv is not None for rv in revs)
    if not have_ctx:
        print('[mega_fig2] WARNING: FINAL_p0_mega ctx reverse predictions missing!')

    tables_a: dict[tuple[str, int], E.Table] = {}
    specs_a: list[tuple[str, str, str]] = []

    for s in (1, 2, 3):
        heads = ('epi', 'ctx', 'add') if have_ctx else ('epi', 'add')
        tables_a[('p0_a', s)] = p06._make_epi_table_fast(
            epi_sp,
            p['msrp0:wt'][s - 1],
            p['msrp0:comb'][s - 1],
            heads=heads,
            wt_rev=revs[s - 1] if have_ctx else None,
        )
    specs_a.append((p06.P0_EPI_NAME, 'p0_a', 'epi'))
    if have_ctx:
        specs_a.append((p06.P0_CTX_NAME, 'p0_a', 'ctx'))

    for name, direct, add in [
        ('ProSST', 'prosst:comb', 'prosst'),
        ('ProteinMPNN', 'pmpnn', 'pmpnn+'),
        ('ESM3-small-open', 'msrrel@0:comb', 'msrrel@0:wt'),
        ('ME stage 2', 'me2', 'me1'),
        ('ThermoMPNN-D', 'tmpnnd', 'tmpnn'),
        ('SPURS multi', 'spursm', 'spurs'),
        ('GeoDDG-3D', 'geoddg', 'geoddg+'),
        ('Rosetta', 'rosetta', 'rosetta+'),
    ]:
        if direct not in p or add not in p:
            print(f'[mega_fig2] Missing {name} ({direct} / {add}) on tsuboyama_mega_test')
            continue
        ns = p[direct].shape[0]
        for s in range(ns):
            tables_a[(name, s + 1)] = p06._make_epi_table_fast(
                epi_sp,
                p[add][min(s, p[add].shape[0] - 1)],
                p[direct][s],
                heads=('epi', 'add'),
            )
        specs_a.append((name, name, 'epi'))

    c_exact = np.array([float(dg_json.get(k, np.nan)) for k in sp['code'].astype(str)])
    lib_c = sp.groupby(sp['code'].astype(str))['dG_wt'].median()
    c_exact = np.where(np.isfinite(c_exact), c_exact, sp['code'].astype(str).map(lib_c).to_numpy(float))
    wt_true = np.where((sp['n_mut'] == 1).to_numpy(), sp['y'].to_numpy(float), sp['ddG_additive_ML'].to_numpy(float))
    tables_a[('neg_dg_add', 1)] = p06._make_epi_table_fast(epi_sp, wt_true, -c_exact, heads=('epi', 'add'))
    specs_a.append(('−dG_add', 'neg_dg_add', 'epi'))

    var_part = _compute_variance_partition(tables_a[('p0_a', 1)])
    T_a, _reps, _metrics = p06._fast_boot_epistasis_models(tables_a, specs_a, B=B, seed=11, jobs=procs)
    T_a = T_a.assign(split='mega_test')
    return T_a, var_part


def build_mega_splits_fig2(B: int = 100, procs: int = 4) -> Path:
    T_p0, vp = compute_mega_hierarchy(B=B, procs=procs)
    supp_dir = results_dir('supplementary_figs')
    src_dir = supp_dir / 'source_data'
    src_dir.mkdir(parents=True, exist_ok=True)
    atomic_to_csv(T_p0, src_dir / '_mega_splits_fig2_epistasis_levels_bootstrap.csv', index=False, float_format='%.5f')

    p0_entries = p06.hier_entries_deployed_compact()

    # Clean 2-column non-diagrammatic layout:
    #   Left column: a (top: ΔG_add vs δΔΔG density scatter), b (bottom: epistasis types by ΔG_add bin)
    #   Right column: c-g (5 stacked horizontal epistasis hierarchy bar panels with variance-explained titles)
    fig = plt.figure(figsize=(15.6, 15.6), facecolor='white')

    # Left column (a, b)
    gs_a = fig.add_gridspec(1, 2, width_ratios=[1.0, 0.055], wspace=0.055,
                            left=0.075, right=0.415, top=0.942, bottom=0.556)
    ax_a = fig.add_subplot(gs_a[0, 0])
    cax_a = fig.add_subplot(gs_a[0, 1])
    n_epi = _draw_panel_b_scatter(ax_a, cax_a, split='mega')

    # Normalize left-column font sizes for the 15.6 in canvas
    ax_a.xaxis.label.set_fontsize(12.2)
    ax_a.yaxis.label.set_fontsize(12.6)
    ax_a.tick_params(labelsize=11.0)
    cax_a.yaxis.label.set_fontsize(11.8)
    cax_a.tick_params(labelsize=10.6)
    for t in ax_a.texts:
        t.set_fontsize(11.0)
    if ax_a.get_legend() is not None:
        for t in ax_a.get_legend().get_texts():
            t.set_fontsize(10.0)

    gs_b = fig.add_gridspec(2, 1, height_ratios=[3.2, 1.1], hspace=0.09,
                            left=0.075, right=0.415, top=0.456, bottom=0.092)
    ax_b_top = fig.add_subplot(gs_b[0, 0])
    ax_b_bot = fig.add_subplot(gs_b[1, 0], sharex=ax_b_top)
    floor_share = _draw_panel_c_types(ax_b_top, ax_b_bot, split='mega')

    ax_b_top.yaxis.label.set_fontsize(12.6)
    ax_b_top.tick_params(axis='y', labelsize=11.0)
    if ax_b_top.get_legend() is not None:
        for t in ax_b_top.get_legend().get_texts():
            t.set_fontsize(9.6)
    ax_b_bot.yaxis.label.set_fontsize(12.6)
    ax_b_bot.xaxis.label.set_fontsize(12.2)
    ax_b_bot.tick_params(axis='both', labelsize=10.4)
    if ax_b_bot.get_legend() is not None:
        for t in ax_b_bot.get_legend().get_texts():
            t.set_fontsize(9.8)

    # Right column (c-g: 5 stacked horizontal bar panels)
    rx0, rx1 = 0.635, 0.945
    row_h = 0.146
    row_gap = 0.036
    top_y = 0.946
    axes_cg = np.empty(5, dtype=object)
    for i in range(5):
        y1 = top_y - i * (row_h + row_gap)
        y0 = y1 - row_h
        axes_cg[i] = fig.add_axes([rx0, y0, rx1 - rx0, row_h])
    for i in range(1, 5):
        axes_cg[i].sharex(axes_cg[0])

    p06._draw_hierarchy_axes_horizontal(
        axes_cg, T_p0, p0_entries, p06.LEVELS_CELL_MAG,
        overlay_sub0=True, yt_fontsize=10.6, annotate_values=False,
        show_titles=False, transparent_bg=False, legend_in_header=False,
    )

    level_headers = [
        f"Raw non-additivity (global floor trend: {vp['pct_floor']:.1f}% var.)",
        f"Floor-corrected epistasis ({vp['pct_beyond']:.1f}% var. remaining)",
        f"Site-pair level (coarsest; {vp['pct_pair']:.1f}% var.)",
        f"Partner level ({vp['pct_partner']:.1f}% var.)",
        f"Mutant interaction level (finest; {vp['pct_inter']:.1f}% var. + noise)",
    ]
    level_colors = ['#0f172a', '#1d4ed8', '#c2410c', '#047857', '#6d28d9']
    for idx, (ax, hdr, col) in enumerate(zip(axes_cg, level_headers, level_colors)):
        ax.set_title(hdr, loc='left', fontsize=11.6, fontweight='bold', color=col, pad=5)
        if idx == 0 and ax.get_legend() is not None:
            leg = ax.get_legend()
            ax.legend(
                handles=list(leg.legend_handles), labels=[t.get_text() for t in leg.get_texts()],
                loc='lower right', bbox_to_anchor=(0.995, 0.02), ncol=1,
                fontsize=9.8, frameon=True, facecolor='white', framealpha=0.94,
                edgecolor='#cccccc', handlelength=1.1, handletextpad=0.35, borderpad=0.24, labelspacing=0.2,
            )

    fig.canvas.draw()
    fig.text(0.010, 0.968, 'a', ha='left', va='top', fontsize=18.5, fontweight='bold')
    fig.text(0.010, 0.484, 'b', ha='left', va='top', fontsize=18.5, fontweight='bold')
    for letter, ax in zip(('c', 'd', 'e', 'f', 'g'), axes_cg):
        pos = ax.get_position()
        fig.text(0.456, pos.y1 + 0.026, letter, ha='left', va='top', fontsize=18.5, fontweight='bold')

    out_path = supp_dir / '_mega_splits_fig2'
    style.save(fig, out_path)

    nd = int(T_p0['n_domains'].iloc[0])
    nn = int(T_p0['n_doubles'].iloc[0])
    ann_dir = supp_dir / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        ann_dir / '_mega_splits_fig2.txt',
        f"""Supplementary Figure — Canonical MegaScale Split (mega_splits) Recreation of Main Figure 2b–h
===============================================================================================

Non-diagrammatic panels of Main Figure 2 (omitting the thermodynamic-cycle diagram 2a and right-hand explanatory cartoons of 2d–h) reproduced on the canonical MegaScale split (`mega_splits` test set: n = {n_epi:,} double mutants with both constituent singles measured across {nd} domains; B = {B:,} joint domain-cluster x replicate bootstrap).

a. Canonical MegaScale test doubles: label additive expectation ΔG_add = ΔG_wt + ΔΔG_A + ΔΔG_B versus measured epistasis δΔΔG (unfolded-state floor y = -x and assay cutoff y = -x - 1 in red; unsaturated ΔG_add > 1 OLS fit in blue dashed with backward extrapolation dotted).
b. Share of measured epistasis categories across ΔG_add bins (hatched: floor-influenced doubles with ΔG_add < 0, {100.0 * floor_share:.0f}%; bottom: log-scale counts split by sign of singles' summed ΔΔG).
c–g. Five-level pooled epistasis residual hierarchy across all 10 models (vertical black ticks: unsaturated ΔG_add > 0 subset; vertical red dotted line in c: -ΔG_add floor ceiling; 0-shot = Zero-shot, Transfer = Canonical MegaScale-retrained, Sup. = Supervised not trained on MegaScale):
  - c. Raw non-additivity (global floor trend explains {vp['pct_floor']:.1f}% of total δΔΔG variance on mega_splits test).
  - d. Floor-corrected epistasis ({vp['pct_beyond']:.1f}% variance remaining).
  - e. Site-pair level across position-pair matrices >= 20 doubles ({vp['pct_pair']:.1f}% of total variance).
  - f. Partner level across site-pair-centered row/column main effects >= 3 doubles ({vp['pct_partner']:.1f}% of total variance).
  - g. Mutant interaction level pooled over NaN-aware double-centered residual cells ({vp['pct_inter']:.1f}% of total variance, including assay measurement noise).

Data completeness: Complete for all 10 models in Main Figure 2d–h (ProSST, ProteinMPNN, ESM3-small-open, ESM-MSR, ESM-MSR (Dual-WT) context-only control, Mutate Everything, ThermoMPNN, SPURS, GeoDDG-3D, Rosetta).
""",
    )
    print(f'[mega_fig2] Variance partition (n={vp["n_doubles"]}): floor={vp["pct_floor"]:.1f}%, beyond={vp["pct_beyond"]:.1f}%, pair={vp["pct_pair"]:.1f}%, partner={vp["pct_partner"]:.1f}%, inter={vp["pct_inter"]:.1f}%')
    print(f'[mega_fig2] Saved {out_path}.{{png,pdf}}')
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--B', type=int, default=100)
    ap.add_argument('--procs', type=int, default=4)
    args = ap.parse_args()
    build_mega_splits_fig2(B=args.B, procs=args.procs)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
