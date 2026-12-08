#!/usr/bin/env python3
"""Build Main-Text Figure 2 (`analysis/results/00_main_text_figs/figure2.{png,pdf}`).

Layout (1:1 square canvas):
  - Left column (a, b, c stacked vertically):
      a. Epistasis thermodynamic-cycle schematic (`_assets/epistasis_cycles_split.svg`).
      b. Label ΔG_additive vs δΔΔG density scatter with assay floor (`y = -x`, `dG_AB = 0`) and
         reporting cutoff (`y = -x - 1`, `dG_AB = -1`).
      c. Measured epistasis types as a function of label additive expectation ΔG
         (`alt_observed_additive_dG.csv`: `ΔG_wt + ΔΔG_A + ΔΔG_B`).
  - Right column (d, e, f, g, h — five unified epistasis-level subfigures):
      Each subfigure unites its compressed horizontal bar benchmark (left) with its full
      residual-decomposition & 2-way OLS variance-explained schematic (right) under one shared header:
      d. Raw non-additivity (`naive_rho`).
      e. Floor-corrected epistasis (`beyond_rho`).
      f. Site-pair level (`pair_rho`).
      g. Partner level (`line_rho`).
      h. Mutant interaction level (`cell_mag_pooled`).

Usage:
    PYTHONPATH=src:analysis python -m analysis.main_figures.figure2
"""
from __future__ import annotations

import argparse
import ctypes
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import gaussian_kde, linregress, pearsonr, spearmanr

_ANALYSIS_DIR = Path(__file__).resolve().parent.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
for _p in (str(_REPO_ROOT / 'src'), str(_ANALYSIS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis import models as M, style
from msr_analysis.paths import REPO_ROOT, results_dir
from pipelines._tsu_common import load_tsu_test_frame
from pipelines import p06_epistasis_hierarchy as p06
from pipelines import p07_epistasis_mechanisms as p07


def _render_svg_to_rgb(svg_path: Path, scale: float = 3.0) -> np.ndarray:
    """Render any SVG (supporting numeric width/height or viewBox with 100%) to a white-backed RGB array."""
    svg_text = svg_path.read_text(encoding='utf-8')
    root = ET.fromstring(svg_text)
    vb_attr = root.attrib.get('viewBox')
    w_attr = root.attrib.get('width', '')
    h_attr = root.attrib.get('height', '')

    if vb_attr:
        vb = [float(x) for x in vb_attr.replace(',', ' ').split()]
        w, h = int(round(vb[2])), int(round(vb[3]))
        if '%' in w_attr or not w_attr:
            svg_text = svg_text.replace(f'width="{w_attr}"', f'width="{w}"', 1) if w_attr else svg_text
        if '%' in h_attr or not h_attr:
            svg_text = svg_text.replace(f'height="{h_attr}"', f'height="{h}"', 1) if h_attr else svg_text
    else:
        w, h = int(round(float(w_attr))), int(round(float(h_attr)))

    rsvg = ctypes.CDLL('librsvg-2.so.2')
    cairo = ctypes.CDLL('libcairo.so.2')
    rsvg.rsvg_handle_new_from_data.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)]
    rsvg.rsvg_handle_new_from_data.restype = ctypes.c_void_p
    rsvg.rsvg_handle_render_cairo.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    rsvg.rsvg_handle_render_cairo.restype = ctypes.c_int
    cairo.cairo_image_surface_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    cairo.cairo_image_surface_create.restype = ctypes.c_void_p
    cairo.cairo_create.argtypes = [ctypes.c_void_p]
    cairo.cairo_create.restype = ctypes.c_void_p
    cairo.cairo_scale.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double]
    cairo.cairo_surface_write_to_png.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    cairo.cairo_surface_write_to_png.restype = ctypes.c_int
    cairo.cairo_destroy.argtypes = [ctypes.c_void_p]
    cairo.cairo_surface_destroy.argtypes = [ctypes.c_void_p]

    svg_bytes = svg_text.encode('utf-8')
    err = ctypes.c_void_p()
    handle = rsvg.rsvg_handle_new_from_data(svg_bytes, len(svg_bytes), ctypes.byref(err))
    if not handle:
        raise RuntimeError(f'librsvg failed to parse {svg_path}')

    pw, ph = int(round(w * scale)), int(round(h * scale))
    with tempfile.TemporaryDirectory(prefix='esm_msr_fig2_') as tmpdir:
        png_path = Path(tmpdir) / f'{svg_path.stem}.png'
        surf = cairo.cairo_image_surface_create(0, pw, ph)
        cr = cairo.cairo_create(surf)
        cairo.cairo_scale(cr, ctypes.c_double(scale), ctypes.c_double(scale))
        ok = rsvg.rsvg_handle_render_cairo(handle, cr)
        if not ok:
            raise RuntimeError(f'librsvg failed to render {svg_path}')
        cairo.cairo_surface_write_to_png(surf, str(png_path).encode('utf-8'))
        cairo.cairo_destroy(cr)
        cairo.cairo_surface_destroy(surf)
        with Image.open(png_path) as im:
            rgba = im.convert('RGBA')
            bg = Image.new('RGB', rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[3])
            return np.asarray(bg)


def _draw_panel_b_scatter(ax: plt.Axes, cax: plt.Axes, split: str = 'capped') -> int:
    """Draw Panel b: ΔG_additive vs measured δΔΔG density scatter with y=-x and y=-x-1 lines."""
    fr, _ = load_tsu_test_frame(split=split)
    sp = fr.spine
    m = p07.epi_rows(fr)
    y = sp['dddG_ML'].to_numpy(float)
    x = sp['dG_wt'].to_numpy(float) + sp['ddG_additive_ML'].to_numpy(float)
    ok = m & np.isfinite(x) & np.isfinite(y)
    xv, yv = x[ok], y[ok]

    rng = np.random.default_rng(0)
    sub = rng.choice(len(xv), min(4000, len(xv)), replace=False)
    kde = gaussian_kde(np.vstack([xv[sub], yv[sub]]))
    z = kde(np.vstack([xv, yv]))
    order = np.argsort(z)
    sc = ax.scatter(xv[order], yv[order], c=z[order], s=4.5, alpha=0.45, cmap='plasma', rasterized=True, lw=0)

    cb = plt.colorbar(sc, cax=cax)
    cb.set_label('density', fontsize=17.4, labelpad=4)
    cb.ax.tick_params(labelsize=15.8)

    lo = min(float(np.percentile(xv, 0.2)), -3.6)
    hi = max(float(np.percentile(xv, 99.8)), 3.9)
    ylo = min(float(np.percentile(yv, 0.2)), -4.3)
    yhi = max(float(np.percentile(yv, 99.8)), 4.9)
    ax.set_xlim(lo, hi)
    ax.set_ylim(ylo, yhi)

    xx = np.array([lo, hi])
    ax.plot(xx, -xx, color='#c0392b', ls='--', lw=1.5, zorder=4, label='y = −x (ΔG_AB = 0)')
    ax.plot(xx, -xx - 1.0, color='#c0392b', ls=':', lw=1.5, zorder=4, label='y = −x − 1 (ΔG_AB = −1)')

    gt1 = xv > 1.0
    fit_gt1 = linregress(xv[gt1], yv[gt1])
    xx_ext = np.array([lo, 1.0])
    yy_ext = fit_gt1.slope * xx_ext + fit_gt1.intercept
    xx_gt1 = np.array([1.0, hi])
    yy_gt1 = fit_gt1.slope * xx_gt1 + fit_gt1.intercept
    ax.plot(np.array([lo, hi]), fit_gt1.slope * np.array([lo, hi]) + fit_gt1.intercept,
            color='white', ls='-', lw=3.0, alpha=0.80, zorder=4.8)
    ax.plot(xx_ext, yy_ext, color='#1d4ed8', ls=':', lw=2.0, zorder=5)
    slope_str = f'−{abs(fit_gt1.slope):.2f}' if fit_gt1.slope < 0 else f'{fit_gt1.slope:.2f}'
    int_str = f'+ {fit_gt1.intercept:.2f}' if fit_gt1.intercept >= 0 else f'− {abs(fit_gt1.intercept):.2f}'
    ax.plot(xx_gt1, yy_gt1, color='#1d4ed8', ls='--', lw=2.0, zorder=5,
            label=f'y = {slope_str}x {int_str} (ΔG_add > 1)')

    rho_v = float(spearmanr(xv, yv)[0])
    r_v = float(pearsonr(xv, yv)[0])
    ax.text(
        0.04, 0.96,
        f'ρ = {rho_v:.2f}\nr = {r_v:.2f}\nn = {len(xv):,}',
        transform=ax.transAxes, va='top', ha='left', fontsize=16.2,
        bbox=dict(boxstyle='round,pad=0.28', fc='white', ec='#bbbbbb', alpha=0.92),
        zorder=6,
    )
    ax.legend(loc='lower left', fontsize=15.0, frameon=True, facecolor='white', framealpha=0.84, edgecolor='none', handlelength=1.35, handletextpad=0.45, labelspacing=0.26, borderpad=0.2, borderaxespad=0.25)
    ax.set_xlabel('ΔG_add = ΔG_wt + ΔΔG_A + ΔΔG_B\n(kcal/mol)', fontsize=17.6, linespacing=1.08)
    ax.set_ylabel('measured δΔΔG (kcal/mol)', fontsize=18.6)
    ax.tick_params(labelsize=16.2)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    return len(xv)


def _draw_panel_c_types(ax_top: plt.Axes, ax_bot: plt.Axes, split: str = 'capped') -> float:
    """Draw Panel c: measured epistasis types by label additive expectation ΔG (alt_observed_additive_dG.csv)."""
    csv_path = results_dir('epistasis', split=split, create=False) / 'alt_observed_additive_dG.csv'
    df = pd.read_csv(csv_path)
    bins = list(dict.fromkeys(df['z_bin'].tolist()))
    nb = len(bins)
    xs = np.arange(nb)

    bottom = np.zeros(nb)
    tot_n = df.groupby('type')['n'].sum()
    grand_n = float(tot_n.sum())
    floor_share_total = float((df['share_floor_decides'] * df['n_bin']).sum() / max(df.groupby('z_bin')['n_bin'].first().sum(), 1))

    for t_idx, t_name in enumerate(p07.EPI_TYPES):
        sub = df[df['type'] == t_name].set_index('z_bin').reindex(bins)
        fl = sub['share_floor_decides'].to_numpy(float)
        sh = sub['share'].to_numpy(float)
        rest = np.maximum(sh - fl, 0.0)
        ax_top.bar(xs, fl, bottom=bottom, color=p07.EPI_COLOURS[t_idx], width=0.88,
                   edgecolor=p07.HATCH_EC[t_idx], lw=0, hatch='////')
        bottom += fl
        ax_top.bar(xs, rest, bottom=bottom, color=p07.EPI_COLOURS[t_idx], width=0.88,
                   edgecolor='white', lw=0.35)
        bottom += rest

    ax_top.set_ylim(0, 1)
    ax_top.set_ylabel('fraction of doubles', fontsize=18.6)
    ax_top.tick_params(axis='y', labelsize=16.2)
    ax_top.tick_params(axis='x', labelbottom=False)
    ax_top.spines['top'].set_visible(False)
    ax_top.spines['right'].set_visible(False)

    _short_epi_names = [
        'implausible',
        'compensation',
        'weak pos.',
        'near-neutral',
        'weak neg.',
        'clash / neg.',
    ]
    handles = [
        Patch(fc=p07.EPI_COLOURS[i], ec='#999999', lw=0.4,
              label=f'{_short_epi_names[i]} ({p07.EPI_RANGES[i].replace(" ", "")}; {100.0 * tot_n.get(p07.EPI_TYPES[i], 0) / grand_n:.0f}%)')
        for i in range(len(p07.EPI_TYPES))
    ]
    handles.append(Patch(fc='white', ec='#222222', hatch='////', lw=0.5,
                         label=f'hatched: ΔG_add<0 ({100.0 * floor_share_total:.0f}%)'))
    ax_top.legend(
        handles=handles, loc='lower left', fontsize=15.4, frameon=True,
        facecolor='white', framealpha=0.92, edgecolor='#cccccc',
        handlelength=1.0, handletextpad=0.35, labelspacing=0.18, borderpad=0.26,
    )

    bin_df = df.groupby('z_bin', sort=False).first().reindex(bins)
    n_neg = bin_df['n_net_ddG_additive_negative'].to_numpy(float)
    n_pos = bin_df['n_net_ddG_additive_positive'].to_numpy(float)
    ax_bot.bar(xs - 0.19, n_neg, width=0.36, color='#888888', label="singles' ΣΔΔG < 0")
    ax_bot.bar(xs + 0.19, n_pos, width=0.36, color='#222222', label="singles' ΣΔΔG > 0")
    ax_bot.set_yscale('log')
    ax_bot.set_ylim(1.0, max(float(np.nanmax(n_neg)), float(np.nanmax(n_pos))) * 9.5)
    ax_bot.set_ylabel('n', fontsize=18.6)
    ax_bot.set_xlabel('additive ΔG = ΔG_wt + ΔΔG_A + ΔΔG_B\n(kcal/mol)', fontsize=17.6, linespacing=1.08)
    ax_bot.set_xticks(xs)
    ax_bot.set_xticklabels(bins, rotation=45, ha='right', fontsize=15.6)
    ax_bot.tick_params(axis='y', labelsize=15.8)
    ax_bot.spines['top'].set_visible(False)
    ax_bot.spines['right'].set_visible(False)
    ax_bot.legend(loc='upper left', fontsize=15.4, frameon=True, facecolor='white', framealpha=0.88, edgecolor='none', handlelength=1.1, labelspacing=0.18, borderpad=0.2)
    return floor_share_total


def build_figure2(*, split: str = 'capped', cycles_scale: float = 4.0, levels_scale: float = 3.0) -> Path:
    """Build and save Main-Text Figure 2 (`00_main_text_figs/figure2.{png,pdf}`)."""
    supp_dir = results_dir('supplementary_figs', create=False)
    dual_csv = supp_dir / 'fig5_epistasis_levels_dual_minus_single_bootstrap_test.csv'
    T_p0 = pd.read_csv(dual_csv if dual_csv.exists() else supp_dir / 'fig5_epistasis_levels_p0_bootstrap_test.csv')

    p0_entries = p06.hier_entries_deployed_compact()

    img_a = _render_svg_to_rgb(REPO_ROOT / '_assets' / 'epistasis_cycles_split.svg', scale=cycles_scale)
    img_rhs = _render_svg_to_rgb(REPO_ROOT / '_assets' / 'epistasis_levels_unified_5row.svg', scale=levels_scale)

    # Slightly wider canvas (21.0 x 19.0 in -> scale ~0.337x at 180 mm) for a generous white gutter
    # between Panels a-c (incl. Panel b colorbar) and Panels d-h
    fig = plt.figure(figsize=(21.0, 19.0), facecolor='white')

    # --- Draw Right column (d-h unified cards: 1348 x 1767) FIRST to lock exact top/bottom vertical bounds ---
    gs_rhs = fig.add_gridspec(1, 1, left=0.372, right=0.996, top=0.988, bottom=0.038)
    ax_rhs = fig.add_subplot(gs_rhs[0, 0])
    ax_rhs.imshow(img_rhs, interpolation='lanczos')
    ax_rhs.set_axis_off()

    fig.canvas.draw()
    pr_box = ax_rhs.get_position()

    svg_w, svg_h = 1348.0, 1767.0
    svg_cards_y = [(6.0, 320.0), (352.0, 320.0), (698.0, 320.0), (1044.0, 320.0), (1390.0, 320.0)]
    y_d_top = pr_box.y1 - pr_box.height * (6.0 / svg_h)
    y_h_bot = pr_box.y1 - pr_box.height * ((1390.0 + 320.0) / svg_h)
    span_y = y_d_top - pr_box.y0

    # --- Left column (a, b, c with generous vertical spacing and wide right gutter before d-h) ---
    gs_a = fig.add_gridspec(1, 1, left=0.012, right=0.312, top=y_d_top, bottom=y_d_top - 0.270 * span_y)
    ax_a = fig.add_subplot(gs_a[0, 0])
    ax_a.imshow(img_a, interpolation='lanczos')
    ax_a.set_anchor('N')
    ax_a.set_axis_off()

    gs_b = fig.add_gridspec(1, 2, width_ratios=[1.0, 0.052], wspace=0.052,
                            left=0.062, right=0.274, top=y_d_top - 0.316 * span_y, bottom=y_d_top - 0.532 * span_y)
    ax_b = fig.add_subplot(gs_b[0, 0])
    cax_b = fig.add_subplot(gs_b[0, 1])
    n_epi = _draw_panel_b_scatter(ax_b, cax_b, split=split)

    gs_c = fig.add_gridspec(2, 1, height_ratios=[3.2, 1.05], hspace=0.09,
                            left=0.062, right=0.312, top=y_d_top - 0.636 * span_y, bottom=y_h_bot + 0.058)
    ax_c_top = fig.add_subplot(gs_c[0, 0])
    ax_c_bot = fig.add_subplot(gs_c[1, 0], sharex=ax_c_top)
    floor_share = _draw_panel_c_types(ax_c_top, ax_c_bot, split=split)

    # Place the 5 horizontal bar axes cleanly inside each unified card's left slot
    ax_x0 = pr_box.x0 + pr_box.width * (242.0 / svg_w)
    ax_w = pr_box.width * (252.0 / svg_w)
    axes_dh = np.empty(5, dtype=object)
    for i, (cy, ch) in enumerate(svg_cards_y):
        ax_y_top = pr_box.y1 - pr_box.height * ((cy + 52.0) / svg_h)
        ax_y_bot = pr_box.y1 - pr_box.height * ((cy + ch - 8.0) / svg_h)
        axes_dh[i] = fig.add_axes([ax_x0, ax_y_bot, ax_w, ax_y_top - ax_y_bot])
    for i in range(1, 5):
        axes_dh[i].sharex(axes_dh[0])
    p06._draw_hierarchy_axes_horizontal(
        axes_dh, T_p0, p0_entries, p06.LEVELS_CELL_MAG,
        overlay_sub0=True, yt_fontsize=15.0, annotate_values=False,
        show_titles=False, transparent_bg=True, legend_in_header=True,
    )

    # Compact p_IUT badges (< 0.05, ignoring internal controls) on Panels d-h where significant
    p2e_csv = results_dir('main_text_figs', create=False) / 'pvalues' / 'figure2e_epistasis_hierarchy_pvalues.csv'
    if p2e_csv.exists():
        df_p2e = pd.read_csv(p2e_csv)
        iut2 = df_p2e[df_p2e['test_type'] == 'iut_beats_all_clean'].set_index('subset_or_metric')['p_one_sided_uncorrected']

        def _fmt_p2(p: float) -> str:
            if p <= 1.5e-4:
                return '<1e-4'
            if p < 0.01:
                return f'={p:.4f}'
            return f'={p:.3f}'

        level_iut_keys = [
            ('naive_rho (all_doubles)', 'naive_rho_sub0 (dG_add_gt0)'),
            ('beyond_rho (all_doubles)', 'beyond_rho_sub0 (dG_add_gt0)'),
            ('pair_rho (all_doubles)', 'pair_rho_sub0 (dG_add_gt0)'),
            ('line_rho (all_doubles)', 'line_rho_sub0 (dG_add_gt0)'),
            ('cell_mag_pooled (all_doubles)', 'cell_mag_gt0 (dG_add_gt0)'),
        ]
        # Place p_IUT pill cleanly in the open middle of each card header (zero bar/arrow/schematic overlap)
        for idx_c, ((cy, _ch), (k_all, k_gt0)) in enumerate(zip(svg_cards_y, level_iut_keys)):
            p_all = float(iut2.get(k_all, np.nan))
            p_gt0 = float(iut2.get(k_gt0, np.nan))
            parts_lv = []
            if np.isfinite(p_all) and p_all < 0.05:
                parts_lv.append(rf'all $p_{{\mathrm{{IUT}}}}{_fmt_p2(p_all)}$')
            if np.isfinite(p_gt0) and p_gt0 < 0.05:
                parts_lv.append(rf'$\Delta G_{{\mathrm{{add}}}}>0$: $p_{{\mathrm{{IUT}}}}{_fmt_p2(p_gt0)}$')
            if parts_lv:
                x_frac = 0.565 if idx_c == 4 else 0.455
                x_hdr_pill = pr_box.x0 + pr_box.width * x_frac
                y_hdr_mid = pr_box.y1 - pr_box.height * ((cy + 21.0) / svg_h)
                fig.text(
                    x_hdr_pill, y_hdr_mid, '  |  '.join(parts_lv),
                    ha='center', va='center',
                    fontsize=13.2, fontweight='semibold', color='#111111',
                    bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='#cccccc', alpha=0.95),
                    zorder=10,
                )

    # --- Nature-style sub-figure annotations: a, b, c (left stack), d, e, f, g, h (right stack) ---
    fig.canvas.draw()
    y_top_lbl = y_d_top + 0.004
    fig.text(0.004, y_top_lbl, 'a', ha='left', va='top', fontsize=24.0, fontweight='bold')
    fig.text(0.004, y_d_top - 0.304 * span_y, 'b', ha='left', va='top', fontsize=24.0, fontweight='bold')
    fig.text(0.004, y_d_top - 0.628 * span_y, 'c', ha='left', va='top', fontsize=24.0, fontweight='bold')
    for letter, (cy, _) in zip(('d', 'e', 'f', 'g', 'h'), svg_cards_y):
        y_card_top = pr_box.y1 - pr_box.height * (cy / svg_h) + 0.004
        fig.text(pr_box.x0 - 0.017, y_card_top, letter, ha='left', va='top', fontsize=24.0, fontweight='bold')

    out_path = results_dir('main_text_figs') / 'figure2'
    style.save(fig, out_path)

    # Write separate combined + per-panel caption text (no figure text/titles embedded in image)
    nd = int(T_p0['n_domains'].iloc[0])
    B_val = int(T_p0['B'].iloc[0])
    ann_dir = results_dir('main_text_figs') / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)
    note2 = (
        f'Figure 2 — Epistasis thermodynamic cycles, assay-floor saturation, and five-level residual hierarchy\n'
        f'===================================================================================================\n\n'
        f'a. Thermodynamic-cycle schematic of epistasis types (top: weak positive A, additive B, strong negative/clash C; bottom: strong positive/compensation D, additive E, weak negative F).\n'
        f'b. Homology-Restricted MegaScale test doubles with both singles measured (n = {n_epi:,}, {nd} domains): unfolded-state floor (y = -x) and assay cutoff (y = -x - 1) induce a strong negative trend (rho = -0.64), whereas the OLS best-fit line for unsaturated doubles with dG_add > 1 (blue dashed, extrapolated backward in blue dots; n = 3,907, y = -0.13x + 0.51, rho = -0.12) is nearly flat.\n'
        f'c. Share of measured epistasis types across label additive expectation bins dG_add = dG_wt + ddG_A + ddG_B (hatched: floor-influenced doubles with dG_add < 0, {100.0 * floor_share:.0f}%; bottom: log-scale counts split by sign of singles\' summed ddG).\n'
        f'd–h. Five-level pooled epistasis residual hierarchy benchmarks (left of each panel; B = {B_val:,} joint domain x replicate bootstrap; vertical black ticks: unsaturated subset dG_add > 0; vertical red dotted line in d: -dG_add floor ceiling; 0-shot = Zero-shot, Transfer = MegaScale-retrained, Sup. = Supervised not trained on MegaScale) paired with nested 2-way OLS variance and residual decomposition schematics (right of each panel): '
        f'(d) raw non-additivity (53.5% global floor variance), (e) floor-corrected epistasis removing the global dG_add trend (46.5% remaining variance), (f) site-pair level across position-pair matrices >= 20 doubles (21.9%), (g) partner level across site-pair-centered row/column main effects >= 3 doubles (17.4%), and (h) mutant interaction level (finest; noisy) pooled over all NaN-aware double-centered mutant-pair residual cells (7.2% total variance, of which 3.4-5.1% [46-70% of slice] is estimated assay noise). '
        f'ESM-MSR (Dual-WT) is the context-only control scoring the mutated sequence with the WT-trained adapter (never trained on doubles); '
        f'see Supplementary Fig. 5a for within-model epistasis (Dual_AB - Dual_add and SPURS -multi epistasis head).\n'
    )
    from msr_analysis.paths import atomic_write_text
    atomic_write_text(ann_dir / 'figure2.txt', note2)
    return out_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Build Main-Text Figure 2 (epistasis cycles split, floor saturation, additive dG types, 5-level ANOVA diagram & pooled stats).')
    ap.add_argument('--split', choices=('capped', 'mega'), default='capped')
    ap.add_argument('--cycles-scale', type=float, default=4.0, help='Rasterization scale for epistasis_cycles_split.svg (default: 4.0).')
    ap.add_argument('--levels-scale', type=float, default=3.0, help='Rasterization scale for epistasis_levels_5panel_anova.svg (default: 3.0).')
    args = ap.parse_args(argv)
    out = build_figure2(split=args.split, cycles_scale=args.cycles_scale, levels_scale=args.levels_scale)
    print(f'[main_figures:figure2] Saved {out}.{{png,pdf}}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
