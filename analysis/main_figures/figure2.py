#!/usr/bin/env python3
"""Build Main-Text Figure 2 (`analysis/results/00_main_text_figs/figure2.{png,pdf}`).

Layout:
  - Top row (a, b, c):
      a. Epistasis thermodynamic-cycle schematic (`_assets/epistasis_cycles_split.svg`).
      b. Label ΔG_additive vs δΔΔG density scatter with assay floor (`y = -x`, `dG_AB = 0`) and
         reporting cutoff (`y = -x - 1`, `dG_AB = -1`).
      c. Measured epistasis types as a function of label additive expectation ΔG
         (`alt_observed_additive_dG.csv`: `ΔG_wt + ΔΔG_A + ΔΔG_B`).
  - Bottom 5 rows (d left, e right; rotated 90 deg clockwise):
      d. Five-level epistasis hierarchy statistics in pooled form across all five levels
         (`naive_rho`, `beyond_rho`, `pair_rho`, `line_rho`, `cell_mag_pooled`) drawn as
         five stacked horizontal bar charts with crisp horizontal model labels and `dG_add > 0` ticks.
      e. Five-level epistasis ANOVA / residual decomposition schematic
         (`_assets/epistasis_levels_5row_anova.svg`), aligned row-for-row 1:1 to the right of Panel d.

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
from scipy.stats import gaussian_kde, pearsonr, spearmanr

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
    cb.set_label('density', fontsize=9.0)
    cb.ax.tick_params(labelsize=8.0)

    lo = min(float(np.percentile(xv, 0.2)), -3.6)
    hi = max(float(np.percentile(xv, 99.8)), 3.9)
    ylo = min(float(np.percentile(yv, 0.2)), -4.3)
    yhi = max(float(np.percentile(yv, 99.8)), 4.9)
    ax.set_xlim(lo, hi)
    ax.set_ylim(ylo, yhi)

    xx = np.array([lo, hi])
    ax.plot(xx, -xx, color='#c0392b', ls='--', lw=1.5, zorder=4, label='y = −x: ΔG_AB = 0 (unfolded floor)')
    ax.plot(xx, -xx - 1.0, color='#c0392b', ls=':', lw=1.5, zorder=4, label='y = −x − 1: ΔG_AB = −1 (assay cutoff)')

    rho_v = float(spearmanr(xv, yv)[0])
    r_v = float(pearsonr(xv, yv)[0])
    ax.text(
        0.04, 0.96,
        f'ρ = {rho_v:.2f}\nr = {r_v:.2f}\nn = {len(xv):,}',
        transform=ax.transAxes, va='top', ha='left', fontsize=8.8,
        bbox=dict(boxstyle='round,pad=0.28', fc='white', ec='#bbbbbb', alpha=0.92),
        zorder=6,
    )
    ax.legend(loc='lower left', fontsize=7.6, frameon=False, handlelength=2.2, labelspacing=0.35)
    ax.set_xlabel('ΔG_add = ΔG_wt + ΔΔG_A + ΔΔG_B (kcal/mol)', fontsize=9.2)
    ax.set_ylabel('measured δΔΔG (kcal/mol)', fontsize=9.2)
    ax.tick_params(labelsize=8.4)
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
    ax_top.set_ylabel('fraction of doubles', fontsize=9.2)
    ax_top.tick_params(axis='y', labelsize=8.4)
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
    leg_c = ax_top.legend(
        handles=handles, loc='lower left', fontsize=10.8, frameon=True,
        facecolor='white', framealpha=0.92, edgecolor='#cccccc',
        handlelength=1.0, handletextpad=0.35, labelspacing=0.18, borderpad=0.26,
    )
    for _lt in leg_c.get_texts():
        _lt._skip_min_text_floor = True  # compact legend (~4.3 pt apparent) fits cleanly inside 2c without overflowing right spine

    bin_df = df.groupby('z_bin', sort=False).first().reindex(bins)
    n_neg = bin_df['n_net_ddG_additive_negative'].to_numpy(float)
    n_pos = bin_df['n_net_ddG_additive_positive'].to_numpy(float)
    ax_bot.bar(xs - 0.19, n_neg, width=0.36, color='#888888', label="singles' ΣΔΔG < 0")
    ax_bot.bar(xs + 0.19, n_pos, width=0.36, color='#222222', label="singles' ΣΔΔG > 0")
    ax_bot.set_yscale('log')
    ax_bot.set_ylim(1.0, max(float(np.nanmax(n_neg)), float(np.nanmax(n_pos))) * 4.5)
    ax_bot.set_ylabel('n', fontsize=9.0)
    ax_bot.set_xlabel('additive ΔG = ΔG_wt + ΔΔG_A + ΔΔG_B (kcal/mol)', fontsize=9.2)
    ax_bot.set_xticks(xs)
    ax_bot.set_xticklabels(bins, rotation=42, ha='right', fontsize=7.6)
    ax_bot.tick_params(axis='y', labelsize=7.6)
    ax_bot.spines['top'].set_visible(False)
    ax_bot.spines['right'].set_visible(False)
    ax_bot.legend(loc='upper left', fontsize=6.8, frameon=True, facecolor='white', framealpha=0.88, edgecolor='none', handlelength=1.2, labelspacing=0.18, borderpad=0.2)
    return floor_share_total


def build_figure2(*, split: str = 'capped', cycles_scale: float = 4.0, levels_scale: float = 3.0) -> Path:
    """Build and save Main-Text Figure 2 (`00_main_text_figs/figure2.{png,pdf}`)."""
    supp_dir = results_dir('supplementary_figs', create=False)
    dual_csv = supp_dir / 'fig5_epistasis_levels_dual_minus_single_bootstrap_test.csv'
    T_p0 = pd.read_csv(dual_csv if dual_csv.exists() else supp_dir / 'fig5_epistasis_levels_p0_bootstrap_test.csv')

    p0_entries = p06.hier_entries_deployed_compact()

    img_a = _render_svg_to_rgb(REPO_ROOT / '_assets' / 'epistasis_cycles_split.svg', scale=cycles_scale)
    img_e = _render_svg_to_rgb(REPO_ROOT / '_assets' / 'epistasis_levels_5row_anova.svg', scale=levels_scale)

    # Full-page Nature 2-col aspect (17.8 x 23.6 in -> 180.0 x 238.7 mm at print width, scale = 0.3981)
    fig = plt.figure(figsize=(17.8, 23.6), facecolor='white')

    # --- Top row (a, b, c): y in [0.785, 0.980] ---
    gs_a = fig.add_gridspec(1, 1, left=0.020, right=0.320, top=0.980, bottom=0.785)
    ax_a = fig.add_subplot(gs_a[0, 0])
    ax_a.imshow(img_a, interpolation='lanczos')
    ax_a.set_axis_off()

    gs_b = fig.add_gridspec(1, 2, width_ratios=[1.0, 0.055], wspace=0.06,
                            left=0.376, right=0.630, top=0.974, bottom=0.800)
    ax_b = fig.add_subplot(gs_b[0, 0])
    cax_b = fig.add_subplot(gs_b[0, 1])
    n_epi = _draw_panel_b_scatter(ax_b, cax_b, split=split)

    gs_c = fig.add_gridspec(2, 1, height_ratios=[3.6, 1.0], hspace=0.08,
                            left=0.742, right=0.986, top=0.974, bottom=0.800)
    ax_c_top = fig.add_subplot(gs_c[0, 0])
    ax_c_bot = fig.add_subplot(gs_c[1, 0], sharex=ax_c_top)
    floor_share = _draw_panel_c_types(ax_c_top, ax_c_bot, split=split)

    # --- Bottom right (e): epistasis_levels_5row_anova.svg (820 x 1696) ---
    gs_e = fig.add_gridspec(1, 1, left=0.537, right=0.993, top=0.752, bottom=0.042)
    ax_e = fig.add_subplot(gs_e[0, 0])
    ax_e.imshow(img_e, interpolation='lanczos')
    ax_e.set_axis_off()

    # Draw once to resolve ax_e's exact aspect-preserved bounding box in figure coordinates
    fig.canvas.draw()
    pe_box = ax_e.get_position()

    # --- Bottom left (d): 5 stacked horizontal bar charts locked 1:1 vertically to Panel e's 5 SVG cards ---
    # Each SVG card has y0 in [8, 350, 692, 1034, 1376] and height 312 (top header 48 px, body 264 px).
    # Start each horizontal axes at cy + 36 (height 276) so its bold left title sits horizontally aligned
    # with the right card's colored header, and its bottom aligns pixel-for-pixel with the right card's bottom.
    svg_h = 1696.0
    svg_cards_y = [(8.0, 312.0), (350.0, 312.0), (692.0, 312.0), (1034.0, 312.0), (1376.0, 312.0)]
    left_d, width_d = 0.226, 0.278
    axes_d = np.empty(5, dtype=object)
    for i, (cy, ch) in enumerate(svg_cards_y):
        ax_y_top = pe_box.y1 - pe_box.height * ((cy + 30.0) / svg_h)
        ax_y_bot = pe_box.y1 - pe_box.height * ((cy + ch) / svg_h)
        axes_d[i] = fig.add_axes([left_d, ax_y_bot, width_d, ax_y_top - ax_y_bot])
    for i in range(1, 5):
        axes_d[i].sharex(axes_d[0])
    p06._draw_hierarchy_axes_horizontal(
        axes_d, T_p0, p0_entries, p06.LEVELS_CELL_MAG,
        overlay_sub0=True, yt_fontsize=12.6, val_fontsize=12.6, ttl_fontsize=13.6,
    )

    # --- Nature-style sub-figure annotations: a, b, c (top), d (bottom left), e (bottom right) ---
    fig.canvas.draw()
    pb = ax_b.get_position()
    pc = ax_c_top.get_position()

    y_top = 0.992
    y_de = pe_box.y1 + 0.012
    fig.text(0.008, y_top, 'a', ha='left', va='top', fontsize=15, fontweight='bold')
    fig.text(pb.x0 - 0.044, y_top, 'b', ha='left', va='top', fontsize=15, fontweight='bold')
    fig.text(pc.x0 - 0.044, y_top, 'c', ha='left', va='top', fontsize=15, fontweight='bold')
    fig.text(0.008, y_de, 'd', ha='left', va='top', fontsize=15, fontweight='bold')
    fig.text(pe_box.x0 - 0.006, y_de, 'e', ha='left', va='top', fontsize=15, fontweight='bold')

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
        f'b. Homology-Restricted MegaScale test doubles with both singles measured (n = {n_epi:,}, {nd} domains): unfolded-state floor (y = -x) and assay cutoff (y = -x - 1) induce a strong negative trend (rho = -0.64).\n'
        f'c. Share of measured epistasis types across label additive expectation bins dG_add = dG_wt + ddG_A + ddG_B (hatched: floor-influenced doubles with dG_add < 0, {100.0 * floor_share:.0f}%; bottom: log-scale counts split by sign of singles\' summed ddG).\n'
        f'd. Five-level pooled epistasis residual hierarchy benchmarks under the deployed two-model / cross-view epistasis definition (B = {B_val:,} joint domain x replicate bootstrap; vertical black ticks: unsaturated subset dG_add > 0; vertical red dotted line: -dG_add floor ceiling). '
        f'*ESM-MSR (Dual-WT adapters) is the context-only control scoring the mutated sequence with the WT-trained adapter (never trained on doubles). '
        f'All five levels are evaluated in pooled form (raw non-additivity rho, floor-corrected epistasis rho, site-pair rho across position-pair matrices >= 20 doubles, partner rho across site-pair-centered partner-identity row/column offsets >= 3 doubles, and mutant interaction rho pooled over all NaN-aware double-centered mutant-pair residual cells); '
        f'see Supplementary Fig. 5a for within-model epistasis (Dual_AB - Dual_add and SPURS -multi epistasis head).\n'
        f'e. Five-level nested 2-way OLS variance decomposition and residual-extraction schematic, aligned row-for-row beside Panel d (53.5% global floor trend, 21.9% site-pair, 17.4% partner main effects, 7.2% mutant-pair interaction + noise).\n'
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
