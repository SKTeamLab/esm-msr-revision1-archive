"""Plot controlled protein-size scaling benchmark results (RTX A4500 20 GB + 95%-card step/half-step + 40 GB quadratic fit).

Reads <in_dir>/<model>/results.csv produced by benchmark_size_scaling.py (RTX A4500 20 GB fixed slot + CPU-only WT-view)
plus <vram_ext_dir>/<model>/results.csv (95%-allowance single next-step / half-step B=1 VRAM point on RTX 5090 32 GB)
and generates:
  - analysis/results/10_inference_resources/03_size_scaling_vram_and_screening_a4500.{png,pdf}
  - analysis/results/00_main_text_figs/resource_scaling.{png,pdf}
  - analysis/results/10_inference_resources/size_scaling_a4500_all.csv
  - analysis/results/10_inference_resources/size_scaling_a4500_summary.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.image as mpimg
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.optimize import nnls

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[1]
sys.path.insert(0, str(_REPO_ROOT / 'src'))
sys.path.insert(0, str(_REPO_ROOT / 'analysis'))

from msr_analysis.paths import INFERENCE_RESOURCES_DIR, MAIN_TEXT_FIGS_DIR, MSR_ROOT  # noqa: E402
from msr_analysis import style  # noqa: E402
from msr_analysis.models import BY_NAME  # noqa: E402

style.setup()

# All ESM-MSR variants use black / neutral greys (no blue)
C_ESM_BLACK = '#111111'
C_ESM_DARK = '#4d4d4d'
C_ESM_MID = '#6e6e6e'
C_ESM_LIGHT = '#8c8c8c'
# Visually distinct crimson-magenta for the secondary-axis per-variant double-mutant cost curve
C_PER_VAR = '#c2185b'

SPECS = [
    dict(key='esm_msr_wt', label='ESM-MSR (WT-view)', color=C_ESM_BLACK, marker='s', hollow=True, ls='--', lw=2.2),
    dict(key='esm_msr_wt_cpu', label='ESM-MSR (WT-view, 6-core CPU)', color=C_ESM_MID, marker='s', hollow=True, ls=':', lw=2.1),
    dict(key='esm_msr_dual', label='ESM-MSR (Dual-view)', color=C_ESM_BLACK, marker='s', hollow=False, ls='-', lw=2.5),
    dict(key='esm_msr_indep', label='ESM-MSR (Indep. masking)', color=C_ESM_DARK, marker='s', hollow=False, ls='-', lw=2.1),
    dict(key='esm_msr_marg', label='ESM-MSR (Masked marginal)', color=C_ESM_LIGHT, marker='s', hollow=False, ls='-', lw=2.1),
    dict(key='spurs_single', label='SPURS (single)', color=BY_NAME['SPURS'].color, marker='s', hollow=True, ls='--', lw=1.9),
    dict(key='spurs_multi', label='SPURS-multi', color=BY_NAME['SPURS'].color, marker='s', hollow=False, ls='-', lw=2.0),
    dict(key='thermompnn_single', label='ThermoMPNN (SSM single)', color=BY_NAME['ThermoMPNN'].color, marker='s', hollow=True, ls='--', lw=1.9),
    dict(key='thermompnn_d', label='ThermoMPNN-D (SSM double)', color=BY_NAME['ThermoMPNN'].color, marker='s', hollow=False, ls='-', lw=2.0),
    dict(key='proteinmpnn', label='ProteinMPNN (zero-shot)', color=BY_NAME['ProteinMPNN'].color, marker='^', hollow=False, ls='-.', lw=2.0),
    dict(key='me_st1', label='Mutate Everything (Stage 1)', color=BY_NAME['MutateEverything'].color, marker='s', hollow=True, ls='--', lw=1.9),
    dict(key='me_st2', label='Mutate Everything (Stage 2)', color=BY_NAME['MutateEverything'].color, marker='s', hollow=False, ls='-', lw=2.0),
    dict(key='prosst', label='ProSST-2048 (zero-shot)', color=BY_NAME['ProSST'].color, marker='^', hollow=False, ls=':', lw=2.0),
    dict(key='geoddg', label='GeoDDG-3D (FASPR)', color=BY_NAME['GeoDDG-3D'].color, marker='o', hollow=False, ls='--', lw=2.1),
]

# Deduplicated model families for Panel B (models with identical B=1 VRAM merged into one curve; CPU RAM uses ram_rss_peak_gb)
VRAM_FAMILIES = [
    dict(key='esm_msr_wt', label='ESM-MSR (all GPU variants)', short='ESM-MSR (GPU)', color=C_ESM_BLACK, marker='s', hollow=False, ls='-', lw=2.4, z=6, mem_col='vram_min_alloc_gb'),
    dict(key='esm_msr_wt_cpu', label='ESM-MSR (WT-view, CPU RAM)', short='ESM-MSR (CPU RAM)', color=C_ESM_MID, marker='s', hollow=True, ls=':', lw=2.1, z=6, mem_col='ram_rss_peak_gb'),
    dict(key='me_st2', label='Mutate Everything (St1 / St2)', short='Mutate Everything', color=BY_NAME['MutateEverything'].color, marker='s', hollow=False, ls='-', lw=2.1, z=5, mem_col='vram_min_alloc_gb'),
    dict(key='prosst', label='ProSST-2048', short='ProSST-2048', color=BY_NAME['ProSST'].color, marker='^', hollow=False, ls=':', lw=2.1, z=4, mem_col='vram_min_alloc_gb'),
    dict(key='spurs_single', label='SPURS (single / multi)', short='SPURS', color=BY_NAME['SPURS'].color, marker='s', hollow=False, ls='-', lw=2.1, z=4, mem_col='vram_min_alloc_gb'),
    dict(key='proteinmpnn', label='ProteinMPNN', short='ProteinMPNN', color=BY_NAME['ProteinMPNN'].color, marker='^', hollow=False, ls='-.', lw=2.1, z=4, mem_col='vram_min_alloc_gb'),
    dict(key='thermompnn_d', label='ThermoMPNN / -D', short='ThermoMPNN / -D', color=BY_NAME['ThermoMPNN'].color, marker='s', hollow=False, ls='-', lw=2.1, z=4, mem_col='vram_min_alloc_gb'),
]

# Deduplicated single-mutant specs for Panel B (SPURS single only; CPU WT-view added; indep+marg & ME St1+St2 merged)
SINGLE_SPECS = [
    dict(key='esm_msr_dual', label='ESM-MSR (Dual-view)', color=C_ESM_BLACK, marker='s', hollow=False, ls='-', lw=2.5, z=6),
    dict(key='esm_msr_indep', label='ESM-MSR (Indep. / Marginal)', color=C_ESM_DARK, marker='s', hollow=False, ls='-', lw=2.1, z=6),
    dict(key='esm_msr_wt_cpu', label='ESM-MSR (WT-view, 6-CPU)', color=C_ESM_MID, marker='s', hollow=True, ls=':', lw=2.1, z=6),
    dict(key='esm_msr_wt', label='ESM-MSR (WT-view, GPU)', color=C_ESM_BLACK, marker='s', hollow=True, ls='--', lw=2.2, z=6),
    dict(key='me_st2', label='Mutate Everything (St1 / St2)', color=BY_NAME['MutateEverything'].color, marker='s', hollow=False, ls='-', lw=2.0, z=4),
    dict(key='prosst', label='ProSST-2048', color=BY_NAME['ProSST'].color, marker='^', hollow=False, ls=':', lw=2.0, z=4),
    dict(key='proteinmpnn', label='ProteinMPNN', color=BY_NAME['ProteinMPNN'].color, marker='^', hollow=False, ls='-.', lw=2.0, z=4),
    dict(key='spurs_single', label='SPURS (single)', color=BY_NAME['SPURS'].color, marker='s', hollow=True, ls='--', lw=2.0, z=4),
    dict(key='thermompnn_single', label='ThermoMPNN (SSM single)', color=BY_NAME['ThermoMPNN'].color, marker='s', hollow=True, ls='--', lw=1.9, z=4),
    dict(key='geoddg', label='GeoDDG-3D (FASPR)', color=BY_NAME['GeoDDG-3D'].color, marker='o', hollow=False, ls='--', lw=2.1, z=5),
]

# Double-mutant specs for Panel C (all 8 epistatic models are distinct)
DOUBLE_SPECS = [
    dict(key='esm_msr_dual', label='ESM-MSR (Dual-view)', color=C_ESM_BLACK, marker='s', hollow=False, ls='-', lw=2.5, z=6),
    dict(key='esm_msr_indep', label='ESM-MSR (Indep. masking)', color=C_ESM_DARK, marker='s', hollow=False, ls='-', lw=2.1, z=6),
    dict(key='esm_msr_marg', label='ESM-MSR (Masked marginal)', color=C_ESM_LIGHT, marker='s', hollow=False, ls='-', lw=2.1, z=6),
    dict(key='geoddg', label='GeoDDG-3D (FASPR)', color=BY_NAME['GeoDDG-3D'].color, marker='o', hollow=False, ls='--', lw=2.1, z=5),
    dict(key='proteinmpnn', label='ProteinMPNN', color=BY_NAME['ProteinMPNN'].color, marker='^', hollow=False, ls='-.', lw=2.0, z=4),
    dict(key='spurs_multi', label='SPURS-multi', color=BY_NAME['SPURS'].color, marker='s', hollow=False, ls='-', lw=2.0, z=4),
    dict(key='me_st2', label='Mutate Everything (St2)', color=BY_NAME['MutateEverything'].color, marker='s', hollow=False, ls='-', lw=2.0, z=4),
    dict(key='thermompnn_d', label='ThermoMPNN-D (SSM double)', color=BY_NAME['ThermoMPNN'].color, marker='s', hollow=False, ls='-', lw=2.0, z=4),
]

VRAM_TIERS = [16.0, 24.0, 32.0, 40.0]


def _plot_curve(ax, x, y, s, zorder=4, alpha=0.95, label=None):
    hollow = s.get('hollow', False)
    ax.plot(
        x, y,
        color=s['color'], ls=s['ls'], lw=s['lw'], alpha=alpha,
        marker=s['marker'], ms=5.7 if 'esm_msr' in s['key'] else 5.2,
        mfc='white' if hollow else s['color'],
        mec=s['color'], mew=1.5 if hollow else 0.7,
        label=s['label'] if label is None else label,
        zorder=zorder,
    )


def _fmt_dur(sec: float) -> str:
    if not np.isfinite(sec):
        return '—'
    if sec < 1:
        return f'{sec * 1e3:.0f} ms'
    if sec < 60:
        return f'{sec:.1f} s'
    if sec < 3600:
        return f'{sec / 60:.1f} m'
    if sec < 86400:
        return f'{sec / 3600:.1f} h'
    if sec < 86400 * 365:
        return f'{sec / 86400:.1f} d'
    return f'{sec / (86400 * 365):.1f} yr'


def _fmt_L(val: float) -> str:
    if not np.isfinite(val):
        return '—'
    if val >= 10000:
        return f'{val / 1000:.1f}k'
    if val >= 1000:
        return f'{val / 1000:.2f}k'
    return f'{int(round(val))}'


def load_all(in_dir: Path) -> pd.DataFrame:
    dfs = []
    for s in SPECS:
        p = in_dir / s['key'] / 'results.csv'
        if p.exists():
            dfs.append(pd.read_csv(p))
        else:
            jl = in_dir / s['key'] / 'results.jsonl'
            if jl.exists() and jl.stat().st_size > 0:
                dfs.append(pd.read_json(jl, lines=True))
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def load_vram_ext(ext_dir: Path | None) -> pd.DataFrame:
    if ext_dir is None or not ext_dir.exists():
        return pd.DataFrame()
    dfs = []
    for p in sorted(ext_dir.glob('*/results.csv')):
        d = pd.read_csv(p)
        if not d.empty:
            dfs.append(d)
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def load_rosetta_empirical(csv_path: Path | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load empirical Rosetta Cartesian ddG (3-iter) single-mutant runtimes across 317 PDBs and compute 6-CPU single/double estimates."""
    if csv_path is None or not csv_path.exists():
        return pd.DataFrame(), pd.DataFrame()
    rdf = pd.read_csv(csv_path).dropna(subset=['L', 'runtime_s'])
    per_pdb = rdf.groupby('pdb', as_index=False).agg(L=('L', 'first'), n=('runtime_s', 'size'), med_s=('runtime_s', 'median'))
    # Standalone FireProt/S669 runs include 3 WT + 3 MUT iterations -> amortized per-mutant 1-CPU time = med_s / 2
    per_pdb['per_mut_1cpu_s'] = per_pdb['med_s'] / 2.0
    per_pdb['single_6cpu_s'] = 19.0 * per_pdb['L'] * per_pdb['per_mut_1cpu_s'] / 6.0
    per_pdb['double_6cpu_s'] = 361.0 * (per_pdb['L'] * (per_pdb['L'] - 1.0) / 2.0) * per_pdb['per_mut_1cpu_s'] / 6.0
    bins = np.array([20, 48, 96, 160, 256, 384, 512, 768], dtype=float)
    per_pdb['L_bin'] = pd.cut(per_pdb['L'], bins=bins)
    binned = per_pdb.groupby('L_bin', observed=True).agg(
        L=('L', 'median'),
        single_6cpu_s=('single_6cpu_s', 'median'),
        double_6cpu_s=('double_6cpu_s', 'median'),
        n_pdbs=('pdb', 'size'),
    ).dropna().reset_index(drop=True)
    return per_pdb, binned


def fit_final3_quadratic(L_obs: np.ndarray, V_obs: np.ndarray) -> tuple[float, float, float]:
    """Fit non-negative quadratic V(L) = a + b*L + c*L^2 to the final 3 empirical B=1 measurements."""
    L3 = L_obs[-3:]
    V3 = V_obs[-3:]
    X = np.column_stack([np.ones_like(L3), L3, L3 ** 2])
    coef, _ = nnls(X, V3)
    return float(coef[0]), float(coef[1]), float(coef[2])


def solve_L_for_vram(a: float, b: float, c: float, target_gb: float) -> float:
    if target_gb <= a:
        return np.nan
    if c > 1e-14:
        return float((-b + np.sqrt(b * b + 4.0 * c * (target_gb - a))) / (2.0 * c))
    if b > 1e-14:
        return float((target_gb - a) / b)
    return np.nan


def compute_vram_fits(df: pd.DataFrame, df_ext: pd.DataFrame) -> list[dict]:
    """Combine A4500 power-of-two points with the single 95%-cap next/half-step point and fit the final 3 points."""
    out = []
    for fam in VRAM_FAMILIES:
        key = fam['key']
        mem_col = fam.get('mem_col', 'vram_min_alloc_gb')
        sub = df[df['model'] == key].sort_values('seq_len')
        if sub.empty or mem_col not in sub.columns:
            continue
        ok = sub[(sub['status'] == 'ok') & sub[mem_col].notna()].copy()
        if ok.empty:
            continue

        L_a4500 = ok['seq_len'].to_numpy(dtype=float)
        V_a4500 = ok[mem_col].to_numpy(dtype=float)

        L_ext, V_ext = np.array([]), np.array([])
        if mem_col == 'vram_min_alloc_gb' and not df_ext.empty:
            esub = df_ext[(df_ext['model'] == key) & (df_ext['status'] == 'ok')].sort_values('seq_len')
            esub = esub[esub['seq_len'] > (L_a4500.max() if len(L_a4500) else 0)].head(1)
            if len(esub):
                L_ext = esub['seq_len'].to_numpy(dtype=float)
                V_ext = esub['vram_min_alloc_gb'].to_numpy(dtype=float)

        L_all = np.concatenate([L_a4500, L_ext])
        V_all = np.concatenate([V_a4500, V_ext])
        a, b, c = fit_final3_quadratic(L_all, V_all)
        tier_L = {int(t): solve_L_for_vram(a, b, c, t) for t in VRAM_TIERS}

        out.append(dict(
            fam=fam,
            L_all=L_all, V_all=V_all,
            a=a, b=b, c=c,
            tier_L=tier_L,
        ))
    return out


def compute_dual_per_variant_ms(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-variant double-mutant inference cost (ms / variant = s / 1,000 variants)
    for ESM-MSR (Dual-view) across protein lengths L on RTX A4500 20 GB.

    At L = 32..256, `double_rate_vps` was timed directly on double mutants.
    At L = 512, 1024, exhaustive double-mutant screening exceeded the 24 h cap, so the
    identical single-forward-pass-per-variant MT throughput (`single_rate_vps`, which agrees
    with `double_rate_vps` to within <=0.4% across L = 32..256) gives the per-variant cost.
    """
    sub = df[(df['model'] == 'esm_msr_dual') & (df['status'] == 'ok')].sort_values('seq_len').copy()
    rows = []
    for _, r in sub.iterrows():
        L = float(r['seq_len'])
        dr = r.get('double_rate_vps', np.nan)
        sr = r.get('single_rate_vps', np.nan)
        if pd.notna(dr) and float(dr) > 0:
            rate = float(dr)
            source = 'double_rate_vps'
        elif pd.notna(sr) and float(sr) > 0:
            rate = float(sr)
            source = 'single_rate_vps'
        else:
            continue
        rows.append(dict(
            seq_len=L,
            rate_vps=rate,
            ms_per_var=1000.0 / rate,
            s_per_1k=1000.0 / rate,
            source=source,
        ))
    return pd.DataFrame(rows)


def _draw_vram_panel(ax_vram, fits: list[dict], *, nature_spec: bool = False) -> None:
    """Draw Minimum VRAM (B=1) vs Protein Length L panel."""
    fs_ann = 12.6 if nature_spec else 7.5
    fs_tile = 12.4 if nature_spec else 7.2
    fs_tick = 12.8 if nature_spec else 7.8
    fs_lbl = 14.2 if nature_spec else None
    max_L_vram = 65536.0
    xt_vram = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
    for f in fits:
        fam = f['fam']
        z = fam['z']
        hollow = fam.get('hollow', False)
        ax_vram.plot(
            f['L_all'], f['V_all'],
            color=fam['color'], ls=fam['ls'], lw=fam['lw'], alpha=0.95,
            marker=fam['marker'], ms=5.6 if 'esm_msr' in fam['key'] else 5.0,
            mfc='white' if hollow else fam['color'],
            mec=fam['color'], mew=1.5 if hollow else 0.7,
            label=fam['label'], zorder=z,
        )
        L_start = float(f['L_all'][-1])
        V_start = float(f['V_all'][-1])
        L_end = solve_L_for_vram(f['a'], f['b'], f['c'], 44.0)
        if np.isfinite(L_end) and L_end > L_start:
            L_grid = np.geomspace(L_start, min(L_end, max_L_vram * 1.15), 80)
            V_grid = f['a'] + f['b'] * L_grid + f['c'] * (L_grid ** 2)
            V_grid = V_grid + (V_start - V_grid[0]) * np.exp(-3.0 * (L_grid - L_start) / max(1.0, L_end - L_start))
            ax_vram.plot(L_grid, V_grid, color=fam['color'], ls='--', lw=1.4, alpha=0.62, zorder=z - 1)

    lbl_bg = dict(facecolor='white', edgecolor='none', alpha=0.85, pad=0.8)
    tier_specs = (
        [
            (16.0, '#777777', ':',  28, 'left'),
            (24.0, '#666666', '--', 28, 'left'),
            (32.0, '#444444', '--', 28, 'left'),
            (40.0, '#222222', '-',  28, 'left'),
        ]
        if nature_spec else
        [
            (16.0, '#777777', ':',  28,           'left'),
            (24.0, '#666666', '--', 28,           'left'),
            (32.0, '#444444', '--', 65536 * 1.18, 'right'),
            (40.0, '#222222', '-',  65536 * 1.18, 'right'),
        ]
    )
    for tv, col, lstyle, x_pos, ha_s in tier_specs:
        ax_vram.axhline(tv, color=col, ls=lstyle, lw=1.0, alpha=0.82, zorder=2)
        ax_vram.text(
            x_pos, tv + 0.45, f'{int(tv)} GB', fontsize=fs_ann, color=col,
            fontweight='bold', ha=ha_s, va='bottom', bbox=lbl_bg, zorder=9,
        )

    ax_vram.axvspan(2048, max_L_vram * 1.30, color='#f2f2f2', zorder=0)
    ax_vram.axvline(2048, color='#aaaaaa', ls=':', lw=0.9, zorder=1)
    if nature_spec:
        ax_vram.text(
            65536 * 1.12, 5.2, 'tiled\nextensions',
            fontsize=fs_tile, color='#666666', va='center', ha='right', zorder=8,
        )
    else:
        ax_vram.text(2048 * 1.10, 11.2, 'tiled\nextensions', fontsize=fs_tile, color='#777777', va='center', ha='left')

    ax_vram.set_xscale('log')
    ax_vram.set_xlim(24, max_L_vram * 1.30)
    ax_vram.set_ylim(0, 44.5)
    ax_vram.set_xticks(xt_vram)
    if nature_spec:
        ax_vram.set_xticklabels(
            [f'{v // 1024}k' if v >= 8192 else str(v) for v in xt_vram],
            fontsize=fs_tick, rotation=45, ha='right', rotation_mode='anchor',
        )
        ax_vram.tick_params(axis='y', labelsize=fs_tick)
    else:
        ax_vram.set_xticklabels([f'{v // 1024}k' if v >= 8192 else str(v) for v in xt_vram], fontsize=fs_tick, rotation=30, ha='right')
    ax_vram.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax_vram.set_xlabel('Protein length $L$ (residues, log scale)', fontsize=fs_lbl)
    ax_vram.set_ylabel('Minimum peak VRAM / CPU RAM at $B=1$ (GB)', fontsize=fs_lbl)
    ax_vram.grid(True, color=style.GRID, lw=0.6, zorder=0)


def _draw_singles_panel(
    ax_1m,
    df: pd.DataFrame,
    rosetta_pdb: pd.DataFrame | None = None,
    rosetta_bin: pd.DataFrame | None = None,
    *,
    nature_spec: bool = False,
) -> None:
    """Draw full single-mutant screen time (19L variants) vs Protein Length L."""
    fs_ann = 12.5 if nature_spec else 7.3
    fs_tick = 12.8 if nature_spec else 7.8
    fs_lbl = 14.2 if nature_spec else None
    max_L_scr = 32768.0
    xt_scr = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
    for s in SINGLE_SPECS:
        sub = df[(df['model'] == s['key']) & (df['status'] == 'ok')].sort_values('seq_len')
        ok = sub[sub['single_screen_s'].notna() & (sub['single_screen_s'] > 0)]
        if ok.empty:
            continue
        _plot_curve(ax_1m, ok['seq_len'], ok['single_screen_s'], s, zorder=s['z'])
    c_ros = BY_NAME['Rosetta'].color
    if rosetta_pdb is not None and not rosetta_pdb.empty:
        ax_1m.scatter(
            rosetta_pdb['L'], rosetta_pdb['single_6cpu_s'],
            s=11, marker='o', color=c_ros, alpha=0.20, edgecolors='none', zorder=2,
        )
    if rosetta_bin is not None and not rosetta_bin.empty:
        ax_1m.plot(
            rosetta_bin['L'], rosetta_bin['single_6cpu_s'],
            color=c_ros, ls='--', lw=2.1, alpha=0.95,
            marker='o', ms=5.4, mfc=c_ros, mec=c_ros, mew=0.7,
            label='Rosetta (Cartesian ddG, 6-CPU est.)', zorder=5,
        )
    ax_1m.axvspan(2048, max_L_scr * 1.30, color='#f2f2f2', zorder=0)
    ax_1m.axvline(2048, color='#aaaaaa', ls=':', lw=0.9, zorder=1)
    for yref, txt in [(0.1, '0.1 s'), (1.0, '1 s'), (60.0, '1 min'), (3600.0, '1 h'), (86400.0, '1 d'), (86400.0 * 30, '1 mo')]:
        ax_1m.axhline(yref, color='#888888', ls=':', lw=0.75, zorder=1)
        ax_1m.text(max_L_scr * 1.15, yref * 1.18, txt, fontsize=fs_ann, color='#666666', ha='right')
    ax_1m.set_xscale('log')
    ax_1m.set_yscale('log')
    ax_1m.set_xlim(24, max_L_scr * 1.30)
    ax_1m.set_ylim(5e-3, 8e6)
    ax_1m.set_xticks(xt_scr)
    if nature_spec:
        ax_1m.set_xticklabels(
            [f'{v // 1024}k' if v >= 8192 else str(v) for v in xt_scr],
            fontsize=fs_tick, rotation=45, ha='right', rotation_mode='anchor',
        )
        ax_1m.tick_params(axis='y', labelsize=fs_tick)
    else:
        ax_1m.set_xticklabels([f'{v // 1024}k' if v >= 8192 else str(v) for v in xt_scr], fontsize=fs_tick, rotation=30, ha='right')
    ax_1m.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax_1m.set_xlabel('Protein length $L$ (residues, log scale)', fontsize=fs_lbl)
    ax_1m.set_ylabel('Single-mutant screen ($19L$) time (s)', fontsize=fs_lbl)
    ax_1m.grid(True, color=style.GRID, lw=0.6, zorder=0)


def _draw_doubles_panel(
    ax_2m,
    df: pd.DataFrame,
    rosetta_bin: pd.DataFrame | None = None,
    show_per_var: bool = True,
    *,
    nature_spec: bool = False,
):
    """Draw full double-mutant screen time (left y-axis) plus per-variant ESM-MSR Dual-view cost (right y-axis)."""
    fs_cap = 12.4 if nature_spec else 7.5
    fs_ann = 12.5 if nature_spec else 7.1
    fs_call = 12.8 if nature_spec else 7.6
    fs_tick = 12.8 if nature_spec else 7.8
    fs_rtick = 12.8 if nature_spec else 8.0
    fs_lbl = 14.2 if nature_spec else None
    fs_rlbl = 14.0 if nature_spec else 8.8
    max_L_scr = 32768.0
    xt_scr = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
    CAP_24H = 86400.0
    c_ros = BY_NAME['Rosetta'].color

    for s in DOUBLE_SPECS:
        sub = df[(df['model'] == s['key']) & (df['status'] == 'ok')].sort_values('seq_len')
        ok = sub[sub['double_screen_s'].notna() & (sub['double_screen_s'] > 0)]
        if ok.empty:
            continue
        above = ok[ok['double_screen_s'] >= CAP_24H]
        if len(above):
            cutoff_L = float(above['seq_len'].iloc[0])
            ok_plot = ok[ok['seq_len'] <= cutoff_L]
            _plot_curve(ax_2m, ok_plot['seq_len'], ok_plot['double_screen_s'], s, zorder=s['z'])
        else:
            _plot_curve(ax_2m, ok['seq_len'], ok['double_screen_s'], s, zorder=s['z'])
    if rosetta_bin is not None and not rosetta_bin.empty:
        r0 = rosetta_bin.iloc[0]
        ax_2m.plot(
            [float(r0['L'])], [float(r0['double_6cpu_s'])],
            color=c_ros, ls='none', marker='o', ms=6.0, mfc=c_ros, mec=c_ros, mew=0.8, zorder=5,
        )
    wt_ok = df[(df['model'] == 'esm_msr_wt') & (df['status'] == 'ok')].sort_values('seq_len')
    if len(wt_ok):
        wt_spec = next(s for s in SINGLE_SPECS if s['key'] == 'esm_msr_wt')
        _plot_curve(ax_2m, wt_ok['seq_len'], wt_ok['single_screen_s'], wt_spec, zorder=5, alpha=0.90, label='ESM-MSR WT-view (additive only)')

    ax_2m.axvspan(2048, max_L_scr * 1.30, color='#f2f2f2', zorder=0)
    ax_2m.axvline(2048, color='#aaaaaa', ls=':', lw=0.9, zorder=1)
    ax_2m.axhline(CAP_24H, color=style.RING, ls='--', lw=1.3, zorder=7)
    ax_2m.axhspan(CAP_24H, 2e7, color=style.RING, alpha=0.07, zorder=0)
    ax_2m.text(
        0.47 if nature_spec else 0.84, 0.962,
        '24 h cap\n(exhaustive impractical)' if nature_spec else '24 h cap (exhaustive impractical)',
        transform=ax_2m.transAxes, fontsize=fs_cap, color=style.RING, fontweight='bold',
        va='top', ha='center' if nature_spec else 'right',
        bbox=dict(boxstyle='round,pad=0.22', facecolor='#fdf2f2', edgecolor=style.RING, alpha=0.92, lw=0.6),
        zorder=10,
    )
    for yref, txt in [(1.0, '1 s'), (60.0, '1 min'), (3600.0, '1 h'), (86400.0, '24 h'), (86400.0 * 30, '1 mo')]:
        if yref != CAP_24H:
            ax_2m.axhline(yref, color='#888888', ls=':', lw=0.75, zorder=1)
        ax_2m.text(max_L_scr * 1.12, yref * 1.18, txt, fontsize=fs_ann, color=style.RING if yref == CAP_24H else '#666666', ha='right')
    ax_2m.set_xscale('log')
    ax_2m.set_yscale('log')
    ax_2m.set_xlim(24, max_L_scr * 1.30)
    ax_2m.set_ylim(2e-2, 2e7)
    ax_2m.set_xticks(xt_scr)
    if nature_spec:
        ax_2m.set_xticklabels(
            [f'{v // 1024}k' if v >= 8192 else str(v) for v in xt_scr],
            fontsize=fs_tick, rotation=45, ha='right', rotation_mode='anchor',
        )
        ax_2m.tick_params(axis='y', labelsize=fs_tick)
    else:
        ax_2m.set_xticklabels([f'{v // 1024}k' if v >= 8192 else str(v) for v in xt_scr], fontsize=fs_tick, rotation=30, ha='right')
    ax_2m.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax_2m.set_xlabel('Protein length $L$ (residues, log scale)', fontsize=fs_lbl)
    ax_2m.set_ylabel('Double-mutant screen ($361\\binom{L}{2}$) time (s)', fontsize=fs_lbl)
    ax_2m.grid(True, color=style.GRID, lw=0.6, zorder=0)

    ax_r = None
    if show_per_var:
        pv = compute_dual_per_variant_ms(df)
        if not pv.empty:
            ax_r = ax_2m.twinx()
            ax_r.set_yscale('log')
            ax_r.set_ylim(0.3, 3.0e3)
            ax_r.set_yticks([1.0, 10.0, 100.0, 1000.0])
            ax_r.set_yticklabels(['1', '10', '100', '1,000'], fontsize=fs_rtick, color=C_PER_VAR)
            ax_r.yaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
            ax_r.yaxis.set_minor_formatter(mticker.NullFormatter())
            ax_r.spines['right'].set_visible(True)
            ax_r.spines['right'].set_color(C_PER_VAR)
            ax_r.spines['right'].set_linewidth(1.1)
            ax_r.spines['top'].set_visible(False)
            ax_r.spines['left'].set_visible(False)
            ax_r.spines['bottom'].set_visible(False)
            ax_r.tick_params(axis='y', colors=C_PER_VAR, which='both', labelsize=fs_rtick)
            ax_r.set_ylabel(
                'ESM-MSR Dual-view per-variant cost (ms)',
                color=C_PER_VAR, fontsize=fs_rlbl, fontweight='semibold', labelpad=5,
            )

            # Distinct crimson-magenta curve with white halo casing + clean circle markers
            halo = [pe.Stroke(linewidth=4.8, foreground='white', alpha=0.92), pe.Normal()]
            ax_r.plot(
                pv['seq_len'], pv['ms_per_var'],
                color=C_PER_VAR, ls='-', lw=2.6, alpha=0.98,
                marker='o', ms=6.2, mfc=C_PER_VAR, mec='white', mew=1.1,
                path_effects=halo, zorder=12,
                label='ESM-MSR Dual-view per-variant cost (right axis)',
            )
            # Clean ms-only annotations in open space (zero data blocked):
            #   1) L = 256 (typical protein length): long connecting line into open lower-right white space
            #   2) L = 1,024: placed cleanly inside the red impractical zone above the 24 h cap
            call_bg = dict(boxstyle='round,pad=0.20', facecolor='white', edgecolor=C_PER_VAR, alpha=0.95, lw=0.75)
            r_mid = pv[pv['seq_len'] == 256.0]
            if not r_mid.empty:
                rm = r_mid.iloc[0]
                ax_r.annotate(
                    f"{rm['ms_per_var']:.1f} ms",
                    xy=(float(rm['seq_len']), float(rm['ms_per_var'])),
                    xytext=(3400.0, 2.2),
                    fontsize=fs_call, fontweight='bold', color=C_PER_VAR,
                    ha='center', va='center', bbox=call_bg,
                    arrowprops=dict(
                        arrowstyle='->', color=C_PER_VAR, lw=1.05,
                        connectionstyle='arc3,rad=-0.10', shrinkA=2, shrinkB=5,
                    ),
                    zorder=13,
                )
            r_hi = pv.iloc[-1]
            ax_r.annotate(
                f"{r_hi['ms_per_var']:.0f} ms",
                xy=(float(r_hi['seq_len']), float(r_hi['ms_per_var'])),
                xytext=(2150.0, 620.0) if nature_spec else (1550.0, 680.0),
                fontsize=fs_call, fontweight='bold', color=C_PER_VAR,
                ha='center' if nature_spec else 'left', va='center', bbox=call_bg,
                arrowprops=dict(arrowstyle='->', color=C_PER_VAR, lw=1.05, shrinkA=2, shrinkB=5),
                zorder=13,
            )
    return ax_r


def _build_legend_handles(panel_mode: str = 'fig5') -> list[Line2D]:
    """Return unified legend handles with panel cross-references for either fig5 (b-d) or 3-panel (a-c)."""
    p_vram, p_1m, p_2m = ('b', 'c', 'd') if panel_mode == 'fig5' else ('a', 'b', 'c')
    return [
        Line2D([0], [0], color=C_ESM_BLACK, marker='s', ms=5.6, mfc=C_ESM_BLACK, mec=C_ESM_BLACK, ls='-', lw=2.4, label=f'ESM-MSR (Dual-view; {p_vram}: all GPU)'),
        Line2D([0], [0], color=C_ESM_DARK, marker='s', ms=5.5, mfc=C_ESM_DARK, mec=C_ESM_DARK, ls='-', lw=2.1, label=f'ESM-MSR (Indep. masking; {p_1m}: +Marginal)'),
        Line2D([0], [0], color=C_ESM_LIGHT, marker='s', ms=5.5, mfc=C_ESM_LIGHT, mec=C_ESM_LIGHT, ls='-', lw=2.1, label=f'ESM-MSR (Masked marginal, {p_2m})'),
        Line2D([0], [0], color=C_ESM_BLACK, marker='s', ms=5.5, mfc='white', mec=C_ESM_BLACK, mew=1.5, ls='--', lw=2.2, label=f'ESM-MSR (WT-view, GPU; {p_2m}: additive only)'),
        Line2D([0], [0], color=C_ESM_MID, marker='s', ms=5.5, mfc='white', mec=C_ESM_MID, mew=1.5, ls=':', lw=2.1, label=f'ESM-MSR (WT-view, 6-core CPU, {p_vram}–{p_1m})'),
        Line2D([0], [0], color=C_PER_VAR, marker='o', ms=6.0, mfc=C_PER_VAR, mec='white', mew=1.0, ls='-', lw=2.5, label=f'ESM-MSR Dual-view per-variant ({p_2m}, right axis)'),
        Line2D([0], [0], color=BY_NAME['SPURS'].color, marker='s', ms=5.2, mfc=BY_NAME['SPURS'].color, mec=BY_NAME['SPURS'].color, ls='-', lw=2.0, label=f'SPURS-multi (hollow: single, {p_1m})'),
        Line2D([0], [0], color=BY_NAME['ThermoMPNN'].color, marker='s', ms=5.4, mfc=BY_NAME['ThermoMPNN'].color, mec=BY_NAME['ThermoMPNN'].color, ls='-', lw=2.0, label='ThermoMPNN-D (hollow: single SSM)'),
        Line2D([0], [0], color=BY_NAME['ProteinMPNN'].color, marker='^', ms=5.4, mfc=BY_NAME['ProteinMPNN'].color, mec=BY_NAME['ProteinMPNN'].color, ls='-.', lw=2.0, label='ProteinMPNN (zero-shot)'),
        Line2D([0], [0], color=BY_NAME['MutateEverything'].color, marker='s', ms=5.4, mfc=BY_NAME['MutateEverything'].color, mec=BY_NAME['MutateEverything'].color, ls='-', lw=2.0, label=f'Mutate Everything (St2; {p_vram}–{p_1m}: St1/St2)'),
        Line2D([0], [0], color=BY_NAME['ProSST'].color, marker='^', ms=5.4, mfc=BY_NAME['ProSST'].color, mec=BY_NAME['ProSST'].color, ls=':', lw=2.0, label='ProSST-2048 (zero-shot)'),
        Line2D([0], [0], color=BY_NAME['GeoDDG-3D'].color, marker='o', ms=5.4, mfc=BY_NAME['GeoDDG-3D'].color, mec=BY_NAME['GeoDDG-3D'].color, ls='--', lw=2.1, label=f'GeoDDG-3D (FASPR, {p_1m}–{p_2m})'),
        Line2D([0], [0], color=BY_NAME['Rosetta'].color, marker='o', ms=5.4, mfc=BY_NAME['Rosetta'].color, mec=BY_NAME['Rosetta'].color, ls='--', lw=2.1, label=f'Rosetta (6-CPU est., {p_1m}–{p_2m})'),
        Line2D([0], [0], color='#555555', ls='--', lw=1.4, label=f'Panel {p_vram}: final-3-point quadratic fit to 40 GB'),
    ]


def plot_scaling(
    df: pd.DataFrame,
    df_ext: pd.DataFrame,
    out_dir: Path,
    rosetta_pdb: pd.DataFrame | None = None,
    rosetta_bin: pd.DataFrame | None = None,
) -> tuple[Path, list[dict]]:
    """Generate the standalone 1x3 resource-scaling figure under 10_inference_resources/."""
    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.8))
    ax_vram, ax_1m, ax_2m = axes
    fits = compute_vram_fits(df, df_ext)

    _draw_vram_panel(ax_vram, fits)
    _draw_singles_panel(ax_1m, df, rosetta_pdb=rosetta_pdb, rosetta_bin=rosetta_bin)
    _draw_doubles_panel(ax_2m, df, rosetta_bin=rosetta_bin, show_per_var=True)

    fig.tight_layout(rect=(0.005, 0.155, 0.992, 0.945), w_pad=2.8)
    fig.canvas.draw()
    y_lbl = max(ax.get_position().y1 for ax in axes) + 0.042
    for ax_p, letter in zip(axes, ('a', 'b', 'c')):
        pos = ax_p.get_position()
        x_lbl = max(0.005, pos.x0 - 0.042)
        fig.text(x_lbl, y_lbl, letter, ha='left', va='top', fontsize=15, fontweight='bold')

    fig.legend(
        handles=_build_legend_handles(panel_mode='3panel'),
        loc='upper center', bbox_to_anchor=(0.5, 0.148),
        ncol=5, fontsize=7.4, frameon=False, columnspacing=1.0,
    )

    stem = out_dir / '03_size_scaling_vram_and_screening_a4500'
    style.save(fig, stem, close=True)
    return stem, fits


def plot_figure5(
    df: pd.DataFrame,
    df_ext: pd.DataFrame,
    main_text_dir: Path,
    panel_a_img: Path,
    panel_a_gui_img: Path | None = None,
    rosetta_pdb: pd.DataFrame | None = None,
    rosetta_bin: pd.DataFrame | None = None,
) -> tuple[Path, list[dict]]:
    """Generate Main Figure 5 (2-row stacked layout: full-width Panel a on top, 1x3 Panels b-d below):
      a: ChimeraX-ESM-MSR post-screening 3D visualization of E. coli FecA signaling domain
         (2D1U, 72 aa; AlphaFold structure from the homology-restricted MegaScale test set;
         WT-only screen, PRGn backbone coloring by per-position best additive ddG, top 6
         stabilizing non-Cys/Pro single mutants >= +0.75 kcal/mol + 3.5 A nearby contacting
         WT residues) paired with the ChimeraX-ESM-MSR Visualization GUI panel
      b: Minimum peak allocated GPU VRAM / CPU RAM at B=1 vs protein length L
      c: Full single-mutant screen (19L variants) time vs protein length L
      d: Full double-mutant screen time (left axis) + ESM-MSR Dual-view per-variant cost in ms (right axis)
    """
    fig = plt.figure(figsize=(17.0, 17.4))
    # Bottom row: 1x3 resource-scaling panels (b, c, d) with generous gutters and room for d's right y-axis
    gs_bot = fig.add_gridspec(
        1, 3,
        left=0.064, right=0.928, bottom=0.148, top=0.412,
        wspace=0.35,
    )
    ax_vram = fig.add_subplot(gs_bot[0, 0])
    ax_1m = fig.add_subplot(gs_bot[0, 1])
    ax_2m = fig.add_subplot(gs_bot[0, 2])
    fits = compute_vram_fits(df, df_ext)

    # ---- Panels b, c, d: Resource scaling (explicit Nature-standard typography: scale ~0.42x at 180 mm) ----
    _draw_vram_panel(ax_vram, fits, nature_spec=True)
    _draw_singles_panel(ax_1m, df, rosetta_pdb=rosetta_pdb, rosetta_bin=rosetta_bin, nature_spec=True)
    _draw_doubles_panel(ax_2m, df, rosetta_bin=rosetta_bin, show_per_var=True, nature_spec=True)
    fig.canvas.draw()

    # ---- Panel a: Full-width top level — 3D FecA domain 2D1U (left) + Visualization GUI panel (right) ----
    if not panel_a_img.exists():
        raise FileNotFoundError(f'Missing Panel a screenshot: {panel_a_img}')
    img_raw = mpimg.imread(str(panel_a_img))
    # Trim unused white strip at top of 2000x2200 render so 2D1U fills the vertical canvas generously
    crop_top = int(round(img_raw.shape[0] * 0.145))
    img_3d = img_raw[crop_top:, :, :]
    H3, W3 = img_3d.shape[:2]

    pos_b0 = ax_vram.get_position()
    pos_d0 = ax_2m.get_position()
    slot_x0 = pos_b0.x0 - 0.008
    slot_x1 = pos_d0.x1
    slot_y0 = 0.462
    slot_y1 = 0.972
    slot_h = slot_y1 - slot_y0
    fig_w_in, fig_h_in = fig.get_size_inches()

    has_gui = panel_a_gui_img is not None and panel_a_gui_img.exists()
    if has_gui:
        img_gui = mpimg.imread(str(panel_a_gui_img))
        Hg, Wg = img_gui.shape[:2]
        # Exact figure-coordinate widths of 3D render and GUI panel at matched full slot height
        gap_fig = 0.056
        avail_w_fig = (slot_x1 - slot_x0) - gap_fig
        # Fit height so paired visuals span [slot_x0, slot_x1] without exceeding slot_h
        needed_h_fig = avail_w_fig / ((fig_h_in / fig_w_in) * (W3 / H3 + Wg / Hg))
        actual_h = min(slot_h, needed_h_fig)
        w_3d_fig = actual_h * (fig_h_in / fig_w_in) * (W3 / H3)
        gui_w_fig = actual_h * (fig_h_in / fig_w_in) * (Wg / Hg)
        total_a_w = w_3d_fig + gap_fig + gui_w_fig
        x_start = 0.5 * (slot_x0 + slot_x1) - total_a_w / 2.0
        y_start = slot_y0 + 0.5 * (slot_h - actual_h)

        ax_a = fig.add_axes([x_start, y_start, w_3d_fig, actual_h])
        ax_gui = fig.add_axes([x_start + w_3d_fig + gap_fig, y_start, gui_w_fig, actual_h])
        ax_gui.imshow(img_gui, interpolation='lanczos')
        ax_gui.set_xticks([])
        ax_gui.set_yticks([])
        for sp in ax_gui.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor('#b8c0cc')
            sp.set_linewidth(0.85)
        ax_gui.set_facecolor('white')
        slot_y1 = y_start + actual_h
    else:
        w_3d_fig = slot_h * (fig_h_in / fig_w_in) * (W3 / H3)
        x_start = 0.50 - w_3d_fig / 2.0
        ax_a = fig.add_axes([x_start, slot_y0, w_3d_fig, slot_h])

    ax_a.imshow(img_3d, interpolation='lanczos')
    ax_a.set_xlim(0, W3)
    ax_a.set_ylim(H3, 0)
    ax_a.set_aspect('equal', adjustable='box')
    ax_a.set_xticks([])
    ax_a.set_yticks([])
    for sp in ax_a.spines.values():
        sp.set_visible(False)
    ax_a.set_facecolor('white')

    # Vector mutation callout labels placed strictly OUTSIDE the protein silhouette (zero residues blocked)
    # Coordinates are fractions of the cropped (W3, H3) 3D image
    mut_lbl_bg = dict(boxstyle='round,pad=0.18', facecolor='white', edgecolor='#1b7837', alpha=0.94, lw=0.75)
    mut_callouts = [
        # (label, (tip_x_frac, tip_y_frac), (txt_x_frac, txt_y_frac), ha, rad)
        ('S20F (+1.23)', (0.408, 0.195), (0.015, 0.115), 'left', 0.0),
        ('H19L (+0.76)', (0.370, 0.258), (0.015, 0.255), 'left', 0.0),
        ('E46W (+1.22)', (0.438, 0.495), (0.015, 0.710), 'left', 0.12),
        ('S25I (+0.95)', (0.788, 0.285), (0.988, 0.165), 'right', 0.0),
        ('P62Y (+0.79)', (0.728, 0.352), (0.988, 0.445), 'right', 0.0),
        ('D10W (+0.94)', (0.618, 0.440), (0.988, 0.755), 'right', -0.18),
    ]
    for txt, (tx, ty), (lx, ly), ha_s, rad in mut_callouts:
        ap_kw = dict(arrowstyle='->', color='#1b7837', lw=1.1, shrinkA=1, shrinkB=3)
        if rad != 0.0:
            ap_kw['connectionstyle'] = f'arc3,rad={rad}'
        ax_a.annotate(
            txt,
            xy=(tx * W3, ty * H3),
            xytext=(lx * W3, ly * H3),
            fontsize=13.8, fontweight='bold', color='#14532d',
            ha=ha_s, va='center', bbox=mut_lbl_bg,
            arrowprops=ap_kw,
            zorder=10,
        )

    fig.canvas.draw()

    # Nature-style lowercase bold panel letters aligned cleanly above top-left of each panel
    pos_b = ax_vram.get_position()
    pos_c = ax_1m.get_position()
    pos_d = ax_2m.get_position()

    y_row0 = slot_y1 + 0.012
    y_row1 = max(pos_b.y1, pos_c.y1, pos_d.y1) + 0.032
    x_a = 0.008
    x_b = 0.008
    x_c = max(0.010, pos_c.x0 - 0.056)
    x_d = max(0.010, pos_d.x0 - 0.056)
    for x_l, y_l, letter in [
        (x_a, y_row0, 'a'),
        (x_b, y_row1, 'b'),
        (x_c, y_row1, 'c'),
        (x_d, y_row1, 'd'),
    ]:
        fig.text(x_l, y_l, letter, ha='left', va='top', fontsize=19.2, fontweight='bold')

    fig.legend(
        handles=_build_legend_handles(panel_mode='fig5'),
        loc='upper center', bbox_to_anchor=(0.50, 0.084),
        ncol=4, fontsize=12.4, frameon=False, columnspacing=0.68, handlelength=1.6, handletextpad=0.38,
    )

    main_stem = main_text_dir / 'figure5'
    style.save(fig, main_stem, close=True)
    return main_stem, fits


def write_figure5_annotations(main_text_dir: Path, df: pd.DataFrame, fits: list[dict]) -> None:
    """Write companion plain-text annotations for Main Figure 5 and panels a-d."""
    ann_dir = main_text_dir / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)
    pv = compute_dual_per_variant_ms(df)
    pv_str = ', '.join(
        f'L={int(r.seq_len)}: {r.ms_per_var:.2f} ms/var ({r.ms_per_var:.1f} s / 1,000 doubles)'
        for r in pv.itertuples()
    )

    (ann_dir / 'figure5_panel_a.txt').write_text(
        'Figure 5, Panel a: ChimeraX-ESM-MSR interactive post-screening 3D visualization and Visualization GUI\n'
        '\n'
        'Description:\n'
        '  Left: UCSF ChimeraX 1.11.1 rendering of the AlphaFold structure of E. coli FecA N-terminal signaling domain\n'
        '  (2D1U, 72 aa; homology-restricted MegaScale test set, single-mutant Spearman rho = 0.867 across 1,212\n'
        '  uncensored singles; 3-seed mean 0.869) produced via the ChimeraX-ESM-MSR plugin GUI (v0.5.0) after\n'
        '  running a WT-only single-mutant site-saturation screen (1,368 variants; 1,227 non-Cys/Pro;\n'
        '  LoRA_models/esm-msr-small/lora_seed1.safetensors, --skip_reverse, float32 on CPU). Enabling "Color\n'
        '  Backbone by Highest Additive ddG" maps each residue\'s best non-Cys/Pro single-mutant prediction onto\n'
        '  the colorblind-safe Purple-White-Green (PRGn) palette (range [-1.20, +1.20] kcal/mol),\n'
        '  revealing mutation-sensitive purple regions and stabilizable green sites. At the +0.75 kcal/mol stabilizing\n'
        '  threshold (and -10.00 kcal/mol destabilizing threshold, hiding destabilizing sticks), the top 6 stabilizing\n'
        '  non-Cys/Pro positions are displayed as green score-colored sidechains (heteroatoms by element): S20F (+1.23,\n'
        '  exp +2.00), E46W (+1.22, exp +0.70), S25I (+0.95, exp +1.42), D10W (+0.94, exp +0.86), P62Y (+0.79, exp\n'
        '  +1.59), and H19L (+0.76, exp +0.91 kcal/mol)—all 6/6 experimentally confirmed stabilizing in MegaScale.\n'
        '  Enabling "Nearby atoms within: 3.50 A (Exclude backbone)" highlights contacting wild-type sidechains as\n'
        '  translucent grey sticks (50% transparency) with purple contacting-atom spheres.\n'
        '  Right: Live capture of the ChimeraX-ESM-MSR Visualization tab showing the exact active settings, loaded CSV\n'
        '  summary, colorblind-safe palette & 2D heatmap export, interactive Ranked Results table, global Cys/Pro\n'
        '  filters, auto-detected WT LoRA score mode, thresholds, backbone coloring, nearby-contact controls, and\n'
        '  rendering style controls.\n'
    )

    (ann_dir / 'figure5_panel_b.txt').write_text(
        'Figure 5, Panel b: Minimum peak allocated GPU VRAM and CPU RAM at batch size B = 1 versus protein length L\n'
        '\n'
        'Description:\n'
        '  GPU VRAM measured on a fixed-slot NVIDIA RTX A4500 (20 GB) across shared ProteinGym / truncated structures\n'
        '  (L = 32..16,384) plus single next-step / half-step B = 1 probes at 95% card allowance on RTX 5090 (32 GB).\n'
        '  CPU RAM (dotted grey curve with hollow squares) reports peak process RSS (`ram_rss_peak_gb`) for\n'
        '  ESM-MSR (WT-view, 6-core CPU, float32) from L = 32 (7.73 GB) through L = 2,048 (27.76 GB; OOM at L = 4,096\n'
        '  on 60 GB RAM). Dashed continuations show non-negative quadratic fits V(L) = a + b*L + c*L^2 to the final\n'
        '  three empirical points up to 40 GB. Horizontal reference lines mark common memory tiers (16, 24, 32, 40 GB);\n'
        '  shaded region (L > 2,048) indicates tiled extensions. Estimated maximum protein lengths L_max at 16/24/32/40\n'
        '  GB are archived in source_data/figure5_panel_b_vram_ram_sourcedata.csv (e.g., ESM-MSR GPU: 1.56k / 2.07k /\n'
        '  2.48k / 2.83k; ESM-MSR CPU RAM: 1.35k / 1.86k / 2.25k / 2.59k).\n'
    )

    (ann_dir / 'figure5_panel_c.txt').write_text(
        'Figure 5, Panel c: Full single-mutant site-saturation screen (19L variants) wall-clock time versus protein length L\n'
        '\n'
        'Description:\n'
        '  Total wall-clock time (log scale, seconds) to score all 19L single mutants on an NVIDIA RTX A4500 (20 GB)\n'
        '  at each model\'s optimal VRAM-safe batch size, plus ESM-MSR (WT-view) on 6 CPU cores and empirical Rosetta\n'
        '  Cartesian ddG (3-iteration) estimates scaled to 6 CPU cores across 317 PDB structures (individual PDBs shown\n'
        '  as faint plus markers, length-binned medians as dashed curve). Horizontal dotted lines mark 0.1 s, 1 s,\n'
        '  1 min, 1 h, 1 d, and 1 mo.\n'
    )

    (ann_dir / 'figure5_panel_d.txt').write_text(
        'Figure 5, Panel d: Full double-mutant screen time (left axis) and ESM-MSR Dual-view per-variant cost (right axis)\n'
        '\n'
        'Description:\n'
        '  Left y-axis (log scale, seconds): total wall-clock time to exhaustively score all 361 * L*(L-1)/2 double mutants\n'
        '  on an NVIDIA RTX A4500 (20 GB), truncated at the first length exceeding the 24 h practicality cap (shaded red).\n'
        '  ESM-MSR (WT-view, hollow black diamonds) shows the sub-second additive-only baseline.\n'
        '  Right y-axis (crimson-magenta, log scale, ms): per-variant double-mutant inference cost of ESM-MSR (Dual-view)\n'
        '  across L = 32..1,024, with ms-only callouts at typical length L = 256 (27.6 ms) and L = 1,024 (204 ms):\n'
        f'    {pv_str}.\n'
        '  At L = 32..256, rates are directly timed on batched double mutants (`double_rate_vps`); at L = 512 and L = 1,024,\n'
        '  exhaustive screening exceeds 24 h and per-variant cost uses the identical single-MT-pass throughput (`single_rate_vps`,\n'
        '  which matches `double_rate_vps` within <=0.4% across L = 32..256). Because 1 ms/variant equals 1 s per 1,000\n'
        '  targeted doubles, two-stage rescoring of top-1,000 additive candidates takes 27.6 s at L = 256 and 3.4 min at L = 1,024.\n'
    )

    (ann_dir / 'figure5.txt').write_text(
        'Main Figure 5: Interactive screening visualization and computational resource scaling of ESM-MSR\n'
        '\n'
        'Panels:\n'
        '  a: Post-screening 3D visualization of the E. coli FecA signaling domain (AlphaFold structure 2D1U, 72 aa;\n'
        '     MegaScale test set) with PRGn backbone coloring, top 6 stabilizing non-Cys/Pro hits (>= +0.75 kcal/mol),\n'
        '     and 3.5 A nearby contacting wild-type residues, paired with the ChimeraX-ESM-MSR Visualization GUI.\n'
        '  b: Minimum peak allocated GPU VRAM and CPU RAM (WT-view) at B = 1 vs protein length L with final-3-point quadratic fits to 40 GB.\n'
        '  c: Full single-mutant screen (19L variants) wall-clock time vs protein length L (RTX A4500 20 GB + 6-CPU baselines).\n'
        '  d: Full double-mutant screen (361*L*(L-1)/2 variants) time vs L (left axis, 24 h cap) overlaid with\n'
        '     ESM-MSR Dual-view per-variant double-mutant cost (ms) on the right y-axis (27.6 ms at L = 256; 204 ms at L = 1,024).\n'
        '\n'
        'Generated by: analysis/scoring/plot_size_scaling.py & analysis/scoring/render_fig5a_chimerax.py\n'
    )


def write_figure5_sourcedata(
    main_text_dir: Path,
    df: pd.DataFrame,
    fits: list[dict],
    rosetta_pdb: pd.DataFrame | None,
    rosetta_bin: pd.DataFrame | None,
    ubq_csv: Path | None,
) -> None:
    """Write Nature-standard Source Data CSVs for Main Figure 5 panels a-d (reproduces every plotted curve/table)."""
    src_dir = main_text_dir / 'source_data'
    src_dir.mkdir(parents=True, exist_ok=True)

    # Panel a: per-position best non-Cys/Pro single-mutant ddG for FecA domain (2D1U, 72 aa) + top-6 displayed flag
    if ubq_csv is not None and ubq_csv.exists():
        u = pd.read_csv(ubq_csv)
        u['wt_aa'] = u['mut_type_pdb'].str[0]
        u['pos'] = u['mut_type_pdb'].str[1:-1].astype(int)
        u['mut_aa'] = u['mut_type_pdb'].str[-1]
        u_clean = u[~u['mut_aa'].isin(['C', 'P'])].copy()
        best = (
            u_clean.sort_values('wt_lora_pred', ascending=False)
            .drop_duplicates('pos')
            .sort_values('pos')
            [['pos', 'wt_aa', 'mut_aa', 'mut_type_pdb', 'wt_lora_pred']]
            .rename(columns={'wt_lora_pred': 'pred_ddg_wt_lora'})
        )
        best['displayed_in_fig5a'] = best['pred_ddg_wt_lora'] >= 0.75
        best.to_csv(src_dir / 'figure5_panel_a_2d1u_top_mutants_sourcedata.csv', index=False, float_format='%.6f')

    # Panel b: empirical B=1 VRAM / CPU RAM points + quadratic fit L_max table
    b_rows = []
    for f in fits:
        fam = f['fam']
        mem_type = 'CPU_RAM_RSS_GB' if fam.get('mem_col') == 'ram_rss_peak_gb' else 'GPU_VRAM_alloc_GB'
        tl = f['tier_L']
        for L_v, V_v in zip(f['L_all'], f['V_all']):
            b_rows.append(dict(
                model_family=fam['label'],
                short_name=fam['short'],
                memory_metric=mem_type,
                seq_len=int(L_v),
                peak_memory_gb=float(V_v),
                fit_a=f['a'], fit_b=f['b'], fit_c=f['c'],
                est_Lmax_16GB=float(tl[16]),
                est_Lmax_24GB=float(tl[24]),
                est_Lmax_32GB=float(tl[32]),
                est_Lmax_40GB=float(tl[40]),
            ))
    pd.DataFrame(b_rows).to_csv(src_dir / 'figure5_panel_b_vram_ram_sourcedata.csv', index=False, float_format='%.6f')

    # Panel c: full single-mutant screen time (19L variants) + Rosetta binned & per-PDB medians
    c_rows = []
    for s in SINGLE_SPECS:
        sub = df[(df['model'] == s['key']) & (df['status'] == 'ok')].sort_values('seq_len')
        ok = sub[sub['single_screen_s'].notna() & (sub['single_screen_s'] > 0)]
        for r in ok.itertuples():
            c_rows.append(dict(
                model=s['label'], model_key=s['key'], series_type='curve',
                seq_len=int(r.seq_len), n_variants=int(19 * r.seq_len),
                single_screen_s=float(r.single_screen_s),
            ))
    if rosetta_bin is not None and not rosetta_bin.empty:
        for r in rosetta_bin.itertuples():
            c_rows.append(dict(
                model='Rosetta (Cartesian ddG, 6-CPU est.)', model_key='rosetta_binned', series_type='binned_median',
                seq_len=int(round(r.L)), n_variants=int(round(19 * r.L)),
                single_screen_s=float(r.single_6cpu_s),
            ))
    if rosetta_pdb is not None and not rosetta_pdb.empty:
        for r in rosetta_pdb.itertuples():
            c_rows.append(dict(
                model='Rosetta (Cartesian ddG, 6-CPU est.)', model_key='rosetta_per_pdb', series_type='per_pdb_scatter',
                seq_len=int(r.L), n_variants=int(19 * r.L),
                single_screen_s=float(r.single_6cpu_s),
            ))
    pd.DataFrame(c_rows).to_csv(src_dir / 'figure5_panel_c_singles_scaling_sourcedata.csv', index=False, float_format='%.6f')

    # Panel d: full double-mutant screen time (left axis) + ESM-MSR Dual-view per-variant cost in ms (right axis)
    CAP_24H = 86400.0
    d_rows = []
    for s in DOUBLE_SPECS:
        sub = df[(df['model'] == s['key']) & (df['status'] == 'ok')].sort_values('seq_len')
        ok = sub[sub['double_screen_s'].notna() & (sub['double_screen_s'] > 0)]
        if ok.empty:
            continue
        above = ok[ok['double_screen_s'] >= CAP_24H]
        ok_plot = ok[ok['seq_len'] <= float(above['seq_len'].iloc[0])] if len(above) else ok
        for r in ok_plot.itertuples():
            L_i = int(r.seq_len)
            d_rows.append(dict(
                model=s['label'], model_key=s['key'], axis='left_full_double_screen_s',
                seq_len=L_i, n_variants=int(361 * L_i * (L_i - 1) // 2),
                value=float(r.double_screen_s), unit='s',
                capped_gt_24h=bool(float(r.double_screen_s) >= CAP_24H),
            ))
    wt_ok = df[(df['model'] == 'esm_msr_wt') & (df['status'] == 'ok')].sort_values('seq_len')
    for r in wt_ok.itertuples():
        L_i = int(r.seq_len)
        d_rows.append(dict(
            model='ESM-MSR (WT-view, GPU; additive only)', model_key='esm_msr_wt', axis='left_full_double_screen_s',
            seq_len=L_i, n_variants=int(361 * L_i * (L_i - 1) // 2),
            value=float(r.single_screen_s), unit='s', capped_gt_24h=False,
        ))
    if rosetta_bin is not None and not rosetta_bin.empty:
        r0 = rosetta_bin.iloc[0]
        L_i = int(round(r0['L']))
        d_rows.append(dict(
            model='Rosetta (6-CPU est.)', model_key='rosetta_binned', axis='left_full_double_screen_s',
            seq_len=L_i, n_variants=int(361 * L_i * (L_i - 1) // 2),
            value=float(r0['double_6cpu_s']), unit='s', capped_gt_24h=True,
        ))
    pv = compute_dual_per_variant_ms(df)
    for r in pv.itertuples():
        d_rows.append(dict(
            model='ESM-MSR Dual-view per-variant cost', model_key='esm_msr_dual_per_var',
            axis='right_per_variant_ms', seq_len=int(r.seq_len), n_variants=1,
            value=float(r.ms_per_var), unit='ms', capped_gt_24h=False,
        ))
    pd.DataFrame(d_rows).to_csv(src_dir / 'figure5_panel_d_doubles_scaling_sourcedata.csv', index=False, float_format='%.6f')


def write_summary_md(df: pd.DataFrame, fits: list[dict], out_dir: Path) -> None:
    lines = [
        '# Controlled Size-Scaling Benchmark Summary (RTX A4500 20 GB + 95%-Cap Half-Step Probes & 40 GB Quadratic Fit)',
        '',
        '## Estimated Maximum Protein Length ($B = 1$ PyTorch-Allocated VRAM, Final-3-Point Quadratic Fit)',
        '',
        '| Model Family | Final 3 Empirical Points `(L, GB)` | Est. `L_max` @ 16 GB | Est. `L_max` @ 24 GB | Est. `L_max` @ 32 GB | Est. `L_max` @ 40 GB |',
        '|---|---|---:|---:|---:|---:|',
    ]
    for f in sorted(fits, key=lambda x: x['tier_L'][32]):
        tl = f['tier_L']
        pts = ', '.join(f'({int(l):,}, {v:.2f})' for l, v in zip(f['L_all'][-3:], f['V_all'][-3:]))
        lines.append(
            f"| {f['fam']['label']} | {pts} | "
            f"{int(round(tl[16])):,} | {int(round(tl[24])):,} | {int(round(tl[32])):,} | {int(round(tl[40])):,} |"
        )
    lines += [
        '',
        '## Full Mutational Screening Cost (RTX A4500 20 GB Fixed Slot + 6-Core CPU ESM-MSR WT)',
        '',
        '| Model | Max `L` ok | First OOM `L` | Weights GB | VRAM/RAM @ `L=128` | VRAM/RAM @ `L=512` | VRAM/RAM @ `L=1024` | 1-mut @ `L=256` | 1-mut @ `L=1024` | 2-mut @ `L=256` | 2-mut @ `L=1024` |',
        '|---|---|---|---|---|---|---|---|---|---|---|',
    ]
    for s in SPECS:
        sub = df[df['model'] == s['key']].sort_values('seq_len')
        if sub.empty:
            continue
        ok = sub[sub['status'] == 'ok']
        oom = sub[sub['status'] == 'oom']
        max_ok = int(ok['seq_len'].max()) if len(ok) else 0
        oom_l = str(int(oom['seq_len'].iloc[0])) if len(oom) else ('4096 (60G RAM)' if s['key'] == 'esm_msr_wt_cpu' else f'>{max_ok}')
        w_gb = f'{ok["vram_weights_gb"].median():.2f}' if ('vram_weights_gb' in ok.columns and ok['vram_weights_gb'].notna().any()) else '—'
        mem_col = 'ram_rss_peak_gb' if s['key'] == 'esm_msr_wt_cpu' else 'vram_min_alloc_gb'

        def _at(target_bin, col, is_time=False):
            m = ok[ok['bin'] == target_bin]
            if m.empty or col not in m.columns:
                return '—'
            if col == 'double_screen_s' and 'double_screen_method' in m.columns and str(m['double_screen_method'].iloc[0]) == 'impractical_gt_24h':
                return 'impractical (>24 h)'
            if pd.isna(m[col].iloc[0]):
                return '—'
            v = float(m[col].iloc[0])
            if is_time:
                tag = _fmt_dur(v)
                if col == 'double_screen_s' and v >= 86400.0:
                    tag += ' (cap)'
                return tag
            return f'{v:.2f} GB'

        lines.append(
            f"| {s['label']} | {max_ok:,} | {oom_l} | {w_gb} | "
            f"{_at(128, mem_col)} | {_at(512, mem_col)} | {_at(1024, mem_col)} | "
            f"{_at(256, 'single_screen_s', True)} | {_at(1024, 'single_screen_s', True)} | "
            f"{_at(256, 'double_screen_s', True)} | {_at(1024, 'double_screen_s', True)} |"
        )
    (out_dir / 'size_scaling_a4500_summary.md').write_text('\n'.join(lines) + '\n')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--in_dir', default=str(MSR_ROOT / 'size_scaling_a4500'))
    ap.add_argument('--vram_ext_dir', default=str(MSR_ROOT / 'size_scaling_halfstep_95'))
    ap.add_argument('--rosetta_csv', default=str(MSR_ROOT / 'rosetta_empirical_runtimes.csv'))
    ap.add_argument('--out_dir', default=str(INFERENCE_RESOURCES_DIR))
    ap.add_argument('--main_text_dir', default=str(MAIN_TEXT_FIGS_DIR))
    ap.add_argument(
        '--panel_a_img',
        default=str(INFERENCE_RESOURCES_DIR / 'fig5a_2d1u_wt_screen.png'),
        help='Post-screening 3D screenshot for Main Figure 5 Panel a',
    )
    ap.add_argument(
        '--panel_a_gui_img',
        default=str(INFERENCE_RESOURCES_DIR / 'fig5a_gui_panel.png'),
        help='ChimeraX-ESM-MSR Visualization GUI panel screenshot paired in Main Figure 5 Panel a',
    )
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    ext_dir = Path(args.vram_ext_dir) if args.vram_ext_dir else None
    ros_csv = Path(args.rosetta_csv) if args.rosetta_csv else None
    out_dir = Path(args.out_dir)
    main_text_dir = Path(args.main_text_dir) if args.main_text_dir else None
    panel_a_img = Path(args.panel_a_img) if args.panel_a_img else None
    panel_a_gui_img = Path(args.panel_a_gui_img) if args.panel_a_gui_img else None
    out_dir.mkdir(parents=True, exist_ok=True)
    if main_text_dir is not None:
        main_text_dir.mkdir(parents=True, exist_ok=True)

    df = load_all(in_dir)
    if df.empty:
        raise SystemExit(f'No size-scaling results found in {in_dir}')
    df_ext = load_vram_ext(ext_dir)
    ros_pdb, ros_bin = load_rosetta_empirical(ros_csv)
    df.to_csv(out_dir / 'size_scaling_a4500_all.csv', index=False)
    stem, fits = plot_scaling(
        df, df_ext, out_dir,
        rosetta_pdb=ros_pdb, rosetta_bin=ros_bin,
    )
    print(f'Wrote: {stem}.png')
    if main_text_dir is not None and panel_a_img is not None and panel_a_img.exists():
        fig5_stem, _ = plot_figure5(
            df, df_ext, main_text_dir, panel_a_img=panel_a_img,
            panel_a_gui_img=panel_a_gui_img,
            rosetta_pdb=ros_pdb, rosetta_bin=ros_bin,
        )
        write_figure5_annotations(main_text_dir, df, fits)
        write_figure5_sourcedata(
            main_text_dir, df, fits,
            rosetta_pdb=ros_pdb, rosetta_bin=ros_bin,
            ubq_csv=out_dir / 'fig5a_2d1u_wt_singles.csv',
        )
        print(f'Wrote: {fig5_stem}.png')
    write_summary_md(df, fits, out_dir)


if __name__ == '__main__':
    main()
