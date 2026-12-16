#!/usr/bin/env python3
"""Build Supplementary Tables S4d & S4e: Four-part PTMUL additivity vs. epistasis counterfactual decomposition
and audit of excluded ProTherm sign-inversion proteins.

Matches PTMUL multi-mutant variants (n = 914) whose constituent single mutations are all
experimentally measured across the curated ΔΔG (kcal/mol) single-mutant thermostability sets
(excluding s571, which measures ΔTm in °C; n = 676 matched; n = 661 clean after excluding 2
proteins—1CEY and 1CDC, 15 variants—with ProTherm sign-inversion mismatches). Evaluates all 10
canonical models (zero-shot, transfer-learned, and externally supervised) using triplicate seed
averaging (per-seed metric averaged across seeds 1-3, never pre-averaging predictions) and joint
[mutation x seed] paired bootstrap.

Exports:
  - analysis/results/02_thermostability/ptmul_counterfactual/ptmul_counterfactual_clean661.csv
  - analysis/results/02_thermostability/ptmul_counterfactual/ptmul_counterfactual_all676.csv
  - analysis/results/00_supplementary_figs/source_data/_table_S4d_ptmul_additivity_counterfactual_sourcedata.csv
  - analysis/results/00_supplementary_figs/source_data/_table_S4e_ptmul_excluded_proteins_sourcedata.csv
  - analysis/results/00_supplementary_figs/tables/table_S4d_ptmul_additivity_counterfactual.tex
  - analysis/results/00_supplementary_figs/tables/table_S4e_ptmul_excluded_proteins.tex
  - analysis/results/00_supplementary_figs/tables/rendered/individual/table_S4d_ptmul_additivity_counterfactual.{pdf,png}
  - analysis/results/00_supplementary_figs/tables/rendered/individual/table_S4e_ptmul_excluded_proteins.{pdf,png}

Usage:
    PYTHONPATH=src:analysis python analysis/scripts/ptmul_additivity_counterfactual.py --B 1000
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

_SCRIPT_DIR = Path(__file__).resolve().parent
_ANALYSIS_DIR = _SCRIPT_DIR.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
for _p in (str(_REPO_ROOT / 'src'), str(_ANALYSIS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis.data import load_frame  # noqa: E402
from msr_analysis.paths import TASKS, atomic_to_csv, atomic_write_text, results_dir  # noqa: E402

warnings.filterwarnings('ignore')

# Strictly ΔΔG (kcal/mol) single-mutant sets; s571 measures ΔTm (°C) and must be excluded.
SINGLE_DATASETS = ('s8754', 'q3421', 's2648', 'k2369', 's783', 's461', 'ssym', 's669', 'k3822')
# Two proteins with verified ProTherm sign-inversion mismatches between PTMUL and single-mutant ΔΔG sets:
# 1CEY (11 variants, r=-0.998, slope=-0.990) and 1CDC (4 variants, r=-0.928, rho=-1.000).
ARTIFACT_PROTS = frozenset({'1CEY', '1CDC'})
ARTIFACT_META = [
    ('1CEY', r'\textit{E.\ coli} CheY', r'ProTherm sign inversion + F13N offset ($r=-0.998$, slope $=-0.990$)'),
    ('1CDC', 'CD2 domain 1', r'ProTherm sign inversion ($\Delta\Delta G_{\mathrm{multi}} > 0$ vs.\ $\sum\Delta\Delta G_i < 0$; $\rho=-1.000$)'),
]

# Canonical model ordering per analysis/AGENTS.md Section 5:
# (display_name_tex, display_name_csv, group, key_add, key_dir, overlap_code, is_overlap, is_uncal)
MODEL_SPECS: list[tuple[str, str, str, str, str, str, bool, bool]] = [
    (r'ProSST$^\dagger$ (WT-view / Dual-view)', 'ProSST (WT-view / Dual-view)', 'zeroshot',
     'prosst', 'prosst:comb', '---', False, True),
    (r'ProteinMPNN$^\dagger$ (One-shot / $N$-order)', 'ProteinMPNN (One-shot / N-order)', 'zeroshot',
     'pmpnn+', 'pmpnn', '---', False, True),
    (r'ESM3-small-open$^\dagger$ (Masked / Indep.)', 'ESM3-small-open (Masked / Indep.)', 'zeroshot',
     'msrrel@0:wt', 'msrrel@0:comb', '---', False, True),
    (r'ESM-MSR (WT-view / Dual-view)', 'ESM-MSR (WT-view / Dual-view)', 'transfer',
     'msrp0:wt', 'msrp0:comb', '---', False, False),
    (r'Mutate Everything (Stage 1 / Stage 2)', 'Mutate Everything (Stage 1 / Stage 2)', 'transfer',
     'me1', 'me2', '---', False, False),
    (r'ThermoMPNN (single / -D)', 'ThermoMPNN (single / -D)', 'transfer',
     'tmpnn', 'tmpnnd', '---', False, False),
    (r'SPURS (single / -multi)', 'SPURS (single / -multi)', 'transfer',
     'spurs', 'spursm', '---', False, False),
    (r'GeoDDG-3D$^*$ (summed / direct)', 'GeoDDG-3D* (summed / direct)', 'supervised',
     'geoddg+', 'geoddg', 'm.73 P.24', True, False),
    (r'Rosetta (summed / direct)', 'Rosetta (summed / direct)', 'supervised',
     'rosetta+', 'rosetta', '---', False, False),
    (r'ESM3$\Delta G^*$ (summed / direct)', 'ESM3ΔG* (summed / direct)', 'supervised',
     'esm3dg+', 'esm3dg', 'H.009 h.34', True, False),
]


def _build_single_lookup() -> dict[tuple[str, int, str, str], float]:
    lookup: dict[tuple[str, int, str, str], list[float]] = {}
    for ds in SINGLE_DATASETS:
        p = TASKS / f'{ds}.csv.gz'
        if not p.exists():
            continue
        d = pd.read_csv(p, usecols=lambda c: c in ('ref_seq', 'wt_seq', 'mut_type', 'truth'), low_memory=False)
        seq_col = 'ref_seq' if 'ref_seq' in d.columns else 'wt_seq'
        for seq, mut, yv in zip(d[seq_col], d['mut_type'], d['truth']):
            if not np.isfinite(yv):
                continue
            mm = re.match(r'^([A-Z])(\d+)([A-Z])$', str(mut).strip())
            if mm:
                lookup.setdefault((str(seq), int(mm.group(2)), mm.group(1), mm.group(3)), []).append(float(yv))
    return {k: float(np.median(v)) for k, v in lookup.items()}


def _load_matched_ptmul():
    t = pd.read_csv(TASKS / 'ptmul.csv.gz', low_memory=False)
    fr = load_frame('ptmul')
    assert (t['id'].astype(str).to_numpy() == fr.spine['id'].astype(str).to_numpy()).all()
    pt = t.copy()
    pt['y'] = fr.spine['y'].to_numpy(float)

    single_mean = _build_single_lookup()
    add_exp = []
    for r in pt.itertuples():
        parts = str(r.mut_type).split(':')
        vals = []
        for p in parts:
            mm = re.match(r'^([A-Z])(\d+)([A-Z])$', p.strip())
            if mm:
                k = (str(r.ref_seq), int(mm.group(2)), mm.group(1), mm.group(3))
                if k in single_mean:
                    vals.append(single_mean[k])
        add_exp.append(float(np.sum(vals)) if len(vals) == len(parts) else np.nan)
    pt['ddG_add_exp'] = add_exp
    pt['epi_exp'] = pt['y'] - pt['ddG_add_exp']
    return pt, fr, single_mean


def _seed_mean_rho_rmse(arr2d: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    rhos, rmses = [], []
    for s in range(arr2d.shape[0]):
        p = arr2d[s]
        ok = np.isfinite(p) & np.isfinite(target)
        rhos.append(float(spearmanr(p[ok], target[ok])[0]))
        rmses.append(float(np.sqrt(np.mean((p[ok] - target[ok]) ** 2))))
    return float(np.mean(rhos)), float(np.mean(rmses))


def evaluate_subset(pt: pd.DataFrame, fr, mask: np.ndarray, B: int, seed: int = 42) -> tuple[dict, pd.DataFrame]:
    sub = pt.loc[mask].copy()
    idx = sub.index.to_numpy()
    y = sub['y'].to_numpy(float)
    ya = sub['ddG_add_exp'].to_numpy(float)
    ye = sub['epi_exp'].to_numpy(float)
    n = len(idx)

    r0_add = float(spearmanr(ya, y)[0])
    rm0_add = float(np.sqrt(np.mean((ya - y) ** 2)))
    r0_epi = float(spearmanr(ye, y)[0])
    r_add_epi = float(pearsonr(ya, ye)[0])

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n, size=(B, n))
    seed_w_cache: dict[int, np.ndarray] = {}

    def _get_sw(ns: int) -> np.ndarray:
        if ns not in seed_w_cache:
            seed_w_cache[ns] = rng.multinomial(ns, np.full(ns, 1.0 / ns), size=B).astype(float) / ns
        return seed_w_cache[ns]

    r0_b = np.array([spearmanr(ya[bi], y[bi])[0] for bi in boot_idx], dtype=float)
    rm0_b = np.array([np.sqrt(np.mean((ya[bi] - y[bi]) ** 2)) for bi in boot_idx], dtype=float)

    oracle_info = dict(
        n_variants=int(n),
        n_proteins=int(sub['code'].nunique()),
        B=int(B),
        oracle_add_rho=r0_add,
        oracle_add_rmse=rm0_add,
        oracle_epi_rho=r0_epi,
        pearson_add_vs_epi=r_add_epi,
    )

    rows = []
    for tex_lbl, csv_lbl, grp, ka, kd, ov_code, is_ov, is_uncal in MODEL_SPECS:
        pa = np.asarray(fr.preds[ka], dtype=float)[:, idx]
        pd_ = np.asarray(fr.preds[kd], dtype=float)[:, idx]
        if pa.shape[0] != pd_.shape[0]:
            ns = max(pa.shape[0], pd_.shape[0])
            if pa.shape[0] == 1:
                pa = np.repeat(pa, ns, axis=0)
            if pd_.shape[0] == 1:
                pd_ = np.repeat(pd_, ns, axis=0)
        ns = pa.shape[0]
        pe = pd_ - pa

        ra, rma = _seed_mean_rho_rmse(pa, y)
        rd, rmd = _seed_mean_rho_rmse(pd_, y)
        r_ate, rm_ate = _seed_mean_rho_rmse(pa + ye[None, :], y)
        r_tae, rm_tae = _seed_mean_rho_rmse(ya[None, :] + pe, y)
        re_, rme = _seed_mean_rho_rmse(pe, ye)

        # Paired mutation x seed bootstrap for (True_add + model_epi) vs True_add oracle
        y_comb = ya[None, :] + pe
        r_b = np.empty((B, ns), dtype=float)
        rm_b = np.empty((B, ns), dtype=float)
        for s in range(ns):
            yc = y_comb[s]
            for b in range(B):
                bi = boot_idx[b]
                r_b[b, s] = spearmanr(yc[bi], y[bi])[0]
                rm_b[b, s] = np.sqrt(np.mean((yc[bi] - y[bi]) ** 2))
        if ns == 1:
            r_w = r_b[:, 0]
            rm_w = rm_b[:, 0]
        else:
            sw = _get_sw(ns)
            r_w = (r_b * sw).sum(axis=1)
            rm_w = (rm_b * sw).sum(axis=1)

        dr_boot = r_w - r0_b
        drm_boot = rm_w - rm0_b
        p_dr_improve = float((np.sum(dr_boot <= 0.0) + 1) / (B + 1))
        p_drm_improve = float((np.sum(drm_boot >= 0.0) + 1) / (B + 1))

        rows.append(dict(
            model_tex=tex_lbl,
            model=csv_lbl,
            group=grp,
            n_seeds=int(ns),
            overlap=ov_code,
            is_overlap=bool(is_ov),
            is_uncalibrated=bool(is_uncal),
            add_rho=ra, add_rmse=rma,
            dir_rho=rd, dir_rmse=rmd,
            add_plus_true_epi_rho=r_ate, add_plus_true_epi_rmse=rm_ate,
            true_add_plus_model_epi_rho=r_tae, true_add_plus_model_epi_rmse=rm_tae,
            delta_rho_vs_true_add=r_tae - r0_add,
            delta_rho_ci_lo=float(np.quantile(dr_boot, 0.025)),
            delta_rho_ci_hi=float(np.quantile(dr_boot, 0.975)),
            delta_rho_p_improve=p_dr_improve,
            delta_rmse_vs_true_add=rm_tae - rm0_add,
            delta_rmse_ci_lo=float(np.quantile(drm_boot, 0.025)),
            delta_rmse_ci_hi=float(np.quantile(drm_boot, 0.975)),
            delta_rmse_p_improve=p_drm_improve,
            naive_epi_rho=re_, naive_epi_rmse=rme,
        ))

    return oracle_info, pd.DataFrame(rows)


def _fmt_f(val: float, dec: int = 3, signed: bool = False, bold: bool = False, suffix: str = '') -> str:
    if not np.isfinite(val):
        return '---'
    if signed:
        if abs(val) < 0.5 * (10 ** (-dec)):
            s = f'+{0.0:.{dec}f}'
        else:
            s = f'{val:+.{dec}f}'.replace('-', '$-$')
    else:
        s = f'{val:.{dec}f}'.replace('-', '$-$')
    if bold:
        s = rf'\textbf{{{s}}}'
    return s + suffix


def _sig_mark(p: float, improved: bool) -> str:
    if not improved:
        return ''
    if p <= 0.001:
        return r'$^{\ddagger\ddagger}$'
    if p <= 0.01:
        return r'$^{\ddagger}$'
    if p <= 0.05:
        return r'$^{\S}$'
    return ''


def build_latex_table(oracle_clean: dict, df_clean: pd.DataFrame, oracle_all: dict) -> str:
    clean_mask = ~df_clean['is_overlap']
    kcal_clean_mask = clean_mask & ~df_clean['is_uncalibrated']

    def _best_idx(col: str, higher: bool, kcal_only: bool = False) -> set[int]:
        sub = df_clean[kcal_clean_mask if kcal_only else clean_mask]
        vals = sub[col]
        best = vals.max() if higher else vals.min()
        return set(sub.index[np.isclose(vals, best, atol=1e-4)])

    b_add_r = _best_idx('add_rho', True)
    b_add_e = _best_idx('add_rmse', False, kcal_only=True)
    b_dir_r = _best_idx('dir_rho', True)
    b_dir_e = _best_idx('dir_rmse', False, kcal_only=True)
    b_ate_r = _best_idx('add_plus_true_epi_rho', True)
    b_ate_e = _best_idx('add_plus_true_epi_rmse', False, kcal_only=True)
    b_tae_r = _best_idx('true_add_plus_model_epi_rho', True)
    b_tae_e = _best_idx('true_add_plus_model_epi_rmse', False, kcal_only=True)
    b_dr = _best_idx('delta_rho_vs_true_add', True)
    b_de = _best_idx('delta_rmse_vs_true_add', False, kcal_only=True)
    b_epi_r = _best_idx('naive_epi_rho', True)
    b_epi_e = _best_idx('naive_epi_rmse', False, kcal_only=True)

    B = oracle_clean['B']
    n_c = oracle_clean['n_variants']
    n_p = oracle_clean['n_proteins']
    r0 = oracle_clean['oracle_add_rho']
    rm0 = oracle_clean['oracle_add_rmse']
    re0 = oracle_clean['oracle_epi_rho']
    r_ae = oracle_clean['pearson_add_vs_epi']
    r0_all = oracle_all['oracle_add_rho']
    n_all = oracle_all['n_variants']

    lines = [
        r'\begin{table}[H]',
        r'\centering',
        (
            r'\caption{\textbf{Four-Part Additivity vs.\ Epistasis Counterfactual Decomposition on PTMUL}. '
            f'Evaluated across the $n={n_c}$ PTMUL multi-mutant variants ({n_p} proteins) whose constituent single mutants are all experimentally measured in curated $\\Delta\\Delta G$ (kcal/mol) single-mutant thermostability datasets (excluding 15 variants across two proteins---1CEY and 1CDC---with ProTherm sign-inversion mismatches, see Table~\\ref{{tab:si_ptmul_excluded_prots}}; retaining all $n={n_all}$ matched variants still yields experimental additive oracle Spearman\'s $\\rho={r0_all:.3f}$). '
            r'Columns report triplicate-seed mean Spearman'"'"r's $\rho$ and raw RMSE (kcal/mol) for: (1) each model'"'"r's strictly additive sum of single-mutant predictions ($\widehat{\Delta\Delta G}_{\mathrm{add}}$); '
            r'(2) each model'"'"r's direct multi-mutant prediction ($\widehat{\Delta\Delta G}_{\mathrm{multi}}$); '
            r'(3) model additive predictions plus exact experimental epistasis ($\widehat{\Delta\Delta G}_{\mathrm{add}} + \delta\Delta\Delta G_{\mathrm{exp}}$); '
            r'(4) experimental additive sum plus model-predicted epistasis ($\Delta\Delta G_{\mathrm{add,exp}} + \widehat{\delta\Delta\Delta G}$, where $\widehat{\delta\Delta\Delta G} = \widehat{\Delta\Delta G}_{\mathrm{multi}} - \widehat{\Delta\Delta G}_{\mathrm{add}}$); '
            r'(5) improvement over the experimental additive oracle ($\Delta\rho = \rho_{\text{col.\ 4}} - \rho_{\text{oracle}}$, $\Delta\mathrm{RMSE} = \mathrm{RMSE}_{\text{col.\ 4}} - \mathrm{RMSE}_{\text{oracle}}$; note $\mathrm{RMSE}(\Delta\Delta G_{\mathrm{add,exp}} + \widehat{\delta\Delta\Delta G}, \Delta\Delta G_{\mathrm{multi,exp}}) \equiv \mathrm{RMSE}(\widehat{\delta\Delta\Delta G}, \delta\Delta\Delta G_{\mathrm{exp}})$, so $\Delta\mathrm{RMSE} < 0$ directly tests whether predicted epistasis outperforms predicting zero epistasis); and '
            r'(6) direct naive epistasis evaluation ($\widehat{\delta\Delta\Delta G}$ vs.\ $\delta\Delta\Delta G_{\mathrm{exp}}$). '
            f'Experimental epistasis is strongly compensating ($r={r_ae:.2f}$ against $\\Delta\\Delta G_{{\\mathrm{{add,exp}}}}$). '
            f'One-sided improvement significance vs.\\ true additive oracle via paired mutation $\\times$ seed bootstrap ($B={B:,}$): '
            r'$^{\S}p \le 0.05$, $^{\ddagger}p \le 0.01$, $^{\ddagger\ddagger}p \le 0.001$. '
            r'Best clean (non-overlapping) entry per column is bolded (RMSE bolded among calibrated kcal/mol models). '
            r'$^\dagger$Uncalibrated zero-shot log-odds (not kcal/mol; adding raw log-odds epistasis to kcal/mol additivity mixes units). '
            r'$^*$Documented training overlap with PTMUL constituent singles or homologs (excluded from clean bolding).}'
        ),
        r'\label{tab:si_ptmul_counterfactual}',
        r'\resizebox{\textwidth}{!}{%',
        r'\begin{tabular}{lccccccccccccc}',
        r'\toprule',
        (
            r'{} & \multicolumn{2}{c}{Model additive} & \multicolumn{2}{c}{Model direct multi} '
            r'& \multicolumn{2}{c}{Model add.\ + true $\delta\Delta\Delta G$} '
            r'& \multicolumn{2}{c}{True add.\ + model $\widehat{\delta\Delta\Delta G}$} '
            r'& \multicolumn{2}{c}{$\Delta$ vs.\ true add.} '
            r'& \multicolumn{2}{c}{Naive $\delta\Delta\Delta G$} & {} \\'
        ),
        r'\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7} \cmidrule(lr){8-9} \cmidrule(lr){10-11} \cmidrule(lr){12-13}',
        r'Model (add.\ / multi) & $\rho$ & RMSE & $\rho$ & RMSE & $\rho$ & RMSE & $\rho$ & RMSE & $\Delta\rho$ & $\Delta$RMSE & $\rho_{\mathrm{epi}}$ & RMSE$_{\mathrm{epi}}$ & Overlap \\',
        r'\midrule',
        (
            rf'\textit{{Experimental additive oracle}} ($\sum_i \Delta\Delta G_i$) & '
            rf'{r0:.3f} & {rm0:.2f} & --- & --- & --- & --- & --- & --- & --- & --- & --- & --- & --- \\'
        ),
        (
            rf'\textit{{Experimental epistasis alone}} ($\delta\Delta\Delta G_{{\mathrm{{exp}}}}$) & '
            rf'{re0:.3f} & --- & --- & --- & --- & --- & --- & --- & --- & --- & --- & --- & --- \\'
        ),
        r'\midrule',
    ]

    prev_grp = None
    for idx_r, r in df_clean.iterrows():
        if prev_grp is not None and r['group'] != prev_grp:
            lines.append(r'\midrule')
        prev_grp = r['group']
        dr_mark = _sig_mark(float(r['delta_rho_p_improve']), float(r['delta_rho_vs_true_add']) > 0)
        de_mark = _sig_mark(float(r['delta_rmse_p_improve']), float(r['delta_rmse_vs_true_add']) < 0)
        row_cells = [
            str(r['model_tex']),
            _fmt_f(r['add_rho'], 3, bold=(idx_r in b_add_r)),
            _fmt_f(r['add_rmse'], 2, bold=(idx_r in b_add_e)),
            _fmt_f(r['dir_rho'], 3, bold=(idx_r in b_dir_r)),
            _fmt_f(r['dir_rmse'], 2, bold=(idx_r in b_dir_e)),
            _fmt_f(r['add_plus_true_epi_rho'], 3, bold=(idx_r in b_ate_r)),
            _fmt_f(r['add_plus_true_epi_rmse'], 2, bold=(idx_r in b_ate_e)),
            _fmt_f(r['true_add_plus_model_epi_rho'], 3, bold=(idx_r in b_tae_r)),
            _fmt_f(r['true_add_plus_model_epi_rmse'], 2, bold=(idx_r in b_tae_e)),
            _fmt_f(r['delta_rho_vs_true_add'], 3, signed=True, bold=(idx_r in b_dr), suffix=dr_mark),
            _fmt_f(r['delta_rmse_vs_true_add'], 2, signed=True, bold=(idx_r in b_de), suffix=de_mark),
            _fmt_f(r['naive_epi_rho'], 3, signed=True, bold=(idx_r in b_epi_r)),
            _fmt_f(r['naive_epi_rmse'], 2, bold=(idx_r in b_epi_e)),
            str(r['overlap']),
        ]
        lines.append(' & '.join(row_cells) + r' \\')

    lines.extend([
        r'\bottomrule',
        r'\end{tabular}',
        r'}',
        r'\end{table}',
        '',
    ])
    return '\n'.join(lines)


def build_excluded_proteins_table(
    pt: pd.DataFrame, single_mean: dict[tuple[str, int, str, str], float]
) -> tuple[str, pd.DataFrame]:
    """Build Supplementary Table S4e auditing the 2 excluded ProTherm sign-inversion proteins (1CEY, 1CDC)."""
    sum_rows: list[str] = []
    var_rows: list[str] = []
    src_records: list[dict] = []

    def _fm(x: float, d: int = 2) -> str:
        return f'$-${abs(x):.{d}f}' if x < 0 else f'+{x:.{d}f}'

    def _fm0(x: float, d: int = 3) -> str:
        return f'$-${abs(x):.{d}f}' if x < 0 else f'{x:.{d}f}'

    for p_idx, (code, pname, diag) in enumerate(ARTIFACT_META):
        g = pt[(pt['code'] == code) & np.isfinite(pt['ddG_add_exp'].to_numpy(float))].copy()
        yv = g['y'].to_numpy(float)
        ya = g['ddG_add_exp'].to_numpy(float)
        rmse = float(np.sqrt(np.mean((yv - ya) ** 2)))
        rp = float(pearsonr(ya, yv)[0])
        rs = float(spearmanr(ya, yv)[0])
        slope = float(np.polyfit(ya, yv, 1)[0])
        sum_rows.append(
            f'\\texttt{{{code}}} & {pname} & {len(g)} & {_fm(yv.mean())} & {_fm(ya.mean())} & '
            f'{rmse:.2f} & {_fm0(rp, 3)} & {_fm0(rs, 3)} & {_fm0(slope, 2)} & {diag} \\\\'
        )
        if p_idx > 0:
            var_rows.append(r'\midrule')
        for r in g.itertuples():
            parts = str(r.mut_type).split(':')
            singles_parts = []
            for p_str in parts:
                mm = re.match(r'^([A-Z])(\d+)([A-Z])$', p_str.strip())
                if mm:
                    k = (str(r.ref_seq), int(mm.group(2)), mm.group(1), mm.group(3))
                    sv = single_mean[k]
                    singles_parts.append(f'{p_str} ({sv:+.2f})')
            singles_txt = ' + '.join(singles_parts)
            var_rows.append(
                f'\\texttt{{{code}}} & \\texttt{{{r.mut_type}}} & {_fm(r.y)} & '
                f'{_fm(r.ddG_add_exp)} & {_fm(r.epi_exp)} & \\scriptsize {singles_txt} \\\\'
            )
            src_records.append(dict(
                pdb=code,
                protein=pname.replace(r'\textit{', '').replace('}', '').replace(r'.\ ', '. '),
                mut_type=str(r.mut_type),
                ptmul_ddG=float(r.y),
                sum_single_ddG=float(r.ddG_add_exp),
                residual_epi=float(r.epi_exp),
                constituent_singles=singles_txt,
                protein_rmse=rmse,
                protein_pearson_r=rp,
                protein_spearman_rho=rs,
                protein_slope=slope,
            ))

    n_excl = len(src_records)
    tex = '\n'.join([
        r'\begin{table}[H]',
        r'\centering',
        (
            r'\caption{\textbf{Audit of Excluded PTMUL ProTherm Sign-Inversion Proteins (\texttt{1CEY}, \texttt{1CDC}; $n='
            f'{n_excl}$ Variants)' + r'}. '
            r'Top: per-protein summary of the two proteins excluded from the $n=676$ matched PTMUL variants to form the $n=661$ clean counterfactual cohort in Table~\ref{tab:si_ptmul_counterfactual}. '
            r'Single-mutant constituent medians ($\sum\Delta\Delta G_i$) are drawn strictly from $\Delta\Delta G$ (kcal/mol) single-mutant thermostability datasets (excluding \texttt{s571}, which measures $\Delta T_m$ in $^\circ$C). '
            r'Both excluded proteins exhibit complete sign inversion between PTMUL multi-mutant entries and curated single-mutant $\Delta\Delta G$ entries (\texttt{1CEY}: $r=-0.998$, $\rho=-0.993$, slope $=-0.99$; \texttt{1CDC}: $r=-0.928$, $\rho=-1.000$, all four cavity-creating doubles reported as strongly stabilizing in PTMUL vs.\ strongly destabilizing as singles). '
            r'Bottom: variant-level listing of all 15 excluded variants and their constituent single-mutant medians (kcal/mol).}'
        ),
        r'\label{tab:si_ptmul_excluded_prots}',
        r'\resizebox{\textwidth}{!}{%',
        r'\begin{tabular}{llccccccc l}',
        r'\toprule',
        r'PDB & Protein & $n$ & Mean $\Delta\Delta G_{\mathrm{multi}}$ & Mean $\sum\Delta\Delta G_i$ & RMSE & $r$ & $\rho$ & Slope & Diagnosis \\',
        r'\midrule',
        *sum_rows,
        r'\bottomrule',
        r'\end{tabular}',
        r'}',
        r'\par\medskip',
        r'\resizebox{\textwidth}{!}{%',
        r'\begin{tabular}{llcccl}',
        r'\toprule',
        r'PDB & Mutation & PTMUL $\Delta\Delta G_{\mathrm{multi}}$ (kcal/mol) & $\sum\Delta\Delta G_i$ (kcal/mol) & $\delta\Delta\Delta G$ (kcal/mol) & Constituent singles (kcal/mol) \\',
        r'\midrule',
        *var_rows,
        r'\bottomrule',
        r'\end{tabular}',
        r'}',
        r'\end{table}',
        '',
    ])
    return tex, pd.DataFrame(src_records)


def render_single_table_pdf_png(tex_body: str, out_pdf: Path) -> Path:
    import pymupdf

    tectonic = shutil.which('tectonic') or '/home/sareeves/.local/bin/tectonic'
    preamble = (
        r'\documentclass[10pt]{article}' '\n'
        r'\usepackage[letterpaper,landscape,margin=0.45in]{geometry}' '\n'
        r'\usepackage{booktabs}' '\n'
        r'\usepackage{float}' '\n'
        r'\usepackage{graphicx}' '\n'
        r'\usepackage{adjustbox}' '\n'
        r'\usepackage{amsmath}' '\n'
        r'\usepackage{amssymb}' '\n'
        r'\usepackage{xcolor}' '\n'
        r'\usepackage{caption}' '\n'
        r'\captionsetup{font=footnotesize,justification=raggedright,singlelinecheck=false}' '\n'
        r'\pagestyle{empty}' '\n'
        r'\setlength{\parindent}{0pt}' '\n'
        r'\begin{document}' '\n'
    )
    fitted = tex_body.replace(
        r'\resizebox{\textwidth}{!}{%',
        r'\adjustbox{max width=\textwidth,max totalheight=0.72\textheight}{%',
    )
    fitted = fitted.replace(r'Table~\ref{tab:si_ptmul_excluded_prots}', 'Supplementary Table~S4e')
    fitted = fitted.replace(r'Table~\ref{tab:si_ptmul_counterfactual}', 'Supplementary Table~S4d')
    full_tex = preamble + fitted + '\n\\end{document}\n'
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    tex_path = out_pdf.with_suffix('.tex')
    atomic_write_text(tex_path, full_tex)

    env = os.environ.copy()
    env['PATH'] = str(Path(tectonic).parent) + ':' + env.get('PATH', '')
    proc = subprocess.run([tectonic, '-o', str(out_pdf.parent), str(tex_path)], capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f'tectonic failed:\n{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}')

    doc = pymupdf.open(str(out_pdf))
    out_png = out_pdf.with_suffix('.png')
    doc[0].get_pixmap(dpi=200).save(str(out_png))
    doc.close()
    return out_png


def main() -> None:
    ap = argparse.ArgumentParser(description='Generate Supplementary Tables S4d & S4e (PTMUL additivity counterfactual & excluded proteins).')
    ap.add_argument('--B', type=int, default=1000, help='Paired mutation x seed bootstrap replicates.')
    ap.add_argument('--fast', action='store_true', help='Draft mode (B = 100).')
    args = ap.parse_args()
    B = 100 if args.fast else int(args.B)

    pt, fr, single_mean = _load_matched_ptmul()
    mask_all = np.isfinite(pt['ddG_add_exp'].to_numpy(float))
    mask_clean = mask_all & (~pt['code'].isin(ARTIFACT_PROTS).to_numpy())

    print(f'[ptmul_cf] Running B={B} paired bootstrap on clean matched (n={mask_clean.sum()}) and all matched (n={mask_all.sum()})...', flush=True)
    oracle_clean, df_clean = evaluate_subset(pt, fr, mask_clean, B=B, seed=42)
    oracle_all, df_all = evaluate_subset(pt, fr, mask_all, B=B, seed=42)

    out_work = results_dir('thermostability') / 'ptmul_counterfactual'
    out_work.mkdir(parents=True, exist_ok=True)
    out_supp = results_dir('supplementary_figs')
    tables_dir = out_supp / 'tables'
    src_dir = out_supp / 'source_data'
    tables_dir.mkdir(parents=True, exist_ok=True)
    src_dir.mkdir(parents=True, exist_ok=True)

    drop_cols = ['model_tex']
    n_c = int(mask_clean.sum())
    atomic_to_csv(df_clean.drop(columns=drop_cols), out_work / f'ptmul_counterfactual_clean{n_c}.csv', index=False, float_format='%.4f')
    atomic_to_csv(df_all.drop(columns=drop_cols), out_work / 'ptmul_counterfactual_all676.csv', index=False, float_format='%.4f')
    atomic_to_csv(df_clean.drop(columns=drop_cols), src_dir / '_table_S4d_ptmul_additivity_counterfactual_sourcedata.csv', index=False, float_format='%.4f')

    tex_body = build_latex_table(oracle_clean, df_clean, oracle_all)
    tex_out = tables_dir / 'table_S4d_ptmul_additivity_counterfactual.tex'
    atomic_write_text(tex_out, tex_body)

    indiv_pdf = tables_dir / 'rendered' / 'individual' / 'table_S4d_ptmul_additivity_counterfactual.pdf'
    out_png = render_single_table_pdf_png(tex_body, indiv_pdf)
    print(f'Wrote LaTeX table: {tex_out}')
    print(f'Rendered PDF/PNG:  {indiv_pdf} & {out_png}')

    tex_s4e, df_s4e = build_excluded_proteins_table(pt, single_mean)
    atomic_to_csv(df_s4e, src_dir / '_table_S4e_ptmul_excluded_proteins_sourcedata.csv', index=False, float_format='%.4f')
    tex_s4e_out = tables_dir / 'table_S4e_ptmul_excluded_proteins.tex'
    atomic_write_text(tex_s4e_out, tex_s4e)
    indiv_s4e_pdf = tables_dir / 'rendered' / 'individual' / 'table_S4e_ptmul_excluded_proteins.pdf'
    out_s4e_png = render_single_table_pdf_png(tex_s4e, indiv_s4e_pdf)
    print(f'Wrote LaTeX table: {tex_s4e_out}')
    print(f'Rendered PDF/PNG:  {indiv_s4e_pdf} & {out_s4e_png}')


if __name__ == '__main__':
    main()
