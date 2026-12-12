#!/usr/bin/env python3
"""Build Supplementary Figure `_fig3a_thermostability_wrho.{png,pdf}`:
log-n-weighted per-cluster Spearman's rho (`w_rho`, Reeves & Kalyaanamoorthy,
Nature Machine Intelligence 2024, Eq. 2) complement to Main-Text Figure 3a
across all 8 curated external thermostability benchmarks (`B = 10,000`).

Panels (stacked vertically with aligned dataset columns):
  a: Homology-Restricted split (main models; exact complement to Main Figure 3a).
  b: Canonical MegaScale split (4-part sequence + structure homology holdout
     against canonical MegaScale train + val).

Definition (Reeves & Kalyaanamoorthy 2024 SI Eq. 2):
    w_rho = sum_i (rho_i * ln(n_i)) / sum_i ln(n_i)
over all WT protein clusters `i` with `n_i >= 2` assayed variants, `>= 2` unique
mutations, and non-constant experimental ddG labels. Uncertainty and paired
p-values use `B = 10,000` paired protein-cluster x independent-architecture
training-seed bootstrap replicates (`cluster_x_seed`).

Clean SI figure policy: no embedded titles, panel banners, or caption footnotes
inside image files; full metadata is written to
`00_supplementary_figs/annotations/_fig3a_thermostability_wrho.txt`.

Usage:
    PYTHONPATH=src:analysis:analysis/scripts python \\
        analysis/scripts/build_fig3a_thermostability_wrho_si.py --B 10000
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

_SCRIPT_DIR = Path(__file__).resolve().parent
_ANALYSIS_DIR = _SCRIPT_DIR.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
for _p in (str(_REPO_ROOT / 'src'), str(_ANALYSIS_DIR), str(_SCRIPT_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis import models as M
from msr_analysis import style
from msr_analysis.external import EXT_ORDER, fresh_frames, seed_frame
from msr_analysis.paths import atomic_to_csv, atomic_write_text, results_dir
from msr_analysis.registry import LABEL, MODELS
from msr_analysis.stats import boot_pvalue, holm, seed_weights_for_family
from pipelines import p05_summary_main as p05
import _mega_splits_data as MD


def _safe_pooled_rho(fr, model: str, use: np.ndarray, y: np.ndarray) -> float:
    A = np.asarray(fr.preds[model], dtype=np.float64)[:, use]
    vals = []
    for s in range(A.shape[0]):
        ok = np.isfinite(A[s]) & np.isfinite(y)
        if ok.sum() >= 3 and np.ptp(A[s, ok]) > 1e-12 and np.ptp(y[ok]) > 1e-12:
            vals.append(float(spearmanr(A[s, ok], y[ok])[0]))
    return float(np.mean(vals)) if vals else np.nan


def compute_wrho_dataset(
    fr,
    models: list[str],
    *,
    B: int = 10000,
    seed: int = 51000,
) -> dict:
    """Compute Reeves & Kalyaanamoorthy (2024) log-n-weighted per-cluster Spearman's rho
    and paired `cluster x seed` bootstrap replicates for one dataset Frame.
    """
    sp = fr.spine
    use = sp['use'].to_numpy(bool) & np.isfinite(sp['y'].to_numpy(float))
    y = sp['y'].to_numpy(float)[use]
    cl = sp['cluster'].astype(str).to_numpy()[use]
    mut = sp['mut'].astype(str).to_numpy()[use]

    df_u = pd.DataFrame({'cl': cl, 'mut': mut, 'idx': np.arange(len(y))})
    groups: list[tuple[str, np.ndarray]] = []
    ns_list: list[int] = []
    n_excl_singleton = 0
    n_excl_const_y = 0
    n_excl_single_mut_rep = 0

    for g, sub in df_u.groupby('cl', sort=True):
        ix = sub['idx'].to_numpy()
        if len(ix) < 2:
            n_excl_singleton += 1
            continue
        if np.ptp(y[ix]) <= 1e-12:
            n_excl_const_y += 1
            continue
        if sub['mut'].nunique() < 2:
            n_excl_single_mut_rep += 1
            continue
        groups.append((str(g), ix))
        ns_list.append(len(ix))

    K = len(groups)
    ns = np.asarray(ns_list, dtype=np.float64)
    n_var_used = int(ns.sum())
    n_var_tot = int(len(y))
    n_clusters_total = int(df_u['cl'].nunique())

    rng = np.random.default_rng(seed)
    W = rng.multinomial(K, np.full(K, 1.0 / K), size=B).astype(np.float64)  # (B, K)

    pts: dict[str, float] = {}
    pooled_pts: dict[str, float] = {}
    lo_map: dict[str, float] = {}
    hi_map: dict[str, float] = {}
    se_map: dict[str, float] = {}
    seed_sd_map: dict[str, float] = {}
    n_seeds_map: dict[str, int] = {}
    k_used_map: dict[str, int] = {}
    boots: dict[str, np.ndarray] = {}

    for m in models:
        if m not in fr.preds:
            continue
        A = np.asarray(fr.preds[m], dtype=np.float64)[:, use]
        n_seeds = A.shape[0]
        R = np.empty((n_seeds, K), dtype=np.float64)
        W_val = np.empty((n_seeds, K), dtype=np.float64)
        for s in range(n_seeds):
            for j, (_, ix) in enumerate(groups):
                xs = A[s, ix]
                ys = y[ix]
                ok = np.isfinite(xs) & np.isfinite(ys)
                if ok.sum() < 2 or np.ptp(ys[ok]) <= 1e-12 or len(set(mut[ix][ok])) < 2:
                    R[s, j] = np.nan
                    W_val[s, j] = 0.0
                else:
                    if np.ptp(xs[ok]) <= 1e-12:
                        # Exact Reeves & Kalyaanamoorthy (2024) convention for constant predictions
                        R[s, j] = 0.0
                    else:
                        R[s, j] = float(spearmanr(xs[ok], ys[ok])[0])
                    W_val[s, j] = np.log(float(ok.sum()))

        R0 = np.where(np.isfinite(R), R, 0.0)
        per_seed = [
            float(np.sum(R0[s] * W_val[s]) / np.sum(W_val[s])) if np.sum(W_val[s]) > 0 else np.nan
            for s in range(n_seeds)
        ]
        pts[m] = float(np.mean(per_seed))
        pooled_pts[m] = _safe_pooled_rho(fr, m, use, y)
        seed_sd_map[m] = float(np.std(per_seed, ddof=1)) if n_seeds > 1 else 0.0
        n_seeds_map[m] = int(n_seeds)
        k_used_map[m] = int(np.min(np.sum(W_val > 0, axis=1)))

        num = W @ (R0 * W_val).T  # (B, n_seeds)
        den = W @ W_val.T         # (B, n_seeds)
        draws_s = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
        sw = seed_weights_for_family(m, n_seeds, B, base_seed=seed)
        b = np.sum(sw * draws_s, axis=1)
        boots[m] = b
        lo_map[m] = float(np.nanpercentile(b, 2.5))
        hi_map[m] = float(np.nanpercentile(b, 97.5))
        se_map[m] = float(np.nanstd(b, ddof=1))

    return dict(
        K=K,
        n_clusters_total=n_clusters_total,
        n_var_used=n_var_used,
        n_var_tot=n_var_tot,
        n_excl_singleton=n_excl_singleton,
        n_excl_const_y=n_excl_const_y,
        n_excl_single_mut_rep=n_excl_single_mut_rep,
        pts=pts,
        pooled_pts=pooled_pts,
        lo=lo_map,
        hi=hi_map,
        se=se_map,
        seed_sd=seed_sd_map,
        n_seeds=n_seeds_map,
        k_used=k_used_map,
        boots=boots,
    )


def _fmt_piut(p: float) -> str:
    if p <= 1.5e-4:
        return '<10^{-4}'
    if p < 0.01:
        return f'={p:.4f}'
    return f'={p:.3f}'


def evaluate_split(
    split_name: str,
    sets: list[str],
    models: list[str],
    frames_by_ds: dict,
    leak_map: dict[tuple[str, str], bool],
    ov_labels: dict[tuple[str, str], str],
    *,
    B: int,
    base_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict]]:
    src_rows: list[dict] = []
    pval_rows: list[dict] = []
    ds_meta: dict[str, dict] = {}

    for order_idx, ds in enumerate(sets, start=1):
        sf = seed_frame(ds, frames_by_ds[ds], models=models)[0]
        res = compute_wrho_dataset(sf, models, B=B, seed=base_seed + 100 * order_idx)
        ds_meta[ds] = res

        for m in models:
            if m not in res['pts']:
                continue
            spec = M.BY_NAME[m]
            ver = (
                'doubles' if (spec.two_versions and ds in ('m1261', 'ptmul'))
                else ('singles' if spec.two_versions else '')
            )
            src_rows.append(dict(
                split=split_name,
                dataset=ds,
                label=LABEL.get(ds, ds),
                order=order_idx,
                model=m,
                version=ver,
                wrho=res['pts'][m],
                lo=res['lo'][m],
                hi=res['hi'][m],
                se=res['se'][m],
                seed_sd=res['seed_sd'][m],
                n_seeds=res['n_seeds'][m],
                rho_pooled=res['pooled_pts'][m],
                delta_wrho_minus_pooled=res['pts'][m] - res['pooled_pts'][m],
                n_clusters_valid=res['K'],
                n_clusters_model=res['k_used'][m],
                n_clusters_total=res['n_clusters_total'],
                n_variants_used=res['n_var_used'],
                n_variants_total=res['n_var_tot'],
                n_excl_singleton=res['n_excl_singleton'],
                n_excl_single_mut_rep=res['n_excl_single_mut_rep'],
                leak_flag=bool(leak_map.get((ds, m), False)),
                overlap_label=ov_labels.get((ds, m), '') if split_name == 'homology_restricted' else '',
                B=B,
            ))

        # Paired comparisons: ESM-MSR vs every comparator
        msr_pt = res['pts']['ESM-MSR']
        msr_b = res['boots']['ESM-MSR']
        comps = [m for m in models if m != 'ESM-MSR' and m in res['pts']]

        clean_idxs = []
        clean_p2 = []
        clean_p1 = []
        ds_p_rows = []

        for m in comps:
            diff_b = msr_b - res['boots'][m]
            d_pt = msr_pt - res['pts'][m]
            d_lo, d_hi = float(np.nanpercentile(diff_b, 2.5)), float(np.nanpercentile(diff_b, 97.5))
            p1 = float(boot_pvalue(diff_b, alternative='greater'))
            p2 = float(boot_pvalue(diff_b, alternative='two-sided'))
            has_ov = bool(leak_map.get((ds, m), False))
            row = dict(
                split=split_name,
                dataset=ds,
                benchmark=LABEL.get(ds, ds),
                test_type='pairwise_vs_comparator',
                model='ESM-MSR',
                comparator=m,
                comparator_has_overlap=has_ov,
                n_clusters_valid=res['K'],
                n_variants_used=res['n_var_used'],
                n_variants_total=res['n_var_tot'],
                wrho_msr=msr_pt,
                wrho_msr_lo=res['lo']['ESM-MSR'],
                wrho_msr_hi=res['hi']['ESM-MSR'],
                wrho_msr_seed_sd=res['seed_sd']['ESM-MSR'],
                wrho_comp=res['pts'][m],
                wrho_comp_lo=res['lo'][m],
                wrho_comp_hi=res['hi'][m],
                wrho_comp_seed_sd=res['seed_sd'][m],
                delta_wrho=d_pt,
                delta_lo=d_lo,
                delta_hi=d_hi,
                p_one_sided_uncorrected=p1,
                p_two_sided_uncorrected=p2,
                p_two_sided_holm_clean=np.nan,
                resampling_unit='cluster_x_seed',
                B=B,
            )
            if not has_ov:
                clean_idxs.append(len(ds_p_rows))
                clean_p2.append(p2)
                clean_p1.append((p1, m, d_pt))
            ds_p_rows.append(row)

        if clean_p2:
            adj = holm(clean_p2)
            for idx_r, p_adj in zip(clean_idxs, adj):
                ds_p_rows[idx_r]['p_two_sided_holm_clean'] = float(p_adj)

        pval_rows.extend(ds_p_rows)

        # Intersection-union test (IUT) across all clean comparators
        if clean_p1:
            p_iut, worst_m, worst_d = max(clean_p1, key=lambda t: t[0])
            worst_disp = MODELS[worst_m]['label'] if worst_m in MODELS else worst_m
            pval_rows.append(dict(
                split=split_name,
                dataset=ds,
                benchmark=LABEL.get(ds, ds),
                test_type='iut_beats_all_clean',
                model='ESM-MSR',
                comparator=f'all_clean (limiting: {worst_disp})',
                comparator_has_overlap=False,
                n_clusters_valid=res['K'],
                n_variants_used=res['n_var_used'],
                n_variants_total=res['n_var_tot'],
                wrho_msr=msr_pt,
                wrho_msr_lo=res['lo']['ESM-MSR'],
                wrho_msr_hi=res['hi']['ESM-MSR'],
                wrho_msr_seed_sd=res['seed_sd']['ESM-MSR'],
                wrho_comp=res['pts'][worst_m],
                wrho_comp_lo=res['lo'][worst_m],
                wrho_comp_hi=res['hi'][worst_m],
                wrho_comp_seed_sd=res['seed_sd'][worst_m],
                delta_wrho=worst_d,
                delta_lo=np.nan,
                delta_hi=np.nan,
                p_one_sided_uncorrected=float(p_iut),
                p_two_sided_uncorrected=np.nan,
                p_two_sided_holm_clean=np.nan,
                resampling_unit='cluster_x_seed',
                B=B,
            ))

    return pd.DataFrame(src_rows), pd.DataFrame(pval_rows), ds_meta


def _draw_wrho_panel(
    ax: plt.Axes,
    df_sub: pd.DataFrame,
    df_p: pd.DataFrame,
    sets: list[str],
    models: list[str],
    ylabel: str,
    ylim: tuple[float, float],
    *,
    show_overlap_text: bool = False,
) -> None:
    table = {(r.dataset, r.model): float(r.wrho) for r in df_sub.itertuples()}
    cis = {(r.dataset, r.model): (float(r.lo), float(r.hi)) for r in df_sub.itertuples()}
    hollow = {(r.dataset, r.model) for r in df_sub.itertuples() if r.version == 'singles'}
    ds_info = df_sub.drop_duplicates('dataset').set_index('dataset').loc[sets]
    xlabels = [
        f"{LABEL.get(d, d)}\n({int(ds_info.loc[d, 'n_clusters_valid'])} cl., {int(ds_info.loc[d, 'n_variants_used']):,})"
        for d in sets
    ]
    spread = 0.78
    style.dot_panel(
        ax, sets, models, table, cis,
        highlight=['ESM-MSR'], highlight_scale=1.08, hollow=hollow,
        ylabel=ylabel, xlabels=xlabels,
        rot=0, ylim=ylim, spread=spread, size=5.4,
    )
    ax.tick_params(axis='x', labelsize=8.6)
    ax.tick_params(axis='y', labelsize=9.0)
    ax.set_yticks([t for t in np.arange(0.0, 1.001, 0.2) if ylim[0] - 1e-6 <= t <= ylim[1] + 1e-6])

    offs = np.linspace(-spread / 2, spread / 2, len(models))
    for i, d in enumerate(sets):
        sub_d = df_sub[df_sub['dataset'] == d].set_index('model')
        for j, m in enumerate(models):
            if m not in sub_d.index:
                continue
            r0 = sub_d.loc[m]
            if isinstance(r0, pd.DataFrame):
                r0 = r0.iloc[0]
            if bool(r0['leak_flag']):
                x_pt = i + offs[j]
                y_pt = float(r0['wrho'])
                ax.plot(x_pt, y_pt, marker='o', ms=10.5, mfc='none', mec=style.RING, mew=1.1, ls='none', zorder=6)
                lbl = str(r0['overlap_label']) if pd.notna(r0['overlap_label']) else ''
                if show_overlap_text and lbl:
                    lo_ci, hi_ci = float(r0['lo']), float(r0['hi'])
                    place_above = (m == 'GeoDDG-3D')
                    if place_above:
                        y_txt = min(ylim[1] - 0.02, max(hi_ci, y_pt + 0.025) + 0.025)
                        va_txt = 'bottom'
                    else:
                        y_txt = max(ylim[0] + 0.02, min(lo_ci, y_pt - 0.025) - 0.028)
                        va_txt = 'top'
                    ax.text(
                        x_pt, y_txt, lbl, ha='center', va=va_txt,
                        fontsize=6.4, fontweight='semibold', color=style.RING, zorder=8,
                        bbox=dict(fc='white', ec='none', alpha=0.72, pad=0.3),
                    )

    # Compact p_IUT (< 0.05) callouts matching Main Figure 3a
    iut_sub = df_p[df_p['test_type'] == 'iut_beats_all_clean'].set_index('dataset')['p_one_sided_uncorrected']
    for i_ds, ds in enumerate(sets):
        p_v = float(iut_sub.get(ds, np.nan))
        if np.isfinite(p_v) and p_v < 0.05:
            # Place cleanly near top of column, clearing highest whisker in that column
            sub_d = df_sub[df_sub['dataset'] == ds]
            max_hi = float(sub_d['hi'].max())
            y_pos = min(ylim[1] - 0.03, max(0.86, max_hi + 0.06))
            ax.text(
                i_ds, y_pos, rf'$p_{{\mathrm{{IUT}}}}{_fmt_piut(p_v)}$',
                ha='center', va='top', fontsize=8.4, fontweight='semibold', color='#111111',
                bbox=dict(boxstyle='round,pad=0.20', fc='white', ec='#cccccc', alpha=0.92),
                zorder=9,
            )


def main() -> int:
    ap = argparse.ArgumentParser(description='Build SI Figure _fig3a_thermostability_wrho (Reeves 2024 Eq. 2).')
    ap.add_argument('--B', type=int, default=10000, help='Bootstrap replicates (default: 10000).')
    args = ap.parse_args()
    B = int(args.B)

    style.setup()
    th = p05._thermo_data()
    sets = list(th['sets'])       # Exact Main Fig 3a order: ssym, s461, k2369, s783, s2648, q3421, s8754, m1261
    models = list(th['models'])   # Exact EXT_ORDER (10 models)
    leak_map = {(r.dataset, r.model): bool(r.leak_flag) for r in th['S'].itertuples()}
    ov_labels = p05._overlap_short_labels()

    print(f'[1/3] Computing Homology-Restricted w_rho across {len(sets)} datasets (B={B})...')
    raw_hr = fresh_frames(th['S'])
    df_src_hr, df_p_hr, meta_hr = evaluate_split(
        'homology_restricted', sets, models, raw_hr, leak_map, ov_labels, B=B, base_seed=51000,
    )

    print(f'[2/3] Computing Canonical MegaScale (4-part holdout-clean) w_rho across {len(sets)} datasets (B={B})...')
    raw_mega = {ds: MD.load_mega_ext_frame(ds, holdout_clean=True) for ds in sets}
    df_src_mg, df_p_mg, meta_mg = evaluate_split(
        'canonical_megascale_heldout', sets, models, raw_mega, leak_map, ov_labels, B=B, base_seed=61000,
    )

    df_src = pd.concat([df_src_hr, df_src_mg], ignore_index=True)
    df_pval = pd.concat([df_p_hr, df_p_mg], ignore_index=True)

    # Save source data & p-values
    supp_dir = results_dir('supplementary_figs', create=True)
    src_dir = supp_dir / 'source_data'
    pval_dir = supp_dir / 'pvalues'
    ann_dir = supp_dir / 'annotations'
    for d in (src_dir, pval_dir, ann_dir):
        d.mkdir(parents=True, exist_ok=True)

    src_csv = src_dir / '_fig3a_thermostability_wrho_sourcedata.csv'
    pval_csv = pval_dir / '_fig3a_thermostability_wrho_pvalues.csv'
    atomic_to_csv(df_src, src_csv, index=False, float_format='%.6f')
    atomic_to_csv(df_pval, pval_csv, index=False, float_format='%.6f')

    # Render clean 2-panel stacked figure (NO embedded title/subtitle/caption)
    print(f'[3/3] Rendering Supplementary Figure _fig3a_thermostability_wrho.{{png,pdf}}...')
    ymin_all = min(0.0, float(np.floor((np.nanmin(df_src['lo']) - 0.04) * 20) / 20))
    ymin_all = max(-0.10, ymin_all)
    ymax_a = max(1.04, float(np.ceil((np.nanmax(df_src_hr['hi']) + 0.05) * 20) / 20))
    ymax_b = max(1.02, float(np.ceil((np.nanmax(df_src_mg['hi']) + 0.05) * 20) / 20))

    fig = plt.figure(figsize=(11.6, 8.3), facecolor='white')
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.33, left=0.095, right=0.985, top=0.965, bottom=0.145)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[1, 0])

    _draw_wrho_panel(
        ax_a, df_src_hr, df_p_hr, sets, models,
        ylabel="Weighted Spearman's $\\rho$ ($w\\rho$)\nHomology-Restricted split",
        ylim=(ymin_all, ymax_a),
        show_overlap_text=False,
    )
    _draw_wrho_panel(
        ax_b, df_src_mg, df_p_mg, sets, models,
        ylabel="Weighted Spearman's $\\rho$ ($w\\rho$)\nCanonical MegaScale (held-out)",
        ylim=(ymin_all, ymax_b),
        show_overlap_text=False,
    )

    # Panel letters a, b
    ax_a.text(-0.088, 1.025, 'a', transform=ax_a.transAxes, fontsize=13.5, fontweight='bold', va='bottom', ha='left')
    ax_b.text(-0.088, 1.025, 'b', transform=ax_b.transAxes, fontsize=13.5, fontweight='bold', va='bottom', ha='left')

    # Shared bottom legend
    label_ov = {'Rosetta': 'Rosetta', 'ESM3-small-open': 'ESM3-small-open'}
    hs = [Line2D([0], [0], label=label_ov.get(m, MODELS[m]['label']), **style.marker_kwargs(m, size=6.6)) for m in models]
    flagged = [m for m in models if df_src[df_src['model'] == m]['leak_flag'].any()]
    hs.append(Line2D([0], [0], marker='o', ms=8.5, mfc='none', mec=style.RING, mew=1.1, ls='none', label=f'training overlap ({", ".join(flagged)})'))
    hs.extend(style.version_handles())
    fig.legend(
        handles=hs, loc='lower center', bbox_to_anchor=(0.54, 0.012), ncol=5,
        fontsize=8.2, frameon=False, columnspacing=1.0, handletextpad=0.45,
    )

    out_stem = supp_dir / '_fig3a_thermostability_wrho'
    style.save(fig, out_stem)

    # Build concise dataset-by-dataset summary tables for companion annotations
    def _summary_lines(df_s: pd.DataFrame, df_p: pd.DataFrame) -> str:
        lines = []
        iut_df = df_p[df_p['test_type'] == 'iut_beats_all_clean'].set_index('dataset')
        for ds in sets:
            sub = df_s[df_s['dataset'] == ds].set_index('model')
            k_v = int(sub['n_clusters_valid'].iloc[0])
            n_u = int(sub['n_variants_used'].iloc[0])
            n_t = int(sub['n_variants_total'].iloc[0])
            dup = int(sub['n_excl_single_mut_rep'].iloc[0])
            msr_r = sub.loc['ESM-MSR']
            me_r = sub.loc['MutateEverything']
            tm_r = sub.loc['ThermoMPNN']
            sp_r = sub.loc['SPURS']
            p_iut = float(iut_df.loc[ds, 'p_one_sided_uncorrected'])
            lim = str(iut_df.loc[ds, 'comparator'])
            dup_note = f", excl. {dup} single-variant replicate clusters" if dup > 0 else ""
            lines.append(
                f"  - {LABEL.get(ds, ds):6s} ({k_v:3d} valid cl., {n_u:,}/{n_t:,} vars{dup_note}): "
                f"ESM-MSR={msr_r['wrho']:.3f} [{msr_r['lo']:.3f}, {msr_r['hi']:.3f}], "
                f"ME={me_r['wrho']:.3f}, ThermoMPNN={tm_r['wrho']:.3f}, SPURS={sp_r['wrho']:.3f} "
                f"| p_IUT={p_iut:.4f} ({lim})"
            )
        return '\n'.join(lines)

    hr_summary = _summary_lines(df_src_hr, df_p_hr)
    mg_summary = _summary_lines(df_src_mg, df_p_mg)
    iut_hr_sig = df_p_hr[
        (df_p_hr['test_type'] == 'iut_beats_all_clean') & (df_p_hr['p_one_sided_uncorrected'] < 0.05)
    ]
    iut_callout_str = '; '.join(
        f"{r.benchmark}: p_IUT = {r.p_one_sided_uncorrected:.3f}"
        for r in iut_hr_sig.itertuples()
    )

    atomic_write_text(
        ann_dir / '_fig3a_thermostability_wrho.txt',
        f"""Supplementary Figure: _fig3a_thermostability_wrho
=================================================
Title: Per-protein log-weighted Spearman's rank correlation (w_rho) complement to Main-Text Figure 3a across external thermostability benchmarks (B = {B:,}).

Method (Reeves & Kalyaanamoorthy, Nature Machine Intelligence 2024, SI Eq. 2):
  To isolate within-protein mutant ranking from cross-protein baseline calibration shifts and to prevent a few heavily
  sampled scaffolds (e.g., GB1, Staphylococcal nuclease, T4 lysozyme) from dominating pooled Spearman's rho, each
  dataset is aggregated per WT protein cluster i using logarithmic sample-size weighting:
      w_rho = sum_i (rho_i * ln(n_i)) / sum_i ln(n_i),
  summed over all WT protein clusters with n_i >= 2 assayed variants, at least 2 distinct mutations, and non-constant
  experimental ddG labels (retaining 94.4%-100.0% of variants across all 8 benchmarks). Clusters containing only
  replicate measurements of a single identical mutation (6 clusters in S8754 and 10 in M1261; 5 and 10 after canonical
  MegaScale holdout) have undefined within-cluster rank correlation for all sequence/structure models and are excluded.
  Constant model predictions on a valid multi-variant cluster receive rho_i = 0 per Reeves & Kalyaanamoorthy (2024).

Panel Descriptions:
  - Panel a: Homology-Restricted split (main models; direct per-cluster complement to Main-Text Figure 3a) across all 8
    curated external thermostability benchmarks in Main Figure 3a order (Ssym, S461, K2369, S783, S2648, Q3421, S8754,
    M1261). Singles-trained model versions (hollow markers) are evaluated on the 7 single-mutant benchmarks; doubles-
    trained versions (filled markers) are evaluated on M1261. Points show 3-seed means for retrained/stochastic models;
    whiskers show 95% confidence intervals from paired nonparametric protein-cluster x independent-architecture seed
    bootstrapping (`cluster_x_seed`, B = {B:,}). Red rings mark documented training-set overlap (GeoDDG-3D on all 8
    datasets; ESM3ΔG on K2369, S2648, S8754, M1261). Callout boxes annotate intersection-union test p-values (`p_IUT`)
    where ESM-MSR simultaneously outperforms all non-overlapping comparators at p_IUT < 0.05 ({iut_callout_str}).
  - Panel b: Canonical MegaScale split (4-part sequence + structure homology holdout against canonical MegaScale
    train + val) evaluated identically with w_rho across the same 8 benchmarks (x-axis labels report valid clusters and
    contributing variants after canonical holdout filtering).

Homology-Restricted Summary (Panel a):
{hr_summary}

Canonical MegaScale Holdout-Clean Summary (Panel b):
{mg_summary}

Companion Data Files:
  - Source data: 00_supplementary_figs/source_data/_fig3a_thermostability_wrho_sourcedata.csv
  - Paired p-values & IUT tests: 00_supplementary_figs/pvalues/_fig3a_thermostability_wrho_pvalues.csv
""",
    )

    atomic_write_text(
        pval_dir / '_fig3a_thermostability_wrho_pvalues_annotation.txt',
        f"""Statistical Annotation: _fig3a_thermostability_wrho_pvalues.csv
==============================================================
Figure / Panel: Supplementary Figure `_fig3a_thermostability_wrho` (Panels a & b: Reeves & Kalyaanamoorthy 2024
log-n-weighted per-cluster Spearman's rho, w_rho, across all 8 Main-Text Figure 3a external thermostability datasets).

Resampling Procedure:
  - Resampling unit: `cluster_x_seed` (joint nonparametric resampling of valid WT protein clusters via Multinomial(K, 1/K),
    strictly paired across all 10 models within each dataset, combined with independent per-architecture training-seed
    resampling over seeds 1-3 via `msr_analysis.stats.seed_weights_for_family`).
  - Replicates: B = {B:,} (exact two-sided & one-sided empirical bootstrap p-values with 1/(B+1) floor).
  - Multiple-testing correction: Holm-Bonferroni step-down FWER adjustment (`p_two_sided_holm_clean`) computed within
    each (split, dataset) family across all non-overlapping (`comparator_has_overlap == False`) comparators.
  - Intersection-union test (`test_type == 'iut_beats_all_clean'`): `p_IUT = max_m p_one_sided(ESM-MSR > m)` across all
    non-overlapping comparators m in that dataset.
""",
    )

    print(f'Saved {out_stem}.{{png,pdf}}, {src_csv.name}, {pval_csv.name}, and annotations.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
