#!/usr/bin/env python3
"""Render Supplementary Figure `_fig3a_thermostability_protein_clusters.{png,pdf}`
comparing protein-cluster (`cluster_x_seed`) 95% CIs on the 8 external thermostability
benchmarks alongside per-dataset mutation sparsity diagnostics.

Reads `00_supplementary_figs/source_data/_fig3a_thermostability_protein_clusters_sourcedata.csv`
produced by `export_summary_tables_and_pvalues.py --stages fig3a`.
Strictly adheres to the clean-figure policy (no embedded titles or captions inside image files;
full metadata written to `00_supplementary_figs/annotations/_fig3a_thermostability_protein_clusters.txt`).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

_SCRIPT_DIR = Path(__file__).resolve().parent
_ANALYSIS_DIR = _SCRIPT_DIR.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
for _p in (str(_REPO_ROOT / 'src'), str(_ANALYSIS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis import models as M
from msr_analysis import style
from msr_analysis.external import EXT_ORDER
from msr_analysis.paths import atomic_write_text, results_dir
from msr_analysis.registry import LABEL, MODELS


def main() -> int:
    style.setup()
    supp_dir = results_dir('supplementary_figs', create=True)
    src_csv = supp_dir / 'source_data' / '_fig3a_thermostability_protein_clusters_sourcedata.csv'
    if not src_csv.exists():
        raise FileNotFoundError(f'Missing {src_csv}; run export_summary_tables_and_pvalues.py --stages fig3a first.')
    df = pd.read_csv(src_csv)
    sets = list(df.sort_values('order').drop_duplicates('dataset')['dataset'])
    models = [m for m in EXT_ORDER if (df['model'] == m).any()]

    # Determine single vs double version hollow styling matching Figure 3a
    hollow: set[tuple[str, str]] = set()
    for r in df.itertuples():
        spec = M.BY_NAME.get(r.model)
        if spec is not None and spec.two_versions and r.dataset not in ('ptmul', 'm1261'):
            hollow.add((r.dataset, r.model))

    table = {(r.dataset, r.model): float(r.rho) for r in df.itertuples()}
    cis_cl = {(r.dataset, r.model): (float(r.lo_cluster), float(r.hi_cluster)) for r in df.itertuples()}
    ymin = min(0.0, float(np.floor((np.nanmin(df['lo_cluster']) - 0.04) * 20) / 20))
    ymax = max(0.98, float(np.ceil((np.nanmax(df['hi_cluster']) + 0.04) * 20) / 20))
    ymax = min(1.04, ymax)

    # Per-dataset cluster & sparsity stats in display order
    ds_meta = df.drop_duplicates('dataset').set_index('dataset').loc[sets]
    xlabels_a = [
        f"{LABEL.get(d, d)}\n({int(ds_meta.loc[d, 'n_clusters'])} cl., {int(ds_meta.loc[d, 'n_variants']):,})"
        for d in sets
    ]

    fig = plt.figure(figsize=(11.4, 7.1))
    gs = fig.add_gridspec(2, 1, height_ratios=[2.35, 1.08], hspace=0.44, left=0.075, right=0.925, top=0.95, bottom=0.175)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[1, 0])

    # Panel a: Figure 3a with protein-cluster (cluster x seed) 95% CIs
    spread = 0.78
    style.dot_panel(
        ax_a, sets, models, table, cis_cl,
        highlight=['ESM-MSR'], highlight_scale=1.08, hollow=hollow,
        ylabel=r"Spearman's $\rho$ (pooled, cluster CI)",
        xlabels=xlabels_a,
        rot=0, ylim=(ymin, ymax), spread=spread, size=5.4,
    )
    ax_a.tick_params(axis='x', labelsize=8.6)
    ax_a.tick_params(axis='y', labelsize=9.0)
    offs = np.linspace(-spread / 2, spread / 2, len(models))
    for i, d in enumerate(sets):
        sub_d = df[df['dataset'] == d].set_index('model')
        for j, m in enumerate(models):
            if m not in sub_d.index:
                continue
            r0 = sub_d.loc[m]
            if isinstance(r0, pd.DataFrame):
                r0 = r0.iloc[0]
            if bool(r0['leak_flag']):
                x_pt = i + offs[j]
                y_pt = float(r0['rho'])
                ax_a.plot(x_pt, y_pt, marker='o', ms=10.5, mfc='none', mec=style.RING, mew=1.1, ls='none', zorder=6)

    # Panel b: Per-dataset sparsity (% clusters with <= 3 mutations) & SE_cluster / SE_mutation inflation ratio
    xs = np.arange(len(sets), dtype=float)
    pct_le3 = [float(ds_meta.loc[d, 'pct_clusters_le3_muts']) for d in sets]
    med_muts = [float(ds_meta.loc[d, 'median_muts_per_cluster']) for d in sets]
    se_ratio = [
        float((df[df['dataset'] == d]['se_cluster'] / df[df['dataset'] == d]['se_mut']).median())
        for d in sets
    ]

    w_bar = 0.36
    ax_b.bar(xs - w_bar / 2, pct_le3, width=w_bar, color='#5B8DB8', alpha=0.88, edgecolor='#2c4c6b', lw=0.7, label='% clusters with ≤ 3 mutations')
    ax_b.set_ylabel('Sparse clusters (%)', fontsize=9.2, color='#2c4c6b')
    ax_b.set_ylim(0, 105)
    ax_b.tick_params(axis='y', labelcolor='#2c4c6b', labelsize=8.6)
    ax_b.set_xticks(xs)
    ax_b.set_xticklabels([f'{LABEL.get(d, d)}\n(med. {med_muts[i]:.0f}/cl)' for i, d in enumerate(sets)], fontsize=8.6)
    ax_b.grid(axis='y', color=style.GRID, lw=0.6, zorder=0)
    ax_b.spines['top'].set_visible(False)

    ax_b2 = ax_b.twinx()
    ax_b2.bar(xs + w_bar / 2, se_ratio, width=w_bar, color='#D98245', alpha=0.88, edgecolor='#804015', lw=0.7, label=r'Median $\mathrm{SE}_{\mathrm{cluster}} / \mathrm{SE}_{\mathrm{mut}}$')
    ax_b2.axhline(1.0, color='#804015', ls='--', lw=0.8, alpha=0.6)
    ax_b2.set_ylabel(r'CI width ratio ($\mathrm{SE}_{\mathrm{cluster}} / \mathrm{SE}_{\mathrm{mut}}$)', fontsize=9.2, color='#804015')
    ax_b2.set_ylim(0, max(se_ratio) * 1.24)
    ax_b2.tick_params(axis='y', labelcolor='#804015', labelsize=8.6)
    ax_b2.spines['top'].set_visible(False)

    for i in range(len(sets)):
        ax_b.text(xs[i] - w_bar / 2, pct_le3[i] + 2.0, f'{pct_le3[i]:.0f}%', ha='center', va='bottom', fontsize=7.8, color='#2c4c6b', fontweight='semibold')
        ax_b2.text(xs[i] + w_bar / 2, se_ratio[i] + max(se_ratio) * 0.025, f'{se_ratio[i]:.1f}×', ha='center', va='bottom', fontsize=7.8, color='#804015', fontweight='semibold')

    # Clean legend centered just above Panel b (zero overlap with bars)
    h_b1, l_b1 = ax_b.get_legend_handles_labels()
    h_b2, l_b2 = ax_b2.get_legend_handles_labels()
    ax_b2.legend(h_b1 + h_b2, l_b1 + l_b2, loc='lower center', bbox_to_anchor=(0.5, 1.02), frameon=False, fontsize=8.4, ncol=2, columnspacing=1.6)

    # Panel letters (a, b) — clean figure policy: no embedded suptitle or caption
    ax_a.text(-0.062, 1.03, 'a', transform=ax_a.transAxes, fontsize=13, fontweight='bold', va='bottom', ha='left')
    ax_b.text(-0.062, 1.05, 'b', transform=ax_b.transAxes, fontsize=13, fontweight='bold', va='bottom', ha='left')

    # Shared model legend at bottom with generous separation from Panel b x-labels
    label_ov = {'Rosetta': 'Rosetta', 'ESM3-small-open': 'ESM3-small-open'}
    hs = [Line2D([0], [0], label=label_ov.get(m, MODELS[m]['label']), **style.marker_kwargs(m, size=6.6)) for m in models]
    flagged = [m for m in models if df[df['model'] == m]['leak_flag'].any()]
    hs.append(Line2D([0], [0], marker='o', ms=8.5, mfc='none', mec=style.RING, mew=1.1, ls='none', label=f'training overlap ({", ".join(flagged)})'))
    hs.extend(style.version_handles())
    fig.legend(handles=hs, loc='lower center', bbox_to_anchor=(0.5, 0.012), ncol=5, fontsize=8.1, frameon=False, columnspacing=1.0, handletextpad=0.45)

    out_stem = supp_dir / '_fig3a_thermostability_protein_clusters'
    style.save(fig, out_stem)

    ann_dir = supp_dir / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)
    sparsity_md = '\n'.join(
        f"  - {LABEL.get(d, d):6s}: {int(ds_meta.loc[d, 'n_clusters']):3d} clusters, {int(ds_meta.loc[d, 'n_variants']):5,d} variants, "
        f"median {ds_meta.loc[d, 'median_muts_per_cluster']:.1f} muts/cluster, {ds_meta.loc[d, 'pct_clusters_le3_muts']:.1f}% clusters <= 3 muts, "
        f"median SE_cluster/SE_mut = {se_ratio[i]:.2f}x"
        for i, d in enumerate(sets)
    )
    atomic_write_text(
        ann_dir / '_fig3a_thermostability_protein_clusters.txt',
        f"""Supplementary Figure: _fig3a_thermostability_protein_clusters
=============================================================
Title: Protein-cluster resampling sensitivity analysis for external thermostability benchmarks (companion to Main-Text Figure 3a).

Panel Descriptions:
  - Panel a: Pooled Spearman's rank correlation (rho) across all 9 curated external thermostability benchmarks
    (Ssym, S461, K2369, S783, S2648, Q3421, S8754, M1261, PTMUL), with 95% confidence intervals computed via paired
    nonparametric protein-cluster x independent-architecture training-seed bootstrap (`cluster_x_seed`, B = 10,000)
    rather than mutation-level resampling (`mutation_x_seed`, Main-Text Figure 3a). X-axis labels indicate the
    number of unique homology clusters (`cl.`) and total assayed variants per dataset. Red rings denote documented
    training overlap (GeoDDG-3D on all 9 datasets; ESM3ΔG on K2369, S2648, S8754, M1261, PTMUL). Hollow markers indicate
    singles-trained versions on single-mutant benchmarks; filled markers indicate multi-mutant versions on M1261 and PTMUL.
  - Panel b: Per-dataset cluster sparsity (left axis, blue: percentage of homology clusters containing <= 3 assayed
    mutations; median mutations per cluster annotated below x-ticks) contrasted with the median bootstrap standard-error
    inflation ratio `SE_cluster / SE_mutation` across models (right axis, orange).

Dataset Sparsity & Uncertainty Summary:
{sparsity_md}

Methodological Note:
  Because curated literature thermostability datasets are highly sparse per protein (median 2–9 mutations per cluster,
  with 26%–65% of clusters containing <= 3 mutations in the single-mutant sets and heavily imbalanced cluster sizes in
  small sets such as Ssym with only 15 clusters), mutation-level resampling (`mutation_x_seed`) is retained as primary
  for Main-Text Figure 3a, while this figure and `00_supplementary_figs/pvalues/figure3a_thermostability_protein_clusters_pvalues.csv`
  provide the conservative cluster-level sensitivity check.
""",
    )
    print(f'Saved {out_stem}.{{png,pdf}} and companion annotation.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
