#!/usr/bin/env python3
"""Build Supplementary Figure `_ablation_fig4.{png,pdf}`:
Ablation comparison reproducing Main-Text Figure 4 (panels a-g) for ESM-MSR
against 7 representative 3-seed Homology-Restricted ablations across all categories:
  - Reference (black): ESM-MSR
  - Loss / Tobit (steel blue): naive MSE (no rank), no rank loss
  - Masking (burnt orange): p1 masked
  - Input (teal): sequence only
  - Architecture (purple): MLP readout head, ESM-C 600M backbone, frozen ESM3 + antisym. MLP

Outputs:
  - analysis/results/00_supplementary_figs/_ablation_fig4.{png,pdf}
  - analysis/results/00_supplementary_figs/annotations/_ablation_fig4.txt
  - analysis/results/00_supplementary_figs/source_data/_ablation_fig4_panel_a_summary.csv
  - analysis/results/00_supplementary_figs/source_data/_ablation_fig4_screening_curves.csv
  - analysis/results/00_supplementary_figs/source_data/_ablation_fig4_pg_activity_curves.csv

Usage:
    PYTHONPATH=src:analysis:analysis/scripts:. python analysis/scripts/build_ablation_fig4.py --B 1000
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT / 'src'), str(_REPO_ROOT / 'analysis'), str(_REPO_ROOT / 'analysis' / 'scripts'), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis import data as D
from msr_analysis import final_runs as FR
from msr_analysis import style
from msr_analysis.heldout import excluded
from msr_analysis.paths import (
    FINAL_PGYM_WT,
    P0,
    PGYM_REF_CSV,
    REFERENCE,
    atomic_to_csv,
    atomic_write_text,
    results_dir,
    runner_folder,
)
from pipelines import p09_screening as p09

GROUP_COLOR = {
    'reference': '#000000',
    'loss': '#2980b9',
    'masking': '#d35400',
    'input': '#16a085',
    'architecture': '#8e44ad',
}

CAT_HEADERS = {
    'oracle': 'Oracle',
    'reference': 'Ref.',
    'loss': 'Loss / Tobit',
    'masking': 'Masking',
    'input': 'Input',
    'architecture': 'Architecture',
}

# (key, family, group, panel_a_label, legend_label, linestyle, lw, zorder)
ROSTER = [
    ('msr', 'FINAL_p0', 'reference', 'ESM-MSR\n(reference)', 'ESM-MSR (reference)', '-', 2.5, 9),
    ('naive_norank', 'FINAL_p0_naive_norank', 'loss', 'naive MSE\n(no rank)', 'naive MSE (no rank)', '-', 2.1, 7),
    ('norank', 'FINAL_p0_norank', 'loss', 'no rank\nloss', 'no rank loss', '--', 1.9, 6),
    ('p1', 'FINAL_p1', 'masking', 'p1\nmasked', 'p1 masked', '-', 2.1, 7),
    ('seqonly', 'FINAL_p0_seqonly', 'input', 'sequence\nonly', 'sequence only', '-', 2.1, 7),
    ('mlp_probe', 'FINAL_p0_mlp_probe', 'architecture', 'MLP\nreadout', 'MLP readout head', '-', 2.1, 7),
    ('esmc600m', 'FINAL_p0_esmc600m', 'architecture', 'ESM-C 600M\nbackbone', 'ESM-C 600M backbone', '--', 2.0, 6),
    ('frozen_antisym', 'FINAL_p0_frozen_antisym', 'architecture', 'frozen ESM3 +\nantisym. MLP', 'frozen ESM3 + antisym. MLP', (0, (1.8, 1.5)), 2.2, 6),
]

SEEDS = (1, 2, 3)


def _find_csv(ds: str, fam: str, seed: int) -> Path:
    base = P0 / runner_folder(ds) / 'final_checkpoints' / fam / f's{seed}'
    for pat in (
        'best.ckpt_sigma1.0_unmasked_predictions.csv',
        'best.ckpt_sigma1.0_skip_reverse_unmasked_predictions.csv',
        'best.ckpt_sigma1.0_independent_predictions.csv',
        'best.ckpt_sigma1.0_skip_reverse_independent_predictions.csv',
        '*predictions*.csv',
    ):
        hits = sorted(base.glob(pat))
        if hits:
            return hits[0]
    raise FileNotFoundError(f'Missing prediction CSV for {fam} s{seed} on {ds} in {base}')


def _align(target_ids: np.ndarray, src_ids: np.ndarray, vals: np.ndarray) -> np.ndarray:
    s = pd.Series(np.asarray(vals, dtype=float), index=pd.Index(src_ids, dtype=object))
    s = s[~s.index.duplicated(keep='first')]
    return s.reindex(pd.Index(target_ids, dtype=object)).to_numpy(dtype=float)


def _load_bench_preds_for_frame(ds: str, sp: pd.DataFrame) -> dict[str, np.ndarray]:
    target_ids = sp['id'].astype(str).to_numpy(dtype=object)

    def _load_one(entry):
        key, fam = entry[0], entry[1]
        col = 'combined_pred' if fam in FR.ALWAYS_COMB_FAMS else 'wt_lora_pred'
        arrs = []
        for s in SEEDS:
            fp = _find_csv(ds, fam, s)
            dfp = pd.read_csv(fp, usecols=['id', col], low_memory=False)
            arrs.append(_align(target_ids, dfp['id'].astype(str).to_numpy(dtype=object), dfp[col].to_numpy(float)))
        return key, np.vstack(arrs)

    with ThreadPoolExecutor(max_workers=8) as ex:
        return dict(ex.map(_load_one, ROSTER))


def _load_pg_activity_ablation_frame() -> tuple[D.Frame, list[str], list[str]]:
    """Lightweight ProteinGym Activity spine + ablation predictions (exact p09 assay-SD z_sd logic)."""
    ref = pd.read_csv(PGYM_REF_CSV)
    ref = ref[ref.coarse_selection_type == 'Activity'].set_index('DMS_id')
    ref = ref[~ref.index.isin(excluded('proteingym'))]
    wtref = pd.read_csv(REFERENCE / 'pg_activity' / 'wt_reference.csv').set_index('DMS_id')
    aicda = pd.read_csv(REFERENCE / 'pg_activity' / 'aicda_wt_by_position.csv').set_index('pos')

    rows = []
    dms_list = list(ref.index)
    enz_list = [d for d in dms_list if d in p09.PG_ENZYME]
    mut_by_dms: dict[str, np.ndarray] = {}

    for dms, r in ref.iterrows():
        base_full = pd.read_csv(FINAL_PGYM_WT / 'FINAL_p0' / 's1' / f'{dms}.csv', usecols=['mutant', 'DMS_score'])
        base = base_full[~base_full['mutant'].str.contains(':')].reset_index(drop=True)
        x = base['DMS_score'].to_numpy(float)
        cut = p09._cutoff_on_scale(r.DMS_binarization_cutoff, x)
        w_pl, _ = p09._plateau(x, cut)
        t = wtref.loc[dms]
        use = np.ones(len(x), bool)
        if t.tier == 'C-position':
            pos = base['mutant'].str.extract(r'(\d+)')[0].astype(int)
            wt = pos.map(aicda['wt_score']).to_numpy(float)
            use = (pos.map(aicda['wt_count_selected']) >= 100).to_numpy()
        elif t.tier == 'C-open':
            wt = np.full(len(x), w_pl)
        else:
            wt = np.full(len(x), t.wt_value)
        var_all = float(x[use].var())
        z_sd = (x - wt) / np.sqrt(var_all)
        mut_arr = base['mutant'].astype(str).to_numpy(dtype=object)
        mut_by_dms[dms] = mut_arr
        rows.append(pd.DataFrame({
            'id': dms + '_' + base['mutant'].astype(str),
            'y': z_sd,
            'z_sd': z_sd,
            'use_wt': use,
            'group': dms,
            'mut': base['mutant'].astype(str),
            'n_mut': 1,
            'use': True,
        }))

    spine = pd.concat(rows, ignore_index=True)

    def _load_one(entry):
        key, fam = entry[0], entry[1]
        col = 'combined_pred' if fam in FR.ALWAYS_COMB_FAMS else 'wt_lora_pred'
        seed_mats = []
        for s in SEEDS:
            chunks = []
            for dms in dms_list:
                fp = FINAL_PGYM_WT / fam / f's{s}' / f'{dms}.csv'
                muts = mut_by_dms[dms]
                if not fp.exists():
                    chunks.append(np.full(len(muts), np.nan, dtype=float))
                else:
                    dpg = pd.read_csv(fp, usecols=['mutant', col])
                    chunks.append(_align(muts, dpg['mutant'].astype(str).to_numpy(dtype=object), dpg[col].to_numpy(float)))
            seed_mats.append(np.concatenate(chunks))
        return key, np.vstack(seed_mats)

    with ThreadPoolExecutor(max_workers=8) as ex:
        preds = dict(ex.map(_load_one, ROSTER))

    return D.Frame('pg_activity_ablations', spine, preds), dms_list, enz_list


def build_specs() -> dict:
    fams = [r[0] for r in ROSTER]
    return dict(
        fam_all=fams,
        fam_transfer=fams,
        fam_label={r[0]: r[4] for r in ROSTER},
        fam_label_singles={r[0]: r[4] for r in ROSTER},
        single_key={r[0]: r[0] for r in ROSTER},
        multi_key={r[0]: r[0] for r in ROSTER},
        fam_style={r[0]: r[0] for r in ROSTER},
        fam_color_all={r[0]: (GROUP_COLOR[r[2]], r[5], r[6], r[7]) for r in ROSTER},
    )


def build_ablation_fig4(B: int = 1000) -> Path:
    specs = build_specs()
    fams = specs['fam_all']
    flab = specs['fam_label_singles']

    print('[ablation_fig4] Loading Homology-Restricted MegaScale test predictions...', flush=True)
    fr_m_base = D.load_frame('tsuboyama_capped_test', heldout=False)
    sp_m = fr_m_base.spine.copy()
    preds_m = _load_bench_preds_for_frame('tsuboyama_capped_test', sp_m)
    fr_m = D.Frame('tsuboyama_capped_test_abl', sp_m, preds_m)

    # Panel a: Property gain @ k=96 (ASA x hydrophobicity)
    print(f'[ablation_fig4] Computing Panel a (ASA x hydrophobicity rectified gain @ k=96, B={B})...', flush=True)
    single = (sp_m['use'] & (sp_m['n_mut'] == 1)).to_numpy()
    y = sp_m['y'].to_numpy(float)
    feat = p09._load_tsu_features(sp_m['id'].tolist())
    libs = sorted(np.unique(sp_m['group'].to_numpy()[single]))
    group = sp_m['group'].to_numpy()
    asa = feat['rel_ASA'].to_numpy(float)
    dh = feat['d_hydrophobicity'].to_numpy(float)
    pool = single & np.isfinite(asa) & np.isfinite(dh)
    cat = np.nan_to_num(np.asarray(2 * (dh > 0) + (asa > 0.5), float)).astype(int)
    dom = [d for d in (np.flatnonzero(pool & (group == lib)) for lib in libs) if len(d)]
    counts = np.random.default_rng(5).multinomial(len(dom), np.full(len(dom), 1.0 / len(dom)), size=B).astype(float)
    k = 96
    dcols = [
        dict(name=r[4], cat=r[2], color=GROUP_COLOR[r[2]], label=r[3], key=r[0])
        for r in ROSTER
    ]
    cat_labels = list(p09.ASA_HYDRO_LABELS)
    ncat = len(cat_labels)
    stats_k = p09._model_cat_stats(fr_m, dcols, y, cat, ncat, dom, k, positive_only=False)

    # Panels b & c: MegaScale [no Cys]
    print(f'[ablation_fig4] Computing Panels b, c (MegaScale [no Cys] screening, B={B})...', flush=True)
    sp_m_nc = sp_m.copy()
    sp_m_nc['use'] = sp_m_nc['use'].to_numpy() & ~sp_m_nc['mut'].astype(str).str.endswith('C').to_numpy()
    fr_m_nc = D.Frame('tsuboyama_capped_test_nocys_abl', sp_m_nc, preds_m)
    df_mega = p09.per_protein_curves('tsuboyama_capped_test', p09.KS_CURVE, 0.5, B, specs, mode='singles', fams=fams, fr=fr_m_nc)

    # Panels d & e: Domainome (held-out, n=436)
    print(f'[ablation_fig4] Loading Domainome held-out predictions & computing Panels d, e (B={B})...', flush=True)
    fr_d_base = D.load_frame('domainome', heldout=True)
    sp_d = fr_d_base.spine.copy()
    preds_d = _load_bench_preds_for_frame('domainome', sp_d)
    fr_d = D.Frame('domainome_abl', sp_d, preds_d)
    df_dom = p09.per_protein_curves('domainome', p09.KS_CURVE, 0.0, B, specs, mode='singles', fams=fams, fr=fr_d)

    # Panels f & g: ProteinGym Activity (held-out, n=38 all, n=16 enzymes)
    print(f'[ablation_fig4] Loading ProteinGym Activity predictions & computing Panels f, g (B={B})...', flush=True)
    fr_act, all_act_ids, enz_act_ids = _load_pg_activity_ablation_frame()
    lf_all = p09._label_frame(fr_act, all_act_ids, 'z_sd', -1, 'use_wt')
    lf_enz = p09._label_frame(fr_act, enz_act_ids, 'z_sd', -1, 'use_wt')
    A_all = p09.per_protein_curves('pg', p09.KS_CURVE, 0.5, B, specs, mode='singles', fams=fams, fr=lf_all).assign(n_assays=len(all_act_ids))
    A_enz = p09.per_protein_curves('pg', p09.KS_CURVE, 0.5, B, specs, mode='singles', fams=fams, fr=lf_enz).assign(n_assays=len(enz_act_ids))

    # Export source data CSVs
    supp_dir = results_dir('supplementary_figs')
    src_dir = supp_dir / 'source_data'
    ann_dir = supp_dir / 'annotations'
    src_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    panel_a_rows = []
    mcols = p09._with_oracle_col(dcols, k)
    for mc in mcols:
        m = mc['name']
        g_mean, g_lo, g_hi = p09._boot_mean_ci(stats_k[m][0], counts)
        p_mean, p_lo, p_hi = p09._boot_mean_ci(stats_k[m][1], counts)
        p_sum = float(p_mean.sum())
        for c_idx, c_lbl in enumerate(cat_labels):
            panel_a_rows.append(dict(
                model=m, category=mc['cat'], quadrant=c_lbl,
                gain_mean=float(g_mean[c_idx]), gain_lo=float(g_lo[c_idx]), gain_hi=float(g_hi[c_idx]),
                picks_mean=float(p_mean[c_idx]), picks_pct=float(100.0 * p_mean[c_idx] / p_sum) if p_sum > 0 else 0.0,
                n_domains=len(dom), n_muts=int(pool.sum()), k=k, B=B,
            ))
    df_pa = pd.DataFrame(panel_a_rows)
    atomic_to_csv(df_pa, src_dir / '_ablation_fig4_panel_a_summary.csv', index=False, float_format='%.5f')
    atomic_to_csv(pd.concat([df_mega, df_dom], ignore_index=True), src_dir / '_ablation_fig4_screening_curves.csv', index=False, float_format='%.5f')
    atomic_to_csv(
        pd.concat([A_all.assign(subset='all'), A_enz.assign(subset='enzymes')], ignore_index=True),
        src_dir / '_ablation_fig4_pg_activity_curves.csv',
        index=False,
        float_format='%.5f',
    )

    # --- Render Figure 4 Ablations (exact Main Fig 4 geometry) ---
    cat_gap = 0.24
    xpad_dist = (0.54, 0.54)
    xs, spans = style.layout_grouped_columns(mcols, gap=cat_gap)
    rng = np.random.default_rng(3)
    colors = p09.PALETTE_CAT[:ncat]
    slot = 0.90
    cw = slot / ncat

    fig = plt.figure(figsize=(16.8, 16.0), facecolor='white')
    gs_a = fig.add_gridspec(
        2, 1, height_ratios=[1.0, 0.145], hspace=0.025,
        left=0.064, right=0.992, top=0.946, bottom=0.702,
    )
    ax_gain = fig.add_subplot(gs_a[0, 0])
    ax_pref = fig.add_subplot(gs_a[1, 0])

    V_orc = stats_k[mcols[0]['name']][0]
    top_val = 0.0
    fs_txt = 13.0
    for mc, x_col in zip(mcols, xs):
        m = mc['name']
        V_m = stats_k[m][0]
        mean, lo, hi = p09._boot_mean_ci(V_m, counts)
        for c_idx in range(ncat):
            x0 = x_col + (c_idx - (ncat - 1) / 2) * cw
            style.raincloud(
                ax_gain, x0, V_m[:, :, c_idx], colors[c_idx],
                mean=float(mean[c_idx]), lo=float(lo[c_idx]), hi=float(hi[c_idx]),
                width=cw * 0.96, rng=rng, transform=p09._symlog_tr, annotate=True, fs=fs_txt,
                label_rotation=90.0,
            )
            top_val = max(top_val, float(p09._symlog_tr(hi[c_idx])), float(p09._symlog_tr(V_m[:, :, c_idx]).max()))

    p09._draw_cat_spans(ax_gain, xs, spans, headers=True, cats=CAT_HEADERS, xpad=xpad_dist, gap=cat_gap, header_fs=15.0)
    tk, tl = p09._symlog_ticks(10 ** (top_val - 1) if top_val > 1 else 1)
    ax_gain.set_yticks(tk)
    ax_gain.set_yticklabels(tl, fontsize=14.2)
    ax_gain.set_ylim(-0.18, top_val + 0.38)
    ax_gain.grid(axis='y', color=style.GRID, lw=0.6, zorder=0)
    y_orc = [float(np.mean(np.nanquantile(p09._symlog_tr(V_orc[:, :, c_idx]), 0.5, axis=1))) for c_idx in range(ncat)]
    for c_idx in range(ncat):
        near_prev = any(abs(y_orc[c_idx] - y_orc[j]) < 0.025 for j in range(c_idx))
        ls = (4.0, (4.0, 4.0)) if near_prev else (0.0, (4.0, 4.0))
        ax_gain.axhline(y_orc[c_idx], color=colors[c_idx], ls=ls, lw=1.15, alpha=0.92, zorder=2)
    ax_gain.set_ylabel(f'Rectified gain @ k={k} (kcal/mol)', fontsize=16.0)
    ax_gain.set_xticks([])

    p09._draw_cat_spans(ax_pref, xs, spans, headers=False, cats=CAT_HEADERS, xpad=xpad_dist, gap=cat_gap)
    ax_pref.set_ylim(0, 1)
    ax_pref.set_yticks([0.5])
    ax_pref.set_yticklabels(['Picks (%)'], fontsize=14.0, fontweight='semibold')
    ax_pref.tick_params(axis='y', length=0, pad=6)
    for sp_name in ('top', 'right', 'left', 'bottom'):
        ax_pref.spines[sp_name].set_visible(False)
    for mc, x_col in zip(mcols, xs):
        m = mc['name']
        p_mean, _, _ = p09._boot_mean_ci(stats_k[m][1], counts)
        p_sum = float(p_mean.sum())
        pcts = (100.0 * p_mean / p_sum) if p_sum > 0 else np.zeros(ncat)
        x_cur = x_col - slot / 2.0
        prev_narrow = False
        for c_idx in range(ncat):
            w_seg = slot * (pcts[c_idx] / 100.0)
            if w_seg <= 0:
                continue
            ax_pref.add_patch(plt.Rectangle((x_cur, 0.06), w_seg, 0.88, fc=colors[c_idx], alpha=0.55, ec='white', lw=1.0, zorder=3))
            if pcts[c_idx] >= 5.0:
                is_narrow = pcts[c_idx] < 21.5
                y_pct = (0.72 if (is_narrow and prev_narrow) else (0.28 if is_narrow and c_idx + 1 < ncat and pcts[c_idx + 1] < 21.5 else 0.50))
                ax_pref.text(
                    x_cur + w_seg / 2.0, y_pct, f'{pcts[c_idx]:.0f}', ha='center', va='center',
                    fontsize=12.8 if pcts[c_idx] >= 12.0 else 12.4, fontweight='bold', color='#1a1a1a', zorder=5,
                )
                prev_narrow = is_narrow
            else:
                prev_narrow = False
            x_cur += w_seg
        ax_pref.add_patch(plt.Rectangle((x_col - slot / 2.0, 0.06), slot, 0.88, fc='none', ec='#555555', lw=0.8, zorder=4))
    ax_pref.set_xticks(xs)
    ax_pref.set_xticklabels([mc['label'] for mc in mcols], fontsize=12.8, linespacing=0.98)
    for tick, mc in zip(ax_pref.get_xticklabels(), mcols):
        if mc['cat'] in GROUP_COLOR:
            tick.set_color(GROUP_COLOR[mc['cat']])
            if mc['cat'] == 'reference':
                tick.set_fontweight('bold')

    leg_a = fig.legend(
        handles=[Patch(fc=colors[c_idx], alpha=0.8, label=cat_labels[c_idx]) for c_idx in range(ncat)],
        loc='upper center', ncol=2, bbox_to_anchor=(0.528, 0.638),
        fontsize=14.5, frameon=False, columnspacing=2.2,
    )
    fig.add_artist(leg_a)

    # Bottom section: Panels b-g
    handles_bc = []
    for f in fams:
        col, ls, lw, _ = specs['fam_color_all'][f]
        handles_bc.append(Line2D([0], [0], color=col, ls=ls, lw=lw + 0.4, label=flab[f]))
    handles_bc.append(Line2D([0], [0], color='#2c3e50', ls=':', lw=2.0, label='oracle'))
    handles_bc.append(Line2D([0], [0], color='#c0392b', ls=(0, (3, 2)), lw=1.8, label='random picks'))
    fig.legend(
        handles=handles_bc, loc='upper center', bbox_to_anchor=(0.528, 0.576),
        ncol=5, fontsize=13.2, handlelength=2.3,
        frameon=True, facecolor='white', edgecolor='#cccccc', columnspacing=1.25,
    )

    gs_bc = fig.add_gridspec(
        2, 3, left=0.066, right=0.988, top=0.450, bottom=0.060,
        hspace=0.42, wspace=0.37,
    )
    axes_bc = np.array([[fig.add_subplot(gs_bc[r, c]) for c in range(3)] for r in range(2)])
    ax_titles: list[tuple[plt.Axes, str]] = []

    for c, (ds_key, d_cur) in enumerate((('tsuboyama_capped_test', df_mega), ('domainome', df_dom))):
        p09._draw_curve_panel(
            axes_bc[0, c], d_cur, fams, flab, specs, False, 'hit_rate', 'rand_hit', 'oracle_hit',
            'hit rate (abundance > wild type)' if ds_key == 'domainome' else 'hit rate (> 0.5 kcal/mol)',
        )
        p09._draw_curve_panel(
            axes_bc[1, c], d_cur, fams, flab, specs, False, 'p_recover', 'rand_rec', 'oracle_rec',
            'P(at least one hit in top K)',
        )
        n_prot = int(d_cur.n_proteins.iloc[0])
        if ds_key == 'domainome':
            ax_titles.append((axes_bc[0, c], f'Domainome: hit rate (n={n_prot})'))
            ax_titles.append((axes_bc[1, c], f'Domainome: hit recovery (n={n_prot})'))
        else:
            ax_titles.append((axes_bc[0, c], f'MegaScale [no Cys]: hit rate (n={n_prot})'))
            ax_titles.append((axes_bc[1, c], f'MegaScale [no Cys]: hit recovery (n={n_prot})'))
        axes_bc[1, c].set_xlabel('variants screened per protein (K)', fontsize=15.2)

    for r_i, (A_cur, nm) in enumerate(((A_all, 'all held-out'), (A_enz, 'enzymes'))):
        p09._draw_curve_panel(
            axes_bc[r_i, 2], A_cur, fams, flab, specs, False, 'hit_rate', 'rand_hit', None,
            'fraction of the K picks\nthat hurt (lower is better)',
        )
        ax_titles.append((axes_bc[r_i, 2], f'PGym Activity: {nm} (n={int(A_cur.n_assays.iloc[0])})'))
        axes_bc[r_i, 2].set_ylim(0, None)
    axes_bc[1, 2].set_xlabel('variants screened per assay (K)', fontsize=15.2)

    for ax_sub in axes_bc.ravel():
        ax_sub.yaxis.label.set_fontsize(15.2)
        ax_sub.tick_params(axis='both', labelsize=13.6)

    fig.canvas.draw()
    r_rend = fig.canvas.get_renderer()
    for ax_t, raw_t in ax_titles:
        max_w = 0.99 * ax_t.get_window_extent(r_rend).width
        fs_t = 15.0
        t_obj = ax_t.set_title(raw_t, loc='left', fontsize=fs_t, fontweight='bold', pad=7)
        while fs_t > 12.0 and t_obj.get_window_extent(r_rend).width > max_w:
            fs_t -= 0.2
            t_obj.set_fontsize(fs_t)

    fig.canvas.draw()
    y_row0 = axes_bc[0, 0].get_position().y1 + 0.036
    y_row1 = axes_bc[1, 0].get_position().y1 + 0.036
    fig.text(0.008, 0.992, 'a', ha='left', va='top', fontsize=19.4, fontweight='bold')
    for col_i, (top_ltr, bot_ltr) in enumerate((('b', 'c'), ('d', 'e'), ('f', 'g'))):
        pos_c = axes_bc[0, col_i].get_position()
        x_lbl = 0.008 if col_i == 0 else pos_c.x0 - 0.068
        fig.text(x_lbl, y_row0, top_ltr, ha='left', va='top', fontsize=19.4, fontweight='bold')
        fig.text(x_lbl, y_row1, bot_ltr, ha='left', va='top', fontsize=19.4, fontweight='bold')

    out_stem = supp_dir / '_ablation_fig4'
    style.save(fig, out_stem)
    plt.close(fig)

    # Companion plain-text annotation
    def _val(df_cur: pd.DataFrame, fam_k: str, met: str, k_v: int) -> float:
        sub = df_cur[(df_cur['family'] == fam_k) & (df_cur['metric'] == met) & (df_cur['K'] == k_v)]
        return float(sub['value'].iloc[0]) if len(sub) else float('nan')

    summary_lines = []
    for key_k, _, grp, _, lbl, _, _, _ in ROSTER:
        tot_g = float(df_pa[df_pa['model'] == lbl]['gain_mean'].sum())
        summary_lines.append(
            f"  - {lbl} [{grp}]: Panel a gain@96 = {tot_g:.2f} kcal/mol | "
            f"MegaScale HR@1/10 = {_val(df_mega, key_k, 'hit_rate', 1):.3f}/{_val(df_mega, key_k, 'hit_rate', 10):.3f} | "
            f"Domainome HR@1/10 = {_val(df_dom, key_k, 'hit_rate', 1):.3f}/{_val(df_dom, key_k, 'hit_rate', 10):.3f} | "
            f"PGym Activity harm@10 = {_val(A_all, key_k, 'hit_rate', 10):.3f} (enzymes {_val(A_enz, key_k, 'hit_rate', 10):.3f})"
        )

    n_mega = int(df_mega.n_proteins.iloc[0])
    n_dom = int(df_dom.n_proteins.iloc[0])
    note = (
        'Supplementary Figure — ESM-MSR Ablations on Virtual Screening, Biophysical Property Gain, and Activity Preservation\n'
        '====================================================================================================================\n\n'
        f'Ablation-focused companion to Main-Text Figure 4 (panels a–g; B = {B:,} joint domain/assay x seed bootstrap) comparing '
        'reference ESM-MSR (black) against 7 representative 3-seed Homology-Restricted ablations colored by ablation category '
        '(matching _ablation_pareto_fig3d: Loss/Tobit = steel blue, Masking = burnt orange, Input = teal, Architecture = purple). '
        'All models use WT-view single-mutant readouts except frozen ESM3 + antisym. MLP, which inherently requires its dual-pass '
        'antisymmetric readout on every variant.\n\n'
        f'a. Per-property rectified stability gain @ k = {k} across Δ hydrophobicity x relative ASA quadrants + Picks (%) strip on '
        f'Homology-Restricted MegaScale test domains (n = {len(dom)} domains with structural features, {int(pool.sum()):,} single mutants).\n'
        f'b, c. Homology-Restricted MegaScale test set [no Cys] single-mutant virtual screening (n = {n_mega} domains): '
        '(b) hit rate (> 0.5 kcal/mol), (c) P(at least one hit in top K). Gray band shows the 95% bootstrap CI of reference ESM-MSR.\n'
        f'd, e. Held-out Domainome single-mutant virtual screening (n = {n_dom} domains under the 4-part homology holdout filter): '
        '(d) hit rate (abundance > wild type), (e) P(at least one hit in top K).\n'
        f'f, g. Held-out ProteinGym Activity single-mutant screening: (f) all {len(all_act_ids)} held-out Activity assays, '
        f'(g) {len(enz_act_ids)} held-out enzymes. Fraction of top-K picks that hurt activity (> 0.5 assay SD below measured WT; lower is better).\n\n'
        'Summary statistics (3-seed means):\n'
        + '\n'.join(summary_lines)
        + '\n'
    )
    atomic_write_text(ann_dir / '_ablation_fig4.txt', note)
    print(f'[ablation_fig4] Saved {out_stem}.{{png,pdf}} and {ann_dir / "_ablation_fig4.txt"}', flush=True)
    return out_stem


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--B', type=int, default=1000)
    args = ap.parse_args()
    build_ablation_fig4(B=args.B)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
