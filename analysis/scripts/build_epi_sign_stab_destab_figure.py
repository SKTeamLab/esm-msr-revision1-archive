#!/usr/bin/env python3
"""Build Supplementary Figure: Pooled pure epistasis-label classification (AUROC)
stratified into stabilizing (ΔΔG_double > 0, n = 274 across 7 scaffolds) vs.
destabilizing (ΔΔG_double <= 0, n = 12,181 across 13 scaffolds) MegaScale test doubles.

Each model is scored by its predicted epistasis:
  - Left hatched bar (////): classifying floor-corrected residual epistasis r > 0 vs. r <= 0
    using predicted residual r_hat = dddG_hat - E[dddG_hat | x_hat].
  - Right solid bar: classifying raw epistasis δΔΔG > 0 vs. δΔΔG <= 0 using predicted
    raw epistasis dddG_hat = pred_AB - (pred_A + pred_B).

Includes an explicit Tobit-linked additive control (`ESM-MSR (Tobit add.)`) directly
beside ESM-MSR, in addition to the dashed 0.50 chance baseline (exact score of any
strictly additive latent predictor). Error bars and paired p-values use joint
[scaffold x seed] cluster bootstrap resampling so CIs reflect scaffold-level uncertainty.

Exports (clean SI figure: zero embedded titles/captions, companion annotation text):
  - analysis/results/00_supplementary_figs/_epi_sign_stab_destab.{png,pdf}
  - analysis/results/00_supplementary_figs/annotations/_epi_sign_stab_destab.txt
  - analysis/results/00_supplementary_figs/source_data/_epi_sign_stab_destab_summary.csv
  - analysis/results/00_supplementary_figs/pvalues/_epi_sign_stab_destab_pvalues.csv

Usage:
    PYTHONPATH=src:analysis:. python analysis/scripts/build_epi_sign_stab_destab_figure.py --fast   # B = 100 draft
    PYTHONPATH=src:analysis:. python analysis/scripts/build_epi_sign_stab_destab_figure.py --B 1000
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
from sklearn.metrics import average_precision_score, roc_auc_score

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT / 'src'), str(_REPO_ROOT / 'analysis'), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from esm_msr import epi_metrics as E
from esm_msr.val_stats import tobit_link
from msr_analysis import models as M
from msr_analysis import style
from msr_analysis.boot import ci
from msr_analysis.data import load_frame
from msr_analysis.paths import atomic_to_csv, atomic_write_text, results_dir
from msr_analysis.stats import boot_pvalue, holm, make_domain_seed_draws, seed_weights_for_family
from msr_analysis.tobit import TOBIT
from pipelines import p06_epistasis_hierarchy as p06


# Canonical 9-model roster + explicit Tobit-linked additive ESM-MSR control
CANONICAL_SPECS: list[dict] = [
    dict(name='ProSST',            tick='ProSST',             cat='zeroshot',   kind='model', double='prosst:comb',    single='prosst'),
    dict(name='ProteinMPNN',       tick='Protein-\nMPNN',     cat='zeroshot',   kind='model', double='pmpnn',          single='pmpnn+'),
    dict(name='ESM3-small-open',   tick='ESM3-\nsmall-open',  cat='zeroshot',   kind='model', double='msrrel@0:comb',  single='msrrel@0:wt'),
    dict(name='ESM-MSR',           tick='ESM-MSR',            cat='transfer',   kind='model', double='msrp0:comb',     single='msrp0:wt'),
    dict(name='Mutate Everything', tick='Mutate\nEverything', cat='transfer',   kind='model', double='me2',            single='me1'),
    dict(name='ThermoMPNN',        tick='Thermo-\nMPNN',      cat='transfer',   kind='model', double='tmpnnd',         single='tmpnn'),
    dict(name='SPURS',             tick='SPURS',              cat='transfer',   kind='model', double='spursm',         single='spurs'),
    dict(name='GeoDDG-3D',         tick='GeoDDG-\n3D',        cat='supervised', kind='model', double='geoddg',         single='geoddg+'),
    dict(name='Rosetta',           tick='Rosetta',            cat='supervised', kind='model', double='rosetta',        single='rosetta+'),
]

MODEL_SPECS: list[dict] = (
    CANONICAL_SPECS[:4]
    + [
        dict(
            name='ESM-MSR (Tobit add.)',
            tick='ESM-MSR\n(Tobit\nadd.)',
            cat='transfer',
            kind='tobit_add',
            double=None,
            single='msrp0:wt',
            color_override='#737373',
        ),
    ]
    + CANONICAL_SPECS[4:]
)

RETRAINED_COMPS = ('Mutate Everything', 'ThermoMPNN', 'SPURS')

CAT_HEADERS = {
    'zeroshot': 'Zero-shot',
    'transfer': 'Retrained on Homology-Restricted MegaScale',
    'supervised': 'Supervised,\nnot MegaScale',
}


def _color_for(spec: dict) -> str:
    if spec.get('color_override'):
        return str(spec['color_override'])
    name = spec['name']
    lookup = 'MutateEverything' if name == 'Mutate Everything' else name
    c = M.column(lookup, 'all')
    if c is not None and 'color' in c:
        return str(c['color'])
    return '#666666'


def _fmt_p(p: float, B: int) -> str:
    if not np.isfinite(p):
        return '=n/a'
    floor = 1.0 / (B + 1.0)
    if p <= floor + 1e-12:
        if B >= 10_000:
            return r'<10^{-4}'
        if B >= 1_000:
            return r'<10^{-3}'
        return '<0.01'
    if p < 0.01:
        return f'={p:.3f}'
    return f'={p:.2f}' if B < 500 else f'={p:.3f}'


def _p_to_stars(p: float) -> str:
    if p is None or not np.isfinite(p):
        return ''
    if p < 1e-4:
        return '****'
    if p < 1e-3:
        return '***'
    if p < 1e-2:
        return '**'
    if p < 0.05:
        return '*'
    return 'ns'


def _weighted_auroc(y_bin: np.ndarray, scores: np.ndarray, sample_weight: np.ndarray) -> float:
    """Fast exact weighted AUROC via sklearn (handles scaffold cluster multiplicities cleanly)."""
    ok = np.isfinite(y_bin) & np.isfinite(scores) & (sample_weight > 0)
    if int(ok.sum()) < 2:
        return float('nan')
    yb = y_bin[ok]
    if len(np.unique(yb)) < 2:
        return float('nan')
    return float(roc_auc_score(yb, scores[ok], sample_weight=sample_weight[ok]))


def _weighted_auprc(y_bin: np.ndarray, scores: np.ndarray, sample_weight: np.ndarray) -> float:
    ok = np.isfinite(y_bin) & np.isfinite(scores) & (sample_weight > 0)
    if int(ok.sum()) < 2:
        return float('nan')
    yb = y_bin[ok]
    if len(np.unique(yb)) < 2:
        return float('nan')
    return float(average_precision_score(yb, scores[ok], sample_weight=sample_weight[ok]))


def load_epistasis_predictions() -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, dict[str, np.ndarray]],
    dict[str, float],
]:
    """Load MegaScale test double-mutant epistasis labels and per-seed predicted epistasis
    arrays (both saturation-subtracted residual r_hat and raw dddG_hat) for all 10 entries.
    """
    fr = load_frame('tsuboyama_capped_test')
    epi_sp = p06._prep_epi_spine(fr.spine)
    idx_use, base = epi_sp
    ref_tb = p06._make_epi_table_fast(
        epi_sp,
        fr.preds['msrp0:wt'][0],
        fr.preds['msrp0:comb'][0],
        heads=('epi', 'add'),
    )
    rm_ref, _ = E.beyond_global(ref_tb, 'epi')

    keys = list(base['mut_key'])
    st = np.asarray([str(s) for s in base['subset_type']])
    gt = np.asarray(base['ddG'], float)
    dddg_arr = np.asarray(base['dddG'], float)
    c_arr = np.asarray(base['dG_wt'], float)
    single_idx = {
        tuple(k[0]): i
        for i, k in enumerate(keys)
        if st[i] in E.SINGLE_SUBSETS and k is not None and len(k) == 1 and np.isfinite(gt[i])
    }

    dbl_b, s1_b, s2_b, lib_ids, lib_names = [], [], [], [], []
    lib_id_map: dict[tuple, int] = {}
    for i, k in enumerate(keys):
        if st[i] not in E.DOUBLE_SUBSETS or k is None or len(k) != 2:
            continue
        if not (np.isfinite(dddg_arr[i]) and np.isfinite(gt[i]) and np.isfinite(c_arr[i])):
            continue
        m1, m2 = tuple(k[0]), tuple(k[1])
        if m1[:-1] > m2[:-1]:
            m1, m2 = m2, m1
        i1, i2 = single_idx.get(m1), single_idx.get(m2)
        if i1 is None or i2 is None:
            continue
        lib_key = tuple(k[0][:-2])
        lid = lib_id_map.setdefault(lib_key, len(lib_id_map))
        raw_name = str(lib_key[0])
        dbl_b.append(i)
        s1_b.append(i1)
        s2_b.append(i2)
        lib_ids.append(lid)
        lib_names.append(raw_name[:-4] if raw_name.endswith('.pdb') else raw_name)

    dbl_b_arr = np.asarray(dbl_b, int)
    s1_f = idx_use[np.asarray(s1_b, int)]
    s2_f = idx_use[np.asarray(s2_b, int)]
    libs = np.asarray(lib_names, dtype=str)

    assert len(lib_ids) == ref_tb.n and np.array_equal(np.asarray(lib_ids, int), ref_tb.lib)
    assert np.allclose(ref_tb.y, gt[dbl_b_arr], equal_nan=True)
    assert np.allclose(ref_tb.dddG, dddg_arr[dbl_b_arr], equal_nan=True)

    y = ref_tb.y
    dddg = ref_tb.dddG
    c = ref_tb.c
    stab = y > 0.0
    rpos = (rm_ref > 0.0).astype(int)
    dpos = (dddg > 0.0).astype(int)
    link_fn = tobit_link(**TOBIT)

    preds: dict[str, dict[str, np.ndarray]] = {}
    for spec in MODEL_SPECS:
        name = spec['name']
        if spec['kind'] == 'model':
            p_dbl = fr.preds[spec['double']]
            p_sng = fr.preds[spec['single']]
            ns = int(p_dbl.shape[0])
            rp_mat = np.full((ns, len(y)), np.nan)
            dd_mat = np.full((ns, len(y)), np.nan)
            for si in range(ns):
                tb = p06._make_epi_table_fast(
                    epi_sp,
                    p_sng[min(si, p_sng.shape[0] - 1)],
                    p_dbl[si],
                    heads=('epi', 'add'),
                )
                _, rp = E.beyond_global(tb, 'epi')
                rp_mat[si] = rp
                dd_mat[si] = tb.P['epi'] - (tb.PA['add'] + tb.PB['add'])
            preds[name] = dict(residual=rp_mat, raw=dd_mat)
        else:
            # Tobit-linked WT-additive control: observed-scale floor compression without latent epistasis
            p_sng = fr.preds[spec['single']]
            ns = int(p_sng.shape[0])
            rp_mat = np.full((ns, len(y)), np.nan)
            dd_mat = np.full((ns, len(y)), np.nan)
            for si in range(ns):
                s1 = p_sng[si][s1_f].astype(float)
                s2 = p_sng[si][s2_f].astype(float)
                obs_dbl = link_fn(c + s1 + s2) - c
                obs_s1 = link_fn(c + s1) - c
                obs_s2 = link_fn(c + s2) - c
                p_dddg = obs_dbl - obs_s1 - obs_s2
                rp_mat[si] = p_dddg - E.smooth_on(c + s1 + s2, p_dddg)
                dd_mat[si] = p_dddg
            preds[name] = dict(residual=rp_mat, raw=dd_mat)

    meta = dict(
        n_stab=int(stab.sum()),
        n_stab_rpos=int(rpos[stab].sum()),
        n_stab_rneg=int((1 - rpos[stab]).sum()),
        n_stab_dpos=int(dpos[stab].sum()),
        n_stab_dneg=int((1 - dpos[stab]).sum()),
        n_dest=int((~stab).sum()),
        n_dest_rpos=int(rpos[~stab].sum()),
        n_dest_rneg=int((1 - rpos[~stab]).sum()),
        n_dest_dpos=int(dpos[~stab].sum()),
        n_dest_dneg=int((1 - dpos[~stab]).sum()),
        n_scaf_stab=int(len(np.unique(libs[stab]))),
        n_scaf_dest=int(len(np.unique(libs[~stab]))),
        auroc_dgwt_stab_r=float(roc_auc_score(rpos[stab], c[stab])),
        auroc_dgwt_stab_d=float(roc_auc_score(dpos[stab], c[stab])),
        auroc_dgwt_dest_r=float(roc_auc_score(rpos[~stab], c[~stab])),
        auroc_dgwt_dest_d=float(roc_auc_score(dpos[~stab], c[~stab])),
    )
    return libs, stab, rpos, dpos, c, preds, meta


def cluster_bootstrap_pooled(
    libs: np.ndarray,
    stab: np.ndarray,
    rpos: np.ndarray,
    dpos: np.ndarray,
    preds: dict[str, dict[str, np.ndarray]],
    *,
    B: int = 100,
    seed: int = 414,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, float]]]:
    """Run B joint [scaffold x seed] cluster bootstrap replicates for pooled AUROC
    (plus positive-class and minority-class AUPRC diagnostics).
    """
    panels = [
        dict(panel='a', regime='stab', mask=stab,  seed_off=0),
        dict(panel='b', regime='dest', mask=~stab, seed_off=10),
    ]
    targets = [
        dict(subset='residual', y_bin=rpos, pred_key='residual'),
        dict(subset='raw',      y_bin=dpos, pred_key='raw'),
    ]

    external_names = [s['name'] for s in CANONICAL_SPECS if s['name'] != 'ESM-MSR']

    summary_rows: list[dict] = []
    pval_rows: list[dict] = []
    stats_lookup: dict[str, dict[str, float]] = {}

    for pcfg in panels:
        mask = pcfg['mask']
        scafs = sorted(np.unique(libs[mask]).tolist())
        n_scaf = len(scafs)
        sub_idx = np.flatnonzero(mask)
        scaf_code = np.searchsorted(scafs, libs[sub_idx])  # 0..n_scaf-1 aligned to sub_idx
        cnt_d, _ = make_domain_seed_draws(n_scaf, B=B, seed=seed + pcfg['seed_off'], seed_counts=(3,))
        ones_w = np.ones(len(sub_idx), dtype=float)

        for tcfg in targets:
            sub_key = tcfg['subset']
            y_sub = tcfg['y_bin'][sub_idx]
            task_key = f"{pcfg['regime']}_{sub_key}"

            rep_map: dict[str, np.ndarray] = {}
            pt_map: dict[str, float] = {}
            gt_raw: list[float] = []
            gt_meta: list[tuple[str, float, float, float, float]] = []

            for spec in MODEL_SPECS:
                name = spec['name']
                score_mat = preds[name][tcfg['pred_key']][:, sub_idx]  # (n_seeds, n_sub)
                ns = score_mat.shape[0]

                # Point estimates (mean across seeds)
                pt_auc = float(np.mean([_weighted_auroc(y_sub, score_mat[si], ones_w) for si in range(ns)]))
                pt_ap_pos = float(np.mean([_weighted_auprc(y_sub, score_mat[si], ones_w) for si in range(ns)]))
                pt_ap_neg = float(np.mean([_weighted_auprc(1 - y_sub, -score_mat[si], ones_w) for si in range(ns)]))

                # Seed weights paired within model family (ESM-MSR & Tobit add. share seeds)
                sw = (
                    seed_weights_for_family(name, ns, B, base_seed=seed + pcfg['seed_off'])
                    if ns > 1
                    else np.ones((B, 1), dtype=float)
                )

                # Precompute per-seed replicate AUROCs under scaffold multiplicity weights
                reps = np.full(B, np.nan, dtype=float)
                for b in range(B):
                    w_b = cnt_d[b, scaf_code].astype(float)
                    # Check both classes have positive weight
                    pos_w = float(w_b[y_sub == 1].sum())
                    neg_w = float(w_b[y_sub == 0].sum())
                    if pos_w <= 0.0 or neg_w <= 0.0:
                        continue
                    acc = 0.0
                    wtot = 0.0
                    for si in range(ns):
                        ws = float(sw[b, si])
                        if ws <= 0.0:
                            continue
                        val = _weighted_auroc(y_sub, score_mat[si], w_b)
                        if np.isfinite(val):
                            acc += ws * val
                            wtot += ws
                    if wtot > 0.0:
                        reps[b] = acc / wtot

                lo, hi = ci(reps)
                p_gt50 = float(boot_pvalue(reps - 0.50, alternative='greater'))
                pt_map[name] = pt_auc
                rep_map[name] = reps
                gt_raw.append(p_gt50)
                gt_meta.append((name, pt_auc, float(lo), float(hi), p_gt50))
                summary_rows.append(
                    dict(
                        task_key=task_key,
                        panel=pcfg['panel'],
                        regime=pcfg['regime'],
                        subset=sub_key,
                        column=name,
                        category=spec['cat'],
                        value=pt_auc,
                        lo=float(lo),
                        hi=float(hi),
                        auprc_pos=pt_ap_pos,
                        auprc_neg=pt_ap_neg,
                        base_rate_pos=float(y_sub.mean()),
                        base_rate_neg=float(1.0 - y_sub.mean()),
                        p_gt_chance_uncorrected=p_gt50,
                        n_scaffolds=n_scaf,
                        n_variants=int(len(sub_idx)),
                        n_pos=int(y_sub.sum()),
                        n_neg=int((1 - y_sub).sum()),
                        n_seeds=ns,
                        n_valid_boot=int(np.isfinite(reps).sum()),
                        B=B,
                    )
                )

            p_gt_holm = holm(np.asarray(gt_raw, dtype=float))
            for (name, pt, lo, hi, p1), ph in zip(gt_meta, p_gt_holm):
                pval_rows.append(
                    dict(
                        task_key=task_key,
                        panel=pcfg['panel'],
                        subset=sub_key,
                        test_type='gt_chance_0.50',
                        msr_model=name,
                        comparator='CHANCE(0.50)',
                        msr_mean=pt,
                        comparator_mean=0.50,
                        delta=pt - 0.50,
                        delta_lo=lo - 0.50,
                        delta_hi=hi - 0.50,
                        p_one_sided_uncorrected=p1,
                        p_one_sided_holm=float(ph),
                        stars_uncorrected=_p_to_stars(p1),
                        stars_holm=_p_to_stars(float(ph)),
                        n_scaffolds=n_scaf,
                        B=B,
                    )
                )

            all_comps = [s['name'] for s in MODEL_SPECS if s['name'] != 'ESM-MSR']
            p_by_comp: dict[str, float] = {}
            for comp in all_comps:
                diff = rep_map['ESM-MSR'] - rep_map[comp]
                p1 = float(boot_pvalue(diff, alternative='greater'))
                lo_d, hi_d = ci(diff)
                p_by_comp[comp] = p1
                pval_rows.append(
                    dict(
                        task_key=task_key,
                        panel=pcfg['panel'],
                        subset=sub_key,
                        test_type='pairwise_vs_tobit_add' if comp == 'ESM-MSR (Tobit add.)' else 'pairwise_vs_external',
                        msr_model='ESM-MSR',
                        comparator=comp,
                        msr_mean=pt_map['ESM-MSR'],
                        comparator_mean=pt_map[comp],
                        delta=pt_map['ESM-MSR'] - pt_map[comp],
                        delta_lo=float(lo_d),
                        delta_hi=float(hi_d),
                        p_one_sided_uncorrected=p1,
                        p_one_sided_holm=np.nan,
                        stars_uncorrected=_p_to_stars(p1),
                        stars_holm='',
                        n_scaffolds=n_scaf,
                        B=B,
                    )
                )

            p_iut_ext = float(max(p_by_comp[c] for c in external_names))
            p_iut_retr = float(max(p_by_comp[c] for c in RETRAINED_COMPS))
            pval_rows.append(
                dict(
                    task_key=task_key,
                    panel=pcfg['panel'],
                    subset=sub_key,
                    test_type='iut_vs_all_8_external',
                    msr_model='ESM-MSR',
                    comparator='ALL_8_EXTERNAL',
                    msr_mean=pt_map['ESM-MSR'],
                    comparator_mean=max(pt_map[c] for c in external_names),
                    delta=pt_map['ESM-MSR'] - max(pt_map[c] for c in external_names),
                    delta_lo=np.nan,
                    delta_hi=np.nan,
                    p_one_sided_uncorrected=p_iut_ext,
                    p_one_sided_holm=p_iut_ext,
                    stars_uncorrected=_p_to_stars(p_iut_ext),
                    stars_holm=_p_to_stars(p_iut_ext),
                    n_scaffolds=n_scaf,
                    B=B,
                )
            )
            pval_rows.append(
                dict(
                    task_key=task_key,
                    panel=pcfg['panel'],
                    subset=sub_key,
                    test_type='iut_vs_3_retrained',
                    msr_model='ESM-MSR',
                    comparator='ALL_3_RETRAINED',
                    msr_mean=pt_map['ESM-MSR'],
                    comparator_mean=max(pt_map[c] for c in RETRAINED_COMPS),
                    delta=pt_map['ESM-MSR'] - max(pt_map[c] for c in RETRAINED_COMPS),
                    delta_lo=np.nan,
                    delta_hi=np.nan,
                    p_one_sided_uncorrected=p_iut_retr,
                    p_one_sided_holm=p_iut_retr,
                    stars_uncorrected=_p_to_stars(p_iut_retr),
                    stars_holm=_p_to_stars(p_iut_retr),
                    n_scaffolds=n_scaf,
                    B=B,
                )
            )
            stats_lookup[task_key] = dict(
                p_vs_tobit_add=p_by_comp['ESM-MSR (Tobit add.)'],
                p_iut_retr=p_iut_retr,
                p_iut_ext=p_iut_ext,
            )

    return pd.DataFrame(summary_rows), pd.DataFrame(pval_rows), stats_lookup


def build_figure(
    meta: dict[str, float],
    summary_df: pd.DataFrame,
    stats_lookup: dict[str, dict[str, float]],
    *,
    B: int,
    out_stem: Path,
) -> None:
    """Render clean 2-panel pooled pure epistasis-sign AUROC SI figure."""
    cols = [
        dict(name=s['name'], label=s['tick'], cat=s['cat'], color=_color_for(s), draw=True)
        for s in MODEL_SPECS
    ]

    fig = plt.figure(figsize=(15.4, 8.4), facecolor='white')
    ax_a = fig.add_axes([0.085, 0.545, 0.895, 0.375])
    ax_b = fig.add_axes([0.085, 0.110, 0.895, 0.375])

    panel_specs = [
        dict(
            ax=ax_a,
            letter='a',
            panel='a',
            regime='stab',
            headers=True,
            show_xticks=False,
            ylabel=(
                f'Stabilizing doubles (n = {meta["n_stab"]:,}, {meta["n_scaf_stab"]} scafs)\n'
                'Pooled epistasis-sign AUROC'
            ),
            ylim=(0.25, 1.15),
            yticks=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            yticklabels=['0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9', '1.0'],
            leg_labels=[
                f'Residual r > 0 vs. r ≤ 0 ({meta["n_stab_rpos"]} vs. {meta["n_stab_rneg"]})',
                f'Raw δΔΔG > 0 vs. δΔΔG ≤ 0 ({meta["n_stab_dpos"]} vs. {meta["n_stab_dneg"]})',
                'Chance / latent additive (0.50)',
            ],
        ),
        dict(
            ax=ax_b,
            letter='b',
            panel='b',
            regime='dest',
            headers=False,
            show_xticks=True,
            ylabel=(
                f'Destabilizing doubles (n = {meta["n_dest"]:,}, {meta["n_scaf_dest"]} scafs)\n'
                'Pooled epistasis-sign AUROC'
            ),
            ylim=(0.40, 1.00),
            yticks=[0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            yticklabels=['0.4', '0.5', '0.6', '0.7', '0.8', '0.9', '1.0'],
            leg_labels=[
                f'Residual r > 0 vs. r ≤ 0 ({meta["n_dest_rpos"]:,} vs. {meta["n_dest_rneg"]:,})',
                f'Raw δΔΔG > 0 vs. δΔΔG ≤ 0 ({meta["n_dest_dpos"]:,} vs. {meta["n_dest_dneg"]:,})',
                'Chance / latent additive (0.50)',
            ],
        ),
    ]

    for ps in panel_specs:
        ax = ps['ax']
        df_p = summary_df[summary_df['panel'] == ps['panel']].copy()
        xs, _ = style.bar_panel(
            ax,
            cols,
            df_p,
            ('residual', 'raw'),
            ('Residual r > 0', 'Raw δΔΔG > 0'),
            ps['ylabel'],
            ps['ylim'],
            overall_df=None,
            headers=ps['headers'],
            annotate=False,
            zero_line=False,
            tick_fs=9.4,
            cats=CAT_HEADERS,
        )
        ax.axhline(0.50, color='#444444', ls='--', lw=1.1, zorder=2)

        ax.set_yticks(ps['yticks'])
        ax.set_yticklabels(ps['yticklabels'], fontsize=9.8)
        ax.yaxis.label.set_fontsize(10.3)
        ax.set_xticks(xs)
        if ps['show_xticks']:
            ax.set_xticklabels([c['label'] for c in cols], rotation=0, ha='center', fontsize=9.4)
            for lbl, spec in zip(ax.get_xticklabels(), MODEL_SPECS):
                if spec['name'] == 'ESM-MSR':
                    lbl.set_fontweight('bold')
                elif spec['kind'] == 'tobit_add':
                    lbl.set_color('#444444')
        else:
            ax.set_xticklabels(['' for _ in cols])
            ax.tick_params(axis='x', length=3)

        if ps['headers']:
            for txt in ax.texts:
                if txt.get_text() in CAT_HEADERS.values():
                    txt.set_fontsize(10.6)

        if ax.get_legend() is not None:
            leg = ax.get_legend()
            chance_h = Line2D([0], [0], color='#444444', ls='--', lw=1.15)
            ax.legend(
                handles=list(leg.legend_handles) + [chance_h],
                labels=ps['leg_labels'],
                ncol=3,
                loc='upper left',
                fontsize=8.6,
                framealpha=0.94,
                borderpad=0.28,
                columnspacing=0.80,
                handlelength=1.35,
                handletextpad=0.40,
            )

        sr = stats_lookup[f"{ps['regime']}_residual"]
        sd = stats_lookup[f"{ps['regime']}_raw"]
        box = '\n'.join([
            (
                rf'$r > 0$: vs. Tobit add. $p{_fmt_p(sr["p_vs_tobit_add"], B)}$, '
                rf'retrained $p_{{\mathrm{{IUT}}}}{_fmt_p(sr["p_iut_retr"], B)}$, '
                rf'all 8 $p_{{\mathrm{{IUT}}}}{_fmt_p(sr["p_iut_ext"], B)}$'
            ),
            (
                rf'$\delta\Delta\Delta G > 0$: vs. Tobit add. $p{_fmt_p(sd["p_vs_tobit_add"], B)}$, '
                rf'retrained $p_{{\mathrm{{IUT}}}}{_fmt_p(sd["p_iut_retr"], B)}$, '
                rf'all 8 $p_{{\mathrm{{IUT}}}}{_fmt_p(sd["p_iut_ext"], B)}$'
            ),
        ])
        ax.text(
            0.993, 0.96, box,
            transform=ax.transAxes, ha='right', va='top', fontsize=8.1, color='#222222',
            bbox=dict(boxstyle='round,pad=0.28', fc='white', ec='#dddddd', alpha=0.93),
            zorder=10,
        )

        ax.text(
            -0.078, 1.02, ps['letter'],
            transform=ax.transAxes, ha='left', va='bottom',
            fontsize=14.0, fontweight='bold', color='#111111',
        )

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix('.png'), dpi=300, facecolor='white')
    fig.savefig(out_stem.with_suffix('.pdf'), facecolor='white')
    plt.close(fig)


def write_annotation(
    meta: dict[str, float],
    summary_df: pd.DataFrame,
    stats_lookup: dict[str, dict[str, float]],
    *,
    B: int,
    out_path: Path,
) -> None:
    def _v(tkey: str, col: str) -> str:
        r = summary_df[(summary_df['task_key'] == tkey) & (summary_df['column'] == col)].iloc[0]
        return f"{r['value']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]"

    lines = [
        'Figure: Pooled Epistasis-Sign Classification (AUROC) on Stabilizing vs. Destabilizing MegaScale Test Doubles',
        '',
        'Task & motivation:',
        '  Evaluates pure epistasis-label classification (positive vs. non-positive epistasis) separately on '
        f'stabilizing double mutants (ΔΔG_double > 0; n = {meta["n_stab"]:,} pooled across {meta["n_scaf_stab"]} '
        f'stabilizing-bearing scaffolds) and destabilizing double mutants (ΔΔG_double <= 0; n = {meta["n_dest"]:,} '
        f'pooled across all {meta["n_scaf_dest"]} scaffolds). Pooling avoids dropping the 3 stabilizing-bearing '
        'scaffolds that have zero negative-epistasis stabilizing doubles, while joint [scaffold x seed] cluster '
        'bootstrapping preserves honest scaffold-level uncertainty. Every model is scored by its predicted epistasis: '
        'saturation-subtracted residual r_hat for r > 0 vs. r <= 0 (left hatched bars) and raw predicted epistasis '
        'dddG_hat = pred_AB - (pred_A + pred_B) for δΔΔG > 0 vs. δΔΔG <= 0 (right solid bars). Any strictly additive '
        'latent predictor has dddG_hat = 0 (chance AUROC = 0.50, dashed line); ESM-MSR (Tobit add.) adds an explicit '
        'floor-aware additive control (observed-scale Tobit compression of WT-additive singles).',
        '',
        f'Panel a — Stabilizing double mutants (n = {meta["n_stab"]:,}, {meta["n_scaf_stab"]} scaffolds):',
        f'  Raw δΔΔG > 0 vs. δΔΔG <= 0 ({meta["n_stab_dpos"]} vs. {meta["n_stab_dneg"]}, base rate '
        f'{meta["n_stab_dpos"] / meta["n_stab"]:.3f}; dG_wt confound AUROC = {meta["auroc_dgwt_stab_d"]:.3f}): '
        f'ESM-MSR achieves {_v("stab_raw", "ESM-MSR")}, strongly outperforming ESM-MSR (Tobit add.) '
        f'({_v("stab_raw", "ESM-MSR (Tobit add.)")}, p = {stats_lookup["stab_raw"]["p_vs_tobit_add"]:.4f}) and '
        f'all three other MegaScale-retrained baselines (SPURS {_v("stab_raw", "SPURS")}, '
        f'Mutate Everything {_v("stab_raw", "Mutate Everything")}, ThermoMPNN {_v("stab_raw", "ThermoMPNN")}; '
        f'retrained p_IUT = {stats_lookup["stab_raw"]["p_iut_retr"]:.4f}), while zero-shot ProSST '
        f'({_v("stab_raw", "ProSST")}) and ESM3-small-open ({_v("stab_raw", "ESM3-small-open")}) also retain '
        'stabilizing epistasis signal.',
        f'  Residual r > 0 vs. r <= 0 ({meta["n_stab_rpos"]} vs. {meta["n_stab_rneg"]}, base rate '
        f'{meta["n_stab_rpos"] / meta["n_stab"]:.3f}): ESM-MSR achieves {_v("stab_residual", "ESM-MSR")} and '
        f'ESM3-small-open achieves {_v("stab_residual", "ESM3-small-open")}. Caution: pooling r > 0 across the '
        f'7 stabilizing scaffolds introduces a between-scaffold dG_wt offset (dG_wt alone AUROC = '
        f'{meta["auroc_dgwt_stab_r"]:.3f}), which lifts even ESM-MSR (Tobit add.) to '
        f'{_v("stab_residual", "ESM-MSR (Tobit add.)")}.',
        '',
        f'Panel b — Destabilizing double mutants (n = {meta["n_dest"]:,}, {meta["n_scaf_dest"]} scaffolds):',
        f'  Residual r > 0 vs. r <= 0 ({meta["n_dest_rpos"]:,} vs. {meta["n_dest_rneg"]:,}, base rate '
        f'{meta["n_dest_rpos"] / meta["n_dest"]:.3f}): ESM-MSR leads all 9 models at {_v("dest_residual", "ESM-MSR")} '
        f'vs. ESM-MSR (Tobit add.) {_v("dest_residual", "ESM-MSR (Tobit add.)")} '
        f'(p = {stats_lookup["dest_residual"]["p_vs_tobit_add"]:.4f}) and all 8 external models '
        f'(p_IUT = {stats_lookup["dest_residual"]["p_iut_ext"]:.4f}).',
        f'  Raw δΔΔG > 0 vs. δΔΔG <= 0 ({meta["n_dest_dpos"]:,} vs. {meta["n_dest_dneg"]:,}, base rate '
        f'{meta["n_dest_dpos"] / meta["n_dest"]:.3f}): ESM-MSR leads all 9 models at {_v("dest_raw", "ESM-MSR")} '
        f'vs. ESM-MSR (Tobit add.) {_v("dest_raw", "ESM-MSR (Tobit add.)")} '
        f'(p = {stats_lookup["dest_raw"]["p_vs_tobit_add"]:.4f}) and all 8 external models '
        f'(p_IUT = {stats_lookup["dest_raw"]["p_iut_ext"]:.4f}).',
        '',
        'Statistical methodology:',
        f'  Error bars show 95% percentile CIs from B = {B:,} joint [scaffold x seed] cluster bootstrap replicates '
        '(seeds 1-3 averaged; ESM-MSR and ESM-MSR (Tobit add.) share paired training-seed draws). '
        'Upper-right readouts report paired one-sided bootstrap p-values for ESM-MSR > ESM-MSR (Tobit add.), '
        'retrained p_IUT across {Mutate Everything, ThermoMPNN, SPURS}, and full p_IUT across all 8 external models. '
        'Positive-class and minority-class AUPRC values are stored in the companion source-data CSV. '
        'ESM3-small-open uses independent-masked true zero-shot (per_res_plddt = 1.0, calibration bypassed). '
        'Rosetta predictions are scaled by 1 / 2.94.',
    ]
    atomic_write_text(out_path, '\n'.join(lines) + '\n')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--B', type=int, default=1000, help='Bootstrap replicates (default: 1000)')
    ap.add_argument('--fast', action='store_true', help='Draft mode: B = 100')
    ap.add_argument('--seed', type=int, default=414, help='Bootstrap RNG seed')
    args = ap.parse_args()
    B = 100 if args.fast else int(args.B)

    libs, stab, rpos, dpos, c, preds, meta = load_epistasis_predictions()
    summary_df, pval_df, stats_lookup = cluster_bootstrap_pooled(libs, stab, rpos, dpos, preds, B=B, seed=args.seed)

    supp_dir = results_dir() / '00_supplementary_figs'
    fig_stem = supp_dir / '_epi_sign_stab_destab'
    build_figure(meta, summary_df, stats_lookup, B=B, out_stem=fig_stem)

    write_annotation(
        meta, summary_df, stats_lookup, B=B,
        out_path=supp_dir / 'annotations' / '_epi_sign_stab_destab.txt',
    )
    atomic_to_csv(summary_df, supp_dir / 'source_data' / '_epi_sign_stab_destab_summary.csv')
    atomic_to_csv(pval_df, supp_dir / 'pvalues' / '_epi_sign_stab_destab_pvalues.csv')

    print(f'Wrote {fig_stem}.{{png,pdf}} (B={B})')
    for tkey in ('stab_residual', 'stab_raw', 'dest_residual', 'dest_raw'):
        sub = summary_df[summary_df['task_key'] == tkey].sort_values('value', ascending=False)
        top4 = ', '.join(f"{r['column']}={r['value']:.3f} [{r['lo']:.2f},{r['hi']:.2f}]" for _, r in sub.head(4).iterrows())
        st = stats_lookup[tkey]
        print(
            f"  {tkey:14s}: {top4} | "
            f"p_tobit={st['p_vs_tobit_add']:.4f}, p_retr={st['p_iut_retr']:.4f}, p_all8={st['p_iut_ext']:.4f}"
        )


if __name__ == '__main__':
    main()
