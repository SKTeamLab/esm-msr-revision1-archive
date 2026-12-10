#!/usr/bin/env python3
"""Build Supplementary Figure: Stabilizing double-mutant & epistasis-sign classification
on MegaScale test (`tsuboyama_capped_test`, n = 12,455 doubles across 13 test scaffolds).

Addresses the sample-size and collider-bias limitation of further splitting the
saturation-subtracted epistasis ranking (`_epi_pos_neg`) into stabilizing vs. destabilizing
double mutants (only 274 / 12,455 = 2.2% are stabilizing, 6 / 13 scaffolds have zero
stabilizing doubles, and only 56 doubles across 4 scaffolds fall in stabilizing & r < 0).

Three aligned panels (Figure 1b / `_epi_pos_neg` visual grammar):
  a) Stabilizing double-mutant AUROC (mean over the 7 stabilizing-bearing scaffolds,
     n = 8,394): all stabilizing doubles (ΔΔG > 0, n = 274; left hatched) vs. epistatically
     rescued stabilizing doubles (ΔΔG > 0 among additively destabilizing pairs
     ΔΔG_add <= 0, n = 194; right solid), across all 9 canonical models plus two
     ESM-MSR additive controls (dual-view singles additive and WT-view singles additive).
  b) Stabilizing double-mutant AUPRC on the same 7 scaffolds and 11 models, with
     horizontal dashed base-rate reference lines (mean per-scaffold prevalence:
     0.082 all stabilizing, 0.058 rescued).
  c) Saturation-subtracted epistasis sign classification AUROC across the 9 canonical
     models: all doubles (r > 0 vs. r < 0, n = 12,455 across all 13 scaffolds; left hatched)
     vs. confident epistasis (r > +0.6 vs. r < -0.6 kcal/mol, n = 3,351 across 12 scaffolds;
     right solid), with dashed chance / additive baseline at 0.50.

Exports (clean SI figure: zero embedded titles/captions, companion annotation text):
  - analysis/results/00_supplementary_figs/_stab_double_classification.{png,pdf}
  - analysis/results/00_supplementary_figs/annotations/_stab_double_classification.txt
  - analysis/results/00_supplementary_figs/source_data/_stab_double_classification_summary.csv
  - analysis/results/00_supplementary_figs/source_data/_stab_double_classification_pooled.csv
  - analysis/results/00_supplementary_figs/pvalues/_stab_double_classification_pvalues.csv

Usage:
    PYTHONPATH=src:analysis:. python analysis/scripts/build_stab_double_classification_figure.py --fast   # B = 100 draft
    PYTHONPATH=src:analysis:. python analysis/scripts/build_stab_double_classification_figure.py --B 1000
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
from msr_analysis.stats import boot_domain_seeds, boot_pvalue, holm, make_domain_seed_draws
from msr_analysis.tobit import TOBIT
from pipelines import p06_epistasis_hierarchy as p06


# Canonical 9-model roster (exact Figure 1b / _epi_pos_neg order)
CANONICAL_SPECS: list[dict] = [
    dict(name='ProSST',            tick='ProSST',             cat='zeroshot',   mode='double', double='prosst:comb',    single='prosst'),
    dict(name='ProteinMPNN',       tick='Protein-\nMPNN',     cat='zeroshot',   mode='double', double='pmpnn',          single='pmpnn+'),
    dict(name='ESM3-small-open',   tick='ESM3-\nsmall-open',  cat='zeroshot',   mode='double', double='msrrel@0:comb',  single='msrrel@0:wt'),
    dict(name='ESM-MSR',           tick='ESM-MSR',            cat='transfer',   mode='double', double='msrp0:comb',     single='msrp0:wt', tobit_pooled=True),
    dict(name='Mutate Everything', tick='Mutate\nEverything', cat='transfer',   mode='double', double='me2',            single='me1'),
    dict(name='ThermoMPNN',        tick='Thermo-\nMPNN',      cat='transfer',   mode='double', double='tmpnnd',         single='tmpnn'),
    dict(name='SPURS',             tick='SPURS',              cat='transfer',   mode='double', double='spursm',         single='spurs'),
    dict(name='GeoDDG-3D',         tick='GeoDDG-\n3D',        cat='supervised', mode='double', double='geoddg',         single='geoddg+'),
    dict(name='Rosetta',           tick='Rosetta',            cat='supervised', mode='double', double='rosetta',        single='rosetta+'),
]

# Panels a & b insert the two ESM-MSR additive controls directly after ESM-MSR
STAB_MODEL_SPECS: list[dict] = (
    CANONICAL_SPECS[:4]
    + [
        dict(
            name='ESM-MSR (dual-view singles)',
            tick='ESM-MSR\n(dual-view\nsingles)',
            cat='transfer',
            mode='sng_add',
            double=None,
            single='msrp0:comb',
            color_override='#525252',
            tobit_pooled=True,
        ),
        dict(
            name='ESM-MSR (WT additive)',
            tick='ESM-MSR\n(WT\nadditive)',
            cat='transfer',
            mode='sng_add',
            double=None,
            single='msrp0:wt',
            color_override='#969696',
            tobit_pooled=True,
        ),
    ]
    + CANONICAL_SPECS[4:]
)

CAT_HEADERS = {
    'zeroshot': 'Zero-shot',
    'transfer': 'Retrained on Homology-Restricted MegaScale',
    'supervised': 'Supervised,\nnot MegaScale',
}

CONF_R_THRESH = 0.6  # kcal/mol, matching esm_msr.epi_metrics.FLIP_DELTA / class3


def _color_for(spec: dict) -> str:
    if spec.get('color_override'):
        return str(spec['color_override'])
    name = spec['name']
    lookup = 'MutateEverything' if name == 'Mutate Everything' else name
    c = M.column(lookup, 'all')
    if c is not None and 'color' in c:
        return str(c['color'])
    return '#666666'


def _safe_auc(y_bin: np.ndarray, score: np.ndarray) -> float:
    ok = np.isfinite(y_bin) & np.isfinite(score)
    if int(ok.sum()) < 2 or len(np.unique(y_bin[ok])) < 2:
        return float('nan')
    return float(roc_auc_score(y_bin[ok], score[ok]))


def _safe_ap(y_bin: np.ndarray, score: np.ndarray) -> float:
    ok = np.isfinite(y_bin) & np.isfinite(score)
    if int(ok.sum()) < 2 or len(np.unique(y_bin[ok])) < 2:
        return float('nan')
    return float(average_precision_score(y_bin[ok], score[ok]))


def _fmt_p(p: float, B: int) -> str:
    if not np.isfinite(p):
        return '=n/a'
    floor = 1.0 / (B + 1.0)
    if p <= floor * 1.05:
        if B >= 10_000:
            return r'<10^{-4}'
        if B >= 1_000:
            return r'<10^{-3}'
        return f'<{floor:.2f}'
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


def compute_classification_tables() -> tuple[
    list[str],
    list[str],
    list[str],
    dict[str, float],
    dict[str, dict[str, pd.DataFrame]],
    pd.DataFrame,
]:
    """Compute per-scaffold, per-seed AUROC/AUPRC matrices plus pooled 13-scaffold
    (Tobit-linked observed scale for ESM-MSR) classification diagnostics.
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

    # Reconstruct exact aligned frame indices & scaffold names matching E.Table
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
    s1_b_arr = np.asarray(s1_b, int)
    s2_b_arr = np.asarray(s2_b, int)
    dbl_f = idx_use[dbl_b_arr]
    s1_f = idx_use[s1_b_arr]
    s2_f = idx_use[s2_b_arr]
    libs = np.asarray(lib_names, dtype=str)

    # Hard alignment assertions against E.Table
    assert len(lib_ids) == ref_tb.n and np.array_equal(np.asarray(lib_ids, int), ref_tb.lib)
    assert np.allclose(ref_tb.y, gt[dbl_b_arr], equal_nan=True)
    assert np.allclose(ref_tb.P['epi'], fr.preds['msrp0:comb'][0][dbl_f], equal_nan=True)
    assert np.allclose(
        ref_tb.PA['add'] + ref_tb.PB['add'],
        fr.preds['msrp0:wt'][0][s1_f] + fr.preds['msrp0:wt'][0][s2_f],
        equal_nan=True,
    )

    y = ref_tb.y
    y_add = ref_tb.yA + ref_tb.yB
    c = ref_tb.c
    link_fn = tobit_link(**TOBIT)

    stab = (y > 0.0).astype(int)
    add_neg = y_add <= 0.0
    rpos = (rm_ref > 0.0).astype(int)
    r_conf_mask = np.isfinite(rm_ref) & (np.abs(rm_ref) > CONF_R_THRESH)
    r_conf_pos = (rm_ref > CONF_R_THRESH).astype(int)

    scaffolds_13 = sorted(np.unique(libs).tolist())
    scaffolds_stab = [s for s in scaffolds_13 if int(stab[libs == s].sum()) >= 5]
    scaffolds_conf = [
        s for s in scaffolds_13
        if int((r_conf_mask & (rm_ref > CONF_R_THRESH) & (libs == s)).sum()) >= 1
        and int((r_conf_mask & (rm_ref < -CONF_R_THRESH) & (libs == s)).sum()) >= 1
    ]

    # Exact dataset metadata and random-chance base rates
    m_s7 = np.isin(libs, scaffolds_stab)
    meta = dict(
        n_total_13=int(len(y)),
        n_total_7=int(m_s7.sum()),
        n_stab=int(stab.sum()),
        n_add_neg_13=int(add_neg.sum()),
        n_add_neg_7=int((m_s7 & add_neg).sum()),
        n_rescued=int((add_neg & (y > 0.0)).sum()),
        n_rpos=int((rm_ref > 0.0).sum()),
        n_rneg=int((rm_ref < 0.0).sum()),
        n_rconf_total=int(r_conf_mask.sum()),
        n_rconf_pos=int((rm_ref > CONF_R_THRESH).sum()),
        n_rconf_neg=int((rm_ref < -CONF_R_THRESH).sum()),
        n_scaffolds_13=len(scaffolds_13),
        n_scaffolds_stab=len(scaffolds_stab),
        n_scaffolds_conf=len(scaffolds_conf),
        base_rate_stab_7=float(np.mean([stab[libs == s].mean() for s in scaffolds_stab])),
        base_rate_resc_7=float(np.mean([stab[add_neg & (libs == s)].mean() for s in scaffolds_stab])),
        base_rate_stab_13=float(stab.mean()),
        base_rate_resc_13=float(stab[add_neg].mean()),
    )

    metric_tables: dict[str, dict[str, pd.DataFrame]] = {
        'auroc_stab_all': {},
        'auroc_stab_resc': {},
        'auprc_stab_all': {},
        'auprc_stab_resc': {},
        'auroc_epi_all': {},
        'auroc_epi_conf': {},
    }
    pooled_rows: list[dict] = []

    for spec in STAB_MODEL_SPECS:
        name = spec['name']
        p_sng = fr.preds[spec['single']]
        is_double = spec['mode'] == 'double'
        p_dbl = fr.preds[spec['double']] if is_double else None
        n_seeds = int(p_dbl.shape[0]) if is_double else int(p_sng.shape[0])
        cols_s = [f's{si + 1}' for si in range(n_seeds)]

        m_auc_all = np.full((len(scaffolds_stab), n_seeds), np.nan)
        m_auc_resc = np.full((len(scaffolds_stab), n_seeds), np.nan)
        m_ap_all = np.full((len(scaffolds_stab), n_seeds), np.nan)
        m_ap_resc = np.full((len(scaffolds_stab), n_seeds), np.nan)
        m_epi_all = np.full((len(scaffolds_13), n_seeds), np.nan)
        m_epi_conf = np.full((len(scaffolds_conf), n_seeds), np.nan)

        pool_auc_stab, pool_ap_stab = [], []
        pool_auc_resc, pool_ap_resc = [], []
        pool_p100, pool_p274 = [], []
        pool_auc_epi_all, pool_auc_epi_conf = [], []

        for si in range(n_seeds):
            if is_double:
                pred_raw = p_dbl[si][dbl_f].astype(float)
                tb = p06._make_epi_table_fast(
                    epi_sp,
                    p_sng[min(si, p_sng.shape[0] - 1)],
                    p_dbl[si],
                    heads=('epi', 'add'),
                )
                _, rp = E.beyond_global(tb, 'epi')
            else:
                pred_raw = (p_sng[si][s1_f] + p_sng[si][s2_f]).astype(float)
                rp = None

            # Within-scaffold rankings are invariant to the monotone Tobit link;
            # use Tobit-linked observed scale for cross-protein pooled metrics on ESM-MSR.
            pred_pool = (link_fn(c + pred_raw) - c) if spec.get('tobit_pooled') else pred_raw

            for li, scaf in enumerate(scaffolds_stab):
                ms = libs == scaf
                m_auc_all[li, si] = _safe_auc(stab[ms], pred_raw[ms])
                m_ap_all[li, si] = _safe_ap(stab[ms], pred_raw[ms])
                mr = ms & add_neg
                m_auc_resc[li, si] = _safe_auc(stab[mr], pred_raw[mr])
                m_ap_resc[li, si] = _safe_ap(stab[mr], pred_raw[mr])

            pool_auc_stab.append(_safe_auc(stab, pred_pool))
            pool_ap_stab.append(_safe_ap(stab, pred_pool))
            pool_auc_resc.append(_safe_auc(stab[add_neg], pred_pool[add_neg]))
            pool_ap_resc.append(_safe_ap(stab[add_neg], pred_pool[add_neg]))
            order = np.argsort(-np.where(np.isfinite(pred_pool), pred_pool, -1e9))
            pool_p100.append(float(stab[order[:100]].mean()))
            pool_p274.append(float(stab[order[:int(stab.sum())]].mean()))

            if rp is not None:
                for li, scaf in enumerate(scaffolds_13):
                    ms = libs == scaf
                    m_epi_all[li, si] = _safe_auc(rpos[ms], rp[ms])
                for li, scaf in enumerate(scaffolds_conf):
                    mc = (libs == scaf) & r_conf_mask
                    m_epi_conf[li, si] = _safe_auc(r_conf_pos[mc], rp[mc])
                pool_auc_epi_all.append(_safe_auc(rpos, rp))
                pool_auc_epi_conf.append(_safe_auc(r_conf_pos[r_conf_mask], rp[r_conf_mask]))

        metric_tables['auroc_stab_all'][name] = pd.DataFrame(m_auc_all, index=scaffolds_stab, columns=cols_s)
        metric_tables['auroc_stab_resc'][name] = pd.DataFrame(m_auc_resc, index=scaffolds_stab, columns=cols_s)
        metric_tables['auprc_stab_all'][name] = pd.DataFrame(m_ap_all, index=scaffolds_stab, columns=cols_s)
        metric_tables['auprc_stab_resc'][name] = pd.DataFrame(m_ap_resc, index=scaffolds_stab, columns=cols_s)
        if is_double:
            metric_tables['auroc_epi_all'][name] = pd.DataFrame(m_epi_all, index=scaffolds_13, columns=cols_s)
            metric_tables['auroc_epi_conf'][name] = pd.DataFrame(m_epi_conf, index=scaffolds_conf, columns=cols_s)

        pooled_rows.append(
            dict(
                model=name,
                category=spec['cat'],
                pooled_scale='tobit_observed' if spec.get('tobit_pooled') else 'native',
                n_seeds=n_seeds,
                pooled_auroc_stab=float(np.nanmean(pool_auc_stab)),
                pooled_auprc_stab=float(np.nanmean(pool_ap_stab)),
                pooled_prec_at_100=float(np.nanmean(pool_p100)),
                pooled_prec_at_274=float(np.nanmean(pool_p274)),
                pooled_auroc_resc=float(np.nanmean(pool_auc_resc)),
                pooled_auprc_resc=float(np.nanmean(pool_ap_resc)),
                pooled_auroc_epi_sign=float(np.nanmean(pool_auc_epi_all)) if pool_auc_epi_all else np.nan,
                pooled_auroc_epi_conf=float(np.nanmean(pool_auc_epi_conf)) if pool_auc_epi_conf else np.nan,
            )
        )

    return scaffolds_13, scaffolds_stab, scaffolds_conf, meta, metric_tables, pd.DataFrame(pooled_rows)


def bootstrap_classification(
    scaffolds_13: list[str],
    scaffolds_stab: list[str],
    scaffolds_conf: list[str],
    meta: dict[str, float],
    metric_tables: dict[str, dict[str, pd.DataFrame]],
    *,
    B: int = 100,
    seed: int = 412,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, float]]]:
    """Run B joint [scaffold x seed] bootstrap replicates for all 6 metric-subsets."""
    cnt_7, _ = make_domain_seed_draws(len(scaffolds_stab), B=B, seed=seed, seed_counts=(3,))
    cnt_13, _ = make_domain_seed_draws(len(scaffolds_13), B=B, seed=seed + 1, seed_counts=(3,))
    cnt_12, _ = make_domain_seed_draws(len(scaffolds_conf), B=B, seed=seed + 2, seed_counts=(3,))

    task_configs = [
        dict(key='auroc_stab_all',  panel='a', subset='stab_all',  specs=STAB_MODEL_SPECS, scafs=scaffolds_stab, cnt=cnt_7,  chance=0.50,                     n_var=meta['n_stab']),
        dict(key='auroc_stab_resc', panel='a', subset='stab_resc', specs=STAB_MODEL_SPECS, scafs=scaffolds_stab, cnt=cnt_7,  chance=0.50,                     n_var=meta['n_rescued']),
        dict(key='auprc_stab_all',  panel='b', subset='stab_all',  specs=STAB_MODEL_SPECS, scafs=scaffolds_stab, cnt=cnt_7,  chance=meta['base_rate_stab_7'], n_var=meta['n_stab']),
        dict(key='auprc_stab_resc', panel='b', subset='stab_resc', specs=STAB_MODEL_SPECS, scafs=scaffolds_stab, cnt=cnt_7,  chance=meta['base_rate_resc_7'], n_var=meta['n_rescued']),
        dict(key='auroc_epi_all',   panel='c', subset='epi_all',   specs=CANONICAL_SPECS,  scafs=scaffolds_13,   cnt=cnt_13, chance=0.50,                     n_var=meta['n_total_13']),
        dict(key='auroc_epi_conf',  panel='c', subset='epi_conf',  specs=CANONICAL_SPECS,  scafs=scaffolds_conf, cnt=cnt_12, chance=0.50,                     n_var=meta['n_rconf_total']),
    ]

    external_names = [s['name'] for s in CANONICAL_SPECS if s['name'] != 'ESM-MSR']

    summary_rows: list[dict] = []
    pval_rows: list[dict] = []
    stats_lookup: dict[str, dict[str, float]] = {}

    for cfg in task_configs:
        tkey = cfg['key']
        scafs = cfg['scafs']
        cnt = cfg['cnt']
        chance = float(cfg['chance'])

        rep_map: dict[str, np.ndarray] = {}
        pt_map: dict[str, float] = {}
        gt_raw: list[float] = []
        gt_meta: list[tuple[str, float, float, float, float]] = []

        for spec in cfg['specs']:
            name = spec['name']
            arr = metric_tables[tkey][name].reindex(scafs).to_numpy(float)
            pt, reps = boot_domain_seeds(arr, B=B, seed=seed, counts=cnt, family=name)
            lo, hi = ci(reps)
            p_gt = float(boot_pvalue(reps - chance, alternative='greater'))
            pt_map[name] = float(pt)
            rep_map[name] = reps
            gt_raw.append(p_gt)
            gt_meta.append((name, float(pt), float(lo), float(hi), p_gt))
            summary_rows.append(
                dict(
                    metric_key=tkey,
                    panel=cfg['panel'],
                    subset=cfg['subset'],
                    column=name,
                    category=spec['cat'],
                    value=float(pt),
                    lo=float(lo),
                    hi=float(hi),
                    chance_baseline=chance,
                    p_gt_chance_uncorrected=p_gt,
                    n_scaffolds=len(scafs),
                    n_positive_or_total=int(cfg['n_var']),
                    n_seeds=int(arr.shape[1]),
                    B=B,
                )
            )

        p_gt_holm = holm(np.asarray(gt_raw, dtype=float))
        for (name, pt, lo, hi, p1), ph in zip(gt_meta, p_gt_holm):
            pval_rows.append(
                dict(
                    metric_key=tkey,
                    panel=cfg['panel'],
                    subset=cfg['subset'],
                    test_type='gt_chance',
                    msr_model=name,
                    comparator=f'CHANCE({chance:.3f})',
                    msr_mean=pt,
                    comparator_mean=chance,
                    delta_msr_minus_comp=pt - chance,
                    delta_lo=lo - chance,
                    delta_hi=hi - chance,
                    p_one_sided_uncorrected=p1,
                    p_one_sided_holm=float(ph),
                    stars_uncorrected=_p_to_stars(p1),
                    stars_holm=_p_to_stars(float(ph)),
                    n_scaffolds=len(scafs),
                    B=B,
                )
            )

        # Pairwise one-sided tests: ESM-MSR > comparator (for every other model in this panel)
        all_comps = [s['name'] for s in cfg['specs'] if s['name'] != 'ESM-MSR']
        p_raw_all, deltas_all, dlo_all, dhi_all = [], [], [], []
        p_by_comp: dict[str, float] = {}
        for comp in all_comps:
            diff = rep_map['ESM-MSR'] - rep_map[comp]
            p1 = float(boot_pvalue(diff, alternative='greater'))
            lo_d, hi_d = ci(diff)
            p_raw_all.append(p1)
            deltas_all.append(pt_map['ESM-MSR'] - pt_map[comp])
            dlo_all.append(float(lo_d))
            dhi_all.append(float(hi_d))
            p_by_comp[comp] = p1

        # Holm adjustment across external 8 comparators separately from internal additive controls
        ext_p_raw = np.asarray([p_by_comp[c] for c in external_names], dtype=float)
        ext_p_holm = dict(zip(external_names, holm(ext_p_raw)))
        for comp, d_pt, lo_d, hi_d, p1 in zip(all_comps, deltas_all, dlo_all, dhi_all, p_raw_all):
            is_ext = comp in ext_p_holm
            ph = float(ext_p_holm[comp]) if is_ext else p1
            pval_rows.append(
                dict(
                    metric_key=tkey,
                    panel=cfg['panel'],
                    subset=cfg['subset'],
                    test_type='pairwise_vs_external' if is_ext else 'pairwise_vs_additive_ctrl',
                    msr_model='ESM-MSR',
                    comparator=comp,
                    msr_mean=pt_map['ESM-MSR'],
                    comparator_mean=pt_map[comp],
                    delta_msr_minus_comp=d_pt,
                    delta_lo=lo_d,
                    delta_hi=hi_d,
                    p_one_sided_uncorrected=p1,
                    p_one_sided_holm=ph,
                    stars_uncorrected=_p_to_stars(p1),
                    stars_holm=_p_to_stars(ph),
                    n_scaffolds=len(scafs),
                    B=B,
                )
            )

        p_iut_ext = float(np.max(ext_p_raw))
        best_ext_val = max(pt_map[c] for c in external_names)
        pval_rows.append(
            dict(
                metric_key=tkey,
                panel=cfg['panel'],
                subset=cfg['subset'],
                test_type='iut_beats_all_8_external',
                msr_model='ESM-MSR',
                comparator='ALL_8_EXTERNAL',
                msr_mean=pt_map['ESM-MSR'],
                comparator_mean=best_ext_val,
                delta_msr_minus_comp=pt_map['ESM-MSR'] - best_ext_val,
                delta_lo=np.nan,
                delta_hi=np.nan,
                p_one_sided_uncorrected=p_iut_ext,
                p_one_sided_holm=p_iut_ext,
                stars_uncorrected=_p_to_stars(p_iut_ext),
                stars_holm=_p_to_stars(p_iut_ext),
                n_scaffolds=len(scafs),
                B=B,
            )
        )
        stats_lookup[tkey] = {
            'p_iut_ext': p_iut_ext,
            'p_vs_dual_add': p_by_comp.get('ESM-MSR (dual-view singles)', np.nan),
            'p_vs_wt_add': p_by_comp.get('ESM-MSR (WT additive)', np.nan),
        }

    return pd.DataFrame(summary_rows), pd.DataFrame(pval_rows), stats_lookup


def build_figure(
    meta: dict[str, float],
    summary_df: pd.DataFrame,
    stats_lookup: dict[str, dict[str, float]],
    *,
    B: int,
    out_stem: Path,
) -> None:
    """Render clean 3-panel SI figure (zero embedded titles or caption text)."""
    cols_stab = [
        dict(name=s['name'], label=s['tick'], cat=s['cat'], color=_color_for(s), draw=True)
        for s in STAB_MODEL_SPECS
    ]
    cols_epi = [
        dict(name=s['name'], label=s['tick'], cat=s['cat'], color=_color_for(s), draw=True)
        for s in CANONICAL_SPECS
    ]

    fig = plt.figure(figsize=(15.6, 11.6), facecolor='white')

    # Carefully balanced vertical layout:
    #   Panels a & b share the 11-model x-axis (headers on a, ticks below b)
    #   Panel c sits below with generous clearance from b's 3-line tick labels
    ax_a = fig.add_axes([0.075, 0.688, 0.905, 0.252])
    ax_b = fig.add_axes([0.075, 0.398, 0.905, 0.256])
    ax_c = fig.add_axes([0.075, 0.068, 0.905, 0.232])

    # ---- Panel a: Stabilizing double-mutant AUROC (7 scaffolds) ----
    df_a = summary_df[summary_df['panel'] == 'a'].copy()
    xs_a, _ = style.bar_panel(
        ax_a,
        cols_stab,
        df_a,
        ('stab_all', 'stab_resc'),
        (
            f'All stabilizing, ΔΔG > 0 (n = {int(meta["n_stab"]):,})',
            f'Epistatically rescued, ΔΔG > 0 & ΔΔG_add ≤ 0 (n = {int(meta["n_rescued"]):,})',
        ),
        'Stabilizing double-mutant\nAUROC (mean over 7 scaffolds)',
        (0.45, 1.07),
        overall_df=None,
        headers=True,
        annotate=False,
        zero_line=False,
        tick_fs=9.6,
        cats=CAT_HEADERS,
    )
    ax_a.axhline(0.50, color='#666666', ls='--', lw=1.0, zorder=2)
    ax_a.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax_a.set_yticklabels(['0.5', '0.6', '0.7', '0.8', '0.9', '1.0'], fontsize=9.8)
    ax_a.yaxis.label.set_fontsize(10.6)
    ax_a.set_xticks(xs_a)
    ax_a.set_xticklabels(['' for _ in cols_stab])
    ax_a.tick_params(axis='x', length=3)
    for txt in ax_a.texts:
        if txt.get_text() in CAT_HEADERS.values():
            txt.set_fontsize(10.6)

    # Panel a legend (upper left, including chance reference line)
    if ax_a.get_legend() is not None:
        leg = ax_a.get_legend()
        chance_h = Line2D([0], [0], color='#666666', ls='--', lw=1.1)
        ax_a.legend(
            handles=list(leg.legend_handles) + [chance_h],
            labels=[
                rf'All stabilizing, $\Delta\Delta G > 0$ (n = {int(meta["n_stab"]):,})',
                rf'Epistatically rescued, $\Delta\Delta G > 0$ & $\Delta\Delta G_{{\mathrm{{add}}}} \leq 0$ (n = {int(meta["n_rescued"]):,})',
                'Chance (0.50)',
            ],
            ncol=3,
            loc='upper left',
            fontsize=9.1,
            framealpha=0.94,
            borderpad=0.30,
            columnspacing=0.90,
            handlelength=1.40,
            handletextpad=0.45,
        )

    # Compact upper-right stats readout for Panel a
    sa_all = stats_lookup['auroc_stab_all']
    sa_resc = stats_lookup['auroc_stab_resc']
    box_a = '\n'.join([
        rf'All stab.: vs. dual-sng $p{_fmt_p(sa_all["p_vs_dual_add"], B)}$, $p_{{\mathrm{{IUT}}}}{_fmt_p(sa_all["p_iut_ext"], B)}$',
        rf'Rescued: vs. dual-sng $p{_fmt_p(sa_resc["p_vs_dual_add"], B)}$, $p_{{\mathrm{{IUT}}}}{_fmt_p(sa_resc["p_iut_ext"], B)}$',
    ])
    ax_a.text(
        0.993, 0.96, box_a,
        transform=ax_a.transAxes, ha='right', va='top', fontsize=8.8, color='#222222',
        bbox=dict(boxstyle='round,pad=0.28', fc='white', ec='#dddddd', alpha=0.93),
        zorder=10,
    )

    # ---- Panel b: Stabilizing double-mutant AUPRC (same 7 scaffolds & 11 models) ----
    df_b = summary_df[summary_df['panel'] == 'b'].copy()
    xs_b, _ = style.bar_panel(
        ax_b,
        cols_stab,
        df_b,
        ('stab_all', 'stab_resc'),
        ('All stabilizing', 'Epistatically rescued'),
        'Stabilizing double-mutant\nAUPRC (mean over 7 scaffolds)',
        (0.0, 0.88),
        overall_df=None,
        headers=False,
        annotate=False,
        zero_line=True,
        tick_fs=9.4,
        cats=CAT_HEADERS,
    )
    if ax_b.get_legend() is not None:
        ax_b.get_legend().remove()

    br_all = float(meta['base_rate_stab_7'])
    br_resc = float(meta['base_rate_resc_7'])
    ax_b.axhline(br_all, color='#555555', ls='--', lw=1.05, zorder=2)
    ax_b.axhline(br_resc, color='#888888', ls=':', lw=1.25, zorder=2)
    ax_b.legend(
        handles=[
            Line2D([0], [0], color='#555555', ls='--', lw=1.1),
            Line2D([0], [0], color='#888888', ls=':', lw=1.3),
        ],
        labels=[
            f'Mean base rate: all stabilizing ({br_all:.3f})',
            f'Mean base rate: rescued ({br_resc:.3f})',
        ],
        ncol=2,
        loc='upper left',
        fontsize=9.1,
        framealpha=0.94,
        borderpad=0.30,
        columnspacing=0.95,
        handlelength=1.45,
        handletextpad=0.45,
    )

    ax_b.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax_b.set_yticklabels(['0.0', '0.2', '0.4', '0.6', '0.8'], fontsize=9.8)
    ax_b.yaxis.label.set_fontsize(10.6)
    ax_b.set_xticks(xs_b)
    ax_b.set_xticklabels([c['label'] for c in cols_stab], rotation=0, ha='center', fontsize=9.1)
    for lbl, spec in zip(ax_b.get_xticklabels(), STAB_MODEL_SPECS):
        if spec['name'] == 'ESM-MSR':
            lbl.set_fontweight('bold')
        elif spec['mode'] == 'sng_add':
            lbl.set_color('#444444')

    sb_all = stats_lookup['auprc_stab_all']
    sb_resc = stats_lookup['auprc_stab_resc']
    box_b = '\n'.join([
        rf'All stab.: vs. dual-sng $p{_fmt_p(sb_all["p_vs_dual_add"], B)}$, $p_{{\mathrm{{IUT}}}}{_fmt_p(sb_all["p_iut_ext"], B)}$',
        rf'Rescued: vs. dual-sng $p{_fmt_p(sb_resc["p_vs_dual_add"], B)}$, $p_{{\mathrm{{IUT}}}}{_fmt_p(sb_resc["p_iut_ext"], B)}$',
    ])
    ax_b.text(
        0.993, 0.96, box_b,
        transform=ax_b.transAxes, ha='right', va='top', fontsize=8.8, color='#222222',
        bbox=dict(boxstyle='round,pad=0.28', fc='white', ec='#dddddd', alpha=0.93),
        zorder=10,
    )

    # ---- Panel c: Saturation-subtracted epistasis sign classification AUROC (13 / 12 scaffolds) ----
    df_c = summary_df[summary_df['panel'] == 'c'].copy()
    xs_c, _ = style.bar_panel(
        ax_c,
        cols_epi,
        df_c,
        ('epi_all', 'epi_conf'),
        (
            f'All doubles, r > 0 vs. r < 0 (n = {int(meta["n_total_13"]):,}, 13 scaffolds)',
            f'Confident epistasis, |r| > 0.6 kcal/mol (n = {int(meta["n_rconf_total"]):,}, 12 scaffolds)',
        ),
        'Epistasis sign AUROC\n(mean over scaffolds)',
        (0.45, 1.05),
        overall_df=None,
        headers=False,
        annotate=False,
        zero_line=False,
        tick_fs=9.8,
        cats=CAT_HEADERS,
    )
    ax_c.axhline(0.50, color='#666666', ls='--', lw=1.0, zorder=2)
    ax_c.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax_c.set_yticklabels(['0.5', '0.6', '0.7', '0.8', '0.9', '1.0'], fontsize=9.8)
    ax_c.yaxis.label.set_fontsize(10.6)
    ax_c.set_xticks(xs_c)
    ax_c.set_xticklabels([c['label'] for c in cols_epi], rotation=0, ha='center', fontsize=9.8)
    for lbl, spec in zip(ax_c.get_xticklabels(), CANONICAL_SPECS):
        if spec['name'] == 'ESM-MSR':
            lbl.set_fontweight('bold')

    if ax_c.get_legend() is not None:
        leg = ax_c.get_legend()
        chance_h = Line2D([0], [0], color='#666666', ls='--', lw=1.1)
        ax_c.legend(
            handles=list(leg.legend_handles) + [chance_h],
            labels=[
                rf'All doubles, $r > 0$ vs. $r < 0$ (n = {int(meta["n_total_13"]):,}, {int(meta["n_scaffolds_13"])} scaffolds)',
                rf'Confident, $|r| > 0.6$ kcal/mol (n = {int(meta["n_rconf_total"]):,}, {int(meta["n_scaffolds_conf"])} scaffolds)',
                'Chance / additive (0.50)',
            ],
            ncol=3,
            loc='upper left',
            fontsize=9.0,
            framealpha=0.94,
            borderpad=0.30,
            columnspacing=0.85,
            handlelength=1.40,
            handletextpad=0.45,
        )

    sc_all = stats_lookup['auroc_epi_all']
    sc_conf = stats_lookup['auroc_epi_conf']
    box_c = '\n'.join([
        rf'$r > 0$ vs. $r < 0$: $p_{{\mathrm{{IUT}}}}{_fmt_p(sc_all["p_iut_ext"], B)}$',
        rf'$|r| > 0.6$: $p_{{\mathrm{{IUT}}}}{_fmt_p(sc_conf["p_iut_ext"], B)}$',
    ])
    ax_c.text(
        0.993, 0.96, box_c,
        transform=ax_c.transAxes, ha='right', va='top', fontsize=8.8, color='#222222',
        bbox=dict(boxstyle='round,pad=0.28', fc='white', ec='#dddddd', alpha=0.93),
        zorder=10,
    )

    # Clean bold panel letters (no embedded titles or captions)
    for letter, ax in (('a', ax_a), ('b', ax_b), ('c', ax_c)):
        ax.text(
            -0.068, 1.03, letter,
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
    pooled_df: pd.DataFrame,
    stats_lookup: dict[str, dict[str, float]],
    *,
    B: int,
    out_path: Path,
) -> None:
    def _val(mkey: str, col: str) -> str:
        r = summary_df[(summary_df['metric_key'] == mkey) & (summary_df['column'] == col)].iloc[0]
        return f"{r['value']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]"

    p_msr = pooled_df[pooled_df['model'] == 'ESM-MSR'].iloc[0]
    p_wt = pooled_df[pooled_df['model'] == 'ESM-MSR (WT additive)'].iloc[0]
    p_me = pooled_df[pooled_df['model'] == 'Mutate Everything'].iloc[0]

    lines = [
        'Figure: Stabilizing Double-Mutant and Epistasis-Sign Classification on MegaScale Test',
        '',
        'Motivation:',
        f'  On MegaScale test (n = {int(meta["n_total_13"]):,} doubles across {int(meta["n_scaffolds_13"])} test scaffolds), '
        f'only {int(meta["n_stab"]):,} doubles ({100 * meta["base_rate_stab_13"]:.2f}%) are stabilizing (ΔΔG_double > 0), '
        f'6 of 13 scaffolds contain zero stabilizing doubles, and crossing stabilizing doubles with saturation-subtracted '
        f'epistasis residuals leaves only 56 doubles across 4 scaffolds (3 with n >= 5) in stabilizing & r < 0. '
        f'Moreover, {int(meta["n_rescued"]):,} / {int(meta["n_stab"]):,} ({100 * meta["n_rescued"] / meta["n_stab"]:.1f}%) '
        f'stabilizing doubles are epistatically rescued (ΔΔG_A + ΔΔG_B <= 0 yet ΔΔG_double > 0). '
        'Classification provides a statistically well-powered evaluation of stabilizing double-mutant discovery and epistasis sign.',
        '',
        'Panel a — Stabilizing double-mutant AUROC (mean over 7 stabilizing-bearing scaffolds, n = 8,394):',
        f'  Left hatched bars: all stabilizing double mutants (ΔΔG_double > 0; n = {int(meta["n_stab"]):,}, mean per-scaffold '
        f'prevalence {meta["base_rate_stab_7"]:.3f}). Right solid bars: epistatically rescued stabilizing doubles '
        f'(ΔΔG_double > 0 among additively destabilizing pairs ΔΔG_add <= 0; n = {int(meta["n_rescued"]):,} / '
        f'{int(meta["n_add_neg_7"]):,}, mean per-scaffold prevalence {meta["base_rate_resc_7"]:.3f}). '
        'Includes two internal ESM-MSR additive controls directly adjacent to ESM-MSR: ESM-MSR (dual-view singles), '
        'summing dual-view single-mutant predictions, and ESM-MSR (WT additive), summing WT-view single-mutant predictions. '
        f'ESM-MSR achieves {_val("auroc_stab_all", "ESM-MSR")} (all stabilizing) and {_val("auroc_stab_resc", "ESM-MSR")} (rescued), '
        f'versus {_val("auroc_stab_all", "ESM-MSR (dual-view singles)")} / {_val("auroc_stab_resc", "ESM-MSR (dual-view singles)")} '
        f'for ESM-MSR (dual-view singles) and {_val("auroc_stab_all", "Mutate Everything")} / '
        f'{_val("auroc_stab_resc", "Mutate Everything")} for Mutate Everything.',
        '',
        'Panel b — Stabilizing double-mutant AUPRC (same 7 scaffolds and 11 models):',
        '  Precision-recall complement to Panel a under severe class imbalance. Horizontal dashed and dotted reference lines '
        f'mark the mean per-scaffold random-chance base rates ({meta["base_rate_stab_7"]:.3f} all stabilizing; '
        f'{meta["base_rate_resc_7"]:.3f} rescued). '
        f'ESM-MSR achieves {_val("auprc_stab_all", "ESM-MSR")} (all stabilizing) and {_val("auprc_stab_resc", "ESM-MSR")} (rescued), '
        f'versus {_val("auprc_stab_all", "ESM-MSR (dual-view singles)")} / {_val("auprc_stab_resc", "ESM-MSR (dual-view singles)")} '
        f'for ESM-MSR (dual-view singles), {_val("auprc_stab_all", "ESM-MSR (WT additive)")} / '
        f'{_val("auprc_stab_resc", "ESM-MSR (WT additive)")} for ESM-MSR (WT additive), and '
        f'{_val("auprc_stab_all", "Mutate Everything")} / {_val("auprc_stab_resc", "Mutate Everything")} for Mutate Everything.',
        '',
        'Panel c — Saturation-subtracted epistasis sign classification AUROC (9 canonical models):',
        '  Classifying positive vs. negative saturation-subtracted epistasis residuals r = δΔΔG - E[δΔΔG | ΔG_add] from '
        'predicted residuals r_hat. Left hatched bars: all doubles (r > 0 vs. r < 0; n = 12,455 across all 13 scaffolds). '
        'Right solid bars: confident epistasis (r > +0.6 vs. r < -0.6 kcal/mol; n = 3,351 across 12 scaffolds; 1ZHC has '
        'zero doubles with r > +0.6). Any strictly additive predictor yields r_hat = 0 (chance AUROC = 0.50, dashed line). '
        f'ESM-MSR achieves {_val("auroc_epi_all", "ESM-MSR")} (all doubles) and {_val("auroc_epi_conf", "ESM-MSR")} (|r| > 0.6).',
        '',
        'Pooled 13-scaffold cross-protein reference (Tobit-linked observed scale for ESM-MSR; n = 12,455, base rate 2.20%):',
        f'  ESM-MSR: AUROC = {p_msr["pooled_auroc_stab"]:.3f}, AUPRC = {p_msr["pooled_auprc_stab"]:.3f}, '
        f'Precision@100 = {100 * p_msr["pooled_prec_at_100"]:.1f}% ({p_msr["pooled_prec_at_100"] / meta["base_rate_stab_13"]:.1f}x enrichment), '
        f'rescued AUPRC = {p_msr["pooled_auprc_resc"]:.3f}.',
        f'  ESM-MSR (WT additive): AUROC = {p_wt["pooled_auroc_stab"]:.3f}, AUPRC = {p_wt["pooled_auprc_stab"]:.3f}, '
        f'Precision@100 = {100 * p_wt["pooled_prec_at_100"]:.1f}%, rescued AUPRC = {p_wt["pooled_auprc_resc"]:.3f}.',
        f'  Mutate Everything: AUROC = {p_me["pooled_auroc_stab"]:.3f}, AUPRC = {p_me["pooled_auprc_stab"]:.3f}, '
        f'Precision@100 = {100 * p_me["pooled_prec_at_100"]:.1f}%, rescued AUPRC = {p_me["pooled_auprc_resc"]:.3f}.',
        '',
        'Statistical methodology:',
        f'  Error bars show 95% percentile CIs from B = {B:,} joint [scaffold x seed] bootstrap replicates '
        '(seeds 1-3 averaged per scaffold; ESM-MSR and its two additive controls share paired training-seed draws). '
        'Upper-right readouts report paired one-sided bootstrap p-values for ESM-MSR > ESM-MSR (dual-view singles) '
        'and intersection-union test p_IUT = max_j p(ESM-MSR > comparator_j) across all 8 external comparators. '
        'ESM3-small-open uses independent-masked true zero-shot (per_res_plddt = 1.0, calibration bypassed). '
        'Rosetta predictions are scaled by 1 / 2.94.',
    ]
    atomic_write_text(out_path, '\n'.join(lines) + '\n')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--B', type=int, default=1000, help='Bootstrap replicates (default: 1000)')
    ap.add_argument('--fast', action='store_true', help='Draft mode: B = 100')
    ap.add_argument('--seed', type=int, default=412, help='Bootstrap RNG seed')
    args = ap.parse_args()
    B = 100 if args.fast else int(args.B)

    scaffolds_13, scaffolds_stab, scaffolds_conf, meta, metric_tables, pooled_df = compute_classification_tables()
    summary_df, pval_df, stats_lookup = bootstrap_classification(
        scaffolds_13, scaffolds_stab, scaffolds_conf, meta, metric_tables, B=B, seed=args.seed,
    )

    supp_dir = results_dir() / '00_supplementary_figs'
    fig_stem = supp_dir / '_stab_double_classification'
    build_figure(meta, summary_df, stats_lookup, B=B, out_stem=fig_stem)

    write_annotation(
        meta, summary_df, pooled_df, stats_lookup, B=B,
        out_path=supp_dir / 'annotations' / '_stab_double_classification.txt',
    )
    atomic_to_csv(summary_df, supp_dir / 'source_data' / '_stab_double_classification_summary.csv')
    atomic_to_csv(pooled_df, supp_dir / 'source_data' / '_stab_double_classification_pooled.csv')
    atomic_to_csv(pval_df, supp_dir / 'pvalues' / '_stab_double_classification_pvalues.csv')

    print(f'Wrote {fig_stem}.{{png,pdf}} (B={B})')
    for mkey in ('auroc_stab_all', 'auroc_stab_resc', 'auprc_stab_all', 'auprc_stab_resc', 'auroc_epi_all', 'auroc_epi_conf'):
        sub = summary_df[summary_df['metric_key'] == mkey].sort_values('value', ascending=False)
        top3 = ', '.join(f"{r['column']}={r['value']:.3f} [{r['lo']:.3f},{r['hi']:.3f}]" for _, r in sub.head(3).iterrows())
        st = stats_lookup[mkey]
        print(f"  {mkey:16s}: {top3} | p_dual_add={st['p_vs_dual_add']:.4f}, p_IUT={st['p_iut_ext']:.4f}")


if __name__ == '__main__':
    main()
