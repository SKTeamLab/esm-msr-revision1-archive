#!/usr/bin/env python3
"""Compute all-held-out pooled (Raw & Tobit-linked) stats + paired scaffold x seed bootstrap p-values
for ALL evaluated models on MGnify Stability (140,694 WTs, n=612,406) and Rocklin de novo designs
(623 WTs, n=109,581).

Outputs:
  analysis/results/00_supplementary_figs/tables/_ood_all_heldout_mgnify_rocklin.csv
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

_SCRIPT_DIR = Path(__file__).resolve().parent
_ANALYSIS_DIR = _SCRIPT_DIR.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
for _p in (str(_REPO_ROOT / 'src'), str(_ANALYSIS_DIR), str(_SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis.paths import SUPPLEMENTARY_FIGS_DIR, atomic_to_csv
from msr_analysis.stats import model_family_for_seed_pairing, seed_weights_for_family
from msr_analysis.tobit import TOBIT, linked
from pipelines import p04_mgnify_rocklin as p04
from compute_tobit_linked_si_stats import ALL_ESM_FAMILY_SI_MODELS, load_mgnify_rocklin_pred_2d

# Models with kcal/mol ddG scale for which Tobit observation linking h(dG_wt + ddG_hat) - dG_wt is unit-consistent
KCAL_LINKABLE = {
    'ESM-MSR', 'ESM-MSR σ=0.5', 'ESM-MSR σ=0',
    'ESMC-MSR', 'ESMC-MSR σ=0.5',
    'SPURS', 'MutateEverything', 'ThermoMPNN',
    'GeoDDG-3D', 'ESM3ΔG', 'Rosetta', 'ESMtherm', 'IFUM',
}


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return float('nan')
    return float(pearsonr(x[ok], y[ok]).statistic)


def _safe_rmse(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() == 0:
        return float('nan')
    return float(np.sqrt(np.mean((x[ok] - y[ok]) ** 2)))


def _one_sided_p(diffs: np.ndarray) -> float:
    d = diffs[np.isfinite(diffs)]
    if len(d) == 0:
        return float('nan')
    return float((np.sum(d <= 0.0) + 1.0) / (len(d) + 1.0))


def main() -> int:
    ap = argparse.ArgumentParser(description='Compute all-held-out pooled MGnify & Rocklin stats for SI tables.')
    ap.add_argument('--B', type=int, default=100, help='Bootstrap replicates (default: 100 draft).')
    ap.add_argument('--workers', type=int, default=8, help='Parallel workers for pooled Spearman bootstrap.')
    ap.add_argument('--seed', type=int, default=31, help='RNG seed for scaffold x seed bootstrap.')
    args = ap.parse_args()
    B = int(args.B)

    rows: list[dict] = []
    sets_cfg = [
        ('MGnify_heldout_all', 'mgnify', dict(run='all', src='mgnify')),
        ('Rocklin_designs_heldout_all', 'rocklin_denovo', dict(run='rdenovo', src='rocklin_denovo')),
    ]

    for bm, ds_key, cfg in sets_cfg:
        print(f'[{bm}] Loading all held-out models (B={B:,})...', flush=True)
        d, preds = p04._prepare_heldout_models(cfg)
        if 'ESM3dG' in preds:
            preds['ESM3ΔG'] = preds.pop('ESM3dG')

        uids = d['id'].astype(str)
        y = d['y'].to_numpy(float)
        dg_wt = d['dG_wt'].to_numpy(float)
        code, uniq = pd.factorize(d['code_wt'].astype(str))
        code = code.astype(np.int32)
        n_rows = len(y)
        n_scaf = len(uniq)
        cnt = np.bincount(code, minlength=n_scaf)
        ge3_mask = cnt >= 3

        # ProSST: on MGnify all-held-out, Dual-view covers only 43.7% (multi-containing scaffolds) and has
        # half the magnitude of WT-view, so use uniform 100%-coverage WT-view on MGnify (matching Fig. S43 /
        # mgnify_rocklin_tobit_all_models) and 100%-coverage Dual-view on Rocklin de novo.
        if ds_key == 'mgnify':
            prosst_wt = p04._read_chunks('prosst', None, cfg['src'], 'prosst')
            if prosst_wt is not None:
                pw_arr = prosst_wt.reindex(uids.to_numpy()).to_numpy(float)
                preds['ProSST'] = ('WT-view (additive)', [pw_arr], [pw_arr])

        # Build unified dict: model -> list[np.ndarray] of raw 1D seed arrays
        raw_models: dict[str, list[np.ndarray]] = {}
        for mn, (_ro, P_raw, _P_pool) in preds.items():
            if mn.startswith('_'):
                continue
            raw_models[mn] = [np.asarray(p, dtype=np.float64) for p in P_raw]

        # Add ESM3/ESMC family + ESM-MSR sigma=0 + ESMC-MSR from catalog loaders
        for mname in ALL_ESM_FAMILY_SI_MODELS:
            arr2d = load_mgnify_rocklin_pred_2d(mname, cfg['src'], uids)
            if arr2d is None or not np.isfinite(arr2d).all():
                continue
            raw_models[mname] = [arr2d[s].astype(np.float64) for s in range(arr2d.shape[0])]

        # Verify 100% finite coverage on all loaded models
        for mn, plist in list(raw_models.items()):
            cov = float(np.mean([np.isfinite(p).mean() for p in plist]))
            if cov < 0.999:
                print(f'  WARNING: dropping incomplete {mn} (cov={cov:.4f})', flush=True)
                raw_models.pop(mn)

        print(f'  Loaded {len(raw_models)} complete models on n={n_rows:,} variants across {n_scaf:,} WTs.', flush=True)

        # Build pre-sorted rank structures for BOTH raw and (where kcal-linkable) Tobit-linked predictions
        ry_prep = p04._FastPooledRank(y, need_inv=True)
        xr_dict: dict[str, list[p04._FastPooledRank]] = {}
        linked_models: dict[str, list[np.ndarray]] = {}
        for mn, plist in raw_models.items():
            xr_dict[f'{mn}||raw'] = [p04._FastPooledRank(p) for p in plist]
            if mn in KCAL_LINKABLE:
                plk = [linked(p, dg_wt, **TOBIT) for p in plist]
                linked_models[mn] = plk
                xr_dict[f'{mn}||linked'] = [p04._FastPooledRank(p) for p in plk]

        # Also evaluate dG_wt-only floor null baseline (constant ddG = mean(y) through Tobit link)
        const_lat = np.full_like(y, float(np.nanmean(y)))
        null_lk = linked(const_lat, dg_wt, **TOBIT)
        xr_dict['__floor_null__||linked'] = [p04._FastPooledRank(null_lk)]

        # Joint [WT scaffold x independent per-family seed] bootstrap draws
        rng_sc = np.random.default_rng(args.seed + (0 if ds_key == 'mgnify' else 100))
        scaf_counts = rng_sc.multinomial(n_scaf, np.full(n_scaf, 1.0 / n_scaf), size=B).astype(np.int32)

        # Build per-key seed weights (pairing same-family raw & linked; independent across model families)
        fam_sw_cache: dict[tuple[str, int], np.ndarray] = {}
        sw_map: dict[str, np.ndarray] = {}
        for key, xrs in xr_dict.items():
            mn = key.split('||')[0]
            ns = len(xrs)
            if ns <= 1:
                sw_map[key] = np.ones((B, 1), dtype=np.float64)
            else:
                fam = model_family_for_seed_pairing(mn)
                if (fam, ns) not in fam_sw_cache:
                    fam_sw_cache[(fam, ns)] = seed_weights_for_family(
                        fam, ns, B, base_seed=args.seed * 97 + (0 if ds_key == 'mgnify' else 17)
                    )
                sw_map[key] = fam_sw_cache[(fam, ns)]

        print(f'  Running paired scaffold x seed bootstrap (B={B:,}, {len(xr_dict)} series, {args.workers} workers)...', flush=True)
        pt_map, reps_map = p04._eval_pooled_fast(
            xr_dict, ry_prep, n_rows, code, scaf_counts, sw_map,
            chunk=max(4, B // max(args.workers * 3, 1)),
            workers=args.workers,
            unit='scaffold',
        )

        msr_raw_reps = reps_map['ESM-MSR||raw']
        msr_lnk_reps = reps_map['ESM-MSR||linked']

        # Emit floor null row for reference in caption
        null_rho = float(pt_map['__floor_null__||linked'][0])
        null_r = _safe_pearson(null_lk, y)
        null_rmse = _safe_rmse(null_lk, y)
        print(f'  Floor null (dG_wt only): pooled_rho={null_rho:.4f}, r={null_r:.4f}, rmse={null_rmse:.4f}', flush=True)
        rows.append({
            'benchmark': bm, 'dataset_key': ds_key, 'model': '__floor_null__',
            'n_variants': n_rows, 'n_scaffolds': n_scaf, 'n_scaffolds_ge3': int(ge3_mask.sum()),
            'n_seeds': 1, 'B': B, 'kcal_linkable': True,
            'raw_rho': np.nan, 'raw_r': np.nan, 'raw_rmse': np.nan, 'raw_p': np.nan,
            'linked_rho': null_rho, 'linked_r': null_r, 'linked_rmse': null_rmse, 'linked_p': np.nan,
            'per_wt_ge3_rho': np.nan,
        })

        for mn, plist in raw_models.items():
            raw_rho = float(pt_map[f'{mn}||raw'][0])
            raw_r = float(np.mean([_safe_pearson(p, y) for p in plist]))
            raw_rmse = float(np.mean([_safe_rmse(p, y) for p in plist]))
            raw_p = np.nan if mn == 'ESM-MSR' else _one_sided_p(msr_raw_reps - reps_map[f'{mn}||raw'])

            if mn in linked_models:
                plk = linked_models[mn]
                lnk_rho = float(pt_map[f'{mn}||linked'][0])
                lnk_r = float(np.mean([_safe_pearson(p, y) for p in plk]))
                lnk_rmse = float(np.mean([_safe_rmse(p, y) for p in plk]))
                lnk_p = np.nan if mn == 'ESM-MSR' else _one_sided_p(msr_lnk_reps - reps_map[f'{mn}||linked'])
            else:
                lnk_rho = lnk_r = lnk_rmse = lnk_p = np.nan

            # Also record per-WT mean rho on N >= 3 scaffolds
            ps_ge3 = float(np.mean([
                float(np.nanmean(p04._scaffold_rho_per_seed(code.astype(np.int64), n_scaf, p, y)[ge3_mask]))
                for p in plist
            ]))

            rows.append({
                'benchmark': bm, 'dataset_key': ds_key, 'model': mn,
                'n_variants': n_rows, 'n_scaffolds': n_scaf, 'n_scaffolds_ge3': int(ge3_mask.sum()),
                'n_seeds': len(plist), 'B': B, 'kcal_linkable': (mn in KCAL_LINKABLE),
                'raw_rho': raw_rho, 'raw_r': raw_r, 'raw_rmse': raw_rmse, 'raw_p': raw_p,
                'linked_rho': lnk_rho, 'linked_r': lnk_r, 'linked_rmse': lnk_rmse, 'linked_p': lnk_p,
                'per_wt_ge3_rho': ps_ge3,
            })
            print(
                f"    {mn:22s} | raw: rho={raw_rho:.3f} r={raw_r:.3f} rmse={raw_rmse:.3f} p={raw_p:.4f} | "
                f"lnk: rho={lnk_rho:.3f} r={lnk_r:.3f} rmse={lnk_rmse:.3f} p={lnk_p:.4f} | wt>=3={ps_ge3:.3f}",
                flush=True,
            )

    out_csv = SUPPLEMENTARY_FIGS_DIR / 'tables' / '_ood_all_heldout_mgnify_rocklin.csv'
    atomic_to_csv(pd.DataFrame(rows), out_csv, index=False, float_format='%.6f')
    print(f'\nWrote {len(rows)} rows to {out_csv}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
