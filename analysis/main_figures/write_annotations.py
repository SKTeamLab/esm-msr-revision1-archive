#!/usr/bin/env python3
"""Generate per-panel annotation text files for all main-text figures (Figures 1–4).

Writes one standalone `.txt` caption/annotation file per panel under:
    analysis/results/00_main_text_figs/annotations/figure{1,2,3,4}_panel_{a..e}.txt

Usage:
    PYTHONPATH=src:analysis python -m analysis.main_figures.write_annotations
"""
from __future__ import annotations

import sys
from pathlib import Path

_ANALYSIS_DIR = Path(__file__).resolve().parent.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
for _p in (str(_REPO_ROOT / 'src'), str(_ANALYSIS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pandas as pd

from msr_analysis.paths import atomic_write_text, results_dir


def _pareto_frontier_clause() -> str:
    """Compute exact 2D (Biophys2_macro, Func3_macro) Pareto frontier clause dynamically from pgym_176_all105_summary.csv."""
    csv_path = results_dir('misc', create=False) / 'pgym_pareto' / 'pgym_176_all105_summary.csv'
    if not csv_path.exists():
        return (
            "Across all 105 evaluated models, Pareto non-dominated models (black staircase) are computed "
            "dynamically from pgym_176_all105_summary.csv."
        )
    df = pd.read_csv(csv_path)
    xs = df['Biophys2_macro'].to_numpy(float)
    ys = df['Func3_macro'].to_numpy(float)
    frontier: list[tuple[float, str]] = []
    for i in range(len(df)):
        dominated = bool(((xs >= xs[i]) & (ys >= ys[i]) & ((xs > xs[i]) | (ys > ys[i]))).any())
        if not dominated:
            name = str(df.iloc[i]['model']).replace('σ', 'sigma')
            frontier.append((float(xs[i]), name))
    frontier.sort(key=lambda t: -t[0])
    names = [nm for _, nm in frontier]
    if len(names) > 1:
        names_str = ', '.join(names[:-1]) + f', and {names[-1]}'
    else:
        names_str = names[0] if names else 'none'
    return (
        f"Across all {len(df)} models, {len(names)} are Pareto non-dominated "
        f"(black staircase): {names_str}."
    )


ANNOTATIONS: dict[str, str] = {
    # -------------------------------------------------------------------------
    # Main-Text Figure 1 (a, b, c, d)
    # -------------------------------------------------------------------------
    'figure1_panel_a.txt': (
        "Figure 1, Panel a — ESM-MSR dual-view architecture, calibration, and supervision\n"
        "================================================================================\n\n"
        "Schematic of the ESM-MSR architecture and training/inference pipeline built on the frozen 1.4B-parameter "
        "ESM3-small-open backbone with wild-type (WT) backbone coordinates encoded via the frozen ESM3 VQ-VAE "
        "structure tokenizer. Two asymmetric LoRA adapters attach to the shared transformer backbone: a low-rank WT "
        "adapter (rank r = 2, alpha = 4; single forward pass per protein with cached L x 20 logits) and a higher-rank "
        "mutant (MT) adapter (rank r = 16, alpha = 16; one forward pass per multi-mutant variant). Site log-odds sums "
        "(x = sum_{i in mut} [l_i(mut) - l_i(wt)]) are mapped to stability changes via per-mutation linear calibration "
        "(s * x + n * b, with s > 0), producing exact additive single-mutant predictions (ΔΔG_WT) and dual-view "
        "ensemble multi-mutant predictions (ΔΔG_AB = 0.5 * (WT + MT)), from which predicted epistasis is "
        "δΔΔG_AB = ΔΔG_AB - (ΔΔG_A + ΔΔG_B). Both views are supervised with assay-floor-aware Tobit NLL + ListMLE "
        "ranking losses using posterior teacher forcing on multi-mutants.\n"
    ),
    'figure1_panel_b.txt': (
        "Figure 1, Panel b — Homology-Restricted MegaScale test set: stabilizing vs destabilizing variants\n"
        "=================================================================================================\n\n"
        "Mean per-domain Spearman's rho across the 33 Homology-Restricted MegaScale test domains (n = 48,740 total "
        "variants), split into stabilizing (ΔΔG > 0; n = 7,417, 33 domains; hatched bars) and destabilizing "
        "(ΔΔG < 0; n = 41,323, 33 domains; solid bars) subsets. Horizontal black bars denote overall per-domain mean "
        "Spearman's rho across all test variants (n = 48,740). Models (shared x-axis labeled once under Panel d) are "
        "grouped into Zero-shot (ProSST, ProteinMPNN, ESM3-small-open), Retrained on Homology-Restricted MegaScale "
        "(ESM-MSR, Mutate Everything, ThermoMPNN, SPURS), and Supervised, not trained on MegaScale (GeoDDG-3D, Rosetta). "
        "Retrained transfer models average 3 training seeds (and ProteinMPNN averages 3 stochastic decoding-order "
        "replicate seeds); error bars show 95% paired domain x seed bootstrap confidence intervals (B = 10,000). "
        "Deployed single/double readouts are used on each subset: ProSST WT-view (canonical additive), ProteinMPNN One-shot "
        "(& Two-shot; N decoding orders for N mutations), ESM3-small-open Masked singles (& Indep. masking), ESM-MSR "
        "WT-view (& Dual-view), Mutate Everything Stage 1 (& Stage 2), ThermoMPNN (& ThermoMPNN-D), and SPURS "
        "(& SPURS-multi). X-tick markers report paired one-sided domain x seed bootstrap p-values (B = 10,000) testing "
        "H1: overall Spearman's rho(ESM-MSR) > rho(comparator) (* p < 0.05, ** p < 1e-2, *** p < 1e-3, **** p < 1e-4, "
        "ns p >= 0.05; '-' denotes ESM-MSR; see figure1b_megascale_stab_destab_pvalues.csv).\n"
    ),
    'figure1_panel_c.txt': (
        "Figure 1, Panel c — Homology-Restricted MegaScale test set: rectified NDCG@96 (singles vs doubles)\n"
        "==================================================================================================\n\n"
        "Mean per-domain rectified NDCG@96 (relevance = max(ΔΔG, 0), rewarding only stabilizing variants) across "
        "Homology-Restricted MegaScale test domains, split into single mutants (n = 35,421 across 33 domains; "
        "hatched bars) and double mutants (n = 10,586 across 8 domains with >= 1 stabilizing double; solid bars), "
        "with horizontal black bars denoting overall rectified NDCG@96 across all test variants (n = 48,740, "
        "33 domains). Models share the column order of Panels b and d and use deployed single/double readouts "
        "(ProSST WT-view [canonical additive on both singles and doubles], ProteinMPNN One-shot & Two-shot, ESM3-small-open Masked singles & Indep. masking, "
        "ESM-MSR WT-view & Dual-view, Mutate Everything Stage 1 & Stage 2, ThermoMPNN & ThermoMPNN-D, SPURS & "
        "SPURS-multi, GeoDDG-3D, Rosetta). Retrained transfer models average 3 training seeds (and ProteinMPNN averages "
        "3 stochastic decoding-order replicate seeds); error bars show 95% paired domain x seed bootstrap confidence "
        "intervals (B = 10,000). X-tick markers report paired one-sided domain x seed bootstrap p-values (B = 10,000) "
        "testing H1: overall rectified NDCG@96(ESM-MSR) > NDCG@96(comparator) (* p < 0.05, ** p < 1e-2, *** p < 1e-3, "
        "**** p < 1e-4, ns p >= 0.05; '-' denotes ESM-MSR; see figure1c_ndcg96_singles_doubles_pvalues.csv).\n"
    ),
    'figure1_panel_d.txt': (
        "Figure 1, Panel d — Homology-Restricted MegaScale double mutants: additive vs epistatic scoring\n"
        "===============================================================================================\n\n"
        "Mean per-domain Spearman's rho on double mutants from the Homology-Restricted MegaScale test set "
        "(n = 13,319 double mutants across 13 test domains), comparing additive scoring (sum of single-mutant "
        "predictions, hatched bars) against epistatic scoring (direct double-mutant prediction, solid bars), with "
        "bottom x-tick labels naming the single -> double readout pair shared across Panels b-d: "
        "ProSST WT-view -> Dual-view, ProteinMPNN One-shot -> Two-shot (2 decoding orders per double across "
        "3 stochastic decoding-order replicate seeds), ESM3-small-open Masked Singles -> Indep. masking, "
        "ESM-MSR WT-view -> Dual-view, Mutate Everything Stage 1 -> Stage 2, ThermoMPNN -> ThermoMPNN-D, "
        "SPURS -> SPURS-multi, and GeoDDG-3D / Rosetta additive singles -> simulated double. "
        "Retrained models average 3 training seeds; error bars show 95% domain x seed "
        "bootstrap confidence intervals (B = 10,000). Brackets report Holm-adjusted paired one-sided domain x seed "
        "bootstrap significance tiers (B = 10,000) testing H1: rho_epistatic > rho_additive "
        "(* p < 0.05, ** p < 1e-2, *** p < 1e-3, **** p < 1e-4, ns p >= 0.05; see figure1d_doubles_add_vs_epi_pvalues.csv).\n"
    ),

    # -------------------------------------------------------------------------
    # Main-Text Figure 2 (a, b, c, d, e)
    # -------------------------------------------------------------------------
    'figure2_panel_a.txt': (
        "Figure 2, Panel a — Thermodynamic-cycle schematic of pairwise epistasis types\n"
        "=============================================================================\n\n"
        "Thermodynamic-cycle schematic illustrating the six pairwise epistasis regimes "
        "(δΔΔG = ΔΔG_AB - ΔΔG_A - ΔΔG_B). Top row: weak positive (A), additive (B), and strong negative / clash (C) "
        "cycles. Bottom row: strong positive / compensation (D), additive (E), and weak negative (F) cycles.\n"
    ),
    'figure2_panel_b.txt': (
        "Figure 2, Panel b — Assay unfolded-state floor induces apparent negative epistasis\n"
        "==================================================================================\n\n"
        "Density scatter of measured pairwise epistasis (δΔΔG, kcal/mol) versus the label additive stability "
        "expectation (ΔG_add = ΔG_wt + ΔΔG_A + ΔΔG_B, kcal/mol) for Homology-Restricted MegaScale test doubles with "
        "both constituent singles measured (n = 12,455 doubles across 13 test domains). The unfolded-state floor "
        "(y = -x, ΔG_AB = 0; dashed red) and MegaScale reporting cutoff (y = -x - 1, ΔG_AB = -1; dotted red) induce a "
        "strong overall negative correlation (Spearman's rho = -0.64, Pearson's r = -0.68), whereas the ordinary "
        "least-squares best-fit line on unsaturated doubles with ΔG_add > 1 (dashed blue, extrapolated backward to "
        "the y-axis in dotted blue; n = 3,907, y = -0.13 * ΔG_add + 0.51, r = -0.16, rho = -0.12) is nearly flat.\n"
    ),
    'figure2_panel_c.txt': (
        "Figure 2, Panel c — Distribution of measured epistasis types across additive stability bins\n"
        "===========================================================================================\n\n"
        "Top: share of measured pairwise epistasis types across bins of label additive stability expectation "
        "ΔG_add = ΔG_wt + ΔΔG_A + ΔΔG_B (kcal/mol; n = 12,455 doubles). Hatched segments indicate floor-influenced "
        "doubles (ΔG_add < 0; 41% overall), where the unfolded-state assay floor shapes the observed epistasis. Bottom: "
        "log-scale variant counts per bin split by the sign of the summed single-mutant effects "
        "(singles' sum ΔΔG < 0 vs > 0).\n"
    ),
    'figure2_panel_d.txt': (
        "Figure 2, Panel d — Level 1: Raw non-additivity benchmark and decomposition\n"
        "===========================================================================\n\n"
        "Left: pooled Spearman's rho on raw pairwise epistasis (δΔΔG = ΔΔG_AB - ΔΔG_A - ΔΔG_B) across Homology-Restricted "
        "MegaScale test doubles with both singles measured (n = 12,455 across 13 domains; B = 10,000 joint domain x "
        "replicate bootstrap; 3 replicates averaged for transfer models, 3-iter Rosetta, and ProteinMPNN's 3 stochastic "
        "decoding-order replicate seeds; 0-shot = Zero-shot, Transfer = MegaScale-retrained, Sup. = Supervised not trained "
        "on MegaScale) under the deployed cross-view epistasis definition (Dual_AB - WT_add for ProSST and ESM-MSR; "
        "Two-shot_AB - One-shot_add for ProteinMPNN; Indep._AB - Masked_add for ESM3-small-open; Stage 2_AB - Stage 1_add "
        "for Mutate Everything; -D_AB - 1_add for ThermoMPNN; -multi_AB - 1_add for SPURS; AB - add for GeoDDG-3D and "
        "Rosetta; ESM-MSR (Dual-WT) is the context-only control). Vertical black ticks show the unsaturated "
        "subset (ΔG_add > 0); the vertical red dotted line marks the -ΔG_add floor ceiling. Right: schematic of raw "
        "departure from additivity pooled across domains and nested 2-way OLS total variance partition (53.5% global "
        "floor trend, 21.9% site-pair, 17.4% partner, 7.2% mutant interaction + noise).\n"
    ),
    'figure2_panel_e.txt': (
        "Figure 2, Panel e — Level 2: Floor-corrected epistasis benchmark and decomposition\n"
        "==================================================================================\n\n"
        "Left: pooled Spearman's rho on floor-corrected epistasis residuals r = δΔΔG - E[δΔΔG | ΔG_add] (25-quantile-bin "
        "smoother removing the global additive-stability assay-floor trend on both predictions and labels; n = 12,455 "
        "doubles across 13 domains, B = 10,000; vertical black ticks: ΔG_add > 0 subset). Right: schematic of global "
        "floor-curve subtraction yielding flattened residuals r that retain the remaining 46.5% non-floor variance.\n"
    ),
    'figure2_panel_f.txt': (
        "Figure 2, Panel f — Level 3: Site-pair epistasis benchmark and decomposition (coarsest)\n"
        "=======================================================================================\n\n"
        "Left: pooled Spearman's rho across position-pair matrices (>= 20 measured doubles; 45 site pairs across 13 test "
        "domains, B = 10,000; vertical black ticks: ΔG_add > 0 subset) comparing predicted versus observed mean "
        "floor-corrected epistasis per site pair. Right: schematic of averaging each floor-corrected site-pair matrix "
        "into its scalar mean m_p, accounting for 21.9% of total epistasis variance.\n"
    ),
    'figure2_panel_g.txt': (
        "Figure 2, Panel g — Level 4: Partner-identity epistasis benchmark and decomposition\n"
        "===================================================================================\n\n"
        "Left: pooled Spearman's rho across site-pair-centered partner-identity row and column main-effect offsets "
        "(>= 3 measured doubles per row/column; B = 10,000; vertical black ticks: ΔG_add > 0 subset). Right: schematic "
        "of extracting average partner-identity offsets over mutant rows/columns from floor- and site-pair-corrected "
        "matrices via exact 2-way OLS, accounting for 17.4% of total epistasis variance.\n"
    ),
    'figure2_panel_h.txt': (
        "Figure 2, Panel h — Level 5: Mutant-pair interaction epistasis benchmark and decomposition (finest; noisy)\n"
        "==========================================================================================================\n\n"
        "Left: pooled Spearman's rho across all NaN-aware double-centered mutant-pair-specific residual cells "
        "(>= 3 doubles per row and column; B = 10,000; vertical black ticks: ΔG_add > 0 subset; see Supplementary Fig. 5a "
        "for within-model epistasis). Right: schematic of double-centering site-pair matrices (row and column means = 0) "
        "and pooling specific mutant-pair interaction cells, accounting for the remaining 7.2% of total variance "
        "(purple-to-black gradient indicates estimated experimental assay noise of 3.4-5.1% of total variance "
        "[46-70% of this slice], bounded by trypsin/chymotrypsin split-half reliability and sigma = 0.20 kcal/mol "
        "combined-protease replicate error).\n"
    ),

    # -------------------------------------------------------------------------
    # Main-Text Figure 3 (a, b, c, d, e)
    # -------------------------------------------------------------------------
    'figure3_panel_a.txt': (
        "Figure 3, Panel a — External thermostability benchmarks\n"
        "=======================================================\n\n"
        "Pooled Spearman's rho across 8 external thermostability datasets (Ssym, S461, K2369, S783, S2648, Q3421, "
        "S8754, and M1261; PTMUL is omitted here due to overlap with the broader M1261 multi-mutant set and is reported "
        "alongside M1261 in Supplementary Tables S4/S4c), ordered from highest to lowest ESM-MSR performance (mean of seeds 1-3). Whiskers show "
        "95% mutation-level bootstrap intervals (seeds resampled jointly with bootstrap draws for triplicate retrained "
        "models). Singles models score the single-mutant benchmarks (hollow markers: ProSST WT-view, "
        "ESM3-small-open Masked singles, ESM-MSR WT-view, "
        "Mutate Everything Stage 1, ThermoMPNN, SPURS single); multi-mutant models score M1261 (filled markers: "
        "ProSST Dual-view, ESM3-small-open Indep. masking, ESM-MSR Dual-view, Mutate Everything Stage 2, SPURS-multi; ThermoMPNN additive remains hollow; Rosetta Cartesian ΔΔG scaled "
        "by 1/2.94 throughout). ProteinMPNN uses N decoding orders for N mutations averaged across 3 stochastic decoding-order replicate seeds. "
        "SPURS uses the retrained model with trained adapter. Red open rings mark documented "
        "training overlap (GeoDDG-3D, ESM3ΔG; leak audit), with text indicating the most severe overlap tier and "
        "affected share (M = exact mutations, m = constituent singles, P = same protein, H = close homolog; secondary "
        "same-protein P shares >=10% are shown beneath M/m—on Ssym, GeoDDG-3D matches 342/684 direct mutations literally [M 50%] "
        "and all 342/684 exact-inverse mutations on those same proteins [P 50%], i.e. 100% direct+reverse overlap with S8754). "
        "Zero-shot ProSST uses unmasked scoring; ESM3-small-open uses independent-masked true zero-shot scoring "
        "(per_res_plddt = 1.0, calibration disabled).\n"
    ),
    'figure3_panel_b.txt': (
        "Figure 3, Panel b — MegaScale test and held-out cross-model generalization benchmarks (MegaScale test, MGnify, Rocklin Designs, ProteinGym, Domainome)\n"
        "=======================================================================================================================================================\n\n"
        "Per-domain / per-WT / per-assay Spearman's rho across the Homology-Restricted MegaScale test set and four non-homologous external benchmark suites "
        "(excluding every scaffold/assay/domain homologous to the Homology-Restricted MegaScale training libraries under the four-part sequence + structure homology "
        "filter: MMseqs2 E-value <= 1e-3, BLOSUM62 identity > 0.40 over the shorter sequence, Foldseek E-value <= 1e-3, or Foldseek TM-score > 0.70): "
        "MegaScale test (33 held-out domains; 48,740 variants: 35,421 singles + 13,319 doubles; included here alongside ESM3ΔG—omitted from Figure 1 due to 41% "
        "strong-homolog overlap with its MGnify Stability training set—to show ESM3ΔG's overlap context directly), MGnify average (5,505 held-out WTs with >= 10 "
        "measured variants), Rocklin Designs average (618 held-out WTs with >= 10 measured variants), ProteinGym average (176 held-out assays across 162 unique "
        "(UniProt_ID, Selection Type) units using the official ProteinGym 3-level category hierarchy; 41 homologous assays excluded; zero length-based exclusions; "
        "full 176/176 coverage for every compared model), and Domainome average (436 held-out domains; 86 homologous domains excluded). Replicates are averaged for "
        "3-seed retrained transfer models, 3-iteration Rosetta Cartesian ΔΔG (MegaScale test, Rocklin Designs, and ProteinGym singles; not run on MGnify or Domainome), "
        "and ProteinMPNN's 3 stochastic decoding-order replicate seeds (N decoding orders for N mutations). Multi-mutant versions score MegaScale test doubles, MGnify, "
        "Rocklin Designs, and ProteinGym multi-mutant assays (ESM-MSR Dual-view combined head at sigma = 0.5 and sigma = 1.0, SPURS-multi, ThermoMPNN-D, Mutate Everything "
        "Stage 1 on singles + Stage 2 on multi-mutants across 100% of held-out MGnify and Rocklin WTs (seeds 1-3), ProSST "
        "Dual-view on MGnify [5,457 of 5,505 held-out scaffolds with >= 10 Dual-view variants pending full single-only scaffold completion] and Rocklin Designs [100%], "
        "and ESM3-small-open independent-masked true zero-shot scoring with per_res_plddt = 1.0 and calibration disabled); ProSST uses its canonical WT-view additive "
        "readout on MegaScale test, ProteinGym, and Domainome (hollow markers); singles versions score MegaScale test singles, ProteinGym singles assays, and Domainome "
        "(hollow markers on Domainome for two-version models). Whiskers show 95% joint scaffold/unit/domain x replicate bootstrap intervals (B = 10,000); because per-WT "
        "Spearman's rho is invariant to monotonic observation links, no Tobit link is required (see supplementary figure _mgnify_rocklin_tobit_all_models for "
        "cross-scaffold pooled comparisons with and without the Tobit link). Red open rings indicate documented training overlap for ESM3ΔG ('H 41%' on MegaScale test; "
        "'M 3%, P 100%' on MGnify [2.50% exact mutant sequences and 99.67% exact WT scaffolds in ESM3ΔG's 960,216-sequence training split]; 'H 1%' on Rocklin Designs "
        "[0% exact sequences/WTs, 1.24% strong homologs, co-assayed in the same cDNA-display proteolysis batch]; 'H 2%' on ProteinGym).\n"
    ),
    'figure3_panel_c.txt': (
        "Figure 3, Panel c — ProteinGym per-assay delta-rho by functional property across sigma = 0.25, 0.5, 0.75, and 1.0\n"
        "==================================================================================================================\n\n"
        "Per-assay Spearman's rho change (delta-rho = rho(ESM-MSR, sigma) - rho(ESM3-small-open, unmasked)) across "
        "the five ProteinGym coarse functional categories (Stability, Expression / abundance, Activity, Binding, Organismal fitness) "
        "comparing ESM-MSR at sigma = 0.25, 0.5, 0.75, and 1.0 against unmasked ESM3-small-open (per_res_plddt = 1.0, "
        "calibration disabled; matching ESM-MSR's unmasked inference), using the deployed readout (Dual-view combined "
        "head on multi-mutant assays, WT-view on single-mutant assays). Each dot represents one assay; thin grey 'x' "
        "markers show assays homologous to the training set (plotted for completeness but excluded from boxes, medians, "
        "means, header counts, and p-values). Boxes show the interquartile range (IQR), thick horizontal lines show "
        "medians, and thin horizontal lines show UniProt-grouped means. Significance markers below the x-ticks "
        "(with a shared bracket over sigma = 0.25-1.0 for Stability) indicate two-sided uncorrected joint "
        "(UniProt_ID, Selection Type) x replicate bootstrap tests (B = 10,000) of H0: mean delta-rho = 0 "
        "(* p < 0.05, ** p < 1e-2, *** p < 1e-3, **** p < 1e-4, ns p >= 0.05; see figure3c_proteingym_sigma_pvalues.csv "
        "for exact uncorrected and Holm-Bonferroni adjusted two-sided and one-sided p-values, plus sigma = 1.0 vs sigma = 0.5 "
        "comparisons).\n"
    ),
    'figure3_panel_d.txt': (
        "Figure 3, Panel d — External thermostability versus non-stability ProteinGym continuous 2-way Pareto frontier (clean models only)\n"
        "=================================================================================================================================\n\n"
        "Trade-off between pooled external thermostability accuracy (horizontal axis) and non-stability functional/expression fitness on held-out "
        "ProteinGym (vertical axis) across all 9 clean canonical single models (no external thermostability training leakage; GeoDDG-3D, ESM3ΔG, "
        "ESMtherm, IFUM, DDGemb, and DDMut excluded), ESM-MSR σ = 0, and ESM3-large (136/139 non-stability ProteinGym assays, 10,123/10,123 external "
        "thermostability), together with all C(9, 2) = 36 clean 2-way linear ensembles (1 - w) * A + w * B swept over w in [0, 1].\n\n"
        "Filled vs. Hollow Single-Model Markers:\n"
        "- Filled markers show each model's multi-mutant-capable readout (singles-trained on the 9 single-mutant external ΔΔG sets and 121 "
        "single-mutant non-stability ProteinGym assays; multi-mutant / dual-view readouts on PTMUL, PTMUL-D, M1261, and the 18 multi-mutant non-stability ProteinGym "
        "assays, including ProSST Dual-view shown as the filled purple marker for comparison).\n"
        "- Hollow markers show each model's pure additive counterpart (WT-view / singles-summed everywhere, including PTMUL, PTMUL-D, M1261, and the 18 multi-mutant "
        "non-stability ProteinGym assays; ProSST published WT-view). Additive markers are not annotated separately and are connected by a thin matching "
        "line to their multi-mutant counterpart whenever separated. Because canonical ProSST WT-view strictly Pareto-dominates ProSST Dual-view on "
        "both axes, canonical ProSST WT-view is used for the single-model Pareto frontier and all 2-way ensembles.\n\n"
        "Axes & Evaluation Protocols:\n"
        "- Horizontal axis (External thermostability): Pooled and mean-deduplicated Spearman's rho across all 12 experimental ΔΔG (kcal/mol) datasets "
        "reported in the SI (9 single-mutant sets: Ssym, S461, S669, K2369, K3822, S783, S2648, Q3421, S8754; 3 multi-mutant sets: PTMUL, PTMUL-D, M1261; "
        "26,322 raw rows collapsed by canonical (PDB_chain, sorted-mutation) key to n = 10,123 unique variants [8,726 singles + 1,397 multi-mutants] across "
        "444 protein clusters, averaging experimental ΔΔG labels and per-seed predictions across duplicate entries; ΔT_m set S571 in deg C is excluded). "
        "Rosetta is scaled by 1/2.94 (REU -> kcal/mol). Error bars at representative 50/50 anchors show 95% joint [cluster x seed] bootstrap CIs "
        "(B = 10,000).\n"
        "- Vertical axis (Non-stability ProteinGym): 4-category macro-average Spearman's rho across all 139 unseen non-stability ProteinGym assays "
        "(125 unique (UniProt_ID, Selection Type) units under the four-part sequence + structure homology filter: Expression [18 assays], Activity "
        "[38], Binding [13], Organismal fitness [70]; all 37 held-out Stability assays excluded). Error bars at representative 50/50 anchors show "
        "95% joint category-stratified [(UniProt_ID, Selection Type) x seed] bootstrap CIs (B = 10,000).\n\n"
        "Continuous 2-Way Linear Interpolation & Val-SD Standardization:\n"
        "- Every model (zero-shot and stability-supervised alike) is rescaled via out-of-sample mean/SD matching fitted strictly on the "
        "Homology-Restricted MegaScale validation set (23 domains; uncensored singles for single-only ProteinGym assays, uncensored singles + "
        "doubles for multi-mutant assays and pooled external thermostability):\n"
        "    pred_cal = (sigma_y_val / sigma_m_val) * (pred - mu_m_val) + mu_y_val\n"
        "  with 100% variant fallback when a constituent is missing on a variant (preventing missing-variant selection bias for Rosetta).\n"
        "- Because Spearman's rho is invariant to positive linear rescaling, sweeping the scalar weight w in [0, 1] for each 2-model blend "
        "(1 - w) * pred_{i,s_i} + w * pred_{j,s_j} (averaged across replicate seed pairs) traces a scale-invariant continuous Pareto frontier "
        "across all 36 clean pairs.\n\n"
        "Continuous 2-Way Pareto Frontier (4 of 36 clean pairs; 100% include ESM-MSR at sigma = 0.5 or 1.0):\n"
        "- MSA-free (crimson curves): ProSST <-> ESM-MSR sigma = 0.5 (w = 0.44-0.56; Thermo 0.5387-0.5555, NonStab 0.4931-0.4906) and "
        "ProSST <-> ESM-MSR (w = 0.40-0.88; Thermo 0.5772-0.6457, NonStab 0.4899-0.4487), strictly dominating ProSST <-> Mutate Everything "
        "and ESM3-small-open <-> Mutate Everything across the entire weight range.\n"
        "- With MSA (green curves): ESM-MSR sigma = 0.5 <-> Mutate Everything (w = 0.50-0.66; Thermo 0.6469-0.6549, NonStab 0.4471-0.4354) "
        "and ESM-MSR <-> Mutate Everything (w = 0.32-0.48 [tied at w = 0.50]; Thermo 0.6726-0.6760, NonStab 0.4347-0.4320).\n"
    ),

    # -------------------------------------------------------------------------
    # Main-Text Figure 4 (a, b, c, d, e, f, g)
    # -------------------------------------------------------------------------
    'figure4_panel_a.txt': (
        "Figure 4, Panel a — Per-property rectified stability gain at k = 96 (ASA x hydrophobicity)\n"
        "=========================================================================================\n\n"
        "Rectified stability gain at top k = 96 single-mutant picks per Homology-Restricted MegaScale test domain "
        "(33 domains with structural/hydrophobicity features; 35,295 single mutants; single-mutant readouts: "
        "ProSST WT-view, ProteinMPNN One-shot [3 stochastic decoding-order replicate seeds], ESM3-small-open Masked singles, "
        "ESM-MSR σ = 0.5 WT-view, ESM-MSR WT-view, Mutate Everything Stage 1, ThermoMPNN, SPURS, GeoDDG-3D, Rosetta), stratified into four quadrants "
        "by hydrophobicity change (delta-hydrophobicity <= 0 vs > 0) and relative solvent-accessible surface area "
        "(relative ASA <= 0.5 vs > 0.5). Rectified gain is defined as sum max(ΔΔG, 0) over every pick regardless of "
        "predicted sign. Boxes show the interquartile range with thick dark median bars; dots show individual "
        "domains; thin darker colored horizontal bars with matching vertical 95% bootstrap CI whiskers (B = 10,000) and "
        "numerical labels show means over domains; dashed horizontal lines mark oracle medians. The bottom strip ('Picks (%)') shows "
        "the percentage of each model's top-96 picks falling into each biophysical quadrant.\n"
    ),
    'figure4_panel_b.txt': (
        "Figure 4, Panel b — Homology-Restricted MegaScale single-mutant screening hit rate\n"
        "==================================================================================\n\n"
        "Single-mutant screening stabilizing hit rate (fraction of top-K picks with measured ΔΔG > 0.5 kcal/mol) on the "
        "Homology-Restricted MegaScale test set excluding mutations to cysteine (33 proteins; single-mutant readouts: "
        "ProSST WT-view, ProteinMPNN One-shot [3 stochastic decoding-order replicate seeds], ESM3-small-open Masked singles, "
        "ESM-MSR σ = 0.5 WT-view, ESM-MSR WT-view, Mutate Everything Stage 1, ThermoMPNN, SPURS, GeoDDG-3D, Rosetta), evaluated across screening "
        "budgets K from 1 to 100 variants per protein. Shaded grey band indicates the 95% bootstrap confidence interval "
        "(B = 10,000) for ESM-MSR WT-view only; dotted black and dashed red lines indicate oracle and random selection.\n"
    ),
    'figure4_panel_c.txt': (
        "Figure 4, Panel c — Homology-Restricted MegaScale single-mutant hit recovery probability\n"
        "========================================================================================\n\n"
        "Probability of finding at least one stabilizing hit (measured ΔΔG > 0.5 kcal/mol) among the top-K single-mutant "
        "picks on the Homology-Restricted MegaScale test set excluding mutations to cysteine (33 proteins; same models and "
        "budgets K = 1..100 as Panel b). Shaded grey band indicates the 95% bootstrap confidence interval (B = 10,000) for "
        "ESM-MSR WT-view only; dotted black and dashed red lines indicate oracle and random selection.\n"
    ),
    'figure4_panel_d.txt': (
        "Figure 4, Panel d — Held-out Domainome single-mutant screening hit rate\n"
        "=======================================================================\n\n"
        "Single-mutant screening hit rate (fraction of top-K picks with measured abundance greater than wild type) on "
        "held-out Domainome proteins (436 proteins; single-mutant readouts including ProteinMPNN One-shot and "
        "ESM3-small-open Masked singles), evaluated across screening budgets K from 1 to 100 variants per protein. "
        "Shaded grey band indicates the 95% bootstrap confidence interval (B = 10,000) for ESM-MSR WT-view only; dotted "
        "black and dashed red lines indicate oracle and random selection.\n"
    ),
    'figure4_panel_e.txt': (
        "Figure 4, Panel e — Held-out Domainome single-mutant hit recovery probability\n"
        "=============================================================================\n\n"
        "Probability of finding at least one abundance-improving hit (measured abundance greater than wild type) among the "
        "top-K single-mutant picks on held-out Domainome proteins (436 proteins; same models and budgets K = 1..100 as "
        "Panel d). Shaded grey band indicates the 95% bootstrap confidence interval (B = 10,000) for ESM-MSR WT-view only; "
        "dotted black and dashed red lines indicate oracle and random selection.\n"
    ),
    'figure4_panel_f.txt': (
        "Figure 4, Panel f — ProteinGym Activity preservation during stability-guided screening (all held-out assays)\n"
        "============================================================================================================\n\n"
        "Functional-damage curves across all 38 held-out ProteinGym Activity single-mutant assays (36 unique UniProt_IDs; "
        "single-mutant readouts including ProteinMPNN One-shot and ESM3-small-open Masked singles), evaluated across "
        "screening budgets K from 1 to 100 variants per assay. Vertical axis shows the fraction of the top-K "
        "stability-ranked picks that hurt activity (defined as measured activity more than 0.5 assay standard "
        "deviations below the measured wild type; lower is better). Shaded grey band indicates the 95% bootstrap "
        "confidence interval (B = 10,000) for ESM-MSR WT-view only; dashed red line indicates random selection. "
        "Companion statistical tests (figure4bcd_screening_pvalues.csv) collapse assays sharing a UniProt_ID before "
        "paired UniProt x replicate bootstrapping for consistency with Figure 3b/3c.\n"
    ),
    'figure4_panel_g.txt': (
        "Figure 4, Panel g — ProteinGym Activity preservation during stability-guided screening (held-out enzymes)\n"
        "=========================================================================================================\n\n"
        "Functional-damage curves restricted to the 16 held-out ProteinGym enzyme Activity single-mutant assays "
        "(16 unique UniProt_IDs; single-mutant readouts including ProteinMPNN One-shot and ESM3-small-open Masked "
        "singles), evaluated across screening budgets K from 1 to 100 variants per assay. Vertical axis shows the "
        "fraction of the top-K stability-ranked picks that hurt activity (defined as measured activity more than 0.5 "
        "assay standard deviations below the measured wild type; lower is better). Shaded grey band indicates the "
        "95% bootstrap confidence interval (B = 10,000) for ESM-MSR WT-view only; dashed red line indicates random "
        "selection.\n"
    ),
}


def write_all_annotations() -> Path:
    ann_dir = results_dir('main_text_figs') / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)
    pareto_clause = _pareto_frontier_clause()
    for fname, text in ANNOTATIONS.items():
        if '{PARETO_CLAUSE}' in text:
            text = text.replace('{PARETO_CLAUSE}', pareto_clause)
        atomic_write_text(ann_dir / fname, text)
    return ann_dir


def main() -> int:
    ann_dir = write_all_annotations()
    print(f'[main_figures:write_annotations] Wrote {len(ANNOTATIONS)} panel annotation files -> {ann_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
