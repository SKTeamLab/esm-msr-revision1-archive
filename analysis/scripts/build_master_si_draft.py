#!/usr/bin/env python3
"""Build modular labeled/captioned SI figure LaTeX fragments + compiled Master SI Draft PDF.

Generates inside ``analysis/results/00_supplementary_figs/si_draft/``:
  - ``figures/<slug>.tex``      : one self-contained modular figure fragment per SI figure,
                                  with semantic ``\\label{fig:si_<slug>}`` and cleaned LaTeX caption.
  - ``si_master_draft.tex``     : master draft combining all 63 SI figures + all SI tables
                                  (``../tables/table_S*.tex``) with toggleable draft label tags.
  - ``si_master_draft.pdf``     : compiled PDF (2-pass pdflatex; LOF + LOT + all figures & tables).
  - ``si_label_index.md``       : copy-pasteable cheat sheet of every ``\\ref{fig:si_...}`` and
                                  ``\\ref{tab:...}`` label, draft number, title, and source file.

Workflow:
  1. Point ``main.tex`` at ``si_master_draft`` via ``\\usepackage{xr-hyper}`` +
     ``\\externaldocument{si_master_draft}`` while drafting freely with semantic ``\\ref{...}``.
  2. When ready to freeze ordering to match first citation in ``main.tex``, run:
         python analysis/scripts/assemble_si.py path/to/main.tex --compile
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUPP_DIR = ROOT / 'analysis' / 'results' / '00_supplementary_figs'
ANN_DIR = SUPP_DIR / 'annotations'
TABLES_DIR = SUPP_DIR / 'tables'
OUT_DIR = SUPP_DIR / 'si_draft'
FIGS_OUT_DIR = OUT_DIR / 'figures'


@dataclass(frozen=True)
class FigSpec:
    section: str
    slug: str              # becomes \label{fig:si_<slug>} and figures/<slug>.tex
    rel_pdf: str           # relative to SUPP_DIR
    title: str
    ann_stem: str | None = None
    manual_caption: str | None = None
    note: str = ''         # optional note shown in si_label_index.md


# --------------------------------------------------------------------------------------
# Curated catalog of all 63 candidate SI figures grouped into 7 logical manuscript parts
# (Excludes legacy PNG-rendered tables supp_table2a_inventories / supp_table2b_overlap_matrix
#  which are superseded by LaTeX Table S7, and individual split_construction panels already
#  assembled into supp_figure1.pdf.)
# --------------------------------------------------------------------------------------
SI_FIGURES: list[FigSpec] = [
    # 1. Split Construction, Benchmark Composition & Coverage
    FigSpec(
        section='1. Split Construction, Benchmark Composition, and Coverage',
        slug='split_construction',
        rel_pdf='supp_figure1.pdf',
        title='Homology-Restricted MegaScale split construction and four-criterion global homology bounds',
        ann_stem='supp_figure1',
    ),
    FigSpec(
        section='1. Split Construction, Benchmark Composition, and Coverage',
        slug='holdout_filter',
        rel_pdf='holdout_filter.pdf',
        title='Four-criterion homology holdout filter across large-scale out-of-distribution benchmarks',
        manual_caption=(
            r'Fraction of proteins or assays removed from each large-scale external benchmark under the '
            r'four-criterion homology filter against the 172 Homology-Restricted MegaScale training libraries '
            r'(MMseqs2 $E \le 10^{-3}$, sequence identity $> 0.40$, Foldseek $E \le 10^{-3}$, or Foldseek TM-score $> 0.70$). '
            r'\textbf{a}, Percentage of each benchmark (ProteinGym $n=217$ assays, Domainome $n=522$ domains, '
            r'MGnify $n=180{,}367$ scaffolds, and Rocklin \textit{de novo} designs $n=1{,}000$) flagged by any criterion '
            r'(dark grey) and by each individual criterion. '
            r'\textbf{b}, Breakdown of removed proteins caught exclusively by a single criterion versus two or more criteria, '
            r'illustrating the necessity of combining sequence identity and structural Foldseek similarity (particularly on '
            r'MGnify scaffolds, where 61\% of removals are caught only by structure, and Rocklin designs, where 83\% are caught '
            r'only by local sequence identity).'
        ),
    ),
    FigSpec(
        section='1. Split Construction, Benchmark Composition, and Coverage',
        slug='mega_splits_best_partner',
        rel_pdf='_mega_splits_best_partner.pdf',
        title='Canonical MegaScale split cross-set sequence and structural similarity',
        ann_stem='_mega_splits_best_partner',
    ),
    FigSpec(
        section='1. Split Construction, Benchmark Composition, and Coverage',
        slug='mega_clean_vs_homologous',
        rel_pdf='split_construction/mega_clean_vs_homologous_test.pdf',
        title='Canonical MegaScale test domains stratified into homologous versus homology-clean subsets',
        ann_stem='mega_clean_vs_homologous_test',
    ),
    FigSpec(
        section='1. Split Construction, Benchmark Composition, and Coverage',
        slug='sequence_length_overview',
        rel_pdf='supp_figure6.pdf',
        title=r'Structure C$\alpha$ sequence-length distributions across all 16 evaluation datasets (overview)',
        ann_stem='supp_figure6',
        note='Alternate overview version of fig:si_sequence_length_distributions',
    ),
    FigSpec(
        section='1. Split Construction, Benchmark Composition, and Coverage',
        slug='sequence_length_distributions',
        rel_pdf='_sequence_length_distributions.pdf',
        title='Benchmark structure sequence-length distributions across all 16 datasets',
        ann_stem='_sequence_length_distributions',
        note='Companion to fig:si_msa_depth_distributions',
    ),
    FigSpec(
        section='1. Split Construction, Benchmark Composition, and Coverage',
        slug='msa_depth_distributions',
        rel_pdf='_msa_depth_distributions.pdf',
        title='Benchmark multiple sequence alignment (MSA) depth distributions across all 16 datasets',
        ann_stem='_msa_depth_distributions',
    ),
    FigSpec(
        section='1. Split Construction, Benchmark Composition, and Coverage',
        slug='thermostability_composition_and_ddg',
        rel_pdf='_thermostability_composition_and_ddg.pdf',
        title=r'Physicochemical mutation composition and experimental $\Delta\Delta G$ distributions across external thermostability benchmarks',
        ann_stem='_thermostability_composition_and_ddg',
    ),
    FigSpec(
        section='1. Split Construction, Benchmark Composition, and Coverage',
        slug='thermostability_composition_physicochem',
        rel_pdf='_thermostability_composition_physicochem.pdf',
        title='Physicochemical mutation composition across the 8 curated external thermostability benchmarks',
        ann_stem='_thermostability_composition_physicochem',
        note='Compact physicochemical-only subset of fig:si_thermostability_composition_and_ddg',
    ),

    # 2. Tobit Observation Link, Assay Floor & Range-Tagged Calibration
    FigSpec(
        section='2. Tobit Observation Link, Assay Floor, and Range-Tagged Calibration',
        slug='tobit_floor_calibration',
        rel_pdf='_tobit_floor_calibration.pdf',
        title='Empirical calibration of the ESM-MSR Tobit unfolded-state measurement floor',
        ann_stem='_tobit_floor_calibration',
    ),
    FigSpec(
        section='2. Tobit Observation Link, Assay Floor, and Range-Tagged Calibration',
        slug='tobit_floor_link_test',
        rel_pdf='tobit_floor_link.pdf',
        title='Unfolded-state floor saturation and default Tobit observation link on MegaScale test doubles',
        manual_caption=(
            r'Unfolded-state floor saturation in MegaScale cDNA proteolysis and the default ESM-MSR Tobit observation link '
            r'on the Homology-Restricted test split. '
            r'\textbf{a}, Structurally distant double mutants ($\mathrm{C}\beta\text{--}\mathrm{C}\beta > 8\,\text{\AA}$, $n=1{,}891$), '
            r'where direct physical coupling is minimal, isolate the assay measurement floor: observed $\Delta G_{AB}$ follows $y=x$ '
            r'for folded variants ($\Delta G_{\mathrm{add}} > 1$ kcal/mol) but flattens onto a noisy unfolded floor as $\Delta G_{\mathrm{add}}$ '
            r"drops below $0$. Under ESM-MSR's noisy-floor Tobit likelihood $Y=\max(X,F)$ with $\sigma_y=0.28$, $\mu_f=-0.14$, and "
            r'$\sigma_f=0.50$ kcal/mol ($\theta=\sqrt{\sigma_y^2+\sigma_f^2}=0.573$), the closed-form expected-reading map '
            r'$h_{\mathrm{Tobit}}(z)=z\Phi(a)+\mu_f\Phi(-a)+\theta\phi(a)$ ($a=(z-\mu_f)/\theta$; solid black) reproduces the empirical median '
            r'(dark red) across the transition (alternative wide/deep Tobit floors and analytical softplus shown for comparison). '
            r'\textbf{b}, Across all $n=12{,}455$ test doubles, subtracting $\Delta G_{\mathrm{add}}$ converts floor saturation into '
            r'large apparent positive epistasis ($\delta\Delta\Delta G \approx -\Delta G_{\mathrm{add}}$ for $\Delta G_{\mathrm{add}} < 0$), '
            r'closely tracked by $h_{\mathrm{Tobit}}(x)-x$.'
        ),
        note='Older standalone floor-link plot (test split); see also fig:si_tobit_floor_calibration',
    ),
    FigSpec(
        section='2. Tobit Observation Link, Assay Floor, and Range-Tagged Calibration',
        slug='tobit_floor_link_train',
        rel_pdf='tobit_floor_link_train.pdf',
        title='Unfolded-state floor saturation and default Tobit observation link on MegaScale training doubles',
        manual_caption=(
            r'Same analysis as Supplementary Fig.~\ref{fig:si_tobit_floor_link_test} evaluated on the Homology-Restricted '
            r'MegaScale training split. '
            r'\textbf{a}, Structurally distant double mutants ($\mathrm{C}\beta\text{--}\mathrm{C}\beta > 8\,\text{\AA}$, $n=14{,}315$) '
            r'comparing observed $\Delta G_{AB}$ against additive $\Delta G_{\mathrm{add}}$ alongside the default Tobit expected-reading '
            r'curve ($\sigma_y=0.28$, $\mu_f=-0.14$, $\sigma_f=0.50$ kcal/mol) and empirical median/IQR. '
            r'\textbf{b}, Apparent floor-saturation epistasis across all $n=49{,}342$ training double mutants.'
        ),
    ),
    FigSpec(
        section='2. Tobit Observation Link, Assay Floor, and Range-Tagged Calibration',
        slug='tobit_floor_link_val',
        rel_pdf='tobit_floor_link_val.pdf',
        title='Unfolded-state floor saturation and default Tobit observation link on MegaScale validation doubles',
        manual_caption=(
            r'Same analysis as Supplementary Fig.~\ref{fig:si_tobit_floor_link_test} evaluated on the Homology-Restricted '
            r'MegaScale validation split. '
            r'\textbf{a}, Structurally distant double mutants ($\mathrm{C}\beta\text{--}\mathrm{C}\beta > 8\,\text{\AA}$, $n=1{,}443$). '
            r'\textbf{b}, Apparent floor-saturation epistasis across all $n=8{,}494$ validation double mutants.'
        ),
    ),
    FigSpec(
        section='2. Tobit Observation Link, Assay Floor, and Range-Tagged Calibration',
        slug='floor_compression_curves',
        rel_pdf='_floor_compression_curves.pdf',
        title='Assay floor-compression epistasis curves across models',
        ann_stem='_floor_compression_curves',
    ),
    FigSpec(
        section='2. Tobit Observation Link, Assay Floor, and Range-Tagged Calibration',
        slug='floor_compression_vs_survivorship',
        rel_pdf='_floor_compression_vs_survivorship.pdf',
        title='Separating active assay-floor compression from survivorship bias across MegaScale test doubles',
        ann_stem='_floor_compression_vs_survivorship',
    ),
    FigSpec(
        section='2. Tobit Observation Link, Assay Floor, and Range-Tagged Calibration',
        slug='range_tagged_distributions',
        rel_pdf='_range_tagged_distributions.pdf',
        title='Predicted stability distributions on lower- and upper-bounded range-tagged MegaScale test variants',
        ann_stem='_range_tagged_distributions',
    ),
    FigSpec(
        section='2. Tobit Observation Link, Assay Floor, and Range-Tagged Calibration',
        slug='tobit_baselines_range_tagged',
        rel_pdf='_tobit_baselines_range_tagged.pdf',
        title='Lower-bounded range-tagged MegaScale stability under original/MSE versus Tobit NLL retraining',
        ann_stem='_tobit_baselines_range_tagged',
    ),
    FigSpec(
        section='2. Tobit Observation Link, Assay Floor, and Range-Tagged Calibration',
        slug='tobit_baselines_thermostability',
        rel_pdf='_tobit_baselines_thermostability.pdf',
        title='Original/MSE versus Tobit NLL retrained transfer models on external thermostability benchmarks',
        manual_caption=(
            r"Retraining all four transfer-learning stability families (ESM-MSR, Mutate Everything, ThermoMPNN/-D, SPURS) with ESM-MSR's "
            r'noisy-floor Tobit NLL ($\sigma_y=0.28$, $\mu_f=-0.14$, $\sigma_f=0.50$ kcal/mol, including range-tagged MegaScale training rows) '
            r'versus each model\textquotesingle s non-Tobit loss (canonical naive MSE without ListMLE rank loss for ESM-MSR; Huber for Mutate Everything; '
            r'MSE for ThermoMPNN and SPURS), evaluated on the pooled, mean-deduplicated 12-set external thermostability benchmark '
            r'($n=10{,}123$ unique variants [8,652 singles + 1,471 multi-mutants] across 444 protein clusters; 3/3 seeds per model; '
            r'deployed singles/multi views; joint cluster $\times$ seed paired bootstrap; green bold brackets denote significant improvement with 95\% CI excluding 0). '
            r'\textbf{a}, Full pooled RMSE across all $n=10{,}123$ variants (kcal/mol; lower is better). '
            r'\textbf{b}, Strongly destabilizing RMSE ($\Delta\Delta G < -2$ kcal/mol, $n=2{,}436$; lower is better), where Tobit NLL significantly reduces tail error across all four families while ESM-MSR achieves the lowest error. '
            r"\textbf{c}, Full pooled Spearman's $\rho$ across all $n=10{,}123$ variants. "
            r"\textbf{d}, Strongly destabilizing Spearman's $\rho$ ($\Delta\Delta G < -2$ kcal/mol, $n=2{,}436$), showing improved tail ranking across retrained baselines while ESM-MSR remains highest overall."
        ),
    ),

    # 3. MegaScale Performance, Scatters & Epistasis Analysis
    FigSpec(
        section='3. MegaScale Performance, Scatter Diagnostics, and Epistasis Analysis',
        slug='doubles_on_singles',
        rel_pdf='supp_figure3.pdf',
        title='Effect of double-mutant training on single-mutant ranking in Homology-Restricted MegaScale',
        ann_stem='supp_figure3',
    ),
    FigSpec(
        section='3. MegaScale Performance, Scatter Diagnostics, and Epistasis Analysis',
        slug='backbone_and_origin',
        rel_pdf='_backbone_and_origin.pdf',
        title=r'MegaScale test performance stratified by backbone stability and domain origin (natural vs.\ de novo)',
        manual_caption=(
            r"Homology-Restricted MegaScale test performance (mean Spearman's $\rho$, $n=48{,}740$; 3-seed means for retrained "
            r'models; red whiskers: 95\% joint domain $\times$ seed bootstrap CIs) stratified by experimental library design and protein origin. '
            r'\textbf{a}, Native wild-type backbones (hatched; $n=40{,}866$ across 30 libraries) versus destabilized background libraries '
            r'(solid; $n=7{,}874$ across 7 libraries), with horizontal black bars marking overall mean $\rho$. '
            r'\textbf{b}, Natural protein domains (hatched; $n=37{,}542$ across 20 domains) versus synthetic/\textit{de novo} designs '
            r'(solid; $n=11{,}198$ across 13 domains). ESM-MSR maintains the highest accuracy on both natural ($\rho=0.85$) and '
            r'\textit{de novo} ($\rho=0.81$) domains, whereas zero-shot models degrade sharply on \textit{de novo} designs.'
        ),
    ),
    FigSpec(
        section='3. MegaScale Performance, Scatter Diagnostics, and Epistasis Analysis',
        slug='megascale_singles_scatters',
        rel_pdf='_megascale_singles_scatters.pdf',
        title=r'Predicted versus experimental $\Delta\Delta G$ scatter plots across models on MegaScale test single mutants',
        ann_stem='_megascale_singles_scatters',
    ),
    FigSpec(
        section='3. MegaScale Performance, Scatter Diagnostics, and Epistasis Analysis',
        slug='megascale_doubles_scatters',
        rel_pdf='_megascale_doubles_scatters.pdf',
        title=r'Predicted versus experimental $\Delta\Delta G$ scatter plots across models on MegaScale test double mutants',
        ann_stem='_megascale_doubles_scatters',
    ),
    FigSpec(
        section='3. MegaScale Performance, Scatter Diagnostics, and Epistasis Analysis',
        slug='megascale_dG_additive_vs_dddG',
        rel_pdf='_megascale_dG_additive_vs_dddG.pdf',
        title=r'Experimental epistasis ($\delta\Delta\Delta G$) versus additive stability ($\Delta G_{\mathrm{add}}$) across MegaScale test doubles',
        ann_stem='_megascale_dG_additive_vs_dddG',
    ),
    FigSpec(
        section='3. MegaScale Performance, Scatter Diagnostics, and Epistasis Analysis',
        slug='megascale_epistasis_scatters',
        rel_pdf='_megascale_epistasis_scatters.pdf',
        title='Predicted versus experimental epistasis scatter plots on all MegaScale test doubles',
        ann_stem='_megascale_epistasis_scatters',
    ),
    FigSpec(
        section='3. MegaScale Performance, Scatter Diagnostics, and Epistasis Analysis',
        slug='megascale_epistasis_scatters_gt0',
        rel_pdf='_megascale_epistasis_scatters_gt0.pdf',
        title=r'Predicted versus experimental epistasis scatter plots on unsaturated MegaScale test doubles ($\Delta G_{\mathrm{add}} > 0$)',
        ann_stem='_megascale_epistasis_scatters_gt0',
    ),
    FigSpec(
        section='3. MegaScale Performance, Scatter Diagnostics, and Epistasis Analysis',
        slug='masking_strategies',
        rel_pdf='supp_figure4.pdf',
        title='Masking strategy comparison on MegaScale test double mutants',
        ann_stem='supp_figure4',
    ),
    FigSpec(
        section='3. MegaScale Performance, Scatter Diagnostics, and Epistasis Analysis',
        slug='epistasis_ablations',
        rel_pdf='supp_figure5.pdf',
        title='ESM-MSR ablations across the five pooled epistasis levels',
        ann_stem='supp_figure5',
    ),
    FigSpec(
        section='3. MegaScale Performance, Scatter Diagnostics, and Epistasis Analysis',
        slug='epistasis_cross_vs_within',
        rel_pdf='fig5a_epistasis_levels_bars_test_p0.pdf',
        title='Epistasis hierarchy under deployed cross-view versus within-model definitions',
        ann_stem='fig5a_epistasis_levels_bars_test_p0',
    ),
    FigSpec(
        section='3. MegaScale Performance, Scatter Diagnostics, and Epistasis Analysis',
        slug='epi_rmse_bars',
        rel_pdf='_epi_rmse_bars.pdf',
        title='Epistasis RMSE across models on all and unsaturated MegaScale test double mutants',
        manual_caption=(
            r'Root-mean-square error (RMSE, kcal/mol; lower is better) of predicted epistasis '
            r'($\widehat{\delta\Delta\Delta G} = \hat{y}_{AB} - \hat{y}_A - \hat{y}_B$; deployed dual-view minus WT-view singles '
            r'for ESM-MSR and zero-shot models, direct multi-mutant head minus single-mutant head for transfer baselines) across '
            r'all $n=12{,}455$ Homology-Restricted MegaScale test doubles with both constituent singles measured across 13 domains '
            r'(hatched) and the unsaturated subset with $\Delta G_{\mathrm{add}} > 0$ kcal/mol ($n=7{,}405$; solid). '
            r'Red whiskers show 95\% joint domain $\times$ seed bootstrap CIs. ESM-MSR achieves the lowest epistasis error '
            r'both overall ($0.79$ kcal/mol) and on unsaturated doubles ($0.55$ kcal/mol).'
        ),
    ),
    FigSpec(
        section='3. MegaScale Performance, Scatter Diagnostics, and Epistasis Analysis',
        slug='epi_mcc',
        rel_pdf='_epi_mcc.pdf',
        title='Epistasis sign classification (Matthews correlation coefficient) across models',
        ann_stem='_epi_mcc',
    ),
    FigSpec(
        section='3. MegaScale Performance, Scatter Diagnostics, and Epistasis Analysis',
        slug='epi_pos_neg',
        rel_pdf='_epi_pos_neg.pdf',
        title='Positive versus negative saturation-subtracted epistasis across MegaScale test scaffolds',
        ann_stem='_epi_pos_neg',
    ),
    FigSpec(
        section='3. MegaScale Performance, Scatter Diagnostics, and Epistasis Analysis',
        slug='epi_stab_destab_pooled',
        rel_pdf='_epi_stab_destab_pooled.pdf',
        title='Pooled stabilizing double-mutant and raw epistasis-sign classification on MegaScale test doubles',
        ann_stem='_epi_stab_destab_pooled',
    ),
    FigSpec(
        section='3. MegaScale Performance, Scatter Diagnostics, and Epistasis Analysis',
        slug='stab_double_grouped_rho',
        rel_pdf='_stab_double_grouped_rho.pdf',
        title=r"Per-scaffold Spearman's $\rho$ on stabilizing versus destabilizing MegaScale test double mutants",
        ann_stem='_stab_double_grouped_rho',
    ),
    FigSpec(
        section='3. MegaScale Performance, Scatter Diagnostics, and Epistasis Analysis',
        slug='epi_case_2l09',
        rel_pdf='_epi_case_1_specific_2L09_T5_E7.pdf',
        title='Epistasis decomposition case study: specific-interaction-dominated site pair (2L09 T5--E7)',
        ann_stem='_epi_case_1_specific_2L09_T5_E7',
    ),
    FigSpec(
        section='3. MegaScale Performance, Scatter Diagnostics, and Epistasis Analysis',
        slug='epi_case_3dkm',
        rel_pdf='_epi_case_2_global_3DKM_D21_K65.pdf',
        title='Epistasis decomposition case study: global diminishing-returns-dominated site pair (3DKM D21--K65)',
        ann_stem='_epi_case_2_global_3DKM_D21_K65',
    ),
    FigSpec(
        section='3. MegaScale Performance, Scatter Diagnostics, and Epistasis Analysis',
        slug='epi_case_3zgk',
        rel_pdf='_epi_case_3_median_3ZGK_E11_Y41.pdf',
        title='Epistasis decomposition case study: median-regime site pair (3ZGK E11--Y41)',
        ann_stem='_epi_case_3_median_3ZGK_E11_Y41',
    ),

    # 4. External Thermostability, Calibration & Robustness
    FigSpec(
        section='4. External Thermostability, Antisymmetry, and Robustness',
        slug='thermostability_rmse',
        rel_pdf='_thermostability_rmse.pdf',
        title='Raw prediction RMSE across MegaScale test and curated external thermostability benchmarks',
        manual_caption=(
            r'Raw (unrecalibrated) prediction RMSE (kcal/mol; lower is better) across the Homology-Restricted MegaScale test set '
            r'and nine curated external experimental thermostability benchmarks (Ssym, S461, K2369, S783, S2648, Q3421, S8754, M1261, '
            r'and PTMUL). Hollow markers indicate singles-trained model versions on single-mutant benchmarks; filled markers indicate '
            r'doubles-trained versions on MegaScale test, M1261, and PTMUL (3-seed means for retrained models; whiskers show 95\% '
            r'bootstrap CIs). Red rings mark documented training-set overlap for GeoDDG-3D and ESM3$\Delta G$ with percentage of '
            r'affected variants annotated below each ring (M: exact mutation, m: constituent single, P: same protein, H: close homolog). '
            r'Zero-shot ESM3-small-open outputs uncalibrated log-odds (RMSE $\approx 4.3\text{--}10.8$), whereas transfer-learned '
            r'ESM-MSR achieves the lowest clean RMSE on nearly every external benchmark.'
        ),
    ),
    FigSpec(
        section='4. External Thermostability, Antisymmetry, and Robustness',
        slug='ssym_antisymmetry',
        rel_pdf='_ssym_antisymmetry_bias.pdf',
        title='Direct--reverse thermodynamic antisymmetry and bias across models on Ssym',
        manual_caption=(
            r'Thermodynamic antisymmetry evaluation across the 342 direct--reverse mutation pairs ($n=684$) of the Ssym benchmark. '
            r'\textbf{a}, Direct--reverse Pearson correlation $r(\Delta\Delta G_{\mathrm{dir}}, \Delta\Delta G_{\mathrm{rev}})$ '
            r'(dashed line: ideal antisymmetry $r=-1.0$). For ESM-MSR, hatched bars show WT-view single-pass scoring ($r=-0.83$) '
            r'and solid bars show symmetric Dual-view scoring ($r=-0.90$), improving antisymmetry over all clean single-structure '
            r'comparators. '
            r'\textbf{b}, Mean antisymmetry bias $\langle\delta\rangle = \mathrm{mean}(\Delta\Delta G_{\mathrm{dir}}+\Delta\Delta G_{\mathrm{rev}})/2$ '
            r'(kcal/mol, or raw log-odds for uncalibrated zero-shot ProSST and ESM3-small-open; ideal $\langle\delta\rangle=0$). '
            r"Dual-view scoring reduces ESM-MSR's bias by more than half ($-0.22 \to -0.09$ kcal/mol). Red whiskers show 95\% "
            r'paired mutation-pair $\times$ seed bootstrap CIs; GeoDDG-3D$^*$ has 50\% exact-mutation and 50\% same-protein overlap with Ssym.'
        ),
    ),
    FigSpec(
        section='4. External Thermostability, Antisymmetry, and Robustness',
        slug='thermo_protein_clusters',
        rel_pdf='_fig3a_thermostability_protein_clusters.pdf',
        title='Protein-cluster bootstrap sensitivity analysis for external thermostability benchmarks',
        ann_stem='_fig3a_thermostability_protein_clusters',
    ),
    FigSpec(
        section='4. External Thermostability, Antisymmetry, and Robustness',
        slug='thermo_wrho',
        rel_pdf='_fig3a_thermostability_wrho.pdf',
        title=r"Per-protein log-weighted Spearman's rank correlation ($w\rho$) across external thermostability benchmarks",
        ann_stem='_fig3a_thermostability_wrho',
    ),
    FigSpec(
        section='4. External Thermostability, Antisymmetry, and Robustness',
        slug='thermo_msa_depth',
        rel_pdf='_msa_depth_thermostability.pdf',
        title=r"External thermostability per-protein Spearman's $\rho$ versus MSA depth",
        ann_stem='_msa_depth_thermostability',
    ),
    FigSpec(
        section='4. External Thermostability, Antisymmetry, and Robustness',
        slug='thermo_seq_length',
        rel_pdf='_sequence_length_thermostability.pdf',
        title=r"External thermostability per-protein Spearman's $\rho$ versus sequence length",
        ann_stem='_sequence_length_thermostability',
    ),

    # 5. Held-Out OOD Benchmarks, Ensembling & Biophysical–Functional Pareto Frontier
    FigSpec(
        section='5. Held-Out OOD Generalization, Ensembling, and Pareto Frontiers',
        slug='ood_pooled_vs_per_domain',
        rel_pdf='_fig3b_pooled_vs_per_domain.pdf',
        title='Cross-model OOD generalization: pooled (raw and Tobit-linked) versus per-protein rankings',
        ann_stem='_fig3b_pooled_vs_per_domain',
    ),
    FigSpec(
        section='5. Held-Out OOD Generalization, Ensembling, and Pareto Frontiers',
        slug='mgnify_rocklin_tobit',
        rel_pdf='_mgnify_rocklin_tobit_all_models.pdf',
        title='Effect of applying the Tobit observation link across all models on held-out MGnify and Rocklin de novo designs',
        ann_stem='_mgnify_rocklin_tobit_all_models',
    ),
    FigSpec(
        section='5. Held-Out OOD Generalization, Ensembling, and Pareto Frontiers',
        slug='mgnify_rocklin_msa_depth',
        rel_pdf='_msa_depth_mgnify_rocklin.pdf',
        title='MSA-depth dependence of stability prediction on held-out Rocklin de novo and MGnify scaffolds',
        ann_stem='_msa_depth_mgnify_rocklin',
    ),
    FigSpec(
        section='5. Held-Out OOD Generalization, Ensembling, and Pareto Frontiers',
        slug='mgnify_epistasis',
        rel_pdf='_mgnify_epistasis_all_models.pdf',
        title='Additive versus direct double-mutant ranking and measured epistasis on held-out MGnify stability',
        ann_stem='_mgnify_epistasis_all_models',
    ),
    FigSpec(
        section='5. Held-Out OOD Generalization, Ensembling, and Pareto Frontiers',
        slug='rocklin_epistasis',
        rel_pdf='_rocklin_epistasis_all_models.pdf',
        title='Additive versus direct multi-mutant ranking on held-out Rocklin de novo designs',
        ann_stem='_rocklin_epistasis_all_models',
    ),
    FigSpec(
        section='5. Held-Out OOD Generalization, Ensembling, and Pareto Frontiers',
        slug='rocklin_measured_epistasis',
        rel_pdf='_rocklin_measured_epistasis.pdf',
        title='Directly measured epistasis on held-out Rocklin de novo double mutants',
        ann_stem='_rocklin_measured_epistasis',
    ),
    FigSpec(
        section='5. Held-Out OOD Generalization, Ensembling, and Pareto Frontiers',
        slug='pgym_ours_vs_published',
        rel_pdf='pg_ours_vs_published.pdf',
        title='ProteinGym comparison of local zero-shot reproductions versus official published scores',
        ann_stem='pg_ours_vs_published',
    ),
    FigSpec(
        section='5. Held-Out OOD Generalization, Ensembling, and Pareto Frontiers',
        slug='sigma_bw_decomposition',
        rel_pdf='_sigma_bw_decomposition.pdf',
        title=r'Between-site versus within-site decomposition of the ESM-MSR LoRA-scale ($\sigma = 0 \to 1$) trajectory',
        ann_stem='_sigma_bw_decomposition',
    ),
    FigSpec(
        section='5. Held-Out OOD Generalization, Ensembling, and Pareto Frontiers',
        slug='pgym_pareto_biophys_vs_func',
        rel_pdf='_pgym_pareto_biophys_vs_func.pdf',
        title='ProteinGym biophysical versus functional Pareto frontier across 176 held-out assays',
        ann_stem='_pgym_pareto_biophys_vs_func',
    ),
    FigSpec(
        section='5. Held-Out OOD Generalization, Ensembling, and Pareto Frontiers',
        slug='pgym_all_2way_ensembles',
        rel_pdf='_pgym_all_published_2way_ensembles.pdf',
        title='Biophysical versus functional 2-way ensemble Pareto frontier across all published ProteinGym models',
        ann_stem='_pgym_all_published_2way_ensembles',
    ),
    FigSpec(
        section='5. Held-Out OOD Generalization, Ensembling, and Pareto Frontiers',
        slug='pareto_3obj',
        rel_pdf='_pareto_3obj_thermo_dom_func3.pdf',
        title='Three-objective pairwise Pareto slices across external thermostability, Domainome, and non-stability ProteinGym',
        ann_stem='_pareto_3obj_thermo_dom_func3',
    ),
    FigSpec(
        section='5. Held-Out OOD Generalization, Ensembling, and Pareto Frontiers',
        slug='pairwise_ensemble_heatmaps',
        rel_pdf='_pairwise_ensemble_heatmaps.pdf',
        title='Pairwise calibrated-ensemble heatmaps across six held-out benchmarks',
        ann_stem='_pairwise_ensemble_heatmaps',
    ),

    # 6. Practical Screening, Property Gain & Comprehensive Ablation Overviews
    FigSpec(
        section='6. Practical Library Screening, Property Gain, and Ablation Overviews',
        slug='megascale_ndcg96',
        rel_pdf='supp_figure2.pdf',
        title='Rectified NDCG@96 across models on Homology-Restricted MegaScale test domains',
        manual_caption=(
            r'Mean per-domain rectified NDCG@96 (relevance $\max(\Delta\Delta G, 0)$) across the Homology-Restricted '
            r'MegaScale test set for zero-shot models, MegaScale-retrained transfer models, and externally supervised comparators '
            r'(3-seed means for retrained models; whiskers: 95\% joint domain $\times$ seed bootstrap CIs). '
            r'Hatched bars show single mutants ($n=35{,}421$, 33 domains; singles-trained heads), solid bars show double mutants '
            r'($n=10{,}586$, 8 domains with $\ge 1$ stabilizing double; doubles-trained heads), and horizontal black bars show '
            r'overall NDCG@96 across all $n=48{,}740$ variants. ESM-MSR leads across singles ($0.59$), doubles ($0.71$), '
            r'and overall ($0.56$).'
        ),
    ),
    FigSpec(
        section='6. Practical Library Screening, Property Gain, and Ablation Overviews',
        slug='screening_log_scaling',
        rel_pdf='supp_figure7.pdf',
        title=r'Logarithmic scaling of top-$K$ rectified stability gain on MegaScale test single mutants',
        ann_stem='supp_figure7',
    ),
    FigSpec(
        section='6. Practical Library Screening, Property Gain, and Ablation Overviews',
        slug='property_gain_k24',
        rel_pdf='_property_gain_k24.pdf',
        title=r'Top-24 rectified biophysical property gain across $\Delta$ hydrophobicity $\times$ relative ASA quadrants',
        ann_stem='_property_gain_k24',
    ),
    FigSpec(
        section='6. Practical Library Screening, Property Gain, and Ablation Overviews',
        slug='ablation_pareto',
        rel_pdf='_ablation_pareto_fig3d.pdf',
        title='ESM-MSR ablations on the external thermostability versus non-stability ProteinGym Pareto frontier',
        ann_stem='_ablation_pareto_fig3d',
    ),
    FigSpec(
        section='6. Practical Library Screening, Property Gain, and Ablation Overviews',
        slug='ablation_fig4',
        rel_pdf='_ablation_fig4.pdf',
        title='ESM-MSR ablations on virtual screening, biophysical property gain, and activity preservation',
        ann_stem='_ablation_fig4',
    ),

    # 7. Canonical MegaScale Split (mega_splits) Companion Main-Text Recreations
    FigSpec(
        section='7. Canonical MegaScale Split (mega\\_splits) Main-Text Recreations',
        slug='mega_splits_fig1',
        rel_pdf='_mega_splits_fig1.pdf',
        title='Canonical MegaScale split recreation of Main Figure 1b--d',
        ann_stem='_mega_splits_fig1',
    ),
    FigSpec(
        section='7. Canonical MegaScale Split (mega\\_splits) Main-Text Recreations',
        slug='mega_splits_fig2',
        rel_pdf='_mega_splits_fig2.pdf',
        title='Canonical MegaScale split recreation of Main Figure 2b--h',
        ann_stem='_mega_splits_fig2',
    ),
    FigSpec(
        section='7. Canonical MegaScale Split (mega\\_splits) Main-Text Recreations',
        slug='mega_splits_fig3',
        rel_pdf='_mega_splits_fig3.pdf',
        title='Canonical MegaScale split recreation of Main Figure 3 (external thermostability and OOD generalization)',
        ann_stem='_mega_splits_fig3',
    ),
    FigSpec(
        section='7. Canonical MegaScale Split (mega\\_splits) Main-Text Recreations',
        slug='mega_splits_fig4',
        rel_pdf='_mega_splits_fig4.pdf',
        title='Canonical MegaScale split recreation of Main Figure 4 (virtual screening and property gain)',
        ann_stem='_mega_splits_fig4',
    ),
]


# --------------------------------------------------------------------------------------
# Clean plain-text annotation -> publication-safe LaTeX conversion
# --------------------------------------------------------------------------------------
_STOP_SECTION_RE = re.compile(
    r'^(?:'
    r'Dataset Sparsity|Source files?|Files?:|Output files?:|Script:|Generated by|'
    r'Summary table|Per-dataset summary|Numerical summary|Table of |'
    r'Top-\d+ |Ranked |CSV |Exact Main Figure 2h equivalence|Implementation|'
    r'Cache |Data provenance|Note on file)'
    ,
    re.IGNORECASE,
)


def _strip_title_header(raw: str) -> str:
    """Remove leading Title / 'Supplementary Figure ...' header & underline lines from an annotation file."""
    lines = raw.splitlines()
    # Drop leading empty lines
    while lines and not lines[0].strip():
        lines.pop(0)
    if not lines:
        return ''
    # Drop first line if it's a title banner (followed by ===/--- or prefixed with Title:/Figure:/Supplementary Figure)
    first = lines[0].strip()
    is_banner = (
        re.match(r'^(?:Supplementary\s+Figure|Figure|Title)\b', first, re.IGNORECASE) is not None
        or (len(lines) > 1 and set(lines[1].strip()) <= {'=', '-'} and len(lines[1].strip()) >= 5)
    )
    if is_banner:
        lines.pop(0)
        while lines and (not lines[0].strip() or set(lines[0].strip()) <= {'=', '-'}):
            lines.pop(0)
    # Also drop metadata banner lines like "Title: ...", "File stem: ...", "Description:"
    while lines:
        s0 = lines[0].strip()
        if not s0 or set(s0) <= {'=', '-'}:
            lines.pop(0)
        elif re.match(r'^(?:Title|File\s+stem|Filename|Script|Path)\s*:', s0, re.IGNORECASE):
            lines.pop(0)
        else:
            break
    if lines:
        lines[0] = re.sub(r'^Description\s*:\s*', '', lines[0], flags=re.IGNORECASE)
    return '\n'.join(lines)


def _clean_annotation_paragraphs(raw: str, max_chars: int = 1800) -> str:
    """Extract clean prose paragraphs + panel descriptions from an annotation .txt file."""
    body = _strip_title_header(raw)
    if not body:
        return ''

    def _parse_lines(lines_in: list[str], drop_subbullets: bool = False) -> str:
        kept_blocks: list[str] = []
        cur_lines: list[str] = []

        def flush() -> None:
            if cur_lines:
                joined = ' '.join(l.strip() for l in cur_lines if l.strip())
                if joined:
                    kept_blocks.append(joined)
                cur_lines.clear()

        for line in lines_in:
            if drop_subbullets and re.match(r'^ {4,}[-*•]\s+', line):
                if cur_lines and cur_lines[-1].rstrip().endswith(':'):
                    cur_lines[-1] = cur_lines[-1].rstrip()[:-1] + '.'
                continue
            s = line.strip()
            if not s:
                flush()
                continue
            if set(s) <= {'=', '-', '~'}:
                flush()
                continue
            # Stop before verbose developer/numeric appendix blocks
            if _STOP_SECTION_RE.match(s):
                flush()
                break
            # Stop if we hit a pipe-delimited markdown table or ASCII column dump
            if s.startswith('|') or re.match(r'^[-+]{5,}$', s):
                flush()
                break
            # Start a new paragraph on panel headers or bullet items
            if re.match(r'^(?:Panel\s+[a-zA-Z]|[-*•]\s*(?:Panel|[a-g]\.)|[a-g](?:,\s*[a-g])?\.\s+|[-*•]\s+[A-Z])', s):
                flush()
                s = re.sub(r'^[-*•]\s*', '', s)
            cur_lines.append(s)
        flush()
        return ' '.join(kept_blocks)

    raw_lines = body.splitlines()
    text = _parse_lines(raw_lines, drop_subbullets=False)
    if len(text) > max_chars:
        compact = _parse_lines(raw_lines, drop_subbullets=True)
        if compact and len(compact) < len(text):
            text = compact
    # Remove backticks around identifiers while preserving text
    text = text.replace('`', '')
    # Never emit backend checkpoint name FINAL_p0 in captions
    text = re.sub(r'\bFINAL_p0\b', 'ESM-MSR', text)
    # Collapse excess whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    # Cap length cleanly at a sentence boundary so figure + caption always fits on 1 page
    if len(text) > max_chars:
        cut = text[:max_chars]
        # Find last sentence-ending period (not inside e.g., i.e., Fig., vs., et al., single-letter panel markers a.-g., or decimals)
        m_last = None
        for m in re.finditer(r'(?<!\be\.g)(?<!\bi\.e)(?<!\bFig)(?<!\bEq)(?<!\bvs)(?<!\bno)(?<!\b[a-g])(?<!\d)\.(?:\s|$)', cut):
            if m.end() >= max_chars // 2:
                m_last = m
        if m_last is not None:
            text = cut[:m_last.end()].strip()
        else:
            text = cut.rsplit(' ', 1)[0].rstrip(',;:') + '.'
    return text


def _plain_to_latex(text: str) -> str:
    """Convert cleaned plain-text/Unicode annotation prose into compile-safe LaTeX."""
    if not text:
        return ''

    # Normalize curly quotes & dashes first
    text = (
        text.replace('\u2018', "'")
            .replace('\u2019', "'")
            .replace('\u201c', "``")
            .replace('\u201d', "''")
            .replace('\u2014', '---')
            .replace('\u2013', '--')
            .replace('\u2212', '-')  # unicode minus -> ascii hyphen before math conversion
            .replace('\u00a0', ' ')
    )

    # Escape literal LaTeX specials BEFORE inserting LaTeX macros
    # (Backslash first, then %, &, #, {, }, _, ^, ~)
    text = text.replace('\\', r'\textbackslash{}')
    text = text.replace('{', r'\{').replace('}', r'\}')
    text = text.replace('%', r'\%')
    text = text.replace('&', r'\&')
    text = text.replace('#', r'\#')
    text = text.replace('$', r'\$')
    text = text.replace('~', r'$\sim$')

    # Convert any Unicode superscript runs (e.g. 10⁻³, 10⁻¹², R²) into LaTeX math
    _SUP_MAP = str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺', '0123456789-+')
    text = re.sub(
        r'(\b10|[A-Za-z0-9])([⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+)',
        lambda m: f'${m.group(1)}^{{{m.group(2).translate(_SUP_MAP)}}}$',
        text,
    )
    _SUB_MAP = str.maketrans('₀₁₂₃₄₅₆₇₈₉', '0123456789')
    text = re.sub(
        r'([A-Za-z])([₀₁₂₃₄₅₆₇₈₉]+)',
        lambda m: f'${m.group(1)}_{{{m.group(2).translate(_SUB_MAP)}}}$',
        text,
    )

    # Protect multi-character scientific tokens BEFORE escaping bare underscores
    token_subs: list[tuple[str, str]] = [
        # Superscripted exponents
        (r'10⁻³', r'$10^{-3}$'),
        (r'10⁻⁴', r'$10^{-4}$'),
        (r'10⁻⁵', r'$10^{-5}$'),
        (r'10⁻⁶', r'$10^{-6}$'),
        (r'10⁻¹⁰', r'$10^{-10}$'),
        (r'10\^\{?-3\}?', r'$10^{-3}$'),
        (r'10\^3', r'$10^{3}$'),
        (r'10\^4', r'$10^{4}$'),
        # Common compound biophysical symbols
        (r'p_IUT', r'$p_{\mathrm{IUT}}$'),
        (r'\bddG\b', r'$\Delta\Delta G$'),
        (r'δΔΔG', r'$\delta\Delta\Delta G$'),
        (r'ΔΔG', r'$\Delta\Delta G$'),
        (r'ΔG_add', r'$\Delta G_{\mathrm{add}}$'),
        (r'dG_add', r'$\Delta G_{\mathrm{add}}$'),
        (r'ΔG_wt', r'$\Delta G_{\mathrm{wt}}$'),
        (r'dG_wt', r'$\Delta G_{\mathrm{wt}}$'),
        (r'ΔG_WT', r'$\Delta G_{\mathrm{wt}}$'),
        (r'ΔG_AB', r'$\Delta G_{AB}$'),
        (r'ΔG', r'$\Delta G$'),
        (r'ΔT_m', r'$\Delta T_m$'),
        (r'ΔTm', r'$\Delta T_m$'),
        (r'Δρ', r'$\Delta\rho$'),
        (r'w_rho', r'$w\rho$'),
        (r'wρ', r'$w\rho$'),
        (r'ρ_i', r'$\rho_i$'),
        (r'n_i', r'$n_i$'),
        (r'σ_y', r'$\sigma_y$'),
        (r'σ_f', r'$\sigma_f$'),
        (r'μ_f', r'$\mu_f$'),
        (r'Cβ', r'C$\beta$'),
        (r'Cα', r'C$\alpha$'),
        (r'°C', r'$^\circ$C'),
        (r'Å', r'\AA{}'),
        (r'†', r'$^\dagger$'),
        # Arrows & relations
        (r'->', r'$\to$'),
        (r'→', r'$\to$'),
        (r'←', r'$\leftarrow$'),
        (r'≤', r'$\le$'),
        (r'<=', r'$\le$'),
        (r'≥', r'$\ge$'),
        (r'>=', r'$\ge$'),
        (r'±', r'$\pm$'),
        (r'×', r'$\times$'),
        (r'≈', r'$\approx$'),
        (r'∈', r'$\in$'),
        (r'∞', r'$\infty$'),
        (r'·', r'$\cdot$'),
        # Standalone Greek letters
        (r'ρ', r'$\rho$'),
        (r'σ', r'$\sigma$'),
        (r'μ', r'$\mu$'),
        (r'α', r'$\alpha$'),
        (r'β', r'$\beta$'),
        (r'Δ', r'$\Delta$'),
        (r'δ', r'$\delta$'),
        (r'Φ', r'$\Phi$'),
        (r'φ', r'$\phi$'),
        (r'θ', r'$\theta$'),
        (r'τ', r'$\tau$'),
        (r'Σ', r'$\Sigma$'),
    ]
    for pat, rep in token_subs:
        text = re.sub(pat, lambda _m, r=rep: r, text)

    # Escape any remaining bare underscores and carets outside math mode
    parts = text.split('$')
    for i in range(0, len(parts), 2):
        p = parts[i]
        p = p.replace('_', r'\_')
        p = p.replace('^', r'\^{}')
        p = p.replace('<', r'$<$').replace('>', r'$>$')
        parts[i] = p
    text = '$'.join(parts)

    # Bold panel designators like "a. " or "a, b. " or "Panel a:" cleanly
    text = re.sub(r'(^|\.\s+)([a-g](?:,\s*[a-g])?)\.\s+', r'\1\\textbf{\2}, ', text)
    text = re.sub(r'(^|\.\s+)Panel\s+([a-g])\s*[:—-]\s*', r'\1\\textbf{\2}, ', text)
    text = re.sub(r'(^|\.\s+)Panels\s+([a-g](?:--[a-g]|,\s*[a-g])+)\s*[:—-]\s*', r'\1\\textbf{\2}, ', text)

    return text


def _build_figure_caption(spec: FigSpec) -> str:
    if spec.manual_caption is not None:
        return spec.manual_caption.strip()
    if spec.ann_stem is not None:
        ann_path = ANN_DIR / f'{spec.ann_stem}.txt'
        if ann_path.exists():
            cleaned = _clean_annotation_paragraphs(ann_path.read_text(encoding='utf-8'))
            if cleaned:
                return _plain_to_latex(cleaned)
    return r'Supplementary figure generated from \texttt{' + spec.rel_pdf.replace('_', r'\_') + r'}.'


def _discover_table_files() -> list[Path]:
    """Read exact canonical SI table ordering from tables/all_si_tables.tex (fallback: glob)."""
    all_tex = TABLES_DIR / 'all_si_tables.tex'
    out: list[Path] = []
    if all_tex.exists():
        for line in all_tex.read_text(encoding='utf-8').splitlines():
            m = re.match(r'^%\s*=+\s*(table_S\S+\.tex)\s*=+', line.strip())
            if m:
                p = TABLES_DIR / m.group(1)
                if p.exists():
                    out.append(p)
    if not out:
        out = sorted(TABLES_DIR.glob('table_S*.tex'))
    return out


def _extract_balanced_brace(txt: str, start_after_open: int) -> str | None:
    """Return substring inside balanced {...} starting right after the opening '{'."""
    j = start_after_open
    depth = 1
    while j < len(txt) and depth > 0:
        if txt[j] == '{' and (j == 0 or txt[j - 1] != '\\'):
            depth += 1
        elif txt[j] == '}' and (j == 0 or txt[j - 1] != '\\'):
            depth -= 1
        j += 1
    return txt[start_after_open:j - 1] if depth == 0 else None


def _extract_table_labels_and_titles(tex_path: Path) -> list[tuple[str, str]]:
    """Return list of (label, short_title) for every table environment inside tex_path."""
    txt = tex_path.read_text(encoding='utf-8')
    # Split into table / longtable blocks
    blocks = re.findall(r'\\begin\{(?:table|longtable)\}.*?\\end\{(?:table|longtable)\}', txt, flags=re.DOTALL)
    entries: list[tuple[str, str]] = []
    for blk in blocks:
        m_lbl = re.search(r'\\label\{([^}]+)\}', blk)
        lbl = m_lbl.group(1).strip() if m_lbl else '(unlabeled)'
        m_cap = re.search(r'\\caption(?:\[[^\]]*\])?\{\\textbf\{', blk)
        if m_cap:
            raw_t = _extract_balanced_brace(blk, m_cap.end())
            title = re.sub(r'\s+', ' ', raw_t).strip() if raw_t is not None else tex_path.stem
        else:
            m_cap2 = re.search(r'\\caption(?:\[[^\]]*\])?\{([^\n]{10,120})', blk)
            title = re.sub(r'\s+', ' ', m_cap2.group(1)).strip() if m_cap2 else tex_path.stem
        entries.append((lbl, title))
    return entries


def _write_modular_figures() -> list[tuple[FigSpec, Path]]:
    FIGS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Clean stale fragments not in catalog
    valid_names = {f'{s.slug}.tex' for s in SI_FIGURES}
    for old in FIGS_OUT_DIR.glob('*.tex'):
        if old.name not in valid_names:
            old.unlink()

    written: list[tuple[FigSpec, Path]] = []
    for spec in SI_FIGURES:
        pdf_abs = SUPP_DIR / spec.rel_pdf
        if not pdf_abs.exists():
            raise FileNotFoundError(f'Missing SI figure PDF: {pdf_abs}')
        cap_body = _build_figure_caption(spec)
        # Short title for List of Figures (strip bold/math glitches minimally)
        short_title = spec.title
        label = f'fig:si_{spec.slug}'
        label_disp = label.replace('_', r'\_')
        frag = '\n'.join([
            f'% Auto-generated modular SI figure fragment ({spec.rel_pdf})',
            r'\begin{figure}[p]',
            r'\centering',
            f'\\includegraphics[width=\\textwidth,height=0.66\\textheight,keepaspectratio]{{{spec.rel_pdf}}}',
            f'\\caption[{short_title}]{{\\textbf{{{spec.title}.}} {cap_body}}}',
            f'\\label{{{label}}}',
            f'\\draftlabeltag{{{label_disp}}}',
            r'\end{figure}',
            r'\clearpage',
            '',
        ])
        out_p = FIGS_OUT_DIR / f'{spec.slug}.tex'
        out_p.write_text(frag, encoding='utf-8')
        written.append((spec, out_p))
    return written


def _inject_short_captions(txt: str) -> str:
    """Safely add [Short Title] to \\caption{\\textbf{...}} using balanced brace parsing."""
    out: list[str] = []
    i = 0
    needle = r'\caption{\textbf{'
    while True:
        idx = txt.find(needle, i)
        if idx == -1:
            out.append(txt[i:])
            break
        out.append(txt[i:idx])
        # Scan balanced braces starting at the '{' of \textbf{
        j = idx + len(needle)
        depth = 1
        while j < len(txt) and depth > 0:
            if txt[j] == '{' and txt[j - 1] != '\\':
                depth += 1
            elif txt[j] == '}' and txt[j - 1] != '\\':
                depth -= 1
            j += 1
        if depth == 0:
            title_inner = txt[idx + len(needle):j - 1].strip()
            # Protect any ']' inside optional [...] argument with braces
            safe_short = '{' + title_inner + '}' if ']' in title_inner else title_inner
            out.append(f'\\caption[{safe_short}]{{\\textbf{{{title_inner}}}')
            i = j
        else:
            out.append(needle)
            i = idx + len(needle)
    return ''.join(out)


def _prepare_table_tex_for_draft(tp: Path, out_tables_dir: Path, has_section_header: bool = False) -> Path:
    """Write a thin draft-wrapped copy of a table .tex with [Short Title] for LOT + draft label tags."""
    out_tables_dir.mkdir(parents=True, exist_ok=True)
    txt = _inject_short_captions(tp.read_text(encoding='utf-8'))

    def _format_table_block(m: re.Match[str], is_first_in_file: list[bool]) -> str:
        blk = m.group(0)
        # Estimate vertical budget per table so tall tables + long captions + draft label tags never clip
        n_rows = blk.count(r'\\')
        m_cap_start = re.search(r'\\caption(?:\[[^\]]*\])?\{', blk)
        cap_len = 0
        if m_cap_start:
            cap_inner = _extract_balanced_brace(blk, m_cap_start.end())
            cap_len = len(cap_inner) if cap_inner else 0
        if (has_section_header and is_first_in_file[0]) and (cap_len > 1400 or n_rows >= 20):
            max_h = r'0.44\textheight'
        elif cap_len > 1800:
            max_h = r'0.50\textheight'
        elif n_rows >= 30:
            max_h = r'0.56\textheight'
        else:
            max_h = r'0.68\textheight'
        is_first_in_file[0] = False

        blk = blk.replace(
            r'\resizebox{\textwidth}{!}{%',
            f'\\adjustbox{{max width=\\textwidth,max totalheight={max_h}}}{{%',
        ).replace(
            r'\resizebox{\textwidth}{!}{',
            f'\\adjustbox{{max width=\\textwidth,max totalheight={max_h}}}{{',
        )
        # Strip trailing \par\bigskip inside \begin{table}...\end{table} so \draftlabeltag sits cleanly inside margins
        blk = re.sub(r'\s*\\par\\bigskip\s*(?=\\end\{table\})', '\n', blk)

        ml = re.search(r'\\label\{([^}]+)\}', blk)
        if not ml:
            return blk
        lbl_disp = ml.group(1).strip().replace('_', r'\_')
        if blk.endswith(r'\end{table}'):
            return blk[:-len(r'\end{table}')] + f'\\draftlabeltag{{{lbl_disp}}}\n\\end{{table}}'
        return blk + f'\n\\begin{{center}}\\draftlabeltag{{{lbl_disp}}}\\end{{center}}'

    first_flag = [True]
    txt = re.sub(
        r'\\begin\{(?:table|longtable)\}.*?\\end\{(?:table|longtable)\}',
        lambda m: _format_table_block(m, first_flag),
        txt,
        flags=re.DOTALL,
    )
    dest = out_tables_dir / tp.name
    dest.write_text(txt, encoding='utf-8')
    return dest


def _build_master_tex(written_figs: list[tuple[FigSpec, Path]], table_files: list[Path]) -> Path:
    lines: list[str] = [
        r'\documentclass[10pt]{article}',
        r'\usepackage[landscape,letterpaper,margin=0.45in]{geometry}',
        r'\usepackage{booktabs,longtable,float,graphicx,adjustbox,array,amsmath,amssymb,xcolor,caption,tocloft}',
        r'\usepackage[colorlinks=true,linkcolor=blue!55!black,urlcolor=blue!55!black]{hyperref}',
        r'\graphicspath{{../}}',
        r'\captionsetup{font=small,labelfont=bf,skip=5pt}',
        r'\setlength{\parindent}{0pt}',
        r'\setlength{\parskip}{3pt}',
        r'\renewcommand{\arraystretch}{1.04}',
        '',
        r'% Number figures and tables as S1, S2, ... (comment out for plain 1, 2, ...)',
        r'\renewcommand{\thefigure}{S\arabic{figure}}',
        r'\renewcommand{\thetable}{S\arabic{table}}',
        r'\setlength{\cftfignumwidth}{3.2em}',
        r'\setlength{\cfttabnumwidth}{3.2em}',
        '',
        r'% Draft label tags: flip to \showdraftlabelsfalse before final submission',
        r'\newif\ifshowdraftlabels',
        r'\showdraftlabelstrue',
        r'\newcommand{\draftlabeltag}[1]{%',
        r'  \ifshowdraftlabels',
        r'    \par\vspace{2pt}{\footnotesize\color{gray!75!black}\texttt{\textbackslash ref\{#1\}}}%',
        r'  \fi',
        r'}',
        '',
        r'\begin{document}',
        r'\begin{center}',
        r'{\LARGE\bfseries ESM-MSR --- Master Supplementary Information Draft}\\[6pt]',
        r'{\normalsize All candidate Supplementary Figures (labeled \& captioned) followed by all Supplementary Tables.}\\[4pt]',
        r'{\small\color{gray!70!black}Draft labels (\texttt{\textbackslash ref\{fig:si\_...\}}) are printed beneath each figure for easy citation from \texttt{main.tex}.\\',
        r'Use \texttt{analysis/scripts/assemble\_si.py main.tex --compile} to auto-order figures and tables by first appearance in \texttt{main.tex}.}',
        r'\end{center}',
        r'\vspace{6pt}',
        r'\tableofcontents',
        r'\clearpage',
        r'\listoffigures',
        r'\clearpage',
        r'\listoftables',
        r'\clearpage',
        '',
        r'\section*{Part I: Supplementary Figures}',
        r'\addcontentsline{toc}{section}{Part I: Supplementary Figures}',
    ]

    cur_sec = None
    for spec, frag_p in written_figs:
        if spec.section != cur_sec:
            cur_sec = spec.section
            lines.append('')
            lines.append(f'\\subsection*{{{cur_sec}}}')
            lines.append(f'\\addcontentsline{{toc}}{{subsection}}{{{cur_sec}}}')
        lines.append(f'\\input{{figures/{frag_p.name}}}')

    lines.extend([
        '',
        r'\clearpage',
        r'\section*{Part II: Supplementary Tables}',
        r'\addcontentsline{toc}{section}{Part II: Supplementary Tables}',
    ])
    wrapped_tables_dir = OUT_DIR / 'tables_wrapped'
    for idx_t, tp in enumerate(table_files):
        wtp = _prepare_table_tex_for_draft(tp, wrapped_tables_dir, has_section_header=(idx_t == 0))
        lines.append(f'% ---- {tp.name} ----')
        lines.append(f'\\input{{tables_wrapped/{wtp.name}}}')
        lines.append(r'\clearpage')

    lines.append(r'\end{document}')
    master_tex = OUT_DIR / 'si_master_draft.tex'
    master_tex.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return master_tex


def _write_label_index(written_figs: list[tuple[FigSpec, Path]], table_files: list[Path]) -> Path:
    lines: list[str] = [
        '# Master SI Draft — Label Cheat Sheet',
        '',
        'Use these semantic labels inside `main.tex` (with `\\usepackage{xr-hyper}` + `\\externaldocument{si_master_draft}` while drafting, or `\\externaldocument{si_ordered}` after running `assemble_si.py`).',
        '',
        '```bash',
        '# Auto-order SI figures and tables by exact first citation in main.tex:',
        'python analysis/scripts/assemble_si.py path/to/main.tex --compile',
        '```',
        '',
        f'## Part I: Supplementary Figures ({len(written_figs)} total)',
        '',
        '| Draft # | Copy-Paste Ref | Title | Source File | Notes |',
        '|---|---|---|---|---|',
    ]
    for idx, (spec, _) in enumerate(written_figs, 1):
        ref_str = f'`\\ref{{fig:si_{spec.slug}}}`'
        title_clean = spec.title.replace(r'\_', '_').replace('|', '/')
        lines.append(f'| S{idx} | {ref_str} | {title_clean} | `{spec.rel_pdf}` | {spec.note} |')

    lines.extend([
        '',
        '## Part II: Supplementary Tables',
        '',
        '| Draft # | Copy-Paste Ref | Title | Source File |',
        '|---|---|---|---|',
    ])
    t_idx = 0
    for tp in table_files:
        for lbl, title in _extract_table_labels_and_titles(tp):
            t_idx += 1
            title_clean = title.replace('|', '/')
            lines.append(f'| S{t_idx} | `\\ref{{{lbl}}}` | {title_clean} | `tables/{tp.name}` |')

    idx_p = OUT_DIR / 'si_label_index.md'
    idx_p.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return idx_p


def _compile_pdf(tex_path: Path) -> Path:
    tectonic = shutil.which('tectonic') or (
        '/home/sareeves/.local/bin/tectonic'
        if Path('/home/sareeves/.local/bin/tectonic').exists() else None
    )
    if tectonic is not None:
        cmd = [tectonic, '--keep-intermediates', '-o', str(tex_path.parent), str(tex_path)]
        res = subprocess.run(cmd, cwd=tex_path.parent, capture_output=True, text=True)
        if res.returncode != 0:
            tail = '\n'.join((res.stdout + '\n' + res.stderr).splitlines()[-45:])
            raise RuntimeError(f'tectonic failed on {tex_path.name}:\n{tail}')
    elif shutil.which('pdflatex') is not None:
        cmd = ['pdflatex', '-interaction=nonstopmode', '-halt-on-error', tex_path.name]
        for run_i in (1, 2):
            res = subprocess.run(cmd, cwd=tex_path.parent, capture_output=True, text=True)
            if res.returncode != 0:
                tail = '\n'.join(res.stdout.splitlines()[-40:])
                raise RuntimeError(f'pdflatex pass {run_i} failed on {tex_path.name}:\n{tail}')
    else:
        raise RuntimeError('Neither tectonic nor pdflatex found in PATH')
    # Keep .aux (needed for xr-hyper!), remove clutter intermediates
    for ext in ('.log', '.out', '.toc', '.lof', '.lot', '.xdv'):
        p = tex_path.with_suffix(ext)
        if p.exists():
            p.unlink()
    return tex_path.with_suffix('.pdf')


def main() -> None:
    ap = argparse.ArgumentParser(description='Build modular SI figures and Master SI Draft PDF.')
    ap.add_argument('--no-compile', action='store_true', help='Write .tex files and label index without running pdflatex.')
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    written_figs = _write_modular_figures()
    table_files = _discover_table_files()
    master_tex = _build_master_tex(written_figs, table_files)
    idx_md = _write_label_index(written_figs, table_files)

    n_tables = sum(len(_extract_table_labels_and_titles(tp)) for tp in table_files)
    print(f'Wrote {len(written_figs)} modular figure fragments to {FIGS_OUT_DIR}')
    print(f'Linked {len(table_files)} table files ({n_tables} tables) from {TABLES_DIR}')
    print(f'Master LaTeX draft : {master_tex}')
    print(f'Label cheat sheet  : {idx_md}')

    if not args.no_compile:
        print('Compiling si_master_draft.pdf (2-pass pdflatex)...')
        pdf_p = _compile_pdf(master_tex)
        print(f'Compiled Master SI Draft PDF: {pdf_p} (and {master_tex.with_suffix(".aux")} for xr-hyper)')


if __name__ == '__main__':
    main()
