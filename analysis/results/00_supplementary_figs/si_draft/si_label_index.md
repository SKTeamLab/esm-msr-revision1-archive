# Master SI Draft — Label Cheat Sheet

Use these semantic labels inside `main.tex` (with `\usepackage{xr-hyper}` + `\externaldocument{si_master_draft}` while drafting, or `\externaldocument{si_ordered}` after running `assemble_si.py`).

```bash
# Auto-order SI figures and tables by exact first citation in main.tex:
python analysis/scripts/assemble_si.py path/to/main.tex --compile
```

## Part I: Supplementary Figures (63 total)

| Draft # | Copy-Paste Ref | Title | Source File | Notes |
|---|---|---|---|---|
| S1 | `\ref{fig:si_split_construction}` | Homology-Restricted MegaScale split construction and four-criterion global homology bounds | `supp_figure1.pdf` |  |
| S2 | `\ref{fig:si_holdout_filter}` | Four-criterion homology holdout filter across large-scale out-of-distribution benchmarks | `holdout_filter.pdf` |  |
| S3 | `\ref{fig:si_mega_splits_best_partner}` | Canonical MegaScale split cross-set sequence and structural similarity | `_mega_splits_best_partner.pdf` |  |
| S4 | `\ref{fig:si_mega_clean_vs_homologous}` | Canonical MegaScale test domains stratified into homologous versus homology-clean subsets | `split_construction/mega_clean_vs_homologous_test.pdf` |  |
| S5 | `\ref{fig:si_sequence_length_overview}` | Structure C$\alpha$ sequence-length distributions across all 16 evaluation datasets (overview) | `supp_figure6.pdf` | Alternate overview version of fig:si_sequence_length_distributions |
| S6 | `\ref{fig:si_sequence_length_distributions}` | Benchmark structure sequence-length distributions across all 16 datasets | `_sequence_length_distributions.pdf` | Companion to fig:si_msa_depth_distributions |
| S7 | `\ref{fig:si_msa_depth_distributions}` | Benchmark multiple sequence alignment (MSA) depth distributions across all 16 datasets | `_msa_depth_distributions.pdf` |  |
| S8 | `\ref{fig:si_thermostability_composition_and_ddg}` | Physicochemical mutation composition and experimental $\Delta\Delta G$ distributions across external thermostability benchmarks | `_thermostability_composition_and_ddg.pdf` |  |
| S9 | `\ref{fig:si_thermostability_composition_physicochem}` | Physicochemical mutation composition across the 8 curated external thermostability benchmarks | `_thermostability_composition_physicochem.pdf` | Compact physicochemical-only subset of fig:si_thermostability_composition_and_ddg |
| S10 | `\ref{fig:si_tobit_floor_calibration}` | Empirical calibration of the ESM-MSR Tobit unfolded-state measurement floor | `_tobit_floor_calibration.pdf` |  |
| S11 | `\ref{fig:si_tobit_floor_link_test}` | Unfolded-state floor saturation and default Tobit observation link on MegaScale test doubles | `tobit_floor_link.pdf` | Older standalone floor-link plot (test split); see also fig:si_tobit_floor_calibration |
| S12 | `\ref{fig:si_tobit_floor_link_train}` | Unfolded-state floor saturation and default Tobit observation link on MegaScale training doubles | `tobit_floor_link_train.pdf` |  |
| S13 | `\ref{fig:si_tobit_floor_link_val}` | Unfolded-state floor saturation and default Tobit observation link on MegaScale validation doubles | `tobit_floor_link_val.pdf` |  |
| S14 | `\ref{fig:si_floor_compression_curves}` | Assay floor-compression epistasis curves across models | `_floor_compression_curves.pdf` |  |
| S15 | `\ref{fig:si_floor_compression_vs_survivorship}` | Separating active assay-floor compression from survivorship bias across MegaScale test doubles | `_floor_compression_vs_survivorship.pdf` |  |
| S16 | `\ref{fig:si_range_tagged_distributions}` | Predicted stability distributions on lower- and upper-bounded range-tagged MegaScale test variants | `_range_tagged_distributions.pdf` |  |
| S17 | `\ref{fig:si_tobit_baselines_range_tagged}` | Lower-bounded range-tagged MegaScale stability under original/MSE versus Tobit NLL retraining | `_tobit_baselines_range_tagged.pdf` |  |
| S18 | `\ref{fig:si_tobit_baselines_thermostability}` | Original/MSE versus Tobit NLL retrained transfer models on external thermostability benchmarks | `_tobit_baselines_thermostability.pdf` |  |
| S19 | `\ref{fig:si_doubles_on_singles}` | Effect of double-mutant training on single-mutant ranking in Homology-Restricted MegaScale | `supp_figure3.pdf` |  |
| S20 | `\ref{fig:si_backbone_and_origin}` | MegaScale test performance stratified by backbone stability and domain origin (natural vs.\ de novo) | `_backbone_and_origin.pdf` |  |
| S21 | `\ref{fig:si_megascale_singles_scatters}` | Predicted versus experimental $\Delta\Delta G$ scatter plots across models on MegaScale test single mutants | `_megascale_singles_scatters.pdf` |  |
| S22 | `\ref{fig:si_megascale_doubles_scatters}` | Predicted versus experimental $\Delta\Delta G$ scatter plots across models on MegaScale test double mutants | `_megascale_doubles_scatters.pdf` |  |
| S23 | `\ref{fig:si_megascale_dG_additive_vs_dddG}` | Experimental epistasis ($\delta\Delta\Delta G$) versus additive stability ($\Delta G_{\mathrm{add}}$) across MegaScale test doubles | `_megascale_dG_additive_vs_dddG.pdf` |  |
| S24 | `\ref{fig:si_megascale_epistasis_scatters}` | Predicted versus experimental epistasis scatter plots on all MegaScale test doubles | `_megascale_epistasis_scatters.pdf` |  |
| S25 | `\ref{fig:si_megascale_epistasis_scatters_gt0}` | Predicted versus experimental epistasis scatter plots on unsaturated MegaScale test doubles ($\Delta G_{\mathrm{add}} > 0$) | `_megascale_epistasis_scatters_gt0.pdf` |  |
| S26 | `\ref{fig:si_masking_strategies}` | Masking strategy comparison on MegaScale test double mutants | `supp_figure4.pdf` |  |
| S27 | `\ref{fig:si_epistasis_ablations}` | ESM-MSR ablations across the five pooled epistasis levels | `supp_figure5.pdf` |  |
| S28 | `\ref{fig:si_epistasis_cross_vs_within}` | Epistasis hierarchy under deployed cross-view versus within-model definitions | `fig5a_epistasis_levels_bars_test_p0.pdf` |  |
| S29 | `\ref{fig:si_epi_rmse_bars}` | Epistasis RMSE across models on all and unsaturated MegaScale test double mutants | `_epi_rmse_bars.pdf` |  |
| S30 | `\ref{fig:si_epi_mcc}` | Epistasis sign classification (Matthews correlation coefficient) across models | `_epi_mcc.pdf` |  |
| S31 | `\ref{fig:si_epi_pos_neg}` | Positive versus negative saturation-subtracted epistasis across MegaScale test scaffolds | `_epi_pos_neg.pdf` |  |
| S32 | `\ref{fig:si_epi_stab_destab_pooled}` | Pooled stabilizing double-mutant and raw epistasis-sign classification on MegaScale test doubles | `_epi_stab_destab_pooled.pdf` |  |
| S33 | `\ref{fig:si_stab_double_grouped_rho}` | Per-scaffold Spearman's $\rho$ on stabilizing versus destabilizing MegaScale test double mutants | `_stab_double_grouped_rho.pdf` |  |
| S34 | `\ref{fig:si_epi_case_2l09}` | Epistasis decomposition case study: specific-interaction-dominated site pair (2L09 T5--E7) | `_epi_case_1_specific_2L09_T5_E7.pdf` |  |
| S35 | `\ref{fig:si_epi_case_3dkm}` | Epistasis decomposition case study: global diminishing-returns-dominated site pair (3DKM D21--K65) | `_epi_case_2_global_3DKM_D21_K65.pdf` |  |
| S36 | `\ref{fig:si_epi_case_3zgk}` | Epistasis decomposition case study: median-regime site pair (3ZGK E11--Y41) | `_epi_case_3_median_3ZGK_E11_Y41.pdf` |  |
| S37 | `\ref{fig:si_thermostability_rmse}` | Raw prediction RMSE across MegaScale test and curated external thermostability benchmarks | `_thermostability_rmse.pdf` |  |
| S38 | `\ref{fig:si_ssym_antisymmetry}` | Direct--reverse thermodynamic antisymmetry and bias across models on Ssym | `_ssym_antisymmetry_bias.pdf` |  |
| S39 | `\ref{fig:si_thermo_protein_clusters}` | Protein-cluster bootstrap sensitivity analysis for external thermostability benchmarks | `_fig3a_thermostability_protein_clusters.pdf` |  |
| S40 | `\ref{fig:si_thermo_wrho}` | Per-protein log-weighted Spearman's rank correlation ($w\rho$) across external thermostability benchmarks | `_fig3a_thermostability_wrho.pdf` |  |
| S41 | `\ref{fig:si_thermo_msa_depth}` | External thermostability per-protein Spearman's $\rho$ versus MSA depth | `_msa_depth_thermostability.pdf` |  |
| S42 | `\ref{fig:si_thermo_seq_length}` | External thermostability per-protein Spearman's $\rho$ versus sequence length | `_sequence_length_thermostability.pdf` |  |
| S43 | `\ref{fig:si_ood_pooled_vs_per_domain}` | Cross-model OOD generalization: pooled (raw and Tobit-linked) versus per-protein rankings | `_fig3b_pooled_vs_per_domain.pdf` |  |
| S44 | `\ref{fig:si_mgnify_rocklin_tobit}` | Effect of applying the Tobit observation link across all models on held-out MGnify and Rocklin de novo designs | `_mgnify_rocklin_tobit_all_models.pdf` |  |
| S45 | `\ref{fig:si_mgnify_rocklin_msa_depth}` | MSA-depth dependence of stability prediction on held-out Rocklin de novo and MGnify scaffolds | `_msa_depth_mgnify_rocklin.pdf` |  |
| S46 | `\ref{fig:si_mgnify_epistasis}` | Additive versus direct double-mutant ranking and measured epistasis on held-out MGnify stability | `_mgnify_epistasis_all_models.pdf` |  |
| S47 | `\ref{fig:si_rocklin_epistasis}` | Additive versus direct multi-mutant ranking on held-out Rocklin de novo designs | `_rocklin_epistasis_all_models.pdf` |  |
| S48 | `\ref{fig:si_rocklin_measured_epistasis}` | Directly measured epistasis on held-out Rocklin de novo double mutants | `_rocklin_measured_epistasis.pdf` |  |
| S49 | `\ref{fig:si_pgym_ours_vs_published}` | ProteinGym comparison of local zero-shot reproductions versus official published scores | `pg_ours_vs_published.pdf` |  |
| S50 | `\ref{fig:si_sigma_bw_decomposition}` | Between-site versus within-site decomposition of the ESM-MSR LoRA-scale ($\sigma = 0 \to 1$) trajectory | `_sigma_bw_decomposition.pdf` |  |
| S51 | `\ref{fig:si_pgym_pareto_biophys_vs_func}` | ProteinGym biophysical versus functional Pareto frontier across 176 held-out assays | `_pgym_pareto_biophys_vs_func.pdf` |  |
| S52 | `\ref{fig:si_pgym_all_2way_ensembles}` | Biophysical versus functional 2-way ensemble Pareto frontier across all published ProteinGym models | `_pgym_all_published_2way_ensembles.pdf` |  |
| S53 | `\ref{fig:si_pareto_3obj}` | Three-objective pairwise Pareto slices across external thermostability, Domainome, and non-stability ProteinGym | `_pareto_3obj_thermo_dom_func3.pdf` |  |
| S54 | `\ref{fig:si_pairwise_ensemble_heatmaps}` | Pairwise calibrated-ensemble heatmaps across six held-out benchmarks | `_pairwise_ensemble_heatmaps.pdf` |  |
| S55 | `\ref{fig:si_megascale_ndcg96}` | Rectified NDCG@96 across models on Homology-Restricted MegaScale test domains | `supp_figure2.pdf` |  |
| S56 | `\ref{fig:si_screening_log_scaling}` | Logarithmic scaling of top-$K$ rectified stability gain on MegaScale test single mutants | `supp_figure7.pdf` |  |
| S57 | `\ref{fig:si_property_gain_k24}` | Top-24 rectified biophysical property gain across $\Delta$ hydrophobicity $\times$ relative ASA quadrants | `_property_gain_k24.pdf` |  |
| S58 | `\ref{fig:si_ablation_pareto}` | ESM-MSR ablations on the external thermostability versus non-stability ProteinGym Pareto frontier | `_ablation_pareto_fig3d.pdf` |  |
| S59 | `\ref{fig:si_ablation_fig4}` | ESM-MSR ablations on virtual screening, biophysical property gain, and activity preservation | `_ablation_fig4.pdf` |  |
| S60 | `\ref{fig:si_mega_splits_fig1}` | Canonical MegaScale split recreation of Main Figure 1b--d | `_mega_splits_fig1.pdf` |  |
| S61 | `\ref{fig:si_mega_splits_fig2}` | Canonical MegaScale split recreation of Main Figure 2b--h | `_mega_splits_fig2.pdf` |  |
| S62 | `\ref{fig:si_mega_splits_fig3}` | Canonical MegaScale split recreation of Main Figure 3 (external thermostability and OOD generalization) | `_mega_splits_fig3.pdf` |  |
| S63 | `\ref{fig:si_mega_splits_fig4}` | Canonical MegaScale split recreation of Main Figure 4 (virtual screening and property gain) | `_mega_splits_fig4.pdf` |  |

## Part II: Supplementary Tables

| Draft # | Copy-Paste Ref | Title | Source File |
|---|---|---|---|
| S1 | `\ref{tab:si_dataset_summary}` | Summary of Training, Validation, and Test Data | `tables/table_S0_dataset_summary.tex` |
| S2 | `\ref{tab:si_megascale_origin_composition}` | Natural vs.\ \textit{De Novo} Composition of MegaScale Training, Validation, and Test Splits | `tables/table_S0_dataset_summary.tex` |
| S3 | `\ref{tab:si_model_parameter_counts}` | Architecture and parameter counts of all transfer-learned stability models. | `tables/table_S0b_model_parameter_counts.tex` |
| S4 | `\ref{tab:si_inference_complexity}` | Computational Complexity of Mutant Inference Strategies | `tables/table_S0c_inference_complexity.tex` |
| S5 | `\ref{tab:si_ablations_in_distribution}` | Summary of ESM-MSR Ablations and Variations: In-Distribution Proteolysis Stability Benchmarks | `tables/table_S1a_ablations_in_distribution.tex` |
| S6 | `\ref{tab:si_ablations_ood}` | Summary of ESM-MSR Ablations and Variations: Out-of-Distribution Benchmarks | `tables/table_S1b_ablations_ood.tex` |
| S7 | `\ref{tab:si_megascale_overall}` | All-Model Comparison on Homology-Restricted MegaScale Test Set (Overall, Stabilizing, and Destabilizing Variants) | `tables/table_S2a_megascale_overall_stab_destab.tex` |
| S8 | `\ref{tab:si_megascale_doubles}` | All-Model Comparison on Homology-Restricted MegaScale Test Double Mutants (Epistatic vs. Additive Readout) | `tables/table_S2b_megascale_doubles.tex` |
| S9 | `\ref{tab:si_megasplits_overall}` | All-Model Comparison on Full MegaScale Split Test Set: Overall, Stabilizing, and Destabilizing Variants | `tables/table_S2c_megascale_megasplits.tex` |
| S10 | `\ref{tab:si_megasplits_doubles}` | All-Model Comparison on Full MegaScale Split Test Set: Double Mutants (Epistatic vs. Additive Readout) | `tables/table_S2c_megascale_megasplits.tex` |
| S11 | `\ref{tab:si_megascale_backbone_origin}` | All-Model Comparison on Homology-Restricted MegaScale Test Set Stratified by Backbone Stability and Domain Origin | `tables/table_S2d_megascale_backbone_origin.tex` |
| S12 | `\ref{tab:si_epistasis_hierarchy}` | All-Model Comparison Across the 5-Level Epistasis Hierarchy on Homology-Restricted MegaScale Test Doubles | `tables/table_S3a_epistasis_hierarchy.tex` |
| S13 | `\ref{tab:si_epistasis_calibration_mcc}` | Epistasis $\delta\Delta\Delta G$ Calibration (RMSE, Pearson $r$) and Sign Classification (MCC) on MegaScale Test Doubles | `tables/table_S3b_epistasis_calibration_mcc.tex` |
| S14 | `\ref{tab:si_thermostability_all}` | Comprehensive All-Model Comparison Across All 13 External Thermostability Benchmarks | `tables/table_S4_thermostability_all.tex` |
| S15 | `\ref{tab:si_thermo_rmse_raw}` | Raw Calibration RMSE Comparison Across MegaScale and 9 External Thermostability Benchmarks | `tables/table_S4c_thermostability_rmse_and_ssym_antisym.tex` |
| S16 | `\ref{tab:si_ssym_antisymmetry}` | Ssym Direct--Reverse Antisymmetry and Bias Across Models (342 Mutation Pairs) | `tables/table_S4c_thermostability_rmse_and_ssym_antisym.tex` |
| S17 | `\ref{tab:si_ptmul_counterfactual}` | Four-Part Additivity vs.\ Epistasis Counterfactual Decomposition on PTMUL | `tables/table_S4d_ptmul_additivity_counterfactual.tex` |
| S18 | `\ref{tab:si_ptmul_excluded_prots}` | Audit of Excluded PTMUL ProTherm Sign-Inversion Proteins (\texttt{1CEY}, \texttt{1CDC}; $n=15$ Variants) | `tables/table_S4e_ptmul_excluded_proteins.tex` |
| S19 | `\ref{tab:si_ptmulc_m1261c_curation}` | Primary-Literature Curation Audit of Multi-Mutant Thermostability Benchmarks (PTMUL $\to$ PTMULC and M1261 $\to$ M1261C) | `tables/table_S4f_ptmulc_m1261c_curation_summary.tex` |
| S20 | `\ref{tab:si_ptmulc_m1261c_all_models}` | Curated Multi-Mutant Thermostability Sensitivity Benchmarks (M1261C and PTMULC; All Models, Homology-Restricted MegaScale) | `tables/table_S4g_ptmulc_m1261c_all_models.tex` |
| S21 | `\ref{tab:si_ptmulc_m1261c_canonical_megascale}` | Curated Multi-Mutant Thermostability Sensitivity Benchmarks (M1261C and PTMULC) for Canonical MegaScale Retrains | `tables/table_S4h_ptmulc_m1261c_canonical_megascale.tex` |
| S22 | `\ref{tab:si_ood_proteingym}` | Comprehensive All-Model Comparison on Held-Out ProteinGym (176 DMS Assays) | `tables/table_S5a1_ood_proteingym.tex` |
| S23 | `\ref{tab:si_ood_domainome}` | Comprehensive All-Model Comparison on Held-Out Domainome (436 Domains) | `tables/table_S5a2_ood_domainome.tex` |
| S24 | `\ref{tab:si_ood_mgnify_all}` | Comprehensive All-Model Comparison on MGnify Stability: All Held-Out Variants (140,694 WTs; $n=612{,}406$) | `tables/table_S5a3_ood_mgnify_all.tex` |
| S25 | `\ref{tab:si_ood_mgnify_ge10}` | Comprehensive All-Model Comparison on MGnify Stability: Per-WT Subset (5,505 WTs with $\ge 10$ Variants; $n=268{,}161$) | `tables/table_S5a4_ood_mgnify_ge10.tex` |
| S26 | `\ref{tab:si_ood_rocklin_all}` | Comprehensive All-Model Comparison on Rocklin \textit{De Novo} Designs: All Held-Out Variants (623 WTs; $n=109{,}581$) | `tables/table_S5a5_ood_rocklin_all.tex` |
| S27 | `\ref{tab:si_ood_rocklin_ge10}` | Comprehensive All-Model Comparison on Rocklin \textit{De Novo} Designs: Per-WT Subset (618 WTs with $\ge 10$ Variants; $n=109{,}552$) | `tables/table_S5a6_ood_rocklin_ge10.tex` |
| S28 | `\ref{tab:si_proteingym_sigma}` | ESM-MSR LoRA Scale ($\sigma$) Breakdown Across the 5 Held-Out ProteinGym Functional Categories | `tables/table_S5b_proteingym_sigma_categories.tex` |
| S29 | `\ref{tab:si_proteingym_esm3_family}` | Zero-Shot ESM3 and ESMC-600M Model Family Breakdown Across the 5 Held-Out ProteinGym Functional Categories | `tables/table_S5b_proteingym_sigma_categories.tex` |
| S30 | `\ref{tab:si_proteingym_all_models_categories}` | All-Model Performance Breakdown Across the 5 Held-Out ProteinGym Functional Categories | `tables/table_S5c_proteingym_all_models_categories.tex` |
| S31 | `\ref{tab:si_split_paired_esm_msr}` | Paired Comparison of Homology-Restricted vs.\ Canonical MegaScale Training Splits for ESM-MSR on Mutually Held-Out Benchmarks | `tables/table_S5d_split_comparison_mutually_heldout.tex` |
| S32 | `\ref{tab:si_split_paired_all_models}` | Cross-Architecture Split Sensitivity Across All Transfer-Learned Models on Mutually Held-Out Benchmarks | `tables/table_S5d_split_comparison_mutually_heldout.tex` |
| S33 | `\ref{tab:si_megascale_ndcg96}` | Main Model Comparison on MegaScale Test Rectified NDCG@96 | `tables/table_S6a_ndcg96_and_property_gain.tex` |
| S34 | `\ref{tab:si_property_gain}` | Rectified Stabilizing Gain Across Hydrophobicity $\times$ Solvent-Accessibility Quadrants ($k=96$ Picks per Domain) | `tables/table_S6a_ndcg96_and_property_gain.tex` |
| S35 | `\ref{tab:si_screening_figure4b_megascale_singles_nocys}` | Practical Library Screening Performance on MegaScale Singles (33 domains, no-Cys) | `tables/table_S6b_screening_enrichment.tex` |
| S36 | `\ref{tab:si_screening_figure4c_domainome_heldout_singles}` | Practical Library Screening Performance on Domainome Held-Out (436 domains) | `tables/table_S6b_screening_enrichment.tex` |
| S37 | `\ref{tab:si_screening_figure4d_pgym_activity_all_38}` | Practical Library Screening Performance on ProteinGym Activity (38 assays) | `tables/table_S6b_screening_enrichment.tex` |
| S38 | `\ref{tab:si_screening_figure4d_pgym_activity_enzymes_16}` | Practical Library Screening Performance on ProteinGym Enzymes (16 assays) | `tables/table_S6b_screening_enrichment.tex` |
| S39 | `\ref{tab:si_leakage_audit_main}` | Summary of Data-Leakage Audit: Main-Text Models | `tables/table_S7_leakage_audit_summary.tex` |
| S40 | `\ref{tab:si_leakage_audit_supp}` | Summary of Data-Leakage Audit: Supplementary-Only Models | `tables/table_S7_leakage_audit_summary.tex` |
| S41 | `\ref{tab:si_leakage_code_definitions}` | Leakage Audit Code Definitions and Bolding Rules | `tables/table_S7_leakage_audit_summary.tex` |
| S42 | `\ref{tab:si_leakage_inventories}` | Audited Model Training Inventories and Evidence Tiers | `tables/table_S7_leakage_audit_summary.tex` |
