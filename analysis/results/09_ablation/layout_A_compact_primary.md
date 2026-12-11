### A_compact_primary

| Family | Change | Seeds | MegaScale test | MegaScale test δΔΔG | Ext. singles (10) | PTMUL/-D | Domainome low-id | PG avg |
|---|---|---|---|---|---|---|---|---|
| ESM-MSR (reference) | reference recipe: unmasked WT and MT passes | 1,2,3 | 0.845 ± 0.000 | 0.479 ± 0.009 | 0.654 ± 0.004 | 0.600 ± 0.004 | 0.540 ± 0.004 | 0.507 ± 0.002 |
| ESM-MSR (WT-view only) | WT-view adapter only (wt_lora_pred on every variant) | 1,2,3 | 0.827 ± 0.003 (**-0.018**) | — | 0.654 ± 0.004 (+0.000) | 0.588 ± 0.003 (-0.012) | 0.540 ± 0.004 (+0.000) | 0.507 ± 0.002 (+0.000) |
| p1 masked | block_mask_wt/mt 0 -> 1 (independent single-site masking) | 1,2,3 | 0.835 ± 0.001 (**-0.010**) | 0.446 ± 0.034 (-0.033) | 0.647 ± 0.005 (-0.007) | 0.577 ± 0.007 (-0.022) | 0.540 ± 0.006 (+0.000) | 0.503 ± 0.002 (**-0.004**) |
| p1 MT marginal | p1 + MT pass marginal (block_marginal_mt) | 1,2,3 | 0.836 ± 0.002 (**-0.009**) | 0.429 ± 0.018 (-0.050) | 0.644 ± 0.004 (**-0.010**) | 0.569 ± 0.012 (-0.031) | 0.540 ± 0.006 (+0.001) | — |
| no pair loss | block_pair_weight 0.38 -> 0 | 1,2,3 | 0.843 ± 0.002 (-0.002) | 0.441 ± 0.018 (-0.038) | 0.656 ± 0.003 (+0.001) | 0.604 ± 0.009 (+0.004) | 0.539 ± 0.004 (-0.001) | — |
| no rank loss | lambda_rank_wt/mt 0.5 -> 0 | 1,2,3 | 0.840 ± 0.005 (-0.005) | 0.448 ± 0.007 (-0.031) | 0.658 ± 0.002 (+0.003) | 0.602 ± 0.003 (+0.002) | 0.541 ± 0.003 (+0.002) | — |
| no reg. loss (rank only) | lambda_reg_wt/mt 15 -> 0 (rank loss only) | 1,2,3 | 0.846 ± 0.003 (+0.001) | 0.429 ± 0.045 (-0.050) | 0.651 ± 0.003 (-0.003) | 0.587 ± 0.002 (-0.012) | 0.540 ± 0.002 (+0.001) | — |
| rank censor 0 | rank_censor_threshold -1 -> 0 | 1,2,3 | 0.844 ± 0.001 (-0.001) | 0.458 ± 0.012 (-0.021) | 0.653 ± 0.005 (-0.001) | 0.607 ± 0.006 (+0.007) | 0.541 ± 0.004 (**+0.001**) | — |
| no range-tagged cells | Tobit regression without the assay's range-tagged (<-1 / >5) cells (--reg_exclude_range) | 1,2,3 | 0.843 ± 0.002 (-0.002) | 0.455 ± 0.017 (-0.024) | 0.653 ± 0.004 (-0.001) | 0.593 ± 0.009 (-0.006) | 0.543 ± 0.001 (+0.003) | — |
| MSE (no range-tagged) | Tobit NLL -> plain MSE on ddG, range-tagged cells excluded (--reg_nll none) | 1,2,3 | 0.841 ± 0.002 (**-0.004**) | 0.469 ± 0.021 (-0.010) | 0.654 ± 0.001 (-0.000) | 0.593 ± 0.006 (-0.006) | 0.538 ± 0.002 (-0.001) | — |
| sigmoid head + MSE | Tobit NLL -> sigmoid range head + MSE (--reg_nll none --sigmoid_head) | 1,2,3 | 0.842 ± 0.001 (-0.003) | 0.476 ± 0.001 (-0.003) | 0.654 ± 0.004 (-0.001) | 0.600 ± 0.002 (+0.001) | 0.540 ± 0.003 (+0.001) | — |
| measured TF labels | tf_label posterior -> measured (Tobit NLL retained) | 1,2,3 | 0.844 ± 0.001 (-0.001) | 0.448 ± 0.013 (-0.031) | 0.653 ± 0.005 (-0.001) | 0.598 ± 0.006 (-0.001) | 0.542 ± 0.002 (+0.003) | — |
| no teacher forcing | tf_mix 1.0 -> 0.0 (no teacher-forced doubles) | 1,2,3 | 0.842 ± 0.001 (-0.003) | 0.430 ± 0.025 (-0.049) | 0.653 ± 0.005 (-0.001) | 0.598 ± 0.007 (-0.002) | 0.541 ± 0.003 (**+0.001**) | — |
| naive (MSE, measured TF) | plain MSE + measured teacher-forcing labels + range-tagged excluded + rank censor -1 | 1,2,3 | 0.843 ± 0.002 (-0.002) | 0.468 ± 0.027 (-0.011) | 0.655 ± 0.002 (+0.001) | 0.593 ± 0.001 (-0.007) | 0.539 ± 0.002 (-0.000) | — |
| deep floor (-1, 1) | Tobit floor mu_f/sigma_f -0.14/0.5 -> -1.0/1.0 (also the posterior teacher-forcing label); sigma_y unchanged | 1,2,3 | 0.843 ± 0.001 (-0.002) | 0.475 ± 0.002 (-0.004) | 0.655 ± 0.002 (+0.001) | 0.604 ± 0.005 (+0.004) | 0.541 ± 0.002 (+0.001) | — |
| flat floor (0, 0.5) | Tobit floor mu_f/sigma_f -0.14/0.5 -> 0.0/0.5 (also the posterior teacher-forcing label); sigma_y unchanged | 1,2,3 | 0.845 ± 0.002 (-0.000) | 0.469 ± 0.015 (-0.010) | 0.655 ± 0.003 (+0.001) | 0.605 ± 0.003 (+0.005) | 0.539 ± 0.005 (-0.000) | — |
| no seq. head | incl_sequence_head_wt/mt True -> False | 1,2,3 | 0.842 ± 0.001 (-0.003) | 0.463 ± 0.013 (-0.016) | 0.656 ± 0.004 (+0.001) | 0.592 ± 0.008 (-0.007) | 0.544 ± 0.004 (**+0.005**) | — |
| no calibration heads | disable_calibration=True (raw sequence log-odds without calibration heads) | 1,2,3 | 0.841 ± 0.001 (-0.004) | 0.402 ± 0.021 (-0.078) | 0.651 ± 0.002 (-0.004) | 0.605 ± 0.006 (+0.005) | 0.530 ± 0.004 (**-0.009**) | — |
| WT LoRA r16 | lora_rank/alpha_wt 2/4 -> 16/16 (matching MT adapter) | 1,2,3 | 0.846 ± 0.003 (+0.000) | 0.440 ± 0.004 (-0.039) | 0.649 ± 0.003 (-0.006) | 0.595 ± 0.008 (-0.005) | 0.542 ± 0.001 (+0.003) | — |
| MT LoRA r2 | lora_rank/alpha_mt 16/16 -> 2/4 | 1,2,3 | 0.837 ± 0.004 (**-0.008**) | 0.452 ± 0.020 (-0.027) | 0.653 ± 0.005 (-0.001) | 0.597 ± 0.001 (-0.002) | 0.541 ± 0.004 (**+0.002**) | — |
| WT+MT LoRA r1/a2 | lora_rank/alpha_wt & mt -> 1/2 | 1,2,3 | 0.834 ± 0.002 (**-0.011**) | 0.438 ± 0.024 (-0.041) | 0.655 ± 0.001 (+0.001) | 0.604 ± 0.005 (+0.004) | 0.540 ± 0.000 (+0.001) | — |
| shared WT/MT LoRA | shared_adapter=True (single LoRA adapter for both WT and MT passes) | 1,2,3 | 0.835 ± 0.006 (**-0.010**) | 0.494 ± 0.014 (+0.015) | 0.648 ± 0.005 (-0.006) | — | 0.535 ± 0.013 (-0.004) | — |
| last 4 layers | LoRA applied only to last 4 transformer layers (last_n_layers_wt/mt = 4) | 1,2,3 | 0.838 ± 0.001 (-0.008) | 0.514 ± 0.008 (+0.035) | 0.646 ± 0.003 (-0.008) | 0.580 ± 0.004 (-0.020) | 0.529 ± 0.003 (**-0.011**) | — |
| QKV + out_proj only | LoRA targets restricted to attention QKV + out_proj (no MLP) | 1,2,3 | 0.841 ± 0.001 (-0.004) | 0.434 ± 0.021 (-0.046) | 0.645 ± 0.004 (**-0.010**) | 0.593 ± 0.009 (-0.007) | 0.534 ± 0.005 (**-0.005**) | — |
| MLP readout head | mlp_head=True (hidden=512) on LoRA-adapted ESM3 | 1,2,3/2,3 | 0.844 ± 0.000 (-0.001) | 0.360 ± 0.043 (**-0.119**) | 0.631 ± 0.001 (**-0.024**) | 0.521 ± 0.001 (**-0.082**) | 0.465 ± 0.008 (**-0.075**) | — |
| frozen ESM3 + MLP | freeze_backbone=True + MLP head (hidden=512, pLDDT=1, no cal., tf_mix=0) | 1,2,3 | 0.799 ± 0.001 (**-0.046**) | -0.008 ± 0.008 (**-0.487**) | 0.582 ± 0.005 (**-0.072**) | — | 0.418 ± 0.007 (**-0.122**) | — |
| frozen ESM3 + antisym. MLP | freeze_backbone=True + antisymmetric difference MLP (pLDDT=1, no cal., dual-pass) | 1,2,3 | 0.808 ± 0.002 (**-0.037**) | 0.266 ± 0.005 (**-0.213**) | 0.621 ± 0.004 (**-0.033**) | — | 0.500 ± 0.005 (**-0.040**) | — |
| sequence only | sequence_only=True (structure coordinates/tokens omitted) | 1,2,3 | 0.817 ± 0.002 (**-0.028**) | 0.089 ± 0.062 (**-0.390**) | 0.620 ± 0.002 (**-0.034**) | 0.558 ± 0.004 (**-0.042**) | 0.522 ± 0.004 (**-0.018**) | — |
| pLDDT = 1.0 | default_plddt_one=True (per_res_plddt = 1.0) | 1,2,3 | 0.847 ± 0.001 (+0.002) | 0.467 ± 0.019 (-0.012) | 0.658 ± 0.006 (+0.003) | 0.592 ± 0.010 (-0.008) | 0.541 ± 0.003 (+0.002) | — |
| AF2 pLDDT (infer) | plddt_mode=infer (predicted AF2 per-residue pLDDT) | 1,2,3 | 0.846 ± 0.002 (+0.001) | 0.441 ± 0.036 (-0.038) | 0.641 ± 0.004 (**-0.013**) | 0.567 ± 0.010 (-0.033) | 0.535 ± 0.003 (-0.005) | — |
| combined ablations | no range cells + floor (0, 0.5) + rank censor 0 + no pair loss + no seq. head | 1,2,3 | 0.843 ± 0.002 (-0.002) | 0.448 ± 0.010 (-0.031) | 0.649 ± 0.001 (**-0.005**) | 0.601 ± 0.008 (+0.002) | 0.544 ± 0.007 (**+0.004**) | — |
| half training domains (50%) | train_domain_frac 1.0 -> 0.5 (50% of Homology-Restricted training domains) | — | — | — | — | — | — | — |
| full MegaScale | train split splits_oct06_capped -> mega_splits (evaluated on its own test split) | 1,2,3 | 0.827 ± 0.002† | 0.507 ± 0.014† | 0.649 ± 0.003 (-0.006) | 0.586 ± 0.010 (-0.014) | 0.553 ± 0.006 (**+0.014**) | — |
| ESM-MSR, tested masked | ESM-MSR checkpoint evaluated with independent masking | 1,2,3 | 0.820 ± 0.001 (**-0.025**) | 0.427 ± 0.012 (**-0.052**) | 0.648 ± 0.005 (-0.006) | 0.582 ± 0.002 (-0.017) | 0.551 ± 0.003 (**+0.012**) | — |
| Indep. mask., tested unmasked | Independent-masking checkpoint evaluated unmasked | 1,2,3 | 0.819 ± 0.003 (**-0.026**) | 0.448 ± 0.033 (-0.031) | 0.642 ± 0.004 (**-0.013**) | 0.584 ± 0.006 (-0.016) | 0.521 ± 0.005 (**-0.018**) | — |

Cells: seed mean ± seed SD (ddof=1; Spearman's ρ). Parentheses: paired bootstrap Δ vs ESM-MSR across seeds 1–3 (B = 1,000; bold: 95% CI excludes 0). † Full MegaScale split evaluated on its own mega_splits test set.
