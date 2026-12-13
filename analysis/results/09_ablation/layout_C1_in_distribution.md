### C1_in_distribution

| Family | Change | Seeds | MegaScale test | MegaScale test singles | MegaScale test doubles | MegaScale test δΔΔG |
|---|---|---|---|---|---|---|
| ESM-MSR (reference) | reference recipe: unmasked WT and MT passes | 1,2,3 | 0.845 ± 0.000 | 0.833 ± 0.003 | 0.777 ± 0.005 | 0.479 ± 0.009 |
| ESM-MSR (WT-view only) | WT-view adapter only (wt_lora_pred on every variant) | 1,2,3 | 0.827 ± 0.003 (**-0.018**) | 0.833 ± 0.003 (+0.000) | 0.723 ± 0.004 (**-0.054**) | — |
| p1 masked | block_mask_wt/mt 0 -> 1 (independent single-site masking) | 1,2,3 | 0.835 ± 0.001 (**-0.010**) | 0.834 ± 0.003 (+0.001) | 0.747 ± 0.004 (**-0.030**) | 0.446 ± 0.034 (-0.033) |
| p1 MT marginal | p1 + MT pass marginal (block_marginal_mt) | 1,2,3 | 0.836 ± 0.002 (**-0.009**) | 0.835 ± 0.002 (+0.002) | 0.721 ± 0.006 (**-0.056**) | 0.429 ± 0.018 (-0.050) |
| shared masked marg., no cal./TF | p1 MT marginal + shared adapter + no calibration + tf_mix=0 | 1,2,3 | 0.832 ± 0.004 (-0.013) | 0.839 ± 0.003 (+0.007) | 0.713 ± 0.008 (**-0.064**) | 0.418 ± 0.013 (-0.061) |
| no pair loss | block_pair_weight 0.38 -> 0 | 1,2,3 | 0.843 ± 0.002 (-0.002) | 0.835 ± 0.002 (+0.002) | 0.768 ± 0.002 (-0.009) | 0.441 ± 0.018 (-0.038) |
| no rank loss | lambda_rank_wt/mt 0.5 -> 0 | 1,2,3 | 0.840 ± 0.005 (-0.005) | 0.830 ± 0.003 (-0.003) | 0.765 ± 0.008 (-0.012) | 0.448 ± 0.007 (-0.031) |
| no reg. loss (rank only) | lambda_reg_wt/mt 15 -> 0 (rank loss only) | 1,2,3 | 0.846 ± 0.003 (+0.001) | 0.833 ± 0.004 (+0.000) | 0.769 ± 0.011 (-0.009) | 0.429 ± 0.045 (-0.050) |
| rank censor 0 | rank_censor_threshold -1 -> 0 | 1,2,3 | 0.844 ± 0.001 (-0.001) | 0.835 ± 0.002 (**+0.002**) | 0.772 ± 0.005 (-0.005) | 0.458 ± 0.012 (-0.021) |
| no range-tagged cells | Tobit regression without the assay's range-tagged (<-1 / >5) cells (--reg_exclude_range) | 1,2,3 | 0.843 ± 0.002 (-0.002) | 0.833 ± 0.006 (+0.000) | 0.772 ± 0.005 (-0.005) | 0.455 ± 0.017 (-0.024) |
| MSE (no range-tagged) | Tobit NLL -> plain MSE on ddG, range-tagged cells excluded (--reg_nll none) | 1,2,3 | 0.841 ± 0.002 (**-0.004**) | 0.830 ± 0.002 (**-0.003**) | 0.771 ± 0.003 (-0.006) | 0.469 ± 0.021 (-0.010) |
| sigmoid head + MSE | Tobit NLL -> sigmoid range head + MSE (--reg_nll none --sigmoid_head) | 1,2,3 | 0.842 ± 0.001 (-0.003) | 0.830 ± 0.004 (-0.002) | 0.775 ± 0.004 (-0.002) | 0.476 ± 0.001 (-0.003) |
| measured TF labels | tf_label posterior -> measured (Tobit NLL retained) | 1,2,3 | 0.844 ± 0.001 (-0.001) | 0.831 ± 0.003 (-0.001) | 0.777 ± 0.005 (+0.000) | 0.448 ± 0.013 (-0.031) |
| no teacher forcing | tf_mix 1.0 -> 0.0 (no teacher-forced doubles) | 1,2,3 | 0.842 ± 0.001 (-0.003) | 0.833 ± 0.004 (+0.000) | 0.773 ± 0.005 (-0.004) | 0.430 ± 0.025 (-0.049) |
| naive (MSE, measured TF) | plain MSE + measured teacher-forcing labels + range-tagged excluded + rank censor -1 | 1,2,3 | 0.843 ± 0.002 (-0.002) | 0.830 ± 0.001 (-0.003) | 0.773 ± 0.002 (-0.004) | 0.468 ± 0.027 (-0.011) |
| deep floor (-1, 1) | Tobit floor mu_f/sigma_f -0.14/0.5 -> -1.0/1.0 (also the posterior teacher-forcing label); sigma_y unchanged | 1,2,3 | 0.843 ± 0.001 (-0.002) | 0.831 ± 0.003 (-0.001) | 0.772 ± 0.007 (-0.005) | 0.475 ± 0.002 (-0.004) |
| flat floor (0, 0.5) | Tobit floor mu_f/sigma_f -0.14/0.5 -> 0.0/0.5 (also the posterior teacher-forcing label); sigma_y unchanged | 1,2,3 | 0.845 ± 0.002 (-0.000) | 0.833 ± 0.003 (+0.000) | 0.775 ± 0.005 (-0.002) | 0.469 ± 0.015 (-0.010) |
| high floor (0.5, 1) | Tobit floor mu_f/sigma_f -0.14/0.5 -> 0.5/1.0 and rank_censor_threshold -1 -> 0.5 | 1,2,3 | 0.844 ± 0.002 (-0.001) | 0.833 ± 0.004 (+0.001) | 0.779 ± 0.004 (+0.001) | 0.451 ± 0.007 (-0.029) |
| no seq. head | incl_sequence_head_wt/mt True -> False | 1,2,3 | 0.842 ± 0.001 (-0.003) | 0.834 ± 0.001 (+0.001) | 0.763 ± 0.004 (-0.015) | 0.463 ± 0.013 (-0.016) |
| no calibration heads | disable_calibration=True (raw sequence log-odds without calibration heads) | 1,2,3 | 0.841 ± 0.001 (-0.004) | 0.831 ± 0.001 (-0.002) | 0.775 ± 0.004 (-0.002) | 0.402 ± 0.021 (-0.078) |
| WT LoRA r1 | lora_rank/alpha_wt 2/4 -> 1/2 (MT adapter unchanged at 16/16) | 1,2,3 | 0.842 ± 0.002 (**-0.003**) | 0.829 ± 0.001 (-0.004) | 0.774 ± 0.005 (-0.003) | 0.449 ± 0.010 (-0.030) |
| WT LoRA r16 | lora_rank/alpha_wt 2/4 -> 16/16 (matching MT adapter) | 1,2,3 | 0.846 ± 0.003 (+0.000) | 0.840 ± 0.002 (**+0.007**) | 0.773 ± 0.011 (-0.004) | 0.440 ± 0.004 (-0.039) |
| MT LoRA r2 | lora_rank/alpha_mt 16/16 -> 2/4 | 1,2,3 | 0.837 ± 0.004 (**-0.008**) | 0.832 ± 0.003 (-0.001) | 0.752 ± 0.008 (**-0.025**) | 0.452 ± 0.020 (-0.027) |
| WT+MT LoRA r1/a2 | lora_rank/alpha_wt & mt -> 1/2 | 1,2,3 | 0.834 ± 0.002 (**-0.011**) | 0.830 ± 0.001 (-0.003) | 0.742 ± 0.005 (**-0.035**) | 0.438 ± 0.024 (-0.041) |
| WT+MT LoRA r32/a32 | lora_rank/alpha_wt & mt -> 32/32 | 1,2,3 | 0.851 ± 0.002 (+0.005) | 0.845 ± 0.002 (**+0.012**) | 0.781 ± 0.011 (+0.003) | 0.490 ± 0.010 (+0.011) |
| shared WT/MT LoRA | shared_adapter=True (single LoRA adapter for both WT and MT passes) | 1,2,3 | 0.835 ± 0.006 (**-0.010**) | 0.836 ± 0.004 (+0.003) | 0.744 ± 0.022 (-0.033) | 0.494 ± 0.014 (+0.015) |
| residual MT LoRA | residual_mt_lora=True with frozen WT adapter initialized from ESM-MSR | 1 | 0.841 (-0.004) | 0.834 (+0.002) | 0.768 (-0.009) | 0.447 (-0.032) |
| last 4 layers | LoRA applied only to last 4 transformer layers (last_n_layers_wt/mt = 4) | 1,2,3 | 0.838 ± 0.001 (-0.008) | 0.831 ± 0.001 (-0.002) | 0.747 ± 0.003 (-0.030) | 0.514 ± 0.008 (+0.035) |
| QKV + out_proj only | LoRA targets restricted to attention QKV + out_proj (no MLP) | 1,2,3 | 0.841 ± 0.001 (-0.004) | 0.833 ± 0.002 (+0.000) | 0.756 ± 0.002 (-0.022) | 0.434 ± 0.021 (-0.046) |
| MLP readout head | mlp_head=True (hidden=512) on LoRA-adapted ESM3 | 1,2,3 | 0.844 ± 0.000 (-0.001) | 0.825 ± 0.003 (-0.007) | 0.789 ± 0.004 (+0.012) | 0.360 ± 0.043 (**-0.119**) |
| MLP readout head (reg., raw) | mlp_head=True (hidden=512, dropout=0.3, weight_decay=0.05, raw output, no calibration) | 1 | 0.840 (-0.006) | 0.824 (-0.009) | 0.781 (+0.004) | 0.276 (**-0.203**) |
| frozen ESM3 + MLP | freeze_backbone=True + MLP head (hidden=512, pLDDT=1, no cal., tf_mix=0) | 1,2,3 | 0.799 ± 0.001 (**-0.046**) | 0.790 ± 0.001 (**-0.043**) | 0.711 ± 0.014 (**-0.066**) | -0.008 ± 0.008 (**-0.487**) |
| frozen ESM3 + antisym. MLP | freeze_backbone=True + antisymmetric difference MLP (pLDDT=1, no cal., dual-pass) | 1,2,3 | 0.808 ± 0.002 (**-0.037**) | 0.808 ± 0.003 (**-0.025**) | 0.709 ± 0.010 (**-0.068**) | 0.266 ± 0.005 (**-0.213**) |
| sequence only | sequence_only=True (structure coordinates/tokens omitted) | 1,2,3 | 0.817 ± 0.002 (**-0.028**) | 0.793 ± 0.003 (**-0.040**) | 0.719 ± 0.009 (**-0.058**) | 0.089 ± 0.062 (**-0.390**) |
| pLDDT = 1.0 | default_plddt_one=True (per_res_plddt = 1.0) | 1,2,3 | 0.847 ± 0.001 (+0.002) | 0.836 ± 0.002 (**+0.004**) | 0.786 ± 0.006 (+0.009) | 0.467 ± 0.019 (-0.012) |
| AF2 pLDDT (infer) | plddt_mode=infer (predicted AF2 per-residue pLDDT) | 1,2,3 | 0.846 ± 0.002 (+0.001) | 0.832 ± 0.002 (-0.000) | 0.775 ± 0.010 (-0.002) | 0.441 ± 0.036 (-0.038) |
| combined ablations | no range cells + floor (0, 0.5) + rank censor 0 + no pair loss + no seq. head | 1,2,3 | 0.843 ± 0.002 (-0.002) | 0.832 ± 0.004 (-0.001) | 0.768 ± 0.006 (-0.009) | 0.448 ± 0.010 (-0.031) |
| half training domains (50%) | train_domain_frac 1.0 -> 0.5 (50% of Homology-Restricted training domains) | 1,2,3 | 0.837 ± 0.002 (**-0.009**) | 0.822 ± 0.004 (**-0.010**) | 0.759 ± 0.015 (-0.018) | 0.458 ± 0.012 (-0.021) |
| full MegaScale | train split splits_oct06_capped -> mega_splits (evaluated on its own test split) | 1,2,3 | 0.827 ± 0.002† | 0.821 ± 0.000† | 0.662 ± 0.014† | 0.507 ± 0.014† |
| ESM-MSR, tested masked | ESM-MSR checkpoint evaluated with independent masking | 1,2,3 | 0.820 ± 0.001 (**-0.025**) | 0.824 ± 0.003 (**-0.009**) | 0.704 ± 0.003 (**-0.073**) | 0.427 ± 0.012 (**-0.052**) |
| Indep. mask., tested unmasked | Independent-masking checkpoint evaluated unmasked | 1,2,3 | 0.819 ± 0.003 (**-0.026**) | 0.825 ± 0.001 (**-0.008**) | 0.729 ± 0.006 (**-0.048**) | 0.448 ± 0.033 (-0.031) |

Cells: seed mean ± seed SD (ddof=1; Spearman's ρ). Parentheses: paired bootstrap Δ vs ESM-MSR across seeds 1–3 (B = 1,000; bold: 95% CI excludes 0). † Full MegaScale split evaluated on its own mega_splits test set.
