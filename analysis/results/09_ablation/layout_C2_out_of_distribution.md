### C2_out_of_distribution

| Family | Change | Seeds | Ext. singles (10) | PTMUL/-D | Domainome | Domainome low-id | PG avg | PG avg low-id | PG Stab. low-id |
|---|---|---|---|---|---|---|---|---|---|
| ESM-MSR (reference) | reference recipe: unmasked WT and MT passes | 1,2,3 | 0.654 ± 0.004 | 0.600 ± 0.004 | 0.540 ± 0.004 | 0.540 ± 0.004 | 0.507 ± 0.002 | 0.507 ± 0.002 | 0.827 ± 0.001 |
| ESM-MSR (WT-view only) | WT-view adapter only (wt_lora_pred on every variant) | 1,2,3 | 0.654 ± 0.004 (+0.000) | 0.588 ± 0.003 (-0.012) | 0.540 ± 0.004 (+0.000) | 0.540 ± 0.004 (+0.000) | 0.507 ± 0.002 (+0.000) | 0.507 ± 0.002 (+0.000) | 0.813 ± 0.002 (**-0.014**) |
| p1 masked | block_mask_wt/mt 0 -> 1 (independent single-site masking) | 1,2,3 | 0.647 ± 0.005 (-0.007) | 0.577 ± 0.007 (-0.022) | 0.540 ± 0.006 (+0.000) | 0.540 ± 0.006 (+0.000) | 0.503 ± 0.002 (**-0.004**) | 0.503 ± 0.002 | 0.821 ± 0.002 |
| p1 MT marginal | p1 + MT pass marginal (block_marginal_mt) | 1,2,3 | 0.644 ± 0.004 (**-0.010**) | 0.569 ± 0.012 (-0.031) | 0.540 ± 0.006 (+0.001) | 0.540 ± 0.006 (+0.001) | — | — | — |
| shared masked marg., no cal./TF | p1 MT marginal + shared adapter + no calibration + tf_mix=0 | 1,2,3 | 0.636 ± 0.011 (**-0.018**) | 0.550 ± 0.007 (**-0.050**) | 0.529 ± 0.003 (**-0.010**) | 0.529 ± 0.003 (**-0.010**) | — | — | — |
| no pair loss | block_pair_weight 0.38 -> 0 | 1,2,3 | 0.656 ± 0.003 (+0.001) | 0.604 ± 0.009 (+0.004) | 0.539 ± 0.004 (-0.001) | 0.539 ± 0.004 (-0.001) | — | — | — |
| no rank loss | lambda_rank_wt/mt 0.5 -> 0 | 1,2,3 | 0.658 ± 0.002 (+0.003) | 0.602 ± 0.003 (+0.002) | 0.541 ± 0.003 (+0.002) | 0.541 ± 0.003 (+0.002) | — | — | — |
| no reg. loss (rank only) | lambda_reg_wt/mt 15 -> 0 (rank loss only) | 1,2,3 | 0.651 ± 0.003 (-0.003) | 0.587 ± 0.002 (-0.012) | 0.540 ± 0.002 (+0.001) | 0.540 ± 0.002 (+0.001) | — | — | — |
| rank censor 0 | rank_censor_threshold -1 -> 0 | 1,2,3 | 0.653 ± 0.005 (-0.001) | 0.607 ± 0.006 (+0.007) | 0.541 ± 0.004 (**+0.001**) | 0.541 ± 0.004 (**+0.001**) | — | — | — |
| no range-tagged cells | Tobit regression without the assay's range-tagged (<-1 / >5) cells (--reg_exclude_range) | 1,2,3 | 0.653 ± 0.004 (-0.001) | 0.593 ± 0.009 (-0.006) | 0.543 ± 0.001 (+0.003) | 0.543 ± 0.001 (+0.003) | — | — | — |
| MSE (no range-tagged) | Tobit NLL -> plain MSE on ddG, range-tagged cells excluded (--reg_nll none) | 1,2,3 | 0.654 ± 0.001 (-0.000) | 0.593 ± 0.006 (-0.006) | 0.538 ± 0.002 (-0.001) | 0.538 ± 0.002 (-0.001) | — | — | — |
| sigmoid head + MSE | Tobit NLL -> sigmoid range head + MSE (--reg_nll none --sigmoid_head) | 1,2,3 | 0.654 ± 0.004 (-0.001) | 0.600 ± 0.002 (+0.001) | 0.540 ± 0.003 (+0.001) | 0.540 ± 0.003 (+0.001) | — | — | — |
| measured TF labels | tf_label posterior -> measured (Tobit NLL retained) | 1,2,3 | 0.653 ± 0.005 (-0.001) | 0.598 ± 0.006 (-0.001) | 0.542 ± 0.002 (+0.003) | 0.542 ± 0.002 (+0.003) | — | — | — |
| no teacher forcing | tf_mix 1.0 -> 0.0 (no teacher-forced doubles) | 1,2,3 | 0.653 ± 0.005 (-0.001) | 0.598 ± 0.007 (-0.002) | 0.541 ± 0.003 (**+0.001**) | 0.541 ± 0.003 (**+0.001**) | — | — | — |
| naive (MSE, measured TF) | plain MSE + measured teacher-forcing labels + range-tagged excluded + rank censor -1 | 1,2,3 | 0.655 ± 0.002 (+0.001) | 0.593 ± 0.001 (-0.007) | 0.539 ± 0.002 (-0.000) | 0.539 ± 0.002 (-0.000) | — | — | — |
| deep floor (-1, 1) | Tobit floor mu_f/sigma_f -0.14/0.5 -> -1.0/1.0 (also the posterior teacher-forcing label); sigma_y unchanged | 1,2,3 | 0.655 ± 0.002 (+0.001) | 0.604 ± 0.005 (+0.004) | 0.541 ± 0.002 (+0.001) | 0.541 ± 0.002 (+0.001) | — | — | — |
| flat floor (0, 0.5) | Tobit floor mu_f/sigma_f -0.14/0.5 -> 0.0/0.5 (also the posterior teacher-forcing label); sigma_y unchanged | 1,2,3 | 0.655 ± 0.003 (+0.001) | 0.605 ± 0.003 (+0.005) | 0.539 ± 0.005 (-0.000) | 0.539 ± 0.005 (-0.000) | — | — | — |
| high floor (0.5, 1) | Tobit floor mu_f/sigma_f -0.14/0.5 -> 0.5/1.0 and rank_censor_threshold -1 -> 0.5 | 1,2,3 | 0.654 ± 0.005 (+0.000) | 0.609 ± 0.002 (+0.010) | 0.544 ± 0.003 (**+0.004**) | 0.544 ± 0.003 (**+0.004**) | — | — | — |
| no seq. head | incl_sequence_head_wt/mt True -> False | 1,2,3 | 0.656 ± 0.004 (+0.001) | 0.592 ± 0.008 (-0.007) | 0.544 ± 0.004 (**+0.005**) | 0.544 ± 0.004 (**+0.005**) | — | — | — |
| no calibration heads | disable_calibration=True (raw sequence log-odds without calibration heads) | 1,2,3 | 0.651 ± 0.002 (-0.004) | 0.605 ± 0.006 (+0.005) | 0.530 ± 0.004 (**-0.009**) | 0.530 ± 0.004 (**-0.009**) | — | — | — |
| WT LoRA r1 | lora_rank/alpha_wt 2/4 -> 1/2 (MT adapter unchanged at 16/16) | 1,2,3 | 0.655 ± 0.002 (+0.001) | 0.601 ± 0.005 (+0.002) | 0.541 ± 0.002 (+0.002) | 0.541 ± 0.002 (+0.002) | — | — | — |
| WT LoRA r16 | lora_rank/alpha_wt 2/4 -> 16/16 (matching MT adapter) | 1,2,3 | 0.649 ± 0.003 (-0.006) | 0.595 ± 0.008 (-0.005) | 0.542 ± 0.001 (+0.003) | 0.542 ± 0.001 (+0.003) | — | — | — |
| MT LoRA r2 | lora_rank/alpha_mt 16/16 -> 2/4 | 1,2,3 | 0.653 ± 0.005 (-0.001) | 0.597 ± 0.001 (-0.002) | 0.541 ± 0.004 (**+0.002**) | 0.541 ± 0.004 (**+0.002**) | — | — | — |
| WT+MT LoRA r1/a2 | lora_rank/alpha_wt & mt -> 1/2 | 1,2,3 | 0.655 ± 0.001 (+0.001) | 0.604 ± 0.005 (+0.004) | 0.540 ± 0.000 (+0.001) | 0.540 ± 0.000 (+0.001) | — | — | — |
| WT+MT LoRA r32/a32 | lora_rank/alpha_wt & mt -> 32/32 | 1,2,3 | 0.647 ± 0.002 (-0.007) | 0.589 ± 0.004 (-0.010) | 0.539 ± 0.005 (-0.001) | 0.539 ± 0.005 (-0.001) | — | — | — |
| shared WT/MT LoRA | shared_adapter=True (single LoRA adapter for both WT and MT passes) | 1,2,3 | 0.648 ± 0.005 (-0.006) | 0.592 ± 0.011 (-0.008) | 0.535 ± 0.013 (-0.004) | 0.535 ± 0.013 (-0.004) | — | — | — |
| residual MT LoRA | residual_mt_lora=True with frozen WT adapter initialized from ESM-MSR | 1 | 0.658 (+0.004) | 0.590 (-0.010) | 0.543 (**+0.003**) | 0.543 (**+0.003**) | — | — | — |
| last 4 layers | LoRA applied only to last 4 transformer layers (last_n_layers_wt/mt = 4) | 1,2,3 | 0.646 ± 0.003 (-0.008) | 0.580 ± 0.004 (-0.020) | 0.529 ± 0.003 (**-0.011**) | 0.529 ± 0.003 (**-0.011**) | — | — | — |
| QKV + out_proj only | LoRA targets restricted to attention QKV + out_proj (no MLP) | 1,2,3 | 0.645 ± 0.004 (**-0.010**) | 0.593 ± 0.009 (-0.007) | 0.534 ± 0.005 (**-0.005**) | 0.534 ± 0.005 (**-0.005**) | — | — | — |
| MLP readout head | mlp_head=True (hidden=512) on LoRA-adapted ESM3 | 1,2,3 | 0.631 ± 0.001 (**-0.024**) | 0.516 ± 0.010 (**-0.084**) | 0.465 ± 0.008 (**-0.075**) | 0.465 ± 0.008 (**-0.075**) | — | — | — |
| MLP readout head (reg., raw) | mlp_head=True (hidden=512, dropout=0.3, weight_decay=0.05, raw output, no calibration) | 1 | 0.633 (**-0.022**) | 0.515 (**-0.085**) | 0.474 (**-0.065**) | 0.474 (**-0.065**) | — | — | — |
| frozen ESM3 + MLP | freeze_backbone=True + MLP head (hidden=512, pLDDT=1, no cal., tf_mix=0) | 1,2,3 | 0.582 ± 0.005 (**-0.072**) | 0.455 ± 0.008 (**-0.145**) | 0.418 ± 0.007 (**-0.122**) | 0.418 ± 0.007 (**-0.122**) | — | — | — |
| frozen ESM3 + antisym. MLP | freeze_backbone=True + antisymmetric difference MLP (pLDDT=1, no cal., dual-pass) | 1,2,3 | 0.621 ± 0.004 (**-0.033**) | 0.513 ± 0.007 (**-0.087**) | 0.500 ± 0.005 (**-0.040**) | 0.500 ± 0.005 (**-0.040**) | 0.450 ± 0.003 (**-0.057**) | 0.450 ± 0.003 | 0.789 ± 0.000 |
| sequence only | sequence_only=True (structure coordinates/tokens omitted) | 1,2,3 | 0.620 ± 0.002 (**-0.034**) | 0.558 ± 0.004 (-0.042) | 0.522 ± 0.004 (**-0.018**) | 0.522 ± 0.004 (**-0.018**) | — | — | — |
| pLDDT = 1.0 | default_plddt_one=True (per_res_plddt = 1.0) | 1,2,3 | 0.658 ± 0.006 (+0.003) | 0.592 ± 0.010 (-0.008) | 0.541 ± 0.003 (+0.002) | 0.541 ± 0.003 (+0.002) | — | — | — |
| AF2 pLDDT (infer) | plddt_mode=infer (predicted AF2 per-residue pLDDT) | 1,2,3 | 0.641 ± 0.004 (**-0.013**) | 0.567 ± 0.010 (-0.033) | 0.535 ± 0.003 (-0.005) | 0.535 ± 0.003 (-0.005) | — | — | — |
| combined ablations | no range cells + floor (0, 0.5) + rank censor 0 + no pair loss + no seq. head | 1,2,3 | 0.649 ± 0.001 (**-0.005**) | 0.601 ± 0.008 (+0.002) | 0.544 ± 0.007 (**+0.004**) | 0.544 ± 0.007 (**+0.004**) | — | — | — |
| half training domains (50%) | train_domain_frac 1.0 -> 0.5 (50% of Homology-Restricted training domains) | 1,2,3 | 0.650 ± 0.004 (-0.004) | 0.590 ± 0.012 (-0.010) | 0.538 ± 0.004 (-0.002) | 0.538 ± 0.004 (-0.002) | — | — | — |
| full MegaScale | train split splits_oct06_capped -> mega_splits (evaluated on its own test split) | 1,2,3 | 0.649 ± 0.003 (-0.006) | 0.586 ± 0.010 (-0.014) | 0.553 ± 0.006 (**+0.014**) | 0.553 ± 0.006 (**+0.014**) | — | — | — |
| ESM-MSR, tested masked | ESM-MSR checkpoint evaluated with independent masking | 1,2,3 | 0.648 ± 0.005 (-0.006) | 0.582 ± 0.002 (-0.017) | 0.551 ± 0.003 (**+0.012**) | 0.551 ± 0.003 (**+0.012**) | — | — | — |
| Indep. mask., tested unmasked | Independent-masking checkpoint evaluated unmasked | 1,2,3 | 0.642 ± 0.004 (**-0.013**) | 0.584 ± 0.006 (-0.016) | 0.521 ± 0.005 (**-0.018**) | 0.521 ± 0.005 (**-0.018**) | — | — | — |

Cells: seed mean ± seed SD (ddof=1; Spearman's ρ). Parentheses: paired bootstrap Δ vs ESM-MSR across seeds 1–3 (B = 1,000; bold: 95% CI excludes 0). † Full MegaScale split evaluated on its own mega_splits test set.
