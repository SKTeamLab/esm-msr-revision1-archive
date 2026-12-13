| family | label | n_cells | sig_better | sig_worse |
| --- | --- | --- | --- | --- |
| FINAL_p1 | Independent single-site masking | 48 | 2 | 11 |
| FINAL_p1_marg | WT independent + MT marginal | 45 | 0 | 17 |
| FINAL_p1_naive_marg | Shared masked marg., no cal./TF | 45 | 3 | 21 |
| FINAL_p0_pw0 | No pair loss | 45 | 0 | 0 |
| FINAL_p0_norank | No rank loss | 45 | 1 | 2 |
| FINAL_p0_noreg | No regression loss (rank only) | 45 | 0 | 0 |
| FINAL_p0_rcthr0 | Rank censor threshold 0 | 45 | 4 | 0 |
| FINAL_p0_norange | Exclude range-tagged cells | 45 | 0 | 0 |
| FINAL_p0_mse | Plain MSE (no Tobit NLL) | 45 | 1 | 9 |
| FINAL_p0_sigmoid_mse | Sigmoid range head + MSE | 45 | 0 | 5 |
| FINAL_p0_noposttf | Measured TF labels | 45 | 0 | 0 |
| FINAL_p0_notf | No teacher forcing | 45 | 2 | 1 |
| FINAL_p0_naive | Naive (MSE, measured TF) | 45 | 0 | 5 |
| FINAL_p0_deepfloor | Deep floor (−1, 1) | 45 | 0 | 0 |
| FINAL_p0_floor0 | Flat floor (0, 0.5) | 45 | 0 | 0 |
| FINAL_p0_tobit05 | Tobit floor (0.5, 1) | 45 | 3 | 0 |
| FINAL_p0_noseqhwm | No sequence head | 45 | 2 | 2 |
| FINAL_p0_nocal | No calibration heads | 45 | 0 | 7 |
| FINAL_p0_wtr1 | WT LoRA rank 1 / alpha 2 | 45 | 2 | 3 |
| FINAL_p0_wtr16 | WT LoRA rank 16 / alpha 16 | 45 | 4 | 3 |
| FINAL_p0_r2a4 | MT LoRA rank 2 / alpha 4 | 45 | 2 | 7 |
| FINAL_p0_r1a2 | WT+MT LoRA rank 1 / alpha 2 | 45 | 1 | 9 |
| FINAL_p0_r32a32 | WT+MT LoRA rank 32 / alpha 32 | 45 | 7 | 2 |
| FINAL_p0_shared | Shared WT/MT LoRA | 45 | 1 | 7 |
| FINAL_p0_res_mt | Residual MT LoRA (frozen WT) | 45 | 2 | 0 |
| FINAL_p0_last4 | Last 4 layers LoRA | 45 | 0 | 10 |
| FINAL_p0_qkv_outproj | QKV + out_proj LoRA only | 45 | 0 | 11 |
| FINAL_p0_mlp_probe | MLP readout head | 45 | 0 | 23 |
| FINAL_p0_mlp_probe_reg | MLP readout head (reg., raw) | 45 | 0 | 21 |
| FINAL_p0_frozen_nn | Frozen ESM3 + MLP | 47 | 0 | 39 |
| FINAL_p0_frozen_antisym | Frozen ESM3 + antisym. MLP | 48 | 0 | 38 |
| FINAL_p0_seqonly | Sequence only (no structure) | 45 | 0 | 31 |
| FINAL_p0_plddt1 | pLDDT = 1.0 | 45 | 1 | 3 |
| FINAL_p0_plddt_infer | Predicted AF2 pLDDT | 45 | 0 | 8 |
| FINAL_p0_bestabl | Combined ablations | 45 | 3 | 1 |
| FINAL_p0_halfdata | Half training domains (50%) | 45 | 0 | 9 |
| FINAL_p0_mega | Full MegaScale split | 33 | 3 | 1 |
