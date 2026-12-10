| Benchmark | Metric | n | ESM-MSR ρ [95% CI] | ESM3ΔG ρ [95% CI] | Δρ = ESM-MSR − ESM3ΔG [95% CI, paired] | ESM3ΔG overlap (leak audit) |
|---|---|---|---|---|---|---|
| **Thermostability sets** | | | | | | |
| Ssym | pooled rho | 684 | 0.778  [0.736, 0.815] | 0.735  [0.683, 0.780] | +0.044  [+0.012, +0.076] | h.72 |
| S461 | pooled rho | 461 | 0.768  [0.722, 0.810] | 0.682  [0.622, 0.731] | +0.086  [+0.043, +0.132] | h.64 |
| K2369 | pooled rho | 2,369 | 0.719  [0.695, 0.741] | 0.598  [0.571, 0.627] | +0.121  [+0.097, +0.142] | H.007 h.26 |
| S783 | pooled rho | 783 | 0.707  [0.661, 0.750] | 0.653  [0.604, 0.703] | +0.053  [+0.014, +0.097] | h.44 |
| S2648 | pooled rho | 2,648 | 0.664  [0.638, 0.690] | 0.642  [0.618, 0.667] | +0.022  [+0.001, +0.045] | H.02 h.33 |
| Q3421 | pooled rho | 3,421 | 0.618  [0.593, 0.642] | 0.572  [0.543, 0.598] | +0.046  [+0.024, +0.068] | H.004 h.37 |
| S8754 | pooled rho | 8,754 | 0.617  [0.601, 0.633] | 0.543  [0.526, 0.558] | +0.075  [+0.061, +0.088] | H.01 h.31 |
| S571 | pooled rho | 571 | 0.415  [0.333, 0.488] | 0.511  [0.438, 0.581] | -0.096  [-0.153, -0.046] | P.01 H.005 h.33 |
| PTMUL | pooled rho | 914 | 0.592  [0.541, 0.637] | 0.409  [0.352, 0.465] | +0.183  [+0.145, +0.220] | H.009 h.34 |
| PTMUL-D | pooled rho | 536 | 0.596  [0.534, 0.654] | 0.482  [0.414, 0.548] | +0.115  [+0.063, +0.165] | H.01 h.32 |
| M1261 | pooled rho | 1,261 | 0.611  [0.572, 0.648] | 0.507  [0.465, 0.550] | +0.103  [+0.068, +0.138] | H.01 h.44 |
| **DMS sets** | | | | | | |
| DLG4 bind. | pooled rho | 8,251 | 0.734  [0.722, 0.746] | 0.766  [0.758, 0.774] | -0.032  [-0.041, -0.022] | – |
| GRB2 bind. | pooled rho | 33,441 | 0.631  [0.624, 0.638] | 0.646  [0.639, 0.652] | -0.014  [-0.020, -0.009] | – |
| MYO | pooled rho | 5,905 | 0.638  [0.619, 0.656] | 0.594  [0.575, 0.612] | +0.044  [+0.034, +0.054] | h1 |
| **Domainome** | | | | | | |
| Domainome (held-out domains) | mean per-domain rho | 436 | 0.540  [0.526, 0.553] | 0.501  [0.484, 0.519] | +0.038  [+0.026, +0.050] | P.005 H.22 h.51 |
| **ProteinGym (held-out assays)** | | | | | | |
| PG average | mean per-assay rho | 176 | 0.507  [0.472, 0.539] | 0.372  [0.333, 0.412] | +0.135  [+0.111, +0.161] | P.003 H.02 h.33 |
| Stability | mean per-assay rho | 37 | 0.827  [0.786, 0.865] | 0.788  [0.732, 0.837] | +0.039  [+0.018, +0.064] | P.003 H.02 h.33 |
| Expression | mean per-assay rho | 18 | 0.519  [0.439, 0.584] | 0.320  [0.228, 0.399] | +0.199  [+0.138, +0.264] | – |
| Activity | mean per-assay rho | 38 | 0.442  [0.387, 0.495] | 0.304  [0.252, 0.360] | +0.138  [+0.105, +0.176] | – |
| Binding | mean per-assay rho | 13 | 0.350  [0.222, 0.458] | 0.188  [0.027, 0.332] | +0.162  [+0.076, +0.250] | – |
| OrganismalFitness | mean per-assay rho | 70 | 0.397  [0.352, 0.442] | 0.259  [0.203, 0.313] | +0.137  [+0.102, +0.172] | – |
| **MGnify / Rocklin (not held out for ESM3ΔG)** | | | | | | |
| MGnify | pooled rho | 612,406 | 0.644  [0.642, 0.646] | 0.697  [0.695, 0.699] | -0.053  (separate intervals) | same source |
| Rocklin designs | pooled rho | 109,581 | 0.454  [0.448, 0.461] | 0.510  [0.505, 0.515] | -0.056  (separate intervals) | same source |
| MGnify | mean per-scaffold rho | 5,505 | 0.677  [0.670, 0.684] | 0.731  [0.725, 0.737] | -0.054  (separate intervals) | same source |
| Rocklin designs | mean per-scaffold rho | 618 | 0.273  [0.252, 0.294] | 0.362  [0.340, 0.384] | -0.089  (separate intervals) | same source |

ESM-MSR: deployed readout (WT-view on singles, Dual-view where multi-mutants are scored), seeds 1-3 averaged; ESM3ΔG: one run, direct prediction. Δρ intervals: paired bootstrap (B = 1,000, seeds resampled; mutation level for thermostability & DMS, domain level for Domainome, category-stratified assays × seeds for ProteinGym; MGnify & Rocklin: separate scaffold bootstraps). ESM3ΔG is fine-tuned on MGnify stability data (960,216 sequences), so MGnify & Rocklin are not held out for it. Green / red: Δρ interval excludes 0 (ESM-MSR higher / lower).
