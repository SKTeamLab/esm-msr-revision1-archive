# Agent Checklist & Mandatory Analysis Conventions (`analysis/`)

Every agent or contributor editing evaluation scripts, scoring tables, statistical tests, or figures in `analysis/` **must verify all rules below** before writing code or reporting numbers.

---

## 1. Singles-Trained vs. Doubles-Trained Model Views
- **Single-mutant datasets / assays**: always score the **singles-trained** version of every two-version model:
  - `ESM-MSR`: **WT-view** (`wt_lora_pred`)
  - `Mutate Everything`: **Stage 1** (`me1`)
  - `ThermoMPNN`: **ThermoMPNN** (single-additive, `tmpnn`)
  - `SPURS`: **SPURS** (single-additive, `spurs`)
- **Multi-mutant datasets / assays** (doubles & higher-order, e.g., MegaScale doubles, `PTMUL`, `PTMUL-D`, ProteinGym multi-mutant assays, MGnify/Rocklin multi-mutants): always score the **doubles-trained / multi-mutant** version:
  - `ESM-MSR`: **Dual-view** (`combined_pred`)
  - `Mutate Everything`: **Stage 2** (`me2`)
  - `ThermoMPNN`: **ThermoMPNN-D** (`tmpnnd`, applied to doubles; additive on higher-order)
  - `SPURS`: **SPURS-multi** (`spursm`)
- Never mix a singles-only model onto a multi-mutant benchmark (except in explicitly labelled additive/epistasis baselines) or a Dual-view/Stage-2 model onto a single-mutant-only benchmark (such as Domainome or single-mutant external $\Delta\Delta G$ sets).

## 2. ESM3 Zero-Shot Convention (`ESM3-small-open` = independent-masked, `pLDDT = 1.0`, no calibration)
- **Default throughout the manuscript**: **`ESM3-small-open`** (and all zero-shot ESM3 baselines: `ESM3-small-open`, `ESM3-medium`, `ESM3-large`) uses **independent-masked true zero-shot** scoring — **`--mask_strategy independent`**, **`--disable_calibration`** (raw ESM3 log-odds, identical to official `ESM3_sm_open_v0.logits()`, matching public ProteinGym `ESM3` to $r > 0.9997$), and **`--plddt_mode one`** (`per_res_plddt = 1.0` wherever structure coordinates are finite, `0.0` at BOS/EOS/missing coordinates), loaded from `esm3_zeroshot_catalog/esm3-small-open-true-zs/independent/`.
- **Labels**: call it simply **`ESM3-small-open`** (never `ESM3-small-open (σ = 0)`), and omit `"indep."` from ESM3 labels (`ESM3-small-open`, `ESM3-medium`, `ESM3-large`) since independent masking is assumed by default.
- **`ESM-MSR σ = 0` (previously called `ESM3-small-open (σ = 0)`)**: the unmasked, `pLDDT = 0`, calibration-enabled $\sigma = 0$ readout of an `ESM-MSR` checkpoint (`--sigma 0 --plddt_mode zero`, calibration heads active) is called **`ESM-MSR σ = 0`** and is **omitted from figures** (retained only for prose/SI tables when discussed) because it underperforms and visually overlaps true zero-shot `ESM3-small-open` / `ESMC-600M`. Leaving calibration heads active at $\sigma = 0$ applies MegaScale-fitted affine parameters (`cal_wt` and `cal_mt` have distinct scales, skewing Dual-view WT/MT weighting from 50/50 to ~61/39 and artificially lowering kcal/mol RMSE); `esm_msr.inference.warn_sigma_zero_settings` warns whenever $\sigma = 0$ is invoked without `--disable_calibration` or with `--plddt_mode zero`.
- **Consistency across Figure 3c**: Figure 3c (`Δρ versus ESM3-small-open`, `proteingym.py` `load_sigma_pgym`) also uses canonical **independent-masked** `ESM3-small-open` (`ESM3_S0_PGYM_{WT,COMB}`, `pLDDT = 1.0`, calibration disabled) so every figure and table in the manuscript uses one unified definition of `ESM3-small-open`.
- `plddt_mode` defaults to **`zero`** (`per_res_plddt=None`, ESM3's zero-filled default) for legacy `FINAL_p0` checkpoints so manuscript `ESM-MSR` inference stays 100% bit-exact with training. Pass `--plddt_mode one` (or `infer`) explicitly for zero-shot ESM3 or `plddt=1.0` training/inference.

## 3. Rosetta Raw-Output Energy Scaling (`1 / 2.94`)
- **Rosetta Cartesian $\Delta\Delta G$ predictions must always be scaled by `1 / 2.94`** (REU $\to$ kcal/mol) whenever scored from raw Rosetta outputs (critical for RMSE/MAE, calibration, and any scale-sensitive metric; verify sign convention too so stabilizing/destabilizing direction matches the target).

## 4. External Dataset Holdout Filter (Four-Part Sequence + Structure Rule)
- Whenever evaluating held-out external datasets (**ProteinGym**, **Domainome**, **MGnify**, **Rocklin *de novo* designs**), **always apply the exact four-part sequence + structure homology filter** against the 172 capped MegaScale training libraries (`analysis/reference/tsuboyama_rule_flags.csv`, loaded via `msr_analysis.heldout.excluded(dataset)` / `keep_ids(dataset)`):
  1. **MMseqs2 E-value** $\le 10^{-3}$
  2. **BLOSUM62 shorter-sequence local identity** $> 0.40$
  3. **Foldseek E-value** $\le 10^{-3}$
  4. **Foldseek $\text{TM}_{\max}$** (shorter-chain normalized) $> 0.70$
- Exclude any protein/assay meeting **any** of the four criteria. Never fall back to a sequence-only filter, an uncalibrated aligned-column `fident` filter, or a "drop Tsuboyama by name" heuristic.
- **No artificial `PG_DROP` subsetting on ProteinGym**: evaluate on all **176** non-homologous ProteinGym assays (`217 - 41` homologous). If an external baseline has missing/`NaN` assays on $>1{,}800$-aa proteins, average over its scored assays and report exact `n_scored` rather than dropping those assays from models that scored them.

## 5. Canonical Model Ordering & Inclusion
Always arrange models in this exact group order (and use the immutable colors/markers in `analysis/msr_analysis/models.py`):
1. **Zero-shot** *(ending with ESM3)*:
   - `ProSST`, `ProteinMPNN`, `ESM3-small-open`
2. **Transfer-learned / retrained on Homology-Restricted MegaScale** *(starting with ESM-MSR, monotonic `σ = 0 → 0.5 → 1` when LoRA scaling is shown)*:
   - `ESM-MSR σ=0.5` *(when shown)*, `ESM-MSR`, `Mutate Everything`, `ThermoMPNN`, `SPURS`
3. **Externally supervised (not trained on MegaScale, where relevant)**:
   - `GeoDDG-3D`, `Rosetta`, `ESM3ΔG`
4. **Supplement-only (unsplit MegaScale-trained, only when explicitly requested)**:
   - `ESMtherm*`, `IFUM*`, `DDGemb`, `DDMut`
   - **Do NOT include `SPURS published*`** — it is retired and not relevant.

## 6. Mandatory Tobit Observation Link Whenever $\Delta G_{\text{wt}}$ Is Available
- **ESM-MSR must always use the Tobit observation link** $h(\Delta G_{\text{wt}} + \widehat{\Delta\Delta G}) - \Delta G_{\text{wt}}$ (`msr_analysis/tobit.py`, `esm_msr.val_stats.tobit_link(**TOBIT)`) whenever wild-type stability $\Delta G_{\text{wt}}$ is available — specifically on **all MegaScale splits** (Homology-Restricted `capped` and `mega_splits`), **MGnify**, and **Rocklin *de novo* designs**, all measured by the same lab with the same cDNA proteolysis assay.
- Never report unlinked latent ESM-MSR as the primary row on MegaScale, MGnify, or Rocklin (especially for RMSE/MAE, Pearson $r$, or pooled $\rho$ across scaffolds, where unlinked latent predictions incur large floor-saturation error against censored proteolysis measurements).
- In supplementary tables reporting RMSE on these cDNA proteolysis benchmarks, you may additionally include an **`ESM-MSR (unlinked)`** row directly below `ESM-MSR` that is blank (`---`) in every column except RMSE, showing the raw latent RMSE for transparency.

## 7. Additional Consistent Conventions Across the Repository
- **Triplicate seed averaging & joint `[cluster/assay × seed]` bootstrap**: average across seeds 1–3 for all retrained models (`ESM-MSR`, `Mutate Everything`, `ThermoMPNN`, `SPURS`) and `ProteinMPNN` (whose 3 stochastic decoding-order runs serve strictly as ProteinMPNN's version of triplicate seeds; within each replicate seed, ProteinMPNN uses **$N$ decoding orders for $N$ mutations** — One-shot for singles, Two-shot for doubles). Always resample replicate seeds **jointly** with proteins/assays in bootstrap CIs and paired $p$-values (see `analysis/docs/SEED_AUDIT.md`).
- **Censoring & wild-type backgrounds on MegaScale**: filter out censored rows (`cens == 0`) for numeric $\Delta\Delta G$ evaluation and distinguish wild-type-backbone libraries from stabilizing mutant-background libraries per `docs/BENCHMARKS_OCT2026.md`.
- **Per-mutation calibration bias**: always enforce `tie_mt_scale=False`, `per_mutation_bias=True` (bias applied once per mutated position, not once per variant).
- **Atomic cache & file writes**: always write caches and outputs via `msr_analysis.paths.atomic_to_csv` / `atomic_pickle_dump` / `atomic_write_text` so worktree symlinks are never mutated in place.
- **Git worktree discipline**: perform edits, commits, and tests in a dedicated `git worktree` on a feature branch rather than editing the primary checkout directly unless explicitly requested.

## 8. Three-Tier Context-Aware Bootstrap Policy
There must always be **one single uniform bootstrap replicate count `B`** across every bootstrapped figure, pipeline, p-value table, and SI table within a build (never mix `B = 200`, `B = 1,000`, and `B = 10,000` across panels or datasets). Unless the user explicitly specifies `B`, choose `B` according to workflow context:
- **Draft (`B = 100`, `--fast`, `compute_pvals=False` on scatter grids)**: whenever iterating on figure layouts, model definitions, or building a narrative.
- **Pre-publication (`B = 1,000`)**: whenever updating established figures (not iterating) or finalizing a branch for merge.
- **Publication (`B = 10,000`)**: **mandatory before final manuscript publication — absolutely every bootstrapped pipeline, figure, p-value table, and SI table MUST be run uniformly at `B = 10,000` before publishing** (never run `B = 10,000` during routine iteration unless explicitly requested by the user).
- Ensure every CLI `--only` substage and standalone script respects `--fast` / `--B` without hidden `min(B, ...)` / `max(B, ...)` overrides.

## 9. Clean Main & Supplementary Figures + Separate Text Annotation Files
- **Never embed figure titles or caption/footnote text** (`fig.suptitle`, panel subtitle banners, or bottom figure footnotes) inside main-text (`analysis/results/00_main_text_figs/`) or supplementary (`analysis/results/00_supplementary_figs/`) figure images. Keep only bold panel letters (`a`, `b`, …), axis labels, legends, and compact in-panel plot statistics.
- **Always write separate plain-text annotation files** containing that content alongside the figures (e.g., `analysis/results/00_main_text_figs/annotations/<fig>.txt` / `<fig>_panel_<letter>.txt` and `analysis/results/00_supplementary_figs/annotations/<fig>.txt`) via `atomic_write_text`.

## 10. Manuscript Naming: Always Use `ESM-MSR` (Never `FINAL_p0`)
- `FINAL_p0` is strictly an internal/backend checkpoint family identifier—it is the main **`ESM-MSR`** model assessed in the manuscript.
- **Never** refer to it as `FINAL_p0` in user-facing responses, figure legends, plot callouts, tables, companion `annotations/*.txt` files, or manuscript-facing documentation. Always use **`ESM-MSR`** (or "the main model" / an appropriate contextual label such as `ESM-MSR (latent)`, `ESM-MSR (naive, uncensored)`, `ESM-MSR (rank censor 0)`).
- Reserve the literal string `FINAL_p0` strictly for code keys, CLI arguments, or filesystem paths (`final_checkpoints/FINAL_p0/`, `load_final_frame(..., families=['FINAL_p0'])`) where the backend identifier is required.

## 11. Manuscript Figure & Table Language Consistency
- **Epistasis notation (`\delta\Delta\Delta G` / `δΔΔG`)**: Always write epistasis with a **lowercase first delta** (`$\delta\Delta\Delta G$` in LaTeX/mathtext, `δΔΔG` in Unicode labels/annotations). Never use uppercase `ΔΔΔG` / `\Delta\Delta\Delta G`, never use `ε` for epistasis bins/labels, and never leave raw ASCII `dddG` in figure labels, legends, tables, or companion annotations.
- **Model name `Mutate Everything`**: Always include a space between the two words (`Mutate Everything`, `Mutate Everything Stage 1` / `Stage 2`) in every figure label, legend, table, and annotation (reserve `MutateEverything` strictly for legacy internal dictionary/cache keys).
- **Model name `ESM3-small-open`**: Always write `ESM3-small-open` verbatim — never omit the `3`, never append `σ = 0` / `sigma=0`, never shorten to bare `ESM3`, and **never use `WT-view` or `Dual-view` for ESM3** (those terms apply only to `ESM-MSR` / `ProSST`). On double-mutant / epistasis figures, use `(Indep. masking)` (Fig. 1b), `Masked Singles → Indep. masking` (Fig. 1c), and `Indep._AB − Masked_add` (Fig. 2e); on single-mutant screening (Fig. 4), specify `Masked singles`; elsewhere stick to plain `ESM3-small-open`. Always evaluate `ESM3-small-open` as independent-masked true zero-shot (no calibration override, including on MGnify and Rocklin *de novo*).
- **Model name `ProteinMPNN` & decoding orders**: Never use `Dual-path` for `ProteinMPNN`. Throughout the manuscript, `ProteinMPNN` uses **$N$ decoding orders for $N$ mutations** (One-shot for single mutants, Two-shot for double mutants), and any triplicate stochastic decoding-order runs serve strictly as `ProteinMPNN`'s version of triplicate seeds (resampled jointly across seeds, never pre-averaged as a test-time ensemble inside one seed). On double-mutant / epistasis figures, use `One-shot (& Two-shot)` (Fig. 1b), `One-shot → Two-shot` (Fig. 1c), and `Two-shot_AB − One-shot_add` (Fig. 2e); on single-mutant screening (Fig. 4), specify `One-shot`; elsewhere stick to plain `ProteinMPNN`.
- **Metric & hyperparameter formatting**: Always write possessive `Spearman's ρ` / `Spearman's $\rho$` (never `Spearman ρ`). Whenever LoRA scale `σ` is written explicitly alongside `0.5` or `0`, format the full-adapter value as `1.0` (e.g. `ESM-MSR σ = 1.0`, `σ = 1.0`).
- **Additional spelling & capitalization**: Always capitalize `MegaScale` (never `Megascale`), use `Homology-Restricted MegaScale test set` (never `Tsuboyama capped test set` in display captions/tables), use lowercase `v` in `WT-view` / `Dual-view` (never `WT-View` / `Dual-View`), write `ESMtherm` (never `EsmTherm`) and `ESM3ΔG` / `ESM3$\Delta G$` (never `ESM3dG` or `ESM3$\Delta$G`), and use American spelling (`normalized`, `centered`).
- **Automated check**: Keep `analysis/tests/test_language_consistency.py` passing (`pytest analysis/tests/test_language_consistency.py`) whenever editing figure/table generators or schematics.

## 12. Demoted / Archived Ablations & Canonical Naive MSE Baseline

- **Physically archived & dropped from all active tables/figures (`/home/sareeves/playground/esm-msr-devel/archived_ablations/`):** The following **5** checkpoint families have been demoted, removed from active `final_runs.FAMILIES` and SI Tables S1a/S1b, and physically moved out of `final_checkpoints/`, `final_bench/`, `final_pgym_wt/`, `final_pgym_comb/`, and `final_mgnify/` into `archived_ablations/` (preserving original relative paths). Do **not** include them in any manuscript table or figure:
  1. **`FINAL_p0_mse`** — superseded plain-MSE ablation that still retained ListMLE rank loss and posterior teacher forcing.
  2. **`FINAL_p0_naive`** — superseded naive-MSE ablation (plain MSE + measured TF + range-excluded) that still retained ListMLE rank loss.
  3. **`FINAL_p0_bestabl`** — ad-hoc combined-ablations bundle.
  4. **`FINAL_p0_res_mt`** — exploratory 1-seed residual MT LoRA run.
  5. **`FINAL_p0_mlp_probe_reg`** — exploratory 1-seed regularized raw-output MLP probe run.
- **Canonical Naive MSE ablation (use this once evaluation completes):** **`FINAL_p0_naive_norank`** (*"ESM-MSR (naive MSE, no rank)"*) — plain MSE on $\Delta\Delta G$ (`--reg_nll none`), measured teacher-forcing labels (`--tf_label measured`), range-tagged variants excluded (`--reg_exclude_range`), and **no ListMLE rank loss** (`--lambda_rank_wt 0.0 --lambda_rank_mt 0.0`), matching standard regression transfer-learning baselines (e.g., `Mutate Everything`). It must always remain **unlinked** (registered in `UNLINKED_ABLATION_ARMS`).
- **Active canonical ablation pool (37 full 3-seed triplicates + 2 cross-masking evals):** Registered in `msr_analysis.final_runs.FAMILIES` (all `37` families have complete `s1–s3` triplicates across External 12, M1261, Domainome, MegaScale, Rocklin, and ProteinGym `217/217`; `36/37` ESM3 families also cover MGnify `all`, while sequence-only `FINAL_p0_esmc600m` [`ESMC-MSR`] covers Rocklin `rdenovo` at `σ ∈ {0.5, 1.0}` and omits MGnify `all`):
  - **Reference (1):** `FINAL_p0` (`ESM-MSR`)
  - **Masking (3 + 2 cross-mask evals):** `FINAL_p1`, `FINAL_p1_marg`, `FINAL_p1_naive_marg` (+ `FINAL_p0@independent`, `FINAL_p1@unmasked`)
  - **Loss / Tobit (12):** `FINAL_p0_pw0`, `FINAL_p0_norank`, `FINAL_p0_noreg`, `FINAL_p0_rcthr0`, `FINAL_p0_norange`, `FINAL_p0_naive_norank` *(unlinked)*, `FINAL_p0_sigmoid_mse`, `FINAL_p0_noposttf`, `FINAL_p0_notf`, `FINAL_p0_deepfloor`, `FINAL_p0_floor0`, `FINAL_p0_tobit05`
  - **Architecture / Backbone (15):** `FINAL_p0_noseqhwm`, `FINAL_p0_nocal`, `FINAL_p0_wtr1`, `FINAL_p0_wtr16`, `FINAL_p0_r2a4`, `FINAL_p0_r1a2`, `FINAL_p0_r32a32`, `FINAL_p0_shared`, `FINAL_p0_res_mt_r2a4`, `FINAL_p0_last4`, `FINAL_p0_qkv_outproj`, `FINAL_p0_mlp_probe`, `FINAL_p0_frozen_nn`, `FINAL_p0_frozen_antisym` *(dual-pass only)*, `FINAL_p0_esmc600m` (`ESMC-MSR`)
  - **Input (4):** `FINAL_p0_seqonly`, `FINAL_p0_struct_span30`, `FINAL_p0_plddt1`, `FINAL_p0_plddt_infer`
  - **Data (2):** `FINAL_p0_halfdata`, `FINAL_p0_mega`
  - Exploratory/incomplete 1-seed runs (`FINAL_p0_esmc6b_*`, `FINAL_p0_prosst2048`, `FINAL_p1_prosst2048`, `FINAL_p0_rep`) are excluded from canonical tables and figures.
