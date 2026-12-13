#!/usr/bin/env python3
"""Build primary-source-verified corrected versions of PTMUL and M1261 and
recompute all main-text model metrics on both benchmarks.

Every modification (sign inversion fix, decimal-typo fix, non-stability /
corrupted-row exclusion, or duplicate resolution) is strictly grounded in
primary experimental literature, curated single-mutant ddG cross-checks
(excluding s571 dTm), and exact internal database contradictions — NEVER model
predictions.

Outputs (written atomically to analysis/results/02_thermostability/corrected_multimutant/):
  - ptmul_clean.csv                  : Cleaned PTMUL benchmark rows & provenance
  - ptmul_clean_changelog.csv        : Per-row audit trail of all PTMUL edits
  - m1261_clean.csv                  : Cleaned & deduplicated M1261 benchmark
  - m1261_clean_nodup_fix_only.csv   : Cleaned M1261 prior to condition dedup (sensitivity)
  - m1261_clean_changelog.csv        : Per-row audit trail of all M1261 edits
  - ptmul_clean_model_scores.csv     : Table 1 (PTMUL original vs corrected)
  - m1261_clean_model_scores.csv     : Table 2 (M1261 original vs corrected + sensitivity)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "analysis"))
sys.path.insert(0, str(REPO_ROOT / "analysis" / "scripts"))

from msr_analysis.data import Frame, load_frame
from msr_analysis.paths import atomic_to_csv
from msr_analysis.stats import boot_pvalue, paired_boot_test, seed_weights_for_family
from _si_esm3_loaders import ESM3_SO_NAME, load_model_on_frame
from _mega_splits_data import load_mega_ext_frame

OUT_DIR = REPO_ROOT / "analysis" / "results" / "02_thermostability" / "corrected_multimutant"
PREPROC_DIR = REPO_ROOT / "data" / "preprocessed"


# ---------------------------------------------------------------------------
# Alignment helpers (align raw preprocessed CSV rows 1-to-1 to Frame.spine)
# ---------------------------------------------------------------------------
def align_raw_to_spine(frame: Frame, raw_df: pd.DataFrame, ycol: str) -> pd.DataFrame:
    sp = frame.spine.copy().reset_index(drop=True)
    sp["spine_idx"] = np.arange(len(sp), dtype=int)
    raw = raw_df.copy().reset_index(drop=True)
    raw["_id"] = raw["PDB"].astype(str) + "_" + raw["mut_info_seq_pos"].astype(str)
    raw["_y_r"] = np.round(raw[ycol].astype(float), 6)
    sp["_y_r"] = np.round(sp["y"].astype(float), 6)
    raw["_occ"] = raw.groupby(["_id", "_y_r"]).cumcount()
    sp["_occ"] = sp.groupby(["id", "_y_r"]).cumcount()
    merged = sp.merge(
        raw,
        left_on=["id", "_y_r", "_occ"],
        right_on=["_id", "_y_r", "_occ"],
        how="left",
        suffixes=("", "_raw"),
    )
    assert len(merged) == len(sp), f"Alignment length mismatch: {len(merged)} != {len(sp)}"
    assert merged["wt_seq"].notna().all(), "Some spine rows failed to align to raw CSV"
    merged["seq_key"] = merged["wt_seq"].astype(str) + "->" + merged["mut_seq"].astype(str)
    merged["var_key"] = merged["PDB"].astype(str) + "|" + merged["mut_info_seq_pos"].astype(str)
    return merged


# ---------------------------------------------------------------------------
# 1. Build PTMUL-clean
# ---------------------------------------------------------------------------
def build_ptmul_clean(pt_df: pd.DataFrame, m_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply primary-source-verified corrections to PTMUL (n=914 -> unique clean variants)."""
    df = pt_df.copy()
    df["y_orig"] = df["y"].astype(float)
    df["y_clean"] = df["y_orig"].copy()
    df["action"] = "keep"
    df["reason"] = ""

    # Identify exact 22 pH=9, T=82 1U7SA sequence keys (apomyoglobin/myoglobin study inverted in PTMUL 1BVCA)
    u7s_ph9_keys = set(
        m_df.loc[(m_df["PDB"] == "1U7SA") & (m_df["pH"] == 9) & (m_df["temp"] == 82), "seq_key"]
    )
    assert len(u7s_ph9_keys) == 22, f"Expected 22 1U7SA pH=9/T=82 keys, got {len(u7s_ph9_keys)}"

    # Exact-negation sign-inversion rules (verified vs primary literature + curated singles + M1261)
    shg_exact_flip_muts = {
        "K18Y:K27Y:F52Y:K59Y",
        "Y13F:K18F:K59F:Y57F",
        "Y13F:K18F:K59F",
        "K18Y:F52Y:K59Y",
        "Y57F:K59Y",
    }

    for i, r in df.iterrows():
        pdb = r["PDB"]
        mut = str(r["mut_info"])
        mut_sp = str(r["mut_info_seq_pos"])
        sk = r["seq_key"]
        y0 = float(r["y_orig"])

        # A. Verified whole-study sign inversions
        if pdb == "1BVCA" and sk in u7s_ph9_keys:
            df.at[i, "y_clean"] = -y0
            df.at[i, "action"] = "negate"
            df.at[i, "reason"] = (
                "1BVC pH 9 / 82 C myoglobin series (22 variants): exact negation of M1261 (1U7S) "
                "and curated single-mutant ddG (q3421/s8754; e.g., V66A:L135A +4.79 -> -4.79, V66A:G129A -1.36 -> +1.36)"
            )
        elif pdb == "1CDCA":
            df.at[i, "y_clean"] = -y0
            df.at[i, "action"] = "negate"
            df.at[i, "reason"] = (
                "1CDC rat CD2d1 core cavity mutants (Lorch et al. 1999 JMB): confirmed destabilizing; "
                "exact negation of M1261 and s8754 single-mutant sums"
            )
        elif pdb == "1SHGA" and (mut in shg_exact_flip_muts or mut_sp in shg_exact_flip_muts):
            df.at[i, "y_clean"] = -y0
            df.at[i, "action"] = "negate"
            df.at[i, "reason"] = (
                "1SHG alpha-spectrin SH3 aromatic/Lys variants (Viguera, Vega & Serrano 2002 PNAS): "
                "confirmed native-state destabilizing; exact negation of M1261 T=24 entries"
            )
        elif pdb == "1CAHA" and mut == "H107N:E117A":
            df.at[i, "y_clean"] = -y0
            df.at[i, "action"] = "negate"
            df.at[i, "reason"] = (
                "1CAH HCA II H107N:E117A (Almstedt et al. 2008 Biochemistry 47:1288-1298): "
                "confirmed destabilizing; exact negation of M1261 (-1.80)"
            )
        elif pdb == "2CI2I" and mut == "K43A:E45A":
            df.at[i, "y_clean"] = -y0
            df.at[i, "action"] = "negate"
            df.at[i, "reason"] = (
                "2CI2 K43A:E45A: both constituent singles destabilize (K43A -0.73, E45A -0.64); "
                "exact negation of M1261 (-0.95)"
            )

        # B. Verified 10x decimal-point typo
        elif pdb == "1CHKA" and mut == "W28F:W101F":
            df.at[i, "y_clean"] = -5.80
            df.at[i, "action"] = "fix_typo"
            df.at[i, "reason"] = (
                "1CHK chitosanase W28F:W101F (Honda et al. 1999): 10x decimal typo (-0.58 -> -5.80); "
                "singles sum -7.47, M1261 T=42 is -5.80"
            )

        # C. Verified wrong sign + inconsistent magnitude across sources -> drop rather than guess magnitude
        elif pdb == "1BNIA" and mut == "S85C:H102C":
            df.at[i, "action"] = "drop"
            df.at[i, "reason"] = (
                "1BNI barnase S85C:H102C (Clarke & Fersht 1993): engineered disulfide stabilizes by +4.1 to +4.3 kcal/mol "
                "(M1261 +4.30), contradicting PTMUL -5.95; dropped rather than imputing magnitude"
            )
        elif pdb == "1BNIA" and mut == "Y13A:Y17A":
            df.at[i, "action"] = "drop"
            df.at[i, "reason"] = (
                "1BNI barnase Y13A:Y17A: core Tyr->Ala double mutant is strongly destabilizing "
                "(M1261 -3.57), contradicting PTMUL +2.23; dropped rather than imputing magnitude"
            )
        elif pdb == "1SHGA" and mut in {"K18Y:K59F:Y57F", "K18Y:Y57F:K59F"}:
            df.at[i, "action"] = "drop"
            df.at[i, "reason"] = (
                "1SHG K18Y:Y57F:K59F (Viguera et al. 2002 PNAS): confirmed destabilizing "
                "(M1261 -2.46 at T=24, -0.82 at T=25), contradicting PTMUL +1.21; dropped due to magnitude ambiguity"
            )
        elif pdb == "1BCXA" and mut == "V98C:A152C":
            df.at[i, "action"] = "drop"
            df.at[i, "reason"] = (
                "1BCX xylanase DS2 disulfide V98C:A152C (Wakarchuk et al. 1994): stabilizes Tm by +4.1 C "
                "(M1261 +0.345), contradicting PTMUL -7.53; dropped"
            )
        elif pdb == "1TITA" and mut == "C47S:C63S":
            df.at[i, "action"] = "drop"
            df.at[i, "reason"] = (
                "1TIT titin I27 C47S:C63S: destabilizes by -17.9 kJ/mol (-4.28 kcal/mol), "
                "contradicting PTMUL +3.20 (and M1261 -0.55); dropped"
            )
        elif pdb == "1YCCA" and mut in {"T96A:C102T", "T69E:T96A:C102T"}:
            df.at[i, "action"] = "drop"
            df.at[i, "reason"] = (
                "1YCC yeast iso-1-cytochrome c (Lett et al. 1999 BBA 1432:40-48): rationally engineered stabilizing "
                "mutants (M1261 +0.90, +1.35), contradicting PTMUL -2.23, -2.47; dropped"
            )

    # D. Resolve the 2 exact duplicate keys in PTMUL
    # 1) 2LZMA A41V:V131A (+0.60) & V131A:A41V (+0.66): consistent replicate -> keep first with mean (+0.63), drop second
    lzm_dup = df.index[(df["PDB"] == "2LZMA") & (df["mut_info_seq_pos"] == "A41V:V131A")].tolist()
    assert len(lzm_dup) == 2
    mean_val = float(df.loc[lzm_dup, "y_orig"].mean())
    df.at[lzm_dup[0], "y_clean"] = mean_val
    df.at[lzm_dup[0], "action"] = "dedup_mean"
    df.at[lzm_dup[0], "reason"] = "Exact duplicate key A41V:V131A / V131A:A41V (+0.60, +0.66) collapsed to mean +0.63"
    df.at[lzm_dup[1], "action"] = "drop_dup"
    df.at[lzm_dup[1], "reason"] = "Duplicate row of 2LZMA A41V:V131A merged into primary row"

    # 2) 1BNIA H18G:W94L (-0.43) & W94L:H18G (+0.33): opposite-sign pH-dependent duplicate (pH 5 vs pH 8/9 in M1261)
    # Without pH labels in PTMUL, drop the contradictory opposite-sign pair (or keep neither -> conservative)
    bni_dup = df.index[(df["PDB"] == "1BNIA") & (df["mut_info_seq_pos"] == "H18G:W94L")].tolist()
    assert len(bni_dup) == 2
    for idx_b in bni_dup:
        df.at[idx_b, "action"] = "drop_conflict_dup"
        df.at[idx_b, "reason"] = (
            "Opposite-sign duplicate H18G:W94L (-0.43) vs W94L:H18G (+0.33) without pH metadata "
            "(strongly pH-dependent His18-Trp94 interaction: pH 5 vs pH 8/9 in M1261); dropped"
        )

    changelog = df[df["action"] != "keep"][
        ["spine_idx", "id", "PDB", "mut_info", "mut_info_seq_pos", "y_orig", "y_clean", "action", "reason"]
    ].copy()
    clean = df[~df["action"].str.startswith("drop")].copy().reset_index(drop=True)
    assert clean["var_key"].is_unique, "PTMUL-clean still has duplicate var_keys!"
    return clean, changelog


# ---------------------------------------------------------------------------
# 2. Build M1261-clean
# ---------------------------------------------------------------------------
def build_m1261_clean(m_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Apply primary-source-verified corrections and principled physiological deduplication to M1261."""
    df = m_df.copy()
    df["y_orig"] = df["y"].astype(float)
    df["y_clean"] = df["y_orig"].copy()
    df["action"] = "keep"
    df["reason"] = ""

    # Dao-Pin et al. (1991) 2LZM charge-reversal mutations (all 8 multi-mutants × 2 conditions = 16 rows)
    daopin_muts = {
        "K135E:K147E",
        "K16E:K135E",
        "K16E:K135E:K147E",
        "K16E:R119E",
        "K16E:R119E:K135E:K147E",
        "K16E:R154E",
        "R119E:K135E",
        "R119E:K135E:K147E",
    }

    # 1SHG T=25 inverted duplicates of Viguera et al. (2002) T=24 entries
    shg_t25_inverted = {
        "K18Y:F52Y:K59Y",
        "Y13F:K18F:K59F",
        "Y13F:K18F:Y57F:K59F",
        "Y57F:K59Y",
        "K18Y:K59F",
    }

    for i, r in df.iterrows():
        pdb = r["PDB"]
        mut = str(r["mut_info"])
        mut_sp = str(r["mut_info_seq_pos"])
        y0 = float(r["y_orig"])
        temp = float(r["temp"]) if pd.notna(r["temp"]) else np.nan

        # A. Non-folding-stability enzyme catalysis data (ddG_ddagger, Richard lab)
        if pdb == "3GDLA":
            df.at[i, "action"] = "drop_non_stability"
            df.at[i, "reason"] = (
                "3GDL ScOMPDC (Richard lab): catalytic transition-state stabilization ddG_ddagger "
                "(-4.8 to -14.0 kcal/mol), NOT protein folding stability"
            )
        elif pdb == "1WPQA":
            df.at[i, "action"] = "drop_non_stability"
            df.at[i, "reason"] = (
                "1WPQ hlGPDH R269A:N270A (+11.50, Richard lab): catalytic transition-state activation "
                "barrier ddG_ddagger, NOT protein folding stability"
            )

        # B. Confirmed unit/oligomer & corrupted sign+magnitude outliers
        elif pdb == "3X3UA":
            df.at[i, "action"] = "drop_unit_oligomer"
            df.at[i, "reason"] = (
                "3X3U E. coli CutA1 homotrimer (Matsuura et al. 2015 Sci Rep 5:15545): "
                "+5.47 to +22.39 reported on kJ/mol or homotrimer scale (~3-4x monomer kcal/mol)"
            )
        elif pdb == "1CAHA" and mut == "H106A:E116N":
            df.at[i, "action"] = "drop_corrupted"
            df.at[i, "reason"] = (
                "1CAH HCA II H106A:E116N (+12.40, Almstedt et al. 2008): confirmed destabilizing; "
                "+12.40 is sign-inverted and unit-corrupted (kJ/mol)"
            )
        elif pdb == "1OH0A" and mut in {"Y32F:V101L", "Y57F:V101L"}:
            df.at[i, "action"] = "drop_corrupted"
            df.at[i, "reason"] = (
                "1OH0 KSI active-site double mutants (+6.50, +7.90): opposite sign and ~4x magnitude of "
                "curated singles (Y32F +0.20, Y57F -1.22, V101L -1.72; kJ/mol or catalytic ddG_ddagger)"
            )

        # C. Confirmed whole-study & single-variant sign inversions
        elif pdb == "1H7MA":
            df.at[i, "y_clean"] = -y0
            df.at[i, "action"] = "negate"
            df.at[i, "reason"] = (
                "1H7M T. celer L30e salt-bridge double mutants (Lee et al. 2005 Biochemistry 44:16817-16825; "
                "36 rows = 6 variants x 6 temps): confirmed destabilizing across paper & all 4 single-mutant sets"
            )
        elif pdb == "2LZMA" and mut_sp in daopin_muts:
            df.at[i, "y_clean"] = -y0
            df.at[i, "action"] = "negate"
            df.at[i, "reason"] = (
                "2LZM T4 lysozyme charge-reversal series (Dao-Pin et al. 1991; 16 rows = 8 variants x 2 conds): "
                "exact negation of PTMUL at pH 5/66 C; Dao-Pin et al. confirms destabilizing down to -1.7 kcal/mol"
            )
        elif pdb == "1FLVA":
            df.at[i, "y_clean"] = -y0
            df.at[i, "action"] = "negate"
            df.at[i, "reason"] = (
                "1FLV Anabaena flavodoxin H34A:F7L & H34A:Y47F (Sancho lab; 4 rows): "
                "H34A (-1.18) and Y47F (-0.76) destabilize; exact negation of PTMUL"
            )
        elif pdb == "1EY0A" and mut_sp in {"V23K:L36E", "V23E:L36K"}:
            df.at[i, "y_clean"] = -y0
            df.at[i, "action"] = "negate"
            df.at[i, "reason"] = (
                "1EY0 SNase buried core ion pairs V23K:L36E (+11.30 -> -11.30) & V23E:L36K (+9.30 -> -9.30) "
                "(Garcia-Moreno lab): destabilize Delta+PHS (~12 kcal/mol) down to ~0.6 and ~2.6 kcal/mol"
            )
        elif pdb == "1PDOA" and mut_sp == "W32F:W68F":
            df.at[i, "y_clean"] = -y0
            df.at[i, "action"] = "negate"
            df.at[i, "reason"] = (
                "1PDO E. coli IIA-Man W32F:W68F (Erni lab): both W32F (-1.08) and W68F (-2.15) destabilize; "
                "+5.25 -> -5.25"
            )

        # D. Confirmed sign-inverted database collision duplicates (drop inverted copy before dedup)
        elif pdb == "1SHGA" and mut_sp in shg_t25_inverted and np.isclose(temp, 25.0):
            df.at[i, "action"] = "drop_inverted_dup"
            df.at[i, "reason"] = (
                "1SHG T=25 sign-inverted duplicate of verified T=24 negative entry "
                "(Viguera, Vega & Serrano 2002 PNAS)"
            )
        elif pdb == "2AFGA" and mut_sp == "C83T:C117V" and np.isclose(temp, 24.0):
            df.at[i, "action"] = "drop_inverted_dup"
            df.at[i, "reason"] = (
                "2AFG FGF-1 C83T:C117V T=24 (-1.457, kJ/mol sign-inverted collision): "
                "Blaber lab confirms C83T:C117V stabilizes FGF-1 (keeping T=25 +0.505)"
            )
        elif pdb == "2AFGA" and mut_sp == "L44W:F132W":
            df.at[i, "action"] = "drop_conflict_dup"
            df.at[i, "reason"] = (
                "2AFG L44W:F132W unresolved exact +/-0.93 sign conflict at pH 6 T=24 (+0.931) vs T=25 (-0.930); dropped"
            )
        elif pdb == "2JYSA" and mut_sp == "H22L:T28D":
            df.at[i, "action"] = "drop_conflict_dup"
            df.at[i, "reason"] = (
                "2JYS H22L:T28D unresolved exact +/-0.23 sign conflict at pH 6 (-0.23) vs pH 7 (+0.23); dropped"
            )

    # Save pre-deduplication cleaned dataset (sensitivity check!)
    fix_only = df[~df["action"].str.startswith("drop")].copy().reset_index(drop=True)

    # E. Principled condition deduplication to 1 unique row per (PDB, mut_info_seq_pos)
    # Rule:
    #   - If all replicates for a var_key agree in sign or have spread <= 1.0 kcal/mol:
    #       keep the row closest to physiological (pH 7.0, T 25 C) as representative spine_idx,
    #       setting y_clean = median across replicates.
    #   - If replicates have opposite signs AND spread > 1.0 kcal/mol (e.g. genuine pH 3 vs pH 7
    #       titration in 1LNIA RNase Sa or high-T unfolding in 1EY0A):
    #       select the single measurement closest to physiological conditions (pH 7.0, T 25 C),
    #       minimizing |pH - 7.0| + |T - 25.0| / 20.0.
    dedup_rows = []
    dedup_log = []
    for vk, g in fix_only.groupby("var_key", sort=False):
        if len(g) == 1:
            dedup_rows.append(g.iloc[0])
            continue
        ys = g["y_clean"].to_numpy(float)
        phs = g["pH"].fillna(7.0).to_numpy(float)
        ts = g["temp"].fillna(25.0).to_numpy(float)
        phys_dist = np.abs(phs - 7.0) + np.abs(ts - 25.0) / 20.0
        best_pos = int(np.argmin(phys_dist))
        spread = float(ys.max() - ys.min())
        opp_sign = (ys.max() > 0.05) and (ys.min() < -0.05)

        rep = g.iloc[best_pos].copy()
        if opp_sign and spread > 1.0:
            # Genuine pH/T-dependent sign reversal -> keep physiological measurement
            rep["action"] = (rep["action"] + "+dedup_phys") if rep["action"] != "keep" else "dedup_phys"
            rep["reason"] = (
                (rep["reason"] + "; " if rep["reason"] else "")
                + f"Collapsed {len(g)} pH/T replicates (opp-sign spread={spread:.2f}) -> kept closest to pH 7/25 C "
                  f"(pH={rep['pH']}, T={rep['temp']}, y={rep['y_clean']:.2f})"
            )
        else:
            med_y = float(np.median(ys))
            rep["y_clean"] = med_y
            rep["action"] = (rep["action"] + "+dedup_median") if rep["action"] != "keep" else "dedup_median"
            rep["reason"] = (
                (rep["reason"] + "; " if rep["reason"] else "")
                + f"Collapsed {len(g)} consistent pH/T replicates (spread={spread:.2f}) -> median y={med_y:.2f}"
            )
        dedup_rows.append(rep)
        # Log dropped duplicate rows
        for pos in range(len(g)):
            if pos == best_pos:
                dedup_log.append({
                    "spine_idx": int(rep["spine_idx"]),
                    "id": rep["id"],
                    "PDB": rep["PDB"],
                    "mut_info": rep["mut_info"],
                    "mut_info_seq_pos": rep["mut_info_seq_pos"],
                    "y_orig": float(rep["y_orig"]),
                    "y_clean": float(rep["y_clean"]),
                    "action": rep["action"],
                    "reason": rep["reason"],
                })
            else:
                dr = g.iloc[pos]
                dedup_log.append({
                    "spine_idx": int(dr["spine_idx"]),
                    "id": dr["id"],
                    "PDB": dr["PDB"],
                    "mut_info": dr["mut_info"],
                    "mut_info_seq_pos": dr["mut_info_seq_pos"],
                    "y_orig": float(dr["y_orig"]),
                    "y_clean": np.nan,
                    "action": "drop_cond_dup",
                    "reason": f"Condition replicate (pH={dr['pH']}, T={dr['temp']}, y={dr['y_clean']:.2f}) collapsed into var_key {vk}",
                })

    clean = pd.DataFrame(dedup_rows).reset_index(drop=True)
    assert clean["var_key"].is_unique, "M1261-clean still has duplicate var_keys!"

    # Combine primary edits changelog + dedup changelog
    ch_primary = df[df["action"] != "keep"][
        ["spine_idx", "id", "PDB", "mut_info", "mut_info_seq_pos", "y_orig", "y_clean", "action", "reason"]
    ].copy()
    ch_dedup = pd.DataFrame(dedup_log)
    changelog = pd.concat([ch_primary, ch_dedup], ignore_index=True).drop_duplicates(
        subset=["spine_idx", "action"], keep="last"
    )
    return clean, fix_only, changelog


# ---------------------------------------------------------------------------
# 3. Canonical main-text model roster & paired [mutation x seed] bootstrap
# ---------------------------------------------------------------------------
def get_main_model_preds(frame: Frame, ds_name: str) -> list[tuple[str, str, bool, np.ndarray]]:
    """Return list of (display_name, family_key, overlap_flag, preds_2d[n_seeds, N])
    in canonical analysis/AGENTS.md Section 5 order (multi-mutant heads).
    """
    esm3_so = load_model_on_frame(frame, ds_name, ESM3_SO_NAME)
    assert "comb" in esm3_so, f"Failed to load {ESM3_SO_NAME} on {ds_name}"
    esm3_so_arr = np.asarray(esm3_so["comb"], dtype=float)
    if esm3_so_arr.ndim == 1:
        esm3_so_arr = esm3_so_arr[None, :]

    def _p(key: str) -> np.ndarray:
        arr = np.asarray(frame.pred(key), dtype=float)
        return arr[None, :] if arr.ndim == 1 else arr

    # Overlap flags match Table S4 / Figure 3a leak audit:
    # GeoDDG-3D (trained on S2648/ProTherm) and ESM3ΔG (trained on MegaScale + ProTherm/external) overlap PTMUL & M1261.
    return [
        # Zero-shot (ending with ESM3-small-open)
        ("ProSST", "ProSST", False, _p("prosst:comb")),
        ("ProteinMPNN", "ProteinMPNN", False, _p("pmpnn")),
        ("ESM3-small-open", "ESM3", False, esm3_so_arr),
        # Transfer-learned (Homology-Restricted MegaScale, starting with ESM-MSR)
        ("ESM-MSR (Dual-view)", "ESM-MSR", False, _p("msrp0:comb")),
        ("ESM-MSR (WT only)", "ESM-MSR", False, _p("msrp0:wt")),
        ("Mutate Everything", "MutateEverything", False, _p("me2")),
        ("ThermoMPNN-D", "ThermoMPNN", False, _p("tmpnnd")),
        ("SPURS-multi", "SPURS", False, _p("spursm")),
        # Externally supervised
        ("GeoDDG-3D*", "GeoDDG-3D", True, _p("geoddg")),
        ("Rosetta", "Rosetta", False, _p("rosetta")),
        ("ESM3ΔG*", "ESM3dG", True, _p("esm3dg")),
    ]


def eval_models_with_bootstrap(
    y: np.ndarray,
    models: list[tuple[str, str, bool, np.ndarray]],
    idx: np.ndarray,
    B: int = 100,
    seed: int = 42,
) -> pd.DataFrame:
    """Evaluate all models on row indices `idx` with target vector `y` (len == len(idx)).
    Computes seed-averaged Spearman's rho, Pearson's r, raw RMSE, and paired
    [mutation x seed] one-sided bootstrap p-values vs ESM-MSR (Dual-view).
    """
    n = len(y)
    assert len(idx) == n
    rng = np.random.default_rng(seed)
    boot_indices = rng.integers(0, n, size=(B, n))

    def _compute_boot_reps(preds_2d: np.ndarray, fam: str) -> tuple[float, float, float, int, np.ndarray]:
        sub = preds_2d[:, idx]  # (S, n)
        ns = sub.shape[0]
        rhos, rs, rmses = [], [], []
        n_scored = 0
        for s in range(ns):
            ok = np.isfinite(y) & np.isfinite(sub[s])
            n_scored = int(ok.sum())
            rhos.append(float(spearmanr(sub[s, ok], y[ok]).statistic))
            rs.append(float(pearsonr(sub[s, ok], y[ok]).statistic))
            rmses.append(float(np.sqrt(np.mean((sub[s, ok] - y[ok]) ** 2))))
        pt_rho = float(np.mean(rhos))
        pt_r = float(np.mean(rs))
        pt_rmse = float(np.mean(rmses))

        # Joint [mutation x seed] bootstrap for pooled Spearman's rho
        sw = seed_weights_for_family(fam, ns, B, base_seed=seed)  # (B, ns)
        reps = np.empty(B, dtype=float)
        for b in range(B):
            bi = boot_indices[b]
            yb = y[bi]
            val_b = 0.0
            for s in range(ns):
                w = sw[b, s]
                if w == 0.0:
                    continue
                pb = sub[s, bi]
                ok = np.isfinite(yb) & np.isfinite(pb)
                val_b += w * float(spearmanr(pb[ok], yb[ok]).statistic)
            reps[b] = val_b
        return pt_rho, pt_r, pt_rmse, n_scored, reps

    # Evaluate reference ESM-MSR (Dual-view) first
    ref_entry = next(m for m in models if m[0] == "ESM-MSR (Dual-view)")
    ref_rho, ref_r, ref_rmse, ref_n, ref_reps = _compute_boot_reps(ref_entry[3], ref_entry[1])

    rows = []
    clean_pvals = []
    for name, fam, ov, arr in models:
        pt_rho, pt_r, pt_rmse, n_sc, reps = _compute_boot_reps(arr, fam)
        if name == "ESM-MSR (Dual-view)":
            p_one = np.nan
            ci_lo, ci_hi = np.nan, np.nan
        else:
            bt = paired_boot_test(ref_reps, reps, point_a=ref_rho, point_b=pt_rho, alternative="greater")
            p_one = bt["p_one_gt"]
            ci_lo, ci_hi = bt["lo"], bt["hi"]
            if not ov and name != "ESM-MSR (WT only)":
                clean_pvals.append((name, p_one, pt_rho))
        rows.append({
            "model": name,
            "overlap": ov,
            "n_scored": n_sc,
            "n_total": n,
            "rho": pt_rho,
            "pearson_r": pt_r,
            "rmse": pt_rmse,
            "p_one_vs_msr": p_one,
            "delta_rho_msr_minus_model": ref_rho - pt_rho,
            "ci95_lo": ci_lo,
            "ci95_hi": ci_hi,
            "B": B,
        })
    res = pd.DataFrame(rows)
    if clean_pvals:
        worst = max(clean_pvals, key=lambda t: t[1])
        res.attrs["iut_p"] = worst[1]
        res.attrs["iut_worst"] = worst[0]
    return res


def format_comparison_table(orig_df: pd.DataFrame, clean_df: pd.DataFrame, title: str) -> str:
    m = orig_df.merge(clean_df, on=["model", "overlap"], suffixes=("_orig", "_clean"))
    lines = [
        f"=== {title} ===",
        f"Original n={int(m['n_total_orig'].iloc[0])}, Corrected n={int(m['n_total_clean'].iloc[0])}, B={int(m['B_clean'].iloc[0])}",
        f"{'Model':22s} | {'rho_orig':>8s} {'rho_cln':>8s} {'d_rho':>7s} | {'r_orig':>7s} {'r_cln':>7s} {'d_r':>7s} | {'RMSE_o':>7s} {'RMSE_c':>7s} {'d_RMSE':>7s} | {'p_orig':>7s} {'p_cln':>7s} | {'n_cln':>9s}",
        "-" * 130,
    ]
    for _, r in m.iterrows():
        drho = r["rho_clean"] - r["rho_orig"]
        dr = r["pearson_r_clean"] - r["pearson_r_orig"]
        drm = r["rmse_clean"] - r["rmse_orig"]
        po = "---" if pd.isna(r["p_one_vs_msr_orig"]) else f"{r['p_one_vs_msr_orig']:.4f}"
        pc = "---" if pd.isna(r["p_one_vs_msr_clean"]) else f"{r['p_one_vs_msr_clean']:.4f}"
        n_s = f"{int(r['n_scored_clean'])}/{int(r['n_total_clean'])}"
        lines.append(
            f"{r['model']:22s} | {r['rho_orig']:8.3f} {r['rho_clean']:8.3f} {drho:+7.3f} | "
            f"{r['pearson_r_orig']:7.3f} {r['pearson_r_clean']:7.3f} {dr:+7.3f} | "
            f"{r['rmse_orig']:7.2f} {r['rmse_clean']:7.2f} {drm:+7.2f} | {po:>7s} {pc:>7s} | {n_s:>9s}"
        )
    return "\n".join(lines)


def build_mapped_export(clean_df: pd.DataFrame, orig_cols: list[str]) -> pd.DataFrame:
    """Reconstruct exact preprocessed *_mapped.csv schema with updated ddG targets + provenance."""
    out = pd.DataFrame(index=clean_df.index)
    for c in orig_cols:
        if c in ("DDG", "ddG", "ddg"):
            out[c] = clean_df["y_clean"].astype(float)
        elif c in clean_df.columns:
            out[c] = clean_df[c]
        elif f"{c}_raw" in clean_df.columns:
            out[c] = clean_df[f"{c}_raw"]
        else:
            raise KeyError(f"Expected column {c} missing from aligned dataframe")
    out["y_orig"] = clean_df["y_orig"].astype(float)
    out["curation_action"] = clean_df["action"].astype(str)
    out["curation_reason"] = clean_df["reason"].astype(str)
    return out


def get_canonical_megascale_models(mega_fr: Frame, hr_fr: Frame, ds_name: str) -> list[tuple[str, str, bool, np.ndarray]]:
    """Return canonical main-text roster where all transfer-learned models use their
    Canonical MegaScale (`mega_splits`) retrains, plus zero-shot & externally supervised models.
    """
    esm3_so = load_model_on_frame(hr_fr, ds_name, ESM3_SO_NAME)
    assert "comb" in esm3_so, f"Failed to load {ESM3_SO_NAME} on {ds_name}"
    esm3_so_arr = np.asarray(esm3_so["comb"], dtype=float)
    if esm3_so_arr.ndim == 1:
        esm3_so_arr = esm3_so_arr[None, :]

    def _p(fr: Frame, key: str) -> np.ndarray:
        arr = np.asarray(fr.pred(key), dtype=float)
        return arr[None, :] if arr.ndim == 1 else arr

    return [
        # Zero-shot
        ("ProSST", "ProSST", False, _p(hr_fr, "prosst:comb")),
        ("ProteinMPNN", "ProteinMPNN", False, _p(hr_fr, "pmpnn")),
        ("ESM3-small-open", "ESM3", False, esm3_so_arr),
        # Canonical MegaScale retrains (mega_splits)
        ("ESM-MSR (Dual-view)", "ESM-MSR", False, _p(mega_fr, "msrp0:comb")),
        ("ESM-MSR (WT only)", "ESM-MSR", False, _p(mega_fr, "msrp0:wt")),
        ("ESM-MSR σ=0.5", "ESM-MSR", False, _p(mega_fr, "msrp0@0.5:comb")),
        ("Mutate Everything", "MutateEverything", False, _p(mega_fr, "me2")),
        ("ThermoMPNN-D", "ThermoMPNN", False, _p(mega_fr, "tmpnnd")),
        ("SPURS-multi", "SPURS", False, _p(mega_fr, "spursm")),
        # Externally supervised
        ("GeoDDG-3D*", "GeoDDG-3D", True, _p(hr_fr, "geoddg")),
        ("Rosetta", "Rosetta", False, _p(hr_fr, "rosetta")),
        ("ESM3ΔG*", "ESM3dG", True, _p(hr_fr, "esm3dg")),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=100, help="Bootstrap replicates (default 100 Draft per Rule 8)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PREPROC_DIR.mkdir(parents=True, exist_ok=True)

    pt_fr = load_frame("ptmul")
    m_fr = load_frame("m1261")
    pt_mega_fr = load_mega_ext_frame("ptmul")
    m_mega_fr = load_mega_ext_frame("m1261")
    assert list(pt_mega_fr.spine["id"]) == list(pt_fr.spine["id"])
    assert list(m_mega_fr.spine["id"]) == list(m_fr.spine["id"])

    pt_raw = pd.read_csv(PREPROC_DIR / "ptmul_mapped.csv")
    m_raw = pd.read_csv(PREPROC_DIR / "m1261_mapped.csv")

    pt_aligned = align_raw_to_spine(pt_fr, pt_raw, "DDG")
    m_aligned = align_raw_to_spine(m_fr, m_raw, "ddG")

    # 1. Build cleaned datasets (PTMULC & M1261C)
    pt_clean, pt_log = build_ptmul_clean(pt_aligned, m_aligned)
    m_clean, m_fix_only, m_log = build_m1261_clean(m_aligned)

    print(f"[PTMULC] {len(pt_aligned)} -> {len(pt_clean)} unique variants ({pt_clean['PDB'].nunique()} PDBs)")
    print("  Action breakdown:\n", pt_log["action"].value_counts().to_string())
    print(f"\n[M1261C] {len(m_aligned)} -> {len(m_fix_only)} (fixes only) -> {len(m_clean)} unique variants ({m_clean['PDB'].nunique()} PDBs)")
    print("  Action breakdown:\n", m_log["action"].value_counts().to_string())

    # Sanity check: cross-dataset agreement between PTMUL and M1261 BEFORE vs AFTER cleaning
    sh_orig = pt_aligned.groupby("seq_key", as_index=False)["y"].mean().merge(
        m_aligned.groupby("seq_key", as_index=False)["y"].median(), on="seq_key", suffixes=("_pt", "_m")
    )
    sh_clean = pt_clean[["seq_key", "y_clean"]].merge(
        m_clean[["seq_key", "y_clean"]], on="seq_key", suffixes=("_pt", "_m")
    )
    r_sh_o = pearsonr(sh_orig["y_pt"], sh_orig["y_m"]).statistic
    rho_sh_o = spearmanr(sh_orig["y_pt"], sh_orig["y_m"]).statistic
    rmse_sh_o = float(np.sqrt(np.mean((sh_orig["y_pt"] - sh_orig["y_m"]) ** 2)))

    r_sh_c = pearsonr(sh_clean["y_clean_pt"], sh_clean["y_clean_m"]).statistic
    rho_sh_c = spearmanr(sh_clean["y_clean_pt"], sh_clean["y_clean_m"]).statistic
    rmse_sh_c = float(np.sqrt(np.mean((sh_clean["y_clean_pt"] - sh_clean["y_clean_m"]) ** 2)))
    print(
        f"\n[Cross-dataset consistency on shared variants]\n"
        f"  Original (n={len(sh_orig)}): r={r_sh_o:.4f}, rho={rho_sh_o:.4f}, RMSE={rmse_sh_o:.3f} kcal/mol\n"
        f"  PTMULC vs M1261C (n={len(sh_clean)}): r={r_sh_c:.4f}, rho={rho_sh_c:.4f}, RMSE={rmse_sh_c:.3f} kcal/mol"
    )

    # Save canonical preprocessed mapped datasets: data/preprocessed/ptmulc_mapped.csv & m1261c_mapped.csv
    ptmulc_mapped = build_mapped_export(pt_clean, list(pt_raw.columns))
    m1261c_mapped = build_mapped_export(m_clean, list(m_raw.columns))
    atomic_to_csv(ptmulc_mapped, PREPROC_DIR / "ptmulc_mapped.csv", index=False)
    atomic_to_csv(m1261c_mapped, PREPROC_DIR / "m1261c_mapped.csv", index=False)

    # Save clean compact datasets & changelogs in analysis/results/02_thermostability/corrected_multimutant/
    keep_cols_pt = ["spine_idx", "id", "PDB", "code", "chain", "mut_info", "mut_info_seq_pos", "NMUT", "y_orig", "y_clean", "action", "reason", "wt_seq", "mut_seq"]
    keep_cols_m = ["spine_idx", "id", "PDB", "code", "chain", "mut_info", "mut_info_seq_pos", "NMUT", "pH", "temp", "y_orig", "y_clean", "action", "reason", "wt_seq", "mut_seq"]
    atomic_to_csv(pt_clean[keep_cols_pt], OUT_DIR / "PTMULC.csv", index=False)
    atomic_to_csv(pt_log, OUT_DIR / "PTMULC_changelog.csv", index=False)
    atomic_to_csv(m_clean[keep_cols_m], OUT_DIR / "M1261C.csv", index=False)
    atomic_to_csv(m_fix_only[keep_cols_m], OUT_DIR / "M1261C_nodup_fix_only.csv", index=False)
    atomic_to_csv(m_log, OUT_DIR / "M1261C_changelog.csv", index=False)

    # 2. Evaluate Homology-Restricted MegaScale main-text models on PTMUL -> PTMULC and M1261 -> M1261C
    pt_models = get_main_model_preds(pt_fr, "ptmul")
    m_models = get_main_model_preds(m_fr, "m1261")

    pt_orig_scores = eval_models_with_bootstrap(
        pt_aligned["y"].to_numpy(float), pt_models, pt_aligned["spine_idx"].to_numpy(int), B=args.B, seed=args.seed
    )
    pt_clean_scores = eval_models_with_bootstrap(
        pt_clean["y_clean"].to_numpy(float), pt_models, pt_clean["spine_idx"].to_numpy(int), B=args.B, seed=args.seed
    )

    m_orig_scores = eval_models_with_bootstrap(
        m_aligned["y"].to_numpy(float), m_models, m_aligned["spine_idx"].to_numpy(int), B=args.B, seed=args.seed
    )
    m_fixonly_scores = eval_models_with_bootstrap(
        m_fix_only["y_clean"].to_numpy(float), m_models, m_fix_only["spine_idx"].to_numpy(int), B=args.B, seed=args.seed
    )
    m_clean_scores = eval_models_with_bootstrap(
        m_clean["y_clean"].to_numpy(float), m_models, m_clean["spine_idx"].to_numpy(int), B=args.B, seed=args.seed
    )

    pt_tab = pt_orig_scores.merge(pt_clean_scores, on=["model", "overlap"], suffixes=("_orig", "_clean"))
    m_tab = m_orig_scores.merge(m_clean_scores, on=["model", "overlap"], suffixes=("_orig", "_clean")).merge(
        m_fixonly_scores[["model", "rho", "pearson_r", "rmse", "p_one_vs_msr"]].rename(
            columns={"rho": "rho_fixonly", "pearson_r": "pearson_r_fixonly", "rmse": "rmse_fixonly", "p_one_vs_msr": "p_one_vs_msr_fixonly"}
        ),
        on="model",
    )
    atomic_to_csv(pt_tab, OUT_DIR / "PTMULC_hr_megascale_scores.csv", index=False)
    atomic_to_csv(m_tab, OUT_DIR / "M1261C_hr_megascale_scores.csv", index=False)

    # 3. Evaluate Canonical MegaScale retrains (`mega_splits`) on PTMUL -> PTMULC and M1261 -> M1261C
    pt_mega_models = get_canonical_megascale_models(pt_mega_fr, pt_fr, "ptmul")
    m_mega_models = get_canonical_megascale_models(m_mega_fr, m_fr, "m1261")

    pt_mega_orig = eval_models_with_bootstrap(
        pt_aligned["y"].to_numpy(float), pt_mega_models, pt_aligned["spine_idx"].to_numpy(int), B=args.B, seed=args.seed
    )
    pt_mega_clean = eval_models_with_bootstrap(
        pt_clean["y_clean"].to_numpy(float), pt_mega_models, pt_clean["spine_idx"].to_numpy(int), B=args.B, seed=args.seed
    )

    m_mega_orig = eval_models_with_bootstrap(
        m_aligned["y"].to_numpy(float), m_mega_models, m_aligned["spine_idx"].to_numpy(int), B=args.B, seed=args.seed
    )
    m_mega_fixonly = eval_models_with_bootstrap(
        m_fix_only["y_clean"].to_numpy(float), m_mega_models, m_fix_only["spine_idx"].to_numpy(int), B=args.B, seed=args.seed
    )
    m_mega_clean = eval_models_with_bootstrap(
        m_clean["y_clean"].to_numpy(float), m_mega_models, m_clean["spine_idx"].to_numpy(int), B=args.B, seed=args.seed
    )

    pt_mega_tab = pt_mega_orig.merge(pt_mega_clean, on=["model", "overlap"], suffixes=("_orig", "_clean"))
    m_mega_tab = m_mega_orig.merge(m_mega_clean, on=["model", "overlap"], suffixes=("_orig", "_clean")).merge(
        m_mega_fixonly[["model", "rho", "pearson_r", "rmse", "p_one_vs_msr"]].rename(
            columns={"rho": "rho_fixonly", "pearson_r": "pearson_r_fixonly", "rmse": "rmse_fixonly", "p_one_vs_msr": "p_one_vs_msr_fixonly"}
        ),
        on="model",
    )
    atomic_to_csv(pt_mega_tab, OUT_DIR / "PTMULC_canonical_megascale_scores.csv", index=False)
    atomic_to_csv(m_mega_tab, OUT_DIR / "M1261C_canonical_megascale_scores.csv", index=False)

    print("\n" + format_comparison_table(pt_mega_orig, pt_mega_clean, "CANONICAL MEGASCALE RETRAINS — TABLE 1: PTMUL vs. PTMULC"))
    print(f"  PTMULC Canonical MegaScale IUT (clean comparators): p={pt_mega_clean.attrs.get('iut_p'):.4f} (worst: {pt_mega_clean.attrs.get('iut_worst')})")

    print("\n" + format_comparison_table(m_mega_orig, m_mega_clean, "CANONICAL MEGASCALE RETRAINS — TABLE 2: M1261 vs. M1261C"))
    print(f"  M1261C Canonical MegaScale IUT (clean comparators): p={m_mega_clean.attrs.get('iut_p'):.4f} (worst: {m_mega_clean.attrs.get('iut_worst')})")

    print("\n" + format_comparison_table(m_mega_orig, m_mega_fixonly, "CANONICAL MEGASCALE SENSITIVITY: M1261 vs. M1261C (Fixes Only, No Dedup)"))

    # Also check strictly mutually non-homologous subset for Canonical MegaScale retrains (using _mega_splits_ext8_node_flags.csv)
    nf_p = REPO_ROOT / "analysis/results/00_supplementary_figs/source_data/_mega_splits_ext8_node_flags.csv"
    if nf_p.exists():
        nf = pd.read_csv(nf_p)
        bad_nodes = set(nf.loc[nf["homologous"], "node"].astype(str)) | {"test_1SAN_A", "test_1WY3_A", "test_2TMA_A"}
        for ds_lbl, df_c, mods in [("PTMULC (mutually non-homologous)", pt_clean, pt_mega_models), ("M1261C (mutually non-homologous)", m_clean, m_mega_models)]:
            node_keys = "test_" + df_c["code"].astype(str).str.upper() + "_" + df_c["chain"].astype(str)
            keep = ~node_keys.isin(bad_nodes)
            sub_df = df_c.loc[keep].reset_index(drop=True)
            print(f"\n[Homology check] {ds_lbl}: kept {len(sub_df)}/{len(df_c)} variants ({(~keep).sum()} homologous to HR or Canonical MegaScale train+val)")
            sc_sub = eval_models_with_bootstrap(sub_df["y_clean"].to_numpy(float), mods, sub_df["spine_idx"].to_numpy(int), B=args.B, seed=args.seed)
            for _, r in sc_sub[sc_sub["model"].isin(["ESM-MSR (Dual-view)", "ESM-MSR (WT only)", "Mutate Everything", "ThermoMPNN-D", "SPURS-multi", "Rosetta"])].iterrows():
                print(f"  {r['model']:22s}: rho={r['rho']:.3f}, r={r['pearson_r']:.3f}, RMSE={r['rmse']:.2f}, p_vs_msr={r['p_one_vs_msr'] if pd.notna(r['p_one_vs_msr']) else np.nan:.4f}")


if __name__ == "__main__":
    main()
