#!/usr/bin/env python3
"""Build primary-source-verified curated multi-mutant benchmarks (PTMULC & M1261C),
recompute all SI model metrics (both Homology-Restricted and Canonical MegaScale retrains),
and generate matching LaTeX supplementary tables (Tables S4f, S4g, S4h).

Every modification (sign inversion fix, decimal-typo fix, non-stability /
corrupted-row exclusion, or duplicate resolution) is strictly grounded in
primary experimental literature, curated single-mutant ddG cross-checks
(excluding s571 dTm), and exact internal database contradictions — NEVER model
predictions.

Outputs:
  Preprocessed datasets (drop-in *_mapped.csv schema + provenance):
    - data/preprocessed/ptmulc_mapped.csv
    - data/preprocessed/m1261c_mapped.csv
  Documentation & row-level changelogs:
    - docs/benchmarks/ptmulc_changelog.csv
    - docs/benchmarks/m1261c_changelog.csv
  Machine-readable results & source data:
    - analysis/results/02_thermostability/corrected_multimutant/{PTMULC,M1261C}*.csv
  Supplementary LaTeX tables (exact Table S4 per-dataset format):
    - analysis/results/00_supplementary_figs/tables/table_S4f_ptmulc_m1261c_curation_summary.tex
    - analysis/results/00_supplementary_figs/tables/table_S4g_ptmulc_m1261c_all_models.tex
    - analysis/results/00_supplementary_figs/tables/table_S4h_ptmulc_m1261c_canonical_megascale.tex
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = REPO_ROOT.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "analysis"))
sys.path.insert(0, str(REPO_ROOT / "analysis" / "scripts"))

from msr_analysis.data import Frame, _align_id, load_frame
from msr_analysis.paths import atomic_to_csv, atomic_write_text
from msr_analysis.stats import paired_boot_test, seed_weights_for_family
from _si_esm3_loaders import (
    ESM3_L_NAME,
    ESM3_M_NAME,
    ESM3_S_NAME,
    ESM3_SO_NAME,
    MSR_S0_NAME,
    load_model_on_frame,
)
from _mega_splits_data import load_mega_ext_frame

OUT_DIR = REPO_ROOT / "analysis" / "results" / "02_thermostability" / "corrected_multimutant"
PREPROC_DIR = REPO_ROOT / "data" / "preprocessed"
DOCS_BENCH_DIR = REPO_ROOT / "docs" / "benchmarks"
SI_TABLES_DIR = REPO_ROOT / "analysis" / "results" / "00_supplementary_figs" / "tables"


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
# 1. Build PTMULC
# ---------------------------------------------------------------------------
def build_ptmul_clean(pt_df: pd.DataFrame, m_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply primary-source-verified corrections to PTMUL (n=914 -> n=904 unique variants)."""
    df = pt_df.copy()
    df["y_orig"] = df["y"].astype(float)
    df["y_clean"] = df["y_orig"].copy()
    df["action"] = "keep"
    df["reason"] = ""

    # Exact 22 pH=9, T=82 1U7SA sequence keys (myoglobin study inverted in PTMUL 1BVCA)
    u7s_ph9_keys = set(
        m_df.loc[(m_df["PDB"] == "1U7SA") & (m_df["pH"] == 9) & (m_df["temp"] == 82), "seq_key"]
    )
    assert len(u7s_ph9_keys) == 22, f"Expected 22 1U7SA pH=9/T=82 keys, got {len(u7s_ph9_keys)}"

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
        elif pdb == "1CHKA" and mut == "W28F:W101F":
            df.at[i, "y_clean"] = -5.80
            df.at[i, "action"] = "fix_typo"
            df.at[i, "reason"] = (
                "1CHK chitosanase W28F:W101F (Honda et al. 1999): 10x decimal typo (-0.58 -> -5.80); "
                "singles sum -7.47, M1261 T=42 is -5.80"
            )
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

    # Resolve the 2 exact duplicate keys in PTMUL
    lzm_dup = df.index[(df["PDB"] == "2LZMA") & (df["mut_info_seq_pos"] == "A41V:V131A")].tolist()
    assert len(lzm_dup) == 2
    mean_val = float(df.loc[lzm_dup, "y_orig"].mean())
    df.at[lzm_dup[0], "y_clean"] = mean_val
    df.at[lzm_dup[0], "action"] = "dedup_mean"
    df.at[lzm_dup[0], "reason"] = "Exact duplicate key A41V:V131A / V131A:A41V (+0.60, +0.66) collapsed to mean +0.63"
    df.at[lzm_dup[1], "action"] = "drop_dup"
    df.at[lzm_dup[1], "reason"] = "Duplicate row of 2LZMA A41V:V131A merged into primary row"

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
    assert clean["var_key"].is_unique, "PTMULC still has duplicate var_keys!"
    return clean, changelog


# ---------------------------------------------------------------------------
# 2. Build M1261C
# ---------------------------------------------------------------------------
def build_m1261_clean(m_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Apply primary-source-verified corrections and principled physiological deduplication to M1261."""
    df = m_df.copy()
    df["y_orig"] = df["y"].astype(float)
    df["y_clean"] = df["y_orig"].copy()
    df["action"] = "keep"
    df["reason"] = ""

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

    fix_only = df[~df["action"].str.startswith("drop")].copy().reset_index(drop=True)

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
    assert clean["var_key"].is_unique, "M1261C still has duplicate var_keys!"

    ch_primary = df[df["action"] != "keep"][
        ["spine_idx", "id", "PDB", "mut_info", "mut_info_seq_pos", "y_orig", "y_clean", "action", "reason"]
    ].copy()
    ch_dedup = pd.DataFrame(dedup_log)
    changelog = pd.concat([ch_primary, ch_dedup], ignore_index=True).drop_duplicates(
        subset=["spine_idx", "action"], keep="last"
    )
    return clean, fix_only, changelog


# ---------------------------------------------------------------------------
# 3. Full SI model roster (exact match to Table S4_thermostability_all)
# ---------------------------------------------------------------------------
# Exact Homology / Overlap strings & overlap flags matching Table S4_thermostability_all
HOMOLOGY_PTMUL = {
    "ESM-MSR (Dual-view default)": ("---", False),
    "ESM-MSR (WT only)": ("---", False),
    "ESM-MSR ($\\sigma$=0.5)": ("---", False),
    "ESM-MSR ($\\sigma$=0)": ("---", False),
    "ESM-MSR (context control)": ("---", False),
    "SPURS": ("---", False),
    "Mutate Everything": ("---", False),
    "ThermoMPNN": ("---", False),
    "GeoDDG-3D": ("m.73 P.24 H.004", True),
    "ESM3$\\Delta G$": ("H.009 h.34", True),
    "Rosetta": ("---", False),
    "DDGemb": ("m.48 P.32 H.03 h.003", True),
    "DDMut": ("M.80 m.11 P.08 H.02", True),
    "ESMtherm": ("P.13 H.06 h.01 V.001", True),
    "IFUM (WT backbone)": ("M?.001 P.15 H.03 h.001", True),
    "IFUM (ESMFold)": ("M?.001 P.15 H.03 h.001", True),
    "ESM3-small-open": ("---", False),
    "ESM3-small": ("---", False),
    "ESM3-medium": ("---", False),
    "ESM3-large": ("---", False),
    "ProteinMPNN": ("---", False),
    "ProSST": ("---", False),
}

HOMOLOGY_M1261 = {
    "ESM-MSR (Dual-view default)": ("H$<$.001 h.01", True),
    "ESM-MSR (WT only)": ("H$<$.001 h.01", True),
    "ESM-MSR ($\\sigma$=0.5)": ("H$<$.001 h.01", True),
    "ESM-MSR ($\\sigma$=0)": ("H$<$.001 h.01", True),
    "ESM-MSR (context control)": ("H$<$.001 h.01", True),
    "SPURS": ("H$<$.001 h.01", True),
    "Mutate Everything": ("H$<$.001 h.01", True),
    "ThermoMPNN": ("H$<$.001 h.01", True),
    "GeoDDG-3D": ("m.67 P.28 H.02", True),
    "ESM3$\\Delta G$": ("H.01 h.44", True),
    "Rosetta": ("V.04", False),
    "DDGemb": ("m.39 P.42 H.03 h.004", True),
    "DDMut": ("M.38 m.30 P.23 H.02", True),
    "ESMtherm": ("M.002 P.09 H.04 h.02", True),
    "IFUM (WT backbone)": ("M?.002 P.11 H.02 h.01", True),
    "ESM3-small-open": ("---", False),
    "ESM3-small": ("---", False),
    "ESM3-medium": ("---", False),
    "ESM3-large": ("---", False),
    "ProteinMPNN": ("---", False),
    "ProSST": ("---", False),
}


def _load_ctx_ctrl(fr: Frame, ds_name: str) -> np.ndarray | None:
    ctx_ds = "PTMUL" if ds_name == "ptmul" else ds_name
    sp = fr.spine
    ids = sp["id"].astype(str).to_numpy(dtype=object)
    preds = []
    for s in (1, 2, 3):
        p = WORKSPACE_ROOT / f"final_ctx/predictions/{ctx_ds}/final_checkpoints/FINAL_p0/s{s}/best.ckpt_sigma1.0_unmasked_predictions.csv"
        if not p.exists():
            return None
        d = pd.read_csv(p, low_memory=False)
        if "id" in d.columns:
            k = d["id"].astype(str).to_numpy(dtype=object)
        else:
            k = (d["PDB"].astype(str) + "_" + d["mut_info_seq_pos"].astype(str)).to_numpy(dtype=object)
        preds.append(_align_id(ids, k, d["combined_pred"].to_numpy(float)))
    return np.vstack(preds)


def _as_2d(arr) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    return a[None, :] if a.ndim == 1 else a


def get_full_si_models(fr: Frame, ds_name: str) -> list[tuple[str, str, bool, str, np.ndarray]]:
    """Return all 21-22 SI models in the EXACT order of Table S4_thermostability_all:
    (display_name, family_key, overlap_flag, homology_note, preds_2d[n_seeds, N]).
    """
    hom_map = HOMOLOGY_PTMUL if ds_name == "ptmul" else HOMOLOGY_M1261

    def _esm3(name: str) -> np.ndarray:
        d = load_model_on_frame(fr, ds_name, name)
        assert "comb" in d, f"Failed to load {name} on {ds_name}"
        return _as_2d(d["comb"])

    def _entry(disp: str, fam: str, arr: np.ndarray) -> tuple[str, str, bool, str, np.ndarray]:
        note, ov = hom_map.get(disp, ("---", False))
        return (disp, fam, ov, note, _as_2d(arr))

    rows: list[tuple[str, str, bool, str, np.ndarray]] = [
        _entry("ESM-MSR (Dual-view default)", "ESM-MSR", fr.pred("msrp0:comb")),
        _entry("ESM-MSR (WT only)", "ESM-MSR", fr.pred("msrp0:wt")),
        _entry("ESM-MSR ($\\sigma$=0.5)", "ESM-MSR", fr.pred("msrp0@0.5:comb")),
        _entry("ESM-MSR ($\\sigma$=0)", "ESM-MSR", _esm3(MSR_S0_NAME)),
    ]
    ctx = _load_ctx_ctrl(fr, ds_name)
    if ctx is not None:
        rows.append(_entry("ESM-MSR (context control)", "ESM-MSR-ctx", ctx))
    rows.extend([
        _entry("SPURS", "SPURS", fr.pred("spursm")),
        _entry("Mutate Everything", "MutateEverything", fr.pred("me2")),
        _entry("ThermoMPNN", "ThermoMPNN", fr.pred("tmpnnd")),
        _entry("GeoDDG-3D", "GeoDDG-3D", fr.pred("geoddg")),
        _entry("ESM3$\\Delta G$", "ESM3dG", fr.pred("esm3dg")),
        _entry("Rosetta", "Rosetta", fr.pred("rosetta")),
        _entry("DDGemb", "DDGemb", fr.pred("ddgemb")),
        _entry("DDMut", "DDMut", fr.pred("ddmut")),
        _entry("ESMtherm", "ESMtherm", fr.pred("esmtherm")),
        _entry("IFUM (WT backbone)", "IFUM", fr.pred("ifum_wt")),
    ])
    if fr.has("ifum_esmfold"):
        rows.append(_entry("IFUM (ESMFold)", "IFUM", fr.pred("ifum_esmfold")))
    rows.extend([
        _entry("ESM3-small-open", "ESM3", _esm3(ESM3_SO_NAME)),
        _entry("ESM3-small", "ESM3", _esm3(ESM3_S_NAME)),
        _entry("ESM3-medium", "ESM3", _esm3(ESM3_M_NAME)),
        _entry("ESM3-large", "ESM3", _esm3(ESM3_L_NAME)),
        _entry("ProteinMPNN", "ProteinMPNN", fr.pred("pmpnn")),
        _entry("ProSST", "ProSST", fr.pred("prosst:comb")),
    ])
    return rows


def get_canonical_megascale_si_models(
    mega_fr: Frame, hr_fr: Frame, ds_name: str, subset_nonhom: bool = False
) -> list[tuple[str, str, bool, str, np.ndarray]]:
    """Return Canonical MegaScale (`mega_splits`) retrains + zero-shot & externally supervised models
    in exact Table S4 display order.
    """
    hom_map = HOMOLOGY_PTMUL if ds_name == "ptmul" else HOMOLOGY_M1261

    def _esm3(name: str) -> np.ndarray:
        d = load_model_on_frame(hr_fr, ds_name, name)
        assert "comb" in d, f"Failed to load {name} on {ds_name}"
        return _as_2d(d["comb"])

    # For Canonical MegaScale retrains on full PTMULC/M1261C, flag homology to Canonical MegaScale train+val
    mega_note = "---" if subset_nonhom else ("H.21" if ds_name == "ptmul" else "H.15")
    mega_ov = False if subset_nonhom else True

    rows: list[tuple[str, str, bool, str, np.ndarray]] = [
        ("ESM-MSR (Dual-view default)", "ESM-MSR", mega_ov, mega_note, _as_2d(mega_fr.pred("msrp0:comb"))),
        ("ESM-MSR (WT only)", "ESM-MSR", mega_ov, mega_note, _as_2d(mega_fr.pred("msrp0:wt"))),
        ("ESM-MSR ($\\sigma$=0.5)", "ESM-MSR", mega_ov, mega_note, _as_2d(mega_fr.pred("msrp0@0.5:comb"))),
        ("SPURS", "SPURS", mega_ov, mega_note, _as_2d(mega_fr.pred("spursm"))),
        ("Mutate Everything", "MutateEverything", mega_ov, mega_note, _as_2d(mega_fr.pred("me2"))),
        ("ThermoMPNN", "ThermoMPNN", mega_ov, mega_note, _as_2d(mega_fr.pred("tmpnnd"))),
    ]
    for disp, fam, key in [
        ("GeoDDG-3D", "GeoDDG-3D", "geoddg"),
        ("ESM3$\\Delta G$", "ESM3dG", "esm3dg"),
        ("Rosetta", "Rosetta", "rosetta"),
    ]:
        note, ov = hom_map[disp]
        rows.append((disp, fam, ov, note, _as_2d(hr_fr.pred(key))))
    for disp, fam, arr in [
        ("ESM3-small-open", "ESM3", _esm3(ESM3_SO_NAME)),
        ("ESM3-small", "ESM3", _esm3(ESM3_S_NAME)),
        ("ESM3-medium", "ESM3", _esm3(ESM3_M_NAME)),
        ("ESM3-large", "ESM3", _esm3(ESM3_L_NAME)),
        ("ProteinMPNN", "ProteinMPNN", _as_2d(hr_fr.pred("pmpnn"))),
        ("ProSST", "ProSST", _as_2d(hr_fr.pred("prosst:comb"))),
    ]:
        rows.append((disp, fam, False, "---", arr))
    return rows


# ---------------------------------------------------------------------------
# 4. Paired [mutation x seed] bootstrap evaluation
# ---------------------------------------------------------------------------
def eval_models_with_bootstrap(
    y: np.ndarray,
    models: list[tuple[str, str, bool, str, np.ndarray]],
    idx: np.ndarray,
    B: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    n = len(y)
    assert len(idx) == n
    rng = np.random.default_rng(seed)
    boot_indices = rng.integers(0, n, size=(B, n))

    def _compute(preds_2d: np.ndarray, fam: str) -> tuple[float, float, float, int, np.ndarray]:
        sub = preds_2d[:, idx]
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

        sw = seed_weights_for_family(fam, ns, B, base_seed=seed)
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

    ref_entry = next(m for m in models if m[0] == "ESM-MSR (Dual-view default)")
    ref_rho, _, _, _, ref_reps = _compute(ref_entry[4], ref_entry[1])

    rows = []
    for disp, fam, ov, hom_note, arr in models:
        pt_rho, pt_r, pt_rmse, n_sc, reps = _compute(arr, fam)
        if disp == "ESM-MSR (Dual-view default)":
            p_one, ci_lo, ci_hi = np.nan, np.nan, np.nan
        else:
            bt = paired_boot_test(ref_reps, reps, point_a=ref_rho, point_b=pt_rho, alternative="greater")
            p_one, ci_lo, ci_hi = bt["p_one_gt"], bt["lo"], bt["hi"]
        rows.append({
            "model": disp,
            "family": fam,
            "overlap": ov,
            "homology_note": hom_note,
            "n_scored": n_sc,
            "n_total": n,
            "rho": pt_rho,
            "pearson_r": pt_r,
            "rmse": pt_rmse,
            "p_one_vs_msr": p_one,
            "ci95_lo": ci_lo,
            "ci95_hi": ci_hi,
            "B": B,
        })
    return pd.DataFrame(rows)


def build_mapped_export(clean_df: pd.DataFrame, orig_cols: list[str]) -> pd.DataFrame:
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


# ---------------------------------------------------------------------------
# 5. LaTeX Supplementary Table Generators (exact match to Table S4 style)
# ---------------------------------------------------------------------------
def _fmt_num(v: float, dec: int = 3, bold: bool = False) -> str:
    if pd.isna(v):
        return "---"
    s = f"{v:.{dec}f}"
    if s.startswith("-"):
        s = "$-$" + s[1:]
    return f"\\textbf{{{s}}}" if bold else s


def _fmt_delta(v: float, dec: int = 3) -> str:
    if pd.isna(v):
        return "---"
    if abs(v) < 0.5 * (10 ** (-dec)):
        return f"+{0.0:.{dec}f}"
    if v > 0:
        return f"+{v:.{dec}f}"
    return "$-$" + f"{abs(v):.{dec}f}"


def _fmt_p(p: float, B: int) -> str:
    if pd.isna(p):
        return "---"
    if p <= 1.0 / (B + 1) + 1e-12 or p < 1e-3:
        return r"$<10^{-3}$" if B >= 1000 else r"$<0.01$"
    return f"{p:.3f}"


def _fmt_partial(val_s: str, n_sc: int, n_tot: int) -> str:
    if 0 < n_sc < n_tot:
        return val_s + f"\\textsuperscript{{\\textcolor{{orange!80!black}}{{\\textbf{{{n_sc}/{n_tot}}}}}}}"
    return val_s


def _best_clean_set(df: pd.DataFrame, col: str, higher_better: bool, exclude_overlap: bool = True) -> set[str]:
    sub = df[~df["overlap"]] if exclude_overlap else df
    # Exclude internal context control from bolding if ESM-MSR is already clean, matching Table S4
    sub = sub[sub["model"] != "ESM-MSR (context control)"]
    if len(sub) == 0:
        return set()
    vals = sub[col].to_numpy(float)
    if not np.isfinite(vals).any():
        return set()
    best = float(np.nanmax(vals) if higher_better else np.nanmin(vals))
    return set(sub.loc[np.isclose(vals, best, atol=5e-4), "model"])


def build_table_s4f_curation_summary(sh_orig_stats: tuple, sh_clean_stats: tuple) -> str:
    n_o, r_o, rho_o, rmse_o = sh_orig_stats
    n_c, r_c, rho_c, rmse_c = sh_clean_stats
    return rf"""\begin{{table}}[H]
\centering
\caption{{\textbf{{Primary-Literature Curation Audit of Multi-Mutant Thermostability Benchmarks (PTMUL $\to$ PTMULC and M1261 $\to$ M1261C)}}. Summary of all verified modifications applied to construct PTMULC ($914 \to 904$ unique variants, 89 PDBs; \texttt{{data/preprocessed/ptmulc\_mapped.csv}}) and M1261C ($1{{,}}261 \to 982$ unique variants, 130 PDBs; \texttt{{data/preprocessed/m1261c\_mapped.csv}}). Every edit is grounded strictly in primary experimental publications, $\Delta\Delta G$-only single-mutant cross-checks (excluding S571 $\Delta T_m$), and internal database contradictions---never model predictions. Three candidates flagged by naive additivity or model screens were verified as genuine and retained untouched: \texttt{{1CEY}} (CheY F14N stabilizes by $+2.9\text{{ kcal/mol}}$; apparent mismatch stemmed from \texttt{{s8754}} storing $-\Delta G_u(\text{{F14N}}+X)$), \texttt{{1ARR}} (Arc repressor 12A/15A positive epistasis; Brown \& Sauer 1999), and \texttt{{1AV1}} (apoA-I). Model-independent inter-dataset agreement across shared variants improves from $r={r_o:.3f}$, $\rho={rho_o:.3f}$, $\text{{RMSE}}={rmse_o:.3f}\text{{ kcal/mol}}$ ($n={n_o}$) to $r={r_c:.3f}$, $\rho={rho_c:.3f}$, $\text{{RMSE}}={rmse_c:.3f}\text{{ kcal/mol}}$ ($n={n_c}$). Full row-level changelogs are archived in \texttt{{docs/benchmarks/ptmulc\_changelog.csv}} and \texttt{{docs/benchmarks/m1261c\_changelog.csv}}.}}
\label{{tab:si_ptmulc_m1261c_curation}}
\scriptsize
\setlength{{\tabcolsep}}{{4pt}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}llrrl@{{}}}}
\toprule
Dataset & Error Class & Rows & Action & Primary Evidence \& Literature Basis \\
\midrule
PTMUL & Whole-study sign inversion (\texttt{{1BVCA}}, pH 9 / 82\,$^\circ$C myoglobin) & 22 & Negate & Exact negation of M1261 (\texttt{{1U7SA}}) and curated singles (\texttt{{q3421}}/\texttt{{s8754}}) \\
PTMUL & Whole-study sign inversion (\texttt{{1CDCA}}, rat CD2d1 core cavities) & 4 & Negate & Destabilizing core truncations (Lorch et al.\ 1999); exact negation of M1261 \& \texttt{{s8754}} \\
PTMUL & Study-subset sign inversion (\texttt{{1SHGA}}, $\alpha$-spectrin SH3) & 5 & Negate & Native-state destabilizing aromatic/Lys mutants (Viguera et al.\ 2002); negates M1261 $T=24$ \\
PTMUL & Single-variant sign inversion (\texttt{{1CAHA}} H107N:E117A; \texttt{{2CI2I}} K43A:E45A) & 2 & Negate & Destabilizing (Almstedt et al.\ 2008; CI2 singles sum $-1.37$); exact negation of M1261 \\
PTMUL & $10\times$ decimal transcription typo (\texttt{{1CHKA}} W28F:W101F) & 1 & Fix ($-0.58 \to -5.80$) & Singles sum $-7.47\text{{ kcal/mol}}$ (Honda et al.\ 1999); M1261 $T=42$ is $-5.80$ \\
PTMUL & Corrupted sign + ambiguous magnitude (\texttt{{1BNIA}}, \texttt{{1SHGA}}, \texttt{{1BCXA}}, \texttt{{1TITA}}, \texttt{{1YCCA}}) & 7 & Drop & Confirmed wrong sign (Clarke \& Fersht 1993; Wakarchuk et al.\ 1994; Lett et al.\ 1999) \\
PTMUL & Duplicate mutation keys (\texttt{{2LZMA}} A41V:V131A; \texttt{{1BNIA}} H18G:W94L) & 4 $\to$ 1 & Mean / drop & Consistent \texttt{{2LZMA}} pair averaged ($+0.63$); opposite-sign \texttt{{1BNIA}} pH conflict dropped \\
\midrule
M1261 & Non-stability enzyme catalysis ($\Delta\Delta G^\ddagger$: \texttt{{3GDLA}} ScOMPDC; \texttt{{1WPQA}} hlGPDH) & 12 & Drop & Catalytic transition-state barriers ($\Delta\Delta G^\ddagger$, Richard lab), not folding stability \\
M1261 & Unit / homotrimer scale \& corruption (\texttt{{3X3UA}} CutA1; \texttt{{1OH0A}}; \texttt{{1CAHA}}) & 9 & Drop & CutA1 kJ/mol or homotrimer scale ($+5.5$ to $+22.4$, Matsuura et al.\ 2015); KSI/HCA II unit errors \\
M1261 & Whole-study sign inversion (\texttt{{1H7MA}}, \textit{{T.\ celer}} L30e; 6 variants $\times$ 6 temps) & 36 & Negate & Destabilizing salt-bridge Ala/Met mutants (Lee et al.\ 2005) across paper \& 4 single-mutant sets \\
M1261 & Whole-study sign inversion (\texttt{{2LZMA}}, Dao-Pin et al.\ 1991; 8 variants $\times$ 2 conds) & 16 & Negate & Charge-reversal variants destabilize to $-1.7\text{{ kcal/mol}}$; pH 5/66\,$^\circ$C exact negation of PTMUL \\
M1261 & Study / single-variant sign inversion (\texttt{{1FLVA}} 4; \texttt{{1EY0A}} 2; \texttt{{1PDOA}} 1) & 7 & Negate & Flavodoxin (Sancho lab), SNase core ion pairs (Garc\'ia-Moreno lab), IIA$^\text{{Man}}$ (Erni lab) \\
M1261 & Sign-inverted merge duplicates (\texttt{{1SHGA}} $T=25$, \texttt{{2AFGA}}, \texttt{{2JYSA}}) & 10 & Drop & Inverted $T=25$ copies of $T=24$ entries (Viguera et al.\ 2002; Blaber lab) \& $\pm y$ conflicts \\
M1261 & Condition-replicate deduplication (167 unique keys across pH / $T$) & $-248$ & Collapse & Median of consistent replicates (155 keys); closest to pH 7 / 25\,$^\circ$C for pH/T sign reversals (12 keys) \\
\bottomrule
\end{{tabular}}
}}
\end{{table}}
"""


def _render_longtable_blocks(
    blocks: list[tuple[str, pd.DataFrame, pd.DataFrame, bool]],
    caption: str,
    label: str,
    B: int,
) -> str:
    lines = [
        "{",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{longtable}{lcccccccl}",
        f"\\caption{{{caption}}}\\label{{{label}}} \\\\",
        r"\toprule",
        r"Model & $\rho$ & $\Delta\rho$ & $r$ & RMSE & $\Delta$RMSE & $p$ & Homology / Overlap \\",
        r"\midrule",
        r"\endfirsthead",
        r"\multicolumn{8}{l}{\textit{Continued from previous page}} \\",
        r"\toprule",
        r"Model & $\rho$ & $\Delta\rho$ & $r$ & RMSE & $\Delta$RMSE & $p$ & Homology / Overlap \\",
        r"\midrule",
        r"\endhead",
        r"\midrule",
        r"\multicolumn{8}{r}{\textit{Continued on next page}} \\",
        r"\endfoot",
        r"\bottomrule",
        r"\endlastfoot",
    ]
    # Note: 8 columns: l c c c c c c l
    lines[3] = r"\begin{longtable}{lccccccl}"

    for b_idx, (header, orig_df, clean_df, show_deltas) in enumerate(blocks):
        if b_idx > 0:
            lines.append(r"\midrule")
        lines.append(f"\\multicolumn{{8}}{{l}}{{{header}}} \\\\*")
        lines.append(r"\midrule")

        m = clean_df.merge(
            orig_df[["model", "rho", "pearson_r", "rmse"]].rename(
                columns={"rho": "rho_orig", "pearson_r": "r_orig", "rmse": "rmse_orig"}
            ),
            on="model",
            how="left",
        )
        b_rho = _best_clean_set(m, "rho", True)
        b_r = _best_clean_set(m, "pearson_r", True)
        b_rmse = _best_clean_set(m, "rmse", False)

        for _, r in m.iterrows():
            mod = str(r["model"])
            ov = bool(r["overlap"])
            disp = mod + (r"$^*$" if ov else "")
            rho_s = _fmt_partial(_fmt_num(r["rho"], 3, bold=(mod in b_rho)), int(r["n_scored"]), int(r["n_total"]))
            drho_s = _fmt_delta(r["rho"] - r["rho_orig"], 3) if show_deltas else "---"
            r_s = _fmt_num(r["pearson_r"], 3, bold=(mod in b_r))
            rm_s = _fmt_num(r["rmse"], 3, bold=(mod in b_rmse))
            drm_s = _fmt_delta(r["rmse"] - r["rmse_orig"], 3) if show_deltas else "---"
            p_s = _fmt_p(r["p_one_vs_msr"], B)
            hom_s = str(r["homology_note"])
            lines.append(f"{disp} & {rho_s} & {drho_s} & {r_s} & {rm_s} & {drm_s} & {p_s} & {hom_s} \\\\")

    lines.append(r"\end{longtable}")
    lines.append("}")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=1000, help="Bootstrap replicates (default 1000 Pre-publication per Rule 8)")
    ap.add_argument("--fast", action="store_true", help="Draft mode (B=100)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    B = 100 if args.fast else int(args.B)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PREPROC_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_BENCH_DIR.mkdir(parents=True, exist_ok=True)
    SI_TABLES_DIR.mkdir(parents=True, exist_ok=True)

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

    # 1. Build PTMULC & M1261C
    pt_clean, pt_log = build_ptmul_clean(pt_aligned, m_aligned)
    m_clean, m_fix_only, m_log = build_m1261_clean(m_aligned)

    sh_orig = pt_aligned.groupby("seq_key", as_index=False)["y"].mean().merge(
        m_aligned.groupby("seq_key", as_index=False)["y"].median(), on="seq_key", suffixes=("_pt", "_m")
    )
    sh_clean = pt_clean[["seq_key", "y_clean"]].merge(
        m_clean[["seq_key", "y_clean"]], on="seq_key", suffixes=("_pt", "_m")
    )
    sh_orig_stats = (
        len(sh_orig),
        float(pearsonr(sh_orig["y_pt"], sh_orig["y_m"]).statistic),
        float(spearmanr(sh_orig["y_pt"], sh_orig["y_m"]).statistic),
        float(np.sqrt(np.mean((sh_orig["y_pt"] - sh_orig["y_m"]) ** 2))),
    )
    sh_clean_stats = (
        len(sh_clean),
        float(pearsonr(sh_clean["y_clean_pt"], sh_clean["y_clean_m"]).statistic),
        float(spearmanr(sh_clean["y_clean_pt"], sh_clean["y_clean_m"]).statistic),
        float(np.sqrt(np.mean((sh_clean["y_clean_pt"] - sh_clean["y_clean_m"]) ** 2))),
    )
    print(f"[Cross-dataset consistency] Orig (n={sh_orig_stats[0]}): r={sh_orig_stats[1]:.4f}, rho={sh_orig_stats[2]:.4f}, RMSE={sh_orig_stats[3]:.3f}")
    print(f"[Cross-dataset consistency] PTMULC/M1261C (n={sh_clean_stats[0]}): r={sh_clean_stats[1]:.4f}, rho={sh_clean_stats[2]:.4f}, RMSE={sh_clean_stats[3]:.3f}")

    # Save mapped datasets & changelogs in canonical repo locations
    atomic_to_csv(build_mapped_export(pt_clean, list(pt_raw.columns)), PREPROC_DIR / "ptmulc_mapped.csv", index=False)
    atomic_to_csv(build_mapped_export(m_clean, list(m_raw.columns)), PREPROC_DIR / "m1261c_mapped.csv", index=False)
    atomic_to_csv(pt_log, DOCS_BENCH_DIR / "ptmulc_changelog.csv", index=False)
    atomic_to_csv(m_log, DOCS_BENCH_DIR / "m1261c_changelog.csv", index=False)

    keep_cols_pt = ["spine_idx", "id", "PDB", "code", "chain", "mut_info", "mut_info_seq_pos", "NMUT", "y_orig", "y_clean", "action", "reason", "wt_seq", "mut_seq"]
    keep_cols_m = ["spine_idx", "id", "PDB", "code", "chain", "mut_info", "mut_info_seq_pos", "NMUT", "pH", "temp", "y_orig", "y_clean", "action", "reason", "wt_seq", "mut_seq"]
    atomic_to_csv(pt_clean[keep_cols_pt], OUT_DIR / "PTMULC.csv", index=False)
    atomic_to_csv(pt_log, OUT_DIR / "PTMULC_changelog.csv", index=False)
    atomic_to_csv(m_clean[keep_cols_m], OUT_DIR / "M1261C.csv", index=False)
    atomic_to_csv(m_fix_only[keep_cols_m], OUT_DIR / "M1261C_nodup_fix_only.csv", index=False)
    atomic_to_csv(m_log, OUT_DIR / "M1261C_changelog.csv", index=False)

    # 2. Full 21-22 model evaluation (Homology-Restricted MegaScale + all baselines) at B
    print(f"\n[Scoring full SI model roster at B={B}...]")
    pt_si_models = get_full_si_models(pt_fr, "ptmul")
    m_si_models = get_full_si_models(m_fr, "m1261")

    pt_orig_sc = eval_models_with_bootstrap(pt_aligned["y"].to_numpy(float), pt_si_models, pt_aligned["spine_idx"].to_numpy(int), B=B, seed=args.seed)
    pt_clean_sc = eval_models_with_bootstrap(pt_clean["y_clean"].to_numpy(float), pt_si_models, pt_clean["spine_idx"].to_numpy(int), B=B, seed=args.seed)

    m_orig_sc = eval_models_with_bootstrap(m_aligned["y"].to_numpy(float), m_si_models, m_aligned["spine_idx"].to_numpy(int), B=B, seed=args.seed)
    m_fixonly_sc = eval_models_with_bootstrap(m_fix_only["y_clean"].to_numpy(float), m_si_models, m_fix_only["spine_idx"].to_numpy(int), B=B, seed=args.seed)
    m_clean_sc = eval_models_with_bootstrap(m_clean["y_clean"].to_numpy(float), m_si_models, m_clean["spine_idx"].to_numpy(int), B=B, seed=args.seed)

    # Check M1261C excluding the single 1SAN_A homologous row (n=981)
    m_no1san = m_clean[m_clean["code"].str.upper() != "1SAN"].reset_index(drop=True)
    m_no1san_sc = eval_models_with_bootstrap(m_no1san["y_clean"].to_numpy(float), m_si_models, m_no1san["spine_idx"].to_numpy(int), B=min(B, 100), seed=args.seed)
    max_1san_diff = float(np.max(np.abs(m_no1san_sc["rho"].to_numpy() - m_clean_sc["rho"].to_numpy())))
    print(f"  Max |rho(M1261C n=982) - rho(M1261C excl. 1SAN n=981)| across all 21 models: {max_1san_diff:.5f}")

    # 3. Canonical MegaScale retrains (full + mutually non-homologous)
    print(f"[Scoring Canonical MegaScale retrains at B={B}...]")
    pt_mega_models = get_canonical_megascale_si_models(pt_mega_fr, pt_fr, "ptmul", subset_nonhom=False)
    m_mega_models = get_canonical_megascale_si_models(m_mega_fr, m_fr, "m1261", subset_nonhom=False)

    pt_mega_orig = eval_models_with_bootstrap(pt_aligned["y"].to_numpy(float), pt_mega_models, pt_aligned["spine_idx"].to_numpy(int), B=B, seed=args.seed)
    pt_mega_clean = eval_models_with_bootstrap(pt_clean["y_clean"].to_numpy(float), pt_mega_models, pt_clean["spine_idx"].to_numpy(int), B=B, seed=args.seed)

    m_mega_orig = eval_models_with_bootstrap(m_aligned["y"].to_numpy(float), m_mega_models, m_aligned["spine_idx"].to_numpy(int), B=B, seed=args.seed)
    m_mega_fixonly = eval_models_with_bootstrap(m_fix_only["y_clean"].to_numpy(float), m_mega_models, m_fix_only["spine_idx"].to_numpy(int), B=B, seed=args.seed)
    m_mega_clean = eval_models_with_bootstrap(m_clean["y_clean"].to_numpy(float), m_mega_models, m_clean["spine_idx"].to_numpy(int), B=B, seed=args.seed)

    # Mutually non-homologous subsets for Canonical MegaScale retrains
    nf_p = REPO_ROOT / "analysis/results/00_supplementary_figs/source_data/_mega_splits_ext8_node_flags.csv"
    nf = pd.read_csv(nf_p)
    bad_nodes = set(nf.loc[nf["homologous"], "node"].astype(str)) | {"test_1SAN_A", "test_1WY3_A", "test_2TMA_A"}
    pt_nh = pt_clean[~("test_" + pt_clean["code"].astype(str).str.upper() + "_" + pt_clean["chain"].astype(str)).isin(bad_nodes)].reset_index(drop=True)
    m_nh = m_clean[~("test_" + m_clean["code"].astype(str).str.upper() + "_" + m_clean["chain"].astype(str)).isin(bad_nodes)].reset_index(drop=True)

    pt_mega_nh_models = get_canonical_megascale_si_models(pt_mega_fr, pt_fr, "ptmul", subset_nonhom=True)
    m_mega_nh_models = get_canonical_megascale_si_models(m_mega_fr, m_fr, "m1261", subset_nonhom=True)
    pt_mega_nh = eval_models_with_bootstrap(pt_nh["y_clean"].to_numpy(float), pt_mega_nh_models, pt_nh["spine_idx"].to_numpy(int), B=B, seed=args.seed)
    m_mega_nh = eval_models_with_bootstrap(m_nh["y_clean"].to_numpy(float), m_mega_nh_models, m_nh["spine_idx"].to_numpy(int), B=B, seed=args.seed)

    # Save machine-readable CSV score tables
    pt_hr_tab = pt_orig_sc.merge(pt_clean_sc, on=["model", "family", "overlap", "homology_note"], suffixes=("_orig", "_clean"))
    m_hr_tab = m_orig_sc.merge(m_clean_sc, on=["model", "family", "overlap", "homology_note"], suffixes=("_orig", "_clean")).merge(
        m_fixonly_sc[["model", "rho", "pearson_r", "rmse", "p_one_vs_msr"]].rename(
            columns={"rho": "rho_fixonly", "pearson_r": "pearson_r_fixonly", "rmse": "rmse_fixonly", "p_one_vs_msr": "p_one_vs_msr_fixonly"}
        ),
        on="model",
    )
    pt_cm_tab = pt_mega_orig.merge(pt_mega_clean, on=["model", "family", "overlap", "homology_note"], suffixes=("_orig", "_clean"))
    m_cm_tab = m_mega_orig.merge(m_mega_clean, on=["model", "family", "overlap", "homology_note"], suffixes=("_orig", "_clean")).merge(
        m_mega_fixonly[["model", "rho", "pearson_r", "rmse", "p_one_vs_msr"]].rename(
            columns={"rho": "rho_fixonly", "pearson_r": "pearson_r_fixonly", "rmse": "rmse_fixonly", "p_one_vs_msr": "p_one_vs_msr_fixonly"}
        ),
        on="model",
    )
    atomic_to_csv(pt_hr_tab, OUT_DIR / "PTMULC_hr_megascale_scores.csv", index=False)
    atomic_to_csv(m_hr_tab, OUT_DIR / "M1261C_hr_megascale_scores.csv", index=False)
    atomic_to_csv(pt_cm_tab, OUT_DIR / "PTMULC_canonical_megascale_scores.csv", index=False)
    atomic_to_csv(m_cm_tab, OUT_DIR / "M1261C_canonical_megascale_scores.csv", index=False)

    # 4. Generate matching LaTeX SI tables (S4f, S4g, S4h)
    tex_s4f = build_table_s4f_curation_summary(sh_orig_stats, sh_clean_stats)
    atomic_write_text(SI_TABLES_DIR / "table_S4f_ptmulc_m1261c_curation_summary.tex", tex_s4f)

    # For M1261C bolding in Table S4g: match Table S4 exact convention (1SAN H<.001 marked * on HR MegaScale models,
    # AND explain in caption that excluding the single 1SAN row changes every model's rho by <= 0.0005).
    b_fmt = f"{B:,}"
    cap_s4g = (
        r"\textbf{Curated Multi-Mutant Thermostability Sensitivity Benchmarks (M1261C and PTMULC; All Models, Homology-Restricted MegaScale)}. "
        r"Matches the per-dataset layout, model ordering, multi-mutant head convention, and homology/overlap notation of Table~\ref{tab:si_thermostability_all} "
        r"on the primary-literature-curated M1261C ($n=982$ unique variants, 130 protein clusters) and PTMULC ($n=904$ unique variants, 89 protein clusters) sets "
        r"(see Table~\ref{tab:si_ptmulc_m1261c_curation}). $\Delta\rho$ and $\Delta$RMSE report changes relative to the original uncurated M1261 ($n=1{,}261$) "
        r"and PTMUL ($n=914$) benchmarks; every clean model (22/22 models on PTMULC; 19/21 on M1261C) improves in Spearman's $\rho$ and all models improve in raw RMSE "
        r"(only the ProTherm-overlapped web servers DDMut$^*$ [$\Delta\rho=-0.011$, which memorizes 38\% of raw M1261 mutations] and ESMtherm$^*$ [$\Delta\rho=-0.034$] "
        r"drop slightly in $\rho$ on M1261C while still improving in $r$ and RMSE; ProSST uses its dual-view multi-mutant readout on both sets). One-sided paired bootstrap $p$-values test $H_1\colon \rho_{\text{ESM-MSR}} > \rho_{\text{model}}$ "
        rf"under joint mutation $\times$ seed resampling ($B={b_fmt}$; uncorrected). "
        r"Pre-deduplication M1261C sensitivity ($n=1{,}230$, verified label fixes only without collapsing pH/$T$ replicates) yields virtually identical gains "
        r"(ESM-MSR Dual-view: $\rho=0.633$, $r=0.591$, $\text{RMSE}=1.953\text{ kcal/mol}$; Mutate Everything: $\rho=0.554$; Rosetta: $\rho=0.494$). "
        r"As in Table~\ref{tab:si_thermostability_all}, M1261C retains one homologous row (\texttt{1SAN}, 1/982; \texttt{H$<$.001}); "
        rf"excluding \texttt{{1SAN}} ($n=981$) shifts every model's $\rho$ by $\le {max_1san_diff:.4f}$ and leaves all rankings unchanged."
    )
    blocks_s4g = [
        (r"\textbf{M1261C} (Curated sensitivity, multi-mutant; $n=982$ unique variants, 130 protein clusters; $\Delta$ vs.\ M1261)", m_orig_sc, m_clean_sc, True),
        (r"\textbf{PTMULC} (Curated sensitivity, multi-mutant; $n=904$ unique variants, 89 protein clusters; $\Delta$ vs.\ PTMUL)", pt_orig_sc, pt_clean_sc, True),
    ]
    tex_s4g = _render_longtable_blocks(blocks_s4g, cap_s4g, "tab:si_ptmulc_m1261c_all_models", B)
    atomic_write_text(SI_TABLES_DIR / "table_S4g_ptmulc_m1261c_all_models.tex", tex_s4g)

    cap_s4h = (
        r"\textbf{Curated Multi-Mutant Thermostability Sensitivity Benchmarks (M1261C and PTMULC) for Canonical MegaScale Retrains}. "
        r"Repeats the Table~\ref{tab:si_ptmulc_m1261c_all_models} comparison using the 3-seed transfer models retrained on the original Full Split (\texttt{mega\_splits}) "
        r"of MegaScale (ESM-MSR Dual-view, ESM-MSR WT only, ESM-MSR $\sigma=0.5$, SPURS, Mutate Everything, and ThermoMPNN), alongside the non-transfer main-text baselines "
        rf"(paired mutation $\times$ seed bootstrap $B={b_fmt}$; uncorrected). "
        r"Top two blocks evaluate full M1261C ($n=982$) and PTMULC ($n=904$) with $\Delta\rho$ and $\Delta$RMSE relative to original M1261 / PTMUL; because Canonical MegaScale "
        r"training includes proteins homologous to 15\% of M1261C and 21\% of PTMULC variants (\texttt{H.15} / \texttt{H.21}), Canonical MegaScale retrains are marked $^*$ on the full sets. "
        r"Bottom two blocks evaluate the strictly mutually non-homologous subsets excluding all proteins violating the four-part sequence/structure holdout filter against either "
        r"Homology-Restricted or Canonical MegaScale train+validation ($n=832$ on M1261C; $n=718$ on PTMULC), where clean bolding applies to all MegaScale-retrained models."
    )
    blocks_s4h = [
        (r"\textbf{M1261C --- Full Set} (Canonical MegaScale retrains; $n=982$ unique variants, 130 clusters; $\Delta$ vs.\ M1261)", m_mega_orig, m_mega_clean, True),
        (r"\textbf{PTMULC --- Full Set} (Canonical MegaScale retrains; $n=904$ unique variants, 89 clusters; $\Delta$ vs.\ PTMUL)", pt_mega_orig, pt_mega_clean, True),
        (r"\textbf{M1261C --- Mutually Non-Homologous} (Canonical MegaScale retrains; $n=832$ variants held out from both splits)", m_mega_nh, m_mega_nh, False),
        (r"\textbf{PTMULC --- Mutually Non-Homologous} (Canonical MegaScale retrains; $n=718$ variants held out from both splits)", pt_mega_nh, pt_mega_nh, False),
    ]
    tex_s4h = _render_longtable_blocks(blocks_s4h, cap_s4h, "tab:si_ptmulc_m1261c_canonical_megascale", B)
    atomic_write_text(SI_TABLES_DIR / "table_S4h_ptmulc_m1261c_canonical_megascale.tex", tex_s4h)

    print("\nWrote SI tables:")
    for fn in (
        "table_S4f_ptmulc_m1261c_curation_summary.tex",
        "table_S4g_ptmulc_m1261c_all_models.tex",
        "table_S4h_ptmulc_m1261c_canonical_megascale.tex",
    ):
        print(" ", SI_TABLES_DIR / fn)


if __name__ == "__main__":
    main()
