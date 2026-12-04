"""Render Main Figure 5 Panel a (post-WT-only-screening 3D visualization of Ubiquitin 1UBQ)
using the ChimeraX-ESM-MSR plugin GUI (Tab 2 Visualization).

Run with:
    chimerax --script analysis/scoring/render_fig5a_chimerax.py
"""
import os
import time
from pathlib import Path
from chimerax.core.commands import run
from Qt.QtCore import QCoreApplication

REPO = Path("/home/sareeves/playground/esm-msr-devel/wt-figure5-gui-scaling")
OUT_DIR = REPO / "analysis/results/10_inference_resources"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PDB = Path("/home/sareeves/software/esm-msr/data/structures/single_chain/1UBQ_A_processed.pdb")
CSV = OUT_DIR / "fig5a_1ubq_wt_singles.csv"
OUT_PNG = OUT_DIR / "fig5a_1ubq_wt_screen.png"


def pump(sec=0.25):
    t0 = time.time()
    while time.time() - t0 < sec:
        QCoreApplication.processEvents()
        time.sleep(0.02)


run(session, f"open {PDB}")
run(session, "esm_msr open")
pump(0.4)

tools = [t for t in session.tools.list() if t.__class__.__name__ == "ESM_MSR_Tool"]
assert tools, "ESM_MSR_Tool not found — install ChimeraX-ESM_MSR bundle first."
tool = tools[0]

# Load GUI-screened WT-only CSV via the ESM-MSR GUI
tool.script_output_csv_path_edit.setText(str(CSV))
tool.predicted_output_path = str(CSV)
tool._refresh_load_last_output_button()
tool.load_last_output_button.click()
pump(0.4)

# Configure Tab 2 Visualization settings via GUI widgets
tool.exclude_mut_cys_checkbox.setChecked(True)
tool.exclude_mut_pro_checkbox.setChecked(True)
tool.pos_threshold_spinbox.setValue(0.415)  # Top 5 stabilizing non-C/P hits: E24A, P38I, Q31F, N25S, H68Y
tool.neg_threshold_spinbox.setValue(-10.0)
tool.auto_range_checkbox.setChecked(False)
tool.range_min_spinbox.setValue(-0.9)
tool.range_max_spinbox.setValue(0.9)
idx_prgn = tool.palette_combobox.findData("purple_white_green")
tool.palette_combobox.setCurrentIndex(idx_prgn)
tool.color_backbone_checkbox.setChecked(False)
tool.update_viz_button.click()
pump(0.4)

# Match viewport aspect ratio (11:8) to saved PNG (2200x1600) so key & 2dlabels map identically
run(session, "windowsize 1100 800")
run(session, "set bgColor white; lighting soft; graphics silhouettes true width 1.8")
run(session, "color #1/A #e5e9ef target c")
run(session, "size #2 stickRadius 0.30")

# Orient Ubiquitin so alpha-helix + 5-strand beta-sheet and all 5 hits are cleanly separated
run(session, "view orient")
run(session, "turn y -34; turn x 18; turn z -16")
run(session, "view #1/A:1-72 pad 0.12")
run(session, "zoom 1.24")
run(session, "move x -1.6; move y 1.0")

# Clean colorbar key + unit label well inside lower-left margin
run(session, "2dlabels delete all")
run(session, "key #762a83:-0.9 white:0.0 #1b7837:+0.9 pos 0.04,0.09 size 0.31,0.042 fontSize 19")
run(session, '2dlabels create ddg_unit text "Predicted ΔΔG (kcal/mol)" xpos 0.04 ypos 0.145 size 17 bold true color #222222')
run(session, '2dlabels create prot_id text "Ubiquitin (1UBQ, 76 aa)" xpos 0.61 ypos 0.055 size 17 bold true color #444444')

# Crisp, non-overlapping 3D labels on the 5 stabilizing single mutants
label_specs = [
    (24, "E24A (+0.81)", "-4.4,-2.4,1.2"),
    (25, "N25S (+0.52)", "2.8,-2.6,1.2"),
    (38, "P38I (+0.66)", "-1.8,2.2,1.2"),
    (31, "Q31F (+0.58)", "2.4,0.4,1.0"),
    (68, "H68Y (+0.42)", "1.8,0.6,1.0"),
]
for pos, txt, off in label_specs:
    run(session, f'label #2/A:{pos} text "{txt}" height 1.28 bgColor white color #14532d offset {off} onTop true')

pump(0.4)
run(session, f"save {OUT_PNG} width 2200 height 1600 supersample 3")
print("SAVED_FINAL_A:", OUT_PNG.exists(), OUT_PNG.stat().st_size if OUT_PNG.exists() else 0)
run(session, "exit")
