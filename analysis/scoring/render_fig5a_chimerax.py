"""Render Main Figure 5 Panel a assets using the live ChimeraX-ESM-MSR plugin GUI:
  1. fig5a_1ubq_wt_screen.png — zoomed 3D Ubiquitin (1UBQ, 76 aa) post-WT-only screening
     with top 5 stabilizing single mutants (PRGn) and nearby interacting WT residues (4.0 A).
  2. fig5a_gui_panel.png — crisp, unclipped capture of the Visualization GUI tab showing
     the active filters, thresholds, nearby-contact settings, Ranked Results, and styling.

Run with:
    chimerax --script analysis/scoring/render_fig5a_chimerax.py
"""
import time
from pathlib import Path
from chimerax.core.commands import run
from Qt.QtCore import QCoreApplication, Qt

REPO = Path("/home/sareeves/playground/esm-msr-devel/wt-figure5-gui-scaling")
OUT_DIR = REPO / "analysis/results/10_inference_resources"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PDB = Path("/home/sareeves/software/esm-msr/data/structures/single_chain/1UBQ_A_processed.pdb")
CSV = OUT_DIR / "fig5a_1ubq_wt_singles.csv"
OUT_3D = OUT_DIR / "fig5a_1ubq_wt_screen.png"
OUT_GUI = OUT_DIR / "fig5a_gui_panel.png"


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

# Enable GUI "Nearby atoms within" contacting-residue visualization (4.0 A, exclude backbone)
tool.show_nearby_checkbox.setChecked(True)
tool.nearby_distance_spinbox.setValue(4.0)
tool.exclude_nearby_backbone_checkbox.setChecked(True)
tool.nearby_atom_color_edit.setText("purple")
tool.nearby_res_color_edit.setText("grey")
tool.nearby_res_alpha_spinbox.setValue(50)
tool.update_viz_button.click()
pump(0.5)

# ---- 1. High-resolution 3D structure render filling the canvas generously ----
# Match viewport aspect ratio (10:11) to output PNG (2000x2200) so key & 2dlabels map identically
run(session, "windowsize 1000 1100")
run(session, "set bgColor white; lighting soft; graphics silhouettes true width 1.9")
run(session, "color #1/A #e8ecf1 target c")
run(session, "size #2 stickRadius 0.30")

run(session, "view orient")
run(session, "turn y -34; turn x 18; turn z -16")
run(session, "view #1/A:1-72 pad 0.04")
run(session, "zoom 1.24")
run(session, "move x 0.3; move y -1.8")

# Clean colorbar key + subtle specimen tag along bottom margin (labels placed cleanly outside protein in matplotlib)
run(session, "2dlabels delete all")
run(session, "key #762a83:-0.9 white:0.0 #1b7837:+0.9 pos 0.04,0.045 size 0.44,0.033 fontSize 20")
run(session, '2dlabels create ddg_unit text "Predicted ΔΔG (kcal/mol)" xpos 0.04 ypos 0.092 size 18 bold true color #222222')
run(session, '2dlabels create prot_id text "Ubiquitin (1UBQ, 76 aa)" xpos 0.54 ypos 0.036 size 18 bold true color #444444')
pump(0.3)

run(session, f"save {OUT_3D} width 2000 height 2200 supersample 3")
print("SAVED_3D:", OUT_3D.exists(), OUT_3D.stat().st_size if OUT_3D.exists() else 0)

# ---- 2. Compact, crisp, unclipped Visualization GUI screenshot ----
tool.tabs.setCurrentIndex(1)
# Compact vertical spacing & crisp typography so every option reads clearly at Figure 5 print size
tool.results_table.setMinimumHeight(96)
tool.results_table.setMaximumHeight(104)
tool.prediction_output_label.setVisible(False)
tool.tab_viz.layout().setSpacing(4)
tool.tab_viz.layout().setContentsMargins(4, 3, 4, 3)
ui = tool.tool_window.ui_area
ui.setStyleSheet(
    "QGroupBox { margin-top: 8px; padding-top: 4px; font-weight: bold; } "
    "QGroupBox::title { subcontrol-origin: margin; left: 6px; padding: 0 3px; } "
    "QWidget { font-size: 12px; }"
)
tool.tab_viz_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
tool.tab_viz_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
pump(0.2)
tool.tab_viz.adjustSize()
sh = tool.tab_viz.sizeHint()
target_w = max(470, sh.width() + 8)
target_h = sh.height() + 148
ui.setMinimumSize(target_w, target_h)
ui.resize(target_w, target_h)
pump(0.35)
ui.grab().save(str(OUT_GUI))
print("SAVED_GUI:", OUT_GUI.exists(), OUT_GUI.stat().st_size if OUT_GUI.exists() else 0, target_w, target_h)

run(session, "exit")
