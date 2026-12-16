"""Render Main Figure 5 Panel a assets using the live ChimeraX-ESM-MSR plugin GUI:
  1. fig5a_2d1u_wt_screen.png — zoomed 3D AlphaFold structure of E. coli FecA signaling
     domain (2D1U, 72 aa; homology-restricted MegaScale test set) post-WT-only screening
     with PRGn backbone coloring by per-position best additive ddG, top 6 non-Cys/Pro
     stabilizing single mutants (>= +0.75 kcal/mol), and nearby contacting WT residues (3.5 A).
  2. fig5a_gui_panel.png — crisp, unclipped capture of the Visualization GUI tab showing
     the exact active configuration (backbone coloring, filters, thresholds, nearby contacts,
     Ranked Results, and rendering styles).

Run with:
    DISPLAY=:0 chimerax --script analysis/scoring/render_fig5a_chimerax.py
"""
import json
import os
import time
import traceback
from pathlib import Path
import numpy as np
from chimerax.core.commands import run
from Qt.QtCore import QCoreApplication, Qt

REPO = Path(os.environ.get("ESM_MSR_REPO", Path.cwd()))
OUT_DIR = REPO / "analysis/results/10_inference_resources"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ERR_LOG = OUT_DIR / ".render_fig5a_err.txt"

PDB = Path("/home/sareeves/software/esm-msr/data/tsuboyama/AlphaFold_model_PDBs/2D1U.pdb")
CSV = OUT_DIR / "fig5a_2d1u_wt_singles.csv"
OUT_3D = OUT_DIR / "fig5a_2d1u_wt_screen.png"
OUT_GUI = OUT_DIR / "fig5a_gui_panel.png"
OUT_COORDS = OUT_DIR / "fig5a_2d1u_callout_coords.json"


def pump(sec=0.25):
    t0 = time.time()
    while time.time() - t0 < sec:
        QCoreApplication.processEvents()
        time.sleep(0.02)


try:
    run(session, "windowsize 1000 1100")
    run(session, f"open {PDB}")
    run(session, "esm_msr open")
    pump(0.4)

    tools = [t for t in session.tools.list() if t.__class__.__name__ == "ESM_MSR_Tool"]
    assert tools, "ESM_MSR_Tool not found — install ChimeraX-ESM_MSR bundle first."
    tool = tools[0]

    # Load live-screened WT-only CSV via the ESM-MSR GUI
    tool.script_output_csv_path_edit.setText(str(CSV))
    tool.predicted_output_path = str(CSV)
    tool._refresh_load_last_output_button()
    tool.load_last_output_button.click()
    pump(0.4)

    # Configure Tab 2 Visualization settings via GUI widgets
    tool.exclude_mut_cys_checkbox.setChecked(True)
    tool.exclude_mut_pro_checkbox.setChecked(True)
    tool.pos_threshold_spinbox.setValue(0.75)  # Top 6 stabilizing non-C/P positions: S20F, E46W, S25I, D10W, P62Y, H19L
    tool.neg_threshold_spinbox.setValue(-10.0)
    tool.auto_range_checkbox.setChecked(False)
    tool.range_min_spinbox.setValue(-1.2)
    tool.range_max_spinbox.setValue(1.2)
    idx_prgn = tool.palette_combobox.findData("purple_white_green")
    tool.palette_combobox.setCurrentIndex(idx_prgn)
    tool.color_backbone_checkbox.setChecked(True)
    tool.mut_color_edit.setText("")  # blank = color by PRGn score (vivid green for >= +0.75 kcal/mol)

    # Enable GUI "Nearby atoms within" contacting-residue visualization (3.5 A, exclude backbone)
    tool.show_nearby_checkbox.setChecked(True)
    tool.nearby_distance_spinbox.setValue(3.5)
    tool.exclude_nearby_backbone_checkbox.setChecked(True)
    tool.nearby_atom_color_edit.setText("purple")
    tool.nearby_res_color_edit.setText("grey")
    tool.nearby_res_alpha_spinbox.setValue(50)
    tool.update_viz_button.click()
    pump(0.5)

    # ---- 1. High-resolution 3D structure render filling the canvas generously ----
    run(session, "set bgColor white; lighting soft; graphics silhouettes true width 1.9")
    run(session, "size #2 stickRadius 0.28")

    run(session, "view orient")
    run(session, "turn y 9; turn x -11")
    run(session, "view #1/A pad 0.05")
    run(session, "zoom 1.08")
    run(session, "move y -1.1")

    # Clean colorbar key + subtle specimen tag along bottom margin (callout labels added cleanly in matplotlib)
    run(session, "2dlabels delete all")
    run(session, "key #762a83:-1.2 white:0.0 #1b7837:+1.2 pos 0.04,0.045 size 0.44,0.033 fontSize 20")
    run(session, '2dlabels create ddg_unit text "Predicted ΔΔG (kcal/mol)" xpos 0.04 ypos 0.092 size 18 bold true color #222222')
    run(session, '2dlabels create prot_id text "FecA domain (2D1U, 72 aa)" xpos 0.52 ypos 0.036 size 18 bold true color #444444')
    pump(0.3)

    # Record projected normalized image coordinates (0..1 from top-left) of each displayed mutant sidechain
    try:
        cam = session.main_view.camera
        w_px, h_px = session.main_view.window_size
        mut_models = [m for m in session.models.list() if m.id_string == "2"]
        coords_out = {}
        if mut_models:
            mm = mut_models[0]
            target_res = {20: "S20F", 46: "E46W", 25: "S25I", 10: "D10W", 62: "P62Y", 19: "H19L"}
            for r in mm.residues:
                if r.number in target_res:
                    sc = [a.scene_coord for a in r.atoms if a.name not in ("N", "CA", "C", "O", "OXT") and not a.name.startswith("H")]
                    if not sc:
                        sc = [a.scene_coord for a in r.atoms if a.name == "CA"]
                    pt = np.mean(sc, axis=0)
                    v_pt = session.main_view.camera.view_position(0).inverse() * pt if hasattr(cam, "view_position") else cam.position.inverse() * pt
                    coords_out[target_res[r.number]] = [round(float(x), 3) for x in v_pt]
        OUT_COORDS.write_text(json.dumps(coords_out, indent=2))
    except Exception as e_proj:
        ERR_LOG.write_text(f"proj err: {e_proj}\n")

    run(session, f"save {OUT_3D} width 2000 height 2200 supersample 3")
    print("SAVED_3D:", OUT_3D.exists(), OUT_3D.stat().st_size if OUT_3D.exists() else 0, flush=True)

    # ---- 2. Compact, crisp, unclipped Visualization GUI screenshot ----
    tool.tabs.setCurrentIndex(1)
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
    target_w = max(508, sh.width() + 30)
    target_h = sh.height() + 148
    ui.setMinimumSize(target_w, target_h)
    ui.resize(target_w, target_h)
    pump(0.35)
    ui.grab().save(str(OUT_GUI))
    print("SAVED_GUI:", OUT_GUI.exists(), OUT_GUI.stat().st_size if OUT_GUI.exists() else 0, target_w, target_h, flush=True)
except Exception:
    ERR_LOG.write_text(traceback.format_exc())
    traceback.print_exc()
finally:
    run(session, "exit")
