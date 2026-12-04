# ChimeraX-ESM-MSR Agent Guide

Concise operational notes for agents automating **UCSF ChimeraX** and the **`ChimeraX-ESM-MSR`** plugin (v0.5.0) on this Linux/WSLg workstation to run live screening or render publication figures.

## 1. Bundle Installation & Python Environment

- Linux ChimeraX (`/usr/bin/chimerax`, v1.11.1) does **not** share bundles with Windows ChimeraX. Verify whether `ESM-MSR` is registered with:
  ```bash
  env -u DISPLAY -u WAYLAND_DISPLAY QT_QPA_PLATFORM=offscreen \
    chimerax --nogui --cmd "toolshed list; exit" | grep -i esm
  ```
- Install from a checkout in editable user mode (use `noDeps true` when offline if `pandas` is already in `~/.local/share/ChimeraX/1.11/site-packages`):
  ```bash
  env -u DISPLAY -u WAYLAND_DISPLAY QT_QPA_PLATFORM=offscreen \
    chimerax --nogui --cmd "devel install /path/to/repo/ChimeraX-ESM_MSR user true editable true noDeps true; exit"
  ```
- **Site-packages gotcha**: Running `/usr/lib/ucsf-chimerax/bin/python3.11 -c "import pandas"` directly fails with `ModuleNotFoundError` because ChimeraX only adds `~/.local/share/ChimeraX/<ver>/site-packages` at startup. Always verify imports inside `chimerax --nogui --exit --script <file.py>`.
- **Clean build artifacts before committing**: `devel install` creates `ChimeraX-ESM_MSR/build/` and `ChimeraX-ESM_MSR/dist/`. Remove them (or run `devel clean`) so wheel artifacts are not committed.

## 2. Script Execution Gotchas

- **`--script` requires a real `.py` or `.cxc` file**: Bash process substitution (`--script <(echo ...)`) fails with `UserError: Script "/dev/fd/63" must have suffix .py or .cxc`. Always write a `.py` or `.cxc` script to disk.
- **Avoid `| tail` buffering on long runs**: When running inference through ChimeraX, redirect stdout/stderr to a log file (`> run.log 2>&1`) instead of piping through `| tail`, which buffers until process exit and hides progress.
- **Headless vs. GUI mode**:
  - For pure CLI rendering (`esm_msr load`, `esm_msr visualize`, `esm_msr pairs`, `esm_msr heatmap`), prefer fully headless execution:
    ```bash
    env -u DISPLAY -u WAYLAND_DISPLAY QT_QPA_PLATFORM=offscreen \
      chimerax --offscreen --exit --script render.py
    ```
  - To drive **`ESM_MSR_Tool` GUI widgets** (e.g., live `Run Prediction Script`, `No Mut Cys` / `No Mut Pro` checkboxes, `Load Last Output`, `Update Visualization`), launch `chimerax --script drive_gui.py` with `DISPLAY=:0`, open the panel via `run(session, "esm_msr open")`, locate it via `[t for t in session.tools.list() if t.__class__.__name__ == "ESM_MSR_Tool"][0]`, pump `QCoreApplication.processEvents()` between widget actions, and finish with `run(session, "exit")`.
- **GPU guardrail for live GUI screening**: Check `nvidia-smi` and `ps -ef` before selecting `cuda`. For small proteins ($L \le 100$) under WT-only single-mutant screening (`skip_reverse_checkbox.setChecked(True)`), setting `device_combobox` to `"cpu"` with `float32` finishes in ~1–2 min with zero GPU contention.

## 3. Capturing Publication-Grade 3D Renders & GUI Panels

- **Never use `main_window.grab()` for the 3D scene**: On X11/WSLg Qt6, `session.ui.main_window.grab()` renders the OpenGL graphics pane as flat grey.
  - Use ChimeraX's native FBO capture for 3D figures:
    ```chimerax
    save /path/to/out.png width 2200 height 1600 supersample 3
    ```
  - Use `tool.tool_window.ui_area.grab().save("/path/to/panel.png")` if you need a screenshot of the Qt plugin panel itself.
- **Match viewport aspect ratio to prevent `key` colorbar clipping**: In GUI mode, `key` and `2dlabels` use the live viewport's normalized coordinates. If the window aspect differs from `save ... width W height H`, a `key` placed at `pos 0.05,0.05` can clip off the bottom edge. Always call `windowsize <W/2> <H/2>` matching `save`'s exact aspect ratio and use `ypos >= 0.09` (e.g., `key #762a83:-0.9 white:0.0 #1b7837:+0.9 pos 0.04,0.09 size 0.31,0.042 fontSize 19`).
- **3D `label` vs. `2dlabels` syntax**: `2dlabels create` accepts `bold true`, whereas 3D `label` does **not** (`bold true` raises `UserError: Expected a keyword`). For crisp 3D mutation labels, use:
  ```chimerax
  label #2/A:24 text "E24A (+0.81)" height 1.28 bgColor white color #14532d offset -4.4,-2.4,1.2 onTop true
  ```
- **Cys/Pro filtering**: The CLI `esm_msr load` command does not expose `No Mut Cys` / `No Mut Pro`. To exclude Cys/Pro substitutions cleanly via the plugin, set `tool.exclude_mut_cys_checkbox.setChecked(True)` and `tool.exclude_mut_pro_checkbox.setChecked(True)` in Tab 2 before calling `tool.update_viz_button.click()`.
- **Reference script**: See `analysis/scoring/render_fig5a_chimerax.py` for a complete, reproducible GUI-driven post-screening figure script.
