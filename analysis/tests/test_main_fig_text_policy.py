"""Unit tests for the adjustable display-dependent main-figure minimum apparent text size policy."""
from __future__ import annotations

import os
from unittest import mock

import matplotlib.pyplot as plt

from msr_analysis import style


def _make_sample_fig(figsize: tuple[float, float]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot([0, 1, 2], [0, 1, 4])
    ax.set_xlabel('x axis', fontsize=9.0)
    ax.set_ylabel('y axis', fontsize=9.5)
    ax.set_title('panel title', fontsize=10.5)
    ax.tick_params(labelsize=8.0)
    ax.text(0.5, 0.5, 'small note', fontsize=6.5, transform=ax.transAxes)
    fig.text(0.01, 0.99, 'a', fontsize=15.0, fontweight='bold', ha='left', va='top')
    return fig


def test_apparent_text_floor_scales_with_display_width() -> None:
    """Same canvas figure displayed narrower (e.g. 89 mm vs 180 mm) requires proportionally larger canvas fonts."""
    fig_wide = _make_sample_fig((16.0, 10.0))
    fig_narrow = _make_sample_fig((16.0, 10.0))
    try:
        pol_2col = style.MainFigTextPolicy(min_apparent_pt=5.0, display_width_mm=180.0, display_height_mm=247.0)
        pol_1col = style.MainFigTextPolicy(min_apparent_pt=5.0, display_width_mm=89.0, display_height_mm=247.0)
        info_2 = style.enforce_min_apparent_text_size(fig_wide, policy=pol_2col, fig_name='test_2col')
        info_1 = style.enforce_min_apparent_text_size(fig_narrow, policy=pol_1col, fig_name='test_1col')
        assert info_2['min_apparent_pt_after'] >= 4.98
        assert info_1['min_apparent_pt_after'] >= 4.98
        assert info_1['min_canvas_pt_after'] > 1.8 * info_2['min_canvas_pt_after']
    finally:
        plt.close(fig_wide)
        plt.close(fig_narrow)


def test_apparent_text_floor_preserves_hierarchy_and_ticks() -> None:
    """Lifting to 5.0 apparent pt preserves strict ordering: note < ticks < xlabel < title < panel letter."""
    fig = _make_sample_fig((20.0, 12.0))
    try:
        pol = style.MainFigTextPolicy(min_apparent_pt=5.0, display_width_mm=180.0, display_height_mm=247.0)
        info = style.enforce_min_apparent_text_size(fig, policy=pol, fig_name='test_hier')
        assert info['min_apparent_pt_after'] >= 4.98
        ax = fig.axes[0]
        fs_note = ax.texts[0].get_fontsize()
        fs_tick = ax.get_xticklabels()[0].get_fontsize()
        fs_xlab = ax.xaxis.label.get_fontsize()
        fs_title = ax.title.get_fontsize()
        fs_panel = fig.texts[0].get_fontsize()
        assert fs_note < fs_tick < fs_xlab < fs_title < fs_panel
        # Subsequent draw must not revert tick label sizes
        fig.canvas.draw()
        assert ax.get_xticklabels()[0].get_fontsize() >= fs_note - 1e-3
    finally:
        plt.close(fig)


def test_env_var_policy_resolution() -> None:
    """MSR_MAIN_* environment variables override preset, dimensions, and minimum apparent pt cleanly."""
    with mock.patch.dict(
        os.environ,
        {
            'MSR_MAIN_DISPLAY_PRESET': 'slide_16x9',
            'MSR_MAIN_MIN_APPARENT_PT': '6.5',
            'MSR_MAIN_HIERARCHY_SLOPE': '0.5',
        },
        clear=False,
    ):
        pol = style.resolve_main_fig_text_policy('figure1')
        assert pol.display_width_mm == 317.5
        assert pol.display_height_mm == 172.7
        assert pol.min_apparent_pt == 6.5
        assert pol.hierarchy_slope == 0.5
