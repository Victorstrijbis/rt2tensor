#%%

"""
Interactive visualizer for serialized DICOM data.

Usage:
    rt2tensor-inspect <serialized_dir> <patient>
"""

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.widgets import Slider
from matplotlib.lines import Line2D
import numpy as np
from pathlib import Path

from rt2tensor.dicoms import CTVolume, StructureSet, DoseVolume

# tab10 includes a near-gray swatch that's easy to lose against a grayscale CT
# background — drop any entry where R≈G≈B rather than hardcoding an index.
# _COLORS = tuple(c for c in plt.cm.tab10.colors if max(c) - min(c) > 0.08)
# tab10, with its near-gray swatch dropped (blends into the CT background) and
# the brown/violet swatches replaced — both were desaturated enough to wash
# out against grayscale CT and parts of the dose colorwash.
_COLORS = (
    (0.122, 0.467, 0.706),   # blue
    (1.000, 0.498, 0.055),   # orange
    (0.173, 0.627, 0.173),   # green
    (0.839, 0.153, 0.157),   # red
    (0.890, 0.467, 0.761),   # pink
    (0.737, 0.741, 0.133),   # olive
    (0.090, 0.745, 0.812),   # cyan
    (0.447, 0.035, 0.718),   # purple    — replaces gold (#7209B7), was too close to olive/yellow
    (0.831, 0.000, 1.000),   # magenta   — replaces dark pink (#D400FF), was too close to red
)

cmap_colors = plt.cm.rainbow(np.arange(256))
cmap_colors[:int(0.01 * 256), -1] = 0   # transparent below 1%
transparent_viridis = mcolors.LinearSegmentedColormap.from_list("transparent_viridis", cmap_colors)

DOSE_THRESHOLD = 0.01
dose_cmap = plt.get_cmap("turbo").copy()
dose_cmap.set_under((0, 0, 0, 0))


def visualize(
    ct:              CTVolume,
    structs:         StructureSet | None = None,
    dose:            DoseVolume   | None = None,
    structure_names: list[str]    | None = None,
    slice_idx:       int = 0,
    crop:            tuple[int, int] = (0, 0),
    struct_alpha:    float = 0.9,
    dose_alpha:      float = 0.5,
    dose_max:        float | None = None,
    figsize:         tuple[int, int] = (10, 10),
    ct_window:       tuple[int, int] = (-200, 300),
    save_path:       str | Path | None = None,   # NEW — export a static image instead of opening the interactive window
    save_dpi:        int = 300,                   # NEW — 300 is standard publication quality
) -> None:
    
    """
    Shows a structures-only panel, plus a second structures+dose panel
    whenever `dose` is provided — both driven by one shared slice slider.
    There's no separate toggle for this: passing a DoseVolume is what
    turns the second panel on.
    """

    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    cmap = dose_cmap
    show_dose = dose is not None
    _NEVER_VISUALIZE = {"NormalTissue"}

    a, b = crop
    H, W, Z = ct.volume.shape
    if a * 2 >= H:
        raise ValueError(f"crop[0]={a} is too large for image height {H} — must be < {H // 3}")
    if b * 2 >= W:
        raise ValueError(f"crop[1]={b} is too large for image width {W} — must be < {W // 3}")
    row_sl = slice(a or None, -a or None)
    col_sl = slice(b or None, -b or None)
    img_h, img_w = H - 2 * a, W - 2 * b

    names = []
    if structs is not None:
        names = structure_names or structs.resolved
        names = [n for n in names if n in structs.masks and n not in _NEVER_VISUALIZE]

    if show_dose:
        _dose_max = dose_max if dose_max is not None else float(dose.volume.max())
        dose_norm = Normalize(vmin=0, vmax=_dose_max)
        dose_sm   = ScalarMappable(cmap=cmap, norm=dose_norm)
        dose_sm.set_array([])

    # --- Crop-aware layout ----
    n_panels     = 2 if show_dose else 1
    top, bottom  = 0.95, 0.08
    plot_h_in    = figsize[1] * (top - bottom)
    panel_w_in   = plot_h_in * (img_w / img_h)
    gap_in       = 0.08
    left_margin  = 0.15
    right_margin = 0.55
    cbar_gap_in  = 0.15
    cbar_w_in    = 0.3

    fig_w_in = (
        left_margin
        + n_panels * panel_w_in
        + (n_panels - 1) * gap_in
        + (cbar_gap_in + cbar_w_in if show_dose else 0.0)
        + right_margin
    )

    fig = plt.figure(figsize=(fig_w_in, figsize[1]), dpi=120)
    axes = []
    for i in range(n_panels):
        x0 = (left_margin + i * (panel_w_in + gap_in)) / fig_w_in
        axes.append(fig.add_axes([x0, bottom, panel_w_in / fig_w_in, top - bottom]))

    if show_dose:
        x0_cbar = (left_margin + n_panels * panel_w_in + (n_panels - 1) * gap_in + cbar_gap_in) / fig_w_in
        ax_cb   = fig.add_axes([x0_cbar, bottom, cbar_w_in / fig_w_in, top - bottom])
        cbar    = fig.colorbar(dose_sm, cax=ax_cb)
        cbar.set_label('Dose (Gy)', fontsize=11)
    # ---------------------------------------------------------------------

    def _draw_panel(ax, idx: int, with_dose: bool, title: str) -> None:
        ax.clear()
        ax.imshow(
            ct.volume[row_sl, col_sl, idx],
            cmap='gray',
            vmin=ct_window[0],
            vmax=ct_window[1],
        )

        if with_dose:
            dose_sl = dose.volume[row_sl, col_sl, idx]
            ax.imshow(
                np.ma.masked_where(dose_sl == 0, dose_sl),
                cmap=cmap,
                alpha=dose_alpha,
                vmin=0,
                vmax=_dose_max,
            )

        legend_handles = []
        for i, name in enumerate(names):
            color = _COLORS[i % len(_COLORS)]
            mask  = structs.masks[name][row_sl, col_sl, idx]
            lw = 2.2
            if mask.any():
                ax.contour(
                    mask,
                    levels=[0.5],
                    colors=[color],
                    linewidths=lw,
                    linestyles='dashed',
                    alpha=struct_alpha,
                )
            legend_handles.append(
                Line2D([0], [0], color=color, linestyle='--', linewidth=lw, label=name)
            )

        if legend_handles:
            ax.legend(handles=legend_handles, loc='lower right', fontsize=16, framealpha=0.6)

        ax.set_title(title, fontsize=10)
        ax.axis('off')

    def draw(idx: int) -> None:
        z = ct.meta["slice_locations"][idx]
        base_title = f"Slice {idx} / {ct.volume.shape[2] - 1}   z = {z:.1f} mm"

        if show_dose:
            _draw_panel(axes[0], idx, with_dose=False, title=f"Structures — {base_title}")
            _draw_panel(axes[1], idx, with_dose=True,  title=f"+ Dose — {base_title}")
        else:
            _draw_panel(axes[0], idx, with_dose=False, title=base_title)

        fig.canvas.draw_idle()

    ax_slider     = fig.add_axes([0.1, 0.01, 0.8, 0.03])
    slider        = Slider(ax_slider, 'Slice', 0, ct.volume.shape[2] - 1, valinit=slice_idx, valstep=1)
    slider.on_changed(lambda val: draw(int(val)))
    fig._slider    = slider
    fig._ax_slider = ax_slider

    draw(slice_idx)

    if save_path is not None:
        ax_slider.set_visible(False)   # a static figure doesn't need the slider control
        fig.savefig(save_path, dpi=save_dpi, bbox_inches='tight', facecolor='white')
        print(f"Saved figure to {save_path}")
    else:
        plt.show()

#%%
