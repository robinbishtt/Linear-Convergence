"""Shared figure style: validated palette, markers and axis formatting."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap

INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#dedcd6"
SURFACE = "#ffffff"
NOISE_GREY = "#b9b6ae"

METHOD_ORDER = ("RCP", "BP (IST)", "OMP", "MP", "VMD")
METHOD_STYLE: dict[str, tuple[str, str, str]] = {
    "RCP": ("#2a78d6", "o", "-"),
    "BP (IST)": ("#eb6834", "D", "--"),
    "OMP": ("#1baf7a", "s", "-"),
    "MP": ("#eda100", "^", "-"),
    "VMD": ("#e87ba4", "v", "-"),
}

SEQ_CMAP = LinearSegmentedColormap.from_list(
    "seq_blue",
    [SURFACE, "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"],
)
DIV_CMAP = LinearSegmentedColormap.from_list(
    "div_orange_blue",
    [
        "#8f3510",
        "#c9511d",
        "#eb6834",
        "#f4a27a",
        "#fbd9c8",
        SURFACE,
        "#cde2fb",
        "#9ec5f4",
        "#6da7ec",
        "#3987e5",
        "#256abf",
    ],
)


def apply_rc() -> None:
    """Set the global Matplotlib parameters used by all figures."""
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 12,
            "text.color": INK,
            "axes.labelcolor": INK,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": INK2,
            "xtick.color": INK2,
            "ytick.color": INK2,
        }
    )


def style_axes(ax: Axes, grid: bool = False) -> None:
    """Remove the top and right spines, tone the rest, optionally add a hairline grid."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(labelsize=10, colors=INK2, length=4)
    if grid:
        ax.grid(True, color=GRID, lw=0.8, ls="-")
        ax.set_axisbelow(True)
