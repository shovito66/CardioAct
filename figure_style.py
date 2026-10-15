"""Shared look of the paper figures: colors, matplotlib settings and small drawing helpers.

Every figure script calls `use_style()` once. The figures differ only in font size: the dataset
figures (script 05) use 9 pt text, the benchmark figures (scripts 06 and 07) use 10 pt text because
they are printed smaller.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# colors
SURFACE, INK, INK2, MUTED, GRID = "#ffffff", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLACK, ERRBAR = "#000000", "#55544f"
BLUE, GREEN, ORANGE, PURPLE, GRAY, LIGHT_GRAY = "#2a78d6", "#1baf7a", "#eb6834", "#4a3aa7", "#c9c8c1", "#c3c2b7"
INTENSITY = {"sedentary": "#86b6ef", "light": "#2a78d6", "mvpa": "#104281"}   # light to dark blue
INTENSITY_NAME = {"sedentary": "Sedentary (≤ 1.5 MET)", "light": "Light (1.5–3 MET)",
                  "mvpa": "Moderate–vigorous (≥ 3 MET)"}
BAR = 0.62                                       # bar thickness, as a fraction of the slot

_BASE = {
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
    "axes.labelsize": 9, "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.7, "grid.linestyle": "-",
    "ytick.major.size": 0, "xtick.major.size": 3, "legend.frameon": False, "legend.fontsize": 8.5,
    # black axes, ticks and axis labels
    "axes.edgecolor": BLACK, "axes.labelcolor": BLACK, "xtick.color": BLACK, "ytick.color": BLACK,
    "xtick.labelcolor": BLACK, "ytick.labelcolor": BLACK,
}
_BLACK_TEXT = {"text.color": BLACK, "axes.titlecolor": BLACK}
_LARGE = {"font.size": 10, "axes.labelsize": 10, "axes.titlesize": 11.5, "xtick.labelsize": 9.5,
          "ytick.labelsize": 9.5, "legend.fontsize": 9.5}


def use_style(large: bool = False, black_text: bool = False):
    """Apply the shared style. large: 10 pt fonts; black_text: pure black instead of near-black text."""
    plt.rcParams.update(_BASE)
    if black_text or large:
        plt.rcParams.update(_BLACK_TEXT)
    if large:
        plt.rcParams.update(_LARGE)


def value_grid_only(ax, axis="y"):
    """Keep the gridlines of the value axis only."""
    ax.grid(axis="x" if axis == "y" else "y", visible=False)


def intensity_handles():
    return [Patch(color=INTENSITY[k], label=INTENSITY_NAME[k]) for k in INTENSITY]


def panel_title(ax, panel, title, pad=6):
    ax.set_title(f"{panel}   {title}", pad=pad)


def save(fig, path, dpi=200, pad=0.15):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=pad)
    plt.close(fig)
    print(f"  wrote {path.relative_to(path.parents[2])}")
