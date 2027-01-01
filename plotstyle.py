"""Look of the figures: letters of the papers, light natural colours on a white page, thin gray axes,
and arrows that end exactly on the curve or the point that they name."""

import matplotlib
import matplotlib.ticker
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Patch, Rectangle

NAVY, BRICK, GRAY, LIGHT = "#5C97CF", "#EC7063", "#9BA3A8", "#D5DADD"
BLUE, ORANGE, YELLOW, PURPLE, GREEN = "#56B4E9", "#F28C6A", "#F2BE5C", "#B79AD6", "#7CC47F"
INK, DARK = "#3A3F44", "#667077"                        # letters; reference lines and marks
# a light colour map, from sky blue over green to sand
PARULA = LinearSegmentedColormap.from_list("light", ["#5AA7DE", "#6DC2D3", "#98D5B0", "#CFE6A5", "#FBE6A2", "#FFF6D6"])
# the same for thin lines, without pale colours
LINEMAP = LinearSegmentedColormap.from_list("lines", ["#5AA7DE", "#63BDCB", "#7CC47F", "#C9CF6C", "#F2BE5C"])

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "font.size": 12, "axes.labelsize": 13, "axes.titlesize": 12.5, "legend.fontsize": 11.5,
    "xtick.labelsize": 11.5, "ytick.labelsize": 11.5, "axes.linewidth": 0.7, "lines.linewidth": 2.0, "lines.solid_capstyle": "round",
    "axes.edgecolor": "#8A9095", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": "#8A9095", "ytick.color": "#8A9095", "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "xtick.direction": "out", "ytick.direction": "out", "xtick.top": False, "ytick.right": False,
    "xtick.minor.visible": False, "ytick.minor.visible": False, "xtick.major.size": 4, "ytick.major.size": 4,
    "xtick.minor.size": 2, "ytick.minor.size": 2, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "xtick.minor.width": 0.6, "ytick.minor.width": 0.6, "xtick.major.pad": 4, "ytick.major.pad": 4,
    "axes.grid": True, "axes.grid.which": "major", "grid.color": "#E9ECEE", "grid.linewidth": 0.7, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.facecolor": "white", "figure.facecolor": "white"})


def axes(fig, left, bottom, width, height, **options):
    """Axes at a place given in inches from the lower left corner of the figure."""
    w, h = fig.get_size_inches()
    return fig.add_axes([left / w, bottom / h, width / w, height / h], **options)


def callout(ax, text, at, curve, near, color=INK, gap=1.0, **options):
    """Text at the point `at`, with an arrow to the point of the curve (x, y) that is closest to `near`."""
    p = np.column_stack([np.ravel(c) for c in curve]).astype(float)
    p = p[np.isfinite(p).all(axis=1)]
    d = ax.transData.transform(p) - ax.transData.transform(near)
    arrow = dict(arrowstyle="-|>,head_length=0.55,head_width=0.2", mutation_scale=12, lw=0.9, color=color, shrinkA=0, shrinkB=gap)
    return ax.annotate(text, p[np.hypot(*d.T).argmin()], xytext=at, color=INK, ha="center", va="center", fontsize=11.5,
                       linespacing=1.15, zorder=20, bbox=dict(fc="white", ec="none", pad=2.0), arrowprops=arrow, **options)


def key(fig, handles, ncols, x, y, **options):
    """Legend outside the axes; x, y is the middle of its upper side, in inches."""
    options = dict(handlelength=2.2, columnspacing=1.6, handletextpad=0.6, borderpad=0.5, labelspacing=0.45) | options
    w, h = fig.get_size_inches()
    return fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(x / w, y / h), ncols=ncols, borderaxespad=0, **options)


def magnify(ax, inset, color="#8A9095", side="right"):
    """Frame on `ax` around the part shown in `inset`, with two lines to the inset on the given side."""
    (x0, x1), (y0, y1) = inset.get_xlim(), inset.get_ylim()
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=color, lw=0.9, zorder=8))
    for y, corner in ((y0, 0), (y1, 1)):
        ax.figure.add_artist(ConnectionPatch((x1 if side == "right" else x0, y), (0 if side == "right" else 1, corner), "data", "axes fraction", axesA=ax, axesB=inset, color=color, lw=0.9))
    inset.tick_params(labelsize=10)


def space(ax, ratio, zoom, view, ticks, labels, pads=(6, 6, 6)):
    """Axes in space: white sides, light grid at the main ticks."""
    ax.view_init(*view)
    ax.set_box_aspect(ratio, zoom=zoom)
    ax.minorticks_off()
    for axis, t, text, pad in zip((ax.xaxis, ax.yaxis, ax.zaxis), ticks, labels, pads):
        axis.set_ticks(t)
        axis.set_label_text(text)
        axis.labelpad = pad
        axis.set_pane_color((1, 1, 1, 0))
        axis.line.set_color("#8A9095")
        axis.line.set_linewidth(0.7)
        axis._axinfo["grid"].update(color="#E4E7E9", linewidth=0.7)
        axis._axinfo["tick"].update(inward_factor=0.0, outward_factor=0.25)
    ax.zaxis.set_rotate_label(False)
    ax.zaxis.label.set_rotation(90)
    ax.tick_params(pad=1)


def lit(color, X, Y, Z, light=(0.55, -0.60, 0.58), dark=0.76):
    """The colour of a surface in soft light, one colour for each cell of the mesh."""
    step = [np.stack([np.gradient(A, axis=k) / max(np.ptp(A[np.isfinite(A)]), 1e-12) for A in (X, Y, Z)]) for k in (0, 1)]
    n = np.cross(step[0], step[1], axis=0)
    n = n * np.sign(np.where(n[2] == 0, 1, n[2])) / np.maximum(np.sqrt((n**2).sum(0)), 1e-12)
    c = np.clip(np.nan_to_num(np.tensordot(np.array(light) / np.linalg.norm(light), n, 1), nan=0.0), 0, 1)
    return np.clip((max(dark, 0.72) + (1.06 - max(dark, 0.72)) * c)[..., None] * np.array(to_rgb(color)), 0, 1)


def color_bar(fig, place, cmap, low, high, name, ticks=None):
    """Colour bar with its name above it; `place` is (left, bottom, width, height) in inches."""
    ax = axes(fig, *place)
    bar = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(low, high), cmap), cax=ax, ticks=ticks)
    bar.outline.set_linewidth(0.6)
    bar.outline.set_edgecolor("#8A9095")
    ax.set_title(name, fontsize=12.5, pad=8)
    ax.grid(False)
    return ax


def line(color, label, width=2.0, style="-", **options):
    return Line2D([], [], color=color, lw=width, ls=style, label=label, **options)


DASH = (0, (5, 2.6))
