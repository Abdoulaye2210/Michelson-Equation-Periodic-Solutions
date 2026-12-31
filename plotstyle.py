"""Look of the figures: Computer Modern letters, closed axes with the ticks inside, strong colours
on a white page, and arrows that end exactly on the curve or the point that they name."""

import numpy as np
import matplotlib, matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Patch, Rectangle

NAVY, BRICK, GRAY, LIGHT = "#1B365D", "#B22222", "#8A8A8A", "#C9C9C9"
BLUE, ORANGE, YELLOW, PURPLE, GREEN = "#0072BD", "#D95319", "#EDB120", "#7E2F8E", "#77AC30"
# the colour map of MATLAB, from 17 of its 64 colours
PARULA = LinearSegmentedColormap.from_list("parula", [
    (0.208, 0.166, 0.529), (0.196, 0.265, 0.728), (0.012, 0.388, 0.882), (0.050, 0.459, 0.864), (0.079, 0.520, 0.831),
    (0.034, 0.597, 0.820), (0.023, 0.654, 0.777), (0.084, 0.693, 0.706), (0.218, 0.725, 0.619), (0.395, 0.746, 0.524),
    (0.571, 0.749, 0.449), (0.718, 0.741, 0.391), (0.851, 0.730, 0.336), (0.974, 0.731, 0.267), (0.988, 0.807, 0.179),
    (0.959, 0.895, 0.113), (0.976, 0.983, 0.054)])

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "font.size": 12, "axes.labelsize": 13, "axes.titlesize": 12.5, "legend.fontsize": 11.5,
    "xtick.labelsize": 11.5, "ytick.labelsize": 11.5, "axes.linewidth": 1.0, "lines.linewidth": 2.2,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.minor.visible": True, "ytick.minor.visible": True, "xtick.major.size": 6, "ytick.major.size": 6,
    "xtick.minor.size": 3, "ytick.minor.size": 3, "xtick.major.width": 0.9, "ytick.major.width": 0.9,
    "xtick.minor.width": 0.7, "ytick.minor.width": 0.7, "xtick.major.pad": 5, "ytick.major.pad": 5,
    "legend.frameon": True, "legend.fancybox": False, "legend.edgecolor": "black", "legend.framealpha": 1.0,
    "savefig.dpi": 300, "savefig.facecolor": "white", "figure.facecolor": "white"})


def axes(fig, left, bottom, width, height, **options):
    """Axes at a place given in inches from the lower left corner of the figure."""
    w, h = fig.get_size_inches()
    return fig.add_axes([left / w, bottom / h, width / w, height / h], **options)


def callout(ax, text, at, curve, near, color="black", gap=1.0, **options):
    """Text at the point `at`, with an arrow to the point of the curve (x, y) that is closest to `near`."""
    p = np.column_stack([np.ravel(c) for c in curve]).astype(float)
    p = p[np.isfinite(p).all(axis=1)]
    d = ax.transData.transform(p) - ax.transData.transform(near)
    arrow = dict(arrowstyle="-|>,head_length=0.62,head_width=0.22", mutation_scale=13, lw=1.0, color=color, shrinkA=0, shrinkB=gap)
    return ax.annotate(text, p[np.hypot(*d.T).argmin()], xytext=at, color=color, ha="center", va="center", fontsize=11.5,
                       linespacing=1.15, zorder=20, bbox=dict(fc="white", ec="none", pad=2.0), arrowprops=arrow, **options)


def magnify(ax, inset, color="#777777", side="right"):
    """Frame on `ax` around the part shown in `inset`, with two lines to the inset on the given side."""
    (x0, x1), (y0, y1) = inset.get_xlim(), inset.get_ylim()
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=color, lw=0.9, zorder=8))
    for y, corner in ((y0, 0), (y1, 1)):
        ax.figure.add_artist(ConnectionPatch((x1 if side == "right" else x0, y), (0 if side == "right" else 1, corner), "data", "axes fraction", axesA=ax, axesB=inset, color=color, lw=0.9))
    inset.tick_params(labelsize=10)


def key(fig, handles, ncols, x, y, **options):
    """Legend in a thin box, outside the axes; x, y is the middle of its upper side, in inches."""
    options = dict(handlelength=2.2, columnspacing=1.6, handletextpad=0.6, borderpad=0.5, labelspacing=0.45) | options
    w, h = fig.get_size_inches()
    box = fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(x / w, y / h), ncols=ncols, borderaxespad=0, **options)
    box.get_frame().set_linewidth(0.7)
    return box


def space(ax, ratio, zoom, view, ticks, labels, pads=(6, 6, 6)):
    """Axes in space in the manner of MATLAB: white sides, gray grid at the main ticks."""
    ax.view_init(*view)
    ax.set_box_aspect(ratio, zoom=zoom)
    ax.minorticks_off()
    for axis, t, text, pad in zip((ax.xaxis, ax.yaxis, ax.zaxis), ticks, labels, pads):
        axis.set_ticks(t)
        axis.set_label_text(text)
        axis.labelpad = pad
        axis.set_pane_color((1, 1, 1, 0))
        axis._axinfo["grid"].update(color="#D0D0D0", linewidth=0.8)
        axis._axinfo["tick"].update(inward_factor=0.25, outward_factor=0.0)
    ax.zaxis.set_rotate_label(False)
    ax.zaxis.label.set_rotation(90)
    ax.tick_params(pad=1)


def lit(color, X, Y, Z, light=(0.55, -0.60, 0.58), dark=0.50):
    """The colour of a surface under a lamp, one colour for each cell of the mesh."""
    step = [np.stack([np.gradient(A, axis=k) / max(np.ptp(A[np.isfinite(A)]), 1e-12) for A in (X, Y, Z)]) for k in (0, 1)]
    n = np.cross(step[0], step[1], axis=0)
    n = n * np.sign(np.where(n[2] == 0, 1, n[2])) / np.maximum(np.sqrt((n**2).sum(0)), 1e-12)
    c = np.clip(np.nan_to_num(np.tensordot(np.array(light) / np.linalg.norm(light), n, 1), nan=0.0), 0, 1)
    return np.clip((dark + (1.10 - dark) * c)[..., None] * np.array(to_rgb(color)), 0, 1)


def color_bar(fig, place, cmap, low, high, name, ticks=None):
    """Colour bar with its name above it; `place` is (left, bottom, width, height) in inches."""
    ax = axes(fig, *place)
    fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(low, high), cmap), cax=ax, ticks=ticks)
    ax.set_title(name, fontsize=12.5, pad=8)
    ax.tick_params(which="both", direction="in")
    return ax


def line(color, label, width=2.2, style="-", **options):
    return Line2D([], [], color=color, lw=width, ls=style, label=label, **options)


DASH = (0, (5, 2.6))
