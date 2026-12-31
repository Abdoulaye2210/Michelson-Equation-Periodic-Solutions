"""Draws figure.png (the branch of periodic solutions and some orbits) and orbits.png (the orbits in space)."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageChops

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10, "legend.fontsize": 9,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "legend.frameon": False, "savefig.dpi": 300, "savefig.facecolor": "white"})
GRAY, NAVY, BRICK = "#9b9b9b", "#1f3a5f", "#a63d2f"
from matplotlib.colors import LinearSegmentedColormap, Normalize

import michelson as mi


def draw():
    u = mi.newton(mi.start("S1.mat", 80), 1.0)
    up, down = mi.branch(u, 1.0, 0.005, 1500), mi.branch(u, 1.0, 0.005, 600, -1)
    fold, i, j = mi.end_points(up)
    rows = np.vstack([down[::-1], up[1:j + 1]])
    lam, T = rows[:, 0], 2 * np.pi / rows[:, 1]
    v = mi.newton(mi.start("S2.mat", 80), 1.0)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.4), layout="constrained", width_ratios=[1, 1.12])
    a.plot(lam, T, color=NAVY, lw=1.8, label="branch")
    a.plot([1, 1], [2 * np.pi / u[0], 2 * np.pi / v[0]], "o", color=BRICK, ms=5.5, label="stored solutions S1, S2")
    a.annotate("S1", (1, 2 * np.pi / u[0]), xytext=(0, -13), textcoords="offset points", ha="center")
    a.annotate("S2", (1, 2 * np.pi / v[0]), xytext=(7, 5), textcoords="offset points")
    a.set(xlabel=r"parameter $\lambda$", ylabel="period", xlim=(0, 1.35), ylim=(5.7, 13.2))
    a.set_title("One branch of odd periodic solutions", loc="left")
    ramp = LinearSegmentedColormap.from_list("ramp", ["#b9cbe0", "#6d8fb8", NAVY, "#5a2a3c", BRICK])
    norm = Normalize(T.min(), T.max())
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(rows, axis=0), axis=1))]
    for q in np.linspace(0.03, 1, 24) * s[-1]:
        k = np.abs(s - q).argmin()
        w = rows[k, 1:]
        t = np.linspace(0, 2 * np.pi / w[0], 700)
        n = np.arange(1, len(w))
        dy = np.cos(np.outer(t, n) * w[0]) @ (n * w[0] * w[1:])
        b.plot(mi.solution(w, t), dy, color=ramp(norm(T[k])), lw=1.1)
    b.set(xlabel="$y$", ylabel="$y'$")
    b.margins(0.05)
    b.set_title("Orbits along the branch", loc="left")
    fig.colorbar(plt.cm.ScalarMappable(norm, ramp), ax=b, pad=0.02, label="period").outline.set_linewidth(0.6)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncols=2, handlelength=1.6, columnspacing=1.1)
    return fig



def draw_space():
    """The periodic orbits of the branch in the space (y, y', y'')."""
    u = mi.newton(mi.start("S1.mat", 80), 1.0)
    up, down = mi.branch(u, 1.0, 0.005, 1500), mi.branch(u, 1.0, 0.005, 600, -1)
    _, _, j = mi.end_points(up)
    rows = np.vstack([down[::-1], up[1:j + 1]])
    T = 2 * np.pi / rows[:, 1]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(rows, axis=0), axis=1))]
    ramp = LinearSegmentedColormap.from_list("ramp", ["#a9bfd8", "#5f86b5", NAVY, "#5a2a3c", BRICK, "#d08a5a"])
    norm = Normalize(T.min(), T.max())
    fig = plt.figure(figsize=(5.6, 4.3))
    ax = fig.add_axes([0.0, 0.02, 0.86, 0.98], projection="3d")
    for q in np.linspace(0.02, 1, 60) * s[-1]:
        k = np.abs(s - q).argmin()
        w = rows[k, 1:]
        n = np.arange(1, len(w))
        a = np.outer(np.linspace(0, 2 * np.pi / w[0], 600), n) * w[0]
        ax.plot(np.sin(a) @ w[1:], np.cos(a) @ (n * w[0] * w[1:]), -np.sin(a) @ ((n * w[0]) ** 2 * w[1:]), color=ramp(norm(T[k])), lw=1.0)
    ax.view_init(24, -58)
    ax.set_box_aspect((1.1, 1.1, 0.85), zoom=0.95)
    ax.set(xlabel="$y$", ylabel="$y'$", zlabel="$y''$", xticks=[-2, -1, 0, 1, 2], yticks=[-3, -2, -1, 0, 1], zticks=[-2, -1, 0, 1, 2])
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 0))
        axis._axinfo["grid"].update(color="#dedede", linewidth=0.5)
    bar = fig.colorbar(plt.cm.ScalarMappable(norm, ramp), cax=fig.add_axes([0.88, 0.22, 0.022, 0.56]), label="period")
    bar.outline.set_linewidth(0.6)
    return fig


def save_without_margins(fig, name, margin=36):
    """Save the figure and cut the white border that a picture in space leaves around it."""
    fig.savefig(name)
    picture = Image.open(name).convert("RGB")
    x0, y0, x1, y1 = ImageChops.invert(picture).getbbox()
    picture.crop((max(x0 - margin, 0), max(y0 - margin, 0), min(x1 + margin, picture.width), min(y1 + margin, picture.height))).save(name)


if __name__ == "__main__":
    draw().savefig("figure.png", bbox_inches="tight")
    save_without_margins(draw_space(), "orbits.png")
