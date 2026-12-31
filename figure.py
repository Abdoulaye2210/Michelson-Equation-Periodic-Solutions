"""Draws figure.png (the branch of periodic solutions and its orbits) and orbits.png (the orbits in space)."""

from PIL import Image, ImageChops
from plotstyle import *
import michelson as mi


def follow():
    """The branch through S1 and S2, as rows (lambda, L, b_1, ..., b_N), with the stored solutions."""
    u = mi.newton(mi.start("S1.mat", 80), 1.0)
    v = mi.newton(mi.start("S2.mat", 80), 1.0)
    up, down = mi.branch(u, 1.0, 0.005, 1500), mi.branch(u, 1.0, 0.005, 600, -1)
    fold, i, j = mi.end_points(up)
    rows = np.vstack([down[::-1], up[1:j + 1]])
    return u, v, rows, fold, 2 * np.pi / up[i, 1]


def orbit(w, points=700):
    """(y, y', y'') over one period."""
    n = np.arange(1, len(w))
    a = np.outer(np.linspace(0, 2 * np.pi / w[0], points), n) * w[0]
    return np.sin(a) @ w[1:], np.cos(a) @ (n * w[0] * w[1:]), -np.sin(a) @ ((n * w[0]) ** 2 * w[1:])


def along(rows, places):
    """The rows at the given parts of the length of the branch."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(rows, axis=0), axis=1))]
    return [np.abs(s - q * s[-1]).argmin() for q in places]


def draw():
    u, v, rows, fold, fold_period = follow()
    lam, T = rows[:, 0], 2 * np.pi / rows[:, 1]
    fig = plt.figure(figsize=(7.0, 10.5))
    a, b = axes(fig, 0.75, 6.2, 6.05, 3.95), axes(fig, 0.75, 1.0, 6.05, 3.85)
    a.plot(lam, T, color=BLUE, lw=2.6, zorder=3)
    first = slice(0, np.argmax(lam))
    a.plot(lam[first], 2 * T[first], color=GRAY, lw=1.6, ls=DASH, zorder=2)
    a.plot([1], [2 * np.pi / u[0]], "o", color=BRICK, ms=8, zorder=5)
    a.plot([1], [2 * np.pi / v[0]], "s", color=GREEN, mec="#4B7A12", ms=8, zorder=5)
    a.plot([fold], [fold_period], "D", color="black", ms=6, zorder=5)
    a.plot([lam[-1]], [T[-1]], "^", color="black", ms=8, zorder=5)
    a.set(xlim=(0, 1.4), ylim=(5.8, 14.2), xlabel=r"parameter $\lambda$", ylabel="period $T$")
    a.set_title("(a) the branch of odd periodic solutions", loc="left")
    callout(a, f"S1, $T={2 * np.pi / u[0]:.4f}$", (1.13, 6.15), ([1], [2 * np.pi / u[0]]), (1, 6.6), BRICK, 5)
    callout(a, f"S2, $T={2 * np.pi / v[0]:.4f}$", (0.72, 8.7), ([1], [2 * np.pi / v[0]]), (1, 9.3), "#4B7A12", 5)
    callout(a, f"turns back at\n$\\lambda={fold:.4f}$", (1.27, 9.7), ([fold], [fold_period]), (fold, fold_period), "black", 4.5)
    callout(a, f"end, $\\lambda={lam[-1]:.4f}$:\ntwo turns of the first solution", (0.36, 10.7), ([lam[-1]], [T[-1]]), (lam[-1], T[-1]), "black", 5)
    callout(a, "twice the first period", (0.80, 13.75), (lam[first], 2 * T[first]), (0.66, 13.1), "#5E5E5E", 0.8)
    key(fig, [line(BLUE, "branch", 2.6), line(GRAY, "twice the period of the first part", 1.6, DASH)], 2, 3.77, 5.55)

    for k in along(rows, np.linspace(0.03, 1, 26)):
        b.plot(*orbit(rows[k, 1:])[:2], color="#BFC5CA", lw=1.0, zorder=1)
    b.plot(*[c[:350] for c in orbit(rows[-1, 1:])[:2]], color="black", lw=1.8, ls=DASH, zorder=3)
    b.plot(*orbit(v)[:2], color="#5C9417", lw=2.6, zorder=4)
    b.plot(*orbit(u)[:2], color=BRICK, lw=2.6, zorder=5)
    b.set(xlabel="$y$", ylabel=r"$y^{\prime}$", xlim=(-2.75, 2.75), ylim=(-3.5, 2.1))
    b.set_title("(b) orbits along the branch", loc="left")
    key(fig, [line(BRICK, "S1", 2.6), line("#5C9417", "S2", 2.6), line("black", "end of the branch", 1.8, DASH), line("#BFC5CA", "other orbits", 1.2)], 4, 3.77, 0.42)
    return fig


def draw_space():
    """The periodic orbits of the branch in the space (y, y', y''), coloured by their period."""
    u, v, rows, _, _ = follow()
    T = 2 * np.pi / rows[:, 1]
    norm = plt.Normalize(6, 13)
    fig = plt.figure(figsize=(7.0, 5.6))
    ax = fig.add_axes([-0.05, 0.0, 0.93, 1.0], projection="3d")
    for k in along(rows, np.linspace(0.01, 1, 70)):
        ax.plot(*orbit(rows[k, 1:]), color=PARULA(norm(T[k])), lw=1.4)
    space(ax, (1.1, 1.1, 0.85), 0.92, (24, -58), ([-2, -1, 0, 1, 2], [-3, -2, -1, 0, 1], [-2, -1, 0, 1, 2]), ("$y$", r"$y^{\prime}$", r"$y^{\prime\prime}$"), (5, 5, 3))
    color_bar(fig, (6.1, 1.35, 0.2, 2.9), PARULA, 6, 13, "period $T$", [6, 7, 8, 9, 10, 11, 12, 13])
    return fig


def save_without_margins(fig, name, margin=36):
    """Save the figure and cut the white border that a picture in space leaves around it."""
    fig.savefig(name)
    picture = Image.open(name).convert("RGB")
    x0, y0, x1, y1 = ImageChops.invert(picture).getbbox()
    picture.crop((max(x0 - margin, 0), max(y0 - margin, 0), min(x1 + margin, picture.width), min(y1 + margin, picture.height))).save(name)


if __name__ == "__main__":
    draw().savefig("figure.png")
    save_without_margins(draw_space(), "orbits.png")
