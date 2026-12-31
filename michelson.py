"""Periodic solutions of the Michelson equation  y''' + y' + y^2/2 = lam^2.

The solutions computed here are odd, y(-t) = -y(t), and are written as

    y(t) = b_1 sin(L t) + b_2 sin(2 L t) + ... + b_N sin(N L t).

The unknowns are L and the coefficients b_k. They solve

    (b_1^2 + ... + b_N^2) / 4 - lam^2 = 0,
    (k L - k^3 L^3) b_k + c_k / 2 = 0,   k = 1, ..., N,

where c_k is the coefficient of cos(k L t) in y^2. Newton's method solves this
system, and a branch of solutions is followed by continuation along its arc
length, so that the program can pass the points where the branch turns back.

This is the Python version of the MATLAB files of this repository, which keep
the same unknowns with cosines too.

Run:  python michelson.py
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.io import loadmat


def cosine_coefficients(b):
    """c_k, k = 1..N, in y^2 = c_0 + sum c_k cos(k L t)."""
    n = len(b)
    diff = np.correlate(b, b, "full")[n:]                    # sum of b_i b_j with i - j = k
    add = np.convolve(b, b)[: n - 1]                         # sum of b_i b_j with i + j = k
    return np.append(diff, 0) - np.concatenate([[0], add]) / 2


def residual(u, lam):
    L, b = u[0], u[1:]
    k = np.arange(1, len(b) + 1)
    return np.concatenate([[b @ b / 4 - lam**2], (k * L - k**3 * L**3) * b + cosine_coefficients(b) / 2])


def jacobian(u):
    L, b = u[0], u[1:]
    n = len(b)
    k = np.arange(1, n + 1)
    J = np.zeros((n + 1, n + 1))
    J[0, 1:] = b / 2
    J[1:, 0] = (k - 3 * k**3 * L**2) * b
    J[1:, 1:] = derivative_of_square(b) / 2
    J[1:, 1:] += np.diag(k * L - k**3 * L**3)
    return J


def derivative_of_square(b):
    """Matrix of the derivative of c_k with respect to b_m."""
    n = len(b)
    k = np.arange(1, n + 1)
    K, M = np.meshgrid(k, k, indexing="ij")
    get = lambda i: np.where((i >= 1) & (i <= n), b[np.clip(i, 1, n) - 1], 0.0)
    return get(M - K) + get(K + M) - get(K - M)


def newton(u, lam, steps=30, tol=1e-13):
    for _ in range(steps):
        du = np.linalg.solve(jacobian(u), residual(u, lam))
        u = u - du
        if np.abs(du).max() < tol:
            return u
    raise RuntimeError("Newton's method did not converge")


def branch(u, lam, ds=0.02, steps=400, direction=1):
    """Continuation along the arc length. Returns rows (lam, L, b_1, ..., b_N)."""
    n = len(u)
    w = np.append(u, lam)
    dlam = np.zeros(n)
    dlam[0] = -2 * lam
    G = np.hstack([jacobian(u), dlam[:, None]])
    tangent = np.linalg.svd(G)[2][-1]
    tangent *= direction * np.sign(tangent[-1])
    rows = [w]
    for _ in range(steps):
        p = w + ds * tangent
        z = p.copy()
        for it in range(12):
            dlam[0] = -2 * z[-1]
            G = np.vstack([np.hstack([jacobian(z[:-1]), dlam[:, None]]), tangent])
            R = np.append(residual(z[:-1], z[-1]), tangent @ (z - p))
            dz = np.linalg.solve(G, R)
            z = z - dz
            if np.abs(dz).max() < 1e-12:
                break
        else:
            break
        new = np.linalg.solve(G, np.append(np.zeros(n), 1.0))
        tangent = new / np.linalg.norm(new)
        w = z
        rows.append(w)
        if w[-1] < 0.05 or w[0] < 0.05:
            break
    rows = np.array(rows)
    return np.column_stack([rows[:, -1], rows[:, :-1]])


def start(name, n):
    """Solution stored in S1.mat or S2.mat, in the unknowns of this program."""
    x = loadmat(name)["x"].ravel()
    m = len(x) // 2
    b = -2 * np.concatenate([x[3::2], np.zeros(max(0, n - (m - 1)))])[:n]
    return np.concatenate([[abs(x[0])], b * np.sign(x[0])])


def solution(u, t):
    k = np.arange(1, len(u))
    return np.sin(np.outer(t, k) * u[0]) @ u[1:]


def closing_error(u, lam):
    """Integrate the equation over one period from the computed solution and compare."""
    k, L, b = np.arange(1, len(u)), u[0], u[1:]
    y0 = [0.0, (k * L * b).sum(), 0.0]
    s = solve_ivp(lambda t, y: [y[1], y[2], lam**2 - y[1] - y[0] ** 2 / 2], (0, 2 * np.pi / L), y0,
                  method="DOP853", rtol=1e-12, atol=1e-13)
    return np.abs(s.y[:, -1] - y0).max()


def end_points(rows):
    """Largest value of lam (the branch turns back there) and the smallest one after it."""
    i = rows[:, 0].argmax()
    c = np.polyfit(np.arange(-3, 4), rows[i - 3:i + 4, 0], 2)
    j = i + rows[i:, 0].argmin()
    return c[2] - c[1] ** 2 / (4 * c[0]), i, j


if __name__ == "__main__":
    for name, n in (("S1.mat", 40), ("S2.mat", 60)):
        u = newton(start(name, n), 1.0)
        print(f"{name}: lam = 1, period {2 * np.pi / u[0]:.10f}, last coefficient {abs(u[-1]):.0e}, "
              f"closing error {closing_error(u, 1.0):.0e}")
    u = newton(start("S1.mat", 80), 1.0)
    rows = branch(u, 1.0, ds=0.005, steps=1500)
    fold, i, j = end_points(rows)
    print(f"\nBranch from S1 with growing lam ({len(rows)} points)")
    print(f"  it turns back at lam = {fold:.6f}, period {2 * np.pi / rows[i, 1]:.3f}")
    near = i + np.abs(rows[i:j, 0] - 1).argmin()
    v = newton(rows[near, 1:], 1.0)
    print(f"  it passes lam = 1 again with period {2 * np.pi / v[0]:.10f}: this is S2")
    print(f"  smallest lam after that: {rows[j, 0]:.6f}, period {2 * np.pi / rows[j, 1]:.5f}, "
          f"largest odd coefficient {np.abs(rows[j, 2::2]).max():.1e}")
    first = branch(u, 1.0, ds=0.005, steps=600, direction=-1)
    T = np.interp(-rows[j, 0], -first[:, 0], 2 * np.pi / first[:, 1])
    print(f"  period of the first solution at the same lam: {T:.5f}, twice this: {2 * T:.5f}")
