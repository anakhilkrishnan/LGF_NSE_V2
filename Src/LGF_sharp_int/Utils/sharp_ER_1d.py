"""
1D worked example: sharp regularization R (jump corrections) and sharp
interpolation E (one-sided extrapolation), with the free-space lattice
Green's function G_h(n) = h|n|/2 of the 3-point Laplacian.

Hole: (a, b). Exterior: x < a and x > b. Single-layer extension:
phi continuous, phi' jumps by sigma_a at a and sigma_b at b, f = 0 in the hole.
1D (like 2D) needs a far-field constant c and a total-charge constraint.
"""
import numpy as np
from numpy.polynomial import Polynomial as P

A, B = 0.31234, 0.70157                 # hole (a, b), not grid aligned
SIG_A, SIG_B, C0 = 0.7, -1.3, 0.4       # manufactured densities and constant

# source outside the hole: polynomial on its support [-0.5, 1.5]
_y = P([0.0, 1.0])
F_POLY = (1 + _y) * (1 - (_y - 0.5) ** 2) ** 4
PIECES = [(-0.5, A), (B, 1.5)]          # f-tilde is F_POLY on these, 0 elsewhere


def f_out(x):
    x = np.asarray(x, float)
    return np.where(np.abs(x - 0.5) < 1.0, F_POLY(x), 0.0)


def ftilde(x):
    x = np.asarray(x, float)
    return np.where((x > A) & (x < B), 0.0, f_out(x))


def conv_abs_exact(x):
    """(1/2) int |x-y| f~(y) dy, exactly (f~ is piecewise polynomial)."""
    x = np.asarray(x, float)
    out = np.zeros_like(x)
    for l, u in PIECES:
        P0 = F_POLY.integ()
        P1 = (_y * F_POLY).integ()
        m = np.clip(x, l, u)
        left = x * (P0(m) - P0(l)) - (P1(m) - P1(l))        # y < x
        right = (P1(u) - P1(m)) - x * (P0(u) - P0(m))       # y > x
        out += 0.5 * (left + right)
    return out


def phi_exact(x):
    x = np.asarray(x, float)
    return (conv_abs_exact(x) + 0.5 * SIG_A * np.abs(x - A)
            + 0.5 * SIG_B * np.abs(x - B) + C0)


Q_TOTAL = sum(F_POLY.integ()(u) - F_POLY.integ()(l) for l, u in PIECES) + SIG_A + SIG_B
G_A, G_B = phi_exact(A), phi_exact(B)
FJ_A = 0.0 - f_out(A)      # [f] left-to-right at a  (exterior -> hole)
FJ_B = f_out(B) - 0.0      # [f] left-to-right at b  (hole -> exterior)


def lagrange_extrap(theta):
    """Quadratic extrapolation weights for nodes at 0, -h, -2h to the point theta*h."""
    t = theta
    return np.array([(t + 1) * (t + 2) / 2, -t * (t + 2), t * (t + 1) / 2])


def solve_1d(N, variant):
    """
    variant: 'diffuse'   R = hat spreading, E = linear interpolation (both sides)
             'sharp-nof' R = hat spreading, no [f] term, E = one-sided quadratic
             'sharp'     R = hat spreading + [f] term,  E = one-sided quadratic
    """
    h = 1.0 / N
    i = np.arange(int(np.floor(-1.0 / h)), int(np.ceil(2.0 / h)) + 1)
    x = i * h
    n = len(x)
    ft = ftilde(x)

    def crossing(alpha):
        j = int(np.floor((alpha - x[0]) / h))     # x_j < alpha < x_{j+1}
        return j, x[j + 1] - alpha, alpha - x[j]  # j, d, d'

    ja, da, dpa = crossing(A)
    jb, db, dpb = crossing(B)

    # R: sigma part = 2-point hat weights (d, d')/h^2 on the two irregular nodes
    colA = np.zeros(n); colA[ja] = da / h**2; colA[ja + 1] = dpa / h**2
    colB = np.zeros(n); colB[jb] = db / h**2; colB[jb + 1] = dpb / h**2
    # known part from the second-derivative jump [phi''] = [f]
    Cf = np.zeros(n)
    if variant == "sharp":
        Cf[ja] += 0.5 * da**2 * FJ_A / h**2; Cf[ja + 1] -= 0.5 * dpa**2 * FJ_A / h**2
        Cf[jb] += 0.5 * db**2 * FJ_B / h**2; Cf[jb + 1] -= 0.5 * dpb**2 * FJ_B / h**2

    # free-space lattice convolution with G_h(n) = h|n|/2
    K = 0.5 * np.abs(x[:, None] - x[None, :]) * h
    phi0, phiA, phiB = K @ (ft + Cf), K @ colA, K @ colB

    # E: rows that act on the nodal vector
    def E_row(alpha, j, d, dp, exterior_left):
        r = np.zeros(n)
        if variant == "diffuse":            # symmetric linear interpolation
            r[j] = d / h; r[j + 1] = dp / h
        elif exterior_left:                 # exterior nodes j, j-1, j-2
            r[[j, j - 1, j - 2]] = lagrange_extrap(dp / h)
        else:                               # exterior nodes j+1, j+2, j+3
            r[[j + 1, j + 2, j + 3]] = lagrange_extrap(d / h)
        return r

    EA = E_row(A, ja, da, dpa, exterior_left=True)
    EB = E_row(B, jb, db, dpb, exterior_left=False)

    # unknowns (sigma_a, sigma_b, c): two boundary conditions + total charge
    M = np.array([[EA @ phiA, EA @ phiB, 1.0],
                  [EB @ phiA, EB @ phiB, 1.0],
                  [1.0, 1.0, 0.0]])
    rhs = np.array([G_A - EA @ phi0,
                    G_B - EB @ phi0,
                    Q_TOTAL - h * np.sum(ft + Cf)])
    sa, sb, c = np.linalg.solve(M, rhs)
    phi = phi0 + sa * phiA + sb * phiB + c

    ext = (x < A) | (x > B)
    err_phi = np.max(np.abs(phi[ext] - phi_exact(x[ext])))
    err_sig = max(abs(sa - SIG_A), abs(sb - SIG_B))
    return err_phi, err_sig


if __name__ == "__main__":
    Ns = [32, 64, 128, 256, 512, 1024]
    for var in ("diffuse", "sharp-nof", "sharp"):
        res = [solve_1d(N, var) for N in Ns]
        ep = [r[0] for r in res]; es = [r[1] for r in res]
        rp = [np.log2(ep[k - 1] / ep[k]) for k in range(1, len(Ns))]
        rs = [np.log2(es[k - 1] / es[k]) for k in range(1, len(Ns))]
        print(f"\n{var}")
        print("  N        " + "".join(f"{N:<10d}" for N in Ns))
        print("  phi err  " + "".join(f"{e:<10.2e}" for e in ep))
        print("    rate   " + " " * 10 + "".join(f"{r:<10.2f}" for r in rp))
        print("  sig err  " + "".join(f"{e:<10.2e}" for e in es))
        print("    rate   " + " " * 10 + "".join(f"{r:<10.2f}" for r in rs))
