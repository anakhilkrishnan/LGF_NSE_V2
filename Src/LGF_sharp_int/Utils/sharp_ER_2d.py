"""
2D extension: sharp R (jump corrections per crossing arm) and sharp E
(one-sided quadratic extrapolation along the arm), with unknown single-layer
density sigma at the grid-line crossings.

To isolate E and R, the volume solve here is a box solve with exact Dirichlet
data on the box edge; in the real method it is the free-space LGF convolution.
Nothing in E or R depends on which solver is used.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

CX, CY, R0 = 0.03, -0.02, 0.5          # hole: disk of radius R0 (off-centre)


def psi(x, y):                          # signed distance, > 0 inside the hole
    return R0 - np.hypot(x - CX, y - CY)


# exact exterior solution, source, interior extension, density
def phi_ex(x, y):
    X, Y = x - CX, y - CY
    r2 = X * X + Y * Y
    return 1.0 + X / r2 + (r2 - R0**2) * (1.0 + X)


def f_out(x, y):                        # lap(phi_ex) outside
    return 4.0 + 8.0 * (x - CX)


def sigma_ex(px, py):                   # d(phi+)/dn - d(phi-)/dn on the circle
    c = (px - CX) / R0
    return -2.0 * c / R0**2 + 2.0 * R0 + 2.0 * R0**2 * c


def lagrange_extrap(t):
    return np.array([(t + 1) * (t + 2) / 2, -t * (t + 2), t * (t + 1) / 2])


def surface_fit(P_eval, t_eval, P_src, K):
    """Local quadratic least-squares fits in the tangent coordinate.
    Returns (Q, Ds): value and d/ds at each evaluation point as linear
    combinations of the values at the source points."""
    Q = sp.lil_matrix((len(P_eval), len(P_src)))
    Ds = sp.lil_matrix((len(P_eval), len(P_src)))
    for a in range(len(P_eval)):
        dist = np.linalg.norm(P_src - P_eval[a], axis=1)
        nb = np.argsort(dist)[:K]
        s = (P_src[nb] - P_eval[a]) @ t_eval[a]
        V = np.stack([np.ones_like(s), s, s * s], 1)
        W = np.linalg.pinv(V)
        for k, w0, w1 in zip(nb, W[0], W[1]):
            Q[a, k] = w0
            Ds[a, k] = w1
    return Q.tocsr(), Ds.tocsr()


def build(N, first_order=False):
    h = 2.0 / N
    g1 = np.linspace(-1, 1, N + 1)
    Xg, Yg = np.meshgrid(g1, g1, indexing="ij")
    inside = psi(Xg, Yg) > 0
    nid = lambda i, j: i * (N + 1) + j                      # full-grid index

    # ---- crossings -------------------------------------------------------
    cr = []   # dict per crossing
    for axis in (0, 1):
        for i in range(N + 1 - (axis == 0)):
            for j in range(N + 1 - (axis == 1)):
                i2, j2 = (i + 1, j) if axis == 0 else (i, j + 1)
                if inside[i, j] == inside[i2, j2]:
                    continue
                if axis == 0:
                    y = g1[j]; dx = np.sqrt(R0**2 - (y - CY) ** 2)
                    xs = [CX - dx, CX + dx]
                    mid = 0.5 * (g1[i] + g1[i2])
                    px = min(xs, key=lambda v: abs(v - mid))
                    px = min(max(px, g1[i]), g1[i2]); py = y
                else:
                    x = g1[i]; dy = np.sqrt(R0**2 - (x - CX) ** 2)
                    ys = [CY - dy, CY + dy]
                    mid = 0.5 * (g1[j] + g1[j2])
                    py = min(ys, key=lambda v: abs(v - mid))
                    py = min(max(py, g1[j]), g1[j2]); px = x
                # exterior node e, interior node q, unit step from e toward q
                if inside[i, j]:
                    e, q, step = (i2, j2), (i, j), -1
                else:
                    e, q, step = (i, j), (i2, j2), +1
                n = np.array([px - CX, py - CY]) / R0          # = -grad(psi)
                cr.append(dict(p=np.array([px, py]), axis=axis, e=e, q=q,
                               step=step, n=n, t=np.array([-n[1], n[0]]),
                               kap=1.0 / R0,                  # = -lap(psi)
                               fj=f_out(px, py)))             # [f] = f+ - 0
    Nc = len(cr)
    P = np.array([c["p"] for c in cr])

    # ---- R: sigma-dependent corrections + known [f] corrections ----------
    Rs = sp.lil_matrix(((N + 1) ** 2, Nc))   # coefficient of sigma_c
    Rd = sp.lil_matrix(((N + 1) ** 2, Nc))   # coefficient of (d sigma/ds)_c
    Cf = np.zeros((N + 1) ** 2)
    for a, c in enumerate(cr):
        k = c["axis"]; nk, tk, kap = c["n"][k], c["t"][k], c["kap"]
        for node, nbr, side in ((c["e"], c["q"], +1.0), (c["q"], c["e"], -1.0)):
            xn = np.array([g1[nbr[0]], g1[nbr[1]]])
            d = xn[k] - c["p"][k]
            idx = nid(*node)
            # C_i += -(side/h^2) * ( d*J_k + 0.5*d^2*J_kk )
            # J_k  = sigma*n_k
            # J_kk = n_k^2([f] - kap*sigma) + 2 n_k t_k dsigma/ds + t_k^2 kap*sigma
            Rs[idx, a] += -(side / h**2) * d * nk
            if not first_order:
                Rs[idx, a] += -(side / h**2) * 0.5 * d * d * kap * (tk**2 - nk**2)
                Rd[idx, a] += -(side / h**2) * 0.5 * d * d * 2.0 * nk * tk
                Cf[idx] += -(side / h**2) * 0.5 * d * d * nk**2 * c["fj"]

    # ---- E: one-sided quadratic extrapolation along the arm ---------------
    E = sp.lil_matrix((Nc, (N + 1) ** 2))
    for a, c in enumerate(cr):
        k = c["axis"]; (ie, je) = c["e"]; st = -c["step"]     # away from Gamma
        theta = abs(c["p"][k] - (g1[ie] if k == 0 else g1[je])) / h
        w = lagrange_extrap(theta)
        for m in range(3):
            ii, jj = (ie + st * m, je) if k == 0 else (ie, je + st * m)
            assert not inside[ii, jj]
            E[a, nid(ii, jj)] += w[m]
    E = E.tocsr()
    T = np.array([c["t"] for c in cr])
    return dict(N=N, h=h, g1=g1, Xg=Xg, Yg=Yg, inside=inside, cr=cr, P=P, T=T,
                Rs=Rs.tocsr(), Rd=Rd.tocsr(), Cf=Cf, E=E)


def solve(N, first_order=False, spacing=None, K_FIT=7, return_fields=False):
    """spacing=None: unknowns at the crossings (square system);
    spacing=s: unknowns at markers spaced s*h along Gamma (least squares)."""
    S = build(N, first_order)
    h, g1, Xg, Yg, inside = S["h"], S["g1"], S["Xg"], S["Yg"], S["inside"]
    n_all = (N + 1) ** 2
    interior = np.zeros((N + 1, N + 1), bool); interior[1:-1, 1:-1] = True
    I = np.flatnonzero(interior.ravel()); Bd = np.flatnonzero(~interior.ravel())

    # 5-point Laplacian on the full grid, then split interior/boundary
    T = sp.diags([np.ones(N), -2 * np.ones(N + 1), np.ones(N)], [-1, 0, 1])
    Id = sp.identity(N + 1)
    Lfull = ((sp.kron(T, Id) + sp.kron(Id, T)) / h**2).tocsr()
    LII = Lfull[I][:, I].tocsc(); LIB = Lfull[I][:, Bd]
    lu = spla.splu(LII)

    phi_b = phi_ex(Xg, Yg).ravel()[Bd]                  # box edge: exact data
    ft = np.where(inside, 0.0, f_out(Xg, Yg)).ravel()   # f-tilde (0 in hole)
    Pc, Tc = S["P"], S["T"]
    if spacing is None:
        Pm = Pc
        Q, Ds = surface_fit(Pc, Tc, Pc, K_FIT)
        Q = sp.identity(len(Pc), format="csr")
    else:
        M = int(round(2 * np.pi * R0 / (spacing * h)))
        th = 2 * np.pi * (np.arange(M) + 0.5) / M
        Pm = np.stack([CX + R0 * np.cos(th), CY + R0 * np.sin(th)], 1)
        Q, Ds = surface_fit(Pc, Tc, Pm, K_FIT)
    R = (S["Rs"] @ Q + S["Rd"] @ Ds).tocsr()
    Cf, E = S["Cf"], S["E"]
    RI = R[I]; EI = E[:, I]; EB = E[:, Bd]

    phi0 = lu.solve(ft[I] + Cf[I] - LIB @ phi_b)
    # Schur complement A = E L^{-1} R, built in column batches
    Nc = R.shape[1]; A = np.zeros((E.shape[0], Nc))
    for s in range(0, Nc, 64):
        cols = RI[:, s:s + 64].toarray()
        A[:, s:s + 64] = EI @ lu.solve(cols)
    g = phi_ex(S["P"][:, 0], S["P"][:, 1])
    rhs = g - EI @ phi0 - EB @ phi_b
    sigma = np.linalg.lstsq(A, rhs, rcond=None)[0]

    phiI = lu.solve(ft[I] + Cf[I] + RI @ sigma - LIB @ phi_b)
    phi = np.empty(n_all); phi[I] = phiI; phi[Bd] = phi_b
    ext = (~inside).ravel()
    err_phi = np.max(np.abs(phi[ext] - phi_ex(Xg, Yg).ravel()[ext]))
    sig_true = sigma_ex(Pm[:, 0], Pm[:, 1])
    err_sig = np.max(np.abs(sigma - sig_true))
    resid = np.max(np.abs(A @ sig_true - rhs))   # consistency: exact density
    if return_fields:
        return dict(N=N, h=h, Xg=Xg, Yg=Yg, inside=inside,
                    phi=phi.reshape(N + 1, N + 1), phi_exact=phi_ex(Xg, Yg),
                    crossings=S["cr"], P=S["P"], Pm=Pm, sigma=sigma,
                    sigma_true=sig_true, err_phi=err_phi, err_sig=err_sig,
                    resid=resid, cond=np.linalg.cond(A))
    return err_phi, err_sig, A.shape, np.linalg.cond(A), resid


# ============================================================================
# Plots
# ============================================================================
def make_plots(outdir=".", N_setup=24, N_field=128, Ns=(32, 64, 128, 256),
               spacing=2.0):
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(outdir, exist_ok=True)
    th_fine = np.linspace(0, 2 * np.pi, 400)
    circ = (CX + R0 * np.cos(th_fine), CY + R0 * np.sin(th_fine))

    # ---- 1. setup: nodes, crossings, irregular nodes, markers, stencils -----
    S = build(N_setup)
    g1 = S["g1"]; h = S["h"]
    M = int(round(2 * np.pi * R0 / (spacing * h)))
    thm = 2 * np.pi * (np.arange(M) + 0.5) / M
    fig, ax = plt.subplots(figsize=(10, 7))
    Xg, Yg = S["Xg"], S["Yg"]
    ax.plot(Xg[~S["inside"]], Yg[~S["inside"]], ".", color="0.75", ms=3,
            label="exterior nodes")
    ax.plot(Xg[S["inside"]], Yg[S["inside"]], ".", color="0.45", ms=3,
            label="hole nodes")
    ax.plot(*circ, "k-", lw=1.2, label=r"$\Gamma$ ($\psi=0$)")
    ext = {c["e"] for c in S["cr"]}; intn = {c["q"] for c in S["cr"]}
    ax.plot([g1[i] for i, j in ext], [g1[j] for i, j in ext], "o",
            mfc="tab:blue", mec="tab:blue", ms=5, label="exterior irregular")
    ax.plot([g1[i] for i, j in intn], [g1[j] for i, j in intn], "o",
            mfc="none", mec="tab:red", ms=5, label="interior irregular")
    ax.plot(S["P"][:, 0], S["P"][:, 1], "x", color="tab:green", ms=5,
            label="crossings (R, E act here)")
    ax.plot(CX + R0 * np.cos(thm), CY + R0 * np.sin(thm), "D",
            color="tab:purple", ms=4, label=f"markers ({spacing:g}h): unknowns")
    # one example: crossing arm and its one-sided E stencil
    def _theta(c):
        k_ = c["axis"]; e_ = c["e"]
        return abs(c["p"][k_] - g1[e_[k_]]) / h
    def _ang(c):
        return np.degrees(np.arctan2(c["p"][1] - CY, c["p"][0] - CX))
    cand = [c for c in S["cr"] if c["axis"] == 0 and 15 < _ang(c) < 60]
    c0 = min(cand, key=lambda c: abs(_theta(c) - 0.5))
    k = c0["axis"]; (ie, je) = c0["e"]; st = -c0["step"]
    pts = [(ie + st * m, je) if k == 0 else (ie, je + st * m) for m in range(3)]
    ax.plot([g1[i] for i, j in pts], [g1[j] for i, j in pts], "s", ms=9,
            mfc="none", mec="tab:orange", mew=1.5,
            label="E stencil of one crossing")
    qi, qj = c0["q"]
    ax.plot([g1[ie], g1[qi]], [g1[je], g1[qj]], "-", color="tab:orange", lw=2,
            label="its crossing arm (R acts on both ends)")
    ax.set_xlim(CX + 0.15, CX + R0 + 0.3); ax.set_ylim(CY - 0.1, CY + R0 + 0.25)
    ax.set_aspect("equal"); ax.set_title(f"Setup near the interface, N = {N_setup}")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig1_setup.png"), dpi=150)
    plt.close(fig)

    # ---- 2./3. solution and error fields ---------------------------------
    F = solve(N_field, spacing=spacing, return_fields=True)
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.2))
    pc = axs[0].pcolormesh(F["Xg"], F["Yg"], F["phi"], shading="auto", cmap="viridis")
    axs[0].contour(F["Xg"], F["Yg"], F["phi"], 20, colors="w", linewidths=0.4)
    axs[0].plot(*circ, "r-", lw=1.2)
    axs[0].set_title(r"Computed $\phi$ (inside $\Gamma$: fictitious extension)")
    fig.colorbar(pc, ax=axs[0])
    err = np.abs(F["phi"] - F["phi_exact"])
    mask = F["inside"].copy()
    mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = True   # exact box data
    lerr = np.ma.masked_where(mask, np.log10(np.maximum(err, 1e-16)))
    vmax = lerr.max()
    pc = axs[1].pcolormesh(F["Xg"], F["Yg"], lerr, shading="auto", cmap="magma",
                           vmin=vmax - 4, vmax=vmax)
    axs[1].plot(*circ, "c-", lw=1.2)
    axs[1].set_title(r"$\log_{10}|\phi-\phi_{\rm exact}|$, exterior only")
    fig.colorbar(pc, ax=axs[1])
    for a in axs:
        a.set_aspect("equal"); a.set_xlabel("x"); a.set_ylabel("y")
    fig.suptitle(f"N = {N_field}, markers at {spacing:g}h")
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig2_solution_error.png"), dpi=150)
    plt.close(fig)

    # ---- 4. density along the interface ----------------------------------
    fig, axs = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    thx = np.linspace(-np.pi, np.pi, 400)
    axs[0].plot(thx, sigma_ex(CX + R0 * np.cos(thx), CY + R0 * np.sin(thx)),
                "k-", lw=1.5, label="exact")
    for N in Ns[1:]:
        G = solve(N, spacing=spacing, return_fields=True)
        th = np.arctan2(G["Pm"][:, 1] - CY, G["Pm"][:, 0] - CX)
        o = np.argsort(th)
        axs[0].plot(th[o], G["sigma"][o], ".", ms=4, label=f"N = {N}")
        axs[1].semilogy(th[o], np.abs(G["sigma"] - G["sigma_true"])[o], "-",
                        lw=1, label=f"N = {N}")
    axs[0].set_ylabel(r"$\sigma$"); axs[0].legend(fontsize=8)
    axs[1].set_ylabel(r"$|\sigma-\sigma_{\rm exact}|$")
    axs[1].set_xlabel(r"polar angle on $\Gamma$"); axs[1].legend(fontsize=8)
    axs[0].set_title(f"Surface source strength at the markers ({spacing:g}h)")
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig3_density.png"), dpi=150)
    plt.close(fig)

    # ---- 5. convergence ----------------------------------------------------
    hs = np.array([2.0 / N for N in Ns])
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for fo, ls, lab in ((False, "-", "full sharp R"), (True, "--", r"no $J_{kk}$ terms")):
        res = [solve(N, first_order=fo, spacing=spacing) for N in Ns]
        ax.loglog(hs, [r[0] for r in res], "o" + ls, color="tab:blue",
                  label=r"$\phi$ error, " + lab)
        ax.loglog(hs, [r[4] for r in res], "s" + ls, color="tab:green",
                  label="residual (exact $\\sigma$), " + lab)
        ax.loglog(hs, [r[1] for r in res], "^" + ls, color="tab:red",
                  label=r"$\sigma$ error, " + lab)
    for p, y0 in ((2, 3e-2), (3, 3e-3)):
        ax.loglog(hs, y0 * (hs / hs[0]) ** p, ":", color="0.4")
        ax.text(hs[-1], y0 * (hs[-1] / hs[0]) ** p, f" $h^{p}$", va="center")
    ax.set_xlabel("h"); ax.set_ylabel("max error")
    ax.set_title(f"Convergence, markers at {spacing:g}h")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig4_convergence.png"), dpi=150)
    plt.close(fig)
    print(f"figures written to {os.path.abspath(outdir)}")


def table(title, Ns, **kw):
    res = [solve(N, **kw) for N in Ns]
    ep = [r[0] for r in res]; es = [r[1] for r in res]
    print(f"\n{title}")
    print("  N         " + "".join(f"{N:<10d}" for N in Ns))
    print("  A shape   " + "".join(f"{str(r[2][0])+'x'+str(r[2][1]):<10s}" for r in res))
    print("  cond(A)   " + "".join(f"{r[3]:<10.1e}" for r in res))
    print("  phi err   " + "".join(f"{e:<10.2e}" for e in ep))
    print("    rate    " + " " * 10 + "".join(
        f"{np.log2(ep[k-1]/ep[k]):<10.2f}" for k in range(1, len(Ns))))
    print("  resid     " + "".join(f"{r[4]:<10.1e}" for r in res))
    print("  sig err   " + "".join(f"{e:<10.2e}" for e in es))
    print("    rate    " + " " * 10 + "".join(
        f"{np.log2(es[k-1]/es[k]):<10.2f}" for k in range(1, len(Ns))))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plot", action="store_true", help="write figures")
    ap.add_argument("--no-tables", action="store_true", help="skip the tables")
    ap.add_argument("--outdir", default=".", help="directory for figures")
    args = ap.parse_args()
    if not args.no_tables:
        Ns = [32, 64, 128, 256]
        table("unknowns at the crossings (square system)", Ns, spacing=None)
        table("unknowns at markers spaced 1.0 h", Ns, spacing=1.0)
        table("unknowns at markers spaced 2.0 h, full sharp R", Ns, spacing=2.0)
        table("unknowns at markers spaced 2.0 h, first-order R", Ns, spacing=2.0,
              first_order=True)
    if args.plot:
        make_plots(args.outdir)
