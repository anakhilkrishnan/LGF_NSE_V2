# The vorticity the body projection writes, and a correction without it

Written by Claude, 18 December 2026, branch `feat/nse-body-projection`.

This note covers three things. It records why the h = 0.005, Re 500 flow past the cylinder blew up. It describes the change made to test the cause: `interface.gradient_correction = cell`, together with a check input, `body_refresh_check`. And it gives the tests and their results. Appendix A derives the projection, the correction and its curl with forward Euler. The default is unchanged (`face`), so existing runs behave as before.

## 1. Summary

- **Where the vorticity comes from.** The no-penetration projection subtracts a corrected gradient, `G dhat` plus a jump correction on every face whose arm crosses a body surface. That correction is not the gradient of any cell field, so it has a curl. Every projection therefore writes a grid-scale sawtooth of vorticity on the nodes beside the surface. Its size is σ/h, and its total Σ|ω|h² ≈ 1.1 for U = 1 does not shrink with h. The exact solution has no vorticity there.
- **Why refreshes stack it.** A velocity refresh keeps all of the vorticity, the sawtooth included, but drops the bodies' potential flow, which carries none. The re-projection then rebuilds the potential flow and writes the sawtooth again. Each refresh adds another copy: the largest flow through the wall rises by 0.90, 0.84, 0.75 and 0.70 over four refreshes at h = 0.005, and by about 1.0 at the first refresh at h = 0.02 and 0.01. At h = 0.005 refreshes came every 0.005 time units, faster than a copy decays, and the run blew up at t = 0.29.
- **The test: the cell form of the correction.** The shifts the correction makes go onto the interior nodes, one value per node, and their gradient is added on every face. That gradient has no curl at all. With it the sawtooth is gone (|ω| is round-off), and refresh plus re-projection changes the fluid velocity by 1e-16. The price is a divergence on the fluid cells next to nodes that end two or more arms, where the per-arm shifts are averaged. It is 0.011 at t = 0 for h = 0.005, and 11 right after the first time step; that run is in section 6.
- **What follows for the physics.** With a projection free of curl, uniform flow past the cylinder makes no vorticity at all: max |ω| stays at 1e-13 while time stepping. That is the exact behaviour of this model, because a body felt only as a source sheet, with fluid on both sides, leaves potential flow an exact solution of Navier–Stokes. So the wake, the shedding and the vortex street of the earlier `face` runs came from the correction's curl, and so did the secondary vorticity of the dipole case. They did not come from viscosity acting across the surface. The earlier explanation in the docs is withdrawn.

## 2. The projection and its correction

Each stage solves `L dhat = D r` outside the bodies with `d dhat/dn = n . (r + u_inf)` on the surfaces (`BodyProjection.H`), and sets

```
u = r - (G dhat + c)
```

where `c` is the jump correction on the faces next to a surface. dhat is the sharp solve's answer. It is continuous across the surface, but its normal slope jumps by σ, and its second derivative jumps through the source jump [f] (the source D r outside, against the dropped source inside) and through curvature terms.

On a face whose arm crosses the surface, the plain difference `(dhat_E - dhat_I)/h` between the exterior node E and the interior node I spans that kink. Its error is about σ n_d δ / h, where δ is I's distance from the crossing along the arm; it is of order σ and does not shrink with h. The correction replaces I's value with the exterior solution's Taylor extension to I, a ghost value (`armCorrection()` in `JumpCorrection.H`):

```
ghost_I - dhat_I  =  -h^2 s_ext  =  -(δ [d_d dhat] + ½ δ² [d_dd dhat])
[d_d dhat]  = σ n_d
[d_dd dhat] = n_d² ([f] - κσ) + 2 n_d (dσ/ds) t_d + σ κ_arm
```

The face then carries the gradient of the exterior solution. The IIM term of the exterior cell E in the sharp solve is exactly D of this face correction, so the operator the solve inverts is D(G + c). Subtracting `G dhat + c` gives D u = D r − f = 0 on every exterior cell. The Neumann rows measure n·(G dhat + c), traced from the exterior side, which keeps the projection idempotent (P² = P). Without `c`, the refresh check of section 5 gives a wall flow of 1.34 max and 0.67 rms at h = 0.005: no-penetration is lost.

## 3. Where the curl of the face correction comes from

`face` (the current form) applies the shift on the crossing face only, and I's other faces keep dhat_I. Take two crossing x-faces stacked in y: interior nodes I and I′, exterior nodes E and E′. Going round the node between them, the corrected gradient's curl is

```
ω  =  [ (ghost - dhat)_I′  -  (ghost - dhat)_I ] / h²
```

Each shift is proportional to σ δ. δ follows where the surface cuts each row, which jumps irregularly from row to row, so ω is of size σ/h and changes sign at the grid scale. It is largest where σ is (for the cylinder, σ ∝ n·u_inf, at the front and back) and faint at the top and bottom. On the staggered grid curl G = 0 exactly, so all of this vorticity comes from `c`.

Measured after the initial projection of uniform flow (U = 1) past the cylinder (R = 0.5), on the nodes with fluid and body cells around them ("beside the surface"):

| h | max \|ω\| beside the surface | Σ \|ω\| h² beside the surface | \|ω\| inside, in the fluid |
|---|---|---|---|
| 0.02 | 77 | 1.11 | round-off |
| 0.01 | 169 | 1.09 | round-off |
| 0.005 | 357 | 1.11 | round-off |

The plotted `vort` (averaged node → cell → node) shows a smaller peak: 81.5 in the 800² run.

## 4. Why each refresh adds another copy

The refresh rebuilds u from ω with the free-space Biot–Savart solve (`DomainManager::vor2vel()`). That is exact for a divergence-free field. But with `face`, D u ≠ 0 on the interior cells next to the surface: the bodies' potential flow is a source sheet, which has no vorticity. The refresh therefore drops the potential flow and keeps all of ω, sawtooth included. The re-projection must rebuild the potential flow from scratch: its wall data are the full n·u_inf again, so its σ is the full one, and it writes the full sawtooth again on top of the copy ω already holds. Liska & Colonius do not meet this, because their velocity is divergence-free on every cell (u = −C† L_E⁻¹ w exactly) and their projection uses the plain G.

## 5. The change

**`interface.gradient_correction = face | cell`** (`SharpInterfaceConfig.H`, default `face`).

- **`face`:** today's form, unchanged.
- **`cell`:** `SharpInterfacePoisson::addGhostShiftGradient()`. Each interior node that ends one or more arms gets one shift Δ_I, the mean of −h² s_ext over its arms, and `G Δ` is added on every face:
  - Δ is zero away from the surfaces, so faces between two fluid cells are untouched.
  - A crossing face gets exactly its arm's correction when its interior node ends one arm, and the mean when the node ends two or more.
  - Faces between two interior nodes change too. That velocity is not flow, and neither the wall rows (traced from the exterior side) nor the fluid cells' divergence read it.
  - `G Δ` is a gradient, so curl(G dhat + G Δ) = 0 exactly.
  - Cost: D of the corrected gradient on an exterior cell beside a node that ends several arms is off by the spread of their shifts / h².

The correction is applied the same way to the Neumann rows and to the projections, so the projection stays idempotent.

**`body_refresh_check = N`** (`SolverConfig.H`, default 0, read with `immersed_body = true`). A check, not a run. After the initial projection it makes N velocity refreshes, each followed by the re-projection, with no time step between. After each it prints one line, `[body refresh check]`, and then stops. The line reports, within the support:
- max and Σ|ω|h^d on the nodes (3D: edges) beside a surface, and max |ω| inside the bodies and in the fluid;
- the flow through the walls;
- max |D u| on the fluid cells;
- the largest change the refresh and re-projection made to u on a face between two fluid cells.

## 6. Tests and results

All on 2 CPU ranks, 2D. The case is uniform flow past the cylinder (`inputs_2d_cylinder_freestream`) with `n_cell_base = "512 512"`, `search_domain = ±1.28` (h = 0.005), `invRe = 2e-3`, `set_dt_base = 0.002`, `n_ghost = 6`, `n_ghost_max = 7`. Coarser h by `n_cell_base`.

### 6.1 Refresh check, four refreshes, h = 0.005

| | `face`: Σ\|ω\|h² beside the surface | `face`: wall flow max | `cell`: Σ\|ω\|h² | `cell`: wall flow max |
|---|---|---|---|---|
| initial projection | 1.11 | 5.0e-5 | 1e-16 | 7.1e-5 |
| refresh 1 | 2.06 | 0.90 | 2e-16 | 7.1e-5 |
| refresh 2 | 2.89 | 1.73 | 3e-16 | 7.1e-5 |
| refresh 3 | 3.67 | 2.48 | 3e-16 | 7.1e-5 |
| refresh 4 | 4.40 | 3.17 | 4e-16 | 7.1e-5 |

- **Change per refresh on fluid faces:** 0.17 to 0.20 with `face`, 1.1e-16 with `cell`. With `cell` the refresh and re-projection reproduce the field exactly.
- **Same at other resolutions:** at h = 0.02 and 0.01, the first refresh with `face` adds 0.92 and 0.94 to Σ|ω|h², and takes the wall-flow max to 1.05 and 0.98.

Divergence on the fluid cells after the initial projection:

| h | `face` | `cell` |
|---|---|---|
| 0.02 | 5e-8 | 0.026 |
| 0.01 | 1e-7 | 0.016 |
| 0.005 | 5e-7 | 0.011 |

### 6.2 Time stepping, h = 0.005, Re 500

**No vorticity with `cell`.** The largest cell-averaged |ω| the domain manager tags on, after steps 1 to 3, is 1.3e-13, 1.9e-13 and 2.4e-13. With `face` it is 98, 90 and 80. Uniform flow stays potential flow.

The domain manager normalizes by that maximum (`support_threshold` is relative), so with `cell` it tags round-off. The support grew by one ring of boxes every step, refreshing every step, and passed the search box (1156 boxes by step 14). This is a property of a relative threshold applied to a flow with no vorticity, not of the projection. The runs below hold the domain fixed with `support_threshold = 2`, which tags nothing beyond the bodies' boxes, so the velocity is refreshed every `regrid_int = 100` steps.

Flow through the wall and divergence on the fluid cells (`face`: the run that blew up, `run_base`):

| step | `face`: div u (fluid) | `face`: wall flow max / rms | `cell`, fixed domain: div u (fluid) | `cell`: wall flow max / rms |
|---|---|---|---|---|
| 0 | 4.7e-7 | 5.0e-5 / 9.4e-6 | 0.011 | 7.1e-5 / 1.2e-5 |
| 1 | 1.1e-7 | 0.35 / 0.058 | 11 | 0.13 / 0.024 |
| 10 | 5.0e-8 | 0.17 / 0.031 | 5.2 | 0.12 / 0.021 |
| 50 | 2.1e-8 | 0.078 / 0.015 | 2.7 | 0.059 / 0.010 |
| 80 | 2.4e-7 | 1.49 / 0.16 | 2.2 | 0.048 / 0.0086 |
| 99 | 2.2e-7 | 0.82 / 0.13 | 2.0 | 0.044 / 0.0079 |
| 101 | 2.7e-7 | 1.02 / 0.15 | 11 | 0.13 / 0.024 |
| 147 | 3.2e-4 | 796 / 44 (blew up) | | |
| 299 | | | 2.0 | 0.044 / 0.0079 |

The `face` run's support changed at almost every step after step 60, and each change forced a refresh. The `cell` run is refreshed at steps 100, 200 and 300 only. It ran to step 300 (t = 0.6), stable.

**What a refresh does with `cell`.** There is no vorticity, so a refresh rebuilds only the potential flow: the field returns exactly to its initial state (wall flow 7.1e-5 again), and the start-up transient repeats step for step. Steps 1, 101 and 201 match in every printed field, and so do steps 99, 199 and 299, except GMRES's iteration count, which the warm start changes. Between refreshes the scheme drifts from the exact potential flow and settles. The drift is curl-free, so the refresh drops it.

This run is no comparison of the two forms under the same refreshes: it is refreshed 3 times, the `face` run 36 times. What it shows is that `cell` runs stably, and that its refreshes leave nothing to stack.

**Divergence on the fluid cells with `cell`.** It is 11 right after the first step and decays to 2.0 as the start-up transient does, against 1e-7 with `face`. The likely cause, not checked directly: in a time step the per-arm corrections also carry the source jump [f], which is large and rough next to the wall at the start, and the mean over the arms of a node does not reproduce it.

### 6.3 The dipole meeting the cylinder, h = 0.02, Re 4000

These are `inputs_2d_dipole_cylinder` runs with `n_cell_base = "400 400"` and `set_dt_base = 0.008`, to t = 20, with plotfiles every t = 1. The `face` run is the earlier coarse run. The current code with `face` reproduces its log to every printed digit at steps 1, 50 and 125. The `cell` run differs from it only in `interface.gradient_correction`. The run without the body goes to t = 8.

- **Circulation.** The circulation of one sign in the fluid is the positive part of the plotted vorticity, which is averaged node → cell → node, summed outside the cylinder:
  - `face`: 1.008 at t = 0, 1.23 at t = 4, 1.59 at t = 6, 1.76 to 1.78 from t = 10 on;
  - `cell`: 1.000 throughout. Nothing enters the body (`face`: up to 0.27), and nothing sits beside the surface (max |ω| at most 0.001; `face`: up to 13 at t = 6).
- **Path of the upper core** (the largest positive vorticity outside the cylinder):
  - `face`: it rises over the cylinder and turns back, and is at (−1.04, 1.28) at t = 20, as from a no-slip wall;
  - `cell`: the pair splits round the cylinder, is deflected to y = 0.90 over its top at t = 10, and re-forms behind it at (+1.54, 0.50) at t = 20, its starting height;
  - without the body it travels straight along y = 0.50.
  - The `cell` cores come no closer than 0.40 to the surface, so at Re 4000 their vorticity never reaches it. The peak |ω| at t = 20 is the same in both runs (10.44 and 10.48).
- **Flow through the wall** (`body_un_max`): running median over 51 steps of 0.26 (`face`) and 0.025 (`cell`) at t = 5, and both 0.02 to 0.08 later. With `cell` it is lowest right after a refresh (median 0.0034) and 0.043 between refreshes; with `face`, 0.17 right after and 0.11 between.
- **Divergence on the fluid cells**: `face` at most 1e-8; `cell` up to 0.078, and 0.009 at t = 20.
- **Cost**: the same (median 0.41 s a step for `cell`, 0.49 for `face`, on two ranks; GMRES 61 and 57 iterations a step).

So the dipole behaves as the model says it should: an impermeable source sheet in an all-fluid plane deflects the pair around it, like potential flow past a cylinder, and makes no vorticity. Everything the `face` run showed beyond that (secondary vorticity, the rebound, the vorticity inside the body) is the correction's curl.

## 7. What this means

- **For the earlier `face` results.** The flow past the cylinder at h = 0.04 and 0.02 (a closed wake, shedding at about 0.28 per unit time, an alternating street by t = 30) and the dipole case (secondary vorticity at the wall, vortices turning back from the cylinder, "refining does not remove it") all rest on vorticity written by the correction's curl. That explains why refining did not change them: Σ|ω|h² of the sawtooth is independent of h. They are not results of the no-penetration model.
- **For the no-penetration model itself.** Its exact solution for a start from uniform flow is steady potential flow, with no wake and no drag (d'Alembert). A wall makes vorticity only through a tangential condition: no-slip, or a free-slip stress condition on a real boundary. Here the body is a source sheet in an all-fluid plane and the velocity has no tangential condition, so the model has no vorticity source, in the continuum as in the `cell` runs. The vortex dipole of section 6.3 is only deflected round the cylinder by the sheet's potential flow.
- **For the NSE design** (`nse_with_interfaces_outline.md`). The body enters as a force K f in the momentum equation and the projection keeps the plain G. Then D u = 0 holds everywhere, and a refresh from ω needs no re-projection. The vorticity written at the wall is curl(K f), which should be the physical no-slip flux and smooth along the surface. A sharp K built face by face, like `face` here, would write a sawtooth into it. Requirement: **curl(K f) must carry no grid-scale part along the surface.**
- **For `cell` as it stands.** It removes the curl but not the divergence error where a node ends several arms. Making both exact would need the sharp solve to use the same one ghost value per node: the exterior cells' IIM terms built from Δ instead of each arm's own correction. That changes the sharp discretization and its validated convergence, so it is not done here.

## 8. Reproducing

```bash
cd NSE_test   # 2D build, inputs_2d_cylinder_freestream
H005='n_cell_base="512 512" search_domain_lo="-1.28 -1.28" search_domain_hi="1.28 1.28" invRe=2.0e-3 set_dt_base=0.002 n_ghost=6 n_ghost_max=7'
# refresh check, each form (n_IF = 0: automatic)
mpiexec -n 2 ./nserun inputs_2d_cylinder_freestream $H005 n_IF=0 body_refresh_check=4 interface.gradient_correction=face
mpiexec -n 2 ./nserun inputs_2d_cylinder_freestream $H005 n_IF=0 body_refresh_check=4 interface.gradient_correction=cell
# time stepping with the cell form, domain held fixed
mpiexec -n 2 ./nserun inputs_2d_cylinder_freestream $H005 n_IF=6 max_steps=300 interface.gradient_correction=cell support_threshold=2
```

(Expand `$H005` by hand if your shell splits the quoted pairs.)

## Appendix A. The derivation with forward Euler

This appendix gives sections 2 to 4 again from the start, with forward Euler in place of IF-HERK and with Liska & Colonius' discrete operators. The integrating factor changes none of it: it commutes with D and C (C H = H_E C), so each statement below holds stage by stage.

### A.0 Operators and the identities that matter

On the staggered grid (spacing h), φ is a cell field, u a face field, and ω a node field in 2D (edges in 3D).

| operator | maps | definition |
|---|---|---|
| $G$ | cells → faces | $(G\varphi)_f = (\varphi_{\text{high}} - \varphi_{\text{low}})/h$ |
| $D$ | faces → cells | $D = -G^\dagger$ |
| $C$ | faces → nodes | $\omega = Cu$ |
| $L$ | cells → cells | $L = DG$ (L&C's $L_C$) |
| $L_F$, $L_E$ | faces, nodes | the face and node Laplacians |
| $N(u)$ | faces → faces | the nonlinear term (the Lamb vector), zero where ω = 0 |

The grid's structure makes these identities exact, with no truncation error:

$$CG = 0,\qquad DC^\dagger = 0,\qquad L_F = GD - C^\dagger C,\qquad C L_F = L_E C .$$

### A.1 No body

$$u^* = u^n + \Delta t\left(-N(u^n) + \tfrac{1}{Re} L_F u^n\right),\qquad L\varphi = Du^*,\qquad u^{n+1} = u^* - G\varphi ,$$

with $\varphi = \Delta t\, p^{n+1}$ (L&C's $\hat d$). Three properties follow from the identities alone:

- **(a)** $Du^{n+1} = Du^* - L\varphi = 0$ on every cell.
- **(b)** $Cu^{n+1} = Cu^* - CG\varphi = Cu^*$: the projection never changes the vorticity.
- **(c)** The refresh is exact. The identity for $L_F$ gives the discrete Helmholtz split in free space,

$$u = G L^{-1}(Du) \;-\; C^\dagger L_E^{-1}\omega ,$$

so where $Du = 0$ everywhere, $u = -C^\dagger L_E^{-1}\omega$ (L&C 2016, Eq. 39).

The vorticity budget is the predictor's alone, $\omega^{n+1} = \omega^n + \Delta t\,(-CN(u^n) + \tfrac{1}{Re}L_E\omega^n)$: an irrotational field stays irrotational.

### A.2 The body, in the continuum

In the fluid we want $\nabla^2\varphi = \nabla\cdot u^*$, $\partial_n\varphi = n\cdot(u^* + u_\infty)$ on Γ, and $\varphi \to 0$ far away. The embedded form continues φ harmonically into the body, with the source dropped inside, $[\varphi] = 0$ and $[\partial_n\varphi] = \sigma$. Here $[\,\cdot\,]$ is outside minus inside, and n points into the fluid. Over the whole plane,

$$\nabla^2\varphi = f\chi_f + \sigma\,\delta_\Gamma,\qquad f = \nabla\cdot u^* \text{ in the fluid},$$

a single layer: the source sheet. Since $[\varphi] = 0$, the tangential derivatives of φ are continuous and $[\nabla\varphi] = \sigma n$. The singular part of $\nabla\times\nabla\varphi$ is $n\times[\nabla\varphi]\,\delta_\Gamma = \sigma\, n\times n\,\delta_\Gamma = 0$. **The exact projection writes no vorticity, body included**: only the normal velocity jumps.

### A.3 Discretizing the kink: the jump correction

Take one arm, a grid line from an exterior cell E to an interior cell I. It crosses Γ at $x_\Gamma$, with $\delta = x_I - x_\Gamma$ (an x-arm here). Extend the exterior solution $\varphi^+$ smoothly to the interior node. Subtracting the two one-sided Taylor series about the crossing gives

$$\varphi^+(x_I) - \varphi_I = [\varphi] + [\partial_x\varphi]\,\delta + \tfrac12[\partial_{xx}\varphi]\,\delta^2 + O(h^3) = \sigma n_x\delta + \tfrac12[\partial_{xx}\varphi]\,\delta^2 \equiv J_a ,$$

$$[\partial_{xx}\varphi] = n_x^2\left([f] - \kappa\sigma\right) + 2 n_x t_x\,\partial_s\sigma + \sigma\kappa_{\text{arm}}$$

(`armCorrection()`, `JumpCorrection.H`; $J_a = -h^2 s_{\text{ext}}$ in the code's notation). The five-point Laplacian at E reads $\varphi_I$ where the smooth exterior stencil wants $\varphi^+(x_I) = \varphi_I + J_a$, so the IIM row at E is

$$(L\varphi)_E + J_a/h^2 = f_E .$$

The interior rows are built the same way from the extension of $\varphi^-$, and the Neumann rows fix σ.

### A.4 The corrected gradient, and why the projection needs it

On the arm's face, let the face see the ghost value $\varphi_I + J_a$:

$$(G_\Gamma\varphi)_f = (G\varphi)_f + s_f\,J_a/h,\qquad s_f = +1 \text{ if I is the face's high cell},\; -1 \text{ if its low cell},$$

that is, $G_\Gamma = G + K$, where K puts the jump data onto the faces that cross Γ (`correctFaceGradient()` with `face`).

**At E**, for either orientation, D picks up $+J_a/h^2$ from that face:

$$(DG_\Gamma\varphi)_E = (L\varphi)_E + J_a/h^2 = f_E .$$

So the operator the sharp solve inverts on the exterior cells is $DG_\Gamma$, not $DG$. With $u^{n+1} = u^* - G_\Gamma\varphi$, $Du^{n+1} = Du^* - f = 0$ on every exterior cell, next to the wall too. With the plain G, $(Du^{n+1})_E = -J_a/h^2$, of order σ/h, on the first layer of fluid cells. The Neumann rows read $n\cdot G_\Gamma\varphi$, which keeps the projection idempotent ($P^2 = P$).

**At I**, the same face enters I's divergence with the opposite sign, and I's own row was built from the interior extension. Together they leave

$$(Du^{n+1})_I = (Du^*)_I - \sigma|n_x|/h \quad\text{per arm},$$

the discrete $-\sigma\,\delta_\Gamma$: the source sheet, which A.6 needs.

### A.5 Why $G_\Gamma$ is not a gradient

A gradient $G\psi$ of a cell field shows each cell one value, $\psi_I$, on all of its faces. $G_\Gamma\varphi$ shows the interior cell I two: $\varphi_I + J_a$ on the crossing face and $\varphi_I$ on its other faces. So no cell field ψ has $G\psi = K\sigma$ (unless every $J_a$ were one constant), and

$$Cu^{n+1} = Cu^* - CG\varphi - CK\sigma = Cu^* - CK\sigma \neq Cu^* .$$

**Explicitly.** Take the node between two crossing x-faces stacked in y, with cells $E_1, I_1$ below and $E_2, I_2$ above. The y-faces at that node join $E_1$–$E_2$ (both exterior) and $I_1$–$I_2$ (both interior), so neither carries a correction, and

$$(CK\sigma)_{\text{node}} = -\frac{s}{h^2}\,(J_{a_2} - J_{a_1}) \approx -\frac{s\,\sigma n_x}{h^2}\,(\delta_2 - \delta_1).$$

δ changes by O(h) from row to row, irregularly, with where Γ cuts each row. So:
- |ω| is of size $\sigma|n_x|/h$, largest where σ is (for the uniform stream past the cylinder, σ ∝ n·u_inf: the front and back);
- its sign follows $\delta_2 - \delta_1$, which gives the sawtooth;
- there are about perimeter/h such nodes, so $\sum|\omega|h^2 = O(\sigma R)$, independent of h.

Section 3 measured max |ω| = 77, 169, 357 at h = 0.02, 0.01, 0.005, with Σ|ω|h² ≈ 1.1 throughout.

In continuum terms, the per-face shift acts as a jump $[\varphi] = -J_a$ on each arm: a double layer whose strength changes at the grid scale. A double layer of varying strength is a vortex sheet of strength $\partial_s[\varphi]$. A.2 had $[\varphi] = 0$, and the per-face correction quietly breaks it.

### A.6 What it does in a time step

Combining A.1 and A.5:

$$\omega^{n+1} = \omega^n + \Delta t\left(-CN(u^n) + \tfrac{1}{Re}L_E\omega^n\right) \;-\; CK\sigma^{n+1}.$$

The last term carries no Δt; its size is set by the σ of the step.

- **Mid-run:** u* is already nearly tangent to the wall, so the wall data and σ are O(Δt). That gives a steady source.
- **At the start or after a refresh:** the data are O(U), so the whole sawtooth appears at once.
- **From a uniform stream:** $\omega^0 = 0$ and N = 0, so $-CK\sigma$ is the only vorticity source. All the vorticity of the `face` runs of section 6.2 is the correction's.

**The refresh.** A.4 left $Du^{n+1} \neq 0$ on the interior cells next to the wall, the source sheet. In

$$u = GL^{-1}(Du) - C^\dagger L_E^{-1}\omega$$

the refresh keeps only the second term, sawtooth included. The re-projection rebuilds the first term with σ′ ≈ σ and adds $-CK\sigma'$ again. Each refresh stacks one more copy (section 4).

### A.7 The two ways out

**The cell form** (`interface.gradient_correction = cell`) uses $G(\varphi + \Delta)$, with one shift per interior cell, $\Delta_I = J_a$.
- $CG\Delta = 0$ exactly.
- At E, $DG\Delta$ is unchanged wherever I ends one arm.
- In exact arithmetic every arm's $J_a$ at I is the same number, $\varphi^+(x_I) - \varphi_I$. The x- and y-arm estimates differ only through truncation and the accuracy of σ and [f]. Averaging them is what leaves the divergence error beside cells reached from two directions (section 6).

**Liska & Colonius** take $u^{n+1} = u^* - G\varphi - \Delta t\,E^\dagger f$, with $Du^{n+1} = 0$ on every cell, inside the body too, and $Eu^{n+1} = u_b$ at the markers. Both identities survive:
- The plain G makes the only change to the vorticity $-\Delta t\,CE^\dagger f$. That is the force's curl, the no-slip vorticity flux, smooth on the kernel's scale.
- $Du = 0$ everywhere makes the refresh $u = -C^\dagger L_E^{-1}\omega$ exact.
