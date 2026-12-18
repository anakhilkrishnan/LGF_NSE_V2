# The vorticity the body projection writes, and a correction without it

Written by Claude, 18 December 2026, branch `feat/nse-body-projection`.

This note covers three things. It records why the h = 0.005, Re 500 flow past the cylinder blew up. It describes the change made to test the cause: `interface.gradient_correction = cell`, together with a check input, `body_refresh_check`. And it gives the tests and their results. The default is unchanged (`face`), so existing runs behave as before.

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
