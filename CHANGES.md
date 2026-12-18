# The body projection's vorticity: a curl-free form of the gradient correction, and a refresh check

18 December 2026, branch `feat/nse-body-projection`, written by Claude. Details, derivation and every
number: `Body_Projection_Vorticity.md` (Appendix A: the derivation with forward Euler and L&C's
operators). The defaults are unchanged.

**What was tested.** The h = 0.005, Re 500 flow past the cylinder blew up at t = 0.29 (step 147).
The question: does the no-penetration projection write vorticity, and do the velocity refreshes
stack it?

- **The cause.** The projection subtracts `G dhat` plus a jump correction on each face whose arm
  crosses a surface (`SharpInterfacePoisson::correctFaceGradient()`). That correction is no
  gradient, so it has a curl: every projection writes a grid-scale sawtooth of vorticity on the
  nodes beside the surface, of size sigma / h. Its Σ|ω|h² is 1.1 for U = 1 at h = 0.02, 0.01 and
  0.005, where the exact field has none. A refresh keeps that vorticity and drops the bodies'
  potential flow (a source sheet, with no vorticity). The re-projection rebuilds the potential flow
  in full and writes the sawtooth again. At h = 0.005, four refreshes took Σ|ω|h² from 1.11 to
  4.40 and the wall-flow max from 5e-5 to 3.17. In the failed run, refreshes came almost every
  step after step 60.
- **The change.** `interface.gradient_correction = face | cell` (`SharpInterfaceConfig.H`, default
  `face`). `cell` (`SharpInterfacePoisson::addGhostShiftGradient()`) puts each arm's shift
  -h^2 s_ext on its interior node, one value per node (the mean over its arms), and adds the
  gradient of that cell field on every face. That gradient has no curl. A crossing face whose
  interior node ends one arm gets exactly the `face` correction; where a node ends two or more, D u
  on the exterior cells beside it misses zero by their spread / h^2. Faces between two interior
  nodes change too; nothing on the fluid side reads them.
- **The check.** `body_refresh_check = N` (`SolverConfig.H`, default 0; `main.cpp`): after the
  initial projection, N refreshes, each put back onto the bodies, with no time step between. After
  each it prints `[body refresh check]`: |ω| beside the surface, inside and in the fluid, the wall
  flow, max D u on fluid cells, and the change on fluid faces. Then it stops.

**Results** (2D, uniform stream past the cylinder, Re 500).

- **Refresh check, h = 0.005.** With `cell`: |ω| at round-off (1e-13) everywhere, the wall flow
  7.1e-5 throughout, and each refresh plus re-projection changes u on fluid faces by 1e-16.
  With `face`: Σ|ω|h² 1.11, 2.06, 2.89, 3.67, 4.40 and wall-flow max 5e-5, 0.90, 1.73, 2.48, 3.17.
  The divergence on fluid cells, with `cell` against `face`: 0.026, 0.016, 0.011 at h = 0.02, 0.01,
  0.005, against 1e-7.
- **Time stepping, h = 0.005, `cell`.** The largest cell-averaged |ω| after steps 1 to 3 is 1e-13
  (`face`: 98, 90, 80): a uniform stream stays potential flow. With no vorticity to normalize by,
  the relative `support_threshold` tags round-off, and the support grew every step. With the
  domain held (`support_threshold = 2`) the run is stable to step 300 (t = 0.6). Each refresh
  (every 100 steps) returns the field exactly to its initial state. The wall-flow max is 0.13 to
  0.17 at the start and 0.044 before each refresh. The divergence on fluid cells is 11 after the
  first step and 2.0 by step 99, against 1e-7 with `face`. The likely cause, unchecked: the mean
  over a node's arms misses the source jump [f] they carry in a time step.
- **The dipole meeting the cylinder, h = 0.02, Re 4000, to t = 20.** With `cell`, each sign's
  circulation in the fluid stays 1.000 (`face`: up to 1.78), nothing enters the body or sits
  beside the surface, and the pair splits round the cylinder and re-forms behind it at x = +1.54,
  where with `face` the cores turned back to x = -1.04. The flow through the wall runs at a median
  0.043 between refreshes (`face`: 0.11); the divergence on fluid cells peaks at 0.078.

**What it means.** With fluid on both sides of a source sheet and no tangential condition,
potential flow solves Navier–Stokes, so this model makes no vorticity at the wall. The `face` runs'
wakes and shed vorticity were the correction's curl: the flow past the cylinder (shedding 0.28 per
unit time, a street by t = 30) and the dipole case (secondary vorticity, vortices turning back,
unchanged by refining). The docs that called it shedding by viscosity across the surface
(README, `BodyProjection.H`, the entry below) are corrected here. For the NSE design: the
vorticity a sharp body force writes, curl(K f), must have no grid-scale part along the surface.

**Not done.** `cell` stays opt-in: its divergence error would need the sharp solve to use the
same one ghost value per node (the exterior cells' IIM terms built from it), which changes the
sharp discretization. Nothing has been run in 3D.

# Flow past a cylinder; what no_penetration is, and what refining shows

December 2026, branch `feat/nse-body-projection`, written by Claude.

- **Case `cylinderFreestreamVorticity`** (`InitialVorticity.H`, now the active 2D case): a uniform
  stream, U = 1 in +x (`Ux = 1` in `FreestreamVelocity.H`, 2D builds only), no vorticity at t = 0,
  past the cylinder; `Utils/inputs_2d_cylinder_freestream` (Re = U D / nu = 200, h = 0.02,
  dt = 0.005, `n_IF = 5`: at this Re the stage integrating factor reaches 5 cells). The cylinder
  of both 2D cases is now `cylinder_2d` (`ImmersedBodies.H`: `cylinder2DBody()`). A case is the
  active `initialVorticity()` and the free stream together; every run prints the free stream it
  was built with.
- **Coarse run** (h = 0.04, dt = 0.01, to t = 30): stable. The first projection gives potential
  flow; the flow through the wall then settles at an rms of about 0.05 (U = 1). The wall sheds
  each sign's circulation at about 0.28 per unit time (9.8 at t = 30), and the wake loses its
  symmetry after t = 20 and rolls up into an alternating street by t = 30. (Superseded on
  18 December 2026: that vorticity is the gradient correction's curl; see the top entry.)
- **Wording.** `no_penetration` is no flow through the surface and nothing else: the tangential
  velocity and the wall shear are left to the prediction, so it is neither a no-slip nor a
  free-slip wall (README, CHANGES, `BodyProjection.H`, the inputs files).
- **Documented.** Inside a body the source `D r` is dropped and dhat continues harmonically, but
  `u = r - G dhat` is still applied there, so the interior velocity is not projected and is not
  flow. Refining the dipole case (h = 0.02 against 0.01 at t = 2.4) leaves the vorticity shed into
  the fluid and inside the body unchanged: the scheme converges to another problem, not to the
  no-penetration flow (Superseded on 18 December 2026: the correction's sawtooth has a
  circulation independent of h, which is why; see the top entry.) An 800^2 dipole run on one GPU, restarted at t = 20, blew up near
  t = 25.3 after the flow through the wall rose near t = 21.8; the cause is not identified yet.

# Immersed bodies in the projection: a 2D dipole-cylinder test

December 2026, branch `feat/nse-body-projection` (from `feat/sharp-interface`), written by Claude.
Static bodies are felt by the flow through the pressure projection only; the velocity prediction
is unchanged. See the README section "Immersed bodies in the NSE solve".

- **`BodyProjection`** (`NSE_core`): with `immersed_body = true`, every IF-HERK stage solves
  `L_C dhat = D r` as the exterior problem of `LGF_sharp_int`, with `immersed_body_bc =
  no_penetration` (d dhat/dn = n . (r + u_inf): no flow through the surface and nothing else; the
  default) or `zero_gradient`.
  It also puts the bodies back into a velocity refreshed from the vorticity, at the start, after
  a restart and after every refresh (`ProjectionWorkspace::projectOntoBodies()`).
- **An idempotent projection.** The faces across a surface get the arm's exterior jump correction
  (`SharpInterfacePoisson::correctFaceGradient()`), and the Neumann rows measure d dhat/dn as the
  wall data measures n . u: corrected face gradient, averaged to cell centres, traced one-sided,
  dotted with n (`setNeumannVelocityRows()`). With the plain rows (the slope of the trace along
  the arm) a second projection still took something off, IF-HERK's registers amplified it about
  2.5 times a step whatever dt, and the test blew up in a dozen steps.
- **Sharp solve, opt-in additions**: wall data given per crossing (`setBoundaryDataAtCrossings()`),
  GMRES warm start (`setWarmStart()`, `setInitialDensity()`), `LGFVolumeSolver::regridOnto()`.
  The bench's cases are unchanged.
- **Tried and dropped**: projecting the fictitious interior too (the source kept inside the
  bodies), which grew faster; and masking the vorticity of the nodes next to a surface out of the
  convective term, which doubled the flow through the wall once the rows were consistent.
- **Case `dipole_cylinder`** (`InitialVorticity.H`, the active 2D case; `ImmersedBodies.H`;
  `Utils/inputs_2d_dipole_cylinder`). The domain manager keeps the bodies' boxes in the support
  (`keepInSupport()`). Status line: `body_gmres`, `body_un_max`, `body_un_rms`; plotfiles:
  `body_psi`. The divergence diagnostics skip the cells inside the bodies.
- **What holds on the wall.** The rows are tested against the markers, and there are about twice
  as many crossings: a pattern on the crossing scale is not seen, and the viscous term (which acts
  across the surface) feeds it at a rate proportional to invRe. Coarse run (h = 0.02, dt = 0.008):
  stable to t = 20, GMRES 55 to 61 iterations a step (three solves); max flow through the wall
  near 0.09 before the dipole arrives, 0.57 at its peak (t = 5.8); rms 0.009 at t = 1.6 against
  0.05 to 0.08 with `zero_gradient`.
- **Vorticity shed at the wall.** The jump of u across the surface is a vortex sheet on the
  surface's nodes; the projection keeps it, and the viscous and convective terms carry it into
  the fluid. Each sign's circulation in the fluid grows from 1.0 to 1.7 by t = 10 (1.0 without
  the body), so the wall sheds like a no-slip wall, at a rate set by the numerics. The next
  step is jump corrections in the viscous and convective terms. (Superseded on 18 December 2026:
  this vorticity is the gradient correction's curl, not shed by the model; see the top entry.)
- **Checks.** 2D: the sharp-interface bench passes 8 of 8; `immersed_body = false` runs as before.
  3D: `nserun` and `lgfpoisson` build.

# Perturbed-sphere cluster: a demonstration case for the sharp-interface solve

December 2026, branch `feat/perturbed-cluster` (from `feat/sharp-interface`), written by Claude.

- **Case `perturbed_cluster`** (`InterfaceConditions.H`): three bodies in 2D, four in 3D, each a
  sphere with one harmonic on its surface, all Dirichlet, with data varying along every surface.
  The exact phi is the field of charges and dipoles inside the bodies, so it holds for any shape.
- **Perturbed holes for every case.** `InterfaceProblem` gains a mode, amplitude and two angles
  per hole (`setPerturbation`). A hole's level set is `(R(1 + eps Y(n)) - r) / scale`, with Y a
  harmonic polynomial of the rotated unit direction n (2D: Re((x+iy)^k); 3D: degrees 2 to 4) and
  `scale` keeping |grad psi| within about 2% of 1 on the surface. Mode 0 is the sphere, and the
  earlier cases are unchanged. A first try used the solid harmonic `R - r + eps R^(1-l) H_l(x-c)`;
  it grows like r^l, so the surface did not close for k = 5, and for l = 4 it had a second
  surface at 1.75R.
- **Neumann data comes from the level-set normal** (`interfaceExactNormalDerivative`), so a
  Neumann hole can be perturbed too.
- **dphi/dn at the crossings.** `SharpInterfacePoisson::computeNormalDerivative(u)` turns the
  one-sided slope the solve already fits into dphi/dn at each crossing; `solve()` stores it
  (`normalDerivativeAtCrossings()`). The bench compares it with the exact value: rms over
  crossings whose arm is within 45 degrees of the normal must converge at `min_order`, the max
  at `min_order - 1`. The max is set by arms that meet a concave trough obliquely (2D orders
  1.7 on the cluster, against 2.0 for the rms).
- **Bench output.** Plotfiles gain `Psi`, and each one gets two VTK point files beside it,
  `_markers.vtk` (sigma) and `_crossings.vtk` (dphi/dn, exact, error, arm alignment).
  A case can set a smallest grid (`min_cells`); smaller grids are skipped.
- **Results.** 8 of 8 cases pass in 2D (128/256/512, LGF and MLMG for the new case) and 3D
  (32/64/128). The cluster: 2D phi 2.16e-4, 1.96e-5, 4.48e-6, 1.12e-6 on 128 to 1024 (finest
  pair order 2.00); 3D phi 3.5e-3, 5.9e-4 on 64/128 (order 2.59). GMRES takes 53 to 160
  iterations in 2D and 85 to 114 in 3D.

# Sharp-interface Poisson solve (`Src/LGF_sharp_int`)

December 2026, branch `feat/sharp-interface` (from `feat/SDF`), written by Claude. It adds
holes with Dirichlet or Neumann conditions inside the free-space Poisson solve, with the
LGF machinery left as it was. See the README section "Sharp interfaces".

## Commits

1. Interface geometry: crossings, markers and surface fits, in 2D and 3D, plus the geometry
   bench. `InterfaceReinit.H`: the dimension-independent `REINIT_*` constants and
   `lagrangeWeights()` move out of the 3D guard; nothing else in `NSE_core` changes.
2. 2D Dirichlet solve: jump corrections, `amrex::GMRES` for sigma, `VolumeSolver` with the
   LGF behind it, and the 2D far-field constant.
3. `MLMGVolumeSolver`, to check the interface code without the LGF.
4. 2D Neumann.
5. Arbitrary conditions: table-driven cases (varying data, sources, two holes) and
   per-interface row scaling.
6. Cubic one-sided trace (`interface.trace_points = 4`) and the bench's pass criterion.
7. 3D validation of every case.
8. Documentation.

## Departures from the Python prototype, and why

- **The marker fit is weighted by distance^-4.** The prototype's unweighted quadratic fit
  averaged away sigma patterns on the scale of the marker spacing. The Galerkin matrix was then
  nearly singular (condition number ~1e5 at 100 markers), GMRES stalled, and sigma did not
  converge even when phi did. The prototype's erratic sigma orders came from the same cause.
- **The slope fit over crossings is unweighted.** With weights it differentiated between
  crossings that nearly coincide where an interface grazes a node, and sigma spiked there.
- **Rows are scaled per interface.** Dirichlet rows test a first-kind, negative-definite
  operator; Neumann rows test a second-kind, positive-definite one. Together, the spectrum
  straddled zero and GMRES failed on two holes. Each interface's rows are divided by its
  mean diagonal entry, probed at a few markers.
- **The trace is cubic.** The quadratic trace is second order too, but its error is several
  times larger on coarse grids. It also left sigma rough from marker to marker wherever sigma
  varies along the interface.
- **The GMRES tolerance is 1e-10.** The Dirichlet system is first-kind, so its residual
  understates the error in sigma by about 1/h.

## Not done yet

- No CUDA build has been tried. The kernels are written for the device, and the host-side
  geometry (gathers, fits) runs once per geometry.
- The NSE solver does not use it yet. Coupling it to the projection, with a moving
  interface, is the next step.
- There is no preconditioner beyond the row scaling. Iterations grow like h^-1/2 on Dirichlet
  holes (2D: 44, 56, 89 on 128/256/512).

# Merge of LGF_Accelerate into LGF_NSE_GPU

November 2026. Everything after the merge commit was written by Claude
(commits authored `Claude <noreply@anthropic.com>`), so `git log` and
`git blame` separate it from the earlier work.

## History

- The merge commit joins `LGF_NSE_GPU/main` (ab719cf, first parent) and
  `LGF_Accelerate/main` (464879b, second parent). All 183 earlier commits are
  kept with their authors and dates.
- `feat/SDF` (LGF_NSE_GPU, three commits ahead of its old `main`) is kept as
  it was. A trial merge into the new `main` goes through without conflicts.
- File moves after the merge are pure renames in their own commit, so
  `git log --follow` and `git blame` reach back into both histories.
- The bench's older `LGFOpenBC` (aaa17ff) was dropped in the merge in favour
  of the NSE solver's newer one (2867652). It stays reachable through the
  second parent.

## Layout

```
Src/LGF_core/   LGFKernels.H, LGFPoissonSolver.H, LGFSolverFactory.{H,cpp}, Utils/
                directSum/   DirectSumLGF, directSumKernel.H
                fft/         LGFOpenBC
                fmm/         LGFFastMultipole, fastMultipoleKernel.H   (new)
Src/NSE_core/   unchanged layout
Src/NSE_run/    unchanged layout
Src/LGF_test/   the bench, now also holding tagSource.cpp
Docs/           from LGF_Accelerate
```

## NSE solver

- `ProjectionWorkspace` holds `std::unique_ptr<LGFPoissonSolver>`, built by
  `makeLGFPoissonSolver()` from `lgf.solver = fft | fmm | direct`. With no
  `lgf.*` entries it builds `LGFOpenBC` exactly as before.
- `DomainManager::initializeVelField`, `refineVelField`,
  `checkAndRefreshVelocity` and `vor2vel` take `LGFPoissonSolver&`;
  `main.cpp` passes `*workspace.lgf_poisson_solver`.
- The search-domain solver in `initializeSnugDomain` stays a concrete
  `LGFOpenBC`: that domain is one dense box, the FFT's best case.
- `NSE_core/Utils/domainManager_diag3D.cpp` (not compiled) got the same
  signature change, so it is still a drop-in.
- `NSE_run/Utils/inputs` documents the `lgf.*` entries, commented out.

## LGF_core

- `LGFPoissonSolver` is the one interface. `solveNodalPoisson()` is gone:
  every index type goes through `solvePoisson()`. The header documents the
  contract the backends share: a cell-centred layout `convert()`ed per index
  type, a cell-centred `tag_ba`, a zeroed or filled source ghost layer, and
  every target cell overwritten. `tagSource()` moved to the bench.
- `LGFOpenBC` (the NSE solver's version) derives from it. Its code is
  otherwise untouched.
- `DirectSumLGF::solvePoisson()` dispatches on index type to
  `solveCellPoisson()` (the old body) or `solveNodalPoisson()`, and aborts
  for face and edge data.
- New: `LGFFastMultipole`, the block-structured LGF FMM, and the factory.

## Test bench (LGF_test)

These change what the bench computes:

- **Layout.** The bench now builds a cell-centred `n_cell^d` layout and
  `convert()`s it to `index_type`, as `DomainManager` does. Nodal directions
  now have `n_cell + 1` points instead of `n_cell`, so runs with non-cell
  index types are not point-for-point comparable with older bench results.
  `Geometry` now gets the cell-centred domain; the typed one failed AMReX's
  `dom.cellCentered()` debug assertion.
- **Source ghosts.** The source is zeroed, initialized and `FillBoundary()`'d
  before tagging and solving. `LGFOpenBC` reads that ghost layer, and before
  this the bench left it uninitialized.
- **Backend selection.** `solver_type` is replaced by `lgf.solver`:
  1 is now `direct`, 2 is now `fft`, and `fmm` is new. `Utils/inputs` is
  updated accordingly.
- **MLMG comparison.** It now runs for cell-centred data only.

`Utils/inputs` still has `n_lookup = 32`, set for 2D in 417c9aa. The 3D
lookup table stops at 16, so a 3D run of that file aborts in `computeLGF`;
pass `n_lookup=16` for 3D.

## Build

- One top-level `CMakeLists.txt` (LGF_NSE_GPU's) builds `LGF_core` and,
  through `LGF_BUILD_NSE` and `LGF_BUILD_TEST` (both ON), `nserun` and
  `lgfpoisson`. The bench therefore inherits the NSE build's rules:
  - `AMReX_GPU_BACKEND` and `AMReX_SPACEDIM` must be given;
  - C++20;
  - MPI, FFT and profiling forced on;
  - OpenMP on by default for CPU builds.
- `lgfpoisson` and its `Utils` files go to `Exec/LGF_test`, beside
  `Exec/NSE_test`.
- LGF_Accelerate's submodule-library mode and its `AMReX_ROOT` option are
  gone. `-DFETCHCONTENT_SOURCE_DIR_AMREX_CODE=<amrex>` points the build at an
  existing AMReX source tree instead.

## How this was checked

The checks were run in a sandbox: CPU only, one core, OpenMP with one
thread, against AMReX `development` as of 12 Nov 2026.

- **3D and 2D builds.** CPU with OpenMP, both executables.
- **NSE, default backend.** The pre-merge `ab719cf` and the merged build ran
  the same case: the three-ring initial condition on a 96^3 grid, 8^3 boxes,
  search domain ±7.68, `search_to_fine_refine_ratio = 2`, interface tracking
  off, two steps. The step-2 plotfiles (velocity, pressure, vorticity) are
  bitwise identical, checked with `fcompare`.
- **NSE, `lgf.solver = fmm`.** Same case, serial and on 2 MPI ranks. Against
  `fft`, velocity and pressure are identical and vorticity magnitude differs
  by 3e-14 relative. A deliberately coarse FMM (`fmm_block_size = 8`,
  `fmm_n_interp = 4`) raised the velocity-refresh error to about 1e-3 and the
  support grew every step. FMM error has to stay well below
  `support_threshold`.
- **Bench, all backends against `fft`.** Same setup as `main.cpp`:
  - 32^3: `fmm` 5e-16 and `direct` 3e-15 relative, cell and nodal;
  - 96^3: `fmm` 2.2e-10, cell, face and edge;
  - 64^3 on 3 MPI ranks with `fmm_block_size = 8`: `fmm` 1.3e-7, cell and
    edge.
- **Bench executable, end to end.** In 3D, `fft` and `fmm` run with the
  MLMG comparison on, and `direct` aborts cleanly on face data. In 2D, with
  `Utils/inputs` as committed at 128^2, the `Target_Phi` plotfiles differ
  from `fft` by 3.6e-10 relative for `fmm` and 4.2e-15 for `direct`
  (`fcompare`). The 2D `nserun` builds but was not run.

Not checked: GPU (CUDA) builds of anything, runs with interface tracking
on, restarting from a checkpoint (`refineVelField`), long runs, and the FMM
on a GPU. The FMM's block FFTs are not batched yet, which matters on a GPU.

## Left for the author

- `README.md` still links to the LGF_NSE_GPU repository.
- `NSE_core`'s CMake still puts `Src/NSE_run` on `NSE_core_lib`'s public
  include path (for `InitialVorticity.H` and `FreestreamVelocity.H`). Both
  apps also have a `MyFunctions.H`, which is fine while the bench does not
  link `NSE_core`.
- `Docs/` describes LGF_Accelerate and has not been updated for the merge.
