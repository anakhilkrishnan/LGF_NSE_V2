# 3D Unbounded-Domain Incompressible Viscous Flow Solver

Akhil Krishnan\
November 11, 2026\
Indian Institute of Science

[GitHub Repository](https://github.com/anakhilkrishnan/LGF_NSE_GPU.git)

## Introduction

The solver is written using [AMReX](https://amrex-codes.github.io). Consequently, the code is performant and portable across architectures. The solver is written to preserve AMReX's own performance benefits without introducing any  bottlenecks. 

The methods implemented in the solver are extensions to Liska and Colonius' work on [Unbounded Flow Solvers using LGFs](https://www.sciencedirect.com/science/article/pii/S002199911630626X), at Caltech.

The solver is part of a larger developmental process of applying LGF-based methods to simulate multiphase flows, flows past solid objects, bubbles and bubble clusters, and so on,  with a sharp interface treatment. A secondary goal is to keep the solver massively parallelizable on hundreds of GPUs. 

Development of the code began in March 2026, as a CFD course project. The progress thus far is the culmination of countless inputs from my PhD advisor, lab mates, friends, and popular LLM's, paired with long hours of writing, debugging, rewriting, and refining code (all while having 5 different code explanation websites open), and having a supercomputer to test and run those codes on. Ofcourse, none of this would be possible without the support of my loved ones, and my sister.

## Using the code

Building and running the code requires the following:
1. CUDA Toolkits/NVHPC kit
2. OpenMPI, OpenMP if desired
3. CMake (build system)
4. Latest GCC
5. FFTW, for CPU builds (cuFFT used for GPU builds)

To build the executable:
```bash
## start in the parent directory containing CMakeLists.txt and Src directory
mkdir Exec && cd Exec

#(a) for OpenMP CPU executable
cmake -B build_omp -S .. -DAMReX_SPACEDIM=3 -DAMReX_GPU_BACKEND=NONE

#(b) for pure MPI (no OpenMP) CPU executable
cmake -B build_mpi -S .. -DAMReX_SPACEDIM=3 -DAMReX_GPU_BACKEND=NONE -DAMReX_OMP=OFF

#(c) for GPU executable 
cmake -B build_gpu -S .. -DAMReX_SPACEDIM=3 -DAMReX_GPU_BACKEND=CUDA

## this creates the build dir, NSE_test and LGF_test inside Exec. Complete the build process
cmake --build <build_dir_name> -j <n_procs>
```

AMReX is built along with the solver by default, pre-existing AMReX files can be provided using `-DFETCHCONTENT_SOURCE_DIR_AMREX_CODE=<path-to-'amrex'>` flag in build dir creation step.

Both executables are built by default: `nserun` (the NSE solver, in `Exec/NSE_test`) and `lgfpoisson` (the stand-alone Poisson test bench, in `Exec/LGF_test`). Either can be switched off with `-DLGF_BUILD_NSE=OFF` or `-DLGF_BUILD_TEST=OFF`.

To run the executable:
```bash
## good practice: do not alter in NSE_test directory, make a copy of NSE_test with an apt name
cp -r NSE_test NSE_threeringrun && cd NSE_threeringrun

## edit inputs file
vim inputs

## good practice: update the description.txt file with a brief description of the particular run, with context on what this run achieves
vim description.txt

#(a) run directly
mpiexec -n <nprocs> nserun inputs | tee ./Logs/log.txt

#(b) submit a jobscript on SLURM (many options available: cpu_multi.sh, gpu_multi.sh, gpu_multi_rudra.sh)
sbatch <jobscript>.sh

## all plot/log/checkpoint files are written to folders specified in inputs file, typical values are:

#(a)plotsfiles are written in Results/
ls Results/ # shows all files written so far

#(b) logfiles are written in Logs/
vim Logs/log.txt # opens log file in vim

#(c) checkpoint files (main and alt) are written to Checkpoints/
vim Checkpoints/main/status.dat # shows if checkpoint was written safely without interrupts and saved time step
```

## Repository layout

| Directory | Contents |
|---|---|
| `Src/LGF_core` | LGF kernels and the Poisson backends, shared by both executables: `LGFPoissonSolver.H` (the interface), `fft/` (`LGFOpenBC`), `fmm/` (`LGFFastMultipole`), `directSum/` (`DirectSumLGF`), and `LGFSolverFactory` |
| `Src/NSE_core` | the NSE solver library (`BodyProjection`: the projection with immersed bodies) |
| `Src/NSE_run` | `nserun`: main, I/O and case headers |
| `Src/LGF_sharp_int` | the sharp-interface Poisson solve (holes with Dirichlet or Neumann conditions inside the free-space domain), on top of any volume solver |
| `Src/LGF_test` | `lgfpoisson`: the Poisson test bench, and the sharp-interface bench (`simulate_interface = yes`) |
| `Docs` | Sphinx sources |

The repository was formed by merging LGF_NSE_GPU with LGF_Accelerate (the test bench), keeping the history of both; see `CHANGES.md`.

## Choosing the Poisson backend

Both executables build their Poisson solver through `makeLGFPoissonSolver()`, which reads these inputs:

```
lgf.solver = fft          # fft (LGFOpenBC) | fmm (LGFFastMultipole) | direct (DirectSumLGF, O(N^2), small checks only)
lgf.fft_len_quantum = 1   # fft: solver lengths rounded up to a multiple of this
lgf.fmm_block_size = 16   # fmm: lattice points per block and direction
lgf.fmm_n_interp = 10     # fmm: nodes per interpolation
```

With none of them given, the backend is `fft`, built exactly as before the merge. `fft` is fastest when the active region fills most of its bounding box; `fmm` costs O(N) in the active blocks and pays off when the region is sparse. The FMM's error (about 1e-10 relative at the defaults) must stay well below `support_threshold`, or it shows up as spurious support.

## Testing a Poisson backend

`lgfpoisson` runs a suite of unbounded Poisson problems with compactly supported sources (`Src/LGF_test/SourceField.H`; the suite itself is described in `TestSuite.H`). For each case it tags the source, grows the tags into a snug solution layout the way the NSE solver builds D_soln, and solves `n_iter` times per index type: the first solve carries the setup, the rest time the repeated cost. Each run is checked for its residual, its agreement with `reference_solver`, and drift between repeated solves; the program exits with status 1 if any check fails.

```bash
## every case, cell and edge data, the FMM checked against the FFT, a csv of the timings
./lgfpoisson inputs test_cases=all index_types="cell edge_x" n_iter=5 \
             lgf.solver=fmm reference_solver=fft summary_file=bench.csv
```

The other inputs are documented in `Src/LGF_test/Utils/inputs`. Plotfiles are named `<plot_prefix>_<case>_<type>_<n_cell>`.

## Sharp interfaces (`LGF_sharp_int`)

`LGF_sharp_int` solves the exterior Poisson problem around one or more holes described by a level set,

```
lap phi = f outside the holes,   phi = g (Dirichlet) or dphi/dn = h (Neumann) on each hole,   free-space far field,
```

without changing the free-space solve. Inside a hole, phi is continued as the harmonic function with the same trace, so the continued phi solves `L_h phi = f~ + s` on the whole lattice: `f~` is f outside and zero inside, and `s` lives only at the two ends of every grid arm that crosses an interface. It carries the single-layer density sigma (the jump of dphi/dn) and the jump of f, as the hat-function moments of the jumps along the arm (`JumpCorrection.H`). sigma is held at markers, points on the interfaces about 1.5 to 3 cells apart, taken from the closest points of the level set (`InterfaceReinit.H`'s high-order closest point in 3D, the 2D add-on in `LevelSetSampling.H`). The conditions are read at the grid crossings, one-sided from the exterior, and tested with the marker fit (Galerkin). Each solve then runs three steps:

1. a volume solve of `f~` and its jump correction, and the boundary rows it leaves unmet;
2. `amrex::GMRES` for sigma, with one homogeneous volume solve per iteration (the unknowns are replicated on every rank, and the vector operations run on the device);
3. a volume solve of `f~ + s`: the answer.

The volume solve sits behind `VolumeSolver.H`. `LGFVolumeSolver` wraps `LGF_core`'s free-space solve (the method's purpose), and `MLMGVolumeSolver` runs AMReX's MLMG on a box with the exact solution on its faces (to check the interface code without the LGF). In 2D the free-space answer carries a far-field constant c. With a Dirichlet hole, c is solved for from the total charge; with only Neumann holes, c is given.

From code:

```cpp
SharpInterfaceConfig config;  config.readInputs();                    // interface.* inputs
InterfaceGeometry geometry(geom, ba, dm, psi, config);                  // psi: one component per hole, psiGhost() ghost cells
LGFVolumeSolver volume(makeLGFPoissonSolver(geom, ba, n_lookup, SHARP_TRACE_GHOST), geom);
SharpInterfacePoisson poisson(geometry, volume, {BoundaryType::dirichlet, BoundaryType::neumann});
poisson.setBoundaryData([=] AMREX_GPU_DEVICE (const amrex::Real* x, int hole) { return ...; });
poisson.setFarField(total_charge, far_field_constant);                  // 2D only
poisson.solve(f, phi);                                                  // cell-centred, on ba
```

### Testing the sharp-interface solve

```bash
## every case on 128/256/512 (2D) or 32/64/128 (3D, where n_lookup must be 16)
./lgfpoisson inputs simulate_interface=yes
./lgfpoisson inputs simulate_interface=yes interface.volume_solver=mlmg interface.cases="mixed_pair"

## the demonstration case, with plotfiles and VTK point files for VisIt
./lgfpoisson inputs simulate_interface=yes interface.cases="perturbed_cluster" interface.n_cells="256 512 1024" interface.write_plot=true
```

The cases (`Src/LGF_test/InterfaceConditions.H`) are exterior problems with exact solutions built from charges, dipoles and radial source bumps: constant and cos(theta) data on a Dirichlet or a Neumann hole, a hole cutting a source, two holes with mixed conditions, and `perturbed_cluster`. That last one is the demonstration: three bodies in 2D, four in 3D, each a sphere whose radius is modulated by one harmonic (`R(1 + eps Y(n))`, with Y a harmonic polynomial of degree 2 to 5 on the rotated unit direction n and eps 0.08 to 0.12), with Dirichlet data that varies along every surface. The exact phi is the field of point charges and dipoles placed inside the bodies, so it is harmonic outside them and exact for any shape. The bodies' level set is not a distance (it is a normalised radial graph), which also checks that the geometry needs only a level set with |grad psi| near 1. The case needs at least 128 cells (2D) or 64 (3D) per direction; smaller grids are skipped.

For each grid the bench checks the geometry against the exact interface (crossings and markers on the surface, normals, curvature), then the solve: phi outside the holes, sigma at the markers where it has a closed form, the 2D far-field constant, and dphi/dn at the crossings (the one-sided slope the solve already fits, against the exact gradient dotted with the level-set normal; rms over crossings whose arm is within 45 degrees of the normal, with the max needing one order less). A case passes when every error converges at `interface.min_order` (1.8) or better, judged by the order fitted over all grids or between the two finest. The program exits with status 1 if any case fails. With `interface.write_plot=true` each case and grid writes a plotfile (Source, Phi, Phi_Exact, Error, Hole, Psi) and two legacy VTK point files beside it: `_markers.vtk` (sigma) and `_crossings.vtk` (dphi/dn, its exact value and error, arm alignment).

All 8 cases pass in 2D (128/256/512, with LGF and MLMG) and in 3D (32/64/128, LGF):

| case | 2D phi | 2D sigma (max) | 3D phi | 3D sigma (max) |
|---|---|---|---|---|
| dirichlet_constant | 2.02 | 2.25 | 2.46 | 2.57 |
| neumann_constant | 2.49 | 2.45 | 2.45 | 2.46 |
| dirichlet_dipole | 2.04 | 2.62 | 2.04 | 1.91 (finest pair 2.32) |
| neumann_dipole | 2.57 | 2.47 | 2.18 | 1.85 (finest pair 2.09) |
| dirichlet_source | 1.98 | - | 2.52 | - |
| neumann_source | 2.76 | - | 2.06 | - |
| mixed_pair | 2.42 | - | 2.13 | - |
| perturbed_cluster | 2.80 (finest pair 2.13) | - | 2.59 | - |

GMRES takes 25 to 130 iterations at the default tolerance (1e-10; the Galerkin system is first-kind for Dirichlet holes, so its residual understates the error in sigma by about 1/h). The settings and the reasons for their defaults are documented in `Src/LGF_sharp_int/SharpInterfaceConfig.H`.

Limits: data and solution are cell centred. Holes must be at least four cells apart along every grid line and four cells from the edge of the layout (both are checked). The geometry is built once per call; a moving interface rebuilds it. Everything has been built and run on CPUs only so far: the kernels are written for the GPU, but no CUDA build has been tried yet.

## Immersed bodies in the NSE solve (first tests)

With `immersed_body = true`, static bodies (the active case in `Src/NSE_run/ImmersedBodies.H`, given by a signed distance, psi > 0 inside) are felt by the flow through the pressure projection alone. At every IF-HERK stage `L_C dhat = D r` is solved as the exterior problem of `LGF_sharp_int`, with a Neumann condition on each body (`Src/NSE_core/BodyProjection.H`):

```
immersed_body = true
immersed_body_bc = no_penetration   # d dhat/dn = n . (r + u_inf): u . n = 0 on the surface, and nothing else
                                    # zero_gradient: d dhat/dn = 0, the predicted flow through the surface is kept
```

`no_penetration` is only that: no flow through the surface. The velocity prediction is unchanged, so the tangential velocity and the wall shear are left to it. This is neither a no-slip nor a free-slip wall, and the viscous term acts across the surfaces.

Inside a body, the source `D r` is dropped (on the cells whose centre is inside) and dhat continues harmonically; the step in the source at the surface enters the jump corrections. `u = r - G dhat` is still applied on every face, inside too. So the velocity inside is not projected (`D u = D r` there) and is not flow: nothing reads it on the wall, but the viscous term diffuses it across the surface and the velocity refresh sees its vorticity.

Three details make the projection idempotent (P^2 = P), which IF-HERK needs because it carries every stage's G dhat in its registers:

- the faces whose arm crosses a surface get the arm's exterior jump correction, so D u = 0 on every exterior cell;
- n . r is read at the grid crossings from the exterior side: r averaged to cell centres, each component traced one-sided, dotted with n;
- the Neumann rows measure d dhat/dn the same way, from the corrected face gradient (`SharpInterfacePoisson::setNeumannVelocityRows()`).

A velocity refreshed from the vorticity (Biot-Savart knows nothing of the bodies) gets the bodies back by one more solve with no source. The domain manager keeps the bodies' boxes in the support, and GMRES warm-starts from the last sigma.

**The correction's curl.** The exact projected field has no vorticity: the body is a source sheet, and only the normal velocity jumps across it. The corrected gradient of the first detail above does have a curl. Only the crossing face is corrected, and the interior node's other faces keep its own value, so every projection writes a grid-scale sawtooth of vorticity of size sigma / h on the nodes beside the surface. A velocity refresh keeps that vorticity, drops the potential flow, and the re-projection writes the sawtooth again. Two inputs control and measure this (`Body_Projection_Vorticity.md` has the derivation and the tests):

```
interface.gradient_correction = face   # the default: as above
                               # cell: one shift per interior node, applied as a gradient on every face;
                               #   no curl, but D u misses zero next to nodes that end two arms
body_refresh_check = 4         # a check, not a run: four refreshes of the initial state, each put back
                               #   onto the bodies, one line of measurements each, then stop
```

With `cell`, a uniform stream past the cylinder makes no vorticity at all: |omega| stays at round-off while time stepping. That is this model's exact behaviour, since with fluid on both sides of a source sheet, potential flow solves Navier-Stokes. The wakes and shed vorticity described below were all made with `face`, by the correction's curl.

The status line gains `body_gmres` (GMRES iterations over the step's three solves), `body_un_max` and `body_un_rms` (the flow through the surface, n . (u + u_inf) over the crossings), and the plotfiles gain `body_psi` (threshold it at `body_psi <= 0` in VisIt to hide the inside). The divergence diagnostics skip the cells inside the bodies; outside them, next to a surface too, D u = 0 holds to the solver's tolerance.

### The 2D cases, and switching between them

Both use the cylinder of diameter 1 at the origin (`cylinder_2d` in `InitialVorticity.H`). A case is two compiled-in choices that go together: the active 2D function in `initialVorticity()` (`InitialVorticity.H`) and the free stream (`FreestreamVelocity.H`). Rebuild after switching; every run prints the free stream it was built with.

| case | `initialVorticity()` returns | `FreestreamVelocity.H` (2D) | inputs file |
|---|---|---|---|
| flow past the cylinder (active) | `cylinderFreestreamVorticity` | `Ux = 1.0` | `inputs_2d_cylinder_freestream` |
| a vortex dipole meets the cylinder | `dipoleCylinderVorticity` | `Ux = 0.0` | `inputs_2d_dipole_cylinder` |

```bash
cmake -B build_2d -S .. -DAMReX_SPACEDIM=2 -DAMReX_GPU_BACKEND=NONE && cmake --build build_2d -j 4
cd NSE_test && mpiexec -n 4 ./nserun inputs_2d_cylinder_freestream | tee ./Logs/log.txt
```

### Flow past the cylinder

A uniform stream, U = 1 in +x, with no vorticity at t = 0, at Re = U D / nu = 200. The first projection turns the stream into potential flow around the cylinder; all vorticity after that comes from the wall. The search domain holds the wake to t = 30 (4 D upstream, 36 D downstream, 8 D to either side), at h = 0.02 and dt = 0.005. At Re 200 the stage integrating factor reaches 5 cells, hence `n_IF = 5` and `n_ghost = 5`. A coarse look first (h = 0.04):

```bash
mpiexec -n 4 ./nserun inputs_2d_cylinder_freestream n_cell_base="1000 400" set_dt_base=0.01 n_IF=4 n_ghost=4 n_ghost_max=5
```

What to expect, from that coarse run, which stays stable to t = 30:

- **The start.** The first projection gives potential flow around the cylinder (flow through the wall 9e-4). The prediction then pushes the stream through the surface, and the flow through the wall jumps (max 1.55 near t = 0.5) before settling at an rms of about 0.05 (max about 0.2), with a spike at every velocity refresh (every 100 steps).
- **A wake, from the correction's curl.** With the default `face`, the wall sheds vorticity from the start at a steady rate: each sign's circulation in the fluid grows at about 0.28 per unit time, to 9.8 at t = 30. Two shear layers leave the cylinder's shoulders and form a closed wake; it loses its symmetry after t = 20, and by t = 30 it has rolled up into an alternating street. All of it is vorticity written by the projection's correction (see "The correction's curl" above). With `cell` no vorticity forms, and the flow stays potential flow.
- **Finer grids and refreshes.** With `face`, h = 0.005 at Re 500 blew up at t = 0.29. The support changed almost every step there, each change forced a refresh, and each refresh added another copy of the sawtooth, raising the largest flow through the wall by 0.7 to 0.9. With `cell`, refreshes change nothing; the domain manager's relative threshold then tags round-off (there is no vorticity to normalize by), so hold the domain with `support_threshold = 2` to run it.
- **Cost.** 0.14 s a step at the start and 0.9 s at t = 20 to 30 on two ranks, as the wake grows; GMRES takes 48 to 53 iterations a step. The input's h = 0.02 starts at 0.17 s a step on two ranks and has only been run for 20 steps.

### A vortex dipole meets the cylinder

A Gaussian vortex pair (Gamma = 1, half-separation b = 0.5, core 0.1, from x = -1.5) travels in +x at about Gamma / (4 pi b) = 0.16 towards the cylinder (radius b), at Re = Gamma / nu = 4000:

```bash
mpiexec -n 4 ./nserun inputs_2d_dipole_cylinder
## a coarse look first: h = 0.02 and twice the step
mpiexec -n 4 ./nserun inputs_2d_dipole_cylinder n_cell_base="400 400" set_dt_base=0.008
```

What to expect, from a coarse run (h = 0.02, dt = 0.008) that stays stable to t = 20:

- **Flow through the wall.** With `no_penetration` the smooth part is removed (rms 0.009 at t = 1.6, against 0.05 to 0.08 with `zero_gradient`). What is left is a pattern on the scale of the crossings: there are about twice as many crossings as markers, the rows are tested against the markers (Galerkin), and the viscous term, which crosses the surface, keeps feeding it at a rate proportional to invRe (with invRe = 0 it stays at the initial 1e-4). It follows the tangential velocity on the wall: `body_un_max` is near 0.09 before the dipole arrives, peaks at 0.57 as it passes the cylinder (t = 5.8), and settles near 0.1.
- **Vorticity shed at the wall, with `face`.** Each sign's circulation in the fluid grows from 1.0 to 1.7 by t = 10 (1.0 throughout without the body), and this secondary vorticity turns the dipole's vortices back from the cylinder by t = 12, as a no-slip wall would. It is vorticity written by the projection's correction (see "The correction's curl" above), not shed by the model: with fluid on both sides and no tangential condition, the model makes none.
- **With `cell`.** Each sign's circulation stays 1.000 to t = 20, nothing enters the body, and the pair splits round the cylinder and re-forms behind it (x = +1.54 at t = 20) instead of turning back: the potential flow of an impermeable cylinder, which is all this model has (`Body_Projection_Vorticity.md`, section 6.3).
- **Refining does not remove it** (with `face`). At t = 2.4, h = 0.02 and h = 0.01 shed the same vorticity into the fluid (0.0187 and 0.0188 of each sign), the vorticity inside the body does not shrink (0.071 and 0.090), and the rms flow through the wall is 0.021 and 0.023. The correction's sawtooth has a circulation that does not depend on h, which explains this. A wall that makes vorticity needs a tangential condition: the body in the momentum equation (a surface force, or jump corrections in the viscous and convective terms), which is the next step.
- **Cost.** GMRES takes about 20 iterations a solve (55 to 61 a step). The body solve dominates the step: 0.25 s against 0.015 s without the body at 400^2 on two ranks, and about 1 s a step at the input's 800^2 early on (it grows with the support). On one GPU (CUDA) the 800^2 run took about 0.45 s a step.
- **A run past t = 20.** The 800^2 run, restarted at t = 20, blew up near t = 25.3: the flow through the wall rose from 0.04 to about 0.4 near t = 21.8 and stayed there, then the prediction's divergence grew and the fields went NaN. The cause is not identified yet.

Limits: no flow through the surface and nothing else, so no vorticity of the model's own (the shedding above is the correction's, with `face`); static bodies; spheres (circles) only so far; run in 2D only, on CPUs and on one GPU (the 3D build compiles, with no 3D case yet).

## Contributing to the code

Any suggestions and bug fixes are welcome. You may reach out to the author via email (kakhil@iisc.ac.in). Alternatively, you may create a new branch and raise a pull request.

Please do not push/force push changes to main.
