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
| `Src/NSE_core` | the NSE solver library |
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

## Contributing to the code

Any suggestions and bug fixes are welcome. You may reach out to the author via email (kakhil@iisc.ac.in). Alternatively, you may create a new branch and raise a pull request.

Please do not push/force push changes to main.
