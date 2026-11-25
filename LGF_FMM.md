# Lattice Green's function fast multipole method (LGF-FMM) in AMReX

Claude, Akhil\
November 2026\
Indian Institute of Science

## Overview

`LGFFastMultipole` evaluates the unbounded discrete Poisson solution

$$u(\mathbf{n}) = h^2 \sum_{\mathbf{m}} G(\mathbf{n}-\mathbf{m})\, f(\mathbf{m}),$$

where $G$ is the lattice Green's function (LGF) of the $(2d+1)$-point Laplacian $L_h$, so that $L_h u = f$ on the infinite lattice. It is one of the three backends behind `LGFPoissonSolver`, selected with `lgf.solver = fmm`; the others are `fft` (`LGFOpenBC`, one zero-padded FFT convolution over the bounding box) and `direct` (`DirectSumLGF`, $O(N^2)$, for checks).

The method is the kernel-independent, interpolation-based FMM of Liska & Colonius (2014), with the tree laid out as in IBLGF-AMR: every tree node is a block of regularly spaced nodes, so every translation is a block-wise FFT convolution. Its cost is $O(N)$ in the number of active points and does not depend on the shape of the active region, whereas the FFT backend pays for the bounding box. The implementation is single-resolution.

## Code Structure

The code is split into 3 files, all in `Src/LGF_core/fmm/`:

1. `LGFFastMultipole.H` : class definition, the per-level data (`fmm_detail::Level`), the design notes and all dependencies.
2. `LGFFastMultipole.cpp` : construction, tree building, source plan (masks, interaction lists, halo layout), kernel spectra, the upward and downward transfers, the level interactions and the solve driver.
3. `fastMultipoleKernel.H` : the device kernels (LGF evaluation, kernel and source padding, spectral sums, the 1D regularization and interpolation line kernels) and the tag structs that batch them into single launches.

It also uses:

1. `LGFKernels.H` and `directSum/directSumKernel.H` for $G$: the lookup table near the origin and the asymptotic expansion beyond it, shared with the other backends.
2. `amrex::FFT::LocalR2C` for the block FFTs.
3. `LGFSolverFactory.{H,cpp}`, which builds the solver from the `lgf.*` inputs.

It is exercised by the test bench in `Src/LGF_test` (`lgfpoisson`).

## Algorithm

### Notation

1. $B$: block size, lattice points per level-0 block and direction (`lgf.fmm_block_size`).
2. $N_n = B + 1$: nodes per interval and direction (`n_node`).
3. $p$: interpolation order, nodes per 1D interpolation stencil (`lgf.fmm_n_interp`).
4. $l = 0, \dots, L$: tree levels, $0$ being the finest.

### Tree

1. Level 0 cuts index space into cubes of $B^d$ lattice points, anchored at index 0, and keeps every cube that holds a target point (the layout, its $\mathrm{hi}+1$ planes, and `n_ghost_max` ghost cells).
2. Level $l+1$ groups the cubes of level $l$ $2\times2\times2$: the parent of the interval with block index $\mathbf{b}$ is $\lfloor \mathbf{b}/2 \rfloor$. An interval on level $l$ spans $2^l B$ lattice points.
3. An interval holds $N_n$ nodes per direction, spaced $2^l$ lattice points apart. The extra node is the first node of the next interval (the one-point overlap of Liska & Colonius), so a parent's nodes are every other node of its children, end points included, and no child node is ever extrapolated.
4. On level 0 the nodes are the lattice points themselves. The overlap node there carries no source, since that lattice point belongs to the next block, and its computed field is discarded.
5. The tree stops at the first level whose parents all fit in a $2\times2\times2$ window. At that level every pair still separated is in each other's interaction list.

### Interaction lists

1. For a target interval $T$, the window $W(T)$ is the set of children of the neighbours of $T$'s parent: at most $6^d$ intervals, at block offsets between $-3$ and $+3$ in each direction.
2. The near set $N(T)$ is the part of $W(T)$ at offsets $|o_i| \le 1$ ($3^d$ intervals, $T$ included). The interaction list is $I(T) = W(T)\setminus N(T)$, at most $189$ intervals in 3D.
3. On level 0, $T$ interacts with every source interval in $W(T)$, near or not, through the exact LGF.
4. On levels $l \ge 1$, $T$ interacts only with $I(T)$; near pairs are left to their children.
5. Every pair of level-0 blocks is therefore handled exactly once: on level 0 if they are within each other's windows, otherwise on the unique level where their ancestors first appear in each other's interaction lists.

### Transfers between levels

1. One 1D operator $P$ gives a child's $N_n$ nodes from its parent's. Child node $q$ of the child with parity $c \in \{0,1\}$ sits at $x = cB + q$ child spacings from the parent's first node, and parent node $j$ sits at $x = 2j$.
   1. Even $x$: the child node coincides with parent node $x/2$; weight 1.
   2. Odd $x$: Lagrange interpolation through the $p$ nearest parent nodes, the stencil shifted inwards next to the ends of the interval. The weights are computed once, in `long double`.
2. Upward (regularization): $s_{l+1} = \sum_{\text{children}} (P\otimes P\otimes P)^T s_l$, the transpose of interpolation. On level 0 the children contribute their $B$ lattice points; on higher levels all $N_n$ nodes, since a shared node carries mass from both children.
3. Downward (interpolation): $t_l \mathrel{+}= (P\otimes P\otimes P)\, t_{l+1}$.
4. Both are applied one direction at a time, in place.

### Level interactions as convolutions

1. For a target $T$ and source $S$ on level $l$ at block offset $\mathbf{o}$, with node indices $\mathbf{m}_T, \mathbf{m}_S \in [0, N_n)^d$:
$$t_T(\mathbf{m}_T) \mathrel{+}= h^2 \sum_{\mathbf{m}_S} G\big(2^l(B\mathbf{o} + \mathbf{m}_T - \mathbf{m}_S)\big)\, s_S(\mathbf{m}_S).$$
   This is a linear convolution of $N_n^d$ arrays with the kernel $K_{\mathbf{o}}(\mathbf{m}) = G\big(2^l(B\mathbf{o}+\mathbf{m})\big)$, $\mathbf{m} \in [-(N_n-1), N_n-1]^d$: the exact LGF sampled at the level's node positions.
2. The arrays are zero-padded to $n_{fft} \ge 2N_n - 1$ points per direction, rounded up to a product of 2, 3 and 5. Each source interval is transformed once per level, each target sums its sources in Fourier space and is transformed back once:
$$\hat t_T = \sum_{S} \hat s_S \cdot \hat K_{\mathbf{o}(T,S)}.$$
3. $G$ is even in each coordinate, so $K_{\mathbf{o}}(\mathbf{m}) = K_{|\mathbf{o}|}(\boldsymbol{\sigma}\mathbf{m})$ with $\sigma_i = \mathrm{sign}(o_i)$, and $\hat K_{\mathbf{o}}(\mathbf{k}) = \hat K_{|\mathbf{o}|}(\boldsymbol{\sigma}\mathbf{k})$. Only kernels for non-negative offsets are stored, at most $4^d$ per level, and a reflected offset reads the same spectrum at a reflected wavenumber. $x$ is the half-stored direction, so its reflection uses $\hat K(-k_x, k_y, k_z) = \overline{\hat K(k_x, -k_y, -k_z)}$.
4. $G$ is evaluated through the lookup table for $\max_i |n_i| <$ `n_lookup` and through its asymptotic expansion beyond, exactly as in the other backends. Large offsets on the upper levels bypass `computeLGF()`, whose integer arithmetic would overflow there.

### One solve

1. Copy in: source $\to s_0$, zeroed outside the support $\mathrm{convert}(\texttt{tag\_ba}, \text{type})$.
2. Upward pass: $s_{l+1}$ from $s_l$, $l = 0, \dots, L-1$.
3. Downward pass, from $l = L$ to $0$: $t_l = $ interpolation of $t_{l+1}$ (zero on the top level), plus the level's convolutions.
4. Copy out: $t_0 \to$ target, ghost cells included.

### Accuracy

1. The only approximation is the interpolation of the far field. Everything a level-0 window reaches is exact to round-off.
2. Two intervals interact through interpolation only when they are at least one interval apart, so the far field varies about as much across an interval at any block size. The error falls like $N_n^{-p}$: doubling $B$ cuts it by about $2^p \approx 1000$, at about the same cost per point (8× fewer blocks, each FFT about 8× larger).
3. $p = 10$ is the practical limit. Lagrange interpolation on equispaced nodes becomes unstable beyond it: at $320^3$ with $B = 32$, the residual of `shell` rose from $1.1\times10^{-10}$ ($p = 10$) to $1.7\times10^{-9}$, $1.6\times10^{-7}$ and $1.4\times10^{-4}$ for $p = 12, 14, 16$.
4. The residual $\max|f_{tag} - L_h u| / \max|f_{tag}|$ is the interpolation error seen through $L_h$, magnified by up to about $4d/h^2$, most at block edges. It matters directly: the discretization is mimetic, $L_h = D\,G$, so the residual of the pressure solve is the divergence of the projected velocity, point for point.

## Implementation notes

### Inputs to the solver

1. `lgf.solver = fmm`.
2. `lgf.fmm_block_size` ($B$, default 16, at least 4, at most 64): accuracy at little cost per solve. 32 is recommended; see Verification.
3. `lgf.fmm_n_interp` ($p$, default 10, capped at $N_n$): leave at 10.
4. `n_lookup` and `n_ghost_max`, from the caller, as for the other backends.
5. Grid spacing must be the same in every direction ($h^2$ is taken from `dx[0]`), as for `LGFOpenBC`.

### Data handling

1. Each level is a `fmm_detail::Level`:
   1. `blk_ba`: one unit box per interval, in block-index space, so parents, neighbours and interaction lists are plain `BoxArray::intersections()` queries.
   2. `node_ba`: the data boxes, `blk_ba` refined by $B$ on level 0 and by $N_n$ above.
   3. `src`, `tar`: the regularized sources and the computed field. Level 0's `tar` has one ghost cell, so the overlap node has a slot during the transfers.
   4. `aux`: the level's data on its parents' `DistributionMapping`, the only transfer scratch.
   5. The source plan: `src_mask`, `slot_idx`, the interaction lists in CSR form (`pair_ptr`, `pair_slot`, `pair_code`), and `halo`.
2. Level-0 blocks are listed with $x$ running fastest, so consecutive blocks are neighbours.
3. Ownership:
   1. A level-0 block lives on the rank owning the layout box it overlaps most, so copying in and out stays mostly on-rank.
   2. A parent lives with its first child.

### All index types

1. $G$ depends on index differences only, so the solve never looks at the index type: lattice point $(i,j,k)$ of any type belongs to the level-0 block containing index $(i,j,k)$. The $\mathrm{hi}+1$ planes of staggered directions and the ghost cells are simply more target points.
2. `src[0]` and `tar[0]` are aliased by header-only MultiFabs carrying the caller's index type, one pair per type, kept until the next regrid. AMReX copies directly between the caller's MultiFabs and the tree. There are no retyped scratch copies, and the source needs no ghost cells.
3. The layout follows `LGFPoissonSolver`'s contract: one cell-centred BoxArray, `convert()`ed per type, with $\mathrm{convert}(\texttt{tag\_ba}, \text{type})$ as the support. Layouts built from typed boxes, and tag boxes already of the source's type, are accepted too. Consistency is checked through `canonicalBoxArray()`, which agrees for every MultiFab built from the same layout.
4. The source plan is shared by all index types, so it includes every block touching the support under any type. Blocks that hold no source under the type at hand are flagged per solve (`src_live`) and skipped.

### What is cached, and when it is rebuilt

1. Interpolation weights: at construction.
2. Tree: at the first solve (it needs the caller's `DistributionMapping`), after `regridOnto()`, or when the source's `DistributionMapping` changes.
3. Source plan (masks, interaction lists, halo layout): whenever `tag_ba` differs from the last solve's.
4. Kernel spectra: lazily, per (level, $|\mathbf{o}|$), when an interaction list first needs one. They depend only on $B$, $p$ and `n_lookup`, so they survive every regrid.
5. Typed views: per index type, until the next regrid.

### Parallel communication

1. Copy in and out: `ParallelCopy` between the caller's layout and the typed views.
2. Upward: `aux` ← `src` (children to their parent's rank), then the in-place passes write into the parent.
3. Downward: the passes read the parent and write `aux`, then `tar` ← `aux`. When parent and child share a rank, the passes write `tar` directly.
4. Level interactions: source intervals owned by other ranks are pulled in real space into `halo` ($N_n^d$ reals rather than their spectra) and transformed locally. The halo layout is gathered with `AllGatherBoxes`, each rank owning the boxes it asked for.
5. Nothing collective sits on a path some ranks can skip. `FabArray::ok()` is collective, so the code tests `isDefined()` instead; using `ok()` there deadlocked runs in which some rank had no targets on a level.

### GPU implementation

1. All per-point work runs in `ParallelFor`, with tag structs batching many boxes into one launch. The device kernels live in `fastMultipoleKernel.H`.
2. The `LocalR2C` plan is bound to two fixed work arrays (`pad_work`, `spec_work`), so every block transform goes through them, one at a time: one forward FFT per source interval and level, one inverse per target.
3. Spectral sums are batched: `n_batch` targets per launch (64 on GPU, 8 on CPU), one thread per $x$-line of a target's spectrum, looping over its interaction list. Lines are contiguous in both the source and kernel spectra whatever the reflection.
4. The last direction of the upward pass adds children into their shared parent with atomics, so the summation order, and hence the last few bits, vary from run to run. This is the source of the $10^{-14}$ drift between repeated solves on GPU (exactly 0 on CPU).

### Memory

1. Per level-0 block: `src` $B^d$, `tar` and `aux` $(B+2)^d$ reals. The upper levels add about $1/(2^d-1)$ of that.
2. Per source interval within reach of a rank, while its level is being convolved: one spectrum of $(n_{fft}/2+1)\,n_{fft}^{d-1}$ complex values. This is the largest term, about $96$ bytes per source point.
3. Kernel spectra, replicated on every rank: at most $4^d$ per level.

| $B$ | $n_{fft}$ | one spectrum | kernel spectra per level (max) |
|---|---|---|---|
| 16 | 36 | 0.39 MB | 25 MB |
| 32 | 72 | 3.07 MB | 196 MB |
| 64 | 135 | 19.8 MB | 1.27 GB |

4. Measured peaks per GPU at $1024^3$: 4.6–5.1 GB ($B = 16$, 8 V100s); 4.7–7.0 GB ($B = 32$, 12 V100s).

### Verification

1. Against `LGFOpenBC` with random sources, on CPU, in 2D and 3D, on 1 to 4 MPI ranks, for all index types and for box, staircase and sparse layouts, including regrids: relative max-norm error $10^{-12}$–$3\times10^{-10}$ for $B = 16$, $2\times10^{-8}$–$2\times10^{-7}$ for $B = 8$, and round-off wherever a level-0 window covers the whole problem. On the test bench's cases, `DirectSumLGF` and `LGFOpenBC` agree to round-off for cell and nodal data.
2. NSE solver, three-ring case on a coarse grid: `lgf.solver = fmm` against `fft` gives identical velocity and pressure plotfiles and vorticity within $3\times10^{-14}$, serially and on 2 ranks. A deliberately coarse FMM ($B = 8$, $p = 4$) raised the velocity-refresh error to about $10^{-3}$ and made the support grow every step, so the FMM error must stay well below `support_threshold`.
3. Test suite on V100 GPUs (cell data, snug layouts, `max_grid_size` $= n/16$):

| quantity | $B = 16$ (8 GPUs) | $B = 32$ (12 GPUs) |
|---|---|---|
| error vs FFT, $384^3$ | $1.1$–$2.8\times10^{-10}$ | $5\times10^{-14}$–$2.3\times10^{-13}$ |
| residual, $384^3$ | $6\times10^{-10}$–$1.2\times10^{-7}$ | $2.8\times10^{-13}$–$1.7\times10^{-10}$ |
| residual, $1024^3$ | $8.8\times10^{-9}$–$3.0\times10^{-7}$ | $4.8\times10^{-12}$–$2.1\times10^{-9}$ |
| drift between repeats | $10^{-15}$–$10^{-13}$ | $10^{-15}$–$10^{-13}$ |

   The FFT's residual is $7\times10^{-14}$–$1.3\times10^{-11}$ at the same sizes. With $B = 32$, all cases except `ring` and `shell` meet `tol_residual` $= 10^{-10}$ up to $1024^3$. The largest residuals are on the cases with the most interpolated far field (`shell`, `ring`), and they grow with $n$.
4. Repeat-solve time on 12 V100s ($B = 32$, against `fft`):
   1. On compact layouts the FFT is 1.2–3.4× faster.
   2. On the sparse `distant_pair` the FMM is 7–14× faster, and the FFT runs out of memory from $768^3$ on.
   3. FMM setup is 8–20% of the first solve; the FFT's is 86–99%, dominated by building its Green's function. The first case of each run is excluded: it also carries one-off GPU start-up.

### Choosing the parameters

1. Use $B = 32$. Against 16, it lowers the residual 100–10,000× at about the same repeat cost.
2. $B = 64$ lowers the `shell` residual a further 10× at $320^3$ (to $1.1\times10^{-11}$) and was faster on CPU. On 16 GB GPUs, however, its kernel spectra (up to 1.27 GB per level, on every rank) leave little room; see the last item under Yet to be implemented.
3. Keep $p = 10$.
4. Compare against the FFT with `reference_solver = fft` at a size the FFT fits, and judge the mimetic requirement by the residual.

### Yet to be implemented

1. Multi-resolution (AMR) solves: the composite-grid AMR-LGF of Dorschner et al. (2020) and Yu (2021), per-level FMMs coupled by interpolation and a correction source.
2. Batched block FFTs on GPU: transforms currently run one block at a time.
3. Load balancing by FMM work: ownership follows the layout's boxes, which left a 2.4× spread of memory, and of time, across GPUs at $768^3$.
4. Kernel spectra folded by axis permutations as well as reflections, cutting $4^d$ per level to about 20 in 3D. This would make $B = 64$ affordable on 16 GB GPUs.
5. Several components per solve (for instance the three vorticity components), sharing the source plan and kernel spectra in one pass.
6. Anisotropic grid spacing.

## References

1. S. Liska and T. Colonius, A parallel fast multipole method for elliptic difference equations, J. Comput. Phys. 278 (2014) 76–91.
2. S. Liska, Fast lattice Green's function methods for viscous incompressible flows on unbounded domains, PhD thesis, California Institute of Technology (2016), Chapter 2.
3. B. Dorschner, K. Yu, G. Mengaldo and T. Colonius, A fast multi-resolution lattice Green's function method for elliptic difference equations, J. Comput. Phys. 407 (2020) 109270.
4. K. Yu, Multi-resolution lattice Green's function method for high Reynolds number external flows, PhD thesis, California Institute of Technology (2021).
5. IBLGF-AMR, https://github.com/ComputationalFlowPhysics/IBLGF-AMR