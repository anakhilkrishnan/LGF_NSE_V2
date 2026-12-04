#ifndef SHARPINTERFACEUTILS_H_
#define SHARPINTERFACEUTILS_H_

#include <AMReX_BoxArray.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>

// small layout and communication helpers shared by the sharp-interface classes

// the boxes of mf's layout holding a nonzero value in components scomp ... scomp + ncomp - 1
// of their valid cells, in layout order, on every rank
amrex::BoxArray nonzeroBoxes(const amrex::MultiFab& mf, int scomp, int ncomp);

// the boxes of layout_ba that meet a or b, in layout order
amrex::BoxArray layoutUnion(const amrex::BoxArray& layout_ba, const amrex::BoxArray& a, const amrex::BoxArray& b);

// values (a device vector, every rank holding its own share and zeros elsewhere) summed over the
// ranks, in place; afterwards every rank holds the same sums
void sumOverRanks(amrex::Gpu::DeviceVector<amrex::Real>& values);

// rank 0's value of a scalar on every rank. Device reductions may round differently from rank to
// rank; anything that steers control flow (GMRES's dot products) must agree exactly
amrex::Real agreeOverRanks(amrex::Real value);

#endif
