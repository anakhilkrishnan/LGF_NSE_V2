#ifndef FLOWFIELD_H_
#define FLOWFIELD_H_

#include <AMReX_MultiFab.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_Geometry.H>
#include <AMReX_BCRec.H>
#include <AMReX_PhysBCFunct.H>
#include <AMReX_Math.H>
#include <AMReX_Array.H>

#include <SolverConfig.H>
#include <SpatialDiscretization.H>
#include <InitialVorticity.H>

#include <utility>

using namespace amrex;

class FlowField 
{
    private:
        amrex::Geometry globalgeom;
        
        amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> vel;
        amrex::MultiFab pres;

    public:
        FlowField(const amrex::Geometry& geom, const amrex::BoxArray& ba, const amrex::DistributionMapping& dm, const int n_comp, const int n_ghost);
        
        // copy constructors
        FlowField(const FlowField& other);
        FlowField& operator=(const FlowField& other);

        // Move constructor
        FlowField(FlowField&& other) noexcept = default;
        // Move assignment operator
        FlowField& operator=(FlowField&& other) noexcept = default;
        
        // fetch functions for private data
        const amrex::Geometry& getGeom() const { return globalgeom; }
        amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>& getVelArr() { return vel; }
        const amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>& getVelArr() const { return vel; }
        amrex::MultiFab& getVel(int idim) { return vel[idim]; }
        const amrex::MultiFab& getVel(int idim) const { return vel[idim]; }
        amrex::MultiFab& getPres() { return pres; }
        const amrex::MultiFab& getPres() const { return pres; }

        // function to enforce physical BC's and copy across ghost cells, in one shot
        void setBoundary();
        // regridding functions
        void redefine(const amrex::Geometry& new_geom, const amrex::BoxArray& new_ba, const amrex::DistributionMapping& new_dm);
};

// free functions for convenience/plotting
void fluxAverageVorticity(amrex::Array<amrex::MultiFab, N_VORT>& w0, const amrex::Geometry& geom);
amrex::Array<amrex::MultiFab, N_VORT> computeVorticity(const FlowField& state);
amrex::MultiFab computeTagVorticity(const FlowField& state);
amrex::MultiFab computeDivNonLinearTerm(const FlowField& state, amrex::Real time);
void computeDivU(amrex::MultiFab& output_divU, const FlowField& input_state);
amrex::MultiFab computePlotDivU(const FlowField& state);
amrex::Real computeDivUMaxNorm(const FlowField&, const amrex::BoxArray* restrict_ba = nullptr,
                               const amrex::MultiFab* cell_mask = nullptr);


#endif