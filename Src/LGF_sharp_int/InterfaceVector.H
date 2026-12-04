#ifndef INTERFACEVECTOR_H_
#define INTERFACEVECTOR_H_

#include <AMReX_GpuContainers.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_REAL.H>
#include <AMReX_Reduce.H>

#include <cmath>

#include <SharpInterfaceUtils.H>

// the unknowns of the solve for sigma (sigma at the markers, then the 2D far-field constant when
// it is unknown), as GMRES sees them: a device vector that every rank holds whole. The surface
// carries far fewer unknowns than the lattice has nodes, so replicating them costs nothing next
// to a volume solve and keeps GMRES free of communication
class InterfaceVector
{
    private:

        amrex::Gpu::DeviceVector<amrex::Real> values;

    public:

        InterfaceVector() = default;
        explicit InterfaceVector(int n) : values(n, 0.0) {}

        int size() const { return static_cast<int>(values.size()); }
        amrex::Real* data() { return values.dataPtr(); }
        const amrex::Real* data() const { return values.dataPtr(); }
        amrex::Gpu::DeviceVector<amrex::Real>& deviceVector() { return values; }
        const amrex::Gpu::DeviceVector<amrex::Real>& deviceVector() const { return values; }
};

// the vector operations amrex::GMRES asks of its operator class, on InterfaceVector. The
// operator (SharpInterfacePoisson.H) adds apply(), precond() and the vector factories
class InterfaceVectorOperations
{
    public:

        using RT = amrex::Real;

        static void assign(InterfaceVector& lhs, const InterfaceVector& rhs)
        {
            linComb(lhs, 1.0, rhs, 0.0, rhs);
        }

        static RT dotProduct(const InterfaceVector& v1, const InterfaceVector& v2)
        {
            const amrex::Real* a = v1.data();
            const amrex::Real* b = v2.data();
            const amrex::Real dot = amrex::Reduce::Sum<amrex::Real>(v1.size(),
                [=] AMREX_GPU_DEVICE (int i) noexcept { return a[i] * b[i]; });
            return agreeOverRanks(dot);
        }

        static RT norm2(const InterfaceVector& v)
        {
            return std::sqrt(dotProduct(v, v));
        }

        static void increment(InterfaceVector& lhs, const InterfaceVector& rhs, RT a)
        {
            amrex::Real* y = lhs.data();
            const amrex::Real* x = rhs.data();
            amrex::ParallelFor(lhs.size(), [=] AMREX_GPU_DEVICE (int i) noexcept { y[i] += a * x[i]; });
        }

        static void linComb(InterfaceVector& lhs, RT a, const InterfaceVector& rhs_a, RT b, const InterfaceVector& rhs_b)
        {
            amrex::Real* y = lhs.data();
            const amrex::Real* xa = rhs_a.data();
            const amrex::Real* xb = rhs_b.data();
            amrex::ParallelFor(lhs.size(), [=] AMREX_GPU_DEVICE (int i) noexcept { y[i] = a * xa[i] + b * xb[i]; });
        }

        static void scale(InterfaceVector& v, RT fac)
        {
            amrex::Real* y = v.data();
            amrex::ParallelFor(v.size(), [=] AMREX_GPU_DEVICE (int i) noexcept { y[i] *= fac; });
        }

        static void setToZero(InterfaceVector& v)
        {
            amrex::Real* y = v.data();
            amrex::ParallelFor(v.size(), [=] AMREX_GPU_DEVICE (int i) noexcept { y[i] = 0.0; });
        }
};

#endif
