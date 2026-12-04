#include <AMReX_GpuContainers.H>
#include <AMReX_ParallelDescriptor.H>

#include <SharpInterfaceUtils.H>

amrex::BoxArray nonzeroBoxes(const amrex::MultiFab& mf, int scomp, int ncomp)
{
    const amrex::BoxArray& layout_ba = mf.boxArray();
    amrex::Vector<int> is_nonzero(layout_ba.size(), 0);

    for (amrex::MFIter mfi(mf); mfi.isValid(); ++mfi)
    {
        for (int comp = scomp; comp < scomp + ncomp; ++comp)
        {
            if (mf[mfi].maxabs<amrex::RunOn::Device>(mfi.validbox(), comp) > 0.0) { is_nonzero[mfi.index()] = 1; }
        }
    }
    amrex::ParallelDescriptor::ReduceIntMax(is_nonzero.data(), static_cast<int>(is_nonzero.size()));

    amrex::BoxList boxes;
    for (int b = 0; b < static_cast<int>(layout_ba.size()); ++b)
    {
        if (is_nonzero[b] != 0) { boxes.push_back(amrex::enclosedCells(layout_ba[b])); }
    }
    return amrex::BoxArray(std::move(boxes));
}

amrex::BoxArray layoutUnion(const amrex::BoxArray& layout_ba, const amrex::BoxArray& a, const amrex::BoxArray& b)
{
    amrex::BoxList boxes;
    for (int q = 0; q < static_cast<int>(layout_ba.size()); ++q)
    {
        const amrex::Box bx = layout_ba[q];
        if ((!a.empty() && a.intersects(bx)) || (!b.empty() && b.intersects(bx))) { boxes.push_back(bx); }
    }
    return amrex::BoxArray(std::move(boxes));
}

void sumOverRanks(amrex::Gpu::DeviceVector<amrex::Real>& values)
{
    const int n = static_cast<int>(values.size());
    if (n == 0 || amrex::ParallelDescriptor::NProcs() == 1) { return; }

#ifdef AMREX_USE_GPU
    amrex::Vector<amrex::Real> host(n);
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, values.begin(), values.end(), host.begin());
    amrex::ParallelDescriptor::ReduceRealSum(host.data(), n);
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, host.begin(), host.end(), values.begin());
#else
    amrex::ParallelDescriptor::ReduceRealSum(values.dataPtr(), n);
#endif
}

amrex::Real agreeOverRanks(amrex::Real value)
{
    amrex::ParallelDescriptor::Bcast(&value, 1, 0);
    return value;
}
