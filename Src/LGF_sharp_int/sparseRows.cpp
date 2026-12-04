#include <AMReX_GpuLaunch.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_Math.H>

#include <SparseRows.H>

SparseRows::SparseRows(int n_col_in, amrex::Vector<int> row_start_in, amrex::Vector<int> column_in,
                       amrex::Vector<amrex::Real> value_in)
    : n_row(static_cast<int>(row_start_in.size()) - 1),
      n_col(n_col_in),
      h_row_start(std::move(row_start_in)),
      h_column(std::move(column_in)),
      h_value(std::move(value_in))
{
    AMREX_ALWAYS_ASSERT(n_row >= 0 && h_column.size() == h_value.size()
                        && h_row_start.back() == static_cast<int>(h_column.size()));

    d_row_start.resize(h_row_start.size());
    d_column.resize(h_column.size());
    d_value.resize(h_value.size());
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, h_row_start.begin(), h_row_start.end(), d_row_start.begin());
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, h_column.begin(), h_column.end(), d_column.begin());
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, h_value.begin(), h_value.end(), d_value.begin());
    amrex::Gpu::streamSynchronize();
}

void SparseRows::apply(const amrex::Real* x, amrex::Real* y) const
{
    const int* row_start = d_row_start.dataPtr();
    const int* column = d_column.dataPtr();
    const amrex::Real* value = d_value.dataPtr();

    amrex::ParallelFor(n_row, [=] AMREX_GPU_DEVICE (int r) noexcept
    {
        amrex::Real sum = 0.0;
        for (int j = row_start[r]; j < row_start[r + 1]; ++j) { sum += value[j] * x[column[j]]; }
        y[r] = sum;
    });
}

void SparseRows::applyAdd(const amrex::Real* x, amrex::Real* y, amrex::Real a) const
{
    const int* row_start = d_row_start.dataPtr();
    const int* column = d_column.dataPtr();
    const amrex::Real* value = d_value.dataPtr();

    amrex::ParallelFor(n_row, [=] AMREX_GPU_DEVICE (int r) noexcept
    {
        amrex::Real sum = 0.0;
        for (int j = row_start[r]; j < row_start[r + 1]; ++j) { sum += value[j] * x[column[j]]; }
        y[r] += a * sum;
    });
}

SparseRows SparseRows::transpose() const
{
    // count the entries of each column, then place them; rows of the transpose keep the order of
    // the rows they came from, so the result does not depend on anything but the input
    amrex::Vector<int> t_row_start(n_col + 1, 0);
    for (int c : h_column) { ++t_row_start[c + 1]; }
    for (int c = 0; c < n_col; ++c) { t_row_start[c + 1] += t_row_start[c]; }

    amrex::Vector<int> fill = t_row_start;
    amrex::Vector<int> t_column(h_column.size());
    amrex::Vector<amrex::Real> t_value(h_value.size());
    for (int r = 0; r < n_row; ++r)
    {
        for (int j = h_row_start[r]; j < h_row_start[r + 1]; ++j)
        {
            const int slot = fill[h_column[j]]++;
            t_column[slot] = r;
            t_value[slot] = h_value[j];
        }
    }

    return SparseRows(n_row, std::move(t_row_start), std::move(t_column), std::move(t_value));
}

amrex::Real SparseRows::normInf() const
{
    amrex::Real norm = 0.0;
    for (int r = 0; r < n_row; ++r)
    {
        amrex::Real sum = 0.0;
        for (int j = h_row_start[r]; j < h_row_start[r + 1]; ++j) { sum += amrex::Math::abs(h_value[j]); }
        norm = amrex::max(norm, sum);
    }
    return norm;
}
