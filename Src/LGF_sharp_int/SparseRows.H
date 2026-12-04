#ifndef SPARSEROWS_H_
#define SPARSEROWS_H_

#include <AMReX_GpuContainers.H>
#include <AMReX_REAL.H>
#include <AMReX_Vector.H>

// a sparse matrix in compressed sparse rows, replicated on every rank: built on the host, applied
// on the device. The fits between markers and crossings (InterfaceGeometry.H) are of this kind,
// and small next to the lattice: a few entries per row, one row per crossing or marker
class SparseRows
{
    private:

        int n_row = 0;
        int n_col = 0;

        // host copy, kept for the transpose and for diagnostics
        amrex::Vector<int> h_row_start;
        amrex::Vector<int> h_column;
        amrex::Vector<amrex::Real> h_value;

        amrex::Gpu::DeviceVector<int> d_row_start;
        amrex::Gpu::DeviceVector<int> d_column;
        amrex::Gpu::DeviceVector<amrex::Real> d_value;

    public:

        SparseRows() = default;

        // rows given on the host: row_start has n_row + 1 entries, row r holds the entries
        // row_start[r] ... row_start[r + 1] - 1 of column and value
        SparseRows(int n_col_in, amrex::Vector<int> row_start_in, amrex::Vector<int> column_in,
                   amrex::Vector<amrex::Real> value_in);

        // getter functions
        int nRow() const { return n_row; }
        int nCol() const { return n_col; }
        const amrex::Vector<int>& hostRowStart() const { return h_row_start; }
        const amrex::Vector<int>& hostColumn() const { return h_column; }
        const amrex::Vector<amrex::Real>& hostValue() const { return h_value; }

        // y = A x, both device pointers: x of length nCol(), y of length nRow()
        void apply(const amrex::Real* x, amrex::Real* y) const;

        // y += a * A x
        void applyAdd(const amrex::Real* x, amrex::Real* y, amrex::Real a) const;

        // the transpose, built on the host
        SparseRows transpose() const;

        // largest sum of |entries| over the rows: the infinity norm
        amrex::Real normInf() const;
};

#endif
