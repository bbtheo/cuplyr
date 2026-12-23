#include "gpu_table.hpp"

#include <vector>

#include <Rcpp.h>

using namespace Rcpp;

// [[Rcpp::export]]
SEXP gpu_select(SEXP xptr, IntegerVector col_indices) {
    using namespace cuplyr;

    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    get_gpu_table(ptr);  // an error for a released table, even when no column is asked for

    // The selected columns are shared: select allocates nothing.
    std::vector<SharedColumn> columns;
    for (int idx : col_indices) {
        columns.push_back(get_shared_column(ptr, idx));
    }
    return make_gpu_table_xptr(std::move(columns));
}
