// filter()'s CPU-evaluated predicates (filter_eval_mask(), R/filter.R): one
// TRUE/FALSE for every row, or a logical vector applied as a mask. A predicate
// the expression IR understands goes through gpu_filter_expr() (ops_expr.cpp).
#include "cuplyr_compat.hpp"
#include "gpu_table.hpp"
#include "r_to_column.hpp"

#include <cudf/copying.hpp>

#include <Rcpp.h>

using namespace Rcpp;

// [[Rcpp::export]]
SEXP gpu_filter_bool(SEXP xptr, bool keep_all) {
    using namespace cuplyr;

    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    cudf::table_view view = get_table_view(ptr);
    if (keep_all) {
        return xptr;
    }
    return make_gpu_table_xptr(cudf::empty_like(view));
}

// [[Rcpp::export]]
SEXP gpu_filter_mask(SEXP xptr, LogicalVector mask) {
    using namespace cuplyr;

    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    cudf::table_view view = get_table_view(ptr);

    cudf::size_type n = view.num_rows();
    if (mask.size() != n) {
        Rcpp::stop("Mask length (%d) must match table rows (%d)", mask.size(), n);
    }

    auto mask_col = logical_to_gpu(mask);
    return make_gpu_table_xptr(cuplyr::apply_retention_mask(view, mask_col->view()));
}
