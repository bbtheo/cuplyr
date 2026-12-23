// distinct(): cudf::stable_distinct() with KEEP_FIRST keeps the first row of
// each key in input order, and EQUAL/ALL_EQUAL collapse NA rows, and NaN rows,
// to one each: dplyr's contract. The key is the full dedup key (group columns
// first) and every input column comes back; R/distinct.R projects afterwards.

#include "gpu_table.hpp"
#include "sorted_path.hpp"

#include <cudf/stream_compaction.hpp>

#include <vector>

#include <Rcpp.h>

using namespace Rcpp;

// [[Rcpp::export]]
SEXP gpu_distinct(SEXP xptr, IntegerVector key_indices) {
    using namespace cuplyr;

    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    cudf::table_view view = get_table_view(ptr);

    if (key_indices.size() == 0) {
        Rcpp::stop("distinct() requires at least one key column");
    }

    std::vector<cudf::size_type> keys;
    keys.reserve(key_indices.size());
    for (int idx : key_indices) {
        if (idx < 0 || idx >= view.num_columns()) {
            Rcpp::stop("Key column index out of bounds: %d (table has %d columns)",
                       idx, view.num_columns());
        }
        keys.push_back(idx);
    }

    // Key rows already ascending (NA last) put equal key tuples next to each
    // other, so the first row of each run is dplyr's first occurrence, in input
    // order. Not for string keys: cudf::unique() measured slower there.
    if (sorted_path::check_ascending(sorted_path::Route::Distinct, view.select(keys))) {
        sorted_path::hit(sorted_path::Site::Distinct);
        return make_gpu_table_xptr(cudf::unique(
            view, keys, cudf::duplicate_keep_option::KEEP_FIRST, cudf::null_equality::EQUAL));
    }

    return make_gpu_table_xptr(cudf::stable_distinct(
        view, keys, cudf::duplicate_keep_option::KEEP_FIRST, cudf::null_equality::EQUAL,
        cudf::nan_equality::ALL_EQUAL));
}
