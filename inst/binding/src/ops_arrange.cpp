#include "gpu_table.hpp"
#include "ops_common.hpp"
#include "sorted_path.hpp"
#include "text_rank.hpp"

#include <cudf/sorting.hpp>

#include <vector>

#include <Rcpp.h>

using namespace Rcpp;

// [[Rcpp::export]]
SEXP gpu_arrange(SEXP xptr, IntegerVector col_indices, LogicalVector descending) {
    using namespace cuplyr;

    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    cudf::table_view view = get_table_view(ptr);

    int num_keys = col_indices.size();

    if (descending.size() != num_keys) {
        Rcpp::stop("descending length (%d) must match col_indices length (%d)",
                   descending.size(), num_keys);
    }

    if (num_keys == 0) {
        return make_gpu_table_xptr(std::make_unique<cudf::table>(view));
    }

    for (int i = 0; i < num_keys; ++i) {
        if (col_indices[i] < 0 || col_indices[i] >= view.num_columns()) {
            Rcpp::stop("Sort column index out of bounds: %d (table has %d columns)",
                       col_indices[i], view.num_columns());
        }
        if (LogicalVector::is_na(descending[i])) {
            Rcpp::stop("NA values not allowed in descending specification");
        }
    }

    // A floating NaN sorts as NA (vctrs ties the two, both last in either
    // direction); cudf orders it above +Inf. Only the sort key is nulled, the
    // gather below takes the original rows. An ascending key without nulls needs
    // no nulling: the stable sort already puts its NaN rows last, in order. In a
    // descending key NaN would sort first, and beside nulls it would not tie.
    std::vector<cudf::column_view> key_views;
    std::vector<std::unique_ptr<cudf::column>> nan_nulled_keys;
    key_views.reserve(num_keys);
    for (int i = 0; i < num_keys; ++i) {
        cudf::column_view key = view.column(col_indices[i]);
        const bool nan_sorts_last = !descending[i] && key.null_count() == 0;
        if (auto nulled = nan_sorts_last ? nullptr : nan_nulled_copy(key)) {
            nan_nulled_keys.push_back(std::move(nulled));
            key = nan_nulled_keys.back()->view();
        }
        key_views.push_back(key);
    }
    cudf::table_view keys_table(key_views);

    // dplyr puts NA last in both directions. cudf's null_order is relative to
    // the column's order (AFTER = nulls compare largest), so it flips with it.
    std::vector<cudf::order> column_order;
    std::vector<cudf::null_order> null_precedence;
    column_order.reserve(num_keys);
    null_precedence.reserve(num_keys);

    for (int i = 0; i < num_keys; ++i) {
        column_order.push_back(
            descending[i] ? cudf::order::DESCENDING : cudf::order::ASCENDING
        );
        null_precedence.push_back(
            descending[i] ? cudf::null_order::BEFORE : cudf::null_order::AFTER
        );
    }

    // Rows already in this order make the stable permutation the identity, for
    // every key type: return the input columns, shared.
    if (sorted_path::check_arrange(keys_table, column_order, null_precedence)) {
        sorted_path::hit(sorted_path::Site::Arrange);
        return share_table(ptr);
    }

    // Repeated text sorts by the INT32 rank of its string (text_rank.hpp): same order, same
    // ties. After the sorted check, which saw the strings: a sorted table encodes nothing.
    // The gather below takes the original rows. (A key that is not text, or not worth
    // ranking, stays as it is.) The ranks and the keys that view them live in this block
    // only: nothing reads them after the sort, and they are not alive through the gather.
    std::unique_ptr<cudf::column> sort_indices;
    {
        std::vector<cudf::column_view> ranked_views(key_views);
        std::vector<std::unique_ptr<cudf::column>> ranks;
        rank_text_keys(ranked_views, 0, ranked_views.size(), ranks);
        // Stable, as dplyr's sort is: ties keep their order
        sort_indices = cudf::stable_sorted_order(ranks.empty() ? keys_table : cudf::table_view(ranked_views),
                                                 column_order, null_precedence);
    }
    return make_gpu_table_xptr(
        cudf::gather(view, sort_indices->view(), cudf::out_of_bounds_policy::DONT_CHECK));
}
