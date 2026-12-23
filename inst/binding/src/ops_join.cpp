// The joins. cudf returns a pair of index maps in no particular order; every
// mutating join (equi, non-equi, rolling) hands its maps to
// build_join_result(), which orders, filters and gathers them as dplyr does.
#include <variant>  // libcudf 26.10's cudf/ast/expressions.hpp uses std::variant without including it
#include <Rcpp.h>

#include "gpu_table.hpp"
#include "ops_common.hpp"
#include "expr_eval.hpp"
#include "cuplyr_compat.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/ast/expressions.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/filling.hpp>
#include <cudf/groupby.hpp>
#include <cudf/join/conditional_join.hpp>
#include <cudf/join/filtered_join.hpp>
#include <cudf/join/join.hpp>
#include <cudf/join/mixed_join.hpp>
#include <cudf/replace.hpp>
#include <cudf/search.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>

#include <algorithm>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

namespace {

using ColPtr = std::unique_ptr<cudf::column>;
using JoinMap = rmm::device_uvector<cudf::size_type>;

cudf::table_view view_of(SEXP xptr) {
    Rcpp::XPtr<cuplyr::GpuTablePtr> ptr(xptr);
    return cuplyr::get_table_view(ptr);
}

std::vector<cudf::size_type> to_index_vec(const Rcpp::IntegerVector& idx) {
    return std::vector<cudf::size_type>(idx.begin(), idx.end());
}

// What R passes to a join: the tables, the equi keys, and the right key columns
// to leave out of the result (keep = FALSE; empty for keep = TRUE).
struct JoinInput {
    cudf::table_view left, right;
    std::vector<cudf::size_type> left_keys, right_keys;
    std::vector<cudf::size_type> right_drop;

    JoinInput(SEXP xptr_left, SEXP xptr_right, const Rcpp::IntegerVector& left_key_cols,
              const Rcpp::IntegerVector& right_key_cols,
              const Rcpp::IntegerVector& right_drop_cols = Rcpp::IntegerVector())
        : left(view_of(xptr_left)), right(view_of(xptr_right)),
          left_keys(to_index_vec(left_key_cols)), right_keys(to_index_vec(right_key_cols)),
          right_drop(to_index_vec(right_drop_cols)) {}
};

// The equi keys as cudf compares them. Under na_matches = "never" (`nulls_equal`
// false) a floating NaN is incomplete like an NA, so its key is read with NaN as
// null. Under the default NaN matches NaN only (vctrs: nan_distinct = TRUE), which
// cudf's row equality already does. Must outlive the join call.
struct EquiKeys {
    std::vector<ColPtr> nan_nulled;
    cudf::table_view left, right;
    cudf::null_equality nulls;

    EquiKeys(const JoinInput& in, bool nulls_equal)
        : left(key_view(in.left, in.left_keys, nulls_equal)),
          right(key_view(in.right, in.right_keys, nulls_equal)),
          nulls(nulls_equal ? cudf::null_equality::EQUAL : cudf::null_equality::UNEQUAL) {}

private:
    cudf::table_view key_view(const cudf::table_view& view,
                              const std::vector<cudf::size_type>& indices, bool nulls_equal) {
        std::vector<cudf::column_view> cols;
        cols.reserve(indices.size());
        for (auto idx : indices) {
            cudf::column_view key = view.column(idx);
            if (auto nulled = nulls_equal ? nullptr : cuplyr::nan_nulled_copy(key)) {
                nan_nulled.push_back(std::move(nulled));
                key = nan_nulled.back()->view();
            }
            cols.push_back(key);
        }
        return cudf::table_view(cols);
    }
};

// Column operations on row indices and flags, all on one stream and resource.
struct MapOps {
    cuda::stream_ref stream = cudf::get_default_stream();
    rmm::device_async_resource_ref mr = rmm::mr::get_current_device_resource_ref();

    // n rows whose values are not set
    ColPtr no_ints(cudf::size_type n) const {
        return cudf::make_numeric_column(cudf::data_type(cudf::type_id::INT32), n,
                                         cudf::mask_state::UNALLOCATED, stream, mr);
    }

    ColPtr ints(cudf::size_type v, cudf::size_type n) const {
        if (n == 0) return no_ints(0);
        cudf::numeric_scalar<cudf::size_type> s(v, true, stream);
        return cudf::make_column_from_scalar(s, n, stream, mr);
    }

    ColPtr flags(bool v, cudf::size_type n) const {
        cudf::numeric_scalar<bool> s(v, true, stream);
        return cudf::make_column_from_scalar(s, n, stream, mr);
    }

    // 0, 1, ..., n - 1
    ColPtr seq(cudf::size_type n) const {
        if (n == 0) return ints(0, 0);
        cudf::numeric_scalar<cudf::size_type> zero(0, true, stream);
        return cudf::sequence(n, zero, stream, mr);
    }

    // a <op> b as INT32 (arith) or BOOL8 (test); b is a column or an integer
    ColPtr arith(const cudf::column_view& a, const cudf::column_view& b,
                 cudf::binary_operator op) const {
        return cudf::binary_operation(a, b, op, cudf::data_type(cudf::type_id::INT32), stream, mr);
    }

    ColPtr arith(const cudf::column_view& a, cudf::size_type b, cudf::binary_operator op) const {
        cudf::numeric_scalar<cudf::size_type> s(b, true, stream);
        return cudf::binary_operation(a, s, op, cudf::data_type(cudf::type_id::INT32), stream, mr);
    }

    ColPtr test(const cudf::column_view& a, const cudf::column_view& b,
                cudf::binary_operator op) const {
        return cudf::binary_operation(a, b, op, cudf::data_type(cudf::type_id::BOOL8), stream, mr);
    }

    ColPtr test(const cudf::column_view& a, cudf::size_type b, cudf::binary_operator op) const {
        cudf::numeric_scalar<cudf::size_type> s(b, true, stream);
        return cudf::binary_operation(a, s, op, cudf::data_type(cudf::type_id::BOOL8), stream, mr);
    }

    ColPtr both(const cudf::column_view& a, const cudf::column_view& b) const {
        return test(a, b, cudf::binary_operator::LOGICAL_AND);
    }

    ColPtr negate(const cudf::column_view& a) const {
        return cudf::unary_operation(a, cudf::unary_operator::NOT, stream, mr);
    }

    // True where a floating value is NaN. A null is not NaN (the data under a
    // null can hold NA_real_'s NaN payload, so is_nan() alone is wrong).
    ColPtr is_nan(const cudf::column_view& col) const {
        auto nan = cudf::is_nan(col, stream, mr);
        auto valid = cudf::is_valid(col, stream, mr);
        return both(nan->view(), valid->view());
    }

    std::unique_ptr<cudf::table> filter(const cudf::table_view& tbl,
                                        const cudf::column_view& mask) const {
        return cuplyr::apply_retention_mask(tbl, mask, stream, mr);
    }

    std::unique_ptr<cudf::table> gather(const cudf::table_view& tbl, const cudf::column_view& map,
                                        cudf::out_of_bounds_policy policy =
                                            cudf::out_of_bounds_policy::DONT_CHECK) const {
        return cudf::gather(tbl, map, policy, stream, mr);
    }

    ColPtr gather_column(const cudf::column_view& col, const cudf::column_view& map) const {
        return std::move(gather(cudf::table_view({col}), map)->release().front());
    }

    ColPtr append(const cudf::column_view& a, const cudf::column_view& b) const {
        return cudf::concatenate(std::vector<cudf::column_view>{a, b}, stream, mr);
    }

    int host_int(const cudf::scalar& s) const {
        if (!s.is_valid(stream)) return -1;
        return static_cast<const cudf::numeric_scalar<cudf::size_type>&>(s).value(stream);
    }

    // The smallest value on the host, -1 for an empty column.
    int min(const cudf::column_view& col) const {
        if (col.size() == 0) return -1;
        return host_int(*cudf::reduce(col, *cudf::make_min_aggregation<cudf::reduce_aggregation>(),
                                      cudf::data_type(cudf::type_id::INT32), stream, mr));
    }
};

// A join map with every "no match" entry replaced by the one canonical sentinel
// `nrows`. cudf marks an unmatched row with a negative value (JoinNoMatch);
// gpu_right_join() and the rolling join mark it with `nrows` itself. `nrows`
// makes cudf::gather()'s NULLIFY policy work and sorts after every real index,
// which is how the unmatched right rows end up last.
ColPtr sanitize_join_map(const cudf::column_view& map_col, cudf::size_type nrows,
                         const MapOps& ops) {
    cudf::numeric_scalar<cudf::size_type> zero_scalar(0, true, ops.stream);
    cudf::numeric_scalar<cudf::size_type> nrows_scalar(nrows, true, ops.stream);

    cudf::ast::tree tree;
    auto const& col_ref   = tree.emplace<cudf::ast::column_reference>(0);
    auto const& lit_zero  = tree.emplace<cudf::ast::literal>(zero_scalar);
    auto const& lit_nrows = tree.emplace<cudf::ast::literal>(nrows_scalar);
    auto const& is_neg    = tree.emplace<cudf::ast::operation>(
        cudf::ast::ast_operator::LESS, col_ref, lit_zero);
    auto const& is_oob    = tree.emplace<cudf::ast::operation>(
        cudf::ast::ast_operator::GREATER_EQUAL, col_ref, lit_nrows);
    auto const& invalid   = tree.emplace<cudf::ast::operation>(
        cudf::ast::ast_operator::LOGICAL_OR, is_neg, is_oob);

    auto mask = cudf::compute_column(cudf::table_view({map_col}), invalid, ops.stream, ops.mr);
    return cudf::copy_if_else(nrows_scalar, map_col, mask->view(), ops.stream, ops.mr);
}

// The (left, right) pairs in ascending order.
std::unique_ptr<cudf::table> sort_pairs(const cudf::table_view& pairs, const MapOps& ops) {
    auto order = cudf::stable_sorted_order(
        pairs, {cudf::order::ASCENDING, cudf::order::ASCENDING});
    return ops.gather(pairs, order->view());
}

// The rows of `view` a semi/anti join returned, in row order (cudf's is unspecified).
SEXP gather_in_row_order(const cudf::table_view& view, const JoinMap& rows, const MapOps& ops) {
    auto sorted = cudf::sort(cudf::table_view({cuplyr::map_as_column_view(rows)}),
                             {cudf::order::ASCENDING}, {}, ops.stream, ops.mr);
    return cuplyr::make_gpu_table_xptr(ops.gather(view, sorted->view().column(0)));
}

// Which of join_map_stats()'s multiplicity rows check_join_cardinality()
// (R/join.R) will read, from the `relationship` (empty: none stated) and
// `multiple` it validated. `left`: x rows with several matches; `right`: the y
// row vctrs names for a y row matched by several x rows (it costs a hash of the
// matched pairs); `right_if_left`: the many-to-many warning, which needs the y
// row only when an x row has several matches too. A default left_join() of facts
// onto a dimension table therefore never pays for the y row.
struct JoinMultiNeed {
    bool left = false;
    bool right = false;
    bool right_if_left = false;
};

JoinMultiNeed join_multi_need(const std::string& relationship, const std::string& multiple) {
    JoinMultiNeed need;
    if (relationship == "one-to-one") {
        need.left = need.right = true;
    } else if (relationship == "one-to-many") {
        need.right = true;
    } else if (relationship == "many-to-one") {
        need.left = true;
    } else if (relationship.empty() && multiple == "all") {
        need.right_if_left = true;
    }
    return need;
}

// The first rows that violate relationship= / unmatched=, for
// check_join_cardinality() (R/join.R), over maps in canonical form. Each is -1
// when there is none, and reaches the host as one scalar.
//
//   - left_multi_first: the smallest x row with more than one match.
//   - right_multi_at / right_multi_first: where vctrs reports a y row that more
//     than one x row matches. vctrs visits the x rows in increasing order, and
//     at each one its (kept) matches in y's key order; the first y row it meets
//     that an EARLIER x row already matched is the one named. So right_multi_at
//     is the minimum, over the y rows with at least two matchers, of their
//     second-smallest matching x row, and right_multi_first is, among the y rows
//     whose second matcher is that x row, the first in y's key order then row
//     index: the smallest row for an equi or rolling join (one x row's matches
//     share a key), or ordered by `y_order` (the y condition columns, in `by`
//     order) for a non-equi join.
//     This is vctrs' rule when y's keys fall into ONE nesting container (equi,
//     rolling, one inequality next to equalities written before it). vctrs
//     splits them into several when more than one key column remains from the
//     first non-equi condition onward (between(), overlaps(), an inequality
//     before an ==): for such a join only the existence of a violation is read
//     from here, and join_relationship_recheck() (R/join.R) has dplyr name the
//     row.
//   - left_unmatched_first / right_unmatched_first: the smallest row with no
//     match on the other side.
Rcpp::List join_map_stats(const cudf::column_view& left_map, const cudf::column_view& right_map,
                          cudf::size_type n_left, cudf::size_type n_right, JoinMultiNeed need,
                          const cudf::table_view& y_order, const MapOps& ops) {
    // The entries of `map` that are real matches (not the sentinel `n`).
    auto matched_only = [&](const cudf::column_view& map, cudf::size_type n) {
        auto is_match = ops.test(map, n, cudf::binary_operator::NOT_EQUAL);
        return ops.filter(cudf::table_view({map}), is_match->view());
    };

    // Smallest row matched more than once.
    auto first_multi = [&](const cudf::column_view& map, cudf::size_type n) -> int {
        auto matched = matched_only(map, n);
        if (matched->num_rows() == 0) return -1;

        cudf::groupby::groupby gb(matched->view());
        std::vector<cudf::groupby::aggregation_request> requests(1);
        requests[0].values = matched->view().column(0);
        requests[0].aggregations.push_back(
            cudf::make_count_aggregation<cudf::groupby_aggregation>());
        auto [rows, counts] = gb.aggregate(requests, ops.stream, ops.mr);
        auto counts_i32 = cudf::cast(counts[0].results[0]->view(),
                                     cudf::data_type(cudf::type_id::INT32), ops.stream, ops.mr);
        auto is_multi = ops.test(counts_i32->view(), 1, cudf::binary_operator::GREATER);
        return ops.min(ops.filter(rows->view(), is_multi->view())->view().column(0));
    };

    // Smallest row in [0, n) that is never matched.
    auto first_unmatched = [&](const cudf::column_view& map, cudf::size_type n) -> int {
        if (n == 0) return -1;
        auto matched = matched_only(map, n);
        auto all_rows = ops.seq(n);
        auto joiner = cuplyr::make_filtered_join(matched->view(), cudf::null_equality::EQUAL,
                                                 ops.stream);
        auto unmatched = joiner->anti_join(cudf::table_view({all_rows->view()}), ops.stream, ops.mr);
        return ops.min(cuplyr::map_as_column_view(*unmatched));
    };

    int right_multi_at = -1;
    int right_multi_first = -1;
    // Sets the two above. Only called when some y row is in the right map twice.
    auto find_right_repeat = [&]() {
        // the kept pairs: neither side is a sentinel (right_join / full_join
        // tail rows carry the left sentinel, unmatched x rows the right one)
        auto l_ok = ops.test(left_map, n_left, cudf::binary_operator::NOT_EQUAL);
        auto r_ok = ops.test(right_map, n_right, cudf::binary_operator::NOT_EQUAL);
        auto ok = ops.test(l_ok->view(), r_ok->view(), cudf::binary_operator::NULL_LOGICAL_AND);
        auto kept = ops.filter(cudf::table_view({left_map, right_map}), ok->view());
        if (kept->num_rows() < 2) return;
        // (l, r) arrive sorted by (l, r), so the first row of each y row r is
        // its smallest matching x row and every later row of r is a repeat:
        // the second matcher of r is the smallest l among r's repeats, and
        // right_multi_at is the smallest l over all repeat rows. No sort: the
        // first rows come from a hash.
        auto firsts = cudf::distinct_indices(cudf::table_view({kept->view().column(1)}),
                                             cudf::duplicate_keep_option::KEEP_FIRST,
                                             cudf::null_equality::EQUAL,
                                             cudf::nan_equality::ALL_EQUAL, ops.stream, ops.mr);
        if (firsts->size() == kept->num_rows()) return;  // no y row twice
        auto is_repeat = ops.flags(true, kept->num_rows());
        cudf::numeric_scalar<bool> not_repeat(false, true, ops.stream);
        auto marked = cudf::scatter(
            std::vector<std::reference_wrapper<cudf::scalar const>>{not_repeat}, firsts->view(),
            cudf::table_view({is_repeat->view()}), ops.stream, ops.mr);
        auto repeats = ops.filter(kept->view(), marked->view().column(0));
        auto repeat_l = repeats->view().column(0);
        right_multi_at = ops.min(repeat_l);
        if (right_multi_at < 0) return;

        auto is_at = ops.test(repeat_l, right_multi_at, cudf::binary_operator::EQUAL);
        auto at_rows = ops.filter(cudf::table_view({repeats->view().column(1)}), is_at->view());
        auto rows = at_rows->view().column(0);
        if (y_order.num_columns() == 0 || rows.size() == 1) {
            right_multi_first = ops.min(rows);
            return;
        }
        // non-equi: the first of those y rows in the order of its condition
        // columns (nulls last), then row
        auto ycols = ops.gather(y_order, rows);
        const cudf::table_view yview = ycols->view();
        std::vector<cudf::column_view> key_cols(yview.begin(), yview.end());
        key_cols.push_back(rows);
        auto ord = cudf::stable_sorted_order(
            cudf::table_view(key_cols),
            std::vector<cudf::order>(key_cols.size(), cudf::order::ASCENDING),
            std::vector<cudf::null_order>(key_cols.size(), cudf::null_order::AFTER), ops.stream,
            ops.mr);
        auto top = cudf::get_element(ord->view(), 0, ops.stream, ops.mr);
        right_multi_first =
            ops.host_int(*cudf::get_element(rows, ops.host_int(*top), ops.stream, ops.mr));
    };

    int left_multi_first = -1;
    if (need.left || need.right_if_left) left_multi_first = first_multi(left_map, n_left);
    if (need.right || (need.right_if_left && left_multi_first >= 0)) {
        if (first_multi(right_map, n_right) >= 0) find_right_repeat();
    }
    const int left_unmatched_first = first_unmatched(left_map, n_left);
    const int right_unmatched_first = first_unmatched(right_map, n_right);

    return Rcpp::List::create(
        Rcpp::Named("left_multi_first") = left_multi_first,
        Rcpp::Named("right_multi_at") = right_multi_at,
        Rcpp::Named("right_multi_first") = right_multi_first,
        Rcpp::Named("left_unmatched_first") = left_unmatched_first,
        Rcpp::Named("right_unmatched_first") = right_unmatched_first
    );
}

// multiple = "first"/"any"/"last" on pairs sorted by (left, right), so every x
// row's matches are one contiguous run ("any" is "first", as in dplyr's own
// backend). dplyr groups by x whatever the join type. Rows with the left
// sentinel (the unmatched y rows) are no x row's matches and always stay.
//
// `keep_right` (right/full joins): every y row survives the capping, so a y row
// that only occurs in dropped pairs comes back as ONE unmatched row. A y row
// some kept pair uses does not. Otherwise the dropped pairs are just gone.
std::unique_ptr<cudf::table> apply_multiple_filter(const cudf::table_view& pairs,
                                                   const std::string& multiple,
                                                   cudf::size_type n_left, bool keep_right,
                                                   const MapOps& ops) {
    // R validates `multiple`; "error"/"warning" never get this far.
    if (multiple != "any" && multiple != "first" && multiple != "last") {
        Rcpp::stop("internal error: unsupported multiple = \"%s\"", multiple);
    }

    // A pair is its run's first (last) when the left value before (after) it
    // differs; -1 past the ends is never a real index nor the sentinel.
    auto left_map = pairs.column(0);
    cudf::numeric_scalar<cudf::size_type> boundary_scalar(-1, true, ops.stream);
    auto neighbor = cudf::shift(left_map, multiple == "last" ? -1 : 1, boundary_scalar, ops.stream,
                                ops.mr);
    auto is_edge = ops.test(left_map, neighbor->view(), cudf::binary_operator::NOT_EQUAL);
    auto is_sentinel = ops.test(left_map, n_left, cudf::binary_operator::EQUAL);
    auto keep_mask = ops.test(is_edge->view(), is_sentinel->view(), cudf::binary_operator::LOGICAL_OR);

    auto kept = ops.filter(pairs, keep_mask->view());
    if (!keep_right) return kept;

    auto excess_mask = ops.negate(keep_mask->view());
    auto excess_right = ops.filter(cudf::table_view({pairs.column(1)}), excess_mask->view());
    if (excess_right->num_rows() == 0) return kept;

    auto distinct_excess = cudf::distinct(excess_right->view(), {0},
                                          cudf::duplicate_keep_option::KEEP_ANY,
                                          cudf::null_equality::EQUAL,
                                          cudf::nan_equality::ALL_EQUAL, ops.stream, ops.mr);
    auto used = cuplyr::make_filtered_join(cudf::table_view({kept->view().column(1)}),
                                           cudf::null_equality::EQUAL, ops.stream);
    auto unused_idx = used->anti_join(distinct_excess->view(), ops.stream, ops.mr);
    auto tail_right = ops.gather(distinct_excess->view(), cuplyr::map_as_column_view(*unused_idx));
    auto tail_left = ops.ints(n_left, tail_right->num_rows());

    auto new_left_map = ops.append(kept->view().column(0), tail_left->view());
    auto new_right_map = ops.append(kept->view().column(1), tail_right->view().column(0));
    return sort_pairs(cudf::table_view({new_left_map->view(), new_right_map->view()}), ops);
}

// From a pair of raw join maps to the result: list(ptr, diag). Sorting the pairs
// by (left, right) IS dplyr's row order (x order, y matches in y order, then the
// unmatched y rows). `keep_right`: every y row is in the result (right/full).
// `y_order_cols`: see join_map_stats().
Rcpp::List build_join_result(const JoinInput& in, const cudf::column_view& left_map_in,
                             const cudf::column_view& right_map_in, bool keep_right,
                             const std::string& multiple, const std::string& relationship,
                             const std::vector<cudf::size_type>& y_order_cols = {}) {
    const MapOps ops{};
    const cudf::size_type n_left = in.left.num_rows();
    const cudf::size_type n_right = in.right.num_rows();

    auto left_clean = sanitize_join_map(left_map_in, n_left, ops);
    auto right_clean = sanitize_join_map(right_map_in, n_right, ops);
    auto pairs = sort_pairs(cudf::table_view({left_clean->view(), right_clean->view()}), ops);
    if (multiple != "all") {
        pairs = apply_multiple_filter(pairs->view(), multiple, n_left, keep_right, ops);
    }
    const cudf::column_view left_map = pairs->view().column(0);
    const cudf::column_view right_map = pairs->view().column(1);

    // After the multiple= filter: vctrs resolves `multiple` before it checks
    // `relationship` and before it decides which y rows are left over for
    // unmatched = "error" (y rows capped out by multiple = "first" fail it, and
    // many-to-one passes once each x row keeps one match).
    Rcpp::List diag = join_map_stats(left_map, right_map, n_left, n_right,
                                     join_multi_need(relationship, multiple),
                                     in.right.select(y_order_cols), ops);

    std::vector<cudf::size_type> right_keep;
    for (cudf::size_type i = 0; i < in.right.num_columns(); ++i) {
        if (std::find(in.right_drop.begin(), in.right_drop.end(), i) == in.right_drop.end()) {
            right_keep.push_back(i);
        }
    }
    auto left_gathered = ops.gather(in.left, left_map, cudf::out_of_bounds_policy::NULLIFY);
    auto right_gathered = ops.gather(in.right.select(right_keep), right_map,
                                     cudf::out_of_bounds_policy::NULLIFY);

    // keep = FALSE: an unmatched y row has no x row to take the key from, so its
    // key values come from the dropped y key columns. With keep = TRUE both key
    // columns are in the result and x's stays NA. All replacements are computed
    // before any is stored: join_by(a == b, a == c) names a left key twice.
    std::vector<ColPtr> coalesced_keys;
    if (keep_right && !in.right_drop.empty() && !in.left_keys.empty()) {
        auto right_key_cols = ops.gather(in.right.select(in.right_keys), right_map,
                                         cudf::out_of_bounds_policy::NULLIFY)->release();
        for (size_t i = 0; i < in.left_keys.size(); ++i) {
            coalesced_keys.push_back(cudf::replace_nulls(
                left_gathered->view().column(in.left_keys[i]), right_key_cols[i]->view(),
                ops.stream, ops.mr));
        }
    }

    auto cols = left_gathered->release();
    for (size_t i = 0; i < coalesced_keys.size(); ++i) {
        cols[in.left_keys[i]] = std::move(coalesced_keys[i]);
    }
    for (auto& col : right_gathered->release()) {
        cols.push_back(std::move(col));
    }
    return Rcpp::List::create(
        Rcpp::Named("ptr") =
            cuplyr::make_gpu_table_xptr(std::make_unique<cudf::table>(std::move(cols))),
        Rcpp::Named("diag") = diag
    );
}

// left/inner/full equi join: `join(left_keys, right_keys, null_equality)` is cudf's.
template <typename JoinFn>
Rcpp::List equi_join(const JoinInput& in, bool nulls_equal, bool keep_right,
                     const std::string& multiple, const std::string& relationship, JoinFn join) {
    EquiKeys keys(in, nulls_equal);
    auto [left_map, right_map] = join(keys.left, keys.right, keys.nulls);
    return build_join_result(in, cuplyr::map_as_column_view(*left_map),
                             cuplyr::map_as_column_view(*right_map), keep_right, multiple,
                             relationship);
}

} // namespace

// [[Rcpp::export]]
SEXP gpu_left_join(SEXP xptr_left,
                   SEXP xptr_right,
                   Rcpp::IntegerVector left_key_cols,
                   Rcpp::IntegerVector right_key_cols,
                   Rcpp::IntegerVector right_drop_cols,
                   bool nulls_equal = true,
                   std::string multiple = "all",
                   std::string relationship = "") {
    JoinInput in(xptr_left, xptr_right, left_key_cols, right_key_cols, right_drop_cols);
    return equi_join(in, nulls_equal, false, multiple, relationship,
                     [](const auto&... keys) { return cudf::left_join(keys...); });
}

// [[Rcpp::export]]
SEXP gpu_inner_join(SEXP xptr_left,
                    SEXP xptr_right,
                    Rcpp::IntegerVector left_key_cols,
                    Rcpp::IntegerVector right_key_cols,
                    Rcpp::IntegerVector right_drop_cols,
                    bool nulls_equal = true,
                    std::string multiple = "all",
                    std::string relationship = "") {
    JoinInput in(xptr_left, xptr_right, left_key_cols, right_key_cols, right_drop_cols);
    return equi_join(in, nulls_equal, false, multiple, relationship,
                     [](const auto&... keys) { return cudf::inner_join(keys...); });
}

// [[Rcpp::export]]
SEXP gpu_full_join(SEXP xptr_left,
                   SEXP xptr_right,
                   Rcpp::IntegerVector left_key_cols,
                   Rcpp::IntegerVector right_key_cols,
                   Rcpp::IntegerVector right_drop_cols,
                   bool nulls_equal = true,
                   std::string multiple = "all",
                   std::string relationship = "") {
    JoinInput in(xptr_left, xptr_right, left_key_cols, right_key_cols, right_drop_cols);
    return equi_join(in, nulls_equal, true, multiple, relationship,
                     [](const auto&... keys) { return cudf::full_join(keys...); });
}

// dplyr's right_join() puts the matched rows first, in x order, then the
// unmatched y rows in y order; a swapped left_join(y, x) would give y's order.
// So: the inner join's pairs, plus every unmatched y row paired with the left
// sentinel n_left, which build_join_result() sorts last.
// [[Rcpp::export]]
SEXP gpu_right_join(SEXP xptr_left,
                    SEXP xptr_right,
                    Rcpp::IntegerVector left_key_cols,
                    Rcpp::IntegerVector right_key_cols,
                    Rcpp::IntegerVector right_drop_cols,
                    bool nulls_equal = true,
                    std::string multiple = "all",
                    std::string relationship = "") {
    JoinInput in(xptr_left, xptr_right, left_key_cols, right_key_cols, right_drop_cols);
    EquiKeys keys(in, nulls_equal);
    const MapOps ops{};

    auto [left_map, right_map] = cudf::inner_join(keys.left, keys.right, keys.nulls);
    // Built from x and probed with y, so the indices are y rows without a match.
    auto x_filter = cuplyr::make_filtered_join(keys.left, keys.nulls, ops.stream);
    auto unmatched_y = x_filter->anti_join(keys.right, ops.stream, ops.mr);
    const auto n_unmatched = static_cast<cudf::size_type>(unmatched_y->size());
    auto sentinels = ops.no_ints(n_unmatched);
    if (n_unmatched > 0) {
        cudf::numeric_scalar<cudf::size_type> n_left(in.left.num_rows(), true, ops.stream);
        auto view = sentinels->mutable_view();
        cudf::fill_in_place(view, 0, n_unmatched, n_left, ops.stream);
    }

    auto full_left_map = ops.append(cuplyr::map_as_column_view(*left_map), sentinels->view());
    auto full_right_map = ops.append(cuplyr::map_as_column_view(*right_map),
                                     cuplyr::map_as_column_view(*unmatched_y));
    return build_join_result(in, full_left_map->view(), full_right_map->view(), true, multiple,
                             relationship);
}

// [[Rcpp::export]]
SEXP gpu_semi_anti_join(SEXP xptr_left,
                        SEXP xptr_right,
                        Rcpp::IntegerVector left_key_cols,
                        Rcpp::IntegerVector right_key_cols,
                        bool is_anti,
                        bool nulls_equal = true) {
    JoinInput in(xptr_left, xptr_right, left_key_cols, right_key_cols);
    EquiKeys keys(in, nulls_equal);
    const MapOps ops{};

    // Built from y and probed with x: each x row at most once, however many y
    // rows match it.
    auto joiner = cuplyr::make_filtered_join(keys.right, keys.nulls, ops.stream);
    auto rows = is_anti ? joiner->anti_join(keys.left, ops.stream, ops.mr)
                        : joiner->semi_join(keys.left, ops.stream, ops.mr);
    return gather_in_row_order(in.left, *rows, ops);
}

// [[Rcpp::export]]
SEXP gpu_cross_join(SEXP xptr_left, SEXP xptr_right) {
    cudf::table_view left_view = view_of(xptr_left);
    cudf::table_view right_view = view_of(xptr_right);

    // cudf::cross_join() throws on a table without columns; cross_join.tbl_gpu()
    // stops first with a dplyr-style message.
    if (left_view.num_columns() == 0 || right_view.num_columns() == 0) {
        Rcpp::stop("cross_join() requires both tables to have at least one column.");
    }
    return cuplyr::make_gpu_table_xptr(cudf::cross_join(left_view, right_view));
}

// A non-equi join_by(). `cond_ir` is the one condition IR R/join.R folds the
// non-equi conditions into, bound to 0-based column indices per side. It runs as
// a mixed join when there are equi keys too, else as a conditional join.
//
// `keep`'s NULL default is per condition: only the equi keys' right copies are
// in `right_drop_cols`, never a non-equi condition's column.
//
// cudf has no mixed/conditional right join, so right_join() runs as a left join
// with the PHYSICAL roles swapped (every y row kept, matched against x;
// build_join_ast()'s `swap_sides` tags the columns to match) and the two maps
// are swapped back.
// [[Rcpp::export]]
SEXP gpu_cond_join(SEXP xptr_left,
                   SEXP xptr_right,
                   Rcpp::IntegerVector equi_left_keys,
                   Rcpp::IntegerVector equi_right_keys,
                   Rcpp::IntegerVector right_drop_cols,
                   Rcpp::List cond_ir,
                   std::string join_kind,
                   bool nulls_equal,
                   std::string multiple,
                   std::string relationship,
                   Rcpp::IntegerVector y_order_cols) {
    JoinInput in(xptr_left, xptr_right, equi_left_keys, equi_right_keys, right_drop_cols);
    const bool has_equi = !in.left_keys.empty();
    const MapOps ops{};

    // build_join_ast() adds its "both NaN" branch only for a pair of key columns
    // that both hold a NaN (one scan each, no copy).
    auto holds_nan = [](cudf::column_view const& col) {
        return col.size() > 0 && cuplyr::nan_null_mask(col).second > col.null_count();
    };
    cuplyr::join_nan_pair_fn nan_pair = [&](cudf::column_view const& a, cudf::column_view const& b) {
        return nulls_equal && holds_nan(a) && holds_nan(b);
    };
    cudf::ast::tree tree;
    cudf::ast::expression const& predicate = cuplyr::build_join_ast(
        cond_ir, tree, in.left, in.right, /*swap_sides=*/join_kind == "right", nulls_equal, &nan_pair);
    // after the condition: an error in it copies no key
    EquiKeys keys(in, nulls_equal);

    if (join_kind == "semi") {
        auto rows = has_equi
            ? cudf::mixed_left_semi_join(keys.left, keys.right, in.left, in.right, predicate,
                                         keys.nulls, ops.stream, ops.mr)
            : cudf::conditional_left_semi_join(in.left, in.right, predicate, {}, ops.stream, ops.mr);
        return gather_in_row_order(in.left, *rows, ops);
    }
    if (join_kind == "anti") {
        auto rows = has_equi
            ? cudf::mixed_left_anti_join(keys.left, keys.right, in.left, in.right, predicate,
                                         keys.nulls, ops.stream, ops.mr)
            : cudf::conditional_left_anti_join(in.left, in.right, predicate, {}, ops.stream, ops.mr);
        return gather_in_row_order(in.left, *rows, ops);
    }

    std::unique_ptr<JoinMap> left_map, right_map;
    if (join_kind == "inner") {
        std::tie(left_map, right_map) = has_equi
            ? cudf::mixed_inner_join(keys.left, keys.right, in.left, in.right, predicate,
                                     keys.nulls, {}, ops.stream, ops.mr)
            : cudf::conditional_inner_join(in.left, in.right, predicate, {}, ops.stream, ops.mr);
    } else if (join_kind == "left") {
        std::tie(left_map, right_map) = has_equi
            ? cudf::mixed_left_join(keys.left, keys.right, in.left, in.right, predicate,
                                    keys.nulls, {}, ops.stream, ops.mr)
            : cudf::conditional_left_join(in.left, in.right, predicate, {}, ops.stream, ops.mr);
    } else if (join_kind == "right") {
        std::tie(right_map, left_map) = has_equi
            ? cudf::mixed_left_join(keys.right, keys.left, in.right, in.left, predicate,
                                    keys.nulls, {}, ops.stream, ops.mr)
            : cudf::conditional_left_join(in.right, in.left, predicate, {}, ops.stream, ops.mr);
    } else if (join_kind == "full") {
        std::tie(left_map, right_map) = has_equi
            ? cudf::mixed_full_join(keys.left, keys.right, in.left, in.right, predicate,
                                    keys.nulls, {}, ops.stream, ops.mr)
            : cudf::conditional_full_join(in.left, in.right, predicate, ops.stream, ops.mr);
    } else {
        Rcpp::stop("internal: unknown mutating non-equi join kind '%s'", join_kind.c_str());
    }

    return build_join_result(in, cuplyr::map_as_column_view(*left_map),
                             cuplyr::map_as_column_view(*right_map),
                             join_kind == "right" || join_kind == "full", multiple, relationship,
                             to_index_vec(y_order_cols));
}

// Rolling (closest()) joins.
//
// dplyr's join_by(closest(x$t >= y$s)) keeps, per x row, the matching y rows
// (equi keys equal, inequality true) whose rolling value is the max (`>=`,
// `>`) or min (`<=`, `<`): ALL y rows tied at that value, in y order. A
// conditional join plus a per-row filter would be O(n*m) pairs, so this is a
// sort + binary search:
//
//   1. sort y by (equi keys, rolling key), nulls first, stable (ties keep y
//      order): Ys, with the order map `yo`;
//   2. per x row: [g_lo, g_hi) = its equi group in Ys; the boundary position
//      p of (equi, rolling) in Ys (upper_bound for `>=`/`<`, lower_bound for
//      `>`/`<=`) and the candidate c = p - 1 (`>=`/`>`) or p (`<=`/`<`);
//   3. c is a match iff g_lo <= c < g_hi and the missing-value rules hold
//      (below); the tie block of c is [lower_bound(Ys[c]), upper_bound(Ys[c]));
//   4. the blocks are expanded into gather maps with scan/repeat/sequence and
//      handed to build_join_result(), so multiple=/unmatched=/relationship=
//      act on the post-filter matches like dplyr's.
//
// Missing values: a rolling value is present, null or NaN (a missing value
// distinct from NA to dplyr). cudf sorts nulls first and NaN after +Inf, so a
// candidate can be of another kind than the x row: it must have the same one.
// Two missing values match only for `>=`/`<=` under na_matches = "na". Under
// "never" any null or NaN key in the x row (equi or rolling) matches nothing.
// Equi group bounds treat null as equal to null, which is na_matches = "na".
// [[Rcpp::export]]
SEXP gpu_rolling_join(SEXP xptr_left,
                      SEXP xptr_right,
                      Rcpp::IntegerVector equi_left_keys,
                      Rcpp::IntegerVector equi_right_keys,
                      int roll_left,
                      int roll_right,
                      std::string op,
                      Rcpp::IntegerVector right_drop_cols,
                      std::string join_kind,
                      bool nulls_equal = true,
                      std::string multiple = "all",
                      std::string relationship = "") {
    using cudf::binary_operator;

    JoinInput in(xptr_left, xptr_right, equi_left_keys, equi_right_keys, right_drop_cols);
    const size_t nE = in.left_keys.size();

    if (op != ">=" && op != ">" && op != "<=" && op != "<") {
        Rcpp::stop("internal: unsupported rolling operator '%s'", op.c_str());
    }
    const bool below = (op == ">=" || op == ">");       // candidates are y <= x
    const bool inclusive = (op == ">=" || op == "<=");
    // `>=` and `<` search with upper_bound, `>` and `<=` with lower_bound.
    const bool use_upper = (below == inclusive);

    const MapOps ops{};
    const auto stream = ops.stream;
    const auto mr = ops.mr;

    const cudf::size_type nx = in.left.num_rows();
    const cudf::size_type ny = in.right.num_rows();

    // Key tables: [equi keys..., rolling key].
    std::vector<cudf::size_type> x_idx = in.left_keys;
    std::vector<cudf::size_type> y_idx = in.right_keys;
    x_idx.push_back(roll_left);
    y_idx.push_back(roll_right);
    cudf::table_view x_keys = in.left.select(x_idx);
    cudf::table_view y_keys = in.right.select(y_idx);

    std::vector<cudf::order> asc_all(nE + 1, cudf::order::ASCENDING);
    std::vector<cudf::null_order> nb_all(nE + 1, cudf::null_order::BEFORE);

    // 1. y sorted by (equi, rolling), nulls first, stable.
    auto yo = cudf::stable_sorted_order(y_keys, asc_all, nb_all, stream, mr);
    auto ys = ops.gather(y_keys, yo->view());
    cudf::table_view ys_view = ys->view();

    // 2./3. `valid` (an x row has a closest match), `start` (first sorted
    // position of its tie block, `ny` when none), `cnt` (block size, 0 when none).
    ColPtr valid, start, cnt;
    if (nx == 0 || ny == 0) {
        valid = ops.flags(false, nx);
        start = ops.ints(ny, nx);
        cnt = ops.ints(0, nx);
    } else {
        ColPtr g_lo, g_hi;
        if (nE > 0) {
            std::vector<cudf::order> asc_e(nE, cudf::order::ASCENDING);
            std::vector<cudf::null_order> nb_e(nE, cudf::null_order::BEFORE);
            cudf::table_view ys_e(std::vector<cudf::column_view>(ys_view.begin(), ys_view.end() - 1));
            cudf::table_view x_e = in.left.select(in.left_keys);
            g_lo = cudf::lower_bound(ys_e, x_e, asc_e, nb_e, stream, mr);
            g_hi = cudf::upper_bound(ys_e, x_e, asc_e, nb_e, stream, mr);
        } else {
            g_lo = ops.ints(0, nx);
            g_hi = ops.ints(ny, nx);
        }

        auto p = use_upper ? cudf::upper_bound(ys_view, x_keys, asc_all, nb_all, stream, mr)
                           : cudf::lower_bound(ys_view, x_keys, asc_all, nb_all, stream, mr);
        ColPtr c = below ? ops.arith(p->view(), 1, binary_operator::SUB) : std::move(p);

        auto ge_lo = ops.test(c->view(), g_lo->view(), binary_operator::GREATER_EQUAL);
        auto lt_hi = ops.test(c->view(), g_hi->view(), binary_operator::LESS);
        valid = ops.both(ge_lo->view(), lt_hi->view());

        // Keep the candidate index inside [0, ny) for the gathers below; the
        // range test above already used the raw value.
        cudf::numeric_scalar<cudf::size_type> lo_s(0, true, stream);
        cudf::numeric_scalar<cudf::size_type> hi_s(ny - 1, true, stream);
        auto cc = cudf::clamp(c->view(), lo_s, hi_s, stream, mr);

        // The candidate must be of the x row's kind: present, null or NaN.
        const cudf::column_view x_roll = x_keys.column(nE);
        auto is_float = [](const cudf::column_view& col) {
            return col.type().id() == cudf::type_id::FLOAT64 ||
                   col.type().id() == cudf::type_id::FLOAT32;
        };
        auto cand_roll = ops.gather_column(ys_view.column(nE), cc->view());
        auto x_missing = cudf::is_null(x_roll, stream, mr);
        auto c_null = cudf::is_null(cand_roll->view(), stream, mr);
        auto same_null = ops.test(x_missing->view(), c_null->view(), binary_operator::EQUAL);
        valid = ops.both(valid->view(), same_null->view());
        if (is_float(x_roll)) {
            auto x_nan = ops.is_nan(x_roll);
            auto c_nan = ops.is_nan(cand_roll->view());
            auto same_nan = ops.test(x_nan->view(), c_nan->view(), binary_operator::EQUAL);
            valid = ops.both(valid->view(), same_nan->view());
            x_missing = ops.test(x_missing->view(), x_nan->view(), binary_operator::LOGICAL_OR);
        }

        if (!(inclusive && nulls_equal)) {
            auto x_present = ops.negate(x_missing->view());
            valid = ops.both(valid->view(), x_present->view());
        }
        if (!nulls_equal) {
            for (size_t i = 0; i < nE; ++i) {
                auto not_null = cudf::is_valid(x_keys.column(i), stream, mr);
                valid = ops.both(valid->view(), not_null->view());
                if (is_float(x_keys.column(i))) {
                    auto not_nan = ops.negate(ops.is_nan(x_keys.column(i))->view());
                    valid = ops.both(valid->view(), not_nan->view());
                }
            }
        }

        // Tie block of the candidate row.
        auto cand_rows = ops.gather(ys_view, cc->view());
        auto first = cudf::lower_bound(ys_view, cand_rows->view(), asc_all, nb_all, stream, mr);
        auto last = cudf::upper_bound(ys_view, cand_rows->view(), asc_all, nb_all, stream, mr);
        auto width = ops.arith(last->view(), first->view(), binary_operator::SUB);
        cudf::numeric_scalar<cudf::size_type> zero_s(0, true, stream);
        cudf::numeric_scalar<cudf::size_type> ny_s(ny, true, stream);
        cnt = cudf::copy_if_else(width->view(), zero_s, valid->view(), stream, mr);
        start = cudf::copy_if_else(first->view(), ny_s, valid->view(), stream, mr);
    }

    // semi/anti: x rows with / without a closest match, in x order.
    if (join_kind == "semi" || join_kind == "anti") {
        if (join_kind == "anti") valid = ops.negate(valid->view());
        auto x_rows = ops.seq(nx);
        auto kept = ops.filter(cudf::table_view({x_rows->view()}), valid->view());
        return cuplyr::make_gpu_table_xptr(ops.gather(in.left, kept->view().column(0)));
    }
    if (join_kind != "left" && join_kind != "inner" && join_kind != "right" &&
        join_kind != "full") {
        Rcpp::stop("internal: unknown rolling join kind '%s'", join_kind.c_str());
    }

    // 4. Expansion: x row i yields out_cnt[i] pairs (the tie block, or one
    // sentinel pair for an unmatched x row of a left/full join).
    const bool keep_x = (join_kind == "left" || join_kind == "full");
    const bool keep_y = (join_kind == "right" || join_kind == "full");
    ColPtr out_cnt;
    if (keep_x) {
        auto is_zero = ops.test(cnt->view(), 0, binary_operator::EQUAL);
        cudf::numeric_scalar<cudf::size_type> one_s(1, true, stream);
        out_cnt = cudf::copy_if_else(one_s, cnt->view(), is_zero->view(), stream, mr);
    } else {
        out_cnt = std::move(cnt);
    }

    int64_t total = 0;
    if (nx > 0) {
        auto tot = cudf::reduce(out_cnt->view(),
                                *cudf::make_sum_aggregation<cudf::reduce_aggregation>(),
                                cudf::data_type(cudf::type_id::INT64), stream, mr);
        total = static_cast<cudf::numeric_scalar<int64_t> const&>(*tot).value(stream);
    }
    if (total > std::numeric_limits<cudf::size_type>::max()) {
        Rcpp::stop("The rolling join result has more than 2^31 - 1 rows.");
    }

    // `yo` with the right sentinel at position `ny`, where `start` points
    // for an x row without a match
    ColPtr yo_ext = ops.append(yo->view(), ops.ints(ny, 1)->view());
    ColPtr left_map, right_map;
    ColPtr ypos;  // sorted positions of the right side of every pair
    if (total == 0) {
        left_map = ops.ints(0, 0);
        right_map = ops.ints(0, 0);
        ypos = ops.ints(0, 0);
    } else {
        auto offsets = cudf::scan(out_cnt->view(),
                                  *cudf::make_sum_aggregation<cudf::scan_aggregation>(),
                                  cudf::scan_type::EXCLUSIVE, cudf::null_policy::EXCLUDE, stream, mr);
        auto x_rows = ops.seq(nx);
        cudf::table_view per_x({x_rows->view(), offsets->view(), start->view()});
        auto rep = cudf::repeat(per_x, out_cnt->view(), stream, mr)->release();
        left_map = std::move(rep[0]);
        auto pair_no = ops.seq(static_cast<cudf::size_type>(total));
        auto local = ops.arith(pair_no->view(), rep[1]->view(), binary_operator::SUB);
        ypos = ops.arith(rep[2]->view(), local->view(), binary_operator::ADD);
        right_map = ops.gather_column(yo_ext->view(), ypos->view());
    }

    // right/full: y rows that are nobody's closest match, after the x rows,
    // with the left sentinel `nx` (sorted after every real x index).
    if (keep_y && ny > 0) {
        ColPtr hit = ops.flags(false, ny + 1);
        if (total > 0) {
            cudf::numeric_scalar<bool> t_s(true, true, stream);
            std::vector<std::reference_wrapper<cudf::scalar const>> src{t_s};
            auto scattered = cudf::scatter(src, ypos->view(), cudf::table_view({hit->view()}),
                                           stream, mr);
            hit = std::move(scattered->release().front());
        }
        auto hit_y = cudf::slice(hit->view(), std::vector<cudf::size_type>{0, ny}, stream)[0];
        auto miss = ops.negate(hit_y);
        auto miss_pos = ops.filter(cudf::table_view({ops.seq(ny)->view()}), miss->view());
        if (miss_pos->num_rows() > 0) {
            auto miss_y = ops.gather_column(yo->view(), miss_pos->view().column(0));
            left_map = ops.append(left_map->view(), ops.ints(nx, miss_y->size())->view());
            right_map = ops.append(right_map->view(), miss_y->view());
        }
    }

    return build_join_result(in, left_map->view(), right_map->view(), keep_y, multiple,
                             relationship);
}

// Two STRING columns as INT32 codes of ONE order (dense rank of the two
// together, bytewise UTF-8 like vctrs' C-locale comparison; nulls stay null),
// so a non-equi STRING condition can run on the AST evaluator.
// Returns list(left = 1-column table, right = 1-column table).
// [[Rcpp::export]]
SEXP gpu_string_codes(SEXP xptr_left, int left_idx, SEXP xptr_right, int right_idx) {
    cudf::table_view left_view = view_of(xptr_left);
    cudf::table_view right_view = view_of(xptr_right);
    if (left_idx < 0 || left_idx >= left_view.num_columns() ||
        right_idx < 0 || right_idx >= right_view.num_columns()) {
        Rcpp::stop("Column index out of bounds in gpu_string_codes()");
    }

    const MapOps ops{};
    auto lcol = left_view.column(left_idx);
    auto rcol = right_view.column(right_idx);
    const cudf::size_type nl = lcol.size();
    const cudf::size_type nr = rcol.size();

    ColPtr codes;
    if (nl + nr == 0) {
        codes = ops.ints(0, 0);
    } else {
        auto both = ops.append(lcol, rcol);
        auto ranks = cudf::rank(both->view(), cudf::rank_method::DENSE, cudf::order::ASCENDING,
                                cudf::null_policy::EXCLUDE, cudf::null_order::AFTER,
                                false, ops.stream, ops.mr);
        codes = cudf::cast(ranks->view(), cudf::data_type(cudf::type_id::INT32), ops.stream, ops.mr);
    }

    auto part = [&](cudf::size_type begin, cudf::size_type end) {
        auto v = cudf::slice(codes->view(), std::vector<cudf::size_type>{begin, end}, ops.stream)[0];
        return cuplyr::make_gpu_column_xptr(std::make_unique<cudf::column>(v, ops.stream, ops.mr));
    };
    return Rcpp::List::create(Rcpp::Named("left") = part(0, nl),
                              Rcpp::Named("right") = part(nl, nl + nr));
}
