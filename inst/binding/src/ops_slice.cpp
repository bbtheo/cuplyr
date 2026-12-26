// The slice() family (slice_sample() is not here, see R/slice.R), and the row
// gathers of group_split().
//
// slice_min()/slice_max() follow dplyr:::slice_rank_idx(): rank `order_by` with
// NA last in both directions (ties "min" with with_ties = TRUE, in row order
// without), keep the rows ranked within the resolved size, drop NA rows for
// na_rm, and return the kept rows in SORTED order, not in input order.
//
// gpu_slice_rank() has three routes, all on the device:
// - top-k (numeric/date keys, 1 <= size <= non-NA rows, and under "auto" a
//   size of at most kTopkFraction of the rows): find the size-th best key with
//   cudf::top_k_order(), then stable-sort only the rows no worse than it, so
//   the cost follows the survivors.
// - with_ties = FALSE otherwise: stable-sort the key, gather the first `size`.
// - with_ties = TRUE otherwise: stable-sort, and mask by cudf::rank().
// The "cuplyr.topk_path" option ("auto", "topk", "sort") forces a route and
// the result pointer's "topk" attribute records which one ran.
//
// gpu_slice_rank_grouped() is the route for grouped input with a numeric or date
// key; other key types, and "cuplyr.topk_path" = "sort", take R/slice.R's window
// desugar.

#include "gpu_table.hpp"
#include "ops_common.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/contiguous_split.hpp>
#include <cudf/filling.hpp>
#include <cudf/groupby.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/utilities/bit.hpp>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include <Rcpp.h>

using namespace Rcpp;

namespace {

using ColumnPtr = std::unique_ptr<cudf::column>;

// A table of the rows [begin, end) of the table behind `xptr`. Every row is the
// input itself, its columns shared instead of copied (head(x, n) with n past the
// row count, collect(x, n = )).
SEXP copy_rows(Rcpp::XPtr<cuplyr::GpuTablePtr> xptr, cudf::size_type begin,
               cudf::size_type end) {
    cudf::table_view view = cuplyr::get_table_view(xptr);
    if (begin == 0 && end == view.num_rows()) {
        return cuplyr::share_table(xptr);
    }
    std::vector<cudf::table_view> parts = cudf::slice(view, {begin, end});
    return cuplyr::make_gpu_table_xptr(std::make_unique<cudf::table>(parts[0]));
}

// The order_by column, its index checked.
cudf::column_view order_by_column(const cudf::table_view& view, int idx) {
    if (idx < 0 || idx >= view.num_columns()) {
        Rcpp::stop("order_by column index out of bounds: %d (table has %d columns)",
                   idx, view.num_columns());
    }
    return view.column(idx);
}

// A timestamp key as its integer ticks (no timestamp scalar needed to compare).
cudf::column_view as_ticks(cudf::column_view key) {
    switch (key.type().id()) {
        case cudf::type_id::TIMESTAMP_DAYS:
            return cudf::bit_cast(key, cudf::data_type(cudf::type_id::INT32));
        case cudf::type_id::TIMESTAMP_MICROSECONDS:
            return cudf::bit_cast(key, cudf::data_type(cudf::type_id::INT64));
        default:
            return key;
    }
}

// 0, 1, ..., n-1 as INT32
ColumnPtr iota(cudf::size_type n, cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
    return cudf::sequence(n, cudf::numeric_scalar<int32_t>(0, true, stream, mr),
                          cudf::numeric_scalar<int32_t>(1, true, stream, mr), stream, mr);
}

// rows of `cols` picked by `perm` (DONT_CHECK: perm is a sort result)
std::unique_ptr<cudf::table> gather_rows(const cudf::table_view& cols, cudf::column_view perm,
                                         cuda::stream_ref stream,
                                         rmm::device_async_resource_ref mr) {
    return cudf::gather(cols, perm, cudf::out_of_bounds_policy::DONT_CHECK, stream, mr);
}

// The rows of one column picked by `perm`; for a permutation, the composed one:
// element i is col[perm[i]].
ColumnPtr gather_column(cudf::column_view col, cudf::column_view perm, cuda::stream_ref stream,
                        rmm::device_async_resource_ref mr) {
    auto t = gather_rows(cudf::table_view({col}), perm, stream, mr);
    return std::move(t->release().front());
}

} // namespace

// [[Rcpp::export]]
SEXP gpu_slice_head(SEXP xptr, double amount, bool is_prop) {
    using namespace cuplyr;

    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    cudf::size_type nrow = get_table_view(ptr).num_rows();
    return copy_rows(ptr, 0, compute_slice_size(amount, is_prop, nrow));
}

// [[Rcpp::export]]
SEXP gpu_slice_tail(SEXP xptr, double amount, bool is_prop) {
    using namespace cuplyr;

    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    cudf::size_type nrow = get_table_view(ptr).num_rows();
    return copy_rows(ptr, nrow - compute_slice_size(amount, is_prop, nrow), nrow);
}

// slice(df, <indices>) by dplyr's rule: NA and 0 are dropped; negative indices
// mean "drop these" (every remaining row, in order); positive ones are kept in
// the given order, duplicates included, without those past the last row; the two
// signs don't mix. Resolved here because a lazy table's row count is only known
// once its upstream ops have run.
// [[Rcpp::export]]
SEXP gpu_slice_indices(SEXP xptr, NumericVector raw_indices) {
    using namespace cuplyr;

    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    cudf::table_view view = get_table_view(ptr);
    cudf::size_type nrow = view.num_rows();

    bool has_pos = false, has_neg = false;
    std::vector<double> vals;
    vals.reserve(raw_indices.size());
    for (double v : raw_indices) {
        if (NumericVector::is_na(v) || v == 0) continue;
        if (std::floor(v) != v) {
            Rcpp::stop("slice() indices must be whole numbers, not %f", v);
        }
        if (v > 0) has_pos = true; else has_neg = true;
        vals.push_back(v);
    }
    if (has_pos && has_neg) {
        Rcpp::stop("slice() indices must be either all positive or all negative");
    }

    std::vector<cudf::size_type> keep;
    if (has_neg) {
        std::vector<bool> excluded(static_cast<size_t>(nrow), false);
        for (double v : vals) {
            cudf::size_type idx0 = static_cast<cudf::size_type>(-v) - 1;
            if (idx0 >= 0 && idx0 < nrow) excluded[static_cast<size_t>(idx0)] = true;
        }
        keep.reserve(static_cast<size_t>(nrow));
        for (cudf::size_type i = 0; i < nrow; ++i) {
            if (!excluded[static_cast<size_t>(i)]) keep.push_back(i);
        }
    } else {
        keep.reserve(vals.size());
        for (double v : vals) {
            cudf::size_type idx1 = static_cast<cudf::size_type>(v);
            if (idx1 >= 1 && idx1 <= nrow) keep.push_back(idx1 - 1);
        }
    }

    if (keep.empty()) {
        return make_gpu_table_xptr(cudf::empty_like(view));
    }

    return make_gpu_table_xptr(gather_host_rows(
        view, keep.data(), keep.size(), cudf::out_of_bounds_policy::DONT_CHECK,
        "slice() gather-map upload"));
}

// group_split(): gather the rows into group order (`idx0`, 0-based, all
// groups concatenated) and cut at the cumulative group `sizes` with one
// cudf::contiguous_split, which allocates one packed buffer per piece. A chunk
// owns that buffer alone, so a kept chunk holds only its own rows' bytes. An
// empty `idx0` means the rows are already in group order (ungrouped input). A
// single group is not split: it shares the gathered (or input) columns. Returns
// one XPtr per size.
// [[Rcpp::export]]
Rcpp::List gpu_split_rows(SEXP xptr, IntegerVector idx0, IntegerVector sizes) {
    using namespace cuplyr;

    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    cudf::table_view view = get_table_view(ptr);

    R_xlen_t ngroups = sizes.size();
    Rcpp::List out(ngroups);
    if (ngroups == 0) return out;

    cudf::size_type total = 0;
    for (R_xlen_t i = 0; i < ngroups; ++i) {
        if (sizes[i] < 0) Rcpp::stop("group_split(): negative group size");
        total += sizes[i];
    }

    std::unique_ptr<cudf::table> gathered;
    cudf::table_view source = view;
    if (idx0.size() > 0) {
        if (idx0.size() != total) Rcpp::stop("group_split(): row indices do not match group sizes");
        if (total > view.num_rows()) Rcpp::stop("group_split(): group sizes exceed the table's rows");
        for (R_xlen_t i = 0; i < idx0.size(); ++i) {
            if (idx0[i] == NA_INTEGER || idx0[i] < 0 || idx0[i] >= view.num_rows())
                Rcpp::stop("group_split(): row index out of range");
        }
        gathered = gather_host_rows(view, &idx0[0], idx0.size(), cudf::out_of_bounds_policy::DONT_CHECK,
                                    "group_split() gather-map upload");
        source = gathered->view();
    } else if (total != view.num_rows()) {
        Rcpp::stop("group_split(): group sizes do not cover the table");
    }

    if (ngroups == 1) {
        out[0] = gathered ? make_gpu_table_xptr(std::move(gathered)) : share_table(ptr);
        return out;
    }

    std::vector<cudf::size_type> splits;
    splits.reserve(static_cast<size_t>(ngroups) - 1);
    cudf::size_type edge = 0;
    for (R_xlen_t i = 0; i + 1 < ngroups; ++i) {
        edge += sizes[i];
        splits.push_back(edge);
    }

    std::vector<cudf::packed_table> pieces = cudf::contiguous_split(source, splits);
    gathered.reset();
    for (R_xlen_t i = 0; i < ngroups; ++i) {
        cudf::packed_table& piece = pieces[static_cast<size_t>(i)];
        // The piece's buffer is shared by its columns and by nothing else.
        std::shared_ptr<const void> owner(
            std::shared_ptr<rmm::device_buffer>(std::move(piece.data.gpu_data)));
        std::vector<SharedColumn> columns;
        columns.reserve(static_cast<size_t>(piece.table.num_columns()));
        for (cudf::size_type c = 0; c < piece.table.num_columns(); ++c) {
            columns.emplace_back(owner, piece.table.column(c));
        }
        out[i] = make_gpu_table_xptr(std::move(columns));
    }
    return out;
}

namespace {

// Largest fraction of the rows that "auto" still sends down the top-k route.
// Above it the survivors of the cut, which the route stable-sorts, approach the
// whole table and the plain sort is as fast (measured).
constexpr double kTopkFraction = 0.25;

bool topk_key_type(cudf::type_id id) {
    switch (id) {
        case cudf::type_id::INT32:
        case cudf::type_id::INT64:
        case cudf::type_id::FLOAT32:
        case cudf::type_id::FLOAT64:
        case cudf::type_id::TIMESTAMP_DAYS:
        case cudf::type_id::TIMESTAMP_MICROSECONDS:
            return true;
        default:
            return false;
    }
}

// A non-null float key as an INT64 whose signed order is the float order, so
// cudf::top_k_order() takes its radix-select fast path (it sorts any float or
// nullable key in full). Negative floats have the sign bit set; flipping their
// other 63 bits reverses their order. -0 lands below +0 here, which is why the
// cut value is compared in the original domain.
ColumnPtr sortable_int64(cudf::column_view key, cuda::stream_ref stream,
                         rmm::device_async_resource_ref mr) {
    ColumnPtr wide;
    if (key.type().id() == cudf::type_id::FLOAT32) {
        wide = cudf::cast(key, cudf::data_type(cudf::type_id::FLOAT64), stream, mr);
        key = wide->view();
    }
    const auto i64 = cudf::data_type(cudf::type_id::INT64);
    cudf::column_view bits = cudf::bit_cast(key, i64);
    auto sign = cudf::binary_operation(bits, cudf::numeric_scalar<int64_t>(63, true),
                                       cudf::binary_operator::SHIFT_RIGHT, i64, stream, mr);
    auto flip = cudf::binary_operation(
        sign->view(), cudf::numeric_scalar<int64_t>(INT64_MAX, true),
        cudf::binary_operator::BITWISE_AND, i64, stream, mr);
    sign.reset();
    return cudf::binary_operation(bits, flip->view(), cudf::binary_operator::BITWISE_XOR, i64,
                                  stream, mr);
}

// Row positions (INT32, in result order) of the `size` best rows of `key` for
// slice_min()/slice_max(), `1 <= size <= valid rows`. The cut value t is the
// size-th best key; rows no worse than t (all ties included, in input order)
// are the only ones sorted. Equal to a stable sort of the whole key, first
// `size` rows (or every survivor with ties), at a cost that depends on the
// survivors, not the table.
ColumnPtr topk_positions(cudf::column_view key, cudf::size_type size, bool descending,
                         bool with_ties, cuda::stream_ref stream,
                         rmm::device_async_resource_ref mr) {
    const cudf::order col_order = descending ? cudf::order::DESCENDING : cudf::order::ASCENDING;
    const bool is_float = key.type().id() == cudf::type_id::FLOAT64 ||
                          key.type().id() == cudf::type_id::FLOAT32;

    // top_k_order() wants no nulls (and NaN is null here)
    std::unique_ptr<cudf::table> valid_only;
    cudf::column_view dense = key;
    if (key.null_count() > 0) {
        valid_only = cudf::drop_nulls(cudf::table_view({key}), {0}, stream, mr);
        dense = valid_only->view().column(0);
    }

    ColumnPtr mapped;
    cudf::column_view top_key = dense;
    if (is_float) {
        mapped = sortable_int64(dense, stream, mr);
        top_key = mapped->view();
    }
    ColumnPtr best = cudf::top_k_order(top_key, size, col_order, stream, mr);
    mapped.reset();

    ColumnPtr best_keys = gather_column(dense, best->view(), stream, mr);
    best.reset();
    valid_only.reset();
    std::unique_ptr<cudf::scalar> cut = cudf::reduce(
        best_keys->view(),
        descending ? *cudf::make_min_aggregation<cudf::reduce_aggregation>()
                   : *cudf::make_max_aggregation<cudf::reduce_aggregation>(),
        key.type(), stream, mr);
    best_keys.reset();

    // A null or NaN key compares to null, which apply_retention_mask() drops
    ColumnPtr within = cudf::binary_operation(
        key, *cut,
        descending ? cudf::binary_operator::GREATER_EQUAL : cudf::binary_operator::LESS_EQUAL,
        cudf::data_type(cudf::type_id::BOOL8), stream, mr);

    ColumnPtr seq = iota(key.size(), stream, mr);
    std::unique_ptr<cudf::table> survivors = cuplyr::apply_retention_mask(
        cudf::table_view({seq->view(), key}), within->view(), stream, mr);
    seq.reset();
    within.reset();

    ColumnPtr order = cudf::stable_sorted_order(
        cudf::table_view({survivors->view().column(1)}), {col_order}, {cudf::null_order::AFTER},
        stream, mr);
    ColumnPtr positions = gather_column(survivors->view().column(0), order->view(), stream, mr);
    if (!with_ties && positions->size() > size) {
        positions = std::make_unique<cudf::column>(
            cudf::slice(positions->view(), {0, size}).front(), stream, mr);
    }
    return positions;
}

} // namespace

// `path` picks the route: "auto" (top-k when the cut is selective, see
// kTopkFraction), "topk" (whenever it applies) or "sort" (never). The result
// pointer's "topk" attribute says which route ran.
// [[Rcpp::export]]
SEXP gpu_slice_rank(SEXP xptr, int order_col_idx, bool descending, double amount,
                     bool is_prop, bool with_ties, bool na_rm,
                     std::string path = "auto") {
    using namespace cuplyr;

    if (path != "auto" && path != "topk" && path != "sort") {
        Rcpp::stop("path must be \"auto\", \"topk\" or \"sort\"");
    }

    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    cudf::table_view view = get_table_view(ptr);

    cudf::column_view order_col = order_by_column(view, order_col_idx);
    // A floating NaN ranks as NA (vec_rank() and vec_detect_complete() both
    // treat it as missing); cudf orders it above +Inf. Only the sort/rank key is
    // nulled; the gathered rows keep their NaN.
    ColumnPtr nan_nulled = nan_nulled_copy(order_col);
    if (nan_nulled) order_col = nan_nulled->view();
    cudf::size_type nrow = view.num_rows();
    cudf::size_type size = compute_slice_size(amount, is_prop, nrow);

    auto stream = cudf::get_default_stream();
    auto mr = rmm::mr::get_current_device_resource_ref();

    cudf::order col_order = descending ? cudf::order::DESCENDING : cudf::order::ASCENDING;

    // NA sorts last in both directions. cudf's null_order is relative to the
    // column's order (AFTER = nulls compare largest), so it flips with it.
    cudf::null_order null_prec = descending ? cudf::null_order::BEFORE : cudf::null_order::AFTER;

    // Top-k route: needs 1 <= size <= valid rows (a larger size puts NA rows
    // in the result, size 0 has nothing to select), so na_rm cannot matter.
    const cudf::size_type valid = nrow - order_col.null_count();
    if (path != "sort" && topk_key_type(order_col.type().id()) && size >= 1 &&
        size <= valid &&
        (path == "topk" || static_cast<double>(size) <= kTopkFraction * static_cast<double>(nrow))) {
        ColumnPtr positions =
            topk_positions(as_ticks(order_col), size, descending, with_ties, stream, mr);
        auto out = make_gpu_table_xptr(gather_rows(view, positions->view(), stream, mr));
        out.attr("topk") = true;
        return out;
    }

    // Without ties the answer is a stable sort and its first `size` rows,
    // arrange() |> head()'s cost; the rank below costs about twice that.
    if (!with_ties) {
        ColumnPtr sorted = cudf::stable_sorted_order(
            cudf::table_view({order_col}), {col_order}, {null_prec}, stream, mr);
        ColumnPtr first = std::make_unique<cudf::column>(
            cudf::slice(sorted->view(), {0, size}).front(), stream, mr);
        sorted.reset();
        if (na_rm && order_col.nullable() && size > 0) {
            // dplyr ranks first and then drops the NA rows among the first `size`
            ColumnPtr keys = gather_column(order_col, first->view(), stream, mr);
            ColumnPtr present = cudf::is_valid(keys->view(), stream, mr);
            std::unique_ptr<cudf::table> kept =
                cuplyr::apply_retention_mask(cudf::table_view({first->view()}), present->view(), stream, mr);
            first = std::move(kept->release().front());
        }
        auto out = make_gpu_table_xptr(gather_rows(view, first->view(), stream, mr));
        out.attr("topk") = false;
        return out;
    }

    // rank_method::MIN is SQL RANK(): tied rows share the smallest rank
    ColumnPtr rank_col = cudf::rank(order_col, cudf::rank_method::MIN, col_order,
                                    cudf::null_policy::INCLUDE, null_prec, false, stream, mr);

    cudf::numeric_scalar<int32_t> size_scalar(size, true);
    ColumnPtr keep_mask = cudf::binary_operation(
        rank_col->view(), size_scalar, cudf::binary_operator::LESS_EQUAL,
        cudf::data_type(cudf::type_id::BOOL8), stream, mr);

    if (na_rm && order_col.nullable()) {
        ColumnPtr valid_bools = cudf::mask_to_bools(
            order_col.null_mask(), order_col.offset(),
            order_col.offset() + order_col.size(), stream, mr);
        keep_mask = cudf::binary_operation(
            keep_mask->view(), valid_bools->view(), cudf::binary_operator::LOGICAL_AND,
            cudf::data_type(cudf::type_id::BOOL8), stream, mr);
    }

    ColumnPtr sort_indices = cudf::stable_sorted_order(
        cudf::table_view({order_col}), {col_order}, {null_prec}, stream, mr);
    std::unique_ptr<cudf::table> sorted_table = gather_rows(view, sort_indices->view(), stream, mr);
    ColumnPtr sorted_mask = gather_column(keep_mask->view(), sort_indices->view(), stream, mr);

    auto out = make_gpu_table_xptr(
        cuplyr::apply_retention_mask(sorted_table->view(), sorted_mask->view(), stream, mr));
    out.attr("topk") = false;
    return out;
}

// Grouped slice_min()/slice_max() on a numeric or date key.
//
// The route sorts row POSITIONS only, with stable single-column radix sorts
// (least significant first): the key, then "is the key missing" (so missing
// rows end up last, in row order, in either direction), then the group
// columns. Equal keys keep row order throughout, which is dplyr's tie order.
// The rows are then in (group, rank) order; the in-group position comes from a
// sorted-groupby scan, the rank of a tied row from the start of its run of
// equal keys, and one boolean mask picks the survivors. Only the survivors are
// gathered from the table. cudf::segmented_top_k_order() is not used: it is not
// stable, takes one k for every segment and cannot keep ties. `by_first`
// (by=/.by=) orders the groups by the first row each has instead of by value.

namespace {

// A key as an INT64 or INT32 column whose signed order is the key's order, with
// no nulls and -0 equal to 0 (sort passes need a dense, comparable column).
// Missing rows (null or NaN-nulled) take 0; they are put last by their own pass.
// New columns are owned by `keep`.
cudf::column_view dense_sort_key(cudf::column_view key, cuda::stream_ref stream,
                                 rmm::device_async_resource_ref mr, std::vector<ColumnPtr>& keep) {
    if (key.type().id() == cudf::type_id::FLOAT32) {
        keep.push_back(cudf::cast(key, cudf::data_type(cudf::type_id::FLOAT64), stream, mr));
        key = keep.back()->view();
    }
    if (key.null_count() > 0) {
        std::unique_ptr<cudf::scalar> zero;
        switch (key.type().id()) {
            case cudf::type_id::FLOAT64:
                zero = cudf::make_fixed_width_scalar<double>(0.0, stream, mr);
                break;
            case cudf::type_id::INT32:
                zero = cudf::make_fixed_width_scalar<int32_t>(0, stream, mr);
                break;
            default:
                zero = cudf::make_fixed_width_scalar<int64_t>(0, stream, mr);
        }
        keep.push_back(cudf::replace_nulls(key, *zero, stream, mr));
        key = keep.back()->view();
    }
    if (key.type().id() != cudf::type_id::FLOAT64) return key;
    // -0 + 0 is +0: the two must tie, and as INT64 they would sort apart
    keep.push_back(cudf::binary_operation(
        key, cudf::numeric_scalar<double>(0.0, true, stream, mr), cudf::binary_operator::ADD,
        cudf::data_type(cudf::type_id::FLOAT64), stream, mr));
    keep.push_back(sortable_int64(keep.back()->view(), stream, mr));
    return keep.back()->view();
}

} // namespace

// [[Rcpp::export]]
SEXP gpu_slice_rank_grouped(SEXP xptr, IntegerVector group_idx, int order_col_idx,
                            bool descending, double amount, bool is_prop, bool with_ties,
                            bool na_rm, bool by_first) {
    using namespace cuplyr;

    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    cudf::table_view view = get_table_view(ptr);

    cudf::column_view key = order_by_column(view, order_col_idx);
    if (group_idx.size() == 0) {
        Rcpp::stop("gpu_slice_rank_grouped: no group columns");
    }
    std::vector<cudf::column_view> group_views;
    for (int i = 0; i < group_idx.size(); ++i) {
        if (group_idx[i] < 0 || group_idx[i] >= view.num_columns()) {
            Rcpp::stop("group column index out of bounds: %d (table has %d columns)",
                       group_idx[i], view.num_columns());
        }
        group_views.push_back(view.column(group_idx[i]));
    }

    auto stream = cudf::get_default_stream();
    auto mr = rmm::mr::get_current_device_resource_ref();

    const cudf::size_type m = view.num_rows();
    if (m == 0) {
        return make_gpu_table_xptr(cudf::empty_like(view));
    }

    // The key as the ranking sees it: NaN is missing, as in gpu_slice_rank()
    ColumnPtr nan_nulled = nan_nulled_copy(key);
    if (nan_nulled) key = nan_nulled->view();
    key = as_ticks(key);
    if (!topk_key_type(key.type().id())) {
        Rcpp::stop("gpu_slice_rank_grouped: unsupported order_by type");
    }
    const bool has_missing = key.null_count() > 0;
    const cudf::order col_order = descending ? cudf::order::DESCENDING : cudf::order::ASCENDING;

    const auto i32 = cudf::data_type(cudf::type_id::INT32);
    const auto bool8 = cudf::data_type(cudf::type_id::BOOL8);
    const auto f64 = cudf::data_type(cudf::type_id::FLOAT64);
    const auto binop = [&](const auto& lhs, const auto& rhs, cudf::binary_operator op,
                           cudf::data_type type) {
        return cudf::binary_operation(lhs, rhs, op, type, stream, mr);
    };

    // Pass 1: the key. `order` holds row positions, composed pass by pass.
    ColumnPtr order;
    {
        std::vector<ColumnPtr> keepalive;
        cudf::column_view sort_key = dense_sort_key(key, stream, mr, keepalive);
        order = cudf::stable_sorted_order(cudf::table_view({sort_key}), {col_order},
                                          {cudf::null_order::AFTER}, stream, mr);
    }

    // Pass 2: missing rows last, in row order (they all tied at 0 in pass 1)
    if (has_missing) {
        ColumnPtr missing = cudf::is_null(key, stream, mr);
        ColumnPtr by_order = gather_column(missing->view(), order->view(), stream, mr);
        missing.reset();
        ColumnPtr o2 = cudf::stable_sorted_order(cudf::table_view({by_order->view()}),
                                                 {cudf::order::ASCENDING}, {cudf::null_order::AFTER},
                                                 stream, mr);
        by_order.reset();
        order = gather_column(order->view(), o2->view(), stream, mr);
    }

    // Pass 3: the groups (a single radix sort for one integer column, a
    // comparator sort of the group columns otherwise)
    const cudf::size_type ng = static_cast<cudf::size_type>(group_views.size());
    const std::vector<cudf::order> group_order(ng, cudf::order::ASCENDING);
    const std::vector<cudf::null_order> group_nulls(ng, cudf::null_order::AFTER);
    {
        auto g = gather_rows(cudf::table_view(group_views), order->view(), stream, mr);
        ColumnPtr o3 = cudf::stable_sorted_order(g->view(), group_order, group_nulls, stream, mr);
        g.reset();
        order = gather_column(order->view(), o3->view(), stream, mr);
    }

    // The group columns and the key in (group, rank) order
    std::vector<cudf::column_view> gk_views = group_views;
    gk_views.push_back(key);
    std::unique_ptr<cudf::table> sorted =
        gather_rows(cudf::table_view(gk_views), order->view(), stream, mr);
    const cudf::table_view sorted_view = sorted->view();
    cudf::table_view sorted_groups(
        std::vector<cudf::column_view>(sorted_view.begin(), sorted_view.begin() + ng));
    cudf::column_view sorted_key = sorted_view.column(ng);

    // Partition exactly as gpu_window() does: the rows are sorted by group, NaN
    // and NA group keys included (sorted::YES, never NOT_EQUAL on the values)
    cudf::groupby::groupby gb(sorted_groups, cudf::null_policy::INCLUDE, cudf::sorted::YES,
                              group_order, group_nulls);

    // 1-based position in the group
    ColumnPtr rn;
    {
        std::vector<cudf::groupby::scan_request> reqs(1);
        reqs[0].values = sorted_groups.column(0);
        reqs[0].aggregations.push_back(
            cudf::make_count_aggregation<cudf::groupby_scan_aggregation>(cudf::null_policy::INCLUDE));
        auto res = gb.scan(reqs, stream, mr);
        rn = std::move(res.second[0].results[0]);
        if (rn->type().id() != cudf::type_id::INT32) {
            rn = cudf::cast(rn->view(), i32, stream, mr);
        }
    }

    // 0-based rank within the group
    const cudf::numeric_scalar<int32_t> one(1, true, stream, mr);
    ColumnPtr rank0 = binop(rn->view(), one, cudf::binary_operator::SUB, i32);
    if (with_ties) {
        // the start of the run of equal keys (missing keys are all equal) the
        // row sits in, as a global position; its offset from the row, which is
        // <= 0, moves the rank back to the run start
        ColumnPtr seq = iota(m, stream, mr);
        ColumnPtr first_of_group = binop(rn->view(), one, cudf::binary_operator::EQUAL, bool8);
        ColumnPtr flag;  // row starts a run: first of a group, or key differs from the row above
        {
            auto cur = cudf::slice(sorted_key, {1, m}).front();
            auto prev = cudf::slice(sorted_key, {0, m - 1}).front();
            ColumnPtr same = binop(cur, prev, cudf::binary_operator::NULL_EQUALS, bool8);
            ColumnPtr differs = cudf::unary_operation(same->view(), cudf::unary_operator::NOT, stream, mr);
            same.reset();
            auto first_tail = cudf::slice(first_of_group->view(), {1, m}).front();
            ColumnPtr tail = binop(differs->view(), first_tail, cudf::binary_operator::LOGICAL_OR, bool8);
            differs.reset();
            ColumnPtr head = cudf::make_column_from_scalar(
                cudf::numeric_scalar<bool>(true, true, stream, mr), 1, stream, mr);
            flag = cudf::concatenate(std::vector<cudf::column_view>{head->view(), tail->view()}, stream, mr);
        }
        first_of_group.reset();
        ColumnPtr flag32 = cudf::cast(flag->view(), i32, stream, mr);
        flag.reset();
        ColumnPtr marked = binop(seq->view(), flag32->view(), cudf::binary_operator::MUL, i32);
        flag32.reset();
        ColumnPtr run_start = cudf::scan(marked->view(), *cudf::make_max_aggregation<cudf::scan_aggregation>(),
                                         cudf::scan_type::INCLUSIVE, cudf::null_policy::INCLUDE, stream, mr);
        marked.reset();
        ColumnPtr back = binop(run_start->view(), seq->view(), cudf::binary_operator::SUB, i32);
        rank0 = binop(rank0->view(), back->view(), cudf::binary_operator::ADD, i32);
    }
    rn.reset();

    // Per group: its row count (for prop/negative sizes) and, for by=, the
    // first row it has. Both are per sorted group, then repeated to every row.
    ColumnPtr group_rows;   // rows of the row's group, INT32
    ColumnPtr group_first;  // first row position of the row's group, INT32
    const bool size_per_row = is_prop || amount < 0;
    if (size_per_row || by_first) {
        std::vector<cudf::groupby::aggregation_request> reqs(by_first ? 2 : 1);
        reqs[0].values = sorted_groups.column(0);
        reqs[0].aggregations.push_back(
            cudf::make_count_aggregation<cudf::groupby_aggregation>(cudf::null_policy::INCLUDE));
        if (by_first) {
            reqs[1].values = order->view();
            reqs[1].aggregations.push_back(cudf::make_min_aggregation<cudf::groupby_aggregation>());
        }
        auto res = gb.aggregate(reqs, stream, mr);
        cudf::column_view counts = res.second[0].results[0]->view();
        std::vector<cudf::column_view> per_group = {counts};
        if (by_first) per_group.push_back(res.second[1].results[0]->view());
        auto rep = cudf::repeat(cudf::table_view(per_group), counts, stream, mr);
        auto cols = rep->release();
        group_rows = std::move(cols[0]);
        if (by_first) group_first = std::move(cols[1]);
    }

    // keep = rank0 < size, i.e. rank <= size (sizes are whole numbers). The
    // size is dplyr's get_slice_size() in FLOAT64, so Inf works; it needs no
    // clamp, since a size below 0 keeps nothing and one past the group keeps all.
    ColumnPtr keep;
    if (!size_per_row) {
        // n >= 0: one size for every group
        const double whole = std::floor(amount);
        const int32_t size = whole >= static_cast<double>(INT32_MAX) ? INT32_MAX
                                                                     : static_cast<int32_t>(whole);
        keep = binop(rank0->view(), cudf::numeric_scalar<int32_t>(size, true, stream, mr),
                     cudf::binary_operator::LESS, bool8);
    } else {
        ColumnPtr gs = cudf::cast(group_rows->view(), f64, stream, mr);
        const cudf::numeric_scalar<double> amount_s(amount, true, stream, mr);
        ColumnPtr size;  // amount * rows for a prop, plus the rows when negative
        if (is_prop) size = binop(gs->view(), amount_s, cudf::binary_operator::MUL, f64);
        if (amount < 0) {
            size = size ? binop(gs->view(), size->view(), cudf::binary_operator::ADD, f64)
                        : binop(gs->view(), amount_s, cudf::binary_operator::ADD, f64);
        }
        size = cudf::unary_operation(
            size->view(), amount >= 0 ? cudf::unary_operator::FLOOR : cudf::unary_operator::CEIL,
            stream, mr);
        gs.reset();
        ColumnPtr r = cudf::cast(rank0->view(), f64, stream, mr);
        keep = binop(r->view(), size->view(), cudf::binary_operator::LESS, bool8);
    }
    rank0.reset();

    if (na_rm && has_missing) {
        ColumnPtr present = cudf::is_valid(sorted_key, stream, mr);
        keep = binop(keep->view(), present->view(), cudf::binary_operator::LOGICAL_AND, bool8);
    }

    // Survivors, still in (group, rank) order; by= puts the groups in order of
    // their first row (stable, so each group keeps its rank order)
    std::vector<cudf::column_view> carried = {order->view()};
    if (by_first) carried.push_back(group_first->view());
    std::unique_ptr<cudf::table> kept =
        cuplyr::apply_retention_mask(cudf::table_view(carried), keep->view(), stream, mr);
    std::vector<ColumnPtr> kept_cols = kept->release();
    ColumnPtr positions = std::move(kept_cols[0]);
    if (by_first && positions->size() > 1) {
        ColumnPtr by_group = cudf::stable_sorted_order(
            cudf::table_view({kept_cols[1]->view()}), {cudf::order::ASCENDING},
            {cudf::null_order::AFTER}, stream, mr);
        positions = gather_column(positions->view(), by_group->view(), stream, mr);
    }
    return make_gpu_table_xptr(gather_rows(view, positions->view(), stream, mr));
}
