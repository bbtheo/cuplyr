// src/zero_sign.hpp
//
// F67: the zero sign of a double sum(), mean() or cumsum(). R accumulates
// these from +0, and +0 + -0 is +0, so sum() and cumsum() never return -0
// (their values are whole multiples of 2^-1074, so they never round to zero
// either). mean() divides the sum by n, so it is -0 when a negative sum (a
// negative subnormal) rounds to zero on the division, and +0 when the sum is
// zero. cudf's reductions and scans start from the first value and give -0
// for an all -0 group or prefix. gpu_summarise() and gpu_window() unsign the
// SUM and, for a mean(), divide afterwards, never the mean itself; the
// rowwise sum()/mean() fold (rw_agg_f64 in expr_eval.hpp) adds the +0 to its
// first operand instead.
#ifndef CUPLYR_ZERO_SIGN_HPP
#define CUPLYR_ZERO_SIGN_HPP

#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/groupby.hpp>
#include <cudf/reduction.hpp>
#include <cudf/sorting.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/unary.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/search.hpp>
#include <cudf/types.hpp>

#include <cudf/utilities/default_stream.hpp>

#include <cuda_runtime.h>

#include "cuda_utils.hpp"
#include "cuplyr_compat.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace cuplyr {

// Whether a valid row of a FLOAT64 column holds -0. Its bits read as INT64
// are INT64_MIN, and no other double has them, so the search runs on a
// zero-copy INT64 view. (A double -0.0 needle wouldn't do: FLOAT64 equality
// matches +0, and cudf's numeric_scalar stores any value == 0 as +0.)
// contains() only compares valid rows. Cost: one read of the column and a
// host sync.
inline bool has_negative_zero(cudf::column_view const& v) {
    if (v.type().id() != cudf::type_id::FLOAT64) return false;
    if (v.size() == 0 || v.null_count() == v.size()) return false;
    auto bits = cudf::bit_cast(v, cudf::data_type{cudf::type_id::INT64});
    cudf::numeric_scalar<int64_t> needle(std::numeric_limits<int64_t>::min(), true);
    return cudf::contains(bits, needle);
}

// Adds +0 to every row, which turns -0 into +0 and changes nothing else
// (NaN, +-Inf and nulls pass through). Allocates a new column.
inline void add_plus_zero(std::unique_ptr<cudf::column>& col) {
    col = cudf::binary_operation(col->view(), cudf::numeric_scalar<double>(0.0, true),
                                 cudf::binary_operator::ADD, col->type());
}

// Turns every -0 of a FLOAT64 sum/cumsum result into +0 (or of the sum a
// mean() is about to divide; never of a mean itself, which can be a true -0).
// The pass allocates a column, so a result longer than kUnsignAlways rows (a
// row-length scan, a summarise() over many groups) is searched first and
// left alone when it has no -0; a short per-group result takes the pass
// unconditionally, which is cheaper than the search's host sync. A
// non-FLOAT64 column is left alone.
inline void unsign_zero_sum(std::unique_ptr<cudf::column>& col) {
    constexpr cudf::size_type kUnsignAlways = 1 << 16;
    if (col->type().id() != cudf::type_id::FLOAT64) return;
    if (col->size() > kUnsignAlways && !has_negative_zero(col->view())) return;
    add_plus_zero(col);
}

// #67: a double SUM that overflows. R adds in an 80-bit long double, so a sum
// whose partial sums leave the double range is still finite when its value
// fits (sum(c(1e308, 1e308, -1e308)) is 1e308), and a mean() of finite values
// is always finite. cudf adds in double and gives +-Inf. The rule: a SUM result
// with a +-Inf or NaN in some group is recomputed from the input scaled by 2^-31
// (power-of-two scaling is exact; cudf's size_type is int32, so the scaled sum
// of up to 2^31 finite doubles stays below 2^1024), and each such group takes
// scaled_sum * 2^31 (sum) or scaled_sum / count * 2^31 (mean). A group whose
// input holds an Inf or NaN gets the same Inf/NaN back from the scaled sum, so
// no input test is needed. Normal-path cost: a host read of the k-row
// result up to kSumHostCheckRows rows, else one SUM reduction of it
// (overflowed_sum_rows()); the n-row rescan happens only after an overflow.
constexpr double kSumScaleDown = 0x1p-31;
constexpr double kSumScaleUp = 0x1p31;
// Results up to this many rows are checked on the host (overflowed_sum_rows()): a
// 32 KB pageable copy. Not measured above that size, where the reduce stays.
constexpr cudf::size_type kSumHostCheckRows = 4096;

// BOOL8 mask of the rows of a FLOAT64 sum that are +-Inf or NaN, or nullptr when
// there is none (or the column isn't FLOAT64). Normal path: one SUM reduction of
// the k-row result and one host sync. A +-Inf or NaN row can never sum to a
// finite total (Inf + -Inf is NaN, and NaN stays NaN), so a finite total proves
// no group needs patching; only a non-finite total builds the mask. The total
// is a double sum itself, so k finite group sums can overflow it (two groups of
// 1e308): that sends a call to the mask, which finds no row, and costs time,
// never a wrong result.
inline std::unique_ptr<cudf::column> overflowed_sum_rows(cudf::column_view const& sum) {
    if (sum.type().id() != cudf::type_id::FLOAT64 || sum.size() == 0) return nullptr;
    // A small result (a grouped summarise at a few thousand groups) is cheaper to
    // read whole than to reduce: one copy and one sync, no kernels or temp storage.
    // Any non-finite value (also the garbage under a null row) takes the device
    // path below, which stays the source of truth.
    if (sum.size() <= kSumHostCheckRows) {
        std::vector<double> host(static_cast<size_t>(sum.size()));
        const cudaStream_t stream = raw_stream(cudf::get_default_stream());
        // A failed copy or sync throws (check_cuda() names the CUDA error, so a sticky
        // one reaches R as itself) rather than leaving it for the next CUDF_CHECK_CUDA.
        check_cuda(cudaMemcpyAsync(host.data(), sum.data<double>(), host.size() * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream),
                   "overflow check copy");
        check_cuda(cudaStreamSynchronize(stream), "overflow check sync");
        bool all_finite = true;
        for (double v : host) {
            if (!std::isfinite(v)) { all_finite = false; break; }
        }
        if (all_finite) return nullptr;
    }
    auto total = cudf::reduce(sum, *cudf::make_sum_aggregation<cudf::reduce_aggregation>(),
                              sum.type());
    auto* t = static_cast<cudf::numeric_scalar<double>*>(total.get());
    if (!t->is_valid() || std::isfinite(t->value())) return nullptr;
    auto mag = cudf::unary_operation(sum, cudf::unary_operator::ABS);
    // not finite: +-Inf, and NaN (a parallel add of +Inf and -Inf partial sums
    // gives NaN where R's sequential long double sum is finite or Inf)
    auto finite = cudf::binary_operation(
        mag->view(), cudf::numeric_scalar<double>(std::numeric_limits<double>::infinity(), true),
        cudf::binary_operator::LESS, cudf::data_type{cudf::type_id::BOOL8});
    auto mask = cudf::unary_operation(finite->view(), cudf::unary_operator::NOT);
    auto any = cudf::reduce(mask->view(), *cudf::make_any_aggregation<cudf::reduce_aggregation>(),
                            cudf::data_type{cudf::type_id::BOOL8});
    auto* b = static_cast<cudf::numeric_scalar<bool>*>(any.get());
    if (!b->is_valid() || !b->value()) return nullptr;
    return mask;
}

// `values` * 2^-31, the input of the recomputed sum.
inline std::unique_ptr<cudf::column> scale_sum_input(cudf::column_view const& values) {
    return cudf::binary_operation(values, cudf::numeric_scalar<double>(kSumScaleDown, true),
                                  cudf::binary_operator::MUL, cudf::data_type{cudf::type_id::FLOAT64});
}

// The per-group SUM of `values` scaled by 2^-31, in the row order of
// `first_keys` (the result keys of the call that produced the overflowed
// sum). `same_order`: gb is sorted::YES, so a second aggregate() call returns
// its groups in the same order (or there is one group); otherwise the groups
// may come back in another order, and the result is aligned by sorting both
// key tables (their rows are the same unique set, so equal ranks pair up).
inline std::unique_ptr<cudf::column> scaled_group_sums(
    cudf::groupby::groupby& gb, cudf::column_view const& values,
    cudf::table_view const& first_keys, bool same_order) {
    auto scaled = scale_sum_input(values);
    std::vector<cudf::groupby::aggregation_request> reqs(1);
    reqs[0].values = scaled->view();
    reqs[0].aggregations.push_back(cudf::make_sum_aggregation<cudf::groupby_aggregation>());
    auto [keys2, res] = gb.aggregate(reqs);
    auto sums = std::move(res[0].results[0]);
    if (same_order || first_keys.num_rows() <= 1) return sums;
    auto perm1 = cudf::sorted_order(first_keys);
    auto perm2 = cudf::sorted_order(keys2->view());
    auto ranked = cudf::gather(cudf::table_view({sums->view()}), perm2->view());
    auto out = cudf::scatter(ranked->view(), perm1->view(), ranked->view());
    return std::move(out->release()[0]);
}

// The overflow rescan of one double SUM, split from applying it so a caller can
// run the rescan while its groupby is alive (it needs `gb`) and the patch later.
// Both columns are null on the normal path.
struct SumRescan {
    std::unique_ptr<cudf::column> mask;    // rows of the SUM that are +-Inf or NaN
    std::unique_ptr<cudf::column> scaled;  // per-group SUM of the input * 2^-31
};

// `sum` is the SUM column of a groupby result; see scaled_group_sums() for the
// other arguments.
inline SumRescan rescan_overflowed_sum(cudf::column_view const& sum, cudf::groupby::groupby& gb,
                                       cudf::column_view const& values,
                                       cudf::table_view const& first_keys, bool same_order) {
    SumRescan out;
    out.mask = overflowed_sum_rows(sum);
    if (out.mask) out.scaled = scaled_group_sums(gb, values, first_keys, same_order);
    return out;
}

// result := mask ? scaled_sum [/ counts] * 2^31 : result. `counts` is the
// COUNT_VALID column of a mean (result is then the mean), nullptr for a sum.
inline void patch_overflowed_sums(std::unique_ptr<cudf::column>& result, cudf::column_view const& mask,
                                  cudf::column_view const& scaled_sum, cudf::column_view const* counts) {
    auto f64 = cudf::data_type{cudf::type_id::FLOAT64};
    std::unique_ptr<cudf::column> base;
    if (counts) base = cudf::binary_operation(scaled_sum, *counts, cudf::binary_operator::DIV, f64);
    auto up = cudf::binary_operation(base ? base->view() : scaled_sum,
                                     cudf::numeric_scalar<double>(kSumScaleUp, true),
                                     cudf::binary_operator::MUL, f64);
    result = cudf::copy_if_else(up->view(), result->view(), mask);
}

// patch_overflowed_sums() for a rescan; nothing when the sum didn't overflow.
inline void patch_overflowed_sums(std::unique_ptr<cudf::column>& result, SumRescan const& fix,
                                  cudf::column_view const* counts) {
    if (fix.mask) patch_overflowed_sums(result, fix.mask->view(), fix.scaled->view(), counts);
}

// The same for the cumsum() scan of ONE group (an ungrouped window), in scan
// order and before the sticky-NA rule nulls every row after the first NA.
// A running sum is -0 only where every value so far is -0 (x + y rounds to
// -0 only for -0 + -0), so a -0 at row i needs rows 0..i all -0: the first
// row decides. A first row that is NA makes every later row NA, so nothing
// needs fixing then either. Cost: one element to the host.
inline void unsign_zero_scan_one_group(std::unique_ptr<cudf::column>& col) {
    if (col->type().id() != cudf::type_id::FLOAT64 || col->size() == 0) return;
    auto head = cudf::get_element(col->view(), 0);
    auto* h = static_cast<cudf::numeric_scalar<double>*>(head.get());
    if (!h->is_valid()) return;
    const double v = h->value();
    if (v == 0.0 && std::signbit(v)) add_plus_zero(col);
}

} // namespace cuplyr

#endif // CUPLYR_ZERO_SIGN_HPP
