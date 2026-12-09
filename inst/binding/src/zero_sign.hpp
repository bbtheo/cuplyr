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
#include <cudf/filling.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/replace.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/groupby.hpp>
#include <cudf/reduction.hpp>
#include <cudf/sorting.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/span.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/search.hpp>
#include <cudf/types.hpp>

#include <cudf/utilities/default_stream.hpp>

#include <Rcpp.h>
#include <cuda_runtime.h>

#include "cuda_utils.hpp"
#include "cuplyr_compat.hpp"

#include <algorithm>
#include <atomic>
#include <cfloat>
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

// #67, #263: a double SUM that overflows. R adds in an 80-bit long double from
// the first row to the last, so a sum whose partial sums leave the double range
// is still finite when its value fits (sum(c(1e308, 1e308, -1e308)) is 1e308,
// and 2000 values of 1e308 followed by 2000 of -1e308 give exactly 0), and a
// mean() of finite values is always finite. cudf adds in double, in no fixed
// order, and gives +-Inf or NaN. The rule: a SUM result with a +-Inf or NaN in
// some group (overflowed_sum_rows()) is settled for those groups only, as R's
// rsum() / real_mean() (src/main/summary.c) do it. A group holding a NaN or an
// infinity is NaN or that infinity, found on the device; a group of finite
// values is replayed on the host: its non-null values in input row order, the
// same long double arithmetic. Such a group gets base R's sum() or mean() bit
// for bit; a group whose plain sum is finite keeps the parallel sum. Normal-path
// cost: a host read of the k-row result up to kSumHostCheckRows rows, else one
// SUM reduction of it. After an overflow: one more aggregate() on the groupby
// (rescan_overflowed_sum()), and only when a flagged group holds finite values
// only, get_groups() and batched host copies of those groups' values.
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

// The groups replayed on the host since the process started (sum_replay_groups()
// in R): tests read it to tell a group settled on the device from a replayed one.
inline std::atomic<int64_t>& sum_replay_counter() {
    static std::atomic<int64_t> n{0};
    return n;
}

// R's rsum() over the non-null values `visit` feeds, left to right. `n` gets how
// many there were.
template <class Visit>
inline double r_sum_replay(Visit&& visit, int64_t* n) {
    long double s = 0.0L;
    int64_t count = 0;
    visit([&](double x) { s += x; ++count; });
    *n = count;
    if (s > DBL_MAX) return std::numeric_limits<double>::infinity();
    if (s < -DBL_MAX) return -std::numeric_limits<double>::infinity();
    return static_cast<double>(s);
}

// R's real_mean() over the non-null values `visit` feeds (it may be called up
// to three times, each pass in the same order; the first one counts them, `n`).
// Every type is R's: `x / n` is a double division added to a long double,
// `x - s` and the divisions of the correction are long double.
template <class Visit>
inline double r_mean_replay(Visit&& visit, int64_t* n_out) {
    long double s = 0.0L;
    int64_t n = 0;
    visit([&](double x) { s += x; ++n; });
    *n_out = n;
    if (n == 0) return std::numeric_limits<double>::quiet_NaN();
    const bool finite_s = std::isfinite(static_cast<double>(s));
    if (finite_s) {
        s /= static_cast<long double>(n);
    } else {
        // infinite s, maybe just overflowed: try again with smaller terms
        s = 0.0L;
        visit([&](double x) { s += x / static_cast<double>(n); });
    }
    if (finite_s && std::isfinite(static_cast<double>(s))) {
        long double t = 0.0L;
        visit([&](double x) { t += (x - s); });
        s += t / static_cast<long double>(n);
    } else if (std::isfinite(static_cast<double>(s))) {
        long double t = 0.0L;
        visit([&](double x) { t += (x - s) / static_cast<long double>(n); });
        s += t;
    }
    return static_cast<double>(s);
}

// Device to host, synchronous; a failure names the CUDA error.
inline void copy_to_host(void* dst, const void* src, size_t bytes, const char* what) {
    if (bytes == 0) return;
    const cudaStream_t stream = raw_stream(cudf::get_default_stream());
    check_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream), what);
    check_cuda(cudaStreamSynchronize(stream), what);
}

// A FLOAT64 or INT32 or BOOL8 column of `n` rows from host memory.
inline std::unique_ptr<cudf::column> column_from_host(cudf::type_id id, void const* data,
                                                      cudf::size_type n, size_t width) {
    auto col = cudf::make_numeric_column(cudf::data_type{id}, n, cudf::mask_state::UNALLOCATED);
    if (n > 0) {
        check_cuda(cudaMemcpy(col->mutable_view().head(), data, static_cast<size_t>(n) * width,
                              cudaMemcpyHostToDevice),
                   "overflow replay upload");
    }
    return col;
}

// `m` values of a FLOAT64 column from its row `from`, with their validity (1
// for every row when the column has no null mask): two transfers.
inline void read_values(cudf::column_view const& col, cudf::size_type from, cudf::size_type m,
                        double* out, char* valid) {
    copy_to_host(out, col.data<double>() + from, static_cast<size_t>(m) * sizeof(double),
                 "overflow replay value copy");
    std::fill(valid, valid + m, static_cast<char>(1));
    if (!col.nullable() || m == 0) return;
    const int64_t bit0 = static_cast<int64_t>(col.offset()) + from;
    const int64_t w0 = bit0 / 32;
    const int64_t w1 = (bit0 + m - 1) / 32;
    std::vector<cudf::bitmask_type> words(static_cast<size_t>(w1 - w0 + 1));
    copy_to_host(words.data(), col.null_mask() + w0, words.size() * sizeof(cudf::bitmask_type),
                 "overflow replay validity copy");
    for (cudf::size_type i = 0; i < m; ++i) {
        const int64_t bit = bit0 + i - w0 * 32;
        valid[i] = (words[static_cast<size_t>(bit / 32)] >> (bit % 32)) & 1u;
    }
}

// A group's values on the host, in input row order: what r_sum_replay() and
// r_mean_replay() visit (the non-null ones).
struct HostRun {
    const double* raw;
    const char* valid;
    cudf::size_type m;
    template <class F>
    void visit(F&& f) const {
        for (cudf::size_type i = 0; i < m; ++i) {
            if (valid[i]) f(raw[i]);
        }
    }
};

// A group too long for one transfer batch: its values, in input row order, stay
// on the device and stream through the host in kReplayBatchRows chunks, once
// per pass.
constexpr cudf::size_type kReplayBatchRows = 1 << 22;

struct DeviceRun {
    cudf::column_view col;  // the group's values from row 0 on
    cudf::size_type m;
    template <class F>
    void visit(F&& f) const {
        std::vector<double> raw;
        std::vector<char> valid;
        for (cudf::size_type b = 0; b < m; b += kReplayBatchRows) {
            const cudf::size_type c = std::min(kReplayBatchRows, m - b);
            raw.resize(static_cast<size_t>(c));
            valid.resize(static_cast<size_t>(c));
            read_values(col, b, c, raw.data(), valid.data());
            HostRun{raw.data(), valid.data(), c}.visit(f);
        }
    }
};

// The replay of one overflowed double SUM or mean(), split from applying it so
// a caller can run it while its groupby is alive (it needs `gb`) and patch
// later. Both columns are null on the normal path. `value` holds, for each
// result row, base R's sum() or mean() of the group (0 elsewhere); `replace`
// (BOOL8, never null) marks the rows to take it: the flagged rows of a group
// with at least one non-null value.
struct SumRescan {
    std::unique_ptr<cudf::column> value;
    std::unique_ptr<cudf::column> replace;
};

// For result rows `a` and `b`, the same set of distinct keys in two orders, the
// row of `b` holding each row's key of `a`: both tables sorted, equal ranks
// pair up. Two k-row sorts and two k-row copies to the host.
inline std::vector<int32_t> align_key_rows(cudf::table_view const& a, cudf::table_view const& b) {
    const size_t k = static_cast<size_t>(a.num_rows());
    auto perm1 = cudf::sorted_order(a);
    auto perm2 = cudf::sorted_order(b);
    std::vector<int32_t> p1(k), p2(k), out(k);
    copy_to_host(p1.data(), perm1->view().data<int32_t>(), k * sizeof(int32_t),
                 "overflow replay order copy");
    copy_to_host(p2.data(), perm2->view().data<int32_t>(), k * sizeof(int32_t),
                 "overflow replay order copy");
    for (size_t i = 0; i < k; ++i) out[static_cast<size_t>(p1[i])] = p2[i];
    return out;
}

// `sum` is the SUM column of a groupby result, `mean` whether the aggregation
// is a mean() (the replay then gives the mean), `values` the column the request
// read. `first_keys` are the result keys of the call that produced `sum`,
// `same_order`: gb is sorted::YES, so another aggregate() and get_groups()
// return its groups in the result's order (or there is one group); otherwise
// the groups are aligned by sorting both key tables (align_key_rows()).
// `ordered`: a group's rows in get_groups() are in input row order (a
// sorted::YES gb; not the window path's gathered table). Otherwise they are
// ordered by `row_order`, the input position of each row of `values` (the
// window path), or, with none given, by their position in `values`; on the
// device, for the rows of the groups that need replaying only.
//
// A flagged group (its plain sum is +-Inf or NaN) is settled in one of two ways.
// R's long double sum of finite doubles can't overflow, so a group that holds a
// NaN, or both infinities, is NaN, and one holding one infinity is that
// infinity, for sum() and mean() alike (cudf's own value can be wrong: +Inf
// next to negatives that overflow gives NaN). One more aggregate() on `gb`
// settles those with no host copy of their values: the MIN and MAX of the
// values' non-finite rows, NaN read as 0 and finite rows as null, are both +Inf
// (or both -Inf) exactly when the group's only non-finite values are that
// infinity, and null when it has none. Only a group of finite values is
// replayed: get_groups() (on a sorted::NO gb a stable sort of every key column)
// runs only then, and those groups' rows are gathered into device buffers of up
// to kReplayBatchRows rows and copied to the host one buffer at a time (a longer
// group streams through the host), so the number of transfers does not depend
// on the number of flagged groups.
inline SumRescan rescan_overflowed_sum(cudf::column_view const& sum, cudf::groupby::groupby& gb,
                                       cudf::column_view const& values,
                                       cudf::table_view const& first_keys, bool same_order,
                                       bool mean, bool ordered,
                                       cudf::column_view const* row_order = nullptr) {
    SumRescan out;
    auto mask = overflowed_sum_rows(sum);
    if (!mask) return out;
    const cudf::size_type k = sum.size();
    if (values.type().id() != cudf::type_id::FLOAT64) {
        Rcpp::stop("overflow replay: the values are not FLOAT64");
    }

    // the flagged result rows (a null mask entry is not flagged)
    std::vector<int8_t> flagged(static_cast<size_t>(k));
    {
        auto m = mask->view().has_nulls()
                     ? cudf::replace_nulls(mask->view(), cudf::numeric_scalar<bool>(false, true))
                     : std::unique_ptr<cudf::column>();
        copy_to_host(flagged.data(), (m ? m->view() : mask->view()).data<int8_t>(), flagged.size(),
                     "overflow replay mask copy");
    }

    // The non-finite values per group: each row's value if it is +-Inf, 0 for a
    // NaN, null otherwise, and its MIN and MAX per group.
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> lo(static_cast<size_t>(k)), hi(static_cast<size_t>(k));
    std::vector<char> any_nonfinite(static_cast<size_t>(k));
    std::vector<int32_t> stat_row(static_cast<size_t>(k));
    {
        std::unique_ptr<cudf::column> nonfinite;
        {
            auto mag = cudf::unary_operation(values, cudf::unary_operator::ABS);
            auto is_finite = cudf::binary_operation(
                mag->view(), cudf::numeric_scalar<double>(inf, true), cudf::binary_operator::LESS,
                cudf::data_type{cudf::type_id::BOOL8});
            mag.reset();
            // a null mask row (a null value) takes `values`, which is null there
            auto kept = cudf::copy_if_else(cudf::numeric_scalar<double>(0.0, false), values,
                                           is_finite->view());
            nonfinite = cudf::replace_nans(kept->view(), cudf::numeric_scalar<double>(0.0, true));
        }
        std::vector<cudf::groupby::aggregation_request> req(1);
        req[0].values = nonfinite->view();
        req[0].aggregations.push_back(cudf::make_min_aggregation<cudf::groupby_aggregation>());
        req[0].aggregations.push_back(cudf::make_max_aggregation<cudf::groupby_aggregation>());
        auto [keys2, stats] = gb.aggregate(req);
        if (keys2->num_rows() != k) {
            Rcpp::stop("overflow replay: %d groups for %d result rows", keys2->num_rows(), k);
        }
        std::vector<char> lo_valid(static_cast<size_t>(k)), hi_valid(static_cast<size_t>(k));
        read_values(stats[0].results[0]->view(), 0, k, lo.data(), lo_valid.data());
        read_values(stats[0].results[1]->view(), 0, k, hi.data(), hi_valid.data());
        for (size_t r = 0; r < static_cast<size_t>(k); ++r) any_nonfinite[r] = lo_valid[r];
        if (!same_order && k > 1) {
            stat_row = align_key_rows(first_keys, keys2->view());
        } else {
            for (cudf::size_type r = 0; r < k; ++r) stat_row[static_cast<size_t>(r)] = r;
        }
    }

    std::vector<double> value(static_cast<size_t>(k), 0.0);
    std::vector<int8_t> replace(static_cast<size_t>(k), 0);
    // the flagged result rows of a group of finite values
    std::vector<int32_t> finite_rows;
    for (cudf::size_type r = 0; r < k; ++r) {
        if (!flagged[static_cast<size_t>(r)]) continue;
        const size_t s = static_cast<size_t>(stat_row[static_cast<size_t>(r)]);
        if (!any_nonfinite[s]) {
            finite_rows.push_back(r);
        } else if (lo[s] == hi[s] && std::isinf(lo[s])) {
            value[static_cast<size_t>(r)] = lo[s];
            replace[static_cast<size_t>(r)] = 1;
        } else {
            value[static_cast<size_t>(r)] = std::numeric_limits<double>::quiet_NaN();
            replace[static_cast<size_t>(r)] = 1;
        }
    }
    if (finite_rows.empty()) {
        out.value = column_from_host(cudf::type_id::FLOAT64, value.data(), k, sizeof(double));
        out.replace = column_from_host(cudf::type_id::BOOL8, replace.data(), k, sizeof(int8_t));
        return out;
    }

    // each group's rows (and their input positions, for the rows to order)
    std::unique_ptr<cudf::column> seq;
    if (!ordered && !row_order) {
        seq = cudf::sequence(values.size(), cudf::numeric_scalar<int32_t>(0, true),
                             cudf::numeric_scalar<int32_t>(1, true));
    }
    cudf::column_view rows = row_order ? *row_order : (seq ? seq->view() : values);
    auto groups = gb.get_groups(ordered ? cudf::table_view({values})
                                        : cudf::table_view({values, rows}));
    const auto& offsets = groups.offsets;
    const cudf::size_type G = offsets.empty() ? 0 : static_cast<cudf::size_type>(offsets.size()) - 1;
    if (G != k) Rcpp::stop("overflow replay: %d groups for %d result rows", G, k);
    cudf::column_view gvalues = groups.values->view().column(0);
    cudf::column_view grows = ordered ? gvalues : groups.values->view().column(1);

    // result row -> group of get_groups(): identity, or by the sorted keys
    std::vector<int32_t> group_of;
    if (!same_order && k > 1) {
        std::vector<int32_t> firsts(static_cast<size_t>(G));
        for (cudf::size_type g = 0; g < G; ++g) firsts[static_cast<size_t>(g)] = offsets[static_cast<size_t>(g)];
        auto first_col = column_from_host(cudf::type_id::INT32, firsts.data(), G, sizeof(int32_t));
        auto distinct = cudf::gather(groups.keys->view(), first_col->view(),
                                     cudf::out_of_bounds_policy::DONT_CHECK);
        group_of = align_key_rows(first_keys, distinct->view());
    }

    // the flagged groups of finite values, by group (get_groups() position)
    std::vector<std::pair<int32_t, int32_t>> finite;  // (group, result row)
    finite.reserve(finite_rows.size());
    for (int32_t r : finite_rows) {
        finite.emplace_back(group_of.empty() ? r : group_of[static_cast<size_t>(r)], r);
    }
    std::sort(finite.begin(), finite.end());

    auto replay = [&](cudf::size_type r, auto const& run) {
        int64_t n = 0;
        const double v = mean ? r_mean_replay([&](auto&& f) { run.visit(f); }, &n)
                              : r_sum_replay([&](auto&& f) { run.visit(f); }, &n);
        sum_replay_counter().fetch_add(1);
        if (n == 0) return;  // all null: the caller's own rule for an empty group stays
        value[static_cast<size_t>(r)] = v;
        replace[static_cast<size_t>(r)] = 1;
    };
    auto length = [&](size_t i) {
        const size_t g = static_cast<size_t>(finite[i].first);
        return static_cast<int64_t>(offsets[g + 1]) - offsets[g];
    };
    size_t i = 0;
    while (i < finite.size()) {
        const size_t g = static_cast<size_t>(finite[i].first);
        if (length(i) > kReplayBatchRows) {
            // a group longer than one batch: streamed from the device
            const cudf::size_type begin = offsets[g], end = offsets[g + 1];
            std::unique_ptr<cudf::column> own;
            cudf::column_view col = cudf::slice(gvalues, {begin, end})[0];
            if (!ordered) {
                auto at = cudf::stable_sorted_order(
                    cudf::table_view({cudf::slice(grows, {begin, end})[0]}));
                own = std::move(cudf::gather(cudf::table_view({col}), at->view(),
                                             cudf::out_of_bounds_policy::DONT_CHECK)->release()[0]);
                col = own->view();
            }
            replay(finite[i].second, DeviceRun{col, end - begin});
            ++i;
            continue;
        }
        // the groups that fit one batch, from here
        size_t j = i;
        int64_t m = 0;
        while (j < finite.size() && length(j) <= kReplayBatchRows && m + length(j) <= kReplayBatchRows) {
            m += length(j);
            ++j;
        }
        std::vector<int32_t> map, seg;
        map.reserve(static_cast<size_t>(m));
        if (!ordered) seg.reserve(static_cast<size_t>(m));
        std::vector<cudf::size_type> start(j - i + 1, 0);
        for (size_t t = i; t < j; ++t) {
            const size_t gt = static_cast<size_t>(finite[t].first);
            for (int32_t p = offsets[gt]; p < offsets[gt + 1]; ++p) {
                map.push_back(p);
                if (!ordered) seg.push_back(static_cast<int32_t>(t - i));
            }
            start[t - i + 1] = static_cast<cudf::size_type>(map.size());
        }
        auto map_col = column_from_host(cudf::type_id::INT32, map.data(),
                                        static_cast<cudf::size_type>(m), sizeof(int32_t));
        std::unique_ptr<cudf::column> batch;
        if (ordered) {
            batch = std::move(cudf::gather(cudf::table_view({gvalues}), map_col->view(),
                                           cudf::out_of_bounds_policy::DONT_CHECK)->release()[0]);
        } else {
            auto picked = cudf::gather(cudf::table_view({gvalues, grows}), map_col->view(),
                                       cudf::out_of_bounds_policy::DONT_CHECK);
            auto seg_col = column_from_host(cudf::type_id::INT32, seg.data(),
                                            static_cast<cudf::size_type>(m), sizeof(int32_t));
            auto at = cudf::stable_sorted_order(
                cudf::table_view({seg_col->view(), picked->view().column(1)}));
            batch = std::move(cudf::gather(cudf::table_view({picked->view().column(0)}), at->view(),
                                           cudf::out_of_bounds_policy::DONT_CHECK)->release()[0]);
        }
        map_col.reset();
        std::vector<double> raw(static_cast<size_t>(m));
        std::vector<char> valid(static_cast<size_t>(m));
        read_values(batch->view(), 0, static_cast<cudf::size_type>(m), raw.data(), valid.data());
        batch.reset();
        for (size_t t = i; t < j; ++t) {
            const cudf::size_type b = start[t - i];
            replay(finite[t].second, HostRun{raw.data() + b, valid.data() + b, start[t - i + 1] - b});
        }
        i = j;
    }
    out.value = column_from_host(cudf::type_id::FLOAT64, value.data(), k, sizeof(double));
    out.replace = column_from_host(cudf::type_id::BOOL8, replace.data(), k, sizeof(int8_t));
    return out;
}

// result := replace ? replayed value : result; nothing when the sum didn't overflow.
inline void patch_overflowed_sums(std::unique_ptr<cudf::column>& result, SumRescan const& fix) {
    if (!fix.value) return;
    result = cudf::copy_if_else(fix.value->view(), result->view(), fix.replace->view());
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
