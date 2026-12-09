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
#include <cudf/scalar/scalar.hpp>
#include <cudf/search.hpp>
#include <cudf/types.hpp>

#include <cudf/utilities/default_stream.hpp>

#include <Rcpp.h>
#include <cuda_runtime.h>

#include "cuda_utils.hpp"
#include "cuplyr_compat.hpp"

#include <algorithm>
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
// some group (overflowed_sum_rows()) is replayed on the host for those groups
// only, as R's rsum() / real_mean() (src/main/summary.c) do it: the group's
// non-null values in input row order, the same long double arithmetic. Such a
// group gets base R's sum() or mean() bit for bit; a group whose plain sum is
// finite keeps the parallel sum. Normal-path cost: a host read of the k-row
// result up to kSumHostCheckRows rows, else one SUM reduction of it; the replay
// (a get_groups() of the values, and a host copy of the flagged groups'
// values) happens only after an overflow.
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

// R's rsum() over the non-null values `visit` feeds, left to right.
template <class Visit>
inline double r_sum_replay(Visit&& visit) {
    long double s = 0.0L;
    visit([&](double x) { s += x; });
    if (s > DBL_MAX) return std::numeric_limits<double>::infinity();
    if (s < -DBL_MAX) return -std::numeric_limits<double>::infinity();
    return static_cast<double>(s);
}

// R's real_mean() over the `n` non-null values `visit` feeds (it may be called
// up to three times, each pass in the same order). Every type is R's: `x / n`
// is a double division added to a long double, `x - s` and the divisions of the
// correction are long double.
template <class Visit>
inline double r_mean_replay(Visit&& visit, int64_t n) {
    long double s = 0.0L;
    visit([&](double x) { s += x; });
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

// The rows [begin, end) of one group of a FLOAT64 column, in input row order,
// as a source of its non-null values for r_sum_replay() / r_mean_replay().
// `rows` holds each row's position in the input. When it is ascending over the
// segment (the usual case: the grouping keeps rows in input order) the values
// stream through the host in chunks of kReplayChunk rows, once per pass; if it
// isn't, nothing depends on cudf's sort being stable: the segment is copied
// whole and ordered by `rows` on the host.
class ReplaySegment {
public:
    static constexpr cudf::size_type kReplayChunk = 1 << 20;

    ReplaySegment(cudf::column_view const& values, cudf::column_view const& rows,
                  cudf::size_type begin, cudf::size_type end)
        : values_(values), begin_(begin), end_(end) {
        std::vector<int32_t> buf;
        int32_t prev = std::numeric_limits<int32_t>::min();
        bool ascending = true;
        for (cudf::size_type b = begin; b < end && ascending; b += kReplayChunk) {
            const cudf::size_type m = std::min(kReplayChunk, end - b);
            buf.resize(static_cast<size_t>(m));
            copy_to_host(buf.data(), rows.data<int32_t>() + b, buf.size() * sizeof(int32_t),
                         "overflow replay row copy");
            for (int32_t r : buf) {
                if (r < prev) { ascending = false; break; }
                prev = r;
            }
        }
        if (ascending) return;
        // out of order: copy the whole segment, order it, drop the nulls
        const cudf::size_type m = end - begin;
        std::vector<int32_t> all_rows(static_cast<size_t>(m));
        copy_to_host(all_rows.data(), rows.data<int32_t>() + begin, all_rows.size() * sizeof(int32_t),
                     "overflow replay row copy");
        std::vector<cudf::size_type> pos(static_cast<size_t>(m));
        for (cudf::size_type i = 0; i < m; ++i) pos[static_cast<size_t>(i)] = i;
        std::sort(pos.begin(), pos.end(), [&](cudf::size_type a, cudf::size_type b) {
            return all_rows[static_cast<size_t>(a)] < all_rows[static_cast<size_t>(b)];
        });
        std::vector<double> raw(static_cast<size_t>(m));
        std::vector<char> valid(static_cast<size_t>(m), 1);
        read_chunk(0, m, raw.data(), valid.data());
        whole_.reserve(static_cast<size_t>(m));
        for (cudf::size_type i : pos) {
            if (valid[static_cast<size_t>(i)]) whole_.push_back(raw[static_cast<size_t>(i)]);
        }
        loaded_ = true;
    }

    // f(x) for every non-null value, in input row order.
    template <class F>
    void visit(F&& f) const {
        if (loaded_) {
            for (double x : whole_) f(x);
            return;
        }
        std::vector<double> raw;
        std::vector<char> valid;
        for (cudf::size_type b = 0; b < end_ - begin_; b += kReplayChunk) {
            const cudf::size_type m = std::min(kReplayChunk, end_ - begin_ - b);
            raw.resize(static_cast<size_t>(m));
            valid.assign(static_cast<size_t>(m), 1);
            read_chunk(b, m, raw.data(), valid.data());
            for (cudf::size_type i = 0; i < m; ++i) {
                if (valid[static_cast<size_t>(i)]) f(raw[static_cast<size_t>(i)]);
            }
        }
    }

    // The number of non-null values.
    int64_t count() const {
        int64_t n = 0;
        visit([&](double) { ++n; });
        return n;
    }

private:
    // `m` values from the segment's row `from`, and their validity (left at 1
    // when the column has no null mask).
    void read_chunk(cudf::size_type from, cudf::size_type m, double* out, char* valid) const {
        const cudf::size_type first = begin_ + from;
        copy_to_host(out, values_.data<double>() + first, static_cast<size_t>(m) * sizeof(double),
                     "overflow replay value copy");
        if (!values_.nullable()) return;
        const int64_t bit0 = static_cast<int64_t>(values_.offset()) + first;
        const int64_t w0 = bit0 / 32;
        const int64_t w1 = (bit0 + m - 1) / 32;
        std::vector<cudf::bitmask_type> words(static_cast<size_t>(w1 - w0 + 1));
        copy_to_host(words.data(), values_.null_mask() + w0, words.size() * sizeof(cudf::bitmask_type),
                     "overflow replay validity copy");
        for (cudf::size_type i = 0; i < m; ++i) {
            const int64_t bit = bit0 + i - w0 * 32;
            valid[static_cast<size_t>(i)] = (words[static_cast<size_t>(bit / 32)] >> (bit % 32)) & 1u;
        }
    }

    cudf::column_view values_;
    cudf::size_type begin_, end_;
    bool loaded_ = false;
    std::vector<double> whole_;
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

// `sum` is the SUM column of a groupby result, `mean` whether the aggregation
// is a mean() (the replay then gives the mean), `values` the column the request
// read. `first_keys` are the result keys of the call that produced `sum`,
// `same_order`: gb is sorted::YES, so get_groups() returns its groups in the
// result's order (or there is one group); otherwise the groups are aligned by
// sorting both key tables (their rows are the same unique set, so equal ranks
// pair up). `row_order`: the input position of each row of `values` when those
// are not the rows in input order (the window path gathers them by group and
// order columns); nullptr when they are.
inline SumRescan rescan_overflowed_sum(cudf::column_view const& sum, cudf::groupby::groupby& gb,
                                       cudf::column_view const& values,
                                       cudf::table_view const& first_keys, bool same_order,
                                       bool mean, cudf::column_view const* row_order = nullptr) {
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

    // the rows of each group in input order
    std::unique_ptr<cudf::column> seq;
    if (!row_order) {
        seq = cudf::sequence(values.size(), cudf::numeric_scalar<int32_t>(0, true),
                             cudf::numeric_scalar<int32_t>(1, true));
    }
    cudf::column_view rows = row_order ? *row_order : seq->view();
    auto groups = gb.get_groups(cudf::table_view({values, rows}));
    const auto& offsets = groups.offsets;
    const cudf::size_type G = offsets.empty() ? 0 : static_cast<cudf::size_type>(offsets.size()) - 1;
    if (G != k) Rcpp::stop("overflow replay: %d groups for %d result rows", G, k);
    cudf::column_view gvalues = groups.values->view().column(0);
    cudf::column_view grows = groups.values->view().column(1);

    // result row -> group of get_groups(): identity, or by the sorted keys
    std::vector<int32_t> group_of(static_cast<size_t>(k));
    for (cudf::size_type r = 0; r < k; ++r) group_of[static_cast<size_t>(r)] = r;
    if (!same_order && k > 1) {
        std::vector<int32_t> firsts(static_cast<size_t>(G));
        for (cudf::size_type g = 0; g < G; ++g) firsts[static_cast<size_t>(g)] = offsets[static_cast<size_t>(g)];
        auto first_col = column_from_host(cudf::type_id::INT32, firsts.data(), G, sizeof(int32_t));
        auto distinct = cudf::gather(groups.keys->view(), first_col->view(),
                                     cudf::out_of_bounds_policy::DONT_CHECK);
        auto perm1 = cudf::sorted_order(first_keys);
        auto perm2 = cudf::sorted_order(distinct->view());
        std::vector<int32_t> p1(static_cast<size_t>(k)), p2(static_cast<size_t>(k));
        copy_to_host(p1.data(), perm1->view().data<int32_t>(), p1.size() * sizeof(int32_t),
                     "overflow replay order copy");
        copy_to_host(p2.data(), perm2->view().data<int32_t>(), p2.size() * sizeof(int32_t),
                     "overflow replay order copy");
        for (cudf::size_type i = 0; i < k; ++i) {
            group_of[static_cast<size_t>(p1[static_cast<size_t>(i)])] = p2[static_cast<size_t>(i)];
        }
    }

    std::vector<double> value(static_cast<size_t>(k), 0.0);
    std::vector<int8_t> replace(static_cast<size_t>(k), 0);
    for (cudf::size_type r = 0; r < k; ++r) {
        if (!flagged[static_cast<size_t>(r)]) continue;
        const cudf::size_type g = group_of[static_cast<size_t>(r)];
        ReplaySegment seg(gvalues, grows, offsets[static_cast<size_t>(g)],
                          offsets[static_cast<size_t>(g) + 1]);
        const int64_t n = seg.count();
        if (n == 0) continue;  // all null: the caller's own rule for an empty group stays
        value[static_cast<size_t>(r)] =
            mean ? r_mean_replay([&](auto&& f) { seg.visit(f); }, n)
                 : r_sum_replay([&](auto&& f) { seg.visit(f); });
        replace[static_cast<size_t>(r)] = 1;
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
