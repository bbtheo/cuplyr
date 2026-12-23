// zero_sign.hpp: a double sum(), mean() or cumsum() as R computes it where libcudf's plain
// one differs: the sign of a zero result, and a sum that overflows on the way.
//
// R accumulates from +0, and +0 + -0 is +0, so sum() and cumsum() never return -0. mean()
// divides the sum by n, so it is -0 only when a negative (subnormal) sum rounds to zero on
// the division. libcudf starts from the first value and gives -0 for an all -0 group or
// prefix. So the sum is unsigned and, for a mean(), divided afterwards; the mean itself is
// never touched. (The rowwise fold rw_agg_f64 in expr_eval.hpp adds the +0 to its first
// operand instead.)
#ifndef CUPLYR_ZERO_SIGN_HPP
#define CUPLYR_ZERO_SIGN_HPP

#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/groupby.hpp>
#include <cudf/reduction.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/search.hpp>
#include <cudf/sorting.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/default_stream.hpp>

#include <Rcpp.h>
#include <cuda_runtime.h>

#include "column_utils.hpp"
#include "cuda_utils.hpp"
#include "cuplyr_compat.hpp"
#include "groupby_aggs.hpp"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

namespace cuplyr {

// Does a valid row of a FLOAT64 column hold -0? Its bits are INT64_MIN as an INT64, and no
// other double's are, so the search runs on a zero-copy INT64 view. (A double -0.0 needle
// matches +0, and numeric_scalar stores any value == 0 as +0.) Cost: one read of the column
// and a host sync.
inline bool has_negative_zero(cudf::column_view const& v) {
    if (v.type().id() != cudf::type_id::FLOAT64) return false;
    if (v.size() == 0 || v.null_count() == v.size()) return false;
    auto bits = cudf::bit_cast(v, cudf::data_type{cudf::type_id::INT64});
    cudf::numeric_scalar<int64_t> needle(std::numeric_limits<int64_t>::min(), true);
    return cudf::contains(bits, needle);
}

// Adds +0 to every row: -0 becomes +0 and nothing else changes (NaN, +-Inf and nulls pass
// through). Allocates a new column.
inline void add_plus_zero(std::unique_ptr<cudf::column>& col) {
    col = cudf::binary_operation(col->view(), cudf::numeric_scalar<double>(0.0, true),
                                 cudf::binary_operator::ADD, col->type());
}

// Turns every -0 of a FLOAT64 sum or cumsum() into +0; any other column is left alone. The
// pass allocates a column, so a result longer than kUnsignAlways rows is searched first and
// left alone when it has no -0; for a short one the pass is cheaper than the search's sync.
inline void unsign_zero_sum(std::unique_ptr<cudf::column>& col) {
    constexpr cudf::size_type kUnsignAlways = 1 << 16;
    if (col->type().id() != cudf::type_id::FLOAT64) return;
    if (col->size() > kUnsignAlways && !has_negative_zero(col->view())) return;
    add_plus_zero(col);
}

// A double SUM that overflows. R adds in an 80-bit long double from the first row to the
// last, so a sum whose partial sums leave the double range is still finite when its value
// fits (sum(c(1e308, 1e308, -1e308)) is 1e308), and a mean() of finite values is always
// finite. libcudf adds in double, in no fixed order, and gives +-Inf or NaN. So a group
// whose SUM is +-Inf or NaN is settled as R's rsum() / real_mean() (src/main/summary.c) do
// it, bit for bit; every other group keeps the parallel sum. See rescan_overflowed_sum().

// Results up to this many rows are checked on the host: a 32 KB pageable copy. (Not measured
// above that size, where the reduce stays.)
constexpr cudf::size_type kSumHostCheckRows = 4096;

// BOOL8, FALSE where a FLOAT64 row is +-Inf or NaN (null where it is null).
inline std::unique_ptr<cudf::column> is_finite_double(cudf::column_view const& col) {
    auto mag = cudf::unary_operation(col, cudf::unary_operator::ABS);
    return cudf::binary_operation(
        mag->view(), cudf::numeric_scalar<double>(std::numeric_limits<double>::infinity(), true),
        cudf::binary_operator::LESS, cudf::data_type{cudf::type_id::BOOL8});
}

// BOOL8 mask of the rows of a FLOAT64 sum that are +-Inf or NaN, or nullptr when there is
// none (or the column isn't FLOAT64). One SUM reduction of the result settles the normal
// case: a +-Inf or NaN row never sums to a finite total (Inf + -Inf is NaN). A total of
// finite sums can overflow too; that costs the mask, which finds no row.
inline std::unique_ptr<cudf::column> overflowed_sum_rows(cudf::column_view const& sum) {
    if (sum.type().id() != cudf::type_id::FLOAT64 || sum.size() == 0) return nullptr;
    // Reading a small result whole is cheaper than reducing it (one copy and one sync, no
    // kernels). A non-finite value, also the garbage under a null row, takes the path below.
    if (sum.size() <= kSumHostCheckRows) {
        std::vector<double> host(static_cast<size_t>(sum.size()));
        const cudaStream_t stream = raw_stream(cudf::get_default_stream());
        check_cuda(cudaMemcpyAsync(host.data(), sum.data<double>(), host.size() * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream),
                   "overflow check copy");
        check_cuda(cudaStreamSynchronize(stream), "overflow check sync");
        if (std::all_of(host.begin(), host.end(), [](double v) { return std::isfinite(v); })) return nullptr;
    }
    auto total = cudf::reduce(sum, *cudf::make_sum_aggregation<cudf::reduce_aggregation>(),
                              sum.type());
    auto* t = static_cast<cudf::numeric_scalar<double>*>(total.get());
    if (!t->is_valid() || std::isfinite(t->value())) return nullptr;
    auto finite = is_finite_double(sum);
    auto mask = cudf::unary_operation(finite->view(), cudf::unary_operator::NOT);
    if (!any_true(mask->view())) return nullptr;
    return mask;
}

// The groups replayed on the host since the process started: tests read it (through
// gpu_sum_replay_groups()) to tell a group settled on the device from a replayed one.
inline std::atomic<int64_t>& sum_replay_counter() {
    static std::atomic<int64_t> n{0};
    return n;
}

// R's rsum() over the non-null values `visit` feeds, left to right; `n` gets their number.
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

// R's real_mean() over the non-null values `visit` feeds (called up to three times, each
// pass in the same order); `n_out` gets their number. Every type is R's: `x / n` is a double
// division added to a long double, `x - s` and the divisions of the correction are long
// double.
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

// `m` values of a FLOAT64 column from its row `from`, with their validity (1 for every row
// when the column has no null mask): two transfers.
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

// A group's values on the host, in input row order; visit() feeds the non-null ones.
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

// A group too long for one transfer batch: its values stay on the device, in input row
// order, and stream through the host in kReplayBatchRows chunks, once per pass.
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

// The settled values of the overflowed groups of one double SUM or mean(), kept apart from
// the result because computing them needs the groupby while patching can wait until it is
// freed. Both columns are null when nothing overflowed. `value` holds R's sum or mean (0 in
// the rows that keep theirs), `replace` (BOOL8, never null) marks the rows to take it.
struct SumRescan {
    std::unique_ptr<cudf::column> value;
    std::unique_ptr<cudf::column> replace;
};

// For two tables of the same distinct keys in different orders: the row of `b` holding each
// row's key of `a`. Two k-row sorts and two k-row copies to the host.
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

// `sum`: the SUM column of a groupby result; `mean`: it is about to be divided for a mean(),
// so settle the means; `values`: the column the request read.
// `first_keys`: the keys of the call that produced `sum`. `same_order`: `gb` is sorted::YES
// (or has one group), so its aggregate() and get_groups() return the groups in that call's
// order; otherwise they are aligned by sorting both key tables.
// `ordered`: get_groups() leaves a group's rows in input row order (a sorted::YES gb over
// the input itself). Otherwise the rows of the groups to replay are ordered by `row_order`,
// the input position of each row of `values` (a window's gathered table), or, without it, by
// their position in `values`.
//
// A long double sum of finite doubles can't overflow, so a group with a NaN or with both
// infinities is NaN and one with a single infinity is that infinity, for sum() and mean()
// alike (libcudf's own value can be wrong: +Inf next to negatives that overflow gives NaN).
// One more aggregate() settles those on the device: the MIN and MAX of the non-finite values
// (NaN read as 0) are both +Inf, or both -Inf, exactly when that infinity is the group's
// only non-finite value, and null when the group has none. Only a group of finite values is
// replayed on the host. get_groups() (a stable sort of the keys on a sorted::NO gb) runs
// only then, and the rows of all such groups are copied in batches of kReplayBatchRows, so
// the number of transfers does not depend on the number of groups.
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

    // The MIN and MAX of each group's non-finite values (+-Inf as is, a NaN as 0).
    std::vector<double> lo(static_cast<size_t>(k)), hi(static_cast<size_t>(k));
    std::vector<char> any_nonfinite(static_cast<size_t>(k)), hi_valid(static_cast<size_t>(k));
    std::vector<int32_t> stat_row(static_cast<size_t>(k));
    {
        std::unique_ptr<cudf::column> nonfinite;
        {
            auto is_finite = is_finite_double(values);
            // (a null value has a null mask row, which takes `values`: null)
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
        read_values(stats[0].results[0]->view(), 0, k, lo.data(), any_nonfinite.data());
        read_values(stats[0].results[1]->view(), 0, k, hi.data(), hi_valid.data());
        if (!same_order && k > 1) {
            stat_row = align_key_rows(first_keys, keys2->view());
        } else {
            std::iota(stat_row.begin(), stat_row.end(), 0);
        }
    }

    std::vector<double> value(static_cast<size_t>(k), 0.0);
    std::vector<int8_t> replace(static_cast<size_t>(k), 0);
    auto settle = [&](cudf::size_type r, double v) {
        value[static_cast<size_t>(r)] = v;
        replace[static_cast<size_t>(r)] = 1;
    };
    auto finish = [&] {
        out.value = column_from_host(cudf::type_id::FLOAT64, value, "overflow replay upload");
        out.replace = column_from_host(cudf::type_id::BOOL8, replace, "overflow replay upload");
        return std::move(out);
    };
    // the flagged result rows of a group of finite values
    std::vector<int32_t> finite_rows;
    for (cudf::size_type r = 0; r < k; ++r) {
        if (!flagged[static_cast<size_t>(r)]) continue;
        const size_t s = static_cast<size_t>(stat_row[static_cast<size_t>(r)]);
        if (!any_nonfinite[s]) {
            finite_rows.push_back(r);
        } else {
            const bool one_infinity = lo[s] == hi[s] && std::isinf(lo[s]);
            settle(r, one_infinity ? lo[s] : std::numeric_limits<double>::quiet_NaN());
        }
    }
    if (finite_rows.empty()) return finish();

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
        auto distinct = distinct_group_keys(groups, "overflow replay upload");
        group_of = align_key_rows(first_keys, distinct->view());
    }

    // the groups to replay, in get_groups() order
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
        settle(r, v);
    };
    auto gather_column = [](cudf::column_view const& col, cudf::column_view const& map) {
        return std::move(cudf::gather(cudf::table_view({col}), map,
                                      cudf::out_of_bounds_policy::DONT_CHECK)->release()[0]);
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
                own = gather_column(col, at->view());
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
        auto map_col = column_from_host(cudf::type_id::INT32, map, "overflow replay upload");
        std::unique_ptr<cudf::column> batch;
        if (ordered) {
            batch = gather_column(gvalues, map_col->view());
        } else {
            auto picked = cudf::gather(cudf::table_view({gvalues, grows}), map_col->view(),
                                       cudf::out_of_bounds_policy::DONT_CHECK);
            auto seg_col = column_from_host(cudf::type_id::INT32, seg, "overflow replay upload");
            auto at = cudf::stable_sorted_order(
                cudf::table_view({seg_col->view(), picked->view().column(1)}));
            batch = gather_column(picked->view().column(0), at->view());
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
    return finish();
}

// Puts the settled values into `result` (the sum, or the divided mean).
inline void patch_overflowed_sums(std::unique_ptr<cudf::column>& result, SumRescan const& fix) {
    if (!fix.value) return;
    result = cudf::copy_if_else(fix.value->view(), result->view(), fix.replace->view());
}

// Appends the request of a double mean() of `values` and returns its index: [SUM,
// COUNT_VALID], what libcudf derives MEAN from, because the sum's zero sign has to be fixed
// before the division.
inline int add_split_mean(std::vector<cudf::groupby::aggregation_request>& requests,
                          cudf::column_view const& values) {
    const int at = add_request(requests, values, cudf::make_sum_aggregation<cudf::groupby_aggregation>());
    requests.back().aggregations.push_back(
        cudf::make_count_aggregation<cudf::groupby_aggregation>(cudf::null_policy::EXCLUDE));
    return at;
}

// The mean from that request's results, left in results[0].
inline void finish_split_mean(cudf::groupby::aggregation_result& r, SumRescan const& fix) {
    unsign_zero_sum(r.results[0]);
    r.results[0] = cudf::binary_operation(r.results[0]->view(), r.results[1]->view(),
                                          cudf::binary_operator::DIV,
                                          cudf::data_type{cudf::type_id::FLOAT64});
    patch_overflowed_sums(r.results[0], fix);
}

// unsign_zero_sum() for the cumsum() scan of ONE group (an ungrouped window), before the
// sticky-NA rule: a running sum is -0 only where every value so far is -0, so the first row
// decides (an NA there makes every later row NA). Cost: one element to the host.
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
