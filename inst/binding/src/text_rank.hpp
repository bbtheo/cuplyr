// Text sort keys as INT32 ranks. libcudf sorts strings with a comparison sort that
// reads the characters at every step; when the values repeat it is much faster to
// encode the column, sort its distinct strings, and sort the rows by their string's
// rank (one integer key without nulls takes the radix sort).
//
// The route is sorted_path's Route::TextRank: its row threshold (default 10,000,
// gpu_sorted_min_rows()) and Site::TextRank, one hit per key column ranked. Only
// order and equality of the keys survive a rank, so a caller may replace a key by its
// rank only where nothing reads the key's own values.
#ifndef CUPLYR_TEXT_RANK_HPP
#define CUPLYR_TEXT_RANK_HPP

#include "column_utils.hpp"  // copy_to_host()
#include "sorted_path.hpp"

#include <cudf/column/column.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/reduction/approx_distinct_count.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/sorting.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <rmm/error.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <string>
#include <string_view>
#include <memory>
#include <utility>
#include <vector>

namespace cuplyr {

// The first sort key is ranked when its estimated distinct values are at most this share of
// its rows: text 75 % distinct still sorted in 0.80 of the string sort's time, 43 % in 0.60
// (1e6 rows, RTX 5070).
constexpr double kRankMaxShare = 0.8;

// A text key after other sort keys is another matter: the string sort compares it only
// between rows tied on the keys before it, and the sort after ranking is the same comparison
// sort over several keys, with integers in place of the text. text_rank_pays_after() weighs
// what ranking costs against the string comparisons it saves, with a model fitted on 100
// timed arrange() pairs, every text key ranked against none, and checked on 90 window pairs
// (RTX 5070; 1.2e4 to 1e6 rows; text of 1 to 26 bytes sharing a start of 0 to 17 bytes, 3 to
// 3e5 distinct values; keys before it of 4 to 1e5 values, the text independent of them or
// nested in them). In ms, with N = rows / 1e6:
//
//   ranked - string sort = kR0 + kR1 N + U sort(D) - kK N W
//   W = log2(q / p) U + log2(1 / q) (len + kC)
//   U = start + kC
//
// p and q are the distinct rows of the keys before and of those keys with the text, as shares
// of the rows; D the text's distinct values; len their mean length in bytes; start the bytes
// they share at their start. The first terms are the encode, the gather and the sort of the D
// strings: libcudf's string sort takes time per shared byte (U), and its time over D was
// measured (text_rank_sort_ms()). W is the bytes per row the string sort reads in the ties:
// log2(q / p) rounds between different strings, log2(1 / q) between equal ones. A key is
// ranked when the difference is below -kMargin N. With the bounds below, of the 69 measured
// pairs it ranks none was slower than the string sort (worst 1.00x) but two small tables of
// kRankFewValues (1.06x at 1e5 rows, 1.09x at 1.2e4); it left 11 wins of 10 to 19 % unranked.
constexpr double kR0 = -0.19, kR1 = 1.59, kK = 0.066, kC = 3.0, kMargin = 0.5;
// Bounds the model was not fitted beyond, and quick exits before the estimates it needs: never
// rank after keys with more than 10 % distinct rows (a unique id: the text is never compared),
// nor text with more than 30 % distinct values (the sort of the strings grows steeply there).
constexpr double kRankPrefixMaxShare = 0.1;
constexpr double kRankAfterMaxShare = 0.3;
// A text of at most 64 values, each with its keys before it repeated 20 times or more on average
// (q <= 5 %), is always ranked: sorting the values takes ~0.05 ms. Below kRankModelMinRows
// nothing else is: the model is least sure there, its sample and estimates cost 5-10 % of
// such a sort, and ranking won only for text of few values (0.85-1.09x) and once for 25-byte
// text of 1,000 values (0.87x) (2e4 and 1e5 rows).
constexpr double kRankFewValues = 64;
constexpr double kRankFewMaxShare = 0.05;
constexpr double kRankModelMinRows = 250000;

// The time in ms the sort of D distinct strings takes per byte of U: measured on the RTX 5070
// (0.04 ms for 4 short strings, 3.5 ms for 5,000 strings sharing 17 bytes, 28 ms for 7.5e5),
// interpolated in log2(D), then in proportion to D.
inline double text_rank_sort_ms(double D) {
    static constexpr double kAt[][2] = {{2, 0.009},     {4.6, 0.014},   {7.6, 0.023},  {10, 0.042}, {12.3, 0.126},
                                        {14.3, 0.171}, {16.6, 0.221}, {18.2, 0.495}, {19.5, 1.14}};
    constexpr std::size_t kLast = std::size(kAt) - 1;
    const double x = std::log2(std::max(D, 4.0));
    if (x >= kAt[kLast][0]) return kAt[kLast][1] * D / std::exp2(kAt[kLast][0]);
    std::size_t i = 1;
    while (x > kAt[i][0]) ++i;
    return kAt[i - 1][1] + (kAt[i][1] - kAt[i - 1][1]) * (x - kAt[i - 1][0]) / (kAt[i][0] - kAt[i - 1][0]);
}

// Estimated distinct rows of `keys`, nulls and NaN as the sort sees them.
inline double text_rank_distinct(const cudf::table_view& keys) {
    return std::max(1.0, static_cast<double>(cudf::approx_distinct_count(keys, 12, cudf::null_policy::INCLUDE,
                                                                         cudf::nan_policy::NAN_IS_VALID)
                                                 .estimate()));
}

// The mean length in bytes of the values of `key` and the bytes they all start with, from 64
// rows spread evenly over the column (nulls left out): a gather, and two waits for small
// copies back (about 0.05 ms). A sample can find a longer shared start than the column has
// when a few values differ; the model wants what most comparisons read, which that is.
struct TextShape {
    double mean_bytes = 0;
    double shared_prefix = 0;
};
inline TextShape text_shape(const cudf::column_view& key) {
    const cudf::size_type m = std::min<cudf::size_type>(64, key.size());
    std::vector<cudf::size_type> rows(static_cast<std::size_t>(m));
    for (cudf::size_type r = 0; r < m; ++r) rows[static_cast<std::size_t>(r)] = r * (key.size() / m);
    auto map = column_from_host(cudf::type_to_id<cudf::size_type>(), rows, "text_rank sample");
    auto sample = std::move(cudf::gather(cudf::table_view({key}), map->view())->release()[0]);
    const cudf::column_view col = sample->view();
    const cudf::strings_column_view sv(col);
    const cudaStream_t stream = raw_stream(cudf::get_default_stream());
    // the offsets and the null mask, then the characters
    std::vector<std::int64_t> off(static_cast<std::size_t>(m) + 1);
    std::vector<std::int32_t> off32;
    std::vector<cudf::bitmask_type> mask;
    if (sv.offsets().type().id() == cudf::type_id::INT64) {
        check_cuda(cudaMemcpyAsync(off.data(), sv.offsets().data<std::int64_t>(), off.size() * sizeof(std::int64_t),
                                   cudaMemcpyDeviceToHost, stream), "text_rank sample");
    } else {
        off32.resize(off.size());
        check_cuda(cudaMemcpyAsync(off32.data(), sv.offsets().data<std::int32_t>(), off32.size() * sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, stream), "text_rank sample");
    }
    if (col.nullable()) {
        mask.resize(static_cast<std::size_t>(cudf::num_bitmask_words(m)));
        check_cuda(cudaMemcpyAsync(mask.data(), col.null_mask(), mask.size() * sizeof(cudf::bitmask_type),
                                   cudaMemcpyDeviceToHost, stream), "text_rank sample");
    }
    check_cuda(cudaStreamSynchronize(stream), "text_rank sample");
    if (!off32.empty()) std::copy(off32.begin(), off32.end(), off.begin());
    std::string chars(static_cast<std::size_t>(off.back() - off.front()), '\0');
    copy_to_host(chars.data(), sv.chars_begin(cudf::get_default_stream()) + off.front(), chars.size(),
                 "text_rank sample");
    double bytes = 0, valid = 0;
    std::string_view first;
    std::size_t shared = 0;
    for (std::size_t r = 0; r < static_cast<std::size_t>(m); ++r) {
        if (!mask.empty() && !cudf::bit_is_set(mask.data(), static_cast<cudf::size_type>(r))) continue;
        const std::string_view v(chars.data() + (off[r] - off.front()), static_cast<std::size_t>(off[r + 1] - off[r]));
        if (valid == 0) {
            first = v;
            shared = v.size();
        } else {
            std::size_t i = 0;
            while (i < shared && i < v.size() && v[i] == first[i]) ++i;
            shared = i;
        }
        bytes += static_cast<double>(v.size());
        ++valid;
    }
    if (valid == 0) return {};
    return {bytes / valid, static_cast<double>(shared)};
}

// Is ranking the text key `key` cheaper than the string sort, when the sort keys `prefix` come
// before it? (The model above.) Estimates only what the decision still needs: the distinct
// rows of `prefix` and of `key` first, which settle most keys; then a sample of the text; the
// distinct rows of both together last, only when the bounds on q leave the answer open.
inline bool text_rank_pays_after(const cudf::table_view& prefix, const cudf::column_view& key) {
    const double n = key.size();
    const double N = n / 1e6;
    const double p = text_rank_distinct(prefix) / n;
    if (p > kRankPrefixMaxShare) return false;
    const double D = std::max(1.0, static_cast<double>(cudf::approx_distinct_count(cudf::table_view({key})).estimate()));
    if (D > kRankAfterMaxShare * n) return false;
    // q lies between q_min (the text or the keys before, whichever has more values) and q_max
    // (every value of the keys before with every string)
    const double q_min = std::max(p, D / n);
    const double q_max = std::min(1.0, p * D);
    const bool few = D <= kRankFewValues;
    if (few && q_max <= kRankFewMaxShare) return true;
    if (n < kRankModelMinRows) return false;
    const TextShape shape = text_shape(key);
    const double U = shape.shared_prefix + kC;
    const double sort_ms = kR0 + kR1 * N + U * text_rank_sort_ms(D);
    const auto pays = [&](double q) {  // ranked - string sort < -kMargin N
        const double W = std::log2(q / p) * U + std::log2(1 / q) * (shape.mean_bytes + kC);
        return sort_ms - kK * N * W < -kMargin * N;
    };
    // W falls as q grows (shared_prefix <= mean_bytes): q_min is the best case, q_max the worst
    if (!pays(q_min)) return false;
    if (pays(q_max)) return true;
    std::vector<cudf::column_view> both(prefix.begin(), prefix.end());
    both.push_back(key);
    const double q = std::clamp(text_rank_distinct(cudf::table_view(both)) / n, q_min, q_max);
    return (few && q <= kRankFewMaxShare) || pays(q);
}

// The rank of every row's string among the column's distinct strings, in libcudf's
// string (byte) order, with the column's nulls: a key that sorts and ties exactly as
// `key` does. `prefix` holds the sort keys before `key` (none for the first). nullptr when
// `key` is not text, has fewer rows than the route's threshold, has no value, is not worth
// ranking (the first key: estimated distinct values over kRankMaxShare of the rows; after
// other keys: text_rank_pays_after(); a threshold of 0 skips both), has codes that are not
// INT32, or the GPU has no room: sort the text itself then.
//
// Only a lack of GPU memory is absorbed (rmm::out_of_memory: what the pool, the async
// resource and gpu_oom_inject() throw). Everything the route made is owned by
// unique_ptrs, so it is freed on the way out, and no hit is counted. Any other error,
// a CUDA fault included (it reaches us as an rmm::bad_alloc), passes through.
inline std::unique_ptr<cudf::column> text_rank(const cudf::column_view& key, const cudf::table_view& prefix) {
    const cudf::size_type n = key.size();
    const int threshold = sorted_path::min_rows(sorted_path::Route::TextRank);
    if (key.type().id() != cudf::type_id::STRING || n < threshold || key.null_count() == n) return nullptr;
    try {
        if (threshold > 0) {
            const bool pays =
                prefix.num_columns() == 0
                    ? static_cast<double>(cudf::approx_distinct_count(cudf::table_view({key})).estimate()) <=
                          kRankMaxShare * n
                    : text_rank_pays_after(prefix, key);
            if (!pays) return nullptr;
        }
        auto dict = cudf::dictionary::encode(key);
        const cudf::column_view dv = dict->view();
        // (the indices are INT32 for any string column: the rows are fewer than 2^31)
        if (dv.num_children() != 2 || dv.child(0).type().id() != cudf::type_id::INT32) return nullptr;
        auto order = cudf::sorted_order(cudf::table_view({cudf::dictionary_column_view(dv).keys()}));
        auto rank = cudf::sorted_order(cudf::table_view({order->view()}));  // the inverse permutation
        // (gather() refuses a map with nulls, and the index under a null row can be anything)
        const cudf::column_view map(dv.child(0).type(), n, dv.child(0).head(), nullptr, 0, dv.offset());
        auto out = std::move(cudf::gather(cudf::table_view({rank->view()}), map,
                                          cudf::out_of_bounds_policy::NULLIFY)->release()[0]);
        if (key.null_count() > 0) {
            out->set_null_mask(cudf::copy_bitmask(key), key.null_count());
        } else {
            out->set_null_mask(rmm::device_buffer{}, 0);
        }
        sorted_path::hit(sorted_path::Site::TextRank);
        return out;
    } catch (const rmm::out_of_memory&) {
        return nullptr;
    }
}

// Is `key` a text key the route may rank (text_rank()'s checks that need no GPU work)?
inline bool text_rank_applies(const cudf::column_view& key) {
    return key.type().id() == cudf::type_id::STRING && key.size() >= sorted_path::min_rows(sorted_path::Route::TextRank) &&
           key.null_count() < key.size();
}

// Replace the text keys among keys[first, last), the sort's keys in order, by their ranks (the
// ranks live in `ranks`, which must outlive every use of `keys`). keys[0..first) are
// columns that do not sort (an ungrouped window's constant key); keys[last..) are not keys
// (a window's value columns). Each text key is judged with the keys before it (ranks already
// made stand in for earlier text). Once one is left as text (not worth it, or no GPU memory)
// the loop stops: a later key is compared only in the ties of that text too, so it has less
// to gain, and no estimate hashes that text again.
inline void rank_text_keys(std::vector<cudf::column_view>& keys, std::size_t first,
                           std::size_t last, std::vector<std::unique_ptr<cudf::column>>& ranks) {
    for (std::size_t k = first; k < last; ++k) {
        if (!text_rank_applies(keys[k])) continue;
        auto rank = text_rank(keys[k], cudf::table_view(std::vector<cudf::column_view>(keys.begin() + first,
                                                                                        keys.begin() + k)));
        if (!rank) break;
        ranks.push_back(std::move(rank));
        keys[k] = ranks.back()->view();
    }
}

}  // namespace cuplyr

#endif  // CUPLYR_TEXT_RANK_HPP
