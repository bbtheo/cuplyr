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

#include "sorted_path.hpp"

#include <cudf/column/column.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction/approx_distinct_count.hpp>
#include <cudf/sorting.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <rmm/error.hpp>

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace cuplyr {

// The share of distinct values above which a key is not ranked.
constexpr double kRankMaxShare = 0.8;
// The same share for the keys before a text key: the sort reads the text only between rows
// equal on those keys, and ranking it (about 3 ms per 1e6 rows) pays off only when many
// rows tie. Measured on 1e6 rows against the string sort (text of 5e4 distinct values,
// either 14 or 29 bytes long): ranking wins up to a prefix of 2 % distinct rows, loses from
// about 3 % (0.95x at 2 %, 1.12x at 5 %, 1.3x at 10 %, 2.2x at 100 %). Text of 20 distinct
// values still wins at 20 % and 3e4 rows of 500 values break even at 10 to 20 %: the cut-off
// is the one that never loses.
constexpr double kRankPrefixMaxShare = 0.02;

// The rank of every row's string among the column's distinct strings, in libcudf's
// string (byte) order, with the column's nulls: a key that sorts and ties exactly as
// `key` does. nullptr when `key` is not text, has fewer rows than the route's
// threshold, has no value, hardly repeats (estimated distinct values over
// kRankMaxShare of the rows; a threshold of 0 skips the estimate), has codes that
// are not INT32, or the GPU has no room: sort the text itself then.
//
// Only a lack of GPU memory is absorbed (rmm::out_of_memory: what the pool, the async
// resource and gpu_oom_inject() throw). Everything the route made is owned by
// unique_ptrs, so it is freed on the way out, and no hit is counted. Any other error,
// a CUDA fault included (it reaches us as an rmm::bad_alloc), passes through.
inline std::unique_ptr<cudf::column> text_rank(const cudf::column_view& key) {
    const cudf::size_type n = key.size();
    const int threshold = sorted_path::min_rows(sorted_path::Route::TextRank);
    if (key.type().id() != cudf::type_id::STRING || n < threshold || key.null_count() == n) return nullptr;
    try {
        if (threshold > 0 &&
            static_cast<double>(cudf::approx_distinct_count(cudf::table_view({key})).estimate()) > kRankMaxShare * n) {
            return nullptr;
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

// Do the sort keys `prefix` leave enough ties for the key after them to matter? The sort
// compares a key only between rows equal on every key before it, so a key after
// (nearly) unique keys is never read. Estimated distinct rows of the prefix, nulls and
// NaN as the sort sees them, at most kRankPrefixMaxShare of the rows. A threshold
// of 0 skips the estimate, as text_rank()'s own. No GPU memory for the estimate counts
// as "no".
inline bool text_rank_prefix_ties(const cudf::table_view& prefix) {
    if (sorted_path::min_rows(sorted_path::Route::TextRank) <= 0) return true;
    try {
        const double distinct = static_cast<double>(
            cudf::approx_distinct_count(prefix, 12, cudf::null_policy::INCLUDE, cudf::nan_policy::NAN_IS_VALID)
                .estimate());
        return distinct <= kRankPrefixMaxShare * prefix.num_rows();
    } catch (const rmm::out_of_memory&) {
        return false;
    }
}

// Replace the text keys among keys[first, last), the sort's keys in order, by their ranks (the
// ranks live in `ranks`, which must outlive every use of `keys`). keys[0..first) are
// columns that do not sort (an ungrouped window's constant key); keys[last..) are not keys
// (a window's value columns). A text key with keys before it is ranked only if those leave
// ties (text_rank_prefix_ties(); ranks already made stand in for earlier text keys). Once
// one is refused, every later key has a prefix that is at least as distinct: none is ranked.
inline void rank_text_keys(std::vector<cudf::column_view>& keys, std::size_t first,
                           std::size_t last, std::vector<std::unique_ptr<cudf::column>>& ranks) {
    for (std::size_t k = first; k < last; ++k) {
        if (!text_rank_applies(keys[k])) continue;
        if (k > first && !text_rank_prefix_ties(cudf::table_view(
                             std::vector<cudf::column_view>(keys.begin() + first, keys.begin() + k)))) {
            break;
        }
        if (auto rank = text_rank(keys[k])) {
            ranks.push_back(std::move(rank));
            keys[k] = ranks.back()->view();
        }
    }
}

}  // namespace cuplyr

#endif  // CUPLYR_TEXT_RANK_HPP
