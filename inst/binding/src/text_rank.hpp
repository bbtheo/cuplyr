// Text sort keys as INT32 ranks. libcudf sorts strings with a comparison sort that
// reads the characters at every step; when the values repeat it is much faster to
// encode the column, sort its distinct strings, and sort the rows by their string's
// rank (one integer key without nulls takes the radix sort).
//
// The route is sorted_path's Route::TextRank: its row threshold (default 10,000,
// gpu_sorted_min_rows()) and Site::TextRank, one hit per key column ranked. Only
// order and equality of the keys survive a rank, so a caller may replace a key by its
// rank only where nothing reads the key's own values.
//
// Only the key that leads the sort is ranked: arrange()'s first key, a window's first
// group key, an ungrouped window's first order key. A text key after other keys keeps
// the string sort, untouched (no estimate either): the sort compares it only between
// rows tied on the keys before it, and whether a rank pays there depends on those ties,
// the text's distinct values and its length, which no cheap estimate settled well.
#ifndef CUPLYR_TEXT_RANK_HPP
#define CUPLYR_TEXT_RANK_HPP

#include "sorted_path.hpp"

#include <cudf/column/column.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction/approx_distinct_count.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/sorting.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <rmm/error.hpp>

#include <memory>
#include <utility>

namespace cuplyr {

// The leading key is ranked when its estimated distinct values are at most this share of
// its non-NA rows (the estimate leaves NA out): text 75 % distinct still sorted in 0.80 of
// the string sort's time, 43 % in 0.60, and with a quarter or half of the rows NA, 75 % of
// the others distinct, in 0.75-0.90 (1e6 rows, RTX 5070).
constexpr double kRankMaxShare = 0.8;

// ... and when at least this share of its rows are not NA. The string sort passes over NA
// rows cheaply, but the rank costs the same on every row: with 95 % NA a quarter of the
// others distinct ran 1.05x, with 99 % NA 1.1-1.3x, while 80 % NA still sorted in 0.70-0.96
// of the time. A key this sparse is refused before the estimate, which it would not repay.
constexpr double kRankMinValues = 0.2;

// What a rank holds on a NA row of the key. Keep: null, as the key (a reader counts or
// skips the nulls). Last / LastDescending: a rank past every other on the side the sort
// puts last, the number of distinct strings for an ASCENDING key with nulls AFTER, -1 for
// a DESCENDING one with nulls BEFORE. NA rows then tie with each other and follow every
// value, as they do as nulls, and the rank has no null mask: libcudf sorts a single
// INT32 key without nulls with its radix sort, 1e6 rows about 1 ms faster than with them.
enum class RankNulls { Keep, Last, LastDescending };

// The rank of every row's string among the column's distinct strings, in libcudf's
// string (byte) order, NA rows as `nulls` says: a key that sorts and ties exactly as
// `key` does. Callers pass the key that leads the sort only. nullptr when `key` is not
// text, has fewer rows than the route's threshold, has no value, is mostly NA (non-NA
// rows under kRankMinValues of the rows), hardly repeats (estimated distinct values over
// kRankMaxShare of the non-NA rows; a threshold of 0 skips both tests), has codes that are
// not INT32, or the GPU has no room: sort the text itself then.
//
// Only a lack of GPU memory is absorbed (rmm::out_of_memory: what the pool, the async
// resource and gpu_oom_inject() throw). Everything the route made is owned by
// unique_ptrs, so it is freed on the way out, and no hit is counted. Any other error,
// a CUDA fault included (it reaches us as an rmm::bad_alloc), passes through.
inline std::unique_ptr<cudf::column> text_rank(const cudf::column_view& key,
                                               RankNulls nulls = RankNulls::Keep) {
    const cudf::size_type n = key.size();
    const int threshold = sorted_path::min_rows(sorted_path::Route::TextRank);
    if (key.type().id() != cudf::type_id::STRING || n < threshold || key.null_count() == n) return nullptr;
    try {
        const cudf::size_type values = n - key.null_count();
        if (threshold > 0 &&
            (values < kRankMinValues * n ||
             static_cast<double>(cudf::approx_distinct_count(cudf::table_view({key})).estimate()) >
                 kRankMaxShare * values)) {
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
            if (nulls != RankNulls::Keep) {
                // (`order` has one row per distinct string: its size is past every rank)
                const cudf::numeric_scalar<int32_t> past(
                    nulls == RankNulls::Last ? static_cast<int32_t>(order->size()) : -1);
                out = cudf::replace_nulls(out->view(), past);
                out->set_null_mask(rmm::device_buffer{}, 0);
            }
        } else {
            out->set_null_mask(rmm::device_buffer{}, 0);
        }
        sorted_path::hit(sorted_path::Site::TextRank);
        return out;
    } catch (const rmm::out_of_memory&) {
        return nullptr;
    }
}

}  // namespace cuplyr

#endif  // CUPLYR_TEXT_RANK_HPP
