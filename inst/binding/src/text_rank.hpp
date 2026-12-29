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
#include <cudf/sorting.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <rmm/error.hpp>

#include <memory>
#include <utility>

namespace cuplyr {

// The leading key is ranked when its estimated distinct values are at most this share of
// its rows: text 75 % distinct still sorted in 0.80 of the string sort's time, 43 % in 0.60
// (1e6 rows, RTX 5070).
constexpr double kRankMaxShare = 0.8;

// The rank of every row's string among the column's distinct strings, in libcudf's
// string (byte) order, with the column's nulls: a key that sorts and ties exactly as
// `key` does. Callers pass the key that leads the sort only. nullptr when `key` is not
// text, has fewer rows than the route's threshold, has no value, hardly repeats
// (estimated distinct values over kRankMaxShare of the rows; a threshold of 0 skips the
// estimate), has codes that are not INT32, or the GPU has no room: sort the text itself
// then.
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

}  // namespace cuplyr

#endif  // CUPLYR_TEXT_RANK_HPP
