// Text sort keys as INT32 ranks. libcudf sorts strings with a comparison sort that
// reads the characters at every step; when the values repeat it is much faster to
// encode the column, sort its distinct strings, and sort the rows by their string's
// rank (which is a radix sort when the rank is the only key and has no nulls).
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

#include "cuplyr_compat.hpp"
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
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>

#include <rmm/error.hpp>

#include <memory>
#include <utility>

namespace cuplyr {

// When the leading key is ranked: its text is at most kMaxMeanBytes long on average, and its
// distinct values are at most this share of its rows that are neither NA nor "" ("filled").
// The first line whose row count the table reaches applies.
//
//   rows from   at most a quarter NA or ""   at most half   more
//     500,000                         50 %           25 %   never
//     300,000                         15 %          7.5 %   never
//      10,000                        7.5 %          7.5 %   never
//
// A rank sorts the distinct strings instead of every row's. On small tables that saves
// little: libcudf's string sort jumps between 200,000 and 250,000 rows (about 2x for 25 byte
// text, 1.6x for 8 byte), and 1e4 strings of 25 bytes already cost it two thirds of what 2e5
// do. It also passes over NA and "" cheaply, while a rank costs the same on every row: at 1e5
// rows a key 95 % "", the rest distinct 25 byte text, took 2.7x the string sort's time.
//
// Measured on an RTX 5070 at 1e4 to 1e6 rows with 4, 8 and 25 byte text (some at 40 and 200)
// without a frequent short value other than "": ranked text of 8 bytes or more was at most
// 3 % slower, 4 byte codes with a quarter or more NA up to 19 % (at most 0.25 ms). A
// placeholder ("-", "none") in most rows is a value like any other here: with the rest all
// distinct such a key is ranked and took up to 2.5x (1e5 rows, 25 byte text).
//
// The length limit is for the estimate, which reads every byte (about 5 us per MB): on
// distinct text just under it that was up to 19 % of the sort (0.1 to 0.6 ms, 1e4 to 4e5
// rows), at 1,000 bytes up to 43 %, at 10,000 up to 98 %. It is not for the rank: text over
// the limit that repeats gives up a lot (100 values of 1,000 bytes, 1e4 rows: 66 ms, ranked
// 0.9). When in doubt the limits refuse: such text keeps the string sort.
struct RankLimit {
    cudf::size_type rows;
    double few_blank;
    double many_blank;
};
constexpr RankLimit kRankLimits[] = {
    {500000, 0.50, 0.25},
    {300000, 0.15, 0.075},
    {0, 0.075, 0.075},  // (from the route's row threshold)
};
constexpr double kMaxMeanBytes = 500;  // per value that is not NA

// The most distinct values a ranked key may have, for `n` rows of which `blank` are NA or
// ""; 0: not ranked, whatever repeats.
inline double rank_max_distinct(cudf::size_type n, cudf::size_type blank) {
    if (blank > 0.5 * n) return 0.0;
    const RankLimit* limit = kRankLimits;
    while (n < limit->rows) ++limit;  // (the last line starts at 0)
    return (blank <= 0.25 * n ? limit->few_blank : limit->many_blank) * (n - blank);
}

// Whether ranking `key` (text with a value) pays, the cheap questions first: the counts, one
// offset read back, the estimate, and only for a key that passes it the count of "".
inline bool rank_pays(const cudf::column_view& key) {
    const cudf::size_type n = key.size();
    const cudf::size_type nulls = key.null_count();
    double most = rank_max_distinct(n, nulls);
    if (most == 0.0) return false;
    const cudf::strings_column_view text(key);
    if (static_cast<double>(text.chars_size(cudf::get_default_stream())) > kMaxMeanBytes * (n - nulls)) return false;
    // (default arguments, so NA is left out: on libcudf 26.02 INCLUDE estimates far too high)
    const auto distinct = static_cast<double>(cudf::approx_distinct_count(cudf::table_view({key})).estimate());
    if (distinct > most) return false;
    // An offset equal to the one before it ends a row without bytes, NA or "" (a NA row that
    // kept its bytes is missed: time, not order).
    const cudf::column_view offsets = text.offsets();
    const cudf::column_view ends(offsets.type(), n + 1, offsets.head(), nullptr, 0, key.offset());
    const cudf::size_type blank =
        n + 1 - cudf::unique_count(ends, cudf::null_policy::INCLUDE, cudf::nan_policy::NAN_IS_VALID);
    if (blank <= nulls) return true;
    most = rank_max_distinct(n, blank);
    return most > 0.0 && distinct - 1 <= most;  // (the estimate counted "" as one value)
}

// What a rank holds on a NA row of the key. Keep: null, as the key (a reader counts or
// skips the nulls). Last / LastDescending: a rank past every other on the side the sort
// puts last, the number of distinct strings for an ASCENDING key with nulls AFTER, -1 for
// a DESCENDING one with nulls BEFORE. NA rows then tie with each other and follow every
// value, as they do as nulls, and the rank has no null mask: libcudf sorts a single
// INT32 key without nulls with its radix sort, 1e6 rows about 1 ms faster than with them.
// (Only where the rank is the only sort key: two keys take the comparison sort.)
enum class RankNulls { Keep, Last, LastDescending };

// The rank of every row's string among the column's distinct strings, in libcudf's
// string (byte) order, NA rows as `nulls` says: a key that sorts and ties exactly as
// `key` does. Callers pass the key that leads the sort only. nullptr when `key` is not
// text, has fewer rows than the route's threshold, has no value, does not pay by
// rank_pays() (0.04 to 0.12 ms for short text, up to 0.2 ms when it is mostly ""; a threshold
// of 0 skips it), has codes that are not INT32, or the GPU has no room: sort the text itself
// then.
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
        if (threshold > 0 && !rank_pays(key)) return nullptr;
        std::unique_ptr<cudf::column> out;
        cudf::size_type distinct;
        {   // (what the rank is made from is freed before the NA rows are filled)
            auto dict = cudf::dictionary::encode(key);
            const cudf::column_view dv = dict->view();
            // (the indices are INT32 for any string column: the rows are fewer than 2^31)
            if (dv.num_children() != 2 || dv.child(0).type().id() != cudf::type_id::INT32) return nullptr;
            auto order = cudf::sorted_order(cudf::table_view({cudf::dictionary_column_view(dv).keys()}));
            auto rank = cudf::sorted_order(cudf::table_view({order->view()}));  // the inverse permutation
            distinct = order->size();
            // (gather() refuses a map with nulls, and the index under a null row can be anything)
            const cudf::column_view map(dv.child(0).type(), n, dv.child(0).head(), nullptr, 0, dv.offset());
            out = std::move(cudf::gather(cudf::table_view({rank->view()}), map,
                                         cudf::out_of_bounds_policy::NULLIFY)->release()[0]);
        }
        if (key.null_count() > 0) {
            out->set_null_mask(cudf::copy_bitmask(key), key.null_count());
            if (nulls != RankNulls::Keep) {
                // (`distinct` is past every rank)
                const cudf::numeric_scalar<int32_t> past(
                    nulls == RankNulls::Last ? static_cast<int32_t>(distinct) : -1);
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
