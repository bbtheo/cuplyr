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

// When the leading key is ranked. A row is filled when it is neither NA nor "".
//
// 1. Its distinct values are at most this share of its filled rows (kRankLimits; the first
//    line whose row count the table reaches applies):
//
//      rows from   at most a quarter NA or ""   at most half   more
//        500,000                         50 %           25 %   never
//        300,000                         15 %          7.5 %   never
//         10,000                        7.5 %          7.5 %   never
//
//    A rank sorts the distinct strings instead of every row's. On small tables that saves
//    little: libcudf's string sort jumps between 200,000 and 250,000 rows (about 2x for 25 byte
//    text), and 1e4 distinct strings already cost it two thirds of what 2e5 do. It also passes
//    over NA and "" cheaply, while a rank costs the same on every row.
// 2. It is not made of short codes with many NA (kShortText): below 300,000 rows a rank of
//    those saves at most 0.4 ms, and near the first limit it took up to 0.25 ms longer.
// 3. Its distinct strings are not most of the work (kHeavyText), known once the key is encoded.
//    A placeholder ("-", "none") in most rows adds rows and one distinct value, so it hides
//    distinct text from the first limit: 1e5 rows, 95 % "-", the rest distinct 98 byte URLs,
//    take 5.6 ms with the string sort and 19 ranked.
//
// Measured on an RTX 5070 at 1e4 to 1e6 rows. The length of the text sets no limit: long text
// that repeats gains the most (100 values of 1,000 bytes, 1e4 rows: 65 ms, ranked 1.0).
// architecture.md lists what is still slower than the string sort alone.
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

struct ShortText {
    cudf::size_type rows;  // below these
    double nulls;          // share of the rows, more than
    double bytes;          // per value, fewer than
};
constexpr ShortText kShortText = {300000, 0.25, 5};

// Distinct strings that are too much to sort: more than `share` of the column's bytes, and on
// average more than `times` as long as a row's string and longer than 8 bytes (shorter ones
// sort fast). Without a placeholder the two lengths are about the same, so a key whose values
// repeat evenly is never turned down here. The first line whose row count is reached applies;
// the steps follow the string sort's own (it doubles between 200,000 and 250,000 rows).
struct HeavyText {
    cudf::size_type rows;
    double share;
    double times;
};
constexpr HeavyText kHeavyText[] = {
    {250000, 0.05, 6},
    {100000, 0.05, 2},
    {0, 0.20, 2},
};

// The most distinct values a ranked key may have, for `n` rows of which `blank` are NA or
// ""; 0: not ranked, whatever repeats.
inline double rank_max_distinct(cudf::size_type n, cudf::size_type blank) {
    if (blank > 0.5 * n) return 0.0;
    const RankLimit* limit = kRankLimits;
    while (n < limit->rows) ++limit;  // (the last line starts at 0)
    return (blank <= 0.25 * n ? limit->few_blank : limit->many_blank) * (n - blank);
}

// The bytes of a text column: one offset read back (NA rows that kept their bytes count too:
// time, not order).
inline double text_bytes(const cudf::column_view& text) {
    return static_cast<double>(cudf::strings_column_view(text).chars_size(cudf::get_default_stream()));
}

// Whether encoding `key` (text with a value) may pay, the cheap questions first: the count of
// NA, the length of short text with many NA, the estimate, and only for a key that passes it
// the count of "".
inline bool rank_pays(const cudf::column_view& key) {
    const cudf::size_type n = key.size();
    const cudf::size_type nulls = key.null_count();
    double most = rank_max_distinct(n, nulls);
    if (most == 0.0) return false;
    if (n < kShortText.rows && nulls > kShortText.nulls * n &&
        text_bytes(key) < kShortText.bytes * (n - nulls)) {
        return false;
    }
    // (default arguments, so NA is left out: on libcudf 26.02 INCLUDE estimates far too high)
    const auto distinct = static_cast<double>(cudf::approx_distinct_count(cudf::table_view({key})).estimate());
    if (distinct > most) return false;
    // An offset equal to the one before it ends a row without bytes, NA or "" (a NA row that
    // kept its bytes is missed: time, not order).
    const cudf::column_view offsets = cudf::strings_column_view(key).offsets();
    const cudf::column_view ends(offsets.type(), n + 1, offsets.head(), nullptr, 0, key.offset());
    const cudf::size_type blank =
        n + 1 - cudf::unique_count(ends, cudf::null_policy::INCLUDE, cudf::nan_policy::NAN_IS_VALID);
    if (blank <= nulls) return true;
    most = rank_max_distinct(n, blank);
    return most > 0.0 && distinct - 1 <= most;  // (the estimate counted "" as one value)
}

// Whether `key`'s distinct strings, `values`, are too much to sort (kHeavyText).
inline bool heavy_text(const cudf::column_view& key, const cudf::column_view& values) {
    const HeavyText* limit = kHeavyText;
    while (key.size() < limit->rows) ++limit;
    const double all = text_bytes(key);
    const double once = text_bytes(values);
    const double filled = key.size() - key.null_count();
    const double mean = once / values.size();
    return mean > 8 && once > limit->share * all && mean * filled > limit->times * all;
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
// rank_pays() or heavy_text() (a threshold of 0 skips both), has codes that are not INT32, or
// the GPU has no room: sort the text itself then.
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
            const cudf::column_view values = cudf::dictionary_column_view(dv).keys();
            if (threshold > 0 && heavy_text(key, values)) return nullptr;
            auto order = cudf::sorted_order(cudf::table_view({values}));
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
