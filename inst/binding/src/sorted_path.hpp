// src/sorted_path.hpp
//
// Sorted fast paths (#16). No table carries a "sorted" flag: a site that would
// sort, group or hash a table asks cudf::is_sorted() about the exact keys it
// would use, at run time, and takes the cheaper route when the rows are
// already in that order. The answer can't go stale, and a table below
// min_rows() rows never pays for the check (one launch costs more than the
// small-table ops it guards; F110's per-call bound).
//
// Two classes of site (see "Sorted fast paths (#16)" in the architecture notes):
//   exact       arrange and grouped windows: the check runs on the SAME key views,
//               orders and null precedence the sort would use, so a sorted
//               table's stable permutation is the identity, for every key type.
//   switching   summarise, distinct, n_distinct, joins: a different algorithm
//               with its own equality rules, so FLOAT32/FLOAT64 keys keep
//               today's route (exact_key_type()); the check is ascending, nulls
//               after, which is dplyr's group order.
#ifndef CUPLYR_SORTED_PATH_HPP
#define CUPLYR_SORTED_PATH_HPP

#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <vector>

namespace cuplyr {
namespace sorted_path {

enum class Site { Arrange, Window, Summarise, Distinct, NDistinct, Join };

// Count one fast path taken (gpu_sorted_hits()).
void hit(Site site);

// True when `keys` has at least one row and min_rows() rows, and is sorted by
// `orders`/`nulls` (exactly cudf::is_sorted()).
bool check(const cudf::table_view& keys,
           const std::vector<cudf::order>& orders,
           const std::vector<cudf::null_order>& nulls);

// check() for the switching class: every column an exact type, ascending, nulls after.
bool check_ascending(const cudf::table_view& keys);

// Not FLOAT32/FLOAT64 (NaN equality), LIST or STRUCT.
bool exact_key_type(const cudf::column_view& col);

}  // namespace sorted_path
}  // namespace cuplyr

#endif
