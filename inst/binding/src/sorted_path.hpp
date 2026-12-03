// src/sorted_path.hpp
//
// Sorted fast paths (#16). No table carries a "sorted" flag: a site that would
// sort, group or hash a table asks cudf::is_sorted() about the exact keys it
// would use, at run time, and takes the cheaper route when the rows are
// already in that order. The answer can't go stale. The check costs a kernel
// launch, a comparator setup and a host sync (~0.045 ms end to end), so every
// route has its own row threshold (min_rows()): below it nothing is checked,
// above it the check adds at most ~5% to the op on unsorted input (measured, see
// "Sorted fast paths (#16)" in the architecture notes).
//
// Two classes of site:
//   exact       arrange and grouped windows: the check runs on the SAME key views,
//               orders and null precedence the sort would use, so a sorted
//               table's stable permutation is the identity, for every key type.
//   switching   summarise, distinct, n_distinct: a different algorithm with its
//               own equality rules, so only an allowlist of tested key types
//               takes it (switch_key_type()); the check is ascending, nulls
//               after, which is dplyr's group order.
#ifndef CUPLYR_SORTED_PATH_HPP
#define CUPLYR_SORTED_PATH_HPP

#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <vector>

namespace cuplyr {
namespace sorted_path {

// The fast paths taken (gpu_sorted_hits()).
enum class Site { Arrange, Window, Summarise, Distinct, NDistinct };

// The row thresholds (gpu_sorted_min_rows()): one per route. Arrange has a second
// entry for string keys, whose sort costs ~30x an integer sort.
enum class Route { Arrange, ArrangeString, Window, Summarise, Distinct, NDistinct };

// Count one fast path taken.
void hit(Site site);

// True when `keys` has at least one row and `route`'s min_rows() rows, and is
// sorted by `orders`/`nulls` (exactly cudf::is_sorted()).
bool check(Route route,
           const cudf::table_view& keys,
           const std::vector<cudf::order>& orders,
           const std::vector<cudf::null_order>& nulls);

// check() for the exact class's arrange: picks Route::ArrangeString when a key
// column is a string.
bool check_arrange(const cudf::table_view& keys,
                   const std::vector<cudf::order>& orders,
                   const std::vector<cudf::null_order>& nulls);

// check() for the switching class: every column on the route's key-type
// allowlist, ascending, nulls after.
bool check_ascending(Route route, const cudf::table_view& keys);

// The tested key types of the switching class: INT8/16/32/64, BOOL8,
// TIMESTAMP_DAYS, TIMESTAMP_MICROSECONDS (factor codes are INT32 on the device)
// and, unless `allow_string` is false, STRING. Floats (NaN equality),
// DICTIONARY32, DECIMAL*, DURATION*, UINT*, other timestamps and nested types
// keep today's route.
bool switch_key_type(const cudf::column_view& col, bool allow_string);

}  // namespace sorted_path
}  // namespace cuplyr

#endif
