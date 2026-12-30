// sorted_path.hpp: sorted fast paths. No table carries a "sorted" flag: a site that would
// sort, group or hash a table asks cudf::is_sorted() about the exact keys it would use, at
// run time, and takes the cheaper route when the rows are already in that order. The check
// costs ~0.045 ms (a kernel launch and a host sync), so every route has a row threshold below
// which nothing is checked.
//
// Two classes of site:
//   exact       arrange and grouped windows: the check runs on the SAME key views, orders
//               and null precedence the sort would use, so a sorted table's stable
//               permutation is the identity, for every key type.
//   switching   summarise, distinct, n_distinct: a different algorithm with its own equality
//               rules, so only an allowlist of tested key types takes it; the check is
//               ascending, nulls after, which is dplyr's group order.
#ifndef CUPLYR_SORTED_PATH_HPP
#define CUPLYR_SORTED_PATH_HPP

#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <vector>

namespace cuplyr {
namespace sorted_path {

// The fast paths taken (gpu_sorted_hits()).
enum class Site { Arrange, Window, Summarise, Distinct, NDistinct, CollectText, TextRank };

// The row thresholds (gpu_sorted_min_rows()). Arrange has a second one for string keys,
// whose sort costs ~30x an integer sort. CollectText is no sortedness check: it is the row
// threshold of collect()'s text route (transfer_io.cpp), kept in this table so that
// gpu_sorted_min_rows() and the option cuplyr.sorted_min_rows reach it. TextRank is no
// sortedness check either: the row count from which a text sort key is replaced by the rank
// of its string (text_rank.hpp); 0 also skips its limits (NA, "", distinct, length).
enum class Route { Arrange, ArrangeString, Window, Summarise, Distinct, NDistinct, CollectText, TextRank };

// Count one fast path taken.
void hit(Site site);

// The row threshold of `route` now.
int min_rows(Route route);

// True when `keys` has at least one row and `route`'s threshold of them, and is sorted by
// `orders`/`nulls` (exactly cudf::is_sorted()).
bool check(Route route,
           const cudf::table_view& keys,
           const std::vector<cudf::order>& orders,
           const std::vector<cudf::null_order>& nulls);

// check() for arrange(): picks Route::ArrangeString when a key column is a string.
bool check_arrange(const cudf::table_view& keys,
                   const std::vector<cudf::order>& orders,
                   const std::vector<cudf::null_order>& nulls);

// check() for the switching class: every column on the route's key-type allowlist, ascending,
// nulls after.
bool check_ascending(Route route, const cudf::table_view& keys);

}  // namespace sorted_path
}  // namespace cuplyr

#endif
