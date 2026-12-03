// src/sorted_path.cpp
//
// The row threshold, the hit counters and the run-time sortedness check behind
// the sorted fast paths (#16); see sorted_path.hpp.

#include "sorted_path.hpp"

#include <cudf/sorting.hpp>

#include <atomic>
#include <climits>

#include <Rcpp.h>

namespace cuplyr {
namespace sorted_path {

namespace {

// Below this many rows no check runs. 100000: the check is ~0.03 ms at 1e6 rows
// and ~0.03 ms of launch floor below, against ops that cost 0.4 ms (grouped
// summarise at 1e3 rows) to a few ms; F110's per-call bound is sensitive to ~25 us.
std::atomic<int> g_min_rows{100000};

constexpr int kSites = 6;
std::atomic<long long> g_hits[kSites];

}  // namespace

void hit(Site site) {
    g_hits[static_cast<int>(site)].fetch_add(1, std::memory_order_relaxed);
}

bool check(const cudf::table_view& keys,
           const std::vector<cudf::order>& orders,
           const std::vector<cudf::null_order>& nulls) {
    const cudf::size_type n = keys.num_rows();
    if (n == 0 || keys.num_columns() == 0 || n < g_min_rows.load(std::memory_order_relaxed)) {
        return false;
    }
    return cudf::is_sorted(keys, orders, nulls);
}

bool exact_key_type(const cudf::column_view& col) {
    switch (col.type().id()) {
        case cudf::type_id::FLOAT32:
        case cudf::type_id::FLOAT64:
        case cudf::type_id::LIST:
        case cudf::type_id::STRUCT:
            return false;
        default:
            return true;
    }
}

bool check_ascending(const cudf::table_view& keys) {
    for (cudf::size_type i = 0; i < keys.num_columns(); ++i) {
        if (!exact_key_type(keys.column(i))) return false;
    }
    const size_t k = static_cast<size_t>(keys.num_columns());
    return check(keys, std::vector<cudf::order>(k, cudf::order::ASCENDING),
                 std::vector<cudf::null_order>(k, cudf::null_order::AFTER));
}

}  // namespace sorted_path
}  // namespace cuplyr

// Internal test hook: the row threshold below which the sorted fast paths run
// no check. `n` NA reads it; otherwise sets it. Returns the previous value.
// [[Rcpp::export]]
int gpu_sorted_min_rows(int n) {
    using namespace cuplyr::sorted_path;
    if (n == NA_INTEGER) return g_min_rows.load();
    return g_min_rows.exchange(n < 0 ? 0 : n);
}

// Internal test hook: how often each sorted fast path ran in this process.
// [[Rcpp::export]]
Rcpp::NumericVector gpu_sorted_hits() {
    using namespace cuplyr::sorted_path;
    Rcpp::NumericVector out(kSites);
    for (int i = 0; i < kSites; ++i) out[i] = static_cast<double>(g_hits[i].load());
    out.names() = Rcpp::CharacterVector::create(
        "arrange", "window", "summarise", "distinct", "n_distinct", "join");
    return out;
}
