// src/sorted_path.cpp
//
// The row thresholds, the hit counters and the run-time sortedness check behind
// the sorted fast paths (#16); see sorted_path.hpp.

#include "sorted_path.hpp"

#include <cudf/sorting.hpp>

#include <array>
#include <atomic>
#include <climits>
#include <string>

#include <Rcpp.h>

namespace cuplyr {
namespace sorted_path {

namespace {

constexpr int kRoutes = 6;
constexpr int kSites = 5;

const char* const kRouteNames[kRoutes] = {
    "arrange", "arrange_string", "window", "summarise", "distinct", "n_distinct"};
const char* const kSiteNames[kSites] = {
    "arrange", "window", "summarise", "distinct", "n_distinct"};

// Below these many rows no check runs. The check is one launch + a host sync
// (~0.045 ms end to end whatever the size: random data fails early), so a default
// is the size from which it adds about 5% or less to the op on unsorted input,
// measured end to end in R (grid in "Sorted fast paths (#16)"): arrange of an int
// key costs 0.2-0.3 ms up to 1e6 rows (+15-21% there, +4.6% at 4e6); distinct
// +4% from 3e6; arrange of a string key is 1+ ms from 1e4 rows (+4%); summarise
// and window are 0.5-1.4 ms at 1e5 (+3-4%); n_distinct 1.5+ ms from 1e4 (+2%).
std::array<std::atomic<int>, kRoutes> g_min_rows = {{
    {4000000},   // arrange
    {10000},     // arrange_string
    {100000},    // window
    {100000},    // summarise
    {3000000},   // distinct
    {10000},     // n_distinct
}};

std::atomic<long long> g_hits[kSites];

bool has_string(const cudf::table_view& keys) {
    for (cudf::size_type i = 0; i < keys.num_columns(); ++i) {
        if (keys.column(i).type().id() == cudf::type_id::STRING) return true;
    }
    return false;
}

}  // namespace

void hit(Site site) {
    g_hits[static_cast<int>(site)].fetch_add(1, std::memory_order_relaxed);
}

bool check(Route route,
           const cudf::table_view& keys,
           const std::vector<cudf::order>& orders,
           const std::vector<cudf::null_order>& nulls) {
    const cudf::size_type n = keys.num_rows();
    if (n == 0 || keys.num_columns() == 0 ||
        n < g_min_rows[static_cast<int>(route)].load(std::memory_order_relaxed)) {
        return false;
    }
    return cudf::is_sorted(keys, orders, nulls);
}

bool check_arrange(const cudf::table_view& keys,
                   const std::vector<cudf::order>& orders,
                   const std::vector<cudf::null_order>& nulls) {
    return check(has_string(keys) ? Route::ArrangeString : Route::Arrange, keys, orders, nulls);
}

bool switch_key_type(const cudf::column_view& col, bool allow_string) {
    switch (col.type().id()) {
        case cudf::type_id::INT8:
        case cudf::type_id::INT16:
        case cudf::type_id::INT32:
        case cudf::type_id::INT64:
        case cudf::type_id::BOOL8:
        case cudf::type_id::TIMESTAMP_DAYS:
        case cudf::type_id::TIMESTAMP_MICROSECONDS:
            return true;
        case cudf::type_id::STRING:
            return allow_string;
        default:
            return false;
    }
}

bool check_ascending(Route route, const cudf::table_view& keys) {
    // distinct() keeps the hash route for strings: cudf::unique() measured slower
    const bool allow_string = route != Route::Distinct;
    for (cudf::size_type i = 0; i < keys.num_columns(); ++i) {
        if (!switch_key_type(keys.column(i), allow_string)) return false;
    }
    const size_t k = static_cast<size_t>(keys.num_columns());
    return check(route, keys, std::vector<cudf::order>(k, cudf::order::ASCENDING),
                 std::vector<cudf::null_order>(k, cudf::null_order::AFTER));
}

}  // namespace sorted_path
}  // namespace cuplyr

namespace {

Rcpp::IntegerVector current_thresholds() {
    using namespace cuplyr::sorted_path;
    Rcpp::IntegerVector out(kRoutes);
    Rcpp::CharacterVector nms(kRoutes);
    for (int i = 0; i < kRoutes; ++i) {
        out[i] = g_min_rows[i].load();
        nms[i] = kRouteNames[i];
    }
    out.names() = nms;
    return out;
}

int clamp_rows(int v) {
    if (v == NA_INTEGER) Rcpp::stop("gpu_sorted_min_rows(): a threshold can't be NA");
    return v < 0 ? 0 : v;
}

}  // namespace

// Internal test hook: the row thresholds below which each sorted fast path runs
// no check, a named integer vector with one entry per route. `n` NA reads them;
// one number sets every entry; a named vector sets the entries it names (an
// unknown name is an error). Returns the vector as it was before the call, so
// passing it back restores everything.
// [[Rcpp::export]]
Rcpp::IntegerVector gpu_sorted_min_rows(Rcpp::IntegerVector n) {
    using namespace cuplyr::sorted_path;
    Rcpp::IntegerVector old = current_thresholds();
    if (n.size() == 0) Rcpp::stop("gpu_sorted_min_rows(): `n` must not be empty");
    SEXP nms = Rf_getAttrib(n, R_NamesSymbol);
    if (Rf_isNull(nms)) {
        if (n.size() != 1) Rcpp::stop("gpu_sorted_min_rows(): an unnamed `n` must be a single number");
        if (n[0] == NA_INTEGER) return old;
        const int v = clamp_rows(n[0]);
        for (int i = 0; i < kRoutes; ++i) g_min_rows[i].store(v);
        return old;
    }
    // validate every name before setting any
    Rcpp::CharacterVector names(nms);
    std::vector<int> idx(n.size(), -1);
    for (R_xlen_t j = 0; j < n.size(); ++j) {
        const std::string nm = Rcpp::as<std::string>(names[j]);
        for (int i = 0; i < kRoutes; ++i) {
            if (nm == kRouteNames[i]) idx[j] = i;
        }
        if (idx[j] < 0) Rcpp::stop("gpu_sorted_min_rows(): unknown route '%s'", nm);
        clamp_rows(n[j]);
    }
    for (R_xlen_t j = 0; j < n.size(); ++j) g_min_rows[idx[j]].store(clamp_rows(n[j]));
    return old;
}

// Internal test hook: how often each sorted fast path ran in this process.
// [[Rcpp::export]]
Rcpp::NumericVector gpu_sorted_hits() {
    using namespace cuplyr::sorted_path;
    Rcpp::NumericVector out(kSites);
    Rcpp::CharacterVector nms(kSites);
    for (int i = 0; i < kSites; ++i) {
        out[i] = static_cast<double>(g_hits[i].load());
        nms[i] = kSiteNames[i];
    }
    out.names() = nms;
    return out;
}
