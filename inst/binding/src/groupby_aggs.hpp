// groupby_aggs.hpp: what gpu_summarise() (ops_groupby.cpp) and gpu_window() (ops_window.cpp)
// share: which libcudf aggregation an R function is, and R's missing-value rules on top.
#ifndef CUPLYR_GROUPBY_AGGS_HPP
#define CUPLYR_GROUPBY_AGGS_HPP

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/groupby.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cudf/unary.hpp>

#include "column_utils.hpp"

#include <Rcpp.h>

#include <memory>
#include <string>
#include <vector>

namespace cuplyr {

// sd() and var() are "std" and "variance" here (both with ddof = 1, as in R).
inline std::unique_ptr<cudf::groupby_aggregation> get_groupby_agg(const std::string& agg_type) {
    using Agg = cudf::groupby_aggregation;
    if (agg_type == "sum") return cudf::make_sum_aggregation<Agg>();
    if (agg_type == "mean") return cudf::make_mean_aggregation<Agg>();
    if (agg_type == "min") return cudf::make_min_aggregation<Agg>();
    if (agg_type == "max") return cudf::make_max_aggregation<Agg>();
    if (agg_type == "n") return cudf::make_count_aggregation<Agg>(cudf::null_policy::INCLUDE);
    if (agg_type == "std") return cudf::make_std_aggregation<Agg>();
    if (agg_type == "variance") return cudf::make_variance_aggregation<Agg>();
    if (agg_type == "median") return cudf::make_median_aggregation<Agg>();
    // NA is a value of its own. (gpu_summarise() takes na.rm = and builds its own.)
    if (agg_type == "n_distinct") return cudf::make_nunique_aggregation<Agg>(cudf::null_policy::INCLUDE);
    Rcpp::stop("Unknown aggregation type: " + agg_type);
}

// The NTH_ELEMENT position of first()/last()/nth(k): dplyr counts from 1 and a negative k
// from the end, libcudf from 0 with the same negative positions.
inline cudf::size_type nth_element_position(const std::string& agg_type, double k) {
    if (agg_type == "first") return 0;
    if (agg_type == "last") return -1;
    const auto n = static_cast<cudf::size_type>(k);
    return n > 0 ? n - 1 : n;
}

// Is the result NA for a group that holds an NA, under R's default na.rm = FALSE? (libcudf
// always skips nulls. n() counts rows; the other functions have rules of their own.)
inline bool agg_na_propagates(const std::string& agg_type) {
    return agg_type == "sum" || agg_type == "mean" || agg_type == "min" || agg_type == "max" ||
           agg_type == "std" || agg_type == "variance" || agg_type == "median";
}

// Does the aggregation read a float column with NaN as missing? Always under na.rm = TRUE.
// Under na.rm = FALSE R gives NaN (median(), sd() and var() NA) for a group with a NaN where
// libcudf's MIN/MAX/quantile skip or sort past it and its STD/VARIANCE give NaN, so those
// read it as null too (NA; quantile() then errors, like R). sum and mean already give NaN,
// and n_distinct/first/last/nth keep the value itself.
inline bool agg_reads_nan_as_null(const std::string& agg_type, bool na_rm) {
    if (agg_type == "n") return false;
    return na_rm || agg_type == "min" || agg_type == "max" || agg_type == "median" ||
           agg_type == "quantile" || agg_type == "std" || agg_type == "variance";
}

// Appends a request for one aggregation (or scan) of `values` and returns its index.
template <typename Request>
inline int add_request(std::vector<Request>& requests, cudf::column_view const& values,
                       typename decltype(Request::aggregations)::value_type agg) {
    requests.emplace_back();
    requests.back().values = values;
    requests.back().aggregations.push_back(std::move(agg));
    return static_cast<int>(requests.size()) - 1;
}

// INT8 0/1 per row: is it null? Its MAX over a group says whether the group holds a null.
inline std::unique_ptr<cudf::column> null_indicator(cudf::column_view const& col) {
    auto nulls = cudf::is_null(col);
    return cudf::cast(nulls->view(), cudf::data_type{cudf::type_id::INT8});
}

// The INT8 0/1 column `flags` as BOOL8.
inline std::unique_ptr<cudf::column> flag_is_set(cudf::column_view const& flags) {
    return cudf::binary_operation(flags, cudf::numeric_scalar<int8_t>(0, true),
                                  cudf::binary_operator::NOT_EQUAL,
                                  cudf::data_type{cudf::type_id::BOOL8});
}

// `col` with a null in every row where the BOOL8 column `where` is TRUE.
inline std::unique_ptr<cudf::column> null_where(std::unique_ptr<cudf::column> col,
                                                cudf::column_view const& where) {
    auto null_scalar = cudf::make_empty_scalar_like(col->view());
    return cudf::copy_if_else(*null_scalar, col->view(), where);
}

// The distinct keys of get_groups(), one row per group (at least one): its first row.
inline std::unique_ptr<cudf::table> distinct_group_keys(cudf::groupby::groupby::groups const& groups,
                                                        const char* what) {
    const std::vector<int32_t> first_rows(groups.offsets.begin(), groups.offsets.end() - 1);
    auto rows = column_from_host(cudf::type_id::INT32, first_rows, what);
    return cudf::gather(groups.keys->view(), rows->view(), cudf::out_of_bounds_policy::DONT_CHECK);
}

} // namespace cuplyr

#endif // CUPLYR_GROUPBY_AGGS_HPP
