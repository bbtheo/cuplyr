// ops_window.cpp: gpu_window(), the window functions of mutate() and filter().
//
// R hands over frames: specs that share an order. For each frame
//   1. collect the columns it needs: [group] ++ [order] ++ [unique values];
//   2. sort them stably by group and order (nothing to do without either): cumsum(), lag()
//      and row_number() follow the original row order within a group;
//   3. build one groupby over the sorted group columns (a constant column when ungrouped)
//      with sorted::YES, so that libcudf keeps the rows and groups in that order and its
//      results line up with the sorted table. NEVER sorted::NO here;
//   4. compute each family of functions in that order:
//        scan     cumsum(), cummax(), cummin(), cumprod(), row_number()
//        rank     row_number(x), min_rank(), dense_rank(), percent_rank(), cume_dist()
//        shift    lag(), lead()
//        agg      mean(), sum(), ..., first(), last(), nth(), broadcast to the group's rows
//        rolling  roll_*(): ops_rolling.cpp, or libcudf's grouped_rolling_window()
//   5. scatter the results back to the original row order.

#include "gpu_table.hpp"
#include "column_utils.hpp"
#include "groupby_aggs.hpp"
#include "sorted_path.hpp"
#include "text_rank.hpp"
#include "expr_eval.hpp"   // build_scalar(), expr_type_from_str()
#include "int_sum.hpp"
#include "zero_sign.hpp"
#include "ts_agg.hpp"
#include "ops_rolling.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/groupby.hpp>
#include <cudf/rolling.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/types.hpp>
#include <cudf/unary.hpp>

#include <algorithm>
#include <functional>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <Rcpp.h>

using namespace Rcpp;

namespace {

// One spec of R/lower.R's build_window_cpp_spec().
struct WindowSpec {
    std::string fn;
    bool has_value;
    cudf::size_type value_idx;
    std::string out_type;
    int out_pos;                 // position among all the appended columns
    bool has_n;
    cudf::size_type n;           // lag()/lead() shift, nth() position, window width
    bool default_valid;
    SEXP default_value;
    bool na_rm;
    cuplyr::RollPath roll_path;  // rolling specs only: the cuplyr.roll_path switch
};

WindowSpec parse_window_spec(Rcpp::List spec) {
    WindowSpec s;
    s.fn = Rcpp::as<std::string>(spec["fn"]);

    const int value_idx = Rcpp::as<int>(spec["value_idx"]);
    s.has_value = value_idx != NA_INTEGER;
    s.value_idx = s.has_value ? value_idx : -1;

    s.out_type = Rcpp::as<std::string>(spec["out_type"]);
    s.out_pos = Rcpp::as<int>(spec["out_pos"]);

    const int n = Rcpp::as<int>(spec["n"]);
    s.has_n = n != NA_INTEGER;
    s.n = s.has_n ? n : 0;

    s.default_valid = Rcpp::as<bool>(spec["default_valid"]);
    s.default_value = spec["default_value"];
    s.na_rm = Rcpp::as<bool>(spec["na_rm"]);
    s.roll_path = cuplyr::RollPath::Auto;
    if (spec.containsElementNamed("roll_path")) {
        const std::string p = Rcpp::as<std::string>(spec["roll_path"]);
        if (p == "scans") s.roll_path = cuplyr::RollPath::Scans;
        else if (p == "cudf") s.roll_path = cuplyr::RollPath::Cudf;
        else if (p != "auto") Rcpp::stop("gpu_window: internal: unknown roll_path '%s'", p.c_str());
    }
    return s;
}

enum class Family { Scan, Rank, Shift, Agg, Rolling };

bool is_nth_fn(const std::string& fn) {
    return fn == "first" || fn == "last" || fn == "nth";
}

Family window_family(const WindowSpec& sp) {
    auto is_any_of = [&](std::initializer_list<const char*> fns) {
        return std::find(fns.begin(), fns.end(), sp.fn) != fns.end();
    };
    // row_number() counts rows, row_number(x) ranks
    if (is_any_of({"cumsum", "cummax", "cummin", "cumprod"}) ||
        (sp.fn == "row_number" && !sp.has_value)) {
        return Family::Scan;
    }
    if (is_any_of({"row_number", "min_rank", "dense_rank", "percent_rank", "cume_dist"})) {
        return Family::Rank;
    }
    if (is_any_of({"lag", "lead"})) return Family::Shift;
    if (is_any_of({"mean", "sum", "min", "max", "n", "sd", "var", "median", "n_distinct"}) ||
        is_nth_fn(sp.fn)) {
        return Family::Agg;
    }
    // (libcudf has no rolling MEDIAN: R/roll.R computes roll_median())
    if (is_any_of({"roll_mean", "roll_sum", "roll_min", "roll_max", "roll_sd"})) return Family::Rolling;
    Rcpp::stop("gpu_window: unsupported window fn '%s'", sp.fn.c_str());
}

std::unique_ptr<cudf::groupby_scan_aggregation> make_cum_scan_agg(const std::string& fn) {
    if (fn == "cumsum")  return cudf::make_sum_aggregation<cudf::groupby_scan_aggregation>();
    if (fn == "cummax")  return cudf::make_max_aggregation<cudf::groupby_scan_aggregation>();
    if (fn == "cummin")  return cudf::make_min_aggregation<cudf::groupby_scan_aggregation>();
    if (fn == "cumprod") return cudf::make_product_aggregation<cudf::groupby_scan_aggregation>();
    Rcpp::stop("gpu_window: internal: unknown scan fn '%s'", fn.c_str());
}

// percent_rank() is (min_rank(x) - 1) / (number of non-NA values - 1), cume_dist() is
// rank(ties = "max") / (number of non-NA values). An NA gets an NA rank.
std::unique_ptr<cudf::groupby_scan_aggregation> make_rank_scan_agg(
        const std::string& fn, cudf::order col_order, cudf::null_order null_prec) {
    cudf::rank_method method;
    cudf::rank_percentage percentage = cudf::rank_percentage::NONE;
    if (fn == "row_number") {
        method = cudf::rank_method::FIRST;
    } else if (fn == "min_rank") {
        method = cudf::rank_method::MIN;
    } else if (fn == "dense_rank") {
        method = cudf::rank_method::DENSE;
    } else if (fn == "percent_rank") {
        method = cudf::rank_method::MIN;
        percentage = cudf::rank_percentage::ONE_NORMALIZED;
    } else if (fn == "cume_dist") {
        method = cudf::rank_method::MAX;
        percentage = cudf::rank_percentage::ZERO_NORMALIZED;
    } else {
        Rcpp::stop("gpu_window: internal: unknown rank fn '%s'", fn.c_str());
    }
    return cudf::make_rank_aggregation<cudf::groupby_scan_aggregation>(
        method, col_order, cudf::null_policy::EXCLUDE, null_prec, percentage);
}

// The name groupby_aggs.hpp knows the aggregation by.
std::string window_agg_name(const std::string& fn) {
    if (fn == "sd")  return "std";
    if (fn == "var") return "variance";
    return fn;
}

std::unique_ptr<cudf::rolling_aggregation> make_rolling_agg(const std::string& fn) {
    if (fn == "roll_mean") return cudf::make_mean_aggregation<cudf::rolling_aggregation>();
    if (fn == "roll_sum")  return cudf::make_sum_aggregation<cudf::rolling_aggregation>();
    if (fn == "roll_min")  return cudf::make_min_aggregation<cudf::rolling_aggregation>();
    if (fn == "roll_max")  return cudf::make_max_aggregation<cudf::rolling_aggregation>();
    if (fn == "roll_sd")   return cudf::make_std_aggregation<cudf::rolling_aggregation>(1);  // ddof
    Rcpp::stop("gpu_window: internal: unknown rolling fn '%s'", fn.c_str());
}

// The columns of `table` with NaN as null, each looked at once: R counts a NaN as missing
// where libcudf treats it as a number.
struct NanAsNull {
    cudf::table_view table;
    std::map<cudf::size_type, std::unique_ptr<cudf::column>> copies;

    cudf::column_view operator()(cudf::size_type pos) {
        auto it = copies.find(pos);
        if (it == copies.end()) {
            it = copies.emplace(pos, cuplyr::nan_nulled_copy(table.column(pos))).first;
        }
        return it->second ? it->second->view() : table.column(pos);
    }
};

} // namespace

// The input table plus one column per spec, at its `out_pos`. Attributes of the result
// pointer, each only when something happened:
//   - "cumsum_overflow": an integer cumsum() left R's integers (NA from there on);
//   - "sum_overflow", per appended column: an integer sum() became FLOAT64 (int_sum.hpp);
//   - "ts_fraction", per appended column: a Date mean()/median() was floored (ts_agg.hpp).
// The last two are per column because R's policy is per spec.
// [[Rcpp::export]]
SEXP gpu_window(SEXP xptr, Rcpp::List frames, Rcpp::IntegerVector group_indices) {
    using namespace cuplyr;
    using AggRequests = std::vector<cudf::groupby::aggregation_request>;
    using ScanRequests = std::vector<cudf::groupby::scan_request>;
    const cudf::data_type bool8{cudf::type_id::BOOL8};

    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    cudf::table_view view = get_table_view(ptr);
    cudf::size_type nrow = view.num_rows();
    int n_input = view.num_columns();

    for (int i = 0; i < group_indices.size(); ++i) {
        if (group_indices[i] < 0 || group_indices[i] >= n_input) {
            Rcpp::stop("gpu_window: group column index out of bounds: %d", group_indices[i]);
        }
    }

    int n_appended = 0;
    for (int f = 0; f < frames.size(); ++f) {
        Rcpp::List frame = frames[f];
        Rcpp::List specs_r = frame["specs"];
        for (int s = 0; s < specs_r.size(); ++s) {
            Rcpp::List spec = specs_r[s];
            n_appended = std::max(n_appended, Rcpp::as<int>(spec["out_pos"]) + 1);
        }
    }
    std::vector<std::unique_ptr<cudf::column>> appended(static_cast<size_t>(n_appended));

    bool cumsum_overflow = false;
    bool any_sum_overflow = false;
    bool any_ts_fraction = false;
    Rcpp::LogicalVector sum_overflow(n_appended);
    Rcpp::LogicalVector ts_fraction(n_appended);

    // The constant key of an ungrouped node, made once.
    std::unique_ptr<cudf::column> zero_key_col;
    auto zero_key = [&]() -> cudf::column_view {
        if (!zero_key_col) {
            zero_key_col = cudf::make_column_from_scalar(cudf::numeric_scalar<int32_t>(0, true), nrow);
        }
        return zero_key_col->view();
    };

    for (int f = 0; f < frames.size(); ++f) {
        Rcpp::List frame = frames[f];
        Rcpp::IntegerVector order_idx_r = frame["order_idx"];
        Rcpp::LogicalVector order_desc_r = frame["order_desc"];
        Rcpp::List specs_r = frame["specs"];

        std::vector<WindowSpec> specs;
        specs.reserve(static_cast<size_t>(specs_r.size()));
        for (int i = 0; i < specs_r.size(); ++i) {
            specs.push_back(parse_window_spec(specs_r[i]));
        }

        // Without groups or an order, row_number() is a sequence: no groupby. A frame of
        // nothing else skips the rest.
        const bool plain_frame = group_indices.size() == 0 && order_idx_r.size() == 0;
        auto is_plain_row_number = [&](const WindowSpec& sp) {
            return plain_frame && sp.fn == "row_number" && !sp.has_value;
        };
        auto row_number_sequence = [&](const WindowSpec& sp) {
            return as_type(cudf::sequence(nrow, cudf::numeric_scalar<int32_t>(1, true),
                                          cudf::numeric_scalar<int32_t>(1, true)),
                           expr_type_from_str(sp.out_type));
        };
        if (std::all_of(specs.begin(), specs.end(), is_plain_row_number)) {
            for (const auto& sp : specs) {
                appended[static_cast<size_t>(sp.out_pos)] = row_number_sequence(sp);
            }
            continue;
        }

        // --- Step 1: the columns, and how the sort keys among them sort. ---
        std::vector<cudf::column_view> needed;
        for (int idx : group_indices) needed.push_back(view.column(idx));
        if (needed.empty()) needed.push_back(zero_key());
        const auto n_group_cols = static_cast<cudf::size_type>(needed.size());
        std::vector<cudf::order> orders(needed.size(), cudf::order::ASCENDING);
        std::vector<cudf::null_order> null_precs(needed.size(), cudf::null_order::AFTER);

        // Nulls sort last in both directions, as in dplyr. (null_order::AFTER makes a null
        // the largest value, which DESCENDING puts first: the null order flips with it. The
        // presorted rank scan gives wrong ranks, not an error, when they disagree.)
        //
        // A NaN in an order column is read as null: dplyr's ranks leave it out like an NA, and
        // its with_order()/nth() tie it with NA, last. libcudf would sort it above +Inf. The
        // value columns keep their NaN.
        std::vector<std::unique_ptr<cudf::column>> nan_nulled_keepalive;
        std::unique_ptr<cudf::column> rank;  // the leading text key's rank (text_rank.hpp), which `needed` may view
        for (int i = 0; i < order_idx_r.size(); ++i) {
            int idx = order_idx_r[i];
            if (idx < 0 || idx >= n_input) {
                Rcpp::stop("gpu_window: order column index out of bounds: %d", idx);
            }
            cudf::column_view order_col = view.column(idx);
            if (auto nulled = nan_nulled_copy(order_col)) {
                nan_nulled_keepalive.push_back(std::move(nulled));
                order_col = nan_nulled_keepalive.back()->view();
            }
            needed.push_back(order_col);
            bool desc = (i < order_desc_r.size()) && static_cast<bool>(order_desc_r[i]);
            orders.push_back(desc ? cudf::order::DESCENDING : cudf::order::ASCENDING);
            null_precs.push_back(desc ? cudf::null_order::BEFORE : cudf::null_order::AFTER);
        }
        const auto n_sort_keys = needed.size();
        const cudf::table_view sort_keys(needed);

        std::map<cudf::size_type, cudf::size_type> value_pos;  // value_idx -> position in `needed`
        for (const auto& sp : specs) {
            if (!sp.has_value) continue;
            if (sp.value_idx < 0 || sp.value_idx >= n_input) {
                Rcpp::stop("gpu_window: value column index out of bounds: %d", sp.value_idx);
            }
            if (value_pos.emplace(sp.value_idx, static_cast<cudf::size_type>(needed.size())).second) {
                needed.push_back(view.column(sp.value_idx));
            }
        }

        // --- Step 2: sort. Rows already in this order need no permutation, no gather and no
        // scatter: the stable one would be the identity. ---
        std::unique_ptr<cudf::column> perm;
        std::unique_ptr<cudf::table> gathered;
        cudf::table_view work_view(needed);
        if (!plain_frame) {
            if (sorted_path::check(sorted_path::Route::Window, sort_keys, orders, null_precs)) {
                sorted_path::hit(sorted_path::Site::Window);
            } else {
                // The key that leads the sort, when it is text, becomes INT32 ranks
                // (text_rank.hpp): the first group key, or in an ungrouped frame the first
                // order key (position 1, after the constant key; a frame without groups or an
                // order never gets here). Later text keys stay text. Here and not before the
                // check above, which looked at the strings: a sorted table encodes nothing.
                // That position is only read, after this point, for which rows are equal and
                // in what order, and ranks give both exactly as the strings do (equal
                // strings, equal ranks; byte order, rank order; NA rows equal to each other
                // and last). As a group key (ASCENDING, nulls AFTER) a NA row takes the rank
                // past the others and the rank has no nulls; as an order key it keeps them,
                // for the rank scans and percent_rank's count:
                //  - the sort and the gather below (the gather carries the rank column);
                //  - as the first group key: the groupby's keys (sorted::YES, equality only)
                //    and `n`, COUNT_ALL and the group sizes, which count rows through key
                //    column 0; rolling windows (grouped_rolling_window() and RollRows: group
                //    bounds and row numbers from the keys), shift (lag/lead), nth/first/last
                //    (positions in a group) and the sum rescan (groups only);
                //  - as the first order key: the rank scans on it (ties and order) and
                //    percent_rank's non-null count of it;
                //  - the scatter back, which uses `perm` and no key.
                // A value column is its own entry of `needed` (value_pos), copied from the
                // table's original column: lag(g) grouped by g still reads strings.
                const std::size_t lead = group_indices.size() == 0 ? 1 : 0;
                if ((rank = text_rank(needed[lead], lead == 0 ? RankNulls::Last : RankNulls::Keep))) needed[lead] = rank->view();
                const cudf::table_view ranked_keys(
                    std::vector<cudf::column_view>(needed.begin(), needed.begin() + n_sort_keys));
                perm = cudf::stable_sorted_order(ranked_keys, orders, null_precs);
                work_view = cudf::table_view(needed);
                gathered = cudf::gather(work_view, perm->view(), cudf::out_of_bounds_policy::DONT_CHECK);
                work_view = gathered->view();
            }
        }
        auto value_col = [&](const WindowSpec& sp) { return work_view.column(value_pos.at(sp.value_idx)); };

        // --- Step 3: the groupby. ---
        const cudf::table_view keys_view(
            std::vector<cudf::column_view>(work_view.begin(), work_view.begin() + n_group_cols));
        cudf::groupby::groupby gb(
            keys_view, cudf::null_policy::INCLUDE, cudf::sorted::YES,
            std::vector<cudf::order>(static_cast<size_t>(n_group_cols), cudf::order::ASCENDING),
            std::vector<cudf::null_order>(static_cast<size_t>(n_group_cols), cudf::null_order::AFTER));

        // --- Step 4: one result per spec, in `work_view`'s row order. ---
        std::map<Family, std::vector<size_t>> by_family;
        for (size_t i = 0; i < specs.size(); ++i) {
            if (!is_plain_row_number(specs[i])) by_family[window_family(specs[i])].push_back(i);
        }
        const std::vector<size_t>& scan_specs = by_family[Family::Scan];
        const std::vector<size_t>& rank_specs = by_family[Family::Rank];
        const std::vector<size_t>& shift_specs = by_family[Family::Shift];
        const std::vector<size_t>& agg_specs = by_family[Family::Agg];
        const std::vector<size_t>& rolling_specs = by_family[Family::Rolling];

        // The presorted rank scan needs the ranked column sorted within each group, so it has
        // to be the frame's first order column. (row_number(x) can have more after it: they
        // only break x's ties, through the sort.)
        for (size_t si : rank_specs) {
            const WindowSpec& sp = specs[si];
            if (order_idx_r.size() < 1 || sp.value_idx != order_idx_r[0] ||
                (order_idx_r.size() > 1 && sp.fn != "row_number")) {
                Rcpp::stop("gpu_window: internal: rank spec's value column must equal "
                           "the frame's first order column (fn = '%s')", sp.fn.c_str());
            }
        }

        std::vector<std::unique_ptr<cudf::column>> spec_results(specs.size());

        if (!scan_specs.empty() || !rank_specs.empty()) {
            struct ScanJob {
                size_t spec;
                int request;
                int null_seen = -1;       // cum*() of a column with nulls: the running MAX of
                                          // its null indicator
                bool int_cumsum = false;  // cumsum() of integers or logicals, in INT64
            };
            ScanRequests requests;
            std::vector<ScanJob> jobs;
            NanAsNull nan_as_null{work_view, {}};
            std::vector<std::unique_ptr<cudf::column>> keepalive;  // columns the requests view

            for (size_t si : scan_specs) {
                const WindowSpec& sp = specs[si];
                if (sp.fn == "row_number") {
                    // (COUNT_ALL reads no values: any column of the right length does)
                    jobs.push_back({si, add_request(requests, keys_view.column(0),
                                                    cudf::make_count_aggregation<cudf::groupby_scan_aggregation>(
                                                        cudf::null_policy::INCLUDE))});
                    continue;
                }
                const cudf::column_view values = sp.fn == "cummax" || sp.fn == "cummin"
                    ? nan_as_null(value_pos.at(sp.value_idx)) : value_col(sp);
                const bool is_bool = values.type().id() == cudf::type_id::BOOL8;
                const bool is_int = is_bool || values.type().id() == cudf::type_id::INT32;
                // A running sum of integers is exact in INT64, libcudf's own type for an INT32
                // source. A product is a double in R, where libcudf would wrap in INT64.
                cudf::column_view scanned = values;
                if ((sp.fn == "cumsum" && is_bool) || (sp.fn == "cumprod" && is_int)) {
                    keepalive.push_back(cudf::cast(values, cudf::data_type{
                        sp.fn == "cumsum" ? cudf::type_id::INT64 : cudf::type_id::FLOAT64}));
                    scanned = keepalive.back()->view();
                }
                ScanJob job{si, add_request(requests, scanned, make_cum_scan_agg(sp.fn))};
                job.int_cumsum = sp.fn == "cumsum" && is_int;
                if (values.has_nulls()) {
                    keepalive.push_back(null_indicator(values));
                    job.null_seen = add_request(requests, keepalive.back()->view(),
                                                cudf::make_max_aggregation<cudf::groupby_scan_aggregation>());
                }
                jobs.push_back(job);
            }
            // The ranked column at its order position: only that copy has NaN as null.
            for (size_t si : rank_specs) {
                jobs.push_back({si, add_request(requests, work_view.column(n_group_cols),
                                                make_rank_scan_agg(specs[si].fn, orders[n_group_cols],
                                                                   null_precs[n_group_cols]))});
            }

            auto [scan_keys, scans] = gb.scan(requests);

            for (const auto& job : jobs) {
                std::unique_ptr<cudf::column> result = std::move(scans[job.request].results[0]);
                // A double cumsum() is never -0. (An ungrouped scan is one group.)
                if (specs[job.spec].fn == "cumsum" && !job.int_cumsum) {
                    if (group_indices.size() == 0) {
                        unsign_zero_scan_one_group(result);
                    } else {
                        unsign_zero_sum(result);
                    }
                }

                // cum*() is NA from the first NA on, where libcudf's scan skips the null.
                if (job.null_seen >= 0) {
                    auto not_seen = cudf::binary_operation(
                        scans[job.null_seen].results[0]->view(), cudf::numeric_scalar<int8_t>(0, true),
                        cudf::binary_operator::EQUAL, bool8);
                    auto mask = cudf::bools_to_mask(not_seen->view());
                    result->set_null_mask(std::move(*mask.first), mask.second);
                }

                if (job.int_cumsum) {
                    // Base R's integer cumsum() is NA from the first overflow on, even if the
                    // running sum comes back in range, and warns. An overflow after an NA is
                    // not reported: R stops accumulating there.
                    result = as_type(std::move(result), cudf::data_type{cudf::type_id::INT64});
                    if (leaves_r_int_range(result->view())) {
                        cumsum_overflow = true;
                        auto abs_sum = cudf::unary_operation(result->view(), cudf::unary_operator::ABS);
                        auto bad = cudf::binary_operation(
                            abs_sum->view(), cudf::numeric_scalar<int64_t>(kRIntMax, true),
                            cudf::binary_operator::GREATER, bool8);
                        auto bad_filled = cudf::replace_nulls(bad->view(),
                                                              cudf::numeric_scalar<bool>(false, true));
                        auto bad_i8 = cudf::cast(bad_filled->view(), cudf::data_type{cudf::type_id::INT8});
                        ScanRequests sticky_requests;
                        add_request(sticky_requests, bad_i8->view(),
                                    cudf::make_max_aggregation<cudf::groupby_scan_aggregation>());
                        auto [sticky_keys, sticky] = gb.scan(sticky_requests);
                        auto from_bad = flag_is_set(sticky[0].results[0]->view());
                        result = null_where(std::move(result), from_bad->view());
                    }
                }

                spec_results[job.spec] = std::move(result);
            }
        }

        // percent_rank() is NaN (0 / 0) in a group with one non-NA value, where libcudf's
        // ONE_NORMALIZED gives 0.
        for (size_t si : rank_specs) {
            if (specs[si].fn != "percent_rank") continue;
            auto& res = spec_results[si];
            AggRequests requests;
            add_request(requests, work_view.column(n_group_cols),
                        cudf::make_count_aggregation<cudf::groupby_aggregation>(cudf::null_policy::EXCLUDE));
            add_request(requests, keys_view.column(0), get_groupby_agg("n"));
            auto [count_keys, counts] = gb.aggregate(requests);
            auto n_valid = cudf::repeat(cudf::table_view({counts[0].results[0]->view()}),
                                        counts[1].results[0]->view());
            auto is_single = cudf::binary_operation(
                n_valid->get_column(0).view(), cudf::numeric_scalar<int32_t>(1, true),
                cudf::binary_operator::EQUAL, bool8);
            auto valid = cudf::is_valid(res->view());
            auto patch = cudf::binary_operation(is_single->view(), valid->view(),
                                                cudf::binary_operator::LOGICAL_AND, bool8);
            res = cudf::copy_if_else(
                cudf::numeric_scalar<double>(std::numeric_limits<double>::quiet_NaN(), true),
                res->view(), patch->view());
        }

        if (!agg_specs.empty()) {
            // One aggregate() per frame, whose rows cudf::repeat() then spreads over the
            // groups' rows. (A sorted::YES groupby always takes libcudf's sort path, so result
            // row i is the i-th sorted group.)
            struct AggJob {
                size_t spec;
                int request;
                bool split_mean = false;  // see add_split_mean()
            };
            AggRequests requests;
            std::vector<AggJob> jobs;
            std::vector<std::unique_ptr<cudf::column>> ts_float_keepalive;
            std::map<size_t, cudf::type_id> ts_targets;  // Date/POSIXct mean()/median(), by spec
            const int group_size = add_request(requests, keys_view.column(0), get_groupby_agg("n"));

            NanAsNull nan_as_null{work_view, {}};
            auto agg_values = [&](const WindowSpec& sp) {
                return agg_reads_nan_as_null(window_agg_name(sp.fn), sp.na_rm)
                    ? nan_as_null(value_pos.at(sp.value_idx)) : value_col(sp);
            };

            for (size_t si : agg_specs) {
                const WindowSpec& sp = specs[si];
                if (sp.fn == "n") {
                    jobs.push_back({si, add_request(requests, keys_view.column(0), get_groupby_agg("n"))});
                    continue;
                }
                if (is_nth_fn(sp.fn)) {
                    if (!sp.has_value) {
                        Rcpp::stop("gpu_window: first()/last()/nth() require a value column");
                    }
                    if (sp.fn == "nth" && !sp.has_n) {
                        Rcpp::stop("gpu_window: nth() requires an element position");
                    }
                    jobs.push_back({si, add_request(requests, value_col(sp),
                                                    cudf::make_nth_element_aggregation<cudf::groupby_aggregation>(
                                                        nth_element_position(sp.fn, sp.n),
                                                        cudf::null_policy::INCLUDE))});
                    continue;
                }
                if (!sp.has_value) {
                    Rcpp::stop("gpu_window: '%s' requires a value column", sp.fn.c_str());
                }
                cudf::column_view values = agg_values(sp);
                const cudf::type_id ts_target = ts_agg_target(sp.fn, values.type().id());
                if (ts_target != cudf::type_id::EMPTY) {
                    ts_float_keepalive.push_back(ts_to_float64(values));
                    values = ts_float_keepalive.back()->view();
                    ts_targets[si] = ts_target;
                } else if (sp.fn == "mean" && values.type().id() == cudf::type_id::FLOAT64) {
                    jobs.push_back({si, add_split_mean(requests, values), true});
                    continue;
                }
                jobs.push_back({si, add_request(requests, values,
                                                get_groupby_agg(window_agg_name(sp.fn)))});
            }

            auto [agg_keys, aggs] = gb.aggregate(requests);

            // The zero sign and the overflow of a double sum() or mean() (zero_sign.hpp),
            // settled per group, before the broadcast. `perm` gives the rows' input positions
            // when the table was gathered.
            for (const auto& job : jobs) {
                if (!job.split_mean && specs[job.spec].fn != "sum") continue;
                auto& res = aggs[job.request];
                cudf::column_view perm_view;
                if (perm) perm_view = perm->view();
                const SumRescan fix = rescan_overflowed_sum(
                    res.results[0]->view(), gb, requests[job.request].values, cudf::table_view{}, true,
                    job.split_mean, !perm, perm ? &perm_view : nullptr);
                if (job.split_mean) {
                    finish_split_mean(res, fix);
                } else {
                    unsign_zero_sum(res.results[0]);
                    patch_overflowed_sums(res.results[0], fix);
                }
            }

            const cudf::column_view group_sizes = aggs[group_size].results[0]->view();
            std::vector<cudf::column_view> per_group;
            for (const auto& job : jobs) per_group.push_back(aggs[job.request].results[0]->view());
            auto per_row = cudf::repeat(cudf::table_view(per_group), group_sizes)->release();
            for (size_t k = 0; k < jobs.size(); ++k) spec_results[jobs[k].spec] = std::move(per_row[k]);

            // na.rm = FALSE: a group with an NA is NA.
            for (size_t si : agg_specs) {
                const WindowSpec& sp = specs[si];
                if (sp.na_rm || !agg_na_propagates(window_agg_name(sp.fn))) continue;
                const cudf::column_view values = agg_values(sp);
                if (!values.has_nulls()) continue;

                auto indicator = null_indicator(values);
                AggRequests null_requests;
                add_request(null_requests, indicator->view(), get_groupby_agg("max"));
                auto [null_keys, any_null] = gb.aggregate(null_requests);
                auto any_null_rows = cudf::repeat(
                    cudf::table_view({any_null[0].results[0]->view()}), group_sizes);
                auto has_null = flag_is_set(any_null_rows->get_column(0).view());
                spec_results[si] = null_where(std::move(spec_results[si]), has_null->view());
            }

            // na.rm = TRUE of a double: a group with no value left (null here) is NaN for
            // mean(), -Inf for max() and Inf for min(), as in R.
            for (size_t si : agg_specs) {
                const WindowSpec& sp = specs[si];
                auto& res = spec_results[si];
                if (!sp.na_rm || ts_targets.count(si) || res->type().id() != cudf::type_id::FLOAT64 ||
                    !(sp.fn == "mean" || sp.fn == "min" || sp.fn == "max")) {
                    continue;
                }
                double fill = sp.fn == "mean" ? std::numeric_limits<double>::quiet_NaN()
                            : sp.fn == "min" ? std::numeric_limits<double>::infinity()
                                             : -std::numeric_limits<double>::infinity();
                res = cudf::replace_nulls(res->view(), cudf::numeric_scalar<double>(fill, true));
            }

            for (const auto& [si, target] : ts_targets) {
                bool fraction = false;
                spec_results[si] = float64_to_ts(std::move(spec_results[si]), target, fraction);
                if (fraction) {
                    ts_fraction[specs[si].out_pos] = true;
                    any_ts_fraction = true;
                }
            }
        }

        if (!shift_specs.empty()) {
            std::vector<cudf::column_view> values;
            std::vector<cudf::size_type> offsets;
            std::vector<std::unique_ptr<cudf::scalar>> fill_scalars;
            for (size_t si : shift_specs) {
                const WindowSpec& sp = specs[si];
                if (!sp.has_value) {
                    Rcpp::stop("gpu_window: lag()/lead() require a value column");
                }
                values.push_back(value_col(sp));
                cudf::size_type n = sp.has_n ? sp.n : 1;
                offsets.push_back(sp.fn == "lag" ? n : -n);
                fill_scalars.push_back(build_scalar(
                    sp.out_type, sp.default_valid ? sp.default_value : R_NilValue, !sp.default_valid));
            }
            std::vector<std::reference_wrapper<cudf::scalar const>> fills;
            for (const auto& s : fill_scalars) fills.push_back(std::cref(*s));

            auto [shift_keys, shifted_tbl] = gb.shift(cudf::table_view(values), offsets, fills);
            auto shifted = shifted_tbl->release();
            for (size_t k = 0; k < shift_specs.size(); ++k) {
                spec_results[shift_specs[k]] = std::move(shifted[k]);
            }
        }

        if (!rolling_specs.empty()) {
            // Most numeric windows go through ops_rolling.cpp, whose cost doesn't depend on
            // the width (roll_native() decides). The rest (Date/POSIXct or logical min/max,
            // the narrow windows libcudf's kernel is faster at) takes
            // grouped_rolling_window(). R/roll.R treats NaN as NA in every roll_*(), under
            // both na.rm settings.
            NanAsNull nan_as_null{work_view, {}};
            std::map<cudf::size_type, std::vector<size_t>> native_by_pos;
            // (the row numbers are shared by roll_native()'s cost model and the scans)
            const bool real_groups = group_indices.size() > 0;
            RollRows roll_rows(gb, real_groups, keys_view.column(0), nrow);
            for (size_t si : rolling_specs) {
                const WindowSpec& sp = specs[si];
                if (!sp.has_value) {
                    Rcpp::stop("gpu_window: '%s' requires a value column", sp.fn.c_str());
                }
                if (!sp.has_n || sp.n < 1) {
                    Rcpp::stop("gpu_window: '%s' requires a positive window width", sp.fn.c_str());
                }
                const cudf::size_type pos = value_pos.at(sp.value_idx);
                const cudf::column_view values = nan_as_null(pos);
                const cudf::size_type w = sp.n;

                const RollShape shape{real_groups, values.has_nulls(), &roll_rows, sp.roll_path};
                if (roll_native(sp.fn, values.type().id(), w, sp.na_rm, shape)) {
                    native_by_pos[pos].push_back(si);
                    continue;
                }

                // na.rm = FALSE: w valid values out of w rows, so no NA is tolerated.
                // na.rm = TRUE: one valid value is enough, and the windows of fewer than w rows
                // at a group's start are made NA below. R's sd() of one value is NA (libcudf:
                // NaN), so roll_sd() needs two.
                cudf::size_type min_periods = sp.na_rm ? 1 : w;
                if (sp.fn == "roll_sd") min_periods = std::max<cudf::size_type>(min_periods, 2);
                auto result = cudf::grouped_rolling_window(keys_view, values, w, 0, min_periods,
                                                           *make_rolling_agg(sp.fn));
                if (sp.na_rm) {
                    auto rows = cudf::grouped_rolling_window(
                        keys_view, values, w, 0, 1,
                        *cudf::make_count_aggregation<cudf::rolling_aggregation>(cudf::null_policy::INCLUDE));
                    auto incomplete = cudf::binary_operation(
                        rows->view(), cudf::numeric_scalar<int32_t>(w, true),
                        cudf::binary_operator::LESS, bool8);
                    result = null_where(std::move(result), incomplete->view());
                }
                spec_results[si] = std::move(result);
            }

            for (const auto& [pos, native] : native_by_pos) {
                std::vector<RollReq> reqs;
                for (size_t si : native) reqs.push_back({specs[si].fn, specs[si].n, specs[si].na_rm});
                auto cols = roll_columns(roll_rows, nan_as_null(pos), reqs);
                for (size_t k = 0; k < native.size(); ++k) spec_results[native[k]] = std::move(cols[k]);
            }
        }

        // The R schema is authoritative: a result of another type is cast to the declared one.
        // An integer sum() declared INT32 is FLOAT64 when a group left R's integers.
        for (size_t i = 0; i < specs.size(); ++i) {
            const WindowSpec& sp = specs[i];
            if (is_plain_row_number(sp)) {
                spec_results[i] = row_number_sequence(sp);
                continue;
            }
            const cudf::data_type want = expr_type_from_str(sp.out_type);
            if (sp.has_value && want.id() == cudf::type_id::INT32 &&
                is_int_sum(sp.fn, value_col(sp).type().id())) {
                if (narrow_int_sum(spec_results[i])) {
                    sum_overflow[sp.out_pos] = true;
                    any_sum_overflow = true;
                }
                continue;
            }
            spec_results[i] = as_type(std::move(spec_results[i]), want);
        }

        // --- Step 5: perm[i] is the original row of sorted row i. (The target is only a
        // template: a permutation writes every row.) ---
        if (perm) {
            auto results = std::make_unique<cudf::table>(std::move(spec_results));
            spec_results = cudf::scatter(results->view(), perm->view(), results->view())->release();
        }
        for (size_t i = 0; i < specs.size(); ++i) {
            appended[static_cast<size_t>(specs[i].out_pos)] = std::move(spec_results[i]);
        }
    }

    // The input columns are shared with the input table, not copied.
    std::vector<SharedColumn> final_columns;
    final_columns.reserve(static_cast<size_t>(n_input + n_appended));
    for (int i = 0; i < n_input; ++i) {
        final_columns.push_back(get_shared_column(ptr, i));
    }
    for (int i = 0; i < n_appended; ++i) {
        if (!appended[static_cast<size_t>(i)]) {
            Rcpp::stop("gpu_window: internal: appended column %d was never computed", i);
        }
        final_columns.push_back(share_column(std::move(appended[static_cast<size_t>(i)])));
    }

    SEXP out = make_gpu_table_xptr(std::move(final_columns));
    Rcpp::Shield<SEXP> keep(out);
    if (cumsum_overflow) {
        Rcpp::LogicalVector flag(1, true);
        Rf_setAttrib(out, Rf_install("cumsum_overflow"), flag);
    }
    if (any_sum_overflow) Rf_setAttrib(out, Rf_install("sum_overflow"), sum_overflow);
    if (any_ts_fraction) Rf_setAttrib(out, Rf_install("ts_fraction"), ts_fraction);
    return out;
}
