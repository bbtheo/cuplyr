// ops_groupby.cpp: gpu_summarise() and the grouping metadata (group keys, counts, rows).
#include "gpu_table.hpp"
#include "ast_builder.hpp"
#include "column_utils.hpp"
#include "groupby_aggs.hpp"
#include "int_sum.hpp"
#include "zero_sign.hpp"
#include "ts_agg.hpp"
#include "sorted_path.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/reshape.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/groupby.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include "cuplyr_compat.hpp"  // distinct_count() header differs by libcudf version
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/table/table.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <vector>

#include <Rcpp.h>

using namespace Rcpp;
using namespace cudf;

namespace cuplyr {

// The aggregations that are more than get_groupby_agg() plus the NA rule each have a request
// of their own. any()/all() are a MAX/MIN of the logicals (libcudf has no groupby ANY/ALL).
enum class AggKind { SIMPLE, QUANTILE, NUNIQUE, NTH_ELEMENT, ANY, ALL };

AggKind classify_agg(const std::string& agg_type) {
    if (agg_type == "quantile") return AggKind::QUANTILE;
    if (agg_type == "n_distinct") return AggKind::NUNIQUE;
    if (agg_type == "first" || agg_type == "last" || agg_type == "nth") return AggKind::NTH_ELEMENT;
    if (agg_type == "any") return AggKind::ANY;
    if (agg_type == "all") return AggKind::ALL;
    return AggKind::SIMPLE;
}

// any()/all() with R's three-valued logic. `reduced` is the group's MAX (any) or MIN (all),
// which skip nulls: a group of nulls only comes back null and gets the value of an empty
// vector, FALSE for any() and TRUE for all(). `has_null` (na.rm = FALSE; INT8 per group)
// turns an any() that found no TRUE, or an all() that found no FALSE, into NA.
std::unique_ptr<cudf::column> combine_any_all(
    const cudf::column_view& reduced,
    const cudf::column_view* has_null,
    bool is_any) {
    cudf::numeric_scalar<bool> identity_scalar(!is_any, true);
    auto reduced_is_null = cudf::is_null(reduced);
    auto filled = cudf::copy_if_else(identity_scalar, reduced, reduced_is_null->view());
    if (has_null == nullptr) return filled;

    auto has_null_bool = flag_is_set(*has_null);
    std::unique_ptr<cudf::column> not_filled;
    if (is_any) not_filled = cudf::unary_operation(filled->view(), cudf::unary_operator::NOT);
    auto unknown = cudf::binary_operation(
        is_any ? not_filled->view() : filled->view(), has_null_bool->view(),
        cudf::binary_operator::LOGICAL_AND, cudf::data_type{cudf::type_id::BOOL8});
    return null_where(std::move(filled), unknown->view());
}

// A group with no value left (all NA under na.rm = TRUE) gets what R gives for an empty
// vector: sum() 0, mean() NaN, min() Inf and max() -Inf, both with a warning, which R raises
// from the "identity_rows" attribute. sd(), var() and median() are NA there, as libcudf's
// null result already says.

// A min()/max() whose empty group holds +-Inf. An INT32 column can't, so it becomes FLOAT64
// as soon as one group is empty, as in dplyr. Every other type keeps a null.
bool minmax_has_identity(const std::string& agg_type, cudf::type_id id) {
    return (agg_type == "min" || agg_type == "max") &&
           (id == cudf::type_id::FLOAT64 || id == cudf::type_id::INT32);
}

// A min()/max() whose empty group dplyr warns about: also of a string (NA) or a Date /
// POSIXct (dplyr's +-Inf, which a GPU timestamp can't hold).
bool minmax_counts_hits(const std::string& agg_type, cudf::type_id id) {
    return minmax_has_identity(agg_type, id) ||
           ((agg_type == "min" || agg_type == "max") &&
            (id == cudf::type_id::STRING || id == cudf::type_id::TIMESTAMP_DAYS ||
             id == cudf::type_id::TIMESTAMP_MICROSECONDS));
}

// The 1-based positions of the true rows of a BOOL8 mask (no nulls), on the host. Only
// called when some group is known to be a hit.
Rcpp::IntegerVector mask_rows(const cudf::column_view& mask) {
    std::vector<int8_t> host(static_cast<size_t>(mask.size()));
    copy_to_host(host.data(), mask.data<int8_t>(), host.size(), "gpu_summarise identity mask download");
    std::vector<int> rows;
    for (size_t j = 0; j < host.size(); ++j) {
        if (host[j]) rows.push_back(static_cast<int>(j) + 1);
    }
    return Rcpp::IntegerVector(rows.begin(), rows.end());
}

// Does the aggregation need the group's number of values to find the empty groups? For
// min()/max() only when R asked for the report (`identity_flag`) and the column has nulls:
// without one no group is empty.
bool needs_identity_fix(const std::string& agg_type, bool na_rm_flag,
                         const cudf::column_view& value_view, bool identity_flag) {
    if (!na_rm_flag) return false;
    if (agg_type == "sum" || agg_type == "mean") return true;
    return identity_flag && value_view.has_nulls() &&
           minmax_counts_hits(agg_type, value_view.type().id());
}

// Gives the empty groups of `result` (`valid_counts`, INT32 per group, is 0) the value above.
// For a min()/max() of an `input` column, `hit_mask` gets the BOOL8 mask of those groups when
// there are any.
void fill_empty_groups(std::unique_ptr<cudf::column>& result, const std::string& agg_type,
                       cudf::type_id input, const cudf::column_view& valid_counts,
                       std::unique_ptr<cudf::column>& hit_mask) {
    auto is_empty = cudf::binary_operation(
        valid_counts, cudf::numeric_scalar<int32_t>(0, true), cudf::binary_operator::EQUAL,
        cudf::data_type{cudf::type_id::BOOL8});
    if (agg_type == "sum" || agg_type == "mean") {
        std::unique_ptr<cudf::scalar> value;
        if (result->type().id() == cudf::type_id::INT64) {
            value = std::make_unique<cudf::numeric_scalar<int64_t>>(0, true);
        } else {
            const double v = agg_type == "sum" ? 0.0 : std::nan("");
            value = std::make_unique<cudf::numeric_scalar<double>>(v, true);
        }
        result = cudf::copy_if_else(*value, result->view(), is_empty->view());
        return;
    }
    if (!any_true(is_empty->view())) return;
    if (minmax_has_identity(agg_type, input)) {
        const double inf = std::numeric_limits<double>::infinity();
        result = as_type(std::move(result), cudf::data_type{cudf::type_id::FLOAT64});
        result = cudf::copy_if_else(cudf::numeric_scalar<double>(agg_type == "min" ? inf : -inf, true),
                                    result->view(), is_empty->view());
    }
    hit_mask = std::move(is_empty);
}

// The one row of an ungrouped summarise() of an empty table: dplyr evaluates each expression
// once on an empty vector. `identity_used` reports a min()/max() (with R's warning).
std::unique_ptr<cudf::column> empty_input_reduction(const std::string& agg_type,
                                                    cudf::data_type in_type,
                                                    bool identity_flag,
                                                    bool& identity_used) {
    auto row = [](auto v, bool valid = true) {
        return cudf::make_column_from_scalar(cudf::numeric_scalar<decltype(v)>(v, valid), 1);
    };
    const auto id = in_type.id();
    if (agg_type == "n" || agg_type == "n_distinct") return row(int32_t{0});
    if (agg_type == "sum") {
        const bool integer = id == cudf::type_id::INT32 || id == cudf::type_id::INT64 ||
                             id == cudf::type_id::INT16 || id == cudf::type_id::INT8 ||
                             id == cudf::type_id::BOOL8;
        return integer ? row(int64_t{0}) : row(0.0);
    }
    if (agg_type == "mean") return row(std::nan(""));
    if (agg_type == "any") return row(false);
    if (agg_type == "all") return row(true);
    if (agg_type == "median" || agg_type == "std" || agg_type == "variance" ||
        agg_type == "quantile") {
        return row(0.0, false);
    }
    if (identity_flag && minmax_counts_hits(agg_type, id)) {
        identity_used = true;
        const double inf = std::numeric_limits<double>::infinity();
        if (minmax_has_identity(agg_type, id)) return row(agg_type == "min" ? inf : -inf);
    }
    return cudf::make_column_from_scalar(*cudf::make_default_constructed_scalar(in_type), 1);
}

bool is_float_type(cudf::type_id id) {
    return id == cudf::type_id::FLOAT64 || id == cudf::type_id::FLOAT32;
}

// `col` with every NaN made null, when it holds one; nullptr otherwise. A finite sum rules a
// NaN out for almost every column with one reduction; only a non-finite one (or an overflow)
// runs the exact check.
std::unique_ptr<cudf::column> inspect_float_column(cudf::column_view col) {
    if (col.size() == 0 || col.null_count() == col.size() || column_sum_is_finite(col)) return nullptr;
    auto nan_flags = cudf::is_nan(col);
    if (!any_true(nan_flags->view())) return nullptr;
    auto copy = std::make_unique<cudf::column>(col);
    auto mask = cuplyr::nan_null_mask(col);
    copy->set_null_mask(std::move(*mask.first), mask.second);
    return copy;
}

// The quantile() aggregations of one gpu_summarise() call (and the median() of a float
// column, at 0.5). All the probabilities asked of one value column ride in ONE groupby
// request, so libcudf sorts that column once: one aggregation each of LOWER and HIGHER over
// the K distinct probabilities, whose G * K values come back group-major (group g, k-th
// probability: row g * K + k), and the count of valid values.
//
// The value is R's type 7, computed from LOWER and HIGHER because libcudf's LINEAR differs:
// LINEAR interpolates even at a whole position (0 * Inf = NaN, noise next to a far
// neighbour), where R takes the element, and its lo + (hi - lo) * f is a few ulps off R's
// (1 - h) * x[lo] + h * x[hi]. R's index 1 + (n - 1) * p is also rounded twice, so it can be
// whole where libcudf's position keeps a 1e-16 fraction: type7() recomputes it.
struct QuantileRequests {
    struct Slot { int req = -1; int k = -1; };
    // One value column's request.
    struct Batch {
        std::vector<double> probs;  // the distinct probabilities, in first-asked order
        int lo = -1, hi = -1, cnt = -1;  // positions in the request's aggregations
        int pending = 0;            // slots still to take
        bool done = false;          // type7() ran
        std::unique_ptr<cudf::column> flat;  // the type-7 value of every (group, probability)
        std::unique_ptr<cudf::column> by_prob;  // the same, probability-major
    };
    std::vector<Slot> slot;
    std::map<int, int> request_of_key;
    std::map<int, Batch> batch;  // by request

    explicit QuantileRequests(int num_aggs) : slot(num_aggs) {}

    // `key` identifies the value column (equal keys share a request).
    void add(std::vector<cudf::groupby::aggregation_request>& requests, int i, int key,
             cudf::column_view values, double p) {
        auto [found, is_new] = request_of_key.try_emplace(key, -1);
        if (is_new) {
            found->second = add_request(
                requests, values,
                cudf::make_count_aggregation<cudf::groupby_aggregation>(cudf::null_policy::EXCLUDE));
            batch[found->second].cnt = 0;
        }
        Batch& b = batch[found->second];
        auto at = std::find(b.probs.begin(), b.probs.end(), p);
        slot[i] = {found->second, static_cast<int>(at - b.probs.begin())};
        if (at == b.probs.end()) b.probs.push_back(p);
        ++b.pending;
    }

    // Once every slot is added: the quantile aggregations of each request.
    void finish_requests(std::vector<cudf::groupby::aggregation_request>& requests) {
        for (auto& [r, b] : batch) {
            auto& aggs = requests[r].aggregations;
            b.lo = static_cast<int>(aggs.size());
            aggs.push_back(cudf::make_quantile_aggregation<cudf::groupby_aggregation>(
                b.probs, cudf::interpolation::LOWER));
            b.hi = static_cast<int>(aggs.size());
            aggs.push_back(cudf::make_quantile_aggregation<cudf::groupby_aggregation>(
                b.probs, cudf::interpolation::HIGHER));
        }
    }

    bool has(int i) const { return slot[i].req >= 0; }

    // The type-7 value of every (group, probability) of a request, flat.
    std::unique_ptr<cudf::column> type7(cudf::groupby::aggregation_result& res, Batch& b) {
        const cudf::data_type f64{cudf::type_id::FLOAT64};
        const cudf::data_type b8{cudf::type_id::BOOL8};
        const cudf::size_type K = static_cast<cudf::size_type>(b.probs.size());
        const cudf::size_type G = res.results[b.cnt]->size();
        if (res.results[b.lo]->size() != G * K || res.results[b.hi]->size() != G * K) {
            Rcpp::stop("internal error: unexpected quantile result layout");
        }
        // (LOWER/HIGHER keep the value column's type; the arithmetic is on doubles)
        res.results[b.lo] = as_type(std::move(res.results[b.lo]), f64);
        res.results[b.hi] = as_type(std::move(res.results[b.hi]), f64);
        cudf::column_view lower = res.results[b.lo]->view();
        cudf::column_view higher = res.results[b.hi]->view();

        // n1 = max(count - 1, 0) per group
        auto n = cudf::cast(res.results[b.cnt]->view(), f64);
        auto minus1 = cudf::binary_operation(n->view(), cudf::numeric_scalar<double>(1.0, true),
                                             cudf::binary_operator::SUB, f64);
        n.reset();
        auto n1 = cudf::binary_operation(minus1->view(), cudf::numeric_scalar<double>(0.0, true),
                                         cudf::binary_operator::NULL_MAX, f64);
        minus1.reset();

        // The probabilities on the device, once for every chunk.
        std::unique_ptr<cudf::column> ps;
        if (K > 1) ps = column_from_host(cudf::type_id::FLOAT64, b.probs, "quantile probabilities");

        // The values of groups [g0, g1), flat. Only the output, `lower` and
        // `higher` are G * K long at once: the temporaries (n1 and p laid out
        // like the values, the comparisons, the interpolation) are a chunk's.
        auto compute_groups = [&](cudf::size_type g0, cudf::size_type g1) {
            const cudf::size_type Gc = g1 - g0;
            auto lower_c = cudf::slice(lower, {g0 * K, g1 * K})[0];
            auto higher_c = cudf::slice(higher, {g0 * K, g1 * K})[0];
            auto n1_c = cudf::slice(n1->view(), {g0, g1})[0];
            std::unique_ptr<cudf::column> n1_flat, p_flat;
            if (K > 1) {
                n1_flat = std::move(cudf::repeat(cudf::table_view({n1_c}), K)->release()[0]);
                p_flat = std::move(cudf::tile(cudf::table_view({ps->view()}), Gc)->release()[0]);
            } else {
                p_flat = cudf::make_column_from_scalar(cudf::numeric_scalar<double>(b.probs[0], true), Gc);
            }
            cudf::column_view n1_v = n1_flat ? n1_flat->view() : n1_c;

            // The type-7 index of stats:::quantile.default, each step its own AST
            // operation (evaluated one at a time, so a fused multiply-add cannot
            // form): it rounds the product and the +1 separately, and the
            // interpolation (1 - h) * x[lo] + h * x[hi] rounds each product.
            using Op = AstBuilder::Op;
            using Expr = AstBuilder::Expr;
            auto compute = [&](auto const& build) {
                AstBuilder t;
                return cudf::compute_column(
                    cudf::table_view({n1_v, p_flat->view(), lower_c, higher_c}), build(t));
            };
            auto prod = [](AstBuilder& t) -> const Expr& { return t.op(Op::MUL, t.col(0), t.col(1)); };
            auto idx = [&](AstBuilder& t) -> const Expr& { return t.op(Op::ADD, prod(t), t.lit(1.0)); };
            auto h = [&](AstBuilder& t) -> const Expr& {
                return t.op(Op::SUB, idx(t), t.op(Op::FLOOR, idx(t)));
            };
            auto whole = compute([&](AstBuilder& t) -> const Expr& {
                return t.op(Op::EQUAL, idx(t), t.op(Op::FLOOR, idx(t)));
            });
            // A whole index names the element at 0-based idx - 1: LOWER (the floor of
            // libcudf's position) where that is floor(prod), else HIGHER.
            auto on_lower = compute([&](AstBuilder& t) -> const Expr& {
                return t.op(Op::EQUAL, t.op(Op::SUB, idx(t), t.lit(1.0)), t.op(Op::FLOOR, prod(t)));
            });
            auto interp = compute([&](AstBuilder& t) -> const Expr& {
                return t.op(Op::ADD, t.op(Op::MUL, t.op(Op::SUB, t.lit(1.0), h(t)), t.col(2)),
                            t.op(Op::MUL, h(t), t.col(3)));
            });
            n1_flat.reset();
            p_flat.reset();

            // The lower value wherever LOWER and HIGHER agree. (A null, an all-NA group
            // under na.rm = TRUE, compares to null, which copy_if_else treats as false: it
            // keeps `interp`, itself null there.)
            auto same = cudf::binary_operation(lower_c, higher_c, cudf::binary_operator::EQUAL, b8);
            auto at_index = cudf::copy_if_else(lower_c, higher_c, on_lower->view());
            on_lower.reset();
            auto picked = cudf::copy_if_else(lower_c, interp->view(), same->view());
            same.reset();
            interp.reset();
            return cudf::copy_if_else(at_index->view(), picked->view(), whole->view());
        };

        // A null in `lower`/`higher` is null in its chunk's values: the output then has a
        // mask, all valid to begin with, that each chunk's copy writes, and its null count
        // is taken last.
        constexpr cudf::size_type kChunkRows = 1 << 19;
        const cudf::size_type per_chunk = std::max<cudf::size_type>(1, kChunkRows / K);
        std::unique_ptr<cudf::column> out;
        if (G <= per_chunk) {
            out = compute_groups(0, G);
        } else {
            const bool nulls = lower.has_nulls() || higher.has_nulls();
            out = cudf::make_numeric_column(f64, G * K,
                                            nulls ? cudf::mask_state::ALL_VALID : cudf::mask_state::UNALLOCATED);
            auto mv = out->mutable_view();
            for (cudf::size_type g0 = 0; g0 < G; g0 += per_chunk) {
                auto c = compute_groups(g0, std::min(G, g0 + per_chunk));
                cudf::copy_range_in_place(c->view(), mv, 0, c->size(), g0 * K);
            }
            if (nulls) {
                out->set_null_count(cudf::null_count(out->view().null_mask(), 0, out->size()));
            }
        }
        res.results[b.lo].reset();
        res.results[b.hi].reset();
        return out;
    }

    // The column of slot `i`: its probability's G values.
    std::unique_ptr<cudf::column> take(std::vector<cudf::groupby::aggregation_result>& results,
                                       int i) {
        const Slot& s = slot[i];
        Batch& b = batch[s.req];
        if (!b.done) { b.flat = type7(results[s.req], b); b.done = true; }
        const cudf::size_type K = static_cast<cudf::size_type>(b.probs.size());
        std::unique_ptr<cudf::column> out;
        if (K == 1) {
            // (another slot of the same probability needs the column again)
            out = b.pending == 1 ? std::move(b.flat) : std::make_unique<cudf::column>(b.flat->view());
        } else {
            const cudf::size_type G = (b.flat ? b.flat : b.by_prob)->size() / K;
            if (!b.by_prob) {
                // one gather puts the values probability-major: row k * G + g
                // takes the value at g * K + k
                auto r = cudf::sequence(G * K, cudf::numeric_scalar<int32_t>(0, true),
                                        cudf::numeric_scalar<int32_t>(1, true));
                AstBuilder t;
                using Op = AstBuilder::Op;
                const auto& row = t.col(0);
                const auto& g_lit = t.ilit(G);
                const auto& map = t.op(Op::ADD, t.op(Op::MUL, t.op(Op::MOD, row, g_lit), t.ilit(K)),
                                       t.op(Op::DIV, row, g_lit));
                auto rows = cudf::compute_column(cudf::table_view({r->view()}), map);
                r.reset();
                b.by_prob = std::move(cudf::gather(cudf::table_view({b.flat->view()}), rows->view(),
                                                   cudf::out_of_bounds_policy::DONT_CHECK)->release()[0]);
                b.flat.reset();
            }
            auto part = cudf::slice(b.by_prob->view(), {s.k * G, (s.k + 1) * G})[0];
            out = std::make_unique<cudf::column>(part);
        }
        if (--b.pending == 0) { b.flat.reset(); b.by_prob.reset(); }
        return out;
    }
};

} // namespace cuplyr

// `na_rm`, `agg_extra` (quantile()'s probability, nth()'s position) and `identity` hold one
// entry per aggregation. Every groupby here takes null_policy::INCLUDE: NA is a group of its
// own in dplyr, where libcudf's default drops those rows. `group_order`: "keys" sorts the
// groups by key, "first" (dplyr's `.by =`) keeps them in order of first appearance.
//
// Attributes of the result pointer, one entry per aggregation:
//   - "identity_rows": the 1-based result rows whose min()/max() had no value, so that R can
//     warn like dplyr and reconcile an INT32 -> FLOAT64 promotion. NA is the one evaluation
//     dplyr makes on a grouped input without rows. Only where `identity` asks for it.
//   - "sum_overflow": an integer sum() left R's integers and is FLOAT64 (int_sum.hpp).
//   - "ts_fraction": a Date mean()/median() had a fraction and was floored (ts_agg.hpp).
// [[Rcpp::export]]
SEXP gpu_summarise(SEXP xptr, IntegerVector group_indices,
                   IntegerVector agg_col_indices, CharacterVector agg_types,
                   LogicalVector na_rm, NumericVector agg_extra,
                   LogicalVector identity, std::string group_order) {
    using namespace cuplyr;

    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    cudf::table_view view = get_table_view(ptr);

    if (group_order != "keys" && group_order != "first") {
        Rcpp::stop("group_order must be \"keys\" or \"first\"");
    }
    const bool first_order = group_order == "first";

    int num_aggs = agg_col_indices.size();
    int num_groups = group_indices.size();

    if (na_rm.size() != num_aggs) {
        Rcpp::stop("na_rm length (%d) must match agg_col_indices length (%d)",
                   na_rm.size(), num_aggs);
    }
    if (agg_extra.size() != num_aggs) {
        Rcpp::stop("agg_extra length (%d) must match agg_col_indices length (%d)",
                   agg_extra.size(), num_aggs);
    }
    if (identity.size() != num_aggs) {
        Rcpp::stop("identity length (%d) must match agg_col_indices length (%d)",
                   identity.size(), num_aggs);
    }
    for (int i = 0; i < num_groups; ++i) {
        if (group_indices[i] < 0 || group_indices[i] >= view.num_columns()) {
            Rcpp::stop("Group column index out of bounds: " +
                       std::to_string(group_indices[i]));
        }
    }
    for (int i = 0; i < num_aggs; ++i) {
        if (agg_col_indices[i] < 0 || agg_col_indices[i] >= view.num_columns()) {
            Rcpp::stop("Aggregation column index out of bounds: " +
                       std::to_string(agg_col_indices[i]));
        }
    }
    const std::vector<std::string> types = Rcpp::as<std::vector<std::string>>(agg_types);

    List identity_rows(num_aggs);
    for (int i = 0; i < num_aggs; ++i) identity_rows[i] = IntegerVector(0);
    LogicalVector sum_overflow(num_aggs, false);
    LogicalVector ts_fraction(num_aggs, false);
    auto finish = [&](std::unique_ptr<cudf::table> result) {
        SEXP out = make_gpu_table_xptr(std::move(result));
        Rcpp::Shield<SEXP> keep(out);
        Rf_setAttrib(out, Rf_install("identity_rows"), identity_rows);
        Rf_setAttrib(out, Rf_install("sum_overflow"), sum_overflow);
        Rf_setAttrib(out, Rf_install("ts_fraction"), ts_fraction);
        return out;
    };

    // The column aggregation i reads, `eff[i]`: its input, or
    //   - `cast_input[i]`: a logical min()/max() as INT32 (dplyr's result is an integer), or a
    //     Date/POSIXct mean()/median() as FLOAT64 (`ts_target[i]` is the type to go back to);
    //   - the NaN-as-null copy of a float column that holds a NaN, where R counts NaN as
    //     missing. A column is inspected at most once per call.
    // median() of a float column (`median_q[i]`) goes through QuantileRequests at 0.5:
    // libcudf's MEDIAN is LINEAR and gives NaN next to +-Inf.
    std::vector<std::unique_ptr<cudf::column>> cast_input(num_aggs);
    std::vector<cudf::type_id> ts_target(num_aggs, cudf::type_id::EMPTY);
    std::map<int, std::unique_ptr<cudf::column>> nan_nulled;
    std::vector<cudf::column_view> eff(num_aggs);
    std::vector<char> median_q(num_aggs, 0);
    for (int i = 0; i < num_aggs; ++i) {
        const std::string& t = types[i];
        cudf::column_view col = view.column(agg_col_indices[i]);
        ts_target[i] = ts_agg_target(t, col.type().id());
        if ((t == "min" || t == "max") && col.type().id() == cudf::type_id::BOOL8) {
            cast_input[i] = cudf::cast(col, cudf::data_type{cudf::type_id::INT32});
        } else if (ts_target[i] != cudf::type_id::EMPTY) {
            cast_input[i] = ts_to_float64(col);
        }
        if (cast_input[i]) {
            eff[i] = cast_input[i]->view();
            continue;
        }
        eff[i] = col;
        if (!is_float_type(col.type().id()) ||
            !agg_reads_nan_as_null(t, static_cast<bool>(na_rm[i]))) {
            continue;
        }
        median_q[i] = t == "median";
        auto it = nan_nulled.find(agg_col_indices[i]);
        if (it == nan_nulled.end()) {
            it = nan_nulled.emplace(agg_col_indices[i], inspect_float_column(col)).first;
        }
        if (it->second) eff[i] = it->second->view();
    }

    // A double mean() is its sum over its count (add_split_mean()); a Date/POSIXct or integer
    // mean can't be -0 and keeps MEAN.
    auto split_mean = [&](int i) {
        return types[i] == "mean" && !cast_input[i] && eff[i].type().id() == cudf::type_id::FLOAT64;
    };

    // The requests of one aggregation, as positions in a requests vector (-1: none). They have
    // to be answered by one aggregate() call: libcudf doesn't promise two calls the same group
    // order.
    struct AggRequests {
        int own = -1;
        int any_null = -1;  // the MAX of the null indicator
        int valid = -1;     // the number of values
    };
    using Requests = std::vector<cudf::groupby::aggregation_request>;
    using Columns = std::vector<std::unique_ptr<cudf::column>>;
    // (`indicators` keeps the columns alive that the requests hold views of)
    auto add_any_null = [&](int i, Requests& requests, Columns& indicators) {
        indicators.push_back(null_indicator(eff[i]));
        return add_request(requests, indicators.back()->view(),
                           cudf::make_max_aggregation<cudf::groupby_aggregation>());
    };
    auto add_agg = [&](int i, Requests& requests, Columns& indicators) {
        const std::string& t = types[i];
        const AggKind kind = classify_agg(t);
        const bool drop_na = static_cast<bool>(na_rm[i]);
        const auto nulls = drop_na ? cudf::null_policy::EXCLUDE : cudf::null_policy::INCLUDE;
        std::unique_ptr<cudf::groupby_aggregation> agg;
        switch (kind) {
            case AggKind::NUNIQUE:
                agg = cudf::make_nunique_aggregation<cudf::groupby_aggregation>(nulls);
                break;
            case AggKind::NTH_ELEMENT:
                agg = cudf::make_nth_element_aggregation<cudf::groupby_aggregation>(
                    nth_element_position(t, agg_extra[i]), nulls);
                break;
            case AggKind::ANY:
                agg = cudf::make_max_aggregation<cudf::groupby_aggregation>();
                break;
            case AggKind::ALL:
                agg = cudf::make_min_aggregation<cudf::groupby_aggregation>();
                break;
            default:
                if (!split_mean(i)) agg = get_groupby_agg(t);
        }
        AggRequests at;
        at.own = agg ? add_request(requests, eff[i], std::move(agg)) : add_split_mean(requests, eff[i]);
        if (kind == AggKind::ANY || kind == AggKind::ALL) {
            if (!drop_na) at.any_null = add_any_null(i, requests, indicators);
        } else if (kind == AggKind::SIMPLE) {
            if (agg_na_propagates(t) && !drop_na && eff[i].has_nulls()) {
                at.any_null = add_any_null(i, requests, indicators);
            } else if (needs_identity_fix(t, drop_na, eff[i], static_cast<bool>(identity[i]))) {
                at.valid = add_request(
                    requests, eff[i],
                    cudf::make_count_aggregation<cudf::groupby_aggregation>(cudf::null_policy::EXCLUDE));
            }
        }
        return at;
    };

    // The overflowed groups of a double sum() or mean(), settled while the groupby is alive
    // (nothing for any other aggregation). `keys` are the result keys of the call that made
    // `r`; `sorted`: gb is sorted::YES.
    auto rescan_sum = [&](int i, cudf::groupby::aggregation_result const& r, cudf::groupby::groupby& gb,
                          cudf::table_view keys, bool sorted) {
        const bool mean = split_mean(i);
        const bool double_sum = types[i] == "sum" && eff[i].type().id() == cudf::type_id::FLOAT64;
        if (!mean && !double_sum) return SumRescan{};
        return rescan_overflowed_sum(r.results[0]->view(), gb, eff[i], keys, sorted, mean, sorted);
    };

    // The last step of every result: an integer sum() becomes INT32, a double one is never -0
    // (a mean() took its sign from its sum), a Date/POSIXct mean()/median() goes back to its
    // type.
    auto finish_type = [&](int i, std::unique_ptr<cudf::column>& col) {
        if (is_int_sum(types[i], view.column(agg_col_indices[i]).type().id())) {
            sum_overflow[i] = narrow_int_sum(col);
        } else if (types[i] == "sum") {
            unsign_zero_sum(col);
        }
        if (ts_target[i] != cudf::type_id::EMPTY) {
            bool fraction = false;
            col = float64_to_ts(std::move(col), ts_target[i], fraction);
            ts_fraction[i] = fraction;
        }
    };

    // Aggregation i's result column from the results of its requests. `hit_mask`: see
    // fill_empty_groups().
    auto finish_agg = [&](int i, AggRequests const& at,
                          std::vector<cudf::groupby::aggregation_result>& results,
                          SumRescan const& fix, std::unique_ptr<cudf::column>& hit_mask) {
        const AggKind kind = classify_agg(types[i]);
        auto& own = results[at.own];
        cudf::column_view any_null;
        if (at.any_null >= 0) any_null = results[at.any_null].results[0]->view();
        if (kind == AggKind::ANY || kind == AggKind::ALL) {
            return combine_any_all(own.results[0]->view(), at.any_null >= 0 ? &any_null : nullptr,
                                   kind == AggKind::ANY);
        }
        if (split_mean(i)) {
            finish_split_mean(own, fix);
        } else {
            patch_overflowed_sums(own.results[0], fix);
        }
        std::unique_ptr<cudf::column> out = std::move(own.results[0]);
        if (at.any_null >= 0) {
            auto has_null = flag_is_set(any_null);
            out = null_where(std::move(out), has_null->view());
        } else if (at.valid >= 0) {
            fill_empty_groups(out, types[i], eff[i].type().id(),
                              results[at.valid].results[0]->view(), hit_mask);
        }
        finish_type(i, out);
        return out;
    };

    auto is_quantile = [&](int i) { return median_q[i] || types[i] == "quantile"; };
    // Has a quantile() or float median() an NA to answer for (na.rm = FALSE)? median() is NA
    // then; quantile() is an error in R, and dplyr's call fails as soon as one group has one.
    auto quantile_has_na = [&](int i) {
        const bool has_na = !static_cast<bool>(na_rm[i]) && eff[i].has_nulls();
        if (has_na && !median_q[i]) {
            Rcpp::stop("quantile(): missing values and NaN's not allowed if na.rm = FALSE. "
                       "Use na.rm = TRUE to ignore missing values.");
        }
        return has_na;
    };
    // (the quantiles of one column share a request: they read the same `eff`)
    auto add_quantile = [&](int i, QuantileRequests& quantiles, Requests& requests) {
        quantiles.add(requests, i, agg_col_indices[i], eff[i], median_q[i] ? 0.5 : agg_extra[i]);
    };

    Columns result_columns;

    // (libcudf's groupby has no group for an ungrouped table without rows)
    if (num_groups == 0 && view.num_rows() == 0) {
        for (int i = 0; i < num_aggs; ++i) {
            bool used = false;
            result_columns.push_back(empty_input_reduction(
                types[i], eff[i].type(), static_cast<bool>(identity[i]), used));
            if (used) identity_rows[i] = IntegerVector::create(1);
            finish_type(i, result_columns.back());
        }
        return finish(std::make_unique<cudf::table>(std::move(result_columns)));
    }

    if (num_groups == 0) {
        // One group: the whole table, keyed by a constant. One groupby, declared sorted,
        // serves every aggregation of the call.
        std::unique_ptr<cudf::column> const_key;
        std::unique_ptr<cudf::groupby::groupby> const_gb;
        auto whole_table_groupby = [&]() -> cudf::groupby::groupby& {
            if (!const_gb) {
                const_key = cudf::make_column_from_scalar(
                    cudf::numeric_scalar<int32_t>(0, true), view.num_rows());
                const_gb = std::make_unique<cudf::groupby::groupby>(
                    cudf::table_view({const_key->view()}), cudf::null_policy::INCLUDE,
                    cudf::sorted::YES);
            }
            return *const_gb;
        };

        Columns quantile_cols(num_aggs);
        {
            QuantileRequests quantiles(num_aggs);
            Requests requests;
            for (int i = 0; i < num_aggs; ++i) {
                if (!is_quantile(i)) continue;
                if (quantile_has_na(i)) {
                    quantile_cols[i] = cudf::make_column_from_scalar(
                        cudf::numeric_scalar<double>(0.0, false), 1);
                } else {
                    add_quantile(i, quantiles, requests);
                }
            }
            if (!requests.empty()) {
                quantiles.finish_requests(requests);
                auto [result_keys, result_aggs] = whole_table_groupby().aggregate(requests);
                for (int i = 0; i < num_aggs; ++i) {
                    if (quantiles.has(i)) quantile_cols[i] = quantiles.take(result_aggs, i);
                }
            }
        }

        for (int i = 0; i < num_aggs; ++i) {
            cudf::column_view col = eff[i];
            if (quantile_cols[i]) {
                result_columns.push_back(std::move(quantile_cols[i]));
            } else if (types[i] == "n") {
                result_columns.push_back(column_from_host(
                    cudf::type_id::INT32, std::vector<int32_t>{view.num_rows()},
                    "gpu_summarise count memcpy"));
            } else if (types[i] == "n_distinct" &&
                       sorted_path::check_ascending(sorted_path::Route::NDistinct,
                                                    cudf::table_view({col}))) {
                // A sorted column's distinct count is its number of runs. Nulls sort last, so
                // they are one run, which na.rm = TRUE leaves out. (cudf::unique_count()
                // returns 0 for an all-null column whatever the policy.)
                sorted_path::hit(sorted_path::Site::NDistinct);
                const bool drop_na = static_cast<bool>(na_rm[i]);
                int32_t runs;
                if (col.null_count() == col.size()) {
                    runs = drop_na ? 0 : 1;
                } else {
                    runs = static_cast<int32_t>(cudf::unique_count(
                        col, drop_na ? cudf::null_policy::EXCLUDE : cudf::null_policy::INCLUDE,
                        cudf::nan_policy::NAN_IS_VALID));
                }
                result_columns.push_back(cudf::make_column_from_scalar(
                    cudf::numeric_scalar<int32_t>(runs, true), 1));
            } else {
                cudf::groupby::groupby& gb = whole_table_groupby();
                Requests requests;
                Columns indicators;
                const AggRequests at = add_agg(i, requests, indicators);
                auto [result_keys, result_aggs] = gb.aggregate(requests);
                const SumRescan fix = rescan_sum(i, result_aggs[at.own], gb, result_keys->view(), true);
                std::unique_ptr<cudf::column> hit_mask;
                result_columns.push_back(finish_agg(i, at, result_aggs, fix, hit_mask));
                if (hit_mask) identity_rows[i] = mask_rows(hit_mask->view());
            }
        }

        return finish(std::make_unique<cudf::table>(std::move(result_columns)));
    }

    std::vector<cudf::column_view> keys_views;
    for (int i = 0; i < num_groups; ++i) {
        keys_views.push_back(view.column(group_indices[i]));
    }
    cudf::table_view keys_table(keys_views);

    // Keys already ascending (NA last) are what the groupby would sort them into: tell it so,
    // and the result comes out in dplyr's group order, which is also first appearance, so no
    // reorder below runs. (Float keys and other types off the allowlist keep the hash route.)
    const bool sorted_route = sorted_path::check_ascending(sorted_path::Route::Summarise, keys_table);
    if (sorted_route) sorted_path::hit(sorted_path::Site::Summarise);
    const bool by_first_row = first_order && view.num_rows() > 0 && !sorted_route;
    const std::vector<cudf::order> ascending(num_groups, cudf::order::ASCENDING);
    const std::vector<cudf::null_order> nulls_last(num_groups, cudf::null_order::AFTER);

    std::unique_ptr<cudf::table> result;
    std::vector<int> mask_agg;  // the aggregations whose hit mask is a trailing column of `result`
    // The groupby and its requests live in this block, so that their scratch is freed before
    // the result is reordered.
    {
        auto gb_owner = sorted_route
            ? std::make_unique<cudf::groupby::groupby>(
                  keys_table, cudf::null_policy::INCLUDE, cudf::sorted::YES, ascending, nulls_last)
            : std::make_unique<cudf::groupby::groupby>(keys_table, cudf::null_policy::INCLUDE);
        cudf::groupby::groupby& gb = *gb_owner;

        Requests requests;
        Columns indicators;
        QuantileRequests quantiles(num_aggs);
        std::vector<AggRequests> at(num_aggs);
        for (int i = 0; i < num_aggs; ++i) {
            if (!is_quantile(i)) {
                at[i] = add_agg(i, requests, indicators);
                continue;
            }
            const bool has_na = quantile_has_na(i);
            add_quantile(i, quantiles, requests);
            if (has_na) at[i].any_null = add_any_null(i, requests, indicators);
        }

        // Each group's first row, for a `.by =` summary's order: the MIN of the row position.
        std::unique_ptr<cudf::column> row_position;
        int first_request_idx = -1;
        if (by_first_row) {
            row_position = cudf::sequence(view.num_rows(), cudf::numeric_scalar<int32_t>(0, true),
                                          cudf::numeric_scalar<int32_t>(1, true));
            first_request_idx = add_request(requests, row_position->view(),
                                            cudf::make_min_aggregation<cudf::groupby_aggregation>());
        }

        quantiles.finish_requests(requests);
        auto [result_keys, result_aggs] = gb.aggregate(requests);
        std::vector<SumRescan> sum_rescans(num_aggs);
        for (int i = 0; i < num_aggs; ++i) {
            if (at[i].own < 0) continue;
            sum_rescans[i] = rescan_sum(i, result_aggs[at[i].own], gb, result_keys->view(), sorted_route);
        }
        // The groupby keeps the keys' sort and the sorted values alive, and the type-7
        // arithmetic of a wide quantile() holds several columns of G * K values: free it, and
        // the n-row sequence, first. `requests` holds a view of the freed column: it must not
        // be read after this.
        gb_owner.reset();
        row_position.reset();

        result_columns = result_keys->release();
        Columns hit_masks(num_aggs);
        for (int i = 0; i < num_aggs; ++i) {
            std::unique_ptr<cudf::column> col;
            if (quantiles.has(i)) {
                col = quantiles.take(result_aggs, i);
                if (at[i].any_null >= 0) {
                    auto has_null = flag_is_set(result_aggs[at[i].any_null].results[0]->view());
                    col = null_where(std::move(col), has_null->view());
                }
            } else {
                col = finish_agg(i, at[i], result_aggs, sum_rescans[i], hit_masks[i]);
            }
            // dplyr evaluates a min()/max() once when there is no row, hence no group
            const cudf::type_id input = eff[i].type().id();
            if (view.num_rows() == 0 && identity[i] && minmax_counts_hits(types[i], input)) {
                if (minmax_has_identity(types[i], input)) {
                    col = as_type(std::move(col), cudf::data_type{cudf::type_id::FLOAT64});
                }
                identity_rows[i] = IntegerVector::create(NA_INTEGER);
            }
            result_columns.push_back(std::move(col));
        }
        // Trailing columns that the reorders below carry along: the hit masks, then the
        // first-row positions.
        for (int i = 0; i < num_aggs; ++i) {
            if (!hit_masks[i]) continue;
            mask_agg.push_back(i);
            result_columns.push_back(std::move(hit_masks[i]));
        }
        if (by_first_row) {
            result_columns.push_back(std::move(result_aggs[first_request_idx].results[0]));
        }

        result = std::make_unique<cudf::table>(std::move(result_columns));
    }

    // dplyr's group_by() order: keys ascending, NA last (bytewise string compare is the C
    // locale, factor codes give level order). The keys are distinct, so an unstable sort is
    // fine.
    if (!first_order && result->num_rows() > 1 && !sorted_route) {
        std::vector<cudf::size_type> key_cols(num_groups);
        std::iota(key_cols.begin(), key_cols.end(), 0);
        auto idx = cudf::sorted_order(result->view().select(key_cols), ascending, nulls_last);
        result = cudf::gather(result->view(), idx->view(),
                              cudf::out_of_bounds_policy::DONT_CHECK);
    }

    // A `.by =` summary: order of first appearance (the positions are distinct).
    if (by_first_row) {
        auto cols = result->release();
        std::unique_ptr<cudf::column> idx;
        if (cols[0]->size() > 1) {
            idx = cudf::sorted_order(cudf::table_view({cols.back()->view()}));
        }
        cols.pop_back();
        result = std::make_unique<cudf::table>(std::move(cols));
        if (idx) {
            result = cudf::gather(result->view(), idx->view(),
                                  cudf::out_of_bounds_policy::DONT_CHECK);
        }
    }

    // The hit masks are in the final row order now.
    if (!mask_agg.empty()) {
        auto cols = result->release();
        for (size_t j = mask_agg.size(); j-- > 0;) {
            identity_rows[mask_agg[j]] = mask_rows(cols.back()->view());
            cols.pop_back();
        }
        result = std::make_unique<cudf::table>(std::move(cols));
    }

    return finish(std::move(result));
}

// The key columns `indices` of `view`; `none` is the error when there is no index.
static cudf::table_view select_key_columns(cudf::table_view const& view, IntegerVector const& indices,
                                           const char* none) {
    if (indices.size() == 0) Rcpp::stop(none);
    std::vector<cudf::column_view> keys;
    keys.reserve(indices.size());
    for (int idx : indices) {
        if (idx < 0 || idx >= view.num_columns()) {
            Rcpp::stop("Group column index out of bounds: %d", idx);
        }
        keys.push_back(view.column(idx));
    }
    return cudf::table_view(keys);
}

// The groups of a grouped table: `keys`, one row per group in dplyr's order (keys ascending,
// NA last); `offsets`, the num_groups + 1 boundaries of the groups in `perm`; and `perm`, the
// 1-based row numbers in group order, a group's rows in their original order. So group i's
// `.rows` is perm[offsets[i] + 1 .. offsets[i + 1]].
//
// The order is what a sorted::NO groupby gives by itself: libcudf's sort helper is a stable
// sort of the keys, ascending with nulls after.
// [[Rcpp::export]]
List gpu_group_info(SEXP xptr, IntegerVector group_col_indices) {
    using namespace cuplyr;

    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    cudf::table_view view = get_table_view(ptr);
    cudf::table_view keys_table = select_key_columns(
        view, group_col_indices, "gpu_group_info() requires at least one group column index");
    cudf::size_type nrow = view.num_rows();

    // get_groups() returns the values table in group order: the row numbers' order is `perm`
    std::vector<int32_t> row_idx(static_cast<size_t>(nrow));
    std::iota(row_idx.begin(), row_idx.end(), 0);
    auto row_idx_col = column_from_host(cudf::type_id::INT32, row_idx, "gpu_group_info row-index upload");

    cudf::groupby::groupby gb(keys_table, cudf::null_policy::INCLUDE);
    auto groups = gb.get_groups(cudf::table_view({row_idx_col->view()}));
    auto distinct_keys = groups.offsets.size() > 1
        ? distinct_group_keys(groups, "gpu_group_info first-row-of-group upload")
        : cudf::empty_like(keys_table);

    IntegerVector perm(nrow);
    if (nrow > 0) {
        copy_to_host(perm.begin(), groups.values->view().column(0).data<int32_t>(),
                     static_cast<size_t>(nrow) * sizeof(int32_t), "gpu_group_info perm download");
        for (int& row : perm) ++row;
    }

    return List::create(
        Named("keys") = make_gpu_table_xptr(std::move(distinct_keys)),
        Named("offsets") = IntegerVector(groups.offsets.begin(), groups.offsets.end()),
        Named("perm") = perm
    );
}

// The number of groups gpu_group_info() would return, without its row-number upload and
// permutation download. (get_groups() still sorts the keys, gathers a sorted copy of them
// and copies the offsets to the host.)
// [[Rcpp::export]]
int gpu_group_count(SEXP xptr, IntegerVector group_col_indices) {
    using namespace cuplyr;

    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    cudf::table_view view = get_table_view(ptr);
    cudf::table_view keys_table = select_key_columns(
        view, group_col_indices, "gpu_group_count() requires at least one group column index");
    if (view.num_rows() == 0) return 0;

    cudf::groupby::groupby gb(keys_table, cudf::null_policy::INCLUDE);
    auto groups = gb.get_groups();
    return groups.offsets.empty() ? 0 : static_cast<int>(groups.offsets.size()) - 1;
}

// gpu_group_info()'s `keys` and nothing else.
// [[Rcpp::export]]
SEXP gpu_group_keys(SEXP xptr, IntegerVector group_col_indices) {
    using namespace cuplyr;

    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    cudf::table_view view = get_table_view(ptr);
    cudf::table_view keys_table = select_key_columns(
        view, group_col_indices, "gpu_group_keys() requires at least one group column index");
    if (view.num_rows() == 0) return make_gpu_table_xptr(cudf::empty_like(keys_table));

    cudf::groupby::groupby gb(keys_table, cudf::null_policy::INCLUDE);
    auto groups = gb.get_groups();
    if (groups.offsets.size() < 2) return make_gpu_table_xptr(cudf::empty_like(keys_table));
    return make_gpu_table_xptr(distinct_group_keys(groups, "gpu_group_keys first-row-of-group upload"));
}

// Per-column null counts: does a key column hold an NA? One mask count each, no groupby.
// [[Rcpp::export]]
IntegerVector gpu_null_counts(SEXP xptr, IntegerVector col_indices) {
    using namespace cuplyr;

    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    cudf::table_view view = get_table_view(ptr);

    IntegerVector out(col_indices.size());
    for (int i = 0; i < col_indices.size(); ++i) {
        if (col_indices[i] < 0 || col_indices[i] >= view.num_columns()) {
            Rcpp::stop("Column index out of bounds: %d", col_indices[i]);
        }
        out[i] = static_cast<int>(view.column(col_indices[i]).null_count());
    }
    return out;
}

// gpu_group_count() by a hash set instead of a sort: comparing the counts of a table and of
// a subset of its rows shows whether a group was lost.
// [[Rcpp::export]]
int gpu_distinct_key_count(SEXP xptr, IntegerVector group_col_indices) {
    using namespace cuplyr;

    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    cudf::table_view view = get_table_view(ptr);
    cudf::table_view keys_table = select_key_columns(
        view, group_col_indices, "gpu_distinct_key_count() requires at least one column index");
    if (view.num_rows() == 0) return 0;
    return static_cast<int>(cudf::distinct_count(keys_table, cudf::null_equality::EQUAL));
}

// Test hook: the number of groups whose double sum() or mean() was added again on the host
// since the session started (rescan_overflowed_sum()), as a double. A group that holds +-Inf
// or NaN is settled on the device and not counted.
// [[Rcpp::export]]
double gpu_sum_replay_groups() {
    return static_cast<double>(cuplyr::sum_replay_counter().load());
}
