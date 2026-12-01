#ifndef CUPLYR_OPS_COMMON_HPP
#define CUPLYR_OPS_COMMON_HPP

#include <variant>  // libcudf 26.10's cudf/ast/expressions.hpp (via cudf/transform.hpp) uses std::variant without including it
#include <Rcpp.h>
#include <cudf/binaryop.hpp>
#include <cudf/copying.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/unary.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/types.hpp>
#include "cuplyr_compat.hpp"

#include <cmath>
#include <memory>
#include <string>

namespace cuplyr {

inline cudf::binary_operator get_compare_op(const std::string& op) {
    if (op == "==") return cudf::binary_operator::EQUAL;
    if (op == "!=") return cudf::binary_operator::NOT_EQUAL;
    if (op == ">")  return cudf::binary_operator::GREATER;
    if (op == ">=") return cudf::binary_operator::GREATER_EQUAL;
    if (op == "<")  return cudf::binary_operator::LESS;
    if (op == "<=") return cudf::binary_operator::LESS_EQUAL;
    Rcpp::stop("Unknown comparison operator: %s", op.c_str());
}

// Shared by gpu_slice_head()/gpu_slice_tail()/gpu_slice_rank() (src/ops_slice.cpp):
// dplyr's slice_head()/slice_tail()/slice_min()/slice_max() all resolve their
// n=/prop= argument through the exact same rule (dplyr:::get_slice_size(),
// verified empirically against dplyr 1.2.1):
//   - type "n":    amount >= 0 -> clamp(0, floor(amount), nrow)
//                  amount <  0 -> clamp(0, ceiling(nrow + amount), nrow)
//   - type "prop": same, with `amount * nrow` substituted for `amount` in the
//                  floor/ceiling step (so a negative `prop` follows the same
//                  "ceiling(nrow + amount*nrow)" shape as a negative `n`).
// `nrow` can only be known once the input table actually exists (it may
// depend on upstream lazy ops), so this resolution happens here at lowering
// time rather than at R-side parse time -- see R/slice.R's module doc.
inline cudf::size_type compute_slice_size(double amount, bool is_prop, cudf::size_type nrow) {
    double raw = is_prop ? amount * static_cast<double>(nrow) : amount;
    double size = (amount >= 0)
        ? std::floor(raw)
        : std::ceil(static_cast<double>(nrow) + raw);

    if (size < 0) size = 0;
    if (size > static_cast<double>(nrow)) size = static_cast<double>(nrow);
    return static_cast<cudf::size_type>(size);
}

// F55: a floating column read with NaN as null (the evaluator's
// eval_ctx::nan_as_null() has a cheaper view route over the same mask; every
// other site uses this copy). If `col` is FLOAT64/
// FLOAT32 and holds a NaN (the mask from cuplyr::nan_null_mask(), built
// without copying the column, grew the null count), returns a copy that owns
// the NaN-nulled mask; otherwise nullptr (no copy is made), so the caller keeps
// `col` (and a non-nullable column stays non-nullable). The data is untouched:
// only the mask differs, so the NaN value survives wherever the original column
// is gathered or returned.
inline std::unique_ptr<cudf::column> nan_nulled_copy(cudf::column_view col) {
    if (col.type().id() != cudf::type_id::FLOAT64 &&
        col.type().id() != cudf::type_id::FLOAT32) {
        return nullptr;
    }
    if (col.size() == 0) return nullptr;
    auto mask = cuplyr::nan_null_mask(col);
    if (mask.second <= col.null_count()) return nullptr;
    auto copy = std::make_unique<cudf::column>(col);
    copy->set_null_mask(std::move(*mask.first), mask.second);
    return copy;
}

// Day bounds for a Date -> POSIXct cast (days since 1970-01-01).
// kVctrsMinDay..kVctrsMaxDay is 0000-01-01..9999-12-31, the range vctrs' cast
// keeps (bind_rows(), set ops, join keys, rows_*()); kMicrosMaxDays is what a
// GPU int64-microsecond timestamp holds (+-106751991 days), the bound of the
// base-R as.POSIXct() cast, whose value R's double never overflows.
constexpr int32_t kVctrsMinDay = -719528;
constexpr int32_t kVctrsMaxDay = 2932896;
constexpr int32_t kMicrosMaxDays = 106751991;

// A Date column (TIMESTAMP_DAYS) as TIMESTAMP_MICROSECONDS, with the days
// outside [lo, hi] made NA first (a plain cast wraps or keeps them). One
// minmax reduction decides; only a column with a day out of bounds pays for
// the nulling. `out_of_range`, when given, is set when it nulled something.
// as_posixct() passes [-kMicrosMaxDays, kMicrosMaxDays] and warns; the vctrs
// cast passes [kVctrsMinDay, kVctrsMaxDay] and is silent, as vctrs is.
// Only the microsecond target is bounded: gpu_cast_column() sends a Date to
// the other TIMESTAMP_* targets through a plain cudf::cast.
inline std::unique_ptr<cudf::column> days_to_micros(cudf::column_view x_col, int32_t lo, int32_t hi,
                                                    bool* out_of_range = nullptr) {
    const cudf::data_type micros{cudf::type_id::TIMESTAMP_MICROSECONDS};
    if (x_col.size() > x_col.null_count()) {
        auto days = cudf::bit_cast(x_col, cudf::data_type{cudf::type_id::INT32});
        auto mm = cudf::minmax(days);
        auto* mn = static_cast<cudf::numeric_scalar<int32_t>*>(mm.first.get());
        auto* mx = static_cast<cudf::numeric_scalar<int32_t>*>(mm.second.get());
        if (mn->is_valid() && mx->is_valid() && (mn->value() < lo || mx->value() > hi)) {
            if (out_of_range) *out_of_range = true;
            cudf::numeric_scalar<int32_t> lo_s(lo), hi_s(hi);
            auto ge = cudf::binary_operation(days, lo_s, cudf::binary_operator::GREATER_EQUAL,
                                             cudf::data_type{cudf::type_id::BOOL8});
            auto le = cudf::binary_operation(days, hi_s, cudf::binary_operator::LESS_EQUAL,
                                             cudf::data_type{cudf::type_id::BOOL8});
            auto ok = cudf::binary_operation(ge->view(), le->view(), cudf::binary_operator::LOGICAL_AND,
                                             cudf::data_type{cudf::type_id::BOOL8});
            cudf::timestamp_scalar<cudf::timestamp_D> none(cudf::timestamp_D{}, false);
            auto kept = cudf::copy_if_else(x_col, none, ok->view());
            return cudf::cast(kept->view(), micros);
        }
    }
    return cudf::cast(x_col, micros);
}

} // namespace cuplyr

#endif // CUPLYR_OPS_COMMON_HPP
