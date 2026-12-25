// Gathering a small per-level lookup column with a factor column's codes
// (1-based, null for NA) as the index, always bounds-checked. Used by
// ops_bind.cpp and by the `factor_labels` expression handler (expr_eval.hpp).
#ifndef CUPLYR_FACTOR_GATHER_HPP
#define CUPLYR_FACTOR_GATHER_HPP

#include "r_to_column.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>

#include <Rcpp.h>

#include <memory>
#include <vector>

namespace cuplyr {

// Turn a column of 1-based (possibly null) factor codes into a bounds-safe,
// non-nullable, 0-based gather map for a lookup of `n_rows` rows: shift by one,
// clamp every value outside [0, n_rows - 1] (and every null) to n_rows, which
// cudf::gather(..., NULLIFY) turns into a null row. Unchecked, a code could read
// past the lookup (a negative index wraps to i + n): always gather with NULLIFY.
inline std::unique_ptr<cudf::column> codes_to_safe_gather_map(cudf::column_view const& codes_col,
                                                              cudf::size_type n_rows) {
    cudf::numeric_scalar<int32_t> one(1, true);
    auto shifted = cudf::binary_operation(
        codes_col, one, cudf::binary_operator::SUB,
        cudf::data_type{cudf::type_id::INT32});
    cudf::numeric_scalar<int32_t> lo(0, true);
    cudf::numeric_scalar<int32_t> hi(n_rows - 1, true);
    cudf::numeric_scalar<int32_t> oob(n_rows, true);
    auto clamped = cudf::clamp(shifted->view(), lo, oob, hi, oob);
    return clamped->has_nulls() ? cudf::replace_nulls(clamped->view(), oob)
                                : std::move(clamped);
}

// lookup[code - 1] for every code; a null or out-of-range code gives null.
inline std::unique_ptr<cudf::column> gather_by_code(cudf::column_view const& codes_col,
                                                    cudf::column_view const& lookup) {
    auto map = codes_to_safe_gather_map(codes_col, lookup.size());
    auto gathered = cudf::gather(cudf::table_view({lookup}), map->view(),
                                 cudf::out_of_bounds_policy::NULLIFY);
    return std::move(gathered->release().front());
}

// Decode a column of 1-based factor codes to the label strings in `levels`. A
// zero-level factor has only NA codes, so there is nothing to gather from.
inline std::unique_ptr<cudf::column> decode_codes_to_labels(cudf::column_view const& codes_col,
                                                            Rcpp::CharacterVector levels) {
    if (levels.size() == 0) {
        cudf::string_scalar null_str("", false);
        return cudf::make_column_from_scalar(null_str, codes_col.size());
    }

    auto levels_col = character_to_gpu(levels);
    return gather_by_code(codes_col, levels_col->view());
}

} // namespace cuplyr

#endif // CUPLYR_FACTOR_GATHER_HPP
