// src/factor_gather.hpp
//
// Shared helpers for gathering a small per-level lookup table with a factor
// column's codes (1-based, nulls for NA) as the index, always bounds-checked.
// Used by gpu_remap_codes()/gpu_decode_factor() (ops_bind.cpp) and by the
// `factor_labels` expression handler (expr_eval.hpp, F50).
#ifndef CUPLYR_FACTOR_GATHER_HPP
#define CUPLYR_FACTOR_GATHER_HPP

#include "r_to_column.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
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
// cudf::gather(..., NULLIFY) turns into a null row. No code can read past the
// lookup column (a negative index would otherwise wrap to i + n). There is
// deliberately no unchecked variant: always gather with NULLIFY.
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

// Decode a column of 1-based factor codes to the label strings in `levels`
// (`levels[code - 1]`); null codes stay null. A zero-level factor has only NA
// codes, so there is nothing to gather from. Bounds-safe through
// codes_to_safe_gather_map().
inline std::unique_ptr<cudf::column> decode_codes_to_labels(cudf::column_view const& codes_col,
                                                            Rcpp::CharacterVector levels) {
    if (levels.size() == 0) {
        cudf::string_scalar null_str("", false);
        return cudf::make_column_from_scalar(null_str, codes_col.size());
    }

    auto levels_col = character_to_gpu(levels);
    auto const n_levels = static_cast<int32_t>(levels.size());

    auto map = codes_to_safe_gather_map(codes_col, n_levels);

    std::vector<cudf::column_view> lookup_cols{levels_col->view()};
    cudf::table_view lookup_table(lookup_cols);

    auto gathered = cudf::gather(lookup_table, map->view(),
                                 cudf::out_of_bounds_policy::NULLIFY);
    auto gathered_cols = gathered->release();
    return std::move(gathered_cols[0]);
}

} // namespace cuplyr

#endif // CUPLYR_FACTOR_GATHER_HPP
