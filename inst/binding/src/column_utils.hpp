// column_utils.hpp: small questions about a column answered on the host, and the copies
// between a column and host memory.
#ifndef CUPLYR_COLUMN_UTILS_HPP
#define CUPLYR_COLUMN_UTILS_HPP

#include <cudf/aggregation.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/types.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/default_stream.hpp>

#include "cuda_utils.hpp"
#include "cuplyr_compat.hpp"

#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

namespace cuplyr {

// `col` itself when it has type `type`, else a cast of it.
inline std::unique_ptr<cudf::column> as_type(std::unique_ptr<cudf::column> col, cudf::data_type type) {
    if (col->type().id() == type.id()) return col;
    return cudf::cast(col->view(), type);
}

// Is some valid row of the BOOL8 column `col` TRUE?
inline bool any_true(cudf::column_view const& col) {
    auto any = cudf::reduce(col, *cudf::make_any_aggregation<cudf::reduce_aggregation>(),
                            cudf::data_type{cudf::type_id::BOOL8});
    auto* flag = static_cast<cudf::numeric_scalar<bool>*>(any.get());
    return flag->is_valid() && flag->value();
}

// TRUE when every valid value of the FLOAT64 column `col` (at least one) is finite: a NaN
// or an infinity makes the sum non-finite in any order. (Finite values whose sum overflows
// give FALSE as well.)
inline bool column_sum_is_finite(cudf::column_view const& col) {
    auto total = cudf::reduce(col, *cudf::make_sum_aggregation<cudf::reduce_aggregation>(),
                              cudf::data_type{cudf::type_id::FLOAT64});
    auto* sum = static_cast<cudf::numeric_scalar<double>*>(total.get());
    return sum->is_valid() && std::isfinite(sum->value());
}

constexpr int64_t kRIntMax = 2147483647;  // .Machine$integer.max; -2^31 is NA_integer_

// Does an INT64 column hold a value outside R's integers, +-kRIntMax? One minmax reduction.
inline bool leaves_r_int_range(cudf::column_view const& col) {
    if (col.size() == 0) return false;
    auto [lo, hi] = cudf::minmax(col);
    auto* lo_s = static_cast<cudf::numeric_scalar<int64_t>*>(lo.get());
    auto* hi_s = static_cast<cudf::numeric_scalar<int64_t>*>(hi.get());
    // (an all-null column has no valid extremes)
    return lo_s->is_valid() && hi_s->is_valid() &&
           (lo_s->value() < -kRIntMax || hi_s->value() > kRIntMax);
}

// Device to host, synchronous. `what` names the copy in the error of a failed one.
inline void copy_to_host(void* dst, const void* src, size_t bytes, const char* what) {
    if (bytes == 0) return;
    const cudaStream_t stream = raw_stream(cudf::get_default_stream());
    check_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream), what);
    check_cuda(cudaStreamSynchronize(stream), what);
}

// A column of the numeric type `id`, without nulls, holding `values`.
template <typename T>
inline std::unique_ptr<cudf::column> column_from_host(cudf::type_id id, std::vector<T> const& values,
                                                      const char* what) {
    auto col = cudf::make_numeric_column(cudf::data_type{id},
                                         static_cast<cudf::size_type>(values.size()),
                                         cudf::mask_state::UNALLOCATED);
    if (!values.empty()) {
        check_cuda(cudaMemcpy(col->mutable_view().head(), values.data(), values.size() * sizeof(T),
                              cudaMemcpyHostToDevice),
                   what);
    }
    return col;
}

} // namespace cuplyr

#endif // CUPLYR_COLUMN_UTILS_HPP
