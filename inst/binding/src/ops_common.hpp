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
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/span.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include "cuda_utils.hpp"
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

// The row count n= / prop= of slice_head()/slice_tail()/slice_min()/slice_max()
// asks for, by dplyr's rule (dplyr:::get_slice_size()):
//   amount >= 0 -> clamp(0, floor(amount), nrow)
//   amount <  0 -> clamp(0, ceiling(nrow + amount), nrow)
// with `amount * nrow` in place of `amount` for prop=. Resolved here because
// a lazy table's `nrow` is only known once its upstream ops have run.
inline cudf::size_type compute_slice_size(double amount, bool is_prop, cudf::size_type nrow) {
    double raw = is_prop ? amount * static_cast<double>(nrow) : amount;
    double size = (amount >= 0)
        ? std::floor(raw)
        : std::ceil(static_cast<double>(nrow) + raw);

    if (size < 0) size = 0;
    if (size > static_cast<double>(nrow)) size = static_cast<double>(nrow);
    return static_cast<cudf::size_type>(size);
}

// A floating column read with NaN as null: a copy of `col` whose mask also
// nulls its NaNs, or nullptr (no copy is made) when `col` is not floating or
// holds none, so the caller keeps `col` and a non-nullable column stays so. The
// data is untouched. The expression evaluator has a cheaper view route over the
// same mask (eval_ctx::nan_as_null()).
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

// Row indices on the device (a join map, a gather map) as a column view, no copy.
inline cudf::column_view map_as_column_view(const rmm::device_uvector<cudf::size_type>& map) {
    return cudf::column_view(cudf::device_span<cudf::size_type const>(map.data(), map.size()));
}

// The rows of `view` at the `n` row indices in host memory at `idx`; `what`
// names the upload in a CUDA error.
inline std::unique_ptr<cudf::table> gather_host_rows(const cudf::table_view& view,
                                                     const cudf::size_type* idx, size_t n,
                                                     cudf::out_of_bounds_policy policy,
                                                     const char* what) {
    auto stream = cudf::get_default_stream();
    rmm::device_uvector<cudf::size_type> map(n, stream);
    check_cuda(cudaMemcpy(map.data(), idx, n * sizeof(cudf::size_type), cudaMemcpyHostToDevice), what);
    return cudf::gather(view, map_as_column_view(map), policy, stream,
                        rmm::mr::get_current_device_resource_ref());
}

// Day bounds for a Date -> POSIXct cast (days since 1970-01-01).
// kVctrsMinDay..kVctrsMaxDay is 0000-01-01..9999-12-31, the range vctrs' cast
// keeps (bind_rows(), set ops, join keys, rows_*()); kMicrosMaxDays is what an
// int64-microsecond timestamp holds, the bound of the base-R as.POSIXct() cast.
constexpr int32_t kVctrsMinDay = -719528;
constexpr int32_t kVctrsMaxDay = 2932896;
constexpr int32_t kMicrosMaxDays = 106751991;

// A Date column (TIMESTAMP_DAYS) as TIMESTAMP_MICROSECONDS, with the days
// outside [lo, hi] made NA first (a plain cast wraps or keeps them). One
// minmax reduction decides; only a column with a day out of bounds pays for
// the nulling. `out_of_range`, when given, is set when it nulled something.
// as_posixct() passes +-kMicrosMaxDays and warns; the vctrs cast passes
// [kVctrsMinDay, kVctrsMaxDay] and is silent, as vctrs is.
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
