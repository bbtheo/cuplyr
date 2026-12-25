// ts_agg.hpp: mean() / median() of a Date or POSIXct column. libcudf has neither over a
// timestamp, so the aggregate runs on the integer representation (days / microseconds) as
// FLOAT64 and its result is converted back:
//   - POSIXct: rounded to whole microseconds, half away from zero, like llround() in the
//     upload (transfer_io.cpp).
//   - Date: floored, like the Date upload; `fractional` says whether any value had a
//     fraction, for R's warning (cuplyr_warning_fractional_date).
//   - NaN (mean of an all-NA group with na.rm = TRUE, or of no rows): null, since a
//     timestamp can't hold NaN and R prints it as NA.
#ifndef CUPLYR_TS_AGG_HPP
#define CUPLYR_TS_AGG_HPP

#include "ast_builder.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>

#include "column_utils.hpp"
#include "cuplyr_compat.hpp"

#include <memory>
#include <string>

namespace cuplyr {

// The timestamp type a mean/median of `in` converts back to; EMPTY for any other
// aggregate or type.
inline cudf::type_id ts_agg_target(const std::string& fn, cudf::type_id in) {
    if (fn != "mean" && fn != "median") return cudf::type_id::EMPTY;
    if (in == cudf::type_id::TIMESTAMP_DAYS || in == cudf::type_id::TIMESTAMP_MICROSECONDS) return in;
    return cudf::type_id::EMPTY;
}

// The timestamp column as FLOAT64 days / microseconds (nulls kept).
inline std::unique_ptr<cudf::column> ts_to_float64(const cudf::column_view& col) {
    bool days = col.type().id() == cudf::type_id::TIMESTAMP_DAYS;
    auto ints = cudf::bit_cast(col, cudf::data_type{days ? cudf::type_id::INT32 : cudf::type_id::INT64});
    return cudf::cast(ints, cudf::data_type{cudf::type_id::FLOAT64});
}

// A FLOAT64 aggregate back to `target` (TIMESTAMP_DAYS / TIMESTAMP_MICROSECONDS).
inline std::unique_ptr<cudf::column> float64_to_ts(std::unique_ptr<cudf::column> f,
                                                   cudf::type_id target, bool& fractional) {
    fractional = false;
    if (f->size() == 0) {
        return cudf::make_empty_column(cudf::data_type{target});
    }
    auto mask = cuplyr::nan_null_mask(f->view());
    f->set_null_mask(std::move(*mask.first), mask.second);

    std::unique_ptr<cudf::column> whole;
    cudf::data_type int_type{target == cudf::type_id::TIMESTAMP_DAYS ? cudf::type_id::INT32
                                                                      : cudf::type_id::INT64};
    if (target == cudf::type_id::TIMESTAMP_DAYS) {
        whole = cudf::unary_operation(f->view(), cudf::unary_operator::FLOOR);
        auto differs = cudf::binary_operation(f->view(), whole->view(),
                                              cudf::binary_operator::NOT_EQUAL,
                                              cudf::data_type{cudf::type_id::BOOL8});
        fractional = any_true(differs->view());
    } else {
        // Half away from zero, like llround(), in one AST kernel: t = trunc(f) (the cast to
        // INT64 truncates) and whole = t + (d >= 0.5) - (d <= -0.5), where d = f - t is
        // exact. Past 2^52 microseconds (2112) every double is an integer and d is 0;
        // floor(|f| + 0.5) would tie to even there.
        AstBuilder b;
        using Op = AstBuilder::Op;
        auto const& x = b.col(0);
        auto const& t = b.to_f64(b.op(Op::CAST_TO_INT64, x));
        auto const& d = b.op(Op::SUB, x, t);
        auto const& up = b.to_f64(b.op(Op::GREATER_EQUAL, d, b.lit(0.5)));
        auto const& down = b.to_f64(b.op(Op::LESS_EQUAL, d, b.lit(-0.5)));
        auto const& rounded = b.op(Op::SUB, b.op(Op::ADD, t, up), down);
        whole = cudf::compute_column(cudf::table_view({f->view()}), rounded);
    }
    auto ints = cudf::cast(whole->view(), int_type);
    return std::make_unique<cudf::column>(cudf::bit_cast(ints->view(), cudf::data_type{target}));
}

}  // namespace cuplyr

#endif  // CUPLYR_TS_AGG_HPP
