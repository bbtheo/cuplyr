// int_sum.hpp: dplyr's sum() of an integer or logical column is an R integer. libcudf sums
// INT32/BOOL8 in INT64; this narrows the result column afterwards.
#ifndef CUPLYR_INT_SUM_HPP
#define CUPLYR_INT_SUM_HPP

#include <cudf/column/column.hpp>
#include <cudf/types.hpp>
#include <cudf/unary.hpp>

#include "column_utils.hpp"

#include <memory>
#include <string>

namespace cuplyr {

inline bool is_int_sum(const std::string& agg_type, cudf::type_id input_id) {
    return agg_type == "sum" &&
           (input_id == cudf::type_id::INT32 || input_id == cudf::type_id::BOOL8);
}

// INT32 when every value is one of R's integers. Otherwise base R's sum() returns a double,
// and one overflowing group makes the whole column double: the column becomes FLOAT64 and
// the function returns true, so that the R side can reconcile (eager) or raise (lazy).
// Cost: one minmax reduction (two scalars to the host) plus one cast.
inline bool narrow_int_sum(std::unique_ptr<cudf::column>& col) {
    col = as_type(std::move(col), cudf::data_type{cudf::type_id::INT64});
    const bool overflow = leaves_r_int_range(col->view());
    col = cudf::cast(col->view(), cudf::data_type{
        overflow ? cudf::type_id::FLOAT64 : cudf::type_id::INT32});
    return overflow;
}

} // namespace cuplyr

#endif // CUPLYR_INT_SUM_HPP
