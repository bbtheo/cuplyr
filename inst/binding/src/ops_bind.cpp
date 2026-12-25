// bind_rows() / bind_cols() and the column casts their schema alignment needs.
#include "gpu_table.hpp"
#include "r_to_column.hpp"
#include "factor_gather.hpp"
#include "ops_common.hpp"
#include "type_names.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/unary.hpp>

#include <string>
#include <vector>

#include <Rcpp.h>

using namespace Rcpp;

// [[Rcpp::export]]
SEXP gpu_bind_cols_impl(List table_ptrs) {
    using namespace cuplyr;

    if (table_ptrs.size() == 0) {
        Rcpp::stop("No tables provided to bind_cols");
    }

    Rcpp::XPtr<GpuTablePtr> first_ptr(table_ptrs[0]);
    cudf::size_type expected_rows = get_table_view(first_ptr).num_rows();

    // The columns are shared: bind_cols allocates nothing.
    std::vector<SharedColumn> all_columns;

    for (int t = 0; t < table_ptrs.size(); ++t) {
        Rcpp::XPtr<GpuTablePtr> ptr(table_ptrs[t]);
        const GpuTable& table = get_gpu_table(ptr);
        cudf::size_type rows = table.view().num_rows();
        if (rows != expected_rows) {
            Rcpp::stop("All tables must have same number of rows. "
                       "Table 1 has %d rows, table %d has %d rows.",
                       expected_rows, t + 1, rows);
        }
        all_columns.insert(all_columns.end(), table.columns.begin(), table.columns.end());
    }

    return make_gpu_table_xptr(std::move(all_columns));
}

// Every table must have the same columns, order and types: R aligns them first.
// [[Rcpp::export]]
SEXP gpu_bind_rows_aligned(List table_ptrs) {
    using namespace cuplyr;

    if (table_ptrs.size() == 0) {
        Rcpp::stop("No tables provided to bind_rows");
    }

    if (table_ptrs.size() == 1) {
        Rcpp::XPtr<GpuTablePtr> ptr(table_ptrs[0]);
        return share_table(ptr);
    }

    std::vector<cudf::table_view> views;
    views.reserve(table_ptrs.size());

    for (int i = 0; i < table_ptrs.size(); ++i) {
        Rcpp::XPtr<GpuTablePtr> ptr(table_ptrs[i]);
        views.push_back(get_table_view(ptr));
    }

    cudf::size_type ncol = views[0].num_columns();
    for (size_t i = 1; i < views.size(); ++i) {
        if (views[i].num_columns() != ncol) {
            Rcpp::stop("Schema mismatch: table 1 has %d columns, table %d has %d columns. "
                       "Schema alignment should be done in R layer.",
                       ncol, static_cast<int>(i) + 1, views[i].num_columns());
        }
        for (cudf::size_type c = 0; c < ncol; ++c) {
            if (views[i].column(c).type().id() != views[0].column(c).type().id()) {
                Rcpp::stop("Type mismatch at column %d: table 1 has type %d, table %d has type %d. "
                           "Type coercion should be done in R layer.",
                           c, static_cast<int>(views[0].column(c).type().id()),
                           static_cast<int>(i) + 1, static_cast<int>(views[i].column(c).type().id()));
            }
        }
    }

    return make_gpu_table_xptr(cudf::concatenate(views));
}

// A one-column table of `nrows` nulls. A decimal gets scale 0 (only the R class
// matters); a DICTIONARY32 column is only made empty (gpu_proto() of one).
// [[Rcpp::export]]
SEXP gpu_make_null_column(int nrows, std::string type_str) {
    using namespace cuplyr;

    if (nrows < 0) {
        Rcpp::stop("nrows must be non-negative");
    }

    const cudf::size_type n = nrows;
    const cudf::type_id id = type_from_name(type_str);
    if (id == cudf::type_id::EMPTY || id == cudf::type_id::LIST || id == cudf::type_id::STRUCT ||
        (id == cudf::type_id::DICTIONARY32 && n > 0)) {
        Rcpp::stop("Unsupported type for null column: %s", type_str.c_str());
    }

    const cudf::data_type dtype{id};
    if (n == 0) {
        return make_gpu_column_xptr(cudf::make_empty_column(dtype));
    }
    if (id != cudf::type_id::STRING) {
        return make_gpu_column_xptr(
            cudf::make_fixed_width_column(dtype, n, cudf::mask_state::ALL_NULL));
    }

    // Strings: n + 1 zero offsets, no characters, every row null
    auto stream = cudf::get_default_stream();
    auto mr = rmm::mr::get_current_device_resource_ref();
    std::vector<int32_t> offsets(n + 1, 0);
    auto offsets_col = std::make_unique<cudf::column>(
        cudf::data_type{cudf::type_id::INT32}, n + 1,
        rmm::device_buffer(offsets.data(), offsets.size() * sizeof(int32_t), stream, mr),
        rmm::device_buffer{}, 0);
    return make_gpu_column_xptr(cudf::make_strings_column(
        n, std::move(offsets_col), rmm::device_buffer(0, stream, mr), n,
        cudf::create_null_mask(n, cudf::mask_state::ALL_NULL, stream, mr)));
}

// Cast a column to a signed integer, floating, BOOL8 or timestamp type.
// [[Rcpp::export]]
SEXP gpu_cast_column(SEXP xptr, int col_idx, std::string target_type) {
    using namespace cuplyr;

    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    cudf::column_view source_col = get_shared_column(ptr, col_idx).view();

    const cudf::data_type target_dtype{type_from_name(target_type)};
    switch (target_dtype.id()) {
        case cudf::type_id::FLOAT64:
        case cudf::type_id::FLOAT32:
        case cudf::type_id::INT64:
        case cudf::type_id::INT32:
        case cudf::type_id::INT16:
        case cudf::type_id::INT8:
        case cudf::type_id::BOOL8:
        case cudf::type_id::TIMESTAMP_DAYS:
        case cudf::type_id::TIMESTAMP_SECONDS:
        case cudf::type_id::TIMESTAMP_MILLISECONDS:
        case cudf::type_id::TIMESTAMP_MICROSECONDS:
        case cudf::type_id::TIMESTAMP_NANOSECONDS:
            break;
        default:
            Rcpp::stop("Unsupported target type for casting: %s", target_type.c_str());
    }

    if (source_col.type().id() == target_dtype.id()) {
        return share_table(ptr);
    }

    // Callers are vctrs casts (bind_rows(), set ops, join keys, rows_*(),
    // summarise()'s numeric ladder), so a Date -> POSIXct cast silently nulls
    // the days vctrs gives NA. Only the microsecond target is bounded: no user
    // path sends a Date to another TIMESTAMP_* type.
    auto casted = (source_col.type().id() == cudf::type_id::TIMESTAMP_DAYS &&
                   target_dtype.id() == cudf::type_id::TIMESTAMP_MICROSECONDS)
                      ? days_to_micros(source_col, kVctrsMinDay, kVctrsMaxDay)
                      : cudf::cast(source_col, target_dtype);
    return replace_column(ptr, col_idx, std::move(casted));
}

// A factor column holds R's own 1-based INT32 codes on the GPU, NA as null
// (never a sentinel code). Both routines below gather a per-level lookup with
// the codes as the index.

// Remap a factor column's codes onto a different level order. `map[i]` is the
// new 1-based code of old level i + 1, as match(current_levels, target_levels)
// gives it. NA codes, codes outside [1, length(map)] and NA map entries all
// give null; an empty map (a zero-level factor) gives an all-null column.
// [[Rcpp::export]]
SEXP gpu_remap_codes(SEXP xptr, int col_idx, IntegerVector map) {
    using namespace cuplyr;

    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    cudf::column_view codes_col = get_shared_column(ptr, col_idx).view();
    if (codes_col.type().id() != cudf::type_id::INT32) {
        Rcpp::stop("gpu_remap_codes(): column %d is not an INT32 (factor code) "
                   "column", col_idx);
    }

    std::unique_ptr<cudf::column> new_codes;
    if (map.size() == 0) {
        cudf::numeric_scalar<int32_t> null_code(0, false);
        new_codes = cudf::make_column_from_scalar(null_code, codes_col.size());
    } else {
        auto map_col = integer_to_gpu(map);
        new_codes = gather_by_code(codes_col, map_col->view());
    }
    return replace_column(ptr, col_idx, std::move(new_codes));
}

// Decode a factor column to its label strings (dplyr's factor + character ->
// character contract). `levels` is the column's own level vector.
// [[Rcpp::export]]
SEXP gpu_decode_factor(SEXP xptr, int col_idx, CharacterVector levels) {
    using namespace cuplyr;

    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    cudf::column_view codes_col = get_shared_column(ptr, col_idx).view();
    if (codes_col.type().id() != cudf::type_id::INT32) {
        Rcpp::stop("gpu_decode_factor(): column %d is not an INT32 (factor code) "
                   "column", col_idx);
    }
    return replace_column(ptr, col_idx, decode_codes_to_labels(codes_col, levels));
}

// Test hook: the exact libcudf type of a column. gpu_col_types() gives one label
// to every decimal, timestamp and duration type.
// [[Rcpp::export]]
std::string gpu_column_type(SEXP xptr, int col_idx) {
    Rcpp::XPtr<cuplyr::GpuTablePtr> ptr(xptr);
    return cuplyr::type_name(cuplyr::get_shared_column(ptr, col_idx).view().type().id());
}
