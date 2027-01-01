// Parquet read/write on the GPU. R/io.R owns the semantics (the type map, the
// scan record, every error and warning); this file is the libcudf glue.
//
// C++ never raises a condition R classifies: what R must report (a value that
// could not be converted, a rounding) is flagged in attributes on the returned
// pointer. libcudf's own exceptions pass through as C++ errors and R maps them.

#include "cuplyr_compat.hpp"
#include "arrow_schema.hpp"
#include <variant>  // libcudf 26.10's cudf/ast/expressions.hpp uses std::variant without including it
#include "gpu_table.hpp"
#include "io_common.hpp"
#include "ops_common.hpp"
#include "parquet_footer.hpp"
#include "parquet_host_pages.hpp"
#include "parquet_rows.hpp"
#include "r_strings.hpp"
#include "r_to_column.hpp"
#include "r_unwind.hpp"
#include "type_names.hpp"

#include <cudf/ast/expressions.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_metadata.hpp>
#include <cudf/io/types.hpp>
#include <cudf/join/join.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/reduction.hpp>
#include <cudf/aggregation.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/transform.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/wrappers/timestamps.hpp>
#include <cudf/unary.hpp>

#include <Rcpp.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace Rcpp;
using cuplyr::base64_decode;
using cuplyr::Fb;
using cuplyr::has_nul;
using cuplyr::kvikio_defaults;
using cuplyr::map_as_column_view;
using cuplyr::type_name;
using cuplyr::utf8_strsxp;
using cuplyr::utf8_vector;

namespace {

std::string path_at(const CharacterVector& paths, R_xlen_t i) {
    return cuplyr::r_string_utf8(STRING_ELT(paths, i));
}

// The column's bits under another fixed-width type of the same size.
cudf::column_view reinterpret_as(const cudf::column_view& col, cudf::type_id id) {
    return cudf::column_view(cudf::data_type{id}, col.size(), col.head(), col.null_mask(),
                             col.null_count(), col.offset());
}

// A fixed-width column of `id` that takes over the buffers of `src`.
std::unique_ptr<cudf::column> retype(std::unique_ptr<cudf::column> src, cudf::type_id id) {
    const cudf::size_type n = src->size();
    const cudf::size_type nulls = src->null_count();
    auto contents = src->release();
    return std::make_unique<cudf::column>(
        cudf::data_type{id}, n, std::move(*contents.data),
        contents.null_mask ? std::move(*contents.null_mask) : rmm::device_buffer{}, nulls);
}

// Epoch nanoseconds to epoch microseconds, rounded half up (toward +inf); the
// remainder tells whether anything was lost. `lossy` is set when a value is not
// a whole microsecond. All in exact INT64 arithmetic: PYMOD is the floor
// remainder, so (v - m) is a multiple of 1000.
std::unique_ptr<cudf::column> ns_to_us(const cudf::column_view& col, bool& lossy) {
    const cudf::data_type i64{cudf::type_id::INT64};
    cudf::column_view v = reinterpret_as(col, cudf::type_id::INT64);
    cudf::numeric_scalar<int64_t> thousand(1000), half(500), zero(0);
    auto m = cudf::binary_operation(v, thousand, cudf::binary_operator::PYMOD, i64);
    auto ne = cudf::binary_operation(m->view(), zero, cudf::binary_operator::NOT_EQUAL,
                                     cudf::data_type{cudf::type_id::BOOL8});
    auto any = cudf::reduce(ne->view(),
                            *cudf::make_any_aggregation<cudf::reduce_aggregation>(),
                            cudf::data_type{cudf::type_id::BOOL8});
    if (any->is_valid() && static_cast<cudf::numeric_scalar<bool>*>(any.get())->value()) {
        lossy = true;
    }
    auto floor_part = cudf::binary_operation(v, m->view(), cudf::binary_operator::SUB, i64);
    auto q = cudf::binary_operation(floor_part->view(), thousand, cudf::binary_operator::DIV, i64);
    auto up = cudf::binary_operation(m->view(), half, cudf::binary_operator::GREATER_EQUAL,
                                     cudf::data_type{cudf::type_id::BOOL8});
    auto up64 = cudf::cast(up->view(), i64);
    auto r = cudf::binary_operation(q->view(), up64->view(), cudf::binary_operator::ADD, i64);
    return retype(std::move(r), cudf::type_id::TIMESTAMP_MICROSECONDS);
}

// A STRING column as 1-based INT32 codes into `levels` (null where the string
// is null). `bad` is set when a non-null string is not a level.
std::unique_ptr<cudf::column> strings_to_codes(const cudf::column_view& col, SEXP levels, bool& bad) {
    const cudf::size_type n = col.size();
    const cudf::data_type i32{cudf::type_id::INT32};
    if (n == 0) return cudf::make_empty_column(i32);
    auto codes = cudf::make_numeric_column(i32, n, cudf::mask_state::ALL_NULL);
    if (Rf_xlength(levels) > 0 && col.null_count() < n) {
        auto lv = cuplyr::character_to_gpu(levels);
        auto [left, right] = cudf::inner_join(cudf::table_view({col}), cudf::table_view({lv->view()}),
                                              cudf::null_equality::UNEQUAL);
        cudf::numeric_scalar<int32_t> one(1);
        auto src = cudf::binary_operation(map_as_column_view(*right), one, cudf::binary_operator::ADD, i32);
        auto scattered = cudf::scatter(cudf::table_view({src->view()}), map_as_column_view(*left),
                                       cudf::table_view({codes->view()}));
        codes = std::move(scattered->release()[0]);
    }
    if (codes->null_count() > col.null_count()) bad = true;
    return codes;
}

// The same for a dictionary column of strings: the keys are looked up among the levels, and each
// row takes the code of its key. A key that is no level counts only when a row has it.
std::unique_ptr<cudf::column> dictionary_to_codes(const cudf::column_view& col, SEXP levels, bool& bad) {
    const cudf::size_type n = col.size();
    const cudf::data_type i32{cudf::type_id::INT32};
    if (n == 0) return cudf::make_empty_column(i32);
    const cudf::dictionary_column_view dict(col);
    // (with the offset and the nulls of `col`)
    const cudf::column_view rows = dict.get_indices_annotated();
    if (rows.type().id() != cudf::type_id::INT32) Rcpp::stop("a dictionary from libcudf has no INT32 indices");
    if (dict.keys_size() == 0 || col.null_count() == n) {
        if (col.null_count() < n) bad = true;
        return cudf::make_numeric_column(i32, n, cudf::mask_state::ALL_NULL);
    }
    bool unused = false;
    const auto by_key = strings_to_codes(dict.keys(), levels, unused);
    // gather() takes no map with nulls, and the index under a null can be anything. As UINT32 a
    // negative index is past the keys too (as INT32 it would count from their end), and gives null.
    const cudf::column_view map(cudf::data_type{cudf::type_id::UINT32}, n, rows.head(), nullptr, 0, rows.offset());
    auto codes = std::move(cudf::gather(cudf::table_view({by_key->view()}), map,
                                        cudf::out_of_bounds_policy::NULLIFY)->release()[0]);
    if (col.null_count() > 0) {
        auto [mask, nulls] = cudf::bitmask_and(cudf::table_view({rows, codes->view()}));
        codes->set_null_mask(std::move(mask), nulls);
    }
    if (codes->null_count() > col.null_count()) bad = true;
    return codes;
}

// R's NA_integer_ and bit64's NA are INT_MIN / INT64_MIN, so R can't hold that
// value and the upload turns it into null (elsewhere it means overflow). A file
// can hold it (arrow writes it as a plain value), so it becomes null here, after
// one min() per column: collect() would show NA for it anyway, and a filter or a
// sum must agree. Pushed predicates see the raw value, which R/pushdown.R
// accounts for.
template <typename T>
std::unique_ptr<cudf::column> null_int_min(std::unique_ptr<cudf::column> col) {
    if (col->size() == 0 || col->null_count() == col->size()) return col;
    cuplyr::parquet_counts().int_min_reduce.fetch_add(1, std::memory_order_relaxed);
    auto mn = cudf::reduce(col->view(), *cudf::make_min_aggregation<cudf::reduce_aggregation>(),
                           col->type());
    constexpr T lowest = std::numeric_limits<T>::min();
    if (!mn->is_valid() || static_cast<cudf::numeric_scalar<T>*>(mn.get())->value() != lowest) {
        return col;
    }
    cudf::numeric_scalar<T> sentinel(lowest);
    // null in, null out: the mask below keeps every row that is valid and not the sentinel
    auto keep = cudf::binary_operation(col->view(), sentinel, cudf::binary_operator::NOT_EQUAL,
                                       cudf::data_type{cudf::type_id::BOOL8});
    auto [mask, nulls] = cudf::bools_to_mask(keep->view());
    const cudf::data_type type = col->type();
    const cudf::size_type n = col->size();
    auto contents = col->release();
    return std::make_unique<cudf::column>(type, n, std::move(*contents.data), std::move(*mask), nulls);
}

// What the type map does to one reader column. `target` is the R-facing GPU
// type (R/io.R::parquet_type_map()); a column already of that type is passed
// through untouched.
struct Flags {
    std::vector<int> lossy;      // 1-based: values rounded (ns -> us, decimals)
    std::vector<int> u64_over;   // a UINT64 value past INT64_MAX
    std::vector<int> dec_over;   // a DECIMAL value past the double range
    std::vector<int> bad_factor; // a string that is not one of the stored levels
};

std::unique_ptr<cudf::column> normalise(std::unique_ptr<cudf::column> col, const std::string& target,
                                        SEXP levels, int idx1, bool no_int_min, Flags& fl) {
    const cudf::type_id from = col->type().id();
    const char* from_name = type_name(from);
    if (target == from_name && from != cudf::type_id::DICTIONARY32) {
        if (no_int_min) return col;
        if (from == cudf::type_id::INT32) return null_int_min<int32_t>(std::move(col));
        if (from == cudf::type_id::INT64) return null_int_min<int64_t>(std::move(col));
        return col;
    }

    auto cast_to = [&](cudf::type_id id) {
        return cudf::cast(col->view(), cudf::data_type{id});
    };
    if (target == "FLOAT64") {
        if (from == cudf::type_id::FLOAT32 || from == cudf::type_id::UINT32) {
            return cast_to(cudf::type_id::FLOAT64);
        }
        if (from == cudf::type_id::DECIMAL32 || from == cudf::type_id::DECIMAL64 ||
            from == cudf::type_id::DECIMAL128) {
            bool lossy = false, over = false;
            auto out = cuplyr::decimal_to_f64_column(col->view(), lossy, over);
            if (lossy) fl.lossy.push_back(idx1);
            if (over) fl.dec_over.push_back(idx1);
            return out;
        }
    } else if (target == "INT32") {
        if (from == cudf::type_id::INT8 || from == cudf::type_id::INT16 ||
            from == cudf::type_id::UINT8 || from == cudf::type_id::UINT16) {
            return cast_to(cudf::type_id::INT32);
        }
    } else if (target == "INT64") {
        if (from == cudf::type_id::UINT64) {
            auto mx = cudf::reduce(col->view(), *cudf::make_max_aggregation<cudf::reduce_aggregation>(),
                                   col->type());
            if (mx->is_valid() &&
                static_cast<cudf::numeric_scalar<uint64_t>*>(mx.get())->value() >
                    static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                fl.u64_over.push_back(idx1);
                return cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT64}, col->size(),
                                                 cudf::mask_state::ALL_NULL);
            }
            return cast_to(cudf::type_id::INT64);
        }
    } else if (target == "TIMESTAMP_MICROSECONDS") {
        if (from == cudf::type_id::TIMESTAMP_SECONDS || from == cudf::type_id::TIMESTAMP_MILLISECONDS) {
            return cast_to(cudf::type_id::TIMESTAMP_MICROSECONDS);
        }
        if (from == cudf::type_id::TIMESTAMP_NANOSECONDS) {
            bool lossy = false;
            auto out = ns_to_us(col->view(), lossy);
            if (lossy) fl.lossy.push_back(idx1);
            return out;
        }
    } else if (target == "DICTIONARY32") {
        const bool dict = from == cudf::type_id::DICTIONARY32;
        if ((dict || from == cudf::type_id::STRING) && TYPEOF(levels) == STRSXP) {
            bool bad = false;
            auto out = dict ? dictionary_to_codes(col->view(), levels, bad) : strings_to_codes(col->view(), levels, bad);
            if (bad) fl.bad_factor.push_back(idx1);
            return out;
        }
    }
    Rcpp::stop("parquet column %d: no conversion from %s to %s", idx1, from_name, target.c_str());
}

using FileMetaData = cudf::io::parquet::FileMetaData;
using SchemaElement = cudf::io::parquet::SchemaElement;

// Do the statistics of a chunk say that it holds no INT_MIN (INT64_MIN)? `width` is the
// type's. Bounds the format can't have given (another width, a min above the max, a null
// count past the values) say nothing.
template <typename T>
bool chunk_above_min(const cudf::io::parquet::ColumnChunkMetaData& m, int64_t rows) {
    const auto& st = m.statistics;
    auto get = [](const auto& cur, const auto& old, bool& have, T& v) {
        const auto& b = cur.has_value() ? cur : old;
        have = b.has_value();
        if (!have) return true;
        if (b->size() != sizeof(T)) return false;
        std::memcpy(&v, b->data(), sizeof(T));
        return true;
    };
    bool has_lo = false, has_hi = false;
    T lo{}, hi{};
    if (!get(st.min_value, st.min, has_lo, lo) || !get(st.max_value, st.max, has_hi, hi)) return false;
    if (st.null_count.has_value() && (*st.null_count < 0 || *st.null_count > m.num_values)) return false;
    if (!has_lo) {
        return !has_hi && st.null_count.has_value() && *st.null_count == m.num_values && m.num_values == rows;
    }
    return !(has_hi && lo > hi) && lo > std::numeric_limits<T>::min();
}

// For each schema element, the position in `names` of the top-level column it belongs to (the
// element itself, or its ancestor below the root); -1 when none is asked for.
std::vector<int> column_of_element(const FileMetaData& f, const std::unordered_map<std::string, int>& want) {
    std::vector<int> col(f.schema.size(), -1);
    std::vector<size_t> top(f.schema.size(), 0);  // the top-level ancestor, 0: not known yet
    std::vector<size_t> below;                    // the elements between `e` and the one that gives it
    for (size_t e = 1; e < f.schema.size(); ++e) {
        size_t at = e;
        below.clear();
        // (each element is walked once, however deep the schema; the count only guards one
        // whose parents go round in a circle)
        while (top[at] == 0 && f.schema[at].parent_idx > 0 && below.size() < f.schema.size()) {
            below.push_back(at);
            at = static_cast<size_t>(f.schema[at].parent_idx);
        }
        if (top[at] == 0) top[at] = at;
        for (size_t b : below) top[b] = top[at];
        auto it = want.find(f.schema[top[e]].name);
        if (it != want.end()) col[e] = it->second;
    }
    return col;
}

// The width the integer annotations of a leaf give, 0 for none, -1 for an annotation of another
// kind. libcudf reads the LogicalType before the ConvertedType; both are held to the type.
int logical_int_width(const SchemaElement& e) {
    using cudf::io::parquet::LogicalType;
    if (!e.logical_type.has_value() || e.logical_type->type == LogicalType::UNDEFINED) return 0;
    if (e.logical_type->type != LogicalType::INTEGER || !e.logical_type->int_type.has_value()) return -1;
    return e.logical_type->int_type->bitWidth;
}

int converted_int_width(const SchemaElement& e) {
    using cudf::io::parquet::ConvertedType;
    if (!e.converted_type.has_value() || *e.converted_type == ConvertedType::UNKNOWN) return 0;
    switch (*e.converted_type) {
    case ConvertedType::UINT_8: case ConvertedType::INT_8: return 8;
    case ConvertedType::UINT_16: case ConvertedType::INT_16: return 16;
    case ConvertedType::UINT_32: case ConvertedType::INT_32: return 32;
    case ConvertedType::UINT_64: case ConvertedType::INT_64: return 64;
    default: return -1;
    }
}

// Is the leaf the plain integer of its physical type: no annotation, or one of the type's own
// width? The statistics of another physical width must never stand for the column the reader
// returns (an INT64 chunk annotated as INT(32) is read as INT32).
bool integer_as_stored(const SchemaElement& e) {
    const int width = e.type == cudf::io::parquet::Type::INT32 ? 32 : 64;
    for (int w : {logical_int_width(e), converted_int_width(e)}) {
        if (w != 0 && w != width) return false;
    }
    return true;
}

// The top-level columns of `names` for which no file can hold the value null_int_min()
// looks for, going by the statistics of the metadata the read itself uses.
//
// This trusts the footer's statistics, as the filter pushed into a read does: a chunk is
// cleared when its min is above the sentinel, it has the physical type of the schema, the
// column's order is TYPE_ORDER (a signed comparison) and the bounds and the null count are
// consistent (chunk_above_min()). `stats_bad` are the columns the walk of parquet_footer.cpp
// found malformed in some other way (an annotation that asks for another physical type,
// say) in the footers as they are at this run; they are never cleared, and neither is a column
// whose integer annotation is not the width of its physical type (integer_as_stored()). What
// can't be seen is a min that is false: a file that
// writes one AND holds the sentinel as a value keeps it as a number here, where the
// reduction found it. The sentinel is R's NA, which only R's own writers produce.
std::vector<char> int_min_ruled_out(const std::vector<FileMetaData>& md, const std::vector<std::string>& names,
                                    const std::vector<std::string>& stats_bad) {
    using cudf::io::parquet::Type;
    std::vector<char> ok(names.size(), 1);
    std::unordered_map<std::string, int> want;
    for (size_t j = 0; j < names.size(); ++j) want.emplace(names[j], static_cast<int>(j));
    for (const auto& b : stats_bad) {
        auto it = want.find(b);
        if (it != want.end()) ok[it->second] = 0;
    }
    for (const auto& f : md) {
        const std::vector<int> col = column_of_element(f, want);  // schema element -> column asked for
        std::vector<int> leaf;  // chunk position -> schema element
        for (size_t e = 1; e < f.schema.size(); ++e) {
            if (f.schema[e].num_children == 0) leaf.push_back(static_cast<int>(e));
        }
        std::vector<int> seen(names.size(), 0);
        for (const auto& rg : f.row_groups) {
            for (size_t k = 0; k < rg.columns.size(); ++k) {
                const auto& c = rg.columns[k];
                if (c.schema_idx < 0 || static_cast<size_t>(c.schema_idx) >= col.size()) continue;
                const int j = col[c.schema_idx];
                if (j < 0 || f.schema[c.schema_idx].parent_idx != 0) continue;  // (nested: not this check's)
                ++seen[j];
                if (!ok[j]) continue;
                const auto& e = f.schema[c.schema_idx];
                const bool order = !f.column_orders.has_value() ||
                                   (k < leaf.size() && leaf[k] == c.schema_idx && k < f.column_orders->size() &&
                                    (*f.column_orders)[k].type == cudf::io::parquet::ColumnOrder::TYPE_ORDER);
                ok[j] = order && c.meta_data.type == e.type && integer_as_stored(e) &&
                        ((e.type == Type::INT32 && chunk_above_min<int32_t>(c.meta_data, rg.num_rows)) ||
                         (e.type == Type::INT64 && chunk_above_min<int64_t>(c.meta_data, rg.num_rows)));
            }
        }
        for (size_t j = 0; j < names.size(); ++j) {
            if (seen[j] != static_cast<int>(f.row_groups.size())) ok[j] = 0;
        }
    }
    return ok;
}

// Does the footer entry of a chunk of `rows` rows say that it has a value for each, and that all its data
// pages are of version 1 and coded with a dictionary, by the name libcudf gives that in such pages? Not
// version 2 pages: their header has a number of rows beside the number of values, libcudf doesn't compare the
// two, and rows without a value get an index nobody wrote, which it follows unchecked.
bool dictionary_coded(const cudf::io::parquet::ColumnChunkMetaData& m, int64_t rows) {
    using cudf::io::parquet::Encoding;
    using cudf::io::parquet::PageType;
    if (!m.encoding_stats || m.num_values != rows) return false;
    bool any = false;
    for (const auto& e : *m.encoding_stats) {
        if (e.page_type == PageType::DICTIONARY_PAGE) continue;
        if (e.page_type != PageType::DATA_PAGE || e.encoding != Encoding::PLAIN_DICTIONARY) return false;
        any = true;
    }
    return any;
}

// Should the text columns `factors` come as dictionaries? By the footers: when every chunk with rows of
// these columns is coded with a dictionary. libcudf turns a column with any other chunk (one of nothing but
// nulls has no dictionary either) into strings and then makes a dictionary of those, which takes more time and
// memory than the strings alone. A chunk that the host rewrites has no `encoding_stats` left, and counts as such.
// Only for files that libcudf wrote: arrow's footers call pages of version 2 version 1.
bool want_dictionaries(const std::vector<FileMetaData>& md, const std::vector<std::string>& factors) {
    std::unordered_map<std::string, int> want;
    for (size_t j = 0; j < factors.size(); ++j) want.emplace(factors[j], static_cast<int>(j));
    bool any = false;
    for (const auto& f : md) {
        if (!f.created_by.starts_with("cudf version")) return false;
        const std::vector<int> col = column_of_element(f, want);
        for (const auto& rg : f.row_groups) {
            if (rg.num_rows == 0) continue;
            for (const auto& c : rg.columns) {
                if (c.schema_idx < 0 || static_cast<size_t>(c.schema_idx) >= col.size() || col[c.schema_idx] < 0) continue;
                if (!dictionary_coded(c.meta_data, rg.num_rows)) return false;
                any = true;
            }
        }
    }
    return any;
}

// The min() of null_int_min() for many short columns at once: they are laid end to end and
// reduced together, one round trip to the device instead of one per column. A column of
// more rows than this is reduced on its own: copying it costs more than the round trip.
constexpr cudf::size_type kBatchRows = 1 << 18;
constexpr int64_t kBatchTotal = int64_t(1) << 23;  // rows of one concatenation

template <typename T>
void batch_int_min(const std::vector<std::unique_ptr<cudf::column>>& cols, cudf::type_id id, std::vector<char>& ok) {
    std::vector<size_t> at;
    std::vector<cudf::column_view> views;
    int64_t total = 0;
    auto flush = [&] {
        if (at.size() > 1) try {
            auto all = cudf::concatenate(views);
            cuplyr::parquet_counts().int_min_reduce.fetch_add(1, std::memory_order_relaxed);
            auto mn = cudf::reduce(all->view(), *cudf::make_min_aggregation<cudf::reduce_aggregation>(), all->type());
            if (!mn->is_valid() ||
                static_cast<cudf::numeric_scalar<T>*>(mn.get())->value() != std::numeric_limits<T>::min()) {
                for (size_t j : at) ok[j] = 1;
            }
        } catch (const std::bad_alloc&) {  // (no room for the copy: each column on its own)
        }
        at.clear();
        views.clear();
        total = 0;
    };
    for (size_t j = 0; j < cols.size(); ++j) {
        if (ok[j] || cols[j]->type().id() != id || cols[j]->size() == 0 || cols[j]->size() > kBatchRows) continue;
        if (total + cols[j]->size() > kBatchTotal) flush();
        at.push_back(j);
        views.push_back(cols[j]->view());
        total += cols[j]->size();
    }
    flush();
}

// Calls f(0) ... f(n - 1), on up to 8 threads when there are many. `f` runs plain C++ only
// (no R API, no R error): an exception in an item is dropped, and an item whose result
// stays as it was made means "not known", which the caller hands to libcudf.
template <class F>
void in_threads(size_t n, F&& f) {
    // (they wait for a disk more than they compute, but a small machine gets no more
    // threads than cores)
    const size_t cores = std::max(1u, std::thread::hardware_concurrency());
    const size_t threads = std::min({size_t(8), n / 4, cores});
    auto item = [&](size_t i) {
        try {
            f(i);
        } catch (...) {
        }
    };
    if (threads < 2) {
        for (size_t i = 0; i < n; ++i) item(i);
        return;
    }
    std::atomic<size_t> next{0};
    auto work = [&] {
        for (size_t i; (i = next.fetch_add(1)) < n;) item(i);
    };
    std::vector<std::thread> ts;
    try {
        for (size_t k = 1; k < threads; ++k) ts.emplace_back(work);
    } catch (...) {  // (no more threads: the others do it)
    }
    work();
    for (auto& t : ts) t.join();
}

// libcudf erases ARROW:schema from the key-values it reports, so read it from
// the footer itself. The footer is thrift-compact; the KeyValue struct holds the
// key as field 1 (0x18, length, bytes) and the value as field 2 (0x18, varint
// length, bytes). The value is base64 text, and only base64 text is accepted, so
// a match inside another string gives nothing but "no information"
// (parquet_arrow_tz() validates what is left). Returns "" when there is no entry.
std::string footer_arrow_schema(const std::string& buf) {
    static const char key[] = "ARROW:schema";
    const size_t klen = sizeof(key) - 1;
    size_t at = 0;
    while ((at = buf.find(key, at, klen)) != std::string::npos) {
        size_t p = at + klen;
        at += 1;
        if (p >= buf.size() || static_cast<unsigned char>(buf[p]) != 0x18) continue;
        ++p;
        uint64_t len = 0;
        int shift = 0;
        bool ok = false;
        while (p < buf.size() && shift < 35) {
            const unsigned char c = static_cast<unsigned char>(buf[p++]);
            len |= static_cast<uint64_t>(c & 0x7F) << shift;
            shift += 7;
            if (!(c & 0x80)) { ok = true; break; }
        }
        if (!ok || len == 0 || len > buf.size() - p) continue;
        // (looked at in place: a copy per match would be quadratic in a footer full of matches)
        if (cuplyr::all_base64(buf.data() + p, static_cast<size_t>(len))) {
            return buf.substr(p, static_cast<size_t>(len));
        }
    }
    return "";
}

}  // namespace

// Footer facts and the reader's column types for each file: a list with one
// entry per path (nrow, row_groups, names, types, kv, stats_bad). `kv` holds only
// the keys R reads: ARROW:schema and the cuplyr.* ones. `types` come from a 0-row
// read, so they are the reader's own. `stats_bad` names the columns whose footer
// statistics must not reach the reader's row-group filter (parquet_footer.cpp):
// every column when the footer can't be read or parsed.
// This is the slow way, by libcudf: gpu_parquet_open() takes it for the files its own walk
// does not know.
// [[Rcpp::export]]
List gpu_parquet_probe(CharacterVector paths) {
    kvikio_defaults();
    List out(paths.size());
    for (R_xlen_t i = 0; i < paths.size(); ++i) {
        cudf::io::source_info src(path_at(paths, i));
        auto md = cudf::io::read_parquet_metadata(src);
        cuplyr::parquet_counts().libcudf_footer.fetch_add(1, std::memory_order_relaxed);

        // pandas metadata off: with it on the reader puts a pandas index column
        // first and returns it next to a selection, which is not the file's columns
        auto opts = cudf::io::parquet_reader_options::builder(src)
                        .use_pandas_metadata(false)
                        .num_rows(0)
                        .build();
        auto res = cudf::io::read_parquet(opts);
        cuplyr::parquet_counts().libcudf_footer.fetch_add(1, std::memory_order_relaxed);
        cuplyr::parquet_counts().probe_read.fetch_add(1, std::memory_order_relaxed);
        const auto& info = res.metadata.schema_info;
        std::vector<std::string> nm, ty;
        for (size_t j = 0; j < info.size(); ++j) {
            nm.push_back(info[j].name);
            ty.push_back(type_name(res.tbl->get_column(static_cast<cudf::size_type>(j)).type().id()));
        }

        std::vector<std::string> kk, kvv;
        for (const auto& kv : md.metadata()) {
            if (kv.first == "ARROW:schema" || kv.first.rfind("cuplyr.", 0) == 0) {
                kk.push_back(kv.first);
                kvv.push_back(kv.second);
            }
        }
        std::string footer;
        const bool have_footer = cuplyr::read_footer_bytes(path_at(paths, i), footer);
        if (std::string a = have_footer ? footer_arrow_schema(footer) : std::string(); !a.empty()) {
            kk.push_back("ARROW:schema");
            kvv.push_back(a);
        }
        // (a value with a NUL byte is cut at it by the R string, which then
        // fails to decode: no information)
        CharacterVector kv(kvv.size());
        for (size_t j = 0; j < kvv.size(); ++j) kv[j] = kvv[j];
        kv.names() = utf8_strsxp(kk);

        cuplyr::FooterVerdict verdict;
        if (have_footer) {
            verdict = cuplyr::parquet_footer_verdict(reinterpret_cast<const uint8_t*>(footer.data()), footer.size());
        }

        out[i] = List::create(
            _["nrow"] = static_cast<double>(md.num_rows()),
            _["row_groups"] = static_cast<int>(md.num_rowgroups()),
            _["names"] = utf8_strsxp(nm), _["types"] = utf8_strsxp(ty), _["kv"] = kv,
            _["stats_bad"] = utf8_strsxp(verdict.parsed ? verdict.untrusted : nm));
    }
    return out;
}

namespace {

// The part of a footer that R is told once for all the files that share it: their columns, types,
// key-values and untrusted statistics. The hash finds the entry, the comparison decides.
struct AnswerHash {
    size_t operator()(const cuplyr::FooterInfo* a) const {
        const std::hash<std::string> of;
        size_t h = a->names.size();
        const auto add = [&](const std::string& s) { h = h * 1000003 ^ of(s); };
        for (const auto* part : {&a->names, &a->types, &a->verdict.untrusted}) {
            for (const auto& s : *part) add(s);
        }
        for (const auto& kv : a->kv) {
            add(kv.first);
            add(kv.second);
        }
        return h;
    }
};
struct SameAnswer {
    bool operator()(const cuplyr::FooterInfo* a, const cuplyr::FooterInfo* b) const {
        return a->names == b->names && a->types == b->types && a->verdict.untrusted == b->verdict.untrusted &&
               a->kv == b->kv;
    }
};

constexpr size_t kMostWalked = 64;  // files whose walks are kept

}  // namespace

// The facts of gpu_parquet_probe() for all files of a scan, without a libcudf call for the
// files whose footer the walk of parquet_footer.cpp knows. `infos` has one entry per
// distinct answer (names, types, kv, stats_bad), in the order they first appear, `which`
// the entry of each file, `nrow` and `row_groups` each file's own. `fail` is the first file
// that can't be opened this way (0: none); nothing is said of it or the files after it:
// R/io.R raises its error through gpu_parquet_probe(). With `keep` there is `walked` too, a pointer with the walks for
// gpu_parquet_read_pages() (WalkedFooter), which takes them.
// [[Rcpp::export]]
List gpu_parquet_open(CharacterVector paths_, bool keep = false) {
    const std::vector<std::string> paths = utf8_vector(paths_);
    const size_t n = paths.size();
    std::vector<cuplyr::FooterInfo> got(n);
    auto walked = std::make_unique<std::vector<cuplyr::WalkedFooter>>(keep && n <= kMostWalked ? n : 0);
    in_threads(n, [&](size_t i) {
        got[i] = walked->empty() ? cuplyr::parquet_open_footer(paths[i]) : cuplyr::parquet_open_footer(paths[i], (*walked)[i]);
    });

    IntegerVector which(n), row_groups(n);
    NumericVector nrow(n);
    int fail = 0;
    std::vector<List> out;
    // the answers of the walk so far and their entry in `out` (1-based); one libcudf gave is not
    // among them. Files whose footers all differ must not be compared with each other.
    std::unordered_map<const cuplyr::FooterInfo*, int, AnswerHash, SameAnswer> seen;
    for (size_t i = 0; i < n; ++i) {
        const cuplyr::FooterInfo& in = got[i];
        if (!in.regular) {
            fail = static_cast<int>(i) + 1;
            break;
        }
        if (!in.known) {
            List one;
            try {
                one = gpu_parquet_probe(CharacterVector::create(paths_[i]))[0];
            } catch (const std::exception&) {
                fail = static_cast<int>(i) + 1;
                break;
            }
            out.push_back(one);
            which[i] = static_cast<int>(out.size());
            nrow[i] = as<double>(one["nrow"]);
            row_groups[i] = as<int>(one["row_groups"]);
            continue;
        }
        const auto [entry, fresh] = seen.try_emplace(&in, static_cast<int>(out.size()) + 1);
        if (fresh) {
            CharacterVector kv(in.kv.size());
            std::vector<std::string> kk;
            for (size_t j = 0; j < in.kv.size(); ++j) {
                kv[j] = in.kv[j].second;
                kk.push_back(in.kv[j].first);
            }
            kv.names() = utf8_strsxp(kk);
            out.push_back(List::create(_["nrow"] = in.nrow, _["row_groups"] = in.row_groups,
                                       _["names"] = utf8_strsxp(in.names), _["types"] = utf8_strsxp(in.types),
                                       _["kv"] = kv, _["stats_bad"] = utf8_strsxp(in.verdict.untrusted)));
        }
        which[i] = entry->second;
        nrow[i] = in.nrow;
        row_groups[i] = in.row_groups;
    }
    List all = List::create(_["infos"] = List(out.begin(), out.end()), _["which"] = which, _["nrow"] = nrow,
                            _["row_groups"] = row_groups, _["fail"] = fail);
    if (!walked->empty()) {
        for (size_t i = 0; i < n; ++i) {
            if (!(*walked)[i].info.known) continue;
            got[i].kv.clear();
            (*walked)[i].info = std::move(got[i]);
        }
        all["walked"] = XPtr<std::vector<cuplyr::WalkedFooter>>(walked.release());
    }
    return all;
}

// What the reader has done since the last reset (the hooks of the footer tests):
// footers parsed by the walk and by libcudf, zero-row reads, device reductions of the
// INT_MIN check, reads that were given a file's page index alone, and what
// parquet_host_pages.cpp and parquet_rows.cpp count.
// [[Rcpp::export]]
NumericVector gpu_parquet_counts(bool reset) {
    auto& c = cuplyr::parquet_counts();
    auto take = [reset](std::atomic<uint64_t>& a) {
        return static_cast<double>(reset ? a.exchange(0) : a.load());
    };
    NumericVector out = NumericVector::create(take(c.walk), take(c.libcudf_footer), take(c.probe_read),
                                              take(c.int_min_reduce), take(c.page_index_only),
                                              take(c.rule_header), take(c.read_ahead), take(c.pages_stopped),
                                              take(c.rows_header));
    out.names() = CharacterVector::create("walk", "libcudf_footer", "probe_read", "int_min_reduce",
                                          "page_index_only", "rule_header", "read_ahead", "pages_stopped", "rows_header");
    return out;
}

// The pinned memory the host route keeps between reads, in bytes; `release` frees it.
// [[Rcpp::export]]
double gpu_parquet_host_pinned(bool release) {
    return static_cast<double>(release ? cuplyr::parquet_host_release() : cuplyr::parquet_host_pinned());
}

// Test hook: lets the host route's pinned allocations ("pinned"), its starts of threads ("threads") or its
// opening of files ("open") fail, until it is called with "none". Frees the pinned memory and returns
// the old setting.
// [[Rcpp::export]]
std::string gpu_parquet_host_simulate(std::string what) {
    static const char* const names[] = {"none", "pinned", "threads", "open"};
    for (int k = 0; k < 4; ++k) {
        if (what == names[k]) return names[static_cast<int>(cuplyr::parquet_host_simulate(static_cast<cuplyr::HostSimulate>(k)))];
    }
    Rcpp::stop("`what` must be \"none\", \"pinned\", \"threads\" or \"open\"");
}

namespace {

// libcudf 26.02 to 26.10 read the page index of a file with strings from the first column's
// column index on. A file without statistics has no column index, only offset indexes, and is
// then read whole (its offset is 0). For such a read this source gives memory of that size
// with only the page index in it; it passes on everything else.
class FooterSource : public cudf::io::datasource {
    struct Pages : buffer {
        void* at;
        size_t n;
        explicit Pages(size_t size) : at(::mmap(nullptr, size, PROT_READ | PROT_WRITE,
                                                MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0)), n(size) {}
        Pages(const Pages&) = delete;
        Pages& operator=(const Pages&) = delete;
        ~Pages() override { if (at != MAP_FAILED) ::munmap(at, n); }
        size_t size() const override { return n; }
        const uint8_t* data() const override { return static_cast<const uint8_t*>(at); }
    };
    cudf::io::datasource& file_;

    // The page index alone, at its place in memory for `size` bytes; null: can't tell where it is.
    std::unique_ptr<buffer> page_index(size_t size) {
        const size_t all = file_.size();
        uint8_t e[8];
        if (all < 12 || file_.host_read(all - 8, 8, e) != 8) return nullptr;
        const size_t len = size_t(e[0]) | size_t(e[1]) << 8 | size_t(e[2]) << 16 | size_t(e[3]) << 24;
        if (len == 0 || len > all - 12 || len > cuplyr::kMaxWalkedFooter) return nullptr;
        const auto footer = file_.host_read(all - 8 - len, len);
        if (footer->size() != len) return nullptr;
        const cuplyr::FooterInfo in = cuplyr::parquet_footer_info(footer->data(), len, all);
        if (!in.known || in.index_from >= in.index_to || in.index_to != size) return nullptr;
        auto pages = std::make_unique<Pages>(size);
        if (pages->at == MAP_FAILED) return nullptr;
        const size_t n = size - in.index_from;
        if (file_.host_read(in.index_from, n, static_cast<uint8_t*>(pages->at) + in.index_from) != n) return nullptr;
        cuplyr::parquet_counts().page_index_only.fetch_add(1, std::memory_order_relaxed);
        return pages;
    }

public:
    explicit FooterSource(cudf::io::datasource& file) : file_(file) {}
    size_t size() const override { return file_.size(); }
    size_t host_read(size_t offset, size_t size, uint8_t* dst) override { return file_.host_read(offset, size, dst); }
    std::unique_ptr<buffer> host_read(size_t offset, size_t size) override {
        if (offset == 0 && size > 65536) {
            if (auto pages = page_index(size)) return pages;
        }
        return file_.host_read(offset, size);
    }
};

// The chunk's first byte: the dictionary page when it has one, else the first data page.
int64_t chunk_start(const cudf::io::parquet::ColumnChunkMetaData& m) {
    const bool dict = m.dictionary_page_offset > 0 && m.dictionary_page_offset < m.data_page_offset;
    return dict ? m.dictionary_page_offset : m.data_page_offset;
}

// Does the page index of a chunk fit its footer entry? The data pages lie one after the other
// and end where the chunk does; the rows they start at begin with 0 and go up, so that every
// page holds rows and the last one ends within the row group; and the byte sizes, null counts
// and histograms have an entry per page (a histogram one per level and page), no null count
// above the rows of its page. libcudf goes by all of this without a check, and an index that
// does not fit (zeroed, say) ends in an illegal address on the device, which breaks the GPU for
// the rest of the session, or past the end of a list on the host, which ends R. The column
// index's null_pages, min_values and max_values are not held to anything: libcudf's reader never
// looks at them, with a filter or without (only its experimental hybrid scan does, which cuplyr
// doesn't use). `max_rep` and `max_def` are the column's levels.
bool index_fits(const cudf::io::parquet::ColumnChunk& c, int64_t rows, int max_rep, int max_def) {
    const auto& oi = *c.offset_index;
    const auto& pages = oi.page_locations;
    const auto& m = c.meta_data;
    const size_t np = pages.size();
    const int64_t start = chunk_start(m), size = m.total_compressed_size;
    if (start < 0 || size < 0 || size > std::numeric_limits<int64_t>::max() - start) return false;
    const int64_t end = start + size;
    if (oi.unencoded_byte_array_data_bytes && oi.unencoded_byte_array_data_bytes->size() != np) return false;
    const cudf::io::parquet::ColumnIndex* ci = c.column_index ? &*c.column_index : nullptr;
    if (ci) {
        if (ci->null_counts && ci->null_counts->size() != np) return false;
        // (libcudf reads the histograms at page * (max level + 1))
        const auto short_of = [np](const auto& h, int max_level) {
            const size_t levels = static_cast<size_t>(std::max(max_level, 0)) + 1;
            return h && h->size() / levels < np;
        };
        if (short_of(ci->repetition_level_histogram, max_rep) || short_of(ci->definition_level_histogram, max_def)) {
            return false;
        }
    }
    if (np == 0) return false;  // (none in a row group without rows: check_page_index() drops it before)
    int64_t at = pages[0].offset;
    if (at < start || pages[0].first_row_index != 0) return false;
    for (size_t i = 0; i < np; ++i) {
        const auto& p = pages[i];
        // (a writer may start its data pages after the dictionary page the footer points at)
        if (p.offset != at || p.compressed_page_size <= 0 || p.compressed_page_size > end - at) return false;
        // the rows of the page: up to the next page's first row, the last one up to the row group's
        // end; a page with no rows only in a row group with none
        const int64_t next = i + 1 < np ? pages[i + 1].first_row_index : rows;
        if (p.first_row_index < 0 || next > rows || next < p.first_row_index) return false;
        const int64_t page_rows = next - p.first_row_index;  // (no overflow: 0 <= first <= next <= rows)
        if (page_rows == 0 && !(rows == 0 && np == 1)) return false;
        if (ci && ci->null_counts) {
            const int64_t nulls = (*ci->null_counts)[i];
            // (a repeated column has several values per row, so only a flat one is held to its rows)
            if (nulls < 0 || (max_rep == 0 && nulls > page_rows)) return false;
        }
        at += p.compressed_page_size;
    }
    return at == end;
}

// May libcudf have the byte sizes of a text chunk's pages? It sizes its text buffer by them, so
// false ones end in an illegal address or in wrong strings. 26.10 never gets them: it works the
// sizes out itself, at no measurable cost. 26.02 would go by the page headers for the whole read, so
// there they pass when they add up to the total the footer gives for the chunk; without that total
// nothing vouches for them. (index_fits() has checked that there is one per page. Sizes moved from
// one page to another are not seen.)
bool text_sizes_usable([[maybe_unused]] const cudf::io::parquet::ColumnChunk& c) {
#if CUPLYR_CUDF_NEW_API
    return false;
#else
    const auto& stats = c.meta_data.size_statistics;
    if (!stats || !stats->unencoded_byte_array_data_bytes) return false;
    int64_t left = *stats->unencoded_byte_array_data_bytes;
    for (const int64_t size : *c.offset_index->unencoded_byte_array_data_bytes) {
        if (size < 0 || size > left) return false;  // (so nothing overflows)
        left -= size;
    }
    return left == 0;
#endif
}

// Hold the page index of every column chunk to its pages, in every file, before libcudf sees it.
// libcudf goes over the indexes of all chunks of a row group it reads, those of columns that
// aren't read (`names` has the ones that are) too, so none that doesn't fit may stay: in a
// column that is read it is an error, in any other it is dropped, and libcudf does without it.
// Two things are dropped whether the column is read or not, because the file can be valid: the
// index of a chunk without pages in a row group without rows (some writers write one; libcudf
// takes the first page of the empty list), and the text sizes of its pages
// (text_sizes_usable()), which libcudf then finds from the pages.
void check_page_index(std::vector<FileMetaData>& md, const std::vector<std::string>& files,
                      const std::vector<std::string>& names) {
    std::unordered_map<std::string, int> want;
    for (size_t j = 0; j < names.size(); ++j) want.emplace(names[j], static_cast<int>(j));
    for (size_t i = 0; i < md.size() && i < files.size(); ++i) {
        const std::vector<int> col = column_of_element(md[i], want);
        for (auto& rg : md[i].row_groups) {
            for (auto& c : rg.columns) {
                // A chunk without a path has no schema element (-1), so its index can't be
                // checked: dropped. libcudf itself refuses the -1 where it goes by indexes. An
                // element past the schema it would not refuse; its parse gives none.
                const bool placed = c.schema_idx >= 0 && static_cast<size_t>(c.schema_idx) < col.size();
                const bool empty = c.offset_index && c.offset_index->page_locations.empty() && rg.num_rows == 0;
                bool fits = false;
                if (placed && c.offset_index && !empty) {
                    const auto& e = md[i].schema[c.schema_idx];
                    fits = index_fits(c, rg.num_rows, e.max_repetition_level, e.max_definition_level);
                }
                if (fits) {
                    auto& sizes = c.offset_index->unencoded_byte_array_data_bytes;
                    if (sizes && !text_sizes_usable(c)) sizes.reset();
                    continue;
                }
                if ((placed && c.offset_index && !empty && col[c.schema_idx] >= 0) || (!placed && c.schema_idx >= 0)) {
                    Rcpp::stop("the page index of '%s' does not fit its column chunks", files[i].c_str());
                }
                // (a column index is of no use to libcudf without its offset index)
                c.offset_index.reset();
                c.column_index.reset();
            }
        }
    }
}

// One condition of a read's filter: `col <op> value`, the value already converted to the column's
// file type by R/pushdown.R.
struct FilterAtom {
    std::string col, op, type;
    double value;
};

double whole_in(double x, double lo, double hi, const char* what) {
    if (!(x == std::floor(x)) || x < lo || x > hi) Rcpp::stop("a pushed %s literal is not exact", what);
    return x;
}

// The element `name` of an R list.
SEXP list_field(SEXP x, const char* name) {
    SEXP names = TYPEOF(x) == VECSXP ? Rf_getAttrib(x, R_NamesSymbol) : R_NilValue;
    for (R_xlen_t i = 0; i < Rf_xlength(names); ++i) {
        if (std::strcmp(CHAR(STRING_ELT(names, i)), name) == 0) return VECTOR_ELT(x, i);
    }
    Rcpp::stop("a pushed condition has no `%s`", name);
}

std::vector<FilterAtom> filter_atoms(SEXP atoms) {
    std::vector<FilterAtom> out;
    for (R_xlen_t k = 0; k < Rf_xlength(atoms); ++k) {
        SEXP a = VECTOR_ELT(atoms, k), v = list_field(a, "value");
        FilterAtom f{cuplyr::r_scalar_utf8(list_field(a, "col")), cuplyr::r_scalar_utf8(list_field(a, "op")),
                     cuplyr::r_scalar_utf8(list_field(a, "type")), 0};
        if (TYPEOF(v) != REALSXP || Rf_xlength(v) != 1) Rcpp::stop("a pushed %s literal must be one double", f.type.c_str());
        f.value = REAL(v)[0];
        out.push_back(std::move(f));
    }
    return out;
}

// The atoms as libcudf's AST, ANDed. Columns are referenced by name, so a projection can't
// shift them. The tree owns the nodes; `owned` keeps the literals' scalars alive for as long
// as the tree.
struct ReadFilter {
    cudf::ast::tree tree;
    std::vector<std::shared_ptr<void>> owned;
    const cudf::ast::expression* root = nullptr;
};

template <typename S, typename... A>
S& own_scalar(ReadFilter& f, A&&... a) {
    auto s = std::make_shared<S>(std::forward<A>(a)...);
    f.owned.push_back(s);
    return *s;
}

const cudf::ast::expression& filter_literal(ReadFilter& f, const std::string& type, double v) {
    using cudf::ast::literal;
    if (type == "INT32") {
        return f.tree.push(literal{own_scalar<cudf::numeric_scalar<int32_t>>(
            f, static_cast<int32_t>(whole_in(v, -2147483648.0, 2147483647.0, "INT32")))});
    }
    if (type == "INT64") {
        // (R sends only |v| <= 2^53 and INT64_MIN, which a double holds exactly)
        return f.tree.push(literal{own_scalar<cudf::numeric_scalar<int64_t>>(
            f, static_cast<int64_t>(whole_in(v, -9223372036854775808.0, 9007199254740992.0, "INT64")))});
    }
    if (type == "TIMESTAMP_DAYS") {
        const int32_t d = static_cast<int32_t>(whole_in(v, -2147483648.0, 2147483647.0, "Date"));
        return f.tree.push(literal{own_scalar<cudf::timestamp_scalar<cudf::timestamp_D>>(
            f, cudf::duration_D{d}, true)});
    }
    if (type == "TIMESTAMP_MICROSECONDS") {
        const int64_t u = static_cast<int64_t>(whole_in(v, -9007199254740992.0, 9007199254740992.0, "POSIXct"));
        return f.tree.push(literal{own_scalar<cudf::timestamp_scalar<cudf::timestamp_us>>(
            f, cudf::duration_us{u}, true)});
    }
    Rcpp::stop("no pushed literal of type %s", type.c_str());
}

cudf::ast::ast_operator compare_op(const std::string& op) {
    using cudf::ast::ast_operator;
    if (op == "EQUAL") return ast_operator::EQUAL;
    if (op == "NOT_EQUAL") return ast_operator::NOT_EQUAL;
    if (op == "LESS") return ast_operator::LESS;
    if (op == "LESS_EQUAL") return ast_operator::LESS_EQUAL;
    if (op == "GREATER") return ast_operator::GREATER;
    if (op == "GREATER_EQUAL") return ast_operator::GREATER_EQUAL;
    Rcpp::stop("no pushed operator %s", op.c_str());
}

void build_filter(const std::vector<FilterAtom>& atoms, ReadFilter& f) {
    using namespace cudf::ast;
    for (const FilterAtom& a : atoms) {
        const expression& ref = f.tree.push(column_name_reference{a.col});
        const expression& lit = filter_literal(f, a.type, a.value);
        const expression& atom = f.tree.push(operation{compare_op(a.op), ref, lit});
        f.root = f.root ? &f.tree.push(operation{ast_operator::LOGICAL_AND, *f.root, atom}) : &atom;
    }
}

// Is it libcudf's error of a BYTE_STREAM_SPLIT page without a value? (INVALID_BYTE_STREAM_SPLIT_SIZE, a bit of the
// codes its decoder found.)
bool split_error(const char* what) {
    static constexpr char kCodes[] = "data decode failed with code(s) 0x";
    const char* at = std::strstr(what, kCodes);
    return at && (std::strtoul(at + sizeof(kCodes) - 1, nullptr, 16) & 0x800);
}

struct FilesRead {
    cudf::io::table_with_metadata table;
    std::vector<char> no_int_min;  // int_min_ruled_out()
    cuplyr::HostDone host;         // column chunks the host made
    bool by_group = false;         // only the row groups with wanted rows were read, and `kept` are their rows
    std::vector<cuplyr::rows::Range> kept;
};

// Read the files of `host`, which also says what may be decompressed on the host
// (parquet_host_pages.cpp). `expect` are the columns that come back. When the host route gives up,
// or anything fails that the host had a part in, the files are read again, from new footers, with
// only those chunks on the host that libcudf would get wrong, and libcudf words the error. If the host
// can't do that either, libcudf reads alone. A chunk it would get wrong is then an error, as is one
// that the host can't decompress. When libcudf refuses a BYTE_STREAM_SPLIT page, all is read once more as it was, but
// with HostRequest::split, and if it refuses one again, without the filter.
// `factors` are the text columns that may come back as dictionaries, which they do if want_dictionaries() says so
// of the footers as the plan leaves them: text that the host rewrites has no dictionary there, and is faster
// without. And only when the files have `dictionary_rows` rows together
// (with fewer, the strings are faster for many factors or many files): all rows of the files that are read, also when
// only some of their row groups are. With `want` those are the files that hold its rows.
//
// With `want` only the row groups that hold its rows are read. The others are taken out of each new parse of the
// footers, before anything looks at them, so the numbers of the groups in `host.several` stay what they are when the
// read starts again. If a file has other rows than `want` goes by, it changed a moment ago, and all is read.
FilesRead read_files(const cudf::io::parquet_reader_options& options, cuplyr::HostRequest host,
                     const std::vector<std::string>& expect, const std::vector<std::string>& stats_bad,
                     const std::vector<std::string>& factors, double dictionary_rows, const cuplyr::WantedRows* want) {
    using cuplyr::HostPagesError;
    using cuplyr::HostUse;
    const std::vector<std::string> all_paths = host.paths;
    const auto by_group = [&](bool on) {
        host.paths = all_paths;
        host.several.clear();
        if (!on) want = nullptr;
        else for (size_t i = 0; i < want->files.size(); ++i) host.paths[i] = all_paths[want->files[i].path];
        if (on) host.paths.resize(want->files.size());
    };
    if (want) by_group(true);
    for (;;) {
        cuplyr::HostPlan plan;
        try {
            host.ids.clear();
            for (const auto& p : host.paths) host.ids.emplace_back(p);
            // libcudf parses each footer here, once, and the read goes by that parse
            auto sources = cudf::io::make_datasources(cudf::io::source_info(host.paths));
            std::vector<FileMetaData> footers;
            {
                std::vector<std::unique_ptr<cudf::io::datasource>> parse;
                for (auto& src : sources) parse.push_back(std::make_unique<FooterSource>(*src));
                footers = cudf::io::read_parquet_footers(parse);
            }
            cuplyr::parquet_counts().libcudf_footer.fetch_add(host.paths.size(), std::memory_order_relaxed);
            double n_rows = 0;
            for (const FileMetaData& f : footers) n_rows += static_cast<double>(f.num_rows);
            FilesRead out;
            if (want && !(out.by_group = cuplyr::keep_row_groups(footers, *want, out.kept))) {
                by_group(false);
                continue;
            }
            check_page_index(footers, host.paths, expect);
            out.no_int_min = int_min_ruled_out(footers, expect, stats_bad);
            try {
                plan = cuplyr::parquet_host_plan(host, sources, footers);
            } catch (const std::exception&) {  // (no memory)
                if (host.use == HostUse::Alone) throw;
                throw HostPagesError{"", "", false};
            }
            auto how = options;
            if (!factors.empty() && n_rows >= dictionary_rows && want_dictionaries(footers, factors)) cuplyr::parquet_output_dictionaries(how);
            out.table = cudf::io::read_parquet(std::move(sources), std::move(footers), how);
            out.host = cuplyr::parquet_host_done(plan);
            return out;
        } catch (const cuplyr::HostPagesNeeded& e) {
            // (each time at least one more, so this ends)
            host.several.insert(host.several.end(), e.chunks.begin(), e.chunks.end());
        } catch (const HostPagesError& e) {
            if (e.needed || host.use == HostUse::Alone) {
                throw std::runtime_error("a page" + (e.file.empty() ? "" : " of '" + e.file + "'") +
                                         " can't be decompressed: " + e.why);
            }
            host.use = host.use == HostUse::Needed ? HostUse::Alone : HostUse::Needed;
        } catch (const std::exception& e) {
            const bool split = split_error(e.what());
            // (each time `split` turns on or the filter goes, so this ends)
            if (split && host.use != HostUse::Alone && (!host.split || !host.filter.empty())) {
                if (host.split) host.filter.clear();  // (the page may be in a row group that it rules out and libcudf reads)
                host.split = true;
                continue;
            }
            if (!plan.taken || host.use == HostUse::Needed) {  // (the host had no part in it, or had to)
                const auto& names = plan.split_columns;
                if (!split || names.empty()) throw;
                std::string columns = names.size() > 1 ? "columns " : "column ";
                for (size_t i = 0; i < names.size(); ++i) columns += (i > 0 ? ", '" : "'") + names[i] + "'";
                throw std::runtime_error(std::string(e.what()) + ". This libcudf can't read a page of the encoding BYTE_STREAM_SPLIT "
                                         "in which every value is missing, as in " + columns + ". Leave " +
                                         (names.size() > 1 ? "them" : "it") + " out with `columns =`, or write the file again with snappy, "
                                         "gzip or zstd compression or without that encoding (DuckDB: PARQUET_VERSION V1)");
            }
            host.use = HostUse::Needed;
        }
    }
}

}  // namespace

// Read `paths` (in order). `columns` NULL = every column; `num_rows` < 0 = all
// rows. `expect` is the name of each output column, in order: the reader's
// answer is checked against it, and `expect_types` the reader's type of each (from the
// scan's footers). `stats_bad` are the columns whose footer statistics aren't trusted. `targets`
// is the R-facing GPU type of each output column, `levels` the level vector of a factor column (NULL elsewhere),
// `filters` the atoms of the pushed predicate (see filter_atoms()). Up to `host_threads` host
// threads may decompress column chunks; `host_pages` says which: "rule", the ones estimated to be
// faster there, "all", or "rewrite": all, and all text rewritten (parquet_host_pages.cpp). Factors come as
// dictionaries only from `dictionary_rows` rows on. `rows_wanted` (NULL: all) says which rows the read is for (WantedRows):
// the row groups without any are left out, and the attributes `kept_from` and `kept_to` say which rows came. Without
// these all rows did. Flags for R are attributes on the returned pointer: rows_read, row_groups_total,
// row_groups_after_stats and row_groups_after_bloom (NA when that stage did not
// run), host_chunks, host_text, dictionaries (factor columns that came as such), lossy, u64_over, dec_over, bad_factor.
//
// An R error leaves nothing on the GPU: the arguments become C++ values before there is any
// device memory, no R object is made while columns are held, and the attributes are made in a
// region of the UnwindToken (r_unwind.hpp, and the rules above the download code in transfer_io.cpp).
// [[Rcpp::export(rng = false)]]
SEXP gpu_parquet_read(SEXP paths, SEXP columns, SEXP num_rows, SEXP targets, SEXP levels, SEXP filters,
                      SEXP expect, SEXP expect_types, SEXP stats_bad, SEXP host_threads, SEXP host_pages,
                      SEXP dictionary_rows, SEXP rows_wanted = R_NilValue) {
    using namespace cuplyr;
    UnwindToken token;  // first: before any C++ object exists
    Rcpp::Shield<SEXP> out(new_gpu_table_xptr());

    const std::vector<std::string> to = utf8_vector(targets), names = utf8_vector(expect),
                                   types = utf8_vector(expect_types), untrusted = utf8_vector(stats_bad);
    const std::vector<FilterAtom> atoms = filter_atoms(filters);
    if (TYPEOF(levels) != VECSXP || static_cast<size_t>(Rf_xlength(levels)) != to.size()) {
        Rcpp::stop("parquet read: one entry of `levels` per column expected");
    }
    HostRequest host;
    host.paths = utf8_vector(paths);
    host.threads = Rf_asInteger(host_threads);
    const std::string mode = r_scalar_utf8(host_pages);
    host.use = mode == "all" ? HostUse::All : mode == "rewrite" ? HostUse::Rewrite : HostUse::Rule;
    if (host.threads <= 0) host.use = HostUse::Needed;
    const double limit = Rf_asReal(num_rows), min_rows = Rf_asReal(dictionary_rows);
    // (the first rows of a file are no more than libcudf decompresses fast)
    if (limit >= 0 && host.use == HostUse::Rule) host.use = HostUse::Needed;
    if (limit >= 0) host.rows = static_cast<int64_t>(limit);
    if (!Rf_isNull(columns)) host.columns = utf8_vector(columns);
    std::unique_ptr<const WantedRows> want;
    if (!Rf_isNull(rows_wanted)) want = std::make_unique<const WantedRows>(rows_wanted);

    ReadFilter filter;  // (it holds device memory: every argument is a C++ value by now)
    build_filter(atoms, filter);
    // (whole numbers in range, or build_filter() had stopped)
    for (const FilterAtom& a : atoms) host.filter.push_back({a.col, a.op, static_cast<int64_t>(a.value)});

    // pandas metadata off (see gpu_parquet_probe())
    auto builder = cudf::io::parquet_reader_options::builder().use_pandas_metadata(false);
    if (!Rf_isNull(columns)) {
        parquet_builder_column_names(builder, host.columns);
        for (const FilterAtom& a : atoms) host.columns.push_back(a.col);
    }
    if (limit >= 0) builder.num_rows(static_cast<int64_t>(limit));
    if (filter.root) builder.filter(*filter.root);
    const auto options = builder.build();
    kvikio_defaults();

    // libcudf's option holds for all text of a read, and with a filter or a row limit it makes the strings
    // first: factors come as dictionaries only when there is nothing else
    std::vector<std::string> factors;
    if (!filter.root && limit < 0 && types.size() == to.size() && names.size() == to.size()) {
        for (size_t j = 0; j < to.size(); ++j) {
            if (types[j] != "STRING") continue;
            if (to[j] != "DICTIONARY32") {
                factors.clear();
                break;
            }
            factors.push_back(names[j]);
        }
    }

    FilesRead got = read_files(options, std::move(host), names, untrusted, factors, min_rows, want.get());

    const auto& info = got.table.metadata.schema_info;
    auto cols = got.table.tbl->release();
    if (cols.size() != to.size() || info.size() != cols.size() || cols.size() != names.size() ||
        cols.size() != types.size()) {
        Rcpp::stop("parquet read returned %d columns, expected %d", static_cast<int>(cols.size()),
                   static_cast<int>(names.size()));
    }
    int dictionaries = 0;
    for (size_t j = 0; j < cols.size(); ++j) {
        if (info[j].name != names[j]) {
            Rcpp::stop("parquet read returned column '%s' where '%s' was expected", info[j].name.c_str(),
                       names[j].c_str());
        }
        // (the types of a scan come from cuplyr's own reading of the footer)
        const char* got_type = type_name(cols[j]->type().id());
        if (cols[j]->type().id() == cudf::type_id::DICTIONARY32 && !factors.empty() && types[j] == "STRING") {
            ++dictionaries;
        } else if (types[j] != got_type) {
            Rcpp::stop("parquet read returned column '%s' as %s where %s was expected", names[j].c_str(), got_type,
                       types[j].c_str());
        }
    }
    batch_int_min<int32_t>(cols, cudf::type_id::INT32, got.no_int_min);
    batch_int_min<int64_t>(cols, cudf::type_id::INT64, got.no_int_min);
    Flags fl;
    std::vector<SharedColumn> out_cols;
    out_cols.reserve(cols.size());
    const double rows = cols.empty() ? 0.0 : static_cast<double>(cols[0]->size());
    for (size_t j = 0; j < cols.size(); ++j) {
        out_cols.push_back(share_column(normalise(std::move(cols[j]), to[j], VECTOR_ELT(levels, static_cast<R_xlen_t>(j)),
                                                  static_cast<int>(j) + 1, got.no_int_min[j] != 0, fl)));
    }
    set_gpu_table(out, std::move(out_cols));

    const auto or_na = [](const auto& n) { return n ? static_cast<int>(*n) : NA_INTEGER; };
    const auto& md = got.table.metadata;
    const std::pair<const char*, int> counts[] = {
        {"row_groups_total", static_cast<int>(md.num_input_row_groups)},
        {"row_groups_after_stats", or_na(md.num_row_groups_after_stats_filter)},
        {"row_groups_after_bloom", or_na(md.num_row_groups_after_bloom_filter)},
        {"host_chunks", got.host.chunks},
        {"host_text", got.host.text},
        {"dictionaries", dictionaries}};
    const std::pair<const char*, const std::vector<int>*> flags[] = {
        {"lossy", &fl.lossy}, {"u64_over", &fl.u64_over}, {"dec_over", &fl.dec_over}, {"bad_factor", &fl.bad_factor}};
    SEXP xptr = out;
    auto notes = [&]() -> SEXP {  // R's calls and plain loops only (see UnwindToken)
        const auto set = [xptr](const char* name, SEXP value) {
            PROTECT(value);
            Rf_setAttrib(xptr, Rf_install(name), value);
            UNPROTECT(1);
        };
        set("rows_read", Rf_ScalarReal(rows));
        for (const auto& c : counts) set(c.first, Rf_ScalarInteger(c.second));
        for (int k = 0; k < 2 && got.by_group; ++k) {
            const R_xlen_t n = static_cast<R_xlen_t>(got.kept.size());
            SEXP v = PROTECT(Rf_allocVector(REALSXP, n));
            for (R_xlen_t i = 0; i < n; ++i) {
                const auto& r = got.kept[static_cast<size_t>(i)];
                REAL(v)[i] = static_cast<double>(k == 0 ? r.from : r.to);
            }
            set(k == 0 ? "kept_from" : "kept_to", v);
            UNPROTECT(1);
        }
        for (const auto& f : flags) {
            const R_xlen_t n = static_cast<R_xlen_t>(f.second->size());
            if (n == 0) continue;
            SEXP v = PROTECT(Rf_allocVector(INTSXP, n));
            for (R_xlen_t i = 0; i < n; ++i) INTEGER(v)[i] = (*f.second)[static_cast<size_t>(i)];
            set(f.first, v);
            UNPROTECT(1);
        }
        return R_NilValue;
    };
    token.run_protected(notes);
    return out;
}

namespace {

// Device bytes of a column: fixed-width data, the null mask, a string column's
// chars and offsets, the children of a list or struct. What the writer's
// slicing sizes a slice by (a decoded factor is a string column by now).
double column_device_bytes(const cudf::column_view& c) {
    const double n = static_cast<double>(c.size());
    double b = 0.0;
    if (c.nullable()) b += static_cast<double>(cudf::bitmask_allocation_size_bytes(c.size()));
    const cudf::type_id id = c.type().id();
    if (id == cudf::type_id::STRING) {
        cudf::strings_column_view sc(c);
        b += static_cast<double>(sc.chars_size(cudf::get_default_stream()));
        b += (n + 1.0) * sizeof(cudf::size_type);  // offsets (int32 up to the 2 GB chars limit)
    } else if (cudf::is_fixed_width(c.type())) {
        b += n * static_cast<double>(cudf::size_of(c.type()));
    } else {
        for (cudf::size_type i = 0; i < c.num_children(); ++i) b += column_device_bytes(c.child(i));
    }
    return b;
}

}  // namespace

// Write the table to `path`. `kv_keys`/`kv_vals` go in the footer. The table is
// written through the chunked writer in runs of whole row groups of about
// `slice_bytes` of table data each (Inf: one run), so libcudf's encode buffers
// are sized for one run, not the table. Returns what the slicing did.
// [[Rcpp::export]]
List gpu_parquet_write(SEXP xptr, CharacterVector names, std::string path, std::string compression,
                       int row_group_size, CharacterVector kv_keys, CharacterVector kv_vals,
                       double slice_bytes) {
    using namespace cuplyr;
    kvikio_defaults();

    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    cudf::table_view view = get_table_view(ptr);

    cudf::io::compression_type ct;
    if (compression == "snappy") ct = cudf::io::compression_type::SNAPPY;
    else if (compression == "zstd") ct = cudf::io::compression_type::ZSTD;
    else if (compression == "lz4") ct = cudf::io::compression_type::LZ4;
    else if (compression == "none") ct = cudf::io::compression_type::NONE;
    else Rcpp::stop("unknown compression '%s'", compression.c_str());

    cudf::io::table_input_metadata meta(view);
    for (R_xlen_t i = 0; i < static_cast<R_xlen_t>(meta.column_metadata.size()); ++i) {
        if (i < names.size()) meta.column_metadata[i].set_name(r_string_utf8(STRING_ELT(names, i)));
        // A chunked write marks every column OPTIONAL unless told; a single write
        // marks a column without a null mask REQUIRED. Say which, so a sliced
        // file has the single write's schema.
        meta.column_metadata[i].set_nullability(view.column(static_cast<cudf::size_type>(i)).nullable());
    }
    std::map<std::string, std::string> kv;
    for (R_xlen_t i = 0; i < kv_keys.size(); ++i) {
        kv[r_string_utf8(STRING_ELT(kv_keys, i))] = r_string_utf8(STRING_ELT(kv_vals, i));
    }

    auto builder = cudf::io::chunked_parquet_writer_options::builder(cudf::io::sink_info(path))
                       .metadata(std::move(meta))
                       .compression(ct)
                       .key_value_metadata({kv});
    if (row_group_size > 0) {
        // (row groups end at page-fragment boundaries, 5000 rows by default: a
        // smaller row group needs smaller fragments)
        builder.row_group_size_rows(row_group_size);
        builder.max_page_fragment_size(
            std::min<cudf::size_type>(row_group_size, cudf::io::default_max_page_fragment_size));
    }

    // The slices reproduce the row groups of a single write (libcudf's
    // writer_impl.cu: a greedy loop over fragments of F = min(R, 5000) rows, R the
    // row-group size). A row group closes only at a whole fragment, so a full one
    // has G = F * floor(R / F) rows (R = 7000: 5000; R = 65536: 65000; the default
    // R = 1e6: 1e6). Groups of G rows are cut until the rows left are <= R; then ONE
    // last group takes all of them (21000 rows at R = 7000: 5000 5000 5000 6000).
    // So slices start at multiples of G, and a cut at c gives the same groups iff
    // n - c > R - G; when the next cut would leave fewer rows, the current slice
    // runs to n instead. (Inside a slice of m * G rows libcudf cuts the same groups:
    // 2G > R.) Exact unless one fragment's page exceeds 2 GB (libcudf then shrinks
    // the fragments) or a column chunk 4 GB (it then ends the row group early); no
    // test reaches either.
    const double nrow = static_cast<double>(view.num_rows());
    const double R = row_group_size > 0 ? static_cast<double>(row_group_size)
                                        : static_cast<double>(cudf::io::default_row_group_size_rows);
    const double F = std::min(R, static_cast<double>(cudf::io::default_max_page_fragment_size));
    const double G = F * std::floor(R / F);
    double table_bytes = 0.0;
    for (cudf::size_type j = 0; j < view.num_columns(); ++j) table_bytes += column_device_bytes(view.column(j));
    // rows per slice: whole row groups (G rows each), at least one. Sized by the
    // average row width, so skewed row widths make some slice bigger than the budget.
    double slice_rows = nrow;
    if (nrow > 0 && table_bytes > 0 && std::isfinite(slice_bytes)) {
        const double bytes_per_row = table_bytes / nrow;
        slice_rows = G * std::max(1.0, std::floor(slice_bytes / (bytes_per_row * G)));
    }
    slice_rows = std::min(slice_rows, nrow);

    cudf::io::chunked_parquet_writer writer(builder.build());
    int slices = 0;
    if (nrow == 0) {
        writer.write(view);  // (the file still carries the schema)
        slices = 1;
    } else {
        for (double from = 0; from < nrow;) {
            double to = std::min(from + slice_rows, nrow);
            if (nrow - to <= R - G) to = nrow;  // the rest is the single write's last group
            const auto b = static_cast<cudf::size_type>(from);
            const auto e = static_cast<cudf::size_type>(to);
            writer.write(cudf::slice(view, {b, e}, cudf::get_default_stream()).front());
            ++slices;
            from = to;
        }
    }
    writer.close();
    return List::create(_["slices"] = slices, _["slice_rows"] = slice_rows, _["row_group_rows"] = G,
                        _["nrow"] = nrow, _["table_bytes"] = table_bytes);
}

// Netstrings: "<bytes>:<utf8>" per string, concatenated, so a label can hold any
// character. R never sees raw footer bytes it has to trust: the decoder checks
// every length against the buffer and returns NULL for anything malformed.
// [[Rcpp::export]]
std::string parquet_encode_netstrings(CharacterVector x) {
    std::string out;
    for (R_xlen_t i = 0; i < x.size(); ++i) {
        std::string s = cuplyr::r_string_utf8(STRING_ELT(x, i));
        out += std::to_string(s.size());
        out += ':';
        out += s;
    }
    return out;
}

// [[Rcpp::export]]
SEXP parquet_decode_netstrings(std::string x) {
    std::vector<std::string> parts;
    size_t pos = 0;
    while (pos < x.size()) {
        size_t colon = x.find(':', pos);
        if (colon == std::string::npos || colon == pos || colon - pos > 9) return R_NilValue;
        size_t len = 0;
        for (size_t k = pos; k < colon; ++k) {
            if (x[k] < '0' || x[k] > '9') return R_NilValue;
            len = len * 10 + static_cast<size_t>(x[k] - '0');
        }
        if (len > x.size() - colon - 1) return R_NilValue;
        parts.push_back(x.substr(colon + 1, len));
        pos = colon + 1 + len;
        // (an R string can't hold a NUL byte: no information, not an R error)
        if (has_nul(parts.back())) return R_NilValue;
    }
    return utf8_strsxp(parts);
}

// The time zone of every top-level Timestamp field in an ARROW:schema value
// (base64 of an Arrow IPC schema message). Returns list(names, tz) where tz is
// NA for a timestamp with no zone (isAdjustedToUTC = false). Anything that
// does not parse gives an empty list: "no information", never an error.
// [[Rcpp::export]]
List parquet_arrow_tz(std::string b64) {
    List none = List::create(_["names"] = CharacterVector(0), _["tz"] = CharacterVector(0));
    std::vector<uint8_t> buf;
    if (!base64_decode(b64, buf) || buf.size() < 16) return none;
    Fb fb{buf};

    uint32_t first;
    if (!fb.u32(0, first)) return none;
    // continuation marker + metadata length, or (before Arrow 0.15) the length only
    const size_t start = first == 0xFFFFFFFFu ? 8 : 4;

    size_t msg;
    if (!fb.indirect(start, msg)) return none;
    // Message: version(0), header_type(1), header(2). header_type 1 = Schema.
    size_t p;
    uint8_t htype;
    if (!fb.field(msg, 1, p) || !fb.u8(p, htype) || htype != 1) return none;
    size_t schema;
    if (!fb.field(msg, 2, p) || !fb.indirect(p, schema)) return none;
    // Schema: endianness(0), fields(1)
    size_t fields;
    uint32_t nfields;
    if (!fb.field(schema, 1, p) || !fb.indirect(p, fields) || !fb.u32(fields, nfields)) return none;
    if (nfields > buf.size() / 4) return none;

    std::vector<std::string> names, tzs;  // (tz "": no zone)
    for (uint32_t i = 0; i < nfields; ++i) {
        size_t f;
        if (!fb.indirect(fields + 4 + 4 * static_cast<size_t>(i), f)) return none;
        // Field: name(0), nullable(1), type_type(2), type(3)
        uint8_t ttype;
        if (!fb.field(f, 2, p) || !fb.u8(p, ttype) || ttype != 10) continue;  // 10 = Timestamp
        std::string name;
        if (!fb.field(f, 0, p) || !fb.string(p, name) || has_nul(name)) continue;
        std::string tz;
        size_t ts, tp;
        // Timestamp: unit(0), timezone(1)
        if (fb.field(f, 3, p) && fb.indirect(p, ts) && fb.field(ts, 1, tp)) fb.string(tp, tz);
        if (has_nul(tz)) continue;  // (no information for this column)
        names.push_back(name);
        tzs.push_back(tz);
    }
    CharacterVector rtz = utf8_strsxp(tzs);
    for (size_t i = 0; i < tzs.size(); ++i) {
        if (tzs[i].empty()) rtz[i] = NA_STRING;
    }
    return List::create(_["names"] = utf8_strsxp(names), _["tz"] = rtz);
}

// Row count of each file from the footer alone: no column is decoded and
// nothing is allocated on the device. Summed over the paths.
// [[Rcpp::export]]
double gpu_parquet_nrow(CharacterVector paths) {
    kvikio_defaults();
    const std::vector<std::string> files = utf8_vector(paths);
    std::vector<cuplyr::FooterInfo> infos(files.size());
    in_threads(files.size(), [&](size_t i) { infos[i] = cuplyr::parquet_open_footer(files[i]); });
    double n = 0;
    for (size_t i = 0; i < files.size(); ++i) {
        if (infos[i].known) {
            n += infos[i].nrow;
        } else {
            n += static_cast<double>(cudf::io::read_parquet_metadata(cudf::io::source_info(files[i])).num_rows());
            cuplyr::parquet_counts().libcudf_footer.fetch_add(1, std::memory_order_relaxed);
        }
    }
    return n;
}

// What a read of the first `n` rows has to fetch, from the footers alone: the
// largest row count among the row groups that hold those rows (libcudf decodes
// whole row groups, so that is the size of the read, not `n`), or Inf when one of
// them holds more than `max_bytes` of column data. Files are read in order; 0 for
// an empty file set.
// [[Rcpp::export]]
double gpu_parquet_preview_rows(CharacterVector paths, double n, double max_bytes) {
    kvikio_defaults();
    double need = n, widest = 0;
    for (R_xlen_t i = 0; i < paths.size() && need > 0; ++i) {
        auto md = cudf::io::read_parquet_metadata(cudf::io::source_info(path_at(paths, i)));
        cuplyr::parquet_counts().libcudf_footer.fetch_add(1, std::memory_order_relaxed);
        for (const auto& rg : md.rowgroup_metadata()) {
            if (need <= 0) break;
            auto it = rg.find("num_rows");
            if (it == rg.end()) return std::numeric_limits<double>::infinity();  // (unknown: not cheap)
            auto bytes = rg.find("total_byte_size");
            if (bytes != rg.end() && static_cast<double>(bytes->second) > max_bytes) {
                return std::numeric_limits<double>::infinity();
            }
            const double rows = static_cast<double>(it->second);
            widest = std::max(widest, rows);
            need -= rows;
        }
    }
    return widest;
}
