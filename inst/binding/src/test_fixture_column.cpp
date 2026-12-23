// Test hook: gpu_test_make_column() builds a one-column GPU table of any libcudf
// type, so tests can reach the collect path with the column types that nothing in
// cuplyr uploads (unsigned integers, decimals, durations, real dictionaries, nested
// types). `values` are decimal strings (NA = null), parsed here so UINT64 and
// DECIMAL128 values are exact. LIST rows are the two-element list [v, v + 1]; a
// STRUCT has one INT32 field. "DICTIONARY32_INT32" is a dictionary with INT32 keys.
// Two types keep bytes under null rows, which libcudf allows and collect() must
// never read: "STRING_NULL_BYTES" (every null row has 2 to 62 bytes, the second a
// NUL) and "DICTIONARY32_NULL_INDEX_MAX" (every null row's index is INT32_MAX).

#include <cudf/utilities/default_stream.hpp>
#include "gpu_table.hpp"
#include "r_to_column.hpp"
#include "type_names.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/dictionary/dictionary_factories.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/sorting.hpp>
#include <cudf/unary.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <Rcpp.h>

#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {

using int128 = __int128_t;

struct Parsed {
    std::vector<int128> vals;
    std::vector<uint8_t> validity;
    cudf::size_type null_count = 0;

    explicit Parsed(size_t n) : vals(n), validity(cudf::bitmask_allocation_size_bytes(n), 0xFF) {}
    void set_null(size_t i) {
        validity[i / 8] &= ~(1 << (i % 8));
        null_count++;
    }
};

Parsed parse_values(Rcpp::CharacterVector values) {
    const R_xlen_t n = values.size();
    Parsed p(n);
    for (R_xlen_t i = 0; i < n; ++i) {
        if (Rcpp::CharacterVector::is_na(values[i])) {
            p.set_null(i);
            continue;
        }
        std::string s = Rcpp::as<std::string>(values[i]);
        bool neg = !s.empty() && s[0] == '-';
        // unsigned, so the magnitude of the most negative value does not overflow
        unsigned __int128 v = 0;
        for (size_t k = neg ? 1 : 0; k < s.size(); ++k) {
            if (s[k] < '0' || s[k] > '9') Rcpp::stop("not an integer: %s", s.c_str());
            v = v * 10 + static_cast<unsigned>(s[k] - '0');
        }
        p.vals[i] = neg ? -static_cast<int128>(v) : static_cast<int128>(v);
    }
    return p;
}

rmm::device_buffer null_mask_of(const Parsed& p) {
    if (p.null_count == 0) return rmm::device_buffer{};
    return rmm::device_buffer(p.validity.data(), p.validity.size(), cudf::get_default_stream(),
                              rmm::mr::get_current_device_resource_ref());
}

template <typename T>
std::unique_ptr<cudf::column> fixed_column(cudf::data_type type, const Parsed& p) {
    const auto n = static_cast<cudf::size_type>(p.vals.size());
    std::vector<T> host(n);
    for (cudf::size_type i = 0; i < n; ++i) host[i] = static_cast<T>(p.vals[i]);
    rmm::device_buffer data = n == 0 ? rmm::device_buffer{}
                                     : rmm::device_buffer(host.data(), n * sizeof(T), cudf::get_default_stream(),
                                                          rmm::mr::get_current_device_resource_ref());
    return std::make_unique<cudf::column>(type, n, std::move(data), null_mask_of(p), p.null_count);
}

std::unique_ptr<cudf::column> list_column(const Parsed& p) {
    const auto n = static_cast<cudf::size_type>(p.vals.size());
    Parsed offsets(n + 1);
    for (cudf::size_type i = 0; i <= n; ++i) offsets.vals[i] = 2 * i;
    Parsed child(2 * n);
    for (cudf::size_type i = 0; i < n; ++i) {
        child.vals[2 * i] = p.vals[i];
        child.vals[2 * i + 1] = p.vals[i] + 1;
    }
    return cudf::make_lists_column(n, fixed_column<int32_t>(cudf::data_type{cudf::type_id::INT32}, offsets),
                                   fixed_column<int32_t>(cudf::data_type{cudf::type_id::INT32}, child),
                                   p.null_count, null_mask_of(p));
}

std::unique_ptr<cudf::column> struct_column(const Parsed& p) {
    const auto n = static_cast<cudf::size_type>(p.vals.size());
    Parsed field = p;
    field.null_count = 0;
    std::vector<std::unique_ptr<cudf::column>> children;
    children.push_back(fixed_column<int32_t>(cudf::data_type{cudf::type_id::INT32}, field));
    return cudf::make_structs_column(n, std::move(children), p.null_count, null_mask_of(p));
}

// libcudf 26.10's dictionary::encode() returns its keys in order of first
// appearance, not in the strict order its documentation promises (26.02 sorts
// them), and the tests read the keys as factor levels. Sort the keys and re-map
// the indices, so the fixture is the same on every series.
std::unique_ptr<cudf::column> with_sorted_keys(std::unique_ptr<cudf::column> encoded,
                                               int32_t null_index = 0) {
    cudf::dictionary_column_view dv(encoded->view());
    const cudf::data_type index_type = dv.indices().type();
    const cudf::table_view keys({dv.keys()});
    auto order = cudf::sorted_order(keys, {cudf::order::ASCENDING}, {cudf::null_order::AFTER});
    auto new_keys = std::move(
        cudf::gather(keys, order->view(), cudf::out_of_bounds_policy::DONT_CHECK)->release().front());
    // order[new position] = old key; its inverse sends an old key to its new position
    auto inverse = cudf::sorted_order(cudf::table_view({order->view()}),
                                      {cudf::order::ASCENDING}, {cudf::null_order::AFTER});
    auto old_index = cudf::cast(dv.indices(), cudf::data_type{cudf::type_id::INT32});
    auto moved = std::move(cudf::gather(cudf::table_view({inverse->view()}), old_index->view(),
                                        cudf::out_of_bounds_policy::NULLIFY)->release().front());
    // a null row's index is never read; keep it in range (unless the caller asks)
    auto filled = cudf::replace_nulls(moved->view(), cudf::numeric_scalar<int32_t>(null_index));
    auto new_index = cudf::cast(filled->view(), index_type);
    return cudf::make_dictionary_column(std::move(new_keys), std::move(new_index),
                                        cudf::copy_bitmask(encoded->view()), encoded->null_count());
}

// A strings column whose null rows hold bytes: 2 + (row % 61) of them, a NUL
// second, so making a string of one would fail in R.
std::unique_ptr<cudf::column> strings_with_null_bytes(Rcpp::CharacterVector values) {
    const R_xlen_t n = values.size();
    Parsed rows(n), offsets(n + 1);
    std::vector<char> chars;
    for (R_xlen_t i = 0; i < n; ++i) {
        if (Rcpp::CharacterVector::is_na(values[i])) {
            rows.set_null(i);
            chars.push_back('g');
            chars.push_back('\0');
            chars.insert(chars.end(), static_cast<size_t>(i % 61), 'z');
        } else {
            const char* c = CHAR(STRING_ELT(values, i));
            chars.insert(chars.end(), c, c + std::strlen(c));
        }
        offsets.vals[i + 1] = static_cast<int128>(chars.size());
    }
    return cudf::make_strings_column(
        static_cast<cudf::size_type>(n), fixed_column<int32_t>(cudf::data_type{cudf::type_id::INT32}, offsets),
        rmm::device_buffer(chars.data(), chars.size(), cudf::get_default_stream(),
                           rmm::mr::get_current_device_resource_ref()),
        rows.null_count, null_mask_of(rows));
}

// A column of the fixed-width type `name` (floating types excepted), whose values are
// integers of the type's width.
std::unique_ptr<cudf::column> fixed_column_named(const std::string& name, int scale, const Parsed& p) {
    const cudf::type_id id = cuplyr::type_from_name(name);
    const bool decimal = id == cudf::type_id::DECIMAL32 || id == cudf::type_id::DECIMAL64 ||
                         id == cudf::type_id::DECIMAL128;
    const cudf::data_type type = decimal ? cudf::data_type{id, scale} : cudf::data_type{id};
    if (id == cudf::type_id::EMPTY || !cudf::is_fixed_width(type) || cudf::is_floating_point(type)) {
        Rcpp::stop("gpu_test_make_column: unknown type %s", name.c_str());
    }
    switch (cudf::size_of(type)) {
    case 1: return fixed_column<int8_t>(type, p);
    case 2: return fixed_column<int16_t>(type, p);
    case 4: return fixed_column<int32_t>(type, p);
    case 8: return fixed_column<int64_t>(type, p);
    default: return fixed_column<int128>(type, p);
    }
}

}  // namespace

// [[Rcpp::export]]
SEXP gpu_test_make_column(std::string type, Rcpp::CharacterVector values, int scale = 0) {
    using cudf::data_type;
    using cudf::type_id;

    std::unique_ptr<cudf::column> col;
    if (type == "DICTIONARY32") {
        auto strings = cuplyr::character_to_gpu(values, "x");
        col = with_sorted_keys(cudf::dictionary::encode(strings->view()));
    } else if (type == "DICTIONARY32_NULL_INDEX_MAX") {
        auto strings = cuplyr::character_to_gpu(values, "x");
        col = with_sorted_keys(cudf::dictionary::encode(strings->view()),
                               std::numeric_limits<int32_t>::max());
    } else if (type == "STRING_NULL_BYTES") {
        col = strings_with_null_bytes(values);
    } else if (type == "DICTIONARY32_INT8_INDICES") {
        auto strings = cuplyr::character_to_gpu(values, "x");
        col = with_sorted_keys(cudf::dictionary::encode(strings->view(), data_type{type_id::INT8}));
    } else {
        const Parsed p = parse_values(values);
        if (type == "LIST") {
            col = list_column(p);
        } else if (type == "STRUCT") {
            col = struct_column(p);
        } else if (type == "DICTIONARY32_INT32") {
            auto keys = fixed_column<int32_t>(data_type{type_id::INT32}, p);
            col = with_sorted_keys(cudf::dictionary::encode(keys->view()));
        } else {
            col = fixed_column_named(type, scale, p);
        }
    }

    return cuplyr::make_gpu_column_xptr(std::move(col));
}
