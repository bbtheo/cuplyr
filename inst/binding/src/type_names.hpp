// The GPU type strings of tbl_gpu$schema$types, the libcudf types they name and
// the short labels of gpu_col_types().
#ifndef CUPLYR_TYPE_NAMES_HPP
#define CUPLYR_TYPE_NAMES_HPP

#include <cudf/types.hpp>

#include <string>

namespace cuplyr {

struct TypeName {
    cudf::type_id id;
    const char* name;
    const char* label;
};

inline constexpr TypeName kTypeNames[] = {
    {cudf::type_id::FLOAT64, "FLOAT64", "dbl"},
    {cudf::type_id::FLOAT32, "FLOAT32", "flt"},
    {cudf::type_id::INT64, "INT64", "i64"},
    {cudf::type_id::INT32, "INT32", "int"},
    {cudf::type_id::INT16, "INT16", "i16"},
    {cudf::type_id::INT8, "INT8", "i8"},
    {cudf::type_id::BOOL8, "BOOL8", "lgl"},
    {cudf::type_id::STRING, "STRING", "chr"},
    {cudf::type_id::TIMESTAMP_DAYS, "TIMESTAMP_DAYS", "date"},
    {cudf::type_id::TIMESTAMP_SECONDS, "TIMESTAMP_SECONDS", "dttm"},
    {cudf::type_id::TIMESTAMP_MILLISECONDS, "TIMESTAMP_MILLISECONDS", "dttm"},
    {cudf::type_id::TIMESTAMP_MICROSECONDS, "TIMESTAMP_MICROSECONDS", "dttm"},
    {cudf::type_id::TIMESTAMP_NANOSECONDS, "TIMESTAMP_NANOSECONDS", "dttm"},
    {cudf::type_id::UINT8, "UINT8", "u8"},
    {cudf::type_id::UINT16, "UINT16", "u16"},
    {cudf::type_id::UINT32, "UINT32", "u32"},
    {cudf::type_id::UINT64, "UINT64", "u64"},
    {cudf::type_id::DURATION_DAYS, "DURATION_DAYS", "drtn"},
    {cudf::type_id::DURATION_SECONDS, "DURATION_SECONDS", "drtn"},
    {cudf::type_id::DURATION_MILLISECONDS, "DURATION_MILLISECONDS", "drtn"},
    {cudf::type_id::DURATION_MICROSECONDS, "DURATION_MICROSECONDS", "drtn"},
    {cudf::type_id::DURATION_NANOSECONDS, "DURATION_NANOSECONDS", "drtn"},
    {cudf::type_id::DECIMAL32, "DECIMAL32", "dec"},
    {cudf::type_id::DECIMAL64, "DECIMAL64", "dec"},
    {cudf::type_id::DECIMAL128, "DECIMAL128", "dec"},
    {cudf::type_id::DICTIONARY32, "DICTIONARY32", "fct"},
    {cudf::type_id::LIST, "LIST", "list"},
    {cudf::type_id::STRUCT, "STRUCT", "struct"},
};

inline const char* type_name(cudf::type_id id) {
    for (const auto& t : kTypeNames) {
        if (t.id == id) return t.name;
    }
    return "UNKNOWN";
}

inline const char* type_label(cudf::type_id id) {
    for (const auto& t : kTypeNames) {
        if (t.id == id) return t.label;
    }
    return "???";
}

// type_id::EMPTY for a string that names no type.
inline cudf::type_id type_from_name(const std::string& name) {
    for (const auto& t : kTypeNames) {
        if (name == t.name) return t.id;
    }
    return cudf::type_id::EMPTY;
}

} // namespace cuplyr

#endif // CUPLYR_TYPE_NAMES_HPP
