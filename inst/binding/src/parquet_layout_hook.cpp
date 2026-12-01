// src/parquet_layout_hook.cpp
//
// A test hook (#34): the parsed footer of a parquet file, so a test can compare
// the layout of two files (row groups, chunk statistics, schema, key-values)
// without arrow. libcudf parses the footer (hybrid_scan_reader's metadata); this
// file only reads the footer bytes and flattens the result. Nothing in the
// package calls it; R/io.R's parquet_footer_layout() builds the data frames.

#include "cuplyr_compat.hpp"
#include <variant>  // libcudf 26.10's cudf/ast/expressions.hpp uses std::variant without including it
#include "r_strings.hpp"

#include <cudf/io/experimental/hybrid_scan.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_schema.hpp>

#include <Rcpp.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

using namespace Rcpp;

namespace {

// The footer's thrift bytes (without the length and the magic).
std::vector<uint8_t> layout_footer_bytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) Rcpp::stop("can't open '%s'", path.c_str());
    f.seekg(0, std::ios::end);
    const std::streamoff size = f.tellg();
    if (size < 12) Rcpp::stop("'%s' is not a parquet file", path.c_str());
    unsigned char tail[8];
    f.seekg(size - 8);
    f.read(reinterpret_cast<char*>(tail), 8);
    if (!f || std::memcmp(tail + 4, "PAR1", 4) != 0) Rcpp::stop("'%s' is not a parquet file", path.c_str());
    const uint64_t flen = static_cast<uint64_t>(tail[0]) | (static_cast<uint64_t>(tail[1]) << 8) |
                          (static_cast<uint64_t>(tail[2]) << 16) | (static_cast<uint64_t>(tail[3]) << 24);
    if (flen == 0 || flen > static_cast<uint64_t>(size) - 8) Rcpp::stop("'%s' has a bad footer length", path.c_str());
    std::vector<uint8_t> buf(flen);
    f.seekg(size - 8 - static_cast<std::streamoff>(flen));
    f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(flen));
    if (!f) Rcpp::stop("can't read the footer of '%s'", path.c_str());
    return buf;
}

// Lowercase hex of a statistic's bytes, nullopt when it is absent. (A std::string,
// not a CHARSXP: nothing here may hold an unprotected R string across allocations.)
template <class Opt>
std::optional<std::string> hex_or_na(const Opt& v) {
    if (!v.has_value()) return std::nullopt;
    static const char* digits = "0123456789abcdef";
    std::string s;
    for (uint8_t b : *v) {
        s += digits[b >> 4];
        s += digits[b & 15];
    }
    return s;
}

// A UTF-8 marked character vector (names and key-values are UTF-8 in a parquet
// footer); a NUL byte is a C++ error, not an R longjmp from Rf_mkCharLenCE().
CharacterVector layout_utf8(const std::vector<std::string>& v) {
    for (const auto& s : v) {
        if (std::memchr(s.data(), 0, s.size()) != nullptr) Rcpp::stop("a footer string contains a NUL byte");
    }
    CharacterVector out(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        SET_STRING_ELT(out, i, cuplyr::r_mk_utf8_char(v[i].data(), static_cast<int>(v[i].size())));
    }
    return out;
}

}  // namespace

// [[Rcpp::export]]
List parquet_footer_layout_cpp(std::string path) {
    namespace px = cudf::io::parquet::experimental;
    std::vector<uint8_t> bytes = layout_footer_bytes(path);
    cudf::io::parquet_reader_options opts =
        cudf::io::parquet_reader_options::builder(cudf::io::source_info(path)).build();
    px::hybrid_scan_reader reader(cudf::host_span<uint8_t const>(bytes.data(), bytes.size()), opts);
    const cudf::io::parquet::FileMetaData md = reader.parquet_metadata();

    std::vector<std::string> kv_keys, kv_vals;
    for (const auto& kv : md.key_value_metadata) {
        kv_keys.push_back(kv.key);
        kv_vals.push_back(kv.value);
    }

    // leaf columns, the root excluded
    std::vector<std::string> sname;
    std::vector<int> sphys, srep, sconv;
    for (size_t i = 1; i < md.schema.size(); ++i) {
        const auto& e = md.schema[i];
        if (!e.children_idx.empty()) continue;
        sname.push_back(e.name);
        sphys.push_back(static_cast<int>(e.type));
        srep.push_back(static_cast<int>(e.repetition_type));
        sconv.push_back(e.converted_type.has_value() ? static_cast<int>(*e.converted_type) : NA_INTEGER);
    }

    const R_xlen_t nrg = static_cast<R_xlen_t>(md.row_groups.size());
    NumericVector rg_rows(nrg), rg_bytes(nrg);
    std::vector<int> c_rg, c_codec;
    std::vector<std::string> c_col;
    std::vector<double> c_nvals, c_nulls;
    std::vector<std::optional<std::string>> c_min, c_max, c_minv, c_maxv;
    for (R_xlen_t g = 0; g < nrg; ++g) {
        const auto& rgp = md.row_groups[g];
        rg_rows[g] = static_cast<double>(rgp.num_rows);
        rg_bytes[g] = static_cast<double>(rgp.total_byte_size);
        for (const auto& ch : rgp.columns) {
            const auto& m = ch.meta_data;
            c_rg.push_back(static_cast<int>(g) + 1);
            std::string col;
            for (size_t k = 0; k < m.path_in_schema.size(); ++k) col += (k ? "." : "") + m.path_in_schema[k];
            c_col.push_back(col);
            c_codec.push_back(static_cast<int>(m.codec));
            c_nvals.push_back(static_cast<double>(m.num_values));
            c_nulls.push_back(m.statistics.null_count.has_value() ? static_cast<double>(*m.statistics.null_count)
                                                                  : NA_REAL);
            c_min.push_back(hex_or_na(m.statistics.min));
            c_max.push_back(hex_or_na(m.statistics.max));
            c_minv.push_back(hex_or_na(m.statistics.min_value));
            c_maxv.push_back(hex_or_na(m.statistics.max_value));
        }
    }
    auto chr = [](const std::vector<std::optional<std::string>>& v) {
        CharacterVector out(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            if (v[i].has_value()) out[i] = *v[i];  // (the element is set, so protected, at once)
            else out[i] = NA_STRING;
        }
        return out;
    };
    return List::create(
        _["num_rows"] = static_cast<double>(md.num_rows), _["kv_keys"] = layout_utf8(kv_keys),
        _["kv_vals"] = layout_utf8(kv_vals), _["s_name"] = layout_utf8(sname), _["s_physical"] = wrap(sphys), _["s_repetition"] = wrap(srep),
        _["s_converted"] = wrap(sconv), _["rg_rows"] = rg_rows, _["rg_bytes"] = rg_bytes,
        _["c_rg"] = wrap(c_rg), _["c_column"] = layout_utf8(c_col), _["c_codec"] = wrap(c_codec),
        _["c_num_values"] = wrap(c_nvals), _["c_null_count"] = wrap(c_nulls), _["c_min"] = chr(c_min),
        _["c_max"] = chr(c_max), _["c_min_value"] = chr(c_minv), _["c_max_value"] = chr(c_maxv));
}
