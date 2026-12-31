// Test hooks. First the parsed footer of a parquet file, so a test can compare the
// layout of two files (row groups, chunk statistics, schema, key-values) without
// arrow. libcudf parses the footer (hybrid_scan_reader's metadata); this file
// flattens the result, and R/io.R's parquet_footer_layout() builds the data frames.

#include "cuplyr_compat.hpp"
#include <variant>  // libcudf 26.10's cudf/ast/expressions.hpp uses std::variant without including it
#include "io_common.hpp"
#include "parquet_footer.hpp"

#include <cudf/io/experimental/hybrid_scan.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_schema.hpp>

#include <Rcpp.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace Rcpp;
using cuplyr::utf8_strsxp;

namespace {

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

}  // namespace

// [[Rcpp::export]]
List parquet_footer_layout_cpp(std::string path) {
    namespace px = cudf::io::parquet::experimental;
    std::string bytes;
    if (!cuplyr::read_footer_bytes(path, bytes)) Rcpp::stop("can't read a parquet footer from '%s'", path.c_str());
    cudf::io::parquet_reader_options opts =
        cudf::io::parquet_reader_options::builder(cudf::io::source_info(path)).build();
    px::hybrid_scan_reader reader(cudf::host_span<uint8_t const>(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size()),
                                  opts);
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
        _["num_rows"] = static_cast<double>(md.num_rows), _["kv_keys"] = utf8_strsxp(kv_keys),
        _["kv_vals"] = utf8_strsxp(kv_vals), _["s_name"] = utf8_strsxp(sname),
        _["s_physical"] = wrap(sphys), _["s_repetition"] = wrap(srep), _["s_converted"] = wrap(sconv), _["rg_rows"] = rg_rows, _["rg_bytes"] = rg_bytes,
        _["c_rg"] = wrap(c_rg), _["c_column"] = utf8_strsxp(c_col), _["c_codec"] = wrap(c_codec),
        _["c_num_values"] = wrap(c_nvals), _["c_null_count"] = wrap(c_nulls), _["c_min"] = chr(c_min),
        _["c_max"] = chr(c_max), _["c_min_value"] = chr(c_minv), _["c_max_value"] = chr(c_maxv));
}

// A test hook: the share of a file's pages that are in the page cache, from 0 to 1, or NA when it can't be told.
// [[Rcpp::export]]
double file_cached_share(std::string path) {
    double share = NA_REAL;
    struct stat st;
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return share;
    if (fstat(fd, &st) == 0 && st.st_size > 0) {
        const size_t size = static_cast<size_t>(st.st_size), page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        void* const at = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        if (at != MAP_FAILED) {
            std::vector<unsigned char> in((size + page - 1) / page);
            if (mincore(at, size, in.data()) == 0) {
                share = static_cast<double>(std::count_if(in.begin(), in.end(), [](unsigned char c) { return c & 1; })) /
                        static_cast<double>(in.size());
            }
            munmap(at, size);
        }
    }
    ::close(fd);
    return share;
}
