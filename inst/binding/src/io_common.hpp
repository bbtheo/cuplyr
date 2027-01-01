// What the CSV and parquet readers share.
#ifndef CUPLYR_IO_COMMON_HPP
#define CUPLYR_IO_COMMON_HPP

#include "r_strings.hpp"

#include <Rcpp.h>

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace cuplyr {

// kvikio, the file layer under libcudf's readers, defaults to probing for
// GPUDirect Storage: it loads libcufile, which writes a `cufile.log` into the
// working directory and starts cuFile's own threads in the process. Reads here
// are served by the page cache either way, so default to compatibility mode,
// unless the user chose a KVIKIO_COMPAT_MODE, even an empty one, which kvikio
// reads itself. Through the environment variable because kvikio/defaults.hpp
// compiles neither with kvikio's stand-ins for cuFile (they leave out the batch
// API) nor against CUDA's cufile.h (its cuFileGetVersion is overloaded). Call it
// before a file is opened; a child process inherits the variable.
inline void kvikio_defaults() {
    static std::once_flag once;
    std::call_once(once, [] { setenv("KVIKIO_COMPAT_MODE", "ON", 0); });
}

inline std::vector<std::string> utf8_vector(SEXP x) {
    if (TYPEOF(x) != STRSXP) Rcpp::stop("expected a character vector");
    std::vector<std::string> out;
    const R_xlen_t n = Rf_xlength(x);
    out.reserve(static_cast<size_t>(n));
    for (R_xlen_t i = 0; i < n; ++i) out.push_back(r_string_utf8(STRING_ELT(x, i)));
    return out;
}

// The same without copies, for a `x` that stays protected: valid until the .Call returns.
inline std::vector<std::string_view> utf8_views(SEXP x) {
    if (TYPEOF(x) != STRSXP) Rcpp::stop("expected a character vector");
    std::vector<std::string_view> out(static_cast<size_t>(Rf_xlength(x)));
    for (size_t i = 0; i < out.size(); ++i) {
        SEXP s = STRING_ELT(x, static_cast<R_xlen_t>(i));
        r_refuse_bytes(s);
        out[i] = Rf_translateCharUTF8(s);
    }
    return out;
}

// R strings cannot hold a NUL byte, and Rf_mkCharLenCE() raises an R error (a
// longjmp over this frame's C++ destructors) for one, so every string that comes
// out of a file is checked first.
inline bool has_nul(const std::string& s) { return std::memchr(s.data(), 0, s.size()) != nullptr; }

// UTF-8 marked character vector; a string with a NUL byte is a C++ error.
inline Rcpp::CharacterVector utf8_strsxp(const std::vector<std::string>& v) {
    for (const auto& s : v) {
        if (has_nul(s)) Rcpp::stop("a string in the parquet footer contains a NUL byte");
    }
    Rcpp::CharacterVector out(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        SET_STRING_ELT(out, i, r_mk_utf8_char(v[i].data(), static_cast<int>(v[i].size())));
    }
    return out;
}

} // namespace cuplyr

#endif // CUPLYR_IO_COMMON_HPP
