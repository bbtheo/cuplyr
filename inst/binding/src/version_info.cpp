// src/version_info.cpp
//
// What this binding was compiled against, read from headers at compile time:
// the libcudf and RMM versions, the CUDA runtime ("13.3") and the R version
// ("4.6.1"). Needs no GPU (and no CUDA call), so it works on the machines
// diagnostics() is most useful on. The loader (R/binding.R) compares the CUDA
// runtime with the driver and the R version with the session's.
// Each header is optional (configure only warns when the cudf one is missing):
// without it that entry is NA instead of a compile error.
#if defined(__has_include)
#  if __has_include(<cudf/version_config.hpp>)
#    include <cudf/version_config.hpp>
#    define CUPLYR_HAVE_CUDF_VERSION 1
#  endif
#  if __has_include(<rmm/version_config.hpp>)
#    include <rmm/version_config.hpp>
#    define CUPLYR_HAVE_RMM_VERSION 1
#  endif
#endif

#include <cstdio>

#include <cuda_runtime_api.h>

#include <Rcpp.h>
#include <Rversion.h>

// "MAJOR.MM.PATCH" with the minor zero-padded to two digits, as RAPIDS writes
// it (26.02.0, not 26.2.0) and as configure formats it.
// ([[maybe_unused]]: without either header nothing calls it, and -Wall would
// say so.)
[[maybe_unused]] static std::string format_version(int major, int minor, int patch) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%d.%02d.%d", major, minor, patch);
    return buf;
}

// [[Rcpp::export]]
Rcpp::CharacterVector cuplyr_build_versions() {
    Rcpp::CharacterVector out = Rcpp::CharacterVector::create(
        Rcpp::Named("libcudf") = NA_STRING,
        Rcpp::Named("rmm") = NA_STRING,
        Rcpp::Named("cuda_runtime") = NA_STRING,
        Rcpp::Named("r") = NA_STRING);
#ifdef CUPLYR_HAVE_CUDF_VERSION
    out["libcudf"] =
        format_version(CUDF_VERSION_MAJOR, CUDF_VERSION_MINOR, CUDF_VERSION_PATCH);
#endif
#ifdef CUPLYR_HAVE_RMM_VERSION
    out["rmm"] =
        format_version(RMM_VERSION_MAJOR, RMM_VERSION_MINOR, RMM_VERSION_PATCH);
#endif
    // CUDART_VERSION is 1000 * major + 10 * minor
    out["cuda_runtime"] = std::to_string(CUDART_VERSION / 1000) + "." +
                          std::to_string((CUDART_VERSION % 1000) / 10);
    out["r"] = std::string(R_MAJOR) + "." + R_MINOR;
    return out;
}
