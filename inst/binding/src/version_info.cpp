// What this binding was compiled against, read from headers at compile time, so
// it needs no GPU and no CUDA call. The loader (R/binding.R) compares the CUDA
// runtime with the driver and the R version with the session's. configure only
// warns when the cudf header is missing: that entry is then NA.
#if __has_include(<cudf/version_config.hpp>)
#include <cudf/version_config.hpp>
#define CUPLYR_HAVE_CUDF_VERSION 1
#endif
#include <rmm/version_config.hpp>

#include <cstdio>

#include <cuda_runtime_api.h>

#include <Rcpp.h>
#include <Rversion.h>

// The hash of the binding's sources (inst/binding-source.sha256), defined in the generated
// source_hash.cpp, which the hash leaves out. The loader compares it with the package's
// own record, so a binding built from other sources is refused.
extern const char cuplyr_source_sha256[];

// "MAJOR.MM.PATCH" with the minor zero-padded to two digits, as RAPIDS writes
// it (26.02.0, not 26.2.0) and as configure formats it.
static std::string format_version(int major, int minor, int patch) {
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
        Rcpp::Named("r") = NA_STRING,
        Rcpp::Named("source_sha256") = NA_STRING);
#ifdef CUPLYR_HAVE_CUDF_VERSION
    out["libcudf"] =
        format_version(CUDF_VERSION_MAJOR, CUDF_VERSION_MINOR, CUDF_VERSION_PATCH);
#endif
    out["rmm"] = format_version(RMM_VERSION_MAJOR, RMM_VERSION_MINOR, RMM_VERSION_PATCH);
    // CUDART_VERSION is 1000 * major + 10 * minor
    out["cuda_runtime"] = std::to_string(CUDART_VERSION / 1000) + "." +
                          std::to_string((CUDART_VERSION % 1000) / 10);
    out["r"] = std::string(R_MAJOR) + "." + R_MINOR;
    out["source_sha256"] = std::string(cuplyr_source_sha256);
    return out;
}
