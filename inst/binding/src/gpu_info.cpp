// src/gpu_info.cpp
#include <cuda_runtime.h>

#include <string>

#include <Rcpp.h>

using namespace Rcpp;

namespace {

// Test hook (#76): while nonzero, the device-memory query below reports this
// CUDA error instead of calling cudaMemGetInfo(), the way a device that is
// found but can't be used (exclusive mode, busy, out of memory) does.
int g_query_error = 0;

// A real failure is cleared from CUDA's last-error slot here, for every caller:
// libcudf's CUDF_CHECK_CUDA would otherwise pick it up at its next check
// (cudaGetLastError() resets non-sticky errors; a sticky one stays, and the
// device then reports it again on every query).
cudaError_t query_mem(size_t* free_mem, size_t* total_mem) {
    if (g_query_error != 0) return static_cast<cudaError_t>(g_query_error);
    cudaError_t err = cudaMemGetInfo(free_mem, total_mem);
    if (err != cudaSuccess) cudaGetLastError();
    return err;
}

std::string error_text(cudaError_t err) {
    return std::string(cudaGetErrorName(err)) + ": " + cudaGetErrorString(err);
}

}  // namespace

// Set the injected error code (0 = off); returns the previous code. Internal.
// [[Rcpp::export]]
int gpu_query_error_inject(int code) {
    int previous = g_query_error;
    g_query_error = code;
    return previous;
}

// TRUE when there is a device and its memory can be queried; a device that is
// found but whose memory can't be read counts as no GPU.
// The CUDA version the installed NVIDIA driver supports (1000 * major +
// 10 * minor, 13000 for CUDA 13.0), or 0 when there is no driver or it can't be
// asked. Needs no device. The error is cleared so that libcudf's next check
// does not pick it up.
// [[Rcpp::export]]
int gpu_driver_version() {
    int version = 0;
    if (cudaDriverGetVersion(&version) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return version;
}

// [[Rcpp::export]]
bool gpu_is_available() {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
        return false;
    }
    size_t free_mem = 0, total_mem = 0;
    return query_mem(&free_mem, &total_mem) == cudaSuccess;
}

// [[Rcpp::export]]
List gpu_info() {
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);

    if (err != cudaSuccess || device_count == 0) {
        return List::create(
            Named("available") = false,
            Named("device_count") = 0
        );
    }

    int device_id = 0;
    cudaDeviceProp prop;
    size_t free_mem = 0, total_mem = 0;

    err = cudaGetDevice(&device_id);
    if (err == cudaSuccess) err = cudaGetDeviceProperties(&prop, device_id);
    if (err == cudaSuccess) err = query_mem(&free_mem, &total_mem);
    if (err != cudaSuccess) {
        return List::create(
            Named("available") = false,
            Named("device_count") = device_count,
            Named("error") = error_text(err)
        );
    }

    return List::create(
        Named("available") = true,
        Named("device_count") = device_count,
        Named("device_id") = device_id,
        Named("name") = std::string(prop.name),
        Named("compute_capability") = std::to_string(prop.major) + "." + std::to_string(prop.minor),
        Named("total_memory") = static_cast<double>(total_mem),
        Named("free_memory") = static_cast<double>(free_mem),
        Named("multiprocessors") = prop.multiProcessorCount
    );
}

// c(free_bytes, total_bytes) of the current device, or NA, NA without one.
// cudaMemGetInfo() only: gpu_info()'s cudaGetDeviceProperties() costs most of a
// millisecond, too much for gpu_memory_state(), which a join calls on every
// verb (its size warning).
// [[Rcpp::export]]
NumericVector gpu_mem_info() {
    int device_count = 0;
    size_t free_mem = 0, total_mem = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0 ||
        query_mem(&free_mem, &total_mem) != cudaSuccess) {
        return NumericVector::create(NA_REAL, NA_REAL);
    }
    return NumericVector::create(static_cast<double>(free_mem), static_cast<double>(total_mem));
}
