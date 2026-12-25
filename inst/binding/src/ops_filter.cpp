// filter()'s CPU-evaluated predicates (filter_eval_mask(), R/filter.R): one
// TRUE/FALSE for every row, or a logical vector applied as a mask. A predicate
// the expression IR understands goes through gpu_filter_expr() (ops_expr.cpp).
#include "cuplyr_compat.hpp"
#include "gpu_table.hpp"
#include "cuda_utils.hpp"

#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>

#include <vector>

#include <Rcpp.h>

using namespace Rcpp;

// [[Rcpp::export]]
SEXP gpu_filter_bool(SEXP xptr, bool keep_all) {
    using namespace cuplyr;

    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    cudf::table_view view = get_table_view(ptr);
    if (keep_all) {
        return xptr;
    }
    return make_gpu_table_xptr(cudf::empty_like(view));
}

// [[Rcpp::export]]
SEXP gpu_filter_mask(SEXP xptr, LogicalVector mask) {
    using namespace cuplyr;

    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    cudf::table_view view = get_table_view(ptr);

    cudf::size_type n = view.num_rows();
    if (mask.size() != n) {
        Rcpp::stop("Mask length (%d) must match table rows (%d)", mask.size(), n);
    }

    std::vector<int8_t> values(n);
    std::vector<uint8_t> validity(cudf::bitmask_allocation_size_bytes(n), 0xFF);
    cudf::size_type null_count = 0;
    for (cudf::size_type i = 0; i < n; ++i) {
        if (LogicalVector::is_na(mask[i])) {
            values[i] = 0;
            validity[i / 8] &= ~(1 << (i % 8));
            null_count++;
        } else {
            values[i] = mask[i] ? 1 : 0;
        }
    }

    auto stream = cudf::get_default_stream();
    auto mr = rmm::mr::get_current_device_resource_ref();
    rmm::device_buffer data(n * sizeof(int8_t), stream, mr);
    if (n > 0) {
        check_cuda(cudaMemcpy(data.data(), values.data(), n * sizeof(int8_t), cudaMemcpyHostToDevice),
                   "gpu_filter_mask memcpy");
    }
    rmm::device_buffer null_mask;
    if (null_count > 0) {
        null_mask = rmm::device_buffer(validity.data(), validity.size(), stream, mr);
    }
    cudf::column mask_col(cudf::data_type{cudf::type_id::BOOL8}, n, std::move(data),
                          std::move(null_mask), null_count);
    return make_gpu_table_xptr(cuplyr::apply_retention_mask(view, mask_col.view()));
}
