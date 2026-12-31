// src/gpu_table.hpp
//
// The payload behind every tbl_gpu$ptr. A table is a vector of SHARED, CONST
// columns: a verb that passes a column through unchanged shares it instead of
// copying, so two tables can point at the same device memory.
//
// Ownership rule: a column that is part of a table is immutable. Ops build new
// columns, change them (set_null_mask() etc.) only while they own them as
// std::unique_ptr<cudf::column>, then hand them to make_gpu_table_xptr().
#ifndef CUPLYR_GPU_TABLE_HPP
#define CUPLYR_GPU_TABLE_HPP

#include <Rcpp.h>
#include <cudf/column/column.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <memory>
#include <stdexcept>
#include <vector>

namespace cuplyr {

// A column that is part of a table: a view plus whatever keeps its device
// memory alive. An ordinary column is its own owner; the columns of a
// group_split() chunk share the one packed buffer contiguous_split() allocated
// for that chunk.
class SharedColumn {
public:
    SharedColumn() = default;

    // An owned column becomes its own owner.
    explicit SharedColumn(std::unique_ptr<cudf::column> col) {
        std::shared_ptr<const cudf::column> owned(std::move(col));
        view_ = owned->view();
        owner_ = std::move(owned);
    }

    // A view into memory that `owner` keeps alive.
    SharedColumn(std::shared_ptr<const void> owner, cudf::column_view view)
        : owner_(std::move(owner)), view_(view) {}

    cudf::column_view view() const { return view_; }
    cudf::size_type size() const { return view_.size(); }
    // Lets `col->view()` / `col->size()` read the same for a column and a pointer to one.
    const SharedColumn* operator->() const { return this; }

private:
    std::shared_ptr<const void> owner_;
    cudf::column_view view_;
};

struct GpuTable {
    std::vector<SharedColumn> columns;
    // Set by a closing release scope on a table it created and nobody
    // returned: the columns are dropped, and any later use is an error.
    bool released = false;

    // Non-owning view; valid while this table (or any holder of its columns) lives.
    cudf::table_view view() const {
        std::vector<cudf::column_view> views;
        views.reserve(columns.size());
        for (const auto& c : columns) views.push_back(c.view());
        return cudf::table_view(views);
    }
};

// What the R external pointer holds.
using GpuTablePtr = std::shared_ptr<GpuTable>;

// Release scopes (gpu_scope.cpp). While a GPU step's scope is the
// innermost one, every table make_gpu_table_xptr() creates is recorded in it;
// tables nobody returns are freed when the step's user-level call returns.
void gpu_scope_record(const GpuTablePtr& table);
// The tag every table XPtr carries, so a scope can tell them from other
// external pointers in a returned value.
SEXP gpu_table_xptr_tag();

inline SharedColumn share_column(std::unique_ptr<cudf::column> col) {
    return SharedColumn(std::move(col));
}

// Create an XPtr from shared columns (no copies).
inline Rcpp::XPtr<GpuTablePtr> make_gpu_table_xptr(std::vector<SharedColumn> columns) {
    auto table = std::make_shared<GpuTable>();
    table->columns = std::move(columns);
    gpu_scope_record(table);
    auto* sptr = new GpuTablePtr(std::move(table));
    return Rcpp::XPtr<GpuTablePtr>(sptr, true, gpu_table_xptr_tag());  // true = register destructor
}

// The same in two steps, for code that must not make an R object while it holds device
// memory (r_unwind.hpp): an external pointer without a table, made before any of it (the
// caller protects it), and the table it gets, without an R allocation.
inline SEXP new_gpu_table_xptr() {
    SEXP x = PROTECT(R_MakeExternalPtr(nullptr, gpu_table_xptr_tag(), R_NilValue));
    R_RegisterCFinalizerEx(
        x, Rcpp::finalizer_wrapper<GpuTablePtr, Rcpp::standard_delete_finalizer<GpuTablePtr>>, FALSE);
    UNPROTECT(1);
    return x;
}
inline void set_gpu_table(SEXP xptr, std::vector<SharedColumn> columns) {
    auto table = std::make_shared<GpuTable>();
    table->columns = std::move(columns);
    gpu_scope_record(table);
    R_SetExternalPtrAddr(xptr, new GpuTablePtr(std::move(table)));
}

// Create an XPtr from a freshly built table: its columns become shared.
inline Rcpp::XPtr<GpuTablePtr> make_gpu_table_xptr(std::unique_ptr<cudf::table> tbl) {
    std::vector<std::unique_ptr<cudf::column>> released = tbl->release();
    std::vector<SharedColumn> columns;
    columns.reserve(released.size());
    for (auto& c : released) columns.push_back(share_column(std::move(c)));
    return make_gpu_table_xptr(std::move(columns));
}

// Create an XPtr to a table of one column.
inline Rcpp::XPtr<GpuTablePtr> make_gpu_column_xptr(std::unique_ptr<cudf::column> col) {
    std::vector<SharedColumn> columns;
    columns.push_back(share_column(std::move(col)));
    return make_gpu_table_xptr(std::move(columns));
}

// A table whose external pointer has a NULL address: what readRDS(), load() and
// unserialize() leave of a tbl_gpu, since GPU memory is not serialized. Its own type
// so that R can tell it from other errors: Rcpp classes the condition by the
// demangled type name, `cuplyr::TableGoneError`.
class TableGoneError : public std::runtime_error {
public:
    TableGoneError() : std::runtime_error("GPU table pointer is NULL") {}
};

// The table behind an XPtr; an error when it is NULL or was released.
inline const GpuTable& get_gpu_table(const Rcpp::XPtr<GpuTablePtr>& xptr) {
    if (!xptr) {
        throw TableGoneError();
    }
    if (!(*xptr)) {
        Rcpp::stop("GPU table pointer is NULL");
    }
    if ((*xptr)->released) {
        Rcpp::stop("GPU table was released: it was an intermediate of a finished operation and is no longer valid");
    }
    return **xptr;
}

// Extract table_view from XPtr (non-owning view)
inline cudf::table_view get_table_view(Rcpp::XPtr<GpuTablePtr> xptr) {
    return get_gpu_table(xptr).view();
}

// The table behind an external pointer, reached through its address: no Rcpp::XPtr (a
// preserved object) and no copy of the shared_ptr, for code that makes R objects while
// it holds the table and so can leave by an R error (the collect routes, see
// transfer_io.cpp). The caller keeps the SEXP alive, as a .Call argument does. The
// same errors as get_gpu_table().
inline const GpuTable& get_gpu_table_raw(SEXP xptr) {
    if (TYPEOF(xptr) != EXTPTRSXP) {
        throw Rcpp::not_compatible("Expecting an external pointer: [type=%s].",
                                   Rf_type2char(TYPEOF(xptr)));
    }
    const GpuTablePtr* p = static_cast<const GpuTablePtr*>(R_ExternalPtrAddr(xptr));
    if (p == nullptr) {
        throw TableGoneError();
    }
    if (!*p) {
        Rcpp::stop("GPU table pointer is NULL");
    }
    if ((*p)->released) {
        Rcpp::stop("GPU table was released: it was an intermediate of a finished operation and is no longer valid");
    }
    return **p;
}

inline cudf::table_view get_table_view_raw(SEXP xptr) {
    return get_gpu_table_raw(xptr).view();
}

// The shared owner of input column `i`, to put into a result table.
inline SharedColumn get_shared_column(Rcpp::XPtr<GpuTablePtr> xptr, int i) {
    const auto& cols = get_gpu_table(xptr).columns;
    if (i < 0 || static_cast<size_t>(i) >= cols.size()) {
        Rcpp::stop("Column index out of bounds: %d", i);
    }
    return cols[i];
}

// A new table that shares every column of `xptr`'s (no copies).
inline Rcpp::XPtr<GpuTablePtr> share_table(Rcpp::XPtr<GpuTablePtr> xptr) {
    return make_gpu_table_xptr(get_gpu_table(xptr).columns);
}

// A new table that shares every column of `xptr`'s but column `i`, which is `col`.
inline Rcpp::XPtr<GpuTablePtr> replace_column(Rcpp::XPtr<GpuTablePtr> xptr, int i,
                                              std::unique_ptr<cudf::column> col) {
    std::vector<SharedColumn> columns = get_gpu_table(xptr).columns;
    columns[i] = share_column(std::move(col));
    return make_gpu_table_xptr(std::move(columns));
}

} // namespace cuplyr

#endif // CUPLYR_GPU_TABLE_HPP
