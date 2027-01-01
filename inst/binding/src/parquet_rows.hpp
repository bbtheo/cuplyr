// Which rows of a set of parquet files a read is for, when it isn't all of them (parquet_rows.cpp).
#ifndef CUPLYR_PARQUET_ROWS_HPP
#define CUPLYR_PARQUET_ROWS_HPP

#include "parquet_row_pages.hpp"

#include <cudf/io/parquet_schema.hpp>

#include <Rcpp.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cuplyr {

// The wanted rows over all files: ranges, ascending and apart. And the files that hold them, the first one when there
// are none, with the rows each had a moment ago; what is read has to have as many.
struct WantedRows {
    struct File { size_t path; int64_t start, rows; };
    std::vector<rows::Range> ranges;
    std::vector<File> files;
    int64_t count = 0;  // of rows

    WantedRows() = default;
    explicit WantedRows(SEXP rows);  // list(nrow = of each file, from =, to =) of doubles, 0-based, `to` not included
};

// Takes the row groups without wanted rows out of `metas`, libcudf's parse of the footers of `want.files`. False, and
// nothing is changed, when a file has another number of rows than `want` goes by. `kept` gets the ranges of rows that
// are left.
bool keep_row_groups(std::vector<cudf::io::parquet::FileMetaData>& metas, const WantedRows& want, std::vector<rows::Range>& kept);

}  // namespace cuplyr

#endif  // CUPLYR_PARQUET_ROWS_HPP
