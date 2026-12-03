// src/parquet_footer.hpp
//
// The fail-safe footer pass (#33): which top-level columns of a parquet file
// have statistics that must not be given to libcudf's row-group filter.
#ifndef CUPLYR_PARQUET_FOOTER_HPP
#define CUPLYR_PARQUET_FOOTER_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cuplyr {

// What the footer says of a top-level BYTE_ARRAY column's bytes of characters
// in each row group, for the memory estimate of a streamed read (#9): `lo` a
// lower bound, `hi` a guess at the most the decoded column can take (the two
// are equal when the footer knows the size: the writer's unencoded byte count,
// or a column with no dictionary). -1: unknown.
struct StringSizes {
    std::string name;
    std::vector<double> lo, hi;  // one per row group
};

struct FooterVerdict {
    bool parsed = false;                 // false: nothing here can be trusted
    std::vector<std::string> untrusted;  // top-level column names, schema order
    std::vector<StringSizes> strings;    // top-level BYTE_ARRAY columns, schema order
};

// Walk the thrift FileMetaData in `buf[0, n)`. Never reads outside the buffer
// and never throws: whatever does not parse (a truncated footer, a wrong wire
// type, a count past the end, too deep a nesting) gives parsed = false.
FooterVerdict parquet_footer_verdict(const uint8_t* buf, size_t n);

}  // namespace cuplyr

#endif
