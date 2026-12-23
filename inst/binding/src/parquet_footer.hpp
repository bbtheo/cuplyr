// The fail-safe footer pass: which top-level columns of a parquet file have
// statistics that must not be given to libcudf's row-group filter.
#ifndef CUPLYR_PARQUET_FOOTER_HPP
#define CUPLYR_PARQUET_FOOTER_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cuplyr {

// The footer's thrift bytes (FileMetaData, without its length and the magic), or
// false when the file has no footer this can read.
bool read_footer_bytes(const std::string& path, std::string& buf);

struct FooterVerdict {
    bool parsed = false;                 // false: nothing here can be trusted
    std::vector<std::string> untrusted;  // top-level column names, schema order
};

// Walk the thrift FileMetaData in `buf[0, n)`. Never reads outside the buffer
// and never throws: whatever does not parse (a truncated footer, a wrong wire
// type, a count past the end, too deep a nesting) gives parsed = false.
FooterVerdict parquet_footer_verdict(const uint8_t* buf, size_t n);

}  // namespace cuplyr

#endif
