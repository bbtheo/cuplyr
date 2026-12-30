// Decompressing the pages of a parquet file on the host (parquet_host_pages.cpp).
#ifndef CUPLYR_PARQUET_HOST_PAGES_HPP
#define CUPLYR_PARQUET_HOST_PAGES_HPP

#include <cudf/io/datasource.hpp>
#include <cudf/io/parquet_schema.hpp>

#include <sys/stat.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cuplyr {

// The host route can't go on. Not `needed`: read the files without it, from new footers, and libcudf
// says what is wrong with them, if anything is. `needed`: a chunk that libcudf would decompress only
// in part, so its answer would be wrong; the read has to fail.
struct HostPagesError {
    std::string file;
    const char* why;
    bool needed;
};

// Which file a path names, and as of when.
struct FileId {
    bool known = false;
    struct stat st {};
    explicit FileId(const std::string& path) { known = ::stat(path.c_str(), &st) == 0; }
    bool same(const struct stat& o) const {
        const auto at = [](const timespec& a, const timespec& b) { return a.tv_sec == b.tv_sec && a.tv_nsec == b.tv_nsec; };
        return known && st.st_dev == o.st_dev && st.st_ino == o.st_ino && st.st_size == o.st_size &&
               at(st.st_mtim, o.st_mtim) && at(st.st_ctim, o.st_ctim);
    }
};

// A condition of the read's filter: `column <op> value` on a whole-number column, in the file's unit.
struct HostBound {
    std::string column;
    std::string op;  // EQUAL, NOT_EQUAL, LESS, LESS_EQUAL, GREATER or GREATER_EQUAL
    int64_t value;
};

enum class HostUse {
    Needed,  // only the chunks libcudf would decompress in part (gzip pages of several members ...)
    Rule,    // those, and the ones estimated to be faster on the host
    All      // every chunk with a codec the host has (tests)
};

// What is read, and how.
struct HostRequest {
    std::vector<std::string> paths;
    std::vector<FileId> ids;           // the paths' files, taken before libcudf opened them
    std::vector<std::string> columns;  // top-level names, the filter's too; empty: all
    std::vector<HostBound> filter;     // conditions that every row read meets
    int64_t num_rows = -1;             // the first so many rows only; below 0: all
    HostUse use = HostUse::Rule;
    bool look_first = false;           // look at every page before libcudf reads: see HostPagesNeeded
    int threads = 0;                   // the most to use; 0: none but the caller's
};

struct HostPages;  // one read's work

// Thrown from the read, or by parquet_host_finish(): a chunk that was left to libcudf is one it would
// decompress in part. The read has to start again with `look_first`. (The look comes after libcudf has
// read the bytes and before it decompresses them: they are in the page cache then, so that a cold file
// isn't waited for twice.)
struct HostPagesNeeded {};

struct HostPlan {
    std::shared_ptr<HostPages> work;  // null: nothing was changed
    bool needed = false;              // some chunk must not go to libcudf as it is
    int64_t row_groups = 0;           // how many row groups were looked at
};

// Turns `sources` and `metas` (libcudf's sources of the files and its parse of their footers) into
// those of a read in which the host decompresses some column chunks. Row groups the filter's statistics
// rule out, and those after `num_rows`, are not looked at. Throws HostPagesError, here or from the read.
HostPlan parquet_host_plan(const HostRequest& req, std::vector<std::unique_ptr<cudf::io::datasource>>& sources,
                           std::vector<cudf::io::parquet::FileMetaData>& metas);

// After the read: looks at the pages if the read didn't come to it.
void parquet_host_finish(const HostPlan& plan);

// How many column chunks the host has decompressed.
int parquet_host_chunks(const HostPlan& plan);

}  // namespace cuplyr

#endif  // CUPLYR_PARQUET_HOST_PAGES_HPP
