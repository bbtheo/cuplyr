// Decompressing the pages of a parquet file on the host (parquet_host_pages.cpp).
#ifndef CUPLYR_PARQUET_HOST_PAGES_HPP
#define CUPLYR_PARQUET_HOST_PAGES_HPP

#include <cudf/io/datasource.hpp>
#include <cudf/io/parquet_schema.hpp>

#include <sys/stat.h>

#include <compare>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace cuplyr {

// The host route can't go on. Not `needed`: read the files without it, from new footers, and libcudf
// says what is wrong with them, if anything is. `needed`: a chunk that libcudf would decompress only
// in part, or may, so its answer would be wrong; the read has to fail.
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

// A column chunk of the read, by its place in the footers.
struct HostChunkId {
    size_t file = 0, group = 0, column = 0;
    auto operator<=>(const HostChunkId&) const = default;
};

// A condition of the read's filter, `column <op> value`, on a whole-number column and in the file's unit.
struct HostBound {
    std::string column, op;  // EQUAL, NOT_EQUAL, LESS, LESS_EQUAL, GREATER or GREATER_EQUAL
    int64_t value;
};

enum class HostUse {
    Alone,   // none: every chunk is libcudf's. One it would decompress in part is an error.
    Needed,  // only the chunks libcudf would decompress in part (gzip pages of several members ...), or refuse without
             // a reason (BYTE_STREAM_SPLIT pages without a value)
    Rule,    // those, and the ones estimated to be faster on the host
    All,     // every chunk with a codec the host has, as it is (tests)
    Rewrite  // as All, and every chunk of text that can be is rewritten (tests)
};

// What is read, and how.
struct HostRequest {
    std::vector<std::string> paths;
    std::vector<FileId> ids;           // the paths' files, taken before libcudf opened them
    std::vector<std::string> columns;  // top-level names, the filter's too; empty: all
    std::vector<HostBound> filter;     // what every row that is read has to meet
    int64_t rows = std::numeric_limits<int64_t>::max();  // only the first ones, over all files
    std::vector<HostChunkId> several;  // the chunks libcudf would decompress in part, as far as known
    HostUse use = HostUse::Rule;
    int threads = 0;                   // the most to use; 0: none but the caller's
};

// Thrown from the read: chunks that were left to libcudf and that it would decompress in part. The read has
// to start again, with them in HostRequest::several. (They are found while their bytes are on the way to the
// GPU, before libcudf decompresses anything.)
struct HostPagesNeeded {
    std::vector<HostChunkId> chunks;
};

struct HostPages;  // one read's work

struct HostPlan {
    std::shared_ptr<HostPages> work;  // null: nothing was changed, and nothing is to be said of an error
    bool taken = false;               // some chunk is made on the host
};

// Turns `sources` and `metas` (libcudf's sources of the files and its parse of their footers) into
// those of a read in which the host decompresses some column chunks. Only the chunks libcudf then asks for
// are read. Throws HostPagesError, here or from the read. The plan has to outlive the read.
HostPlan parquet_host_plan(const HostRequest& req, std::vector<std::unique_ptr<cudf::io::datasource>>& sources,
                           std::vector<cudf::io::parquet::FileMetaData>& metas);

// After a read that failed on a BYTE_STREAM_SPLIT page without a value: the columns that have one (or seem to), among the
// chunks whose codec the host doesn't have. Not before the read's sources are gone.
std::vector<std::string> parquet_split_columns(const HostPlan& plan);

// How many column chunks the host has made, and how many of them were text that it rewrote.
struct HostDone { int chunks = 0, text = 0; };
HostDone parquet_host_done(const HostPlan& plan);

// The pinned memory kept between reads, in bytes; freeing it returns what there was.
size_t parquet_host_pinned();
size_t parquet_host_release();

// For the tests: lets every pinned allocation, every start of a thread or every open() of a file fail.
// Frees the pinned memory and returns the old setting.
enum class HostSimulate { None, Pinned, Threads, Open };
HostSimulate parquet_host_simulate(HostSimulate what);

}  // namespace cuplyr

#endif  // CUPLYR_PARQUET_HOST_PAGES_HPP
