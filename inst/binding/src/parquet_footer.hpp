// The fail-safe footer pass: which top-level columns of a parquet file have
// statistics that must not be given to libcudf's row-group filter.
#ifndef CUPLYR_PARQUET_FOOTER_HPP
#define CUPLYR_PARQUET_FOOTER_HPP

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cuplyr {

// The footer's thrift bytes (FileMetaData, without its length and the magic), or
// false when the file has no footer this can read.
bool read_footer_bytes(const std::string& path, std::string& buf);

// The longest footer cuplyr walks itself; a longer one is left to libcudf (`known` false).
constexpr size_t kMaxWalkedFooter = size_t(64) << 20;

struct FooterVerdict {
    bool parsed = false;                 // false: nothing here can be trusted
    std::vector<std::string> untrusted;  // top-level column names, schema order
};

// Walk the thrift FileMetaData in `buf[0, n)`. Never reads outside the buffer
// and never throws: whatever does not parse (a truncated footer, a wrong wire
// type, a count past the end, too deep a nesting) gives parsed = false.
FooterVerdict parquet_footer_verdict(const uint8_t* buf, size_t n);

// What a footer says of its table: the top-level columns with the type libcudf's reader
// gives them, the row count, the key-values R reads (ARROW:schema and cuplyr.*).
// `known` is false for a file the walk does not fully understand (a nested column, an
// annotation or a wire type it has no rule for, row counts that disagree): ask libcudf.
struct FooterInfo {
    bool regular = false;  // parquet_open_footer(): the path is a regular file that opened
    bool known = false;
    double nrow = 0;
    int row_groups = 0;
    uint64_t index_from = 0, index_to = 0;  // the page index in the file; equal: none
    std::vector<std::string> names, types;
    std::vector<std::pair<std::string, std::string>> kv;
    FooterVerdict verdict;
};
FooterInfo parquet_footer_info(const uint8_t* buf, size_t n, uint64_t file_size);

// Open `path` and walk its footer, with one or two reads and no libcudf call. Safe to call
// from several threads: plain C++ only, nothing thrown.
FooterInfo parquet_open_footer(const std::string& path);

// The same with where the pages are: the rows of each row group, and its column chunks, one per column in the order
// of `names`. Filled when the walk knows the file. Not counted among the walks.
struct FooterChunk {
    int64_t at = 0, data_at = 0;    // file offsets: of the chunk, of its first data page
    int64_t len = 0, unc = 0;       // its bytes in the file and uncompressed
    int64_t values = 0;
    int64_t type = -1, codec = -1;  // as the format numbers them
    int64_t pages = 0;              // its data pages; 0: the footer doesn't say
    bool optional = false;          // can the column hold nulls?
    bool here = false;              // it lies in this file, by its numbers
    bool operator==(const FooterChunk&) const = default;
};
struct FooterPlaces {
    std::vector<int64_t> rows;
    std::vector<FooterChunk> chunks;  // row group by row group
    bool operator==(const FooterPlaces&) const = default;
};
FooterInfo parquet_open_footer(const std::string& path, FooterPlaces& places);

// A walked footer, for a second look at the same file a moment later (a run checks its files, then goes for rows by their
// position). It may tell that the rows aren't worth the while, but nothing is read by it before parquet_footer_still().
struct WalkedFooter {
    uint64_t file_size = 0;
    std::string bytes;  // empty: a long footer, of which only the walk is kept
    FooterInfo info;    // (without `kv`; `known` false: nothing is kept)
    FooterPlaces places;
};
// parquet_open_footer(path) that keeps its walk in `keep`. `keep.info` is left to the caller, who has it as the answer.
FooterInfo parquet_open_footer(const std::string& path, WalkedFooter& keep);
// Reads the footer of `path` again: does it still say what was walked? Yes if the file's size and every byte of the footer
// are what they were; for a long one, if another walk gives the same rows, columns and places.
bool parquet_footer_still(const std::string& path, const WalkedFooter& walked);

// How often the reader did what the tests count (parquet_footer_counts() in R). Counted
// where it happens; atomic because the walk runs in threads.
struct ParquetCounts {
    // footers walked by parquet_open_footer(): the walks of an open and of a run's check of its
    // files (not the walk FooterSource makes to find a page index)
    std::atomic<uint64_t> walk{0};
    std::atomic<uint64_t> libcudf_footer{0};  // footers parsed by libcudf
    std::atomic<uint64_t> probe_read{0};      // zero-row reads
    std::atomic<uint64_t> int_min_reduce{0};  // device reductions of the INT_MIN check
    std::atomic<uint64_t> page_index_only{0}; // reads that got a file's page index alone
    std::atomic<uint64_t> rule_header{0};     // page headers read to choose between host and GPU
    std::atomic<uint64_t> read_ahead{0};      // column chunks of cold files asked for ahead of the read (by position: runs of
                                              // chunks that touch, and page headers)
    std::atomic<uint64_t> pages_stopped{0};   // pages at which rows by position turned out to be more work than their row groups
    std::atomic<uint64_t> rows_header{0};     // page headers read to choose between the pages and the row groups of such rows
};
ParquetCounts& parquet_counts();

}  // namespace cuplyr

#endif
