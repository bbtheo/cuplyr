// Rows of parquet files by position: head(), tail() and slice() directly on a scan (R/parquet-rows.R).
//
// libcudf reads and decompresses whole column chunks whatever its row limit says. A page stands on its own, so
// gpu_parquet_read_pages() finds the pages that hold the wanted rows, decodes them on the host
// (parquet_row_pages.hpp) and uploads those rows. It answers NULL when the row groups are estimated to be read
// faster than that, and for whatever it doesn't know or doesn't believe. Then gpu_parquet_read() (io_parquet.cpp)
// reads the row groups that hold the rows, for which keep_row_groups() takes the others out of the footers. No error
// is worded here: that read has its own for what is wrong with a file. Only a lack of memory is one here too, so
// that wrap_gpu_call() can free some and try again.

#include "parquet_rows.hpp"

#include "cuplyr_compat.hpp"
#include "gpu_table.hpp"
#include "io_common.hpp"
#include "ops_common.hpp"
#include "parquet_footer.hpp"
#include "parquet_host_work.hpp"
#include "r_strings.hpp"
#include "r_unwind.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <rmm/device_buffer.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

using Rcpp::NumericVector;

namespace cuplyr {

using rows::Range;

WantedRows::WantedRows(SEXP x) {
    if (TYPEOF(x) != VECSXP || Rf_xlength(x) != 3) Rcpp::stop("parquet rows: list(nrow, from, to) expected");
    for (int k = 0; k < 3; ++k) {
        if (TYPEOF(VECTOR_ELT(x, k)) != REALSXP) Rcpp::stop("parquet rows: doubles expected");
    }
    SEXP nrow = VECTOR_ELT(x, 0), from = VECTOR_ELT(x, 1), to = VECTOR_ELT(x, 2);
    const size_t n = size_t(Rf_xlength(from)), n_files = size_t(Rf_xlength(nrow));
    if (size_t(Rf_xlength(to)) != n || n_files == 0) Rcpp::stop("parquet rows: `from` and `to` differ in length");
    ranges.reserve(n);
    const double *const a = REAL(from), *const b = REAL(to);
    for (size_t i = 0; i < n; ++i) {
        const Range r{int64_t(a[i]), int64_t(b[i])};
        if (r.from < (i ? ranges.back().to : 0) || r.to <= r.from) Rcpp::stop("parquet rows: ranges out of order");
        ranges.push_back(r);
        count += r.to - r.from;
    }
    int64_t start = 0;
    size_t at = 0;
    for (size_t i = 0; i < n_files; ++i) {
        const int64_t rows = int64_t(REAL(nrow)[i]), end = start + rows;
        if (at < n && ranges[at].from < end) files.push_back({i, start, rows});
        while (at < n && ranges[at].to <= end) ++at;
        start = end;
    }
    if (at < n) Rcpp::stop("parquet rows: a range past the last row");
    if (files.empty()) files.push_back({0, 0, int64_t(REAL(nrow)[0])});
}

bool keep_row_groups(std::vector<cudf::io::parquet::FileMetaData>& metas, const WantedRows& want, std::vector<Range>& kept) {
    kept.clear();
    if (metas.size() != want.files.size()) return false;
    for (size_t i = 0; i < metas.size(); ++i) {
        int64_t rows = 0;
        for (const auto& rg : metas[i].row_groups) {
            if (rg.num_rows < 0 || rg.num_rows > want.files[i].rows - rows) return false;
            rows += rg.num_rows;
        }
        if (rows != want.files[i].rows || metas[i].num_rows != rows) return false;
    }
    size_t at = 0;
    for (size_t i = 0; i < metas.size(); ++i) {
        auto& groups = metas[i].row_groups;
        int64_t row = want.files[i].start, left = 0;
        size_t out = 0;
        for (size_t g = 0; g < groups.size(); ++g) {
            const int64_t from = row, n = groups[g].num_rows;
            row += n;
            while (at < want.ranges.size() && want.ranges[at].to <= from) ++at;
            if (n == 0 || at == want.ranges.size() || want.ranges[at].from >= row) continue;
            if (!kept.empty() && kept.back().to == from) kept.back().to = row;
            else kept.push_back({from, row});
            left += n;
            if (out != g) groups[out] = std::move(groups[g]);
            ++out;
        }
        groups.erase(groups.begin() + std::ptrdiff_t(out), groups.end());
        metas[i].num_rows = left;
    }
    return true;
}

namespace {

using namespace host;

// Not here: the caller reads the row groups.
struct NotHere {};

// ---------------------------------------------------------------- what is read

// The wanted rows of a row group, and where they begin among all wanted ones.
struct Group {
    size_t file, chunks;  // the first of its chunks in the footer's
    int64_t rows;
    std::vector<Range> ranges;
    size_t out = 0, count = 0;
};

struct Column {
    rows::Kind kind;
    size_t at = 0;                             // among the file's columns
    double n_levels = 0;                       // (factors)
    std::unique_ptr<rows::Levels> levels;      // (factors)
    std::unique_ptr<uint8_t[]> values, valid;  // (not cleared: the threads that fill them touch them first)
    size_t nulls = 0, chars = 0;
};

// A column chunk that holds wanted rows.
struct Task {
    const FooterChunk* chunk;
    const Group* group;
    Column* column;
    double pages;        // data pages, about; 0: the footer doesn't say
    double dict;         // bytes of the dictionary, uncompressed, about; 0: none, or the footer doesn't name it
    double ms = 0;       // estimated, on one thread
    bool whole = false;  // is it read in one go, or page by page?
    rows::Out out;
};

// ---------------------------------------------------------------- what it costs

constexpr size_t kWholeChunk = size_t(128) << 10;  // a chunk of no more bytes is read in one go anyway

// Snappy data is a stretch of new bytes and a copy of earlier ones by turns. Such a pair takes a while (5 ns on the host, 37 on
// one thread of the GPU), however few bytes it copies. This is the most pairs there can be for a byte of the page, about, by how
// small it got: a pair saves a byte or more, it takes some 5 bytes itself, and there was never more than one for 8 bytes, which
// is what numbers whose first bytes repeat have. (Counted in the pages of 30 files.)
double snappy_pairs(const FooterChunk& c) {
    const double ratio = double(c.len) / double(c.unc);
    return std::max(0.0, std::min({0.125, 1 - ratio, ratio / 5}));
}
// What the pages take, in ms on one thread: by page, and by MB of it decompressed.
struct PageCost { double each, mb; };
PageCost page_cost(const FooterChunk& c) {
    switch (Compression(c.codec)) {
    case Compression::SNAPPY: return {0, 0.05 + 5 * snappy_pairs(c)};
    case Compression::GZIP: return {0.0007, 2.5};
    case Compression::ZSTD: return {0.001, 0.7};
    default: return {0, 0.05};
    }
}
// The rest: a chunk; a page header, and an MB read, from memory or from a disk; a row of a page that is read (its level; its
// index or its length too), a range of them, and a row that is made; and to find a string among the levels of a factor.
constexpr double kChunkMs = 0.0025, kHeaderMs = 0.001, kColdHeaderMs = 0.1, kReadMB = 0.1, kColdMB = 0.25;
constexpr double kRowMs = 0.6e-6, kCodedRowMs = 1.6e-6, kRangeMs = 1.5e-5, kMadeMs = 1.5e-6, kMadeTextMs = 5e-6,
                 kFindMs = 2.8e-5;
// All of it: at least this, and by column; what another thread adds to the first (on a slower core, as many computers have
// them); the upload, by MB.
constexpr double kPagesMs = 0.4, kPagesColumnMs = 0.001, kHelper = 0.85, kSendMB = 0.15;
// The table in which a factor's strings are looked up, by how much longer it takes than what the GPU makes of the levels. Up to
// kFewLevels that is nothing. (rows::Levels takes 1.5e-5 to 3e-5 ms for a level in all, so this is on the safe side: the row
// groups are read from about 100,000 levels on, where the pages would do for a few more.)
constexpr double kLevelMs = 5e-5, kFewLevels = 15000;
double levels_ms(const std::vector<Column>& cols) {
    double ms = 0;
    for (const Column& c : cols) ms += kLevelMs * std::max(0.0, c.n_levels - kFewLevels);
    return ms;
}

// A page with so many bytes and rows, or a dictionary of so many strings. (All strings of a factor are looked up, whichever
// rows are wanted: those of the dictionary, or those of the page where there is none.)
double page_ms(const Task& t, double bytes, double rows, double strings) {
    const Column& c = *t.column;
    const PageCost cost = page_cost(*t.chunk);
    const bool coded = t.dict > 0;
    const double finds = c.kind.make == rows::Make::Factor ? strings + (coded ? 0 : rows) : 0;
    return cost.each + cost.mb * bytes / 1e6 + (coded || c.kind.physical == rows::kBytes ? kCodedRowMs : kRowMs) * rows + kFindMs * finds;
}

// Sets a chunk's `ms` and `whole`, by its data pages (about equally large) that hold wanted rows.
void estimate(Task& t, bool cold) {
    const FooterChunk& c = *t.chunk;
    const double dict = t.dict, data = double(c.unc) - dict;
    const double pages = std::max(1.0, t.pages), rows = std::max(1.0, double(t.group->rows) / pages);
    const auto& ranges = t.group->ranges;
    double hit = 0, last = -1;
    for (auto r = ranges.begin(); r != ranges.end();) {
        const double from = std::max(std::floor(double(r->from) / rows), last + 1);
        last = std::max(std::floor(double(r->to - 1) / rows), from);
        hit += last - from + 1;
        // (those that end in this page add none: there may be thousands of them)
        r = std::partition_point(r, ranges.end(), [end = (last + 1) * rows](const Range& x) { return double(x.to) <= end; });
    }
    hit = std::min(hit, pages);
    const double headers = (cold ? kColdHeaderMs : kHeaderMs) * (last + 1), mb = (cold ? kColdMB : kReadMB) * double(c.len) / 1e6;
    const double whole = mb + (cold ? kColdHeaderMs / 20 : 0), apart = headers + mb * (dict + data * hit / pages) / double(c.unc);
    t.whole = whole <= apart || size_t(c.len) <= kWholeChunk;
    t.ms = kChunkMs + (t.whole ? whole : apart) + kRangeMs * double(t.group->ranges.size()) +
           page_ms(t, dict, 0, std::min(t.column->n_levels, dict / 8)) + hit * page_ms(t, data / pages, rows, 0) +
           (t.column->kind.make == rows::Make::Text ? kMadeTextMs : kMadeMs) * double(t.group->count);
}

// What the read of the same row groups takes, rather less than more: a base; the chunks of the footers, and of those row
// groups; columns; files; by codec an MB in the file and one of what it holds; a row of a factor of many strings, for the
// string of each row is looked up among the levels (a part of the time from a dictionary of 0.1 MB on, all of it from 0.3 MB).
// And what a single thread of the GPU goes through, of which only the longest counts: a page to decompress (by its pairs in
// snappy, else by its MB; at most the time in which the host's `threads` would do them all); the most indices of text in a page; the largest
// dictionary of text; the strings of a page that has them itself. Instead of the last two the host may rewrite all such chunks
// (parquet_host_pages.cpp). Its time doesn't differ much from one computer to the next, and a slower GPU than the one this was
// fitted on (an RTX 5070) makes it too little, so that row groups are read where the pages were a bit faster.
double groups_ms(const std::vector<Task>& tasks, size_t n_cols, size_t n_files, size_t footer_chunks, int threads, bool cold) {
    double ms = 1.2 + 0.0005 * double(footer_chunks + tasks.size()) + 0.006 * double(n_cols) + 0.02 * double(n_files);
    double page = 0, host = 0, host_page = 0, indices = 0, dict = 0, rewrite_coded = 0, strings = 0, chars = 0, rewrite = 0;
    for (const Task& t : tasks) {
        const FooterChunk& c = *t.chunk;
        const bool text = t.column->kind.physical == rows::kBytes, coded = t.dict > 0;
        const double mb = double(c.unc) / 1e6, packed = double(c.len) / 1e6;
        const double each = t.pages > 0 ? 1 / t.pages : 0;  // (0: not known, so they may be small)
        double one = 0;
        switch (Compression(c.codec)) {
        case Compression::SNAPPY: ms += 0.1 * packed + 0.02 * mb, one = std::min(4.5, 37 * snappy_pairs(c) * mb * each); break;
        case Compression::ZSTD: ms += 0.1 * packed + 0.07 * mb, one = std::min(4.5, 4.5 * mb * each); break;
        case Compression::GZIP: ms += 0.8 * mb, one = std::min(1.8, 1.5 * mb * each); break;
        default: ms += 0.12 * mb;
        }
        const double anew = 0.13 * mb + 2.6e-6 * double(c.values);  // (with its decompression)
        const double dict_mb = t.dict / 1e6;
        if (t.column->kind.make == rows::Make::Factor) {
            ms += 1.2e-6 * double(c.values) * (coded ? std::clamp((dict_mb - 0.1) / 0.2, 0.0, 1.0) : 1);
        }
        if (text && !coded) {
            strings = std::max(strings, 7e-5 * double(c.values) * each), chars += 0.08 * mb, rewrite += anew;
        } else {
            page = std::max(page, one);
            const double unpack = page_cost(c).mb * mb;
            host += unpack, host_page = std::max(host_page, unpack * each);
        }
        if (text && coded && t.pages > 0) {
            indices = std::max(indices, 1.6e-5 * double(c.values) * each);
            dict = std::max(dict, 7 * dict_mb), rewrite_coded += anew / 2;
        }
        if (cold) ms += 0.1 * packed;  // (the disk works beside it)
    }
    page = std::min(page, std::max(host_page, host / (1 + kHelper * (threads - 1))));  // (a thread takes a page at least)
    return ms + page + indices + std::min(dict, rewrite_coded) + std::min(strings + chars, rewrite);
}

// ---------------------------------------------------------------- reading a chunk

// The bytes of a chunk for rows::read_chunk().
class Source {
public:
    struct Hand {  // what a thread keeps from chunk to chunk
        Reader reader;
        Buffer whole, in, raw, dict_in, dict_raw;
        rows::Scratch scratch;
    };
    // `spent`: the work of all threads so far, by the estimate's measure but with the sizes that the page headers say. Past
    // `most` it isn't worth it.
    Source(Hand& h, const File& f, const Task& t, std::atomic<double>& spent, double most)
        : h_(h), file_(f), task_(t), codec_(Compression(t.chunk->codec)), spent_(spent), most_(most),
          window_(h.reader, f, size_t(t.chunk->at + t.chunk->len)) {
        if (!t.whole) return;
        const FooterChunk& c = *t.chunk;
        whole_ = h.whole.need(size_t(c.len) + rows::kSlack);
        h.reader.read(f, size_t(c.at), size_t(c.len), h.whole.p.get());
        from_ = size_t(c.at);
    }
    size_t header(size_t at, Page& pg) {
        if (!whole_) return header_at(window_, at, pg);
        try {
            return parse_page_header(whole_ + (at - from_), window_.end - at, pg);
        } catch (const PageHeaderShort&) {
            throw PageError{"a page header runs past its column chunk"};
        }
    }
    const uint8_t* dictionary(const Page& pg) {
        const uint8_t* in = nullptr;
        return page(pg, in, h_.dict_in, h_.dict_raw);
    }
    const uint8_t* data(const Page& pg, const uint8_t*& in) { return page(pg, in, h_.in, h_.raw); }

private:
    Hand& h_;
    const File& file_;
    const Task& task_;
    Compression codec_;
    std::atomic<double>& spent_;
    double most_;
    Window window_;
    const uint8_t* whole_ = nullptr;
    size_t from_ = 0;

    const uint8_t* page(const Page& pg, const uint8_t*& in, Buffer& read, Buffer& raw) {
        const size_t n = pg.comp - pg.raw, want = pg.unc - pg.raw;
        if (pg.packed && codec_ != Compression::UNCOMPRESSED ? want / most_per_byte(codec_) > n : want != n) throw PageError{"a page of an impossible size"};
        const double ms = page_ms(task_, double(want), double(pg.kind == 7 ? 0 : pg.values),
                                  double(pg.kind == 7 ? pg.strings : 0));
        if (spent_.fetch_add(ms, std::memory_order_relaxed) + ms > most_) {
            parquet_counts().pages_stopped.fetch_add(1, std::memory_order_relaxed);
            throw NotHere{};
        }
        if (whole_) {
            in = whole_ + (pg.in - from_);
        } else {
            uint8_t* const d = read.need(pg.comp + rows::kSlack);
            h_.reader.read(file_, pg.in, pg.comp, d);
            in = d;
        }
        return page_values(pg, codec_, in, raw);
    }
};

void read_task(Task& t, const std::vector<File>& files, Source::Hand& h, std::atomic<double>& spent, double most) {
    const FooterChunk& c = *t.chunk;
    const auto& r = t.group->ranges;
    Source src(h, files[t.group->file], t, spent, most);
    rows::read_chunk({size_t(c.at), size_t(c.len), c.values, c.optional}, t.column->kind, t.column->levels.get(), r.data(),
                     r.data() + r.size(), src, h.scratch, t.out);
}

// ---------------------------------------------------------------- the upload

cudf::type_id device_type(std::string_view target) {
    using cudf::type_id;
    static constexpr std::pair<const char*, type_id> known[] = {
        {"BOOL8", type_id::BOOL8}, {"INT32", type_id::INT32}, {"INT64", type_id::INT64}, {"FLOAT64", type_id::FLOAT64},
        {"STRING", type_id::STRING}, {"TIMESTAMP_DAYS", type_id::TIMESTAMP_DAYS},
        {"TIMESTAMP_MICROSECONDS", type_id::TIMESTAMP_MICROSECONDS}, {"DICTIONARY32", type_id::INT32}};
    for (const auto& k : known) {
        if (target == k.first) return k.second;
    }
    throw NotHere{};
}

size_t aligned(size_t n) { return (n + 63) & ~size_t(63); }

// Columns that share one device buffer: small ones, so that hundreds of them are one copy, or one large one.
struct Pack {
    size_t from, to;  // columns
    size_t bytes = 0;
    std::shared_ptr<rmm::device_buffer> buffer;
};
constexpr size_t kPackBytes = size_t(1) << 20;

// A column in its pack: values, or offsets and characters, then the null mask; each piece aligned.
size_t column_bytes(const Column& c, size_t n) {
    const size_t mask = c.nulls > 0 ? cudf::bitmask_allocation_size_bytes(cudf::size_type(n)) : 0;
    return (c.kind.make == rows::Make::Text ? aligned((n + 1) * 4) + aligned(c.chars) : aligned(n * c.kind.width)) + aligned(mask);
}

void send_pack(const Pack& p, std::vector<Column>& cols, const std::vector<Task>& tasks, size_t groups, size_t n, Lane& lane, cudaStream_t stream) {
    static constexpr uint8_t zero[64] = {};
    host::Out out(lane, static_cast<uint8_t*>(p.buffer->data()), stream);
    const auto put = [&](const uint8_t* d, size_t size) {
        out.put(d, size);
        out.put(zero, aligned(size) - size);
    };
    std::vector<uint8_t> bits;
    for (size_t j = p.from; j < p.to; ++j) {
        Column& c = cols[j];
        if (c.kind.make == rows::Make::Text) {
            // (lengths into the ends of the strings, in place)
            auto* const v = c.values.get();
            uint32_t end = 0;
            for (size_t i = 0; i < n; ++i) {
                end += load32(v + 4 * i);
                std::memcpy(v + 4 * i, &end, 4);
            }
            out.put(zero, 4);
            out.put(v, 4 * n);
            out.put(zero, aligned(4 * n + 4) - (4 * n + 4));
            for (size_t g = 0; g < groups; ++g) out.put(tasks[j * groups + g].out.chars.data(), tasks[j * groups + g].out.chars.size());
            out.put(zero, aligned(c.chars) - c.chars);
        } else {
            put(c.values.get(), n * c.kind.width);
        }
        if (c.nulls == 0) continue;
        bits.assign(aligned(cudf::bitmask_allocation_size_bytes(cudf::size_type(n))), 0);
        rows::pack_bits(c.valid.get(), n, bits.data());
        put(bits.data(), bits.size());
    }
    out.flush();
}

SharedColumn device_column(const Column& c, cudf::type_id id, size_t n, const Pack& p, size_t& at) {
    using cudf::column_view;
    const auto* base = static_cast<const uint8_t*>(p.buffer->data());
    const auto rows = cudf::size_type(n), nulls = cudf::size_type(c.nulls);
    const auto piece = [&](size_t size) {
        const uint8_t* d = base + at;
        at += aligned(size);
        return d;
    };
    const bool text = c.kind.make == rows::Make::Text;
    const uint8_t* const first = piece(text ? (n + 1) * 4 : n * c.kind.width);
    const uint8_t* const chars = text ? piece(c.chars) : nullptr;
    const auto* mask = nulls > 0 ? reinterpret_cast<const cudf::bitmask_type*>(piece(cudf::bitmask_allocation_size_bytes(rows))) : nullptr;
    if (!text) return SharedColumn(p.buffer, column_view(cudf::data_type{id}, rows, first, mask, nulls));
    const column_view offsets(cudf::data_type{cudf::type_id::INT32}, rows + 1, first, nullptr, 0);
    return SharedColumn(p.buffer, column_view(cudf::data_type{id}, rows, chars, mask, nulls, 0, {offsets}));
}

// ---------------------------------------------------------------- the read

constexpr size_t kMostExpected = size_t(64) << 20;  // bytes of text that room is made for at first

struct Request {
    std::vector<std::string> paths;
    std::vector<std::string_view> targets, names, types;  // (R's strings, or its translations of them)
    std::vector<SEXP> levels;                             // of the factors, by column; else null
    int threads;
    bool always;                        // whatever it costs
    std::vector<WalkedFooter>* walked;  // by path, for this to take; null: none
};

std::vector<SharedColumn> read_pages(const Request& req, const WantedRows& want) {
    const size_t n = size_t(want.count), n_cols = req.names.size();
    if (want.count > std::numeric_limits<cudf::size_type>::max() - 1) throw NotHere{};
    std::vector<cudf::type_id> ids;
    for (const auto& t : req.targets) ids.push_back(device_type(t));
    if (n == 0) {
        std::vector<SharedColumn> none;
        for (const auto id : ids) none.push_back(share_column(cudf::make_empty_column(cudf::data_type{id})));
        return none;
    }
    const int threads = std::clamp(req.threads, 1, std::min(kMaxThreads, std::max(1, int(std::thread::hardware_concurrency()))));

    // the footers of the files that hold wanted rows
    const size_t n_files = want.files.size();
    std::vector<File> files;
    files.reserve(n_files);
    for (const auto& f : want.files) {
        const std::string& path = req.paths[f.path];
        files.push_back({path, FileId(path), nullptr, 0});
        if (!files.back().id.known) throw NotHere{};
        files.back().size = size_t(files.back().id.st.st_size);
    }
    // (those walked a moment ago, when the files were checked, will do until something is read by them)
    std::vector<WalkedFooter> walked, opened(n_files);
    if (req.walked) walked.swap(*req.walked);
    std::vector<const WalkedFooter*> footers(n_files);
    each_index(n_files < 4 ? 1 : threads, n_files, [&](size_t i) {
        footers[i] = walked.empty() ? &opened[i] : &walked[want.files[i].path];
        if (footers[i]->info.known) return;
        opened[i].info = parquet_open_footer(files[i].path, opened[i].places);
        footers[i] = &opened[i];
    });
    const FooterInfo& first = footers[0]->info;
    for (size_t i = 0; i < n_files; ++i) {
        const FooterInfo& in = footers[i]->info;
        if (!in.known || in.nrow != double(want.files[i].rows)) throw NotHere{};
        if (i > 0 && (in.names != first.names || in.types != first.types)) throw NotHere{};
    }

    // the wanted rows of each row group
    std::vector<Group> groups;
    size_t at = 0, done = 0;
    for (size_t i = 0; i < n_files; ++i) {
        int64_t row = want.files[i].start;
        const std::vector<int64_t>& rows = footers[i]->places.rows;
        for (size_t g = 0; g < rows.size(); ++g) {
            const int64_t from = row, to = row + rows[g];
            row = to;
            Group group{i, g * first.names.size(), to - from, {}, done, 0};
            for (; at < want.ranges.size() && want.ranges[at].from < to; ++at) {
                const Range r{std::max(want.ranges[at].from, from) - from, std::min(want.ranges[at].to, to) - from};
                if (r.from < r.to) group.ranges.push_back(r), group.count += size_t(r.to - r.from);
                if (want.ranges[at].to > to) break;  // (it goes on in the next one)
            }
            done += group.count;
            if (group.count > 0) groups.push_back(std::move(group));
        }
    }
    if (done != n) throw NotHere{};

    // their column chunks
    const std::vector<std::string>& there = first.names;
    std::unordered_map<std::string_view, size_t> place;  // (made for the first column that doesn't follow the one before)
    const auto find = [&](std::string_view name, size_t next) {
        if (next < there.size() && there[next] == name) return next;
        if (place.empty()) for (size_t j = 0; j < there.size(); ++j) place.emplace(there[j], j);
        const auto hit = place.find(name);
        if (hit == place.end()) throw NotHere{};
        return hit->second;
    };
    std::vector<Column> cols(n_cols);
    std::vector<Task> tasks;
    tasks.reserve(n_cols * groups.size());
    for (size_t j = 0; j < n_cols; ++j) {
        cols[j].at = find(req.names[j], j > 0 ? cols[j - 1].at + 1 : 0);
        if (first.types[cols[j].at] != req.types[j]) throw NotHere{};
        int64_t physical = std::numeric_limits<int64_t>::min();  // the type `kind` is for
        for (const Group& g : groups) {
            const FooterChunk& c = footers[g.file]->places.chunks[g.chunks + cols[j].at];
            const auto codec = Compression(c.codec);
            if (!c.here || c.values != g.rows || size_t(c.at) + size_t(c.len) > files[g.file].size ||
                !(can_decode(codec) || codec == Compression::UNCOMPRESSED)) throw NotHere{};
            if (c.type != physical && !rows::kind_of(req.types[j], int(c.type), req.targets[j], cols[j].kind)) throw NotHere{};
            physical = c.type;
            const double dict = double(c.data_at - c.at) / double(c.len) * double(c.unc);
            tasks.push_back({&c, &g, &cols[j], double(c.pages), dict, 0, false, {}});
        }
    }

    // is it worth it?
    Reader reader;
    bool cold = false;
    double out_mb = 0;
    size_t footer_chunks = 0;
    for (const auto* f : footers) footer_chunks += f->places.chunks.size();
    for (size_t j = 0; j < n_cols; ++j) {
        if (req.levels[j]) cols[j].n_levels = double(Rf_xlength(req.levels[j]));
        out_mb += double(n * cols[j].kind.width) / 1e6;
    }
    for (const Task& t : tasks) {
        if (t.column->kind.make == rows::Make::Text) out_mb += double(t.chunk->unc) / double(t.group->rows) * double(t.group->count) / 1e6;
    }
    double all = 0, longest = 0;
    const auto workers = [&] { return std::min(double(threads), 1 + std::floor(all / 0.15)); };
    const auto speed = [&] { return 1 + kHelper * (workers() - 1); };
    const auto pages_ms = [&] {
        all = longest = 0;
        for (Task& t : tasks) {
            estimate(t, cold);
            all += t.ms, longest = std::max(longest, t.ms);
        }
        // (a long chunk that comes last keeps the others waiting)
        return std::max(longest, all / speed() + 0.5 * longest * (1 - 1 / workers()));
    };
    // What the disk is asked for ahead: the chunks that are read in one go. In the files' order, those that touch as one.
    struct Span { const File* file; size_t at, end; };
    const auto spans_ahead = [&] {
        std::vector<Span> spans;
        for (const Task& t : tasks) {
            if (t.whole) spans.push_back({&files[t.group->file], size_t(t.chunk->at), size_t(t.chunk->at + t.chunk->len)});
        }
        std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) { return std::tie(a.file, a.at) < std::tie(b.file, b.at); });
        size_t n = 0;
        for (const Span& s : spans) {
            if (n > 0 && spans[n - 1].file == s.file && s.at <= spans[n - 1].end) spans[n - 1].end = std::max(spans[n - 1].end, s.end);
            else spans[n++] = s;
        }
        spans.resize(n);
        return spans;
    };
    const auto ask = [](Reader& r, const std::vector<Span>& spans) {
        for (const Span& s : spans) r.prefetch(*s.file, s.at, s.end - s.at);
    };
    struct Ahead {  // (joined before the files go, however this ends)
        std::thread thread;
        ~Ahead() { if (thread.joinable()) thread.join(); }
    } ahead;
    const auto spare = [&] {  // what the row groups would leave for the work
        return groups_ms(tasks, n_cols, n_files, footer_chunks, threads, cold) - kPagesMs - kPagesColumnMs * double(n_cols) -
               kSendMB * out_mb - levels_ms(cols);
    };
    double work = pages_ms(), room = spare();
    // Where a footer doesn't say how many data pages a chunk has, that was for one. The first page of a chunk of each column
    // says how large they are.
    std::vector<Task*> unsaid;
    if (!req.always && work > room && room > 0) {
        for (size_t j = 0; j < n_cols; ++j) {
            Task* const of = &tasks[j * groups.size()];
            if (of->pages == 0 && of->chunk->unc > 64 << 10) unsaid.push_back(of);
        }
    }
    if (!req.always && work > room && unsaid.empty()) throw NotHere{};
    // From here on the files are read by these footers, so they must be the ones that are there now.
    std::atomic<bool> still{true};
    each_index(n_files < 4 ? 1 : threads, n_files, [&](size_t i) {
        if (footers[i] != &opened[i] && !parquet_footer_still(files[i].path, *footers[i])) still = false;
    });
    if (!still) throw NotHere{};
    if (!unsaid.empty()) {
        const auto file_of = [&](const Task& t) -> const File& { return files[t.group->file]; };
        // The header of a chunk's first data page. Some older writers (Polars before February 2026, parquet-mr 1.8) don't name
        // the dictionary and give its place as that page's. Then the page comes behind it.
        struct Look {
            Task* of;
            Window w;
            size_t at;        // of the header
            double dict = 0;  // such a dictionary's part of the chunk, uncompressed
            Page pg{};
            bool behind() const { return pg.kind == 7; }  // is the page still to be looked at, at `at`?
        };
        const auto read = [&](Look& l) {
            const FooterChunk& c = *l.of->chunk;
            const size_t in = l.at + header_at(l.w, l.at, l.pg);
            parquet_counts().rows_header.fetch_add(1, std::memory_order_relaxed);
            if (!l.behind()) return;
            // (one dictionary, at the very start, and with something behind it)
            if (l.at != size_t(c.at) || l.pg.comp >= l.w.end - in || l.pg.unc >= size_t(c.unc)) throw NotHere{};
            l.dict = double(l.pg.unc) / double(c.unc), l.at = in + l.pg.comp;
        };
        const auto first_page = [&](Task* of) {
            const FooterChunk& c = *of->chunk;
            Look l{of, Window(reader, file_of(*of), size_t(c.at + c.len)), size_t(c.data_at)};
            read(l);
            return l;
        };
        const auto set_pages = [&](Task* of, const Look& l, auto&& number) {
            for (Task* t = of; t < of + groups.size(); ++t) {
                const FooterChunk& c = *t->chunk;
                if (c.pages != 0) continue;
                if (c.data_at == c.at) t->dict = l.dict * double(c.unc);
                t->pages = std::max(1.0, number(*t));
            }
        };
        const auto prefetch = [&](const Task& t, size_t at) {
            reader.prefetch(file_of(t), at, kWindow);
            parquet_counts().read_ahead.fetch_add(1, std::memory_order_relaxed);
        };
        // (Asked before a header is read, which brings in what follows it. And of the last column: the check of the file has
        // read its first bytes, and with them the kernel took the first columns' too.)
        const Task& last = *unsaid.back();
        const bool away = unsaid.size() > 1 && reader.absent(file_of(last), size_t(last.chunk->data_at));
        // A disk takes 0.05 ms for each of them. So the first page of the largest chunk speaks for all columns, by its rows and
        // by the dictionary before it (the others are smaller, so mostly they have one too), and if that is a no it stays at one.
        Task* const large = *std::max_element(unsaid.begin(), unsaid.end(),
            [](const Task* a, const Task* b) { return a->chunk->unc < b->chunk->unc; });
        Look of_large = first_page(large);
        if (of_large.behind()) read(of_large);
        if (unsaid.size() > 1) {
            const double rows = std::max(1.0, double(of_large.pg.values));
            for (Task* const of : unsaid) set_pages(of, of_large, [&](const Task& t) { return double(t.group->rows) / rows; });
            work = pages_ms(), room = spare();
            if (work > room) throw NotHere{};
        }
        // Else the disk is asked for the others before the first of them is waited for.
        if (away) {
            for (const Task* const of : unsaid) {
                if (of != large) prefetch(*of, size_t(of->chunk->data_at));
            }
        }
        std::vector<Look> looks;
        looks.reserve(unsaid.size());
        for (Task* const of : unsaid) looks.push_back(of == large ? std::move(of_large) : first_page(of));
        // And so for the pages behind dictionaries that didn't come with the header: two waits for all of the columns, not two
        // for each. (Here cold() may ask: the header is read next anyway.)
        const auto far = [](const Look& l) { return l.behind() && !l.w.has(l.at, std::min(kFirstLook, l.w.end - l.at)); };
        const auto one = std::find_if(looks.begin(), looks.end(), far);
        if (one != looks.end() && (away || reader.cold(file_of(*one->of), one->at, 1))) {
            for (const Look& l : looks) {
                if (far(l)) prefetch(*l.of, l.at);
            }
        }
        for (Look& l : looks) {
            if (l.behind()) read(l);
            const double unc = std::max(1.0, double(l.pg.unc));
            set_pages(l.of, l, [&](const Task& t) { return (double(t.chunk->unc) - t.dict) / unc; });
        }
        work = pages_ms(), room = spare();
    }
    if (!req.always && work > room) throw NotHere{};
    // (Last, and only for pages: cold() makes the disk fetch a bit of the chunk, and the read of the row groups, which asks
    // too, would take it for being there. absent() doesn't, and mostly the first chunk says it all.)
    for (size_t i = 0; i < tasks.size() && !cold; i += 1 + tasks.size() / 8) {
        const FooterChunk& c = *tasks[i].chunk;
        const File& f = files[tasks[i].group->file];
        cold = (i == 0 && reader.absent(f, size_t(c.at + c.len / 2))) || reader.cold(f, size_t(c.at), size_t(c.len));
    }
    if (cold) {
        work = pages_ms(), room = spare();
        if (!req.always && work > room) throw NotHere{};
        // Asking takes 0.2 ms per MB, so a thread of its own does it while the others decode, as HostPages::read_ahead() has it
        // (also where only one may decode).
        auto spans = spans_ahead();
        if (!spans.empty() && simulated != HostSimulate::Threads) {
            try {
                ahead.thread = std::thread([ask, spans = std::move(spans)] {
                    try {
                        Reader mine;
                        ask(mine, spans);
                        parquet_counts().read_ahead.fetch_add(spans.size(), std::memory_order_relaxed);
                    } catch (...) {
                    }
                });
            } catch (const std::exception&) {  // (no thread: the chunks are read when they are needed)
            }
        }
    }
    // Past this the read stops, by the sizes that the page headers say. Not right at the estimate, for what is done by then is
    // lost, and so is the table of the levels.
    const double most = req.always ? std::numeric_limits<double>::infinity() : (1.25 * room + levels_ms(cols)) * speed();

    // decode
    for (size_t j = 0; j < n_cols; ++j) {
        if (req.levels[j]) cols[j].levels = std::make_unique<rows::Levels>(utf8_views(req.levels[j]));
    }
    for (Column& c : cols) c.values.reset(new uint8_t[n * c.kind.width]), c.valid.reset(new uint8_t[n]);
    for (Task& t : tasks) {
        t.out.values = t.column->values.get() + t.group->out * t.column->kind.width;
        t.out.valid = t.column->valid.get() + t.group->out;
        t.out.rows = t.group->count;
        if (t.column->kind.make != rows::Make::Text) continue;
        const double each = std::max(16.0, 1.25 * double(t.chunk->unc) / double(std::max<int64_t>(1, t.group->rows)));
        t.out.chars.expect(size_t(std::min(each * double(t.group->count), double(kMostExpected))));
    }
    const auto run = [&](int n_threads, size_t count, auto&& each) {
        std::atomic<size_t> next{0};
        std::exception_ptr err;
        std::mutex mu;
        with_threads(int(std::min(size_t(std::max(n_threads, 1)), count)), [&](int id) {
            try {
                each(id, next);
            } catch (...) {
                const std::lock_guard<std::mutex> l(mu);
                if (!err) err = std::current_exception();
                next = count;
            }
        });
        if (err) std::rethrow_exception(err);
    };
    // (memory that couldn't be pinned isn't kept: the next read tries again)
    struct Tidy {
        ~Tidy() { for (Slot& s : slots()) if (s.p && !s.pinned) s.release(); }
    } tidy;
    // The slots hold the pages until they are needed for the upload: memory that is there already, where new memory for a page
    // takes as long as decompressing it.
    const int n_threads = int(workers());
    for (int i = 0; i < 2 * n_threads; ++i) slots()[size_t(i)].ready();
    std::vector<Task*> order;  // the longest first, so that none is waited for at the end; from a disk as it gets there
    for (Task& t : tasks) order.push_back(&t);
    if (cold) {
        std::sort(order.begin(), order.end(), [](const Task* a, const Task* b) {
            return std::tie(a->group->file, a->chunk->at) < std::tie(b->group->file, b->chunk->at); });
    } else if (n_threads > 1) {
        std::stable_sort(order.begin(), order.end(), [](const Task* a, const Task* b) { return a->ms > b->ms; });
    }
    std::atomic<double> spent{0};
    run(n_threads, tasks.size(), [&](int id, std::atomic<size_t>& next) {
        const auto hand = std::make_unique<Source::Hand>();
        hand->in.lent = slots()[size_t(2 * id)].p, hand->raw.lent = slots()[size_t(2 * id + 1)].p;
        hand->in.lent_size = hand->raw.lent_size = kSlotBytes;
        // (the first stays here, warm the very longest: a new thread starts later, and maybe on a slow core)
        if (id == 0) read_task(*order[0], files, *hand, spent, most);
        for (size_t i; (i = next.fetch_add(1) + 1) < order.size();) read_task(*order[i], files, *hand, spent, most);
    });

    // upload
    for (const Task& t : tasks) t.column->nulls += t.out.nulls, t.column->chars += t.out.chars.size();
    std::vector<Pack> packs;
    size_t bytes = 0;
    for (size_t j = 0; j < n_cols; ++j) {
        if (cols[j].chars > size_t(std::numeric_limits<int32_t>::max())) throw NotHere{};
        const size_t size = column_bytes(cols[j], n);
        if (packs.empty() || packs.back().bytes + size > kPackBytes) packs.push_back({j, j, 0, nullptr});
        packs.back().to = j + 1;
        packs.back().bytes += size;
        bytes += size;
    }
    const auto stream = cudf::get_default_stream();
    for (Pack& p : packs) p.buffer = std::make_shared<rmm::device_buffer>(p.bytes, stream);
    int device = 0;
    cudaGetDevice(&device);
    run(std::min(threads, 1 + int(bytes >> 21)), packs.size(), [&](int id, std::atomic<size_t>& next) {
        if (id > 0 && cudaSetDevice(device) != cudaSuccess) throw PageError{"no CUDA device"};
        Lane lane{&slots()[size_t(2 * id)]};
        for (size_t i; (i = next.fetch_add(1)) < packs.size();) send_pack(packs[i], cols, tasks, groups.size(), n, lane, raw_stream(stream));
    });
    std::vector<SharedColumn> out;
    for (const Pack& p : packs) {
        size_t from = 0;
        for (size_t j = p.from; j < p.to; ++j) out.push_back(device_column(cols[j], ids[j], n, p, from));
    }
    return out;
}

}  // namespace
}  // namespace cuplyr

// The wanted rows of a scan (`rows`, see WantedRows) as the table gpu_parquet_read() would give for them, by reading
// nothing but the pages that hold them; the CPU decodes those, on up to `host_threads` threads. The other arguments are
// that function's. NULL: not this way, because of what the files are, or because reading the row groups is estimated to be
// faster (not asked with `always`). `walked` (NULL: none) is what gpu_parquet_open() kept of the paths' footers; it is empty
// afterwards. An R error leaves nothing on the GPU, by the rules of gpu_parquet_read().
// [[Rcpp::export(rng = false)]]
SEXP gpu_parquet_read_pages(SEXP paths, SEXP rows, SEXP targets, SEXP levels, SEXP expect, SEXP expect_types,
                            SEXP host_threads, SEXP always, SEXP walked = R_NilValue) {
    using namespace cuplyr;
    UnwindToken token;  // first: before any C++ object exists
    Rcpp::Shield<SEXP> out(new_gpu_table_xptr());

    const WantedRows want(rows);
    Request req{utf8_vector(paths), utf8_views(targets), utf8_views(expect), utf8_views(expect_types), {},
                Rf_asInteger(host_threads), Rf_asLogical(always) == TRUE, nullptr};
    if (TYPEOF(walked) == EXTPTRSXP) req.walked = static_cast<std::vector<WalkedFooter>*>(R_ExternalPtrAddr(walked));
    if (req.walked && req.walked->size() != req.paths.size()) req.walked = nullptr;
    const size_t n = req.names.size();
    if (n == 0 || req.targets.size() != n || req.types.size() != n || TYPEOF(levels) != VECSXP || size_t(Rf_xlength(levels)) != n) {
        Rcpp::stop("parquet pages: one entry per column expected");
    }
    for (size_t j = 0; j < n; ++j) {
        SEXP lv = VECTOR_ELT(levels, R_xlen_t(j));
        const bool factor = req.targets[j] == "DICTIONARY32";
        if (factor && TYPEOF(lv) != STRSXP) return R_NilValue;
        req.levels.push_back(factor ? lv : nullptr);
    }
    try {
        set_gpu_table(out, read_pages(req, want));
    } catch (const NotHere&) {
        return R_NilValue;
    } catch (const PageError&) {  // (a damaged page, or one of a kind that isn't read here)
        return R_NilValue;
    } catch (const std::bad_alloc&) {
        throw;
    } catch (const std::exception&) {  // (bytes that don't decompress)
        return R_NilValue;
    }
    return out;
}

// The rows that slice()'s positions name, as gpu_slice_indices() takes them (NA and 0 don't count): list(count, from, to),
// the number of positions and the rows as ranges, 0-based, `to` not included. They may lie past the last row. NULL when a
// position is negative or no whole number; when more than `most_apart` don't follow the one before, for so many are all over
// the file, and it takes long to go by them; and when they aren't in order and more than `most_unsorted`.
// [[Rcpp::export(rng = false)]]
SEXP parquet_position_ranges(SEXP positions, double most_apart, double most_unsorted) {
    if (TYPEOF(positions) != REALSXP) return R_NilValue;
    std::vector<double> from, to;
    double count = 0;
    {
        const double* const p = REAL(positions);
        const size_t n = size_t(Rf_xlength(positions));
        double apart = 0, last = -1;
        bool sorted = true;
        for (auto* v : {&from, &to}) v->reserve(size_t(std::min(double(n), most_apart)));
        for (size_t i = 0; i < n; ++i) {
            const double v = p[i];
            if (std::isnan(v) || v == 0) continue;
            if (v < 0 || std::floor(v) != v) return R_NilValue;
            ++count;
            if (v == last + 1) {
                last = to.back() = v;
                continue;
            }
            if (++apart > most_apart) return R_NilValue;
            sorted = sorted && v >= last;
            if (v != last) from.push_back(v - 1), to.push_back(v);
            last = v;
        }
        if (!sorted) {
            if (count > most_unsorted) return R_NilValue;
            std::vector<double> copy;
            std::copy_if(p, p + n, std::back_inserter(copy), [](double v) { return v >= 1; });
            std::sort(copy.begin(), copy.end());
            from.clear(), to.clear();
            for (const double v : copy) {
                if (!to.empty() && v <= to.back() + 1) to.back() = v;
                else from.push_back(v - 1), to.push_back(v);
            }
        }
    }
    return Rcpp::List::create(Rcpp::_["count"] = count, Rcpp::_["from"] = from, Rcpp::_["to"] = to);
}

// gpu_slice_indices() for a table that holds only the rows of the ranges `from` and `to` of a larger one, one after the
// other: the positions count in the larger one, and those of rows this one doesn't have are past its end.
// [[Rcpp::export]]
SEXP gpu_slice_ranges(SEXP xptr, NumericVector positions, NumericVector from, NumericVector to) {
    using namespace cuplyr;
    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    const cudf::table_view view = get_table_view(ptr);
    const R_xlen_t n = from.size();
    std::vector<double> before(static_cast<size_t>(n) + 1, 0);  // the rows of the table before each range
    for (R_xlen_t i = 0; i < n; ++i) before[size_t(i) + 1] = before[size_t(i)] + (to[i] - from[i]);
    if (before.back() != double(view.num_rows())) Rcpp::stop("slice(): the rows that were read aren't those of the ranges");
    std::vector<cudf::size_type> keep;
    keep.reserve(size_t(positions.size()));
    bool same = true;  // is it the whole table, in order?
    R_xlen_t k = 0;    // the range of the last position
    for (const double v : positions) {
        if (!(v >= 1)) continue;
        const double row = v - 1;
        if (k >= n || row < from[k] || row >= to[k]) {
            k = std::upper_bound(to.begin(), to.end(), row) - to.begin();
            if (k >= n || row < from[k]) continue;
        }
        const auto at = static_cast<cudf::size_type>(before[size_t(k)] + (row - from[k]));
        same = same && size_t(at) == keep.size();
        keep.push_back(at);
    }
    if (same && keep.size() == size_t(view.num_rows())) return share_table(ptr);
    if (keep.empty()) return make_gpu_table_xptr(cudf::empty_like(view));
    return make_gpu_table_xptr(gather_host_rows(view, keep.data(), keep.size(), cudf::out_of_bounds_policy::DONT_CHECK,
                                                "slice() gather-map upload"));
}
