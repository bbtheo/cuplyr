// Decompressing pages on the host for a parquet read.
//
// A GPU gives a page one thread block, so a read takes at least as long as its largest page: arrow
// writes a 1 MB dictionary page for a number column with many values, DuckDB one page per column and
// row group. The pages are independent, so here a few host threads decompress them into pinned slots,
// and libcudf reads what looks like a file with uncompressed chunks. HostSource gives such a chunk an
// offset past the end of the real file and makes its bytes when libcudf asks for them; the footer
// struct handed to libcudf holds those offsets and the codec UNCOMPRESSED. pick_faster() decides which
// chunks are worth it.
//
// Some chunks must come this way: libcudf decompresses only the first member of a gzip page, and only
// the first frame of a zstd page, and says nothing (#424). So the ranges with gzip and zstd chunks that are
// left to libcudf are read here too, and PageLook goes over their pages while the bytes pass. When it finds
// such a page, the read starts again with that chunk made here.
//
// A page this file doesn't take (a malformed header, sizes that don't fit, bytes that don't
// decompress) throws HostPagesError, and the caller reads the files with libcudf alone: every error of
// a bad file is libcudf's own. A footer entry that makes no sense is libcudf's to refuse as well, so no
// chunk of such a read is taken. The one exception is a page that had to come this way.

#include "parquet_host_pages.hpp"

#include "cuplyr_compat.hpp"
#include "parquet_pages.hpp"
#include "parquet_snappy.hpp"

#include <cudf/io/detail/codec.hpp>
#include <cudf/io/types.hpp>
#include <cudf/utilities/span.hpp>

#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <deque>
#include <exception>
#include <future>
#include <limits>
#include <mutex>
#include <optional>
#include <set>
#include <system_error>
#include <thread>
#include <unordered_set>
#include <utility>

namespace cuplyr {

namespace {

using cudf::io::parquet::ColumnChunkMetaData;
using cudf::io::parquet::Compression;
using cudf::io::parquet::FileMetaData;

constexpr size_t kSlotBytes = size_t(5) << 18;    // a pinned slot (1.25 MB); a larger page goes through the heap
constexpr size_t kUnitBytes = size_t(512) << 10;  // pages are handed out in runs of about this much output
constexpr size_t kReadAhead = size_t(128) << 10;
constexpr int kMaxThreads = 16;
constexpr size_t kPassing = 8;                    // slots for ranges that are only looked at

HostSimulate simulated = HostSimulate::None;      // set by the tests

// ---------------------------------------------------------------- codecs

// Its host decoders check their input and throw. LZ4 has none.
bool can_decode(Compression c) { return c == Compression::SNAPPY || c == Compression::GZIP || c == Compression::ZSTD; }

// The most a byte of compressed data can stand for. (A page that claims more is damaged, and is refused
// before memory is taken for it.)
size_t most_per_byte(Compression c) {
    switch (c) {
    case Compression::SNAPPY: return 32;         // 64 bytes from a 3-byte copy
    case Compression::GZIP: return 1040;         // 258 bytes from 2 bits
    default: return size_t(1) << 17;             // a zstd block: 128 KB from 4 bytes (and no claim for the others)
    }
}

// Decompresses `n` bytes into exactly `dn`; up to kSnappySlack bytes past the output may be written.
void decode(Compression c, const uint8_t* s, size_t n, uint8_t* d, size_t dn) {
    const auto host = [](cudf::io::compression_type t, const uint8_t* in, size_t len, uint8_t* out, size_t room) {
        return cudf::io::detail::decompress(t, cudf::host_span<uint8_t const>{in, len}, cudf::host_span<uint8_t>{out, room});
    };
    if (dn == 0) return;
    switch (c) {
    case Compression::SNAPPY:
        if (!snappy_decode(s, n, d, dn)) throw PageError{"damaged snappy data"};
        return;
    case Compression::GZIP:
        gunzip_members(s, n, d, dn, [&](const uint8_t* in, size_t len, uint8_t* out, size_t room) {
            return host(cudf::io::compression_type::GZIP, in, len, out, room);
        });
        return;
    default:
        // (all frames of the page, by libzstd itself)
        if (host(cudf::io::compression_type::ZSTD, s, n, d, dn) != dn) throw PageError{"its zstd frames hold less than its header says"};
    }
}

// ---------------------------------------------------------------- files and memory

// Memory that only grows and isn't cleared.
struct Buffer {
    std::unique_ptr<uint8_t[]> p;
    size_t size = 0;
    uint8_t* need(size_t n) {
        if (size < n) {
            size = 0;
            p.reset();
            p.reset(new uint8_t[n]);
            size = n;
        }
        return p.get();
    }
};

// A file of the read. libcudf's source has it open; a descriptor of our own (Reader) is quicker for small
// pieces, but there may be none left, or the path may name another file by now.
struct File {
    std::string path;
    FileId id;
    cudf::io::datasource* source;
    size_t size;
};

// Bytes that a file doesn't give.
struct ReadError : PageError {};

// One thread's way to the files: it keeps the last one open, so there are never more descriptors than
// threads.
class Reader {
public:
    Reader() = default;
    ~Reader() { close(); }
    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;

    void read(const File& f, size_t off, size_t n, uint8_t* d) {
        if (off > f.size || n > f.size - off) throw ReadError{{"it is shorter than its footer says"}};
        open(f);
        if (fd_ < 0) {
            if (n > 0 && f.source->host_read(off, n, d) != n) throw ReadError{{"it can't be read"}};
            return;
        }
        while (n > 0) {
            const ssize_t k = ::pread(fd_, d, n, off_t(off));
            if (k < 0 && errno == EINTR) continue;
            if (k <= 0) throw ReadError{{"it can't be read"}};
            d += k, off += size_t(k), n -= size_t(k);
        }
    }
    // Is some of a range not in the page cache? (Not only its end: reading the footer brings in what lies
    // before it.) Without a descriptor: no.
    bool cold(const File& f, size_t off, size_t n) {
#ifdef RWF_NOWAIT
        open(f);
        if (n == 0 || fd_ < 0) return false;
        for (size_t at : {off, off + n / 2, off + n - 1}) {
            char c;
            iovec v{&c, 1};
            if (preadv2(fd_, &v, 1, off_t(at), RWF_NOWAIT) < 0 && errno == EAGAIN) return true;
        }
#endif
        return false;
    }
    // Starts reading a cold range. In pieces: the kernel cuts each request to its read-ahead window
    // (128 KB unless set otherwise) and forgets the rest.
    void prefetch(const File& f, size_t off, size_t n) {
        if (!cold(f, off, n)) return;
        for (size_t k = 0; k < n; k += kReadAhead) {
            posix_fadvise(fd_, off_t(off + k), off_t(std::min(kReadAhead, n - k)), POSIX_FADV_WILLNEED);
        }
    }

private:
    const File* file_ = nullptr;
    int fd_ = -1;
    void close() {
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
    }
    void open(const File& f) {
        if (file_ == &f) return;
        close();
        file_ = &f;
        if (simulated == HostSimulate::Open) return;
        fd_ = ::open(f.path.c_str(), O_RDONLY | O_CLOEXEC);
        struct stat st;
        if (fd_ >= 0 && (fstat(fd_, &st) != 0 || !S_ISREG(st.st_mode) || !f.id.same(st))) close();
    }
};

struct Chunk {                      // a column chunk
    HostChunkId id;
    const File* file = nullptr;
    size_t at = 0, len = 0;         // in the real file
    int64_t values = 0;
    Compression codec = Compression::UNCOMPRESSED;
    bool needed = false;            // see HostPagesError
    size_t vat = 0, vlen = 0;       // where libcudf sees one that is made here
};

// A look at a file through a KB of it, for small pieces that lie close together. (4 KB made the look at
// every page a third slower, 512 bytes made it two reads per gzip page.)
constexpr size_t kWindow = 1024;
struct Window {
    Reader& reader;
    const File& file;
    size_t end;            // nothing past this is read
    size_t from = 0, to = 0;
    Buffer buf;
    Window(Reader& r, const File& f, size_t limit) : reader(r), file(f), end(limit) {}
    // The `n` bytes at `at`, which are before the end.
    const uint8_t* get(size_t at, size_t n) {
        if (at < from || at + n > to) {
            const size_t len = std::min(std::max(n, kWindow), end - at);
            to = 0;
            reader.read(file, at, len, buf.need(len));
            from = at, to = at + len;
        }
        return buf.p.get() + (at - from);
    }
    size_t left(size_t at) const { return to - at; }  // bytes there from `at` on, after get(at, ...)
};

// Reads the header of the page at `at`, which is before the window's end; returns its length.
size_t header_at(Window& w, size_t at, Page& pg) {
    const uint8_t* p = w.get(at, std::min(size_t(512), w.end - at));
    for (size_t n = w.left(at);; n = std::min(n * 16, w.end - at), p = w.get(at, n)) {
        try {
            return parse_page_header(p, n, pg);
        } catch (const PageHeaderShort&) {
            if (n == w.end - at || n > kLongestHeader) throw PageError{"a page header runs past its column chunk"};
        }
    }
}

// The pages of a chunk, each with its place in the chunk made here, and that chunk's size.
std::pair<std::vector<Page>, size_t> pages_of(const Chunk& c, Reader& reader) {
    std::vector<Page> pages;
    size_t out = 0, at = c.at;
    Window w(reader, *c.file, c.at + c.len);
    for (int64_t seen = 0; seen < c.values;) {
        if (at >= w.end) throw PageError{"a column chunk ends before its last value"};
        Page pg;
        pg.in = at + header_at(w, at, pg);
        if (pg.comp > w.end - pg.in) throw PageError{"a page runs past its column chunk"};
        at = pg.in + pg.comp;
        seen += pg.values;
        const size_t n = pg.comp - pg.raw, want = pg.unc - pg.raw;
        if (pg.packed ? want / most_per_byte(c.codec) > n : want != n) throw PageError{"a page of an impossible size"};
        pg.out = out;
        out += pg.head.size() + pg.unc;
        pages.push_back(std::move(pg));
        if (seen > c.values || (seen == c.values && at != w.end)) throw PageError{"a column chunk with more than its footer says"};
    }
    return {std::move(pages), out};
}

PageLook look_of(const Chunk& c) { return PageLook(c.at, c.len, c.codec == Compression::GZIP); }

// Would libcudf decompress only a part of some page of the chunk? Reads it for that alone.
bool look_at(const Chunk& c, Reader& reader) {
    PageLook look = look_of(c);
    uint8_t piece[kWindow];
    for (size_t at = c.at; at < c.at + c.len; at = look.next()) {
        const size_t n = std::min(kWindow, c.at + c.len - at);
        reader.read(*c.file, at, n, piece);
        const PageLook::State s = look.feed(piece, at, n);
        if (s != PageLook::More) return s == PageLook::Several;
    }
    return false;
}

// ---------------------------------------------------------------- threads

// f(0) here and f(1) ... f(n - 1) on threads of their own, joined before this returns. When a thread
// doesn't start, the others have to do its work: f takes work from a shared list, and never waits for a
// given number of threads. f must not throw, and runs no R API.
template <class F>
void with_threads(int n, F&& f) {
    std::vector<std::thread> pool;
    try {
        pool.reserve(size_t(std::max(n - 1, 0)));
        for (int i = 1; i < n; ++i) {
            if (simulated == HostSimulate::Threads) throw std::system_error(EAGAIN, std::generic_category());
            pool.emplace_back([&f, i] { f(i); });
        }
    } catch (...) {
    }
    f(0);
    for (auto& t : pool) t.join();
}

// Calls f(0) ... f(n - 1) on up to `threads` threads; the first exception is thrown here.
template <class F>
void each_index(int threads, size_t n, F&& f) {
    std::atomic<size_t> next{0};
    std::exception_ptr err;
    std::mutex mu;
    with_threads(int(std::min(size_t(std::max(threads, 1)), n)), [&](int) {
        for (size_t i; (i = next.fetch_add(1)) < n;) {
            try {
                f(i);
            } catch (...) {
                const std::lock_guard<std::mutex> l(mu);
                if (!err) err = std::current_exception();
                next = n;
            }
        }
    });
    if (err) std::rethrow_exception(err);
}

// ---------------------------------------------------------------- slots

// Pinned buffers, kept between reads: two per thread, and kPassing for the ranges that are only looked at,
// which share the threads' when these have nothing to do.
// They need no lock. A read runs on R's one thread, from the .Call to its return, and HostPages::run()
// joins its threads before it returns, so each slot has one user. A copy that is still under way from the
// last run is waited for. A slot that can't be pinned is ordinary memory for the rest of the read, and its
// copies are waited for at once.
struct Slot {
    uint8_t* p = nullptr;
    cudaEvent_t done = nullptr;
    bool pinned = false, pending = false;

    void ready() {
        if (pending && cudaEventSynchronize(done) != cudaSuccess) throw PageError{"a copy to the GPU failed"};
        pending = false;
        if (p) return;
        pinned = simulated != HostSimulate::Pinned &&
                 (done || cudaEventCreateWithFlags(&done, cudaEventDisableTiming) == cudaSuccess) &&
                 cudaMallocHost(reinterpret_cast<void**>(&p), kSlotBytes) == cudaSuccess;
        if (!pinned) p = new uint8_t[kSlotBytes];
    }
    // Queues the copy of its first `n` bytes.
    void send(uint8_t* dst, size_t n, cudaStream_t stream) {
        cudaError_t e = cudaMemcpyAsync(dst, p, n, cudaMemcpyHostToDevice, stream);
        if (e == cudaSuccess && pinned && (e = cudaEventRecord(done, stream)) == cudaSuccess) {
            pending = true;
            return;
        }
        // (nothing else would tell when the slot is free again)
        const cudaError_t s = cudaStreamSynchronize(stream);
        if (e != cudaSuccess || s != cudaSuccess) throw PageError{"a copy to the GPU failed"};
    }
    // Returns how much pinned memory it gave back.
    size_t release() {
        if (pending) cudaEventSynchronize(done);
        const size_t had = pinned && p ? kSlotBytes : 0;
        if (pinned) cudaFreeHost(p);
        else delete[] p;
        if (done) cudaEventDestroy(done);
        *this = Slot{};
        return had;
    }
};
// (never freed by a static destructor: CUDA may be gone at exit)
using Slots = std::array<Slot, 2 * kMaxThreads + kPassing>;
Slots& slots() {
    static auto* const s = new Slots;
    return *s;
}

// A thread's way to the device: two slots in turn.
struct Lane {
    Slot* mine;
    int turn = 0;
    uint8_t* open() {
        mine[turn].ready();
        return mine[turn].p;
    }
    void send(uint8_t* dst, size_t n, cudaStream_t stream) {
        mine[turn].send(dst, n, stream);
        turn ^= 1;
    }
};

}  // namespace

// ---------------------------------------------------------------- one read's work

// A range of a file libcudf asked for that is read here, for the chunks in it that have to be looked at.
struct Range {
    const File* file;
    size_t at, len;
    uint8_t* dst;
    cudaStream_t stream;
    size_t look, looks;  // the first of them in HostPages::looks, and their number
};

// Reads such ranges into slots, a few pieces at a time and in order, looks at the pages in each piece and
// sends it on. libcudf's source reads on threads of its own; the one that calls this waits, looks and
// queues the copies.
class Passing {
public:
    std::vector<HostChunkId> several;  // the looks that found a page of several parts

    ~Passing() { wait(); }
    void add(const Range& r, const std::vector<Chunk>& looks, Slot* slots) {
        for (size_t k = 0; k < r.len; k += kSlotBytes) {
            if (flying_.size() == kPassing) land(looks);
            Slot& s = slots[turn_];
            turn_ = (turn_ + 1) % kPassing;
            s.ready();
            const size_t n = std::min(kSlotBytes, r.len - k);
            flying_.push_back({r, r.at + k, n, &s, r.file->source->host_read_async(r.at + k, n, s.p)});
        }
    }
    void finish(const std::vector<Chunk>& looks) {
        while (!flying_.empty()) land(looks);
    }
    // For the reads that are under way: they write to their slots.
    void wait() {
        for (Piece& p : flying_) {
            if (p.got.valid()) p.got.wait();
        }
        flying_.clear();
    }

private:
    struct Piece {
        Range range;
        size_t at, n;
        Slot* slot;
        std::future<size_t> got;
    };
    std::deque<Piece> flying_;
    size_t turn_ = 0;
    size_t look_ = 0;                // the look that the next piece may hold bytes of
    std::optional<PageLook> state_;  // that look, if it has begun

    void land(const std::vector<Chunk>& looks) {
        Piece& p = flying_.front();
        if (p.got.get() != p.n) throw ReadError{{"it can't be read"}};
        const Range& r = p.range;
        if (p.at == r.at) look_ = r.look, state_.reset();
        for (; look_ < r.look + r.looks && looks[look_].at < p.at + p.n; ++look_, state_.reset()) {
            const Chunk& c = looks[look_];
            if (!state_) state_.emplace(look_of(c));
            const size_t from = std::max(c.at, p.at), to = std::min(c.at + c.len, p.at + p.n);
            if (state_->feed(p.slot->p + (from - p.at), from, to - from) == PageLook::Several) several.push_back(c.id);
            if (to < c.at + c.len) break;  // (it goes on in the next piece)
        }
        p.slot->send(r.dst + (p.at - r.at), p.n, r.stream);
        flying_.pop_front();
    }
};

struct HostPages {
    // A chunk libcudf asked for, to be made here.
    struct Job {
        const Chunk* chunk;
        uint8_t* dst;
        cudaStream_t stream;
    };
    // A run of its pages, for one thread.
    struct Unit {
        const Job* job;
        std::vector<Page> pages;
        size_t at, len;     // in the file
        size_t bytes;       // on the device
    };
    int threads = 1;
    std::vector<File> files;
    std::vector<Chunk> chunks;            // made here: in file and column order, so by vat
    std::vector<Chunk> looks;             // gzip and zstd chunks left to libcudf, by file and place
    std::vector<Job> jobs;                // asked for and not done yet
    std::vector<Range> ranges;            // asked for and not passed on yet
    std::vector<std::future<size_t>> own; // reads that libcudf's own sources do
    Passing passing;
    std::vector<cudaStream_t> streams;    // of what was asked for
    std::exception_ptr broken;            // why `passing` stopped
    int done = 0;                         // chunks decompressed
    bool odd = false;                     // libcudf asked for something that isn't whole chunks
    std::thread reader;

    HostPages() = default;
    HostPages(const HostPages&) = delete;
    HostPages& operator=(const HostPages&) = delete;
    ~HostPages() {
        if (reader.joinable()) reader.join();
        for (Slot& s : slots()) {
            if (s.p && !s.pinned) s.release();  // (the next read tries again)
        }
    }

    // A cold file: the disk starts on the chunks while libcudf gets ready for its first read. (On one
    // thread: two or four were slower, they wait for each other in the page cache.)
    void read_ahead() {
        const size_t step = 1 + chunks.size() / 16;  // (a look at some of them)
        bool cold = false;
        Reader r;
        for (size_t i = 0; i < chunks.size() && !cold; i += step) cold = r.cold(*chunks[i].file, chunks[i].at, chunks[i].len);
        if (!cold || simulated == HostSimulate::Threads) return;
        try {
            reader = std::thread([this] {
                Reader mine;
                for (const Chunk& c : chunks) mine.prefetch(*c.file, c.at, c.len);
            });
        } catch (const std::exception&) {  // (no thread: the pages are read when they are needed)
        }
    }

    // What the threads of one run share.
    struct Work {
        std::vector<Job> todo;
        size_t next = 0;                  // the jobs before it are cut into units, or being cut
        int cutting = 0;                  // threads that are at it
        std::deque<Unit> units;
        std::optional<HostPagesError> error;
        std::mutex mu;
        std::condition_variable more;

        void fail(const Job* j, const char* why) {
            const std::lock_guard<std::mutex> l(mu);
            // (a needed chunk's error is the one that counts)
            if (!error || (j && j->chunk->needed && !error->needed)) {
                error = HostPagesError{j ? j->chunk->file->path : std::string(), why, j && j->chunk->needed};
            }
            more.notify_all();
        }
    };

    static std::vector<Unit> cut(const Job& j, Reader& reader) {
        const Chunk& c = *j.chunk;
        auto [pages, bytes] = pages_of(c, reader);
        if (bytes > c.vlen) throw PageError{"a column chunk is larger than its footer says"};
        std::vector<Unit> out;
        for (Page& pg : pages) {
            const size_t more = pg.head.size() + pg.unc;
            if (out.empty() || out.back().bytes + more > kUnitBytes) out.push_back(Unit{&j, {}, pg.in, 0, 0});
            Unit& u = out.back();
            u.bytes += more;
            u.len = pg.in + pg.comp - u.at;
            u.pages.push_back(std::move(pg));
        }
        return out;
    }

    // What one thread has for itself.
    struct Hand {
        Lane lane;
        Reader reader;
        Buffer in, large;
    };

    static void make(const Unit& u, Hand& h) {
        const Job& j = *u.job;
        const Chunk& c = *j.chunk;
        h.reader.read(*c.file, u.at, u.len, h.in.need(u.len));
        const bool fits = u.bytes + kSnappySlack <= kSlotBytes;
        uint8_t* const made = fits ? h.lane.open() : h.large.need(u.bytes + kSnappySlack);
        uint8_t* o = made;
        for (const Page& pg : u.pages) {
            const uint8_t* s = h.in.p.get() + (pg.in - u.at);
            std::memcpy(o, pg.head.data(), pg.head.size());
            o += pg.head.size();
            const size_t plain = pg.packed ? pg.raw : pg.unc;
            if (plain > 0) std::memcpy(o, s, plain);
            if (pg.packed) decode(c.codec, s + pg.raw, pg.comp - pg.raw, o + pg.raw, pg.unc - pg.raw);
            o += pg.unc;
        }
        uint8_t* const dst = j.dst + u.pages.front().out;
        if (fits) return h.lane.send(dst, u.bytes, j.stream);
        for (size_t k = 0; k < u.bytes; k += kSlotBytes) {
            const size_t n = std::min(kSlotBytes, u.bytes - k);
            std::memcpy(h.lane.open(), made + k, n);
            h.lane.send(dst + k, n, j.stream);
        }
    }

    // One thread's part: cut chunks into units while there are any, then make units.
    static void take_part(Work& w, int id, int device) {
        Hand h{Lane{&slots()[size_t(2 * id)]}, {}, {}, {}};
        const Job* job = nullptr;
        try {
            if (id > 0 && cudaSetDevice(device) != cudaSuccess) throw PageError{"no CUDA device"};  // (a new thread starts on device 0)
            for (;;) {
                std::unique_lock<std::mutex> l(w.mu);
                w.more.wait(l, [&w] { return w.error || w.next < w.todo.size() || !w.units.empty() || w.cutting == 0; });
                if (w.error) return;
                if (w.next < w.todo.size()) {
                    job = &w.todo[w.next++];
                    ++w.cutting;
                    l.unlock();
                    std::vector<Unit> got = cut(*job, h.reader);
                    l.lock();
                    --w.cutting;
                    // The units are made about in the file's order, which the disk's read-ahead follows, but for
                    // those of a page larger than a slot: they are first, or the last thread would be alone with one.
                    for (Unit& u : got) {
                        if (u.bytes + kSnappySlack > kSlotBytes) w.units.push_front(std::move(u));
                        else w.units.push_back(std::move(u));
                    }
                    w.more.notify_all();
                } else if (!w.units.empty()) {
                    const Unit u = std::move(w.units.front());
                    w.units.pop_front();
                    l.unlock();
                    job = u.job;
                    make(u, h);
                } else {
                    return;
                }
            }
        } catch (const PageError& e) {
            w.fail(job, e.why);
        } catch (const std::bad_alloc&) {
            w.fail(job, "not enough host memory for a page");
        } catch (...) {
            w.fail(job, "a page doesn't decompress");
        }
    }

    // libcudf asks for a range to look at. With nothing to make it begins at once, as libcudf's own source
    // would; else run()'s first thread does it beside the others.
    void ask(const Range& r) {
        note(r.stream);
        if (!chunks.empty() || broken) return ranges.push_back(r);
        try {
            passing.add(r, looks, &slots()[0]);
        } catch (...) {
            broken = std::current_exception();
        }
    }
    void note(cudaStream_t s) {
        if (std::find(streams.begin(), streams.end(), s) == streams.end()) streams.push_back(s);
    }

    // Everything libcudf has asked for so far. When this throws, nothing is left that writes to its buffers.
    void run() {
        if (streams.empty() && own.empty() && !odd) return;
        Work w;
        w.todo = std::exchange(jobs, {});
        std::exception_ptr err = std::exchange(broken, nullptr);
        if (odd) w.error = HostPagesError{"", "an unexpected read", false};
        if (!w.error && !err) {
            int device = 0;
            cudaGetDevice(&device);
            const int n = int(std::min(size_t(threads), std::max(size_t(1), 8 * w.todo.size())));
            const auto pass_on = [&] {
                try {
                    for (const Range& r : ranges) passing.add(r, looks, &slots()[2 * size_t(n)]);
                    passing.finish(looks);
                } catch (...) {
                    err = std::current_exception();
                    w.fail(nullptr, "");
                }
            };
            with_threads(n, [&](int id) {
                if (id == 0) pass_on();
                take_part(w, id, device);
            });
        }
        passing.wait();
        ranges.clear();
        if (err) {
            try {
                std::rethrow_exception(err);
            } catch (const PageError& e) {
                if (!w.error || !w.error->needed) w.error = HostPagesError{"", e.why, false};
            } catch (...) {
                if (!w.error || !w.error->needed) w.error = HostPagesError{"", "a file can't be read", false};
            }
        }
        err = w.error ? std::make_exception_ptr(*w.error) : nullptr;
        for (auto& f : std::exchange(own, {})) {
            try {
                f.get();
            } catch (...) {
                if (!err) err = std::current_exception();
            }
        }
        if (!err && !passing.several.empty()) err = std::make_exception_ptr(HostPagesNeeded{passing.several});
        const std::vector<cudaStream_t> used = std::exchange(streams, {});
        if (!err) {
            done += int(w.todo.size());
            return;
        }
        for (cudaStream_t s : used) cudaStreamSynchronize(s);
        std::rethrow_exception(err);
    }
};

namespace {

// The place in `v`, ordered by `at`, of the first element that isn't before `x`.
template <class At>
size_t first_from(const std::vector<Chunk>& v, size_t from, size_t to, size_t x, At&& at) {
    const auto b = v.begin();
    return size_t(std::partition_point(b + std::ptrdiff_t(from), b + std::ptrdiff_t(to), [&](const Chunk& c) { return at(c) < x; }) - b);
}

// The part of HostPages::chunks or ::looks that is of one file.
struct Part { size_t from = 0, to = 0; };

// libcudf's source of a file, with chunks made here past its end.
class HostSource : public cudf::io::datasource {
public:
    HostSource(std::shared_ptr<HostPages> work, std::unique_ptr<cudf::io::datasource> file, const File& f, Part chunks, Part looks, size_t size)
        : work_(std::move(work)), file_(std::move(file)), f_(f), chunks_(chunks), looks_(looks), size_(size) {}

    ~HostSource() override { work_->passing.wait(); }  // (when libcudf stopped after asking, a read of file_ may be under way)
    HostSource(const HostSource&) = delete;
    HostSource& operator=(const HostSource&) = delete;

    size_t size() const override { return size_; }
    std::unique_ptr<buffer> host_read(size_t offset, size_t size) override { return file_->host_read(offset, size); }
    size_t host_read(size_t offset, size_t size, uint8_t* dst) override { return file_->host_read(offset, size, dst); }

    bool supports_device_read() const override { return true; }
    bool is_device_read_preferred(size_t) const override { return true; }
    // Only noted here; the work of all ranges is done when the first future is waited for.
    std::future<size_t> device_read_async(size_t offset, size_t size, uint8_t* dst, datasource_stream stream) override {
        if (offset <= f_.size && size <= f_.size - offset) {
            const auto end_of = [](const Chunk& c) { return c.at + c.len - 1; };
            const size_t from = first_from(work_->looks, looks_.from, looks_.to, offset, end_of);
            const size_t to = first_from(work_->looks, from, looks_.to, offset + size, [](const Chunk& c) { return c.at; });
            for (size_t i = from; i < to; ++i) {
                const Chunk& c = work_->looks[i];
                if (c.at < offset || c.len > offset + size - c.at) work_->odd = true;  // (a look needs all of it)
            }
            if (from == to && file_->is_device_read_preferred(size)) work_->own.push_back(file_->device_read_async(offset, size, dst, stream));
            else work_->ask({&f_, offset, size, dst, raw_stream(stream), from, to - from});
        } else {
            size_t found = 0;
            work_->note(raw_stream(stream));
            for (size_t i = first_from(work_->chunks, chunks_.from, chunks_.to, offset, [](const Chunk& c) { return c.vat; });
                 i < chunks_.to && found < size; ++i) {
                const Chunk& c = work_->chunks[i];
                if (c.vat != offset + found || c.vlen > size - found) break;
                work_->jobs.push_back({&c, dst + found, raw_stream(stream)});
                found += c.vlen;
            }
            if (found != size) work_->odd = true;
        }
        return std::async(std::launch::deferred, [work = work_, size] {
            work->run();
            return size;
        });
    }
    size_t device_read(size_t offset, size_t size, uint8_t* dst, datasource_stream stream) override {
        return device_read_async(offset, size, dst, stream).get();
    }
    std::unique_ptr<buffer> device_read(size_t offset, size_t size, datasource_stream stream) override {
        rmm::device_buffer out(size, stream);
        device_read(offset, size, static_cast<uint8_t*>(out.data()), stream);
        return buffer::create(std::move(out));
    }

private:
    std::shared_ptr<HostPages> work_;
    std::unique_ptr<cudf::io::datasource> file_;
    const File& f_;
    Part chunks_, looks_;
    size_t size_;
};

// ---------------------------------------------------------------- which chunks the host takes

struct Candidate {
    HostChunkId id;
    cudf::io::parquet::ColumnChunk* chunk;
    double page_ms = 0, bytes_ms = 0, host_ms = 0;
};

// What a codec costs. The GPU gives a page one thread block, so a set of pages takes the largest page's
// time (`page`, ms per MB, scales with the clock) or the work of all of them (`bytes`, ms per MB, scales
// with the whole GPU), whichever dominates; the sum is a good fit. Gzip's page time goes by the compressed
// size: it is spent on the symbols, and a page of long matches has few. The rest is what decompressing on
// four threads adds to moving the compressed bytes: `work` per uncompressed MB, `extra` per MB that wasn't
// in the file (the matches to copy, the longer trip over the bus), `each` per page (a zstd context).
// `fixed` is what a decompression step on the GPU takes at all: its kernels and round trips.
// Fitted on an NVIDIA T1000 and then on an RTX 5070, in case of doubt in the GPU's favour.
struct Cost { double page, bytes, work, extra, each, fixed; };
Cost cost_of(Compression c) {
    switch (c) {
    case Compression::SNAPPY: return {5, 0.07, 0.02, 0.35, 0.00015, 0.45};
    case Compression::ZSTD: return {9, 0.28, 0.13, 0, 0.0006, 1};
    default: return {130, 0.5, 0.7, 0, 0.0007, 0.45};  // gzip
    }
}
constexpr double kHostChunkMs = 0.003;  // a chunk on the host: its page headers and a copy of its own
constexpr double kT1000Clock = 1.395, kT1000Units = 14;

struct Gpu { double clock = 1, all = 1; };  // time on this GPU relative to the T1000's
const Gpu& gpu() {
    static const Gpu g = [] {
        Gpu r;
        int dev = 0, khz = 0, units = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&units, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && khz > 0 && units > 0) {
            r.clock = kT1000Clock / (khz / 1e6);
            r.all = r.clock * kT1000Units / units;
        }
        return r;
    }();
    return g;
}

// Where a chunk begins, by libcudf's rule: a dictionary offset of 0 is none.
int64_t chunk_at(const ColumnChunkMetaData& m) {
    return m.dictionary_page_offset == 0 ? m.data_page_offset : std::min(m.data_page_offset, m.dictionary_page_offset);
}

// Does a chunk lie in its file?
bool placed(const ColumnChunkMetaData& m, size_t file_size) {
    const int64_t at = chunk_at(m), size = int64_t(file_size), len = m.total_compressed_size;
    return at >= 4 && at <= size && len > 0 && len <= size - at;
}

// Can a chunk's footer entry be right? The host route replaces the offsets, the size and the codec of the
// chunks it takes, and what is wrong with them has to reach libcudf, whose error it is (or who does without
// the field). `rows`: of its row group; a row has at least one value.
bool sensible(const cudf::io::parquet::ColumnChunk& cc, int64_t rows, size_t file_size) {
    const auto& m = cc.meta_data;
    if (!cc.file_path.empty() || !placed(m, file_size)) return false;
    const int64_t at = chunk_at(m), len = m.total_compressed_size;
    if (m.data_page_offset - at >= len || (m.dictionary_page_offset != 0 && m.dictionary_page_offset != at)) return false;
    if (rows < 0 || m.num_values < rows || m.num_values > std::numeric_limits<int32_t>::max()) return false;
    return m.total_uncompressed_size > 0 && m.total_uncompressed_size / int64_t(most_per_byte(m.codec)) <= len;
}

// A chunk's number of data pages, if its footer says it, or 0.
double data_pages(const ColumnChunkMetaData& m) {
    double pages = 0;
    if (m.encoding_stats) {
        for (const auto& s : *m.encoding_stats) {
            if (s.page_type != cudf::io::parquet::PageType::DICTIONARY_PAGE) pages += s.count;
        }
    }
    return pages;
}

// About the uncompressed size of a chunk's largest page, and how many pages it has. The footer gives the
// dictionary page's place, and usually how many data pages there are, which are about equally large. For a
// writer that leaves the count out (DuckDB) the header of the first data page is read; a chunk under 64 KB
// isn't worth that.
struct Shape { double largest, pages; };
Shape shape_of(const ColumnChunkMetaData& m, const File& f, Reader& reader) {
    const double unc = double(m.total_uncompressed_size);
    const double dict = m.dictionary_page_offset != 0 ? std::min(unc, double(m.data_page_offset - m.dictionary_page_offset) * unc / double(m.total_compressed_size)) : 0;
    const double pages = data_pages(m);
    if (pages > 0) return {std::max(dict, (unc - dict) / pages), pages};
    if (unc <= 64 << 10) return {unc, 1};
    Window w(reader, f, size_t(chunk_at(m) + m.total_compressed_size));
    Page pg;
    header_at(w, size_t(m.data_page_offset), pg);
    return {std::max(dict, double(pg.unc)), std::max(1.0, (unc - dict) / std::max(1.0, double(pg.unc)))};
}

// What a chunk costs the host beyond moving its compressed bytes, on four threads.
double host_cost(const ColumnChunkMetaData& m, double pages) {
    const Cost t = cost_of(m.codec);
    const double unc = double(m.total_uncompressed_size) / 1e6, comp = double(m.total_compressed_size) / 1e6;
    return t.work * unc + t.extra * std::max(0.0, unc - comp) + t.each * pages;
}

// Moves the chunks that are faster on the host to the front of `c` and returns their number. A few large
// pages go to the host, many small ones stay on the GPU, and a file whose chunks are all cheap to
// decompress skips the GPU's decompression altogether: the chunks are sorted by their largest page, and
// the host takes as many from the top as make the two parts together cheapest.
size_t pick_faster(std::vector<Candidate>& c, const std::vector<File>& files, int threads) {
    double gpu_bytes = 0, fixed = 0;
    Reader reader;
    for (auto& k : c) {
        const auto& m = k.chunk->meta_data;
        const Cost t = cost_of(m.codec);
        const Shape p = shape_of(m, files[k.id.file], reader);
        const double part = m.codec == Compression::GZIP ? std::min(1.0, double(m.total_compressed_size) / double(m.total_uncompressed_size)) : 1;
        k.page_ms = gpu().clock * t.page * part * p.largest / 1e6;
        k.bytes_ms = gpu().all * t.bytes * double(m.total_uncompressed_size) / 1e6;
        k.host_ms = kHostChunkMs + 4.0 / std::min(threads, 4) * host_cost(m, p.pages);
        gpu_bytes += k.bytes_ms;
        fixed = std::max(fixed, t.fixed);
    }
    std::stable_sort(c.begin(), c.end(), [](const Candidate& a, const Candidate& b) { return a.page_ms > b.page_ms; });
    double host = 0, best = 0, none = 0;
    size_t take = 0;
    for (size_t k = 0; k <= c.size(); ++k) {
        const double total = host + (k < c.size() ? fixed + c[k].page_ms + gpu_bytes : 0);
        if (k == 0) none = best = total;
        else if (total < best) best = total, take = k;
        if (k < c.size()) host += c[k].host_ms, gpu_bytes -= c[k].bytes_ms;
    }
    return best < 0.85 * none ? take : 0;  // (a near tie stays on the GPU)
}

}  // namespace

HostPlan parquet_host_plan(const HostRequest& req, std::vector<std::unique_ptr<cudf::io::datasource>>& sources,
                           std::vector<FileMetaData>& metas) {
    HostPlan plan;
    const int cores = std::max(1, int(std::thread::hardware_concurrency()));
    const int threads = std::clamp(req.threads, 1, std::min(kMaxThreads, cores));
    auto work = std::make_shared<HostPages>();
    work->files.reserve(sources.size());
    for (size_t i = 0; i < sources.size(); ++i) work->files.push_back({req.paths[i], req.ids[i], sources[i].get(), sources[i]->size()});

    // the chunks of the columns that are read and have a codec the host knows, in file and column order
    const std::unordered_set<std::string> wanted(req.columns.begin(), req.columns.end());
    const std::set<HostChunkId> several(req.several.begin(), req.several.end());
    std::vector<Candidate> taken, rest;
    bool alone = req.use == HostUse::Alone;
    for (size_t i = 0; i < metas.size(); ++i) {
        for (size_t g = 0; g < metas[i].row_groups.size(); ++g) {
            auto& rg = metas[i].row_groups[g];
            for (size_t k = 0; k < rg.columns.size(); ++k) {
                auto& cc = rg.columns[k];
                const auto& m = cc.meta_data;
                if (rg.num_rows == 0 && m.num_values == 0) continue;
                if (m.path_in_schema.empty() || (!wanted.empty() && !wanted.count(m.path_in_schema[0]))) continue;
                if (!sensible(cc, rg.num_rows, work->files[i].size)) alone = true;
                if (!can_decode(m.codec) || !placed(m, work->files[i].size)) continue;
                const Candidate c{{i, g, k}, &cc};
                (several.count(c.id) ? taken : rest).push_back(c);
            }
        }
    }
    const auto chunk_of = [&](const Candidate& k) {
        const auto& m = k.chunk->meta_data;
        return Chunk{k.id, &work->files[k.id.file], size_t(chunk_at(m)), size_t(m.total_compressed_size), m.num_values, m.codec, several.count(k.id) > 0};
    };
    // what libcudf has to decompress in full or not at all, in the files' order (which is the footers', as a rule)
    const auto looks_of = [&](const std::vector<Candidate>& from) {
        std::vector<Chunk> looks;
        looks.reserve(from.size());
        for (const Candidate& k : from) {
            if (k.chunk->meta_data.codec != Compression::SNAPPY) looks.push_back(chunk_of(k));
        }
        const auto before = [](const Chunk& a, const Chunk& b) { return a.id.file != b.id.file ? a.id.file < b.id.file : a.at < b.at; };
        if (!std::is_sorted(looks.begin(), looks.end(), before)) std::sort(looks.begin(), looks.end(), before);
        return looks;
    };
    if (!alone) {
        work->looks = looks_of(rest);  // (two chunks in the same bytes make no sense either)
        alone = std::adjacent_find(work->looks.begin(), work->looks.end(), [](const Chunk& a, const Chunk& b) {
            return a.id.file == b.id.file && b.at < a.at + a.len; }) != work->looks.end();
    }
    if (alone) {
        rest.insert(rest.end(), taken.begin(), taken.end());
        const std::vector<Chunk> looks = looks_of(rest);
        each_index(threads, looks.size(), [&](size_t k) {
            Reader reader;
            const char* why = "it has several gzip members or zstd frames, and this file is read by libcudf alone";
            try {
                if (!look_at(looks[k], reader)) return;
            } catch (const PageError& e) {
                why = e.why;
            }
            throw HostPagesError{looks[k].file->path, why, true};
        });
        return plan;
    }
    if (rest.empty() && taken.empty()) return plan;

    size_t take = 0;
    if (req.use == HostUse::All) {
        take = rest.size();
    } else if (req.use == HostUse::Rule) {
        try {
            take = pick_faster(rest, work->files, threads);
        } catch (const PageError& e) {
            throw HostPagesError{"", e.why, false};
        }
    }
    if (take > 0) {
        taken.insert(taken.end(), rest.begin(), rest.begin() + std::ptrdiff_t(take));
        rest.erase(rest.begin(), rest.begin() + std::ptrdiff_t(take));
        work->looks = looks_of(rest);
    }
    if (taken.empty() && work->looks.empty()) return plan;
    plan.taken = !taken.empty();

    // their places past the end of each file, in file and column order, so that the chunks of a row group
    // are one range
    std::sort(taken.begin(), taken.end(), [](const Candidate& a, const Candidate& b) { return a.id < b.id; });
    std::vector<size_t> end(sources.size());
    for (size_t i = 0; i < end.size(); ++i) end[i] = (work->files[i].size + 63) & ~size_t(63);
    double cost = 0;
    Reader reader;
    for (const Candidate& k : taken) {
        auto& m = k.chunk->meta_data;
        Chunk c = chunk_of(k);
        // The new headers can be a few bytes longer than the old ones. (The exact size of a chunk that has to
        // come this way, as nothing else can read it when the footer is a little off.)
        c.vlen = size_t(m.total_uncompressed_size) + 4096 + size_t(m.total_uncompressed_size) / 256;
        if (c.needed) {
            try {
                c.vlen = pages_of(c, reader).second;
            } catch (const PageError& e) {
                throw HostPagesError{c.file->path, e.why, true};
            }
        }
        c.vlen = (c.vlen + 7) & ~size_t(7);
        c.vat = end[k.id.file];
        end[k.id.file] += c.vlen;
        cost += 0.3 * double(m.total_compressed_size) / 1e6 + 4 * host_cost(m, 1);

        m.data_page_offset = int64_t(c.vat) + (m.data_page_offset - int64_t(c.at));
        if (m.dictionary_page_offset != 0) m.dictionary_page_offset = int64_t(c.vat);
        m.total_compressed_size = int64_t(c.vlen);
        m.codec = Compression::UNCOMPRESSED;
        work->chunks.push_back(std::move(c));
    }
    // a thread for every 0.7 ms of work: starting one costs about 0.05 ms, and a CUDA call from it more
    work->threads = req.use == HostUse::All ? threads : std::min(threads, 1 + int(std::min(cost / 0.7, 64.0)));
    work->read_ahead();

    // the page index gives the pages' places in the real file
    if (!taken.empty()) for (auto& md : metas) {
        for (auto& rg : md.row_groups) {
            for (auto& cc : rg.columns) {
                cc.offset_index.reset();
                cc.column_index.reset();
                cc.offset_index_offset = cc.column_index_offset = 0;
                cc.offset_index_length = cc.column_index_length = 0;
            }
        }
    }
    const auto part_of = [](const std::vector<Chunk>& v, size_t file) {
        const auto from = std::partition_point(v.begin(), v.end(), [&](const Chunk& c) { return c.id.file < file; });
        const auto to = std::partition_point(from, v.end(), [&](const Chunk& c) { return c.id.file == file; });
        return Part{size_t(from - v.begin()), size_t(to - v.begin())};
    };
    for (size_t i = 0; i < sources.size(); ++i) {
        sources[i] = std::make_unique<HostSource>(work, std::move(sources[i]), work->files[i], part_of(work->chunks, i), part_of(work->looks, i), end[i]);
    }
    plan.work = std::move(work);
    return plan;
}

int parquet_host_chunks(const HostPlan& plan) { return plan.work ? plan.work->done : 0; }

HostSimulate parquet_host_simulate(HostSimulate what) {
    parquet_host_release();
    return std::exchange(simulated, what);
}

size_t parquet_host_pinned() {
    size_t n = 0;
    for (const Slot& s : slots()) n += s.p && s.pinned ? kSlotBytes : 0;
    return n;
}

size_t parquet_host_release() {
    size_t n = 0;
    for (Slot& s : slots()) n += s.release();
    return n;
}

}  // namespace cuplyr
