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
// the first frame of a zstd page, and says nothing (#424). needs_host() finds them, once libcudf has read
// the file and before it decompresses; the read then starts again.
//
// A page this file doesn't take (a malformed header, sizes that don't fit, bytes that don't
// decompress) throws HostPagesError, and the caller reads the files with libcudf alone: every error of
// a bad file is libcudf's own. The one exception is a page that had to come this way.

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
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <deque>
#include <exception>
#include <future>
#include <limits>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_set>
#include <utility>

namespace cuplyr {

namespace {

using cudf::io::parquet::ColumnChunkMetaData;
using cudf::io::parquet::Compression;
using cudf::io::parquet::FileMetaData;

#if CUPLYR_CUDF_NEW_API
using ds_stream = cuda::stream_ref;
#else
using ds_stream = rmm::cuda_stream_view;
#endif

constexpr size_t kSlotBytes = size_t(5) << 18;    // a pinned slot (1.25 MB); a larger page goes through the heap
constexpr size_t kUnitBytes = size_t(512) << 10;  // pages are handed out in runs of about this much output
constexpr size_t kReadAhead = size_t(128) << 10;
constexpr int kMaxThreads = 16;

// ---------------------------------------------------------------- codecs

// Its host decoders check their input and throw. LZ4 has none.
bool can_decode(Compression c) { return c == Compression::SNAPPY || c == Compression::GZIP || c == Compression::ZSTD; }

// The most a byte of compressed data can stand for. (A page that claims more is damaged, and is refused
// before memory is taken for it.)
size_t most_per_byte(Compression c) {
    switch (c) {
    case Compression::SNAPPY: return 32;         // 64 bytes from a 3-byte copy
    case Compression::GZIP: return 1040;         // 258 bytes from 2 bits
    default: return size_t(1) << 17;             // a zstd block: 128 KB from 4 bytes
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

struct File {
    std::string path;
    int fd = -1;
    size_t size = 0;
    // libcudf has parsed the footer of `id`: a path that names another file by now, or a file written to
    // since, would give pages that don't belong to that footer.
    File(const std::string& name, const FileId& id) : path(name), fd(::open(name.c_str(), O_RDONLY | O_CLOEXEC)) {
        struct stat st;
        if (fd < 0) throw PageError{"it can't be opened"};
        if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || !id.same(st)) {
            ::close(fd);
            throw PageError{"it changed while it was read"};
        }
        size = size_t(st.st_size);
    }
    ~File() { ::close(fd); }
    File(const File&) = delete;
    File& operator=(const File&) = delete;

    void read(size_t off, size_t n, uint8_t* d) const {
        if (off > size || n > size - off) throw PageError{"it is shorter than its footer says"};
        while (n > 0) {
            const ssize_t k = ::pread(fd, d, n, off_t(off));
            if (k < 0 && errno == EINTR) continue;
            if (k <= 0) throw PageError{"it can't be read"};
            d += k, off += size_t(k), n -= size_t(k);
        }
    }
    // Is some of a range not in the page cache? (Not only its end: reading the footer brings in what lies
    // before it.)
    bool cold(size_t off, size_t n) const {
#ifdef RWF_NOWAIT
        if (n == 0) return false;
        for (size_t at : {off, off + n / 2, off + n - 1}) {
            char c;
            iovec v{&c, 1};
            if (preadv2(fd, &v, 1, off_t(at), RWF_NOWAIT) < 0 && errno == EAGAIN) return true;
        }
        return false;
#else
        return false;
#endif
    }
    // Starts reading a cold range. In pieces: the kernel cuts each request to its read-ahead window
    // (128 KB unless set otherwise) and forgets the rest.
    void prefetch(size_t off, size_t n) const {
        if (!cold(off, n)) return;
        for (size_t k = 0; k < n; k += kReadAhead) {
            posix_fadvise(fd, off_t(off + k), off_t(std::min(kReadAhead, n - k)), POSIX_FADV_WILLNEED);
        }
    }
};

struct Chunk {                      // a column chunk the host decompresses
    std::shared_ptr<const File> file;
    size_t at = 0, len = 0;         // in the real file
    int64_t values = 0;
    Compression codec = Compression::UNCOMPRESSED;
    bool needed = false;            // see HostPagesError
    size_t vat = 0, vlen = 0;       // where libcudf sees it
};

// A look at a file through a KB of it, for small pieces that lie close together. (4 KB made the look at
// every page a third slower, 512 bytes made it two reads per gzip page.)
constexpr size_t kWindow = 1024;
struct Window {
    const File& file;
    size_t end;            // nothing past this is read
    size_t from = 0, to = 0;
    Buffer buf;
    Window(const File& f, size_t limit) : file(f), end(limit) {}
    // The `n` bytes at `at`, or nullptr when they aren't all before the end.
    const uint8_t* get(size_t at, size_t n) {
        if (at > end || n > end - at) return nullptr;
        if (at < from || at + n > to) {
            const size_t len = std::min(std::max(n, kWindow), end - at);
            to = 0;
            file.read(at, len, buf.need(len));
            from = at, to = at + len;
        }
        return buf.p.get() + (at - from);
    }
    size_t left(size_t at) const { return to - at; }  // bytes there from `at` on, after get(at, ...)
};

// Reads the header of the page at `at`; returns its length.
size_t header_at(Window& w, size_t at, Page& pg) {
    const uint8_t* p = w.get(at, std::min(size_t(512), w.end - at));
    for (size_t n = w.left(at);; n = std::min(n * 16, w.end - at), p = w.get(at, n)) {
        try {
            return parse_page_header(p, n, pg);
        } catch (const PageHeaderShort&) {
            // (long statistics)
            if (n == w.end - at || n > (size_t(1) << 24)) throw PageError{"a page header runs past its column chunk"};
        }
    }
}

// Calls on(page, window) for the pages of a chunk, in order, until it returns false.
template <class F>
void each_page(const Chunk& c, F&& on) {
    Window w(*c.file, c.at + c.len);
    size_t at = c.at;
    for (int64_t seen = 0; seen < c.values;) {
        if (at >= w.end) throw PageError{"a column chunk ends before its last value"};
        Page pg;
        pg.in = at + header_at(w, at, pg);
        if (pg.comp > w.end - pg.in) throw PageError{"a page runs past its column chunk"};
        at = pg.in + pg.comp;
        seen += pg.values;
        if (!on(pg, w)) return;
    }
}

// Would libcudf decompress only a part of some page? One small read per page: the end of a page and the
// header of the next lie together. A chunk whose pages can't be followed is left to libcudf.
bool needs_host(const Chunk& c) {
    bool several = false;
    try {
        each_page(c, [&](const Page& pg, Window& w) {
            const size_t at = pg.in + pg.raw, n = pg.comp - pg.raw, want = pg.unc - pg.raw;
            if (!pg.packed || want == 0) return true;
            if (c.codec == Compression::ZSTD) {
                several = zstd_several(at, n, want, [&w](size_t off, size_t len) { return w.get(off, len); });
            } else {
                const size_t front = std::min(n, kGzipFront);
                several = n < kGzipLeast || gzip_second(w.get(at, front), front) || !gzip_last_is(w.get(at + n - 4, 4), want);
            }
            return !several;
        });
    } catch (const PageError&) {
    }
    return several;
}

// The pages of a chunk, each with its place in the chunk made here, and that chunk's size.
std::pair<std::vector<Page>, size_t> pages_of(const Chunk& c) {
    std::vector<Page> pages;
    size_t out = 0;
    each_page(c, [&](Page& pg, Window&) {
        const size_t n = pg.comp - pg.raw, want = pg.unc - pg.raw;
        if (pg.packed ? want / most_per_byte(c.codec) > n : want != n) throw PageError{"a page of an impossible size"};
        pg.out = out;
        out += pg.head.size() + pg.unc;
        pages.push_back(std::move(pg));
        return true;
    });
    return {std::move(pages), out};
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
        for (int i = 1; i < n; ++i) pool.emplace_back([&f, i] { f(i); });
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

// ---------------------------------------------------------------- chunks left to libcudf

constexpr double kLookMs = 0.0005;  // needs_host() per page, on one thread

// A chunk to look at. Its file is opened for the look only.
struct Look {
    std::string path;
    FileId id;
    size_t file;       // the files' order
    Chunk chunk;       // (without its file)
    double pages;      // about
};

// needs_host() of each. In parts, so that not every file is open at once.
std::vector<char> look_at(const std::vector<Look>& all, int threads) {
    std::vector<char> hit(all.size(), 0);
    constexpr size_t kPart = 256;
    for (size_t from = 0; from < all.size(); from += kPart) {
        const size_t n = std::min(kPart, all.size() - from);
        std::vector<Chunk> part;
        double ms = 0;
        for (size_t k = 0; k < n; ++k) {
            const Look& l = all[from + k];
            Chunk c = l.chunk;
            if (k > 0 && all[from + k - 1].file == l.file) {
                c.file = part.back().file;
            } else {
                try {
                    c.file = std::make_shared<const File>(l.path, l.id);
                } catch (const PageError& e) {
                    throw HostPagesError{l.path, e.why, false};
                }
            }
            part.push_back(std::move(c));
            ms += kLookMs * l.pages;
        }
        // (a thread for every 0.3 ms: starting more made ordinary files slower)
        each_index(std::min(threads, 1 + int(std::min(ms / 0.3, 64.0))), n, [&](size_t k) { hit[from + k] = needs_host(part[k]); });
    }
    return hit;
}

// ---------------------------------------------------------------- pinned slots

// Two slots per thread, kept between reads (10 MB with the default four threads) and never freed: CUDA
// may be gone at exit. They need no lock. A read runs on R's one thread, from the .Call to its return,
// and HostPages::run() joins its threads before it returns, so thread i of the one run there can be is
// alone with slots 2i and 2i + 1. A copy that is still under way from the last run is waited for.
struct Slot {
    uint8_t* p = nullptr;
    cudaEvent_t done = nullptr;
    bool pending = false;
};
Slot* slots() {
    static Slot* s = new Slot[2 * kMaxThreads];
    return s;
}

void check(cudaError_t e, const char* why) {
    if (e != cudaSuccess) throw PageError{why};
}

// A thread's way to the device.
struct Lane {
    Slot* mine;
    int turn = 0;
    // The slot to fill next.
    uint8_t* open() {
        Slot& s = mine[turn];
        if (!s.p) check(cudaMallocHost(reinterpret_cast<void**>(&s.p), kSlotBytes), "no pinned memory");
        if (!s.done) check(cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming), "no CUDA event");
        if (s.pending) check(cudaEventSynchronize(s.done), "a copy to the GPU failed");
        s.pending = false;
        return s.p;
    }
    // Queues the copy of its first `n` bytes.
    void send(uint8_t* dst, size_t n, cudaStream_t stream) {
        Slot& s = mine[turn];
        check(cudaMemcpyAsync(dst, s.p, n, cudaMemcpyHostToDevice, stream), "a copy to the GPU failed");
        const cudaError_t e = cudaEventRecord(s.done, stream);
        if (e != cudaSuccess) {  // (nothing would tell when the slot is free again)
            cudaStreamSynchronize(stream);
            check(e, "a copy to the GPU failed");
        }
        s.pending = true;
        turn ^= 1;
    }
};

}  // namespace

// ---------------------------------------------------------------- one read's work

struct HostPages {
    using Source = cudf::io::datasource;

    // A range libcudf asked for: one of the chunks made here, or `len` bytes at `at` of a file.
    struct Job {
        const Chunk* chunk;
        Source* file;
        size_t at, len;
        uint8_t* dst;
        cudaStream_t stream;
    };
    // A piece of a job for one thread: a run of pages, or a range of the file.
    struct Unit {
        const Job* job;
        std::vector<Page> pages;
        size_t at, len;     // in the file
        size_t bytes;       // on the device
    };

    int threads = 1;
    std::vector<Chunk> chunks;            // of all files, in file and column order
    std::vector<Job> jobs;                // asked for and not done yet
    std::vector<std::future<size_t>> own; // reads that libcudf's own sources do
    int done = 0;                         // chunks decompressed
    bool odd = false;                     // libcudf asked for something that isn't whole chunks
    std::vector<Look> looks;              // chunks left to libcudf, not looked at yet
    int look_threads = 1;
    std::thread reader;

    HostPages() = default;
    HostPages(const HostPages&) = delete;
    HostPages& operator=(const HostPages&) = delete;
    ~HostPages() {
        if (reader.joinable()) reader.join();
    }

    // A cold file: the disk starts on the chunks while libcudf gets ready for its first read. (On one
    // thread: two or four were slower, they wait for each other in the page cache.)
    void read_ahead() {
        const size_t step = 1 + chunks.size() / 16;  // (a look at some of them)
        bool cold = false;
        for (size_t i = 0; i < chunks.size() && !cold; i += step) cold = chunks[i].file->cold(chunks[i].at, chunks[i].len);
        if (!cold) return;
        try {
            reader = std::thread([this] {
                for (const Chunk& c : chunks) c.file->prefetch(c.at, c.len);
            });
        } catch (const std::exception&) {  // (no thread: the pages are read when they are needed)
        }
    }

    // What the threads of one run share.
    struct Work {
        std::vector<const Job*> chunks;   // to be cut into units, the first `next` are taken
        size_t next = 0;
        int cutting = 0;                  // threads that are at it
        std::deque<Unit> units;
        std::optional<HostPagesError> error;
        std::mutex mu;
        std::condition_variable more;

        void fail(const Job* j, const char* why) {
            const std::lock_guard<std::mutex> l(mu);
            const bool known = j != nullptr && j->chunk != nullptr;
            // (a needed chunk's error is the one that counts)
            if (!error || (known && j->chunk->needed && !error->needed)) {
                error = HostPagesError{known ? j->chunk->file->path : std::string(), why, known && j->chunk->needed};
            }
            more.notify_all();
        }
    };

    static std::vector<Unit> cut(const Job& j) {
        const Chunk& c = *j.chunk;
        auto [pages, bytes] = pages_of(c);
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

    static void make(const Unit& u, Lane& lane, Buffer& in, Buffer& large) {
        const Job& j = *u.job;
        if (!j.chunk) {
            uint8_t* const to = lane.open();
            if (j.file->host_read(u.at, u.len, to) != u.len) throw PageError{"it can't be read"};
            return lane.send(j.dst + (u.at - j.at), u.len, j.stream);
        }
        const Chunk& c = *j.chunk;
        c.file->read(u.at, u.len, in.need(u.len));
        const bool fits = u.bytes + kSnappySlack <= kSlotBytes;
        uint8_t* const made = fits ? lane.open() : large.need(u.bytes + kSnappySlack);
        uint8_t* o = made;
        for (const Page& pg : u.pages) {
            const uint8_t* s = in.p.get() + (pg.in - u.at);
            std::memcpy(o, pg.head.data(), pg.head.size());
            o += pg.head.size();
            const size_t plain = pg.packed ? pg.raw : pg.unc;
            if (plain > 0) std::memcpy(o, s, plain);
            if (pg.packed) decode(c.codec, s + pg.raw, pg.comp - pg.raw, o + pg.raw, pg.unc - pg.raw);
            o += pg.unc;
        }
        uint8_t* const dst = j.dst + u.pages.front().out;
        if (fits) return lane.send(dst, u.bytes, j.stream);
        for (size_t k = 0; k < u.bytes; k += kSlotBytes) {
            const size_t n = std::min(kSlotBytes, u.bytes - k);
            std::memcpy(lane.open(), made + k, n);
            lane.send(dst + k, n, j.stream);
        }
    }

    // One thread's part: cut chunks into units while there are any, then make units.
    static void take_part(Work& w, int id, int device) {
        Lane lane{slots() + 2 * id};
        Buffer in, large;
        const Job* job = nullptr;
        try {
            if (id > 0) check(cudaSetDevice(device), "no CUDA device");  // (a new thread starts on device 0)
            for (;;) {
                std::unique_lock<std::mutex> l(w.mu);
                w.more.wait(l, [&w] { return w.error || w.next < w.chunks.size() || !w.units.empty() || w.cutting == 0; });
                if (w.error) return;
                if (w.next < w.chunks.size()) {
                    job = w.chunks[w.next++];
                    ++w.cutting;
                    l.unlock();
                    std::vector<Unit> got = cut(*job);
                    l.lock();
                    --w.cutting;
                    for (Unit& u : got) {
                        // in file order, which the disk's read-ahead follows; only a page larger than a slot
                        // goes first, so that no thread starts on one when the others are done
                        if (u.bytes + kSnappySlack > kSlotBytes) w.units.push_front(std::move(u));
                        else w.units.push_back(std::move(u));
                    }
                    w.more.notify_all();
                } else if (!w.units.empty()) {
                    const Unit u = std::move(w.units.front());
                    w.units.pop_front();
                    l.unlock();
                    job = u.job;
                    make(u, lane, in, large);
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

    void look() {
        const std::vector<Look> all = std::exchange(looks, {});
        if (all.empty()) return;
        const std::vector<char> hit = look_at(all, look_threads);
        if (std::find(hit.begin(), hit.end(), 1) != hit.end()) throw HostPagesNeeded{};
    }

    // Everything libcudf has asked for so far. When this throws, nothing is left that writes to its buffers.
    void run() {
        std::exception_ptr err;
        const std::vector<Job> todo = std::exchange(jobs, {});
        try {
            if (!todo.empty() || odd) run(todo);
        } catch (...) {
            err = std::current_exception();
        }
        for (auto& f : std::exchange(own, {})) {
            try {
                f.get();
            } catch (...) {
                if (!err) err = std::current_exception();
            }
        }
        if (!err) {
            try {
                look();
            } catch (...) {
                err = std::current_exception();
            }
        }
        if (!err) return;
        for (const Job& j : todo) cudaStreamSynchronize(j.stream);
        std::rethrow_exception(err);
    }

    void run(const std::vector<Job>& todo) {
        if (odd) throw HostPagesError{"", "an unexpected read", false};
        Work w;
        for (const Job& j : todo) {
            if (j.chunk) {
                w.chunks.push_back(&j);
                continue;
            }
            for (size_t k = 0; k < j.len; k += kSlotBytes) {
                const size_t n = std::min(kSlotBytes, j.len - k);
                w.units.push_back(Unit{&j, {}, j.at + k, n, n});
            }
        }
        int device = 0;
        cudaGetDevice(&device);
        const size_t most = 8 * w.chunks.size() + w.units.size();
        with_threads(int(std::min(size_t(threads), most)), [&](int id) { take_part(w, id, device); });
        if (w.error) throw *w.error;
        done += int(w.chunks.size());
    }
};

namespace {

// libcudf's source of a file, with chunks made here past its end.
class HostSource : public cudf::io::datasource {
public:
    HostSource(std::shared_ptr<HostPages> work, std::unique_ptr<cudf::io::datasource> file, size_t first, size_t count, size_t size)
        : work_(std::move(work)), file_(std::move(file)), first_(first), count_(count), size_(size) {}

    size_t size() const override { return size_; }
    std::unique_ptr<buffer> host_read(size_t offset, size_t size) override { return file_->host_read(offset, size); }
    size_t host_read(size_t offset, size_t size, uint8_t* dst) override { return file_->host_read(offset, size, dst); }

    bool supports_device_read() const override { return true; }
    bool is_device_read_preferred(size_t) const override { return true; }
    // Only noted here; the work of all ranges is done when the first future is waited for.
    std::future<size_t> device_read_async(size_t offset, size_t size, uint8_t* dst, ds_stream stream) override {
        if (offset + size <= file_->size()) {
            // (small ranges are cheaper together than one by one)
            if (file_->is_device_read_preferred(size)) work_->own.push_back(file_->device_read_async(offset, size, dst, stream));
            else work_->jobs.push_back({nullptr, file_.get(), offset, size, dst, raw_stream(stream)});
        } else {
            size_t found = 0;
            for (size_t i = first_; i < first_ + count_; ++i) {
                const Chunk& c = work_->chunks[i];
                if (c.vat >= offset && c.vat + c.vlen <= offset + size) {
                    found += c.vlen;
                    work_->jobs.push_back({&c, nullptr, 0, 0, dst + (c.vat - offset), raw_stream(stream)});
                }
            }
            if (found != size) work_->odd = true;
        }
        return std::async(std::launch::deferred, [work = work_, size] {
            work->run();
            return size;
        });
    }
    size_t device_read(size_t offset, size_t size, uint8_t* dst, ds_stream stream) override {
        return device_read_async(offset, size, dst, stream).get();
    }
    std::unique_ptr<buffer> device_read(size_t offset, size_t size, ds_stream stream) override {
        rmm::device_buffer out(size, stream);
        device_read(offset, size, static_cast<uint8_t*>(out.data()), stream);
        return buffer::create(std::move(out));
    }

private:
    std::shared_ptr<HostPages> work_;
    std::unique_ptr<cudf::io::datasource> file_;
    size_t first_, count_, size_;
};

// ---------------------------------------------------------------- which chunks the host takes

struct Candidate {
    size_t file;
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

bool has_dictionary(const ColumnChunkMetaData& m) {
    return m.dictionary_page_offset > 0 && m.dictionary_page_offset < m.data_page_offset;
}
int64_t chunk_at(const ColumnChunkMetaData& m) { return has_dictionary(m) ? m.dictionary_page_offset : m.data_page_offset; }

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
template <class Open>
Shape shape_of(const ColumnChunkMetaData& m, Open&& open) {
    const double unc = double(m.total_uncompressed_size);
    const double dict = has_dictionary(m) ? std::min(unc, double(m.data_page_offset - m.dictionary_page_offset) * unc / double(m.total_compressed_size)) : 0;
    const double pages = data_pages(m);
    if (pages > 0) return {std::max(dict, (unc - dict) / pages), pages};
    if (unc <= 64 << 10) return {unc, 1};
    const File& f = open();
    Window w(f, std::min(f.size, size_t(chunk_at(m) + m.total_compressed_size)));
    if (size_t(m.data_page_offset) >= w.end) throw PageError{"a column chunk outside its file"};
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
template <class Open>
size_t pick_faster(std::vector<Candidate>& c, int threads, Open&& open) {
    double gpu_bytes = 0, fixed = 0;
    for (auto& k : c) {
        const auto& m = k.chunk->meta_data;
        const Cost t = cost_of(m.codec);
        const Shape p = shape_of(m, [&]() -> const File& { return open(k.file); });
        const double part = m.codec == Compression::GZIP ? std::min(1.0, double(m.total_compressed_size) / double(m.total_uncompressed_size)) : 1;
        k.page_ms = gpu().clock * t.page * part * p.largest / 1e6;
        k.bytes_ms = gpu().all * t.bytes * double(m.total_uncompressed_size) / 1e6;
        k.host_ms = kHostChunkMs + 4.0 / std::min(threads, 4) * host_cost(m, p.pages);
        if (m.codec != Compression::SNAPPY) k.bytes_ms += kLookMs / std::min(threads, 4) * p.pages;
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

// Can a row of `rg` meet every condition, going by the footer's statistics? The rules of libcudf's own
// filter; a wrong guess is caught by the caller, who compares the number of row groups.
bool may_match(const cudf::io::parquet::RowGroup& rg, const std::vector<HostBound>& filter) {
    const auto bound = [](const auto& cur, const auto& old, cudf::io::parquet::Type type, int64_t& v) {
        const auto& b = cur ? cur : old;
        if (!b) return false;
        int32_t i;
        if (type == cudf::io::parquet::Type::INT32 && b->size() == sizeof(i)) {
            std::memcpy(&i, b->data(), sizeof(i));
            v = i;
            return true;
        }
        if (type != cudf::io::parquet::Type::INT64 || b->size() != sizeof(v)) return false;
        std::memcpy(&v, b->data(), sizeof(v));
        return true;
    };
    for (const auto& f : filter) {
        for (const auto& cc : rg.columns) {
            const auto& m = cc.meta_data;
            if (m.path_in_schema.size() != 1 || m.path_in_schema[0] != f.column) continue;
            const auto& s = m.statistics;
            int64_t lo, hi;
            if (!bound(s.min_value, s.min, m.type, lo) || !bound(s.max_value, s.max, m.type, hi)) break;
            const int64_t v = f.value;
            const bool can = f.op == "EQUAL"           ? lo <= v && v <= hi
                             : f.op == "NOT_EQUAL"     ? lo != v || hi != v
                             : f.op == "LESS"          ? lo < v
                             : f.op == "LESS_EQUAL"    ? lo <= v
                             : f.op == "GREATER"       ? hi > v
                             : f.op == "GREATER_EQUAL" ? hi >= v
                                                       : true;
            if (!can) return false;
            break;
        }
    }
    return true;
}

}  // namespace

HostPlan parquet_host_plan(const HostRequest& req, std::vector<std::unique_ptr<cudf::io::datasource>>& sources,
                           std::vector<FileMetaData>& metas) {
    HostPlan plan;
    const int cores = std::max(1, int(std::thread::hardware_concurrency()));
    const int threads = std::clamp(req.threads, 1, std::min(kMaxThreads, cores));

    // the chunks that are read and have a codec the host knows
    const std::unordered_set<std::string> wanted(req.columns.begin(), req.columns.end());
    std::vector<Candidate> rest, taken;
    int64_t rows = req.num_rows < 0 || !req.filter.empty() ? std::numeric_limits<int64_t>::max() : req.num_rows;
    for (size_t i = 0; i < metas.size(); ++i) {
        for (auto& rg : metas[i].row_groups) {
            if (rows <= 0) break;
            if (!may_match(rg, req.filter)) continue;
            rows -= std::max<int64_t>(rg.num_rows, 0);
            ++plan.row_groups;
            for (auto& cc : rg.columns) {
                const auto& m = cc.meta_data;
                if (!can_decode(m.codec) || m.path_in_schema.empty() || (!wanted.empty() && !wanted.count(m.path_in_schema[0]))) continue;
                // (what makes no sense is libcudf's to refuse)
                const int64_t at = chunk_at(m), size = int64_t(sources[i]->size());
                if (!cc.file_path.empty() || m.num_values <= 0 || m.total_uncompressed_size <= 0 || m.total_uncompressed_size > (int64_t(1) << 40) ||
                    at < 4 || at > size || m.total_compressed_size <= 0 || m.total_compressed_size > size - at) continue;
                rest.push_back({i, &cc});
            }
        }
    }
    if (rest.empty()) return plan;

    std::vector<std::shared_ptr<const File>> files(metas.size());
    const auto open = [&](size_t i) -> const File& {
        if (!files[i]) {
            try {
                files[i] = std::make_shared<const File>(req.paths[i], req.ids[i]);
            } catch (const PageError& e) {
                throw HostPagesError{req.paths[i], e.why, false};
            }
        }
        return *files[i];
    };
    const auto chunk_of = [](const Candidate& k) {
        const auto& m = k.chunk->meta_data;
        return Chunk{nullptr, size_t(chunk_at(m)), size_t(m.total_compressed_size), m.num_values, m.codec};
    };

    size_t take = 0;
    if (req.use == HostUse::All) {
        take = rest.size();
    } else if (req.use == HostUse::Rule && req.num_rows < 0) {
        try {
            take = pick_faster(rest, threads, open);
        } catch (const PageError& e) {
            throw HostPagesError{"", e.why, false};
        }
    }
    taken.assign(rest.begin(), rest.begin() + std::ptrdiff_t(take));
    rest.erase(rest.begin(), rest.begin() + std::ptrdiff_t(take));

    // the others, if libcudf can't be trusted with them
    auto work = std::make_shared<HostPages>();
    std::unordered_set<const cudf::io::parquet::ColumnChunk*> needed;
    rest.erase(std::remove_if(rest.begin(), rest.end(), [](const Candidate& k) { return k.chunk->meta_data.codec == Compression::SNAPPY; }), rest.end());
    std::stable_sort(rest.begin(), rest.end(), [](const Candidate& a, const Candidate& b) { return a.file < b.file; });
    for (const Candidate& k : rest) {
        const auto& m = k.chunk->meta_data;
        work->looks.push_back({req.paths[k.file], req.ids[k.file], k.file, chunk_of(k), std::max(1.0, data_pages(m))});
    }
    work->look_threads = req.threads > 0 ? threads : 1;
    if (req.look_first) {
        const std::vector<char> hit = look_at(std::exchange(work->looks, {}), work->look_threads);
        for (size_t k = 0; k < rest.size(); ++k) {
            if (!hit[k]) continue;
            taken.push_back(rest[k]);
            needed.insert(rest[k].chunk);
        }
    }
    if (taken.empty() && work->looks.empty()) return plan;
    plan.needed = !needed.empty();

    // their places past the end of each file, in file and column order, so that the chunks of a row group
    // are one range
    std::sort(taken.begin(), taken.end(), [](const Candidate& a, const Candidate& b) { return a.file != b.file ? a.file < b.file : a.chunk < b.chunk; });
    std::vector<size_t> end(files.size()), first(files.size()), count(files.size());
    for (size_t i = 0; i < files.size(); ++i) end[i] = (sources[i]->size() + 63) & ~size_t(63);
    double cost = 0;
    for (const Candidate& k : taken) {
        auto& m = k.chunk->meta_data;
        Chunk c = chunk_of(k);
        open(k.file);
        c.file = files[k.file];
        c.needed = needed.count(k.chunk) > 0;
        // The new headers can be a few bytes longer than the old ones. (The exact size of a chunk that has to
        // come this way, as nothing else can read it when the footer is a little off.)
        c.vlen = size_t(m.total_uncompressed_size) + 4096 + size_t(m.total_uncompressed_size) / 256;
        if (c.needed) {
            try {
                c.vlen = pages_of(c).second;
            } catch (const PageError& e) {
                throw HostPagesError{c.file->path, e.why, true};
            }
        }
        c.vlen = (c.vlen + 7) & ~size_t(7);
        c.vat = end[k.file];
        end[k.file] += c.vlen;
        if (count[k.file]++ == 0) first[k.file] = work->chunks.size();
        cost += 0.3 * double(m.total_compressed_size) / 1e6 + 4 * host_cost(m, 1);

        // (the reader goes from the lower of the two offsets on, and finds the pages by their headers)
        const bool dict = has_dictionary(m);
        m.data_page_offset = int64_t(c.vat) + (dict ? m.data_page_offset - m.dictionary_page_offset : 0);
        m.dictionary_page_offset = dict ? int64_t(c.vat) : 0;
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
    for (size_t i = 0; i < files.size(); ++i) {
        sources[i] = std::make_unique<HostSource>(work, std::move(sources[i]), first[i], count[i], end[i]);
    }
    plan.work = std::move(work);
    return plan;
}

void parquet_host_finish(const HostPlan& plan) {
    if (plan.work) plan.work->look();
}

int parquet_host_chunks(const HostPlan& plan) { return plan.work ? plan.work->done : 0; }

}  // namespace cuplyr
