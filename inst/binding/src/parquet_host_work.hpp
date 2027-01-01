// What the host's work on parquet pages is made of: its decompressors, its way to the files, its threads and its pinned
// memory. For the read in which the host decompresses column chunks (parquet_host_pages.cpp) and the one of single
// pages (parquet_rows.cpp).
#ifndef CUPLYR_PARQUET_HOST_WORK_HPP
#define CUPLYR_PARQUET_HOST_WORK_HPP

#include "parquet_host_pages.hpp"
#include "parquet_pages.hpp"
#include "parquet_snappy.hpp"
#include "parquet_text_pages.hpp"

#include <cudf/io/datasource.hpp>
#include <cudf/io/detail/codec.hpp>
#include <cudf/io/parquet_schema.hpp>
#include <cudf/io/types.hpp>
#include <cudf/utilities/span.hpp>

#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace cuplyr {
namespace host {

using cudf::io::parquet::Compression;

constexpr size_t kSlotBytes = size_t(5) << 18;    // a pinned slot (1.25 MB); a larger page goes through the heap
constexpr size_t kReadAhead = size_t(128) << 10;
constexpr int kMaxThreads = 16;
constexpr size_t kPassing = 8;                    // slots for ranges that are only looked at

inline HostSimulate simulated = HostSimulate::None;  // set by the tests

// ---------------------------------------------------------------- codecs

// Its host decoders check their input and throw. LZ4 has none.
inline bool can_decode(Compression c) { return c == Compression::SNAPPY || c == Compression::GZIP || c == Compression::ZSTD; }

// The most a byte of compressed data can stand for. (A page that claims more is damaged, and is refused
// before memory is taken for it.)
inline size_t most_per_byte(Compression c) {
    switch (c) {
    case Compression::SNAPPY: return 32;         // 64 bytes from a 3-byte copy
    case Compression::GZIP: return 1040;         // 258 bytes from 2 bits
    default: return size_t(1) << 17;             // a zstd block: 128 KB from 4 bytes (and no claim for the others)
    }
}

// Decompresses `n` bytes into exactly `dn`; up to kSnappySlack bytes past the output may be written.
inline void decode(Compression c, const uint8_t* s, size_t n, uint8_t* d, size_t dn) {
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

// Memory that only grows and isn't cleared. `lent`: memory of someone else's, which is used where it is enough.
struct Buffer {
    std::unique_ptr<uint8_t[]> p;
    size_t size = 0;
    uint8_t* lent = nullptr;
    size_t lent_size = 0;
    uint8_t* need(size_t n) {
        if (n <= lent_size) return lent;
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
// pieces, but there may be none left, or the path may name another file by now. Without a source (null) that is
// the end of it.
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
            if (n > 0 && (!f.source || f.source->host_read(off, n, d) != n)) throw ReadError{{"it can't be read"}};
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
    // Is the byte at `off` surely not in the page cache? Unlike cold() this makes the kernel fetch nothing, but it says no for
    // a file of someone else's too.
    bool absent(const File& f, size_t off) {
        open(f);
        const size_t page = size_t(::sysconf(_SC_PAGESIZE));
        if (fd_ < 0 || off >= f.size) return false;
        void* const at = ::mmap(nullptr, page, PROT_READ, MAP_SHARED, fd_, off_t(off / page * page));
        if (at == MAP_FAILED) return false;
        unsigned char in = 1;
        const bool out = ::mincore(at, page, &in) == 0 && !(in & 1);
        ::munmap(at, page);
        return out;
    }
    // Asks the disk for a range, and doesn't wait. In pieces: the kernel cuts each request to its read-ahead
    // window (128 KB unless set otherwise) and forgets the rest. (Without a look at whether it is there: cold()
    // itself makes the kernel fetch the bytes it asks for, so a second answer isn't the first.)
    void prefetch(const File& f, size_t off, size_t n) {
        open(f);
        if (fd_ < 0) return;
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

// A look at a file through a KB of it, for small pieces that lie close together. (4 KB made the look at
// every page a third slower, 512 bytes made it two reads per gzip page.)
constexpr size_t kWindow = 1024;
constexpr size_t kFirstLook = 512;  // what header_at() wants to see of a header at first
struct Window {
    Reader& reader;
    const File& file;
    size_t end;            // nothing past this is read
    size_t from = 0, to = 0;
    Buffer buf;
    Window(Reader& r, const File& f, size_t limit) : reader(r), file(f), end(limit) {}
    bool has(size_t at, size_t n) const { return at >= from && at + n <= to; }
    // The `n` bytes at `at`, which are before the end.
    const uint8_t* get(size_t at, size_t n) {
        if (!has(at, n)) {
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
inline size_t header_at(Window& w, size_t at, Page& pg) {
    const uint8_t* p = w.get(at, std::min(kFirstLook, w.end - at));
    for (size_t n = w.left(at);; n = std::min(n * 16, w.end - at), p = w.get(at, n)) {
        try {
            return parse_page_header(p, n, pg);
        } catch (const PageHeaderShort&) {
            if (n == w.end - at || n > kLongestHeader) throw PageError{"a page header runs past its column chunk"};
        }
    }
}

// The bytes of a page after its v2 levels, decompressed into `raw` if need be. `in` is the page. Either way,
// text::kSlack bytes after them can be read, if they can after the page.
inline const uint8_t* page_values(const Page& pg, Compression codec, const uint8_t* in, Buffer& raw) {
    if (!pg.packed || codec == Compression::UNCOMPRESSED) return in + pg.raw;
    uint8_t* const d = raw.need(pg.unc - pg.raw + std::max(text::kSlack, kSnappySlack));
    decode(codec, in + pg.raw, pg.comp - pg.raw, d, pg.unc - pg.raw);
    return d;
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
inline Slots& slots() {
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

// Sends bytes to one place on the device, in order.
class Out {
public:
    Out(Lane& lane, uint8_t* dst, cudaStream_t stream) : lane_(lane), dst_(dst), stream_(stream) {}
    void put(const uint8_t* p, size_t n) {
        while (n > 0) {
            if (room_ == 0) next();
            const size_t k = std::min(n, room_);
            std::memcpy(o_, p, k);
            o_ += k, room_ -= k, p += k, n -= k;
        }
    }
    // A string with text::kSlack readable bytes after it.
    void string(const uint8_t* p, size_t n) {
        if (n > 64 || room_ < n + text::kSlack) return put(p, n);
        for (size_t k = 0; k < n; k += 16) std::memcpy(o_ + k, p + k, 16);
        o_ += n, room_ -= n;
    }
    void flush() {
        if (o_ == nullptr || room_ == kSlotBytes) return;
        const size_t n = kSlotBytes - room_;
        lane_.send(dst_, n, stream_);
        dst_ += n;
        o_ = nullptr, room_ = 0;
    }

private:
    Lane& lane_;
    uint8_t* dst_;
    cudaStream_t stream_;
    uint8_t* o_ = nullptr;
    size_t room_ = 0;  // left in the slot
    void next() {
        flush();
        o_ = lane_.open(), room_ = kSlotBytes;
    }
};

}  // namespace host
}  // namespace cuplyr

#endif  // CUPLYR_PARQUET_HOST_WORK_HPP
