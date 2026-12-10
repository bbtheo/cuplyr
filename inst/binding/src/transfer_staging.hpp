// src/transfer_staging.hpp
//
// The pinned staging pool behind tbl_gpu() and collect() (#8).
//
// A transfer between an R vector and a device buffer goes through a few pinned
// host buffers of `chunk_bytes` each, copied with cudaMemcpyAsync on ONE private
// non-blocking stream, so the host fill/convert of chunk k+1 overlaps the DMA of
// chunk k. The pool is bounded (kMaxBuffers x chunk_bytes, never a whole column),
// created on first use and freed by release(). Nothing here runs a libcudf call
// on the transfer stream. A host that can't pin a buffer (or make the stream)
// still transfers: every chunk is then a synchronous copy through pageable
// memory, which is slower and gives the same result.
//
// Stream ordering, the one invariant: device buffers are allocated and consumed on
// cudf::get_default_stream(); the transfer stream waits (event) for everything
// already queued there before it touches a device buffer, the default stream
// waits for the transfer stream before a finished upload is used, and NO transfer
// is in flight when control returns to R (every operation ends in a stream
// synchronize; the RAII guards do it on the exception path too, and every
// operation starts with one, so a longjmp that skipped a destructor can't let a
// buffer be reused mid-copy).
#ifndef CUPLYR_TRANSFER_STAGING_HPP
#define CUPLYR_TRANSFER_STAGING_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <vector>

namespace cuplyr {
namespace staging {

constexpr size_t kMinChunkBytes = 4096;
constexpr size_t kMaxChunkBytes = 64u << 20;     // 4 buffers: 256 MiB hard bound
constexpr size_t kDefaultChunkBytes = 4u << 20;
constexpr int kMaxBuffers = 4;
constexpr size_t kBypassBytes = 64u << 10;
constexpr size_t kSlack = 16;   // readable bytes past the end of every chunk handed to a consumer

size_t chunk_bytes();                  // chunk size in use
size_t set_chunk_bytes(size_t bytes);  // frees the buffers; returns the previous size
size_t pinned_bytes();                 // pinned host memory allocated right now (slack included)
int buffer_count();                    // pinned buffers allocated right now
size_t release();                      // free every pinned buffer; returns bytes freed
int set_max_buffers(int n);            // test hook: cap the pool (1..kMaxBuffers); frees it
int max_buffers();

// Test hook: make every pinned allocation fail, or the pool's stream; frees the
// pool and returns the previous setting. Either way transfers fall back to
// pageable copies.
enum class Simulate { none = 0, pinned = 1, stream = 2 };
Simulate set_simulate(Simulate what);

// A transfer this small is not worth a pool (a %in% set, a literal, factor
// levels): it takes a plain synchronous copy and never allocates pinned memory.
// The threshold never exceeds the chunk size, so a 4096-byte chunk still stages
// anything larger than that.
inline bool is_small(size_t bytes) {
    return bytes <= std::min(kBypassBytes, chunk_bytes());
}

// Pool primitives (transfer_staging.cpp). Buffers are handed out by index.
char* pool_try_acquire(int& idx);   // may allocate / wait; nullptr when every buffer is held and none can be added (or there is no pool)
void pool_submit_h2d(int idx, void* dev_dst, size_t bytes);            // async copy, frees idx
void pool_abandon(int idx);                                            // give back unused
void fence_alloc_to_transfer();   // transfer stream waits for the default stream's work

// One upload operation (one column, or one part of it): synchronizes on entry,
// finish() orders the default stream after the transfer stream and waits for it.
// If it is destroyed without finish() (an exception) it only waits, so device
// buffers are never freed under a copy in flight.
class UploadScope {
public:
    UploadScope();
    ~UploadScope();
    UploadScope(const UploadScope&) = delete;
    UploadScope& operator=(const UploadScope&) = delete;
    void finish();
private:
    bool done_ = false;
};

// UploadSink::append() and put() run once per string in the upload loops, so
// they are forced inline. The development build links with LTO, which inlines
// them; the downloaded binding can't (LTO would turn the RMM map symbol, which
// the managed loader shares with libcudf, into a plain global). At -O2 without
// LTO, GCC 14 and 16 leave append() out of line, a call for every string,
// about 5% of a 1e7-row upload. put() is inlined today and is forced too, so
// that stays true.
#if defined(__GNUC__) || defined(__clang__)
#define CUPLYR_ALWAYS_INLINE inline __attribute__((always_inline))
#else
#define CUPLYR_ALWAYS_INLINE inline
#endif

// Streams host-produced bytes to a device destination in `chunk` pieces.
// Fixed-width producers ask for a chunk (begin_chunk), fill it and end_chunk(n);
// byte producers use append()/put(). Small totals take the bypass: an owned host
// buffer and a synchronous cudaMemcpy, no pool.
class UploadSink {
public:
    UploadSink(void* dev_dst, size_t total_bytes);
    ~UploadSink();
    UploadSink(const UploadSink&) = delete;
    UploadSink& operator=(const UploadSink&) = delete;

    size_t capacity() const { return cap_; }
    char* begin_chunk() { ensure(); used_ = 0; return cur_; }
    void end_chunk(size_t bytes) { used_ = bytes; flush(); }

    CUPLYR_ALWAYS_INLINE void append(const void* p, size_t len) {
        const char* s = static_cast<const char*>(p);
        while (len > 0) {
            if (!cur_) ensure();
            const size_t room = cap_ - used_;
            const size_t k = len < room ? len : room;
            std::memcpy(cur_ + used_, s, k);
            used_ += k; s += k; len -= k;
            if (used_ == cap_) flush();
        }
    }
    template <typename T>
    CUPLYR_ALWAYS_INLINE void put(T v) {
        if (!cur_) ensure();
        if (cap_ - used_ < sizeof(T)) flush(), ensure();
        std::memcpy(cur_ + used_, &v, sizeof(T));
        used_ += sizeof(T);
        if (used_ == cap_) flush();
    }
    void finish() { flush(); }

private:
    void ensure();
    void flush();

    char* dst_;
    size_t total_;
    bool own_cur_ = false;   // the current chunk is in own_ (small total, or no pinned buffer was free)
    size_t pos_ = 0;
    char* cur_ = nullptr;
    size_t used_ = 0;
    size_t cap_ = 0;
    int idx_ = -1;
    bool bypass_;
    std::vector<char> own_;
};

// Device -> host in chunks through the pool: consume(host, byte_offset, nbytes)
// is called in order, every chunk a multiple of `unit` bytes (the element size).
// While it converts chunk k, the DMA of the next chunks is running. Small totals
// take one synchronous copy.
void download_chunks(const void* dev_src, size_t bytes, size_t unit,
                     const std::function<void(const char*, size_t, size_t)>& consume);

} // namespace staging
} // namespace cuplyr

#endif // CUPLYR_TRANSFER_STAGING_HPP
