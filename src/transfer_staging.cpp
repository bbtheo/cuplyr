// src/transfer_staging.cpp -- see transfer_staging.hpp for the design.
#include "transfer_staging.hpp"
#include "cuda_utils.hpp"
#include "cuplyr_compat.hpp"

#include <cudf/utilities/default_stream.hpp>
#include <cuda_runtime.h>

#include <memory>

#include <Rcpp.h>

namespace cuplyr {
namespace staging {

namespace {

struct Buf {
    char* p = nullptr;
    cudaEvent_t ev = nullptr;
    bool busy = false;      // handed out and not yet submitted / given back
    bool pending = false;   // a copy using it was queued; `ev` marks its end
    uint64_t seq = 0;       // order of the last submit (oldest is waited for first)
};

struct Pool {
    cudaStream_t stream = nullptr;
    cudaEvent_t fence = nullptr;   // reused for every cross-stream wait
    Buf buf[kMaxBuffers];
    int count = 0;
    size_t buf_bytes = 0;          // size of each allocated buffer
    uint64_t seq = 0;
    bool dirty = false;            // copies queued since the last synchronize
    bool grow_failed = false;      // a pinned allocation failed: don't retry until release()
};

// A heap singleton that is never deleted by a static destructor: CUDA may already
// be torn down when the process exits. release() frees it explicitly.
Pool* g_pool = nullptr;
size_t g_chunk = kDefaultChunkBytes;
int g_max_buffers = kMaxBuffers;   // lowered only by the test hook set_max_buffers()

Pool& pool() {
    if (!g_pool) {
        std::unique_ptr<Pool> p(new Pool());
        check_cuda(cudaStreamCreateWithFlags(&p->stream, cudaStreamNonBlocking),
                   "staging stream create");
        cudaError_t e = cudaEventCreateWithFlags(&p->fence, cudaEventDisableTiming);
        if (e != cudaSuccess) {
            cudaStreamDestroy(p->stream);
            check_cuda(e, "staging event create");
        }
        g_pool = p.release();
    }
    return *g_pool;
}

// Wait for the transfer stream, ignoring errors (destructors, entry guards).
void sync_quiet() {
    if (g_pool && g_pool->stream) cudaStreamSynchronize(g_pool->stream);
    if (g_pool) g_pool->dirty = false;
}

// Start of an operation: nothing from an earlier one (one a longjmp cut short)
// may still be copying, and no buffer is held.
void begin_operation() {
    if (!g_pool) return;
    sync_quiet();
    for (auto& b : g_pool->buf) b.busy = false;
}

void fence_transfer_after_default() {
    Pool& p = pool();
    const cudaStream_t def = raw_stream(cudf::get_default_stream());
    check_cuda(cudaEventRecord(p.fence, def), "staging fence record");
    check_cuda(cudaStreamWaitEvent(p.stream, p.fence, 0), "staging fence wait");
}

} // namespace

size_t chunk_bytes() { return g_chunk; }

size_t pinned_bytes() {
    return g_pool ? static_cast<size_t>(g_pool->count) * (g_pool->buf_bytes + kSlack) : 0;
}

int buffer_count() { return g_pool ? g_pool->count : 0; }

size_t release() {
    if (!g_pool) return 0;
    sync_quiet();
    const size_t freed = pinned_bytes();
    for (auto& b : g_pool->buf) {
        if (b.p) cudaFreeHost(b.p);
        if (b.ev) cudaEventDestroy(b.ev);
    }
    if (g_pool->fence) cudaEventDestroy(g_pool->fence);
    if (g_pool->stream) cudaStreamDestroy(g_pool->stream);
    delete g_pool;
    g_pool = nullptr;
    return freed;
}

size_t set_chunk_bytes(size_t bytes) {
    const size_t old = g_chunk;
    release();
    g_chunk = bytes;
    return old;
}

int set_max_buffers(int n) {
    const int old = g_max_buffers;
    release();
    g_max_buffers = std::max(1, std::min(n, kMaxBuffers));
    return old;
}

int max_buffers() { return g_max_buffers; }

char* pool_try_acquire(int& idx) {
    Pool& p = pool();
    auto take = [&](int i) { p.buf[i].busy = true; p.buf[i].pending = false; idx = i; return p.buf[i].p; };

    // 1. a free buffer whose last copy has finished
    for (int i = 0; i < p.count; ++i) {
        Buf& b = p.buf[i];
        if (b.busy) continue;
        if (!b.pending) return take(i);
        const cudaError_t q = cudaEventQuery(b.ev);
        if (q == cudaSuccess) return take(i);
        // "not ready" is the answer, not a failure; the runtime still records it as
        // the last error, so clear it before a later cudaGetLastError reads it as one
        if (q == cudaErrorNotReady) cudaGetLastError();
        else check_cuda(q, "staging buffer query");
    }
    // 2. grow, up to the bound (the pool allocates what a transfer needs, lazily)
    if (p.count < g_max_buffers && !p.grow_failed) {
        Buf& b = p.buf[p.count];
        void* mem = nullptr;
        cudaError_t e = cudaHostAlloc(&mem, g_chunk + kSlack, cudaHostAllocDefault);
        if (e == cudaSuccess) {
            e = cudaEventCreateWithFlags(&b.ev, cudaEventDisableTiming);
            if (e != cudaSuccess) cudaFreeHost(mem);
        }
        if (e == cudaSuccess) {
            b.p = static_cast<char*>(mem);
            p.buf_bytes = g_chunk;
            return take(p.count++);
        }
        cudaGetLastError();
        if (p.count == 0) check_cuda(e, "staging buffer allocation (pinned host memory)");
        p.grow_failed = true;   // a host short of pinned memory runs with what it has
    }
    // 3. wait for the buffer whose copy was submitted first
    int best = -1;
    for (int i = 0; i < p.count; ++i) {
        if (p.buf[i].busy) continue;
        if (best < 0 || p.buf[i].seq < p.buf[best].seq) best = i;
    }
    if (best < 0) return nullptr;   // every buffer is held and the pool can't grow
    check_cuda(cudaEventSynchronize(p.buf[best].ev), "staging buffer wait");
    return take(best);
}

void pool_submit_h2d(int idx, void* dev_dst, size_t bytes) {
    Pool& p = *g_pool;
    Buf& b = p.buf[idx];
    p.dirty = true;
    check_cuda(cudaMemcpyAsync(dev_dst, b.p, bytes, cudaMemcpyHostToDevice, p.stream),
               "staging upload copy");
    check_cuda(cudaEventRecord(b.ev, p.stream), "staging event record");
    b.busy = false;
    b.pending = true;
    b.seq = ++p.seq;
}

void pool_abandon(int idx) {
    if (g_pool && idx >= 0 && idx < kMaxBuffers) g_pool->buf[idx].busy = false;
}

void fence_alloc_to_transfer() { fence_transfer_after_default(); }

// ---------------------------------------------------------------------------

UploadScope::UploadScope() { begin_operation(); }

UploadScope::~UploadScope() {
    if (!done_) sync_quiet();
}

void UploadScope::finish() {
    if (g_pool && g_pool->dirty) {
        Pool& p = *g_pool;
        // the finished copy is visible to whatever runs next on the default stream,
        // and nothing is in flight when control returns to R
        const cudaStream_t def = raw_stream(cudf::get_default_stream());
        check_cuda(cudaEventRecord(p.fence, p.stream), "staging done record");
        check_cuda(cudaStreamWaitEvent(def, p.fence, 0), "staging done wait");
        check_cuda(cudaStreamSynchronize(p.stream), "staging upload synchronize");
        p.dirty = false;
    }
    // only now: if a call above threw, the destructor still waits for the copies
    done_ = true;
}

// ---------------------------------------------------------------------------

UploadSink::UploadSink(void* dev_dst, size_t total_bytes)
    : dst_(static_cast<char*>(dev_dst)), total_(total_bytes), bypass_(is_small(total_bytes)) {
    if (bypass_) {
        // multiple of 512 so a 64-row block of any element size fits whole
        cap_ = std::max<size_t>(512, (total_bytes + 511) / 512 * 512);
        own_.resize(cap_);
    } else {
        cap_ = g_chunk;
        fence_alloc_to_transfer();
    }
}

UploadSink::~UploadSink() {
    if (idx_ >= 0) pool_abandon(idx_);
}

void UploadSink::ensure() {
    if (cur_) return;
    own_cur_ = bypass_;
    if (!bypass_) {
        cur_ = pool_try_acquire(idx_);
        if (!cur_) {
            // every pinned buffer is held (a strings upload fills two sinks, and the
            // pool may be down to one): this chunk goes through pageable memory
            own_.resize(cap_);
            own_cur_ = true;
        }
    }
    if (own_cur_) cur_ = own_.data();
    used_ = 0;
}

void UploadSink::flush() {
    if (!cur_) return;
    if (used_ == 0) {
        // nothing to send: give the buffer back untouched
        if (!own_cur_) pool_abandon(idx_);
        idx_ = -1;
        cur_ = nullptr;
        return;
    }
    if (own_cur_) {
        check_cuda(cudaMemcpy(dst_ + pos_, cur_, used_, cudaMemcpyHostToDevice),
                   "upload memcpy");
    } else {
        const int i = idx_;
        idx_ = -1;
        pool_submit_h2d(i, dst_ + pos_, used_);
    }
    pos_ += used_;
    used_ = 0;
    cur_ = nullptr;
}

// ---------------------------------------------------------------------------

void download_chunks(const void* dev_src, size_t bytes, size_t unit,
                     const std::function<void(const char*, size_t, size_t)>& consume) {
    if (bytes == 0) return;
    if (is_small(bytes)) {
        alignas(64) char tmp[kBypassBytes + kSlack];
        check_cuda(cudaMemcpy(tmp, dev_src, bytes, cudaMemcpyDeviceToHost), "collect memcpy");
        std::memset(tmp + bytes, 0, kSlack);   // the slack a consumer may read is defined
        consume(tmp, 0, bytes);
        return;
    }
    begin_operation();
    Pool& p = pool();
    const size_t chunk = std::max<size_t>(unit, g_chunk / unit * unit);
    const size_t nchunks = (bytes + chunk - 1) / chunk;
    int depth = static_cast<int>(std::min<size_t>(nchunks, g_max_buffers));
    const char* src = static_cast<const char*>(dev_src);

    struct Guard {   // exception path: nothing may still be copying into the buffers
        int held[kMaxBuffers];
        int n = 0;
        ~Guard() {
            sync_quiet();
            for (int i = 0; i < n; ++i) pool_abandon(held[i]);
        }
    } guard;

    // the producer of the column ran on the default stream
    fence_transfer_after_default();

    auto len_of = [&](size_t k) { return std::min(chunk, bytes - k * chunk); };
    auto issue = [&](size_t k, int idx) {
        p.dirty = true;
        check_cuda(cudaMemcpyAsync(p.buf[idx].p, src + k * chunk, len_of(k),
                                   cudaMemcpyDeviceToHost, p.stream),
                   "collect staging copy");
        check_cuda(cudaEventRecord(p.buf[idx].ev, p.stream), "staging event record");
        p.buf[idx].pending = true;
    };

    int slot[kMaxBuffers];
    for (int j = 0; j < depth; ++j) {
        if (!pool_try_acquire(slot[j])) {
            // the pool is smaller than asked for (pinned memory ran out): go on with
            // the buffers there are; the first one always exists, or the call threw
            if (j == 0) Rcpp::stop("transfer staging: no pinned buffer (internal error)");
            depth = j;
            break;
        }
        guard.held[guard.n++] = slot[j];
        issue(static_cast<size_t>(j), slot[j]);
    }
    for (size_t k = 0; k < nchunks; ++k) {
        const int idx = slot[k % depth];
        check_cuda(cudaEventSynchronize(p.buf[idx].ev), "collect staging wait");
        p.buf[idx].pending = false;
        std::memset(p.buf[idx].p + len_of(k), 0, kSlack);   // the slack a consumer may read is defined
        consume(p.buf[idx].p, k * chunk, len_of(k));
        if (k + depth < nchunks) issue(k + depth, idx);
    }
    p.dirty = false;
}

} // namespace staging
} // namespace cuplyr

// ---------------------------------------------------------------------------
// Internal hooks (not in NAMESPACE): see tests/testthat/test-parity-8-transfer-staging.R

// [[Rcpp::export]]
Rcpp::List gpu_transfer_staging_info() {
    using namespace cuplyr::staging;
    return Rcpp::List::create(
        Rcpp::Named("chunk_bytes") = static_cast<double>(chunk_bytes()),
        Rcpp::Named("buffers") = buffer_count(),
        Rcpp::Named("pinned_bytes") = static_cast<double>(pinned_bytes()));
}

// Set the chunk size (bytes) for later transfers; frees the current buffers and
// returns the previous size.
// [[Rcpp::export]]
double gpu_transfer_set_chunk_bytes(SEXP bytes) {
    using namespace cuplyr::staging;
    if ((TYPEOF(bytes) != REALSXP && TYPEOF(bytes) != INTSXP) || Rf_xlength(bytes) != 1) {
        Rcpp::stop("`bytes` must be a single number");
    }
    const double b = Rcpp::as<double>(bytes);
    if (!R_finite(b) || b < static_cast<double>(kMinChunkBytes) ||
        b > static_cast<double>(kMaxChunkBytes)) {
        Rcpp::stop("`bytes` must be a finite number between %d and %d",
                   static_cast<int>(kMinChunkBytes), static_cast<int>(kMaxChunkBytes));
    }
    return static_cast<double>(set_chunk_bytes(static_cast<size_t>(b)));
}

// Test hook: allow at most `n` pinned buffers (1 to 4) from now on; frees the current
// ones and returns the previous limit.
// [[Rcpp::export]]
double gpu_transfer_set_max_buffers(SEXP n) {
    using namespace cuplyr::staging;
    if ((TYPEOF(n) != REALSXP && TYPEOF(n) != INTSXP) || Rf_xlength(n) != 1) {
        Rcpp::stop("`n` must be a single number");
    }
    const double d = Rcpp::as<double>(n);
    if (!R_finite(d) || d < 1 || d > kMaxBuffers) {
        Rcpp::stop("`n` must be a whole number between 1 and %d", kMaxBuffers);
    }
    return static_cast<double>(set_max_buffers(static_cast<int>(d)));
}

// Free every pinned buffer now; returns the bytes freed (0 when there were none).
// [[Rcpp::export(invisible = true)]]
double gpu_transfer_release_staging() {
    return static_cast<double>(cuplyr::staging::release());
}
