// Moving R vectors to device columns and back.
#include "gpu_table.hpp"
#include "cuda_utils.hpp"
#include "r_strings.hpp"
#include "r_to_column.hpp"
#include "sorted_path.hpp"
#include "transfer_staging.hpp"
#include "type_names.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction/approx_distinct_count.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/strings/utilities.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <csetjmp>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>   // madvise(); MADV_HUGEPAGE is Linux's, so the advice is a no-op elsewhere
#endif

#include <Rcpp.h>

using namespace Rcpp;
using namespace cudf;

namespace cuplyr {

// ---------------------------------------------------------------------------
// Upload (R vector -> device column). Every converter fills a pinned staging
// chunk directly and builds the validity words 64 rows at a time, then hands the
// chunk to the transfer stream (transfer_staging.hpp), so converting chunk k+1
// overlaps the DMA of chunk k. A small column takes the pool-free bypass.
// ---------------------------------------------------------------------------

namespace {

// Bits 0..count-1 set.
inline uint64_t low_mask(int count) {
    return count >= 64 ? ~0ULL : ((1ULL << count) - 1);
}

// R_IsNA() exactly: a NaN whose low word is 1954. Any other NaN is a value.
inline bool is_r_na(double x) {
    uint64_t b;
    std::memcpy(&b, &x, sizeof b);
    return (b & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL &&
           static_cast<uint32_t>(b) == 1954u;
}

// The host copy of a validity bitmap, one word per 64 rows. The words past the
// last row (padding) and the unused high bits of the last word stay valid (1).
struct HostMask {
    size_t nwords;
    std::unique_ptr<uint64_t[]> w;
    explicit HostMask(size_type n)
        : nwords(bitmask_allocation_size_bytes(n) / sizeof(uint64_t)),
          w(new uint64_t[nwords > 0 ? nwords : 1]) {
        for (size_t i = (static_cast<size_t>(n) + 63) / 64; i < nwords; ++i) w[i] = ~0ULL;
    }
    size_t bytes() const { return nwords * sizeof(uint64_t); }
};

// Stage n rows of OutT to dev_dst. block(row0, cnt, out) writes cnt (<= 64)
// values to out and returns their validity bits (bit j = row row0 + j is valid).
// Chunks hold a multiple of 64 rows, so a validity word never straddles two.
// Returns the null count.
template <typename OutT, typename BlockFn>
size_type stage_rows(void* dev_dst, size_type n, uint64_t* words, BlockFn&& block) {
    staging::UploadSink sink(dev_dst, static_cast<size_t>(n) * sizeof(OutT));
    const size_t rows_per_chunk =
        std::max<size_t>(64, sink.capacity() / sizeof(OutT) / 64 * 64);
    size_type nulls = 0;
    for (size_t r0 = 0; r0 < static_cast<size_t>(n); r0 += rows_per_chunk) {
        const size_t rows = std::min<size_t>(rows_per_chunk, static_cast<size_t>(n) - r0);
        OutT* out = reinterpret_cast<OutT*>(sink.begin_chunk());
        for (size_t b = 0; b < rows; b += 64) {
            const int cnt = static_cast<int>(std::min<size_t>(64, rows - b));
            const uint64_t v = block(r0 + b, cnt, out + b);
            const uint64_t m = low_mask(cnt);
            words[(r0 + b) / 64] = v | ~m;
            nulls += cnt - __builtin_popcountll(v & m);
        }
        sink.end_chunk(rows * sizeof(OutT));
    }
    sink.finish();
    return nulls;
}

// Stage `mask` into a new device buffer. It is the caller's, declared before its
// UploadScope: on an exception the scope is destroyed first and waits for the
// copies before the buffer is freed.
void upload_mask(const HostMask& mask, rmm::device_buffer& null_mask) {
    null_mask = rmm::device_buffer(mask.bytes(), cudf::get_default_stream(),
                                   rmm::mr::get_current_device_resource_ref());
    staging::UploadSink sink(null_mask.data(), mask.bytes());
    sink.append(mask.w.get(), mask.bytes());
    sink.finish();
}

// A fixed-width column of OutT from a block converter (see stage_rows).
template <typename OutT, typename BlockFn>
std::unique_ptr<column> upload_fixed(type_id id, size_type n, BlockFn&& block) {
    rmm::device_buffer data(static_cast<size_t>(n) * sizeof(OutT),
                            cudf::get_default_stream(),
                            rmm::mr::get_current_device_resource_ref());
    HostMask mask(n);
    rmm::device_buffer null_mask;
    staging::UploadScope scope;  // after the device buffers, see upload_mask()

    const size_type nulls =
        n > 0 ? stage_rows<OutT>(data.data(), n, mask.w.get(), block) : 0;
    if (nulls > 0) upload_mask(mask, null_mask);
    scope.finish();
    return std::make_unique<column>(data_type{id}, n, std::move(data), std::move(null_mask),
                                    nulls);
}

} // namespace

// The doubles are copied as they are (an NA keeps its payload); NA (R_IsNA) is
// null, NaN stays a value.
static std::unique_ptr<column> doubles_to_gpu(const double* src, size_type n) {
    return upload_fixed<double>(type_id::FLOAT64, n,
        [src](size_t r0, int cnt, double* out) {
            std::memcpy(out, src + r0, static_cast<size_t>(cnt) * sizeof(double));
            uint64_t v = 0;
            for (int j = 0; j < cnt; ++j) v |= static_cast<uint64_t>(!is_r_na(src[r0 + j])) << j;
            return v;
        });
}

std::unique_ptr<column> numeric_to_gpu(NumericVector x) {
    return doubles_to_gpu(REAL(x), x.size());
}

// A bit64::integer64 vector is a REALSXP whose 8 bytes are the int64 value, NA
// being INT64_MIN. int64_to_bits() below is the inverse.
std::unique_ptr<column> int64_to_gpu(SEXP x) {
    const int64_t* src = reinterpret_cast<const int64_t*>(REAL(x));
    return upload_fixed<int64_t>(type_id::INT64, Rf_xlength(x),
        [src](size_t r0, int cnt, int64_t* out) {
            std::memcpy(out, src + r0, static_cast<size_t>(cnt) * sizeof(int64_t));
            uint64_t v = 0;
            for (int j = 0; j < cnt; ++j) {
                v |= static_cast<uint64_t>(src[r0 + j] != std::numeric_limits<int64_t>::min()) << j;
            }
            return v;
        });
}

std::unique_ptr<column> integer_to_gpu(IntegerVector x) {
    const int32_t* src = INTEGER(x);
    return upload_fixed<int32_t>(type_id::INT32, x.size(),
        [src](size_t r0, int cnt, int32_t* out) {
            std::memcpy(out, src + r0, static_cast<size_t>(cnt) * sizeof(int32_t));
            uint64_t v = 0;
            for (int j = 0; j < cnt; ++j) v |= static_cast<uint64_t>(src[r0 + j] != NA_INTEGER) << j;
            return v;
        });
}

// Any non-zero value is true, NA is a null stored as 0.
std::unique_ptr<column> logical_to_gpu(LogicalVector x) {
    const int* src = LOGICAL(x);
    return upload_fixed<int8_t>(type_id::BOOL8, x.size(),
        [src](size_t r0, int cnt, int8_t* out) {
            uint64_t v = 0;
            for (int j = 0; j < cnt; ++j) {
                const int s = src[r0 + j];
                const bool ok = s != NA_LOGICAL;
                out[j] = static_cast<int8_t>(ok && s != 0);
                v |= static_cast<uint64_t>(ok) << j;
            }
            return v;
        });
}

// TIMESTAMP_DAYS holds whole days, so a fractional Date is floored (the calendar
// day R prints; a truncating cast gives the wrong day below zero) and
// `up.saw_fraction` is set so the R side can warn. NA and NaN are silent nulls;
// +-Inf and finite values beyond int32 days are nulls too, counted in
// `up.infinite` / `up.out_of_range` (the int32 cast of such a double is undefined
// behaviour).
std::unique_ptr<column> date_to_gpu(NumericVector x, TimestampUpload& up) {
    const double* xp = REAL(x);
    return upload_fixed<int32_t>(type_id::TIMESTAMP_DAYS, x.size(),
        [xp, &up](size_t r0, int cnt, int32_t* out) {
            uint64_t valid = 0;
            for (int j = 0; j < cnt; ++j) {
                const double v = xp[r0 + j];
                // One range test (before the floor: equivalent to floor(v) fitting
                // int32) that is false for NA, NaN and +-Inf, so only the rare branch
                // tells those apart.
                if (v >= -2147483648.0 && v < 2147483648.0) {
                    // Whole days (the common case) round-trip through the truncating
                    // cast; only the rest pay for floor().
                    int32_t t = static_cast<int32_t>(v);
                    if (static_cast<double>(t) != v) {
                        const double whole = std::floor(v);
                        if (whole != v) up.saw_fraction = true;
                        t = static_cast<int32_t>(whole);
                    }
                    out[j] = t;
                    valid |= 1ULL << j;
                } else {
                    if (std::isinf(v)) up.infinite++;
                    else if (!std::isnan(v)) up.out_of_range++;
                    out[j] = 0;
                }
            }
            return valid;
        });
}

// Nulls and counts as in date_to_gpu(), against int64 microseconds.
std::unique_ptr<column> posixct_to_gpu(NumericVector x, TimestampUpload& up) {
    const double* xp = REAL(x);
    return upload_fixed<int64_t>(type_id::TIMESTAMP_MICROSECONDS, x.size(),
        [xp, &up](size_t r0, int cnt, int64_t* out) {
            uint64_t valid = 0;
            for (int j = 0; j < cnt; ++j) {
                const double xv = xp[r0 + j];
                const double s = xv * 1e6;
                // -2^63 and 2^63 are exact doubles; the test is false for NA/NaN/Inf.
                if (s >= -9223372036854775808.0 && s < 9223372036854775808.0) {
                    // llround(s) without the libm call: truncate, then step away
                    // from zero on a fraction of at least one half (s - t is exact)
                    int64_t t = static_cast<int64_t>(s);
                    const double frac = s - static_cast<double>(t);
                    t += (frac >= 0.5) - (frac <= -0.5);
                    out[j] = t;
                    valid |= 1ULL << j;
                } else {
                    if (std::isinf(xv)) up.infinite++;
                    else if (!std::isnan(xv)) up.out_of_range++;
                    out[j] = 0;
                }
            }
            return valid;
        });
}

namespace {

// What pass 1 over a character vector learns: the UTF-8 byte total of the
// non-NA strings, the null count, and whether any string needs translating
// (every other string's UTF-8 bytes are CHAR()/LENGTH() as they are).
struct StringScan {
    int64_t total = 0;
    size_type nulls = 0;
    bool translated = false;
};

// A direct-mapped cache of what pass 1 learned about a CHARSXP (its UTF-8 bytes
// are CHAR()/LENGTH() as they are). Character columns repeat their strings, so
// most rows skip the R API calls (getCharCE, translateCharUTF8, CHAR, LENGTH).
// A string that needs translating is never cached: its bytes are transient.
struct PtrCache {
    struct Entry {
        SEXP elt = nullptr;
        const char* p = nullptr;
        size_t len = 0;
    };
    static constexpr size_t kSlots = 4096;
    std::unique_ptr<Entry[]> e;
    explicit PtrCache(R_xlen_t n) : e(n >= 1024 ? new Entry[kSlots] : nullptr) {}
    Entry* slot(SEXP s) {
        if (!e) return nullptr;
        const uint64_t h = reinterpret_cast<uintptr_t>(s) * 0x9E3779B97F4A7C15ULL;
        return &e[h >> 52];
    }
};

// UTF-8 bytes of a non-NA CHARSXP without a copy. A translated string lives in
// R's transient allocation: the caller resets vmax once it has used it.
inline const char* utf8_view(SEXP elt, size_t& len, bool& translated) {
    r_refuse_bytes(elt);
    const char* p = Rf_translateCharUTF8(elt);
    if (p == CHAR(elt)) {
        len = static_cast<size_t>(LENGTH(elt));
    } else {
        len = std::strlen(p);
        translated = true;
    }
    return p;
}

// Pass 1: validity words (when `words` is given), byte lengths, total, and the
// "bytes" encoding refusal, all before anything is allocated on the device.
StringScan scan_strings(SEXP x, uint64_t* words, PtrCache& cache) {
    StringScan s;
    const R_xlen_t n = Rf_xlength(x);
    const SEXP* elts = STRING_PTR_RO(x);
    uint64_t w = ~0ULL;
    for (R_xlen_t i = 0; i < n; ++i) {
        SEXP elt = elts[i];
        if (elt == NA_STRING) {
            w &= ~(1ULL << (i & 63));
            s.nulls++;
        } else {
            PtrCache::Entry* c = cache.slot(elt);
            if (c && c->elt == elt) {
                s.total += static_cast<int64_t>(c->len);
            } else {
                size_t len;
                bool translated = false;
                const void* vmax = vmaxget();
                const char* p = utf8_view(elt, len, translated);
                if (translated) {
                    s.translated = true;
                    vmaxset(vmax);
                } else if (c) {
                    c->elt = elt; c->p = p; c->len = len;
                }
                s.total += static_cast<int64_t>(len);
            }
        }
        if ((i & 63) == 63) {
            if (words) words[i >> 6] = w;
            w = ~0ULL;
        }
    }
    if (words && (n & 63) != 0) words[n >> 6] = w;
    return s;
}

// Pass 2: the characters and the offsets (one more than rows), each through its
// own sink, with no per-string allocation.
template <typename OffT>
void stream_strings(SEXP x, bool translated, PtrCache& cache, staging::UploadSink& chars,
                    staging::UploadSink& offsets) {
    const R_xlen_t n = Rf_xlength(x);
    const SEXP* elts = STRING_PTR_RO(x);
    OffT acc = 0;
    offsets.put<OffT>(acc);
    for (R_xlen_t i = 0; i < n; ++i) {
        SEXP elt = elts[i];
        if (elt != NA_STRING) {
            if (!translated) {
                PtrCache::Entry* c = cache.slot(elt);
                if (c && c->elt == elt) {
                    chars.append(c->p, c->len);
                    acc += static_cast<OffT>(c->len);
                } else {
                    const size_t len = static_cast<size_t>(LENGTH(elt));
                    chars.append(CHAR(elt), len);
                    acc += static_cast<OffT>(len);
                }
            } else {
                const void* vmax = vmaxget();
                const char* p = Rf_translateCharUTF8(elt);
                const size_t len = std::strlen(p);
                chars.append(p, len);
                vmaxset(vmax);
                acc += static_cast<OffT>(len);
            }
        }
        offsets.put<OffT>(acc);
    }
}

} // namespace

// The offsets child is INT64 once the characters reach libcudf's large-strings
// threshold, INT32 below it (the rule in cudf/strings/detail/strings_children.cuh).
// `col_name` is only for the backstop error raised when the data needs INT64 but
// large strings are disabled.
std::unique_ptr<column> character_to_gpu(CharacterVector x, const char* col_name) {
    const size_type n = x.size();

    HostMask mask(n);
    PtrCache cache(n);
    const StringScan scan = scan_strings(x, mask.w.get(), cache);
    const int64_t total = scan.total;

    const bool large = total >= cudf::strings::get_offset64_threshold();
    if (large && !cudf::strings::is_large_strings_enabled()) {
        // Backstop: tbl_gpu() refuses with a classed R error before it uploads
        // anything (first_string_column_over()), so only the other callers
        // (a %in% haystack, a STRING literal, factor levels) get here.
        Rcpp::stop("column '%s' holds %lld bytes of characters, at or above libcudf's "
                   "large-strings threshold (%lld bytes), and large strings are disabled",
                   col_name ? col_name : "<strings>", static_cast<long long>(total),
                   static_cast<long long>(cudf::strings::get_offset64_threshold()));
    }

    const size_t off_width = large ? sizeof(int64_t) : sizeof(int32_t);
    const size_t off_bytes = (static_cast<size_t>(n) + 1) * off_width;
    rmm::device_buffer data(static_cast<size_t>(total), cudf::get_default_stream(),
                            rmm::mr::get_current_device_resource_ref());
    rmm::device_buffer offsets(off_bytes, cudf::get_default_stream(),
                               rmm::mr::get_current_device_resource_ref());
    rmm::device_buffer null_mask;
    staging::UploadScope scope;

    {
        staging::UploadSink chars(data.data(), static_cast<size_t>(total));
        staging::UploadSink offs(offsets.data(), off_bytes);
        if (large) stream_strings<int64_t>(x, scan.translated, cache, chars, offs);
        else       stream_strings<int32_t>(x, scan.translated, cache, chars, offs);
        chars.finish();
        offs.finish();
    }
    if (scan.nulls > 0) upload_mask(mask, null_mask);
    scope.finish();

    std::vector<std::unique_ptr<column>> children;
    children.push_back(std::make_unique<column>(
        data_type{large ? type_id::INT64 : type_id::INT32}, static_cast<size_type>(n + 1),
        std::move(offsets), rmm::device_buffer{}, 0));

    return std::make_unique<column>(data_type{type_id::STRING}, n, std::move(data),
                                    std::move(null_mask), scan.nulls, std::move(children));
}

// Validity of rows [0, n) of a column view, read from the null mask at bit
// offset() + i (a sliced view's mask is not rebased). One copy of the covering
// bytes; empty when the view has no nulls.
struct HostValidity {
    std::vector<uint8_t> bits;
    int shift = 0;

    explicit HostValidity(const cudf::column_view& col) {
        if (col.size() == 0 || col.null_mask() == nullptr || col.null_count() == 0) return;
        const size_t first = static_cast<size_t>(col.offset()) / 8;
        const size_t last = (static_cast<size_t>(col.offset()) + col.size() + 7) / 8;
        shift = col.offset() % 8;
        bits.resize(last - first);
        check_cuda(cudaMemcpy(bits.data(),
                              reinterpret_cast<const uint8_t*>(col.null_mask()) + first,
                              bits.size(), cudaMemcpyDeviceToHost),
                   "collect null_mask memcpy");
    }
    bool any() const { return !bits.empty(); }
    bool is_null(size_type i) const {
        const size_t b = static_cast<size_t>(i) + shift;
        return !(bits[b / 8] & (1 << (b % 8)));
    }
    // f(i) for every null row i in [0, n), a byte (8 rows) at a time.
    template <typename F>
    void for_each_null(size_type n, F&& f) const {
        if (bits.empty()) return;
        const size_t nbytes = (static_cast<size_t>(n) + 7) / 8;
        for (size_t k = 0; k < nbytes; ++k) {
            unsigned v = bits[k] >> shift;
            if (shift != 0 && k + 1 < bits.size()) v |= static_cast<unsigned>(bits[k + 1]) << (8 - shift);
            v &= 0xFFu;
            if (v == 0xFFu) continue;
            unsigned inv = ~v & 0xFFu;
            while (inv) {
                const size_t i = k * 8 + static_cast<size_t>(__builtin_ctz(inv));
                inv &= inv - 1;
                if (i < static_cast<size_t>(n)) f(static_cast<size_type>(i));
            }
        }
    }
};

// Rows of a fixed-width device column (`dev` already at the view's offset)
// converted chunk by chunk through the staging pool: out[j] = conv(dev[j]).
template <typename T, typename Out, typename Conv>
static void download_convert(const T* dev, size_type n, Out* out, Conv conv) {
    staging::download_chunks(dev, static_cast<size_t>(n) * sizeof(T), sizeof(T),
        [&](const char* host, size_t off, size_t nbytes) {
            const T* in = reinterpret_cast<const T*>(host);
            Out* o = out + off / sizeof(T);
            const size_t cnt = nbytes / sizeof(T);
            for (size_t j = 0; j < cnt; ++j) o[j] = conv(in[j]);
        });
}

// ... handed to f(host values, first row, count) chunk by chunk.
template <typename T, typename F>
static void download_chunks_of(const T* dev, size_type n, F f) {
    staging::download_chunks(dev, static_cast<size_t>(n) * sizeof(T), sizeof(T),
        [&](const char* host, size_t off, size_t nbytes) {
            f(reinterpret_cast<const T*>(host), static_cast<size_type>(off / sizeof(T)),
              static_cast<size_type>(nbytes / sizeof(T)));
        });
}

// The same bytes, unconverted.
template <typename T>
static void download_copy(const T* dev, size_type n, T* out) {
    staging::download_chunks(dev, static_cast<size_t>(n) * sizeof(T), sizeof(T),
        [&](const char* host, size_t off, size_t nbytes) {
            std::memcpy(reinterpret_cast<char*>(out) + off, host, nbytes);
        });
}

// ---------------------------------------------------------------------------
// Download (device column -> R vector). The rules every converter below keeps,
// so that an R error in the middle of a collect() leaves nothing behind.
//
// An R error (R out of memory in an allocation, an embedded NUL in Rf_mkCharLenCE())
// is a longjmp to R's top level, which skips every C++ destructor on the way. What
// the skipped frames hold stays held: an Rcpp::XPtr, an Rcpp vector or any other
// Rcpp-preserved object stays in Rcpp's precious list for the session (so the
// table's external pointer is never collected and its finalizer never frees the
// table), a std::vector or an rmm buffer is never freed, and the table's shared_ptr
// keeps its count. So, on the routes behind gpu_collect(), gpu_collect_slice() and
// gpu_head() (and so collect(), pull() and print()), and in the exports R calls to
// finish what they return (factor_from_codes_cpp(), int64_bits_to_double(), gpu_dim()):
//
//  1. Nothing Rcpp-preserved and no copy of the table's shared_ptr is alive at an
//     R call that can jump. The exports take SEXP (not CharacterVector), reach the
//     table through its address (get_table_view_raw(): the .Call argument keeps the
//     external pointer alive), and make R objects with Rf_allocVector() under
//     PROTECT / Rcpp::Shield, or as an element of the protected result. R resets
//     its own protect stack when it jumps.
//  2. An R call that can jump while a C++ object with a destructor is alive (a host
//     buffer, a staging lease, a std::function, a device dictionary) runs in a
//     region of the export's UnwindToken: the jump comes back as an
//     Rcpp::LongjumpException from a C++ frame, everything unwinds, and END_RCPP
//     resumes R's error unchanged (same class, same message). The token is made
//     first in the export, before any C++ object exists. One region makes one
//     column's vector and its attributes (new_vector()), one region makes the
//     strings of one staging chunk (fill_strings()); never one per string.
//  3. A region holds R's own calls and plain loops only: nothing that throws
//     (check_cuda, `new`, std::vector::insert, Rcpp::stop) and nothing with a
//     destructor. Work that can throw is done before the region.
//  4. The exports are `Rcpp::export(rng = false)`: the generated RNGScope raises a
//     counter that lives in Rcpp and is shared by every Rcpp package, and a skipped
//     destructor would leave it raised. The binding draws no R random numbers.
//
// Any R allocation can jump: with an error (out of memory, a NUL byte in
// Rf_mkCharLenCE()) or with an interrupt, because R's garbage collector delivers a
// pending interrupt (END_SUSPEND_INTERRUPTS) at the first allocation that triggers a
// collection. So no allocation on these routes is "too small to fail": each one runs
// in a region or with nothing to unwind. The binding raises no Rf_warning() on these
// routes (the lossy and unholdable conditions are raised in R,
// raise_collect_issues()), so options(warn = 2) is no source of jumps here.
// ---------------------------------------------------------------------------

// R_UnwindProtect() with a continuation token made in advance.
//
// An R error inside a region does not longjmp past this frame: R_UnwindProtect stops
// it, and run_protected() throws it on as Rcpp::LongjumpException, so the C++ frames
// above unwind (their destructors run) and Rcpp's END_RCPP resumes R's error.
// Rcpp::unwindProtect() does the same but makes its token, itself an R allocation, on
// entry, while the caller already holds C++ objects; this token is made first in the
// export. It stays preserved until R's error has resumed (END_RCPP releases it) or,
// without a jump, until the destructor. It serves any number of regions in turn: a
// region's value is kept in the token (R_UnwindProtect stores it there), so it stays
// protected only until the next region ends. The caller stores it in a protected
// result (or a Shield) before it runs another R call.
//
// The function under run_protected() must not throw and must hold nothing with a
// destructor: a C++ exception must not cross R_UnwindProtect's C frames, and an R
// error skips that function's own frame.
class UnwindToken {
public:
    UnwindToken() {
        token_ = PROTECT(R_MakeUnwindCont());
        R_PreserveObject(token_);
        UNPROTECT(1);
    }
    ~UnwindToken() {
        if (!jumped_) R_ReleaseObject(token_);
    }
    UnwindToken(const UnwindToken&) = delete;
    UnwindToken& operator=(const UnwindToken&) = delete;

    // f() under R_UnwindProtect (a region). Its value is kept in the token until the
    // next region ends.
    template <typename F>
    SEXP run_protected(F& f) {
        Jump jump;
        if (setjmp(jump.buf)) {
            jumped_ = true;
            throw Rcpp::LongjumpException(token_);
        }
        return R_UnwindProtect(&call<F>, &f, &jump_back, &jump, token_);
    }

private:
    struct Jump { std::jmp_buf buf; };
    template <typename F>
    static SEXP call(void* f) { return (*static_cast<F*>(f))(); }
    // R calls this once the region is left; after an R error, back to run_protected()
    static void jump_back(void* data, Rboolean jump) {
        if (jump) std::longjmp(static_cast<Jump*>(data)->buf, 1);
    }

    SEXP token_;
    bool jumped_ = false;
};

// Huge pages for a large result vector. R takes a large vector's memory fresh from the
// system (mmap), and the first write to each 4 KiB page of it is a page fault: for the
// 280 MB result of a 1e7-row, four-column collect() that is about half of the time. With
// transparent huge pages set to `madvise` the kernel serves a 2 MiB page per fault, and
// only to memory that asked for it, so the vector's memory asks, after R allocates it
// and before the first write (a vector R initialises is written first: a character
// vector, a list). Only the whole huge pages inside the vector's data are advised, so no
// byte outside the vector is touched. The call is an advice: any error from it (a
// kernel without THP, `never`, a container that refuses) is ignored, and the data is the
// same either way.
//
// The advice is given only where the kernel's THP `defrag` setting is `defer` or
// `never`: there a fault in an advised range never stalls to compact memory. Under
// `madvise` (the kernel's default), `defer+madvise` or `always` it may, and on a host
// whose memory is full of page cache that could make collect() slower and push cached
// file data out, so nothing is advised. A missing or unreadable file, or `enabled` set
// to `never` (where the advice is ignored anyway), means no advice either.
static std::atomic<bool> g_collect_hugepages{true};          // test hook gpu_collect_hugepages()
static std::atomic<uint64_t> g_collect_hugepage_count{0};    // vectors advised with a successful call

// The bracketed word of a sysfs setting such as "always [defer] madvise never"; empty
// when the file is absent or has none.
static std::string thp_setting(const char* name) {
    std::string path = std::string("/sys/kernel/mm/transparent_hugepage/") + name;
    std::string word;
    if (std::FILE* f = std::fopen(path.c_str(), "r")) {
        char line[256];
        if (std::fgets(line, sizeof line, f)) {
            const char* open = std::strchr(line, '[');
            const char* close = open ? std::strchr(open, ']') : nullptr;
            if (close) word.assign(open + 1, close);
        }
        std::fclose(f);
    }
    return word;
}

// What the kernel says, read once: the huge page size (a power of two, else 2 MiB; 0
// when nothing is to be advised on this system).
static uintptr_t huge_page_bytes() {
    static const uintptr_t bytes = [] {
        const std::string defrag = thp_setting("defrag");
        if (defrag != "defer" && defrag != "never") return static_cast<uintptr_t>(0);
        if (thp_setting("enabled") == "never") return static_cast<uintptr_t>(0);
        uintptr_t b = static_cast<uintptr_t>(2) << 20;
        if (std::FILE* f = std::fopen("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size", "r")) {
            unsigned long long v = 0;
            if (std::fscanf(f, "%llu", &v) == 1 && v >= 4096 && (v & (v - 1)) == 0) {
                b = static_cast<uintptr_t>(v);
            }
            std::fclose(f);
        }
        return b;
    }();
    return bytes;
}

// Advise MADV_HUGEPAGE for the huge pages that lie wholly inside [data, data + bytes):
// the start rounded up, the end rounded down. Nothing when no whole page does.
static void advise_huge_pages(void* data, size_t bytes) {
#ifdef MADV_HUGEPAGE
    if (bytes == 0 || !g_collect_hugepages.load(std::memory_order_relaxed)) return;
    const uintptr_t page = huge_page_bytes();
    if (page == 0) return;
    const uintptr_t begin = reinterpret_cast<uintptr_t>(data);
    const uintptr_t from = (begin + page - 1) & ~(page - 1);
    const uintptr_t to = (begin + bytes) & ~(page - 1);
    if (to <= from) return;
    if (madvise(reinterpret_cast<void*>(from), to - from, MADV_HUGEPAGE) == 0) {
        g_collect_hugepage_count.fetch_add(1, std::memory_order_relaxed);
    }
#else
    (void)data;
    (void)bytes;
#endif
}

// ... for the data of a fresh numeric, integer or logical vector.
static void advise_huge_pages(SEXP v, SEXPTYPE type, R_xlen_t n) {
    if (n <= 0) return;
    switch (type) {
        case REALSXP: advise_huge_pages(REAL(v), static_cast<size_t>(n) * sizeof(double)); break;
        case INTSXP:  advise_huge_pages(INTEGER(v), static_cast<size_t>(n) * sizeof(int)); break;
        case LGLSXP:  advise_huge_pages(LOGICAL(v), static_cast<size_t>(n) * sizeof(int)); break;
        default: break;   // the others are written by R when it allocates them
    }
}

// The attributes a collected column's vector gets with it.
enum class Shape { Plain, Integer64, Date, Posixct, DifftimeSecs, DifftimeDays, Factor };

static void set_class(SEXP v, const char* cls) {
    SEXP c = PROTECT(Rf_mkString(cls));
    Rf_setAttrib(v, R_ClassSymbol, c);
    UNPROTECT(1);
}

static void set_string_attr(SEXP v, const char* name, const char* value) {
    SEXP s = PROTECT(Rf_mkString(value));
    Rf_setAttrib(v, Rf_install(name), s);
    UNPROTECT(1);
}

// A vector of `type` and `n` elements with the attributes of `shape` (`levels`: a
// factor's, protected by the caller), made in one region. Its elements are not
// initialised, except a list's (NULL) and a character vector's (""). Held by the
// token until the next region: store it at once.
static SEXP new_vector(UnwindToken& token, SEXPTYPE type, R_xlen_t n, Shape shape,
                       SEXP levels = R_NilValue) {
    auto make = [=]() -> SEXP {
        SEXP v = PROTECT(Rf_allocVector(type, n));
        switch (shape) {
            case Shape::Plain:
                break;
            case Shape::Integer64:
                set_class(v, "integer64");
                break;
            case Shape::Date:
                set_class(v, "Date");
                break;
            case Shape::Posixct: {
                SEXP c = PROTECT(Rf_allocVector(STRSXP, 2));
                SET_STRING_ELT(c, 0, Rf_mkChar("POSIXct"));
                SET_STRING_ELT(c, 1, Rf_mkChar("POSIXt"));
                Rf_setAttrib(v, R_ClassSymbol, c);
                UNPROTECT(1);
                set_string_attr(v, "tzone", "UTC");
                break;
            }
            case Shape::DifftimeSecs:
            case Shape::DifftimeDays:
                set_class(v, "difftime");
                set_string_attr(v, "units", shape == Shape::DifftimeSecs ? "secs" : "days");
                break;
            case Shape::Factor:
                Rf_setAttrib(v, R_LevelsSymbol, levels);
                set_class(v, "factor");
                break;
        }
        UNPROTECT(1);
        return v;
    };
    return token.run_protected(make);
}

// Where a converter puts its column: element `idx` of the protected result list
// `owner`. The vector is stored there as soon as its region ends, which is what
// protects it from then on.
struct Slot {
    UnwindToken& token;
    SEXP owner;
    R_xlen_t idx;

    SEXP make(SEXPTYPE type, R_xlen_t n, Shape shape = Shape::Plain,
              SEXP levels = R_NilValue) const {
        SEXP v = new_vector(token, type, n, shape, levels);
        SET_VECTOR_ELT(owner, idx, v);   // no R call between the region and here
        advise_huge_pages(v, type, n);   // before the first write
        return v;
    }
    // the column cannot be held in R: its element stays NULL
    void clear() const { SET_VECTOR_ELT(owner, idx, R_NilValue); }
};

// The data of an R vector of Elt (a logical's are ints).
template <typename Elt> static Elt* vec_data(SEXP v);
template <> inline double* vec_data<double>(SEXP v) { return REAL(v); }
template <> inline int* vec_data<int>(SEXP v) {
    return TYPEOF(v) == LGLSXP ? LOGICAL(v) : INTEGER(v);
}

// A fixed-width column of T as an R vector of type `type` (elements of Elt), `na`
// for nulls. `download(dev, n, dst)` fills the values (download_copy /
// download_convert).
template <typename T, typename Elt, typename Download>
static void fixed_to_r(const cudf::column_view& col, const Slot& slot, SEXPTYPE type,
                       Shape shape, Elt na, Download download) {
    const size_type n = col.size();
    SEXP result = slot.make(type, n, shape);
    if (n == 0) return;
    Elt* dst = vec_data<Elt>(result);
    download(col.data<T>(), n, dst);
    HostValidity v(col);
    v.for_each_null(n, [dst, na](size_type i) { dst[i] = na; });
}

// ... to an R double vector, divided by `scale`.
template <typename T>
static void fixed_to_numeric(const cudf::column_view& col, const Slot& slot, double scale,
                             Shape shape = Shape::Plain) {
    fixed_to_r<T, double>(col, slot, REALSXP, shape, NA_REAL,
                          [scale](const T* dev, size_type n, double* dst) {
        download_convert(dev, n, dst, [scale](T x) { return static_cast<double>(x) / scale; });
    });
}

// ... BOOL8 to an R logical vector.
static void bool_to_r(const cudf::column_view& col, const Slot& slot) {
    fixed_to_r<int8_t, int>(col, slot, LGLSXP, Shape::Plain, NA_LOGICAL,
                            [](const int8_t* dev, size_type n, int* dst) {
        download_convert(dev, n, dst, [](int8_t b) { return b ? TRUE : FALSE; });
    });
}

// Fill `result` from a strings view whose offsets child is OffT wide: rows
// [offset(), offset() + n] of the offsets, chars from the first offset on. The
// offsets come down first; the characters then stream through the staging pool
// and each string is made as soon as its last byte has arrived (one that spans
// chunks is assembled in `carry`). The strings of one chunk are made in one region of
// `token` (see UnwindToken); what can throw is done outside it.
template <typename OffT>
static void fill_strings(const cudf::column_view& col, SEXP result, UnwindToken& token) {
    const size_type n = col.size();
    cudf::strings_column_view sv(col);
    auto offsets_col = sv.offsets();
    std::unique_ptr<OffT[]> off(new OffT[static_cast<size_t>(n) + 1]);
    download_copy<OffT>(offsets_col.data<OffT>() + col.offset(), n + 1, off.get());

    const int64_t base = static_cast<int64_t>(off[0]);
    const size_t total_chars = static_cast<size_t>(off[n] - off[0]);
    HostValidity v(col);
    const bool nulls = v.any();

    // cudf caps one string at size_type, which is R's limit too, but a string past
    // INT_MAX is possible with 64-bit offsets. The first such non-null row is found
    // here, on the host offsets, because a region may not throw: the download stops
    // at it (every earlier row is made first, so an earlier NUL byte is still the
    // error) and the error is raised outside the region.
    size_type too_long = -1;
    if (total_chars > static_cast<size_t>(std::numeric_limits<int>::max())) {
        for (size_type i = 0; i < n; ++i) {
            if (static_cast<int64_t>(off[i + 1]) - static_cast<int64_t>(off[i]) >
                    static_cast<int64_t>(std::numeric_limits<int>::max()) &&
                !(nulls && v.is_null(i))) {
                too_long = i;
                break;
            }
        }
    }

    // A short string repeated (the common case) skips Rf_mkCharLenCE's hash and
    // lookup: a direct-mapped cache keyed by the bytes (<= 16) hands back the
    // CHARSXP made for them last time. Every cached CHARSXP is in `result`, so it
    // stays protected. `slack`: 16 readable bytes follow p (a staging chunk has
    // them), so the key is two plain loads instead of a byte loop.
    // A longer string (up to 1 KiB) is keyed by its first and last 8 bytes and its
    // length, and confirmed against the cached CHARSXP's bytes.
    struct Entry { uint64_t k0 = 0, k1 = 0; SEXP s = nullptr; const char* cp = nullptr; uint32_t len = 0; };
    std::unique_ptr<Entry[]> cache(n >= 1024 ? new Entry[2048] : nullptr);

    auto emit = [&](size_type i, const char* p, size_t len, bool slack) {
        if (len == 0) return;   // the vector starts as ""
        // The two cached cases are written out: sharing their lookup makes every
        // string column's download 6% slower.
        if (cache && len <= 16) {
            uint64_t k0, k1;
            if (slack) {
                std::memcpy(&k0, p, 8);
                std::memcpy(&k1, p + 8, 8);
            } else {
                k0 = k1 = 0;
                for (size_t b = 0; b < len; ++b) {
                    uint64_t& k = b < 8 ? k0 : k1;
                    k |= static_cast<uint64_t>(static_cast<unsigned char>(p[b])) << ((b & 7) * 8);
                }
            }
            if (len < 8) { k0 &= (1ULL << (len * 8)) - 1; k1 = 0; }
            else if (len < 16) { k1 &= (1ULL << ((len - 8) * 8)) - 1; }
            Entry& e = cache[((k0 * 0x9E3779B97F4A7C15ULL) ^ (k1 * 0xC2B2AE3D27D4EB4FULL) ^ len) >> 53];
            if (e.s && e.len == len && e.k0 == k0 && e.k1 == k1) {
                SET_STRING_ELT(result, i, e.s);
                return;
            }
            SEXP s = r_mk_utf8_char(p, static_cast<int>(len));
            SET_STRING_ELT(result, i, s);
            e.k0 = k0; e.k1 = k1; e.len = static_cast<uint32_t>(len); e.s = s; e.cp = nullptr;
            return;
        }
        if (cache && len <= 1024) {
            uint64_t k0, k1;
            std::memcpy(&k0, p, 8);
            std::memcpy(&k1, p + len - 8, 8);
            Entry& e = cache[((k0 * 0x9E3779B97F4A7C15ULL) ^ (k1 * 0xC2B2AE3D27D4EB4FULL) ^ len) >> 53];
            if (e.s && e.len == len && e.k0 == k0 && e.k1 == k1 && e.cp &&
                std::memcmp(e.cp, p, len) == 0) {
                SET_STRING_ELT(result, i, e.s);
                return;
            }
            SEXP s = r_mk_utf8_char(p, static_cast<int>(len));
            SET_STRING_ELT(result, i, s);
            e.k0 = k0; e.k1 = k1; e.len = static_cast<uint32_t>(len); e.s = s; e.cp = CHAR(s);
            return;
        }
        SET_STRING_ELT(result, i, r_mk_utf8_char(p, static_cast<int>(len)));
    };

    // Null rows are set to NA once at the end (the loop below never makes a string
    // of a null row's bytes).
    const auto set_nulls = [&] {
        if (nulls) v.for_each_null(n, [&](size_type i) { SET_STRING_ELT(result, i, NA_STRING); });
    };

    if (total_chars == 0) {   // every string is empty
        set_nulls();
        return;
    }

    size_type row = 0;
    size_t s = 0;                 // start of string `row`, relative to the first char
    std::vector<char> carry;      // what has arrived of a string spanning chunks
    staging::download_chunks(sv.chars_begin(cudf::get_default_stream()) + base, total_chars, 1,
        [&](const char* buf, size_t c0, size_t nb) {
            const size_t c1 = c0 + nb;
            // The string begun in an earlier chunk, if it ends in this one, is
            // completed in `carry` here: vector::insert may throw.
            bool completes = false;
            if (row < n && row != too_long && s < c0 &&
                static_cast<size_t>(static_cast<int64_t>(off[row + 1]) - base) <= c1) {
                completes = true;
                if (!(nulls && v.is_null(row))) {
                    const size_t e = static_cast<size_t>(static_cast<int64_t>(off[row + 1]) - base);
                    carry.insert(carry.end(), buf, buf + (e - c0));
                }
            }
            // R's calls and plain loops only (see UnwindToken)
            auto make_rows = [&]() -> SEXP {
                while (row < n && row != too_long) {
                    const size_t e = static_cast<size_t>(static_cast<int64_t>(off[row + 1]) - base);
                    if (e > c1) break;
                    // a null row's bytes (libcudf allows them) are never made into a string
                    const bool null_row = nulls && v.is_null(row);
                    if (s >= c0) {
                        if (!null_row) emit(row, buf + (s - c0), e - s, true);
                    } else if (!null_row) {
                        emit(row, carry.data(), carry.size(), false);
                    }
                    s = e;
                    ++row;
                }
                return R_NilValue;
            };
            token.run_protected(make_rows);
            if (completes) carry.clear();
            if (row == too_long) Rcpp::stop("a string is too long for R");
            if (row < n && s < c1) {
                // the string in progress: keep what has arrived of it
                const size_t from = std::max(s, c0);
                carry.insert(carry.end(), buf + (from - c0), buf + nb);
            }
        });
    set_nulls();
}

// Fill `result` from a strings view, each row's string looked up on its own; either
// offset width.
static void fill_text(const cudf::column_view& col, SEXP result, UnwindToken& token) {
    if (col.child(0).type().id() == type_id::INT64) {
        fill_strings<int64_t>(col, result, token);
    } else {
        fill_strings<int32_t>(col, result, token);
    }
}

// Above this share of distinct values the strings themselves are the whole cost
// (the share of the non-null rows; test hook gpu_collect_text_max_share()). A value
// >= 1 forces the route: the estimate is not made. A value <= 0 never takes it.
static std::atomic<double> g_collect_text_max_share{0.7};

// Fill `result` from a dictionary with string keys (offsets OffT wide) and INT32
// indices: every key becomes one CHARSXP and every row a pointer to it. False, with
// `result` untouched, when a key holds a NUL byte or is longer than R can hold: the
// caller then takes today's route, which raises today's error for the first such
// string in row order.
//
// The keys' offsets and bytes come down to host buffers first, and the NUL and
// length checks run on them (check_cuda and `new` throw C++ exceptions, which must
// stay out of the region). The R strings are then made under `token`: the only R
// allocations of the route while the dictionary is held (see UnwindToken). The codes
// stream through the staging pool afterwards; that loop allocates no R memory.
template <typename OffT>
static bool fill_from_dictionary(const cudf::column_view& dict, UnwindToken& token,
                                 SEXP result) {
    const cudf::column_view keys = cudf::dictionary_column_view(dict).keys();
    const size_type nkeys = keys.size();
    std::unique_ptr<OffT[]> off(new OffT[static_cast<size_t>(nkeys) + 1]);
    off[0] = 0;
    std::unique_ptr<char[]> bytes;
    int64_t base = 0;
    if (nkeys > 0) {
        cudf::strings_column_view sv(keys);
        download_copy<OffT>(sv.offsets().data<OffT>() + keys.offset(), nkeys + 1, off.get());
        base = static_cast<int64_t>(off[0]);
        const size_t total = static_cast<size_t>(static_cast<int64_t>(off[nkeys]) - base);
        bytes.reset(new char[total + 1]);
        if (total > 0) {
            staging::download_chunks(sv.chars_begin(cudf::get_default_stream()) + base, total, 1,
                [&](const char* host, size_t at, size_t nb) { std::memcpy(bytes.get() + at, host, nb); });
            if (std::memchr(bytes.get(), 0, total) != nullptr) return false;
        }
        for (size_type i = 0; i < nkeys; ++i) {
            if (static_cast<int64_t>(off[i + 1]) - static_cast<int64_t>(off[i]) >
                static_cast<int64_t>(std::numeric_limits<int>::max())) return false;
        }
    }
    const HostValidity key_nulls(keys);   // encode() makes no null keys; a null one is NA

    // Only R's own calls and plain loops in here (see UnwindToken).
    const char* chars = bytes.get();
    const OffT* o = off.get();
    const HostValidity* kv = &key_nulls;
    auto make_keys = [=]() -> SEXP {
        SEXP ks = PROTECT(Rf_allocVector(STRSXP, nkeys));   // every element ""
        for (size_type i = 0; i < nkeys; ++i) {
            const int len = static_cast<int>(static_cast<int64_t>(o[i + 1]) - static_cast<int64_t>(o[i]));
            if (len > 0) {
                SET_STRING_ELT(ks, i, Rf_mkCharLenCE(chars + (static_cast<int64_t>(o[i]) - base),
                                                     len, CE_UTF8));
            }
        }
        kv->for_each_null(nkeys, [ks](size_type i) { SET_STRING_ELT(ks, i, NA_STRING); });
        UNPROTECT(1);
        return ks;
    };
    const SEXP key_strings = token.run_protected(make_keys);   // protected by the token
    // Nothing below allocates R memory and no region runs before the function ends, so
    // the keys stay protected and the pointers stay valid.
    const SEXP* key = STRING_PTR_RO(key_strings);

    HostValidity v(dict);
    const bool nulls = v.any();
    bool out_of_range = false;
    download_chunks_of<int32_t>(dict.child(0).data<int32_t>() + dict.offset(), dict.size(),
        [&](const int32_t* code, size_type at, size_type cnt) {
            // the index under a null row can be anything: never looked at
            for (size_type j = 0; j < cnt; ++j) {
                if (nulls && v.is_null(at + j)) {
                    SET_STRING_ELT(result, at + j, NA_STRING);
                } else if (code[j] < 0 || code[j] >= nkeys) {
                    out_of_range = true;
                    SET_STRING_ELT(result, at + j, NA_STRING);
                } else {
                    SET_STRING_ELT(result, at + j, key[code[j]]);
                }
            }
        });
    if (out_of_range) Rcpp::stop("collect(): a dictionary code is outside its keys");
    return true;
}

// Text whose values repeat, encoded on the GPU first: R then looks up each
// distinct string once instead of once per row. False, with `result` untouched,
// when the route would not pay or cannot run: the values hardly repeat (looking up
// the strings is the whole cost then), the GPU has no room for the sketch or the
// codes, or a key has a NUL byte (today's route then raises today's error).
//
// The rule counts the non-null rows only: a null row costs no lookup on either
// route, and cudf's sketch leaves nulls out, so the route is taken when the estimate
// of distinct values is at most `share` of the non-null rows. A column with no
// non-null row has nothing to gain and never takes it (unless forced).
static bool fill_encoded(const cudf::column_view& col, SEXP result, UnwindToken& token) {
    const double share = g_collect_text_max_share.load(std::memory_order_relaxed);
    if (share <= 0) return false;
    try {
        if (share < 1.0) {
            const size_type non_null = col.size() - col.null_count();
            if (non_null == 0) return false;
            const cudf::approx_distinct_count sketch(cudf::table_view({col}));
            if (static_cast<double>(sketch.estimate()) > share * static_cast<double>(non_null)) return false;
        }
    } catch (const std::bad_alloc&) {   // rmm::out_of_memory is one
        return false;
    }
    std::unique_ptr<cudf::column> dict;
    try {
        dict = cudf::dictionary::encode(col);
    } catch (const std::bad_alloc&) {
        return false;
    }
    const cudf::column_view dv = dict->view();
    if (dv.num_children() != 2 || dv.child(0).type().id() != type_id::INT32) return false;
    // an empty key set (every row null) may have no offsets child
    const cudf::column_view keys = cudf::dictionary_column_view(dv).keys();
    const bool wide = keys.num_children() > 0 && keys.child(0).type().id() == type_id::INT64;
    const bool filled = wide ? fill_from_dictionary<int64_t>(dv, token, result)
                             : fill_from_dictionary<int32_t>(dv, token, result);
    if (!filled) return false;
    cuplyr::sorted_path::hit(cuplyr::sorted_path::Site::CollectText);
    return true;
}

// Fill `result`, a character vector of col.size() elements, from a strings column
// (either offset width, possibly a sliced view): encoded first when `may_encode`, it
// has at least the route's row threshold (sorted_path.hpp) and few distinct values;
// else every row's string is looked up. The keys of a dictionary (the levels of a
// factor) are distinct by definition: the sketch would be pure cost, so they never
// take the encoded route.
static void fill_character(const cudf::column_view& col, SEXP result, UnwindToken& token,
                           bool may_encode) {
    const size_type n = col.size();
    if (n == 0) return;
    if (may_encode && n >= cuplyr::sorted_path::min_rows(cuplyr::sorted_path::Route::CollectText) &&
        fill_encoded(col, result, token)) {
        return;
    }
    fill_text(col, result, token);
}

// INT64 column to a bit64::integer64 vector: the int64 bits in a REALSXP with
// class "integer64", nulls as INT64_MIN (bit64's NA).
static void int64_to_bits(const cudf::column_view& col, const Slot& slot) {
    const size_type n = col.size();
    SEXP rv = slot.make(REALSXP, n, Shape::Integer64);
    if (n > 0) {
        int64_t* dst = reinterpret_cast<int64_t*>(REAL(rv));
        download_copy<int64_t>(col.data<int64_t>(), n, dst);
        HostValidity v(col);
        v.for_each_null(n, [dst](size_type j) { dst[j] = std::numeric_limits<int64_t>::min(); });
    }
}

// Rows of a fixed-width column as T (the column's own storage type), honouring
// the view's offset. Null slots hold whatever the device had.
template <typename T>
static std::vector<T> fetch_fixed(const cudf::column_view& col) {
    const size_type n = col.size();
    std::vector<T> out(n);
    if (n > 0) {
        check_cuda(cudaMemcpy(out.data(),
                              static_cast<const char*>(col.head()) + sizeof(T) * col.offset(),
                              n * sizeof(T), cudaMemcpyDeviceToHost),
                   "collect memcpy");
    }
    return out;
}

// The small integer types and UINT32 as the R vector Vec (every value fits
// exactly), `na` for nulls.
template <typename T, typename Elt>
static void fetched_to_r(const cudf::column_view& col, const Slot& slot, SEXPTYPE type, Elt na) {
    const size_type n = col.size();
    std::vector<T> v = fetch_fixed<T>(col);
    Elt* dst = vec_data<Elt>(slot.make(type, n));
    for (size_type j = 0; j < n; ++j) dst[j] = static_cast<Elt>(v[j]);
    HostValidity hv(col);
    if (hv.any()) {
        for (size_type j = 0; j < n; ++j) if (hv.is_null(j)) dst[j] = na;
    }
}

// UINT64 to integer64 bits; a value past INT64_MAX has no integer64 form, so
// the column is reported unholdable (false) rather than wrapped.
static bool uint64_to_bits(const cudf::column_view& col, const Slot& slot) {
    const size_type n = col.size();
    std::vector<uint64_t> v = fetch_fixed<uint64_t>(col);
    HostValidity hv(col);
    int64_t* dst = reinterpret_cast<int64_t*>(REAL(slot.make(REALSXP, n, Shape::Integer64)));
    const uint64_t max = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    for (size_type j = 0; j < n; ++j) {
        if (hv.any() && hv.is_null(j)) {
            dst[j] = std::numeric_limits<int64_t>::min();
        } else if (v[j] > max) {
            slot.clear();
            return false;
        } else {
            dst[j] = static_cast<int64_t>(v[j]);
        }
    }
    return true;
}

// TIMESTAMP_NANOSECONDS to POSIXct seconds. Whole seconds and the remainder are
// divided apart so a 19-digit epoch loses nothing before the final addition;
// `lossy` is set when a value is not a whole microsecond (a double cannot hold
// the rest at current epochs).
static void timestamp_ns_to_r(const cudf::column_view& col, const Slot& slot, bool& lossy) {
    const size_type n = col.size();
    std::vector<int64_t> v = fetch_fixed<int64_t>(col);
    HostValidity hv(col);
    double* rv = REAL(slot.make(REALSXP, n, Shape::Posixct));
    for (size_type j = 0; j < n; ++j) {
        if (hv.any() && hv.is_null(j)) { rv[j] = NA_REAL; continue; }
        const int64_t sec = v[j] / 1000000000;
        const int64_t rem = v[j] % 1000000000;
        rv[j] = static_cast<double>(sec) + static_cast<double>(rem) / 1e9;
        if (v[j] % 1000 != 0) lossy = true;
    }
}

// DURATION_SECONDS..NANOSECONDS to difftime in seconds (R has no sub-second
// unit); `lossy` when a tick count is past 2^53.
static void duration_to_r(const cudf::column_view& col, const Slot& slot,
                          double ticks_per_sec, bool& lossy) {
    const size_type n = col.size();
    std::vector<int64_t> v = fetch_fixed<int64_t>(col);
    HostValidity hv(col);
    const int64_t lim = static_cast<int64_t>(1) << 53;
    double* rv = REAL(slot.make(REALSXP, n, Shape::DifftimeSecs));
    for (size_type j = 0; j < n; ++j) {
        if (hv.any() && hv.is_null(j)) { rv[j] = NA_REAL; continue; }
        if (v[j] > lim || v[j] < -lim) lossy = true;
        rv[j] = static_cast<double>(v[j]) / ticks_per_sec;
    }
}

static const double kPow10[] = {1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,
                                1e8,  1e9,  1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
                                1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};

// unscaled * 10^scale as the nearest double. Exact operands (|unscaled| <= 2^53,
// |scale| <= 22) need one correctly rounded multiply/divide; anything else goes
// through strtod of the decimal text. Returns false when the value is beyond
// the double range. `lossy`: more than 15 significant digits, or a non-zero
// value that underflows to 0.
static bool decimal_to_double(__int128_t x, int scale, double& out, bool& lossy) {
    if (x == 0) { out = 0.0; return true; }
    const bool neg = x < 0;
    unsigned __int128 m = neg ? -static_cast<unsigned __int128>(x) : static_cast<unsigned __int128>(x);
    const unsigned __int128 e15 = 1000000000000000ULL;
    if (m >= e15) {
        unsigned __int128 t = m;
        while (t % 10 == 0) t /= 10;
        if (t >= e15) lossy = true;
    }
    if (m <= (static_cast<unsigned __int128>(1) << 53) && scale >= -22 && scale <= 22) {
        const double d = static_cast<double>(static_cast<uint64_t>(m));
        out = scale < 0 ? d / kPow10[-scale] : d * kPow10[scale];
        if (neg) out = -out;
        return true;
    }
    char buf[96];
    int len = 0;
    char digits[48];
    int nd = 0;
    for (unsigned __int128 t = m; t > 0; t /= 10) {
        digits[nd++] = static_cast<char>('0' + static_cast<int>(t % 10));
    }
    if (neg) buf[len++] = '-';
    while (nd > 0) buf[len++] = digits[--nd];
    std::snprintf(buf + len, sizeof(buf) - len, "e%d", scale);
    out = std::strtod(buf, nullptr);
    if (std::isinf(out)) return false;
    if (out == 0.0) lossy = true;
    return true;
}

// DECIMAL32/64/128 (rep type Rep) to double, into the n doubles `alloc()` returns (called
// once, after the host copy is fetched); false when a value is beyond the double range.
template <typename Rep, typename Alloc>
static bool decimal_fill(const cudf::column_view& col, bool& lossy, Alloc alloc) {
    const size_type n = col.size();
    std::vector<Rep> v = fetch_fixed<Rep>(col);
    HostValidity hv(col);
    const int scale = static_cast<int>(col.type().scale());
    double* rv = alloc();
    for (size_type j = 0; j < n; ++j) {
        if (hv.any() && hv.is_null(j)) { rv[j] = NA_REAL; continue; }
        double d;
        if (!decimal_to_double(static_cast<__int128_t>(v[j]), scale, d, lossy)) return false;
        rv[j] = d;
    }
    return true;
}

// ... into an R vector in `slot`; false (the slot cleared) when a value is beyond the
// double range.
template <typename Rep>
static bool decimal_to_r(const cudf::column_view& col, const Slot& slot, bool& lossy) {
    const size_type n = col.size();
    const bool ok = decimal_fill<Rep>(col, lossy, [&] { return REAL(slot.make(REALSXP, n)); });
    if (!ok) slot.clear();
    return ok;
}

// A DECIMAL32/64/128 column as a FLOAT64 device column, through the same
// converter collect() uses (correctly rounded for <= 15 digits and a scale within
// 10^22; `lossy` otherwise). `overflow` is set, and the column is all null, when
// a value is beyond the double range. R raises both conditions.
//
// Its caller (the parquet reader) holds a device column, so this makes no R object at
// all: an R allocation here could jump and leak that column. The doubles are made on
// the host and uploaded from there.
std::unique_ptr<cudf::column> decimal_to_f64_column(const cudf::column_view& col,
                                                    bool& lossy, bool& overflow) {
    const size_type n = col.size();
    std::unique_ptr<double[]> host(new double[n > 0 ? n : 1]);
    auto alloc = [&] { return host.get(); };
    bool held = false;
    switch (col.type().id()) {
        case type_id::DECIMAL32: held = decimal_fill<int32_t>(col, lossy, alloc); break;
        case type_id::DECIMAL64: held = decimal_fill<int64_t>(col, lossy, alloc); break;
        default: held = decimal_fill<__int128_t>(col, lossy, alloc); break;
    }
    if (!held) {
        overflow = true;
        return cudf::make_numeric_column(data_type{type_id::FLOAT64}, col.size(),
                                         mask_state::ALL_NULL);
    }
    return doubles_to_gpu(host.get(), n);
}

// The codes (index + 1, NA where the row is null) of a dictionary column whose
// index child is stored as T, written to `dst` (col.size() ints).
template <typename T>
static void dictionary_codes(const cudf::column_view& col, int* dst) {
    const size_type n = col.size();
    // the indices child at the parent's offset (indices() does not apply it)
    const cudf::column_view& ic = col.child(0);
    cudf::column_view iv(ic.type(), n, ic.head(), nullptr, 0, col.offset() + ic.offset());
    download_convert<T, int>(iv.data<T>(), n, dst,
                             [](T x) {
                                 // unsigned: a garbage index under a null row must not overflow
                                 return static_cast<int>(static_cast<uint32_t>(x) + 1u);
                             });
    HostValidity hv(col);
    hv.for_each_null(n, [dst](size_type j) { dst[j] = NA_INTEGER; });
}

// A dictionary with string keys to a factor (levels = every key in key order,
// code = index + 1), whatever integer type the indices have. Other key types are
// unholdable (false, the slot left NULL). Whether there are keys to read is a
// property of the column, not of its size: a zero-row view keeps its levels. An empty
// dictionary built without children has none.
static bool dictionary_to_factor(const cudf::column_view& col, const Slot& slot) {
    const size_type n = col.size();
    size_type nkeys = 0;
    cudf::column_view keys;
    type_id index_type = type_id::INT32;
    if (col.num_children() == 2) {
        cudf::dictionary_column_view dv(col);
        keys = dv.keys();
        if (keys.type().id() != type_id::STRING) return false;
        index_type = col.child(0).type().id();
        if ((index_type == type_id::INT64 || index_type == type_id::UINT32 ||
             index_type == type_id::UINT64) &&
            keys.size() >= std::numeric_limits<int32_t>::max()) {
            return false;  // codes are R integers
        }
        switch (index_type) {
            case type_id::INT8: case type_id::INT16: case type_id::INT32: case type_id::INT64:
            case type_id::UINT8: case type_id::UINT16: case type_id::UINT32: case type_id::UINT64:
                break;
            default:
                return false;
        }
        nkeys = keys.size();
    } else if (n > 0) {
        return false;
    }
    Rcpp::Shield<SEXP> levels(new_vector(slot.token, STRSXP, nkeys, Shape::Plain));
    if (nkeys > 0) fill_character(keys, levels, slot.token, false);
    int* codes = INTEGER(slot.make(INTSXP, n, Shape::Factor, levels));
    if (n == 0) return true;
    switch (index_type) {
        case type_id::INT8:   dictionary_codes<int8_t>(col, codes); break;
        case type_id::INT16:  dictionary_codes<int16_t>(col, codes); break;
        case type_id::INT32:  dictionary_codes<int32_t>(col, codes); break;
        case type_id::INT64:  dictionary_codes<int64_t>(col, codes); break;
        case type_id::UINT8:  dictionary_codes<uint8_t>(col, codes); break;
        case type_id::UINT16: dictionary_codes<uint16_t>(col, codes); break;
        case type_id::UINT32: dictionary_codes<uint32_t>(col, codes); break;
        default:              dictionary_codes<uint64_t>(col, codes); break;
    }
    return true;
}

// One column to its R vector, stored in `slot`; the single converter behind
// gpu_collect(), gpu_collect_slice() and gpu_head(). False, with the slot NULL, means
// the column cannot be held in R (a LIST, a value past INT64_MAX, ...); `lossy` is
// set when values were rounded. The conditions themselves are raised on the R side
// (collect_frame()).
static bool collect_column(const cudf::column_view& col, bool& lossy, const Slot& slot) {
    switch (col.type().id()) {
        case type_id::FLOAT64:
            fixed_to_r<double, double>(col, slot, REALSXP, Shape::Plain, NA_REAL,
                                       download_copy<double>);
            return true;
        case type_id::FLOAT32:
            fixed_to_numeric<float>(col, slot, 1.0);
            return true;
        case type_id::INT32:
            fixed_to_r<int32_t, int>(col, slot, INTSXP, Shape::Plain, NA_INTEGER,
                                     download_copy<int32_t>);
            return true;
        case type_id::BOOL8:
            bool_to_r(col, slot);
            return true;
        case type_id::INT64:
            int64_to_bits(col, slot);
            return true;
        case type_id::TIMESTAMP_DAYS:
            fixed_to_numeric<int32_t>(col, slot, 1.0, Shape::Date);
            return true;
        case type_id::TIMESTAMP_MICROSECONDS:
            fixed_to_numeric<int64_t>(col, slot, 1e6, Shape::Posixct);
            return true;
        case type_id::STRING:
            fill_character(col, slot.make(STRSXP, col.size()), slot.token, true);
            return true;
        case type_id::INT8:
            fetched_to_r<int8_t, int>(col, slot, INTSXP, NA_INTEGER);
            return true;
        case type_id::INT16:
            fetched_to_r<int16_t, int>(col, slot, INTSXP, NA_INTEGER);
            return true;
        case type_id::UINT8:
            fetched_to_r<uint8_t, int>(col, slot, INTSXP, NA_INTEGER);
            return true;
        case type_id::UINT16:
            fetched_to_r<uint16_t, int>(col, slot, INTSXP, NA_INTEGER);
            return true;
        case type_id::UINT32:
            fetched_to_r<uint32_t, double>(col, slot, REALSXP, NA_REAL);
            return true;
        case type_id::UINT64:
            return uint64_to_bits(col, slot);
        case type_id::TIMESTAMP_SECONDS:
            fixed_to_numeric<int64_t>(col, slot, 1.0, Shape::Posixct);
            return true;
        case type_id::TIMESTAMP_MILLISECONDS:
            fixed_to_numeric<int64_t>(col, slot, 1e3, Shape::Posixct);
            return true;
        case type_id::TIMESTAMP_NANOSECONDS:
            timestamp_ns_to_r(col, slot, lossy);
            return true;
        case type_id::DURATION_DAYS:
            fixed_to_numeric<int32_t>(col, slot, 1.0, Shape::DifftimeDays);
            return true;
        case type_id::DURATION_SECONDS:
            duration_to_r(col, slot, 1.0, lossy);
            return true;
        case type_id::DURATION_MILLISECONDS:
            duration_to_r(col, slot, 1e3, lossy);
            return true;
        case type_id::DURATION_MICROSECONDS:
            duration_to_r(col, slot, 1e6, lossy);
            return true;
        case type_id::DURATION_NANOSECONDS:
            duration_to_r(col, slot, 1e9, lossy);
            return true;
        case type_id::DECIMAL32:
            return decimal_to_r<int32_t>(col, slot, lossy);
        case type_id::DECIMAL64:
            return decimal_to_r<int64_t>(col, slot, lossy);
        case type_id::DECIMAL128:
            return decimal_to_r<__int128_t>(col, slot, lossy);
        case type_id::DICTIONARY32:
            return dictionary_to_factor(col, slot);
        default:
            return false;
    }
}

// The data.frame of the table's columns; `names` is the caller's (a .Call argument,
// protected). Everything R makes goes through `token` (see the rules above).
static SEXP collect_view(const cudf::table_view& view, SEXP names, UnwindToken& token) {
    const int nrow = view.num_rows();
    const int ncol = view.num_columns();
    if (TYPEOF(names) != STRSXP) Rcpp::stop("`col_names` must be a character vector");

    Rcpp::Shield<SEXP> result(new_vector(token, VECSXP, ncol, Shape::Plain));
    std::vector<int> lossy_cols, unholdable_cols;  // 1-based
    for (int i = 0; i < ncol; ++i) {
        bool lossy = false;
        const Slot slot{token, result, i};
        if (!collect_column(view.column(i), lossy, slot)) unholdable_cols.push_back(i + 1);
        if (lossy) lossy_cols.push_back(i + 1);
    }

    // The attributes, in one region. collect_frame() turns the first two into the
    // classed warning / error.
    auto finish = [&]() -> SEXP {
        Rf_setAttrib(result, R_NamesSymbol, names);
        const std::vector<int>* cols[2] = {&lossy_cols, &unholdable_cols};
        const char* attrs[2] = {"cuplyr_lossy", "cuplyr_unholdable"};
        for (int k = 0; k < 2; ++k) {
            if (cols[k]->empty()) continue;
            SEXP idx = PROTECT(Rf_allocVector(INTSXP, static_cast<R_xlen_t>(cols[k]->size())));
            std::copy(cols[k]->begin(), cols[k]->end(), INTEGER(idx));
            Rf_setAttrib(result, Rf_install(attrs[k]), idx);
            UNPROTECT(1);
        }
        set_class(result, "data.frame");
        SEXP rn = PROTECT(Rf_allocVector(INTSXP, 2));
        INTEGER(rn)[0] = NA_INTEGER;
        INTEGER(rn)[1] = -nrow;
        Rf_setAttrib(result, R_RowNamesSymbol, rn);
        UNPROTECT(1);
        return R_NilValue;
    };
    token.run_protected(finish);
    return result;
}

} // namespace cuplyr

// An integer vector of two elements.
static SEXP int_pair(int a, int b) {
    SEXP out = Rf_allocVector(INTSXP, 2);
    INTEGER(out)[0] = a;
    INTEGER(out)[1] = b;
    return out;
}

// Test hook: the share of rows up to which collect() encodes a text column first.
// `x` NA reads it; a number sets it (0 never takes the route, >= 1 always does, skipping
// the estimate). Returns the old value, so passing it back restores it.
// [[Rcpp::export]]
double gpu_collect_text_max_share(double x) {
    const double old = cuplyr::g_collect_text_max_share.load();
    if (ISNAN(x)) return old;
    if (x < 0) Rcpp::stop("gpu_collect_text_max_share(): `x` must not be negative");
    cuplyr::g_collect_text_max_share.store(x);
    return old;
}

// Test hook: whether collect() advises huge pages for large fixed-width result vectors.
// `on` NA reads it; TRUE or FALSE sets it. Returns the old setting, so passing it back
// restores it.
// [[Rcpp::export]]
bool gpu_collect_hugepages(SEXP on) {
    const bool old = cuplyr::g_collect_hugepages.load();
    const int v = Rf_asLogical(on);
    if (v != NA_LOGICAL) cuplyr::g_collect_hugepages.store(v != 0);
    return old;
}

// Test hook: how many result vectors collect() has advised so far in this process (a
// madvise() call that succeeded).
// [[Rcpp::export]]
double gpu_collect_hugepage_count() {
    return static_cast<double>(cuplyr::g_collect_hugepage_count.load());
}

// Row and column count of a table. print() asks for it on its way, so the rules above the
// download code apply: no named XPtr, a plain vector, rng = false.
// [[Rcpp::export(rng = false)]]
SEXP gpu_dim(SEXP xptr) {
    using namespace cuplyr;
    int nrow, ncol;
    {
        cudf::table_view view = get_table_view_raw(xptr);
        nrow = view.num_rows();
        ncol = view.num_columns();
    }   // the view (it holds a std::vector) is gone before R allocates
    return int_pair(nrow, ncol);
}

// gpu_dim() that does not throw for a NULL address (what readRDS()/unserialize() leave of
// a saved table): both counts are NA, which no table has, and the caller raises its own
// error. Everything else behaves as gpu_dim() does. Verbs read a size on their way in, so
// one cheap test here beats a tryCatch() there.
// [[Rcpp::export(rng = false)]]
SEXP gpu_dim_or_gone(SEXP xptr) {
    using namespace cuplyr;
    if (TYPEOF(xptr) == EXTPTRSXP && R_ExternalPtrAddr(xptr) == nullptr) {
        return int_pair(NA_INTEGER, NA_INTEGER);
    }
    return gpu_dim(xptr);
}

// Does the external pointer hold a usable table? FALSE for a NULL address (what
// readRDS()/unserialize() leave of a saved table) and for a released one.
// [[Rcpp::export]]
bool gpu_table_usable(SEXP xptr) {
    using namespace cuplyr;
    if (TYPEOF(xptr) != EXTPTRSXP) return false;
    auto* p = static_cast<GpuTablePtr*>(R_ExternalPtrAddr(xptr));
    return p != nullptr && *p && !(*p)->released;
}

// Is the external pointer's address NULL (a table restored by readRDS()/unserialize())?
// FALSE for a released table, which keeps its own error.
// [[Rcpp::export]]
bool gpu_table_gone(SEXP xptr) {
    return TYPEOF(xptr) == EXTPTRSXP && R_ExternalPtrAddr(xptr) == nullptr;
}

// The first `n` rows (what print() shows). See the rules above the download code for
// why the arguments are SEXPs and rng = false.
// [[Rcpp::export(rng = false)]]
SEXP gpu_head(SEXP xptr, int n, SEXP col_names) {
    using namespace cuplyr;
    UnwindToken token;   // first: before any C++ object exists
    cudf::table_view view = get_table_view_raw(xptr);

    int nrow = std::min(static_cast<int>(view.num_rows()), n);
    auto parts = cudf::slice(view, {0, nrow});
    return collect_view(parts[0], col_names, token);
}

// Test hook: width in bits of a STRING column's offsets child (64L / 32L), NA for
// any other type. `col_idx` is 0-based.
// [[Rcpp::export]]
IntegerVector gpu_string_offsets_width(SEXP xptr, int col_idx) {
    using namespace cuplyr;
    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    cudf::table_view view = get_table_view(ptr);
    if (col_idx < 0 || col_idx >= view.num_columns()) Rcpp::stop("column index out of range");
    cudf::column_view col = view.column(col_idx);
    if (col.type().id() != cudf::type_id::STRING) return IntegerVector::create(NA_INTEGER);
    // A 0-row strings column from cudf can have no children (no offsets to
    // widen), so only a present INT64 offsets child counts as 64.
    if (col.num_children() == 0) return IntegerVector::create(32);
    return IntegerVector::create(col.child(0).type().id() == cudf::type_id::INT64 ? 64 : 32);
}

// [[Rcpp::export]]
CharacterVector gpu_col_types(SEXP xptr) {
    using namespace cuplyr;

    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    cudf::table_view view = get_table_view(ptr);

    int ncol = view.num_columns();
    CharacterVector result(ncol);
    for (int i = 0; i < ncol; ++i) {
        result[i] = type_label(view.column(i).type().id());
    }
    return result;
}

// Large-strings pre-pass for tbl_gpu(): the byte limit above which an
// upload needs INT64 offsets when libcudf has large strings disabled, -1 when
// they are enabled (the default: nothing more is done on the upload path).
// [[Rcpp::export]]
double large_strings_limit_if_disabled() {
    if (cudf::strings::is_large_strings_enabled()) return -1.0;
    return static_cast<double>(cudf::strings::get_offset64_threshold());
}

// The first character column of the list `cols` whose UTF-8 bytes (counted as
// character_to_gpu() does) reach `limit`: list(index = 1-based, bytes), or NULL.
// Runs before any column is uploaded, so a refusal allocates nothing on the device.
// [[Rcpp::export]]
SEXP first_string_column_over(List cols, double limit) {
    for (R_xlen_t j = 0; j < cols.size(); ++j) {
        SEXP col = cols[j];
        if (TYPEOF(col) != STRSXP) continue;
        cuplyr::PtrCache cache(Rf_xlength(col));
        const double total = static_cast<double>(cuplyr::scan_strings(col, nullptr, cache).total);
        if (total >= limit) {
            return List::create(Named("index") = static_cast<int>(j + 1),
                                Named("bytes") = total);
        }
    }
    return R_NilValue;
}

// The values of an integer64 vector (REALSXP holding int64 bits) as doubles,
// NA for INT64_MIN. Used when bit64 is not installed, to collect and print an
// INT64 column. Exact up to 2^53: the "beyond_2_53" attribute is TRUE when a
// value is larger in magnitude (the conversion rounds it). It finishes a column
// of collect() and print(), so the rules above the download code apply: a SEXP
// argument, no Rcpp vector (an R error would keep `x` for the session), rng = false.
// [[Rcpp::export(rng = false)]]
SEXP int64_bits_to_double(SEXP x) {
    if (TYPEOF(x) != REALSXP) {
        Rcpp::stop("int64_bits_to_double(): `x` must be a double vector, not %s",
                   Rf_type2char(TYPEOF(x)));
    }
    const R_xlen_t n = Rf_xlength(x);
    Rcpp::Shield<SEXP> res(Rf_allocVector(REALSXP, n));
    const int64_t* src = reinterpret_cast<const int64_t*>(REAL(x));
    double* out = REAL(res);
    const int64_t lim = static_cast<int64_t>(1) << 53;
    bool beyond = false;
    for (R_xlen_t i = 0; i < n; ++i) {
        if (src[i] == std::numeric_limits<int64_t>::min()) {
            out[i] = NA_REAL;
        } else {
            out[i] = static_cast<double>(src[i]);
            if (src[i] > lim || src[i] < -lim) beyond = true;
        }
    }
    Rcpp::Shield<SEXP> flag(Rf_ScalarLogical(beyond));
    Rf_setAttrib(res, Rf_install("beyond_2_53"), flag);
    return res;
}

// 1-based column indices, each with a count.
struct ColumnCounts {
    std::vector<int> cols;
    std::vector<double> counts;

    void add(int col, long long count) {
        if (count <= 0) return;
        cols.push_back(col);
        counts.push_back(static_cast<double>(count));
    }

    // Set on `out` as attribute `attr`: the indices, with the counts as their "n".
    void set_attr(SEXP out, const char* attr) const {
        if (cols.empty()) return;
        Rcpp::Shield<SEXP> idx(Rcpp::wrap(cols));
        Rcpp::Shield<SEXP> cnt(Rcpp::wrap(counts));
        Rf_setAttrib(idx, Rf_install("n"), cnt);
        Rf_setAttrib(out, Rf_install(attr), idx);
    }
};

// [[Rcpp::export]]
SEXP df_to_gpu(DataFrame df) {
    using namespace cuplyr;

    int ncol = df.size();
    CharacterVector df_names = df.names();
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.reserve(ncol);
    std::vector<int> fractional_dates;   // 1-based indices of floored Date columns
    ColumnCounts infinite, out_of_range; // timestamp values the GPU type can't hold

    for (int i = 0; i < ncol; ++i) {
        SEXP col = df[i];

        switch (TYPEOF(col)) {
            case REALSXP:
                if (Rf_inherits(col, "Date") || Rf_inherits(col, "POSIXct")) {
                    TimestampUpload up;
                    columns.push_back(Rf_inherits(col, "Date") ? date_to_gpu(col, up)
                                                               : posixct_to_gpu(col, up));
                    if (up.saw_fraction) fractional_dates.push_back(i + 1);
                    infinite.add(i + 1, up.infinite);
                    out_of_range.add(i + 1, up.out_of_range);
                } else if (Rf_inherits(col, "integer64")) {
                    columns.push_back(int64_to_gpu(col));
                } else {
                    columns.push_back(numeric_to_gpu(col));
                }
                break;
            case INTSXP:
                columns.push_back(integer_to_gpu(col));
                break;
            case STRSXP:
                columns.push_back(character_to_gpu(col, CHAR(STRING_ELT(df_names, i))));
                break;
            case LGLSXP:
                columns.push_back(logical_to_gpu(col));
                break;
            default:
                Rcpp::stop("Unsupported column type at index %d", i);
        }
    }

    auto tbl = std::make_unique<cudf::table>(std::move(columns));
    // Keep the XPtr (it protects the pointer) alive while wrap() allocates.
    auto out = make_gpu_table_xptr(std::move(tbl));
    // tbl_gpu() warns for these and strips the attribute
    if (!fractional_dates.empty()) {
        Rcpp::Shield<SEXP> idx(Rcpp::wrap(fractional_dates));
        Rf_setAttrib(out, Rf_install("fractional_dates"), idx);
    }
    infinite.set_attr(out, "infinite_timestamps");
    out_of_range.set_attr(out, "out_of_range_timestamps");
    return out;
}

// The whole table as a data.frame (collect(), pull()). The rules above the download
// code apply: SEXP arguments, no named XPtr, a token made first, rng = false.
// [[Rcpp::export(rng = false)]]
SEXP gpu_collect(SEXP xptr, SEXP col_names) {
    using namespace cuplyr;
    UnwindToken token;
    return collect_view(get_table_view_raw(xptr), col_names, token);
}

// Test hook: gpu_collect() of the rows [begin, end) of a zero-copy cudf::slice()
// view (0-based, end exclusive).
// [[Rcpp::export(rng = false)]]
SEXP gpu_collect_slice(SEXP xptr, SEXP col_names, int begin, int end) {
    using namespace cuplyr;
    UnwindToken token;
    cudf::table_view view = get_table_view_raw(xptr);
    if (begin < 0 || end < begin || end > view.num_rows()) Rcpp::stop("slice bounds out of range");
    auto parts = cudf::slice(view, {begin, end});
    return collect_view(parts[0], col_names, token);
}

// The factor of 1-based `codes` over `levels` (a character vector), built in one
// pass: a code outside 1..length(levels), or NA, becomes NA. Behind
// factor_from_codes() (R/collect.R), which finishes a factor column of collect() and
// print(): the rules above the download code apply, as in int64_bits_to_double().
// [[Rcpp::export(rng = false)]]
SEXP factor_from_codes_cpp(SEXP codes, SEXP levels, bool ordered) {
    if (TYPEOF(codes) != INTSXP) {
        Rcpp::stop("factor_from_codes_cpp(): `codes` must be an integer vector, not %s",
                   Rf_type2char(TYPEOF(codes)));
    }
    const R_xlen_t n = Rf_xlength(codes);
    const R_xlen_t nlev = Rf_xlength(levels);
    Rcpp::Shield<SEXP> out(Rf_allocVector(INTSXP, n));
    const int* src = INTEGER(codes);
    int* dst = INTEGER(out);
    for (R_xlen_t i = 0; i < n; ++i) {
        const int c = src[i];
        dst[i] = (c >= 1 && static_cast<R_xlen_t>(c) <= nlev) ? c : NA_INTEGER;
    }
    Rf_setAttrib(out, R_LevelsSymbol, levels);
    Rcpp::Shield<SEXP> cls(Rf_allocVector(STRSXP, ordered ? 2 : 1));
    if (ordered) SET_STRING_ELT(cls, 0, Rf_mkChar("ordered"));
    SET_STRING_ELT(cls, ordered ? 1 : 0, Rf_mkChar("factor"));
    Rf_setAttrib(out, R_ClassSymbol, cls);
    return out;
}
