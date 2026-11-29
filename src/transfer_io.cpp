// src/transfer_io.cpp
#include <cudf/utilities/default_stream.hpp>
#include "gpu_table.hpp"
#include "cuda_utils.hpp"
#include "r_strings.hpp"
#include "r_to_column.hpp"
#include "transfer_staging.hpp"

#include <cudf/null_mask.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cudf/copying.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/strings/utilities.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <cuda_runtime.h>
#include <cmath>
#include <cstring>
#include <memory>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <algorithm>
#include <string>
#include <vector>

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
// last row (padding) and the unused high bits of the last word stay valid (1),
// as the old byte-at-a-time code left them.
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

// A fixed-width column of OutT from a block converter (see stage_rows).
template <typename OutT, typename BlockFn>
std::unique_ptr<column> upload_fixed(type_id id, size_type n, BlockFn&& block) {
    rmm::device_buffer data(static_cast<size_t>(n) * sizeof(OutT),
                            cudf::get_default_stream(),
                            rmm::mr::get_current_device_resource_ref());
    HostMask mask(n);
    rmm::device_buffer null_mask;
    // after the device buffers: on an exception it is destroyed first and waits
    // for the copies before the buffers are freed
    staging::UploadScope scope;

    const size_type nulls =
        n > 0 ? stage_rows<OutT>(data.data(), n, mask.w.get(), block) : 0;
    if (nulls > 0) {
        null_mask = rmm::device_buffer(mask.bytes(), cudf::get_default_stream(),
                                       rmm::mr::get_current_device_resource_ref());
        staging::UploadSink ms(null_mask.data(), mask.bytes());
        ms.append(mask.w.get(), mask.bytes());
        ms.finish();
    }
    scope.finish();
    return std::make_unique<column>(data_type{id}, n, std::move(data), std::move(null_mask),
                                    nulls);
}

} // namespace

// Create GPU column from R numeric vector. The doubles are copied as they are
// (an NA keeps its payload); NA (R_IsNA) is null, NaN stays a value.
std::unique_ptr<column> numeric_to_gpu(NumericVector x) {
    const double* src = REAL(x);
    return upload_fixed<double>(type_id::FLOAT64, x.size(),
        [src](size_t r0, int cnt, double* out) {
            std::memcpy(out, src + r0, static_cast<size_t>(cnt) * sizeof(double));
            uint64_t v = 0;
            for (int j = 0; j < cnt; ++j) v |= static_cast<uint64_t>(!is_r_na(src[r0 + j])) << j;
            return v;
        });
}

// Create GPU INT64 column from a bit64::integer64 vector: a REALSXP whose 8
// bytes are the int64 value, NA being INT64_MIN. The payload is copied as is
// and INT64_MIN becomes null (the one place this mapping is written for upload;
// int64_to_bits() below is its inverse for collect).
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

// Create GPU column from R integer vector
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

// Create GPU column from R logical vector: any non-zero value is true, NA is a
// null stored as 0.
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

// Create GPU column from R Date vector (days since epoch). TIMESTAMP_DAYS holds
// whole days, so a fractional Date is floored (the calendar day R prints; a
// truncating cast gives the wrong day below zero) and `up.saw_fraction` is set
// so the R side can warn. NA and NaN are silent nulls; +-Inf and finite values
// beyond int32 days are nulls too, counted in `up.infinite` / `up.out_of_range`
// (the int32 cast of such a double is undefined behaviour).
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

// Create GPU column from R POSIXct vector (seconds since epoch). Nulls and
// counts as in date_to_gpu(), against int64 microseconds.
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

// Create GPU column from R character vector. The offsets child is INT64 once
// the characters reach libcudf's large-strings threshold, INT32 below it (the
// rule in cudf/strings/detail/strings_children.cuh). `col_name` is only for the
// backstop error raised when the data needs INT64 but large strings are disabled.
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
    if (scan.nulls > 0) {
        null_mask = rmm::device_buffer(mask.bytes(), cudf::get_default_stream(),
                                       rmm::mr::get_current_device_resource_ref());
        staging::UploadSink ms(null_mask.data(), mask.bytes());
        ms.append(mask.w.get(), mask.bytes());
        ms.finish();
    }
    scope.finish();

    // Create STRING column with offsets as child
    std::vector<std::unique_ptr<column>> children;
    children.push_back(std::make_unique<column>(
        data_type{large ? type_id::INT64 : type_id::INT32}, static_cast<size_type>(n + 1),
        std::move(offsets), rmm::device_buffer{}, 0));

    return std::make_unique<column>(
        data_type{type_id::STRING},
        n,
        std::move(data),
        std::move(null_mask),
        scan.nulls,
        std::move(children)
    );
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

// The same bytes, unconverted.
template <typename T>
static void download_copy(const T* dev, size_type n, T* out) {
    staging::download_chunks(dev, static_cast<size_t>(n) * sizeof(T), sizeof(T),
        [&](const char* host, size_t off, size_t nbytes) {
            std::memcpy(reinterpret_cast<char*>(out) + off, host, nbytes);
        });
}

// Copy numeric column from GPU to R
NumericVector gpu_to_numeric(const cudf::column_view& col) {
    const size_type n = col.size();
    NumericVector result(Rcpp::no_init(n));
    if (n == 0) return result;

    double* dst = REAL(result);
    download_copy<double>(col.data<double>(), n, dst);

    HostValidity v(col);
    v.for_each_null(n, [dst](size_type i) { dst[i] = NA_REAL; });
    return result;
}

// Copy integer column from GPU to R
IntegerVector gpu_to_integer(const cudf::column_view& col) {
    const size_type n = col.size();
    IntegerVector result(Rcpp::no_init(n));
    if (n == 0) return result;

    int* dst = INTEGER(result);
    download_copy<int32_t>(col.data<int32_t>(), n, dst);

    HostValidity v(col);
    v.for_each_null(n, [dst](size_type i) { dst[i] = NA_INTEGER; });
    return result;
}

// Copy bool column from GPU to R logical
LogicalVector gpu_to_logical(const cudf::column_view& col) {
    const size_type n = col.size();
    LogicalVector result(Rcpp::no_init(n));
    if (n == 0) return result;

    int* dst = LOGICAL(result);
    download_convert<int8_t, int>(col.data<int8_t>(), n, dst,
                                  [](int8_t b) { return b ? TRUE : FALSE; });

    HostValidity v(col);
    v.for_each_null(n, [dst](size_type i) { dst[i] = NA_LOGICAL; });
    return result;
}

// Fill `result` from a strings view whose offsets child is OffT wide: rows
// [offset(), offset() + n] of the offsets, chars from the first offset on. The
// offsets come down first; the characters then stream through the staging pool
// and each string is made as soon as its last byte has arrived (one that spans
// chunks is assembled in `carry`).
template <typename OffT>
static void fill_strings(const cudf::column_view& col, CharacterVector& result) {
    const size_type n = col.size();
    cudf::strings_column_view sv(col);
    auto offsets_col = sv.offsets();
    std::unique_ptr<OffT[]> off(new OffT[static_cast<size_t>(n) + 1]);
    download_copy<OffT>(offsets_col.data<OffT>() + col.offset(), n + 1, off.get());

    const int64_t base = static_cast<int64_t>(off[0]);
    const size_t total_chars = static_cast<size_t>(off[n] - off[0]);
    HostValidity v(col);
    const bool nulls = v.any();

    // A short string repeated (the common case) skips Rf_mkCharLenCE's hash and
    // lookup: a direct-mapped cache keyed by the bytes (<= 16) hands back the
    // CHARSXP made for them last time. Every cached CHARSXP is in `result`, so it
    // stays protected. `slack`: 16 readable bytes follow p (a staging chunk has
    // them), so the key is two plain loads instead of a byte loop.
    // A longer string (up to 1 KiB) is keyed by its first and last 8 bytes and its
    // length, and confirmed against the cached CHARSXP's bytes.
    struct Entry { uint64_t k0 = 0, k1 = 0; SEXP s = nullptr; const char* cp = nullptr; uint32_t len = 0; };
    std::unique_ptr<Entry[]> cache(n >= 1024 ? new Entry[2048] : nullptr);

    // cudf caps one string at size_type, which is R's limit too
    auto emit = [&](size_type i, const char* p, size_t len, bool slack) {
        if (len == 0) return;   // the vector starts as ""
        if (len > static_cast<size_t>(std::numeric_limits<int>::max())) {
            Rcpp::stop("a string is too long for R");
        }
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
            while (row < n) {
                const size_t e = static_cast<size_t>(static_cast<int64_t>(off[row + 1]) - base);
                if (e > c1) break;
                // a null row's bytes (libcudf allows them) are never made into a string
                const bool null_row = nulls && v.is_null(row);
                if (s >= c0) {
                    if (!null_row) emit(row, buf + (s - c0), e - s, true);
                } else {
                    if (!null_row) {
                        carry.insert(carry.end(), buf, buf + (e - c0));
                        emit(row, carry.data(), carry.size(), false);
                    }
                    carry.clear();
                }
                s = e;
                ++row;
            }
            if (row < n && s < c1) {
                // the string in progress: keep what has arrived of it
                const size_t from = std::max(s, c0);
                carry.insert(carry.end(), buf + (from - c0), buf + nb);
            }
        });
    set_nulls();
}

// Copy string column (either offset width, possibly a sliced view) from GPU to R
CharacterVector gpu_to_character(const cudf::column_view& col) {
    size_type n = col.size();
    CharacterVector result(n);

    if (n == 0) return result;

    if (col.child(0).type().id() == type_id::INT64) {
        fill_strings<int64_t>(col, result);
    } else {
        fill_strings<int32_t>(col, result);
    }

    return result;
}

// Fixed-width column of T to an R double vector (NA for nulls), `scale` applied.
template <typename T>
static NumericVector fixed_to_numeric(const cudf::column_view& col, double scale) {
    const size_type n = col.size();
    NumericVector rv(Rcpp::no_init(n));
    if (n == 0) return rv;
    double* dst = REAL(rv);
    download_convert<T, double>(col.data<T>(), n, dst,
                                [scale](T x) { return static_cast<double>(x) / scale; });
    HostValidity v(col);
    v.for_each_null(n, [dst](size_type j) { dst[j] = NA_REAL; });
    return rv;
}

// INT64 column to a bit64::integer64 vector: the int64 bits in a REALSXP with
// class "integer64", nulls as INT64_MIN (bit64's NA).
static SEXP int64_to_bits(const cudf::column_view& col) {
    const size_type n = col.size();
    Rcpp::NumericVector rv(Rcpp::no_init(n));
    int64_t* dst = reinterpret_cast<int64_t*>(REAL(rv));
    if (n > 0) {
        download_copy<int64_t>(col.data<int64_t>(), n, dst);
        HostValidity v(col);
        v.for_each_null(n, [dst](size_type j) { dst[j] = std::numeric_limits<int64_t>::min(); });
    }
    rv.attr("class") = "integer64";
    return rv;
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

// INT8/INT16/UINT8/UINT16 to an R integer vector.
template <typename T>
static SEXP small_int_to_r(const cudf::column_view& col) {
    const size_type n = col.size();
    std::vector<T> v = fetch_fixed<T>(col);
    IntegerVector rv(n);
    for (size_type j = 0; j < n; ++j) rv[j] = static_cast<int>(v[j]);
    HostValidity hv(col);
    if (hv.any()) {
        for (size_type j = 0; j < n; ++j) if (hv.is_null(j)) rv[j] = NA_INTEGER;
    }
    return rv;
}

// UINT32 to double (every value fits exactly).
static SEXP uint32_to_r(const cudf::column_view& col) {
    const size_type n = col.size();
    std::vector<uint32_t> v = fetch_fixed<uint32_t>(col);
    NumericVector rv(n);
    for (size_type j = 0; j < n; ++j) rv[j] = static_cast<double>(v[j]);
    HostValidity hv(col);
    if (hv.any()) {
        for (size_type j = 0; j < n; ++j) if (hv.is_null(j)) rv[j] = NA_REAL;
    }
    return rv;
}

// UINT64 to integer64 bits; a value past INT64_MAX has no integer64 form, so
// the column is reported unholdable (NULL) rather than wrapped.
static SEXP uint64_to_bits(const cudf::column_view& col) {
    const size_type n = col.size();
    std::vector<uint64_t> v = fetch_fixed<uint64_t>(col);
    HostValidity hv(col);
    NumericVector rv(n);
    int64_t* dst = reinterpret_cast<int64_t*>(REAL(rv));
    const uint64_t max = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    for (size_type j = 0; j < n; ++j) {
        if (hv.any() && hv.is_null(j)) {
            dst[j] = std::numeric_limits<int64_t>::min();
        } else if (v[j] > max) {
            return R_NilValue;
        } else {
            dst[j] = static_cast<int64_t>(v[j]);
        }
    }
    rv.attr("class") = "integer64";
    return rv;
}

static void as_posixct(NumericVector& rv) {
    rv.attr("class") = CharacterVector::create("POSIXct", "POSIXt");
    rv.attr("tzone") = "UTC";
}

// TIMESTAMP_NANOSECONDS to POSIXct seconds. Whole seconds and the remainder are
// divided apart so a 19-digit epoch loses nothing before the final addition;
// `lossy` is set when a value is not a whole microsecond (a double cannot hold
// the rest at current epochs).
static SEXP timestamp_ns_to_r(const cudf::column_view& col, bool& lossy) {
    const size_type n = col.size();
    std::vector<int64_t> v = fetch_fixed<int64_t>(col);
    HostValidity hv(col);
    NumericVector rv(n);
    for (size_type j = 0; j < n; ++j) {
        if (hv.any() && hv.is_null(j)) { rv[j] = NA_REAL; continue; }
        const int64_t sec = v[j] / 1000000000;
        const int64_t rem = v[j] % 1000000000;
        rv[j] = static_cast<double>(sec) + static_cast<double>(rem) / 1e9;
        if (v[j] % 1000 != 0) lossy = true;
    }
    as_posixct(rv);
    return rv;
}

// DURATION_SECONDS..NANOSECONDS to difftime in seconds (R has no sub-second
// unit); `lossy` when a tick count is past 2^53.
static SEXP duration_to_r(const cudf::column_view& col, double ticks_per_sec, bool& lossy) {
    const size_type n = col.size();
    std::vector<int64_t> v = fetch_fixed<int64_t>(col);
    HostValidity hv(col);
    const int64_t lim = static_cast<int64_t>(1) << 53;
    NumericVector rv(n);
    for (size_type j = 0; j < n; ++j) {
        if (hv.any() && hv.is_null(j)) { rv[j] = NA_REAL; continue; }
        if (v[j] > lim || v[j] < -lim) lossy = true;
        rv[j] = static_cast<double>(v[j]) / ticks_per_sec;
    }
    rv.attr("class") = "difftime";
    rv.attr("units") = "secs";
    return rv;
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

// DECIMAL32/64/128 (rep type Rep) to double; NULL when a value is beyond the
// double range.
template <typename Rep>
static SEXP decimal_to_r(const cudf::column_view& col, bool& lossy) {
    const size_type n = col.size();
    std::vector<Rep> v = fetch_fixed<Rep>(col);
    HostValidity hv(col);
    const int scale = static_cast<int>(col.type().scale());
    NumericVector rv(n);
    for (size_type j = 0; j < n; ++j) {
        if (hv.any() && hv.is_null(j)) { rv[j] = NA_REAL; continue; }
        double d;
        if (!decimal_to_double(static_cast<__int128_t>(v[j]), scale, d, lossy)) return R_NilValue;
        rv[j] = d;
    }
    return rv;
}

// F85: a DECIMAL32/64/128 column as a FLOAT64 device column, through the same
// converter collect() uses (correctly rounded for <= 15 digits and a scale within
// 10^22; `lossy` otherwise). `overflow` is set, and the column is all null, when
// a value is beyond the double range. R raises both conditions.
std::unique_ptr<cudf::column> decimal_to_f64_column(const cudf::column_view& col,
                                                    bool& lossy, bool& overflow) {
    SEXP r = R_NilValue;
    switch (col.type().id()) {
        case type_id::DECIMAL32: r = decimal_to_r<int32_t>(col, lossy); break;
        case type_id::DECIMAL64: r = decimal_to_r<int64_t>(col, lossy); break;
        default: r = decimal_to_r<__int128_t>(col, lossy); break;
    }
    if (r == R_NilValue) {
        overflow = true;
        return cudf::make_numeric_column(data_type{type_id::FLOAT64}, col.size(),
                                         mask_state::ALL_NULL);
    }
    Rcpp::NumericVector v(r);
    return numeric_to_gpu(v);
}

// The codes (index + 1, NA where the row is null) of a dictionary column whose
// index child is stored as T.
template <typename T>
static IntegerVector dictionary_codes(const cudf::column_view& col) {
    const size_type n = col.size();
    // the indices child at the parent's offset (indices() does not apply it)
    const cudf::column_view& ic = col.child(0);
    cudf::column_view iv(ic.type(), n, ic.head(), nullptr, 0, col.offset() + ic.offset());
    IntegerVector codes(Rcpp::no_init(n));
    if (n == 0) return codes;
    int* dst = INTEGER(codes);
    download_convert<T, int>(iv.data<T>(), n, dst,
                             [](T x) {
                                 // unsigned: a garbage index under a null row must not overflow
                                 return static_cast<int>(static_cast<uint32_t>(x) + 1u);
                             });
    HostValidity hv(col);
    hv.for_each_null(n, [dst](size_type j) { dst[j] = NA_INTEGER; });
    return codes;
}

// A dictionary with string keys to a factor (levels = every key in key order,
// code = index + 1), whatever integer type the indices have. Other key types are
// unholdable (NULL). Whether there are keys to read is a property of the column,
// not of its size: a zero-row view keeps its levels. An empty dictionary built
// without children has none.
static SEXP dictionary_to_factor(const cudf::column_view& col) {
    const size_type n = col.size();
    CharacterVector levels(0);
    IntegerVector codes(n);
    if (col.num_children() == 2) {
        cudf::dictionary_column_view dv(col);
        if (dv.keys().type().id() != type_id::STRING) return R_NilValue;
        levels = gpu_to_character(dv.keys());
        switch (col.child(0).type().id()) {
            case type_id::INT8:   codes = dictionary_codes<int8_t>(col); break;
            case type_id::INT16:  codes = dictionary_codes<int16_t>(col); break;
            case type_id::INT32:  codes = dictionary_codes<int32_t>(col); break;
            case type_id::INT64: {
                // codes are R integers: a key count past INT_MAX cannot be held
                if (dv.keys().size() >= std::numeric_limits<int32_t>::max()) return R_NilValue;
                codes = dictionary_codes<int64_t>(col);
                break;
            }
            case type_id::UINT8:  codes = dictionary_codes<uint8_t>(col); break;
            case type_id::UINT16: codes = dictionary_codes<uint16_t>(col); break;
            case type_id::UINT32: {
                if (dv.keys().size() >= std::numeric_limits<int32_t>::max()) return R_NilValue;
                codes = dictionary_codes<uint32_t>(col);
                break;
            }
            case type_id::UINT64: {
                if (dv.keys().size() >= std::numeric_limits<int32_t>::max()) return R_NilValue;
                codes = dictionary_codes<uint64_t>(col);
                break;
            }
            default:
                return R_NilValue;
        }
    } else if (n > 0) {
        return R_NilValue;
    }
    codes.attr("levels") = levels;
    codes.attr("class") = "factor";
    return codes;
}

// One column to its R vector; the single converter behind gpu_collect(),
// gpu_collect_slice() and gpu_head(). R_NilValue means the column cannot be held
// in R (a LIST, a value past INT64_MAX, ...); `lossy` is set when values were
// rounded. The conditions themselves are raised on the R side (collect_frame()).
static SEXP collect_column(const cudf::column_view& col, bool& lossy) {
    switch (col.type().id()) {
        case type_id::FLOAT64:
            return gpu_to_numeric(col);
        case type_id::FLOAT32:
            return fixed_to_numeric<float>(col, 1.0);
        case type_id::INT32:
            return gpu_to_integer(col);
        case type_id::BOOL8:
            return gpu_to_logical(col);
        case type_id::INT64:
            return int64_to_bits(col);
        case type_id::TIMESTAMP_DAYS: {
            NumericVector rv = fixed_to_numeric<int32_t>(col, 1.0);
            rv.attr("class") = "Date";
            return rv;
        }
        case type_id::TIMESTAMP_MICROSECONDS: {
            NumericVector rv = fixed_to_numeric<int64_t>(col, 1e6);
            as_posixct(rv);
            return rv;
        }
        case type_id::STRING:
            return gpu_to_character(col);
        case type_id::INT8:
            return small_int_to_r<int8_t>(col);
        case type_id::INT16:
            return small_int_to_r<int16_t>(col);
        case type_id::UINT8:
            return small_int_to_r<uint8_t>(col);
        case type_id::UINT16:
            return small_int_to_r<uint16_t>(col);
        case type_id::UINT32:
            return uint32_to_r(col);
        case type_id::UINT64:
            return uint64_to_bits(col);
        case type_id::TIMESTAMP_SECONDS: {
            NumericVector rv = fixed_to_numeric<int64_t>(col, 1.0);
            as_posixct(rv);
            return rv;
        }
        case type_id::TIMESTAMP_MILLISECONDS: {
            NumericVector rv = fixed_to_numeric<int64_t>(col, 1e3);
            as_posixct(rv);
            return rv;
        }
        case type_id::TIMESTAMP_NANOSECONDS:
            return timestamp_ns_to_r(col, lossy);
        case type_id::DURATION_DAYS: {
            NumericVector rv = fixed_to_numeric<int32_t>(col, 1.0);
            rv.attr("class") = "difftime";
            rv.attr("units") = "days";
            return rv;
        }
        case type_id::DURATION_SECONDS:
            return duration_to_r(col, 1.0, lossy);
        case type_id::DURATION_MILLISECONDS:
            return duration_to_r(col, 1e3, lossy);
        case type_id::DURATION_MICROSECONDS:
            return duration_to_r(col, 1e6, lossy);
        case type_id::DURATION_NANOSECONDS:
            return duration_to_r(col, 1e9, lossy);
        case type_id::DECIMAL32:
            return decimal_to_r<int32_t>(col, lossy);
        case type_id::DECIMAL64:
            return decimal_to_r<int64_t>(col, lossy);
        case type_id::DECIMAL128:
            return decimal_to_r<__int128_t>(col, lossy);
        case type_id::DICTIONARY32:
            return dictionary_to_factor(col);
        default:
            return R_NilValue;
    }
}

static List collect_view(const cudf::table_view& view, CharacterVector col_names) {
    int nrow = view.num_rows();
    int ncol = view.num_columns();

    List result(ncol);
    std::vector<int> lossy_cols, unholdable_cols;  // 1-based
    for (int i = 0; i < ncol; ++i) {
        bool lossy = false;
        SEXP col = collect_column(view.column(i), lossy);
        if (col == R_NilValue) unholdable_cols.push_back(i + 1);
        if (lossy) lossy_cols.push_back(i + 1);
        result[i] = col;
    }

    result.names() = col_names;
    // collect_frame() turns these into the classed warning / error
    if (!lossy_cols.empty()) result.attr("cuplyr_lossy") = Rcpp::wrap(lossy_cols);
    if (!unholdable_cols.empty()) result.attr("cuplyr_unholdable") = Rcpp::wrap(unholdable_cols);
    result.attr("class") = "data.frame";
    result.attr("row.names") = IntegerVector::create(NA_INTEGER, -nrow);
    return result;
}

} // namespace cuplyr

// [[Rcpp::export]]
IntegerVector gpu_dim(SEXP xptr) {
    using namespace cuplyr;
    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    cudf::table_view view = get_table_view(ptr);

    return IntegerVector::create(view.num_rows(), view.num_columns());
}

// [[Rcpp::export]]
List gpu_head(SEXP xptr, int n, CharacterVector col_names) {
    using namespace cuplyr;

    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    cudf::table_view view = get_table_view(ptr);

    int nrow = std::min(static_cast<int>(view.num_rows()), n);
    auto parts = cudf::slice(view, {0, nrow});
    return collect_view(parts[0], col_names);
}

// Internal test hook (F97): width in bits of a STRING column's offsets child
// (64L / 32L), NA for any other type. `col_idx` is 0-based.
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
    using namespace cudf;

    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    cudf::table_view view = get_table_view(ptr);

    int ncol = view.num_columns();
    CharacterVector result(ncol);

    for (int i = 0; i < ncol; ++i) {
        switch (view.column(i).type().id()) {
            case type_id::FLOAT64: result[i] = "dbl"; break;
            case type_id::FLOAT32: result[i] = "flt"; break;
            case type_id::INT64: result[i] = "i64"; break;
            case type_id::INT32: result[i] = "int"; break;
            case type_id::INT16: result[i] = "i16"; break;
            case type_id::INT8: result[i] = "i8"; break;
            case type_id::BOOL8: result[i] = "lgl"; break;
            case type_id::STRING: result[i] = "chr"; break;
            case type_id::TIMESTAMP_DAYS: result[i] = "date"; break;
            case type_id::TIMESTAMP_SECONDS:
            case type_id::TIMESTAMP_MILLISECONDS:
            case type_id::TIMESTAMP_MICROSECONDS:
            case type_id::TIMESTAMP_NANOSECONDS:
                result[i] = "dttm"; break;
            case type_id::UINT8: result[i] = "u8"; break;
            case type_id::UINT16: result[i] = "u16"; break;
            case type_id::UINT32: result[i] = "u32"; break;
            case type_id::UINT64: result[i] = "u64"; break;
            case type_id::DURATION_DAYS:
            case type_id::DURATION_SECONDS:
            case type_id::DURATION_MILLISECONDS:
            case type_id::DURATION_MICROSECONDS:
            case type_id::DURATION_NANOSECONDS:
                result[i] = "drtn"; break;
            case type_id::DECIMAL32:
            case type_id::DECIMAL64:
            case type_id::DECIMAL128:
                result[i] = "dec"; break;
            case type_id::DICTIONARY32: result[i] = "fct"; break;
            case type_id::LIST: result[i] = "list"; break;
            case type_id::STRUCT: result[i] = "struct"; break;
            default: result[i] = "???"; break;
        }
    }

    return result;
}

// Large-strings pre-pass for tbl_gpu() (F97). The byte limit above which an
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
// value is larger in magnitude (the conversion rounds it).
// [[Rcpp::export]]
NumericVector int64_bits_to_double(NumericVector x) {
    const R_xlen_t n = x.size();
    NumericVector out(n);
    const int64_t* src = reinterpret_cast<const int64_t*>(REAL(x));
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
    out.attr("beyond_2_53") = beyond;
    return out;
}

static void note_unrepresentable(const cuplyr::TimestampUpload& up, int col,
                                 std::vector<int>& inf_cols, std::vector<double>& inf_n,
                                 std::vector<int>& oor_cols, std::vector<double>& oor_n) {
    if (up.infinite > 0) { inf_cols.push_back(col); inf_n.push_back(static_cast<double>(up.infinite)); }
    if (up.out_of_range > 0) { oor_cols.push_back(col); oor_n.push_back(static_cast<double>(up.out_of_range)); }
}

// `attr` = integer column indices carrying a double `counts` attribute.
static void set_count_attr(SEXP out, const char* attr,
                           const std::vector<int>& cols, const std::vector<double>& counts) {
    if (cols.empty()) return;
    Rcpp::Shield<SEXP> idx(Rcpp::wrap(cols));
    Rcpp::Shield<SEXP> cnt(Rcpp::wrap(counts));
    Rf_setAttrib(idx, Rf_install("n"), cnt);
    Rf_setAttrib(out, Rf_install(attr), idx);
}

// [[Rcpp::export]]
SEXP df_to_gpu(DataFrame df) {
    using namespace cuplyr;

    int ncol = df.size();
    CharacterVector df_names = df.names();
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.reserve(ncol);
    std::vector<int> fractional_dates;   // 1-based indices of floored Date columns
    std::vector<int> inf_cols, oor_cols; // 1-based timestamp columns with +-Inf / out-of-range values
    std::vector<double> inf_n, oor_n;    // ... and their counts

    for (int i = 0; i < ncol; ++i) {
        SEXP col = df[i];

        bool is_date = Rf_inherits(col, "Date");
        bool is_posixct = Rf_inherits(col, "POSIXct");

        switch (TYPEOF(col)) {
            case REALSXP:
                if (is_date) {
                    TimestampUpload up;
                    columns.push_back(date_to_gpu(col, up));
                    if (up.saw_fraction) fractional_dates.push_back(i + 1);
                    note_unrepresentable(up, i + 1, inf_cols, inf_n, oor_cols, oor_n);
                } else if (is_posixct) {
                    TimestampUpload up;
                    columns.push_back(posixct_to_gpu(col, up));
                    note_unrepresentable(up, i + 1, inf_cols, inf_n, oor_cols, oor_n);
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
    // Same for +-Inf / out-of-range timestamps: column indices plus counts.
    set_count_attr(out, "infinite_timestamps", inf_cols, inf_n);
    set_count_attr(out, "out_of_range_timestamps", oor_cols, oor_n);
    return out;
}

// [[Rcpp::export]]
List gpu_collect(SEXP xptr, CharacterVector col_names) {
    using namespace cuplyr;
    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    return collect_view(get_table_view(ptr), col_names);
}

// Internal test hook (F97): gpu_collect() of the rows [begin, end) of a
// zero-copy cudf::slice() view (0-based, end exclusive).
// [[Rcpp::export]]
List gpu_collect_slice(SEXP xptr, CharacterVector col_names, int begin, int end) {
    using namespace cuplyr;
    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    cudf::table_view view = get_table_view(ptr);
    if (begin < 0 || end < begin || end > view.num_rows()) Rcpp::stop("slice bounds out of range");
    auto parts = cudf::slice(view, {begin, end});
    return collect_view(parts[0], col_names);
}

// The factor of 1-based `codes` over `levels` (a character vector), built in one
// pass: a code outside 1..length(levels), or NA, becomes NA. The R-level
// factor_from_codes() (R/collect.R) is the contract; this is its single pass
// instead of five full-length vector passes.
// [[Rcpp::export]]
SEXP factor_from_codes_cpp(IntegerVector codes, SEXP levels, bool ordered) {
    const R_xlen_t n = codes.size();
    const R_xlen_t nlev = Rf_xlength(levels);
    Rcpp::Shield<SEXP> out(Rf_allocVector(INTSXP, n));
    const int* src = INTEGER(codes);
    int* dst = INTEGER(out);
    for (R_xlen_t i = 0; i < n; ++i) {
        const int c = src[i];
        dst[i] = (c >= 1 && static_cast<R_xlen_t>(c) <= nlev) ? c : NA_INTEGER;
    }
    Rf_setAttrib(out, R_LevelsSymbol, levels);
    Rcpp::Shield<SEXP> cls(ordered ? Rcpp::CharacterVector::create("ordered", "factor")
                                   : Rcpp::CharacterVector::create("factor"));
    Rf_setAttrib(out, R_ClassSymbol, cls);
    return out;
}
