// Rewriting the text pages of a parquet file on the host (used by parquet_host_pages.cpp).
//
// libcudf finds the strings of a dictionary page one after the other, on one GPU thread, and so it does with
// those of a PLAIN page, where each string has its length in front, and with the dictionary indices of a data
// page. Arrow leaves a 1 MB dictionary in every row group of a column whose values are mostly different, DuckDB
// writes one page of 122,880 strings per row group, and arrow before version 22 pages of a million indices.
// DELTA_LENGTH_BYTE_ARRAY keeps the lengths apart from the characters. So the pages of such a column are
// rewritten to it, without a dictionary, and a large page becomes several, because the characters of a page are
// copied by one GPU thread too.
//
// Nothing in a page is believed: every length, level, index and run is checked against the bytes left, and a
// page that doesn't fit throws PageError. A page of a few bytes can stand for millions of rows, so rows are read
// in blocks of a fixed size, and what is kept of a page is in proportion to its bytes. Plain C++ without libcudf
// or R, so that it can run under a sanitizer on its own.
#ifndef CUPLYR_PARQUET_TEXT_PAGES_HPP
#define CUPLYR_PARQUET_TEXT_PAGES_HPP

#include "parquet_pages.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace cuplyr {
namespace text {

constexpr size_t kSlack = 16;  // readable bytes past the end of every input buffer
constexpr int64_t kMaxRows = int64_t(1) << 24;  // of a column chunk to rewrite
constexpr size_t kPartRows = 16384, kPartBytes = size_t(512) << 10;  // a new page, about
constexpr size_t kBlockRows = kPartRows + kPartRows / 2;             // rows read at a time, at most

constexpr int kPlain = 0, kDictOld = 2, kRle = 3, kDeltaLength = 6, kDict = 8;  // encodings

// The strings of a dictionary page.
struct Dict {
    std::vector<uint32_t> off;   // n + 1 offsets
    std::vector<uint8_t> chars;  // with kSlack at the end
    uint32_t n = 0, longest = 0;

    Dict() = default;
    Dict(const uint8_t* p, size_t size, int64_t count) {
        const uint8_t* const end = p + size;
        if (count < 0 || uint64_t(count) > size / 4 || size > std::numeric_limits<int32_t>::max()) {
            throw PageError{"a dictionary page with too few bytes"};
        }
        n = uint32_t(count);
        off.resize(size_t(n) + 1);
        chars.resize(size - size_t(n) * 4 + kSlack);
        uint32_t o = 0;
        for (uint32_t i = 0; i < n; ++i) {
            if (end - p < 4) throw PageError{"a dictionary page ends early"};
            const uint32_t len = load32(p);
            p += 4;
            // (with it the lengths add up to no more than `chars` holds)
            if (len > size_t(end - p) || len > chars.size() - kSlack - o) throw PageError{"a string runs past its page"};
            std::memcpy(chars.data() + o, p, len);
            off[i] = o;
            o += len, p += len;
            longest = std::max(longest, len);
        }
        off[n] = o;
    }
};

// Goes over the values of the RLE / bit-packed hybrid in [p, end), `width` bits each.
class Hybrid {
public:
    Hybrid() = default;
    Hybrid(const uint8_t* p, const uint8_t* end, int width) : p_(p), end_(end), width_(width) {
        if (width < 0 || width > 32) throw PageError{"a bit width past 32"};
    }
    // The next `n` values. (Reads up to 8 bytes past the end.)
    template <class T>
    void read(T* out, size_t n) {
        while (n > 0) {
            if (left_ == 0) next();
            const size_t k = size_t(std::min<uint64_t>(n, left_));
            if (bits_) {
                const uint64_t mask = (uint64_t(1) << width_) - 1;
                for (size_t i = 0; i < k; ++i, at_ += uint64_t(width_)) {
                    uint64_t v;
                    std::memcpy(&v, bits_ + (at_ >> 3), sizeof(v));
                    out[i] = T((v >> (at_ & 7)) & mask);
                }
            } else {
                if (value_ > std::numeric_limits<T>::max()) throw PageError{"a value past its range"};
                std::fill(out, out + k, T(value_));
            }
            out += k, n -= k, left_ -= k;
        }
    }

private:
    const uint8_t *p_ = nullptr, *end_ = nullptr;
    int width_ = 0;
    uint64_t left_ = 0;              // values left in the run
    const uint8_t* bits_ = nullptr;  // a bit-packed run; else a repeated value
    uint64_t at_ = 0;                // the bit it is at
    uint32_t value_ = 0;

    void next() {
        if (width_ == 0) {
            left_ = std::numeric_limits<uint64_t>::max();
            return;
        }
        uint32_t h = 0;
        for (int shift = 0;; shift += 7) {
            if (p_ >= end_ || shift > 28) throw PageError{"a run ends early"};
            h |= uint32_t(*p_ & 0x7F) << shift;
            if (!(*p_++ & 0x80)) break;
        }
        const uint64_t room = uint64_t(end_ - p_);
        if (h & 1) {
            // (a writer may leave out the padding of the last run)
            const uint64_t bytes = std::min(uint64_t(h >> 1) * uint64_t(width_), room);
            left_ = std::min(uint64_t(h >> 1) * 8, bytes * 8 / uint64_t(width_));
            bits_ = p_, at_ = 0;
            p_ += bytes;
        } else {
            const size_t bytes = size_t(width_ + 7) / 8;
            if (room < bytes) throw PageError{"a run ends early"};
            left_ = h >> 1, bits_ = nullptr, value_ = 0;
            for (size_t k = 0; k < bytes; ++k) value_ |= uint32_t(p_[k]) << (8 * k);
            p_ += bytes;
        }
        if (left_ == 0) throw PageError{"a run without values"};
    }
};

// A data page, decompressed.
struct Data {
    const uint8_t *levels = nullptr, *levels_end = nullptr;  // null for a column that can't hold nulls
    const uint8_t *p = nullptr, *end = nullptr;              // its values
    int64_t rows = 0;
    int64_t nulls = -1;                                      // as its header says; -1: it doesn't
    const Dict* dict = nullptr;                              // null: PLAIN
};

inline Hybrid indices(const Data& d) {
    if (d.p >= d.end) throw PageError{"a page without a bit width"};
    return Hybrid(d.p + 1, d.end, *d.p);
}

// The rows read at a time.
struct Block {
    uint8_t valid[kBlockRows];
    uint32_t len[kBlockRows], idx[kBlockRows];

    void read_indices(Hybrid& h, size_t n, const Dict& dict) {
        h.read(idx, n);
        uint32_t top = 0;
        for (size_t i = 0; i < n; ++i) top = std::max(top, idx[i]);
        if (n > 0 && top >= dict.n) throw PageError{"an index past the dictionary"};
    }
};

// ---------------------------------------------------------------- what is written

// The lengths as DELTA_BINARY_PACKED: blocks of 128 differences in 4 parts, each part 0, 1, 2 or 4 bytes wide.
inline void put_lengths(std::vector<uint8_t>& o, const uint32_t* v, size_t n) {
    put_varint(o, 128);
    put_varint(o, 4);
    put_varint(o, n);
    put_varint(o, n ? uint64_t(v[0]) << 1 : 0);
    for (size_t at = 1; at < n; at += 128) {
        const size_t m = std::min<size_t>(128, n - at);
        int32_t d[128];
        int32_t low = std::numeric_limits<int32_t>::max();
        for (size_t i = 0; i < m; ++i) d[i] = int32_t(v[at + i] - v[at + i - 1]);
        for (size_t i = 0; i < m; ++i) low = std::min(low, d[i]);
        put_varint(o, (uint64_t(int64_t(low)) << 1) ^ uint64_t(int64_t(low) >> 63));
        uint32_t u[128] = {0};
        for (size_t i = 0; i < m; ++i) u[i] = uint32_t(d[i]) - uint32_t(low);
        uint8_t w[4];
        size_t bytes = 0;
        for (int k = 0; k < 4; ++k) {
            uint32_t any = 0;
            for (int i = 0; i < 32; ++i) any |= u[32 * k + i];
            w[k] = any == 0 ? 0 : any < 256 ? 8 : any < 65536 ? 16 : 32;
            bytes += size_t(w[k]) * 4;
        }
        const size_t base = o.size();
        o.resize(base + 4 + bytes);
        uint8_t* q = o.data() + base;
        std::memcpy(q, w, 4);
        q += 4;
        for (int k = 0; k < 4; ++k) {
            const uint32_t* s = u + 32 * k;
            if (w[k] == 8) {
                for (int i = 0; i < 32; ++i) q[i] = uint8_t(s[i]);
            } else if (w[k] == 16) {
                for (int i = 0; i < 32; ++i) {
                    const uint16_t x = uint16_t(s[i]);
                    std::memcpy(q + 2 * i, &x, 2);
                }
            } else if (w[k] == 32) {
                std::memcpy(q, s, 128);
            }
            q += size_t(w[k]) * 4;
        }
    }
}

// Definition levels (0 or 1, a byte each) as RLE / bit-packed hybrid.
inline void put_levels(std::vector<uint8_t>& o, const uint8_t* v, size_t n, size_t valid) {
    if (valid == 0 || valid == n) {
        put_varint(o, uint64_t(n) << 1);
        o.push_back(valid ? 1 : 0);
        return;
    }
    put_varint(o, (uint64_t(n + 7) / 8) << 1 | 1);
    const size_t at = o.size();
    o.resize(at + (n + 7) / 8);
    for (size_t i = 0; i < n; ++i) o[at + i / 8] |= uint8_t(v[i] << (i % 8));
}

// The new pages of one page: `front` holds the header, levels and lengths of each, one after the other.
// Its characters follow each, and `parts` says how many strings they are and where its front ends.
struct Made {
    struct Part { size_t front, strings; };
    std::vector<uint8_t> front, body;
    std::vector<Part> parts;
    size_t bytes = 0;  // of all, with the characters
};

inline void put_part(Made& g, bool optional, const uint8_t* valid, const uint32_t* len, size_t rows, size_t n, size_t chars) {
    g.body.clear();
    if (optional) {
        g.body.resize(4);
        put_levels(g.body, valid, rows, n);
        const uint32_t size = uint32_t(g.body.size() - 4);
        for (int k = 0; k < 4; ++k) g.body[size_t(k)] = uint8_t(size >> (8 * k));
    }
    // (a page of nulls has no lengths to decode: an empty PLAIN page)
    if (n > 0) put_lengths(g.body, len, n);
    const size_t size = g.body.size() + chars;
    if (size > size_t(std::numeric_limits<int32_t>::max())) throw PageError{"a page past 2 GB"};
    auto& h = g.front;
    const auto i32 = [&h](uint64_t v) {
        h.push_back(0x15);
        put_varint(h, v << 1);
    };
    i32(0);  // a v1 data page
    i32(size);
    i32(size);
    h.push_back(0x2C);
    i32(rows);
    i32(n > 0 ? kDeltaLength : kPlain);
    i32(kRle);  // both kinds of levels
    i32(kRle);
    h.push_back(0);
    h.push_back(0);
    h.insert(h.end(), g.body.begin(), g.body.end());
    g.parts.push_back({h.size(), n});
    g.bytes += chars;
}

// How many pieces of about `part` something of size `n` is cut into, none larger than half as much again.
inline size_t pieces(size_t n, size_t part) { return std::max<size_t>(1, (n + part / 2) / part); }

// Reads a page and makes the fronts of its new ones.
inline void read_page(const Data& d, Block& b, Made& g) {
    g.front.clear();
    g.parts.clear();
    g.bytes = 0;
    if (d.rows < 0 || d.rows > kMaxRows) throw PageError{"a page of too many rows"};
    // (libcudf looks at it in a page of nulls too, which need not have one)
    if (d.dict && d.p < d.end && *d.p > 32) throw PageError{"a bit width past 32"};
    const bool optional = d.levels != nullptr;
    Hybrid levels, idx;
    if (optional) levels = Hybrid(d.levels, d.levels_end, 1);
    const uint8_t* p = d.p;
    const size_t rows = size_t(d.rows), blocks = pieces(rows, kPartRows);
    int64_t nulls = 0;
    bool any = false;
    for (size_t k = 0; k < blocks && rows > 0; ++k) {
        const size_t m = rows * (k + 1) / blocks - rows * k / blocks;
        size_t n = m, chars = 0;
        if (optional) {
            levels.read(b.valid, m);
            n = 0;
            uint8_t top = 0;
            for (size_t i = 0; i < m; ++i) n += b.valid[i], top = std::max(top, b.valid[i]);
            if (top > 1) throw PageError{"a definition level past 1"};
            nulls += int64_t(m - n);
        }
        if (d.dict) {
            if (n > 0 && !any) idx = indices(d), any = true;
            if (n > 0) b.read_indices(idx, n, *d.dict);
            for (size_t i = 0; i < n; ++i) {
                b.len[i] = d.dict->off[b.idx[i] + 1] - d.dict->off[b.idx[i]];
                chars += b.len[i];
            }
        } else {
            for (size_t i = 0; i < n; ++i) {
                if (d.end - p < 4) throw PageError{"a text page ends early"};
                const uint32_t len = load32(p);
                p += 4;
                if (len > size_t(d.end - p)) throw PageError{"a string runs past its page"};
                b.len[i] = len;
                chars += len, p += len;
            }
        }
        const size_t parts = pieces(chars, kPartBytes);
        if (parts == 1) {
            put_part(g, optional, b.valid, b.len, m, n, chars);
            continue;
        }
        const size_t enough = chars / parts;
        for (size_t r = 0, i = 0; r < m;) {
            const size_t r0 = r, i0 = i;
            size_t c = 0;
            for (; r < m && c < enough; ++r) {
                if (!optional || b.valid[r]) c += b.len[i++];
            }
            put_part(g, optional, b.valid + r0, b.len + i0, r - r0, i - i0, c);
        }
    }
    if (d.nulls >= 0 && d.nulls != nulls) throw PageError{"a page with another number of nulls than its header says"};
    if (!d.dict && p != d.end) throw PageError{"a text page with bytes left over"};
    g.bytes += g.front.size();
}

// The new pages of a page that read_page() has taken, in order: bytes(p, n) for a header with its levels and
// lengths, string(p, n) for a string, after which kSlack bytes are readable.
template <class B, class S>
void write_page(const Data& d, const Made& g, Block& b, B&& bytes, S&& string) {
    size_t front = 0;
    const uint8_t* p = d.p;
    Hybrid idx;
    bool any = false;
    for (const Made::Part& part : g.parts) {
        bytes(g.front.data() + front, part.front - front);
        front = part.front;
        if (part.strings == 0) continue;
        if (d.dict) {
            if (!any) idx = indices(d), any = true;
            b.read_indices(idx, part.strings, *d.dict);  // (a part is no larger than a block)
            for (size_t i = 0; i < part.strings; ++i) {
                const uint32_t o = d.dict->off[b.idx[i]];
                string(d.dict->chars.data() + o, d.dict->off[b.idx[i] + 1] - o);
            }
        } else {
            for (size_t i = 0; i < part.strings; ++i) {
                const uint32_t len = load32(p);
                string(p + 4, len);
                p += 4 + size_t(len);
            }
        }
    }
}

// The most bytes the new pages of a page take that has `rows` rows and `data` bytes of characters and lengths, a
// length counted as 4. (128 lengths take at most 9 bytes beside the 4 each; a new page has a header, its levels, the
// start of its lengths, and up to 31 lengths that aren't there. A block of rows becomes one page, or one more than its
// characters fill.)
inline size_t most_bytes(size_t rows, size_t data) {
    const size_t parts = 2 * pieces(rows, kPartRows) + data / kPartBytes + 1;
    return data + rows / 8 + rows * 9 / 128 + parts * (40 + 16 + 16 + 137);
}

// The bytes of characters of a page of dictionary indices.
inline size_t count_chars(const Data& d, Block& b) {
    Hybrid levels, idx;
    if (d.levels) levels = Hybrid(d.levels, d.levels_end, 1);
    bool any = false;
    size_t chars = 0;
    for (int64_t left = d.rows; left > 0;) {
        const size_t m = size_t(std::min<int64_t>(left, int64_t(kBlockRows)));
        size_t n = m;
        if (d.levels) {
            levels.read(b.valid, m);
            n = 0;
            for (size_t i = 0; i < m; ++i) n += b.valid[i] != 0;
        }
        if (n > 0 && !any) idx = indices(d), any = true;
        if (n > 0) b.read_indices(idx, n, *d.dict);
        for (size_t i = 0; i < n; ++i) chars += d.dict->off[b.idx[i] + 1] - d.dict->off[b.idx[i]];
        left -= int64_t(m);
    }
    return chars;
}

}  // namespace text
}  // namespace cuplyr

#endif  // CUPLYR_PARQUET_TEXT_PAGES_HPP
