// Reading the bytes of parquet pages on the host without trusting one of them: page headers, and
// what tells a gzip page of several members or a zstd page of several frames from an ordinary one.
// Plain C++ without libcudf or R, so that it can run under a sanitizer on its own.
#ifndef CUPLYR_PARQUET_PAGES_HPP
#define CUPLYR_PARQUET_PAGES_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace cuplyr {

// Bytes that aren't what the format says.
struct PageError {
    const char* why;
};
// The bytes end before the header does: with more of them it may be good.
struct PageHeaderShort {};

// ---------------------------------------------------------------- page headers (thrift compact)

struct Page {
    size_t in = 0;       // file offset of the page's bytes, after its header
    size_t comp = 0;     // their number
    size_t unc = 0;      // uncompressed
    size_t raw = 0;      // leading bytes that are never compressed (the levels of a v2 page)
    bool packed = true;  // false: a v2 page stored uncompressed
    int64_t values = 0;  // 0 for a dictionary page
    size_t out = 0;      // where the new header goes in the chunk made on the host
    std::vector<uint8_t> head;  // the header of the same page, uncompressed
};

struct Thrift {
    const uint8_t* p;
    size_t n, pos = 0;
    uint8_t u8() {
        if (pos >= n) throw PageHeaderShort{};
        return p[pos++];
    }
    uint64_t varint() {
        uint64_t v = 0;
        for (int shift = 0; shift < 64; shift += 7) {
            const uint8_t c = u8();
            v |= uint64_t(c & 0x7F) << shift;
            if (!(c & 0x80)) return v;
        }
        throw PageError{"a damaged page header"};
    }
    int64_t zigzag() {
        const uint64_t v = varint();
        return int64_t(v >> 1) ^ -int64_t(v & 1);
    }
    // A count or size: 0 or more, 31 bits.
    int64_t whole() {
        const int64_t v = zigzag();
        if (v < 0 || v > std::numeric_limits<int32_t>::max()) throw PageError{"a page header with an impossible size"};
        return v;
    }
    void skip(int type, int depth) {
        size_t bytes = 0;
        switch (type) {
        case 1: case 2: return;
        case 3: bytes = 1; break;
        case 4: case 5: case 6: varint(); return;
        case 7: bytes = 8; break;
        case 8: {
            const uint64_t len = varint();
            if (len > uint64_t(std::numeric_limits<int32_t>::max())) throw PageError{"a damaged page header"};
            bytes = size_t(len);
            break;
        }
        case 12:
            if (depth > 8) throw PageError{"a damaged page header"};
            fields(depth + 1, [](int64_t, int) { return false; });
            return;
        default: throw PageError{"an unknown field in a page header"};
        }
        if (bytes > n - pos) throw PageHeaderShort{};
        pos += bytes;
    }
    // Calls on(id, type) for each field of a struct; it returns whether it took the value.
    template <class F>
    void fields(int depth, F&& on) {
        int64_t last = 0;
        for (;;) {
            const uint8_t b = u8();
            if (b == 0) return;
            last = (b >> 4) ? last + (b >> 4) : zigzag();
            if (last < 0 || last > std::numeric_limits<int16_t>::max()) throw PageError{"a damaged page header"};
            if (!on(last, b & 15)) skip(b & 15, depth);
        }
    }
};

inline void put_varint(std::vector<uint8_t>& o, uint64_t v) {
    while (v > 0x7F) {
        o.push_back(uint8_t(v) | 0x80);
        v >>= 7;
    }
    o.push_back(uint8_t(v));
}

// Parses the header at `p` and builds the one of the uncompressed page: the same page type and
// sub-struct (values, encodings, statistics), both sizes the uncompressed one, no checksum.
// Returns the header's length.
inline size_t parse_page_header(const uint8_t* p, size_t n, Page& pg) {
    Thrift t{p, n};
    int64_t type = -1, unc = -1, comp = -1, def = 0, rep = 0, values = -1;
    int64_t sub = 0;  // the field of the page's own struct: 5 a data page, 7 a dictionary, 8 a v2 data page
    size_t sub_at = 0, sub_end = 0;
    t.fields(0, [&](int64_t id, int wire) {
        if (id >= 1 && id <= 3 && wire == 5) {
            (id == 1 ? type : id == 2 ? unc : comp) = t.whole();
            return true;
        }
        if (id >= 5 && id <= 8 && wire == 12) {
            if (sub != 0) throw PageError{"a page header of two kinds"};
            sub = id;
            sub_at = t.pos;
            t.fields(1, [&](int64_t f, int w) {
                if (f == 1 && w == 5) { values = t.whole(); return true; }
                if (id != 8) return false;
                if (f == 5 && w == 5) { def = t.whole(); return true; }
                if (f == 6 && w == 5) { rep = t.whole(); return true; }
                if (f == 7) { pg.packed = w == 1; return true; }
                return false;
            });
            sub_end = t.pos;
            return true;
        }
        return false;
    });
    // (libcudf goes by the type, and calls one that doesn't fit an error: it must not be hidden from it)
    if (type != (sub == 5 ? 0 : sub == 7 ? 2 : sub == 8 ? 3 : -2) || unc < 0 || comp < 0 || values < 0 ||
        def + rep > unc || def + rep > comp) {
        throw PageError{"a page header that doesn't fit its page"};
    }
    pg.comp = size_t(comp);
    pg.unc = size_t(unc);
    pg.raw = size_t(def + rep);
    pg.values = sub == 7 ? 0 : values;
    auto& h = pg.head;
    h.clear();
    const auto i32 = [&h](int64_t v) {
        h.push_back(0x15);  // (the next field, an i32)
        put_varint(h, uint64_t(v) << 1);
    };
    i32(type);
    i32(unc);
    i32(unc);
    h.push_back(uint8_t((sub - 3) << 4 | 12));
    h.insert(h.end(), p + sub_at, p + sub_end);
    h.push_back(0);
    return t.pos;
}

// ---------------------------------------------------------------- pages of several gzip members

inline uint32_t load32(const uint8_t* p) {
    return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}

constexpr size_t kGzipLeast = 18;   // a member's header and trailer
constexpr size_t kGzipFront = 512;  // how far a second member is looked for

// Gzip data ends with the size of its last member. When that isn't the size of all of it, there are
// several (or it is damaged). It is right when only the last member holds anything, so gzip_second()
// looks for an empty first member: the header of another one soon after the start.
inline bool gzip_last_is(const uint8_t* tail, size_t want) { return load32(tail) == uint32_t(want); }
inline bool gzip_second(const uint8_t* front, size_t n) {
    for (size_t k = kGzipLeast; k + 4 <= n; ++k) {
        if (front[k] == 0x1f && front[k + 1] == 0x8b && front[k + 2] == 8 && front[k + 3] < 32) return true;
    }
    return false;
}

// The CRC-32 of a gzip trailer.
inline uint32_t gzip_crc(const uint8_t* p, size_t n) {
    static constexpr auto table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            t[i] = c;
        }
        return t;
    }();
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) c = table[(c ^ p[i]) & 0xFF] ^ (c >> 8);
    return ~c;
}

// Decompresses gzip members, one after the other, until `out` (`want` bytes) is full; what comes after
// is ignored, as gzip does. inflate(in, n, out, room) decompresses the one member at the start of `in`
// and returns its size, but not where it ends. It ends with its trailer, whose CRC-32 and size are
// known by then, and the next member's magic number follows. The member is then decompressed again
// from its own bytes: that shows the end is right, and bounds the time by the size of the page
// whatever its bytes are.
template <class Inflate>
void gunzip_members(const uint8_t* in, size_t n, uint8_t* out, size_t want, Inflate&& inflate) {
    while (want > 0) {
        const size_t got = inflate(in, n, out, want);
        if (got > want) throw PageError{"a gzip member larger than its page"};
        if (got == want) return;
        uint8_t end[11];
        const uint32_t crc = gzip_crc(out, got), size = uint32_t(got);
        for (int k = 0; k < 4; ++k) {
            end[k] = uint8_t(crc >> (8 * k));
            end[4 + k] = uint8_t(size >> (8 * k));
        }
        end[8] = 0x1f, end[9] = 0x8b, end[10] = 8;
        const void* hit = n > kGzipLeast ? memmem(in + 10, n - 10, end, sizeof(end)) : nullptr;
        if (hit == nullptr) throw PageError{"its gzip members hold less than its header says"};
        const size_t len = size_t(static_cast<const uint8_t*>(hit) - in) + 8;
        if (inflate(in, len, out, want) != got) throw PageError{"a damaged gzip member"};
        in += len, n -= len;
        out += got, want -= got;
    }
}

// ---------------------------------------------------------------- pages of several zstd frames

// Does zstd data hold more than its first frame, or is that frame of another size than `want`? It lies
// at [at, at + n), whose bytes get(offset, count) returns (nullptr: not there). The first frame's header
// usually has its uncompressed size; without it the frame's
// blocks are followed to its end. Data that is no zstd frame is libcudf's to refuse.
template <class Get>
bool zstd_several(size_t at, size_t n, size_t want, Get&& get) {
    if (n < 5) return false;
    const uint8_t* p = get(at, 5);
    if (!p) return false;
    const uint32_t magic = load32(p);
    if ((magic & 0xFFFFFFF0u) == 0x184D2A50u) return true;  // a skippable frame comes first
    if (magic != 0xFD2FB528u) return false;
    const uint8_t flags = p[4];
    const bool single = flags & 0x20, checksum = flags & 4;
    const size_t dict[] = {0, 1, 2, 4};
    const size_t size_at = 5 + (single ? 0 : 1) + dict[flags & 3];
    const size_t size_len = (flags >> 6) == 0 ? (single ? 1 : 0) : size_t(1) << (flags >> 6);
    size_t pos = size_at + size_len;
    if (pos > n) return false;
    if (size_len > 0) {
        p = get(at + size_at, size_len);
        if (!p) return false;
        uint64_t size = 0;
        for (size_t k = 0; k < size_len; ++k) size |= uint64_t(p[k]) << (8 * k);
        return size + (size_len == 2 ? 256 : 0) != want;
    }
    for (bool last = false; !last;) {
        if (n - pos < 3 || !(p = get(at + pos, 3))) return false;
        const uint32_t b = uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16;
        last = b & 1;
        const size_t bytes = ((b >> 1) & 3) == 1 ? 1 : b >> 3;  // (1: one byte, repeated)
        pos += 3;
        if (bytes > n - pos) return false;
        pos += bytes;
    }
    return pos + (checksum ? 4 : 0) != n;
}

}  // namespace cuplyr

#endif  // CUPLYR_PARQUET_PAGES_HPP
