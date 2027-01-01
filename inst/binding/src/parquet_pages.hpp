// Reading the bytes of parquet pages on the host without trusting one of them: page headers, and
// what tells a gzip page of several members or a zstd page of several frames from an ordinary one.
// Plain C++ without libcudf or R, so that it can run under a sanitizer on its own.
#ifndef CUPLYR_PARQUET_PAGES_HPP
#define CUPLYR_PARQUET_PAGES_HPP

#include <algorithm>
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
    int kind = 0;        // 5 a data page, 7 a dictionary, 8 a v2 data page
    // As the header says it, whatever that is; -1: it doesn't. (For the text pages that are rewritten.)
    int64_t enc = -1, def_enc = -1, rep_enc = -1, nulls = -1, rows = -1, strings = -1;
    size_t def = 0;      // the bytes of a v2 page's definition levels, the last of `raw`
    size_t split_at = 0; // where `head` has the one byte that says BYTE_STREAM_SPLIT; 0: it has none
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

inline uint32_t load32(const uint8_t* p) {
    return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}

inline void put_varint(std::vector<uint8_t>& o, uint64_t v) {
    while (v > 0x7F) {
        o.push_back(uint8_t(v) | 0x80);
        v >>= 7;
    }
    o.push_back(uint8_t(v));
}

constexpr int kSplit = 9;              // the encoding BYTE_STREAM_SPLIT
constexpr uint8_t kSplitByte = 0x12;  // the same in a page header; PLAIN is 0
constexpr size_t kLongestHeader = size_t(1) << 24;  // (statistics can be long)

// Parses the header at `p` and builds the one of the uncompressed page: the same page type and
// sub-struct (values, encodings, statistics), both sizes the uncompressed one, no checksum.
// Returns the header's length.
//
// What libcudf refuses in a header (parse_page_header_fn and parse_valid_page_header() in its page_hdr.cu) is
// refused here, because it never sees this one: a field it knows with another type than the format says. It skips
// the fields it doesn't know. (A data page without bytes, which it refuses too, is pages_of()'s to see.) A negative
// number of rows or nulls it takes, and reads what lies in memory then: that file is its alone.
inline size_t parse_page_header(const uint8_t* p, size_t n, Page& pg) {
    Thrift t{p, n};
    int64_t type = -1, unc = -1, comp = -1, def = 0, rep = 0, values = -1;
    pg.packed = true;
    pg.enc = pg.def_enc = pg.rep_enc = pg.nulls = pg.rows = -1;
    int64_t sub = 0;  // the field of the page's own struct: 5 a data page, 7 a dictionary, 8 a v2 data page
    size_t sub_at = 0, sub_end = 0, enc_at = 0;  // (the last: of the encoding, when it is one byte)
    const auto is = [](bool ok) {
        if (!ok) throw PageError{"a field of the wrong type in a page header"};
    };
    t.fields(0, [&](int64_t id, int wire) {
        if (id >= 1 && id <= 3) {
            is(wire == 5);
            (id == 1 ? type : id == 2 ? unc : comp) = t.whole();
            return true;
        }
        if (id != 5 && id != 7 && id != 8) return false;
        is(wire == 12);
        if (sub != 0) throw PageError{"a page header of two kinds"};
        sub = id;
        sub_at = t.pos;
        t.fields(1, [&](int64_t f, int w) {
            if (f < 1 || f > (id == 5 ? 4 : id == 7 ? 2 : 7)) return false;
            if (f == 7) {
                is(w == 1 || w == 2);
                pg.packed = w == 1;
                return true;
            }
            is(w == 5);
            const size_t at = t.pos;
            if (f == 1) values = t.whole();
            else if (id != 8) (f == 2 ? pg.enc : f == 3 ? pg.def_enc : pg.rep_enc) = t.zigzag();
            else if (f == 4) pg.enc = t.zigzag();
            else (f == 2 ? pg.nulls : f == 3 ? pg.rows : f == 5 ? def : rep) = t.whole();
            if (f == (id == 8 ? 4 : 2)) enc_at = t.pos == at + 1 ? at : 0;
            return true;
        });
        sub_end = t.pos;
        return true;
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
    pg.strings = sub == 7 ? values : -1;
    pg.kind = int(sub);
    pg.def = size_t(def);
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
    pg.split_at = sub != 7 && enc_at > 0 && p[enc_at] == kSplitByte ? h.size() + (enc_at - sub_at) : 0;
    h.insert(h.end(), p + sub_at, p + sub_end);
    h.push_back(0);
    return t.pos;
}

// ---------------------------------------------------------------- pages without a value

// Do the `n` bytes at `p`, the definition levels of a flat column (0 or 1, RLE / bit-packed hybrid), say of each of
// `rows` rows that it is missing, and is there nothing after them? False for anything that isn't quite right.
inline bool all_missing(const uint8_t* p, size_t n, uint64_t rows) {
    const uint8_t* const end = p + n;
    if (rows == 0) return false;
    while (rows > 0) {
        uint64_t run = 0;
        for (int shift = 0;; shift += 7) {
            if (p == end || shift > 28) return false;
            run |= uint64_t(*p & 0x7F) << shift;
            if (!(*p++ & 0x80)) break;
        }
        const bool bits = run & 1;
        run >>= 1;
        const size_t room = size_t(end - p);
        // (bit-packed: bytes of eight levels; the padding after the last row may be left out)
        const size_t bytes = bits ? size_t(std::min<uint64_t>(run, room)) : 1;
        const uint64_t levels = bits ? uint64_t(bytes) * 8 : run;
        if (levels == 0 || bytes > room || levels > (bits ? (rows + 7) / 8 * 8 : rows)) return false;
        if (std::any_of(p, p + bytes, [](uint8_t b) { return b != 0; })) return false;
        p += bytes;
        rows -= std::min(rows, levels);
    }
    return p == end;
}

// May a data page of a flat column that can hold nulls be one of BYTE_STREAM_SPLIT without a value? By its header:
// there is room for the levels only.
inline bool seems_empty(const Page& pg) {
    if (pg.split_at == 0 || pg.values == 0) return false;
    if (pg.kind == 8) return pg.unc == pg.raw;
    // (bit-packed levels, with their length and the headers of their runs)
    const size_t rows = size_t(pg.values);
    return pg.unc <= 4 + rows / 8 + rows / 256 + 16;
}

// Is it one? `p` is the page, `pg.unc` bytes, decompressed.
inline bool is_empty(const Page& pg, const uint8_t* p) {
    if (!seems_empty(pg)) return false;
    const uint64_t rows = uint64_t(pg.values);
    if (pg.kind == 8) return pg.raw == pg.def && pg.rows == pg.values && pg.nulls == pg.values && all_missing(p, pg.def, rows);
    return pg.def_enc == 3 && pg.unc >= 4 && load32(p) == pg.unc - 4 && all_missing(p + 4, pg.unc - 4, rows);
}

// ---------------------------------------------------------------- pages of several gzip members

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

// The CRC-32 of a gzip trailer, eight bytes at a time.
inline uint32_t gzip_crc(const uint8_t* p, size_t n) {
    static constexpr auto table = [] {
        std::array<std::array<uint32_t, 256>, 8> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            t[0][i] = c;
        }
        for (uint32_t i = 0; i < 256; ++i) {
            for (size_t k = 1; k < 8; ++k) t[k][i] = t[0][t[k - 1][i] & 0xFF] ^ (t[k - 1][i] >> 8);
        }
        return t;
    }();
    uint32_t c = 0xFFFFFFFFu;
    for (; n >= 8; p += 8, n -= 8) {
        const uint32_t a = c ^ load32(p), b = load32(p + 4);
        c = table[7][a & 0xFF] ^ table[6][(a >> 8) & 0xFF] ^ table[5][(a >> 16) & 0xFF] ^ table[4][a >> 24] ^
            table[3][b & 0xFF] ^ table[2][(b >> 8) & 0xFF] ^ table[1][(b >> 16) & 0xFF] ^ table[0][b >> 24];
    }
    for (; n > 0; ++p, --n) c = table[0][(c ^ *p) & 0xFF] ^ (c >> 8);
    return ~c;
}

// Decompresses gzip members, one after the other, until `out` (`want` bytes) is full; what comes after
// is ignored, as gzip does. inflate(in, n, out, room) decompresses the one member at the start of `in`
// and returns its size, but not where it ends, and checks no CRC. A member ends with its trailer, whose
// CRC-32 and size are known by then, and the next member's magic number follows. The member is then
// decompressed again from its own bytes: that shows the end is right, and bounds the time by the size of
// the page whatever its bytes are. The last member's trailer has to be there too. A page of one member
// alone isn't checked, as libcudf doesn't check it either.
template <class Inflate>
void gunzip_members(const uint8_t* in, size_t n, uint8_t* out, size_t want, Inflate&& inflate) {
    const bool one = n >= kGzipLeast && gzip_last_is(in + n - 4, want) && !gzip_second(in, std::min(n, kGzipFront));
    while (want > 0) {
        const size_t got = inflate(in, n, out, want);
        if (got > want) throw PageError{"a gzip member larger than its page"};
        const bool last = got == want;
        if (last && one) return;
        uint8_t end[11];
        const uint32_t crc = gzip_crc(out, got), size = uint32_t(got);
        for (int k = 0; k < 4; ++k) {
            end[k] = uint8_t(crc >> (8 * k));
            end[4 + k] = uint8_t(size >> (8 * k));
        }
        end[8] = 0x1f, end[9] = 0x8b, end[10] = 8;
        const void* hit = n >= kGzipLeast ? memmem(in + 10, n - 10, end, last ? 8 : sizeof(end)) : nullptr;
        if (hit == nullptr) throw PageError{last ? "a gzip member with the wrong checksum" : "its gzip members hold less than its header says"};
        if (last) return;
        const size_t len = size_t(static_cast<const uint8_t*>(hit) - in) + 8;
        if (inflate(in, len, out, want) != got) throw PageError{"a damaged gzip member"};
        in += len, n -= len;
        out += got, want -= got;
    }
}

// ---------------------------------------------------------------- pages of several zstd frames

// What the start of a zstd page says of it. Follow: its first frame doesn't give a size, so its blocks
// have to be followed to its end; they begin at `blocks`. Data that is no zstd frame is libcudf's to
// refuse, and counts as One.
enum class ZstdPage { One, Several, Follow };
constexpr size_t kZstdFront = 18;  // the longest frame header
inline ZstdPage zstd_front(const uint8_t* p, size_t n, size_t want, size_t& blocks, bool& checksum) {
    if (n < 5) return ZstdPage::One;
    const uint32_t magic = load32(p);
    if ((magic & 0xFFFFFFF0u) == 0x184D2A50u) return ZstdPage::Several;  // a skippable frame comes first
    if (magic != 0xFD2FB528u) return ZstdPage::One;
    const uint8_t flags = p[4];
    const bool single = flags & 0x20;
    const size_t dict[] = {0, 1, 2, 4};
    const size_t size_at = 5 + (single ? 0 : 1) + dict[flags & 3];
    const size_t size_len = (flags >> 6) == 0 ? (single ? 1 : 0) : size_t(1) << (flags >> 6);
    if (size_at + size_len > n) return ZstdPage::One;
    if (size_len == 0) {
        blocks = size_at;
        checksum = flags & 4;
        return ZstdPage::Follow;
    }
    uint64_t size = 0;
    for (size_t k = 0; k < size_len; ++k) size |= uint64_t(p[size_at + k]) << (8 * k);
    return size + (size_len == 2 ? 256 : 0) != want ? ZstdPage::Several : ZstdPage::One;
}

// ---------------------------------------------------------------- the look at a chunk's pages

// Would libcudf decompress only a part of some page of a gzip or zstd column chunk? Goes from page to page
// as the chunk's bytes come by, piece by piece and in order, and reads a few bytes of each page: its header,
// and for gzip its front and its end. Goes on to the chunk's end, whatever number of values the footer says.
// A chunk whose pages can't be followed is left to libcudf.
class PageLook {
public:
    enum State { More, Fine, Several };

    PageLook(size_t at, size_t len, bool gzip) : at_(at), end_(at + len), gzip_(gzip) {}

    // The file's bytes [from, from + n), at `p`. Bytes before next() may be left out.
    State feed(const uint8_t* p, size_t from, size_t n) {
        if (state_ != More) return state_;
        if (from > next()) return state_ = Fine;  // (a gap: not the caller's way to use this)
        p_ = p, from_ = from, to_ = from + n;
        try {
            while (step()) {}
        } catch (const PageError&) {
            state_ = Fine;
        }
        if (state_ == More && at_ < to_) {  // (cut off in the middle of something)
            if (at_ >= from_) held_.assign(p_ + (at_ - from_), p_ + n), held_at_ = at_;
            else hold(to_);
        } else {
            held_.clear();
        }
        return state_;
    }
    // Where the bytes it needs next begin.
    size_t next() const { return held_.empty() ? at_ : held_at_ + held_.size(); }

private:
    enum Step { Header, Front, End, Frame, Block };
    State state_ = More;
    Step step_ = Header;
    size_t at_, end_;      // where the next bytes to look at begin; the end of the chunk
    bool gzip_, checksum_ = false;
    Page pg_;
    size_t body_ = 0, n_ = 0, want_ = 0, after_ = 0;  // the page's compressed bytes, their number, their size, the next page
    const uint8_t* p_ = nullptr;                      // the piece: the bytes [from_, to_)
    size_t from_ = 0, to_ = 0;
    std::vector<uint8_t> held_;                       // what an earlier piece had from held_at_ on
    size_t held_at_ = 0;

    // Adds the piece's bytes up to `to` to the ones held.
    void hold(size_t to) {
        const size_t have = held_at_ + held_.size();
        if (to > have) held_.insert(held_.end(), p_ + (have - from_), p_ + (to - from_));
    }
    // The `n` bytes at at_, or nullptr when they aren't all there yet.
    const uint8_t* get(size_t n) {
        if (at_ + n > to_) return nullptr;
        if (at_ >= from_) return p_ + (at_ - from_);
        hold(at_ + n);
        return held_.data() + (at_ - held_at_);
    }
    bool go(Step s, size_t at) {
        step_ = s, at_ = at;
        return true;
    }
    bool several() {
        state_ = Several;
        return false;
    }
    bool step() {
        switch (step_) {
        case Header: {
            if (at_ >= end_) {
                state_ = Fine;
                return false;
            }
            if (at_ >= to_) return false;
            const size_t most = std::min(end_, to_) - at_;
            size_t head = 0;
            for (size_t n = std::min(size_t(256), most); head == 0; n = std::min(n * 16, most)) {
                try {
                    head = parse_page_header(get(n), n, pg_);
                } catch (const PageHeaderShort&) {
                    if (n < most) continue;
                    if (to_ < end_ && most < kLongestHeader) return false;
                    throw PageError{"a page header runs past its column chunk"};
                }
            }
            if (pg_.comp > end_ - at_ - head) throw PageError{"a page runs past its column chunk"};
            body_ = at_ + head + pg_.raw, n_ = pg_.comp - pg_.raw, want_ = pg_.unc - pg_.raw, after_ = at_ + head + pg_.comp;
            if (!pg_.packed || want_ == 0) return go(Header, after_);
            return go(gzip_ ? Front : Frame, body_);
        }
        case Front: {
            if (n_ < kGzipLeast) return several();
            const size_t n = std::min(n_, kGzipFront);
            const uint8_t* p = get(n);
            if (!p) return false;
            return gzip_second(p, n) ? several() : go(End, body_ + n_ - 4);
        }
        case End: {
            const uint8_t* p = get(4);
            if (!p) return false;
            return gzip_last_is(p, want_) ? go(Header, after_) : several();
        }
        case Frame: {
            const size_t n = std::min(n_, kZstdFront);
            const uint8_t* p = get(n);
            if (!p) return false;
            size_t blocks = 0;
            const ZstdPage what = zstd_front(p, n, want_, blocks, checksum_);
            if (what == ZstdPage::Several) return several();
            return what == ZstdPage::One ? go(Header, after_) : go(Block, body_ + blocks);
        }
        default: {  // (a block of the first zstd frame)
            if (after_ - at_ < 3) return go(Header, after_);
            const uint8_t* p = get(3);
            if (!p) return false;
            const uint32_t b = uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16;
            const size_t bytes = ((b >> 1) & 3) == 1 ? 1 : b >> 3;  // (1: one byte, repeated)
            if (bytes > after_ - at_ - 3) return go(Header, after_);
            if ((b & 1) == 0) return go(Block, at_ + 3 + bytes);
            return at_ + 3 + bytes + (checksum_ ? 4 : 0) != after_ ? several() : go(Header, after_);
        }
        }
    }
};

}  // namespace cuplyr

#endif  // CUPLYR_PARQUET_PAGES_HPP
