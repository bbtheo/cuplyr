// Values of single parquet pages, decoded on the host for a read of a few rows (parquet_rows.cpp).
//
// Goes from page to page of a column chunk and decodes those that hold wanted rows: flat columns, in the encodings
// PLAIN, dictionary, RLE (booleans), DELTA_BINARY_PACKED and DELTA_LENGTH_BYTE_ARRAY, version 1 and 2 pages. What
// comes out is what cuplyr's table holds: the types R/io.R's type map gives, INT_MIN as null, factors as codes.
//
// Nothing in a page is believed. A page that is read is gone through to its end, whichever rows of it are wanted,
// and so is the dictionary it uses: every level, index, length and run is checked against the bytes left. Bytes left
// over count as damage in a dictionary, after PLAIN values and after delta runs and their strings; after levels,
// dictionary indices and RLE booleans they are ignored. Whatever doesn't fit, or isn't known here, throws PageError, and
// the read takes another way, which finds its own words for it. Plain C++ without libcudf or R, so that it can run under
// a sanitizer on its own.
#ifndef CUPLYR_PARQUET_ROW_PAGES_HPP
#define CUPLYR_PARQUET_ROW_PAGES_HPP

#include "parquet_pages.hpp"
#include "parquet_text_pages.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cuplyr {
namespace rows {

using text::kSlack;

constexpr size_t kBlock = 4096;                    // rows looked at together
constexpr int64_t kMaxPageRows = int64_t(1) << 24;  // of a page: a few bytes can stand for any number
constexpr size_t kMaxChars = size_t(1) << 30;      // of the wanted strings of a column chunk

constexpr int kRle = 3, kBitPacked = 4, kDelta = 5, kDeltaLength = 6;  // encodings, beside those of `text`

// Rows [from, to) of a row group.
struct Range { int64_t from, to; };

// ---------------------------------------------------------------- what a column becomes

enum Physical : int { kBool = 0, kInt32 = 1, kInt64 = 2, kFloat = 4, kDouble = 5, kBytes = 6 };

// What is made of a stored value.
enum class Make {
    Bool, I8, U8, I16, U16,  // (the four: an INT32's low bits, as INT32)
    I32, I64,                // the smallest value is R's NA: null
    U32, F32,                // to double
    Raw4, Raw8,              // as they are: dates, microseconds, doubles
    Millis,                  // to microseconds
    Text, Factor             // the string's length, its characters apart; its code among the levels
};

struct Kind {
    Physical physical;
    Make make;
    size_t stored;  // bytes of a stored value; 0: it isn't of a fixed width
    size_t width;   // bytes of what is made of it
};

// The kind of a column of libcudf's reader type `type`, stored as `physical`, that becomes `target` (cuplyr's type of
// it); false: not known here.
inline bool kind_of(std::string_view type, int physical, std::string_view target, Kind& k) {
    struct Known { std::string_view type; Physical physical; std::string_view target; Make make; size_t stored, width; };
    static constexpr Known known[] = {
        {"BOOL8", kBool, "BOOL8", Make::Bool, 0, 1},
        {"INT8", kInt32, "INT32", Make::I8, 4, 4},
        {"UINT8", kInt32, "INT32", Make::U8, 4, 4},
        {"INT16", kInt32, "INT32", Make::I16, 4, 4},
        {"UINT16", kInt32, "INT32", Make::U16, 4, 4},
        {"INT32", kInt32, "INT32", Make::I32, 4, 4},
        {"UINT32", kInt32, "FLOAT64", Make::U32, 4, 8},
        {"INT64", kInt64, "INT64", Make::I64, 8, 8},
        {"FLOAT32", kFloat, "FLOAT64", Make::F32, 4, 8},
        {"FLOAT64", kDouble, "FLOAT64", Make::Raw8, 8, 8},
        {"TIMESTAMP_DAYS", kInt32, "TIMESTAMP_DAYS", Make::Raw4, 4, 4},
        {"TIMESTAMP_MILLISECONDS", kInt64, "TIMESTAMP_MICROSECONDS", Make::Millis, 8, 8},
        {"TIMESTAMP_MICROSECONDS", kInt64, "TIMESTAMP_MICROSECONDS", Make::Raw8, 8, 8},
        {"STRING", kBytes, "STRING", Make::Text, 0, 4},
        {"STRING", kBytes, "DICTIONARY32", Make::Factor, 0, 4}};
    for (const Known& e : known) {
        if (e.type != type || e.physical != physical || e.target != target) continue;
        k = {e.physical, e.make, e.stored, e.width};
        return true;
    }
    return false;
}

// Calls f(S{}, convert) for a fixed-width kind: S the stored type, convert(S) what it becomes.
template <class F>
void with_conversion(Make m, F&& f) {
    switch (m) {
    case Make::I8: return f(uint32_t{}, [](uint32_t v) { return int32_t(int8_t(v)); });
    case Make::U8: return f(uint32_t{}, [](uint32_t v) { return int32_t(uint8_t(v)); });
    case Make::I16: return f(uint32_t{}, [](uint32_t v) { return int32_t(int16_t(v)); });
    case Make::U16: return f(uint32_t{}, [](uint32_t v) { return int32_t(uint16_t(v)); });
    case Make::U32: return f(uint32_t{}, [](uint32_t v) { return double(v); });
    case Make::F32: return f(uint32_t{}, [](uint32_t v) { return double(std::bit_cast<float>(v)); });
    case Make::Millis: return f(uint64_t{}, [](uint64_t v) { return v * 1000; });  // (it wraps, as on the GPU)
    case Make::I32: case Make::Raw4: return f(uint32_t{}, [](uint32_t v) { return v; });
    case Make::I64: case Make::Raw8: return f(uint64_t{}, [](uint64_t v) { return v; });
    default: throw PageError{"no value of a fixed width"};
    }
}

// The levels of a factor and their codes, from 1.
// One table of twice as many places or more, each empty or with a code and a part of its string's hash. (A
// std::unordered_map takes 2.5 times as long to make, and leaves the heap in as many pieces as there are levels.)
class Levels {
public:
    explicit Levels(std::vector<std::string_view> names) : names_(std::move(names)), places_(std::bit_ceil(2 * names_.size() + 2)) {
        for (size_t i = 0; i < names_.size(); ++i) {
            const uint64_t hash = hash_of(names_[i]);
            Place& p = places_[at(names_[i], hash)];
            if (p.code == 0) p = {uint32_t(hash >> 32), int32_t(i) + 1};
        }
    }
    // 0: no level.
    int32_t code(std::string_view s) const { return places_[at(s, hash_of(s))].code; }

private:
    struct Place {
        uint32_t hash = 0;
        int32_t code = 0;
    };
    std::vector<std::string_view> names_;
    std::vector<Place> places_;
    static uint64_t hash_of(std::string_view s) { return std::hash<std::string_view>{}(s); }
    // The place that has `s`, else the empty one where it belongs.
    size_t at(std::string_view s, uint64_t hash) const {
        const size_t last = places_.size() - 1;
        for (size_t i = size_t(hash) & last;; i = (i + 1) & last) {
            const Place& p = places_[i];
            if (p.code == 0 || (p.hash == uint32_t(hash >> 32) && names_[size_t(p.code) - 1] == s)) return i;
        }
    }
};

// Characters one after the other, in memory that isn't cleared.
class Chars {
public:
    const uint8_t* data() const { return p_.get(); }
    size_t size() const { return n_; }
    // Makes room for about `n` bytes, which costs nothing before they are written.
    void expect(size_t n) {
        if (n_ == 0 && n > room_) grow(std::min(n, kMaxChars) + kSlack);
    }
    // Appends a string with kSlack readable bytes after it.
    void add(const uint8_t* s, size_t n) {
        if (n > kMaxChars - n_) throw PageError{"more text than is made here"};
        if (n_ + n + kSlack > room_) grow(n_ + n + kSlack);
        uint8_t* const d = p_.get() + n_;
        if (n <= 64) for (size_t k = 0; k < n; k += 16) std::memcpy(d + k, s + k, 16);
        else std::memcpy(d, s, n);
        n_ += n;
    }

private:
    std::unique_ptr<uint8_t[]> p_;
    size_t n_ = 0, room_ = 0;
    void grow(size_t least) {
        const size_t room = std::max(least, room_ * 2);
        std::unique_ptr<uint8_t[]> p(new uint8_t[room]);
        if (n_ > 0) std::memcpy(p.get(), p_.get(), n_);
        p_ = std::move(p), room_ = room;
    }
};

// Where the wanted rows of a chunk go, `rows` of them: `values` has Kind::width bytes for each, `valid` one. A null is 0
// in both.
struct Out {
    uint8_t *values = nullptr, *valid = nullptr;
    size_t rows = 0, n = 0, nulls = 0;  // (`n`: there so far)
    Chars chars;
};

// ---------------------------------------------------------------- runs

// The definition levels of a flat column that can hold nulls (0 or 1), RLE / bit-packed hybrid of width 1.
class Defined {
public:
    Defined() = default;
    Defined(const uint8_t* p, const uint8_t* end) : p_(p), end_(end) {}
    // The next `n` levels, a byte each, into `out` (null: they are only looked at); returns how many are 1.
    size_t read(uint8_t* out, size_t n) {
        size_t ones = 0;
        while (n > 0) {
            if (left_ == 0) next();
            size_t k = size_t(std::min<uint64_t>(n, left_));
            if (!bits_) {
                if (out) std::memset(out, value_, k);
                ones += value_ * k;
            } else if ((at_ & 7) == 0 && k >= 8) {
                k &= ~size_t(7);
                const uint8_t* const b = bits_ + (at_ >> 3);
                for (size_t i = 0; i < k / 8; ++i) {
                    ones += size_t(std::popcount(b[i]));
                    if (!out) continue;
                    const uint64_t each = (b[i] * 0x0101010101010101ull) & 0x8040201008040201ull;
                    const uint64_t bytes = ((each + 0x7F7F7F7F7F7F7F7Full) >> 7) & 0x0101010101010101ull;
                    std::memcpy(out + 8 * i, &bytes, 8);
                }
            } else {
                k = std::min(k, size_t(8 - (at_ & 7)));
                for (size_t i = 0; i < k; ++i) {
                    const uint8_t v = (bits_[at_ >> 3] >> ((at_ & 7) + i)) & 1;
                    ones += v;
                    if (out) out[i] = v;
                }
            }
            if (bits_) at_ += k;
            if (out) out += k;
            n -= k, left_ -= k;
        }
        return ones;
    }

private:
    const uint8_t *p_ = nullptr, *end_ = nullptr;
    const uint8_t* bits_ = nullptr;  // a bit-packed run; null: `value_`, repeated
    uint64_t left_ = 0, at_ = 0;     // values left in the run, the bit it is at
    uint8_t value_ = 0;

    void next() {
        uint32_t h = 0;
        for (int shift = 0;; shift += 7) {
            if (p_ >= end_ || shift > 28) throw PageError{"a run of levels ends early"};
            h |= uint32_t(*p_ & 0x7F) << shift;
            if (!(*p_++ & 0x80)) break;
        }
        const uint64_t room = uint64_t(end_ - p_);
        if (h & 1) {
            const uint64_t bytes = std::min(uint64_t(h >> 1), room);  // (the padding of the last run may be left out)
            left_ = bytes * 8, bits_ = p_, at_ = 0;
            p_ += bytes;
        } else {
            if (room < 1) throw PageError{"a run of levels ends early"};
            left_ = h >> 1, bits_ = nullptr, value_ = *p_++;
            if (value_ > 1) throw PageError{"a definition level past 1"};
        }
        if (left_ == 0) throw PageError{"a run without levels"};
    }
};

// The values of a DELTA_BINARY_PACKED run in [p, end), modulo 2^64: a narrower type's are their low bytes. It has to hold
// `n` of them. kSlack bytes after `end` are readable.
class Deltas {
public:
    Deltas() = default;
    Deltas(const uint8_t* p, const uint8_t* end, uint64_t n) : p_(p), end_(end) {
        const uint64_t block = varint();
        parts_ = varint();
        const uint64_t total = varint();
        if (block < 128 || block > 65536 || block % 128 != 0 || parts_ == 0 || block % parts_ != 0 || block / parts_ % 32 != 0) {
            throw PageError{"delta blocks of an impossible size"};
        }
        if (total != n) throw PageError{"a delta run with another number of values than its page"};
        each_ = block / parts_, part_ = parts_, left_ = n;
        value_ = zigzag();
    }
    void read(uint64_t* out, size_t n) {
        if (n > left_) throw PageError{"a delta run ends early"};
        left_ -= n;
        if (n > 0 && !begun_) begun_ = true, *out++ = value_, --n;
        while (n > 0) {
            if (in_part_ == 0) next();
            const size_t k = size_t(std::min<uint64_t>(n, in_part_));
            const uint64_t mask = bits_ == 64 ? ~uint64_t(0) : (uint64_t(1) << bits_) - 1;
            uint64_t bit = (each_ - in_part_) * bits_;
            for (size_t i = 0; i < k; ++i, bit += bits_) {
                unsigned __int128 w;
                std::memcpy(&w, packed_ + (bit >> 3), sizeof(w));
                value_ += low_ + (uint64_t(w >> (bit & 7)) & mask);
                out[i] = value_;
            }
            out += k, n -= k, in_part_ -= k;
        }
    }
    // Where the run ends, once all of it is read. skip_all() gets there without the values.
    const uint8_t* end() const { return p_; }
    void skip_all() {
        for (uint64_t k = left_ > 0 ? left_ - 1 : 0; k > 0; k -= std::min(k, each_)) next();
        left_ = 0;
    }

private:
    const uint8_t *p_ = nullptr, *end_ = nullptr;
    uint64_t parts_ = 0, each_ = 0;  // the parts of a block, the values of a part
    uint64_t left_ = 0;              // values not read yet
    const uint8_t *widths_ = nullptr, *packed_ = nullptr;
    uint64_t part_ = 0, in_part_ = 0, bits_ = 0;  // the next part of the block; what is left of this one, its width
    uint64_t low_ = 0, value_ = 0;
    bool begun_ = false;

    uint64_t varint() {
        uint64_t v = 0;
        for (int shift = 0; shift < 64; shift += 7) {
            if (p_ >= end_) break;
            v |= uint64_t(*p_ & 0x7F) << shift;
            if (!(*p_++ & 0x80)) return v;
        }
        throw PageError{"a delta run ends early"};
    }
    uint64_t zigzag() {
        const uint64_t v = varint();
        return (v >> 1) ^ (0 - (v & 1));
    }
    void next() {
        if (part_ == parts_) {
            low_ = zigzag();
            if (parts_ > uint64_t(end_ - p_)) throw PageError{"a delta run ends early"};
            widths_ = p_, p_ += parts_, part_ = 0;
        }
        bits_ = widths_[part_++];
        const uint64_t bytes = each_ / 8 * bits_;
        if (bits_ > 64 || bytes > uint64_t(end_ - p_)) throw PageError{"a delta run ends early"};
        packed_ = p_, p_ += bytes, in_part_ = each_;
    }
};

// ---------------------------------------------------------------- pages

// The dictionary of a chunk; its page's bytes have to outlive it, with kSlack after them.
class Dictionary {
public:
    const uint8_t* bytes = nullptr;
    uint32_t n = 0;
    std::vector<uint32_t> at;    // (text) where the length of each string is
    std::vector<int32_t> codes;  // (factors) the code of each; 0: it is no level
    bool strangers = false;      // one is none

    void read(const uint8_t* p, size_t size, int64_t count, const Kind& k, const Levels* levels) {
        if (count < 0 || size > size_t(std::numeric_limits<int32_t>::max())) throw PageError{"a dictionary of an impossible size"};
        bytes = p;
        at.clear(), codes.clear();
        strangers = false;
        if (k.physical == kBool) throw PageError{"a dictionary of booleans"};
        if (k.stored > 0) {
            if (size % k.stored != 0 || uint64_t(count) != size / k.stored) throw PageError{"a dictionary page of the wrong size"};
            n = uint32_t(count);
            return;
        }
        if (uint64_t(count) > size / 4) throw PageError{"a dictionary page with too few bytes"};
        n = uint32_t(count);
        at.resize(n);
        size_t o = 0;
        for (uint32_t i = 0; i < n; ++i) {
            if (size - o < 4) throw PageError{"a dictionary page ends early"};
            const uint32_t len = load32(p + o);
            if (len > size - o - 4) throw PageError{"a string runs past its page"};
            at[i] = uint32_t(o);
            o += 4 + size_t(len);
        }
        if (o != size) throw PageError{"a dictionary page with bytes left over"};
        if (k.make != Make::Factor) return;
        codes.resize(n);
        for (uint32_t i = 0; i < n; ++i) {
            codes[i] = levels->code(string(i));
            strangers = strangers || codes[i] == 0;
        }
    }
    std::string_view string(uint32_t i) const { return {reinterpret_cast<const char*>(bytes + at[i] + 4), load32(bytes + at[i])}; }
};

// What the pages of a thread's chunks are read into, one after the other.
struct Scratch {
    Dictionary dict;
    uint8_t valid[kBlock];
    uint32_t idx[kBlock];                    // dictionary indices, or RLE booleans
    uint64_t whole[kBlock];                  // delta values
    uint32_t at[kBlock], len[kBlock];        // strings of the page: where the characters are, their number
    int32_t code[kBlock];
};

// A data page, decompressed.
struct Data {
    const uint8_t *levels = nullptr, *levels_end = nullptr;  // null for a column that can't hold nulls
    const uint8_t *p = nullptr, *end = nullptr;              // its values, with kSlack after them
    int64_t rows = 0, nulls = -1;                            // -1: its header doesn't say
    int enc = 0;
    const Dictionary* dict = nullptr;                        // null: not coded
};

// Takes the values apart from the levels. `in` is the page, `values` what follows a v2 page's levels, decompressed.
inline Data data_of(const Page& pg, const uint8_t* in, const uint8_t* values, bool optional) {
    Data d;
    d.p = values, d.end = values + (pg.unc - pg.raw);
    d.rows = pg.values, d.enc = int(std::clamp<int64_t>(pg.enc, -1, 1000));
    if (pg.values > kMaxPageRows) throw PageError{"a page of too many rows"};
    if (pg.kind == 8) {
        if (pg.raw != pg.def || pg.rows != pg.values || pg.nulls < 0 || (!optional && pg.def > 0)) throw PageError{"levels of a nested column"};
        d.nulls = pg.nulls;
        if (optional) d.levels = in, d.levels_end = in + pg.def;
        return d;
    }
    const auto known = [](int64_t e) { return e == kRle || e == kBitPacked; };
    if (!known(pg.rep_enc) || !known(pg.def_enc) || (optional && pg.def_enc != kRle)) throw PageError{"levels in an unknown encoding"};
    if (!optional) return d;
    if (d.end - d.p < 4 || load32(d.p) > size_t(d.end - d.p) - 4) throw PageError{"levels run past their page"};
    d.levels = d.p + 4, d.levels_end = d.p = d.levels + load32(d.p);
    return d;
}

// Moves the `k` values at the front of `d` to the places of `valid`'s ones among `n`; 0 elsewhere.
template <class T>
void spread(uint8_t* d, const uint8_t* valid, size_t n, size_t k) {
    for (size_t i = n; i-- > 0;) {
        T v = 0;
        if (valid[i]) std::memcpy(&v, d + --k * sizeof(T), sizeof(T));
        std::memcpy(d + i * sizeof(T), &v, sizeof(T));
    }
}

// The smallest value is R's NA: makes it a null.
template <class T>
void null_min(Out& o, uint8_t* d, uint8_t* valid, size_t n) {
    T least = 0;
    for (size_t i = 0; i < n; ++i) {
        T v;
        std::memcpy(&v, d + i * sizeof(T), sizeof(T));
        least = std::min(least, v);
    }
    if (least != std::numeric_limits<T>::min()) return;
    for (size_t i = 0; i < n; ++i) {
        T v;
        std::memcpy(&v, d + i * sizeof(T), sizeof(T));
        if (v != least) continue;
        std::memset(d + i * sizeof(T), 0, sizeof(T));
        valid[i] = 0, ++o.nulls;
    }
}

// Reads a page whose first row is `first` of its row group and appends the rows of [r, r_end) that it holds to `out`.
// All of the page is checked. Leaves `r` at the first range that goes on after it.
inline void read_page(const Data& d, const Kind& k, const Levels* levels, int64_t first, const Range*& r, const Range* r_end,
                      Scratch& s, Out& out) {
    const size_t rows = size_t(d.rows);
    // (libcudf looks at it in a page of nulls too, which need not have one)
    if (d.dict && d.p < d.end && *d.p > 32) throw PageError{"a bit width past 32"};
    Defined defined;
    if (d.levels) defined = Defined(d.levels, d.levels_end);

    // the number of values, by which some encodings are checked before the first is read
    size_t present = rows;
    if (d.levels) {
        Defined all = defined;
        present = all.read(nullptr, rows);
    }
    if (d.nulls >= 0 && size_t(d.nulls) != rows - present) throw PageError{"a page with another number of nulls than its header says"};

    text::Hybrid hybrid;
    Deltas deltas;
    const uint8_t* p = d.p;  // (text) the next string
    const size_t bytes = size_t(d.end - d.p);
    enum { Plain, PlainBool, PlainText, Coded, RleBool, Delta, DeltaText } how;
    if (d.dict) {
        how = Coded;
        if (present > 0) {
            if (bytes == 0) throw PageError{"a page without a bit width"};
            hybrid = text::Hybrid(d.p + 1, d.end, *d.p);
        }
    } else if (d.enc == text::kPlain) {
        how = k.physical == kBool ? PlainBool : k.stored > 0 ? Plain : PlainText;
        const size_t need = how == Plain ? present * k.stored : how == PlainBool ? (present + 7) / 8 : bytes;
        if (need != bytes) throw PageError{"a page of the wrong size"};
    } else if (d.enc == kRle && k.physical == kBool) {
        how = RleBool;
        if (present > 0) {
            if (bytes < 4 || load32(d.p) > bytes - 4) throw PageError{"booleans run past their page"};
            hybrid = text::Hybrid(d.p + 4, d.p + 4 + load32(d.p), 1);
        }
    } else if (d.enc == kDelta && (k.physical == kInt32 || k.physical == kInt64)) {
        how = Delta;
        // (a page of nulls has a run of no values, or nothing)
        if (present + bytes > 0) deltas = Deltas(d.p, d.end, present);
    } else if (d.enc == kDeltaLength && k.physical == kBytes) {
        how = DeltaText;
        if (present + bytes > 0) {
            deltas = Deltas(d.p, d.end, present);
            Deltas to_end = deltas;
            to_end.skip_all();
            p = to_end.end();
        }
    } else {
        throw PageError{"an encoding that isn't read here"};
    }

    size_t done = 0;  // values before this block
    for (size_t at = 0; at < rows; at += kBlock) {
        const size_t m = std::min(kBlock, rows - at);
        const int64_t from = first + int64_t(at), to = from + int64_t(m);
        const bool wanted = r != r_end && r->from < to;
        const size_t n = d.levels ? defined.read(wanted ? s.valid : nullptr, m) : m;
        const bool dense = n == m;

        // every value of the block that has to be looked at one by one
        switch (how) {
        case Coded: {
            if (n == 0) break;
            hybrid.read(s.idx, n);
            uint32_t top = 0;
            for (size_t i = 0; i < n; ++i) top = std::max(top, s.idx[i]);
            if (top >= d.dict->n) throw PageError{"an index past the dictionary"};
            if (!d.dict->strangers) break;
            for (size_t i = 0; i < n; ++i) {
                if (d.dict->codes[s.idx[i]] == 0) throw PageError{"a string that is no level of the factor"};
            }
            break;
        }
        case RleBool: {
            hybrid.read(s.idx, n);
            uint32_t top = 0;
            for (size_t i = 0; i < n; ++i) top = std::max(top, s.idx[i]);
            if (top > 1) throw PageError{"a boolean past 1"};
            break;
        }
        case Delta: deltas.read(s.whole, n); break;
        case PlainText: case DeltaText:
            if (how == DeltaText) deltas.read(s.whole, n);
            for (size_t i = 0; i < n; ++i) {
                uint64_t len;
                if (how == PlainText) {
                    if (d.end - p < 4) throw PageError{"a text page ends early"};
                    len = load32(p), p += 4;
                } else {
                    len = s.whole[i];
                }
                if (len > uint64_t(d.end - p)) throw PageError{"a string runs past its page"};
                s.at[i] = uint32_t(p - d.p), s.len[i] = uint32_t(len);
                p += len;
            }
            if (k.make != Make::Factor) break;
            for (size_t i = 0; i < n; ++i) {
                s.code[i] = levels->code({reinterpret_cast<const char*>(d.p + s.at[i]), s.len[i]});
                if (s.code[i] == 0) throw PageError{"a string that is no level of the factor"};
            }
            break;
        default: break;
        }

        // the wanted rows
        size_t row = 0, value = 0;  // of the block; `value` those before `row`
        while (r != r_end && r->from < to) {
            const size_t a = size_t(std::max(r->from, from) - from), b = size_t(std::min(r->to, to) - from), len = b - a;
            if (len > out.rows - out.n) throw PageError{"more rows than were asked for"};
            uint8_t* const o = out.values + out.n * k.width;
            uint8_t* const ok = out.valid + out.n;
            size_t have = len;  // values among them
            if (dense) {
                value = a;
                std::memset(ok, 1, len);
            } else {
                for (; row < a; ++row) value += s.valid[row];
                std::memcpy(ok, s.valid + a, len);
                have = 0;
                for (size_t i = 0; i < len; ++i) have += ok[i];
                row = b;
            }
            const uint32_t* const idx = s.idx + value;
            const auto put32 = [&](size_t i, uint32_t v) { std::memcpy(o + 4 * i, &v, 4); };
            if (k.make == Make::Bool) {
                for (size_t i = 0; i < have; ++i) {
                    const size_t bit = done + value + i;
                    o[i] = how == RleBool ? uint8_t(idx[i]) : (d.p[bit >> 3] >> (bit & 7)) & 1;
                }
            } else if (k.make == Make::Factor) {
                for (size_t i = 0; i < have; ++i) put32(i, uint32_t(how == Coded ? d.dict->codes[idx[i]] : s.code[value + i]));
            } else if (k.make == Make::Text) {
                for (size_t i = 0; i < have; ++i) {
                    const uint8_t* c = how == Coded ? d.dict->bytes + d.dict->at[idx[i]] + 4 : d.p + s.at[value + i];
                    const uint32_t size = how == Coded ? load32(c - 4) : s.len[value + i];
                    out.chars.add(c, size);
                    put32(i, size);
                }
            } else {
                with_conversion(k.make, [&](auto stored, auto convert) {
                    using S = decltype(stored);
                    const auto each = [&](auto&& get) {
                        for (size_t i = 0; i < have; ++i) {
                            const auto v = convert(get(i));
                            std::memcpy(o + i * sizeof(v), &v, sizeof(v));
                        }
                    };
                    const auto load = [](const uint8_t* q, size_t i) {
                        S v;
                        std::memcpy(&v, q + i * sizeof(S), sizeof(S));
                        return v;
                    };
                    if (how == Coded) each([&](size_t i) { return load(d.dict->bytes, idx[i]); });
                    else if (how == Delta) each([&](size_t i) { return S(s.whole[value + i]); });
                    else each([&, q = d.p + (done + value) * sizeof(S)](size_t i) { return load(q, i); });
                });
            }
            if (have < len) {
                if (k.width == 1) spread<uint8_t>(o, ok, len, have);
                else if (k.width == 4) spread<uint32_t>(o, ok, len, have);
                else spread<uint64_t>(o, ok, len, have);
                out.nulls += len - have;
            }
            if (k.make == Make::I32) null_min<int32_t>(out, o, ok, len);
            if (k.make == Make::I64) null_min<int64_t>(out, o, ok, len);
            value += have;
            out.n += len;
            if (r->to > to) break;  // (it goes on in the next block)
            ++r;
        }
        done += n;
    }
    if ((how == PlainText || how == DeltaText) && p != d.end) throw PageError{"a text page with bytes left over"};
    if (how == Delta && present + bytes > 0 && deltas.end() != d.end) throw PageError{"a page with bytes left over"};
}

// ---------------------------------------------------------------- a column chunk

struct ChunkPlace {
    size_t at = 0, len = 0;  // in the file
    int64_t rows = 0;        // values too: the column is flat
    bool optional = false;   // can it hold nulls?
};

// Appends the rows [r, r_end) of a chunk, ascending and not empty, to `out`. `src` gives its bytes:
//   header(at, page)       parses the page header at `at` and returns its length
//   dictionary(page)       the page's values, decompressed (Page::in is set); they have to last until the chunk is done
//   data(page, in)         the same for a data page, until the next one; `in` becomes the page itself
// Pages after the last wanted row aren't looked at.
template <class Source>
void read_chunk(const ChunkPlace& c, const Kind& k, const Levels* levels, const Range* r, const Range* r_end, Source& src,
                Scratch& s, Out& out) {
    size_t at = c.at;
    const size_t end = c.at + c.len;
    int64_t row = 0;
    Page pg, dict;
    bool has_dict = false, dict_read = false;
    while (r != r_end) {
        if (at >= end) throw PageError{"a column chunk ends before its last value"};
        pg.in = at + src.header(at, pg);
        if (pg.in > end || pg.comp > end - pg.in) throw PageError{"a page runs past its column chunk"};
        if (pg.comp == 0 && pg.kind != 7) throw PageError{"a data page without bytes"};
        at = pg.in + pg.comp;
        if (pg.kind == 7) {
            if (has_dict || row > 0) throw PageError{"a dictionary in the middle of a column chunk"};
            if (pg.enc != text::kPlain && pg.enc != text::kDictOld) throw PageError{"a dictionary in an unknown encoding"};
            has_dict = true;
            std::swap(dict, pg);
            continue;
        }
        if (pg.values == 0 || pg.values > c.rows - row) throw PageError{"a page of an impossible number of rows"};
        if (row + pg.values == c.rows && at != end) throw PageError{"a column chunk with more than its footer says"};
        if (r->from < row + pg.values) {
            const bool coded = pg.enc == text::kDict || pg.enc == text::kDictOld;
            if (coded && !has_dict) throw PageError{"a page without its dictionary"};
            if (coded && !dict_read) {
                s.dict.read(src.dictionary(dict), dict.unc, dict.strings, k, levels);
                dict_read = true;
            }
            const uint8_t* in = nullptr;
            const uint8_t* values = src.data(pg, in);
            Data d = data_of(pg, in, values, c.optional);
            if (coded) d.dict = &s.dict;
            read_page(d, k, levels, row, r, r_end, s, out);
        }
        row += pg.values;
    }
    if (out.n != out.rows) throw PageError{"a column chunk with fewer rows than were asked for"};
}

// Bits from bytes of 0 or 1: `n` of them into (n + 7) / 8 bytes.
inline void pack_bits(const uint8_t* v, size_t n, uint8_t* out) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t x;
        std::memcpy(&x, v + i, 8);
        out[i / 8] = uint8_t((x * 0x0102040810204080ull) >> 56);
    }
    if (i < n) out[i / 8] = 0;
    for (; i < n; ++i) out[i / 8] |= uint8_t(v[i] << (i % 8));
}

}  // namespace rows
}  // namespace cuplyr

#endif  // CUPLYR_PARQUET_ROW_PAGES_HPP
