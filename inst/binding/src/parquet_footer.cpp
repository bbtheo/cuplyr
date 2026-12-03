// src/parquet_footer.cpp
//
// The fail-safe footer pass (#33). libcudf's row-group filter trusts the
// statistics of the footer: a fixed-width statistic of the wrong length is read
// past its end (or refused with an error, or on older builds crashes the
// session), a min above its max skips a row group that holds matching rows, and
// so does a null count equal to the chunk's value count (taken for "all null"),
// while one above it fails the read. This file reads the same footer on its
// own, in plain C++ with no libcudf call, and names the top-level columns whose
// statistics must not be pushed into a read.
//
// The footer is thrift-compact and nothing in it is believed: every read is
// checked against the bytes left, a count is checked against the bytes left
// before anything is allocated from it (every list element, map entry and
// struct takes at least one byte), nesting is capped, a varint past 64 bits
// (or an i32 past 32) is refused rather than cut, a field of a type this file
// doesn't know is skipped by its wire type, and a field whose wire type is not
// the one the Parquet format gives it is a parse failure. So is a field id
// given twice within one struct, in any struct: libcudf keeps the last value
// of a scalar, merges a struct or a list of structs into the one it already
// read (a row group listing its chunks twice gets chunks made of both copies)
// and replaces an optional list, and this file models none of that; no writer
// repeats a field. A parse failure of any kind (a footer cut short included:
// FileMetaData must end with its stop byte) gives `parsed = false`, and the
// caller treats every column as untrusted.
//
// What the reader takes from the footer for a pushed comparison on a column is:
// the schema (to find the column, and its LogicalType or ConvertedType, which
// decide the type of the column the bounds are cast to), each row group's
// chunk for it by path_in_schema, and from that chunk's ColumnMetaData its
// physical type, its num_values and its Statistics' min_value, max_value,
// deprecated min and max, and null_count. For `==` it also reads the chunk's
// Bloom filter (bloom_filter_offset, bloom_filter_length and the filter's
// bytes); those are outside this pass by agreement. Nothing else
// (distinct_count, the is_*_exact flags, nan_count, column_orders) is read
// there. So:
//
// a chunk whose path is not the full path of the leaf it sits at makes the
// footer unparsed (every column untrusted). A top-level column is untrusted
// when its annotations ask for another physical type than its own (an INTEGER
// of 8, 16 or 32 bits, a DATE or a TIME in millis outside INT32; an INTEGER of
// 64 bits, a TIMESTAMP or a TIME in micros or nanos outside INT64; the same for
// the ConvertedTypes; libcudf takes the column's type from them and casts the
// bounds to it, so INT64 bounds of a column read as INT32 would be cut), or
// when, in any row group, its chunk has no meta_data (an encrypted column) or
// one of another physical type than the schema's; one of
// min/max/min_value/max_value is present with a width its physical type
// doesn't have; the null count is negative, above num_values (0 when absent,
// as in the reader), or equal to a positive num_values while a bound is
// present (a chunk with a bound has a value); an INT32/INT64 column has a lower
// bound above its upper bound (whatever its annotations: an unsigned column is
// never pushed, so the signed check costs nothing); or its column order is not
// TYPE_ORDER alone. The bounds are the ones libcudf reads, min_value if present
// else the deprecated min and max_value if present else the deprecated max,
// each bound on its own, and also the current pair alone and the deprecated
// pair alone. There is no rule on NaN (doubles are never pushed) nor on string
// and boolean bounds (no fixed width, never pushed). A nested column is never
// pushable and is ignored.
//
// Statistics that are consistent but false can't be seen from the footer: a
// bound that isn't the chunk's real min or max, or a null count equal to
// num_values on a chunk that has no bounds but does hold values.

#include "parquet_footer.hpp"

#include <Rcpp.h>
#include "r_strings.hpp"

#include <algorithm>
#include <cstring>
#include <utility>
#include <vector>

namespace cuplyr {
namespace {

struct Bad {};  // any malformed byte: unwinds to parquet_footer_verdict()

constexpr int kMaxDepth = 32;
constexpr size_t kMaxSchema = size_t(1) << 20;  // elements; far past any real table

// thrift compact wire types
enum : int { T_TRUE = 1, T_FALSE = 2, T_I8 = 3, T_I16 = 4, T_I32 = 5, T_I64 = 6,
             T_DOUBLE = 7, T_BINARY = 8, T_LIST = 9, T_SET = 10, T_MAP = 11, T_STRUCT = 12 };

struct Reader {
    const uint8_t* p;
    size_t n;
    size_t pos = 0;

    size_t left() const { return n - pos; }
    uint8_t u8() {
        if (pos >= n) throw Bad{};
        return p[pos++];
    }
    // (a varint past 64 bits is refused, not cut, so a value read here is the
    // one any reader of it gets)
    uint64_t varint() {
        uint64_t v = 0;
        for (int shift = 0; shift < 70; shift += 7) {
            const uint8_t c = u8();
            if (shift == 63 && c > 1) throw Bad{};
            v |= static_cast<uint64_t>(c & 0x7F) << shift;
            if (!(c & 0x80)) return v;
        }
        throw Bad{};
    }
    static int64_t unzigzag(uint64_t v) {
        return static_cast<int64_t>(v >> 1) ^ -static_cast<int64_t>(v & 1);
    }
    int64_t zigzag() { return unzigzag(varint()); }
    // a length-prefixed byte string; the pointer stays inside the buffer
    const uint8_t* binary(size_t& len) {
        const uint64_t l = varint();
        if (l > left()) throw Bad{};
        len = static_cast<size_t>(l);
        const uint8_t* at = p + pos;
        pos += len;
        return at;
    }
    void need_type(int got, int want) const {
        if (got != want) throw Bad{};
    }
    // an i32 whose varint doesn't fit 32 bits is refused, not cut
    int32_t i32(int type) {
        need_type(type, T_I32);
        const uint64_t v = varint();
        if (v > 0xFFFFFFFFu) throw Bad{};
        return static_cast<int32_t>(unzigzag(v));
    }
    int8_t i8(int type) {
        need_type(type, T_I8);
        return static_cast<int8_t>(u8());
    }
    int64_t i64(int type) {
        need_type(type, T_I64);
        return zigzag();
    }

    // A struct's fields: `on(id, type)` returns true when it consumed the
    // field's value; anything else is skipped by its wire type. A field id
    // given twice in one struct is refused, in every struct (no writer repeats
    // one): libcudf would keep the last value of a scalar, merge a struct or a
    // list of structs into the one already read and replace an optional list,
    // and none of that is modelled here.
    template <class F>
    void fields(int depth, F&& on) {
        if (depth > kMaxDepth) throw Bad{};
        int last = 0;
        uint64_t seen = 0;               // ids 0-63: every field of the format
        std::vector<uint64_t> seen_hi;   // the rest, as a bitset made on first use
        for (;;) {
            const uint8_t b = u8();
            if (b == 0) return;
            const int type = b & 0x0F;
            const int delta = b >> 4;
            int id;
            if (delta != 0) {
                id = last + delta;
                if (id > 32767) throw Bad{};  // thrift field ids are i16
            } else {
                const int64_t z = zigzag();
                if (z < 0 || z > 32767) throw Bad{};
                id = static_cast<int>(z);
            }
            last = id;
            if (id < 64) {
                const uint64_t bit = uint64_t(1) << id;
                if (seen & bit) throw Bad{};
                seen |= bit;
            } else {
                if (seen_hi.empty()) seen_hi.assign(32768 / 64, 0);
                uint64_t& w = seen_hi[static_cast<size_t>(id) / 64];
                const uint64_t bit = uint64_t(1) << (id % 64);
                if (w & bit) throw Bad{};
                w |= bit;
            }
            if (!on(id, type)) skip(type, depth);
        }
    }

    // Header of a list/set: the element type and count, the count already
    // checked against the bytes left.
    size_t list_header(int& elem_type) {
        const uint8_t b = u8();
        elem_type = b & 0x0F;
        uint64_t size = b >> 4;
        if (size == 15) size = varint();
        if (size > left()) throw Bad{};
        return static_cast<size_t>(size);
    }

    // A value inside a list or map: a bool takes a byte there.
    void skip_element(int type, int depth) {
        if (type == T_TRUE || type == T_FALSE) {
            u8();
        } else {
            skip(type, depth);
        }
    }

    void skip(int type, int depth) {
        if (depth > kMaxDepth) throw Bad{};
        switch (type) {
        case T_TRUE:
        case T_FALSE:
            return;
        case T_I8:
            u8();
            return;
        case T_I16:
        case T_I32:
        case T_I64:
            varint();
            return;
        case T_DOUBLE:
            if (left() < 8) throw Bad{};
            pos += 8;
            return;
        case T_BINARY: {
            size_t len;
            binary(len);
            return;
        }
        case T_LIST:
        case T_SET: {
            int et;
            const size_t size = list_header(et);
            for (size_t i = 0; i < size; ++i) skip_element(et, depth + 1);
            return;
        }
        case T_MAP: {
            const uint64_t size = varint();
            if (size == 0) return;
            if (size > left()) throw Bad{};
            const uint8_t kv = u8();
            for (uint64_t i = 0; i < size; ++i) {
                skip_element(kv >> 4, depth + 1);
                skip_element(kv & 0x0F, depth + 1);
            }
            return;
        }
        case T_STRUCT:
            fields(depth + 1, [](int, int) { return false; });
            return;
        default:
            throw Bad{};
        }
    }
};

// The physical types an annotation allows, as bits 1 << type; kNoType is one
// no type satisfies.
constexpr unsigned kInt32 = 1u << 1, kInt64 = 1u << 2, kNoType = 1u << 8;

struct Elem {
    int32_t type = -1;        // physical type; absent for a group
    int32_t type_length = 0;
    int32_t num_children = 0;
    std::string name;
    unsigned needs = 0;       // what its annotations ask of the physical type
};

// A ConvertedType that libcudf reads as an integer, date, time or timestamp
// column: the physical type it is stored in, as the format gives it.
unsigned converted_needs(int32_t c) {
    switch (c) {
    case 6:                    // DATE
    case 7:                    // TIME_MILLIS
    case 11: case 12: case 13: // UINT_8, UINT_16, UINT_32
    case 15: case 16: case 17: // INT_8, INT_16, INT_32
        return kInt32;
    case 8:                    // TIME_MICROS
    case 9: case 10:           // TIMESTAMP_MILLIS, TIMESTAMP_MICROS
    case 14: case 18:          // UINT_64, INT_64
        return kInt64;
    default:
        return 0;
    }
}

// Do the annotations of an element agree with its physical type?
bool annotations_fit(const Elem& e) {
    if (e.needs == 0) return true;
    if (e.type < 0 || e.type > 7) return false;
    return (e.needs & ~(1u << e.type)) == 0;
}

// One of the four statistics fields of a chunk.
struct Stat {
    bool present = false;
    size_t len = 0;
    int64_t val = 0;  // the value, sign-extended, when len is 4 or 8
};

int64_t le_signed(const uint8_t* b, size_t len) {
    uint64_t v = 0;
    for (size_t i = 0; i < len; ++i) v |= static_cast<uint64_t>(b[i]) << (8 * i);
    if (len == 4) return static_cast<int32_t>(static_cast<uint32_t>(v));
    return static_cast<int64_t>(v);
}

// Width of a fixed-width physical type's statistic; -1 for none (BOOLEAN,
// BYTE_ARRAY), -2 for a type this reader doesn't know.
int stat_width(const Elem& e) {
    switch (e.type) {
    case 0: return -1;  // BOOLEAN
    case 1: return 4;
    case 2: return 8;
    case 3: return 12;
    case 4: return 4;
    case 5: return 8;
    case 6: return -1;  // BYTE_ARRAY
    case 7: return e.type_length > 0 ? e.type_length : -2;
    default: return -2;
    }
}

class Footer {
public:
    Footer(const uint8_t* buf, size_t n) : r_{buf, n} {}

    FooterVerdict run() {
        FooterVerdict out;
        try {
            parse();
            out.parsed = true;
            for (size_t i = 0; i < leaf_elem_.size(); ++i) {
                if (leaf_top_[i] >= 0 && leaf_bad_[i]) out.untrusted.push_back(elems_[leaf_elem_[i]].name);
                if (leaf_top_[i] >= 0 && elems_[leaf_elem_[i]].type == 6) {
                    out.strings.push_back(StringSizes{elems_[leaf_elem_[i]].name, str_lo_[i], str_hi_[i]});
                }
            }
        } catch (...) {  // Bad, or std::bad_alloc: nothing here is trusted
            out.parsed = false;
            out.untrusted.clear();
            out.strings.clear();
        }
        return out;
    }

private:
    Reader r_;
    std::vector<Elem> elems_;
    std::vector<size_t> parent_;     // schema element -> its parent (the root's is 0)
    std::vector<size_t> leaf_elem_;  // leaf index -> schema element
    std::vector<int> leaf_top_;      // leaf index -> its element when top-level, else -1
    std::vector<char> leaf_bad_;
    std::vector<std::vector<double>> str_lo_, str_hi_;  // leaf -> per row group (#9)
    bool schema_seen_ = false, orders_seen_ = false;
    std::vector<char> order_ok_;
    std::vector<std::pair<const uint8_t*, size_t>> path_;  // the chunk being read's path_in_schema

    void parse() {
        r_.fields(0, [&](int id, int type) {
            switch (id) {
            case 2:
                r_.need_type(type, T_LIST);
                read_schema();
                return true;
            case 4:
                if (!schema_seen_) throw Bad{};
                r_.need_type(type, T_LIST);
                read_row_groups();
                return true;
            case 7:
                r_.need_type(type, T_LIST);
                read_column_orders();
                return true;
            default:
                return false;
            }
        });
        if (!schema_seen_) throw Bad{};
        if (orders_seen_ && order_ok_.size() != leaf_elem_.size()) throw Bad{};
        for (size_t i = 0; i < order_ok_.size(); ++i) {
            if (!order_ok_[i]) leaf_bad_[i] = 1;
        }
    }

    void read_schema() {
        int et;
        const size_t size = r_.list_header(et);
        r_.need_type(et, T_STRUCT);
        if (size == 0 || size > kMaxSchema) throw Bad{};
        elems_.reserve(size);
        for (size_t i = 0; i < size; ++i) elems_.push_back(read_elem());
        schema_seen_ = true;

        // The flat element list is a depth-first tree: the root's children are
        // the top-level columns, a leaf is an element with no children.
        parent_.assign(size, 0);
        std::vector<std::pair<size_t, int64_t>> open;  // element, children still to read
        open.emplace_back(0, elems_[0].num_children);
        size_t pos = 1;
        while (!open.empty()) {
            if (open.back().second == 0) {
                open.pop_back();
                continue;
            }
            if (pos >= elems_.size()) throw Bad{};
            const size_t par = open.back().first;
            --open.back().second;
            parent_[pos] = par;
            if (elems_[pos].num_children > 0) {
                open.emplace_back(pos, elems_[pos].num_children);
            } else {
                leaf_elem_.push_back(pos);
                leaf_top_.push_back(par == 0 ? static_cast<int>(pos) : -1);
            }
            ++pos;
        }
        if (pos != elems_.size()) throw Bad{};
        leaf_bad_.assign(leaf_elem_.size(), 0);
        str_lo_.assign(leaf_elem_.size(), {});
        str_hi_.assign(leaf_elem_.size(), {});
        for (size_t i = 0; i < leaf_elem_.size(); ++i) {
            // (a name the R side couldn't hold as a string: leave nothing trusted)
            const std::string& nm = elems_[leaf_elem_[i]].name;
            if (std::memchr(nm.data(), 0, nm.size()) != nullptr) throw Bad{};
            if (!annotations_fit(elems_[leaf_elem_[i]])) leaf_bad_[i] = 1;
        }
    }

    Elem read_elem() {
        Elem e;
        r_.fields(1, [&](int id, int type) {
            switch (id) {
            case 1: e.type = r_.i32(type); return true;
            case 2: e.type_length = r_.i32(type); return true;
            case 4: {
                r_.need_type(type, T_BINARY);
                size_t len;
                const uint8_t* b = r_.binary(len);
                e.name.assign(reinterpret_cast<const char*>(b), len);
                return true;
            }
            case 5:
                e.num_children = r_.i32(type);
                if (e.num_children < 0) throw Bad{};
                return true;
            case 6:
                e.needs |= converted_needs(r_.i32(type));
                return true;
            case 10:
                r_.need_type(type, T_STRUCT);
                e.needs |= logical_needs();
                return true;
            default:
                return false;
            }
        });
        return e;
    }

    // A LogicalType (a union; libcudf takes the last member given, so each is
    // checked): what its INTEGER, DATE, TIME or TIMESTAMP member asks of the
    // physical type. libcudf picks the column's type from it without looking
    // at the physical type, then casts the statistics to that type: INT64
    // bounds of a column it reads as INT32 or as days are cut to 32 bits.
    unsigned logical_needs() {
        unsigned needs = 0;
        r_.fields(2, [&](int id, int type) {
            switch (id) {
            case 6:  // DATE
                r_.need_type(type, T_STRUCT);
                r_.skip(T_STRUCT, 2);
                needs |= kInt32;
                return true;
            case 7: {  // TIME: MILLIS in INT32, MICROS and NANOS in INT64
                r_.need_type(type, T_STRUCT);
                unsigned units = 0;
                r_.fields(3, [&](int tid, int ttype) {
                    if (tid != 2) return false;  // the unit, a union
                    r_.need_type(ttype, T_STRUCT);
                    r_.fields(4, [&](int uid, int utype) {
                        r_.need_type(utype, T_STRUCT);
                        r_.skip(T_STRUCT, 4);
                        units |= uid < 31 ? 1u << uid : 1u << 31;
                        return true;
                    });
                    return true;
                });
                needs |= units == 2u ? kInt32 : (units != 0 && (units & ~12u) == 0) ? kInt64 : kNoType;
                return true;
            }
            case 8:  // TIMESTAMP
                r_.need_type(type, T_STRUCT);
                r_.skip(T_STRUCT, 2);
                needs |= kInt64;
                return true;
            case 10: {  // INTEGER: bitWidth 8, 16, 32 in INT32, 64 in INT64
                r_.need_type(type, T_STRUCT);
                int bits = 0;
                r_.fields(3, [&](int iid, int itype) {
                    if (iid != 1) return false;
                    bits = r_.i8(itype);
                    return true;
                });
                needs |= (bits == 8 || bits == 16 || bits == 32) ? kInt32 : bits == 64 ? kInt64 : kNoType;
                return true;
            }
            default:
                return false;
            }
        });
        return needs;
    }

    void read_row_groups() {
        int et;
        const size_t size = r_.list_header(et);
        r_.need_type(et, T_STRUCT);
        for (size_t g = 0; g < size; ++g) {
            r_.fields(1, [&](int id, int type) {
                if (id != 1) return false;
                r_.need_type(type, T_LIST);
                int cet;
                const size_t ncol = r_.list_header(cet);
                r_.need_type(cet, T_STRUCT);
                if (ncol != leaf_elem_.size()) throw Bad{};
                for (size_t j = 0; j < ncol; ++j) read_chunk(j);
                return true;
            });
        }
    }

    void read_chunk(size_t leaf) {
        bool has_meta = false;
        int32_t mtype = -1;
        int64_t num_values = 0;  // absent: 0, as in libcudf
        bool has_null_count = false;
        int64_t null_count = 0;
        Stat st[4];  // max, min, max_value, min_value
        // what the memory estimate of a streamed read takes (#9); read leniently:
        // a field of an unexpected wire type is skipped, never a parse failure
        int64_t total_unc = -1, unencoded = -1;
        bool dictionary = false;
        path_.clear();  // path_in_schema
        // (no field here is given twice: fields() refuses that)
        r_.fields(2, [&](int id, int type) {
            if (id != 3) return false;
            r_.need_type(type, T_STRUCT);
            has_meta = true;
            r_.fields(3, [&](int mid, int mtype_wire) {
                switch (mid) {
                case 1:
                    mtype = r_.i32(mtype_wire);
                    return true;
                case 3: {
                    r_.need_type(mtype_wire, T_LIST);
                    int pet;
                    const size_t np = r_.list_header(pet);
                    r_.need_type(pet, T_BINARY);
                    path_.reserve(np);
                    for (size_t k = 0; k < np; ++k) {
                        size_t len;
                        const uint8_t* b = r_.binary(len);
                        path_.emplace_back(b, len);
                    }
                    return true;
                }
                case 5:
                    num_values = r_.i64(mtype_wire);
                    return true;
                case 2: {  // encodings
                    if (mtype_wire != T_LIST) return false;
                    int eet;
                    const size_t ne = r_.list_header(eet);
                    for (size_t k = 0; k < ne; ++k) {
                        if (eet != T_I32) {
                            r_.skip_element(eet, 4);
                            continue;
                        }
                        const int32_t enc = r_.i32(eet);
                        if (enc == 2 || enc == 8) dictionary = true;  // PLAIN_DICTIONARY, RLE_DICTIONARY
                    }
                    return true;
                }
                case 6:  // total_uncompressed_size
                    if (mtype_wire != T_I64) return false;
                    total_unc = r_.i64(mtype_wire);
                    return true;
                case 16:  // size_statistics
                    if (mtype_wire != T_STRUCT) return false;
                    r_.fields(4, [&](int zid, int zwire) {
                        if (zid != 1 || zwire != T_I64) return false;
                        unencoded = r_.i64(zwire);
                        return true;
                    });
                    return true;
                case 12:
                    break;
                default:
                    return false;
                }
                r_.need_type(mtype_wire, T_STRUCT);
                r_.fields(4, [&](int sid, int swire) {
                    int slot;
                    switch (sid) {
                    case 1: slot = 0; break;
                    case 2: slot = 1; break;
                    case 3:
                        null_count = r_.i64(swire);
                        has_null_count = true;
                        return true;
                    case 5: slot = 2; break;
                    case 6: slot = 3; break;
                    default: return false;
                    }
                    r_.need_type(swire, T_BINARY);
                    size_t len;
                    const uint8_t* b = r_.binary(len);
                    st[slot].present = true;
                    st[slot].len = len;
                    if (len == 4 || len == 8) st[slot].val = le_signed(b, len);
                    return true;
                });
                return true;
            });
            return true;
        });

        // libcudf takes the chunk of a column by its path, so a chunk that isn't
        // at its own leaf makes every chunk's statistics belong to a guess
        if (has_meta && !path_is_leaf(leaf, path_)) throw Bad{};
        if (leaf_top_[leaf] >= 0 && elems_[leaf_elem_[leaf]].type == 6) {
            string_chunk(leaf, has_meta && mtype == 6, num_values, has_null_count ? null_count : 0, total_unc,
                         unencoded, dictionary, st);
        }
        if (leaf_top_[leaf] < 0 || leaf_bad_[leaf]) return;  // nested, or already refused
        if (!chunk_ok(elems_[leaf_elem_[leaf]], has_meta, mtype, num_values, has_null_count,
                      null_count, st)) {
            leaf_bad_[leaf] = 1;
        }
    }

    // The characters of a BYTE_ARRAY chunk (#9). The writer's unencoded byte
    // count is exact. Otherwise the footer's uncompressed size less the 4-byte
    // length of each value is what a plain-encoded chunk decodes to, and is a
    // lower bound for a dictionary-encoded one, whose decoded size the footer
    // doesn't hold: its values are guessed at the longer of its min and max.
    void string_chunk(size_t leaf, bool ok, int64_t num_values, int64_t null_count, int64_t total_unc,
                      int64_t unencoded, bool dictionary, const Stat (&st)[4]) {
        double lo = -1, hi = -1;
        if (ok && unencoded >= 0) {
            lo = hi = static_cast<double>(unencoded);
        } else if (ok && total_unc >= 0 && num_values >= 0) {
            lo = std::max(static_cast<double>(total_unc) - 4.0 * static_cast<double>(num_values), 0.0);
            hi = lo;
            if (dictionary) {
                size_t longest = 0;
                bool any = false;
                for (const Stat& s : st) {
                    if (s.present) {
                        any = true;
                        longest = std::max(longest, s.len);
                    }
                }
                const int64_t values = std::max<int64_t>(num_values - std::max<int64_t>(null_count, 0), 0);
                if (any) hi = std::max(lo, static_cast<double>(values) * static_cast<double>(longest));
            }
        }
        str_lo_[leaf].push_back(lo);
        str_hi_[leaf].push_back(hi);
    }

    // Are a top-level chunk's statistics the ones the reader may use? These
    // are all it reads of them for a pushed comparison: the chunk's physical
    // type, the four bounds, the null count and the value count.
    static bool chunk_ok(const Elem& e, bool has_meta, int32_t mtype, int64_t num_values,
                         bool has_null_count, int64_t null_count, const Stat (&st)[4]) {
        if (!has_meta || mtype != e.type) return false;
        const int w = stat_width(e);
        if (w == -2) return false;
        for (const Stat& s : st) {
            if (s.present && w > 0 && s.len != static_cast<size_t>(w)) return false;
        }
        const bool any_bound = st[0].present || st[1].present || st[2].present || st[3].present;
        // The reader takes a chunk whose null count equals its value count for
        // all null, and skips it for any comparison; above the value count it
        // fails the read. So a null count must lie in [0, num_values], and it
        // can't claim all null for a chunk that has a bound, i.e. a value.
        if (has_null_count) {
            if (null_count < 0 || null_count > num_values) return false;
            if (null_count > 0 && null_count == num_values && any_bound) return false;
        }
        // A signed INT32/INT64 is compared as such (an unsigned one is never
        // pushed, so nothing is lost by checking it too). The reader takes each
        // bound on its own, min_value else min and max_value else max (26.10,
        // 26.12); the current pair alone and the deprecated pair alone are
        // checked too, for builds that pair them otherwise. A lower bound above
        // the upper one would make it skip a row group that holds the values
        // asked for.
        if (e.type == 1 || e.type == 2) {
            const auto inverted = [](const Stat& lo, const Stat& hi) {
                return lo.present && hi.present && lo.val > hi.val;
            };
            const Stat& lo = st[3].present ? st[3] : st[1];
            const Stat& hi = st[2].present ? st[2] : st[0];
            if (inverted(lo, hi) || inverted(st[3], st[2]) || inverted(st[1], st[0])) return false;
        }
        return true;
    }

    // Is `path` the full path (root excluded) of the leaf? Costs at most the
    // length of `path`.
    bool path_is_leaf(size_t leaf, const std::vector<std::pair<const uint8_t*, size_t>>& path) const {
        size_t at = leaf_elem_[leaf];
        for (size_t k = path.size(); k > 0; --k) {
            if (at == 0) return false;
            const std::string& nm = elems_[at].name;
            if (nm.size() != path[k - 1].second ||
                (nm.size() > 0 && std::memcmp(nm.data(), path[k - 1].first, nm.size()) != 0)) {
                return false;
            }
            at = parent_[at];
        }
        return at == 0;
    }

    void read_column_orders() {
        int et;
        const size_t size = r_.list_header(et);
        r_.need_type(et, T_STRUCT);
        orders_seen_ = true;
        order_ok_.assign(size, 0);
        for (size_t i = 0; i < size; ++i) {
            // a ColumnOrder is a union; member 1 is TYPE_ORDER, and it must be
            // the only member (libcudf keeps the last one given)
            bool type_order = false, other = false;
            r_.fields(1, [&](int id, int type) {
                if (id != 1) {
                    other = true;
                    return false;
                }
                r_.need_type(type, T_STRUCT);
                r_.fields(2, [](int, int) { return false; });
                type_order = true;
                return true;
            });
            order_ok_[i] = type_order && !other;
        }
    }
};

}  // namespace

FooterVerdict parquet_footer_verdict(const uint8_t* buf, size_t n) {
    if (buf == nullptr || n == 0) return FooterVerdict{};
    return Footer(buf, n).run();
}

}  // namespace cuplyr

// The columns of a footer whose statistics are untrusted. `footer` is the
// FileMetaData bytes (no length, no magic). Never raises: a footer that does
// not parse is reported by `parsed = FALSE`, and its caller treats every column
// as untrusted.
// [[Rcpp::export]]
Rcpp::List parquet_stats_untrusted(Rcpp::RawVector footer) {
    cuplyr::FooterVerdict v = cuplyr::parquet_footer_verdict(
        footer.size() == 0 ? nullptr : reinterpret_cast<const uint8_t*>(RAW(footer)),
        static_cast<size_t>(footer.size()));
    // (no name here has a NUL byte: the pass refuses such a footer)
    Rcpp::CharacterVector cols(v.untrusted.size());
    for (size_t i = 0; i < v.untrusted.size(); ++i) {
        SET_STRING_ELT(cols, i, cuplyr::r_mk_utf8_char(v.untrusted[i].data(), static_cast<int>(v.untrusted[i].size())));
    }
    return Rcpp::List::create(Rcpp::_["parsed"] = v.parsed, Rcpp::_["columns"] = cols);
}
