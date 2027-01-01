// The fail-safe footer pass. libcudf's row-group filter trusts the statistics of
// the footer: a fixed-width statistic of the wrong length is read past its end (or
// refused with an error, or crashes the session), a min above its max or a null
// count equal to the chunk's value count (taken for "all null") skips a row group
// that holds matching rows, and a null count above it fails the read. This file
// reads the same footer on its own, in plain C++ with no libcudf call, and names
// the top-level columns whose statistics must not be pushed into a read.
//
// Nothing in the footer (thrift-compact) is believed: every read is checked against
// the bytes left, a count too before anything is allocated from it (every element
// takes at least one byte), nesting is capped, an over-long varint is refused rather
// than cut, and so are a field of another wire type than the format gives it and a
// field id given twice in one struct (libcudf keeps the last value of a scalar, merges
// a struct or a list of structs into the one it already read and replaces an optional
// list; none of that is modelled here, and no writer repeats a field). Any parse
// failure gives `parsed = false`, and the caller treats every column as untrusted.
//
// For a pushed comparison libcudf reads the schema (the column and its LogicalType or
// ConvertedType, which decide the type the bounds are cast to) and, from each row
// group's chunk found by path_in_schema, the physical type, num_values and the
// Statistics' min_value, max_value, deprecated min and max, and null_count. (For `==`
// also the chunk's Bloom filter, which this pass does not check.) So:
//   - a chunk whose path is not that of the leaf it sits at: the footer is unparsed;
//   - a column is untrusted when its annotations ask for another physical type than
//     its own (INT64 bounds of a column read as INT32 would be cut), when its column
//     order is not TYPE_ORDER alone, or when one of its chunks fails chunk_ok().
// There is no rule on NaN, string or boolean bounds: such columns are never pushed,
// and neither is a nested one, which is ignored.
//
// The same walk also gives what a read needs of the footer (facts(): names, the types libcudf's
// reader gives, rows, row groups, key-values, the page index's place), so opening a file takes
// one walk and no libcudf call. It claims a file only when every rule it has applies; anything
// else (nested columns, an annotation or wire type it has no rule for, row counts that
// disagree) leaves `known` false and libcudf decides. It never reads the page index itself.
//
// Statistics that are consistent but false can't be seen from the footer: a bound that
// isn't the chunk's real min or max, or a null count equal to num_values on a chunk that
// has no bounds but does hold values.

#include "parquet_footer.hpp"

#include <Rcpp.h>
#include "arrow_schema.hpp"
#include "io_common.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cuplyr {
namespace {

struct Bad {};  // any malformed byte: unwinds to parquet_footer_verdict()

constexpr int kMaxDepth = 32;
constexpr size_t kMaxSchema = size_t(1) << 20;  // elements; far past any real table
constexpr size_t kMaxPath = 1024;                // a chunk's path_in_schema: nesting levels
constexpr int64_t kMaxRows = int64_t(1) << 56;   // rows of a file the walk answers for

// thrift compact wire types
enum : int { T_TRUE = 1, T_FALSE = 2, T_I8 = 3, T_I16 = 4, T_I32 = 5, T_I64 = 6,
             T_DOUBLE = 7, T_BINARY = 8, T_LIST = 9, T_SET = 10, T_MAP = 11, T_STRUCT = 12 };

struct Reader {
    const uint8_t* p;
    size_t n;
    size_t pos = 0;
    // false once something was skipped that libcudf's parse skips by another rule: it takes a
    // map and the booleans of a list for no bytes, and gives up at a depth of 10
    bool skips_alike = true;

    size_t left() const { return n - pos; }
    uint8_t u8() {
        if (pos >= n) throw Bad{};
        return p[pos++];
    }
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

    // A struct's fields: `on(id, type)` returns true when it consumed the field's
    // value; anything else is skipped by its wire type.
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

    // Header of a list/set: the element type and count.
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
            skips_alike = false;
            u8();
        } else {
            skip(type, depth);
        }
    }

    void skip(int type, int depth) {
        if (depth > kMaxDepth) throw Bad{};
        if (type == T_MAP || depth > 9) skips_alike = false;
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
    int32_t repetition = 0;   // REQUIRED 0, OPTIONAL 1, REPEATED 2
    int32_t converted = -1;   // ConvertedType; -1: none
    int logical = 0;          // the LogicalType member's id; 0: none, -1: several or an unknown one
    int unit = 0;             // its time unit: MILLIS 1, MICROS 2, NANOS 3
    int bits = 0;             // INTEGER: the width ...
    bool is_signed = false;   // ... and the sign
    std::string name;
    unsigned needs = 0;       // what its annotations ask of the physical type
};

// The libcudf type its reader gives a flat column (`to_type_id()` in libcudf's
// reader_impl_helpers.cpp, the same in 26.02 and 26.10), or nullptr for anything not
// listed here: then libcudf is asked. An annotation of the new kind wins over a
// ConvertedType. `plain_i64` is set for an INT64 with no annotation, which is a
// duration when ARROW:schema says so.
const char* leaf_type(const Elem& e, bool& plain_i64) {
    if (e.num_children != 0 || e.repetition < 0 || e.repetition > 1 || e.logical < 0) return nullptr;
    enum { NONE, STR, DEC, DATE, TS, INT } kind = NONE;
    int unit = e.unit, bits = e.bits;
    bool sgn = e.is_signed;
    if (e.logical != 0) {
        switch (e.logical) {
        case 1: kind = STR; break;
        case 5: kind = DEC; break;
        case 6: kind = DATE; break;
        case 8: kind = TS; break;
        case 10: kind = INT; break;
        default: return nullptr;
        }
    } else if (e.converted != -1) {
        switch (e.converted) {
        case 0: kind = STR; break;
        case 5: kind = DEC; break;
        case 6: kind = DATE; break;
        case 9: kind = TS; unit = 1; break;
        case 10: kind = TS; unit = 2; break;
        case 11: case 12: case 13: case 14: kind = INT; bits = 8 << (e.converted - 11); sgn = false; break;
        case 15: case 16: case 17: case 18: kind = INT; bits = 8 << (e.converted - 15); sgn = true; break;
        default: return nullptr;
        }
    }
    switch (e.type) {
    case 0: return kind == NONE ? "BOOL8" : nullptr;
    case 1:
        if (kind == NONE) return "INT32";
        if (kind == DATE) return "TIMESTAMP_DAYS";
        if (kind == DEC) return "DECIMAL32";
        if (kind == INT && bits == 8) return sgn ? "INT8" : "UINT8";
        if (kind == INT && bits == 16) return sgn ? "INT16" : "UINT16";
        if (kind == INT && bits == 32) return sgn ? "INT32" : "UINT32";
        return nullptr;
    case 2:
        if (kind == NONE) {
            plain_i64 = true;
            return "INT64";
        }
        if (kind == DEC) return "DECIMAL64";
        if (kind == INT && bits == 64) return sgn ? "INT64" : "UINT64";
        if (kind == TS && unit == 1) return "TIMESTAMP_MILLISECONDS";
        if (kind == TS && unit == 2) return "TIMESTAMP_MICROSECONDS";
        if (kind == TS && unit == 3) return "TIMESTAMP_NANOSECONDS";
        return nullptr;
    case 3: return kind == NONE ? "TIMESTAMP_NANOSECONDS" : nullptr;
    case 4: return kind == NONE ? "FLOAT32" : nullptr;
    case 5: return kind == NONE ? "FLOAT64" : nullptr;
    case 6: return kind == NONE || kind == STR ? "STRING" : nullptr;
    case 7:
        if (kind == DEC && e.type_length > 0 && e.type_length <= 16) {
            return e.type_length <= 4 ? "DECIMAL32" : e.type_length <= 8 ? "DECIMAL64" : "DECIMAL128";
        }
        return nullptr;
    default: return nullptr;
    }
}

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
    Footer(const uint8_t* buf, size_t n, FooterPlaces* places = nullptr) : r_{buf, n}, places_(places) {}

    // What the footer says of the table, for a file whose flat columns all have a type
    // leaf_type() knows; else `known` is false and libcudf has to be asked. Call after run().
    void facts(FooterInfo& out, uint64_t file_size) {
        out.known = false;
        if (!sure_ || !r_.skips_alike || !out.verdict.parsed || !num_rows_seen_ || leaf_elem_.empty()) return;
        if (num_rows_ < 0 || rg_rows_ != num_rows_ || !index_fits(file_size)) return;
        bool plain_i64 = false;
        for (size_t i = 0; i < leaf_elem_.size(); ++i) {
            const char* t = leaf_top_[i] >= 0 ? leaf_type(elems_[leaf_elem_[i]], plain_i64) : nullptr;
            if (t == nullptr) return;
            out.names.push_back(elems_[leaf_elem_[i]].name);
            out.types.emplace_back(t);
        }
        bool arrow_seen = false;
        std::unordered_set<std::string> have;  // the keys kept so far
        for (auto& kv : kv_) {
            const bool arrow = kv.first == "ARROW:schema";
            arrow_seen = arrow_seen || arrow;
            if (!arrow && kv.first.rfind("cuplyr.", 0) != 0) continue;
            if (has_nul(kv.first)) return;
            if (!have.insert(kv.first).second) return;  // (given twice)
            if (arrow) {
                if (plain_i64 && !arrow_schema_has_no_duration(kv.second)) return;
                if (kv.second.empty() || !all_base64(kv.second)) continue;
            }
            out.kv.push_back(std::move(kv));
        }
        // (gpu_parquet_probe() searches the bytes for the key; found anywhere else, it decides)
        if (!arrow_seen && ::memmem(r_.p, r_.n, "ARROW:schema", 12) != nullptr) return;
        out.nrow = static_cast<double>(num_rows_);
        out.row_groups = static_cast<int>(row_groups_);
        out.index_from = std::min(index_[0].from, index_[1].from);
        out.index_to = std::max(index_[0].to, index_[1].to);
        if (out.index_to == 0) out.index_from = 0;
        out.known = true;
    }

    FooterVerdict run() {
        FooterVerdict out;
        try {
            parse();
            out.parsed = true;
            for (size_t i = 0; i < leaf_elem_.size(); ++i) {
                if (leaf_top_[i] >= 0 && leaf_bad_[i]) out.untrusted.push_back(elems_[leaf_elem_[i]].name);
            }
        } catch (...) {  // Bad, or std::bad_alloc: nothing here is trusted
            out.parsed = false;
            out.untrusted.clear();
        }
        return out;
    }

private:
    Reader r_;
    FooterPlaces* places_;           // null: nobody asks for them
    std::vector<Elem> elems_;
    std::vector<size_t> parent_;     // schema element -> its parent (the root's is 0)
    std::vector<size_t> leaf_elem_;  // leaf index -> schema element
    std::vector<int> leaf_top_;      // leaf index -> its element when top-level, else -1
    std::vector<char> leaf_bad_;
    bool schema_seen_ = false, orders_seen_ = false;
    std::vector<char> order_ok_;
    std::vector<std::pair<const uint8_t*, size_t>> path_;  // the chunk being read's path_in_schema
    // For facts(). `sure_` turns false at anything libcudf's own parse would refuse or
    // read otherwise and the verdict does not care about.
    bool sure_ = true, num_rows_seen_ = false;
    int64_t num_rows_ = 0, rg_rows_ = 0;
    uint64_t row_groups_ = 0;
    int64_t last_data_page_ = 0;
    // The offset indexes and the column indexes of the chunks, each kind in one piece.
    struct Index { uint64_t from = UINT64_MAX, to = 0; bool packed = true; } index_[2];

    // libcudf parses the page index of a file with strings when it opens it, from where the
    // footer says it is and without a check. Is it where writers put it: after the pages, the
    // column indexes of all chunks in order, then the offset indexes, then the footer, with no
    // gap? (Else libcudf is asked, which may refuse the file.)
    bool index_fits(uint64_t file_size) const {
        bool strings = false;
        for (const Elem& e : elems_) strings = strings || (e.num_children == 0 && e.type == 6);
        const Index &oi = index_[0], &ci = index_[1];
        if (!strings || (oi.to == 0 && ci.to == 0)) return true;
        return oi.packed && ci.packed && std::max(oi.to, ci.to) + r_.n + 8 == file_size &&
               (oi.to == 0 || ci.to == 0 || ci.to == oi.from) &&
               std::min(oi.from, ci.from) > static_cast<uint64_t>(last_data_page_);
    }
    std::vector<std::pair<std::string, std::string>> kv_;

    // A field this pass skips must still have the wire type the format gives it.
    bool skip_as(int got, int want) {
        if (got != want) sure_ = false;
        return false;
    }
    bool skip_bool(int got) {
        if (got != T_TRUE && got != T_FALSE) sure_ = false;
        return false;
    }
    // The same for a list of plain values, or of structs whose fields `f(id, type)` checks.
    bool skip_values(int type, int want, int depth) {
        if (type != T_LIST) return skip_as(type, T_LIST);
        int et;
        const size_t n = r_.list_header(et);
        if (et != want) sure_ = false;
        for (size_t i = 0; i < n; ++i) r_.skip_element(et, depth);
        return true;
    }
    template <class F>
    bool skip_structs(int type, int depth, F&& f) {
        if (type != T_LIST) return skip_as(type, T_LIST);
        int et;
        const size_t n = r_.list_header(et);
        if (et != T_STRUCT) sure_ = false;
        for (size_t i = 0; i < n; ++i) {
            if (et == T_STRUCT) r_.fields(depth, f);
            else r_.skip_element(et, depth);
        }
        return true;
    }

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
            case 1: return skip_as(type, T_I32);
            case 3:
                if (type != T_I64) return skip_as(type, T_I64);
                num_rows_ = r_.i64(type);
                num_rows_seen_ = true;
                return true;
            case 5:
                if (type != T_LIST) return skip_as(type, T_LIST);
                read_key_values();
                return true;
            case 6: return skip_as(type, T_BINARY);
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

    // Only the key-values R reads are kept (ARROW:schema and cuplyr.*): a footer may hold
    // millions of others, and each copy would cost memory the file's size doesn't pay for.
    static bool wanted_key(const uint8_t* k, size_t n) {
        return n >= 7 && (std::memcmp(k, "cuplyr.", 7) == 0 ||
                          (n == 12 && std::memcmp(k, "ARROW:schema", 12) == 0));
    }

    void read_key_values() {
        int et;
        const size_t size = r_.list_header(et);
        if (et != T_STRUCT) {
            sure_ = false;
            for (size_t i = 0; i < size; ++i) r_.skip_element(et, 1);
            return;
        }
        for (size_t i = 0; i < size; ++i) {
            const uint8_t *k = nullptr, *v = nullptr;
            size_t klen = 0, vlen = 0;
            r_.fields(1, [&](int id, int type) {
                if (id != 1 && id != 2) return false;
                if (type != T_BINARY) return skip_as(type, T_BINARY);
                if (id == 1) k = r_.binary(klen);
                else v = r_.binary(vlen);
                return true;
            });
            if (k != nullptr && wanted_key(k, klen)) {
                kv_.emplace_back(std::string(reinterpret_cast<const char*>(k), klen),
                                 v != nullptr ? std::string(reinterpret_cast<const char*>(v), vlen) : std::string());
            }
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
        for (size_t i = 0; i < leaf_elem_.size(); ++i) {
            // (a name the R side couldn't hold as a string: leave nothing trusted)
            const std::string& nm = elems_[leaf_elem_[i]].name;
            if (has_nul(nm)) throw Bad{};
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
            case 3:
                if (type != T_I32) return skip_as(type, T_I32);
                e.repetition = r_.i32(type);
                return true;
            case 6:
                e.converted = r_.i32(type);
                e.needs |= converted_needs(e.converted);
                return true;
            case 7: case 8: case 9: return skip_as(type, T_I32);
            case 10:
                r_.need_type(type, T_STRUCT);
                e.needs |= logical_needs(e);
                return true;
            default:
                return false;
            }
        });
        return e;
    }

    // A LogicalType (a union; libcudf takes the last member given, so each is
    // checked): what its INTEGER, DATE, TIME or TIMESTAMP member asks of the
    // physical type.
    // Also what leaf_type() reads: the member, its unit, its width and sign.
    unsigned logical_needs(Elem& e) {
        unsigned needs = 0;
        e.logical = -1;
        int members = 0;
        r_.fields(2, [&](int id, int type) {
            e.logical = ++members == 1 ? id : -1;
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
                r_.fields(3, [&](int tid, int ttype) {
                    if (tid == 1) return skip_bool(ttype);
                    if (tid != 2) return false;
                    if (ttype != T_STRUCT) return skip_as(ttype, T_STRUCT);
                    int units = 0;
                    r_.fields(4, [&](int uid, int utype) {
                        e.unit = ++units == 1 ? uid : -1;
                        return skip_as(utype, T_STRUCT);
                    });
                    return true;
                });
                needs |= kInt64;
                return true;
            case 5:  // DECIMAL: scale, precision
                if (type != T_STRUCT) return skip_as(type, T_STRUCT);
                r_.fields(3, [&](int did, int dtype) { return did <= 2 ? skip_as(dtype, T_I32) : false; });
                return true;
            case 10: {  // INTEGER: bitWidth 8, 16, 32 in INT32, 64 in INT64
                r_.need_type(type, T_STRUCT);
                int bits = 0;
                r_.fields(3, [&](int iid, int itype) {
                    if (iid == 2) {
                        e.is_signed = itype == T_TRUE;
                        return skip_bool(itype);
                    }
                    if (iid != 1) return false;
                    bits = r_.i8(itype);
                    return true;
                });
                e.bits = bits;
                needs |= (bits == 8 || bits == 16 || bits == 32) ? kInt32 : bits == 64 ? kInt64 : kNoType;
                return true;
            }
            default:
                return skip_as(type, T_STRUCT);
            }
        });
        return needs;
    }

    void read_row_groups() {
        int et;
        const size_t size = r_.list_header(et);
        r_.need_type(et, T_STRUCT);
        for (size_t g = 0; g < size; ++g) {
            bool has_columns = false, has_rows = false;
            r_.fields(1, [&](int id, int type) {
                switch (id) {
                case 1: break;
                case 2: case 5: case 6: return skip_as(type, T_I64);
                case 3: {
                    if (type != T_I64) return skip_as(type, T_I64);
                    const int64_t n = r_.i64(type);
                    // (no addition that could overflow: past the limit the answer is "not sure")
                    if (n < 0 || n > kMaxRows || rg_rows_ > kMaxRows - n) sure_ = false;
                    else rg_rows_ += n;
                    if (places_) places_->rows.push_back(n);
                    has_rows = true;
                    return true;
                }
                case 4:
                    return skip_structs(type, 2, [&](int sid, int stype) {
                        return sid == 1 ? skip_as(stype, T_I32) : sid <= 3 ? skip_bool(stype) : false;
                    });
                case 7: return skip_as(type, T_I16);
                default: return false;
                }
                has_columns = true;
                r_.need_type(type, T_LIST);
                int cet;
                const size_t ncol = r_.list_header(cet);
                r_.need_type(cet, T_STRUCT);
                if (ncol != leaf_elem_.size()) throw Bad{};
                for (size_t j = 0; j < ncol; ++j) read_chunk(j);
                return true;
            });
            if (!has_columns || !has_rows) sure_ = false;
        }
        row_groups_ = size;
    }

    void read_chunk(size_t leaf) {
        bool has_meta = false;
        int32_t mtype = -1;
        int64_t num_values = 0;  // absent: 0, as in libcudf
        bool has_null_count = false;
        int64_t null_count = 0;
        Stat st[4];  // max, min, max_value, min_value
        path_.clear();
        int64_t at[2] = {0, 0}, len[2] = {0, 0};  // the offset index and the column index
        size_t elsewhere = 0;                     // the length of the path of another file
        FooterChunk place;
        int64_t dict_at = 0;
        int64_t page_type = -1;
        const auto number = [&](int wire, int64_t& v) {
            if (wire != T_I64) return skip_as(wire, T_I64);
            v = r_.i64(wire);
            return true;
        };
        r_.fields(2, [&](int id, int type) {
            switch (id) {
            case 3: break;
            case 1:
                if (type != T_BINARY) return skip_as(type, T_BINARY);
                r_.binary(elsewhere);
                return true;
            case 2: return skip_as(type, T_I64);
            case 4: case 6:
                if (type != T_I64) return skip_as(type, T_I64);
                at[id == 6] = r_.i64(type);
                return true;
            case 5: case 7:
                if (type != T_I32) return skip_as(type, T_I32);
                len[id == 7] = r_.i32(type);
                return true;
            default: return false;
            }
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
                    if (np > kMaxPath) throw Bad{};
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
                case 12:
                    break;
                case 2:
                    return skip_values(mtype_wire, T_I32, 4);
                case 4:
                    if (mtype_wire != T_I32) return skip_as(mtype_wire, T_I32);
                    place.codec = r_.zigzag();
                    return true;
                case 15: return skip_as(mtype_wire, T_I32);
                case 6: return number(mtype_wire, place.unc);
                case 7: return number(mtype_wire, place.len);
                case 11: return number(mtype_wire, dict_at);
                case 10: case 14: return skip_as(mtype_wire, T_I64);
                case 9:
                    if (!number(mtype_wire, place.data_at)) return false;
                    last_data_page_ = std::max(last_data_page_, place.data_at);
                    return true;
                case 13:
                    return skip_structs(mtype_wire, 4, [&](int pid, int ptype) {
                        if (pid > 3) return false;
                        if (ptype != T_I32) return skip_as(ptype, T_I32);
                        const int64_t v = r_.zigzag();
                        if (pid == 1) page_type = v;
                        // (0 and 3: data pages; the type comes first)
                        else if (pid == 3 && (page_type == 0 || page_type == 3) && v > 0 && place.pages + v <= INT32_MAX) place.pages += v;
                        return true;
                    });
                case 16:
                    if (mtype_wire != T_STRUCT) return skip_as(mtype_wire, T_STRUCT);
                    r_.fields(4, [&](int zid, int ztype) {
                        if (zid == 1) return skip_as(ztype, T_I64);
                        return zid <= 3 ? skip_values(ztype, T_I64, 5) : false;
                    });
                    return true;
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
                    case 4: return skip_as(swire, T_I64);
                    case 7: case 8: return skip_bool(swire);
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

        if (places_) {
            place.values = num_values, place.type = mtype;
            place.optional = elems_[leaf_elem_[leaf]].repetition == 1;
            place.at = dict_at == 0 ? place.data_at : std::min(place.data_at, dict_at);
            place.here = has_meta && elsewhere == 0 && place.at >= 4 && place.len > 0 && place.unc > 0 && place.codec >= 0 && place.codec <= 7 &&
                         (dict_at == 0 || dict_at == place.at) && place.data_at - place.at < place.len;
            places_->chunks.push_back(place);
        }

        // libcudf takes the chunk of a column by its path, so a chunk that isn't
        // at its own leaf makes every chunk's statistics belong to a guess
        if (has_meta && !path_is_leaf(leaf, path_)) throw Bad{};
        if (!has_meta || path_.empty()) sure_ = false;
        for (int k = 0; k < 2; ++k) {
            if (at[k] < 0 || len[k] < 0) sure_ = false;
            if (at[k] <= 0 || len[k] <= 0) continue;
            Index& x = index_[k];
            const uint64_t from = static_cast<uint64_t>(at[k]);
            x.packed = x.packed && (x.to == 0 || x.to == from);
            x.from = std::min(x.from, from);
            x.to = std::max(x.to, from + static_cast<uint64_t>(len[k]));
        }
        if (leaf_top_[leaf] < 0 || leaf_bad_[leaf]) return;  // nested, or already refused
        if (!chunk_ok(elems_[leaf_elem_[leaf]], has_meta, mtype, num_values, has_null_count,
                      null_count, st)) {
            leaf_bad_[leaf] = 1;
        }
    }

    // Are a top-level chunk's statistics the ones the reader may use? A chunk with no
    // meta_data is an encrypted column.
    static bool chunk_ok(const Elem& e, bool has_meta, int32_t mtype, int64_t num_values,
                         bool has_null_count, int64_t null_count, const Stat (&st)[4]) {
        if (!has_meta || mtype != e.type) return false;
        const int w = stat_width(e);
        if (w == -2) return false;
        for (const Stat& s : st) {
            if (s.present && w > 0 && s.len != static_cast<size_t>(w)) return false;
        }
        const bool any_bound = st[0].present || st[1].present || st[2].present || st[3].present;
        // a null count can't claim all null for a chunk that has a bound, i.e. a value
        if (has_null_count) {
            if (null_count < 0 || null_count > num_values) return false;
            if (null_count > 0 && null_count == num_values && any_bound) return false;
        }
        // A lower bound above the upper one. An unsigned column is never pushed, so the
        // signed check costs it nothing. The reader takes each bound on its own,
        // min_value else min and max_value else max; the current pair alone and the
        // deprecated pair alone are checked too, for builds that pair them otherwise.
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

bool read_footer_bytes(const std::string& path, std::string& buf) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    const std::streamoff size = f.tellg();
    if (size < 12) return false;
    unsigned char tail[8];
    f.seekg(size - 8);
    f.read(reinterpret_cast<char*>(tail), 8);
    if (!f || std::memcmp(tail + 4, "PAR1", 4) != 0) return false;
    const uint64_t flen = static_cast<uint64_t>(tail[0]) | (static_cast<uint64_t>(tail[1]) << 8) |
                          (static_cast<uint64_t>(tail[2]) << 16) | (static_cast<uint64_t>(tail[3]) << 24);
    if (flen == 0 || flen > static_cast<uint64_t>(size) - 8 || flen > (256u << 20)) return false;
    buf.assign(flen, '\0');
    f.seekg(size - 8 - static_cast<std::streamoff>(flen));
    f.read(&buf[0], static_cast<std::streamsize>(flen));
    return static_cast<bool>(f);
}

FooterVerdict parquet_footer_verdict(const uint8_t* buf, size_t n) {
    if (buf == nullptr || n == 0) return FooterVerdict{};
    return Footer(buf, n).run();
}

namespace {
FooterInfo footer_info(const uint8_t* buf, size_t n, uint64_t file_size, FooterPlaces* places) {
    FooterInfo out;
    if (buf == nullptr || n == 0) return out;
    Footer f(buf, n, places);
    out.verdict = f.run();
    try {
        f.facts(out, file_size);
    } catch (...) {  // std::bad_alloc
        out.known = false;
    }
    return out;
}

bool read_at(int fd, char* to, size_t n, uint64_t at) {
    while (n > 0) {
        const ssize_t got = ::pread(fd, to, n, static_cast<off_t>(at));
        if (got <= 0) return false;
        to += got; n -= static_cast<size_t>(got); at += static_cast<uint64_t>(got);
    }
    return true;
}

// The footer's bytes: from the last 4 KB (which hold the whole footer of a table of few
// columns and row groups), else a second read of the rest. The length the file gives is
// held to the file's size and to kMaxWalkedFooter, so nothing larger than either is allocated;
// a longer footer is left to libcudf.
bool read_footer_at(int fd, uint64_t size, std::string& buf, size_t& len_out) {
    const size_t tail = static_cast<size_t>(std::min<uint64_t>(size, 4096));
    char head[4];
    buf.assign(tail, '\0');
    if (!read_at(fd, &buf[0], tail, size - tail) || std::memcmp(&buf[tail - 4], "PAR1", 4) != 0 ||
        !read_at(fd, head, 4, 0) || std::memcmp(head, "PAR1", 4) != 0) {
        return false;
    }
    const auto* e = reinterpret_cast<const unsigned char*>(&buf[tail - 8]);
    const uint64_t len = uint64_t(e[0]) | uint64_t(e[1]) << 8 | uint64_t(e[2]) << 16 | uint64_t(e[3]) << 24;
    if (len == 0 || len > size - 12 || len > kMaxWalkedFooter) return false;
    len_out = static_cast<size_t>(len);
    if (len + 8 <= tail) {
        buf.erase(0, tail - 8 - len_out);  // the footer first, then its 8 closing bytes
        return true;
    }
    const size_t have = tail - 8, miss = len_out - have;
    std::string all(len_out, '\0');
    std::memcpy(&all[miss], buf.data(), have);
    if (!read_at(fd, &all[0], miss, size - 8 - len)) return false;
    buf.swap(all);
    return true;
}
}  // namespace

FooterInfo parquet_footer_info(const uint8_t* buf, size_t n, uint64_t file_size) {
    return footer_info(buf, n, file_size, nullptr);
}

ParquetCounts& parquet_counts() {
    static ParquetCounts c;
    return c;
}

namespace {
// Of a longer footer the bytes aren't kept (WalkedFooter), so that a check of many files doesn't hold much memory.
constexpr size_t kMostKept = size_t(1) << 20;

// Reads the footer of `path` into `buf` and calls `use(buf, len, size)`. False: `path` is no regular file. Nothing thrown.
template <typename F>
bool with_footer(const std::string& path, F&& use) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    bool regular = false;
    try {
        struct stat st;
        if (::fstat(fd, &st) == 0 && S_ISREG(st.st_mode)) {
            regular = true;
            std::string buf;
            size_t len = 0;
            const auto size = static_cast<uint64_t>(st.st_size);
            if (size >= 12 && read_footer_at(fd, size, buf, len)) use(buf, len, size);
        }
    } catch (...) {  // (std::bad_alloc: the walk doesn't know this file)
    }
    ::close(fd);
    return regular;
}

FooterInfo open_footer(const std::string& path, FooterPlaces* places, WalkedFooter* keep) {
    FooterInfo out;
    const bool regular = with_footer(path, [&](std::string& buf, size_t len, uint64_t size) {
        FooterInfo in = footer_info(reinterpret_cast<const uint8_t*>(buf.data()), len, size, places);
        if (!places || keep) parquet_counts().walk.fetch_add(1, std::memory_order_relaxed);
        if (keep) keep->file_size = size;
        if (keep && len <= kMostKept) keep->bytes = std::move(buf);
        out = std::move(in);
    });
    out.regular = regular;
    return out;
}

bool complete(const FooterInfo& in, const FooterPlaces& places) {
    return in.known && places.rows.size() == size_t(in.row_groups) && places.chunks.size() == places.rows.size() * in.names.size();
}
}  // namespace

FooterInfo parquet_open_footer(const std::string& path) { return open_footer(path, nullptr, nullptr); }

FooterInfo parquet_open_footer(const std::string& path, FooterPlaces& places) {
    FooterInfo out = open_footer(path, &places, nullptr);
    out.known = complete(out, places);
    return out;
}

FooterInfo parquet_open_footer(const std::string& path, WalkedFooter& keep) {
    FooterInfo out = open_footer(path, &keep.places, &keep);
    keep.info.known = complete(out, keep.places);
    return out;
}

bool parquet_footer_still(const std::string& path, const WalkedFooter& walked) {
    bool same = false;
    with_footer(path, [&](std::string& buf, size_t len, uint64_t size) {
        if (size != walked.file_size) return;
        if (!walked.bytes.empty()) {
            same = walked.bytes == buf;
            return;
        }
        FooterPlaces places;
        const FooterInfo in = footer_info(reinterpret_cast<const uint8_t*>(buf.data()), len, size, &places);
        same = complete(in, places) && in.nrow == walked.info.nrow && in.names == walked.info.names && in.types == walked.info.types &&
               places == walked.places;
    });
    return same;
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
    return Rcpp::List::create(Rcpp::_["parsed"] = v.parsed, Rcpp::_["columns"] = cuplyr::utf8_strsxp(v.untrusted));
}
