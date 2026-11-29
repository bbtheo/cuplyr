// src/parquet_footer.cpp
//
// The fail-safe footer pass (#33). libcudf's row-group filter trusts the
// min/max statistics of the footer: a fixed-width statistic of the wrong length
// is read past its end (or refused with an error, or on older builds crashes
// the session), and a min above its max skips a row group that holds matching
// rows. This file reads the same footer on its own, in plain C++ with no libcudf
// call, and names the top-level columns whose statistics must not be pushed
// into a read.
//
// The footer is thrift-compact and nothing in it is believed: every read is
// checked against the bytes left, a count is checked against the bytes left
// before anything is allocated from it (every list element, map entry and
// struct takes at least one byte), nesting is capped, a field of a type this
// file doesn't know is skipped by its wire type, and a field whose wire type is
// not the one the Parquet format gives it is a parse failure. A parse failure
// of any kind (a footer cut short included: FileMetaData must end with its stop
// byte) gives `parsed = false`, and the caller treats every column as untrusted.
//
// A top-level column is untrusted when, in any row group, its chunk has no
// meta_data (an encrypted column) or one of another physical type than the
// schema's, one of min/max/min_value/max_value is present with a width its
// physical type doesn't have, a signed INT32/INT64 has a min above its max in
// the same pair, or its column order is not TYPE_ORDER. There is no rule on
// NaN (doubles are never pushed) nor on strings and booleans (no fixed width,
// never pushed). A nested column is never pushable and is ignored.

#include "parquet_footer.hpp"

#include <Rcpp.h>
#include "r_strings.hpp"

#include <cstring>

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
    uint64_t varint() {
        uint64_t v = 0;
        for (int shift = 0; shift < 70; shift += 7) {
            const uint8_t c = u8();
            v |= static_cast<uint64_t>(c & 0x7F) << shift;
            if (!(c & 0x80)) return v;
        }
        throw Bad{};
    }
    int64_t zigzag() {
        const uint64_t v = varint();
        return static_cast<int64_t>(v >> 1) ^ -static_cast<int64_t>(v & 1);
    }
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
    int32_t i32(int type) {
        need_type(type, T_I32);
        return static_cast<int32_t>(zigzag());
    }

    // A struct's fields: `on(id, type)` returns true when it consumed the
    // field's value; anything else is skipped by its wire type.
    template <class F>
    void fields(int depth, F&& on) {
        if (depth > kMaxDepth) throw Bad{};
        int last = 0;
        for (;;) {
            const uint8_t b = u8();
            if (b == 0) return;
            const int type = b & 0x0F;
            const int delta = b >> 4;
            int id;
            if (delta != 0) {
                id = last + delta;
            } else {
                const int64_t z = zigzag();
                if (z < 0 || z > 32767) throw Bad{};
                id = static_cast<int>(z);
            }
            last = id;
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

struct Elem {
    int32_t type = -1;        // physical type; absent for a group
    int32_t type_length = 0;
    int32_t num_children = 0;
    int32_t converted = -1;
    bool is_unsigned = false;
    std::string name;
};

// One of the four statistics fields of a chunk.
struct Stat {
    bool present = false;
    size_t len = 0;
    int64_t val = 0;  // the value, sign-extended, when 1 <= len <= 8 and it is 4 or 8 wide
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
            }
        } catch (...) {  // Bad, or std::bad_alloc: nothing here is trusted
            out.parsed = false;
            out.untrusted.clear();
        }
        return out;
    }

private:
    Reader r_;
    std::vector<Elem> elems_;
    std::vector<size_t> leaf_elem_;  // leaf index -> schema element
    std::vector<int> leaf_top_;      // leaf index -> its element when top-level, else -1
    std::vector<char> leaf_bad_;
    bool schema_seen_ = false, rg_seen_ = false, orders_seen_ = false;
    std::vector<char> order_ok_;

    void parse() {
        r_.fields(0, [&](int id, int type) {
            switch (id) {
            case 2:
                if (schema_seen_) throw Bad{};
                r_.need_type(type, T_LIST);
                read_schema();
                return true;
            case 4:
                if (!schema_seen_ || rg_seen_) throw Bad{};
                r_.need_type(type, T_LIST);
                read_row_groups();
                return true;
            case 7:
                if (orders_seen_) throw Bad{};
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
        const Elem& root = elems_[0];
        size_t pos = 1;
        for (int32_t c = 0; c < root.num_children; ++c) {
            const size_t top = pos;
            int64_t open = 1;
            while (open > 0) {
                if (pos >= elems_.size()) throw Bad{};
                open += elems_[pos].num_children - 1;
                if (elems_[pos].num_children == 0) {
                    leaf_elem_.push_back(pos);
                    leaf_top_.push_back(pos == top ? static_cast<int>(top) : -1);
                }
                ++pos;
            }
        }
        if (pos != elems_.size()) throw Bad{};
        leaf_bad_.assign(leaf_elem_.size(), 0);
        for (size_t i = 0; i < leaf_elem_.size(); ++i) {
            // (a name the R side couldn't hold as a string: leave nothing trusted)
            const std::string& nm = elems_[leaf_elem_[i]].name;
            if (std::memchr(nm.data(), 0, nm.size()) != nullptr) throw Bad{};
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
                e.converted = r_.i32(type);
                if (e.converted >= 11 && e.converted <= 14) e.is_unsigned = true;  // UINT_8..UINT_64
                return true;
            case 10:  // LogicalType, a union: INTEGER is member 10
                r_.need_type(type, T_STRUCT);
                r_.fields(2, [&](int lid, int ltype) {
                    if (lid != 10) return false;
                    r_.need_type(ltype, T_STRUCT);
                    r_.fields(3, [&](int iid, int itype) {
                        if (iid != 2) return false;
                        if (itype != T_TRUE && itype != T_FALSE) throw Bad{};
                        if (itype == T_FALSE) e.is_unsigned = true;  // isSigned = false
                        return true;
                    });
                    return true;
                });
                return true;
            default:
                return false;
            }
        });
        return e;
    }

    void read_row_groups() {
        int et;
        const size_t size = r_.list_header(et);
        r_.need_type(et, T_STRUCT);
        rg_seen_ = true;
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
        Stat st[4];  // max, min, max_value, min_value
        r_.fields(2, [&](int id, int type) {
            if (id != 3) return false;
            r_.need_type(type, T_STRUCT);
            has_meta = true;
            r_.fields(3, [&](int mid, int mtype_wire) {
                if (mid == 1) {
                    mtype = r_.i32(mtype_wire);
                    return true;
                }
                if (mid != 12) return false;
                r_.need_type(mtype_wire, T_STRUCT);
                r_.fields(4, [&](int sid, int swire) {
                    int slot;
                    switch (sid) {
                    case 1: slot = 0; break;
                    case 2: slot = 1; break;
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

        if (leaf_top_[leaf] < 0 || leaf_bad_[leaf]) return;  // nested, or already refused
        const Elem& e = elems_[leaf_elem_[leaf]];
        if (!has_meta || mtype != e.type) {
            leaf_bad_[leaf] = 1;
            return;
        }
        const int w = stat_width(e);
        if (w == -2) {
            leaf_bad_[leaf] = 1;
            return;
        }
        for (const Stat& s : st) {
            if (s.present && w > 0 && s.len != static_cast<size_t>(w)) {
                leaf_bad_[leaf] = 1;
                return;
            }
        }
        // signed integers are compared as such: a min above its max would make
        // the reader skip a row group that holds the values asked for
        if ((e.type == 1 || e.type == 2) && !e.is_unsigned) {
            for (int pair = 0; pair < 2; ++pair) {
                const Stat& mx = st[pair * 2];
                const Stat& mn = st[pair * 2 + 1];
                if (mx.present && mn.present && mn.val > mx.val) {
                    leaf_bad_[leaf] = 1;
                    return;
                }
            }
        }
    }

    void read_column_orders() {
        int et;
        const size_t size = r_.list_header(et);
        r_.need_type(et, T_STRUCT);
        orders_seen_ = true;
        order_ok_.assign(size, 0);
        for (size_t i = 0; i < size; ++i) {
            // a ColumnOrder is a union; member 1 is TYPE_ORDER
            r_.fields(1, [&](int id, int type) {
                if (id != 1) return false;
                r_.need_type(type, T_STRUCT);
                r_.fields(2, [](int, int) { return false; });
                order_ok_[i] = 1;
                return true;
            });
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
