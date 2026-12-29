// The ARROW:schema value of a parquet footer: base64 of an Arrow IPC schema message, a
// flatbuffer. Read without trusting a byte of it.
#ifndef CUPLYR_ARROW_SCHEMA_HPP
#define CUPLYR_ARROW_SCHEMA_HPP

#include <cctype>
#include <cstdint>
#include <string>
#include <vector>

namespace cuplyr {

// Standard base64; whitespace and padding are skipped, anything else fails.
inline bool base64_decode(const std::string& in, std::vector<uint8_t>& out) {
    uint32_t val = 0;
    int bits = -8;
    for (unsigned char c : in) {
        int d;
        if (c >= 'A' && c <= 'Z') d = c - 'A';
        else if (c >= 'a' && c <= 'z') d = c - 'a' + 26;
        else if (c >= '0' && c <= '9') d = c - '0' + 52;
        else if (c == '+') d = 62;
        else if (c == '/') d = 63;
        else if (c == '=' || c == '\n' || c == '\r' || c == ' ') continue;
        else return false;
        val = (val << 6) | static_cast<uint32_t>(d);
        bits += 6;
        if (bits >= 0) {
            out.push_back(static_cast<uint8_t>((val >> bits) & 0xFF));
            bits -= 8;
        }
    }
    return true;
}

// A bounds-checked reader over a flatbuffer. Every accessor says false instead
// of reading outside the buffer; nothing here is trusted.
struct Fb {
    const std::vector<uint8_t>& b;
    bool u8(size_t p, uint8_t& v) const {
        if (p >= b.size()) return false;
        v = b[p];
        return true;
    }
    bool u16(size_t p, uint16_t& v) const {
        if (p > b.size() || b.size() - p < 2) return false;
        v = static_cast<uint16_t>(b[p] | (b[p + 1] << 8));
        return true;
    }
    bool u32(size_t p, uint32_t& v) const {
        if (p > b.size() || b.size() - p < 4) return false;
        v = static_cast<uint32_t>(b[p]) | (static_cast<uint32_t>(b[p + 1]) << 8) |
            (static_cast<uint32_t>(b[p + 2]) << 16) | (static_cast<uint32_t>(b[p + 3]) << 24);
        return true;
    }
    // Position of field `idx` of the table at `t`; false when the field is absent.
    bool field(size_t t, int idx, size_t& pos) const {
        uint32_t soff;
        if (!u32(t, soff)) return false;
        int64_t vt = static_cast<int64_t>(t) - static_cast<int32_t>(soff);
        if (vt < 0) return false;
        uint16_t vt_size;
        if (!u16(static_cast<size_t>(vt), vt_size)) return false;
        if (4 + 2 * (idx + 1) > vt_size) return false;
        uint16_t off;
        if (!u16(static_cast<size_t>(vt) + 4 + 2 * idx, off) || off == 0) return false;
        if (t + off >= b.size()) return false;
        pos = t + off;
        return true;
    }
    // The object an offset field at `p` points to.
    bool indirect(size_t p, size_t& target) const {
        uint32_t off;
        if (!u32(p, off)) return false;
        if (static_cast<uint64_t>(p) + off >= b.size()) return false;
        target = p + off;
        return true;
    }
    bool string(size_t p, std::string& s) const {
        size_t sp;
        uint32_t len;
        if (!indirect(p, sp) || !u32(sp, len)) return false;
        if (sp + 4 > b.size() || len > b.size() - sp - 4) return false;
        s.assign(reinterpret_cast<const char*>(&b[sp + 4]), len);
        return true;
    }
};

inline bool all_base64(const char* at, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const unsigned char c = static_cast<unsigned char>(at[i]);
        if (!(std::isalnum(c) || c == '+' || c == '/' || c == '=')) return false;
    }
    return true;
}
inline bool all_base64(const std::string& v) { return all_base64(v.data(), v.size()); }

// True when the schema can be read and none of its top-level fields is a Duration, the
// one type libcudf takes from it. False: ask libcudf.
inline bool arrow_schema_has_no_duration(const std::string& b64) {
    std::vector<uint8_t> buf;
    if (!base64_decode(b64, buf) || buf.size() < 16) return false;
    Fb fb{buf};
    uint32_t first, n;
    size_t msg, p, schema, fields;
    uint8_t type;
    if (!fb.u32(0, first) || !fb.indirect(first == 0xFFFFFFFFu ? 8 : 4, msg)) return false;
    if (!fb.field(msg, 1, p) || !fb.u8(p, type) || type != 1) return false;
    if (!fb.field(msg, 2, p) || !fb.indirect(p, schema)) return false;
    if (!fb.field(schema, 1, p) || !fb.indirect(p, fields) || !fb.u32(fields, n) || n > buf.size() / 4) return false;
    for (uint32_t i = 0; i < n; ++i) {
        size_t f;
        if (!fb.indirect(fields + 4 + 4 * static_cast<size_t>(i), f)) return false;
        if (!fb.field(f, 2, p) || !fb.u8(p, type)) return false;
        if (type == 18) return false;  // Duration
    }
    return true;
}

}  // namespace cuplyr

#endif  // CUPLYR_ARROW_SCHEMA_HPP
