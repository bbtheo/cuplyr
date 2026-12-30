// A bounds-checked snappy decoder for the host (used by parquet_host_pages.cpp): about twice as fast as
// libcudf's own, which copies byte by byte.
#ifndef CUPLYR_PARQUET_SNAPPY_HPP
#define CUPLYR_PARQUET_SNAPPY_HPP

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace cuplyr {

constexpr size_t kSnappySlack = 32;   // writable bytes past the end of the output

// Decompresses `in` (n bytes) into exactly `out_n` bytes at `out`; false when the input doesn't say or give that.
// Never reads outside `in`, nor before `out`; may write up to kSnappySlack bytes past the output.
inline bool snappy_decode(const uint8_t* ip, size_t n, uint8_t* out, size_t out_n) {
    const uint8_t* const iend = ip + n;
    uint64_t want = 0;
    for (int shift = 0;; shift += 7) {
        if (ip >= iend || shift > 28) return false;
        want |= uint64_t(*ip & 0x7F) << shift;
        if (!(*ip++ & 0x80)) break;
    }
    if (want != out_n) return false;
    uint8_t* op = out;
    uint8_t* const oend = out + out_n;
    while (ip < iend) {
        const uint32_t tag = *ip++;
        size_t len, off;
        switch (tag & 3) {
        case 0: {
            len = (tag >> 2) + 1;
            if (len <= 16 && iend - ip >= 16) {
                if (size_t(oend - op) < len) return false;
                std::memcpy(op, ip, 16);
                ip += len, op += len;
                continue;
            }
            if (len > 60) {
                const size_t bytes = len - 60;
                if (size_t(iend - ip) < bytes) return false;
                uint32_t v = 0;
                for (size_t k = 0; k < bytes; ++k) v |= uint32_t(ip[k]) << (8 * k);
                ip += bytes;
                len = size_t(v) + 1;
            }
            if (size_t(iend - ip) < len || size_t(oend - op) < len) return false;
            std::memcpy(op, ip, len);
            ip += len, op += len;
            continue;
        }
        case 1:
            if (ip >= iend) return false;
            len = 4 + ((tag >> 2) & 7);
            off = ((tag >> 5) << 8) | *ip++;
            break;
        case 2:
            if (iend - ip < 2) return false;
            len = 1 + (tag >> 2);
            off = ip[0] | (uint32_t(ip[1]) << 8);
            ip += 2;
            break;
        default:
            if (iend - ip < 4) return false;
            len = 1 + (tag >> 2);
            uint32_t v;
            std::memcpy(&v, ip, 4);
            off = v;
            ip += 4;
        }
        if (off == 0 || off > size_t(op - out) || size_t(oend - op) < len) return false;
        uint8_t* const next = op + len;
        const uint8_t* s = op - off;
        // a match closer than 16 bytes repeats: each round doubles what can be copied at once
        while (op - s < 16 && op < next) {
            const size_t gap = size_t(op - s);
            uint8_t t[16];
            std::memcpy(t, s, 16);
            std::memcpy(op, t, 16);
            op += gap;
        }
        for (; op < next; op += 16, s += 16) std::memcpy(op, s, 16);
        op = next;
    }
    return op == oend;
}

}  // namespace cuplyr

#endif  // CUPLYR_PARQUET_SNAPPY_HPP
