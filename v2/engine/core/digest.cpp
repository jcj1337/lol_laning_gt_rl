#include "digest.hpp"

#include "blake3.h"

namespace lanesim {

Digest hash_bytes(std::span<const std::byte> bytes) {
    blake3_hasher hasher;
    blake3_hasher_init(&hasher);
    blake3_hasher_update(&hasher, bytes.data(), bytes.size());
    Digest out{};
    blake3_hasher_finalize(&hasher, out.data(), out.size());
    return out;
}

std::string to_hex(const Digest& digest) {
    constexpr char DIGITS[] = "0123456789abcdef";
    std::string hex;
    hex.reserve(2 * digest.size());
    for (const std::uint8_t byte : digest) {
        hex += DIGITS[byte / 16u];
        hex += DIGITS[byte % 16u];
    }
    return hex;
}

}  // namespace lanesim
