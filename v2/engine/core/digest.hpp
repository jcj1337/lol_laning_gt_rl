// BLAKE3 hashes of byte ranges. State digests and the ruleset hash both come from here.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace lanesim {

using Digest = std::array<std::uint8_t, 32>;

Digest hash_bytes(std::span<const std::byte> bytes);

// 64 lowercase hexadecimal characters.
std::string to_hex(const Digest& digest);

}  // namespace lanesim
