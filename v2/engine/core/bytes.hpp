// Numbers and text written into bytes and read back, little-endian on every machine. Both replay
// formats use them.
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "digest.hpp"

namespace lanesim {

class ByteWriter {
public:
    explicit ByteWriter(std::size_t expected_size) { out_.reserve(expected_size); }

    void u8(std::uint8_t value) { out_.push_back(static_cast<std::byte>(value)); }
    void u32(std::uint32_t value) {
        for (std::uint32_t shift = 0; shift < 32; shift += 8) {
            u8(static_cast<std::uint8_t>(value >> shift));
        }
    }
    void f32(float value) { u32(std::bit_cast<std::uint32_t>(value)); }
    void text(std::string_view text) {
        for (const char c : text) {
            u8(static_cast<std::uint8_t>(c));
        }
    }
    void digest(const Digest& digest) {
        for (const std::uint8_t byte : digest) {
            u8(byte);
        }
    }

    // `&&` after the name: call it on a writer that is not needed any more, whose bytes it moves out.
    std::vector<std::byte> take() && { return std::move(out_); }

private:
    std::vector<std::byte> out_;
};

// Reads forward through a byte range. The caller checks the total size first.
class ByteReader {
public:
    explicit ByteReader(std::span<const std::byte> bytes) : bytes_(bytes) {}

    std::uint8_t u8() { return static_cast<std::uint8_t>(bytes_[at_++]); }
    std::uint32_t u32() {
        std::uint32_t value = 0;
        for (std::uint32_t shift = 0; shift < 32; shift += 8) {
            value |= static_cast<std::uint32_t>(u8()) << shift;
        }
        return value;
    }
    float f32() { return std::bit_cast<float>(u32()); }
    std::string text(std::size_t length) {
        std::string out(length, '\0');
        for (char& c : out) {
            c = static_cast<char>(u8());
        }
        return out;
    }
    Digest digest() {
        Digest out{};
        for (std::uint8_t& byte : out) {
            byte = u8();
        }
        return out;
    }

private:
    std::span<const std::byte> bytes_;
    std::size_t at_ = 0;
};

}  // namespace lanesim
