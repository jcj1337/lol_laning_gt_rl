// What the two halves of the Python module share: module.cpp for the lane, rift_module.cpp for the full map.
#pragma once

#include <atomic>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "digest.hpp"

namespace lanesim::python {

namespace py = pybind11;

// Held for the length of one call into an object. Raises if another call is inside.
class InUse {
public:
    explicit InUse(std::atomic_flag& flag) : flag_(flag) {
        if (flag_.test_and_set(std::memory_order_acquire)) {
            throw std::runtime_error("this object is in use by another thread");
        }
    }
    ~InUse() { flag_.clear(std::memory_order_release); }
    InUse(const InUse&) = delete;
    InUse& operator=(const InUse&) = delete;
    InUse(InUse&&) = delete;
    InUse& operator=(InUse&&) = delete;

private:
    std::atomic_flag& flag_;
};

// An engine object together with its "in use" flag. The flag cannot be copied or moved, so
// neither can a Guarded: the factories below build each one in place behind a unique_ptr.
template <typename T>
struct Guarded {
    explicit Guarded(T initial) : value(std::move(initial)) {}
    T value;
    std::atomic_flag in_use;
};

inline py::bytes to_bytes(std::span<const std::byte> bytes) {
    return py::bytes(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

inline py::bytes to_bytes(const Digest& digest) { return to_bytes(std::as_bytes(std::span(digest))); }

inline std::span<const std::byte> as_span(const std::string& bytes) { return std::as_bytes(std::span(bytes)); }

// A read-only NumPy array over memory the batch owns. It copies nothing, so it shows the
// latest step, and it keeps the batch alive.
template <typename T>
py::array_t<T> view_of(std::span<const T> values, std::vector<py::ssize_t> shape, py::handle owner) {
    py::array_t<T> array(std::move(shape), values.data(), owner);
    array.attr("setflags")(false);
    return array;
}

// Adds the classes of the full map to the module.
void add_rift(py::module_& m);

}  // namespace lanesim::python
