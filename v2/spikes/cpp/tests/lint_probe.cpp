// Not part of the build. It calls six float functions the simulation must not use, to show
// that the lint in .clang-tidy reports them. std::sqrt is allowed and must not be reported.
#include <cmath>

float lint_probe(float a, float b) {
    return std::sin(a) + std::hypot(a, b) + std::fmax(a, b) + std::fma(a, b, a) + std::pow(a, 2.0f) + std::lerp(a, b, 0.5f) +
           std::sqrt(a);
}
