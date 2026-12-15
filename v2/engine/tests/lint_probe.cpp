// Not part of any build. Six calls the float lint must report, and one it must not (sqrt).
// v2/tools/accept_s2.sh runs clang-tidy on this file and requires exactly six reports.
#include <cmath>

float probe(float a, float b) {
    float r = std::sqrt(a);
    r += std::sin(a);
    r += std::pow(a, b);
    r += std::fmax(a, b);
    r += std::fma(a, b, r);
    r += std::hypot(a, b);
    r += std::lerp(a, b, 0.5f);
    return r;
}
