#include "float_env.hpp"

#if defined(__x86_64__) || defined(_M_X64)

#include <xmmintrin.h>

namespace lanesim {

// MXCSR at processor reset: round to nearest, every exception masked, no flush to zero.
constexpr unsigned int DEFAULT_MXCSR = 0x1F80;

FloatEnvGuard::FloatEnvGuard() : saved_(_mm_getcsr()) { _mm_setcsr(DEFAULT_MXCSR); }
FloatEnvGuard::~FloatEnvGuard() { _mm_setcsr(saved_); }

}  // namespace lanesim

#elif defined(__wasm__)

namespace lanesim {

FloatEnvGuard::FloatEnvGuard() : saved_(0) {}
FloatEnvGuard::~FloatEnvGuard() { static_cast<void>(saved_); }

}  // namespace lanesim

#else
#error "float_env.cpp does not know how to set the floating-point control state on this processor"
#endif
