// The processor's floating-point control state, held at its default while the engine steps.
//
// A host library can change the rounding mode or switch on "flush tiny numbers to zero" for
// the calling thread (PyTorch offers the second as a setting). Either would change results
// and break replay equality. The guard sets the default on entry and puts the caller's
// state back on exit. WebAssembly has no such state, so there the guard does nothing.
#pragma once

namespace lanesim {

class FloatEnvGuard {
public:
    FloatEnvGuard();
    ~FloatEnvGuard();
    FloatEnvGuard(const FloatEnvGuard&) = delete;
    FloatEnvGuard& operator=(const FloatEnvGuard&) = delete;
    FloatEnvGuard(FloatEnvGuard&&) = delete;
    FloatEnvGuard& operator=(FloatEnvGuard&&) = delete;

private:
    unsigned int saved_;
};

}  // namespace lanesim
