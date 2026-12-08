#ifndef PURLIN_HOST_REDUCTION_CUH
#define PURLIN_HOST_REDUCTION_CUH
#include <stdexcept>
#include <purlin/base.cuh>
namespace purlin {
  // Bridge runtime frontends to the compile-time host dispatch policy.
  template<typename F>
  inline void dispatchReductionMode(const ReductionMode mode, F&& operation) {
    switch (mode) {
      case ReductionMode::deterministic:
        operation.template operator()<ReductionMode::deterministic>();
        return;
      case ReductionMode::nonDeterministic:
        operation.template operator()<ReductionMode::nonDeterministic>();
        return;
    }
    throw std::invalid_argument("Invalid reduction mode");
  }
}
#endif // PURLIN_HOST_REDUCTION_CUH
