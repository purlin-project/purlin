//
// Created by osayamen on 12/6/26.
//

#ifndef PURLIN_DISPATCH_CUH
#define PURLIN_DISPATCH_CUH
#include <purlin/context.cuh>
#include <purlin/snac.cuh>
#include "codesign.cuh"
#include "purlin/host/reduction.cuh"

namespace purlin {
  template<
    typename PurlinAtom,
    typename TPolicy,
    ConsumeOp consumeOp,
    DataLayout inputLayout,
    DataLayout outputLayout,
    ReduceOp reduceOp,
    typename KArgs
  >
  __global__
  void SNACKernel(const __grid_constant__ KArgs kArgs, const __grid_constant__ Context ctx) {
    SNAC<PurlinAtom, TPolicy, consumeOp, inputLayout, outputLayout, reduceOp>::run(kArgs, ctx);
  }

  template<
    int arch,
    DataLayout inputLayout,
    DataLayout outputLayout,
    ConsumeOp consumeOp,
    typename Element = void,
    ReduceOp reduceOp = ReduceOp::none,
    ReductionMode mode = ReductionMode::nonDeterministic,
    typename TPolicy = Policy<arch>
  >
  __host__ __forceinline__
  void dispatchSNAC(const cuda::std::byte* __restrict__ const& src,
    cuda::std::byte* __restrict__ const& dst,
    const size_t bytes,
    Context& ctx, cudaStream_t stream,
    const size_t* __restrict__ const& outSplits = nullptr,
    const size_t* __restrict__ const& inSplits = nullptr) {
    static_assert(consumeOp == ConsumeOp::copy || (reduceOp != ReduceOp::none && !cuda::std::is_void_v<Element>));
    // make atom (s)
    // make policy
    // make snac args
    // determine dynamic shared memory allocation
    // optin the kernel for the above
    // call snac kernel
  }
}
#endif //PURLIN_DISPATCH_CUH
