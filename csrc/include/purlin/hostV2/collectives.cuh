//
// Created by osayamen on 12/6/26.
//

#ifndef PURLIN_COLLECTIVES_CUH
#define PURLIN_COLLECTIVES_CUH
#include "dispatch.cuh"
namespace purlin {
  using enum DataLayout;
  using enum ConsumeOp;
  using enum ReduceOp;
  template<int arch>
  __host__ __forceinline__
  void allGather(const cuda::std::byte* __restrict__ const& src,
    cuda::std::byte* __restrict__ const& dst, const size_t& bytes,
    const Context& ctx, cudaStream_t stream) {
    dispatchSNAC<arch, packed, scattered, copy>(src, dst, bytes, ctx, stream);
  }
  template<int arch>
  __host__ __forceinline__
  void allGatherV(const cuda::std::byte* __restrict__ const& src,
    cuda::std::byte* __restrict__ const& dst, const size_t* __restrict__ sizes,
    const Context& ctx, cudaStream_t stream) {
    dispatchSNAC<arch, packed, scattered, copy>(src, dst, 0, ctx, stream, sizes);
  }
  template<
    int arch,
    typename Element,
    ReduceOp ro,
    ReductionMode mode = ReductionMode::nonDeterministic
  >
  __host__ __forceinline__
  void reduceScatter(const cuda::std::byte* __restrict__ const& src, cuda::std::byte* __restrict__ const& dst,
    const size_t& bytes, const Context& ctx, cudaStream_t stream) {
    dispatchSNAC<arch, scattered, packed, reduce, Element, ro, mode>(src, dst, bytes, ctx, stream);
  }
  template<
    int arch,
    typename Element,
    ReduceOp ro,
    ReductionMode mode = ReductionMode::nonDeterministic
  >
  __host__ __forceinline__
  void reduceScatterV(const cuda::std::byte* __restrict__ const& src, cuda::std::byte* __restrict__ const& dst,
    const size_t* __restrict__ sizes, const Context& ctx, cudaStream_t stream) {
    dispatchSNAC<arch, scatteredV, packedV, reduce, Element, ro, mode>(src, dst, 0, ctx, stream, sizes);
  }

  template<
    int arch,
    typename Element,
    ReduceOp ro,
    ReductionMode mode = ReductionMode::nonDeterministic
  >
  __host__ __forceinline__
  void allReduce(const cuda::std::byte* __restrict__ const& src,
    cuda::std::byte* __restrict__ const& dst,
    const size_t& bytes, const Context& ctx, cudaStream_t stream) {
    dispatchSNAC<arch, scattered, scattered, reduce, Element, ro, mode>(src, dst, bytes, ctx, stream);
  }

  template<int arch>
  __host__ __forceinline__
  void all2all(const cuda::std::byte* __restrict__ const& src,
    cuda::std::byte* __restrict__ const& dst, const size_t& bytes, Context& ctx, cudaStream_t stream) {
    dispatchSNAC<arch, scattered, transposed, copy>(src, dst, bytes, ctx, stream);
  }

  template<int arch>
  __host__ __forceinline__
  void all2allV(const cuda::std::byte* __restrict__ const& src,
    cuda::std::byte* __restrict__ const& dst, const size_t* __restrict__ const& inSplits,
    const size_t* __restrict__ const& outSplits, Context& ctx, cudaStream_t stream) {
    dispatchSNAC<arch, scatteredV, transposedV, copy>(src, dst, 0, ctx, stream, outSplits, inSplits);
  }
}
#endif //PURLIN_COLLECTIVES_CUH
