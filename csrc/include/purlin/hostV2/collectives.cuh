//
// Created by osayamen on 12/6/26.
//

#ifndef PURLIN_COLLECTIVES_CUH
#define PURLIN_COLLECTIVES_CUH
#include "codesign.cuh"
#include "util.cuh"
#include <purlin/constants.cuh>
namespace purlin {
  static constexpr auto MAX_LR_CTAS = 32UL;
  struct Args {
    const cuda::std::byte* const src;
    cuda::std::byte* const dst;
    const size_t bytes = 0;
    const cuda::fast_mod_div<int> blocks;
    const int headBlocks = 0;
  };
  template<
    typename Transformation
  >
  __launch_bounds__(Transformation::AtomType::THREADS, 1)
  __global__
  void SNACKernel(const __grid_constant__ Args kArgs, const __grid_constant__ Context ctx) {
    extern __shared__ __align__(SMEM_ALIGNMENT) cuda::std::byte scratch[];
    const SnacArgs args{
      .dst = kArgs.dst,
      .src = kArgs.src,
      .bytes = kArgs.bytes,
      .workspace = scratch,
      .blocks = kArgs.blocks,
      .collBlocks = static_cast<int>(kArgs.blocks),
    };
    Transformation::run(args, ctx);
  }

  template<typename Coll>
  __host__ __forceinline__
  void callKernel(const Args kArgs, const Context& ctx, cudaStream_t stream) {
    const int blocks = kArgs.blocks;
    const auto smem = Coll::smemBytes(ctx.world);
    ensureOptIn<SNACKernel<Coll>>(smem);
    SNACKernel<Coll><<<blocks, Coll::AtomType::THREADS, smem, stream>>>(kArgs, ctx);
  }

  using enum DataLayout;
  using enum ConsumeOp;
  using enum ReduceOp;
  template<int arch>
  __host__ __forceinline__
  void allGather(const cuda::std::byte* __restrict__ const& src,
    cuda::std::byte* __restrict__ const& dst, const size_t& bytes,
    const Context& ctx, cudaStream_t stream) {
    constexpr auto nArch = normalizeArch<arch>();
    if (bytes * ctx.world <= HardwareInfo<nArch>::BDP) {
      // latency regime
      using CodesignPolicy = Policy<nArch, Regime::latency>;
      using AtomLR = Atom<700, Configuration<
        CodesignPolicy::THREADS,
        CodesignPolicy::ALIGNMENT,
        UNUSED, UNUSED,
        CodesignPolicy::UNROLL_FACTOR, CodesignPolicy::WORLD_UNROLL, CodesignPolicy::ALIGNMENT>
      >;
      using Coll = SNAC<AtomLR, PolicyLR, copy, packed, scattered>;
      constexpr auto tileBytes = CodesignPolicy::THREADS * sizeof(LRP::RT);
      const auto blocks = static_cast<int>(std::min(cuda::ceil_div(bytes, tileBytes) * ctx.world, MAX_LR_CTAS));
      const Args kArgs{
        .src = src,
        .dst = dst,
        .bytes = bytes,
        .blocks = cuda::fast_mod_div{blocks}
      };
      callKernel<Coll>(kArgs, ctx, stream);
      return;
    }
    // throughput regime
    using CodesignPolicy = Policy<nArch, Regime::throughput>;
    using AtomTR = Atom<nArch, Configuration<
      CodesignPolicy::THREADS,
      CodesignPolicy::ALIGNMENT,
      CodesignPolicy::ATOM_PIPE_STAGES,
      CodesignPolicy::ATOM_ELEMS_PER_THREAD,
      UNUSED>
    >;
    // Resident staging needs one completion counter per chunk.
    constexpr size_t maxResidentBytes = MAX_CHUNKS * CodesignPolicy::CHUNK_SIZE;
    if (bytes > ctx.stagingTRSize || bytes > maxResidentBytes) [[unlikely]] {
      // cyclic
      using TPolicy = TransformationPolicy<
        CodesignPolicy::STAGING_CTAS,
        CodesignPolicy::CHUNK_SIZE,
        CodesignPolicy::BDP,
        StagingMode::cyclic
      >;
      using Coll = SNAC<AtomTR, TPolicy, copy, packed, scattered>;
      constexpr auto blocks = CodesignPolicy::STAGING_CTAS + CodesignPolicy::CONSUMER_CTAS;
      const Args kArgs{
        .src = src,
        .dst = dst,
        .bytes = bytes,
        .blocks = cuda::fast_mod_div{blocks}
      };
      callKernel<Coll>(kArgs, ctx, stream);
      return;
    }
    // resident
    using TPolicy = TransformationPolicy<
      CodesignPolicy::STAGING_CTAS,
      CodesignPolicy::CHUNK_SIZE,
      CodesignPolicy::BDP,
      StagingMode::resident
    >;
    using Coll = SNAC<AtomTR, TPolicy, copy, packed, scattered>;
    constexpr auto blocks = CodesignPolicy::STAGING_CTAS + CodesignPolicy::CONSUMER_CTAS;
    const Args kArgs{
      .src = src,
      .dst = dst,
      .bytes = bytes,
      .blocks = cuda::fast_mod_div{blocks}
    };
    callKernel<Coll>(kArgs, ctx, stream);
  }
  template<int arch>
  __host__ __forceinline__
  void allGatherV(const cuda::std::byte* __restrict__ const& src,
    cuda::std::byte* __restrict__ const& dst, const size_t* __restrict__ sizes,
    const Context& ctx, cudaStream_t stream) {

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

  }

  template<int arch>
  __host__ __forceinline__
  void all2all(const cuda::std::byte* __restrict__ const& src,
    cuda::std::byte* __restrict__ const& dst, const size_t& bytes, Context& ctx, cudaStream_t stream) {

  }

  template<int arch>
  __host__ __forceinline__
  void all2allV(const cuda::std::byte* __restrict__ const& src,
    cuda::std::byte* __restrict__ const& dst, const size_t* __restrict__ const& inSplits,
    const size_t* __restrict__ const& outSplits, Context& ctx, cudaStream_t stream) {

  }
}
#endif //PURLIN_COLLECTIVES_CUH
