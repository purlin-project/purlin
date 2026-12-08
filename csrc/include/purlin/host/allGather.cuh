#ifndef PURLIN_ALLGATHER_CUH
#define PURLIN_ALLGATHER_CUH
#include "args.cuh"
#include "telemetry.cuh"
#include "codesign.cuh"
namespace purlin::AG {
  template<typename PurlinAtom, typename TPolicy>
  consteval int smemBytes(DataLayout layout) {
    if constexpr (regimeOf<TPolicy> == Regime::latency) {
      return peerTableBytes(isVariable(layout) ? 2 : 0);
    } else {
      return PurlinAtom::COPY_PIPELINE_SMEM_BYTES;
    }
  }
}

namespace purlin {
  template<DataLayout InputLayout, typename PurlinAtom, typename TPolicy>
  __launch_bounds__(PurlinAtom::THREADS, 1)
  __global__ void allGatherKernel(const __grid_constant__ Args kArgs, const __grid_constant__ Context ctx,
    const size_t* __restrict__ sizes) {
    static_assert(baseLayout(InputLayout) == DataLayout::packed);
    extern __shared__ __align__(SMEM_ALIGNMENT) cuda::std::byte workspace[];
    const SnacArgs<cuda::fast_mod_div<long int>> args{
      .dst = kArgs.dst,
      .src = kArgs.src,
      .bytes = kArgs.bytes,
      .workspace = workspace,
      .sizes = sizes,
      .blocks = kArgs.blocks,
      .collBlocks = static_cast<int>(kArgs.blocks),
    };
    if constexpr (isVariable(InputLayout)) {
      purlin::allGatherV<PurlinAtom, TPolicy>(args, ctx);
    }
    else {
      purlin::allGather<PurlinAtom, TPolicy>(args, ctx);
    }
  }

  template<DataLayout InputLayout, typename PurlinAtom, typename TPolicy,
    size_t SmemSize = AG::smemBytes<PurlinAtom, TPolicy>(InputLayout)>
  __host__ __forceinline__
  void launchAllGatherKernel(const cuda::std::byte* __restrict__ const& src,
    cuda::std::byte* __restrict__ const& dst, const size_t& bytes, const Context& ctx,
    const size_t* __restrict__ sizes, const int& blocks, cudaStream_t stream) {
    const Args kArgs{
      .src = src,
      .dst = dst,
      .bytes = bytes,
      .blocks = cuda::fast_mod_div<long int>{blocks}
    };
    ensureOptIn<allGatherKernel<InputLayout, PurlinAtom, TPolicy>, SmemSize>();
    allGatherKernel<InputLayout, PurlinAtom, TPolicy>
      <<<blocks, PurlinAtom::THREADS, SmemSize, stream>>>(kArgs, ctx, sizes);
  }

  template<DataLayout InputLayout, typename PurlinAtom, typename TPolicy>
  __host__ __forceinline__
  void launchAllGatherThroughput(const cuda::std::byte* __restrict__ const& src,
    cuda::std::byte* __restrict__ const& dst, const size_t& bytes,
    const Context& ctx, const size_t* __restrict__ sizes, cudaStream_t stream) {
    constexpr auto putBlocks = TPolicy::STAGE_BLOCKS;
    const size_t total = isVariable(InputLayout) ? ctx.vState.totalBytes : bytes * static_cast<int>(ctx.world);
    const auto blocks = getTRBlocks<PurlinAtom>(total, putBlocks);
    launchAllGatherKernel<InputLayout, PurlinAtom, TPolicy>
      (src, dst, bytes, ctx, sizes, blocks, stream);
  }

  template<DataLayout InputLayout, int NArch, int World,
    typename Policy = cuda::std::conditional_t<isVariable(InputLayout),
      host::AllGatherVCodesign<NArch, World>, host::AllGatherCodesign<NArch, World>>>
  __host__ __forceinline__
  void allGatherTuned(const cuda::std::byte* __restrict__ const& src,
    cuda::std::byte* __restrict__ const& dst, const size_t& bytes, const size_t& dispatchBytes,
    const size_t* __restrict__ sizes, const Context& ctx, cudaStream_t stream) {
    constexpr auto alignment = 16;

    if (dispatchBytes <= Policy::LATENCY_THRESHOLD && dispatchBytes <= ctx.packetStride / 2) {
      using LRConfig = Configuration<
                Policy::LR_THREADS,
        alignment,
        UNUSED,
        UNUSED,
        Policy::UNROLL_FACTOR,
        Policy::WORLD_UNROLL
      >;
      using PurlinAtomLR = Atom<NArch, LRConfig>;
      constexpr bool variable = isVariable(InputLayout);
      const size_t totalBytes = variable ? ctx.vState.totalBytes : bytes * static_cast<int>(ctx.world);
      const size_t localOffset = variable ? ctx.vState.offset : ctx.rank * bytes;
      const bool inPlace = dst && src == dst + localOffset;
      const size_t copyBytes = totalBytes - (inPlace ? bytes : 0);
      const int peers = static_cast<int>(ctx.world) - static_cast<int>(inPlace);
      const int blocks = getLRCopyBlocks<PurlinAtomLR::THREADS>(dispatchBytes, (bytes > copyBytes ? bytes : copyBytes), peers);
      launchAllGatherKernel<InputLayout, PurlinAtomLR, CollectiveConfigLR>
        (src, dst, bytes, ctx, sizes, blocks, stream);
      return;
    }

    constexpr int depth = Policy::CHUNKED_PIPE_STAGES > 0 ? Policy::CHUNKED_PIPE_STAGES : Policy::PIPE_STAGES;
    using Config = Configuration<Policy::THREADS, alignment, depth, Policy::STAGE_EXTENT,
      Policy::UNROLL_FACTOR, Policy::WORLD_UNROLL, isVariable(InputLayout) ? alignment : MAX_ACCESS_ALIGNMENT>;
    using AtomTR = Atom<NArch, Config>;
    using Resident = CollectiveConfig<Policy::STAGE_BLOCKS, UNUSED, Policy::CHUNK_SIZE>;
    if (dispatchBytes > ctx.stagingTRSize) {
      constexpr size_t chunk = Policy::CYCLIC_CHUNK_SIZE ? Policy::CYCLIC_CHUNK_SIZE : Policy::CHUNK_SIZE;
      using Cyclic = CollectiveConfig<Policy::STAGE_BLOCKS, UNUSED, chunk, 0, StagingMode::cyclic>;
      launchAllGatherThroughput<InputLayout, AtomTR, Cyclic>(src, dst, bytes, ctx, sizes, stream);
      return;
    }
    if constexpr (Policy::ALT_THREADS > 0) {
      if (dispatchBytes >= Policy::ALT_MIN_BYTES && dispatchBytes <= Policy::ALT_MAX_BYTES) {
        using Alt = Configuration<Policy::ALT_THREADS, alignment, Policy::PIPE_STAGES, Policy::STAGE_EXTENT,
          Policy::UNROLL_FACTOR, Policy::WORLD_UNROLL, isVariable(InputLayout) ? alignment : MAX_ACCESS_ALIGNMENT>;
        launchAllGatherThroughput<InputLayout, Atom<NArch, Alt>, Resident>(src, dst, bytes, ctx, sizes, stream);
        return;
      }
    }
    launchAllGatherThroughput<InputLayout, AtomTR, Resident>(src, dst, bytes, ctx, sizes, stream);
  }

  template<DataLayout InputLayout, int NArch>
  __host__ __forceinline__
  void dispatchAllGather(const cuda::std::byte* __restrict__ const& src,
    cuda::std::byte* __restrict__ const& dst, const size_t& bytes, const size_t& dispatchBytes,
    const size_t* __restrict__ sizes, const Context& ctx, cudaStream_t stream) {
    switch (ctx.world) {
      case 2:
        allGatherTuned<InputLayout, NArch, 2>
          (src, dst, bytes, dispatchBytes, sizes, ctx, stream);
        break;
      case 4:
        allGatherTuned<InputLayout, NArch, 4>
          (src, dst, bytes, dispatchBytes, sizes, ctx, stream);
        break;
      case 8:
        allGatherTuned<InputLayout, NArch, 8>
          (src, dst, bytes, dispatchBytes, sizes, ctx, stream);
        break;
      default:
        allGatherTuned<InputLayout, NArch, host::FALLBACK>
          (src, dst, bytes, dispatchBytes, sizes, ctx, stream);
        break;
    }
  }

  template<int arch>
  __host__ __forceinline__
  void allGather(const cuda::std::byte* __restrict__ const& src,
    cuda::std::byte* __restrict__ const& dst, const size_t& bytes, const Context& ctx, cudaStream_t stream) {
#if defined(PURLIN_NVTX) && PURLIN_NVTX
    const PurlinRange range{"purlin::allGather", nvtx3::payload{static_cast<uint64_t>(bytes)}};
#endif
    if (bytes == 0 || ctx.world == 1) return;
    constexpr auto nArch = purlin::normalizeArch<arch>();
    dispatchAllGather<DataLayout::packed, nArch>
      (src, dst, bytes, bytes, nullptr, ctx, stream);
  }

  template<int arch>
  __host__ __forceinline__
  void allGatherV(const cuda::std::byte* __restrict__ const& src,
    cuda::std::byte* __restrict__ const& dst, const size_t* __restrict__ sizes,
    const Context& ctx, cudaStream_t stream) {
    const auto bytes = ctx.vState.bytes;
#if defined(PURLIN_NVTX) && PURLIN_NVTX
    const PurlinRange range{"purlin::allGatherV", nvtx3::payload{static_cast<uint64_t>(bytes)}};
#endif
    if (ctx.world == 1) return;
    const auto maxBytes = ctx.vState.maxBytes;
    constexpr auto nArch = purlin::normalizeArch<arch>();
    dispatchAllGather<DataLayout::packedV, nArch>
      (src, dst, bytes, maxBytes, sizes, ctx, stream);
  }
}
#endif // PURLIN_ALLGATHER_CUH
