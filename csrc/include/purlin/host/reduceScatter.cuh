#ifndef PURLIN_REDUCESCATTER_CUH
#define PURLIN_REDUCESCATTER_CUH
#include "args.cuh"
#include "reduction.cuh"
#include "telemetry.cuh"
#include "codesign.cuh"

namespace purlin {
  template<DataLayout InputLayout, typename PurlinAtom, typename Element, typename TPolicy,
    ReduceOp ro = ReduceOp::add>
  __launch_bounds__(PurlinAtom::THREADS, 1)
  __global__ void reduceScatterKernel(const __grid_constant__ Args kArgs, const __grid_constant__ Context ctx,
    const size_t* __restrict__ sizes) {
    static_assert(baseLayout(InputLayout) == DataLayout::scattered);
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
      purlin::reduceScatterV<PurlinAtom, TPolicy, Element, ro>(args, ctx);
    }
    else {
      purlin::reduceScatter<PurlinAtom, TPolicy, Element, ro>(args, ctx);
    }
  }

  template<DataLayout InputLayout, typename PurlinAtom, typename Element, typename TPolicy, size_t SmemSize,
    ReduceOp ro = ReduceOp::add>
  __host__ __forceinline__
  void launchReduceScatterKernel(const cuda::std::byte* __restrict__ const& src,
    cuda::std::byte* __restrict__ const& dst, const size_t& bytes, const Context& ctx,
    const size_t* __restrict__ sizes, const int& blocks, cudaStream_t stream) {
    const Args kArgs{
      .src = src,
      .dst = dst,
      .bytes = bytes,
      .blocks = cuda::fast_mod_div<long int>{blocks}
    };
    ensureOptIn<reduceScatterKernel<InputLayout, PurlinAtom, Element, TPolicy, ro>, SmemSize>();
    reduceScatterKernel<InputLayout, PurlinAtom, Element, TPolicy, ro>
      <<<blocks, PurlinAtom::THREADS, SmemSize, stream>>>(kArgs, ctx, sizes);
  }

  template<DataLayout InputLayout, typename PurlinAtom, typename Element, typename TPolicy,
    ReduceOp ro = ReduceOp::add>
  __host__ __forceinline__
  void rst(const cuda::std::byte* __restrict__ const& src,
    cuda::std::byte* __restrict__ const& dst, const size_t& bytes, const Context& ctx,
    const size_t* __restrict__ sizes, cudaStream_t stream) {
    constexpr auto kS = reductionSmemBytes<PurlinAtom>;
    constexpr auto putBlocks = TPolicy::STAGE_BLOCKS;
    const auto blocks = getTRBlocks<PurlinAtom>(bytes, putBlocks);
    launchReduceScatterKernel<InputLayout, PurlinAtom, Element, TPolicy, kS, ro>
      (src, dst, bytes, ctx, sizes, blocks, stream);
  }

  template<DataLayout InputLayout, typename Element, int NArch, int World, ReduceOp ro = ReduceOp::add,
    ReductionMode mode = ReductionMode::nonDeterministic>
  __host__ __forceinline__
  void reduceScatterTuned(const cuda::std::byte* __restrict__ const& src,
    cuda::std::byte* __restrict__ const& dst, const size_t& bytes, const size_t& dispatchBytes,
    const size_t* __restrict__ sizes, const Context& ctx, cudaStream_t stream) {
    constexpr auto alignment = 16;
    using Policy = cuda::std::conditional_t<isVariable(InputLayout),
      host::ReduceScatterVCodesign<NArch, World>, host::ReduceScatterCodesign<NArch, World>>;
    constexpr auto latencyWorldUnroll = Policy::WORLD_UNROLL == AUTO ?
      host::getWorldUnroll<World>() : Policy::WORLD_UNROLL;

    if (dispatchBytes <= Policy::LATENCY_THRESHOLD && dispatchBytes <= ctx.packetStride / 2) {
      using LRConfig = Configuration<
                Policy::LR_THREADS,
        alignment,
        UNUSED,
        UNUSED,
        Policy::UNROLL_FACTOR,
        latencyWorldUnroll
      >;
      using PurlinAtomLR = Atom<NArch, LRConfig>;
      const auto blocks = getLRBlocks<PurlinAtomLR::THREADS>(dispatchBytes);
      constexpr auto kS = peerTableBytes(isVariable(InputLayout) ? 2 : 0);
      launchReduceScatterKernel<InputLayout, PurlinAtomLR, Element, CollectiveConfigLR, kS, ro>
        (src, dst, bytes, ctx, sizes, blocks, stream);
      return;
    }

    constexpr int depth = Policy::CHUNKED_PIPE_STAGES > 0 ? Policy::CHUNKED_PIPE_STAGES : Policy::PIPE_STAGES;
    using Config = Configuration<Policy::THREADS, alignment, depth, Policy::STAGE_EXTENT,
      Policy::UNROLL_FACTOR, Policy::WORLD_UNROLL, isVariable(InputLayout) ? alignment : MAX_ACCESS_ALIGNMENT>;
    using Resident = CollectiveConfig<Policy::STAGE_BLOCKS, UNUSED, Policy::CHUNK_SIZE>;
    const size_t total = isVariable(InputLayout) ? ctx.vState.totalBytes : bytes * static_cast<int>(ctx.world);
    if (total > ctx.stagingTRSize) {
      constexpr size_t chunk = Policy::CYCLIC_CHUNK_SIZE ? Policy::CYCLIC_CHUNK_SIZE : Policy::CHUNK_SIZE;
      using Cyclic = CollectiveConfig<Policy::STAGE_BLOCKS, UNUSED, chunk, 0, StagingMode::cyclic>;
      using CyclicConfig = Configuration<Policy::THREADS, alignment,
        (Policy::CYCLIC_PIPE_STAGES > 0 ? Policy::CYCLIC_PIPE_STAGES : depth), Policy::STAGE_EXTENT,
        Policy::UNROLL_FACTOR, Policy::WORLD_UNROLL, isVariable(InputLayout) ? alignment : MAX_ACCESS_ALIGNMENT>;
      rst<InputLayout, Atom<NArch, CyclicConfig>, Element, Cyclic, ro>(src, dst, bytes, ctx, sizes, stream);
      return;
    }
    if constexpr (mode == ReductionMode::nonDeterministic &&
                  InputLayout == DataLayout::scattered && multimemReducible<NArch, Element, ro>()) {
      constexpr size_t mmMax = Policy::MM_MAX_BYTES == static_cast<size_t>(AUTO) ? Policy::CHUNK_SIZE : Policy::MM_MAX_BYTES;
      if (ctx.mcStagingTR && dispatchBytes <= mmMax) {
        using MMConfig = Configuration<Policy::THREADS, alignment,
          (Policy::MM_PIPE_STAGES > 0 ? Policy::MM_PIPE_STAGES : Policy::PIPE_STAGES), Policy::STAGE_EXTENT,
          Policy::UNROLL_FACTOR, Policy::WORLD_UNROLL, isVariable(InputLayout) ? alignment : MAX_ACCESS_ALIGNMENT>;
        using MM = Atom<NArch, WithMultimem<MMConfig, Policy::MM_DEPTH>>;
        rst<InputLayout, MM, Element, Resident, ro>(src, dst, bytes, ctx, sizes, stream);
        return;
      }
    }
    rst<InputLayout, Atom<NArch, Config>, Element, Resident, ro>(src, dst, bytes, ctx, sizes, stream);
  }

  template<DataLayout InputLayout, typename Element, int NArch, ReduceOp ro = ReduceOp::add,
    ReductionMode mode = ReductionMode::nonDeterministic>
  __host__ __forceinline__
  void dispatchReduceScatter(const cuda::std::byte* __restrict__ const& src,
    cuda::std::byte* __restrict__ const& dst, const size_t& bytes, const size_t& dispatchBytes,
    const size_t* __restrict__ sizes, const Context& ctx, cudaStream_t stream) {
    switch (ctx.world) {
      case 2:
        reduceScatterTuned<InputLayout, Element, NArch, 2, ro, mode>
          (src, dst, bytes, dispatchBytes, sizes, ctx, stream);
        break;
      case 4:
        reduceScatterTuned<InputLayout, Element, NArch, 4, ro, mode>
          (src, dst, bytes, dispatchBytes, sizes, ctx, stream);
        break;
      case 8:
        reduceScatterTuned<InputLayout, Element, NArch, 8, ro, mode>
          (src, dst, bytes, dispatchBytes, sizes, ctx, stream);
        break;
      default:
        reduceScatterTuned<InputLayout, Element, NArch, host::FALLBACK, ro, mode>
          (src, dst, bytes, dispatchBytes, sizes, ctx, stream);
        break;
    }
  }

  template<int arch, typename Element, ReduceOp ro = ReduceOp::add,
    ReductionMode mode = ReductionMode::nonDeterministic>
  __host__ __forceinline__
  void reduceScatter(const cuda::std::byte* __restrict__ const& src,
    cuda::std::byte* __restrict__ const& dst,
    const size_t& bytes, const Context& ctx, cudaStream_t stream) {
#if defined(PURLIN_NVTX) && PURLIN_NVTX
    const PurlinRange range{"purlin::reduceScatter", nvtx3::payload{static_cast<uint64_t>(bytes)}};
#endif
    if (bytes == 0 || ctx.world == 1) return;
    constexpr auto nArch = purlin::normalizeArch<arch>();
    dispatchReduceScatter<DataLayout::scattered, Element, nArch, ro, mode>
      (src, dst, bytes, bytes, nullptr, ctx, stream);
  }

  template<int arch, typename Element, ReduceOp ro = ReduceOp::add,
    ReductionMode mode = ReductionMode::nonDeterministic>
  __host__ __forceinline__
  void reduceScatterV(const cuda::std::byte* __restrict__ const& src,
    cuda::std::byte* __restrict__ const& dst,
    const size_t* __restrict__ sizes,
    Context& ctx, cudaStream_t stream) {
    const auto bytes = ctx.vState.bytes;
#if defined(PURLIN_NVTX) && PURLIN_NVTX
    const PurlinRange range{"purlin::reduceScatterV", nvtx3::payload{static_cast<uint64_t>(bytes)}};
#endif
    if (ctx.world == 1) return;
    const auto maxBytes = ctx.vState.maxBytes;
    constexpr auto nArch = purlin::normalizeArch<arch>();
    dispatchReduceScatter<DataLayout::scatteredV, Element, nArch, ro, mode>
      (src, dst, bytes, maxBytes, sizes, ctx, stream);
  }
}
#endif // PURLIN_REDUCESCATTER_CUH
