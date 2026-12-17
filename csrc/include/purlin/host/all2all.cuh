#ifndef PURLIN_ALL2ALL_CUH
#define PURLIN_ALL2ALL_CUH
#include "args.cuh"
#include "telemetry.cuh"
#include "codesign.cuh"

namespace purlin::A2A {
  template<typename PurlinAtom, typename TPolicy>
  consteval int smemBytes(DataLayout layout) {
    if constexpr (regimeOf<TPolicy> == Regime::latency) {
      return peerTableBytes(isVariable(layout) ? 4 : 0);
    } else {
      const int packets = peerTableBytes(isVariable(layout) ? 4 : 0);
      return packets > PurlinAtom::COPY_PIPELINE_SMEM_BYTES ? packets : PurlinAtom::COPY_PIPELINE_SMEM_BYTES;
    }
  }
}

namespace purlin {
  template<DataLayout InputLayout, typename PurlinAtom, typename TPolicy>
  __launch_bounds__(PurlinAtom::THREADS, 1)
  __global__ void all2allKernel(const __grid_constant__ Args kArgs,
    const size_t* __restrict__ inSplits, const size_t* __restrict__ outSplits,
    const __grid_constant__ Context ctx) {
    static_assert(baseLayout(InputLayout) == DataLayout::scattered);
    extern __shared__ __align__(SMEM_ALIGNMENT) cuda::std::byte workspace[];
    const SnacArgs<cuda::fast_mod_div<long int>> args{
      .dst = kArgs.dst,
      .src = kArgs.src,
      .bytes = kArgs.bytes,
      .workspace = workspace,
      .sizes = outSplits,
      .inSizes = inSplits,
      .blocks = kArgs.blocks,
      .collBlocks = static_cast<int>(kArgs.blocks),
    };
    if constexpr (isVariable(InputLayout)) {
      purlin::all2allV<PurlinAtom, TPolicy>(args, ctx);
    }
    else {
      purlin::all2all<PurlinAtom, TPolicy>(args, ctx);
    }
  }

  template<
    DataLayout InputLayout,
    typename PurlinAtom,
    typename TPolicy,
    size_t SmemSize = A2A::smemBytes<PurlinAtom, TPolicy>(InputLayout)
  >
  __host__ __forceinline__
  void launchAll2AllKernel(const cuda::std::byte* __restrict__ const& src,
    cuda::std::byte* __restrict__ const& dst, const size_t& bytes,
    const size_t* __restrict__ inSplits, const size_t* __restrict__ outSplits,
    const Context& ctx, const int& blocks, cudaStream_t stream) {
    const Args kArgs{
      .src = src,
      .dst = dst,
      .bytes = bytes,
      .blocks = cuda::fast_mod_div<long int>{blocks}
    };
    ensureOptIn<all2allKernel<InputLayout, PurlinAtom, TPolicy>, SmemSize>();
    all2allKernel<InputLayout, PurlinAtom, TPolicy>
      <<<blocks, PurlinAtom::THREADS, SmemSize, stream>>>(kArgs, inSplits, outSplits, ctx);
  }

  template<DataLayout InputLayout, int NArch, int World>
  __host__ __forceinline__
  void all2allTuned(const cuda::std::byte* __restrict__ const& src,
    cuda::std::byte* __restrict__ const& dst, const size_t& bytes, const size_t& dispatchBytes,
    const size_t* __restrict__ inSplits, const size_t* __restrict__ outSplits,
    Context& ctx, cudaStream_t stream) {
    constexpr auto alignment = 16;
    using Policy = cuda::std::conditional_t<isVariable(InputLayout),
      host::All2AllVCodesign<NArch, World>, host::All2AllCodesign<NArch, World>>;
    constexpr auto latencyThreshold = Policy::LATENCY_THRESHOLD;

    if constexpr (!isVariable(InputLayout)) {
      if (dispatchBytes <= latencyThreshold && dispatchBytes <= ctx.packetStride / 2) {
        using LRConfig = Configuration<
                    Policy::LR_THREADS,
          alignment,
          UNUSED,
          UNUSED,
          Policy::UNROLL_FACTOR,
          Policy::WORLD_UNROLL
        >;
        using PurlinAtomLR = Atom<NArch, LRConfig>;
        const int peers = static_cast<int>(ctx.world);
        const int blocks = getLRCopyBlocks<PurlinAtomLR::THREADS>(bytes, bytes * peers, peers);
        launchAll2AllKernel<InputLayout, PurlinAtomLR, PolicyLR>
          (src, dst, bytes, inSplits, outSplits, ctx, blocks, stream);
        return;
      }
    }

    constexpr int depth = Policy::CHUNKED_PIPE_STAGES > 0 ? Policy::CHUNKED_PIPE_STAGES : Policy::PIPE_STAGES;
    using Config = Configuration<Policy::THREADS, alignment, depth, Policy::STAGE_EXTENT,
      Policy::UNROLL_FACTOR, Policy::WORLD_UNROLL, isVariable(InputLayout) ? alignment : MAX_ACCESS_ALIGNMENT>;
    using AtomTR = Atom<NArch, Config>;
    constexpr int puts = Policy::STAGE_BLOCKS;
    const size_t total = isVariable(InputLayout) ? ctx.vState.totalOutBytes : bytes * static_cast<int>(ctx.world);
    const int blocks = getTRBlocks<AtomTR>(total, puts);
    if constexpr (isVariable(InputLayout)) {
      using PolicyV = TransformationPolicy<puts, UNUSED, Policy::CHUNK_SIZE, latencyThreshold, StagingMode::cyclic>;
      launchAll2AllKernel<InputLayout, AtomTR, PolicyV>(src, dst, bytes, inSplits, outSplits, ctx, blocks, stream);
    } else if (total > ctx.stagingTRSize) {
      constexpr size_t chunk = Policy::CYCLIC_CHUNK_SIZE ? Policy::CYCLIC_CHUNK_SIZE : Policy::CHUNK_SIZE;
      using Cyclic = TransformationPolicy<puts, UNUSED, chunk, 0, StagingMode::cyclic>;
      launchAll2AllKernel<InputLayout, AtomTR, Cyclic>(src, dst, bytes, inSplits, outSplits, ctx, blocks, stream);
    } else {
      using Resident = TransformationPolicy<puts, UNUSED, Policy::CHUNK_SIZE>;
      launchAll2AllKernel<InputLayout, AtomTR, Resident>(src, dst, bytes, inSplits, outSplits, ctx, blocks, stream);
    }
  }

  template<DataLayout InputLayout, int NArch>
  __host__ __forceinline__
  void dispatchAll2All(const cuda::std::byte* __restrict__ const& src,
    cuda::std::byte* __restrict__ const& dst, const size_t& bytes, const size_t& dispatchBytes,
    const size_t* __restrict__ inSplits, const size_t* __restrict__ outSplits,
    Context& ctx, cudaStream_t stream) {
    switch (ctx.world) {
      case 2:
        all2allTuned<InputLayout, NArch, 2>
          (src, dst, bytes, dispatchBytes, inSplits, outSplits, ctx, stream);
        break;
      case 4:
        all2allTuned<InputLayout, NArch, 4>
          (src, dst, bytes, dispatchBytes, inSplits, outSplits, ctx, stream);
        break;
      case 8:
        all2allTuned<InputLayout, NArch, 8>
          (src, dst, bytes, dispatchBytes, inSplits, outSplits, ctx, stream);
        break;
      default:
        all2allTuned<InputLayout, NArch, host::FALLBACK>
          (src, dst, bytes, dispatchBytes, inSplits, outSplits, ctx, stream);
        break;
    }
  }

  template<int arch>
  __host__ __forceinline__
  void all2all(const cuda::std::byte* __restrict__ const& src,
    cuda::std::byte* __restrict__ const& dst, const size_t& bytes, Context& ctx, cudaStream_t stream) {
#if defined(PURLIN_NVTX) && PURLIN_NVTX
    const PurlinRange range{"purlin::all2all", nvtx3::payload{static_cast<uint64_t>(bytes)}};
#endif
    if (bytes == 0 || ctx.world == 1) return;
    constexpr auto nArch = purlin::normalizeArch<arch>();
    dispatchAll2All<DataLayout::scattered, nArch>
      (src, dst, bytes, bytes, nullptr, nullptr, ctx, stream);
  }

  template<int arch>
  __host__ __forceinline__
  void all2allV(const cuda::std::byte* __restrict__ const& src,
    cuda::std::byte* __restrict__ const& dst, const size_t* __restrict__ const& inSplits,
    const size_t* __restrict__ const& outSplits, Context& ctx, cudaStream_t stream) {
    const auto bytes = ctx.vState.bytes;
#if defined(PURLIN_NVTX) && PURLIN_NVTX
    const PurlinRange range{"purlin::all2allV", nvtx3::payload{static_cast<uint64_t>(ctx.vState.totalBytes)}};
#endif
    if (ctx.world == 1) return;
    constexpr auto nArch = purlin::normalizeArch<arch>();
    dispatchAll2All<DataLayout::scatteredV, nArch>
      (src, dst, bytes, ctx.vState.maxOutBytes, inSplits, outSplits, ctx, stream);
  }
}
#endif // PURLIN_ALL2ALL_CUH
