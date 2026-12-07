#ifndef PURLIN_ALLREDUCE_CUH
#define PURLIN_ALLREDUCE_CUH
#include <stdexcept>

#include "args.cuh"
#include "reduction.cuh"
#include "telemetry.cuh"
#include "codesign.cuh"
namespace purlin {
  template<typename PurlinAtom, typename Element, typename TPolicy,
    AllReducePath path, ReduceOp ro = ReduceOp::add>
  __launch_bounds__(PurlinAtom::THREADS, 1)
  __global__ void allReduceKernel(const __grid_constant__ Args kArgs, const __grid_constant__ Context ctx) {
    extern __shared__ __align__(SMEM_ALIGNMENT) cuda::std::byte workspace[];
    const SnacArgs<cuda::fast_mod_div<long int>> args{
      .dst = kArgs.dst,
      .src = kArgs.src,
      .bytes = kArgs.bytes,
      .workspace = workspace,
      .blocks = kArgs.blocks,
      .collBlocks = static_cast<int>(kArgs.blocks),
      .headBlocks = kArgs.headBlocks,
    };
    purlin::allReduce<PurlinAtom, TPolicy, path, ro, Element>(args, ctx);
  }

  template<typename PurlinAtom, typename Element, AllReducePath path, ReduceOp ro = ReduceOp::add>
  __host__ __forceinline__
  void launchAllReduceLatency(const cuda::std::byte* __restrict__ const& src,
    cuda::std::byte* __restrict__ const& dst, const size_t& bytes, const Context& ctx,
    cudaStream_t stream) {
    const auto capacity = path == AllReducePath::direct ? ctx.packetStride / 2 :
      (ctx.packetStride / 4) * static_cast<size_t>(ctx.world);
    if (bytes > capacity) {
      throw std::invalid_argument("AllReduce payload exceeds packet capacity");
    }
    constexpr int threads = PurlinAtom::THREADS;
    int headBlocks = 0;
    int blocks;
    if constexpr (path == AllReducePath::composed) {
      constexpr int cap = MAX_NUM_CTAS / 2;
      const size_t shardBytes = bytes / ctx.world_l;
      headBlocks = getLRBlocks<threads, cap>(shardBytes);
      const int tailBlocks = getLRBlocks<threads, cap>(bytes - shardBytes);
      blocks = headBlocks + tailBlocks;
    } else {
      blocks = getLRBlocks<threads>(bytes);
    }
    const Args kArgs{
      .src = src,
      .dst = dst,
      .bytes = bytes,
      .blocks = cuda::fast_mod_div<long int>{blocks},
      .headBlocks = headBlocks
    };
    allReduceKernel<PurlinAtom, Element, CollectiveConfigLR, path, ro>
      <<<blocks, PurlinAtom::THREADS, 0, stream>>>(kArgs, ctx);
  }

  template<typename PurlinAtom, typename Element, typename TPolicy, AllReducePath path,
    ReduceOp ro = ReduceOp::add>
  __host__ __forceinline__
  void launchAllReduceThroughput(const cuda::std::byte* __restrict__ const& src,
    cuda::std::byte* __restrict__ const& dst, const size_t& bytes, const Context& ctx,
    const int& gatherBlocks, const int& maxReduceBlocks, cudaStream_t stream) {
    constexpr auto seam = path == AllReducePath::composed ? Seam::head : Seam::none;
    constexpr auto kS = stagedReductionSmemBytes<PurlinAtom, TPolicy>(DataLayout::packed, seam);
    constexpr auto putBlocks = TPolicy::PUT_BLOCKS;
    const auto blocks = getTRBlocks<PurlinAtom>(
      bytes, putBlocks + gatherBlocks, maxReduceBlocks, ctx.world);
    const Args kArgs{
      .src = src,
      .dst = dst,
      .bytes = bytes,
      .blocks = cuda::fast_mod_div<long int>{blocks}
    };
    ensureOptIn<allReduceKernel<PurlinAtom, Element, TPolicy, path, ro>, kS>();
    allReduceKernel<PurlinAtom, Element, TPolicy, path, ro>
      <<<blocks, PurlinAtom::THREADS, kS, stream>>>(kArgs, ctx);
  }

  template<typename Element, int NArch, int World, ReduceOp ro = ReduceOp::add,
    ReductionMode mode = ReductionMode::nonDeterministic,
    typename Policy = host::AllReduceCodesign<NArch, World>>
  __host__ __forceinline__
  void allReduceTuned(const cuda::std::byte* __restrict__ const& src,
    cuda::std::byte* __restrict__ const& dst, const size_t& bytes, const Context& ctx, cudaStream_t stream) {
    constexpr auto alignment = 16;
    constexpr auto latencyWorldUnroll = Policy::WORLD_UNROLL == AUTO ?
      host::getWorldUnroll<World>() : Policy::WORLD_UNROLL;

    const auto launchLatency = [&]<AllReducePath path, int threads>() {
      using LRConfig = Configuration<threads, alignment, UNUSED, UNUSED, Policy::UNROLL_FACTOR, latencyWorldUnroll>;
      launchAllReduceLatency<Atom<NArch, LRConfig>, Element, path, ro>(
        src, dst, bytes, ctx, stream);
    };

    const auto partitionWindow = ctx.world >= 4 &&
      bytes >= Policy::LR_PARTITION_MIN_BYTES && bytes <= Policy::LR_PARTITION_MAX_BYTES;
    if constexpr (sizeof(Element) <= sizeof(LRP::RT)) {
      const auto shardAlignment = static_cast<size_t>(ctx.world) * sizeof(LRP::RT);
      if (partitionWindow) {
        if (bytes % shardAlignment != 0) {
          throw std::invalid_argument("Composed packet AllReduce requires bytes divisible by world * 8");
        }
        if (bytes <= Policy::LR_PARTITION_SMALL_MAX_BYTES) {
          launchLatency.template operator()<AllReducePath::composed, Policy::LR_PARTITION_SMALL_THREADS>();
        }
        else if (bytes >= Policy::LR_WIDE_MIN_BYTES) {
          launchLatency.template operator()<AllReducePath::composed, Policy::LR_WIDE_THREADS>();
        }
        else {
          launchLatency.template operator()<AllReducePath::composed, Policy::LR_THREADS>();
        }
        return;
      }
    }

    if (bytes <= Policy::LATENCY_THRESHOLD) {
      launchLatency.template operator()<AllReducePath::direct, Policy::LR_DIRECT_THREADS>();
      return;
    }

    using TRConfig = Configuration<
      Policy::THREADS,
      alignment,
      Policy::PIPE_STAGES,
      Policy::STAGE_EXTENT,
      Policy::UNROLL_FACTOR,
      Policy::WORLD_UNROLL
    >;
    using PurlinAtomTR = Atom<NArch, TRConfig>;
    // Large chunked transfers can trade fewer consumers for a deeper pipeline
    // while keeping roughly the same amount of data in flight.
    using TRConfigChunked = Configuration<
            Policy::THREADS,
      alignment,
      (Policy::CHUNKED_PIPE_STAGES > 0 ? Policy::CHUNKED_PIPE_STAGES : Policy::PIPE_STAGES),
      Policy::STAGE_EXTENT,
      Policy::UNROLL_FACTOR,
      Policy::WORLD_UNROLL
    >;
    using PurlinAtomTRChunked = Atom<NArch, TRConfigChunked>;
    using NonChunkedConfig = CollectiveConfig<
      CollectiveType::nonChunked,
      Policy::NON_CHUNKED_PUT_BLOCKS,
      Policy::GATHER_BLOCKS,
      Policy::CHUNK_SIZE
    >;
    using ChunkedConfig = CollectiveConfig<
      CollectiveType::chunked,
      Policy::CHUNKED_PUT_BLOCKS,
      Policy::GATHER_BLOCKS,
      Policy::CHUNK_SIZE
    >;
    using ChunkedMidConfig = CollectiveConfig<
      CollectiveType::chunked,
      Policy::CHUNKED_PUT_BLOCKS,
      Policy::GATHER_BLOCKS,
      (Policy::CHUNK_SIZE_MID > 0 ? Policy::CHUNK_SIZE_MID : Policy::CHUNK_SIZE)
    >;
    using ChunkedLargeConfig = CollectiveConfig<
      CollectiveType::chunked,
      Policy::CHUNKED_PUT_BLOCKS,
      Policy::GATHER_BLOCKS,
      (Policy::CHUNK_SIZE_LARGE > 0 ? Policy::CHUNK_SIZE_LARGE : Policy::CHUNK_SIZE)
    >;
    constexpr size_t nonChunkedMax = Policy::NON_CHUNKED_MAX_BYTES > 0 ?
      Policy::NON_CHUNKED_MAX_BYTES : Policy::CHUNK_SIZE;
    static_assert(Policy::MID_CHUNK_MIN_BYTES == static_cast<size_t>(-1) ||
      Policy::MID_CHUNK_MIN_BYTES <= Policy::LARGE_CHUNK_MIN_BYTES,
      "an enabled mid-chunk tier must sit at or below the large-chunk boundary");
    constexpr auto path = World == 2 ? AllReducePath::direct : AllReducePath::composed;
    constexpr auto gatherBlocks = Policy::GATHER_BLOCKS == UNUSED ? 0 : Policy::GATHER_BLOCKS;

    if (bytes > ctx.stagingTRSize) {
      // Each cyclic slot must drain before it can be reused, so larger slots can
      // work better here than in the resident chunked band.
      constexpr auto defaultCyclicChunk = Policy::CHUNK_SIZE_LARGE > 0 ?
        Policy::CHUNK_SIZE_LARGE : Policy::CHUNK_SIZE;
      constexpr auto cyclicChunk = Policy::CYCLIC_CHUNK_SIZE > 0 ?
        Policy::CYCLIC_CHUNK_SIZE : defaultCyclicChunk;
      const auto regions = path == AllReducePath::direct ? 1 : static_cast<int>(ctx.world);
      const auto launchCyclic = [&]<size_t ChunkSize> {
        using ChunkedCyclicConfig = CollectiveConfig<
          CollectiveType::chunked,
          Policy::CHUNKED_PUT_BLOCKS,
          Policy::GATHER_BLOCKS,
          ChunkSize,
          UNUSED,
          LAT_THRESHOLD_DEFAULT,
          StagingMode::cyclic
        >;
        const auto cyclicCtx = cyclicContext(ctx, ChunkSize, regions);
        if constexpr (mode == ReductionMode::nonDeterministic &&
                    path == AllReducePath::composed && multimemReducible<NArch, Element, ro>()) {
          if (ctx.mcStagingTR != nullptr && bytes % (static_cast<size_t>(ctx.world) * 16) == 0) {
            using AtomCyclicMM = Atom<NArch, WithMultimem<TRConfig, Policy::MM_DEPTH>>;
            constexpr auto residentMmConsumers = Policy::MM_CONSUMER_BLOCKS == AUTO ?
              Policy::MAX_CONSUMER_BLOCKS : Policy::MM_CONSUMER_BLOCKS;
            constexpr auto mmConsumers = Policy::CYCLIC_MM_CONSUMER_BLOCKS == AUTO ?
              residentMmConsumers : Policy::CYCLIC_MM_CONSUMER_BLOCKS;
            launchAllReduceThroughput<AtomCyclicMM, Element, ChunkedCyclicConfig, path, ro>(
              src, dst, bytes, cyclicCtx, gatherBlocks, mmConsumers, stream);
            return;
          }
        }
        launchAllReduceThroughput<PurlinAtomTRChunked, Element, ChunkedCyclicConfig, path, ro>(
          src, dst, bytes, cyclicCtx, gatherBlocks, Policy::MAX_CONSUMER_BLOCKS, stream);
      };
      if constexpr (NArch == 900 && World == 8 && cyclicChunk > defaultCyclicChunk) {
        if (ctx.stagingTRSize < MAX_STAGING_SIZE) {
          launchCyclic.template operator()<defaultCyclicChunk>();
          return;
        }
      }
      launchCyclic.template operator()<cyclicChunk>();
      return;
    }
    const auto dispatchThroughput = [&]<typename AtomTR>(
      const int fineReduceBlocks, const int largeReduceBlocks) {
      if (bytes <= nonChunkedMax) {
        launchAllReduceThroughput<AtomTR, Element, NonChunkedConfig, path, ro>(
          src, dst, bytes, ctx, gatherBlocks, fineReduceBlocks, stream);
      }
      else if (bytes >= Policy::LARGE_CHUNK_MIN_BYTES) {
        launchAllReduceThroughput<PurlinAtomTRChunked, Element, ChunkedLargeConfig, path, ro>(
          src, dst, bytes, ctx, gatherBlocks, largeReduceBlocks, stream);
      }
      else if (bytes >= Policy::MID_CHUNK_MIN_BYTES) {
        launchAllReduceThroughput<PurlinAtomTRChunked, Element, ChunkedMidConfig, path>(
          src, dst, bytes, ctx, gatherBlocks, fineReduceBlocks, stream);
      }
      else {
        launchAllReduceThroughput<PurlinAtomTRChunked, Element, ChunkedConfig, path, ro>(
          src, dst, bytes, ctx, gatherBlocks, fineReduceBlocks, stream);
      }
    };
    if constexpr (mode == ReductionMode::nonDeterministic &&
                  path == AllReducePath::composed && multimemReducible<NArch, Element, ro>()) {
      if (ctx.mcStagingTR != nullptr && bytes % (static_cast<size_t>(ctx.world) * 16) == 0) {
        using AtomLarge = Atom<NArch, WithMultimem<TRConfig, Policy::MM_DEPTH>>;
        using AtomPaced = Atom<NArch, WithMultimem<TRConfig, Policy::PACED_MM_DEPTH>>;
        constexpr auto mmConsumers = Policy::MM_CONSUMER_BLOCKS == AUTO ?
          Policy::MAX_CONSUMER_BLOCKS : Policy::MM_CONSUMER_BLOCKS;
        if (bytes <= nonChunkedMax) {
          launchAllReduceThroughput<AtomPaced, Element, NonChunkedConfig, path, ro>(
            src, dst, bytes, ctx, gatherBlocks, Policy::MAX_CONSUMER_BLOCKS, stream);
        }
        else if (bytes >= Policy::LARGE_CHUNK_MIN_BYTES) {
          launchAllReduceThroughput<AtomLarge, Element, ChunkedLargeConfig, path, ro>(
            src, dst, bytes, ctx, gatherBlocks, mmConsumers, stream);
        }
        else if (bytes >= Policy::MID_CHUNK_MIN_BYTES) {
          launchAllReduceThroughput<AtomPaced, Element, ChunkedMidConfig, path, ro>(
            src, dst, bytes, ctx, gatherBlocks, Policy::MAX_CONSUMER_BLOCKS, stream);
        }
        else {
          launchAllReduceThroughput<AtomPaced, Element, ChunkedConfig, path, ro>(
            src, dst, bytes, ctx, gatherBlocks, Policy::MAX_CONSUMER_BLOCKS, stream);
        }
        return;
      }
    }
    dispatchThroughput.template operator()<PurlinAtomTR>(
      Policy::MAX_CONSUMER_BLOCKS, Policy::MAX_CONSUMER_BLOCKS);
  }

  template<int arch, typename Element, ReduceOp ro = ReduceOp::add,
    ReductionMode mode = ReductionMode::nonDeterministic>
  __host__ __forceinline__
  void allReduce(const cuda::std::byte* __restrict__ const& src,
    cuda::std::byte* __restrict__ const& dst,
    const size_t& bytes, const Context& ctx, cudaStream_t stream) {
#if defined(PURLIN_NVTX) && PURLIN_NVTX
    const PurlinRange range{"purlin::allReduce", nvtx3::payload{static_cast<uint64_t>(bytes)}};
#endif
    if (bytes == 0 || ctx.world == 1) return;
    constexpr auto nArch = purlin::normalizeArch<arch>();
    switch (ctx.world) {
      case 2: allReduceTuned<Element, nArch, 2, ro, mode>(src, dst, bytes, ctx, stream); break;
      case 4: allReduceTuned<Element, nArch, 4, ro, mode>(src, dst, bytes, ctx, stream); break;
      case 8: allReduceTuned<Element, nArch, 8, ro, mode>(src, dst, bytes, ctx, stream); break;
      default: allReduceTuned<Element, nArch, host::FALLBACK, ro, mode>(src, dst, bytes, ctx, stream); break;
    }
  }
}
#endif // PURLIN_ALLREDUCE_CUH
