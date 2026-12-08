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
    cudaStream_t stream) {
    constexpr auto kS = reductionSmemBytes<PurlinAtom>;
    constexpr int gather = path == AllReducePath::composed ? TPolicy::GATHER_BLOCKS : 0;
    const size_t shard = path == AllReducePath::composed ? bytes / ctx.world_l : bytes;
    const int blocks = getTRBlocks<PurlinAtom>(shard, TPolicy::STAGE_BLOCKS + gather);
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
      if (partitionWindow && bytes % shardAlignment == 0 && bytes / ctx.world_l <= ctx.packetStride / 4) {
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

    if (bytes <= Policy::LATENCY_THRESHOLD && bytes <= ctx.packetStride / 2) {
      launchLatency.template operator()<AllReducePath::direct, Policy::LR_DIRECT_THREADS>();
      return;
    }

    constexpr int depth = Policy::CHUNKED_PIPE_STAGES > 0 ? Policy::CHUNKED_PIPE_STAGES : Policy::PIPE_STAGES;
    using Config = Configuration<Policy::THREADS, alignment, depth, Policy::STAGE_EXTENT,
      Policy::UNROLL_FACTOR, Policy::WORLD_UNROLL>;
    using AtomTR = Atom<NArch, Config>;
    constexpr int puts = Policy::STAGE_BLOCKS;
    constexpr int gathers = Policy::GATHER_BLOCKS < consumerLimit<AtomTR> ? Policy::GATHER_BLOCKS : consumerLimit<AtomTR>;
    const bool composed = World != 2 && bytes % (static_cast<size_t>(ctx.world) * Config::GMEM_ACCESS_ALIGNMENT_BYTES) == 0;
    const auto launch = [&]<size_t chunk, StagingMode staging, int mmDepth> {
      using Schedule = CollectiveConfig<puts, gathers, chunk, 0, staging>;
      if constexpr (mode == ReductionMode::nonDeterministic && multimemReducible<NArch, Element, ro>()) {
        if (composed && ctx.mcStagingTR) {
          using MM = Atom<NArch, WithMultimem<Config, mmDepth>>;
          launchAllReduceThroughput<MM, Element, Schedule, AllReducePath::composed, ro>(src, dst, bytes, ctx, stream);
          return;
        }
      }
      if (composed) {
        launchAllReduceThroughput<AtomTR, Element, Schedule, AllReducePath::composed, ro>(src, dst, bytes, ctx, stream);
      } else {
        launchAllReduceThroughput<AtomTR, Element, Schedule, AllReducePath::direct, ro>(src, dst, bytes, ctx, stream);
      }
    };
    constexpr size_t large = Policy::CHUNK_SIZE_LARGE ? Policy::CHUNK_SIZE_LARGE : Policy::CHUNK_SIZE;
    if (bytes > ctx.stagingTRSize) {
      constexpr size_t chunk = Policy::CYCLIC_CHUNK_SIZE ? Policy::CYCLIC_CHUNK_SIZE : large;
      launch.template operator()<chunk, StagingMode::cyclic, Policy::MM_DEPTH>();
    } else if (bytes >= Policy::LARGE_CHUNK_MIN_BYTES) {
      launch.template operator()<large, StagingMode::resident, Policy::MM_DEPTH>();
    } else if (bytes >= Policy::MID_CHUNK_MIN_BYTES) {
      constexpr size_t mid = Policy::CHUNK_SIZE_MID ? Policy::CHUNK_SIZE_MID : Policy::CHUNK_SIZE;
      launch.template operator()<mid, StagingMode::resident, Policy::PACED_MM_DEPTH>();
    } else {
      launch.template operator()<Policy::CHUNK_SIZE, StagingMode::resident, Policy::PACED_MM_DEPTH>();
    }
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
