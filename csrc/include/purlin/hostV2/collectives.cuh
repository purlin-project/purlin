//
// Created by osayamen on 12/6/26.
//

#ifndef PURLIN_COLLECTIVES_CUH
#define PURLIN_COLLECTIVES_CUH
#include <algorithm>
#include <stdexcept>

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
    const int stageBlocks = 0;
    const unsigned chunkSize = 0;
  };
  template<
    typename Transformation,
    typename Element = void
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
      .headBlocks = kArgs.headBlocks,
      .stageBlocks = kArgs.stageBlocks,
      .chunkSize = kArgs.chunkSize,
    };
    Transformation::template run<Element>(args, ctx);
  }

  template<typename Coll, typename Element = void>
  __host__ __forceinline__
  void callKernel(const Args kArgs, const Context& ctx, cudaStream_t stream) {
    const int blocks = kArgs.blocks;
    const auto smem = Coll::smemBytes(ctx.world);
    ensureOptIn<SNACKernel<Coll, Element>>(smem);
    SNACKernel<Coll, Element><<<blocks, Coll::AtomType::THREADS, smem, stream>>>(kArgs, ctx);
  }

  using enum DataLayout;
  using enum ConsumeOp;
  using enum ReduceOp;

  namespace detail {
    template<DataLayout input>
    __host__ __forceinline__
    void launchChunked(size_t shardBytes, const Context& ctx, size_t alignment, const auto& launch) {
      constexpr size_t MiB = 1024UL * 1024;
      const size_t shards = input == scattered ? static_cast<size_t>(ctx.world_l) : 1;
      const size_t capacity = ctx.stagingTRSize / shards;
      const size_t minChunk = std::max(MIN_CHUNK_SIZE,
        cuda::round_up(cuda::ceil_div(2 * MiB, shards), MAX_ACCESS_ALIGNMENT));
      const size_t maxChunk = std::max(MIN_CHUNK_SIZE,
        cuda::round_down(8 * MiB / shards, MAX_ACCESS_ALIGNMENT));

      // Target four resident rounds or eight reusable slots per staging region.
      const size_t target = cuda::round_up(cuda::ceil_div(shardBytes, 4), alignment);
      const size_t chunk = std::clamp(target, minChunk, maxChunk);
      if (shardBytes > capacity || shardBytes > MAX_CHUNKS * chunk) [[unlikely]] {
        const size_t slot = std::max(cuda::round_down(capacity / 8, alignment), MIN_CHUNK_SIZE);
        launch.template operator()<StagingMode::cyclic>(std::min(slot, cuda::round_down(capacity, MAX_ACCESS_ALIGNMENT)));
      } else {
        launch.template operator()<StagingMode::resident>(chunk);
      }
    }

    template<
      int arch,
      ConsumeOp op,
      DataLayout input,
      DataLayout output,
      typename Element = void,
      ReduceOp ro = add,
      MemType memType = MemType::unicast
    >
    __host__ __forceinline__
    void launchUniform(const cuda::std::byte* src,
      cuda::std::byte* dst, size_t bytes,
      const Context& ctx, cudaStream_t stream) {
      const size_t totalBytes = bytes * ctx.world;
      if (totalBytes <= HardwareInfo<arch>::BDP) {
        // latency
        using LR = Policy<arch, Regime::latency>;
        using AtomLR = Atom<700, Configuration<LR::THREADS, LR::ALIGNMENT, UNUSED, UNUSED,
          LR::UNROLL_FACTOR, LR::WORLD_UNROLL, LR::ALIGNMENT>>;
        using Coll = SNAC<AtomLR, PolicyLR, op, input, output, ro>;
        constexpr auto tileBytes = LR::THREADS * sizeof(LRP::RT);
        const auto tiles = (output == scattered || output == transposed)
          ? cuda::ceil_div(bytes, tileBytes) * ctx.world
          : cuda::ceil_div(totalBytes, tileBytes);
        const int blocks = static_cast<int>(std::min(tiles, MAX_LR_CTAS));
        callKernel<Coll, Element>({.src = src, .dst = dst, .bytes = bytes,
          .blocks = cuda::fast_mod_div{blocks}}, ctx, stream);
        return;
      }
      // throughput
      using TR = Policy<arch, Regime::throughput>;
      using AtomTR = Atom<arch, Configuration<TR::THREADS, TR::ALIGNMENT, TR::ATOM_PIPE_STAGES,
        TR::ATOM_ELEMS_PER_THREAD, UNUSED, AUTO, MAX_ACCESS_ALIGNMENT, memType,
        op == reduce ? TR::ATOM_PIPE_STAGES : AUTO>>;
      constexpr int blocks = TR::STAGING_CTAS + TR::CONSUMER_CTAS;
      constexpr size_t alignment = TR::ATOM_STAGE_BYTES * std::max(TR::STAGING_CTAS, TR::CONSUMER_CTAS);
      const auto launch = [&]<StagingMode staging>(size_t chunk) {
        using TPolicy = TransformationPolicy<DYNAMIC_CHUNK_SIZE, TR::BDP, staging>;
        using Coll = SNAC<AtomTR, TPolicy, op, input, output, ro>;
        const int stageBlocks = input == scattered && cuda::ceil_div(bytes, chunk) >= 8
          ? blocks / 2 : TR::STAGING_CTAS;
        callKernel<Coll, Element>({.src = src, .dst = dst, .bytes = bytes,
          .blocks = cuda::fast_mod_div{blocks}, .stageBlocks = stageBlocks,
          .chunkSize = static_cast<unsigned>(chunk)}, ctx, stream);
      };
      launchChunked<input>(bytes, ctx, alignment, launch);
    }
  }

  template<int arch>
  __host__ __forceinline__
  void allGather(const cuda::std::byte* __restrict__ const& src,
    cuda::std::byte* __restrict__ const& dst, const size_t& bytes,
    const Context& ctx, cudaStream_t stream) {
    detail::launchUniform<normalizeArch<arch>(), copy, packed, scattered>(src, dst, bytes, ctx, stream);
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
    ReduceOp ro
  >
  __host__ __forceinline__
  void reduceScatter(const cuda::std::byte* __restrict__ const& src, cuda::std::byte* __restrict__ const& dst,
    const size_t& bytes, const Context& ctx, cudaStream_t stream) {
    detail::launchUniform<normalizeArch<arch>(), reduce, scattered, packed, Element, ro>(
      src, dst, bytes, ctx, stream);
  }
  template<
    int arch,
    typename Element,
    ReduceOp ro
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
    constexpr auto nArch = normalizeArch<arch>();
    const int world = ctx.world;
    const size_t shardBytes = bytes / ctx.world_l;
    if (bytes <= HardwareInfo<nArch>::BDP) {
      using LR = Policy<nArch, Regime::latency>;
      using AtomLR = Atom<700, Configuration<128,
      LR::ALIGNMENT, UNUSED, UNUSED, LR::UNROLL_FACTOR, LR::WORLD_UNROLL, LR::ALIGNMENT>
      >;
      constexpr auto tileBytes = AtomLR::THREADS * sizeof(LRP::RT);
      const size_t composedMinBytes = (world == 4 || (nArch == 1000 && world == 8))
        ? 128UL * 1024 : 64UL * 1024;
      if (world >= 4 && bytes >= composedMinBytes && bytes % (world * sizeof(LRP::RT)) == 0 &&
          shardBytes <= ctx.packetStride / 4) {
        using CollComposed = Compose<
          SNAC<AtomLR, PolicyLR, reduce, scattered, packed, ro>,
          SNAC<AtomLR, PolicyLR, copy, packed, scattered, ro>
        >;
        const auto tiles = cuda::ceil_div(shardBytes, tileBytes);
        const int headBlocks = static_cast<int>(std::min(tiles, MAX_LR_CTAS / 2));
        const int blocks = static_cast<int>(std::min(tiles * world, MAX_LR_CTAS));
        callKernel<CollComposed, Element>({.src = src, .dst = dst, .bytes = bytes,
          .blocks = cuda::fast_mod_div{blocks}, .headBlocks = headBlocks}, ctx, stream);
        return;
      }
      if (bytes <= ctx.packetStride / 2 && bytes % sizeof(LRP::RT) == 0) {
        using CollPacked = SNAC<AtomLR, PolicyLR, reduce, packed, packed, ro>;
        const auto tiles = cuda::ceil_div(bytes, tileBytes);
        const int blocks = static_cast<int>(std::min(tiles, MAX_LR_CTAS));
        callKernel<CollPacked, Element>({.src = src, .dst = dst, .bytes = bytes,
          .blocks = cuda::fast_mod_div{blocks}}, ctx, stream);
        return;
      }
    }

    using TR = Policy<nArch, Regime::throughput>;
    if (bytes % (world * MAX_ACCESS_ALIGNMENT) != 0) {
      throw std::invalid_argument("Composed AllReduce requires equal, aligned shards");
    }
    static_assert(TR::CONSUMER_CTAS % 2 == 0 && TR::STAGING_CTAS % 2 == 0);
    constexpr int blocks = TR::STAGING_CTAS + TR::CONSUMER_CTAS;
    const auto launch = [&]<MemType memType>() {
      using AtomTR = Atom<nArch, Configuration<TR::THREADS, TR::ALIGNMENT, TR::ATOM_PIPE_STAGES,
        TR::ATOM_ELEMS_PER_THREAD, UNUSED, AUTO, MAX_ACCESS_ALIGNMENT, memType, TR::ATOM_PIPE_STAGES>>;
      constexpr bool localGather = memType == MemType::multimem;
      constexpr int stageBlocks = localGather ? TR::STAGING_CTAS / 2 : TR::STAGING_CTAS;
      constexpr int reduceBlocks = localGather ? TR::CONSUMER_CTAS : TR::CONSUMER_CTAS / 2;
      constexpr int headBlocks = stageBlocks + reduceBlocks;
      const auto launchChunks = [&]<StagingMode staging>(size_t chunk) {
        using TPolicy = TransformationPolicy<DYNAMIC_CHUNK_SIZE, TR::BDP, staging>;
        using Coll = Compose<
          SNAC<AtomTR, TPolicy, reduce, scattered, packed, ro>,
          SNAC<AtomTR, TPolicy, copy, packed, scattered, ro>
        >;
        callKernel<Coll, Element>({.src = src, .dst = dst, .bytes = bytes,
          .blocks = cuda::fast_mod_div{blocks}, .headBlocks = headBlocks, .stageBlocks = stageBlocks,
          .chunkSize = static_cast<unsigned>(chunk)}, ctx, stream);
      };
      constexpr size_t alignment = TR::ATOM_STAGE_BYTES * std::max(stageBlocks, reduceBlocks);
      detail::launchChunked<scattered>(shardBytes, ctx, alignment, launchChunks);
    };
    if constexpr (mode == ReductionMode::nonDeterministic && multimemReducible<nArch, Element, ro>()) {
      if (ctx.mcStagingTR) {
        launch.template operator()<MemType::multimem>();
        return;
      }
    }
    launch.template operator()<MemType::unicast>();
  }

  template<int arch>
  __host__ __forceinline__
  void all2all(const cuda::std::byte* __restrict__ const& src,
    cuda::std::byte* __restrict__ const& dst, const size_t& bytes, Context& ctx, cudaStream_t stream) {
    detail::launchUniform<normalizeArch<arch>(), copy, scattered, transposed>(src, dst, bytes, ctx, stream);
  }

  template<int arch>
  __host__ __forceinline__
  void all2allV(const cuda::std::byte* __restrict__ const& src,
    cuda::std::byte* __restrict__ const& dst, const size_t* __restrict__ const& inSplits,
    const size_t* __restrict__ const& outSplits, Context& ctx, cudaStream_t stream) {

  }
}
#endif //PURLIN_COLLECTIVES_CUH
