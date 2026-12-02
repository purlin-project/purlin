#ifndef PURLIN_ARGS_CUH
#define PURLIN_ARGS_CUH
#include <mutex>
#include <stdexcept>
#if !defined(CHECK_CUDA)
#  define CHECK_CUDA(e)                                      \
do {                                                         \
    cudaError_t code = (e);                                  \
    if (code != cudaSuccess) {                               \
        fprintf(stderr, "<%s:%d> %s:\n    %s: %s\n",         \
            __FILE__, __LINE__, #e,                          \
            cudaGetErrorName(code),                          \
            cudaGetErrorString(code));                       \
        fflush(stderr);                                      \
        exit(1);                                             \
    }                                                        \
} while (0);
#endif
namespace purlin {
  static constexpr auto SMEM_ALIGNMENT = 128;
  struct Args {
    const cuda::std::byte* const src;
    cuda::std::byte* const dst;
    const size_t bytes = 0;
    const cuda::fast_mod_div<long int> blocks;
    const int headBlocks = 0;
  };

  template<int threads, int cap = MAX_NUM_CTAS>
  __host__ __forceinline__
  int getLRBlocks(size_t bytes) {
    return static_cast<int>(cuda::std::min(cuda::ceil_div(bytes, threads * sizeof(LRP::RT)), size_t{cap}));
  }

  template<int threads>
  __host__ __forceinline__
  int getLRCopyBlocks(size_t maxPeerBytes, size_t workBytes, int peers) {
    const int tilesByPeer = peers * getLRBlocks<threads>(maxPeerBytes);
    const int tilesBySum = getLRBlocks<threads>(workBytes) + peers - 1;
    return cuda::std::clamp(cuda::std::min(tilesByPeer, tilesBySum), 1, static_cast<int>(MAX_NUM_CTAS));
  }

  template<typename PurlinAtom>
  consteval size_t vectorIterationBytes() {
    return static_cast<size_t>(PurlinAtom::THREADS) *
      PurlinAtom::GMEM_ACCESS_ALIGNMENT_BYTES * PurlinAtom::BaseConfig::UNROLL_FACTOR;
  }
  template<typename PurlinAtom>
  consteval size_t gridPipelineBytes() {
    return PurlinAtom::RED_PIPELINE_BYTES > 0 ?
      static_cast<size_t>(PurlinAtom::RED_PIPELINE_BYTES) : vectorIterationBytes<PurlinAtom>();
  }
  template<typename PurlinAtom>
  consteval size_t gridStageBytes() {
    return PurlinAtom::STAGE_BYTES > 0 ?
      static_cast<size_t>(PurlinAtom::STAGE_BYTES) : vectorIterationBytes<PurlinAtom>();
  }

  template<typename PurlinAtom>
  __host__ __forceinline__
  constexpr auto getTRBlocks(const size_t& bytes, const int& putBlocks, const int& maxBlocks,
    const int& world) {
    const auto guardGrid = [](const int blocks) {
      if (blocks > static_cast<int>(MAX_NUM_CTAS)) {
        throw std::runtime_error("grid of " + std::to_string(blocks) +
          " blocks exceeds MAX_NUM_CTAS (" + std::to_string(MAX_NUM_CTAS) +
          "); lower the put/consumer block tuning");
      }
      return blocks;
    };
    auto blocksNeeded = cuda::std::min(bytes / gridPipelineBytes<PurlinAtom>(),
      bytes / (world * gridStageBytes<PurlinAtom>()));
    blocksNeeded = cuda::std::min(blocksNeeded, static_cast<size_t>(maxBlocks));
    if (blocksNeeded < 1) {
      // Small transfers do not have enough work to fill the pipeline.
      return guardGrid(putBlocks + static_cast<int>(cuda::std::min(cuda::ceil_div(bytes / world,
        static_cast<size_t>(PurlinAtom::THREADS) * PurlinAtom::BaseConfig::ALIGNMENT_BYTES),
        static_cast<size_t>(maxBlocks))));
    }
    return guardGrid(putBlocks + static_cast<int>(blocksNeeded));
  }

  __host__ __forceinline__
  auto cyclicSlotCount(const size_t& stagingTRSize, const size_t& chunkSize, const int& regions) {
    const auto slots = (stagingTRSize / static_cast<size_t>(regions)) / chunkSize;
    if (slots < 1) {
      throw std::runtime_error("staging is too small to hold one chunk per slot");
    }
    return static_cast<int>(slots > MAX_CHUNKS ? MAX_CHUNKS : slots);
  }
  __host__ __forceinline__
  auto cyclicContext(const Context& ctx, const size_t& chunkSize, const int& regions) {
    auto cyclicCtx = ctx;
    cyclicCtx.cyclicSlots = cuda::fast_mod_div<int>{cyclicSlotCount(ctx.stagingTRSize, chunkSize, regions)};
    return cyclicCtx;
  }

  template <auto Kernel, int smem>
  __host__ __forceinline__
  void ensureOptIn() {
    static std::once_flag flag;
    std::call_once(flag, [] {
      CHECK_CUDA(cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    });
  }
}
#endif // PURLIN_ARGS_CUH
