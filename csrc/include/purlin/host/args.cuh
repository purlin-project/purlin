#ifndef PURLIN_ARGS_CUH
#define PURLIN_ARGS_CUH
#include <cuda/std/algorithm>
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

  consteval int peerTableBytes(int tables) {
    return tables * MAX_RANKS_PER_DOMAIN * sizeof(size_t);
  }

  template<typename PurlinAtom>
  inline constexpr int reductionSmemBytes = PurlinAtom::COPY_PIPELINE_SMEM_BYTES > PurlinAtom::RED_PIPELINE_SMEM_BYTES ?
    PurlinAtom::COPY_PIPELINE_SMEM_BYTES : PurlinAtom::RED_PIPELINE_SMEM_BYTES;

  template<int threads, int cap = MAX_NUM_CTAS>
  __host__ __forceinline__
  int getLRBlocks(size_t bytes) {
    const size_t tiles = cuda::ceil_div(bytes, threads * sizeof(LRP::RT));
    return tiles == 0 ? 1 : tiles < static_cast<size_t>(cap) ? static_cast<int>(tiles) : cap;
  }

  template<int threads>
  __host__ __forceinline__
  int getLRCopyBlocks(size_t maxPeerBytes, size_t workBytes, int peers) {
    const int tilesByPeer = peers * getLRBlocks<threads>(maxPeerBytes);
    const int tilesBySum = getLRBlocks<threads>(workBytes) + peers - 1;
    const int tiles = tilesByPeer < tilesBySum ? tilesByPeer : tilesBySum;
    return tiles < 1 ? 1 : tiles < static_cast<int>(MAX_NUM_CTAS) ? tiles : static_cast<int>(MAX_NUM_CTAS);
  }

  template<typename PurlinAtom>
  inline constexpr int consumerLimit = PurlinAtom::NARCH >= 1000 ? 16 : 8;

  template<typename PurlinAtom>
  __host__ __forceinline__
  constexpr int getTRBlocks(size_t bytes, int putBlocks, int maxConsumers = consumerLimit<PurlinAtom>) {
    constexpr size_t stage = PurlinAtom::THREADS * PurlinAtom::BaseConfig::ELEMS_PER_THREAD *
      PurlinAtom::BaseConfig::ALIGNMENT_BYTES;
    const int available = static_cast<int>(MAX_NUM_CTAS) - putBlocks;
    if (available < 1) throw std::invalid_argument("The collective grid needs at least one consumer CTA");
    const int requested = maxConsumers > 0 && maxConsumers < consumerLimit<PurlinAtom> ?
      maxConsumers : consumerLimit<PurlinAtom>;
    const int cap = requested < available ? requested : available;
    const size_t tiles = cuda::ceil_div(bytes, stage);
    return putBlocks + (tiles == 0 ? 1 : tiles < static_cast<size_t>(cap) ? static_cast<int>(tiles) : cap);
  }

  template <auto Kernel, int smem>
  __host__ __forceinline__
  void ensureOptIn() {
    if constexpr (smem > 0) {
      static std::once_flag flag;
      std::call_once(flag, [] {
        CHECK_CUDA(cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      });
    }
  }
}
#endif // PURLIN_ARGS_CUH
