//
// Created by osayamen on 5/25/26.
//

#ifndef PURLIN_SIGNAL_CUH
#define PURLIN_SIGNAL_CUH
namespace purlin {
  struct EpochState {
    const uint64_t epoch;
    const uint64_t nextEpoch;
    const uint senseBit;
    const size_t trStagingPrefix;
    const size_t lrStagingPrefix;
  };
  __device__ __forceinline__
  static auto makeEpochState(const Context& ctx, const int& bIdx) {
    const auto epoch = ctx.epochs[bIdx];
    const auto senseBit = static_cast<uint>(epoch % 2);
    return EpochState{
      .epoch = epoch,
      .nextEpoch = epoch + static_cast<uint64_t>(1),
      .senseBit = senseBit,
      .trStagingPrefix = ctx.stagingTRSize * senseBit,
      .lrStagingPrefix = senseBit * PACKET_EPOCH_BYTES,
    };
  }
  template<typename PurlinAtom>
  __device__ __forceinline__
  static void markEpoch(const Context& ctx, int cta, int blocks, uint64_t flag) {
    if (threadIdx.x == 0) ctx.epochs[cta] = flag;
    // Keep unused slots current for larger launches with contiguous writes.
    const int tid = cta * PurlinAtom::THREADS + threadIdx.x;
    for (int i = blocks + tid; i < static_cast<int>(MAX_NUM_CTAS); i += blocks * PurlinAtom::THREADS) {
      ctx.epochs[i] = flag;
    }
  }
  // forcing the update value to be odd is necessary to ensure epoch % 2 always alternates
  __device__ __forceinline__
  static uint64_t chunkedNextEpoch(const uint64_t& epoch, const uint64_t& advance) {
    return epoch + (advance | 1);
  }
  __device__ __forceinline__
  static void waitUntilAtLeast(uint64_t* __restrict__ const& signal, const uint64_t flag) {
    uint64_t value;
    do {
      asm volatile("ld.relaxed.sys.global.u64 %0, [%1];"
        : "=l"(value) : "l"(signal) : "memory");
    } while (value < flag);
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
      : "=l"(value) : "l"(signal) : "memory");
  }
  __device__ __forceinline__
  static void signalOne(uint64_t* __restrict__ const& signal, const uint64_t& v) {
    asm volatile("st.release.sys.global.b64 [%0], %1;"
      :: "l"(signal), "l"(v) : "memory");
  }
  __device__ __forceinline__
  static bool lastArrival(uint32_t* __restrict__ const& counter, const int blockSetSize) {
    int last = blockSetSize == 1 ? 1 : 0;
    // below lets the compiler avoid emitting some warp collective instructions
    const auto laneId = cuda::ptx::get_sreg_laneid();
    if (blockSetSize > 1 && !laneId) {
      uint32_t arrivals;
      asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], %2;"
        : "=r"(arrivals) : "l"(counter), "r"(1) : "memory");
      last = arrivals + 1 == blockSetSize;
      if (last) {
        asm volatile("st.relaxed.gpu.global.b32 [%0], %1;"
          :: "l"(counter), "r"(0) : "memory");
      }
    }
    __syncwarp();
    return __shfl_sync(0xffffffff, last, 0);
  }
}
#endif //PURLIN_SIGNAL_CUH
