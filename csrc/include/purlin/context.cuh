//
// Created by Osayamen on 4/16/26.
//

#ifndef PURLIN_CONTEXT_CUH
#define PURLIN_CONTEXT_CUH
#include <cuda/cmath>
#include "packet.cuh"
namespace purlin {
  struct VState {
    size_t maxOutBytes = 0; // max size across all output splits
    size_t maxBytes = 0; // max size across all sizes
    size_t totalBytes = 0; // sum of all input sizes
    size_t totalOutBytes = 0;
    size_t offset = 0; // this rank's offset
    size_t bytes = 0; // this rank's size
  };
  struct Context {
    cuda::std::byte** stagingLR = nullptr; // [2, PACKET_EPOCH_BYTES], symmetric
    cuda::std::byte** staging = nullptr; // [2, stagingTRSize], symmetric
    cuda::std::byte* mcStagingTR = nullptr; // multicast (NVLS) mapping of staging, or null
    uint64_t** stageEndSignals = nullptr; // [world], symmetric
    uint64_t** headEndSignals = nullptr; // [world], symmetric
    uint64_t** tailEndSignals = nullptr; // [world], symmetric
    uint64_t* epochs = nullptr; // [MAX_NUM_CTAS]
    uint32_t* stageChunkArrivals = nullptr; // [maxChunks]
    uint32_t* headChunkArrivals = nullptr; // [maxChunks]
    uint32_t* tailChunkArrivals = nullptr; // [maxChunks]
    size_t stagingTRSize = 0;
    size_t packetStride = 0;
    /*state for variable length collectives*/
    LRP** varLenSignals = nullptr; // [2, world]
    size_t* sizes = nullptr;
    VState vState;
    /**************************************/
    cuda::fast_mod_div<int, true> world{2}; // must be > 1
    cuda::fast_mod_div<size_t, true> world_l{2}; // API compatibility
    int rank = 0;
    static_assert(cuda::std::is_trivially_copyable_v<cuda::fast_mod_div<int>>);
  };
}
#endif //PURLIN_CONTEXT_CUH
