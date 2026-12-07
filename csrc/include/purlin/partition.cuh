//
// Created by osayamen on 5/25/26.
//

#ifndef PURLIN_PARTITION_CUH
#define PURLIN_PARTITION_CUH
#include "static_for.cuh"
#include "math.cuh"
#include "constants.cuh"
namespace purlin {
  __host__ __device__ __forceinline__
  constexpr size_t alignUp(const size_t offset, const size_t alignment) {
    return ((offset + alignment - 1) / alignment) * alignment;
  }

  struct PartitionResult {
    const size_t bytes;
    const size_t startOffset;
  };
  struct PeerBlock {
    int peer;
    const int intraIdx;
    const int blockSetSize;
  };
  constexpr auto WEIGHTED_PEER_BLOCK_STATE_BYTES = MAX_RANKS_PER_DOMAIN * (sizeof(size_t) + 2 * sizeof(int));

  template<typename T>
  __device__ __forceinline__
  void prefixSum(const T* __restrict__ inputs, T* __restrict__ offsets, int n) {
    if (threadIdx.x >= WARP_SIZE) return;
    const auto lane = cuda::ptx::get_sreg_laneid();
    T carry = 0;
    for (int first = 0; first < n; first += WARP_SIZE) {
      const int index = first + lane;
      T sum = index > 0 && index < n ? inputs[index - 1] : T{0};
      purlin::static_for<cuda::ilog2(WARP_SIZE)>([&](auto step) {
        constexpr int distance = 1 << step;
        const T left = __shfl_up_sync(0xffffffff, sum, distance);
        if (lane >= distance) sum += left;
      });
      if (index < n) offsets[index] = carry + sum;
      if (n - first <= WARP_SIZE) break;
      carry += __shfl_sync(0xffffffff, sum, WARP_SIZE - 1);
    }
  }

  __device__ __forceinline__
  static auto mapPeerBlock(const int bIdx, const int blockSetSize) {
    return PeerBlock{
      .peer = bIdx / blockSetSize,
      .intraIdx = bIdx % blockSetSize,
      .blockSetSize = blockSetSize,
    };
  }
  template<typename WT>
  __device__ __forceinline__
  static auto mapPeerBlock(const int bIdx, const int blockSetSize, const int rank, const WT& world) {
    static_assert(cuda::std::is_same_v<WT, int> || cuda::std::is_same_v<WT, cuda::fast_mod_div<int, true>>);
    const auto peer = ((bIdx / blockSetSize) + rank + 1) % world;
    return PeerBlock{
      .peer = peer,
      .intraIdx = bIdx % blockSetSize,
      .blockSetSize = blockSetSize,
    };
  }

  // Uneven per-peer split for worlds that do not divide the block count
  template<typename WT>
  __device__ __forceinline__
  static auto mapPeerBlockUneven(const int bIdx, const int blocks, const WT& world) {
    static_assert(cuda::std::is_same_v<WT, int> || cuda::std::is_same_v<WT, cuda::fast_mod_div<int, true>>);
    const int base = blocks / world;
    const int rem = blocks % world;
    const int pivot = rem * (base + 1);
    if (bIdx < pivot) {
      return PeerBlock{
        .peer = bIdx / (base + 1),
        .intraIdx = bIdx % (base + 1),
        .blockSetSize = base + 1,
      };
    }
    const int shifted = bIdx - pivot;
    return PeerBlock{
      .peer = rem + shifted / base,
      .intraIdx = shifted % base,
      .blockSetSize = base,
    };
  }

  template<typename WT>
  __device__ __forceinline__
  constexpr auto isSkewed(const size_t& totalBytes, const size_t& maxBytes, const WT& world) {
    return maxBytes >= 2 * (totalBytes / world);
  }
  template<int arch = 700, typename WT>
  __device__ __forceinline__
  static auto mapWeightedPeerBlock(const int bIdx, const int consumerBlocks,
    const size_t* __restrict__ const& sizes,
    cuda::std::byte* __restrict__ const& workspace,
    const WT& world) {
    static_assert(cuda::std::is_same_v<WT, int> || cuda::std::is_same_v<WT, cuda::fast_mod_div<int, true>>);
    constexpr WarpReduce<arch, ReduceOp::add> sum{};
    auto* __restrict__ remainders = reinterpret_cast<size_t*>(workspace);
    auto* __restrict__ blockCounts = reinterpret_cast<int*>(remainders + MAX_RANKS_PER_DOMAIN);
    auto* __restrict__ blockOffsets = blockCounts + MAX_RANKS_PER_DOMAIN;
    const int worldI = world;
    const auto laneId = static_cast<int>(cuda::ptx::get_sreg_laneid());
    const auto warpId = static_cast<int>(threadIdx.x / WARP_SIZE);
    if (warpId == 0) {
      size_t localBytes = 0;
      int localNonzeroPeers = 0;
      for (int peer = laneId; peer < worldI; peer += WARP_SIZE) {
        const auto peerBytes = sizes[peer];
        localBytes += peerBytes;
        localNonzeroPeers += peerBytes > 0;
        blockCounts[peer] = 0;
        remainders[peer] = 0;
      }
      const auto totalBytes = sum(localBytes);
      const auto nonzeroPeers = sum(localNonzeroPeers);
      __syncwarp();

      if (totalBytes == 0 || consumerBlocks <= 0) {
        if (!laneId) {
          blockCounts[0] = consumerBlocks;
        }
      }
      else if (consumerBlocks >= nonzeroPeers) {
        const auto remainingBlocks = consumerBlocks - nonzeroPeers;
        int localBlocks = 0;
        for (int peer = laneId; peer < worldI; peer += WARP_SIZE) {
          const auto peerBytes = sizes[peer];
          if (peerBytes > 0) {
            const auto weightedBlocks = static_cast<size_t>(remainingBlocks) * peerBytes;
            const auto extraBlocks = static_cast<int>(weightedBlocks / totalBytes);
            const auto peerBlocks = 1 + extraBlocks;
            localBlocks += peerBlocks;
            blockCounts[peer] = peerBlocks;
            remainders[peer] = weightedBlocks - static_cast<size_t>(extraBlocks) * totalBytes;
          }
        }
        const auto assignedBlocks = sum(localBlocks);
        __syncwarp();
        for (int leftover = consumerBlocks - assignedBlocks; !laneId && leftover > 0; --leftover) {
          int bestPeer = -1;
          size_t bestRemainder = 0;
          for (int peer = 0; peer < worldI; ++peer) {
            if (sizes[peer] > 0 && (bestPeer < 0 || remainders[peer] > bestRemainder)) {
              bestPeer = peer;
              bestRemainder = remainders[peer];
            }
          }
          blockCounts[bestPeer]++;
          remainders[bestPeer] = 0;
        }
      }
      else {
        for (int block = 0; !laneId && block < consumerBlocks; ++block) {
          int bestPeer = -1;
          size_t bestBytes = 0;
          for (int peer = 0; peer < worldI; ++peer) {
            if (!blockCounts[peer] && sizes[peer] > bestBytes) {
              bestPeer = peer;
              bestBytes = sizes[peer];
            }
          }
          blockCounts[bestPeer] = 1;
        }
      }

      __syncwarp();
      prefixSum(blockCounts, blockOffsets, worldI);
    }
    __syncthreads();

    int peer = 0;
    int intraIdx = bIdx;
    int blockSetSize = blockCounts[0];
    for (int p = 0; p < worldI; ++p) {
      const auto blockOffset = blockOffsets[p];
      const auto peerBlocks = blockCounts[p];
      if (bIdx >= blockOffset && bIdx < blockOffset + peerBlocks) {
        peer = p;
        intraIdx = bIdx - blockOffset;
        blockSetSize = peerBlocks;
        break;
      }
    }
    __syncthreads();
    return PeerBlock{
      .peer = peer,
      .intraIdx = intraIdx,
      .blockSetSize = blockSetSize,
    };
  }

  template<int AlignmentBytes, typename BT = int>
  __device__ __forceinline__
  constexpr auto partition(const size_t& bytes, const BT& blocks, const int& bIdx) {
    static_assert(cuda::std::is_integral_v<BT> || cuda::std::is_same_v<cuda::fast_mod_div<long int>, BT>);
    const long int scaledChunkSize = bytes / AlignmentBytes;
    const auto ctaBaseChunk = static_cast<size_t>(scaledChunkSize / blocks);
    const auto ctaResidue = static_cast<int>(scaledChunkSize % blocks);
    const auto ctaChunk = ctaBaseChunk + (bIdx < ctaResidue);
    const auto offsetElems = ctaBaseChunk * bIdx + cuda::std::min(bIdx, ctaResidue);
    const auto startOffset = offsetElems * AlignmentBytes;
    const size_t bytesSliced = static_cast<size_t>(ctaChunk) * AlignmentBytes;
    return PartitionResult{
      .bytes = bytesSliced,
      .startOffset = startOffset
    };
  }
  template<size_t bytes, int blocks, int AlignmentBytes>
  __device__ __forceinline__
  constexpr auto partition(const int& bIdx) {
    return partition<AlignmentBytes>(bytes, blocks, bIdx);
  }
  template<size_t bytes, int AlignmentBytes, typename BT = int>
  __device__ __forceinline__
  constexpr auto partition(const BT& blocks, const int& bIdx) {
    return partition<AlignmentBytes>(bytes, blocks, bIdx);
  }
  template<int blocks, int AlignmentBytes>
  __device__ __forceinline__
  constexpr auto partition(const size_t& bytes, const int& bIdx) {
    return partition<AlignmentBytes>(bytes, blocks, bIdx);
  }
}
#endif //PURLIN_PARTITION_CUH
