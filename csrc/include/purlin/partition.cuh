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

  template<int AlignmentBytes, typename BT = int>
  __device__ __forceinline__
  constexpr auto partition(const size_t& bytes, const BT& blocks, const int& bIdx) {
    static_assert(cuda::std::is_integral_v<BT> || cuda::std::is_same_v<cuda::fast_mod_div<long int>, BT>);
    const long int scaledChunkSize = bytes / AlignmentBytes;
    const auto ctaBaseChunk = static_cast<size_t>(scaledChunkSize / blocks);
    const auto ctaResidue = static_cast<int>(scaledChunkSize % blocks);
    const auto ctaChunk = ctaBaseChunk + (bIdx < ctaResidue);
    const auto offsetElems = ctaBaseChunk * bIdx + (bIdx < ctaResidue ? bIdx : ctaResidue);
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
