//
// Created by Osayamen on 4/7/26.
//

#ifndef PURLIN_BASE_CUH
#define PURLIN_BASE_CUH
#include <cuda/atomic>
#include <cuda/cmath>
#include <cuda/ptx>
#include <cuda/utility>

#include "configuration.cuh"
#include "math.cuh"
#include "packet.cuh"

namespace purlin {
  enum class ReductionMode {
    nonDeterministic = 0,
    deterministic = 1
  };
  // Select how allReduce is carried out. The direct path reduces the whole
  // payload on every rank: two ranks in the throughput regime, and the
  // full-buffer packet exchange in the latency regime. The composed path is a fused
  // reduceScatter followed by allGather.
  enum class AllReducePath {
    direct,
    composed
  };
  enum TensorType {
    bf16 = 0,
    fp16 = 1,
    fp8E4M3 = 2,
    fp8E5M2 = 3,
    fp32 = 4
  };
  // Select how a payload uses the staging buffer. Resident payloads fit within
  // one half of the buffer. Larger cyclic payloads reuse a fixed set of chunk
  // slots and wait for consumers before overwriting a slot.
  enum class StagingMode {
    resident,
    cyclic
  };
  enum class ReduceResult {
    multicast,
    unicast
  };
  static constexpr size_t LAT_THRESHOLD_DEFAULT = 0;
  template<int putBlocks, size_t chunkSize,
    size_t latencyThreshold = LAT_THRESHOLD_DEFAULT, StagingMode stagingMode = StagingMode::resident>
  struct CollectiveConfig {
    static_assert(putBlocks > 0 && chunkSize > 0);
    static constexpr int STAGE_BLOCKS = putBlocks;
    static constexpr size_t CHUNK_SIZE = chunkSize;
    static constexpr size_t LATENCY_THRESHOLD = latencyThreshold;
    static constexpr StagingMode STAGING_MODE = stagingMode;
    static constexpr Regime REGIME = Regime::throughput;
  };
  // This sentinel configuration selects the fused latency protocol.
  using CollectiveConfigLR = void;
  template<typename TPolicy>
  inline constexpr Regime regimeOf = TPolicy::REGIME;
  template<>
  inline constexpr Regime regimeOf<CollectiveConfigLR> = Regime::latency;

  // These layouts describe how a buffer is divided among ranks. A collective
  // transforms one layout into another:
  enum class DataLayout {
    packed = 0, // One contiguous payload with no rank partitioning.
    packedV = packed | 1, // A contiguous payload whose size varies by rank.
    scattered = 2, // Partitioned by rank; slice r belongs to rank r.
    scatteredV = scattered | 1, // Rank-partitioned with variable-size slices.
    transposed = 4, // My slice r corresponds to rank r's slice addressed to me.
    transposedV = transposed | 1 // Transposed with variable-size slices.
  };
  __host__ __device__ constexpr bool isVariable(DataLayout layout) {
    return (static_cast<int>(layout) & 1) != 0;
  }
  __host__ __device__ constexpr DataLayout baseLayout(DataLayout layout) {
    return static_cast<DataLayout>(static_cast<int>(layout) & ~1);
  }

  template<int NArch, typename Element, ReduceOp ro>
  consteval bool multimemReducible() {
    if (NArch < 900) {
      return false;
    }
    constexpr auto packed16 = cuda::std::is_same_v<Element, __half> ||
      cuda::std::is_same_v<Element, __nv_bfloat16>;
    if (ro == ReduceOp::add) {
      return packed16 || cuda::std::is_same_v<Element, float>;
    }
    return ro == ReduceOp::max && packed16;
  }

  template<int Arch>
  consteval auto normalizeArch() {
    if constexpr (Arch >= 1000) {
      return 1000;
    }
    if constexpr (Arch >= 900) {
      return 900;
    }
    if constexpr (Arch >= 800) {
      return 800;
    }
    return 700; // Use the generic implementation for older architectures.
  }

  template<int AlignmentBytes>
  requires(cuda::is_power_of_two(AlignmentBytes))
  struct AlignedType {
    using type = uint32_t;
  };

  template<>
  struct AlignedType<1> {
    using type = cuda::std::byte;
  };

  template<>
  struct AlignedType<2> {
    using type = uint16_t;
  };

  template<typename Element>
  struct DataToRawType {
    using type = Element;
  };

  template<>
  struct DataToRawType<__half> {
    using type = __half_raw;
  };

  template<>
  struct DataToRawType<__nv_bfloat16> {
    using type = __nv_bfloat16_raw;
  };

  template<>
  struct DataToRawType<__nv_fp8_e4m3> {
    using type = __nv_fp8_storage_t;
  };

  template<>
  struct DataToRawType<__nv_fp8_e5m2> {
    using type = __nv_fp8_storage_t;
  };

  template<>
  struct DataToRawType<__half2> {
    using type = __half2_raw;
  };

  template<>
  struct DataToRawType<__nv_bfloat162> {
    using type = __nv_bfloat162_raw;
  };

  template<>
  struct DataToRawType<__nv_fp8x2_e4m3> {
    using type = fp8x2_e4m3_raw;
  };

  template<>
  struct DataToRawType<__nv_fp8x2_e5m2> {
    using type = fp8x2_e5m2_raw;
  };

  template<typename RawType>
  struct RawToDataType {
    using type = RawType;
  };
  template<>
  struct RawToDataType<__half2_raw> {
    using type = __half2;
  };
  template<>
  struct RawToDataType<__nv_bfloat162_raw> {
    using type = __nv_bfloat162;
  };
  template<>
  struct RawToDataType<fp8x2_e4m3_raw> {
    using type = __nv_fp8x2_e4m3;
  };
  template<>
  struct RawToDataType<fp8x2_e5m2_raw> {
    using type = __nv_fp8x2_e5m2;
  };

  template<typename Element>
  struct PackedElement {
    using type = Element;
  };
  template<>
  struct PackedElement<float> {
    using type = float2;
  };
  template<>
  struct PackedElement<__half> {
    using type = __half2;
  };
  template<>
  struct PackedElement<__nv_bfloat16> {
    using type = __nv_bfloat162;
  };
  template<>
  struct PackedElement<__nv_fp8_e4m3> {
    using type = __nv_fp8x2_e4m3;
  };
  template<>
  struct PackedElement<__nv_fp8_e5m2> {
    using type = __nv_fp8x2_e5m2;
  };

  template<typename Element>
  __device__ __forceinline__
  auto load(const Element* __restrict__ const& src) {
    if constexpr (alignof(Element) > 16) {
      static_assert(sizeof(Element) == alignof(Element));
      return cuda::ptx::ld(cuda::ptx::space_global, src);
    }
    else {
      return *src;
    }
  }
  template<typename Element>
  __device__ __forceinline__
  void store(Element* __restrict__ const& dst, const Element& v) {
    if constexpr (alignof(Element) > 16) {
      static_assert(sizeof(Element) == alignof(Element));
      cuda::ptx::st(cuda::ptx::space_global, dst, v);
    }
    else {
      *dst = v;
    }
  }
  template<typename T>
  using ReduceAccumType = cuda::std::common_type_t<float, T>;

  struct CopyArgs {
    __device__ auto access(int row) = delete;
  };

  template<typename Args>
  struct JaggedCopyArgs {
    static constexpr bool JAGGED = true;
    Args operand;
    const int* vectors;  // This CTA's count of ALIGNMENT_BYTES vectors per shard.
    int logicalStages;   // Last live interleaved stage plus one, or zero for an empty batch.
  };

  template<typename Args>
  inline constexpr bool isJaggedCopy = requires { requires Args::JAGGED; };

  template<typename Pointer, typename Divisor>
  struct StridedCopyArgs : CopyArgs {
    const Pointer address;
    const size_t stride;
    const Divisor n;
    const size_t byteOffset = 0;

    __device__ __forceinline__
    StridedCopyArgs withOffset(size_t bytes) const {
      return {.address = address, .stride = stride, .n = n,
              .byteOffset = byteOffset + bytes};
    }

    __device__ __forceinline__
    auto advance(const auto index) const {
      return (address + index * stride) + byteOffset;
    }
  };
  using SingleCopyArgs = StridedCopyArgs<cuda::std::byte*, cuda::fast_mod_div<int>>;

  template<typename SourceCount = int>
  struct MultiCopyArgs : CopyArgs {
    cuda::std::byte** const addresses;
    const SourceCount n;
    const size_t byteOffset = 0;

    __device__ __forceinline__
    MultiCopyArgs withOffset(size_t bytes) const {
      return {.addresses = addresses, .n = n, .byteOffset = byteOffset + bytes};
    }

    __device__ __forceinline__
    auto advance(const auto index) const {
      return addresses[index] + byteOffset;
    }

    __device__ __forceinline__
    auto operator[](int peer) const { return advance(peer); }
  };

  template<typename Pointer>
  struct PointerCopyArgs : CopyArgs {
    const Pointer address;
    static constexpr int n = 1;

    __device__ __forceinline__
    PointerCopyArgs withOffset(size_t bytes) const {
      return {.address = address + bytes};
    }

    __device__ __forceinline__
    Pointer advance(int) const { return address; }
  };

  template<typename Pointer, typename Args>
  __device__ __forceinline__
  static decltype(auto) asCopyArgs(const Args& args) {
    if constexpr (isJaggedCopy<Args> && requires { args.operand; }) {
      return asCopyArgs<Pointer>(args.operand);
    } else if constexpr (cuda::std::is_base_of_v<CopyArgs, Args> || isJaggedCopy<Args>) {
      return (args);
    } else {
      return PointerCopyArgs<Pointer>{.address = args};
    }
  }
}
#endif //PURLIN_BASE_CUH
