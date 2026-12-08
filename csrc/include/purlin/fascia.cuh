//
// Created by Osayamen on 4/7/26.
//

#ifndef PURLIN_FASCIA_CUH
#define PURLIN_FASCIA_CUH
#include "atom.cuh"
#include "base.cuh"
#include "pipeline.cuh"
#include "static_for.cuh"

namespace purlin::fascia {
  template<typename Config, typename Dest, typename Src, bool jagged = false>
  struct CopyOperation : VectorPipelineOp {
    static constexpr int vectorBytes = jagged ? Config::ALIGNMENT_BYTES : Config::GMEM_ACCESS_ALIGNMENT_BYTES;
    using Element = typename AlignedType<Config::ALIGNMENT_BYTES>::type;
    using Value = AlignedArray<Element, vectorBytes / sizeof(Element)>;

    struct State {};
    const Dest& dst;
    const Src& src;
    [[no_unique_address]] cuda::std::conditional_t<jagged, const int*, State> vectors{};

    template<int Vectors>
    __device__ __forceinline__
    State beginGroup() const { return {}; }

    template<int BatchSize>
    __device__ __forceinline__
    void consume(State&, int, size_t index, int firstSource) const {
      Value values[BatchSize];
      bool valid[BatchSize];
      purlin::static_for<BatchSize>([&](auto p) {
        const int shard = firstSource + p;
        if constexpr (jagged) {
          valid[p] = index < static_cast<size_t>(vectors[shard]);
          if (!valid[p]) return;
        }
        const auto* __restrict__ source = reinterpret_cast<const Value*>(src.advance(shard));
        values[p] = purlin::load(source + index);
      });
      purlin::static_for<BatchSize>([&](auto p) {
        if constexpr (jagged) {
          if (!valid[p]) return;
        }
        auto* __restrict__ destination = reinterpret_cast<Value*>(dst.advance(firstSource + p));
        purlin::store(destination + index, values[p]);
      });
    }

    template<int Vectors>
    __device__ __forceinline__
    void finishGroup(const State&, size_t) const {}
  };

  template<typename Config, typename RedOp, typename Element, typename Src>
  struct ReduceOperation : VectorPipelineOp {
    using VE = cuda::std::conditional_t<
      (Config::GMEM_ACCESS_ALIGNMENT_BYTES > sizeof(Element)), typename PackedElement<Element>::type, Element>;
    using AccumType = cuda::std::conditional_t<
      (Config::GMEM_ACCESS_ALIGNMENT_BYTES > sizeof(Element)), typename PackedElement<ReduceAccumType<Element>>::type,
      ReduceAccumType<Element>>;
    using VERaw = typename DataToRawType<VE>::type;
    static constexpr int vectorWidth = Config::GMEM_ACCESS_ALIGNMENT_BYTES / sizeof(VE);
    using Accumulator = AlignedArray<AccumType, vectorWidth>;
    using Value = AlignedArray<VERaw, vectorWidth>;
    static_assert(cuda::std::is_trivially_copyable_v<Value>);

    template<int Vectors>
    using State = AlignedArray<Accumulator, Vectors, alignof(Accumulator)>;

    Element* dst;
    const Src& src;
    const RedOp reduceOp{};

    __device__ __forceinline__
    static Accumulator convert(const Value& raw) {
      constexpr Converter<AccumType, VE> loadConv{};
      Accumulator value;
      purlin::static_for<vectorWidth>([&](auto lane) {
        value[lane] = loadConv(raw[lane]);
      });
      return value;
    }

    template<int Vectors>
    __device__ __forceinline__
    State<Vectors> beginGroup() const {
      State<Vectors> accumulators;
      constexpr typename RedOp::template Identity<AccumType> clear{};
      purlin::static_for<Vectors>([&](auto slot) {
        purlin::static_for<vectorWidth>([&](auto lane) {
          clear(accumulators[slot][lane]);
        });
      });
      return accumulators;
    }

    template<int BatchSize, int Vectors>
    __device__ __forceinline__
    void consume(State<Vectors>& accumulators, int slot, size_t index, int firstSource) const {
      if constexpr (requires { src.load(firstSource, index); }) {
        purlin::static_for<BatchSize>([&](auto p) {
          const auto raw = cuda::std::bit_cast<Value>(src.load(firstSource + p, index));
          reduceOp(accumulators[slot], convert(raw));
        });
      } else {
        Value rawValues[BatchSize];
        Accumulator values[BatchSize];
        purlin::static_for<BatchSize>([&](auto p) {
          const auto* __restrict__ source = reinterpret_cast<const Value*>(src[firstSource + p]);
          rawValues[p] = source[index];
        });
        purlin::static_for<BatchSize>([&](auto p) {
          values[p] = convert(rawValues[p]);
        });
        purlin::static_for<BatchSize>([&](auto p) {
          reduceOp(accumulators[slot], values[p]);
        });
      }
    }

    __device__ __forceinline__
    void storeResult(size_t index, const Value& result) const {
      reinterpret_cast<Value*>(dst)[index] = result;
      if constexpr (requires { src.publish(index, result); }) {
        src.publish(index, result);
      }
    }

    template<int Vectors>
    __device__ __forceinline__
    void finishGroup(const State<Vectors>& accumulators, size_t firstVector) const {
      constexpr Converter<VERaw, AccumType> storeConv{};
      purlin::static_for<Vectors>([&](auto slot) {
        Value result{};
        purlin::static_for<vectorWidth>([&](auto lane) {
          result[lane] = storeConv(accumulators[slot][lane]);
        });
        storeResult(firstVector + static_cast<size_t>(slot) * Config::THREADS, result);
      });
    }
  };
}

template<typename Cfg_>
struct purlin::Atom<700, Cfg_> {
  static_assert(Cfg_::MEMTYPE == MemType::unicast, "the multimem datapath requires sm90 or newer");
  using BaseConfig = Cfg_;
  using Config = Cfg_;
  static constexpr int NARCH = 700;
  static constexpr int COPY_PIPELINE_BYTES = 0;
  static constexpr int RED_PIPELINE_BYTES = COPY_PIPELINE_BYTES;
  static constexpr int COPY_PIPELINE_SMEM_BYTES = 0;
  static constexpr int RED_PIPELINE_SMEM_BYTES = COPY_PIPELINE_SMEM_BYTES;
  static constexpr int THREADS = Config::THREADS;
  static constexpr int WARPS = THREADS / WARP_SIZE;
  static constexpr int STAGE_BYTES = 0;
  static constexpr int GMEM_ACCESS_ALIGNMENT_BYTES = Config::GMEM_ACCESS_ALIGNMENT_BYTES;

  template<
    typename Dest,
    typename Src,
    typename Workspace>
  __device__ __forceinline__
  static void copy(const Dest& dst, const Src& src, const size_t& bytes, const Workspace& /*workspace is not needed*/) {
    static_assert(isJaggedCopy<Dest> || cuda::std::is_base_of_v<CopyArgs, Dest>
      || cuda::std::is_convertible_v<const Dest&, cuda::std::byte*>);
    static_assert(isJaggedCopy<Src> || cuda::std::is_base_of_v<CopyArgs, Src>
      || cuda::std::is_convertible_v<const Src&, const cuda::std::byte*>);
    const auto& dstArgs = asCopyArgs<cuda::std::byte*>(dst);
    const auto& srcArgs = asCopyArgs<const cuda::std::byte*>(src);
    constexpr bool jagged = isJaggedCopy<Dest> || isJaggedCopy<Src>;
    using Operation = fascia::CopyOperation<Config, cuda::std::remove_cvref_t<decltype(dstArgs)>,
      cuda::std::remove_cvref_t<decltype(srcArgs)>, jagged>;
    if constexpr (jagged) {
      const auto& batch = [&]() -> const auto& {
        if constexpr (isJaggedCopy<Src>) return src;
        else return dst;
      }();
      const int stages = batch.logicalStages;
      if (stages == 0) return;
      const int tiles = (stages - 1) / srcArgs.n + 1;
      const size_t vectors = static_cast<size_t>(tiles) * Config::THREADS * Config::ELEMS_PER_THREAD;
      const Operation operation{.dst = dstArgs, .src = srcArgs, .vectors = batch.vectors};
      VectorPipeline<Config>::run(vectors, srcArgs.n, operation);
    } else if constexpr (requires { dst.operation; }) {
      VectorPipeline<Config>::run(bytes / GMEM_ACCESS_ALIGNMENT_BYTES, srcArgs.n, dst.operation);
    } else if constexpr (requires { src.operation; }) {
      VectorPipeline<Config>::run(bytes / GMEM_ACCESS_ALIGNMENT_BYTES, srcArgs.n, src.operation);
    } else {
      const Operation operation{.dst = dstArgs, .src = srcArgs};
      VectorPipeline<Config>::run(bytes / GMEM_ACCESS_ALIGNMENT_BYTES, srcArgs.n, operation);
    }
  }

  template<
    ReduceResult result,
    ReduceOp ro = ReduceOp::add,
    int mathArch = NARCH,
    typename Dst, typename Src, typename Workspace
  >
  __device__ __forceinline__
  static void reduce(Dst dst, Src src, size_t bytes, int n, Workspace) {
    static_assert(result == ReduceResult::unicast);
    using RedOp = typename LoweredReduceOp<ro, mathArch>::type;
    using Element = cuda::std::remove_pointer_t<Dst>;
    const fascia::ReduceOperation<Config, RedOp, Element, Src> operation{.dst = dst, .src = src};
    VectorPipeline<Config>::run(bytes / GMEM_ACCESS_ALIGNMENT_BYTES, n, operation);
  }
};
#endif //PURLIN_FASCIA_CUH
