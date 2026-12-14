//
// Created by Osayamen on 4/7/26.
//

#ifndef PURLIN_TENDON_CUH
#define PURLIN_TENDON_CUH
#include "static_for.cuh"
#include <cuda/cmath>

#include "atom.cuh"
#include "base.cuh"
#include "fascia.cuh"
#include "math.cuh"
#include "pipeline.cuh"

namespace purlin {
  template<int arch, ReduceOp ro>
    requires (arch >= 800)
  struct WarpReduce<arch, ro> : WarpReduce<700, ro> {
    using WarpReduce<700, ro>::operator();

    template<typename T>
      requires (cuda::std::is_same_v<T, int> || cuda::std::is_same_v<T, unsigned int>)
    __device__ __forceinline__
    T operator()(T value) const {
      if constexpr (ro == ReduceOp::add) return __reduce_add_sync(0xffffffff, value);
      else if constexpr (ro == ReduceOp::min) return __reduce_min_sync(0xffffffff, value);
      else return __reduce_max_sync(0xffffffff, value);
    }
  };

  template <typename Element>
  __device__ __forceinline__
  void cpAsync(Element* __restrict__ const& smem_ptr, const Element* __restrict__ const& gmem_ptr) {
    constexpr int Size = alignof(Element);
    static_assert(sizeof(Element) == alignof(Element));
    static_assert(Size == 4 || Size == 8 || Size == 16, "cp.async only supports Size in {4, 8, 16}");
    const uint32_t sp = __cvta_generic_to_shared(smem_ptr);
    if constexpr (Size == 16) {
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
        :: "r"(sp), "l"(gmem_ptr) : "memory");
    } else {
      asm volatile("cp.async.ca.shared.global [%0], [%1], %2;"
        :: "r"(sp), "l"(gmem_ptr), "n"(Size) : "memory");
    }
  }
  // cp.async.wait_group N: wait until at most N groups remain outstanding
  template<int N>
  __device__ __forceinline__
  void cpAsyncWait() {
    if constexpr (N == 0) {
      asm volatile("cp.async.wait_all;\n" ::: "memory");
    }
    else {
      static_assert(N >= 0, "cp.async.wait_group argument must be >= 0");
      asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
    }
  }

  // cp.async.commit_group: close the current group on this thread
  __device__ __forceinline__
  void cpAsyncCommit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  }
}

namespace purlin::tendon {
  template<typename AtomConfig_>
  struct PipelineConfig {
    using AtomConfig = AtomConfig_;
    static constexpr int UNROLL_FACTOR = AtomConfig::UNROLL_FACTOR;
    static constexpr int THREADS = AtomConfig::THREADS;
    static constexpr int WARPS = THREADS / WARP_SIZE;
    static constexpr int ALIGNMENT_BYTES = AtomConfig::ALIGNMENT_BYTES;
    static constexpr int ELEMS_PER_THREAD = AtomConfig::ELEMS_PER_THREAD;
    static constexpr int PIPE_STAGES = AtomConfig::PIPE_STAGES;
    static constexpr int STAGE_BYTES = THREADS * ELEMS_PER_THREAD * ALIGNMENT_BYTES;
    static constexpr int PIPELINE_BYTES = STAGE_BYTES * PIPE_STAGES;
    static constexpr int PIPELINE_SMEM_BYTES = PIPELINE_BYTES;
  };

  template<typename Config, typename Value>
  struct PipelineWorkspace {
    using Values = AlignedArray<Value, Config::ELEMS_PER_THREAD, alignof(Value)>;
    Value* __restrict__ data;

    __device__ __forceinline__
    void prefetch(int row, const Value* source) const {
      auto* entries = threadRow(row);
      purlin::static_for<Config::ELEMS_PER_THREAD>([&](auto i) {
        cpAsync(entries + i * Config::THREADS, source + i * Config::THREADS);
      });
    }

    __device__ __forceinline__
    Values refill(int row, const Value* source) const {
      auto* entries = threadRow(row);
      Values values;
      purlin::static_for<Config::ELEMS_PER_THREAD>([&](auto i) {
        const auto offset = i * Config::THREADS;
        values[i] = entries[offset];
        cpAsync(entries + offset, source + offset);
      });
      return values;
    }

    __device__ __forceinline__
    Values read(int row) const {
      const auto* entries = threadRow(row);
      Values values;
      purlin::static_for<Config::ELEMS_PER_THREAD>([&](auto i) {
        values[i] = entries[i * Config::THREADS];
      });
      return values;
    }

  private:
    __device__ __forceinline__
    Value* threadRow(int row) const {
      return data + row * Config::ELEMS_PER_THREAD * Config::THREADS + threadIdx.x;
    }
  };

  template<typename Config, typename Value, typename Src, typename Dest>
  struct CopyPipelineOp : PipelineOperation {
    const Src& source;
    const Dest& destination;
    PipelineWorkspace<Config, Value> workspace;

    __device__ __forceinline__
    CopyPipelineOp(const Src& src, const Dest& dst, Value* shared) :
      source(src), destination(dst), workspace{shared} {}

    __device__ __forceinline__
    void advance() const {}

    __device__ __forceinline__
    void prefetch(int row, int stage) const {
      workspace.prefetch(row, stageAddress<const Value>(source, stage));
    }

    __device__ __forceinline__
    auto refill(int row, int stage) const {
      return workspace.refill(row, stageAddress<const Value>(source, stage));
    }

    __device__ __forceinline__
    auto read(int row) const { return workspace.read(row); }

    __device__ __forceinline__
    void commit() const { cpAsyncCommit(); }

    template<int N>
    __device__ __forceinline__
    void wait() const { cpAsyncWait<N>(); }

    template<typename Values>
    __device__ __forceinline__
    void consume(int completedStage, const Values& values) const {
      auto* output = stageAddress<Value>(destination, completedStage);
      purlin::static_for<Config::ELEMS_PER_THREAD>([&](auto i) {
        output[i * Config::THREADS] = values[i];
      });
    }

  private:
    template<typename StageValue, typename Args>
    __device__ __forceinline__
    StageValue* stageAddress(const Args& args, int stage) const {
      const auto index = stage % args.n;
      const auto tile = static_cast<size_t>(stage / args.n);
      auto* base = args.advance(index);
      return reinterpret_cast<StageValue*>(base + tile * Config::STAGE_BYTES) + threadIdx.x;
    }
  };

  template<typename Config, typename Value, typename Src, typename Dest, typename Counts = const int*>
  struct PredicatedCopyOp : CopyPipelineOp<Config, Value, Src, Dest> {
    using Values = typename PipelineWorkspace<Config, Value>::Values;
    // Uniform tails fit in one pipeline. A padded jagged tile can extend past INT_MAX.
    using Index = cuda::std::conditional_t<cuda::std::is_pointer_v<Counts>, uint32_t, int>;
    static constexpr int stageVectors = Config::THREADS * Config::ELEMS_PER_THREAD;
    Counts vectors;
    int completedStage = -1;

    __device__ __forceinline__
    void advance() { ++completedStage; }

    __device__ __forceinline__
    void prefetch(int row, int stage) const {
      auto* slot = this->workspace.data + row * stageVectors;
      eachValid(stage, [&](int, int v, int shard, Index index) {
        const auto* src = reinterpret_cast<const Value*>(this->source.advance(shard));
        cpAsync(slot + v, src + index);
      });
    }

    __device__ __forceinline__
    Values read(int row) const {
      const auto* slot = this->workspace.data + row * stageVectors;
      Values values{};
      eachValid(completedStage, [&](int i, int v, int, Index) { values[i] = slot[v]; });
      return values;
    }

    __device__ __forceinline__
    Values refill(int row, int stage) const {
      const auto values = read(row);
      prefetch(row, stage);
      return values;
    }

    __device__ __forceinline__
    void consume(int stage, const Values& values) const {
      eachValid(stage, [&](int i, int, int shard, Index index) {
        auto* dst = reinterpret_cast<Value*>(this->destination.advance(shard));
        dst[index] = values[i];
      });
    }

  private:
    template<typename F>
    __device__ __forceinline__
    void eachValid(int stage, const F& access) const {
      const int shard = stage % this->source.n;
      const Index first = static_cast<Index>(stage / this->source.n) * stageVectors;
      Index end;
      if constexpr (cuda::std::is_pointer_v<Counts>) end = vectors[shard];
      else end = vectors;
      purlin::static_for<Config::ELEMS_PER_THREAD>([&](auto i) {
        const int vectorInStage = threadIdx.x + i * Config::THREADS;
        const Index index = first + vectorInStage;
        if (index < end) access(i, vectorInStage, shard, index);
      });
    }
  };

  template<typename Config, typename RedOp, typename Element, typename Src, typename SourceCount, bool predicated = false>
  struct ReducePipelineOp : PipelineOperation {
    using VE = cuda::std::conditional_t<
      (Config::ALIGNMENT_BYTES > sizeof(Element)), typename PackedElement<Element>::type, Element>;
    using AccumType = cuda::std::conditional_t<
      (Config::ALIGNMENT_BYTES > sizeof(Element)), typename PackedElement<ReduceAccumType<Element>>::type,
      ReduceAccumType<Element>>;
    static constexpr int VECTOR_WIDTH = Config::ALIGNMENT_BYTES / sizeof(VE);
    using Accumulator = AlignedArray<AccumType, VECTOR_WIDTH>;
    using VERaw = DataToRawType<VE>::type;
    using Value = AlignedArray<VERaw, VECTOR_WIDTH>;
    using Values = PipelineWorkspace<Config, Value>::Values;
    static constexpr int STAGE_ELEMENTS = Config::STAGE_BYTES / sizeof(Value);
    static_assert(cuda::std::is_trivially_copyable_v<Value>);

    const Src& sources;
    const SourceCount& sourceCount;
    Value* __restrict__ destination;
    PipelineWorkspace<Config, Value> workspace;
    const size_t validVectors;
    Accumulator accumulators[Config::ELEMS_PER_THREAD];
    int ticker = 0;
    int chunkIdx = 0;

    __device__ __forceinline__
    ReducePipelineOp(Value* dst, const Src& src, const SourceCount& n, Value* shared, const size_t vectors = 0) :
      sources(src), sourceCount(n), destination(dst), workspace{shared}, validVectors(vectors) {
      clearAccumulators();
    }

    __device__ __forceinline__
    void clearAccumulators() {
      constexpr typename RedOp::template Identity<AccumType> clear{};
      purlin::static_for<Config::ELEMS_PER_THREAD>([&](auto i) {
        purlin::static_for<VECTOR_WIDTH>([&](auto j) {
          clear(accumulators[i][j]);
        });
      });
    }

    __device__ __forceinline__
    void advance() {
      ++ticker;
    }

    __device__ __forceinline__
    void prefetch(int row, int stage) const {
      if constexpr (predicated) {
        const auto [tile, peer] = cuda::div(static_cast<unsigned>(stage), sourceCount);
        if (static_cast<size_t>(tile) * STAGE_ELEMENTS + threadIdx.x >= validVectors) return;
        const auto* source = reinterpret_cast<const Value*>(sources[peer]);
        auto* slot = workspace.data + row * STAGE_ELEMENTS;
        eachVector(tile, [&](int, int v, size_t index) { cpAsync(slot + v, source + index); });
      } else {
        workspace.prefetch(row, stageSource(stage));
      }
    }

    __device__ __forceinline__
    Values refill(int row, int stage) const {
      if constexpr (!predicated) return workspace.refill(row, stageSource(stage));
      const auto values = read(row);
      prefetch(row, stage);
      return values;
    }

    __device__ __forceinline__
    Values read(int row) const {
      if constexpr (!predicated) return workspace.read(row);
      const auto* slot = workspace.data + row * STAGE_ELEMENTS;
      Values values{};
      eachVector(chunkIdx, [&](int i, int v, size_t) { values[i] = slot[v]; });
      return values;
    }

    __device__ __forceinline__
    void commit() const {
      cpAsyncCommit();
    }

    template<int N>
    __device__ __forceinline__
    void wait() const {
      cpAsyncWait<N>();
    }

    __device__ __forceinline__
    void consume(const int, const Values& values) {
      constexpr Converter<AccumType, VE> loadConv{};
      constexpr Converter<VERaw, AccumType> storeConv{};
      constexpr RedOp op{};
      eachVector(chunkIdx, [&](int i, int, size_t) {
        Accumulator value{};
        purlin::static_for<VECTOR_WIDTH>([&](auto j) {
          value[j] = loadConv(values[i][j]);
        });
        op(accumulators[i], value);
      });

      if (ticker == static_cast<int>(sourceCount)) {
        ticker = 0;
        eachVector(chunkIdx, [&](int i, int, size_t index) {
          Value result{};
          purlin::static_for<VECTOR_WIDTH>([&](auto j) {
            result[j] = storeConv(accumulators[i][j]);
          });
          destination[index] = result;
        });
        ++chunkIdx;
        clearAccumulators();
      }
    }

  private:
    __device__ __forceinline__
    const Value* stageSource(int stage) const {
      const auto [tile, peer] = cuda::div(static_cast<unsigned>(stage), sourceCount);
      const auto* source = reinterpret_cast<const Value*>(sources[peer]);
      return source + static_cast<size_t>(tile) * STAGE_ELEMENTS + threadIdx.x;
    }

    template<typename F>
    __device__ __forceinline__
    void eachVector(size_t tile, const F& access) const {
      purlin::static_for<Config::ELEMS_PER_THREAD>([&](auto i) {
        const int v = threadIdx.x + i * Config::THREADS;
        const size_t index = tile * STAGE_ELEMENTS + v;
        if (!predicated || index < validVectors) access(i, v, index);
      });
    }
  };

  template<typename Src>
  struct OffsetSources {
    const Src& sources;
    size_t offset;

    __device__ __forceinline__
    const cuda::std::byte* operator[](int peer) const {
      return reinterpret_cast<const cuda::std::byte*>(sources[peer]) + offset;
    }
  };
}

template<typename Config_>
struct purlin::Atom<800, Config_> {
  static_assert(Config_::MEMTYPE == MemType::unicast);
  using BaseConfig = Config_;
  using Config = tendon::PipelineConfig<Config_>;
  static constexpr int NARCH = 800;
  static constexpr int COPY_PIPELINE_BYTES = Config::PIPELINE_BYTES;
  static constexpr int RED_PIPELINE_BYTES = COPY_PIPELINE_BYTES;
  static constexpr int COPY_PIPELINE_SMEM_BYTES = Config::PIPELINE_SMEM_BYTES;
  static constexpr int RED_PIPELINE_SMEM_BYTES = COPY_PIPELINE_SMEM_BYTES;
  static constexpr int THREADS = Config::THREADS;
  static constexpr int WARPS = Config::WARPS;
  static constexpr int STAGE_BYTES = Config::STAGE_BYTES;
  static constexpr int GMEM_ACCESS_ALIGNMENT_BYTES = Config_::GMEM_ACCESS_ALIGNMENT_BYTES;

  template<typename Dest, typename Src, typename Workspace>
  __device__ __forceinline__
  static void copy(const Dest& dst, const Src& src, const size_t& bytes, Workspace workspace) {
    static_assert(isJaggedCopy<Dest> || cuda::std::is_base_of_v<CopyArgs, Dest>
      || cuda::std::is_convertible_v<const Dest&, cuda::std::byte*>);
    static_assert(isJaggedCopy<Src> || cuda::std::is_base_of_v<CopyArgs, Src>
      || cuda::std::is_convertible_v<const Src&, const cuda::std::byte*>);
    static_assert(cuda::std::is_same_v<Workspace, cuda::std::byte*>
      || cuda::std::is_same_v<Workspace, cuda::std::byte* __restrict__>);
    const auto& dstArgs = asCopyArgs<cuda::std::byte*>(dst);
    const auto& srcArgs = asCopyArgs<const cuda::std::byte*>(src);
    using AT = AlignedType<Config::ALIGNMENT_BYTES>::type;
    constexpr int VectorWidth = Config::ALIGNMENT_BYTES / sizeof(AT);
    using VT = AlignedArray<AT, VectorWidth, Config::ALIGNMENT_BYTES>;
    using Source = cuda::std::remove_cvref_t<decltype(srcArgs)>;
    using Destination = cuda::std::remove_cvref_t<decltype(dstArgs)>;
    auto* shared = reinterpret_cast<VT*>(workspace);

    if constexpr (isJaggedCopy<Src> || isJaggedCopy<Dest>) {
      const auto& jagged = [&]() -> const auto& {
        if constexpr (isJaggedCopy<Src>) return src;
        else return dst;
      }();
      const int stages = jagged.logicalStages;
      if (stages == 0) return;
      tendon::PredicatedCopyOp<Config, VT, Source, Destination> operation{{srcArgs, dstArgs, shared}, jagged.vectors};
      Pipeline<Config>::run(stages < Config::PIPE_STAGES ? Config::PIPE_STAGES : stages, operation);
    }
    else {
      const int peers = srcArgs.n;
      const size_t fullTiles = bytes / Config::STAGE_BYTES;
      const size_t fullStages = fullTiles * peers;
      int predicatedStages = bytes % Config::STAGE_BYTES ? peers : 0;
      size_t copiedBytes = 0;
      if (fullStages >= Config::PIPE_STAGES) {
        tendon::CopyPipelineOp<Config, VT, Source, Destination> operation{srcArgs, dstArgs, shared};
        Pipeline<Config>::run(static_cast<int>(fullStages), operation);
        copiedBytes = fullTiles * Config::STAGE_BYTES;
      } else {
        predicatedStages += static_cast<int>(fullStages);
      }
      if (predicatedStages) {
        const auto tailSrc = srcArgs.withOffset(copiedBytes);
        const auto tailDst = dstArgs.withOffset(copiedBytes);
        const size_t remaining = bytes - copiedBytes;
        if constexpr (cuda::std::is_same_v<Source, PointerCopyArgs<const cuda::std::byte*>>) {
          Atom<700, Config_>::copy(tailDst, tailSrc, remaining, workspace);
        } else {
          const int vectors = static_cast<int>(remaining / sizeof(VT));
          using Op = tendon::PredicatedCopyOp<Config, VT, decltype(tailSrc), decltype(tailDst), int>;
          Op operation{{tailSrc, tailDst, shared}, vectors};
          Pipeline<Config>::run(predicatedStages < Config::PIPE_STAGES ? Config::PIPE_STAGES : predicatedStages, operation);
        }
      }
    }
  }

  template<
    ReduceResult result,
    ReduceOp ro = ReduceOp::add,
    int mathArch = NARCH,
    typename Dst,
    typename Src,
    typename SourceCount,
    typename Workspace
  >
  __device__ __forceinline__
  static void reduce(Dst dst, Src src, size_t bytes, SourceCount n, Workspace workspace) {
    static_assert(result == ReduceResult::unicast);
    using Element = cuda::std::remove_pointer_t<Dst>;
    using RedOp = typename LoweredReduceOp<ro, mathArch>::type;
    using Operation = tendon::ReducePipelineOp<Config, RedOp, Element, Src, SourceCount>;
    using Value = typename Operation::Value;
    auto* out = reinterpret_cast<Value*>(dst);
    void* shared = workspace;
    size_t pipelineBytes = cuda::round_down(bytes, Config::STAGE_BYTES);
    const auto totalStages = pipelineBytes / Config::STAGE_BYTES * n;
    if (totalStages >= Config::PIPE_STAGES) {
      Operation operation{out, src, n, static_cast<Value*>(shared)};
      Pipeline<Config>::run(static_cast<int>(totalStages), operation);
    } else {
      pipelineBytes = 0;
    }
    const size_t vectors = (bytes - pipelineBytes) / sizeof(Value);
    if (vectors == 0) return;
    const auto tailSrc = tendon::OffsetSources{src, pipelineBytes};
    using TailOp = tendon::ReducePipelineOp<Config, RedOp, Element, decltype(tailSrc), SourceCount, true>;
    TailOp tail{out + pipelineBytes / sizeof(Value), tailSrc, n, static_cast<Value*>(shared), vectors};
    const int stages = static_cast<int>(cuda::ceil_div(vectors, Operation::STAGE_ELEMENTS)) * n;
    Pipeline<Config>::run(stages < Config::PIPE_STAGES ? Config::PIPE_STAGES : stages, tail);
  }
};
#endif //PURLIN_TENDON_CUH
