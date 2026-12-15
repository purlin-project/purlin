#ifndef PURLIN_SNAC_CUH
#define PURLIN_SNAC_CUH
#include "base.cuh"
#include "context.cuh"
#include "epoch.cuh"
#include "partition.cuh"
#include "pipeline.cuh"
#include "static_for.cuh"

namespace purlin {
  struct SNACInterface {
    template<typename...>
    __device__ __forceinline__
    static void run(...) = delete;

    // stage + notify
    template<typename...>
    __device__ __forceinline__
    static void stage(...) = delete;

    template<typename...>
    __device__ __forceinline__
    static void consume(...) = delete;
  };

  enum class ConsumeOp {
    copy,
    reduce
  };
  enum class Seam {
    none,
    head,
    tail
  };

  template<typename BT = int>
  struct SnacArgs {
    cuda::std::byte *const dst;
    const cuda::std::byte *const src;
    size_t bytes = 0; // Payload size
    cuda::std::byte *const workspace; // Dynamic shared memory sized by SNAC::smemBytes(world) or Compose::smemBytes(world).
    const size_t *const sizes = nullptr; // Partition sizes for a variable output layout.
    const size_t *const inSizes = nullptr; // Input partitions for scatteredV -> transposedV.
    const BT blocks;
    const int collBlocks; // Blocks covered by epoch bookkeeping; normally equal to blocks.
    const int bIdx = static_cast<int>(blockIdx.x);
    const int headBlocks = 0; // CTAs assigned to the head of a composed collective.
    const int stageBlocks = 0; // Staging CTAs within a throughput group.
    const unsigned chunkSize = 0;

    __device__ __forceinline__
    SnacArgs<int> forGroup(int first, int count) const {
      return {.dst = dst, .src = src, .bytes = bytes, .workspace = workspace,
              .sizes = sizes, .inSizes = inSizes, .blocks = count,
              .collBlocks = collBlocks, .bIdx = bIdx - first,
              .stageBlocks = stageBlocks, .chunkSize = chunkSize};
    }
  };

  template<DataLayout inputLayout, DataLayout outputLayout, typename BT>
  __device__ __forceinline__
  static size_t vExtent(const SnacArgs<BT> &args, const Context &ctx) {
    if constexpr (inputLayout == DataLayout::packedV ||
                  (inputLayout == DataLayout::scatteredV && outputLayout == DataLayout::packedV)) {
      return args.sizes[ctx.rank];
    }
    return args.bytes;
  }

  template<typename PurlinAtom>
  __device__ __forceinline__
  static void postVarlenSignal(const Context &ctx, const uint64_t &senseBit,
                               const uint64_t &nextEpoch, const int &bIdx) {
    if (bIdx == 0) {
      const auto sigPrefix = senseBit * ctx.world;
      const auto payload = static_cast<unsigned long long>(ctx.vState.maxBytes);
      for (int i = static_cast<int>(threadIdx.x); i < ctx.world; i += PurlinAtom::THREADS) {
        auto *__restrict__ varSigs = ctx.varLenSignals[i] + (sigPrefix + ctx.rank);
        varSigs->write(payload, nextEpoch);
      }
    }
  }
  template<typename PurlinAtom>
  __device__ __forceinline__
  static void awaitVarlenSignal(const Context &ctx, const uint64_t &senseBit,
                                const uint64_t &nextEpoch, const int &bIdx) {
    if (bIdx == 0) {
      const auto *varSigs = ctx.varLenSignals[ctx.rank] + senseBit * ctx.world;
      for (int i = static_cast<int>(threadIdx.x); i < ctx.world; i += PurlinAtom::THREADS) {
        (void)varSigs[i].wait(nextEpoch);
      }
    }
  }
  template<typename T>
  __host__ __device__ constexpr int smemTableStride(int world) {
    static_assert(SMEM_ALIGNMENT % sizeof(T) == 0);
    return cuda::round_up(world, static_cast<int>(SMEM_ALIGNMENT / sizeof(T)));
  }

  struct __align__(SMEM_ALIGNMENT) ActiveSet {
    size_t nextRefreshRound;
    int count, uniformBytes, logicalStages;
    __device__ __forceinline__ int* peers() { return reinterpret_cast<int*>(this + 1); }
    __device__ __forceinline__ int* starts(int world) { return peers() + smemTableStride<int>(world); }
    __device__ __forceinline__ int* vectors(int world) { return starts(world) + smemTableStride<int>(world); }
  };
  template<typename Pointer>
  struct ShardArgs : CopyArgs {
    Pointer base;
    size_t stride = 0;
    const size_t* offsets = nullptr;
    const int* peers = nullptr;
    const int* starts = nullptr;
    cuda::fast_mod_div<int> n{1};
    size_t byteOffset = 0;

    __device__ __forceinline__
    auto advance(int i) const {
      const size_t start = byteOffset + (starts ? starts[i] : 0);
      if constexpr (cuda::std::is_pointer_v<cuda::std::remove_pointer_t<Pointer>>) {
        return base[i] + start;
      } else {
        const int peer = peers ? peers[i] : i;
        return base + start + (offsets ? offsets[peer] : peer * stride);
      }
    }

    __device__ __forceinline__
    auto withOffset(size_t bytes) const {
      auto result = *this;
      result.byteOffset += bytes;
      return result;
    }
  };

  template<
    typename PurlinAtom,
    typename TPolicy,
    ConsumeOp op,
    DataLayout inputLayout,
    DataLayout outputLayout,
    ReduceOp ro = ReduceOp::add,
    Seam seam = Seam::none
  >
  struct SNAC : SNACInterface {
    using AtomType = PurlinAtom;
    using CollType = TPolicy;
    static constexpr ConsumeOp OP = op;
    static constexpr DataLayout INPUT = inputLayout, OUTPUT = outputLayout;
    static constexpr ReduceOp RO = ro;
    static constexpr Seam SEAM = seam;
    static constexpr bool CAN_HEAD = op == ConsumeOp::reduce, CAN_TAIL = op == ConsumeOp::copy;
    static_assert(seam == Seam::none || (seam == Seam::head ? CAN_HEAD : CAN_TAIL));

    using Byte = cuda::std::byte;
    using Config = typename PurlinAtom::BaseConfig;
    static constexpr bool variable = isVariable(inputLayout);
    static constexpr bool scattered = baseLayout(inputLayout) == DataLayout::scattered;
    static constexpr bool transposedV = outputLayout == DataLayout::transposedV;
    static constexpr bool cyclic = TPolicy::STAGING_MODE == StagingMode::cyclic;
    static constexpr bool multimem = Config::MEMTYPE == MemType::multimem;
    static constexpr bool variableShards = variable && scattered;
    static constexpr bool variableCopy = variable && op == ConsumeOp::copy;
    static constexpr int stageTableOffset = cuda::round_up(PurlinAtom::COPY_PIPELINE_SMEM_BYTES, SMEM_ALIGNMENT);
    static constexpr int consumeTableOffset = cuda::round_up(op == ConsumeOp::copy ? PurlinAtom::COPY_PIPELINE_SMEM_BYTES :
      PurlinAtom::RED_PIPELINE_SMEM_BYTES, SMEM_ALIGNMENT);
    static constexpr int alignment = Config::GMEM_ACCESS_ALIGNMENT_BYTES;
    static_assert(TPolicy::CHUNK_SIZE % alignment == 0);
    static_assert(TPolicy::CHUNK_SIZE <= cuda::std::numeric_limits<int>::max());
    static constexpr int stageVectors = Config::THREADS * Config::ELEMS_PER_THREAD;
    // Partition by a full CTA stage, even when the atom exposes a per-warp stage size.
    static constexpr int stageBytes = PurlinAtom::STAGE_BYTES ? stageVectors * Config::ALIGNMENT_BYTES : 0;
    __device__ __forceinline__
    static auto partitionChunk(int bytes, const SnacArgs<int>& args) {
      return partitionStages<stageBytes, alignment>(bytes, args.blocks, args.bIdx);
    }
    struct Window {
      size_t stride;
      unsigned chunkSize;
      cuda::fast_mod_div<size_t> slots{1};
    };

    static constexpr int smemBytes(int world) {
      const int activeBytes = smemTableStride<size_t>(world) * sizeof(size_t) + sizeof(ActiveSet)
        + (2 * smemTableStride<int>(world) + world) * sizeof(int);
      const int stage = seam == Seam::tail ? 0 : stageTableOffset + (variableShards ? activeBytes : 0);
      const int sourceEntries = variableCopy ? smemTableStride<Byte*>(world) : world;
      const int consume = consumeTableOffset + (op == ConsumeOp::copy || !multimem ? sourceEntries * sizeof(Byte*) : 0)
        + (variableCopy ? activeBytes : 0);
      const int chunked = stage > consume ? stage : consume;
      if constexpr (transposedV && TPolicy::LATENCY_THRESHOLD > 0) {
        using Packets = SNAC<PurlinAtom, PolicyLR, op, inputLayout, outputLayout, ro>;
        const int packets = Packets::smemBytes(world);
        return packets > chunked ? packets : chunked;
      }
      return chunked;
    }

    template<typename Element = void, typename BT>
    __device__ __forceinline__
    static void run(const SnacArgs<BT>& args, const Context& ctx) {
      const int cta = blockIdx.x;
      const auto epoch = makeEpochState(ctx, cta);
      size_t maxBytes = variable ? ctx.vState.maxBytes : args.bytes;
      if constexpr (variable) {
        postVarlenSignal<PurlinAtom>(ctx, epoch.senseBit, epoch.nextEpoch, cta);
        if constexpr (transposedV) {
          auto* maxSplit = reinterpret_cast<size_t*>(args.workspace);
          if (threadIdx.x < WARP_SIZE) {
            const auto lane = cuda::ptx::get_sreg_laneid();
            const auto* announcements = ctx.varLenSignals[ctx.rank] + epoch.senseBit * ctx.world;
            size_t largest = 0;
            for (int peer = lane; peer < ctx.world; peer += WARP_SIZE) {
              const size_t bytes = announcements[peer].read(epoch.nextEpoch);
              largest = bytes > largest ? bytes : largest;
            }
            largest = WarpReduce<PurlinAtom::NARCH, ReduceOp::max>{}(largest);
            if (!lane) *maxSplit = largest;
          }
          __syncthreads();
          maxBytes = *maxSplit;
          __syncthreads();
          if (maxBytes * ctx.world <= TPolicy::LATENCY_THRESHOLD && maxBytes <= ctx.packetStride / 2) {
            using Packets = SNAC<PurlinAtom, PolicyLR, op, inputLayout, outputLayout, ro>;
            Packets::template run<Element, true>(args, ctx);
            return;
          }
        }
      }

      constexpr unsigned fixedChunk = TPolicy::CHUNK_SIZE;
      Window window{.stride = args.bytes, .chunkSize = fixedChunk == DYNAMIC_CHUNK_SIZE ? args.chunkSize : fixedChunk};
      if constexpr (cyclic) {
        const unsigned capacity = scattered || seam == Seam::tail ? ctx.stagingTRSize / ctx.world_l : ctx.stagingTRSize;
        // Cyclic staging can only reuse complete slots within each shard's region.
        if (capacity < window.chunkSize) window.chunkSize = cuda::round_down(capacity, alignment);
        const size_t slots = capacity / window.chunkSize;
        window.slots = cuda::fast_mod_div{slots < MAX_CHUNKS ? slots : MAX_CHUNKS};
        window.stride = static_cast<size_t>(window.slots) * window.chunkSize;
      }

      const int puts = seam == Seam::tail ? 0 : args.stageBlocks;
      if (args.bIdx < puts) {
        stage(args.forGroup(0, puts), ctx, epoch, window);
      } else {
        consume<Element>(args.forGroup(puts, static_cast<int>(args.blocks) - puts), ctx, epoch, window);
      }
      const auto next = chunkedNextEpoch(epoch.epoch, cuda::ceil_div(maxBytes, window.chunkSize));
      markEpoch<PurlinAtom>(ctx, cta, args.collBlocks, next);
      if constexpr (variable && !transposedV) {
        awaitVarlenSignal<PurlinAtom>(ctx, epoch.senseBit, epoch.nextEpoch, cta);
      }
    }

    __device__ __forceinline__
    static size_t activeSetRefresh(ActiveSet& active, const size_t* sizes, const Context& ctx,
      const size_t round, const size_t offset, const size_t chunk, const SnacArgs<int>& args, Byte** sources = nullptr) {
      constexpr size_t never = cuda::std::numeric_limits<size_t>::max();
      if (threadIdx.x < WARP_SIZE) {
        const auto lane = cuda::ptx::get_sreg_laneid();
        size_t minRemaining = never;
        int count = 0, hi = 0, last = -1;
        for (int first = 0; first < ctx.world; first += WARP_SIZE) {
          const int peer = first + lane;
          const size_t size = peer < ctx.world ? sizes[peer] : 0;
          const unsigned mask = __ballot_sync(0xffffffff, size > offset);
          if (size > offset) {
            const int i = count + __popc(mask & ((1u << lane) - 1));
            const size_t remaining = size - offset;
            const int bytes = static_cast<int>(remaining < chunk ? remaining : chunk);
            const auto [slice, start] = partitionChunk(bytes, args);
            const int vectors = slice / Config::ALIGNMENT_BYTES;
            active.peers()[i] = peer;
            active.starts(ctx.world)[i] = start;
            active.vectors(ctx.world)[i] = vectors;
            if (sources) sources[i] = ctx.staging[peer];
            minRemaining = remaining < minRemaining ? remaining : minRemaining;
            hi = bytes > hi ? bytes : hi;
            if (vectors) {
              const int key = (vectors - 1) / stageVectors * MAX_RANKS_PER_DOMAIN + i;
              last = key > last ? key : last;
            }
          }
          count += __popc(mask);
        }
        minRemaining = WarpReduce<PurlinAtom::NARCH, ReduceOp::min>{}(minRemaining);
        hi = WarpReduce<PurlinAtom::NARCH, ReduceOp::max>{}(hi);
        last = WarpReduce<PurlinAtom::NARCH, ReduceOp::max>{}(last);
        if (!lane) {
          const size_t fullRounds = minRemaining / chunk;
          active.nextRefreshRound = count == 0 ? never : round + (fullRounds ? fullRounds : 1);
          const int lo = static_cast<int>(minRemaining < chunk ? minRemaining : chunk);
          active.count = count;
          active.uniformBytes = lo == hi ? hi : -1;
          active.logicalStages = last < 0 ? 0 : (last / MAX_RANKS_PER_DOMAIN) * count + last % MAX_RANKS_PER_DOMAIN + 1;
        }
      }
      __syncthreads();
      return active.nextRefreshRound;
    }

    __device__ __forceinline__
    static void stage(const SnacArgs<int>& args, const Context& ctx, const EpochState& epoch, const Window& w) {
      const size_t extent = variableShards ? ctx.vState.maxBytes : vExtent<inputLayout, outputLayout>(args, ctx);
      const size_t* sizes = transposedV ? args.inSizes : args.sizes;
      auto* offsets = variableShards ? reinterpret_cast<size_t*>(args.workspace + stageTableOffset) : nullptr;
      auto* active = variableShards ? reinterpret_cast<ActiveSet*>(offsets + smemTableStride<size_t>(ctx.world)) : nullptr;
      if constexpr (variableShards) prefixSum(sizes, offsets, ctx.world);
      auto* staging = ctx.staging[ctx.rank] + epoch.trStagingPrefix;
      size_t nextRefreshRound = 0;
      for (size_t round = 0, offset = 0; offset < extent; ++round, offset += w.chunkSize) {
        const size_t slot = cyclic ? round % w.slots : round;
        const uint64_t flag = epoch.nextEpoch + round;
        if constexpr (variableShards) {
          if (round == nextRefreshRound) {
            nextRefreshRound = activeSetRefresh(*active, sizes, ctx, round, offset, w.chunkSize, args);
          }
        }
        const int peers = variableShards ? active->count : static_cast<int>(ctx.world);
        if constexpr (cyclic) {
          if (round >= w.slots) {
            for (int i = threadIdx.x; i < peers; i += Config::THREADS) {
              const int peer = variableShards ? active->peers()[i] : i;
              if constexpr (seam == Seam::head && !multimem) {
                waitUntilAtLeast(ctx.gatherSignals[ctx.rank] + peer, flag - w.slots);
              }
              waitUntilAtLeast(ctx.consumedSignals[ctx.rank] + peer, flag - w.slots);
            }
            __syncthreads();
          }
        }
        const Byte* srcBase = args.src + offset;
        Byte* dstBase = staging + slot * w.chunkSize;
        if constexpr (variableShards) {
          ShardArgs src{.base = srcBase, .stride = args.bytes, .offsets = offsets,
            .peers = active->peers(), .starts = active->starts(ctx.world), .n = cuda::fast_mod_div<int>{peers}};
          ShardArgs dst{.base = dstBase, .stride = w.stride, .offsets = cyclic ? nullptr : offsets,
            .peers = src.peers, .starts = src.starts, .n = src.n};
          if (active->uniformBytes < 0) {
            PurlinAtom::copy(dst, JaggedCopyArgs{src, active->vectors(ctx.world), active->logicalStages}, 0, args.workspace);
          } else {
            PurlinAtom::copy(dst, src, active->vectors(ctx.world)[0] * Config::ALIGNMENT_BYTES, args.workspace);
          }
        }
        else {
          const size_t remaining = extent - offset;
          const int chunkBytes = static_cast<int>(remaining < w.chunkSize ? remaining : w.chunkSize);
          const auto [bytes, start] = partitionChunk(chunkBytes, args);
          if constexpr (scattered) {
            const StridedCopyArgs<const Byte*, decltype(ctx.world)> src{.address = srcBase + start, .stride = args.bytes, .n = ctx.world};
            const StridedCopyArgs<Byte*, decltype(ctx.world)> dst{.address = dstBase + start, .stride = w.stride, .n = ctx.world};
            PurlinAtom::copy(dst, src, bytes, args.workspace);
          }
          else {
            PurlinAtom::copy(dstBase + start, srcBase + start, bytes, args.workspace);
          }
        }
        __syncthreads();
        // notify
        if (threadIdx.x < WARP_SIZE && lastArrival(ctx.putCounter + slot, args.blocks)) {
          for (int i = static_cast<int>(cuda::ptx::get_sreg_laneid()); i < peers; i += WARP_SIZE) {
            const int peer = variableShards ? active->peers()[i] : i;
            signalOne(ctx.signals[peer] + ctx.rank, flag);
          }
        }
        __syncthreads();
      }
    }

    template<typename Element>
    __device__ __forceinline__
    static void consume(const SnacArgs<int>& args, const Context& ctx, const EpochState& epoch, const Window& w) {
      constexpr bool localGather = multimem && seam == Seam::tail;
      const size_t extent = variableCopy ? (transposedV ? ctx.vState.maxOutBytes : ctx.vState.maxBytes)
                                         : vExtent<inputLayout, outputLayout>(args, ctx);
      const size_t region = !scattered ? 0 : variable && !cyclic ? ctx.vState.offset : ctx.rank * w.stride;
      auto* ready = (seam == Seam::tail ? ctx.gatherSignals : ctx.signals)[ctx.rank];
      auto** sources = reinterpret_cast<Byte**>(args.workspace + consumeTableOffset);
      auto* offsets = variableCopy ? reinterpret_cast<size_t*>(sources + smemTableStride<Byte*>(ctx.world)) : nullptr;
      auto* active = variableCopy ? reinterpret_cast<ActiveSet*>(offsets + smemTableStride<size_t>(ctx.world)) : nullptr;
      if constexpr (variableCopy) {
        prefixSum(args.sizes, offsets, ctx.world);
      }
      else if constexpr (op == ConsumeOp::copy || !multimem) {
        for (int peer = threadIdx.x; peer < ctx.world; peer += Config::THREADS) {
          const size_t shard = seam == Seam::tail ? peer * w.stride : 0;
          sources[peer] = ctx.staging[localGather ? ctx.rank : peer] + shard;
        }
      }
      size_t nextRefreshRound = 0;
      for (size_t round = 0, offset = 0; offset < extent; ++round, offset += w.chunkSize) {
        const size_t remaining = extent - offset;
        const int bytes = static_cast<int>(remaining < w.chunkSize ? remaining : w.chunkSize);
        const size_t slot = cyclic ? round % w.slots : round;
        const size_t base = epoch.trStagingPrefix + region + slot * w.chunkSize;
        const uint64_t flag = epoch.nextEpoch + round;
        if constexpr (variableCopy) {
          if (round == nextRefreshRound) {
            nextRefreshRound = activeSetRefresh(*active, args.sizes, ctx, round, offset, w.chunkSize, args, sources);
          }
        }
        const int peers = variableCopy ? active->count : static_cast<int>(ctx.world);
        for (int i = threadIdx.x; i < peers; i += Config::THREADS) {
          waitUntilAtLeast(ready + (variableCopy ? active->peers()[i] : i), flag);
        }
        __syncthreads();
        if constexpr (op == ConsumeOp::reduce) {
          const auto [slice, start] = partitionChunk(bytes, args);
          auto* result = args.dst + offset;
          if constexpr (seam == Seam::head) {
            result = (multimem ? ctx.mcStagingTR : ctx.staging[ctx.rank]) + base;
          }
          auto* dst = reinterpret_cast<Element*>(result + start);
          if constexpr (multimem) {
            constexpr auto store = seam == Seam::head ? ReduceResult::multicast : ReduceResult::unicast;
            PurlinAtom::template reduce<store, ro>(dst, ctx.mcStagingTR + base + start, slice, peers, args.workspace);
          } else {
            const MultiCopyArgs<decltype(ctx.world)> src{.addresses = sources, .n = ctx.world, .byteOffset = base + start};
            PurlinAtom::template reduce<ReduceResult::unicast, ro>(dst, src, slice, ctx.world, args.workspace);
          }
        }
        else if constexpr (variableCopy) {
          if (active->uniformBytes < 0) {
            const ShardArgs<Byte**> src{.base = sources, .starts = active->starts(ctx.world),
              .n = cuda::fast_mod_div<int>{peers}, .byteOffset = base};
            const ShardArgs<Byte*> dst{.base = args.dst + offset, .offsets = offsets,
              .peers = active->peers(), .starts = src.starts, .n = src.n};
            PurlinAtom::copy(dst, JaggedCopyArgs{src, active->vectors(ctx.world), active->logicalStages}, 0, args.workspace);
          } else {
            const auto [slice, start] = partitionChunk(active->uniformBytes, args);
            const MultiCopyArgs src{.addresses = sources, .n = cuda::fast_mod_div<int>{peers}, .byteOffset = base + start};
            const ShardArgs<Byte*> dst{.base = args.dst + offset + start, .offsets = offsets,
              .peers = active->peers(), .n = src.n};
            PurlinAtom::copy(dst, src, slice, args.workspace);
          }
        }
        else {
          const auto [slice, start] = partitionChunk(bytes, args);
          const MultiCopyArgs<decltype(ctx.world)> src{.addresses = sources, .n = ctx.world, .byteOffset = base + start};
          const StridedCopyArgs<Byte*, decltype(ctx.world)> dst{.address = args.dst + offset + start, .stride = args.bytes, .n = ctx.world};
          PurlinAtom::copy(dst, src, slice, args.workspace);
        }

        // The head publishes every result. Other consumers only release slots that will be reused.
        if (seam == Seam::head || (cyclic && remaining > w.stride)) {
          __syncthreads();
          auto* counter = op == ConsumeOp::reduce ? ctx.redCounter : ctx.consumedCounter;
          if (threadIdx.x < WARP_SIZE && lastArrival(counter + slot, args.blocks)) {
            for (int i = static_cast<int>(cuda::ptx::get_sreg_laneid()); i < peers; i += WARP_SIZE) {
              const int peer = variableCopy ? active->peers()[i] : i;
              auto* signal = seam == Seam::head ? ctx.gatherSignals[peer] + ctx.rank :
                localGather ? ctx.consumedSignals[ctx.rank] + peer : ctx.consumedSignals[peer] + ctx.rank;
              signalOne(signal, flag);
            }
          }
        }
        __syncthreads();
      }
    }
  };

  struct LRArgs {
    const cuda::std::byte* src;
    cuda::std::byte** const staging;
    cuda::std::byte* localStaging;
    cuda::std::byte* dst;
    const uint64_t flag;
    const size_t bufferStride;
    const size_t stagingOffset;
    size_t bytes;
    const size_t maxBytes;
    const size_t* inSizes = nullptr;
    const size_t* sizes = nullptr;
    const size_t* inOffsets = nullptr;
    const size_t* offsets = nullptr;
    const int blocks;
    const cuda::fast_mod_div<int, true> world;
    const int rank;
    const int bIdx;
    bool isInPlace;

    __device__ __forceinline__
    size_t resultOffset() const { return bufferStride / 2; }

    __device__ __forceinline__
    LRP* outgoingPackets(int peer, size_t offset = 0) const {
      return reinterpret_cast<LRP*>(staging[peer] + stagingOffset + offset);
    }
  };

  template<
    typename PurlinAtom,
    ConsumeOp op,
    DataLayout inputLayout,
    DataLayout outputLayout,
    ReduceOp ro,
    Seam seam
  >
  struct SNAC<PurlinAtom, PolicyLR, op, inputLayout, outputLayout, ro, seam> : SNACInterface {
    using Config = typename PurlinAtom::BaseConfig;
    using AtomType = PurlinAtom;
    using CollType = PolicyLR;
    static constexpr ConsumeOp OP = op;
    static constexpr DataLayout INPUT = inputLayout;
    static constexpr DataLayout OUTPUT = outputLayout;
    static constexpr ReduceOp RO = ro;
    static constexpr Seam SEAM = seam;
    static constexpr bool CAN_HEAD = op == ConsumeOp::reduce;
    static constexpr bool CAN_TAIL = op == ConsumeOp::copy;
    static_assert(seam == Seam::none || (seam == Seam::head ? CAN_HEAD : CAN_TAIL),
      "this SNAC's consume has no hooks for the requested seam");

    static constexpr int smemBytes(int world) {
      if constexpr (!isVariable(inputLayout)) return 0;
      constexpr int precedingTables = outputLayout == DataLayout::transposedV ? 3 : 1;
      return (precedingTables * smemTableStride<size_t>(world) + world) * sizeof(size_t);
    }

    template<typename Element = void, bool exchanged = false, typename BT = int>
    __device__ __forceinline__
    static void run(const SnacArgs<BT> &args, const Context &ctx) {
      const int cta = static_cast<int>(blockIdx.x);
      const auto epochState = makeEpochState(ctx, cta);
      if constexpr (isVariable(inputLayout) && !exchanged) {
        postVarlenSignal<PurlinAtom>(ctx, epochState.senseBit, epochState.nextEpoch, cta);
      }
      const auto packets = Detail::makePacketArgs(args, ctx, epochState);
      if constexpr (seam != Seam::tail) stage(packets);
      consume<Element>(packets);
      __syncthreads();
      markEpoch<PurlinAtom>(ctx, cta, args.collBlocks, packets.flag);
      if constexpr (isVariable(inputLayout) && !exchanged) {
        awaitVarlenSignal<PurlinAtom>(ctx, epochState.senseBit, epochState.nextEpoch, cta);
      }
    }

    __device__ __forceinline__
    static void stage(const LRArgs& args) {
      using Stage = typename Detail::PacketStage;
      constexpr bool transposedV = outputLayout == DataLayout::transposedV;
      const typename Stage::Source src{
        .words = reinterpret_cast<const LRP::RT*>(args.src),
        .shardWords = args.bytes / wordBytes,
        .sizes = transposedV ? args.inSizes : args.sizes,
        .offsets = transposedV ? args.inOffsets : args.offsets,
        .n = static_cast<int>(args.world),
      };
      typename Detail::template PacketDestination<Stage> dst{.operation = {.src = src, .args = args}};
      const size_t words = inputLayout == DataLayout::scatteredV && !transposedV ? args.maxBytes / wordBytes : src.shardWords;
      Detail::forPacketTiles(args, words, [&](size_t first, size_t bytes) {
        dst.operation.firstWord = first;
        PurlinAtom::copy(dst, src, bytes, nullptr);
      });
    }

    template<typename Element = void, typename Args>
    __device__ __forceinline__
    static void consume(const Args& args) {
      size_t localOffset = 0;
      if constexpr (inputLayout == DataLayout::scattered) {
        localOffset = args.rank * args.bytes;
      } else if constexpr (inputLayout == DataLayout::scatteredV) {
        localOffset = (outputLayout == DataLayout::transposedV ? args.inOffsets : args.offsets)[args.rank];
      }
      typename Detail::template PacketSource<Args> src{
        .args = args,
        .localShard = reinterpret_cast<const Word*>(args.src + localOffset),
        .n = static_cast<int>(args.world)
      };
      if constexpr (op == ConsumeOp::copy) {
        using Copy = typename Detail::template PacketCopy<Args>;
        Detail::forCopyTiles(args, [&](int peer, int stride, int count, size_t first, size_t outputWord, size_t bytes) {
          src.n = count;
          src.firstWord = first;
          const typename Detail::template PacketDestination<Copy> dst{.operation = {
            .src = src, .dst = reinterpret_cast<Word*>(args.dst) + outputWord, .peer = peer, .stride = stride}};
          PurlinAtom::copy(dst, src, bytes, nullptr);
        });
      } else {
        Detail::forPacketTiles(args, args.bytes / wordBytes, [&](size_t first, size_t bytes) {
          src.firstWord = first;
          auto* tileDst = reinterpret_cast<Element*>(args.dst + first * wordBytes);
          PurlinAtom::template reduce<ReduceResult::unicast, ro, PurlinAtom::NARCH>(
            tileDst, src, bytes, src.n, nullptr);
        });
      }
    }

    using Word = LRP::RT;
    static constexpr int wordBytes = sizeof(Word);

  private:
    struct Detail {
      struct PacketStage : VectorPipelineOp {
        struct Source : CopyArgs {
          const Word* words;
          size_t shardWords;
          const size_t* sizes;
          const size_t* offsets;
          int n;
        };

        const Source& src;
        const LRArgs& args;
        size_t firstWord = 0;

        static constexpr bool packed = baseLayout(inputLayout) == DataLayout::packed;

        template<int Vectors>
        __device__ __forceinline__
        Word beginGroup() const {
          if constexpr (packed) return src.words[firstWord + threadIdx.x];
          else return {};
        }

        template<int BatchSize>
        __device__ __forceinline__
        void consume(const Word& broadcastWord, int, size_t localIndex, int firstPeer) const {
          const size_t index = firstWord + localIndex;
          purlin::static_for<BatchSize>([&](auto p) {
            const int peer = firstPeer + p;
            if (peer == args.rank) return;
            Word value;
            if constexpr (packed) {
              value = broadcastWord;
            } else if constexpr (inputLayout == DataLayout::scattered) {
              value = src.words[peer * src.shardWords + index];
            } else {
              static_assert(inputLayout == DataLayout::scatteredV);
              if (index >= src.sizes[peer] / sizeof(Word)) return;
              value = src.words[src.offsets[peer] / sizeof(Word) + index];
            }
            args.outgoingPackets(peer)[index].write(value, args.flag);
          });
        }

        template<int Vectors>
        __device__ __forceinline__
        void finishGroup(const Word&, size_t) const {}
      };

      template<typename Args>
      struct PacketSource : CopyArgs {
        const Args& args;
        const Word* localShard;
        int n;
        size_t firstWord = 0;

        __device__ __forceinline__
        LRP fetch(int peer, size_t index, bool wait = false) const {
          const size_t word = firstWord + index;
          if constexpr (seam != Seam::tail) {
            if (peer == args.rank) return {localShard[word], args.flag};
          }
          const auto* packets = reinterpret_cast<const LRP*>(args.localStaging + peer * args.bufferStride);
          return wait ? packets[word].wait(args.flag) : packets[word].load();
        }

        __device__ __forceinline__
        Word load(int peer, size_t index) const {
          return fetch(peer, index, true).data;
        }

        __device__ __forceinline__
        void publish(size_t index, const auto& result) const
          requires requires(const Args& a) { a.publish(index, Word{}); } {
          args.publish(firstWord + index, __builtin_bit_cast(Word, result));
        }
      };

      template<typename Args>
      struct PacketCopy : VectorPipelineOp {
        const PacketSource<Args>& src;
        Word* dst;
        int peer;
        int stride;
        struct State {};

        template<int>
        __device__ __forceinline__
        State beginGroup() const { return {}; }

        template<int BatchSize>
        __device__ __forceinline__
        void consume(const State&, int, size_t index, int firstSource) const {
          // Issue independent loads before polling any incomplete packet.
          LRP values[BatchSize];
          purlin::static_for<BatchSize>([&](auto p) {
            values[p] = src.fetch(peer + (firstSource + p) * stride, index);
          });
          purlin::static_for<BatchSize>([&](auto p) {
            const int delta = (firstSource + p) * stride;
            dst[index + delta * (src.args.bytes / wordBytes)] =
              values[p].flag == src.args.flag ? values[p].data : src.load(peer + delta, index);
          });
        }

        template<int>
        __device__ __forceinline__
        void finishGroup(const State&, size_t) const {}
      };

      template<typename Operation>
      struct PacketDestination : CopyArgs { Operation operation; };

      __device__ __forceinline__
      static void initPeers(int world, const auto& initPeer) {
        const int tid = static_cast<int>(threadIdx.x);
        if constexpr (MAX_RANKS_PER_DOMAIN > PurlinAtom::THREADS) {
          for (int peer = tid; peer < world; peer += PurlinAtom::THREADS) {
            initPeer(peer);
          }
        } else if (tid < world) {
          initPeer(tid);
        }
      }

      struct ComposedHeadArgs : LRArgs {
        __device__ __forceinline__
        void publish(size_t word, Word value) const {
          constexpr int worldUnroll = Config::WORLD_UNROLL;
          #pragma unroll worldUnroll
          for (int peer = 0; peer < world; ++peer) {
            if (peer != rank) outgoingPackets(peer, resultOffset())[word].write(value, flag);
          }
        }
      };

      template<typename BT>
      __device__ __forceinline__
      static auto makePacketArgs(const SnacArgs<BT>& args, const Context& ctx, const EpochState& epoch) {
        constexpr bool transposedV = inputLayout == DataLayout::scatteredV && outputLayout == DataLayout::transposedV;
        const auto bytes = vExtent<inputLayout, outputLayout>(args, ctx);
        LRArgs packets{
          .src = args.src,
          .staging = ctx.stagingLR,
          .localStaging = ctx.stagingLR[ctx.rank] + epoch.lrStagingPrefix,
          .dst = args.dst,
          .flag = epoch.nextEpoch,
          .bufferStride = ctx.packetStride,
          .stagingOffset = epoch.lrStagingPrefix + ctx.rank * ctx.packetStride,
          .bytes = transposedV ? ctx.vState.maxBytes : bytes,
          .maxBytes = transposedV ? ctx.vState.maxOutBytes : ctx.vState.maxBytes,
          .blocks = args.blocks,
          .world = ctx.world,
          .rank = ctx.rank,
          .bIdx = args.bIdx,
          .isInPlace = false,
        };
        if constexpr (isVariable(inputLayout)) {
          auto* offsets = reinterpret_cast<size_t*>(args.workspace);
          const int stride = smemTableStride<size_t>(ctx.world);
          auto* sizes = offsets + stride;
          auto* inSizes = transposedV ? sizes + stride : nullptr;
          auto* inOffsets = transposedV ? inSizes + stride : nullptr;
          packets.sizes = sizes;
          packets.offsets = offsets;
          if constexpr (transposedV) {
            packets.inSizes = inSizes;
            packets.inOffsets = inOffsets;
          }
          initPeers(ctx.world, [&](int peer) {
            sizes[peer] = args.sizes[peer];
            if constexpr (transposedV) inSizes[peer] = args.inSizes[peer];
          });
          prefixSum(args.sizes, offsets, ctx.world);
          if constexpr (transposedV) {
            prefixSum(args.inSizes, inOffsets, ctx.world);
          }
          __syncthreads();
        }
        if constexpr (seam == Seam::none) {
          if constexpr (op == ConsumeOp::copy && baseLayout(inputLayout) == DataLayout::packed) {
            const size_t offset = isVariable(inputLayout) ? packets.offsets[ctx.rank] : ctx.rank * bytes;
            packets.isInPlace = args.dst && args.src == args.dst + offset;
          }
          return packets;
        } else {
          packets.bytes = args.bytes / ctx.world_l;
          if constexpr (seam == Seam::head) {
            packets.dst += ctx.rank * packets.bytes;
            return ComposedHeadArgs{packets};
          } else {
            packets.localStaging += packets.resultOffset();
            packets.isInPlace = true;
            return packets;
          }
        }
      }

      __device__ __forceinline__
      static void forPacketTiles(const LRArgs& args, size_t words, const auto& runTile) {
        constexpr size_t tileWords = Config::THREADS;
        const size_t stride = static_cast<size_t>(args.blocks) * tileWords;
        for (size_t first = static_cast<size_t>(args.bIdx) * tileWords; first < words; first += stride) {
          runTile(first, (words - first < tileWords ? words - first : tileWords) * wordBytes);
        }
      }

      __device__ __forceinline__
      static void forCopyTiles(const LRArgs& args, const auto& runTile) {
        constexpr bool variable = isVariable(inputLayout);
        constexpr size_t tileWords = Config::THREADS;
        const size_t rowWords = alignUp((variable ? args.maxBytes : args.bytes) / wordBytes, tileWords);
        const int rows = static_cast<int>(args.world) - static_cast<int>(args.isInPlace);
        if (rowWords == 0) return;
        const int tiles = static_cast<int>(rowWords / tileWords);
        const int peerStride = variable || args.isInPlace ? rows :
          cuda::std::min(rows, cuda::std::max(1, args.blocks / tiles));
        forPacketTiles(args, peerStride * rowWords, [&](size_t position, size_t) {
          const int row = static_cast<int>(position / rowWords);
          const int peer = row + (args.isInPlace && row >= args.rank);
          const size_t first = position % rowWords;
          const size_t words = (variable ? args.sizes[peer] : args.bytes) / wordBytes;
          if (first >= words) return;
          const size_t offset = variable ? args.offsets[peer] / wordBytes : peer * words;
          const int count = 1 + (rows - 1 - row) / peerStride;
          runTile(peer, peerStride, count, first, offset + first, (words - first < tileWords ? words - first : tileWords) * wordBytes);
        });
      }
    };
  };

  template<typename S, Seam seam>
  struct WithSeam;

  template<typename PurlinAtom, typename TPolicy, ConsumeOp op, DataLayout inputLayout,
    DataLayout outputLayout, ReduceOp ro, Seam was, Seam seam>
  struct WithSeam<SNAC<PurlinAtom, TPolicy, op, inputLayout, outputLayout, ro, was>, seam> {
    using type = SNAC<PurlinAtom, TPolicy, op, inputLayout, outputLayout, ro, seam>;
  };

  template<typename A, typename B>
  struct Compose {
    static_assert(A::SEAM == Seam::none && B::SEAM == Seam::none);
    using Head = typename WithSeam<A, Seam::head>::type;
    using Tail = typename WithSeam<B, Seam::tail>::type;
    using PurlinAtom = typename Head::AtomType;
    using AtomType = PurlinAtom;
    using TPolicy = typename Head::CollType;
    static_assert(cuda::std::is_same_v<PurlinAtom, typename Tail::AtomType>, "a composition runs on one Atom");
    static_assert(cuda::std::is_same_v<TPolicy, typename Tail::CollType>,
      "a composition shares one collective configuration so its chunk flags line up");
    static_assert(Head::OUTPUT == Tail::INPUT,
      "the head's output layout is the tail's input layout");
    static_assert(Head::RO == Tail::RO, "the head and tail share one reduction operator");
    static_assert(Head::CAN_HEAD && Tail::CAN_TAIL,
      "the head's consume must publish into the seam and the tail's consume must read it");
    static_assert(!isVariable(Head::OUTPUT) && !isVariable(Tail::OUTPUT),
      "Compose splits the payload into equal shards so variable-size layouts are not supported");
    static_assert(Head::INPUT == DataLayout::scattered,
      "the in-place seam needs a scattered head input");

    static constexpr int smemBytes(int world) {
      const int head = Head::smemBytes(world), tail = Tail::smemBytes(world);
      return head > tail ? head : tail;
    }

    template<typename Element, typename BT>
    __device__ __forceinline__
    static void run(const SnacArgs<BT> &args, const Context &ctx) {
      const auto heads = args.headBlocks;
      const bool head = args.bIdx < heads;
      auto group = head ? args.forGroup(0, heads) : args.forGroup(heads, static_cast<int>(args.blocks) - heads);
      if constexpr (regimeOf<TPolicy> == Regime::throughput) group.bytes /= ctx.world_l;
      if (head) Head::template run<Element>(group, ctx);
      else Tail::run(group, ctx);
    }
  };
}
#endif // PURLIN_SNAC_CUH
