#include <cstddef>
#include <stdexcept>
#include <string>

#include <purlin/core.cuh>
#include <purlin/benchmark/benchmark.cuh>
#include <purlin/benchmark/data.cuh>
#include <purlin/benchmark/device_buffer.cuh>
#include <purlin/benchmark/kernel.cuh>
#include <purlin/benchmark/matx_validation.cuh>
#include <purlin/benchmark/purlin_runtime.cuh>
#include <purlin/host/allGather.cuh>

constexpr auto threads = 128;
constexpr auto unrollFactor = 2;
constexpr auto alignment = 16;

constexpr auto pipeStages = 8;
constexpr auto elementsPerThread = 8;

constexpr auto nArch = purlin::normalizeArch<ARCH>();
constexpr auto worldUnroll = 2;
using TRConfig = purlin::Configuration<
    threads,
    alignment,
    pipeStages,
    elementsPerThread,
    unrollFactor
>;
constexpr auto t128Lower = 128 * 1024;
constexpr auto t128Higher = 1024 * 1024;
using TR128Config = purlin::Configuration<
    128, /*threads*/
    alignment,
    pipeStages,
    elementsPerThread,
    unrollFactor
>;

using LRConfig = purlin::Configuration<
    512, /*threads*/
  alignment,
  purlin::UNUSED,
  purlin::UNUSED,
  unrollFactor,
  worldUnroll
>;

struct Args {
  const cuda::std::byte* const src;
  cuda::std::byte* const dst;
  const size_t bytes;
  const cuda::fast_mod_div<long int> blocks;
};

__host__ __forceinline__
  constexpr auto getRegime(const size_t& bytesPerRank, const int& world) {
  switch (world) {
    case 4: {
      if (bytesPerRank <= 128 * 1024) {
        return purlin::Regime::latency;
      }
      return purlin::Regime::throughput;
    }
      break;
    case 8: {
      if (bytesPerRank <= 128 * 1024) {
        return purlin::Regime::latency;
      }
      return purlin::Regime::throughput;
    }
      break;
    default: {
      if (bytesPerRank <= 512 * 1024) {
        return purlin::Regime::latency;
      }
      return purlin::Regime::throughput;
    }
  }
}

// 2MiB -> 4MiB <= globalBytes <= 16MiB
// 4MiB -> 32MiB <= globalBytes <= 128MiB
constexpr size_t CHUNK_SIZE = 4 * 1024 * 1024;
constexpr auto PUT_BLOCKS = 32; // 16 or 32
template<typename PurlinAtom, typename TPolicy>
__launch_bounds__(PurlinAtom::THREADS, 1)
__global__ void allGather(const __grid_constant__ Args kArgs, const __grid_constant__ purlin::Context ctx) {
  extern __shared__ __align__(bench::sharedMemoryAlignment) cuda::std::byte workspace[];
  const purlin::SnacArgs<cuda::fast_mod_div<long int>> args{
    .dst = kArgs.dst,
    .src = kArgs.src,
    .bytes = kArgs.bytes,
    .workspace = workspace,
    .blocks = kArgs.blocks,
    .collBlocks = static_cast<int>(kArgs.blocks),
  };
  purlin::allGather<PurlinAtom, TPolicy>(args, ctx);
}

__host__
void agHost(const bench::KernelOptions& options) {
  bench::PurlinRuntime runtime;
  const auto world = runtime.world;
  const auto rank = runtime.rank;
  const auto stream = runtime.stream;
  const auto& prop = runtime.deviceProperties;
  auto& ctx = runtime.context;
  const auto num_sms = prop.multiProcessorCount;
  if (rank == 0) {
    printf("world,localBytes,globalBytes,purlin(ms),purlin(GB/s),error(%%),nArch,GPUName,threads,"
           "pipeStages,stageExtent,unrollFactor,worldUnroll,"
           "SMsOnGPU,putBlocks,consumerBlocks,blocks,chunkSize(MiB),warmup,runs,graph_launches\n");
  }
  using PurlinAtomLR = purlin::Atom<nArch, LRConfig>;
  using PurlinAtomTR = purlin::Atom<nArch, TRConfig>;
  using PurlinAtomTR128 = purlin::Atom<nArch, TR128Config>;
  using Resident = purlin::CollectiveConfig<PUT_BLOCKS, purlin::UNUSED, CHUNK_SIZE>;
  using Cyclic = purlin::CollectiveConfig<PUT_BLOCKS, purlin::UNUSED, CHUNK_SIZE, 0, purlin::StagingMode::cyclic>;
  constexpr auto smem = PurlinAtomTR::COPY_PIPELINE_SMEM_BYTES;
  constexpr auto smem128 = PurlinAtomTR128::COPY_PIPELINE_SMEM_BYTES;
  const auto configure = [&]<typename Policy> {
    bench::configureKernel(allGather<PurlinAtomTR, Policy>, smem, prop);
    bench::configureKernel(allGather<PurlinAtomTR128, Policy>, smem128, prop);
  };
  configure.template operator()<Resident>();
  configure.template operator()<Cyclic>();
  const auto CTAsUpperLR = cuda::std::min(64U, cuda::std::bit_floor(static_cast<uint32_t>(num_sms)));
  const auto maxCTAs = cuda::std::min(static_cast<size_t>(num_sms), purlin::MAX_NUM_CTAS);

  const size_t maximumTotal = bench::checkedMultiply(options.maxBytes, world);
  bench::DeviceBuffer<cuda::std::byte> source(options.maxBytes, stream);
  bench::DeviceBuffer<cuda::std::byte> destination(maximumTotal, stream);
  bench::DeviceBuffer<cuda::std::byte> reference(maximumTotal, stream);
  const auto seed = bench::broadcastRandomSeed(rank, options.seed);
  bench::reportSeed(rank, seed);
  bench::forEachPowerOfTwoSize(options.minBytes, options.maxBytes, [&](const size_t localBytes) {
    const size_t total = bench::checkedMultiply(localBytes, world);
    bench::fillRandomBytes(source.get(), localBytes, bench::gatherSeed(seed, rank), stream);
    const auto isLR = getRegime(localBytes, world) == purlin::Regime::latency && localBytes <= ctx.packetStride / 2;
    int blocks = 0;
    if (isLR) {
      blocks = cuda::std::min(cuda::ceil_div(localBytes, PurlinAtomLR::THREADS*sizeof(purlin::LRP::RT)),
        static_cast<size_t>(CTAsUpperLR));
    }
    else {
      blocks = purlin::getTRBlocks<PurlinAtomTR>(total, PUT_BLOCKS, options.maxBlocks);
    }
    if (blocks < 1 || static_cast<size_t>(blocks) > maxCTAs) {
      throw std::runtime_error("All-gather grid exceeds the supported block count");
    }
    const Args kArgs{
      .src = source.get(),
      .dst = destination.get(),
      .bytes = localBytes,
      .blocks = cuda::fast_mod_div<long int>{blocks}
    };
    const bool use128 = world >= 4 && localBytes <= CHUNK_SIZE && localBytes >= t128Lower && localBytes <= t128Higher;
    const auto operation = [&] {
      if (isLR) {
        allGather<PurlinAtomLR, purlin::CollectiveConfigLR>
          <<<blocks, PurlinAtomLR::THREADS, 0, stream>>>(kArgs, ctx);
        return;
      }
      const auto launch = [&]<typename Policy> {
        if (use128) {
          allGather<PurlinAtomTR128, Policy><<<blocks, PurlinAtomTR128::THREADS, smem128, stream>>>(kArgs, ctx);
        } else {
          allGather<PurlinAtomTR, Policy><<<blocks, PurlinAtomTR::THREADS, smem, stream>>>(kArgs, ctx);
        }
      };
      if (localBytes > ctx.stagingTRSize) launch.template operator()<Cyclic>();
      else launch.template operator()<Resident>();
    };
    operation();
    CHECK_CUDA(cudaGetLastError());
    for (int peer = 0; peer < world; ++peer) {
      bench::fillRandomBytes(reference.get() + peer * localBytes, localBytes,
        bench::gatherSeed(seed, peer), stream);
    }
    const double errorPercentage = bench::maxErrorPercentage(
      bench::matxByteMismatches(destination.get(), reference.get(), total, stream), total);
    const double milliseconds = bench::measureOperation(stream, MPI_COMM_WORLD, options, operation);
    const auto usedThreads = use128 ? PurlinAtomTR128::THREADS : PurlinAtomTR::THREADS;
    if (rank == 0) {
      printf("%d, %lu, %lu, %lf, %lf, %lf, %d, %s, %d, %s, %s, %s, %s, %d, %s, %s, %d, %s, %d, %d, %d\n",
        world, localBytes, world * localBytes, milliseconds, bench::bandwidth(total, milliseconds), errorPercentage, nArch,
        prop.name,
        isLR ? PurlinAtomLR::THREADS : usedThreads,
        isLR ? "N/A" : std::to_string(pipeStages).c_str(),
        isLR ? "N/A" : std::to_string(elementsPerThread).c_str(),
        isLR ? "N/A" : std::to_string(unrollFactor).c_str(),
        isLR ? std::to_string(worldUnroll).c_str() : "N/A",
        num_sms,
        isLR ? "N/A" : std::to_string(PUT_BLOCKS).c_str(),
        isLR ? "N/A" : std::to_string(blocks - PUT_BLOCKS).c_str(),
        blocks,
        isLR ? "N/A" : std::to_string(CHUNK_SIZE / (1024UL * 1024)).c_str(),
        bench::effectiveWarmup(options.graphLaunches, options.runs, options.warmup), options.runs,options.graphLaunches);
    }
  });
}

// ./ag [minBytes] [maxBytes] [maxBlocks] [graphLaunches] [runs] [warmup] [seed]
int main(int argc, char** argv) {
  try {
    const auto options = bench::parseKernelOptions(argc, argv);
    bench::validatePurlinOptions(options);
    agHost(options);
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    return bench::reportFailure(error);
  }
}
