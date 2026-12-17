#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include <cuda/ptx>
#include <cuda/std/array>
#include <purlin/partition.cuh>
#include <purlin/pipeline.cuh>

namespace {
constexpr bool checkStagePartitions() {
  constexpr int stage = 8192, blocks = 12, alignment = 16;
  for (int bytes : {0, 16, 4096, blocks * stage - alignment, blocks * stage,
                    128 * stage, 128 * stage + alignment}) {
    int end = 0;
    for (int i = 0; i < blocks; ++i) {
      const auto [slice, start] = purlin::partitionStages<stage, alignment>(bytes, blocks, i);
      if (start != end || slice % alignment) return false;
      if (bytes >= blocks * stage) {
        if (slice < stage || (i != blocks - 1 && slice % stage)) return false;
      } else if (slice != purlin::partition<alignment>(bytes, blocks, i).bytes) return false;
      end += slice;
    }
    if (end != bytes) return false;
  }
  return true;
}
static_assert(checkStagePartitions());

template<int stages, int threads = 64>
struct Config {
  static constexpr int THREADS = threads;
  static constexpr int ELEMS_PER_THREAD = 2;
  static constexpr int PIPE_STAGES = stages;
};

// Synchronous transfers exercise the scheduler without any cp.async machinery.
template<typename C>
struct SynchronousOperation : purlin::PipelineOperation {
  using Value = uint32_t;
  using Values = cuda::std::array<Value, C::ELEMS_PER_THREAD>;
  static constexpr int STAGE_ELEMENTS = C::THREADS * C::ELEMS_PER_THREAD;
  const Value* source;
  Value* destination;
  Value* workspace;
  int totalStages;
  unsigned int id;
  int commits = 0;
  int advances = 0;
  int waits = 0;
  int consumed = 0;
  bool valid = true;

  __device__ SynchronousOperation(const Value* src, Value* dst, Value* shared, int stages, unsigned int threadId) :
    source(src), destination(dst), workspace(shared), totalStages(stages), id(threadId) {}

  __device__ void advance() { ++advances; }

  __device__ void prefetch(int row, int stage) const {
    purlin::static_for<C::ELEMS_PER_THREAD>([&](auto i) {
      const auto offset = i * C::THREADS + id;
      workspace[row * STAGE_ELEMENTS + offset] = source[stage * STAGE_ELEMENTS + offset];
    });
  }

  __device__ Values refill(int row, int stage) const {
    const auto values = read(row);
    prefetch(row, stage);
    return values;
  }

  __device__ Values read(int row) const {
    Values values;
    purlin::static_for<C::ELEMS_PER_THREAD>([&](auto i) {
      values[i] = workspace[row * STAGE_ELEMENTS + i * C::THREADS + id];
    });
    return values;
  }

  __device__ void commit() { ++commits; }

  template<int N>
  __device__ void wait() {
    if (totalStages < C::PIPE_STAGES) {
      valid = valid && N == 0 && commits == totalStages && consumed == 0;
    } else {
      const int remaining = totalStages - waits - 1;
      valid = valid && N == (remaining < C::PIPE_STAGES ? remaining : C::PIPE_STAGES - 1);
    }
    ++waits;
  }

  __device__ void consume(int stage, const Values& values) {
    const int expectedCommits = stage + C::PIPE_STAGES + 1;
    valid = valid && commits == (expectedCommits < totalStages ? expectedCommits : totalStages);
    valid = valid && stage == consumed && advances == stage + 1;
    ++consumed;
    purlin::static_for<C::ELEMS_PER_THREAD>([&](auto element) {
      destination[stage * STAGE_ELEMENTS + element * C::THREADS + id] =
        values[element] ^ 0x5a5a5a5au;
    });
  }
};

static_assert(cuda::std::is_empty_v<purlin::PipelineOperation>);
static_assert(!cuda::std::is_polymorphic_v<purlin::PipelineOperation>);

template<typename C, bool warpPipelines>
__global__ void checkPipeline(const uint32_t* source, uint32_t* destination, int stages, int* errors) {
  extern __shared__ __align__(16) uint32_t workspace[];
  constexpr int groups = warpPipelines ? 2 : 1;
  const auto group = warpPipelines ? threadIdx.x / C::THREADS : 0u;
  const auto id = warpPipelines ? cuda::ptx::get_sreg_laneid() : threadIdx.x;
  const int groupElements = stages * C::THREADS * C::ELEMS_PER_THREAD;
  const auto offset = (blockIdx.x * groups + group) * groupElements;
  auto* groupWorkspace = workspace + group * C::PIPE_STAGES * C::THREADS * C::ELEMS_PER_THREAD;
  SynchronousOperation<C> operation{
    source + offset, destination + offset, groupWorkspace, stages, id};
  purlin::Pipeline<C>::run(stages, operation);
  const int expectedWaits = stages > 0 && stages < C::PIPE_STAGES ? 1 : stages;
  if (!operation.valid || operation.commits != stages || operation.advances != stages ||
      operation.waits != expectedWaits || operation.consumed != stages) {
    atomicAdd(errors, 1);
  }
}

void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<int depth, bool warpPipelines = false>
void runCase(int stages) {
  using C = Config<depth, warpPipelines ? 32 : 64>;
  constexpr int blocks = 3;
  constexpr int groups = warpPipelines ? 2 : 1;
  const int count = blocks * groups * stages * C::THREADS * C::ELEMS_PER_THREAD;
  const size_t bytes = (count + 1) * sizeof(uint32_t);
  std::vector<uint32_t> source(count + 1);
  std::vector<uint32_t> result(count + 1);
  for (int i = 0; i < count; ++i) source[i] = 17u * i + 3u;
  uint32_t* deviceSource = nullptr;
  uint32_t* deviceDestination = nullptr;
  int* deviceErrors = nullptr;
  check(cudaMalloc(&deviceSource, bytes));
  check(cudaMalloc(&deviceDestination, bytes));
  check(cudaMalloc(&deviceErrors, sizeof(int)));
  check(cudaMemcpy(deviceSource, source.data(), bytes, cudaMemcpyHostToDevice));
  check(cudaMemset(deviceDestination, 0, bytes));
  check(cudaMemset(deviceErrors, 0, sizeof(int)));
  constexpr int smem = groups * depth * C::THREADS * C::ELEMS_PER_THREAD * sizeof(uint32_t);
  checkPipeline<C, warpPipelines><<<blocks, groups * C::THREADS, smem>>>(
    deviceSource, deviceDestination, stages, deviceErrors);
  check(cudaGetLastError());
  check(cudaMemcpy(result.data(), deviceDestination, bytes, cudaMemcpyDeviceToHost));
  int errors = 0;
  check(cudaMemcpy(&errors, deviceErrors, sizeof(int), cudaMemcpyDeviceToHost));
  check(cudaFree(deviceSource));
  check(cudaFree(deviceDestination));
  check(cudaFree(deviceErrors));
  if (errors) throw std::runtime_error("Pipeline operation hook ordering failed");
  if (result[count] != 0) throw std::runtime_error("Pipeline wrote past the final stage");
  for (int i = 0; i < count; ++i) {
    if (result[i] != (source[i] ^ 0x5a5a5a5au)) {
      throw std::runtime_error("Pipeline produced incorrect data");
    }
  }
}

template<int depth>
void runDepth() {
  for (int stages = 0; stages < depth; ++stages) {
    runCase<depth>(stages);
    runCase<depth, true>(stages);
  }
  runCase<depth>(depth); // Priming followed immediately by draining.
  runCase<depth>(depth + 1);
  runCase<depth>(3 * depth + 2); // Multiple wraps of the shared-memory ring.
  runCase<depth, true>(depth); // Two independent warp pipelines in one block.
  runCase<depth, true>(depth + 1);
  runCase<depth, true>(3 * depth + 2);
}
}

int main() {
  try {
    runDepth<1>();
    runDepth<2>();
    runDepth<4>();
    runDepth<8>();
    std::puts("Pipeline checks passed for block and warp groups, depths 1/2/4/8");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
