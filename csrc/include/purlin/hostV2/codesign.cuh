//
// Created by osayamen on 12/6/26.
//

#ifndef PURLIN_CODESIGN_CUH
#define PURLIN_CODESIGN_CUH
#include <purlin/base.cuh>
#include <purlin/packet.cuh>
namespace purlin {
  template<int arch, Regime regime>
  requires(arch >= 700)
  struct Policy;

  template<int arch>
  struct HardwareInfo {
    static constexpr int BDP = 512 * 1024;
    static constexpr int MAX_CONSUMER_CTAS = 8;
  };
  template<>
  struct HardwareInfo<800> {
    static constexpr int BDP = 512 * 1024;
    static constexpr int MAX_CONSUMER_CTAS = 8;
  };
  template<>
  struct HardwareInfo<900> {
    static constexpr int BDP = 1024 * 1024;
    static constexpr int MAX_CONSUMER_CTAS = 8;
  };
  template<>
  struct HardwareInfo<1000> {
    static constexpr int BDP = 2 * 1024 * 1024;
    static constexpr int MAX_CONSUMER_CTAS = 16;
  };
  
  template<int arch>
  struct Policy<arch, Regime::latency> {
    static constexpr int THREADS = 256;
    static constexpr int WORLD_UNROLL = 2;
    static constexpr int UNROLL_FACTOR = 1;
    static constexpr int ALIGNMENT = sizeof(LRP::RT);
  };
  template<int arch>
  struct Policy<arch, Regime::throughput> {
    static constexpr int MAX_CONSUMER_CTAS = 8;
    static constexpr int BDP = 512 * 1024; // bandwidth delay product
    static constexpr int ATOM_PIPE_STAGES = 8;
    static constexpr int ATOM_ELEMS_PER_THREAD = arch <= 800 ? 2 : 4;
    static constexpr int THREADS = 256;
    static constexpr int ALIGNMENT = 16;
    static constexpr int ATOM_STAGE_BYTES =
      ATOM_ELEMS_PER_THREAD * THREADS * ALIGNMENT;
    static constexpr int CONSUMER_CTAS =
      cuda::std::min(MAX_CONSUMER_CTAS,
        BDP / (ATOM_STAGE_BYTES * ATOM_PIPE_STAGES));
    static constexpr int STAGING_CTAS = 16;
    static constexpr size_t CHUNK_SIZE = 1024UL * 1024UL;
    static_assert(CHUNK_SIZE >= ATOM_STAGE_BYTES * CONSUMER_CTAS);
  };
}
#endif //PURLIN_CODESIGN_CUH
