//
// Created by azureuser on 12/12/26.
//

#ifndef PURLIN_UTIL_CUH
#define PURLIN_UTIL_CUH
#include <cstdio>
#include <cstdlib>
#include <mutex>

#if !defined(CHECK_CUDA)
#define CHECK_CUDA(call)                                                      \
  do {                                                                        \
    const cudaError_t status_ = (call);                                       \
    if (status_ != cudaSuccess) {                                             \
      std::fprintf(stderr, "CUDA error at %s:%d for %s: %s (%s)\n",           \
        __FILE__, __LINE__, #call, cudaGetErrorName(status_),                 \
        cudaGetErrorString(status_));                                         \
      std::fflush(stderr);                                                    \
      std::exit(EXIT_FAILURE);                                                \
    }                                                                         \
  } while (0)
#endif
namespace purlin {
  template <auto Kernel>
  __host__ __forceinline__
  void ensureOptIn(const int& smem) {
    if (smem > 0) {
      static std::once_flag flag;
      std::call_once(flag, [&smem] {
        CHECK_CUDA(cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      });
    }
  }
}
#endif //PURLIN_UTIL_CUH
