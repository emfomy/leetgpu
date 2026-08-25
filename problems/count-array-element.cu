#include <cuda_runtime.h>

inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

__global__ void count_equal_kernel(const int* input, int* output, int N, int K) {
  auto idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= N) return;

  if (input[idx] == K) atomicAdd(output, 1);
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const int* input, int* output, int N, int K) {
  int threadsPerBlock = 256;
  int blocksPerGrid = ceil_div(N, threadsPerBlock);

  count_equal_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, N, K);
  cudaDeviceSynchronize();
}
