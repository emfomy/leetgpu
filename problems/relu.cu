#include <cuda_runtime.h>

inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

__global__ void relu_kernel(const float* input, float* output, int N) {
  auto idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= N) return;

  output[idx] = input[idx] > 0 ? input[idx] : 0;
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int N) {
  int threadsPerBlock = 256;
  int blocksPerGrid = ceil_div(N, threadsPerBlock);

  relu_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, N);
  cudaDeviceSynchronize();
}
