#include <cuda_runtime.h>

inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

__global__ void leaky_relu_kernel(const float* input, float* output, int N) {
  const auto alpha = 0.01f;
  auto idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= N) return;

  output[idx] = input[idx] > 0 ? input[idx] : alpha * input[idx];
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int N) {
  int threadsPerBlock = 256;
  int blocksPerGrid = ceil_div(N, threadsPerBlock);

  leaky_relu_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, N);
  cudaDeviceSynchronize();
}
