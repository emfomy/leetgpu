#include <cuda_runtime.h>

inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

// sigma(x) = (1 + tanh(x/2))/2
__global__ void silu_kernel(const float* input, float* output, int N) {
  auto idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= N) return;

  auto x = input[idx];
  auto sigma = fmaf(tanhf(0.5f * x), 0.5f, 0.5f);
  output[idx] = x * sigma;
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
  int threadsPerBlock = 256;
  int blocksPerGrid = ceil_div(N, threadsPerBlock);

  silu_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, N);
  cudaDeviceSynchronize();
}
