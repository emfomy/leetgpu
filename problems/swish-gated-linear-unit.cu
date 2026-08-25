#include <cuda_runtime.h>

inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

// sigma(x) = (1 + tanh(x/2))/2
__global__ void swiglu_kernel(const float* input, float* output, int halfN) {
  auto idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= halfN) return;

  // auto x1 = input[idx];
  // auto x2 = input[idx + halfN];
  // auto sigma = fmaf(tanhf(0.5f * x1), 0.5f, 0.5f);
  // output[idx] = x1 * x2 * sigma;

  auto x1 = input[idx];
  auto x2 = input[idx + halfN];
  auto sigma = 1.f / (1.f + expf(-x1));
  output[idx] = x1 * x2 * sigma;
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
  int halfN = N / 2;
  int threadsPerBlock = 256;
  int blocksPerGrid = ceil_div(halfN, threadsPerBlock);

  swiglu_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, halfN);
  cudaDeviceSynchronize();
}
