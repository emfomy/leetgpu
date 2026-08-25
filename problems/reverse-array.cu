#include <cuda_runtime.h>

inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

__global__ void reverse_array(float* input, int N) {
  auto idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= N / 2) return;

  auto a = input[idx], b = input[N - idx - 1];
  input[idx] = b, input[N - idx - 1] = a;
}

// input is device pointer
extern "C" void solve(float* input, int N) {
  int threadsPerBlock = 256;
  int blocksPerGrid = ceil_div(N, threadsPerBlock);

  reverse_array<<<blocksPerGrid, threadsPerBlock>>>(input, N);
  cudaDeviceSynchronize();
}
