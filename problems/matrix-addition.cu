#include <cuda_runtime.h>

inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

__global__ void matrix_add(const float* A, const float* B, float* C, int N) {
  auto idx = blockIdx.x * blockDim.x + threadIdx.x;  // N*N
  if (idx >= N * N) return;

  C[idx] = A[idx] + B[idx];
}

// A, B, C are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* C, int N) {
  int threadsPerBlock = 256;
  int blocksPerGrid = ceil_div(N * N, threadsPerBlock);

  matrix_add<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, N);
  cudaDeviceSynchronize();
}
