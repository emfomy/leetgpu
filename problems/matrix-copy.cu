#include <cuda_runtime.h>

inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

__global__ void copy_matrix_kernel(const float* A, float* B, int N) {
  auto idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= N * N) return;

  B[idx] = A[idx];
}

// A, B are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, float* B, int N) {
  int total = N * N;
  int threadsPerBlock = 256;
  int blocksPerGrid = ceil_div(total, threadsPerBlock);

  copy_matrix_kernel<<<blocksPerGrid, threadsPerBlock>>>(A, B, N);
  cudaDeviceSynchronize();
}
