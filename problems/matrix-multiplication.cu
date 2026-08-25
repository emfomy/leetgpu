#include <cuda_runtime.h>

inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

__global__ void matrix_multiplication_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
  auto row = blockIdx.y * blockDim.y + threadIdx.y;  // M
  auto col = blockIdx.x * blockDim.x + threadIdx.x;  // K
  if (row >= M || col >= K) return;

  auto val = 0.f;
  for (auto i = 0; i < N; ++i) val += A[row * N + i] * B[i * K + col];
  C[row * K + col] = val;
}

// A, B, C are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K) {
  dim3 threadsPerBlock(16, 16);
  dim3 blocksPerGrid(ceil_div(K, threadsPerBlock.x),  //
                     ceil_div(M, threadsPerBlock.y));

  matrix_multiplication_kernel<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, M, N, K);
  cudaDeviceSynchronize();
}
