#include <cuda_runtime.h>

inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

__global__ void count_2d_equal_kernel(const int* input, int* output, int N, int M, int K) {
  auto row = blockIdx.y * blockDim.y + threadIdx.y;  // N
  auto col = blockIdx.x * blockDim.x + threadIdx.x;  // M
  if (row >= N || col >= M) return;
  auto idx = row * M + col;

  if (input[idx] == K) atomicAdd(output, 1);
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const int* input, int* output, int N, int M, int K) {
  dim3 threadsPerBlock(16, 16);
  dim3 blocksPerGrid(ceil_div(M, threadsPerBlock.x),  //
                     ceil_div(N, threadsPerBlock.y));

  count_2d_equal_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, N, M, K);
  cudaDeviceSynchronize();
}
