#include <cuda_runtime.h>

inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

__global__ void matrix_transpose_kernel(const float* input, float* output, int rows, int cols) {
  auto row = blockIdx.y * blockDim.y + threadIdx.y;
  auto col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows || col >= cols) return;

  output[col * rows + row] = input[row * cols + col];
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int rows, int cols) {
  dim3 threadsPerBlock(16, 16);
  dim3 blocksPerGrid(ceil_div(cols, threadsPerBlock.x),  //
                     ceil_div(rows, threadsPerBlock.y));

  matrix_transpose_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, rows, cols);
  cudaDeviceSynchronize();
}
