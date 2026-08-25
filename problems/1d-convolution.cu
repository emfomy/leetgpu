#include <cuda_runtime.h>

inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

__global__ void convolution_1d_kernel(const float* input, const float* kernel, float* output, int input_size, int kernel_size) {
  auto N = input_size - kernel_size + 1;
  auto idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= N) return;

  auto val = 0.f;
  for (auto i = 0; i < kernel_size; ++i) val += input[idx + i] * kernel[i];
  output[idx] = val;
}

// input, kernel, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, const float* kernel, float* output, int input_size, int kernel_size) {
  int output_size = input_size - kernel_size + 1;
  int threadsPerBlock = 256;
  int blocksPerGrid = ceil_div(output_size, threadsPerBlock);

  convolution_1d_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, kernel, output, input_size, kernel_size);
  cudaDeviceSynchronize();
}
