#include <cuda_runtime.h>

inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

__global__ void invert_kernel(unsigned char* image, int width, int height) {
  auto N = width * height;
  auto idx = blockIdx.x * blockDim.x + threadIdx.x;  // N
  if (idx >= N) return;

  image[4 * idx + 0] = 255 - image[4 * idx + 0];
  image[4 * idx + 1] = 255 - image[4 * idx + 1];
  image[4 * idx + 2] = 255 - image[4 * idx + 2];
}

// image_input, image_output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(unsigned char* image, int width, int height) {
  int threadsPerBlock = 256;
  int blocksPerGrid = ceil_div(width * height, threadsPerBlock);

  invert_kernel<<<blocksPerGrid, threadsPerBlock>>>(image, width, height);
  cudaDeviceSynchronize();
}
