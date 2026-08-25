#include <cuda_runtime.h>

inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

__device__ unsigned int fnv1a_hash(int input) {
  const unsigned int FNV_PRIME = 16777619;
  const unsigned int OFFSET_BASIS = 2166136261;

  unsigned int hash = OFFSET_BASIS;

  for (int byte_pos = 0; byte_pos < 4; byte_pos++) {
    unsigned char byte = (input >> (byte_pos * 8)) & 0xFF;
    hash = (hash ^ byte) * FNV_PRIME;
  }

  return hash;
}

__global__ void fnv1a_hash_kernel(const int* input, unsigned int* output, int N, int R) {
  auto idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= N) return;

  auto val = input[idx];
  for (auto i = 0; i < R; ++i) val = fnv1a_hash(val);
  output[idx] = val;
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const int* input, unsigned int* output, int N, int R) {
  int threadsPerBlock = 256;
  int blocksPerGrid = ceil_div(N, threadsPerBlock);

  fnv1a_hash_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, N, R);
  cudaDeviceSynchronize();
}
