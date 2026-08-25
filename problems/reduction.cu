#include <cuda_runtime.h>

inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

__global__ void reduction_kernel(const float* input, float* output, int N) {
  extern __shared__ float sdata[];

  auto tid = threadIdx.x;
  auto idx = 2 * blockIdx.x * blockDim.x + threadIdx.x;

  // Init
  auto val = 0.f;
  if (idx < N) val += input[idx];
  if (idx + blockDim.x < N) val += input[idx + blockDim.x];
  sdata[tid] = val;
  __syncthreads();

  // Reduction
  for (auto stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (tid < stride) sdata[tid] += sdata[tid + stride];
    __syncthreads();
  }

  // Write result
  if (threadIdx.x == 0) atomicAdd(output, sdata[0]);
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
  // use half amount of blocks since we process two value in a thread
  int threadsPerBlock = 1024;  // set to 1024 for accuracy issue
  int blocksPerGrid = ceil_div(N, 2 * threadsPerBlock);
  int sharedMemBytes = threadsPerBlock * sizeof(float);

  reduction_kernel<<<blocksPerGrid, threadsPerBlock, sharedMemBytes>>>(input, output, N);
  cudaDeviceSynchronize();
}
