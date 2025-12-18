#ifndef CUDA_BATCH_IMAGE_KERNELS_CUH_
#define CUDA_BATCH_IMAGE_KERNELS_CUH_

#include <cuda_runtime.h>

// Simple clamp helper
__device__ inline unsigned char clamp_uchar(int v) {
  if (v < 0) return 0;
  if (v > 255) return 255;
  return static_cast<unsigned char>(v);
}

// 2D indexing helper
__device__ inline int idx2d(int x, int y, int width) {
  return y * width + x;
}

// 1. Gaussian blur kernel (5x5, separable not required here)
__global__ void gaussian_blur_kernel(const unsigned char* input,
                                     unsigned char* output,
                                     int width, int height) {
  // Simple 5x5 Gaussian kernel (normalized)
  __shared__ float k[5][5];
  if (threadIdx.x == 0 && threadIdx.y == 0) {
    float tmp[5][5] = {
      {1, 4,  7,  4, 1},
      {4, 16, 26, 16, 4},
      {7, 26, 41, 26, 7},
      {4, 16, 26, 16, 4},
      {1, 4,  7,  4, 1}
    };
    float sum = 273.0f;  // sum of coefficients
    for (int j = 0; j < 5; ++j) {
      for (int i = 0; i < 5; ++i) {
        k[j][i] = tmp[j][i] / sum;
      }
    }
  }
  __syncthreads();

  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;

  float acc = 0.0f;
  for (int ky = -2; ky <= 2; ++ky) {
    int yy = min(max(y + ky, 0), height - 1);
    for (int kx = -2; kx <= 2; ++kx) {
      int xx = min(max(x + kx, 0), width - 1);
      unsigned char val = input[idx2d(xx, yy, width)];
      acc += k[ky + 2][kx + 2] * static_cast<float>(val);
    }
  }
  output[idx2d(x, y, width)] = clamp_uchar(static_cast<int>(acc + 0.5f));
}

// 2. Sobel edge detection kernel
__global__ void sobel_kernel(const unsigned char* input,
                             unsigned char* output,
                             int width, int height) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;

  int gx[3][3] = {
    {-1, 0, 1},
    {-2, 0, 2},
    {-1, 0, 1}
  };
  int gy[3][3] = {
    { 1,  2,  1},
    { 0,  0,  0},
    {-1, -2, -1}
  };

  int grad_x = 0;
  int grad_y = 0;
  for (int ky = -1; ky <= 1; ++ky) {
    int yy = min(max(y + ky, 0), height - 1);
    for (int kx = -1; kx <= 1; ++kx) {
      int xx = min(max(x + kx, 0), width - 1);
      unsigned char val = input[idx2d(xx, yy, width)];
      grad_x += gx[ky + 1][kx + 1] * static_cast<int>(val);
      grad_y += gy[ky + 1][kx + 1] * static_cast<int>(val);
    }
  }

  int mag = static_cast<int>(sqrtf(static_cast<float>(grad_x * grad_x +
                                                      grad_y * grad_y)));
  output[idx2d(x, y, width)] = clamp_uchar(mag);
}

// 3. Contrast stretching kernel (linear normalization)
__global__ void contrast_stretch_kernel(const unsigned char* input,
                                        unsigned char* output,
                                        int width, int height,
                                        unsigned char in_min,
                                        unsigned char in_max) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;

  unsigned char v = input[idx2d(x, y, width)];
  if (in_max == in_min) {
    output[idx2d(x, y, width)] = v;
    return;
  }
  float norm = (static_cast<float>(v) - in_min) /
               (static_cast<float>(in_max) - in_min);
  int stretched = static_cast<int>(norm * 255.0f + 0.5f);
  output[idx2d(x, y, width)] = clamp_uchar(stretched);
}

#endif  // CUDA_BATCH_IMAGE_KERNELS_CUH_
