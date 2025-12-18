# CUDA-Accelerated Batch Image Enhancement

## Overview

This project implements a GPU-accelerated image processing pipeline using CUDA.
The program loads a batch of grayscale images, processes them on an NVIDIA GPU,
and writes enhanced versions to disk.

Each image passes through the following stages on the GPU:

1. **Gaussian Blur (5×5)** – denoising / smoothing
2. **Sobel Edge Detection** – highlighting edges
3. **Contrast Stretching** – normalizing intensities to [0, 255]

The goal is to demonstrate CUDA at scale over many small inputs by processing
**hundreds of images** in a single execution.

## Features

- Custom CUDA kernels for blur, edge detection, and contrast stretching
- Batch processing of all `.pgm` files in an input directory
- Command-line interface for configuration
- Simple timing of total GPU batch execution
- Clean separation of kernels (`kernels.cuh`) and host code (`main.cu`)

## Dependencies

- CUDA Toolkit (nvcc in PATH)
- C++17 compiler
- (Optional) Any tool to convert your images to PGM (Portable GrayMap)

## Repository Layout

```text
src/
  main.cu        # host code + CLI + GPU orchestration
  kernels.cuh    # CUDA kernels (Gaussian, Sobel, contrast stretch)
data/
  input/         # put .pgm grayscale images here
  output/        # processed images written here
results/
  sample_log.txt
  before_after_examples/
Makefile
README.md
