#include <cuda_runtime.h>
#include <dirent.h>
#include <sys/stat.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "kernels.cuh"

// Simple error check macro (Google-style-ish)
#define CUDA_CHECK(call)                                                   \
  do {                                                                     \
    cudaError_t err = (call);                                              \
    if (err != cudaSuccess) {                                              \
      std::cerr << "CUDA error: " << cudaGetErrorString(err)              \
                << " at " << __FILE__ << ":" << __LINE__ << std::endl;    \
      std::exit(EXIT_FAILURE);                                             \
    }                                                                      \
  } while (0)

struct Image {
  int width;
  int height;
  std::vector<unsigned char> pixels;  // grayscale
};

bool ReadPgm(const std::string &path, Image *img) {
  FILE *f = std::fopen(path.c_str(), "rb");
  if (!f) {
    std::perror(("Failed to open " + path).c_str());
    return false;
  }

  char magic[3] = {0};
  if (!std::fgets(magic, sizeof(magic), f)) {
    std::fclose(f);
    return false;
  }
  if (std::string(magic).rfind("P5", 0) != 0 &&
      std::string(magic).rfind("P2", 0) != 0) {
    std::cerr << "Unsupported PGM format in " << path << std::endl;
    std::fclose(f);
    return false;
  }

  // Skip comments
  int c = std::fgetc(f);
  while (c == '#') {
    while (c != '\n' && c != EOF) {
      c = std::fgetc(f);
    }
    c = std::fgetc(f);
  }
  std::ungetc(c, f);

  int w = 0;
  int h = 0;
  int maxval = 0;
  if (std::fscanf(f, "%d %d %d", &w, &h, &maxval) != 3) {
    std::cerr << "Invalid PGM header in " << path << std::endl;
    std::fclose(f);
    return false;
  }
  std::fgetc(f);  // consume one whitespace after header

  img->width = w;
  img->height = h;
  img->pixels.resize(static_cast<size_t>(w * h));

  if (magic[1] == '5') {
    // Binary
    const size_t read = std::fread(img->pixels.data(), 1, w * h, f);
    if (read != static_cast<size_t>(w * h)) {
      std::cerr << "Short read for " << path << std::endl;
      std::fclose(f);
      return false;
    }
  } else {
    // ASCII (slow, but acceptable for assignment)
    for (int i = 0; i < w * h; ++i) {
      int val = 0;
      if (std::fscanf(f, "%d", &val) != 1) {
        std::cerr << "Short ASCII read for " << path << std::endl;
        std::fclose(f);
        return false;
      }
      img->pixels[static_cast<size_t>(i)] = static_cast<unsigned char>(val);
    }
  }

  std::fclose(f);
  return true;
}

bool WritePgm(const std::string &path, const Image &img) {
  FILE *f = std::fopen(path.c_str(), "wb");
  if (!f) {
    std::perror(("Failed to open " + path).c_str());
    return false;
  }
  std::fprintf(f, "P5\n%d %d\n255\n", img.width, img.height);
  std::fwrite(img.pixels.data(), 1, img.width * img.height, f);
  std::fclose(f);
  return true;
}

std::vector<std::string> ListPgmFiles(const std::string &dir) {
  std::vector<std::string> files;
  DIR *d = opendir(dir.c_str());
  if (!d) {
    std::perror(("Failed to open directory " + dir).c_str());
    return files;
  }
  struct dirent *entry;
  while ((entry = readdir(d)) != nullptr) {
    std::string name(entry->d_name);
    if (name == "." || name == "..") continue;
    if (name.size() >= 4 &&
        (name.substr(name.size() - 4) == ".pgm" ||
         name.substr(name.size() - 4) == ".PGM")) {
      files.push_back(dir + "/" + name);
    }
  }
  closedir(d);
  std::sort(files.begin(), files.end());
  return files;
}

struct Options {
  std::string input_dir = "data/input";
  std::string output_dir = "data/output";
  int device_id = 0;
};

Options ParseArgs(int argc, char **argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    std::string arg(argv[i]);
    if (arg == "--input_dir" && i + 1 < argc) {
      opt.input_dir = argv[++i];
    } else if (arg == "--output_dir" && i + 1 < argc) {
      opt.output_dir = argv[++i];
    } else if (arg == "--device" && i + 1 < argc) {
      opt.device_id = std::stoi(argv[++i]);
    } else if (arg == "--help" || arg == "-h") {
      std::cout
          << "Usage: " << argv[0]
          << " [--input_dir DIR] [--output_dir DIR] [--device ID]\n";
      std::exit(0);
    }
  }
  return opt;
}

void EnsureDir(const std::string &path) {
  struct stat st {};
  if (stat(path.c_str(), &st) != 0) {
#ifdef _WIN32
    _mkdir(path.c_str());
#else
    mkdir(path.c_str(), 0755);
#endif
  }
}

int main(int argc, char **argv) {
  Options options = ParseArgs(argc, argv);

  CUDA_CHECK(cudaSetDevice(options.device_id));

  EnsureDir(options.output_dir);

  std::vector<std::string> files = ListPgmFiles(options.input_dir);
  if (files.empty()) {
    std::cerr << "No .pgm files found in " << options.input_dir << std::endl;
    return 1;
  }

  std::cout << "Found " << files.size()
            << " PGM images. Processing on GPU device " << options.device_id
            << "...\n";

  // Timing overall batch (very coarse)
  cudaEvent_t start_batch, stop_batch;
  CUDA_CHECK(cudaEventCreate(&start_batch));
  CUDA_CHECK(cudaEventCreate(&stop_batch));
  CUDA_CHECK(cudaEventRecord(start_batch));

  for (const std::string &path : files) {
    Image img;
    if (!ReadPgm(path, &img)) {
      continue;
    }

    const int width = img.width;
    const int height = img.height;
    const size_t num_pixels = static_cast<size_t>(width * height);

    unsigned char *d_in = nullptr;
    unsigned char *d_tmp = nullptr;
    unsigned char *d_out = nullptr;

    CUDA_CHECK(cudaMalloc(&d_in, num_pixels));
    CUDA_CHECK(cudaMalloc(&d_tmp, num_pixels));
    CUDA_CHECK(cudaMalloc(&d_out, num_pixels));

    CUDA_CHECK(cudaMemcpy(d_in, img.pixels.data(), num_pixels,
                          cudaMemcpyHostToDevice));

    dim3 block_dim(16, 16);
    dim3 grid_dim((width + block_dim.x - 1) / block_dim.x,
                  (height + block_dim.y - 1) / block_dim.y);

    // Gaussian blur -> d_tmp
    gaussian_blur_kernel<<<grid_dim, block_dim>>>(d_in, d_tmp, width, height);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Sobel edges on blurred image -> d_out
    sobel_kernel<<<grid_dim, block_dim>>>(d_tmp, d_out, width, height);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Contrast stretch on edges (simple min/max from host for this demo)
    CUDA_CHECK(cudaMemcpy(img.pixels.data(), d_out, num_pixels,
                          cudaMemcpyDeviceToHost));
    unsigned char vmin = 255;
    unsigned char vmax = 0;
    for (size_t i = 0; i < num_pixels; ++i) {
      unsigned char v = img.pixels[i];
      if (v < vmin) vmin = v;
      if (v > vmax) vmax = v;
    }

    CUDA_CHECK(cudaMemcpy(d_in, img.pixels.data(), num_pixels,
                          cudaMemcpyHostToDevice));
    contrast_stretch_kernel<<<grid_dim, block_dim>>>(d_in, d_out, width,
                                                     height, vmin, vmax);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Copy back final result
    CUDA_CHECK(cudaMemcpy(img.pixels.data(), d_out, num_pixels,
                          cudaMemcpyDeviceToHost));

    // Save output: input_name -> output_name
    const std::string filename =
        path.substr(path.find_last_of("/\\") + 1);  // basename
    const std::string out_path = options.output_dir + "/proc_" + filename;
    if (!WritePgm(out_path, img)) {
      std::cerr << "Failed to write " << out_path << std::endl;
    } else {
      std::cout << "Processed " << filename << " -> "
                << out_path << std::endl;
    }

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_tmp));
    CUDA_CHECK(cudaFree(d_out));
  }

  CUDA_CHECK(cudaEventRecord(stop_batch));
  CUDA_CHECK(cudaEventSynchronize(stop_batch));
  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, start_batch, stop_batch));
  std::cout << "Total GPU batch time: " << ms << " ms\n";

  CUDA_CHECK(cudaEventDestroy(start_batch));
  CUDA_CHECK(cudaEventDestroy(stop_batch));
  CUDA_CHECK(cudaDeviceReset());
  return 0;
}
