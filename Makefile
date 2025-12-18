# Simple Makefile for CUDA batch image project

NVCC        ?= nvcc
CUDA_ARCH   ?= -arch=sm_70
SRC_DIR     = src
BIN_DIR     = bin

TARGET      = $(BIN_DIR)/cuda_batch_image
SRC         = $(SRC_DIR)/main.cu

CXXFLAGS    = -O2 -std=c++17
LDFLAGS     =

all: build

build: $(TARGET)

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(TARGET): $(SRC) | $(BIN_DIR)
	$(NVCC) $(CUDA_ARCH) $(CXXFLAGS) -o $@ $^ $(LDFLAGS)

run: build
	$(TARGET) --input_dir data/input --output_dir data/output --device 0

clean:
	rm -rf $(BIN_DIR)

.PHONY: all build run clean
