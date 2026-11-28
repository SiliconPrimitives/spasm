LLAMA_DIR       ?= /home/noname/code/llama.cpp
LLAMA_BUILD_DIR ?= ../target/llama-cpu-build
SPASM_ROOT      ?= ..
SPASM_LIB_DIR   ?= $(abspath $(SPASM_ROOT)/target/release)
SPASM_CLI       ?= $(SPASM_LIB_DIR)/spasm

CC      ?= gcc
CFLAGS  := -O2 -std=c11 -fPIC -Wall -Wextra -Werror \
           -DGGML_BACKEND_DL -DGGML_BACKEND_SHARED -DGGML_BACKEND_BUILD \
           -I$(SPASM_ROOT)/include \
           -I$(LLAMA_DIR)/ggml/include \
           -I$(LLAMA_DIR)/ggml/src \
           -Ibuild

LDFLAGS := -shared \
           -L$(SPASM_LIB_DIR) -Wl,-rpath,$(SPASM_LIB_DIR) -lspasm \
           -L$(abspath $(LLAMA_BUILD_DIR)/bin) -Wl,-rpath,$(abspath $(LLAMA_BUILD_DIR)/bin) -lggml-base -lm

KERNELS := $(wildcard kernels/*.spasm)
TARGET  := build/libggml-spasm.so

.PHONY: all clean check-kernels

all: $(TARGET)

build/kernels_embed.h: $(KERNELS) embed_kernels.py
	@mkdir -p build
	python3 embed_kernels.py kernels $@

$(TARGET): ggml-spasm.c build/kernels_embed.h
	@mkdir -p build
	$(CC) $(CFLAGS) ggml-spasm.c $(LDFLAGS) -o $@

check-kernels:
	@for k in $(KERNELS); do \
		echo "=== $$k ==="; \
		$(SPASM_CLI) check "$$k" >/dev/null || exit 1; \
	done
	@echo "All kernels assembled cleanly."

clean:
	rm -rf build
