# Multi-stage: build llama.cpp (CUDA) then run the server.
# Uses an existing CUDA base so we don't recompile the whole CUDA toolkit.

FROM nvidia/cuda:12.4.1-cudnn8-runtime-ubuntu22.04 AS build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake git ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

# Build llama.cpp with CUDA
RUN git clone --depth 1 https://github.com/ggml-org/llama.cpp /build/llama.cpp \
    && cmake -B /build/llama.cpp/build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /build/llama.cpp/build --config Release -j"$(nproc)"

# ---- runtime ----
FROM nvidia/cuda:12.4.1-cudnn8-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /build/llama.cpp/build/llama-server /usr/local/bin/llama-server

# Defaults: dual-GPU tensor split, 27B Q4 context.
# Override via CLI / environment in docker-compose.
ENV MODEL_PATH=/models/model.gguf \
    NUM_PARALLEL=4 \
    CONTEXT_SIZE=16384 \
    TENSOR_SPLIT=1,1 \
    PORT=8080

EXPOSE 8080

ENTRYPOINT ["llama-server"]
CMD ["--model", "/models/model.gguf", \
     "--n-gpu-layers", "999", \
     "--tensor-split", "1,1", \
     "--ctx-size", "16384", \
     "--n-parallel", "4", \
     "--port", "8080", \
     "--host", "0.0.0.0"]
