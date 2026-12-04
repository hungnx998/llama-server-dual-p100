# 🐎 llama-server on dual Nvidia Tesla P100 (Docker)

Run the **Qwen 3.8 27B (Q4 GGUF)** model with [`llama-server`](https://github.com/ggml-org/llama.cpp)
in **Docker**, sharded across **two Tesla P100 (16 GB each)** via tensor-split.
You get an **OpenAI-compatible** API on `http://localhost:8080/v1`.

```
┌────────────────────────── Docker (nvidia/cuda base) ─────────────────────────┐
│                                                                              │
│   llama-server  --n-gpu-layers 999  --tensor-split 1,1                        │
│        │                       │                                             │
│        ▼                       ▼                                              │
│   ┌──────────────┐      ┌──────────────┐                                     │
│   │ P100 #0 16GB │      │ P100 #1 16GB │   ← weights split 50/50             │
│   └──────────────┘      └──────────────┘                                     │
└──────────────────────────────────┬───────────────────────────────────────────┘
                                   │
                        OpenAI API :8080/v1
```

## Why this works on 2× P100

- **27B @ Q4 ≈ 16 GB of weights.** A single 16 GB P100 *cannot* hold the model
  + KV cache, so we **tensor-split** the layers across both GPUs (`--tensor-split 1,1`
  = even split). Each card carries ~half the weights → ~8 GB weights + room for
  context on 16 GB.
- **P100 (Pascal) caveats** handled here:
  - Pascal has **no FlashAttention-2 / FP16 tensor cores** — keep the default
    inference path (don't force `--flash-attn` on unsupported builds).
  - Pascal runs best at **lower context**. Start at `--ctx-size 16384`; drop to
    `8192` if you run OOM with multiple parallel slots.
  - **VRAM is the constraint**: 2 × 16 GB is shared, so tune `--n-parallel`
    (concurrent slots) and `--ctx-size` together.

## Files

| File | Purpose |
|------|---------|
| `Dockerfile` | Multi-stage: builds `llama.cpp` with CUDA, ships `llama-server` |
| `docker-compose.yml` | Exposes both P100s, mounts `./models`, sets tensor-split + context |
| `start.sh` | Prereq check → build → up → health-wait |
| `download-model.sh` | Fetches the Q4 GGUF from Hugging Face into `./models/` |
| `quick_test.py` | Health + model-list + chat smoke test |

## Quick start

```bash
git clone https://github.com/hungnx998/llama-server-dual-p100 && cd llama-server-dual-p100

# 1. prerequisites (once)
sudo apt install -y nvidia-container-toolkit
sudo systemctl restart docker

# 2. get the model (≈16 GB)
bash download-model.sh

# 3. build + launch + health check
bash start.sh

# 4. smoke test
python3 quick_test.py
```

Then call it like OpenAI:

```bash
curl http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello from two P100s"}]}'
```

## Key flags (and when to tune them)

| Flag | Default here | Meaning / when to change |
|------|-------------|--------------------------|
| `--tensor-split` | `1,1` | Weight split across the 2 P100s. `1,1` = even. Use `2,1` only if card 0 is faster (it isn't here). |
| `--n-gpu-layers` | `999` | Offload **all** layers to GPU. Keep maxed — CPU offload is slow on P100 hosts. |
| `--ctx-size` | `16384` | KV cache size. Lower it if you OOM with parallel slots. |
| `--n-parallel` | `4` | Concurrent slots. Each slot reserves KV. **Drop to 2** if `ctx` is high. |
| `--port` | `8080` | API port. |

## VRAM budget (rule of thumb)

```
per card ≈ (16GB weights / 2)  +  (KV cache per slot × n_parallel / 2)  +  overhead
         ≈ 8 GB                +  ~ (0.5–1.5 GB / slot)                 +  ~0.5 GB
```
So `n-parallel=4` at `ctx=16384` is the edge — if you see OOM, cut `n-parallel` to 2.

## Troubleshooting

- **`no compatible NVIDIA device found`** → install `nvidia-container-toolkit`,
  `sudo systemctl restart docker`, and confirm `nvidia-smi` sees both cards.
- **OOM at load** → reduce `--ctx-size` or `--n-parallel`; the Q4 27B needs both cards.
- **Slow tokens/s** → expected on Pascal; don't set unrealistic throughput targets.
  Reduce `n-parallel` to increase per-request speed.
- **Build fails on Pascal** → ensure the CUDA base matches your driver
  (`nvidia-smi` shows the max supported CUDA version).

## License

MIT
