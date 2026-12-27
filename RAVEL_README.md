# llama.cpp-ravel — Native `LLM_ARCH_RAVEL` + 4-in-1 Low-KV + RMR-0.4 C++17 + Uncapped Dual-Stream Feature Steering

Companion inference runtime for the **RAVEL-Blackboard + RMR-0.4** preprint (`paper/README.md`, `paper/CITATION.cff`).
Training & Studio repository: https://github.com/lpifx/unsloth-ravel

## Key Additions Over Upstream `llama.cpp`

1. **Native Architecture `LLM_ARCH_RAVEL` (`general.architecture = "ravel"`)**
   - Implemented in `src/models/ravel.cpp`, `src/llama-arch.{h,cpp}`, `src/llama-model.cpp`, `src/llama-graph.{h,cpp}`.
   - Looped shared-weight dual-stream reversible blocks (`TENSOR_DUPLICATED`):
     - `y1 = x1 + α · Attn(RMSNorm(x2))` with QK-Norm, GQA, RoPE
     - `y2 = x2 + α · SwiGLU(RMSNorm(y1))`
   - Native GGUF metadata keys: `ravel.loop_steps`, `ravel.blackboard_dim`, `kvm.window_size`, `kvm.sink_tokens`, `rmr.bridge_layer`, `ledger.window_size`, `folio.max_pages`.

2. **4-in-1 Low-KV Engine (`src/llama-kv-cache.{h,cpp}`)**
   - **KVM Coherence Shrinkage (`r_opt`)**
   - **Ledger Last-Occurrence Permanent KV Deletion** (up to **28.91×** KV reduction at 64k real code tokens)
   - **Folio SSD-Backed Sparse KV Archive** via POSIX `pread`/`pwrite` (**204.8×** GPU KV reduction, 15.0 MB resident, `≤ 80 KiB/step`)
   - **EMA Slot Encoding** (`β_k = exp(-ln 2 / h_k)`, 0 trainable params)

3. **Zero-Dependency C++17 `librmr` (`vendor/librmr/`) Integrated Into `llama-server`**
   - FHRR VSA context binding (`|cos| = 0.0045` cross-context, `1.0000` unbind), strict authority hierarchy (`L0 > L1 > L2`), spectral-damped cyclic refutation, and `.rmr.wal` rollback.
   - HTTP endpoints: `POST /v1/rmr/feedback`, `POST /v1/rmr/retrieve`, `GET /v1/rmr/stats`, plus automatic CBR injection in `/v1/chat/completions`.

4. **Honest Uncapped Activation Steering (`src/llama-adapter.cpp` + `POST /v1/ravel/steer`)**
   - Supports zero-hardcoding experimental modes (NO hidden `tanh` cap by default):
     - `dual_stream_uncapped`: preserves companion stream `h1` bit-exact and applies exact hypersphere rotation to `h2` (**2×** higher uncapped collapse threshold and **132×–252×** lower extreme-α PPL than naive linear)
     - `spherical_uncapped`: 1-stream exact hypersphere norm preservation (`||h'|| == ||h||`)
     - `naive_linear`: standard additive clamping `h' = h + α v`
     - `spherical_bounded`: opt-in `tanh` safety envelope

## Standalone Build

```bash
cmake -B build -DGGML_NATIVE=ON
cmake --build build --target llama-server llama-cli llama-quantize -j$(nproc)
```

## Quick Example: Live Dual-Stream Steering

```bash
./build/bin/llama-server -m model.gguf --host 127.0.0.1 --port 8081 -c 4096 --jinja

curl -X POST http://127.0.0.1:8081/v1/ravel/steer \
  -H "Content-Type: application/json" \
  -d '{"vector":[...],"strength":0.75,"mode":"dual_stream_uncapped","layer_start":15,"layer_end":15}'
```
