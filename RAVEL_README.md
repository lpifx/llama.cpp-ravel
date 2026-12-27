# llama.cpp-ravel — Research Prototype: Native `LLM_ARCH_RAVEL` + 4-in-1 Low-KV + C++17 `librmr` (Subsystems I & II) + Phase 2 Sentinel Bridge

> **Status: Research Prototype (Phase 1–2 Verified).** Not a drop-in production replacement yet; see `paper/RAVEL_Preprint_v1.pdf` Section 4 for explicit engineering limits and trade-offs.

Companion inference runtime for the **RAVEL-Blackboard + RMR-0.4** preprint (`paper/README.md`, `paper/CITATION.cff`).
Training & Studio repository: https://github.com/lpifx/unsloth-ravel

## Key Additions Over Upstream `llama.cpp`

1. **Native Architecture `LLM_ARCH_RAVEL` (`general.architecture = "ravel"`)**
   - Implemented in `src/models/ravel.cpp`, `src/llama-arch.{h,cpp}`, `src/llama-model.cpp`, `src/llama-graph.{h,cpp}`.
   - Supports both looped shared-weight reversible blocks (`ravel.loop_steps > 1`, `TENSOR_DUPLICATED`, QK-Norm) and invertible affine dual-stream upcycling (`ravel.rev_gamma = 0.75`, `ravel.rev_alpha = 1.0`, fluent 1.5B open chat at 30 t/s AVX-512 CPU).
   - Native GGUF metadata keys: `ravel.loop_steps`, `ravel.blackboard_dim`, `ravel.rev_alpha`, `ravel.rev_gamma`, `ravel.use_kq_norm`, `kvm.window_size`, `kvm.sink_tokens`, `rmr.bridge_layer`, `ledger.window_size`, `folio.max_pages`.

2. **4-in-1 Low-KV Engine (`src/llama-kv-cache.{h,cpp}`)**
   - **KVM Coherence Shrinkage (`r_opt`)**, **Ledger Last-Occurrence Permanent KV Deletion** (`28.91×` at 64k), **Folio SSD-Backed Sparse Archive** (`204.8×` GPU KV reduction, `15.0 MB` resident, `≤ 80 KiB/step`), and **EMA Slot Encoding** (`β_k = exp(-ln 2 / h_k)`).

3. **Zero-Dependency C++17 `librmr` (`vendor/librmr/`) — Subsystems I & II + Phase 2 Hidden Bridge**
   - **Subsystem II**: FHRR VSA context binding (`|cos| = 0.0045`, unbind `1.0000`), Beta-Bernoulli `NEED_VERIFY`, strict `L0 > L1 > L2` authority (`rc = -2`), spectral-damped cyclic refutation (`0.750 → 0.299`), MVCC atomic snapshots, and `.rmr.wal` rollback.
   - **Subsystem I**: `rmr_subsystem1_step` (Theorem 1 constrained preconditioned update + Theorem 2 first-order orthogonal projection `chi: -1.000 → -1e-6`), and `rmr_procrustes_align` (Proposition 1 zero-dependency Jacobi SVD Orthogonal Procrustes $Q^* \in SO(d)$ with determinant sign correction, recovering `1.50 rad` drift Top-1 recall `0/8 → 8/8` at `det = 1.0000`, `ortho_err = 4.26e-12`).
   - **Phase 1 & Phase 2 in `llama-server`**: Automatic CBR context injection AND live Phase 2 zero-initialized hidden-state sentinel bridge (`rmr_bridge_gamma`: `h' = h + tanh(gamma) * W_o v_t`, strictly 0 when `gamma=0` or `NEED_VERIFY`), plus `POST /v1/rmr/feedback` (incl. `action="subsys1_step"`), `POST /v1/rmr/retrieve`, `GET /v1/rmr/stats`.

4. **Honest Uncapped Activation Steering (`src/llama-adapter.cpp` + `POST /v1/ravel/steer`)**
   - Zero hidden `tanh` cap by default (`dual_stream_uncapped`, `spherical_uncapped`, `naive_linear`, opt-in `spherical_bounded`). Note: on 1.5B models, steering vectors are checkpoint/stream-specific and still enter collapse above `~3×` natural amplitude.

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
