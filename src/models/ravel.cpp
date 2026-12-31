#include "models.h"

#include <cmath>

//
// Native LLM_ARCH_RAVEL (RAVEL-Blackboard v0.8 — Exact Python <-> C++ Parity):
// - Shared physical looped blocks: n_layer = n_phys_layers * ravel.loop_steps (zero duplicate weights!)
// - Exact Unified Reversible Coupling:
//     y1 = (1-g)*x1 + g*x2 + alpha * Attn(RMSNorm(x2))
//     y2 = (1-g)*x2 + g*y1 + alpha * SwiGLU_BB(RMSNorm(y1), bb)
//   Final stream merge (matches Python model.py, ravel_trainer.py, reversible.py, rmr_inference_bridge.py):
//     gamma < 1.0  -> 0.5 * (x1 + x2)   (reversible dual-stream)
//     gamma >= 1.0 -> x2                (standard single-stream residual)
// - Learned QK-Norm (`attn_q_norm`, `attn_k_norm`) + GQA + GPT-NeoX RoPE + Tied/Factorized Vocab
// - Full Native Causal Blackboard State (`ravel.round_emb`, `ravel.bb_update`, `ravel.bb_norm`, `blk.%d.ffn_bb`)
// - Full Native Parameter-Free Causal EMA Slot Encoding (`ravel.ema_proj` + O(1) sparse transcendental EMA)
// - Full Native RMR-0.4 Sentinel Bridge weights (`ravel.rmr_bridge`, `ravel.rmr_gamma`)
//

void llama_model_ravel::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps, false);
    if (hparams.f_norm_rms_eps <= 0.0f) {
        hparams.f_norm_rms_eps = 1e-6f;
    }
    hparams.use_kq_norm = hparams.ravel_use_kq_norm;
    if (hparams.ravel_loop_steps == 0) {
        hparams.ravel_loop_steps = 1;
    }
    type = LLM_TYPE_UNKNOWN;
    LLAMA_LOG_INFO("%s: loaded native LLM_ARCH_RAVEL (logical_layers=%u, loop_steps=%u, phys_layers=%u, rev_alpha=%.3f, rev_gamma=%.3f, kq_norm=%d, bb_dim=%u, ema_scales=%u, kvm_win=%u, ledger_win=%u)\n",
            __func__,
            hparams.n_layer_all,
            hparams.ravel_loop_steps,
            std::max<uint32_t>(1u, hparams.n_layer_all / std::max<uint32_t>(1u, hparams.ravel_loop_steps)),
            hparams.ravel_rev_alpha,
            hparams.ravel_rev_gamma,
            (int) hparams.use_kq_norm,
            hparams.ravel_blackboard_dim,
            hparams.ravel_ema_scales,
            hparams.kvm_window_size,
            hparams.ledger_window_size);
}

void llama_model_ravel::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    if (output == NULL) {
        // Tied embedding weight sharing (zero extra output head RAM!)
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    const int loop_steps  = std::max<int>(1, (int) hparams.ravel_loop_steps);
    const int n_phys      = std::max<int>(1, n_layer / loop_steps);
    const int64_t bb_dim  = (int64_t) hparams.ravel_blackboard_dim;
    const int64_t ema_n   = (int64_t) hparams.ravel_ema_scales;
    const int64_t rmr_d   = (int64_t) hparams.ravel_rmr_dim;

    // Optional native Blackboard model-level tensors
    if (bb_dim > 0) {
        ravel_round_emb = create_tensor(tn(LLM_TENSOR_RAVEL_ROUND_EMBD, "weight"), {bb_dim, (int64_t) loop_steps}, TENSOR_NOT_REQUIRED);
        ravel_bb_update = create_tensor(tn(LLM_TENSOR_RAVEL_BB_UPDATE,  "weight"), {n_embd, bb_dim},               TENSOR_NOT_REQUIRED);
        ravel_bb_norm   = create_tensor(tn(LLM_TENSOR_RAVEL_BB_NORM,    "weight"), {bb_dim},                       TENSOR_NOT_REQUIRED);
    }

    // Optional native EMA Slot Encoding projection
    if (ema_n > 0) {
        ravel_ema_proj  = create_tensor(tn(LLM_TENSOR_RAVEL_EMA_PROJ,   "weight"), {ema_n, n_embd},                TENSOR_NOT_REQUIRED);
    }

    // Optional native RMR-0.4 Sentinel Bridge weights
    if (rmr_d > 0) {
        ravel_rmr_bridge = create_tensor(tn(LLM_TENSOR_RAVEL_RMR_PROJ,  "weight"), {rmr_d, n_embd},                TENSOR_NOT_REQUIRED);
        ravel_rmr_gamma  = create_tensor(tn(LLM_TENSOR_RAVEL_RMR_GAMMA, "weight"), {1},                            TENSOR_NOT_REQUIRED);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];
        const int phys = i % n_phys;
        const int dup_flag = (i >= n_phys) ? TENSOR_DUPLICATED : 0;

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", phys), {n_embd}, dup_flag);

        create_tensor_qkv(layer, phys, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, dup_flag);
        layer.wo        = create_tensor(tn(LLM_TENSOR_ATTN_OUT,  "weight", phys), {n_embd_head_k * n_head, n_embd}, dup_flag);

        // Optional learned QK-Norm weights (matches model.py GatedBlackboardAttention.q_norm/k_norm)
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", phys), {n_embd_head_k}, dup_flag | TENSOR_NOT_REQUIRED);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", phys), {n_embd_head_k}, dup_flag | TENSOR_NOT_REQUIRED);

        layer.ffn_norm  = create_tensor(tn(LLM_TENSOR_FFN_NORM,  "weight", phys), {n_embd}, dup_flag);
        layer.ffn_gate  = create_tensor(tn(LLM_TENSOR_FFN_GATE,  "weight", phys), {n_embd, n_ff}, dup_flag);
        layer.ffn_up    = create_tensor(tn(LLM_TENSOR_FFN_UP,    "weight", phys), {n_embd, n_ff}, dup_flag);
        layer.ffn_down  = create_tensor(tn(LLM_TENSOR_FFN_DOWN,  "weight", phys), {n_ff, n_embd}, dup_flag);

        // Optional Blackboard FiLM gate projection inside SwiGLU FFN
        if (bb_dim > 0) {
            layer.ffn_bb = create_tensor(tn(LLM_TENSOR_RAVEL_FFN_BB, "weight", phys), {bb_dim, n_ff}, dup_flag | TENSOR_NOT_REQUIRED);
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_ravel::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_ravel::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    ggml_tensor * inp0 = build_inp_embd(model.tok_embd);

    // Optional native EMA Slot Encoding: h = h + ema_proj(ema_feats)
    if (model.ravel_ema_proj != nullptr && hparams.ravel_ema_scales > 0) {
        ggml_tensor * inp_ema = build_inp_ravel_ema();
        ggml_tensor * ema_emb = ggml_mul_mat(ctx0, model.ravel_ema_proj, inp_ema);
        inp0 = ggml_add(ctx0, inp0, ema_emb);
        cb(inp0, "inp_embd_ema", -1);
    }

    ggml_tensor * inp_pos = build_inp_pos();
    llm_graph_input_attn_kv * inp_attn = build_attn_inp_kv();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const float kq_scale  = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;
    const float rev_alpha = hparams.ravel_rev_alpha > 0.0f ? hparams.ravel_rev_alpha : 1.0f / sqrtf(float(std::max<int>(1, n_layer)));
    const float rev_gamma = hparams.ravel_rev_gamma;
    const bool  is_reversible = (rev_gamma < 1.0f);

    const int loop_steps  = std::max<int>(1, (int) hparams.ravel_loop_steps);
    const int n_phys      = std::max<int>(1, n_layer / loop_steps);
    const bool has_bb     = (model.ravel_round_emb != nullptr && model.ravel_bb_norm != nullptr && hparams.ravel_blackboard_dim > 0);
    const int64_t bb_dim  = (int64_t) hparams.ravel_blackboard_dim;

    // Reversible dual-stream state (x1, x2) initialized from token (+ EMA) embeddings
    ggml_tensor * x1 = inp0;
    ggml_tensor * x2 = inp0;
    ggml_tensor * bb = nullptr;

    for (int il = 0; il < n_layer; ++il) {
        // Causal per-token Blackboard state update at the start of each loop round r
        if (has_bb && (il % n_phys == 0)) {
            const int r = il / n_phys;
            ggml_tensor * r_emb = ggml_view_1d(ctx0, model.ravel_round_emb, bb_dim, (size_t) r * model.ravel_round_emb->nb[1]);
            if (r == 0) {
                // Round 0: bb = bb_norm(0 + round_emb[0]) -> shape [bb_dim, 1]
                bb = build_norm(r_emb, model.ravel_bb_norm, NULL, LLM_NORM_RMS, il);
            } else {
                // Round r > 0: strictly causal per-token relay from previous round state
                ggml_tensor * h_round = is_reversible
                    ? ggml_scale(ctx0, ggml_add(ctx0, x1, x2), 0.5f)
                    : x2;
                if (model.ravel_bb_update != nullptr) {
                    ggml_tensor * bb_upd = ggml_mul_mat(ctx0, model.ravel_bb_update, h_round); // [bb_dim, n_tokens]
                    // Put larger tensor [bb_dim, n_tokens] first so GGML broadcasts [bb_dim, 1] cleanly
                    bb = build_norm(ggml_add(ctx0, bb_upd, bb), model.ravel_bb_norm, NULL, LLM_NORM_RMS, il);
                }
                bb = build_norm(ggml_add(ctx0, bb, r_emb), model.ravel_bb_norm, NULL, LLM_NORM_RMS, il);
            }
            cb(bb, "ravel_bb", il);
        }

        res->t_layer_inp[il] = x2;

        // 1. Reversible Attention Branch: y1 = (1-g)*x1 + g*x2 + alpha * Attn(RMSNorm(x2))
        ggml_tensor * cur = build_norm(x2, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);
        {
            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur, n_embd_head, n_head, n_head_kv, il);
            if (hparams.use_kq_norm) {
                if (model.layers[il].attn_q_norm != nullptr) {
                    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, NULL, LLM_NORM_RMS, il);
                } else {
                    Qcur = ggml_rms_norm(ctx0, Qcur, hparams.f_norm_rms_eps);
                }
                if (model.layers[il].attn_k_norm != nullptr) {
                    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, NULL, LLM_NORM_RMS, il);
                } else {
                    Kcur = ggml_rms_norm(ctx0, Kcur, hparams.f_norm_rms_eps);
                }
            }
            Qcur = build_rope(Qcur, inp_pos, il);
            Kcur = build_rope(Kcur, inp_pos, il);
            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            cur = build_attn(inp_attn,
                    model.layers[il].wo, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
            cb(cur, "attn_out", il);
        }

        if (il == n_layer - 1 && inp_out_ids) {
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            x1  = ggml_get_rows(ctx0, x1,  inp_out_ids);
            x2  = ggml_get_rows(ctx0, x2,  inp_out_ids);
            if (bb != nullptr && bb->ne[1] == n_tokens) {
                bb = ggml_get_rows(ctx0, bb, inp_out_ids);
            }
        }

        ggml_tensor * base1 = nullptr;
        if (rev_gamma >= 1.0f) {
            base1 = x2;
        } else if (rev_gamma > 0.0f) {
            base1 = ggml_add(ctx0, ggml_scale(ctx0, x1, 1.0f - rev_gamma), ggml_scale(ctx0, x2, rev_gamma));
        } else {
            base1 = x1;
        }
        ggml_tensor * y1 = ggml_add(ctx0, base1, (rev_alpha == 1.0f) ? cur : ggml_scale(ctx0, cur, rev_alpha));
        cb(y1, "rev_y1", il);

        // 2. Reversible SwiGLU FFN Branch (with optional Blackboard FiLM gate modulation):
        //    y2 = (1-g)*x2 + g*y1 + alpha * FFN(RMSNorm(y1), bb)
        cur = build_norm(y1, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        if (bb != nullptr && model.layers[il].ffn_bb != nullptr) {
            ggml_tensor * up   = ggml_mul_mat(ctx0, model.layers[il].ffn_up,   cur);
            ggml_tensor * gate = ggml_mul_mat(ctx0, model.layers[il].ffn_gate, cur);
            ggml_tensor * bb_g = ggml_mul_mat(ctx0, model.layers[il].ffn_bb,   bb);
            gate = ggml_add(ctx0, gate, bb_g);
            cur  = ggml_mul(ctx0, ggml_silu(ctx0, gate), up);
            cur  = ggml_mul_mat(ctx0, model.layers[il].ffn_down, cur);
        } else {
            cur = build_ffn(cur,
                    model.layers[il].ffn_up,   nullptr,
                    model.layers[il].ffn_gate, nullptr,
                    model.layers[il].ffn_down, nullptr,
                    NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
        }
        cb(cur, "ffn_out", il);

        ggml_tensor * base2 = nullptr;
        if (rev_gamma >= 1.0f) {
            base2 = y1;
        } else if (rev_gamma > 0.0f) {
            base2 = ggml_add(ctx0, ggml_scale(ctx0, x2, 1.0f - rev_gamma), ggml_scale(ctx0, y1, rev_gamma));
        } else {
            base2 = x2;
        }
        ggml_tensor * y2 = ggml_add(ctx0, base2, (rev_alpha == 1.0f) ? cur : ggml_scale(ctx0, cur, rev_alpha));
        y2 = build_cvec(y2, il);
        cb(y2, "rev_y2", il);

        x1 = y1;
        x2 = y2;
    }

    // Unified final stream merge (100% consistent with Python training & inference):
    // - Reversible dual-stream (rev_gamma < 1.0, both additive 0.0 and affine 0.75): 0.5 * (x1 + x2)
    // - Standard single-stream residual degeneracy (rev_gamma >= 1.0): x2
    ggml_tensor * cur = is_reversible ? ggml_scale(ctx0, ggml_add(ctx0, x1, x2), 0.5f) : x2;
    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
