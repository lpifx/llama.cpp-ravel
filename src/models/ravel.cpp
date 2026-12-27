#include "models.h"

#include <cmath>

//
// Native LLM_ARCH_RAVEL (RAVEL-Blackboard v0.7):
// - Shared physical looped blocks: n_layer = n_phys_layers * ravel.loop_steps (zero duplicate weights!)
// - True Mathematical Reversible Coupling: y1 = x1 + alpha * Attn(Norm(x2)), y2 = x2 + alpha * SwiGLU(Norm(y1))
// - QK-Norm + GQA + RoPE + Tied Vocab Embedding + KVM r_opt / Ledger / Folio / RMR-0.4 metadata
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
    LLAMA_LOG_INFO("%s: loaded native LLM_ARCH_RAVEL (logical_layers=%u, loop_steps=%u, phys_layers=%u, rev_alpha=%.3f, rev_gamma=%.3f, kq_norm=%d, kvm_win=%u, ledger_win=%u)\n",
            __func__,
            hparams.n_layer_all,
            hparams.ravel_loop_steps,
            std::max<uint32_t>(1u, hparams.n_layer_all / std::max<uint32_t>(1u, hparams.ravel_loop_steps)),
            hparams.ravel_rev_alpha,
            hparams.ravel_rev_gamma,
            (int) hparams.use_kq_norm,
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

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];
        const int phys = i % n_phys;
        const int dup_flag = (i >= n_phys) ? TENSOR_DUPLICATED : 0;

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", phys), {n_embd}, dup_flag);

        create_tensor_qkv(layer, phys, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, dup_flag);
        layer.wo        = create_tensor(tn(LLM_TENSOR_ATTN_OUT,  "weight", phys), {n_embd_head_k * n_head, n_embd}, dup_flag);

        layer.ffn_norm  = create_tensor(tn(LLM_TENSOR_FFN_NORM,  "weight", phys), {n_embd}, dup_flag);
        layer.ffn_gate  = create_tensor(tn(LLM_TENSOR_FFN_GATE,  "weight", phys), {n_embd, n_ff}, dup_flag);
        layer.ffn_up    = create_tensor(tn(LLM_TENSOR_FFN_UP,    "weight", phys), {n_embd, n_ff}, dup_flag);
        layer.ffn_down  = create_tensor(tn(LLM_TENSOR_FFN_DOWN,  "weight", phys), {n_ff, n_embd}, dup_flag);
    }
}

std::unique_ptr<llm_graph_context> llama_model_ravel::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_ravel::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    ggml_tensor * inp0 = build_inp_embd(model.tok_embd);
    ggml_tensor * inp_pos = build_inp_pos();
    llm_graph_input_attn_kv * inp_attn = build_attn_inp_kv();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;
    const float rev_alpha = hparams.ravel_rev_alpha > 0.0f ? hparams.ravel_rev_alpha : 1.0f / sqrtf(float(std::max<int>(1, n_layer)));
    const float rev_gamma = hparams.ravel_rev_gamma;

    // Reversible dual-stream state (x1, x2) initialized from token embeddings
    ggml_tensor * x1 = inp0;
    ggml_tensor * x2 = inp0;

    for (int il = 0; il < n_layer; ++il) {
        res->t_layer_inp[il] = x2;

        // 1. Reversible Attention Branch: y1 = (1-g)*x1 + g*x2 + alpha * Attn(RMSNorm(x2))
        ggml_tensor * cur = build_norm(x2, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);
        {
            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur, n_embd_head, n_head, n_head_kv, il);
            if (hparams.use_kq_norm) {
                Qcur = ggml_rms_norm(ctx0, Qcur, hparams.f_norm_rms_eps);
                Kcur = ggml_rms_norm(ctx0, Kcur, hparams.f_norm_rms_eps);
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
        }

        ggml_tensor * base1 = (rev_gamma > 0.0f)
            ? ggml_add(ctx0, ggml_scale(ctx0, x1, 1.0f - rev_gamma), ggml_scale(ctx0, x2, rev_gamma))
            : x1;
        ggml_tensor * y1 = ggml_add(ctx0, base1, (rev_alpha == 1.0f) ? cur : ggml_scale(ctx0, cur, rev_alpha));
        cb(y1, "rev_y1", il);

        // 2. Reversible SwiGLU FFN Branch: y2 = (1-g)*x2 + g*y1 + alpha * FFN(RMSNorm(y1))
        cur = build_norm(y1, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        cur = build_ffn(cur,
                model.layers[il].ffn_up,   nullptr,
                model.layers[il].ffn_gate, nullptr,
                model.layers[il].ffn_down, nullptr,
                NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);

        ggml_tensor * base2 = (rev_gamma > 0.0f)
            ? ggml_add(ctx0, ggml_scale(ctx0, x2, 1.0f - rev_gamma), ggml_scale(ctx0, y1, rev_gamma))
            : x2;
        ggml_tensor * y2 = ggml_add(ctx0, base2, (rev_alpha == 1.0f) ? cur : ggml_scale(ctx0, cur, rev_alpha));
        y2 = build_cvec(y2, il);
        cb(y2, "rev_y2", il);

        x1 = y1;
        x2 = y2;
    }

    // Merge reversible streams: x2 (for affine dual-stream) or 0.5*(x1+x2) (for pure additive) -> RMSNorm -> lm_head
    ggml_tensor * cur = (rev_gamma > 0.0f) ? x2 : ggml_scale(ctx0, ggml_add(ctx0, x1, x2), 0.5f);
    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
