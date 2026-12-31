// Minimal ABI-safe C++ logit dumper for Python <-> llama.cpp RAVEL-Blackboard numerical parity verification.
// Usage: ravel_parity_check <model.gguf> <tok0,tok1,...> <out_logits.f32> [--incremental]
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <model.gguf> <tok0,tok1,...> <out_logits.f32> [--incremental]\n", argv[0]);
        return 2;
    }
    const std::string model_path = argv[1];
    const std::string tok_csv    = argv[2];
    const std::string out_path   = argv[3];
    const bool incremental       = (argc >= 5 && std::strcmp(argv[4], "--incremental") == 0);

    std::vector<llama_token> tokens;
    {
        std::stringstream ss(tok_csv);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) {
                tokens.push_back((llama_token) std::stoi(item));
            }
        }
    }
    if (tokens.empty()) {
        std::fprintf(stderr, "Empty token list\n");
        return 2;
    }

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0; // Deterministic CPU FP32 reference check
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "Failed to load model: %s\n", model_path.c_str());
        llama_backend_free();
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx   = std::max<uint32_t>(512, (uint32_t) tokens.size() + 16);
    cparams.n_batch = std::max<uint32_t>(64,  (uint32_t) tokens.size());
    cparams.n_threads = 4;
    cparams.n_threads_batch = 4;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "Failed to create context\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    std::vector<float> all_logits((size_t) tokens.size() * (size_t) n_vocab, 0.0f);

    if (!incremental) {
        llama_batch batch = llama_batch_init((int32_t) tokens.size(), 0, 1);
        batch.n_tokens = (int32_t) tokens.size();
        for (size_t i = 0; i < tokens.size(); ++i) {
            batch.token[i]     = tokens[i];
            batch.pos[i]       = (llama_pos) i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = 1; // Request logits for EVERY token position!
        }
        int rc = llama_decode(ctx, batch);
        llama_batch_free(batch);
        if (rc != 0) {
            std::fprintf(stderr, "llama_decode (prefill) failed with rc=%d\n", rc);
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
        for (size_t i = 0; i < tokens.size(); ++i) {
            const float * row = llama_get_logits_ith(ctx, (int32_t) i);
            if (!row) {
                std::fprintf(stderr, "Null logits at pos %zu\n", i);
                return 1;
            }
            std::memcpy(all_logits.data() + i * (size_t) n_vocab, row, (size_t) n_vocab * sizeof(float));
        }
    } else {
        llama_batch batch = llama_batch_init(1, 0, 1);
        for (size_t i = 0; i < tokens.size(); ++i) {
            batch.n_tokens     = 1;
            batch.token[0]     = tokens[i];
            batch.pos[0]       = (llama_pos) i;
            batch.n_seq_id[0]  = 1;
            batch.seq_id[0][0] = 0;
            batch.logits[0]    = 1;
            int rc = llama_decode(ctx, batch);
            if (rc != 0) {
                std::fprintf(stderr, "llama_decode (step %zu) failed with rc=%d\n", i, rc);
                llama_batch_free(batch);
                llama_free(ctx);
                llama_model_free(model);
                llama_backend_free();
                return 1;
            }
            const float * row = llama_get_logits_ith(ctx, 0);
            std::memcpy(all_logits.data() + i * (size_t) n_vocab, row, (size_t) n_vocab * sizeof(float));
        }
        llama_batch_free(batch);
    }

    std::ofstream ofs(out_path, std::ios::binary);
    ofs.write(reinterpret_cast<const char *>(all_logits.data()), (std::streamsize) (all_logits.size() * sizeof(float)));
    ofs.close();

    std::printf("OK n_tokens=%zu n_vocab=%d mode=%s\n", tokens.size(), n_vocab, incremental ? "incremental" : "prefill");
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
