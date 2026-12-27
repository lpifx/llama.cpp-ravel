#include "rmr.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static float cos_sim(const std::vector<float> & a, const std::vector<float> & b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    return static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb) + 1e-8));
}

int main() {
    const int dim = 128;
    std::mt19937 rng(42);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    // 1. Test FHRR VSA phase binding orthogonality & reversible unbinding
    std::vector<float> e1(dim), c1(dim), c2(dim), b1(dim), b2(dim), unb(dim), p_e1(dim);
    for (int i = 0; i < dim; ++i) { e1[i] = norm(rng); c1[i] = norm(rng); c2[i] = norm(rng); }
    rmr_vsa_to_phasor(e1.data(), p_e1.data(), dim);
    rmr_vsa_bind(e1.data(), c1.data(), b1.data(), dim);
    rmr_vsa_bind(e1.data(), c2.data(), b2.data(), dim);
    rmr_vsa_unbind(b1.data(), c1.data(), unb.data(), dim);

    float cross_sim = std::fabs(cos_sim(b1, b2));
    float unbind_sim = cos_sim(unb, p_e1);
    std::printf("[Test 1] VSA cross-context |cos|=%.4f, unbind cos=%.4f\n", cross_sim, unbind_sim);
    assert(cross_sim < 0.25f);
    assert(unbind_sim > 0.999f);

    // 2. Open RMR store with persistence + WAL
    const char * base = "/tmp/test_librmr_store";
    std::remove("/tmp/test_librmr_store.rmr");
    std::remove("/tmp/test_librmr_store.rmr.wal");

    rmr_config cfg = rmr_default_config();
    cfg.dim = dim;
    cfg.max_slots = 64;
    rmr_ctx * ctx = rmr_open(base, cfg);
    assert(ctx != nullptr);

    // 3. Test CBR L0 storage + retrieval + Beta-Bernoulli gate
    std::vector<float> q_sem(dim), q_ctx(dim), v_fix(dim);
    rmr_encode_text_vec("CUDA out of memory during FlashAttention backward pass", q_sem.data(), dim);
    rmr_encode_text_vec("repo:unsloth/ravel_4gb", q_ctx.data(), dim);
    for (int i = 0; i < dim; ++i) v_fix[i] = norm(rng);

    rmr_event ev_cbr {};
    ev_cbr.type = RMR_EVENT_CBR_STORE;
    ev_cbr.authority = RMR_AUTH_L0_VERIFIER;
    ev_cbr.q_sem = q_sem.data();
    ev_cbr.q_ctx = q_ctx.data();
    ev_cbr.v_val = v_fix.data();
    ev_cbr.utility_delta = 0.9f;
    ev_cbr.has_cbr = true;
    std::snprintf(ev_cbr.cbr.source_file, sizeof(ev_cbr.cbr.source_file), "unsloth/ravel/engine.py");
    std::snprintf(ev_cbr.cbr.error_signature, sizeof(ev_cbr.cbr.error_signature), "CUDA out of memory in backward");
    std::snprintf(ev_cbr.cbr.root_cause, sizeof(ev_cbr.cbr.root_cause), "Chunked CE disabled");
    std::snprintf(ev_cbr.cbr.verified_diff, sizeof(ev_cbr.cbr.verified_diff), "enable chunked_cross_entropy=True");
    int32_t s0 = rmr_commit_event(ctx, &ev_cbr);
    assert(s0 >= 0);

    // Reinforce L0 slot so uncertainty drops well below tau_unk
    rmr_commit_event(ctx, &ev_cbr);
    rmr_commit_event(ctx, &ev_cbr);

    rmr_query_result res = rmr_retrieve(ctx, q_sem.data(), q_ctx.data(), 4);
    std::printf("[Test 2] L0 CBR retrieve hits=%d max_sim=%.3f C=%.3f sigma=%.3f need_verify=%d\n",
                res.n_hits, res.max_sim, res.hits[0].confidence_c, res.weighted_sigma, res.need_verify);
    assert(res.n_hits >= 1 && res.hits[0].slot_id == s0);
    assert(res.cbr_context != nullptr);
    assert(!res.need_verify);
    rmr_free_result(&res);

    // 4. Test L2 authority cannot refute L0 slot (Section 8.3)
    rmr_event bad_l2 {};
    bad_l2.type = RMR_EVENT_CORRECTION;
    bad_l2.authority = RMR_AUTH_L2_MODEL;
    bad_l2.slot_id = s0;
    bad_l2.edge_weight = 0.9f;
    int32_t rc_l2 = rmr_commit_event(ctx, &bad_l2);
    std::printf("[Test 3] L2 refute L0 rejected rc=%d\n", rc_l2);
    assert(rc_l2 == -2);

    // 5. Test 2-hop retrieval + cyclic graph spectral-damped cascade (Theorem 3)
    std::vector<float> q_sem2(dim), q_sem3(dim);
    rmr_encode_text_vec("Chunked cross entropy gradient scaling bug", q_sem2.data(), dim);
    rmr_encode_text_vec("RMSNorm fp16 overflow with chunked loss", q_sem3.data(), dim);

    rmr_event ev2 = ev_cbr;
    ev2.q_sem = q_sem2.data();
    ev2.authority = RMR_AUTH_L1_USER;
    int32_t s1 = rmr_commit_event(ctx, &ev2);

    rmr_event ev3 = ev_cbr;
    ev3.q_sem = q_sem3.data();
    ev3.authority = RMR_AUTH_L1_USER;
    int32_t s2 = rmr_commit_event(ctx, &ev3);
    assert(s1 >= 0 && s2 >= 0 && s1 != s0 && s2 != s1);

    // Create a cycle: s0 -> s1 -> s2 -> s1
    rmr_event link {};
    link.type = RMR_EVENT_LINK_EDGE;
    link.authority = RMR_AUTH_L0_VERIFIER;
    link.edge_rel = RMR_REL_SUPPORTS;
    link.edge_weight = 0.9f;
    link.slot_id = s0; link.dst_slot_id = s1; assert(rmr_commit_event(ctx, &link) >= 0);
    link.slot_id = s1; link.dst_slot_id = s2; assert(rmr_commit_event(ctx, &link) >= 0);
    link.slot_id = s2; link.dst_slot_id = s1; assert(rmr_commit_event(ctx, &link) >= 0);

    rmr_stats st_before = rmr_get_stats(ctx);
    uint64_t epoch_before_cascade = st_before.epoch;
    rmr_query_result before_s1 = rmr_retrieve(ctx, q_sem2.data(), q_ctx.data(), 2);
    float c1_before = before_s1.hits[0].confidence_c;
    rmr_free_result(&before_s1);

    // Trigger L0 correction on s0 -> bounded damped cascade through cycle s0->s1<->s2
    rmr_event corr {};
    corr.type = RMR_EVENT_CORRECTION;
    corr.authority = RMR_AUTH_L0_VERIFIER;
    corr.slot_id = s0;
    corr.edge_weight = 0.8f;
    assert(rmr_commit_event(ctx, &corr) == s0);

    rmr_query_result after_s1 = rmr_retrieve(ctx, q_sem2.data(), q_ctx.data(), 2);
    float c1_after = after_s1.hits[0].confidence_c;
    rmr_free_result(&after_s1);
    std::printf("[Test 4] Cyclic cascade on s1: C %.3f -> %.3f (kappa=%.3f, dmax=%.3f)\n",
                c1_before, c1_after, rmr_get_stats(ctx).effective_kappa, rmr_get_stats(ctx).max_row_sum_dmax);
    assert(c1_after < c1_before);
    assert(c1_after >= 0.05f);

    // 6. Test WAL rollback to epoch_before_cascade
    assert(rmr_rollback_to_epoch(ctx, epoch_before_cascade) == 0);
    rmr_query_result rolled_s1 = rmr_retrieve(ctx, q_sem2.data(), q_ctx.data(), 2);
    float c1_rolled = rolled_s1.hits[0].confidence_c;
    rmr_free_result(&rolled_s1);
    std::printf("[Test 5] WAL rollback restored s1 C=%.3f (expected %.3f)\n", c1_rolled, c1_before);
    assert(std::fabs(c1_rolled - c1_before) < 1e-3f);

    // 7. Test Subsystem I auditable Theorem 1 + Theorem 2 step
    std::vector<float> g_cur(dim, 0.0f), g_ret(dim, 0.0f);
    g_cur[0] = -1.0f; g_cur[1] = 1.0f;
    g_ret[0] = 1.0f;  g_ret[1] = 0.0f; // chi_before = -1.0 < 0 along dim 0
    rmr_subsys1_report rep1 = rmr_subsystem1_step(ctx, s1, g_cur.data(), g_ret.data(), 0.9f, 2.0f, 0.5f, RMR_AUTH_L1_USER);
    std::printf("[Test 6] Subsystem I (Thm 1+2): rc=%d, p_i=%.3f, chi %.3f -> %.6f, 2nd_order_bound=%.6f\n",
                rep1.rc, rep1.plasticity_p_i, rep1.chi_before, rep1.chi_after, rep1.second_order_bound);
    assert(rep1.rc == s1);
    assert(rep1.chi_before < -0.9f);
    assert(std::fabs(rep1.chi_after) < 1e-4f);
    assert(rep1.second_order_bound >= 0.0f);
    // L2 model cannot overwrite L0 verified slot s0 via Subsystem I
    rmr_subsys1_report rep_blocked = rmr_subsystem1_step(ctx, s0, g_cur.data(), g_ret.data(), 1.0f, 1.0f, 0.0f, RMR_AUTH_L2_MODEL);
    assert(rep_blocked.rc == -2);

    rmr_close(ctx);

    // 8. Test Proposition 1: Zero-Reencoding Anchor Procrustes Alignment in SO(d) under 1.50 rad Rotation Drift!
    const char * proc_base = "/tmp/test_rmr_procrustes_db";
    std::remove("/tmp/test_rmr_procrustes_db.rmr");
    std::remove("/tmp/test_rmr_procrustes_db.rmr.wal");
    rmr_config pcfg = rmr_default_config();
    pcfg.dim = 32;
    pcfg.max_slots = 64;
    rmr_ctx * pctx = rmr_open(proc_base, pcfg);
    assert(pctx != nullptr);

    const int32_t pd = 32;
    const int32_t n_mem = 8;
    const int32_t n_anc = 48;
    std::vector<float> p_ctx_vec(pd, 0.0f);
    rmr_encode_text_vec("repo:ravel_procrustes", p_ctx_vec.data(), pd);

    // Deterministic synthetic 2x2 block rotation of 1.50 rad in SO(32)
    const float theta = 1.50f;
    const float ct = std::cos(theta), st = std::sin(theta);
    auto rotate_150 = [&](const std::vector<float> & in) {
        std::vector<float> out(pd, 0.0f);
        for (int32_t k = 0; k < pd; k += 2) {
            out[k]     =  ct * in[k] + st * in[k + 1];
            out[k + 1] = -st * in[k] + ct * in[k + 1];
        }
        return out;
    };

    std::vector<std::vector<float>> orig_keys(n_mem, std::vector<float>(pd));
    std::vector<int32_t> slot_ids(n_mem);
    for (int32_t m = 0; m < n_mem; ++m) {
        std::string label = "fact_key_unique_entity_" + std::to_string(m * 97 + 13);
        rmr_encode_text_vec(label.c_str(), orig_keys[m].data(), pd);
        rmr_event oe {};
        oe.type = RMR_EVENT_OBSERVE;
        oe.authority = RMR_AUTH_L0_VERIFIER;
        oe.q_sem = orig_keys[m].data();
        oe.q_ctx = p_ctx_vec.data();
        oe.v_val = orig_keys[m].data();
        slot_ids[m] = rmr_commit_event(pctx, &oe);
        assert(slot_ids[m] >= 0);
    }

    // Before Procrustes: query with 1.50 rad drifted keys
    int hits_before = 0;
    for (int32_t m = 0; m < n_mem; ++m) {
        auto drifted = rotate_150(orig_keys[m]);
        rmr_query_result qr = rmr_retrieve(pctx, drifted.data(), p_ctx_vec.data(), 1);
        if (qr.n_hits > 0 && qr.hits[0].slot_id == slot_ids[m] && qr.hits[0].similarity > 0.7f) {
            ++hits_before;
        }
        rmr_free_result(&qr);
    }

    // Build 48 anchor pairs (A_0, A_t = A_0 * R)
    std::vector<float> A0(n_anc * pd), At(n_anc * pd);
    for (int32_t a = 0; a < n_anc; ++a) {
        std::vector<float> v(pd);
        std::string al = "anchor_point_basis_" + std::to_string(a * 31 + 7);
        rmr_encode_text_vec(al.c_str(), v.data(), pd);
        auto vr = rotate_150(v);
        std::memcpy(A0.data() + a * pd, v.data(), pd * sizeof(float));
        std::memcpy(At.data() + a * pd, vr.data(), pd * sizeof(float));
    }

    rmr_procrustes_report pr = rmr_procrustes_align(pctx, A0.data(), At.data(), n_anc, 0.25f);
    assert(pr.rc == 0);
    assert(std::fabs(pr.det_q - 1.0f) < 1e-3f);
    assert(pr.ortho_err < 1e-3f);
    assert(pr.eps_proc < 1e-3f);
    assert(!pr.needs_rebuild);

    // After Procrustes (ZERO re-encoding of stored keys!): recall recovers to 100%!
    int hits_after = 0;
    for (int32_t m = 0; m < n_mem; ++m) {
        auto drifted = rotate_150(orig_keys[m]);
        rmr_query_result qr = rmr_retrieve(pctx, drifted.data(), p_ctx_vec.data(), 1);
        if (qr.n_hits > 0 && qr.hits[0].slot_id == slot_ids[m] && qr.hits[0].similarity > 0.99f) {
            ++hits_after;
        }
        rmr_free_result(&qr);
    }
    std::printf("[Test 7] Procrustes SO(32) 1.50 rad drift: Top-1 recall %d/%d -> %d/%d (det=%.4f, ortho_err=%.2e, eps_proc=%.2e)\n",
                hits_before, n_mem, hits_after, n_mem, pr.det_q, pr.ortho_err, pr.eps_proc);
    assert(hits_before < n_mem);
    assert(hits_after == n_mem);

    rmr_close(pctx);
    std::printf("ALL librmr TESTS (SUBSYSTEM I + SUBSYSTEM II + PROCRUSTES SO(d)) PASSED!\n");
    return 0;
}
