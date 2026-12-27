#include "rmr.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr float kEps = 1e-6f;
constexpr uint32_t kSnapMagic = 0x524D5236u; // "RMR6"
constexpr uint32_t kWalMagic  = 0x57414C36u; // "WAL6"

inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline float sigmoidf(float x) {
    if (x >= 0.0f) {
        float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    } else {
        float z = std::exp(x);
        return z / (1.0f + z);
    }
}

inline float dot_vec(const float * a, const float * b, int32_t d) {
    double s = 0.0;
    for (int32_t i = 0; i < d; ++i) {
        s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return static_cast<float>(s);
}

inline float norm_vec(const float * a, int32_t d) {
    return std::sqrt(std::max(0.0f, dot_vec(a, a, d)));
}

inline float cosine_sim(const float * a, const float * b, int32_t d) {
    float na = norm_vec(a, d);
    float nb = norm_vec(b, d);
    if (na < kEps || nb < kEps) return 0.0f;
    return clampf(dot_vec(a, b, d) / (na * nb), -1.0f, 1.0f);
}

inline void normalize_vec(float * a, int32_t d) {
    float n = norm_vec(a, d);
    if (n > kEps) {
        float inv = 1.0f / n;
        for (int32_t i = 0; i < d; ++i) a[i] *= inv;
    }
}

struct RmrSlot {
    bool active = false;
    int32_t id = -1;
    std::vector<float> k_bind;
    std::vector<float> k_ctx;
    std::vector<float> v_val;
    float alpha = 1.0f;       // Beta positive evidence
    float beta  = 1.0f;       // Beta negative evidence
    float freq  = 1.0f;       // F_i
    uint64_t last_epoch = 0;  // tau_i
    float utility = 0.25f;    // U_i
    float correction_pressure = 0.0f; // R_i^correction
    uint64_t cooldown_until = 0;
    uint64_t ver = 1;
    rmr_authority_level authority = RMR_AUTH_L2_MODEL;
    bool has_cbr = false;
    rmr_cbr_payload cbr {};

    float confidence() const {
        return alpha / std::max(kEps, alpha + beta);
    }

    float uncertainty() const {
        float ab = alpha + beta;
        float num = alpha * beta;
        float den = ab * ab * (ab + 1.0f);
        return std::sqrt(std::max(0.0f, num / std::max(kEps, den)));
    }

    float protection() const {
        // P_i = sigma(a U_i + b C_i - c R_i^correction)
        float logit = 2.0f * utility + 2.5f * confidence() - 2.0f * correction_pressure - 1.2f;
        return sigmoidf(logit);
    }
};

struct RmrEdge {
    int32_t src = -1;
    int32_t dst = -1;
    rmr_edge_rel rel = RMR_REL_CO_OCCURS;
    float weight = 0.0f;
    float co_count = 1.0f;
};

struct StagingEntry {
    std::vector<float> k_bind;
    std::vector<float> k_ctx;
    std::vector<float> v_val;
    int32_t hits = 1;
    uint64_t last_epoch = 0;
    bool has_cbr = false;
    rmr_cbr_payload cbr {};
};

struct RmrSnapshot {
    uint64_t epoch = 0;
    int32_t dim = 128;
    std::vector<RmrSlot> slots;
    std::vector<RmrEdge> edges;
    std::vector<float> row_sums; // Out-degree clean row sums for O(1) d_max tracking
    float d_max = 0.0f;
    float total_events = 1.0f;
    std::vector<StagingEntry> staging;
    bool has_procrustes = false;
    std::vector<float> procrustes_q; // Row-major [dim * dim] Q* in SO(d) (Proposition 1)
};

struct SnapHeader {
    uint32_t magic;
    uint32_t version;
    uint64_t epoch;
    int32_t  dim;
    int32_t  max_slots;
    int32_t  active_slots;
    int32_t  num_edges;
};

struct WalRecordHeader {
    uint32_t magic;
    uint64_t epoch;
    int32_t  type;
    int32_t  authority;
    int32_t  dim;
    int32_t  slot_id;
    int32_t  dst_slot_id;
    int32_t  edge_rel;
    float    edge_weight;
    float    utility_delta;
    uint8_t  has_sem;
    uint8_t  has_ctx;
    uint8_t  has_val;
    uint8_t  has_ret;
    uint8_t  has_cbr;
    uint8_t  pad[3];
};

} // namespace

struct rmr_ctx {
    rmr_config cfg;
    std::string base_path;
    std::string snap_path;
    std::string wal_path;

    std::mutex write_mtx;
    std::shared_ptr<const RmrSnapshot> current_snap;

    // mmap backing for persistent .rmr file
    int snap_fd = -1;
    void * snap_mmap = nullptr;
    size_t snap_mmap_size = 0;

    std::atomic<uint64_t> wal_entries {0};
    std::atomic<uint64_t> total_queries {0};
    std::atomic<uint64_t> need_verify_count {0};
};

static void recompute_clean_row_sums(RmrSnapshot & snap, const rmr_config & cfg) {
    const int32_t n = static_cast<int32_t>(snap.slots.size());
    snap.row_sums.assign(n, 0.0f);
    snap.d_max = 0.0f;
    const float total_ev = std::max(1.0f, snap.total_events);

    for (const auto & e : snap.edges) {
        if (e.src < 0 || e.src >= n || e.dst < 0 || e.dst >= n) continue;
        if (!snap.slots[e.src].active || !snap.slots[e.dst].active) continue;
        if (e.rel == RMR_REL_CONTRADICTS || e.rel == RMR_REL_SUPERSEDES) continue;

        // PMI Lift(u -> v) = P(v|u) / P(v) = (co_count / F_u) / (F_v / N_total)
        float fu = std::max(1.0f, snap.slots[e.src].freq);
        float fv = std::max(1.0f, snap.slots[e.dst].freq);
        float lift = (e.co_count / fu) / std::max(kEps, fv / total_ev);
        bool explicit_support = (e.rel == RMR_REL_SUPPORTS);
        if (explicit_support || lift > cfg.tau_lift) {
            snap.row_sums[e.src] += std::fabs(e.weight);
            if (snap.row_sums[e.src] > snap.d_max) {
                snap.d_max = snap.row_sums[e.src];
            }
        }
    }
}

static float compute_effective_kappa(const RmrSnapshot & snap, const rmr_config & cfg) {
    float bound = cfg.rho_target / (snap.d_max + kEps);
    return std::min(cfg.kappa0, bound);
}

static void sync_mmap_snapshot(rmr_ctx * ctx, const RmrSnapshot & snap) {
    if (ctx->snap_path.empty()) return;

    // Serialize lightweight binary snapshot and keep mmap-backed file updated
    std::vector<uint8_t> buf;
    SnapHeader hdr {};
    hdr.magic = kSnapMagic;
    hdr.version = 6;
    hdr.epoch = snap.epoch;
    hdr.dim = snap.dim;
    hdr.max_slots = static_cast<int32_t>(snap.slots.size());
    int32_t active_cnt = 0;
    for (const auto & s : snap.slots) if (s.active) ++active_cnt;
    hdr.active_slots = active_cnt;
    hdr.num_edges = static_cast<int32_t>(snap.edges.size());

    auto append_bytes = [&](const void * data, size_t sz) {
        const uint8_t * p = static_cast<const uint8_t *>(data);
        buf.insert(buf.end(), p, p + sz);
    };

    append_bytes(&hdr, sizeof(hdr));
    for (const auto & s : snap.slots) {
        if (!s.active) continue;
        append_bytes(&s.id, sizeof(s.id));
        append_bytes(&s.alpha, sizeof(s.alpha));
        append_bytes(&s.beta, sizeof(s.beta));
        append_bytes(&s.freq, sizeof(s.freq));
        append_bytes(&s.last_epoch, sizeof(s.last_epoch));
        append_bytes(&s.utility, sizeof(s.utility));
        append_bytes(&s.correction_pressure, sizeof(s.correction_pressure));
        append_bytes(&s.cooldown_until, sizeof(s.cooldown_until));
        append_bytes(&s.ver, sizeof(s.ver));
        int32_t auth = static_cast<int32_t>(s.authority);
        append_bytes(&auth, sizeof(auth));
        uint8_t hc = s.has_cbr ? 1 : 0;
        append_bytes(&hc, sizeof(hc));
        append_bytes(s.k_bind.data(), sizeof(float) * snap.dim);
        append_bytes(s.k_ctx.data(), sizeof(float) * snap.dim);
        append_bytes(s.v_val.data(), sizeof(float) * snap.dim);
        if (s.has_cbr) {
            append_bytes(&s.cbr, sizeof(rmr_cbr_payload));
        }
    }
    for (const auto & e : snap.edges) {
        append_bytes(&e, sizeof(RmrEdge));
    }

    if (ctx->snap_mmap && ctx->snap_mmap != MAP_FAILED) {
        munmap(ctx->snap_mmap, ctx->snap_mmap_size);
        ctx->snap_mmap = nullptr;
        ctx->snap_mmap_size = 0;
    }
    if (ctx->snap_fd < 0) {
        ctx->snap_fd = open(ctx->snap_path.c_str(), O_RDWR | O_CREAT, 0644);
    }
    if (ctx->snap_fd >= 0) {
        if (ftruncate(ctx->snap_fd, static_cast<off_t>(buf.size())) == 0 && !buf.empty()) {
            void * mapped = mmap(nullptr, buf.size(), PROT_READ | PROT_WRITE, MAP_SHARED, ctx->snap_fd, 0);
            if (mapped != MAP_FAILED) {
                std::memcpy(mapped, buf.data(), buf.size());
                msync(mapped, buf.size(), MS_ASYNC);
                ctx->snap_mmap = mapped;
                ctx->snap_mmap_size = buf.size();
            }
        }
    }
}

static bool load_mmap_snapshot(rmr_ctx * ctx, RmrSnapshot & snap) {
    if (ctx->snap_path.empty()) return false;
    int fd = open(ctx->snap_path.c_str(), O_RDWR);
    if (fd < 0) return false;
    struct stat st {};
    if (fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(SnapHeader))) {
        close(fd);
        return false;
    }
    void * mapped = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mapped == MAP_FAILED) {
        close(fd);
        return false;
    }

    const uint8_t * ptr = static_cast<const uint8_t *>(mapped);
    const uint8_t * end = ptr + st.st_size;

    SnapHeader hdr {};
    std::memcpy(&hdr, ptr, sizeof(hdr));
    ptr += sizeof(hdr);
    if (hdr.magic != kSnapMagic || hdr.dim != ctx->cfg.dim || hdr.max_slots != ctx->cfg.max_slots) {
        munmap(mapped, static_cast<size_t>(st.st_size));
        close(fd);
        return false;
    }

    snap.epoch = hdr.epoch;
    snap.dim = hdr.dim;
    snap.slots.assign(hdr.max_slots, RmrSlot {});
    for (int32_t i = 0; i < hdr.max_slots; ++i) {
        snap.slots[i].id = i;
        snap.slots[i].k_bind.assign(hdr.dim, 0.0f);
        snap.slots[i].k_ctx.assign(hdr.dim, 0.0f);
        snap.slots[i].v_val.assign(hdr.dim, 0.0f);
    }

    auto read_bytes = [&](void * dst, size_t sz) -> bool {
        if (ptr + sz > end) return false;
        std::memcpy(dst, ptr, sz);
        ptr += sz;
        return true;
    };

    for (int32_t i = 0; i < hdr.active_slots; ++i) {
        int32_t id = -1;
        if (!read_bytes(&id, sizeof(id)) || id < 0 || id >= hdr.max_slots) {
            munmap(mapped, static_cast<size_t>(st.st_size));
            close(fd);
            return false;
        }
        RmrSlot & s = snap.slots[id];
        s.active = true;
        s.id = id;
        int32_t auth = 2;
        uint8_t hc = 0;
        if (!read_bytes(&s.alpha, sizeof(s.alpha)) ||
            !read_bytes(&s.beta, sizeof(s.beta)) ||
            !read_bytes(&s.freq, sizeof(s.freq)) ||
            !read_bytes(&s.last_epoch, sizeof(s.last_epoch)) ||
            !read_bytes(&s.utility, sizeof(s.utility)) ||
            !read_bytes(&s.correction_pressure, sizeof(s.correction_pressure)) ||
            !read_bytes(&s.cooldown_until, sizeof(s.cooldown_until)) ||
            !read_bytes(&s.ver, sizeof(s.ver)) ||
            !read_bytes(&auth, sizeof(auth)) ||
            !read_bytes(&hc, sizeof(hc)) ||
            !read_bytes(s.k_bind.data(), sizeof(float) * hdr.dim) ||
            !read_bytes(s.k_ctx.data(), sizeof(float) * hdr.dim) ||
            !read_bytes(s.v_val.data(), sizeof(float) * hdr.dim)) {
            munmap(mapped, static_cast<size_t>(st.st_size));
            close(fd);
            return false;
        }
        s.authority = static_cast<rmr_authority_level>(auth);
        s.has_cbr = (hc != 0);
        if (s.has_cbr && !read_bytes(&s.cbr, sizeof(rmr_cbr_payload))) {
            munmap(mapped, static_cast<size_t>(st.st_size));
            close(fd);
            return false;
        }
        snap.total_events += s.freq;
    }

    snap.edges.clear();
    for (int32_t i = 0; i < hdr.num_edges; ++i) {
        RmrEdge e {};
        if (!read_bytes(&e, sizeof(e))) break;
        snap.edges.push_back(e);
    }

    recompute_clean_row_sums(snap, ctx->cfg);
    ctx->snap_fd = fd;
    ctx->snap_mmap = mapped;
    ctx->snap_mmap_size = static_cast<size_t>(st.st_size);
    return true;
}

static void append_wal_record(rmr_ctx * ctx, uint64_t epoch, const rmr_event * ev) {
    if (ctx->wal_path.empty()) return;
    std::ofstream ofs(ctx->wal_path, std::ios::binary | std::ios::app);
    if (!ofs.is_open()) return;

    WalRecordHeader wh {};
    wh.magic = kWalMagic;
    wh.epoch = epoch;
    wh.type = static_cast<int32_t>(ev->type);
    wh.authority = static_cast<int32_t>(ev->authority);
    wh.dim = ctx->cfg.dim;
    wh.slot_id = ev->slot_id;
    wh.dst_slot_id = ev->dst_slot_id;
    wh.edge_rel = static_cast<int32_t>(ev->edge_rel);
    wh.edge_weight = ev->edge_weight;
    wh.utility_delta = ev->utility_delta;
    wh.has_sem = ev->q_sem ? 1 : 0;
    wh.has_ctx = ev->q_ctx ? 1 : 0;
    wh.has_val = ev->v_val ? 1 : 0;
    wh.has_ret = ev->v_ret_grad ? 1 : 0;
    wh.has_cbr = ev->has_cbr ? 1 : 0;

    ofs.write(reinterpret_cast<const char *>(&wh), sizeof(wh));
    const size_t vbytes = sizeof(float) * static_cast<size_t>(ctx->cfg.dim);
    if (wh.has_sem) ofs.write(reinterpret_cast<const char *>(ev->q_sem), vbytes);
    if (wh.has_ctx) ofs.write(reinterpret_cast<const char *>(ev->q_ctx), vbytes);
    if (wh.has_val) ofs.write(reinterpret_cast<const char *>(ev->v_val), vbytes);
    if (wh.has_ret) ofs.write(reinterpret_cast<const char *>(ev->v_ret_grad), vbytes);
    if (wh.has_cbr) ofs.write(reinterpret_cast<const char *>(&ev->cbr), sizeof(rmr_cbr_payload));
    ofs.flush();
    ctx->wal_entries.fetch_add(1, std::memory_order_relaxed);
}

static int32_t allocate_or_evict_slot(RmrSnapshot & snap) {
    for (int32_t i = 0; i < static_cast<int32_t>(snap.slots.size()); ++i) {
        if (!snap.slots[i].active) return i;
    }
    // Evict lowest utility * confidence non-L0 slot (RMR-Utility eviction)
    int32_t victim = -1;
    float best_score = 1e9f;
    for (int32_t i = 0; i < static_cast<int32_t>(snap.slots.size()); ++i) {
        const auto & s = snap.slots[i];
        float auth_bonus = (s.authority == RMR_AUTH_L0_VERIFIER) ? 10.0f :
                           (s.authority == RMR_AUTH_L1_USER ? 2.0f : 0.0f);
        float score = auth_bonus + s.utility * 3.0f + s.confidence();
        if (score < best_score) {
            best_score = score;
            victim = i;
        }
    }
    return victim;
}

static int32_t apply_event_to_snapshot(RmrSnapshot & next, const rmr_config & cfg, const rmr_event * ev) {
    const int32_t d = next.dim;
    next.epoch += 1;
    next.total_events += 1.0f;

    if (ev->type == RMR_EVENT_LINK_EDGE) {
        int32_t u = ev->slot_id;
        int32_t v = ev->dst_slot_id;
        if (u < 0 || u >= static_cast<int32_t>(next.slots.size()) ||
            v < 0 || v >= static_cast<int32_t>(next.slots.size()) ||
            !next.slots[u].active || !next.slots[v].active || u == v) {
            return -1;
        }
        for (auto & e : next.edges) {
            if (e.src == u && e.dst == v && e.rel == ev->edge_rel) {
                e.weight = clampf(ev->edge_weight > 0.0f ? ev->edge_weight : (e.weight + 0.1f), 0.0f, 1.0f);
                e.co_count += 1.0f;
                recompute_clean_row_sums(next, cfg);
                return u;
            }
        }
        RmrEdge e {};
        e.src = u;
        e.dst = v;
        e.rel = ev->edge_rel;
        e.weight = clampf(ev->edge_weight > 0.0f ? ev->edge_weight : 0.6f, 0.0f, 1.0f);
        e.co_count = 1.0f;
        next.edges.push_back(e);
        recompute_clean_row_sums(next, cfg);
        return u;
    }

    if (ev->type == RMR_EVENT_CORRECTION) {
        int32_t target = ev->slot_id;
        if (target < 0 || target >= static_cast<int32_t>(next.slots.size()) || !next.slots[target].active) {
            return -1;
        }
        auto & s = next.slots[target];
        // Authority rule (Section 8.3): L2 cannot overwrite/refute L0 verified slots!
        if (ev->authority == RMR_AUTH_L2_MODEL && s.authority == RMR_AUTH_L0_VERIFIER) {
            return -2;
        }

        float sev = clampf(ev->edge_weight > 0.0f ? ev->edge_weight : 0.5f, 0.05f, 1.0f);
        // Apply negative evidence to target slot
        float auth_mult = (ev->authority == RMR_AUTH_L0_VERIFIER) ? 6.0f :
                          (ev->authority == RMR_AUTH_L1_USER ? 3.0f : 1.0f);
        s.beta += sev * auth_mult;
        s.correction_pressure = clampf(s.correction_pressure + sev, 0.0f, 3.0f);
        s.cooldown_until = next.epoch + static_cast<uint64_t>(cfg.cooldown_epochs);
        s.ver += 1;

        // Theorem 3: Bounded spectral-radius damped cascade on PMI-Lift-filtered clean matrix A_clean
        recompute_clean_row_sums(next, cfg);
        const int32_t n = static_cast<int32_t>(next.slots.size());
        const float kappa = compute_effective_kappa(next, cfg);
        const float total_ev = std::max(1.0f, next.total_events);

        std::vector<float> delta0(n, 0.0f);
        delta0[target] = sev;
        std::vector<float> delta = delta0;
        std::vector<float> next_delta(n, 0.0f);

        // Fixed-point iteration: Delta_{t+1} = Delta_0 + kappa * Delta_t * A_clean
        // Guaranteed convergent because rho(kappa * A_clean) <= rho_target < 1 even with cycles!
        for (int iter = 0; iter < 64; ++iter) {
            next_delta = delta0;
            for (const auto & e : next.edges) {
                if (e.src < 0 || e.src >= n || e.dst < 0 || e.dst >= n) continue;
                if (!next.slots[e.src].active || !next.slots[e.dst].active) continue;
                if (e.rel == RMR_REL_CONTRADICTS || e.rel == RMR_REL_SUPERSEDES) continue;
                if (delta[e.src] < 1e-7f) continue;

                float fu = std::max(1.0f, next.slots[e.src].freq);
                float fv = std::max(1.0f, next.slots[e.dst].freq);
                float lift = (e.co_count / fu) / std::max(kEps, fv / total_ev);
                if (e.rel == RMR_REL_SUPPORTS || lift > cfg.tau_lift) {
                    next_delta[e.dst] += kappa * delta[e.src] * e.weight;
                }
            }
            float diff = 0.0f;
            for (int32_t i = 0; i < n; ++i) {
                diff += std::fabs(next_delta[i] - delta[i]);
            }
            delta.swap(next_delta);
            if (diff < 1e-6f) break;
        }

        // Apply Delta_prop = Delta_inf - Delta_0 to downstream derived slots
        for (int32_t i = 0; i < n; ++i) {
            if (i == target || !next.slots[i].active) continue;
            float prop = std::max(0.0f, delta[i] - delta0[i]);
            if (prop < 1e-4f) continue;
            auto & ds = next.slots[i];
            if (ds.cooldown_until > next.epoch && ev->authority != RMR_AUTH_L0_VERIFIER) continue;
            if (ev->authority == RMR_AUTH_L2_MODEL && ds.authority == RMR_AUTH_L0_VERIFIER) continue;

            // Equivalent Beta negative evidence increase matching C_d^+ = clip(C_d - prop)
            float old_c = ds.confidence();
            float target_c = clampf(old_c - prop, 0.05f, 0.99f);
            if (target_c < old_c) {
                float new_beta = ds.alpha * (1.0f - target_c) / std::max(kEps, target_c);
                if (new_beta > ds.beta) {
                    ds.beta = new_beta;
                    ds.cooldown_until = next.epoch + static_cast<uint64_t>(cfg.cooldown_epochs);
                    ds.ver += 1;
                }
            }
        }
        return target;
    }

    if (ev->type == RMR_EVENT_SUBSYS1_STEP) {
        int32_t target = ev->slot_id;
        if (target < 0 || target >= static_cast<int32_t>(next.slots.size()) || !next.slots[target].active || !ev->v_val) {
            return -1;
        }
        auto & s = next.slots[target];
        if (ev->authority == RMR_AUTH_L2_MODEL && s.authority == RMR_AUTH_L0_VERIFIER) {
            return -2;
        }
        std::vector<float> g_eff(ev->v_val, ev->v_val + d);
        // Theorem 2: First-order orthogonal projection when gradient conflict chi < 0
        if (ev->v_ret_grad) {
            float chi = dot_vec(g_eff.data(), ev->v_ret_grad, d);
            if (chi < 0.0f) {
                float ret_norm2 = dot_vec(ev->v_ret_grad, ev->v_ret_grad, d) + kEps;
                float coeff = chi / ret_norm2;
                for (int32_t i = 0; i < d; ++i) {
                    g_eff[i] -= coeff * ev->v_ret_grad[i];
                }
            }
        }
        // Theorem 1: Preconditioned update with protection p_i = 1 - P_i
        float p_i = 1.0f - s.protection();
        float step = clampf(cfg.subsys1_lr, 1e-4f, 0.5f) * p_i;
        for (int32_t i = 0; i < d; ++i) {
            s.v_val[i] -= step * g_eff[i];
        }
        if (ev->utility_delta != 0.0f) {
            s.utility = clampf(0.85f * s.utility + 0.15f * clampf(ev->utility_delta, -1.0f, 1.0f), 0.0f, 1.0f);
            if (ev->utility_delta > 0.0f) s.alpha += 0.5f;
            else s.beta += 0.5f;
        }
        s.last_epoch = next.epoch;
        s.ver += 1;
        return target;
    }

    // RMR_EVENT_OBSERVE or RMR_EVENT_CBR_STORE
    if (!ev->q_sem || !ev->q_ctx) return -1;
    std::vector<float> k_ctx(d, 0.0f);
    std::vector<float> k_bind(d, 0.0f);
    std::vector<float> v_val(d, 0.0f);
    rmr_vsa_to_phasor(ev->q_ctx, k_ctx.data(), d);
    rmr_vsa_bind(ev->q_sem, ev->q_ctx, k_bind.data(), d);
    if (ev->v_val) {
        std::memcpy(v_val.data(), ev->v_val, sizeof(float) * d);
    } else {
        v_val = k_bind;
    }

    // Enforce hysteresis band tau_merge - tau_fork >= 0.12
    float tau_fork = cfg.tau_fork;
    float tau_merge = std::max(cfg.tau_merge, tau_fork + 0.12f);

    // Search best existing slot by VSA bound key similarity
    int32_t best_id = -1;
    float best_sim = -2.0f;
    std::vector<std::pair<int32_t, float>> active_hits;
    for (int32_t i = 0; i < static_cast<int32_t>(next.slots.size()); ++i) {
        const auto & s = next.slots[i];
        if (!s.active) continue;
        float sim = cosine_sim(k_bind.data(), s.k_bind.data(), d);
        if (sim > best_sim) {
            best_sim = sim;
            best_id = i;
        }
        if (sim > 0.25f) {
            active_hits.emplace_back(i, sim);
        }
    }

    // Case 1: High similarity >= tau_merge -> ART frequency-weighted merge / reinforcement
    if (best_id >= 0 && best_sim >= tau_merge) {
        auto & s = next.slots[best_id];
        if (s.cooldown_until <= next.epoch || ev->authority <= s.authority) {
            // Authority guard: L2 cannot overwrite L0 CBR payload
            bool can_update_payload = !(ev->authority == RMR_AUTH_L2_MODEL && s.authority == RMR_AUTH_L0_VERIFIER);
            float w_old = s.freq / (s.freq + 1.0f);
            float w_new = 1.0f / (s.freq + 1.0f);
            if (can_update_payload) {
                for (int32_t i = 0; i < d; ++i) {
                    s.v_val[i] = w_old * s.v_val[i] + w_new * v_val[i];
                }
                if (ev->has_cbr) {
                    s.has_cbr = true;
                    s.cbr = ev->cbr;
                }
                if (ev->authority < s.authority) {
                    s.authority = ev->authority;
                }
            }
            s.freq += 1.0f;
            s.alpha += (ev->authority == RMR_AUTH_L0_VERIFIER) ? 3.0f : 1.0f;
            if (ev->utility_delta > 0.0f) {
                s.utility = clampf(0.8f * s.utility + 0.2f * ev->utility_delta, 0.0f, 1.0f);
            }
            s.last_epoch = next.epoch;
            s.ver += 1;
            return best_id;
        }
    }

    // Case 2: Novelty / Path B fork. L2 unverified entries go through Staging Buffer first!
    if (ev->authority == RMR_AUTH_L2_MODEL && cfg.staging_min_hits > 1) {
        int32_t match_stg = -1;
        for (int32_t i = 0; i < static_cast<int32_t>(next.staging.size()); ++i) {
            if (cosine_sim(k_bind.data(), next.staging[i].k_bind.data(), d) >= tau_fork) {
                match_stg = i;
                break;
            }
        }
        if (match_stg < 0) {
            StagingEntry se {};
            se.k_bind = k_bind;
            se.k_ctx = k_ctx;
            se.v_val = v_val;
            se.hits = 1;
            se.last_epoch = next.epoch;
            se.has_cbr = ev->has_cbr;
            if (ev->has_cbr) se.cbr = ev->cbr;
            if (next.staging.size() >= 128) {
                next.staging.erase(next.staging.begin());
            }
            next.staging.push_back(std::move(se));
            return 0; // Held in staging until second independent confirmation
        } else {
            next.staging[match_stg].hits += 1;
            next.staging[match_stg].last_epoch = next.epoch;
            if (next.staging[match_stg].hits < cfg.staging_min_hits) {
                return 0;
            }
            // Promote from staging!
            next.staging.erase(next.staging.begin() + match_stg);
        }
    }

    // Allocate slot (Path B fork)
    int32_t slot_id = allocate_or_evict_slot(next);
    if (slot_id < 0) return -1;
    RmrSlot & ns = next.slots[slot_id];
    ns.active = true;
    ns.id = slot_id;
    ns.k_bind = std::move(k_bind);
    ns.k_ctx = std::move(k_ctx);
    ns.v_val = std::move(v_val);
    ns.alpha = (ev->authority == RMR_AUTH_L0_VERIFIER) ? 5.0f :
               (ev->authority == RMR_AUTH_L1_USER ? 3.0f : 2.0f);
    ns.beta = 1.0f;
    ns.freq = 1.0f;
    ns.last_epoch = next.epoch;
    ns.utility = ev->utility_delta > 0.0f ? clampf(ev->utility_delta, 0.1f, 1.0f) :
                 (ev->authority == RMR_AUTH_L0_VERIFIER ? 0.85f : 0.40f);
    ns.correction_pressure = 0.0f;
    ns.cooldown_until = next.epoch + static_cast<uint64_t>(cfg.cooldown_epochs);
    ns.ver = 1;
    ns.authority = ev->authority;
    ns.has_cbr = ev->has_cbr;
    if (ev->has_cbr) ns.cbr = ev->cbr;

    // Hebbian co-occurrence edge update with recently active hits
    for (const auto & hp : active_hits) {
        int32_t other = hp.first;
        if (other == slot_id) continue;
        float co_w = clampf(hp.second, 0.0f, 1.0f);
        bool found = false;
        for (auto & e : next.edges) {
            if (e.src == other && e.dst == slot_id && e.rel == RMR_REL_CO_OCCURS) {
                e.weight = clampf(e.weight + cfg.hebb_lr * (co_w - cfg.hebb_decay * e.weight), 0.0f, 1.0f);
                e.co_count += 1.0f;
                found = true;
                break;
            }
        }
        if (!found && co_w > 0.35f) {
            RmrEdge e {};
            e.src = other;
            e.dst = slot_id;
            e.rel = RMR_REL_CO_OCCURS;
            e.weight = clampf(cfg.hebb_lr * co_w, 0.05f, 1.0f);
            e.co_count = 1.0f;
            next.edges.push_back(e);
        }
    }

    recompute_clean_row_sums(next, cfg);
    return slot_id;
}

extern "C" {

rmr_config rmr_default_config(void) {
    rmr_config cfg {};
    cfg.dim = 128;
    cfg.max_slots = 1024;
    cfg.tau_unk = 0.16f;
    cfg.tau_con = 0.35f;
    cfg.tau_min_sim = 0.18f;
    cfg.tau_fork = 0.72f;
    cfg.tau_merge = 0.86f;
    cfg.cooldown_epochs = 5;
    cfg.tau_lift = 1.2f;
    cfg.kappa0 = 0.5f;
    cfg.rho_target = 0.85f;
    cfg.staging_min_hits = 2;
    cfg.hebb_lr = 0.15f;
    cfg.hebb_decay = 0.02f;
    cfg.subsys1_lr = 0.10f;
    return cfg;
}

void rmr_vsa_to_phasor(const float * in_vec, float * out_phasor, int32_t dim) {
    if (!in_vec || !out_phasor || dim <= 0 || (dim % 2) != 0) return;
    const int32_t d_c = dim / 2;
    const float scale = 1.0f / std::sqrt(static_cast<float>(d_c));
    for (int32_t k = 0; k < d_c; ++k) {
        float re = in_vec[2 * k];
        float im = in_vec[2 * k + 1];
        float mag = std::sqrt(re * re + im * im);
        if (mag < kEps) {
            out_phasor[2 * k]     = scale;
            out_phasor[2 * k + 1] = 0.0f;
        } else {
            out_phasor[2 * k]     = (re / mag) * scale;
            out_phasor[2 * k + 1] = (im / mag) * scale;
        }
    }
}

void rmr_vsa_bind(const float * sem, const float * ctx, float * out_bind, int32_t dim) {
    if (!sem || !ctx || !out_bind || dim <= 0 || (dim % 2) != 0) return;
    const int32_t d_c = dim / 2;
    const float root_d = std::sqrt(static_cast<float>(d_c));
    std::vector<float> p_sem(dim), p_ctx(dim);
    rmr_vsa_to_phasor(sem, p_sem.data(), dim);
    rmr_vsa_to_phasor(ctx, p_ctx.data(), dim);
    // K_bind = sqrt(d_c) * (K_sem (x) K_ctx) in complex phasor space -> norm strictly 1
    for (int32_t k = 0; k < d_c; ++k) {
        float a = p_sem[2 * k], b = p_sem[2 * k + 1];
        float c = p_ctx[2 * k], d = p_ctx[2 * k + 1];
        out_bind[2 * k]     = root_d * (a * c - b * d);
        out_bind[2 * k + 1] = root_d * (a * d + b * c);
    }
}

void rmr_vsa_unbind(const float * bind, const float * ctx, float * out_sem, int32_t dim) {
    if (!bind || !ctx || !out_sem || dim <= 0 || (dim % 2) != 0) return;
    const int32_t d_c = dim / 2;
    const float root_d = std::sqrt(static_cast<float>(d_c));
    std::vector<float> p_ctx(dim);
    rmr_vsa_to_phasor(ctx, p_ctx.data(), dim);
    // Conjugate multiply: sqrt(d_c) * (K_bind (x) conj(K_ctx))
    for (int32_t k = 0; k < d_c; ++k) {
        float a = bind[2 * k], b = bind[2 * k + 1];
        float c = p_ctx[2 * k], d = -p_ctx[2 * k + 1];
        out_sem[2 * k]     = root_d * (a * c - b * d);
        out_sem[2 * k + 1] = root_d * (a * d + b * c);
    }
}

void rmr_encode_text_vec(const char * text, float * out_vec, int32_t dim) {
    if (!out_vec || dim <= 0 || (dim % 2) != 0) return;
    std::vector<float> acc(dim, 0.0f);
    if (!text || text[0] == '\0') {
        rmr_vsa_to_phasor(acc.data(), out_vec, dim);
        return;
    }

    // Lightweight FNV-1a token + character 3-gram random phase projection
    auto mix_hash = [&](uint64_t h, float weight) {
        const int32_t d_c = dim / 2;
        uint64_t s = h;
        for (int j = 0; j < 6; ++j) {
            s ^= s >> 33;
            s *= 0xff51afd7ed558ccdULL;
            s ^= s >> 33;
            s *= 0xc4ceb9fe1a85ec53ULL;
            s ^= s >> 33;
            int32_t idx = static_cast<int32_t>(s % static_cast<uint64_t>(d_c));
            float angle = static_cast<float>((s >> 16) & 0xFFFFu) * (6.28318530718f / 65536.0f);
            acc[2 * idx]     += weight * std::cos(angle);
            acc[2 * idx + 1] += weight * std::sin(angle);
        }
    };

    const size_t len = std::strlen(text);
    // Word tokens (lowercased)
    uint64_t tok_h = 1469598103934665603ULL;
    size_t tok_len = 0;
    for (size_t i = 0; i <= len; ++i) {
        unsigned char ch = (i < len) ? static_cast<unsigned char>(text[i]) : 0;
        bool is_word = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                       (ch >= '0' && ch <= '9') || ch == '_' || ch >= 0x80;
        if (is_word) {
            if (ch >= 'A' && ch <= 'Z') ch = static_cast<unsigned char>(ch - 'A' + 'a');
            tok_h ^= ch;
            tok_h *= 1099511628211ULL;
            ++tok_len;
        } else {
            if (tok_len > 0) {
                mix_hash(tok_h, 1.5f);
                tok_h = 1469598103934665603ULL;
                tok_len = 0;
            }
        }
    }
    // Character 3-grams for partial error / CJK / identifier overlap
    if (len >= 3) {
        for (size_t i = 0; i + 2 < len; ++i) {
            uint64_t gh = 1469598103934665603ULL;
            for (size_t k = 0; k < 3; ++k) {
                unsigned char ch = static_cast<unsigned char>(text[i + k]);
                if (ch >= 'A' && ch <= 'Z') ch = static_cast<unsigned char>(ch - 'A' + 'a');
                gh ^= ch;
                gh *= 1099511628211ULL;
            }
            mix_hash(gh ^ 0x9e3779b97f4a7c15ULL, 0.35f);
        }
    }
    rmr_vsa_to_phasor(acc.data(), out_vec, dim);
}

rmr_ctx * rmr_open(const char * base_path, rmr_config cfg) {
    if (cfg.dim <= 0 || (cfg.dim % 2) != 0) cfg.dim = 128;
    if (cfg.max_slots <= 0) cfg.max_slots = 1024;
    if (cfg.tau_merge < cfg.tau_fork + 0.12f) cfg.tau_merge = cfg.tau_fork + 0.12f;

    auto * ctx = new rmr_ctx();
    ctx->cfg = cfg;
    if (base_path && base_path[0] != '\0') {
        ctx->base_path = base_path;
        ctx->snap_path = ctx->base_path + ".rmr";
        ctx->wal_path  = ctx->base_path + ".rmr.wal";
    }

    auto init_snap = std::make_shared<RmrSnapshot>();
    init_snap->dim = cfg.dim;
    init_snap->slots.resize(cfg.max_slots);
    for (int32_t i = 0; i < cfg.max_slots; ++i) {
        init_snap->slots[i].id = i;
        init_snap->slots[i].k_bind.assign(cfg.dim, 0.0f);
        init_snap->slots[i].k_ctx.assign(cfg.dim, 0.0f);
        init_snap->slots[i].v_val.assign(cfg.dim, 0.0f);
    }
    init_snap->row_sums.assign(cfg.max_slots, 0.0f);

    load_mmap_snapshot(ctx, *init_snap);
    std::atomic_store(&ctx->current_snap, std::shared_ptr<const RmrSnapshot>(init_snap));
    return ctx;
}

void rmr_close(rmr_ctx * ctx) {
    if (!ctx) return;
    if (ctx->snap_mmap && ctx->snap_mmap != MAP_FAILED) {
        munmap(ctx->snap_mmap, ctx->snap_mmap_size);
    }
    if (ctx->snap_fd >= 0) {
        close(ctx->snap_fd);
    }
    delete ctx;
}

rmr_query_result rmr_retrieve(rmr_ctx * ctx, const float * q_sem, const float * q_ctx, int32_t top_k) {
    rmr_query_result res {};
    if (!ctx || !q_sem || !q_ctx) {
        res.need_verify = true;
        return res;
    }

    ctx->total_queries.fetch_add(1, std::memory_order_relaxed);
    // Lock-free MVCC snapshot load (Section 8.1)
    auto snap = std::atomic_load(&ctx->current_snap);
    const int32_t d = snap->dim;
    res.dim = d;
    res.snapshot_epoch = snap->epoch;
    res.v_out = static_cast<float *>(std::calloc(static_cast<size_t>(d), sizeof(float)));

    if (top_k <= 0) top_k = 4;
    if (top_k > RMR_MAX_TOP_K) top_k = RMR_MAX_TOP_K;

    std::vector<float> q_sem_eff(q_sem, q_sem + d);
    // Proposition 1: Zero-reencoding anchor Procrustes rotation q_tilde = q_t * Q* in SO(d)
    if (snap->has_procrustes && static_cast<int32_t>(snap->procrustes_q.size()) == d * d) {
        std::vector<float> q_rot(d, 0.0f);
        for (int32_t i = 0; i < d; ++i) {
            const float qi = q_sem_eff[i];
            const float * qrow = snap->procrustes_q.data() + static_cast<size_t>(i) * d;
            for (int32_t j = 0; j < d; ++j) {
                q_rot[j] += qi * qrow[j];
            }
        }
        q_sem_eff.swap(q_rot);
    }

    std::vector<float> q_bind(d, 0.0f);
    rmr_vsa_bind(q_sem_eff.data(), q_ctx, q_bind.data(), d);

    // 1-Hop direct VSA similarity scoring
    struct Cand {
        int32_t id;
        float sim;
        int32_t hop;
    };
    std::vector<Cand> cands;
    cands.reserve(snap->slots.size());
    float max_sim = -1.0f;
    for (const auto & s : snap->slots) {
        if (!s.active) continue;
        float sim = cosine_sim(q_bind.data(), s.k_bind.data(), d);
        if (sim > max_sim) max_sim = sim;
        if (sim > 0.05f) {
            cands.push_back({s.id, sim, 1});
        }
    }

    std::sort(cands.begin(), cands.end(), [](const Cand & a, const Cand & b) {
        return a.sim > b.sim;
    });

    // 2-Hop graph expansion from top direct anchors
    std::unordered_map<int32_t, float> hop2_scores;
    const int32_t n_seed = std::min<int32_t>(3, static_cast<int32_t>(cands.size()));
    for (int32_t s_idx = 0; s_idx < n_seed; ++s_idx) {
        int32_t u = cands[s_idx].id;
        float base_sim = cands[s_idx].sim;
        for (const auto & e : snap->edges) {
            if (e.src == u && (e.rel == RMR_REL_CO_OCCURS || e.rel == RMR_REL_SUPPORTS)) {
                if (e.dst >= 0 && e.dst < static_cast<int32_t>(snap->slots.size()) && snap->slots[e.dst].active) {
                    float score2 = base_sim * e.weight * 0.85f;
                    auto it = hop2_scores.find(e.dst);
                    if (it == hop2_scores.end() || score2 > it->second) {
                        hop2_scores[e.dst] = score2;
                    }
                }
            }
        }
    }
    for (const auto & kv : hop2_scores) {
        bool already = false;
        for (const auto & c : cands) {
            if (c.id == kv.first) { already = true; break; }
        }
        if (!already && kv.second > 0.08f) {
            cands.push_back({kv.first, kv.second, 2});
        }
    }

    std::sort(cands.begin(), cands.end(), [](const Cand & a, const Cand & b) {
        return a.sim > b.sim;
    });
    if (static_cast<int32_t>(cands.size()) > top_k) {
        cands.resize(static_cast<size_t>(top_k));
    }

    res.max_sim = max_sim < 0.0f ? 0.0f : max_sim;
    res.n_hits = static_cast<int32_t>(cands.size());

    if (res.n_hits == 0) {
        res.weighted_sigma = 0.5f;
        res.need_verify = true;
        ctx->need_verify_count.fetch_add(1, std::memory_order_relaxed);
        return res;
    }

    // Softmax routing weights weighted by posterior confidence C_i (temperature 0.15)
    float max_logit = -1e9f;
    std::vector<float> logits(res.n_hits, 0.0f);
    for (int32_t i = 0; i < res.n_hits; ++i) {
        const auto & s = snap->slots[cands[i].id];
        logits[i] = (cands[i].sim * (0.5f + 0.5f * s.confidence())) / 0.15f;
        if (logits[i] > max_logit) max_logit = logits[i];
    }
    float sum_exp = 0.0f;
    std::vector<float> weights(res.n_hits, 0.0f);
    for (int32_t i = 0; i < res.n_hits; ++i) {
        weights[i] = std::exp(logits[i] - max_logit);
        sum_exp += weights[i];
    }
    for (int32_t i = 0; i < res.n_hits; ++i) {
        weights[i] /= std::max(kEps, sum_exp);
    }

    float w_sigma = 0.0f;
    std::ostringstream cbr_oss;
    int cbr_count = 0;

    for (int32_t i = 0; i < res.n_hits; ++i) {
        const auto & s = snap->slots[cands[i].id];
        float c_i = s.confidence();
        float sig_i = s.uncertainty();
        res.hits[i].slot_id = s.id;
        res.hits[i].similarity = cands[i].sim;
        res.hits[i].weight = weights[i];
        res.hits[i].confidence_c = c_i;
        res.hits[i].uncertainty_sigma = sig_i;
        res.hits[i].utility_u = s.utility;
        res.hits[i].authority = static_cast<int32_t>(s.authority);
        res.hits[i].hop = cands[i].hop;

        w_sigma += weights[i] * sig_i;
        for (int32_t j = 0; j < d; ++j) {
            res.v_out[j] += weights[i] * s.v_val[j];
        }

        if (s.has_cbr && cands[i].sim >= ctx->cfg.tau_min_sim) {
            if (cbr_count == 0) {
                cbr_oss << "[RMR-0.4 Verified CBR Memory (epoch=" << snap->epoch << ")]\n";
            }
            ++cbr_count;
            cbr_oss << "- Case #" << s.id << " (sim=" << cands[i].sim
                    << ", C=" << c_i << ", sigma=" << sig_i
                    << ", auth=L" << static_cast<int>(s.authority) << "):\n";
            if (s.cbr.source_file[0])     cbr_oss << "  file: " << s.cbr.source_file << "\n";
            if (s.cbr.error_signature[0]) cbr_oss << "  signature: " << s.cbr.error_signature << "\n";
            if (s.cbr.root_cause[0])      cbr_oss << "  root_cause: " << s.cbr.root_cause << "\n";
            if (s.cbr.verified_diff[0])   cbr_oss << "  verified_diff: " << s.cbr.verified_diff << "\n";
            if (s.cbr.summary[0])         cbr_oss << "  summary: " << s.cbr.summary << "\n";
        }
    }

    // Check max contradiction edge among retrieved hits
    float max_conflict = 0.0f;
    for (int32_t i = 0; i < res.n_hits; ++i) {
        for (int32_t j = 0; j < res.n_hits; ++j) {
            if (i == j) continue;
            int32_t u = res.hits[i].slot_id;
            int32_t v = res.hits[j].slot_id;
            for (const auto & e : snap->edges) {
                if (e.rel == RMR_REL_CONTRADICTS &&
                    ((e.src == u && e.dst == v) || (e.src == v && e.dst == u))) {
                    if (e.weight > max_conflict) max_conflict = e.weight;
                }
            }
        }
    }

    res.weighted_sigma = w_sigma;
    res.conflict_score = max_conflict;
    res.need_verify = (res.max_sim < ctx->cfg.tau_min_sim) ||
                      (res.weighted_sigma > ctx->cfg.tau_unk) ||
                      (res.conflict_score > ctx->cfg.tau_con);

    if (res.need_verify) {
        ctx->need_verify_count.fetch_add(1, std::memory_order_relaxed);
    }

    std::string cbr_str = cbr_oss.str();
    if (!cbr_str.empty()) {
        res.cbr_context = static_cast<char *>(std::malloc(cbr_str.size() + 1));
        std::memcpy(res.cbr_context, cbr_str.c_str(), cbr_str.size() + 1);
    }
    return res;
}

void rmr_free_result(rmr_query_result * res) {
    if (!res) return;
    if (res->v_out) {
        std::free(res->v_out);
        res->v_out = nullptr;
    }
    if (res->cbr_context) {
        std::free(res->cbr_context);
        res->cbr_context = nullptr;
    }
}

int32_t rmr_commit_event(rmr_ctx * ctx, const rmr_event * ev) {
    if (!ctx || !ev) return -1;
    std::lock_guard<std::mutex> lk(ctx->write_mtx);

    // Copy-on-write shadow buffer M^{(e+1)} (MVCC Section 8.1)
    auto old_snap = std::atomic_load(&ctx->current_snap);
    auto next_snap = std::make_shared<RmrSnapshot>(*old_snap);

    int32_t rc = apply_event_to_snapshot(*next_snap, ctx->cfg, ev);
    if (rc < 0) return rc;

    // Write-ahead log before atomic snapshot swap (Section 8.3)
    append_wal_record(ctx, next_snap->epoch, ev);
    sync_mmap_snapshot(ctx, *next_snap);

    // Lock-free atomic pointer swap to Epoch e+1
    std::atomic_store(&ctx->current_snap, std::shared_ptr<const RmrSnapshot>(next_snap));
    return rc;
}

int32_t rmr_rollback_to_epoch(rmr_ctx * ctx, uint64_t target_epoch) {
    if (!ctx || ctx->wal_path.empty()) return -1;
    std::lock_guard<std::mutex> lk(ctx->write_mtx);

    std::ifstream ifs(ctx->wal_path, std::ios::binary);
    if (!ifs.is_open()) return -1;

    auto rebuilt = std::make_shared<RmrSnapshot>();
    rebuilt->dim = ctx->cfg.dim;
    rebuilt->slots.resize(ctx->cfg.max_slots);
    for (int32_t i = 0; i < ctx->cfg.max_slots; ++i) {
        rebuilt->slots[i].id = i;
        rebuilt->slots[i].k_bind.assign(ctx->cfg.dim, 0.0f);
        rebuilt->slots[i].k_ctx.assign(ctx->cfg.dim, 0.0f);
        rebuilt->slots[i].v_val.assign(ctx->cfg.dim, 0.0f);
    }
    rebuilt->row_sums.assign(ctx->cfg.max_slots, 0.0f);

    while (ifs.good()) {
        WalRecordHeader wh {};
        ifs.read(reinterpret_cast<char *>(&wh), sizeof(wh));
        if (!ifs.good() || wh.magic != kWalMagic) break;

        std::vector<float> q_sem, q_ctx, v_val, v_ret;
        rmr_cbr_payload cbr {};
        const size_t vbytes = sizeof(float) * static_cast<size_t>(wh.dim);
        if (wh.has_sem) { q_sem.resize(wh.dim); ifs.read(reinterpret_cast<char *>(q_sem.data()), vbytes); }
        if (wh.has_ctx) { q_ctx.resize(wh.dim); ifs.read(reinterpret_cast<char *>(q_ctx.data()), vbytes); }
        if (wh.has_val) { v_val.resize(wh.dim); ifs.read(reinterpret_cast<char *>(v_val.data()), vbytes); }
        if (wh.has_ret) { v_ret.resize(wh.dim); ifs.read(reinterpret_cast<char *>(v_ret.data()), vbytes); }
        if (wh.has_cbr) { ifs.read(reinterpret_cast<char *>(&cbr), sizeof(cbr)); }
        if (!ifs.good()) break;

        if (wh.epoch > target_epoch) break;

        rmr_event ev {};
        ev.type = static_cast<rmr_event_type>(wh.type);
        ev.authority = static_cast<rmr_authority_level>(wh.authority);
        ev.q_sem = wh.has_sem ? q_sem.data() : nullptr;
        ev.q_ctx = wh.has_ctx ? q_ctx.data() : nullptr;
        ev.v_val = wh.has_val ? v_val.data() : nullptr;
        ev.v_ret_grad = wh.has_ret ? v_ret.data() : nullptr;
        ev.slot_id = wh.slot_id;
        ev.dst_slot_id = wh.dst_slot_id;
        ev.edge_rel = static_cast<rmr_edge_rel>(wh.edge_rel);
        ev.edge_weight = wh.edge_weight;
        ev.utility_delta = wh.utility_delta;
        ev.has_cbr = (wh.has_cbr != 0);
        if (ev.has_cbr) ev.cbr = cbr;

        apply_event_to_snapshot(*rebuilt, ctx->cfg, &ev);
    }

    sync_mmap_snapshot(ctx, *rebuilt);
    std::atomic_store(&ctx->current_snap, std::shared_ptr<const RmrSnapshot>(rebuilt));
    return 0;
}

rmr_subsys1_report rmr_subsystem1_step(
        rmr_ctx * ctx,
        int32_t slot_id,
        const float * g_current,
        const float * g_retention,
        float routing_weight_w,
        float smoothness_L_o,
        float utility_delta,
        rmr_authority_level authority) {
    rmr_subsys1_report rep {};
    rep.slot_id = slot_id;
    rep.rc = -1;
    if (!ctx || !g_current) return rep;

    std::lock_guard<std::mutex> lk(ctx->write_mtx);
    auto old_snap = std::atomic_load(&ctx->current_snap);
    const int32_t d = old_snap->dim;
    if (slot_id < 0 || slot_id >= static_cast<int32_t>(old_snap->slots.size()) || !old_snap->slots[slot_id].active) {
        return rep;
    }
    const auto & s_old = old_snap->slots[slot_id];
    if (authority == RMR_AUTH_L2_MODEL && s_old.authority == RMR_AUTH_L0_VERIFIER) {
        rep.rc = -2;
        return rep;
    }

    rep.protection_P_i = s_old.protection();
    rep.plasticity_p_i = 1.0f - rep.protection_P_i;
    rep.grad_norm_before = norm_vec(g_current, d);

    std::vector<float> g_proj(g_current, g_current + d);
    if (g_retention) {
        rep.chi_before = dot_vec(g_current, g_retention, d);
        if (rep.chi_before < 0.0f) {
            // Theorem 2: First-order orthogonal gradient projection eliminates chi < 0
            float ret_n2 = dot_vec(g_retention, g_retention, d) + kEps;
            float coeff = rep.chi_before / ret_n2;
            for (int32_t i = 0; i < d; ++i) {
                g_proj[i] -= coeff * g_retention[i];
            }
        }
        rep.chi_after = dot_vec(g_proj.data(), g_retention, d);
    }
    rep.grad_norm_after = norm_vec(g_proj.data(), d);

    float eta = clampf(ctx->cfg.subsys1_lr, 1e-4f, 0.5f);
    float w = clampf(routing_weight_w, 0.0f, 1.0f);
    float Lo = std::max(0.0f, smoothness_L_o);
    float step = eta * rep.plasticity_p_i * w;
    rep.second_order_bound = 0.5f * Lo * step * step * rep.grad_norm_after * rep.grad_norm_after;

    // Apply via copy-on-write MVCC + WAL commit
    auto next_snap = std::make_shared<RmrSnapshot>(*old_snap);
    next_snap->epoch += 1;
    next_snap->total_events += 1.0f;
    auto & s = next_snap->slots[slot_id];
    for (int32_t i = 0; i < d; ++i) {
        s.v_val[i] -= step * g_proj[i];
    }
    if (utility_delta != 0.0f) {
        s.utility = clampf(0.85f * s.utility + 0.15f * clampf(utility_delta, -1.0f, 1.0f), 0.0f, 1.0f);
        if (utility_delta > 0.0f) s.alpha += 0.5f;
        else s.beta += 0.5f;
    }
    s.last_epoch = next_snap->epoch;
    s.ver += 1;

    rmr_event ev {};
    ev.type = RMR_EVENT_SUBSYS1_STEP;
    ev.authority = authority;
    ev.slot_id = slot_id;
    ev.v_val = g_current;
    ev.v_ret_grad = g_retention;
    ev.utility_delta = utility_delta;
    append_wal_record(ctx, next_snap->epoch, &ev);
    sync_mmap_snapshot(ctx, *next_snap);
    std::atomic_store(&ctx->current_snap, std::shared_ptr<const RmrSnapshot>(next_snap));

    rep.rc = slot_id;
    rep.new_epoch = next_snap->epoch;
    return rep;
}

static double matrix_det_double(std::vector<double> A, int32_t n) {
    double det = 1.0;
    for (int32_t i = 0; i < n; ++i) {
        int32_t piv = i;
        double max_v = std::fabs(A[static_cast<size_t>(i) * n + i]);
        for (int32_t r = i + 1; r < n; ++r) {
            double v = std::fabs(A[static_cast<size_t>(r) * n + i]);
            if (v > max_v) { max_v = v; piv = r; }
        }
        if (max_v < 1e-12) return 0.0;
        if (piv != i) {
            for (int32_t c = i; c < n; ++c) {
                std::swap(A[static_cast<size_t>(i) * n + c], A[static_cast<size_t>(piv) * n + c]);
            }
            det = -det;
        }
        double diag = A[static_cast<size_t>(i) * n + i];
        det *= diag;
        for (int32_t r = i + 1; r < n; ++r) {
            double f = A[static_cast<size_t>(r) * n + i] / diag;
            for (int32_t c = i + 1; c < n; ++c) {
                A[static_cast<size_t>(r) * n + c] -= f * A[static_cast<size_t>(i) * n + c];
            }
        }
    }
    return det;
}

rmr_procrustes_report rmr_procrustes_align(
        rmr_ctx * ctx,
        const float * anchors_A0,
        const float * anchors_At,
        int32_t n_anchors,
        float tau_rebuild) {
    rmr_procrustes_report rep {};
    rep.rc = -1;
    if (!ctx || !anchors_A0 || !anchors_At || n_anchors <= 0) return rep;

    std::lock_guard<std::mutex> lk(ctx->write_mtx);
    auto old_snap = std::atomic_load(&ctx->current_snap);
    const int32_t d = old_snap->dim;
    rep.dim = d;
    rep.n_anchors = n_anchors;

    // 1. Cross-covariance M = A_t^T * A_0 in double precision [d x d]
    std::vector<double> B(static_cast<size_t>(d) * d, 0.0);
    for (int32_t k = 0; k < n_anchors; ++k) {
        const float * at = anchors_At + static_cast<size_t>(k) * d;
        const float * a0 = anchors_A0 + static_cast<size_t>(k) * d;
        for (int32_t i = 0; i < d; ++i) {
            const double ati = static_cast<double>(at[i]);
            double * brow = B.data() + static_cast<size_t>(i) * d;
            for (int32_t j = 0; j < d; ++j) {
                brow[j] += ati * static_cast<double>(a0[j]);
            }
        }
    }

    // 2. Zero-dependency One-Sided Jacobi SVD: M = U * Sigma * V^T
    std::vector<double> V(static_cast<size_t>(d) * d, 0.0);
    for (int32_t i = 0; i < d; ++i) V[static_cast<size_t>(i) * d + i] = 1.0;

    const int max_sweeps = 24;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        bool converged = true;
        for (int32_t p = 0; p < d - 1; ++p) {
            for (int32_t q = p + 1; q < d; ++q) {
                double app = 0.0, aqq = 0.0, apq = 0.0;
                for (int32_t r = 0; r < d; ++r) {
                    double bp = B[static_cast<size_t>(r) * d + p];
                    double bq = B[static_cast<size_t>(r) * d + q];
                    app += bp * bp;
                    aqq += bq * bq;
                    apq += bp * bq;
                }
                if (std::fabs(apq) <= 1e-12 * std::sqrt(app * aqq + 1e-30)) continue;
                converged = false;
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0 ? 1.0 : -1.0) / (std::fabs(tau) + std::sqrt(1.0 + tau * tau));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;
                for (int32_t r = 0; r < d; ++r) {
                    double bp = B[static_cast<size_t>(r) * d + p];
                    double bq = B[static_cast<size_t>(r) * d + q];
                    B[static_cast<size_t>(r) * d + p] = c * bp - s * bq;
                    B[static_cast<size_t>(r) * d + q] = s * bp + c * bq;

                    double vp = V[static_cast<size_t>(r) * d + p];
                    double vq = V[static_cast<size_t>(r) * d + q];
                    V[static_cast<size_t>(r) * d + p] = c * vp - s * vq;
                    V[static_cast<size_t>(r) * d + q] = s * vp + c * vq;
                }
            }
        }
        if (converged) break;
    }

    // 3. Extract singular values & sort columns descending so smallest sigma is at index d-1
    std::vector<double> sig(d, 0.0);
    std::vector<int32_t> order(d);
    for (int32_t j = 0; j < d; ++j) {
        double n2 = 0.0;
        for (int32_t r = 0; r < d; ++r) {
            double v = B[static_cast<size_t>(r) * d + j];
            n2 += v * v;
        }
        sig[j] = std::sqrt(n2);
        order[j] = j;
    }
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return sig[a] > sig[b]; });

    std::vector<double> U(static_cast<size_t>(d) * d, 0.0);
    std::vector<double> Vs(static_cast<size_t>(d) * d, 0.0);
    for (int32_t j = 0; j < d; ++j) {
        int32_t src_j = order[j];
        for (int32_t r = 0; r < d; ++r) {
            Vs[static_cast<size_t>(r) * d + j] = V[static_cast<size_t>(r) * d + src_j];
        }
        if (sig[src_j] > 1e-10) {
            double inv = 1.0 / sig[src_j];
            for (int32_t r = 0; r < d; ++r) {
                U[static_cast<size_t>(r) * d + j] = B[static_cast<size_t>(r) * d + src_j] * inv;
            }
        } else {
            // Complete orthonormal basis for rank-deficient anchor sets
            for (int32_t e = 0; e < d; ++e) {
                std::vector<double> cand(d, 0.0);
                cand[e] = 1.0;
                for (int32_t prev = 0; prev < j; ++prev) {
                    double dp = 0.0;
                    for (int32_t r = 0; r < d; ++r) dp += cand[r] * U[static_cast<size_t>(r) * d + prev];
                    for (int32_t r = 0; r < d; ++r) cand[r] -= dp * U[static_cast<size_t>(r) * d + prev];
                }
                double cn = 0.0;
                for (int32_t r = 0; r < d; ++r) cn += cand[r] * cand[r];
                if (cn > 1e-8) {
                    double inv = 1.0 / std::sqrt(cn);
                    for (int32_t r = 0; r < d; ++r) U[static_cast<size_t>(r) * d + j] = cand[r] * inv;
                    break;
                }
            }
        }
    }

    auto build_q = [&](double last_sign) {
        std::vector<double> Q(static_cast<size_t>(d) * d, 0.0);
        for (int32_t i = 0; i < d; ++i) {
            for (int32_t j = 0; j < d; ++j) {
                double s = 0.0;
                for (int32_t k = 0; k < d; ++k) {
                    double sk = (k == d - 1) ? last_sign : 1.0;
                    s += U[static_cast<size_t>(i) * d + k] * sk * Vs[static_cast<size_t>(j) * d + k];
                }
                Q[static_cast<size_t>(i) * d + j] = s;
            }
        }
        return Q;
    };

    // 4. Determinant correction to guarantee pure rotation Q* in SO(d) (Proposition 1)
    std::vector<double> Q = build_q(1.0);
    double det_q = matrix_det_double(Q, d);
    if (det_q < 0.0) {
        Q = build_q(-1.0);
        det_q = matrix_det_double(Q, d);
    }

    // 5. Measure orthogonality error ||Q^T Q - I||_F and non-orthogonal residual eps_proc
    double ortho_sq = 0.0;
    for (int32_t i = 0; i < d; ++i) {
        for (int32_t j = 0; j < d; ++j) {
            double s = 0.0;
            for (int32_t r = 0; r < d; ++r) {
                s += Q[static_cast<size_t>(r) * d + i] * Q[static_cast<size_t>(r) * d + j];
            }
            double target = (i == j) ? 1.0 : 0.0;
            ortho_sq += (s - target) * (s - target);
        }
    }

    double res_sq = 0.0, a0_sq = 0.0;
    for (int32_t k = 0; k < n_anchors; ++k) {
        const float * at = anchors_At + static_cast<size_t>(k) * d;
        const float * a0 = anchors_A0 + static_cast<size_t>(k) * d;
        for (int32_t j = 0; j < d; ++j) {
            double pred = 0.0;
            for (int32_t i = 0; i < d; ++i) {
                pred += static_cast<double>(at[i]) * Q[static_cast<size_t>(i) * d + j];
            }
            double diff = pred - static_cast<double>(a0[j]);
            res_sq += diff * diff;
            a0_sq += static_cast<double>(a0[j]) * static_cast<double>(a0[j]);
        }
    }

    rep.det_q = static_cast<float>(det_q);
    rep.ortho_err = static_cast<float>(std::sqrt(ortho_sq));
    rep.eps_proc = static_cast<float>(std::sqrt(res_sq) / (std::sqrt(a0_sq) + 1e-8));
    rep.needs_rebuild = (tau_rebuild > 0.0f && rep.eps_proc > tau_rebuild);
    rep.rc = 0;

    // Install Q* on MVCC snapshot atomically
    auto next_snap = std::make_shared<RmrSnapshot>(*old_snap);
    next_snap->has_procrustes = true;
    next_snap->procrustes_q.resize(static_cast<size_t>(d) * d);
    for (size_t idx = 0; idx < Q.size(); ++idx) {
        next_snap->procrustes_q[idx] = static_cast<float>(Q[idx]);
    }
    std::atomic_store(&ctx->current_snap, std::shared_ptr<const RmrSnapshot>(next_snap));
    rep.active = true;
    return rep;
}

int32_t rmr_procrustes_reset(rmr_ctx * ctx) {
    if (!ctx) return -1;
    std::lock_guard<std::mutex> lk(ctx->write_mtx);
    auto old_snap = std::atomic_load(&ctx->current_snap);
    auto next_snap = std::make_shared<RmrSnapshot>(*old_snap);
    next_snap->has_procrustes = false;
    next_snap->procrustes_q.clear();
    std::atomic_store(&ctx->current_snap, std::shared_ptr<const RmrSnapshot>(next_snap));
    return 0;
}

rmr_stats rmr_get_stats(rmr_ctx * ctx) {
    rmr_stats st {};
    if (!ctx) return st;
    auto snap = std::atomic_load(&ctx->current_snap);
    st.epoch = snap->epoch;
    st.max_slots = static_cast<int32_t>(snap->slots.size());
    st.staging_count = static_cast<int32_t>(snap->staging.size());
    st.active_edges = static_cast<int32_t>(snap->edges.size());
    st.max_row_sum_dmax = snap->d_max;
    st.effective_kappa = compute_effective_kappa(*snap, ctx->cfg);
    st.wal_entries = ctx->wal_entries.load(std::memory_order_relaxed);
    st.total_queries = ctx->total_queries.load(std::memory_order_relaxed);
    st.need_verify_count = ctx->need_verify_count.load(std::memory_order_relaxed);
    for (const auto & s : snap->slots) {
        if (s.active) {
            ++st.active_slots;
            if (s.authority == RMR_AUTH_L0_VERIFIER) ++st.l0_verified_slots;
        }
    }
    return st;
}

} // extern "C"
