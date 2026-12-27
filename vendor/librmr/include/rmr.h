#ifndef RMR_H
#define RMR_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RMR_MAX_CBR_FIELD 1024
#define RMR_MAX_TOP_K     16

typedef enum rmr_authority_level {
    RMR_AUTH_L0_VERIFIER = 0, /* Compiler, unit tests, SymPy: highest authority */
    RMR_AUTH_L1_USER     = 1, /* Explicit user correction in IDE/chat */
    RMR_AUTH_L2_MODEL    = 2  /* Model self-reflection / implicit feedback */
} rmr_authority_level;

typedef enum rmr_edge_rel {
    RMR_REL_CO_OCCURS   = 0,
    RMR_REL_SUPERSEDES  = 1,
    RMR_REL_SUPPORTS    = 2,
    RMR_REL_CONTRADICTS = 3
} rmr_edge_rel;

typedef enum rmr_event_type {
    RMR_EVENT_OBSERVE       = 0, /* Observe/insert or reinforce memory slot */
    RMR_EVENT_CBR_STORE     = 1, /* Store structured CBR case payload */
    RMR_EVENT_CORRECTION    = 2, /* Refute/downgrade slot + spectral-damped cascade */
    RMR_EVENT_SUBSYS1_STEP  = 3, /* Subsystem I constrained gradient update + ortho proj */
    RMR_EVENT_LINK_EDGE     = 4  /* Explicit directed relation edge between two slots */
} rmr_event_type;

typedef struct rmr_config {
    int32_t dim;                /* Must be even (2 * d_complex), default 128 */
    int32_t max_slots;          /* Default 1024 */
    float   tau_unk;            /* Uncertainty sigma threshold for NEED_VERIFY (default 0.16) */
    float   tau_con;            /* Contradiction edge threshold for NEED_VERIFY (default 0.35) */
    float   tau_min_sim;        /* Min cosine sim threshold for NEED_VERIFY (default 0.18) */
    float   tau_fork;           /* Path B fork similarity ceiling (default 0.72) */
    float   tau_merge;          /* ART merge threshold (must satisfy merge - fork >= 0.12, default 0.86) */
    int32_t cooldown_epochs;    /* Hysteresis cooldown epochs (default 5) */
    float   tau_lift;           /* PMI Lift threshold (default 1.2) */
    float   kappa0;             /* Base cascade damping (default 0.5) */
    float   rho_target;         /* Target spectral radius bound < 1 (default 0.85) */
    int32_t staging_min_hits;   /* Confirmations required to promote L2 staging entry (default 2) */
    float   hebb_lr;            /* Hebbian edge learning rate eta_a (default 0.15) */
    float   hebb_decay;         /* Hebbian decay gamma_a (default 0.02) */
    float   subsys1_lr;         /* Subsystem I step size eta <= 1/L_s (default 0.10) */
} rmr_config;

typedef struct rmr_cbr_payload {
    char error_signature[RMR_MAX_CBR_FIELD];
    char root_cause[RMR_MAX_CBR_FIELD];
    char verified_diff[RMR_MAX_CBR_FIELD];
    char source_file[256];
    char summary[RMR_MAX_CBR_FIELD];
} rmr_cbr_payload;

typedef struct rmr_hit_info {
    int32_t slot_id;
    float   similarity;
    float   weight;
    float   confidence_c;
    float   uncertainty_sigma;
    float   utility_u;
    int32_t authority;
    int32_t hop; /* 1 = direct VSA match, 2 = 2-hop graph expansion */
} rmr_hit_info;

typedef struct rmr_query_result {
    int32_t       dim;
    float *       v_out;           /* Fused readout vector [dim] (owned, freed by rmr_free_result) */
    int32_t       n_hits;
    rmr_hit_info  hits[RMR_MAX_TOP_K];
    float         weighted_sigma;  /* Posterior uncertainty bar_sigma_t */
    float         max_sim;         /* Max direct similarity */
    float         conflict_score;  /* Max contradiction edge weight among hits */
    bool          need_verify;     /* Explicit NEED_VERIFY gate */
    uint64_t      snapshot_epoch;  /* MVCC snapshot epoch observed */
    char *        cbr_context;     /* Formatted CBR context string (owned, freed by rmr_free_result) */
} rmr_query_result;

typedef struct rmr_event {
    rmr_event_type      type;
    rmr_authority_level authority;
    const float *       q_sem;      /* Semantic key [dim] */
    const float *       q_ctx;      /* Context key [dim] */
    const float *       v_val;      /* Value vector [dim] or gradient for SUBSYS1_STEP */
    const float *       v_ret_grad; /* Optional retention gradient [dim] for Theorem 2 ortho proj */
    int32_t             slot_id;    /* Target slot id (or src slot for LINK_EDGE) */
    int32_t             dst_slot_id;/* Destination slot id for LINK_EDGE */
    rmr_edge_rel        edge_rel;   /* Relation type for LINK_EDGE */
    float               edge_weight;/* Initial weight for LINK_EDGE or severity for CORRECTION */
    float               utility_delta; /* Counterfactual utility delta L(v_-i) - L(v) */
    bool                has_cbr;
    rmr_cbr_payload     cbr;
} rmr_event;

typedef struct rmr_stats {
    uint64_t epoch;
    int32_t  active_slots;
    int32_t  max_slots;
    int32_t  staging_count;
    int32_t  active_edges;
    int32_t  l0_verified_slots;
    float    max_row_sum_dmax;
    float    effective_kappa;
    uint64_t wal_entries;
    uint64_t total_queries;
    uint64_t need_verify_count;
} rmr_stats;

typedef struct rmr_ctx rmr_ctx;

/* Default config helper */
rmr_config rmr_default_config(void);

/* Lifecycle: mmap-backed <base_path>.rmr + append-only <base_path>.rmr.wal */
rmr_ctx * rmr_open(const char * base_path, rmr_config cfg);
void      rmr_close(rmr_ctx * ctx);

/* Lock-free MVCC snapshot retrieval (FHRR VSA + 2-hop graph + Beta-Bernoulli gate + CBR) */
rmr_query_result rmr_retrieve(rmr_ctx * ctx, const float * q_sem, const float * q_ctx, int32_t top_k);
void             rmr_free_result(rmr_query_result * res);

/* Transactional commit with L0/L1/L2 authority check, WAL append, and MVCC epoch swap */
/* Returns >= 0 (affected slot_id or 0) on success, < 0 on rejection/error */
int32_t rmr_commit_event(rmr_ctx * ctx, const rmr_event * ev);

/* Rollback state to a previous epoch by replaying .rmr.wal up to target_epoch */
int32_t rmr_rollback_to_epoch(rmr_ctx * ctx, uint64_t target_epoch);

/* FHRR VSA complex phasor operators (norm-preserving, dim = 2 * d_complex) */
void rmr_vsa_to_phasor(const float * in_vec, float * out_phasor, int32_t dim);
void rmr_vsa_bind(const float * sem, const float * ctx, float * out_bind, int32_t dim);
void rmr_vsa_unbind(const float * bind, const float * ctx, float * out_sem, int32_t dim);

/* Deterministic lightweight text -> FHRR unit-phasor encoder (zero external deps) */
void rmr_encode_text_vec(const char * text, float * out_vec, int32_t dim);

/* Subsystem I (Theorem 1 + Theorem 2) auditable constrained update report */
typedef struct rmr_subsys1_report {
    int32_t slot_id;
    int32_t rc;                 /* >=0 success, -1 invalid, -2 L2 blocked by L0 */
    float   protection_P_i;     /* Modification protection P_i in (0,1) */
    float   plasticity_p_i;     /* p_i = 1 - P_i */
    float   chi_before;         /* g_current^T g_retention before Theorem 2 projection */
    float   chi_after;          /* g_proj^T g_retention after Theorem 2 projection (~0 when chi_before < 0) */
    float   grad_norm_before;   /* ||g_current||_2 */
    float   grad_norm_after;    /* ||g_proj||_2 */
    float   second_order_bound; /* (L_o / 2) * eta^2 * p_i^2 * w_i^2 * ||g_proj||^2 (Theorem 2) */
    uint64_t new_epoch;
} rmr_subsys1_report;

/* Proposition 1 (Anchor Orthogonal Procrustes Alignment in SO(d)) report */
typedef struct rmr_procrustes_report {
    int32_t rc;                 /* 0 success, <0 error */
    int32_t dim;
    int32_t n_anchors;
    float   det_q;              /* Must be +1.0 (pure rotation in SO(d), det-corrected) */
    float   ortho_err;          /* ||Q^T Q - I||_F */
    float   eps_proc;           /* Relative non-orthogonal residual ||A_t Q* - A_0||_F / ||A_0||_F */
    bool    needs_rebuild;      /* True iff eps_proc > tau_rebuild */
    bool    active;             /* True iff Q* was installed on MVCC snapshot */
} rmr_procrustes_report;

/* Auditable Subsystem I step (Theorem 1 + Theorem 2) */
rmr_subsys1_report rmr_subsystem1_step(
    rmr_ctx * ctx,
    int32_t slot_id,
    const float * g_current,
    const float * g_retention,
    float routing_weight_w,
    float smoothness_L_o,
    float utility_delta,
    rmr_authority_level authority);

/* Proposition 1: Compute SO(d) Procrustes rotation Q* from m anchor pairs A_0, A_t [m * dim]
 * and install Q* atomically on the MVCC snapshot so future rmr_retrieve queries apply q_tilde = q * Q* */
rmr_procrustes_report rmr_procrustes_align(
    rmr_ctx * ctx,
    const float * anchors_A0,
    const float * anchors_At,
    int32_t n_anchors,
    float tau_rebuild);

/* Clear active Procrustes alignment matrix Q* back to identity */
int32_t rmr_procrustes_reset(rmr_ctx * ctx);

/* Runtime telemetry */
rmr_stats rmr_get_stats(rmr_ctx * ctx);

#ifdef __cplusplus
}
#endif

#endif /* RMR_H */
