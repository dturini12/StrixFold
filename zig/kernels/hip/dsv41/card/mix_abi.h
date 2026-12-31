/* The card's residual-state kernels (mix.cu): argument structs and launch geometry. Plain C, no CUDA types: a kernel
 * takes ONE by-value struct; device addresses are uint64_t. D = 5120, 4 streams, R = 1..16 rows, block 256 threads.
 *
 *   tf_ds_card_hc_site   a sublayer's whole entry in one launch: hc_row and hc_coef together (xo must not be x)
 *   tf_ds_card_hc_row    the critical path alone: post the partials, collapse with pre_in, RMSNorm, the input rotations
 *   tf_ds_card_hc_coef   the rest: the mixes of the stored streams and the Sinkhorn (pre_out, post, comb), for a
 *                        launch that may run later or on another stream, under the order below
 *   tf_ds_card_hc_post   the post alone (before an Engram layer)
 * hc_site = hc_row(a) then hc_coef(a with x = the streams hc_row left), the same bits, whatever the rows.
 * The last post of a round and the head's collapse_norm are one hc_row with nw = norm.weight and pre_in = the last pre.
 *
 * The post, when np > 0:  y = bf16(sum of the partials in fp32), xo[s] = bf16(post[s] y + sum_j comb[j][s] x[j]).
 *   np 1: g0    np 2: g0 + g1    np 3: (g0 + g1) + g2    np 4: (g0 + g1) + (g2 + g3)
 * Attention: g = rank 0's half, rank 1's half (np 2), the pair's order. MoE: the pair adds each rank's shared expert to
 * its own routed sum before the ranks' sum, so np 4 with g = routed 0, shared 0, routed 1, shared 1 is its order;
 * np 3 with g = routed 0 + 1 (added on the iGPU), shared 0, shared 1 moves half the bytes over PCIe, in another order.
 * np 0: no post; the streams are x, xo is not written (hc_post then does nothing; g, post, comb, xo are not read).
 *
 * Order. Launches of one row group on one stream, in program order, need nothing more. Otherwise, with events:
 *   hc_coef starts after its hc_row has ended: it reads the xo hc_row writes, and overwrites the post and comb hc_row reads.
 *   The next site (hc_site, hc_row, hc_post, engram_gate with np > 0) starts after hc_coef or hc_site has ended: it reads
 *   their post, comb and pre_out. hc_site is one launch and orders its own parts.
 * Scratch. part and cnt belong to one launch until it ends. Launches that may overlap (two row groups' rounds on two
 * streams, whichever of hc_site, hc_row, hc_coef they are) each need their OWN part and cnt, besides their own streams,
 * post, comb, pre, out and rotations; with shared scratch they give wrong results without an error.
 *
 * Alignment, of every address in bytes: 16 for g, fn, qk; 8 for x, xo, h, kv, emb, ids, w, nw, out, tap, rot_s; 4 for post,
 * comb, pre, pre_in, pre_out, scale, base, part, cnt; 2 for rot_o. Row strides (tap_ld, xs, os, ld) are multiples of 4
 * elements. A launch outside this ends in CUDA_ERROR_MISALIGNED_ADDRESS, which ends the context; the kernels do not check:
 * the tf_ds_card_*_ok functions below do, on the host, once per set of arguments.
 */
#ifndef TF_DS_CARD_MIX_ABI_H
#define TF_DS_CARD_MIX_ABI_H
#include <stdint.h>

#define TF_DS_CARD_MIX_BLOCK 256   /* threads a block, every kernel here */
#define TF_DS_CARD_MIX_ROWS 16     /* most rows of a launch */
#define TF_DS_CARD_HC_PART_BYTES(rows) ((uint64_t)(rows) * 40 * 32 * 4)   /* part: scratch, as the HIP kernels' */
#define TF_DS_CARD_HC_CNT_BYTES 128 /* cnt: scratch, zeroed once when allocated; every launch leaves it zero */

typedef struct {
    uint64_t x;            /* bf16 [R, 4, D]  the streams */
    uint64_t xo;           /* bf16 [R, 4, D]  the posted streams (hc_row, hc_post: may be x) */
    uint64_t g[4];         /* fp32 [R, D]     the partials, np of them */
    uint64_t post, comb;   /* fp32 [R, 4], [R, 4, 4]: read by the post, then overwritten with this site's */
    uint64_t fn;           /* fp32 [24, 4 D]  hc_*_fn */
    uint64_t scale, base;  /* fp32 [3], [24]  hc_*_scale, hc_*_base */
    uint64_t pre_in;       /* fp32 [R, 4]     the site before's pre: collapses the streams */
    uint64_t pre_out;      /* fp32 [R, 4]     this site's pre, for the next site (not pre_in) */
    uint64_t nw;           /* bf16 [D]        the norm's weight */
    uint64_t out;          /* bf16 [R, D]     the sublayer's input row */
    uint64_t rot_s[4];     /* fp16 [D]        an EXL3 layer's suh, or 0 */
    uint64_t rot_o[4];     /* fp16 [R, D]     out rotated for it (as _hc_finish_s NROT) */
    uint64_t tap;          /* bf16 [R, tap_ld] the streams' mean (a DSpark tap), or 0 */
    uint64_t part, cnt;    /* scratch, above */
    int64_t tap_ld;        /* elements */
    float eps, hc_eps;     /* 1e-20, 1e-6 */
    int32_t rows, np, iters, pad0; /* iters 20 */
} tf_ds_card_hc_args;

/* rmsnorm: x [R, xs] bf16 -> out [R, os] bf16, d a multiple of 128 up to 5120; with rot_s its rotations too. grid R. */
typedef struct {
    uint64_t x, w, out;
    uint64_t rot_s[2], rot_o[2]; /* fp16 [d], [R, d], or 0 */
    int64_t xs, os;              /* elements */
    float eps;
    int32_t rows, d, pad0;
} tf_ds_card_rmsnorm_args;

/* embed_init: h [R, 4, D] = the token's row in every stream, pre [R, 4] = 1, 0, 0, 0. emb may be host-mapped. grid hc_post_grid. */
typedef struct {
    uint64_t emb, ids, h, pre; /* bf16 [V, D], int64 [R], bf16, fp32 */
    int32_t rows, pad0;
} tf_ds_card_embed_args;

/* tap: out [R, ld] = the mean of the 4 streams; collapse: out [R, ld] = sum_j pre[j] h_j. grid hc_post_grid. */
typedef struct {
    uint64_t h, pre, out; /* bf16 [R, 4, D], fp32 [R, 4] (collapse), bf16 */
    int64_t ld;
    int32_t rows, pad0;
} tf_ds_card_collapse_args;

/* engram_gate: h [R, 4, D], kv [R, 5 D] bf16 (4 keys, the value), qk fp32 [4, D] -> out [R, 4, D] (may be h).
 * np > 0: the pending post first, as hc_post's (g, post, comb), in the same launch (out may still be h). grid R. */
typedef struct {
    uint64_t h, kv, qk, out;
    uint64_t g[4], post, comb;
    float eps;
    int32_t rows, np, pad0;
} tf_ds_card_engram_args;

/* Launch geometry: grid.x (grid.y = grid.z = 1). */
#define TF_DS_CARD_HC_RB 8
static inline uint32_t tf_ds_card_hc_coef_grid(int32_t rows) { return (uint32_t)((rows + TF_DS_CARD_HC_RB - 1) / TF_DS_CARD_HC_RB) * 40u; }
static inline uint32_t tf_ds_card_hc_site_grid(int32_t rows) { return tf_ds_card_hc_coef_grid(rows) + 5u * (uint32_t)rows; }
static inline uint32_t tf_ds_card_hc_row_grid(int32_t rows) { return 5u * (uint32_t)rows; }
/* hc_post, embed_init, tap, collapse */
static inline uint32_t tf_ds_card_hc_post_grid(int32_t rows) { return 5u * (uint32_t)rows; }

/* 1 when the arguments keep the limits above (rows, np, alignment, strides), else 0. Fields a kernel does not read: 0. */
static inline int tf_ds_card_mix_rows_ok(int32_t rows) { return rows >= 1 && rows <= TF_DS_CARD_MIX_ROWS; }
static inline int tf_ds_card_mix_np_ok(const uint64_t* g, int32_t np) {
    int32_t i;
    if (np < 0 || np > 4) return 0;
    for (i = 0; i < np; ++i)
        if (!g[i] || g[i] % 16) return 0;
    return 1;
}
static inline int tf_ds_card_hc_ok(const tf_ds_card_hc_args* a) {
    int i;
    for (i = 0; i < 4; ++i)
        if (a->rot_s[i] % 8 || a->rot_o[i] % 2) return 0;
    return tf_ds_card_mix_rows_ok(a->rows) && tf_ds_card_mix_np_ok(a->g, a->np) && a->fn % 16 == 0
        && (a->x | a->xo | a->nw | a->out | a->tap) % 8 == 0
        && (a->post | a->comb | a->scale | a->base | a->pre_in | a->pre_out | a->part | a->cnt) % 4 == 0
        && (!a->tap || a->tap_ld % 4 == 0);
}
static inline int tf_ds_card_rmsnorm_ok(const tf_ds_card_rmsnorm_args* a) {
    return tf_ds_card_mix_rows_ok(a->rows) && a->d >= 128 && a->d <= 5120 && a->d % 128 == 0 && a->xs % 4 == 0 && a->os % 4 == 0
        && (a->x | a->w | a->out | a->rot_s[0] | a->rot_s[1]) % 8 == 0 && (a->rot_o[0] | a->rot_o[1]) % 2 == 0;
}
static inline int tf_ds_card_embed_ok(const tf_ds_card_embed_args* a) {
    return tf_ds_card_mix_rows_ok(a->rows) && (a->emb | a->ids | a->h) % 8 == 0 && a->pre % 4 == 0;
}
static inline int tf_ds_card_collapse_ok(const tf_ds_card_collapse_args* a) { /* tap too */
    return tf_ds_card_mix_rows_ok(a->rows) && (a->h | a->out) % 8 == 0 && a->pre % 4 == 0 && a->ld % 4 == 0;
}
static inline int tf_ds_card_engram_ok(const tf_ds_card_engram_args* a) {
    return tf_ds_card_mix_rows_ok(a->rows) && tf_ds_card_mix_np_ok(a->g, a->np) && a->qk % 16 == 0
        && (a->h | a->kv | a->out) % 8 == 0 && (a->post | a->comb) % 4 == 0;
}

#endif
