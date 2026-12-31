/* The card's router, shared-expert activation, head selection and glue kernels (route.cu): argument structs and launch
 * geometry. Plain C, no CUDA types. Kernels are extern "C"; device addresses are uint64_t; R = 1..16 rows.
 *
 * A kernel below with an *_args struct takes that ONE struct by value; the glue kernels take the HIP kernels' parameter
 * lists (glue.hip, ops.zig packs them unchanged). Grids are (x, y, 1) from the helpers, blocks the constants.
 *
 * In a layer:   gate_route (x -> pick, wts)          dense: w1, w3 on x -> g, u fp32 [R, 2304]
 *               swiglu_rot (g, u -> w2's rotated input fp16 [R, 2304])   dense: w2 -> s fp32 [R, 5120]
 *               mix's post, or moe_add, sums the routed partials and s
 * After the last layer:   dense: head -> logits fp32 [R, 129280]   then head_argmax (greedy) or head_topk (sampled)
 *
 * Scratch marked "zero at rest": zeroed once when allocated; every completed launch leaves its counters zero again. Two
 * launches that may overlap in time need scratch of their own.
 *
 * Alignment is a requirement, of EVERY row: a misaligned vector access is a device fault that ends the context. The
 * kernels do not check; a launcher asks the tf_ds_card_*_ok function beside each struct (0: do not launch). */
#ifndef TF_DS_CARD_ROUTE_H
#define TF_DS_CARD_ROUTE_H
#include <stdint.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define TF_DS_CARD_ROUTE_FN static inline __host__ __device__
#else
#define TF_DS_CARD_ROUTE_FN static inline
#endif

#define TF_DS_CARD_ROUTE_ROWS 16 /* the most rows of a launch */
#define TF_DS_CARD_ROUTE_NE 384  /* the experts gate_route is built for */
#define TF_DS_CARD_ROUTE_D 5120

TF_DS_CARD_ROUTE_FN int tf_ds_card_aligned(uint64_t addresses, uint64_t to) { return (addresses & (to - 1)) == 0; }

/* ---- the router ---------------------------------------------------------------------------------------------------
 * tf_ds_card_gate_route: the gate's logits x . w^T and the routing in one launch.
 *   pick int32 [R, slots], wts fp32 [R, slots]: the first topk slots of a row are its experts, best first (score +
 *   bias, ties to the lower id) with weight score / (sum + 1e-20) * scale; the others are (shared_id, 1.0).
 * slots = 7, topk = 6, shared_id = 384: today's arrays (the shared expert last). slots = topk = 6: the routed slots
 * alone, contiguous, what exl3_experts.decode takes with DecodeScratch.slots = 6 (no compactSlots pass needed). */
typedef struct {
    uint64_t x;       /* bf16 [R, xs]    the ffn's input rows, 16-byte aligned (xs a multiple of 8) */
    uint64_t w;       /* fp16 [384, 5120] gate weight as stored, 16-byte aligned */
    uint64_t bias;    /* fp32 [384] */
    uint64_t pick;    /* int32 [R, slots] */
    uint64_t wts;     /* fp32 [R, slots] */
    uint64_t scratch; /* TF_DS_CARD_GATE_SCRATCH(R) bytes, 16-byte aligned; its first 64 bytes zero at rest */
    int64_t xs;       /* elements between rows of x */
    float scale;      /* 1.5 */
    int32_t shared_id, rows, topk, slots, pad0; /* topk <= slots <= 32 */
} tf_ds_card_gate_route_args;
TF_DS_CARD_ROUTE_FN int tf_ds_card_gate_route_ok(const tf_ds_card_gate_route_args* a) {
    return tf_ds_card_aligned(a->x | a->w | a->scratch, 16) && tf_ds_card_aligned(a->bias | a->pick | a->wts, 4) && a->xs % 8 == 0 &&
           a->rows >= 1 && a->rows <= TF_DS_CARD_ROUTE_ROWS && a->topk >= 1 && a->topk <= a->slots && a->slots <= 32;
}
#define TF_DS_CARD_GATE_SCRATCH(rows) (64 + (uint64_t)(rows) * 20 * TF_DS_CARD_ROUTE_NE * 4)
#define TF_DS_CARD_GATE_ROUTE_BLOCK 128
TF_DS_CARD_ROUTE_FN void tf_ds_card_gate_route_grid(int rows, uint32_t* gx, uint32_t* gy) {
    (void)rows;
    *gx = 24; /* 16 experts a block */
    *gy = 10; /* 2 of the 20 256-wide chunks a block */
}

/* The two-launch form, the HIP pair's own arguments:
 *   tf_ds_card_gate_parts   s fp32 [R, 20, 384] = the chunk sums (_rowmm_parts)
 *                           s 16-byte aligned
 *   tf_ds_card_route_parts  aux.route_parts: s [R, kc, ne] (kc 0: logits [R, ne]), ne <= 512, slots <= 256; grid R.
 *                           s 16-byte aligned. topk <= ne, and at least topk experts of a row need a score + bias above
 *                           -inf (finite logits and biases always give that): past them a pick repeats, as aux.hip's */
typedef struct {
    uint64_t x, w, s;
    int64_t xs;
    int32_t rows, pad0;
} tf_ds_card_gate_parts_args;
TF_DS_CARD_ROUTE_FN int tf_ds_card_gate_parts_ok(const tf_ds_card_gate_parts_args* a) {
    return tf_ds_card_aligned(a->x | a->w | a->s, 16) && a->xs % 8 == 0 && a->rows >= 1;
}
#define TF_DS_CARD_GATE_PARTS_BLOCK 128
#define TF_DS_CARD_GATE_PARTS_GX 24
#define TF_DS_CARD_GATE_PARTS_GY 10
/* The fastest router measured, at every row count: tf_ds_card_gate_logits, then tf_ds_card_route_parts with kc 0 and s =
 * lg. No scratch. Its logits are not the iGPUs' bits (gate_route's and gate_parts' are); they round at most 15 times in
 * a row, those 27.
 *   tf_ds_card_gate_logits   lg fp32 [R, 384] = x . w^T; block 128, grid (384, ceil(R / 4)) */
typedef struct {
    uint64_t x, w, lg; /* x bf16 [R, xs] and w fp16 [384, 5120], 16-byte aligned */
    int64_t xs;        /* elements between rows, a multiple of 8 */
    int32_t rows, pad0;
} tf_ds_card_gate_logits_args;
TF_DS_CARD_ROUTE_FN int tf_ds_card_gate_logits_ok(const tf_ds_card_gate_logits_args* a) {
    return tf_ds_card_aligned(a->x | a->w, 16) && tf_ds_card_aligned(a->lg, 4) && a->xs % 8 == 0 && a->rows >= 1;
}
#define TF_DS_CARD_GATE_LOGITS_BLOCK 128
typedef struct {
    uint64_t s, bias, pick, wts;
    float scale;
    int32_t shared_id, ne, topk, slots, kc;
} tf_ds_card_route_parts_args;
TF_DS_CARD_ROUTE_FN int tf_ds_card_route_parts_ok(const tf_ds_card_route_parts_args* a) {
    return tf_ds_card_aligned(a->s, 16) && tf_ds_card_aligned(a->bias | a->pick | a->wts, 4) && a->ne >= 1 && a->ne <= 512 &&
           a->topk >= 1 && a->topk <= a->ne && a->topk <= a->slots && a->slots <= 256 && a->kc >= 0;
}
#define TF_DS_CARD_ROUTE_PARTS_BLOCK 256

/* ---- the shared expert's activation -------------------------------------------------------------------------------
 * a = silu(min(g, limit)) * clamp(u, -limit, limit) in fp32 (limit <= 0: no clamps).
 *   tf_ds_card_swiglu_rot   h fp16 [R, ldh] = the EXL3 w2's rotated input ((a * suh) H / sqrt(128)): the grouped
 *                           experts' epilogue, no bf16 rounding between. width a multiple of 128, g and u 16-byte, h and
 *                           suh 8-byte aligned, ld and ldh multiples of 4.
 *                           width 2304 with both ranks' suh concatenated is both halves (rank k: columns 1152 k ..).
 *   tf_ds_card_swiglu       h bf16 [R, ldh] = a (dense.hip's tf_ds_dense_swiglu: a pack whose w2 is dense); suh 0 */
typedef struct {
    uint64_t g, u;   /* fp32 [R, ld]: w1's and w3's finished outputs (after svh) */
    uint64_t suh;    /* fp16 [width]: w2's */
    uint64_t h;
    int64_t ld, ldh; /* elements */
    int32_t rows, width;
    float limit;     /* config swiglu_limit */
    int32_t pad0;
} tf_ds_card_swiglu_args;
TF_DS_CARD_ROUTE_FN int tf_ds_card_swiglu_rot_ok(const tf_ds_card_swiglu_args* a) {
    return tf_ds_card_aligned(a->g | a->u, 16) && tf_ds_card_aligned(a->h | a->suh, 8) && a->ld % 4 == 0 && a->ldh % 4 == 0 &&
           a->width >= 128 && a->width % 128 == 0 && a->rows >= 1;
}
#define TF_DS_CARD_SWIGLU_BLOCK 128
TF_DS_CARD_ROUTE_FN uint32_t tf_ds_card_swiglu_rot_grid(int rows, int width) { return (uint32_t)((rows * (width / 128) + 3) / 4); }
TF_DS_CARD_ROUTE_FN uint32_t tf_ds_card_swiglu_grid(int rows, int width) { return (uint32_t)(((int64_t)rows * width + 127) / 128); }

/* tf_ds_card_moe_add: a layer's MoE output from its partials, elementwise over n = R * 5120 values:
 *     o = (r0 + s0) + (r1 + s1)     fp32 adds in that order, a null address left out, then bf16 unless F32 is set.
 *   the pair's own order:   r0, r1 = rank 0's and 1's routed partials, s0, s1 = the shared expert's rank halves
 *   routed sum from iGPUs:  r0 = R0 + R1, s0 = 0, r1 = the shared expert's whole output, s1 = 0
 * mix.cu's post does the same sums itself (np 2..4); this one is for a caller without a post, and for the tests. */
typedef struct {
    uint64_t r0, s0, r1, s1, out; /* 16-byte aligned */
    int64_t n;                    /* a multiple of 4 */
    int32_t flags, pad0;
} tf_ds_card_moe_add_args;
TF_DS_CARD_ROUTE_FN int tf_ds_card_moe_add_ok(const tf_ds_card_moe_add_args* a) {
    return tf_ds_card_aligned(a->r0 | a->s0 | a->r1 | a->s1 | a->out, 16) && a->n % 4 == 0;
}
#define TF_DS_CARD_MOE_ADD_F32 1
#define TF_DS_CARD_MOE_ADD_BLOCK 128
TF_DS_CARD_ROUTE_FN uint32_t tf_ds_card_moe_add_grid(int64_t n) { return (uint32_t)((n / 4 + 127) / 128); }

/* ---- the head ------------------------------------------------------------------------------------------------------
 * logits fp32 [R, ld], both vocabulary halves in one row (rank 1's half from column 64640): n = 129280.
 *   tf_ds_card_head_argmax  out uint32 [R]: glue.argmax_rows' token (first largest, a NaN never larger, 0 when
 *                           logits[r, 0] is NaN), so also argmax_half + head_merge's.
 *   tf_ds_card_head_topk    out [R] rows of `stride` bytes, aux.head_topk's format (u64 flag, then want (fp32, uint32)
 *                           pairs in no particular order, an unused one (-inf, 0xffffffff)), of the WHOLE row with
 *                           global ids: the host merges it with world = 1. first: the row holds vocabulary index 0. */
#define TF_DS_CARD_HEAD_TILE 4096
#define TF_DS_CARD_HEAD_WANT 64 /* the most candidates */
typedef struct {
    uint64_t logits, out, scratch; /* scratch: TF_DS_CARD_ARGMAX_SCRATCH(R) bytes, 8-byte aligned, zero at rest */
    int64_t ld;
    int32_t n, rows;
} tf_ds_card_head_argmax_args;
TF_DS_CARD_ROUTE_FN int tf_ds_card_head_argmax_ok(const tf_ds_card_head_argmax_args* a) {
    return tf_ds_card_aligned(a->logits | a->out, 4) && tf_ds_card_aligned(a->scratch, 8) && a->n >= 1 && a->rows >= 1;
}
#define TF_DS_CARD_ARGMAX_SCRATCH(rows) ((uint64_t)(rows) * 16)
#define TF_DS_CARD_HEAD_ARGMAX_BLOCK 256
typedef struct {
    uint64_t logits, out, scratch; /* scratch: TF_DS_CARD_TOPK_SCRATCH(R, n) bytes, 8-byte aligned, zero at rest;
                                      n at most 131072 (32 tiles) */
    int64_t ld, stride;            /* floats; bytes (528 at want 64), a multiple of 8; out 8-byte aligned */
    int32_t n, rows, want, first;
} tf_ds_card_head_topk_args;
TF_DS_CARD_ROUTE_FN int tf_ds_card_head_topk_ok(const tf_ds_card_head_topk_args* a) {
    return tf_ds_card_aligned(a->logits, 4) && tf_ds_card_aligned(a->out | a->scratch, 8) && a->stride % 8 == 0 && a->n >= 1 && a->n <= 131072 &&
           a->rows >= 1 && a->want >= 1 && a->want <= TF_DS_CARD_HEAD_WANT && a->stride >= 8 + 8 * (int64_t)a->want;
}
#define TF_DS_CARD_TOPK_SCRATCH(rows, n) \
    ((uint64_t)(rows) * (16 + (((uint64_t)(n) + TF_DS_CARD_HEAD_TILE - 1) / TF_DS_CARD_HEAD_TILE) * TF_DS_CARD_HEAD_WANT * 8))
#define TF_DS_CARD_HEAD_TOPK_BLOCK 1024
/*   tf_ds_card_head_finite  out uint32 [1], zero at rest: set when a logit is a NaN or infinite, to 2^31 - (r * 2^17 + column) of the
 *                           first such place in row order (an atomic max); never cleared. Reads whole rows; ld >= n */
typedef struct {
    uint64_t logits, out;
    int64_t ld;
    int32_t n, rows;
} tf_ds_card_head_finite_args;
TF_DS_CARD_ROUTE_FN int tf_ds_card_head_finite_ok(const tf_ds_card_head_finite_args* a) {
    return tf_ds_card_aligned(a->logits | a->out, 4) && a->n >= 1 && a->n <= 131072 && a->rows >= 1 && a->rows <= 16;
}
#define TF_DS_CARD_HEAD_FINITE_BLOCK 256
/* the three head kernels' grid: (tiles, rows) */
TF_DS_CARD_ROUTE_FN uint32_t tf_ds_card_head_tiles(int n) { return (uint32_t)((n + TF_DS_CARD_HEAD_TILE - 1) / TF_DS_CARD_HEAD_TILE); }

/* ---- glue: glue.hip's names, parameter lists, grids and blocks (ops.zig) -------------------------------------------
 *   tf_ds_card_bf16_to_f32, f16_to_f32 (in, out, u64 count)             block 256, grid ceil(count / 256)
 *   tf_ds_card_f32_to_bf16 (in, out, u64 count)                         the same
 *   tf_ds_card_add2_bf16 (g0, g1, out, u64 count)                       the same
 *   tf_ds_card_scatter_rows (src, i64 src_ld, idx, dst, i64 dst_ld, i64 bytes, i32 rows)        block 256, grid rows
 *   tf_ds_card_gather_rows (src, dst, idx, u64 rows, u64 src_rows, u64 bytes, u32* invalid)     block 256, grid rows
 *   tf_ds_card_strided_copy (src, dst, u64 outer, middle, inner, so, sm, do, dm)                block 256, grid outer
 *   tf_ds_card_copy_rows16 (src, u64 src_ld, dst, u64 dst_ld, u64 n16)  block 256, grid (ceil(n16 / 256), rows)
 *                                src, dst 16-byte aligned; src_ld, dst_ld, n16 in 16-byte units
 *   tf_ds_card_argmax_rows (logits, u64 ld, i32 n, out)                 block 1024, grid rows
 *   tf_ds_card_argmax_half (logits, u64 ld, i32 n, i32 first, out)      block 1024, grid rows
 *   tf_ds_card_head_merge (pairs, u32 rows, u32 world, u32 half, out)   block 32, grid ceil(rows / 32)
 *   tf_ds_card_clock (buf, u32 tag, u32 reset, u32 cap)                 block 32, grid 1; %globaltimer, ns */
#endif
