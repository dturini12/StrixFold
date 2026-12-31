/* DeepSeek-V4.1 on one NVIDIA card: a prompt part's attention, both ranks' share (fill_mix.cu, fill_gemm.cu, fill_attn.cu, and
 * decode's kernels at prompt widths). Plain C, no CUDA types. Every kernel takes its ONE struct by value; uint64_t members are
 * device addresses (host memory the card can reach works too, where said). M = rows of the part: any 1 .. 1024; launches are
 * shaped by the *_grid functions below. Every kernel of this file has a 256-thread block and no dynamic shared memory.
 *
 * No result depends on how a chunk is cut: a row's bits come from its own inputs, every sum's order is fixed by the model's
 * dimensions, and rows are computed the same way in any tile. (Pairs: a cut at a kv source layer is at an even position.)
 *
 * A layer, in launch order (one stream; every step reads what the ones before it wrote). D 5120, 64 heads of 512.
 *    1  fill_mix (np 1, 2) or fill_mix0 (np 0)   the pending partials into the streams, the mixes' dots, the collapse
 *    2  fill_finish                              pre / post / comb; x; x rotated for wq_a, wkv [, comp_wkv, comp_wgate]
 *    3  fill_gemm {wq_a, wkv [, comp_wkv, comp_wgate]}     bf16, bf16 [, fp32, fp32]
 *    4  tf_ds_card_q_kv_norm (attn.h)            q normed and rotated for wq_b [and idx_wq_b]; the window rows into kout = win.
 *                                                slots: int64 [M] of -1 (the ring is written by step 10, not here)
 *    kv source layers 2, 8, 14 (F = M / 2 groups):
 *    5  fill_compress                            the pairs' latents, the raw stores' last rows
 *       tf_ds_card_kv_store (attn.h; ratio 1 form, d 512, rows F, lat stored)     the compressed pool
 *       tf_ds_card_rot_many (dense.h; fill_rot_add), fill_gemm {idx_wk}, kv_store (d 128, lat 0)     the index keys
 *    index layers 2, 8, 14:
 *    6  fill_gemm {idx_wq_b}, tf_ds_card_rope_qd (attn.h), tf_ds_card_index_wts (index_abi.h)
 *    7  for each block of at most 256 rows (fill_index_rows; score is one block's): tf_ds_card_index_score_t2,
 *       tf_ds_card_index_select (index_abi.h; a row with fewer than 512 keys gets -1 behind them)
 *    8  fill_gemm {wq_b}, its epilogue applies q's RoPE
 *    9  fill_attn                                the output roped back and rotated for wo_a's slices (xh)
 *   10  fill_ring                                the window ring's last rows; after fill_attn, which reads the rows before
 *   11  fill_gemm {wo_a 0 .. 7}, each with its half of wo_b's rotation folded in
 *   12  fill_gemm {wo_b rank 0, wo_b rank 1}     two fp32 partials [M, D], the next fill_mix's g[0], g[1]
 *   13  fill_mix (np 2), fill_finish             the ffn site; out = the routed experts' input
 * Engram layers 1 and 14, before step 1, any time after the ranks' hash rows are there: fill_engram_rot, then fill_gemm
 * {engram.wkv}: K 6144 (rank 0's columns first), N 25600, bf16 [M, 5 D], in one chain over K (HIP: the ranks' halves of K, then
 * their sum). Then in step 1's place tf_ds_card_engram_gate (mix_abi.h; np 2, grid M: one launch posts and gates), fill_mix0.
 * The chunk's first streams: tf_ds_card_embed_init (mix_abi.h, any M; emb = the rows, ids = 0 .. M - 1), then fill_mix0.
 * hc_post, embed_init, engram_gate, q_kv_norm, kv_store, rope_qd, index_* and rot_many take any M; their headers' limit of 16
 * rows (and the host checks that carry it) is decode's.
 *
 * Bits against the HIP prompt path, from the same inputs:
 *   equal       the posted streams, the collapse, RoPE and its inverse, the input rotations, FP4 / FP8 codes, the compressor's
 *               rotations and stores; the mixes' partial dots (fill_mix: the column chain of aux_hc.hip; fill_mix0: hc_partial's
 *               tree)
 *   nearly      pre, post, comb, the norms: the same order of sums, but gfx1151's v_exp_f32 and v_sqrt_f32 are not this card's
 *   not         every linear, attention, the index's scores (tensor cores) and head weights (scalar fused sums). gfx1151's WMMA does not
 *               round its fp32 sums to nearest (tools/dsv41-hip/tri/t_wmma.py). The order of the steps is HIP's all the same:
 *               K in order from 0, wo_b as the ranks' two halves, attention over blocks of 16 keys with a running softmax.
 * So a prompt read here and one read on the iGPUs agree within the kernels' error bounds, never in every bit. */
#ifndef TF_DS_CARD_FILL_H
#define TF_DS_CARD_FILL_H

#include "dense.h"
#include "attn.h"
#include "mix_abi.h"
#include "index_abi.h"

#define TF_DS_CARD_FILL_ROWS 1024 /* most rows of a launch */
#define TF_DS_CARD_FILL_BLOCK 256 /* threads a block */
#define TF_DS_CARD_FILL_WINDOW 128
#define TF_DS_CARD_FILL_PART_BYTES(rows) ((uint64_t)(rows) * 40 * 32 * 4) /* part: scratch between a mix and its finish */

/* tf_ds_card_fill_mix: y = bf16(g[0] + g[1]) (np 1: g[0]); xo[s] = bf16(post[s] y + sum_j comb[j][s] x[j]); out = bf16(sum_j
 * pre_in[j] xo[j]), not yet normed; part = the 24 mixes' dots and the sum of squares of each 512 columns of xo.
 * tf_ds_card_fill_mix0: the same with nothing pending: out and part of x itself (np 0; g, xo, post, comb not read).
 * Aligned: g, fn 16; x, xo, out 8; the rest 4. xo may be x (every block reads its own values, all of them, before it writes them).
 * x and g may be host memory (each value is read once). */
typedef struct {
    uint64_t x;          /* bf16 [M, 4, D]  the streams */
    uint64_t xo;         /* bf16 [M, 4, D]  the posted streams */
    uint64_t g[2];       /* fp32 [M, D]     the partials, rank 0's and rank 1's */
    uint64_t post, comb; /* fp32 [M, 4], [M, 4, 4]: the site before's */
    uint64_t pre_in;     /* fp32 [M, 4]: the site before's */
    uint64_t fn;         /* fp32 [24, 4 D]  hc_*_fn */
    uint64_t part;       /* fp32 [M, 40, 32] scratch */
    uint64_t out;        /* bf16 [M, D] */
    int32_t rows, np;
} tf_ds_card_fill_mix_args;

/* tf_ds_card_fill_finish: this site's pre_out, post, comb from part; out normed in place; its input rotations for up to four
 * linears of K = D (rot_s 0: none). Overwrites the post and comb the mix read: pre_out is not the mix's pre_in. */
typedef struct {
    uint64_t part;
    uint64_t scale, base; /* fp32 [3], [24]  hc_*_scale, hc_*_base */
    uint64_t nw;          /* bf16 [D]  the norm's weight; 8-aligned */
    uint64_t out;         /* bf16 [M, D] */
    uint64_t pre_out, post, comb;
    uint64_t rot_s[4];    /* fp16 [D]  suh, 8-aligned */
    uint64_t rot_o[4];    /* fp16 [M, D] */
    float eps, hc_eps;    /* 1e-20, 1e-6 */
    int32_t rows, iters;  /* iters 20 */
} tf_ds_card_fill_finish_args;

/* tf_ds_card_fill_gemm_k10, _k12, _k16 (half bits a weight): up to 8 linears of one K2, y = H128(xh W) / sqrt(128) * svh. The
 * struct is dense.h's tf_ds_exl3_gargs, filled with tf_ds_card_fill_gemm_add; SK 1, Z, counters, bias and discard unused. The
 * folds of glinear hold: RoPE (rcos, rsin, rpos, rhd, rrd; y bf16) and the next linear's rotation (rsuh, rxh, ldr, roff).
 * wq_b: y [M, 32768], rhd 512, rrd 64. wo_a slice g: xh = attn.xh + g M 8192 bytes, ldx 4096, y = u + g 2048 bytes, ldy 8192,
 * rsuh = wo_b's suh, rxh, ldr 8192, roff 1024 g (y is written too, never 0). wo_b's half r: xh + r 8192 bytes, ldx 8192,
 * K 4096, T + r * 256 * stride_k words (stride_nb the whole tensor's: fill_gemm_add's K_whole), y = at + r M D floats. */
typedef tf_ds_exl3_gargs tf_ds_card_fill_gemm_args;

/* tf_ds_card_fill_engram_rot: the two ranks' raw hash rows, side by side, rotated for engram.wkv. x may be host memory (each
 * value is read once). x, suh, xh 8-aligned. */
typedef struct {
    uint64_t x[2]; /* bf16 [M, 3072]  rank 0's columns, rank 1's */
    uint64_t suh;  /* fp16 [6144] */
    uint64_t xh;   /* fp16 [M, 6144] */
    int32_t rows, pad0;
} tf_ds_card_fill_engram_rot_args;

/* tf_ds_card_fill_compress: pair g = rows 2 g, 2 g + 1: lat[g] = bf16(sum kv softmax(gate)); and the last min(M, raw_rows)
 * rows of kv and gate into the raw stores at position % raw_rows. start is even, M even. All 16-aligned, lat 8. */
typedef struct {
    uint64_t kv, gate;         /* fp32 [M, 512] */
    uint64_t lat;              /* bf16 [M / 2, 512] */
    uint64_t raw_kv, raw_gate; /* fp32 [raw_rows, 512]: the slot's */
    int64_t start;             /* position of row 0 */
    int32_t rows, raw_rows;    /* raw_rows 64 */
} tf_ds_card_fill_compress_args;

/* tf_ds_card_fill_attn: row r is position start + r; its keys are the 128 positions up to its own (those below max(floor, 0)
 * missing), then the pool rows idx[r]. A window key at or past start is read from win, an earlier one from the ring.
 * xh as tf_ds_card_attn_args' with gh 8: slice g = h / 8 at xh + g M 8192 bytes, row r at 4096 values. */
typedef struct {
    uint64_t q;             /* bf16 [M, heads, 512], roped; 16-aligned */
    uint64_t win;           /* bf16 [M, 512]  the part's own window rows */
    uint64_t ring;          /* bf16 [ring_size, 512]  the slot's ring, as the part before left it */
    uint64_t codes, scales; /* the slot's compressed pool: FP4 u8 [N, 256], E4M3 u8 [N, 32]; n_idx 0: unread */
    uint64_t idx;           /* int64 [M, n_idx]  -1: none */
    uint64_t sink;          /* fp32 [heads] */
    uint64_t cos, sin;      /* fp32 [positions, 32]: the layer's tables */
    uint64_t suh;           /* fp16 [heads * 512]  wo_a's slices' */
    uint64_t xh;            /* fp16 */
    uint64_t out;           /* bf16 [M, heads, 512], roped back, or 0: not stored (tests) */
    int64_t start, floor;
    int32_t rows, heads;    /* heads 32 or 64 */
    int32_t ring_size, n_idx; /* 144; at most 512 */
    float scale;            /* 512^-0.5 as fp32 */
    int32_t pad0;
} tf_ds_card_fill_attn_args;

/* tf_ds_card_fill_ring: the last min(M, ring_size) rows of win into the ring at position % ring_size. */
typedef struct {
    uint64_t win, ring;
    int64_t start;
    int32_t rows, ring_size;
} tf_ds_card_fill_ring_args;

/* ---- launch shapes (grid; block 256) ---- */
#define TF_DS_CARD_FILL_MIX_RB 8  /* rows of a mix block */
#define TF_DS_CARD_FILL_GEMM_RB 128 /* rows of a gemm block */
TF_DS_CARD_FN tf_ds_card_grid tf_ds_card_fill_grid1(int64_t x) {
    tf_ds_card_grid g = {(uint32_t)x, 1, 1, TF_DS_CARD_FILL_BLOCK};
    return g;
}
/* (512 columns of all four streams, 8 rows) */
TF_DS_CARD_FN tf_ds_card_grid tf_ds_card_fill_mix_grid(int32_t rows) { return tf_ds_card_fill_grid1((int64_t)((rows + 7) / 8) * 10); }
/* (512 columns of one stream, 8 rows), then a row's collapse in five blocks */
TF_DS_CARD_FN tf_ds_card_grid tf_ds_card_fill_mix0_grid(int32_t rows) { return tf_ds_card_fill_grid1((int64_t)((rows + 7) / 8) * 40 + (int64_t)rows * 5); }
TF_DS_CARD_FN tf_ds_card_grid tf_ds_card_fill_finish_grid(int32_t rows) { return tf_ds_card_fill_grid1(rows); }
TF_DS_CARD_FN tf_ds_card_grid tf_ds_card_fill_engram_rot_grid(int32_t rows) { return tf_ds_card_fill_grid1((int64_t)rows * 6); }
TF_DS_CARD_FN tf_ds_card_grid tf_ds_card_fill_compress_grid(int32_t rows) { return tf_ds_card_fill_grid1((rows + 3) / 4); }
TF_DS_CARD_FN tf_ds_card_grid tf_ds_card_fill_attn_grid(int32_t rows, int32_t heads) {
    tf_ds_card_grid g = {(uint32_t)rows, (uint32_t)heads / 32, 1, TF_DS_CARD_FILL_BLOCK};
    return g;
}
TF_DS_CARD_FN tf_ds_card_grid tf_ds_card_fill_ring_grid(int32_t rows) { return tf_ds_card_fill_grid1(((rows < 144 ? rows : 144) + 3) / 4); }
TF_DS_CARD_FN int64_t tf_ds_card_fill_gemm_blocks(int32_t N, int32_t rows) { return (int64_t)(N / 128) * ((rows + TF_DS_CARD_FILL_GEMM_RB - 1) / TF_DS_CARD_FILL_GEMM_RB); }

/* Rows of an index_score launch whose scores (fp32 [rows, 64 ceil(n / 64)]) fit in `bytes`: a multiple of 4, at most 256; 0: none */
TF_DS_CARD_FN int32_t tf_ds_card_fill_index_rows(int64_t n, uint64_t bytes) {
    const uint64_t r = bytes / ((uint64_t)((n + 63) / 64) * 256);
    return (int32_t)((r < 256 ? r : 256) & ~(uint64_t)3);
}

/* Appends a linear (start from a zeroed args; *grid counts the launch's blocks from 0 and is its grid x at the end).
 * K_whole: the stored tensor's K when only K of its rows are read (T moved on by the caller), else K. A linear outside the
 * limits makes the grid negative, which the driver refuses. */
TF_DS_CARD_FN tf_ds_exl3_glayer* tf_ds_card_fill_gemm_add(tf_ds_card_fill_gemm_args* a, int* grid, int M, int K, int K_whole, int N, int K2,
                                                          uint64_t T, uint64_t svh, uint64_t xh, int64_t ldx, uint64_t y, int64_t ldy, int y_dtype) {
    tf_ds_exl3_glayer* l = &a->l[a->n < TF_DS_EXL3_GMAX ? a->n : TF_DS_EXL3_GMAX - 1];
    const int ok = *grid >= 0 && a->n < TF_DS_EXL3_GMAX && M >= 1 && M <= TF_DS_CARD_FILL_ROWS && (a->n == 0 || a->M == M) && K > 0 && K % 32 == 0
        && K <= K_whole && N > 0 && N % 128 == 0 && T % 16 == 0 && xh % 16 == 0 && ldx % 8 == 0 && svh % 8 == 0
        && y % tf_ds_card_wide(y_dtype) == 0 && ldy % 4 == 0 && (a->n == 0 || a->l[0].stride_k == 32 * (int64_t)K2);
    a->M = M;
    l->xh = xh; l->T = T; l->svh = svh; l->y = y; l->ldx = ldx; l->ldy = ldy; l->y_dtype = y_dtype;
    l->stride_k = 32 * (int64_t)K2;
    l->stride_nb = (int64_t)(K_whole / 16) * 32 * K2;
    l->K = K; l->N = N; l->SK = 1;
    l->first = *grid;
    *grid = ok ? *grid + (int)tf_ds_card_fill_gemm_blocks(N, M) : TF_DS_CARD_REFUSED;
    a->n++;
    return l;
}
/* tf_ds_card_rot_add (dense.h) without decode's limit of 16 rows. */
TF_DS_CARD_FN void tf_ds_card_fill_rot_add(tf_ds_exl3_rargs* a, int* warps, int M, int K, uint64_t x, int64_t ldx, int x_dtype, uint64_t suh, uint64_t xh) {
    tf_ds_exl3_rlayer* l = &a->l[a->n++];
    a->M = M;
    l->x = x; l->suh = suh; l->xh = xh; l->ldx = ldx; l->x_dtype = x_dtype; l->K = K;
    l->first = *warps;
    *warps = *warps >= 0 && M >= 1 && M <= TF_DS_CARD_FILL_ROWS && K > 0 && K % 128 == 0 && x % 16 == 0 && ldx % 4 == 0 && suh % 8 == 0 && xh % 8 == 0
        ? *warps + M * (K / 128) : TF_DS_CARD_REFUSED;
}

/* 1 if the arguments keep the limits, else 0 */
TF_DS_CARD_FN int tf_ds_card_fill_rows_ok(int32_t rows) { return rows >= 1 && rows <= TF_DS_CARD_FILL_ROWS; }
TF_DS_CARD_FN int tf_ds_card_fill_mix_ok(const tf_ds_card_fill_mix_args* a) {
    return tf_ds_card_fill_rows_ok(a->rows) && a->np >= 0 && a->np <= 2 && a->fn % 16 == 0 && (a->np < 1 || (a->g[0] && a->g[0] % 16 == 0))
        && (a->np < 2 || (a->g[1] && a->g[1] % 16 == 0)) && (a->x | a->xo | a->out) % 8 == 0 && (a->post | a->comb | a->pre_in | a->part) % 4 == 0;
}
TF_DS_CARD_FN int tf_ds_card_fill_finish_ok(const tf_ds_card_fill_finish_args* a) {
    int i;
    for (i = 0; i < 4; ++i)
        if (a->rot_s[i] % 8 || a->rot_o[i] % 2 || (a->rot_s[i] && !a->rot_o[i])) return 0;
    return tf_ds_card_fill_rows_ok(a->rows) && a->iters >= 1 && (a->nw | a->out) % 8 == 0
        && (a->part | a->scale | a->base | a->pre_out | a->post | a->comb) % 4 == 0;
}
TF_DS_CARD_FN int tf_ds_card_fill_engram_rot_ok(const tf_ds_card_fill_engram_rot_args* a) {
    return tf_ds_card_fill_rows_ok(a->rows) && a->x[0] && a->x[1] && (a->x[0] | a->x[1] | a->suh | a->xh) % 8 == 0;
}
TF_DS_CARD_FN int tf_ds_card_fill_compress_ok(const tf_ds_card_fill_compress_args* a) {
    return tf_ds_card_fill_rows_ok(a->rows) && a->rows % 2 == 0 && a->start >= 0 && a->start % 2 == 0 && a->raw_rows > 0
        && (a->kv | a->gate | a->raw_kv | a->raw_gate) % 16 == 0 && a->lat % 8 == 0;
}
TF_DS_CARD_FN int tf_ds_card_fill_attn_ok(const tf_ds_card_fill_attn_args* a) {
    return tf_ds_card_fill_rows_ok(a->rows) && (a->heads == 32 || a->heads == 64) && a->n_idx >= 0 && a->n_idx <= 512 && a->ring_size >= 127
        && a->start >= 0 && (a->q | a->win | a->ring) % 16 == 0 && (a->n_idx == 0 || a->codes % 16 == 0) && (a->suh | a->xh | a->out) % 8 == 0;
}
TF_DS_CARD_FN int tf_ds_card_fill_ring_ok(const tf_ds_card_fill_ring_args* a) {
    return tf_ds_card_fill_rows_ok(a->rows) && a->ring_size >= 128 && a->ring_size <= 144 && a->start >= 0 && (a->win | a->ring) % 16 == 0;
}

TF_DS_ASSERT(sizeof(tf_ds_card_fill_mix_args) == 88, "tf_ds_card_fill_mix_args");
TF_DS_ASSERT(sizeof(tf_ds_card_fill_finish_args) == 144, "tf_ds_card_fill_finish_args");
TF_DS_ASSERT(sizeof(tf_ds_card_fill_engram_rot_args) == 40, "tf_ds_card_fill_engram_rot_args");
TF_DS_ASSERT(sizeof(tf_ds_card_fill_compress_args) == 56, "tf_ds_card_fill_compress_args");
TF_DS_ASSERT(sizeof(tf_ds_card_fill_attn_args) == 136, "tf_ds_card_fill_attn_args");
TF_DS_ASSERT(sizeof(tf_ds_card_fill_ring_args) == 32, "tf_ds_card_fill_ring_args");
#endif
