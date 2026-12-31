/* DeepSeek-V4.1 on one NVIDIA card: the arguments and launch shapes of attn.cu, a decode round's attention apart from its
 * linears and its index (rows 1 .. 16, every head of the layer: 64 when the card does both ranks' share, 32 for one).
 * Plain C, no CUDA: launchers include it. uint64_t members are device addresses. Every kernel takes its one struct by
 * value. Take grids, splits and scratch sizes from the functions below: they may be retuned, the structs may not.
 *
 * Order in a layer (round.zig attention / compressKv):
 *   wq_a, wkv [, comp_wkv, comp_wgate]  (dense)
 *   tf_ds_card_q_kv_norm                q's norm -> wq_b's (and idx_wq_b's) rotated input rows; the window KV -> the ring
 *   wq_b [+ idx_wq_b]                   (dense; its epilogue applies q's RoPE)
 *   a kv source layer:  tf_ds_card_kv_store on the compressor's projections -> lat and the compressed pool
 *                       idx_wk (dense) on lat, then tf_ds_card_kv_store on its output -> the index key pool
 *   an index layer:     tf_ds_card_rope_qd on idx_wq_b's output; the index
 *   tf_ds_card_attn_score, tf_ds_card_attn_value  -> o (roped back) and wo_a's rotated input rows
 *   wo_a, wo_b                          (dense) */
#ifndef TF_DS_CARD_ATTN_H
#define TF_DS_CARD_ATTN_H
#include <stdint.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define TF_DS_CARD_FN static inline __host__ __device__
#else
#define TF_DS_CARD_FN static inline
#endif

typedef struct { uint32_t x, y, z, threads; } tf_ds_card_grid; /* grid, and block (threads, 1, 1) */

/* tf_ds_card_attn_score, then tf_ds_card_attn_value (both take this struct, the same values): the sparse attention and its
 * output rotation. The first launch scores the keys (128 window rows, then the picks) and leaves their softmax by blocks of
 * 32 keys in the scratch `scores`; the second sums the values, merges the sink and stores the finished rows.
 *   q      bf16 [rows, heads, 512], heads a multiple of 32
 *   ring   bf16 [ring rows, 512]: position p of row r's stream at p % ring_size + rbase[r].
 *          q_kv_norm stores the whole launch's positions before any row reads: ring_size >= 128 + (a stream's last position in
 *          the launch - its first), or a later row's store replaces a key an earlier row still sees (tf_ds_card_attn_args_ok;
 *          the engine's 144 slots: 17 consecutive positions)
 *   codes, scales  the compressed pool: FP4 u8 [N, 256], E4M3 u8 [N, 32]; idx int64 [rows, n_idx], n_idx <= 512, -1: none;
 *          pool row = idx + cbase[r]. n_idx = 0: a layer without compressed keys (codes, scales, idx, cbase unread)
 *   pos, rbase, cbase  int64 [rows] (rbase, cbase 0: no offset); sink fp32 [heads]; scale = 512^-0.5 as fp32
 *   scores scratch, tf_ds_card_attn_scratch bytes, 16-byte aligned
 *   out    bf16 [rows, heads, 512]
 * flags 1: the inverse RoPE of the last 64 values (cos, sin fp32 [positions, 32], at pos[r]) in out, and wo_a's input
 * rotation of that row in xh, fp16: slice g = h / gh at xh + g * rows * gh * 512, its row r at r * gh * 512; suh fp16
 * [heads * 512], the slices' suh concatenated (gh = wo_a's K / 512 = 8). flags 0: cos, sin, suh, xh unread. */
typedef struct {
    uint64_t q, ring, codes, scales, idx, pos, rbase, cbase, sink, scores, out, cos, sin, suh, xh;
    int32_t rows, heads, ring_size, n_idx, gh, flags;
    float scale;
    int32_t pad0;
} tf_ds_card_attn_args;

/* tf_ds_card_q_kv_norm: q's RMSNorm of x bf16 [rows, 1280] (stride xs) with w bf16 [1280] into out bf16 [rows, 1280]
 * (0: not stored) and, from its rows, wq_b's rotated input h0 fp16 [rows, 1280] with suh s0 fp16 [1280], and idx_wq_b's
 * h1 with s1 (s1 0: none). And the window KV: y bf16 [rows, 512], RMSNorm with wk, RoPE of the last 64 values at pos[r],
 * FP8 quantize-dequantize in blocks of 32, into kout bf16 [rows, 512] (0: not stored) and ring row slots[r] (< 0: none).
 * Rows are read four values at a time: x 8-byte aligned and xs a multiple of 4, 1280 or more (tf_ds_card_q_kv_norm_args_ok). */
typedef struct {
    uint64_t x, w, out, s0, h0, s1, h1;
    uint64_t y, wk, cos, sin, pos, kout, ring, slots;
    int32_t xs, rows;
    float eps;
    int32_t pad0;
} tf_ds_card_q_kv_norm_args;

/* tf_ds_card_kv_store: compressKv's chain in one launch: [ratio 2: scatter, gather, compress2,] RMSNorm, RoPE, FP4 store.
 *   ratio 1 (flags 2 clear): kv bf16 [rows, d].
 *   ratio 2 (flags 2):       kv, gate fp32 [rows, d]; raw_kv, raw_score fp32 [raw rows, d] get this launch's rows at
 *                            rslot[r]; the row's group is raw rows gi[2 r], gi[2 r + 1] (as after every row's store).
 * lat bf16 [rows, d] = the normed row before RoPE (idx_wk's input; 0: not stored). w bf16 [d]. The last 64 values are
 * roped at gpos[r]; codes u8 [N, d / 2] (byte j: element j low nibble, j + d / 2 high) and scales u8 get row target[r].
 * Every row writes its target, a row whose pair is still open too (ratio 2, an even position: also when its partner is in
 * the launch). As round.zig's setGlue does, send those to a row no position of the stream can ever see: its extent's last,
 * (end / 2 - 1), which lies past every group because an extent is the request's tokens + a round's rows + 2 or more
 * (lanes.zig fillStart). Several rows may write that row at once: its bytes mean nothing. Targets that are seen are distinct.
 * A stream's positions in one launch, with the partner before the first, must be distinct modulo its raw ring's rows (64).
 * d = 512: scale blocks of 16, E4M3 (the compressed pool); d = 128: blocks of 32, power-of-two exponent (the index keys). */
typedef struct {
    uint64_t kv, gate, raw_kv, raw_score, rslot, gi;
    uint64_t w, lat, cos, sin, gpos, codes, scales, target;
    int32_t rows, d, flags;
    float eps;
} tf_ds_card_kv_store_args;

/* tf_ds_card_rope_qd: the indexer's query: x bf16 [rows, 32, 128], RoPE of the last 64 values at pos[r], then FP4
 * quantize-dequantize in blocks of 32 (power-of-two scale) into out, bf16 of x's shape (out == x allowed). */
typedef struct {
    uint64_t x, out, cos, sin, pos;
    int32_t rows, pad0;
} tf_ds_card_rope_qd_args;

/* tf_ds_card_rope_heads: field for field tf_ds_aux_rope_heads_args. x bf16 [rows, h, hd] in place, last rd values; flags 1:
 * inverse. Not needed by the order above (each RoPE is folded into a neighbour). */
typedef struct {
    uint64_t x, cos, sin, pos;
    int32_t rows, h, hd, rd, flags, pad0;
} tf_ds_card_rope_heads_args;

/* 1 if the launchers' limits hold. span: the most consecutive positions of one stream the launch covers, last - first + 1. */
TF_DS_CARD_FN int32_t tf_ds_card_attn_args_ok(const tf_ds_card_attn_args* a, int32_t span) {
    return a->rows > 0 && a->heads > 0 && a->heads % 32 == 0 && a->n_idx >= 0 && a->n_idx <= 512 && span > 0 &&
           a->ring_size >= 128 && a->ring_size - 127 >= span && a->scores % 16 == 0;
}
TF_DS_CARD_FN int32_t tf_ds_card_q_kv_norm_args_ok(const tf_ds_card_q_kv_norm_args* a) {
    return a->rows > 0 && a->xs >= 1280 && a->xs % 4 == 0 && a->x % 8 == 0;
}
TF_DS_CARD_FN tf_ds_card_grid tf_ds_card_attn_score_grid(int32_t rows, int32_t heads, int32_t n_idx) {
    tf_ds_card_grid g = {(uint32_t)rows, (uint32_t)heads / 32, 4 + ((uint32_t)n_idx + 31) / 32, 256};
    return g;
}
TF_DS_CARD_FN tf_ds_card_grid tf_ds_card_attn_value_grid(int32_t rows, int32_t heads) {
    tf_ds_card_grid g = {(uint32_t)rows, (uint32_t)heads / 16, 4, 256};
    return g;
}
/* Bytes of the scratch `scores`, enough for any n_idx. */
TF_DS_CARD_FN uint64_t tf_ds_card_attn_scratch(int32_t rows, int32_t heads) { return (uint64_t)rows * heads * 1440; }
TF_DS_CARD_FN tf_ds_card_grid tf_ds_card_q_kv_norm_grid(int32_t rows) {
    tf_ds_card_grid g = {(uint32_t)rows, 2, 1, 320};
    return g;
}
TF_DS_CARD_FN tf_ds_card_grid tf_ds_card_kv_store_grid(int32_t rows, int32_t d) {
    tf_ds_card_grid g = {(uint32_t)rows, 1, 1, (uint32_t)d / 4};
    return g;
}
TF_DS_CARD_FN tf_ds_card_grid tf_ds_card_rope_qd_grid(int32_t rows) {
    tf_ds_card_grid g = {(uint32_t)rows, 4, 1, 256};
    return g;
}
TF_DS_CARD_FN tf_ds_card_grid tf_ds_card_rope_heads_grid(int32_t rows, int32_t h, int32_t rd) {
    tf_ds_card_grid g = {(uint32_t)(((uint64_t)rows * h * rd / 8 + 255) / 256), 1, 1, 256};
    return g;
}

#ifdef __cplusplus
static_assert(sizeof(tf_ds_card_attn_args) == 152, "tf_ds_card_attn_args");
static_assert(sizeof(tf_ds_card_q_kv_norm_args) == 136, "tf_ds_card_q_kv_norm_args");
static_assert(sizeof(tf_ds_card_kv_store_args) == 128, "tf_ds_card_kv_store_args");
static_assert(sizeof(tf_ds_card_rope_qd_args) == 48, "tf_ds_card_rope_qd_args");
static_assert(sizeof(tf_ds_card_rope_heads_args) == 56, "tf_ds_card_rope_heads_args");
#endif
#endif
