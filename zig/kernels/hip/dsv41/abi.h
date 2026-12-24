/* The dsv41 HIP kernel ABI (tools/dsv41-hip/ADAPTER.md section 6): the version the kit and the binary must share, and
 * every struct a kernel takes by value. Included by every .hip file of the kit and translated for Zig by the build, so
 * each struct has one definition. Rules: fixed-width types only (uint64_t for device addresses), no bool, enum, long,
 * pointer or bitfield members, natural alignment, explicit padding, and a size + every-offset assertion per struct.
 * Bump TF_DS_HIP_ABI_VERSION on any change to a struct, a kernel's parameter list or its documented semantics. */
#ifndef TF_DS_HIP_ABI_H
#define TF_DS_HIP_ABI_H

#include <stddef.h>
#include <stdint.h>

#define TF_DS_HIP_ABI_VERSION 2

#ifdef __cplusplus
#define TF_DS_ASSERT(c, m) static_assert(c, m)
#else
#define TF_DS_ASSERT(c, m) _Static_assert(c, m)
#endif

/* ABI test (tf-dsv41-hip-abi-test): one of each member width, with padding the layout must reproduce. */
typedef struct {
    uint64_t addr;
    int32_t i32;
    float f32;
    uint64_t words[3];
    int64_t i64;
    uint16_t u16;
    uint8_t u8;
    uint8_t pad0;
    uint32_t u32;
    double f64;
} tf_ds_abi_mixed;
TF_DS_ASSERT(sizeof(tf_ds_abi_mixed) == 64, "tf_ds_abi_mixed size");
TF_DS_ASSERT(offsetof(tf_ds_abi_mixed, addr) == 0, "addr");
TF_DS_ASSERT(offsetof(tf_ds_abi_mixed, i32) == 8, "i32");
TF_DS_ASSERT(offsetof(tf_ds_abi_mixed, f32) == 12, "f32");
TF_DS_ASSERT(offsetof(tf_ds_abi_mixed, words) == 16, "words");
TF_DS_ASSERT(offsetof(tf_ds_abi_mixed, i64) == 40, "i64");
TF_DS_ASSERT(offsetof(tf_ds_abi_mixed, u16) == 48, "u16");
TF_DS_ASSERT(offsetof(tf_ds_abi_mixed, u8) == 50, "u8");
TF_DS_ASSERT(offsetof(tf_ds_abi_mixed, pad0) == 51, "pad0");
TF_DS_ASSERT(offsetof(tf_ds_abi_mixed, u32) == 52, "u32");
TF_DS_ASSERT(offsetof(tf_ds_abi_mixed, f64) == 56, "f64");

/* ABI test: a kernarg as large as EXL3's grouped-linear arguments today (GArgs, 1424 bytes). */
typedef struct {
    uint64_t w[176];
    int32_t n;
    int32_t m;
    int32_t discard;
    int32_t pad0;
} tf_ds_abi_big;
TF_DS_ASSERT(sizeof(tf_ds_abi_big) == 1424, "tf_ds_abi_big size");
TF_DS_ASSERT(offsetof(tf_ds_abi_big, n) == 1408, "n");
TF_DS_ASSERT(offsetof(tf_ds_abi_big, m) == 1412, "m");
TF_DS_ASSERT(offsetof(tf_ds_abi_big, discard) == 1416, "discard");
TF_DS_ASSERT(offsetof(tf_ds_abi_big, pad0) == 1420, "pad0");

/* EXL3 (w-exl3's kernels): the by-value arguments of the CUDA kernels the family's launchers pack, field for field
 * (exl3_linear.zig GLayer / GArgs / RLayer / RArgs, exl3_experts.zig DecodeEpi; hip_load.zig checks those Zig structs
 * against these at compile time). The padding is explicit here and implicit (the same bytes) in Zig. */
#define TF_DS_EXL3_GMAX 8

/* one layer of glinear's group (linear_grouped.cu GLayer) */
typedef struct {
    uint64_t xh;
    uint64_t T;
    uint64_t svh;
    uint64_t bias;
    uint64_t y;
    uint64_t Z;
    uint64_t counters;
    int64_t ldx;
    int64_t ldy;
    int64_t stride_k;
    int64_t stride_nb;
    int32_t y_dtype;
    int32_t K;
    int32_t N;
    int32_t SK;
    int32_t first;
    int32_t pad0;
    uint64_t rsuh;
    uint64_t rxh;
    int64_t ldr;
    int32_t roff;
    int32_t pad1;
    uint64_t rcos;
    uint64_t rsin;
    uint64_t rpos;
    int32_t rhd;
    int32_t rrd;
} tf_ds_exl3_glayer;
TF_DS_ASSERT(sizeof(tf_ds_exl3_glayer) == 176, "tf_ds_exl3_glayer size");
TF_DS_ASSERT(offsetof(tf_ds_exl3_glayer, xh) == 0, "xh");
TF_DS_ASSERT(offsetof(tf_ds_exl3_glayer, T) == 8, "T");
TF_DS_ASSERT(offsetof(tf_ds_exl3_glayer, svh) == 16, "svh");
TF_DS_ASSERT(offsetof(tf_ds_exl3_glayer, bias) == 24, "bias");
TF_DS_ASSERT(offsetof(tf_ds_exl3_glayer, y) == 32, "y");
TF_DS_ASSERT(offsetof(tf_ds_exl3_glayer, Z) == 40, "Z");
TF_DS_ASSERT(offsetof(tf_ds_exl3_glayer, counters) == 48, "counters");
TF_DS_ASSERT(offsetof(tf_ds_exl3_glayer, ldx) == 56, "ldx");
TF_DS_ASSERT(offsetof(tf_ds_exl3_glayer, ldy) == 64, "ldy");
TF_DS_ASSERT(offsetof(tf_ds_exl3_glayer, stride_k) == 72, "stride_k");
TF_DS_ASSERT(offsetof(tf_ds_exl3_glayer, stride_nb) == 80, "stride_nb");
TF_DS_ASSERT(offsetof(tf_ds_exl3_glayer, y_dtype) == 88, "y_dtype");
TF_DS_ASSERT(offsetof(tf_ds_exl3_glayer, K) == 92, "K");
TF_DS_ASSERT(offsetof(tf_ds_exl3_glayer, N) == 96, "N");
TF_DS_ASSERT(offsetof(tf_ds_exl3_glayer, SK) == 100, "SK");
TF_DS_ASSERT(offsetof(tf_ds_exl3_glayer, first) == 104, "first");
TF_DS_ASSERT(offsetof(tf_ds_exl3_glayer, pad0) == 108, "pad0");
TF_DS_ASSERT(offsetof(tf_ds_exl3_glayer, rsuh) == 112, "rsuh");
TF_DS_ASSERT(offsetof(tf_ds_exl3_glayer, rxh) == 120, "rxh");
TF_DS_ASSERT(offsetof(tf_ds_exl3_glayer, ldr) == 128, "ldr");
TF_DS_ASSERT(offsetof(tf_ds_exl3_glayer, roff) == 136, "roff");
TF_DS_ASSERT(offsetof(tf_ds_exl3_glayer, pad1) == 140, "pad1");
TF_DS_ASSERT(offsetof(tf_ds_exl3_glayer, rcos) == 144, "rcos");
TF_DS_ASSERT(offsetof(tf_ds_exl3_glayer, rsin) == 152, "rsin");
TF_DS_ASSERT(offsetof(tf_ds_exl3_glayer, rpos) == 160, "rpos");
TF_DS_ASSERT(offsetof(tf_ds_exl3_glayer, rhd) == 168, "rhd");
TF_DS_ASSERT(offsetof(tf_ds_exl3_glayer, rrd) == 172, "rrd");

/* exl3.glinear's one parameter (GArgs) */
typedef struct {
    tf_ds_exl3_glayer l[TF_DS_EXL3_GMAX];
    int32_t n;
    int32_t M;
    int32_t discard;
    int32_t pad0;
} tf_ds_exl3_gargs;
TF_DS_ASSERT(sizeof(tf_ds_exl3_gargs) == 1424, "tf_ds_exl3_gargs size");
TF_DS_ASSERT(offsetof(tf_ds_exl3_gargs, n) == 1408, "n");
TF_DS_ASSERT(offsetof(tf_ds_exl3_gargs, M) == 1412, "M");
TF_DS_ASSERT(offsetof(tf_ds_exl3_gargs, discard) == 1416, "discard");

/* one layer of rot_many (RLayer) */
typedef struct {
    uint64_t x;
    uint64_t suh;
    uint64_t xh;
    int64_t ldx;
    int32_t x_dtype;
    int32_t K;
    int32_t first;
    int32_t pad0;
} tf_ds_exl3_rlayer;
TF_DS_ASSERT(sizeof(tf_ds_exl3_rlayer) == 48, "tf_ds_exl3_rlayer size");
TF_DS_ASSERT(offsetof(tf_ds_exl3_rlayer, x) == 0, "x");
TF_DS_ASSERT(offsetof(tf_ds_exl3_rlayer, suh) == 8, "suh");
TF_DS_ASSERT(offsetof(tf_ds_exl3_rlayer, xh) == 16, "xh");
TF_DS_ASSERT(offsetof(tf_ds_exl3_rlayer, ldx) == 24, "ldx");
TF_DS_ASSERT(offsetof(tf_ds_exl3_rlayer, x_dtype) == 32, "x_dtype");
TF_DS_ASSERT(offsetof(tf_ds_exl3_rlayer, K) == 36, "K");
TF_DS_ASSERT(offsetof(tf_ds_exl3_rlayer, first) == 40, "first");
TF_DS_ASSERT(offsetof(tf_ds_exl3_rlayer, pad0) == 44, "pad0");

/* exl3.rot_many's one parameter (RArgs) */
typedef struct {
    tf_ds_exl3_rlayer l[TF_DS_EXL3_GMAX];
    int32_t n;
    int32_t M;
} tf_ds_exl3_rargs;
TF_DS_ASSERT(sizeof(tf_ds_exl3_rargs) == 392, "tf_ds_exl3_rargs size");
TF_DS_ASSERT(offsetof(tf_ds_exl3_rargs, n) == 384, "n");
TF_DS_ASSERT(offsetof(tf_ds_exl3_rargs, M) == 388, "M");

/* exl3.experts.grouped_cp's epilogue (experts_grouped.cuh DecodeEpi, its defaults: act_mode 1, store_y 1). discard bit 0:
 * CUDA's L2 discard (no AMD counterpart); bit 1: the trellises in strips [nt / 8, kt, 8] (weights.zig Experts.strips),
 * else the checkpoint layout [kt, nt]. grouped_cp_fused takes it with ready, ready_cnt and epoch set (its down tasks
 * wait on their place's gate / up). */
typedef struct {
    uint64_t pick;
    int32_t E;
    int32_t pad0;
    uint64_t svh_g;
    uint64_t svh_u;
    uint64_t suh_d;
    uint64_t xd;
    float limit;
    int32_t act_mode;
    uint64_t svh_d;
    uint64_t y;
    uint64_t wts;
    uint64_t add;
    uint64_t out;
    int32_t store_y;
    int32_t pad1;
    uint64_t cnt;
    uint64_t ready;
    uint64_t ready_cnt;
    uint64_t epoch;
    int32_t discard;
    int32_t pad2;
} tf_ds_exl3_decode_epi;
TF_DS_ASSERT(sizeof(tf_ds_exl3_decode_epi) == 144, "tf_ds_exl3_decode_epi size");
TF_DS_ASSERT(offsetof(tf_ds_exl3_decode_epi, pick) == 0, "pick");
TF_DS_ASSERT(offsetof(tf_ds_exl3_decode_epi, E) == 8, "E");
TF_DS_ASSERT(offsetof(tf_ds_exl3_decode_epi, pad0) == 12, "pad0");
TF_DS_ASSERT(offsetof(tf_ds_exl3_decode_epi, svh_g) == 16, "svh_g");
TF_DS_ASSERT(offsetof(tf_ds_exl3_decode_epi, svh_u) == 24, "svh_u");
TF_DS_ASSERT(offsetof(tf_ds_exl3_decode_epi, suh_d) == 32, "suh_d");
TF_DS_ASSERT(offsetof(tf_ds_exl3_decode_epi, xd) == 40, "xd");
TF_DS_ASSERT(offsetof(tf_ds_exl3_decode_epi, limit) == 48, "limit");
TF_DS_ASSERT(offsetof(tf_ds_exl3_decode_epi, act_mode) == 52, "act_mode");
TF_DS_ASSERT(offsetof(tf_ds_exl3_decode_epi, svh_d) == 56, "svh_d");
TF_DS_ASSERT(offsetof(tf_ds_exl3_decode_epi, y) == 64, "y");
TF_DS_ASSERT(offsetof(tf_ds_exl3_decode_epi, wts) == 72, "wts");
TF_DS_ASSERT(offsetof(tf_ds_exl3_decode_epi, add) == 80, "add");
TF_DS_ASSERT(offsetof(tf_ds_exl3_decode_epi, out) == 88, "out");
TF_DS_ASSERT(offsetof(tf_ds_exl3_decode_epi, store_y) == 96, "store_y");
TF_DS_ASSERT(offsetof(tf_ds_exl3_decode_epi, pad1) == 100, "pad1");
TF_DS_ASSERT(offsetof(tf_ds_exl3_decode_epi, cnt) == 104, "cnt");
TF_DS_ASSERT(offsetof(tf_ds_exl3_decode_epi, ready) == 112, "ready");
TF_DS_ASSERT(offsetof(tf_ds_exl3_decode_epi, ready_cnt) == 120, "ready_cnt");
TF_DS_ASSERT(offsetof(tf_ds_exl3_decode_epi, epoch) == 128, "epoch");
TF_DS_ASSERT(offsetof(tf_ds_exl3_decode_epi, discard) == 136, "discard");
TF_DS_ASSERT(offsetof(tf_ds_exl3_decode_epi, pad2) == 140, "pad2");

/* exl3.pf_experts.* (w-pf's prompt experts, exl3_pf.hip; exl3_experts.zig PfArgs and pfPlan; w-pf's TfDsExl3PfMoeArgs):
 * the experts of one prompt chunk, the shared expert the table's last. Tables as weights.zig Experts: pointer tables
 * int64 [E] to checkpoint-layout trellises, K2 tables int32 [E] (gate's equal up's), suh_g, suh_u [E, d], svh_g,
 * svh_u, suh_d [E, i], svh_d [E, d] fp16 stacked; x [r, ldx] (x_fmt bit 0: 0 fp16, 1 bf16; bit 1: the trellises in
 * strips [nt / 8, kt, 8], weights.zig Experts.strips, else [kt, nt]); ids int32, wts fp32 [r, slots];
 * scratch xg, xu fp16 [r * slots, d], xd fp16 [r * slots, i], z fp32 [r * slots, d], order int32 [r * slots], jobs
 * int32 [3 * maxjobs], meta int32 [2 * 1025]; out fp32 [r, ldo] = (out if accumulate, else 0) then the fma chain over
 * each row's slots in slot order of wts * the slot's output. A gu / down kernel (_k<K2>) runs the jobs of the experts
 * whose gate (down) K2 is its own. */
typedef struct {
    uint64_t gate_ptr, up_ptr, down_ptr;
    uint64_t gate_k2, up_k2, down_k2;
    uint64_t suh_g, suh_u, svh_g, svh_u, suh_d, svh_d;
    uint64_t x, ids, wts;
    uint64_t xg, xu, xd, z, order, jobs, meta;
    uint64_t out;
    uint32_t r, slots, e, d, i, ldx, ldo, maxjobs, nmax, accumulate;
    float limit;
    uint32_t x_fmt;
} tf_ds_exl3_pf_args;
TF_DS_ASSERT(sizeof(tf_ds_exl3_pf_args) == 232, "tf_ds_exl3_pf_args size");
TF_DS_ASSERT(offsetof(tf_ds_exl3_pf_args, gate_k2) == 24, "gate_k2");
TF_DS_ASSERT(offsetof(tf_ds_exl3_pf_args, out) == 176, "out");
TF_DS_ASSERT(offsetof(tf_ds_exl3_pf_args, r) == 184, "r");
TF_DS_ASSERT(offsetof(tf_ds_exl3_pf_args, accumulate) == 220, "accumulate");
TF_DS_ASSERT(offsetof(tf_ds_exl3_pf_args, limit) == 224, "limit");
TF_DS_ASSERT(offsetof(tf_ds_exl3_pf_args, x_fmt) == 228, "x_fmt");


/* w-tri: sparse attention with a sink (aux_attn.hip, tf_ds_aux_sparse_attn_h32_d512). Device addresses: q bf16
 * [rows, 32, 512]; wsrc bf16 window rows; wlo int64 [1] (a linear window's first position); comp bf16 [N, 512] or
 * FP4 codes u8 [N, 256] with csc E4M3 scales u8 [N, 32]; idx int64 [rows, n_idx] (-1 none); pos int64 [rows]; pm, pl,
 * po fp32: the split partials in the layout of the Triton _sparse_attn_part (merged by the Triton merge kernels), or
 * out bf16 [rows, 32, 512] (one pass); sink fp32 [32]; rbase / cbase int64 [rows] (per-row ring / compressed bases).
 * flags: 1 ring, 2 compressed keys, 4 packed FP4, 8 one pass, 16 per-row bases. Grid (rows, 1, splits), block 256. */
typedef struct {
    uint64_t q, wsrc, wlo, comp, csc, idx, pos, pm, pl, po, sink, out, rbase, cbase;
    int32_t ring_size, n_idx, rows, heads;
    int32_t win, splits, flags, pad0;
    float scale;
    int32_t pad1;
} tf_ds_aux_attn_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_attn_args) == 152, "tf_ds_aux_attn_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, q) == 0, "q");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, wsrc) == 8, "wsrc");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, wlo) == 16, "wlo");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, comp) == 24, "comp");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, csc) == 32, "csc");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, idx) == 40, "idx");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, pos) == 48, "pos");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, pm) == 56, "pm");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, pl) == 64, "pl");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, po) == 72, "po");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, sink) == 80, "sink");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, out) == 88, "out");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, rbase) == 96, "rbase");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, cbase) == 104, "cbase");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, ring_size) == 112, "ring_size");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, n_idx) == 116, "n_idx");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, rows) == 120, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, heads) == 124, "heads");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, win) == 128, "win");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, splits) == 132, "splits");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, flags) == 136, "flags");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, pad0) == 140, "pad0");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, scale) == 144, "scale");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, pad1) == 148, "pad1");

/* w-tri: the indexer's scores of a prompt chunk (aux_index.hip, tf_ds_aux_index_rows_h32_d128). Device addresses: q
 * bf16 [rows, 32, 128]; k FP4 codes u8 [>= n, 64] with ks E8M0 scales u8 [>= n, 4]; w bf16 [rows, 32]; vis int64
 * [rows]; out fp32 [rows, n] scores or (flags bit 0) int64 keys; tmax int64 [rows, nt] (flags bit 1, with keys), nt =
 * ceil(n / 64). Grid (ceil(rows / 8), splits, 1), block 256: grid y splits the key tiles into consecutive ranges
 * (any count; about 240 workgroups in all fill the GPU). */
typedef struct {
    uint64_t q, k, ks, w, vis, out, tmax;
    int32_t rows, n, nt, flags;
} tf_ds_aux_index_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_index_args) == 72, "tf_ds_aux_index_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, q) == 0, "q");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, k) == 8, "k");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, ks) == 16, "ks");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, w) == 24, "w");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, vis) == 32, "vis");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, out) == 40, "out");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, tmax) == 48, "tmax");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, rows) == 56, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, n) == 60, "n");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, nt) == 64, "nt");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, flags) == 68, "flags");

/* w-tri: the decode indexer's scores/keys/tile maxima/candidate masks (aux_index_dec.hip,
 * tf_ds_aux_index_dec_h32_d128) and the candidate-block keys (tf_ds_aux_index_dec_cand_h32_d128).
 * Device addresses:
 *   q    bf16 [rows, 32, 128]
 *   k    FP4 codes u8 [pool_rows, 64]   (byte j = element j and element j+64; E8M0 scale per 32 elements)
 *   ks   E8M0 scales u8 [pool_rows, 4]
 *   w    bf16 [rows, 32]
 *   vis  int64 [rows]  (visible key count per row)
 *   base int64 [rows]  (each row's first pool row; read when flags bit 5)
 *   out  fp32 [rows, n] (scores) or int64 [rows, n] (keys) in score/keys modes;
 *        int64 [rows, nout] keys in CBLK mode
 *   tmax int64 [rows, nt] (flags bit 1, with keys; nt = ceil(n/64)); unused in CBLK mode
 *   cand u8 block mask [rows, >= cs bytes] (flags bit 2; CAND[r*cs + t/8], row stride cs bytes)
 *   cblk int32 [rows, >= cbs] block ids, -1 none (flags bit 4; row stride cbs elements)
 * Scalars:
 *   rows  1..16 (one wave per row, RT=8 rows per 256-thread workgroup)
 *   n     pool scan width in keys (score/keys modes; in CBLK mode the pool's visible-key bound)
 *   nt    tile count for the mode: ceil(n/64) in score/keys modes, ceil(nout/64) in CBLK mode
 *   flags bit 0 KEYS (int64 keys instead of fp32 scores), bit 1 TMAX (tile maxima; implies KEYS),
 *         bit 2 CAND (candidate mask at cand, stride cs bytes), bit 3 DEAD_PAD (with TMAX: dead tiles
 *         leave out untouched and write INT64_MIN maxima), bit 4 CBLK (candidate-block mode: output
 *         [rows, nout] keys, nout = nblk*cb), bit 5 HAS_BASE (base [rows] is read; clear: base 0).
 *         bits 6-7 reserved, must be zero. bits 8..15 FMA_SIDE mask: bit 8+e selects the deployed Triton
 *         epilogue side for WMMA accumulator element e (key positions t mod 16 in {2e, 2e+1}): 0 = lo-fma
 *         v_mul_f32(relu_hi, w_hi) + v_fmac_f32(relu_lo, w_lo, p), 1 = hi-fma v_mul_f32(relu_lo, w_lo) +
 *         v_fmac_f32(relu_hi, w_hi, p). bits 16..31 reserved, must be zero. The Order B comparison build
 *         ignores bits 8..15.
 *   cs    cand row stride in bytes (u8 block mask per block; 0 without CAND)
 *   cb    candidate block size; kernel supports 8 only (dispatch passes 8 and falls back otherwise)
 *   cbs   cblk row stride in int32 elements (CBLK only)
 *   nout  CBLK output width in slots = nblk * cb (CBLK only; slots j >= nout untouched)
 * Grid (ceil(rows/8), splits, 1), block 256; grid y splits the mode's nt tiles into consecutive ranges
 * (per = ceil(nt/gridDim.y); blockIdx.y*per .. min(+per, nt); about 240 workgroups in all).
 */
typedef struct {
    uint64_t q, k, ks, w, vis, base, out, tmax, cand, cblk;
    int32_t rows, n, nt, flags, cs, cb, cbs, nout;
} tf_ds_aux_index_dec_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_index_dec_args) == 112, "tf_ds_aux_index_dec_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, q) == 0, "q");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, k) == 8, "k");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, ks) == 16, "ks");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, w) == 24, "w");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, vis) == 32, "vis");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, base) == 40, "base");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, out) == 48, "out");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, tmax) == 56, "tmax");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, cand) == 64, "cand");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, cblk) == 72, "cblk");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, rows) == 80, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, n) == 84, "n");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, nt) == 88, "nt");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, flags) == 92, "flags");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, cs) == 96, "cs");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, cb) == 100, "cb");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, cbs) == 104, "cbs");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, nout) == 108, "nout");

/* w-tri: the mHC posted streams and mixes of a prompt chunk (aux_hc.hip, tf_ds_aux_hc_mix_pf_d5120). Device addresses:
 * x bf16 [rows, 4, 5120]; xo bf16 [rows, 4, 5120] (flags bit 0, posted); g fp32 [world, rows, 5120], rank q at
 * g + q rs elements; post fp32 [rows, 4]; comb fp32 [rows, 4, 4]; fn fp32 [24, 20480]; part fp32 [rows, 40, 32]
 * (slots 0..24 written); pre_in fp32 [rows, 4] and out bf16 [rows, 5120] (flags bit 1, MALL-hot pre-collapse cc).
 * world 1 or 2. Grid (10 ceil(rows / 32), 1, 1), block 256. */
typedef struct {
    uint64_t x, xo, g, post, comb, fn, part;
    int64_t rs;
    int32_t rows, world, flags, pad0;
    uint64_t pre_in, out;
} tf_ds_aux_hc_mix_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_hc_mix_args) == 96, "tf_ds_aux_hc_mix_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_args, x) == 0 && offsetof(tf_ds_aux_hc_mix_args, xo) == 8, "hcm0");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_args, g) == 16 && offsetof(tf_ds_aux_hc_mix_args, post) == 24, "hcm1");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_args, comb) == 32 && offsetof(tf_ds_aux_hc_mix_args, fn) == 40, "hcm2");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_args, part) == 48 && offsetof(tf_ds_aux_hc_mix_args, rs) == 56, "hcm3");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_args, rows) == 64 && offsetof(tf_ds_aux_hc_mix_args, world) == 68, "hcm4");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_args, flags) == 72 && offsetof(tf_ds_aux_hc_mix_args, pad0) == 76, "hcm5");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_args, pre_in) == 80 && offsetof(tf_ds_aux_hc_mix_args, out) == 88, "hcm6");

/* w-link: tcp_proxy's mapped coherent slab header (coll.hip; tcp_proxy.zig Shared/Slot). One slot per gather in flight:
 * ready/done/consumed are generations (the gather's sequence number), bytes and site describe the gather for the host
 * proxy thread. seq counts staged gathers (the stage kernel's last block advances it); staged/collected count the
 * blocks of the stage/collect in flight; abort non-zero ends every device wait. At most 16 slots. */
typedef struct {
    uint64_t ready, done, consumed, bytes, site, pad[3];
} tf_ds_coll_slot;
TF_DS_ASSERT(sizeof(tf_ds_coll_slot) == 64, "tf_ds_coll_slot size");
TF_DS_ASSERT(offsetof(tf_ds_coll_slot, ready) == 0, "ready");
TF_DS_ASSERT(offsetof(tf_ds_coll_slot, done) == 8, "done");
TF_DS_ASSERT(offsetof(tf_ds_coll_slot, consumed) == 16, "consumed");
TF_DS_ASSERT(offsetof(tf_ds_coll_slot, bytes) == 24, "bytes");
TF_DS_ASSERT(offsetof(tf_ds_coll_slot, site) == 32, "site");
TF_DS_ASSERT(offsetof(tf_ds_coll_slot, pad) == 40, "pad");

#define TF_DS_COLL_MAX_SLOTS 16
typedef struct {
    uint32_t abort, pad0;
    uint64_t seq;
    uint32_t staged, collected;
    uint64_t pad1[5];
    tf_ds_coll_slot slot[TF_DS_COLL_MAX_SLOTS];
} tf_ds_coll_shared;
TF_DS_ASSERT(sizeof(tf_ds_coll_shared) == 64 + TF_DS_COLL_MAX_SLOTS * 64, "tf_ds_coll_shared size");
TF_DS_ASSERT(offsetof(tf_ds_coll_shared, abort) == 0, "abort");
TF_DS_ASSERT(offsetof(tf_ds_coll_shared, pad0) == 4, "pad0");
TF_DS_ASSERT(offsetof(tf_ds_coll_shared, seq) == 8, "seq");
TF_DS_ASSERT(offsetof(tf_ds_coll_shared, staged) == 16, "staged");
TF_DS_ASSERT(offsetof(tf_ds_coll_shared, collected) == 20, "collected");
TF_DS_ASSERT(offsetof(tf_ds_coll_shared, pad1) == 24, "pad1");
TF_DS_ASSERT(offsetof(tf_ds_coll_shared, slot) == 64, "slot");

/* w-tri: the MoE router gate's logits of a prompt chunk (aux_gate.hip, tf_ds_aux_gate_logits_d5120). Device addresses:
 * x bf16 [rows, 5120]; w fp16 [ne, 5120] (the weight as stored); out fp32 [rows, ne] = x . w^T; flags 0. Two builds:
 * tf_ds_aux_gate_logits_d5120 for ne a multiple of 128 (384 routed experts, the drafter's 128): grid (ceil(rows / 64),
 * ne / 128, 1), block 256; tf_ds_aux_gate_logits_n32_d5120 for ne = 32 (the indexer's weights_proj): grid
 * (ceil(rows / 32), 1, 1), block 128. */
typedef struct {
    uint64_t x, w, out;
    int32_t rows, ne, flags, pad0;
} tf_ds_aux_gate_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_gate_args) == 40, "tf_ds_aux_gate_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_gate_args, x) == 0, "x");
TF_DS_ASSERT(offsetof(tf_ds_aux_gate_args, w) == 8, "w");
TF_DS_ASSERT(offsetof(tf_ds_aux_gate_args, out) == 16, "out");
TF_DS_ASSERT(offsetof(tf_ds_aux_gate_args, rows) == 24, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_gate_args, ne) == 28, "ne");
TF_DS_ASSERT(offsetof(tf_ds_aux_gate_args, flags) == 32, "flags");
TF_DS_ASSERT(offsetof(tf_ds_aux_gate_args, pad0) == 36, "pad0");

/* w-tri: the attention heads' RoPE (aux_rope.hip, tf_ds_aux_rope_heads), _rope_heads' bits. Device addresses: x bf16
 * [rows, h, hd] (rotated in place: the last rd dims of each head as pairs); cos, sin fp32 [positions, rd / 2]; pos
 * int64 [rows]. rd a multiple of 8 (64); flags bit 0: inverse. Grid (ceil(rows h rd / 8 / 256), 1, 1), block 256. */
typedef struct {
    uint64_t x, cos, sin, pos;
    int32_t rows, h, hd, rd, flags, pad0;
} tf_ds_aux_rope_heads_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_rope_heads_args) == 56, "tf_ds_aux_rope_heads_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_heads_args, x) == 0, "x");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_heads_args, cos) == 8, "cos");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_heads_args, sin) == 16, "sin");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_heads_args, pos) == 24, "pos");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_heads_args, rows) == 32, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_heads_args, h) == 36, "h");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_heads_args, hd) == 40, "hd");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_heads_args, rd) == 44, "rd");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_heads_args, flags) == 48, "flags");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_heads_args, pad0) == 52, "pad0");

/* exl3.l2_prefetch's first parameter (ops.zig Prefetch, the CUDA kernel's TfDsPrefetch): up to 16 device ranges, each
 * its first byte and length; the kernel's other two parameters are int64 delay_ns and wave_ns. mode (padding to CUDA) is
 * the HIP touch flavour: exl3.hip's, ops.zig Prefetch.mode, round.zig TF_DS_L2_PREFETCH_MODE. */
typedef struct {
    uint64_t ptr[16];
    uint64_t bytes[16];
    int32_t n;
    int32_t mode;
} tf_ds_prefetch;
TF_DS_ASSERT(sizeof(tf_ds_prefetch) == 264, "tf_ds_prefetch size");
TF_DS_ASSERT(offsetof(tf_ds_prefetch, ptr) == 0, "ptr");
TF_DS_ASSERT(offsetof(tf_ds_prefetch, bytes) == 128, "bytes");
TF_DS_ASSERT(offsetof(tf_ds_prefetch, n) == 256, "n");
TF_DS_ASSERT(offsetof(tf_ds_prefetch, mode) == 260, "mode");

// tf_ds_markov_key (aux_markov.hip): a row's sampling seed, its first draft's position and 1 / its draft temperature
typedef struct {
    uint64_t seed, position;
    float inv_t;
    uint32_t pad0;
} tf_ds_markov_key;
TF_DS_ASSERT(sizeof(tf_ds_markov_key) == 24, "tf_ds_markov_key size");
TF_DS_ASSERT(offsetof(tf_ds_markov_key, seed) == 0, "seed");
TF_DS_ASSERT(offsetof(tf_ds_markov_key, position) == 8, "position");
TF_DS_ASSERT(offsetof(tf_ds_markov_key, inv_t) == 16, "inv_t");
TF_DS_ASSERT(offsetof(tf_ds_markov_key, pad0) == 20, "pad0");

// tf_ds_aux_markov_race_args: the buffers and strides of tri_aux.MarkovRaceArgs; grid (n_rows, 1, 1), block 1024
typedef struct {
    uint64_t lg, tok, slot, cache, stage, keys, send;
    int64_t l_row, t_stride, c_row, s_row;
    int32_t n_rows, n_cols, id0, step;
} tf_ds_aux_markov_race_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_markov_race_args) == 104, "tf_ds_aux_markov_race_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, lg) == 0, "lg");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, tok) == 8, "tok");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, slot) == 16, "slot");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, cache) == 24, "cache");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, stage) == 32, "stage");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, keys) == 40, "keys");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, send) == 48, "send");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, l_row) == 56, "l_row");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, t_stride) == 64, "t_stride");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, c_row) == 72, "c_row");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, s_row) == 80, "s_row");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, n_rows) == 88, "n_rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, n_cols) == 92, "n_cols");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, id0) == 96, "id0");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, step) == 100, "step");

// aux.markov_race_part and _finish: tri_aux.MarkovRacePartsArgs; pv / pi [n_rows, n_part] hold the tiles' bests
typedef struct {
    tf_ds_aux_markov_race_args a;
    uint64_t pv, pi;
    int32_t n_part, pad0;
} tf_ds_aux_markov_race_parts_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_markov_race_parts_args) == 128, "tf_ds_aux_markov_race_parts_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_parts_args, a) == 0, "a");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_parts_args, pv) == 104, "pv");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_parts_args, pi) == 112, "pi");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_parts_args, n_part) == 120, "n_part");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_parts_args, pad0) == 124, "pad0");

// aux.markov_race_part_top2 and _finish_top2: tri_aux.MarkovRaceTop2Args; pr [n_rows, n_part] holds the tiles' runner-ups
typedef struct {
    tf_ds_aux_markov_race_parts_args p;
    uint64_t pr;
} tf_ds_aux_markov_race_top2_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_markov_race_top2_args) == 136, "tf_ds_aux_markov_race_top2_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_top2_args, pr) == 128, "pr");

// aux.markov_margin: tri_aux.MarkovMarginArgs; g fp32 [world, n_rows, 4], out fp32 [n_rows] a row every o_stride
typedef struct {
    uint64_t g, out;
    int64_t o_stride;
    int32_t n_rows, world;
} tf_ds_aux_markov_margin_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_markov_margin_args) == 32, "tf_ds_aux_markov_margin_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_margin_args, out) == 8, "out");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_margin_args, o_stride) == 16, "o_stride");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_margin_args, n_rows) == 24, "n_rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_margin_args, world) == 28, "world");

// aux.draft_conf (aux_conf.hip): tri_aux.DraftConfArgs; grid (ceil(n_rows / 32), 1, 1), block 32; the kernel is built for
// rows of D + RANK values
#define TF_DS_AUX_DRAFT_CONF_D 5120
#define TF_DS_AUX_DRAFT_CONF_RANK 256
typedef struct {
    uint64_t xc, emb, tok, w, out, invalid;
    int32_t n_rows, steps, block, vocab;
} tf_ds_aux_draft_conf_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_draft_conf_args) == 64, "tf_ds_aux_draft_conf_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_draft_conf_args, xc) == 0, "xc");
TF_DS_ASSERT(offsetof(tf_ds_aux_draft_conf_args, emb) == 8, "emb");
TF_DS_ASSERT(offsetof(tf_ds_aux_draft_conf_args, tok) == 16, "tok");
TF_DS_ASSERT(offsetof(tf_ds_aux_draft_conf_args, w) == 24, "w");
TF_DS_ASSERT(offsetof(tf_ds_aux_draft_conf_args, out) == 32, "out");
TF_DS_ASSERT(offsetof(tf_ds_aux_draft_conf_args, invalid) == 40, "invalid");
TF_DS_ASSERT(offsetof(tf_ds_aux_draft_conf_args, n_rows) == 48, "n_rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_draft_conf_args, steps) == 52, "steps");
TF_DS_ASSERT(offsetof(tf_ds_aux_draft_conf_args, block) == 56, "block");
TF_DS_ASSERT(offsetof(tf_ds_aux_draft_conf_args, vocab) == 60, "vocab");

// The drafter's head and Markov step on a list of tokens (aux_short.hip, TF_DS_DRAFT_VOCAB; short_vocab.zig). The int8
// copy of the head: rows of TF_DS_SHORT_ROW bytes, int8 [D] then an fp16 scale a TF_DS_SHORT_GROUP of them.
#define TF_DS_SHORT_D 5120
#define TF_DS_SHORT_GROUP 64
#define TF_DS_SHORT_RANK 256
#define TF_DS_SHORT_ROW 5280
#define TF_DS_SHORT_ROOM 4096
// a pass's list on this rank: the copy's rows 0 .. base - 1, then rows[0 .. extra - 1]
typedef struct {
    int32_t base, extra, pad0, pad1;
    int32_t rows[TF_DS_SHORT_ROOM];
} tf_ds_short_list;
TF_DS_ASSERT(sizeof(tf_ds_short_list) == 16400, "tf_ds_short_list size");
TF_DS_ASSERT(offsetof(tf_ds_short_list, rows) == 16, "rows");

// aux.short_copy: tri_aux.ShortCopyArgs; grid (ceil(rows / 256), 1, 1), block 256
typedef struct {
    uint64_t g, ids, w;
    int32_t group, rows, half, pad0;
} tf_ds_aux_short_copy_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_short_copy_args) == 40, "tf_ds_aux_short_copy_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_short_copy_args, w) == 16 && offsetof(tf_ds_aux_short_copy_args, group) == 24, "sc0");
TF_DS_ASSERT(offsetof(tf_ds_aux_short_copy_args, rows) == 28 && offsetof(tf_ds_aux_short_copy_args, half) == 32, "sc1");

// aux.short_x: tri_aux.ShortXArgs; grid (n_rows, 1, 1), block 96
typedef struct {
    uint64_t x, q, qs;
    int32_t n_rows, pad0;
} tf_ds_aux_short_x_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_short_x_args) == 32, "tf_ds_aux_short_x_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_short_x_args, qs) == 16 && offsetof(tf_ds_aux_short_x_args, n_rows) == 24, "sx0");

// aux.short_head5 and _head10: tri_aux.ShortHeadArgs; grid (ceil(the longest list / 32), 1, 1), block 256
typedef struct {
    uint64_t list, w, x, xs, out;
    int64_t o_row;
} tf_ds_aux_short_head_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_short_head_args) == 48, "tf_ds_aux_short_head_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_short_head_args, xs) == 24 && offsetof(tf_ds_aux_short_head_args, o_row) == 40, "sh0");

// aux.short_race_part: tri_aux.ShortRaceArgs; grid (n_part, n_rows, 1), block 256
typedef struct {
    uint64_t lg, tok, keys, head, emb, list, ids, pv, pi, pr;
    int64_t l_row, t_stride;
    int32_t n_rows, n_part, step, pad0;
} tf_ds_aux_short_race_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_short_race_args) == 112, "tf_ds_aux_short_race_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_short_race_args, head) == 24 && offsetof(tf_ds_aux_short_race_args, ids) == 48, "sr0");
TF_DS_ASSERT(offsetof(tf_ds_aux_short_race_args, l_row) == 80 && offsetof(tf_ds_aux_short_race_args, n_rows) == 96, "sr1");
TF_DS_ASSERT(offsetof(tf_ds_aux_short_race_args, step) == 104, "sr2");

/* exl3.rot_in_batch and exl3.gemm_batch (exl3.hip, exl3_prefill.zig): up to 4 prompt-chunk dense linears per launch. */
#define TF_DS_EXL3_PBATCH_MAX 4

typedef struct {
    uint64_t x;
    uint64_t suh;
    uint64_t xh;
    int64_t ldx;
    int32_t x_dtype;
    int32_t k;
    int32_t first_blk;
    int32_t n_blks;
} tf_ds_exl3_prot_item;
TF_DS_ASSERT(sizeof(tf_ds_exl3_prot_item) == 48, "tf_ds_exl3_prot_item size");
TF_DS_ASSERT(offsetof(tf_ds_exl3_prot_item, x) == 0, "prot x");
TF_DS_ASSERT(offsetof(tf_ds_exl3_prot_item, suh) == 8, "prot suh");
TF_DS_ASSERT(offsetof(tf_ds_exl3_prot_item, xh) == 16, "prot xh");
TF_DS_ASSERT(offsetof(tf_ds_exl3_prot_item, ldx) == 24, "prot ldx");
TF_DS_ASSERT(offsetof(tf_ds_exl3_prot_item, x_dtype) == 32, "prot x_dtype");
TF_DS_ASSERT(offsetof(tf_ds_exl3_prot_item, k) == 36, "prot k");
TF_DS_ASSERT(offsetof(tf_ds_exl3_prot_item, first_blk) == 40, "prot first_blk");
TF_DS_ASSERT(offsetof(tf_ds_exl3_prot_item, n_blks) == 44, "prot n_blks");

typedef struct {
    int32_t n;
    int32_t m;
    int32_t shared_x;
    int32_t pad0;
    tf_ds_exl3_prot_item l[TF_DS_EXL3_PBATCH_MAX];
} tf_ds_exl3_prot_args;
TF_DS_ASSERT(sizeof(tf_ds_exl3_prot_args) == 208, "tf_ds_exl3_prot_args size");
TF_DS_ASSERT(offsetof(tf_ds_exl3_prot_args, n) == 0, "prot_args n");
TF_DS_ASSERT(offsetof(tf_ds_exl3_prot_args, m) == 4, "prot_args m");
TF_DS_ASSERT(offsetof(tf_ds_exl3_prot_args, shared_x) == 8, "prot_args shared_x");
TF_DS_ASSERT(offsetof(tf_ds_exl3_prot_args, l) == 16, "prot_args l");

typedef struct {
    uint64_t xh;
    uint64_t words;
    int64_t stride_k;
    int64_t stride_nb;
    uint64_t svh;
    uint64_t out;
    int64_t o_stride;
    int32_t k;
    int32_t n;
    int32_t out_f32;
    int32_t first_wg;
} tf_ds_exl3_pgemm_item;
TF_DS_ASSERT(sizeof(tf_ds_exl3_pgemm_item) == 72, "tf_ds_exl3_pgemm_item size");
TF_DS_ASSERT(offsetof(tf_ds_exl3_pgemm_item, xh) == 0, "pgemm xh");
TF_DS_ASSERT(offsetof(tf_ds_exl3_pgemm_item, words) == 8, "pgemm words");
TF_DS_ASSERT(offsetof(tf_ds_exl3_pgemm_item, stride_k) == 16, "pgemm stride_k");
TF_DS_ASSERT(offsetof(tf_ds_exl3_pgemm_item, stride_nb) == 24, "pgemm stride_nb");
TF_DS_ASSERT(offsetof(tf_ds_exl3_pgemm_item, svh) == 32, "pgemm svh");
TF_DS_ASSERT(offsetof(tf_ds_exl3_pgemm_item, out) == 40, "pgemm out");
TF_DS_ASSERT(offsetof(tf_ds_exl3_pgemm_item, o_stride) == 48, "pgemm o_stride");
TF_DS_ASSERT(offsetof(tf_ds_exl3_pgemm_item, k) == 56, "pgemm k");
TF_DS_ASSERT(offsetof(tf_ds_exl3_pgemm_item, n) == 60, "pgemm n");
TF_DS_ASSERT(offsetof(tf_ds_exl3_pgemm_item, out_f32) == 64, "pgemm out_f32");
TF_DS_ASSERT(offsetof(tf_ds_exl3_pgemm_item, first_wg) == 68, "pgemm first_wg");

typedef struct {
    int32_t n;
    int32_t m;
    tf_ds_exl3_pgemm_item l[TF_DS_EXL3_PBATCH_MAX];
} tf_ds_exl3_pgemm_args;
TF_DS_ASSERT(sizeof(tf_ds_exl3_pgemm_args) == 296, "tf_ds_exl3_pgemm_args size");
TF_DS_ASSERT(offsetof(tf_ds_exl3_pgemm_args, n) == 0, "pgemm_args n");
TF_DS_ASSERT(offsetof(tf_ds_exl3_pgemm_args, m) == 4, "pgemm_args m");
TF_DS_ASSERT(offsetof(tf_ds_exl3_pgemm_args, l) == 8, "pgemm_args l");

// Native 0-ULP HIP _hc_finish (aux_hc.hip, tf_ds_aux_hc_finish_d5120): grid (rows, 1, 1), block 256; flags bit 0: cc in out.
typedef struct {
    uint64_t x, part, base, scale, pre_in, nw, out, pre_out, post, comb;
    float eps, hc_eps;
    int32_t rows, iters, flags, pad0;
} tf_ds_aux_hc_finish_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_hc_finish_args) == 104, "tf_ds_aux_hc_finish_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, x) == 0 && offsetof(tf_ds_aux_hc_finish_args, part) == 8, "hcf0");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, base) == 16 && offsetof(tf_ds_aux_hc_finish_args, scale) == 24, "hcf1");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, pre_in) == 32 && offsetof(tf_ds_aux_hc_finish_args, nw) == 40, "hcf2");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, out) == 48 && offsetof(tf_ds_aux_hc_finish_args, pre_out) == 56, "hcf3");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, post) == 64 && offsetof(tf_ds_aux_hc_finish_args, comb) == 72, "hcf4");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, eps) == 80 && offsetof(tf_ds_aux_hc_finish_args, hc_eps) == 84, "hcf5");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, rows) == 88 && offsetof(tf_ds_aux_hc_finish_args, iters) == 92, "hcf6");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, flags) == 96 && offsetof(tf_ds_aux_hc_finish_args, pad0) == 100, "hcf7");

// Native 0-ULP row-tiled HIP _hc_partial (aux_hc.hip, tf_ds_aux_hc_partial_d5120): grid (40*ceil(rows/32),1,1), 256.
typedef struct {
    uint64_t x, fn, part;
    int32_t rows, pad0;
} tf_ds_aux_hc_partial_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_hc_partial_args) == 32, "tf_ds_aux_hc_partial_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_partial_args, x) == 0 && offsetof(tf_ds_aux_hc_partial_args, fn) == 8, "hcp0");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_partial_args, part) == 16 && offsetof(tf_ds_aux_hc_partial_args, rows) == 24, "hcp1");

// Fused tile-gather + topk_i64 + finish (aux.hip, tf_ds_aux_topk_i64_tiles): grid (rows, 1, 1), block 1024.
typedef struct {
    uint64_t keys, tpos, vis, out;
    int64_t ks;
    int32_t rows, n, k, pad0;
} tf_ds_aux_topk_tiles_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_topk_tiles_args) == 56, "tf_ds_aux_topk_tiles_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_topk_tiles_args, keys) == 0 && offsetof(tf_ds_aux_topk_tiles_args, tpos) == 8, "tkt0");
TF_DS_ASSERT(offsetof(tf_ds_aux_topk_tiles_args, vis) == 16 && offsetof(tf_ds_aux_topk_tiles_args, out) == 24, "tkt1");
TF_DS_ASSERT(offsetof(tf_ds_aux_topk_tiles_args, ks) == 32 && offsetof(tf_ds_aux_topk_tiles_args, rows) == 40, "tkt2");
TF_DS_ASSERT(offsetof(tf_ds_aux_topk_tiles_args, n) == 44 && offsetof(tf_ds_aux_topk_tiles_args, k) == 48, "tkt3");

// Two ranks' best keys of a row's halves into the row's ids (aux_keysplit.hip, tf_ds_aux_topk_merge): grid (rows, 1, 1), block
// 1024. lo, hi int64 [rows, k], cut, vis int64 [rows], out int64 [rows, k]. (tf_ds_aux_topk_keys_tiles, a rank's best keys,
// takes tf_ds_aux_topk_tiles_args: out holds keys, vis is not read.)
typedef struct {
    uint64_t lo, hi, cut, vis, out;
    int32_t rows, k;
} tf_ds_aux_topk_merge_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_topk_merge_args) == 48, "tf_ds_aux_topk_merge_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_topk_merge_args, lo) == 0 && offsetof(tf_ds_aux_topk_merge_args, hi) == 8, "tkm0");
TF_DS_ASSERT(offsetof(tf_ds_aux_topk_merge_args, cut) == 16 && offsetof(tf_ds_aux_topk_merge_args, vis) == 24, "tkm1");
TF_DS_ASSERT(offsetof(tf_ds_aux_topk_merge_args, out) == 32 && offsetof(tf_ds_aux_topk_merge_args, rows) == 40, "tkm2");
TF_DS_ASSERT(offsetof(tf_ds_aux_topk_merge_args, k) == 44, "tkm3");

#endif
