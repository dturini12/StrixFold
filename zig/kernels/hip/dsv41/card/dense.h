/* The dense EXL3 linears of a decode round (1-16 rows) on the CUDA card: argument structs, plans and launch geometry of
 * dsv41_card/dense.cu. Plain C99 / C++ / CUDA, no torch; host and device code both include it.
 *
 * The argument structs ARE the HIP kit's (../../hip/dsv41/abi.h): tf_ds_exl3_rargs for the input rotation,
 * tf_ds_exl3_gargs for the linears, each kernel's only parameter, by value. Fill them with the helpers below: they own the
 * plan (K splits and warps of a layer), so a plan can be tuned here without touching a caller.
 *
 * Kernels (extern "C"):
 *   tf_ds_card_rot_many(tf_ds_exl3_rargs)        x rows (fp16 / bf16 / fp32) -> rotated fp16 rows xh [M, K] (row stride K)
 *   tf_ds_card_glinear_k<K2>(tf_ds_exl3_gargs)   xh -> y, with svh, bias, RoPE and the next layer's rotation folded in as
 *                                                in HIP; K2 = half bits a weight: 8, 10, 12, 16. Every layer of a launch
 *                                                has the kernel's K2; at most TF_DS_EXL3_GMAX (8) layers, M = 1..16 rows.
 *   tf_ds_card_glinear_pair_k<K2>(tf_ds_card_pair_args, int32_t* ctl)   K2 10, 12: a group and, last in the args, the linear
 *                                                that reads the rows its folds rotate (wo_a 0-7 then wo_b), one launch.
 *                                                Only where tf_ds_card_pair_ok says so, else two launches; same grid,
 *                                                block, shared memory and Z as glinear. ctl: int32 [TF_DS_CARD_PAIR_CTL],
 *                                                zero before the first launch, left zero; not shared by overlapping launches.
 * Trellis words are weights.zig's strips layout: int32 [N / 128][K / 16][8 tiles][4 K2 words].
 *
 * Both ranks' halves: concatenate a split tensor again before strips(), and run ONE layer of the whole shape (wq_b
 * 1280 x 32768, wo_b 8192 x 5120, shared w1 / w3 5120 x 2304, w2 2304 x 5120, engram.wkv 6144 x 25600, head 5120 x
 * 129280). A K-split tensor (wo_b, w2, engram.wkv) then needs no sum of two partial outputs. The halves also work as two
 * layers of one launch; for K-split tensors the caller then adds the two fp32 outputs.
 *
 * Limits. K a multiple of 128 for rot_many and of 16 for the linears, N a multiple of 128. fp16 / bf16 rows are read and
 * written 8 bytes at a time and fp32 rows 16: x, y, rxh, suh, svh, bias start on such a boundary and ldx (rot_many), ldy,
 * ldr, roff are multiples of 4; a linear's xh and its row stride need 4 bytes, T 16. RoPE: rhd and rrd multiples of 4. A
 * pair: tf_ds_card_pair_ok. The add helpers refuse a layer outside the shape and stride limits by making the grid (or
 * warps) negative, which the driver rejects at the launch; the _ok functions, called on the finished args, check it all.
 *
 * Scratch: Z, fp32, tf_ds_card_dense_z_floats() of the launch, 128-byte aligned, no initial value; counters, int32
 * [N / 128] a layer, zero before the first launch ever, left zero by every launch. Two launches that may overlap in time
 * (two streams) need their own Z and counters. */
#ifndef TF_DS_CARD_DENSE_H
#define TF_DS_CARD_DENSE_H

#include "../abi.h"

#define TF_DS_CARD_F16 0
#define TF_DS_CARD_BF16 1
#define TF_DS_CARD_F32 2
#define TF_DS_CARD_PAIR_CTL 66
#define TF_DS_CARD_DENSE_ROWS 16 /* the most rows a launch takes */

/* glinear_pair's args: tf_ds_exl3_gargs with room for wo_a's eight slices and wo_b. */
#define TF_DS_CARD_PAIR_MAX 9
typedef struct {
    tf_ds_exl3_glayer l[TF_DS_CARD_PAIR_MAX];
    int32_t n;
    int32_t M;
    int32_t discard;
    int32_t pad0;
} tf_ds_card_pair_args;
TF_DS_ASSERT(sizeof(tf_ds_card_pair_args) == 1600, "tf_ds_card_pair_args size");

#if defined(__CUDACC__) || defined(__HIPCC__)
#define TF_DS_CARD_FN static inline __host__ __device__
#else
#define TF_DS_CARD_FN static inline
#endif

/* K splits of a layer: a function of its shape alone (a row's bits depend on the split, so never on the rows). Powers of
 * two measured best on a 4090 held to 37 % of its cores: at least 16 k tiles a split (8 for the small tensors), at most 16
 * splits and 2,048 blocks. */
TF_DS_CARD_FN int tf_ds_card_dense_sk(int K, int N) {
    int sk = 1;
    const int nb = N / 128, kt = K / 16;
    while (sk < 16) {
        const int n = 2 * sk, steps = kt / n;
        if (kt % n != 0 || !((steps >= 16 && nb * n <= 2048) || (steps >= 8 && n <= 8 && nb * n <= 256))) break;
        sk = n;
    }
    return sk;
}

/* Threads of a glinear block, its dynamic shared memory in bytes, and the blocks one layer adds to the grid. */
#define TF_DS_CARD_DENSE_BLOCK 128
TF_DS_CARD_FN int tf_ds_card_dense_smem(int M) { return M * 128 * 4; }
TF_DS_CARD_FN int tf_ds_card_dense_blocks(int K, int N) { return N / 128 * tf_ds_card_dense_sk(K, N); }
/* fp32 values of Z a layer needs at M rows. */
TF_DS_CARD_FN int64_t tf_ds_card_dense_z_floats(int K, int N, int M) {
    const int sk = tf_ds_card_dense_sk(K, N);
    return sk > 1 ? (int64_t)sk * M * N : 0;
}

/* The guards (Limits, above). */
#define TF_DS_CARD_REFUSED (-(1 << 30)) /* a grid no launch accepts, also after further adds and rot_many's / 4 */
TF_DS_CARD_FN int tf_ds_card_wide(int dt) { return dt == TF_DS_CARD_F32 ? 16 : 8; } /* bytes of four values */
TF_DS_CARD_FN int tf_ds_card_rot_layer_ok(int M, int K, uint64_t x, int64_t ldx, int x_dtype, uint64_t suh, uint64_t xh) {
    return M >= 1 && M <= TF_DS_CARD_DENSE_ROWS && K > 0 && K % 128 == 0 && x % tf_ds_card_wide(x_dtype) == 0 &&
           (M == 1 || ldx % 4 == 0) && suh % 8 == 0 && xh % 8 == 0;
}
TF_DS_CARD_FN int tf_ds_card_glayer_ok(const tf_ds_exl3_glayer* l, int M) {
    if (M < 1 || M > TF_DS_CARD_DENSE_ROWS || l->K <= 0 || l->K % 16 || l->N <= 0 || l->N % 128) return 0;
    if (l->SK < 1 || l->K / 16 % l->SK) return 0;
    if (l->T % 16 || l->xh % 4 || l->svh % 8 || l->bias % 8 || l->y % tf_ds_card_wide(l->y_dtype)) return 0;
    if (M > 1 && (l->ldx % 2 || l->ldy % 4)) return 0;
    if (l->rcos && (l->rhd <= 0 || l->rhd % 4 || l->rrd <= 0 || l->rrd % 4 || l->rrd > l->rhd)) return 0;
    if (l->rsuh && (l->rsuh % 8 || l->rxh % 8 || l->roff % 4 || (M > 1 && l->ldr % 4))) return 0;
    return 1;
}
TF_DS_CARD_FN int tf_ds_card_glinear_ok(const tf_ds_exl3_gargs* a) {
    if (a->n < 1 || a->n > TF_DS_EXL3_GMAX) return 0;
    for (int i = 0; i < a->n; ++i)
        if (!tf_ds_card_glayer_ok(&a->l[i], a->M) || a->l[i].stride_k != a->l[0].stride_k) return 0;
    return 1;
}
/* Whether one launch can run a group and the linear reading its rows: the writers have split partials (a block without them
 * counts nothing) and rotate exactly the rows the reader takes, every column once; each split of the reader starts and
 * ends on their blocks of 128 columns. */
TF_DS_CARD_FN int tf_ds_card_pair_ok(const tf_ds_card_pair_args* a) {
    if (a->n < 2 || a->n > TF_DS_CARD_PAIR_MAX) return 0;
    const tf_ds_exl3_glayer* r = &a->l[a->n - 1];
    int cols = 0;
    for (int i = 0; i < a->n; ++i) {
        const tf_ds_exl3_glayer* w = &a->l[i];
        if (!tf_ds_card_glayer_ok(w, a->M) || w->stride_k != r->stride_k) return 0;
        if (w == r) break;
        if (w->SK < 2 || !w->rsuh || w->rxh != r->xh || (a->M > 1 && w->ldr != r->ldx)) return 0;
        if (w->roff < 0 || w->roff % 128 || w->roff + w->N > r->K) return 0;
        for (int j = 0; j < i; ++j)
            if (w->roff < a->l[j].roff + a->l[j].N && a->l[j].roff < w->roff + w->N) return 0;
        cols += w->N;
    }
    return cols == r->K && r->K / r->SK % 128 == 0 && r->SK <= TF_DS_CARD_PAIR_CTL - 2;
}

/* Appends a layer to a glinear launch (start from a zeroed args). grid: the launch's blocks so far (start 0), its grid.x
 * at the end. z: the launch's scratch, advanced past this layer's part. Returns the layer, for the optional folds:
 *   bias                              fp16 [N]
 *   rcos, rsin, rpos, rhd, rrd        RoPE on the last rrd columns of every rhd-column head; tables fp32 [pos][rrd / 2],
 *                                     rpos int64 [M]; the outputs are rounded to bf16 first (y_dtype must be BF16)
 *   rsuh, rxh, ldr, roff              y as stored, rotated into the next layer's input: rxh[row * ldr + roff + col]    */
TF_DS_CARD_FN tf_ds_exl3_glayer* tf_ds_card_glayer_set(tf_ds_exl3_glayer* l, int* grid, uint64_t* z, int M, int K, int N,
                                                       int K2, uint64_t T, uint64_t svh, uint64_t xh, int64_t ldx,
                                                       uint64_t y, int64_t ldy, int y_dtype, uint64_t counters) {
    l->xh = xh; l->T = T; l->svh = svh; l->y = y; l->counters = counters;
    l->ldx = ldx; l->ldy = ldy; l->y_dtype = y_dtype;
    l->stride_k = 8 * 4 * (int64_t)K2;
    l->stride_nb = (int64_t)(K / 16) * 8 * 4 * K2;
    l->K = K; l->N = N; l->SK = tf_ds_card_dense_sk(K, N);
    l->first = *grid;
    *grid = *grid >= 0 && tf_ds_card_glayer_ok(l, M) ? *grid + N / 128 * l->SK : TF_DS_CARD_REFUSED;
    if (l->SK > 1) { l->Z = *z; *z += (uint64_t)tf_ds_card_dense_z_floats(K, N, M) * 4; }
    return l;
}
TF_DS_CARD_FN tf_ds_exl3_glayer* tf_ds_card_glinear_add(tf_ds_exl3_gargs* a, int* grid, uint64_t* z, int M, int K, int N,
                                                        int K2, uint64_t T, uint64_t svh, uint64_t xh, int64_t ldx,
                                                        uint64_t y, int64_t ldy, int y_dtype, uint64_t counters) {
    a->M = M;
    a->discard = 1;
    return tf_ds_card_glayer_set(&a->l[a->n++], grid, z, M, K, N, K2, T, svh, xh, ldx, y, ldy, y_dtype, counters);
}
/* The same for a glinear_pair launch: the writers (their folds set), then the reader last. */
TF_DS_CARD_FN tf_ds_exl3_glayer* tf_ds_card_pair_add(tf_ds_card_pair_args* a, int* grid, uint64_t* z, int M, int K, int N,
                                                     int K2, uint64_t T, uint64_t svh, uint64_t xh, int64_t ldx,
                                                     uint64_t y, int64_t ldy, int y_dtype, uint64_t counters) {
    a->M = M;
    a->discard = 1;
    return tf_ds_card_glayer_set(&a->l[a->n++], grid, z, M, K, N, K2, T, svh, xh, ldx, y, ldy, y_dtype, counters);
}

/* Appends a layer to a rot_many launch (start from a zeroed args). warps: the launch's warps so far (start 0). The launch:
 * block 128 threads, grid.x = (warps + 3) / 4, no dynamic shared memory. Several linears of one input with the same suh
 * need one layer here and can share its xh. */
TF_DS_CARD_FN void tf_ds_card_rot_add(tf_ds_exl3_rargs* a, int* warps, int M, int K, uint64_t x, int64_t ldx, int x_dtype,
                                      uint64_t suh, uint64_t xh) {
    tf_ds_exl3_rlayer* l = &a->l[a->n++];
    a->M = M;
    l->x = x; l->suh = suh; l->xh = xh; l->ldx = ldx; l->x_dtype = x_dtype; l->K = K;
    l->first = *warps;
    *warps = *warps >= 0 && tf_ds_card_rot_layer_ok(M, K, x, ldx, x_dtype, suh, xh) ? *warps + M * (K / 128) : TF_DS_CARD_REFUSED;
}

#endif
