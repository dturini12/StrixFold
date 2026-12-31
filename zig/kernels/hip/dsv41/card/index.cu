/* DeepSeek-V4.1's sparse-attention index on one CUDA card: every row's compressed keys scored, the 512 best kept, and the
 * candidate pool. index_abi.h has the arguments, the order of the launches and their geometry.
 *
 * score[r, t] = sum_h relu(q[r, h] . k[base[r] + t]) w[r, h], 32 heads of 128 dims (tools/dsv41-hip/tri/tri_kernels.py _index_score).
 * Both q (fp4_qd's output) and k are E2M1 values times a power of two per 32 elements: in units of half the scale a value is one
 * of 0, 1, 2, 3, 4, 6, 8, 12 with a sign, so 32 products add up to an integer below 2^13, which the tensor cores' signed byte
 * product makes exactly. The four blocks then add in fp32: exact while their scales span less than 2^10 or so. The head sum has the
 * deployed _index_score's order (its fma side 0): p[h] = fma(relu lo[h], w[h], relu hi[h + 16] w[h + 16]), then p + p[h ^ 8],
 * ^ 4, ^ 2, ^ 1. A row's arithmetic does not see the other rows or the grid.
 *
 * The selection is a radix select on the scores' ordered bits, ties to the lower column, a row a block; its threshold search and
 * tile pruning follow dsv41_ops.cu's topk kernels and aux.hip's topk_i64_tiles. The int64 keys those carry are not needed: every
 * step keeps columns in ascending order, so a prefix sum over what is kept breaks ties and sorts the ids at once. */
#include "card_hip_prelude.cuh"
#include <stdint.h>
#include "index_abi.h"

namespace {
constexpr int IH = 32, ID = 128, TILE = TF_DS_CARD_INDEX_TILE, CB = TF_DS_CARD_INDEX_CB, POOL = TF_DS_CARD_INDEX_POOL;
constexpr int DEAD = (int)0x80000000;                            // no value: below every score's ordered bits
constexpr int MAGIC = 0x4B400000;                                // 1.5 * 2^23: MAGIC + i as fp32 bits is 12582912 + i

template <class T> __device__ __forceinline__ T* gp(uint64_t a) { return (T*)a; }

// a score's bits, ordered as signed integers, -0 as +0
__device__ __forceinline__ int okey(int b) {
    if (b == (int)0x80000000) b = 0;
    return b < 0 ? max(b ^ 0x7FFFFFFF, DEAD + 1) : b;
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t c) { return tf_ds_card_prmt(a, b, c); }

// Four E2M1 codes (p's low 16 bits; x = p ^ 0x88888888) as signed bytes, in halves (0 .. 12): a selector's top bit gives 0 in
// place of the table's entry (whose own top bit is clear), so one table answers for positive codes and one for negative ones,
// both as 12 + value; the 12 then leaves every byte without a borrow.
__device__ __forceinline__ uint32_t e2m1x4(uint32_t p, uint32_t x) {
    const uint32_t v = prmt(0x0F0E0D0Cu, 0x18141210u, p) | prmt(0x090A0B0Cu, 0x00040608u, x);
    return ((v | 0x80808080u) - 0x0C0C0C0Cu) ^ 0x80808080u;
}

// D[16, 8] += A[16, 32] B[32, 8], signed bytes, a warp's fragments
__device__ __forceinline__ void mma(int (&d)[4], const uint32_t* a, const uint32_t* b) { tf_ds_card_wmma_i8_m16n8k32(d, a, b); }

// A row's query in native gfx1201 wave32 i8 WMMA B-fragment layout:
// pair = h >> 4 (heads 0..15 and 16..31), g = 0..3 (32-elem scale blocks), h16 = h & 15, word = 0..7 (4 signed bytes each).
struct Query {
    uint32_t q[2][4][16][8];
    int zero[2][4][16];         // [pair][g][h16]: bits of 1.5 * 2^23 u
    float w[2][16];
};

// Block g of head h of a row's q (bf16) into shared bytes; false when it is no E2M1 block.
__device__ __forceinline__ bool query_words(const uint16_t* q, Query& out, int h, int g) {
    uint32_t raw[16];
    int top = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint4 x = *tf_ds_card_gl(&((const uint4*)q)[i]);
        raw[4 * i + 0] = x.x;
        raw[4 * i + 1] = x.y;
        raw[4 * i + 2] = x.z;
        raw[4 * i + 3] = x.w;
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        top = max(top, (int)(raw[i] & 0x7FFFu));
        top = max(top, (int)((raw[i] >> 16) & 0x7FFFu));
    }
    const int E = max(top >> 7, 3), pair = h >> 4, h16 = h & 15;
    const float inv = __int_as_float((257 - E) << 23);
    bool ok = E < 236;
#pragma unroll
    for (int i = 0; i < 8; ++i) {                                // e0 e4 e1 e5 | e2 e6 e3 e7 of eight elements, as a key's words
        uint32_t word = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e = (i >> 1) * 8 + (i & 1) * 2 + (j >> 1) + 4 * (j & 1);
            const uint32_t b16 = (e & 1) ? (raw[e >> 1] >> 16) : (raw[e >> 1] & 0xFFFFu);
            const float f = __fmul_rn(__uint_as_float(b16 << 16), inv);
            const int k = __float2int_rn(f);
            ok = ok && (float)k == f;
            word |= (uint32_t)(k & 0xFF) << (8 * j);
        }
        out.q[pair][g][h16][i] = word;
    }
    out.zero[pair][g][h16] = MAGIC + (E - 131) * (1 << 23);      // u = 2^(E - 130) times k's 1/2
    return ok;
}

// Native gfx1201 wave32 i8 WMMA index_score: processes 16 keys (chunk o = 0..3) at a time with 2x packed 16-head WMMAs,
// reading Query directly from LDS (0 B/zero VGPR arrays, 0 A/B/C shuffles, ~0 scratch spills).
template <int RBM, bool CAND> __device__ __forceinline__ void index_score(const tf_ds_card_index_args& a) {
    __shared__ __align__(16) Query qs[RBM];
    __shared__ int64_t lims[RBM], bases[RBM];
    __shared__ uint32_t ke_s[8][16];                             // per-warp scales for the 16 keys of chunk o
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, warps = blockDim.x >> 5;
    const int k16 = lane & 15, half = lane >> 4;
    const int rb = CAND ? 1 : a.rb, r0 = blockIdx.y * rb, rows = min(rb, a.rows - r0);
    if (rows <= 0) return;
    const int nt = (a.n + TILE - 1) / TILE;
    int64_t end = 0;
#pragma unroll 1
    for (int i = 0; i < rows; ++i) {
        const int64_t v = *tf_ds_card_gl(gp<const int64_t>(a.vis) + r0 + i), lim = v < a.n ? v : (int64_t)a.n;
        if (tid == 0) {
            lims[i] = lim;
            bases[i] = a.base ? *tf_ds_card_gl(gp<const int64_t>(a.base) + r0 + i) : 0;
        }
        end = lim > end ? lim : end;
    }
    const int tiles = CAND ? POOL * CB / TILE : (int)((end + TILE - 1) / TILE);
    if ((int64_t)blockIdx.x * warps >= tiles) return;
    bool ok = true;
    for (int i = tid; i < rows * IH * 4; i += blockDim.x) {
        const int r = i >> 7, h = (i >> 2) & 31, g = i & 3;
        ok = query_words(gp<const uint16_t>(a.q) + ((int64_t)(r0 + r) * IH + h) * ID + g * 32, qs[r], h, g) && ok;
        if (g == 0) qs[r].w[h >> 4][h & 15] = __uint_as_float((uint32_t)*tf_ds_card_gl(gp<const uint16_t>(a.w) + (int64_t)(r0 + r) * IH + h) << 16);
    }
    if (!ok && a.err) atomicOr(gp<int>(a.err), 1);
    __syncthreads();

    for (int T = blockIdx.x * warps + warp; T < tiles; T += gridDim.x * warps) {
        int tmax_r[RBM];
#pragma unroll
        for (int r = 0; r < RBM; ++r) tmax_r[r] = DEAD;
#pragma unroll 1
        for (int o = 0; o < 4; ++o) {
            int64_t t_key = (int64_t)T * TILE + 16 * o + k16;
            if (CAND) {
                const int blk = *tf_ds_card_gl(gp<const int>(a.cblk) + (int64_t)r0 * POOL + T * 8 + 2 * o + (k16 >> 3));
                t_key = blk < 0 ? ((int64_t)1 << 40) : (int64_t)blk * CB + (k16 & 7);
            }
            uint32_t ka[4][2][2];                                 // [g=0..3][pass=0..1][2 words]: 16 VGPRs total
            int64_t have = -1, upto = 0;
#pragma unroll 1
            for (int r = 0; r < rows; ++r) {
                const int64_t lim = lims[r], base = bases[r];
                if (!CAND && (int64_t)T * TILE >= lim) continue;
                const int valid_mine = t_key < lim ? 1 : 0;
                if (have != base || upto < min(lim, (int64_t)(T + 1) * TILE)) {
                    have = base;
                    upto = lim;
                    uint2 c0[2], c1[2];
                    uint32_t ke = 0x7F7F7F7Fu;
                    if (valid_mine) {
                        const uint2* kp = (const uint2*)(gp<const uint8_t>(a.k) + (base + t_key) * (ID / 2));
                        c0[0] = *tf_ds_card_gl(&kp[half]);
                        c0[1] = *tf_ds_card_gl(&kp[2 + half]);
                        c1[0] = *tf_ds_card_gl(&kp[4 + half]);
                        c1[1] = *tf_ds_card_gl(&kp[6 + half]);
                        if (half == 0) ke = *tf_ds_card_gl(gp<const uint32_t>(a.ks) + base + t_key);
                    } else {
                        c0[0] = c0[1] = c1[0] = c1[1] = make_uint2(0, 0);
                    }
                    if (half == 0) ke_s[warp][k16] = ke;
#pragma unroll
                    for (int pass = 0; pass < 2; ++pass) {
                        const uint2 v0 = c0[pass];
                        const uint32_t lo0 = (v0.x & 0x0F0F0F0Fu) | ((v0.y & 0x0F0F0F0Fu) << 4), lx0 = lo0 ^ 0x88888888u;
                        const uint32_t hi0 = ((v0.x >> 4) & 0x0F0F0F0Fu) | (v0.y & 0xF0F0F0F0u), hx0 = hi0 ^ 0x88888888u;
                        ka[0][pass][0] = e2m1x4(lo0, lx0);
                        ka[0][pass][1] = e2m1x4(lo0 >> 16, lx0 >> 16);
                        ka[2][pass][0] = e2m1x4(hi0, hx0);
                        ka[2][pass][1] = e2m1x4(hi0 >> 16, hx0 >> 16);

                        const uint2 v1 = c1[pass];
                        const uint32_t lo1 = (v1.x & 0x0F0F0F0Fu) | ((v1.y & 0x0F0F0F0Fu) << 4), lx1 = lo1 ^ 0x88888888u;
                        const uint32_t hi1 = ((v1.x >> 4) & 0x0F0F0F0Fu) | (v1.y & 0xF0F0F0F0u), hx1 = hi1 ^ 0x88888888u;
                        ka[1][pass][0] = e2m1x4(lo1, lx1);
                        ka[1][pass][1] = e2m1x4(lo1 >> 16, lx1 >> 16);
                        ka[3][pass][0] = e2m1x4(hi1, hx1);
                        ka[3][pass][1] = e2m1x4(hi1 >> 16, hx1 >> 16);
                    }
                    tf_ds_card_lds_fence();
                }
                const Query& Q = qs[r];
                // Compute pair=1 (heads 16..31) first into p_acc = relu(hi) * w1, then pair=0 (heads 0..15)
                // into d and fold p_acc = fma(relu(lo), w0, p_acc): bit-identical FMA order, half the VGPRs.
                float p_acc[8];
                {
                    float d[8];
#pragma unroll
                    for (int x = 0; x < 8; ++x) d[x] = 0.f;
#pragma unroll 1
                    for (int g = 0; g < 4; ++g) {
                        const int z0 = Q.zero[1][g][k16];
                        const tf_card_i32x8 zvec = {z0, z0, z0, z0, z0, z0, z0, z0};
                        const uint2 b0 = *reinterpret_cast<const uint2*>(&Q.q[1][g][k16][2 * half]);
                        const uint2 b1 = *reinterpret_cast<const uint2*>(&Q.q[1][g][k16][4 + 2 * half]);
                        const tf_card_i32x2 fa0 = {(int)ka[g][0][0], (int)ka[g][0][1]};
                        const tf_card_i32x2 fb0 = {(int)b0.x, (int)b0.y};
                        tf_card_i32x8 acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa0, true, fb0, zvec, false);
                        const tf_card_i32x2 fa1 = {(int)ka[g][1][0], (int)ka[g][1][1]};
                        const tf_card_i32x2 fb1 = {(int)b1.x, (int)b1.y};
                        acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa1, true, fb1, acc, false);
                        const float zf = __int_as_float(z0);
                        const int sh = 8 * g;
#pragma unroll
                        for (int x = 0; x < 8; ++x) {
                            const float ks = __uint_as_float(((ke_s[warp][8 * half + x] >> sh) & 0xFFu) << 23);
                            const float v = __fsub_rn(__int_as_float(acc[x]), zf);
                            d[x] = g == 0 ? __fmul_rn(v, ks) : __fmaf_rn(v, ks, d[x]);
                        }
                    }
                    const float w1 = Q.w[1][k16];
#pragma unroll
                    for (int x = 0; x < 8; ++x) p_acc[x] = __fmul_rn(fmaxf(d[x], 0.f), w1);
                }
                {
                    float d[8];
#pragma unroll
                    for (int x = 0; x < 8; ++x) d[x] = 0.f;
#pragma unroll 1
                    for (int g = 0; g < 4; ++g) {
                        const int z0 = Q.zero[0][g][k16];
                        const tf_card_i32x8 zvec = {z0, z0, z0, z0, z0, z0, z0, z0};
                        const uint2 b0 = *reinterpret_cast<const uint2*>(&Q.q[0][g][k16][2 * half]);
                        const uint2 b1 = *reinterpret_cast<const uint2*>(&Q.q[0][g][k16][4 + 2 * half]);
                        const tf_card_i32x2 fa0 = {(int)ka[g][0][0], (int)ka[g][0][1]};
                        const tf_card_i32x2 fb0 = {(int)b0.x, (int)b0.y};
                        tf_card_i32x8 acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa0, true, fb0, zvec, false);
                        const tf_card_i32x2 fa1 = {(int)ka[g][1][0], (int)ka[g][1][1]};
                        const tf_card_i32x2 fb1 = {(int)b1.x, (int)b1.y};
                        acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa1, true, fb1, acc, false);
                        const float zf = __int_as_float(z0);
                        const int sh = 8 * g;
#pragma unroll
                        for (int x = 0; x < 8; ++x) {
                            const float ks = __uint_as_float(((ke_s[warp][8 * half + x] >> sh) & 0xFFu) << 23);
                            const float v = __fsub_rn(__int_as_float(acc[x]), zf);
                            d[x] = g == 0 ? __fmul_rn(v, ks) : __fmaf_rn(v, ks, d[x]);
                        }
                    }
                    const float w0 = Q.w[0][k16];
#pragma unroll
                    for (int x = 0; x < 8; ++x) p_acc[x] = __fmaf_rn(fmaxf(d[x], 0.f), w0, p_acc[x]);
                }
                const int64_t R = r0 + r;
                float* out = gp<float>(a.out) + R * (CAND ? POOL * CB : nt * TILE) + T * TILE + 16 * o + 8 * half;
                int bmax_val = DEAD;
#pragma unroll
                for (int x = 0; x < 8; ++x) {
                    float p = p_acc[x];
                    p = __fadd_rn(p, __shfl_xor_sync(TF_DS_CARD_WARP_MASK, p, 8));
                    p = __fadd_rn(p, __shfl_xor_sync(TF_DS_CARD_WARP_MASK, p, 4));
                    p = __fadd_rn(p, __shfl_xor_sync(TF_DS_CARD_WARP_MASK, p, 2));
                    p = __fadd_rn(p, __shfl_xor_sync(TF_DS_CARD_WARP_MASK, p, 1));
                    const bool vx = __shfl(valid_mine, 8 * half + x, 32) != 0;
                    const float v = vx ? p : __uint_as_float(0xFF800000u);
                    const int okv = vx ? okey(__float_as_int(v)) : DEAD;
                    if (k16 == x) *tf_ds_card_glw(&out[x]) = v;
                    bmax_val = max(bmax_val, okv);
                }
                if (!CAND) {
                    if (a.bmax && k16 == 0) *tf_ds_card_glw(gp<int>(a.bmax) + (R * nt + T) * 8 + 2 * o + half) = bmax_val;
                    tmax_r[r] = max(tmax_r[r], bmax_val);
                }
            }
        }
        if (!CAND) {
#pragma unroll 1
            for (int r = 0; r < rows; ++r) {
                const int64_t lim = lims[r];
                if ((int64_t)T * TILE >= lim) continue;
                const int m = max(tmax_r[r], __shfl_xor_sync(TF_DS_CARD_WARP_MASK, tmax_r[r], 16));
                if (lane == 0) {
                    int* tm = gp<int>(a.tmax) + (int64_t)(r0 + r) * ((nt + 3) & ~3);
                    *tf_ds_card_glw(&tm[T]) = m;
                    if ((int64_t)(T + 1) * TILE >= lim)           // the row's last: index_select reads tmax by fours
                        for (int x = T + 1; x & 3; ++x) *tf_ds_card_glw(&tm[x]) = DEAD;
                }
            }
        }
    }
}

// ---------- the selection ----------
constexpr int ST = 1024, BINS = 1024;                            // threads a block, histogram bins
struct Sel {
    int warp[32], off[32];
    unsigned hist[BINS];
    int list[POOL];
    int x, y;
};

// exclusive prefix sum over the block's threads; sum: the total
__device__ __forceinline__ unsigned scan(Sel& S, unsigned v, unsigned& sum) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    unsigned in = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned p = __shfl_up_sync(TF_DS_CARD_WARP_MASK, in, o);
        if (lane >= o) in += p;
    }
    if (lane == 31) S.warp[w] = (int)in;
    __syncthreads();
    if (w == 0) {
        unsigned t = (unsigned)S.warp[lane], u = t;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned p = __shfl_up_sync(TF_DS_CARD_WARP_MASK, u, o);
            if (lane >= o) u += p;
        }
        S.off[lane] = (int)(u - t);
        if (lane == 31) S.x = (int)u;
    }
    __syncthreads();
    sum = (unsigned)S.x;
    const unsigned r = (unsigned)S.off[w] + in - v;
    __syncthreads();                                              // (the next step may write warp, off and x)
    return r;
}

// The block's largest hi and least lo.
__device__ __forceinline__ void block_range(Sel& S, int& hi, int& lo) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    lo = ~lo;                                                     // (~ reverses the order)
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        hi = max(hi, __shfl_xor_sync(TF_DS_CARD_WARP_MASK, hi, o));
        lo = max(lo, __shfl_xor_sync(TF_DS_CARD_WARP_MASK, lo, o));
    }
    if (lane == 0) {
        S.warp[w] = hi;
        S.off[w] = lo;
    }
    __syncthreads();
    if (w == 0) {
        hi = S.warp[lane];
        lo = S.off[lane];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            hi = max(hi, __shfl_xor_sync(TF_DS_CARD_WARP_MASK, hi, o));
            lo = max(lo, __shfl_xor_sync(TF_DS_CARD_WARP_MASK, lo, o));
        }
        if (lane == 0) {
            S.x = hi;
            S.y = lo;
        }
    }
    __syncthreads();
    hi = S.x;
    lo = ~S.y;
    __syncthreads();
}

// What a selection takes: values above v, and the first `ties` of those equal to it.
struct Cut { int v, ties; };

// A thread's values are x[N]; DEAD: none. The cut that takes the k largest of the block's (all of them when they are fewer): the
// values' range cut into BINS ranges, the one that holds the k-th again, until a range is taken whole or is one value.
template <int N> __device__ __forceinline__ Cut kth(Sel& S, const int (&x)[N], int k) {
    int hi = DEAD, lo = 0x7FFFFFFF;
    unsigned n = 0, all;
#pragma unroll
    for (int j = 0; j < N; ++j) {
        hi = max(hi, x[j]);
        lo = min(lo, x[j] == DEAD ? 0x7FFFFFFF : x[j]);
        n += x[j] != DEAD;
    }
    scan(S, n, all);
    if (all <= (unsigned)k) return {DEAD, 0};
    block_range(S, hi, lo);
    for (;;) {
        const unsigned span = (unsigned)hi - (unsigned)lo;
        const int sh = span < BINS ? 0 : 22 - __clz((int)span);   // (span >> sh) < BINS
        S.hist[threadIdx.x] = 0;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const unsigned u = (unsigned)x[j] - (unsigned)lo;     // (a value below lo, DEAD too, wraps past span)
            if (u <= span) atomicAdd(&S.hist[u >> sh], 1u);
        }
        __syncthreads();
        const int b = BINS - 1 - (int)threadIdx.x;                // from the top bin down
        const unsigned c = S.hist[b], above = scan(S, c, all);
        if (above < (unsigned)k && above + c >= (unsigned)k) {
            S.x = b;
            S.y = k - (int)above;
        }
        __syncthreads();
        const int bin = S.x;
        k = S.y;
        const bool whole = S.hist[bin] == (unsigned)k;
        __syncthreads();
        lo = (int)((unsigned)lo + ((unsigned)bin << sh));
        if (whole) return {lo - 1, 0};
        if (sh == 0) return {lo, k};
        hi = min(hi, (int)((unsigned)lo + ((1u << sh) - 1)));
    }
}

// Each taken value's place among the taken, in the values' order (thread by thread, j ascending), -1 for the rest; the count.
template <int N> __device__ __forceinline__ int places(Sel& S, const int (&x)[N], Cut c, int (&at)[N]) {
    unsigned n = 0, sum;
#pragma unroll
    for (int j = 0; j < N; ++j) n += (x[j] > c.v ? 1u : 0u) + (x[j] == c.v ? 0x10000u : 0u);
    const unsigned p = scan(S, n, sum);                           // (at most 32,768 values: 16 bits each)
    int g = p & 0xFFFF, e = p >> 16;
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const int up = x[j] > c.v, eq = x[j] == c.v, i = g + min(e, c.ties);
        at[j] = up | (eq & (int)(e < c.ties)) ? i : -1;
        g += up;
        e += eq;
    }
    return (int)(sum & 0xFFFF) + min((int)(sum >> 16), c.ties);
}

__device__ __forceinline__ int pow2_up(int n) { return n <= 1 ? 1 : 1 << (32 - __clz(n - 1)); }

// x[N] from p, four a load, those below n; every load is issued before the first is used.
template <int N> __device__ __forceinline__ void load(const int* p, int n, int (&x)[N]) {
    int4 v[N / 4];
#pragma unroll
    for (int j = 0; j < N / 4; ++j) {
        v[j] = make_int4(DEAD, DEAD, DEAD, DEAD);
        if (4 * j < n) v[j] = *tf_ds_card_gl(&((const int4*)p)[j]);
    }
#pragma unroll
    for (int j = 0; j < N / 4; ++j) {
        x[4 * j] = v[j].x;
        x[4 * j + 1] = v[j].y;
        x[4 * j + 2] = v[j].z;
        x[4 * j + 3] = v[j].w;
    }
}

// The tiles that can hold one of the k best items, into S.list, ascending; their count. More than k: the k best by their maxima
// (ties to the lower tile), as each of them holds an item no worse than any item of the rest; floor: no kept item is below it.
template <int N> __device__ __forceinline__ void best_tiles(Sel& S, const int* tmax, int tiles, int pin, int k, int& floor) {
    const int c = max(4, pow2_up((tiles + ST - 1) / ST)), i0 = threadIdx.x * c;
    int x[N], at[N];
    load(tmax + i0, min(c, tiles - i0), x);
#pragma unroll
    for (int j = 0; j < N; ++j) x[j] = j < c && i0 + j < tiles ? (i0 + j == pin ? 0x7F800000 : x[j]) : DEAD;
    const Cut cut = kth(S, x, k);
    places(S, x, cut, at);
#pragma unroll
    for (int j = 0; j < N; ++j)
        if (at[j] >= 0) S.list[at[j]] = i0 + j;
    __syncthreads();
    floor = cut.ties ? cut.v : cut.v + 1;
}
__device__ __forceinline__ int pick_tiles(Sel& S, const int* tmax, int tiles, int pin, int k, int& floor) {
    floor = DEAD + 1;
    if (tiles <= k) {
        for (int i = threadIdx.x; i < tiles; i += ST) S.list[i] = i;
        __syncthreads();
        return tiles;
    }
    if (tiles <= 8 * ST) best_tiles<8>(S, tmax, tiles, pin, k, floor);
    else best_tiles<32>(S, tmax, tiles, pin, k, floor);
    return k;
}

// The ids of the k best of x into out, in x's order, and -1 after them.
template <int N, class T, class F> __device__ __forceinline__ void take(Sel& S, const int (&x)[N], int k, T* out, F id) {
    int at[N];
    const int got = places(S, x, kth(S, x, k), at);
#pragma unroll
    for (int j = 0; j < N; ++j)
        if (at[j] >= 0) *tf_ds_card_glw(&out[at[j]]) = id(j);
    for (int j = threadIdx.x; j < k; j += ST)
        if (j >= got) *tf_ds_card_glw(&out[j]) = -1;
}
}  // namespace

extern "C" __global__ void __launch_bounds__(256) tf_ds_card_index_score_t4(tf_ds_card_index_args a) { index_score<8, false>(a); }
extern "C" __global__ void __launch_bounds__(128) tf_ds_card_index_score_t2(tf_ds_card_index_args a) { index_score<4, false>(a); }
extern "C" __global__ void __launch_bounds__(128) tf_ds_card_index_cand(tf_ds_card_index_args a) { index_score<1, true>(a); }

extern "C" __global__ void __launch_bounds__(1024) tf_ds_card_index_select(tf_ds_card_index_select_args a) {
    __shared__ Sel S;
    constexpr int NINF = (int)0xFF800000 ^ 0x7FFFFFFF;            // okey of -inf
    const int tid = threadIdx.x, nt = (a.n + TILE - 1) / TILE;
    const bool pool = (int)blockIdx.x >= a.rows;
    const int64_t r = pool ? blockIdx.x - a.rows : blockIdx.x;
    const int64_t vis = gp<const int64_t>(a.vis)[r];
    const int lim = (int)(vis < a.n ? (vis > 0 ? vis : 0) : a.n), tiles = (lim + TILE - 1) / TILE;
    const int* tmax = gp<const int>(a.tmax) + r * ((nt + 3) & ~3);
    int64_t* out = gp<int64_t>(a.out) + r * a.k;
    int floor;
    if (pool) {
        // blocks by their maxima, the newest key's block first of all (rounds.py _candidate_blocks)
        const int newest = lim > 0 ? (lim - 1) / CB : -1;
        const int m = pick_tiles(S, tmax, tiles, newest >> 3, POOL, floor) * 8;
        const int i0 = tid * 16;                                  // blocks of two tiles, 16 a thread
        int x[16], y[8], z[8], b[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) b[h] = i0 + 8 * h < m ? S.list[(i0 >> 3) + h] * 8 : -1;
        const int* bm = gp<const int>(a.bmax) + r * nt * 8;
        load(bm + b[0], b[0] < 0 ? 0 : 8, y);
        load(bm + b[1], b[1] < 0 ? 0 : 8, z);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int c = b[j >> 3] + (j & 7);
            const int v = c == newest ? 0x7F800000 : j < 8 ? y[j] : z[j - 8];
            x[j] = b[j >> 3] >= 0 && c <= newest && v >= floor ? v : DEAD;
        }
        take(S, x, POOL, gp<int>(a.pool) + r * POOL, [&](int j) { return x[j] > NINF ? b[j >> 3] + (j & 7) : -1; });   // (-inf: no block)
    } else if (a.cblk) {
        const int i0 = tid * 16;
        int x[16], b[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) b[h] = (gp<const int>(a.cblk) + r * POOL)[(i0 >> 3) + h];
        load(gp<const int>(a.score) + r * POOL * CB + i0, 16, x);
#pragma unroll
        for (int j = 0; j < 16; ++j) x[j] = b[j >> 3] >= 0 && b[j >> 3] * CB + (j & 7) < lim ? okey(x[j]) : DEAD;
        take(S, x, a.k, out, [&](int j) { return (int64_t)(b[j >> 3] * CB + (j & 7)); });
    } else {
        const int m = pick_tiles(S, tmax, tiles, -1, a.k, floor) * TILE;
        const int c = max(4, pow2_up((m + ST - 1) / ST)), i0 = tid * c;   // at most 32: a thread's keys are in one tile
        const int t0 = i0 < m ? S.list[i0 >> 6] * TILE + (i0 & 63) : 0;
        const int* p = gp<const int>(a.score) + r * nt * TILE + t0;
        auto keys = [&](auto& x) {
            constexpr int N = sizeof(x) / sizeof(int);
            load(p, i0 < m ? c : 0, x);
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const int v = okey(x[j]);
                x[j] = i0 < m && j < c && t0 + j < lim && v >= floor ? v : DEAD;
            }
            take(S, x, a.k, out, [&](int j) { return (int64_t)(t0 + j); });
        };
        if (c <= 8) {
            int x[8];
            keys(x);
        } else {
            int x[32];
            keys(x);
        }
    }
}

// ---------- from dsv41_ops.cu and dsv41_torch.cu, unchanged but for the names ----------
// The selection when the top-k takes every key it scans (nb <= 512): out[r, j] = j if j < vis[r] else -1.
extern "C" __global__ void __launch_bounds__(256) tf_ds_card_iota_vis(const int64_t* vis, int64_t* out, int nb) {
    const int r = blockIdx.y;
    const int64_t v = vis[r];
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < nb; j += gridDim.x * blockDim.x) out[(int64_t)r * nb + j] = j < v ? (int64_t)j : -1;
}

// The head weights: wl to bf16, times s in fp32, to bf16 again.
extern "C" __global__ void __launch_bounds__(256) tf_ds_card_bf16_scale(const float* in, __hip_bfloat16* out, uint64_t count, float s) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += uint64_t(gridDim.x) * blockDim.x)
        out[i] = __float2bfloat16_rn(__fmul_rn(__bfloat162float(__float2bfloat16_rn(in[i])), s));
}

// ---------- new: _rowmm2 (WTS) of tri_kernels.py ----------
// The head weights from the mixed rows in one step: x bf16 [rows, xs], w fp16 [32, 5120], out bf16 [rows, 32] =
// bf16(bf16(sum_d w[h, d] x[r, d]) * scale). A warp an output: eight sums a lane, 20 terms each, then a tree.
extern "C" __global__ void __launch_bounds__(256) tf_ds_card_index_wts(const uint16_t* x, int64_t xs, const uint16_t* w, uint16_t* out, float scale) {
    const int r = blockIdx.x, h = blockIdx.y * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const uint4 *xp = (const uint4*)(x + r * xs) + lane, *wp = (const uint4*)(w + h * 5120) + lane;
    float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 5
    for (int j = 0; j < 20; ++j) {
        const uint4 a = xp[32 * j], b = wp[32 * j];
        const uint32_t u[4] = {a.x, a.y, a.z, a.w}, v[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float f0 = tf_ds_card_f16_to_f32((uint16_t)v[i]);
            const float f1 = tf_ds_card_f16_to_f32((uint16_t)(v[i] >> 16));
            s[2 * i] = __fmaf_rn(f0, __uint_as_float(u[i] << 16), s[2 * i]);
            s[2 * i + 1] = __fmaf_rn(f1, __uint_as_float(u[i] & 0xFFFF0000u), s[2 * i + 1]);
        }
    }
#pragma unroll
    for (int n = 4; n; n >>= 1)
#pragma unroll
        for (int i = 0; i < n; ++i) s[i] = __fadd_rn(s[i], s[i + n]);
    float t = s[0];
#pragma unroll
    for (int o = 16; o; o >>= 1) t = __fadd_rn(t, __shfl_xor_sync(TF_DS_CARD_WARP_MASK, t, o));
    if (lane == 0) ((__hip_bfloat16*)out)[r * 32 + h] = __float2bfloat16_rn(__fmul_rn(__bfloat162float(__float2bfloat16_rn(t)), scale));
}
