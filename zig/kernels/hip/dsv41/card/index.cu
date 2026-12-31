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

// A row's query: head 8 s + c is column c of B in product s; block g is 32 elements.
struct Query {
    uint32_t q[4][4][64];       // [s][g]: column c's eight words at 8 c, a lane's two at 2 lane
    int zero[4][4][8];          // [s][g][c]: the bits of 1.5 * 2^23 u, u the value of one (q unit)(k unit at scale 1): adding
                                // the integer i gives those of (1.5 * 2^23 + i) u
    float w[4][8];
};

// Block g of head h of a row's q (bf16) into shared bytes; false when it is no E2M1 block.
__device__ __forceinline__ bool query_words(const uint16_t* q, Query& out, int h, int g) {
    uint32_t v[8][4];
    int top = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint4 x = ((const uint4*)q)[i];
        const uint32_t y[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[2 * i + (j >> 1)][2 * (j & 1)] = y[j] & 0xFFFFu;
            v[2 * i + (j >> 1)][2 * (j & 1) + 1] = y[j] >> 16;
        }
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) top = max(top, (int)(v[i >> 2][i & 3] & 0x7FFFu));
    // the largest value is 1, 1.5, ... times 2^(E - 127): in units of 2^(E - 130) every value of the block is an integer
    // below 16. fp4_qd's least scale is 2^-126, whose least value is 2^-127: E = 3 serves every block below (zeros too). The
    // unit times 1.5 * 2^23 is a normal fp32 for every E here, and its integer multiples are exact, subnormal ones too.
    const int E = max(top >> 7, 3), s = h >> 3, c = h & 7;
    const float inv = __int_as_float((257 - E) << 23);
    bool ok = E < 236;
#pragma unroll
    for (int i = 0; i < 8; ++i) {                                // e0 e4 e1 e5 | e2 e6 e3 e7 of eight elements, as a key's words
        uint32_t word = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e = (i >> 1) * 8 + (i & 1) * 2 + (j >> 1) + 4 * (j & 1);
            const float f = __fmul_rn(__uint_as_float(v[e >> 2][e & 3] << 16), inv);
            const int k = __float2int_rn(f);
            ok = ok && (float)k == f;
            word |= (uint32_t)(k & 0xFF) << (8 * j);
        }
        out.q[s][g][c * 8 + i] = word;
    }
    out.zero[s][g][c] = MAGIC + (E - 131) * (1 << 23);            // u = 2^(E - 130) times k's 1/2
    return ok;
}

// A warp scores a tile of 64 keys, a row at a time: four products of 16 keys by 8 heads per 32 elements and 16 keys. Lane
// 4 g + c holds words 2 c, 2 c + 1 of keys g + 8 i, i = 0 .. 7. CAND: slot j's key is cblk's.
template <int RBM, bool CAND> __device__ __forceinline__ void index_score(const tf_ds_card_index_args& a) {
    __shared__ __align__(16) Query qs[RBM];
    __shared__ int64_t lims[RBM], bases[RBM];                     // each row's visible keys and first pool row
    const int tid = threadIdx.x, lane = tid & 31, warps = blockDim.x >> 5, g8 = lane >> 2, c4 = lane & 3;
    const int rb = CAND ? 1 : a.rb, r0 = blockIdx.y * rb, rows = min(rb, a.rows - r0);
    if (rows <= 0) return;
    const int nt = (a.n + TILE - 1) / TILE;
    int64_t end = 0;
#pragma unroll 1
    for (int i = 0; i < rows; ++i) {
        const int64_t v = gp<const int64_t>(a.vis)[r0 + i], lim = v < a.n ? v : (int64_t)a.n;
        if (tid == 0) {
            lims[i] = lim;
            bases[i] = a.base ? gp<const int64_t>(a.base)[r0 + i] : 0;
        }
        end = lim > end ? lim : end;
    }
    const int tiles = CAND ? POOL * CB / TILE : (int)((end + TILE - 1) / TILE);
    if ((int64_t)blockIdx.x * warps >= tiles) return;
    bool ok = true;
    for (int i = tid; i < rows * IH * 4; i += blockDim.x) {
        const int r = i >> 7, h = (i >> 2) & 31, g = i & 3;
        ok = query_words(gp<const uint16_t>(a.q) + ((int64_t)(r0 + r) * IH + h) * ID + g * 32, qs[r], h, g) && ok;
        if (g == 0) qs[r].w[h >> 3][h & 7] = __uint_as_float((uint32_t)gp<const uint16_t>(a.w)[(int64_t)(r0 + r) * IH + h] << 16);
    }
    if (!ok && a.err) atomicOr(gp<int>(a.err), 1);
    __syncthreads();

    for (int T = blockIdx.x * warps + (tid >> 5); T < tiles; T += gridDim.x * warps) {
        uint32_t kw[4][4][4];                                     // [16 keys][g]: their fragment of A
        uint32_t ke[8];                                           // the four scale bytes of each of the lane's keys
        int64_t t[8];                                             // and its column
        int64_t have = -1, upto = 0;                              // the first pool row and the visible count kw was read for
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            t[i] = (int64_t)T * TILE + 8 * i + g8;
            if (CAND) {
                const int blk = (gp<const int>(a.cblk) + (int64_t)r0 * POOL)[T * 8 + i];
                t[i] = blk < 0 ? (int64_t)1 << 40 : (int64_t)blk * CB + g8;
            }
        }
#pragma unroll 1
        for (int r = 0; r < rows; ++r) {
            const int64_t lim = lims[r], base = bases[r];
            if (!CAND && (int64_t)T * TILE >= lim) continue;
            if (have != base || upto < min(lim, (int64_t)(T + 1) * TILE)) {
                have = base;
                upto = lim;
                uint2 c0[8], c1[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    c0[i] = c1[i] = make_uint2(0, 0);
                    ke[i] = 0x7F7F7F7Fu;
                    if (t[i] < lim) {
                        const uint2* p = (const uint2*)(gp<const uint8_t>(a.k) + (base + t[i]) * (ID / 2)) + c4;
                        c0[i] = p[0];
                        c1[i] = p[4];
                        ke[i] = gp<const uint32_t>(a.ks)[base + t[i]];
                    }
                }
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {                 // elements 0 .. 31 and 64 .. 95, then the other halves
                        const uint2 v = h ? c1[i] : c0[i];
                        const uint32_t lo = (v.x & 0x0F0F0F0Fu) | ((v.y & 0x0F0F0F0Fu) << 4), lx = lo ^ 0x88888888u;
                        const uint32_t hi = ((v.x >> 4) & 0x0F0F0F0Fu) | (v.y & 0xF0F0F0F0u), hx = hi ^ 0x88888888u;
                        uint32_t(&A)[4][4] = kw[i >> 1];
                        A[h][i & 1] = e2m1x4(lo, lx);
                        A[h][2 + (i & 1)] = e2m1x4(lo >> 16, lx >> 16);
                        A[2 + h][i & 1] = e2m1x4(hi, hx);
                        A[2 + h][2 + (i & 1)] = e2m1x4(hi >> 16, hx >> 16);
                    }
            }
            const Query& Q = qs[r];
            uint32_t B[4][4][2];
            int zero[4][4][2];
            float w[4][2];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint2 q = *(const uint2*)(Q.q[s][g] + 2 * lane);
                    B[s][g][0] = q.x;
                    B[s][g][1] = q.y;
                    const int2 z = *(const int2*)(Q.zero[s][g] + 2 * c4);
                    zero[s][g][0] = z.x;
                    zero[s][g][1] = z.y;
                }
                const float2 v = *(const float2*)(Q.w[s] + 2 * c4);
                w[s][0] = v.x;
                w[s][1] = v.y;
            }
            float sc[8];
#pragma unroll
            for (int o = 0; o < 4; ++o) {
                float ks[2][4];
#pragma unroll
                for (int x = 0; x < 2; ++x)
#pragma unroll
                    for (int g = 0; g < 4; ++g) ks[x][g] = __uint_as_float(((ke[2 * o + x] >> (8 * g)) & 0xFFu) << 23);
                float d[4][4];                                    // [s]: relu(dot) of keys x = 0, 1 by heads 8 s + 2 c4 + y
#pragma unroll
                for (int s = 0; s < 4; ++s) {
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        int m[4] = {zero[s][g][0], zero[s][g][1], zero[s][g][0], zero[s][g][1]};
                        mma(m, kw[o][g], B[s][g]);
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const float v = __fsub_rn(__int_as_float(m[e]), __int_as_float(zero[s][g][e & 1]));
                            d[s][e] = g == 0 ? __fmul_rn(v, ks[e >> 1][g]) : __fmaf_rn(v, ks[e >> 1][g], d[s][e]);
                        }
                    }
#pragma unroll
                    for (int e = 0; e < 4; ++e) d[s][e] = fmaxf(d[s][e], 0.f);
                }
#pragma unroll
                for (int x = 0; x < 2; ++x) {
                    float p[2];
#pragma unroll
                    for (int y = 0; y < 2; ++y) {                 // heads l = 2 c4 + y: l, l + 16 and l + 8, l + 24
                        const int e = 2 * x + y;
                        p[y] = __fadd_rn(__fmaf_rn(d[0][e], w[0][y], __fmul_rn(d[2][e], w[2][y])),
                                         __fmaf_rn(d[1][e], w[1][y], __fmul_rn(d[3][e], w[3][y])));
                        p[y] = __fadd_rn(p[y], __shfl_xor_sync(TF_DS_CARD_WARP_MASK, p[y], 2));
                        p[y] = __fadd_rn(p[y], __shfl_xor_sync(TF_DS_CARD_WARP_MASK, p[y], 1));
                    }
                    sc[2 * o + x] = __fadd_rn(p[0], p[1]);        // (the same bits in the key's four lanes)
                }
            }
            // the slots, then the largest of each block of 8 and of the tile
            const int64_t R = r0 + r;
            float* out = gp<float>(a.out) + R * (CAND ? POOL * CB : nt * TILE) + T * TILE + g8;
            int best[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float v = t[i] < lim ? sc[i] : __uint_as_float(0xFF800000u);
                best[i] = t[i] < lim ? okey(__float_as_int(v)) : DEAD;
                if (i >> 1 == c4) out[8 * i] = v;
            }
            if (CAND) continue;
            if (a.bmax) {
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int x = 4; x < 32; x <<= 1) best[i] = max(best[i], __shfl_xor_sync(TF_DS_CARD_WARP_MASK, best[i], x));
                if (lane == 0) {
                    int4* bm = (int4*)(gp<int>(a.bmax) + (R * nt + T) * 8);
                    bm[0] = make_int4(best[0], best[1], best[2], best[3]);
                    bm[1] = make_int4(best[4], best[5], best[6], best[7]);
                }
            }
            int m = best[0];
#pragma unroll
            for (int i = 1; i < 8; ++i) m = max(m, best[i]);
#pragma unroll
            for (int x = 4; x < 32; x <<= 1) m = max(m, __shfl_xor_sync(TF_DS_CARD_WARP_MASK, m, x));
            if (lane == 0) {
                int* tm = gp<int>(a.tmax) + R * ((nt + 3) & ~3);
                tm[T] = m;
                if ((int64_t)(T + 1) * TILE >= lim)               // the row's last: index_select reads tmax by fours
                    for (int x = T + 1; x & 3; ++x) tm[x] = DEAD;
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
        if (4 * j < n) v[j] = ((const int4*)p)[j];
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
        if (at[j] >= 0) out[at[j]] = id(j);
    for (int j = threadIdx.x; j < k; j += ST)
        if (j >= got) out[j] = -1;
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
