/* Native gfx1201 in-card hot routed experts for the HIP card path (hot.zig).
 *
 * Design (benchmarked on R9700 / gfx1201, hitting up to 458 GB/s, 0 scratch spills, 9.2 KB LDS vs exl3.hip's 21.8 KB):
 *   - 4 waves split K across all 8 tiles (128 cols) in contiguous strips layout [nb, kt, 8, 4*K2].
 *   - Vectorized b128+b64 AS=1 global prefetch for K2=6 (b128 for K2=4) -> 768 B / 512 B per wave in 2 / 1 loads.
 *   - Direct gfx1201 trellis decode (Gfx12LaneWin<K2>, 0 inner ds_bpermute).
 *   - cu == 1 fast path uses v_dot2_f32_f16 (8 scalar accumulators); cu >= 2 uses native gfx1201 WMMA 16x16x16
 *     (all cu <= 8 member rows in one instruction, row-count invariant).
 *   - Union LDS (stage[4][320] aliases red_w[4][2][128]) cuts LDS to 9.2 KB.
 *   - Fast {4, 6} kernel pair (148-157 VGPRs, 0 spills) + generic 2..10 fallback selected by hot.zig at load time.
 *   - tf_ds_card_hot_split masks hot slots before publishX AND builds uids/ucount/members/mcount/active_p/row_hot_cnt
 *     in one 64-thread launch; tf_ds_card_hot_rot rotates only active_cnt slots; down skips y_slot/atomic when rcnt==1.
 */
#include "card_hip_prelude.cuh"
#include <stdint.h>

namespace tf_ds_card_hot {

#define TF_FI __device__ __forceinline__

constexpr int NE = 384;
constexpr int SLOTS = 6;
constexpr int HIDDEN_D = 5120;
constexpr int WIDTH_W = 2304;
constexpr int NB_GU = WIDTH_W / 128;   /* 18 */
constexpr int NB_DN = HIDDEN_D / 128;  /* 40 */
constexpr int KT_GU = HIDDEN_D / 16;   /* 320 */
constexpr int KT_DN = WIDTH_W / 16;    /* 144 */
constexpr int MAX_ROWS = 8;
constexpr int MAX_P = MAX_ROWS * SLOTS; /* 48 */
constexpr float HAD_SCALE = 0.08838834764831845f; /* 1 / sqrt(128) */

template <typename T>
TF_FI T* at(uint64_t p) { return reinterpret_cast<T*>(p); }

TF_FI float bf16_to_f(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
TF_FI float h2f(uint32_t b) { return tf_ds_card_f16_to_f32((uint16_t)b); }
TF_FI uint32_t f2h(float f) { return tf_ds_card_f32_to_f16_rn(f); }

TF_FI void fwht128(float (&v)[4], int lane) {
    const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c; v[1] = b + d; v[2] = a - c; v[3] = b - d;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor_sync(TF_DS_CARD_WARP_MASK, v[j], m);
            v[j] = (lane & m) ? o - v[j] : v[j] + o;
        }
}

TF_FI void ld_cg4(const float* p, float (&v)[4]) {
    const uint64_t* p64 = reinterpret_cast<const uint64_t*>(p);
    const uint64_t a = __hip_atomic_load(p64, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    const uint64_t b = __hip_atomic_load(p64 + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    v[0] = __uint_as_float((uint32_t)a);
    v[1] = __uint_as_float((uint32_t)(a >> 32));
    v[2] = __uint_as_float((uint32_t)b);
    v[3] = __uint_as_float((uint32_t)(b >> 32));
}

template <int K2>
__host__ __device__ constexpr int stream_end(int p) {
    return (K2 & 1) ? ((p + 1) * K2 - ((p + 1) & 1)) / 2 : (p + 1) * (K2 / 2);
}

template <int K2>
struct Gfx12LaneWin {
    static constexpr int TW = 4 * K2;
    static constexpr int D = stream_end<K2>(1) - stream_end<K2>(0);
    int hi[4], lo[4], sh[4];
    TF_FI explicit Gfx12LaneWin(int lane) {
        const int c = lane & 15, half = lane >> 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q = 2 * half + (i & 1);
            const int h = i >> 1;
            const int p0 = 32 * (c & 7) + 8 * q + 4 * (c >> 3) + 2 * h;
            const int s = (stream_end<K2>(p0) - 16 + 128 * K2) % (128 * K2);
            const int o = s & 31;
            hi[i] = s >> 5;
            lo[i] = o ? (hi[i] + 1) % TW : hi[i];
            sh[i] = (32 - o) & 31;
        }
    }
};

template <int D>
TF_FI uint32_t decode_pair_u32(uint32_t u) {
    return tf_ds_card_decode2_mul1(u >> 16, __builtin_amdgcn_ubfe(u, 16 - D, 16), 0x1eee1eeeu);
}

template <int K2>
TF_FI void decode_own(const uint32_t* tp, const Gfx12LaneWin<K2>& w, uint32_t (&bv)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
        bv[i] = decode_pair_u32<Gfx12LaneWin<K2>::D>(__builtin_amdgcn_alignbit(tp[w.hi[i]], tp[w.lo[i]], w.sh[i]));
}

typedef _Float16 h2_t __attribute__((ext_vector_type(2)));
TF_FI float dot2(uint32_t a, uint32_t b, float c) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(h2_t, a), __builtin_bit_cast(h2_t, b), c, false); // bitcast-ok: u32 to f16x2
}

union SharedBuf {
    uint32_t st[4][320];     /* 5,120 B: holds up to K2=10 */
    float red_w[4][2][128];  /* 4,096 B: 2 rows x 128 cols x 4 waves */
};

typedef uint32_t u32x4_t __attribute__((ext_vector_type(4)));
typedef uint32_t u32x2_t __attribute__((ext_vector_type(2)));

template <int K2>
TF_FI void load_strip_step(const uint32_t* words, int lane, uint32_t (&pf)[K2]) {
    if constexpr (K2 == 6) {
        const u32x4_t q = __builtin_nontemporal_load(tf_ds_card_gl(reinterpret_cast<const u32x4_t*>(words) + lane));
        const u32x2_t r = __builtin_nontemporal_load(tf_ds_card_gl(reinterpret_cast<const u32x2_t*>(words + 128) + lane));
        pf[0] = q[0]; pf[1] = q[1]; pf[2] = q[2]; pf[3] = q[3]; pf[4] = r[0]; pf[5] = r[1];
    } else if constexpr (K2 == 4) {
        const u32x4_t q = __builtin_nontemporal_load(tf_ds_card_gl(reinterpret_cast<const u32x4_t*>(words) + lane));
        pf[0] = q[0]; pf[1] = q[1]; pf[2] = q[2]; pf[3] = q[3];
    } else {
        const uint32_t* gp = tf_ds_card_gl(words);
#pragma unroll
        for (int i = 0; i < K2; ++i) pf[i] = __builtin_nontemporal_load(gp + i * 32 + lane);
    }
}

template <int K2>
TF_FI void store_strip_lds(uint32_t* st, int lane, const uint32_t (&pf)[K2]) {
    if constexpr (K2 == 6) {
        *reinterpret_cast<uint4*>(st + lane * 4) = make_uint4(pf[0], pf[1], pf[2], pf[3]);
        *reinterpret_cast<uint2*>(st + 128 + lane * 2) = make_uint2(pf[4], pf[5]);
    } else if constexpr (K2 == 4) {
        *reinterpret_cast<uint4*>(st + lane * 4) = make_uint4(pf[0], pf[1], pf[2], pf[3]);
    } else {
#pragma unroll
        for (int i = 0; i < K2; ++i) st[i * 32 + lane] = pf[i];
    }
}

/* 4 waves split K across all 8 tiles (128 cols) in strips layout [nb, kt, 8, 4*K2].
 * cu == 1 -> dot2 fast path; cu >= 2 -> native gfx1201 WMMA 16x16x16. */
template <int K2>
TF_FI void strip_ksplit_8t(const uint32_t* T_base, int nb, int KT, int kt_start, int per_split, const uint16_t* X, int K,
                           const int* rows_sh, int cu, SharedBuf& sh, float (*red_out)[128]) {
    constexpr int TW = 4 * K2, STRIDE_K = 8 * TW;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, rc = lane & 15, half = lane >> 4;
    const int per_warp = per_split >> 2;
    const int kt0 = kt_start + wave * per_warp;
    const uint32_t* words = T_base + ((size_t)nb * KT + kt0) * STRIDE_K;
    const Gfx12LaneWin<K2> lw(lane);
    uint32_t* const st = sh.st[wave];

    uint32_t pf[K2];
    if (per_warp > 0) {
        load_strip_step<K2>(words, lane, pf);
        words += STRIDE_K;
    }

    if (cu == 1) {
        const uint16_t* xrow = X + (size_t)rows_sh[0] * K + kt0 * 16 + 4 * half;
        float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        uint2 a_lo = make_uint2(0u, 0u), a_hi = make_uint2(0u, 0u);
        if (per_warp > 0) {
            a_lo = *tf_ds_card_gl(reinterpret_cast<const uint2*>(xrow));
            a_hi = *tf_ds_card_gl(reinterpret_cast<const uint2*>(xrow + 8));
            xrow += 16;
        }
#pragma unroll 1
        for (int j = 0; j < per_warp; ++j) {
            store_strip_lds<K2>(st, lane, pf);
            const uint2 xl = a_lo, xh = a_hi;
            if (j + 1 < per_warp) {
                load_strip_step<K2>(words, lane, pf);
                words += STRIDE_K;
                a_lo = *tf_ds_card_gl(reinterpret_cast<const uint2*>(xrow));
                a_hi = *tf_ds_card_gl(reinterpret_cast<const uint2*>(xrow + 8));
                xrow += 16;
            }
            tf_ds_card_lds_fence();
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                uint32_t b[4];
                decode_own<K2>(st + t * TW, lw, b);
                float a = dot2(b[0], xl.x, s[t]);
                a = dot2(b[1], xl.y, a);
                a = dot2(b[2], xh.x, a);
                s[t] = dot2(b[3], xh.y, a);
            }
            __builtin_amdgcn_wave_barrier();
        }
        float sum8[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float o = __uint_as_float(__builtin_amdgcn_permlanex16(__float_as_uint(s[t]), __float_as_uint(s[t]), 0x76543210u, 0xfedcba98u, false, false));
            sum8[t] = s[t] + o;
        }
        __syncthreads();
        if (half == 0) {
#pragma unroll
            for (int t = 0; t < 8; ++t) sh.red_w[wave][0][t * 16 + rc] = sum8[t];
        }
        __syncthreads();
        const int col = threadIdx.x;
        red_out[0][col] = (sh.red_w[0][0][col] + sh.red_w[1][0][col]) + (sh.red_w[2][0][col] + sh.red_w[3][0][col]);
    } else {
        const int p_lane = rows_sh[min(rc, cu - 1)];
        const uint16_t* xrow = X + (size_t)p_lane * K + kt0 * 16 + 4 * half;
        tf_card_f32x8 acc[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) acc[t] = (tf_card_f32x8){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        uint2 a_lo = make_uint2(0u, 0u), a_hi = make_uint2(0u, 0u);
        if (per_warp > 0) {
            a_lo = *tf_ds_card_gl(reinterpret_cast<const uint2*>(xrow));
            a_hi = *tf_ds_card_gl(reinterpret_cast<const uint2*>(xrow + 8));
            xrow += 16;
        }
#pragma unroll 1
        for (int j = 0; j < per_warp; ++j) {
            store_strip_lds<K2>(st, lane, pf);
            const tf_card_f16x8 fa = __builtin_bit_cast(tf_card_f16x8, tf_card_u32x4{a_lo.x, a_lo.y, a_hi.x, a_hi.y}); // bitcast-ok: gfx1201 wmma A pack
            if (j + 1 < per_warp) {
                load_strip_step<K2>(words, lane, pf);
                words += STRIDE_K;
                a_lo = *tf_ds_card_gl(reinterpret_cast<const uint2*>(xrow));
                a_hi = *tf_ds_card_gl(reinterpret_cast<const uint2*>(xrow + 8));
                xrow += 16;
            }
            tf_ds_card_lds_fence();
            const tf_card_f32x8 z = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                uint32_t b[4];
                decode_own<K2>(st + t * TW, lw, b);
                acc[t] += __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                    fa, __builtin_bit_cast(tf_card_f16x8, tf_card_u32x4{b[0], b[1], b[2], b[3]}), z); // bitcast-ok: gfx1201 wmma B pack
            }
            __builtin_amdgcn_wave_barrier();
        }
        __syncthreads();
        for (int r0 = 0; r0 < cu; r0 += 2) {
            if (r0 > 0) __syncthreads();
            if (half == 0) {
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    sh.red_w[wave][0][t * 16 + rc] = acc[t][r0];
                    if (r0 + 1 < cu) sh.red_w[wave][1][t * 16 + rc] = acc[t][r0 + 1];
                }
            }
            __syncthreads();
            const int col = threadIdx.x;
            red_out[r0][col] = (sh.red_w[0][0][col] + sh.red_w[1][0][col]) + (sh.red_w[2][0][col] + sh.red_w[3][0][col]);
            if (r0 + 1 < cu)
                red_out[r0 + 1][col] = (sh.red_w[0][1][col] + sh.red_w[1][1][col]) + (sh.red_w[2][1][col] + sh.red_w[3][1][col]);
        }
    }
}

template <bool ONLY_4_6>
TF_FI void strip_dispatch(int k2, const uint32_t* T_base, int nb, int KT, int kt_start, int per_split, const uint16_t* X,
                          int K, const int* rows_sh, int cu, SharedBuf& sh, float (*red_out)[128]) {
    if constexpr (ONLY_4_6) {
        if (k2 == 6) strip_ksplit_8t<6>(T_base, nb, KT, kt_start, per_split, X, K, rows_sh, cu, sh, red_out);
        else if (k2 == 4) strip_ksplit_8t<4>(T_base, nb, KT, kt_start, per_split, X, K, rows_sh, cu, sh, red_out);
        else __builtin_trap();
    } else {
        switch (k2) {
            case 2:  strip_ksplit_8t<2>(T_base, nb, KT, kt_start, per_split, X, K, rows_sh, cu, sh, red_out); break;
            case 3:  strip_ksplit_8t<3>(T_base, nb, KT, kt_start, per_split, X, K, rows_sh, cu, sh, red_out); break;
            case 4:  strip_ksplit_8t<4>(T_base, nb, KT, kt_start, per_split, X, K, rows_sh, cu, sh, red_out); break;
            case 5:  strip_ksplit_8t<5>(T_base, nb, KT, kt_start, per_split, X, K, rows_sh, cu, sh, red_out); break;
            case 6:  strip_ksplit_8t<6>(T_base, nb, KT, kt_start, per_split, X, K, rows_sh, cu, sh, red_out); break;
            case 7:  strip_ksplit_8t<7>(T_base, nb, KT, kt_start, per_split, X, K, rows_sh, cu, sh, red_out); break;
            case 8:  strip_ksplit_8t<8>(T_base, nb, KT, kt_start, per_split, X, K, rows_sh, cu, sh, red_out); break;
            case 9:  strip_ksplit_8t<9>(T_base, nb, KT, kt_start, per_split, X, K, rows_sh, cu, sh, red_out); break;
            case 10: strip_ksplit_8t<10>(T_base, nb, KT, kt_start, per_split, X, K, rows_sh, cu, sh, red_out); break;
            default: __builtin_trap();
        }
    }
}

/* ---- kernel argument structs (matched by hot.zig comptime layout checks) ---- */

struct SplitArgs {
    uint64_t pick;        // int32 [rows, 6] in/out (hot slots masked to -1)
    uint64_t wts;         // float [rows, 6] in/out (hot slots masked to 0.0f)
    uint64_t hot_map;     // int16 [384] for this layer (-1 cold, 1..E_hot hot)
    uint64_t hot_pick;    // int32 [rows, 6] out (0..E_hot-1 or -1)
    uint64_t hot_wts;     // float [rows, 6] out
    uint64_t uids;        // int32 [max_p] out
    uint64_t ucount;      // int32 [1] out
    uint64_t members;     // int32 [max_p * max_rows] out (p = row*6 + slot)
    uint64_t mcount;      // int32 [max_p] out
    uint64_t active_p;    // int32 [max_p] out (active p indices for hot_rot)
    uint64_t active_cnt;  // int32 [1] out
    uint64_t row_hot_cnt; // int32 [max_rows] out
    uint64_t epoch;       // int32 [1] in/out (++epoch)
    uint64_t ctl;         // int32 [2] out
    uint64_t stats;       // uint64 [2] optional ([0]+=hot_slots, [1]+=total_slots)
    uint32_t rows;
    uint32_t max_hot;
    uint32_t e_hot;
    uint32_t pad0;
};

struct RotArgs {
    uint64_t xF;          // bf16 [rows, 5120]
    uint64_t hot_pick;    // int32 [rows, 6]
    uint64_t active_p;    // int32 [max_p]
    uint64_t active_cnt;  // int32 [1]
    uint64_t suh_g;       // fp16 [e_hot, 5120]
    uint64_t suh_u;       // fp16 [e_hot, 5120]
    uint64_t xg;          // fp16 [max_p, 5120]
    uint64_t xu;          // fp16 [max_p, 5120]
};

struct RunArgs {
    uint64_t xg;          // fp16 [max_p, 5120]
    uint64_t xu;          // fp16 [max_p, 5120]
    uint64_t xd;          // fp16 [max_p, 2304]
    uint64_t tp_g;        // uint64 [e_hot]
    uint64_t tp_u;        // uint64 [e_hot]
    uint64_t tp_d;        // uint64 [e_hot]
    uint64_t k2_g;        // int32 [e_hot]
    uint64_t k2_u;        // int32 [e_hot]
    uint64_t k2_d;        // int32 [e_hot]
    uint64_t svh_g;       // fp16 [e_hot, 2304]
    uint64_t svh_u;       // fp16 [e_hot, 2304]
    uint64_t suh_d;       // fp16 [e_hot, 2304]
    uint64_t svh_d;       // fp16 [e_hot, 5120]
    uint64_t uids;        // int32 [max_p]
    uint64_t ucount;      // int32 [1]
    uint64_t members;     // int32 [max_p * 8]
    uint64_t mcount;      // int32 [max_p]
    uint64_t hot_pick;    // int32 [rows, 6]
    uint64_t hot_wts;     // float [rows, 6]
    uint64_t row_hot_cnt; // int32 [8]
    uint64_t z;           // float [2 * skg * p * 2304]
    uint64_t y_slot;      // float [max_p * 5120]
    uint64_t g_shared;    // float [rows, 5120] in/out
    uint64_t cnt_gu;      // int32 [max_p * 18]
    uint64_t cnt_d;       // int32 [8 * 40]
    uint64_t ready;       // int32 [max_p]
    uint64_t ready_cnt;   // int32 [max_p]
    uint64_t epoch;       // int32 [1]
    uint64_t ctl;         // int32 [2]
    int32_t rows;
    int32_t skg;
    int32_t p;            // rows * 6
    int32_t pad0;
};

template <bool ONLY_4_6>
TF_FI void gu_body(const RunArgs& a) {
    const int nu = *tf_ds_card_gl(at<const int32_t>(a.ucount));
    const int u = blockIdx.x;
    if (u >= nu) return;

    __shared__ __align__(16) SharedBuf sh;
    __shared__ __align__(16) float red[MAX_ROWS][128];
    __shared__ int rows_sh[MAX_ROWS];
    __shared__ int last_sh;

    const int by = blockIdx.y;
    const int split = blockIdx.z % a.skg;
    const int mat = blockIdx.z / a.skg;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e = *tf_ds_card_gl(at<const int32_t>(a.uids) + u);
    const int cu = *tf_ds_card_gl(at<const int32_t>(a.mcount) + u);
    if (cu <= 0) return;
    if (threadIdx.x < cu) rows_sh[threadIdx.x] = *tf_ds_card_gl(at<const int32_t>(a.members) + u * MAX_ROWS + threadIdx.x);
    __syncthreads();

    const uint32_t* T_base = reinterpret_cast<const uint32_t*>(*tf_ds_card_gl(at<const uint64_t>(mat ? a.tp_u : a.tp_g) + e));
    const int k2 = *tf_ds_card_gl(at<const int32_t>(mat ? a.k2_u : a.k2_g) + e);
    const uint16_t* X = at<const uint16_t>(mat ? a.xu : a.xg);
    const int per_split = KT_GU / a.skg, kt0 = split * per_split;
    strip_dispatch<ONLY_4_6>(k2, T_base, by, KT_GU, kt0, per_split, X, HIDDEN_D, rows_sh, cu, sh, red);
    __syncthreads();

    const int col0 = by * 128;
    float* Z = at<float>(a.z);
    for (int m = warp; m < cu; m += 4) {
        const int pm = rows_sh[m];
        *tf_ds_card_glw(reinterpret_cast<float4*>(Z + (((size_t)(mat * a.skg + split) * a.p + pm) * WIDTH_W + col0 + 4 * lane))) =
            *reinterpret_cast<const float4*>(&red[m][4 * lane]);
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        int* c = at<int>(a.cnt_gu) + u * NB_GU + by;
        last_sh = (atomicAdd(c, 1) == 2 * a.skg - 1);
        if (last_sh) *c = 0;
    }
    __syncthreads();
    if (!last_sh) return;

    __threadfence();
    const int n = col0 + 4 * lane;
    const uint2 sg2 = *tf_ds_card_gl(reinterpret_cast<const uint2*>(at<const uint16_t>(a.svh_g) + (size_t)e * WIDTH_W + n));
    const uint2 su2 = *tf_ds_card_gl(reinterpret_cast<const uint2*>(at<const uint16_t>(a.svh_u) + (size_t)e * WIDTH_W + n));
    const uint2 sd2 = *tf_ds_card_gl(reinterpret_cast<const uint2*>(at<const uint16_t>(a.suh_d) + (size_t)e * WIDTH_W + n));
    const float sg[4] = {h2f(sg2.x & 0xffffu), h2f(sg2.x >> 16), h2f(sg2.y & 0xffffu), h2f(sg2.y >> 16)};
    const float su[4] = {h2f(su2.x & 0xffffu), h2f(su2.x >> 16), h2f(su2.y & 0xffffu), h2f(su2.y >> 16)};
    const float sd[4] = {h2f(sd2.x & 0xffffu), h2f(sd2.x >> 16), h2f(sd2.y & 0xffffu), h2f(sd2.y >> 16)};

    for (int m = warp; m < cu; m += 4) {
        const int pm = rows_sh[m];
        float gv[4] = {0.f, 0.f, 0.f, 0.f}, uv[4] = {0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < a.skg; ++s) {
            float tg[4], tu[4];
            ld_cg4(Z + (((size_t)(0 * a.skg + s) * a.p + pm) * WIDTH_W + n), tg);
            ld_cg4(Z + (((size_t)(1 * a.skg + s) * a.p + pm) * WIDTH_W + n), tu);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                gv[j] += tg[j];
                uv[j] += tu[j];
            }
        }
        fwht128(gv, lane);
        fwht128(uv, lane);
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float gg = fminf(gv[j] * HAD_SCALE * sg[j], 10.0f);
            const float uu = fminf(fmaxf(uv[j] * HAD_SCALE * su[j], -10.0f), 10.0f);
            v[j] = __fdiv_rn(gg, 1.0f + expf(-gg)) * uu * sd[j];
        }
        fwht128(v, lane);
        uint32_t ho[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) ho[j] = f2h(v[j] * HAD_SCALE);
        *tf_ds_card_glw(reinterpret_cast<uint2*>(at<uint16_t>(a.xd) + (size_t)pm * WIDTH_W + n)) =
            make_uint2(ho[0] | (ho[1] << 16), ho[2] | (ho[3] << 16));
    }
}

template <bool ONLY_4_6>
TF_FI void dn_body(const RunArgs& a) {
    const int nu = *tf_ds_card_gl(at<const int32_t>(a.ucount));
    const int u = blockIdx.x;
    if (u >= nu) return;

    __shared__ __align__(16) SharedBuf sh;
    __shared__ __align__(16) float red[MAX_ROWS][128];
    __shared__ int rows_sh[MAX_ROWS];

    const int by = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e = *tf_ds_card_gl(at<const int32_t>(a.uids) + u);
    const int cu = *tf_ds_card_gl(at<const int32_t>(a.mcount) + u);
    if (cu <= 0) return;
    if (threadIdx.x < cu) rows_sh[threadIdx.x] = *tf_ds_card_gl(at<const int32_t>(a.members) + u * MAX_ROWS + threadIdx.x);
    __syncthreads();

    const uint32_t* T_base = reinterpret_cast<const uint32_t*>(*tf_ds_card_gl(at<const uint64_t>(a.tp_d) + e));
    const int k2 = *tf_ds_card_gl(at<const int32_t>(a.k2_d) + e);
    const uint16_t* X = at<const uint16_t>(a.xd);
    strip_dispatch<ONLY_4_6>(k2, T_base, by, KT_DN, 0, KT_DN, X, WIDTH_W, rows_sh, cu, sh, red);
    __syncthreads();

    const int n = by * 128 + 4 * lane;
    const uint2 sv2 = *tf_ds_card_gl(reinterpret_cast<const uint2*>(at<const uint16_t>(a.svh_d) + (size_t)e * HIDDEN_D + n));
    const float sv[4] = {h2f(sv2.x & 0xffffu), h2f(sv2.x >> 16), h2f(sv2.y & 0xffffu), h2f(sv2.y >> 16)};
    float* y_slot = at<float>(a.y_slot);
    float* g_shared = at<float>(a.g_shared);
    const int32_t* hpick = at<const int32_t>(a.hot_pick);
    const float* hwts = at<const float>(a.hot_wts);
    const int32_t* rhot = at<const int32_t>(a.row_hot_cnt);

    for (int m = warp; m < cu; m += 4) {
        const int pm = rows_sh[m];
        const int r = pm / SLOTS;
        const float4 u4 = *reinterpret_cast<const float4*>(&red[m][4 * lane]);
        float v[4] = {u4.x, u4.y, u4.z, u4.w};
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = v[j] * HAD_SCALE * sv[j];

        const int target = *tf_ds_card_gl(rhot + r);
        if (target == 1) {
            const float w = *tf_ds_card_gl(hwts + pm);
            float* gp = g_shared + (size_t)r * HIDDEN_D + n;
            const float4 g4 = *tf_ds_card_gl(reinterpret_cast<const float4*>(gp));
            *tf_ds_card_glw(reinterpret_cast<float4*>(gp)) = make_float4(
                fmaf(w, v[0], 0.f) + g4.x, fmaf(w, v[1], 0.f) + g4.y,
                fmaf(w, v[2], 0.f) + g4.z, fmaf(w, v[3], 0.f) + g4.w);
            continue;
        }

        *tf_ds_card_glw(reinterpret_cast<float4*>(y_slot + (size_t)pm * HIDDEN_D + n)) = make_float4(v[0], v[1], v[2], v[3]);
        __threadfence();
        int last = 0;
        if (lane == 0) {
            int* c = at<int>(a.cnt_d) + r * NB_DN + by;
            const int before = atomicAdd(c, 1);
            last = (before == target - 1);
            if (last) *c = 0;
        }
        last = __shfl_sync(TF_DS_CARD_WARP_MASK, last, 0);
        if (!last) continue;

        __threadfence();
        float a4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int q = 0; q < SLOTS; ++q) {
            const int pq = r * SLOTS + q;
            if (*tf_ds_card_gl(hpick + pq) >= 0) {
                const float w = *tf_ds_card_gl(hwts + pq);
                float yv[4];
                ld_cg4(y_slot + (size_t)pq * HIDDEN_D + n, yv);
#pragma unroll
                for (int j = 0; j < 4; ++j) a4[j] = fmaf(w, yv[j], a4[j]);
            }
        }
        float* gp = g_shared + (size_t)r * HIDDEN_D + n;
        const float4 g4 = *tf_ds_card_gl(reinterpret_cast<const float4*>(gp));
        *tf_ds_card_glw(reinterpret_cast<float4*>(gp)) = make_float4(a4[0] + g4.x, a4[1] + g4.y, a4[2] + g4.z, a4[3] + g4.w);
    }
}

}  // namespace tf_ds_card_hot

using namespace tf_ds_card_hot;

/* 1 block x 64 threads: masks pick/wts before publishX + builds uids/ucount/members/mcount/active_p/row_hot_cnt. */
extern "C" __global__ void __launch_bounds__(64) tf_ds_card_hot_split(SplitArgs a) {
    __shared__ int sp[MAX_P];
    __shared__ int first_sh[MAX_P];
    __shared__ int used_sh;
    __shared__ int active_sh;

    const uint32_t tid = threadIdx.x;
    const int n = (int)(a.rows * SLOTS);

    if (tid < a.rows) {
        int32_t* pick = at<int32_t>(a.pick) + tid * SLOTS;
        float* wts = at<float>(a.wts) + tid * SLOTS;
        const int16_t* hmap = at<const int16_t>(a.hot_map);
        int32_t* hpick = at<int32_t>(a.hot_pick) + tid * SLOTS;
        float* hwts = at<float>(a.hot_wts) + tid * SLOTS;
        uint32_t taken = 0;
#pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
            const int32_t eid = *tf_ds_card_gl(&pick[s]);
            const float w = *tf_ds_card_gl(&wts[s]);
            int32_t hslot = -1;
            if (eid >= 0 && eid < NE && taken < a.max_hot && a.e_hot > 0) {
                const int32_t p = (int32_t)*tf_ds_card_gl(&hmap[eid]);
                if (p > 0 && (uint32_t)(p - 1) < a.e_hot) {
                    hslot = p - 1;
                    taken += 1;
                }
            }
            if (hslot >= 0) {
                *tf_ds_card_glw(&hpick[s]) = hslot;
                *tf_ds_card_glw(&hwts[s]) = w;
                *tf_ds_card_glw(&pick[s]) = -1;
                *tf_ds_card_glw(&wts[s]) = 0.0f;
            } else {
                *tf_ds_card_glw(&hpick[s]) = -1;
                *tf_ds_card_glw(&hwts[s]) = 0.0f;
            }
            sp[tid * SLOTS + s] = hslot;
        }
        *tf_ds_card_glw(at<int32_t>(a.row_hot_cnt) + tid) = (int32_t)taken;
        if (a.stats) {
            unsigned long long* st = at<unsigned long long>(a.stats);
            atomicAdd(&st[0], (unsigned long long)taken);
            atomicAdd(&st[1], (unsigned long long)SLOTS);
        }
    }
    if (tid == 0) {
        used_sh = 0;
        active_sh = 0;
    }
    __syncthreads();

    if ((int)tid < n) {
        const int e = sp[tid];
        int f = (e >= 0);
        for (int j = 0; f && j < (int)tid; ++j) f = (sp[j] != e);
        first_sh[tid] = f;
        if (e >= 0) {
            int ap = 0;
            for (int j = 0; j < (int)tid; ++j) ap += (sp[j] >= 0);
            *tf_ds_card_glw(at<int32_t>(a.active_p) + ap) = (int32_t)tid;
            atomicAdd(&active_sh, 1);
        }
    }
    __syncthreads();

    if ((int)tid < n) {
        const int e = sp[tid];
        if (e >= 0) {
            int place = 0, pos = 0, tot = 0;
            for (int j = 0; j < n; ++j) {
                const int ej = sp[j];
                place += (first_sh[j] && ej < e);
                tot += (ej == e);
                pos += (ej == e && j < (int)tid);
            }
            *tf_ds_card_glw(at<int32_t>(a.members) + place * MAX_ROWS + pos) = (int32_t)tid;
            if (first_sh[tid]) {
                *tf_ds_card_glw(at<int32_t>(a.uids) + place) = e;
                *tf_ds_card_glw(at<int32_t>(a.mcount) + place) = tot;
                atomicAdd(&used_sh, 1);
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        *tf_ds_card_glw(at<int32_t>(a.ucount)) = used_sh;
        *tf_ds_card_glw(at<int32_t>(a.active_cnt)) = active_sh;
        int32_t* ep = at<int32_t>(a.epoch);
        *tf_ds_card_glw(ep) = *tf_ds_card_gl(ep) + 1;
        int32_t* ctl = at<int32_t>(a.ctl);
        *tf_ds_card_glw(ctl + 0) = 0;
        *tf_ds_card_glw(ctl + 1) = 0;
    }
}

/* 64 blocks x 128 threads (256 warps): rotates only the active_cnt hot slots into xg/xu. */
extern "C" __global__ void __launch_bounds__(128) tf_ds_card_hot_rot(RotArgs a) {
    const int n_act = *tf_ds_card_gl(at<const int32_t>(a.active_cnt));
    if (n_act <= 0) return;
    const int warp_id = (blockIdx.x << 2) + (threadIdx.x >> 5);
    const int n_warps = gridDim.x << 2;
    const int lane = threadIdx.x & 31;
    const int total = n_act * NB_DN * 2;

    for (int task = warp_id; task < total; task += n_warps) {
        const int slot_i = task / (NB_DN * 2);
        const int rem = task % (NB_DN * 2);
        const int mat = rem / NB_DN;
        const int blk = rem % NB_DN;
        const int p = *tf_ds_card_gl(at<const int32_t>(a.active_p) + slot_i);
        const int row = p / SLOTS;
        const int e = *tf_ds_card_gl(at<const int32_t>(a.hot_pick) + p);
        const int col = blk * 128 + 4 * lane;

        const uint2 x2 = *tf_ds_card_gl(reinterpret_cast<const uint2*>(at<const uint16_t>(a.xF) + (size_t)row * HIDDEN_D + col));
        const uint2 s2 = *tf_ds_card_gl(reinterpret_cast<const uint2*>(at<const uint16_t>(mat ? a.suh_u : a.suh_g) + (size_t)e * HIDDEN_D + col));
        float v[4] = {
            bf16_to_f((uint16_t)(x2.x & 0xffffu)) * h2f(s2.x & 0xffffu),
            bf16_to_f((uint16_t)(x2.x >> 16))     * h2f(s2.x >> 16),
            bf16_to_f((uint16_t)(x2.y & 0xffffu)) * h2f(s2.y & 0xffffu),
            bf16_to_f((uint16_t)(x2.y >> 16))     * h2f(s2.y >> 16),
        };
        fwht128(v, lane);
        uint32_t ho[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) ho[j] = f2h(v[j] * HAD_SCALE);
        *tf_ds_card_glw(reinterpret_cast<uint2*>(at<uint16_t>(mat ? a.xu : a.xg) + (size_t)p * HIDDEN_D + col)) =
            make_uint2(ho[0] | (ho[1] << 16), ho[2] | (ho[3] << 16));
    }
}

extern "C" __global__ void __launch_bounds__(128) tf_ds_card_hot_gu(RunArgs a) { gu_body<true>(a); }
extern "C" __global__ void __launch_bounds__(128) tf_ds_card_hot_dn(RunArgs a) { dn_body<true>(a); }
extern "C" __global__ void __launch_bounds__(128) tf_ds_card_hot_gu_any(RunArgs a) { gu_body<false>(a); }
extern "C" __global__ void __launch_bounds__(128) tf_ds_card_hot_dn_any(RunArgs a) { dn_body<false>(a); }

/* ========================================================================================================
 * Prefill (CARD_PREFILL=1) in-card shared + hot routed experts (TF_DS_CARD_FILL_HOT).
 * Reuses hot.zig's already-resident strips [nb, kt, 8, 4*K2] and fill_card.zig's q.b.work scratch.
 * ======================================================================================================== */

namespace tf_ds_card_fill_hot {
using namespace tf_ds_card_hot;

constexpr int FILL_NM = 64;
constexpr int FILL_MAX_E = 128;

struct FillHotArgs {
    uint64_t xF;        /* bf16 [rows, 5120] */
    uint64_t hot_map;   /* int16 [384] for this layer */
    uint64_t pick;      /* int32 [rows, 6] (in: router ids; out: e_hot or -1) */
    uint64_t wts;       /* fp32 [rows, 6] */
    uint64_t order;     /* int32 [rows * 6] */
    uint64_t jobs;      /* int32 [3 * maxjobs] */
    uint64_t meta;      /* int32 [512]: [510]=njobs, [511]=total_hot */
    uint64_t xg;        /* fp16 [rows * 6, 5120] */
    uint64_t xu;        /* fp16 [rows * 6, 5120] */
    uint64_t xd;        /* fp16 [rows * 6, 2304] */
    uint64_t g_card;    /* fp32 [rows, 5120] (accumulated into) */
    uint64_t tp_g;      /* uint64 [e_hot] */
    uint64_t tp_u;      /* uint64 [e_hot] */
    uint64_t tp_d;      /* uint64 [e_hot] */
    uint64_t k2_g;      /* int32 [e_hot] */
    uint64_t k2_u;      /* int32 [e_hot] */
    uint64_t k2_d;      /* int32 [e_hot] */
    uint64_t suh_g;     /* fp16 [e_hot, 5120] */
    uint64_t suh_u;     /* fp16 [e_hot, 5120] */
    uint64_t svh_g;     /* fp16 [e_hot, 2304] */
    uint64_t svh_u;     /* fp16 [e_hot, 2304] */
    uint64_t suh_d;     /* fp16 [e_hot, 2304] */
    uint64_t svh_d;     /* fp16 [e_hot, 5120] */
    int32_t rows;
    int32_t e_hot;
    int32_t max_hot;
    int32_t maxjobs;
};

static_assert(sizeof(FillHotArgs) == 200, "FillHotArgs size");

/* Exact aux_gate.hip fp16 -> (hi bf16, lo bf16) split for bit-matched router logits. */
typedef _Float16 h8_t __attribute__((ext_vector_type(8)));
TF_FI void split8_fp16(u32x4_t raw, u32x4_t& hi, u32x4_t& lo) {
    h8_t h = __builtin_bit_cast(h8_t, raw); // bitcast-ok: u32x4 to fp16x8
    uint32_t hb[8], lb[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float f = (float)h[i];
        const uint32_t t = __float_as_uint(f) & 0xFFFF0000u;
        hb[i] = t >> 16;
        lb[i] = __float_as_uint(f - __uint_as_float(t)) >> 16;
    }
    hi = u32x4_t{hb[0] | (hb[1] << 16), hb[2] | (hb[3] << 16), hb[4] | (hb[5] << 16), hb[6] | (hb[7] << 16)};
    lo = u32x4_t{lb[0] | (lb[1] << 16), lb[2] | (lb[3] << 16), lb[4] | (lb[5] << 16), lb[6] | (lb[7] << 16)};
}

TF_FI tf_card_s16x8 load_bf16_frag(const uint16_t* row16, int half) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(row16) + 2 * half;
    const uint2 lo = *reinterpret_cast<const uint2*>(p);
    const uint2 hi = *reinterpret_cast<const uint2*>(p + 4);
    return __builtin_bit_cast(tf_card_s16x8, tf_card_u32x4{lo.x, lo.y, hi.x, hi.y}); // bitcast-ok: gfx1201 bf16 wmma frag
}

template <int K2>
TF_FI void load_2tiles_nt(const uint32_t* p, int lane, uint32_t* dst) {
    constexpr int TW = 4 * K2;
    if constexpr (K2 == 6) {
        if (lane < 12) {
            const u32x4_t q = __builtin_nontemporal_load(tf_ds_card_gl(reinterpret_cast<const u32x4_t*>(p) + lane));
            *reinterpret_cast<u32x4_t*>(dst + lane * 4) = q;
        }
    } else if constexpr (K2 == 4) {
        if (lane < 8) {
            const u32x4_t q = __builtin_nontemporal_load(tf_ds_card_gl(reinterpret_cast<const u32x4_t*>(p) + lane));
            *reinterpret_cast<u32x4_t*>(dst + lane * 4) = q;
        }
    } else {
        const uint32_t* gp = tf_ds_card_gl(p);
        for (int i = lane; i < 2 * TW; i += 32) dst[i] = __builtin_nontemporal_load(gp + i);
    }
}

template <int K2, int RB>
TF_FI void fill_kloop_rb(const uint32_t* wbase, int KT, const uint16_t* xbase, int K, int n,
                         uint32_t* w_lds, tf_card_f32x8 (&acc)[2][4], int lane) {
    constexpr int TW = 4 * K2;
    constexpr int KSTRIDE = 8 * TW;
    const int rc = lane & 15, half = lane >> 4;
    const Gfx12LaneWin<K2> lw(lane);
    const uint16_t* xr[RB];
#pragma unroll
    for (int rb = 0; rb < RB; ++rb) {
        const int r = rb * 16 + rc;
        xr[rb] = xbase + (size_t)(r < n ? r : n - 1) * K + 4 * half;
    }
    const uint32_t* wp = wbase;
    if constexpr (K2 == 6 || K2 == 4) {
        constexpr int NL = (K2 == 6) ? 12 : 8;
        u32x4_t pf = u32x4_t{0, 0, 0, 0};
        if (lane < NL && KT > 0) pf = __builtin_nontemporal_load(tf_ds_card_gl(reinterpret_cast<const u32x4_t*>(wp) + lane));
        wp += KSTRIDE;
#pragma unroll 1
        for (int kt = 0; kt < KT; ++kt) {
            if (lane < NL) *reinterpret_cast<u32x4_t*>(w_lds + lane * 4) = pf;
            tf_ds_card_lds_fence();
            if (lane < NL && kt + 1 < KT)
                pf = __builtin_nontemporal_load(tf_ds_card_gl(reinterpret_cast<const u32x4_t*>(wp) + lane));
            wp += KSTRIDE;
            tf_card_f16x8 fb[2];
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                uint32_t bv[4];
                decode_own<K2>(w_lds + t * TW, lw, bv);
                fb[t] = __builtin_bit_cast(tf_card_f16x8, tf_card_u32x4{bv[0], bv[1], bv[2], bv[3]}); // bitcast-ok: gfx1201 wmma B
            }
#pragma unroll
            for (int rb = 0; rb < RB; ++rb) {
                const uint2 a_lo = *tf_ds_card_gl(reinterpret_cast<const uint2*>(xr[rb] + kt * 16));
                const uint2 a_hi = *tf_ds_card_gl(reinterpret_cast<const uint2*>(xr[rb] + kt * 16 + 8));
                const tf_card_f16x8 fa = __builtin_bit_cast(tf_card_f16x8, tf_card_u32x4{a_lo.x, a_lo.y, a_hi.x, a_hi.y}); // bitcast-ok: gfx1201 wmma A
                const tf_card_f32x8 z = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                acc[0][rb] += __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa, fb[0], z);
                acc[1][rb] += __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa, fb[1], z);
            }
        }
    } else {
#pragma unroll 1
        for (int kt = 0; kt < KT; ++kt) {
            load_2tiles_nt<K2>(wp, lane, w_lds);
            wp += KSTRIDE;
            tf_ds_card_lds_fence();
            tf_card_f16x8 fb[2];
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                uint32_t bv[4];
                decode_own<K2>(w_lds + t * TW, lw, bv);
                fb[t] = __builtin_bit_cast(tf_card_f16x8, tf_card_u32x4{bv[0], bv[1], bv[2], bv[3]}); // bitcast-ok: gfx1201 wmma B
            }
#pragma unroll
            for (int rb = 0; rb < RB; ++rb) {
                const uint2 a_lo = *tf_ds_card_gl(reinterpret_cast<const uint2*>(xr[rb] + kt * 16));
                const uint2 a_hi = *tf_ds_card_gl(reinterpret_cast<const uint2*>(xr[rb] + kt * 16 + 8));
                const tf_card_f16x8 fa = __builtin_bit_cast(tf_card_f16x8, tf_card_u32x4{a_lo.x, a_lo.y, a_hi.x, a_hi.y}); // bitcast-ok: gfx1201 wmma A
                const tf_card_f32x8 z = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                acc[0][rb] += __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa, fb[0], z);
                acc[1][rb] += __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa, fb[1], z);
            }
        }
    }
}

template <int K2>
TF_FI void fill_kloop_dispatch(int RB, const uint32_t* wbase, int KT, const uint16_t* xbase, int K, int n,
                               uint32_t* w_lds, tf_card_f32x8 (&acc)[2][4], int lane) {
    switch (RB) {
        case 1: fill_kloop_rb<K2, 1>(wbase, KT, xbase, K, n, w_lds, acc, lane); break;
        case 2: fill_kloop_rb<K2, 2>(wbase, KT, xbase, K, n, w_lds, acc, lane); break;
        case 3: fill_kloop_rb<K2, 3>(wbase, KT, xbase, K, n, w_lds, acc, lane); break;
        default: fill_kloop_rb<K2, 4>(wbase, KT, xbase, K, n, w_lds, acc, lane); break;
    }
}

template <bool ONLY_4_6>
TF_FI void fill_kloop_k2(int k2, int RB, const uint32_t* T, int strip, int wc, int KT,
                         const uint16_t* xbase, int K, int n, uint32_t* w_lds, tf_card_f32x8 (&acc)[2][4], int lane) {
    const uint32_t* wbase = T + ((size_t)strip * KT * 8 + 2 * wc) * (4 * k2);
    if constexpr (ONLY_4_6) {
        if (k2 == 6) fill_kloop_dispatch<6>(RB, wbase, KT, xbase, K, n, w_lds, acc, lane);
        else fill_kloop_dispatch<4>(RB, wbase, KT, xbase, K, n, w_lds, acc, lane);
    } else {
        switch (k2) {
            case 2:  fill_kloop_dispatch<2>(RB, wbase, KT, xbase, K, n, w_lds, acc, lane); break;
            case 3:  fill_kloop_dispatch<3>(RB, wbase, KT, xbase, K, n, w_lds, acc, lane); break;
            case 4:  fill_kloop_dispatch<4>(RB, wbase, KT, xbase, K, n, w_lds, acc, lane); break;
            case 5:  fill_kloop_dispatch<5>(RB, wbase, KT, xbase, K, n, w_lds, acc, lane); break;
            case 6:  fill_kloop_dispatch<6>(RB, wbase, KT, xbase, K, n, w_lds, acc, lane); break;
            case 7:  fill_kloop_dispatch<7>(RB, wbase, KT, xbase, K, n, w_lds, acc, lane); break;
            case 8:  fill_kloop_dispatch<8>(RB, wbase, KT, xbase, K, n, w_lds, acc, lane); break;
            case 9:  fill_kloop_dispatch<9>(RB, wbase, KT, xbase, K, n, w_lds, acc, lane); break;
            case 10: fill_kloop_dispatch<10>(RB, wbase, KT, xbase, K, n, w_lds, acc, lane); break;
            default: break;
        }
    }
}

template <bool ONLY_4_6>
TF_FI void fill_gu_body(const FillHotArgs& a) {
    const int njobs = *tf_ds_card_gl(at<const int32_t>(a.meta) + 510);
    const int job = (int)blockIdx.x;
    if (job >= njobs) return;
    const int strip = (int)blockIdx.y;
    const int32_t* jp = at<const int32_t>(a.jobs) + 3 * job;
    const int e = *tf_ds_card_gl(jp + 0);
    const int first = *tf_ds_card_gl(jp + 1);
    const int n = *tf_ds_card_gl(jp + 2);
    if (n <= 0) return;

    __shared__ __align__(16) union {
        uint32_t w_lds[8][80];
        float red[2][16][128];
    } sm;

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, rc = lane & 15, half = lane >> 4;
    const int m = wave >> 2, wc = wave & 3;
    const int RB = (n + 15) >> 4;
    const uint32_t* T = at<const uint32_t>(*tf_ds_card_gl(at<const uint64_t>(m ? a.tp_u : a.tp_g) + e));
    const int k2 = *tf_ds_card_gl(at<const int32_t>(m ? a.k2_u : a.k2_g) + e);
    const uint16_t* xbase = at<const uint16_t>(m ? a.xu : a.xg) + (size_t)first * HIDDEN_D;

    tf_card_f32x8 acc[2][4];
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int rb = 0; rb < 4; ++rb) acc[t][rb] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    fill_kloop_k2<ONLY_4_6>(k2, RB, T, strip, wc, KT_GU, xbase, HIDDEN_D, n, sm.w_lds[wave], acc, lane);
    __syncthreads();

    const int col4 = strip * 128 + 4 * lane;
    const uint2 sv_g = *tf_ds_card_gl(reinterpret_cast<const uint2*>(at<const uint16_t>(a.svh_g) + (size_t)e * WIDTH_W + col4));
    const uint2 sv_u = *tf_ds_card_gl(reinterpret_cast<const uint2*>(at<const uint16_t>(a.svh_u) + (size_t)e * WIDTH_W + col4));
    const uint2 su_d = *tf_ds_card_gl(reinterpret_cast<const uint2*>(at<const uint16_t>(a.suh_d) + (size_t)e * WIDTH_W + col4));
    const float sg[4] = {h2f(sv_g.x & 0xffffu), h2f(sv_g.x >> 16), h2f(sv_g.y & 0xffffu), h2f(sv_g.y >> 16)};
    const float su[4] = {h2f(sv_u.x & 0xffffu), h2f(sv_u.x >> 16), h2f(sv_u.y & 0xffffu), h2f(sv_u.y >> 16)};
    const float sd[4] = {h2f(su_d.x & 0xffffu), h2f(su_d.x >> 16), h2f(su_d.y & 0xffffu), h2f(su_d.y >> 16)};

#pragma unroll
    for (int rb = 0; rb < 4; ++rb) {
        if (rb >= RB) break;
        const int nr = min(16, n - rb * 16);
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int col = wc * 32 + t * 16 + rc;
#pragma unroll
            for (int r_i = 0; r_i < 8; ++r_i)
                sm.red[m][8 * half + r_i][col] = acc[t][rb][r_i];
        }
        __syncthreads();
        for (int r = wave; r < nr; r += 8) {
            const float4 g4 = *reinterpret_cast<const float4*>(&sm.red[0][r][4 * lane]);
            const float4 u4 = *reinterpret_cast<const float4*>(&sm.red[1][r][4 * lane]);
            float gv[4] = {g4.x, g4.y, g4.z, g4.w};
            float uv[4] = {u4.x, u4.y, u4.z, u4.w};
            fwht128(gv, lane);
            fwht128(uv, lane);
            float hv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float gg = fminf(gv[j] * HAD_SCALE * sg[j], 10.0f);
                const float uu = fminf(fmaxf(uv[j] * HAD_SCALE * su[j], -10.0f), 10.0f);
                hv[j] = __fdiv_rn(gg, 1.0f + expf(-gg)) * uu * sd[j];
            }
            fwht128(hv, lane);
            uint32_t ho[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) ho[j] = f2h(hv[j] * HAD_SCALE);
            *tf_ds_card_glw(reinterpret_cast<uint2*>(at<uint16_t>(a.xd) + (size_t)(first + rb * 16 + r) * WIDTH_W + col4)) =
                make_uint2(ho[0] | (ho[1] << 16), ho[2] | (ho[3] << 16));
        }
        __syncthreads();
    }
}

template <bool ONLY_4_6>
TF_FI void fill_dn_body(const FillHotArgs& a) {
    const int njobs = *tf_ds_card_gl(at<const int32_t>(a.meta) + 510);
    const int job = (int)blockIdx.x;
    if (job >= njobs) return;
    const int strip = (int)blockIdx.y;
    const int32_t* jp = at<const int32_t>(a.jobs) + 3 * job;
    const int e = *tf_ds_card_gl(jp + 0);
    const int first = *tf_ds_card_gl(jp + 1);
    const int n = *tf_ds_card_gl(jp + 2);
    if (n <= 0) return;

    __shared__ __align__(16) union {
        uint32_t w_lds[4][80];
        float red[16][128];
    } sm;

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, rc = lane & 15, half = lane >> 4;
    const int RB = (n + 15) >> 4;
    const uint32_t* T = at<const uint32_t>(*tf_ds_card_gl(at<const uint64_t>(a.tp_d) + e));
    const int k2 = *tf_ds_card_gl(at<const int32_t>(a.k2_d) + e);
    const uint16_t* xbase = at<const uint16_t>(a.xd) + (size_t)first * WIDTH_W;

    tf_card_f32x8 acc[2][4];
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int rb = 0; rb < 4; ++rb) acc[t][rb] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    fill_kloop_k2<ONLY_4_6>(k2, RB, T, strip, wave, KT_DN, xbase, WIDTH_W, n, sm.w_lds[wave], acc, lane);
    __syncthreads();

    const int col4 = strip * 128 + 4 * lane;
    const uint2 sv_d = *tf_ds_card_gl(reinterpret_cast<const uint2*>(at<const uint16_t>(a.svh_d) + (size_t)e * HIDDEN_D + col4));
    const float sd[4] = {h2f(sv_d.x & 0xffffu), h2f(sv_d.x >> 16), h2f(sv_d.y & 0xffffu), h2f(sv_d.y >> 16)};

#pragma unroll
    for (int rb = 0; rb < 4; ++rb) {
        if (rb >= RB) break;
        const int nr = min(16, n - rb * 16);
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int col = wave * 32 + t * 16 + rc;
#pragma unroll
            for (int r_i = 0; r_i < 8; ++r_i)
                sm.red[8 * half + r_i][col] = acc[t][rb][r_i];
        }
        __syncthreads();
        for (int r = wave; r < nr; r += 4) {
            const int asg = *tf_ds_card_gl(at<const int32_t>(a.order) + first + rb * 16 + r);
            const int tok = asg / SLOTS;
            const float wt = *tf_ds_card_gl(at<const float>(a.wts) + asg);
            const float4 v4 = *reinterpret_cast<const float4*>(&sm.red[r][4 * lane]);
            float v[4] = {v4.x, v4.y, v4.z, v4.w};
            fwht128(v, lane);
            float* out = at<float>(a.g_card) + (size_t)tok * HIDDEN_D + col4;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                __builtin_amdgcn_global_atomic_fadd_f32(tf_ds_card_glw(out + j), v[j] * (HAD_SCALE * sd[j]) * wt);
        }
        __syncthreads();
    }
}

} // namespace tf_ds_card_fill_hot

/* dst[i] += src[i] for fp32 arrays (vectorized float4). */
extern "C" __global__ void __launch_bounds__(256) tf_ds_card_fill_add_f32(uint64_t dst, uint64_t src, uint32_t n_floats) {
    const uint32_t n4 = n_floats >> 2;
    const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t stride = gridDim.x * 256u;
    float4* d = reinterpret_cast<float4*>(dst);
    const float4* s = reinterpret_cast<const float4*>(src);
    for (uint32_t i = tid; i < n4; i += stride) {
        const float4 a = *tf_ds_card_gl(d + i);
        const float4 b = *tf_ds_card_gl(s + i);
        *tf_ds_card_glw(d + i) = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
}

/* dst fp32 [n] = src bf16 [n], exactly (CARD_PREFILL's summed partial: rank 0's CPU sends bf16(own0 + own1), which is all
 * fill_mix's post_y takes of the two partials; widened here it packs to the same bf16). n: a multiple of 4. */
extern "C" __global__ void __launch_bounds__(256) tf_ds_card_fill_y16(uint64_t dst, uint64_t src, uint32_t n) {
    const uint32_t n4 = n >> 2;
    const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t stride = gridDim.x * 256u;
    float4* d = reinterpret_cast<float4*>(dst);
    const uint2* s = reinterpret_cast<const uint2*>(src);
    for (uint32_t i = tid; i < n4; i += stride) {
        const uint2 u = *tf_ds_card_gl(s + i);
        *tf_ds_card_glw(d + i) = make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u),
                                              __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
    }
}

/* Exact gfx1201 port of aux_gate.hip gate_logits<128, 64, 4, 2>: x bf16 [rows, 5120] @ w fp16 [384, 5120]^T -> fp32 [rows, 384]. */
extern "C" __global__ void __launch_bounds__(256) tf_ds_card_fill_gate_logits(uint64_t x, uint64_t w, uint64_t out, int32_t rows) {
    using namespace tf_ds_card_fill_hot;
    constexpr int BM = 128, BN = 64, BK = 32, PITCH = BK + 8, WM = 4, WN = 2, NT = 256, TM = 2, TN = 2;
    constexpr int XC = BM * (BK / 8), WC = BN * (BK / 8);
    __shared__ __align__(16) uint16_t xs[2][BM][PITCH];
    __shared__ __align__(16) uint16_t wh[2][BN][PITCH];
    __shared__ __align__(16) uint16_t wl[2][BN][PITCH];

    const int tid = threadIdx.x, wv = tid >> 5, lane = tid & 31, rc = lane & 15, half = lane >> 4;
    const int r0 = blockIdx.x * BM, e0 = blockIdx.y * BN;
    const int wm = wv % WM, wn = wv / WM;

    u32x4_t rx[XC / NT], rw[WC / NT];
    auto load = [&](int st) {
#pragma unroll
        for (int i = 0; i < XC / NT; ++i) {
            const int p = tid + i * NT, r = p >> 2, k = (p & 3) * 8;
            const uint16_t* src = at<const uint16_t>(x) + (size_t)(r0 + r) * HIDDEN_D + st * BK + k;
            rx[i] = r0 + r < rows ? *tf_ds_card_gl(reinterpret_cast<const u32x4_t*>(src)) : u32x4_t{0, 0, 0, 0};
        }
#pragma unroll
        for (int i = 0; i < WC / NT; ++i) {
            const int p = tid + i * NT, e = p >> 2, k = (p & 3) * 8;
            const uint16_t* src = at<const uint16_t>(w) + (size_t)(e0 + e) * HIDDEN_D + st * BK + k;
            rw[i] = *tf_ds_card_gl(reinterpret_cast<const u32x4_t*>(src));
        }
    };
    auto store = [&](int b) {
#pragma unroll
        for (int i = 0; i < XC / NT; ++i) {
            const int p = tid + i * NT;
            *reinterpret_cast<u32x4_t*>(&xs[b][p >> 2][(p & 3) * 8]) = rx[i];
        }
#pragma unroll
        for (int i = 0; i < WC / NT; ++i) {
            const int p = tid + i * NT;
            u32x4_t hi, lo;
            split8_fp16(rw[i], hi, lo);
            *reinterpret_cast<u32x4_t*>(&wh[b][p >> 2][(p & 3) * 8]) = hi;
            *reinterpret_cast<u32x4_t*>(&wl[b][p >> 2][(p & 3) * 8]) = lo;
        }
    };

    tf_card_f32x8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    constexpr int NST = HIDDEN_D / BK;
    load(0);
    store(0);
    load(1);
    __syncthreads();
#pragma unroll 1
    for (int st = 0; st < NST; ++st) {
        const int b = st & 1;
#pragma unroll
        for (int ks = 0; ks < BK / 16; ++ks) {
            tf_card_s16x8 af[TM], bh[TN], bl[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) af[i] = load_bf16_frag(&xs[b][16 * (TM * wm + i) + rc][16 * ks], half);
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                bh[j] = load_bf16_frag(&wh[b][16 * (TN * wn + j) + rc][16 * ks], half);
                bl[j] = load_bf16_frag(&wl[b][16 * (TN * wn + j) + rc][16 * ks], half);
            }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af[i], bh[j], acc[i][j]);
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af[i], bl[j], acc[i][j]);
                }
        }
        if (st + 1 < NST) {
            store(b ^ 1);
            if (st + 2 < NST) load(st + 2);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) {
#pragma unroll
        for (int r_i = 0; r_i < 8; ++r_i) {
            const int r = r0 + 16 * (TM * wm + i) + 8 * half + r_i;
            if (r >= rows) continue;
#pragma unroll
            for (int j = 0; j < TN; ++j)
                *tf_ds_card_glw(at<float>(out) + (size_t)r * NE + e0 + 16 * (TN * wn + j) + rc) = acc[i][j][r_i];
        }
    }
}

/* Single 1024-thread block: filters pick by hot_map, builds off/order/jobs for up to 1024 rows & 128 hot experts. */
extern "C" __global__ void __launch_bounds__(1024) tf_ds_card_fill_hot_plan(tf_ds_card_fill_hot::FillHotArgs a) {
    using namespace tf_ds_card_fill_hot;
    __shared__ int cnt[FILL_MAX_E];
    __shared__ int cur[FILL_MAX_E];
    const int tid = threadIdx.x;
    const int e_hot = a.e_hot;
    if (tid < e_hot) cnt[tid] = 0;
    __syncthreads();

    int32_t* pick = at<int32_t>(a.pick);
    float* wts = at<float>(a.wts);
    const int16_t* hmap = at<const int16_t>(a.hot_map);
    for (int r = tid; r < a.rows; r += 1024) {
        int taken = 0;
        const int base = r * SLOTS;
        for (int s = 0; s < SLOTS; ++s) {
            const int id = *tf_ds_card_gl(pick + base + s);
            const int place = (id >= 0 && id < NE) ? (int)*tf_ds_card_gl(hmap + id) : -1;
            if (place >= 1 && place <= e_hot && taken < a.max_hot) {
                const int e = place - 1;
                *tf_ds_card_glw(pick + base + s) = e;
                atomicAdd(&cnt[e], 1);
                ++taken;
            } else {
                *tf_ds_card_glw(pick + base + s) = -1;
                *tf_ds_card_glw(wts + base + s) = 0.0f;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        int off = 0, nj = 0;
        int32_t* jobs = at<int32_t>(a.jobs);
        for (int e = 0; e < e_hot; ++e) {
            cur[e] = off;
            const int c = cnt[e];
            if (c > 0) {
                const int jn = (c + FILL_NM - 1) / FILL_NM;
                const int q = c / jn, rem = c % jn;
                int at_pos = off;
                for (int k = 0; k < jn && nj < a.maxjobs; ++k) {
                    const int sz = q + (k < rem ? 1 : 0);
                    *tf_ds_card_glw(jobs + 3 * nj + 0) = e;
                    *tf_ds_card_glw(jobs + 3 * nj + 1) = at_pos;
                    *tf_ds_card_glw(jobs + 3 * nj + 2) = sz;
                    at_pos += sz;
                    ++nj;
                }
            }
            off += c;
        }
        int32_t* meta = at<int32_t>(a.meta);
        *tf_ds_card_glw(meta + 510) = nj;
        *tf_ds_card_glw(meta + 511) = off;
    }
    __syncthreads();

    const int nas = a.rows * SLOTS;
    int32_t* order = at<int32_t>(a.order);
    for (int asg = tid; asg < nas; asg += 1024) {
        const int e = *tf_ds_card_gl(pick + asg);
        if (e >= 0) {
            const int pos = atomicAdd(&cur[e], 1);
            *tf_ds_card_glw(order + pos) = asg;
        }
    }
}

/* 64 blocks x 256 threads (512 warps): rotates only the total_hot active assignments into xg & xu (reads xF once). */
extern "C" __global__ void __launch_bounds__(256) tf_ds_card_fill_hot_rot(tf_ds_card_fill_hot::FillHotArgs a) {
    using namespace tf_ds_card_fill_hot;
    const int total_hot = *tf_ds_card_gl(at<const int32_t>(a.meta) + 511);
    if (total_hot <= 0) return;
    const int warp_id = (blockIdx.x << 3) + (threadIdx.x >> 5);
    const int n_warps = gridDim.x << 3;
    const int lane = threadIdx.x & 31;
    const int total = total_hot * NB_DN;

    for (int task = warp_id; task < total; task += n_warps) {
        const int p = task / NB_DN;
        const int blk = task % NB_DN;
        const int asg = *tf_ds_card_gl(at<const int32_t>(a.order) + p);
        const int row = asg / SLOTS;
        const int e = *tf_ds_card_gl(at<const int32_t>(a.pick) + asg);
        const int col = blk * 128 + 4 * lane;

        const uint2 x2 = *tf_ds_card_gl(reinterpret_cast<const uint2*>(at<const uint16_t>(a.xF) + (size_t)row * HIDDEN_D + col));
        const uint2 sg2 = *tf_ds_card_gl(reinterpret_cast<const uint2*>(at<const uint16_t>(a.suh_g) + (size_t)e * HIDDEN_D + col));
        const uint2 su2 = *tf_ds_card_gl(reinterpret_cast<const uint2*>(at<const uint16_t>(a.suh_u) + (size_t)e * HIDDEN_D + col));
        const float xf[4] = {
            bf16_to_f((uint16_t)(x2.x & 0xffffu)), bf16_to_f((uint16_t)(x2.x >> 16)),
            bf16_to_f((uint16_t)(x2.y & 0xffffu)), bf16_to_f((uint16_t)(x2.y >> 16)),
        };
        float vg[4] = {
            xf[0] * h2f(sg2.x & 0xffffu), xf[1] * h2f(sg2.x >> 16),
            xf[2] * h2f(sg2.y & 0xffffu), xf[3] * h2f(sg2.y >> 16),
        };
        float vu[4] = {
            xf[0] * h2f(su2.x & 0xffffu), xf[1] * h2f(su2.x >> 16),
            xf[2] * h2f(su2.y & 0xffffu), xf[3] * h2f(su2.y >> 16),
        };
        fwht128(vg, lane);
        fwht128(vu, lane);
        uint32_t hg[4], hu[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            hg[j] = f2h(vg[j] * HAD_SCALE);
            hu[j] = f2h(vu[j] * HAD_SCALE);
        }
        *tf_ds_card_glw(reinterpret_cast<uint2*>(at<uint16_t>(a.xg) + (size_t)p * HIDDEN_D + col)) =
            make_uint2(hg[0] | (hg[1] << 16), hg[2] | (hg[3] << 16));
        *tf_ds_card_glw(reinterpret_cast<uint2*>(at<uint16_t>(a.xu) + (size_t)p * HIDDEN_D + col)) =
            make_uint2(hu[0] | (hu[1] << 16), hu[2] | (hu[3] << 16));
    }
}

extern "C" __global__ void __launch_bounds__(256) tf_ds_card_fill_hot_gu(tf_ds_card_fill_hot::FillHotArgs a) {
    tf_ds_card_fill_hot::fill_gu_body<true>(a);
}
extern "C" __global__ void __launch_bounds__(128) tf_ds_card_fill_hot_dn(tf_ds_card_fill_hot::FillHotArgs a) {
    tf_ds_card_fill_hot::fill_dn_body<true>(a);
}
extern "C" __global__ void __launch_bounds__(256) tf_ds_card_fill_hot_gu_any(tf_ds_card_fill_hot::FillHotArgs a) {
    tf_ds_card_fill_hot::fill_gu_body<false>(a);
}
extern "C" __global__ void __launch_bounds__(128) tf_ds_card_fill_hot_dn_any(tf_ds_card_fill_hot::FillHotArgs a) {
    tf_ds_card_fill_hot::fill_dn_body<false>(a);
}
