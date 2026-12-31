/* The dense EXL3 linear on the card: device code of dense.cu (dense.h: arguments, layouts, launch geometry).
 *
 * Where it comes from. Arithmetic, arguments and epilogues: TensorFold's CUDA kernels (src/tensorfold/cuda/exl3 at
 * 222a9c0b: decode.cuh, linear_common.cuh, linear_grouped.cu): a tile's 256 weights decoded exactly to fp16 in the
 * mma.m16n8k16 B layout, fp16 operands, fp32 sums. Main loop: the shape of ExLlamaV3's exl3_gemv_fp32.cu (MIT, Copyright
 * (c) 2025 Turboderp): a warp owns 32 of the block's 128 columns over the split's whole K range, and the words of its two
 * tiles stream through a cp.async ring in shared memory; no register prefetch, no sum across warps.
 *
 * Row invariance: every launch runs the same instructions for 16 rows; rows past M repeat row M - 1 and are dropped. A
 * row's output is its own row of the tensor core's product, so it depends neither on M nor on the other rows. */
#ifndef TF_DS_CARD_DENSE_CUH
#define TF_DS_CARD_DENSE_CUH

#include "card_hip_prelude.cuh"
#include <stdint.h>

#include "dense.h"

/* Tests only, builds broken on purpose: 1 a wrong codebook step, 2 a sum that depends on the launch's rows, 3 a pair whose
 * reader does not wait, 4 row 8 of 9 lost, 5 the K2 = 12 pair writes nothing, 6 RoPE's place in the head taken once a block */
#ifndef TF_DS_CARD_DENSE_BREAK
#define TF_DS_CARD_DENSE_BREAK 0
#endif

namespace tf_ds_card_dense {

#define TF_FI __device__ __forceinline__

template <bool B>
struct Bool { static constexpr bool value = B; };

constexpr float HAD_SCALE = 0.08838834764831845f; /* 1 / sqrt(128) */
constexpr int F16 = TF_DS_CARD_F16, BF16 = TF_DS_CARD_BF16, F32 = TF_DS_CARD_F32;

/* ---- conversions, loads, stores ---- */

TF_FI float h2f(uint32_t bits) { return tf_ds_card_f16_to_f32((uint16_t)bits); }
TF_FI uint32_t f2h(float f) { return tf_ds_card_f32_to_f16_rn(f); }
TF_FI uint32_t f2b(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}
TF_FI float bf16r(float f) { return __uint_as_float(f2b(f) << 16); }

TF_FI void load4(uint64_t p, int dt, size_t i, float (&v)[4]) {
    if (dt == F32) {
        const float4 q = *tf_ds_card_gl(reinterpret_cast<const float4*>((const float*)p + i));
        v[0] = q.x; v[1] = q.y; v[2] = q.z; v[3] = q.w;
        return;
    }
    const uint2 q = *tf_ds_card_gl(reinterpret_cast<const uint2*>((const uint16_t*)p + i));
    const uint32_t h[4] = {q.x & 0xffffu, q.x >> 16, q.y & 0xffffu, q.y >> 16};
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = dt == F16 ? h2f(h[j]) : __uint_as_float(h[j] << 16);
}
TF_FI void store4(uint64_t p, int dt, size_t i, const float (&v)[4]) {
    if (dt == F32) {
        *tf_ds_card_glw(reinterpret_cast<float4*>((float*)p + i)) = make_float4(v[0], v[1], v[2], v[3]);
        return;
    }
    uint32_t h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) h[j] = dt == F16 ? f2h(v[j]) : f2b(v[j]);
    *tf_ds_card_glw(reinterpret_cast<uint2*>((uint16_t*)p + i)) = make_uint2(h[0] | h[1] << 16, h[2] | h[3] << 16);
}

/* ---- the rotations and the epilogue (linear_common.cuh's order; compiled without contraction, fused ops as fmaf) ---- */

TF_FI void butterflies(float (&v)[4], int lane) {
#pragma unroll
    for (int m = 1; m < 32; m <<= 1)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor_sync(TF_DS_CARD_WARP_MASK, v[j], m);
            v[j] = (lane & m) ? o - v[j] : v[j] + o;
        }
}
TF_FI void rot128_in(float (&v)[4], const float (&s)[4], int lane) {
    const float p1 = v[1] * s[1], p3 = v[3] * s[3];
    const float a = fmaf(v[0], s[0], p1), b = fmaf(v[0], s[0], -p1);
    const float c = fmaf(v[2], s[2], p3), d = fmaf(v[2], s[2], -p3);
    v[0] = a + c; v[1] = b + d; v[2] = a - c; v[3] = b - d;
    butterflies(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
}
/* One row's 128 column sums (4 a lane) to the layer's outputs: H, svh, bias, RoPE, y, the next layer's rotated input. */
TF_FI void finish(const tf_ds_exl3_glayer& L, float (&v)[4], int lane, size_t row, int col0) {
    const int col = col0 + 4 * lane;
    const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c; v[1] = b + d; v[2] = a - c; v[3] = b - d;
    butterflies(v, lane);
    float s[4];
    load4(L.svh, F16, col, s);
    if (L.bias) {
        float t[4];
        load4(L.bias, F16, col, t);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = fmaf(v[j] * HAD_SCALE, s[j], t[j]);
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = v[j] * HAD_SCALE * s[j];
    }
    if (L.rcos) {
        const int d0 = TF_DS_CARD_DENSE_BREAK == 6 ? col0 % L.rhd + 4 * lane : col % L.rhd, lo = L.rhd - L.rrd, hr = L.rrd >> 1;
        if (d0 >= lo) {
            const int64_t p = *tf_ds_card_gl((const int64_t*)L.rpos + row);
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int j = (d0 + 2 * q - lo) >> 1;
                const float cs = *tf_ds_card_gl((const float*)L.rcos + p * hr + j);
                const float sn = *tf_ds_card_gl((const float*)L.rsin + p * hr + j);
                const float xe = bf16r(v[2 * q]), xo = bf16r(v[2 * q + 1]);
                v[2 * q] = fmaf(xe, cs, -(xo * sn));
                v[2 * q + 1] = fmaf(xe, sn, xo * cs);
            }
        }
    }
    store4(L.y, L.y_dtype, row * (size_t)L.ldy + col, v);
    if (L.rsuh) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            v[j] = L.y_dtype == BF16 ? bf16r(v[j]) : L.y_dtype == F16 ? h2f(f2h(v[j])) : v[j];
        load4(L.rsuh, F16, L.roff + col, s);
        rot128_in(v, s, lane);
        store4(L.rxh, F16, row * (size_t)L.ldr + L.roff + col, v);
    }
}

/* ---- the trellis: value p of a tile is the 16-bit window ending at stream bit E(p) (MSB first, mod 128 K2) ---- */

template <int K2>
__host__ __device__ constexpr int stream_end(int p) {
    return (K2 & 1) ? ((p + 1) * K2 - ((p + 1) & 1)) / 2 : (p + 1) * (K2 / 2);
}
/* Direct gfx1201 wave32 WMMA B-fragment trellis windows (0 ds_bpermute shuffles).
 * Lane l (col c = l & 15, half = l >> 4) owns K pairs:
 *   half=0: (0,1), (2,3), (8,9), (10,11);  half=1: (4,5), (6,7), (12,13), (14,15) of column c.
 * Tile format: p = 32*(c&7) + 8*q + 4*(c>>3) + 2*h gives col c, K row 8*h + 2*q (and p+1 is +1). */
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
    const uint32_t w0 = u >> 16;
    const uint32_t w1 = __builtin_amdgcn_ubfe(u, 16 - D, 16);
    return tf_ds_card_decode2_mul1(w0, w1, TF_DS_CARD_DENSE_BREAK == 1 ? 0x1eef1eeeu : 0x1eee1eeeu);
}
template <int K2>
TF_FI tf_card_f16x8 decode_gfx12_b(const uint32_t* tp, const Gfx12LaneWin<K2>& w) {
    uint32_t bv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        bv[i] = decode_pair_u32<Gfx12LaneWin<K2>::D>(__builtin_amdgcn_alignbit(tp[w.hi[i]], tp[w.lo[i]], w.sh[i]));
    return __builtin_bit_cast(tf_card_f16x8, tf_card_u32x4{bv[0], bv[1], bv[2], bv[3]}); // bitcast-ok: gfx1201 wmma B pack
}
/* Kept for fill_gemm.cu compatibility until migrated. */
struct LaneWords { int w0, w1, w2, off; };
template <int K2>
TF_FI LaneWords lane_words(int lane) {
    constexpr int TW = 4 * K2;
    const int first = 4 * lane * K2 + K2 / 2 - 16 + 128 * K2;
    LaneWords l;
    l.w0 = (first >> 5) % TW;
    l.w1 = (l.w0 + 1) % TW;
    l.w2 = (l.w0 + 2) % TW;
    l.off = first & 31;
    return l;
}
template <int K2>
TF_FI void lane_states(uint32_t a, uint32_t b, uint32_t c, const LaneWords& l, uint32_t (&s)[8]) {
    const uint32_t hi = __funnelshift_l(b, a, l.off), mid = __funnelshift_l(c, b, l.off), lo = c << l.off;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = stream_end<K2>(j) - stream_end<K2>(0);
        s[j] = d <= 16   ? (hi >> (16 - d)) & 0xffffu
               : d < 32  ? __funnelshift_l(mid, hi, d) >> 16
               : d <= 48 ? (mid >> (48 - d)) & 0xffffu
                         : __funnelshift_l(lo, mid, d - 32) >> 16;
    }
}
TF_FI uint32_t decode2(uint32_t s0, uint32_t s1) {
    return tf_ds_card_decode2_mul1(s0, s1, TF_DS_CARD_DENSE_BREAK == 1 ? 0x1eef1eeeu : 0x1eee1eeeu);
}
TF_FI void mma16816_pair(float (&d0)[4], float (&d1)[4], const uint32_t (&a)[4], const uint32_t* b) {
    tf_ds_card_wmma_f16_pair(d0, d1, a, b);
}

/* Block b of layer L: 128 columns (b % (N / 128)) of K split b / (N / 128). red: M x 128 floats, dynamic. */
/* PAIR (glinear_pair): the last layer's xh is what the others' rotation folds write (rxh, whole: their roff + N cover its
 * K). Blocks take tickets, so every writer runs before any reader waits, and a writer never waits. ctl, int32
 * [TF_DS_CARD_PAIR_CTL], zero between launches: [0] tickets, [1] readers past their wait, [2 + split] column blocks ready.
 * A split waits for its own K / SK / 128 blocks, so K / SK must be whole blocks of 128 (tf_ds_card_pair_ok).
 *
 * Why plain loads may read xh after the wait. Writer: rows stored, barrier, thread 0's fence, then its atomicAdd (a release
 * pattern). Reader: thread 0's volatile load (relaxed) sees the count, its fence (an acquire pattern), barrier, then the
 * loads. So every store of a split's rows precedes, in the PTX model's causality order, every load of them, and such a load
 * may not return an older value, whatever another block of the same SM read from that sector before: the fence is
 * MEMBAR.SC.GPU + CCTL.IVALL on sm_86, which drops the SM's L1 lines (tools/dsv41-cuda/dense/litmus.cu). */
template <int K2, bool PAIR, typename Args>
TF_FI void glinear_block(const Args& args, int* ctl) {
    constexpr int TW = 4 * K2, PW = 2 * TW; /* single-slot per-warp LDS staging + AS=1 global prefetch */
    __shared__ __align__(16) uint32_t ring[4][PW];
    __shared__ int last;
    extern __shared__ __align__(16) float red[];

    int task = blockIdx.x;
    if constexpr (PAIR) {
        if (threadIdx.x == 0) last = atomicAdd(ctl, 1);
        __syncthreads();
        task = last;
        __syncthreads();
    }
    int li = 0;
#pragma unroll
    for (int q = 1; q < (int)(sizeof(args.l) / sizeof(args.l[0])); ++q)
        if (q < args.n && task >= args.l[q].first) li = q;
    const tf_ds_exl3_glayer& L = args.l[li];
    const int M = args.M, N = L.N, SK = L.SK, NB = N >> 7;
    const int b = task - L.first, nb = b % NB, split = b / NB, col0 = nb * 128;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, rc = lane & 15, half = lane >> 4;
    const int steps = (L.K >> 4) / SK, kt0 = split * steps;
    const int64_t stride_k = L.stride_k;
    const uint32_t* words = (const uint32_t*)L.T + nb * L.stride_nb + (int64_t)kt0 * stride_k + warp * PW + lane * 4;
    const Gfx12LaneWin<K2> lw(lane);
    const int64_t step_bytes = stride_k * 4;
    const bool loads = lane < PW / 4;
    uint4 next_w = make_uint4(0u, 0u, 0u, 0u);
    if (loads && steps > 0) next_w = *tf_ds_card_gl(reinterpret_cast<const uint4*>(words));
    words = (const uint32_t*)((const char*)words + step_bytes);

    if constexpr (PAIR) {
        if (li == args.n - 1) { /* the weights are on their way; now the rows */
            if (threadIdx.x == 0) {
                const int need = (L.K / SK) >> 7;
                while (TF_DS_CARD_DENSE_BREAK != 3 && __hip_atomic_load(ctl + 2 + split, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < need) {}
                __threadfence();
                if (atomicAdd(ctl + 1, 1) == NB * SK - 1)
                    for (int q = 0; q < TF_DS_CARD_PAIR_CTL; ++q) ((volatile int*)ctl)[q] = 0;
            }
            __syncthreads();
        }
    }

    /* Native gfx1201 wave32 WMMA A/B/C layout: 0 A-shuffles, 0 B-shuffles, 0 C-shuffles, AS=1 global prefetch. */
    const uint16_t* xrow = (const uint16_t*)L.xh + kt0 * 16 + (size_t)min(rc, M - 1) * L.ldx + 4 * half;
    uint32_t* const slot_p = ring[warp];
    tf_card_f32x8 acc[2] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};
#pragma unroll 1
    for (int j = 0; j < steps; ++j) {
        const uint2 a_lo = *tf_ds_card_gl(reinterpret_cast<const uint2*>(xrow));
        const uint2 a_hi = *tf_ds_card_gl(reinterpret_cast<const uint2*>(xrow + 8));
        xrow += 16;
        if (loads) *reinterpret_cast<uint4*>(slot_p + lane * 4) = next_w;
        tf_ds_card_lds_fence();
        if (loads && j + 1 < steps) next_w = *tf_ds_card_gl(reinterpret_cast<const uint4*>(words));
        words = (const uint32_t*)((const char*)words + step_bytes);
        const tf_card_f16x8 fa = __builtin_bit_cast(tf_card_f16x8, tf_card_u32x4{a_lo.x, a_lo.y, a_hi.x, a_hi.y}); // bitcast-ok: gfx1201 wmma A pack
        const tf_card_f32x8 z = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const tf_card_f16x8 fb = decode_gfx12_b<K2>(slot_p + t * TW, lw);
            acc[t] += __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa, fb, z);
        }
    }
    const int r_base = 8 * half;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int col = warp * 32 + t * 16 + rc;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r_base + r < M) red[(r_base + r) * 128 + col] = acc[t][r];
        }
    }
    __syncthreads();
#if TF_DS_CARD_DENSE_BREAK == 4
    if (M == 9) red[8 * 128 + threadIdx.x] = 0.f;
    __syncthreads();
#endif
#if TF_DS_CARD_DENSE_BREAK == 2
    if (M > 2 && threadIdx.x < 128) red[threadIdx.x] = __uint_as_float(__float_as_uint(red[threadIdx.x]) ^ 1u);
    __syncthreads();
#endif

    if (SK == 1) {
        for (int r = warp; r < M; r += 4) {
            float v[4];
            const float4 u = *(const float4*)(red + r * 128 + 4 * lane);
            v[0] = u.x; v[1] = u.y; v[2] = u.z; v[3] = u.w;
            finish(L, v, lane, r, col0);
        }
        return;
    }
    /* the splits' partials meet in Z; the block that completes a column block adds them in split order */
    float* Z = (float*)L.Z;
    int* counters = (int*)L.counters;
    for (int r = warp; r < M; r += 4)
        *tf_ds_card_glw(reinterpret_cast<float4*>(Z + ((size_t)split * M + r) * N + col0 + 4 * lane)) = *(const float4*)(red + r * 128 + 4 * lane);
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(counters + nb, 1) == SK - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int r = warp; r < M; r += 4) {
        const float* z = Z + (size_t)r * N + col0 + 4 * lane;
        float v[4];
        const float4 u = tf_ds_card_ld_cg_f4((const float4*)z);
        v[0] = u.x; v[1] = u.y; v[2] = u.z; v[3] = u.w;
        for (int q = 1; q < SK; ++q) {
            const float4 w = tf_ds_card_ld_cg_f4((const float4*)(z + (size_t)q * M * N));
            v[0] += w.x; v[1] += w.y; v[2] += w.z; v[3] += w.w;
        }
        finish(L, v, lane, r, col0);
    }
    (void)args.discard; /* L2 discard hint is PTX-only; no-op on gfx1201 */
    if (threadIdx.x == 0) counters[nb] = 0; /* every block of the column block has arrived */
    if constexpr (PAIR) {
        if (li != args.n - 1) { /* its 128 columns are in rxh: count them for the split that reads them */
            __threadfence();
            __syncthreads();
            const tf_ds_exl3_glayer& R = args.l[args.n - 1];
            if (threadIdx.x == 0) {
                __threadfence();
                atomicAdd(ctl + 2 + (L.roff + col0) / (R.K / R.SK), 1);
            }
        }
    }
}

}  // namespace tf_ds_card_dense
#endif
