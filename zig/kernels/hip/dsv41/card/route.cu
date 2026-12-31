/* The card's router, the shared expert's activation, the head's selection and the glue kernels of a decode round (1-16
 * rows), for one CUDA card that does both ranks' share. Arguments and grids: route.h. Built as dsv41_ops.cu: -O3
 * --fmad=false --ftz=false (every fused operation is written fmaf). No feature newer than sm_80.
 *
 * Where each comes from:
 *   gate_route, gate_parts   new; the arithmetic of tools/dsv41-hip/tri/tri_kernels.py _rowmm_parts and _route_parts. A
 *                            chunk sum adds its 256 products in the order Triton's gfx1151 code does (its LLVM IR: the
 *                            lane's eight pairwise, then lanes 8, 4, 2, 1 and 16 apart), so the sums are its bits.
 *   gate_logits              ExLlamaV3's routing_gemv_rows_kernel (exllamav3_ext/routing.cu, MIT License, Copyright (c)
 *                            2025 Turboderp), its rows read as bf16 and its eight products a load added pairwise
 *   route_parts, swiglu*     ports of zig/kernels/hip/dsv41 aux.hip, dense.hip and exl3.hip (gateup_act)
 *   head_argmax, head_topk   new: glue.hip's argmax_rows and aux.hip's head_topk by 4096-wide tiles
 *   head_finite              new
 *   glue                     zig/kernels/cuda/dsv41_ops.cu and torch_ops/, as glue.hip has them
 *
 * A launch that ends in a reduction does it in its last block: every block publishes its part, passes a fence and adds
 * one to a counter; the block that completes the count reads all the parts and zeroes the counter. */
#include "card_hip_prelude.cuh"
#include <stdint.h>
#include "route.h"

namespace {

constexpr float HAD_SCALE = 0.08838834764831845f;   // 1 / sqrt(128)
constexpr float NINF = -__builtin_huge_valf();
constexpr int NE = TF_DS_CARD_ROUTE_NE, D = TF_DS_CARD_ROUTE_D, CHUNK = 256, KC = D / CHUNK;

template <class T> __device__ __forceinline__ T* at(uint64_t a) { return reinterpret_cast<T*>(a); }

__device__ __forceinline__ float bf(uint32_t b) { return __uint_as_float(b << 16); }
__device__ __forceinline__ float hf(uint32_t h) { return __half2float(__ushort_as_half((unsigned short)h)); }

// values other blocks of this launch wrote: past this SM's L1
__device__ __forceinline__ float4 ld_cg(const float4* p) { return tf_ds_card_ld_cg_f4(p); }
__device__ __forceinline__ uint64_t ld_cg(const uint64_t* p) { return tf_ds_card_ld_cg_u64(p); }

// true in the one block that completes `total` blocks (all its threads agree); the counter is zero again then
__device__ __forceinline__ bool last_block(uint32_t* cnt, uint32_t total, int& flag_sh) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        flag_sh = atomicAdd(cnt, 1u) == total - 1;
        if (flag_sh) *cnt = 0;
    }
    __syncthreads();
    const bool last = flag_sh != 0;
    __threadfence();
    return last;
}

// ---- the router ------------------------------------------------------------------------------------------------------

// tri_kernels.py _exp_rr as aux.hip has it (Triton's backend fuses x log2(e) + 0.5)
__device__ __forceinline__ float exp_rr(float x) {
    if (x < -150.0f) x = -150.0f;
    else if (x > 100.0f) x = 100.0f;                          // a NaN stays one
    const float n = floorf(fmaf(x, 1.4426950408889634f, 0.5f));
    float r = fmaf(n, -0.693145751953125f, x);
    r = fmaf(n, -1.4286068203094172e-06f, r);
    float p = fmaf(r, (float)(1.0 / 5040.0), (float)(1.0 / 720.0));
    p = fmaf(p, r, (float)(1.0 / 120.0));
    p = fmaf(p, r, (float)(1.0 / 24.0));
    p = fmaf(p, r, (float)(1.0 / 6.0));
    p = fmaf(p, r, 0.5f);
    p = fmaf(p, r, 1.0f);
    p = fmaf(p, r, 1.0f);
    return ldexpf(p, (int)n);
}

// sqrt(softplus(lg)) (tri_kernels.py _sqrt_softplus), within 4 u32; log1pf is libdevice's, as Triton for CUDA
__device__ __forceinline__ float sqrt_softplus(float lg) {
    if (lg < -16.0f) return exp_rr(0.5f * lg);
    return __fsqrt_rn(lg > 20.0f ? lg : log1pf(exp_rr(lg)));
}

__device__ __forceinline__ float xor_add(float v, int m) { return v + __shfl_xor_sync(TF_DS_CARD_WARP_MASK, v, m); }

// The chunk sums of 16 experts by CPB chunks for every row: a warp 4 experts, a lane 8 consecutive k of each chunk.
// bf16 x fp16 products are exact in fp32, so fmaf(a, b, c d) is their one rounded sum. S [rows, 20, NE].
constexpr int CPB = KC / TF_DS_CARD_GATE_PARTS_GY;
// After every four rows done(r0) runs.
template <class Done>
__device__ __forceinline__ void gate_tile(const uint16_t* x, int64_t xs, const uint16_t* w, float* S, int rows, Done done) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int e0 = blockIdx.x * 16 + warp * 4, c0 = blockIdx.y * CPB;
    float wv[CPB][4][8];
#pragma unroll
    for (int c = 0; c < CPB; ++c)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint4 q = *reinterpret_cast<const uint4*>(w + (int64_t)(e0 + e) * D + (c0 + c) * CHUNK + 8 * lane);
            const uint32_t u[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                wv[c][e][2 * j] = hf(u[j] & 0xffffu);
                wv[c][e][2 * j + 1] = hf(u[j] >> 16);
            }
        }
    // four rows' x at a time: their loads wait together
    for (int r0 = 0; r0 < rows; r0 += 4) {
        uint4 xq[4][CPB];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int c = 0; c < CPB; ++c)
                if (r0 + i < rows) xq[i][c] = *reinterpret_cast<const uint4*>(x + (r0 + i) * xs + (c0 + c) * CHUNK + 8 * lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (r0 + i >= rows) break;
#pragma unroll
            for (int c = 0; c < CPB; ++c) {
                const uint4 q = xq[i][c];
                const uint32_t u[4] = {q.x, q.y, q.z, q.w};
                float xv[8], s[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    xv[2 * j] = bf(u[j] & 0xffffu);
                    xv[2 * j + 1] = bf(u[j] >> 16);
                }
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float* v = wv[c][e];
                    const float a = fmaf(v[0], xv[0], v[1] * xv[1]) + fmaf(v[2], xv[2], v[3] * xv[3]);
                    const float b = fmaf(v[4], xv[4], v[5] * xv[5]) + fmaf(v[6], xv[6], v[7] * xv[7]);
                    float t = a + b;
                    t = xor_add(t, 8);
                    t = xor_add(t, 4);
                    t = xor_add(t, 2);
                    t = xor_add(t, 1);
                    s[e] = xor_add(t, 16);                     // the same bits in every lane
                }
                if (lane == c)
                    *reinterpret_cast<float4*>(S + ((int64_t)(r0 + i) * KC + c0 + c) * NE + e0) = make_float4(s[0], s[1], s[2], s[3]);
            }
        }
        done(r0);
    }
}

// One row's routing by one warp: 12 experts a lane, the logits summed from zero over the chunks in order (KS chunks; 0: S
// is the logits).
template <int KS = KC>
__device__ __forceinline__ void route_row(const float* S, const float* bias, int32_t* pick, float* wts, float scale,
                                          int shared_id, int topk, int slots) {
    const int lane = threadIdx.x & 31;
    constexpr int J = NE / 128;
    float sc[4 * J];
    int32_t key[4 * J];
    float lg[J][4] = {};
    constexpr int TOT = KS ? KS : 1;
    constexpr int CH = KS ? 4 : 1;
#pragma unroll 1
    for (int c0 = 0; c0 < TOT; c0 += CH) {
        float4 v[CH][J];
#pragma unroll
        for (int dc = 0; dc < CH; ++dc)
#pragma unroll
            for (int j = 0; j < J; ++j) {
                if constexpr (KS == 0)
                    v[dc][j] = *tf_ds_card_gl(reinterpret_cast<const float4*>(S + (c0 + dc) * NE + 4 * (lane + 32 * j)));
                else
                    v[dc][j] = ld_cg(reinterpret_cast<const float4*>(S + (c0 + dc) * NE + 4 * (lane + 32 * j)));
            }
#pragma unroll
        for (int dc = 0; dc < CH; ++dc)
#pragma unroll
            for (int j = 0; j < J; ++j) {
                lg[j][0] += v[dc][j].x;
                lg[j][1] += v[dc][j].y;
                lg[j][2] += v[dc][j].z;
                lg[j][3] += v[dc][j].w;
            }
    }
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const float4 b4 = *tf_ds_card_gl(reinterpret_cast<const float4*>(bias + 4 * (lane + 32 * j)));
        const float bv[4] = {b4.x, b4.y, b4.z, b4.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float s = sqrt_softplus(lg[j][i]);
            sc[4 * j + i] = s;
            const float v = s + bv[i];
            const int32_t b = __float_as_int(v + 0.0f);       // ordered as signed integers; retired and NaN: INT_MIN
            key[4 * j + i] = v == v ? (b < 0 ? b ^ 0x7fffffff : b) : INT32_MIN;
        }
    }
    float tot = 0.f, my_w = 1.f;
    int my_pick = shared_id;
    for (int k = 0; k < topk; ++k) {
        int bk = key[0], bi = 0;
        float bs = sc[0];
#pragma unroll
        for (int j = 1; j < 4 * J; ++j)
            if (key[j] > bk) {                                 // j ascends with the id within a lane
                bk = key[j];
                bi = j;
                bs = sc[j];
            }
        const int id = 4 * (lane + 32 * (bi >> 2)) + (bi & 3);
        const int m = __reduce_max_sync(TF_DS_CARD_WARP_MASK, bk);
        const int win = __reduce_min_sync(TF_DS_CARD_WARP_MASK, bk == m ? id : INT32_MAX);   // ties: the lowest id
        const float v = __shfl_sync(TF_DS_CARD_WARP_MASK, bs, (win >> 2) & 31);
        tot += v;
        if (lane == k) {
            my_pick = win;
            my_w = v;
        }
#pragma unroll
        for (int j = 0; j < 4 * J; ++j)
            if (4 * (lane + 32 * (j >> 2)) + (j & 3) == win) key[j] = INT32_MIN;
    }
    if (lane < slots) {
        pick[lane] = my_pick;
        wts[lane] = lane < topk ? __fdiv_rn(my_w, tot + 1e-20f) * scale : 1.0f;
    }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(TF_DS_CARD_GATE_PARTS_BLOCK) tf_ds_card_gate_parts(tf_ds_card_gate_parts_args a) {
    gate_tile(at<const uint16_t>(a.x), a.xs, at<const uint16_t>(a.w), at<float>(a.s), a.rows, [](int) {});
}

extern "C" __global__ void __launch_bounds__(TF_DS_CARD_GATE_ROUTE_BLOCK) tf_ds_card_gate_route(tf_ds_card_gate_route_args a) {
    __shared__ int flag;
    float* S = at<float>(a.scratch + 64);
    // the block that completes four rows' sums routes them, a warp a row, while the others go on with the next four
    gate_tile(at<const uint16_t>(a.x), a.xs, at<const uint16_t>(a.w), S, a.rows, [&](int r0) {
        if (!last_block(at<uint32_t>(a.scratch) + r0 / 4, gridDim.x * gridDim.y, flag)) return;
        const int64_t r = r0 + (threadIdx.x >> 5);
        if (r < a.rows)
            route_row(S + r * KC * NE, at<const float>(a.bias), at<int32_t>(a.pick) + r * a.slots, at<float>(a.wts) + r * a.slots,
                      a.scale, a.shared_id, a.topk, a.slots);
    });
}

// ExLlamaV3's routing_gemv_rows_kernel, Copyright (c) 2025 Turboderp, MIT License: an expert a block for up to RB rows, a
// thread every 128th group of eight k, added pairwise and then onto the thread's sum, then lanes, then warps: 15 roundings in
// a row at most (the chunked sums: 27; ExLlamaV3's chain of fused adds: 48, which can drop many small terms).
template <int RB>
__device__ __forceinline__ void gemv_rows(const tf_ds_card_gate_logits_args& a) {
    __shared__ float sh[4][RB];
    const int e = blockIdx.x, r0 = blockIdx.y * RB, R = min(RB, a.rows - r0), tid = threadIdx.x, warp = tid >> 5;
    const uint4 *__restrict__ w8 = at<const uint4>(a.w) + (int64_t)e * (D / 8), *__restrict__ x8 = at<const uint4>(a.x) + r0 * (a.xs >> 3);
    const size_t xs8 = (size_t)(a.xs >> 3);
    float sum[RB] = {};
    for (int j = tid; j < D / 8; j += 128) {
        // every row's load issued before the first use: a branch a row would wait for them one by one
        const uint4 wq = *tf_ds_card_gl(&w8[j]);
        uint4 xq[RB];
#pragma unroll
        for (int r = 0; r < RB; ++r) xq[r] = *tf_ds_card_gl(&x8[(r < R ? r : 0) * xs8 + j]);
        const uint32_t wu[4] = {wq.x, wq.y, wq.z, wq.w};
#pragma unroll
        for (int r = 0; r < RB; ++r) {
            const uint32_t xu[4] = {xq[r].x, xq[r].y, xq[r].z, xq[r].w};
            float t[4];                                        // eight products pairwise, then onto the thread's sum
#pragma unroll
            for (int q = 0; q < 4; ++q)
                t[q] = fmaf(bf(xu[q] & 0xffffu), hf(wu[q] & 0xffffu), bf(xu[q] >> 16) * hf(wu[q] >> 16));
            sum[r] += (t[0] + t[1]) + (t[2] + t[3]);
        }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r) {
        if (RB > 1 && r >= R) continue;
        float s = sum[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(TF_DS_CARD_WARP_MASK, s, o);
        if ((tid & 31) == 0) sh[warp][r] = s;
    }
    __syncthreads();
    if (tid < R) at<float>(a.lg)[(int64_t)(r0 + tid) * NE + e] = ((sh[0][tid] + sh[1][tid]) + sh[2][tid]) + sh[3][tid];
}

extern "C" __global__ void __launch_bounds__(TF_DS_CARD_GATE_LOGITS_BLOCK) tf_ds_card_gate_logits(tf_ds_card_gate_logits_args a) {
    if (a.rows == 1) gemv_rows<1>(a);
    else gemv_rows<4>(a);
}

// Keep the 20-chunk path out-of-line so the common kc==0 route_parts launch stays at low VGPR count (~40 vs 249).
static __device__ __noinline__ void route_row_chunked(const float* S, const float* bias, int32_t* pick, float* wts,
                                                      float scale, int shared_id, int topk, int slots) {
    route_row<KC>(S, bias, pick, wts, scale, shared_id, topk, slots);
}

// aux.hip's tf_ds_aux_route_parts: a row a block, a thread up to two experts
extern "C" __global__ void __launch_bounds__(TF_DS_CARD_ROUTE_PARTS_BLOCK) tf_ds_card_route_parts(tf_ds_card_route_parts_args a) {
    __shared__ float wv[2][8], wsc[2][8];
    __shared__ int32_t wi[2][8];
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, ne = a.ne;
    const float *S = at<const float>(a.s) + (int64_t)r * max(a.kc, 1) * ne, *bias = at<const float>(a.bias);
    if (ne == NE && (a.kc == KC || a.kc == 0) && a.topk <= 32 && a.slots <= 32) {   // the shipped shape: one warp, no barriers
        if (warp) return;
        int32_t* pick = at<int32_t>(a.pick) + (int64_t)r * a.slots;
        float* wts = at<float>(a.wts) + (int64_t)r * a.slots;
        if (a.kc) route_row_chunked(S, bias, pick, wts, a.scale, a.shared_id, a.topk, a.slots);
        else route_row<0>(S, bias, pick, wts, a.scale, a.shared_id, a.topk, a.slots);
        return;
    }
    float sc[2], sel[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int e = tid + 256 * i;
        sc[i] = 0.f;
        sel[i] = NINF;
        if (e >= ne) continue;
        float lg = a.kc > 0 ? 0.f : S[e];
        for (int t = 0; t < a.kc; t += 10) {                   // ten chunks' loads wait together
            float v[10];
#pragma unroll
            for (int c = 0; c < 10; ++c) v[c] = t + c < a.kc ? S[(int64_t)(t + c) * ne + e] : 0.f;
#pragma unroll
            for (int c = 0; c < 10; ++c)
                if (t + c < a.kc) lg += v[c];
        }
        sc[i] = sqrt_softplus(lg);
        sel[i] = sc[i] + bias[e];
    }
    float tot = 0.f, my_w = 0.f;
    int my_pick = a.shared_id;
    for (int k = 0; k < a.topk; ++k) {
        const bool hi = sel[1] > sel[0];
        float v = hi ? sel[1] : sel[0], sv = hi ? sc[1] : sc[0];
        int idx = hi ? tid + 256 : tid;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(TF_DS_CARD_WARP_MASK, v, o), os = __shfl_down_sync(TF_DS_CARD_WARP_MASK, sv, o);
            const int oi = __shfl_down_sync(TF_DS_CARD_WARP_MASK, idx, o);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                sv = os;
                idx = oi;
            }
        }
        const int b = k & 1;
        if (lane == 0) {
            wv[b][warp] = v;
            wsc[b][warp] = sv;
            wi[b][warp] = idx;
        }
        __syncthreads();
        v = wv[b][0];
        sv = wsc[b][0];
        idx = wi[b][0];
#pragma unroll
        for (int w = 1; w < 8; ++w)
            if (wv[b][w] > v || (wv[b][w] == v && wi[b][w] < idx)) {
                v = wv[b][w];
                sv = wsc[b][w];
                idx = wi[b][w];
            }
        if (tid == k) {
            my_pick = idx;
            my_w = sv;
        }
        tot += sv;
        if (tid == idx) sel[0] = NINF;
        if (tid + 256 == idx) sel[1] = NINF;
    }
    if (tid < a.slots) {
        at<int32_t>(a.pick)[(int64_t)r * a.slots + tid] = my_pick;
        at<float>(a.wts)[(int64_t)r * a.slots + tid] = tid < a.topk ? __fdiv_rn(my_w, tot + 1e-20f) * a.scale : 1.0f;
    }
}

// ---- the shared expert's activation ----------------------------------------------------------------------------------

// exl3.hip gateup_act from g and u after svh: a warp 128 columns of a row
extern "C" __global__ void __launch_bounds__(TF_DS_CARD_SWIGLU_BLOCK) tf_ds_card_swiglu_rot(tf_ds_card_swiglu_args a) {
    const int lane = threadIdx.x & 31, nblk = a.width / 128, item = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int r = item / nblk, n = (item % nblk) * 128 + 4 * lane;
    if (r >= a.rows) return;
    const float4 g4 = *tf_ds_card_gl(at<const float4>(a.g + ((int64_t)r * a.ld + n) * 4));
    const float4 u4 = *tf_ds_card_gl(at<const float4>(a.u + ((int64_t)r * a.ld + n) * 4));
    const uint2 s2 = *tf_ds_card_gl(at<const uint2>(a.suh + n * 2));
    const float gv[4] = {g4.x, g4.y, g4.z, g4.w}, uv[4] = {u4.x, u4.y, u4.z, u4.w};
    const float s[4] = {hf(s2.x & 0xffffu), hf(s2.x >> 16), hf(s2.y & 0xffffu), hf(s2.y >> 16)};
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float gg = gv[j], uu = uv[j];
        if (a.limit > 0.f) {
            gg = fminf(gg, a.limit);
            uu = fminf(fmaxf(uu, -a.limit), a.limit);
        }
        v[j] = __fdiv_rn(gg, 1.f + expf(-gg)) * uu * s[j];
    }
    const float p = v[0] + v[1], q = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = p + c;
    v[1] = q + d;
    v[2] = p - c;
    v[3] = q - d;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor_sync(TF_DS_CARD_WARP_MASK, v[j], m);
            v[j] = (lane & m) ? o - v[j] : v[j] + o;
        }
    uint32_t h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) h[j] = __half_as_ushort(__float2half_rn(v[j] * HAD_SCALE));
    *tf_ds_card_glw(at<uint2>(a.h + ((int64_t)r * a.ldh + n) * 2)) = make_uint2(h[0] | (h[1] << 16), h[2] | (h[3] << 16));
}

// dense.hip tf_ds_dense_swiglu: a NaN stays one through the clamps
extern "C" __global__ void __launch_bounds__(TF_DS_CARD_SWIGLU_BLOCK) tf_ds_card_swiglu(tf_ds_card_swiglu_args a) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)a.rows * a.width) return;
    const int64_t r = i / a.width, j = i % a.width;
    float g = at<const float>(a.g)[r * a.ld + j], u = at<const float>(a.u)[r * a.ld + j];
    if (a.limit > 0.0f) {
        u = u < -a.limit ? -a.limit : (u > a.limit ? a.limit : u);
        g = g > a.limit ? a.limit : g;
    }
    at<__hip_bfloat16>(a.h)[r * a.ldh + j] = __float2bfloat16_rn(__fdiv_rn(g, 1.0f + expf(-g)) * u);
}

extern "C" __global__ void __launch_bounds__(TF_DS_CARD_MOE_ADD_BLOCK) tf_ds_card_moe_add(tf_ds_card_moe_add_args a) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.n / 4) return;
    const auto pair = [i](uint64_t p, uint64_t q, float (&o)[4]) {
        const float4 x = p ? at<const float4>(p)[i] : at<const float4>(q)[i];
        o[0] = x.x; o[1] = x.y; o[2] = x.z; o[3] = x.w;
        if (p && q) {
            const float4 y = at<const float4>(q)[i];
            o[0] += y.x; o[1] += y.y; o[2] += y.z; o[3] += y.w;
        }
    };
    float v[4], t[4];
    const bool first = a.r0 || a.s0;
    if (first) pair(a.r0, a.s0, v);
    if (a.r1 || a.s1) {
        pair(a.r1, a.s1, t);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = first ? v[j] + t[j] : t[j];
    } else if (!first) return;
    if (a.flags & TF_DS_CARD_MOE_ADD_F32) {
        at<float4>(a.out)[i] = make_float4(v[0], v[1], v[2], v[3]);
        return;
    }
    uint32_t h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) h[j] = __bfloat16_as_ushort(__float2bfloat16_rn(v[j]));
    at<uint2>(a.out)[i] = make_uint2(h[0] | (h[1] << 16), h[2] | (h[3] << 16));
}

// ---- the head --------------------------------------------------------------------------------------------------------

namespace {

// aux.hip tf_ds_head_key_hi: x's bits (-0 as +0) in unsigned order; a non-NaN's is never 0
__device__ __forceinline__ uint32_t key_hi(float x) {
    const int32_t b = __float_as_int(x + 0.0f);
    return (uint32_t)(b < 0 ? b ^ 0x7fffffff : b) ^ 0x80000000u;
}

constexpr int TILE = TF_DS_CARD_HEAD_TILE, WANT = TF_DS_CARD_HEAD_WANT;

// Which of a block's keys (NV a thread, 0 = none; the others distinct, at least `want` of them) are its `want` largest:
// k & mask >= prefix. A radix select by 8-bit digits from the top, ending at the first digit whose bin is wanted whole.
struct Select {
    uint32_t hist[256];
    uint64_t prefix, mask;
    int want, done;
};
template <int NV>
__device__ __forceinline__ void select_top(const uint64_t (&k)[NV], int want, Select& sh, uint64_t& prefix, uint64_t& mask) {
    const int tid = threadIdx.x, lane = tid & 31;
    prefix = 0;
    mask = 0;
    if (tid == 0) sh.want = want;
    for (int d = 56; d >= 0; d -= 8) {
        if (tid < 256) sh.hist[tid] = 0;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NV; ++j)
            if (k[j] && (k[j] & mask) == prefix) atomicAdd(&sh.hist[(k[j] >> d) & 255], 1u);
        __syncthreads();
        if (tid < 32) {
            uint32_t s = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) s += sh.hist[8 * lane + j];
            uint32_t suf = s;                                  // this lane's bins and every higher lane's
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const uint32_t t = __shfl_down_sync(TF_DS_CARD_WARP_MASK, suf, o);
                if (lane + o < 32) suf += t;
            }
            const uint32_t w = sh.want;
            __syncwarp();                                      // every lane has read it before the winner writes the next
            uint32_t c = suf - s;
            if (c < w && suf >= w) {
                int b = 8 * lane + 7;
                while (c + sh.hist[b] < w) c += sh.hist[b--];
                sh.want = w - c;
                sh.prefix = prefix | ((uint64_t)b << d);
                sh.mask = mask | (255ull << d);
                sh.done = sh.hist[b] == w - c;
            }
        }
        __syncthreads();
        prefix = sh.prefix;
        mask = sh.mask;
        const bool done = sh.done;
        __syncthreads();
        if (done) break;
    }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(TF_DS_CARD_HEAD_ARGMAX_BLOCK) tf_ds_card_head_argmax(tf_ds_card_head_argmax_args a) {
    __shared__ uint32_t sh_hi[8], sh_id[8];
    __shared__ int flag;
    const int r = blockIdx.y, tid = threadIdx.x, lane = tid & 31, i0 = blockIdx.x * TILE;
    const float* row = at<const float>(a.logits) + (int64_t)r * a.ld;
    uint32_t hi = 0, id = 0xffffffffu;
#pragma unroll 4
    for (int o = tid; o < TILE; o += TF_DS_CARD_HEAD_ARGMAX_BLOCK) {
        const int i = i0 + o;
        if (i >= a.n) break;
        const float v = row[i];
        uint32_t k = v == v ? key_hi(v) : 0u;
        if (i == 0 && v != v) k = 0xffffffffu;                 // argmax_rows answers 0 when row[0] is NaN
        if (k > hi) {
            hi = k;
            id = i;
        }
    }
    uint32_t m = hi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = max(m, __shfl_xor_sync(TF_DS_CARD_WARP_MASK, m, o));
    uint32_t w = hi == m ? id : 0xffffffffu;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) w = min(w, __shfl_xor_sync(TF_DS_CARD_WARP_MASK, w, o));
    if (lane == 0) {
        sh_hi[tid >> 5] = m;
        sh_id[tid >> 5] = w;
    }
    __syncthreads();
    uint64_t* best = at<uint64_t>(a.scratch) + 2 * r;
    if (tid == 0) {
        uint64_t k = 0;
        for (int q = 0; q < 8; ++q) k = max(k, ((uint64_t)sh_hi[q] << 32) | (0xffffffffu - sh_id[q]));
        atomicMax(reinterpret_cast<unsigned long long*>(best), (unsigned long long)k);
    }
    if (last_block(reinterpret_cast<uint32_t*>(best + 1), gridDim.x, flag) && tid == 0)
        at<uint32_t>(a.out)[r] = 0xffffffffu - (uint32_t)atomicExch(reinterpret_cast<unsigned long long*>(best), 0ull);
}

extern "C" __global__ void __launch_bounds__(TF_DS_CARD_HEAD_FINITE_BLOCK) tf_ds_card_head_finite(tf_ds_card_head_finite_args a) {
    const int r = blockIdx.y, i0 = blockIdx.x * TILE;
    const uint32_t* row = at<const uint32_t>(a.logits) + (int64_t)r * a.ld;
#pragma unroll 4
    for (int o = threadIdx.x; o < TILE; o += TF_DS_CARD_HEAD_FINITE_BLOCK) {
        const int i = i0 + o;
        if (i >= a.n) break;
        if ((row[i] & 0x7f800000u) == 0x7f800000u) {
            atomicMax(at<uint32_t>(a.out), 0x80000000u - (((uint32_t)r << 17) + (uint32_t)i));
            break;
        }
    }
}

extern "C" __global__ void __launch_bounds__(TF_DS_CARD_HEAD_TOPK_BLOCK) tf_ds_card_head_topk(tf_ds_card_head_topk_args a) {
    __shared__ Select sel;
    __shared__ uint64_t top[WANT];
    __shared__ int flag, count, nan;
    const int r = blockIdx.y, tid = threadIdx.x, tiles = gridDim.x, i0 = blockIdx.x * TILE;
    const float* row = at<const float>(a.logits) + (int64_t)r * a.ld;
    uint8_t* out = at<uint8_t>(a.out) + (int64_t)r * a.stride;
    uint64_t* mine = at<uint64_t>(a.scratch) + (int64_t)r * (2 + tiles * WANT);
    uint64_t* lists = mine + 2;
    if (tid == 0) count = nan = 0;
    __syncthreads();
    // this tile's best `want` keys (value, then the lower id), the unused places 0
    uint64_t k[TILE / TF_DS_CARD_HEAD_TOPK_BLOCK];
    int n = 0, bad = 0;
#pragma unroll
    for (int j = 0; j < TILE / TF_DS_CARD_HEAD_TOPK_BLOCK; ++j) {
        const int i = i0 + tid + j * TF_DS_CARD_HEAD_TOPK_BLOCK;
        k[j] = 0;
        if (i >= a.n) continue;
        const float v = row[i];
        if (v == v) {
            k[j] = ((uint64_t)key_hi(v) << 32) | (0xffffffffu - (uint32_t)i);
            ++n;
        } else if (a.first && i < a.want) bad = 1;
    }
    if (n) atomicAdd(&count, n);
    if (bad) atomicOr(&nan, 1);
    if (tid < WANT) top[tid] = 0;
    __syncthreads();
    int want = min(a.want, count);
    __syncthreads();
    if (tid == 0) count = 0;
    if (blockIdx.x == 0 && tid == 0) *reinterpret_cast<uint64_t*>(out) = (uint64_t)nan;
    uint64_t prefix, mask;
    if (want > 0) {
        select_top(k, want, sel, prefix, mask);
#pragma unroll
        for (int j = 0; j < TILE / TF_DS_CARD_HEAD_TOPK_BLOCK; ++j)
            if (k[j] && (k[j] & mask) >= prefix) top[atomicAdd(&count, 1)] = k[j];
        __syncthreads();
    }
    if (tid < WANT) lists[blockIdx.x * WANT + tid] = top[tid];
    if (!last_block(reinterpret_cast<uint32_t*>(mine), tiles, flag)) return;
    // the row's best of the tiles' lists: at most 32 tiles
    uint64_t q[2];
    n = 0;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = tid + j * TF_DS_CARD_HEAD_TOPK_BLOCK;
        q[j] = i < tiles * WANT ? ld_cg(lists + i) : 0ull;
        n += q[j] != 0;
    }
    if (tid == 0) count = 0;
    if (tid < WANT) top[tid] = 0;
    __syncthreads();
    if (n) atomicAdd(&count, n);
    __syncthreads();
    want = min(a.want, count);
    __syncthreads();
    if (tid == 0) count = 0;
    __syncthreads();
    if (want > 0) {
        select_top(q, want, sel, prefix, mask);
#pragma unroll
        for (int j = 0; j < 2; ++j)
            if (q[j] && (q[j] & mask) >= prefix) top[atomicAdd(&count, 1)] = q[j];
        __syncthreads();
    }
    // best first, so the bytes do not depend on which thread came first
    if (tid < a.want) {
        const uint64_t t = top[tid];
        int rank = tid;
        if (tid < want) {
            rank = 0;
            for (int j = 0; j < want; ++j) rank += top[j] > t;
        }
        const uint32_t id = 0xffffffffu - (uint32_t)t;
        uint32_t* o = reinterpret_cast<uint32_t*>(out + 8) + 2 * rank;
        o[0] = tid < want ? __float_as_uint(row[id]) : 0xff800000u;
        o[1] = tid < want ? id : 0xffffffffu;
    }
}

// ---- glue: glue.hip's kernels and parameters -------------------------------------------------------------------------

#define TF_DS_CARD_EACH(count) \
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < (count); i += uint64_t(gridDim.x) * blockDim.x)

extern "C" __global__ void __launch_bounds__(256) tf_ds_card_bf16_to_f32(const uint16_t* input, float* output, uint64_t count) {
    TF_DS_CARD_EACH(count) output[i] = bf(input[i]);
}
extern "C" __global__ void __launch_bounds__(256) tf_ds_card_f16_to_f32(const __half* input, float* output, uint64_t count) {
    TF_DS_CARD_EACH(count) output[i] = __half2float(input[i]);
}
extern "C" __global__ void __launch_bounds__(256) tf_ds_card_f32_to_bf16(const float* input, __hip_bfloat16* output, uint64_t count) {
    TF_DS_CARD_EACH(count) output[i] = __float2bfloat16_rn(input[i]);
}
extern "C" __global__ void __launch_bounds__(256) tf_ds_card_add2_bf16(const float* g0, const float* g1, __hip_bfloat16* output, uint64_t count) {
    TF_DS_CARD_EACH(count) output[i] = __float2bfloat16_rn(__fadd_rn(g0[i], g1[i]));
}

extern "C" __global__ void __launch_bounds__(256) tf_ds_card_scatter_rows(const uint8_t* src, int64_t src_ld, const int64_t* idx, uint8_t* dst,
                                                                          int64_t dst_ld, int64_t bytes, int32_t rows) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const uint8_t* s = src + (int64_t)r * src_ld;
    uint8_t* d = dst + idx[r] * dst_ld;
    if ((((uintptr_t)s | (uintptr_t)d | (uintptr_t)bytes) & 15) == 0) {
        for (int64_t j = threadIdx.x; j < bytes / 16; j += blockDim.x) ((uint4*)d)[j] = ((const uint4*)s)[j];
    } else {
        for (int64_t j = threadIdx.x; j < bytes; j += blockDim.x) d[j] = s[j];
    }
}

// (glue.hip copies bytes; 16-byte words where a row allows it: the same bytes)
extern "C" __global__ void __launch_bounds__(256) tf_ds_card_gather_rows(const uint8_t* source, uint8_t* destination, const int64_t* indices,
                                                                         uint64_t rows, uint64_t source_rows, uint64_t row_bytes,
                                                                         uint32_t* invalid) {
    const uint64_t row = blockIdx.x;
    if (row >= rows) return;
    const int64_t pick = indices[row];
    if (pick < 0 || uint64_t(pick) >= source_rows) {
        if (threadIdx.x == 0) atomicExch(invalid, 1u);
        return;
    }
    const uint8_t* s = source + uint64_t(pick) * row_bytes;
    uint8_t* d = destination + row * row_bytes;
    if ((((uintptr_t)s | (uintptr_t)d | (uintptr_t)row_bytes) & 15) == 0) {
        for (uint64_t j = threadIdx.x; j < row_bytes / 16; j += blockDim.x) ((uint4*)d)[j] = ((const uint4*)s)[j];
    } else {
        for (uint64_t j = threadIdx.x; j < row_bytes; j += blockDim.x) d[j] = s[j];
    }
}

extern "C" __global__ void __launch_bounds__(256) tf_ds_card_strided_copy(const uint8_t* source, uint8_t* destination, uint64_t outer,
                                                                          uint64_t middle, uint64_t inner_bytes, uint64_t source_outer,
                                                                          uint64_t source_middle, uint64_t destination_outer,
                                                                          uint64_t destination_middle) {
    const uint64_t group = blockIdx.x, total = middle * inner_bytes;
    for (uint64_t i = threadIdx.x; group < outer && i < total; i += blockDim.x) {
        const uint64_t row = i / inner_bytes, byte = i % inner_bytes;
        destination[group * destination_outer + row * destination_middle + byte] = source[group * source_outer + row * source_middle + byte];
    }
}

extern "C" __global__ void __launch_bounds__(256) tf_ds_card_copy_rows16(const uint4* src, uint64_t src_ld, uint4* dst, uint64_t dst_ld, uint64_t n16) {
    const uint64_t r = blockIdx.y, i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n16) dst[r * dst_ld + i] = src[r * src_ld + i];
}

namespace {

// glue.hip's scan: a row's first largest value and its index over a block of 1024, in lane 0 of warp 0 (true there)
__device__ __forceinline__ void best_of(float& bv, int& bi) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(TF_DS_CARD_WARP_MASK, bv, off);
        const int oi = __shfl_down_sync(TF_DS_CARD_WARP_MASK, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
}
__device__ __forceinline__ bool row_argmax(const float* row, int n, float& bv, int& bi) {
    __shared__ float sv[32];
    __shared__ int si[32];
    bv = NINF;
    bi = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = row[i];
        if (v == v && (v > bv || (v == bv && i < bi))) {
            bv = v;
            bi = i;
        }
    }
    best_of(bv, bi);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp != 0) return false;
    bv = lane < nw ? sv[lane] : NINF;
    bi = lane < nw ? si[lane] : 0x7fffffff;
    best_of(bv, bi);
    return lane == 0;
}
struct HeadPair {
    float v;
    uint32_t id;
};

}  // namespace

extern "C" __global__ void __launch_bounds__(1024) tf_ds_card_argmax_rows(const float* logits, uint64_t ld, int32_t n, uint32_t* out) {
    const float* row = logits + (uint64_t)blockIdx.x * ld;
    float v;
    int i;
    if (row_argmax(row, n, v, i)) out[blockIdx.x] = row[0] != row[0] ? 0u : (uint32_t)i;
}

extern "C" __global__ void __launch_bounds__(1024) tf_ds_card_argmax_half(const float* logits, uint64_t ld, int32_t n, int32_t first, HeadPair* out) {
    const float* row = logits + (uint64_t)blockIdx.x * ld;
    float v;
    int i;
    if (!row_argmax(row, n, v, i)) return;
    const bool bad = first && row[0] != row[0];
    out[blockIdx.x].v = bad ? row[0] : v;
    out[blockIdx.x].id = bad ? 0u : (uint32_t)i;
}

extern "C" __global__ void __launch_bounds__(32) tf_ds_card_head_merge(const HeadPair* pairs, uint32_t rows, uint32_t world, uint32_t half, uint32_t* out) {
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    float bv = pairs[r].v;
    uint32_t bi = pairs[r].id;
    if (bv != bv) {
        out[r] = 0u;
        return;
    }
    for (uint32_t k = 1; k < world; k++) {
        const HeadPair p = pairs[(uint64_t)k * rows + r];
        const uint32_t id = k * half + p.id;
        if (p.v > bv || (p.v == bv && id < bi)) {
            bv = p.v;
            bi = id;
        }
    }
    out[r] = bi;
}

// 32 threads: Ops.gpuClock's launch
extern "C" __global__ void __launch_bounds__(32) tf_ds_card_clock(uint64_t* buf, uint32_t tag, uint32_t reset, uint32_t cap) {
    if (threadIdx.x == 0) {
        const uint64_t t = tf_ds_card_clock_ns();
        const uint64_t i = reset ? 0 : buf[0];
        if (i < cap) {
            buf[1 + 2 * i] = t;
            buf[2 + 2 * i] = tag;
            buf[0] = i + 1;
        }
    }
}
