/* The residual state's work of a decode round on the card (sm_86 and later): mix_abi.h says what each kernel takes and
 * computes. A port of the served HIP kernels (zig/kernels/hip/dsv41/aux_hc.hip hc_finish, coll.hip collect_hc_mix_part /
 * collect_hc_row) with the exchange taken out, folded into fewer launches; the launch folding (the pending post inside
 * the mixes, the norm inside the finish) is also ExLlamaV3's (hc_fuse.cuh). Every sum has the HIP kernels' order, so the
 * streams, the mixes' partial dots and the sums of squares carry their bits; exp2 and sqrt are the card's own (sqrtf is
 * correctly rounded) where gfx1151 uses v_exp_f32 and v_sqrt_f32, each within an ulp.
 * A row's result depends on its own inputs only: every sum runs over one row, in an order fixed by D. */
#include "hip/hip_runtime.h"
#include "mix.cuh"

extern "C" __global__ __launch_bounds__(NT, 2) void tf_ds_card_hc_site(tf_ds_card_hc_args a) {
    __shared__ __align__(16) float xs[RB][KB];
    __shared__ float ts[RB][24][4];
    __shared__ float sh[8];
    __shared__ int last;
    const int nmix = (int)gridDim.x - NQ * a.rows, bid = blockIdx.x, row = (bid - nmix) / NQ;
    const int g = bid < nmix ? bid / NB : row / RB, want = NB + min(RB, a.rows - g * RB);
    if (bid < nmix) {
        mix_block(a, g, bid % NB, xs, ts);
    } else {
        chunk_block(a, row, (bid - nmix) % NQ);
        if (!last_of(a, ROW_CNT + row, NQ, last)) return;
    }
    // the group's 40 blocks have stored their sums and its rows' blocks have read post / comb: the last overwrites them
    if (last_of(a, g, want, last)) sinkhorn_rows(a, g);
    if (bid >= nmix) norm_row(a, row, sh);
}

extern "C" __global__ __launch_bounds__(NT) void tf_ds_card_hc_row(tf_ds_card_hc_args a) {
    __shared__ float sh[8];
    __shared__ int last;
    const int row = blockIdx.x / NQ;
    chunk_block(a, row, blockIdx.x % NQ);
    if (last_of(a, ROW_CNT + row, NQ, last)) norm_row(a, row, sh);
}

// a.np is ignored: the streams are x
extern "C" __global__ __launch_bounds__(NT, 2) void tf_ds_card_hc_coef(tf_ds_card_hc_args a) {
    __shared__ __align__(16) float xs[RB][KB];
    __shared__ float ts[RB][24][4];
    __shared__ int last;
    a.np = 0;
    const int g = blockIdx.x / NB;
    mix_block(a, g, blockIdx.x % NB, xs, ts);
    if (last_of(a, g, NB, last)) sinkhorn_rows(a, g);
}

extern "C" __global__ __launch_bounds__(NT) void tf_ds_card_hc_post(tf_ds_card_hc_args a) {
    if (a.np <= 0) return;   // nothing pending: xo is not written
    const int row = blockIdx.x / NQ, col = (blockIdx.x % NQ) * 1024 + threadIdx.x * 4;
    Quad q;
    load_quad(a.g, a.np, a.x, row, col, q);
    float x[4][4], y[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) unpack(q.x[j], x[j]);
    post_y(q, a.np, y);
#pragma unroll
    for (int s = 0; s < 4; ++s)
        *reinterpret_cast<uint2*>(gp<uint16_t>(a.xo) + (int64_t)row * WIDE + s * D + col) = post_stream(load_coef(a.post, a.comb, row, s), y, x);
}

extern "C" __global__ __launch_bounds__(NT) void tf_ds_card_rmsnorm(tf_ds_card_rmsnorm_args a) {
    __shared__ float sh[8];
    const int row = blockIdx.x, tid = threadIdx.x, n4 = a.d >> 2;
    const uint2* xr = reinterpret_cast<const uint2*>(gp<const uint16_t>(a.x) + (int64_t)row * a.xs);
    uint2 x[NQ];
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, v[4], w[4];
#pragma unroll
    for (int c = 0; c < NQ; ++c)
        if (c * 256 + tid < n4) x[c] = xr[c * 256 + tid];
#pragma unroll
    for (int c = 0; c < NQ; ++c)
        if (c * 256 + tid < n4) {
            unpack(x[c], v);
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[e] = fmaf(v[e], v[e], acc[e]);
        }
    const float rinv = rms_inv((acc[0] + acc[1]) + (acc[2] + acc[3]), a.d, a.eps, sh);
#pragma unroll
    for (int c = 0; c < NQ; ++c)
        if (c * 256 + tid < n4) {
            unpack(x[c], v);
            unpack(gp<const uint2>(a.w)[c * 256 + tid], w);
#pragma unroll
            for (int e = 0; e < 4; ++e) v[e] = w[e] * (v[e] * rinv);
            x[c] = pack(v);
            *reinterpret_cast<uint2*>(gp<uint16_t>(a.out) + (int64_t)row * a.os + c * 1024 + tid * 4) = x[c];
        }
#pragma unroll
    for (int j = 0; j < 2; ++j)
        if (a.rot_s[j])
            for (int c = 0; c < NQ; ++c)
                if (c * 256 + tid < n4) {   // (d is a multiple of 128: a warp in or out as one)
                    unpack(x[c], v);
                    rot128_store(v, gp<const uint2>(a.rot_s[j])[c * 256 + tid],
                                 gp<uint16_t>(a.rot_o[j]) + (int64_t)row * a.d + c * 1024 + (tid >> 5) * 128);
                }
}

extern "C" __global__ __launch_bounds__(NT) void tf_ds_card_embed_init(tf_ds_card_embed_args a) {
    const int row = blockIdx.x / NQ, c = blockIdx.x % NQ, tid = threadIdx.x;
    const uint2* e = gp<const uint2>(a.emb) + gp<const int64_t>(a.ids)[row] * (D / 4);
    uint2* h = gp<uint2>(a.h) + (int64_t)row * D;
    const uint2 v = e[c * 256 + tid];
#pragma unroll
    for (int s = 0; s < 4; ++s) h[s * (D / 4) + c * 256 + tid] = v;
    if (c == 0 && tid < 4) gp<float>(a.pre)[row * 4 + tid] = tid == 0 ? 1.f : 0.f;
}

template <bool TAP>
__device__ __forceinline__ void collapse_block(const tf_ds_card_collapse_args& a) {
    const int row = blockIdx.x / NQ, col = (blockIdx.x % NQ) * 1024 + threadIdx.x * 4;
    float p[4] = {0.f, 0.f, 0.f, 0.f}, x[4][4], v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (!TAP) p[j] = gp<const float>(a.pre)[row * 4 + j];
        unpack(gp<const uint2>(a.h)[(int64_t)row * D + j * (D / 4) + col / 4], x[j]);
    }
#pragma unroll
    for (int e = 0; e < 4; ++e)
        v[e] = TAP ? (((x[0][e] + x[1][e]) + x[2][e]) + x[3][e]) * 0.25f
                   : fmaf(p[3], x[3][e], fmaf(p[2], x[2][e], fmaf(p[0], x[0][e], p[1] * x[1][e])));
    *reinterpret_cast<uint2*>(gp<uint16_t>(a.out) + (int64_t)row * a.ld + col) = pack(v);
}
extern "C" __global__ __launch_bounds__(NT) void tf_ds_card_tap(tf_ds_card_collapse_args a) { collapse_block<true>(a); }
extern "C" __global__ __launch_bounds__(NT) void tf_ds_card_collapse(tf_ds_card_collapse_args a) { collapse_block<false>(a); }

extern "C" __global__ __launch_bounds__(NT) void tf_ds_card_engram_gate(tf_ds_card_engram_args a) {
    __shared__ float sh[4][3][8];
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
    uint2 hv[NQ][4];
    Coef k[4];
    if (a.np > 0)
#pragma unroll
        for (int s = 0; s < 4; ++s) k[s] = load_coef(a.post, a.comb, row, s);
    const uint2* kv = gp<const uint2>(a.kv) + (int64_t)row * (5 * D / 4);
    float t[4][3][4];
#pragma unroll
    for (int s = 0; s < 4; ++s)
#pragma unroll
        for (int i = 0; i < 3; ++i)
#pragma unroll
            for (int e = 0; e < 4; ++e) t[s][i][e] = 0.f;
#pragma unroll 1
    for (int c = 0; c < NQ; ++c) {
        const int q4 = c * 256 + tid;
        Quad q;
        load_quad(a.g, a.np, a.h, row, q4 * 4, q);
        float x[4][4];
#pragma unroll
        for (int s = 0; s < 4; ++s) { hv[c][s] = q.x[s]; unpack(q.x[s], x[s]); }
        if (a.np > 0) {
            float y[4];
            post_y(q, a.np, y);
#pragma unroll
            for (int s = 0; s < 4; ++s) hv[c][s] = post_stream(k[s], y, x);
#pragma unroll
            for (int s = 0; s < 4; ++s) unpack(hv[c][s], x[s]);
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            float kk[4];
            unpack(*tf_ds_card_gl(&kv[s * (D / 4) + q4]), kk);
            const float4 w = *tf_ds_card_gl(&gp<const float4>(a.qk)[s * (D / 4) + q4]);
            const float wv[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                t[s][0][e] = fmaf(x[s][e], x[s][e], t[s][0][e]);
                t[s][1][e] = fmaf(kk[e], kk[e], t[s][1][e]);
                t[s][2][e] = fmaf(x[s][e] * wv[e], kk[e], t[s][2][e]);
            }
        }
    }
#pragma unroll
    for (int s = 0; s < 4; ++s)
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const float v = warp_sum((t[s][i][0] + t[s][i][1]) + (t[s][i][2] + t[s][i][3]));
            if (lane == 0) sh[s][i][tid >> 5] = v;
        }
    __syncthreads();
#pragma unroll 1
    for (int s = 0; s < 4; ++s) {
        float z[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const float* p = sh[s][i];
            z[i] = ((p[0] + p[4]) + (p[2] + p[6])) + ((p[1] + p[5]) + (p[3] + p[7]));
        }
        const float rstd = (1.0f / sqrtf(z[0] / (float)D + a.eps)) * (1.0f / sqrtf(z[1] / (float)D + a.eps));
        const float dot = z[2] * rstd * (1.0f / sqrtf((float)D));
        const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
        const float gate = 1.0f / (1.0f + exp_(dot < 0.f ? mag : -mag));
#pragma unroll 1
        for (int c = 0; c < NQ; ++c) {
            float x[4], v[4];
            unpack(hv[c][s], x);
            unpack(*tf_ds_card_gl(&kv[4 * (D / 4) + c * 256 + tid]), v);
#pragma unroll
            for (int e = 0; e < 4; ++e) v[e] = fmaf(gate, v[e], x[e]);
            *tf_ds_card_glw(&gp<uint2>(a.out)[(int64_t)row * D + s * (D / 4) + c * 256 + tid]) = pack(v);
        }
    }
}
