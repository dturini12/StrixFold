/* The drafter's Markov step for a sampled stream on gfx1151, in place of the Triton _score and _finish (kernels.py at
 * 222a9c0b: markov.py's _score, _finish). ADAPTER.md section 6: group "aux", one by-value struct
 * (tf_ds_aux_markov_race_args, abi.h), registered in registry.json.
 *
 * Why: a sampled request's verify row draws its token as the best of logit / temperature + g(seed, position, token)
 * over the target's top_k (sampling.zig: g = -log(-log(u)), u a splitmix64 hash of the key), while the Triton step
 * drafts the drafter's single best token whatever the request's sampling is. A greedy draft lands with the target's
 * probability of that one token. Here the drafter draws with the same g the verify row will use, on its own scores
 * over a draft temperature, so where the drafter's distribution is near the target's both pick the same token.
 * The drafts stay proposals: the verify rows draw as before, so the reply's tokens do not depend on this kernel.
 *
 * What it computes, for each row r (a stream's step) of this rank's n_cols vocabulary columns: score[c] =
 * lg[r, c] + fp32(bias[c]) (one fp32 add, as _score; the bias the previous token's cached row, else its staging
 * row), v[c] = score[c] * inv_t + g(seed, position + step, id0 + c) when the row's key has inv_t > 0, else score[c]
 * (a greedy stream in a pass with sampled ones: _score's pick); the best v in _score's order (a NaN above
 * everything, then the larger, ties to the lower token id: so a greedy row's pick is _score's and _finish's bit for
 * bit) as (value, token id, 0, 0) fp32 into send[r], what _finish hands the ranks' gather and _pick reads.
 * g is fp32: the host's u (the double nearest ((bits >> 11) + 0.5) 2^-53), -log(u) from u below a half and from
 * 1 - u above it, within a few fp32 ulps of the host's double (a difference decides only near ties).
 * Work: a row a block (1024 threads, 32 waves), a thread every 1024th column.
 *
 * tf_ds_aux_markov_race_part and tf_ds_aux_markov_race_finish are the same race spread over the compute units
 * (TF_DS_MARKOV_RACE_PARTS; from Oren Aksakal's 78a14fae0, StrixFold PR #96): a block a tile of 1024 columns, then a
 * reduce of the row's tiles. A column's value is the same fp32 operations on the same bytes, and better() on distinct
 * ids is a strict total order, so any split of the columns has the same best: send is bit for bit
 * tf_ds_aux_markov_race's.
 *
 * The _top2 kernels (TF_DS_DRAFT_MARGIN) are the same races that also keep the row's runner-up, the second value in
 * better()'s order: send[r] = (value, token id, runner-up's value, 0). The winner is the same bits: it is chosen by the
 * same better() on the same values. tf_ds_aux_markov_margin merges the ranks' gathered rows into each row's margin.
 * (tri_markov.Top2 is their rule on the host.) */
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include "abi.h"

#define TF_GLOBAL __attribute__((address_space(1)))

namespace {
template <class T> __device__ inline TF_GLOBAL T* gp(uint64_t a) { return (TF_GLOBAL T*)a; }

// sampling.zig's mix (splitmix64's finalizer)
__device__ inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// -log(-log(u)) of the key bits' uniform (sampling.zig's uniform: the double nearest ((bits >> 11) + 0.5) 2^-53).
// Below a half that double is exact; from a half on it is (a + (a & 1)) 2^-53 (a tie, to even), and -log(u) comes
// from 1 - u. (tri_markov.raceGumbel is this function on the host.)
__device__ inline float gumbel(uint64_t bits) {
    const uint64_t a = bits >> 11;
    float e;                                                   // -log(u)
    if (a < (1ull << 52)) e = -logf(((float)a + 0.5f) * 0x1p-53f);
    else e = -log1pf(-((float)((1ull << 53) - a - (a & 1ull)) * 0x1p-53f));
    return -logf(e);
}

// _score's order (kernels.py _better, torch.argmax's): a NaN above everything, then the larger value, ties (and a NaN
// against a NaN) to the lower token
__device__ inline bool better(float v, int i, float bv, int bi) {
    const bool n1 = v != v, n2 = bv != bv;
    return (n1 && (!n2 || i < bi)) || (!n1 && !n2 && (v > bv || (v == bv && i < bi)));
}

// a column's value as tf_ds_aux_markov_race's loop computes it (written out there: that kernel's code stays as it was)
__device__ inline float race_value(float lg, uint16_t bias, bool sampled, float inv_t, uint64_t h, int id) {
    const float score = lg + __half2float(__ushort_as_half(bias));
    return sampled ? score * inv_t + gumbel(mix64(h ^ (uint64_t)id)) : score;
}

// the best (v, i) of distinct tokens and the runner-up's value r
struct top2 {
    float v = -__int_as_float(0x7f800000);
    int i = 0x7fffffff;
    float r = -__int_as_float(0x7f800000);
};

// the larger of two values, a NaN above everything
__device__ inline float upper(float a, float b) { return a != a || a > b ? a : b; }

// t with the best and runner-up of other tokens
__device__ inline void join(top2& t, const top2& o) {
    if (better(o.v, o.i, t.v, t.i)) {
        t.r = upper(t.v, o.r);
        t.v = o.v;
        t.i = o.i;
    } else {
        t.r = upper(t.r, o.v);
    }
}

__device__ inline void add(top2& t, float v, int i) {
    top2 o;
    o.v = v;
    o.i = i;
    join(t, o);
}

// lane 0's join of the lanes 0 .. 2 off - 1 of its wave (the others' values are not used: a lane whose partner lies
// past the wave joins itself)
__device__ inline void join_wave(top2& t, int off) {
    for (; off > 0; off >>= 1) {
        top2 o;
        o.v = __shfl_down(t.v, off, 32);
        o.i = __shfl_down(t.i, off, 32);
        o.r = __shfl_down(t.r, off, 32);
        join(t, o);
    }
}

// row r of a race: its logits, bias row and draw
struct race_row {
    const TF_GLOBAL float* lg;
    const TF_GLOBAL uint16_t* bias;
    float inv_t;
    uint64_t h;
    __device__ race_row(const tf_ds_aux_markov_race_args& a, int r) {
        const int64_t tok = gp<const int64_t>(a.tok)[(int64_t)r * a.t_stride];
        const int32_t slot = gp<const int32_t>(a.slot)[tok];
        bias = slot >= 0 ? gp<const uint16_t>(a.cache) + (int64_t)slot * a.c_row : gp<const uint16_t>(a.stage) + (int64_t)r * a.s_row;
        lg = gp<const float>(a.lg) + (int64_t)r * a.l_row;
        const TF_GLOBAL tf_ds_markov_key* kp = gp<const tf_ds_markov_key>(a.keys) + r;
        inv_t = kp->inv_t;
        h = mix64(mix64(kp->seed + 0x9E3779B97F4A7C15ull) ^ ((kp->position + (uint64_t)a.step) * 0xD1B54A32D192ED03ull));
    }
};

__device__ inline void send_top2(const tf_ds_aux_markov_race_args& a, int r, const top2& t) {
    TF_GLOBAL float* send = gp<float>(a.send) + 4 * (int64_t)r;
    send[0] = t.v;
    send[1] = (float)(t.i == 0x7fffffff ? a.id0 : t.i);
    send[2] = t.r;
    send[3] = 0.0f;
}
}  // namespace

extern "C" __global__ __launch_bounds__(1024) void tf_ds_aux_markov_race(tf_ds_aux_markov_race_args a) {
    const int r = blockIdx.x;
    if (r >= a.n_rows) return;
    const float ninf = -__int_as_float(0x7f800000);
    const int64_t tok = gp<const int64_t>(a.tok)[(int64_t)r * a.t_stride];
    const int32_t slot = gp<const int32_t>(a.slot)[tok];
    const TF_GLOBAL uint16_t* bias =
        slot >= 0 ? gp<const uint16_t>(a.cache) + (int64_t)slot * a.c_row : gp<const uint16_t>(a.stage) + (int64_t)r * a.s_row;
    const TF_GLOBAL float* lg = gp<const float>(a.lg) + (int64_t)r * a.l_row;
    const TF_GLOBAL tf_ds_markov_key* kp = gp<const tf_ds_markov_key>(a.keys) + r;
    const float inv_t = kp->inv_t;
    const bool sampled = inv_t > 0.0f;
    const uint64_t h = mix64(mix64(kp->seed + 0x9E3779B97F4A7C15ull) ^ ((kp->position + (uint64_t)a.step) * 0xD1B54A32D192ED03ull));
    float bv = ninf;
    int bi = 0x7fffffff;
    for (int c = threadIdx.x; c < a.n_cols; c += blockDim.x) {
        const float score = lg[c] + __half2float(__ushort_as_half(bias[c]));
        const int id = a.id0 + c;
        const float v = sampled ? score * inv_t + gumbel(mix64(h ^ (uint64_t)id)) : score;
        if (better(v, id, bv, bi)) {
            bv = v;
            bi = id;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down(bv, off, 32);
        const int oi = __shfl_down(bi, off, 32);
        if (better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp != 0) return;
    const int nw = (blockDim.x + 31) >> 5;
    bv = lane < nw ? sv[lane] : ninf;
    bi = lane < nw ? si[lane] : 0x7fffffff;
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down(bv, off, 32);
        const int oi = __shfl_down(bi, off, 32);
        if (better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        TF_GLOBAL float* send = gp<float>(a.send) + 4 * (int64_t)r;
        send[0] = bv;
        send[1] = (float)(bi == 0x7fffffff ? a.id0 : bi);     // (no columns: this rank's first token, at -inf)
        send[2] = 0.0f;
        send[3] = 0.0f;
    }
}

// The best of row blockIdx.y's columns [tile * 1024, tile * 1024 + 1024) into pv / pi [r, tile]: a thread 4 columns.
extern "C" __global__ __launch_bounds__(256) void tf_ds_aux_markov_race_part(tf_ds_aux_markov_race_parts_args p) {
    const tf_ds_aux_markov_race_args& a = p.a;
    const int tile = blockIdx.x;
    const int r = blockIdx.y;
    if (r >= a.n_rows || tile >= p.n_part) return;
    const float ninf = -__int_as_float(0x7f800000);
    const int64_t tok = gp<const int64_t>(a.tok)[(int64_t)r * a.t_stride];
    const int32_t slot = gp<const int32_t>(a.slot)[tok];
    const TF_GLOBAL uint16_t* bias =
        slot >= 0 ? gp<const uint16_t>(a.cache) + (int64_t)slot * a.c_row : gp<const uint16_t>(a.stage) + (int64_t)r * a.s_row;
    const TF_GLOBAL float* lg = gp<const float>(a.lg) + (int64_t)r * a.l_row;
    const TF_GLOBAL tf_ds_markov_key* kp = gp<const tf_ds_markov_key>(a.keys) + r;
    const float inv_t = kp->inv_t;
    const bool sampled = inv_t > 0.0f;
    const uint64_t h = mix64(mix64(kp->seed + 0x9E3779B97F4A7C15ull) ^ ((kp->position + (uint64_t)a.step) * 0xD1B54A32D192ED03ull));
    float bv = ninf;
    int bi = 0x7fffffff;
    const int c0 = tile * 1024 + (int)threadIdx.x * 4;
    if (c0 + 3 < a.n_cols && ((uintptr_t)(lg + c0) & 15) == 0 && ((uintptr_t)(bias + c0) & 7) == 0) {
        const float4 l4 = *(const TF_GLOBAL float4*)(lg + c0);
        const uint2 b4 = *(const TF_GLOBAL uint2*)(bias + c0);
        const float ls[4] = {l4.x, l4.y, l4.z, l4.w};
        const uint16_t bs[4] = {(uint16_t)b4.x, (uint16_t)(b4.x >> 16), (uint16_t)b4.y, (uint16_t)(b4.y >> 16)};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int id = a.id0 + c0 + j;
            const float v = race_value(ls[j], bs[j], sampled, inv_t, h, id);
            if (better(v, id, bv, bi)) {
                bv = v;
                bi = id;
            }
        }
    } else {
        for (int c = c0; c < c0 + 4 && c < a.n_cols; ++c) {
            const int id = a.id0 + c;
            const float v = race_value(lg[c], bias[c], sampled, inv_t, h, id);
            if (better(v, id, bv, bi)) {
                bv = v;
                bi = id;
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down(bv, off, 32);
        const int oi = __shfl_down(bi, off, 32);
        if (better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp != 0) return;
    bv = lane < 8 ? sv[lane] : ninf;
    bi = lane < 8 ? si[lane] : 0x7fffffff;
    for (int off = 4; off > 0; off >>= 1) {
        const float ov = __shfl_down(bv, off, 32);
        const int oi = __shfl_down(bi, off, 32);
        if (better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        gp<float>(p.pv)[(int64_t)r * p.n_part + tile] = bv;
        gp<int32_t>(p.pi)[(int64_t)r * p.n_part + tile] = bi;
    }
}

// The best of row r's tiles as tf_ds_aux_markov_race's (value, token id, 0, 0) into send[r].
extern "C" __global__ __launch_bounds__(64) void tf_ds_aux_markov_race_finish(tf_ds_aux_markov_race_parts_args p) {
    const int r = blockIdx.x;
    if (r >= p.a.n_rows) return;
    const TF_GLOBAL float* pv = gp<const float>(p.pv) + (int64_t)r * p.n_part;
    const TF_GLOBAL int32_t* pi = gp<const int32_t>(p.pi) + (int64_t)r * p.n_part;
    float bv = -__int_as_float(0x7f800000);
    int bi = 0x7fffffff;
    for (int t = threadIdx.x; t < p.n_part; t += 64) {
        if (better(pv[t], pi[t], bv, bi)) {
            bv = pv[t];
            bi = pi[t];
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down(bv, off, 32);
        const int oi = __shfl_down(bi, off, 32);
        if (better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[2];
    __shared__ int si[2];
    const int warp = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    if (better(sv[1], si[1], bv, bi)) {
        bv = sv[1];
        bi = si[1];
    }
    TF_GLOBAL float* send = gp<float>(p.a.send) + 4 * (int64_t)r;
    send[0] = bv;
    send[1] = (float)(bi == 0x7fffffff ? p.a.id0 : bi);
    send[2] = 0.0f;
    send[3] = 0.0f;
}

// tf_ds_aux_markov_race with the runner-up's value in send[2]
extern "C" __global__ __launch_bounds__(1024) void tf_ds_aux_markov_race_top2(tf_ds_aux_markov_race_args a) {
    const int r = blockIdx.x;
    if (r >= a.n_rows) return;
    const race_row w(a, r);
    top2 t;
    for (int c = threadIdx.x; c < a.n_cols; c += blockDim.x) add(t, race_value(w.lg[c], w.bias[c], w.inv_t > 0.0f, w.inv_t, w.h, a.id0 + c), a.id0 + c);
    join_wave(t, 16);
    __shared__ float sv[32];
    __shared__ int si[32];
    __shared__ float sr[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        sv[warp] = t.v;
        si[warp] = t.i;
        sr[warp] = t.r;
    }
    __syncthreads();
    if (warp != 0) return;
    t = top2();
    if (lane < (int)((blockDim.x + 31) >> 5)) {
        t.v = sv[lane];
        t.i = si[lane];
        t.r = sr[lane];
    }
    join_wave(t, 16);
    if (lane == 0) send_top2(a, r, t);
}

// tf_ds_aux_markov_race_part with each tile's runner-up in pr [r, tile]
extern "C" __global__ __launch_bounds__(256) void tf_ds_aux_markov_race_part_top2(tf_ds_aux_markov_race_top2_args q) {
    const tf_ds_aux_markov_race_parts_args& p = q.p;
    const tf_ds_aux_markov_race_args& a = p.a;
    const int tile = blockIdx.x;
    const int r = blockIdx.y;
    if (r >= a.n_rows || tile >= p.n_part) return;
    const race_row w(a, r);
    const bool sampled = w.inv_t > 0.0f;
    top2 t;
    const int c0 = tile * 1024 + (int)threadIdx.x * 4;
    if (c0 + 3 < a.n_cols && ((uintptr_t)(w.lg + c0) & 15) == 0 && ((uintptr_t)(w.bias + c0) & 7) == 0) {
        const float4 l4 = *(const TF_GLOBAL float4*)(w.lg + c0);
        const uint2 b4 = *(const TF_GLOBAL uint2*)(w.bias + c0);
        const float ls[4] = {l4.x, l4.y, l4.z, l4.w};
        const uint16_t bs[4] = {(uint16_t)b4.x, (uint16_t)(b4.x >> 16), (uint16_t)b4.y, (uint16_t)(b4.y >> 16)};
#pragma unroll
        for (int j = 0; j < 4; ++j) add(t, race_value(ls[j], bs[j], sampled, w.inv_t, w.h, a.id0 + c0 + j), a.id0 + c0 + j);
    } else {
        for (int c = c0; c < c0 + 4 && c < a.n_cols; ++c) add(t, race_value(w.lg[c], w.bias[c], sampled, w.inv_t, w.h, a.id0 + c), a.id0 + c);
    }
    join_wave(t, 16);
    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ float sr[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        sv[warp] = t.v;
        si[warp] = t.i;
        sr[warp] = t.r;
    }
    __syncthreads();
    if (warp != 0) return;
    t = top2();
    if (lane < 8) {
        t.v = sv[lane];
        t.i = si[lane];
        t.r = sr[lane];
    }
    join_wave(t, 4);
    if (lane == 0) {
        const int64_t at = (int64_t)r * p.n_part + tile;
        gp<float>(p.pv)[at] = t.v;
        gp<int32_t>(p.pi)[at] = t.i;
        gp<float>(q.pr)[at] = t.r;
    }
}

// tf_ds_aux_markov_race_finish with the runner-up's value in send[2]
extern "C" __global__ __launch_bounds__(64) void tf_ds_aux_markov_race_finish_top2(tf_ds_aux_markov_race_top2_args q) {
    const tf_ds_aux_markov_race_parts_args& p = q.p;
    const int r = blockIdx.x;
    if (r >= p.a.n_rows) return;
    const int64_t row = (int64_t)r * p.n_part;
    top2 t;
    for (int c = threadIdx.x; c < p.n_part; c += 64) {
        top2 o;
        o.v = gp<const float>(p.pv)[row + c];
        o.i = gp<const int32_t>(p.pi)[row + c];
        o.r = gp<const float>(q.pr)[row + c];
        join(t, o);
    }
    join_wave(t, 16);
    __shared__ float sv[2];
    __shared__ int si[2];
    __shared__ float sr[2];
    const int warp = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) {
        sv[warp] = t.v;
        si[warp] = t.i;
        sr[warp] = t.r;
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    top2 o;
    o.v = sv[1];
    o.i = si[1];
    o.r = sr[1];
    join(t, o);
    send_top2(p.a, r, t);
}

// Row r's margin into out[r * o_stride]: the best over the ranks' gathered send rows g [world, n_rows, 4] less the
// runner-up over them, the larger of the losing ranks' bests and the winning rank's runner-up. A thread a row.
extern "C" __global__ __launch_bounds__(32) void tf_ds_aux_markov_margin(tf_ds_aux_markov_margin_args a) {
    const int r = blockIdx.x * 32 + threadIdx.x;
    if (r >= a.n_rows) return;
    top2 t;
    for (int w = 0; w < a.world; ++w) {
        const TF_GLOBAL float* g = gp<const float>(a.g) + 4 * ((int64_t)w * a.n_rows + r);
        top2 o;
        o.v = g[0];
        o.i = (int)g[1];
        o.r = g[2];
        join(t, o);
    }
    gp<float>(a.out)[(int64_t)r * a.o_stride] = t.v - t.r;
}
