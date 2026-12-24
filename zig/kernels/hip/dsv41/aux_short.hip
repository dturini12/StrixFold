/* The drafter's head and Markov step on a list of tokens (TF_DS_DRAFT_VOCAB) on gfx1151. ADAPTER.md section 6: group
 * "aux", one by-value struct each (abi.h), registered in registry.json.
 *
 * Why: the drafter's head multiplies its rows by all 129,280 tokens' weights, and nearly every draft is one of a few
 * ten thousand frequent tokens or a token the chat already holds. These kernels score that list alone, from an int8
 * copy of the head. They decide drafts only: the verify rows keep the EXL3 head, so the replies do not depend on them.
 *
 * The copy holds this rank's share of the vocabulary by frequency (short_vocab.zig Order: the token of frequency place p
 * is rank p % 2's row p / 2), a row TF_DS_SHORT_ROW bytes: the token's TF_DS_SHORT_D weights as int8, then an fp16 scale
 * for each TF_DS_SHORT_GROUP of them (the group's largest magnitude / 127). A pass's list is the copy's first `base`
 * rows and `extra` further row numbers (tf_ds_short_list): entry i is row i below base, rows[i - base] from it on. The
 * counts are read from the device, so a captured graph follows them.
 *
 * tf_ds_aux_short_copy: 64 weights of every row of the copy, from the EXL3 head's outputs for 64 unit rows (at load).
 * tf_ds_aux_short_x: the head's input rows as int8 with an fp32 scale a group.
 * tf_ds_aux_short_head5, _head10: 5 or 10 rows' logits of the list: sum over the groups of (int8 dot) * scale * scale.
 *   A wave a token, a lane every 32nd word; four tokens a wave.
 * tf_ds_aux_short_race_part: tf_ds_aux_markov_race_part_top2's tile over 256 entries of the list: score = logit + the
 *   entry's Markov row . the previous token's embedding (fp32), drawn with the row's key under the token's own id, so a
 *   token has the draw the full race and the verify row give it. tf_ds_aux_markov_race_finish_top2 reduces the tiles. */
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include "abi.h"

#define TF_GLOBAL __attribute__((address_space(1)))

namespace {
constexpr int D = TF_DS_SHORT_D, GROUP = TF_DS_SHORT_GROUP, NG = D / GROUP, WORDS = D / 4, RANK = TF_DS_SHORT_RANK;
static_assert(TF_DS_SHORT_ROW == D + 2 * NG && WORDS % 32 == 0 && GROUP == 64, "the copy's row");

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

template <class T> __device__ inline TF_GLOBAL T* gp(uint64_t a) { return (TF_GLOBAL T*)a; }

__device__ inline float bf16(uint32_t h) { return __uint_as_float(h << 16); }

// 64 values' int8 (rounded to nearest, ties to even) and their scale
__device__ inline uint32_t pack4(const float* v, float inv) {
    uint32_t w = 0;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int q = (int)fminf(fmaxf(rintf(v[b] * inv), -127.0f), 127.0f);
        w |= (uint32_t)(q & 255) << (8 * b);
    }
    return w;
}

__device__ inline int entries(const TF_GLOBAL tf_ds_short_list* l) { return l->base + l->extra; }

__device__ inline int row_of(const TF_GLOBAL tf_ds_short_list* l, int i) { return i < l->base ? i : l->rows[i - l->base]; }

template <int N> __device__ inline void head(const tf_ds_aux_short_head_args& a) {
    __shared__ uint32_t lx[N][WORDS];
    __shared__ float ls[N][NG];
    const int t = threadIdx.x, wave = t >> 5, lane = t & 31;
    const TF_GLOBAL tf_ds_short_list* list = gp<const tf_ds_short_list>(a.list);
    const int n = entries(list);
    if ((int)blockIdx.x * 32 >= n) return;
    const TF_GLOBAL uint32_t* x = gp<const uint32_t>(a.x);
    const TF_GLOBAL float* xs = gp<const float>(a.xs);
    for (int i = t; i < N * WORDS; i += 256) (&lx[0][0])[i] = x[i];
    for (int i = t; i < N * NG; i += 256) (&ls[0][0])[i] = xs[i];
    __syncthreads();
    for (int k = 0; k < 4; ++k) {
        const int at = ((int)blockIdx.x * 4 + k) * 8 + wave;
        if (at >= n) break;
        const TF_GLOBAL uint32_t* w = gp<const uint32_t>(a.w + (uint64_t)row_of(list, at) * TF_DS_SHORT_ROW);
        const TF_GLOBAL uint16_t* sw = (const TF_GLOBAL uint16_t*)(w + WORDS);
        float acc[N];
#pragma unroll
        for (int r = 0; r < N; ++r) acc[r] = 0.0f;
#pragma unroll 4
        for (int j = 0; j < WORDS / 32; ++j) {
            const int d = lane + 32 * j, g = d >> 4;
            const uint32_t v = w[d];
            const float s = __half2float(__ushort_as_half(sw[g]));
#pragma unroll
            for (int r = 0; r < N; ++r) {
                const int q = __builtin_amdgcn_sudot4(true, v, true, lx[r][d], 0, false);
                acc[r] = __builtin_fmaf((float)q, s * ls[r][g], acc[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < N; ++r) {
            float y = acc[r];
#pragma unroll
            for (int o = 16; o; o >>= 1) y += __shfl_down(y, o, 32);
            if (lane == 0) gp<float>(a.out)[(int64_t)r * a.o_row + at] = y;
        }
    }
}

// the race's draw and order: aux_markov.hip's mix64, gumbel, better, top2 and join, the same operations
__device__ inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

__device__ inline float gumbel(uint64_t bits) {
    const uint64_t a = bits >> 11;
    float e; // -log(u)
    if (a < (1ull << 52)) e = -logf(((float)a + 0.5f) * 0x1p-53f);
    else e = -log1pf(-((float)((1ull << 53) - a - (a & 1ull)) * 0x1p-53f));
    return -logf(e);
}

__device__ inline bool better(float v, int i, float bv, int bi) {
    const bool n1 = v != v, n2 = bv != bv;
    return (n1 && (!n2 || i < bi)) || (!n1 && !n2 && (v > bv || (v == bv && i < bi)));
}

struct top2 {
    float v = -__int_as_float(0x7f800000);
    int i = 0x7fffffff;
    float r = -__int_as_float(0x7f800000);
};

__device__ inline float upper(float a, float b) { return a != a || a > b ? a : b; }

__device__ inline void join(top2& t, const top2& o) {
    if (better(o.v, o.i, t.v, t.i)) {
        t.r = upper(t.v, o.r);
        t.v = o.v;
        t.i = o.i;
    } else {
        t.r = upper(t.r, o.v);
    }
}

__device__ inline void join_wave(top2& t, int off) {
    for (; off > 0; off >>= 1) {
        top2 o;
        o.v = __shfl_down(t.v, off, 32);
        o.i = __shfl_down(t.i, off, 32);
        o.r = __shfl_down(t.r, off, 32);
        join(t, o);
    }
}
}  // namespace

// Thread (block * 256 + t) is a row of the copy: its weights [64 group, 64 group + 64) from g fp32 [4, 2, 16, half],
// the two ranks' gathered head columns of unit rows 64 group + 16 piece + r.
extern "C" __global__ __launch_bounds__(256) void tf_ds_aux_short_copy(tf_ds_aux_short_copy_args a) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= a.rows) return;
    const int tok = gp<const int32_t>(a.ids)[i];
    const int64_t col = (int64_t)(tok / a.half) * 16 * a.half + tok % a.half;
    const TF_GLOBAL float* g = gp<const float>(a.g) + col;
    float top = 0.0f;
    for (int k = 0; k < GROUP; ++k) top = fmaxf(top, fabsf(g[((int64_t)(k >> 4) * 32 + (k & 15)) * a.half]));
    const uint16_t half_scale = __half_as_ushort(__float2half(top / 127.0f));
    const float s = __half2float(__ushort_as_half(half_scale));
    const float inv = s > 0.0f ? 1.0f / s : 0.0f;
    TF_GLOBAL uint32_t* w = gp<uint32_t>(a.w + (uint64_t)i * TF_DS_SHORT_ROW);
    for (int k = 0; k < GROUP; k += 4) {
        float v[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) v[b] = g[((int64_t)((k + b) >> 4) * 32 + ((k + b) & 15)) * a.half];
        w[(a.group * GROUP + k) / 4] = pack4(v, inv);
    }
    ((TF_GLOBAL uint16_t*)(w + WORDS))[a.group] = half_scale;
}

// Row blockIdx.x of x (bf16) into int8 and its groups' fp32 scales: a thread a group.
extern "C" __global__ __launch_bounds__(96) void tf_ds_aux_short_x(tf_ds_aux_short_x_args a) {
    const int r = blockIdx.x, g = threadIdx.x;
    if (r >= a.n_rows || g >= NG) return;
    const TF_GLOBAL uint32_t* x = gp<const uint32_t>(a.x) + (int64_t)r * (D / 2) + g * (GROUP / 2);
    u32x4 b[GROUP / 8];
#pragma unroll
    for (int k = 0; k < GROUP / 8; ++k) b[k] = *(const TF_GLOBAL u32x4*)(x + 4 * k);
    float v[GROUP];
    float top = 0.0f;
#pragma unroll
    for (int k = 0; k < GROUP; ++k) {
        const uint32_t p = b[k / 8][(k / 2) % 4];
        v[k] = bf16((k & 1) ? p >> 16 : p & 0xffffu);
        top = fmaxf(top, fabsf(v[k]));
    }
    const float s = top / 127.0f;
    const float inv = s > 0.0f ? 1.0f / s : 0.0f;
    TF_GLOBAL uint32_t* q = gp<uint32_t>(a.q) + (int64_t)r * WORDS + g * (GROUP / 4);
#pragma unroll
    for (int k = 0; k < GROUP; k += 4) q[k / 4] = pack4(v + k, inv);
    gp<float>(a.qs)[(int64_t)r * NG + g] = s;
}

extern "C" __global__ __launch_bounds__(256) void tf_ds_aux_short_head5(tf_ds_aux_short_head_args a) { head<5>(a); }
extern "C" __global__ __launch_bounds__(256) void tf_ds_aux_short_head10(tf_ds_aux_short_head_args a) { head<10>(a); }

// The best and runner-up of entries [256 tile, 256 tile + 256) of the list for row blockIdx.y, into pv / pi / pr
// [row, tile]: a thread an entry. A tile past the list leaves -inf and no token.
extern "C" __global__ __launch_bounds__(256) void tf_ds_aux_short_race_part(tf_ds_aux_short_race_args a) {
    const int tile = blockIdx.x, r = blockIdx.y;
    if (r >= a.n_rows || tile >= a.n_part) return;
    __shared__ float e[RANK];
    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ float sr[8];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const TF_GLOBAL tf_ds_short_list* list = gp<const tf_ds_short_list>(a.list);
    const int n = entries(list), at = tile * 256 + t;
    top2 b;
    if (tile * 256 < n) {
        const int64_t tok = gp<const int64_t>(a.tok)[(int64_t)r * a.t_stride];
        e[t] = bf16(gp<const uint16_t>(a.emb)[tok * RANK + t]);
        __syncthreads();
        if (at < n) {
            const TF_GLOBAL tf_ds_markov_key* kp = gp<const tf_ds_markov_key>(a.keys) + r;
            const int id = gp<const int32_t>(a.ids)[row_of(list, at)];
            const TF_GLOBAL u32x4* m = (const TF_GLOBAL u32x4*)(gp<const uint16_t>(a.head) + (int64_t)id * RANK);
            float bias = 0.0f;
#pragma unroll 4
            for (int k = 0; k < RANK / 8; ++k) {
                const u32x4 p = m[k];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint16_t h = (uint16_t)((j & 1) ? p[j / 2] >> 16 : p[j / 2]);
                    bias = __builtin_fmaf(__half2float(__ushort_as_half(h)), e[8 * k + j], bias);
                }
            }
            const float score = gp<const float>(a.lg)[(int64_t)r * a.l_row + at] + bias;
            const uint64_t h = mix64(mix64(kp->seed + 0x9E3779B97F4A7C15ull) ^ ((kp->position + (uint64_t)a.step) * 0xD1B54A32D192ED03ull));
            top2 o;
            o.v = kp->inv_t > 0.0f ? score * kp->inv_t + gumbel(mix64(h ^ (uint64_t)id)) : score;
            o.i = id;
            join(b, o);
        }
    }
    join_wave(b, 16);
    if (lane == 0) {
        sv[warp] = b.v;
        si[warp] = b.i;
        sr[warp] = b.r;
    }
    __syncthreads();
    if (warp != 0) return;
    b = top2();
    if (lane < 8) {
        b.v = sv[lane];
        b.i = si[lane];
        b.r = sr[lane];
    }
    join_wave(b, 4);
    if (lane == 0) {
        const int64_t to = (int64_t)r * a.n_part + tile;
        gp<float>(a.pv)[to] = b.v;
        gp<int32_t>(a.pi)[to] = b.i;
        gp<float>(a.pr)[to] = b.r;
    }
}
