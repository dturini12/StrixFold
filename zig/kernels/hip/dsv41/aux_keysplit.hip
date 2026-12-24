/* An index layer's selection split between two ranks by its keys. ADAPTER.md section 6: group "aux", one by-value struct
 * each (abi.h), registered in registry.json.
 *
 * Rank 0 scores columns [0, cut) of a row, rank 1 columns [cut, vis), both as columns from 0 on. A rank keeps the k largest
 * keys of its half (tf_ds_aux_topk_keys_tiles), the ranks exchange them, and tf_ds_aux_topk_merge picks the k largest of the
 * 2 k: the ids tf_ds_aux_topk_i64_tiles gives over the whole row, byte for byte.
 *
 * Why the same ids: a key is the score's ordered bits (high half) above 0xffffffff - column, so keys are unique and equal
 * scores go to the lower column. A half's column c is column c + first of the row: its key less `first`, which borrows
 * nothing from the score bits (c + first < 2^32) and keeps the half's order. So each of the row's k largest keys is among
 * the k largest of its own half. Padding (a dead tile's keys: INT64_MIN, 0 here with the sign flipped) is no key: it is
 * never counted, offset or picked.
 *
 * Both lists are in ascending column order, padding last: tf_ds_aux_topk_keys_tiles sorts its own, and the merge, whose
 * lower half's columns all lie before the upper half's, only compacts. */
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "abi.h"

#define TF_GLOBAL __attribute__((address_space(1)))

namespace {
constexpr int K_MAX = 512;                                     // keys a list; also tiles a row
constexpr uint64_t SIGN = 0x8000000000000000ull;               // signed order as unsigned: padding is 0

template <class T> __device__ __forceinline__ TF_GLOBAL T* gp(uint64_t a) { return (TF_GLOBAL T*)a; }

// The bin of hist [256] holding the want-th largest key and the keys above it (aux.hip's topk_bin): wave 0 only.
__device__ __forceinline__ void digit_bin(const unsigned int* hist, int want, int& bin, int& above) {
    const int lane = threadIdx.x & 31;
    unsigned int v[8], s = 0;                                  // lane l: bins 255 - 8 l - j, j = 0..7 (descending)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = hist[255 - 8 * lane - j];
        s += v[j];
    }
    unsigned int incl = s;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned int t = __shfl_up(incl, o, 32);
        if (lane >= o) incl += t;
    }
    const unsigned int excl = incl - s;
    const uint64_t hit = __ballot(incl >= (unsigned int)want && excl < (unsigned int)want);
    const int src = __ffsll((unsigned long long)hit) - 1;      // exists: more than `want` keys are live
    unsigned int c = excl;
    int b = 0;
    if (lane == src) {
        b = 255 - 8 * lane - 7;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (c + v[j] >= (unsigned int)want) {
                b = 255 - 8 * lane - j;
                break;
            }
            c += v[j];
        }
    }
    bin = __shfl(b, src, 32);
    above = (int)__shfl(c, src, 32);
}

struct Floor {
    uint64_t prefix, mask;
    __device__ __forceinline__ bool takes(uint64_t u) const { return u != 0 && (u & mask) >= prefix; }
};

// The least key of the k largest of a block's keys (1024 threads, N a thread, 0: none): takes() holds for exactly
// min(k, live keys) of them. A radix select from the top digit, over at the first bin with exactly the keys still wanted.
template <int N> __device__ __forceinline__ Floor key_floor(const uint64_t (&u)[N], int k) {
    __shared__ unsigned int hist[256];
    __shared__ uint64_t prefix_s, mask_s;
    __shared__ int live_s, want_s, done_s;
    const int tid = (int)threadIdx.x;
    if (tid == 0) {
        prefix_s = 0;
        mask_s = 0;
        live_s = 0;
        want_s = k;
    }
    __syncthreads();
    int live = 0;
#pragma unroll
    for (int j = 0; j < N; ++j) live += u[j] != 0;
    if (live) atomicAdd(&live_s, live);
    __syncthreads();
    if (tid == 0) done_s = live_s <= k;                        // a short row: every key it has
    for (int d = 7; d >= 0; --d) {
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        if (done_s) break;
        const uint64_t prefix = prefix_s, mask = mask_s;
#pragma unroll
        for (int j = 0; j < N; ++j)
            if (u[j] != 0 && (u[j] & mask) == prefix) atomicAdd(&hist[(u[j] >> (8 * d)) & 0xff], 1u);
        __syncthreads();
        if (tid < 32) {
            const int want = want_s;
            int b, above;
            digit_bin(hist, want, b, above);
            if (tid == 0) {
                const int rest = want - above;
                want_s = rest;
                prefix_s = prefix | ((uint64_t)b << (8 * d));
                mask_s = mask | (0xffull << (8 * d));
                done_s = (int)hist[b] == rest;
            }
        }
        __syncthreads();
    }
    return {prefix_s, mask_s};
}
}  // namespace

// The k largest keys of each row's k picked 64-key tiles (as tf_ds_aux_topk_i64_tiles reads them), int64 [rows, k] into out
// in ascending column order, INT64_MIN past the row's live keys. k a power of two up to 512; vis is not read.
extern "C" __global__ void __launch_bounds__(1024) tf_ds_aux_topk_keys_tiles(tf_ds_aux_topk_tiles_args a) {
    constexpr int N = 32;                                      // keys a thread: 512 tiles of 64
    __shared__ int64_t tpos_s[K_MAX];
    __shared__ uint64_t by_col[K_MAX];                         // column above score bits
    __shared__ int count_s;
    const int r = (int)blockIdx.x, tid = (int)threadIdx.x, k = a.k;
    if (r >= a.rows) return;
    const TF_GLOBAL int64_t* row = gp<const int64_t>(a.keys) + (int64_t)r * a.ks;
    if (tid < k) {
        tpos_s[tid] = (gp<const int64_t>(a.tpos) + (int64_t)r * k)[tid];
        by_col[tid] = 0xffffffff00000000ull;                   // padding: past every column, score bits 0
    }
    if (tid == 0) count_s = 0;
    __syncthreads();

    // 16 groups of 64 threads, a tile each a step (256-byte loads a wave)
    const int g = tid >> 6, off = tid & 63;
    uint64_t u[N];
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const int tj = j * 16 + g;
        u[j] = 0;
        if (tj < k) {
            const int64_t pos = tpos_s[tj];
            if (pos >= 0) {
                const int64_t t = (pos >> 6) * 64 + off;
                if (t < a.n) u[j] = (uint64_t)row[t] ^ SIGN;
            }
        }
    }
    const Floor f = key_floor(u, k);
#pragma unroll
    for (int j = 0; j < N; ++j)
        if (f.takes(u[j])) {
            const int at = atomicAdd(&count_s, 1);
            if (at < k) by_col[at] = (uint64_t)(0xffffffffu - (uint32_t)u[j]) << 32 | u[j] >> 32;
        }
    for (int size = 2; size <= k; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            __syncthreads();
            const int j = tid ^ stride;
            if (tid < k && j > tid) {
                const uint64_t x = by_col[tid], y = by_col[j];
                if ((x > y) == ((tid & size) == 0)) {
                    by_col[tid] = y;
                    by_col[j] = x;
                }
            }
        }
    }
    __syncthreads();
    if (tid < k) {
        const uint64_t x = by_col[tid];
        (gp<int64_t>(a.out) + (int64_t)r * k)[tid] = (int64_t)((x << 32 | (uint32_t)(0xffffffffu - (uint32_t)(x >> 32))) ^ SIGN);
    }
}

// The ids of the k largest keys of a row's two lists, ascending, -1 for a column at or past vis[r] and past the live keys.
// lo's columns are the row's own, below cut[r] (one at or past it is no key of that half and is dropped); hi's count from
// cut[r]. k up to 512; a row a block, a key a thread.
extern "C" __global__ void __launch_bounds__(1024) tf_ds_aux_topk_merge(tf_ds_aux_topk_merge_args a) {
    __shared__ int wave_s[32];
    const int r = (int)blockIdx.x, tid = (int)threadIdx.x, k = a.k;
    if (r >= a.rows) return;
    const int w = tid >> 5, lane = tid & 31, at = tid & (K_MAX - 1);
    const bool upper = tid >= K_MAX;
    const int64_t cut = gp<const int64_t>(a.cut)[r];
    uint64_t u[1] = {0};
    if (at < k) {
        u[0] = (uint64_t)(gp<const int64_t>(upper ? a.hi : a.lo) + (int64_t)r * k)[at] ^ SIGN;
        if (u[0] != 0) {
            if (upper) u[0] -= (uint64_t)cut;
            else if ((int64_t)(0xffffffffu - (uint32_t)u[0]) >= cut) u[0] = 0;
        }
    }
    const bool take = key_floor(u, k).takes(u[0]);
    const uint32_t bits = (uint32_t)__ballot(take);
    if (lane == 0) wave_s[w] = __popc(bits);
    __syncthreads();
    // the picked keys before this wave's, and all of them
    int before = lane < w ? wave_s[lane] : 0, all = wave_s[lane];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        before += __shfl_xor(before, o, 32);
        all += __shfl_xor(all, o, 32);
    }
    TF_GLOBAL int64_t* out = gp<int64_t>(a.out) + (int64_t)r * k;
    if (take) {
        const int64_t c = (int64_t)(0xffffffffu - (uint32_t)u[0]);
        out[before + __popc(bits & ((1u << lane) - 1u))] = c < gp<const int64_t>(a.vis)[r] ? c : -1;
    }
    if (tid >= all && tid < k) out[tid] = -1;
}
