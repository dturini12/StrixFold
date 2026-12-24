/* The drafter's confidence product on gfx1151 in place of the hipBLAS sgemm and the row copies before it
 * (TF_DS_DRAFT_CONF). ADAPTER.md section 6: group "aux", one by-value struct (tf_ds_aux_draft_conf_args, abi.h),
 * registered in registry.json.
 *
 * What the library computes for a row (its gfx1151 kernel for this sgemm, one output column a row): acc = +0, then
 * acc = fma(x[k], w[k], acc) for k = 0 .. 5375 in order, rounded to nearest with subnormals kept, then acc * 1. This is
 * the same chain, so the same bits; a sum split over lanes or tiles is not. x = [the row's collapsed stream xc (5120),
 * the embedding row of the token its step read (256)], both bf16 widened exactly (the high half of the fp32's bits,
 * glue.bf16_to_f32); w the head's weight, fp32.
 * Work: a lane a row, 32 rows a block. The loads of a block of 64 values are issued before the previous block's sums. */
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "abi.h"

#define TF_GLOBAL __attribute__((address_space(1)))

namespace {
constexpr int D = TF_DS_AUX_DRAFT_CONF_D, RANK = TF_DS_AUX_DRAFT_CONF_RANK;
constexpr int B = 64;                                          // values a block
constexpr int NB = (D + RANK) / B, ND = D / B;
static_assert(D % B == 0 && RANK % B == 0 && NB % 2 == 0, "chain() steps two whole blocks at a time");

template <class T> __device__ inline TF_GLOBAL T* gp(uint64_t a) { return (TF_GLOBAL T*)a; }

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef float f32x4 __attribute__((ext_vector_type(4)));

struct Vals {
    u32x4 x[B / 8]; // bf16 pairs
    f32x4 w[B / 4];
};

__device__ __forceinline__ void load(Vals& b, const TF_GLOBAL uint16_t* x, const TF_GLOBAL float* w) {
#pragma unroll
    for (int i = 0; i < B / 8; ++i) b.x[i] = *(const TF_GLOBAL u32x4*)(x + 8 * i);
#pragma unroll
    for (int i = 0; i < B / 4; ++i) b.w[i] = *(const TF_GLOBAL f32x4*)(w + 4 * i);
    asm volatile("" : : : "memory");                           // the scheduler may not sink these loads into the sums
}

__device__ __forceinline__ float sum(const Vals& b, float acc) {
#pragma unroll
    for (int i = 0; i < B; ++i) {
        const uint32_t pair = b.x[i / 8][(i / 2) % 4];
        acc = fmaf(b.w[i / 4][i % 4], __uint_as_float((i & 1) ? (pair & 0xFFFF0000u) : (pair << 16)), acc);
    }
    return acc;
}

// block p's values of x: from xc, then from emb. (The barrier keeps the choice a select: as a branch the loads move into
// it, behind the sums they are to run under.)
__device__ __forceinline__ const TF_GLOBAL uint16_t* at(const TF_GLOBAL uint16_t* xc, const TF_GLOBAL uint16_t* emb, int p) {
    uint64_t x = (uint64_t)(p < ND ? xc : emb - D) + (uint64_t)p * (B * sizeof(uint16_t));
    asm volatile("" : "+v"(x));
    return gp<const uint16_t>(x);
}

__device__ __forceinline__ float chain(const TF_GLOBAL uint16_t* xc, const TF_GLOBAL uint16_t* emb, const TF_GLOBAL float* w) {
    float acc = 0.f;
    Vals a, b;                                                 // two names, not an array: indexed, they go to scratch
    load(a, xc, w);
    for (int i = 0; i < NB; i += 2) {
        const int p = i + 1, q = i + 2 < NB ? i + 2 : 0;       // the last step loads block 0 again, not used
        load(b, at(xc, emb, p), w + p * B);
        acc = sum(a, acc);
        load(a, at(xc, emb, q), w + q * B);
        acc = sum(b, acc);
    }
    return acc;
}
} // namespace

// out[r] for r = i * steps + j < n_rows, stream i's step j: xc row i * block + j, token tok[i * (steps + 1) + j]. A token
// outside the vocabulary sets *invalid, as glue.gather_rows does, and its confidence is a NaN. Grid ceil(n_rows / 32).
extern "C" __global__ __launch_bounds__(32) void tf_ds_aux_draft_conf(tf_ds_aux_draft_conf_args a) {
    const int lane = threadIdx.x;
    const int row = blockIdx.x * 32 + lane;
    const TF_GLOBAL uint16_t* xc = gp<const uint16_t>(a.xc);
    // every line (128 B) of w and of the rows of xc once, the lanes side by side: the chains then wait on L2, not DRAM
    if (blockIdx.x == 0) {
        uint32_t sink = 0;
        for (int l = lane; l < (D + RANK) / 32; l += 32) sink |= gp<const uint32_t>(a.w)[l * 32];
        for (int first = 0; first < a.n_rows; first += a.steps) {
            const TF_GLOBAL uint16_t* s = xc + (int64_t)(first / a.steps) * a.block * D;
            for (int l = lane; l < a.steps * (D / 64); l += 32) sink |= *(const TF_GLOBAL uint32_t*)(s + l * 64);
        }
        asm volatile("" : : "v"(sink));
    }
    if (row >= a.n_rows) return;
    const int i = row / a.steps, j = row % a.steps;
    int64_t t = gp<const int64_t>(a.tok)[(int64_t)i * (a.steps + 1) + j];
    const bool bad = t < 0 || t >= a.vocab;
    if (bad) {
        atomicExch((unsigned int*)a.invalid, 1u);
        t = 0;
    }
    uint64_t w = a.w;
    asm volatile("" : "+v"(w));                                // as a scalar address its loads take, and spill, SGPRs
    const float c = chain(xc + ((int64_t)i * a.block + j) * D, gp<const uint16_t>(a.emb) + t * RANK, gp<const float>(w));
    gp<float>(a.out)[row] = bad ? __uint_as_float(0x7FC00000u) : c;
}
