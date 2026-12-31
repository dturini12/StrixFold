/* The EXL3 linears of a prompt part on the card (fill.h: tf_ds_card_fill_gemm_*): the trellis words decoded and multiplied in one
 * kernel, so no unpacked weight is ever stored (upstream and the bench: an unpack launch, 80 MB of W, then a GEMM).
 *
 * A block makes 128 rows x 128 columns: warp (i, j) rows 64 i .., columns 32 j .., accumulators in registers over the whole of K,
 * tiles of 16 in order from 0 (the HIP prompt GEMM's chain), fp16 operands, fp32 sums. The rotated rows and the words of the
 * next k tiles stream through a cp.async ring in shared memory; each warp decodes its two weight tiles straight into the tensor
 * core's operand layout (dense.cuh). The epilogue is the decode kernels' and HIP's: fp32 butterflies, no matrix product.
 *
 * A row's bits: its own row of the tensor cores' product, then its own butterflies; neither M nor its place in a tile enters. */
#include "fill.h"
#include "dense.cuh"

/* Tests only, builds broken on purpose: 4 the codebook's step one fp16 ulp off, 5 the epilogue sums rounded to bf16 first,
 * 6 a sum that depends on where the part is cut, 19 fill_engram_rot takes rank 0's columns twice */
#ifndef TF_DS_CARD_FILL_BREAK
#define TF_DS_CARD_FILL_BREAK 0
#endif

namespace {
using namespace tf_ds_card_dense;
constexpr int NT = TF_DS_CARD_FILL_BLOCK, MB = TF_DS_CARD_FILL_GEMM_RB;

// four 8 x 8 matrices of 16-bit values, each 128 contiguous bytes: lane 8 m + r names row r of matrix m
TF_FI void ldm(uint32_t (&d)[4], const void* p) { tf_ds_card_ldm(d, p); }

template <int K2>
TF_FI void fill_gemm(const tf_ds_exl3_gargs& args) {
    constexpr int TW = 4 * K2, WB = 8 * TW * 4, AB = MB * 32, SLOT = AB + WB, RING = 2;   // double-buffered LDS staging (replaces cp.async ring)
    constexpr int SM = RING * SLOT > 64 * 128 * 4 ? RING * SLOT : 64 * 128 * 4;
    __shared__ __align__(128) unsigned char sm[SM];

    const int task = blockIdx.x;
    int li = 0;
#pragma unroll
    for (int q = 1; q < TF_DS_EXL3_GMAX; ++q)
        if (q < args.n && task >= args.l[q].first) li = q;
    const tf_ds_exl3_glayer& L = args.l[li];
    const int M = args.M, mt = (M + MB - 1) / MB, b = task - L.first;
    const int nb = b / mt, r0 = b % mt * MB, col0 = nb * 128;   // (the rows' tiles of a column block run side by side: one read of its words)
    if (nb >= L.N >> 7) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wi = warp >> 2, wj = warp & 3, g = lane >> 2, t4 = lane & 3;
    const int steps = L.K >> 4;
    const int64_t word_step = L.stride_k * 4;
    // staging: thread t brings row t / 2, half t % 2 of a k tile's rows, and 16 bytes of its words
    const int ar = tid >> 1, ah = tid & 1;
    const char* ap = (const char*)((const uint16_t*)L.xh + (size_t)min(r0 + ar, M - 1) * L.ldx + 8 * ah);
    const char* wp = (const char*)((const uint32_t*)L.T + nb * L.stride_nb + tid * 4);
    const bool words = tid * 16 < WB;
    unsigned char* const base = sm;
    unsigned char* const a_to = base + (ar >> 4) * 512 + (ah * 2 + ((ar >> 3) & 1)) * 128 + (ar & 7) * 16;
    unsigned char* const w_to = base + AB + tid * 16;
    const unsigned char* const a_at = base + wi * 4 * 512 + (lane >> 3) * 128 + (lane & 7) * 16;
    const LaneWords lw = lane_words<K2>(lane);
    const unsigned char* const w_at = base + AB + wj * 2 * TW * 4;
    uint4 next_a = make_uint4(0u, 0u, 0u, 0u), next_w = make_uint4(0u, 0u, 0u, 0u);
    if (steps > 0) {
        next_a = *reinterpret_cast<const uint4*>(ap);
        if (words) next_w = *reinterpret_cast<const uint4*>(wp);
    }
    ap += 32;
    wp += word_step;
    float acc[4][2][2][4] = {};   // [16 rows][weight tile][8 columns]
#pragma unroll 1
    for (int j = 0; j < steps; ++j) {
        const size_t s = (size_t)(j & (RING - 1)) * SLOT;
        *reinterpret_cast<uint4*>(a_to + s) = next_a;
        if (words) *reinterpret_cast<uint4*>(w_to + s) = next_w;
        __syncthreads();   // slot (j & 1) ready; previous iteration already finished with slot ((j + 1) & 1)
        if (j + 1 < steps) {
            next_a = *reinterpret_cast<const uint4*>(ap);
            if (words) next_w = *reinterpret_cast<const uint4*>(wp);
        }
        ap += 32;
        wp += word_step;
        uint32_t w[2][4], a[4];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const uint32_t* tp = reinterpret_cast<const uint32_t*>(w_at + s + t * TW * 4);
            uint32_t v[8];
            lane_states<K2>(tp[lw.w0], tp[lw.w1], tp[lw.w2], lw, v);
#pragma unroll
            for (int q = 0; q < 4; ++q) w[t][q] = decode2(v[2 * q], v[2 * q + 1]);
            if (TF_DS_CARD_FILL_BREAK == 4 && j == 5) w[t][1] ^= 1u;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            ldm(a, a_at + s + i * 512);
#pragma unroll
            for (int t = 0; t < 2; ++t) mma16816_pair(acc[i][t][0], acc[i][t][1], a, w[t]);
        }
    }
    __syncthreads();
    // the epilogue, 64 rows at a time (128 x 128 sums do not fit): 16-row groups 2 p and 2 p + 1 of both halves
    float* red = reinterpret_cast<float*>(sm);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float (&v)[4] = acc[2 * p + i][t][h];
                    float* to = red + (wi * 32 + i * 16 + g) * 128 + wj * 32 + t * 16 + h * 8 + 2 * t4;
                    *reinterpret_cast<float2*>(to) = make_float2(v[0], v[1]);
                    *reinterpret_cast<float2*>(to + 8 * 128) = make_float2(v[2], v[3]);
                }
        __syncthreads();
        for (int lr = warp; lr < 64; lr += 8) {
            const int row = r0 + (lr >> 5) * 64 + p * 32 + (lr & 31);
            if (row >= M) continue;
            const float4 u = *reinterpret_cast<const float4*>(red + lr * 128 + 4 * lane);
            float v[4] = {u.x, u.y, u.z, u.w};
            if (TF_DS_CARD_FILL_BREAK == 5)
                for (int e = 0; e < 4; ++e) v[e] = bf16r(v[e]);
            if (TF_DS_CARD_FILL_BREAK == 6 && row == 0 && lane == 0) v[0] = __uint_as_float(__float_as_uint(v[0]) ^ 1u);
            finish(L, v, lane, row, col0);
        }
        __syncthreads();
    }
}
}  // namespace

#define TF_DS_CARD_FILL_GEMM(K2)                                                                                      \
    extern "C" __global__ __launch_bounds__(NT) void tf_ds_card_fill_gemm_k##K2(const __grid_constant__ tf_ds_exl3_gargs args) { \
        fill_gemm<K2>(args);                                                                                          \
    }
TF_DS_CARD_FILL_GEMM(10)
TF_DS_CARD_FILL_GEMM(12)
TF_DS_CARD_FILL_GEMM(16)

/* A warp a (row, 128 columns), 48 of them a row */
extern "C" __global__ __launch_bounds__(NT) void tf_ds_card_fill_engram_rot(const __grid_constant__ tf_ds_card_fill_engram_rot_args a) {
    const int row = blockIdx.x / 6, c = blockIdx.x % 6 * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, at = c * 128 + 4 * lane;
    const int rank = TF_DS_CARD_FILL_BREAK == 19 ? 0 : c / 24;
    float v[4], s[4];
    load4(a.x[rank], BF16, (size_t)row * 3072 + c % 24 * 128 + 4 * lane, v);
    load4(a.suh, F16, at, s);
    rot128_in(v, s, lane);
    store4(a.xh, F16, (size_t)row * 6144 + at, v);
}
