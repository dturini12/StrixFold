/* The iGPU's half of a prompt chunk on the card (card/fill_igpu.zig launches them on the engine's stream; card/fill_slab.zig has
 * the shared memory, who writes what, and why a place may be used again from layer to layer). For each layer and part:
 *   take   waits for xf (rank 0: the card's flag; rank 1: the link receiver's), copies the part's x to the device;
 *   give   stores this rank's partial, raises own0 or own1. It waits for nothing;
 * and once a chunk:
 *   back   waits for back, copies the streams' rows and pre.
 * The epoch and the waits' limit come from the slab, the part's place from the launch. Waits, flags and faults are card_wait.h's:
 * with any fault line set a kernel returns without touching the slab's data, and give raises nothing.
 * A block a row, 256 threads, 8 or 16 bytes a thread and access, so that a wave's access is 256 or 512 bytes in a row: these
 * pages are not cached in L2, every access is DRAM's. A part has up to 1,024 blocks, more than the iGPU holds at once. One of
 * them looks at the flag without a pause, the others seldom. */
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "../../dsv41_card_fill_slab.h"
#include "card_wait.h"

namespace {
constexpr uint32_t D = TF_DS_CARD_D, T = 256;
typedef uint32_t words __attribute__((vector_size(16))); // (an array of HIP's uint4 goes through scratch memory)
}

/* x bf16 [n, 5120], the part's rows from 0 on; first: its first row in the chunk. Grid: n. */
extern "C" __global__ void __launch_bounds__(256) tf_ds_card_fill_take(uint8_t* slab, uint32_t part, uint32_t layer, uint32_t first, uint2* x) {
    __shared__ int go;
    const uint32_t r = blockIdx.x, t = threadIdx.x;
    if (t == 0) go = card_wait(slab, CARD_RELAXED(&card_desc(slab)->epoch), TF_DS_FILL_XFF_OFF, TF_DS_FILL_AT_XF, part, layer, layer, r == 0);
    __syncthreads();
    if (!go) return;
    constexpr uint32_t W = D / 4, C = W / T;
    const uint2* s = reinterpret_cast<const uint2*>(slab + TF_DS_FILL_XF_OFF) + (uint64_t)(first + r) * W + t;
    uint2* d = x + (uint64_t)r * W + t;
    uint2 v[C];
#pragma unroll
    for (uint32_t c = 0; c < C; ++c) v[c] = s[c * T];
#pragma unroll
    for (uint32_t c = 0; c < C; ++c) d[c * T] = v[c];
}

/* own fp32 [n, 5120]: the part's partial, to the region at `off`; `flag`: the region's flags (own0's or own1's). Grid: n. */
extern "C" __global__ void __launch_bounds__(256) tf_ds_card_fill_give(uint8_t* slab, uint32_t part, uint32_t layer, uint32_t first, uint32_t off, uint32_t flag, const words* own) {
    __shared__ int go;
    __shared__ uint32_t epoch;
    const uint32_t r = blockIdx.x, t = threadIdx.x;
    constexpr uint32_t W = D / 4, C = W / T;
    const words* s = own + (uint64_t)r * W + t;
    words v[C];
#pragma unroll
    for (uint32_t c = 0; c < C; ++c) v[c] = s[c * T]; // (before the look at the faults: it hides their latency)
    if (t == 0) {
        epoch = CARD_RELAXED(&card_desc(slab)->epoch);
        go = !card_faulted(slab);
    }
    __syncthreads();
    if (go) {
        words* d = reinterpret_cast<words*>(slab + off) + (uint64_t)(first + r) * W + t;
#pragma unroll
        for (uint32_t c = 0; c < C; ++c) d[c * T] = v[c];
    }
    card_raise(slab, flag, part, layer, epoch, go != 0);
}

/* The rows from back_first on: h bf16 [n, 4, 5120], pre fp32 [n, 4]. Grid: n = back_count. */
extern "C" __global__ void __launch_bounds__(256) tf_ds_card_fill_back(uint8_t* slab, words* h, words* pre) {
    __shared__ int go;
    const uint32_t r = blockIdx.x, t = threadIdx.x;
    if (t == 0) go = card_wait(slab, CARD_RELAXED(&card_desc(slab)->epoch), TF_DS_FILL_BACKF_OFF, TF_DS_FILL_AT_BACK, 0, TF_DS_FILL_LAYERS, 0, r == 0);
    __syncthreads();
    if (!go) return;
    constexpr uint32_t W = TF_DS_FILL_HC * D / 8, C = W / T;
    const words* s = reinterpret_cast<const words*>(slab + TF_DS_FILL_BACK_H_OFF) + (uint64_t)r * W + t;
    words* d = h + (uint64_t)r * W + t;
    if (t == 0) pre[r] = reinterpret_cast<const words*>(slab + TF_DS_FILL_BACK_PRE_OFF)[r];
    words v[C];
#pragma unroll
    for (uint32_t c = 0; c < C; ++c) v[c] = s[c * T];
#pragma unroll
    for (uint32_t c = 0; c < C; ++c) d[c * T] = v[c];
}

/* Mask up to max_hot routed slots present in the layer's hot map (place >= 1) and always drop slot 6 (shared expert)
 * when TF_DS_CARD_FILL_HOT runs them on the card. Grid: 1 block of 256 threads per <=256-row slice. */
extern "C" __global__ void __launch_bounds__(256) tf_ds_card_fill_drop_hot(int32_t* pick, float* wts, const int16_t* hot,
                                                                           uint32_t rows, uint32_t max_hot) {
    const uint32_t row = threadIdx.x;
    if (row >= rows) return;
    constexpr uint32_t SLOTS = 7u, EXPERTS = 384u;
    const uint32_t base = row * SLOTS;
    uint32_t n = 0u;
    for (uint32_t k = 0u; k + 1u < SLOTS; ++k) {
        const uint32_t i = base + k;
        const int32_t id = pick[i];
        const int32_t place = (id >= 0 && id < (int32_t)EXPERTS) ? (int32_t)hot[id] : -1;
        if (place >= 1 && n < max_hot) {
            ++n;
            pick[i] = -1;
            wts[i] = 0.0f;
        }
    }
    pick[base + SLOTS - 1u] = -1;
    wts[base + SLOTS - 1u] = 0.0f;
}
