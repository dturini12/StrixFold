/* w-link's collectives proxy kernels (tools/dsv41-hip/COLLECTIVES-DESIGN.md section 2.5): the GPU half of tcp_proxy,
 * the all-gather that can live inside a HIP graph. Per gather, on the model stream:
 *   stage   copies this rank's block into its transmit slot of a mapped coherent slab and into its own place in recv,
 *           then publishes the slot (`ready = seq`) for the host proxy thread, which sends it over TCP and receives
 *           the peer's block into the slot's receive half (`done = seq`);
 *   collect waits for `done == seq` (one guard load per block, never per thread), copies the peer's block into recv,
 *           and releases the slot (`consumed = seq`).
 * The sequence number lives in the slab and is advanced by the stage kernel itself, so a replayed graph runs fresh
 * gathers; the size and site of each gather are written into its slot for the proxy, which never sees the host call.
 * Every wait is bounded (wall_clock64 ticks): on timeout or a set abort word the kernel sets abort and returns without
 * touching the data, and the host proxy fails the collective. Ordering: the copies end with __threadfence_system and
 * the flags are system-scope release stores / acquire loads on fine-grained (coherent) host memory, as the gpuvis
 * Phase-0 test validated on gfx1151 (0 element errors over 161,930 exchanges per rank, slots reused >= 1,275 times). */
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <stdint.h>
#include "abi.h"

// the slab header: tf_ds_coll_shared / tf_ds_coll_slot, one definition in abi.h (checked against tcp_proxy.zig)

__device__ __forceinline__ bool tf_ds_coll_aborted(tf_ds_coll_shared* s) {
    return __hip_atomic_load(&s->abort, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0;
}

// 2 only over 0: the host's 1 (its poison, close) stays, so the proxy's log tells a device wait that gave up from the
// host's abort (tcp_proxy.zig deviceGaveUp)
__device__ __forceinline__ void tf_ds_coll_fail(tf_ds_coll_shared* s) {
    uint32_t idle = 0u;
    __hip_atomic_compare_exchange_strong(&s->abort, &idle, 2u, __ATOMIC_RELEASE, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

// Copies `bytes` (any size; 16-byte words where both ends allow it) with the whole grid.
__device__ __forceinline__ void tf_ds_coll_copy(uint8_t* dst, const uint8_t* src, uint64_t bytes) {
    const uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
    if ((((uintptr_t)dst | (uintptr_t)src) & 15) == 0) {
        const uint64_t n16 = bytes / 16;
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (uint64_t i = tid; i < n16; i += step) d4[i] = s4[i];
        for (uint64_t i = n16 * 16 + tid; i < bytes; i += step) dst[i] = src[i];
    } else {
        for (uint64_t i = tid; i < bytes; i += step) dst[i] = src[i];
    }
}

// A stream-ordered completion marker, following the existing system-release producer event.
// No payload copy: NIC reads remain from the registered GPU allocation.
extern "C" __global__ void __launch_bounds__(32) tf_ds_coll_bulk_signal(uint64_t* ready, uint64_t sequence) {
    if (threadIdx.x == 0) {
        __threadfence_system();
        __hip_atomic_store(ready, sequence, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

/* stage: tx = slab transmit slots (nslot x slot_bytes), own = recv + rank * bytes (skipped when equal to send). */
extern "C" __global__ void __launch_bounds__(256) tf_ds_coll_stage(tf_ds_coll_shared* s, const uint8_t* send,
        uint8_t* tx, uint8_t* own, uint64_t bytes, uint64_t slot_bytes, uint32_t nslot, uint32_t site,
        uint64_t deadline_ticks) {
    __shared__ uint64_t q_s;
    __shared__ int go;
    if (threadIdx.x == 0) {
        go = 0;
        const uint64_t q = __hip_atomic_load(&s->seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) + 1;
        q_s = q;
        const uint32_t slot = (uint32_t)(q % nslot);
        // the slot is free once the gather nslot earlier through it was collected
        const uint64_t start = wall_clock64();
        while (!tf_ds_coll_aborted(s)) {
            const uint64_t c = __hip_atomic_load(&s->slot[slot].consumed, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            if (q <= nslot || c + nslot >= q) { go = 1; break; }
            if (wall_clock64() - start >= deadline_ticks) { tf_ds_coll_fail(s); break; }
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    if (!go) return;
    const uint64_t q = q_s;
    const uint32_t slot = (uint32_t)(q % nslot);
    tf_ds_coll_copy(tx + (uint64_t)slot * slot_bytes, send, bytes);
    if (own != send) tf_ds_coll_copy(own, send, bytes);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t n = __hip_atomic_fetch_add(&s->staged, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1;
        if (n == gridDim.x) {
            __hip_atomic_store(&s->staged, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            s->slot[slot].bytes = bytes;
            s->slot[slot].site = site;
            __hip_atomic_store(&s->seq, q, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            __hip_atomic_store(&s->slot[slot].ready, q, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

/* collect: rx = slab receive slots (nslot x slot_bytes), peer = recv + peer_rank * bytes. */
__device__ __forceinline__ bool tf_ds_coll_wait_done(tf_ds_coll_shared* s, uint32_t nslot, uint64_t deadline_ticks,
        uint64_t& q_out) {
    __shared__ int go;
    __shared__ uint64_t q_s;
    if (threadIdx.x == 0) {
        go = 0;
        const uint64_t q = __hip_atomic_load(&s->seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        q_s = q;
        const uint32_t slot = (uint32_t)(q % nslot);
        const uint64_t start = wall_clock64();
        while (!tf_ds_coll_aborted(s)) {
            const uint64_t d = __hip_atomic_load(&s->slot[slot].done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            if (d == q) { go = 1; break; }
            if (d > q || wall_clock64() - start >= deadline_ticks) { tf_ds_coll_fail(s); break; }
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    q_out = q_s;
    return go != 0;
}

__device__ __forceinline__ void tf_ds_coll_release(tf_ds_coll_shared* s, uint64_t q, uint32_t nslot) {
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t n = __hip_atomic_fetch_add(&s->collected, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1;
        if (n == gridDim.x) {
            __hip_atomic_store(&s->collected, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&s->slot[(uint32_t)(q % nslot)].consumed, q, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) tf_ds_coll_collect(tf_ds_coll_shared* s, const uint8_t* rx,
        uint8_t* peer, uint64_t bytes, uint64_t slot_bytes, uint32_t nslot, uint64_t deadline_ticks) {
    uint64_t q = 0;
    if (!tf_ds_coll_wait_done(s, nslot, deadline_ticks, q)) return;
    const uint32_t slot = (uint32_t)(q % nslot);
    tf_ds_coll_copy(peer, rx + (uint64_t)slot * slot_bytes, bytes);
    tf_ds_coll_release(s, q, nslot);
}

/* Fused collect + glue.add2_bf16 (COLL_FOLD for Engram gathers): reads peer directly from the RX slot, adds in
 * exact rank order (rank 0 + rank 1), rounds to nearest-even bf16 into `out`, and releases the slot. */
extern "C" __global__ void __launch_bounds__(256) tf_ds_coll_collect_add2_bf16(tf_ds_coll_shared* s,
        const uint8_t* rx, const float* own, __hip_bfloat16* out, uint64_t count, uint64_t slot_bytes,
        uint32_t nslot, uint32_t rank, uint64_t deadline_ticks) {
    uint64_t q = 0;
    if (!tf_ds_coll_wait_done(s, nslot, deadline_ticks, q)) return;
    const uint32_t slot = (uint32_t)(q % nslot);
    const float* peer = reinterpret_cast<const float*>(rx + (uint64_t)slot * slot_bytes);
    const float* g0 = (rank == 0) ? own : peer;
    const float* g1 = (rank == 0) ? peer : own;
    const uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
    if (((((uintptr_t)g0 | (uintptr_t)g1) & 15) == 0) && ((((uintptr_t)out) & 7) == 0)) {
        const uint64_t n4 = count >> 2;
        const float4* a4 = reinterpret_cast<const float4*>(g0);
        const float4* b4 = reinterpret_cast<const float4*>(g1);
        uint2* o4 = reinterpret_cast<uint2*>(out);
        for (uint64_t i = tid; i < n4; i += step) {
            const float4 a = a4[i], b = b4[i];
            const uint32_t h0 = __bfloat16_as_ushort(__float2bfloat16(a.x + b.x));
            const uint32_t h1 = __bfloat16_as_ushort(__float2bfloat16(a.y + b.y));
            const uint32_t h2 = __bfloat16_as_ushort(__float2bfloat16(a.z + b.z));
            const uint32_t h3 = __bfloat16_as_ushort(__float2bfloat16(a.w + b.w));
            o4[i] = make_uint2(h0 | (h1 << 16), h2 | (h3 << 16));
        }
        for (uint64_t i = (n4 << 2) + tid; i < count; i += step) out[i] = __float2bfloat16(g0[i] + g1[i]);
    } else {
        for (uint64_t i = tid; i < count; i += step) out[i] = __float2bfloat16(g0[i] + g1[i]);
    }
    tf_ds_coll_release(s, q, nslot);
}

/* Fused collect + _hc_post / _hc_post_only (COLL_FOLD): reads peer directly from the RX slot, sums g0 + g1 in exact
 * rank order -> bf16, contracts all 4 streams in exact _hc_post_only fmaf order (safe for h_out == h_in in place),
 * writes h_out, and releases the slot. Requires d % 4 == 0 and 16-byte aligned g0/g1, 8-byte aligned h_in/h_out. */
extern "C" __global__ void __launch_bounds__(256) tf_ds_coll_collect_hc_post(tf_ds_coll_shared* s,
        const uint8_t* rx, const float* own, const uint16_t* h_in, uint16_t* h_out, const float* post,
        const float* comb, uint32_t rows, uint32_t d, uint64_t slot_bytes, uint32_t nslot, uint32_t rank,
        uint64_t deadline_ticks) {
    uint64_t q = 0;
    if (!tf_ds_coll_wait_done(s, nslot, deadline_ticks, q)) return;
    const uint32_t slot = (uint32_t)(q % nslot);
    const float* peer = reinterpret_cast<const float*>(rx + (uint64_t)slot * slot_bytes);
    const float* g0 = (rank == 0) ? own : peer;
    const float* g1 = (rank == 0) ? peer : own;
    const uint32_t d4 = d >> 2;
    const uint64_t total4 = (uint64_t)rows * d4;
    const uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
    const float4* g0_4 = reinterpret_cast<const float4*>(g0);
    const float4* g1_4 = reinterpret_cast<const float4*>(g1);
    for (uint64_t idx = tid; idx < total4; idx += step) {
        const uint32_t r = (uint32_t)(idx / d4);
        const uint32_t col = (uint32_t)(idx % d4) << 2;
        const float4 a = g0_4[idx], b = g1_4[idx];
        const float yb[4] = {
            __bfloat162float(__float2bfloat16(a.x + b.x)),
            __bfloat162float(__float2bfloat16(a.y + b.y)),
            __bfloat162float(__float2bfloat16(a.z + b.z)),
            __bfloat162float(__float2bfloat16(a.w + b.w)),
        };
        const uint64_t hbase = (uint64_t)r * 4u * d + col;
        float xv[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint2 u = *reinterpret_cast<const uint2*>(h_in + hbase + (uint64_t)j * d);
            xv[j][0] = __uint_as_float(u.x << 16);
            xv[j][1] = __uint_as_float(u.x & 0xFFFF0000u);
            xv[j][2] = __uint_as_float(u.y << 16);
            xv[j][3] = __uint_as_float(u.y & 0xFFFF0000u);
        }
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            const float c0 = comb[(uint64_t)r * 16 + 0 * 4 + st];
            const float c1 = comb[(uint64_t)r * 16 + 1 * 4 + st];
            const float c2 = comb[(uint64_t)r * 16 + 2 * 4 + st];
            const float c3 = comb[(uint64_t)r * 16 + 3 * 4 + st];
            const float ps = post[(uint64_t)r * 4 + st];
            uint32_t ob[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float v = fmaf(ps, yb[e], fmaf(c3, xv[3][e], fmaf(c2, xv[2][e], fmaf(c0, xv[0][e], c1 * xv[1][e]))));
                ob[e] = __bfloat16_as_ushort(__float2bfloat16(v));
            }
            *reinterpret_cast<uint2*>(h_out + hbase + (uint64_t)st * d) = make_uint2(ob[0] | (ob[1] << 16), ob[2] | (ob[3] << 16));
        }
    }
    tf_ds_coll_release(s, q, nslot);
}

/* Exact gfx1151 wave32 DPP helpers matching aux_hc.hip / Triton _hc_mix_part & _hc_partial reductions. */
template <int S>
__device__ __forceinline__ float tf_ds_coll_dpp_shr16_add(float v) {
    const float prev = __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x110 | S, 0xF, 0xF, true));
    return prev + v;
}

__device__ __forceinline__ float tf_ds_coll_warp_sum_lane31(float v) {
    v = tf_ds_coll_dpp_shr16_add<8>(v);
    v = tf_ds_coll_dpp_shr16_add<4>(v);
    v = tf_ds_coll_dpp_shr16_add<2>(v);
    v = tf_ds_coll_dpp_shr16_add<1>(v);
    const float other = __shfl_xor(v, 16, 32);
    return v + other;
}

/* Fused collect + _hc_mix_part(POSTED=1, WORLD=2, D=5120, NB=40, SUB=128): RB=8, preloads FN/comb/post before wait. */
extern "C" __global__ void __launch_bounds__(256) tf_ds_coll_collect_hc_mix_part(tf_ds_coll_shared* s,
        const uint8_t* rx, const float* own, const uint16_t* h_in, uint16_t* h_out, const float* post,
        const float* comb, const float* fn_w, float* part, uint32_t rows, uint32_t d, uint64_t slot_bytes,
        uint32_t nslot, uint32_t rank, uint64_t deadline_ticks) {
    (void)d;
    constexpr uint32_t D = 5120u;
    constexpr uint32_t WIDE = 20480u;
    constexpr uint32_t NB = 40u;
    constexpr uint32_t KB = 512u;
    constexpr uint32_t RB = 8u;

    const uint32_t bid = blockIdx.x;
    const uint32_t r0 = (bid / NB) * RB;
    const uint32_t b = bid % NB;
    const uint32_t st = b / 10u;
    const uint32_t col_b = (b - st * 10u) * KB;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t nr = (r0 + RB < rows) ? RB : (rows > r0 ? rows - r0 : 0u);
    const uint32_t m0 = 3u * wave;

    // Preload all 4 sub-tiles of FN weights + comb/post BEFORE waiting on RX slot (hides RDMA/proxy latency).
    float4 w0_all[4], w1_all[4], w2_all[4];
#pragma unroll
    for (uint32_t t = 0; t < 4u; ++t) {
        const uint32_t fn_col = b * KB + t * 128u + lane * 4u;
        w0_all[t] = *reinterpret_cast<const float4*>(fn_w + (uint64_t)(m0 + 0u) * WIDE + fn_col);
        w1_all[t] = *reinterpret_cast<const float4*>(fn_w + (uint64_t)(m0 + 1u) * WIDE + fn_col);
        w2_all[t] = *reinterpret_cast<const float4*>(fn_w + (uint64_t)(m0 + 2u) * WIDE + fn_col);
    }

    float c0_w = 0.f, c1_w = 0.f, c2_w = 0.f, c3_w = 0.f, ps_w = 0.f;
    if (wave < nr) {
        const uint32_t rw = r0 + wave;
        c0_w = comb[(uint64_t)rw * 16u + 0u * 4u + st];
        c1_w = comb[(uint64_t)rw * 16u + 1u * 4u + st];
        c2_w = comb[(uint64_t)rw * 16u + 2u * 4u + st];
        c3_w = comb[(uint64_t)rw * 16u + 3u * 4u + st];
        ps_w = post[(uint64_t)rw * 4u + st];
    }

    uint64_t q = 0;
    if (!tf_ds_coll_wait_done(s, nslot, deadline_ticks, q)) return;

    const uint32_t slot = (uint32_t)(q % nslot);
    const float* peer = reinterpret_cast<const float*>(rx + (uint64_t)slot * slot_bytes);
    const float* g0 = (rank == 0) ? own : peer;
    const float* g1 = (rank == 0) ? peer : own;

    __shared__ __attribute__((aligned(16))) float xs[RB][128];
    __shared__ float ss_s[RB];
    __shared__ float out_s[RB][24];

    float acc[RB][3];
#pragma unroll
    for (uint32_t ri = 0; ri < RB; ++ri) {
        acc[ri][0] = 0.f;
        acc[ri][1] = 0.f;
        acc[ri][2] = 0.f;
    }

    float ss0 = 0.f, ss1 = 0.f, ss2 = 0.f, ss3 = 0.f;

#pragma unroll
    for (uint32_t t = 0; t < 4u; ++t) {
        const uint32_t col = col_b + t * 128u + lane * 4u;
        if (wave < nr) {
            const uint32_t rw = r0 + wave;
            const uint64_t g_off = (uint64_t)rw * D + col;
            const float4 a = *reinterpret_cast<const float4*>(g0 + g_off);
            const float4 bv = *reinterpret_cast<const float4*>(g1 + g_off);
            const float yb[4] = {
                __bfloat162float(__float2bfloat16(a.x + bv.x)),
                __bfloat162float(__float2bfloat16(a.y + bv.y)),
                __bfloat162float(__float2bfloat16(a.z + bv.z)),
                __bfloat162float(__float2bfloat16(a.w + bv.w)),
            };
            const uint64_t hbase = (uint64_t)rw * WIDE + col;
            float xv[4][4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint2 u = *reinterpret_cast<const uint2*>(h_in + hbase + (uint64_t)j * D);
                xv[j][0] = __uint_as_float(u.x << 16);
                xv[j][1] = __uint_as_float(u.x & 0xFFFF0000u);
                xv[j][2] = __uint_as_float(u.y << 16);
                xv[j][3] = __uint_as_float(u.y & 0xFFFF0000u);
            }
            uint32_t ob[4];
            float xf[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float v = fmaf(ps_w, yb[e], fmaf(c3_w, xv[3][e], fmaf(c2_w, xv[2][e], fmaf(c0_w, xv[0][e], c1_w * xv[1][e]))));
                ob[e] = __bfloat16_as_ushort(__float2bfloat16(v));
                xf[e] = __uint_as_float(ob[e] << 16);
            }
            *reinterpret_cast<uint2*>(h_out + hbase + (uint64_t)st * D) = make_uint2(ob[0] | (ob[1] << 16), ob[2] | (ob[3] << 16));
            *reinterpret_cast<float4*>(&xs[wave][lane * 4u]) = make_float4(xf[0], xf[1], xf[2], xf[3]);
            ss0 = fmaf(xf[0], xf[0], ss0);
            ss1 = fmaf(xf[1], xf[1], ss1);
            ss2 = fmaf(xf[2], xf[2], ss2);
            ss3 = fmaf(xf[3], xf[3], ss3);
        }
        __syncthreads();

        const float4 w0 = w0_all[t];
        const float4 w1 = w1_all[t];
        const float4 w2 = w2_all[t];
#pragma unroll
        for (uint32_t ri = 0; ri < RB; ++ri) {
            if (ri < nr) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[ri][lane * 4u]);
                acc[ri][0] = acc[ri][0] + tf_ds_coll_warp_sum_lane31(fmaf(w0.x, x.x, w0.y * x.y) + fmaf(w0.z, x.z, w0.w * x.w));
                acc[ri][1] = acc[ri][1] + tf_ds_coll_warp_sum_lane31(fmaf(w1.x, x.x, w1.y * x.y) + fmaf(w1.z, x.z, w1.w * x.w));
                acc[ri][2] = acc[ri][2] + tf_ds_coll_warp_sum_lane31(fmaf(w2.x, x.x, w2.y * x.y) + fmaf(w2.z, x.z, w2.w * x.w));
            }
        }
        __syncthreads();
    }

    if (wave < nr) {
        float sa = ss0 + ss1;
        float sb = ss2 + ss3;
        sa = tf_ds_coll_dpp_shr16_add<4>(sa); sb = tf_ds_coll_dpp_shr16_add<4>(sb);
        sa = tf_ds_coll_dpp_shr16_add<2>(sa); sb = tf_ds_coll_dpp_shr16_add<2>(sb);
        sa = tf_ds_coll_dpp_shr16_add<1>(sa); sb = tf_ds_coll_dpp_shr16_add<1>(sb);
        const float sp = sa + sb;
        const float sum_w0 = __shfl(sp, 7, 32) + __shfl(sp, 15, 32);
        const float sum_w1 = __shfl(sp, 23, 32) + __shfl(sp, 31, 32);
        if (lane == 0) ss_s[wave] = sum_w0 + sum_w1;
    }
    if (lane == 31) {
#pragma unroll
        for (uint32_t ri = 0; ri < RB; ++ri) {
            if (ri < nr) {
                out_s[ri][m0 + 0u] = acc[ri][0];
                out_s[ri][m0 + 1u] = acc[ri][1];
                out_s[ri][m0 + 2u] = acc[ri][2];
            }
        }
    }
    __syncthreads();
    if (wave < nr && lane < 25u) {
        const uint32_t rw = r0 + wave;
        float* pr = part + ((uint64_t)rw * NB + b) * 32u;
        pr[lane] = (lane < 24u) ? out_s[wave][lane] : ss_s[wave];
    }
    tf_ds_coll_release(s, q, nslot);
}

// Triton's float -> bf16 (round to nearest even; every NaN is 0x7fff) and its bare square root, as aux_hc.hip has them
__device__ __forceinline__ uint32_t tf_ds_coll_triton_bf16(float f) {
    if (f != f) return 0x7fffu;
    const uint32_t u = __float_as_uint(f);
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}

__device__ __forceinline__ float tf_ds_coll_hw_sqrt(float x) {
    float r;
    asm("v_sqrt_f32_e32 %0, %1" : "=v"(r) : "v"(x));
    return r;
}

template <int M>
__device__ __forceinline__ float tf_ds_coll_dpp_xor16(float v) {
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 | M, 0xF, 0xF, true));
}

/* Fused collect + the post + _hc_finish_s's role 1 (D=5120, WORLD=2): the next sublayer's input row `out` straight from
 * the peer's block. It needs the coefficients of the mix BEFORE (post, comb, pre_in); this site's own (_hc_mix_part of
 * h_out, _hc_sinkhorn) are first read at the next gather, and the caller launches them behind that one's stage. Every
 * input but the peer's block is loaded before the wait. A row a block; the sums in aux.hc_finish_d5120's order. */
extern "C" __global__ void __launch_bounds__(256) tf_ds_coll_collect_hc_row(tf_ds_coll_shared* s, const uint8_t* rx,
        const float* own, const uint16_t* h_in, uint16_t* h_out, const float* post, const float* comb,
        const float* pre_in, const uint16_t* nw, uint16_t* out, uint64_t slot_bytes, uint64_t deadline_ticks,
        uint32_t nslot, uint32_t rank, float eps) {
    constexpr uint32_t D = 5120u;
    constexpr uint32_t WIDE = 20480u;
    const uint64_t r = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;

    uint2 hv[5][4], nv[5];
    float4 ov[5];
#pragma unroll
    for (uint32_t c = 0; c < 5u; ++c) {
        const uint32_t d0 = c * 1024u + tid * 4u;
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) hv[c][j] = *reinterpret_cast<const uint2*>(h_in + r * WIDE + j * D + d0);
        nv[c] = *reinterpret_cast<const uint2*>(nw + d0);
        ov[c] = *reinterpret_cast<const float4*>(own + r * D + d0);
    }
    float cb[4][4], ps[4], pi[4];
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
        ps[j] = post[r * 4u + j];
        pi[j] = pre_in[r * 4u + j];
#pragma unroll
        for (uint32_t st = 0; st < 4u; ++st) cb[j][st] = comb[r * 16u + j * 4u + st];
    }

    uint64_t q = 0;
    if (!tf_ds_coll_wait_done(s, nslot, deadline_ticks, q)) return;
    const float* peer = reinterpret_cast<const float*>(rx + (q % nslot) * slot_bytes) + r * D;

    float4 pv[5];
#pragma unroll
    for (uint32_t c = 0; c < 5u; ++c) pv[c] = *reinterpret_cast<const float4*>(peer + c * 1024u + tid * 4u);

    __shared__ float sh_sum[8];
    uint32_t cc[5][2];
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (uint32_t c = 0; c < 5u; ++c) {
        const float4 a = rank == 0 ? ov[c] : pv[c], b = rank == 0 ? pv[c] : ov[c];
        const float yb[4] = {
            __bfloat162float(__float2bfloat16(a.x + b.x)),
            __bfloat162float(__float2bfloat16(a.y + b.y)),
            __bfloat162float(__float2bfloat16(a.z + b.z)),
            __bfloat162float(__float2bfloat16(a.w + b.w)),
        };
        float xv[4][4], xf[4][4];
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            xv[j][0] = __uint_as_float(hv[c][j].x << 16);
            xv[j][1] = __uint_as_float(hv[c][j].x & 0xFFFF0000u);
            xv[j][2] = __uint_as_float(hv[c][j].y << 16);
            xv[j][3] = __uint_as_float(hv[c][j].y & 0xFFFF0000u);
        }
#pragma unroll
        for (uint32_t st = 0; st < 4u; ++st) {
            uint32_t ob[4];
#pragma unroll
            for (uint32_t e = 0; e < 4u; ++e) {
                const float v = fmaf(ps[st], yb[e], fmaf(cb[3][st], xv[3][e], fmaf(cb[2][st], xv[2][e], fmaf(cb[0][st], xv[0][e], cb[1][st] * xv[1][e]))));
                ob[e] = __bfloat16_as_ushort(__float2bfloat16(v));
                xf[st][e] = __uint_as_float(ob[e] << 16);
            }
            *reinterpret_cast<uint2*>(h_out + r * WIDE + st * D + c * 1024u + tid * 4u) = make_uint2(ob[0] | (ob[1] << 16), ob[2] | (ob[3] << 16));
        }
        uint32_t cv[4];
#pragma unroll
        for (uint32_t e = 0; e < 4u; ++e) {
            cv[e] = tf_ds_coll_triton_bf16(fmaf(pi[3], xf[3][e], fmaf(pi[2], xf[2][e], fmaf(pi[0], xf[0][e], pi[1] * xf[1][e]))));
            const float f = __uint_as_float(cv[e] << 16);
            acc[e] = fmaf(f, f, acc[e]);
        }
        cc[c][0] = cv[0] | (cv[1] << 16);
        cc[c][1] = cv[2] | (cv[3] << 16);
    }
    const float wsum = tf_ds_coll_warp_sum_lane31((acc[0] + acc[1]) + (acc[2] + acc[3]));
    if ((tid & 31u) == 31u) sh_sum[wave] = wsum;
    __syncthreads();
    float bsum = sh_sum[tid & 7u];
    bsum = bsum + tf_ds_coll_dpp_xor16<4>(bsum);
    bsum = bsum + tf_ds_coll_dpp_xor16<2>(bsum);
    bsum = bsum + tf_ds_coll_dpp_xor16<1>(bsum);
    const float rinv = 1.0f / tf_ds_coll_hw_sqrt(bsum / (float)D + eps);
#pragma unroll
    for (uint32_t c = 0; c < 5u; ++c) {
        const uint32_t o0 = tf_ds_coll_triton_bf16(__uint_as_float(nv[c].x << 16) * (__uint_as_float(cc[c][0] << 16) * rinv));
        const uint32_t o1 = tf_ds_coll_triton_bf16(__uint_as_float(nv[c].x & 0xFFFF0000u) * (__uint_as_float(cc[c][0] & 0xFFFF0000u) * rinv));
        const uint32_t o2 = tf_ds_coll_triton_bf16(__uint_as_float(nv[c].y << 16) * (__uint_as_float(cc[c][1] << 16) * rinv));
        const uint32_t o3 = tf_ds_coll_triton_bf16(__uint_as_float(nv[c].y & 0xFFFF0000u) * (__uint_as_float(cc[c][1] & 0xFFFF0000u) * rinv));
        *reinterpret_cast<uint2*>(out + r * D + c * 1024u + tid * 4u) = make_uint2(o0 | (o1 << 16), o2 | (o3 << 16));
    }
    tf_ds_coll_release(s, q, nslot);
}

/* Fused collect + 2x copyRows transpose for R > 1 head logits (COLL_FOLD): writes rank 0's and rank 1's rows
 * directly into row-interleaved [rows, 2, row_bytes] `out` in one pass, skipping rd.hg[peer] and both copyRows. */
extern "C" __global__ void __launch_bounds__(256) tf_ds_coll_collect_head_rows(tf_ds_coll_shared* s,
        const uint8_t* rx, const uint8_t* own, uint8_t* out, uint64_t row_bytes, uint64_t slot_bytes,
        uint32_t rows, uint32_t nslot, uint64_t deadline_ticks, uint32_t rank) {
    uint64_t q = 0;
    if (!tf_ds_coll_wait_done(s, nslot, deadline_ticks, q)) return;
    const uint32_t slot = (uint32_t)(q % nslot);
    const uint8_t* peer = rx + (uint64_t)slot * slot_bytes;
    const uint8_t* g0 = (rank == 0) ? own : peer;
    const uint8_t* g1 = (rank == 0) ? peer : own;
    const uint64_t n16 = row_bytes >> 4;
    const uint64_t total = (uint64_t)rows * n16;
    const uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
    const uint4* s0 = reinterpret_cast<const uint4*>(g0);
    const uint4* s1 = reinterpret_cast<const uint4*>(g1);
    uint4* dst = reinterpret_cast<uint4*>(out);
    for (uint64_t idx = tid; idx < total; idx += step) {
        const uint64_t r = idx / n16;
        const uint64_t j = idx % n16;
        const uint64_t base = r * (2 * n16);
        dst[base + j] = s0[idx];
        dst[base + n16 + j] = s1[idx];
    }
    tf_ds_coll_release(s, q, nslot);
}
