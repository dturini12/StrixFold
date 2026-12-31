// The card's side of the slab: link.h has the contract, families/dsv41/card/slab.zig the rules of order, reuse and faults.
#include "card_hip_prelude.cuh"
#include "link.h"

#define KERNEL extern "C" __global__ __launch_bounds__(TF_DS_CARD_LINK_BLOCK) void

template <class T> static __device__ __forceinline__ T* gp(uint64_t a) { return reinterpret_cast<T*>(a); }
static __device__ __forceinline__ uint32_t peek(uint64_t a) { return tf_ds_card_ld_sys_u32(a); }
static __device__ __forceinline__ uint64_t clock_ns() { return tf_ds_card_clock_ns(); }
static __device__ __forceinline__ uint32_t round_epoch(uint64_t slab, uint32_t arg_epoch) {
    return arg_epoch ? arg_epoch : peek(slab + TF_DS_CARD_DESC_OFF);
}
static __device__ __forceinline__ bool any_fault(uint64_t slab) {
    uint32_t w = 0;
    for (int i = 0; i < 4; ++i) w |= peek(slab + TF_DS_CARD_FAULT_OFF + 64 * i);
    return w != 0;
}

// `failed` and the card's line, by the first poll that ends without its flag; a fault the host put on that line stays
static __device__ void give_up(const tf_ds_card_poll_args& a, uint32_t epoch, uint32_t state, uint32_t why) {
    if (atomicCAS(&gp<tf_ds_card_link_state>(a.state)->failed, 0u, state) != 0) return;
    const uint64_t line = a.slab + TF_DS_CARD_FAULT_OFF + 64 * (TF_DS_CARD_BY_CARD - 1);
    if (peek(line + offsetof(tf_ds_card_slab_fault, why))) return;
    *gp<volatile uint32_t>(line + offsetof(tf_ds_card_slab_fault, epoch)) = epoch;
    __threadfence_system();
    *gp<volatile uint32_t>(line + offsetof(tf_ds_card_slab_fault, why)) = (a.fault & ~255u) | why;
    __threadfence_system();
}

// thread 0's: whether the flag came up in time
static __device__ bool wait_flag(const tf_ds_card_poll_args& a) {
    if (*(volatile uint32_t*)&gp<tf_ds_card_link_state>(a.state)->failed) return false;
    const uint32_t epoch = round_epoch(a.slab, a.epoch);
    const uint64_t t0 = clock_ns();
    for (uint32_t turn = 1;; ++turn) {
        if (tf_ds_card_reached(peek(a.slab + a.flag), epoch)) {
            __threadfence_system();
            return true;
        }
        if (turn % TF_DS_CARD_POLL_TURNS == 0 && any_fault(a.slab)) {
            give_up(a, epoch, 2, TF_DS_CARD_WHY_STOPPED);
            return false;
        }
        if (clock_ns() - t0 > a.wait_ns) break;
        __builtin_amdgcn_s_sleep(8);
    }
    give_up(a, epoch, 1, TF_DS_CARD_WHY_TIMEOUT);
    return false;
}

KERNEL tf_ds_card_poll(const tf_ds_card_poll_args a) {
    __shared__ uint32_t up;
    if (threadIdx.x == 0) up = wait_flag(a);
    __syncthreads();
    if (!up) return;
    const uint4* src = gp<const uint4>(a.slab + a.src);
    uint4* dst = gp<uint4>(a.dst);
    for (uint32_t i = threadIdx.x; i < a.bytes / 16; i += TF_DS_CARD_LINK_BLOCK) dst[i] = src[i];
}

template <class T> static __device__ __forceinline__ void copy_part(uint64_t dst, uint64_t src, uint32_t bytes) {
    for (uint32_t i = blockIdx.x * TF_DS_CARD_LINK_BLOCK + threadIdx.x; i < bytes / sizeof(T); i += gridDim.x * TF_DS_CARD_LINK_BLOCK)
        *tf_ds_card_glw(gp<T>(dst) + i) = *tf_ds_card_gl(gp<const T>(src) + i);
}

KERNEL tf_ds_card_publish(const tf_ds_card_publish_args a) {
    __shared__ uint32_t go;
    tf_ds_card_link_state* st = gp<tf_ds_card_link_state>(a.state);
    if (threadIdx.x == 0) go = *(volatile uint32_t*)&st->failed == 0;
    __syncthreads();
    if (!go) return;
    for (int p = 0; p < 3; ++p) {
        const tf_ds_card_part& q = a.part[p];
        if ((q.src | q.dst | q.bytes) % 16 == 0) copy_part<uint4>(a.slab + q.dst, q.src, q.bytes);
        else copy_part<uint32_t>(a.slab + q.dst, q.src, q.bytes);
    }
    __threadfence_system(); // every thread its own stores
    __syncthreads();
    if (threadIdx.x) return;
    if (gridDim.x > 1) { // the last block done raises the flag
        if (atomicAdd(&st->done[a.group], 1u) + 1 != gridDim.x) return;
        st->done[a.group] = 0;
        __threadfence_system();
    }
    const uint32_t epoch = round_epoch(a.slab, a.epoch);
    tf_ds_card_st_sys_u32(a.slab + a.flag, epoch);
}

KERNEL tf_ds_card_spans(const tf_ds_card_spans_args a) {
    uint64_t at = blockIdx.x, i = 0; // block `at` of span i
    for (;; ++i) {
        if (i == a.n) return;
        const uint64_t blocks = (a.s[i].bytes + TF_DS_CARD_SPANS_CHUNK - 1) / TF_DS_CARD_SPANS_CHUNK;
        if (at < blocks) break;
        at -= blocks;
    }
    const tf_ds_card_span s = a.s[i];
    const uint64_t from = at * TF_DS_CARD_SPANS_CHUNK, left = s.bytes - from, n = left < TF_DS_CARD_SPANS_CHUNK ? left : TF_DS_CARD_SPANS_CHUNK;
    if ((s.dst | s.src | n) % 16 == 0) {
        for (uint64_t j = threadIdx.x; j < n / 16; j += TF_DS_CARD_LINK_BLOCK) gp<uint4>(s.dst + from)[j] = gp<const uint4>(s.src + from)[j];
    } else {
        for (uint64_t j = threadIdx.x; j < n / 4; j += TF_DS_CARD_LINK_BLOCK) gp<uint32_t>(s.dst + from)[j] = gp<const uint32_t>(s.src + from)[j];
    }
    __threadfence_system();
}

// Device-side inter-stream KV-ready fence for independent per-stream HIP graphs (zero PCIe atomics, epoch-tagged).
extern "C" __global__ __launch_bounds__(32) void tf_ds_card_mark_kv(uint64_t slab, uint64_t flag_ptr) {
    if (threadIdx.x != 0) return;
    __threadfence();
    const uint32_t epoch = peek(slab + TF_DS_CARD_DESC_OFF);
    __hip_atomic_store(gp<uint32_t>(flag_ptr), epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

extern "C" __global__ __launch_bounds__(32) void tf_ds_card_wait_kv(uint64_t slab, uint64_t state, uint64_t flag_ptr, uint64_t wait_ns) {
    if (threadIdx.x != 0) return;
    if (*(volatile uint32_t*)&gp<tf_ds_card_link_state>(state)->failed) return;
    const uint32_t epoch = peek(slab + TF_DS_CARD_DESC_OFF);
    const uint64_t t0 = clock_ns();
    for (uint32_t turn = 1;; ++turn) {
        if (tf_ds_card_reached(__hip_atomic_load(gp<uint32_t>(flag_ptr), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT), epoch)) {
            __threadfence();
            return;
        }
        if (turn % TF_DS_CARD_POLL_TURNS == 0 && any_fault(slab)) return;
        if (clock_ns() - t0 > wait_ns) return;
        __builtin_amdgcn_s_sleep(1);
    }
}
