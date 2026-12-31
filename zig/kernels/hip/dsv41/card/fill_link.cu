// The card's waits on the fill slab: fill_link.h has the contract.
#include "card_hip_prelude.cuh"
#include "fill_link.h"

template <class T> static __device__ __forceinline__ T* gp(uint64_t a) { return reinterpret_cast<T*>(a); }
static __device__ __forceinline__ uint32_t peek(uint64_t a) { return tf_ds_card_ld_sys_u32(a); }
static __device__ __forceinline__ uint64_t clock_ns() { return tf_ds_card_clock_ns(); }

extern "C" __global__ __launch_bounds__(1) void tf_ds_card_fill_wait(const tf_ds_card_fill_wait_args a) {
    tf_ds_card_fill_state* st = gp<tf_ds_card_fill_state>(a.state);
    if (*(volatile uint32_t*)&st->failed) return;
    const uint64_t t0 = clock_ns();
    uint32_t why = TF_DS_CARD_WHY_TIMEOUT;
    for (uint32_t turn = 1;; ++turn) {
        if (tf_ds_card_reached(peek(a.slab + a.flag), a.epoch)) {
            __threadfence_system();
            if (a.pass) {
                __hip_atomic_store(gp<uint32_t>(a.pass), a.epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                __threadfence_system();
            }
            return;
        }
        if (turn % TF_DS_CARD_FILL_WAIT_TURNS == 0) {
            uint32_t w = 0;
            for (int i = 0; i < 4; ++i) w |= peek(a.slab + TF_DS_CARD_FAULT_OFF + 64 * i);
            if (w) {
                why = TF_DS_CARD_WHY_STOPPED;
                break;
            }
        }
        if (clock_ns() - t0 > a.wait_ns) break;
        __builtin_amdgcn_s_sleep(127);
        __builtin_amdgcn_s_sleep(127);
    }
    *(volatile uint32_t*)&st->failed = why == TF_DS_CARD_WHY_TIMEOUT ? 1 : 2;
    const uint64_t line = a.slab + TF_DS_CARD_FAULT_OFF + 64 * (TF_DS_CARD_BY_CARD - 1);
    if (peek(line + offsetof(tf_ds_card_slab_fault, why)) == 0) {
        *gp<volatile uint32_t>(line + offsetof(tf_ds_card_slab_fault, epoch)) = a.epoch;
        __threadfence_system();
        *gp<volatile uint32_t>(line + offsetof(tf_ds_card_slab_fault, why)) = (a.fault & ~255u) | why;
    }
    __threadfence_system();
}
