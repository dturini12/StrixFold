// Shared HIP shim & gfx1201 WMMA/ldmatrix helpers for dsv41_card kernels (wave32, ROCm 7.x / HIP).
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <stdint.h>

#ifndef __grid_constant__
#define __grid_constant__
#endif

// HIP's __float2bfloat16 rounds to nearest even (matches zig/kernels/hip/dsv41/aux.hip).
#ifndef __float2bfloat16_rn
#define __float2bfloat16_rn(x) __float2bfloat16(x)
#endif

// ROCm 7.x amd_warp_sync_functions.h static_asserts sizeof(MaskT) == 8 even on wave32 (gfx1201).
constexpr uint64_t TF_DS_CARD_WARP_MASK = 0xffffffffull;

// Constant-rate GPU wall clock in nanoseconds (RDNA4 gfx1201 wall clock is 100 MHz => 10 ns/tick;
// verify against hipDeviceAttributeWallClockRate on target GPU if needed).
#ifndef TF_DS_CARD_WALL_TICK_NS
#define TF_DS_CARD_WALL_TICK_NS 10ull
#endif
static __device__ __forceinline__ uint64_t tf_ds_card_clock_ns() {
    return (uint64_t)wall_clock64() * TF_DS_CARD_WALL_TICK_NS;
}

// Global address-space (AS=1) casts: prevents flat_load/flat_store from entangling with s_wait_dscnt (LDS counter).
template <class T>
static __device__ __forceinline__ const __attribute__((address_space(1))) T* tf_ds_card_gl(const T* p) {
    return (const __attribute__((address_space(1))) T*)p;
}
template <class T>
static __device__ __forceinline__ __attribute__((address_space(1))) T* tf_ds_card_glw(T* p) {
    return (__attribute__((address_space(1))) T*)p;
}

// System-scope relaxed load / release store for host-mapped PCIe/TB3 slab flags (matches helper_hot.hip).
static __device__ __forceinline__ uint32_t tf_ds_card_ld_sys_u32(uint64_t addr) {
    return __hip_atomic_load(reinterpret_cast<uint32_t*>(addr), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
static __device__ __forceinline__ void tf_ds_card_st_sys_u32(uint64_t addr, uint32_t val) {
    __hip_atomic_store(reinterpret_cast<uint32_t*>(addr), val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// Agent-coherent (L2) loads past CU L1 for inter-block reductions (matches exl3.hip ld_cg4).
static __device__ __forceinline__ float4 tf_ds_card_ld_cg_f4(const float4* p) {
    const uint64_t* p64 = reinterpret_cast<const uint64_t*>(p);
    const uint64_t a = __hip_atomic_load(p64, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    const uint64_t b = __hip_atomic_load(p64 + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return make_float4(__uint_as_float((uint32_t)a), __uint_as_float((uint32_t)(a >> 32)),
                       __uint_as_float((uint32_t)b), __uint_as_float((uint32_t)(b >> 32)));
}
static __device__ __forceinline__ uint64_t tf_ds_card_ld_cg_u64(const uint64_t* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
template <class T>
static __device__ __forceinline__ T tf_ds_card_ldcg(const T* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// Hardware reciprocal (matches zig/kernels/hip/dsv41/aux.hip tf_ds_rcp).
static __device__ __forceinline__ float tf_ds_card_rcp_approx(float x) {
    float r;
    asm("v_rcp_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
}

// Scalar fp16 conversions.
static __device__ __forceinline__ float tf_ds_card_f16_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}
static __device__ __forceinline__ uint16_t tf_ds_card_f32_to_f16_rn(float f) {
    return __half_as_ushort(__float2half_rn(f));
}

// Exact PTX prmt.b32 generic mode using native AMDGPU v_perm_b32 (__builtin_amdgcn_perm) — zero scratch memory.
// Nibble k selects byte (n & 7) of (hi:lo); if bit 3 (n & 8) is set, sign-extends bit 7 of that selected byte (0xFF/0x00).
static __device__ __forceinline__ uint32_t tf_ds_card_prmt(uint32_t lo, uint32_t hi, uint32_t sel) {
    const uint32_t s = sel & 0x7777u;
    const uint32_t bsel = (s & 0x000Fu) | ((s & 0x00F0u) << 4) | ((s & 0x0F00u) << 8) | ((s & 0xF000u) << 12);
    const uint32_t raw = __builtin_amdgcn_perm(hi, lo, bsel);
    if (__builtin_constant_p(sel) && (sel & 0x8888u) == 0u) return raw;
    const uint32_t e = sel & 0x8888u;
    const uint32_t ones = ((e >> 3) & 0x00000001u) | ((e << 1) & 0x00000100u)
                        | ((e << 5) & 0x00010000u) | ((e << 9) & 0x01000000u);
    const uint32_t ext_mask = ones * 0xFFu;
    const uint32_t sign_bytes = ((raw & 0x80808080u) >> 7) * 0xFFu;
    return (raw & ~ext_mask) | (sign_bytes & ext_mask);
}

static __device__ __forceinline__ int32_t tf_ds_card_dp4a(int32_t a, int32_t b, int32_t c) {
    return __builtin_amdgcn_sdot4(a, b, c, false);
}

// Exact MUL1 decode2 (matches exl3.hip decode_pair): unsigned byte sum of (s * 0x83DCD12D) + 0x6400 -> fp16 FMA.
static __device__ __forceinline__ uint32_t tf_ds_card_decode2_mul1(uint32_t s0, uint32_t s1, uint32_t mul_const) {
    using h2 = _Float16 __attribute__((ext_vector_type(2)));
    const uint32_t a = __builtin_amdgcn_sad_u8(s0 * 0x83DCD12Du, 0u, 0x64006400u);
    const uint32_t t = __builtin_amdgcn_sad_hi_u8(s1 * 0x83DCD12Du, 0u, a);
    const h2 r = __builtin_elementwise_fma(
        __builtin_bit_cast(h2, t), // bitcast-ok: exact fp16x2 bit pattern
        __builtin_bit_cast(h2, mul_const), // bitcast-ok: exact fp16x2 bit pattern
        __builtin_bit_cast(h2, 0xc931c931u)); // bitcast-ok: exact fp16x2 bit pattern
    return __builtin_bit_cast(uint32_t, r); // bitcast-ok: exact fp16x2 bit pattern
}

// Wave-local LDS fence (matches exl3.hip lds_fence on gfx1201).
static __device__ __forceinline__ void tf_ds_card_lds_fence() {
    __builtin_amdgcn_wave_barrier();
#if defined(__gfx1200__) || defined(__gfx1201__)
    asm volatile("s_wait_dscnt 0" ::: "memory");
#else
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
}

// Exact wave32 replacement for PTX ldmatrix.sync.aligned.m8n8.x4.shared.b16.
// Lane 8*m + r passes the 16-byte aligned LDS row r of 8x8 matrix m.
// Output in lane 4*g + q: d[m] = uint32 pair (row g, cols 2q..2q+1) of matrix m.
static __device__ __forceinline__ void tf_ds_card_ldm(uint32_t (&d)[4], const void* p) {
    const uint4 v = *reinterpret_cast<const uint4*>(p);
    const int lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int src = 8 * m + g;
        const uint32_t v0 = __shfl(v.x, src, 32);
        const uint32_t v1 = __shfl(v.y, src, 32);
        const uint32_t v2 = __shfl(v.z, src, 32);
        const uint32_t v3 = __shfl(v.w, src, 32);
        d[m] = (q == 0) ? v0 : (q == 1) ? v1 : (q == 2) ? v2 : v3;
    }
}

// Exact wave32 replacement for PTX ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16.
// Output in lane 4*g + q: d[m] = packed 16-bit pair (row 2q, col g) | ((row 2q+1, col g) << 16) of matrix m.
static __device__ __forceinline__ void tf_ds_card_ldm_t(uint32_t (&d)[4], const void* p) {
    const uint4 v = *reinterpret_cast<const uint4*>(p);
    const int lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
    const int gw = g >> 1, gh = (g & 1) * 16;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int src_lo = 8 * m + 2 * q;
        const int src_hi = src_lo + 1;
        const uint32_t lo0 = __shfl(v.x, src_lo, 32), lo1 = __shfl(v.y, src_lo, 32);
        const uint32_t lo2 = __shfl(v.z, src_lo, 32), lo3 = __shfl(v.w, src_lo, 32);
        const uint32_t hi0 = __shfl(v.x, src_hi, 32), hi1 = __shfl(v.y, src_hi, 32);
        const uint32_t hi2 = __shfl(v.z, src_hi, 32), hi3 = __shfl(v.w, src_hi, 32);
        const uint32_t wlo = (gw == 0) ? lo0 : (gw == 1) ? lo1 : (gw == 2) ? lo2 : lo3;
        const uint32_t whi = (gw == 0) ? hi0 : (gw == 1) ? hi1 : (gw == 2) ? hi2 : hi3;
        d[m] = ((wlo >> gh) & 0xFFFFu) | (((whi >> gh) & 0xFFFFu) << 16);
    }
}

// ---- gfx1201 wave32 WMMA adapters preserving PTX mma.m16n8k16 / m16n8k32 fragment layouts ----
// On gfx1201 (RDNA4, wmma_layout.h):
//   A8/B8: lane l (half = l >> 4, rc = l & 15) holds row/col rc, K slice {0..3,8..11} (half=0) or {4..7,12..15} (half=1).
//   D8:    lane l holds col (l & 15), rows 8 * (l >> 4) + reg (reg = 0..7).
// PTX m16n8k16 (lane = 4*g + q):
//   a[0..3] = (g, 2q), (g+8, 2q), (g, 2q+8), (g+8, 2q+8)
//   b0[0..1] = (col g, 2q), (col g, 2q+8);  b1[0..1] = (col g+8, 2q), (col g+8, 2q+8)
//   c[0..3] = (g, 2q), (g, 2q+1), (g+8, 2q), (g+8, 2q+1).

static __device__ __forceinline__ void tf_ds_card_ptx_a_to_gfx12(const uint32_t (&a)[4], uint32_t (&u)[4]) {
    const int lane = threadIdx.x & 31;
    const int src0 = 4 * (lane & 7) + 2 * (lane >> 4);
    const int src1 = src0 + 1;
    const int hi = (lane >> 3) & 1;
    const uint32_t a00 = __shfl(a[0], src0, 32), a10 = __shfl(a[1], src0, 32);
    const uint32_t a01 = __shfl(a[0], src1, 32), a11 = __shfl(a[1], src1, 32);
    const uint32_t a20 = __shfl(a[2], src0, 32), a30 = __shfl(a[3], src0, 32);
    const uint32_t a21 = __shfl(a[2], src1, 32), a31 = __shfl(a[3], src1, 32);
    u[0] = hi ? a10 : a00;
    u[1] = hi ? a11 : a01;
    u[2] = hi ? a30 : a20;
    u[3] = hi ? a31 : a21;
}

static __device__ __forceinline__ void tf_ds_card_ptx_bpair_to_gfx12(const uint32_t* b0, const uint32_t* b1, uint32_t (&v)[4]) {
    const int lane = threadIdx.x & 31;
    const int src0 = 4 * (lane & 7) + 2 * (lane >> 4);
    const int src1 = src0 + 1;
    const int hi = (lane >> 3) & 1;
    const uint32_t x00 = __shfl(b0[0], src0, 32), x01 = __shfl(b0[0], src1, 32);
    const uint32_t x10 = __shfl(b0[1], src0, 32), x11 = __shfl(b0[1], src1, 32);
    if (b1) {
        const uint32_t y00 = __shfl(b1[0], src0, 32), y01 = __shfl(b1[0], src1, 32);
        const uint32_t y10 = __shfl(b1[1], src0, 32), y11 = __shfl(b1[1], src1, 32);
        v[0] = hi ? y00 : x00;
        v[1] = hi ? y01 : x01;
        v[2] = hi ? y10 : x10;
        v[3] = hi ? y11 : x11;
    } else {
        v[0] = hi ? 0u : x00;
        v[1] = hi ? 0u : x01;
        v[2] = hi ? 0u : x10;
        v[3] = hi ? 0u : x11;
    }
}

using tf_card_f32x8 = float __attribute__((ext_vector_type(8)));
using tf_card_i32x8 = int __attribute__((ext_vector_type(8)));
using tf_card_i32x2 = int __attribute__((ext_vector_type(2)));
using tf_card_u32x4 = uint32_t __attribute__((ext_vector_type(4)));
using tf_card_f16x8 = _Float16 __attribute__((ext_vector_type(8)));
using tf_card_s16x8 = short __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ void tf_ds_card_gfx12_add_ptx_c(float (&c)[4], const tf_card_f32x8& d, int col_base) {
    const int lane = threadIdx.x & 31, g = lane >> 2, q2 = 2 * (lane & 3) + col_base;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float v0 = __shfl(d[r], q2, 32);
        const float v1 = __shfl(d[r], q2 + 1, 32);
        const float v2 = __shfl(d[r], 16 + q2, 32);
        const float v3 = __shfl(d[r], 16 + q2 + 1, 32);
        if (g == r) { c[0] += v0; c[1] += v1; c[2] += v2; c[3] += v3; }
    }
}

// One gfx1201 f16 WMMA computes both adjacent 8-col halves (c0 = cols 0..7, c1 = cols 8..15).
static __device__ __forceinline__ void tf_ds_card_wmma_f16_pair(
    float (&c0)[4], float (&c1)[4], const uint32_t (&a)[4], const uint32_t* b) {
    uint32_t au[4], bv[4];
    tf_ds_card_ptx_a_to_gfx12(a, au);
    tf_ds_card_ptx_bpair_to_gfx12(b, b + 2, bv);
    const tf_card_f16x8 fa = __builtin_bit_cast(tf_card_f16x8, tf_card_u32x4{au[0], au[1], au[2], au[3]}); // bitcast-ok: gfx1201 wmma operand pack
    const tf_card_f16x8 fb = __builtin_bit_cast(tf_card_f16x8, tf_card_u32x4{bv[0], bv[1], bv[2], bv[3]}); // bitcast-ok: gfx1201 wmma operand pack
    const tf_card_f32x8 z = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const tf_card_f32x8 d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa, fb, z);
    tf_ds_card_gfx12_add_ptx_c(c0, d, 0);
    tf_ds_card_gfx12_add_ptx_c(c1, d, 8);
}

// One gfx1201 bf16 WMMA computes both adjacent 8-col halves (c0 = cols 0..7, c1 = cols 8..15).
static __device__ __forceinline__ void tf_ds_card_wmma_bf16_pair(
    float (&c0)[4], float (&c1)[4], const uint32_t (&a)[4], const uint32_t* b) {
    uint32_t au[4], bv[4];
    tf_ds_card_ptx_a_to_gfx12(a, au);
    tf_ds_card_ptx_bpair_to_gfx12(b, b + 2, bv);
    const tf_card_s16x8 ba = __builtin_bit_cast(tf_card_s16x8, tf_card_u32x4{au[0], au[1], au[2], au[3]}); // bitcast-ok: gfx1201 wmma operand pack
    const tf_card_s16x8 bb = __builtin_bit_cast(tf_card_s16x8, tf_card_u32x4{bv[0], bv[1], bv[2], bv[3]}); // bitcast-ok: gfx1201 wmma operand pack
    const tf_card_f32x8 z = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const tf_card_f32x8 d = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ba, bb, z);
    tf_ds_card_gfx12_add_ptx_c(c0, d, 0);
    tf_ds_card_gfx12_add_ptx_c(c1, d, 8);
}

// Single 8-col bf16 MMA (for callers stepping 8 cols at a time).
static __device__ __forceinline__ void tf_ds_card_wmma_bf16(
    float (&c)[4], const uint32_t (&a)[4], const uint32_t* b) {
    uint32_t au[4], bv[4];
    tf_ds_card_ptx_a_to_gfx12(a, au);
    tf_ds_card_ptx_bpair_to_gfx12(b, nullptr, bv);
    const tf_card_s16x8 ba = __builtin_bit_cast(tf_card_s16x8, tf_card_u32x4{au[0], au[1], au[2], au[3]}); // bitcast-ok: gfx1201 wmma operand pack
    const tf_card_s16x8 bb = __builtin_bit_cast(tf_card_s16x8, tf_card_u32x4{bv[0], bv[1], bv[2], bv[3]}); // bitcast-ok: gfx1201 wmma operand pack
    const tf_card_f32x8 z = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const tf_card_f32x8 d = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ba, bb, z);
    tf_ds_card_gfx12_add_ptx_c(c, d, 0);
}

// Bit-exact signed int8 m16n8k32 -> int32 via two gfx1201 v_wmma_i32_16x16x16_iu8_w32_gfx12 ops (k=0..15, k=16..31).
// Integer dot products are strictly commutative/associative, so feeding identical K slices to A and B is exact.
static __device__ __forceinline__ void tf_ds_card_wmma_i8_m16n8k32(
    int (&d)[4], const uint32_t* a, const uint32_t* b) {
    const int lane = threadIdx.x & 31;
    const int src0 = 4 * (lane & 7) + 2 * (lane >> 4);
    const int src1 = src0 + 1;
    const int hi = (lane >> 3) & 1;

    // Pass 0: k = 0..15 (a[0], a[1], b[0])
    const uint32_t a00 = __shfl(a[0], src0, 32), a10 = __shfl(a[1], src0, 32);
    const uint32_t a01 = __shfl(a[0], src1, 32), a11 = __shfl(a[1], src1, 32);
    const uint32_t b00 = __shfl(b[0], src0, 32), b01 = __shfl(b[0], src1, 32);
    const tf_card_i32x2 fa0 = {(int)(hi ? a10 : a00), (int)(hi ? a11 : a01)};
    const tf_card_i32x2 fb0 = {hi ? 0 : (int)b00, hi ? 0 : (int)b01};
    const tf_card_i32x8 z = {0, 0, 0, 0, 0, 0, 0, 0};
    tf_card_i32x8 acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa0, true, fb0, z, false);

    // Pass 1: k = 16..31 (a[2], a[3], b[1])
    const uint32_t a20 = __shfl(a[2], src0, 32), a30 = __shfl(a[3], src0, 32);
    const uint32_t a21 = __shfl(a[2], src1, 32), a31 = __shfl(a[3], src1, 32);
    const uint32_t b10 = __shfl(b[1], src0, 32), b11 = __shfl(b[1], src1, 32);
    const tf_card_i32x2 fa1 = {(int)(hi ? a30 : a20), (int)(hi ? a31 : a21)};
    const tf_card_i32x2 fb1 = {hi ? 0 : (int)b10, hi ? 0 : (int)b11};
    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa1, true, fb1, acc, false);

    const int g = lane >> 2, q2 = 2 * (lane & 3);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int v0 = __shfl(acc[r], q2, 32);
        const int v1 = __shfl(acc[r], q2 + 1, 32);
        const int v2 = __shfl(acc[r], 16 + q2, 32);
        const int v3 = __shfl(acc[r], 16 + q2 + 1, 32);
        if (g == r) { d[0] += v0; d[1] += v1; d[2] += v2; d[3] += v3; }
    }
}
