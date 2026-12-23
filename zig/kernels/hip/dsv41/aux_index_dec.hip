/* w-tri: the decode indexer's WMMA kernels for gfx1151 (wave32), replacing the deployed Triton
 * `_index_score` / `_index_score_cand` on routed decode windows: a base (concurrent rounds' streams), fp4 keys,
 * 32 heads x 128 dims, 1..16 rows, candidate block size 8. Both symbols are in this one source and take
 * `tf_ds_aux_index_dec_args` (abi.h, 112 B) by value; registered in registry.json as `aux.index_dec` and
 * `aux.index_dec_cand` (numerics index_scores_triton_bits, Order A default).
 *
 * What it computes (dense symbol tf_ds_aux_index_dec_h32_d128):
 *   for each row r and local pool position t < n (base[r] + t is the pool row):
 *     score = sum_{h=0..31} relu(q[r,h] . k[base[r]+t]) * w[r,h]
 *   flags bit 0: the int64 top-k key (score bits in total order, ~t low, -0 as +0) instead of fp32 scores;
 *   bit 1 (with keys): each 64-key tile's largest signed int64 key into tmax [rows, nt];
 *   bit 2: candidate block mask `CAND[r*cs + t/8]` (u8) applied after visibility: 0 -> -inf;
 *   bit 3 (with keys and tmax): a tile wholly at or past vis[r] writes no OUT keys and INT64_MIN tmax;
 *   bit 5: base[r] is read (clear: base 0). bits 8..15: fma-side mask (bit 8+e = accumulator element e
 *   hi-fma, see the exactness paragraph below); bits 6,7 and 16..31 reserved zero. `nt = ceil(n/64)`.
 *   Candidate symbol tf_ds_aux_index_dec_cand_h32_d128 (flags bit 4 CBLK): for each row r and output slot
 *   j < nout = nblk*8, block id blk = CBLK[r*cbs + j/8] -> pool position t = blk*8 + j%8, local t in the key's
 *   low bits; output key = PAD (INT64_MIN) where blk < 0 or t >= n; slots j >= nout untouched.
 *   A row's bits depend only on its own inputs and its own tiles, never on which rows share its workgroup or the
 *   grid's tile split (row invariance, split invariance, determinism: no atomics, no cross-workgroup reduction).
 *
 * Work layout: grid (ceil(rows/8), splits, 1), block 256 (8 waves, RT=8 rows a workgroup, wave = row), splits =
 * max(1, min(nt, 240/groups)); grid y splits the nt tiles into consecutive ranges [tb, te). Each tile is 64 keys
 * (4 16-key subtiles). Device-side same-base grouping: all waves read sbase/svis once (threads 0..7 + one barrier);
 * distinct bases are processed serially by every wave in the group, keys staged once per base group into one of two
 * shared buffers kc[2][64][136] bf16 (2 x 17,408 B = 34,816 B; LDS budget 34,944 B with sbase/svis), then decoded
 * from that buffer into WMMA A fragments. Keys are loaded only where t < min(n, vmax_group) (64-bit base+t
 * addressing); masked keys stage code 0 / scale 127 (+0 bf16, as Triton other=0/127). Per-row SKIP_DEAD is
 * `t0 < vis[r]`; tiles with t0 >= vis[r] take the dead writes (scores -inf, keys key(-inf,t) or, DEAD_PAD, untouched
 * and tmax INT64_MIN), never the dots. Every wave reaches every barrier; an empty split range returns before the
 * first barrier. The candidate symbol allocates no shared memory and has no barrier: every wave gathers its own
 * row's slots, masked before any address is formed (invalid slots never dereferenced).
 *
 * Exactness class: default Order A (the isolated DecOrder<false> template body below) is the Triton-order arithmetic and is a
 * BIT-IDENTICAL target, unverified until the lead compiles it and compares raw bits on GPU against every deployed
 * Triton variant. Order B, compiled only when TF_INDEX_DEC_ORDER_B is defined (#ifdef below; comparison code
 * object only, never registered or loaded), is the prompt kernel's order (Q K^T, prompt head-sum) and is BOUND;
 * it ignores the fma-side mask bits 8..15 (the comparison dispatch passes them as zero).
 *   Order A arithmetic, operand for operand with the deployed `_index_score` / `_index_score_cand` variants:
 *   - FP4 decode: Triton `bf16_rne(e2m1(code) * bitcast_f32(scale << 23))` in fp32 with IEEE denormals, NaN ->
 *     0x7fff. Normal E8M0 scales (2 <= e <= 252) take aux_index.hip's exponent-add fast path fp4x4_e8; the rare
 *     scales {0,1,253,254,255} take `bf16_rn_triton` with `__fmul_rn`. `evidence/decode_proof.py` proves all
 *     16 codes x 256 scales bit-exact on CPU.
 *   - WMMA: A = key fragment (16 keys x 16 dims, lane l holds key row l&15), B = Q fragment (head 16*g+(l&15));
 *     two independent 8-step dependent chains over k slices 0..7 from zero (acc_lo heads 0..15, acc_hi heads
 *     16..31), no lo/hi fp32 add.
 *   - Epilogue per element i: v_max_f32(x,x,x) then v_max_f32(x,0,x); then the Triton-contracted pair chosen
 *     by fma-side mask bit i (flags bit 8+i; fma_mask = (flags >> 8) & 0xff):
 *       0 = lo-fma: v_mul_f32(relu_hi, w_hi) then v_fmac_f32(relu_lo, w_lo, p) [deployed daf8034e order];
 *       1 = hi-fma: v_mul_f32(relu_lo, w_lo) then v_fmac_f32(relu_hi, w_hi, p) [deployed f4c42230 even order].
 *     Both sides issue the deployed Triton src0/src1 operand roles via inline asm (no contraction, no
 *     commutated multiply); v_add_f32_dpp row_xmask 8,4,2,1 (row_mask:0xf bank_mask:0xf bound_ctrl:1),
 *     p + dpp(p). Output element i in lane l is key 2*i+(l>>4), head pair l&15; stores from lanes l&15 == 15
 *     (lanes 15 and 31). Triton's output conversion emits a ds_store_b128 from all 16 lanes of each warp/parity
 *     to the same LDS slot (v8/v28/v17 = 0xe0 & (tid<<1) = 64*warp + 32*hi). The Window-2 special test shows the
 *     stored value is Triton's DPP result at lane l16 with l16%4 == 3 (lanes 3,7,11,15 all give the same sign
 *     there); this kernel uses the highest of those lanes, lane 15/31 (gfx11 conflict priority keeps the highest
 *     lane). Non-NaN DPP results are bitwise identical in all lanes (commutative XOR-coset tree); only two or
 *     more NaN pair values of different signs depend on the storing lane, so finite arithmetic is unchanged.
 *     WMMA D layout (gfx1151 wave32 16x16x16): a 16x16 fp32 accumulator tile is distributed over 32 lanes
 *     x 8 elements e=0..7. In this kernel's fragment assignment (A = 16-key tile, B = 16-head Q tile), lane l
 *     element e holds the dot at key coordinate 2*e + (l>>4) and head coordinate l&15 (acc_lo heads 0..15,
 *     acc_hi heads 16..31): lane halves l<16 / l>=16 are the even/odd key of each {2e,2e+1} pair (see
 *     key_offset()/store_lane()). Thus element e covers key positions (t mod 16) in {2e, 2e+1}; mask bit e
 *     selects the Triton side for exactly those positions, matching the window-1 difference pattern.
 *   - Masking order: visibility select -> candidate mask -> key encode -> tmax over where(t<n,key,INT64_MIN).
 *
 * ISA this source must compile to (checked by tools/dsv41-hip/tri/isa_check_dec.py): per 16-key subtile static
 * body 16 `v_wmma_f32_16x16x16_bf16` (2 chains x 8, C == D after the first, shared A = key, differing B = Q),
 * 16 self-max + 16 zero-max `v_max_f32`, 16 `v_mul_f32` + 16 `v_fmac_f32` statically (2 uniform mask arms x 8
 * elements, each arm = Triton lo-fma or hi-fma operand roles), 32 `v_add_f32_dpp` (xmask 8,4,2,1 in that order
 * per element), no `v_fma_f32` contraction of the mul, no plain fp32 add in the epilogue, no scratch/spill
 * (`scratch_`, `buffer_store ... offen`), and compute_pgm_rsrc1 FLOAT_MODE/IEEE/DX10_CLAMP bits with rsrc2/rsrc3
 * equal to the deployed Triton `_index_score` code object (kit flags -ffp-contract=off -fno-fast-math
 * -fdenormal-fp-math=ieee).
 */
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "abi.h"

typedef __bf16 tf_bf16x16 __attribute__((ext_vector_type(16)));
typedef float tf_f32x8 __attribute__((ext_vector_type(8)));
typedef uint32_t tf_u32x4 __attribute__((ext_vector_type(4)));
#define TF_GLOBAL __attribute__((address_space(1)))

namespace {
constexpr int IH = 32, ID = 128, RT = 8, NT = 64, KPAD = ID + 8, CB = 8;

template <class T> __device__ inline TF_GLOBAL T* gp(uint64_t a) { return (TF_GLOBAL T*)a; }

__device__ inline void lds_sync() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); }

__device__ inline float e2m1(uint32_t c) {
    const uint32_t m = c & 7u;
    const uint32_t bits = m >= 2u ? ((((m >> 1) + 126u) << 23) | ((m & 1u) << 22)) : (m == 1u ? 0x3F000000u : 0u);
    return __uint_as_float(bits | ((c & 8u) << 28));
}

// Triton's f32 -> bf16 conversion from the deployed ISA: lsb=(u>>16)&1; r=(u+0x7fff+lsb)>>16; NaN -> 0x7fff.
__device__ inline uint16_t bf16_rn_triton(float x) {
    const uint32_t u = __float_as_uint(x);
    uint32_t r = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
    if (x != x) r = 0x7FFFu;
    return (uint16_t)r;
}

typedef unsigned short tf_u16x2 __attribute__((ext_vector_type(2)));

// Four E2M1 codes (low nibbles of c's bytes, element k in byte k) times 2^(e-127) for 2 <= e <= 252, as two words
// of bf16 pairs (elements 0,1 and 2,3): verbatim aux_index.hip's exponent-add fast path (v_pk_add_u16 lane-wise).
__device__ inline void fp4x4_e8(uint32_t c, uint32_t o2, uint32_t& lo, uint32_t& hi) {
    const uint32_t m = c & 0x07070707u;
    const uint32_t hb = __builtin_amdgcn_perm(0x40404040u, 0x3F3F3F00u, m) | ((c & 0x08080808u) << 4);
    const uint32_t lb = __builtin_amdgcn_perm(0xC0804000u, 0xC0800000u, m);
    const uint32_t nz = __builtin_amdgcn_perm(0xFFFFFFFFu, 0xFFFFFF00u, m);
    const uint32_t p0 = __builtin_amdgcn_perm(hb, lb, 0x05010400u), p1 = __builtin_amdgcn_perm(hb, lb, 0x07030602u);
    const uint32_t n0 = __builtin_amdgcn_perm(nz, nz, 0x01010000u) & o2;
    const uint32_t n1 = __builtin_amdgcn_perm(nz, nz, 0x03030202u) & o2;
    tf_u16x2 a, b, x, y;
    __builtin_memcpy(&a, &p0, 4);
    __builtin_memcpy(&b, &p1, 4);
    __builtin_memcpy(&x, &n0, 4);
    __builtin_memcpy(&y, &n1, 4);
    a += x;
    b += y;
    __builtin_memcpy(&lo, &a, 4);
    __builtin_memcpy(&hi, &b, 4);
}

// 16 bf16 (8 u32 words, element pairs) for 16 code bytes c[4] at E8M0 scale e, low or high nibbles.
__device__ inline void decode16(const uint32_t c[4], uint32_t e, bool high, uint32_t out[8]) {
    if (e >= 2u && e <= 252u) {
        const uint32_t o16 = ((e - 127u) << 7) & 0xFFFFu;
        const uint32_t o2 = o16 | (o16 << 16);
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t cw = high ? (c[w] >> 4) : c[w];
            fp4x4_e8(cw, o2, out[2 * w], out[2 * w + 1]);
        }
    } else {
        const float sc = __uint_as_float(e << 23);
        uint32_t res[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint32_t byte = (c[i >> 2] >> (8 * (i & 3))) & 0xFFu;
            const uint32_t nib = high ? (byte >> 4) : (byte & 15u);
            res[i] = (uint32_t)bf16_rn_triton(__fmul_rn(e2m1(nib), sc));
        }
#pragma unroll
        for (int w = 0; w < 8; ++w) out[w] = res[2 * w] | (res[2 * w + 1] << 16);
    }
}

template <class P> __device__ inline tf_bf16x16 frag(const P* p) {
    const tf_u32x4 lo = *reinterpret_cast<const tf_u32x4*>(p);
    const tf_u32x4 hi = *reinterpret_cast<const tf_u32x4*>(p + 8);
    uint32_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    tf_bf16x16 v;
    __builtin_memcpy(&v, w, 32);
    return v;
}

__device__ inline tf_bf16x16 frag_g(const TF_GLOBAL __bf16* p) {
    const tf_u32x4 lo = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(p);
    const tf_u32x4 hi = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(p + 8);
    uint32_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    tf_bf16x16 v;
    __builtin_memcpy(&v, w, 32);
    return v;
}

// topk_indices' int64 key of score s at local column t (verbatim aux_index.hip)
__device__ inline int64_t score_key(float s, int64_t t) {
    uint32_t bits = __float_as_uint(s);
    if (s == 0.f) bits = 0u;                                   // -0 as +0 (score + 0.0)
    const int32_t sb = (int32_t)bits;
    const uint32_t ord = (uint32_t)(sb < 0 ? (sb ^ 0x7FFFFFFF) : sb);
    return (int64_t)(((uint64_t)ord << 32) | (uint64_t)(0xFFFFFFFFu - (uint32_t)t));
}

// Triton's relu sequence for one accumulator element: max(x,x) (quiet/canonicalize NaN) then max(0,x). Inline asm:
// no compiler builtin guarantees both instructions and their operand order.
__device__ inline float vmax2(float x) {
    asm volatile("v_max_f32 %0, %0, %0" : "+v"(x));
    asm volatile("v_max_f32 %0, 0, %0" : "+v"(x));
    return x;
}

// The two Triton-contracted epilogue sides, operand for operand with the deployed ISA. Inline asm pins the
// src0/src1 roles (the compiler is free to commute __fmul_rn operands and to contract mul+fma); v_fmac_f32's
// implicit addend is its destination p. No v_fma_f32 contraction is possible here.
//   lo-fma: v_mul_f32 p, relu_hi, w_hi ; v_fmac_f32 p, relu_lo, w_lo   (deployed daf8034e)
//   hi-fma: v_mul_f32 p, relu_lo, w_lo ; v_fmac_f32 p, relu_hi, w_hi   (deployed f4c42230 even elements)
__device__ __attribute__((always_inline)) inline float fma_lo(float rlo, float wlo, float rhi, float whi) {
    float p;
    asm volatile("v_mul_f32 %0, %1, %2" : "=v"(p) : "v"(rhi), "v"(whi));
    asm volatile("v_fmac_f32 %0, %1, %2" : "+v"(p) : "v"(rlo), "v"(wlo));
    return p;
}
__device__ __attribute__((always_inline)) inline float fma_hi(float rlo, float wlo, float rhi, float whi) {
    float p;
    asm volatile("v_mul_f32 %0, %1, %2" : "=v"(p) : "v"(rlo), "v"(wlo));
    asm volatile("v_fmac_f32 %0, %1, %2" : "+v"(p) : "v"(rhi), "v"(whi));
    return p;
}

// p + dpp(p) row_xmask M, row_mask:0xf bank_mask:0xf bound_ctrl:1. Inline asm: __builtin_amdgcn_update_dpp plus
// __fadd_rn emits a separate lane move and add, not the single v_add_f32_dpp the deployed ISA emits.
__device__ inline float dpp_add8(float x) {
    asm volatile("v_add_f32_dpp %0, %0, %0 row_xmask:8 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(x));
    return x;
}
__device__ inline float dpp_add4(float x) {
    asm volatile("v_add_f32_dpp %0, %0, %0 row_xmask:4 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(x));
    return x;
}
__device__ inline float dpp_add2(float x) {
    asm volatile("v_add_f32_dpp %0, %0, %0 row_xmask:2 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(x));
    return x;
}
__device__ inline float dpp_add1(float x) {
    asm volatile("v_add_f32_dpp %0, %0, %0 row_xmask:1 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(x));
    return x;
}

// A staged key row in shared memory (dense symbol): 128 bf16 dims in identity order.
struct LdsKeySource {
    const __bf16* row;
    __device__ inline tf_bf16x16 get(int ks) const { return frag(row + ks * 16); }
};

// A gathered key in registers (candidate symbol): 64 code bytes in c[4] (16 bytes each) and 4 E8M0 scale bytes.
struct RegKeySource {
    tf_u32x4 c[4];
    uint8_t s[4];
    __device__ inline tf_bf16x16 get(int ks) const {
        const tf_u32x4 cp = c[ks & 3];
        const uint32_t w[4] = {cp.x, cp.y, cp.z, cp.w};
        uint32_t out[8];
        decode16(w, s[ks >> 1], ks >= 4, out);
        tf_bf16x16 v;
        __builtin_memcpy(&v, out, 32);
        return v;
    }
};

// ---------- the one order-specific template: Order A default, Order B only under TF_INDEX_DEC_ORDER_B ----------
template <bool ORDER_B> struct DecOrder;

#ifndef TF_INDEX_DEC_ORDER_B
template <> struct DecOrder<false> {
    static constexpr int NVAL = 8;
    struct Weights { float wlo, whi; };
    static __device__ inline void load_weights(Weights& hw, const TF_GLOBAL uint16_t* wr, int lane) {
        const int l16 = lane & 15;
        hw.wlo = __uint_as_float((uint32_t)wr[l16] << 16);       // w[row, head l16]
        hw.whi = __uint_as_float((uint32_t)wr[l16 + 16] << 16);  // w[row, head l16+16]
    }
    // Order A (Triton): A = key fragment, B = Q per head half; heads 0..15 = acc_lo, heads 16..31 = acc_hi.
    // Element e mapping (see header): WMMA D element e in lane l is key coordinate 2*e+(l>>4) of the
    // 16-key subtile, so element e covers key positions (t mod 16) in {2e, 2e+1}. fma_mask bit e (flags
    // bit 8+e, wave-uniform) selects the epilogue side per element.
    template <class KSrc>
    static __device__ inline void subtile(const KSrc& ksrc, const tf_bf16x16 qf[2][8], const Weights& hw,
                                          uint32_t fma_mask, float vals[8]) {
        tf_f32x8 acc_lo = tf_f32x8{0, 0, 0, 0, 0, 0, 0, 0}, acc_hi = acc_lo;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const tf_bf16x16 kf = ksrc.get(ks);
            acc_lo = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(kf, qf[0][ks], acc_lo);
            acc_hi = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(kf, qf[1][ks], acc_hi);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float lo = vmax2(acc_lo[i]);
            const float hi = vmax2(acc_hi[i]);
            float p;
            if (fma_mask & (1u << i)) {
                p = fma_hi(lo, hw.wlo, hi, hw.whi);   // hi-fma: mul(relu_lo,w_lo), fmac(relu_hi,w_hi,p)
            } else {
                p = fma_lo(lo, hw.wlo, hi, hw.whi);   // lo-fma: mul(relu_hi,w_hi), fmac(relu_lo,w_lo,p)
            }
            p = dpp_add8(p);
            p = dpp_add4(p);
            p = dpp_add2(p);
            p = dpp_add1(p);
            vals[i] = p;
        }
    }
    // element e in lane l = key 2*e + (l>>4), head pair l&15; lanes l&15 == 15 (15 and 31) store even/odd keys,
    // matching the lane Triton's all-lane colliding LDS output store effectively keeps (see header).
    static __device__ inline int64_t key_offset(int e, int lane) { return 2 * e + (lane >> 4); }
    static __device__ inline bool store_lane(int lane) { return (lane & 15) == 15; }
    static __device__ inline bool tmax_lane(int lane) { return lane == 15; }  // lane 15/31 pair after reduce_tmax
    static __device__ inline int64_t reduce_tmax(int64_t best, int lane) {
        const int64_t other = __shfl_xor(best, 16, 32);
        return other > best ? other : best;
    }
};
constexpr bool kOrderB = false;
#else
template <> struct DecOrder<true> {
    static constexpr int NVAL = 1;
    struct Weights { float wv[2][8]; };
    static __device__ inline void load_weights(Weights& hw, const TF_GLOBAL uint16_t* wr, int lane) {
        const int hi = lane >> 4;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
#pragma unroll
            for (int i = 0; i < 8; ++i) hw.wv[g][i] = __uint_as_float((uint32_t)wr[g * 16 + 2 * i + hi] << 16);
        }
    }
    // Order B (prompt order, aux_index.hip): A = Q fragment, B = key fragment; prompt's serial head sum + shfl_xor(16).
    // Comparison build only: ignores the fma-side mask (documented in the header).
    template <class KSrc>
    static __device__ inline void subtile(const KSrc& ksrc, const tf_bf16x16 qf[2][8], const Weights& hw,
                                          uint32_t /*fma_mask*/, float vals[8]) {
        tf_f32x8 acc0 = tf_f32x8{0, 0, 0, 0, 0, 0, 0, 0}, acc1 = acc0;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const tf_bf16x16 kf = ksrc.get(ks);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qf[0][ks], kf, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qf[1][ks], kf, acc1);
        }
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) s += fmaxf(acc0[i], 0.f) * hw.wv[0][i];
#pragma unroll
        for (int i = 0; i < 8; ++i) s += fmaxf(acc1[i], 0.f) * hw.wv[1][i];
        s += __shfl_xor(s, 16, 32);
        vals[0] = s;
    }
    // element 0 in lane l = key l&15; lanes hi == 0 (0..15) store the 16 keys of a subtile.
    static __device__ inline int64_t key_offset(int e, int lane) { return e == 0 ? (lane & 15) : 0; }
    static __device__ inline bool store_lane(int lane) { return (lane >> 4) == 0; }
    static __device__ inline bool tmax_lane(int lane) { return lane == 0; }
    static __device__ inline int64_t reduce_tmax(int64_t best, int lane) {
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            const int64_t other = __shfl_xor(best, o, 32);
            best = other > best ? other : best;
        }
        return best;
    }
};
constexpr bool kOrderB = true;
#endif
using DecOps = DecOrder<kOrderB>;
}  // namespace

extern "C" __global__ __launch_bounds__(256) void tf_ds_aux_index_dec_h32_d128(tf_ds_aux_index_dec_args a) {
    __shared__ __attribute__((aligned(32))) __bf16 kc[2][NT][KPAD];   // two key tiles, bf16, rows padded (2 x 17 KB)
    __shared__ int64_t sbase[RT], svis[RT];                            // the 8 rows' bases and visible counts

    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int r0 = blockIdx.x * RT, row = r0 + w;
    const bool live = row < a.rows;
    const bool keys = (a.flags & 1) != 0, tmax_on = (a.flags & 2) != 0;
    const bool has_cand = (a.flags & 4) != 0, dead_pad = (a.flags & 8) != 0;
    const bool has_base = (a.flags & 32) != 0;
    const uint32_t fma_mask = ((uint32_t)a.flags >> 8) & 0xFFu;   // wave-uniform fma-side mask bits 8..15
    const int n = a.n, nt = a.nt;
    const int cs = a.cs;

    // this workgroup's tile range [tb, te): an empty range returns before any barrier
    const int per = (int)(((int64_t)nt + (int)gridDim.y - 1) / (int)gridDim.y);
    const int64_t tb64 = (int64_t)blockIdx.y * per;
    if (tb64 >= (int64_t)nt) return;
    const int tb = (int)tb64;
    const int te = (tb64 + per < (int64_t)nt) ? (int)(tb64 + per) : nt;

    // rows' bases and visible counts into shared, read once per workgroup; barrier before any use
    if (tid < RT) {
        const int rr = r0 + tid;
        if (rr < a.rows) {
            svis[tid] = gp<const int64_t>(a.vis)[rr];
            sbase[tid] = has_base ? gp<const int64_t>(a.base)[rr] : 0;
        } else {
            sbase[tid] = 0;
            svis[tid] = 0;
        }
    }
    lds_sync();

    // this wave's Q fragments (row, head 16 g + l16, 8 k-steps), head weights and visible count
    tf_bf16x16 qf[2][8];
    DecOps::Weights hw;
    int64_t vis = 0;
    if (live) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const TF_GLOBAL __bf16* q = gp<const __bf16>(a.q) + (int64_t)row * IH * ID + (int64_t)(g * 16 + l16) * ID;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) qf[g][ks] = frag_g(q + ks * 16);
        }
        const TF_GLOBAL uint16_t* wr = gp<const uint16_t>(a.w) + (int64_t)row * IH;
        DecOps::load_weights(hw, wr, lane);
        vis = gp<const int64_t>(a.vis)[row];
    }

    const int sk = tid >> 2, sq = tid & 3;                    // the staged key and 16-code-byte quarter of this thread

    // per-thread staged 16 code bytes and two scale bytes (masked keys: code 0 / scales 127 -> +0 bf16)
    struct Stage { tf_u32x4 c; uint8_t el, eh; };
    auto load = [&](int kt, int64_t base, int64_t vmax, Stage& s) {
        const int64_t t = (int64_t)kt * NT + sk;
        if (!(t < (int64_t)n && t < vmax)) {
            s.c = tf_u32x4{0, 0, 0, 0};
            s.el = 127;
            s.eh = 127;
            return;
        }
        const int64_t pt = base + t;
        s.c = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(gp<const uint8_t>(a.k) + pt * (ID / 2) + sq * 16);
        const TF_GLOBAL uint8_t* sp = gp<const uint8_t>(a.ks) + pt * (ID / 32);
        s.el = sp[sq >> 1];
        s.eh = sp[2 + (sq >> 1)];
    };
    auto stage = [&](const Stage& s, int buf) {
        const uint32_t cw[4] = {s.c.x, s.c.y, s.c.z, s.c.w};
        uint32_t lo[8], hw_[8];
        decode16(cw, s.el, false, lo);                        // dims 16*sq .. +15 (low nibbles)
        decode16(cw, s.eh, true, hw_);                        // dims 64+16*sq .. +15 (high nibbles)
        tf_u32x4* dl = reinterpret_cast<tf_u32x4*>(&kc[buf][sk][16 * sq]);
        tf_u32x4* dh = reinterpret_cast<tf_u32x4*>(&kc[buf][sk][64 + 16 * sq]);
        dl[0] = tf_u32x4{lo[0], lo[1], lo[2], lo[3]};
        dl[1] = tf_u32x4{lo[4], lo[5], lo[6], lo[7]};
        dh[0] = tf_u32x4{hw_[0], hw_[1], hw_[2], hw_[3]};
        dh[1] = tf_u32x4{hw_[4], hw_[5], hw_[6], hw_[7]};
    };

    // dead tile for a member row (t0 >= vis[row], or kt >= the group's live tiles)
    auto dead_tile = [&](int kt, int64_t t0) {
        if (keys) {
            if (dead_pad) {
                if (tmax_on && lane == 0) gp<int64_t>(a.tmax)[(int64_t)row * nt + kt] = INT64_MIN;
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int64_t t = t0 + j * 16 + l16;
                    if (hi == 0 && t < (int64_t)n) gp<int64_t>(a.out)[(int64_t)row * n + t] = score_key(-__builtin_inff(), t);
                }
                if (tmax_on && lane == 0)
                    gp<int64_t>(a.tmax)[(int64_t)row * nt + kt] = score_key(-__builtin_inff(), t0);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int64_t t = t0 + j * 16 + l16;
                if (hi == 0 && t < (int64_t)n) gp<float>(a.out)[(int64_t)row * n + t] = -__builtin_inff();
            }
        }
    };

    // uniform group enumeration over the 8 rows: distinct bases are processed serially by every wave
#pragma unroll 1
    for (int g = 0; g < RT; ++g) {
        if (r0 + g >= a.rows) continue;
        bool leader = true;
        for (int j = 0; j < g; ++j)
            if (r0 + j < a.rows && sbase[j] == sbase[g]) leader = false;
        if (!leader) continue;
        const int64_t base = sbase[g];
        int64_t vmax = 0;
#pragma unroll
        for (int i = 0; i < RT; ++i) {
            if (r0 + i < a.rows && sbase[i] == base) {
                const int64_t v = svis[i];
                if (v > vmax) vmax = v;
            }
        }
        const bool belongs = live && (sbase[w] == base);
        const int64_t ltiles = vmax / NT + ((vmax % NT) != 0);
        const int le = ltiles >= (int64_t)te ? te : (int)ltiles;

        if (tb < le) {
            Stage nxt;
            load(tb, base, vmax, nxt);
            stage(nxt, 0);
            if (tb + 1 < le) load(tb + 1, base, vmax, nxt);
            lds_sync();                                       // all 256 threads, every group
            for (int kt = tb; kt < le; ++kt) {
                const int b = (kt - tb) & 1;
                const int64_t t0 = (int64_t)kt * NT;
                if (belongs) {
                    if (t0 < vis) {
                        int64_t best = INT64_MIN;
#pragma unroll 1
                        for (int j = 0; j < 4; ++j) {
                            LdsKeySource ksrc;
                            ksrc.row = &kc[b][j * 16 + l16][0];
                            float vals[8];
                            DecOps::subtile(ksrc, qf, hw, fma_mask, vals);
                            if (DecOps::store_lane(lane)) {
#pragma unroll
                                for (int e = 0; e < DecOps::NVAL; ++e) {
                                    const int64_t t = t0 + j * 16 + DecOps::key_offset(e, lane);
                                    float s = vals[e];
                                    if (t >= vis) s = -__builtin_inff();       // visibility select
                                    if (t < (int64_t)n) {
                                        if (has_cand && t < vis) {             // CAND after vis, load masked t<n
                                            const uint8_t keep =
                                                gp<const uint8_t>(a.cand)[(int64_t)row * cs + (t >> 3)];
                                            if (keep == 0) s = -__builtin_inff();
                                        }
                                        if (keys) {
                                            const int64_t key = score_key(s, t);
                                            gp<int64_t>(a.out)[(int64_t)row * n + t] = key;
                                            if (tmax_on && key > best) best = key;
                                        } else {
                                            gp<float>(a.out)[(int64_t)row * n + t] = s;
                                        }
                                    }
                                }
                            }
                        }
                        if (keys && tmax_on) {
                            best = DecOps::reduce_tmax(best, lane);
                            if (DecOps::tmax_lane(lane)) gp<int64_t>(a.tmax)[(int64_t)row * nt + kt] = best;
                        }
                    } else {
                        dead_tile(kt, t0);                    // per-row SKIP_DEAD inside a live group tile
                    }
                }
                // stage the next live tile into the other buffer, then start loading the one after it
                if (kt + 1 < le) {
                    stage(nxt, b ^ 1);
                    if (kt + 2 < le) load(kt + 2, base, vmax, nxt);
                }
                lds_sync();                                   // final barrier after the last live tile too
            }
        }
        // tiles wholly past every member's visible count: no staging/WMMA/barrier, per-row dead writes
        const int dstart = tb > le ? tb : le;
        for (int kt = dstart; kt < te; ++kt)
            if (belongs) dead_tile(kt, (int64_t)kt * NT);
    }
}

extern "C" __global__ __launch_bounds__(256) void tf_ds_aux_index_dec_cand_h32_d128(tf_ds_aux_index_dec_args a) {
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int r0 = blockIdx.x * RT, row = r0 + w;
    const bool live = row < a.rows;
    const int nt = a.nt;
    const int per = (int)(((int64_t)nt + (int)gridDim.y - 1) / (int)gridDim.y);
    const int64_t tb64 = (int64_t)blockIdx.y * per;
    if (tb64 >= (int64_t)nt) return;                          // empty split range: before any load
    if (!live) return;                                        // no barrier or shared state in this symbol
    const int tb = (int)tb64;
    const int te = (tb64 + per < (int64_t)nt) ? (int)(tb64 + per) : nt;

    const bool has_base = (a.flags & 32) != 0;
    const uint32_t fma_mask = ((uint32_t)a.flags >> 8) & 0xFFu;   // wave-uniform fma-side mask bits 8..15
    const int64_t base = has_base ? gp<const int64_t>(a.base)[row] : 0;
    const int64_t vis = gp<const int64_t>(a.vis)[row];
    const int n = a.n, cbs = a.cbs;
    const int64_t nout = a.nout, nblk = nout / CB;            // nblk = nout/8 (cb = 8 only)

    tf_bf16x16 qf[2][8];
    DecOps::Weights hw;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const TF_GLOBAL __bf16* q = gp<const __bf16>(a.q) + (int64_t)row * IH * ID + (int64_t)(g * 16 + l16) * ID;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) qf[g][ks] = frag_g(q + ks * 16);
    }
    const TF_GLOBAL uint16_t* wr = gp<const uint16_t>(a.w) + (int64_t)row * IH;
    DecOps::load_weights(hw, wr, lane);

    for (int kt = tb; kt < te; ++kt) {
#pragma unroll 1
        for (int j = 0; j < 4; ++j) {
            // lane l16 supplies WMMA row/column slot l16: block id blk = CBLK[r*cbs + bi], t = blk*8 + (l16 & 7)
            const int64_t slot = (int64_t)kt * NT + j * 16 + l16;
            const int64_t bi = (int64_t)kt * 8 + j * 2 + (l16 >> 3);
            const int32_t blk = (bi < nblk) ? gp<const int32_t>(a.cblk)[(int64_t)row * cbs + bi] : -1;
            const int64_t t_load = (int64_t)blk * CB + (l16 & 7);
            const bool ld = (slot < nout) && (blk >= 0) && (t_load < (int64_t)n) && (t_load < vis);
            RegKeySource ksrc;
            if (ld) {
                const int64_t pt = base + t_load;
                const TF_GLOBAL uint8_t* kp = gp<const uint8_t>(a.k) + pt * (ID / 2);
                ksrc.c[0] = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(kp);
                ksrc.c[1] = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(kp + 16);
                ksrc.c[2] = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(kp + 32);
                ksrc.c[3] = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(kp + 48);
                const TF_GLOBAL uint8_t* sp = gp<const uint8_t>(a.ks) + pt * (ID / 32);
                ksrc.s[0] = sp[0];
                ksrc.s[1] = sp[1];
                ksrc.s[2] = sp[2];
                ksrc.s[3] = sp[3];
            } else {
                ksrc.c[0] = ksrc.c[1] = ksrc.c[2] = ksrc.c[3] = tf_u32x4{0, 0, 0, 0};
                ksrc.s[0] = ksrc.s[1] = ksrc.s[2] = ksrc.s[3] = 127;
            }
            float vals[8];
            DecOps::subtile(ksrc, qf, hw, fma_mask, vals);
            if (DecOps::store_lane(lane)) {
#pragma unroll
                for (int e = 0; e < DecOps::NVAL; ++e) {
                    const int64_t m = DecOps::key_offset(e, lane);       // slot within the 16-key subtile
                    const int64_t sslot = (int64_t)kt * NT + j * 16 + m;
                    if (sslot >= nout) continue;                         // j >= nout: untouched
                    const int64_t bi_s = (int64_t)kt * 8 + j * 2 + (m >> 3);
                    const int32_t blk_s = (bi_s < nblk) ? gp<const int32_t>(a.cblk)[(int64_t)row * cbs + bi_s] : -1;
                    const int64_t t_s = (int64_t)blk_s * CB + (m & 7);
                    const bool ok = (blk_s >= 0) && (t_s < (int64_t)n);
                    int64_t outv = INT64_MIN;                            // PAD for invalid slots
                    if (ok) {
                        const float sc = (t_s < vis) ? vals[e] : -__builtin_inff();
                        outv = score_key(sc, t_s);                       // local t_s in the key's low bits
                    }
                    gp<int64_t>(a.out)[(int64_t)row * nout + sslot] = outv;
                }
            }
        }
    }
}
