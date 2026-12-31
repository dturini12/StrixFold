/* A prompt part's attention, its compressor's pairs and its window ring on the card (fill.h says what each kernel takes).
 * fill_attn: the arithmetic of zig/kernels/hip/dsv41/aux_attn.hip's one-split form, in its order: keys in blocks of 16 (the 128
 * window keys, then the picks), a running maximum and softmax, the sum so far scaled by exp(m_old - m) before the block's P V is
 * added, the sink last. Decode's two launches (attn.cu) take 32 keys a block and 90 KB of scratch a row; this one takes none. */
#include "attn.cuh"
#include "fill.h"

/* Tests only, builds broken on purpose: 7 the sum so far not rescaled at key block 9, 8 floor ignored, 9 the pair's first row taken
 * twice, 10 the ring's last row left out */
#ifndef TF_DS_CARD_FILL_BREAK
#define TF_DS_CARD_FILL_BREAK 0
#endif

using namespace tf_attn;

namespace {
constexpr int WIN = TF_DS_CARD_FILL_WINDOW, CH = 16, PB = 2 * CH;   // window keys; keys a block of the sum; keys a pass
constexpr int KW = 260;                                             // 512 bf16 pairs + 16 B bank skew
constexpr int KS = PB * KW * 4, SS = 3 * 32 * PB * 4, OP = 1040;    // bytes of a pass's keys, of its partial scores; an output row's pitch
constexpr uint64_t ALL = TF_DS_CARD_WARP_MASK;

// a thread's sixteenth of one key: a window row's bf16 values, or a pick's code bytes and two scales
struct Win { uint4 v[4]; bool ok; };
struct Pick { uint4 v; uint32_t s0, s1; bool ok; };
}  // namespace

extern "C" __global__ __launch_bounds__(TF_DS_CARD_FILL_BLOCK, 1) void tf_ds_card_fill_attn(const __grid_constant__ tf_ds_card_fill_attn_args a) {
    __shared__ __align__(16) unsigned char sm[KS + SS];     // keys (PB x KW u32), then partial scores; queries before, output after
    __shared__ __align__(16) uint32_t pc_p[2][32][10];      // P, bf16 [2 key blocks][32 heads][8 pairs + 2 pad]
    __shared__ float al_s[2][32];
    __shared__ int ok_s[PB];
    static_assert(KS + SS >= 32 * OP, "shared");
    uint32_t (*sm_k)[KW] = reinterpret_cast<uint32_t (*)[KW]>(sm);
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, r = blockIdx.x, h0 = blockIdx.y * 32;
    const int rc = lane & 15, half = lane >> 4;             // native gfx1201 wave32 WMMA coordinates
    const int sh = w & 1, sk = (w >> 1) & 1, sd = w >> 2;   // scores: heads 16 sh .., the pass's keys 16 sk .., values 256 sd ..
    const int key = tid & 15, col = tid >> 4;               // staging: keys key, key + 16 of a pass and a sixteenth of them
    const int h = tid >> 3, k2 = 2 * (tid & 7);             // softmax: a head and two keys of each block
    const int64_t pos = a.start + r, floor = TF_DS_CARD_FILL_BREAK == 8 ? 0 : max(a.floor, (int64_t)0);
    const int passes = (WIN + a.n_idx + PB - 1) / PB;
    const int64_t* ix = gp<const int64_t>(a.idx) + (int64_t)r * a.n_idx;
    const auto pick = [&](int b, int u) -> int64_t {   // key 16 u + key of pass b: a pick's pool row or -1
        const int t = b * PB - WIN + 16 * u + key;
        if (t >= 0 && t < a.n_idx) return *tf_ds_card_gl(&ix[t]);
        return (int64_t)-1;
    };
    // (no branch: an absent key reads a row that exists, and is masked out of the scores)
    const auto fetch_win = [&](int b, int u, Win& k) {
        const int64_t p = pos - (WIN - 1 - (b * PB + 16 * u + key));
        k.ok = p >= floor;
        const uint4 *own = gp<const uint4>(a.win) + max(p - a.start, (int64_t)0) * 64, *old = gp<const uint4>(a.ring) + (int64_t)((uint32_t)max(p, (int64_t)0) % (uint32_t)a.ring_size) * 64;
        const uint4* src = p >= a.start ? own : old;
#pragma unroll
        for (int i = 0; i < 4; ++i) k.v[i] = *tf_ds_card_gl(&src[16 * i + col]);
    };
    const auto fetch_pick = [&](int64_t id, Pick& k) {
        k.ok = id >= 0;
        const int64_t at = max(id, (int64_t)0);
        k.v = *tf_ds_card_gl(gp<const uint4>(a.codes) + at * 16 + col);
        const uint8_t* c = gp<const uint8_t>(a.scales) + at * 32 + col;
        k.s0 = *tf_ds_card_gl(&c[0]);
        k.s1 = *tf_ds_card_gl(&c[16]);
    };
    const auto put = [&](int u, int c, uint4 v) { reinterpret_cast<uint4*>(sm_k[16 * u + key])[c] = v; };
    const auto stage_win = [&](int u, const Win& k) {
        if (col == 0) ok_s[16 * u + key] = k.ok;
#pragma unroll
        for (int i = 0; i < 4; ++i) put(u, 16 * i + col, k.ok ? k.v[i] : make_uint4(0, 0, 0, 0));
    };
    const auto stage_pick = [&](int u, const Pick& k) {
        if (col == 0) ok_s[16 * u + key] = k.ok;
        const Fp4Table lo(k.ok ? k.s0 : 0x20u), hi(k.ok ? k.s1 : 0x20u);   // absent: any scale but 0, whose table is not finite
        const uint32_t cw[4] = {k.v.x, k.v.y, k.v.z, k.v.w};
        uint32_t x[8], y[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            lo.four(cw[i], x[2 * i], x[2 * i + 1]);
            hi.four(cw[i] >> 4, y[2 * i], y[2 * i + 1]);
        }
        put(u, 2 * col, make_uint4(x[0], x[1], x[2], x[3]));
        put(u, 2 * col + 1, make_uint4(x[4], x[5], x[6], x[7]));
        put(u, 2 * col + 32, make_uint4(y[0], y[1], y[2], y[3]));
        put(u, 2 * col + 33, make_uint4(y[4], y[5], y[6], y[7]));
    };

    // the queries through shared memory directly into native gfx1201 WMMA A fragments (0 shuffles)
    tf_card_s16x8 qf[16];
    {
        const uint4* qg = gp<const uint4>(a.q) + ((int64_t)r * a.heads + h0) * 64;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            reinterpret_cast<uint4*>(sm_k[tid & 31])[i * 8 + (tid >> 5)] = *tf_ds_card_gl(&qg[(tid & 31) * 64 + i * 8 + (tid >> 5)]);
    }
    __syncthreads();
    {
        const uint32_t* qrow = &sm_k[sh * 16 + rc][sd * 128 + 2 * half];
#pragma unroll
        for (int e = 0; e < 16; ++e) {
            const uint2 lo = *reinterpret_cast<const uint2*>(qrow + 8 * e);
            const uint2 hi = *reinterpret_cast<const uint2*>(qrow + 8 * e + 4);
            qf[e] = __builtin_bit_cast(tf_card_s16x8, tf_card_u32x4{lo.x, lo.y, hi.x, hi.y}); // bitcast-ok: gfx1201 wmma A pack
        }
    }
    __syncthreads();

    tf_card_f32x8 acc[4][2];   // [sixteen of this warp's 64 values][heads 0..15 / 16..31]
#pragma unroll
    for (int e = 0; e < 4; ++e)
#pragma unroll
        for (int i = 0; i < 2; ++i) acc[e][i] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m = -1e30f, l = 0.f;    // this thread's head's
    const auto pass = [&](int b) {
        // S: a chain over the even and one over the odd sixteens of each 128 values; stream k=0 then k=1 to cut VGPRs.
        float* spf = reinterpret_cast<float*>(sm + KS);
        float2* sp = reinterpret_cast<float2*>(sm + KS);   // [quarters 0 + 1, 2, 3][2 key blocks][32 heads][8 key pairs]
        tf_card_f32x8 t0;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            tf_card_f32x8 s0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            tf_card_f32x8 s1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const uint32_t* krow = &sm_k[sk * 16 + rc][sd * 128 + k * 64 + 2 * half];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint2 lo = *reinterpret_cast<const uint2*>(krow + 8 * e);
                const uint2 hi = *reinterpret_cast<const uint2*>(krow + 8 * e + 4);
                const tf_card_s16x8 kf = __builtin_bit_cast(tf_card_s16x8, tf_card_u32x4{lo.x, lo.y, hi.x, hi.y}); // bitcast-ok: gfx1201 wmma B pack
                const tf_card_f32x8 z = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                if (e & 1) s1 += __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(qf[k * 8 + e], kf, z);
                else s0 += __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(qf[k * 8 + e], kf, z);
            }
            const tf_card_f32x8 tk = s0 + s1;
            if (sd == 0) {
                if (k == 0) {
                    t0 = tk;
                } else {
#pragma unroll
                    for (int r_i = 0; r_i < 8; ++r_i)
                        spf[sk * 512 + (sh * 16 + 8 * half + r_i) * 16 + rc] = t0[r_i] + tk[r_i];
                }
            } else {
                const int base = (k == 0 ? 1024 : 2048) + sk * 512;
#pragma unroll
                for (int r_i = 0; r_i < 8; ++r_i)
                    spf[base + (sh * 16 + 8 * half + r_i) * 16 + rc] = tk[r_i];
            }
        }
        __syncthreads();
#pragma unroll 1
        for (int u = 0; u < 2; ++u) {   // the pass's two key blocks one after the other
            const float2 x = sp[u * 256 + tid], y = sp[512 + u * 256 + tid], z = sp[1024 + u * 256 + tid];
            float s0 = ((x.x + y.x) + z.x) * a.scale, s1 = ((x.y + y.y) + z.y) * a.scale;
            if (!ok_s[16 * u + k2]) s0 = -__int_as_float(0x7f800000);
            if (!ok_s[16 * u + k2 + 1]) s1 = -__int_as_float(0x7f800000);
            const float m_old = m;
            m = fmaxf(fmaxf(m, s0), s1);
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) m = fmaxf(m, __shfl_xor_sync(ALL, m, o));
            const float p0 = expf(s0 - m), p1 = expf(s1 - m), alpha = expf(m_old - m);
            float sum = p0 + p1;
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(ALL, sum, o);
            l = l * alpha + sum;
            pc_p[u][h][tid & 7] = pack_bf16(p0, p1);
            if (k2 == 0) al_s[u][h] = TF_DS_CARD_FILL_BREAK == 7 && b == 4 && u == 1 ? 1.f : alpha;
        }
        __syncthreads();
        // P V: a warp 64 values of the 32 heads, 16 keys after 16
        constexpr int KS16 = KW * 2;
#pragma unroll 1
        for (int u = 0; u < 2; ++u) {
            tf_card_s16x8 pf[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint32_t* pp = &pc_p[u][i * 16 + rc][2 * half];
                const uint2 p_lo = *reinterpret_cast<const uint2*>(pp);
                const uint2 p_hi = *reinterpret_cast<const uint2*>(pp + 4);
                pf[i] = __builtin_bit_cast(tf_card_s16x8, tf_card_u32x4{p_lo.x, p_lo.y, p_hi.x, p_hi.y}); // bitcast-ok: gfx1201 wmma A pack
                bool unit = true;
#pragma unroll
                for (int r_i = 0; r_i < 8; ++r_i) unit = unit && (al_s[u][i * 16 + 8 * half + r_i] == 1.f);
                if (!__all_sync(ALL, unit)) {
#pragma unroll
                    for (int e = 0; e < 4; ++e)
#pragma unroll
                        for (int r_i = 0; r_i < 8; ++r_i) acc[e][i][r_i] *= al_s[u][i * 16 + 8 * half + r_i];
                }
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const uint16_t* vp = reinterpret_cast<const uint16_t*>(&sm_k[16 * u + 4 * half][0]) + (w * 4 + e) * 16 + rc;
                const tf_card_s16x8 vf = {
                    (short)vp[0 * KS16], (short)vp[1 * KS16], (short)vp[2 * KS16], (short)vp[3 * KS16],
                    (short)vp[8 * KS16], (short)vp[9 * KS16], (short)vp[10 * KS16], (short)vp[11 * KS16],
                };
                const tf_card_f32x8 z = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int i = 0; i < 2; ++i)
                    acc[e][i] += __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(pf[i], vf, z);
            }
        }
        __syncthreads();
    };
    // Window passes (4 passes): fetch and stage in-place so Win cw[2] (32 VGPRs) is never live across pass(b).
#pragma unroll 1
    for (int b = 0; b < WIN / PB; ++b) {
        Win cw[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) fetch_win(b, u, cw[u]);
#pragma unroll
        for (int u = 0; u < 2; ++u) stage_win(u, cw[u]);
        __syncthreads();
        pass(b);
    }
    // Pick passes: prefetch next pass's compact Pick (12 VGPRs) while pass(b) computes.
    if (WIN / PB < passes) {
        Pick cp[2];
        int64_t next[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            fetch_pick(pick(WIN / PB, u), cp[u]);
            next[u] = pick(WIN / PB + 1, u);
        }
#pragma unroll 1
        for (int b = WIN / PB; b < passes; ++b) {
#pragma unroll
            for (int u = 0; u < 2; ++u) stage_pick(u, cp[u]);
            if (b + 1 < passes)
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    fetch_pick(next[u], cp[u]);
                    next[u] = pick(b + 2, u);
                }
            __syncthreads();
            pass(b);
        }
    }

    // the sink, and the rows through shared memory: from 64 values of 32 heads a warp to 128 values of 16 (head, quarter)s
    if (k2 == 0) al_s[0][h] = l + expf(*tf_ds_card_gl(&gp<const float>(a.sink)[h0 + h]) - m);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int r_i = 0; r_i < 8; ++r_i) {
            const int hh = i * 16 + 8 * half + r_i;
            const float d = al_s[0][hh];
            uint16_t* dst = reinterpret_cast<uint16_t*>(sm + hh * OP);
#pragma unroll
            for (int e = 0; e < 4; ++e) dst[(w * 4 + e) * 16 + rc] = (uint16_t)bf16_bits(__fdiv_rn(acc[e][i][r_i], d));
        }
    }
    __syncthreads();
    float2 cs = make_float2(1.f, 1.f), sn = make_float2(0.f, 0.f);
    if (lane >= 16) {
        cs = *tf_ds_card_gl(&gp<const float2>(a.cos)[pos * 16 + lane - 16]);
        sn = *tf_ds_card_gl(&gp<const float2>(a.sin)[pos * 16 + lane - 16]);
    }
    constexpr int AT = 2;   // keep epilogue register pressure well below the main loop
#pragma unroll 1
    for (int i0 = 0; i0 < 16; i0 += AT) {
        float y[AT][4], su[AT][4];
        int64_t to[AT];
#pragma unroll
        for (int t = 0; t < AT; ++t) {
            const int i = (i0 + t) * 8 + w, hh = i >> 2, pt = i & 3, head = h0 + hh, at = pt * 32 + lane;
            const uint2 u = reinterpret_cast<const uint2*>(sm + hh * OP)[at];
            const uint2 z = *tf_ds_card_gl(&gp<const uint2>(a.suh)[(int64_t)head * 128 + at]);
            float(&v)[4] = y[t];
            v[0] = lo_bf16(u.x); v[1] = hi_bf16(u.x); v[2] = lo_bf16(u.y); v[3] = hi_bf16(u.y);
            su[t][0] = lo_f16(z.x); su[t][1] = hi_f16(z.x); su[t][2] = lo_f16(z.y); su[t][3] = hi_f16(z.y);
            if (pt == 3 && lane >= 16) {   // aux_rope.hip's inverse: re = fma(e, c, o s), im = fma(o, c, -(e s))
                const float re0 = fmaf(v[0], cs.x, v[1] * sn.x), im0 = fmaf(v[1], cs.x, -(v[0] * sn.x));
                const float re1 = fmaf(v[2], cs.y, v[3] * sn.y), im1 = fmaf(v[3], cs.y, -(v[2] * sn.y));
                v[0] = bf16_rn(re0); v[1] = bf16_rn(im0); v[2] = bf16_rn(re1); v[3] = bf16_rn(im1);
            }
            if (a.out) *tf_ds_card_glw(&gp<uint2>(a.out)[((int64_t)r * a.heads + head) * 128 + at]) = make_uint2(pack_bf16(v[0], v[1]), pack_bf16(v[2], v[3]));
            to[t] = (((int64_t)(head / 8) * a.rows + r) * 8 + head % 8) * 128 + at;
        }
#pragma unroll
        for (int t = 0; t < AT; ++t) rot128(y[t], su[t], lane);
#pragma unroll
        for (int t = 0; t < AT; ++t) *tf_ds_card_glw(&gp<uint2>(a.xh)[to[t]]) = make_uint2(pack_f16(y[t][0], y[t][1]), pack_f16(y[t][2], y[t][3]));
    }
}

/* Two pairs of rows a block: tf_ds_compress2_kernel's operations (dsv41_torch.cu, aux.hip); the last raw_rows rows stored */
extern "C" __global__ __launch_bounds__(TF_DS_CARD_FILL_BLOCK) void tf_ds_card_fill_compress(const __grid_constant__ tf_ds_card_fill_compress_args a) {
    const int pair = blockIdx.x * 2 + (threadIdx.x >> 7), at = threadIdx.x & 127;
    if (2 * pair >= a.rows) return;
    float4 k[2], s[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int row = 2 * pair + e;
        k[e] = *tf_ds_card_gl(&gp<const float4>(a.kv)[(int64_t)row * 128 + at]);
        s[e] = *tf_ds_card_gl(&gp<const float4>(a.gate)[(int64_t)row * 128 + at]);
        if (row >= a.rows - a.raw_rows) {
            const int64_t slot = (a.start + row) % a.raw_rows;
            *tf_ds_card_glw(&gp<float4>(a.raw_kv)[slot * 128 + at]) = k[e];
            *tf_ds_card_glw(&gp<float4>(a.raw_gate)[slot * 128 + at]) = s[e];
        }
    }
    if (TF_DS_CARD_FILL_BREAK == 9) k[1] = k[0];
    const float kk[2][4] = {{k[0].x, k[0].y, k[0].z, k[0].w}, {k[1].x, k[1].y, k[1].z, k[1].w}};
    const float ss[2][4] = {{s[0].x, s[0].y, s[0].z, s[0].w}, {s[1].x, s[1].y, s[1].z, s[1].w}};
    float x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float m = fmaxf(ss[0][j], ss[1][j]), e0 = expf(ss[0][j] - m), e1 = expf(ss[1][j] - m), sum = e0 + e1;
        x[j] = kk[0][j] * __fdiv_rn(e0, sum) + kk[1][j] * __fdiv_rn(e1, sum);
    }
    *tf_ds_card_glw(&gp<uint2>(a.lat)[(int64_t)pair * 128 + at]) = make_uint2(pack_bf16(x[0], x[1]), pack_bf16(x[2], x[3]));
}

/* The part's last ring_size window rows into the slot's ring, four rows a block */
extern "C" __global__ __launch_bounds__(TF_DS_CARD_FILL_BLOCK) void tf_ds_card_fill_ring(const __grid_constant__ tf_ds_card_fill_ring_args a) {
    const int n = min(a.rows, a.ring_size), i = blockIdx.x * 4 + (threadIdx.x >> 6), at = threadIdx.x & 63, row = a.rows - n + i;
    if (i >= n - (TF_DS_CARD_FILL_BREAK == 10 ? 1 : 0)) return;
    *tf_ds_card_glw(&gp<uint4>(a.ring)[(a.start + row) % a.ring_size * 64 + at]) = *tf_ds_card_gl(&gp<const uint4>(a.win)[(int64_t)row * 64 + at]);
}
