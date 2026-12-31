// DeepSeek-V4.1 on one NVIDIA card (sm_86 and up): a decode round's attention apart from its linears and its index.
// Arguments, layouts and launch shapes: attn.h. Built like dsv41_torch.cu (--fmad=false --ftz=false; fused ops written out).
// A row's bits depend on that row's inputs alone: a block reads one row, and the key splits do not depend on the rows.
#include "attn.cuh"

using namespace tf_attn;

// ---- the sparse attention --------------------------------------------------------------------------------------------------
// Two launches (not aux_attn.hip's 8 splits of partial rows and their merge). The first scores 32 keys a block and leaves
// the block's own softmax: P = bf16(exp(s - m)), m and l = sum exp(s - m) (90 KB a row, against 1 MB of partial rows). The
// second weighs the key blocks by exp(m_b - max m) and sums P V over all of them for 128 finished output values. The key
// blocks are the "splits" of the arithmetic, fixed at 32 keys, so no launch shape can change a bit.
constexpr int WIN = 128, KB = 32, MAXB = 20;  // window keys, keys a block, blocks at most (128 + 512 keys)

// The scratch: P bf16 [rows * heads][640], then (m, l) fp32 [rows * heads][20][2]
TF_FN float2* scratch_ml(const tf_ds_card_attn_args& a, int64_t head_row) {
    return gp<float2>(a.scores + (uint64_t)a.rows * a.heads * 1280) + head_row * MAXB;
}

// Row slot of a window key: position p - back, back < ring_size
TF_FN int64_t ring_row(int64_t p, int back, int ring_size) {
    const int s = (int)((uint32_t)p % (uint32_t)ring_size) - back;  // (positions are below 2^31: 32-bit division)
    return s < 0 ? s + ring_size : s;
}

// (row r, 32 heads, 32 keys): S = Q K^T scale on the tensor cores, -inf where there is no key, then P, m, l. Each of the four
// warps of 16 heads takes a quarter of the 512 values; the quarters are added in order.
extern "C" __global__ __launch_bounds__(256) void tf_ds_card_attn_score(tf_ds_card_attn_args a) {
    // Rows are 16 bytes longer than their 512 bf16 values, so that the eight rows an ldmatrix reads together lie in
    // different banks.
    constexpr int KW = 260;
    __shared__ __align__(16) uint32_t kc[KB][KW];
    __shared__ int ok_s[KB];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, r = blockIdx.x, kb = blockIdx.z;
    const int hg = w >> 2, quarter = w & 3;    // heads 16 hg .., values 128 quarter ..
    const int rc = lane & 15, half = lane >> 4; // native gfx1201 wave32 WMMA coordinates
    const int key = tid >> 4, col = tid & 15;  // staging: keys key, key + 16 and a sixteenth of their bytes
    const bool picks = kb >= WIN / KB;

    const uint4* qg = gp<const uint4>(a.q) + ((int64_t)r * a.heads + blockIdx.y * 32) * 64;
    uint4 qv[8], win[2][4], code[2];
    uint32_t scl[2];
    bool ok[2];
#pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = *tf_ds_card_gl(&qg[i * 256 + tid]);
    if (!picks) {
        const int64_t p = *tf_ds_card_gl(gp<const int64_t>(a.pos) + r), base = a.rbase ? *tf_ds_card_gl(gp<const int64_t>(a.rbase) + r) : 0;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int back = WIN - 1 - (kb * KB + 16 * u + key);
            ok[u] = p >= back;
            const uint4* src = gp<const uint4>(a.ring) + (ok[u] ? ring_row(p, back, a.ring_size) + base : 0) * 64 + col;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (ok[u]) win[u][i] = *tf_ds_card_gl(&src[16 * i]);
                else win[u][i] = make_uint4(0, 0, 0, 0);
            }
        }
    } else {
        const int64_t base = a.cbase ? *tf_ds_card_gl(gp<const int64_t>(a.cbase) + r) : 0;
        const int64_t* ix = gp<const int64_t>(a.idx) + (int64_t)r * a.n_idx;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int t = kb * KB - WIN + 16 * u + key;
            const int64_t i = t < a.n_idx ? *tf_ds_card_gl(&ix[t]) : -1;
            ok[u] = i >= 0;
            code[u] = make_uint4(0, 0, 0, 0);
            scl[u] = 0;
            if (ok[u]) {
                code[u] = *tf_ds_card_gl(gp<const uint4>(a.codes) + (i + base) * 16 + col);
                const uint8_t* s = gp<const uint8_t>(a.scales) + (i + base) * 32 + col;
                scl[u] = (uint32_t)*tf_ds_card_gl(&s[0]) | ((uint32_t)*tf_ds_card_gl(&s[16]) << 8);
            }
        }
    }
    // the queries through shared memory directly into native gfx1201 WMMA A fragments (0 shuffles)
    tf_card_s16x8 qf[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) reinterpret_cast<uint4*>(kc[i * 4 + (tid >> 6)])[tid & 63] = qv[i];
    __syncthreads();
    {
        const uint32_t* qrow = &kc[hg * 16 + rc][quarter * 64 + 2 * half];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint2 lo = *reinterpret_cast<const uint2*>(qrow + 8 * k);
            const uint2 hi = *reinterpret_cast<const uint2*>(qrow + 8 * k + 4);
            qf[k] = __builtin_bit_cast(tf_card_s16x8, tf_card_u32x4{lo.x, lo.y, hi.x, hi.y}); // bitcast-ok: gfx1201 wmma A pack
        }
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        uint4* dst = reinterpret_cast<uint4*>(kc[16 * u + key]);
        if (col == 0) ok_s[16 * u + key] = ok[u];
        if (!picks) {
#pragma unroll
            for (int i = 0; i < 4; ++i) dst[col + 16 * i] = win[u][i];
        } else {
            const half2 slo = as_half2(e4m3_f16(scl[u] & 0xFF) * 0x10001u), shi = as_half2(e4m3_f16(scl[u] >> 8) * 0x10001u);
            const uint32_t cw[4] = {code[u].x, code[u].y, code[u].z, code[u].w};
            uint32_t lo[8], hi[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                fp4_pairs(cw[i], slo, shi, lo[2 * i], hi[2 * i]);
                fp4_pairs(cw[i] >> 16, slo, shi, lo[2 * i + 1], hi[2 * i + 1]);
            }
            dst[2 * col] = make_uint4(lo[0], lo[1], lo[2], lo[3]);
            dst[2 * col + 1] = make_uint4(lo[4], lo[5], lo[6], lo[7]);
            dst[2 * col + 32] = make_uint4(hi[0], hi[1], hi[2], hi[3]);
            dst[2 * col + 33] = make_uint4(hi[4], hi[5], hi[6], hi[7]);
        }
    }
    __syncthreads();
    tf_card_f32x8 s0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    tf_card_f32x8 s1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    {
        const uint32_t* k0 = &kc[rc][quarter * 64 + 2 * half];
        const uint32_t* k1 = &kc[16 + rc][quarter * 64 + 2 * half];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint2 b0_lo = *reinterpret_cast<const uint2*>(k0 + 8 * k);
            const uint2 b0_hi = *reinterpret_cast<const uint2*>(k0 + 8 * k + 4);
            const tf_card_s16x8 kb0 = __builtin_bit_cast(tf_card_s16x8, tf_card_u32x4{b0_lo.x, b0_lo.y, b0_hi.x, b0_hi.y}); // bitcast-ok: gfx1201 wmma B pack
            const tf_card_f32x8 z = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            s0 += __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(qf[k], kb0, z);

            const uint2 b1_lo = *reinterpret_cast<const uint2*>(k1 + 8 * k);
            const uint2 b1_hi = *reinterpret_cast<const uint2*>(k1 + 8 * k + 4);
            const tf_card_s16x8 kb1 = __builtin_bit_cast(tf_card_s16x8, tf_card_u32x4{b1_lo.x, b1_lo.y, b1_hi.x, b1_hi.y}); // bitcast-ok: gfx1201 wmma B pack
            s1 += __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(qf[k], kb1, z);
        }
    }
    __syncthreads();
    float* spf = reinterpret_cast<float*>(kc);  // [4 quarters][32 heads][32 keys], over the keys
    float2* sp = reinterpret_cast<float2*>(kc);
#pragma unroll
    for (int r_i = 0; r_i < 8; ++r_i) {
        const int row_base = (quarter * 32 + hg * 16 + 8 * half + r_i) * 32;
        spf[row_base + rc] = s0[r_i];
        spf[row_base + 16 + rc] = s1[r_i];
    }
    __syncthreads();
    const int h = tid >> 3, e = 2 * (tid & 7);
    float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float4 t = *reinterpret_cast<const float4*>(&sp[(k * 32 + h) * 16 + e]);
        v[0] = __fadd_rn(v[0], t.x);
        v[1] = __fadd_rn(v[1], t.y);
        v[2] = __fadd_rn(v[2], t.z);
        v[3] = __fadd_rn(v[3], t.w);
    }
    float m = -0x1.fffffep+127f;                               // below every finite score; a block without keys: exp(-inf - m) = 0, l = 0
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = ok_s[2 * e + i] ? __fmul_rn(v[i], a.scale) : -__int_as_float(0x7f800000);
        m = fmaxf(m, v[i]);
    }
#pragma unroll
    for (int x = 1; x < 8; x <<= 1) m = fmaxf(m, __shfl_xor_sync(TF_DS_CARD_WARP_MASK, m, x));
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = expf(__fsub_rn(v[i], m));
    float l = __fadd_rn(__fadd_rn(v[0], v[1]), __fadd_rn(v[2], v[3]));
#pragma unroll
    for (int x = 1; x < 8; x <<= 1) l = __fadd_rn(l, __shfl_xor_sync(TF_DS_CARD_WARP_MASK, l, x));
    const int64_t hr = (int64_t)r * a.heads + blockIdx.y * 32 + h;
    *tf_ds_card_glw(&gp<uint2>(a.scores)[hr * 160 + kb * (KB / 4) + (tid & 7)]) = make_uint2(pack_bf16(v[0], v[1]), pack_bf16(v[2], v[3]));
    if ((tid & 7) == 0) *tf_ds_card_glw(&scratch_ml(a, hr)[kb]) = make_float2(m, l);
}

// (row r, 16 heads, 128 of the 512 values): m = max m_b, o = bf16(sum_b exp(m_b - m) P_b V_b / (sum_b exp(m_b - m) l_b +
// exp(sink - m))), then the inverse RoPE and wo_a's input rotation of the 128 values. The keys pass through two buffers of
// 32; a warp accumulates 16 values of the 16 heads.
extern "C" __global__ __launch_bounds__(256) void tf_ds_card_attn_value(tf_ds_card_attn_args a) {
    constexpr int PW = 324, VW = 68;                  // row widths in pairs (16 bytes of skew, as above)
    constexpr int AHEAD = 4;                          // blocks whose codes are on their way
    __shared__ __align__(16) uint32_t pc[16][PW];     // P, bf16 pairs
    __shared__ __align__(16) uint32_t vc[2][KB][VW];  // two blocks of keys' 128 values
    __shared__ float al_s[16][MAXB], l_s[16];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, r = blockIdx.x, part = blockIdx.z;
    const int rc = lane & 15, half = lane >> 4;
    const int h = tid >> 4, hl = tid & 15;   // P, m, l: a head and a sixteenth of its keys
    const int key = tid >> 3, c8 = tid & 7;  // staging: a key and an eighth of its 128 values
    const int64_t h0 = (int64_t)r * a.heads + blockIdx.y * 16;
    const int blocks = WIN / KB + (a.n_idx + KB - 1) / KB, nib = part & 2 ? 4 : 0;

    const int64_t p_row = *tf_ds_card_gl(gp<const int64_t>(a.pos) + r), r_base = a.rbase ? *tf_ds_card_gl(gp<const int64_t>(a.rbase) + r) : 0;
    // Write P directly into LDS pc[h] before prefetching keys so pv[5] (20 VGPRs) is never live alongside key buffers.
#pragma unroll
    for (int i = 0; i < MAXB / 4; ++i) {
        uint4 v = make_uint4(0, 0, 0, 0);
        if (i * 4 + (hl >> 2) < blocks) v = *tf_ds_card_gl(gp<const uint4>(a.scores) + (h0 + h) * 80 + 16 * i + hl);
        reinterpret_cast<uint4*>(pc[h])[16 * i + hl] = v;
    }
    uint4 win_n0 = make_uint4(0, 0, 0, 0), win_n1 = make_uint4(0, 0, 0, 0);
    uint4 code0 = make_uint4(0, 0, 0, 0), code1 = make_uint4(0, 0, 0, 0);
    uint32_t scl0 = 0, scl1 = 0;
    auto fetch_win = [&](int b) {
        const int back = WIN - 1 - key - b * KB;
        const bool ok = p_row >= back;
        const uint4* src = gp<const uint4>(a.ring) + (ok ? ring_row(p_row, back, a.ring_size) + r_base : 0) * 64 + part * 16 + c8;
        if (ok) {
            win_n0 = *tf_ds_card_gl(&src[0]);
            win_n1 = *tf_ds_card_gl(&src[8]);
        } else {
            win_n0 = make_uint4(0, 0, 0, 0);
            win_n1 = make_uint4(0, 0, 0, 0);
        }
    };
    fetch_win(0);
    const float2* ml = scratch_ml(a, h0 + h);
    const float2 none = make_float2(-0x1.fffffep+127f, 0.f);
    float2 ml0 = none, ml1 = none;
    if (hl < blocks) ml0 = *tf_ds_card_gl(&ml[hl]);
    if (hl + 16 < blocks) ml1 = *tf_ds_card_gl(&ml[hl + 16]);
    const float sink = *tf_ds_card_gl(gp<const float>(a.sink) + blockIdx.y * 16 + h);
    const int64_t cb = a.cbase && a.n_idx ? *tf_ds_card_gl(gp<const int64_t>(a.cbase) + r) : 0;
    const int64_t* ix = gp<const int64_t>(a.idx) + (int64_t)r * a.n_idx;
    auto fetch = [&](int b) {
        const int t = (b - 4) * KB + key;
        const int32_t rid = t < a.n_idx ? (int32_t)*tf_ds_card_gl(&ix[t]) : -1;
        uint4 cd = make_uint4(0, 0, 0, 0);
        uint32_t sc = 0;
        if (rid >= 0) {
            cd = *tf_ds_card_gl(gp<const uint4>(a.codes) + (rid + cb) * 16 + (part & 1) * 8 + c8);
            sc = *tf_ds_card_gl(gp<const uint8_t>(a.scales) + (rid + cb) * 32 + part * 8 + c8);
        }
        if (b & 1) { code1 = cd; scl1 = sc; }
        else { code0 = cd; scl0 = sc; }
    };
    auto stage = [&](int b) {
        uint32_t* dst = vc[b & 1][key];
        if (b < 4) {
            reinterpret_cast<uint4*>(dst)[c8] = win_n0;
            reinterpret_cast<uint4*>(dst)[c8 + 8] = win_n1;
            return;
        }
        const uint4 cd = (b & 1) ? code1 : code0;
        const uint32_t sc = (b & 1) ? scl1 : scl0;
        const Fp4Table tab(sc);
        const uint32_t cw[4] = {cd.x, cd.y, cd.z, cd.w};
        uint32_t o[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) tab.four(cw[i] >> nib, o[2 * i], o[2 * i + 1]);
        reinterpret_cast<uint4*>(dst)[2 * c8] = make_uint4(o[0], o[1], o[2], o[3]);
        reinterpret_cast<uint4*>(dst)[2 * c8 + 1] = make_uint4(o[4], o[5], o[6], o[7]);
    };
    if (4 < blocks) fetch(4);
    if (5 < blocks) fetch(5);
    {
        float m = fmaxf(ml0.x, ml1.x);
#pragma unroll
        for (int x = 1; x < 16; x <<= 1) m = fmaxf(m, __shfl_xor_sync(TF_DS_CARD_WARP_MASK, m, x));
        // exp(sink - m) overflows past 88.7: then the sink is the maximum; below, the keys' maximum as ever (the same bits)
        if (__fsub_rn(sink, m) > 88.f) m = sink;
        const float a0 = expf(__fsub_rn(ml0.x, m)), a1 = expf(__fsub_rn(ml1.x, m));
        float l = __fmaf_rn(ml0.y, a0, __fmul_rn(ml1.y, a1));
#pragma unroll
        for (int x = 1; x < 16; x <<= 1) l = __fadd_rn(l, __shfl_xor_sync(TF_DS_CARD_WARP_MASK, l, x));
        al_s[h][hl] = a0;
        if (hl < MAXB - 16) al_s[h][hl + 16] = a1;
        if (hl == 0) l_s[h] = __fadd_rn(l, expf(__fsub_rn(sink, m)));
    }
    stage(0);
    if (1 < blocks) fetch_win(1);
    __syncthreads();
    tf_card_f32x8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    constexpr int VS = VW * 2;
#pragma unroll 1
    for (int b = 0; b < blocks; ++b) {
        const bool more = b + 1 < blocks;
        // warps w and w + 4 share a tensor core: one unpacks the next keys first while the other multiplies
        if (more && (w & 4)) stage(b + 1);
        tf_card_f32x8 t = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint32_t* pp = &pc[rc][b * 16 + k * 8 + 2 * half];
            const uint2 p_lo = *reinterpret_cast<const uint2*>(pp);
            const uint2 p_hi = *reinterpret_cast<const uint2*>(pp + 4);
            const tf_card_s16x8 pf = __builtin_bit_cast(tf_card_s16x8, tf_card_u32x4{p_lo.x, p_lo.y, p_hi.x, p_hi.y}); // bitcast-ok: gfx1201 wmma A pack
            const uint16_t* vp = reinterpret_cast<const uint16_t*>(&vc[b & 1][16 * k + 4 * half][0]) + w * 16 + rc;
            const tf_card_s16x8 vf = {
                (short)vp[0 * VS], (short)vp[1 * VS], (short)vp[2 * VS], (short)vp[3 * VS],
                (short)vp[8 * VS], (short)vp[9 * VS], (short)vp[10 * VS], (short)vp[11 * VS],
            };
            const tf_card_f32x8 z = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            t += __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(pf, vf, z);
        }
        if (more && !(w & 4)) stage(b + 1);
#pragma unroll
        for (int r_i = 0; r_i < 8; ++r_i) acc[r_i] = __fmaf_rn(t[r_i], al_s[8 * half + r_i][b], acc[r_i]);
        if (b + 2 < 4 && b + 2 < blocks) fetch_win(b + 2);
        else if (b + 3 < blocks && b + 1 >= 4) fetch(b + 3);
        __syncthreads();
    }
    // the rows through shared memory: from 16 values of 16 heads a warp to 128 values of two heads
    uint32_t* ex = &vc[0][0][0];
    uint16_t* ex16 = reinterpret_cast<uint16_t*>(ex);
#pragma unroll
    for (int r_i = 0; r_i < 8; ++r_i) {
        const int hh = 8 * half + r_i;
        ex16[hh * 128 + w * 16 + rc] = (uint16_t)bf16_bits(__fdiv_rn(acc[r_i], l_s[hh]));
    }
    __syncthreads();
    const bool rot = a.flags & 1, roped = rot && part == 3 && lane >= 16;
    const int64_t at = (int64_t)(part * 32 + lane);
    float2 cs = make_float2(1.f, 1.f), sn = make_float2(0.f, 0.f);
    if (roped) {
        const int64_t t = *tf_ds_card_gl(gp<const int64_t>(a.pos) + r) * 16 + lane - 16;
        cs = *tf_ds_card_gl(gp<const float2>(a.cos) + t);
        sn = *tf_ds_card_gl(gp<const float2>(a.sin) + t);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int hh = w + 8 * i, head = blockIdx.y * 16 + hh;
        const uint2 u = reinterpret_cast<const uint2*>(ex)[hh * 32 + lane];
        float y[4] = {lo_bf16(u.x), hi_bf16(u.x), lo_bf16(u.y), hi_bf16(u.y)};
        if (roped) {
            rope_pair(y[0], y[1], cs.x, -sn.x);
            rope_pair(y[2], y[3], cs.y, -sn.y);
        }
        *tf_ds_card_glw(&gp<uint2>(a.out)[(h0 + hh) * 128 + at]) = make_uint2(pack_bf16(y[0], y[1]), pack_bf16(y[2], y[3]));
        if (rot) {
            const uint2 z = *tf_ds_card_gl(gp<const uint2>(a.suh) + (int64_t)head * 128 + at);
            const float su[4] = {lo_f16(z.x), hi_f16(z.x), lo_f16(z.y), hi_f16(z.y)};
            rot128(y, su, lane);
            *tf_ds_card_glw(&gp<uint2>(a.xh)[(((int64_t)(head / a.gh) * a.rows + r) * a.gh + head % a.gh) * 128 + at]) = make_uint2(pack_f16(y[0], y[1]), pack_f16(y[2], y[3]));
        }
    }
}

// Four consecutive bf16 / fp16 values
TF_FN void load4_bf16(const uint2* p, float (&v)[4]) {
    const uint2 u = *tf_ds_card_gl(p);
    v[0] = lo_bf16(u.x); v[1] = hi_bf16(u.x); v[2] = lo_bf16(u.y); v[3] = hi_bf16(u.y);
}
TF_FN uint2 pack4_bf16(const float (&v)[4]) { return make_uint2(pack_bf16(v[0], v[1]), pack_bf16(v[2], v[3])); }

// RMSNorm over a block of W warps, four values a lane: y = bf16(w (x r)), r = 1 / sqrt(sum(x^2) / D + eps)
template <int W> TF_FN void rmsnorm4(float (&x)[4], const float (&w)[4], float eps, float* sh) {
    float s = __fmul_rn(x[0], x[0]);
#pragma unroll
    for (int j = 1; j < 4; ++j) s = __fmaf_rn(x[j], x[j], s);
    s = block_sum<W>(s, sh);
    const float r = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(s, (float)(W * 128)), eps)));
#pragma unroll
    for (int j = 0; j < 4; ++j) x[j] = bf16_rn(__fmul_rn(w[j], __fmul_rn(x[j], r)));
}
// The last 64 of D values roped (block of D / 4 threads, four values a lane)
template <int D> TF_FN void rope4(float (&x)[4], const float* cos, const float* sin, int64_t p) {
    const int at = threadIdx.x * 4 - (D - 64);
    if (at < 0) return;
    const float2 c = *reinterpret_cast<const float2*>(cos + p * 32 + at / 2), s = *reinterpret_cast<const float2*>(sin + p * 32 + at / 2);
    rope_pair(x[0], x[1], c.x, s.x);
    rope_pair(x[2], x[3], c.y, s.y);
}

// _q_kv_norm in one launch: block (r, 0) q's norm with both rotations, block (r, 1) the window KV row
extern "C" __global__ __launch_bounds__(320) void tf_ds_card_q_kv_norm(tf_ds_card_q_kv_norm_args a) {
    __shared__ float sh[10];
    const int tid = threadIdx.x, lane = tid & 31, r = blockIdx.x;
    if (blockIdx.y == 0) {
        float x[4], w[4], s0[4], s1[4], v[4];
        load4_bf16(gp<const uint2>(a.x + (uint64_t)r * a.xs * 2) + tid, x);
        load4_bf16(gp<const uint2>(a.w) + tid, w);
        const uint2 u0 = gp<const uint2>(a.s0)[tid], u1 = a.s1 ? gp<const uint2>(a.s1)[tid] : make_uint2(0, 0);
        rmsnorm4<10>(x, w, a.eps, sh);
        if (a.out) gp<uint2>(a.out)[(int64_t)r * 320 + tid] = pack4_bf16(x);
        s0[0] = lo_f16(u0.x); s0[1] = hi_f16(u0.x); s0[2] = lo_f16(u0.y); s0[3] = hi_f16(u0.y);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = x[j];
        rot128(v, s0, lane);
        gp<uint2>(a.h0)[(int64_t)r * 320 + tid] = make_uint2(pack_f16(v[0], v[1]), pack_f16(v[2], v[3]));
        if (a.s1) {
            s1[0] = lo_f16(u1.x); s1[1] = hi_f16(u1.x); s1[2] = lo_f16(u1.y); s1[3] = hi_f16(u1.y);
            rot128(x, s1, lane);
            gp<uint2>(a.h1)[(int64_t)r * 320 + tid] = make_uint2(pack_f16(x[0], x[1]), pack_f16(x[2], x[3]));
        }
        return;
    }
    const bool on = tid < 128;
    float x[4] = {0.f, 0.f, 0.f, 0.f}, w[4] = {0.f, 0.f, 0.f, 0.f};
    if (on) {
        load4_bf16(gp<const uint2>(a.y) + (int64_t)r * 128 + tid, x);
        load4_bf16(gp<const uint2>(a.wk) + tid, w);
    }
    {
        float s = __fmul_rn(x[0], x[0]);
#pragma unroll
        for (int j = 1; j < 4; ++j) s = __fmaf_rn(x[j], x[j], s);
        s = block_sum<4>(s, sh);
        const float k = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(s, 512.f), a.eps)));
#pragma unroll
        for (int j = 0; j < 4; ++j) x[j] = bf16_rn(__fmul_rn(w[j], __fmul_rn(x[j], k)));
    }
    if (!on) return;
    rope4<512>(x, gp<const float>(a.cos), gp<const float>(a.sin), gp<const int64_t>(a.pos)[r]);
    float m = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) m = fmaxf(m, __shfl_xor_sync(TF_DS_CARD_WARP_MASK, m, o));
    const float s = __uint_as_float(pow2_ceil_exp(__fdiv_rn(fmaxf(m, 1e-4f), 448.0f)) << 23);
#pragma unroll
    for (int j = 0; j < 4; ++j) x[j] = __fmul_rn(e4m3_rt(fminf(fmaxf(__fdiv_rn(x[j], s), -448.0f), 448.0f)), s);
    const uint2 o = pack4_bf16(x);
    if (a.kout) gp<uint2>(a.kout)[(int64_t)r * 128 + tid] = o;
    const int64_t slot = gp<const int64_t>(a.slots)[r];
    if (slot >= 0) gp<uint2>(a.ring)[slot * 128 + tid] = o;
}

// FP4 store of a row of D values, four a lane: scale blocks of 16 (E4M3) at D 512, of 32 (exponent) at D 128
template <int D> TF_FN void fp4_store(const float (&x)[4], uint8_t* codes, uint8_t* scales, int64_t row, uint32_t* sh) {
    constexpr bool E4 = D == 512;
    constexpr int BL = E4 ? 4 : 8;  // lanes a scale block
    const int tid = threadIdx.x;
    float m = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
    for (int o = 1; o < BL; o <<= 1) m = fmaxf(m, __shfl_xor_sync(TF_DS_CARD_WARP_MASK, m, o));
    uint32_t sb;
    float s;
    if (E4) {
        sb = e4m3_code(__fdiv_rn(fmaxf(m, 0.01171875f), 6.0f));  // 6 * 2^-9
        s = e4m3_value(sb);
    } else {
        sb = pow2_ceil_exp(__fdiv_rn(fmaxf(m, 0x1.8p-124f), 6.0f));  // 6 * 2^-126
        s = __uint_as_float(sb << 23);
    }
    uint32_t c = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float t = clamp6(__fdiv_rn(x[j], s));
        const uint32_t i = e2m1_index(t);
        c |= (i | ((t < 0.f && i > 0) ? 8u : 0u)) << (8 * j);
    }
    sh[tid] = c;
    if (tid % BL == 0) scales[row * (D / (4 * BL)) + tid / BL] = (uint8_t)sb;
    __syncthreads();
    if (tid < D / 8) reinterpret_cast<uint32_t*>(codes)[row * (D / 8) + tid] = c | (sh[tid + D / 8] << 4);
}

template <int D> TF_FN void kv_store(const tf_ds_card_kv_store_args& a) {
    constexpr int W = D / 128;
    __shared__ float sums[4];
    __shared__ uint32_t sh[D / 4];
    const int tid = threadIdx.x, r = blockIdx.x;
    float x[4], w[4];
    load4_bf16(gp<const uint2>(a.w) + tid, w);
    if (a.flags & 2) {
        // scatter: this row's projections into the raw rings; gather: the group's two rows, from this launch's own inputs
        // where one of its rows holds them (their ring rows are being written), else from the rings; compress2
        const int64_t* rslot = gp<const int64_t>(a.rslot);
        const float4 *kv = gp<const float4>(a.kv), *gt = gp<const float4>(a.gate);
        float4 *rk = gp<float4>(a.raw_kv), *rs = gp<float4>(a.raw_score);
        const int64_t mine = rslot[r];
        const float4 k = kv[(int64_t)r * (D / 4) + tid], g = gt[(int64_t)r * (D / 4) + tid];
        rk[mine * (D / 4) + tid] = k;
        rs[mine * (D / 4) + tid] = g;
        float kk[2][4], ss[2][4];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int64_t at = gp<const int64_t>(a.gi)[2 * r + e];
            int from = -1;
            for (int i = 0; i < a.rows; ++i)
                if (rslot[i] == at) from = i;
            const float4 u = from >= 0 ? kv[(int64_t)from * (D / 4) + tid] : rk[at * (D / 4) + tid];
            const float4 v = from >= 0 ? gt[(int64_t)from * (D / 4) + tid] : rs[at * (D / 4) + tid];
            kk[e][0] = u.x; kk[e][1] = u.y; kk[e][2] = u.z; kk[e][3] = u.w;
            ss[e][0] = v.x; ss[e][1] = v.y; ss[e][2] = v.z; ss[e][3] = v.w;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {  // tf_ds_compress2_kernel's operations (dsv41_torch.cu)
            const float m = fmaxf(ss[0][j], ss[1][j]);
            const float e0 = expf(__fsub_rn(ss[0][j], m)), e1 = expf(__fsub_rn(ss[1][j], m)), sum = __fadd_rn(e0, e1);
            x[j] = bf16_rn(__fadd_rn(__fmul_rn(kk[0][j], __fdiv_rn(e0, sum)), __fmul_rn(kk[1][j], __fdiv_rn(e1, sum))));
        }
    } else {
        load4_bf16(gp<const uint2>(a.kv) + (int64_t)r * (D / 4) + tid, x);
    }
    rmsnorm4<W>(x, w, a.eps, sums);
    if (a.lat) gp<uint2>(a.lat)[(int64_t)r * (D / 4) + tid] = pack4_bf16(x);
    rope4<D>(x, gp<const float>(a.cos), gp<const float>(a.sin), gp<const int64_t>(a.gpos)[r]);
    fp4_store<D>(x, gp<uint8_t>(a.codes), gp<uint8_t>(a.scales), gp<const int64_t>(a.target)[r], sh);
}
extern "C" __global__ __launch_bounds__(128) void tf_ds_card_kv_store(tf_ds_card_kv_store_args a) {
    if (a.d == 512) kv_store<512>(a);
    else kv_store<128>(a);
}

// _rope_heads then _fp4qd_p2 of the indexer's 32 heads: a warp a head, four values a lane
extern "C" __global__ __launch_bounds__(256) void tf_ds_card_rope_qd(tf_ds_card_rope_qd_args a) {
    const int lane = threadIdx.x & 31, r = blockIdx.x, h = blockIdx.y * 8 + (threadIdx.x >> 5);
    const int64_t at = ((int64_t)r * 32 + h) * 32 + lane;
    float x[4];
    load4_bf16(gp<const uint2>(a.x) + at, x);
    if (lane >= 16) {
        const int64_t t = gp<const int64_t>(a.pos)[r] * 16 + (lane - 16);
        const float2 c = gp<const float2>(a.cos)[t], s = gp<const float2>(a.sin)[t];
        rope_pair(x[0], x[1], c.x, s.x);
        rope_pair(x[2], x[3], c.y, s.y);
    }
    float m = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) m = fmaxf(m, __shfl_xor_sync(TF_DS_CARD_WARP_MASK, m, o));
    const float s = __uint_as_float(pow2_ceil_exp(__fdiv_rn(fmaxf(m, 0x1.8p-124f), 6.0f)) << 23);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float t = clamp6(__fdiv_rn(x[j], s));
        x[j] = __fmul_rn(copysignf(e2m1_value(e2m1_index(t)), t), s);
    }
    gp<uint2>(a.out)[at] = pack4_bf16(x);
}

// aux_rope.hip's kernel: a thread four pairs of one head
extern "C" __global__ __launch_bounds__(256) void tf_ds_card_rope_heads(tf_ds_card_rope_heads_args a) {
    const int quads = a.rd / 8;
    const int64_t t = (int64_t)blockIdx.x * 256 + threadIdx.x, per_row = (int64_t)a.h * quads;
    if (t >= a.rows * per_row) return;
    const int64_t r = t / per_row;
    const int rem = (int)(t - r * per_row), head = rem / quads, q = rem - head * quads;
    const int64_t p = gp<const int64_t>(a.pos)[r] * (a.rd / 2) + 4 * q;
    const float *cp = gp<const float>(a.cos) + p, *sp = gp<const float>(a.sin) + p;
    uint4* xp = reinterpret_cast<uint4*>(gp<uint16_t>(a.x) + (r * a.h + head) * a.hd + (a.hd - a.rd) + 8 * q);
    const uint4 v = *xp;
    const uint32_t u[4] = {v.x, v.y, v.z, v.w};
    uint32_t o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float e = lo_bf16(u[i]), d = hi_bf16(u[i]), c = cp[i], s = (a.flags & 1) ? -sp[i] : sp[i];
        const float re = __fmaf_rn(e, c, -__fmul_rn(d, s));
        const float im = (a.flags & 1) ? __fmaf_rn(d, c, __fmul_rn(e, s)) : __fmaf_rn(e, s, __fmul_rn(d, c));
        o[i] = pack_bf16(re, im);
    }
    *xp = make_uint4(o[0], o[1], o[2], o[3]);
}
