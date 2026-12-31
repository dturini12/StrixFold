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
constexpr int KS = PB * 1024, SS = 3 * 32 * PB * 4, OP = 1040;      // bytes of a pass's keys, of its partial scores; an output row's pitch
constexpr uint64_t ALL = TF_DS_CARD_WARP_MASK;

// Everything in shared memory that a tensor core reads lies in 8 x 8 matrices of 16-bit values, 128 contiguous bytes each, so that
// no two lanes of an ldmatrix meet in a bank. Row row8 of matrix m of the 16 x 16 tile t
TF_FN int mat(int t, int m, int row8) { return (t * 4 + m) * 128 + row8 * 16; }

// a thread's sixteenth of one key: a window row's bf16 values, or a pick's code bytes and two scales
struct Win { uint4 v[4]; bool ok; };
struct Pick { uint4 v; uint32_t s0, s1; bool ok; };
}  // namespace

extern "C" __global__ __launch_bounds__(TF_DS_CARD_FILL_BLOCK) void tf_ds_card_fill_attn(const __grid_constant__ tf_ds_card_fill_attn_args a) {
    __shared__ __align__(16) unsigned char sm[KS + SS];     // keys, then partial scores; the queries before, the output after
    __shared__ __align__(16) unsigned char pc[2 * 1024];    // P, bf16 [2 key blocks][32 heads][16 keys] as matrices
    __shared__ float al_s[2][32];
    __shared__ int ok_s[PB];
    static_assert(KS + SS >= 32 * OP, "shared");
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, r = blockIdx.x, h0 = blockIdx.y * 32;
    const int g = lane >> 2, q = lane & 3, mr = lane & 7, mm = lane >> 3;
    const int sh = w & 1, sk = (w >> 1) & 1, sd = w >> 2;   // scores: heads 16 sh .., the pass's keys 16 sk .., values 256 sd ..
    const int key = tid & 15, col = tid >> 4;               // staging: keys key, key + 16 of a pass and a sixteenth of them (a warp: all
                                                            // eight rows of a matrix, so its stores meet in no bank)
    const int h = tid >> 3, k2 = 2 * (tid & 7);             // softmax: a head and two keys of each block
    const int64_t pos = a.start + r, floor = TF_DS_CARD_FILL_BREAK == 8 ? 0 : max(a.floor, (int64_t)0);
    const int passes = (WIN + a.n_idx + PB - 1) / PB;
    const int64_t* ix = gp<const int64_t>(a.idx) + (int64_t)r * a.n_idx;
    const auto pick = [&](int b, int u) {   // key 16 u + key of pass b: a pick's pool row or -1
        const int t = b * PB - WIN + 16 * u + key;
        return t >= 0 && t < a.n_idx ? ix[t] : (int64_t)-1;
    };
    // (no branch: an absent key reads a row that exists, and is masked out of the scores)
    const auto fetch_win = [&](int b, int u, Win& k) {
        const int64_t p = pos - (WIN - 1 - (b * PB + 16 * u + key));
        k.ok = p >= floor;
        const uint4 *own = gp<const uint4>(a.win) + max(p - a.start, (int64_t)0) * 64, *old = gp<const uint4>(a.ring) + (int64_t)((uint32_t)max(p, (int64_t)0) % (uint32_t)a.ring_size) * 64;
        const uint4* src = p >= a.start ? own : old;
#pragma unroll
        for (int i = 0; i < 4; ++i) k.v[i] = src[16 * i + col];
    };
    const auto fetch_pick = [&](int64_t id, Pick& k) {
        k.ok = id >= 0;
        const int64_t at = max(id, (int64_t)0);
        k.v = gp<const uint4>(a.codes)[at * 16 + col];
        const uint8_t* c = gp<const uint8_t>(a.scales) + at * 32 + col;
        k.s0 = c[0];
        k.s1 = c[16];
    };
    // keys as tiles of 16 keys by 16 values, tile 32 u + (values / 16), matrices keys 0-7 / 8-15 by values 0-7 / 8-15; what an
    // absent key leaves there is finite and weighs 0
    const auto put = [&](int u, int c, uint4 v) { *reinterpret_cast<uint4*>(sm + mat(32 * u + (c >> 1), (key >> 3) * 2 + (c & 1), key & 7)) = v; };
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

    // the queries through shared memory into A fragments: 16 heads by 256 values
    uint32_t qf[16][4];
    {
        const uint4* qg = gp<const uint4>(a.q) + ((int64_t)r * a.heads + h0) * 64;
        uint4 v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = qg[(tid & 31) * 64 + i * 8 + (tid >> 5)];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int hh = tid & 31, c = i * 8 + (tid >> 5);
            *reinterpret_cast<uint4*>(sm + mat((hh >> 4) * 32 + (c >> 1), (c & 1) * 2 + ((hh >> 3) & 1), hh & 7)) = v[i];
        }
    }
    Win cw[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) fetch_win(0, u, cw[u]);
    __syncthreads();
#pragma unroll
    for (int e = 0; e < 16; ++e) ldm(qf[e], sm + mat(sh * 32 + sd * 16 + e, mm, mr));
    __syncthreads();

    float acc[4][2][2][4] = {};   // [sixteen of this warp's 64 values][its half][16 heads]
    float m = -1e30f, l = 0.f;    // this thread's head's
    const auto pass = [&](int b) {
        // S: a chain over the even and one over the odd sixteens of each 128 values; the quarters' sums added in order below
        float2 t[2][2][2];        // [quarter][8 keys][heads g, g + 8]
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            float s[2][2][4] = {};
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                uint32_t kf[4];
                ldm(kf, sm + mat(sk * 32 + sd * 16 + k * 8 + e, mm, mr));
                mma_pair(s[e & 1][0], s[e & 1][1], qf[k * 8 + e], kf);
            }
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                t[k][n][0] = make_float2(s[0][n][0] + s[1][n][0], s[0][n][1] + s[1][n][1]);
                t[k][n][1] = make_float2(s[0][n][2] + s[1][n][2], s[0][n][3] + s[1][n][3]);
            }
        }
        float2* sp = reinterpret_cast<float2*>(sm + KS);   // [quarters 0 + 1, 2, 3][2 key blocks][32 heads][8 key pairs]
#pragma unroll
        for (int n = 0; n < 2; ++n)
#pragma unroll
            for (int o = 0; o < 2; ++o) {
                const int at = sk * 256 + (sh * 16 + g + 8 * o) * 8 + 4 * n + q;
                const float2 x = t[0][n][o], y = t[1][n][o];
                if (sd == 0) {
                    sp[at] = make_float2(x.x + y.x, x.y + y.y);
                } else {
                    sp[512 + at] = x;
                    sp[1024 + at] = y;
                }
            }
        __syncthreads();
#pragma unroll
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
            *reinterpret_cast<uint32_t*>(pc + mat(2 * u + (h >> 4), (k2 >> 3) * 2 + ((h >> 3) & 1), h & 7) + (k2 & 7) * 2) = pack_bf16(p0, p1);
            if (k2 == 0) al_s[u][h] = TF_DS_CARD_FILL_BREAK == 7 && b == 4 && u == 1 ? 1.f : alpha;
        }
        __syncthreads();
        // P V: a warp 64 values of the 32 heads, 16 keys after 16
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            uint32_t pf[2][4];
            float al[2][2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                ldm(pf[i], pc + mat(2 * u + i, mm, mr));
                al[i][0] = al_s[u][i * 16 + g];
                al[i][1] = al_s[u][i * 16 + g + 8];
                if (__all_sync(ALL, al[i][0] == 1.f && al[i][1] == 1.f)) continue;   // no head's maximum moved
#pragma unroll
                for (int e = 0; e < 4; ++e)
#pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        float(&c)[4] = acc[e][n][i];
                        c[0] *= al[i][0]; c[1] *= al[i][0]; c[2] *= al[i][1]; c[3] *= al[i][1];
                    }
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                uint32_t vf[4];   // the same keys transposed: matrices (keys 0-7, values 0-7), (8-15, 0-7), (0-7, 8-15), (8-15, 8-15)
                ldm_t(vf, sm + mat(u * 32 + w * 4 + e, (mm & 1) * 2 + (mm >> 1), mr));
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    mma_pair(acc[e][0][i], acc[e][1][i], pf[i], vf);
                }
            }
        }
        __syncthreads();
    };
    // the window's passes, then the picks'; a pass's keys and the ids after them are on their way while the one before is multiplied
    int64_t next[2];
    Pick cp[2];
#pragma unroll 1
    for (int b = 0; b < WIN / PB; ++b) {
#pragma unroll
        for (int u = 0; u < 2; ++u) stage_win(u, cw[u]);
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            if (b + 1 < WIN / PB) fetch_win(b + 1, u, cw[u]);
            else if (b + 1 < passes) fetch_pick(next[u], cp[u]);
            next[u] = pick(b + 2, u);
        }
        __syncthreads();
        pass(b);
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

    // the sink, and the rows through shared memory: from 64 values of 32 heads a warp to 128 values of 16 (head, quarter)s
    if (k2 == 0) al_s[0][h] = l + expf(gp<const float>(a.sink)[h0 + h] - m);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float d0 = al_s[0][i * 16 + g], d1 = al_s[0][i * 16 + g + 8];
#pragma unroll
        for (int e = 0; e < 4; ++e)
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int at = ((w * 4 + e) * 16 + n * 8 + 2 * q) * 2;
                const float(&c)[4] = acc[e][n][i];
                *reinterpret_cast<uint32_t*>(sm + (i * 16 + g) * OP + at) = pack_bf16(__fdiv_rn(c[0], d0), __fdiv_rn(c[1], d0));
                *reinterpret_cast<uint32_t*>(sm + (i * 16 + g + 8) * OP + at) = pack_bf16(__fdiv_rn(c[2], d1), __fdiv_rn(c[3], d1));
            }
    }
    __syncthreads();
    float2 cs = make_float2(1.f, 1.f), sn = make_float2(0.f, 0.f);
    if (lane >= 16) {
        cs = gp<const float2>(a.cos)[pos * 16 + lane - 16];
        sn = gp<const float2>(a.sin)[pos * 16 + lane - 16];
    }
    constexpr int AT = 4;   // items a warp takes together, so that one's shuffles fill the other's latency
#pragma unroll 1
    for (int i0 = 0; i0 < 16; i0 += AT) {
        float y[AT][4], su[AT][4];
        int64_t to[AT];
#pragma unroll
        for (int t = 0; t < AT; ++t) {
            const int i = (i0 + t) * 8 + w, hh = i >> 2, pt = i & 3, head = h0 + hh, at = pt * 32 + lane;
            const uint2 u = reinterpret_cast<const uint2*>(sm + hh * OP)[at], z = gp<const uint2>(a.suh)[(int64_t)head * 128 + at];
            float(&v)[4] = y[t];
            v[0] = lo_bf16(u.x); v[1] = hi_bf16(u.x); v[2] = lo_bf16(u.y); v[3] = hi_bf16(u.y);
            su[t][0] = lo_f16(z.x); su[t][1] = hi_f16(z.x); su[t][2] = lo_f16(z.y); su[t][3] = hi_f16(z.y);
            if (pt == 3 && lane >= 16) {   // aux_rope.hip's inverse: re = fma(e, c, o s), im = fma(o, c, -(e s))
                const float re0 = fmaf(v[0], cs.x, v[1] * sn.x), im0 = fmaf(v[1], cs.x, -(v[0] * sn.x));
                const float re1 = fmaf(v[2], cs.y, v[3] * sn.y), im1 = fmaf(v[3], cs.y, -(v[2] * sn.y));
                v[0] = bf16_rn(re0); v[1] = bf16_rn(im0); v[2] = bf16_rn(re1); v[3] = bf16_rn(im1);
            }
            if (a.out) gp<uint2>(a.out)[((int64_t)r * a.heads + head) * 128 + at] = make_uint2(pack_bf16(v[0], v[1]), pack_bf16(v[2], v[3]));
            to[t] = (((int64_t)(head / 8) * a.rows + r) * 8 + head % 8) * 128 + at;
        }
#pragma unroll
        for (int t = 0; t < AT; ++t) rot128(y[t], su[t], lane);
#pragma unroll
        for (int t = 0; t < AT; ++t) gp<uint2>(a.xh)[to[t]] = make_uint2(pack_f16(y[t][0], y[t][1]), pack_f16(y[t][2], y[t][3]));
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
        k[e] = gp<const float4>(a.kv)[(int64_t)row * 128 + at];
        s[e] = gp<const float4>(a.gate)[(int64_t)row * 128 + at];
        if (row >= a.rows - a.raw_rows) {
            const int64_t slot = (a.start + row) % a.raw_rows;
            gp<float4>(a.raw_kv)[slot * 128 + at] = k[e];
            gp<float4>(a.raw_gate)[slot * 128 + at] = s[e];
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
    gp<uint2>(a.lat)[(int64_t)pair * 128 + at] = make_uint2(pack_bf16(x[0], x[1]), pack_bf16(x[2], x[3]));
}

/* The part's last ring_size window rows into the slot's ring, four rows a block */
extern "C" __global__ __launch_bounds__(TF_DS_CARD_FILL_BLOCK) void tf_ds_card_fill_ring(const __grid_constant__ tf_ds_card_fill_ring_args a) {
    const int n = min(a.rows, a.ring_size), i = blockIdx.x * 4 + (threadIdx.x >> 6), at = threadIdx.x & 63, row = a.rows - n + i;
    if (i >= n - (TF_DS_CARD_FILL_BREAK == 10 ? 1 : 0)) return;
    gp<uint4>(a.ring)[(a.start + row) % a.ring_size * 64 + at] = gp<const uint4>(a.win)[(int64_t)row * 64 + at];
}
