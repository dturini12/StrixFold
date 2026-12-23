/* Test-only raw-bf16 decoder probe (M3, cx3). NOT registered, never loaded by the engine.
 *
 * Includes the decode kernel source by a relative path and runs the SAME decode functions both
 * production symbols use:
 *   - tf_ds_dec_probe_dense mirrors the dense kernel's shared-staging `stage()` path: one thread
 *     per 16-byte quarter (sq 0..3), 16 code bytes + the two quarter scale bytes, two decode16
 *     calls (low nibbles -> dims 16*sq..+15, high nibbles -> dims 64+16*sq..+15).
 *   - tf_ds_dec_probe_cand mirrors the candidate kernel's register path: one thread per pair
 *     builds RegKeySource from 64 code bytes + 4 scale bytes and calls RegKeySource::get(ks)
 *     for ks 0..7 (which calls decode16 with quarter ks&3, scale s[ks>>1], high = ks>=4).
 * Both write raw bf16 words (uint16) for all 16 E2M1 codes x 256 E8M0 scale bytes, 128 words
 * per pair: pair p = code*256 + scale; codes[p] has `code` in the low nibble and `(code+1)&15`
 * in the high nibble of every byte (both nibbles and every byte/quarter position); all four
 * scale bytes are `scale`.  t_hipdecode.py `decoder_probe_expected` gives the deployed rule
 * bit pattern and compares both outputs bitwise.
 *
 * Build offline (lead, builder container; kit flags, gfx1151):
 *   hipcc --offload-arch=gfx1151 --offload-device-only --no-gpu-bundle-output -O3 -std=c++20 \
 *         -fno-gpu-rdc -mno-wavefrontsize64 -ffp-contract=off -fno-fast-math \
 *         -fdenormal-fp-math=ieee -D__HIP_PLATFORM_AMD__ -I<kernel dir> \
 *         dec_probe.hip -o dec_probe.hsaco
 * ABI: (const uint8_t* codes, const uint8_t* scales, uint16_t* out, int npairs); dense grid
 * ceil(4*npairs/256), cand grid ceil(npairs/256), block 256.  Output buffer npairs*128 uint16.
 */
#include "../../../zig/kernels/hip/dsv41/aux_index_dec.hip"

extern "C" __global__ void tf_ds_dec_probe_dense(const uint8_t* codes, const uint8_t* scales,
                                                 uint16_t* out, int npairs) {
    const int gid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int p = gid >> 2;
    const int sq = gid & 3;
    if (p >= npairs) return;
    const uint8_t* cp = codes + (int64_t)p * (ID / 2) + sq * 16;
    const uint32_t cw[4] = {
        (uint32_t)cp[0] | ((uint32_t)cp[1] << 8) | ((uint32_t)cp[2] << 16) | ((uint32_t)cp[3] << 24),
        (uint32_t)cp[4] | ((uint32_t)cp[5] << 8) | ((uint32_t)cp[6] << 16) | ((uint32_t)cp[7] << 24),
        (uint32_t)cp[8] | ((uint32_t)cp[9] << 8) | ((uint32_t)cp[10] << 16) | ((uint32_t)cp[11] << 24),
        (uint32_t)cp[12] | ((uint32_t)cp[13] << 8) | ((uint32_t)cp[14] << 16) | ((uint32_t)cp[15] << 24),
    };
    const uint8_t* sp = scales + (int64_t)p * (ID / 32);
    const uint32_t el = sp[sq >> 1];
    const uint32_t eh = sp[2 + (sq >> 1)];
    uint32_t lo[8], hiw[8];
    decode16(cw, el, false, lo);
    decode16(cw, eh, true, hiw);
    uint16_t* dl = out + (int64_t)p * ID + 16 * sq;
    uint16_t* dh = out + (int64_t)p * ID + 64 + 16 * sq;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        dl[2 * w] = (uint16_t)lo[w];
        dl[2 * w + 1] = (uint16_t)(lo[w] >> 16);
        dh[2 * w] = (uint16_t)hiw[w];
        dh[2 * w + 1] = (uint16_t)(hiw[w] >> 16);
    }
}

extern "C" __global__ void tf_ds_dec_probe_cand(const uint8_t* codes, const uint8_t* scales,
                                                uint16_t* out, int npairs) {
    const int p = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (p >= npairs) return;
    const uint8_t* cp = codes + (int64_t)p * (ID / 2);
    const uint8_t* sp = scales + (int64_t)p * (ID / 32);
    RegKeySource ksrc;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint8_t* qp = cp + 16 * q;
        ksrc.c[q] = tf_u32x4{
            (uint32_t)qp[0] | ((uint32_t)qp[1] << 8) | ((uint32_t)qp[2] << 16) | ((uint32_t)qp[3] << 24),
            (uint32_t)qp[4] | ((uint32_t)qp[5] << 8) | ((uint32_t)qp[6] << 16) | ((uint32_t)qp[7] << 24),
            (uint32_t)qp[8] | ((uint32_t)qp[9] << 8) | ((uint32_t)qp[10] << 16) | ((uint32_t)qp[11] << 24),
            (uint32_t)qp[12] | ((uint32_t)qp[13] << 8) | ((uint32_t)qp[14] << 16) | ((uint32_t)qp[15] << 24),
        };
        ksrc.s[q] = sp[q];
    }
    uint16_t* dst = out + (int64_t)p * ID;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const tf_bf16x16 v = ksrc.get(ks);
        uint32_t w[8];
        __builtin_memcpy(w, &v, 32);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dst[ks * 16 + 2 * i] = (uint16_t)w[i];
            dst[ks * 16 + 2 * i + 1] = (uint16_t)(w[i] >> 16);
        }
    }
}
