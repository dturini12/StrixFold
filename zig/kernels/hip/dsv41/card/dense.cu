/* The dense EXL3 linears of a decode round on the card (dense.h: what each kernel takes and how it is launched).
 * Flags: -O3 --fmad=false --ftz=false (zig/build/cuda.zig torch_ops); sm_80 or newer. */
#include "dense.cuh"

/* Every layer's input rows rotated: xh = ((x * suh) H) / sqrt(128) in fp16; a warp a (layer, row, 128 columns). */
extern "C" __global__ void __launch_bounds__(128) tf_ds_card_rot_many(const __grid_constant__ tf_ds_exl3_rargs args) {
    using namespace tf_ds_card_dense;
    const int w = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    int li = 0;
#pragma unroll
    for (int q = 1; q < TF_DS_EXL3_GMAX; ++q)
        if (q < args.n && w >= args.l[q].first) li = q;
    const tf_ds_exl3_rlayer& L = args.l[li];
    const int nblk = L.K >> 7, local = w - L.first;
    if (local >= args.M * nblk) return;
    const int row = local / nblk, k = local % nblk * 128 + 4 * lane;
    float v[4], s[4];
    load4(L.x, L.x_dtype, (size_t)row * L.ldx + k, v);
    load4(L.suh, F16, k, s);
    rot128_in(v, s, lane);
    store4(L.xh, F16, (size_t)row * L.K + k, v);
}

#define TF_DS_CARD_GLINEAR(K2)                                                                                        \
    extern "C" __global__ void __launch_bounds__(TF_DS_CARD_DENSE_BLOCK)                                              \
        tf_ds_card_glinear_k##K2(const __grid_constant__ tf_ds_exl3_gargs args) {                                     \
        tf_ds_card_dense::glinear_block<K2, false>(args, nullptr);                                                                    \
    }
TF_DS_CARD_GLINEAR(8)
TF_DS_CARD_GLINEAR(10)
TF_DS_CARD_GLINEAR(12)
TF_DS_CARD_GLINEAR(16)

#define TF_DS_CARD_GLINEAR_PAIR(K2)                                                                                   \
    extern "C" __global__ void __launch_bounds__(TF_DS_CARD_DENSE_BLOCK)                                              \
        tf_ds_card_glinear_pair_k##K2(const __grid_constant__ tf_ds_card_pair_args args, int* ctl) {                      \
        if (TF_DS_CARD_DENSE_BREAK == 5 && K2 == 12) return;                                                          \
        tf_ds_card_dense::glinear_block<K2, true>(args, ctl);                                                         \
    }
TF_DS_CARD_GLINEAR_PAIR(10)
TF_DS_CARD_GLINEAR_PAIR(12)
