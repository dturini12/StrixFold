/* DeepSeek-V4.1 on one CUDA card: the decode round's sparse-attention index (index.cu). Argument structs and launch geometry.
 * Every pointer is a device address; every struct is passed by value; no kernel needs scratch beyond what is named here.
 *
 * A round's index layer li (nb = bucket / ratio keys a row at most, vis[r] of them visible, k = 512, pool = 2048 blocks of 8):
 *   nb <= 512, li != 20    tf_ds_card_iota_vis                          (needs no q, no scores)
 *   li < 20                index_score,                 index_select
 *   li == 20               index_score with bmax,       index_select with pool (top-k and the candidate pool in one launch)
 *   li > 20, nb >  16384   index_cand on 20's pool,     index_select with cblk
 *   li > 20, nb <= 16384   index_score,                 index_select    (the pool holds every visible block: no mask)
 * One card holds all keys and scores every row: there is no split by rows or keys, no exchange, no merge, no int64 keys. */
#ifndef TF_DS_CARD_INDEX_ABI_H
#define TF_DS_CARD_INDEX_ABI_H
#include <stdint.h>

#define TF_DS_CARD_INDEX_TILE 64     /* keys a tile (tmax) */
#define TF_DS_CARD_INDEX_CB 8        /* keys a candidate block (bmax, cblk) */
#define TF_DS_CARD_INDEX_K 512       /* ids a row */
#define TF_DS_CARD_INDEX_POOL 2048   /* blocks of the candidate pool */
#define TF_DS_CARD_INDEX_N_MAX 2097152 /* keys a row at most */
#define TF_DS_CARD_INDEX_RB 8        /* rows a block at most */

/* tf_ds_card_index_score_t4 / _t2 (blocks of 256 / 128 threads) and tf_ds_card_index_cand (the same struct). nt = ceil(n / 64); the row strides are whole
 * tiles: score and cand slots ld = 64 nt, bmax 8 nt, tmax nt rounded up to 4; score, tmax and bmax are 16-byte aligned.
 *   q     bf16 [rows, 32, 128]: fp4_qd's output (E2M1 values times a power of two per 32 elements); 16-byte aligned. Every
 *         scale from fp4_qd's least, 2^-126, is exact, up to blocks whose largest value is below 2^109; larger ones set err
 *   k,ks  FP4 codes u8 [pool, 64] (byte j: element j low, j + 64 high), E8M0 scales u8 [pool, 4]
 *   w     bf16 [rows, 32]
 *   vis   int64 [rows]; base int64 [rows], each row's first pool row (0: base 0 for every row)
 *   out   fp32 [rows, 64 nt] scores; cand: [rows, 16384], slot j = key cblk[r][j / 8] * 8 + j % 8
 *   tmax  int32 [rows, (nt + 3) & ~3]; cand: not used
 *   bmax  int32 [rows, 8 nt] or 0; cand: not used. Both are a tile's / block's largest score as its ordered bits
 *         (x < 0 ? x ^ 0x7fffffff : x, -0 as +0): signed integer order = score order.
 *         The tmax entries after a row's last visible tile, up to a multiple of 4, are INT32_MIN
 *   cblk  cand only: int32 [rows, 2048] block ids, -1 none (index_select's pool)
 *   err   int32 [1] or 0: set to 1 (an atomic or) when a row's q is no fp4_qd output (its scores are then meaningless); never cleared
 * Written: scores of keys below vis[r]; other slots of a tile that holds one are -inf; nothing else (index_select reads no more). */
typedef struct {
    uint64_t q, k, ks, w, vis, base, out, tmax, bmax, cblk, err;
    int32_t rows, n, rb, pad0;
} tf_ds_card_index_args; /* 104 B */

/* tf_ds_card_index_select: a row a block of 1024 threads. The scores of visible keys must be finite: the newest block is pinned
 * to +inf, as aux.hip's block_max does, so 2048 earlier blocks at +inf would push it out here as there.
 *   score, tmax, bmax, vis   as index_score left them (the same n)
 *   cblk  0, or int32 [rows, 2048]: score is index_cand's [rows, 16384]
 *   out   int64 [rows, k]: the k best visible keys' columns (ties to the lower column), ascending, then -1
 *   pool  0, or int32 [rows, 2048] (needs bmax): the 2048 best blocks of 8 (the newest visible key's block always one of them,
 *         ties to the lower block), ascending, -1 for none */
typedef struct {
    uint64_t score, tmax, bmax, vis, cblk, out, pool;
    int32_t rows, n, k, pad0;
} tf_ds_card_index_select_args; /* 72 B */

#if defined(__cplusplus)
static_assert(sizeof(tf_ds_card_index_args) == 104 && sizeof(tf_ds_card_index_select_args) == 72, "index args");
#endif

/* Launch geometry. sms = the card's SM count (68 on a 3080, 128 on a 4090); any grid x >= 1 gives the same bits.
 *   score_t2  block 128: grid (min(2 * sms, ceil(n / 256)), ceil(rows / rb), 1), rb 1..4: the one to use, with
 *             rb = 1 for n <= 16384, 2 for n <= 65536, else 4 (the fastest measured)
 *   score_t4  block 256: grid (min(sms, ceil(n / 512)), ceil(rows / rb), 1), rb 1..8: the same bits, faster only from 8 rows
 *   cand      block 128: grid (64, rows, 1); rb is not read
 *   select, block 1024: grid (pool ? 2 * rows : rows, 1, 1)
 *   iota_vis(const int64_t* vis, int64_t* out, int nb), block 256: grid (ceil(nb / 256), rows, 1)
 *   bf16_scale(const float* in, bf16* out, uint64_t count, float s), block 256: grid (ceil(count / 256), 1, 1)
 *   index_wts(const bf16* x, int64_t xs, const fp16* w, bf16* out, float scale), block 256: grid (rows, 4, 1): the head weights
 *             w[r, h] = x[r, 5120] . w[h, 5120], to bf16, times scale, to bf16; x and w 16-byte aligned, xs a multiple of 8
 * rb: rows a block scores (rows of one stream share the key loads: put them next to each other). */
#endif
