/* The card's side of the slab (link.cu): argument structs, launch geometry and one builder for each launch of a round.
 * Plain C, no CUDA types; device addresses are uint64_t, the slab's own places are offsets (dsv41_card_slab.h; the rules are in
 * families/dsv41/card/slab.zig). Every kernel takes its one struct by value.
 *
 *   tf_ds_card_poll      waits for a flag, then copies its data in:   RET -> the routed sum, ENGRAM -> a group's rows
 *   tf_ds_card_publish   copies out, then raises a flag:              PUB, TAPS, HEAD
 *   tf_ds_card_spans     a list of copies, no flag: the state's image and pool rows, either way. The host orders it: it waits for the
 *                        stream before it touches the staging buffer again
 *
 * Waits. A poll ends after wait_ns of %globaltimer from its own start, or when any writer's fault line is set (seen at the latest
 * TF_DS_CARD_POLL_TURNS loads of the flag later). Either way it writes the card's fault line, unless that is taken: TIMEOUT or
 * STOPPED, and the flag it had not got; and it sets the card's `failed` word (link state, below): every later poll and publish of
 * both streams returns at once and touches neither data nor flags, so a queued round runs out in its compute time. `failed` is
 * final, as the slab's faults are.
 *
 * Link state: TF_DS_CARD_LINK_STATE_BYTES on the card, one for both streams, zeroed when allocated. Two streams may expire at the
 * same time: the one that takes `failed` (an atomic in the card's own memory) writes the line. No atomic goes to the slab.
 *
 * A group's launches are on one stream. Two publishes of one group must not overlap (they share a counter). */
#ifndef TF_DS_CARD_LINK_H
#define TF_DS_CARD_LINK_H
#include <stdint.h>
#include <string.h>
#include "../../../dsv41_card_slab.h"

#define TF_DS_CARD_LINK_BLOCK 256    /* threads a block, every kernel here */
#define TF_DS_CARD_POLL_TURNS 64     /* loads of the flag between two looks at the fault lines */
#define TF_DS_CARD_WAIT_NS_MAX 600000000000ull /* a wait's limit at most: 10 min */
#define TF_DS_CARD_PUBLISH_CHUNK 131072 /* bytes a block of publish at most: a layer's x is one block */
#define TF_DS_CARD_SPANS_CHUNK 16384 /* bytes a block of spans */
#define TF_DS_CARD_SPANS_MAX 46      /* an image: 40 rings, 3 x 2 raw stores */

/* the state's shapes (slab.zig: ring_bytes, raw_bytes, image_bytes, pool_layers, pool_ratio, plane_row, piece_positions) */
#define TF_DS_CARD_RING_BYTES (144 * 512 * 2)
#define TF_DS_CARD_RAW_BYTES (64 * 512 * 4)
#define TF_DS_CARD_RAW_LAYERS 3  /* 2, 8, 14 */
#define TF_DS_CARD_POOL_LAYERS 4 /* 2, 8, 14 of ratio 2, 20 of ratio 1 */
#define TF_DS_CARD_POOL_PLANES 4 /* codes, scales, index keys, index scales */
#define TF_DS_CARD_IMAGE_BYTES (40 * TF_DS_CARD_RING_BYTES + 2 * TF_DS_CARD_RAW_LAYERS * TF_DS_CARD_RAW_BYTES)
#define TF_DS_CARD_PIECE_POSITIONS 8192

typedef struct {
    uint32_t failed;                   /* 0, 1 this card gave up, 2 it saw another writer's fault */
    uint32_t done[TF_DS_CARD_GROUPS];  /* blocks of a group's publish that have stored */
    uint32_t pad[13];
} tf_ds_card_link_state;
#define TF_DS_CARD_LINK_STATE_BYTES 64

typedef struct {
    uint64_t slab, state;  /* device addresses: the slab (4096-byte aligned), the link state */
    uint64_t dst;          /* on the card, 16-byte aligned */
    uint64_t wait_ns;      /* the slab head's */
    uint32_t src, bytes;   /* in the slab; both multiples of 16 */
    uint32_t flag, epoch;  /* the flag's offset; it is up when tf_ds_card_reached(flag, epoch) */
    uint32_t fault, pad0;  /* what an expiry writes: tf_ds_card_fault(TIMEOUT, at, group, layer); STOPPED in TIMEOUT's place after another's fault */
} tf_ds_card_poll_args; /* 56 B */

typedef struct {
    uint64_t src;          /* on the card, 4-byte aligned; 0 with bytes 0: no part */
    uint32_t dst, bytes;   /* in the slab; multiples of 4. All three of 16: copied by 16 */
} tf_ds_card_part;
typedef struct {
    uint64_t slab, state;
    tf_ds_card_part part[3];
    uint32_t flag, epoch;
    uint32_t group, pad0;
} tf_ds_card_publish_args; /* 80 B */

typedef struct {
    uint64_t dst, src;     /* device addresses (the slab's: slab + offset), 4-byte aligned */
    uint64_t bytes;        /* a multiple of 4; 0: skipped */
} tf_ds_card_span;
typedef struct {
    uint64_t n;
    tf_ds_card_span s[TF_DS_CARD_SPANS_MAX];
} tf_ds_card_spans_args; /* 1112 B */

#if defined(__cplusplus)
static_assert(sizeof(tf_ds_card_link_state) == TF_DS_CARD_LINK_STATE_BYTES && sizeof(tf_ds_card_poll_args) == 56 && sizeof(tf_ds_card_publish_args) == 80 &&
              sizeof(tf_ds_card_spans_args) == 1112, "link args");
static_assert(TF_DS_CARD_IMAGE_BYTES == 6684672 && TF_DS_CARD_IMAGE_BYTES <= TF_DS_CARD_STATE_STEP, "a slot's image fits a staging buffer");
#endif

/* launch geometry: grid.x */
#define TF_DS_CARD_POLL_GRID 1
TF_DS_CARD_SLAB_FN uint32_t tf_ds_card_publish_grid(const tf_ds_card_publish_args* a) {
    const uint32_t n = a->part[0].bytes > a->part[1].bytes ? a->part[0].bytes : a->part[1].bytes, m = n > a->part[2].bytes ? n : a->part[2].bytes;
    return m == 0 ? 1 : (m + TF_DS_CARD_PUBLISH_CHUNK - 1) / TF_DS_CARD_PUBLISH_CHUNK;
}
TF_DS_CARD_SLAB_FN uint32_t tf_ds_card_spans_grid(const tf_ds_card_spans_args* a) { /* 0: nothing to copy, no launch */
    uint32_t i, g = 0;
    for (i = 0; i < a->n; ++i) g += (uint32_t)((a->s[i].bytes + TF_DS_CARD_SPANS_CHUNK - 1) / TF_DS_CARD_SPANS_CHUNK);
    return g;
}

/* 1 when the limits above hold, else 0: do not launch */
TF_DS_CARD_SLAB_FN int tf_ds_card_link_flag_ok(uint32_t flag) {
    return flag >= TF_DS_CARD_PUB_OFF && flag < TF_DS_CARD_ENGRAMF_OFF + TF_DS_CARD_FLAG_GROUP && flag % TF_DS_CARD_FLAG_STEP == 0;
}
TF_DS_CARD_SLAB_FN int tf_ds_card_link_range_ok(uint32_t off, uint32_t bytes) { /* data, never a flag, a fault line or the descriptor */
    return off >= TF_DS_CARD_X_OFF && off <= TF_DS_CARD_SLAB_BYTES && bytes <= TF_DS_CARD_SLAB_BYTES - off;
}
TF_DS_CARD_SLAB_FN int tf_ds_card_poll_ok(const tf_ds_card_poll_args* a) {
    return a->slab && a->slab % 4096 == 0 && a->state && a->state % 4 == 0 && a->dst && a->dst % 16 == 0 && a->src % 16 == 0 && a->bytes && a->bytes % 16 == 0 &&
           tf_ds_card_link_range_ok(a->src, a->bytes) && tf_ds_card_link_flag_ok(a->flag) && (a->fault & 255) == TF_DS_CARD_WHY_TIMEOUT &&
           a->wait_ns && a->wait_ns <= TF_DS_CARD_WAIT_NS_MAX;
}
TF_DS_CARD_SLAB_FN int tf_ds_card_publish_ok(const tf_ds_card_publish_args* a) {
    int i;
    for (i = 0; i < 3; ++i) {
        const tf_ds_card_part* p = &a->part[i];
        if (p->bytes && (!p->src || p->src % 4 || p->dst % 4 || p->bytes % 4 || !tf_ds_card_link_range_ok(p->dst, p->bytes))) return 0;
    }
    return a->slab && a->slab % 4096 == 0 && a->state && a->state % 4 == 0 && a->part[0].bytes && a->group < TF_DS_CARD_GROUPS && tf_ds_card_link_flag_ok(a->flag);
}
TF_DS_CARD_SLAB_FN int tf_ds_card_spans_ok(const tf_ds_card_spans_args* a) {
    uint32_t i;
    if (a->n > TF_DS_CARD_SPANS_MAX) return 0;
    for (i = 0; i < a->n; ++i)
        if (a->s[i].bytes && (!a->s[i].dst || !a->s[i].src || (a->s[i].dst | a->s[i].src | a->s[i].bytes) % 4)) return 0;
    return 1;
}

/* ---- a round's launches. R: the group's rows; start: its first row in the round; g, l: group and layer ---- */

/* the routed sum of layer l: dst fp32 [R, 5120] */
TF_DS_CARD_SLAB_FN tf_ds_card_poll_args tf_ds_card_poll_sum(uint64_t slab, uint64_t state, uint64_t wait_ns, uint32_t epoch, uint32_t g, uint32_t l, uint32_t R, uint64_t dst) {
    tf_ds_card_poll_args a;
    memset(&a, 0, sizeof a);
    a.slab = slab; a.state = state; a.dst = dst; a.wait_ns = wait_ns; a.epoch = epoch;
    a.src = TF_DS_CARD_SUM_OFF + g * TF_DS_CARD_P_STEP; a.bytes = R * TF_DS_CARD_D * 4;
    a.flag = (uint32_t)tf_ds_card_flag_at(TF_DS_CARD_RET_OFF, g, l);
    a.fault = tf_ds_card_fault(TF_DS_CARD_WHY_TIMEOUT, TF_DS_CARD_AT_RET, g, l);
    return a;
}
/* the rows of Engram layer j (0, 1; layer l of the model): dst bf16 [R, 6144] */
TF_DS_CARD_SLAB_FN tf_ds_card_poll_args tf_ds_card_poll_engram(uint64_t slab, uint64_t state, uint64_t wait_ns, uint32_t epoch, uint32_t g, uint32_t l, uint32_t j, uint32_t start, uint32_t R, uint64_t dst) {
    tf_ds_card_poll_args a;
    memset(&a, 0, sizeof a);
    a.slab = slab; a.state = state; a.dst = dst; a.wait_ns = wait_ns; a.epoch = epoch;
    a.src = TF_DS_CARD_ENGRAM_OFF + j * TF_DS_CARD_ENGRAM_STEP + start * TF_DS_CARD_ENGRAM_K * 2; a.bytes = R * TF_DS_CARD_ENGRAM_K * 2;
    a.flag = (uint32_t)tf_ds_card_flag_at(TF_DS_CARD_ENGRAMF_OFF, 0, j);
    a.fault = tf_ds_card_fault(TF_DS_CARD_WHY_TIMEOUT, TF_DS_CARD_AT_ENGRAM, g, l);
    return a;
}
/* layer l's router input and choice: x bf16 [R, 5120], pick int32 and wts fp32 [R, 6] */
TF_DS_CARD_SLAB_FN tf_ds_card_publish_args tf_ds_card_publish_x(uint64_t slab, uint64_t state, uint32_t epoch, uint32_t g, uint32_t l, uint32_t R, uint64_t x, uint64_t pick, uint64_t wts) {
    tf_ds_card_publish_args a;
    const uint32_t o = g * TF_DS_CARD_X_STEP;
    memset(&a, 0, sizeof a);
    a.slab = slab; a.state = state; a.epoch = epoch; a.group = g;
    a.flag = (uint32_t)tf_ds_card_flag_at(TF_DS_CARD_PUB_OFF, g, l);
    a.part[0].src = x; a.part[0].dst = TF_DS_CARD_X_OFF + o; a.part[0].bytes = R * TF_DS_CARD_D * 2;
    a.part[1].src = pick; a.part[1].dst = TF_DS_CARD_PICK_OFF + o; a.part[1].bytes = R * TF_DS_CARD_SLOTS * 4;
    a.part[2].src = wts; a.part[2].dst = TF_DS_CARD_WTS_OFF + o; a.part[2].bytes = R * TF_DS_CARD_SLOTS * 4;
    return a;
}
/* the group's taps: bf16 [R, 3, 5120] */
TF_DS_CARD_SLAB_FN tf_ds_card_publish_args tf_ds_card_publish_taps(uint64_t slab, uint64_t state, uint32_t epoch, uint32_t g, uint32_t start, uint32_t R, uint64_t taps) {
    tf_ds_card_publish_args a;
    const uint32_t row = TF_DS_CARD_TAPS * TF_DS_CARD_D * 2;
    memset(&a, 0, sizeof a);
    a.slab = slab; a.state = state; a.epoch = epoch; a.group = g;
    a.flag = (uint32_t)tf_ds_card_flag_at(TF_DS_CARD_TAPSF_OFF, g, 0);
    a.part[0].src = taps; a.part[0].dst = TF_DS_CARD_TAPS_OFF + start * row; a.part[0].bytes = R * row;
    return a;
}
/* the group's head output by the descriptor's head: 0 logits fp32 [R, 129280], 1 tokens u32 [R], 3 candidates [R, 528 B] */
TF_DS_CARD_SLAB_FN tf_ds_card_publish_args tf_ds_card_publish_head(uint64_t slab, uint64_t state, uint32_t epoch, uint32_t g, uint32_t start, uint32_t R, uint32_t head, uint64_t out) {
    tf_ds_card_publish_args a;
    const uint32_t row = head == 0 ? TF_DS_CARD_VOCAB * 4 : head == 1 ? 4 : TF_DS_CARD_CAND_STRIDE;
    memset(&a, 0, sizeof a);
    a.slab = slab; a.state = state; a.epoch = epoch; a.group = g;
    a.flag = (uint32_t)tf_ds_card_flag_at(TF_DS_CARD_HEADF_OFF, g, 0);
    a.part[0].src = out; a.part[0].bytes = R * row;
    a.part[0].dst = (head == 0 ? TF_DS_CARD_LOGITS_OFF : head == 1 ? TF_DS_CARD_TOK_OFF : TF_DS_CARD_CAND_OFF) + start * row;
    return a;
}

/* ---- the state. buf: staging buffer 0 or 1; to_card: 1 staging -> card, 0 card -> staging ---- */

TF_DS_CARD_SLAB_FN void tf_ds_card_spans_put(tf_ds_card_spans_args* a, int to_card, uint64_t card, uint64_t staging, uint64_t bytes) {
    tf_ds_card_span* s = &a->s[a->n++];
    s->dst = to_card ? card : staging; s->src = to_card ? staging : card; s->bytes = bytes;
}
/* a slot's image in Model.snapCopy's order. ring[40]: each layer's ring store; raw[6]: raw kv, raw score of layers 2, 8, 14
 * (addresses of slot 0) */
TF_DS_CARD_SLAB_FN tf_ds_card_spans_args tf_ds_card_spans_image(uint64_t slab, uint32_t buf, int to_card, uint32_t slot, const uint64_t* ring, const uint64_t* raw) {
    tf_ds_card_spans_args a;
    uint64_t at = slab + TF_DS_CARD_STATE_OFF + (uint64_t)buf * TF_DS_CARD_STATE_STEP;
    int i;
    memset(&a, 0, sizeof a);
    for (i = 0; i < 40; ++i, at += TF_DS_CARD_RING_BYTES) tf_ds_card_spans_put(&a, to_card, ring[i] + (uint64_t)slot * TF_DS_CARD_RING_BYTES, at, TF_DS_CARD_RING_BYTES);
    for (i = 0; i < 2 * TF_DS_CARD_RAW_LAYERS; ++i, at += TF_DS_CARD_RAW_BYTES) tf_ds_card_spans_put(&a, to_card, raw[i] + (uint64_t)slot * TF_DS_CARD_RAW_BYTES, at, TF_DS_CARD_RAW_BYTES);
    return a;
}
/* the pool rows of positions [from, to) of the extent at base, as slab.poolSpans lays them out. plane[16]: codes, scales, index
 * keys, index scales of layer 2, then of 8, 14, 20 (row 0). n = 0 (tf_ds_card_spans_grid 0): base or from odd, to < from, or
 * more than TF_DS_CARD_PIECE_POSITIONS */
TF_DS_CARD_SLAB_FN tf_ds_card_spans_args tf_ds_card_spans_pool(uint64_t slab, uint32_t buf, int to_card, uint64_t base, uint64_t from, uint64_t to, const uint64_t* plane) {
    tf_ds_card_spans_args a;
    uint64_t at = slab + TF_DS_CARD_STATE_OFF + (uint64_t)buf * TF_DS_CARD_STATE_STEP;
    int i, j;
    memset(&a, 0, sizeof a);
    if (base % 2 || from % 2 || to < from || to - from > TF_DS_CARD_PIECE_POSITIONS) return a;
    for (i = 0; i < TF_DS_CARD_POOL_LAYERS; ++i)
        for (j = 0; j < TF_DS_CARD_POOL_PLANES; ++j) {
            const uint64_t ratio = i < 3 ? 2 : 1, row = j == 0 ? 256 : j == 1 ? 32 : j == 2 ? 64 : 4, n = to / ratio - from / ratio;
            tf_ds_card_spans_put(&a, to_card, plane[i * TF_DS_CARD_POOL_PLANES + j] + (base + from) / ratio * row, at, n * row);
            at += n * row;
        }
    return a;
}
#endif
