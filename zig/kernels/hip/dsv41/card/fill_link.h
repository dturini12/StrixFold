/* The card's waits on the fill slab (fill_link.cu). Plain C, no CUDA types. The rules of the shared memory are in
 * families/dsv41/card/fill_slab.zig, the order of a chunk's launches in fill_card.zig.
 *
 *   tf_ds_card_fill_wait   one thread that waits for one flag. The data goes by the copy engine, after an event behind this launch.
 *
 * It ends when the flag is up, after wait_ns of %globaltimer from its own start, or when any writer's fault line is set (looked at
 * every TF_DS_CARD_FILL_WAIT_TURNS loads of the flag). Up: pass (unless 0) becomes the epoch. Else it writes the card's fault line,
 * unless that is taken (TIMEOUT, or STOPPED after another's fault), and `failed`, after which every later wait returns at once and
 * leaves its pass word alone. The flags the card raises are copies of pass words, so none goes up behind a wait that failed.
 * All waits are on one stream. */
#ifndef TF_DS_CARD_FILL_LINK_H
#define TF_DS_CARD_FILL_LINK_H
#include "../../../dsv41_card_fill_slab.h"

#define TF_DS_CARD_FILL_WAIT_TURNS 64

typedef struct {
    uint32_t failed;  /* 0, 1 a wait ended by its limit, 2 by another writer's fault */
    uint32_t err;     /* tf_ds_card_index_args' err */
    uint32_t barrier; /* written by the stream before a flag's copy */
    uint32_t pad0;
    uint32_t pass[TF_DS_FILL_PARTS][TF_DS_FILL_LAYERS + 1]; /* the epoch, when all that x of (part, layer) waited for has come */
    uint32_t pad1;
} tf_ds_card_fill_state;

typedef struct {
    uint64_t slab, state;  /* device addresses: the fill slab, a tf_ds_card_fill_state */
    uint64_t pass;         /* a word on the card, or 0 */
    uint64_t wait_ns;
    uint32_t flag, epoch;  /* the flag's offset in the slab */
    uint32_t fault, pad0;  /* what an expiry writes: tf_ds_card_fault(TIMEOUT, TF_DS_FILL_AT_*, part, layer) */
} tf_ds_card_fill_wait_args; /* 48 B */

#if defined(__cplusplus)
static_assert(sizeof(tf_ds_card_fill_state) == 272 && sizeof(tf_ds_card_fill_wait_args) == 48, "fill link args");
#endif

TF_DS_CARD_SLAB_FN int tf_ds_card_fill_wait_ok(const tf_ds_card_fill_wait_args* a) {
    return a->slab && a->slab % 4096 == 0 && a->state && a->state % 4 == 0 && a->pass % 4 == 0 && a->wait_ns && a->wait_ns <= 600000000000ull
        && a->flag >= TF_DS_FILL_XFF_OFF && a->flag < TF_DS_FILL_BACKF_OFF + TF_DS_CARD_FLAG_GROUP && a->flag % TF_DS_CARD_FLAG_STEP == 0
        && (a->fault & 255) == TF_DS_CARD_WHY_TIMEOUT;
}
#endif
