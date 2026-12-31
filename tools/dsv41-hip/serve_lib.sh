# serve_lib.sh: sourced by serve-rank0.sh, serve-rank1.sh and first_light.sh. Resolves serve.conf (or $TF_SERVE_CONF)
# for one rank on this box into SERVE_CMD (the argv) and SERVE_ENV (the whole environment the rank starts with:
# nothing else leaks in), checks the inputs, and writes the resolved form with identities (resolved.json).
# shellcheck shell=bash

SERVE_TOOLS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SERVE_CONF=${TF_SERVE_CONF:-$SERVE_TOOLS/serve.conf}

die() { echo "$(basename "$0"): $*" >&2; exit 1; }

# serve_load RANK: the config for RANK on this box (paths expanded with this box's $HOME and RANK).
serve_load() {
  RANK=$1
  [ -f "$SERVE_CONF" ] || die "no config $SERVE_CONF"
  # only the config sets them, never the shell that starts the rank
  unset CARD CARD_PREFILL CARD_LIB CARD_WEIGHTS CARD_CHECK CARD_PORT CARD_SEND_CPU CARD_RECV_CPU CARD_SEND_CPU2 CARD_RECV_CPU2 CARD_ENGINE_CPUS COLL_PROMPT_THREADS COLL_PROMPT_CPU FORCE FORCE_OUT FORCE_REF PREFILL_KL
  # shellcheck source=serve.conf
  source "$SERVE_CONF"
  DEPLOY_DIR_RAW=$DEPLOY_DIR  # unexpanded: another box's own $HOME (first_light.sh names rank 0's tools with it)
  local v
  # in this order: a path may name one expanded before it ($BUNDLE)
  for v in DEPLOY_DIR BUNDLE MODEL_DIR RANK_CACHE DS_KIT ENGRAM_DIR TOKEN_MAP RUN_ROOT; do eval "$v=\"${!v}\""; done
  PROMPT_DISK_GIB=${PROMPT_DISK_GIB:-0}
  [ -n "${PROMPT_DISK_DIR:-}" ] && eval "PROMPT_DISK_DIR=\"$PROMPT_DISK_DIR\""
  # the image settings serve.conf describes and TEST_FAULT (TF_DS_TEST_FAULT, recovery tests); empty when not set
  VISION_DIR=${VISION_DIR:-} VISION_BIAS_SHA256=${VISION_BIAS_SHA256:-} VISION_SUMS_SHA256=${VISION_SUMS_SHA256:-} TEST_FAULT=${TEST_FAULT:-} MAX_IMAGES=${MAX_IMAGES:-}
  [ -z "$MAX_IMAGES" ] || [[ $MAX_IMAGES =~ ^[1-9][0-9]*$ ]] || die "MAX_IMAGES must be an image count from 1 (empty: the server's 32), not $MAX_IMAGES"
  MAX_IMAGE_TOKENS=${MAX_IMAGE_TOKENS:-}
  [ -z "$MAX_IMAGE_TOKENS" ] ||
    { [[ $MAX_IMAGE_TOKENS =~ ^[1-9][0-9]{3,4}$ ]] && [ "$MAX_IMAGE_TOKENS" -ge 1024 ] && [ "$MAX_IMAGE_TOKENS" -le 65536 ]; } ||
    die "MAX_IMAGE_TOKENS must be an image token count from 1024 to 65536 (empty: the engine's 4096), not $MAX_IMAGE_TOKENS"
  [ -n "$VISION_DIR" ] && eval "VISION_DIR=\"$VISION_DIR\""
  EDIT=${EDIT:-} EDIT_SHA256=${EDIT_SHA256:-}
  [ -n "$EDIT" ] && eval "EDIT=\"$EDIT\""
  API_KEY_FILE=${API_KEY_FILE:-}
  [ -n "$API_KEY_FILE" ] && eval "API_KEY_FILE=\"$API_KEY_FILE\""
  # (the value is not printed: someone may have put the key itself here)
  case $API_KEY_FILE in ""|/*) ;; *) die "API_KEY_FILE must be the absolute path of a file with the keys in it, not a key or a relative path (value not shown)";; esac
  case $MODALITIES in text|text_image) ;; *) die "MODALITIES must be text or text_image, not $MODALITIES";; esac
  # both ranks, before any file is read: the value goes into the plan text (TF_DS_VISION_ID)
  if [ "$MODALITIES" = text_image ]; then
    [[ $VISION_SUMS_SHA256 =~ ^[0-9a-f]{64}$ ]] || die "rank $1: MODALITIES=text_image needs VISION_SUMS_SHA256, the sha256 of the tower sidecar's SHA256SUMS: on node0, sha256sum ${VISION_DIR:-<VISION_DIR>}/SHA256SUMS | cut -d' ' -f1 (the same value on both boxes; a new tower needs a new value)"
  fi
  BIN=$DEPLOY_DIR/native-hip/bin
  KIT=$DEPLOY_DIR/$KIT_SUBDIR
  [ "$PARALLEL" -ge 1 ] && [ "$PARALLEL" -le "$STREAMS" ] || die "PARALLEL $PARALLEL must be 1 .. STREAMS ($STREAMS)"
  local f size rows=
  for f in rope-plain-cos rope-plain-sin rope-compressed-cos rope-compressed-sin; do
    size=$(stat -L -c %s "$DS_KIT/$f.f32" 2>/dev/null) || die "no RoPE table $DS_KIT/$f.f32 (DS_KIT)"
    [ -z "$rows" ] || [ $((size / 128)) -lt "$rows" ] && rows=$((size / 128))
  done
  # the engine reads a stream's most positions (CONTEXT), a round's 48 rows and one (model.zig rope_rows), 128 B a row
  [ "$CONTEXT" -le $((rows - 49)) ] || die "CONTEXT $CONTEXT is past the RoPE tables' $rows rows (at most $((rows - 49)))"
  # POOL: the streams' shared pool (unset: CONTEXT, one stream may take it all); above CONTEXT, several long streams
  # share it while each request stays within CONTEXT (rank 0 TF_DS_POOL, rank 1 --pool; both ranks --context CONTEXT)
  POOL=${POOL:-$CONTEXT}
  [[ $POOL =~ ^[0-9]+$ ]] && [ "$POOL" -ge "$CONTEXT" ] || die "POOL $POOL must be a position count of at least CONTEXT ($CONTEXT)"
  # the transport: tcp (COLL_KIND host or proxy) or rdma (rdma_proxy.zig; kind rdma, one QP per pair: no stripes)
  TRANSPORT=${TRANSPORT:-tcp} RDMA_DEV0=${RDMA_DEV0:-} RDMA_DEV1=${RDMA_DEV1:-} RDMA_IFNAME=${RDMA_IFNAME:-} RDMA_GID=${RDMA_GID:-3}
  case $TRANSPORT in
    tcp) ;;
    rdma)
      COLL_KIND=rdma
      # one QP per pair (the default), or two rails: TP_STRIPE (rank 0's second-cable address),
      # COLL_PROXY_STRIPE_KIB > 0 (the split threshold) and RDMA_DEV0_2 / RDMA_DEV1_2 (the second devices) all set;
      # anything between is refused
      RDMA_DEV0_2=${RDMA_DEV0_2:-} RDMA_DEV1_2=${RDMA_DEV1_2:-} RDMA_RAILS=1
      if [ -n "$TP_STRIPE" ] || [ "${COLL_PROXY_STRIPE_KIB:-0}" != 0 ] || [ -n "$RDMA_DEV0_2$RDMA_DEV1_2" ]; then
        [ -n "$TP_STRIPE" ] || die "TRANSPORT=rdma: two rails need TP_STRIPE (rank 0's address on the second cable); with one rail it must be empty"
        [[ ${COLL_PROXY_STRIPE_KIB:-0} =~ ^[0-9]+$ ]] && [ "${COLL_PROXY_STRIPE_KIB:-0}" -gt 0 ] || die "TRANSPORT=rdma: two rails need COLL_PROXY_STRIPE_KIB > 0 (the split threshold); with one rail it must be empty or 0"
        [ -n "$RDMA_DEV0_2" ] && [ -n "$RDMA_DEV1_2" ] || die "TRANSPORT=rdma: two rails need RDMA_DEV0_2 and RDMA_DEV1_2 (the second device of each rank)"
        [ -n "$RDMA_DEV0" ] && [ -n "$RDMA_DEV1" ] || die "TRANSPORT=rdma: two rails need RDMA_DEV0 and RDMA_DEV1 as well (named, not found by RDMA_IFNAME)"
        [ "$RDMA_DEV0" != "$RDMA_DEV0_2" ] && [ "$RDMA_DEV1" != "$RDMA_DEV1_2" ] || die "TRANSPORT=rdma: the second rail's device must differ from the first's (one device per cable)"
        RDMA_RAILS=2
      fi
      if [ -n "$RDMA_DEV0$RDMA_DEV1" ]; then
        [ -n "$RDMA_DEV0" ] && [ -n "$RDMA_DEV1" ] || die "TRANSPORT=rdma: RDMA_DEV0 and RDMA_DEV1 come together (both or neither)"
      fi
      [[ $RDMA_GID =~ ^[0-9]+$ ]] && [ "$RDMA_GID" -le 255 ] || die "RDMA_GID must be a GID index 0..255, not $RDMA_GID";;
    *) die "TRANSPORT must be tcp or rdma, not $TRANSPORT";;
  esac
  case $COLL_KIND in host|proxy|rdma) ;; *) die "COLL_KIND must be host or proxy (over tcp), not $COLL_KIND";; esac
  [ "$GRAPHS" = 0 ] || [ "$COLL_KIND" = proxy ] || [ "$COLL_KIND" = rdma ] || die "GRAPHS=1 needs COLL_KIND=proxy or TRANSPORT=rdma (tcp_host is not capturable)"
  [ "$GRAPHS" = 0 ] || [ "$COLL_KIND" = host ] || [ $((ROUND_ROWS * 64640 * 4)) -le $((COLL_SLOT_KIB * 1024)) ] ||
    die "GRAPHS=1: the head gather at ROUND_ROWS=$ROUND_ROWS ($((ROUND_ROWS * 64640 * 4)) B) exceeds COLL_SLOT_KIB=$COLL_SLOT_KIB"
  # (a configuration written before these settings existed runs with them off)
  SPAWN_UNIT=${SPAWN_UNIT:-0}
  case $SPAWN_UNIT in 0|1) ;; *) die "SPAWN_UNIT must be 0 or 1, not $SPAWN_UNIT";; esac
  REPLAY_FLOOR=${REPLAY_FLOOR:-0} HC_SIDE=${HC_SIDE:-0} HC_INLINE=${HC_INLINE:-0} ENGRAM_AIO=${ENGRAM_AIO:-0} TOP_K_MAX=${TOP_K_MAX:-0} SEED_RANDOM=${SEED_RANDOM:-0}
  REPLY_STATES=${REPLY_STATES:-0}
  MARKOV_RACE_PARTS=${MARKOV_RACE_PARTS:-0}
  DRAFT_MARGIN=${DRAFT_MARGIN:-0}
  DRAFT_VOCAB=${DRAFT_VOCAB:-0} DRAFT_VOCAB_FILE=${DRAFT_VOCAB_FILE:-}
  DONE_TIMES=${DONE_TIMES:-0}
  SCHEMA_PROMPT=${SCHEMA_PROMPT:-0}
  L2_PREFETCH=${L2_PREFETCH:-0} LOOP_GUARD=${LOOP_GUARD:-1} DRAFT_TEMPERATURE=${DRAFT_TEMPERATURE:-0} LOG_TIME=${LOG_TIME:-0} HIPBLASLT=${HIPBLASLT:-0} ATTN_SIDE=${ATTN_SIDE:-1}
  [[ $DRAFT_TEMPERATURE =~ ^[0-9]+(\.[0-9]+)?$ ]] && awk -v t="$DRAFT_TEMPERATURE" 'BEGIN { exit !(t <= 100) }' \
    || die "DRAFT_TEMPERATURE must be a number from 0 (off) to 100, not $DRAFT_TEMPERATURE"
  DRAFT_BYPASS_AT=${DRAFT_BYPASS_AT:-0}
  [[ $DRAFT_BYPASS_AT =~ ^(0|[2-8])$ ]] || die "DRAFT_BYPASS_AT must be 0 or 2..8"
  # when a round copies (rank 0; unset or empty: as before, nothing exported)
  COPY_MATCH=${COPY_MATCH:-8}
  [[ $COPY_MATCH =~ ^([4-9]|[1-5][0-9]|6[0-4]|off)$ ]] || die "COPY_MATCH must be a whole number of tokens from 4 to 64, or off, not $COPY_MATCH"
  COPY_TAIL=${COPY_TAIL:-0}
  [[ $COPY_TAIL =~ ^[0-5]$ ]] || die "COPY_TAIL must be 0 to 5 copied rows, not $COPY_TAIL"
  # which drafts a round verifies (rank 0; unset, empty or 0: off, nothing exported)
  KEEP_DRAFTS=${KEEP_DRAFTS:-0}
  case $KEEP_DRAFTS in 0|1) ;; *) die "KEEP_DRAFTS must be 0 or 1, not $KEEP_DRAFTS";; esac
  RATE_BLEND=${RATE_BLEND:-0}
  case $RATE_BLEND in 0|1) ;; *) die "RATE_BLEND must be 0 or 1, not $RATE_BLEND";; esac
  FILL_SLICE_MS=${FILL_SLICE_MS:-0}
  [[ $FILL_SLICE_MS =~ ^[0-9]{1,6}$ ]] || die "FILL_SLICE_MS must be a whole number of ms up to 999999 (0: whole prompt passes)"
  [[ ${QUEUE_MAX:-} =~ ^([0-9]{1,6}|off)?$ ]] || die "QUEUE_MAX must be empty, a whole number of requests up to 999999, or off"
  [[ ${QUEUE_MIB:-} =~ ^([0-9]{1,7}|off)?$ ]] || die "QUEUE_MIB must be empty, a whole number of MiB up to 9999999, or off"
  [[ ${QUEUE_RETRY_S:-} =~ ^[0-9]{0,4}$ ]] || die "QUEUE_RETRY_S must be empty or a whole number of seconds up to 9999"
  FILL_CUT_IN=${FILL_CUT_IN:-0}
  [[ $FILL_CUT_IN =~ ^[0-9]{1,7}$ ]] || die "FILL_CUT_IN must be a whole number of prompt tokens up to 9999999 (0: no cut-ins)"
  FILL_ROUNDS=${FILL_ROUNDS:-1}
  FILL_ROUNDS_AUTO=${FILL_ROUNDS_AUTO:-0}
  FILL_ROUNDS_STREAM=${FILL_ROUNDS_STREAM:-2}
  [[ $FILL_ROUNDS =~ ^([1-9]|[1-5][0-9]|6[0-4])$ ]] || die "FILL_ROUNDS must be a whole number of decode rounds from 1 to 64 (1: a round a slice)"
  FILL_CUT_IN=$((10#$FILL_CUT_IN)) FILL_SLICE_MS=$((10#$FILL_SLICE_MS)) FILL_ROUNDS=$((10#$FILL_ROUNDS))
  [ "$FILL_CUT_IN" = 0 ] || [ "$FILL_SLICE_MS" != 0 ] || die "FILL_CUT_IN needs FILL_SLICE_MS above 0: a request cuts in between a prompt's slices"
  [ "$FILL_ROUNDS" = 1 ] || [ "$FILL_SLICE_MS" != 0 ] || die "FILL_ROUNDS above 1 needs FILL_SLICE_MS above 0: rounds run between a prompt's slices"
  [[ $FILL_ROUNDS_STREAM =~ ^[1-8]$ ]] || die "FILL_ROUNDS_STREAM must be 1..8, not $FILL_ROUNDS_STREAM"
  # the image keys (rank 0; unset, empty or 0: off, the engine and server as before; none enters the plan text)
  IMAGE_ROWS_CACHE_MIB=${IMAGE_ROWS_CACHE_MIB:-0} IMAGE_MEMO=${IMAGE_MEMO:-0} FILL_IMAGES=${FILL_IMAGES:-0} TOWER_SLICE_MS=${TOWER_SLICE_MS:-0}
  IMAGE_ROWS_BUDGET_MIB=${IMAGE_ROWS_BUDGET_MIB:-0}
  [[ $IMAGE_ROWS_CACHE_MIB =~ ^[0-9]{1,6}$ ]] || die "IMAGE_ROWS_CACHE_MIB must be a whole number of MiB up to 999999 (empty or 0: no rows cache), not $IMAGE_ROWS_CACHE_MIB"
  [[ $IMAGE_ROWS_BUDGET_MIB =~ ^[0-9]{1,6}$ ]] || die "IMAGE_ROWS_BUDGET_MIB must be a whole number of MiB up to 999999 (empty or 0: no budget), not $IMAGE_ROWS_BUDGET_MIB"
  [[ $IMAGE_MEMO =~ ^[0-9]{1,7}$ ]] || die "IMAGE_MEMO must be a whole number of pictures up to 9999999 (empty or 0: no memo), not $IMAGE_MEMO"
  [[ $TOWER_SLICE_MS =~ ^[0-9]{1,6}$ ]] || die "TOWER_SLICE_MS must be a whole number of ms up to 999999 (empty or 0: the tower runs free), not $TOWER_SLICE_MS"
  case $FILL_IMAGES in 0|1) ;; *) die "FILL_IMAGES must be 0 or 1 (empty: 0), not $FILL_IMAGES";; esac
  IMAGE_ROWS_CACHE_MIB=$((10#$IMAGE_ROWS_CACHE_MIB)) IMAGE_ROWS_BUDGET_MIB=$((10#$IMAGE_ROWS_BUDGET_MIB)) IMAGE_MEMO=$((10#$IMAGE_MEMO)) TOWER_SLICE_MS=$((10#$TOWER_SLICE_MS))
  [ "$FILL_IMAGES" = 0 ] || [ "$FILL_SLICE_MS" != 0 ] || die "FILL_IMAGES=1 needs FILL_SLICE_MS above 0: an image prompt reads in those slices"
  # the switch acts only on drafted TP2 shared rounds that can hold that many streams; elsewhere it is off
  if [ "$DRAFTS" != 1 ] || [ "$WORLD" != 2 ] || [ "$DRAFT_BYPASS_AT" -gt "$STREAMS" ]; then DRAFT_BYPASS_AT=0; fi
  for v in REPLAY_FLOOR HC_SIDE HC_INLINE ENGRAM_AIO SEED_RANDOM L2_PREFETCH LOOP_GUARD SCHEMA_PROMPT LOG_TIME HIPBLASLT ATTN_SIDE REPLY_STATES FILL_ROUNDS_AUTO MARKOV_RACE_PARTS DRAFT_MARGIN DONE_TIMES; do case ${!v} in 0|1) ;; *) die "$v must be 0 or 1, not ${!v}";; esac; done
  # the inline mixes leave no side work for HC_SIDE's stream (the engine refuses the pair too: Round.useSide)
  [ "$HC_INLINE" = 0 ] || [ "$HC_SIDE" = 0 ] || die "HC_INLINE=1 leaves the mixes no side work: HC_SIDE must be 0"
  # the states inside replies go where the prompt states go
  [ "$REPLY_STATES" = 0 ] || awk -v g="${PROMPT_CACHE_GIB:-0}" 'BEGIN { exit !(g > 0) }' ||
    die "REPLY_STATES=1 needs PROMPT_CACHE_GIB > 0 (the prompt cache holds the states)"
  HEAD_ARGMAX=${HEAD_ARGMAX:-}
  case "$HEAD_ARGMAX" in ""|0|1|check) ;; *) die "HEAD_ARGMAX must be empty, 0, 1, or check, not $HEAD_ARGMAX";; esac
  INDEX_TILE_SELECT=${INDEX_TILE_SELECT:-0}
  case "$INDEX_TILE_SELECT" in 0|1|check) ;; *) die "INDEX_TILE_SELECT must be 0, 1, or check, not $INDEX_TILE_SELECT";; esac
  DRAFT_PREFETCH=${DRAFT_PREFETCH:-0}
  case $DRAFT_PREFETCH in 0|1|2) ;; *) die "DRAFT_PREFETCH must be 0, 1 or 2, not $DRAFT_PREFETCH";; esac
  [ "$DRAFT_PREFETCH" = 0 ] || [ "$L2_PREFETCH" = 1 ] || die "DRAFT_PREFETCH=$DRAFT_PREFETCH needs L2_PREFETCH=1: it forks onto the rounds' prefetch stream"
  DRAFT_HEAD_ROWS=${DRAFT_HEAD_ROWS:-0}
  case "$DRAFT_HEAD_ROWS" in 0|1|check) ;; *) die "DRAFT_HEAD_ROWS must be 0, 1, or check, not $DRAFT_HEAD_ROWS";; esac
  [ "$DRAFT_HEAD_ROWS" != check ] || [ "$STREAMS" -le 8 ] || die "DRAFT_HEAD_ROWS=check takes at most 8 STREAMS, not $STREAMS"
  local size_ok=1 vocab_on=0
  if [[ $DRAFT_VOCAB =~ ^(0|[1-9][0-9]{3,4})(,(0|[1-9][0-9]{3,4})){0,15}$ ]]; then
    for v in ${DRAFT_VOCAB//,/ }; do
      [ "$v" = 0 ] && continue
      vocab_on=1
      { [ "$v" -ge 4096 ] && [ "$v" -le 65536 ] && [ $((v % 64)) = 0 ]; } || size_ok=0
    done
  else size_ok=0; fi
  [ "$size_ok" = 1 ] || die "DRAFT_VOCAB must be 0 or a token count from 4096 to 65536 by 64s (or a comma list of up to 16 of these, for a speed test), not $DRAFT_VOCAB"
  [ "$vocab_on" = 1 ] || DRAFT_VOCAB=0
  if [ "$DRAFT_VOCAB" != 0 ]; then
    [ -n "$DRAFT_VOCAB_FILE" ] || die "DRAFT_VOCAB=$DRAFT_VOCAB needs DRAFT_VOCAB_FILE (the token ids by frequency)"
    eval "DRAFT_VOCAB_FILE=\"$DRAFT_VOCAB_FILE\""
    # (the rank opens it from its run directory)
    [[ $DRAFT_VOCAB_FILE = /* ]] || die "DRAFT_VOCAB_FILE must be an absolute path, not $DRAFT_VOCAB_FILE"
    [ "${COLL_BULK:-}" != rdma_dmabuf ] || die "DRAFT_VOCAB=$DRAFT_VOCAB does not run with COLL_BULK=rdma_dmabuf (its load gathers into a buffer that transport has not registered)"
    [ -f "$DRAFT_VOCAB_FILE" ] || die "rank $RANK: missing DRAFT_VOCAB_FILE $DRAFT_VOCAB_FILE"
    [ "$DRAFT_HEAD_ROWS" != check ] || die "DRAFT_VOCAB=$DRAFT_VOCAB leaves DRAFT_HEAD_ROWS=check nothing to compare"
    [ "$DRAFTS" = 1 ] && [ "$WORLD" = 2 ] || die "DRAFT_VOCAB=$DRAFT_VOCAB needs DRAFTS=1 and WORLD=2"
  fi
  DRAFT_CONF=${DRAFT_CONF:-0}
  case "$DRAFT_CONF" in 0|1|check) ;; *) die "DRAFT_CONF must be 0, 1, or check, not $DRAFT_CONF";; esac
  COLL_FOLD_HCPRE2=${COLL_FOLD_HCPRE2:-}
  case "$COLL_FOLD_HCPRE2" in ""|0|1) ;; *) die "COLL_FOLD_HCPRE2 must be empty, 0 or 1, not $COLL_FOLD_HCPRE2";; esac
  ROUND_INDEX_ROWS=${ROUND_INDEX_ROWS:-}
  case "$ROUND_INDEX_ROWS" in ""|0|1|check) ;; *) die "ROUND_INDEX_ROWS must be empty, 0, 1, or check, not $ROUND_INDEX_ROWS";; esac
  INDEX_SPLIT_KEYS=${INDEX_SPLIT_KEYS:-0}
  case "$INDEX_SPLIT_KEYS" in 0|1|check) ;; *) die "INDEX_SPLIT_KEYS must be 0, 1, or check, not $INDEX_SPLIT_KEYS";; esac
  if [ "$INDEX_SPLIT_KEYS" != 0 ]; then
    case "$ROUND_INDEX_ROWS" in 1|check) ;; *) die "INDEX_SPLIT_KEYS=$INDEX_SPLIT_KEYS needs ROUND_INDEX_ROWS=1 (or check)";; esac
    [ "$WORLD" = 2 ] || die "INDEX_SPLIT_KEYS runs on the TP2 pair (WORLD=2), not WORLD=$WORLD"
    case ",${AUX:-hip}," in ,hip,|*,index,*) ;; *) die "INDEX_SPLIT_KEYS needs the HIP index kernels: AUX must be hip or list index, not $AUX";; esac
  fi
  COLL_FOLD_LATE=${COLL_FOLD_LATE:-0}
  [[ $COLL_FOLD_LATE =~ ^(0|[1-9][0-9]?)$ ]] && [ "$COLL_FOLD_LATE" -le 64 ] || die "COLL_FOLD_LATE must be 0 or a row count from 1 to 64, not $COLL_FOLD_LATE"
  if [ "$COLL_FOLD_LATE" != 0 ]; then
    [ "$HC_INLINE" = 1 ] || die "COLL_FOLD_LATE=$COLL_FOLD_LATE needs HC_INLINE=1"
    [ "$COLL_FOLD_HCPRE2" != 0 ] || die "COLL_FOLD_LATE=$COLL_FOLD_LATE needs COLL_FOLD_HCPRE2 empty or 1"
    case "${COLL_TIME:-}" in ""|0) ;; *) die "COLL_FOLD_LATE=$COLL_FOLD_LATE needs COLL_TIME empty or 0 (rank 0 alone would time its gathers, and a timed one is not folded)";; esac
    [ "$COLL_KIND" != host ] || die "COLL_FOLD_LATE=$COLL_FOLD_LATE needs COLL_KIND=proxy or TRANSPORT=rdma"
  fi
  INDEX_DEC=${INDEX_DEC:-0} INDEX_DEC_ROWS=${INDEX_DEC_ROWS:-4}
  case "$INDEX_DEC" in 0|1) ;; *) die "INDEX_DEC must be 0 or 1, not $INDEX_DEC";; esac
  [[ $INDEX_DEC_ROWS =~ ^([2-9]|1[0-6])$ ]] || die "INDEX_DEC_ROWS must be a whole number of rows from 2 to 16, not $INDEX_DEC_ROWS"
  ROUND_ENGRAM_ROWS=${ROUND_ENGRAM_ROWS:-}
  case "$ROUND_ENGRAM_ROWS" in ""|0|1|check) ;; *) die "ROUND_ENGRAM_ROWS must be empty, 0, 1, or check, not $ROUND_ENGRAM_ROWS";; esac
  PREFILL_INDEX_ROWS=${PREFILL_INDEX_ROWS:-}
  case "$PREFILL_INDEX_ROWS" in ""|0|1|check) ;; *) die "PREFILL_INDEX_ROWS must be empty, 0, 1, or check";; esac
  PREFILL_MOE_ATOMIC=${PREFILL_MOE_ATOMIC:-}
  case "$PREFILL_MOE_ATOMIC" in ""|0|1) ;; *) die "PREFILL_MOE_ATOMIC must be empty, 0 or 1";; esac
  PREFILL_GEMM_BATCH=${PREFILL_GEMM_BATCH:-}
  case "$PREFILL_GEMM_BATCH" in ""|0|1) ;; *) die "PREFILL_GEMM_BATCH must be empty, 0 or 1";; esac
  EXPERTS_FUSED=${EXPERTS_FUSED:-}
  case "$EXPERTS_FUSED" in ""|0|1) ;; *) die "EXPERTS_FUSED must be empty, 0, or 1, not $EXPERTS_FUSED";; esac
  EXPERTS_SPLIT_ROWS=${EXPERTS_SPLIT_ROWS:-0}
  [[ $EXPERTS_SPLIT_ROWS =~ ^(0|([0-9]|[1-5][0-9]|6[0-3]),([0-9]|[1-5][0-9]|6[0-3]))$ ]] ||
    die "EXPERTS_SPLIT_ROWS must be 0 or L,D, each a whole number of rows from 0 to 63, not $EXPERTS_SPLIT_ROWS"
  if [ "$EXPERTS_SPLIT_ROWS" = 0,0 ]; then EXPERTS_SPLIT_ROWS=0; fi # off, as the engine reads it
  [ "$EXPERTS_SPLIT_ROWS" = 0 ] || [ "$EXPERTS_FUSED" != 0 ] || die "EXPERTS_FUSED=0 splits the experts at every row count: EXPERTS_SPLIT_ROWS must be 0"
  [ "$EXPERTS_SPLIT_ROWS" = 0 ] || [ "$WORLD" = 2 ] || die "EXPERTS_SPLIT_ROWS runs on the TP2 pair (WORLD=2), not WORLD=$WORLD"
  DENSE_FUSE=${DENSE_FUSE:-0}
  case "$DENSE_FUSE" in 0|1|check) ;; *) die "DENSE_FUSE must be 0, 1, or check, not $DENSE_FUSE";; esac
  DENSE_KERNEL=${DENSE_KERNEL:-0}
  case "$DENSE_KERNEL" in 0|1) ;; *) die "DENSE_KERNEL must be 0 or 1, not $DENSE_KERNEL";; esac
  LOAD_RING=${LOAD_RING:-}
  case "$LOAD_RING" in ""|0|1) ;; *) die "LOAD_RING must be empty, 0 or 1, not $LOAD_RING";; esac
  [[ $TOP_K_MAX =~ ^[0-9]+$ ]] || die "TOP_K_MAX must be a whole number (0: off), not $TOP_K_MAX"
  ENGRAM_ROW_CACHE_MIB=${ENGRAM_ROW_CACHE_MIB:-0}
  [[ $ENGRAM_ROW_CACHE_MIB =~ ^[0-9]+$ ]] && [ "$ENGRAM_ROW_CACHE_MIB" -le 65536 ] ||
    die "ENGRAM_ROW_CACHE_MIB must be a whole number of MiB up to 65536 (empty or 0: none), not $ENGRAM_ROW_CACHE_MIB"
  ENGRAM_READAHEAD=${ENGRAM_READAHEAD:-0}
  case "$ENGRAM_READAHEAD" in 0|1) ;; *) die "ENGRAM_READAHEAD must be 0 or 1, not $ENGRAM_READAHEAD";; esac
  # the SSE keepalive (rank 0; unset, empty or 0: off, the server as before)
  [ -z "${SSE_KEEPALIVE:-}" ] || [[ $SSE_KEEPALIVE =~ ^[0-9]+$ ]] ||
    die "SSE_KEEPALIVE must be a whole number of seconds (0 or empty: off), not $SSE_KEEPALIVE"
  # sf-disk (off unless PROMPT_DISK_GIB > 0): it writes what the memory tier keeps, so that must be on
  [[ $PROMPT_DISK_GIB =~ ^[0-9]+(\.[0-9]+)?$ ]] || die "PROMPT_DISK_GIB must be a number of GiB (0: off), not $PROMPT_DISK_GIB"
  if serve_disk_on; then
    awk -v g="${PROMPT_CACHE_GIB:-0}" 'BEGIN { exit !(g > 0) }' || die "PROMPT_DISK_GIB=$PROMPT_DISK_GIB needs PROMPT_CACHE_GIB > 0 (the disk tier writes the kept states)"
    [ "$WORLD" = 2 ] || die "PROMPT_DISK_GIB: the disk tier runs on the TP2 pair (WORLD=2)"
    local k
    for k in PROMPT_DISK_FLOOR_GIB PROMPT_DISK_QUEUE_MIB PROMPT_DISK_MIN_TOKENS PROMPT_DISK_RATE_MIB; do
      [ -z "${!k:-}" ] || [[ ${!k} =~ ^[0-9]+$ ]] || die "$k must be a whole number, not ${!k}"
    done
  fi
  serve_card_load
  # a prompt's gathers on two threads, one a cable (after CARD, which chooses the engine's cores)
  COLL_PROMPT_THREADS=${COLL_PROMPT_THREADS:-1} COLL_PROMPT_CPU=${COLL_PROMPT_CPU:-23}
  case $COLL_PROMPT_THREADS in 1|2) ;; *) die "COLL_PROMPT_THREADS must be 1 or 2, not $COLL_PROMPT_THREADS";; esac
  if [ "$COLL_PROMPT_THREADS" = 2 ]; then
    [ -n "$TP_STRIPE" ] || die "COLL_PROMPT_THREADS=2 needs the second cable (TP_STRIPE)"
    [[ $COLL_PROMPT_CPU =~ ^(0|[1-9][0-9]{0,2})$ ]] || die "COLL_PROMPT_CPU must be a core number, not $COLL_PROMPT_CPU"
    [ -z "${ENGINE_CPUS:-}" ] || ! serve_cpu_in "$COLL_PROMPT_CPU" "$ENGINE_CPUS" || die "COLL_PROMPT_CPU $COLL_PROMPT_CPU is one of the engine's cores ($ENGINE_CPUS): that thread spins and needs a core of its own"
    for v in COLL_PROXY_CPU COLL_PROXY_CPU2 $([ "$CARD" = 0 ] || echo CARD_SEND_CPU CARD_RECV_CPU CARD_SEND_CPU2 CARD_RECV_CPU2); do
      [ "$COLL_PROMPT_CPU" != "${!v:-}" ] || die "COLL_PROMPT_CPU $COLL_PROMPT_CPU is $v's core"
    done
  fi
}

# serve_card_load: CARD=1 (decode rounds on an NVIDIA card beside rank 0's iGPU) with its other keys' defaults, and the
# settings that cannot run with it refused. CARD unset, empty or 0: nothing is exported, whatever the other keys say; only
# CARD_PREFILL=1 (prompt chunks' layers 0 to 19 on the card too) is refused without it.
serve_card_load() {
  CARD=${CARD:-0}
  case $CARD in 0|1) ;; *) die "CARD must be 0 or 1, not $CARD";; esac
  # CARD_CHECK=1: every round runs on the iGPUs too and the logits are compared: a test, never where people are served
  case ${CARD_CHECK:-} in ""|0) CARD_CHECK=;; 1) ;; *) die "CARD_CHECK must be 1 or empty, not $CARD_CHECK";; esac
  if [ -n "$CARD_CHECK" ]; then
    [ "$CARD" = 1 ] || die "CARD_CHECK=1 needs CARD=1"
    [ "$SERVE_PORT" != 8731 ] || die "CARD_CHECK is a test setting: refused on port $SERVE_PORT"
  fi
  CARD_PREFILL=${CARD_PREFILL:-0}
  case $CARD_PREFILL in 0|1) ;; *) die "CARD_PREFILL must be 0 or 1, not $CARD_PREFILL";; esac
  if [ "$CARD_PREFILL" = 1 ]; then
    [ "$CARD" = 1 ] || die "CARD_PREFILL=1 needs CARD=1"
    [ -z "$CARD_CHECK" ] || die "CARD_PREFILL=1 cannot run with CARD_CHECK"
    [ "${PREFILL_INDEX_ROWS:-}" != check ] || die "CARD_PREFILL=1 cannot run PREFILL_INDEX_ROWS=check (it checks the iGPUs' prompt chunks): set another value, or CARD_PREFILL=0"
    # the shared memory's size (card/fill_slab.zig max_rows)
    case ${PREFILL_CHUNK_ROWS:-} in ""|2048) ;; *) die "CARD_PREFILL=1 takes PREFILL_CHUNK_ROWS=2048 (or empty), not $PREFILL_CHUNK_ROWS";; esac
  fi
  # FORCE=FILE, a test (zig/src/families/dsv41/forced.zig): requests with one of FILE's prompts are answered with its text and
  # what each row's logits say goes to FORCE_OUT; FORCE_REF: the FORCE_OUT of the run this one is compared with
  FORCE=${FORCE:-} FORCE_OUT=${FORCE_OUT:-} FORCE_REF=${FORCE_REF:-}
  if [ -n "$FORCE$FORCE_OUT$FORCE_REF" ]; then
    [ "$SERVE_PORT" != 8731 ] || die "FORCE is a test setting: refused on port $SERVE_PORT"
    [ -n "$FORCE" ] && [ -n "$FORCE_OUT" ] || die "FORCE and FORCE_OUT go together"
    local f
    for f in FORCE FORCE_OUT FORCE_REF; do
      eval "$f=\"${!f}\""
      [ -z "${!f}" ] || [[ ${!f} = /* ]] || die "$f must be an absolute path, not ${!f}"
    done
    [ "$FORCE_REF" != "$FORCE_OUT" ] || die "FORCE_REF is FORCE_OUT, which the start empties"
  fi
  # PREFILL_KL=LIST, a test of how prompts are read (prefill_kl.zig, tools/dsv41-cuda/kl/pkl.py), on both ranks: FORCE's texts
  # are read once for every entry (-: as this server reads, N: nudged with seed N, the others: prefill_kl.zig),
  # each into its own file of FORCE_OUT, a comma list
  PREFILL_KL=${PREFILL_KL:-}
  if [ -n "$PREFILL_KL" ]; then
    [ "$SERVE_PORT" != 8731 ] || die "PREFILL_KL is a test setting: refused on port $SERVE_PORT"
    [[ $PREFILL_KL =~ ^([-h]|[0-9]{0,5}[eso][0-9]+(:[0-9]+){1,3}|[0-9]{1,5})(,([-h]|[0-9]{0,5}[eso][0-9]+(:[0-9]+){1,3}|[0-9]{1,5}))*$ ]] || die "PREFILL_KL is a list of -, h, seeds and planted errors (prefill_kl.zig), not $PREFILL_KL"
    [ -n "$FORCE" ] || die "PREFILL_KL needs FORCE and FORCE_OUT"
    local passes=${PREFILL_KL//[^,]/} outs=${FORCE_OUT//[^,]/}
    [ "${#passes}" = "${#outs}" ] || die "PREFILL_KL=$PREFILL_KL needs a file in FORCE_OUT for every entry"
    # a changed prompt's kept states must never be found by a server that did not make them
    ! serve_disk_on || die "PREFILL_KL needs PROMPT_DISK_GIB=0"
    case ${CARD_PREFILL:-} in ""|0) ;; *) [[ $PREFILL_KL =~ ^[-h](,[-h])*$ ]] || die "PREFILL_KL=$PREFILL_KL changes the iGPUs' prompt pass: with CARD_PREFILL=1 only - and h";; esac
  elif [[ $FORCE_OUT = *,* ]]; then die "FORCE_OUT takes several files with PREFILL_KL only"; fi
  [ "$CARD" = 1 ] || return 0
  local v
  [ "$WORLD" = 2 ] || die "CARD=1 runs on the TP2 pair (WORLD=2), not WORLD=$WORLD"
  # the shared memory's sizes (card/slab.zig max_rows, card/api.zig max_streams)
  [ "$ROUND_ROWS" -le 16 ] || die "CARD=1 takes at most 16 ROUND_ROWS, not $ROUND_ROWS"
  [ "$STREAMS" -le 16 ] || die "CARD=1 takes at most 16 STREAMS, not $STREAMS"
  # neither the card's weight file nor its kernels have the edit
  [ -z "$EDIT" ] || die "CARD=1 cannot serve EDIT's weights: empty EDIT, or CARD=0"
  [ "$REPLAY_FLOOR" = 1 ] || die "CARD=1 needs REPLAY_FLOOR=1, not $REPLAY_FLOOR"
  # what compares or writes the buffers of a round on the iGPUs has none to read
  for v in HEAD_ARGMAX INDEX_TILE_SELECT ROUND_INDEX_ROWS INDEX_SPLIT_KEYS ROUND_ENGRAM_ROWS DENSE_FUSE; do
    [ "${!v}" != check ] || die "CARD=1 cannot run $v=check (it checks the iGPUs' rounds): set $v to another value, or CARD=0"
  done
  for v in ROUND_LOGITS_SHA WINDOW_LOGITS; do
    case ${!v:-} in ""|0) ;; *) die "CARD=1 cannot run $v (it reads the iGPUs' rounds): empty $v, or CARD=0";; esac
  done
  # libcuda and the joined weight file, on rank 0's box
  CARD_LIB=${CARD_LIB:-/usr/local/lib/strixfold-card/driver/lib/libcuda.so.1}
  CARD_WEIGHTS=${CARD_WEIGHTS:-'$HOME/models/tf-port/card-nixlab1214-31507125/card2.bin'}
  for v in CARD_LIB CARD_WEIGHTS; do
    eval "$v=\"${!v}\""
    [[ ${!v} = /* ]] || die "$v must be an absolute path, not ${!v}"
  done
  # the ranks' second connection, on both: four ports from CARD_PORT (two a cable; the transport's own are TP_PORT + 16 and
  # on; the second cable is TP_STRIPE's), its four spinning threads with a core each, and the engine off them
  CARD_PORT=${CARD_PORT:-$((TP_PORT + 32))} CARD_SEND_CPU=${CARD_SEND_CPU:-2} CARD_RECV_CPU=${CARD_RECV_CPU:-3}
  CARD_SEND_CPU2=${CARD_SEND_CPU2:-4} CARD_RECV_CPU2=${CARD_RECV_CPU2:-5}
  local cpus=(CARD_SEND_CPU CARD_RECV_CPU CARD_SEND_CPU2 CARD_RECV_CPU2) last seen=" "
  [[ $CARD_PORT =~ ^[1-9][0-9]{3,4}$ ]] && last=$((CARD_PORT + 3)) && [ "$last" -le 65535 ] || die "CARD_PORT must be a port from 1000 to 65532, not $CARD_PORT"
  [ "$last" -lt "$TP_PORT" ] || [ "$CARD_PORT" -ge $((${TP_DATA_PORT:-$((TP_PORT + 16))} + 16)) ] ||
    die "CARD_PORT $CARD_PORT to $last is among the transport's ports (TP_PORT $TP_PORT, data from ${TP_DATA_PORT:-$((TP_PORT + 16))})"
  [ "$SERVE_PORT" -lt "$CARD_PORT" ] || [ "$SERVE_PORT" -gt "$last" ] || die "CARD_PORT $CARD_PORT to $last holds SERVE_PORT $SERVE_PORT"
  ENGINE_CPUS=${CARD_ENGINE_CPUS:-0,1,8-17,24-31}
  [[ $ENGINE_CPUS =~ ^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$ ]] || die "CARD_ENGINE_CPUS must be a taskset list, not $ENGINE_CPUS"
  for v in "${cpus[@]}"; do
    [[ ${!v} =~ ^(0|[1-9][0-9]{0,2})$ ]] || die "$v must be a core number, not ${!v}"
    [ "${!v}" != "$COLL_PROXY_CPU" ] && [ "${!v}" != "${COLL_PROXY_CPU2:-7}" ] || die "$v ${!v} is a proxy thread's core (COLL_PROXY_CPU, COLL_PROXY_CPU2)"
    ! serve_cpu_in "${!v}" "$ENGINE_CPUS" || die "$v ${!v} is one of CARD_ENGINE_CPUS ($ENGINE_CPUS): the link's threads spin and need cores of their own"
    [[ $seen != *" ${!v} "* ]] || die "$v ${!v} is another link thread's core: ${cpus[*]} must differ"
    seen+="${!v} "
  done
}

# serve_cpu_in CPU LIST: whether CPU is in a taskset list (0-5,8-21).
serve_cpu_in() {
  local part
  for part in ${2//,/ }; do [ "$1" -ge "${part%-*}" ] && [ "$1" -le "${part#*-}" ] && return 0; done
  return 1
}

# serve_card_check (CARD=1): rank 0's build has the card's half, and the driver, its device files and the weight file are
# there (the engine checks the file's bytes). Rank 1 has no card.
serve_card_check() {
  [ "$RANK" = 0 ] || return 0
  local f hip_card=0
  [ -r "$CARD_LIB" ] || die "rank 0: CARD=1 needs the card driver's library, not readable here: CARD_LIB $CARD_LIB"
  [ -f "$CARD_WEIGHTS" ] && [ -r "$CARD_WEIGHTS" ] || die "rank 0: CARD=1 needs the card's weight file (tf-dsv41-card-cache makes it), not readable here: CARD_WEIGHTS $CARD_WEIGHTS"
  if grep -aqw cuInit "$BIN/tensorfold-native"; then
    for f in /dev/nvidia0 /dev/nvidiactl /dev/nvidia-uvm; do
      [ -c "$f" ] && [ -r "$f" ] && [ -w "$f" ] || die "rank 0: CARD=1 needs $f, not usable here: is the card on and its driver loaded (systemctl status strixfold-card on $(hostname))?"
    done
  elif grep -aq tf_ds_card_ "$BIN/tensorfold-native"; then
    hip_card=1
    [ -c /dev/kfd ] && [ -r /dev/kfd ] && [ -w /dev/kfd ] || die "rank 0: CARD=1 needs /dev/kfd, not usable here: is the R9700 on and amdgpu loaded?"
    local ok=0
    for f in /dev/dri/renderD*; do
      [ -c "$f" ] && [ -r "$f" ] && [ -w "$f" ] && ok=1
    done
    [ "$ok" = 1 ] || die "rank 0: CARD=1 needs a usable /dev/dri/renderD* node, none here"
  else
    die "rank 0: CARD=1 needs a server built with the card's kernels (zig build native-hip -Dcard-hip=true / -Dcard-nvcc=...): $BIN/tensorfold-native is not"
  fi
  return 0
}

# serve_disk_on: true when the configuration turns sf-disk on (PROMPT_DISK_GIB > 0).
serve_disk_on() { awk -v g="${PROMPT_DISK_GIB:-0}" 'BEGIN { exit !(g > 0) }'; }

# serve_key_check (rank 0 with API_KEY_FILE): a plain file of this user's that nobody else can touch, with something in
# it. The server checks its type, read bits and keys again as it opens it, and closes the routes if they change later.
serve_key_check() {
  [ "$RANK" = 0 ] && [ -n "$API_KEY_FILE" ] || return 0
  # (no message prints the value: someone may have put the key itself here, and base64 keys can start with /)
  [ ! -L "$API_KEY_FILE" ] || die "rank 0: API_KEY_FILE names a symlink; name the file itself (value not shown)"
  [ -e "$API_KEY_FILE" ] || die "rank 0: API_KEY_FILE names no file on this box (value not shown). It takes the path of the key file, not the key, and the file must be on the box that runs rank 0 (node0)"
  [ -f "$API_KEY_FILE" ] || die "rank 0: what API_KEY_FILE names is not a plain file (value not shown)"
  [ -O "$API_KEY_FILE" ] || die "rank 0: the file API_KEY_FILE names belongs to another user (value not shown)"
  local mode; mode=$(stat -c %a "$API_KEY_FILE")
  [ $((8#$mode & 8#077)) = 0 ] || die "rank 0: the file API_KEY_FILE names has mode $mode, open to other users: chmod 600 it, and change the key if others use this box (value not shown)"
  [ -r "$API_KEY_FILE" ] || die "rank 0: the file API_KEY_FILE names is not readable (mode $mode): chmod 600 it (value not shown)"
  [ -s "$API_KEY_FILE" ] || die "rank 0: API_KEY_FILE names an empty file (value not shown); put a key in it, one a line"
}

# serve_check: every input this rank reads is here (paths only; verify_inputs.sh checks the bytes).
serve_check() {
  local f
  serve_key_check
  for f in "$MODEL_DIR/config.json" "$MODEL_DIR/tokenizer.json" "$MODEL_DIR/chat_template.jinja" "$RANK_CACHE" "$DS_KIT/engram.json" "$ENGRAM_DIR" "$TOKEN_MAP" "$KIT/manifest.json" \
           "$BIN/tensorfold-native" "$BIN/tf-dsv41-lanes" "$BUNDLE/inputs_manifest.json" "$DEPLOY_DIR/DEPLOY.json"; do
    [ -e "$f" ] || die "rank $RANK: missing $f"
  done
  local sum
  if [ "$MODALITIES" = text_image ]; then
    local bias=$DS_KIT/vision/gate_bias_vl.safetensors
    [ -f "$bias" ] || die "rank $RANK: MODALITIES=text_image needs $bias (tools/dsv41-zig/kit/make_bias_vl.py; deploy_rank0.sh --ds-kit copies it)"
    [ -n "$VISION_BIAS_SHA256" ] || die "rank $RANK: MODALITIES=text_image needs VISION_BIAS_SHA256 (the routing biases' sha256)"
    sum=$(sha256sum "$bias" | cut -d' ' -f1)
    [ "$sum" = "$VISION_BIAS_SHA256" ] || die "rank $RANK: $bias is $sum, the config pins $VISION_BIAS_SHA256"
    if [ "$RANK" = 0 ]; then
      [ -n "$VISION_DIR" ] && [ -f "$VISION_DIR/SHA256SUMS" ] || die "rank 0: MODALITIES=text_image needs VISION_DIR, the tower's sidecar with its SHA256SUMS (tools/dsv41-zig/kit/make_vision_sidecar.py); now '$VISION_DIR'"
      (cd "$VISION_DIR" && sha256sum --quiet -c SHA256SUMS) >&2 || die "rank 0: the vision sidecar $VISION_DIR does not match its SHA256SUMS"
      sum=$(sha256sum "$VISION_DIR/SHA256SUMS" | cut -d' ' -f1)
      [ "$sum" = "$VISION_SUMS_SHA256" ] || die "rank 0: $VISION_DIR/SHA256SUMS is $sum, the config pins VISION_SUMS_SHA256='$VISION_SUMS_SHA256'"
    fi
  fi
  if [ -n "$EDIT" ]; then
    [ -f "$EDIT" ] || die "rank $RANK: missing the edit $EDIT (tools/dsv41-hip/make_edit.py)"
    [ -n "$EDIT_SHA256" ] || die "rank $RANK: EDIT needs EDIT_SHA256 (the edit file's sha256, which make_edit.py prints)"
    sum=$(sha256sum "$EDIT" | cut -d' ' -f1)
    [ "$sum" = "$EDIT_SHA256" ] || die "rank $RANK: $EDIT is $sum, the config pins $EDIT_SHA256"
    # the pack the edit was made from (its metadata's base, REPO@COMMIT) is the bundle's checkpoint
    python3 - "$EDIT" "$BUNDLE/inputs_manifest.json" <<'PY' || die "rank $RANK: $EDIT was made for another pack than $BUNDLE's"
import json, struct, sys
with open(sys.argv[1], "rb") as f:
    meta = json.loads(f.read(struct.unpack("<Q", f.read(8))[0])).get("__metadata__") or {}
dc = json.load(open(sys.argv[2])).get("declared_checkpoint") or {}
repo, _, rev = str(meta.get("base", "")).partition("@")
sys.exit(0 if (repo, rev) == (dc.get("repository"), dc.get("revision")) else 1)
PY
  fi
  sum=$(sha256sum "$BUNDLE/inputs_manifest.json" | cut -d' ' -f1)
  [ "$sum" = "$BUNDLE_SHA256" ] || die "rank $RANK: inputs_manifest.json is $sum, the config pins $BUNDLE_SHA256"
  # U16: RANK_CACHE holds exactly the cache file the manifest names for this rank (the engine takes any
  # rank<R>of<W>-*.bin, so a stale or substituted cache under another key is refused here), and with VERIFY_REPORT=1
  # this box's verify_inputs.sh report (BUNDLE.verify-rank<R>-<host>.json) passed for this manifest
  python3 - "$BUNDLE/inputs_manifest.json" "$RANK_CACHE" "$RANK" "$WORLD" "${VERIFY_REPORT:-1}" \
    "$BUNDLE.verify-rank$RANK-$(hostname).json" "$BUNDLE_SHA256" <<'PY' || die "rank $RANK: the inputs are not the verified bundle's"
import json, os, sys
manifest, cache, rank, world, need_report, report, sha = sys.argv[1:8]
want = [c["build"]["report"]["file"] for c in json.load(open(manifest))["rank_caches"] if c["rank"] == int(rank)]
have = sorted(n for n in os.listdir(cache) if n.startswith(f"rank{rank}of{world}-") and n.endswith(".bin"))
if len(want) != 1 or have != want:
    sys.exit(f"rank cache {cache} holds {have or 'no cache'}, the manifest names {want}")
if need_report == "1":
    if not os.path.exists(report):
        sys.exit(f"no verify report {report} (tools/dsv41-hip/verify_inputs.sh)")
    r = json.load(open(report))
    if r.get("status") != "pass" or r.get("rank") != int(rank) or r.get("manifest_sha256") != sha:
        sys.exit(f"verify report {report}: status {r.get('status')}, rank {r.get('rank')}, manifest "
                 f"{r.get('manifest_sha256', 'not recorded')}; wanted pass for rank {rank} and manifest {sha}")
PY
  [ "$TRANSPORT" = rdma ] && serve_rdma_check
  [ "$CARD" = 0 ] || serve_card_check
  return 0
}

# serve_rdma_check (TRANSPORT=rdma): this rank's device, port, GID, memlock and uverbs (rdma_check.py). The slab the
# proxy registers is 2 x 8 slots x COLL_SLOT_KIB (the engine's TF_COLL_SLOTS default); memlock must hold at least
# that, and 256 MiB.
serve_rdma_check() {
  local dv=RDMA_DEV$RANK need args=() dv2=RDMA_DEV${RANK}_2
  # each rail registers the slab on its own device: the locked bytes count once per rail
  need=$(( (RDMA_RAILS * 2 * 8 * COLL_SLOT_KIB + 1023) / 1024 ))
  [ "$need" -ge 256 ] || need=256
  [ -n "${!dv:-}" ] && args+=(--dev "${!dv}")
  [ -n "$RDMA_IFNAME" ] && args+=(--ifname "$RDMA_IFNAME")
  python3 "$SERVE_TOOLS/rdma_check.py" "${args[@]}" --gid "$RDMA_GID" --memlock-mib "$need" >&2 ||
    die "rank $RANK: the rdma check failed on $(hostname) (rdma_check.py above)"
  if [ "$RDMA_RAILS" = 2 ]; then   # the second rail's device: the same checks (GID index is the same on both rails)
    python3 "$SERVE_TOOLS/rdma_check.py" --dev "${!dv2}" --gid "$RDMA_GID" --memlock-mib "$need" >&2 ||
      die "rank $RANK: the rdma check of the second rail (${!dv2}) failed on $(hostname) (rdma_check.py above)"
  fi
}

# serve_idle (U25): this box is idle before a rank starts: no other engine process, and MemAvailable at least the
# rank's peak (PEAK_GIB) plus 8 GiB.
serve_idle() {
  local others avail
  others=$(pgrep -x -d, 'ds4|ds4-server|ds4-bench|tensorfold-nati|tf-dsv41-lanes|tf-dsv41-layer' || true)
  [ -z "$others" ] || die "rank $RANK: $(hostname) is not idle: engine process(es) $others"
  avail=$(awk '/^MemAvailable:/ { print int($2 / 1048576) }' /proc/meminfo)
  [ "$avail" -ge $((PEAK_GIB + 8)) ] || die "rank $RANK: MemAvailable ${avail} GiB on $(hostname), a rank needs ${PEAK_GIB} + 8 GiB"
}

# serve_env: SERVE_ENV, the rank's whole environment (env -i starts it with exactly this).
serve_env() {
  SERVE_ENV=(HOME="$HOME" USER="${USER:-}" PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8
    TF_GPU_STRICT="$GPU_STRICT" TF_HIP_DEVICE="$HIP_DEVICE" TENSORFOLD_HIP_MEMORY_LIMIT_GB="$MEMORY_LIMIT_GB"
    TF_DS_MODALITIES="$MODALITIES" TF_DS_GRAPHS="$GRAPHS" TF_DS_ARENA_GIB="$ARENA_GIB"
    TF_COLL_STRIPE_MIB="$COLL_STRIPE_MIB" TF_COLL_RTO_MIN_US="$COLL_RTO_MIN_US" TF_COLL_PROGRESS_MS="$COLL_PROGRESS_MS"
    TF_COLL_STAGING="$COLL_STAGING" TF_COLL_KIND="$COLL_KIND" ${AUX:+"TF_DS_AUX=$AUX"} TF_DS_REPLAY_FLOOR="$REPLAY_FLOOR")
  # TF_DS_AUX only when AUX is set: unset is hip (tri_aux.Which.fromEnv), and an empty value is BadSetting at load
  # the proxy settings serve both slot collectives (tcp_proxy and rdma_proxy); the stripe thread is tcp_proxy's only
  case $COLL_KIND in proxy|rdma) SERVE_ENV+=(TF_COLL_PROXY_CPU="$COLL_PROXY_CPU" TF_COLL_SLOT_KIB="$COLL_SLOT_KIB");; esac
  if [ -n "${COLL_BULK:-}" ]; then
    [ "$COLL_KIND" = rdma ] || die "COLL_BULK requires TRANSPORT=rdma"
    SERVE_ENV+=(TF_COLL_BULK="$COLL_BULK" TF_COLL_BULK_CHUNK_MIB="${COLL_BULK_CHUNK_MIB:-4}" TF_COLL_BULK_WINDOW="${COLL_BULK_WINDOW:-4}")
    # The pipelined worker and its knobs (rdma_bulk_settings.zig's fromEnv/validate); an empty key leaves the
    # engine's default (inline, inflight 1, round_robin, signal 1, tiles 1, fence event). Both ranks read the same
    # serve.conf, and the handshake compares these, so they must match across ranks.
    case "${COLL_BULK_PROGRESS:-}" in ""|inline|worker) ;; *) die "COLL_BULK_PROGRESS must be empty, inline or worker, not $COLL_BULK_PROGRESS";; esac
    case "${COLL_BULK_SCHED:-}" in ""|round_robin|oldest_first) ;; *) die "COLL_BULK_SCHED must be empty, round_robin or oldest_first, not $COLL_BULK_SCHED";; esac
    case "${COLL_BULK_PRODUCER_FENCE:-}" in ""|event|host_signal) ;; *) die "COLL_BULK_PRODUCER_FENCE must be empty, event or host_signal, not $COLL_BULK_PRODUCER_FENCE";; esac
    case "${COLL_BULK_SIGNAL_EVERY:-}" in ""|1|4|8) ;; *) die "COLL_BULK_SIGNAL_EVERY must be empty, 1, 4 or 8, not $COLL_BULK_SIGNAL_EVERY";; esac
    case "${COLL_BULK_PRODUCER_TILES:-}" in ""|1|2|4) ;; *) die "COLL_BULK_PRODUCER_TILES must be empty, 1, 2 or 4, not $COLL_BULK_PRODUCER_TILES";; esac
    [ -z "${COLL_BULK_INFLIGHT:-}" ] || [[ $COLL_BULK_INFLIGHT =~ ^[0-9]+$ ]] || die "COLL_BULK_INFLIGHT must be empty or a whole number, not $COLL_BULK_INFLIGHT"
    [ -z "${COLL_BULK_CPU:-}" ] || [[ $COLL_BULK_CPU =~ ^[0-9]+$ ]] || die "COLL_BULK_CPU must be empty or a whole number, not $COLL_BULK_CPU"
    [ -z "${COLL_BULK_PRODUCER_POLL_US:-}" ] || [[ $COLL_BULK_PRODUCER_POLL_US =~ ^[0-9]+$ ]] || die "COLL_BULK_PRODUCER_POLL_US must be empty or a whole number (0 to 100), not $COLL_BULK_PRODUCER_POLL_US"
    [ -n "${COLL_BULK_PROGRESS:-}" ] && SERVE_ENV+=(TF_COLL_BULK_PROGRESS="$COLL_BULK_PROGRESS")
    [ -n "${COLL_BULK_INFLIGHT:-}" ] && SERVE_ENV+=(TF_COLL_BULK_INFLIGHT="$COLL_BULK_INFLIGHT")
    [ -n "${COLL_BULK_SCHED:-}" ] && SERVE_ENV+=(TF_COLL_BULK_SCHED="$COLL_BULK_SCHED")
    [ -n "${COLL_BULK_SIGNAL_EVERY:-}" ] && SERVE_ENV+=(TF_COLL_BULK_SIGNAL_EVERY="$COLL_BULK_SIGNAL_EVERY")
    [ -n "${COLL_BULK_CPU:-}" ] && SERVE_ENV+=(TF_COLL_BULK_CPU="$COLL_BULK_CPU")
    [ -n "${COLL_BULK_PRODUCER_TILES:-}" ] && SERVE_ENV+=(TF_COLL_BULK_PRODUCER_TILES="$COLL_BULK_PRODUCER_TILES")
    [ -n "${COLL_BULK_PRODUCER_FENCE:-}" ] && SERVE_ENV+=(TF_COLL_BULK_PRODUCER_FENCE="$COLL_BULK_PRODUCER_FENCE")
    [ -n "${COLL_BULK_PRODUCER_POLL_US:-}" ] && SERVE_ENV+=(TF_COLL_BULK_PRODUCER_POLL_US="$COLL_BULK_PRODUCER_POLL_US")
  fi
  [ "$COLL_KIND" = proxy ] && SERVE_ENV+=(TF_COLL_PROXY_STRIPE_KIB="${COLL_PROXY_STRIPE_KIB:-0}" TF_COLL_PROXY_CPU2="${COLL_PROXY_CPU2:-7}")
  if [ "$TRANSPORT" = rdma ]; then
    SERVE_ENV+=(TF_RDMA_GID_INDEX="$RDMA_GID")
    [ -n "$RDMA_DEV0" ] && SERVE_ENV+=(TF_RDMA_DEVICES="$RDMA_DEV0,$RDMA_DEV1")   # rank order: rank 0's, rank 1's
    # two rails: the split threshold and the second devices (TF_TP_STRIPE below is the same setting as for tcp)
    [ "$RDMA_RAILS" = 2 ] && SERVE_ENV+=(TF_COLL_PROXY_STRIPE_KIB="$COLL_PROXY_STRIPE_KIB" TF_RDMA_DEVICES2="$RDMA_DEV0_2,$RDMA_DEV1_2")
    [ -n "$RDMA_IFNAME" ] && SERVE_ENV+=(TF_RDMA_IFNAME="$RDMA_IFNAME")
  fi
  [ -n "${COLL_GPU_WAIT_S:-}" ] && SERVE_ENV+=(TF_COLL_GPU_WAIT_S="$COLL_GPU_WAIT_S")  # (a conf without them: the engine's)
  [ -n "${MEMORY_RESERVE_GIB:-}" ] && SERVE_ENV+=(TENSORFOLD_MEMORY_RESERVE_GIB="$MEMORY_RESERVE_GIB")
  [ -n "${COLL_GPU_WARN_S:-}" ] && SERVE_ENV+=(TF_COLL_GPU_WARN_S="$COLL_GPU_WARN_S")
  if [ "$COLL_PROMPT_THREADS" = 2 ]; then SERVE_ENV+=(TF_COLL_PROMPT_THREADS=2 TF_COLL_PROMPT_CPU="$COLL_PROMPT_CPU"); fi
  # rank 0's Pillow child runs python3 -I, which ignores PYTHONPATH: a Pillow the box lacks comes by TF_PIL_PATH
  [ -n "${PIL_PATH:-}" ] && [ "$MODALITIES" = text_image ] && [ "$RANK" = 0 ] && SERVE_ENV+=(TF_PIL_PATH="$PIL_PATH")
  # COLL_TIME (1 or sync; empty: off): TF_DS_COLL_TIME, rank 0's collective time by kind on its lanes lines
  [ -n "${COLL_TIME:-}" ] && SERVE_ENV+=(TF_DS_COLL_TIME="$COLL_TIME")
  [ -n "$TP_DATA_PORT" ] && SERVE_ENV+=(TF_TP_DATA_PORT="$TP_DATA_PORT")
  [ -n "$TP_STRIPE" ] && SERVE_ENV+=(TF_TP_STRIPE="$TP_STRIPE")
  [ -n "$ROUND_MS" ] && SERVE_ENV+=(TF_DS_ROUND_MS="$ROUND_MS")
  [ -n "$DRAFT_MS" ] && SERVE_ENV+=(TF_DS_DRAFT_MS="$DRAFT_MS")
  [ -n "${EXPERTS_FUSED:-}" ] && SERVE_ENV+=(TF_DS_EXPERTS_FUSED="$EXPERTS_FUSED")
  if [ "$EXPERTS_SPLIT_ROWS" != 0 ]; then SERVE_ENV+=(TF_DS_EXPERTS_SPLIT_ROWS="$EXPERTS_SPLIT_ROWS"); fi
  if [ "$DENSE_FUSE" != 0 ]; then SERVE_ENV+=(TF_DS_DENSE_FUSE="$DENSE_FUSE"); fi
  if [ "$DENSE_KERNEL" = 1 ]; then SERVE_ENV+=(TF_DS_DENSE_KERNEL=1); fi
  [ -n "${FIX_K:-}" ] && [ "$RANK" = 0 ] && SERVE_ENV+=(TF_DS_FIX_K="$FIX_K")
  [ -n "${FROZEN_TIMING:-}" ] && [ "$RANK" = 0 ] && SERVE_ENV+=(TF_LANES_FROZEN_TIMING="$FROZEN_TIMING")
  # rank 0 alone reads these, rank 1 follows its frames; the handshake compares serve.conf whole: the same file on both
  [ "$RANK" = 0 ] && [ "$COPY_MATCH" != 8 ] && SERVE_ENV+=(TF_LANES_COPY_MATCH="$COPY_MATCH")
  [ "$RANK" = 0 ] && [ "$COPY_TAIL" != 0 ] && SERVE_ENV+=(TF_LANES_COPY_TAIL="$COPY_TAIL")
  [ "$RANK" = 0 ] && [ "$KEEP_DRAFTS" = 1 ] && SERVE_ENV+=(TF_LANES_KEEP_DRAFTS=1)
  [ "$RANK" = 0 ] && [ "$RATE_BLEND" = 1 ] && SERVE_ENV+=(TF_LANES_RATE_BLEND=1)
  [ "$RANK" = 0 ] && SERVE_ENV+=(TF_DS_DRAFT_BYPASS_AT="$DRAFT_BYPASS_AT")
  [ "$RANK" = 0 ] && SERVE_ENV+=(TF_FILL_SLICE_MS="$FILL_SLICE_MS")
  [ "$RANK" = 0 ] && SERVE_ENV+=(TF_FILL_ROUNDS="$FILL_ROUNDS")
  [ "$RANK" = 0 ] && SERVE_ENV+=(TF_FILL_ROUNDS_AUTO="$FILL_ROUNDS_AUTO" TF_FILL_ROUNDS_STREAM="$FILL_ROUNDS_STREAM")
  [ -n "${QUEUE_MAX:-}" ] && [ "$RANK" = 0 ] && SERVE_ENV+=(TF_QUEUE_MAX="$QUEUE_MAX")
  [ -n "${QUEUE_MIB:-}" ] && [ "$RANK" = 0 ] && SERVE_ENV+=(TF_QUEUE_MIB="$QUEUE_MIB")
  [ -n "${QUEUE_RETRY_S:-}" ] && [ "$RANK" = 0 ] && SERVE_ENV+=(TF_QUEUE_RETRY_S="$QUEUE_RETRY_S")
  [ "$RANK" = 0 ] && [ "$FILL_CUT_IN" != 0 ] && SERVE_ENV+=(TF_FILL_CUT_IN="$FILL_CUT_IN")
  # the image keys, rank 0 only and only when on (rank 1's behaviour does not depend on them; --vision-image-memo: serve_cmd)
  [ "$RANK" = 0 ] && [ "$FILL_IMAGES" != 0 ] && SERVE_ENV+=(TF_DS_FILL_IMAGES="$FILL_IMAGES")
  [ "$RANK" = 0 ] && [ "$IMAGE_ROWS_CACHE_MIB" != 0 ] && SERVE_ENV+=(TF_DS_IMAGE_ROWS_CACHE_MIB="$IMAGE_ROWS_CACHE_MIB")
  [ "$RANK" = 0 ] && [ "$IMAGE_ROWS_BUDGET_MIB" != 0 ] && SERVE_ENV+=(TF_DS_IMAGE_ROWS_BUDGET_MIB="$IMAGE_ROWS_BUDGET_MIB")
  [ "$RANK" = 0 ] && [ "$TOWER_SLICE_MS" != 0 ] && SERVE_ENV+=(TF_DS_TOWER_SLICE_MS="$TOWER_SLICE_MS")
  [ -n "${TRACE_ROUNDS:-}" ] && [ "$RANK" = 0 ] && SERVE_ENV+=(TF_DS_TRACE_ROUNDS="$TRACE_ROUNDS")
  [ -n "${HEAD_ARGMAX:-}" ] && SERVE_ENV+=(TF_DS_HEAD_ARGMAX="$HEAD_ARGMAX")
  if [ "$INDEX_TILE_SELECT" != 0 ]; then SERVE_ENV+=(TF_DS_INDEX_TILE_SELECT="$INDEX_TILE_SELECT"); fi
  [ -n "${COLL_FOLD_HCPRE2:-}" ] && SERVE_ENV+=(TF_DS_COLL_FOLD_HCPRE2="$COLL_FOLD_HCPRE2")
  [ -n "${ROUND_INDEX_ROWS:-}" ] && SERVE_ENV+=(TF_DS_ROUND_INDEX_ROWS="$ROUND_INDEX_ROWS")
  # the index layers' split by keys, both ranks alike; nothing at all when off
  if [ "$INDEX_SPLIT_KEYS" != 0 ]; then SERVE_ENV+=(TF_DS_INDEX_SPLIT_KEYS="$INDEX_SPLIT_KEYS"); fi
  # the least rows whose mixes leave their coefficients to the next gather, both ranks alike; nothing at all when off
  if [ "$COLL_FOLD_LATE" != 0 ]; then SERVE_ENV+=(TF_COLL_FOLD_LATE="$COLL_FOLD_LATE"); fi
  # the decode indexer's HIP kernel, both ranks alike; nothing at all when off
  if [ "$INDEX_DEC" != 0 ]; then SERVE_ENV+=(TF_DS_INDEX_DEC="$INDEX_DEC" TF_DS_INDEX_DEC_ROWS="$INDEX_DEC_ROWS"); fi
  [ -n "${ROUND_ENGRAM_ROWS:-}" ] && SERVE_ENV+=(TF_DS_ROUND_ENGRAM_ROWS="$ROUND_ENGRAM_ROWS")
  [ -n "${ROUND_LOGITS_SHA:-}" ] && [ "$RANK" = 0 ] && SERVE_ENV+=(TF_DS_ROUND_LOGITS_SHA="$ROUND_LOGITS_SHA")
  [ -n "${GRAPHS_EAGER:-}" ] && SERVE_ENV+=(TF_DS_GRAPHS_EAGER="$GRAPHS_EAGER")
  # the prefetch's and the attention side stream's forked branches overlap the graph's main branch only with HIP's
  # segment scheduling (a debug variable)
  if [ "$L2_PREFETCH" = 1 ] || [ "$ATTN_SIDE" = 1 ]; then SERVE_ENV+=(DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=1); fi
  # the split doubles Chunk's cap-independent buffers (+474 MB at 16K, +0.62-0.68 GiB per rank at 63,488): serve.conf keeps it on (PREFILL_SPLIT_LARGE=1); LARGE=0 clears it above 16384
  if [ -n "${PREFILL_SPLIT:-}" ] && [ "$PREFILL_SPLIT" != 0 ] && [ "$CONTEXT" -gt 16384 ] && [ "${PREFILL_SPLIT_LARGE:-0}" != 1 ]; then
    echo "serve_lib: PREFILL_SPLIT off at CONTEXT $CONTEXT (> 16384, arena cost unmeasured; PREFILL_SPLIT_LARGE=1 keeps it)" >&2
    PREFILL_SPLIT=
  fi
  [ -n "${PREFILL_SPLIT:-}" ] && SERVE_ENV+=(TF_DS_PREFILL_SPLIT="$PREFILL_SPLIT")
  [ -n "${PREFILL_SPLIT_ZIP:-}" ] && SERVE_ENV+=(TF_DS_PREFILL_SPLIT_ZIP="$PREFILL_SPLIT_ZIP")
  [ -n "${PREFILL_CHUNK_ROWS:-}" ] && SERVE_ENV+=(TF_DS_PREFILL_CHUNK_ROWS="$PREFILL_CHUNK_ROWS")
  [ -n "${PREFILL_INDEX_ROWS:-}" ] && SERVE_ENV+=(TF_DS_PREFILL_INDEX_ROWS="$PREFILL_INDEX_ROWS")
  [ -n "${PREFILL_MOE_ATOMIC:-}" ] && SERVE_ENV+=(TF_DS_PREFILL_MOE_ATOMIC="$PREFILL_MOE_ATOMIC")
  [ -n "${PREFILL_GEMM_BATCH:-}" ] && SERVE_ENV+=(TF_DS_PREFILL_GEMM_BATCH="$PREFILL_GEMM_BATCH")
  # the experts pinned-ring load, each rank its own (bit-exact); nothing at all when empty (the engine default: on)
  [ -n "${LOAD_RING:-}" ] && SERVE_ENV+=(TF_DS_LOAD_RING="$LOAD_RING")
  [ -n "${LOGITS_SHA:-}" ] && SERVE_ENV+=(TF_DS_LOGITS_SHA="$LOGITS_SHA")
  [ -n "${WINDOW_LOGITS:-}" ] && SERVE_ENV+=(TF_DS_WINDOW_LOGITS="$WINDOW_LOGITS")
  [ -z "$PREFILL_KL" ] || SERVE_ENV+=(TF_DS_PREFILL_KL="$PREFILL_KL")
  # (rank 1 follows rank 0's rounds and reads none of it)
  if [ -n "$FORCE" ] && [ "$RANK" = 0 ]; then
    SERVE_ENV+=(TF_DS_FORCE="$FORCE" TF_DS_FORCE_OUT="$FORCE_OUT")
    [ -z "$FORCE_REF" ] || SERVE_ENV+=(TF_DS_FORCE_REF="$FORCE_REF")
  fi
  # the decode rounds on rank 0's card, both ranks alike (the handshake's plan says card=1); nothing at all when off
  if [ "$CARD" = 1 ]; then
    SERVE_ENV+=(TF_DS_CARD=1 TF_DS_CARD_PORT="$CARD_PORT" TF_DS_CARD_SEND_CPU="$CARD_SEND_CPU" TF_DS_CARD_RECV_CPU="$CARD_RECV_CPU")
    SERVE_ENV+=(TF_DS_CARD_SEND_CPU2="$CARD_SEND_CPU2" TF_DS_CARD_RECV_CPU2="$CARD_RECV_CPU2")
    [ -z "$CARD_CHECK" ] || SERVE_ENV+=(TF_DS_CARD_CHECK=1)
    # (the plan then says card_prefill=1 too; off: nothing, so the environment is the one without the key)
    [ "$CARD_PREFILL" = 0 ] || SERVE_ENV+=(TF_DS_CARD_PREFILL=1)
    [ "$RANK" = 0 ] && SERVE_ENV+=(TF_DS_CARD_LIB="$CARD_LIB" TF_DS_CARD_WEIGHTS="$CARD_WEIGHTS")
  fi
  # the inline mixes, both ranks alike (the handshake's plan says hc_inline=1); nothing at all when off
  if [ "$HC_INLINE" = 1 ]; then SERVE_ENV+=(TF_DS_HC_INLINE=1); fi
  # the drafter's sampled Markov step over a row's tiles, both ranks (the same bits either way: not in the handshake)
  if [ "$MARKOV_RACE_PARTS" = 1 ]; then SERVE_ENV+=(TF_DS_MARKOV_RACE_PARTS=1); fi
  # the drafter pass's weight prefetch, each rank its own (it writes nothing: not in the handshake)
  if [ "$DRAFT_PREFETCH" != 0 ]; then SERVE_ENV+=(TF_DS_DRAFT_PREFETCH="$DRAFT_PREFETCH"); fi
  # the drafter's head on the rows its steps read, both ranks (1 changes no gather; check's are in the handshake's plan)
  if [ "$DRAFT_HEAD_ROWS" != 0 ]; then SERVE_ENV+=(TF_DS_DRAFT_HEAD_ROWS="$DRAFT_HEAD_ROWS"); fi
  # the drafter's confidences from aux.draft_conf, each rank its own (hipBLAS's bits: not in the handshake)
  if [ "$DRAFT_CONF" != 0 ]; then SERVE_ENV+=(TF_DS_DRAFT_CONF="$DRAFT_CONF"); fi
  # the drafts' race margins in the draft depths, both ranks (rank 1's bests carry its runner-ups: the handshake
  # compares the mode, outside the plan, so the disk namespace stays); nothing at all when off
  if [ "$DRAFT_MARGIN" = 1 ]; then SERVE_ENV+=(TF_DS_DRAFT_MARGIN=1); fi
  # the drafter's head on a list of tokens, both ranks (the handshake compares the list, outside the plan: the disk
  # namespace stays); nothing at all when off
  if [ "$DRAFT_VOCAB" != 0 ]; then SERVE_ENV+=(TF_DS_DRAFT_VOCAB="$DRAFT_VOCAB" TF_DS_DRAFT_VOCAB_FILE="$DRAFT_VOCAB_FILE"); fi
  # the states inside replies, both ranks alike (the handshake's plan says reply_states=1); nothing at all when off
  if [ "$REPLY_STATES" = 1 ]; then SERVE_ENV+=(TF_DS_REPLY_STATES=1); fi
  # the Engram row cache, each rank its own (not in the handshake: the rows are the tables' bytes); nothing when off
  if [ "${ENGRAM_ROW_CACHE_MIB:-0}" -gt 0 ]; then SERVE_ENV+=(TF_DS_ENGRAM_ROW_CACHE_MIB="$ENGRAM_ROW_CACHE_MIB"); fi
  # the Engram scale pages asked for ahead, both ranks alike (the same bytes); nothing when off
  if [ "$ENGRAM_READAHEAD" = 1 ]; then SERVE_ENV+=(TF_DS_ENGRAM_READAHEAD=1); fi
  # each rank log line starts with its UTC time, both ranks alike; nothing at all when off
  if [ "$LOG_TIME" = 1 ]; then SERVE_ENV+=(TF_LOG_TIME=1); fi
  # a dense projection's prompt GEMM through hipBLASLt's solution 1251, both ranks alike (hipblaslt.zig): gfx1151's
  # rocBLAS has only its fallback for bf16 in / fp32 out, 6x slower on a 1214 pack's Engram wkv
  if [ "$HIPBLASLT" = 1 ]; then SERVE_ENV+=(TF_DS_HIPBLASLT=1251); fi
  # sf-disk, both ranks alike (the handshake compares " disk=1"); nothing at all when off
  if serve_disk_on; then
    mkdir -p "${PROMPT_DISK_DIR:-$HOME/strixfold-cache/prefix}" && chmod 700 "${PROMPT_DISK_DIR:-$HOME/strixfold-cache/prefix}" ||
      die "rank $RANK: cannot make PROMPT_DISK_DIR ${PROMPT_DISK_DIR:-$HOME/strixfold-cache/prefix}"
    SERVE_ENV+=(TF_DS_PROMPT_DISK_GIB="$PROMPT_DISK_GIB" TF_DS_PROMPT_DISK_DIR="${PROMPT_DISK_DIR:-$HOME/strixfold-cache/prefix}")
    [ -n "${PROMPT_DISK_FLOOR_GIB:-}" ] && SERVE_ENV+=(TF_DS_PROMPT_DISK_FLOOR_GIB="$PROMPT_DISK_FLOOR_GIB")
    [ -n "${PROMPT_DISK_QUEUE_MIB:-}" ] && SERVE_ENV+=(TF_DS_PROMPT_DISK_QUEUE_MIB="$PROMPT_DISK_QUEUE_MIB")
    [ -n "${PROMPT_DISK_MIN_TOKENS:-}" ] && SERVE_ENV+=(TF_DS_PROMPT_DISK_MIN_TOKENS="$PROMPT_DISK_MIN_TOKENS")
    [ -n "${PROMPT_DISK_RATE_MIB:-}" ] && SERVE_ENV+=(TF_DS_PROMPT_DISK_RATE_MIB="$PROMPT_DISK_RATE_MIB")
  fi
  [ "$MODALITIES" = text_image ] && [ "$RANK" = 0 ] && SERVE_ENV+=(TF_DS_VISION_DIR="$VISION_DIR")
  # a request's image tokens at most (rank 1: --image-tokens, serve_lanes_cmd); empty: the engine's 4096
  [ "$MODALITIES" = text_image ] && [ "$RANK" = 0 ] && [ -n "$MAX_IMAGE_TOKENS" ] && SERVE_ENV+=(TF_DS_IMAGE_TOKENS="$MAX_IMAGE_TOKENS")
  [ -n "$TEST_FAULT" ] && SERVE_ENV+=(TF_DS_TEST_FAULT="$TEST_FAULT")
  [ -n "$EDIT" ] && SERVE_ENV+=(TF_DS_EDIT="$EDIT")
  # the vision files in the plan text (both ranks, so their sf-disk namespaces move together): bias and tower sidecar
  [ "$MODALITIES" = text_image ] && SERVE_ENV+=(TF_DS_VISION_ID="${VISION_BIAS_SHA256:0:16}-${VISION_SUMS_SHA256:0:16}")
  # the launch's identity in the peers' handshake (U46): the deployed commit, the bundle's and serve.conf's hashes
  local commit
  commit=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["commit"])' "$DEPLOY_DIR/DEPLOY.json")
  SERVE_ENV+=(TF_DS_DEPLOY="$commit" TF_DS_BUNDLE="$BUNDLE_SHA256" TF_DS_CONF="$(sha256sum "$SERVE_CONF" | cut -d' ' -f1)")
  # rank 1's run dir, where first_light.sh down leaves its stop marker (exit 0 on a stop, 1 on a lost peer)
  [ "$RANK" = 1 ] && [ -n "${RUN:-}" ] && SERVE_ENV+=(TF_TFP_RUN="$RUN")
  if [ "$RANK" = 0 ]; then
    SERVE_ENV+=(TF_TP_WORLD="$WORLD" TF_TP_MASTER="$MASTER_IP" TF_TP_PORT="$TP_PORT" TF_DS_RANK_CACHE="$RANK_CACHE"
      TF_DS_KIT="$DS_KIT" TF_DS_ENGRAM="$ENGRAM_DIR" TF_DS_TOKEN_MAP="$TOKEN_MAP" TF_DS_STREAMS="$STREAMS"
      TF_DS_ROUND_ROWS="$ROUND_ROWS" TENSORFOLD_HIP_KERNELS="$KIT" TF_DS_HC_SIDE="$HC_SIDE" TF_DS_ENGRAM_AIO="$ENGRAM_AIO"
      TF_TOP_K_MAX="$TOP_K_MAX" TF_SEED_RANDOM="$SEED_RANDOM" TF_DS_L2_PREFETCH="$L2_PREFETCH" TF_DS_POOL="$POOL" TF_DS_ATTN_SIDE="$ATTN_SIDE"
      TF_DSV41_SCHEMA_PROMPT="$SCHEMA_PROMPT")
    if [ "$DONE_TIMES" = 1 ]; then SERVE_ENV+=(TF_DONE_TIMES=1); fi
    if [ -n "${SSE_KEEPALIVE:-}" ] && [ "$SSE_KEEPALIVE" != 0 ]; then
      SERVE_ENV+=(TENSORFOLD_SSE_KEEPALIVE="$SSE_KEEPALIVE")
    fi
  fi
}

# serve_lanes_cmd: SERVE_CMD, tf-dsv41-lanes for this rank with the configuration's engine settings (rank 1's serving
# command; with rank 0 and --requests, the lane gate of the same configuration: qual/lane_gate.sh).
serve_lanes_cmd() {
  SERVE_CMD=("$BIN/tf-dsv41-lanes" "$MODEL_DIR" "$RANK_CACHE" "$RANK" "$WORLD" "$MASTER_IP" "$TP_PORT" "$DS_KIT"
    --pool "$POOL" --context "$CONTEXT" --streams "$STREAMS" --round-rows "$ROUND_ROWS" --drafts "$DRAFTS"
    --engram "$ENGRAM_DIR" --token-map "$TOKEN_MAP" --modalities "$MODALITIES" --hip-kit "$KIT"
    --arena-gib "$ARENA_GIB" --graphs "$GRAPHS" --side "$HC_SIDE" --aio "$ENGRAM_AIO" --prefetch "$L2_PREFETCH" --attn-side "$ATTN_SIDE")
  [ -n "$ROUND_MS" ] && SERVE_CMD+=(--round-ms "$ROUND_MS")
  [ -n "$DRAFT_MS" ] && SERVE_CMD+=(--draft-ms "$DRAFT_MS")
  if [ "$MODALITIES" = text_image ] && [ -n "$MAX_IMAGE_TOKENS" ]; then SERVE_CMD+=(--image-tokens "$MAX_IMAGE_TOKENS"); fi
  return 0
}

# serve_cmd: SERVE_CMD, the rank's argv. Rank 1's --pool, --context, --streams, --round-rows and --graphs are rank 0's
# TF_DS_POOL, --context, TF_DS_STREAMS, TF_DS_ROUND_ROWS and TF_DS_GRAPHS (upstream #25), from the same variables
# (tf-dsv41-lanes reads --graphs, --side, --aio, --prefetch and --attn-side, not TF_DS_GRAPHS, TF_DS_HC_SIDE,
# TF_DS_ENGRAM_AIO, TF_DS_L2_PREFETCH and TF_DS_ATTN_SIDE); rank 1's --image-tokens is rank 0's TF_DS_IMAGE_TOKENS
# (MAX_IMAGE_TOKENS, text_image only).
serve_cmd() {
  if [ "$RANK" = 0 ]; then
    SERVE_CMD=("$BIN/tensorfold-native" serve "$MODEL_DIR" --host "$SERVE_HOST" --port "$SERVE_PORT" --name "$SERVE_NAME"
      --context "$CONTEXT" --parallel "$PARALLEL" --max-tokens "$MAX_TOKENS" --temperature "$TEMPERATURE"
      --prompt-cache-gib "$PROMPT_CACHE_GIB" --no-update-check)
    [ "$THINKING" = 1 ] && SERVE_CMD+=(--thinking) || SERVE_CMD+=(--no-thinking)
    [ "$LOOP_GUARD" = 1 ] && SERVE_CMD+=(--loop-guard)
    # (0: the flag is left out, the argv of a build without it)
    awk -v t="$DRAFT_TEMPERATURE" 'BEGIN { exit !(t > 0) }' && SERVE_CMD+=(--draft-temperature "$DRAFT_TEMPERATURE")
    [ "$DRAFTS" = 1 ] || SERVE_CMD+=(--no-drafts)
    # (empty: the flag is left out, the server's default)
    [ -z "$MAX_IMAGES" ] || SERVE_CMD+=(--vision-max-images "$MAX_IMAGES")
    # (0: the flag is left out, the argv of a build without it)
    [ "$IMAGE_MEMO" = 0 ] || SERVE_CMD+=(--vision-image-memo "$IMAGE_MEMO")
    # (empty: the flag is left out; the argv has the file's path, never a key)
    [ -z "$API_KEY_FILE" ] || SERVE_CMD+=(--api-key-file "$API_KEY_FILE")
  else
    serve_lanes_cmd
    [ -n "${LOGITS_SHA:-}" ] && SERVE_CMD+=(--logits-sha "$LOGITS_SHA")
  fi
  return 0
}

# serve_resolved FILE: the resolved configuration and this box's identities (what ran, from which bytes).
serve_resolved() {
  python3 - "$1" "$RANK" "$(hostname)" "$SERVE_CONF" "$DEPLOY_DIR" "$KIT" "$RANK_CACHE" "${SERVE_CMD[@]}" -- "${SERVE_ENV[@]}" <<'PY'
import hashlib, json, os, sys, time
out, rank, host, conf, deploy, kit, cache = sys.argv[1:8]
rest = sys.argv[8:]
cut = rest.index("--")
cmd, env = rest[:cut], rest[cut + 1:]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
dep = json.load(open(os.path.join(deploy, "DEPLOY.json")))
caches = sorted(n for n in os.listdir(cache) if n.startswith(f"rank{rank}of"))
json.dump({
    "schema": "tf-port-serve/1", "rank": int(rank), "host": host, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "config": conf, "config_sha256": sha(conf), "deploy": {"dir": os.path.realpath(deploy), "commit": dep.get("commit"), "tree": dep.get("tree")},
    "binary_sha256": sha(cmd[0]), "kit_manifest_sha256": sha(os.path.join(kit, "manifest.json")), "rank_cache_files": caches,
    "argv": cmd, "env": dict(e.split("=", 1) for e in env),
}, open(out, "w"), indent=1)
PY
}

# serve_unit NAME DIR: the transient user unit's name for a run's process (SPAWN_UNIT=1): tfp-NAME-<run id>.
serve_unit() { echo "tfp-$1-$(basename "$2" | tr -dc '0-9A-Za-z' | tail -c 24)"; }

# serve_unit_start UNIT LOG CMD...: CMD as the transient user unit UNIT (its output appended to LOG, cwd the log's
# directory), outside the caller's session: logind's KillUserProcesses=yes ends a session's processes with the session,
# a unit under the user manager stays. The unit's main process is CMD; nothing stops it but the caller (serve_stop,
# serve_lock_release), and a finished unit is collected.
serve_unit_start() {
  local unit=$1 log=$2; shift 2
  systemctl --user reset-failed "$unit" >/dev/null 2>&1 || true
  systemd-run --user --quiet --collect --unit "$unit" -p WorkingDirectory="$(dirname "$log")" \
    -p StandardOutput=append:"$log" -p StandardError=append:"$log" -- "$@" ||
    die "systemd-run --user could not start unit $unit on $(hostname) (SPAWN_UNIT=1 needs a user manager)"
}

# serve_spawn PIDFILE LOG LOCKED: start SERVE_CMD with exactly SERVE_ENV in the background (on ENGINE_CPUS when set),
# under this box's GPU lock unless LOCKED is 1 (the caller holds it); PIDFILE gets the rank's own pid (not the lock
# wrapper's: a signal to it reaches the rank), written once the lock is held and the rank starts. SPAWN_UNIT=1: the
# rank runs as the transient user unit tfp-rank<R>-<run id> instead of a nohup'd child of this session.
serve_spawn() {
  local pidfile=$1 log=$2 locked=$3 lock=() pin=() wrap=() wv=WRAP$RANK
  [ "$locked" = 1 ] || lock=(flock -w "$LOCK_WAIT_S" /var/tmp/halo-gpu.lock)
  [ -n "${ENGINE_CPUS:-}" ] && pin=(taskset -c "$ENGINE_CPUS")
  [ -n "${!wv:-}" ] && read -ra wrap <<< "${!wv}"
  rm -f "$pidfile"
  local i
  if [ "$SPAWN_UNIT" = 1 ]; then
    local unit; unit=$(serve_unit "rank$RANK" "$(dirname "$pidfile")")
    : > "$log"
    serve_unit_start "$unit" "$log" "${lock[@]}" "$SERVE_TOOLS/pidexec.sh" "$pidfile" "${pin[@]}" env -i "${SERVE_ENV[@]}" "${wrap[@]}" "${SERVE_CMD[@]}"
    for i in $(seq 1 "$LOCK_WAIT_S"); do
      [ -s "$pidfile" ] && return 0
      systemctl --user is-active --quiet "$unit" || die "the rank did not start (unit $unit ended: lock wait or exec failed; $log)"
      sleep 1
    done
    systemctl --user stop "$unit" >/dev/null 2>&1 || true
    die "the GPU lock on $(hostname) was not free within ${LOCK_WAIT_S}s"
  fi
  # in the run's directory (the log's): the deployment is read-only, and a wrapper (rocprofv3) writes beside it
  (cd "$(dirname "$log")" && exec nohup "${lock[@]}" sh -c 'echo $$ > "$0"; exec "$@"' "$pidfile" "${pin[@]}" env -i "${SERVE_ENV[@]}" "${wrap[@]}" "${SERVE_CMD[@]}") </dev/null >"$log" 2>&1 &
  local wrapper=$!
  for i in $(seq 1 "$LOCK_WAIT_S"); do
    [ -s "$pidfile" ] && return 0
    kill -0 "$wrapper" 2>/dev/null || die "the rank did not start (lock wait or exec failed; $log)"
    sleep 1
  done
  die "the GPU lock on $(hostname) was not free within ${LOCK_WAIT_S}s"
}

# serve_latest: the latest run's id on this box (RUN_ROOT/latest points at it), or nothing.
serve_latest() { basename "$(readlink "$RUN_ROOT/latest" 2>/dev/null)" 2>/dev/null || true; }

# serve_pid FILE: the live pid in FILE, or nothing.
serve_pid() { [ -f "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null && cat "$1"; return 0; }

# serve_stop PIDFILE NAME: SIGTERM, then SIGKILL after STOP_TIMEOUT_S.
serve_stop() {
  local pid; pid=$(serve_pid "$1")
  [ -n "$pid" ] || { echo "$2: not running"; return 0; }
  kill -TERM "$pid"
  local i
  for i in $(seq 1 "$STOP_TIMEOUT_S"); do kill -0 "$pid" 2>/dev/null || { echo "$2: stopped ($pid)"; return 0; }; sleep 1; done
  kill -KILL "$pid" 2>/dev/null || true
  echo "$2: killed after ${STOP_TIMEOUT_S}s ($pid)"
}

# serve_lock_hold DIR [WAIT_S]: hold this box's GPU lock for the run (a holder process; its pid in DIR/lock.pid once
# held), waiting at most WAIT_S (default LOCK_WAIT_S); a holder that did not get it in time is taken down, never left.
# The holder (lock_watch.sh) lets the lock go when this box's rank (DIR/rank<R>.pid) ends, also when nothing stopped it.
serve_lock_hold() {
  local dir=$1 wait=${2:-$LOCK_WAIT_S} i
  rm -f "$dir/lock.pid"
  [ -n "$(serve_pid "$dir/rank$RANK.pid")" ] || rm -f "$dir/rank$RANK.pid"  # an earlier rank's, in a reused run dir
  if [ "$SPAWN_UNIT" = 1 ]; then  # the holder as a unit (tfp-lock<R>-<run id>): it must outlive this session too
    local unit; unit=$(serve_unit "lock$RANK" "$dir")
    serve_unit_start "$unit" "$dir/lock.log" flock -w "$wait" /var/tmp/halo-gpu.lock "$SERVE_TOOLS/pidexec.sh" "$dir/lock.pid" \
      "$SERVE_TOOLS/lock_watch.sh" "$dir/rank$RANK.pid"
    for i in $(seq 1 "$wait"); do
      [ -s "$dir/lock.pid" ] && return 0
      systemctl --user is-active --quiet "$unit" || break
      sleep 1
    done
    [ -s "$dir/lock.pid" ] && return 0
    systemctl --user stop "$unit" >/dev/null 2>&1 || true; rm -f "$dir/lock.pid"
    die "the GPU lock on $(hostname) was not free within ${wait}s"
  fi
  nohup flock -w "$wait" /var/tmp/halo-gpu.lock sh -c "echo \$\$ > '$dir/lock.pid'; exec '$SERVE_TOOLS/lock_watch.sh' '$dir/rank$RANK.pid'" \
    </dev/null >/dev/null 2>&1 &
  local holder=$!
  for i in $(seq 1 "$wait"); do
    [ -s "$dir/lock.pid" ] && return 0
    kill -0 "$holder" 2>/dev/null || break
    sleep 1
  done
  [ -s "$dir/lock.pid" ] && return 0
  # flock gave up, or got the lock just now: its child (the sleeping holder) and flock itself go
  pkill -P "$holder" 2>/dev/null; kill "$holder" 2>/dev/null; rm -f "$dir/lock.pid"
  die "the GPU lock on $(hostname) was not free within ${wait}s"
}

serve_lock_release() { local pid; pid=$(serve_pid "$1/lock.pid"); [ -n "$pid" ] && kill "$pid"; rm -f "$1/lock.pid"; return 0; }
