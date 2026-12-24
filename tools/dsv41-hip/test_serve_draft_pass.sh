#!/bin/bash
# test_serve_draft_pass.sh: serve_lib.sh's drafter pass keys (DRAFT_HEAD_ROWS, DRAFT_CONF, DRAFT_PREFETCH, DRAFT_CLOCK, DRAFT_MARGIN,
# DRAFT_VOCAB: TF_DS_<key> to both ranks when on, nothing when off). Host only: serve.conf with its paths pointed at a scratch deploy (DEPLOY.json and sparse RoPE
# tables), resolved by serve_load + serve_env in a subshell per case.
# Run: tools/dsv41-hip/test_serve_draft_pass.sh (exit 0 when every case passes).
set -u
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/deploy/ds-kit"
echo '{"commit": "70cfb8c"}' >"$tmp/deploy/DEPLOY.json"
for f in rope-plain-cos rope-plain-sin rope-compressed-cos rope-compressed-sin; do
  truncate -s $((16384 * 128)) "$tmp/deploy/ds-kit/$f.f32"
done
pass=0 fail=0

# resolve KEY=VALUE... (appended to serve.conf) for RANK; prints SERVE_ENV and SERVE_CMD one word a line, or the die
resolve() {
  local rank=$1; shift
  { cat "$here/serve.conf"; printf "DEPLOY_DIR='%s'\n" "$tmp/deploy"; printf '%s\n' "$@"; } >"$tmp/serve.conf"
  (
    export TF_SERVE_CONF=$tmp/serve.conf
    # shellcheck source=serve_lib.sh
    source "$here/serve_lib.sh"
    serve_load "$rank"
    serve_env
    if [ "$rank" = 1 ]; then serve_lanes_cmd; fi
    printf 'ENV %s\n' "${SERVE_ENV[@]}"
    [ "$rank" = 1 ] && printf 'CMD %s\n' "${SERVE_CMD[@]}"
    exit 0
  ) 2>&1
}

# check NAME WANT_STATUS PATTERN_PRESENT PATTERN_ABSENT RANK KEY=VALUE...: the resolution's exit status, a line it must
# print (grep -x; empty: none) and a line it must not print (grep -x; empty: none)
check() {
  local name=$1 want=$2 has=$3 hasnt=$4 rank=$5; shift 5
  local out st ok=1
  out=$(resolve "$rank" "$@"); st=$?
  if [ "$want" = 0 ] && [ "$st" != 0 ]; then ok=0; fi
  if [ "$want" != 0 ] && [ "$st" = 0 ]; then ok=0; fi
  if [ -n "$has" ] && ! grep -qxE -- "$has" <<<"$out"; then ok=0; fi
  if [ -n "$hasnt" ] && grep -qxE -- "$hasnt" <<<"$out"; then ok=0; fi
  if [ "$ok" = 1 ]; then
    pass=$((pass + 1)); echo "PASS $name"
  else
    fail=$((fail + 1)); echo "FAIL $name (status $st)"; sed 's/^/    /' <<<"$out" | tail -n 20
  fi
}

# onoff KEY [KEY=VALUE...]: a 0 / 1 key exported as TF_DS_KEY=1 to both ranks when on (with the other settings given)
onoff() {
  local key=$1 r; shift
  for r in 0 1; do
    check "$key off by default (rank $r)" 0 'ENV TF_DS_AUX=hip' "ENV TF_DS_$key=.*" "$r" "$@"
    check "a conf written before $key: off (rank $r)" 0 'ENV TF_DS_AUX=hip' "ENV TF_DS_$key=.*" "$r" "$@" "unset $key"
    check "$key=0 exports nothing (rank $r)" 0 'ENV TF_DS_AUX=hip' "ENV TF_DS_$key=.*" "$r" "$@" "$key=0"
    check "$key=1 reaches rank $r" 0 "ENV TF_DS_$key=1" '' "$r" "$@" "$key=1"
  done
  check "$key=2 refused" 1 ".*$key must be 0.* not 2" 'ENV .*' 0 "$@" "$key=2"
  check "$key=yes refused" 1 ".*$key must be 0.* not yes" 'ENV .*' 1 "$@" "$key=yes"
}

onoff DRAFT_CLOCK
onoff DRAFT_MARGIN
# one conf, two modes (serve.conf is sourced with RANK set): what the engines' handshake must refuse
for on in 0 1; do
  split="case \${RANK:-} in $on) DRAFT_MARGIN=1;; *) DRAFT_MARGIN=0;; esac"
  check "a conf that turns DRAFT_MARGIN on at rank $on alone: rank $on" 0 'ENV TF_DS_DRAFT_MARGIN=1' '' "$on" "$split"
  check "a conf that turns DRAFT_MARGIN on at rank $on alone: rank $((1 - on))" 0 'ENV TF_DS_AUX=hip' 'ENV TF_DS_DRAFT_MARGIN=.*' "$((1 - on))" "$split"
done
for r in 0 1; do
  check "DRAFT_PREFETCH off by default (rank $r)" 0 'ENV TF_DS_AUX=hip' 'ENV TF_DS_DRAFT_PREFETCH=.*' "$r" L2_PREFETCH=1
  check "a conf written before DRAFT_PREFETCH: off (rank $r)" 0 'ENV TF_DS_AUX=hip' 'ENV TF_DS_DRAFT_PREFETCH=.*' "$r" L2_PREFETCH=1 "unset DRAFT_PREFETCH"
  check "DRAFT_PREFETCH=0 exports nothing (rank $r)" 0 'ENV TF_DS_AUX=hip' 'ENV TF_DS_DRAFT_PREFETCH=.*' "$r" L2_PREFETCH=1 DRAFT_PREFETCH=0
  for v in 1 2; do check "DRAFT_PREFETCH=$v reaches rank $r" 0 "ENV TF_DS_DRAFT_PREFETCH=$v" '' "$r" L2_PREFETCH=1 DRAFT_PREFETCH=$v; done
done
for v in 3 yes; do check "DRAFT_PREFETCH=$v refused" 1 ".*DRAFT_PREFETCH must be 0, 1 or 2, not $v" 'ENV .*' 0 L2_PREFETCH=1 DRAFT_PREFETCH=$v; done
check "DRAFT_PREFETCH=2 without L2_PREFETCH refused" 1 ".*DRAFT_PREFETCH=2 needs L2_PREFETCH=1.*" 'ENV .*' 0 DRAFT_PREFETCH=2 L2_PREFETCH=0
check "DRAFT_PREFETCH=1 without L2_PREFETCH refused" 1 ".*DRAFT_PREFETCH=1 needs L2_PREFETCH=1.*" 'ENV .*' 0 DRAFT_PREFETCH=1 L2_PREFETCH=0
onoff DRAFT_HEAD_ROWS
check "DRAFT_HEAD_ROWS=check reaches rank 0" 0 'ENV TF_DS_DRAFT_HEAD_ROWS=check' '' 0 DRAFT_HEAD_ROWS=check
check "DRAFT_HEAD_ROWS=check reaches rank 1" 0 'ENV TF_DS_DRAFT_HEAD_ROWS=check' '' 1 DRAFT_HEAD_ROWS=check
check "DRAFT_HEAD_ROWS=check refused past 8 streams" 1 '.*DRAFT_HEAD_ROWS=check takes at most 8 STREAMS, not 9' 'ENV .*' 0 DRAFT_HEAD_ROWS=check STREAMS=9
onoff DRAFT_CONF
for r in 0 1; do check "DRAFT_CONF=check reaches rank $r" 0 'ENV TF_DS_DRAFT_CONF=check' '' "$r" DRAFT_CONF=check; done

list="DRAFT_VOCAB_FILE='\$HOME/order.txt'"
export HOME=$tmp # (the file's path is expanded on each box)
seq 0 4999 >"$tmp/order.txt"
for r in 0 1; do
  check "DRAFT_VOCAB off by default (rank $r)" 0 'ENV TF_DS_AUX=hip' 'ENV TF_DS_DRAFT_VOCAB.*' "$r"
  check "a conf written before DRAFT_VOCAB: off (rank $r)" 0 'ENV TF_DS_AUX=hip' 'ENV TF_DS_DRAFT_VOCAB.*' "$r" "unset DRAFT_VOCAB DRAFT_VOCAB_FILE"
  for v in 0 0,0; do check "DRAFT_VOCAB=$v exports nothing (rank $r)" 0 'ENV TF_DS_AUX=hip' 'ENV TF_DS_DRAFT_VOCAB.*' "$r" "$list" DRAFT_VOCAB=$v; done
  for v in 24576 4096 65536 0,24576 24576,0,8192; do check "DRAFT_VOCAB=$v reaches rank $r" 0 "ENV TF_DS_DRAFT_VOCAB=$v" '' "$r" "$list" DRAFT_VOCAB=$v; done
  check "DRAFT_VOCAB_FILE reaches rank $r" 0 "ENV TF_DS_DRAFT_VOCAB_FILE=$tmp/order.txt" '' "$r" "$list" DRAFT_VOCAB=24576
done
for v in 1 4032 24577 65600 0024576 24576, yes 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,24576; do check "DRAFT_VOCAB=$v refused" 1 ".*DRAFT_VOCAB must be 0 or a token count.* not $v" 'ENV .*' 0 "$list" DRAFT_VOCAB=$v; done
check "DRAFT_VOCAB without its file refused" 1 '.*DRAFT_VOCAB=24576 needs DRAFT_VOCAB_FILE.*' 'ENV .*' 0 DRAFT_VOCAB=24576
for v in order.txt ./order.txt '~/order.txt'; do
  check "DRAFT_VOCAB_FILE=$v refused: not absolute" 1 '.*DRAFT_VOCAB_FILE must be an absolute path, not .*order.txt' 'ENV .*' 0 DRAFT_VOCAB=24576 "DRAFT_VOCAB_FILE='$v'"
done
unset="DRAFT_VOCAB_FILE='\$NO_SUCH_VARIABLE/order.txt'"
for v in 0 0,0; do check "DRAFT_VOCAB=$v leaves its file's path alone" 0 'ENV TF_DS_AUX=hip' '.*(NO_SUCH_VARIABLE|DRAFT_VOCAB).*' 0 "$unset" DRAFT_VOCAB=$v; done
check "DRAFT_VOCAB with a path of an unset variable refused" 1 '.*NO_SUCH_VARIABLE: unbound variable' 'ENV .*' 0 "$unset" DRAFT_VOCAB=24576
check "DRAFT_VOCAB with COLL_BULK=rdma_dmabuf refused" 1 '.*DRAFT_VOCAB=24576 does not run with COLL_BULK=rdma_dmabuf.*' 'ENV .*' 0 "$list" DRAFT_VOCAB=24576 COLL_BULK=rdma_dmabuf
check "DRAFT_VOCAB with a missing file refused" 1 '.*rank 1: missing DRAFT_VOCAB_FILE .*/none' 'ENV .*' 1 DRAFT_VOCAB=24576 "DRAFT_VOCAB_FILE=$tmp/none"
check "DRAFT_VOCAB with DRAFT_HEAD_ROWS=check refused" 1 '.*DRAFT_VOCAB=24576 leaves DRAFT_HEAD_ROWS=check.*' 'ENV .*' 0 "$list" DRAFT_VOCAB=24576 DRAFT_HEAD_ROWS=check

echo "$pass passed, $fail failed"
[ "$fail" = 0 ]
