#!/bin/bash
# test_serve_head_argmax.sh: serve_lib.sh's HEAD_ARGMAX (empty, 0, 1 or check; to both ranks as TF_DS_HEAD_ARGMAX when
# set) and L2_PREFETCH_MODE / L2_PREFETCH_BLOCKS (a touch flavour name; 1..64; to both ranks when set) keys. Host only:
# serve.conf with its paths pointed at a scratch deploy (DEPLOY.json and sparse RoPE tables), resolved by serve_load +
# serve_env in a subshell per case. Run: tools/dsv41-hip/test_serve_head_argmax.sh (exit 0 when every case passes).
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

check "HEAD_ARGMAX empty by default: no TF_DS_HEAD_ARGMAX (rank 0)" 0 'ENV TF_DS_AUX=hip' 'ENV TF_DS_HEAD_ARGMAX.*' 0
check "HEAD_ARGMAX empty by default: no TF_DS_HEAD_ARGMAX (rank 1)" 0 'ENV TF_DS_AUX=hip' 'ENV TF_DS_HEAD_ARGMAX.*' 1
check "a conf written before the keys: none of them" 0 'ENV TF_DS_AUX=hip' 'ENV TF_DS_(HEAD_ARGMAX|L2_PREFETCH_MODE|L2_PREFETCH_BLOCKS).*' 0 'unset HEAD_ARGMAX L2_PREFETCH_MODE L2_PREFETCH_BLOCKS'
for v in 0 1 check; do
  check "HEAD_ARGMAX=$v reaches rank 0" 0 "ENV TF_DS_HEAD_ARGMAX=$v" '' 0 HEAD_ARGMAX=$v
  check "HEAD_ARGMAX=$v reaches rank 1" 0 "ENV TF_DS_HEAD_ARGMAX=$v" '' 1 HEAD_ARGMAX=$v
done
check "HEAD_ARGMAX=2 refused" 1 '.*HEAD_ARGMAX must be empty, 0, 1, or check, not 2' 'ENV .*' 0 HEAD_ARGMAX=2
check "HEAD_ARGMAX=on refused" 1 '.*HEAD_ARGMAX must be empty, 0, 1, or check, not on' 'ENV .*' 1 HEAD_ARGMAX=on
check "L2_PREFETCH_MODE / _BLOCKS empty by default" 0 'ENV TF_DS_AUX=hip' 'ENV TF_DS_L2_PREFETCH_(MODE|BLOCKS).*' 0
check "L2_PREFETCH_MODE=plain reaches rank 0" 0 'ENV TF_DS_L2_PREFETCH_MODE=plain' '' 0 L2_PREFETCH_MODE=plain
check "L2_PREFETCH_MODE=line reaches rank 1" 0 'ENV TF_DS_L2_PREFETCH_MODE=line' '' 1 L2_PREFETCH_MODE=line
check "L2_PREFETCH_MODE=fast refused" 1 '.*L2_PREFETCH_MODE must be empty or plain.*not fast' 'ENV .*' 0 L2_PREFETCH_MODE=fast
check "L2_PREFETCH_BLOCKS=40 reaches rank 0" 0 'ENV TF_DS_L2_PREFETCH_BLOCKS=40' '' 0 L2_PREFETCH_BLOCKS=40
check "L2_PREFETCH_BLOCKS=64 reaches rank 1" 0 'ENV TF_DS_L2_PREFETCH_BLOCKS=64' '' 1 L2_PREFETCH_BLOCKS=64
check "L2_PREFETCH_BLOCKS=1 allowed" 0 'ENV TF_DS_L2_PREFETCH_BLOCKS=1' '' 0 L2_PREFETCH_BLOCKS=1
for v in 0 65 08 x; do
  check "L2_PREFETCH_BLOCKS=$v refused" 1 ".*L2_PREFETCH_BLOCKS must be empty or 1..64, not $v" 'ENV .*' 0 L2_PREFETCH_BLOCKS=$v
done

echo "$pass passed, $fail failed"
[ "$fail" = 0 ]
