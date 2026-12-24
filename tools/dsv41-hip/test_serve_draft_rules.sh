#!/bin/bash
# test_serve_draft_rules.sh: serve_lib.sh's KEEP_DRAFTS, RATE_BLEND, COPY_MATCH and COPY_TAIL keys (0 or 1; TF_LANES_KEEP_DRAFTS=1 and
# TF_LANES_RATE_BLEND=1 to rank 0 when on, nothing when off). Host only: serve.conf with its paths pointed at a scratch deploy (DEPLOY.json and
# sparse RoPE tables), resolved by serve_load + serve_env (+ rank 1's argv) in a subshell per case.
# Run: tools/dsv41-hip/test_serve_draft_rules.sh (exit 0 when every case passes).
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

for key in KEEP_DRAFTS RATE_BLEND; do
  check "$key off by default (rank 0)" 0 'ENV TF_DS_AUX=hip' "ENV TF_LANES_$key.*" 0
  check "a conf written before $key: off" 0 'ENV TF_DS_AUX=hip' "ENV TF_LANES_$key.*" 0 "unset $key"
  check "$key=0 exports nothing" 0 'ENV TF_DS_AUX=hip' "ENV TF_LANES_$key.*" 0 "$key=0"
  check "$key=1 reaches rank 0" 0 "ENV TF_LANES_$key=1" '' 0 "$key=1"
  check "$key=1 leaves rank 1 alone" 0 'ENV TF_DS_AUX=hip' "ENV TF_LANES_$key.*" 1 "$key=1"
  check "$key=2 refused" 1 ".*$key must be 0 or 1, not 2" 'ENV .*' 0 "$key=2"
  check "$key=yes refused" 1 ".*$key must be 0 or 1, not yes" 'ENV .*' 1 "$key=yes"
done
check "KEEP_DRAFTS=1 alone leaves RATE_BLEND off" 0 'ENV TF_LANES_KEEP_DRAFTS=1' 'ENV TF_LANES_RATE_BLEND.*' 0 KEEP_DRAFTS=1
check "RATE_BLEND=1 alone leaves KEEP_DRAFTS off" 0 'ENV TF_LANES_RATE_BLEND=1' 'ENV TF_LANES_KEEP_DRAFTS.*' 0 RATE_BLEND=1

key=COPY_MATCH
check "$key is 8 by default and exports nothing" 0 'ENV TF_DS_AUX=hip' "ENV TF_LANES_$key.*" 0
check "a conf written before $key: nothing" 0 'ENV TF_DS_AUX=hip' "ENV TF_LANES_$key.*" 0 "unset $key"
check "$key=8 exports nothing" 0 'ENV TF_DS_AUX=hip' "ENV TF_LANES_$key.*" 0 "$key=8"
for v in 4 16 64 off 8,16,off; do
  check "$key=$v reaches rank 0" 0 "ENV TF_LANES_$key=$v" '' 0 "$key=$v"
  check "$key=$v leaves rank 1 alone" 0 'ENV TF_DS_AUX=hip' "ENV TF_LANES_$key.*" 1 "$key=$v"
done
for v in 0 3 65 08 on 8, ,8 8,3 8,,16 8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8; do check "$key=$v refused" 1 ".*$key must be .*, not $v" 'ENV .*' 0 "$key=$v"; done

key=COPY_TAIL
check "$key is 0 by default and exports nothing" 0 'ENV TF_DS_AUX=hip' "ENV TF_LANES_$key.*" 0
check "a conf written before $key: nothing" 0 'ENV TF_DS_AUX=hip' "ENV TF_LANES_$key.*" 0 "unset $key"
for v in 0 0,0; do check "$key=$v exports nothing" 0 'ENV TF_DS_AUX=hip' "ENV TF_LANES_$key.*" 0 "$key=$v"; done
check "$key=5 reaches rank 0" 0 "ENV TF_LANES_$key=5" '' 0 COPY_MATCH=off "$key=5"
check "$key=5 leaves rank 1 alone" 0 'ENV TF_DS_AUX=hip' "ENV TF_LANES_$key.*" 1 COPY_MATCH=off "$key=5"
check "$key=0,0,5 beside COPY_MATCH=16,off,off reaches rank 0" 0 "ENV TF_LANES_$key=0,0,5" '' 0 COPY_MATCH=16,off,off "$key=0,0,5"
check "$key=0,5 beside COPY_MATCH=16,off reaches rank 0" 0 "ENV TF_LANES_$key=0,5" '' 0 COPY_MATCH=16,off "$key=0,5"
for v in 6 -1 05 off 0, ,5 "0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,5"; do check "$key=$v refused" 1 ".*$key must be .*, not $v" 'ENV .*' 0 COPY_MATCH=off "$key=$v"; done
for v in 5 0,5 5,0,0; do check "$key=$v refused beside COPY_MATCH=16,off,off" 1 ".*$key=$v needs COPY_MATCH=off .*" 'ENV .*' 0 COPY_MATCH=16,off,off "$key=$v"; done
check "$key=5 refused beside COPY_MATCH=8" 1 ".*$key=5 needs COPY_MATCH=off .*" 'ENV .*' 0 "$key=5"

echo "$pass passed, $fail failed"
[ "$fail" = 0 ]
