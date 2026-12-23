#!/bin/bash
# test_serve_done_times.sh: serve_lib.sh's DONE_TIMES key (0 or 1; TF_DONE_TIMES=1 to rank 0 when on, nothing when
# off). Host only: serve.conf with its paths pointed at a scratch deploy (DEPLOY.json and sparse RoPE tables), resolved
# by serve_load + serve_env (+ rank 1's argv) in a subshell per case.
# Run: tools/dsv41-hip/test_serve_done_times.sh (exit 0 when every case passes).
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

check "off by default: no TF_DONE_TIMES (rank 0)" 0 'ENV TF_DS_AUX=hip' 'ENV TF_DONE_TIMES.*' 0
check "off by default: no TF_DONE_TIMES (rank 1)" 0 'ENV TF_DS_AUX=hip' 'ENV TF_DONE_TIMES.*' 1
check "a conf written before the key: off" \
  0 'ENV TF_DS_AUX=hip' 'ENV TF_DONE_TIMES.*' 0 'unset DONE_TIMES'
check "DONE_TIMES=0 exports nothing" 0 'ENV TF_DS_AUX=hip' 'ENV TF_DONE_TIMES.*' 0 DONE_TIMES=0
check "DONE_TIMES=1 reaches rank 0" 0 'ENV TF_DONE_TIMES=1' '' 0 DONE_TIMES=1
check "DONE_TIMES=1 leaves rank 1 as it was (no server there)" 0 'ENV TF_DS_AUX=hip' 'ENV TF_DONE_TIMES.*' 1 DONE_TIMES=1
check "DONE_TIMES=2 refused" 1 '.*DONE_TIMES must be 0 or 1, not 2' 'ENV .*' 0 DONE_TIMES=2
check "DONE_TIMES=yes refused" 1 '.*DONE_TIMES must be 0 or 1, not yes' 'ENV .*' 1 DONE_TIMES=yes

echo "$pass passed, $fail failed"
[ "$fail" = 0 ]
