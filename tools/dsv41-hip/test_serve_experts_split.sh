#!/bin/bash
# test_serve_experts_split.sh: serve_lib.sh's EXPERTS_SPLIT_ROWS key (0, or L,D rows): TF_DS_EXPERTS_SPLIT_ROWS to both ranks when on,
# nothing when off. Host only: serve.conf with its paths pointed at a scratch
# deploy (DEPLOY.json and sparse RoPE tables), resolved by serve_load + serve_env in a subshell per case.
# Run: tools/dsv41-hip/test_serve_experts_split.sh (exit 0 when every case passes).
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

# check NAME WANT_STATUS WANT RANK KEY=VALUE...: the exit status of serve_env on serve.conf plus those keys, and the
# TF_DS_EXPERTS_SPLIT_ROWS words of SERVE_ENV (status 0) or a pattern of the refusal
check() {
  local name=$1 want=$2 has=$3 rank=$4 out st ok=1; shift 4
  { cat "$here/serve.conf"; printf "DEPLOY_DIR='%s'\n" "$tmp/deploy"; printf '%s\n' "$@"; } >"$tmp/serve.conf"
  out=$( (
    export TF_SERVE_CONF=$tmp/serve.conf
    # shellcheck source=serve_lib.sh
    source "$here/serve_lib.sh"
    serve_load "$rank"
    serve_env
    printf 'ENV %s\n' "${SERVE_ENV[@]}"
    exit 0
  ) 2>&1 ); st=$?
  if [ "$want" = 0 ]; then
    { [ "$st" = 0 ] && grep -q '^ENV TF_DS_AUX=' <<<"$out" &&
      [ "$(sed -n 's/^ENV \(TF_DS_EXPERTS_SPLIT_ROWS\)/\1/p' <<<"$out" | paste -sd' ')" = "$has" ]; } || ok=0
  else
    { [ "$st" != 0 ] && grep -q -- "$has" <<<"$out"; } || ok=0
  fi
  if [ "$ok" = 1 ]; then
    pass=$((pass + 1)); echo "PASS $name"
  else
    fail=$((fail + 1)); echo "FAIL $name (status $st)"; sed 's/^/    /' <<<"$out" | tail -n 20
  fi
}

for rank in 0 1; do
  check "off by default (rank $rank)" 0 '' $rank
  check "a conf written before the key: off (rank $rank)" 0 '' $rank 'unset EXPERTS_SPLIT_ROWS'
  check "empty is off (rank $rank)" 0 '' $rank EXPERTS_SPLIT_ROWS=
  for v in 12,8 0,8 12,0 63,1; do
    check "EXPERTS_SPLIT_ROWS=$v (rank $rank)" 0 "TF_DS_EXPERTS_SPLIT_ROWS=$v" $rank EXPERTS_SPLIT_ROWS=$v
  done
  for v in 12 1 , 12, ,8 64,0 0,64 12,8,4 check 012,8; do
    check "EXPERTS_SPLIT_ROWS=$v refused (rank $rank)" 1 "EXPERTS_SPLIT_ROWS must be 0 or L,D, each a whole number of rows from 0 to 63, not $v" $rank EXPERTS_SPLIT_ROWS=$v
  done
  for v in 0 0,0; do
    check "EXPERTS_SPLIT_ROWS=$v is off (rank $rank)" 0 '' $rank EXPERTS_SPLIT_ROWS=$v
    check "EXPERTS_SPLIT_ROWS=$v beside EXPERTS_FUSED=0 is off (rank $rank)" 0 '' $rank EXPERTS_SPLIT_ROWS=$v EXPERTS_FUSED=0
  done
  check "beside EXPERTS_FUSED=0 refused (rank $rank)" 1 "EXPERTS_SPLIT_ROWS must be 0" $rank EXPERTS_SPLIT_ROWS=12,8 EXPERTS_FUSED=0
done

echo "$pass passed, $fail failed"
[ "$fail" = 0 ]
