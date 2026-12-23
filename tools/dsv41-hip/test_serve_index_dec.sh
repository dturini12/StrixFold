#!/bin/bash
# test_serve_index_dec.sh: serve_lib.sh's INDEX_DEC (0, 1 or check) and INDEX_DEC_ROWS (2 to 16) keys: TF_DS_INDEX_DEC and
# TF_DS_INDEX_DEC_ROWS to both ranks when on, nothing when off. Host only: serve.conf with its paths pointed at a scratch
# deploy (DEPLOY.json and sparse RoPE tables), resolved by serve_load + serve_env in a subshell per case.
# Run: tools/dsv41-hip/test_serve_index_dec.sh (exit 0 when every case passes).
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
# TF_DS_INDEX_DEC* words of SERVE_ENV (status 0) or a pattern of the refusal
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
      [ "$(sed -n 's/^ENV \(TF_DS_INDEX_DEC\)/\1/p' <<<"$out" | paste -sd' ')" = "$has" ]; } || ok=0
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
  check "a conf written before the keys: off (rank $rank)" 0 '' $rank 'unset INDEX_DEC INDEX_DEC_ROWS'
  check "empty is off (rank $rank)" 0 '' $rank INDEX_DEC=
  check "rows alone switch nothing on (rank $rank)" 0 '' $rank INDEX_DEC_ROWS=3
  for v in 1 check; do
    check "INDEX_DEC=$v from 4 rows (rank $rank)" 0 "TF_DS_INDEX_DEC=$v TF_DS_INDEX_DEC_ROWS=4" $rank INDEX_DEC=$v
  done
  check "a conf without INDEX_DEC_ROWS: 4 (rank $rank)" 0 'TF_DS_INDEX_DEC=1 TF_DS_INDEX_DEC_ROWS=4' $rank INDEX_DEC=1 'unset INDEX_DEC_ROWS'
  for n in 2 3 16; do
    check "INDEX_DEC_ROWS=$n (rank $rank)" 0 "TF_DS_INDEX_DEC=1 TF_DS_INDEX_DEC_ROWS=$n" $rank INDEX_DEC=1 INDEX_DEC_ROWS=$n
  done
  for v in 2 on Check; do
    check "INDEX_DEC=$v refused (rank $rank)" 1 "INDEX_DEC must be 0, 1, or check, not $v" $rank INDEX_DEC=$v
  done
  for n in 0 1 17 x 04; do
    check "INDEX_DEC_ROWS=$n refused (rank $rank)" 1 "INDEX_DEC_ROWS must be a whole number of rows from 2 to 16, not $n" $rank INDEX_DEC_ROWS=$n
  done
done

echo "$pass passed, $fail failed"
[ "$fail" = 0 ]
