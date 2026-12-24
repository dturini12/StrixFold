#!/bin/bash
# test_serve_index_split_keys.sh: serve_lib.sh's INDEX_SPLIT_KEYS key (0, 1 or check): TF_DS_INDEX_SPLIT_KEYS to both ranks when on,
# nothing when off. Host only: serve.conf with its paths pointed at a scratch
# deploy (DEPLOY.json and sparse RoPE tables), resolved by serve_load + serve_env in a subshell per case.
# Run: tools/dsv41-hip/test_serve_index_split_keys.sh (exit 0 when every case passes).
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
# TF_DS_INDEX_SPLIT_KEYS words of SERVE_ENV (status 0) or a pattern of the refusal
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
      [ "$(sed -n 's/^ENV \(TF_DS_INDEX_SPLIT_KEYS\)/\1/p' <<<"$out" | paste -sd' ')" = "$has" ]; } || ok=0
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
  check "a conf written before the key: off (rank $rank)" 0 '' $rank 'unset INDEX_SPLIT_KEYS'
  check "empty is off (rank $rank)" 0 '' $rank INDEX_SPLIT_KEYS=
  check "0 beside the row split exports nothing (rank $rank)" 0 '' $rank ROUND_INDEX_ROWS=1 INDEX_SPLIT_KEYS=0
  for v in 1 check; do
    for r in 1 check; do
      check "INDEX_SPLIT_KEYS=$v with ROUND_INDEX_ROWS=$r (rank $rank)" 0 "TF_DS_INDEX_SPLIT_KEYS=$v" $rank ROUND_INDEX_ROWS=$r INDEX_SPLIT_KEYS=$v
    done
    for r in '' 0; do
      check "INDEX_SPLIT_KEYS=$v with ROUND_INDEX_ROWS='$r' refused (rank $rank)" 1 "INDEX_SPLIT_KEYS=$v needs ROUND_INDEX_ROWS=1" $rank ROUND_INDEX_ROWS=$r INDEX_SPLIT_KEYS=$v
    done
  done
  for v in 1 check; do
    for k in INDEX_DEC INDEX_TILE_SELECT; do
      check "INDEX_SPLIT_KEYS=$v with $k=1 (rank $rank)" 0 "TF_DS_INDEX_SPLIT_KEYS=$v" $rank ROUND_INDEX_ROWS=1 INDEX_SPLIT_KEYS=$v $k=1
      check "INDEX_SPLIT_KEYS=$v with $k=check refused (rank $rank)" 1 "INDEX_SPLIT_KEYS=$v does not run beside" $rank ROUND_INDEX_ROWS=1 INDEX_SPLIT_KEYS=$v $k=check
    done
  done
  for v in 2 on Check; do
    check "INDEX_SPLIT_KEYS=$v refused (rank $rank)" 1 "INDEX_SPLIT_KEYS must be 0, 1, or check, not $v" $rank ROUND_INDEX_ROWS=1 INDEX_SPLIT_KEYS=$v
  done
done

echo "$pass passed, $fail failed"
[ "$fail" = 0 ]
