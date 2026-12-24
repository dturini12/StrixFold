#!/bin/bash
# test_serve_coll_fold.sh: serve_lib.sh's COLL_FOLD_HCPRE2 (0 or 1) and COLL_FOLD_LATE (0 or a row count) keys:
# TF_COLL_FOLD_HCPRE2 and TF_COLL_FOLD_LATE to both ranks when on, nothing when off. Host only: serve.conf with its paths pointed at a scratch
# deploy (DEPLOY.json and sparse RoPE tables), resolved by serve_load + serve_env in a subshell per case.
# Run: tools/dsv41-hip/test_serve_coll_fold.sh (exit 0 when every case passes).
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
# TF_COLL_FOLD_ words of SERVE_ENV (status 0) or a pattern of the refusal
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
      [ "$(sed -n 's/^ENV \(TF_COLL_FOLD_\)/\1/p' <<<"$out" | paste -sd' ')" = "$has" ]; } || ok=0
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
  check "a conf written before the key: off (rank $rank)" 0 '' $rank 'unset COLL_FOLD_HCPRE2'
  check "empty is off (rank $rank)" 0 '' $rank COLL_FOLD_HCPRE2= HC_SIDE=0 HC_INLINE=1
  check "0 exports nothing (rank $rank)" 0 '' $rank COLL_FOLD_HCPRE2=0 HC_SIDE=0 HC_INLINE=1
  check "COLL_FOLD_HCPRE2=1 (rank $rank)" 0 "TF_COLL_FOLD_HCPRE2=1" $rank COLL_FOLD_HCPRE2=1 HC_SIDE=0 HC_INLINE=1
  check "refused with the side work (rank $rank)" 1 "COLL_FOLD_HCPRE2=1 needs HC_INLINE=1" $rank COLL_FOLD_HCPRE2=1 HC_INLINE=0
  for v in 2 on check; do
    check "COLL_FOLD_HCPRE2=$v refused (rank $rank)" 1 "COLL_FOLD_HCPRE2 must be 0 or 1, not $v" $rank COLL_FOLD_HCPRE2=$v
  done
  on="COLL_FOLD_HCPRE2=1 HC_SIDE=0 HC_INLINE=1"
  # shellcheck disable=SC2086
  {
    check "COLL_FOLD_LATE off beside the fold (rank $rank)" 0 "TF_COLL_FOLD_HCPRE2=1" $rank $on COLL_FOLD_LATE=0
    check "COLL_FOLD_LATE empty is off (rank $rank)" 0 "TF_COLL_FOLD_HCPRE2=1" $rank $on COLL_FOLD_LATE=
    for v in 1 3 64; do
      check "COLL_FOLD_LATE=$v (rank $rank)" 0 "TF_COLL_FOLD_HCPRE2=1 TF_COLL_FOLD_LATE=$v" $rank $on COLL_FOLD_LATE=$v
    done
    check "COLL_FOLD_LATE without the fold refused (rank $rank)" 1 "COLL_FOLD_LATE=3 needs COLL_FOLD_HCPRE2=1" $rank HC_SIDE=0 HC_INLINE=1 COLL_FOLD_LATE=3
    check "COLL_FOLD_LATE over tcp_host refused (rank $rank)" 1 "COLL_FOLD_LATE=3 needs COLL_KIND=proxy" $rank $on COLL_FOLD_LATE=3 COLL_KIND=host GRAPHS=0 COLL_PIECE_KIB=0
    for v in 65 100 03 on -1; do
      check "COLL_FOLD_LATE=$v refused (rank $rank)" 1 "COLL_FOLD_LATE must be 0 or a row count from 1 to 64, not $v" $rank $on COLL_FOLD_LATE=$v
    done
  }
done

echo "$pass passed, $fail failed"
[ "$fail" = 0 ]
