"""Analysis of x_decode_index.py results (CSV or JSONL): per-cell speedup table, the >= 2x microbench
gate at realistic long-context multi-row shapes, A-vs-B order comparison, and conversion of measured
per-row savings to round ms / % with the LEDGER denominators (solo and 4-stream separately).

Phase 2 harness fixes (cx2 M3, M6):
  * The analyzer enumerates the required matrix itself -- contexts x layouts x cases x orders
    (Order A required; Order B comparison rows are reported separately and never feed the
    BIT-IDENTICAL / correctness gate).  Missing cells, failed launch/overwrite checks,
    non-finite or non-positive timings, scrubbed/eager-only timing without graph-batch gap
    evidence, or mismatched input/artifact identity (hsaco sha256, kit sha256, commit, input
    sha256/seed) make the gate INCOMPLETE, never PASS.
  * PASS requires the unchanged >= 2x gate at R=4-6 solo AND R=15/16 shared four-stream for
    contexts 76K-312K (per case and layer-weighted), solo and shared reported separately,
    plus a pointer to a passing correctness run (`t_hipdecode.py` result file) with the same
    Order A hsaco sha256.

Gate (LEDGER.md, owner constraint, not lowered):
  >= 2x kernel speedup vs Triton at realistic long-context multi-row shapes:
  R = 4 or 6 solo stream AND R = 15 or 16 with four streams, for contexts >= 76K.
  We require it per layer case present at those contexts (a, b, d) AND on the layer-weighted mix.

Round conversion:
  s_row(case) = (T_tri(case,R,C) - T_hip(case,R,C)) / R                    [ms/row for that case]
  s_round_direct(R,C) = R * sum_case w_case * s_row(case)
  s_round_ledger     = n_rows_LEDGER * sum_case w_case * s_row(case)
  pct = 100 * s_round / T_round_LEDGER
  T_round_LEDGER solo = 56.87 ms; four-stream = 117.60 ms (derived from LEDGER +5% decode 5.60
  ms/round with T*g/(1+g), g=0.05; errata-reconciliation.md gives 117.6030 ms [projection]).
  Solo and 4-stream are reported separately; never added or blended.
"""

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

GATE_MIN_CONTEXT = 76 * 1024
GATE_MIN_THRESHOLD = 2.0          # fixed owner gate; CLI/programmatic thresholds below this are refused
WEIGHTS = {"a": 3, "b": 1, "d": 4}
SOLO_ROWS = (4, 6)
FOUR_ROWS = (15, 16)
FOUR_STREAMS = 4

# Required matrix enumerated independently of the records present.
REQUIRED_CONTEXTS = (
    ("16K", 16 * 1024),
    ("76K", 76 * 1024),
    ("100K", 100 * 1024),
    ("156K", 156 * 1024),
    ("262K", 262 * 1024),
    ("312K", 312 * 1024),
)
REQUIRED_LAYOUTS = (
    "solo_r1", "solo_r2", "solo_r4", "solo_r6", "solo_r8", "solo_r16",
    "four_4444", "four_4443", "hetero_4444",
)
REQUIRED_ORDERS = ("A",)
GATE_LAYOUTS = ("solo_r4", "solo_r6", "four_4444", "four_4443")
GATE_CASES = ("a", "b", "d")
HETERO_LAYOUT = "hetero_4444"


def cases_for_context(context):
    # At 16K bucket (16384 keys <= candidate pool) post-source layers use candidate mask c;
    # at >=76K they use candidate blocks d.  This mirrors the production config.
    return ("a", "b", "c") if int(context) <= 16384 else ("a", "b", "d")


def required_cells():
    """Enumerated required cell keys: (order, cell, layout, context_label, context)."""
    out = []
    for order in REQUIRED_ORDERS:
        for layout in REQUIRED_LAYOUTS:
            for label, ctx in REQUIRED_CONTEXTS:
                for c in cases_for_context(ctx):
                    out.append((order, c, layout, label, ctx))
    return out


def required_gate_shapes(min_context=GATE_MIN_CONTEXT):
    return [(layout, label, ctx) for label, ctx in REQUIRED_CONTEXTS if ctx >= min_context
            for layout in GATE_LAYOUTS]


def _f(v):
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    if s == "" or s.lower() in ("none", "nan", "n/a"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _i(v):
    x = _f(v)
    return None if x is None or not math.isfinite(x) else int(round(x))


def _b(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s == "" or s == "none":
        return None
    return s in ("1", "true", "yes", "pass")


def _sha_text(v):
    if v is None:
        return ""
    if isinstance(v, (list, tuple, set)):
        return ",".join(str(x).strip() for x in v if str(x).strip())
    return str(v).strip()


def _sha_set(v):
    return set(x for x in _sha_text(v).split(",") if x)


def parse_row(raw):
    """Normalize a CSV or JSONL cell record (keeps invalid timings so they can be reported)."""
    cell = raw.get("cell", raw.get("case"))
    if cell is None:
        return None
    cell = str(cell).strip()
    if cell not in ("a", "b", "c", "d") and ":" in cell:
        cell = cell.split(":", 1)[0]
    if cell not in ("a", "b", "c", "d"):
        return None
    order = str(raw.get("order") if raw.get("order") is not None else "A").strip().upper()
    rec = {
        "cell": cell,
        "order": order,
        "variant": raw.get("variant", ""),
        "layout": str(raw.get("layout", "")),
        "streams": _i(raw.get("streams")),
        "rows": _i(raw.get("rows")),
        "context": _i(raw.get("context")),
        "context_label": str(raw.get("context_label", "")),
        "n": _i(raw.get("n")),
        "tri_ms": _f(raw.get("tri_ms_med")),
        "hip_ms": _f(raw.get("hip_ms_med")),
        "speedup": _f(raw.get("speedup")),
        "bits_equal": _f(raw.get("bits_equal")),
        "bits_identical": _b(raw.get("bits_identical")),
        "overwrite_ok": _b(raw.get("overwrite_ok")),
        "hip_available": _b(raw.get("hip_available")),
        "ok": _b(raw.get("ok")),
        "tri_iqr": _f(raw.get("tri_iqr")),
        "hip_iqr": _f(raw.get("hip_iqr")),
        "timing_mode": str(raw.get("timing_mode", "")).strip().lower(),
        "graph_n": _i(raw.get("graph_n")),
        "tri_eager_ms": _f(raw.get("tri_eager_ms_med")),
        "tri_host_submit_ms": _f(raw.get("tri_host_submit_ms_per_launch")),
        "tri_gap_ms": _f(raw.get("tri_gap_ms")),
        "hip_eager_ms": _f(raw.get("hip_eager_ms_med")),
        "hip_host_submit_ms": _f(raw.get("hip_host_submit_ms_per_launch")),
        "hip_gap_ms": _f(raw.get("hip_gap_ms")),
        "hsaco_sha256": str(raw.get("hsaco_sha256", "") or "").strip(),
        "kit_sha256": str(raw.get("kit_sha256", "") or "").strip(),
        "commit": str(raw.get("commit", "") or "").strip(),
        "input_sha256": str(raw.get("input_sha256", "") or "").strip(),
        "seed": _i(raw.get("seed")),
        "hetero": _b(raw.get("hetero")),
        "run_id": str(raw.get("run_id", "") or "").strip(),
        "device": str(raw.get("device", "") or "").strip(),
        "hip_runtime_version": _i(raw.get("hip_runtime_version")),
        "harness_git_revision": str(raw.get("harness_git_revision", raw.get("commit", "")) or "").strip(),
        "triton_hsaco_sha256": _sha_text(raw.get("triton_hsaco_sha256")),
        "pool_codes_sha256": str(raw.get("pool_codes_sha256", "") or "").strip(),
        "pool_scales_sha256": str(raw.get("pool_scales_sha256", "") or "").strip(),
        "fma_side_mask": _i(raw.get("fma_side_mask")),
        "triton_variant_hash": str(raw.get("triton_variant_hash", "") or "").strip(),
        "error": str(raw.get("error", "") or "").strip(),
    }
    if rec["tri_ms"] is None or rec["hip_ms"] is None or not (rec["hip_ms"] > 0):
        rec["speedup"] = None
    elif rec["tri_ms"] is not None and math.isfinite(rec["tri_ms"]) and math.isfinite(rec["hip_ms"]) and rec["tri_ms"] > 0 and rec["hip_ms"] > 0:
        rec["speedup"] = rec["tri_ms"] / rec["hip_ms"]
    else:
        rec["speedup"] = None
    for k in ("streams", "rows", "context", "n"):
        if rec[k] is None:
            return None
    return rec


def read_records(paths):
    out = []
    for p in paths:
        p = Path(p)
        if not p.is_file():
            raise FileNotFoundError(str(p))
        if p.suffix.lower() == ".csv":
            with open(p, newline="") as f:
                for raw in csv.DictReader(f):
                    rec = parse_row(raw)
                    if rec is not None:
                        out.append(rec)
        else:
            for line in p.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                raw = json.loads(line)
                if raw.get("kernel") != "x_decode_index" or raw.get("case") in ("setup", "quiet"):
                    continue
                rec = parse_row(raw)
                if rec is not None:
                    out.append(rec)
    dedup = {}
    for r in out:
        dedup[(r["cell"], r["layout"], r["context"], r["order"])] = r
    return list(dedup.values())


def read_setup_records(paths):
    """Read x_decode_index setup records (JSONL) for identity checks when available."""
    setups = []
    for p in paths:
        p = Path(p)
        if not p.is_file() or p.suffix.lower() == ".csv":
            continue
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            if raw.get("kernel") == "x_decode_index" and raw.get("case") == "setup":
                setups.append(raw)
    return setups


def load_correctness(path):
    """Load t_hipdecode.py JSONL result records (or return an error dict)."""
    p = Path(path)
    if not p.is_file():
        return {"error": f"correctness result file not found: {p}"}
    recs = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            recs.append(json.loads(line))
        except Exception as e:  # noqa: BLE001
            return {"error": f"bad JSON in correctness result file {p}: {e}"}
    return recs


def check_correctness(correctness, expected_hsaco_sha256, expected_meta=None, allowed_run_ids=None):
    """Validate a passing t_hipdecode.py result file against the bench identity and the suite's
    own required check ids.

    Counts actual unique required check records in one run id (not claimed counters): every
    required id must have a PASS record (all records for an id PASS), any FAIL record -> fail,
    missing/INCOMPLETE/disabled required checks -> INCOMPLETE reason.  Requires a PASS negative
    control check record from the same run and every required guarded memory check PASS.
    With expected_meta, requires correctness and bench to agree on run id (unless explicitly
    allowed), device, HIP runtime, deployed kit sha256, harness revision, new hsaco and Triton
    hsaco set.
    """
    res = {"ok": False, "reasons": [], "path": None, "hsaco_sha256": None, "run_id": None,
           "required_total": None, "required_passed": None, "required_missing": None,
           "required_incomplete": None, "required_failed": None}
    if correctness is None:
        res["reasons"].append("correctness run not provided")
        return res
    if isinstance(correctness, (str, Path)):
        correctness_path = str(correctness)
        correctness = load_correctness(correctness_path)
        res["path"] = correctness_path
    if isinstance(correctness, dict) and "error" in correctness:
        res["reasons"].append(correctness["error"])
        return res
    recs = correctness
    if not isinstance(recs, list) or not recs:
        res["reasons"].append("correctness result empty")
        return res

    try:
        import t_hipdecode as _T
        required_ids = list(_T.required_check_ids())
    except Exception as e:  # noqa: BLE001 - required ids must be enumerable, not taken from the receipt
        required_ids = None
        res["reasons"].append(f"required check id enumeration unavailable: {type(e).__name__}: {e}")

    setups = [r for r in recs if r.get("kernel") == "aux.index_dec" and r.get("case") == "setup"]
    summaries = [r for r in recs if r.get("case") == "correctness summary"]
    if not summaries:
        res["reasons"].append("correctness summary record missing")
        return res
    summary = summaries[-1]
    corr_run_id = str(summary.get("run_id", "") or "").strip()
    res["run_id"] = corr_run_id or None
    if not corr_run_id:
        res["reasons"].append("correctness summary missing run_id")
    run_setups = [r for r in setups if r.get("run_id") == corr_run_id]
    if not setups:
        res["reasons"].append("correctness setup record missing")
    elif not run_setups:
        res["reasons"].append("correctness setup record missing for summary run_id")
    setup = run_setups[-1] if run_setups else None

    # Explicit PASS/FAIL/INCOMPLETE summary status and legacy fields.
    if summary.get("status") != "PASS":
        res["reasons"].append(f"correctness summary status {summary.get('status')!r} is not PASS")
    if summary.get("ok") is not True:
        res["reasons"].append("correctness summary not ok")
    if int(summary.get("failures", 1) or 0) != 0:
        res["reasons"].append(f"correctness summary failures={summary.get('failures')}")
    if summary.get("all_bit_identical_ok") is not True:
        res["reasons"].append("correctness summary all_bit_identical_ok is not true")
    if summary.get("full_matrix") is not True:
        res["reasons"].append("correctness summary full_matrix is not true")

    # Metadata recorded in the correctness setup/summary and agreement with the bench receipt.
    meta_fields = ("device", "hip_runtime_version", "kit_sha256", "harness_git_revision")
    for rec_name, r in (("setup", setup), ("summary", summary)):
        if r is None:
            continue
        for f in meta_fields:
            if r.get(f) in (None, ""):
                res["reasons"].append(f"correctness {rec_name} missing {f}")
    if setup is not None and summary is not None:
        for f in meta_fields + ("run_id",):
            if setup.get(f) != summary.get(f):
                res["reasons"].append(f"correctness setup/summary disagree on {f}")
    sha = (setup.get("hsaco_sha256") if setup is not None else None) or summary.get("hsaco_sha256")
    res["hsaco_sha256"] = sha
    if not sha or sha != expected_hsaco_sha256:
        res["reasons"].append(f"correctness hsaco sha256 {sha!r} != benchmark {expected_hsaco_sha256!r}")
    if summary.get("hsaco_sha256") != expected_hsaco_sha256:
        res["reasons"].append(f"correctness summary hsaco sha256 {summary.get('hsaco_sha256')!r} != {expected_hsaco_sha256!r}")

    corr_tri_set = _sha_set(summary.get("triton_hsaco_sha256"))
    if not corr_tri_set:
        res["reasons"].append("correctness summary has no Triton hsaco sha256 recorded")
    if setup is not None and not _sha_set(setup.get("triton_hsaco_sha256")):
        res["reasons"].append("correctness setup has no Triton hsaco sha256 recorded")
    if expected_meta:
        exp_run = str(expected_meta.get("run_id", "") or "").strip()
        if exp_run and corr_run_id and corr_run_id != exp_run:
            allowed = set(allowed_run_ids or [])
            if corr_run_id not in allowed:
                res["reasons"].append(f"correctness run id {corr_run_id!r} differs from bench {exp_run!r} "
                                      f"and is not explicitly allowed")
        for f in meta_fields:
            exp = expected_meta.get(f)
            for rec_name, r in (("setup", setup), ("summary", summary)):
                if r is None:
                    continue
                val = r.get(f)
                if exp in (None, "") or val != exp:
                    res["reasons"].append(f"correctness {rec_name} {f}={val!r} != bench {exp!r}")
        exp_tri = _sha_set(expected_meta.get("triton_hsaco_sha256"))
        if exp_tri and not exp_tri.issubset(corr_tri_set):
            res["reasons"].append(f"correctness Triton hsaco set missing {len(exp_tri - corr_tri_set)} "
                                  f"bench-launched hsaco sha256")

    # Actual unique required records in the summary's run id.
    run_recs = [r for r in recs if str(r.get("run_id", "") or "").strip() == corr_run_id]
    failed_recs = [r for r in run_recs if r.get("ok") is False or r.get("status") == "FAIL"]
    if failed_recs:
        names = [str(r.get("check_id") or r.get("case")) for r in failed_recs[:12]]
        res["reasons"].append(f"correctness run has {len(failed_recs)} FAIL record(s): {names}")
    if required_ids is not None:
        by_id = {}
        for r in run_recs:
            cid = r.get("check_id")
            if cid:
                by_id.setdefault(cid, []).append(r)
        missing, incomplete, failed_ids = [], [], []
        passed = set()
        for cid in required_ids:
            rs = by_id.get(cid)
            if not rs:
                missing.append(cid)
                continue
            if any(r.get("ok") is False or r.get("status") == "FAIL" for r in rs):
                failed_ids.append(cid)
                continue
            if any(r.get("ok") is True and r.get("status") == "PASS" for r in rs) and \
                    all(r.get("ok") is True and r.get("status") == "PASS" for r in rs):
                passed.add(cid)
            else:
                incomplete.append(cid)
        res["required_total"] = len(required_ids)
        res["required_passed"] = len(passed)
        res["required_missing"] = len(missing)
        res["required_incomplete"] = len(incomplete)
        res["required_failed"] = len(failed_ids)
        if len(passed) != len(required_ids):
            res["reasons"].append(
                f"required check records incomplete: passed {len(passed)}/{len(required_ids)}, "
                f"missing {len(missing)}, incomplete {len(incomplete)}, failed {len(failed_ids)}; "
                f"missing sample {missing[:6]}, incomplete sample {incomplete[:6]}, failed sample {failed_ids[:6]}")
        nc = by_id.get("memory:negative_control")
        if not nc or not all(r.get("ok") is True and r.get("status") == "PASS" for r in nc):
            res["reasons"].append("negative control not PASS in this run")
        guards = [cid for cid in required_ids if cid.startswith("memory:") and cid.endswith(":guard")]
        bad_guards = [cid for cid in guards
                      if not (by_id.get(cid) and all(r.get("ok") is True and r.get("status") == "PASS"
                                                     for r in by_id.get(cid, [])))]
        if bad_guards:
            res["reasons"].append(f"required guarded memory checks not PASS: {bad_guards}")
    res["ok"] = not res["reasons"]
    return res


def index_records(records):
    return {(r["cell"], r["layout"], r["context"], r.get("order", "A")): r for r in records}


def _finite_pos(x):
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x) and x > 0


def _finite(x):
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def validate_identity(records, setups=None):
    reasons = []
    a_recs = [r for r in records if r.get("order", "A") == "A"]
    b_recs = [r for r in records if r.get("order") == "B"]
    for label, group in (("A", a_recs), ("B", b_recs)):
        if not group:
            continue
        fields = ["hsaco_sha256", "kit_sha256", "commit", "harness_git_revision", "run_id",
                  "device", "hip_runtime_version", "pool_codes_sha256", "pool_scales_sha256"]
        for field in fields:
            missing = [r for r in group if r.get(field) in (None, "")]
            if missing:
                reasons.append(f"order {label}: {len(missing)} cell(s) missing {field}")
                continue
            vals = sorted(set(str(r[field]) for r in group))
            if len(vals) != 1:
                reasons.append(f"order {label}: inconsistent {field} across records ({len(vals)} distinct)")
        missing_in = [r for r in group if not r.get("input_sha256")]
        if missing_in:
            reasons.append(f"order {label}: {len(missing_in)} cell(s) missing input_sha256")
        seeds = sorted(set(r.get("seed") for r in group if r.get("seed") is not None))
        if len(seeds) > 1:
            reasons.append(f"order {label}: inconsistent seed across records")
        if any(r.get("seed") is None for r in group):
            reasons.append(f"order {label}: seed missing")
        missing_tri = [r for r in group if not r.get("triton_hsaco_sha256")]
        if missing_tri:
            reasons.append(f"order {label}: {len(missing_tri)} cell(s) missing triton_hsaco_sha256")
    # A/B rows for the same cell must have been run on the same inputs.
    a_idx = {(r["cell"], r["layout"], r["context"]): r for r in a_recs}
    for rb in b_recs:
        key = (rb["cell"], rb["layout"], rb["context"])
        ra = a_idx.get(key)
        if ra is not None and ra.get("input_sha256") != rb.get("input_sha256"):
            reasons.append(f"order B input_sha256 mismatch for cell {key}")
    a_tri = set()
    for r in a_recs:
        a_tri |= _sha_set(r.get("triton_hsaco_sha256"))
    if setups:
        for s in setups:
            if s.get("hsaco_sha256") and a_recs:
                if s["hsaco_sha256"] != a_recs[0].get("hsaco_sha256"):
                    reasons.append("setup hsaco_sha256 differs from rows")
            if s.get("kit_sha256") and a_recs and s["kit_sha256"] != a_recs[0].get("kit_sha256"):
                reasons.append("setup kit_sha256 differs from rows")
            if s.get("commit") and a_recs and s["commit"] != a_recs[0].get("commit"):
                reasons.append("setup commit differs from rows")
            for field in ("run_id", "device", "hip_runtime_version", "harness_git_revision",
                          "pool_codes_sha256", "pool_scales_sha256"):
                if s.get(field) in (None, "") and a_recs:
                    reasons.append(f"setup missing {field}")
                elif s.get(field) is not None and a_recs and str(s[field]) != str(a_recs[0].get(field)):
                    reasons.append(f"setup {field} differs from rows")
            s_tri = _sha_set(s.get("triton_hsaco_sha256"))
            if a_recs and not s_tri:
                reasons.append("setup missing triton_hsaco_sha256")
            if s_tri and a_tri and not a_tri.issubset(s_tri):
                reasons.append("setup triton_hsaco_sha256 missing row-launched hsaco")
            if s.get("hsaco_b_sha256") and b_recs and s["hsaco_b_sha256"] != b_recs[0].get("hsaco_sha256"):
                reasons.append("setup hsaco_b_sha256 differs from order B rows")
            if s.get("seed") is not None and a_recs and all(r.get("seed") is not None for r in a_recs):
                if int(s["seed"]) != a_recs[0]["seed"]:
                    reasons.append("setup seed differs from rows")
            if s.get("graph_n") is not None and a_recs:
                if any(r.get("graph_n") is not None and r["graph_n"] != int(s["graph_n"]) for r in a_recs):
                    reasons.append("setup graph_n differs from rows")
    # If both orders are present, their hsaco files must be distinct artifacts.
    if b_recs and a_recs and b_recs[0].get("hsaco_sha256") == a_recs[0].get("hsaco_sha256"):
        reasons.append("order B hsaco sha256 equals order A (expected -DTF_INDEX_DEC_ORDER_B build)")
    return reasons


def validate_record(r, require_launch=True):
    """Return list of reasons a single record is invalid for the gate."""
    reasons = []
    if r.get("error"):
        reasons.append(f"harness error: {r['error']}")
    if r.get("order") not in ("A", "B"):
        reasons.append(f"unknown order {r.get('order')!r}")
    if not _finite_pos(r.get("tri_ms")):
        reasons.append(f"invalid tri_ms={r.get('tri_ms')!r}")
    if r.get("hip_available") is not True:
        if r.get("order") == "B":
            reasons.append("order B hip unavailable")
        return reasons  # Order A classified as pending elsewhere
    if not _finite_pos(r.get("hip_ms")):
        reasons.append(f"invalid hip_ms={r.get('hip_ms')!r}")
    if not _finite_pos(r.get("speedup")):
        reasons.append(f"invalid speedup={r.get('speedup')!r}")
    if r.get("timing_mode") != "graph_batch" or (r.get("graph_n") or 0) < 2:
        reasons.append(f"timing does not exclude host gaps (timing_mode={r.get('timing_mode')!r}, graph_n={r.get('graph_n')!r})")
    for field in ("tri_eager_ms", "tri_host_submit_ms", "tri_gap_ms",
                  "hip_eager_ms", "hip_host_submit_ms", "hip_gap_ms"):
        if not _finite(r.get(field)):
            reasons.append(f"submission-gap evidence missing/non-finite: {field}={r.get(field)!r}")
    if r.get("order") == "A" and require_launch:
        if r.get("overwrite_ok") is not True:
            reasons.append(f"launch/overwrite check failed: overwrite_ok={r.get('overwrite_ok')!r}")
        if r.get("bits_identical") is not True:
            reasons.append(f"Order A bits_identical is not true: {r.get('bits_identical')!r}")
        if r.get("ok") is False:
            reasons.append("launch check ok=false")
    return reasons


def gate_eval(records, min_context=GATE_MIN_CONTEXT, gate_threshold=2.0, correctness=None, setups=None,
              expected_run_id=None, allowed_run_ids=None):
    gate_threshold = float(gate_threshold)
    if gate_threshold < GATE_MIN_THRESHOLD:
        raise ValueError(f"gate threshold {gate_threshold}x is below the fixed owner minimum "
                         f"{GATE_MIN_THRESHOLD}x; the gate cannot be lowered")
    diagnostic = gate_threshold != GATE_MIN_THRESHOLD
    idx = index_records(records)
    required = required_cells()
    req_keys = set((c, layout, ctx) for _order, c, layout, label, ctx in required)

    # Required coverage independent of records present (Order A).
    present_a = set(k for k in idx if k[3] == "A")
    missing = [(c, layout, ctx) for (c, layout, ctx) in sorted(req_keys) if (c, layout, ctx, "A") not in present_a]
    missing_labels = [f"{c}:{layout}@{ctx}" for c, layout, ctx in missing[:40]]

    reasons = []
    pending = []
    invalid_cells = []
    identity_reasons = validate_identity(records, setups=setups)
    reasons.extend(identity_reasons)
    a_recs_all = [r for r in records if r.get("order", "A") == "A"]
    bench_run_ids = sorted(set(r.get("run_id") for r in a_recs_all if r.get("run_id")))
    if expected_run_id:
        if bench_run_ids and bench_run_ids != [str(expected_run_id)]:
            reasons.append(f"bench run id(s) {bench_run_ids} != expected --run-id {expected_run_id!r}")
    elif len(bench_run_ids) != 1 or any(not r.get("run_id") for r in a_recs_all):
        reasons.append(f"bench receipts do not share one run_id (found {bench_run_ids})")

    # Validate every Order A required cell present; also validate Order B rows' timing/identity.
    for (c, layout, ctx, order), r in idx.items():
        if order == "A":
            if not _finite_pos(r.get("tri_ms")):
                invalid_cells.append(f"invalid tri_ms {c}:{layout}@{ctx}")
            if r.get("hip_available") is not True:
                pending.append(f"{c}:{layout}@{ctx}")
                continue
            bad = validate_record(r)
            if bad:
                invalid_cells.append(f"{c}:{layout}@{ctx}: " + "; ".join(bad))
        elif order == "B":
            bad = validate_record(r, require_launch=False)
            if bad:
                invalid_cells.append(f"order B {c}:{layout}@{ctx}: " + "; ".join(bad))
        else:
            invalid_cells.append(f"unknown order {order!r}")
    if missing:
        reasons.append(f"missing required cells: {len(missing)}/{len(required)} (e.g. {', '.join(missing_labels)})")
    if invalid_cells:
        reasons.append(f"invalid cells ({len(invalid_cells)}): " + " | ".join(invalid_cells[:8]))

    # Gate shapes (Order A).
    cells = []
    for layout, label, ctx in sorted(required_gate_shapes(min_context), key=lambda x: (x[0], x[2], x[1])):
        case_rows = {}
        for c in GATE_CASES:
            case_rows[c] = idx.get((c, layout, ctx, "A"))
        any_rec = next((r for r in case_rows.values() if r is not None), None)
        rws = any_rec["rows"] if any_rec else None
        label_rec = any_rec["context_label"] if any_rec else label
        complete = all(r is not None and _finite_pos(r.get("tri_ms")) and r.get("hip_available") is True
                       and _finite_pos(r.get("hip_ms")) and not validate_record(r)
                       for r in case_rows.values())
        if not complete:
            cells.append(dict(group=("solo" if (any_rec and any_rec["streams"] == 1) else "four_stream"),
                              layout=layout, rows=rws, context=ctx, label=label_rec,
                              cases={c: (case_rows[c]["speedup"] if case_rows[c] else None) for c in GATE_CASES},
                              min_speedup=None, weighted_speedup=None, strict_ok=None, weighted_ok=None,
                              complete=False))
            continue
        sp = {c: case_rows[c]["speedup"] for c in GATE_CASES}
        weighted = sum(WEIGHTS[c] * case_rows[c]["tri_ms"] for c in GATE_CASES) / \
            sum(WEIGHTS[c] * case_rows[c]["hip_ms"] for c in GATE_CASES)
        min_sp = min(sp.values())
        strict_ok = bool(min_sp >= gate_threshold)
        weighted_ok = bool(weighted >= gate_threshold)
        cells.append(dict(group=("solo" if any_rec["streams"] == 1 else "four_stream"),
                          layout=layout, rows=rws, context=ctx, label=label_rec,
                          cases=sp, min_speedup=min_sp, weighted_speedup=weighted,
                          strict_ok=strict_ok, weighted_ok=weighted_ok, complete=True))

    # Heterogeneous shared cells are reported separately (required coverage already checked above).
    hetero_cells = []
    for layout in (HETERO_LAYOUT,):
        for label, ctx in REQUIRED_CONTEXTS:
            if ctx < min_context:
                continue
            recs = {c: idx.get((c, layout, ctx, "A")) for c in GATE_CASES}
            if all(r is not None and _finite_pos(r.get("tri_ms")) and _finite_pos(r.get("hip_ms"))
                   and r.get("hip_available") is True and not validate_record(r) for r in recs.values()):
                sp = {c: recs[c]["speedup"] for c in GATE_CASES}
                weighted = sum(WEIGHTS[c] * recs[c]["tri_ms"] for c in GATE_CASES) / \
                    sum(WEIGHTS[c] * recs[c]["hip_ms"] for c in GATE_CASES)
                hetero_cells.append(dict(layout=layout, label=label, context=ctx,
                                         cases=sp, min_speedup=min(sp.values()), weighted_speedup=weighted))
            else:
                hetero_cells.append(dict(layout=layout, label=label, context=ctx,
                                         cases={c: None for c in GATE_CASES}, min_speedup=None,
                                         weighted_speedup=None))

    # Correctness pointer (Order A identity from rows/setup; same-run/metadata agreement required).
    a_recs = [r for r in records if r.get("order", "A") == "A"]
    expected_sha = a_recs[0].get("hsaco_sha256") if a_recs else None
    bench_run_id = bench_run_ids[0] if len(bench_run_ids) == 1 else None
    a_tri = set()
    for r in a_recs:
        a_tri |= _sha_set(r.get("triton_hsaco_sha256"))
    expected_meta = None
    if a_recs:
        expected_meta = {
            "run_id": bench_run_id,
            "device": a_recs[0].get("device"),
            "hip_runtime_version": a_recs[0].get("hip_runtime_version"),
            "kit_sha256": a_recs[0].get("kit_sha256"),
            "harness_git_revision": a_recs[0].get("harness_git_revision") or a_recs[0].get("commit"),
            "triton_hsaco_sha256": ",".join(sorted(a_tri)),
        }
    allowed = set(allowed_run_ids or [])
    if bench_run_id:
        allowed.add(bench_run_id)
    corr = check_correctness(correctness, expected_sha, expected_meta=expected_meta,
                             allowed_run_ids=allowed)
    if not corr["ok"]:
        reasons.append("correctness receipt not passing: " + "; ".join(corr["reasons"]))
    if expected_sha is None:
        reasons.append("Order A hsaco_sha256 missing")

    complete_cells = [c for c in cells if c["complete"]]
    # Order B comparison coverage (optional, never gates pass/fail status).
    b_recs = [r for r in records if r.get("order") == "B"]
    order_b = {"present": len(b_recs), "complete_shapes": None, "missing": []}
    if b_recs:
        b_keys = set((r["cell"], r["layout"], r["context"]) for r in b_recs)
        missing_b = [f"{c}:{layout}@{ctx}" for (c, layout, ctx) in sorted(req_keys)
                     if (c, layout, ctx) not in b_keys]
        order_b["missing"] = missing_b
        order_b["complete_shapes"] = len(req_keys) - len(missing_b)

    if not records:
        status = "NO_GATE_CELLS"
    elif reasons:
        status = "INCOMPLETE"
    elif pending:
        status = "PENDING_NO_HIP"
    elif not complete_cells:
        status = "PENDING_NO_HIP"
    else:
        status = "PASS" if all(c["strict_ok"] and c["weighted_ok"] for c in cells) else "FAIL"
    base_status = status
    if diagnostic:
        # A threshold other than the fixed 2.0x owner gate is DIAGNOSTIC only and can never be PASS.
        status = "DIAGNOSTIC" if status == "PASS" else "DIAGNOSTIC_" + status

    per_case_min = {}
    for c in GATE_CASES:
        vals = [cl["cases"][c] for cl in complete_cells if cl["cases"].get(c) is not None]
        per_case_min[c] = min(vals) if vals else None

    return dict(status=status, base_status=base_status, diagnostic=diagnostic,
                label="DIAGNOSTIC" if diagnostic else "GATE",
                threshold=gate_threshold, cells=cells, per_case_min=per_case_min,
                complete=len(complete_cells), total=len(cells),
                required_total=len(required), matrix_present=len(present_a), missing=missing_labels,
                reasons=reasons, pending_no_hip=pending, invalid_cells=invalid_cells,
                identity_ok=not identity_reasons, order_b=order_b,
                hetero_cells=hetero_cells, correctness=corr)


def order_b_compare(records):
    """A vs B kernel time comparison for matching cells (timing only; never a correctness verdict)."""
    aidx = {(r["cell"], r["layout"], r["context"]): r for r in records if r.get("order", "A") == "A"}
    out = []
    for rb in records:
        if rb.get("order") != "B":
            continue
        key = (rb["cell"], rb["layout"], rb["context"])
        ra = aidx.get(key)
        if ra is None:
            continue
        a_ms = ra.get("hip_ms")
        b_ms = rb.get("hip_ms")
        ratio = (a_ms / b_ms) if (_finite_pos(a_ms) and _finite_pos(b_ms)) else None
        out.append(dict(cell=rb["cell"], layout=rb["layout"], rows=rb["rows"],
                        context_label=rb["context_label"], tri_ms=ra.get("tri_ms"),
                        a_ms=a_ms, b_ms=b_ms, speedup_a=ra.get("speedup"),
                        speedup_b=rb.get("speedup"), b_over_a_time=ratio))
    return sorted(out, key=lambda r: (r["layout"], r["context_label"], r["cell"]))


def round_savings(records, solo_round_ms=56.87, four_round_ms=117.60,
                  solo_rows=4.8, four_rows=15.5, min_context=GATE_MIN_CONTEXT):
    idx = index_records(records)
    shapes = []
    for layout, label, ctx in required_gate_shapes(min_context):
        if ctx < min_context:
            continue
        for group in ("solo", "four_stream"):
            key = (group, layout, ctx)
            if key not in shapes:
                shapes.append(key)
    rows = []
    for group, layout, context in sorted(shapes, key=lambda x: (x[0], x[2], x[1])):
        sample = next((idx.get((c, layout, context, "A")) for c in GATE_CASES
                       if idx.get((c, layout, context, "A")) is not None), None)
        if sample is None:
            continue
        R = sample["rows"]
        if group == "solo" and R not in SOLO_ROWS:
            continue
        if group == "four_stream" and R not in FOUR_ROWS:
            continue
        label = sample["context_label"]
        recs = {c: idx.get((c, layout, context, "A")) for c in GATE_CASES}
        if any(r is None or not _finite_pos(r.get("tri_ms")) or not _finite_pos(r.get("hip_ms")) for r in recs.values()):
            continue
        delta_ms = {c: recs[c]["tri_ms"] - recs[c]["hip_ms"] for c in GATE_CASES}
        delta_row = {c: delta_ms[c] / R for c in GATE_CASES}
        weighted_row = sum(WEIGHTS[c] * delta_row[c] for c in GATE_CASES)
        direct_round = R * weighted_row
        ledger_round = (solo_rows if group == "solo" else four_rows) * weighted_row
        denom = solo_round_ms if group == "solo" else four_round_ms
        rows.append(dict(
            group=group, layout=layout, rows=R, context=context, context_label=label,
            per_case_ms=delta_ms, per_case_row_ms=delta_row,
            weighted_row_ms=weighted_row,
            direct_round_ms=direct_round, direct_pct=100.0 * direct_round / denom,
            ledger_rows=(solo_rows if group == "solo" else four_rows),
            ledger_round_ms=ledger_round, ledger_pct=100.0 * ledger_round / denom,
            denom_ms=denom,
        ))
    return rows


def fmt(x, nd=4):
    return "n/a" if x is None else f"{x:.{nd}f}"


def print_report(records, gate, savings, solo_round_ms, four_round_ms, solo_rows, four_rows, out=None):
    out = sys.stdout if out is None else out
    print("# x_decode_index analysis", file=out)
    print(f"cells read: {len(records)}", file=out)
    hip_cells = [r for r in records if r.get("hip_ms") is not None]
    compared = [r for r in records if r.get("bits_equal") is not None]
    a_recs = [r for r in records if r.get("order", "A") == "A"]
    print(f"HIP available cells: {len(hip_cells)}/{len(records)}; launch-check compared: {len(compared)}", file=out)
    if a_recs:
        print(f"Order A identity: hsaco_sha256={a_recs[0].get('hsaco_sha256')} kit_sha256={a_recs[0].get('kit_sha256')} "
              f"commit={a_recs[0].get('commit')}", file=out)
    if compared:
        ident = sum(1 for r in compared if r.get("bits_identical") is True)
        ow_bad = [r for r in compared if r.get("overwrite_ok") is False]
        print(f"bits_identical {ident}/{len(compared)}; overwrite failures {len(ow_bad)}"
              + (f" {[(r['cell'], r['layout'], r['context_label']) for r in ow_bad[:8]]}" if ow_bad else ""),
              file=out)
    print(f"required matrix: {gate['matrix_present']}/{gate['required_total']} Order A cells present; "
          f"gate shapes complete: {gate['complete']}/{gate['total']}", file=out)
    print(f"identity_ok={gate['identity_ok']} correctness_ok={gate['correctness']['ok']} "
          f"(path={gate['correctness']['path']}, run_id={gate['correctness'].get('run_id')}, "
          f"hsaco={gate['correctness'].get('hsaco_sha256')}, required={gate['correctness'].get('required_passed')}"
          f"/{gate['correctness'].get('required_total')})", file=out)
    if gate["reasons"]:
        print("INCOMPLETE reasons:", file=out)
        for r in gate["reasons"]:
            print(f"  - {r}", file=out)
    print("\n## Per-cell speedup table (order, cell, layout, context)", file=out)
    hdr = f"{'ord':>3} {'cell':>4} {'variant':22} {'layout':11} {'R':>3} {'ctx':>4} {'n':>7} {'tri_ms':>9} " \
          f"{'hip_ms':>9} {'speedup':>8} {'bits_eq':>8} {'ovw_ok':>6} {'mode':>11}"
    print(hdr, file=out)
    for r in sorted(records, key=lambda r: (r.get("order", "A"), r["layout"], r["context"], r["cell"])):
        print(f"{r.get('order', 'A'):>3} {r['cell']:>4} {r['variant']:22} {r['layout']:11} {r['rows']:>3} "
              f"{r['context_label']:>4} {r['n']:>7} {fmt(r.get('tri_ms'), 4):>9} {fmt(r.get('hip_ms'), 4):>9} "
              f"{fmt(r.get('speedup'), 3):>8} {fmt(r.get('bits_equal'), 4):>8} {str(r.get('overwrite_ok')):>6} "
              f"{str(r.get('timing_mode', '')):>11}", file=out)

    print("\n## Gate (Order A only): >=2x at R=4-6 solo AND R=15/16 four streams, contexts >= 76K", file=out)
    if gate.get("diagnostic"):
        print(f"LABEL DIAGNOSTIC: threshold {gate['threshold']}x != fixed owner minimum 2.0x; this result can never be "
              f"a production gate PASS", file=out)
    print(f"{gate.get('label', 'GATE')} threshold {gate['threshold']}x; status: {gate['status']} "
          f"({gate['complete']}/{gate['total']} shapes complete)", file=out)
    print(f"per-case min speedup over gate shapes: a={fmt(gate['per_case_min'].get('a'),3)} "
          f"b={fmt(gate['per_case_min'].get('b'),3)} d={fmt(gate['per_case_min'].get('d'),3)}", file=out)
    for grp in ("solo", "four_stream"):
        print(f"\n### {grp}", file=out)
        print(f"{'layout':11} {'R':>3} {'ctx':>4} {'sp_a':>7} {'sp_b':>7} {'sp_d':>7} "
              f"{'weighted':>8} {'min':>7} {'strict':>6} {'wtd':>5}", file=out)
        for c in gate["cells"]:
            if c["group"] != grp:
                continue
            print(f"{c['layout']:11} {c['rows'] if c['rows'] is not None else 0:>3} {c['label']:>4} "
                  f"{fmt(c['cases'].get('a'),3):>7} {fmt(c['cases'].get('b'),3):>7} {fmt(c['cases'].get('d'),3):>7} "
                  f"{fmt(c['weighted_speedup'],3):>8} {fmt(c['min_speedup'],3):>7} "
                  f"{str(c['strict_ok']):>6} {str(c['weighted_ok']):>5}", file=out)
    if gate.get("hetero_cells"):
        print("\n### heterogeneous shared cells (report only; required coverage checked above)", file=out)
        print(f"{'layout':13} {'ctx':>4} {'sp_a':>7} {'sp_b':>7} {'sp_d':>7} {'weighted':>8} {'min':>7}",
              file=out)
        for hc in gate["hetero_cells"]:
            print(f"{hc['layout']:13} {hc['label']:>4} {fmt(hc['cases'].get('a'),3):>7} "
                  f"{fmt(hc['cases'].get('b'),3):>7} {fmt(hc['cases'].get('d'),3):>7} "
                  f"{fmt(hc['weighted_speedup'],3):>8} {fmt(hc['min_speedup'],3):>7}", file=out)
    cmp_rows = order_b_compare(records)
    if cmp_rows:
        print("\n## Order A vs Order B kernel time (comparison only; Order B never gates)", file=out)
        print(f"{'layout':11} {'ctx':>4} {'cell':>4} {'tri_ms':>9} {'A_ms':>9} {'B_ms':>9} "
              f"{'sp_A':>7} {'sp_B':>7} {'A/B':>7}", file=out)
        for r in cmp_rows:
            print(f"{r['layout']:11} {r['context_label']:>4} {r['cell']:>4} {fmt(r['tri_ms'],4):>9} "
                  f"{fmt(r['a_ms'],4):>9} {fmt(r['b_ms'],4):>9} {fmt(r['speedup_a'],3):>7} "
                  f"{fmt(r['speedup_b'],3):>7} {fmt(r['b_over_a_time'],3):>7}", file=out)
    if gate.get("order_b", {}).get("present"):
        ob = gate["order_b"]
        print(f"Order B rows present: {ob['present']}; Order B matrix coverage {ob['complete_shapes']}/"
              f"{gate['required_total']} (missing {len(ob['missing'])}; diagnostic only)", file=out)

    print("\n## Per-row saving -> round ms and % (LEDGER denominators, solo and 4-stream separately)", file=out)
    print("Formula:", file=out)
    print("  s_row(case) = (T_tri(case,R,C) - T_hip(case,R,C)) / R", file=out)
    print("  s_round_direct(R,C) = R * sum_case w_case * s_row(case)   [measured layout rows]", file=out)
    print("  s_round_ledger = n_rows_LEDGER * sum_case w_case * s_row(case)   [per-row scaled]", file=out)
    print("  pct = 100 * s_round / T_round_LEDGER", file=out)
    print(f"  weights at >=76K: w_a={WEIGHTS['a']} (layers 2,8,14 ratio2), w_b={WEIGHTS['b']} (layer 20 source), "
          f"w_d={WEIGHTS['d']} (layers 24,28,32,36 cand pool)", file=out)
    print(f"  T_round_LEDGER solo={solo_round_ms:.2f} ms, four-stream={four_round_ms:.2f} ms; "
          f"n_rows_LEDGER solo={solo_rows}, four-stream={four_rows}", file=out)
    for grp in ("solo", "four_stream"):
        gr = [s for s in savings if s["group"] == grp]
        print(f"\n### {grp} round conversion (separate; never blended)", file=out)
        if not gr:
            print("  (no complete gate-shape cells with HIP timings)", file=out)
            continue
        print(f"{'layout':11} {'R':>3} {'ctx':>4} {'row_ms_all':>10} {'direct_ms':>9} {'direct_%':>8} "
              f"{'ledger_ms':>9} {'ledger_%':>8}", file=out)
        for s in gr:
            print(f"{s['layout']:11} {s['rows']:>3} {s['context_label']:>4} "
                  f"{s['weighted_row_ms']:>10.4f} {s['direct_round_ms']:>9.3f} {s['direct_pct']:>8.3f} "
                  f"{s['ledger_round_ms']:>9.3f} {s['ledger_pct']:>8.3f}", file=out)


def default_paths():
    root = Path(os.environ.get("TRI_WORK", Path.home() / "tfp" / "tri")) / "results"
    csv_p = root / "x_decode_index.csv"
    jsonl_p = root / "x_decode_index.jsonl"
    if csv_p.is_file():
        return [csv_p]
    if jsonl_p.is_file():
        return [jsonl_p]
    return [csv_p]


def default_correctness_path():
    root = Path(os.environ.get("TRI_WORK", Path.home() / "tfp" / "tri")) / "results"
    return root / "t_hipdecode.jsonl"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Analyze x_decode_index CSV/JSONL: speedup table, gate, round savings")
    ap.add_argument("paths", nargs="*", help="CSV and/or JSONL result files (default: $TRI_WORK/results/x_decode_index.csv)")
    ap.add_argument("--solo-round-ms", type=float, default=56.87,
                    help="LEDGER solo round denominator (ms; 789f18f7 solo round measured)")
    ap.add_argument("--four-round-ms", type=float, default=117.60,
                    help="LEDGER four-stream round denominator (ms; derived from +5%% decode 5.60 ms via T=5.60*1.05/0.05)")
    ap.add_argument("--solo-rows", type=float, default=4.8, help="LEDGER live 1214 rows/round solo (~4.8)")
    ap.add_argument("--four-rows", type=float, default=15.5, help="LEDGER 15-16 rows at four streams (midpoint 15.5)")
    ap.add_argument("--gate-min-context", type=int, default=GATE_MIN_CONTEXT,
                    help="gate context threshold in tokens (default 76*1024)")
    ap.add_argument("--gate-threshold", type=float, default=GATE_MIN_THRESHOLD,
                    help="owner gate is fixed at >=2.0x; values below 2.0 are refused and any other value is "
                         "DIAGNOSTIC only (never a gate PASS)")
    ap.add_argument("--run-id", default=None,
                    help="expected bench run id; default: the single run id in the bench receipts")
    ap.add_argument("--allow-run-id", action="append", default=None,
                    help="explicitly allow a correctness receipt from another run id (repeatable)")
    ap.add_argument("--correctness", default=None,
                    help="passing t_hipdecode.py JSONL result file with the same hsaco sha256 "
                         "(default: $TRI_WORK/results/t_hipdecode.jsonl)")
    a = ap.parse_args(argv)
    if a.gate_threshold < GATE_MIN_THRESHOLD:
        ap.error(f"--gate-threshold {a.gate_threshold} is below the fixed >=2.0x owner gate")
    paths = a.paths or default_paths()
    records = read_records(paths)
    setups = read_setup_records(paths)
    corr_path = Path(a.correctness) if a.correctness else default_correctness_path()
    gate = gate_eval(records, min_context=a.gate_min_context, gate_threshold=a.gate_threshold,
                     correctness=str(corr_path) if corr_path.is_file() else {"error": f"correctness result file not found: {corr_path}"},
                     setups=setups if setups else None,
                     expected_run_id=a.run_id, allowed_run_ids=a.allow_run_id)
    if not corr_path.is_file():
        gate["correctness"]["reasons"].append(f"correctness result file not found: {corr_path}")
        gate["correctness"]["ok"] = False
        if "correctness receipt not passing:" not in " ".join(gate["reasons"]):
            gate["reasons"].append("correctness receipt not passing: " + "; ".join(gate["correctness"]["reasons"]))
        if gate["status"] not in ("NO_GATE_CELLS",):
            gate["status"] = ("DIAGNOSTIC_" if gate.get("diagnostic") else "") + "INCOMPLETE"
    savings = round_savings(records, solo_round_ms=a.solo_round_ms, four_round_ms=a.four_round_ms,
                            solo_rows=a.solo_rows, four_rows=a.four_rows, min_context=a.gate_min_context)
    print_report(records, gate, savings, a.solo_round_ms, a.four_round_ms, a.solo_rows, a.four_rows)
    if gate["status"] != "PASS":
        print(f"\nGATE NOT PASSED: status={gate['status']} label={gate.get('label', 'GATE')}; "
              f"reasons={len(gate['reasons'])}", file=sys.stdout)
    return 0 if gate["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
