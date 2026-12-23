#!/usr/bin/env python3
"""Extract the per-accumulator-element fma side of the deployed Triton indexer variants.

Usage:
  fma_sides.py DISASM_DIR [AOT_JSON] [-o OUT]

DISASM_DIR holds `llvm-objdump -d --mcpu=gfx1151` texts named `_index_score.<hash16>.s` and
`_index_score_cand.<hash16>.s`. AOT_JSON (default: the deployed kit's aot.json if present, else
$TF_TRI_KIT_AOT) maps each variant to its full 64-hex sha256. For every `_index_score` /
`_index_score_cand` variant in aot.json this script symbolically executes the epilogue after the last
WMMA pair through the LDS store and emits `{"<fn>": {"<full sha256>": "0xNN"}}`, where bit e of mask NN is
set iff WMMA accumulator element e has the Triton hi-fma side:
  lo-fma: v_mul_f32(relu_hi, w_hi) ; v_fmac_f32(relu_lo, w_lo, p)   (deployed daf8034e)
  hi-fma: v_mul_f32(relu_lo, w_lo) ; v_fmac_f32(relu_hi, w_hi, p)   (deployed f4c42230 even elements)
with the epilogue being relu max(x,x) -> max(0,x), the Triton mul/fmac pair, and the DPP butterfly
row_xmask 8,4,2,1 (row_mask:0xf bank_mask:0xf bound_ctrl:1). Element e covers key positions t mod 16 in
{2e, 2e+1}. Any variant whose epilogue is not exactly 8 such elements plus that DPP chain is refused:
non-zero exit with a clear message to stderr, no output written. Python stdlib only; CPU-only.
"""
import argparse
import json
import os
import re
import sys
from collections import defaultdict

LINE_RE = re.compile(r"^\s*([a-z][a-z0-9_.]*)\s+(.*?)\s*//\s*([0-9a-fA-F]+):")
FUNC_RE = re.compile(r"^\s*[0-9a-fA-F]+\s+<([^>]+)>:\s*$")
RANGE_RE = re.compile(r"^v\[(\d+):(\d+)\]$")
REG_RE = re.compile(r"^v(\d+)$")
DEFAULT_AOT = ("/home/dturini/projects/strix-pair-deploy/build/imgph-escape/tri-kit/gfx1151/aot.json")
FN_NAMES = ("_index_score", "_index_score_cand")
ZERO_LITS = ("0", "0x0", "0.0", "0.000000")

# Supported epilogue grammar. Verified to be the complete modifier/operand grammar present in the
# deployed Triton texts (inputs/kit-isa/_index_score.*.s, _index_score_cand.*.s) and the compiled
# HIP text (lead/phase2b-isa/aux_index_dec.s); derive from those texts, never relax without a new
# derivation. Anything with clamp/omod/neg/abs, extra modifiers/operands, other row controls or an
# unmodelled form is refused with EpilogueError.
#   v_add_f32_dpp vDST, vSRC, vSRC row_xmask:{8,4,2,1} row_mask:0xf bank_mask:0xf bound_ctrl:1
#       (also no quad_perm/row_shr/row_share/row_bcast/sext/neg/abs/clamp/omod; vSRC repeated)
#   v_mul_f32[_e32]  vDST, vA, vB        (plain vN operands, no modifiers)
#   v_fmac_f32[_e32] vDST, vA, vB        (plain vN operands, no modifiers)
#   v_max_f32[_e32]  vDST, vA, vB        (plain vN; vA/vB may be a zero literal, no modifiers)
#   v_lshlrev_b32[_e32] vDST, SHIFT, vSRC (plain vN; SHIFT integer literal, no modifiers)
#   v_mov_b32[_e32]  vDST, vSRC          (plain vN dst; vN/scalar/literal src, no modifiers)
# Dual-issue v_dual_* halves are split by split_ins and each half obeys the same grammar.
# Downstream post-final instructions allowed to touch a reduced result (all appear in the
# deployed texts): v_cndmask_b32, v_cmp_neq_f32, v_xor_b32, v_cmp_gt_i32, v_and_b32,
# v_lshlrev_b32, v_add_nc_u32, v_mov_b32, and the ds_store_b128 score-store pair.
DPP_GRAMMAR_RE = re.compile(
    r"^(v\d+),\s*(v\d+),\s*(v\d+)\s+row_xmask:(8|4|2|1)\s+row_mask:0xf\s+"
    r"bank_mask:0xf\s+bound_ctrl:1$")
PLAIN_VREG_RE = re.compile(r"^v\d+$")
VTOKEN_RE = re.compile(r"^v\d+(?:\.[lh])?$")
VRANGE_TOKEN_RE = re.compile(r"^v\[(\d+):(\d+)\]$")
STOKEN_RE = re.compile(r"^(?:s\d+|s\[\d+:\d+\]|vcc_lo|vcc_hi|null|exec_lo|exec_hi)$")
LITERAL_RE = re.compile(r"^-?(?:0x[0-9a-fA-F]+|\d+(?:\.\d*)?|\.\d+)$")
DOWNSTREAM_ARITY = {
    "v_cndmask_b32": (3, 4),
    "v_cmp_neq_f32": (3,),
    "v_xor_b32": (3,),
    "v_cmp_gt_i32": (3,),
    "v_and_b32": (3,),
    "v_lshlrev_b32": (3,),
    "v_add_nc_u32": (3,),
    "v_mov_b32": (2,),
}


class EpilogueError(Exception):
    pass


def base_mnemonic(m):
    if m.startswith("v_dual_"):
        m = "v_" + m[len("v_dual_"):]
    if m.endswith("_e32") or m.endswith("_e64"):
        m = m[:-4]
    return m


def split_ins(mnem, ops):
    """Split a dual-issue instruction into its (base mnemonic, operand string) halves."""
    if "::" in ops:
        left, right = ops.split("::", 1)
        right = right.strip()
        bits = right.split(None, 1)
        rm = bits[0]
        rops = bits[1] if len(bits) > 1 else ""
        return [(base_mnemonic(mnem), left.strip()), (base_mnemonic(rm), rops.strip())]
    return [(base_mnemonic(mnem), ops.strip())]


def regs_of(dst):
    dst = dst.strip()
    m = RANGE_RE.match(dst)
    if m:
        return ["v%d" % k for k in range(int(m.group(1)), int(m.group(2)) + 1)]
    if REG_RE.match(dst):
        return [dst]
    return []


def parse_operands(ops):
    return [x.strip() for x in ops.split(",")] if ops else []


def parse_dpp(ops):
    """Parse only the exact v_add_f32_dpp grammar present in the deployed Triton and HIP texts
    (see DPP_GRAMMAR_RE comment above); raise EpilogueError on every extra/missing modifier."""
    ops = ops.strip()
    m = DPP_GRAMMAR_RE.match(ops)
    if not m:
        raise EpilogueError("unmodelled v_add_f32_dpp operand/modifier grammar: %r (supported: "
                            "vDST, vSRC, vSRC row_xmask:{8,4,2,1} row_mask:0xf bank_mask:0xf "
                            "bound_ctrl:1; no clamp/omod/neg/abs/quad_perm/other modifiers)" % ops)
    dst, s0, s1, xm = m.groups()
    if s0 != s1:
        raise EpilogueError("v_add_f32_dpp operands must be dst, vSRC, vSRC (same source twice): %r" % ops)
    return {"dst": dst, "s0": s0, "s1": s1, "xmask": int(xm),
            "row_mask": 0xF, "bank_mask": 0xF, "bound_ctrl": 1, "mods": ops[len(dst) + len(s0) + len(s1):].strip()}


def _strict_token(tok):
    return bool(VTOKEN_RE.match(tok) or STOKEN_RE.match(tok) or LITERAL_RE.match(tok))


def strict_epilogue_op(bm, ops):
    """Validate one classified arithmetic/copy half against the derived grammar; return operands."""
    parts = parse_operands(ops)
    if bm in ("v_mul_f32", "v_fmac_f32"):
        if len(parts) != 3 or not all(PLAIN_VREG_RE.match(p) for p in parts):
            raise EpilogueError("unmodelled %s operand/modifier grammar: %r (supported: "
                                "vDST, vA, vB plain vN; no clamp/omod/neg/abs)" % (bm, ops))
        return parts
    if bm == "v_max_f32":
        if (len(parts) != 3 or not PLAIN_VREG_RE.match(parts[0]) or
                not PLAIN_VREG_RE.match(parts[2]) or
                not (PLAIN_VREG_RE.match(parts[1]) or parts[1] in ZERO_LITS)):
            raise EpilogueError("unmodelled %s operand/modifier grammar: %r (supported: "
                                "vDST, vA, vB with vA/vB plain vN or zero literal; no clamp/omod/neg/abs)"
                                % (bm, ops))
        return parts
    if bm == "v_lshlrev_b32":
        if (len(parts) != 3 or not PLAIN_VREG_RE.match(parts[0]) or
                not LITERAL_RE.match(parts[1]) or not PLAIN_VREG_RE.match(parts[2])):
            raise EpilogueError("unmodelled %s operand/modifier grammar: %r (supported: "
                                "vDST, SHIFT literal, vSRC plain vN; no clamp/omod/neg/abs)" % (bm, ops))
        return parts
    if bm == "v_mov_b32":
        if len(parts) != 2 or not PLAIN_VREG_RE.match(parts[0]) or not _strict_token(parts[1]):
            raise EpilogueError("unmodelled %s operand/modifier grammar: %r (supported: "
                                "vDST, vSRC plain vN/scalar/literal; no clamp/omod/neg/abs)" % (bm, ops))
        return parts
    raise EpilogueError("not a classified epilogue op: %s %s" % (bm, ops))


def strict_downstream_op(bm, ops):
    """Validate a downstream (post-final) instruction allowed to consume a final reduction value."""
    parts = parse_operands(ops)
    arity = DOWNSTREAM_ARITY.get(bm)
    if arity is None:
        raise EpilogueError("unmodelled downstream instruction: %s %s" % (bm, ops))
    if len(parts) not in arity:
        raise EpilogueError("unmodelled %s operand count %d (supported %r): %r; no clamp/omod/neg/abs"
                            % (bm, len(parts), arity, ops))
    if bm in ("v_lshlrev_b32",):
        return strict_epilogue_op(bm, ops)
    if bm == "v_mov_b32":
        return strict_epilogue_op(bm, ops)
    if not all(_strict_token(p) for p in parts):
        raise EpilogueError("unmodelled %s operand/modifier token in %r (no clamp/omod/neg/abs)" %
                            (bm, ops))
    return parts


def vregs_of_token(tok):
    """Expand a vector operand token (vN, vN.l/h, v[a:b]) to plain register names; [] otherwise."""
    tok = tok.strip()
    m = VTOKEN_RE.match(tok)
    if m:
        return ["v" + re.match(r"^v(\d+)", tok).group(1)]
    m = VRANGE_TOKEN_RE.match(tok)
    if m:
        return ["v%d" % k for k in range(int(m.group(1)), int(m.group(2)) + 1)]
    return []


def vector_rw(bm, ops):
    """Generic conservative vector register read/write sets for one split instruction half."""
    parts = parse_operands(ops)
    if not parts:
        return [], []
    if bm.startswith(("ds_store", "global_store", "buffer_store", "s_store")):
        reads = set()
        for p in parts:
            reads.update(vregs_of_token(p))
        return [], sorted(reads)
    dst = vregs_of_token(parts[0]) if not parts[0].startswith(("s", "vcc_", "null", "exec")) else []
    reads = set()
    for p in parts[1:]:
        reads.update(vregs_of_token(p))
    return dst, sorted(reads)


def _apply_token_writes(tokens, assignments, context):
    """Apply simultaneous writes {reg: frozenset tokens}. Refuse destructive overwrites of a
    final-reduction value (one whose element no longer lives in any register)."""
    old = {r: frozenset(v) for r, v in tokens.items()}
    new = dict(old)
    for reg, toks in assignments.items():
        if len(toks) > 1:
            raise EpilogueError("%s: instruction mixes final-reduction elements %r in %s" %
                                (context, sorted(toks), reg))
        if toks:
            new[reg] = frozenset(toks)
        else:
            new.pop(reg, None)
    live = set()
    for v in new.values():
        live.update(v)
    for reg, toks in assignments.items():
        dropped = old.get(reg, frozenset()) - frozenset(toks)
        for e in dropped:
            if e not in live:
                raise EpilogueError("%s: final-reduction value of element %d in %s was overwritten before "
                                    "its store" % (context, e, reg))
    tokens.clear()
    tokens.update(new)


def check_triton_store_liveness(insns, start_idx, store_idx, final_idx_to_elem, context=""):
    """Track which accumulator element each register carries from its final DPP reduction to the
    score store pair. Require the pair to be two ds_store_b128 at LDS offsets 0 and 16, writing
    slots 0..3 and 4..7 exactly with elements 0..7 (the contract element-to-store mapping:
    element e covers key positions 2e+(lane>>4)). Any overwrite, remap, mix or unmodelled
    instruction/copy touching a final value is refused."""
    # locate the two consecutive ds_store_b128 score stores after the last WMMA
    first = store_idx
    if not insns[first]["mnem"].startswith("ds_store_b128"):
        raise EpilogueError("score store boundary at %d is not ds_store_b128: %s" %
                            (first, insns[first]["raw"].strip()))
    if first + 1 >= len(insns) or not insns[first + 1]["mnem"].startswith("ds_store_b128"):
        raise EpilogueError("expected two consecutive ds_store_b128 score stores after last WMMA, "
                            "found only one at %d" % first)
    store_insns = insns[first:first + 2]
    stores = []
    base_regs = []
    for ins in store_insns:
        m = re.match(r"^(v\d+),\s*(v\[\d+:\d+\])(?:\s+offset:(\d+))?$", ins["ops"].strip())
        if not m:
            raise EpilogueError("unmodelled score store operand/modifier grammar: %r (supported: "
                                "vADDR, v[a:b] [offset:NN])" % ins["ops"])
        addr, rng, off = m.groups()
        regs = regs_of(rng)
        off = int(off) if off is not None else 0
        if len(regs) != 4:
            raise EpilogueError("score store data range %s is not 4 registers" % rng)
        if off not in (0, 16):
            raise EpilogueError("score store offset %d is not 0 or 16" % off)
        base_regs.append(addr)
        stores.append((off, regs))
    if base_regs[0] != base_regs[1]:
        raise EpilogueError("score store pair uses different address registers: %s vs %s" %
                            (base_regs[0], base_regs[1]))
    if sorted(off for off, _ in stores) != [0, 16]:
        raise EpilogueError("score store pair offsets are not exactly {0,16}: %r" %
                            [off for off, _ in stores])
    tokens = {}
    for i in range(start_idx, first):
        ins = insns[i]
        mn, ops = ins["mnem"], ins["ops"]
        if mn == "v_wmma_f32_16x16x16_bf16":
            continue
        if mn == "v_add_f32_dpp":
            d = parse_dpp(ops)
            src_toks = set()
            for r in vregs_of_token(d["s0"]):
                src_toks.update(tokens.get(r, ()))
            if src_toks:
                raise EpilogueError("DPP at %d consumes a final-reduction value (elements %r): %s" %
                                    (i, sorted(src_toks), ins["raw"].strip()))
            if d["xmask"] == 1:
                if i not in final_idx_to_elem:
                    raise EpilogueError("final DPP at %d is not in the classified final list" % i)
                elem = final_idx_to_elem[i]
                _apply_token_writes(tokens, {d["dst"]: {elem}}, "%s DPP %d" % (context, i))
            else:
                _apply_token_writes(tokens, {d["dst"]: set()}, "%s DPP %d" % (context, i))
            continue
        assignments = {}
        for bm, bops in split_ins(mn, ops):
            if bm in ("v_max_f32", "v_mul_f32", "v_fmac_f32"):
                parts = strict_epilogue_op(bm, bops)
                dst = parts[0]
                read_regs = set()
                for p in parts[1:]:
                    read_regs.update(vregs_of_token(p))
                if tokens.get(dst) or any(tokens.get(r) for r in read_regs):
                    raise EpilogueError("post-final %s at %d touches a final-reduction value: %s" %
                                        (bm, i, ins["raw"].strip()))
                assignments[dst] = set()
            elif bm in DOWNSTREAM_ARITY:
                parts = strict_downstream_op(bm, bops)
                dst_regs = vregs_of_token(parts[0]) if not parts[0].startswith(("s", "vcc_", "null", "exec")) else []
                read_regs = set()
                for p in parts[1:]:
                    read_regs.update(vregs_of_token(p))
                toks = set()
                for r in read_regs:
                    toks.update(tokens.get(r, ()))
                if len(toks) > 1:
                    raise EpilogueError("%s %s at %d mixes final-reduction elements %r" %
                                        (bm, ins["raw"].strip(), i, sorted(toks)))
                for dr in dst_regs:
                    assignments[dr] = set(toks)
            else:
                dst_regs, read_regs = vector_rw(bm, bops)
                if any(tokens.get(r) for r in read_regs) or any(tokens.get(r) for r in dst_regs):
                    raise EpilogueError("unmodelled instruction at %d touches a final-reduction value: %s" %
                                        (i, ins["raw"].strip()))
        if assignments:
            _apply_token_writes(tokens, assignments, "%s at %d" % (context, i))
    # validate the store boundary
    slots_seen = set()
    for off, regs in stores:
        for k, r in enumerate(regs):
            slot = off // 4 + k
            slots_seen.add(slot)
            toks = tokens.get(r, frozenset())
            if toks != {slot}:
                raise EpilogueError("%s: stored register %s at score slot %d carries final-reduction "
                                    "element(s) %r, expected exactly [%d]" %
                                    (context, r, slot, sorted(toks), slot))
    if slots_seen != set(range(8)):
        raise EpilogueError("%s: score store slots covered %r != 0..7" % (context, sorted(slots_seen)))
    # After the score store pair the deployed Triton texts contain only literal-zero v_mov_b32
    # moves (verified across all 14 deployed variants); a register/scalar-source plain v_mov_b32 is
    # an unmodelled copy/overwrite of the output path and is refused.
    for j in range(first + 2, len(insns)):
        ins = insns[j]
        for bm, bops in split_ins(ins["mnem"], ins["ops"]):
            if bm == "v_mov_b32":
                parts = strict_epilogue_op(bm, bops)
                if not LITERAL_RE.match(parts[1]):
                    raise EpilogueError("%s: unmodelled register/scalar v_mov_b32 copy after the score "
                                        "store at %d: %s" % (context, j, ins["raw"].strip()))
    return True


def parse_functions(text):
    funcs = []
    cur = None
    for line in text.splitlines():
        m = FUNC_RE.match(line)
        if m:
            cur = {"name": m.group(1), "insns": []}
            funcs.append(cur)
            continue
        if cur is None:
            continue
        lm = LINE_RE.match(line)
        if lm:
            cur["insns"].append({"mnem": lm.group(1), "ops": lm.group(2).strip(),
                                 "addr": int(lm.group(3), 16), "raw": line})
    return funcs


class Node:
    def __init__(self, kind, **kw):
        self.kind = kind
        self.__dict__.update(kw)

    def __repr__(self):
        return "%s(%s)" % (self.kind, ", ".join("%s=%r" % (k, v) for k, v in self.__dict__.items()
                                                 if k != "kind"))


def find_weight_roles(insns, last_wmma, end_idx):
    """Find the two u16 weight loads (offset 0 = w_lo, 32 = w_hi) before the epilogue and the
    v_lshlrev_b32 <<16 registers holding them."""
    loads = []
    for i in range(0, last_wmma + 1):
        ins = insns[i]
        if ins["mnem"] not in ("buffer_load_u16", "global_load_u16"):
            continue
        parts = parse_operands(ins["ops"])
        if len(parts) < 3:
            continue
        mo = re.search(r"offset:(\d+)", ins["ops"])
        off = int(mo.group(1)) if mo else 0
        loads.append((i, parts[0], off, ins["mnem"], parts))
    l0 = [x for x in loads if x[2] == 0]
    l32 = [x for x in loads if x[2] == 32]
    if len(loads) != 2 or len(l0) != 1 or len(l32) != 1:
        raise EpilogueError("expected exactly two u16 weight loads (offset 0 and 32) before the epilogue, "
                            "found %r" % [(x[0], x[1], x[2]) for x in loads])
    if l0[0][4][1] != l32[0][4][1]:
        raise EpilogueError("weight loads do not share a base address register: %r vs %r" %
                            (l0[0][4][1], l32[0][4][1]))
    start = min(l0[0][0], l32[0][0])
    loaded = {l0[0][1]: "lo", l32[0][1]: "hi"}
    wmap = {}
    for i in range(start, min(end_idx + 1, len(insns))):
        mn, ops = insns[i]["mnem"], insns[i]["ops"]
        if i > start and any(b[0].startswith("s_cbranch") or b[0] == "s_branch"
                             for b in split_ins(mn, ops)):
            break
        if mn.endswith("_u16"):
            continue
        for bm, bops in split_ins(mn, ops):
            parts = parse_operands(bops)
            if not parts:
                continue
            dst = parts[0]
            if bm == "v_mov_b32" and len(parts) >= 2:
                src = parts[1]
                if src in loaded:
                    loaded[dst] = loaded[src]
                elif src in wmap:
                    wmap[dst] = wmap[src]
                continue
            if bm == "v_lshlrev_b32" and len(parts) >= 3 and parts[1] == "16":
                src = parts[2]
                if src in loaded:
                    wmap[dst] = loaded[src]
                elif src in wmap:
                    wmap[dst] = wmap[src]
                continue
            for r in regs_of(dst):
                loaded.pop(r, None)
                wmap.pop(r, None)
        if set(wmap.values()) >= {"lo", "hi"}:
            break
    roles = {}
    for r, role in wmap.items():
        if role in ("lo", "hi") and role not in roles:
            roles[role] = r
    if "lo" not in roles or "hi" not in roles:
        raise EpilogueError("could not find the <<16 weight registers from the two u16 loads: %r" % (wmap,))
    return roles


def analyze_triton_variant(text, fn_name=None):
    funcs = parse_functions(text)
    if fn_name is None:
        cands = [f for f in funcs if f["name"] in FN_NAMES] or funcs
        if not cands:
            raise EpilogueError("no function found in disassembly")
        f = cands[0]
    else:
        got = [f for f in funcs if f["name"] == fn_name]
        if not got:
            raise EpilogueError("function %s not found in disassembly" % fn_name)
        f = got[0]
    return analyze_triton_insns(f["insns"], f["name"])


def analyze_triton_insns(insns, fn_name=""):
    wmm = [i for i, ins in enumerate(insns) if ins["mnem"] == "v_wmma_f32_16x16x16_bf16"]
    if len(wmm) < 2:
        raise EpilogueError("need at least two v_wmma_f32_16x16x16_bf16 instructions")
    last = wmm[-1]
    pair = wmm[-2:]
    store_idx = None
    for i in range(last + 1, len(insns)):
        mn = insns[i]["mnem"]
        if any(mn.startswith(x) for x in ("ds_store", "global_store", "buffer_store", "s_store")):
            store_idx = i
            break
    if store_idx is None:
        raise EpilogueError("no score store after the last WMMA")
    end_idx = store_idx
    wroles = find_weight_roles(insns, last, end_idx)
    state = {}
    inv_wroles = {r: role for role, r in wroles.items()}
    for role, r in wroles.items():
        state[r] = Node("w", role=role)
    # identify the last pair's accumulator ranges (element e = register offset e in each range)
    dests = []
    for idx in pair:
        ins = insns[idx]
        m = re.match(r"v_wmma_f32_16x16x16_bf16\s+(v\[\d+:\d+\])", ins["mnem"] + " " + ins["ops"])
        if not m:
            raise EpilogueError("unparseable WMMA: %s" % ins["raw"].strip())
        dests.append((regs_of(m.group(1)), idx))
    dests.sort(key=lambda x: int(x[0][0][1:]))
    chain_of_range = {}
    for ci, (rr, _) in enumerate(dests):
        for e, r in enumerate(rr):
            chain_of_range[r] = ("C%d" % ci, e)
    finals = []
    dpp_counts = defaultdict(int)
    relu_counts = defaultdict(int)
    start = min(pair)
    for i in range(start, store_idx):
        ins = insns[i]
        mn = ins["mnem"]
        old = dict(state)
        writes = []
        if mn == "v_wmma_f32_16x16x16_bf16":
            if i in pair:
                m = re.match(r"v_wmma_f32_16x16x16_bf16\s+(v\[\d+:\d+\])", mn + " " + ins["ops"])
                for r in regs_of(m.group(1)):
                    ch, e = chain_of_range[r]
                    writes.append((r, Node("acc", chain=ch, elem=e)))
            for r, v in writes:
                if v is None:
                    state.pop(r, None)
                else:
                    state[r] = v
            continue
        for bm, ops in split_ins(mn, ins["ops"]):
            if bm == "v_add_f32_dpp":
                d = parse_dpp(ops)
                st0, st1 = old.get(d["s0"]), old.get(d["s1"])
                if st0 is None or st0 is not st1:
                    writes.append((d["dst"], None))
                    continue
                nd = Node("dpp", xmask=d["xmask"], src=st0)
                dpp_counts[d["xmask"]] += 1
                writes.append((d["dst"], nd))
                if d["xmask"] == 1:
                    finals.append((d["dst"], nd, i))
                continue
            if bm == "v_max_f32":
                parts = strict_epilogue_op(bm, ops)
                dst, r0, r1 = parts[0], parts[1], parts[2]
                st0, st1 = old.get(r0), old.get(r1)
                if r0 == r1 and st0 is not None and st0.kind == "acc":
                    relu_counts["self"] += 1
                    writes.append((dst, Node("relu1", chain=st0.chain, elem=st0.elem, src=st0)))
                elif r0 in ZERO_LITS and st1 is not None and st1.kind == "relu1":
                    relu_counts["zero"] += 1
                    writes.append((dst, Node("relu2", chain=st1.chain, elem=st1.elem, src=st1)))
                else:
                    writes.append((dst, None))
                continue
            if bm == "v_mul_f32":
                parts = strict_epilogue_op(bm, ops)
                dst = parts[0]
                writes.append((dst, Node("mul", s0=old.get(parts[1]), s1=old.get(parts[2]),
                                         r0=parts[1], r1=parts[2], dst=dst)))
                continue
            if bm == "v_fmac_f32":
                parts = strict_epilogue_op(bm, ops)
                dst = parts[0]
                writes.append((dst, Node("fma", s0=old.get(parts[1]), s1=old.get(parts[2]),
                                         add=old.get(dst), r0=parts[1], r1=parts[2], dst=dst)))
                continue
            if bm == "v_lshlrev_b32":
                parts = strict_epilogue_op(bm, ops)
                dst = parts[0]
                if parts[1] == "16" and dst in inv_wroles:
                    writes.append((dst, Node("w", role=inv_wroles[dst])))
                else:
                    writes.append((dst, None))
                continue
            if bm == "v_mov_b32":
                parts = strict_epilogue_op(bm, ops)
                writes.append((parts[0], old.get(parts[1])))
                continue
            parts = parse_operands(ops)
            if not parts:
                continue
            dst = parts[0]
            for r in regs_of(dst):
                writes.append((r, None))
        for r, v in writes:
            if v is None:
                state.pop(r, None)
            else:
                state[r] = v
        if len(finals) > 8:
            raise EpilogueError("more than 8 final DPP (xmask:1) results collected")
    if len(finals) != 8:
        raise EpilogueError("expected 8 final DPP (xmask:1) results, found %d (stopped at %d)" %
                            (len(finals), end_idx))
    if dpp_counts != {1: 8, 2: 8, 4: 8, 8: 8}:
        raise EpilogueError("DPP xmask counts %r != 8 each of 8,4,2,1" % dict(dpp_counts))
    if relu_counts != {"self": 16, "zero": 16}:
        raise EpilogueError("relu instruction counts %r != 16 self-max and 16 zero-max" % dict(relu_counts))
    elements = {}
    final_idx_to_elem = {}
    seen_final_dst = set()
    for dst, nd, idx in finals:
        if dst in seen_final_dst:
            raise EpilogueError("duplicate final DPP destination %s in the epilogue" % dst)
        seen_final_dst.add(dst)
        order = []
        x = nd
        while x.kind == "dpp":
            order.append(x.xmask)
            x = x.src
        if order != [1, 2, 4, 8]:
            raise EpilogueError("DPP chain order %r != [1,2,4,8] for %s" % (order, dst))
        if x.kind != "fma":
            raise EpilogueError("pre-DPP result %r is not v_fmac_f32 for %s" % (x, dst))
        add = x.add
        if add is None or add.kind != "mul":
            raise EpilogueError("v_fmac_f32 addend %r is not the v_mul_f32 result for %s" % (add, dst))
        if add.dst != x.dst:
            raise EpilogueError("v_fmac_f32 dst %s != v_mul_f32 dst %s (extra copy between them)" %
                                (x.dst, add.dst))
        elems = set()
        relu_chains = []
        for node in (x, add):
            for y in (node.s0, node.s1):
                if y is not None and y.kind == "relu2":
                    elems.add(y.elem)
                    relu_chains.append(y.chain)
        if len(elems) != 1:
            raise EpilogueError("v_mul/fmac pair for %s does not use one element index of the two chains: %r" %
                                (dst, elems))
        elem = elems.pop()
        # classify relative to the weight pairing: the chain paired with w_hi is HI, with w_lo is LO
        def pair_roles(node):
            s0, s1 = node.s0, node.s1
            if s0 is not None and s1 is not None and {s0.kind, s1.kind} == {"relu2", "w"}:
                relu = s0 if s0.kind == "relu2" else s1
                wt = s0 if s0.kind == "w" else s1
                return relu, wt
            raise EpilogueError("unexpected operands %r %r in %s" % (s0, s1, node.kind))
        mr, mw = pair_roles(add)
        fr, fw = pair_roles(x)
        if mr.elem != elem or fr.elem != elem:
            raise EpilogueError("element %d epilogue mixes accumulator elements" % elem)
        chain_roles = {}
        for relu, wt in ((mr, mw), (fr, fw)):
            if relu.chain in chain_roles and chain_roles[relu.chain] != wt.role:
                raise EpilogueError("element %d chain %s paired with both %s and %s" %
                                    (elem, relu.chain, chain_roles[relu.chain], wt.role))
            chain_roles[relu.chain] = wt.role
        if len(chain_roles) != 2 or set(chain_roles.values()) != {"lo", "hi"}:
            raise EpilogueError("element %d does not pair the two chains one-to-one with w_lo/w_hi: %r" %
                                (elem, chain_roles))
        if mr.chain == fr.chain:
            raise EpilogueError("element %d uses chain %s in both mul and fmac" % (elem, mr.chain))

        def operand_roles(op, relu_chain):
            if op is None:
                return None
            if op.kind == "relu2":
                return "R_" + chain_roles[op.chain]
            if op.kind == "w":
                return "W_" + op.role
            return "?"

        mul_roles = (operand_roles(add.s0, mr.chain), operand_roles(add.s1, mr.chain))
        fma_roles = (operand_roles(x.s0, fr.chain), operand_roles(x.s1, fr.chain))
        if fma_roles[0] == "R_lo":
            side = "lo"
            want = (("R_hi", "W_hi"), ("R_lo", "W_lo"))
        elif fma_roles[0] == "R_hi":
            side = "hi"
            want = (("R_lo", "W_lo"), ("R_hi", "W_hi"))
        else:
            raise EpilogueError("element %d v_fmac_f32 src0 role %r is not a relu" % (elem, fma_roles[0]))
        if (mul_roles, fma_roles) != want:
            raise EpilogueError("element %d side %s has mul=%r fma=%r; deployed Triton order is mul=%r fma=%r" %
                                (elem, side, mul_roles, fma_roles, want[0], want[1]))
        if elem in elements:
            raise EpilogueError("duplicate accumulator element %d in the epilogue" % elem)
        elements[elem] = {"side": side, "mul_roles": mul_roles, "fma_roles": fma_roles,
                          "chain_roles": chain_roles, "store": dst}
        final_idx_to_elem[idx] = elem
    if set(elements) != set(range(8)):
        raise EpilogueError("epilogue elements %r != 0..7" % sorted(elements))
    check_triton_store_liveness(insns, start, store_idx, final_idx_to_elem,
                                context="%s" % (fn_name or "triton"))
    mask = 0
    for e in range(8):
        if elements[e]["side"] == "hi":
            mask |= 1 << e
    return {"fn": fn_name, "mask": mask, "elements": elements, "dpp": dict(dpp_counts),
            "relu_counts": dict(relu_counts), "wroles": wroles}


def side_templates(text):
    """Extract the Triton lo-fma and hi-fma operand-position templates from a Triton text that
    contains both sides (e.g. f4c42230). Returns {'lo': {...}, 'hi': {...}}."""
    r = analyze_triton_variant(text)
    out = {}
    for e, info in r["elements"].items():
        side = info["side"]
        tpl = {"mul_roles": info["mul_roles"], "fma_roles": info["fma_roles"]}
        if side in out and out[side] != tpl:
            raise EpilogueError("Triton %s template differs between elements" % side)
        out[side] = tpl
    if "lo" not in out or "hi" not in out:
        raise EpilogueError("Triton reference does not contain both lo-fma and hi-fma elements")
    return out


def load_aot_variants(aot_path):
    with open(aot_path) as f:
        d = json.load(f)
    variants = defaultdict(dict)  # fn -> hash16 -> full hash
    for k in d.get("kernels", []):
        fn = k.get("fn")
        if fn not in FN_NAMES:
            continue
        h = k.get("hash")
        if not isinstance(h, str) or len(h) != 64:
            raise EpilogueError("aot.json entry for %s has invalid hash %r" % (fn, h))
        variants[fn][h[:16]] = h
    return variants


def main(argv=None):
    ap = argparse.ArgumentParser(description="extract Triton indexer fma-side mask per deployed variant")
    ap.add_argument("disasm_dir", help="directory with _index_score.<hash16>.s / _index_score_cand.<hash16>.s")
    ap.add_argument("aot_json", nargs="?", default=None, help="deployed kit aot.json")
    ap.add_argument("-o", "--out", default=None, help="output JSON path (default stdout)")
    args = ap.parse_args(argv)
    aot = args.aot_json or os.environ.get("TF_TRI_KIT_AOT") or DEFAULT_AOT
    if not os.path.isfile(aot):
        sys.stderr.write("fma_sides.py: aot.json not found: %s (pass it as the second argument)\n" % aot)
        return 2
    try:
        variants = load_aot_variants(aot)
    except Exception as e:
        sys.stderr.write("fma_sides.py: cannot read aot.json %s: %s\n" % (aot, e))
        return 2
    ddir = args.disasm_dir
    if not os.path.isdir(ddir):
        sys.stderr.write("fma_sides.py: disassembly directory not found: %s\n" % ddir)
        return 2
    # exact correspondence between aot.json variants and .s files
    expected = set()
    for fn, hs in variants.items():
        for h16 in hs:
            expected.add("%s.%s.s" % (fn, h16))
    present = set()
    for name in os.listdir(ddir):
        for fn in FN_NAMES:
            if name.startswith(fn + ".") and name.endswith(".s"):
                # only exact `<fn>.<16hex>.s`
                mid = name[len(fn) + 1:-2]
                if re.fullmatch(r"[0-9a-f]{16}", mid):
                    present.add(name)
    missing = sorted(expected - present)
    extra = sorted(present - expected)
    if missing:
        sys.stderr.write("fma_sides.py: missing disassembly for aot.json variants: %s\n" % ", ".join(missing))
        return 1
    if extra:
        sys.stderr.write("fma_sides.py: disassembly files not in aot.json: %s\n" % ", ".join(extra))
        return 1
    result = {}
    errors = []
    for fn in FN_NAMES:
        result[fn] = {}
        for h16 in sorted(variants.get(fn, {})):
            full = variants[fn][h16]
            path = os.path.join(ddir, "%s.%s.s" % (fn, h16))
            try:
                text = open(path).read()
                r = analyze_triton_variant(text, fn)
                result[fn][full] = "0x%02x" % r["mask"]
            except EpilogueError as e:
                errors.append("%s (%s): %s" % (path, full, e))
            except Exception as e:
                errors.append("%s (%s): unexpected error: %s" % (path, full, e))
    if errors:
        sys.stderr.write("fma_sides.py: refusing variants with a non-conforming epilogue:\n")
        for e in errors:
            sys.stderr.write("  %s\n" % e)
        return 1
    out = json.dumps(result, indent=1, sort_keys=True)
    if args.out:
        with open(args.out, "w") as f:
            f.write(out)
    else:
        sys.stdout.write(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
