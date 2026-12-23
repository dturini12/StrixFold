#!/usr/bin/env python3
"""ISA + kernel-descriptor checker for zig/kernels/hip/dsv41/aux_index_dec.hip (Order A, the default).

Usage:
  isa_check_dec.py TEXT [HSACO] [--ref-hsaco REF] [--ref-kit DIR] [--controls]

TEXT is `llvm-objdump -d --mcpu=gfx1151` output of the code object (aux_index_dec.hsaco for the new kernels,
or the deployed Triton `_index_score.*.s` as the positive control). HSACO is the matching ELF code object; it
may be omitted for a Triton-only text (the structural / WMMA / epilogue / operand checks still run).

Per kernel symbol in TEXT it checks:
  * the static 16-key subtile body has 16 v_wmma_f32_16x16x16_bf16 in two dependent chains of 8 (C == D after the
    first), paired per k slice with the same A operand and different B operands (A = shared key fragment, B = the two
    Q head halves where their roles can be seen);
  * the epilogue, symbolically from the last WMMA pair: for the deployed Triton texts, exactly 8 accumulator
    elements 0..7, relu self-max then max(0,x), a v_mul_f32 + v_fmac_f32 pair with operand positions matching the
    deployed Triton lo-fma/hi-fma templates, and the DPP butterfly row_xmask 8,4,2,1 in order with
    row_mask:0xf bank_mask:0xf bound_ctrl:1; exact counts 16/16 max, 8 mul, 8 fmac, 8 each xmask per subtile; no
    v_fma_f32/v_fmas_f32 contraction, no plain fp32 add. The lo/hi operand-position templates are extracted from
    the deployed Triton texts in --ref-kit (default: campaign inputs kit-isa; `daf8034e` all lo, `f4c42230` even hi),
    not hard-coded in the checker;
  * for HIP symbols tf_ds_aux_index_dec*, the epilogue is simulated over the CFG for all 256 fma-side masks:
    each element e's side must equal bit e of the mask (from SCC branches on flags bits 8..15, or VCC branches
    on path-sensitive scalar state: s_and_not1/s_and_b32 vcc_lo, exec_lo, sX where sX is a literal set by
    s_mov_b32 on this path or a static flags-bit lane mask from s_cselect_b32 sD, -1, 0 next to s_bitcmp0/1_b32;
    any other SCC/VCC writer or unknown-valued branch refuses; EXEC writes inside the traced region refuse), its
    mul/fmac operand roles must equal the Triton reference template for that side, element e must cover keys
    t mod 16 in {2e, 2e+1}, the two WMMA chains must pair consistently with w_lo/w_hi, and the DPP chain / relu
    counts are exact; static counts are 16 mul + 16 fmac (two uniform mask arms x 8), 16 self-max + 16 zero-max,
    32 DPP;
  * no scratch/spill (no `scratch_`, no `buffer_store ... offen`, metadata spills/private segment zero);
  * VGPR/SGPR counts from NT_AMDGPU_METADATA (stdlib msgpack reader) and the descriptor VGPRS field consistency;
  * ELF `.kd` kernel descriptors (parsed with `struct`): compute_pgm_rsrc1 FLOAT_MODE/IEEE/DX10_CLAMP bits and
    compute_pgm_rsrc2/rsrc3 and kernel_code_properties equal to the reference `_index_score` code object.
For symbols named tf_ds_aux_index_dec* it also requires both symbols present, by-value argument size 112 and no LDS
for the candidate symbol.

Positive control: the deployed Triton `_index_score.daf8034e3e794045.s` (with or without its hsaco), or the
compiled HIP `aux_index_dec.s` positive control. `--controls` runs in-memory mutations of the text (drop a DPP,
swap xmask order, replace mul+fmac by fma, break the chain, swap mul operands, swap fmac operands, add a DPP
`clamp` modifier, overwrite a reduced result with a register v_mov copy before the store), synthetic HIP SCC-form
epilogue controls (valid two-arm accepted; force one side for all elements rejected; swapped operand order in a HIP
arm rejected), and synthetic HIP VCC-form controls (valid accepted; branch on a lane-varying v_cmp VCC refused;
arms swapped relative to the flags bit rejected; s7 never reset in arm 1 so both arms run rejected). The Triton-only
"break the chain" mutation is skipped for HIP texts with an explicit not-applicable line and is never counted as
passed. Python stdlib only (no msgpack module, no numpy needed).
CPU-only; no GPU or HIP runtime is imported.
"""
import argparse
import glob
import os
import re
import struct
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fma_sides as fs  # noqa: E402

LINE_RE = re.compile(r"^\s*([a-z][a-z0-9_.]*)\s+(.*?)\s*//\s*([0-9a-fA-F]+):")
FUNC_RE = re.compile(r"^\s*([0-9a-fA-F]+)\s+<([^>]+)>:\s*$")
WMMA_RE = re.compile(
    r"^v_wmma_f32_16x16x16_bf16\s+(v\[\d+:\d+\]),\s*(v\[\d+:\d+\]),\s*(v\[\d+:\d+\]),\s*(v\[\d+:\d+\])"
)
DPP_RE = re.compile(
    r"^(v\d+),\s*(v\d+),\s*(v\d+)\s+row_xmask:(\d+)\s+row_mask:(0x[0-9a-fA-F]+|\d+)\s+"
    r"bank_mask:(0x[0-9a-fA-F]+|\d+)\s+bound_ctrl:(\d+)"
)
REG_RE = re.compile(r"^(v\d+)")
RANGE_RE = re.compile(r"^v\[(\d+):(\d+)\]$")

DEFAULT_REF = (
    "/home/dturini/projects/strix-pair-deploy/build/imgph-escape/tri-kit/gfx1151/hsaco/"
    "daf8034e3e7940454428012198086ef8a61ca753c4464a8a18e720a5d4152095.hsaco"
)
DEFAULT_KIT_ISA = "/home/dturini/projects/strix-pair-deploy/out/idxwmma-20261215/agents/inputs/kit-isa"
DEC_SYMBOLS = ("tf_ds_aux_index_dec_h32_d128", "tf_ds_aux_index_dec_cand_h32_d128")


def base_mnemonic(m):
    if m.startswith("v_dual_"):
        m = "v_" + m[len("v_dual_"):]
    if m.endswith("_e32") or m.endswith("_e64"):
        m = m[:-4]
    return m


def reg_of(tok):
    tok = tok.strip()
    m = REG_RE.match(tok)
    return m.group(1) if m else None


def range_of(tok):
    m = RANGE_RE.match(tok.strip())
    return (int(m.group(1)), int(m.group(2))) if m else None


def expand_dual(mnem, ops):
    """Split one disassembly instruction into its (mnemonic, operand-string) halves."""
    if "::" in ops:
        left, right = ops.split("::", 1)
        right = right.strip()
        bits = right.split(None, 1)
        rm = bits[0]
        rops = bits[1] if len(bits) > 1 else ""
        return [(base_mnemonic(mnem), left.strip()), (base_mnemonic(rm), rops.strip())]
    return [(base_mnemonic(mnem), ops.strip())]


def is_zero_literal(tok):
    return tok.strip() in ("0", "0x0", "0.0", "0.000000")


def parse_functions(text):
    funcs = []
    cur = None
    for line in text.splitlines():
        m = FUNC_RE.match(line)
        if m:
            cur = {"addr": int(m.group(1), 16), "name": m.group(2), "insns": []}
            funcs.append(cur)
            continue
        if cur is None:
            continue
        lm = LINE_RE.match(line)
        if not lm:
            continue
        cur["insns"].append({"mnem": lm.group(1), "ops": lm.group(2).strip(),
                             "addr": int(lm.group(3), 16), "raw": line})
    return funcs


def check_wmma_structure(insns, fail):
    wmma = []
    for idx, ins in enumerate(insns):
        if ins["mnem"] != "v_wmma_f32_16x16x16_bf16":
            continue
        m = WMMA_RE.match(ins["mnem"] + " " + ins["ops"])
        if not m:
            fail("unparseable WMMA at instruction %d: %s" % (idx, ins["raw"].strip()))
            continue
        d, a, b, c = m.groups()
        dr, ar, br, cr = range_of(d), range_of(a), range_of(b), range_of(c)
        if not all((dr, ar, br, cr)):
            fail("malformed WMMA operand range: %s" % ins["raw"].strip())
            continue
        if dr[1] - dr[0] != 7 or ar[1] - ar[0] != 7 or br[1] - br[0] != 7 or cr[1] - cr[0] != 7:
            fail("WMMA operand not an 8-register range (lane i element): %s" % ins["raw"].strip())
            continue
        wmma.append({"idx": idx, "d": dr, "a": ar, "b": br, "c": cr})
    nw = len(wmma)
    if nw == 0:
        fail("no v_wmma_f32_16x16x16_bf16 instructions found")
        return None
    if nw % 16 != 0:
        fail("WMMA count %d is not a multiple of 16 (two chains x 8 per 16-key subtile)" % nw)
        return None
    # split each accumulator range's WMMAs into dependent runs of 8; C == D after the first
    runs_by_d = {}
    for w in wmma:
        runs_by_d.setdefault(w["d"], []).append(w)
    runs = []
    for d, seq in runs_by_d.items():
        if len(seq) % 8 != 0:
            fail("accumulator v[%d:%d] has %d WMMAs, not a multiple of 8" % (d[0], d[1], len(seq)))
            continue
        for off in range(0, len(seq), 8):
            run = seq[off:off + 8]
            for k, w in enumerate(run):
                if k >= 1 and w["c"] != w["d"]:
                    fail("broken WMMA chain at v[%d:%d] step %d: C v[%d:%d] != D" %
                         (d[0], d[1], k, w["c"][0], w["c"][1]))
                if k >= 1 and w["d"] != d:
                    fail("internal chain split error")
            runs.append(run)
    runs.sort(key=lambda r: min(w["idx"] for w in r))
    if len(runs) != 2 * (nw // 16):
        fail("expected %d WMMA chains of 8, found %d" % (2 * (nw // 16), len(runs)))
        return None
    for i in range(0, len(runs), 2):
        r1, r2 = runs[i], runs[i + 1]
        if r1[0]["d"] == r2[0]["d"]:
            fail("subtile %d chains share destination v[%d:%d]" % (i // 2, r1[0]["d"][0], r1[0]["d"][1]))
        for k in range(8):
            w1, w2 = r1[k], r2[k]
            if w1["a"] != w2["a"]:
                fail("subtile %d k-slice %d chains do not share A (key) operand" % (i // 2, k))
            if w1["b"] == w2["b"]:
                fail("subtile %d k-slice %d chains have the same B (Q) operand" % (i // 2, k))
    return wmma, runs


from collections import defaultdict


def check_epilogue_triton(insns, wmma, fail):
    subtiles = len(wmma) // 16
    try:
        r = fs.analyze_triton_insns(insns)
    except fs.EpilogueError as e:
        fail("Triton epilogue: %s" % e)
        return None
    except Exception as e:
        fail("Triton epilogue: unexpected error: %s" % e)
        return None
    counts = {
        "relu1": 16 * subtiles, "relu2": 16 * subtiles,
        "mul": 8 * subtiles, "fmac": 8 * subtiles,
        "dpp8": 8 * subtiles, "dpp4": 8 * subtiles, "dpp2": 8 * subtiles, "dpp1": 8 * subtiles,
        "final": 8 * subtiles,
    }
    return counts


# ---------------- scalar / CFG analysis for the HIP decode epilogue ----------------
def _sreg_token_regs(tok):
    tok = tok.strip()
    m = re.match(r"^s\[(\d+):(\d+)\]$", tok)
    if m:
        return ["s%d" % k for k in range(int(m.group(1)), int(m.group(2)) + 1)]
    if re.match(r"^s\d+$", tok):
        return [tok]
    return []


def _parse_literal(tok):
    tok = tok.strip()
    if tok.startswith("offset:"):
        tok = tok[len("offset:"):]
    if re.fullmatch(r"-?0x[0-9a-fA-F]+", tok):
        return int(tok, 16)
    if re.fullmatch(r"-?\d+", tok):
        return int(tok)
    return None


_SCALAR_WRITE_PREFIXES = (
    "s_mov", "s_and", "s_or", "s_xor", "s_lshr", "s_lshl", "s_ashr", "s_bfe", "s_load_",
    "s_add", "s_sub", "s_mul", "s_cselect", "s_cvt", "s_subb", "s_addc", "s_sext", "s_not",
    "s_bitset", "s_bclr", "s_brev", "s_ff1", "s_flbit", "s_mbcnt", "s_bfm", "s_abs",
    "s_andn2", "s_orn2", "s_nand", "s_nor", "s_xnor",
)


def _scalar_dest_regs(mnem, ops):
    if not mnem.startswith(_SCALAR_WRITE_PREFIXES):
        return []
    parts = fs.parse_operands(ops)
    if not parts:
        return []
    return _sreg_token_regs(parts[0])


# Scalar instructions that write SCC. Used by the static flags-lane-mask provenance to refuse
# any SCC writer between s_bitcmp0/1_b32 and s_cselect_b32. s_mov / s_load / s_cselect read or
# move values and do not write SCC.
_SCC_WRITE_PREFIXES = (
    "s_cmp", "s_bitcmp", "s_and", "s_or", "s_xor", "s_not", "s_nand", "s_nor", "s_xnor",
    "s_andn2", "s_orn2", "s_add", "s_addc", "s_sub", "s_subb", "s_lshr", "s_lshl", "s_ashr",
    "s_bfe", "s_bfm", "s_mul", "s_mad", "s_abs", "s_sext", "s_bitset", "s_bclr", "s_ff1",
    "s_flbit", "s_mbcnt", "s_brev", "s_cvt", "s_sat", "s_max", "s_min", "s_pack",
)


def _writes_scc(mnem):
    return mnem.startswith(_SCC_WRITE_PREFIXES)


def _is_branch_or_end(mnem):
    return mnem.startswith("s_cbranch") or mnem in ("s_branch", "s_endpgm")


def _writes_exec_token(tok):
    tok = tok.strip()
    if tok in ("exec", "exec_lo", "exec_hi"):
        return True
    return bool(re.match(r"^exec\[\d+:\d+\]$", tok))


def _writes_exec(ins):
    """True iff the instruction writes EXEC (explicit scalar destination or saveexec/cmpx form)."""
    for bm, bops in fs.split_ins(ins["mnem"], ins["ops"]):
        parts = fs.parse_operands(bops)
        if not parts:
            continue
        if bm.startswith("s_") and "saveexec" in bm:
            return True
        if bm.startswith("s_") and _writes_exec_token(parts[0]):
            return True
        if bm.startswith("v_cmpx"):
            return True
    return False


def _vec_scalar_dests(bm, parts):
    """Scalar registers and VCC written by one (split) vector instruction half."""
    sdests = []
    w_vcc = False
    if not bm.startswith("v_") or not parts:
        return sdests, w_vcc
    p0 = parts[0].strip()
    if bm.startswith("v_cmp"):
        if _sreg_token_regs(p0):
            sdests.extend(_sreg_token_regs(p0))
        elif p0 in ("vcc_lo", "vcc_hi", "vcc"):
            w_vcc = True
        elif p0.startswith("v"):
            w_vcc = True  # implicit vcc compare with a vector destination form
    elif bm.startswith(("v_add_co", "v_sub_co", "v_add_co_ci", "v_sub_co_ci")) and len(parts) >= 2:
        p1 = parts[1].strip()
        if _sreg_token_regs(p1):
            sdests.extend(_sreg_token_regs(p1))
        elif p1 in ("vcc_lo", "vcc_hi", "vcc"):
            w_vcc = True
    elif bm.startswith(("v_mad_i64", "v_mad_u64", "v_mul_hi")) and len(parts) >= 2:
        p1 = parts[1].strip()
        if _sreg_token_regs(p1):
            sdests.extend(_sreg_token_regs(p1))
    elif bm == "v_readfirstlane_b32" and _sreg_token_regs(p0):
        sdests.extend(_sreg_token_regs(p0))
    return sdests, w_vcc


def _static_lane_value(insns, idx, reg, mask, ctx):
    """Evaluate a scalar register for the current fma-side mask: dynamic const on this path if
    set, otherwise its static provenance (literal const or single flags-bit lane mask)."""
    sval = ctx["sval"]
    if reg in sval:
        v = sval[reg]
        if v is None:
            raise fs.EpilogueError("mask 0x%02x: scalar register %s has an unknown value on this path "
                                   "(clobbered by an untracked instruction)" % (mask, reg))
        return v & 0xFFFFFFFF
    expr = _resolve_sreg_expr(insns, idx, reg, ctx["flags_regs"], ctx["sreg_cache"])
    if expr[0] == "const":
        return expr[1] & 0xFFFFFFFF
    if expr[0] == "mask":
        bitpos, polarity = expr[1], expr[2]
        if not (8 <= bitpos <= 15):
            raise fs.EpilogueError("mask 0x%02x: scalar %s is flags bit %d, outside the fma-side mask "
                                   "bits 8..15" % (mask, reg, bitpos))
        bit = (mask >> (bitpos - 8)) & 1
        return 0xFFFFFFFF if bit == polarity else 0
    raise fs.EpilogueError("mask 0x%02x: scalar register %s static provenance %r is not a literal or a "
                           "single flags-bit lane mask" % (mask, reg, expr))


def _apply_scalar_state(insns, idx, ins, vcc, mask, ctx):
    """Update path-sensitive scalar register and VCC state for one instruction. Returns the new
    VCC value (32-bit int) or None if unknown. Raises on EXEC writes (asserted absent)."""
    if _writes_exec(ins):
        raise fs.EpilogueError("mask 0x%02x: EXEC is written inside the traced epilogue region: %s" %
                               (mask, ins["raw"].strip()))
    sval = ctx["sval"]
    for bm, bops in fs.split_ins(ins["mnem"], ins["ops"]):
        parts = fs.parse_operands(bops)
        if bm.startswith("s_"):
            vcc_dest = bool(parts) and parts[0].strip() in ("vcc_lo", "vcc_hi", "vcc")
            supported = False
            if bm in ("s_and_not1_b32", "s_and_b32") and len(parts) == 3 and \
               parts[0].strip() == "vcc_lo" and parts[1].strip() == "exec_lo":
                regs = _sreg_token_regs(parts[2])
                if len(regs) == 1:
                    val = _static_lane_value(insns, idx, regs[0], mask, ctx)
                    vcc = ((~val) & 0xFFFFFFFF) if bm == "s_and_not1_b32" else (val & 0xFFFFFFFF)
                    supported = True
            if vcc_dest and not supported:
                vcc = None
            if vcc_dest:
                continue
            dsts = _scalar_dest_regs(bm, bops)
            if not dsts:
                continue
            if bm == "s_mov_b32" and len(parts) >= 2 and len(dsts) == 1 and \
               re.match(r"^s\d+$", parts[0].strip()):
                lit = _parse_literal(parts[1])
                sval[dsts[0]] = (lit & 0xFFFFFFFF) if lit is not None else None
            else:
                for r in dsts:
                    sval[r] = None
        elif bm.startswith("v_"):
            sdests, w_vcc = _vec_scalar_dests(bm, parts)
            for r in sdests:
                sval[r] = None
            if w_vcc:
                vcc = None
    return vcc


def find_flags_sregs(insns):
    found = set()
    for ins in insns:
        mn = ins["mnem"]
        if not mn.startswith("s_load_"):
            continue
        parts = fs.parse_operands(ins["ops"])
        if len(parts) < 3:
            continue
        dest_regs = _sreg_token_regs(parts[0])
        base_regs = _sreg_token_regs(parts[1])
        if base_regs != ["s0", "s1"]:
            continue
        off_tok = parts[2]
        off = 0 if off_tok.strip() == "null" else _parse_literal(off_tok)
        if off is None:
            continue
        for k, reg in enumerate(dest_regs):
            if off + 4 * k == 92:  # tf_ds_aux_index_dec_args.flags
                found.add(reg)
    if not found:
        raise fs.EpilogueError("cannot locate any flags SGPR from kernarg offset 92 loads")
    return found


def _resolve_sreg_expr(insns, before_idx, reg, flags_regs, cache, depth=0):
    if depth > 32:
        raise fs.EpilogueError("scalar provenance recursion too deep for %s" % reg)
    key = (reg, before_idx)
    if key in cache:
        return cache[key]
    def_idx = None
    for j in range(before_idx - 1, -1, -1):
        if reg in _scalar_dest_regs(insns[j]["mnem"], insns[j]["ops"]):
            def_idx = j
            break
    if def_idx is None:
        if reg in flags_regs:
            res = ("flags", 0, 0xFFFFFFFF)
            cache[key] = res
            return res
        raise fs.EpilogueError("scalar register %s has no definition before instruction %d" % (reg, before_idx))
    ins = insns[def_idx]
    mn = ins["mnem"]
    parts = fs.parse_operands(ins["ops"])
    res = None
    if mn.startswith("s_load_"):
        dest_regs = _sreg_token_regs(parts[0])
        base_regs = _sreg_token_regs(parts[1]) if len(parts) > 1 else []
        off_tok = parts[2] if len(parts) > 2 else "0"
        off = 0 if off_tok.strip() == "null" else _parse_literal(off_tok)
        if base_regs == ["s0", "s1"] and off is not None and reg in dest_regs and \
           off + 4 * dest_regs.index(reg) == 92:
            res = ("flags", 0, 0xFFFFFFFF)
        else:
            raise fs.EpilogueError("scalar %s is loaded from kernarg but is not the flags word" % reg)
    elif mn in ("s_mov_b32", "s_mov_b64"):
        src = parts[1]
        lit = _parse_literal(src)
        if lit is not None:
            res = ("const", lit & 0xFFFFFFFF)
        else:
            res = _resolve_sreg_expr(insns, def_idx, src, flags_reg, cache, depth + 1)
    elif mn in ("s_lshr_b32", "s_ashr_i32"):
        expr = _resolve_sreg_expr(insns, def_idx, parts[1], flags_regs, cache, depth + 1)
        k = _parse_literal(parts[2])
        if expr[0] != "flags" or k is None or k < 0:
            raise fs.EpilogueError("cannot resolve %s as a flags shift: %s" % (mn, ins["raw"].strip()))
        allowed = (expr[2] >> k) if k < 32 else 0
        res = ("flags", expr[1] + k, allowed)
    elif mn == "s_lshl_b32":
        expr = _resolve_sreg_expr(insns, def_idx, parts[1], flags_regs, cache, depth + 1)
        k = _parse_literal(parts[2])
        if expr[0] != "flags" or k is None or k < 0:
            raise fs.EpilogueError("cannot resolve s_lshl_b32 as a flags shift: %s" % ins["raw"].strip())
        allowed = ((expr[2] << k) & 0xFFFFFFFF) if k < 32 else 0
        res = ("flags", expr[1] - k, allowed)
    elif mn == "s_and_b32":
        expr = _resolve_sreg_expr(insns, def_idx, parts[1], flags_regs, cache, depth + 1)
        imm = _parse_literal(parts[2])
        if imm is None and _sreg_token_regs(parts[2]):
            e2 = _resolve_sreg_expr(insns, def_idx, parts[2], flags_regs, cache, depth + 1)
            if e2[0] == "const":
                imm = e2[1]
        if imm is None:
            raise fs.EpilogueError("s_and_b32 mask operand is not a constant: %s" % ins["raw"].strip())
        if expr[0] == "flags":
            res = ("flags", expr[1], expr[2] & imm)
        elif expr[0] == "const":
            res = ("const", expr[1] & imm)
        else:
            raise fs.EpilogueError("cannot resolve s_and_b32 source: %s" % ins["raw"].strip())
    elif mn == "s_or_b32":
        expr = _resolve_sreg_expr(insns, def_idx, parts[1], flags_regs, cache, depth + 1)
        imm = _parse_literal(parts[2])
        if imm == 0:
            res = expr
        else:
            raise fs.EpilogueError("unsupported s_or_b32 with non-zero mask in flags provenance: %s" %
                                   ins["raw"].strip())
    elif mn == "s_xor_b32":
        expr = _resolve_sreg_expr(insns, def_idx, parts[1], flags_regs, cache, depth + 1)
        imm = _parse_literal(parts[2])
        if imm == 0:
            res = expr
        else:
            raise fs.EpilogueError("unsupported s_xor_b32 in flags provenance: %s" % ins["raw"].strip())
    elif mn == "s_bfe_u32":
        expr = _resolve_sreg_expr(insns, def_idx, parts[1], flags_regs, cache, depth + 1)
        ctl = _parse_literal(parts[2])
        if ctl is None and _sreg_token_regs(parts[2]):
            e2 = _resolve_sreg_expr(insns, def_idx, parts[2], flags_regs, cache, depth + 1)
            if e2[0] == "const":
                ctl = e2[1]
        if expr[0] != "flags" or ctl is None:
            raise fs.EpilogueError("cannot resolve s_bfe_u32 flags extract: %s" % ins["raw"].strip())
        off = ctl & 0x1F
        width = ((ctl >> 16) & 0x7F) + 1
        allowed = (expr[2] >> off) & ((1 << width) - 1)
        res = ("flags", expr[1] + off, allowed)
    elif mn == "s_cselect_b32":
        # flags bit lane mask: s_cselect_b32 sD, -1, 0 (or 0, -1) right after s_bitcmp{0,1}_b32
        # on a register resolved to the flags word. Any other SCC writer in between refuses.
        if len(parts) != 3:
            raise fs.EpilogueError("unparseable s_cselect_b32: %s" % ins["raw"].strip())
        a, b = _parse_literal(parts[1]), _parse_literal(parts[2])
        if a is None or b is None:
            raise fs.EpilogueError("unsupported s_cselect_b32 with non-constant operands in flags "
                                   "provenance: %s" % ins["raw"].strip())
        au, bu = a & 0xFFFFFFFF, b & 0xFFFFFFFF
        if {au, bu} != {0, 0xFFFFFFFF}:
            raise fs.EpilogueError("s_cselect_b32 must choose between 0 and -1 for a flags lane mask: %s" %
                                   ins["raw"].strip())
        on_scc1 = (au == 0xFFFFFFFF)
        scc_idx = None
        for j in range(def_idx - 1, -1, -1):
            jmn = insns[j]["mnem"]
            if _is_branch_or_end(jmn):
                raise fs.EpilogueError("branch between s_cselect_b32 and its SCC writer prevents linear "
                                       "flags provenance: %s" % ins["raw"].strip())
            if _writes_scc(jmn):
                scc_idx = j
                break
        if scc_idx is None:
            raise fs.EpilogueError("s_cselect_b32 has no preceding SCC writer in flags provenance: %s" %
                                   ins["raw"].strip())
        cins = insns[scc_idx]
        cmn = cins["mnem"]
        if cmn not in ("s_bitcmp0_b32", "s_bitcmp1_b32"):
            raise fs.EpilogueError("s_cselect_b32 nearest preceding SCC writer is %s, not "
                                   "s_bitcmp0/1_b32: %s" % (cmn, cins["raw"].strip()))
        cparts = fs.parse_operands(cins["ops"])
        if len(cparts) < 2 or len(_sreg_token_regs(cparts[0])) != 1:
            raise fs.EpilogueError("unparseable %s: %s" % (cmn, cins["raw"].strip()))
        imm = _parse_literal(cparts[1])
        if imm is None or imm < 0 or imm >= 32:
            raise fs.EpilogueError("unparseable bit index in %s: %s" % (cmn, cins["raw"].strip()))
        bexpr = _resolve_sreg_expr(insns, scc_idx, cparts[0], flags_regs, cache, depth + 1)
        if bexpr[0] != "flags" or not (bexpr[2] & (1 << imm)):
            raise fs.EpilogueError("s_bitcmp bit %d of %s is not reachable from flags: %s" %
                                   (imm, cparts[0], cins["raw"].strip()))
        bitpos = bexpr[1] + imm
        bit_is_1_when_scc1 = (cmn == "s_bitcmp1_b32")
        if on_scc1:
            polarity = 1 if bit_is_1_when_scc1 else 0
        else:
            polarity = 0 if bit_is_1_when_scc1 else 1
        res = ("mask", bitpos, polarity)
    else:
        raise fs.EpilogueError("unsupported scalar instruction in flags provenance: %s" % ins["raw"].strip())
    cache[key] = res
    return res


def _resolve_branch_condition(insns, br_idx, flags_regs, sreg_cache):
    cond_idx = None
    for j in range(br_idx - 1, max(-1, br_idx - 300), -1):
        mn = insns[j]["mnem"]
        if mn.startswith("s_cbranch") or mn == "s_branch":
            break
        if mn.startswith("s_cmp") or mn.startswith("s_bitcmp"):
            cond_idx = j
            break
    if cond_idx is None:
        raise fs.EpilogueError("cannot find the SCC-setting instruction for branch: %s" %
                               insns[br_idx]["raw"].strip())
    ins = insns[cond_idx]
    mn = ins["mnem"]
    parts = fs.parse_operands(ins["ops"])
    if mn in ("s_bitcmp0_b32", "s_bitcmp1_b32"):
        if len(parts) < 2 or not _sreg_token_regs(parts[0]):
            raise fs.EpilogueError("unparseable %s: %s" % (mn, ins["raw"].strip()))
        imm = _parse_literal(parts[1])
        if imm is None or imm < 0 or imm >= 32:
            raise fs.EpilogueError("unparseable bit index in %s: %s" % (mn, ins["raw"].strip()))
        expr = _resolve_sreg_expr(insns, cond_idx, parts[0], flags_regs, sreg_cache)
        if expr[0] != "flags" or not (expr[2] & (1 << imm)):
            raise fs.EpilogueError("branch condition bit %d of %s is not reachable from flags: %s" %
                                   (imm, parts[0], ins["raw"].strip()))
        bitpos = expr[1] + imm
        if mn == "s_bitcmp1_b32":
            scc_b0, scc_b1 = False, True
        else:
            scc_b0, scc_b1 = True, False
    elif mn in ("s_cmp_eq_u32", "s_cmp_lg_u32", "s_cmp_ne_u32"):
        if len(parts) != 2:
            raise fs.EpilogueError("unparseable %s: %s" % (mn, ins["raw"].strip()))
        la, lb = _parse_literal(parts[0]), _parse_literal(parts[1])
        if la is not None and lb is None:
            lit, regtok = la, parts[1]
        elif lb is not None and la is None:
            lit, regtok = lb, parts[0]
        else:
            raise fs.EpilogueError("comparison does not compare one scalar register with one constant: %s" %
                                   ins["raw"].strip())
        expr = _resolve_sreg_expr(insns, cond_idx, regtok, flags_regs, sreg_cache)
        if expr[0] != "flags":
            raise fs.EpilogueError("comparison operand is not derived from flags: %s" % ins["raw"].strip())
        allowed = expr[2] & 0xFFFFFFFF
        if allowed == 0 or (allowed & (allowed - 1)) != 0:
            raise fs.EpilogueError("comparison tests %d flags bits, not a single fma-side mask bit: %s" %
                                   (bin(allowed).count("1"), ins["raw"].strip()))
        j = (allowed & -allowed).bit_length() - 1
        bitpos = expr[1] + j
        reg_b0, reg_b1 = 0, (1 << j)
        if mn == "s_cmp_eq_u32":
            scc_b0 = (reg_b0 == lit)
            scc_b1 = (reg_b1 == lit)
        else:
            scc_b0 = (reg_b0 != lit)
            scc_b1 = (reg_b1 != lit)
    else:
        raise fs.EpilogueError("unsupported SCC condition instruction in the epilogue: %s" %
                               ins["raw"].strip())
    if not (0 <= bitpos < 32):
        raise fs.EpilogueError("resolved flags bit %d outside 0..31 in %s" % (bitpos, ins["raw"].strip()))
    br_mn = insns[br_idx]["mnem"]
    if br_mn == "s_cbranch_scc0":
        taken_b0, taken_b1 = (not scc_b0), (not scc_b1)
    elif br_mn == "s_cbranch_scc1":
        taken_b0, taken_b1 = scc_b0, scc_b1
    else:
        raise fs.EpilogueError("epilogue conditional branch is not an SCC branch: %s" %
                               insns[br_idx]["raw"].strip())
    if taken_b0 == taken_b1:
        raise fs.EpilogueError("epilogue branch condition does not depend on one flags bit: %s" %
                               insns[br_idx]["raw"].strip())
    if not (8 <= bitpos <= 15):
        raise fs.EpilogueError("epilogue branch tests flags bit %d, outside the fma-side mask bits 8..15 (cond %s)" %
                               (bitpos, ins["raw"].strip()))
    return bitpos, (1 if taken_b1 else 0)


def _branch_target_index(ins, addr_to_idx, func_addr, func_name):
    m = re.search(r"<([^<>]+)>", ins["raw"])
    if not m:
        raise fs.EpilogueError("branch lacks <func+0x...> target in disassembly: %s" % ins["raw"].strip())
    tok = m.group(1).strip()
    if "+" in tok:
        sym, off_s = tok.rsplit("+", 1)
        try:
            off = int(off_s, 16)
        except ValueError:
            raise fs.EpilogueError("unparseable branch offset in %s" % ins["raw"].strip())
    else:
        sym, off = tok, 0
    if sym != func_name:
        raise fs.EpilogueError("branch targets another symbol %s: %s" % (sym, ins["raw"].strip()))
    target_addr = func_addr + off
    if target_addr not in addr_to_idx:
        raise fs.EpilogueError("branch target 0x%x is not an instruction address in %s" %
                               (target_addr, func_name))
    return addr_to_idx[target_addr]


def _simulate_hip_mask(insns, mask, ctx):
    state = {r: fs.Node("w", role=role) for role, r in ctx["wroles"].items()}
    inv_wroles = {r: role for role, r in ctx["wroles"].items()}
    finals = []
    dpp_counts = defaultdict(int)
    relu_counts = defaultdict(int)
    vector_counts = defaultdict(int)
    start = min(ctx["pair"])
    # Scan backwards from the epilogue start to the nearest branch/EXEC boundary so scalar writes
    # (s_and_not1_b32 vcc / s_mov_b32 sX) placed before the last WMMAs are on the traced path.
    pre_start = start
    lookback = 0
    boundary_hit = False
    while pre_start > 0 and lookback < 512:
        j = pre_start - 1
        insj = insns[j]
        if _is_branch_or_end(insj["mnem"]) or _writes_exec(insj):
            boundary_hit = True
            break
        pre_start = j
        lookback += 1
    if not boundary_hit and pre_start > 0:
        raise fs.EpilogueError("mask 0x%02x: pre-epilogue scalar scan exceeded 512 instructions without a "
                               "branch/EXEC boundary" % mask)
    sval = {}
    ctx["sval"] = sval
    vcc = None
    for j in range(pre_start, start):
        if _writes_exec(insns[j]):
            raise fs.EpilogueError("mask 0x%02x: EXEC is written inside the traced epilogue region: %s" %
                                   (mask, insns[j]["raw"].strip()))
        vcc = _apply_scalar_state(insns, j, insns[j], vcc, mask, ctx)
    idx = start
    steps = 0
    while 0 <= idx < len(insns):
        steps += 1
        if steps > 20000:
            raise fs.EpilogueError("mask 0x%02x: epilogue trace exceeded 20000 steps (loop not unrolled?)" % mask)
        ins = insns[idx]
        mn, ops = ins["mnem"], ins["ops"]
        if idx > max(ctx["pair"]) and (mn.startswith(("ds_store", "global_store", "buffer_store",
                                                       "s_store", "s_endpgm", "buffer_store"))):
            break
        vcc = _apply_scalar_state(insns, idx, ins, vcc, mask, ctx)
        if mn == "s_branch":
            idx = _branch_target_index(ins, ctx["addr_to_idx"], ctx["func_addr"], ctx["func_name"])
            continue
        if mn.startswith("s_cbranch"):
            if mn in ("s_cbranch_vccnz", "s_cbranch_vccz"):
                if vcc is None:
                    raise fs.EpilogueError("mask 0x%02x: %s tests an unknown VCC value: %s" %
                                           (mask, mn, ins["raw"].strip()))
                taken = (vcc != 0) if mn == "s_cbranch_vccnz" else (vcc == 0)
                if taken:
                    idx = _branch_target_index(ins, ctx["addr_to_idx"], ctx["func_addr"], ctx["func_name"])
                else:
                    idx += 1
                continue
            if mn not in ("s_cbranch_scc0", "s_cbranch_scc1"):
                raise fs.EpilogueError("epilogue has an unsupported conditional branch: %s" % ins["raw"].strip())
            if idx not in ctx["branch_cache"]:
                ctx["branch_cache"][idx] = _resolve_branch_condition(insns, idx, ctx["flags_regs"],
                                                                     ctx["sreg_cache"])
            bitpos, taken_when = ctx["branch_cache"][idx]
            bit = (mask >> (bitpos - 8)) & 1
            if bit == taken_when:
                idx = _branch_target_index(ins, ctx["addr_to_idx"], ctx["func_addr"], ctx["func_name"])
            else:
                idx += 1
            continue
        if mn.startswith("s_"):
            idx += 1
            continue
        old = dict(state)
        writes = []
        if mn == "v_wmma_f32_16x16x16_bf16":
            if idx in ctx["pair_set"]:
                m = re.match(r"v_wmma_f32_16x16x16_bf16\s+(v\[\d+:\d+\])", mn + " " + ops)
                if not m:
                    raise fs.EpilogueError("unparseable WMMA: %s" % ins["raw"].strip())
                for r in fs.regs_of(m.group(1)):
                    ch, e = ctx["chain_of_range"][r]
                    writes.append((r, fs.Node("acc", chain=ch, elem=e)))
            for r, v in writes:
                if v is None:
                    state.pop(r, None)
                else:
                    state[r] = v
            idx += 1
            continue
        for bm, bops in fs.split_ins(mn, ops):
            if bm == "v_add_f32_dpp":
                d = fs.parse_dpp(bops)
                st0, st1 = old.get(d["s0"]), old.get(d["s1"])
                if st0 is None or st0 is not st1:
                    writes.append((d["dst"], None))
                    continue
                nd = fs.Node("dpp", xmask=d["xmask"], src=st0)
                dpp_counts[d["xmask"]] += 1
                writes.append((d["dst"], nd))
                if d["xmask"] == 1:
                    finals.append((d["dst"], nd, idx))
                continue
            if bm == "v_max_f32":
                parts = fs.strict_epilogue_op(bm, bops)
                dst, r0, r1 = parts[0], parts[1], parts[2]
                st0, st1 = old.get(r0), old.get(r1)
                if r0 == r1 and st0 is not None and st0.kind == "acc":
                    relu_counts["self"] += 1
                    writes.append((dst, fs.Node("relu1", chain=st0.chain, elem=st0.elem, src=st0)))
                elif r0 in fs.ZERO_LITS and st1 is not None and st1.kind == "relu1":
                    relu_counts["zero"] += 1
                    writes.append((dst, fs.Node("relu2", chain=st1.chain, elem=st1.elem, src=st1)))
                else:
                    writes.append((dst, None))
                continue
            if bm == "v_mul_f32":
                parts = fs.strict_epilogue_op(bm, bops)
                vector_counts["mul"] += 1
                dst = parts[0]
                writes.append((dst, fs.Node("mul", s0=old.get(parts[1]), s1=old.get(parts[2]),
                                            r0=parts[1], r1=parts[2], dst=dst)))
                continue
            if bm == "v_fmac_f32":
                parts = fs.strict_epilogue_op(bm, bops)
                vector_counts["fmac"] += 1
                dst = parts[0]
                writes.append((dst, fs.Node("fma", s0=old.get(parts[1]), s1=old.get(parts[2]),
                                            add=old.get(dst), r0=parts[1], r1=parts[2], dst=dst)))
                continue
            if bm == "v_lshlrev_b32":
                parts = fs.strict_epilogue_op(bm, bops)
                dst = parts[0]
                if parts[1] == "16" and dst in inv_wroles:
                    writes.append((dst, fs.Node("w", role=inv_wroles[dst])))
                else:
                    writes.append((dst, None))
                continue
            if bm == "v_mov_b32":
                parts = fs.strict_epilogue_op(bm, bops)
                writes.append((parts[0], old.get(parts[1])))
                continue
            parts = fs.parse_operands(bops)
            if not parts:
                continue
            dst = parts[0]
            for r in fs.regs_of(dst):
                writes.append((r, None))
        for r, v in writes:
            if v is None:
                state.pop(r, None)
            else:
                state[r] = v
        if len(finals) > 8:
            raise fs.EpilogueError("mask 0x%02x: more than 8 final DPP (xmask:1) results" % mask)
        idx += 1
        if len(finals) == 8:
            break
    if len(finals) != 8:
        raise fs.EpilogueError("mask 0x%02x: found %d final DPP (xmask:1) results, expected 8" %
                               (mask, len(finals)))
    if dpp_counts != {1: 8, 2: 8, 4: 8, 8: 8}:
        raise fs.EpilogueError("mask 0x%02x: DPP xmask counts %r != 8 each of 8,4,2,1" %
                               (mask, dict(dpp_counts)))
    if relu_counts != {"self": 16, "zero": 16}:
        raise fs.EpilogueError("mask 0x%02x: relu counts %r != 16 self-max + 16 zero-max" %
                               (mask, dict(relu_counts)))
    if vector_counts.get("mul") != 8 or vector_counts.get("fmac") != 8:
        raise fs.EpilogueError("mask 0x%02x: per-path mul=%d fmac=%d, expected 8 each" %
                               (mask, vector_counts.get("mul", 0), vector_counts.get("fmac", 0)))
    for dst, nd, _ in finals:
        if state.get(dst) is not nd:
            raise fs.EpilogueError("mask 0x%02x: final DPP result %s was overwritten before the epilogue "
                                   "completed (state now %r)" % (mask, dst, state.get(dst)))
    _check_hip_post_final_liveness(insns, finals, mask, ctx)
    elements = {}
    for dst, nd, _ in finals:
        order = []
        x = nd
        while x.kind == "dpp":
            order.append(x.xmask)
            x = x.src
        if order != [1, 2, 4, 8]:
            raise fs.EpilogueError("mask 0x%02x %s: DPP chain order %r != [1,2,4,8]" % (mask, dst, order))
        if x.kind != "fma":
            raise fs.EpilogueError("mask 0x%02x %s: pre-DPP result %r is not v_fmac_f32" % (mask, dst, x))
        add = x.add
        if add is None or add.kind != "mul":
            raise fs.EpilogueError("mask 0x%02x %s: v_fmac_f32 addend %r is not the v_mul_f32 result" %
                                   (mask, dst, add))
        if add.dst != x.dst:
            raise fs.EpilogueError("mask 0x%02x %s: v_fmac_f32 dst %s != v_mul_f32 dst %s (extra copy)" %
                                   (mask, dst, x.dst, add.dst))
        elems = set()
        for node in (x, add):
            for y in (node.s0, node.s1):
                if y is not None and y.kind == "relu2":
                    elems.add(y.elem)
        if len(elems) != 1:
            raise fs.EpilogueError("mask 0x%02x %s: mul/fmac pair does not use one accumulator element: %r" %
                                   (mask, dst, elems))
        elem = elems.pop()

        def pair_roles(node):
            s0, s1 = node.s0, node.s1
            if s0 is not None and s1 is not None and {s0.kind, s1.kind} == {"relu2", "w"}:
                relu = s0 if s0.kind == "relu2" else s1
                wt = s0 if s0.kind == "w" else s1
                return relu, wt
            raise fs.EpilogueError("mask 0x%02x %s: unexpected %s operands %r %r" %
                                   (mask, dst, node.kind, s0, s1))

        mr, mw = pair_roles(add)
        fr, fw = pair_roles(x)
        if mr.elem != elem or fr.elem != elem:
            raise fs.EpilogueError("mask 0x%02x %s: element %d epilogue mixes accumulator elements" %
                                   (mask, dst, elem))
        if mr.chain == fr.chain:
            raise fs.EpilogueError("mask 0x%02x %s: element %d uses chain %s in both mul and fmac" %
                                   (mask, dst, elem, mr.chain))
        chain_roles = {}
        for relu, wt in ((mr, mw), (fr, fw)):
            if relu.chain in chain_roles and chain_roles[relu.chain] != wt.role:
                raise fs.EpilogueError("mask 0x%02x %s: chain %s paired with both %s and %s" %
                                       (mask, dst, relu.chain, chain_roles[relu.chain], wt.role))
            chain_roles[relu.chain] = wt.role
        if len(chain_roles) != 2 or set(chain_roles.values()) != {"lo", "hi"}:
            raise fs.EpilogueError("mask 0x%02x %s: element %d does not pair the two chains one-to-one "
                                   "with w_lo/w_hi: %r" % (mask, dst, elem, chain_roles))

        def operand_roles(op):
            if op is None:
                return None
            if op.kind == "relu2":
                return "R_" + chain_roles[op.chain]
            if op.kind == "w":
                return "W_" + op.role
            return "?"

        mul_roles = (operand_roles(add.s0), operand_roles(add.s1))
        fma_roles = (operand_roles(x.s0), operand_roles(x.s1))
        if fma_roles[0] == "R_lo":
            side = "lo"
        elif fma_roles[0] == "R_hi":
            side = "hi"
        else:
            raise fs.EpilogueError("mask 0x%02x %s: element %d v_fmac_f32 src0 role %r is not a relu" %
                                   (mask, dst, elem, fma_roles[0]))
        expected = "hi" if ((mask >> elem) & 1) else "lo"
        if side != expected:
            raise fs.EpilogueError("mask 0x%02x %s: element %d uses %s-fma but masks bit 8+%d=%d requires %s" %
                                   (mask, dst, elem, side, elem, (mask >> elem) & 1, expected))
        tpl = ctx["templates"][side]
        if mul_roles != tpl["mul_roles"] or fma_roles != tpl["fma_roles"]:
            raise fs.EpilogueError("mask 0x%02x %s: element %d %s-fma mul=%r fma=%r != Triton template "
                                   "mul=%r fma=%r" % (mask, dst, elem, side, mul_roles, fma_roles,
                                                     tuple(tpl["mul_roles"]), tuple(tpl["fma_roles"])))
        if elem in elements:
            raise fs.EpilogueError("mask 0x%02x %s: duplicate accumulator element %d" % (mask, dst, elem))
        elements[elem] = {"side": side, "mul_roles": mul_roles, "fma_roles": fma_roles,
                          "chain_roles": chain_roles, "store": dst}
    if set(elements) != set(range(8)):
        raise fs.EpilogueError("mask 0x%02x: epilogue elements %r != 0..7" % (mask, sorted(elements)))
    return elements


def _check_hip_post_final_liveness(insns, finals, mask, ctx):
    """After the 8th final reduction, verify each final register is still live and that no later
    instruction overwrites a final reduction value before its first read (the first read is the
    score-key masking v_cndmask consumer in the compiled kernel). Runs once per symbol; the
    synthetic epilogues end at the last final and are accepted."""
    if ctx.get("liveness_checked"):
        return
    last_idx = max(idx for _, _, idx in finals)
    final_regs = [dst for dst, _, _ in finals]
    if len(set(final_regs)) != 8:
        raise fs.EpilogueError("mask 0x%02x: duplicate final DPP destination registers: %r" %
                               (mask, final_regs))
    observed = set()
    saw_vector = False
    for j in range(last_idx + 1, len(insns)):
        ins = insns[j]
        writes = set()
        readers = {}
        for bm, bops in fs.split_ins(ins["mnem"], ins["ops"]):
            if not bm.startswith(("v_", "ds_load", "global_load", "buffer_load")):
                continue
            saw_vector = True
            d, r = fs.vector_rw(bm, bops)
            writes.update(d)
            for rr in r:
                readers.setdefault(rr, []).append(bm)
        reads = set(readers)
        for r in readers:
            if r in final_regs and r not in observed:
                bad_readers = [b for b in readers[r] if not b.startswith("v_cndmask_b32")]
                if bad_readers:
                    raise fs.EpilogueError("mask 0x%02x: final DPP result %s first consumed by "
                                           "unmodelled %s %s" % (mask, r, bad_readers[0], ins["raw"].strip()))
                observed.add(r)
        for r in writes:
            if r in final_regs and r not in observed and r not in reads:
                raise fs.EpilogueError("mask 0x%02x: final DPP result %s overwritten before its first "
                                       "use: %s" % (mask, r, ins["raw"].strip()))
        if all(r in observed for r in final_regs):
            break
    if saw_vector and not all(r in observed for r in final_regs):
        missing = [r for r in final_regs if r not in observed]
        raise fs.EpilogueError("mask 0x%02x: final DPP result register(s) %r were never consumed by "
                               "the score-key path" % (mask, missing))
    ctx["liveness_checked"] = True


def check_hip_epilogue(insns, func_name, func_addr, templates, fail):
    try:
        wmm = [i for i, ins in enumerate(insns) if ins["mnem"] == "v_wmma_f32_16x16x16_bf16"]
        if len(wmm) < 2:
            raise fs.EpilogueError("need at least two WMMA instructions to identify the accumulator pair")
        pair = wmm[-2:]
        dests = []
        for idx in pair:
            m = re.match(r"v_wmma_f32_16x16x16_bf16\s+(v\[\d+:\d+\])",
                         insns[idx]["mnem"] + " " + insns[idx]["ops"])
            if not m:
                raise fs.EpilogueError("unparseable WMMA: %s" % insns[idx]["raw"].strip())
            dests.append(fs.regs_of(m.group(1)))
        dests.sort(key=lambda rr: int(rr[0][1:]))
        if len(dests) != 2 or any(len(rr) != 8 for rr in dests):
            raise fs.EpilogueError("last WMMA pair does not have two 8-register accumulator ranges")
        chain_of_range = {}
        for ci, rr in enumerate(dests):
            for e, r in enumerate(rr):
                chain_of_range[r] = ("C%d" % ci, e)
        flags_regs = find_flags_sregs(insns)
        wroles = fs.find_weight_roles(insns, wmm[-1], len(insns) - 1)
        addr_to_idx = {ins["addr"]: i for i, ins in enumerate(insns)}
        ctx = {"pair": pair, "pair_set": set(pair), "chain_of_range": chain_of_range,
               "wroles": wroles, "flags_regs": flags_regs, "addr_to_idx": addr_to_idx,
               "func_addr": func_addr, "func_name": func_name, "templates": templates,
               "branch_cache": {}, "sreg_cache": {}}
        chain_map = None
        per_elem_map = {}
        for mask in range(256):
            elems = _simulate_hip_mask(insns, mask, ctx)
            for e in range(8):
                m = tuple(sorted(elems[e]["chain_roles"].items()))
                if e in per_elem_map and per_elem_map[e] != m:
                    raise fs.EpilogueError("element %d chain/weight pairing differs between masks" % e)
                per_elem_map[e] = m
                if chain_map is None:
                    chain_map = m
                elif chain_map != m:
                    raise fs.EpilogueError("chain/weight pairing differs across elements or masks: %r vs %r" %
                                           (chain_map, m))
        return {"relu1": 16, "relu2": 16, "mul": 8, "fmac": 8, "dpp8": 8, "dpp4": 8,
                "dpp2": 8, "dpp1": 8, "final": 8}
    except fs.EpilogueError as e:
        fail("HIP epilogue: %s" % e)
        return None
    except Exception as e:
        fail("HIP epilogue: unexpected error: %s" % e)
        return None


def check_mnemonics(insns, subtiles, fail, is_hip):
    totals = {}
    bad = []
    for ins in insns:
        parts = expand_dual(ins["mnem"], ins["ops"])
        raw = ins["raw"]
        if "scratch_" in raw:
            bad.append("scratch/spill reference: %s" % raw.strip())
        if re.search(r"\bbuffer_store\w*\b.*\boffen\b", raw):
            bad.append("buffer_store offen spill: %s" % raw.strip())
        for mnem, ops in parts:
            totals[mnem] = totals.get(mnem, 0) + 1
            if mnem.startswith("v_fma_f32") or mnem.startswith("v_fmas_f32") or mnem.startswith("v_fma_mix") \
               or mnem.startswith("v_fmad") or mnem.startswith("v_mad_f32"):
                bad.append("fma contraction %s: %s" % (mnem, raw.strip()))
            if mnem in ("v_add_f32", "v_add_f32_e32"):
                bad.append("plain fp32 add in Order A epilogue: %s" % raw.strip())
    for b in bad[:8]:
        fail(b)
    if len(bad) > 8:
        fail("... %d more scratch/fma/plain-add violations" % (len(bad) - 8))
    # total DPP and max/fmac counts must agree with the per-subtile structure (mul also exists in the decode path)
    if totals.get("v_add_f32_dpp", 0) != 32 * subtiles:
        fail("total v_add_f32_dpp %d, expected %d" % (totals.get("v_add_f32_dpp", 0), 32 * subtiles))
    exp_fmac = (16 if is_hip else 8) * subtiles
    if totals.get("v_fmac_f32", 0) != exp_fmac:
        fail("total v_fmac_f32 %d, expected %d" % (totals.get("v_fmac_f32", 0), exp_fmac))
    if totals.get("v_max_f32", 0) != 32 * subtiles:
        fail("total v_max_f32 %d, expected %d" % (totals.get("v_max_f32", 0), 32 * subtiles))
    return totals


# ---------------- synthetic HIP epilogue text for CPU self-controls ----------------
def make_synthetic_hip_epilogue(no_branch=False, swap_mul=False):
    func_name = "tf_ds_aux_index_dec_h32_d128"
    func_addr = 0x1000
    prog = []  # dicts: mnem, ops, label_before, target_label

    def add(mnem, ops, label_before=None, target_label=None):
        prog.append({"mnem": mnem, "ops": ops, "label_before": label_before,
                     "target_label": target_label})

    add("s_load_b128", "s[28:31], s[0:1], 0x50")
    add("global_load_u16", "v130, v[10:11], off offset:32")
    add("global_load_u16", "v132, v[10:11], off")
    add("v_lshlrev_b32_e32", "v165, 16, v130")
    add("v_lshlrev_b32_e32", "v164, 16, v132")
    add("v_wmma_f32_16x16x16_bf16", "v[227:234], v[141:148], v[57:64], v[227:234]")
    add("v_wmma_f32_16x16x16_bf16", "v[203:210], v[141:148], v[121:128], v[203:210]")
    for e in range(8):
        add("v_max_f32_e32", "v%d, v%d, v%d" % (227 + e, 227 + e, 227 + e))
        add("v_max_f32_e32", "v%d, 0, v%d" % (227 + e, 227 + e))
        add("v_max_f32_e32", "v%d, v%d, v%d" % (203 + e, 203 + e, 203 + e))
        add("v_max_f32_e32", "v%d, 0, v%d" % (203 + e, 203 + e))
        if no_branch:
            add("v_mul_f32_e32", "v%d, v%d, v165" % (100 + e, 227 + e))
            add("v_fmac_f32_e32", "v%d, v%d, v164" % (100 + e, 203 + e))
        else:
            add("s_bitcmp1_b32", "s31, %d" % (8 + e))
            add("s_cbranch_scc0", "0", target_label="Llo%d" % e)
            # hi-fma: mul(relu_lo, w_lo), fmac(relu_hi, w_hi)
            add("v_mul_f32_e32", "v%d, v%d, v164" % (100 + e, 203 + e))
            add("v_fmac_f32_e32", "v%d, v%d, v165" % (100 + e, 227 + e))
            add("s_branch", "0", target_label="Lend%d" % e)
            add("v_mul_f32_e32", "v%d, v%d, v165" % (100 + e, 227 + e),
                label_before="Llo%d" % e)
            add("v_fmac_f32_e32", "v%d, v%d, v164" % (100 + e, 203 + e))
            if swap_mul and e == 0:
                prog[-2]["ops"] = "v%d, v165, v%d" % (100 + e, 227 + e)
            prog[-1]["label_before"] = None
            add("v_add_f32_dpp", "v%d, v%d, v%d row_xmask:8 row_mask:0xf bank_mask:0xf bound_ctrl:1" %
                (100 + e, 100 + e, 100 + e), label_before="Lend%d" % e)
        if no_branch:
            add("v_add_f32_dpp", "v%d, v%d, v%d row_xmask:8 row_mask:0xf bank_mask:0xf bound_ctrl:1" %
                (100 + e, 100 + e, 100 + e))
        else:
            pass
        add("v_add_f32_dpp", "v%d, v%d, v%d row_xmask:4 row_mask:0xf bank_mask:0xf bound_ctrl:1" %
            (100 + e, 100 + e, 100 + e))
        add("v_add_f32_dpp", "v%d, v%d, v%d row_xmask:2 row_mask:0xf bank_mask:0xf bound_ctrl:1" %
            (100 + e, 100 + e, 100 + e))
        add("v_add_f32_dpp", "v%d, v%d, v%d row_xmask:1 row_mask:0xf bank_mask:0xf bound_ctrl:1" %
            (100 + e, 100 + e, 100 + e))
    addr = func_addr
    label_addr = {}
    for p in prog:
        if p["label_before"]:
            label_addr[p["label_before"]] = addr
        p["addr"] = addr
        addr += 4
    # a trailing endpgm label target not needed
    insns = []
    for p in prog:
        ops = p["ops"]
        raw = "\t%s %s // %08X: 00000000" % (p["mnem"], ops, p["addr"])
        if p["target_label"]:
            tgt = label_addr[p["target_label"]]
            raw += " <%s+0x%x>" % (func_name, tgt - func_addr)
        insns.append({"mnem": p["mnem"], "ops": ops, "addr": p["addr"], "raw": raw})
    return func_name, func_addr, insns


def make_synthetic_vcc_hip_epilogue(swap_arms=False, no_reset=False, lane_varying_vcc=False):
    """Synthetic HIP epilogue in the compiler's VCC form:
      s_bitcmp1_b32 s31, 8+e ; s_cselect_b32 s{70+e}, -1, 0   (flags bit lane masks)
      s_and_not1_b32 vcc_lo, exec_lo, s{70+e} ; s_mov_b32 s7, -1
      s_cbranch_vccnz <after arm1> ; s_mov_b32 s7, 0 ; hi-fma arm
      s_and_not1_b32 vcc_lo, exec_lo, s7 ; s_cbranch_vccnz <dpp> ; lo-fma arm
    Options inject the negative controls: lane-varying VCC, swapped arms, s7 not reset."""
    func_name = "tf_ds_aux_index_dec_h32_d128"
    func_addr = 0x1000
    prog = []

    def add(mnem, ops, label_before=None, target_label=None):
        prog.append({"mnem": mnem, "ops": ops, "label_before": label_before,
                     "target_label": target_label})

    add("s_load_b128", "s[28:31], s[0:1], 0x50")
    for e in range(8):
        add("s_bitcmp1_b32", "s31, %d" % (8 + e))
        add("s_cselect_b32", "s%d, -1, 0" % (70 + e))
    add("global_load_u16", "v130, v[10:11], off offset:32")
    add("global_load_u16", "v132, v[10:11], off")
    add("v_lshlrev_b32_e32", "v165, 16, v130")
    add("v_lshlrev_b32_e32", "v164, 16, v132")
    # linear branch boundary between the flags-mask definitions and the epilogue (as in the
    # compiled kernel: the pre-epilogue scalar scan stops here and uses static provenance)
    add("s_branch", "0", target_label="Lwmma")
    add("v_wmma_f32_16x16x16_bf16", "v[227:234], v[141:148], v[57:64], v[227:234]", label_before="Lwmma")
    add("v_wmma_f32_16x16x16_bf16", "v[203:210], v[141:148], v[121:128], v[203:210]")
    for e in range(8):
        add("v_max_f32_e32", "v%d, v%d, v%d" % (227 + e, 227 + e, 227 + e))
        add("v_max_f32_e32", "v%d, 0, v%d" % (227 + e, 227 + e))
        add("v_max_f32_e32", "v%d, v%d, v%d" % (203 + e, 203 + e, 203 + e))
        add("v_max_f32_e32", "v%d, 0, v%d" % (203 + e, 203 + e))
        if lane_varying_vcc and e == 0:
            add("v_cmp_eq_u32_e32", "vcc_lo, 0, v130")
        else:
            add("s_and_not1_b32", "vcc_lo, exec_lo, s%d" % (70 + e))
        add("s_mov_b32", "s7, -1")
        add("s_cbranch_vccnz", "0", target_label="Lafter1%d" % e)
        if not no_reset:
            add("s_mov_b32", "s7, 0")
        arm1_hi = not swap_arms
        if arm1_hi:
            # hi-fma: mul(relu_lo, w_lo), fmac(relu_hi, w_hi)
            add("v_mul_f32_e32", "v%d, v%d, v164" % (100 + e, 203 + e))
            add("v_fmac_f32_e32", "v%d, v%d, v165" % (100 + e, 227 + e))
        else:
            # lo-fma: mul(relu_hi, w_hi), fmac(relu_lo, w_lo)
            add("v_mul_f32_e32", "v%d, v%d, v165" % (100 + e, 227 + e))
            add("v_fmac_f32_e32", "v%d, v%d, v164" % (100 + e, 203 + e))
        add("s_and_not1_b32", "vcc_lo, exec_lo, s7", label_before="Lafter1%d" % e)
        add("s_cbranch_vccnz", "0", target_label="Ldpp%d" % e)
        if arm1_hi:
            # lo-fma arm
            add("v_mul_f32_e32", "v%d, v%d, v165" % (100 + e, 227 + e))
            add("v_fmac_f32_e32", "v%d, v%d, v164" % (100 + e, 203 + e))
        else:
            # hi-fma arm
            add("v_mul_f32_e32", "v%d, v%d, v164" % (100 + e, 203 + e))
            add("v_fmac_f32_e32", "v%d, v%d, v165" % (100 + e, 227 + e))
        add("v_add_f32_dpp", "v%d, v%d, v%d row_xmask:8 row_mask:0xf bank_mask:0xf bound_ctrl:1" %
            (100 + e, 100 + e, 100 + e), label_before="Ldpp%d" % e)
        add("v_add_f32_dpp", "v%d, v%d, v%d row_xmask:4 row_mask:0xf bank_mask:0xf bound_ctrl:1" %
            (100 + e, 100 + e, 100 + e))
        add("v_add_f32_dpp", "v%d, v%d, v%d row_xmask:2 row_mask:0xf bank_mask:0xf bound_ctrl:1" %
            (100 + e, 100 + e, 100 + e))
        add("v_add_f32_dpp", "v%d, v%d, v%d row_xmask:1 row_mask:0xf bank_mask:0xf bound_ctrl:1" %
            (100 + e, 100 + e, 100 + e))
    addr = func_addr
    label_addr = {}
    for p in prog:
        if p["label_before"]:
            label_addr[p["label_before"]] = addr
        p["addr"] = addr
        addr += 4
    insns = []
    for p in prog:
        ops = p["ops"]
        raw = "\t%s %s // %08X: 00000000" % (p["mnem"], ops, p["addr"])
        if p["target_label"]:
            tgt = label_addr[p["target_label"]]
            raw += " <%s+0x%x>" % (func_name, tgt - func_addr)
        insns.append({"mnem": p["mnem"], "ops": ops, "addr": p["addr"], "raw": raw})
    return func_name, func_addr, insns


class Msgpack:
    def __init__(self, data):
        self.b = data
        self.i = 0

    def take(self, n):
        if self.i + n > len(self.b):
            raise ValueError("truncated msgpack")
        s = self.b[self.i:self.i + n]
        self.i += n
        return s

    def uint(self, n):
        return int.from_bytes(self.take(n), "big")

    def sint(self, n):
        v = self.uint(n)
        return v - (1 << (8 * n)) if v >= (1 << (8 * n - 1)) else v

    def val(self):
        c = self.take(1)[0]
        if c <= 0x7F:
            return c
        if c <= 0x8F:
            return {self.val(): self.val() for _ in range(c & 0xF)}
        if c <= 0x9F:
            return [self.val() for _ in range(c & 0xF)]
        if c <= 0xBF:
            return self.take(c & 0x1F).decode("utf-8", "replace")
        if c == 0xC0:
            return None
        if c == 0xC2:
            return False
        if c == 0xC3:
            return True
        if c in (0xC4, 0xC5, 0xC6):
            n = self.uint({0xC4: 1, 0xC5: 2, 0xC6: 4}[c])
            return self.take(n)
        if c in (0xC7, 0xC8, 0xC9):
            n = self.uint({0xC7: 1, 0xC8: 2, 0xC9: 4}[c])
            t = self.sint(1)
            return ("ext", t, self.take(n))
        if c == 0xCA:
            return struct.unpack(">f", self.take(4))[0]
        if c == 0xCB:
            return struct.unpack(">d", self.take(8))[0]
        if c == 0xCC:
            return self.uint(1)
        if c == 0xCD:
            return self.uint(2)
        if c == 0xCE:
            return self.uint(4)
        if c == 0xCF:
            return self.uint(8)
        if c == 0xD0:
            return self.sint(1)
        if c == 0xD1:
            return self.sint(2)
        if c == 0xD2:
            return self.sint(4)
        if c == 0xD3:
            return self.sint(8)
        if 0xD4 <= c <= 0xD8:
            n = {0xD4: 1, 0xD5: 2, 0xD6: 4, 0xD7: 8, 0xD8: 16}[c]
            t = self.sint(1)
            return ("ext", t, self.take(n))
        if c == 0xD9:
            return self.take(self.uint(1)).decode("utf-8", "replace")
        if c == 0xDA:
            return self.take(self.uint(2)).decode("utf-8", "replace")
        if c == 0xDB:
            return self.take(self.uint(4)).decode("utf-8", "replace")
        if c == 0xDC:
            return [self.val() for _ in range(self.uint(2))]
        if c == 0xDD:
            return [self.val() for _ in range(self.uint(4))]
        if c == 0xDE:
            return {self.val(): self.val() for _ in range(self.uint(2))}
        if c == 0xDF:
            return {self.val(): self.val() for _ in range(self.uint(4))}
        raise ValueError("unsupported msgpack byte 0x%02x" % c)


class Elf:
    def __init__(self, path):
        self.data = Path(path).read_bytes()
        b = self.data
        if len(b) < 64 or b[:4] != b"\x7fELF" or b[4] != 2 or b[5] != 1:
            raise ValueError("not a 64-bit little-endian ELF: %s" % path)
        e = struct.unpack_from("<16sHHIQQQIHHHHHH", b, 0)
        self.e_flags = e[7]
        shoff, shentsize, shnum, shstrndx = e[6], e[11], e[12], e[13]
        self.sh = [struct.unpack_from("<IIQQQQIIQQ", b, shoff + i * shentsize) for i in range(shnum)]
        shstr = self.sh[shstrndx]
        sb = b[shstr[4]:shstr[4] + shstr[5]]

        def sname(off):
            end = sb.find(b"\0", off)
            return sb[off:end].decode("utf-8", "replace")

        self.secnames = [sname(s[0]) for s in self.sh]
        self.kd = {}
        self.symbols = {}
        for s in self.sh:
            if s[1] not in (2, 11):  # SHT_SYMTAB / SHT_DYNSYM
                continue
            strtab = self.sh[s[6]]
            st = b[strtab[4]:strtab[4] + strtab[5]]
            entsize = s[9] or 24
            for j in range((s[5] or 0) // entsize):
                nm, info, other, shndx, val, size = struct.unpack_from("<IBBHQQ", b, s[4] + j * entsize)
                if nm >= len(st):
                    continue
                end = st.find(b"\0", nm)
                name = st[nm:end].decode("utf-8", "replace")
                if not name:
                    continue
                self.symbols[name] = (shndx, val, size)
                if name.endswith(".kd") and shndx < len(self.sh):
                    sec = self.sh[shndx]
                    off = sec[4] + (val - sec[3])
                    self.kd[name] = b[off:off + 64]
        self.meta = self.read_metadata()

    def read_metadata(self):
        b = self.data
        for s in self.sh:
            if s[1] != 7:  # SHT_NOTE
                continue
            sec = b[s[4]:s[4] + s[5]]
            at = 0
            while at + 12 <= len(sec):
                nsz, dsz, typ = struct.unpack_from("<III", sec, at)
                name_at = at + 12
                desc_at = name_at + ((nsz + 3) // 4 * 4)
                if desc_at + dsz > len(sec):
                    break
                name = sec[name_at:name_at + nsz].split(b"\0", 1)[0]
                if typ == 32 and name == b"AMDGPU":  # NT_AMDGPU_METADATA
                    try:
                        return Msgpack(sec[desc_at:desc_at + dsz]).val()
                    except Exception:
                        return None
                at = desc_at + ((dsz + 3) // 4 * 4)
        return None

    def metadata_kernel(self, sym):
        if not isinstance(self.meta, dict):
            return None
        ks = self.meta.get("amdhsa.kernels")
        if not isinstance(ks, list):
            return None
        for k in ks:
            if isinstance(k, dict) and (k.get(".name") == sym or k.get(".symbol") == sym + ".kd"):
                return k
        return None

    def descriptor(self, sym):
        raw = self.kd.get(sym + ".kd")
        if raw is None or len(raw) != 64:
            raise ValueError("kernel descriptor %s.kd not found (64 bytes)" % sym)
        w = struct.unpack("<16I", raw)
        return {
            "group_size": w[0], "private_size": w[1], "kernarg_size": w[2],
            "rsrc3": w[11], "rsrc1": w[12], "rsrc2": w[13], "props": w[14],
            "vgprs_field": w[12] & 0x3F,
            "float_mode": (w[12] >> 12) & 0xFF,
            "bit21_dx10_clamp": (w[12] >> 21) & 1,
            "bit23_ieee": (w[12] >> 23) & 1,
        }


def check_metadata_descriptor(elf, sym, ref_desc, fail, report):
    k = elf.metadata_kernel(sym)
    if k is None:
        fail("no NT_AMDGPU_METADATA entry for %s" % sym)
        return None
    meta = {
        "vgpr": k.get(".vgpr_count"), "sgpr": k.get(".sgpr_count"),
        "vgpr_spill": k.get(".vgpr_spill_count", 0), "sgpr_spill": k.get(".sgpr_spill_count", 0),
        "private": k.get(".private_segment_fixed_size", 0),
        "group": k.get(".group_segment_fixed_size", 0),
        "kernarg": k.get(".kernarg_segment_size"),
        "wave": k.get(".wavefront_size"),
        "max_wg": k.get(".max_flat_workgroup_size"),
    }
    report.append("metadata: vgpr=%s sgpr=%s spills=%s/%s private=%s group=%s kernarg=%s wave=%s max_wg=%s" %
                  (meta["vgpr"], meta["sgpr"], meta["vgpr_spill"], meta["sgpr_spill"], meta["private"],
                   meta["group"], meta["kernarg"], meta["wave"], meta["max_wg"]))
    if meta["wave"] != 32:
        fail("metadata wavefront_size %s != 32" % meta["wave"])
    if meta["vgpr"] is None or meta["sgpr"] is None:
        fail("metadata lacks vgpr/sgpr counts")
    else:
        if meta["vgpr"] > 256 or meta["vgpr"] <= 0:
            fail("VGPR count %d outside 1..256" % meta["vgpr"])
        if meta["sgpr"] <= 0 or meta["sgpr"] > 128:
            fail("SGPR count %d outside 1..128" % meta["sgpr"])
    if meta["vgpr_spill"] or meta["sgpr_spill"] or meta["private"]:
        fail("metadata reports register spills or private segment scratch (%s/%s/%s)" %
             (meta["vgpr_spill"], meta["sgpr_spill"], meta["private"]))
    if sym in DEC_SYMBOLS and meta["vgpr"] is not None:
        exp_vgprs = ((meta["vgpr"] + 7) // 8) - 1
        if exp_vgprs != elf.descriptor(sym)["vgprs_field"]:
            fail("descriptor VGPRS field %d does not match metadata vgpr_count %d" %
                 (elf.descriptor(sym)["vgprs_field"], meta["vgpr"]))
    # explicit argument layout for the decode kernels: one by-value struct of 112 bytes
    if sym in DEC_SYMBOLS:
        args = k.get(".args")
        if not isinstance(args, list):
            fail("metadata lacks .args")
        else:
            explicit = [a for a in args if isinstance(a, dict) and not str(a.get(".value_kind", "")).startswith("hidden_")]
            if len(explicit) != 1 or explicit[0].get(".offset") != 0 or explicit[0].get(".size") != 112 \
               or explicit[0].get(".value_kind") != "by_value":
                fail("explicit args are not one 112-byte by_value struct: %r" % (explicit,))
    try:
        d = elf.descriptor(sym)
    except ValueError as e:
        fail(str(e))
        return meta
    report.append("descriptor: rsrc1=0x%08x rsrc2=0x%08x rsrc3=0x%08x props=0x%08x group=%d private=%d "
                  "vgprs_field=%d float_mode=0x%02x dx10_clamp=%d ieee=%d" %
                  (d["rsrc1"], d["rsrc2"], d["rsrc3"], d["props"], d["group_size"], d["private_size"],
                   d["vgprs_field"], d["float_mode"], d["bit21_dx10_clamp"], d["bit23_ieee"]))
    if d["private_size"] != 0:
        fail("descriptor private_segment_fixed_size %d != 0 (scratch)" % d["private_size"])
    if sym == DEC_SYMBOLS[0]:
        if d["group_size"] < 34816 or d["group_size"] > 65536:
            fail("dense descriptor LDS %d not in [34816, 65536]" % d["group_size"])
    if sym == DEC_SYMBOLS[1] and d["group_size"] != 0:
        fail("candidate descriptor LDS %d != 0 (no shared memory)" % d["group_size"])
    # compare FLOAT_MODE / denorm words (bits 12..19), IEEE (23), DX10_CLAMP (21) with the reference
    float_mask = 0x000FF000 | (1 << 21) | (1 << 23)
    if (d["rsrc1"] & float_mask) != (ref_desc["rsrc1"] & float_mask):
        fail("compute_pgm_rsrc1 float mode bits 0x%08x != reference 0x%08x" %
             (d["rsrc1"] & float_mask, ref_desc["rsrc1"] & float_mask))
    if d["rsrc2"] != ref_desc["rsrc2"]:
        fail("compute_pgm_rsrc2 0x%08x != reference 0x%08x" % (d["rsrc2"], ref_desc["rsrc2"]))
    if d["rsrc3"] != ref_desc["rsrc3"]:
        fail("compute_pgm_rsrc3 0x%08x != reference 0x%08x" % (d["rsrc3"], ref_desc["rsrc3"]))
    if d["props"] != ref_desc["props"]:
        fail("kernel_code_properties 0x%08x != reference 0x%08x" % (d["props"], ref_desc["props"]))
    return meta


def load_reference_templates(ref_kit):
    """Extract the Triton lo-fma / hi-fma operand-position templates from the deployed Triton texts
    (references are derived from the texts, not hard-coded here)."""
    if ref_kit is None:
        ref_kit = os.environ.get("TF_INDEX_DEC_KIT_ISA") or DEFAULT_KIT_ISA
    if not os.path.isdir(ref_kit):
        raise fs.EpilogueError("reference Triton disassembly directory not found: %s (pass --ref-kit or set "
                               "TF_INDEX_DEC_KIT_ISA)" % ref_kit)
    daf = sorted(glob.glob(os.path.join(ref_kit, "_index_score.daf8034e*.s")))
    f4 = sorted(glob.glob(os.path.join(ref_kit, "_index_score.f4c42230*.s")))
    if len(daf) != 1 or len(f4) != 1:
        raise fs.EpilogueError("need exactly _index_score.daf8034e*.s and _index_score.f4c42230*.s in %s "
                               "(found %d and %d)" % (ref_kit, len(daf), len(f4)))
    try:
        tpl = fs.side_templates(open(f4[0]).read())
        r0 = fs.analyze_triton_variant(open(daf[0]).read())
    except fs.EpilogueError as e:
        raise fs.EpilogueError("reference Triton text: %s" % e)
    if r0["mask"] != 0:
        raise fs.EpilogueError("reference daf8034e is not the all-lo-fma variant (mask 0x%02x)" % r0["mask"])
    for e, info in r0["elements"].items():
        if info["mul_roles"] != tpl["lo"]["mul_roles"] or info["fma_roles"] != tpl["lo"]["fma_roles"]:
            raise fs.EpilogueError("daf8034e element %d roles disagree with f4c42230 lo template" % e)
    return tpl


def analyze_symbol(name, insns, elf, ref_desc, require_dec_abi, func_addr, templates):
    fail_list = []
    notes = []

    def fail(msg):
        fail_list.append(msg)

    wm = check_wmma_structure(insns, fail)
    if wm is None:
        return fail_list, notes, None
    wmma, runs = wm
    subtiles = len(wmma) // 16
    notes.append("WMMA: %d instructions, %d subtiles, %d chains of 8 (A shared, B distinct)" %
                 (len(wmma), subtiles, len(runs)))
    is_hip = name in DEC_SYMBOLS
    if is_hip:
        if templates is None:
            fail("HIP symbol %s requires the Triton reference templates (--ref-kit)" % name)
            counts = None
        else:
            counts = check_hip_epilogue(insns, name, func_addr, templates, fail)
            if counts is not None:
                notes.append("HIP epilogue: all 256 masks verified; per-element side == flags bit 8+e, "
                             "operand roles == Triton lo/hi templates, DPP 8,4,2,1, relu 16+16")
    else:
        counts = check_epilogue_triton(insns, wmma, fail)
    if counts is not None:
        notes.append("epilogue counts: " + ", ".join("%s=%d" % (k, counts[k]) for k in counts))
    totals = check_mnemonics(insns, subtiles, fail, is_hip)
    notes.append("mnemonics: dpp=%d max=%d fmac=%d mul=%d (mul includes decode path)" %
                 (totals.get("v_add_f32_dpp", 0), totals.get("v_max_f32", 0),
                  totals.get("v_fmac_f32", 0), totals.get("v_mul_f32", 0)))
    if elf is not None:
        meta = check_metadata_descriptor(elf, name, ref_desc, fail, notes)
    else:
        meta = None
    return fail_list, notes, {"subtiles": subtiles, "wmma": len(wmma), "meta": meta}


def check_text(text, hsaco=None, ref_hsaco=None, ref_kit=None):
    funcs = parse_functions(text)
    if not funcs:
        return {"ok": False, "symbols": [], "errors": ["no functions found in disassembly"]}
    names = [f["name"] for f in funcs]
    is_hip = any(n in DEC_SYMBOLS for n in names)
    global_errors = []
    if is_hip:
        for want in DEC_SYMBOLS:
            if want not in names:
                global_errors.append("missing kernel symbol %s in disassembly" % want)
    elf = None
    ref_desc = None
    ref_sym = None
    if hsaco is None:
        if is_hip:
            return {"ok": False, "symbols": [], "errors": ["hsaco code object required for HIP symbols"]}
    else:
        try:
            elf = Elf(hsaco)
        except Exception as e:
            return {"ok": False, "symbols": [], "errors": ["cannot read hsaco: %s" % e]}
        try:
            ref_elf = Elf(ref_hsaco) if ref_hsaco else elf
            for cand in ("_index_score",) + DEC_SYMBOLS + ("_index_score_cand",):
                if cand + ".kd" in ref_elf.kd:
                    ref_sym = cand
                    break
            if ref_sym is None:
                kds = sorted(ref_elf.kd)
                if not kds:
                    return {"ok": False, "symbols": [],
                            "errors": ["reference hsaco has no .kd descriptor: %s" % ref_hsaco]}
                ref_sym = kds[0][:-3]
            ref_desc = ref_elf.descriptor(ref_sym)
        except Exception as e:
            return {"ok": False, "symbols": [], "errors": ["cannot read reference descriptor: %s" % e]}
    templates = None
    if is_hip:
        try:
            templates = load_reference_templates(ref_kit)
        except fs.EpilogueError as e:
            global_errors.append(str(e))
    results = []
    ok = not global_errors
    for f in funcs:
        name = f["name"]
        if name.startswith("_") and name not in ("_index_score", "_index_score_cand"):
            # skip local helper symbols if any; the deployed Triton text has only _index_score
            continue
        fails, notes, stats = analyze_symbol(name, f["insns"], elf, ref_desc, name in DEC_SYMBOLS,
                                             f["addr"], templates)
        if fails:
            ok = False
        results.append({"symbol": name, "ok": not fails, "notes": notes, "errors": fails, "stats": stats})
    res = {"ok": ok, "global_errors": global_errors, "symbols": results}
    if elf is not None:
        res["reference_symbol"] = ref_sym
        res["reference_descriptor"] = ref_desc
    return res


def print_result(res, out):
    w = out.write
    if res.get("errors"):
        for e in res["errors"]:
            w("ERROR %s\n" % e)
    if res.get("global_errors"):
        for e in res["global_errors"]:
            w("ERROR %s\n" % e)
    if "reference_symbol" in res:
        rd = res["reference_descriptor"]
        w("reference symbol %s: rsrc1=0x%08x rsrc2=0x%08x rsrc3=0x%08x props=0x%08x float_mode=0x%02x\n" %
          (res["reference_symbol"], rd["rsrc1"], rd["rsrc2"], rd["rsrc3"], rd["props"], rd["float_mode"]))
    for s in res.get("symbols", []):
        w("%s %s\n" % ("PASS" if s["ok"] else "FAIL", s["symbol"]))
        for n in s["notes"]:
            w("  %s\n" % n)
        for e in s["errors"]:
            w("  ERROR %s\n" % e)
    w("%s\n" % ("ACCEPTED" if res["ok"] else "REJECTED"))
    return res["ok"]


TRITON_ONLY_MUTATIONS = ("break the chain",)


def _is_hip_text(text):
    return any(f["name"] in DEC_SYMBOLS for f in parse_functions(text))


def _dpp_clamp(t):
    """Append an unmodelled `clamp` modifier to the first v_add_f32_dpp line."""
    lines = t.splitlines(True)
    for i, l in enumerate(lines):
        if "v_add_f32_dpp" in l:
            m = re.search(r"bound_ctrl:1", l)
            if m:
                lines[i] = l[:m.end()] + " clamp" + l[m.end():]
                return "".join(lines)
    return t


def _overwrite_reduced_result(t):
    """Insert v_mov_b32_e32 DST, SRC after the last final DPP reduction of the last function,
    overwriting the first final reduction's destination register before the store."""
    lines = t.splitlines(True)
    x1_all = [i for i, l in enumerate(lines) if "v_add_f32_dpp" in l and "row_xmask:1 " in l]
    if len(x1_all) < 2:
        return t
    last_x1 = x1_all[-1]
    func_start = 0
    for i in range(last_x1, -1, -1):
        if re.match(r"^\s*[0-9a-fA-F]+\s+<[^>]+>:\s*$", lines[i]):
            func_start = i
            break
    dsts = []
    for i in x1_all:
        if i < func_start:
            continue
        m = re.search(r"v_add_f32_dpp\s+(v\d+),", lines[i])
        if m and m.group(1) not in dsts:
            dsts.append(m.group(1))
    if len(dsts) < 2:
        return t
    dst, src = dsts[0], dsts[1]
    addr_m = re.search(r"//\s*([0-9A-Fa-f]+):", lines[last_x1])
    addr = (int(addr_m.group(1), 16) + 8) if addr_m else 0
    lines.insert(last_x1 + 1, "\tv_mov_b32_e32 %s, %s // %012X: 00000000\n" % (dst, src, addr))
    return "".join(lines)


MUTATION_FUNCS = {
    "drop a DPP": lambda t: re.sub(r"[ \t]*v_add_f32_dpp[^\n]*\n", "", t, count=1),
    "swap xmask order": lambda t: _swap_xmask(t),
    "replace mul+fmac by fma": lambda t: _replace_mul_fmac(t),
    "break the chain": lambda t: _break_chain(t),
    "swap mul operands": lambda t: _swap_epilogue_pair_ops(t, "mul"),
    "swap fmac operands": lambda t: _swap_epilogue_pair_ops(t, "fmac"),
    "dpp clamp": _dpp_clamp,
    "overwrite reduced result before store": _overwrite_reduced_result,
}


def _swap_xmask(t):
    # swap xmask:8 on the first DPP line with xmask:4 on the next matching DPP line (same chain/adjacent)
    lines = t.splitlines(True)
    idx8, idx4 = None, None
    for i, l in enumerate(lines):
        if "v_add_f32_dpp" in l and "row_xmask:8" in l and idx8 is None:
            idx8 = i
        elif "v_add_f32_dpp" in l and "row_xmask:4" in l and idx8 is not None and idx4 is None:
            idx4 = i
            break
    if idx8 is None or idx4 is None:
        return t
    lines[idx8] = lines[idx8].replace("row_xmask:8", "row_xmask:4", 1)
    lines[idx4] = lines[idx4].replace("row_xmask:4", "row_xmask:8", 1)
    return "".join(lines)


def _replace_mul_fmac(t):
    # find the last WMMA line, replace the first epilogue v_mul_f32 and the v_fmac_f32 that consumes it by
    # v_fma_f32 (a contraction of the separate rounded mul + fma)
    lines = t.splitlines(True)
    last_wmma = max((i for i, l in enumerate(lines) if "v_wmma_f32_16x16x16_bf16" in l), default=-1)
    out = list(lines)
    mul_dst = None
    for i in range(last_wmma + 1, len(out)):
        if "v_mul_f32_e32" in out[i]:
            m = re.search(r"v_mul_f32_e32\s+(v\d+),\s*(v\d+),\s*(v\d+)", out[i])
            if m:
                mul_dst = m.group(1)
                out[i] = re.sub(r"v_mul_f32_e32\s+(v\d+),\s*(v\d+),\s*(v\d+)",
                                r"v_fma_f32 \1, \2, \3, v0", out[i], count=1)
                break
    if mul_dst:
        for i in range(last_wmma + 1, len(out)):
            if "v_fmac_f32_e32 " + mul_dst + "," in out[i]:
                out[i] = re.sub(r"v_fmac_f32_e32\s+(v\d+),\s*(v\d+),\s*(v\d+)",
                                r"v_fma_f32 \1, \2, \3, \1", out[i], count=1)
                break
    return "".join(out)


def _break_chain(t):
    # change the C operand of the second chained WMMA (line 2 of a chain) from v[9:16] to v[10:17]
    lines = t.splitlines(True)
    seen = 0
    out = []
    for l in lines:
        if "v_wmma_f32_16x16x16_bf16 v[9:16]" in l:
            seen += 1
            if seen == 2:
                l = re.sub(r"(v_wmma_f32_16x16x16_bf16\s+.*),\s*v\[9:16\]",
                           lambda m: m.group(1) + ", v[10:17]", l, count=1)
        out.append(l)
    return "".join(out)


def _swap_epilogue_pair_ops(t, kind):
    # swap src0/src1 of the first mul/fmac in the epilogue after the last WMMA
    lines = t.splitlines(True)
    last_wmma = max((i for i, l in enumerate(lines) if "v_wmma_f32_16x16x16_bf16" in l), default=-1)
    pat = re.compile(r"(v_(?:dual_)?%s_f32(?:_e32)?\s+)(v\d+),\s*(v\d+),\s*(v\d+)" % kind)
    for i in range(last_wmma + 1, len(lines)):
        m = pat.search(lines[i])
        if m:
            repl = m.group(1) + m.group(2) + "," + " " + m.group(4) + ", " + m.group(3)
            lines[i] = lines[i][:m.start()] + repl + lines[i][m.end():]
            return "".join(lines)
    return t


def run_controls(args, text, hsaco, ref_hsaco, ref_kit):
    ok = True
    is_hip = _is_hip_text(text)
    kind = "HIP" if is_hip else "Triton"
    base = check_text(text, hsaco, ref_hsaco, ref_kit)
    sys.stdout.write("positive control (%s text):\n" % kind)
    ok = print_result(base, sys.stdout) and ok
    for name, fn in MUTATION_FUNCS.items():
        if is_hip and name in TRITON_ONLY_MUTATIONS:
            sys.stdout.write("control %s: not applicable to HIP text (Triton-only mutation); skipped "
                             "(not counted as passed)\n" % name)
            continue
        mut = fn(text)
        if mut == text:
            sys.stdout.write("control %s: mutation did not apply\n" % name)
            ok = False
            continue
        res = check_text(mut, hsaco, ref_hsaco, ref_kit)
        sys.stdout.write("negative control (%s, %s text):\n" % (name, kind))
        accepted = print_result(res, sys.stdout)
        if accepted:
            ok = False
    # synthetic HIP epilogue controls (exercise the HIP CFG/mask/operand validator without a compiled hsaco)
    try:
        tpl = load_reference_templates(ref_kit)
    except fs.EpilogueError as e:
        sys.stdout.write("synthetic HIP controls: cannot load Triton templates: %s\n" % e)
        return 1
    cases = [
        ("synthetic HIP positive control (two arms + mask branches)",
         make_synthetic_hip_epilogue(no_branch=False, swap_mul=False), False),
        ("negative control (force one side for all elements)",
         make_synthetic_hip_epilogue(no_branch=True), True),
        ("negative control (swap operand order in a HIP arm)",
         make_synthetic_hip_epilogue(no_branch=False, swap_mul=True), True),
        ("synthetic HIP VCC-form positive control (flags lane masks + arms)",
         make_synthetic_vcc_hip_epilogue(), False),
        ("negative control (VCC-form branch on lane-varying v_cmp VCC)",
         make_synthetic_vcc_hip_epilogue(lane_varying_vcc=True), True),
        ("negative control (VCC-form arms swapped relative to the flags bit)",
         make_synthetic_vcc_hip_epilogue(swap_arms=True), True),
        ("negative control (VCC-form s7 never reset in arm 1, both arms run)",
         make_synthetic_vcc_hip_epilogue(no_reset=True), True),
    ]
    for label, (fname, faddr, insns), want_reject in cases:
        fails = []
        check_hip_epilogue(insns, fname, faddr, tpl, fails.append)
        rejected = bool(fails)
        sys.stdout.write("%s: %s\n" % (label, "REJECTED" if rejected else "ACCEPTED"))
        for msg in fails[:4]:
            sys.stdout.write("  %s\n" % msg)
        if rejected != want_reject:
            ok = False
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description="ISA and kernel-descriptor checker for aux_index_dec.hip (Order A)")
    ap.add_argument("text", help="llvm-objdump -d --mcpu=gfx1151 text file")
    ap.add_argument("hsaco", nargs="?", default=None,
                    help="ELF code object matching the text (may be omitted for a Triton-only text)")
    ap.add_argument("--ref-hsaco", default=None, help="reference _index_score hsaco for descriptor comparison")
    ap.add_argument("--ref-kit", default=None,
                    help="directory with deployed Triton _index_score.*.s references for lo/hi templates")
    ap.add_argument("--controls", action="store_true", help="run positive and negative self-controls on the text")
    args = ap.parse_args(argv)
    text = Path(args.text).read_text()
    ref = args.ref_hsaco
    if ref is None:
        env = os.environ.get("TF_INDEX_DEC_REF_HSACO")
        if env:
            ref = env
        elif args.hsaco is not None:
            if Path(DEFAULT_REF).is_file():
                ref = DEFAULT_REF
            elif Path(args.hsaco).name.startswith("daf8034e3e794045"):
                ref = args.hsaco
            elif args.controls:
                ref = args.hsaco
            else:
                sys.stderr.write("reference hsaco not found; pass --ref-hsaco or set TF_INDEX_DEC_REF_HSACO\n")
                return 2
    if args.controls:
        return run_controls(args, text, args.hsaco, ref, args.ref_kit)
    res = check_text(text, args.hsaco, ref, args.ref_kit)
    return 0 if print_result(res, sys.stdout) else 1


if __name__ == "__main__":
    sys.exit(main())
