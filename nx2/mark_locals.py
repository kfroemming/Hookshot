"""(hookshot) Page-mark coalescing (a64_lift.mark_groups) for functions with localized registers (A64_LOCAL_REGS),
and across nx2/fastvec.py's and A64_NATIVE_FP's pure helpers.

The kit's mark_groups skips every function matching MG_LOCAL (`uint64_t xN_ = c->x[N];`) because its base-address and
register-write regexes only name `c->x[N]`. With nx2/guest_locals.py turning A64_LOCAL_REGS=6 on for every function in
nx2/ran_funcs.txt, every running function kept a mark on every store.

The kit's files are not edited (third_party/: CONTRIBUTING.md). install(), called from nx2/chunks.py (so spawned
_edit_marks workers run it too) and nx2/lift.py, replaces a64_lift.mark_groups and widens a64_lift.MG_OWN_MARK:
  - localized bases (`xN_`) and context bases (`c->x[N]`) both form groups in the same function, emitting A64_MARK over
    `xN_` when N is declared as a local of that function and `c->x[N]` otherwise;
  - writes to either `xN_` or `c->x[N]` (including `&xN_` in LDP outputs, `++`/`--` and compound assignments) flush N's
    pending group before the write;
  - bare-register STLR and LDAR (`recomp_storeN(c,xN_,...)` and `recomp_loadN(c,xN_)`) end a straight-line run just as
    the `c->x[N]` spellings do;
  - pure vector/compare/native-FP helpers from nx2/fastvec.py, A64_LOCAL_FLAGS and A64_NATIVE_FP do not break a run.

A64_NO_LOCAL_MARKS=1 (an A64_ lift-time variable, so in the lift key) restores the kit's skip of functions with locals.
Tests: tests/test_mark_groups.py."""
from collections import Counter
import os
import re

import a64_lift

LOCAL_DECL = re.compile(r"\buint64_t\s+((?:x\d+_\s*=\s*c->x\[\d+\]\s*,\s*)*x\d+_\s*=\s*c->x\[\d+\])\s*;")
LOCAL_ONE = re.compile(r"\bx(\d+)_\s*=\s*c->x\[\1\]")

MG_MARK_CTX = "    A64_MARK((c->x[%d] + (uint64_t)(int64_t)(%d)), %d);"
MG_MARK_LOC = "    A64_MARK((x%d_ + (uint64_t)(int64_t)(%d)), %d);"
MG_OWN_MARK = re.compile(r"    A64_MARK\(\((?:c->x\[\d+\]|x\d+_) \+ \(uint64_t\)\(int64_t\)\(-?\d+\)\), \d+\);\Z")

MG_ADDR = [
    (re.compile(r"(?:c->x\[(\d+)\]|x(\d+)_) \+ (-?\d+),"), "x"),
    (re.compile(r"\((?:c->x\[(\d+)\]|x(\d+)_)\+(\d+)ULL\),"), "x"),
    (re.compile(r"\(_b\+_o\)\+(\d+),"), "bo+"),
    (re.compile(r"\(_b\+_o\),"), "bo"),
    (re.compile(r"_b,"), "b"),
    (re.compile(r"_a\+(\d+),"), "a+"),
    (re.compile(r"_a,"), "a"),
]
MG_BDEF = re.compile(r"uint64_t _b=(?:c->x\[(\d+)\]|x(\d+)_); int64_t _o=(-?\d+);")
MG_ADEF = re.compile(r"uint64_t _a=(?:c->x\[(\d+)\]|x(\d+)_);")

MG_PLAIN = re.compile(
    r"(?:if|for|while|sizeof|memcpy|memset|UINT64_C|INT64_C|fabsf|fabs|"
    r"__builtin_(?:add_overflow|clz|clzll|bswap16|bswap32|bswap64)|RECOMP_(?:LIKELY|UNLIKELY)|"
    r"recomp_(?:load|ldp|store|stp)(?:8|16|32|64)(?:_sp)?|"
    r"recomp_(?:fixed_to_fp|fp_to_fixed|fp_to_int|fp_estimate|umulh|smulh|aes_sbox)|"
    r"a64_(?:vset64|vset128|vset_lo|vst16|vst_lo64|fcmp32|fcmp64|fcmp32k|fcmp64k|vfcmp|"
    r"vld16|vld8|vdup|vdup_gpr|tbl1|tbln|tbx|vmov16|vand16|vbic16|vorr16|vorn16|veor16|"
    r"vbsl16|vbit16|vbif16|vmovi16|vins|vins_gpr|vins_elem|vumov|vsmov|vzip1|vzip2|vuzp1|vuzp2|vtrn1|vtrn2|"
    r"vrev16|vrev32|vrev64|vadd|vsub|vmul|vcmp|vshl|vshr|vfabs|vfneg)|"
    r"A64_EXT(?:8|16)|a64_nat_(?:fp_to_int|fixed_to_fp)|a64_v?fpx_\w+)\Z"
)
_mg_plain = {}

MG_END = re.compile(
    r"^\s*L_[0-9a-f]+:|\bgoto\b|\breturn\b|"
    r"recomp_(?:store|stp)\d+\(c,(?:c->x\[\d+\]|x\d+_),|"
    r"recomp_load\d+\(c,(?:c->x\[\d+\]|x\d+_)\)|"
    r"c->x(?!\[)"
)

REG_WRITE = re.compile(
    r"(?:(?:&|\+\+\s*|--\s*)(?:c->x\[(\d+)\]|x(\d+)_\b))|"
    r"(?:(?:c->x\[(\d+)\]|\bx(\d+)_)\s*(?:(?:[-+*/%&|^]|<<|>>)?=(?!=)|\+\+|--))"
)


def mg_ends_run(line):
    if ("{" in line or "}" in line) and not a64_lift.mg_balanced(line):
        return True
    if "(" in line:
        for t in a64_lift.MG_CALL.findall(line):
            p = _mg_plain.get(t)
            if p is None:
                p = _mg_plain[t] = MG_PLAIN.match(t) is not None
            if not p:
                return True
    if ("goto" in line or "return" in line or "L_" in line or "(c,c->x[" in line or "(c,x" in line
            or line.count("c->x") != line.count("c->x[")):
        return MG_END.search(line) is not None
    return False


def mg_parse_store(line, m):
    rest = line[m.end():]
    size = a64_lift.MG_SIZE[m.group(1)]
    for rx, kind in MG_ADDR:
        a = rx.match(rest)
        if not a:
            continue
        if kind == "x":
            return int(a.group(1) or a.group(2)), int(a.group(3)), size
        d = None
        for d in (MG_BDEF if kind in ("bo", "bo+", "b") else MG_ADEF).finditer(line, 0, m.start()):
            pass
        if d is None:
            return None
        reg = int(d.group(1) or d.group(2))
        if kind in ("bo", "bo+", "b"):
            off = 0 if kind == "b" else int(d.group(3)) + (int(a.group(1)) if kind == "bo+" else 0)
            return reg, off, size
        return reg, (int(a.group(1)) if kind == "a+" else 0), size
    return None


def mark_groups_lines(lines, st, local_set):
    inserts = {}
    unmark = {}
    groups = {}

    def flush(reg, at):
        g = groups.pop(reg, None)
        if not g:
            return
        lo = min(o for _, _, o, _ in g)
        hi = max(o + n for _, _, o, n in g)
        st["stores"] += len(g)
        if len(g) < 2 or hi - lo > 4096:
            return
        for li, ms, _, _ in g:
            unmark.setdefault(li, set()).add(ms)
        fmt = MG_MARK_LOC if reg in local_set else MG_MARK_CTX
        inserts.setdefault(at, []).append(fmt % (reg, lo, hi - lo))
        st["groups"] += 1
        st["grouped_stores"] += len(g)

    for i, line in enumerate(lines):
        if not groups and "recomp_st" not in line:
            continue
        if line.startswith("    A64_MARK((") and MG_OWN_MARK.match(line):
            continue
        if mg_ends_run(line):
            for r in list(groups):
                flush(r, i)
            continue
        writes = {int(a or b or c or d) for a, b, c, d in REG_WRITE.findall(line)} if (
            "=" in line or "&c->x" in line or "&x" in line or "++" in line or "--" in line) else ()
        stores = list(a64_lift.MG_STORE.finditer(line)) if "recomp_st" in line else ()
        if stores and not writes and not (
                any(w in line for w in a64_lift.MG_NOT_STRAIGHT_WORDS) and a64_lift.MG_NOT_STRAIGHT.search(line)):
            for m in stores:
                p = mg_parse_store(line, m)
                if p is None or p[0] == 31:
                    continue
                groups.setdefault(p[0], []).append((i, m.start(), p[1], p[2]))
            continue
        for r in writes:
            if r in groups:
                flush(r, i)
    for r in list(groups):
        flush(r, len(lines))
    if not unmark:
        return lines
    out = []
    for i, line in enumerate(lines):
        out.extend(inserts.get(i, []))
        if i in unmark:
            for ms in sorted(unmark[i], reverse=True):
                m = a64_lift.MG_STORE.match(line, ms)
                line = line[:m.start()] + "recomp_%s_sp(c," % m.group(1) + line[m.end():]
        out.append(line)
    out.extend(inserts.get(len(lines), []))
    return out


def mark_groups(text, stats=None):
    st = stats if stats is not None else Counter()
    for k in ("stores", "groups", "grouped_stores"):
        st[k] = st.get(k, 0)
    no_local_marks = os.environ.get("A64_NO_LOCAL_MARKS", "")[:1] == "1"
    starts = [0] + [m.start() + 1 for m in a64_lift.MG_HEAD.finditer(text)]
    starts.append(len(text))
    out = []
    for a, b in zip(starts, starts[1:]):
        part = text[a:b]
        if part.count("recomp_st") < 2 or len(a64_lift.MG_STORE.findall(part)) < 2:
            out.append(part)
            continue
        has_locals = "_ = c->x[" in part and a64_lift.MG_LOCAL.search(part) is not None
        if has_locals and no_local_marks:
            out.append(part)
            continue
        local_set = set()
        if has_locals:
            for dm in LOCAL_DECL.finditer(part):
                local_set.update(int(m.group(1)) for m in LOCAL_ONE.finditer(dm.group(1)))
            if not local_set:
                local_set.update(int(m.group(1)) for m in LOCAL_ONE.finditer(part))
        out.append("\n".join(mark_groups_lines(part.split("\n"), st, local_set)))
    return "".join(out)


_installed = False


def install():
    global _installed
    if _installed:
        return
    _installed = True
    a64_lift.MG_OWN_MARK = MG_OWN_MARK
    a64_lift.mark_groups = mark_groups
