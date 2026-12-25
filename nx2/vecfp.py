"""(hookshot) Remaining NEON FP, vector XMM-domain logicals/moves/shuffles/LD1, and scalar bit-op rewrites.

The kit's files are not edited (third_party/: CONTRIBUTING.md). install(), called from nx2/lift.py after fastvec's
and before fpxkeep's, wraps vectorize_fpx, op_text, fpx_header and native_header:
  - vector and by-element FMLA / FMLS (.2S and .4S), 2-lane FMUL (.2S and .2S by-element), and scalar/vector
    FMAX / FMIN / FMAXNM / FMINNM (S, .2S, .4S), bit-exact with the per-lane helpers across all FPCR and FPSR modes,
    plus fastfp (a64_ff_*) and hot native (a64_vfpx_nat_*) lowering;
  - 128-bit vector logicals (MOV/ORR, AND, BIC, ORN, EOR, BSL, BIT, BIF) and MOVI 16B kept in XMM registers so
    16-byte vector producers do not suffer 8-byte GPR store-forwarding stalls;
  - non-interleaved whole-register LD1 (1-4 registers, 8B and 16B, plain and post-indexed) rewritten from 8-64
    recomp_load8 calls to whole-register vector loads;
  - DUP from GPR, INS (GPR and element), UMOV / SMOV, and ZIP1/2 / UZP1/2 / TRN1/2 without stack byte loops, plus
    removal of dead 8-byte zero stores right before 16-byte a64_vst16 writes;
  - scalar CLZ, CLS, REV, REV32 and REV16 lowered to single-instruction compiler builtins instead of -O1 loops.

A64_NO_VECFP=1 (an A64_ lift-time variable, so in the lift key) disables every rewrite here and leaves the text as
main writes it, to the byte. Tests: tests/test_vecfp.py."""
import os
import re

import a64_lift

# ---- pre-widen_vstores patterns (run inside vectorize_fpx) ----

# Vector FMLA / FMLS (.2S and .4S): arm64_to_c.h:4838 after outline_fpx
VFPX_FMA = re.compile(
    r"\{uint32_t _n\[(2|4)\],_m\[\1\],_d\[\1\];"
    r"memcpy\(_n,c->vreg\[(\d+)\],(8|16)\);memcpy\(_m,c->vreg\[(\d+)\],\3\);memcpy\(_d,c->vreg\[(\d+)\],\3\);"
    r"for\(unsigned _j=0;_j<\1;\+\+_j\)\{uint64_t _a=_n\[_j\],_b=_m\[_j\],_z=_d\[_j\],_v;"
    r"(?:\s*(_a\^=0x80000000ULL;))?"
    r"\s*_v=a64_fpx_fma32_fma32\(c,_a,_b,_z\);"
    r"\s*_d\[_j\]=\(uint32_t\)_v;\}memcpy\(c->vreg\[\5\],_d,\3\);"
    r"(\s*c->vreg\[\5\]\[1\]=0;)?\s*\}"
)

# By-element FMLA / FMLS (.2S and .4S): arm64_to_c.h:4422 after outline_fpx
VFPX_FMA_ELEM = re.compile(
    r"\{ uint32_t _a\[(2|4)\],_r\[\1\],_m; memcpy\(_a,c->vreg\[(\d+)\],(8|16)\); "
    r"memcpy\(&_m,\(const uint8_t\*\)c->vreg\[(\d+)\]\+(\d+),4\); memcpy\(_r,c->vreg\[(\d+)\],\3\);"
    r"for\(int _i=0;_i<\1;\+\+_i\)\{uint64_t _n=_a\[_i\],_z0=_r\[_i\];\{uint64_t _a=_n,_b=_m,_z=_z0,_v;"
    r"(?:\s*(_a\^=0x80000000ULL;))?"
    r"\s*_v=a64_fpx_fma32_fma32\(c,_a,_b,_z\);_r\[_i\]=\(uint32_t\)_v;\}\}"
    r"c->vreg\[\6\]\[0\]=0; c->vreg\[\6\]\[1\]=0; memcpy\(c->vreg\[\6\],_r,\3\); \}"
)

# Vector FMUL .2S (4S is already handled by a64_lift.py): arm64_to_c.h:4855 after outline_fpx
VFPX_MUL2 = re.compile(
    r"\{uint32_t _n\[2\],_m\[2\],_d\[2\];memcpy\(_n,c->vreg\[(\d+)\],8\);memcpy\(_m,c->vreg\[(\d+)\],8\);"
    r"for\(unsigned _j=0;_j<2;\+\+_j\)\{uint64_t _a=_n\[_j\],_b=_m\[_j\],_z=\(_a\^_b\)&0x80000000ULL,_v;"
    r"\s*_v=a64_fpx_mul32_fma32\(c,_a,_b,_z\);"
    r"\s*_d\[_j\]=\(uint32_t\)_v;\}memcpy\(c->vreg\[(\d+)\],_d,8\);"
    r"\s*c->vreg\[\3\]\[1\]=0;\s*\}"
)

# By-element FMUL .2S (4S is handled by fastvec.py): arm64_to_c.h:4422 after outline_fpx
VFPX_MUL2_ELEM = re.compile(
    r"\{ uint32_t _a\[2\],_r\[2\],_m; memcpy\(_a,c->vreg\[(\d+)\],8\); "
    r"memcpy\(&_m,\(const uint8_t\*\)c->vreg\[(\d+)\]\+(\d+),4\); memcpy\(_r,c->vreg\[(\d+)\],8\);"
    r"for\(int _i=0;_i<2;\+\+_i\)\{uint64_t _n=_a\[_i\],_z0=_r\[_i\];\{uint64_t _a=_n,_b=_m,_z=_z0,_v;"
    r"_z=\(_a\^_b\)&0x80000000ULL;_v=a64_fpx_mul32_fma32\(c,_a,_b,_z\);_r\[_i\]=\(uint32_t\)_v;\}\}"
    r"c->vreg\[\4\]\[0\]=0; c->vreg\[\4\]\[1\]=0; memcpy\(c->vreg\[\4\],_r,8\); \}"
)

# Single-lane EmitFPMinMax body (float32): arm64_to_c.h:972
def _minmax_lane_rx(a_expr, b_expr, dst_stmt):
    return (
        r"\s*\{ uint64_t _a=" + a_expr + r",_b=" + b_expr + r",_v; "
        r"const uint64_t _sign=0x80000000ULL,_exp=0x7f800000ULL,_frac=0x7fffffULL,_quiet=0x400000ULL;\s*"
        r"if\(c->fpcr & \(1ULL<<24\)\) \{ if\(!\(_a&_exp\)&&\(_a&_frac\)\) \{ _a&=_sign; c->fpsr\|=128; \} "
        r"if\(!\(_b&_exp\)&&\(_b&_frac\)\) \{ _b&=_sign; c->fpsr\|=128; \} \}\s*"
        r"\{ int _an=\(_a&_exp\)==_exp&&\(_a&_frac\), _bn=\(_b&_exp\)==_exp&&\(_b&_frac\); "
        r"int _as=_an&&!\(_a&_quiet\),_bs=_bn&&!\(_b&_quiet\); "
        r"if\(_as\|\|_bs\) \{ c->fpsr\|=1; _v=\(_as\?_a:_b\)\|_quiet; \}\s*"
        r"(else if\(_an&&!_bn\) _v=_b; else if\(_bn&&!_an\) _v=_a;\s*)?"
        r"else if\(_an\|\|_bn\) _v=\(_an\?_a:_b\)\|_quiet; "
        r"else if\(!\(\(_a\|_b\)&~_sign\)\) _v=\((_a&_b|_a\|_b)\); "
        r"else \{ int _less=\(\(_a\^_b\)&_sign\)\?!!\(_a&_sign\): \(\(_a&_sign\)\?_a>_b:_a<_b\); "
        r"_v=\((_less\?_b:_a|_less\?_a:_b)\); \}\s*"
        r"if\(\(c->fpcr&\(1ULL<<25\)\)&&\(\(_v&_exp\)==_exp\)&&\(_v&_frac\)\) \{ _v=_exp\|_quiet; \} "
        + dst_stmt + r" \} \}"
    )

VFPX_MINMAX_S = re.compile(
    r"\{ uint64_t _n=0,_m=0,_r; memcpy\(&_n,c->vreg\[(\d+)\],4\); memcpy\(&_m,c->vreg\[(\d+)\],4\);"
    + _minmax_lane_rx(r"_n", r"_m", r"_r=_v;")
    + r"\s*c->vreg\[(\d+)\]\[0\]=_r; c->vreg\[\6\]\[1\]=0; \}"
)

VFPX_MINMAX_2S = re.compile(
    r"\{ uint32_t _n\[4\],_m\[4\],_r\[4\]=\{0\}; memcpy\(_n,c->vreg\[(\d+)\],16\); memcpy\(_m,c->vreg\[(\d+)\],16\);"
    + _minmax_lane_rx(r"_n\[0\]", r"_m\[0\]", r"_r\[0\]=\(uint32_t\)_v;")
    + _minmax_lane_rx(r"_n\[1\]", r"_m\[1\]", r"_r\[1\]=\(uint32_t\)_v;")
    + r"\s*memcpy\(c->vreg\[(\d+)\],_r,16\); \}"
)

VFPX_MINMAX_4S = re.compile(
    r"\{ uint32_t _n\[4\],_m\[4\],_r\[4\]=\{0\}; memcpy\(_n,c->vreg\[(\d+)\],16\); memcpy\(_m,c->vreg\[(\d+)\],16\);"
    + _minmax_lane_rx(r"_n\[0\]", r"_m\[0\]", r"_r\[0\]=\(uint32_t\)_v;")
    + _minmax_lane_rx(r"_n\[1\]", r"_m\[1\]", r"_r\[1\]=\(uint32_t\)_v;")
    + _minmax_lane_rx(r"_n\[2\]", r"_m\[2\]", r"_r\[2\]=\(uint32_t\)_v;")
    + _minmax_lane_rx(r"_n\[3\]", r"_m\[3\]", r"_r\[3\]=\(uint32_t\)_v;")
    + r"\s*memcpy\(c->vreg\[(\d+)\],_r,16\); \}"
)

# ---- post-widen_vstores patterns (run inside op_text) ----

# Dead 8-byte zero store right before a full 16-byte vector write to the same register
DEAD_VSET64_BEFORE_16 = re.compile(r"a64_vset64\(c->vreg\[(\d+)\],0\);\s*a64_vst16\(c->vreg\[\1\],")

# 128-bit bitwise logicals (after widen_vstores): AND, BIC, ORR (including MOV), ORN, EOR
VLOG16 = re.compile(
    r"\{\s*a64_vset128\(c->vreg\[(\d+)\],"
    r"c->vreg\[(\d+)\]\[0\](&~|\|~|&|\||\^)c->vreg\[(\d+)\]\[0\],"
    r"c->vreg\[\2\]\[1\]\3c->vreg\[\4\]\[1\]\);\s*\}"
)
VLOG_OP = {"&": "vand16", "&~": "vbic16", "|": "vorr16", "|~": "vorn16", "^": "veor16"}

# 128-bit BSL / BIT / BIF (after widen_vstores)
VBSL16 = re.compile(
    r"\{\s*a64_vset128\(c->vreg\[(\d+)\],"
    r"\(c->vreg\[\1\]\[0\] & c->vreg\[(\d+)\]\[0\]\) \| \(~c->vreg\[\1\]\[0\] & c->vreg\[(\d+)\]\[0\]\),"
    r"\(c->vreg\[\1\]\[1\] & c->vreg\[\2\]\[1\]\) \| \(~c->vreg\[\1\]\[1\] & c->vreg\[\3\]\[1\]\)\);\s*\}"
)
VBIT16 = re.compile(
    r"\{\s*a64_vset128\(c->vreg\[(\d+)\],"
    r"\(c->vreg\[\1\]\[0\] & ~c->vreg\[(\d+)\]\[0\]\) \| \(c->vreg\[(\d+)\]\[0\] & c->vreg\[\2\]\[0\]\),"
    r"\(c->vreg\[\1\]\[1\] & ~c->vreg\[\2\]\[1\]\) \| \(c->vreg\[\3\]\[1\] & c->vreg\[\2\]\[1\]\)\);\s*\}"
)
VBIF16 = re.compile(
    r"\{\s*a64_vset128\(c->vreg\[(\d+)\],"
    r"\(c->vreg\[\1\]\[0\] & c->vreg\[(\d+)\]\[0\]\) \| \(c->vreg\[(\d+)\]\[0\] & ~c->vreg\[\2\]\[0\]\),"
    r"\(c->vreg\[\1\]\[1\] & c->vreg\[\2\]\[1\]\) \| \(c->vreg\[\3\]\[1\] & ~c->vreg\[\2\]\[1\]\)\);\s*\}"
)

# 128-bit MOVI / MVNI / FMOV vector immediate (after widen_vstores)
VMOVI16 = re.compile(r"(?<![A-Za-z0-9_])a64_vset128\(c->vreg\[(\d+)\],(0x[0-9a-fA-F]+ULL),\2\);")

# DUP from GPR: { uint64_t _e=EXPR; uint8_t _d[16]; memset(_d,0,16); for(int _i=0;_i<LANES;_i++) memcpy(_d+_i*ESZ,&_e,ESZ); a64_vst16(c->vreg[RD],_d); }
VDUP_GPR = re.compile(
    r"\{ uint64_t _e=([^;]+); uint8_t _d\[16\]; memset\(_d,0,16\); "
    r"for\(int _i=0;_i<(\d+);_i\+\+\) memcpy\(_d\+_i\*(1|2|4|8),&_e,\3\); "
    r"a64_vst16\(c->vreg\[(\d+)\],_d\); \}"
)

# UMOV / SMOV
VUMOV = re.compile(
    r"\{ uint8_t _s\[16\]; memcpy\(_s,c->vreg\[(\d+)\],16\); uint64_t _e=0; "
    r"memcpy\(&_e,_s\+(\d+),(1|2|4|8)\); c->x\[(\d+)\]=_e; \}"
)
VSMOV = re.compile(
    r"\{ uint8_t _s\[16\]; memcpy\(_s,c->vreg\[(\d+)\],16\); uint64_t _e=0; "
    r"memcpy\(&_e,_s\+(\d+),(1|2|4)\); "
    r"uint64_t _r=\(uint64_t\)\(int64_t\)\((int8_t|int16_t|int32_t)\)_e; (_r &= 0xFFFFFFFFULL; )?c->x\[(\d+)\]=_r; \}"
)

# INS (general & element)
VINS_GPR = re.compile(
    r"\{ uint8_t _d\[16\]; memcpy\(_d,c->vreg\[(\d+)\],16\); uint64_t _e=([^;]+); "
    r"memcpy\(_d\+(\d+),&_e,(1|2|4|8)\); a64_vst16\(c->vreg\[\1\],_d\); \}"
)
VINS_ELEM = re.compile(
    r"\{ uint8_t _s\[16\],_d\[16\]; memcpy\(_s,c->vreg\[(\d+)\],16\); memcpy\(_d,c->vreg\[(\d+)\],16\); "
    r"memcpy\(_d\+(\d+),_s\+(\d+),(1|2|4|8)\); a64_vst16\(c->vreg\[\2\],_d\); \}"
)

# ZIP1/2, UZP1/2, TRN1/2 (8B -> a64_vset_lo(...,8), 16B -> a64_vst16(...))
VPERM = re.compile(
    r"\{ uint(8|16|32|64)_t _a\[(\d+)\],_b\[\2\],_r\[\2\]; "
    r"memcpy\(_a,c->vreg\[(\d+)\],(8|16)\); memcpy\(_b,c->vreg\[(\d+)\],\4\); "
    r"for\(int _i=0;_i<(\d+);_i\+\+\)\{ ([^}]+) \} "
    r"(?:a64_vset64\(c->vreg\[(\d+)\],0\); )?"
    r"(?:a64_vst16\(c->vreg\[(\d+)\],_r\)|a64_vset_lo\(c->vreg\[(\d+)\],_r,8\)); \}"
)

# Whole-register LD1 (1-4 contiguous registers, 8B or 16B)
VLD1_BLOCK = re.compile(
    r"\{ uint64_t _a=([^;]+); uint64_t _v; ((?:_v=recomp_load(?:8|16|32|64)\(c,_a\+\d+\); "
    r"memcpy\(\(uint8_t\*\)c->vreg\[\d+\]\+\d+,&_v,(?:1|2|4|8)\); )+)"
    r"((?:c->vreg\[\d+\]\[1\]=0; )*)"
    r"(c->x\[\d+\]=_a\+[^;]+; )?\}"
)
VLD1_STEP = re.compile(
    r"_v=recomp_load(8|16|32|64)\(c,_a\+(\d+)\); memcpy\(\(uint8_t\*\)c->vreg\[(\d+)\]\+(\d+),&_v,(1|2|4|8)\); "
)

# Scalar CLZ, CLS, REV, REV32, REV16
SCLZ = re.compile(
    r"\{ uint64_t _v=([^;]+); int _n=0; while\(_n<(32|64) && !\(\(_v>>\(\2-1-_n\)\)&1ULL\)\) _n\+\+; c->x\[(\d+)\]=\(uint64_t\)_n; \}"
)
SCLS = re.compile(
    r"\{ uint64_t _v=([^;]+); int _n=0; while\(_n<(32|64)-1 && \(\(\(_v>>\(\2-1-_n\)\)&1ULL\)==\(\(_v>>\(\2-2-_n\)\)&1ULL\)\)\) _n\+\+; c->x\[(\d+)\]=\(uint64_t\)_n; \}"
)
SREV64 = re.compile(
    r"\{ uint64_t _v=([^,;]+), _r=0; for\(int _i=0;_i<8;_i\+\+\)\{ _r\|=\(\(_v>>\(_i\*8\)\)&0xFFULL\)<<\(\(7-_i\)\*8\); \} c->x\[(\d+)\]=_r; \}"
)
SREV32 = re.compile(
    r"\{ uint64_t _v=([^,;]+), _r=0; for\(int _i=0;_i<4;_i\+\+\)\{ _r\|=\(\(_v>>\(_i\*8\)\)&0xFFULL\)<<\(\(3-_i\)\*8\); \} c->x\[(\d+)\]=_r; \}"
)
SREV32_64 = re.compile(
    r"\{ uint64_t _v=([^,;]+), _r=0; for\(int _i=0;_i<8;_i\+\+\)\{ int _p=\(\(_i&4\)\|\(3-\(_i&3\)\)\)\*8; _r\|=\(\(_v>>\(_i\*8\)\)&0xFFULL\)<<_p; \} c->x\[(\d+)\]=_r; \}"
)
SREV16 = re.compile(
    r"\{ uint64_t _v=([^,;]+), _r=0; for\(int _i=0;_i<(32|64)/8;_i\+\+\)\{ int _p=\(_i\^1\)\*8; _r\|=\(\(_v>>\(_i\*8\)\)&0xFFULL\)<<_p; \} c->x\[(\d+)\]=_r; \}"
)


def _rewrite_minmax(m, lanes):
    rn, rm = m.group(1), m.group(2)
    is_nm = 1 if m.group(3) else 0
    is_min = 1 if m.group(4) == "_a|_b" else 0
    rd = m.group(m.lastindex)
    return "a64_vfpx_minmax32(c,c->vreg[%s],c->vreg[%s],c->vreg[%s],%d,%d,%d);" % (
        rd, rn, rm, is_min, is_nm, lanes)


def rewrite_vfpx(text):
    if os.environ.get("A64_NO_VECFP"):
        return text
    if "a64_fpx_fma32_fma32(" in text and not os.environ.get("A64_NO_VFPX"):
        text = VFPX_FMA.sub(
            lambda m: "a64_vfpx_fma32(c,c->vreg[%s],c->vreg[%s],c->vreg[%s],%d,%s);"
            % (m.group(5), m.group(2), m.group(4), 1 if m.group(6) else 0, m.group(1)),
            text,
        )
        text = VFPX_FMA_ELEM.sub(
            lambda m: "{ uint32_t _m; memcpy(&_m,(const uint8_t*)c->vreg[%s]+%s,4); "
            "a64_vfpx_fma32_elem(c,c->vreg[%s],c->vreg[%s],_m,%d,%s); }"
            % (m.group(4), m.group(5), m.group(6), m.group(2), 1 if m.group(7) else 0, m.group(1)),
            text,
        )
    if "a64_fpx_mul32_fma32(" in text and not os.environ.get("A64_NO_VFPX"):
        text = VFPX_MUL2.sub(
            lambda m: "a64_vfpx_mul32_2(c,c->vreg[%s],c->vreg[%s],c->vreg[%s]);"
            % (m.group(3), m.group(1), m.group(2)),
            text,
        )
        if not os.environ.get("A64_NO_VFPX_ELEM"):
            text = VFPX_MUL2_ELEM.sub(
                lambda m: "{ uint32_t _m; memcpy(&_m,(const uint8_t*)c->vreg[%s]+%s,4); "
                "a64_vfpx_mul32_elem2(c,c->vreg[%s],c->vreg[%s],_m); }"
                % (m.group(2), m.group(3), m.group(4), m.group(1)),
                text,
            )
    if "_quiet=0x400000ULL" in text:
        text = VFPX_MINMAX_4S.sub(lambda m: _rewrite_minmax(m, 4), text)
        text = VFPX_MINMAX_2S.sub(lambda m: _rewrite_minmax(m, 2), text)
        text = VFPX_MINMAX_S.sub(lambda m: _rewrite_minmax(m, 1), text)
    return text


def _rewrite_ld1(m):
    base, body, clears, post = m.groups()
    steps = list(VLD1_STEP.finditer(body))
    if not steps or sum(len(s.group(0)) for s in steps) != len(body):
        return m.group(0)
    esz = int(steps[0].group(5))
    total = len(steps) * esz
    # Must be 1-4 whole 8B or 16B contiguous registers (non-interleaved LD1)
    bytes_per_reg = 8 if clears else 16
    if total % bytes_per_reg != 0:
        return m.group(0)
    regs = total // bytes_per_reg
    if regs not in (1, 2, 3, 4):
        return m.group(0)
    lanes = bytes_per_reg // esz
    rt0 = int(steps[0].group(3))
    for k, s in enumerate(steps):
        if (int(s.group(5)) != esz or int(s.group(2)) != k * esz
                or int(s.group(3)) != ((rt0 + k // lanes) & 31)
                or int(s.group(4)) != (k % lanes) * esz):
            return m.group(0)
    fn = "a64_vld16" if bytes_per_reg == 16 else "a64_vld8"
    loads = " ".join("%s(c->vreg[%d],_a+%d);" % (fn, (rt0 + r) & 31, r * bytes_per_reg) for r in range(regs))
    return "{ uint64_t _a=%s; %s %s}" % (base, loads, post or "")


def _rewrite_perm(m):
    ebits, lanes_s, rn, vbytes_s, rm, half_s, body, rd0, rd16, rd8 = m.groups()
    rd = rd16 or rd8
    if rd0 and rd0 != rd:
        return m.group(0)
    esz = int(ebits) // 8
    vbytes = int(vbytes_s)
    lanes = int(lanes_s)
    half = int(half_s)
    if lanes * esz != vbytes or half * 2 != lanes:
        return m.group(0)
    q = 1 if vbytes == 16 else 0
    body = body.strip()
    if body == "_r[2*_i]=_a[0+_i]; _r[2*_i+1]=_b[0+_i];":
        op = "vzip1"
    elif body == "_r[2*_i]=_a[%d+_i]; _r[2*_i+1]=_b[%d+_i];" % (half, half):
        op = "vzip2"
    elif body == "_r[_i]=_a[2*_i+0]; _r[%d+_i]=_b[2*_i+0];" % half:
        op = "vuzp1"
    elif body == "_r[_i]=_a[2*_i+1]; _r[%d+_i]=_b[2*_i+1];" % half:
        op = "vuzp2"
    elif body == "_r[2*_i]=_a[2*_i+0]; _r[2*_i+1]=_b[2*_i+0];":
        op = "vtrn1"
    elif body == "_r[2*_i]=_a[2*_i+1]; _r[2*_i+1]=_b[2*_i+1];":
        op = "vtrn2"
    else:
        return m.group(0)
    return "a64_%s(c->vreg[%s],c->vreg[%s],c->vreg[%s],%d,%d);" % (op, rd, rn, rm, esz, q)


def rewrite_ops(text):
    if os.environ.get("A64_NO_VECFP"):
        return text
    if "c->vreg" in text:
        text = DEAD_VSET64_BEFORE_16.sub(r"a64_vst16(c->vreg[\1],", text)
        if "a64_vset128(" in text:
            def vlog(m):
                rd, rn, op, rm = m.groups()
                if op == "|" and rn == rm:
                    return "{ a64_vmov16(c->vreg[%s],c->vreg[%s]); }" % (rd, rn)
                return "{ a64_%s(c->vreg[%s],c->vreg[%s],c->vreg[%s]); }" % (VLOG_OP[op], rd, rn, rm)
            text = VLOG16.sub(vlog, text)
            text = VBSL16.sub(r"{ a64_vbsl16(c->vreg[\1],c->vreg[\2],c->vreg[\3]); }", text)
            text = VBIT16.sub(r"{ a64_vbit16(c->vreg[\1],c->vreg[\3],c->vreg[\2]); }", text)
            text = VBIF16.sub(r"{ a64_vbif16(c->vreg[\1],c->vreg[\3],c->vreg[\2]); }", text)
            text = VMOVI16.sub(r"a64_vmovi16(c->vreg[\1],\2);", text)
        if "recomp_load" in text and "memcpy((uint8_t*)c->vreg[" in text:
            text = VLD1_BLOCK.sub(_rewrite_ld1, text)
        if "memset(_d,0,16)" in text:
            def dup_gpr(m):
                expr, n, w, rd = m.groups()
                tot = int(n) * int(w)
                if tot not in (8, 16):
                    return m.group(0)
                return "{ a64_vdup_gpr(c->vreg[%s],%s,%s,%d); }" % (rd, expr, w, tot == 16)
            text = VDUP_GPR.sub(dup_gpr, text)
        if "uint8_t _s[16]" in text or "uint8_t _d[16]" in text:
            text = VUMOV.sub(r"{ c->x[\4]=a64_vumov(c->vreg[\1],\2,\3); }", text)
            text = VSMOV.sub(
                lambda m: "{ c->x[%s]=a64_vsmov(c->vreg[%s],%s,%s,%d); }"
                % (m.group(6), m.group(1), m.group(2), m.group(3), 0 if m.group(5) else 1),
                text,
            )
            text = VINS_GPR.sub(r"{ a64_vins_gpr(c->vreg[\1],(\2),\3,\4); }", text)
            text = VINS_ELEM.sub(r"{ a64_vins_elem(c->vreg[\2],c->vreg[\1],\3,\4,\5); }", text)
        if "_a[" in text and "_b[" in text:
            text = VPERM.sub(_rewrite_perm, text)
    if "while(_n<" in text:
        text = SCLZ.sub(
            lambda m: "{ uint64_t _v=%s; c->x[%s]=(uint64_t)(_v ? %s : %s); }"
            % (m.group(1), m.group(3),
               "__builtin_clzll(_v)" if m.group(2) == "64" else "__builtin_clz((uint32_t)_v)",
               m.group(2)),
            text,
        )
        text = SCLS.sub(
            lambda m: "{ uint64_t _v=%s; uint64_t _x=%s; c->x[%s]=(uint64_t)(_x ? %s : %d); }"
            % (m.group(1),
               "_v ^ (uint64_t)((int64_t)_v >> 63)" if m.group(2) == "64"
               else "((uint32_t)_v ^ (uint32_t)((int32_t)(uint32_t)_v >> 31))",
               m.group(3),
               "__builtin_clzll(_x) - 1" if m.group(2) == "64" else "__builtin_clz((uint32_t)_x) - 1",
               int(m.group(2)) - 1),
            text,
        )
    if "_r|=" in text and "0xFFULL" in text:
        text = SREV64.sub(r"{ uint64_t _v=\1; c->x[\2]=__builtin_bswap64(_v); }", text)
        text = SREV32.sub(r"{ uint64_t _v=\1; c->x[\2]=(uint64_t)__builtin_bswap32((uint32_t)_v); }", text)
        text = SREV32_64.sub(
            r"{ uint64_t _v=\1; c->x[\2]=(uint64_t)__builtin_bswap32((uint32_t)_v) | "
            r"((uint64_t)__builtin_bswap32((uint32_t)(_v >> 32)) << 32); }",
            text,
        )
        text = SREV16.sub(
            lambda m: "{ uint64_t _v=%s; c->x[%s]=%s; }"
            % (m.group(1), m.group(3),
               "(((_v & 0x00FF00FF00FF00FFULL) << 8) | ((_v >> 8) & 0x00FF00FF00FF00FFULL))"
               if m.group(2) == "64"
               else "(uint64_t)((((uint32_t)_v & 0x00FF00FFu) << 8) | (((uint32_t)_v >> 8) & 0x00FF00FFu))"),
            text,
        )
    return text


VECFP_PURE_HEADER = r"""
/* ---- (hookshot) XMM-domain vector logicals, moves, shuffles and FMAX/FMIN (nx2/vecfp.py) ---- */
#if defined(__SSSE3__)
#include <tmmintrin.h>
#endif
#if defined(__FMA__)
#include <immintrin.h>
#endif
#if RECOMP_FPX_HOST == 2
static inline __attribute__((always_inline)) void a64_vld8(uint64_t *d, uint64_t a) {
    __m128i x = _mm_loadl_epi64((const __m128i *)A64_PTR(a));
    A64_OPAQUE(x);
    _mm_storeu_si128((__m128i *)d, x);
}
static inline __attribute__((always_inline)) void a64_vmov16(uint64_t *d, const uint64_t *n) {
    __m128i r = _mm_loadu_si128((const __m128i *)n);
    A64_OPAQUE(r);
    _mm_storeu_si128((__m128i *)d, r);
}
static inline __attribute__((always_inline)) void a64_vand16(uint64_t *d, const uint64_t *n, const uint64_t *m) {
    __m128i r = _mm_and_si128(_mm_loadu_si128((const __m128i *)n), _mm_loadu_si128((const __m128i *)m));
    A64_OPAQUE(r);
    _mm_storeu_si128((__m128i *)d, r);
}
static inline __attribute__((always_inline)) void a64_vbic16(uint64_t *d, const uint64_t *n, const uint64_t *m) {
    __m128i r = _mm_andnot_si128(_mm_loadu_si128((const __m128i *)m), _mm_loadu_si128((const __m128i *)n));
    A64_OPAQUE(r);
    _mm_storeu_si128((__m128i *)d, r);
}
static inline __attribute__((always_inline)) void a64_vorr16(uint64_t *d, const uint64_t *n, const uint64_t *m) {
    __m128i r = _mm_or_si128(_mm_loadu_si128((const __m128i *)n), _mm_loadu_si128((const __m128i *)m));
    A64_OPAQUE(r);
    _mm_storeu_si128((__m128i *)d, r);
}
static inline __attribute__((always_inline)) void a64_vorn16(uint64_t *d, const uint64_t *n, const uint64_t *m) {
    __m128i r = _mm_or_si128(_mm_loadu_si128((const __m128i *)n),
                             _mm_xor_si128(_mm_loadu_si128((const __m128i *)m), _mm_set1_epi32(-1)));
    A64_OPAQUE(r);
    _mm_storeu_si128((__m128i *)d, r);
}
static inline __attribute__((always_inline)) void a64_veor16(uint64_t *d, const uint64_t *n, const uint64_t *m) {
    __m128i r = _mm_xor_si128(_mm_loadu_si128((const __m128i *)n), _mm_loadu_si128((const __m128i *)m));
    A64_OPAQUE(r);
    _mm_storeu_si128((__m128i *)d, r);
}
static inline __attribute__((always_inline)) void a64_vbsl16(uint64_t *d, const uint64_t *n, const uint64_t *m) {
    __m128i mask = _mm_loadu_si128((const __m128i *)d);
    __m128i r = _mm_or_si128(_mm_and_si128(mask, _mm_loadu_si128((const __m128i *)n)),
                             _mm_andnot_si128(mask, _mm_loadu_si128((const __m128i *)m)));
    A64_OPAQUE(r);
    _mm_storeu_si128((__m128i *)d, r);
}
static inline __attribute__((always_inline)) void a64_vbit16(uint64_t *d, const uint64_t *n, const uint64_t *m) {
    __m128i mask = _mm_loadu_si128((const __m128i *)m);
    __m128i r = _mm_or_si128(_mm_and_si128(mask, _mm_loadu_si128((const __m128i *)n)),
                             _mm_andnot_si128(mask, _mm_loadu_si128((const __m128i *)d)));
    A64_OPAQUE(r);
    _mm_storeu_si128((__m128i *)d, r);
}
static inline __attribute__((always_inline)) void a64_vbif16(uint64_t *d, const uint64_t *n, const uint64_t *m) {
    __m128i mask = _mm_loadu_si128((const __m128i *)m);
    __m128i r = _mm_or_si128(_mm_and_si128(mask, _mm_loadu_si128((const __m128i *)d)),
                             _mm_andnot_si128(mask, _mm_loadu_si128((const __m128i *)n)));
    A64_OPAQUE(r);
    _mm_storeu_si128((__m128i *)d, r);
}
static inline __attribute__((always_inline)) void a64_vmovi16(uint64_t *d, uint64_t imm) {
    __m128i r = _mm_set1_epi64x((long long)imm);
    A64_OPAQUE(r);
    _mm_storeu_si128((__m128i *)d, r);
}
static inline __attribute__((always_inline)) void a64_vdup_gpr(uint64_t *d, uint64_t e, int w, int q) {
    __m128i r = w == 1 ? _mm_set1_epi8((char)e) : w == 2 ? _mm_set1_epi16((short)e)
              : w == 4 ? _mm_set1_epi32((int)e) : _mm_set1_epi64x((long long)e);
    if (!q) r = _mm_move_epi64(r);
    A64_OPAQUE(r);
    _mm_storeu_si128((__m128i *)d, r);
}
#else
static inline void a64_vld8(uint64_t *d, uint64_t a) { uint64_t v; memcpy(&v, A64_PTR(a), 8); d[0] = v; d[1] = 0; }
static inline void a64_vmov16(uint64_t *d, const uint64_t *n) { memcpy(d, n, 16); }
static inline void a64_vand16(uint64_t *d, const uint64_t *n, const uint64_t *m) { d[0] = n[0] & m[0]; d[1] = n[1] & m[1]; }
static inline void a64_vbic16(uint64_t *d, const uint64_t *n, const uint64_t *m) { d[0] = n[0] & ~m[0]; d[1] = n[1] & ~m[1]; }
static inline void a64_vorr16(uint64_t *d, const uint64_t *n, const uint64_t *m) { d[0] = n[0] | m[0]; d[1] = n[1] | m[1]; }
static inline void a64_vorn16(uint64_t *d, const uint64_t *n, const uint64_t *m) { d[0] = n[0] | ~m[0]; d[1] = n[1] | ~m[1]; }
static inline void a64_veor16(uint64_t *d, const uint64_t *n, const uint64_t *m) { d[0] = n[0] ^ m[0]; d[1] = n[1] ^ m[1]; }
static inline void a64_vbsl16(uint64_t *d, const uint64_t *n, const uint64_t *m) {
    d[0] = (d[0] & n[0]) | (~d[0] & m[0]); d[1] = (d[1] & n[1]) | (~d[1] & m[1]);
}
static inline void a64_vbit16(uint64_t *d, const uint64_t *n, const uint64_t *m) {
    d[0] = (d[0] & ~m[0]) | (n[0] & m[0]); d[1] = (d[1] & ~m[1]) | (n[1] & m[1]);
}
static inline void a64_vbif16(uint64_t *d, const uint64_t *n, const uint64_t *m) {
    d[0] = (d[0] & m[0]) | (n[0] & ~m[0]); d[1] = (d[1] & m[1]) | (n[1] & ~m[1]);
}
static inline void a64_vmovi16(uint64_t *d, uint64_t imm) { d[0] = imm; d[1] = imm; }
static inline void a64_vdup_gpr(uint64_t *d, uint64_t e, int w, int q) {
    uint8_t r[16] = {0};
    for (int i = 0; i < (q ? 16 : 8) / w; i++) memcpy(r + i * w, &e, w);
    memcpy(d, r, 16);
}
#endif
static inline __attribute__((always_inline)) uint64_t a64_vumov(const uint64_t *s, int off, int w) {
    uint64_t e = 0;
    memcpy(&e, (const uint8_t *)s + off, (size_t)w);
    return e;
}
static inline __attribute__((always_inline)) uint64_t a64_vsmov(const uint64_t *s, int off, int w, int q64) {
    int64_t r;
    if (w == 1) { int8_t v; memcpy(&v, (const uint8_t *)s + off, 1); r = v; }
    else if (w == 2) { int16_t v; memcpy(&v, (const uint8_t *)s + off, 2); r = v; }
    else { int32_t v; memcpy(&v, (const uint8_t *)s + off, 4); r = v; }
    return q64 ? (uint64_t)r : (uint64_t)(uint32_t)r;
}
static inline __attribute__((always_inline)) void a64_vins_gpr(uint64_t *d, uint64_t e, int off, int w) {
#if RECOMP_FPX_HOST == 2
    __m128i v = _mm_loadu_si128((const __m128i *)d);
    uint8_t tmp[16];
    _mm_storeu_si128((__m128i *)tmp, v);
    memcpy(tmp + off, &e, (size_t)w);
    __m128i r = _mm_loadu_si128((const __m128i *)tmp);
    A64_OPAQUE(r);
    _mm_storeu_si128((__m128i *)d, r);
#else
    memcpy((uint8_t *)d + off, &e, (size_t)w);
#endif
}
static inline __attribute__((always_inline)) void a64_vins_elem(uint64_t *d, const uint64_t *s, int doff, int soff, int w) {
    uint64_t e = 0;
    memcpy(&e, (const uint8_t *)s + soff, (size_t)w);
    a64_vins_gpr(d, e, doff, w);
}
static inline __attribute__((always_inline)) void a64_vzip1(uint64_t *d, const uint64_t *n, const uint64_t *m, int w, int q) {
#if RECOMP_FPX_HOST == 2
    __m128i a = _mm_loadu_si128((const __m128i *)n), b = _mm_loadu_si128((const __m128i *)m);
    __m128i r = w == 1 ? _mm_unpacklo_epi8(a, b) : w == 2 ? _mm_unpacklo_epi16(a, b)
              : w == 4 ? _mm_unpacklo_epi32(a, b) : _mm_unpacklo_epi64(a, b);
    if (!q) r = _mm_move_epi64(r);
    A64_OPAQUE(r);
    _mm_storeu_si128((__m128i *)d, r);
#else
    uint8_t a[16], b[16], r[16] = {0}; int half = (q ? 16 : 8) / (2 * w);
    memcpy(a, n, 16); memcpy(b, m, 16);
    for (int i = 0; i < half; i++) { memcpy(r + 2 * i * w, a + i * w, (size_t)w); memcpy(r + (2 * i + 1) * w, b + i * w, (size_t)w); }
    memcpy(d, r, 16);
#endif
}
static inline __attribute__((always_inline)) void a64_vzip2(uint64_t *d, const uint64_t *n, const uint64_t *m, int w, int q) {
#if RECOMP_FPX_HOST == 2
    __m128i a = _mm_loadu_si128((const __m128i *)n), b = _mm_loadu_si128((const __m128i *)m), r;
    if (q) {
        r = w == 1 ? _mm_unpackhi_epi8(a, b) : w == 2 ? _mm_unpackhi_epi16(a, b)
          : w == 4 ? _mm_unpackhi_epi32(a, b) : _mm_unpackhi_epi64(a, b);
    } else {
        a = _mm_srli_si128(a, 4); b = _mm_srli_si128(b, 4);
        r = w == 1 ? _mm_unpacklo_epi8(a, b) : w == 2 ? _mm_unpacklo_epi16(a, b) : _mm_unpacklo_epi32(a, b);
        r = _mm_move_epi64(r);
    }
    A64_OPAQUE(r);
    _mm_storeu_si128((__m128i *)d, r);
#else
    uint8_t a[16], b[16], r[16] = {0}; int half = (q ? 16 : 8) / (2 * w);
    memcpy(a, n, 16); memcpy(b, m, 16);
    for (int i = 0; i < half; i++) { memcpy(r + 2 * i * w, a + (half + i) * w, (size_t)w); memcpy(r + (2 * i + 1) * w, b + (half + i) * w, (size_t)w); }
    memcpy(d, r, 16);
#endif
}
static inline __attribute__((always_inline)) void a64_vuzp_impl_(uint64_t *d, const uint64_t *n, const uint64_t *m, int w, int q, int odd) {
#if defined(__SSSE3__) && RECOMP_FPX_HOST == 2
    __m128i a = _mm_loadu_si128((const __m128i *)n), b = _mm_loadu_si128((const __m128i *)m), mask;
    if (w == 1) mask = odd ? _mm_setr_epi8(1,3,5,7,9,11,13,15,-1,-1,-1,-1,-1,-1,-1,-1) : _mm_setr_epi8(0,2,4,6,8,10,12,14,-1,-1,-1,-1,-1,-1,-1,-1);
    else if (w == 2) mask = odd ? _mm_setr_epi8(2,3,6,7,10,11,14,15,-1,-1,-1,-1,-1,-1,-1,-1) : _mm_setr_epi8(0,1,4,5,8,9,12,13,-1,-1,-1,-1,-1,-1,-1,-1);
    else if (w == 4) mask = odd ? _mm_setr_epi8(4,5,6,7,12,13,14,15,-1,-1,-1,-1,-1,-1,-1,-1) : _mm_setr_epi8(0,1,2,3,8,9,10,11,-1,-1,-1,-1,-1,-1,-1,-1);
    else { __m128i r = odd ? _mm_unpackhi_epi64(a, b) : _mm_unpacklo_epi64(a, b); A64_OPAQUE(r); _mm_storeu_si128((__m128i *)d, r); return; }
    __m128i pa = _mm_shuffle_epi8(a, mask), pb = _mm_shuffle_epi8(b, mask);
    __m128i r = q ? _mm_unpacklo_epi64(pa, pb) : _mm_move_epi64(_mm_unpacklo_epi32(pa, pb));
    A64_OPAQUE(r);
    _mm_storeu_si128((__m128i *)d, r);
#else
    uint8_t a[16], b[16], r[16] = {0}; int half = (q ? 16 : 8) / (2 * w);
    memcpy(a, n, 16); memcpy(b, m, 16);
    for (int i = 0; i < half; i++) { memcpy(r + i * w, a + (2 * i + odd) * w, (size_t)w); memcpy(r + (half + i) * w, b + (2 * i + odd) * w, (size_t)w); }
    memcpy(d, r, 16);
#endif
}
static inline __attribute__((always_inline)) void a64_vuzp1(uint64_t *d, const uint64_t *n, const uint64_t *m, int w, int q) { a64_vuzp_impl_(d, n, m, w, q, 0); }
static inline __attribute__((always_inline)) void a64_vuzp2(uint64_t *d, const uint64_t *n, const uint64_t *m, int w, int q) { a64_vuzp_impl_(d, n, m, w, q, 1); }
static inline __attribute__((always_inline)) void a64_vtrn_impl_(uint64_t *d, const uint64_t *n, const uint64_t *m, int w, int q, int odd) {
#if defined(__SSSE3__) && RECOMP_FPX_HOST == 2
    __m128i a = _mm_loadu_si128((const __m128i *)n), b = _mm_loadu_si128((const __m128i *)m), ma, mb;
    if (w == 1) {
        ma = odd ? _mm_setr_epi8(1,-1,3,-1,5,-1,7,-1,9,-1,11,-1,13,-1,15,-1) : _mm_setr_epi8(0,-1,2,-1,4,-1,6,-1,8,-1,10,-1,12,-1,14,-1);
        mb = odd ? _mm_setr_epi8(-1,1,-1,3,-1,5,-1,7,-1,9,-1,11,-1,13,-1,15) : _mm_setr_epi8(-1,0,-1,2,-1,4,-1,6,-1,8,-1,10,-1,12,-1,14);
    } else if (w == 2) {
        ma = odd ? _mm_setr_epi8(2,3,-1,-1,6,7,-1,-1,10,11,-1,-1,14,15,-1,-1) : _mm_setr_epi8(0,1,-1,-1,4,5,-1,-1,8,9,-1,-1,12,13,-1,-1);
        mb = odd ? _mm_setr_epi8(-1,-1,2,3,-1,-1,6,7,-1,-1,10,11,-1,-1,14,15) : _mm_setr_epi8(-1,-1,0,1,-1,-1,4,5,-1,-1,8,9,-1,-1,12,13);
    } else if (w == 4) {
        ma = odd ? _mm_setr_epi8(4,5,6,7,-1,-1,-1,-1,12,13,14,15,-1,-1,-1,-1) : _mm_setr_epi8(0,1,2,3,-1,-1,-1,-1,8,9,10,11,-1,-1,-1,-1);
        mb = odd ? _mm_setr_epi8(-1,-1,-1,-1,4,5,6,7,-1,-1,-1,-1,12,13,14,15) : _mm_setr_epi8(-1,-1,-1,-1,0,1,2,3,-1,-1,-1,-1,8,9,10,11);
    } else {
        __m128i r = odd ? _mm_unpackhi_epi64(a, b) : _mm_unpacklo_epi64(a, b);
        A64_OPAQUE(r); _mm_storeu_si128((__m128i *)d, r); return;
    }
    __m128i r = _mm_or_si128(_mm_shuffle_epi8(a, ma), _mm_shuffle_epi8(b, mb));
    if (!q) r = _mm_move_epi64(r);
    A64_OPAQUE(r);
    _mm_storeu_si128((__m128i *)d, r);
#else
    uint8_t a[16], b[16], r[16] = {0}; int half = (q ? 16 : 8) / (2 * w);
    memcpy(a, n, 16); memcpy(b, m, 16);
    for (int i = 0; i < half; i++) { memcpy(r + 2 * i * w, a + (2 * i + odd) * w, (size_t)w); memcpy(r + (2 * i + 1) * w, b + (2 * i + odd) * w, (size_t)w); }
    memcpy(d, r, 16);
#endif
}
static inline __attribute__((always_inline)) void a64_vtrn1(uint64_t *d, const uint64_t *n, const uint64_t *m, int w, int q) { a64_vtrn_impl_(d, n, m, w, q, 0); }
static inline __attribute__((always_inline)) void a64_vtrn2(uint64_t *d, const uint64_t *n, const uint64_t *m, int w, int q) { a64_vtrn_impl_(d, n, m, w, q, 1); }

/* Bit-exact scalar/vector FMAX / FMIN / FMAXNM / FMINNM (binary32, 1/2/4 lanes) */
static __attribute__((noinline, cold)) void a64_vfpx_minmax32_slow(Ctx *c, uint64_t *d, const uint64_t *n, const uint64_t *m,
                                                                   int is_min, int is_nm, int k) {
    uint32_t na[4], ma[4], ra[4] = {0};
    memcpy(na, n, 16); memcpy(ma, m, 16);
    for (int j = 0; j < k; j++) {
        uint64_t a = na[j], b = ma[j], v;
        const uint64_t sign = 0x80000000ULL, exp = 0x7f800000ULL, frac = 0x7fffffULL, quiet = 0x400000ULL;
        if (c->fpcr & (1ULL << 24)) {
            if (!(a & exp) && (a & frac)) { a &= sign; c->fpsr |= 128; }
            if (!(b & exp) && (b & frac)) { b &= sign; c->fpsr |= 128; }
        }
        int an = (a & exp) == exp && (a & frac), bn = (b & exp) == exp && (b & frac);
        int as = an && !(a & quiet), bs = bn && !(b & quiet);
        if (as || bs) { c->fpsr |= 1; v = (as ? a : b) | quiet; }
        else if (is_nm && an && !bn) v = b;
        else if (is_nm && bn && !an) v = a;
        else if (an || bn) v = (an ? a : b) | quiet;
        else if (!((a | b) & ~sign)) v = is_min ? (a | b) : (a & b);
        else {
            int less = ((a ^ b) & sign) ? !!(a & sign) : ((a & sign) ? a > b : a < b);
            v = is_min ? (less ? a : b) : (less ? b : a);
        }
        if ((c->fpcr & (1ULL << 25)) && ((v & exp) == exp) && (v & frac)) v = exp | quiet;
        ra[j] = (uint32_t)v;
    }
    memcpy(d, ra, 16);
}
static inline __attribute__((always_inline)) void a64_vfpx_minmax32(Ctx *c, uint64_t *d, const uint64_t *n, const uint64_t *m,
                                                                    int is_min, int is_nm, int k) {
#if RECOMP_FPX_HOST == 2
    const __m128i ai = _mm_loadu_si128((const __m128i *)n), bi = _mm_loadu_si128((const __m128i *)m);
    const __m128i abs_mask = _mm_set1_epi32(0x7fffffff), inf = _mm_set1_epi32(0x7f800000), minn = _mm_set1_epi32(0x00800000);
    const __m128i aa = _mm_and_si128(ai, abs_mask), ab = _mm_and_si128(bi, abs_mask), z = _mm_setzero_si128();
    const __m128i nan_ab = _mm_or_si128(_mm_cmpgt_epi32(aa, inf), _mm_cmpgt_epi32(ab, inf));
    const __m128i sub_a = _mm_and_si128(_mm_cmpgt_epi32(aa, z), _mm_cmplt_epi32(aa, minn));
    const __m128i sub_b = _mm_and_si128(_mm_cmpgt_epi32(ab, z), _mm_cmplt_epi32(ab, minn));
    const __m128i bad = _mm_or_si128(nan_ab, _mm_or_si128(sub_a, sub_b));
    const int mask = k == 4 ? 15 : k == 2 ? 3 : 1;
    if (RECOMP_LIKELY(!(_mm_movemask_ps(_mm_castsi128_ps(bad)) & mask))) {
        const __m128 fa = _mm_castsi128_ps(ai), fb = _mm_castsi128_ps(bi);
        const __m128 mm = is_min ? _mm_min_ps(fa, fb) : _mm_max_ps(fa, fb);
        const __m128 eq = _mm_cmpeq_ps(fa, fb);
        const __m128 zf = is_min ? _mm_or_ps(fa, fb) : _mm_and_ps(fa, fb);
        __m128i ri = _mm_castps_si128(_mm_or_ps(_mm_andnot_ps(eq, mm), _mm_and_ps(eq, zf)));
        if (k == 2) ri = _mm_move_epi64(ri);
        else if (k == 1) ri = _mm_and_si128(ri, _mm_set_epi32(0, 0, 0, -1));
        A64_OPAQUE(ri);
        _mm_storeu_si128((__m128i *)d, ri);
        return;
    }
#endif
    a64_vfpx_minmax32_slow(c, d, n, m, is_min, is_nm, k);
}
"""

VECFP_MUL2_HEADER = r"""
/* ---- (hookshot) 2-lane FMUL (.2S and .2S by element) (nx2/vecfp.py) ---- */
static __attribute__((noinline, cold)) void a64_vfpx_mul32_2_fix(Ctx *c, uint64_t *d, const uint64_t *n, const uint64_t *m,
                                                                 __m128i r, int bad_lanes) {
    uint32_t na[2], ma[2], ra[4] = {0};
    memcpy(na, n, 8); memcpy(ma, m, 8);
    _mm_storeu_si128((__m128i *)ra, r);
    ra[2] = 0; ra[3] = 0;
    for (int j = 0; j < 2; j++) {
        if (bad_lanes & (1 << j)) {
            uint64_t a = na[j], b = ma[j];
            ra[j] = (uint32_t)a64_fpx_mul32_fma32(c, a, b, (a ^ b) & 0x80000000ULL);
        }
    }
    memcpy(d, ra, 16);
}
static __attribute__((noinline, cold)) void a64_vfpx_mul32_2_lanes(Ctx *c, uint64_t *d, const uint64_t *n, const uint64_t *m) {
    uint32_t na[2], ma[2], ra[4] = {0};
    memcpy(na, n, 8); memcpy(ma, m, 8);
    for (int j = 0; j < 2; j++) {
        uint64_t a = na[j], b = ma[j];
        ra[j] = (uint32_t)a64_fpx_mul32_fma32(c, a, b, (a ^ b) & 0x80000000ULL);
    }
    memcpy(d, ra, 16);
}
static inline __attribute__((always_inline)) void a64_vfpx_mul32_2(Ctx *c, uint64_t *d, const uint64_t *n, const uint64_t *m) {
#if RECOMP_FPX_HOST == 2
    __m128i r = _mm_setzero_si128();
    int bad = 0;
    const int got = a64_vfpx_mul32_v(c, d, _mm_loadl_epi64((const __m128i *)n), _mm_loadl_epi64((const __m128i *)m), &r, &bad);
    if (got == 1) return;
    if (got == 2) { a64_vfpx_mul32_2_fix(c, d, n, m, r, bad & 3); return; }
#endif
    a64_vfpx_mul32_2_lanes(c, d, n, m);
}
static inline __attribute__((always_inline)) void a64_vfpx_mul32_elem2(Ctx *c, uint64_t *d, const uint64_t *n, uint32_t m) {
#if RECOMP_FPX_HOST == 2
    __m128i r = _mm_setzero_si128();
    int bad = 0;
    const __m128i mb = _mm_move_epi64(_mm_set1_epi32((int)m));
    const int got = a64_vfpx_mul32_v(c, d, _mm_loadl_epi64((const __m128i *)n), mb, &r, &bad);
    if (got == 1) return;
    if (got == 2) { uint32_t e[2] = {m, m}; uint64_t em; memcpy(&em, e, 8); a64_vfpx_mul32_2_fix(c, d, n, &em, r, bad & 3); return; }
#endif
    { uint32_t e[2] = {m, m}; uint64_t em; memcpy(&em, e, 8); a64_vfpx_mul32_2_lanes(c, d, n, &em); }
}
"""

VECFP_FMA_HEADER = r"""
/* ---- (hookshot) 2/4-lane FMLA / FMLS (vector and by element) (nx2/vecfp.py) ---- */
static __attribute__((noinline, cold)) void a64_vfpx_fma32_lanes(Ctx *c, uint64_t *d, const uint64_t *n, const uint64_t *m,
                                                                 int neg, int k) {
    uint32_t na[4], ma[4], da[4] = {0};
    memcpy(na, n, (size_t)k * 4); memcpy(ma, m, (size_t)k * 4); memcpy(da, d, (size_t)k * 4);
    for (int j = 0; j < k; j++) {
        uint64_t a = na[j];
        if (neg) a ^= 0x80000000ULL;
        da[j] = (uint32_t)a64_fpx_fma32_fma32(c, a, ma[j], da[j]);
    }
    memcpy(d, da, 16);
}
static __attribute__((noinline, cold)) void a64_vfpx_fma32_elem_lanes(Ctx *c, uint64_t *d, const uint64_t *n, uint32_t m,
                                                                      int neg, int k) {
    uint32_t b[4] = {m, m, m, m};
    uint64_t mb[2];
    memcpy(mb, b, 16);
    a64_vfpx_fma32_lanes(c, d, n, mb, neg, k);
}
#if RECOMP_FPX_HOST == 2 && RECOMP_FPX_FMA64 && defined(__FMA__)
static __attribute__((noinline, cold)) void a64_vfpx_fma32_fix(Ctx *c, uint64_t *d, __m128i a, __m128i b, __m128i z,
                                                               __m128i r, int bad_lanes, int k) {
    uint32_t aa[4], ba[4], za[4], ra[4];
    _mm_storeu_si128((__m128i *)aa, a); _mm_storeu_si128((__m128i *)ba, b);
    _mm_storeu_si128((__m128i *)za, z); _mm_storeu_si128((__m128i *)ra, r);
    if (k == 2) { ra[2] = 0; ra[3] = 0; }
    for (int j = 0; j < k; j++) {
        if (bad_lanes & (1 << j))
            ra[j] = (uint32_t)a64_fpx_fma32_fma32(c, aa[j], ba[j], za[j]);
    }
    memcpy(d, ra, 16);
}
static inline __attribute__((always_inline)) int a64_vfpx_fma32_v(Ctx *c, uint64_t *d, __m128i a, __m128i b, __m128i z,
                                                                  int neg, int k) {
    if (RECOMP_LIKELY(RECOMP_FPX_OPEN(c))) {
        if (neg) {
            const __m128i sgn = k == 4 ? _mm_set1_epi32((int)0x80000000u)
                                       : _mm_set_epi32(0, 0, (int)0x80000000u, (int)0x80000000u);
            a = _mm_xor_si128(a, sgn);
        }
        const __m128i t = _mm_castps_si128(_mm_fmadd_ps(_mm_castsi128_ps(a), _mm_castsi128_ps(b), _mm_castsi128_ps(z)));
        const __m128i keep = _mm_or_si128(a64_v_big(t),
                                          _mm_andnot_si128(a64_v_nonfin(t), _mm_or_si128(a64_v_zero(a), a64_v_zero(b))));
        __m128i bad = _mm_andnot_si128(keep, _mm_set1_epi32(-1));
        if (RECOMP_FPX_FZ(c))
            bad = _mm_or_si128(bad, _mm_or_si128(a64_v_subn(a), _mm_or_si128(a64_v_subn(b), a64_v_subn(z))));
        const int mask = k == 4 ? 15 : 3;
        const int bm = _mm_movemask_ps(_mm_castsi128_ps(bad)) & mask;
        if (RECOMP_LIKELY(!bm)) {
            _mm_storeu_si128((__m128i *)d, k == 4 ? t : _mm_move_epi64(t));
            return 1;
        }
        a64_vfpx_fma32_fix(c, d, a, b, z, t, bm, k);
        return 1;
    }
    return 0;
}
#endif
static inline __attribute__((always_inline)) void a64_vfpx_fma32(Ctx *c, uint64_t *d, const uint64_t *n, const uint64_t *m,
                                                                 int neg, int k) {
#if RECOMP_FPX_HOST == 2 && RECOMP_FPX_FMA64 && defined(__FMA__)
    const __m128i a = k == 4 ? _mm_loadu_si128((const __m128i *)n) : _mm_loadl_epi64((const __m128i *)n);
    const __m128i b = k == 4 ? _mm_loadu_si128((const __m128i *)m) : _mm_loadl_epi64((const __m128i *)m);
    const __m128i z = k == 4 ? _mm_loadu_si128((const __m128i *)d) : _mm_loadl_epi64((const __m128i *)d);
    if (a64_vfpx_fma32_v(c, d, a, b, z, neg, k)) return;
#endif
    a64_vfpx_fma32_lanes(c, d, n, m, neg, k);
}
static inline __attribute__((always_inline)) void a64_vfpx_fma32_elem(Ctx *c, uint64_t *d, const uint64_t *n, uint32_t m,
                                                                      int neg, int k) {
#if RECOMP_FPX_HOST == 2 && RECOMP_FPX_FMA64 && defined(__FMA__)
    const __m128i a = k == 4 ? _mm_loadu_si128((const __m128i *)n) : _mm_loadl_epi64((const __m128i *)n);
    const __m128i b = k == 4 ? _mm_set1_epi32((int)m) : _mm_move_epi64(_mm_set1_epi32((int)m));
    const __m128i z = k == 4 ? _mm_loadu_si128((const __m128i *)d) : _mm_loadl_epi64((const __m128i *)d);
    if (a64_vfpx_fma32_v(c, d, a, b, z, neg, k)) return;
#endif
    a64_vfpx_fma32_elem_lanes(c, d, n, m, neg, k);
}
"""

FF_VECFP_HEADER = r"""static inline __attribute__((always_inline)) void a64_ff_vmul32_2(Ctx *c, uint64_t *d, const uint64_t *n, const uint64_t *m) {
    a64_ff_vmul32(c, d, n, m, 2);
}
static inline __attribute__((always_inline)) void a64_ff_vmul32_elem2(Ctx *c, uint64_t *d, const uint64_t *n, uint32_t m) {
    __m128 r;
    (void)c;
    A64_FF_OP("mulps", r, a64_ff_vld(n, 2), _mm_castsi128_ps(_mm_move_epi64(_mm_set1_epi32((int)m))));
    a64_ff_vguard_(r, 2, 1);
    a64_ff_vst(d, r, 2);
}
#ifdef __FMA__
static inline __attribute__((always_inline)) void a64_ff_vfma32(Ctx *c, uint64_t *d, const uint64_t *n, const uint64_t *m, int neg, int k) {
    __m128 a = a64_ff_vld(n, k), b = a64_ff_vld(m, k), r = a64_ff_vld(d, k);
    (void)c;
    if (neg) a = _mm_xor_ps(a, _mm_castsi128_ps(k == 4 ? _mm_set1_epi32((int)0x80000000u) : _mm_set_epi32(0, 0, (int)0x80000000u, (int)0x80000000u)));
    __asm__ volatile("vfmadd231ps %2, %1, %0" : "+x"(r) : "x"(a), "x"(b));
    a64_ff_vguard_(r, k, 1);
    a64_ff_vst(d, r, k);
}
static inline __attribute__((always_inline)) void a64_ff_vfma32_elem(Ctx *c, uint64_t *d, const uint64_t *n, uint32_t m, int neg, int k) {
    __m128 a = a64_ff_vld(n, k), r = a64_ff_vld(d, k);
    __m128 b = _mm_castsi128_ps(k == 4 ? _mm_set1_epi32((int)m) : _mm_move_epi64(_mm_set1_epi32((int)m)));
    (void)c;
    if (neg) a = _mm_xor_ps(a, _mm_castsi128_ps(k == 4 ? _mm_set1_epi32((int)0x80000000u) : _mm_set_epi32(0, 0, (int)0x80000000u, (int)0x80000000u)));
    __asm__ volatile("vfmadd231ps %2, %1, %0" : "+x"(r) : "x"(a), "x"(b));
    a64_ff_vguard_(r, k, 1);
    a64_ff_vst(d, r, k);
}
#else
#define a64_ff_vfma32 a64_vfpx_fma32
#define a64_ff_vfma32_elem a64_vfpx_fma32_elem
#endif
"""

NAT_MUL2_HEADER = r"""A64_NAT_INL void a64_vfpx_nat_mul32_2(Ctx *c, uint64_t *d, const uint64_t *n, const uint64_t *m) {
    const __m128i ai = _mm_loadl_epi64((const __m128i *)n), bi = _mm_loadl_epi64((const __m128i *)m);
    __m128i ri;
    if (A64_NAT_OPEN(c)) {
        const __m128 a = _mm_castsi128_ps(ai), b = _mm_castsi128_ps(bi);
        const __m128 r = _mm_mul_ps(a, b);
        const __m128 odd = _mm_andnot_ps(_mm_xor_ps(_mm_cmpunord_ps(a, a), _mm_cmpunord_ps(b, b)), _mm_cmpunord_ps(r, r));
        if (RECOMP_LIKELY(!(_mm_movemask_ps(odd) & 3))) { ri = _mm_move_epi64(_mm_castps_si128(r)); goto done; }
    }
    ri = a64_vfpx_slow_mul32(c, ai, bi, 2);
    done: _mm_storeu_si128((__m128i *)d, _mm_move_epi64(ri));
}
A64_NAT_INL void a64_vfpx_nat_mul32_elem2(Ctx *c, uint64_t *d, const uint64_t *n, uint32_t m) {
    const __m128i ai = _mm_loadl_epi64((const __m128i *)n), bi = _mm_move_epi64(_mm_set1_epi32((int)m));
    __m128i ri;
    if (A64_NAT_OPEN(c)) {
        const __m128 a = _mm_castsi128_ps(ai), b = _mm_castsi128_ps(bi);
        const __m128 r = _mm_mul_ps(a, b);
        const __m128 odd = _mm_andnot_ps(_mm_xor_ps(_mm_cmpunord_ps(a, a), _mm_cmpunord_ps(b, b)), _mm_cmpunord_ps(r, r));
        if (RECOMP_LIKELY(!(_mm_movemask_ps(odd) & 3))) { ri = _mm_move_epi64(_mm_castps_si128(r)); goto done; }
    }
    ri = a64_vfpx_slow_mul32(c, ai, bi, 2);
    done: _mm_storeu_si128((__m128i *)d, _mm_move_epi64(ri));
}
"""

NAT_FMA_HEADER = r"""#if RECOMP_FPX_FMA64 && defined(__FMA__)
static __attribute__((noinline, cold)) __m128i a64_vfpx_slow_fma32(Ctx *c, __m128i z, __m128i a, __m128i b, int neg, int k) {
    uint64_t da[2], na[2], ma[2];
    _mm_storeu_si128((__m128i *)da, z); _mm_storeu_si128((__m128i *)na, a); _mm_storeu_si128((__m128i *)ma, b);
    a64_vfpx_fma32(c, da, na, ma, neg, k);
    return _mm_loadu_si128((const __m128i *)da);
}
A64_NAT_INL void a64_vfpx_nat_fma32_v_(Ctx *c, uint64_t *d, __m128i zi, __m128i ai, __m128i bi, int neg, int k) {
    __m128i ri;
    if (A64_NAT_OPEN(c)) {
        __m128 a = _mm_castsi128_ps(ai), b = _mm_castsi128_ps(bi), z = _mm_castsi128_ps(zi);
        if (neg) a = _mm_xor_ps(a, _mm_castsi128_ps(k == 4 ? _mm_set1_epi32((int)0x80000000u) : _mm_set_epi32(0, 0, (int)0x80000000u, (int)0x80000000u)));
        const __m128 r = _mm_fmadd_ps(a, b, z);
        if (RECOMP_LIKELY(!(_mm_movemask_ps(_mm_cmpunord_ps(r, r)) & (k == 4 ? 15 : 3)))) {
            ri = k == 4 ? _mm_castps_si128(r) : _mm_move_epi64(_mm_castps_si128(r));
            goto done;
        }
    }
    ri = a64_vfpx_slow_fma32(c, zi, ai, bi, neg, k);
    done: _mm_storeu_si128((__m128i *)d, ri);
}
A64_NAT_INL void a64_vfpx_nat_fma32(Ctx *c, uint64_t *d, const uint64_t *n, const uint64_t *m, int neg, int k) {
    const __m128i ai = k == 4 ? _mm_loadu_si128((const __m128i *)n) : _mm_loadl_epi64((const __m128i *)n);
    const __m128i bi = k == 4 ? _mm_loadu_si128((const __m128i *)m) : _mm_loadl_epi64((const __m128i *)m);
    const __m128i zi = k == 4 ? _mm_loadu_si128((const __m128i *)d) : _mm_loadl_epi64((const __m128i *)d);
    a64_vfpx_nat_fma32_v_(c, d, zi, ai, bi, neg, k);
}
A64_NAT_INL void a64_vfpx_nat_fma32_elem(Ctx *c, uint64_t *d, const uint64_t *n, uint32_t m, int neg, int k) {
    const __m128i ai = k == 4 ? _mm_loadu_si128((const __m128i *)n) : _mm_loadl_epi64((const __m128i *)n);
    const __m128i bi = k == 4 ? _mm_set1_epi32((int)m) : _mm_move_epi64(_mm_set1_epi32((int)m));
    const __m128i zi = k == 4 ? _mm_loadu_si128((const __m128i *)d) : _mm_loadl_epi64((const __m128i *)d);
    a64_vfpx_nat_fma32_v_(c, d, zi, ai, bi, neg, k);
}
#else
#define a64_vfpx_nat_fma32 a64_vfpx_fma32
#define a64_vfpx_nat_fma32_elem a64_vfpx_fma32_elem
#endif
"""

PURE_HELPERS = (
    "a64_vld8", "a64_vmov16", "a64_vand16", "a64_vbic16", "a64_vorr16", "a64_vorn16", "a64_veor16",
    "a64_vbsl16", "a64_vbit16", "a64_vbif16", "a64_vmovi16", "a64_vdup_gpr", "a64_vumov", "a64_vsmov",
    "a64_vins_gpr", "a64_vins_elem", "a64_vzip1", "a64_vzip2", "a64_vuzp1", "a64_vuzp2", "a64_vtrn1", "a64_vtrn2",
)


_installed = False


def install():
    global _installed
    if _installed:
        return
    _installed = True
    a64_lift.FF_PURE.update(PURE_HELPERS)
    ff_old = r"\ba64_vfpx_(add32|sub32|mul32_elem|mul32)\("
    if a64_lift.FF_CONV.pattern.count(ff_old) != 1:
        raise SystemExit("vecfp: FF_CONV no longer holds %s once (install nx2/fastvec.py first)" % ff_old)
    a64_lift.FF_CONV = re.compile(
        a64_lift.FF_CONV.pattern.replace(ff_old, r"\ba64_vfpx_(add32|sub32|mul32_elem2|mul32_elem|mul32_2|mul32|fma32_elem|fma32)\(")
    )
    ff_anchor = "#define a64_ff_vmul32_elem a64_vfpx_mul32_elem\n"
    ff_v_anchor = 'A64_FF_V(mul32, "mulps", 1)\n'
    if a64_lift.FASTFP_HEADER.count(ff_v_anchor) != 1 or a64_lift.FASTFP_HEADER.count(ff_anchor) != 1:
        raise SystemExit("vecfp: FASTFP_HEADER missing fastvec's mul32 anchors")
    a64_lift.FASTFP_HEADER = a64_lift.FASTFP_HEADER.replace(ff_v_anchor, ff_v_anchor + FF_VECFP_HEADER).replace(
        ff_anchor,
        ff_anchor
        + "#define a64_ff_vmul32_2 a64_vfpx_mul32_2\n"
        + "#define a64_ff_vmul32_elem2 a64_vfpx_mul32_elem2\n"
        + "#define a64_ff_vfma32 a64_vfpx_fma32\n"
        + "#define a64_ff_vfma32_elem a64_vfpx_fma32_elem\n",
    )
    hot_old = r"\ba64_vfpx_(add32|sub32|mul32_elem|mul32)\(c,"
    if a64_lift.HOT_VFPX.pattern != hot_old:
        raise SystemExit("vecfp: HOT_VFPX changed from %s" % hot_old)
    a64_lift.HOT_VFPX = re.compile(
        r"\ba64_vfpx_(add32|sub32|mul32_elem2|mul32_elem|mul32_2|mul32|fma32_elem|fma32)\(c,"
    )
    a64_lift._ff_joins.clear()
    a64_lift._ff_convs.clear()

    base_vfpx, base_op_text, base_header = a64_lift.vectorize_fpx, a64_lift.op_text, a64_lift.fpx_header
    base_native = a64_lift.native_header

    def vectorize_fpx(text):
        return rewrite_vfpx(base_vfpx(text))

    def op_text(text, fpx):
        return rewrite_ops(base_op_text(text, fpx))

    def fpx_header(used):
        need = set(used)
        if ("fma32", "fma32", 3, 3) in need:
            # VFPX_HEADER holds a64_v_big / a64_v_zero / a64_v_nonfin / a64_v_subn; ensure it is emitted when fma32 is used
            has_vfpx = any(e[:2] in (("add32", "add32"), ("sub32", "sub32"), ("mul32", "fma32")) for e in need)
        else:
            has_vfpx = True
        text = base_header(need)
        if os.environ.get("A64_NO_VECFP"):
            return text
        at = a64_lift.VSET_HEADER + "\n"
        if text.count(at) != 1:
            raise SystemExit("vecfp: a64_fpx.h missing VSET_HEADER")
        text = text.replace(at, at + VECFP_PURE_HEADER + "\n")
        if ("mul32", "fma32", 2, 3) in need:
            text += VECFP_MUL2_HEADER
        if ("fma32", "fma32", 3, 3) in need:
            if not has_vfpx:
                text += a64_lift.VFPX_HEADER + "\n"
            text += VECFP_FMA_HEADER
        return text

    def native_header(used):
        text = base_native(used)
        if os.environ.get("A64_NO_VECFP"):
            return text
        if ("mul32", "fma32", 2, 3) in used:
            at = "#define a64_vfpx_nat_mul32_elem a64_vfpx_mul32_elem\n"
            vec_at = "A64_NAT_VEC(mul32, _mm_mul_ps, 15)\n"
            if text.count(at) != 1 or text.count(vec_at) != 1:
                raise SystemExit("vecfp: native_header missing mul32 anchors")
            text = text.replace(vec_at, vec_at + NAT_MUL2_HEADER).replace(
                at,
                at + "#define a64_vfpx_nat_mul32_2 a64_vfpx_mul32_2\n"
                + "#define a64_vfpx_nat_mul32_elem2 a64_vfpx_mul32_elem2\n",
            )
        if ("fma32", "fma32", 3, 3) in used:
            nvec = a64_lift.NATIVE_VEC + "\n"
            end_else = "#endif\n" + a64_lift.NATIVE_CONV
            if text.count(nvec) != 1 or text.count(end_else) != 1:
                raise SystemExit("vecfp: native_header missing NATIVE_VEC or NATIVE_CONV anchor")
            text = text.replace(nvec, nvec + NAT_FMA_HEADER).replace(
                end_else,
                "#define a64_vfpx_nat_fma32 a64_vfpx_fma32\n"
                "#define a64_vfpx_nat_fma32_elem a64_vfpx_fma32_elem\n" + end_else,
            )
        return text

    a64_lift.vectorize_fpx, a64_lift.op_text, a64_lift.fpx_header = vectorize_fpx, op_text, fpx_header
    a64_lift.native_header = native_header
