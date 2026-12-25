"""nx2/vecfp.py: bit-exact vector FMLA/FMLS, 2-lane FMUL, FMAX/FMIN/FMAXNM/FMINNM, XMM-domain logicals/MOVI/LD1/shuffles,
and scalar CLZ/CLS/REV/REV16/REV32, verified game-free against A64_NO_VECFP=1 across random states and special-value sweeps.

    python -I -B tests/test_vecfp.py [--cc clang] [--cxx clang++] [--random 5000]
"""
import argparse
import os
import platform
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import test_fpx_sticky as fs  # noqa: E402

SEED = 20261224
MARCHES = ("native", "x86-64-v3", "x86-64-v2")

# (name, AArch64 instruction word, expected substring in rewritten C)
WORDS = (
    ("FMLA v0.4s, v1.4s, v2.4s",       0x4E22CC20, "a64_vfpx_fma32("),
    ("FMLS v0.4s, v1.4s, v2.4s",       0x4EA2CC20, "a64_vfpx_fma32("),
    ("FMLA v0.2s, v1.2s, v2.2s",       0x0E22CC20, "a64_vfpx_fma32("),
    ("FMLS v1.4s, v1.4s, v1.4s",       0x4EA1CC21, "a64_vfpx_fma32("),
    ("FMLA v0.4s, v1.4s, v2.s[2]",     0x4F821820, "a64_vfpx_fma32_elem("),
    ("FMLS v0.4s, v1.4s, v2.s[2]",     0x4F825820, "a64_vfpx_fma32_elem("),
    ("FMLA v0.2s, v1.2s, v2.s[1]",     0x0FA21020, "a64_vfpx_fma32_elem("),
    ("FMUL v0.2s, v1.2s, v2.2s",       0x2E22DC20, "a64_vfpx_mul32_2("),
    ("FMUL v0.2s, v1.2s, v2.s[1]",     0x0FA29020, "a64_vfpx_mul32_elem2("),
    ("FMAX v0.4s, v1.4s, v2.4s",       0x4E22F420, "a64_vfpx_minmax32("),
    ("FMIN v0.4s, v1.4s, v2.4s",       0x4EA2F420, "a64_vfpx_minmax32("),
    ("FMAXNM v0.4s, v1.4s, v2.4s",     0x4E22C420, "a64_vfpx_minmax32("),
    ("FMINNM v0.2s, v1.2s, v2.2s",     0x0EA2C420, "a64_vfpx_minmax32("),
    ("FMAX v1.4s, v1.4s, v1.4s",       0x4E21F421, "a64_vfpx_minmax32("),
    ("FMAX s0, s1, s2",                0x1E224820, "a64_vfpx_minmax32("),
    ("FMIN s0, s1, s2",                0x1E225820, "a64_vfpx_minmax32("),
    ("FMAXNM s0, s1, s2",              0x1E226820, "a64_vfpx_minmax32("),
    ("FMINNM s0, s1, s2",              0x1E227820, "a64_vfpx_minmax32("),
    ("MOV v0.16b, v1.16b",             0x4EA11C20, "a64_vmov16("),
    ("AND v0.16b, v1.16b, v2.16b",     0x4E221C20, "a64_vand16("),
    ("BIC v0.16b, v1.16b, v2.16b",     0x4E621C20, "a64_vbic16("),
    ("ORR v0.16b, v1.16b, v2.16b",     0x4EA21C20, "a64_vorr16("),
    ("ORN v0.16b, v1.16b, v2.16b",     0x4EE21C20, "a64_vorn16("),
    ("EOR v0.16b, v1.16b, v2.16b",     0x6E221C20, "a64_veor16("),
    ("BSL v0.16b, v1.16b, v2.16b",     0x6E621C20, "a64_vbsl16("),
    ("BIT v0.16b, v1.16b, v2.16b",     0x6EA21C20, "a64_vbit16("),
    ("BIF v0.16b, v1.16b, v2.16b",     0x6EE21C20, "a64_vbif16("),
    ("MOVI v0.4s, #0",                 0x4F000400, "a64_vmovi16("),
    ("LD1 {v0.16b}, [x1]",             0x4C407020, "a64_vld16("),
    ("LD1 {v0.8b, v1.8b}, [x1], #16",  0x0CDFAA20, "a64_vld8("),
    ("DUP v0.4s, w2",                  0x4E040C40, "a64_vdup_gpr("),
    ("DUP v0.2s, w2",                  0x0E040C40, "a64_vdup_gpr("),
    ("UMOV w0, v1.s[2]",               0x0E143C20, "a64_vumov("),
    ("SMOV x0, v1.h[3]",               0x4E0E2C20, "a64_vsmov("),
    ("INS v0.s[2], w2",                0x4E141C40, "a64_vins_gpr("),
    ("INS v0.s[2], v1.s[3]",           0x6E147420, "a64_vins_elem("),
    ("ZIP1 v0.4s, v1.4s, v2.4s",       0x4E823820, "a64_vzip1("),
    ("ZIP2 v0.4s, v1.4s, v2.4s",       0x4E827820, "a64_vzip2("),
    ("ZIP2 v0.2s, v1.2s, v2.2s",       0x0E827820, "a64_vzip2("),
    ("ZIP2 v0.8b, v1.8b, v2.8b",       0x0E027820, "a64_vzip2("),
    ("UZP1 v0.4s, v1.4s, v2.4s",       0x4E821820, "a64_vuzp1("),
    ("UZP2 v0.4s, v1.4s, v2.4s",       0x4E825820, "a64_vuzp2("),
    ("UZP2 v0.2s, v1.2s, v2.2s",       0x0E825820, "a64_vuzp2("),
    ("TRN1 v0.4s, v1.4s, v2.4s",       0x4E822820, "a64_vtrn1("),
    ("TRN2 v0.4s, v1.4s, v2.4s",       0x4E826820, "a64_vtrn2("),
    ("TRN2 v0.4h, v1.4h, v2.4h",       0x0E426820, "a64_vtrn2("),
    ("CLZ x0, x2",                     0xDAC01040, "__builtin_clzll("),
    ("CLZ w0, w2",                     0x5AC01040, "__builtin_clz("),
    ("CLS x0, x2",                     0xDAC01440, "__builtin_clzll("),
    ("CLS w0, w2",                     0x5AC01440, "__builtin_clz("),
    ("REV x0, x2",                     0xDAC00C40, "__builtin_bswap64("),
    ("REV w0, w2",                     0x5AC00840, "__builtin_bswap32("),
    ("REV32 x0, x2",                   0xDAC00840, "__builtin_bswap32("),
    ("REV16 x0, x2",                   0xDAC00440, "0x00FF00FF00FF00FFULL"),
    ("REV16 w0, w2",                   0x5AC00440, "0x00FF00FFu"),
)


def lifted_cases(a64emit, a64_lift, used):
    pairs = [(0x1000 + 4 * i, w) for i, (_, w, _) in enumerate(WORDS)]
    texts, fl = a64emit.translate(pairs)
    if any(fl):
        raise SystemExit("vecfp: a64emit did not translate words: %s" % fl)
    now = [a64_lift.op_text(t, used) for t in texts]
    os.environ["A64_NO_VECFP"] = "1"
    try:
        old = [a64_lift.op_text(t, used) for t in texts]
    finally:
        del os.environ["A64_NO_VECFP"]
    out = ["/* Generated by tests/test_vecfp.py */", '#include "a64_hot_fp.inc"']
    for i, ((name, _, want), n, o) in enumerate(zip(WORDS, now, old)):
        if want not in n:
            raise SystemExit("vecfp: %s was not rewritten (missing %r): %s" % (name, want, n[:300]))
        if n == o:
            raise SystemExit("vecfp: %s unchanged from A64_NO_VECFP=1" % name)
        out.append("static void g_now%d(Ctx *__restrict c) { %s }" % (i, n))
        out.append("static void g_old%d(Ctx *__restrict c) { %s }" % (i, o))
    out.append(
        "static const struct { const char *name; void (*now)(Ctx *), (*old)(Ctx *); } CASES[] = {%s};"
        % ", ".join('{"%s", g_now%d, g_old%d}' % (nm, i, i) for i, (nm, _, _) in enumerate(WORDS))
    )
    return "\n".join(out) + "\n"


def generate(cxx, tmp, flags):
    dll = os.path.join(tmp, "a64emit.dll" if os.name == "nt" else "liba64emit.so")
    fs.build([cxx, "-std=c++20", "-O0", "-shared", "-Wno-everything", "-o", dll,
              os.path.join(fs.KIT, "lift", "a64emit.cpp")]
             + flags + ([] if os.name == "nt" else ["-fPIC"]), "a64emit")
    import build_emit
    build_emit.build = lambda force=False: dll
    import a64_lift
    import a64_rtgen
    import a64emit
    import suyu_rt_fixes
    import fastvec
    import vecfp
    import fpxkeep
    suyu_rt_fixes.install()
    fastvec.install()
    vecfp.install()
    fpxkeep.install()
    used = set()
    try:
        a64_rtgen.write(tmp)
        lifted = lifted_cases(a64emit, a64_lift, used)
    finally:
        if a64emit._lib is not None:
            import _ctypes
            (_ctypes.FreeLibrary if os.name == "nt" else _ctypes.dlclose)(a64emit._lib._handle)
            a64emit._lib = None
    shapes = used | {("mul32", "fma32", 2, 3), ("fma32", "fma32", 3, 3)}
    with open(os.path.join(tmp, "vecfp_lifted.h"), "w", newline="\n") as f:
        f.write(lifted)
    with open(os.path.join(tmp, "a64_fpx.h"), "w", newline="\n") as f:
        f.write(a64_lift.fpx_header(shapes))
    with open(os.path.join(tmp, "a64_hot_fp.inc"), "w", newline="\n") as f:
        f.write(a64_lift.native_header(shapes))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cc")
    p.add_argument("--cxx")
    p.add_argument("--random", type=int, default=5000)
    a = p.parse_args()
    if platform.machine().lower() not in ("x86_64", "amd64"):
        fs.skip("not an x86-64 host: %s" % platform.machine())
    cc = fs.compiler(a.cc, "CC", ("clang", "gcc", "cc"), "clang")
    cxx = fs.compiler(a.cxx, "CXX", ("clang++", "g++", "c++"), "clang++")
    if not cc or not cxx:
        fs.skip("no C compiler" if not cc else "no C++ compiler")
    t0 = time.time()
    failed = []
    with tempfile.TemporaryDirectory(prefix="hookshot-vecfp-") as tmp:
        generate(cxx, tmp, fs.target_flags(cxx, tmp))
        for march in MARCHES:
            exe = os.path.join(tmp, "vecfp_test_%s.exe" % march)
            fs.build([cc] + fs.target_flags(cc, tmp) + ["-march=" + march] + fs.FLAGS +
                     ["-D_CRT_SECURE_NO_WARNINGS", "-I" + os.path.join(fs.KIT, "rt"), "-I" + tmp,
                      os.path.join(ROOT, "tests", "vecfp_test.c"), os.path.join(tmp, "a64_suyu.c"), "-o", exe],
                     "the driver at " + march)
            for args in (["random", str(a.random), str(SEED)], ["sweep"]):
                r = fs.run([exe] + args, timeout=1800)
                print("%-10s %s" % (march, r.stdout.rstrip()))
                if r.returncode == 3:
                    print("%-10s skipped (this CPU is not %s)" % (march, march))
                    break
                if r.returncode:
                    failed.append("%s %s (exit %d)" % (march, args[0], r.returncode))
        exe = os.path.join(tmp, "vecfp_time.exe")
        fs.build([cc] + fs.target_flags(cc, tmp) + ["-march=native", "-ffp-contract=off", "-fno-strict-aliasing", "-O1",
                  "-D_CRT_SECURE_NO_WARNINGS", "-I" + os.path.join(fs.KIT, "rt"), "-I" + tmp,
                  os.path.join(ROOT, "tests", "vecfp_test.c"), os.path.join(tmp, "a64_suyu.c"), "-o", exe],
                 "the timing driver")
        r = fs.run([exe, "time"], timeout=1800)
        print("timing at -O1 -march=native:\n" + r.stdout.rstrip())
    if failed:
        raise SystemExit("vecfp: FAIL (%s) in %.1f s" % (", ".join(failed), time.time() - t0))
    print("vecfp: pass in %.1f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
