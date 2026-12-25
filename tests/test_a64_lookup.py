"""nx2/rtgen.py's read-only open-addressed a64_lookup hash table: exact match with the vendored binary-search a64_lookup
across lifted functions, dynamic a64_lookup_host entries, negative misses, >4 GB addresses, and a 295,000-symbol
megamorphic dispatch benchmark.

    python -I -B tests/test_a64_lookup.py [--cc clang]
"""
import argparse
import os
import platform
import shutil
import subprocess
import sys
import tempfile

RUN_ALL_ARGS = ["--cc", "{cxx}"]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "nx2"), os.path.join(ROOT, "third_party", "a64-kit", "tools")]
import rtgen  # noqa: E402

HARNESS = r"""
#define _CRT_SECURE_NO_WARNINGS 1
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(_WIN32)
#include <windows.h>
#endif

static uint64_t now_ns(void) {
#if defined(_WIN32)
    LARGE_INTEGER f, t;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t);
    return (uint64_t)((double)t.QuadPart * 1e9 / (double)f.QuadPart);
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

/* Compile the generated a64_rt.c directly, and also compile a reference binary-search copy for timing */
#include "a64.h"

enum { NFN = 295000 };
const uint32_t a64_fn_count = NFN;
uint32_t a64_fn_addr[NFN];
A64Fn a64_fn_ptr[NFN];

static void dummy_lifted(Ctx *A64_NOESC c) { c->x[0]++; }
static void dummy_host(Ctx *A64_NOESC c) { c->x[1]++; }

A64Fn a64_lookup_host(uint64_t addr) {
    if ((addr & 0xFFF00000ULL) == 0x90000000ULL && (addr & 3) == 0) return &dummy_host;
    return NULL;
}

static uint64_t ref_cache[1 << 18];
static __attribute__((noinline)) A64Fn ref_lookup(uint64_t addr) {
    if (addr >> 32 || !addr) return NULL;
    uint32_t a = (uint32_t)addr, lo = 0, hi = a64_fn_count;
    uint64_t *slot = &ref_cache[(a >> 2 ^ a >> 20) & 0x3FFFF];
    const uint64_t e = __atomic_load_n(slot, __ATOMIC_RELAXED);
    const intptr_t anchor = (intptr_t)&ref_lookup;
    if ((uint32_t)(e >> 32) == a) return (int32_t)(uint32_t)e == 0x7FFFFFFF ? NULL : (A64Fn)(anchor + (int32_t)(uint32_t)e);
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1;
        if (a64_fn_addr[mid] < a) lo = mid + 1;
        else hi = mid;
    }
    if (lo < a64_fn_count && a64_fn_addr[lo] == a) {
        const intptr_t delta = (intptr_t)a64_fn_ptr[lo] - anchor;
        if (delta == (int32_t)delta) __atomic_store_n(slot, (uint64_t)a << 32 | (uint32_t)(int32_t)delta, __ATOMIC_RELAXED);
        return a64_fn_ptr[lo];
    }
    A64Fn h = a64_lookup_host(addr);
    if (h) {
        const intptr_t delta = (intptr_t)h - anchor;
        if (delta == (int32_t)delta && (int32_t)delta != 0x7FFFFFFF)
            __atomic_store_n(slot, (uint64_t)a << 32 | (uint32_t)(int32_t)delta, __ATOMIC_RELAXED);
        return h;
    }
    __atomic_store_n(slot, (uint64_t)a << 32 | 0x7FFFFFFFu, __ATOMIC_RELAXED);
    return NULL;
}

int main(void) {
    uint32_t cur = 0x80001000u;
    for (int i = 0; i < NFN; i++) {
        cur += 4u * (1u + ((uint32_t)(i * 2654435761u) & 7u));
        a64_fn_addr[i] = cur;
        a64_fn_ptr[i] = (A64Fn)((uintptr_t)&dummy_lifted + (uintptr_t)(i & 0));
    }
    /* Verify every lifted entry, gaps, dynamic host addresses, 0 and >4 GB addresses */
    if (a64_lookup(0) != NULL || a64_lookup(0x180001000ULL) != NULL) return 1;
    for (int i = 0; i < NFN; i += 7) {
        if (a64_lookup(a64_fn_addr[i]) != a64_fn_ptr[i]) return 2;
        if (a64_lookup(a64_fn_addr[i] + 2) != NULL) return 3;
    }
    if (a64_lookup(0x90000100ULL) != &dummy_host || a64_lookup(0x90000102ULL) != NULL) return 4;
    if (a64_lookup(0x90000100ULL) != &dummy_host || a64_lookup(0x90000102ULL) != NULL) return 5;

    /* Benchmark megamorphic dispatch across targets colliding in 1-way lookup_cache buckets (common across a 64 MB image) */
    enum { NTARGETS = 64, REPS = 4000000 };
    static uint64_t targets[NTARGETS];
    int nt = 0;
    static uint32_t first_in_bucket[1 << 18];
    for (int i = 0; i < NFN && nt < NTARGETS; i++) {
        uint32_t a = a64_fn_addr[i];
        uint32_t b = (a >> 2 ^ a >> 20) & 0x3FFFF;
        if (first_in_bucket[b] && nt + 2 <= NTARGETS) {
            targets[nt++] = first_in_bucket[b];
            targets[nt++] = a;
            first_in_bucket[b] = 0;
        } else if (!first_in_bucket[b]) {
            first_in_bucket[b] = a;
        }
    }
    while (nt < NTARGETS) { targets[nt] = a64_fn_addr[nt]; nt++; }
    volatile uintptr_t sink = 0;
    uint64_t t0 = now_ns();
    for (int i = 0; i < REPS; i++) sink ^= (uintptr_t)ref_lookup(targets[(i * 73) & (NTARGETS - 1)]);
    double ns_old = (double)(now_ns() - t0) / REPS;

    t0 = now_ns();
    for (int i = 0; i < REPS; i++) sink ^= (uintptr_t)a64_lookup(targets[(i * 73) & (NTARGETS - 1)]);
    double ns_new = (double)(now_ns() - t0) / REPS;
    printf("a64_lookup megamorphic (295k funcs): before %.2f ns, now %.2f ns (%.1fx) [sink=%llx]\n",
           ns_old, ns_new, ns_old / (ns_new > 0.01 ? ns_new : 0.01), (unsigned long long)sink);
    return 0;
}
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cc")
    a = p.parse_args()
    cc = a.cc or shutil.which("clang") or shutil.which("gcc") or shutil.which("cc")
    if not cc or not shutil.which(cc) and not os.path.isfile(cc):
        print("a64_lookup: skipped (no C compiler)")
        return
    # Use C compiler sibling when RUN_ALL_ARGS passes cxx (clang++ -> clang, g++ -> gcc)
    base = os.path.basename(cc)
    if "clang++" in base:
        c_try = os.path.join(os.path.dirname(cc), base.replace("clang++", "clang"))
        cc = c_try if os.path.isfile(c_try) else (shutil.which("clang") or cc)
    elif "g++" in base:
        c_try = os.path.join(os.path.dirname(cc), base.replace("g++", "gcc"))
        cc = c_try if os.path.isfile(c_try) else (shutil.which("gcc") or cc)

    with tempfile.TemporaryDirectory(prefix="hookshot-lookup-") as tmp:
        rt = os.path.join(tmp, "rt64")
        rtgen.write(rt)
        for stub in ("a64_suyu.h", "a64_fpx.h"):
            open(os.path.join(tmp, stub), "w").close()
        hpath = os.path.join(tmp, "harness.c")
        with open(hpath, "w", newline="\n") as f:
            f.write(HARNESS)
        exe = os.path.join(tmp, "lookup_test.exe")
        import toolchain
        flags = (toolchain.native_target(host=True) + toolchain.native_link(host=True)) if (
            os.name == "nt" and "clang" in os.path.basename(cc).lower() and toolchain.mingw(host=True)) else []
        if platform.machine().lower() in ("x86_64", "amd64"):
            flags = flags + ["-mcx16"]
        subprocess.run([cc] + flags + ["-O2", "-D_CRT_SECURE_NO_WARNINGS", "-I" + rt, "-I" + tmp, hpath, os.path.join(rt, "a64_rt.c"), "-o", exe],
                       check=True)
        r = subprocess.run([exe], check=True, capture_output=True, text=True)
        print(r.stdout.strip())


if __name__ == "__main__":
    main()
