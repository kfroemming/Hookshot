"""Compile every guarded NVN memory-pool accessor and call it with no pool.

The crash this guards: while Kakariko changed from day to night, the OptimizeChangeBanc thread called
nvnMemoryPoolGetFlags(NULL); the HLE read flags at A64_MEM + 4 (guest 0x4) and took an access violation.
P(0) returns NULL for a 0 argument, but dereferencing it is undefined behaviour, so the compiler may fold the
check away (and did: the shipped code read 0x100000000004).  The fix guards before the dereference.

Every accessor that checks no_pool is covered here: flags, size, map, buffer address and invalidate mapped range.
The fixture is built from the actual function bodies in host/nvn_native.c, at -O2.  With the pre-fix source the
null calls crash the fixture; with the fix they answer 0 (or return without touching anything) and a real pool
still answers with its flags, size, CPU mapping and GPU address.

python tests/test_nvn_null_pool.py [--cc clang] [--source host/nvn_native.c]
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

RUN_ALL_ARGS = ["--cc", "clang"]

ROOT = Path(__file__).resolve().parents[1]


def block(text, marker):
    """The source text of the function or macro block starting at marker, braces balanced."""
    start = text.index(marker)
    end = text.index("{", start) + 1
    depth = 1
    while depth:
        depth += (text[end] == "{") - (text[end] == "}")
        end += 1
    return text[start:end]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cc", default="clang", help="C compiler (clang or gcc)")
    p.add_argument("--source", default=str(ROOT / "host" / "nvn_native.c"), type=Path,
                   help="nvn_native.c to test (the pre-fix file shows the crash)")
    a = p.parse_args()

    source = a.source.resolve().read_text(encoding="utf-8")
    try:
        guard = block(source, "static int no_pool(Ctx *c, const char *what)")
    except ValueError:
        guard = ""   # the pre-fix source has no guard
    flags = block(source, "NV(nvnMemoryPoolGetFlags)")
    size = block(source, "NV(nvnMemoryPoolGetSize)")
    map_ = block(source, "NV(nvnMemoryPoolMap)")
    address = block(source, "NV(nvnMemoryPoolGetBufferAddress)")
    invalidate = block(source, "NV(nvnMemoryPoolInvalidateMappedRange)")
    init_pool = block(source, "NV(nvnMemoryPoolInitialize)")
    fin_pool = block(source, "NV(nvnMemoryPoolFinalize)")

    fixture = r'''#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int32_t LONG;
typedef struct { uint64_t x[32]; } Ctx;
typedef struct {
    uint32_t magic, flags;
    uint64_t mem;
    uint64_t size, gpu;
    void *vmap;
} nvn_pool;
#define GP(a) ((void *)(uintptr_t)(a))
#define P(i) ((void *)(c->x[i] ? GP(c->x[i]) : NULL))
#define RET(v) (c->x[0] = (uint64_t)(v))
#define NV(name) __attribute__((noinline)) static void n_##name(Ctx *c, void *u_)
#define NVN_MAGIC(a, b, c, d) ((uint32_t)(a) | (uint32_t)(b) << 8 | (uint32_t)(c) << 16 | (uint32_t)(d) << 24)
#define NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS 0x1
#define NVN_MEMORY_POOL_FLAGS_VIRTUAL 0x10
#define VPAGE 0x10000ULL
#define VBASE (1ULL << 40)
typedef struct {
    void *dev;
    uint64_t mem, size;
    uint32_t flags;
} nvn_pool_builder;
struct nvn_vmap {
    uint64_t gpu, size, *page;
    uint32_t *run;
    struct nvn_vmap *next;
};
static struct nvn_vmap *vmaps, *dead_vmaps;
static uint64_t next_vbase = VBASE;
static int vmap_lock, vmap_gen;
#define AcquireSRWLockExclusive(p) ((void)(p))
#define ReleaseSRWLockExclusive(p) ((void)(p))
#define InterlockedIncrement(p) (++*(p))
#define OLOG(...) ((void)0)
#define U32(i) ((uint32_t)c->x[i])
static struct nvn_vmap *pool_vmap(const nvn_pool *o) { (void)o; return NULL; }
static void gw(uint64_t a, uint64_t b) { (void)a; (void)b; }
static int tracked_add, tracked_rem, memsplit_add, memsplit_rem, flags_sent, fin_sent;
static uint32_t last_flags_sent;
static void hos_gpu_track(uint64_t a, uint64_t b, int on) { (void)a; (void)b; if (on) tracked_add++; else tracked_rem++; }
static void rx_nvn_pool_created(uint64_t a, uint64_t b) { (void)a; (void)b; }
static void rx_nvn_vmap_changing(uint64_t a, uint64_t b) { (void)a; (void)b; }
void hos_prompts_pool(uint64_t a, uint64_t b) { (void)a; (void)b; }
void hos_prompts_pool_gone(uint64_t a) { (void)a; }
void hos_memsplit_pool(uint64_t a, uint64_t b, uint32_t f, int add) {
    (void)a; (void)b; (void)f;
    if (add) memsplit_add++; else memsplit_rem++;
}
void rx_nvn_pool_flags(uint64_t a, uint64_t b, uint32_t f) { (void)a; (void)b; flags_sent++; last_flags_sent = f; }
void rx_nvn_pool_finalized(uint64_t a, uint64_t b) { (void)a; (void)b; fin_sent++; }
static int logs;
static void hos_log(const char *fmt, ...) { (void)fmt; logs++; }
static void die(const char *fmt, ...) { (void)fmt; }
static uint64_t h2g(void *p) { return (uint64_t)(uintptr_t)p; }
#define RETP(p) RET(h2g(p))
#define U64(i) (c->x[i])
static void rx_nvn_invalidate(uint64_t a, uint64_t b) { (void)a; (void)b; }
''' + guard + "\n" + init_pool + "\n" + fin_pool + "\n" + flags + "\n" + size + "\n" + map_ + "\n" + address + "\n" + invalidate + r'''
int main(void) {
    Ctx c;
    memset(&c, 0, sizeof c);

    /* Before the guard these crash: P(0) is NULL and the accessor reads through it. */
    n_nvnMemoryPoolGetFlags(&c, NULL);
    if (c.x[0] != 0) {
        fprintf(stderr, "FAIL: flags of no memory pool = %#llx\n", (unsigned long long)c.x[0]);
        return 1;
    }
    n_nvnMemoryPoolGetSize(&c, NULL);
    if (c.x[0] != 0) {
        fprintf(stderr, "FAIL: size of no memory pool = %#llx\n", (unsigned long long)c.x[0]);
        return 1;
    }
    n_nvnMemoryPoolMap(&c, NULL);
    if (c.x[0] != 0) {
        fprintf(stderr, "FAIL: map of no memory pool = %#llx\n", (unsigned long long)c.x[0]);
        return 1;
    }
    n_nvnMemoryPoolGetBufferAddress(&c, NULL);
    if (c.x[0] != 0) {
        fprintf(stderr, "FAIL: buffer address of no memory pool = %#llx\n", (unsigned long long)c.x[0]);
        return 1;
    }
    n_nvnMemoryPoolInvalidateMappedRange(&c, NULL);

    /* A real pool still answers as before. */
    nvn_pool pool;
    memset(&pool, 0, sizeof pool);
    pool.magic = NVN_MAGIC('P', 'O', 'O', 'L');
    pool.flags = 0x40;
    pool.mem = 0x1234;
    pool.size = 0x2000;
    pool.gpu = 0x5678;
    c.x[0] = (uint64_t)(uintptr_t)&pool;
    n_nvnMemoryPoolGetFlags(&c, NULL);
    if (c.x[0] != 0x40) {
        fprintf(stderr, "FAIL: flags of a real pool = %#llx\n", (unsigned long long)c.x[0]);
        return 1;
    }
    c.x[0] = (uint64_t)(uintptr_t)&pool;
    n_nvnMemoryPoolGetSize(&c, NULL);
    if (c.x[0] != 0x2000) {
        fprintf(stderr, "FAIL: size of a real pool = %#llx\n", (unsigned long long)c.x[0]);
        return 1;
    }
    c.x[0] = (uint64_t)(uintptr_t)&pool;
    n_nvnMemoryPoolMap(&c, NULL);
    if (c.x[0] != 0x1234) {
        fprintf(stderr, "FAIL: map of a real pool = %#llx\n", (unsigned long long)c.x[0]);
        return 1;
    }
    c.x[0] = (uint64_t)(uintptr_t)&pool;
    n_nvnMemoryPoolGetBufferAddress(&c, NULL);
    if (c.x[0] != 0x5678) {
        fprintf(stderr, "FAIL: buffer address of a real pool = %#llx\n", (unsigned long long)c.x[0]);
        return 1;
    }
    c.x[0] = (uint64_t)(uintptr_t)&pool;
    n_nvnMemoryPoolInvalidateMappedRange(&c, NULL);

    /* Lifecycle hooks: Initialize notifies memsplit + renderer flags; Finalize notifies once, never on NULL or double-finalize. */
    memset(&c, 0, sizeof c);
    n_nvnMemoryPoolFinalize(&c, NULL);
    if (memsplit_rem != 0 || fin_sent != 0) {
        fprintf(stderr, "FAIL: null pool finalize notified lifecycle hooks (%d, %d)\n", memsplit_rem, fin_sent);
        return 1;
    }
    nvn_pool_builder b;
    memset(&b, 0, sizeof b);
    b.mem = 0x20000000ULL;
    b.size = 0x40000ULL;
    b.flags = 0x24U;
    nvn_pool live;
    memset(&live, 0, sizeof live);
    c.x[0] = (uint64_t)(uintptr_t)&live;
    c.x[1] = (uint64_t)(uintptr_t)&b;
    n_nvnMemoryPoolInitialize(&c, NULL);
    if (memsplit_add != 1 || flags_sent != 1 || last_flags_sent != 0x24U) {
        fprintf(stderr, "FAIL: Initialize did not notify hos_memsplit_pool/rx_nvn_pool_flags (memsplit=%d flags=%d)\n",
                memsplit_add, flags_sent);
        return 1;
    }
    c.x[0] = (uint64_t)(uintptr_t)&live;
    n_nvnMemoryPoolFinalize(&c, NULL);
    if (memsplit_rem != 1 || fin_sent != 1) {
        fprintf(stderr, "FAIL: Finalize did not notify hos_memsplit_pool/rx_nvn_pool_finalized (memsplit=%d fin=%d)\n",
                memsplit_rem, fin_sent);
        return 1;
    }
    /* Double-finalize must be a no-op so recycled pool memory is not untracked again. */
    c.x[0] = (uint64_t)(uintptr_t)&live;
    n_nvnMemoryPoolFinalize(&c, NULL);
    if (memsplit_rem != 1 || fin_sent != 1 || tracked_rem != 1) {
        fprintf(stderr, "FAIL: second Finalize notified lifecycle hooks again (memsplit=%d fin=%d track=%d)\n",
                memsplit_rem, fin_sent, tracked_rem);
        return 1;
    }
    puts("PASS: null/double pool finalize safe; real pool lifecycle hooks fire once on Initialize and Finalize");
    return 0;
}
'''

    cc = shutil.which(a.cc)
    if not cc:
        raise SystemExit("test_nvn_null_pool: no C compiler %r (pass --cc)" % a.cc)
    with tempfile.TemporaryDirectory(prefix="nvn-null-pool-") as temp:
        d = Path(temp)
        cpp = d / "fixture.c"
        exe = d / "fixture.exe"
        cpp.write_text(fixture, encoding="utf-8")
        subprocess.run([cc, "-std=c11", "-O2", "-fno-strict-aliasing", str(cpp), "-o", str(exe)], check=True)
        result = subprocess.run([str(exe)], capture_output=True, text=True)
        if result.returncode != 0:
            print(result.stdout, end="")
            print(result.stderr, end="")
            raise SystemExit("test_nvn_null_pool: a null-pool accessor crashed (exit %d); the source dereferences "
                             "the null pool" % result.returncode)
        print(result.stdout, end="")


if __name__ == "__main__":
    main()
