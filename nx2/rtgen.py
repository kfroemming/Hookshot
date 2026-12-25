"""a64-kit's guest model (rt/a64.h, rt/a64_rt.c) with a 64-bit guest window, written next to the lifted code.

a64-kit maps all guest memory below 4 GB (`A64_MEM + (uint32_t)addr`): its own loader picks every address. MKW
does not fit: a 39-bit address space, ~9.5 GiB of planned memory on the 12 GB layout, 2x 5.7 GiB sparse GPU
regions. With A64_ADDR64 (defined by the generated header) an access is `A64_MEM + addr` over a reservation of the
whole 39-bit space (Eden's fastmem arena, or our own), and lookups of code addresses refuse anything above 4 GB
instead of truncating it (code always lies below: Eden loads it at 0x80000000).

It also adds the interrupt flag and A64_POLL that nx2/poll.py's loop-header polls use.

The changes are text substitutions on the vendored files, each required to match exactly once, so a refreshed
a64-kit that moved these lines fails here loudly instead of silently keeping the 32-bit window.
"""
import os

import kit

POLL_DECL = r"""
/* (nx2/poll.py) loop back-edge interrupt polls: A64_POLLING builds clear c->poll and call a64_poll_cur, the backend's,
   when it is set. The call is handed nothing on purpose: the context parameter is noescape (A64_NOESC) and never
   captured, so a call with no pointer argument cannot touch *c, and the compiler keeps guest registers in host registers
   across the loop. (a64_poll(c), the old form, made every loop body reload and store them: a call that takes c may change
   any of it.) The poll sits before the backward goto, after the body's stores: at the loop header, a call C cannot mark
   as returning (LLVM's willreturn) left the stores after it not guaranteed to execute, and nothing was promoted.
   a64_poll_cur finds the thread's context itself (host/mkw_glue.c, hos_ctx). A64_POLL_CTX keeps the old form for the
   emulator-hosted DLL (nx2/rt/eden_shim.c), whose host's poll takes the context. */
void a64_poll(Ctx *A64_NOESC c);
void a64_poll_cur(void);
#if defined(A64_POLLING) && defined(A64_POLL_CTX)
#define A64_POLL(c) do { if (__builtin_expect(__atomic_load_n(&(c)->poll, __ATOMIC_RELAXED) != 0, 0)) a64_poll(c); } while (0)
#elif defined(A64_POLLING)
#define A64_POLL(c) do { if (__builtin_expect(__atomic_load_n(&(c)->poll, __ATOMIC_RELAXED) != 0, 0)) { \
    __atomic_store_n(&(c)->poll, 0, __ATOMIC_RELAXED); a64_poll_cur(); } } while (0)
#else
#define A64_POLL(c) ((void)0)
#endif"""

ADDR64 = r"""#ifndef A64_ADDR64
#define A64_ADDR64 1   /* (nx2/rtgen.py: 64-bit guest window) */
#endif
#if A64_ADDR64
#define A64_PTR(a) (A64_MEM + (uint64_t)(a))
#define A64_DIRTY_PAGES (1ull << 27)   /* (nx2/rtgen.py) A64_WRITE_TRACK: a mark per 4 KB page of the 512 GB window */
#else
#define A64_DIRTY_PAGES (1ull << 20)
#define A64_PTR(a) (A64_MEM + (uint32_t)(a))
#endif"""

RET_MISMATCH = ("void a64_ret_mismatch(Ctx *A64_NOESC c, uint64_t pc);         "
                "/* RET to something other than the caller (debug builds) */")
THREAD = "    void *thread;               /* the OS layer's thread object */\n} GuestContext;"
LOOKUP_OLD = r"""A64Fn a64_lookup(uint64_t addr) {
    if (addr >> 32 || !addr) return NULL;
    uint32_t a = (uint32_t)addr, lo = 0, hi = a64_fn_count;
    uint64_t *slot = &lookup_cache[(a >> 2 ^ a >> 20) & 0x3FFFF];
    const uint64_t e = __atomic_load_n(slot, __ATOMIC_RELAXED);
    const intptr_t anchor = (intptr_t)&a64_lookup;
    if ((uint32_t)(e >> 32) == a) return (int32_t)(uint32_t)e == A64_NO_FN ? NULL : (A64Fn)(anchor + (int32_t)(uint32_t)e);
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
        if (delta == (int32_t)delta && (int32_t)delta != A64_NO_FN)
            __atomic_store_n(slot, (uint64_t)a << 32 | (uint32_t)(int32_t)delta, __ATOMIC_RELAXED);
        return h;
    }
    /* (remembered too: calls into the OS layer's other host calls searched the whole table each time) */
    __atomic_store_n(slot, (uint64_t)a << 32 | (uint32_t)A64_NO_FN, __ATOMIC_RELAXED);
    return NULL;
}"""

LOOKUP_NEW = r"""/* Read-only open-addressed hash table over a64_fn_addr[0..a64_fn_count), built once on first lookup so megamorphic BLR
   sites neither contend on lookup_cache across worker threads nor fall into a 19-step L3-missing binary search. */
static uint64_t *a64_fn_ht;
static uint32_t a64_fn_ht_mask;
static int a64_fn_ht_state;

static void a64_fn_ht_init(void) {
    int expected = 0;
    if (!__atomic_compare_exchange_n(&a64_fn_ht_state, &expected, 1, 0, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) return;
    uint32_t cap = 64;
    while ((uint64_t)cap <= (uint64_t)a64_fn_count * 2ULL ||
           ((uint64_t)cap < (uint64_t)a64_fn_count * 4ULL && cap < (1u << 23)))
        cap <<= 1;
    uint64_t *ht = (uint64_t *)calloc(cap, sizeof(uint64_t));
    if (!ht) {
        __atomic_store_n(&a64_fn_ht_state, -1, __ATOMIC_RELEASE);
        return;
    }
    const uint32_t mask = cap - 1;
    for (uint32_t i = 0; i < a64_fn_count; i++) {
        const uint32_t a = a64_fn_addr[i];
        if (!a) continue;
        uint32_t h = ((a * 0x9E3779B1u) ^ (a >> 16)) & mask;
        while (ht[h]) h = (h + 1) & mask;
        ht[h] = ((uint64_t)a << 32) | i;
    }
    a64_fn_ht = ht;
    a64_fn_ht_mask = mask;
    __atomic_store_n(&a64_fn_ht_state, 2, __ATOMIC_RELEASE);
}

A64Fn a64_lookup(uint64_t addr) {
    if (addr >> 32 || !addr) return NULL;
    const uint32_t a = (uint32_t)addr;
    int st = __atomic_load_n(&a64_fn_ht_state, __ATOMIC_ACQUIRE);
    if (__builtin_expect(st == 0, 0)) {
        a64_fn_ht_init();
        st = __atomic_load_n(&a64_fn_ht_state, __ATOMIC_ACQUIRE);
    }
    if (__builtin_expect(st == 2, 1)) {
        const uint64_t *ht = a64_fn_ht;
        const uint32_t mask = a64_fn_ht_mask;
        for (uint32_t h = ((a * 0x9E3779B1u) ^ (a >> 16)) & mask;; h = (h + 1) & mask) {
            const uint64_t he = ht[h];
            if ((uint32_t)(he >> 32) == a) return a64_fn_ptr[(uint32_t)he];
            if (!he) break;
        }
    } else {
        uint32_t lo = 0, hi = a64_fn_count;
        while (lo < hi) {
            uint32_t mid = (lo + hi) >> 1;
            if (a64_fn_addr[mid] < a) lo = mid + 1;
            else hi = mid;
        }
        if (lo < a64_fn_count && a64_fn_addr[lo] == a) return a64_fn_ptr[lo];
    }
    uint64_t *slot = &lookup_cache[((a * 0x9E3779B1u) ^ (a >> 16)) & 0x3FFFF];
    const uint64_t e = __atomic_load_n(slot, __ATOMIC_RELAXED);
    const intptr_t anchor = (intptr_t)&a64_lookup;
    if ((uint32_t)(e >> 32) == a) return (int32_t)(uint32_t)e == A64_NO_FN ? NULL : (A64Fn)(anchor + (int32_t)(uint32_t)e);
    A64Fn h = a64_lookup_host(addr);
    if (h) {
        const intptr_t delta = (intptr_t)h - anchor;
        if (delta == (int32_t)delta && (int32_t)delta != A64_NO_FN)
            __atomic_store_n(slot, (uint64_t)a << 32 | (uint32_t)(int32_t)delta, __ATOMIC_RELAXED);
        return h;
    }
    /* (remembered too: calls into the OS layer's other host calls searched the whole table each time) */
    __atomic_store_n(slot, (uint64_t)a << 32 | (uint32_t)A64_NO_FN, __ATOMIC_RELAXED);
    return NULL;
}"""
# (the soft write watch's table at the window's size, the address masked into it: a stray pointer marks a wrong
# page, never memory past the table)
MARK_NATIVE = r"""extern uint8_t a64_dirty[1u << 20];
/* (Tried 2026-10-21: reading a mark first and writing it only when clear, against cache lines moving between cores:
   game threads +1.1 ms a frame, the code 18 MB bigger. Not kept.) */
#define A64_MARK(a, n) (__atomic_store_n(&a64_dirty[(uint32_t)(a) >> 12], 1, __ATOMIC_RELEASE), \
                        __atomic_store_n(&a64_dirty[(uint32_t)((a) + (n) - 1) >> 12], 1, __ATOMIC_RELEASE))"""
MARK_NATIVE_64 = r"""extern uint8_t a64_dirty[A64_DIRTY_PAGES];
/* (Tried 2026-10-21: reading a mark first and writing it only when clear, against cache lines moving between cores:
   game threads +1.1 ms a frame, the code 18 MB bigger. Not kept.) */
#define A64_DIRTY_AT(a) (((uint64_t)(a) >> 12) & (A64_DIRTY_PAGES - 1))
#if defined(A64_DIRTY_L2)
extern uint8_t a64_dirty_l2[(A64_DIRTY_PAGES + 255) >> 8];
#define A64_MARK_PAGE(p) (__atomic_store_n(&a64_dirty[(p)], 1, __ATOMIC_RELEASE), \
                          __atomic_store_n(&a64_dirty_l2[(p) >> 8], 1, __ATOMIC_RELEASE))
#else
#define A64_MARK_PAGE(p) __atomic_store_n(&a64_dirty[(p)], 1, __ATOMIC_RELEASE)
#endif
#define A64_MARK_SPAN(a, n) ((__builtin_constant_p(n) && (n) <= 1) ? \
                             (void)A64_MARK_PAGE(A64_DIRTY_AT(a)) : \
                             (void)(A64_MARK_PAGE(A64_DIRTY_AT(a)), A64_MARK_PAGE(A64_DIRTY_AT((a) + (n) - 1))))
#if defined(A64_MARK_BITMAP)
/* (local, build.py RX_MARK_BITMAP: host/mark_bitmap.c) only a store that starts on a GPU page marks: a bit per page the host
   sets when a GPU mapping is made, and for the page before it too, so that a store crossing into a mapping from the page
   before is caught by its first byte; read-only on the store path */
extern uint8_t a64_gpu_pages[A64_DIRTY_PAGES / 8];
#define A64_GPU_PAGE(a) ((a64_gpu_pages[A64_DIRTY_AT(a) >> 3] >> (A64_DIRTY_AT(a) & 7)) & 1)
#define A64_MARK(a, n) (A64_GPU_PAGE(a) ? A64_MARK_SPAN(a, n) : (void)0)
#else
#define A64_MARK(a, n) A64_MARK_SPAN(a, n)
#endif"""

SUBST = {
    "a64.h": [
        (THREAD, THREAD.replace("\n} GuestContext;", "\n    uint32_t poll;              "
                                "/* (nx2/rtgen.py) interrupt request: A64_POLL clears it and calls a64_poll_cur when set */\n} GuestContext;")),
        (RET_MISMATCH, RET_MISMATCH + POLL_DECL),
        ("#define A64_PTR(a) (A64_MEM + (uint32_t)(a))", ADDR64),
        (MARK_NATIVE, MARK_NATIVE_64),
    ],
    "a64_rt.c": [
        (LOOKUP_OLD, LOOKUP_NEW),
        ("uint8_t a64_dirty[1u << 20];",
         "uint8_t a64_dirty[A64_DIRTY_PAGES];\nuint8_t a64_dirty_l2[(A64_DIRTY_PAGES + 255) >> 8];"),
    ],
}


def write(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for name, subs in SUBST.items():
        text = open(os.path.join(kit.KIT, "rt", name), encoding="utf-8").read()
        for old, new in subs:
            n = text.count(old)
            if n != 1:
                raise SystemExit("rtgen: %r found %d times in a64-kit rt/%s (expected once): update nx2/rtgen.py"
                                 % (old[:60], n, name))
            text = text.replace(old, new)
        head = "/* Generated by mkw-recomp nx2/rtgen.py from a64-kit rt/%s (64-bit guest window). Do not edit. */\n" % name
        with open(os.path.join(out_dir, name), "w", newline="\n", encoding="utf-8") as f:
            f.write(head + text)
    return out_dir
