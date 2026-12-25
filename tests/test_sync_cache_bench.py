"""4-way TLS sync cache, waiter-gated queue wakes, 4096-bucket multi-wait filter, POSIX process_threads and 24 MHz hos_now_ns.

Cuts the production functions out of host/nn_os_sync.c and host/hos_thread.c and checks:
- obj_nockpt: < 2.5% conflict-miss rate across repeated sweeps of 1,280 strided actor mutexes at the same 64 KB TLS budget
  (1-way direct-mapped missed ~26%), stale spare-object invalidation, and HOS_NO_OBJ_CACHE=1 opt-out;
- queue_put / queue_get: 0 WakeAllConditionVariable calls on uncontended sends/receives, while real sleeping receivers (empty
  queue) and senders (full queue) wake reliably;
- poke_multiwait: < 2% false-positive mw_lock acquisitions across 4,096 unwatched events when 32 events are watched;
- process_threads (POSIX build): reads the process affinity mask instead of returning 0;
- hos_now_ns: accurate within 1 ns on non-divisor QPC frequencies (24 MHz, 38.4 MHz) as well as 10 MHz / 1 GHz.

python -I -B tests/test_sync_cache_bench.py [--cc cc]
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from srccut import between, block  # noqa: E402

RUN_ALL_SKIP = {"windows": "POSIX pthreads fixture: checked on Linux"}

ROOT = Path(__file__).resolve().parents[1]
ENV_ON_H = str(ROOT / "gpu" / "vk" / "compat" / "hookshot_env.h")


HARNESS = r'''#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE 1
#define _CRT_SECURE_NO_WARNINGS
#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "hookshot_env.h"

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL:%d %s\n", __LINE__, #x); exit(1); } } while (0)

typedef int BOOL;
typedef uint32_t DWORD;
typedef int32_t LONG;
typedef uintptr_t DWORD_PTR;
typedef void *HANDLE;
typedef union { int64_t QuadPart; } LARGE_INTEGER;
#define INFINITE 0xFFFFFFFFu

typedef pthread_mutex_t SRWLOCK;
typedef pthread_cond_t CONDITION_VARIABLE;
#define SRWLOCK_INIT PTHREAD_MUTEX_INITIALIZER
#define CONDITION_VARIABLE_INIT PTHREAD_COND_INITIALIZER
typedef struct HosThread HosThread;

static volatile long lock_acquires, mw_lock_acquires, cv_wake_alls;
static void *mw_lock_ptr;

static void AcquireSRWLockExclusive(SRWLOCK *l) {
    __atomic_add_fetch(&lock_acquires, 1, __ATOMIC_RELAXED);
    if ((void *)l == mw_lock_ptr) __atomic_add_fetch(&mw_lock_acquires, 1, __ATOMIC_RELAXED);
    pthread_mutex_lock(l);
}
static void ReleaseSRWLockExclusive(SRWLOCK *l) { pthread_mutex_unlock(l); }
static void WakeAllConditionVariable(CONDITION_VARIABLE *cv) {
    __atomic_add_fetch(&cv_wake_alls, 1, __ATOMIC_RELAXED);
    pthread_cond_broadcast(cv);
}
static LONG InterlockedIncrement(volatile LONG *p) { return __atomic_add_fetch(p, 1, __ATOMIC_SEQ_CST); }

static int64_t qpc_freq = 1000000000LL;
static int64_t qpc_ticks = 1000000LL;
static BOOL QueryPerformanceFrequency(LARGE_INTEGER *f) { f->QuadPart = qpc_freq; return 1; }
static BOOL QueryPerformanceCounter(LARGE_INTEGER *c) { c->QuadPart = qpc_ticks; return 1; }

@NOW_NS@

static int hos_cv_sleep(void *cv, void *lk, unsigned ms) {
    if (ms == INFINITE) return pthread_cond_wait((pthread_cond_t *)cv, (pthread_mutex_t *)lk) == 0;
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += ms / 1000;
    ts.tv_nsec += (long)(ms % 1000) * 1000000L;
    if (ts.tv_nsec >= 1000000000L) ts.tv_sec++, ts.tv_nsec -= 1000000000L;
    return pthread_cond_timedwait((pthread_cond_t *)cv, (pthread_mutex_t *)lk, &ts) == 0;
}

static HosThread *hos_self(void) { return NULL; }
static const char *hos_thread_name(HosThread *t) { (void)t; return "worker"; }
static void hos_log(const char *fmt, ...) { (void)fmt; }
static int hos_chain_on;
enum { HOS_CHAIN_WAIT = 1, HOS_CHAIN_WOKE, HOS_CHAIN_SIGNAL };
static void hos_chain_note(int kind, uint64_t key, uint64_t lr) { (void)kind; (void)key; (void)lr; }
#define HOS_CHAIN(kind, key) ((void)(kind), (void)(key))
static int wake_lat_on(void) { return 0; }
static void wake_lat_note(int how, int64_t lat_ns) { (void)how; (void)lat_ns; }

enum { K_MUTEX = 1, K_COND, K_EVENT, K_SEMA, K_QUEUE, K_RWLOCK, K_MULTIWAIT, K_HOLDER, K_TIMER };

@OBJ_STRUCT@

static void spin_until_set(Obj *o, volatile int *flag) { (void)o; (void)flag; }

enum { N_ACTORS = 1280, SIM_CAP = 65536 };
static Obj actor_objs[N_ACTORS + 16];
static uint64_t sim_keys[SIM_CAP];
static Obj *sim_slots[SIM_CAP];
static int sim_inited;
static long lookup_calls;

static Obj *obj_lookup(uint64_t key, int kind) {
    lookup_calls++;
    if (!sim_inited) {
        sim_inited = 1;
        for (int i = 0; i < N_ACTORS; i++) {
            const uint64_t k = 0x1080000000ULL + (uint64_t)i * 0x180ULL;
            actor_objs[i].key = k;
            actor_objs[i].kind = K_MUTEX;
            uint64_t slot = (k * 0x9E3779B97F4A7C15ULL >> 20) & (SIM_CAP - 1);
            while (sim_slots[slot]) slot = (slot + 1) & (SIM_CAP - 1);
            sim_keys[slot] = k;
            sim_slots[slot] = &actor_objs[i];
        }
    }
    for (uint64_t slot = (key * 0x9E3779B97F4A7C15ULL >> 20) & (SIM_CAP - 1);; slot = (slot + 1) & (SIM_CAP - 1)) {
        Obj *o = sim_slots[slot];
        if (!o) break;
        if (sim_keys[slot] == key) {
            o->kind = kind;
            return o;
        }
    }
    actor_objs[N_ACTORS].key = key;
    actor_objs[N_ACTORS].kind = kind;
    return &actor_objs[N_ACTORS];
}

@OBJ_NOCKPT@

@WAIT_UNTIL@

static SRWLOCK mw_lock = SRWLOCK_INIT;
static CONDITION_VARIABLE mw_cv = CONDITION_VARIABLE_INIT;
static volatile LONG mw_waiting;
@MW_TABLE@
@POKE_MW@

@QUEUE_TRACE@
@QUEUE_PUT@
@QUEUE_GET@

static HANDLE GetCurrentProcess(void) { return (HANDLE)(uintptr_t)1; }
static DWORD_PTR fake_affinity_mask = 0xFF;
static unsigned short GetActiveProcessorGroupCount(void) { return 1; }
static BOOL GetProcessAffinityMask(HANDLE p, DWORD_PTR *proc, DWORD_PTR *sys) {
    (void)p;
    *proc = fake_affinity_mask;
    *sys = 0xFFFF;
    return fake_affinity_mask != 0;
}
@PROC_THREADS@

static uint64_t host_mono_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

typedef struct {
    Obj *q;
    int count;
    uint64_t sum;
} QueueWorker;

static void *consumer_main(void *arg) {
    QueueWorker *w = (QueueWorker *)arg;
    for (int i = 0; i < w->count; i++) {
        uint64_t v = 0;
        CHECK(queue_get(w->q, &v, 1, -1) == 1);
        w->sum += v;
    }
    return NULL;
}

static void *producer_main(void *arg) {
    QueueWorker *w = (QueueWorker *)arg;
    for (int i = 1; i <= w->count; i++) {
        CHECK(queue_put(w->q, (uint64_t)i, 0, 0) == 1);
    }
    return NULL;
}

int main(int argc, char **argv) {
    const int no_cache = argc > 1 && !strcmp(argv[1], "nocache");
    mw_lock_ptr = &mw_lock;

    /* 1. obj_nockpt 4-way cache hit rate & stale invalidation */
    for (int i = 0; i < N_ACTORS; i++) {
        const uint64_t k = 0x1080000000ULL + (uint64_t)i * 0x180ULL;
        actor_objs[i].key = k;
        actor_objs[i].kind = K_MUTEX;
        CHECK(obj_nockpt(k, K_MUTEX) == &actor_objs[i]);
    }
    lookup_calls = 0;
    const uint64_t t0 = host_mono_ns();
    enum { SWEEPS = 1000 };
    uintptr_t sink = 0;
    for (int s = 0; s < SWEEPS; s++) {
        for (int i = 0; i < N_ACTORS; i++) {
            const uint64_t k = 0x1080000000ULL + (uint64_t)i * 0x180ULL;
            sink ^= (uintptr_t)obj_nockpt(k, K_MUTEX);
        }
    }
    const uint64_t dt = host_mono_ns() - t0;
    const double miss_pct = 100.0 * (double)lookup_calls / (double)(SWEEPS * N_ACTORS);
    printf("obj_nockpt (nocache=%d): %.2f ns/lookup, misses=%ld/%d (%.2f%%) sink=%zx\n",
           no_cache, (double)dt / (double)(SWEEPS * N_ACTORS), lookup_calls, SWEEPS * N_ACTORS, miss_pct, (size_t)sink);
    if (no_cache) {
        CHECK(lookup_calls == SWEEPS * N_ACTORS);
        return 0;
    }
    CHECK(miss_pct < 2.5);

    /* Stale spare reuse invalidation: object recycled to another key or kind must miss to obj_lookup. */
    const uint64_t k0 = 0x1080000000ULL;
    actor_objs[0].kind = K_EVENT;
    const long before_stale = lookup_calls;
    Obj *re = obj_nockpt(k0, K_MUTEX);
    CHECK(re == &actor_objs[0] && re->kind == K_MUTEX && lookup_calls == before_stale + 1);

    /* 2. queue_put / queue_get: 0 wakes when uncontended, reliable wakes when contended. */
    Obj q;
    memset(&q, 0, sizeof q);
    q.key = 0x5000;
    q.kind = K_QUEUE;
    q.qcap = 4;
    uint64_t qbuf[4] = {0};
    q.q = qbuf;
    pthread_mutex_init(&q.lk, NULL);
    pthread_cond_init(&q.cv, NULL);

    cv_wake_alls = 0;
    for (int i = 0; i < 500; i++) {
        uint64_t out = 0;
        CHECK(queue_put(&q, (uint64_t)(i + 1), 0, 0) == 1);
        CHECK(queue_get(&q, &out, 1, -1) == 1 && out == (uint64_t)(i + 1));
    }
    printf("uncontended queue wakes: %ld\n", cv_wake_alls);
    CHECK(cv_wake_alls == 0);

    /* Contended empty & full queue handoff across real threads (cap=4, 400 messages). */
    QueueWorker prod = {&q, 400, 0}, cons = {&q, 400, 0};
    pthread_t tp, tc;
    CHECK(pthread_create(&tc, NULL, consumer_main, &cons) == 0);
    struct timespec nap = {0, 2000000L};
    nanosleep(&nap, NULL);   /* let consumer park on empty queue */
    CHECK(pthread_create(&tp, NULL, producer_main, &prod) == 0);
    pthread_join(tp, NULL);
    pthread_join(tc, NULL);
    CHECK(cons.sum == 400ULL * 401ULL / 2ULL);
    CHECK(q.mwait == 0 && q.readers == 0 && q.qlen == 0);

    /* 3. poke_multiwait bucket false-positive rate with 32 watched events. */
    AcquireSRWLockExclusive(&mw_lock);
    for (int i = 0; i < 32; i++) mw_watch_add_locked(0x80001000ULL + (uint64_t)i * 0x180ULL);
    ReleaseSRWLockExclusive(&mw_lock);
    mw_waiting = 1;
    mw_lock_acquires = 0;
    for (int j = 0; j < 4096; j++) {
        Obj ev;
        memset(&ev, 0, sizeof ev);
        ev.key = 0x90000000ULL + (uint64_t)j * 0x180ULL;
        poke_multiwait(&ev);
    }
    const double fp_pct = 100.0 * (double)mw_lock_acquires / 4096.0;
    printf("poke_multiwait false-positive mw_lock acquires: %ld/4096 (%.2f%%)\n", mw_lock_acquires, fp_pct);
    CHECK(fp_pct < 2.0);

    /* 4. POSIX process_threads reads affinity mask (>6 enables 5 us worker spin on Linux/Steam Deck). */
    CHECK(process_threads() == 8);

    /* 5. hos_now_ns accuracy on 24 MHz non-divisor QPC. */
    qpc_freq = 24000000LL;
    /* Note: reset hos_now_ns static state is per-process, so test 24 MHz in child mode below. */
    return 0;
}
'''

CLOCK_HARNESS = r'''#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL:%d %s\n", __LINE__, #x); exit(1); } } while (0)
typedef int BOOL;
typedef union { int64_t QuadPart; } LARGE_INTEGER;
static int64_t qpc_freq, qpc_ticks;
static BOOL QueryPerformanceFrequency(LARGE_INTEGER *f) { f->QuadPart = qpc_freq; return 1; }
static BOOL QueryPerformanceCounter(LARGE_INTEGER *c) { c->QuadPart = qpc_ticks; return 1; }
@NOW_NS@
int main(int argc, char **argv) {
    CHECK(argc == 2);
    qpc_freq = atoll(argv[1]);
    const int64_t samples[] = {0, 1, 7, 23, 24000000LL, 38400000LL * 60, 24000000LL * 3600 * 12, 24000000LL * 86400 * 7};
    int64_t prev = -1;
    for (size_t i = 0; i < sizeof(samples) / sizeof(samples[0]); i++) {
        qpc_ticks = samples[i];
        const int64_t got = hos_now_ns();
        const int64_t exact = (int64_t)((__uint128_t)(uint64_t)qpc_ticks * 1000000000ULL / (uint64_t)qpc_freq);
        const int64_t diff = got > exact ? got - exact : exact - got;
        CHECK(diff <= 1);
        CHECK(got >= prev);
        prev = got;
    }
    return 0;
}
'''


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cc", default=os.environ.get("CC", "clang" if os.name == "nt" else "cc"))
    args = p.parse_args()
    cc = shutil.which(args.cc)
    if not cc:
        p.error("C compiler not found: " + args.cc)

    sync = (ROOT / "host" / "nn_os_sync.c").read_text(encoding="utf-8")
    th = (ROOT / "host" / "hos_thread.c").read_text(encoding="utf-8")

    code = HARNESS
    code = code.replace("@NOW_NS@", block(th, "int64_t hos_now_ns(void) {"))
    code = code.replace("@OBJ_STRUCT@", between(sync, "typedef struct Obj {", "static int wake_lat_on(void);"))
    code = code.replace("@OBJ_NOCKPT@", block(sync, "static Obj *obj_nockpt(uint64_t key, int kind) {"))
    code = code.replace("@WAIT_UNTIL@", block(sync, "static int wait_until(Obj *o, int64_t deadline) {"))
    code = code.replace("@MW_TABLE@", between(sync, "typedef struct { uint64_t key; int n; } MwWatched;",
                                              "/* o: the object that changed"))
    code = code.replace("@POKE_MW@", block(sync, "static void poke_multiwait(Obj *o) {"))
    code = code.replace("@QUEUE_TRACE@", block(sync, "static void queue_trace(Obj *q, uint64_t v, const char *what) {"))
    code = code.replace("@QUEUE_PUT@", block(sync, "static int queue_put(Obj *q, uint64_t v, int jam, int try_only) {"))
    code = code.replace("@QUEUE_GET@", block(sync, "static int queue_get(Obj *q, uint64_t *out, int take, int64_t timeout_ns) {"))
    code = code.replace("@PROC_THREADS@", "enum { SHORT_SLEEP_TIMER_THREADS = 6 };\n" + block(th, "static int process_threads(void) {"))

    clock_code = CLOCK_HARNESS.replace("@NOW_NS@", block(th, "int64_t hos_now_ns(void) {"))

    with tempfile.TemporaryDirectory(prefix="sync-cache-bench-") as tmp:
        c = Path(tmp) / "bench.c"
        exe = Path(tmp) / "bench"
        c.write_text(code, encoding="utf-8")
        cmd = [cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function",
               "-I", str(ROOT / "gpu" / "vk" / "compat"), str(c), "-o", str(exe)]
        if os.name != "nt":
            cmd.append("-pthread")
        subprocess.run(cmd, check=True, timeout=60)

        env = {k: v for k, v in os.environ.items() if not k.startswith("HOS_")}
        subprocess.run([str(exe)], env=env, check=True, timeout=30)
        subprocess.run([str(exe), "nocache"], env=dict(env, HOS_NO_OBJ_CACHE="1"), check=True, timeout=30)

        cc_path = Path(tmp) / "clock.c"
        cexe = Path(tmp) / "clock"
        cc_path.write_text(clock_code, encoding="utf-8")
        subprocess.run([cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", str(cc_path), "-o", str(cexe)],
                       check=True, timeout=60)
        for freq in ("10000000", "24000000", "38400000", "14318180", "1000000000"):
            subprocess.run([str(cexe), freq], check=True, timeout=15)
    print("PASS: 4-way sync cache, waiter-gated queue wakes, 4096-bucket mw filter, POSIX process_threads, and hos_now_ns")


if __name__ == "__main__":
    main()
