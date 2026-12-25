# SPDX-License-Identifier: GPL-3.0-or-later
"""Orphan imported GPU chunks retire once their NVN pool is finalized and pre-finalize submits complete,
and POSIX hos_region_release_gaps reclaims uncovered freed gaps (no game or GPU required).

Checks:
- host/rx_backend.c resolves mkwvk_pool_flags and mkwvk_pool_finalized (with early_call buffering before rx_start);
- gpu/vk/vk_memory.cpp implements memory_pool_finalized, mkwvk_pool_finalized, and finalize_retire(), retiring an
  orphan imported chunk (including gpu_only / gpu_written chunks) only after pre-finalize submit captures are taken,
  GPU timeline work has passed p.last_value, and no live game pool overlaps [p.lo, p.hi);
- RX_VK_POOL_FINALIZE=0 leaves finalized chunks unretired;
- host/hos_mem.c hos_region_release_gaps discards uncovered gaps on POSIX via hos_posix_guest_discard while leaving
  live address regions untouched.

python -I -B tests/test_orphan_pool_retire.py [--cxx clang++]
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from srccut import block  # noqa: E402

RUN_ALL_ARGS = ["--cxx", "{cxx}"]

ROOT = Path(__file__).resolve().parents[1]


FIXTURE = r"""
#define _CRT_SECURE_NO_WARNINGS 1
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iterator>
#include <map>
#include <mutex>
#include <unordered_set>
#include <utility>
#include <vector>

#include "compat/hookshot_env.h"

static void logf(const char*, ...) {}
constexpr uint64_t kPageShift = 12;

struct HostStub {
    int64_t (*now_ns)() = []() -> int64_t { return 1000; };
};
static HostStub host_obj, *host = &host_obj;

struct NvnPool {
    uint64_t hi = 0;
    uint32_t flags = 0;
    uint64_t first_wb = 0, made_ns = 0;
    bool eager = false, skipped = false;
    uint8_t why = 0;
};
std::mutex nvn_pools_mu;
std::map<uint64_t, NvnPool> nvn_pools;
std::unordered_set<uint32_t> skipped_pages;
std::atomic<uint64_t> nvn_pools_gen{1};

struct GuestPool { uint64_t lo, hi; };
std::vector<GuestPool> guest_pools;
std::atomic<uint64_t> submits_queued{0}, submits_taken{0};
static bool g_capture_on = true;
bool capture_on() { return g_capture_on; }
static void cap_pool_born_now(uint64_t, uint64_t) {}
static bool ledger_on() { return false; }
static void ledger_pool_made(uint64_t, uint64_t) {}

struct Pool {
    uint64_t lo = 0, hi = 0;
    uint64_t last_value = 0, retired_value = 0;
    int64_t retired_ms = 0;
    uint64_t retired_epoch = 0;
    enum : uint8_t { MIRROR_NONE, MIRROR_WANTED, MIRROR_ON, MIRROR_REFUSED } mstate = MIRROR_NONE;
    bool gpu_only = false, gpu_written = false, inherit_pending = false, any_wanted = false;
};

std::map<uint64_t, Pool> imported;
std::deque<std::map<uint64_t, Pool>::node_type> retired_pools;
std::vector<Pool*> mirror_wanted, sparse_wanted;
Pool* last_pool = nullptr;
Pool* pool_cache[8]{};
uint64_t pools_gen = 0, mirror_epoch = 10, mem_rec_value = 5, mem_completed = 5;

static int64_t import_now_ms() { return 1000; }
static void shadow_free(Pool&) {}
static void guest_pages_set(uint64_t, uint64_t, uint64_t) {}
static std::map<uint64_t, Pool>::node_type imported_take(std::map<uint64_t, Pool>::iterator it) {
    return imported.extract(it);
}
static uint64_t mirror_size(const Pool& p) { return p.mstate == Pool::MIRROR_ON ? p.hi - p.lo : 0; }

/*RETIRE_POOL*/
/*FIN_STATE*/
/*POOL_FLAGS*/
/*POOL_FINALIZED*/

/* ---- POSIX hos_region_release_gaps slice ---- */
typedef struct { uint64_t addr, size; int freeing; } Range;
static Range regions[8];
static int nregions;
static uint64_t region_floor = 0x7000000000ULL;
#define HOS_SPACE_END 0x8000000000ULL
#define GP(a) ((void *)(uintptr_t)(a))
#define LOCK() ((void)0)
#define UNLOCK() ((void)0)
static std::vector<std::pair<uint64_t, uint64_t>> discarded_gaps;
extern "C" int hos_posix_guest_discard(void *p, size_t n) {
    discarded_gaps.push_back({(uint64_t)(uintptr_t)p, (uint64_t)(uintptr_t)p + n});
    return 0;
}
#undef _WIN32
/*RELEASE_GAPS*/

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL:%d %s\n", __LINE__, #x); return 1; } } while (0)

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--off") == 0) {
        imported.clear();
        retired_pools.clear();
        nvn_pools.clear();
        guest_pools.clear();
        submits_queued = 2;
        submits_taken = 2;
        memory_pool_flags(0x20000000ULL, 0x1000000ULL, 0x24);
        Pool p;
        p.lo = 0x20000000ULL, p.hi = 0x21000000ULL, p.mstate = Pool::MIRROR_ON, p.gpu_only = true, p.last_value = 3;
        imported.emplace(p.lo, p);
        memory_pool_finalized(0x20000000ULL, 0x1000000ULL);
        CHECK(nvn_pools.empty());
        finalize_retire();
        CHECK(imported.size() == 1 && retired_pools.empty());
        return 0;
    }

    /* 1. Pool finalized before capture taken -> waits until submits_taken catches up and GPU finishes p.last_value. */
    submits_queued = 10;
    submits_taken = 9;
    mem_completed = 4;
    mem_rec_value = 6;
    memory_pool_flags(0x40000000ULL, 0x1000000ULL, 0x24);
    skipped_pages.insert((uint32_t)(0x40001000ULL >> 12));
    CHECK(nvn_pools.size() == 1);
    Pool p;
    p.lo = 0x40000000ULL, p.hi = 0x41000000ULL, p.mstate = Pool::MIRROR_ON;
    p.gpu_only = true, p.gpu_written = true, p.last_value = 5;
    imported.emplace(p.lo, p);
    guest_pools = {{0x40000000ULL, 0x41000000ULL}};

    memory_pool_finalized(0x40000000ULL, 0x1000000ULL);
    CHECK(nvn_pools.empty());
    CHECK(skipped_pages.empty());

    /* Pre-finalize submit not taken yet -> must NOT retire. */
    guest_pools.clear();
    finalize_retire();
    CHECK(imported.size() == 1 && retired_pools.empty());

    /* Capture taken, but a live pool still overlaps the chunk -> must NOT retire. */
    submits_taken = 10;
    guest_pools = {{0x40800000ULL, 0x40900000ULL}};
    memory_pool_finalized(0x40000000ULL, 0x800000ULL);
    finalize_retire();
    CHECK(imported.size() == 1 && retired_pools.empty());

    /* No live pool, capture taken, but GPU still busy on p.last_value (5 > mem_completed 4) -> waits for GPU. */
    guest_pools.clear();
    memory_pool_finalized(0x40800000ULL, 0x800000ULL);
    finalize_retire();
    CHECK(imported.size() == 1 && retired_pools.empty());

    /* GPU passes p.last_value -> orphan gpu_only/gpu_written chunk retires with inherit_pending cleared! */
    mem_completed = 5;
    finalize_retire();
    CHECK(imported.empty() && retired_pools.size() == 1);
    CHECK(!retired_pools.back().mapped().inherit_pending);

    /* 2. POSIX hos_region_release_gaps punches holes in uncovered gaps while preserving live regions. */
    nregions = 2;
    regions[0] = {0x7000400000ULL, 0x200000ULL, 0}; /* [0x7000400000, 0x7000600000) */
    regions[1] = {0x7000100000ULL, 0x100000ULL, 0}; /* [0x7000100000, 0x7000200000) */
    discarded_gaps.clear();
    const uint64_t freed = hos_region_release_gaps(0x7000000000ULL, 0x7000800000ULL);
    CHECK(freed == 0x500000ULL);
    CHECK(discarded_gaps.size() == 3);
    CHECK(discarded_gaps[0].first == 0x7000600000ULL && discarded_gaps[0].second == 0x7000800000ULL);
    CHECK(discarded_gaps[1].first == 0x7000200000ULL && discarded_gaps[1].second == 0x7000400000ULL);
    CHECK(discarded_gaps[2].first == 0x7000000000ULL && discarded_gaps[2].second == 0x7000100000ULL);

    std::puts("PASS: orphan pool chunks retire once captures and GPU complete, and POSIX gaps discard cleanly");
    return 0;
}
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cxx", default=os.environ.get("CXX") or shutil.which("clang++") or shutil.which("g++") or "g++")
    args = ap.parse_args()

    rx = (ROOT / "host/rx_backend.c").read_text(encoding="utf-8")
    for want in ('"mkwvk_pool_flags"', '"mkwvk_pool_finalized"', "void rx_nvn_pool_flags(", "void rx_nvn_pool_finalized("):
        if want not in rx:
            raise SystemExit("FAIL: host/rx_backend.c missing " + want)

    mem = (ROOT / "gpu/vk/vk_memory.cpp").read_text(encoding="utf-8")
    for want in ("void memory_pool_finalized(uint64_t gpu, uint64_t size)", "mkwvk_pool_finalized(", "void finalize_retire()",
                 "submits_taken.fetch_add(1"):
        if want not in mem:
            raise SystemExit("FAIL: gpu/vk/vk_memory.cpp missing " + want)

    hos_mem = (ROOT / "host/hos_mem.c").read_text(encoding="utf-8")
    fin_start = mem.index("struct FinNote {")
    fin_end = mem.index("// (hookshot, cards of 4-6 GB) The mirrors by heat.")
    fin_state = mem[fin_start:fin_end]
    retire_pool = "bool retiring_finalized = false;\n" + block(
        mem, "void retire_pool(std::map<uint64_t, Pool>::iterator it) {", "gpu/vk/vk_memory.cpp")
    pool_flags = block(mem, "void memory_pool_flags(", "gpu/vk/vk_memory.cpp")
    pool_fin = block(mem, "void memory_pool_finalized(", "gpu/vk/vk_memory.cpp")
    rel_gaps = block(hos_mem, "uint64_t hos_region_release_gaps(", "host/hos_mem.c")

    src = (FIXTURE
           .replace("/*FIN_STATE*/", fin_state)
           .replace("/*RETIRE_POOL*/", retire_pool)
           .replace("/*POOL_FLAGS*/", pool_flags)
           .replace("/*POOL_FINALIZED*/", pool_fin)
           .replace("/*RELEASE_GAPS*/", rel_gaps))

    with tempfile.TemporaryDirectory(prefix="orphan-pool-retire-") as tmp:
        d = Path(tmp)
        cpp = d / "fixture.cpp"
        exe = d / "fixture"
        cpp.write_text(src, encoding="utf-8")
        subprocess.run([args.cxx, "-std=c++20", "-O1", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function",
                        "-I" + str(ROOT / "gpu/vk"), str(cpp), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)
        env = dict(os.environ)
        env["RX_VK_POOL_FINALIZE"] = "0"
        subprocess.run([str(exe), "--off"], check=True, env=env)


if __name__ == "__main__":
    main()
