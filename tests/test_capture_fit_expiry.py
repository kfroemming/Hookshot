# SPDX-License-Identifier: GPL-3.0-or-later
"""Capture spare fitting/expiry, VMA failed-map accounting, compute module drop, and replaced-pipeline retirement.

Checks without a game or GPU:
- RX_VK_CAP_FIT defaults to on (unset -> on, =0/off -> off), preventing small captures from hijacking 64-192 MB spares;
- when RX_VK_CAP_FIT=0 (or a fallback borrows an oversized spare), a small capture borrowing a >=32 MB spare does not
  refresh its 20-second idle timestamp, so cap_buf_free still ages out the oversized spare on schedule;
- cap_spare_max() caps spares to 192 MB on <=16 GB RAM hosts unless RX_VK_CAP_SPARE_MB overrides it;
- create_buffer_cached calls note_free(allocation) before vmaDestroyBuffer when pMappedData is null;
- RX_VK_CS_MODULE_DROP defaults to on, releasing compute shader modules once compute_pipeline is ready unless
  optimize_owed is true (or RX_VK_CS_MODULE_DROP=0);
- replaced VkPipeline handles from gpl_link / quick_pipeline retire through a frame + timeline barrier before
  vkDestroyPipeline runs;
- mirrors_trim() propagates heat to trimmed child parts and mirror_make exempts freshly trimmed child parts from
  small_full so the oversized parent mirror can settle immediately.

python -I -B tests/test_capture_fit_expiry.py [--cxx clang++]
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
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "compat/hookshot_env.h"

using VkBuffer = uint64_t;
using VkPipeline = uint64_t;
using VkShaderModule = uint64_t;
using VkDevice = uint64_t;
using VkBufferUsageFlags = uint32_t;
using VmaAllocation = void*;
constexpr uint64_t VK_NULL_HANDLE = 0;
enum VkResult { VK_SUCCESS = 0 };

[[maybe_unused]] static void logf(const char*, ...) {}

/* ---- VMA create_buffer_cached ledger check ---- */
enum {
    VMA_MEMORY_USAGE_AUTO_PREFER_HOST = 1,
    VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT = 2,
    VMA_ALLOCATION_CREATE_MAPPED_BIT = 4,
    VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT = 8,
    VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO = 12,
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT = 1,
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 2,
    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT = 4,
};
struct VkBufferCreateInfo { int sType = 0; uint64_t size = 0; uint32_t usage = 0; };
struct VmaAllocationCreateInfo { int usage; float priority; uint32_t flags; };
struct VmaAllocationInfo { void* pMappedData; uint64_t size; };
struct Tiers { float rest = 0.5f; };
static Tiers memory_tiers() { return {}; }
static int vma = 1;
static const char* mem_kind_tag = "cap";
static void* g_fake_map_ptr = nullptr;
static int g_note_allocs = 0, g_note_frees = 0, g_vma_destroys = 0;
static uintptr_t g_next_handle = 0x1000;
static VkResult vmaCreateBuffer(int, const VkBufferCreateInfo* bi, const VmaAllocationCreateInfo*,
                                VkBuffer* b, VmaAllocation* a, VmaAllocationInfo* info) {
    *b = ++g_next_handle;
    *a = reinterpret_cast<void*>(++g_next_handle);
    info->pMappedData = g_fake_map_ptr;
    info->size = bi->size;
    return VK_SUCCESS;
}
static void vmaDestroyBuffer(int, VkBuffer, VmaAllocation) { g_vma_destroys++; }
static void tag_mapped(const VmaAllocationInfo&, const char*) {}
static void note_alloc(VmaAllocation, const char*) { g_note_allocs++; }
static void note_free(VmaAllocation) { g_note_frees++; }

bool create_buffer_cached(uint64_t size, VkBufferUsageFlags usage, VkBuffer& buffer, VmaAllocation& allocation,
                          void** mapped, bool dedicated) {
/*CREATE_BUFFER_CACHED_BODY*/
}

/* ---- Capture fit, spare RAM cap & expiry ---- */
enum class Sw { cap_spare_max };
struct PolicyStub {
    bool is_set = false;
    uint64_t cap_spare_max = ~0ull;
    bool set(Sw) const { return is_set; }
};
struct FactsStub { uint64_t ram = 0; };
struct DevStub {
    VkDevice device = 1;
    PolicyStub policy{};
    FactsStub facts{};
};
static DevStub dev;
static uint64_t g_allowed_vram = 12ull << 30;
static bool vram_usage(uint64_t* u, uint64_t* a) { *u = 1ull << 30; *a = g_allowed_vram; return g_allowed_vram != 0; }
namespace policy_rule {
inline uint64_t cap_spare_max(uint64_t allowed) {
    return allowed && allowed <= (6ull << 30) + (512ull << 20) ? (32ull << 20) : ~0ull;
}
}

struct CapHash { std::vector<uint64_t> h; std::vector<uint8_t> ok; };
/*CAP_STRUCTS*/
std::vector<std::shared_ptr<CapHash>> cap_hash_free;
std::map<uint32_t, CapBuf> cap_bufs;
uint64_t cap_bytes = 0, cap_used = 0;
std::vector<FreeBuf> cap_free;
std::atomic<bool> cap_shutting_down{false};
std::mutex cap_free_mu;
uint64_t cap_free_bytes = 0, cap_gets = 0, cap_spares_aged = 0;
static uint64_t g_now_ms = 1000;
uint64_t cap_now_ms() { return g_now_ms; }
bool cap_free_async_on() { return false; }
void destroy_buffer_later(VkBuffer, VmaAllocation) {}
static int g_destroyed_cap_bufs = 0;
static std::vector<uint64_t> g_destroyed_sizes;
static std::map<VkBuffer, uint64_t> g_buf_sizes;
static void destroy_buffer(VkBuffer b, VmaAllocation) {
    g_destroyed_cap_bufs++;
    g_destroyed_sizes.push_back(g_buf_sizes[b]);
}
bool msync_pass_on() { return false; }
bool late_fix_on() { return false; }
VkBufferUsageFlags cap_buf_usage() { return 1; }
void cap_prewarm_class(uint64_t) {}
uint64_t cap_spare_age() { return 0; }
uint64_t cap_spare_ms() { return 20000; }

/*CAP_SPARE_MAX*/
/*CAP_FIT*/
/*CAP_BUF_SIZE*/
/*CAP_BUF_FREE*/
/*CAP_BUF_RETIRE*/
uint64_t cap_need_max = 0, cap_taken_over = 0, cap_free_low = ~0ull;
/*CAP_BUF_GET*/

/* ---- Compute module drop & replaced pipeline retirement ---- */
struct Stage { VkShaderModule module = 0; };
struct Program {
    bool compute = true;
    VkPipeline compute_pipeline = 0;
    std::atomic<bool> optimize_owed{false};
    std::vector<Stage> stages{{0x5555}};
};
static int g_destroyed_modules = 0;
static void vkDestroyShaderModule(VkDevice, VkShaderModule, const void*) { g_destroyed_modules++; }
static std::vector<VkPipeline> g_destroyed_pipes;
static void vkDestroyPipeline(VkDevice, VkPipeline p, const void*) { g_destroyed_pipes.push_back(p); }
static void reap(std::function<void()> fn) { fn(); }
static uint64_t g_frame_no = 1, g_retirement_val = 10, g_completed_val = 9;
static uint64_t texture_frame_no() { return g_frame_no; }
static uint64_t vk_retirement_value() { return g_retirement_val; }
static uint64_t vk_timeline_completed() { return g_completed_val; }

std::atomic<int64_t> cs_modules_dropped{0};
/*CS_MODULE_DROP*/
/*CS_MODULE_RELEASE*/
/*PIPE_RETIRE*/

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL:%d %s\n", __LINE__, #x); return 1; } } while (0)

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--fit-off") == 0) {
        CHECK(!cap_fit());
        /* With RX_VK_CAP_FIT=0, a 4 MB capture borrows a 128 MB spare placed at t=1000 ms,
           retires at t=5000 ms, and another buffer is freed at t=22000 ms (>20s since 1000 ms):
           the 128 MB spare must still age out instead of having its timestamp refreshed by the 4 MB capture! */
        static uint8_t dummy_mem[16];
        g_fake_map_ptr = dummy_mem;
        g_now_ms = 1000;
        VkBuffer big_b = 0x9001;
        g_buf_sizes[big_b] = 128ull << 20;
        cap_buf_free(big_b, reinterpret_cast<void*>(0x9002), dummy_mem, 128ull << 20);
        CHECK(cap_free.size() == 1 && cap_free[0].ms == 1000);

        g_now_ms = 5000;
        VkBuffer tb = 0; VmaAllocation ta = nullptr; void* tm = nullptr; uint64_t tsz = 0;
        CHECK(cap_buf_get(3ull << 20, tb, ta, tm, tsz));
        CHECK(tb == big_b && tsz == (128ull << 20));
        /* Simulate retiring that CapBuf after filling only 3 MB. */
        CapBuf cb{};
        cb.value = 1, cb.buffer = tb, cb.alloc = ta, cb.size = tsz, cb.map = tm, cb.used = 3ull << 20;
        cb.fit_ms = cap_last_fit_ms;
        cap_bufs.emplace(1u, cb);
        cap_bytes += cb.size;
        cap_used += cb.used;
        g_now_ms = 6000;
        cap_buf_retire(cap_bufs.begin());
        CHECK(cap_free.size() == 1 && cap_free[0].ms == 1000);

        g_now_ms = 22000;
        VkBuffer s_b = 0x9010;
        g_buf_sizes[s_b] = 4ull << 20;
        cap_buf_free(s_b, reinterpret_cast<void*>(0x9011), dummy_mem, 4ull << 20);
        CHECK(cap_spares_aged == 1);
        CHECK(g_destroyed_sizes.size() == 1 && g_destroyed_sizes[0] == (128ull << 20));
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "--cs-off") == 0) {
        CHECK(!cs_module_drop());
        Program p;
        p.compute_pipeline = 0x1234;
        cs_module_release(p);
        CHECK(p.stages[0].module == 0x5555 && g_destroyed_modules == 0);
        return 0;
    }

    /* 1. create_buffer_cached failed-map ledger balance. */
    g_fake_map_ptr = nullptr;
    VkBuffer b = 0; VmaAllocation a = nullptr; void* m = reinterpret_cast<void*>(0x1);
    CHECK(!create_buffer_cached(4096, 1, b, a, &m, true));
    CHECK(g_note_allocs == 1 && g_note_frees == 1 && g_vma_destroys == 1 && m == nullptr);

    /* 2. cap_fit() default on: 4 MB capture does NOT hijack a 128 MB spare. */
    CHECK(cap_fit());
    static uint8_t dummy_mem[16];
    g_fake_map_ptr = dummy_mem;
    dev.facts.ram = 16ull << 30;
    CHECK(cap_spare_max() == (192ull << 20));

    g_now_ms = 1000;
    VkBuffer big_b = 0x8001;
    g_buf_sizes[big_b] = 128ull << 20;
    cap_buf_free(big_b, reinterpret_cast<void*>(0x8002), dummy_mem, 128ull << 20);
    CHECK(cap_free.size() == 1);
    VkBuffer got_b = 0; VmaAllocation got_a = nullptr; void* got_m = nullptr; uint64_t got_sz = 0;
    CHECK(cap_buf_get(3ull << 20, got_b, got_a, got_m, got_sz));
    CHECK(got_b != big_b && got_sz == (4ull << 20));
    CHECK(cap_free.size() == 1 && cap_free[0].buffer == big_b);

    /* 3. cs_module_drop default on, respects optimize_owed. */
    CHECK(cs_module_drop());
    Program p;
    p.compute_pipeline = 0x7777;
    p.optimize_owed.store(true);
    cs_module_release(p);
    CHECK(p.stages[0].module == 0x5555 && g_destroyed_modules == 0);
    p.optimize_owed.store(false);
    cs_module_release(p);
    CHECK(p.stages[0].module == 0 && g_destroyed_modules == 1);

    /* 4. Replaced VkPipeline deferred retirement across frame + GPU timeline. */
    g_frame_no = 10, g_retirement_val = 50, g_completed_val = 49;
    pipeline_retire_replaced(0xABCD);
    pipelines_reap_frame();   /* frame 10: still in recording window */
    CHECK(g_destroyed_pipes.empty());
    g_frame_no = 11;
    pipelines_reap_frame();   /* frame 11: stamps retirement_val = 50, completed = 49 -> still waiting on GPU */
    CHECK(g_destroyed_pipes.empty());
    g_frame_no = 12, g_completed_val = 49;
    pipelines_reap_frame();   /* GPU still at 49 < 50 */
    CHECK(g_destroyed_pipes.empty());
    g_completed_val = 50;
    pipelines_reap_frame();   /* GPU reached 50 -> destroyed! */
    CHECK(g_destroyed_pipes.size() == 1 && g_destroyed_pipes[0] == 0xABCD);

    std::puts("PASS: capture fit/expiry, VMA ledger balance, compute module drop and pipeline retirement verified");
    return 0;
}
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cxx", default=os.environ.get("CXX") or shutil.which("clang++") or shutil.which("g++") or "g++")
    args = ap.parse_args()

    vma_src = (ROOT / "gpu/vk/vk_vma.cpp").read_text(encoding="utf-8")
    mem_src = (ROOT / "gpu/vk/vk_memory.cpp").read_text(encoding="utf-8")
    draw_src = (ROOT / "gpu/vk/vk_draw.cpp").read_text(encoding="utf-8")

    # Check mirrors_trim heat inheritance and small_full exemption for trimmed parts
    trim_fn = block(mem_src, "bool mirrors_trim()", "gpu/vk/vk_memory.cpp")
    mmake_fn = block(mem_src, "bool mirror_make(Pool& pool) {", "gpu/vk/vk_memory.cpp")
    if "m.heat =" not in trim_fn:
        raise SystemExit("FAIL: mirrors_trim() does not propagate pick->heat onto trimmed child pools")
    if "trim_child" not in mmake_fn:
        raise SystemExit("FAIL: mirror_make() does not exempt freshly trimmed child pools from small_full")

    cbc = block(vma_src, "bool create_buffer_cached(", "gpu/vk/vk_vma.cpp")
    cbc_body = cbc[cbc.index("{") + 1:cbc.rindex("}")]

    cap_structs = (block(mem_src, "struct CapBuf {", "gpu/vk/vk_memory.cpp") + ";\n" +
                   block(mem_src, "struct FreeBuf {", "gpu/vk/vk_memory.cpp") + ";\n" +
                   "thread_local uint64_t cap_last_fit_ms = 0, cap_retire_fit_ms = 0;\n")

    src = (FIXTURE
           .replace("/*CREATE_BUFFER_CACHED_BODY*/", cbc_body)
           .replace("/*CAP_STRUCTS*/", cap_structs)
           .replace("/*CAP_SPARE_MAX*/", block(mem_src, "uint64_t cap_spare_max() {", "gpu/vk/vk_memory.cpp"))
           .replace("/*CAP_FIT*/", block(mem_src, "bool cap_fit() {", "gpu/vk/vk_memory.cpp"))
           .replace("/*CAP_BUF_SIZE*/", block(mem_src, "uint64_t cap_buf_size(", "gpu/vk/vk_memory.cpp"))
           .replace("/*CAP_BUF_FREE*/", block(mem_src, "void cap_buf_free(", "gpu/vk/vk_memory.cpp"))
           .replace("/*CAP_BUF_RETIRE*/", block(mem_src, "void cap_buf_retire(", "gpu/vk/vk_memory.cpp"))
           .replace("/*CAP_BUF_GET*/", block(mem_src, "bool cap_buf_get(", "gpu/vk/vk_memory.cpp"))
           .replace("/*CS_MODULE_DROP*/", block(draw_src, "bool cs_module_drop() {", "gpu/vk/vk_draw.cpp"))
           .replace("/*CS_MODULE_RELEASE*/", block(draw_src, "void cs_module_release(", "gpu/vk/vk_draw.cpp"))
           .replace("/*PIPE_RETIRE*/",
                    draw_src[draw_src.index("// ---- replaced graphics pipelines retired"):
                             draw_src.index("// ---- END_REPLACED_PIPES")]))

    with tempfile.TemporaryDirectory(prefix="capture-fit-expiry-") as tmp:
        d = Path(tmp)
        cpp = d / "fixture.cpp"
        exe = d / "fixture"
        cpp.write_text(src, encoding="utf-8")
        subprocess.run([args.cxx, "-std=c++20", "-O1", "-Wall", "-Wextra", "-Werror",
                        "-I" + str(ROOT / "gpu/vk"), str(cpp), "-o", str(exe)], check=True)
        clean_env = {k: v for k, v in os.environ.items() if k not in ("RX_VK_CAP_FIT", "RX_VK_CS_MODULE_DROP")}
        subprocess.run([str(exe)], check=True, env=clean_env)
        env_fit_off = dict(clean_env, RX_VK_CAP_FIT="0")
        subprocess.run([str(exe), "--fit-off"], check=True, env=env_fit_off)
        env_cs_off = dict(clean_env, RX_VK_CS_MODULE_DROP="0")
        subprocess.run([str(exe), "--cs-off"], check=True, env=env_cs_off)


if __name__ == "__main__":
    main()
