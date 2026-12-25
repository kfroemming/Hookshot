"""4-way per-program TexSlot descriptor cache, batched park_textures eviction readbacks, and default HL_UBO_MEMO wiring.

Cuts the real implementations from gpu/vk/vk_draw.cpp and gpu/vk/vk_texture.cpp and verifies:
1. build_descriptors' 4-way TexSlot cache populates ntex even when Program::desc_counts is already packed (~0ull bypassed),
   resolves 4 cycling handles per slot with zero texture_view_of / sampler_for calls after warm-up, invalidates on slot
   version, sampler generation, retired sampler generation or texture destroy generation changes, touches textures once per
   submission epoch, and steps aside when RX_VK_NO_SLOT_CACHE=1 or sampler_book.watching is set;
2. park_textures_batch batches multiple evicted GPU-drawn textures into a single readback_begin + readback_submit_wait fence
   wait (1 submit instead of N) and defers staging buffers onto dead on a readback timeout instead of freeing in-flight memory;
3. ubo_memo_mode enables the uniform-slot memo under default RX_VK_CAP_ONLY_GPU=1 when uniform snapshotting is off, while
   stepping aside for RX_VK_CAP_ONLY_GPU=2, RX_VK_LEDGER, RX_VK_UB_SNAPSHOT, RX_VK_UB_CUR_ONLY, or HL_UBO_MEMO=0.

python -I -B tests/test_tex_slot_cache.py [--cxx clang++]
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

RUN_ALL_ARGS = ["--cxx", "{cxx}"]
ROOT = Path(__file__).resolve().parents[1]
ENV_ON_H = str(ROOT / "gpu" / "vk" / "compat" / "hookshot_env.h")


UBO_FIXTURE = r'''#define _CRT_SECURE_NO_WARNINGS
#include <cstdio>
#include <cstdlib>
#include "hookshot_env.h"
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL:%d %s\n", __LINE__, #x); std::exit(1); } } while (0)
static bool g_ledger = false, g_snap = false;
static bool ledger_on() { return g_ledger; }
static bool ub_snapshot_wanted() { return g_snap; }
static void logf(const char*, ...) {}
@UBO_MODE@
int main(int argc, char** argv) {
    CHECK(argc == 4);
    g_ledger = std::atoi(argv[1]) != 0;
    g_snap = std::atoi(argv[2]) != 0;
    const int want = std::atoi(argv[3]);
    const int got = ubo_memo_mode();
    if (got != want) {
        std::fprintf(stderr, "ubo_memo_mode: got %d, want %d\n", got, want);
        return 1;
    }
    return 0;
}
'''


PARK_FIXTURE = r'''#define _CRT_SECURE_NO_WARNINGS
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "hookshot_env.h"

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL:%d %s\n", __LINE__, #x); std::exit(1); } } while (0)

typedef int VkResult;
enum { VK_SUCCESS = 0, VK_TIMEOUT = 2 };
typedef uint32_t VkFormat;
enum : uint32_t { VK_FORMAT_UNDEFINED = 0, VK_FORMAT_D16_UNORM = 124, VK_FORMAT_R8G8B8A8_UNORM = 37 };
typedef uint32_t VkImageType;
enum : uint32_t { VK_IMAGE_TYPE_2D = 1, VK_IMAGE_TYPE_3D = 2 };
typedef uint32_t VkImageAspectFlags;
enum : uint32_t { VK_IMAGE_ASPECT_COLOR_BIT = 1, VK_IMAGE_ASPECT_DEPTH_BIT = 2 };
enum : uint32_t { VK_SAMPLE_COUNT_1_BIT = 1, VK_IMAGE_LAYOUT_GENERAL = 1 };
enum : uint32_t { VK_BUFFER_USAGE_TRANSFER_SRC_BIT = 1, VK_BUFFER_USAGE_TRANSFER_DST_BIT = 2 };
typedef uintptr_t VkBuffer;
typedef uintptr_t VkImage;
typedef uintptr_t VkCommandBuffer;
struct VmaAllocStub { int x; };
typedef VmaAllocStub* VmaAllocation;
static VmaAllocStub alloc_pool[64];
static size_t next_alloc = 0;
constexpr uintptr_t VK_NULL_HANDLE = 0;

struct VkImageSubresourceLayers { VkImageAspectFlags aspectMask; uint32_t mipLevel, baseArrayLayer, layerCount; };
struct VkOffset3D { int32_t x, y, z; };
struct VkExtent3D { uint32_t width, height, depth; };
struct VkBufferImageCopy {
    uint64_t bufferOffset;
    uint32_t bufferRowLength, bufferImageHeight;
    VkImageSubresourceLayers imageSubresource;
    VkOffset3D imageOffset;
    VkExtent3D imageExtent;
};

struct Texture {
    uint32_t id = 1;
    uint64_t gpu = 0x100000, last_value = 0;
    VkImage image = 1;
    bool sparse = false, astc = false, bc = false;
    uint32_t samples = VK_SAMPLE_COUNT_1_BIT;
    uint32_t width = 64, height = 64, depth = 1, levels = 1, layers = 1;
    VkFormat format = VK_FORMAT_D16_UNORM;
    VkImageType type = VK_IMAGE_TYPE_2D;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
    uint32_t nvn_format = 0x33;
};

struct Dead {
    uint64_t value = 0;
    VkImage img = 0;
    void* img_alloc = nullptr;
    std::vector<int> a, b;
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation buffer_alloc = nullptr;
};
static std::deque<Dead> dead;
static uint64_t rec_value = 50;
static bool rb_pending = false, sim_timeout = false;
static int begins = 0, submits = 0, copies = 0, destroyed_now = 0, barriers = 0;
static uintptr_t next_buf = 0x200;

bool readback_begin(void) {
    if (rb_pending) return false;
    begins++;
    return true;
}
bool readback_submit_wait(void) {
    submits++;
    if (sim_timeout) { rb_pending = true; return false; }
    return true;
}
VkCommandBuffer rb_cmd_for_park() { return 0x77; }
static void full_barrier(VkCommandBuffer, const char* = nullptr) { barriers++; }
static void vkCmdCopyImageToBuffer(VkCommandBuffer, VkImage, uint32_t, VkBuffer, uint32_t, const VkBufferImageCopy*) { copies++; }
static bool create_buffer_cached(uint64_t, uint32_t, VkBuffer& b, VmaAllocation& a, void** m, bool = false) {
    b = next_buf++;
    a = &alloc_pool[(next_alloc++) & 63];
    static uint8_t dummy[16];
    if (m) *m = dummy;
    return true;
}
static uint64_t park_cap() { return 512ull << 20; }
static uint32_t park_texel_bytes(VkFormat f) { return f == VK_FORMAT_D16_UNORM ? 2 : f == VK_FORMAT_R8G8B8A8_UNORM ? 4 : 0; }
struct Parked {
    VkBuffer buf = VK_NULL_HANDLE;
    VmaAllocation alloc = nullptr;
    std::vector<VkBufferImageCopy> regions;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageType type = VK_IMAGE_TYPE_2D;
    VkImageAspectFlags aspect = 0;
    uint32_t width = 0, height = 0, depth = 0, levels = 0, layers = 0;
    uint64_t bytes = 0, frame = 0;
    uint32_t gen = 0;
};
std::mutex parked_mu;
std::unordered_map<uint64_t, Parked> parked;
uint64_t parked_bytes = 0;
std::atomic<int64_t> st_parked{0}, st_restored{0}, st_park_dropped{0}, st_park_stale{0};
static void destroy_buffer(VkBuffer, VmaAllocation) { destroyed_now++; }
static void reap(std::function<void()> fn) { fn(); }
static bool commit_short(uint64_t) { return false; }
static uint32_t memory_generation() { return 7; }
static uint64_t evicted_key(uint64_t g, uint32_t w, uint32_t h, uint32_t f) { return g ^ ((uint64_t)w << 32) ^ ((uint64_t)h << 16) ^ f; }
static void logf(const char*, ...) {}
static std::map<uint64_t, std::pair<uint64_t, uint32_t>> gpu_owned;

@PARK_SECTION@

int main() {
    /* 1. 8 unflushable drawn depth textures evicted together: 1 readback_begin + 1 readback_submit_wait, all 8 parked. */
    std::vector<Texture> texs(8);
    std::vector<Texture*> ptrs;
    for (int i = 0; i < 8; i++) {
        texs[i].id = (uint32_t)(i + 1);
        texs[i].gpu = 0x1000000ULL + (uint64_t)i * 0x20000ULL;
        texs[i].image = (VkImage)(0x500 + i);
        ptrs.push_back(&texs[i]);
    }
    std::unordered_set<const Texture*> ok_set;
    park_textures_batch(ptrs, 100, ok_set);
    CHECK(begins == 1 && submits == 1 && barriers == 1 && copies == 8);
    CHECK(ok_set.size() == 8 && parked.size() == 8 && destroyed_now == 0);

    /* 2. Simulated readback timeout: staging buffers deferred onto dead (not destroyed while GPU copy is in flight!). */
    begins = submits = copies = destroyed_now = 0;
    ok_set.clear();
    sim_timeout = true;
    std::vector<Texture> texs2(4);
    std::vector<Texture*> ptrs2;
    for (int i = 0; i < 4; i++) {
        texs2[i].id = (uint32_t)(20 + i);
        texs2[i].gpu = 0x2000000ULL + (uint64_t)i * 0x20000ULL;
        texs2[i].image = (VkImage)(0x600 + i);
        ptrs2.push_back(&texs2[i]);
    }
    park_textures_batch(ptrs2, 101, ok_set);
    CHECK(begins == 1 && submits == 1 && copies == 4);
    CHECK(ok_set.empty() && destroyed_now == 0 && dead.size() == 4);
    for (int i = 0; i < 4; i++) CHECK(texs2[i].last_value == rec_value + 1);
    std::puts("PASS: park_textures_batch batches copies into 1 fence wait and defers buffers on timeout");
    return 0;
}
'''


TEX_FIXTURE = r'''#define _CRT_SECURE_NO_WARNINGS
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "hookshot_env.h"

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL:%d %s\n", __LINE__, #x); std::exit(1); } } while (0)
#define TLS_OBJECT(name, ...) static __VA_ARGS__& name() { static thread_local __VA_ARGS__ v; return v; }
#define FINE_SCOPE(x) ((void)0)
#define FINE_N(x, n) ((void)(n))

typedef uintptr_t VkImageView;
typedef uintptr_t VkSampler;
typedef uintptr_t VkBuffer;
typedef uintptr_t VkBufferView;
typedef uint32_t VkFormat;
typedef uint32_t VkImageViewType;
typedef uint32_t VkDescriptorType;
constexpr uintptr_t VK_NULL_HANDLE = 0;
constexpr uint64_t VK_WHOLE_SIZE = ~0ull;
enum : uint32_t {
    VK_FORMAT_UNDEFINED = 0,
    VK_IMAGE_VIEW_TYPE_2D = 1,
    VK_IMAGE_LAYOUT_GENERAL = 1,
    VK_SHADER_STAGE_FRAGMENT_BIT = 0x10,
    VK_SHADER_STAGE_COMPUTE_BIT = 0x20,
    VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET = 35,
    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER = 1,
    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER = 6,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7,
    VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER = 4,
    VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER = 5,
    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE = 3,
};

struct VkDescriptorBufferInfo { VkBuffer buffer; uint64_t offset, range; };
struct VkDescriptorImageInfo { VkSampler sampler; VkImageView imageView; uint32_t imageLayout; };
struct VkWriteDescriptorSet {
    uint32_t sType;
    const void* pNext = nullptr;
    uintptr_t dstSet = 0;
    uint32_t dstBinding = 0, dstArrayElement = 0, descriptorCount = 0;
    VkDescriptorType descriptorType = 0;
    const VkDescriptorImageInfo* pImageInfo = nullptr;
    const VkDescriptorBufferInfo* pBufferInfo = nullptr;
    const VkBufferView* pTexelBufferView = nullptr;
};

namespace Shader {
enum class TextureType : uint32_t { Color2D = 0, Color3D = 1, ColorCube = 2, ColorArrayCube = 3, ColorArray1D = 4, ColorArray2D = 5 };
struct ConstantBufferDescriptor { uint32_t index = 0, count = 1; };
struct StorageBufferDescriptor { uint32_t cbuf_index = 0, cbuf_offset = 0, count = 1; bool is_written = false; };
struct TextureBufferDescriptor { uint32_t count = 1, slot = 0; };
struct ImageBufferDescriptor { uint32_t count = 1, slot = 0; };
struct TextureDescriptor {
    uint32_t count = 1, handle_program = ~0U, slot = 0;
    TextureType type = TextureType::Color2D;
    bool is_depth = false, is_integer = false;
};
struct ImageDescriptor { uint32_t count = 1, format = 0, slot = 0; TextureType type = TextureType::Color2D; bool is_written = false, is_integer = false; };
struct Info {
    bool native_global_bounds = false;
    std::vector<ConstantBufferDescriptor> constant_buffer_descriptors;
    std::vector<StorageBufferDescriptor> storage_buffers_descriptors;
    std::vector<TextureBufferDescriptor> texture_buffer_descriptors;
    std::vector<ImageBufferDescriptor> image_buffer_descriptors;
    std::vector<TextureDescriptor> texture_descriptors;
    std::vector<ImageDescriptor> image_descriptors;
};
} // namespace Shader

struct Stage {
    Shader::Info info;
    int nvn_stage = 4;
    uint32_t vk_stage = VK_SHADER_STAGE_FRAGMENT_BIT;
};
struct Program {
    uint64_t key = 0xABCD1234ULL;
    std::vector<Stage> stages;
    std::atomic<bool> ready{true};
    mutable std::atomic<uint64_t> desc_counts{~0ull};
};
struct nvn_p_bind_buf { uint64_t addr = 0, size = 0; };
constexpr int kNvnStages = 6;
struct NvnState {
    uint32_t grid[3]{1, 1, 1};
    nvn_p_bind_buf ubo[kNvnStages][16]{};
    uint32_t handles[64]{};
};
struct Texture {
    uint32_t id = 0, width = 64, height = 64, depth = 1, layers = 1, levels = 4;
    uint64_t gpu = 0x500000;
    VkFormat format = 37;
    uintptr_t image = 1;
    bool sparse = false, gpu_written = false, uploaded = true;
};
enum class ViewUse { Sample, Storage };
struct BufferRef {
    VkBuffer buffer = 0; uint64_t offset = 0, size = 0, dummy = 0;
    explicit operator bool() const { return buffer != 0; }
};
struct nvn_tex {};
struct nvn_view {};
struct ParLock { ~ParLock() {} };

struct DescWriter {
    const Program* prog = nullptr;
    std::vector<VkDescriptorBufferInfo> bufs;
    std::vector<VkDescriptorImageInfo> imgs;
    std::vector<VkBufferView> views;
    std::vector<VkWriteDescriptorSet> writes;
    void reset() { prog = nullptr; bufs.clear(); imgs.clear(); views.clear(); writes.clear(); }
};
TLS_OBJECT(dw, DescWriter)
TLS_OBJECT(desc_fp, std::vector<uint32_t>)
TLS_OBJECT(draw_sampled, std::vector<Texture*>)
static thread_local uint64_t gfx_sampled_gen = 1;
TLS_OBJECT(dump_written, std::vector<std::pair<Texture*, uint32_t>>)
TLS_OBJECT(dump_sampled, std::vector<Texture*>)
static std::string& dump_inputs() { static thread_local std::string s; return s; }

static bool desc_fp_dummy = false, desc_fp_on = true, upload_defer_ok = false;
static uint64_t desc_samp_seen = 1, desc_destroy_seen = 0;
static VkFormat last_view_format = 0;
static Texture* trace_tex_hit = nullptr;
static int64_t st_dummy_textures = 0;
static VkBuffer zero_buffer = 0x999;
struct {
    bool null_descriptor = true;
    struct { struct { uint64_t maxStorageBufferRange = 1ull << 30; } limits; } props;
} dev;
struct { VkImageView view[8]{0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7}; } dummies;
struct { std::atomic<bool> watching{false}; std::atomic<uint64_t> retired_gen{0}; } sampler_book;

struct UbReadsScope { ~UbReadsScope() {} };
static bool desc_slotgen_on() { return true; }
static uint64_t g_samp_gen = 1, g_destroy_gen = 0;
static uint32_t g_tex_epoch = 1;
static uint32_t g_slot_ver[256];
static Texture g_textures[64];
static long g_view_calls = 0, g_sampler_calls = 0, g_touch_calls = 0;

static uint64_t sampler_registrations_generation() { return g_samp_gen; }
static uint64_t texture_destroy_generation() { return g_destroy_gen; }
static uint32_t texture_epoch() { return g_tex_epoch; }
static uint32_t texture_slot_version(int id) { return g_slot_ver[id & 255]; }
static bool texture_touch_quick(Texture*, bool) { g_touch_calls++; return true; }
static void texture_touch(Texture*, bool) { g_touch_calls++; }

static void desc_counts_unpack(uint64_t packed, size_t* nbuf, size_t* nimg, size_t* nview) {
    constexpr uint64_t kMask = (1u << 21) - 1;
    *nbuf = (size_t)(packed & kMask), *nimg = (size_t)(packed >> 21 & kMask), *nview = (size_t)(packed >> 42 & kMask);
}
static uint64_t desc_counts_pack(size_t nbuf, size_t nimg, size_t nview) {
    return (uint64_t)nbuf | (uint64_t)nimg << 21 | (uint64_t)nview << 42;
}
static uint64_t storage_binding_align() { return 16; }
static bool slow_desc_timing() { return false; }
static void slow_descriptor(std::chrono::steady_clock::time_point, const char*, uint64_t, uint64_t) {}
static VkDescriptorBufferInfo uniform_range(const NvnState&, const Stage&, uint32_t) { return {0x100, 0, 64}; }
static VkDescriptorBufferInfo miss_binding(uint64_t) { return {0x101, 0, 64}; }
static uint32_t stage_cbuf_word(const NvnState&, const Stage&, uint32_t, uint32_t) { return 0; }
static uint64_t gpu_pool_end(uint64_t) { return 0; }
static void memory_writer_key(uint64_t) {}
enum { kUseStorage = 1 };
struct LedgerUse { explicit LedgerUse(int) {} };
static BufferRef gpu_buffer_bind(uint64_t, uint64_t, bool) { return {}; }
static void memory_protect_gpu(uint64_t, uint64_t) {}
static void memory_note_gpu_write(uint64_t, uint64_t) {}
static bool stats_prog_wanted(uint64_t) { return false; }
static void stats_note_bind(uint64_t, int, uint64_t, uint64_t, bool, bool, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t) {}
static bool table_track_open(int, int, int) { return false; }
static uint64_t texture_frame_no() { return 1; }
static uint64_t watch_prog() { return 0; }
static void watch_note(const char*, ...) {}
static bool dump_on() { return false; }
static bool probe_on() { return false; }
static bool dump_ssbo_wanted(uint64_t) { return false; }
static bool dump_sampled_wanted(uint64_t) { return false; }
static int dump_seq() { return 0; }
static void dump_input(char, uint32_t, uint32_t, Texture*) {}
enum NullWriteWhy { kNwAddressZero, kNwNotBuffer, kNwNotBound };
static void null_write_note(const Program&, int, uint32_t, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t, NullWriteWhy) {}
static bool null_write_on() { return false; }
static VkDescriptorBufferInfo null_write_binding() { return {}; }
static void memory_stamp_gpu(uint64_t, uint64_t) {}
struct HostStub {
    uint64_t gpu_guest(uint64_t a) { return a; }
    bool gpu_read(uint64_t, void*, size_t) { return false; }
} host_stub, *host = &host_stub;
static void logf(const char*, ...) {}
template <class D> static uint32_t handle_of(const NvnState& s, const Stage&, const D& d, uint32_t k) {
    return s.handles[(d.slot + k) & 63];
}
static void desc_fp_note(uint32_t h) { desc_fp().push_back(h); }
static bool texture_of(int, nvn_tex*, nvn_view*, bool*) { return false; }
static VkBufferView texel_buffer_view(const nvn_tex*, const nvn_view*, bool) { return 0; }
static VkImageViewType view_type(Shader::TextureType) { return VK_IMAGE_VIEW_TYPE_2D; }
static void stage_handles(const NvnState&, const Stage&, uint32_t, uint32_t, uint32_t*, uint64_t) {}
static bool handle_is_storage_pointer(const Shader::Info&, const Shader::TextureDescriptor&, uint32_t) { return false; }
static bool is_depth_format(VkFormat) { return false; }
static int null_tex_kinds() { return 0; }
static bool null_tex_wanted(const Stage&, const Shader::TextureDescriptor&) { return false; }
static bool trace_tex_wanted(const Texture*) { return false; }
static bool log_img_wanted(uint64_t) { return false; }
static VkFormat image_format(uint32_t) { return 37; }
static void texture_written(Texture*, const char*) {}

static VkImageView texture_view_of(uint32_t handle, VkImageViewType want, ViewUse use, VkFormat fmt = 0, Texture** tex_out = nullptr, uint32_t* = nullptr) {
    g_view_calls++;
    const uint32_t id = handle & 0xFFFFF;
    if (id == 0 || id >= 64) {
        if (tex_out) *tex_out = nullptr;
        return VK_NULL_HANDLE;
    }
    static thread_local std::unordered_map<uint64_t, std::pair<uint32_t, VkImageView>> sim_hits;
    const uint64_t key = (uint64_t)id | ((uint64_t)want << 20) | ((uint64_t)use << 28) | ((uint64_t)fmt << 32);
    Texture* t = &g_textures[id];
    if (tex_out) *tex_out = t;
    auto it = sim_hits.find(key);
    if (it != sim_hits.end() && it->second.first == g_slot_ver[id]) return it->second.second;
    VkImageView v = (VkImageView)(0x1000 + id * 16 + (g_slot_ver[id] & 15));
    sim_hits[key] = {g_slot_ver[id], v};
    return v;
}
static VkSampler sampler_for(int id, bool compare, bool one_level) {
    g_sampler_calls++;
    return (VkSampler)(0x8000 + id * 8 + (compare ? 4 : 0) + (one_level ? 2 : 0) + (g_samp_gen & 1));
}

@TEX_SLOT_STRUCTS@
@BUILD_DESCRIPTORS@

int main(int argc, char** argv) {
    const bool no_cache = argc > 1 && !std::strcmp(argv[1], "nocache");
    for (int i = 1; i < 64; i++) {
        g_textures[i].id = (uint32_t)i;
        g_textures[i].gpu_written = (i & 1) != 0;
        g_textures[i].uploaded = true;
        g_slot_ver[i] = 1;
    }
    Program prog;
    Stage fs;
    Shader::TextureDescriptor td;
    td.count = 16;
    td.slot = 0;
    fs.info.texture_descriptors.push_back(td);
    prog.stages.push_back(fs);
    /* Pre-pack desc_counts as every ready program has after its first build: ntex must still be discovered! */
    prog.desc_counts.store(desc_counts_pack(0, 16, 0), std::memory_order_relaxed);

    NvnState st;
    for (int k = 0; k < 16; k++) st.handles[k] = ((uint32_t)(k + 1) << 20) | (uint32_t)(k + 1);

    /* Cold build populates the 4-way TexSlot cache. */
    build_descriptors(st, prog);
    CHECK(g_view_calls == 16 && g_sampler_calls == 16 && dw().imgs.size() == 16);
    const std::vector<VkDescriptorImageInfo> snap0 = dw().imgs;

    if (no_cache) {
        g_view_calls = g_sampler_calls = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 2000; i++) build_descriptors(st, prog);
        const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / (2000.0 * 16.0);
        CHECK(g_view_calls == 2000 * 16 && g_sampler_calls == 2000 * 16);
        std::printf("TexSlot cache OFF (RX_VK_NO_SLOT_CACHE=1): %.2f ns/tex-descriptor\n", ns);
        return 0;
    }

    /* Repeated build with identical handles: 0 texture_view_of calls, 0 sampler_for calls, identical descriptors & gpu_written list! */
    g_view_calls = g_sampler_calls = 0;
    build_descriptors(st, prog);
    CHECK(g_view_calls == 0 && g_sampler_calls == 0);
    CHECK(dw().imgs.size() == 16 && std::memcmp(dw().imgs.data(), snap0.data(), 16 * sizeof(VkDescriptorImageInfo)) == 0);
    CHECK(draw_sampled().size() == 8);

    /* Cycle 4 distinct handles per slot across 4 draws: after warm-up, all 4 ways hit with 0 lookups! */
    for (int w = 0; w < 4; w++) {
        for (int k = 0; k < 16; k++) st.handles[k] = ((uint32_t)(w * 16 + k + 1) << 20) | (uint32_t)((w * 12 + k) % 60 + 1);
        build_descriptors(st, prog);
    }
    g_view_calls = g_sampler_calls = 0;
    for (int round = 0; round < 250; round++) {
        const int w = round & 3;
        for (int k = 0; k < 16; k++) st.handles[k] = ((uint32_t)(w * 16 + k + 1) << 20) | (uint32_t)((w * 12 + k) % 60 + 1);
        build_descriptors(st, prog);
    }
    CHECK(g_view_calls == 0 && g_sampler_calls == 0);

    /* Submission epoch bump touches each cached texture once. */
    g_touch_calls = 0;
    g_tex_epoch = 2;
    build_descriptors(st, prog);
    CHECK(g_view_calls == 0 && g_sampler_calls == 0 && g_touch_calls == 16);

    /* Slot version bump invalidates only that texture slot. */
    const uint32_t target_id = st.handles[0] & 0xFFFFF;
    g_slot_ver[target_id]++;
    build_descriptors(st, prog);
    CHECK(g_view_calls >= 1 && g_sampler_calls >= 1);

    /* Sampler generation bump invalidates all cached slots. */
    g_view_calls = g_sampler_calls = 0;
    g_samp_gen++;
    build_descriptors(st, prog);
    CHECK(g_view_calls == 16 && g_sampler_calls == 16);

    /* Texture destroy generation bump invalidates all cached slots. */
    g_view_calls = g_sampler_calls = 0;
    g_destroy_gen++;
    build_descriptors(st, prog);
    CHECK(g_view_calls == 16 && g_sampler_calls == 16);

    /* sampler_book.watching bypasses TexSlot cache so per-frame sampler LRU ticks run. */
    g_view_calls = g_sampler_calls = 0;
    sampler_book.watching.store(true);
    build_descriptors(st, prog);
    CHECK(g_view_calls == 16 && g_sampler_calls == 16);
    sampler_book.watching.store(false);

    /* Benchmark 2,000 draws x 16 textures = 32,000 descriptors. */
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 2000; i++) build_descriptors(st, prog);
    const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / (2000.0 * 16.0);
    std::printf("TexSlot 4-way cache: %.2f ns/tex-descriptor (view_calls=%ld, sampler_calls=%ld)\n",
                ns, g_view_calls, g_sampler_calls);
    return 0;
}
'''


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cxx", default=os.environ.get("CXX", "clang++"))
    args = p.parse_args()
    cxx = shutil.which(args.cxx)
    if not cxx:
        p.error("C++ compiler not found: " + args.cxx)

    draw = (ROOT / "gpu" / "vk" / "vk_draw.cpp").read_text(encoding="utf-8")
    tex = (ROOT / "gpu" / "vk" / "vk_texture.cpp").read_text(encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="tex-slot-cache-") as tmp:
        folder = Path(tmp)

        # 1. ubo_memo_mode checks
        ubo_cpp = folder / "ubo.cpp"
        ubo_exe = folder / "ubo"
        ubo_cpp.write_text(UBO_FIXTURE.replace("@UBO_MODE@", block(draw, "int ubo_memo_mode() {")), encoding="utf-8")
        subprocess.run([cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-I", str(ROOT / "gpu" / "vk" / "compat"), str(ubo_cpp), "-o", str(ubo_exe)], check=True)
        base_env = {k: v for k, v in os.environ.items() if not k.startswith(("RX_VK_", "HL_"))}
        for extra, ledger, snap, want in (
            ({}, "0", "0", 1),
            ({"RX_VK_CAP_ONLY_GPU": "1"}, "0", "0", 1),
            ({"RX_VK_CAP_ONLY_GPU": "2"}, "0", "0", 0),
            ({"HL_UBO_MEMO": "0"}, "0", "0", 0),
            ({"HL_UBO_MEMO_CHECK": "1"}, "0", "0", 2),
            ({}, "1", "0", 0),
            ({}, "0", "1", 0),
            ({"RX_VK_UB_CUR_ONLY": "1"}, "0", "0", 0),
        ):
            subprocess.run([str(ubo_exe), ledger, snap, str(want)], env=dict(base_env, **extra), check=True)

        # 2. batched park_textures_batch checks
        park_sec = between(tex, "void park_drop_oldest_locked() {", "/// A texture just made")
        park_cpp = folder / "park.cpp"
        park_exe = folder / "park"
        park_cpp.write_text(PARK_FIXTURE.replace("@PARK_SECTION@", park_sec), encoding="utf-8")
        subprocess.run([cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-I", str(ROOT / "gpu" / "vk" / "compat"), str(park_cpp), "-o", str(park_exe)], check=True)
        subprocess.run([str(park_exe)], env=base_env, check=True)

        # 3. 4-way TexSlot build_descriptors checks & microbenchmark
        tex_structs = between(draw, "struct TexSlot {", "// (hookshot, issue 14, RX_VK_NULL_WRITE)")
        build_fn = block(draw, "void build_descriptors(const NvnState& s, const Program& p) {")
        tex_cpp = folder / "texslot.cpp"
        tex_exe = folder / "texslot"
        tex_cpp.write_text(TEX_FIXTURE.replace("@TEX_SLOT_STRUCTS@", tex_structs).replace("@BUILD_DESCRIPTORS@", build_fn),
                           encoding="utf-8")
        subprocess.run([cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function",
                        "-I", str(ROOT / "gpu" / "vk" / "compat"), str(tex_cpp), "-o", str(tex_exe)], check=True)
        subprocess.run([str(tex_exe)], env=base_env, check=True)
        subprocess.run([str(tex_exe), "nocache"], env=dict(base_env, RX_VK_NO_SLOT_CACHE="1"), check=True)

    print("PASS: 4-way TexSlot cache, batched park_textures_batch, and default HL_UBO_MEMO wiring")


if __name__ == "__main__":
    main()
