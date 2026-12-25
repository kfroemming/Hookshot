// The Vulkan back end's shared state (gpu/vk).
#pragma once

#include <cstdint>
#include <functional>
#include <array>
#include <atomic>
#include <mutex>
#include <string>
#include <vector>

#include "vk_loader.h"
#include "vk_api.h"
#include "split_count.h"   //
#ifndef HOOKSHOT_ENV_H   // (env_on: the switches' one rule)
#include "compat/hookshot_env.h"
#endif
#include "device_policy.h"
#include "gpu_choice.h"

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#define HOOKSHOT_RDTSC() ((uint64_t)__rdtsc())
#define HOOKSHOT_PAUSE() _mm_pause()
#elif defined(__x86_64__) || defined(__i386__)
#include <x86intrin.h>
#define HOOKSHOT_RDTSC() ((uint64_t)__rdtsc())
#define HOOKSHOT_PAUSE() _mm_pause()
#endif

typedef struct VmaAllocation_T* VmaAllocation;   // (vk_mem_alloc.h's handle)

namespace mkwvk {

extern std::vector<std::string> gpu_device_names;
extern std::vector<gpu_choice::Card> gpu_device_cards;   // (the same GPUs' models, for the row's saved card: gpu_choice.h)
extern const MkwVkHost* host;
void logf(const char* fmt, ...);
// (hookshot) A line at another level than info, as host/hos.h's hos_log_at: "[trace] " leads its text, after the host's thread tag
enum LogLevel : int { log_error, log_warn, log_info, log_debug, log_trace };
void logf_at(LogLevel level, const char* fmt, ...);
void new_refused();                       // (vk_main.cpp: the renderer's new_handler)
void new_refuse_test(int64_t presents);   // (vk_main.cpp: HOS_TEST_ALLOC_REFUSE's allocation, at the replay's present)
void queue_flush_locked();   // (vk_replay.cpp, RX_VK_BATCH: held submits out; dev.present_mu held)
void queue_flush();          // (the same, taking dev.present_mu)
// (hookshot) held submits out, then vkDeviceWaitIdle with the present queue's lock taken too (dev.present_mu held): the device's
// every queue is synchronized by the host around it
void device_wait_idle_locked();
// (hookshot) why the swapchain is SDR though the Insert menu's HDR is on (Device::hdr_sdr_why): no VK_EXT_swapchain_colorspace;
// HDR off in Windows' display settings; HDR on there but the driver lists no HDR10 surface
// (docs/common-issues.md); the display lists none and the system's setting is not known (Linux, or a Windows that doesn't say).
// hdr_sdr_count: how many, for the log's and the menu's line for each
enum HdrSdrWhy : int { hdr_sdr_none, hdr_sdr_no_extension, hdr_sdr_os_off, hdr_sdr_driver, hdr_sdr_unknown, hdr_sdr_count };

inline bool is_rdna4(uint32_t vendor_id, const char* device_name) {
    return vendor_id == 0x1002 && device_name &&
           (std::strstr(device_name, "RX 9") || std::strstr(device_name, "GFX12"));
}

struct Device {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties memory{};
    VkPhysicalDeviceFeatures features{};
    VkDevice device = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    VkQueue queue = VK_NULL_HANDLE;
    // (the queue vkQueueBindSparse takes for sparse buffers: `queue` where its family binds sparse memory, else a queue of a
    // family that does. Mesa's RADV keeps sparse binding on a family of its own, with no graphics or compute. VK_NULL_HANDLE: none)
    VkQueue sparse_queue = VK_NULL_HANDLE;
    // extensions in use
    bool mesh_shader = false, mesh_queries = false, external_memory_host = false, external_memory_fd = false, dma_buf_import = false, pipeline_library = false,
         graphics_pipeline_library = false, custom_border_color = false, dynamic_state3 = false,
         depth_clip_control = false, null_descriptor = false, index_uint8 = false, push_descriptor = false,
         conditional_rendering = false, occlusion_precise = false, host_query_reset = false, provoking_vertex = false, vertex_divisor = false, stencil_export = false, memory_budget = false,
         checkpoints = false,   // (RX_VK_CHECKPOINTS: VK_NV_device_diagnostic_checkpoints)
         buffer_marker = false, // (RX_VK_CHECKPOINTS=1 without the NV extension: VK_AMD_buffer_marker, AMD and Intel)
         device_fault = false,  // (VK_EXT_device_fault: what a lost device faulted on)
         sparse_images = false, // (sparse resident 2D images on the queue: the terrain's huge arrays)
         sparse_buffers = false, // (sparse-bound buffers on sparse_queue: a pool imported as several dma-bufs)
         view_2d_of_3d = false, // (VK_EXT_image_2d_view_of_3d: a 3D texture a 2D sample instruction reads)
         memory_priority = false, // (VK_EXT_memory_priority with its feature, asked for by RX_VK_MEMORY_PRIORITY: vk_vma.cpp)
         coop_matrix = false,   // (VK_KHR_cooperative_matrix with its feature)
         native_mma = false,    // (HMMA on it: the cooperative matrix test passed, vk_coopmat.cpp)
         pci_bus_info = false;  // (VK_EXT_pci_bus_info supported, not enabled: its properties name the card's sysfs node, vk_memory.cpp pcie_link_gbps)
    bool float_atomic_add = false;   // (hookshot) VK_EXT_shader_atomic_float's shaderBufferFloat32AtomicAdd: the translator's float adds
    bool eds3_polygon = false, eds3_clamp = false, eds3_blend = false, eds3_a2c = false;
    bool swapchain_colorspace = false;   // (hookshot) VK_EXT_swapchain_colorspace: HDR10 surfaces are listed
    bool hdr = false;                    // (hookshot) the swapchain is HDR10 (ST 2084, Rec. 2020): framegen_hdr writes it
    // (hookshot) why it is SDR with HDR on, for the log and the menu's hint: written by create_swapchain and read by the menu on
    // the presenting thread both (menu_record), as hdr is
    HdrSdrWhy hdr_sdr_why = hdr_sdr_none;
    bool mesh_fallback = false;   // (hookshot) no VK_EXT_mesh_shader: task and mesh programs as compute shaders (vk_shader.cpp)
    // (hookshot) the float controls the device reports, a bit a width (1: 16 bits, 2: 32, 4: 64): a program declaring a denorm mode the
    // device lacks is invalid (vkCreateShaderModule's validation error), and an older driver need not ignore it (strip_float_controls)
    uint32_t denorm_preserve_widths = 0, denorm_flush_widths = 0;
    bool task_mesh_fallback = false;
    bool mesh_only_fallback = false;   // (the Windows RDNA 2 workaround includes mesh-only programs)
    bool mesh_capable = false;    // (hookshot) the card has task and mesh shaders, whatever the Mesh shaders mode this run uses
                                  // (mesh_shader): the Quality preset Auto (this PC)'s tier, vk_main.cpp auto_profile
    bool uses_mesh_fallback(bool has_task) const {
        return mesh_fallback || (task_mesh_fallback && (has_task || mesh_only_fallback));
    }
    VkPhysicalDeviceVulkan12Features vk12{};
    VkPhysicalDeviceVulkan13Features vk13{};
    VkPhysicalDeviceFloatControlsProperties float_controls{};   // (the float execution modes shaders may declare: make_profile)
    VkShaderStageFlags subgroup_stages = 0;   // (subgroupSupportedStages: the stages subgroup operations may be used in)
    VkShaderStageFlags sg32_stages = 0;   // (stages that run at 32 lanes when asked: the size the translated programs assume)
    uint32_t subgroup_min = 0;            // (the fewest lanes a stage can be held to: fallback_lanes.h)
    uint32_t subgroup_size = 32, subgroup_max = 32;   // (the lanes a stage not pinned runs at, and the most it can have)
    uint32_t max_workgroup_subgroups = 0;   // (maxComputeWorkgroupSubgroups: a workgroup held to 32 lanes has at most 32 times this)
    VkDriverId driver_id{};
    bool radv_gcn = false;   // (hookshot) RADV on a GCN 1-4 card (GFX6-8: RX 400/500, R9 2xx/3xx/Fury): fallback_size_policy.h
    // (hookshot) what create_device learnt of this PC and the defaults it gets by it (device_policy.h); driver is what facts'
    // driver_info points into. Here and not in vk_state.h, which is part of the translator's stamp
    VkPhysicalDeviceDriverProperties driver{};
    DeviceFacts facts{};
    DevicePolicy policy{};
    uint32_t max_push_descriptors = 0;
    uint32_t max_vertex_divisor = 0;   // (maxVertexAttribDivisor, with dev.vertex_divisor)
    // no window (HOS_HEADLESS): presents go to an image of their own, which RX_VK_SHOTS can write out
    bool offscreen = false;
    // the window
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    uint64_t swapchain_generation = 0;   // (under the presentation lock)
    VkFormat swap_format = VK_FORMAT_UNDEFINED;
    VkExtent2D swap_extent{};
    std::vector<VkImage> swap_images;
    // (hookshot) how many of its images may be held acquired at once with no acquire timeout: the count less the surface's
    // minImageCount (the Vulkan spec's limit). vk_framegen.cpp's present ahead holds two
    std::atomic<uint32_t> swap_spare{0};
    // (hookshot) present_image's frame slots while frame generation runs, as create_swapchain made the chain for frame
    // generation's sets (present_slots_for: 3, or a slot per frame of two sets where the chain is made for two)
    std::atomic<uint32_t> swap_slots{3};
    std::vector<VkImageView> swap_views;   // (hookshot) a view of each, for Dear ImGui's overlays (VK_NULL_HANDLE: none)
    VkFormat swap_view_format = VK_FORMAT_UNDEFINED;   // (their format: the UNORM one of an sRGB swapchain when it can be)
    bool swap_mutable = false;   // (VK_KHR_swapchain_mutable_format: an sRGB swapchain's images viewed as UNORM)
    bool calibrated_ts = false;  // (VK_EXT_calibrated_timestamps, asked for only with RX_VK_TL / RX_VK_TL_S: the GPU's recordings on the host clock)
    std::vector<VkSemaphore> swap_rendered;   // present waits belong to acquired images, not frame slots
    std::mutex present_mu;   // (the swapchain: presents and resizes)
    std::atomic<uint64_t> swap_resize{0};   // (a new window size, width << 32 | height: the next present makes the swapchain)
    // (hookshot) a queue of a compute family for vkQueuePresentKHR alone (vk_main.cpp create_device; RX_VK_PRESENT_QUEUE=0 / 1).
    // VK_NULL_HANDLE: presents go on `queue` under present_mu. Its own lock: taken after present_mu, never before it
    VkQueue present_queue = VK_NULL_HANDLE;
    bool present_queue_supported = false;
    std::mutex present_queue_mu;
    uint32_t present_family = 0;   // (present_queue's family, the swapchain's images shared with it)
    VkQueue probe_queue = VK_NULL_HANDLE;   // (stream R2, RX_VK_TL_PROBE=2: a second queue of the replay's family, for the timeline's probes)
    // (hookshot) the presenter thread's own queue (vk_replay.cpp, RX_VK_PRESENT_THREAD=0: none): a second queue of the replay's
    // family where it has one, else a queue of a compute family; no other thread submits or presents on it, so the presents never
    // take the replay's lock. VK_NULL_HANDLE, or a family that cannot present to the window: the presents stay on the game's
    // thread. Its lock is taken after present_queue_mu (device_wait_idle_locked), never before it
    VkQueue presenter_queue = VK_NULL_HANDLE;
    uint32_t presenter_family = 0;
    bool presenter_supported = false;   // (its family presents to the window's surface: choose_present_queue)
    std::mutex presenter_queue_mu;
    bool present_wait = false;   // (VK_KHR_present_id + VK_KHR_present_wait enabled: the presenter waits for each present to be shown)
    VkPresentModeKHR swap_mode = VK_PRESENT_MODE_FIFO_KHR;   // (the swapchain's present mode, as made)
};
extern Device dev;

/// (hookshot) Windows Intel's compiler (igvk64, UHD and Arc) faults when two threads hand it shaders at once. An Arc
/// A750 froze the PC on four compute pipelines (issue 496). An Intel UHD on Windows read address 0x170 inside igvk64
/// during the first scene's compiles (two frames in hookshot_vk.dll, and no "driver faulted compiling" line, so the
/// call was not inside guarded_graphics). One thread enters vkCreateShaderModule and vkCreate*Pipelines.
/// Other vendors, and Intel on other systems, are not held. The Intel shader compiles row's Side by side, its Auto on
/// the Arc B-series (intel_compiles.h: where side by side was measured), or RX_VK_NO_INTEL_SERIAL=1 over it: side by
/// side, as before.
/// ask: a create that compiles nothing (VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT), on the replay thread so a
/// draw or dispatch never waits for a compile. It never waits here either: while a worker holds the gate, busy is set and
/// the caller answers VK_PIPELINE_COMPILE_REQUIRED (cold) without asking the driver.
/// (The UHD's 0x170 read was the pipeline cache's data fetched beside builds, which pcache_fetch_lock keeps apart
/// on its own: the preparation's graphics builds pass the gate on Auto from driver 101.9175, IntelPrepareLane below.)
bool intel_compiles_side_by_side();   // (vk_menu.cpp: the row as this run started with it)
bool intel_quick_compute();   // (vk_menu.cpp: the Intel quick compute builds row, as it is now: vk_draw.cpp compute_optimize)

/// Whether translated shaders keep 16-bit floats (vk_shader.cpp): the device's shaderFloat16, or RX_VK_NO_F16 / RX_VK_F16. Without
/// them the translator lowers the game's f16 math to 32 bits and the cooperative-matrix networks are left out (vk_draw.cpp's
/// stand-ins draw their upscale)
bool float16_shaders();
inline bool intel_gate_on() {
#ifdef _WIN32
    static const bool on = [] {
        if (dev.props.vendorID == 0x8086 && intel_compiles_side_by_side())   // (said once: which it is shows in every log)
            logf("vk: Intel's compiler is entered side by side (Intel shader compiles row: Side by side, its Auto on the Arc "
                 "B-series, or RX_VK_NO_INTEL_SERIAL=1)");
        return !intel_compiles_side_by_side() && dev.props.vendorID == 0x8086;
    }();
    return on;
#else
    return false;
#endif
}
/// (hookshot) The shader preparation's threads (vk_draw.cpp prepare_run, precompile_warm, precompile_run) while they build:
/// where intel_prepare_open, their graphics pipelines and shader modules pass the gate side by side (intel_compiles.h
/// intel_prepare_side_by_side_chosen: on Auto from driver 101.9175). Their compute pipelines still take it
inline thread_local bool intel_prepare_lane_on = false;
struct IntelPrepareLane {
    bool was = intel_prepare_lane_on;
    explicit IntelPrepareLane(bool on = true) { intel_prepare_lane_on = was || on; }   // (on false: as it was)
    ~IntelPrepareLane() { intel_prepare_lane_on = was; }
    IntelPrepareLane(const IntelPrepareLane&) = delete;
    IntelPrepareLane& operator=(const IntelPrepareLane&) = delete;
};
bool intel_prepare_side_by_side();   // (vk_menu.cpp: the row as this run started with it, the GPU and its driver)
/// Whether the preparation's graphics builds pass a gate that is on (said once)
inline bool intel_prepare_open() {
    static const bool open = [] {
        const bool o = intel_gate_on() && intel_prepare_side_by_side();
        if (o)
            logf("vk: Intel's compiler is given the shader preparation's graphics pipelines side by side (Intel shader "
                 "compiles row: Auto, driver 101.9175 or newer); its compute pipelines and play one at a time");
        return o;
    }();
    return open;
}
struct IntelDriverGate {
    std::unique_lock<std::mutex> hold;
    bool busy = false;
    /// prepare_ok: a graphics pipeline or a shader module, which a preparation thread builds side by side where
    /// intel_prepare_open (never a compute pipeline)
    explicit IntelDriverGate(bool ask = false, bool prepare_ok = false) {
        if (!intel_gate_on()) return;
        if (prepare_ok && intel_prepare_lane_on && intel_prepare_open()) return;
        static std::mutex mu;
        static std::once_flag once;
        std::call_once(once, [] {
            logf("vk: Intel's compiler is entered by one thread (Intel shader compiles row, RX_VK_NO_INTEL_SERIAL: side by side)");
        });
        if (ask) {
            hold = std::unique_lock<std::mutex>(mu, std::try_to_lock);
            busy = !hold.owns_lock();
        } else {
            hold = std::unique_lock<std::mutex>(mu);
        }
    }
};

/// (hookshot) Whether a stage of this many invocations runs at 32 lanes (pin_subgroup, profile_pinned, profile_graphics): one
/// the GPU pins, and for a stage with a workgroup (compute, task, mesh) 32-lane subgroups that cover it, at most
/// requiredSubgroupSize * maxComputeWorkgroupSubgroups invocations (VUID-VkPipelineShaderStageCreateInfo-pNext-02756), a
/// limit the spec sets no minimum for. The default, 64: a task or mesh workgroup has 63 threads at most (a 6-bit count), and
/// the mesh fallback runs the same workgroups as compute shaders
inline bool pins_32(VkShaderStageFlags stage, uint64_t invocations = 64) {
    if (!(dev.sg32_stages & stage)) return false;
    const VkShaderStageFlags workgroup = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT;
    return !(stage & workgroup) || invocations <= 32ull * dev.max_workgroup_subgroups;
}

/// (hookshot) Where a storage buffer binding starts: the address rounded down to this, the shaders' offsets counted from there
/// (vk_shader.cpp make_profile / host_info, the translator's ssbo_align_mask; vk_draw.cpp's descriptor writer). At least 16
/// bytes, whatever the device allows: the translator reads 8- and 16-byte accesses through vector views (offset >> 3, >> 4),
/// exact only while a binding starts on a 16-byte boundary. At AMD's 4 bytes an aligned access could start at any word of the
/// binding and the view read the vector before it: OoT's light colours shifted (green lighting, cyan sky). Found for Lichii
/// (zortos293/Lichii#295, Fritchii 57ed438cd, from Matt Artist and sharkiix); NVIDIA's own alignment is 16 already
inline uint64_t storage_binding_align() {
    return dev.props.limits.minStorageBufferOffsetAlignment > 16 ? dev.props.limits.minStorageBufferOffsetAlignment : 16;
}

/// A range of guest memory as the GPU sees it: a buffer (an imported pool), the offset in it, and its device address
struct BufferRef {
    VkBuffer buffer = VK_NULL_HANDLE;
    uint64_t offset = 0, size = 0;
    VkDeviceAddress address = 0;
    explicit operator bool() const {
        return buffer != VK_NULL_HANDLE;
    }
};
bool memory_init();                                   // vk_memory.cpp
void memory_cpu_owned(uint64_t guest, uint64_t size);   // (hookshot: words the replay writes on the CPU, left out of write-backs)
// (hookshot) The replay's own CPU writes of guest memory, by GPU address: every one goes through guest_cpu_write (or, for a
// write made in pieces, host->gpu_write and then guest_cpu_wrote over the whole range), so that the write-back diff's shadows
// hear of it before this submission's write-back (vk_memory.cpp, "the write-back's diff"). tests/test_wb_diff_cpu_writes.py
int guest_cpu_write(uint64_t gpu, const void* src, uint64_t n);
void guest_cpu_wrote(uint64_t gpu, uint64_t n);
void memory_table_begin();                         // (hookshot: a recording's page table changes held back for its upload commands)
bool memory_table_flush();
uint64_t memory_guest_pages();                        // (hookshot: the device address of guest memory's page table, 0: none)
void page_table_census_log(const char* when);         // (hookshot: the guest pools outside the page table's windows, page_table_census.h)
void import_stats_log(const char* when);              // (hookshot: guest-memory imports made, refused by the driver, held)
void memory_sync();                                   // (at each submit: pools the game made or let go)
extern std::atomic<int> native_zstd_default;          // (HOS_OPT_NATIVE_ZSTD: 1 or 2 once the device's policy is made, 0 before)
extern std::atomic<int64_t> memsync_lock_wait_ns;     // (hookshot, diagnostics: time memory_sync waited for its two locks; the slow-submit line)
extern std::atomic<int64_t> memsync_part_ns[3];       // (hookshot, diagnostics: submit_memory_work's memory_sync, memory_take_capture, memory_collect_written)
bool memory_pool_mirror_on();   // (RX_VK_POOL_MIRROR)
bool pools_mirrored();   // (vk_memory.cpp mirror_on: the buffer pools have VRAM mirrors, the discrete GPUs by default)
BufferRef gpu_buffer(uint64_t gpu, uint64_t size);   // (empty when no pool holds the range)
/// A range as a binding of the replay sees it: the pool's VRAM mirror when it has one (vk_memory.cpp), else the
/// imported pool. written: the GPU may write it (copied back to guest memory at the submission's end).
BufferRef gpu_buffer_bind(uint64_t gpu, uint64_t size, bool written);
BufferRef stream_copy(const void* src, uint64_t n);   // vk_draw.cpp: bytes in the recording's stream, as a binding
/// Authored constants in the recording's stream: never recycled until its recording completes.
/// Fill mapped, then flush memory through binding.offset + binding.size before GPU use.
struct UniformUpload {
    BufferRef binding;
    uint8_t* mapped = nullptr;
    VmaAllocation memory = nullptr;
};
UniformUpload uniform_upload(uint64_t size);   // empty: no recording or no room; no history consumed
/// Changes when a read binding remembered earlier must be looked up again (a pool left, a mirror was made, a new submission)
uint64_t gpu_bind_stamp();
/// Around each submission's recording: mirrors wanted since the last one are made (begin), what the GPU wrote into
/// mirrors goes back to guest memory (end, outside any pass, before the closing barrier)
void memory_begin_submission();
void memory_sync_mirrors_before_segments();   // (hookshot: vk_memory.cpp)
bool probe_on();                                // (hookshot: vk_draw.cpp, RX_VK_PROBE)
bool probe_serial();
void probe_dump_all(const char* why);
void probe_log(uint64_t frame);
void memory_end_submission(VkCommandBuffer cmd, uint64_t part = 0);   // (part: the recording cmd is, for the pages it writes back)
/// The game made a memory pool (gpu address, bytes): imported in the background, before it is used
/// RX_VK_CHECKPOINTS: the draws the GPU reached, logged once the device is lost (vk_draw.cpp)
void checkpoints_report();
/// The device is lost: that report once, then the process ends (vk_replay.cpp). why: the FATAL line, when it is not that the
/// driver returned VK_ERROR_DEVICE_LOST (a hang it never reported: gpu_hang_watch_start)
[[noreturn]] void device_lost(const char* why = nullptr);
/// VK_AMD_buffer_marker's buffer, for RX_VK_CHECKPOINTS on a device without the NV checkpoints (vk_draw.cpp)
void buffer_markers_init();
void coopmat_init();   // vk_coopmat.cpp (once the device is made)
/// A marker of another kind of GPU work (m: mirror sync, b: write-back, u: texture upload, g: GPU unswizzle; key: its
/// pool or texture), RX_VK_CHECKPOINTS
void checkpoint_mark(VkCommandBuffer cmd, uint64_t key, char kind);

/// Parallel replay (vk_replay.cpp, RX_VK_PARALLEL): while segments of a submission are recorded on several threads,
/// what they share (textures and their uploads, programs, pipelines, samplers, pools and memory stamps) is used under
/// one lock; the per-draw caches are each thread's own
extern std::atomic<bool> par_active;
/// (contention: how often the lock was taken and the time threads waited for it, summed over the threads' own counters)
void par_counts_sum(int64_t* locks, int64_t* wait_ns);
extern std::atomic<int64_t> par_lock_wait_ns, par_locks;   // (contention: the time threads waited for it)
/// (RX_VK_PARLOCK_STATS) a recording thread starts or ends a segment; a draw or dispatch starts
void par_stats_segment(bool begin);
void par_stats_draw();
void par_stats_log();
/// (RX_VK_PARLOCK_STATS) why a recording thread's lookup went to the lock: par_why(kind) while segments are recorded
enum ParWhy : int {
    PW_BIND_WRITTEN, PW_BIND_NO_TL, PW_BIND_TL_GEN, PW_BIND_TL_RANGE, PW_BIND_MIRROR_STATE, PW_BIND_SYNC_EPOCH, PW_BIND_SYNC_SEG, PW_BIND_SIZE,
    PW_VIEW_NEW, PW_VIEW_VERSION, PW_VIEW_DGEN, PW_TOUCH_VIEW, PW_TOUCH_SLOT, PW_SLOT_NEW, PW_SLOT_HANDLE, PW_SLOT_VERSION,
    PW_SLOT_DGEN, PW_QUICK_NOT_UPLOADED, PW_QUICK_LATER_SEG, PW_QUICK_EPOCH, PW_COUNT
};
void par_why(int kind);
/// (vk_texture.cpp) RX_VK_GONE_RING=1 (off by default): whether a texture resolved at destroy generation `from` is still
/// alive at `to`: no texture_destroy_generation bump between them was its own (or a sweep of all, the deferred ASTC uploads').
/// A recording thread's view and slot caches then outlive another texture's eviction instead of all going stale at each one
bool texture_gone_ring_on();
struct Texture;
bool texture_kept_since(const Texture* tex, uint64_t from, uint64_t to);
/// (RX_VK_PARLOCK_STATS) a segment's recording in parts (ns): set up, before its first draw, its draws, after its last
/// draw's start, and its command buffers ended
void par_stats_segment_parts(int64_t t0, int64_t ta, int64_t tc, int64_t t1);
std::recursive_mutex& par_mutex();
int64_t par_now_ns();
/// RX_VK_PARLOCK_STATS=1: each ParLock place's takings, waits and holds while segments are recorded, and the
/// recording threads' draws by their place in a segment, logged with the parallel replay's line (vk_replay.cpp)
extern bool par_stats_on;
int par_stats_site(const char* file, unsigned line);
void par_stats_note(int site, int64_t wait_ns, int64_t hold_ns, bool released);
/// the shared counters each ParLock bumped (par_locks, par_lock_wait_ns) went to one cache line that every recording
/// thread wrote ~1,000 times a command buffer: each thread counts its own now (par_counts_add), summed when the line is logged
void par_counts_add(int64_t locks, int64_t wait_ns);
struct ParLock {
    bool on;
    int site = -1;
    int64_t t_held = 0;
    explicit ParLock(bool want = true, const char* file = __builtin_FILE(), unsigned line = __builtin_LINE())
        : on(want && par_active.load(std::memory_order_relaxed)) {
        if (!on) return;
        if (par_mutex().try_lock()) {
            par_counts_add(1, 0);
            if (par_stats_on) site = par_stats_site(file, line), t_held = par_now_ns();
            return;
        }
        const int64_t t0 = par_now_ns();
        par_mutex().lock();
        t_held = par_now_ns();
        par_counts_add(1, t_held - t0);
        if (par_stats_on) site = par_stats_site(file, line), par_stats_note(site, t_held - t0, 0, false);
    }
    ~ParLock() {
        if (!on) return;
        if (site >= 0) par_stats_note(site, 0, par_now_ns() - t_held, true);
        par_mutex().unlock();
    }
    ParLock(const ParLock&) = delete;
    ParLock& operator=(const ParLock&) = delete;
};
void memory_pool_created(uint64_t gpu, uint64_t size);
/// a game pool made, with its NVNmemoryPoolFlags (the export mkwvk_pool_flags)
void memory_pool_flags(uint64_t gpu, uint64_t size, uint32_t flags);
/// (RX_VK_POOL_MIRROR) the timeline reached `done`: the staged write-backs of never-imported pools up to it written into guest memory
/// (vk_replay.cpp calls it wherever it learns a value is done, before reporting it)
void memory_staged_apply(uint64_t done);
/// (RX_VK_POOL_FINALIZE) a live game pool finalized (the export mkwvk_pool_finalized): its chunks retire once no live pool is left in them
void memory_pool_finalized(uint64_t gpu, uint64_t size);
/// the CPU is about to read [guest, guest + size) (invalidate): its game pool's write-backs are made from now on
void memory_cpu_reads(uint64_t guest, uint64_t size);
/// (HOS_NOACCESS_RAM, on unless =0) the pools the game made without CPU access keep no zero pages in RAM (vk_memory.cpp)
bool noaccess_ram_on();
/// whether [guest, guest + size) lies in one game pool made with NVN's CPU_NO_ACCESS flag
bool memory_in_noaccess_pool(uint64_t guest, uint64_t size);
/// whether every page of [guest, guest + size) is only reserved: nobody wrote it, it reads as zeros (no page is touched)
bool memory_all_reserved(uint64_t guest, uint64_t size);
/// (vk_replay.cpp) whether a live texture's storage lies in [gpu, gpu + size)
bool replay_tex_storage_in(uint64_t gpu, uint64_t size);
/// Whether guest memory in [lo, hi) is in an imported pool, live or retired (the GPU may read or write it)
int memory_guest_imported(uint64_t lo, uint64_t hi);
int memory_guest_contained(uint64_t lo, uint64_t hi);   // (whether one imported pool holds all of [lo, hi): vk_texture.cpp upload_unswizzle_gpu)
/// (hookshot) The game freed the address region [lo, hi): what no import holds of it is decommitted (vk_memory.cpp)
void memory_guest_release(uint64_t lo, uint64_t hi);
void memory_stats(int64_t* mirrors, uint64_t* mirror_mb, int64_t* sync_bytes, int64_t* sync_copies, int64_t* wb_bytes);
// Page write generations (vk_memory.cpp, after totk-pc-recomp's vk_memory.c): at each submit the guest pages the CPU
// wrote since the last one (the soft write watch) are stamped with a new generation; a texture uploaded at
// generation g is stale when a page of its storage carries a newer one. GPU writes into guest memory that textures
// may be read from (storage buffers, buffer copies) are stamped the same way.
void memory_collect_written();
/// RX_VK_CAPTURE (on with the mirrors; =0 off): at a submit, on the submitting thread, the pages the CPU wrote since the
/// last one, and a copy of them as they are then; the replay stamps them and fills the mirrors from that copy
void memory_capture_submit();
/// The replay of the next submit: its capture (false: none, the pages are collected now as before)
bool memory_take_capture(uint64_t value, uint64_t completed);
void memory_trace_counts(int64_t* late_ns, int64_t* late_n, int64_t* scatter_bytes);   // (RX_VK_FRAME_TRACE)
int64_t memory_late_wait_ns();   // (hookshot: RX_VK_FRAME_TRACE's late_wait_ms)
bool memory_capture_now(uint64_t value, uint64_t completed);   // (hookshot: made and taken at once)
uint64_t memory_captures_begun();   // (hookshot: how many captures have been begun so far; any thread)
/// The submission the replay records next (bindings note it: a pool's mirror is in use until it is done)
void memory_recording_value(uint64_t value, uint64_t completed);
// (hookshot) The recording being made, as vk_replay.cpp numbers them (Recording::part), and the newest of them in which
// the GPU reads guest memory in place (a pool bound with no mirror, a mirror's dirty pages copied from guest memory, a
// mirror made): a CPU read of GPU results that returned before such a part let the game write what that part still reads
void memory_recording_part(uint64_t part);
uint64_t memory_in_place_part();
/// RX_VK_TEX_CAPTURE (on with the capture; =0 off): the storage of a texture uploaded from guest memory joins the
/// capture (its pool up to 256 MB, else its 2 MB regions), and what the capture took of it is kept for the uploads
void memory_note_texture_upload(uint64_t guest, uint64_t size);
/// Whether [guest, guest + n) has pages kept as a capture took them
bool memory_has_shadow(uint64_t guest, uint64_t n);
/// A read of guest memory by the replay as the submission being recorded had it: the pages a kept capture holds from
/// there (the game writes several submits ahead of the replay), the rest from guest memory. False when unreadable
bool memory_read_as_submitted(uint64_t gpu, void* dst, uint64_t n);
/// (HL_UBO_CHECK) the game pool holding guest address g: its range and NVN flags (false: in none)
bool memory_nvn_pool_of(uint64_t guest, uint64_t* lo, uint64_t* hi, uint32_t* flags);
/// (RX_VK_CAP_ONLY_GPU) a present: the capture's per-frame counts logged every 10 s (vk_memory.cpp)
void memory_cap_present();
/// (HL_UBO_CHECK) the texture storage the captures take, sorted and merged
std::vector<std::pair<uint64_t, uint64_t>> memory_tex_capture_ranges();
// ---- (Hookshot) HL_UBO_CHECK=1 (vk_ubo_check.cpp; docs/native-engine/direct-emission.md section 9): a measurement, no
// behaviour change. Each uniform-buffer bind's bytes as hashed at the bind, the recording's end and the submit
// (NOP_UBO_CHECK, host/nvn_native.c) against what the replay reads as submitted; and of the pages the capture copies in a
// frame, which the frame's records read and how ----
bool ubo_check_on();
enum UboRefKind : uint32_t { kRefUboEqual = 1, kRefUboOther = 2, kRefVertex = 4, kRefIndex = 8, kRefStorage = 16,
                             kRefIndirect = 32, kRefOther = 64 };
/// a command buffer's records begin (the replay thread's pass over them, the dry pass included; never a worker's)
void ubo_check_begin_cmd();
/// a NOP_UBO_CHECK record met in that pass; updated: an earlier UpdateUniformBuffer of the stream overlaps the range
void ubo_check_bind(const nvn_p_ubo_check& k, bool updated);
/// an UpdateUniformBuffer in that pass that overlaps a bound uniform range
void ubo_check_update_into_bound();
/// [gpu, gpu + size) read by a record of that pass (a page of it captured this frame is read by it)
void ubo_check_ref(uint64_t gpu, uint64_t size, uint32_t kind);
/// the pages a capture copies (capture_make)
void ubo_check_captured(const uint32_t* pages, int64_t n);
/// a present: the frame's pages classified, the tables logged every 10 s
void ubo_check_frame();
struct SubmittedRead { uint64_t gpu; void* dst; uint64_t n; };
void memory_read_as_submitted_many(const SubmittedRead* reads, size_t count);   // (pools_mu once for all of them)
bool pools_mirrored();   // (vk_memory.cpp mirror_on: the buffer pools have VRAM mirrors)
bool memory_sparse_wait(VkSemaphoreSubmitInfo* w);   // (vk_memory.cpp, RX_VK_MIRROR_SPARSE: a submission's wait for the sparse binds; dev.present_mu held)
uint64_t memory_capture_view();          // (bumped when a capture is published or any page is stamped)
uint32_t memory_page_stamp(uint64_t gpu); // (that address's page only)
uint64_t gpu_pool_end(uint64_t gpu);   // (hookshot) where the memory pool holding that address ends, 0: in none (vk_memory.cpp)
uint64_t gpu_pool_start(uint64_t gpu); // (EvilOOT) and where it begins
uint64_t gpu_pool_piece(uint64_t gpu, uint64_t n, bool& in_pool);   // (hookshot) how much of a range from gpu one import can hold (vk_memory.cpp)
bool create_buffer_cached(uint64_t size, VkBufferUsageFlags usage, VkBuffer& buffer, VmaAllocation& allocation,
                          void** mapped, bool dedicated = false);   // (vk_vma.cpp: cached host memory, mapped)
void flush_mapped(VmaAllocation allocation, uint64_t size);
bool host_cached(VmaAllocation allocation);   // (its memory type has VK_MEMORY_PROPERTY_HOST_CACHED_BIT)
bool host_coherent(VmaAllocation allocation);   // (its memory type has VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
void flush_mapped_range(VmaAllocation allocation, uint64_t offset, uint64_t size);
void invalidate_mapped(VmaAllocation allocation, uint64_t size);   // (the CPU is to read what the GPU wrote: a no-op in coherent memory)
bool flush_mapped_checked(VmaAllocation allocation, uint64_t size);
bool invalidate_mapped_checked(VmaAllocation allocation, uint64_t size);
void memory_stamp_gpu(uint64_t guest, uint64_t size);   // (a GPU write: memory_stamp, and the pages noted)
void memory_protect_gpu(uint64_t guest, uint64_t size);  // (RX_VK_PROTECT_BARE=1: pages a shader writes through a table pointer)
/// (vk_replay.cpp) guest memory as the stream's place sees it: as submitted, the stream's uniform updates before it over it
bool ub_read(uint64_t addr, void* dst, uint64_t n);
/// [guest, guest + n) as of the submit being replayed: live itself, or scratch holding it with the kept pages over it. first: a
/// texture's first upload, which takes only the copies the submission being recorded took (RX_VK_FIRST_UPLOAD_OWN, issue 66);
/// again: a re-upload, the same (RX_VK_REUPLOAD_OWN)
const uint8_t* memory_as_submitted(uint64_t guest, const uint8_t* live, uint64_t n, std::vector<uint8_t>& scratch, bool first = false,
                                   bool again = false);
void memory_drop_shadow(uint64_t guest, uint64_t size);   // (a write the capture did not take: the copies go)
/// (EvilBoyce) the newest submission value whose write-back reaches into [guest, guest + size) (0: none ever); *ever set
/// when any write-back ever did
uint64_t memory_writeback_value(uint64_t guest, uint64_t size, bool* ever, uint64_t* part = nullptr, uint64_t* whole = nullptr);
bool memory_writeback_ever(uint64_t guest, uint64_t size);   // (hookshot) its *ever without a lock: invalidate_quick
void memory_note_readback(uint64_t guest, uint64_t size);   // (PR 430) a CPU read of GPU results: see memory_rb_refresh
bool texture_storage_any(uint64_t gpu, uint64_t size);   // (vk_replay.cpp) a texture the game made has its storage there
bool replay_render_thread_on();   // (vk_replay.cpp) the replay runs on the render thread (RX_VK_ASYNC, Threaded rendering)
// (hookshot, diagnostics) RX_VK_LOG_RB_WRITERS=1: what wrote the pages a readback waits for. The replay says what it is recording
// (memory_writer_note: the op, kRbWriterUb for the uniform updates written at a recording's end, a program's key for a storage
// buffer it writes) and counts its draws and dispatches (memory_count_work); every page a write-back is noted for keeps the
// first and the last such writer of its newest submission. memory_rb_writers: those of a range (false: none known)
constexpr uint32_t kRbWriterUb = 0x10000, kRbWriterWb = 0x10001;
struct RbWriter {
    uint64_t value = 0, part = 0, work = 0, key = 0;
    uint32_t what = 0;
};
bool rb_writers_on();
void memory_writer_note(uint32_t what, uint64_t key);
void memory_writer_key(uint64_t key);   // (the program of the draw or dispatch noted: its key)
void memory_count_work();
uint64_t memory_work_count();
bool memory_rb_writers(uint64_t guest, uint64_t size, RbWriter& first, RbWriter& last, int* pages);
// (hookshot) RX_VK_READBACK_EARLY=1 (opt-in): a CPU read of pages the GPU wrote in place (no mirror: the Steam Deck) waits for the
// part their last writer was recorded in, not for the whole submission. The ranges whose reads waited are noted
// (memory_rb_waited); a GPU write in place to them keeps its part (early_in_place_write, note_direct_write's) and asks for that
// part to end right after it (memory_split_wanted; memory_rb_waited_range for a uniform update the stream makes).
// memory_in_place_writer_part: that part, when the newest write in place it knows is the range's newest (whole), else 0
bool readback_early_on();
/// (RX_VK_LOG_EARLY_CHECK, vk_replay.cpp: log only) a GPU write in place the replay records now (kind 0 a binding, a copy or clear;
/// 1 over 1 MiB; 2 a bare or wide storage range); the pages the soft write watch reported (full: memory_collect_written's, begun as
/// collection gen, from early_check_collect_begin: 0 when the check is off)
void early_check_gpu_write(uint64_t lo, uint64_t hi, uint64_t value, uint64_t part, int kind);
/// (hookshot, vk_replay.cpp: frame overlap) a draw or a dispatch is recorded now (vk_draw.cpp push_constants); follows: a
/// dispatch, or a draw whose program follows pointers into the game's memory: its recording reads it at the GPU's time
void frame_overlap_op(bool follows);
/// (hookshot, vk_memory.cpp, for vk_replay.cpp's frame ahead counters) the mirror syncs' dirty pages so far from the capture
/// taken last and from guest memory as it was at the replay; and the next capture to be taken, looked at: its pages and pools
void memory_sync_sources(int64_t* capture, int64_t* live);
void memory_capture_peek(int64_t* pages, int64_t* pools);
void early_check_cpu_pages(const uint32_t* pages, int64_t n, bool full, uint32_t gen);
uint32_t early_check_collect_begin();
void early_in_place_write(uint64_t lo, uint64_t hi, uint64_t value);
uint64_t memory_in_place_writer_part(uint64_t guest, uint64_t size, uint64_t whole);
void memory_rb_waited(uint64_t guest, uint64_t size);
bool memory_rb_waited_range(uint64_t guest, uint64_t size);
bool memory_split_wanted();
bool memory_readback_early_active();   // (a read of pages written in place has waited: the tracking is in use)
void memory_note_cpu_read(uint64_t guest, uint64_t size);   // (invalidate) a CPU read: a large binding over it keeps its write-back
void memory_note_cpu_access(uint64_t guest, uint64_t size, bool write);   // (and a CPU write a mirror sync copies: wb_learn.h)
bool memory_wb_followed(uint64_t lo, uint64_t hi);   // (whether a large binding wb_learn.h follows overlaps [lo, hi))
bool memory_rb_refresh(VkCommandBuffer up);
void memory_rb_recording_begun();   // (hookshot) at a recording's start, on its thread: the submission it joins (memory_rb_refresh)
void memory_rb_segments_begin(uint64_t base, uint64_t n);   // (and a parallel replay's segments: their order, base on)
/// (hookshot) a range a program may write in the mirror that is not bound as written (not copied back): memory_rb_refresh
void memory_note_gpu_write(uint64_t gpu, uint64_t size);
/// (hookshot, RX_VK_UB_SNAPSHOT's guard, vk_memory.cpp) the GPU writes this thread's recordings have noted that guest memory
/// may not have yet: the submission being recorded's, in all its parts, and earlier submissions' until the GPU has done them.
/// Begun at a submission's start (not at a part's); asked by uniform_range for a uniform range (0 none, 1 in the submission
/// being recorded, 2 in an earlier one the GPU has not done)
void memory_gpu_writes_begin();
int memory_gpu_written(uint64_t guest, uint64_t size);
bool memory_gpu_writes_any();
/// (vk_draw.cpp) whether uniform buffers are copied into the stream as submitted (RX_VK_UB_SNAPSHOT; every Intel GPU)
bool uniform_snapshot_on();
/// (vk_replay.cpp) The GPU's progress on the recordings' timeline, and a wait for it to reach v
uint64_t vk_timeline_completed();
/// A future submission completion covering images retired during replay; zero: no safe value.
uint64_t vk_retirement_value();
void vk_timeline_wait(uint64_t v);
void vk_tl_note(const char* what, uint64_t a = 0, uint64_t b = 0);   // (stream R2, vk_replay.cpp: an event of RX_VK_TL's timeline from another file)
void gpu_tail_note_late(uint64_t v);   // (vk_replay.cpp: a capture waited for v's late pages: the GPU's busy tail before it)
/// (RX_VK_LATE_DEFER) vk_memory.cpp: the highest late value a pending fix waits for (0: none); the fixes whose value done
/// reached, applied (the late slots copied again from guest memory). vk_replay.cpp: the highest timeline value a submit sent to
/// the queue signals; the fix thread woken for a fix of value v
uint64_t memory_late_fix_pending();
void memory_late_fix_apply(uint64_t done);
void memory_late_fix_wait_range(uint64_t guest, uint64_t n);   // (before a CPU upload reads guest memory: a pending late page's value)
uint64_t vk_timeline_signal_sent();
void vk_timeline_wait_sent(uint64_t v);   // (a wait for a value already sent: no flush, safe under any lock)
bool late_fix_wait_unlocked();   // (vk_replay.cpp: a pending late fix's value waited for before the queue's lock; false: a poll)
void late_fix_wake(uint64_t v);
/// (vk_replay.cpp) Waits (at most timeout_ns) for one part of a submission recorded so far (Recording::part, as memory_recording_part
/// gives it) to be done on the GPU: 1 when it is, 0 when the wait ran out, -1 when that part cannot be waited for (the recordings
/// have no timeline of their own, RX_VK_PER_QUEUE_FENCES=0, no part number, or the part is not known)
int vk_part_wait(uint64_t part, uint64_t timeout_ns);
uint32_t memory_generation();
/// 1: a page of [guest, guest + size) was written after generation gen; 0: none was
bool memory_written_since(uint64_t guest, uint64_t size, uint32_t gen);
void memory_stamp(uint64_t guest, uint64_t size);   // a write the watch does not see (GPU writes, host writes)
/// The page runs of [guest, guest + size) written after gen, as byte ranges from guest (appended to out)
void memory_written_runs(uint64_t guest, uint64_t size, uint32_t gen, std::vector<std::pair<uint64_t, uint64_t>>& out);
uint64_t memory_pages_collected();                  // (statistics)

/// An NVN format as Vulkan stores it (vk_formats.cpp): ASTC is decoded to RGBA8, block_w x block_h
/// Bytes per block and block size of an NVN format (ASTC blocks are 16 bytes)
int nvn_block_size(int format, int* bw, int* bh);

struct VkFormatInfo {
    VkFormat format;
    bool astc;
    int block_w, block_h;
};
VkFormatInfo vk_format(int nvn_format);
bool is_depth_format(VkFormat f);
bool has_stencil(VkFormat f);

// what each allocation is for, by kind and where it landed (RX_VK_RES_LOG=1: counted, and logged every 600 presents).
// A call site sets the kind for the allocations it makes with MemKindScope; images are told apart by their usage
enum class MemKind : uint8_t { Other, Texture, Target, Mirror, WbShadow, Capture, Stream, Staging, Readback, Scratch, BcCache, Count };
extern thread_local MemKind mem_kind_tag;
// (HOS_HOST_SPLIT, host/hos_hostsplit.c: vk_vma.cpp) name a range of this process's memory for the census of what is outside the game's;
// nothing when the executable lacks the export or the switch is off
void host_tag(const void* ptr, uint64_t size, const char* name);
void host_untag(const void* ptr);
struct MemKindScope {
    MemKind prev;
    explicit MemKindScope(MemKind k) : prev(mem_kind_tag) { mem_kind_tag = k; }
    ~MemKindScope() { mem_kind_tag = prev; }
};
bool res_log_on();
/// one line: bytes by kind and memory class (VRAM, VRAM the CPU maps, system cached, system uncached)
void mem_kinds_log();
void memory_res_log();   // (vk_memory.cpp: the process line, then mem_kinds_log)
void res_note_pipeline_use(VkPipeline pl);   // (vk_draw.cpp, RX_VK_RES_LOG: a pipeline bound)
/// (vk_draw.cpp) graphics pipelines made, pipelines ever bound, compute shader modules let go (RX_VK_CS_MODULE_DROP)
void res_pipeline_counts(size_t* graphics, size_t* used, int64_t* modules_dropped);
// device memory (vk_vma.cpp, Vulkan Memory Allocator)
bool vma_init(PFN_vkGetInstanceProcAddr gipa);
/// (textures: from the textures' own pool, the one image_compact_* moves allocations in: vk_texture.cpp's compaction)
bool create_image(const VkImageCreateInfo& ci, VkImage& image, VmaAllocation& allocation, bool dedicated = false, bool target = false,
                  bool textures = false);
// (hookshot) the textures' pool compacted: VMA's defragmentation, a pass at a time (vk_texture.cpp's compact_step)
struct ImageMove {
    VmaAllocation src;   // (the allocation to move: it stays the texture's, and points at the new place once the pass ends)
};
/// The free space inside the textures' pool's blocks, what the blocks hold in all, and the size of those made at the start
/// (kept whatever is in them); false without the pool
bool textures_pool_usage(uint64_t* block_bytes, uint64_t* free_bytes, uint64_t* kept_bytes = nullptr);
bool image_compact_begin(uint64_t max_bytes_a_pass, uint32_t max_moves_a_pass);
bool image_compact_active();
/// A pass begun: the moves VMA asks for. False: nothing left to move, the compaction is over (then *freed_bytes and
/// *freed_blocks say what went back to the driver in all)
bool image_compact_pass(std::vector<ImageMove>& moves, uint64_t* freed_bytes, uint32_t* freed_blocks);
/// The new image of move i bound at its new place; false: not bound (the caller destroys the image and ignores the move)
bool image_compact_bind(size_t i, VkImage image);
void image_compact_ignore(size_t i);
/// The pass ended (its old images destroyed by the caller, nothing of the pool freed since it began). False: that was
/// the last one; then *freed_bytes and *freed_blocks say what went back to the driver in all
bool image_compact_pass_end(uint64_t* freed_bytes, uint32_t* freed_blocks);
void destroy_image(VkImage image, VmaAllocation allocation);
/// (hookshot) fn on the thread that destroys images, in order (vk_vma.cpp): a driver call the render thread need not wait for
void reap(std::function<void()> fn);
/// What an allocation really takes (VkMemoryRequirements.size: padding, alignment, the driver's metadata), 0 for none
uint64_t allocation_size(VmaAllocation allocation);
/// (/030) the size from which an image gets memory of its own (RX_VK_BIG_IMAGE_MB, 16 MB; 0: none)
uint64_t big_image_bytes();
/// (dedicated: its own memory object, not a share of a 64 MB block: for the 16 to 32 MB ones that fit two to a block and leave
/// the rest of it free)
bool create_buffer(uint64_t size, VkBufferUsageFlags usage, bool host_visible, VkBuffer& buffer,
                   VmaAllocation& allocation, void** mapped, bool dedicated = false);
void destroy_buffer(VkBuffer buffer, VmaAllocation allocation);
/// A buffer in VRAM only (within the driver's budget), or false
bool create_device_buffer(uint64_t size, VkBufferUsageFlags usage, VkBuffer& buffer, VmaAllocation& allocation, bool dedicated = false);
// (vk_vma.cpp, RX_VK_MIRROR_SPARSE: a sparse-resident buffer, and its blocks' memory one at a time)
bool create_sparse_buffer(uint64_t size, VkBufferUsageFlags usage, VkBuffer& buffer, VkMemoryRequirements& req);
bool alloc_sparse_block(const VkMemoryRequirements& req, VmaAllocation& allocation, VkDeviceMemory& memory, uint64_t& offset);
void free_sparse_block(VmaAllocation allocation);
void destroy_sparse_buffer(VkBuffer buffer);
/// Device-local memory this process uses and what the driver allows it now (VK_EXT_memory_budget), summed over the
/// device-local heaps; false when unknown
bool vram_usage(uint64_t* used, uint64_t* budget, uint64_t* block_free = nullptr);
/// (vk_memory.cpp) the largest device-local heap's size: the card's video memory (0: none)
uint64_t device_vram_bytes();
/// (a test: RX_VK_TEST_VRAM_MB=<n> takes the card's VRAM as at most n MB wherever the renderer sizes something by it: the
/// texture pool's blocks at the start, the mirrors' budget, the texture budget's rule, the auto settings. With RX_VK_TEST_ALLOWED_MB a
/// large card plays a small one's whole policy. Unset: the card's own)
uint64_t test_vram_bytes(uint64_t heap);
/// vram_usage asked of the driver now (VMA asks again for a new frame index), for the status line; false when the driver
/// gives no budget (VK_EXT_memory_budget): used is then the game's own allocations
bool vram_usage_now(uint64_t* used, uint64_t* budget);
void vram_budget_tick();
void vma_log_heaps();
/// one log line: which memory type and heap an allocation landed in (device-local / host-visible / cached)
void log_alloc_where(const char* what, VmaAllocation allocation);
/// GPU reads straight from imported guest memory outside the buffer bindings' count: texel buffer views, GPU unswizzles
extern std::atomic<int64_t> st_import_texel_views, st_import_texel_bytes, st_import_unswizzle_bytes;
/// (hookshot, vk_draw.cpp) the pipelines the driver refused for want of memory so far (VK_ERROR_OUT_OF_DEVICE_MEMORY or
/// _HOST_MEMORY): texture_frame gives textures up when it grows
extern std::atomic<int64_t> st_driver_out_of_memory;
void vma_log_image_blocks();   // (the image pools' blocks: what they hold, and their free ranges)
PFN_vkGetInstanceProcAddr instance_proc();   // vk_main.cpp
/// (hookshot, the Insert menu's Bug report) The device the game runs on and its driver, as the issue form asks them: "NVIDIA
/// GeForce RTX 4090, NVIDIA 580.95.05" (vk_main.cpp; the log has only the driver's packed number)
std::string device_report_text();
/// (hookshot, the Insert menu's Bug report: its picture) A PNG of the next present, as the control bridge's shots are taken
/// (vk_replay.cpp shot_ask: an image and a buffer of their own, copied from the game's frame, read back once the GPU is past it)
int shot_ask_next(const char* path, void (*done)(void* ctx, int64_t present, int ok), void* ctx);

bool create_swapchain(uint32_t width, uint32_t height);
void present_thread_drain();   // (vk_replay.cpp: the presenter thread's present made, RX_VK_PRESENT_THREAD)
/// (hookshot) ReShade (and RenoDX, a ReShade add-on) in the process, or RX_VK_RESHADE=1: the presents on the graphics queue and the
/// swapchain's images drawable, as ReShade's effects and RenoDX's HDR pass need. RX_VK_RESHADE=0: never
bool reshade_compat();
int swapchain_framegen();   // (vk_main.cpp: frame generation's fixed multiplier as the swapchain is made for it, 0 none)
/// (hookshot) present_image's frame slots (vk_replay.cpp frames[]), at most; ImGui keeps one more vertex buffer, and the
/// overlays keep what they let go one more present (vk_imgui.cpp ImageCount, kFramesLater)
constexpr int kPresentSlotsMax = 8;
int present_slots_for(int framegen, bool two_sets);   // (vk_replay.cpp: the slots present_image uses; create_swapchain's)
bool swapchain_dlssg();     // (vk_main.cpp: and DLSS-G makes its sets: V-Sync Auto's FIFO)
void retire_swapchain();   // (dev.present_mu held)
bool invalidate_lost_surface(VkResult result);   // (dev.present_mu held)
bool replay_start();                          // vk_replay.cpp
bool precompile_wanted();                     // vk_draw.cpp
void precompile_run(void (*progress)(size_t done, size_t total));
void precompile_index_only();   // cached load-at-create metadata, without a preparation pass
void texture_pipelines_warm();                 // (vk_texture.cpp: the ASTC decoder, BC encoders and GPU unswizzle made before the game)
bool prepare_run(void (*progress)(size_t done, size_t total), bool background, bool refresh_states = false);
bool prepare_is_update();
void prepare_background();
void state_list_run();                        // (an update: the state list's pipelines noted before precompile_run)
/// (RX_VK_SHIPPED_STATES, on unless 0) the shipped pipeline state list changed since state_list_prepare last went through it: the
/// start calls state_list_run when the shaders needed no preparing, so that precompile_run builds its pipelines
bool state_list_pending();
/// (hookshot) A prediction a start began and did not finish (closed, or ended in it): the next start runs it again
bool predict_pending();   // vk_draw.cpp
void predict_run(void (*progress)(size_t done, size_t total));   // (after a prepare_run that prepared: the notes' predictions)
/// (hookshot) Compile shaders: whether a preparation builds the predicted pipelines too (All), or leaves them out (Most, the
/// default). RX_VK_COMPILE_SHADERS=all or most (the game's --compile-shaders), else compile_shaders= in hookshot_options.ini
/// (1 All, 0 Most)
bool compile_all();   // vk_draw.cpp
/// (hookshot) The CPUs this process may run on: its affinity mask (sched_getaffinity on Linux, through host/posix), not every CPU
/// the PC has. The prepare's pools are sized from it: a process limited to 12 of 24 CPUs ran 24 threads on them
unsigned usable_cpus();   // vk_progcache.cpp
/// (hookshot) The physical cores among those CPUs, a core's SMT siblings counted once (usable_cpus where they cannot be read):
/// Threaded rendering's Auto counts by it (threaded_rendering.h)
unsigned usable_cores();   // vk_progcache.cpp
/// (hookshot) Half the PC's CPUs (one a core where a core runs two threads: the translation's and the stage libraries' workers, at
/// below normal priority), and never more than usable_cpus: on 12 of 24 CPUs, 6 workers made the translation 40% slower than 12
unsigned half_cpus();   // vk_progcache.cpp
/// (hookshot) The workers of the preparation's first part (prepare_run): half_cpus, or with the segment heap every usable CPU as far
/// as the free memory allows (gpu/vk/prepare_workers.h, where the measurements are)
unsigned prepare_cpus();   // vk_progcache.cpp
bool segment_heap();       // vk_progcache.cpp (the process heap is the segment heap: nx2/win_manifest.py)
/// (hookshot) The driver's shader cache folders' size, logged with when: at the start, after the prediction
void driver_cache_log(const char* when);   // vk_draw.cpp
void driver_env_note();   // vk_draw.cpp: (Linux) the environment the pipelines were built in, for later starts
/// (hookshot) At the start after a preparation, behind the game: a sample of its predicted pipelines asked of the driver without
/// compiling, "the driver's shader cache kept N of M" (none: this driver keeps nothing the prediction builds)
void predicted_check();   // vk_draw.cpp
void prepare_guess(size_t out[3]);   // (the three parts' counts from the files, before they run: PrepareBar)
/// (hookshot) The window was closed while the shaders were prepared: prepare_run and precompile_run take nothing more and return,
/// what is done kept (the program cache, the driver's) and not counted as a start that ended inside them
void prepare_stop();
bool prepare_stopped();
void prepare_compiled();   // (hookshot, vk_main.cpp) a driver compile ended: the preparation's watchdog sees the driver answer
bool prepare_compiling();   // (hookshot, vk_draw.cpp) a driver compile is under way: a slow one gets longer before a stop
/// (hookshot, vk_main.cpp) The preparation's watchdog saw the process keep half a CPU or more busy: a compile under way is at
/// work, not stuck on a lock. False in a game start, which has no watchdog
bool prepare_compiler_busy();
/// (hookshot, vk_draw.cpp) The driver's compiler takes minutes over one large program while it works (Mesa's Intel driver:
/// a 32-lane variant was not done after 15 minutes on an Iris Xe): the watchdog waits an hour for a compile at work, not 900 s
bool prepare_long_compiles();
/// (hookshot, vk_draw.cpp) The pipeline cache is being written out before the game (precompile_warm, a GB and more): every
/// pipeline is counted by then, and the start-up screen says what it waits on
bool prepare_saving();
int driver_faults();   // (hookshot, vk_draw.cpp) the driver faults the pipeline compiles caught so far (guarded_graphics, guarded_compute)
/// (hookshot, vk_draw.cpp) the pipelines the driver refused for want of memory so far (VK_ERROR_OUT_OF_DEVICE_MEMORY or
/// _HOST_MEMORY): texture_frame gives textures up when it grows
extern std::atomic<int64_t> st_driver_out_of_memory;
void prepare_left_workers_note();   // (hookshot, vk_draw.cpp) predict_run or precompile_run left workers inside the driver
bool prepare_left_workers();
void fill_replay_table(MkwVkRenderer& t);     // vk_replay.cpp

} // namespace mkwvk

// ---- a scoped timer per phase of the replay (logged per frame with the frame statistics) ----
namespace mkwvk {
enum ProfPhase { PROF_SUBMIT, PROF_PRESENT, PROF_DRAW, PROF_DESC, PROF_TEXGET, PROF_UPLOAD, PROF_PIPE, PROF_PROGRAM,
                 PROF_CMDS, PROF_DISPATCH, PROF_MEMSYNC, PROF_QSUBMIT, PROF_SLOTWAIT, PROF_COUNT };
extern SplitCount prof_ns[PROF_COUNT];   // (a cache line a thread, split_count.h)
/// Nanoseconds from a performance-counter reading. An integer number of nanoseconds per tick is a multiply, so a
/// reading past 2^53 does not lose its low bits the way the double divide does.
inline int64_t perf_ticks_to_ns(int64_t ticks, int64_t freq) {
    if (freq > 0 && 1000000000LL % freq == 0)
        return ticks * (1000000000LL / freq);
    if (freq <= 0) return 0;
    return (int64_t)((double)ticks * 1e9 / (double)freq);
}
// A cheap nanosecond clock for the per-phase replay timers. Ten QueryPerformanceCounter reads a draw were ~4% of
// the GPU thread (gpu/render/rx_internal.h). The hot path reads the invariant TSC; the counter calibrates the scale once.
inline int64_t prof_now() {
#if defined(HOOKSHOT_RDTSC)
    struct Scale { double ns_per; bool ok; };
    static const Scale scale = [] {
        LARGE_INTEGER f, a, b;
        QueryPerformanceFrequency(&f);
        const uint64_t c0 = HOOKSHOT_RDTSC();
        QueryPerformanceCounter(&a);
        volatile int sink = 0;
        for (int i = 0; i < 400000; i++) { HOOKSHOT_PAUSE(); sink = sink + 1; }   // (not +=: C++20 deprecates it on a volatile
        const uint64_t c1 = HOOKSHOT_RDTSC();
        QueryPerformanceCounter(&b);
        const int64_t dns = perf_ticks_to_ns(b.QuadPart - a.QuadPart, f.QuadPart);
        Scale s;
        s.ok = c1 > c0 && dns > 0 && sink > 0;
        s.ns_per = s.ok ? (double)dns / (double)(c1 - c0) : 0.0;
        return s;
    }();
    if (scale.ok) return (int64_t)((double)HOOKSHOT_RDTSC() * scale.ns_per);
#endif
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    static const int64_t freq = [] { LARGE_INTEGER f; QueryPerformanceFrequency(&f); return f.QuadPart; }();
    return perf_ticks_to_ns(t.QuadPart, freq);
}
// (hookshot) The per-draw phases (PROF_HOT) run a few thousand times a frame, and each timer is two counter reads: ~25k
// reads a frame were ~2% of the replay thread. One draw in eight is timed, picked at random per thread, and counted eight
// times: the outermost PROF_HOT on the thread picks, and those nested in it follow, so a phase never reads more than the
// one around it. What is slow and rare inside (a program or pipeline made, a texture created or uploaded, a wait) is timed
// by PROF / PROF_EXACT and counted once as it is, sampled draw or not: the PROF_HOT scopes around it weigh only the rest.
// Every scope timed (prof_full): RX_VK_PROF_ALL=1, RX_VK_SLOW_LOG, and while RX_VK_BENCH replays its frame.
inline std::atomic<int> prof_full{env_on("RX_VK_PROF_ALL") || getenv("RX_VK_SLOW_LOG") ? 1 : 0};
struct ProfThread {
    uint32_t rng;    // (xorshift32, seeded at the thread's first pick)
    int open, k;     // (the PROF_HOT scopes open, and the outermost one's weight: 0 not timed)
    int64_t exact;   // (the nanoseconds PROF / PROF_EXACT timed on this thread so far)
};
inline constinit thread_local ProfThread prof_t{};
struct ProfScope {
    int phase;   // (-1: PROF_EXACT, no phase of its own)
    int64_t t0, x0;
    explicit ProfScope(int p) : phase(p), t0(prof_now()), x0(prof_t.exact) {}
    ~ProfScope() {
        const int64_t dt = prof_now() - t0;
        if (phase >= 0) prof_ns[phase] += dt;
        prof_t.exact = x0 + dt;   // (what was exact inside is part of dt: not counted twice)
    }
};
/// A thread's first state: splitmix64 of a counter, so the threads' sequences are unrelated; never 0, xorshift's fixed point
inline uint32_t prof_seed() {
    static std::atomic<uint64_t> threads{0};
    uint64_t z = (threads.fetch_add(1, std::memory_order_relaxed) + 1) * 0x9E3779B97F4A7C15ull;
    z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ z >> 27) * 0x94D049BB133111EBull;
    return (uint32_t)((z ^ z >> 31) >> 32) | 1u;
}
inline int prof_pick(ProfThread& t) {   // (the weight: 8 one time in eight, else 0; 1 when every scope is timed)
    if (prof_full.load(std::memory_order_relaxed)) return 1;
    if (!t.rng) t.rng = prof_seed();
    t.rng ^= t.rng << 13, t.rng ^= t.rng >> 17, t.rng ^= t.rng << 5;
    return t.rng >> 29 ? 0 : 8;   // (the top bits: xorshift's low ones are its weakest)
}
struct ProfScopeHot {
    int phase, k;
    int64_t t0, x0;
    explicit ProfScopeHot(int p) : phase(p) {
        ProfThread& t = prof_t;
        if (!t.open++) t.k = prof_pick(t);
        k = t.k, x0 = t.exact, t0 = k ? prof_now() : 0;
    }
    ~ProfScopeHot() {
        ProfThread& t = prof_t;
        const int64_t x = t.exact - x0;   // (timed exactly inside: once, as it is)
        if (k) prof_ns[phase] += (prof_now() - t0 - x) * k + x;
        else if (x) prof_ns[phase] += x;
        t.open--;
    }
};
} // namespace mkwvk
#define PROF(phase) ::mkwvk::ProfScope prof_scope_##phase(::mkwvk::phase)
#define PROF_HOT(phase) ::mkwvk::ProfScopeHot prof_scope_##phase(::mkwvk::phase)   // (the per-draw phases: sampled, above)
#define PROF_EXACT() ::mkwvk::ProfScope prof_scope_exact(-1)   // (a slow, rare path inside them: timed exactly, above)
