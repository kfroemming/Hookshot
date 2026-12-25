"""The late pages' fix's build (gpu/vk/vk_memory.cpp, "the late pages' fix", late_fix_build): a capture's late page gets a
fix (a LateFix of shaders/late_fix.comp) instead of a wait for the submission still writing it back, or the capture waits
as before (false, counted in st_lf_fell). The section's declarations and helpers, late_fix_build, wb_pages_note (the page
tables) and late_fix_shadows_freed are taken from the source as they are and run over pools, page tables and a capture of
the test's own, with stand-ins for the buffers and the GPU's progress:

  - a diff write-back done by the GPU's progress D needs no fix (the page is copied again from guest memory); one after D
    gives a fix from the pool's shadow through its stamps, after == (uint32)D;
  - D is the newer of the capture's late_done and the GPU's progress now;
  - a page written in place (wb_pages_note's part 0) after D waits; one written in place before D does not;
  - a stamp block filled at recording V (since V + 1) is not read when D is V - 1, and is when D is V;
  - a page whose earlier capture's fix is not recorded yet waits, and is fixed once that one is recorded;
  - a page with a whole copy and a diff both pending waits;
  - a stamp block met by another pool's page is tied to that pool: stamp_pools moves with it (stamps_in);
  - a stamp block whose shadow was freed (late_fix_shadows_freed) is filled again before it is read;
  - a whole copy's page gets a snapshot, then fixes from its pending copies' ranges;
  - late_snap_whole drops the done ranges (at or below mem_completed) once 32 are kept: no unbounded growth;
  - with the 256 snapshot slots taken, snap_page_make gives back the slots of pages not late for kSnapIdle recordings,
    keeping any a recording not done yet writes or reads (used) and any with a late page whose fix is pending.
  - a CPU read of a late page (late_fix_cpu_read), with the test's stand-in for shaders/late_fix.comp run over the fix table:
    a fix recorded by an earlier recording, done or not done yet: the fixed capture is read, no copy again; a fix recorded by
    an earlier PART of this recording (parts go to the GPU while the later ones are recorded, so its fix may be running): that
    part is waited for and the capture read as the fix left it, nothing written to it (a copy of the page then, with the fix
    still to run over it, put the write-back's older word over a word the game's thread wrote after it landed); a part that
    cannot be waited for (vk_part_wait -1), one whose wait ran past the hang guard (0: not waited for again), or the recording's
    current part (not submitted: the GPU has not read its table), has its fix dropped (its table's counts 0) before the page is
    copied again, and the summary line's two counters (st_lf_part_waits, st_lf_part_fell) tell which way a read went.

late_fix_emit is read as text: a full_barrier(up) comes right before the fix's dispatch is bound (no command of the
upload command buffer between them), as it can run several times in one recording, with shadow_sync_copy writing the
shadows it reads in between.

python -I -B tests/test_late_fix_build.py [--cxx g++]
"""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

RUN_ALL_ARGS = ["--cxx", "{cxx}"]

ROOT = Path(__file__).resolve().parents[1]


def block(text, marker):
    """the text from marker to the brace that closes its first '{'"""
    start = text.index(marker)
    end = text.index('{', start) + 1
    depth = 1
    while depth:
        depth += (text[end] == '{') - (text[end] == '}')
        end += 1
    return text[start:end]


def section(text, first, before):
    """the text from first up to (not including) before"""
    start = text.index(first)
    return text[start:text.index(before, start)]


FIXTURE = r'''
#include "gpu/vk/compat/hookshot_env.h"
#include "gpu/vk/page_marks.h"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <functional>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#define CHECK(ok) do { if (!(ok)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #ok); std::exit(1); } } while (0)
constexpr uint64_t kPageShift = 12, kChunkPages = 512, kPages = 1u << 14;   // (64 MB of guest pages: vk_memory.cpp has 512 GB)
using VkBuffer = uintptr_t;
using VkCommandBuffer = uintptr_t;
using VkPipelineLayout = uintptr_t;
using VkPipeline = uintptr_t;
using VkDevice = uintptr_t;
using VkDeviceAddress = uint64_t;
using VkBufferUsageFlags = uint32_t;
struct VmaAllocationT {};
using VmaAllocation = VmaAllocationT*;
constexpr uintptr_t VK_NULL_HANDLE = 0;
constexpr uint32_t VK_BUFFER_USAGE_TRANSFER_DST_BIT = 1, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 2,
                   VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT = 4;
constexpr int VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO = 0;
struct VkBufferDeviceAddressInfo {
    int sType;
    VkBuffer buffer = 0;
};
struct VkBufferCopy { uint64_t srcOffset, dstOffset, size; };
struct Dev { VkDevice device = 7; } dev;
// (buffers: handles from 0x100 up, each one's device address the handle << 32)
VmaAllocationT one_alloc;
uint64_t made = 0;
bool create_device_buffer(uint64_t, VkBufferUsageFlags, VkBuffer& buffer, VmaAllocation& allocation, bool = false) {
    buffer = (VkBuffer)(0x100 + made++);
    allocation = &one_alloc;
    return true;
}
uint64_t vkGetBufferDeviceAddress(VkDevice, const VkBufferDeviceAddressInfo* info) { return (uint64_t)info->buffer << 32; }
std::vector<std::pair<VkBuffer, VkBufferCopy>> cmd_copies;   // (dst, region)
void vkCmdCopyBuffer(VkCommandBuffer, VkBuffer, VkBuffer dst, uint32_t n, const VkBufferCopy* r) {
    for (uint32_t i = 0; i < n; i++) cmd_copies.push_back({dst, r[i]});
}
void logf(const char*, ...) {}
// (vk_memory.cpp's Pool, the fields these functions read)
struct Pool {
    uint64_t lo = 0, hi = 0;
    VkBuffer mirror = VK_NULL_HANDLE;
    VkBuffer shadow = VK_NULL_HANDLE;
    VmaAllocation shadow_alloc = nullptr;
    VkDeviceAddress shadow_address = 0;
    std::vector<uint64_t> shadow_known;
};
std::map<uint64_t, Pool> imported;
uint64_t mem_rec_value = 0, mem_completed = 0;
struct DeadShadow {
    VkBuffer buffer;
    VmaAllocation alloc;
    uint64_t value;
};
std::deque<DeadShadow> dead_shadows;
std::mutex wb_pages_mu;
@WBPAGES@;
WbPages wb_pages, wb_parts, wb_direct;
void (*wb_writers_hook)(uint64_t, uint64_t, uint64_t, uint64_t) = nullptr;   // (RX_VK_LOG_RB_WRITERS: off)
mkwvk::PageMarks<kPages, kChunkPages> wb_ever;   // (invalidate_quick's marks: wb_pages_note sets them)
@WBNOTE@
@SECTION@
@CAPTURE@;
uint64_t completed_now = 0;
uint64_t vk_timeline_completed() { return completed_now; }
struct Host { uint8_t* guest_base() { return nullptr; } } the_host;
Host* host = &the_host;
std::vector<uint64_t> copied_pages;   // (the pages late_fix_build copied again from guest memory)
int flushes = 0, invalidates = 0;
std::map<uint64_t, uint8_t*> guest_data;   // (a test's guest memory: page -> its 4096 bytes; a page not here is only noted)
bool guarded_copy(void* dst, const void* src, size_t n) {
    CHECK(n == 4096);
    const uint64_t page = (uint64_t)(uintptr_t)src >> kPageShift;
    copied_pages.push_back(page);
    if (const auto it = guest_data.find(page); it != guest_data.end()) std::memcpy(dst, it->second, n);
    return true;
}
void flush_mapped(VmaAllocation, uint64_t) { flushes++; }
void invalidate_mapped(VmaAllocation, uint64_t) { invalidates++; }
std::vector<uint64_t> timeline_waits;   // (what the replay waited for) and what happens while it does: the GPU's write-back lands
std::function<void()> while_waiting;
void vk_timeline_wait(uint64_t value) {
    timeline_waits.push_back(value);
    if (value > completed_now) completed_now = value;
    if (while_waiting) while_waiting();
}
std::atomic<uint64_t> mem_rec_part{0};   // (the part of the submission being recorded: vk_replay.cpp's Recording::part)
std::vector<uint64_t> part_waits;        // (the parts the replay waited for)
int part_wait_result = 1;                // (vk_part_wait's: 1 done, 0 ran out, -1 cannot be waited for)
std::function<void()> while_part_waiting;   // (the part's fix runs on the GPU)
int vk_part_wait(uint64_t part, uint64_t) {
    part_waits.push_back(part);
    if (part_wait_result == 1 && while_part_waiting) while_part_waiting();
    return part_wait_result;
}
bool late_fix_pipe_ready() { return late_fix_pipe.tried = true; }   // (its pipeline made)
// (the write-back's forget: vk_memory.cpp's lists of the pages the CPU wrote, and the shadows' bytes)
std::mutex shadow_written_mu;
std::vector<uint32_t> shadow_written_pages, shadow_written_collected_list, shadow_written_by_replay;
bool shadow_written_all = false;
int64_t st_wbd_known_game = 0, st_wbd_known_collected = 0, st_wbd_known_replay = 0;
uint64_t shadow_bytes = 1;
@BUILD@
@SHADOWS_FREED@
@CPUREAD@
@FORGET@

// ---- the test's pools and captures ----
constexpr uint64_t kLo = 0x1000000;                      // (16 MB: pool A, 1 MB, shadowed and mirrored)
constexpr VkBuffer kShadowA = 0x51, kShadowB = 0x52, kCapBuf = 0x99;
uint8_t cap_mem[4 * 4096];
Pool& add_pool(uint64_t lo, uint64_t size, VkBuffer shadow) {
    Pool p;
    p.lo = lo, p.hi = lo + size, p.mirror = 0x41, p.shadow = shadow, p.shadow_address = shadow ? (uint64_t)shadow << 32 : 0;
    p.shadow_known.assign((size / 4096 + 63) / 64, 0);
    return imported[lo] = p;
}
void reset() {
    imported.clear();
    add_pool(kLo, 1 << 20, kShadowA);
    wb_pages = WbPages{}, wb_parts = WbPages{}, wb_direct = WbPages{}, wb_diff_pages = WbPages{}, wb_whole_pages = WbPages{};
    stamp_blocks.clear(), stamp_pools.clear(), stamp_unfilled.clear(), stamp_bytes = 0;
    late_fixes.clear(), late_pages.clear(), late_built.clear(), late_built_mark = 0;
    snap_pages.clear(), snap_free.clear(), snap_used = 0, late_shadow_pools.clear();
    dead_shadows.clear(), cmd_copies.clear();
    guest_data.clear(), timeline_waits.clear(), while_waiting = nullptr, flushes = invalidates = 0, completed_now = 0, mem_rec_part = 0;
    part_waits.clear(), while_part_waiting = nullptr, part_wait_result = 1, st_lf_part_waits = st_lf_part_fell = 0;
    for (int64_t& f : st_lf_fell) f = 0;
    st_lf_cpu_reads = 0, st_lfx = LateStats{}, shadow_forgotten_last.clear(), shadow_synced.clear();
    shadow_written_pages.clear(), shadow_written_collected_list.clear(), shadow_written_by_replay.clear(), shadow_written_all = false;
    mem_rec_value = mem_completed = 0;
}
Capture cap(std::vector<uint32_t> pages, uint64_t late_done = 0) {   // (every page copied and late)
    Capture c;
    c.pages = c.copied = pages;
    for (uint32_t i = 0; i < pages.size(); i++) c.slots.push_back(i), c.late.push_back(i);
    c.buffer = kCapBuf, c.alloc = &one_alloc, c.map = cap_mem, c.nbytes = pages.size() * 4096;
    c.late_value = 1000, c.late_done = late_done;
    return c;
}
void note(WbKind kind, uint64_t pg, uint64_t value) {   // (a write-back of the page from its mirror, as memory_end_submission notes it)
    wb_kind_note(kind, pg << kPageShift, (pg + 1) << kPageShift, value);
    wb_pages_note(pg << kPageShift, (pg + 1) << kPageShift, value, 1);
}
void in_place(uint64_t pg, uint64_t value) { wb_pages_note(pg << kPageShift, (pg + 1) << kPageShift, value, 0); }   // (note_direct_write)
void filled(uint64_t pg, uint64_t V) {   // (late_fix_emit at recording V: the page's stamp block filled, read from V + 1)
    const auto it = stamp_blocks.find((pg << kPageShift) >> kStampShift);
    CHECK(it != stamp_blocks.end());
    it->second.since = V + 1;
    stamp_unfilled.clear();
}
bool build(Capture& c, uint64_t completed) {
    completed_now = completed;
    copied_pages.clear(), flushes = 0;
    const size_t before = late_fixes.size();
    const bool ok = late_fix_build(c);
    if (ok) {
        CHECK(copied_pages.size() == c.late.size() && flushes == 1);   // (every late page copied again, no wait)
    } else {
        CHECK(copied_pages.empty() && flushes == 0 && late_fixes.size() == before);   // (it waits: nothing of it kept)
    }
    return ok;
}
int fell(int why) { return (int)st_lf_fell[why]; }
const uint64_t pg = (kLo >> kPageShift) + 3;             // (a page of pool A; its stamp block is A's first)
const uint64_t cap_addr = (uint64_t)kCapBuf << 32;

// ---- a CPU read of a late page whose fix is recorded (cases (j) to (m)) ----
// One page of pool A (word kX: written back by a diff write-back, value 11, pending at D = 9; word kY: written by the CPU only),
// its guest memory, its shadow and its stamps as plain arrays the GPU's side below reads through the fix's device addresses.
constexpr uint32_t kOld = 0x0d0d0d0d, kA = 0xaaaa0001, kB = 0xb0b0b0b0, kCpu = 0xc9c9c9c9, kShadowOld = 0x5a5a5a5a;
constexpr size_t kX = 7, kY = 9;
uint32_t guest_words[1024], shadow_words[1024], stamp_words[1024];
uint32_t* device_words(uint64_t address) {
    const uint64_t high = address >> 32, low = address & 0xffffffffull;
    if (high == (uint64_t)kCapBuf) return (uint32_t*)(cap_mem + low);
    CHECK(low >= 3 * 4096 && low < 4 * 4096);               // (the page is the fourth of its pool and of its stamp block)
    if (high == (uint64_t)kShadowA) return shadow_words + (low - 3 * 4096) / 4;
    CHECK(!stamp_blocks.empty() && high == (uint64_t)stamp_blocks.begin()->second.buf);
    return stamp_words + (low - 3 * 4096) / 4;
}
// (shaders/late_fix.comp: a word of a fix is written where its stamp is newer than `after`, every word with no stamps)
void gpu_fix(const LateFix* table, size_t n) {
    for (size_t k = 0; k < n; k++) {
        const LateFix f = table[k];
        if (!f.count) continue;
        uint32_t* d = device_words(f.dst);
        const uint32_t* s = device_words(f.src);
        const uint32_t* st = f.stamps ? device_words(f.stamps) : nullptr;
        for (uint32_t i = 0; i < f.count; i++)
            if (!st || (int32_t)(st[i] - f.after) > 0) d[i] = s[i];
    }
}
// (the take at T1 copied the page from guest memory, the write-back not in it; late_fix_emit then recorded the fix in
// recording 20's part fix_part, its table `table` handed to the GPU)
void set_up_recorded_fix(std::vector<LateFix>& table, uint64_t fix_part) {
    reset();
    for (int i = 0; i < 1024; i++) guest_words[i] = 0, shadow_words[i] = kShadowOld, stamp_words[i] = 4;
    guest_words[kX] = kOld, guest_words[kY] = kCpu;
    shadow_words[kX] = kA, stamp_words[kX] = 11;
    guest_data[pg] = (uint8_t*)guest_words;
    std::memset(cap_mem, 0, sizeof cap_mem);
    note(WB_DIFF, pg, 11);
    Capture c = cap({(uint32_t)pg});
    CHECK(!build(c, 9) && fell(3) == 1);
    filled(pg, 5);
    CHECK(build(c, 9) && late_fixes.size() == 1);
    const uint32_t* slot = (const uint32_t*)cap_mem;
    CHECK(slot[kX] == kOld && slot[kY] == kCpu);            // (the write-back is not in the take's copy)
    table = late_fixes;
    late_fixes.clear();
    LatePage& lp = late_pages[(uint32_t)pg];
    lp.fix_value = 20, lp.fix_part = fix_part, lp.fix_map = table.data() + lp.first, lp.fix_alloc = &one_alloc;
    lp.fix_end = (lp.first + lp.n) * sizeof(LateFix);
    mem_rec_value = 20, mem_completed = 10;
}

int main() {
    // (a) a diff write-back done by D: no fix; one after D: a fix from the shadow through the stamps, after == D
    reset();
    note(WB_DIFF, pg, 10);
    {
        Capture c = cap({(uint32_t)pg});
        CHECK(!build(c, 9) && fell(3) == 1);              // (no stamps yet: a block made, the capture waits)
        CHECK(stamp_blocks.size() == 1 && stamp_unfilled.size() == 1 && stamps_in(imported[kLo]));
        CHECK(!build(c, 9) && fell(4) == 1);              // (made, not filled yet)
        filled(pg, 5);
        CHECK(build(c, 9) && late_fixes.size() == 1);
        const LateFix& f = late_fixes[0];
        const StampBlock& b = stamp_blocks.begin()->second;
        CHECK(f.dst == cap_addr && f.src == ((uint64_t)kShadowA << 32) + 3 * 4096 && f.stamps == b.address + 3 * 4096);
        CHECK(f.count == 1024 && f.after == 9);
        CHECK(late_pages.count((uint32_t)pg) && late_pages[(uint32_t)pg].fix_value == 0 && late_built.size() == 1);
        CHECK(st_lfx.fix_diff_pages == 1 && st_lfx.fix_whole_pages == 0);
        CHECK(late_pages[(uint32_t)pg].stamp_buf == b.buf && late_pages[(uint32_t)pg].shadow == kShadowA);
        late_fixes.clear(), late_pages.clear();
        CHECK(build(c, 10) && late_fixes.empty() && late_pages.empty());   // (done by D: the copy again is all it needs)
        CHECK(copied_pages.size() == 1 && copied_pages[0] == pg);
        // (b) D is the newer of the capture's late_done and the GPU's progress now
        note(WB_DIFF, pg, 11);
        Capture c12 = cap({(uint32_t)pg}, 12);
        CHECK(build(c12, 9) && late_fixes.empty());       // (done by the capture's own view)
        Capture c9 = cap({(uint32_t)pg}, 9);
        CHECK(build(c9, 12) && late_fixes.empty());       // (done by now)
        Capture c10 = cap({(uint32_t)pg}, 10);
        CHECK(build(c10, 9) && late_fixes.size() == 1 && late_fixes[0].after == 10);
        late_fixes.clear(), late_pages.clear();
        CHECK(build(c9, 10) && late_fixes.size() == 1 && late_fixes[0].after == 10);
        late_fixes.clear(), late_pages.clear();
        note(WB_DIFF, pg, 0x100000010ull);                // (after: D's low 32 bits, as the stamps are)
        CHECK(build(c9, 0x10000000aull) && late_fixes.size() == 1 && late_fixes[0].after == 0xa);
    }
    // (c) a page written in place by a submission not done by D: which words, unknown, so it waits
    reset();
    note(WB_DIFF, pg, 11);
    {
        Capture c = cap({(uint32_t)pg});
        build(c, 9);
        filled(pg, 5);
        in_place(pg, 11);
        CHECK(wb_direct.get(pg) == 11);
        CHECK(!build(c, 9) && fell(6) == 1);
        in_place(pg, 8), note(WB_DIFF, pg, 11);           // (written in place before D, then diffed after it)
        CHECK(wb_direct.get(pg) == 8 && wb_parts.get(pg) == 1);
        CHECK(build(c, 9) && late_fixes.size() == 1 && late_fixes[0].after == 9);
    }
    // (d) a stamp block filled at recording V (since V + 1): its stamps miss V's write-backs, read only once D >= V
    reset();
    note(WB_DIFF, pg, 25);
    {
        Capture c = cap({(uint32_t)pg});
        build(c, 0);
        filled(pg, 20);
        CHECK(stamp_blocks.begin()->second.since == 21);
        CHECK(!build(c, 19) && fell(4) == 1);
        CHECK(build(c, 20) && late_fixes.size() == 1 && late_fixes[0].after == 20);
        // (e) the page again in the SAME capture buffer slot before that fix is recorded (fix_value 0): no workgroup order on one dst, so it waits
        Capture again = cap({(uint32_t)pg});
        CHECK(!build(again, 20) && fell(2) == 1 && late_fixes.size() == 1);
        CHECK(late_pages.size() == 1 && late_pages[(uint32_t)pg].fix_value == 0);
        // (e2) a second capture in a DIFFERENT capture buffer touching the same late page before late_fix_emit (e.g. exposure page across a submit + signal burst):
        // disjoint dst slots, so both build without a GPU wait and both slots stay tracked
        static uint8_t cap_mem2[4096];
        Capture burst = cap({(uint32_t)pg});
        burst.buffer = kCapBuf + 1, burst.map = cap_mem2;
        CHECK(build(burst, 20) && fell(2) == 1 && late_fixes.size() == 2);
        CHECK(late_fixes[1].dst == ((uint64_t)(kCapBuf + 1) << 32) && late_pages.size() == 1);
        late_pages.clear(), late_fixes.resize(1);
        Capture first = cap({(uint32_t)pg});
        CHECK(build(first, 20) && late_pages.size() == 1);
        late_pages[(uint32_t)pg].fix_value = 30;          // (recorded by late_fix_emit)
        CHECK(build(again, 20) && late_fixes.size() == 3 && late_pages[(uint32_t)pg].fix_value == 0);
    }
    // (f) a whole copy and a diff both pending: no order between their fixes, so it waits; nothing made for it
    reset();
    note(WB_DIFF, pg, 11), note(WB_WHOLE, pg, 11);
    {
        Capture c = cap({(uint32_t)pg});
        CHECK(!build(c, 9) && fell(5) == 1 && stamp_blocks.empty() && snap_pages.empty());
    }
    // (g) a stamp block met by another pool's page: tied to that pool, stamp_pools moved with it
    reset();
    imported.clear();
    add_pool(kLo, 0x8000, kShadowA);
    add_pool(kLo + 0x8000, 0x8000, kShadowB);             // (pool B: the other half of the same 64 KB block)
    {
        const uint64_t pa = kLo >> kPageShift, pb = (kLo + 0x8000) >> kPageShift;
        note(WB_DIFF, pa, 11), note(WB_DIFF, pb, 11);
        Capture ca = cap({(uint32_t)pa}), cb = cap({(uint32_t)pb});
        build(ca, 9);
        filled(pa, 5);
        CHECK(stamp_pools.size() == 1 && stamps_in(imported[kLo]) && !stamps_in(imported[kLo + 0x8000]));
        CHECK(build(ca, 9));
        CHECK(!build(cb, 9) && fell(3) == 2);              // (the second: the block tied to pool B, filled again)
        const StampBlock& b = stamp_blocks.begin()->second;
        CHECK(stamp_blocks.size() == 1 && b.pool == kLo + 0x8000 && b.shadow == kShadowB && b.since == 0);
        CHECK(stamp_unfilled.size() == 1 && stamp_unfilled[0] == stamp_blocks.begin()->first);
        CHECK(!stamps_in(imported[kLo]) && !stamp_pools.count(kLo) && stamps_in(imported[kLo + 0x8000]));
        CHECK(stamp_pools[kLo + 0x8000] == 1);
        filled(pb, 5);
        late_fixes.clear(), late_pages.clear();
        CHECK(build(cb, 9) && late_fixes.size() == 1);
        CHECK(late_fixes[0].src == (uint64_t)kShadowB << 32 && late_fixes[0].stamps == b.address + 0x8000);
    }
    // (h) a stamp block whose shadow was freed: a new shadow may have its handle, so the block is filled again first
    reset();
    note(WB_DIFF, pg, 11);
    {
        Capture c = cap({(uint32_t)pg});
        build(c, 9);
        filled(pg, 5);
        CHECK(build(c, 9));
        late_fixes.clear(), late_pages.clear();
        dead_shadows.push_back({kShadowA, &one_alloc, 3});   // (pool A's shadow given back; its new one has the same handle)
        late_fix_shadows_freed();
        CHECK(stamp_blocks.begin()->second.shadow == VK_NULL_HANDLE && stamp_blocks.begin()->second.since == 0);
        CHECK(!build(c, 9) && fell(3) == 2);   // (the second: filled again for the shadow it has now)
        CHECK(stamp_blocks.begin()->second.shadow == kShadowA && stamp_unfilled.size() == 1 && stamp_pools[kLo] == 1);
    }
    // (i) a whole copy's page: a snapshot made the first time, then fixes from the ranges its pending copies wrote
    reset();
    note(WB_WHOLE, pg, 11);
    {
        Capture c = cap({(uint32_t)pg});
        CHECK(!build(c, 9) && fell(3) == 1 && snap_pages.size() == 1 && late_shadow_pools.count(kLo));
        mem_rec_value = 11;
        late_snap_whole(1, imported[kLo], 3 * 4096 + 64, 128);   // (copy 11: 128 bytes of the page)
        CHECK(cmd_copies.size() == 1 && cmd_copies[0].first == snap_buf && cmd_copies[0].second.dstOffset == 64);
        CHECK(build(c, 9) && late_fixes.size() == 1);
        const LateFix& f = late_fixes[0];
        CHECK(f.dst == cap_addr + 64 && f.src == snap_address + 64 && f.stamps == 0 && f.count == 32);
        late_fixes.clear(), late_pages.clear();
        CHECK(build(c, 11) && late_fixes.empty());        // (that copy done by D)
    }
    // (snapshot ranges) late_snap_whole keeps the pending copies' ranges and drops the done ones once 32 are kept
    reset();
    {
        Capture c = cap({(uint32_t)pg});
        note(WB_WHOLE, pg, 1);
        build(c, 0);
        CHECK(snap_pages.size() == 1);
        SnapPage& s = snap_pages.begin()->second;
        for (mem_rec_value = 1; mem_rec_value <= 40; mem_rec_value++) late_snap_whole(1, imported[kLo], 3 * 4096, 4096);
        CHECK(s.ranges.size() == 40);                     // (none done: every one may still be wanted)
        mem_completed = 40;
        late_snap_whole(1, imported[kLo], 3 * 4096, 4096);   // (recording 41)
        CHECK(s.ranges.size() == 1 && s.ranges[0][2] == 41);   // (40 is done too: at or below mem_completed)
        for (int i = 0; i < 1000; i++, mem_rec_value++) {
            mem_completed = mem_rec_value - 2;
            late_snap_whole(1, imported[kLo], 3 * 4096, 4096);
            CHECK(s.ranges.size() <= 33);
        }
        mem_completed = mem_rec_value;
        for (int i = 0; i < 5; i++) late_snap_whole(1, imported[kLo], 3 * 4096 + 4 * i, 4);
        CHECK(s.ranges.size() <= 33 && s.ranges.back()[0] == 16 && s.ranges.back()[1] == 20);
    }
    // (snapshot slots) all taken: the slots of pages idle for kSnapIdle recordings, nothing on the GPU still writing or reading
    // them and no fix of theirs pending, given back; a new page takes one, with no range of the old page's
    reset();
    {
        mem_rec_value = 10;
        for (uint32_t i = 0; i < kSnapSlots; i++) CHECK(snap_page_make(0x10000 + i));
        CHECK(snap_used == kSnapSlots && snap_free.empty());
        snap_pages[0x10000].used = 2000;                  // (a recording not done yet writes or reads its slot)
        snap_pages[0x10001].late = 1500;                  // (late not long ago)
        late_pages[0x10002] = LatePage{};                 // (a fix not recorded yet)
        late_pages[0x10003].fix_value = 1900;             // (a fix recorded, not done)
        mem_rec_value = 1033, mem_completed = 1000;
        CHECK(!snap_page_make(0x20000) && snap_pages.size() == kSnapSlots);   // (none idle for kSnapIdle yet: it waits)
        mem_rec_value = 2100, mem_completed = 1800;
        CHECK(snap_page_make(0x20000));
        CHECK(snap_pages.size() == 5 && snap_free.size() == kSnapSlots - 5 && snap_used == kSnapSlots);
        for (uint32_t k = 0x10000; k <= 0x10003; k++) CHECK(snap_pages.count(k));
        const uint32_t kept = snap_pages[0x10000].slot, taken = snap_pages[0x20000].slot;
        CHECK(taken < kSnapSlots && snap_pages[0x20000].since == 2101 && snap_pages[0x20000].ranges.empty());
        for (uint32_t s : snap_free) CHECK(s != taken && s != kept);
        mem_rec_value = 2600, mem_completed = 2100;
        for (uint32_t i = 0; i < kSnapSlots - 5; i++) CHECK(snap_page_make(0x30000 + i));
        CHECK(snap_free.empty() && snap_page_make(0x40000));   // (0x10000, 0x10001 and 0x10003 given back now)
        CHECK(snap_free.size() == 2 && snap_pages.count(0x10002) && !snap_pages.count(0x10000));   // (0x10002's fix still pending)
        CHECK(!snap_pages.count(0x10001) && !snap_pages.count(0x10003) && snap_pages.count(0x20000));
    }
    // (j) a CPU read of a late page whose fix an EARLIER part of this recording recorded (a long submission goes to the GPU in
    // parts of ~120 draws while the later ones are recorded: that part's fix may be running, or run after the read): that part is
    // waited for, so its fix has run, and the capture is read as the fix left it. Nothing is written to it: the game's thread had
    // written a newer word to the address after the write-back landed, and a copy of the page then, with the fix still to run
    // over it, put the write-back's older word in the capture the GPU takes its mirror from
    {
        std::vector<LateFix> table;
        set_up_recorded_fix(table, 1);
        mem_rec_part = 2;
        guest_words[kX] = kB;                               // (the write-back landed and the game's thread wrote over it)
        while_part_waiting = [&] { gpu_fix(table.data(), table.size()); };   // (the part's fix runs)
        copied_pages.clear();
        late_fix_cpu_read((uint32_t)pg, kCapBuf, cap_mem);
        const uint32_t* slot = (const uint32_t*)cap_mem;
        CHECK(slot[kX] == kA && slot[kY] == kCpu);          // (the capture as the GPU read it: not copied again, the CPU reads it)
        CHECK(part_waits.size() == 1 && part_waits[0] == 1 && copied_pages.empty() && timeline_waits.empty());
        CHECK(invalidates == 1 && late_pages.empty() && st_lf_cpu_reads == 1);
        CHECK(st_lf_part_waits == 1 && st_lfx.rd_fixed == 0 && st_lfx.rd_this_part == 0);
        gpu_fix(table.data(), table.size());                // (a fix run again changes nothing)
        CHECK(slot[kX] == kA && slot[kY] == kCpu);
    }
    // (l) the same read in the part that recorded the fix (not submitted: the GPU has not read its table): the fix is dropped, its
    // table's counts 0, before the page is copied again after the write-back landed
    {
        std::vector<LateFix> table;
        set_up_recorded_fix(table, 2);
        mem_rec_part = 2;
        while_waiting = [] { guest_words[kX] = kA; guest_words[kX] = kB; };   // (the write-back lands, the CPU writes over it)
        late_fix_cpu_read((uint32_t)pg, kCapBuf, cap_mem);
        const uint32_t* slot = (const uint32_t*)cap_mem;
        CHECK(part_waits.empty() && timeline_waits.size() == 1 && timeline_waits[0] == 1000 && st_lf_cpu_reads == 1);
        CHECK(slot[kX] == kB && slot[kY] == kCpu && table[0].count == 0 && late_pages.empty());
        CHECK(st_lfx.rd_this_part == 1 && st_lfx.rd_fixed == 0 && st_lfx.rd_not_recorded == 0);
        gpu_fix(table.data(), table.size());
        CHECK(slot[kX] == kB && slot[kY] == kCpu);
    }
    // (m) a fix recorded by an earlier recording and done by the GPU: the CPU reads the fixed capture, no wait, no copy
    {
        std::vector<LateFix> table;
        set_up_recorded_fix(table, 1);
        late_pages[(uint32_t)pg].fix_value = 15, mem_completed = 15;
        gpu_fix(table.data(), table.size());
        guest_words[kX] = kB;
        copied_pages.clear();
        late_fix_cpu_read((uint32_t)pg, kCapBuf, cap_mem);
        const uint32_t* slot = (const uint32_t*)cap_mem;
        CHECK(timeline_waits.empty() && part_waits.empty() && copied_pages.empty() && invalidates == 1 && late_pages.empty());
        CHECK(slot[kX] == kA && slot[kY] == kCpu);          // (the capture as the GPU read it)
        CHECK(st_lfx.rd_fixed == 1 && st_lfx.rd_earlier_rec == 0);
    }
    // (n) a fix recorded by an earlier recording, not done yet: the CPU waits for that recording, then reads the fixed capture
    {
        std::vector<LateFix> table;
        set_up_recorded_fix(table, 1);
        late_pages[(uint32_t)pg].fix_value = 15;
        while_waiting = [&] { gpu_fix(table.data(), table.size()); };
        copied_pages.clear();
        late_fix_cpu_read((uint32_t)pg, kCapBuf, cap_mem);
        const uint32_t* slot = (const uint32_t*)cap_mem;
        CHECK(timeline_waits.size() == 1 && timeline_waits[0] == 15 && part_waits.empty() && copied_pages.empty() && invalidates == 1);
        CHECK(slot[kX] == kA && slot[kY] == kCpu);
        CHECK(st_lfx.rd_earlier_rec == 1 && st_lfx.rd_fixed == 0 && st_lfx.rd_this_part == 0 && st_lfx.rd_not_recorded == 0);
    }
    // (k) the read of (j) when that part cannot be waited for (vk_part_wait -1: no timeline of its own, RX_VK_PER_QUEUE_FENCES=0): its
    // fix is dropped before the page is copied again, as for a part not submitted yet; counted as copied again, and asked again
    // for the next page, since that costs nothing
    {
        std::vector<LateFix> table;
        set_up_recorded_fix(table, 1);
        mem_rec_part = 2;
        part_wait_result = -1;
        while_waiting = [] { guest_words[kX] = kA; guest_words[kX] = kB; };   // (the write-back lands, the CPU writes over it)
        late_fix_cpu_read((uint32_t)pg, kCapBuf, cap_mem);
        const uint32_t* slot = (const uint32_t*)cap_mem;
        CHECK(part_waits.size() == 1 && timeline_waits.size() == 1 && timeline_waits[0] == 1000 && st_lf_cpu_reads == 1);
        CHECK(slot[kX] == kB && slot[kY] == kCpu && table[0].count == 0 && late_pages.empty());
        CHECK(st_lf_part_waits == 0 && st_lf_part_fell == 1);
        gpu_fix(table.data(), table.size());
        CHECK(slot[kX] == kB && slot[kY] == kCpu);          // (the GPU's fix finds its counts 0)
    }
    // (o) the hang guard: the wait for the part ran out (vk_part_wait 0): its fix is dropped before the copy as in (k), and that part
    // is not waited for a second time, for a second page of it (the part is remembered for the rest of the process)
    {
        std::vector<LateFix> table;
        set_up_recorded_fix(table, 1);
        mem_rec_part = 2;
        part_wait_result = 0;
        LatePage second = late_pages[(uint32_t)pg];         // (a second late page of the same part: its fix is the same table's)
        second.slot = cap_mem + 4096;
        late_pages[(uint32_t)pg + 1] = second;
        guest_data[pg + 1] = (uint8_t*)guest_words;
        while_waiting = [] { guest_words[kX] = kA; guest_words[kX] = kB; };
        late_fix_cpu_read((uint32_t)pg, kCapBuf, cap_mem);
        const uint32_t* slot = (const uint32_t*)cap_mem;
        CHECK(part_waits.size() == 1 && timeline_waits.size() == 1 && st_lf_cpu_reads == 1 && late_pages.size() == 1);
        CHECK(slot[kX] == kB && slot[kY] == kCpu && table[0].count == 0 && st_lf_part_fell == 1);
        gpu_fix(table.data(), table.size());
        CHECK(slot[kX] == kB && slot[kY] == kCpu);
        late_fix_cpu_read((uint32_t)pg + 1, kCapBuf, cap_mem + 4096);
        CHECK(part_waits.size() == 1 && timeline_waits.size() == 2 && st_lf_cpu_reads == 2 && late_pages.empty() && st_lf_part_fell == 2);
    }
    // (p) the shadow's counts (the summary line's): a mirror sync's copy into a shadow counts its pages, the forget's pages the
    // capture did not take (the replay's and the collection's writes) are told apart from the ones it did, and the pages made
    // known by the sync that those lists also hold are counted again: the page of main's forget-then-known order
    {
        reset();
        const uint64_t other = pg + 1;                      // (a second page of the pool: synced, not written since)
        std::fill(imported[kLo].shadow_known.begin(), imported[kLo].shadow_known.end(), 0ull);
        std::vector<VkBufferCopy> rs{{0, pg * 4096 - kLo, 4096}, {4096, other * 4096 - kLo, 4096}};
        shadow_sync_copy(1, kCapBuf, imported[kLo], rs);
        CHECK(st_lfx.sync_pages == 2 && shadow_synced.size() == 2 && cmd_copies.size() == 2);
        shadow_forgotten_last = {(uint32_t)pg};             // (the replay wrote the first page after its capture)
        shadow_synced_known();
        const std::vector<uint64_t>& known = imported[kLo].shadow_known;
        const uint64_t i = pg - (kLo >> kPageShift), j = other - (kLo >> kPageShift);
        CHECK(!(known[i >> 6] >> (i & 63) & 1) && (known[j >> 6] >> (j & 63) & 1));   // (the page written since stays unknown)
        CHECK(st_lfx.sync_known == 1 && st_lfx.sync_left_unknown == 1 && shadow_synced.empty());
    }
    // (q) a page the replay or the collection wrote after the capture a mirror sync copied into the shadow: the write-back's forget
    // clears it (guest memory has newer words than the shadow), and the sync's "known" afterwards must not set it again (the shadow
    // rests on knowing a page equals guest memory: wb_diff.comp then writes the mirror's words of a span whole over the newer
    // ones, and the late pages' fix reads that shadow). The pages the capture holds alone are known after the sync, as before
    {
        reset();
        const uint64_t a = pg, b = pg + 1, c = pg + 2, d = pg + 3;   // (a: the replay wrote it after the capture, c: the collection)
        Pool& pool = imported[kLo];
        std::fill(pool.shadow_known.begin(), pool.shadow_known.end(), ~0ull);
        std::vector<VkBufferCopy> rs{{0, a * 4096 - kLo, 4 * 4096}};   // (a to d, one copy)
        shadow_sync_copy(1, kCapBuf, pool, rs);
        shadow_written_pages = {(uint32_t)a, (uint32_t)b, (uint32_t)c, (uint32_t)d};   // (the capture's pages: the CPU wrote them)
        shadow_written_by_replay = {(uint32_t)a};
        shadow_written_collected_list = {(uint32_t)c};
        shadows_forget_written();
        for (uint64_t p : {a, b, c, d}) CHECK(!(pool.shadow_known[(p - (kLo >> kPageShift)) >> 6] >> ((p - (kLo >> kPageShift)) & 63) & 1));
        shadow_synced_known();
        const auto is_known = [&](uint64_t p) {
            const uint64_t i = p - (kLo >> kPageShift);
            return (pool.shadow_known[i >> 6] >> (i & 63) & 1) != 0;
        };
        CHECK(is_known(b) && is_known(d));                  // (synced from the capture, not written since: as the sync left them)
        CHECK(!is_known(a) && !is_known(c));                // (written since: guest memory has newer words, refilled at the write-back)
    }
    // (r) the same after a forget whose lists overflowed (shadow_written_all: shadow_written_to dropped the lists): every pool's
    // pages are unknown after it and the page list is empty, so the sync's "known" must not set any page it copied
    {
        reset();
        Pool& pool = imported[kLo];
        std::vector<VkBufferCopy> rs{{0, pg * 4096 - kLo, 4096}};
        shadow_sync_copy(1, kCapBuf, pool, rs);
        shadow_written_all = true;                          // (the overflow: the detailed lists are empty)
        shadows_forget_written();
        const uint64_t i = pg - (kLo >> kPageShift);
        CHECK(!(pool.shadow_known[i >> 6] >> (i & 63) & 1));
        shadow_synced_known();
        CHECK(!(pool.shadow_known[i >> 6] >> (i & 63) & 1));   // (left unknown: read from guest memory at the next write-back)
        CHECK(st_lfx.sync_left_unknown == 1 && st_lfx.sync_known == 0);
        shadow_written_all = false;
        shadows_forget_written();                           // (the next forget, lists whole again: synced pages known as before)
        shadow_sync_copy(1, kCapBuf, pool, rs);
        shadow_synced_known();
        CHECK(pool.shadow_known[i >> 6] >> (i & 63) & 1);
    }
    // (s) the forget's list is searched as it was built: pages out of order and twice in it, a page 4096 pages from a synced
    // one (the same low 12 bits), and synced pages noted twice. Only the synced pages the list really holds stay unknown
    {
        reset();
        Pool& pool = imported[kLo];
        std::fill(pool.shadow_known.begin(), pool.shadow_known.end(), 0ull);
        std::vector<VkBufferCopy> rs{{0, pg * 4096 - kLo, 4 * 4096}, {0, (pg + 1) * 4096 - kLo, 4096}};   // (pg to pg + 3; pg + 1 again)
        shadow_sync_copy(1, kCapBuf, pool, rs);
        CHECK(shadow_synced.size() == 5);
        shadow_forgotten_last = {(uint32_t)pg + 3, (uint32_t)pg + 4096 + 2, 7, (uint32_t)pg + 1, (uint32_t)pg + 3, (uint32_t)pg - 4096};
        shadow_synced_known();
        const auto is_known = [&](uint64_t p) {
            const uint64_t i = p - (kLo >> kPageShift);
            return (pool.shadow_known[i >> 6] >> (i & 63) & 1) != 0;
        };
        CHECK(is_known(pg) && is_known(pg + 2) && !is_known(pg + 1) && !is_known(pg + 3));
        CHECK(st_lfx.sync_known == 2 && st_lfx.sync_left_unknown == 3 && shadow_synced.empty());
    }
    std::puts("PASS: late_fix_build's fixes and waits, its stamp blocks, snapshots, their ranges and slots, and a CPU read of a fixed late page");
}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cxx', default='g++')
    parser.add_argument('--source', type=Path, default=ROOT / 'gpu/vk/vk_memory.cpp')
    args = parser.parse_args()
    text = args.source.read_text(encoding='utf-8')
    # (late_fix_emit can run several times in one recording's upload command buffer; between two runs shadow_sync_copy
    # writes the shadows its fixes read: a barrier before the dispatch, after any command recorded before it)
    emit = block(text, 'void late_fix_emit() {')
    bind = emit.index('vkCmdBindPipeline(up, VK_PIPELINE_BIND_POINT_COMPUTE, late_fix_pipe.pipe)')
    barrier = emit.rfind('full_barrier(up', 0, bind)
    if barrier < 0 or barrier < emit.rfind('vkCmd', 0, bind) or barrier < emit.rfind('if (t) {', 0, bind):
        raise SystemExit("late_fix_emit: no full_barrier(up) right before the fix's dispatch is bound: what the upload "
                         "command buffer wrote since its last barrier (shadow_sync_copy's shadows) is not ordered before its reads")
    fixture = (FIXTURE
               .replace('@WBPAGES@', block(text, 'struct WbPages {'))
               .replace('@WBNOTE@', block(text, 'void wb_pages_note(uint64_t guest_lo, uint64_t guest_hi, uint64_t value, uint64_t part) {'))
               .replace('@SECTION@', section(text, "// ---- the late pages' fix (hookshot, 2026-11-13) ----", 'bool late_fix_pipe_ready() {'))
               .replace('@CAPTURE@', block(text, 'struct Capture {'))
               .replace('@BUILD@', block(text, 'bool late_fix_build(Capture& c) {'))
               .replace('@SHADOWS_FREED@', block(text, 'void late_fix_shadows_freed() {'))
               .replace('@CPUREAD@', section(text, 'constexpr uint64_t kPartWaitGuard', 'void late_fix_cpu_read(')
                        + block(text, 'void late_fix_cpu_read(uint32_t page, VkBuffer buffer, uint8_t* slot) {'))
               .replace('@FORGET@', block(text, 'void shadows_forget_written() {')))
    env = {k: v for k, v in os.environ.items()
           if k not in ('RX_VK_LATE_FIX', 'RX_VK_PARALLEL')}
    # (these cases count a late page's own stamp block; the rest of its pool's, made ahead by default, are
    # tests/test_late_stamps_ahead.py's)
    env['RX_VK_LATE_STAMPS_AHEAD'] = '0'
    with tempfile.TemporaryDirectory(prefix='late-fix-build-') as tmp:
        src = Path(tmp) / 'late_fix_build.cpp'
        exe = Path(tmp) / 'late_fix_build.exe'
        src.write_text(fixture, encoding='utf-8')
        subprocess.run([args.cxx, '-std=c++20', '-O1', '-Wall', '-Wextra', '-Werror', '-I', str(ROOT), str(src), '-o', str(exe)],
                       check=True)
        subprocess.run([str(exe)], check=True, env=env, timeout=60)


if __name__ == '__main__':
    main()
