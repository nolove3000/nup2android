// Two-stage replay (DM_VK_MT_REPLAY=1, start-up; off by default): the replay prepares each draw as before (state, descriptor sets, pipelines), but its vkCmd* calls go
// into a queue and a recorder thread of its own makes them, in the same order, into the same command buffers. The driver's share of the replay (Tears of the Kingdom
// at the Great Sky Island pond, 1,900 draws: vkCmdBindDescriptorSets 11.5%, vkCmdDrawIndexed 11.7%, vkCmdBeginRenderPass 8.8%, vkEndCommandBuffer 5.5% of the replay
// thread's samples) then runs beside the rest. Every vkCmd* entry point (gfx_vk.h VK_DEV_FNS) is swapped for a wrapper at vk_init; the command buffers' begin, end and
// allocation, queue submission and presentation first wait until the recorder has made every queued call (vk_dq_drain): command pools are externally synchronized, and a
// submission must hold everything recorded before it. A call whose arguments the wrapper cannot copy (an unknown pNext chain) is made directly after such a wait.
// Producers: the replay thread and the present thread (its blits into its own pool) at once: each record is written under a spinlock
// DM_VK_MT_REPLAY=2 (start-up): the recorder also begins and ends the command buffers, submits them and writes the descriptor sets, so the replay waits for it only where
// it needs a result. Ocarina of Time in Kokiri Forest on the Odin 3 (simpleperf of the replay thread, an older build): besides the vkCmd* calls (about 20%), vkEndCommandBuffer
// and vkQueueSubmit took about 10% and vkUpdateDescriptorSets 5%, and with =1 each end and submission (several a frame) waited for the recorder to empty the queue.
//   - vkBeginCommandBuffer, vkEndCommandBuffer and vkQueueSubmit are records and return VK_SUCCESS at once. A command buffer whose begin or end the driver refuses on the
//     recorder is left out of the submission that names it (a [RED] line; mtl_sub_commit's recovery of a refused submission does not run then). A submission the driver
//     refuses is made again without command buffers, so that its fence and semaphores still signal; a lost device dies as before.
//   - A submission's fence or timeline value may be waited for before the recorder has made it (the completion thread, slot_recycle, mtl_wait): the wait lasts until it
//     has, which Vulkan allows; nothing the recorder makes waits for a producer.
//   - vkUpdateDescriptorSets: the writes and their arrays are copied into the queue ahead of the set's bind, from every thread, so two writes of one set keep their order. A
//     set's pool is reset or destroyed only after the GPU passed the submission that used it (slot_recycle), so after the recorder wrote it, and the views, samplers and
//     buffers a write names go through the deferred lists (vk_defer_free_*) to that point too. A write with a pNext chain, or copies between sets, is made directly after a
//     drain. Allocation stays on the replay thread: Vulkan synchronizes a pool's allocations and a set's writes separately.
//   - The VkQueue: the recorder's submissions and the direct queue calls (presents, waits for idle, a submission this cannot copy; each after a drain) hold g_qmu, so the
//     recorder never takes the callers' g_vk_queue_mu (a present holds it while it drains).
//   - vkAllocateCommandBuffers and vkResetCommandPool still drain (rare), and so does a present: its submission must be made before it.
// vk_dq_report: beside the replay's line every 600 presents, the replay thread's and the recorder's CPU time a frame, in any mode (=0 too)
#include "gfx_vk.h"
#include <sched.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define DQ_CMDS(X) \
    X(vkCmdPipelineBarrier) X(vkCmdCopyBuffer) X(vkCmdCopyBufferToImage) X(vkCmdCopyImageToBuffer) X(vkCmdCopyImage) X(vkCmdBlitImage) X(vkCmdFillBuffer) X(vkCmdUpdateBuffer) \
    X(vkCmdClearColorImage) X(vkCmdClearDepthStencilImage) X(vkCmdClearAttachments) X(vkCmdResolveImage) X(vkCmdBeginRenderPass) X(vkCmdEndRenderPass) X(vkCmdBeginRendering) \
    X(vkCmdEndRendering) X(vkCmdBindPipeline) X(vkCmdBindDescriptorSets) X(vkCmdBindVertexBuffers) X(vkCmdBindIndexBuffer) X(vkCmdSetViewport) X(vkCmdSetScissor) \
    X(vkCmdSetBlendConstants) X(vkCmdSetStencilReference) X(vkCmdSetStencilCompareMask) X(vkCmdSetStencilWriteMask) X(vkCmdSetDepthBias) X(vkCmdSetLineWidth) X(vkCmdDraw) \
    X(vkCmdPushConstants) X(vkCmdDrawIndexed) X(vkCmdDrawIndirect) X(vkCmdDrawIndexedIndirect) X(vkCmdDispatch) X(vkCmdDispatchIndirect) X(vkCmdResetQueryPool) X(vkCmdBeginQuery) X(vkCmdEndQuery) \
    X(vkCmdWriteTimestamp) X(vkCmdBindTransformFeedbackBuffersEXT) X(vkCmdBeginTransformFeedbackEXT) X(vkCmdEndTransformFeedbackEXT) X(vkCmdDrawIndirectByteCountEXT) X(vkCmdDrawIndirectCount) X(vkCmdDrawIndexedIndirectCount) \
    X(vkCmdSetCullMode) X(vkCmdSetFrontFace) X(vkCmdSetPrimitiveTopology) X(vkCmdSetPrimitiveRestartEnable) X(vkCmdSetDepthTestEnable) X(vkCmdSetDepthWriteEnable) \
    X(vkCmdSetDepthCompareOp) X(vkCmdSetStencilTestEnable) X(vkCmdSetDepthBiasEnable) X(vkCmdSetPolygonModeEXT) X(vkCmdSetDepthClampEnableEXT) X(vkCmdSetRasterizationSamplesEXT) \
    X(vkCmdSetAlphaToCoverageEnableEXT) X(vkCmdSetDepthClipNegativeOneToOneEXT) X(vkCmdSetStencilOp) X(vkCmdSetVertexInputEXT)
// the per-draw state of pipelines linked from per-shader parts (gfx_vk_exec.c gpl_set_dynamic), one 32-bit argument each: queued like the rest, or the recorder's
// draws ran with state set ahead of them out of order (Ocarina of Time's title under DM_VK_MT_REPLAY=2: the logo drawn with another draw's vertex input)
#define DQ_U32(Y) Y(vkCmdSetCullMode, VkCullModeFlags) Y(vkCmdSetFrontFace, VkFrontFace) Y(vkCmdSetPrimitiveTopology, VkPrimitiveTopology) Y(vkCmdSetPrimitiveRestartEnable, VkBool32) \
    Y(vkCmdSetDepthTestEnable, VkBool32) Y(vkCmdSetDepthWriteEnable, VkBool32) Y(vkCmdSetDepthCompareOp, VkCompareOp) Y(vkCmdSetStencilTestEnable, VkBool32) \
    Y(vkCmdSetDepthBiasEnable, VkBool32) Y(vkCmdSetPolygonModeEXT, VkPolygonMode) Y(vkCmdSetDepthClampEnableEXT, VkBool32) Y(vkCmdSetRasterizationSamplesEXT, VkSampleCountFlagBits) \
    Y(vkCmdSetAlphaToCoverageEnableEXT, VkBool32) Y(vkCmdSetDepthClipNegativeOneToOneEXT, VkBool32)
#define DQ_SYNC(X) X(vkBeginCommandBuffer) X(vkEndCommandBuffer) X(vkAllocateCommandBuffers) X(vkResetCommandPool) X(vkQueueSubmit) X(vkQueuePresentKHR) X(vkQueueWaitIdle) X(vkDeviceWaitIdle)
#define DQ_MODE2(X) X(vkUpdateDescriptorSets)   // swapped with DM_VK_MT_REPLAY=2 only
#define DQ_REAL(f) static PFN_##f r_##f;
DQ_CMDS(DQ_REAL) DQ_SYNC(DQ_REAL) DQ_MODE2(DQ_REAL)
#define DQ_OP(f) OP_##f,
enum { OP_WRAP, DQ_CMDS(DQ_OP) OP_UPDDS, OP_BEGINCB, OP_ENDCB, OP_SUBMIT, OP_PRESENT, OP_DQCALL, OP_SHWRITE, OP_N };
// a driver's own command (vk_dq_call): its function and n bytes of argument after this
typedef struct { void (*fn)(VkCommandBuffer, const void *); uint32_t n, pad; } a_call;
static int g_dq_swapped;

#define DQ_DRAIN_SPIN_NS 20000
typedef struct { VkQueue q; VkSemaphore wsem; VkSwapchainKHR swap; uint32_t img, has_time; uint64_t gate; VkPresentTimeGOOGLE ptm; } a_present;
static _Atomic int g_dq_present_err;
// ---- the queue: one producer, one consumer; positions count bytes since the start (the ring index is position % RING), records 16-byte aligned ----
enum { RING = 32 << 20 };
typedef struct { uint32_t op, size; VkCommandBuffer cb; } rec_hdr;   // size: the whole record, header included
static uint8_t *g_ring; static uint64_t g_w;   // the producer's write position
static _Atomic uint64_t g_pub;   // published end
// Isolate the recorder's per-command stores from the producer's hot data.
static struct { _Alignas(128) _Atomic uint64_t pos; } g_reader;
static _Atomic int g_sleeping, g_draining;   // g_draining: the producers waiting in vk_dq_drain (a count: the replay and the present thread can drain at once)
static pthread_spinlock_t g_pl;   // the producers' lock, from rec_begin to rec_end
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t g_cv = PTHREAD_COND_INITIALIZER, g_dcv = PTHREAD_COND_INITIALIZER;
static int g_on, g_mode;   // g_mode: DM_VK_MT_REPLAY, 1 or 2
static pthread_mutex_t g_qmu = PTHREAD_MUTEX_INITIALIZER;   // mode 2: the VkQueue, between the recorder's submissions and the direct queue calls
uint64_t g_dq_recs, g_dq_drains, g_dq_direct;   // records queued, drains, calls made directly (unknown arguments)
static uint64_t g_dq_desc, g_dq_desc_direct, g_dq_subs, g_dq_refused;   // mode 2: descriptor set writes queued / made directly, submissions queued, command buffers the driver refused
static _Atomic uint64_t g_dq_wait_ns;   // the producers' time in drains that waited
uint64_t vk_dq_wait_ns(void) { return atomic_load(&g_dq_wait_ns); }   // (DM_VK_PROF_SLOW: recorder drains)
static clockid_t g_rec_clk, g_rep_clk; static _Atomic int g_rec_clk_ok, g_rep_clk_ok; static pthread_t g_rep_thr;   // the recorder's and the replay thread's CPU-time clocks (vk_dq_report)
static uint64_t ns_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec; }

static void wake(void) { if (atomic_load(&g_sleeping)) { pthread_mutex_lock(&g_mu); pthread_cond_signal(&g_cv); pthread_mutex_unlock(&g_mu); } }
int vk_dq_active(void) { return g_dq_swapped; }
// Repeated full barriers (DM_VK_BAR_DEDUP=0, live: all made, as before). A global memory barrier whose record directly follows the same barrier in the same command
// buffer, with no other record and no drain between (after a drain a producer may have recorded into the command buffer directly, or begun it again), orders nothing
// the first did not: everything before it is before the first, and everything after it is after the first. The recorder leaves it out. Breath of the Wild ends a pass
// at each of its barriers with one (gfx_vk_exec.c OP_BARRIER) and the next pass begins with another, about 150 pairs a frame (DM_VK_X_BARCENSUS, Odin 3)
static _Atomic uint64_t g_drain_ep; uint64_t g_bar_dedup_n; int g_bar_dedup = 1;
static void vk_dq_drain_(void);
void vk_dq_drain(void) { if (!g_on) return; vk_dq_drain_(); atomic_fetch_add_explicit(&g_drain_ep, 1, memory_order_release); }
static void vk_dq_drain_(void) {
    pthread_spin_lock(&g_pl); uint64_t w = g_w; atomic_store(&g_pub, w); pthread_spin_unlock(&g_pl);   // the records queued so far, published (another producer may add more meanwhile)
    if (atomic_load_explicit(&g_reader.pos, memory_order_acquire) >= w) return;
    g_dq_drains++; wake(); uint64_t t0 = ns_now();
    // The recorder is usually a few calls behind: poll for DQ_DRAIN_SPIN_NS, then sleep until it has made them (it signals g_dcv after each run of records while a
    // drain waits). This used to be 2,000 sched_yields, which return at once on a core with nothing else to run: Tears of the Kingdom's replay thread spun 0.8-2.2 ms
    // a frame in its 8-10 drains (about 130 us each) on a prime core
    for (unsigned i = 1; atomic_load_explicit(&g_reader.pos, memory_order_acquire) < w; i++) {
#if defined(__aarch64__)
        __asm__ __volatile__("yield");
#else
        sched_yield();
#endif
        if (!(i & 31) && ns_now() - t0 > DQ_DRAIN_SPIN_NS) break; }
    if (atomic_load_explicit(&g_reader.pos, memory_order_acquire) >= w) { atomic_fetch_add(&g_dq_wait_ns, ns_now() - t0); return; }
    // A count, not a flag: with two producers draining at once (the replay thread and the present thread), the first to finish used to clear the flag, the recorder then
    // skipped its broadcast and the other slept out its whole 1 s timed wait (game time 0.79 of real time). Hidden while the drains spun 2,000 sched_yields first
    pthread_mutex_lock(&g_mu); atomic_fetch_add(&g_draining, 1);
    // The timed wait looks again every 5 ms: a missed wake costs 5 ms, not a second, and is reported
    int slow = 0;
    while (atomic_load_explicit(&g_reader.pos, memory_order_acquire) < w) { pthread_cond_signal(&g_cv);
        struct timespec dl; clock_gettime(CLOCK_REALTIME, &dl); dl.tv_nsec += 5000000; if (dl.tv_nsec >= 1000000000) { dl.tv_sec++; dl.tv_nsec -= 1000000000; }
        if (!pthread_cond_timedwait(&g_dcv, &g_mu, &dl)) continue;
        uint64_t rd = atomic_load(&g_reader.pos);
        if (rd >= w) { static int m; if (m++ < 10) VKLOG("[RED] two-stage replay: a drain missed the recorder's wake (it had made every call; found 5 ms later)"); break; }
        if (!slow && ns_now() - t0 > 1000000000ull) { slow = 1; const rec_hdr *h = (const rec_hdr *)(g_ring + rd % RING); static int n;
            if (n++ < 20) VKLOG("[RED] two-stage replay: a drain waits over 1 s: written %llu, published %llu, read %llu; the record there: op %u size %u",
                (unsigned long long)w, (unsigned long long)atomic_load(&g_pub), (unsigned long long)rd, h->op, h->size); } }
    atomic_fetch_sub(&g_draining, 1); pthread_mutex_unlock(&g_mu);
    atomic_fetch_add(&g_dq_wait_ns, ns_now() - t0);
}
// The per-draw records (binds, dynamic state, draws, descriptor set writes, a driver's own command) are published to the recorder a batch at a time (DM_VK_DQ_BATCH bytes,
// 16384 by default; 0: each record as before): published one by one, every record cost the producer a full-barrier store and a look at the recorder's sleep flag, the
// recorder ran dry after each (it does a third of the producer's work), yielded 200 times and slept, and the next record woke it through the kernel. Donkey Kong Bananza,
// 45,600 records a frame: the replay thread stayed at 14.1 ms and the recorder burned 15.3 ms. Every other record (a command buffer's begin and end, a submission, a
// pass's begin and end, copies, clears, barriers) publishes at once with what is before it, and so do a drain and a full ring: nothing waits on an unpublished record
static uint32_t g_batch = 16384;
static int dq_batched(uint32_t op);
// Under g_pl, a previously acquired read position is a lower bound on how
// much space is reusable. Refresh it before waiting, including for OP_WRAP.
// Drains still observe the live cursor, including the tail of every published batch.
static int g_cache_read;
static uint64_t g_read_floor;
static inline void rec_room(uint64_t end) {
    if (g_cache_read && end - g_read_floor <= RING) return;
    for (;;) {
        uint64_t r = atomic_load_explicit(&g_reader.pos, memory_order_acquire);
        if (end - r <= RING) {
            if (g_cache_read) g_read_floor = r;
            return;
        }
        atomic_store(&g_pub, g_w);
        wake();
        sched_yield();
    }
}
static void *rec_begin(uint32_t op, VkCommandBuffer cb, size_t n) {   // room for a record with n bytes after its header
    size_t need = (sizeof(rec_hdr) + n + 15) & ~(size_t)15;   // 16-byte records: the ring's end always has room for a whole header
    if (need > RING / 4) return NULL;   // (no call copies that much: such a call is made directly)
    pthread_spin_lock(&g_pl);   // released by rec_end
    size_t off = (size_t)(g_w % RING);
    if (off + need > RING) {   // the rest of the ring is skipped
        rec_room(g_w + (RING - off));
        rec_hdr *h = (rec_hdr *)(g_ring + off); h->op = OP_WRAP; h->size = (uint32_t)(RING - off); g_w += RING - off; atomic_store_explicit(&g_pub, g_w, memory_order_release); off = 0;
    }
    rec_room(g_w + need);
    rec_hdr *h = (rec_hdr *)(g_ring + off); h->op = op; h->size = (uint32_t)need; h->cb = cb;
    return h + 1;
}
// DM_VK_DQ_WAKE (start-up, bytes, default 65536; 0 = every publish wakes, as before): a published record wakes a sleeping recorder only when it is a submission
// or at least that many bytes were published since the last wake; between those the recorder, when awake, takes the records as before (it reads g_pub), and a
// drain wakes it itself. The recorder outruns the replay, so it slept after nearly every publish and the wakes' futex calls were 6.4% of the replay thread
// (Ocarina of Time's village, Odin 3, 2026-11-30). The calls and their order are the same; only when the recorder makes them moves (at most that many bytes later)
static uint64_t g_woke; static int64_t g_wake_bytes = -1; uint64_t g_dq_wakes, g_dq_wakes_skipped;
static void rec_end(void *payload) {
    rec_hdr *h = (rec_hdr *)payload - 1; g_w += h->size; g_dq_recs++;
    if (g_batch && dq_batched(h->op) && g_w - atomic_load_explicit(&g_pub, memory_order_relaxed) < g_batch) { pthread_spin_unlock(&g_pl); return; }   // (g_pub is only written under g_pl)
    atomic_store(&g_pub, g_w);   // (seq_cst, against the recorder's sleep flag: either it sees this record or this sees it asleep)
    if (g_wake_bytes < 0) { const char *e = getenv("DM_VK_DQ_WAKE"); g_wake_bytes = e ? atoll(e) : 4096; if (g_wake_bytes < 0) g_wake_bytes = 0; }
    int now = !g_wake_bytes || h->op == OP_SUBMIT || h->op == OP_PRESENT || g_w - g_woke >= (uint64_t)g_wake_bytes;
    if (now) g_woke = g_w; else g_dq_wakes_skipped++;
    pthread_spin_unlock(&g_pl);
    if (now) { g_dq_wakes++; wake(); }
}
// copying helpers: a record is a fixed struct followed by its arrays
#define ARR(T, p, n) ((n) && (p) ? (size_t)(n) * sizeof(T) : 0)
static uint8_t *put(uint8_t **at, const void *src, size_t n) { uint8_t *d = *at; if (n) memcpy(d, src, n); *at += n; return d; }

// ---- mode 2: descriptor set writes, command buffer begins and ends, submissions ----
// A vkUpdateDescriptorSets call in a record: a_updds, then each write as a ds_write followed by its descriptors (image infos, buffer infos or buffer views, by its
// type). All are multiples of 8 bytes, so every structure stays aligned in the 16-byte records
typedef struct { VkDevice dev; uint32_t n, pad; } a_updds;
typedef struct { VkDescriptorSet set; uint32_t binding, elem, count; VkDescriptorType type; } ds_write;
enum { DS_MAX = 128 };   // writes in one record: a call with more is made directly
static int ds_kind(VkDescriptorType t) {   // 1: image infos, 2: buffer infos, 3: buffer views; 0: in a pNext chain (inline uniform blocks, acceleration structures) or unknown here
    switch (t) {
    case VK_DESCRIPTOR_TYPE_SAMPLER: case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: return 1;
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC: case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: return 2;
    case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: return 3;
    default: return 0;
    }
}
static const size_t ds_elem[4] = {0, sizeof(VkDescriptorImageInfo), sizeof(VkDescriptorBufferInfo), sizeof(VkBufferView)};
_Static_assert(sizeof(ds_write) % 8 == 0 && sizeof(VkDescriptorImageInfo) % 8 == 0 && sizeof(VkDescriptorBufferInfo) % 8 == 0 && sizeof(a_updds) % 8 == 0, "8-byte multiples");
static const void *ds_src(const VkWriteDescriptorSet *w, int k) { return k == 1 ? (const void *)w->pImageInfo : k == 2 ? (const void *)w->pBufferInfo : (const void *)w->pTexelBufferView; }
static size_t ds_size(uint32_t n, const VkWriteDescriptorSet *w) {   // the writes' bytes in a record; 0: they cannot be copied (none, too many, a pNext chain, an unknown type, a missing array)
    if (!n || n > DS_MAX) return 0;
    size_t b = 0;
    for (uint32_t i = 0; i < n; i++) { int k = ds_kind(w[i].descriptorType);
        if (!k || w[i].pNext || (w[i].descriptorCount && !ds_src(&w[i], k))) return 0;
        b += sizeof(ds_write) + ds_elem[k] * w[i].descriptorCount; }
    return b;
}
static void ds_pack(uint8_t *d, uint32_t n, const VkWriteDescriptorSet *w) {
    for (uint32_t i = 0; i < n; i++) { int k = ds_kind(w[i].descriptorType); ds_write h = {w[i].dstSet, w[i].dstBinding, w[i].dstArrayElement, w[i].descriptorCount, w[i].descriptorType};
        memcpy(d, &h, sizeof h); d += sizeof h; size_t b = ds_elem[k] * h.count; if (b) memcpy(d, ds_src(&w[i], k), b); d += b; }
}
static void ds_unpack(const uint8_t *s, uint32_t n, VkWriteDescriptorSet *out) {   // out's arrays point into the record
    for (uint32_t i = 0; i < n; i++) { const ds_write *h = (const void *)s; s += sizeof *h; int k = ds_kind(h->type);
        out[i] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, h->set, h->binding, h->elem, h->count, h->type, NULL, NULL, NULL};
        if (k == 1) out[i].pImageInfo = (const void *)s; else if (k == 2) out[i].pBufferInfo = (const void *)s; else out[i].pTexelBufferView = (const void *)s;
        s += ds_elem[k] * h->count; }
}
// A vkQueueSubmit call in a record: a_submit, then each submit info as an a_subinfo followed by its wait semaphores, command buffers, signal semaphores, timeline wait
// and signal values (8 bytes each), then its wait stages (4 bytes each, padded to 8). Only a VkTimelineSemaphoreSubmitInfo may be chained; anything else is made directly
typedef struct { VkCommandBufferUsageFlags flags; } a_begincb;
typedef struct { VkQueue q; VkFence f; uint32_t n, rec_len; uint64_t gate; } a_submit;
typedef struct { uint32_t nw, ncb, ns, ts, ntw, nts; } a_subinfo;   // ts: a VkTimelineSemaphoreSubmitInfo with ntw wait and nts signal values was chained
enum { SUB_MAX = 8, SUB_N = 64 };   // submit infos in a record; semaphores, command buffers or values of one kind in a submit info
_Static_assert(sizeof(a_submit) % 8 == 0 && sizeof(a_subinfo) % 8 == 0 && sizeof(VkSemaphore) == 8 && sizeof(VkCommandBuffer) == 8, "8-byte multiples");
static size_t sub_size(const VkSubmitInfo *x) {   // a submit info's bytes in a record; 0: it cannot be copied
    const VkTimelineSemaphoreSubmitInfo *t = x->pNext;
    if (t && (t->sType != VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO || t->pNext)) return 0;
    uint32_t ntw = t ? t->waitSemaphoreValueCount : 0, nts = t ? t->signalSemaphoreValueCount : 0;
    if (x->waitSemaphoreCount > SUB_N || x->commandBufferCount > SUB_N || x->signalSemaphoreCount > SUB_N || ntw > SUB_N || nts > SUB_N) return 0;
    if ((x->waitSemaphoreCount && (!x->pWaitSemaphores || !x->pWaitDstStageMask)) || (x->commandBufferCount && !x->pCommandBuffers) || (x->signalSemaphoreCount && !x->pSignalSemaphores) ||
        (ntw && !t->pWaitSemaphoreValues) || (nts && !t->pSignalSemaphoreValues)) return 0;
    return sizeof(a_subinfo) + 8u * (x->waitSemaphoreCount + x->commandBufferCount + x->signalSemaphoreCount + ntw + nts) + ((4u * x->waitSemaphoreCount + 7) & ~7u);
}
// Command buffers whose begin or end the driver refused on the recorder: left out of the submission that names them (under g_qmu)
static VkCommandBuffer g_failed[64]; static int g_nfailed;
static int failed_take(VkCommandBuffer cb) { for (int i = 0; i < g_nfailed; i++) if (g_failed[i] == cb) { g_failed[i] = g_failed[--g_nfailed]; return 1; } return 0; }
static void cb_refused(VkCommandBuffer cb, VkResult r, const char *what) {
    pthread_mutex_lock(&g_qmu); int had = 0; for (int i = 0; i < g_nfailed; i++) had |= g_failed[i] == cb;
    if (!had && g_nfailed < 64) g_failed[g_nfailed++] = cb;
    uint64_t n = ++g_dq_refused; pthread_mutex_unlock(&g_qmu);
    if (n <= 3 || !(n & (n - 1))) VKLOG("[RED] two-stage replay: %s refused on the recorder thread (%d): the command buffer is left out of its submission (%llu so far)", what, r, (unsigned long long)n);
}
// a submission made now, under g_qmu, without the command buffers the driver refused: the recorder's, or a producer's after a drain (mode 2)
static VkResult submit_now(VkQueue q, uint32_t n, const VkSubmitInfo *si, VkFence f) {
    pthread_mutex_lock(&g_qmu); VkResult r;
    if (!g_nfailed) r = r_vkQueueSubmit(q, n, si, f);
    else {   // (rare: a copy of the submit infos without them)
        uint32_t ncb = 0; for (uint32_t i = 0; i < n; i++) ncb += si[i].commandBufferCount;
        VkSubmitInfo *cs = malloc(n * sizeof *cs + ncb * sizeof(VkCommandBuffer) + 8); if (!cs) die("[vk] two-stage replay: no memory for a submission");
        VkCommandBuffer *cbs = (VkCommandBuffer *)(cs + n);
        for (uint32_t i = 0; i < n; i++) { cs[i] = si[i]; uint32_t k = 0;
            for (uint32_t j = 0; j < si[i].commandBufferCount; j++) if (!failed_take(si[i].pCommandBuffers[j])) cbs[k++] = si[i].pCommandBuffers[j];
            cs[i].pCommandBuffers = k ? cbs : NULL; cs[i].commandBufferCount = k; cbs += k; }
        r = r_vkQueueSubmit(q, n, cs, f); free(cs);
    }
    pthread_mutex_unlock(&g_qmu); return r;
}
// ---------- CPU event gates (DM_VK_EVENT_GATE=1): hold vkQueueSubmit on a gate thread while replay+recorder pre-record the next frame ----------
typedef struct { uint64_t id; volatile uint32_t *word; uint32_t mode, value; uint64_t t_armed; } vk_gate_t;
enum { NGATES = 64, NHELD = 256, HELD_MAX_BYTES = 4096 };
typedef struct { uint64_t gate; uint32_t len; uint8_t data[HELD_MAX_BYTES]; } held_sub_t;
static pthread_mutex_t g_gate_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_gate_cv;
static int g_gate_cfg = -1, g_gate_started;
static vk_gate_t g_gates[NGATES]; static uint64_t g_gate_in, g_gate_out;
static _Atomic uint64_t g_gate_armed, g_gate_open, g_held_cnt;
static held_sub_t *g_held; static uint64_t g_held_in, g_held_out, g_gate_opened, g_gate_timeouts, g_held_peak;
static uint64_t gate_now_ns(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec; }
static void submit_rec_now(const uint8_t *p);
static void *gate_main(void *arg) {
    (void)arg; pthread_setname_np(pthread_self(), "vk gate");
    pthread_mutex_lock(&g_gate_mu);
    for (;;) {
        while (g_gate_out < g_gate_in) {
            vk_gate_t *g = &g_gates[g_gate_out % NGATES];
            uint32_t cur = atomic_load_explicit((_Atomic uint32_t *)g->word, memory_order_acquire);
            int sat = g->mode == 0 ? (cur == g->value) : ((uint32_t)(cur - g->value) < 0x80000000u);
            uint64_t elapsed = gate_now_ns() - g->t_armed;
            int tout = !sat && (elapsed >= 2000000000ull);
            if (!sat && !tout) break;
            if (tout || elapsed >= 150000000ull) {
                extern void nvn_event_gate_blacklist(volatile uint32_t *word) __attribute__((weak));
                if (nvn_event_gate_blacklist) nvn_event_gate_blacklist(g->word);
                if (tout) { if (++g_gate_timeouts <= 8) VKLOG("[RED] event gate %llu timed out after 2 s (word %p=%u, want %s %u); blacklisted word", (unsigned long long)g->id, (const void *)g->word, cur, g->mode ? ">=" : "==", g->value); }
                else { static int slow_log; if (++slow_log <= 8) VKLOG("event gate %llu waited %.0f ms (word %p); auto-blacklisted for synchronous replay", (unsigned long long)g->id, elapsed / 1e6, (const void *)g->word); g_gate_opened++; }
            } else g_gate_opened++;
            atomic_store_explicit(&g_gate_open, g->id, memory_order_release);
            g_gate_out++;
            pthread_cond_broadcast(&g_gate_cv);
        }
        if (g_held_out < g_held_in && g_held[g_held_out % NHELD].gate <= atomic_load_explicit(&g_gate_open, memory_order_acquire)) {
            held_sub_t local = g_held[g_held_out % NHELD];
            pthread_mutex_unlock(&g_gate_mu);
            submit_rec_now(local.data);
            pthread_mutex_lock(&g_gate_mu);
            g_held_out++;
            atomic_store_explicit(&g_held_cnt, g_held_in - g_held_out, memory_order_release);
            pthread_cond_broadcast(&g_gate_cv);
            continue;
        }
        if (g_gate_out < g_gate_in) {
            struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
            ts.tv_nsec += 50000; if (ts.tv_nsec >= 1000000000l) { ts.tv_sec++; ts.tv_nsec -= 1000000000l; }
            pthread_cond_timedwait(&g_gate_cv, &g_gate_mu, &ts);
        } else {
            pthread_cond_wait(&g_gate_cv, &g_gate_mu);
        }
    }
    return NULL;
}
int vk_event_gate_on(void) {
    if (g_mode < 2) return 0;
    if (g_gate_cfg < 0) { const char *e = getenv("DM_VK_EVENT_GATE"); g_gate_cfg = e ? (atoi(e) > 0 ? 1 : 0) : 1; if (g_gate_cfg) VKLOG("CPU event gates: on (DM_VK_EVENT_GATE=1: held submissions on gate thread)"); }
    return g_gate_cfg;
}
void vk_event_gate_arm(volatile uint32_t *word, uint32_t mode, uint32_t value) {
    pthread_mutex_lock(&g_gate_mu);
    if (!g_gate_started) {
        pthread_condattr_t ca; pthread_condattr_init(&ca); pthread_condattr_setclock(&ca, CLOCK_MONOTONIC);
        pthread_cond_init(&g_gate_cv, &ca); pthread_condattr_destroy(&ca);
        g_held = calloc(NHELD, sizeof *g_held); if (!g_held) die("[vk] event gate: out of memory");
        pthread_t th; if (pthread_create(&th, NULL, gate_main, NULL)) die("[vk] event gate: thread failed");
        pthread_detach(th); g_gate_started = 1;
    }
    while (g_gate_in - g_gate_out >= NGATES) pthread_cond_wait(&g_gate_cv, &g_gate_mu);
    uint64_t id = g_gate_in + 1;
    g_gates[g_gate_in % NGATES] = (vk_gate_t){id, word, mode, value, gate_now_ns()};
    g_gate_in = id;
    atomic_store_explicit(&g_gate_armed, id, memory_order_release);
    pthread_cond_broadcast(&g_gate_cv);
    pthread_mutex_unlock(&g_gate_mu);
}
void vk_event_gate_wake(void) {
    if (!g_gate_started) return;
    if (atomic_load_explicit(&g_gate_armed, memory_order_acquire) <= atomic_load_explicit(&g_gate_open, memory_order_acquire)) return;
    pthread_mutex_lock(&g_gate_mu); pthread_cond_broadcast(&g_gate_cv); pthread_mutex_unlock(&g_gate_mu);
}
static void vk_gate_wait_for(uint64_t gate) {
    if (!g_gate_started) return;
    if (!atomic_load_explicit(&g_held_cnt, memory_order_acquire) && gate <= atomic_load_explicit(&g_gate_open, memory_order_acquire)) return;
    pthread_mutex_lock(&g_gate_mu);
    while (gate > atomic_load_explicit(&g_gate_open, memory_order_acquire) || (g_held_out < g_held_in && g_held[g_held_out % NHELD].gate <= gate)) {
        pthread_cond_broadcast(&g_gate_cv);
        pthread_cond_wait(&g_gate_cv, &g_gate_mu);
    }
    pthread_mutex_unlock(&g_gate_mu);
}
static void submit_rec_now(const uint8_t *p) {   // the recorder or gate thread: execute a serialized submission now
    const a_submit *a = (const void *)p; p += sizeof *a;
    VkSubmitInfo si[SUB_MAX]; VkTimelineSemaphoreSubmitInfo ts[SUB_MAX];
    for (uint32_t i = 0; i < a->n && i < SUB_MAX; i++) { const a_subinfo *b = (const void *)p; p += sizeof *b;
        const VkSemaphore *ws = (const void *)p; p += 8u * b->nw; const VkCommandBuffer *cbs = (const void *)p; p += 8u * b->ncb; const VkSemaphore *ss = (const void *)p; p += 8u * b->ns;
        const uint64_t *wv = (const void *)p; p += 8u * b->ntw; const uint64_t *sv = (const void *)p; p += 8u * b->nts; const VkPipelineStageFlags *st = (const void *)p; p += (4u * b->nw + 7) & ~7u;
        ts[i] = (VkTimelineSemaphoreSubmitInfo){VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, NULL, b->ntw, b->ntw ? wv : NULL, b->nts, b->nts ? sv : NULL};
        si[i] = (VkSubmitInfo){VK_STRUCTURE_TYPE_SUBMIT_INFO, b->ts ? &ts[i] : NULL, b->nw, b->nw ? ws : NULL, b->nw ? st : NULL, b->ncb, b->ncb ? cbs : NULL, b->ns, b->ns ? ss : NULL};
    }
    VkResult r = submit_now(a->q, a->n, si, a->f);
    if (r < 0 && r != VK_ERROR_DEVICE_LOST) {   // its fence and semaphores must still signal: the same submission without its command buffers
        static int nl; if (nl++ < 8) VKLOG("[RED] two-stage replay: vkQueueSubmit refused on the recorder thread (%d): made again without its command buffers", r);
        for (uint32_t i = 0; i < a->n; i++) { si[i].commandBufferCount = 0; si[i].pCommandBuffers = NULL; }
        r = submit_now(a->q, a->n, si, a->f);
    }
    if (r < 0) { if (r == VK_ERROR_DEVICE_LOST) vk_device_lost(r, "vkQueueSubmit (the recorder thread)"); die("[vk] vkQueueSubmit on the recorder thread: %d (device lost?)", r); }
}
static void submit_rec(const uint8_t *p) {   // the recorder: direct submit or hand off to the gate thread when behind a closed CPU gate
    const a_submit *a = (const void *)p;
    if (!g_gate_started || (!atomic_load_explicit(&g_held_cnt, memory_order_acquire) && a->gate <= atomic_load_explicit(&g_gate_open, memory_order_acquire))) { submit_rec_now(p); return; }
    pthread_mutex_lock(&g_gate_mu);
    if (g_held_in == g_held_out && a->gate <= atomic_load_explicit(&g_gate_open, memory_order_acquire)) { pthread_mutex_unlock(&g_gate_mu); submit_rec_now(p); return; }
    if (a->rec_len <= HELD_MAX_BYTES) {
        while (g_held_in - g_held_out >= NHELD) pthread_cond_wait(&g_gate_cv, &g_gate_mu);
        held_sub_t *h = &g_held[g_held_in % NHELD];
        h->gate = a->gate; h->len = a->rec_len; memcpy(h->data, p, a->rec_len);
        g_held_in++;
        uint64_t cnt = g_held_in - g_held_out; if (cnt > g_held_peak) g_held_peak = cnt;
        atomic_store_explicit(&g_held_cnt, cnt, memory_order_release);
        pthread_cond_broadcast(&g_gate_cv);
        pthread_mutex_unlock(&g_gate_mu);
        return;
    }
    pthread_mutex_unlock(&g_gate_mu);
    vk_gate_wait_for(a->gate);
    submit_rec_now(p);
}
static void begin_rec(VkCommandBuffer cb, const a_begincb *a) {
    pthread_mutex_lock(&g_qmu); failed_take(cb); pthread_mutex_unlock(&g_qmu);   // (begun again: no longer refused)
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, a->flags, NULL};
    VkResult r = r_vkBeginCommandBuffer(cb, &bi); if (r < 0) cb_refused(cb, r, "vkBeginCommandBuffer");
}

// ---- the recorder thread ----
typedef struct { VkPipelineStageFlags src, dst; VkDependencyFlags dep; uint32_t nm, nb, ni; } a_barrier;
typedef struct { VkBuffer s, d; uint32_t n; } a_copybuf;
typedef struct { VkBuffer b; VkImage i; VkImageLayout l; uint32_t n; } a_b2i;
typedef struct { VkImage i; VkImageLayout l; VkBuffer b; uint32_t n; } a_i2b;
typedef struct { VkImage si; VkImageLayout sl; VkImage di; VkImageLayout dl; uint32_t n; VkFilter f; } a_img2;
typedef struct { VkBuffer b; VkDeviceSize off, size; uint32_t data; } a_fill;
typedef struct { VkBuffer b; VkDeviceSize off, size; } a_upd;
typedef struct { VkImage i; VkImageLayout l; VkClearColorValue c; VkClearDepthStencilValue ds; uint32_t n; } a_clrimg;
typedef struct { uint32_t na, nr; } a_clratt;
typedef struct { VkRenderPassBeginInfo bi; VkRenderPassAttachmentBeginInfo ab; int has_ab; VkSubpassContents c; } a_rpbegin;
typedef struct { VkRenderingInfo ri; int has_d, has_s; VkRenderingAttachmentInfo d, s; } a_rbegin;
typedef struct { VkPipelineBindPoint bp; VkPipeline p; } a_bindpipe;
typedef struct { VkPipelineBindPoint bp; VkPipelineLayout l; uint32_t first, n, ndyn; } a_sets;
typedef struct { uint32_t first, n; } a_range;
typedef struct { VkBuffer b; VkDeviceSize off; VkIndexType t; } a_index;
typedef struct { float c[4]; } a_blend;
typedef struct { VkStencilFaceFlags f; uint32_t v; } a_stencil;
typedef struct { VkStencilFaceFlags f; VkStencilOp fail, pass, dfail; VkCompareOp op; } a_sop;
typedef struct { uint32_t nb, na; } a_vi;
typedef struct { float c, clamp, slope; } a_bias;
typedef struct { uint32_t a, b, c, d; int32_t e; uint32_t f; } a_draw;
typedef struct { VkPipelineLayout l; VkShaderStageFlags st; uint32_t off, size; } a_push;
typedef struct { VkBuffer b; VkDeviceSize off; uint32_t n, stride; } a_indirect;
typedef struct { VkQueryPool p; uint32_t first, n; } a_qreset;
typedef struct { VkQueryPool p; uint32_t q; VkQueryControlFlags flags; } a_query;
typedef struct { VkPipelineStageFlagBits st; VkQueryPool p; uint32_t q; } a_ts;
typedef struct { uint32_t first, n; int has_sizes, has_bufs, has_offs; } a_xfb;
typedef struct { uint32_t inst, first_inst; VkBuffer b; VkDeviceSize off; uint32_t ctr_off, stride; } a_bytecount;
typedef struct { VkBuffer b; VkDeviceSize off; VkBuffer cb; VkDeviceSize coff; uint32_t max, stride; } a_indcount;

static int lb_last;   // the recorder's last record was a global barrier (run)
static void run_(const rec_hdr *h, int lb_prev, int *lb_now_p);
static void run(const rec_hdr *h) { int now = 0; run_(h, lb_last, &now); lb_last = now; }
static void run_(const rec_hdr *h, int lb_prev, int *lb_now_p) {
    const uint8_t *p = (const uint8_t *)(h + 1); VkCommandBuffer cb = h->cb;
#define lb_now (*lb_now_p)
    static int g_dirty_bar = -1;
    static VkCommandBuffer dcb; static uint32_t dom = 15;
    if (g_dirty_bar < 0) { const char *e = getenv("DM_VK_DIRTY_BAR"); g_dirty_bar = e ? atoi(e) : 0; }
    if (cb != dcb) { dcb = cb; dom = 15; }
    switch (h->op) {
    case OP_vkCmdPipelineBarrier: { const a_barrier *a = (const void *)p; const uint8_t *q = p + sizeof *a;
        const VkMemoryBarrier *m = (const void *)q; q += a->nm * sizeof *m; const VkBufferMemoryBarrier *b = (const void *)q; q += a->nb * sizeof *b; const VkImageMemoryBarrier *im = (const void *)q;
        VkPipelineStageFlags use_src = a->src, use_dst = a->dst; VkMemoryBarrier nm = a->nm ? *m : (VkMemoryBarrier){0};
        if (!a->nb && !a->ni && a->nm <= 1) {   // a global one: left out when it repeats the record just before it (the comment at vk_dq_drain)
            static VkCommandBuffer lcb; static a_barrier la; static VkAccessFlags lsrc, ldst; static uint64_t lep;
            uint64_t ep = atomic_load_explicit(&g_drain_ep, memory_order_acquire); VkAccessFlags ms = a->nm ? m->srcAccessMask : 0, md = a->nm ? m->dstAccessMask : 0;
            if (lb_prev && g_bar_dedup && lcb == cb && lep == ep && la.dep == a->dep && la.nm >= a->nm) {
                int src_ok = (la.src == VK_PIPELINE_STAGE_ALL_COMMANDS_BIT) || ((la.src & a->src) == a->src);
                int dst_ok = (la.dst == VK_PIPELINE_STAGE_ALL_COMMANDS_BIT) || ((la.dst & a->dst) == a->dst);
                int ms_ok  = (lsrc == (VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT)) || ((lsrc & ms) == ms);
                int md_ok  = (ldst == (VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT)) || ((ldst & md) == md);
                if (src_ok && dst_ok && ms_ok && md_ok) { g_bar_dedup_n++; lb_now = 1; break; }
            }
            if (g_dirty_bar && a->nm == 1 && a->src == VK_PIPELINE_STAGE_ALL_COMMANDS_BIT && (ms == VK_ACCESS_MEMORY_WRITE_BIT || ms == (VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT))) {
                if (dom == 0) { g_bar_dedup_n++; lcb = cb; la = *a; lsrc = ms; ldst = md; lep = ep; lb_now = 1; break; }
                if (dom != 15) {
                    VkPipelineStageFlags ns = 0; VkAccessFlags na = 0;
                    if (dom & 1) { ns |= VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT; na |= VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT; }
                    if (dom & 2) { ns |= VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT; na |= VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT; }
                    if (dom & 4) { ns |= VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT; na |= VK_ACCESS_SHADER_WRITE_BIT; }
                    if (dom & 8) { ns |= VK_PIPELINE_STAGE_TRANSFER_BIT; na |= VK_ACCESS_TRANSFER_WRITE_BIT; }
                    use_src = ns; nm.srcAccessMask = na;
                    if (g_dirty_bar >= 3 && !(dom & (4 | 8)) && use_dst == VK_PIPELINE_STAGE_ALL_COMMANDS_BIT) {
                        use_dst = VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                  VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                  VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
                    }
                }
                dom = 0;
            }
            lcb = cb; la = *a; lsrc = ms; ldst = md; lep = ep; lb_now = 1; }
        // Only a single global barrier can be narrowed above. A longer list
        // must retain the complete owned array, not the local copy of m[0].
        const VkMemoryBarrier *memory = a->nm > 1 ? m : a->nm ? &nm : NULL;
        r_vkCmdPipelineBarrier(cb, use_src, use_dst, a->dep, a->nm, memory, a->nb, a->nb ? b : NULL, a->ni, a->ni ? im : NULL); break; }
    case OP_vkCmdCopyBuffer: { const a_copybuf *a = (const void *)p; r_vkCmdCopyBuffer(cb, a->s, a->d, a->n, (const VkBufferCopy *)(p + sizeof *a)); dom |= 8; break; }
    case OP_vkCmdCopyBufferToImage: { const a_b2i *a = (const void *)p; r_vkCmdCopyBufferToImage(cb, a->b, a->i, a->l, a->n, (const VkBufferImageCopy *)(p + sizeof *a)); dom |= 8; break; }
    case OP_vkCmdCopyImageToBuffer: { const a_i2b *a = (const void *)p; r_vkCmdCopyImageToBuffer(cb, a->i, a->l, a->b, a->n, (const VkBufferImageCopy *)(p + sizeof *a)); dom |= 8; break; }
    case OP_vkCmdCopyImage: { const a_img2 *a = (const void *)p; r_vkCmdCopyImage(cb, a->si, a->sl, a->di, a->dl, a->n, (const VkImageCopy *)(p + sizeof *a)); dom |= 8; break; }
    case OP_vkCmdBlitImage: { const a_img2 *a = (const void *)p; r_vkCmdBlitImage(cb, a->si, a->sl, a->di, a->dl, a->n, (const VkImageBlit *)(p + sizeof *a), a->f); dom |= 8; break; }
    case OP_vkCmdResolveImage: { const a_img2 *a = (const void *)p; r_vkCmdResolveImage(cb, a->si, a->sl, a->di, a->dl, a->n, (const VkImageResolve *)(p + sizeof *a)); dom |= 8; break; }
    case OP_vkCmdFillBuffer: { const a_fill *a = (const void *)p; r_vkCmdFillBuffer(cb, a->b, a->off, a->size, a->data); dom |= 8; break; }
    case OP_vkCmdUpdateBuffer: { const a_upd *a = (const void *)p; r_vkCmdUpdateBuffer(cb, a->b, a->off, a->size, p + sizeof *a); dom |= 8; break; }
    case OP_vkCmdClearColorImage: { const a_clrimg *a = (const void *)p; r_vkCmdClearColorImage(cb, a->i, a->l, &a->c, a->n, (const VkImageSubresourceRange *)(p + sizeof *a)); dom |= 8; break; }
    case OP_vkCmdClearDepthStencilImage: { const a_clrimg *a = (const void *)p; r_vkCmdClearDepthStencilImage(cb, a->i, a->l, &a->ds, a->n, (const VkImageSubresourceRange *)(p + sizeof *a)); dom |= 8; break; }
    case OP_vkCmdClearAttachments: { const a_clratt *a = (const void *)p; const VkClearAttachment *at = (const void *)(p + sizeof *a);
        r_vkCmdClearAttachments(cb, a->na, at, a->nr, (const VkClearRect *)(at + a->na)); dom |= 3; break; }
    case OP_vkCmdBeginRenderPass: { a_rpbegin a; memcpy(&a, p, sizeof a); const uint8_t *q = p + sizeof a;
        a.bi.pClearValues = a.bi.clearValueCount ? (const VkClearValue *)q : NULL; q += a.bi.clearValueCount * sizeof(VkClearValue);
        if (a.has_ab) { a.ab.pAttachments = (const VkImageView *)q; a.bi.pNext = &a.ab; } else a.bi.pNext = NULL;
        r_vkCmdBeginRenderPass(cb, &a.bi, a.c); dom = 15; break; }
    case OP_vkCmdEndRenderPass: r_vkCmdEndRenderPass(cb); break;
    case OP_vkCmdBeginRendering: { a_rbegin a; memcpy(&a, p, sizeof a);
        a.ri.pColorAttachments = a.ri.colorAttachmentCount ? (const VkRenderingAttachmentInfo *)(p + sizeof a) : NULL;
        a.ri.pDepthAttachment = a.has_d ? &a.d : NULL; a.ri.pStencilAttachment = a.has_s ? &a.s : NULL; r_vkCmdBeginRendering(cb, &a.ri); for (uint32_t i = 0; i < a.ri.colorAttachmentCount; i++) if (a.ri.pColorAttachments[i].imageView) { dom |= 1; break; } if (a.has_d || a.has_s) dom |= 2; if (g_dirty_bar < 2) dom |= 4; break; }
    case OP_vkCmdEndRendering: r_vkCmdEndRendering(cb); break;
    case OP_vkCmdBindPipeline: { const a_bindpipe *a = (const void *)p; r_vkCmdBindPipeline(cb, a->bp, a->p); lb_now = lb_prev; break; }
    case OP_vkCmdBindDescriptorSets: { const a_sets *a = (const void *)p; const VkDescriptorSet *s = (const void *)(p + sizeof *a);
        r_vkCmdBindDescriptorSets(cb, a->bp, a->l, a->first, a->n, s, a->ndyn, a->ndyn ? (const uint32_t *)(s + a->n) : NULL); lb_now = lb_prev; break; }
    case OP_vkCmdBindVertexBuffers: { const a_range *a = (const void *)p; const VkBuffer *b = (const void *)(p + sizeof *a);
        r_vkCmdBindVertexBuffers(cb, a->first, a->n, b, (const VkDeviceSize *)(b + a->n)); lb_now = lb_prev; break; }
    case OP_vkCmdBindIndexBuffer: { const a_index *a = (const void *)p; r_vkCmdBindIndexBuffer(cb, a->b, a->off, a->t); lb_now = lb_prev; break; }
    case OP_vkCmdSetViewport: { const a_range *a = (const void *)p; r_vkCmdSetViewport(cb, a->first, a->n, (const VkViewport *)(p + sizeof *a)); lb_now = lb_prev; break; }
    case OP_vkCmdSetScissor: { const a_range *a = (const void *)p; r_vkCmdSetScissor(cb, a->first, a->n, (const VkRect2D *)(p + sizeof *a)); lb_now = lb_prev; break; }
    case OP_vkCmdSetBlendConstants: { const a_blend *a = (const void *)p; r_vkCmdSetBlendConstants(cb, a->c); lb_now = lb_prev; break; }
    case OP_vkCmdSetStencilReference: { const a_stencil *a = (const void *)p; r_vkCmdSetStencilReference(cb, a->f, a->v); lb_now = lb_prev; break; }
    case OP_vkCmdSetStencilCompareMask: { const a_stencil *a = (const void *)p; r_vkCmdSetStencilCompareMask(cb, a->f, a->v); lb_now = lb_prev; break; }
    case OP_vkCmdSetStencilWriteMask: { const a_stencil *a = (const void *)p; r_vkCmdSetStencilWriteMask(cb, a->f, a->v); lb_now = lb_prev; break; }
    case OP_vkCmdSetDepthBias: { const a_bias *a = (const void *)p; r_vkCmdSetDepthBias(cb, a->c, a->clamp, a->slope); lb_now = lb_prev; break; }
    case OP_vkCmdSetLineWidth: { float w; memcpy(&w, p, sizeof w); r_vkCmdSetLineWidth(cb, w); lb_now = lb_prev; break; }
#define DQ_RUN_U32(f, T) case OP_##f: { uint32_t v; memcpy(&v, p, 4); r_##f(cb, (T)v); lb_now = lb_prev; break; }
    DQ_U32(DQ_RUN_U32)
    case OP_vkCmdSetStencilOp: { const a_sop *a = (const void *)p; r_vkCmdSetStencilOp(cb, a->f, a->fail, a->pass, a->dfail, a->op); lb_now = lb_prev; break; }
    case OP_vkCmdSetVertexInputEXT: { const a_vi *a = (const void *)p; const VkVertexInputBindingDescription2EXT *b = (const void *)(p + sizeof *a);
        r_vkCmdSetVertexInputEXT(cb, a->nb, a->nb ? b : NULL, a->na, a->na ? (const VkVertexInputAttributeDescription2EXT *)(b + a->nb) : NULL); lb_now = lb_prev; break; }
    case OP_vkCmdDraw: { const a_draw *a = (const void *)p; r_vkCmdDraw(cb, a->a, a->b, a->c, a->d); break; }
    case OP_vkCmdDrawIndexed: { const a_draw *a = (const void *)p; r_vkCmdDrawIndexed(cb, a->a, a->b, a->c, a->e, a->f); break; }
    case OP_vkCmdPushConstants: { const a_push *a = (const void *)p; r_vkCmdPushConstants(cb, a->l, a->st, a->off, a->size, p + sizeof *a); lb_now = lb_prev; break; }
    case OP_vkCmdDrawIndirect: { const a_indirect *a = (const void *)p; r_vkCmdDrawIndirect(cb, a->b, a->off, a->n, a->stride); break; }
    case OP_vkCmdDrawIndexedIndirect: { const a_indirect *a = (const void *)p; r_vkCmdDrawIndexedIndirect(cb, a->b, a->off, a->n, a->stride); break; }
    case OP_vkCmdDispatch: { const a_draw *a = (const void *)p; r_vkCmdDispatch(cb, a->a, a->b, a->c); dom |= 4; break; }
    case OP_vkCmdDispatchIndirect: { const a_indirect *a = (const void *)p; r_vkCmdDispatchIndirect(cb, a->b, a->off); dom |= 4; break; }
    case OP_vkCmdResetQueryPool: { const a_qreset *a = (const void *)p; r_vkCmdResetQueryPool(cb, a->p, a->first, a->n); lb_now = lb_prev; break; }
    case OP_vkCmdBeginQuery: { const a_query *a = (const void *)p; r_vkCmdBeginQuery(cb, a->p, a->q, a->flags); break; }
    case OP_vkCmdEndQuery: { const a_query *a = (const void *)p; r_vkCmdEndQuery(cb, a->p, a->q); break; }
    case OP_vkCmdWriteTimestamp: { const a_ts *a = (const void *)p; r_vkCmdWriteTimestamp(cb, a->st, a->p, a->q); lb_now = lb_prev; break; }
    case OP_vkCmdBindTransformFeedbackBuffersEXT: { const a_xfb *a = (const void *)p; const VkBuffer *b = (const void *)(p + sizeof *a); const VkDeviceSize *o = (const void *)(b + a->n);
        r_vkCmdBindTransformFeedbackBuffersEXT(cb, a->first, a->n, b, o, a->has_sizes ? o + a->n : NULL); break; }
    case OP_vkCmdBeginTransformFeedbackEXT: case OP_vkCmdEndTransformFeedbackEXT: { const a_xfb *a = (const void *)p; const VkBuffer *b = (const void *)(p + sizeof *a);
        const VkDeviceSize *o = (const void *)(b + (a->has_bufs ? a->n : 0));
        (h->op == OP_vkCmdBeginTransformFeedbackEXT ? r_vkCmdBeginTransformFeedbackEXT : r_vkCmdEndTransformFeedbackEXT)(cb, a->first, a->n, a->has_bufs ? b : NULL, a->has_offs ? o : NULL); break; }
    case OP_DQCALL: { const a_call *a = (const void *)p; a->fn(cb, p + sizeof *a); dom = 15; break; }
    case OP_SHWRITE: dom |= 4; lb_now = lb_prev; break;
    case OP_vkCmdDrawIndirectCount: { const a_indcount *a = (const void *)p; r_vkCmdDrawIndirectCount(cb, a->b, a->off, a->cb, a->coff, a->max, a->stride); break; }
    case OP_vkCmdDrawIndexedIndirectCount: { const a_indcount *a = (const void *)p; r_vkCmdDrawIndexedIndirectCount(cb, a->b, a->off, a->cb, a->coff, a->max, a->stride); break; }
    case OP_vkCmdDrawIndirectByteCountEXT: { const a_bytecount *a = (const void *)p; r_vkCmdDrawIndirectByteCountEXT(cb, a->inst, a->first_inst, a->b, a->off, a->ctr_off, a->stride); break; }
    case OP_UPDDS: { const a_updds *a = (const void *)p; VkWriteDescriptorSet w[DS_MAX]; ds_unpack(p + sizeof *a, a->n, w); r_vkUpdateDescriptorSets(a->dev, a->n, w, 0, NULL); lb_now = lb_prev; break; }
    case OP_BEGINCB: begin_rec(cb, (const a_begincb *)(const void *)p); dom = 15; break;
    case OP_ENDCB: { VkResult r = r_vkEndCommandBuffer(cb); if (r < 0) cb_refused(cb, r, "vkEndCommandBuffer"); break; }
    case OP_SUBMIT: submit_rec(p); dom = 15; break;
    case OP_PRESENT: {
        const a_present *a = (const void *)p;
        vk_gate_wait_for(a->gate);
        VkPresentTimesInfoGOOGLE pti = {VK_STRUCTURE_TYPE_PRESENT_TIMES_INFO_GOOGLE, NULL, 1, &a->ptm};
        VkPresentInfoKHR pi = {VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, a->has_time ? &pti : NULL, a->wsem ? 1u : 0u, a->wsem ? &a->wsem : NULL, 1, &a->swap, &a->img, NULL};
        pthread_mutex_lock(&g_qmu);
        VkResult r = r_vkQueuePresentKHR(a->q, &pi);
        pthread_mutex_unlock(&g_qmu);
        if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR) atomic_store_explicit(&g_dq_present_err, (int)r, memory_order_release);
        dom = 15; break;
    }
    default: break;
    }
}
#undef lb_now
// DM_VK_DQ_RETIRE=1 publishes progress less often for short draw records.
// Never extend a batch past the acquired snapshot. Always release its tail,
// even a single record, before the recorder can sleep or signal a drain.
// Keep the cursor current on both sides of submits, command-buffer boundaries
// and wraps. Until the release, producers still treat the bytes as occupied.
static int g_retire;
static inline uint64_t retire_draws(uint64_t r, uint64_t pub) {
    while (r != pub) {
        const rec_hdr *h = (const rec_hdr *)(g_ring + r % RING);
        unsigned left = dq_batched(h->op) ? 32 : 1;
        for (;;) {
            run(h);
            r += h->size;
            if (r == pub || !--left) break;
            h = (const rec_hdr *)(g_ring + r % RING);
            if (!dq_batched(h->op)) break;
        }
        atomic_store_explicit(&g_reader.pos, r, memory_order_release);
    }
    return r;
}
static void *recorder_main(void *arg) {
    (void)arg; pthread_setname_np(pthread_self(), "vk record"); uint64_t r = 0;
    { void dm_perf_recorder_thread(void) __attribute__((weak)); if (dm_perf_recorder_thread) dm_perf_recorder_thread(); }   // with the replay thread on the fast cores (DM_PIN_REPLAY)
    if (!pthread_getcpuclockid(pthread_self(), &g_rec_clk)) atomic_store(&g_rec_clk_ok, 1);   // (vk_dq_report)
    for (;;) {
        uint64_t pub = atomic_load(&g_pub);
        if (r == pub) {
#if defined(__aarch64__)
            for (int i = 0; i < 2000 && (pub = atomic_load(&g_pub)) == r; i++) __asm__ __volatile__("yield");   // a few microseconds without the kernel: the next batch, or a submission's end
#else
            for (int i = 0; i < 200 && (pub = atomic_load(&g_pub)) == r; i++) sched_yield();
#endif
            if (pub == r) {
                pthread_mutex_lock(&g_mu);
                if (atomic_load(&g_draining)) pthread_cond_broadcast(&g_dcv);
                atomic_store(&g_sleeping, 1);
                while ((pub = atomic_load(&g_pub)) == r) pthread_cond_wait(&g_cv, &g_mu);
                atomic_store(&g_sleeping, 0); pthread_mutex_unlock(&g_mu);
            }
        }
        if (g_retire) r = retire_draws(r, pub);
        else while (r != pub) { const rec_hdr *h = (const rec_hdr *)(g_ring + r % RING); run(h); r += h->size; atomic_store_explicit(&g_reader.pos, r, memory_order_release); }
        if (atomic_load(&g_draining)) { pthread_mutex_lock(&g_mu); pthread_cond_broadcast(&g_dcv); pthread_mutex_unlock(&g_mu); }
    }
    return NULL;
}

static int dq_batched(uint32_t op) {
    switch (op) {
    case OP_vkCmdBindPipeline: case OP_vkCmdBindDescriptorSets: case OP_vkCmdBindVertexBuffers: case OP_vkCmdBindIndexBuffer: case OP_vkCmdSetViewport: case OP_vkCmdSetScissor:
    case OP_vkCmdSetBlendConstants: case OP_vkCmdSetStencilReference: case OP_vkCmdSetStencilCompareMask: case OP_vkCmdSetStencilWriteMask: case OP_vkCmdSetDepthBias:
    case OP_vkCmdSetLineWidth: case OP_vkCmdDraw: case OP_vkCmdPushConstants: case OP_vkCmdDrawIndexed: case OP_UPDDS: case OP_DQCALL: return 1;
    default: return op >= OP_vkCmdSetCullMode && op <= OP_vkCmdSetVertexInputEXT;   // the dynamic state of pipelines linked from parts
    }
}
// ---- the wrappers (the producer) ----
#define DIRECT(f, ...) do { vk_dq_drain(); g_dq_direct++; r_##f(__VA_ARGS__); } while (0)
#define BEGIN(op, T, extra) uint8_t *base_ = rec_begin(op, cb, sizeof(T) + (extra)); if (!base_) goto direct; T *a = (T *)base_; uint8_t *at_ = base_ + sizeof(T)
// A driver's own command (nx2android's Turnip: tu_x_fwmesh_draw) queued in order with the rest: fn(cb, a copy of the n bytes at arg). Made directly without the recorder
// Recorder callbacks must use the unswapped entry points. Calling a wrapper
// here would enqueue new work behind the draw being decoded.
void vk_dq_raw_vertex(VkCommandBuffer cb, uint32_t binding, VkBuffer buffer, VkDeviceSize offset) {
    r_vkCmdBindVertexBuffers(cb, binding, 1, &buffer, &offset);
}
void vk_dq_raw_indexed_indirect(VkCommandBuffer cb, VkBuffer ib, VkDeviceSize io, VkIndexType type,
                                VkBuffer buffer, VkDeviceSize offset) {
    if (ib) r_vkCmdBindIndexBuffer(cb, ib, io, type);
    r_vkCmdDrawIndexedIndirect(cb, buffer, offset, 1, sizeof(VkDrawIndexedIndirectCommand));
}
void vk_dq_call(VkCommandBuffer cb, void (*fn)(VkCommandBuffer, const void *), const void *arg, uint32_t n) {
    if (!g_dq_swapped) { fn(cb, arg); return; }
    { BEGIN(OP_DQCALL, a_call, n); a->fn = fn; a->n = n; put(&at_, arg, n); rec_end(base_); return; } direct: vk_dq_drain(); g_dq_direct++; fn(cb, arg); }
// Encode directly in an unpublished record. The writer is a bounded memory
// copy only: rec_begin holds the producer lock until rec_end. Returning 0
// leaves the caller responsible for the original full call (and any drain).
int vk_dq_pack_call(VkCommandBuffer cb, void (*fn)(VkCommandBuffer, const void *),
                    void (*write_arg)(void *, const void *), const void *arg, uint32_t n) {
    if (!g_dq_swapped) return 0;
    uint8_t *base = rec_begin(OP_DQCALL, cb, sizeof(a_call) + (size_t)n);
    if (!base) return 0;
    a_call *a = (a_call *)base;
    a->fn = fn;
    a->n = n;
    write_arg(base + sizeof *a, arg);
    rec_end(base);
    return 1;
}
static VKAPI_ATTR void VKAPI_CALL w_vkCmdPipelineBarrier(VkCommandBuffer cb, VkPipelineStageFlags src, VkPipelineStageFlags dst, VkDependencyFlags dep, uint32_t nm, const VkMemoryBarrier *m,
                                                         uint32_t nb, const VkBufferMemoryBarrier *b, uint32_t ni, const VkImageMemoryBarrier *im) {
    for (uint32_t i = 0; i < nm; i++) if (m[i].pNext) goto direct;
    for (uint32_t i = 0; i < nb; i++) if (b[i].pNext) goto direct;
    for (uint32_t i = 0; i < ni; i++) if (im[i].pNext) goto direct;
    // An identical list in one call describes the same dependency once.
    // Keep distinct masks separate and never combine image layout transitions.
    if (nm > 1 && !nb && !ni) {
        uint32_t i = 1;
        while (i < nm && m[i].srcAccessMask == m[0].srcAccessMask &&
               m[i].dstAccessMask == m[0].dstAccessMask) ++i;
        if (i == nm) nm = 1;
    }
    { BEGIN(OP_vkCmdPipelineBarrier, a_barrier, ARR(VkMemoryBarrier, m, nm) + ARR(VkBufferMemoryBarrier, b, nb) + ARR(VkImageMemoryBarrier, im, ni));
      *a = (a_barrier){src, dst, dep, m ? nm : 0, b ? nb : 0, im ? ni : 0}; put(&at_, m, ARR(VkMemoryBarrier, m, nm)); put(&at_, b, ARR(VkBufferMemoryBarrier, b, nb)); put(&at_, im, ARR(VkImageMemoryBarrier, im, ni));
      rec_end(base_); return; }
direct: DIRECT(vkCmdPipelineBarrier, cb, src, dst, dep, nm, m, nb, b, ni, im);
}
#define W_REGIONS(f, OP, T, R, sig, init, call) \
    static VKAPI_ATTR void VKAPI_CALL w_##f sig { { BEGIN(OP, T, ARR(R, rg, n)); *a = init; put(&at_, rg, ARR(R, rg, n)); rec_end(base_); return; } direct: DIRECT call; }
W_REGIONS(vkCmdCopyBuffer, OP_vkCmdCopyBuffer, a_copybuf, VkBufferCopy, (VkCommandBuffer cb, VkBuffer s, VkBuffer d, uint32_t n, const VkBufferCopy *rg), ((a_copybuf){s, d, n}), (vkCmdCopyBuffer, cb, s, d, n, rg))
W_REGIONS(vkCmdCopyBufferToImage, OP_vkCmdCopyBufferToImage, a_b2i, VkBufferImageCopy, (VkCommandBuffer cb, VkBuffer b, VkImage i, VkImageLayout l, uint32_t n, const VkBufferImageCopy *rg),
          ((a_b2i){b, i, l, n}), (vkCmdCopyBufferToImage, cb, b, i, l, n, rg))
W_REGIONS(vkCmdCopyImageToBuffer, OP_vkCmdCopyImageToBuffer, a_i2b, VkBufferImageCopy, (VkCommandBuffer cb, VkImage i, VkImageLayout l, VkBuffer b, uint32_t n, const VkBufferImageCopy *rg),
          ((a_i2b){i, l, b, n}), (vkCmdCopyImageToBuffer, cb, i, l, b, n, rg))
W_REGIONS(vkCmdCopyImage, OP_vkCmdCopyImage, a_img2, VkImageCopy, (VkCommandBuffer cb, VkImage si, VkImageLayout sl, VkImage di, VkImageLayout dl, uint32_t n, const VkImageCopy *rg),
          ((a_img2){si, sl, di, dl, n, VK_FILTER_NEAREST}), (vkCmdCopyImage, cb, si, sl, di, dl, n, rg))
W_REGIONS(vkCmdBlitImage, OP_vkCmdBlitImage, a_img2, VkImageBlit, (VkCommandBuffer cb, VkImage si, VkImageLayout sl, VkImage di, VkImageLayout dl, uint32_t n, const VkImageBlit *rg, VkFilter f),
          ((a_img2){si, sl, di, dl, n, f}), (vkCmdBlitImage, cb, si, sl, di, dl, n, rg, f))
W_REGIONS(vkCmdResolveImage, OP_vkCmdResolveImage, a_img2, VkImageResolve, (VkCommandBuffer cb, VkImage si, VkImageLayout sl, VkImage di, VkImageLayout dl, uint32_t n, const VkImageResolve *rg),
          ((a_img2){si, sl, di, dl, n, VK_FILTER_NEAREST}), (vkCmdResolveImage, cb, si, sl, di, dl, n, rg))
W_REGIONS(vkCmdSetViewport, OP_vkCmdSetViewport, a_range, VkViewport, (VkCommandBuffer cb, uint32_t first, uint32_t n, const VkViewport *rg), ((a_range){first, n}), (vkCmdSetViewport, cb, first, n, rg))
W_REGIONS(vkCmdSetScissor, OP_vkCmdSetScissor, a_range, VkRect2D, (VkCommandBuffer cb, uint32_t first, uint32_t n, const VkRect2D *rg), ((a_range){first, n}), (vkCmdSetScissor, cb, first, n, rg))
static VKAPI_ATTR void VKAPI_CALL w_vkCmdFillBuffer(VkCommandBuffer cb, VkBuffer b, VkDeviceSize off, VkDeviceSize size, uint32_t data) {
    { BEGIN(OP_vkCmdFillBuffer, a_fill, 0); *a = (a_fill){b, off, size, data}; (void)at_; rec_end(base_); return; } direct: DIRECT(vkCmdFillBuffer, cb, b, off, size, data); }
static VKAPI_ATTR void VKAPI_CALL w_vkCmdUpdateBuffer(VkCommandBuffer cb, VkBuffer b, VkDeviceSize off, VkDeviceSize size, const void *data) {
    { BEGIN(OP_vkCmdUpdateBuffer, a_upd, (size_t)size); *a = (a_upd){b, off, size}; put(&at_, data, (size_t)size); rec_end(base_); return; } direct: DIRECT(vkCmdUpdateBuffer, cb, b, off, size, data); }
static VKAPI_ATTR void VKAPI_CALL w_vkCmdClearColorImage(VkCommandBuffer cb, VkImage i, VkImageLayout l, const VkClearColorValue *c, uint32_t n, const VkImageSubresourceRange *rg) {
    { BEGIN(OP_vkCmdClearColorImage, a_clrimg, ARR(VkImageSubresourceRange, rg, n)); memset(a, 0, sizeof *a); a->i = i; a->l = l; a->c = *c; a->n = n; put(&at_, rg, ARR(VkImageSubresourceRange, rg, n)); rec_end(base_); return; }
    direct: DIRECT(vkCmdClearColorImage, cb, i, l, c, n, rg); }
static VKAPI_ATTR void VKAPI_CALL w_vkCmdClearDepthStencilImage(VkCommandBuffer cb, VkImage i, VkImageLayout l, const VkClearDepthStencilValue *ds, uint32_t n, const VkImageSubresourceRange *rg) {
    { BEGIN(OP_vkCmdClearDepthStencilImage, a_clrimg, ARR(VkImageSubresourceRange, rg, n)); memset(a, 0, sizeof *a); a->i = i; a->l = l; a->ds = *ds; a->n = n; put(&at_, rg, ARR(VkImageSubresourceRange, rg, n)); rec_end(base_); return; }
    direct: DIRECT(vkCmdClearDepthStencilImage, cb, i, l, ds, n, rg); }
static VKAPI_ATTR void VKAPI_CALL w_vkCmdClearAttachments(VkCommandBuffer cb, uint32_t na, const VkClearAttachment *at, uint32_t nr, const VkClearRect *rc) {
    { BEGIN(OP_vkCmdClearAttachments, a_clratt, ARR(VkClearAttachment, at, na) + ARR(VkClearRect, rc, nr)); *a = (a_clratt){na, nr};
      put(&at_, at, ARR(VkClearAttachment, at, na)); put(&at_, rc, ARR(VkClearRect, rc, nr)); rec_end(base_); return; }
    direct: DIRECT(vkCmdClearAttachments, cb, na, at, nr, rc); }
static VKAPI_ATTR void VKAPI_CALL w_vkCmdBeginRenderPass(VkCommandBuffer cb, const VkRenderPassBeginInfo *bi, VkSubpassContents c) {
    const VkRenderPassAttachmentBeginInfo *ab = NULL;
    if (bi->pNext) { const VkBaseInStructure *x = bi->pNext; if (x->sType != VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO || x->pNext) goto direct; ab = (const void *)x; }
    { size_t nc = ARR(VkClearValue, bi->pClearValues, bi->clearValueCount), nv = ab ? ARR(VkImageView, ab->pAttachments, ab->attachmentCount) : 0;
      BEGIN(OP_vkCmdBeginRenderPass, a_rpbegin, nc + nv); memset(a, 0, sizeof *a); a->bi = *bi; a->c = c;
      if (!bi->pClearValues) a->bi.clearValueCount = 0;
      if (ab) { a->ab = *ab; a->has_ab = 1; }
      put(&at_, bi->pClearValues, nc); put(&at_, ab ? ab->pAttachments : NULL, nv); rec_end(base_); return; }
direct: DIRECT(vkCmdBeginRenderPass, cb, bi, c);
}
static VKAPI_ATTR void VKAPI_CALL w_vkCmdBeginRendering(VkCommandBuffer cb, const VkRenderingInfo *ri) {
    if (ri->pNext || (ri->pDepthAttachment && ri->pDepthAttachment->pNext) || (ri->pStencilAttachment && ri->pStencilAttachment->pNext)) goto direct;
    for (uint32_t i = 0; i < ri->colorAttachmentCount; i++) if (ri->pColorAttachments[i].pNext) goto direct;
    { BEGIN(OP_vkCmdBeginRendering, a_rbegin, ARR(VkRenderingAttachmentInfo, ri->pColorAttachments, ri->colorAttachmentCount)); memset(a, 0, sizeof *a); a->ri = *ri;
      if (!ri->pColorAttachments) a->ri.colorAttachmentCount = 0;
      if (ri->pDepthAttachment) { a->d = *ri->pDepthAttachment; a->has_d = 1; }
      if (ri->pStencilAttachment) { a->s = *ri->pStencilAttachment; a->has_s = 1; }
      put(&at_, ri->pColorAttachments, ARR(VkRenderingAttachmentInfo, ri->pColorAttachments, ri->colorAttachmentCount)); rec_end(base_); return; }
direct: DIRECT(vkCmdBeginRendering, cb, ri);
}
#define W_NOARG(f) static VKAPI_ATTR void VKAPI_CALL w_##f(VkCommandBuffer cb) { void *a = rec_begin(OP_##f, cb, 0); if (!a) { DIRECT(f, cb); return; } rec_end(a); }
W_NOARG(vkCmdEndRenderPass) W_NOARG(vkCmdEndRendering)
static VKAPI_ATTR void VKAPI_CALL w_vkCmdBindPipeline(VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipeline pl) {
    { BEGIN(OP_vkCmdBindPipeline, a_bindpipe, 0); *a = (a_bindpipe){bp, pl}; (void)at_; rec_end(base_); return; } direct: DIRECT(vkCmdBindPipeline, cb, bp, pl); }
static VKAPI_ATTR void VKAPI_CALL w_vkCmdBindDescriptorSets(VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipelineLayout l, uint32_t first, uint32_t n, const VkDescriptorSet *s, uint32_t nd, const uint32_t *d) {
    { BEGIN(OP_vkCmdBindDescriptorSets, a_sets, ARR(VkDescriptorSet, s, n) + ARR(uint32_t, d, nd)); *a = (a_sets){bp, l, first, n, d ? nd : 0};
      put(&at_, s, ARR(VkDescriptorSet, s, n)); put(&at_, d, ARR(uint32_t, d, nd)); rec_end(base_); return; }
    direct: DIRECT(vkCmdBindDescriptorSets, cb, bp, l, first, n, s, nd, d); }
static VKAPI_ATTR void VKAPI_CALL w_vkCmdBindVertexBuffers(VkCommandBuffer cb, uint32_t first, uint32_t n, const VkBuffer *b, const VkDeviceSize *o) {
    { BEGIN(OP_vkCmdBindVertexBuffers, a_range, ARR(VkBuffer, b, n) + ARR(VkDeviceSize, o, n)); *a = (a_range){first, n}; put(&at_, b, ARR(VkBuffer, b, n)); put(&at_, o, ARR(VkDeviceSize, o, n)); rec_end(base_); return; }
    direct: DIRECT(vkCmdBindVertexBuffers, cb, first, n, b, o); }
static VKAPI_ATTR void VKAPI_CALL w_vkCmdBindIndexBuffer(VkCommandBuffer cb, VkBuffer b, VkDeviceSize off, VkIndexType t) {
    { BEGIN(OP_vkCmdBindIndexBuffer, a_index, 0); *a = (a_index){b, off, t}; (void)at_; rec_end(base_); return; } direct: DIRECT(vkCmdBindIndexBuffer, cb, b, off, t); }
static VKAPI_ATTR void VKAPI_CALL w_vkCmdSetBlendConstants(VkCommandBuffer cb, const float c[4]) {
    { BEGIN(OP_vkCmdSetBlendConstants, a_blend, 0); memcpy(a->c, c, sizeof a->c); (void)at_; rec_end(base_); return; } direct: DIRECT(vkCmdSetBlendConstants, cb, c); }
#define W_STENCIL(f) static VKAPI_ATTR void VKAPI_CALL w_##f(VkCommandBuffer cb, VkStencilFaceFlags fl, uint32_t v) { \
    { BEGIN(OP_##f, a_stencil, 0); *a = (a_stencil){fl, v}; (void)at_; rec_end(base_); return; } direct: DIRECT(f, cb, fl, v); }
W_STENCIL(vkCmdSetStencilReference) W_STENCIL(vkCmdSetStencilCompareMask) W_STENCIL(vkCmdSetStencilWriteMask)
#define W_U32(f, T) static VKAPI_ATTR void VKAPI_CALL w_##f(VkCommandBuffer cb, T v) { \
    { BEGIN(OP_##f, uint32_t, 0); *a = (uint32_t)v; (void)at_; rec_end(base_); return; } direct: DIRECT(f, cb, v); }
DQ_U32(W_U32)
static VKAPI_ATTR void VKAPI_CALL w_vkCmdSetStencilOp(VkCommandBuffer cb, VkStencilFaceFlags f, VkStencilOp fail, VkStencilOp pass, VkStencilOp dfail, VkCompareOp op) {
    { BEGIN(OP_vkCmdSetStencilOp, a_sop, 0); *a = (a_sop){f, fail, pass, dfail, op}; (void)at_; rec_end(base_); return; } direct: DIRECT(vkCmdSetStencilOp, cb, f, fail, pass, dfail, op); }
static VKAPI_ATTR void VKAPI_CALL w_vkCmdSetVertexInputEXT(VkCommandBuffer cb, uint32_t nb, const VkVertexInputBindingDescription2EXT *b, uint32_t na, const VkVertexInputAttributeDescription2EXT *ad) {
    for (uint32_t i = 0; i < nb; i++) if (b[i].pNext) goto direct;
    for (uint32_t i = 0; i < na; i++) if (ad[i].pNext) goto direct;
    { BEGIN(OP_vkCmdSetVertexInputEXT, a_vi, ARR(VkVertexInputBindingDescription2EXT, b, nb) + ARR(VkVertexInputAttributeDescription2EXT, ad, na)); *a = (a_vi){b ? nb : 0, ad ? na : 0};
      put(&at_, b, ARR(VkVertexInputBindingDescription2EXT, b, nb)); put(&at_, ad, ARR(VkVertexInputAttributeDescription2EXT, ad, na)); rec_end(base_); return; }
direct: DIRECT(vkCmdSetVertexInputEXT, cb, nb, b, na, ad);
}
static VKAPI_ATTR void VKAPI_CALL w_vkCmdSetDepthBias(VkCommandBuffer cb, float c, float clamp, float slope) {
    { BEGIN(OP_vkCmdSetDepthBias, a_bias, 0); *a = (a_bias){c, clamp, slope}; (void)at_; rec_end(base_); return; } direct: DIRECT(vkCmdSetDepthBias, cb, c, clamp, slope); }
static VKAPI_ATTR void VKAPI_CALL w_vkCmdSetLineWidth(VkCommandBuffer cb, float w) {
    { BEGIN(OP_vkCmdSetLineWidth, float, 0); *a = w; (void)at_; rec_end(base_); return; } direct: DIRECT(vkCmdSetLineWidth, cb, w); }
static VKAPI_ATTR void VKAPI_CALL w_vkCmdDraw(VkCommandBuffer cb, uint32_t vc, uint32_t ic, uint32_t fv, uint32_t fi) {
    { BEGIN(OP_vkCmdDraw, a_draw, 0); *a = (a_draw){vc, ic, fv, fi, 0, 0}; (void)at_; rec_end(base_); return; } direct: DIRECT(vkCmdDraw, cb, vc, ic, fv, fi); }
static VKAPI_ATTR void VKAPI_CALL w_vkCmdDrawIndexed(VkCommandBuffer cb, uint32_t ic, uint32_t n, uint32_t fi, int32_t vo, uint32_t fin) {
    { BEGIN(OP_vkCmdDrawIndexed, a_draw, 0); *a = (a_draw){ic, n, fi, 0, vo, fin}; (void)at_; rec_end(base_); return; } direct: DIRECT(vkCmdDrawIndexed, cb, ic, n, fi, vo, fin); }
static VKAPI_ATTR void VKAPI_CALL w_vkCmdPushConstants(VkCommandBuffer cb, VkPipelineLayout l, VkShaderStageFlags st, uint32_t off, uint32_t size, const void *v) {
    { BEGIN(OP_vkCmdPushConstants, a_push, size); *a = (a_push){l, st, off, size}; put(&at_, v, size); rec_end(base_); return; } direct: DIRECT(vkCmdPushConstants, cb, l, st, off, size, v); }
#define W_INDIRECT(f) static VKAPI_ATTR void VKAPI_CALL w_##f(VkCommandBuffer cb, VkBuffer b, VkDeviceSize off, uint32_t n, uint32_t stride) { \
    { BEGIN(OP_##f, a_indirect, 0); *a = (a_indirect){b, off, n, stride}; (void)at_; rec_end(base_); return; } direct: DIRECT(f, cb, b, off, n, stride); }
W_INDIRECT(vkCmdDrawIndirect) W_INDIRECT(vkCmdDrawIndexedIndirect)
#define W_INDCOUNT(f) static VKAPI_ATTR void VKAPI_CALL w_##f(VkCommandBuffer cb, VkBuffer b, VkDeviceSize off, VkBuffer c, VkDeviceSize coff, uint32_t max, uint32_t stride) { \
    { BEGIN(OP_##f, a_indcount, 0); *a = (a_indcount){b, off, c, coff, max, stride}; (void)at_; rec_end(base_); return; } direct: DIRECT(f, cb, b, off, c, coff, max, stride); }
W_INDCOUNT(vkCmdDrawIndirectCount) W_INDCOUNT(vkCmdDrawIndexedIndirectCount)
static VKAPI_ATTR void VKAPI_CALL w_vkCmdDispatch(VkCommandBuffer cb, uint32_t x, uint32_t y, uint32_t z) {
    { BEGIN(OP_vkCmdDispatch, a_draw, 0); *a = (a_draw){x, y, z, 0, 0, 0}; (void)at_; rec_end(base_); return; } direct: DIRECT(vkCmdDispatch, cb, x, y, z); }
static VKAPI_ATTR void VKAPI_CALL w_vkCmdDispatchIndirect(VkCommandBuffer cb, VkBuffer b, VkDeviceSize off) {
    { BEGIN(OP_vkCmdDispatchIndirect, a_indirect, 0); *a = (a_indirect){b, off, 0, 0}; (void)at_; rec_end(base_); return; } direct: DIRECT(vkCmdDispatchIndirect, cb, b, off); }
static VKAPI_ATTR void VKAPI_CALL w_vkCmdResetQueryPool(VkCommandBuffer cb, VkQueryPool p, uint32_t first, uint32_t n) {
    { BEGIN(OP_vkCmdResetQueryPool, a_qreset, 0); *a = (a_qreset){p, first, n}; (void)at_; rec_end(base_); return; } direct: DIRECT(vkCmdResetQueryPool, cb, p, first, n); }
static VKAPI_ATTR void VKAPI_CALL w_vkCmdBeginQuery(VkCommandBuffer cb, VkQueryPool p, uint32_t q, VkQueryControlFlags flags) {
    { BEGIN(OP_vkCmdBeginQuery, a_query, 0); *a = (a_query){p, q, flags}; (void)at_; rec_end(base_); return; } direct: DIRECT(vkCmdBeginQuery, cb, p, q, flags); }
static VKAPI_ATTR void VKAPI_CALL w_vkCmdEndQuery(VkCommandBuffer cb, VkQueryPool p, uint32_t q) {
    { BEGIN(OP_vkCmdEndQuery, a_query, 0); *a = (a_query){p, q, 0}; (void)at_; rec_end(base_); return; } direct: DIRECT(vkCmdEndQuery, cb, p, q); }
static VKAPI_ATTR void VKAPI_CALL w_vkCmdWriteTimestamp(VkCommandBuffer cb, VkPipelineStageFlagBits st, VkQueryPool p, uint32_t q) {
    { BEGIN(OP_vkCmdWriteTimestamp, a_ts, 0); *a = (a_ts){st, p, q}; (void)at_; rec_end(base_); return; } direct: DIRECT(vkCmdWriteTimestamp, cb, st, p, q); }
static VKAPI_ATTR void VKAPI_CALL w_vkCmdBindTransformFeedbackBuffersEXT(VkCommandBuffer cb, uint32_t first, uint32_t n, const VkBuffer *b, const VkDeviceSize *o, const VkDeviceSize *sz) {
    { BEGIN(OP_vkCmdBindTransformFeedbackBuffersEXT, a_xfb, ARR(VkBuffer, b, n) + ARR(VkDeviceSize, o, n) + ARR(VkDeviceSize, sz, n)); *a = (a_xfb){first, n, sz != NULL, 1, 1};
      put(&at_, b, ARR(VkBuffer, b, n)); put(&at_, o, ARR(VkDeviceSize, o, n)); put(&at_, sz, ARR(VkDeviceSize, sz, n)); rec_end(base_); return; }
    direct: DIRECT(vkCmdBindTransformFeedbackBuffersEXT, cb, first, n, b, o, sz); }
#define W_XFB(f) static VKAPI_ATTR void VKAPI_CALL w_##f(VkCommandBuffer cb, uint32_t first, uint32_t n, const VkBuffer *b, const VkDeviceSize *o) { \
    { BEGIN(OP_##f, a_xfb, ARR(VkBuffer, b, n) + ARR(VkDeviceSize, o, n)); *a = (a_xfb){first, n, 0, b != NULL, o != NULL}; \
      put(&at_, b, ARR(VkBuffer, b, n)); put(&at_, o, ARR(VkDeviceSize, o, n)); rec_end(base_); return; } direct: DIRECT(f, cb, first, n, b, o); }
W_XFB(vkCmdBeginTransformFeedbackEXT) W_XFB(vkCmdEndTransformFeedbackEXT)
static VKAPI_ATTR void VKAPI_CALL w_vkCmdDrawIndirectByteCountEXT(VkCommandBuffer cb, uint32_t inst, uint32_t first_inst, VkBuffer b, VkDeviceSize off, uint32_t ctr_off, uint32_t stride) {
    { BEGIN(OP_vkCmdDrawIndirectByteCountEXT, a_bytecount, 0); *a = (a_bytecount){inst, first_inst, b, off, ctr_off, stride}; (void)at_; rec_end(base_); return; }
    direct: DIRECT(vkCmdDrawIndirectByteCountEXT, cb, inst, first_inst, b, off, ctr_off, stride); }

// the calls that own command pools or the queue: after every queued call is made; with DM_VK_MT_REPLAY=2 a begin, an end and a submission are records themselves
static VKAPI_ATTR VkResult VKAPI_CALL w_vkBeginCommandBuffer(VkCommandBuffer cb, const VkCommandBufferBeginInfo *bi) {
    if (g_mode >= 2 && !bi->pNext && !bi->pInheritanceInfo) { a_begincb *a = rec_begin(OP_BEGINCB, cb, sizeof *a); if (a) { a->flags = bi->flags; rec_end(a); return VK_SUCCESS; } }
    vk_dq_drain();
    if (g_mode >= 2) { pthread_mutex_lock(&g_qmu); failed_take(cb); pthread_mutex_unlock(&g_qmu); }
    return r_vkBeginCommandBuffer(cb, bi);
}
static VKAPI_ATTR VkResult VKAPI_CALL w_vkEndCommandBuffer(VkCommandBuffer cb) {
    if (g_mode >= 2) { void *a = rec_begin(OP_ENDCB, cb, 0); if (a) { rec_end(a); return VK_SUCCESS; } }
    vk_dq_drain(); return r_vkEndCommandBuffer(cb);
}
static VKAPI_ATTR VkResult VKAPI_CALL w_vkAllocateCommandBuffers(VkDevice d, const VkCommandBufferAllocateInfo *ai, VkCommandBuffer *cb) { vk_dq_drain(); return r_vkAllocateCommandBuffers(d, ai, cb); }
static VKAPI_ATTR VkResult VKAPI_CALL w_vkResetCommandPool(VkDevice d, VkCommandPool p, VkCommandPoolResetFlags f) { vk_dq_drain(); return r_vkResetCommandPool(d, p, f); }
static VKAPI_ATTR VkResult VKAPI_CALL w_vkQueueSubmit(VkQueue q, uint32_t n, const VkSubmitInfo *si, VkFence f) {
    if (g_mode < 2) { vk_dq_drain(); return r_vkQueueSubmit(q, n, si, f); }
    size_t b = n && n <= SUB_MAX ? sizeof(a_submit) : 0;
    for (uint32_t i = 0; b && i < n; i++) { size_t s = sub_size(&si[i]); b = s ? b + s : 0; }
    a_submit *a = b ? rec_begin(OP_SUBMIT, VK_NULL_HANDLE, b) : NULL;
    uint64_t gate = atomic_load_explicit(&g_gate_armed, memory_order_acquire);
    if (!a) { vk_dq_drain(); vk_gate_wait_for(gate); g_dq_direct++; return submit_now(q, n, si, f); }
    *a = (a_submit){q, f, n, (uint32_t)b, gate}; uint8_t *at = (uint8_t *)(a + 1);
    for (uint32_t i = 0; i < n; i++) { const VkSubmitInfo *x = &si[i]; const VkTimelineSemaphoreSubmitInfo *t = x->pNext;
        a_subinfo *h = (a_subinfo *)(void *)at; at += sizeof *h;
        *h = (a_subinfo){x->waitSemaphoreCount, x->commandBufferCount, x->signalSemaphoreCount, t != NULL, t ? t->waitSemaphoreValueCount : 0, t ? t->signalSemaphoreValueCount : 0};
        put(&at, x->pWaitSemaphores, 8u * h->nw); put(&at, x->pCommandBuffers, 8u * h->ncb); put(&at, x->pSignalSemaphores, 8u * h->ns);
        put(&at, t ? t->pWaitSemaphoreValues : NULL, 8u * h->ntw); put(&at, t ? t->pSignalSemaphoreValues : NULL, 8u * h->nts);
        put(&at, x->pWaitDstStageMask, 4u * h->nw); at += (8 - 4u * h->nw % 8) % 8; }
    g_dq_subs++; rec_end(a); return VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL w_vkQueuePresentKHR(VkQueue q, const VkPresentInfoKHR *pi) {
    static int qpres = -1;
    if (qpres < 0) { const char *e = getenv("DM_VK_DQ_PRESENT"); qpres = !(e && !atoi(e)); }
    uint64_t gate = atomic_load_explicit(&g_gate_armed, memory_order_acquire);
    if (qpres && g_mode >= 2 && pi && pi->swapchainCount == 1 && pi->waitSemaphoreCount <= 1 && !pi->pResults) {
        int has_time = 0; VkPresentTimeGOOGLE ptm = {0, 0};
        if (!pi->pNext) {
            has_time = 0;
        } else if (((const VkBaseInStructure *)pi->pNext)->sType == VK_STRUCTURE_TYPE_PRESENT_TIMES_INFO_GOOGLE &&
                   !((const VkBaseInStructure *)pi->pNext)->pNext) {
            const VkPresentTimesInfoGOOGLE *pti = (const VkPresentTimesInfoGOOGLE *)pi->pNext;
            if (pti->swapchainCount == 1 && pti->pTimes) { has_time = 1; ptm = pti->pTimes[0]; }
            else goto sync_present;
        } else goto sync_present;
        a_present *a = rec_begin(OP_PRESENT, VK_NULL_HANDLE, sizeof *a);
        if (a) {
            *a = (a_present){q, pi->waitSemaphoreCount ? pi->pWaitSemaphores[0] : VK_NULL_HANDLE, pi->pSwapchains[0], pi->pImageIndices[0], (uint32_t)has_time, gate, ptm};
            rec_end(a);
            int err = atomic_exchange_explicit(&g_dq_present_err, 0, memory_order_acq_rel);
            return err ? (VkResult)err : VK_SUCCESS;
        }
    }
sync_present:
    vk_dq_drain(); if (g_mode < 2) return r_vkQueuePresentKHR(q, pi);
    vk_gate_wait_for(gate);
    pthread_mutex_lock(&g_qmu); VkResult r = r_vkQueuePresentKHR(q, pi); pthread_mutex_unlock(&g_qmu); return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL w_vkQueueWaitIdle(VkQueue q) {
    uint64_t gate = atomic_load_explicit(&g_gate_armed, memory_order_acquire);
    vk_dq_drain(); if (g_mode < 2) return r_vkQueueWaitIdle(q);
    vk_gate_wait_for(gate);
    pthread_mutex_lock(&g_qmu); VkResult r = r_vkQueueWaitIdle(q); pthread_mutex_unlock(&g_qmu); return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL w_vkDeviceWaitIdle(VkDevice d) {
    uint64_t gate = atomic_load_explicit(&g_gate_armed, memory_order_acquire);
    vk_dq_drain(); if (g_mode < 2) return r_vkDeviceWaitIdle(d);
    vk_gate_wait_for(gate);
    pthread_mutex_lock(&g_qmu); VkResult r = r_vkDeviceWaitIdle(d); pthread_mutex_unlock(&g_qmu); return r;
}
static VKAPI_ATTR void VKAPI_CALL w_vkUpdateDescriptorSets(VkDevice d, uint32_t nw, const VkWriteDescriptorSet *w, uint32_t nc, const VkCopyDescriptorSet *c) {
    size_t b = nc ? 0 : ds_size(nw, w);
    a_updds *a = b ? rec_begin(OP_UPDDS, VK_NULL_HANDLE, sizeof *a + b) : NULL;
    if (!a) { if (nw || nc) { vk_dq_drain(); g_dq_desc_direct++; r_vkUpdateDescriptorSets(d, nw, w, nc, c); } return; }
    *a = (a_updds){d, nw, 0}; ds_pack((uint8_t *)(a + 1), nw, w); g_dq_desc++; rec_end(a);
}

// Writes and copies into sets no queued command names and no queued write touches (the pool tables' ring set the replay just picked: its last submission is done and every
// write of it is made here; gfx_vk_exec.c tbl_ring): made at once on the calling thread. Through the queue, a call of more than DS_MAX writes (every ring patch: a write an
// entry) waited for the recorder to make everything queued first (vk_dq_drain): 1.6 s of the replay thread in a 72 s Kokiri walk on the Odin 3, much of it in the
// frames the recorder was already behind (2026-11-28). DM_VK_DQ_UNBOUND=0 (start-up): through the queue as before. Vulkan synchronizes descriptor writes per set
static int g_unbound = -1; static uint64_t g_dq_unbound;
void vk_dq_update_unbound(VkDevice d, uint32_t nw, const VkWriteDescriptorSet *w, uint32_t nc, const VkCopyDescriptorSet *c) {
    if (g_unbound < 0) { const char *e = getenv("DM_VK_DQ_UNBOUND"); g_unbound = !(e && *e == '0'); }
    if (!g_on || g_mode < 2 || !g_unbound || !r_vkUpdateDescriptorSets) { vkUpdateDescriptorSets(d, nw, w, nc, c); return; }
    g_dq_unbound++; r_vkUpdateDescriptorSets(d, nw, w, nc, c);
}

// The replay thread's and the recorder's CPU time a frame, beside the replay's line (gfx_vk_present.c, every 600 presents), and what went through the queue
static uint64_t clk_ns(clockid_t c) { struct timespec t; return clock_gettime(c, &t) ? 0 : (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec; }
void vk_dq_replay_thread(void) {   // gfx_vk_exec.c mtl_exec: the thread replaying now
    pthread_t t = pthread_self(); if (atomic_load_explicit(&g_rep_clk_ok, memory_order_acquire) && pthread_equal(t, g_rep_thr)) return;
    clockid_t c; if (pthread_getcpuclockid(t, &c)) return;
    atomic_store(&g_rep_clk_ok, 0); g_rep_thr = t; g_rep_clk = c; atomic_store_explicit(&g_rep_clk_ok, 1, memory_order_release);
}
void vk_dq_report(unsigned frames) {
    { void kgsl_capture_report(void) __attribute__((weak)); if (kgsl_capture_report) kgsl_capture_report(); }   // DM_KGSL_CAPTURE: the driver's ioctls so far (kgsl_capture.c)
    static uint64_t prep, prec, precs, pdesc, pddir, psubs, pdrains, pwait, pdirect; static clockid_t pclk;
    if (!frames) return;
    double f = frames; int rok = atomic_load_explicit(&g_rep_clk_ok, memory_order_acquire); clockid_t rc = g_rep_clk;
    uint64_t rep = rok ? clk_ns(rc) : 0, rec = atomic_load(&g_rec_clk_ok) ? clk_ns(g_rec_clk) : 0, wait = atomic_load(&g_dq_wait_ns);
    double rep_ms = rok && rc == pclk && rep >= prep ? (rep - prep) / f / 1e6 : -1;   // (-1: the replay thread changed, or the first line)
    if (!g_on) VKLOG("replay thread per frame (last %u): %.2f ms of CPU; no recorder thread (DM_VK_MT_REPLAY=0)", frames, rep_ms);
    else VKLOG("two-stage replay per frame (last %u, DM_VK_MT_REPLAY=%d): replay thread %.2f ms of CPU, recorder thread %.2f; %.0f calls queued (%.0f descriptor set writes, %.1f submissions), "
               "%.1f drains (the producers waited %.2f ms in them), %.1f calls made directly (%.1f descriptor set writes); %llu command buffers refused on the recorder (cumulative)",
               frames, g_mode, rep_ms, prec ? (rec - prec) / f / 1e6 : -1, (g_dq_recs - precs) / f, (g_dq_desc - pdesc) / f, (g_dq_subs - psubs) / f,
               (g_dq_drains - pdrains) / f, (wait - pwait) / f / 1e6, (g_dq_direct + g_dq_desc_direct - pdirect - pddir) / f, (g_dq_desc_direct - pddir) / f, (unsigned long long)g_dq_refused);
    { static uint64_t pbd; if (g_on) VKLOG("two-stage replay: %.1f repeated full barriers a frame left out (DM_VK_BAR_DEDUP=%d)", (g_bar_dedup_n - pbd) / f, g_bar_dedup); pbd = g_bar_dedup_n; }
    { static uint64_t pub; if (g_on && g_unbound > 0) VKLOG("two-stage replay: %.1f pool table writes a frame made at once, not after a drain (DM_VK_DQ_UNBOUND)", (g_dq_unbound - pub) / f); pub = g_dq_unbound; }
    prep = rep; pclk = rc; prec = rec; precs = g_dq_recs; pdesc = g_dq_desc; pddir = g_dq_desc_direct; psubs = g_dq_subs; pdrains = g_dq_drains; pwait = wait; pdirect = g_dq_direct;
}

void vk_dq_init(void) {   // vk_init, after the device's entry points are loaded
    const char *e = getenv("DM_VK_MT_REPLAY"); int m = e ? atoi(e) : 0; if (m <= 0) return; { const char *b = getenv("DM_VK_DQ_BATCH"); if (b && *b) g_batch = (uint32_t)strtoul(b, NULL, 10); }
    const char *retire = getenv("DM_VK_DQ_RETIRE");
    g_retire = !(retire && atoi(retire) == 0);
    if (g_retire) VKLOG("DM_VK_DQ_RETIRE=1");
    const char *cache = getenv("DM_VK_DQ_CACHE_READ");
    g_cache_read = cache && atoi(cache) == 1;
    if (g_cache_read) VKLOG("DM_VK_DQ_CACHE_READ=1");
    pthread_spin_init(&g_pl, PTHREAD_PROCESS_PRIVATE);
    if (!(g_ring = malloc(RING))) { VKLOG("[RED] DM_VK_MT_REPLAY: no memory for the queue; recording on the replay thread"); return; }
    g_mode = m >= 2 ? 2 : 1;
#define DQ_SWAP(f) r_##f = f; if (r_##f) f = w_##f;
    DQ_CMDS(DQ_SWAP) DQ_SYNC(DQ_SWAP)
    g_dq_swapped = 1;
    if (g_mode >= 2) { DQ_MODE2(DQ_SWAP) }
    g_on = 1;
    pthread_t t; pthread_attr_t at; pthread_attr_init(&at); pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
    if (pthread_create(&t, &at, recorder_main, NULL)) die("[vk] recorder thread");
    pthread_attr_destroy(&at);
    if (g_mode >= 2) VKLOG("two-stage replay: vkCmd* calls, command buffer begins and ends, submissions and descriptor set writes queued for the recorder thread (DM_VK_MT_REPLAY=2)");
    else VKLOG("two-stage replay: vkCmd* calls queued for the recorder thread (DM_VK_MT_REPLAY)");
}

void vk_dq_mark_shwrite(VkCommandBuffer cb) { if (!g_on) return; void *p = rec_begin(OP_SHWRITE, cb, 0); rec_end(p); }
