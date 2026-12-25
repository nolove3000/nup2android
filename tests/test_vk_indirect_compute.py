"""Run the production replay with a delayed Vulkan command sink, without a device.

The sink executes buffer operations only after replay, so copying CPU argument
bytes cannot satisfy these tests. Full stage_set/dispatch and driver caching are
compiled unchanged; only unrelated texture/pipeline services and Vulkan calls
are supplied by the fixture.
"""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))
import host_cc   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DM = ROOT / 'nxnative/dm'


def function(source, signature):
    start = source.index(signature)
    return source[start:source.index('\n}', start) + 2] + '\n'


def production():
    replay = (DM / 'android/gfx_vk_exec.c').read_text(encoding='utf-8')
    core = (DM / 'android/gfx_vk_core.c').read_text(encoding='utf-8')
    header = (DM / 'android/gfx_vk.h').read_text(encoding='utf-8')
    # Real runtime structs and Vulkan declarations, without Android OS headers.
    header = '\n'.join(line for line in header.splitlines()
                       if not any(x in line for x in ('VK_USE_PLATFORM_ANDROID_KHR',
                           '#include <android/', '#include "dm.h"')))
    header = header.replace('<vulkan/vulkan.h>', '<vulkan/vulkan_core.h>')
    for name in ('vkCreateAndroidSurfaceKHR', 'vkGetAndroidHardwareBufferPropertiesANDROID'):
        header = header.replace('X(' + name + ')', '')
    state = replay[replay.index('static struct {'):replay.index('} S;') + 4]
    slots = core[core.index('#define SCRATCH_BLOCK'):core.index('static uint64_t pool_merge_back')]
    drvs = replay[replay.index('static uint32_t g_dispatch'):replay.index('// vk_samp_by_id without')]
    cache = replay[replay.index('enum { SETC'):replay.index('// A binding that runs past')]
    memo = replay[replay.index('enum { MEMO_CB'):replay.index('// ---------------- draws')]
    # up to the mesh emulation (its kernels' SPIR-V headers are generated at build time): the fork's upscaler, pass-through and skip rules,
    # dispatch_indirect_spans and dispatch
    indirect = replay[replay.index('static void compute_warm_start(void) {'):replay.index('#include "meshlaunch_comp.spv.h"')]
    indirect = indirect[indirect.index('\n}') + 2:]
    ubd = core[core.index('typedef struct { uint64_t lo, hi; VkBuffer sb;'):core.index('// the draw bisection')]
    infl = core[core.index('typedef struct { uint64_t lo, hi, fence; const uint8_t *data; uint8_t *own; }'):core.index('int vk_ubd_overlaps')]
    # Single-line production functions need their line, not the next function. vk_pool_of is the fork's wrapper over vk_pool_of_
    # (a per-thread cache of the last pools, and lazy backing: the fixture's pools are made backed)
    single = ('vkpool_t *vk_pool_of(', 'vkpool_t *vk_pool_peek(', 'uint32_t vk_pool_gen(', 'static vksub_t *cur(', 'static VkDeviceSize scratch_cap(void) {')
    pool_cache = core[core.index('typedef struct { uint64_t lo, hi; vkpool_t *p; } pool_hit;'):
                      core.index('vkpool_t *vk_pool_of(uint64_t')]
    functions = function(core, 'static vkpool_t *pool_find_locked(') + pool_cache
    functions += ''.join(next(x for x in core.splitlines() if x.startswith(sig)) + '\n' if sig in single else function(core, sig) for sig in [
        'vkpool_t *vk_pool_of(', 'vkpool_t *vk_pool_peek(', 'uint32_t vk_pool_gen(', 'int vk_buf_at(',
        'static vksub_t *cur(', 'static VkDeviceSize scratch_cap(void) {', 'static int scratch_spare(', 'void *vk_scratch(', 'void vk_img_barrier_site('])
    # the fork's storage-buffer dynamic offsets and storage-image preparation, used by the set memo and dispatch
    fork = function(replay, 'static uint32_t storage_dynamic_offset(') + function(replay, 'static void stage_storage_prepare(')
    driver = function(replay, 'static uint64_t c2_handle(') + drvs + cache + fork + memo + indirect
    lifecycle = function(core, 'static void slot_recycle(')
    end_pass = next(x for x in replay.splitlines() if x.startswith('void vk_end_pass_land(')) + '\n'
    wrapper = ('stage_set(st, s, offsets, NULL)' if 'uint32_t *dofs, VkDescriptorBufferInfo *' in replay
               else 'stage_set(st, s, offsets)')
    usage = core[core.index('static const VkBufferUsageFlags POOL_USAGE0'):core.index('static VkResult pool_copied_alloc')]
    # the fork reads uniform bytes through deferred updates (vk_ubd_read)
    ubd_read = function(core, 'void vk_ubd_read(')
    return header, state, slots, functions + ubd + infl + ubd_read + end_pass, driver, lifecycle, wrapper, usage


@unittest.skipUnless(shutil.which('cc'), 'a host C compiler is required')
@unittest.skipUnless(host_cc.posix(), 'a POSIX host C compiler is required (MinGW has no setenv)')
class IndirectCompute(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (ROOT / 'target/tests').mkdir(parents=True, exist_ok=True)
        cls.tmp = tempfile.TemporaryDirectory(prefix='vk-indirect-compute-', dir=ROOT / 'target/tests')
        cls.addClassCleanup(cls.tmp.cleanup)
        folder = Path(cls.tmp.name)
        header, state, slots, core, replay, lifecycle, wrapper, usage = production()
        (folder / 'runtime.h').write_text(header, encoding='utf-8')
        code = (ROOT / 'tests/vk_indirect_compute_harness.c').read_text(encoding='utf-8')
        code = code.replace(
            'int vk_upscale_square(vkimg_t *src, VkImageView source_view, vkimg_t *dst, const VkImageBlit *region) { abort(); }',
            'enum { DM_UPSCALE_BILINEAR = 0, DM_UPSCALE_CUBIC = 1, DM_UPSCALE_SGSR = 2 }; int dm_vk_upscaler_mode_get(void){return 0;} int dm_vk_upscaler_mode_explicit(void){return 0;} int vk_upscale_sgsr(vkimg_t *src, VkImageView source_view, vkimg_t *dst, VkImageView dst_view, const VkImageBlit *region, int is_lin){(void)src;(void)source_view;(void)dst;(void)dst_view;(void)region;(void)is_lin;return 0;} int vk_upscale_square(vkimg_t *src, VkImageView source_view, vkimg_t *dst, VkImageView dst_view, const VkImageBlit *region) { (void)dst_view; abort(); }',
        )
        code = code.replace(
            'static vkshader_t shader = {.key=12,.dsl=(VkDescriptorSetLayout)1,.nbind=3,.b=binds,.stage=5};',
            'static vkshader_t shader = {.key=12,.dsl=(VkDescriptorSetLayout)1,.nbind=3,.b=binds,.stage=5,.cdim=1};',
        )
        code = code.replace(
            'assert(ndispatch==7 && ncopies==3);',
            'assert(ndispatch==7 && ncopies==2);',
        )
        core = r"""
#ifdef __clang__
#pragma clang diagnostic ignored "-Wunknown-warning-option"
#pragma clang diagnostic ignored "-Wunused-but-set-global"
#pragma clang diagnostic ignored "-Wself-assign"
#endif
static uint64_t g_prof3_ns[5];
static uint64_t mem_diag_ns(void) { return 0; }
static vk_native_arena *g_native_arena;
static void *native_arena_scratch(vk_native_arena *a, VkDeviceSize n, VkDeviceSize align, VkBuffer *buf, VkDeviceSize *off) { (void)a; (void)n; (void)align; (void)buf; (void)off; abort(); }
static struct { const char *f; int line; uint64_t n; } g_bsite[96]; static int g_bsite_n;
int g_pool_slots = 1, g_ubd_heap = 1, g_x_inflkeep, g_cs_chain, g_cs_in_disp, g_memo_log;
uint64_t g_cs_free, g_cs_first;
static vksub_t *cur(void);
VkCommandBuffer vk_cmd_peek(void) { return cur()->main; }
int vk_cs_game(void) { return 0; }
int vk_cs_chained(VkCommandBuffer cb) { (void)cb; return 0; }
void vk_cs_chain_open(VkCommandBuffer cb) { (void)cb; }
void vk_dq_call(VkCommandBuffer cb, void (*fn)(VkCommandBuffer, const void *), const void *arg, uint32_t n) { (void)n; fn(cb, arg); }
void vk_dq_update_unbound(VkDevice d, uint32_t nw, const VkWriteDescriptorSet *w, uint32_t nc, const VkCopyDescriptorSet *c) { vkUpdateDescriptorSets(d, nw, w, nc, c); }
void vk_reg_fast_report(void) {}
int vk_rt_predict(const tex_t *t, const view_t *vw, VkFormat *fmt, uint32_t *samples, VkImageAspectFlags *aspect, vkimg_t **img_out) { (void)t; (void)vw; (void)fmt; (void)samples; (void)aspect; if (img_out) *img_out = NULL; return 0; }
void vk_tex_pool_read(int read) { (void)read; }
uint32_t vk_tex_storage_h32(const tex_t *t) { (void)t; return 0; }
uint64_t vk_fulog_seq(void) { return 0; }
int vk_fulog_take(uint64_t from, uint64_t to, uint32_t *out, int max) { (void)from; (void)to; (void)out; (void)max; return 0; }
void vk_fb_poll(void) {}
void vk_compute_fill_poll(void) {}
int vk_fb_active(void) { return 0; }
int vk_fb_wanted(const tex_t *t) { (void)t; return 0; }
""" + core
        replay = r"""
typedef struct { uint64_t pool; int64_t off, size; } stimg_t;
static inline void ro_ubo_clamp_range(VkDescriptorBufferInfo *bi) { (void)bi; }
static int g_native_compiling, g_fstorage_collecting, g_coll_st = -1, g_stn[3], g_idlog[2] = {-1, -1}, g_ring_chunk = 1, g_table_fast_draw;
static VkDescriptorSet g_native_table;
static uint64_t g_fstorage_verify_hash[3], g_ring_why[6], g_ring_full_ns, g_ring_patch_ns, g_ring_chunks, g_ring_chunk_ns;
static int pass_times_on(void) { return 0; }
static int mtl_wait_prereset(uint64_t f) { return mtl_wait(f, ~0ull); }
static uint64_t g_tbl_overflow_saved, g_tbl_overflow_hits, g_tbl_overflow_changed, g_prof2_ns[16], g_mesh_launch_small_n, g_mesh_launch_general_n;
static stimg_t g_stimg[3][32];
static void nc_observe_texture(int st, const dmsv_bind *b, uint64_t h, const VkDescriptorImageInfo *ii, int number) { (void)st; (void)b; (void)h; (void)ii; (void)number; }
static VkPipeline compute_build_missed(vkshader_t *cs, uint64_t um, uint64_t im) { return compute_build(cs, um, im); }
static void compute_met_note(uint64_t key) { (void)key; }
""" + replay
        for marker, value in [('STATE', state), ('SLOTS', slots), ('CORE', core),
                              ('REPLAY', replay), ('LIFECYCLE', lifecycle), ('STAGE_CALL', wrapper), ('USAGE', usage)]:
            code = code.replace('/* ' + marker + ' */', value)
        (folder / 'check.c').write_text(code, encoding='utf-8')
        cls.exe = folder / 'check'
        subprocess.run(['cc', '-std=gnu11', '-pthread', '-Wall', '-Wextra', '-Werror',
                        '-Wno-unused-parameter', '-Wno-unused-function',
                        '-Wno-unused-variable', '-Wno-missing-field-initializers', '-Wno-dangling-else', '-Wno-misleading-indentation',
                        '-I' + str(folder), '-I' + str(DM / 'third_party/vulkan-headers/include'),
                        '-I' + str(DM / 'gfx/nvn'), '-I' + str(DM / 'gfx/nvn/include'),
                        '-I' + str(DM / 'android'), str(folder / 'check.c'),
                        '-o', str(cls.exe)], check=True)

    def run_case(self, case):
        for dynamic in (0, 1):
            with self.subTest(dynamic=dynamic):
                subprocess.run([str(self.exe), case, str(dynamic)], check=True, timeout=15)

    def test_pool_slot_collisions_and_nested_ranges(self):
        self.run_case('pool_slots')

    def test_gpu_counts_and_cache_isolation(self):
        self.run_case('counts')

    def test_two_chunk_arguments_and_nonzero_buffer_offsets(self):
        self.run_case('two')

    def test_three_chunk_arguments_without_c0(self):
        self.run_case('three')

    def test_invalid_ranges_emit_no_partial_copy_or_dispatch(self):
        self.run_case('invalid')

    def test_deferred_uniform_update_precedes_argument_copy(self):
        self.run_case('deferred')

    def test_scratch_remains_live_until_submission_completion(self):
        self.run_case('lifetime')


if __name__ == '__main__':
    unittest.main()
