// Android port, Vulkan backend: the command replay (mtl_exec, see gfx_vk.h and nvn_obj.h's record format).
// State records update a shadow of the NVN state; a draw or dispatch turns it into a pipeline (cached by everything that shapes it), descriptor sets (one per
// stage, filled from the shader's reflection: uniform slots, the shader's c1, the driver's c0 / c2 segments, textures and samplers by handle, images, storage
// buffers) and the draw. Render passes open lazily at the first draw or clear after SetRenderTargets and close before anything that is not drawing.
// Version 1 orders everything with whole-pipeline barriers around passes, copies and dispatches.
#include "gfx_vk.h"
VkCommandBuffer vk_cmd_peek(void); VkCommandBuffer vk_cmd_for_full_bar(void); void vk_dq_mark_shwrite(VkCommandBuffer cb);
#include "upscale_square_vk.h"
#include "movie_fill_vk.h"   // the decoded movie picture in place of a skipped post-processing stage (passthru_replace)
#include "gfx_vk_slot.h"
#include "gfx_vk_native.h"
#include "dmsh_abi.h"   // DMSH_GMEM_MAP_ENTRIES: the raw global memory write log's bits (stage_set RK_GMEM_LOG)
#include "nvn_hmap.h"
#include "nvn_queue.h"
#include "game_profile.h"
#include <math.h>
#include <string.h>
#include <sys/resource.h>
#include <sched.h>
#include <unistd.h>

VkPipelineLayout vk_pipeline_layout(VkDescriptorSetLayout sets[VK_NSETS], int nsets);
void vk_shader_c1(vkshader_t *s, VkBuffer *buf, VkDeviceSize *off, VkDeviceSize *len);
VkBufferView vk_tbuf_view(const tex_t *t, int storage);
void vk_sub_update(uint64_t dst, const void *data, uint64_t n);
int prog_key(const prog_t *p, unsigned st, uint8_t key[8]);

// ---------------- NVN state shadow ----------------
static struct {
    const prog_t *prog; vkshader_t *sh[6]; int prog_ok;
    p_bind_buf ubo[6][16], ssbo[6][16];
    uint64_t bind_sig[6];   // a signature of each stage's bound handles below (bind_sig_of of every non-zero slot, xored): equal handles, equal signature; the set memo's key
    uint64_t tex[6][256], samp[6][128], img[6][32], tex_sseq[6][256], samp_sseq[6][128];   // *_sseq: the sampler registrations made before the bind (gfx_vk_tex.c vk_samp_at)
    blend_st blend[8]; color_st color; chmask_st chmask; ms_st ms; poly_st poly; ds_st ds;
    uint32_t vattr[16]; vs_st vstream[16]; NVNbufferRange vbuf[16];
    uint8_t push[2][0x100];   // NVN2 push constants of the graphics stages [0] and compute [1] (OP_PUSH_CONST; DMSH_PUSH_SIZE bytes each)
    float vp[16][4]; float dnear, dfar; p_scissor sc; int sc_set; uint8_t vp_sw[16][4];   // vp_sw: viewport swizzles XOR the identity (p_vp_swizzle)
    int sref[2], smask[2], swmask[2];
    p_poly_offset pofs; float blendc[4]; int depth_clamp, rast_discard, prim_restart; float alpha_ref;   // alpha_ref: SetAlphaRef (the alpha test, pkey atest)
    tex_t rt_col[8], rt_dep; view_t rt_cview[8], rt_dview; uint8_t rt_has_col[8], rt_has_cview[8], rt_has_dep, rt_has_dview; int rt_n; uint32_t rt_bad[8];   // rt_bad: the first word of a colour slot that is not a texture object (traces)
    int64_t row_stride, image_stride;
    // the open render pass
    int pass_open; uint32_t pass_w, pass_h; VkFormat cfmt[8], dfmt; VkImageAspectFlags daspect; uint32_t samples; int ncol;
    VkPipeline bound_pipe; int bound_dyn, rp_pass;   // rp_pass: the open pass began with vkCmdBeginRenderPass
} S;
static p_tf_bind g_tf[4]; static uint64_t g_tf_off[4]; static int g_tf_on, g_tf_in_pass; static uint32_t g_tf_verts;   // transform feedback: buffers, bytes written into each, capture on, a capture in the open pass (xfb_begin), vertices captured since Begin
static int g_depth_zero = 1, g_lower_left;
void mtl_set_depth_zero(int on) { g_depth_zero = on; }
void mtl_set_origin_lower_left(int on) { g_lower_left = on; }
int vk_cap_origin_ll(void) { return g_lower_left; } int vk_cap_depth_zero(void) { return g_depth_zero; }   // DM_NVN_CAPTURE (gfx_vk_capture.inc): the state it records
// NVN's upper-left mode has clip space y up (as Metal and D3D): it is drawn with a flipped viewport over the same top-left rectangle, lower-left mode without
// one; the scissor is then never flipped and the winding follows nvn_mtl.m's. Drawn the other way, every blit flipped the picture (NEO docked: upside down)
// and the winding had to be inverted. DM_VK_FLIPY=0 brings the old way back
#include <dlfcn.h>
static int g_flipy;
// Lower-left mode then stores the window image bottom-up (GL's rows), so the present flips it as nvn_mtl.m does (Celeste's MonoGame keeps NVN's default lower-left origin)
int vk_window_bottom_up(void) { return g_lower_left && g_flipy; }
static void state_reset(void) {
    memset(&S, 0, sizeof S);
    S.dnear = 0; S.dfar = 1;
    S.chmask.mask = 0xffffffffu;
    S.color.logic_op = 3;
    S.poly.front = 1; S.poly.mode = 2;
    S.ds.dw = 1; S.ds.df = 2; S.ds.sf_f = S.ds.sf_b = 8; S.ds.fail_f = S.ds.zfail_f = S.ds.zpass_f = S.ds.fail_b = S.ds.zfail_b = S.ds.zpass_b = 1;
    S.smask[0] = S.smask[1] = S.swmask[0] = S.swmask[1] = 0xff;
    for (int i = 0; i < 8; i++) { S.blend[i].target = i; S.blend[i].src_rgb = S.blend[i].src_a = 2; S.blend[i].dst_rgb = S.blend[i].dst_a = 1; S.blend[i].eq_rgb = S.blend[i].eq_a = 1; }
}
static void prewarm_start(void); static void compute_warm_start(void); static void build_dump(void);
static int g_native_compiling;
static VkDescriptorSet g_native_table;
static void nc_observe_texture(int st,const dmsv_bind *b,uint64_t h,
                               const VkDescriptorImageInfo *ii,int number);
static uint64_t g_set_epoch = 1;   // the submission the descriptor set cache belongs to (stage_set)
static int32_t g_pass_bb[4];   // bounding box of the scissors the open pass's draws used (x0 y0 x1 y1)
static int g_pace; static uint64_t g_sub_d0, g_sub_hist[8]; static unsigned g_sub_hn;   // DM_VK_PART_PACE (part_pace)
// The work-arounds for Qualcomm's driver (DM_VK_LRZ_TOUCH, DM_VK_FDZ, DM_VK_SELF_MRT, DM_VK_PASS_BINDRESET) are off on Turnip, and a profile's env row for one of
// them is not taken there either (a row written for the device's own driver, as Tomodachi Life's DM_VK_LRZ_TOUCH=18): Turnip keeps LRZ valid itself, so a touch
// only costs draws, and the touch's depth write-back is what corrupted bins on Qualcomm's driver. DM_VK_QCWA_TURNIP=1 takes the rows on Turnip too (to test one)
static const char *qcwa_env(const char *k) {
    const char *e = getenv(k);
    if (!e || !V.turnip) return e;
    static int all = -1; if (all < 0) { const char *f = getenv("DM_VK_QCWA_TURNIP"); all = !(f && !atoi(f)); }   // taken by default again (DM_VK_QCWA_TURNIP=0: not taken), until the Tomodachi terrain regression is isolated
    if (all) return e;
    static unsigned told; unsigned bit = (unsigned)(k[6] & 31);
    if (!(told & 1u << bit)) { told |= 1u << bit; VKLOG("%s=%s not taken: a work-around for Qualcomm's driver, and this is Turnip (DM_VK_QCWA_TURNIP=1 takes it)", k, e); }
    return NULL;
}
static unsigned g_split_budget, g_split_continuations;
static int g_cb_draws;   // draws in the command buffer being recorded (vk_cmd_split after DM_VK_CB_DRAWS draws, 0 = never)
static int g_split_gs_depth;
static int g_psplit, g_psplit_depth, g_psplit_now, g_ord_parts, g_setsplit;   // DM_VK_PASS_SPLIT / _DEPTH (prepare_draw); g_psplit_now: the pass being begun goes on with the one just ended (begin_pass cuts before it);
                                                                    // g_ord_parts: ordinary DM_VK_CB_DRAWS cuts in this submission, kept to the old 15 (MAIN_CBS was 16): the extra parts are for pass splits
static int g_var_now;   // the bisection's change for the draw being recorded (see g_bis_var)
static int g_tracing;   // the draw being recorded is the one the bisection found (its descriptors are logged)
// replay counters, printed by gfx_vk_present.c every 600 presents (draws done and skipped by reason, passes, clears folded into load ops, dispatches)
struct { uint64_t draws, skip_prog, skip_rt, skip_pipe, passes, folded, dispatches, pipes_built, rt_kept, ns_exec, ns_desc, ns_pipe, max_pass_draws; } g_vkst; static uint64_t g_pass_draws;   // ns_*: time in the replay, its descriptor sets, its pipeline keys and lookups
static inline uint64_t tnow(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec; }
// The per-draw timers (about 10 a draw, ~3,000 draws a frame): the arm64 counter register read directly, a few ns against clock_gettime's ~20-40, in ns
static inline uint64_t tick(void) {
#if defined(__aarch64__)
    static uint64_t q; if (!q) { uint64_t f; __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f)); q = (1000000000ull << 32) / f; }
    uint64_t c; __asm__ volatile("mrs %0, cntvct_el0" : "=r"(c)); return (uint64_t)(((unsigned __int128)c * q) >> 32);
#else
    return tnow();
#endif
}
// Measurement switches, read again at every submission so DM_CTL "env" lines change them while the game runs (never for normal play: they draw wrong):
// DM_VK_X_NOBAR=1 no barrier before a pass, DM_VK_X_DEPTH=1 depth neither loaded nor stored, DM_VK_X_COLOR=1 colour not loaded unless cleared
// DM_VK_TRACE_CS=hex[,hex...] is consumed once, until all requested keys are seen (at most 600 submissions/32 dispatches). It never forces skipped/replaced shaders to execute.
enum { CS_TRACE_KEYS = 16, CS_TRACE_DISPATCHES = 32 };
static uint64_t g_cs_trace_keys[CS_TRACE_KEYS], g_cs_trace_bytes;
static unsigned g_cs_trace_n, g_cs_trace_seen, g_cs_trace_copies, g_cs_trace_wait, g_cs_trace_found;
static unsigned g_cs_buffer_copies; // raw buffer reservations in this request (independent of images)
static int g_cs_trace_buffers, g_cs_buffer_collect;
static unsigned g_cs_trace_frames; static uint64_t g_cs_trace_start_present;
extern uint64_t g_tex_frame;
static int g_idlog[2] = {-1, -1};   // DM_VK_ID_LOG (idlog_note)
static int g_cs_trace_dump, g_cs_trace_collect;
static void cs_trace_poll(void) {
    const char *request = getenv("DM_VK_TRACE_CS");
    int fresh = request && *request && strcmp(request, "0");
    g_cs_trace_collect = 0;
    if (g_cs_trace_n) {
        int frame_window_done = g_cs_trace_seen && g_tex_frame >= g_cs_trace_start_present &&
            g_tex_frame - g_cs_trace_start_present > g_cs_trace_frames;
        if ((!g_cs_trace_frames && g_cs_trace_found == ((1u << g_cs_trace_n) - 1)) ||
            (g_cs_trace_frames && frame_window_done) || g_cs_trace_seen >= CS_TRACE_DISPATCHES) {
            VKLOG("compute trace completed requested-key window: %u matching dispatches, %u bounded traces, %u image copies reserved",
                g_cs_trace_seen, g_cs_trace_seen < CS_TRACE_DISPATCHES ? g_cs_trace_seen : CS_TRACE_DISPATCHES, g_cs_trace_copies);
            g_cs_trace_n = 0;
        } else if (g_cs_trace_wait && !--g_cs_trace_wait) {
            VKLOG("compute trace expired: incomplete requested keys after 600 submissions (mask %#x)", g_cs_trace_found); g_cs_trace_n = 0;
        }
        // Empty and unrelated submissions do not consume the capture window.
        if (g_cs_trace_n && !fresh) return;
        if (g_cs_trace_n) VKLOG("compute trace: pending request replaced");
    }
    g_cs_trace_n = g_cs_trace_seen = g_cs_trace_copies = g_cs_trace_wait = g_cs_trace_found = g_cs_buffer_copies = 0; g_cs_trace_bytes = 0;
    if (!fresh) return;
    // Copy before setenv: its storage can move when the one-shot request is consumed.
    char keys[CS_TRACE_KEYS * 19 + 1]; snprintf(keys, sizeof keys, "%s", request); setenv("DM_VK_TRACE_CS", "0", 1);
    if (!strcmp(keys, "cancel")) { VKLOG("compute trace cancelled"); return; }
    for (const char *q = keys; *q && g_cs_trace_n < CS_TRACE_KEYS;) {
        while (*q == ' ' || *q == ',') q++;
        if (!*q) break;
        const char *start = q; if (q[0] == '0' && (q[1] == 'x' || q[1] == 'X')) q += 2;
        unsigned digits = 0; while ((*q >= '0' && *q <= '9') || (*q >= 'a' && *q <= 'f') || (*q >= 'A' && *q <= 'F')) { q++; digits++; }
        if (!digits || digits > 16 || (*q && *q != ',' && *q != ' ')) { VKLOG("compute trace: invalid key list; accepted prefix only"); break; }
        uint64_t key = strtoull(start, NULL, 16); int duplicate = 0;
        for (unsigned k = 0; k < g_cs_trace_n; k++) duplicate |= key == g_cs_trace_keys[k];
        if (key && !duplicate) g_cs_trace_keys[g_cs_trace_n++] = key;
    }
    const char *dump = getenv("DM_VK_TRACE_CS_DUMP"); g_cs_trace_dump = dump && atoi(dump);
    const char *buffers = getenv("DM_VK_TRACE_CS_BUFFERS"); g_cs_trace_buffers = buffers && atoi(buffers);
    const char *frames = getenv("DM_VK_TRACE_CS_FRAMES"); int nf = frames ? atoi(frames) : g_cs_trace_buffers ? 2 : 0;
    g_cs_trace_frames = nf < 0 ? 0 : nf > 4 ? 4 : (unsigned)nf; g_cs_trace_start_present = 0;
    if (g_cs_trace_n) {
        g_cs_trace_wait = 600;
        VKLOG("compute trace armed: %u keys, all requested keys within 600 submissions, at most %u dispatches; sampled-before/storage-before-after capture %s (requires active PASSDUMP)",
            g_cs_trace_n, CS_TRACE_DISPATCHES, g_cs_trace_dump ? "requested" : "off");
        if (g_cs_trace_frames) VKLOG("compute trace frame window: first partial present plus %u complete presents; raw GPU buffers %s",
            g_cs_trace_frames, g_cs_trace_buffers ? "on (64 x 64 KiB maximum)" : "off");
    }
}
static int cs_trace_match(uint64_t key) {
    for (unsigned k = 0; k < g_cs_trace_n; k++) if (g_cs_trace_keys[k] == key) {
        if (!g_cs_trace_seen) g_cs_trace_start_present = g_tex_frame;
        g_cs_trace_found |= 1u << k;
        if (++g_cs_trace_seen <= CS_TRACE_DISPATCHES) return 1;
        if (g_cs_trace_seen == CS_TRACE_DISPATCHES + 1) VKLOG("compute trace: dispatch limit reached");
        return 0;
    }
    return 0;
}
static int g_up_diag_left, g_up_diag_request; // DM_VK_UPSCALER_DIAG=N: bounded image/view resolution logs, default off
static int g_x_nobar, g_x_depth, g_x_color, g_x_cbdraws, g_x_tracepass = -1, g_sub_pass;   // DM_VK_TRACE_PASS=n: log every draw of the submission's pass n (once)
static int g_x_listpasses;
uint64_t vk_replay_ns(void) { return g_vkst.ns_exec; }   // the replay time so far (gfx_vk_present.c: a frame's cost for the adaptive rate)
// flicker experiments (DM_CTL env lines, read every submission): DM_VK_X_NOSETC no descriptor set reuse, DM_VK_X_NODRVC no driver segment reuse, DM_VK_X_LANDCUT deferred
// uniform updates land at each cut, DM_VK_X_NOKEEP no pass kept for the same targets, DM_VK_X_NOSHC no shadow reuse
static int g_fdz = 1;  // DM_VK_FDZ (live): fragment-depth variants for draws on depth written by fragment shaders (pipeline key fdz)
static uint64_t g_fdz_fs;   // DM_VK_FDZ_FS=<hex key> (live diagnostic): test late depth for this fragment shader, without a prior depth-writing pass
static uint64_t g_depth_func_fs; static int g_depth_func;   // DM_VK_DEPTH_FUNC_FS=<hex key>:<NVN func 1..8> (live diagnostic); preserves depth enable/write
enum { LRZ_READ = 2, LRZ_SWITCH = 4, LRZ_CUT = 8, LRZ_ALL = 14, LRZ_CUT_RD = 16, LRZ_CORNER = 32 };   /* LRZ_CUT_RD: only read at a cut; LRZ_CORNER: the last texel, not the first (tests) */   // DM_VK_LRZ_TOUCH bits: the read before a load pass, the write-back on a depth switch, the write-back at a cut
static int g_x_nosetc_bits;   // DM_VK_X_NOSETC bits (bisection): 2 no set reuse for the mesh kernels, 4 none for the draw stages, 8 no table ring
int g_ubd_heap = 1;   // DM_VK_UBD_HEAP=0 (live): a deferred uniform update keeps no copy in ordinary memory; the shadows read it back from scratch, as before (gfx_vk_core.c vk_sub_update)
int g_pool_slots = 1;   // DM_VK_POOL_SLOTS=0 (live): gfx_vk_core.c vk_pool_of looks in its 16 recent pools alone, without its 512 page slots
int g_x_inflkeep;   // DM_VK_UBD_KEEP=1 (live): every landed uniform update stays listed until its submission completes, as before (gfx_vk_core.c vk_ubd_land)
static int g_x_nosetc, g_x_nodrvc, g_x_landcut, g_x_nokeep, g_x_nobc, g_x_cutany, g_lrz_touch, g_xfb_on = 1, g_x_nogs, g_spv_alt, g_x_nodispbar; int g_x_noshc;   // g_xfb_on: DM_VK_XFB=0 captures no transform feedback (A/B)
static int g_fast_storage, g_fstorage_attempted, g_fstorage_collecting;
static uint64_t g_fstorage_verify_hash[3];
static void fd_storage_report(void);
static int g_vb_batch = 1;   // DM_VK_VB_BATCH=0: diagnostic singleton binds; polled between submissions
static uint64_t g_vb_bind_n[2][2];   // per mode: equivalent old singleton requests, emitted bind requests
static void vb_batch_report(int force);
static int g_table_fast_draw = 1;   // live, polled between submissions; pool-only native draws
static void table_fast_report(int force);
static int g_drv_compact = 1, g_buffer_memo = 1; // DM_VK_DRV_COMPACT / DM_VK_BUFFER_MEMO=0: independent live A/B
static int g_x_nosetmemo, g_x_setverify;   // DM_VK_X_NOSETMEMO=1 (live, A/B): no per-stage set memo; DM_VK_X_SETVERIFY=1 (live): one memo hit in 64 checked (see stage_set)
static int g_vbound = 1;   // DM_VK_VBOUND (see vbuf_bound)
// DM_VK_PROF_SLOW=1 (live): a submission whose replay took over 40 ms logs where it went: pipelines built on the replay thread, textures (vk_tex: images made and
// packaged uploads, the latter also apart), the copied pools' sync before it, shader modules, and the rest
// g_prof2_ns (DM_VK_PROF_SLOW's split of the descriptor-set time): stage sets, pool prefetch, texture table set, order-barrier pass end, late pool backing
// g_prof3_ns holds slot, pipeline and scratch time in ns, then scratch bytes allocated and reused.
int g_prof_on; uint64_t g_prof_ns[8], g_prof2_ns[8], g_prof3_ns[5]; static uint64_t g_prof_t0, g_prof_pkg0, g_prof_npkg0, g_prof_pipes0, g_prof_dq0; uint64_t vk_dq_wait_ns(void);
static int g_async_pipe = 1;   // DM_VK_ASYNC_PIPE (see async_pipe)
static int g_lin_back = 1;   // DM_VK_LIN_BACK (see lin_back)
static uint64_t g_spv_key;   // DM_VK_SPV_KEY=<shader key> (live): limit alternative graphics modules to pipelines using this stage
static int g_ubo_bounds = 1;   // DM_VK_UBO_BOUNDS=0 (live, A/B): copy full uniform bindings into deferred-update shadows
static int g_gmem_log;   // DM_VK_GMEM_LOG=1 (live): restore cleared per-set write logs for A/B
static void original_index_read(void);
static int g_indirect_touch;   // DM_VK_INDIRECT_TOUCH (live): 1 transfer reads before indirect draws, 2 pass split alone, 0 off
static int g_samp_snap = 1;   // DM_NVN_SAMP_SNAP=0 (live): samplers as registered now, not as the bind saw them (gfx_vk_tex.c vk_samp_at)
static uint64_t g_x_flat[8]; static int g_x_flat_mode[8], g_x_nflat;   // DM_VK_X_FLAT_VS=<vertex shader key>[:mode][,...] (live debugging): mode bits 1 solid magenta pixel shader, 2 no depth test, 4 no blending (7 when left out)
// Additional diagnostic bits: 8 no alpha coverage, 16 no depth bias, 32 no depth test/write, 64 no stencil. Captured in the pipeline key (pkey.flat), so a live change takes effect.
// DM_VK_X_FLAT_FS=<pixel shader key>[:mode] (live debugging): as DM_VK_X_FLAT_VS, chosen by the pixel shader. DM_VK_X_CUT_AFTER_FS=<pixel shader key> (live debugging): in the
// frame's passes of the size that shader draws in (with depth), every draw recorded after its first draw and not using it is left out: the picture shows what it covered when it drew
static uint64_t g_x_flatfs, g_x_cutfs, g_x_cut_frame = ~0ull; static int g_x_flatfs_mode; static uint32_t g_x_cut_w, g_x_cut_h;
static uint64_t g_x_logfs;   // DM_VK_LOG_FS=<fragment shader key> (live): one line per draw with it, with its samplers as the draw sees them
static int g_rd_touch = 1, g_x_rdkeep, g_x_nskipvs; static uint64_t g_x_skipvs[8];
// Optional content levers (off by default; the pause menu's Visuals tab, settings.txt; ported from Banana Native 28a3ccb8 / f3115ad6): Hidden layers skips every draw of the
// profile's covered pixel shaders (Ocarina of Time: two sky-like layers later drawing covers); Lower vegetation skips the mesh draws of seven reviewed grass and foliage pairs
// (their mesh kernel and draw; the game's culling compute still runs). DM_VK_SKIP_FS=<pixel shader key>[,...] (live, up to 8) skips by hand (a shader's GPU cost: the picture
// is then wrong); DM_VK_VEGETATION=0 is Lower vegetation. Both are taken in x_read when the env value changes, so a menu choice stays
static const uint64_t OOT_HIDDEN_LAYERS[] = {0x5684f5e658eda176ull, 0x47eb514f6d5e9fafull};
static const uint64_t OOT_VEGETATION_CUT[] = {0x0c1ffecd02018fb0ull, 0xeed1add7c89f5d34ull, 0x25c4a740753e7d7aull, 0x73dc0b90c4082e43ull, 0x101ecb327aafe9b1ull, 0x17c8ab6419068d4bull,
                                              0x5b737961ae3e1b10ull, 0xecead5cd0569091full, 0xeebdb9347d09b344ull, 0x604134a5262ff670ull, 0xd98076e4148db34full, 0xfed302d791a4ba43ull,
                                              0x839241636fce850aull, 0x4c7d6be5a7717c8dull};
static _Atomic int g_x_nskipfs, g_veg_low; static uint64_t g_x_skipfs[8]; static uint64_t g_veg_cut_n;
void dm_vk_hidden_layers(int on) {   // the menu: the profile's covered layers skipped or drawn
    int n = 0; if (on && dm_oot_content_build() == 1) for (unsigned i = 0; i < sizeof OOT_HIDDEN_LAYERS / 8; i++) g_x_skipfs[n++] = OOT_HIDDEN_LAYERS[i];
    atomic_store(&g_x_nskipfs, n); VKLOG("hidden layers %s", n ? "skipped" : "drawn");
}
void dm_vk_lower_vegetation(int on) { atomic_store(&g_veg_low, on && dm_oot_content_build() == 1); VKLOG("vegetation %s", on ? "lower" : "full"); }
static int veg_cut(uint64_t ms) { if (!atomic_load_explicit(&g_veg_low, memory_order_relaxed)) return 0; for (unsigned i = 0; i < sizeof OOT_VEGETATION_CUT / 8; i++) if (OOT_VEGETATION_CUT[i] == ms) return 1; return 0; }
static void content_env(void) {   // x_read: an env value that changed since the last read reaches the levers (DM_VK_LIST_FILE switches them live for measuring)
    { static int started; if (!started) { started = 1; void dm_visuals_start(void); dm_visuals_start(); } }   // the saved Visuals choices (front_android.c), once the modules are known
    static char last[5][160]; const char *names[5] = {"DM_VK_SKIP_FS", "DM_VK_VEGETATION", "DM_OOT_DRAW_DISTANCE", "DM_OOT_SHADOW_RANGE", "DM_OOT_FOLIAGE_DISTANCE"};
    for (int i = 0; i < 5; i++) {
        const char *e = getenv(names[i]); if (!e) e = ""; if (!strncmp(e, last[i], sizeof last[i] - 1)) continue; snprintf(last[i], sizeof last[i], "%s", e);
        if (i == 0) { int n = 0; for (const char *q = e; *q && n < 8;) { char *x; uint64_t v = strtoull(q, &x, 16); if (x == q) break; if (v) g_x_skipfs[n++] = v; q = *x ? x + 1 : x; } atomic_store(&g_x_nskipfs, n); VKLOG("DM_VK_SKIP_FS: %d pixel shaders skipped", n); }
        else if (i == 1) dm_vk_lower_vegetation(*e == '0');
        else dm_oot_content_set(i == 2 ? atoi(e) : -1, i == 3 ? atoi(e) : -1, i == 4 ? (*e ? atoi(e) : 100) : -1);
    }
}   // DM_VK_RD_TOUCH, DM_VK_X_RDKEEP, DM_VK_X_SKIPVS (see prepare_draw)
static char g_x_tracesize[40], g_x_traceframe[40]; static int g_x_traceframe_on;
// DM_VK_WATCH=<pool offset, hex>[#n] (live): log the next n (20) uses of images at that offset of their pool (attachment, sampled, copy), with the pass and present
// numbers, to find what fills a texture a pass reads
static long long g_watch_off = -1; static int g_watch_n; extern uint64_t g_tex_frame;
// DM_VK_UBO_LOG=<shader key, hex>[#n] (live): log the next n (40) uniform buffers that shader reads (present, stage, register, address, a hash and the first 16 words)
static uint64_t g_ubolog_key, g_ubolog_key2; static int g_ubolog_n;   // DM_VK_UBO_LOG=<key>[,<key2>][#n]: a second shader key logged too (one frame of both)
static void ubo_log(const vkshader_t *s, int st, int reg, uint64_t a, uint64_t n) {
    if (!g_ubolog_key || (s->key != g_ubolog_key && s->key != g_ubolog_key2) || g_ubolog_n <= 0) return;
    g_ubolog_n--; static uint8_t buf[65536]; if (n > sizeof buf) n = sizeof buf; void vk_ubd_read(uint64_t a, uint64_t n, uint8_t *dst); vk_ubd_read(a, n, buf);
    { const char *dd = getenv("DM_VK_UBO_DUMP"); if (dd && atoi(dd)) {   // DM_VK_UBO_DUMP=1 (live, with UBO_LOG): the whole buffer as DM_ROOT/ubo_<present>_p<pass>_st<stage>_c<reg>.bin (compare with the Mac's DM_NVN_CBDUMP)
        char path[1024]; const char *root = getenv("DM_ROOT"); snprintf(path, sizeof path, "%s/ubo_%llu_p%d_st%d_c%d.bin", root ? root : ".", (unsigned long long)g_tex_frame, g_sub_pass - 1, st, reg);
        FILE *df = fopen(path, "wb"); if (df) { fwrite(buf, 1, (size_t)n, df); fclose(df); } } }
    uint64_t h = 1469598103934665603ull; for (uint64_t i = 0; i < n; i++) h = (h ^ buf[i]) * 1099511628211ull; float f[16] = {0}; memcpy(f, buf, n < 64 ? n : 64);
    // every word of 512 bytes, as floats: from byte 0, or from DM_VK_UBO_LOG_FROM=<byte offset> (live, a multiple of 16) for fields further in
    const char *fe = getenv("DM_VK_UBO_LOG_FROM"); uint32_t from = fe ? (uint32_t)atoi(fe) & ~15u : 0; if (from >= n) from = 0;
    char t[4096]; int k = from ? snprintf(t, sizeof t, "(from +%u) ", from) : 0; uint32_t nw = (uint32_t)(n - from < 512 ? n - from : 512) / 4; (void)f;
    for (uint32_t i = 0; i < nw && k < (int)sizeof t - 24; i++) { float v; memcpy(&v, buf + from + 4 * i, 4); k += snprintf(t + k, sizeof t - k, "%s%g", i ? (i % 4 ? " " : " | ") : "", v); }
    if (st == 0 && reg == 0 && S.vbuf[0].address) {   // the vertex stream 0 the draw reads, hashed the same way (CPU view at replay)
        uint64_t vn = S.vbuf[0].size > sizeof buf ? sizeof buf : S.vbuf[0].size, vh = 1469598103934665603ull; memcpy(buf, (const void *)(uintptr_t)S.vbuf[0].address, vn);
        for (uint64_t i = 0; i < vn; i++) vh = (vh ^ buf[i]) * 1099511628211ull;
        float v[6] = {0}; memcpy(v, buf, vn < 24 ? vn : 24);
        if (S.rt_has_dep) VKLOG("ubo: present %llu pass %d depth target pool %#llx+%#llx serial %llu; depth test %d func %d", (unsigned long long)g_tex_frame, g_sub_pass - 1,
                                (unsigned long long)(uintptr_t)S.rt_dep.pool, (unsigned long long)S.rt_dep.off, (unsigned long long)S.rt_dep.serial, S.ds.dt, S.ds.df);
        VKLOG("ubo: present %llu vertex stream 0 %#llx +%llu hash %016llx: %g %g %g %g %g %g", (unsigned long long)g_tex_frame, (unsigned long long)S.vbuf[0].address, (unsigned long long)S.vbuf[0].size,
              (unsigned long long)vh, v[0], v[1], v[2], v[3], v[4], v[5]);
        void vk_ubd_read(uint64_t a, uint64_t n, uint8_t *dst); vk_ubd_read(a, n, buf); }
    VKLOG("ubo: shader %016llx present %llu pass %d stage %d c%d %#llx +%llu hash %016llx: %s", (unsigned long long)s->key, (unsigned long long)g_tex_frame, g_sub_pass - 1, st, reg, (unsigned long long)a, (unsigned long long)n, (unsigned long long)h, t);
}
// DM_VK_TEXDUMP=<pool hex>+<offset hex> (read when a pass dump starts; the trace prints both): during the dump, the first sampled image there is blitted (level 0, up to 6 layers)
// into RGBA16F images and dumped with the passes, so a compressed texture (BC6H cube maps...) can be looked at decoded by the GPU
static long long g_td_off = -1; static unsigned long long g_td_pool; static vkimg_t *g_td_im; static int g_td_done;
void vk_texdump_note(vkimg_t *im) { if (g_td_off >= 0 && !g_td_done && !g_td_im && im && im->off == g_td_off && im->pool == g_td_pool) g_td_im = im; }
// the pass list (DM_VK_TRACE_PASS=-2, DM_VK_LIST_AT): the images each pass or dispatch reads, by pool offset, printed at its end
static uint64_t g_lst_rd[48]; static int g_lst_nrd;
// the images each stage's set was last collected with (prepare_draw: a memoized set keeps its last collection's), for the order barrier check below
typedef struct { uint64_t pool; int64_t off, size; } stimg_t;
static stimg_t g_stimg[3][32]; static int g_stn[3], g_coll_st = -1;
// Order-only barriers inside a pass (profile key order_keep; DM_VK_ORDER_KEEP=0/1, live, overrides it). Every barrier ends the pass (OP_BARRIER), and on a tiled GPU each
// pass begun again on the same attachments stores and loads all of them: Monster Hunter Rise orders its fragments (NVN barrier 0x2, sometimes 0x1) between almost every
// draw of its decal, transparent and effect passes on the 960x540 scene (B10G11R11 + R8 + D24S8), 98 of its 182 passes a frame begun again that way. With the key a barrier
// of only ORDER_PRIMITIVES / ORDER_FRAGMENTS / ORDER_FRAGMENTS_TILED leaves the pass open and is decided at the next draw (prepare_draw): the pass ends there, with the
// barrier, when that draw samples one of the pass's attachments, or a shader of it or of an earlier draw of the pass writes memory (shader_wmem). Attachment writes
// themselves keep their order inside a pass (primitive order). Off by default: Xenoblade Chronicles 3's characters tore with such barriers kept
static int g_order_keep, g_order_pending, g_order_check, g_pass_wmem; uint64_t g_order_kept, g_order_ended;   // (kept / ended: gfx_vk_present.c reports them)
static void list_reads(const char *what) {
    if (!g_lst_nrd) return;
    char t[1024]; int k = 0; for (int i = 0; i < g_lst_nrd && k < (int)sizeof t - 24; i++) k += snprintf(t + k, sizeof t - k, " %llx", (unsigned long long)g_lst_rd[i]);
    VKLOG("    %s reads%s", what, t); g_lst_nrd = 0;
}
void vk_watch(const vkimg_t *im, const char *what) {
    if (g_x_listpasses && im && what[0] == 's') { uint64_t o = (uint64_t)im->off; int i = 0; while (i < g_lst_nrd && g_lst_rd[i] != o) i++; if (i == g_lst_nrd && i < 48) g_lst_rd[g_lst_nrd++] = o; }
    if (g_coll_st >= 0 && im && what[0] == 's') { if (g_stn[g_coll_st] < 32) g_stimg[g_coll_st][g_stn[g_coll_st]++] = (stimg_t){im->pool, im->off, im->size}; else g_stn[g_coll_st] = 33; }   // 33: too many to keep
    if (g_watch_off < 0 || !im || im->off != g_watch_off || g_watch_n <= 0) return;
    g_watch_n--; VKLOG("watch: present %llu pass %d (%ux%u): %s %ux%u fmt %d pool %#llx+%#llx (image %p, nvn flags %#x, %d overlapping)", (unsigned long long)g_tex_frame, g_sub_pass - 1, S.pass_w, S.pass_h, what, im->w, im->h, im->fmt,
                       (unsigned long long)im->pool, (unsigned long long)im->off, (const void *)im, im->flags, im->novl);
}
static void set_profile_poll(void);
static int g_pdum_lo = -1, g_pdum_hi, g_pdum_nf; static unsigned g_pdum_kinds; static uint32_t g_pdum_f[16];   // + DM_VK_POOL_DUMMY_KINDS=mask, DM_VK_POOL_DUMMY_FMT=hex nvn formats
//   // DM_VK_POOL_DUMMY=lo-hi (live, diagnostic): those texture IDs read the dummy in the pool tables, to bisect which bindless read is wrong
static int g_pool_strict;
static uint64_t g_ring_full, g_ring_patch, g_ring_ids, g_ring_hits, g_ring_none, g_ring_ns;
// Why a ring set was written whole (logged with the ring line): 0 never written / bases / job order / too many images, 1 a view dropped or orphaned (fullgen), 2 the
// registration log ran past one patch, 3 the drop log ran past, 4 the read marks ran past, 5 a first use with more IDs waiting than one patch takes; and the time of each
// kind of write. g_ring_chunk (DM_VK_RING_CHUNK, live; default 1): reasons 2 and 5 are patched in chunks instead, the same entries a whole write would give the IDs
// they name. A whole write walks every registered ID of every kind and writes 65,536 entries per kind: Ocarina of Time's first camera turn in a scene took them
// 15 times in 25 s at 35-160 ms each (a first use with the waiting list longer than a patch), each one a long frame
static uint64_t g_ring_why[6], g_ring_full_ns, g_ring_patch_ns, g_ring_chunks, g_ring_chunk_ns; static int g_ring_chunk = 1;
static uint64_t g_tbl_overflow_saved, g_tbl_overflow_hits, g_tbl_overflow_changed;   // the pool tables ring (tbl_ring)
static uint64_t g_mesh_launch_small_n, g_mesh_launch_general_n;   // recorded launch helpers, reported every 600 presents
// DM_VK_TRACE_FS_BUFFERS=<fragment key>: first matching draw in each of at most three
// presents, default target 128x128. Consumed once; copies share the bounded compute completion ring.
// DM_VK_LIGHT_DIAG=<fragment key in hex>:<uint32 mask> (live, diagnostic only).
// The audited runtime shader may read support member 7 (int32 at byte 1376), unused by its original code.
// A nonzero mask selects only that fragment shader; zero restores the immutable normal support buffer.
static uint64_t g_light_diag_key, g_light_diag_bound_epoch; static uint32_t g_light_diag_mask; static int g_light_diag_pending;
enum { LIGHT_DIAG_OFFSET = 1376 };
_Static_assert(LIGHT_DIAG_OFFSET + sizeof(uint32_t) <= VK_SUPPORT_BYTES, "light diagnostic support lane");
static int light_diag_parse(const char *request, uint64_t *key, uint32_t *mask) {
    *key = 0; *mask = 0;
    if (!request || !*request || !strcmp(request, "0")) return 1;
    const char *p = request; if (p[0] == '0' && (p[1] == 'x' || p[1] == 'X')) p += 2;
    uint64_t k = 0; unsigned digits = 0;
    for (; *p && *p != ':'; p++) {
        unsigned c = (unsigned char)*p, v;
        if (c >= '0' && c <= '9') v = c - '0';
        else if (c >= 'a' && c <= 'f') v = c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') v = c - 'A' + 10;
        else return 0;
        if (++digits > 16) return 0;
        k = (k << 4) | v;
    }
    if (!digits || !k || *p++ != ':') return 0;
    unsigned base = 10; if (p[0] == '0' && (p[1] == 'x' || p[1] == 'X')) { base = 16; p += 2; }
    uint64_t m = 0; digits = 0;
    for (; *p; p++) {
        unsigned c = (unsigned char)*p, v;
        if (c >= '0' && c <= '9') v = c - '0';
        else if (base == 16 && c >= 'a' && c <= 'f') v = c - 'a' + 10;
        else if (base == 16 && c >= 'A' && c <= 'F') v = c - 'A' + 10;
        else return 0;
        if (++digits > (base == 16 ? 8u : 10u)) return 0;
        m = m * base + v; if (m > UINT32_MAX) return 0;
    }
    if (!digits) return 0;
    if (m) { *key = k; *mask = (uint32_t)m; }
    return 1;
}
static void light_diag_poll(void) {
    uint64_t key; uint32_t mask; light_diag_parse(getenv("DM_VK_LIGHT_DIAG"), &key, &mask);
    if (key != g_light_diag_key || mask != g_light_diag_mask) {
        g_light_diag_pending = mask != 0; g_light_diag_bound_epoch = 0;
        VKLOG("lighting diagnostic: fragment %016llx mask %#x at support byte %u (0 restores normal inputs)",
            (unsigned long long)key, mask, LIGHT_DIAG_OFFSET);
    }
    g_light_diag_key = key; g_light_diag_mask = mask;
}
static void light_diag_support(int st, const vkshader_t *s, VkDescriptorBufferInfo *bi) {
    *bi = (VkDescriptorBufferInfo){vk_support_buffer(), 0, VK_SUPPORT_BYTES};
    if (!g_light_diag_mask || st != 1 || s->key != g_light_diag_key) return;
    static struct { uint64_t epoch, key; uint32_t mask; VkDescriptorBufferInfo bi; } cache;
    if (cache.epoch != g_set_epoch || cache.key != s->key || cache.mask != g_light_diag_mask) {
        VkBuffer buffer; VkDeviceSize offset;
        uint8_t *p = vk_scratch(VK_SUPPORT_BYTES, V.props.limits.minUniformBufferOffsetAlignment, &buffer, &offset);
        vk_support_values(p); memcpy(p + LIGHT_DIAG_OFFSET, &g_light_diag_mask, sizeof g_light_diag_mask);
        cache.epoch = g_set_epoch; cache.key = s->key; cache.mask = g_light_diag_mask;
        cache.bi = (VkDescriptorBufferInfo){buffer, offset, VK_SUPPORT_BYTES};
    }
    *bi = cache.bi; // immutable until this submission's completion; never edit a previous mask's buffer
    g_light_diag_bound_epoch = g_set_epoch;
}
static void light_diag_note_draw(uint64_t key, int draw) {
    if (!g_light_diag_pending || !g_light_diag_mask || key != g_light_diag_key || g_light_diag_bound_epoch != g_set_epoch) return;
    g_light_diag_pending = 0;
    VKLOG("lighting diagnostic applied: fragment %016llx mask %#x present %llu frame %llu pass %d draw %d submission %llu",
        (unsigned long long)key, g_light_diag_mask, (unsigned long long)g_tex_frame,
        (unsigned long long)vk_frame_current(), g_sub_pass - 1, draw, (unsigned long long)g_set_epoch);
}

static uint64_t g_fs_buffer_key, g_fs_buffer_start, g_fs_buffer_last;
static unsigned g_fs_buffer_frames, g_fs_buffer_seen, g_fs_buffer_copies;
static uint32_t g_fs_buffer_w, g_fs_buffer_h, g_fs_buffer_count;
static int g_fs_buffer_mesh;
static int g_mb_n, g_mb_flushing;
static void mesh_batch_flush(int why);
static void mesh_submission_begin(void);
static void mesh_drops_poll(void);
static int mesh_batch_on(void);
enum { FS_BUFFER_BYTE_BUDGET = 48 << 20 };
static uint32_t g_fs_buffer_sbuf_max = 65536;
static uint64_t g_fs_buffer_bytes;
static int g_fs_buffer_collect;
// Image copies share the existing completion-owned pass readbacks; this selector
// is meaningful only inside an exact-count fragment-buffer capture.
static int g_fs_image_binding = -1, g_fs_image_collect;
static unsigned g_fs_image_copies;
static uint64_t g_fs_image_bytes;
static int g_draw_i; // submission draw identity, also recorded by bounded graphics captures
enum { FS_BUFFER_WINDOWS = 8 };
typedef struct { unsigned stage, reg; uint64_t offset, bytes; } fs_buffer_window;
static fs_buffer_window g_fs_buffer_windows[FS_BUFFER_WINDOWS];
static unsigned g_fs_buffer_windows_n;
// Extra storage-buffer windows are relative to the guest binding, not the aligned Vulkan base.
// DM_VK_TRACE_FS_WINDOWS=stage:reg:hexOffset:hexBytes[, ...], at most eight windows.
static int fs_buffer_number(const char *s, unsigned base, uint64_t *out) {
    size_t n = strlen(s); if (!n || n > (base == 16 ? 16u : 2u)) return 0;
    for (size_t i = 0; i < n; i++) {
        unsigned c = (unsigned char)s[i];
        if (!((c >= '0' && c <= '9') || (base == 16 && ((c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))))) return 0;
    }
    *out = strtoull(s, NULL, (int)base); return 1;
}
static int fs_buffer_windows_read(const char *request) {
    g_fs_buffer_windows_n = 0;
    if (!request || !*request) return 1;
    char text[512]; if (strlen(request) >= sizeof text) return 0; strcpy(text, request);
    char *item = text;
    while (*item) {
        char *next = strchr(item, ','); if (next) *next++ = 0;
        char *fields[4] = {item}; uint64_t v[4];
        for (unsigned i = 1; i < 4; i++) { char *c = strchr(fields[i - 1], ':'); if (!c) return 0; *c = 0; fields[i] = c + 1; }
        for (unsigned i = 0; i < 4; i++) if (!fs_buffer_number(fields[i], i < 2 ? 10 : 16, &v[i])) return 0;
        if (v[0] > 2 || v[1] > 15 || !v[3] || v[3] > 65536 || ((v[2] | v[3]) % 4) ||
            g_fs_buffer_windows_n == FS_BUFFER_WINDOWS) return 0;
        g_fs_buffer_windows[g_fs_buffer_windows_n++] = (fs_buffer_window){(unsigned)v[0], (unsigned)v[1], v[2], v[3]};
        if (!next) return 1;
        if (!*next) return 0;
        item = next;
    }
    return 0;
}
// Optional exact direct vertex/index count, captured with the other selection fields.
// Zero/unset preserves the previous selection; invalid input fails closed.
static int fs_buffer_count_read(const char *s) {
    g_fs_buffer_count = 0;
    if (!s || !*s) return 1;
    uint64_t v = 0;
    for (; *s; s++) {
        if (*s < '0' || *s > '9') return 0;
        v = v * 10 + (unsigned)(*s - '0');
        if (v > UINT32_MAX) return 0;
    }
    g_fs_buffer_count = (uint32_t)v; return 1;
}
static int fs_buffer_sbuf_limit_read(const char *s) {
    g_fs_buffer_sbuf_max = 65536;
    if (!s || !*s || !strcmp(s, "0")) return 1;
    uint64_t v = 0;
    for (; *s; s++) {
        if (*s < '0' || *s > '9') return 0;
        v = v * 10 + (unsigned)(*s - '0');
        if (v > (8u << 20)) return 0;
    }
    if (v < 65536 || v % 4) return 0;
    g_fs_buffer_sbuf_max = (uint32_t)v; return 1;
}
static int fs_image_binding_read(const char *s) {
    g_fs_image_binding = -1; g_fs_image_copies = 0; g_fs_image_bytes = 0;
    if (!s || !*s) return 1;
    uint64_t v = 0;
    for (; *s; s++) {
        if (*s < '0' || *s > '9') return 0;
        v = v * 10 + (unsigned)(*s - '0');
        if (v > UINT16_MAX) return 0;
    }
    if (!g_fs_buffer_count) return 0; // refuse an unbounded/ambiguous draw selection
    g_fs_image_binding = (int)v; return 1;
}
static void fs_buffer_poll(void) {
    const char *e = getenv("DM_VK_TRACE_FS_BUFFERS");
    // Loading/title submissions do not consume the capture window: only presentations after
    // the first matching draw count. Pending selection owns no readback allocations.
    if (g_fs_buffer_key && g_fs_buffer_seen && g_tex_frame >= g_fs_buffer_start &&
        g_tex_frame - g_fs_buffer_start >= g_fs_buffer_frames) {
        VKLOG("graphics buffer capture complete/expired: %u draws, %u readbacks reserved", g_fs_buffer_seen, g_fs_buffer_copies);
        g_fs_buffer_key = 0;
    }
    if (!e || !*e || !strcmp(e, "0")) return;
    char request[40]; snprintf(request, sizeof request, "%s", e); setenv("DM_VK_TRACE_FS_BUFFERS", "0", 1);
    g_fs_buffer_key = 0; g_fs_buffer_seen = g_fs_buffer_copies = 0; g_fs_buffer_bytes = 0; g_fs_buffer_last = UINT64_MAX;
    char *end; uint64_t key;
    const char *digits = !strncmp(request, "0x", 2) ? request + 2 : request;
    if (!fs_buffer_number(digits, 16, &key) || !key) { VKLOG("graphics buffer capture: invalid fragment key"); return; }
    g_fs_buffer_w = g_fs_buffer_h = 128;
    if ((e = getenv("DM_VK_TRACE_FS_SIZE")) && *e) {
        unsigned w, h; char tail;
        if (sscanf(e, "%ux%u%c", &w, &h, &tail) != 2 || !w || !h || w > 16384 || h > 16384) {
            VKLOG("graphics buffer capture: invalid target size"); return;
        }
        g_fs_buffer_w = w; g_fs_buffer_h = h;
    }
    if (!fs_buffer_sbuf_limit_read(getenv("DM_VK_TRACE_FS_SBUF_MAX"))) { VKLOG("graphics buffer capture: invalid storage-buffer byte cap"); return; }
    if (!fs_buffer_count_read(getenv("DM_VK_TRACE_FS_COUNT"))) { VKLOG("graphics buffer capture: invalid direct draw count"); return; }
    if (!fs_image_binding_read(getenv("DM_VK_TRACE_FS_IMAGE_BINDING"))) { VKLOG("graphics image capture: invalid binding or missing exact direct count"); return; }
    if (!fs_buffer_windows_read(getenv("DM_VK_TRACE_FS_WINDOWS"))) { g_fs_buffer_windows_n = 0; VKLOG("graphics buffer capture: invalid windows"); return; }
    e = getenv("DM_VK_TRACE_FS_FRAMES"); long frames = e ? strtol(e, &end, 10) : 3;
    if (e && (*end || end == e)) frames = 3;
    g_fs_buffer_frames = frames < 1 ? 1 : frames > 3 ? 3 : (unsigned)frames;
    g_fs_buffer_key = key;
    VKLOG("graphics buffer capture armed: FS %016llx target %ux%u, first matching draw per present, at most %u presents/64 copies/48 MiB, direct-count=%u (0=any), storage-max=%u (other buffers 64 KiB)",
        (unsigned long long)key, g_fs_buffer_w, g_fs_buffer_h, g_fs_buffer_frames, g_fs_buffer_count, g_fs_buffer_sbuf_max);
}
static int fs_buffer_match(uint64_t key, uint32_t width, uint32_t height, uint32_t count, int indirect_or_mesh) {
    if (g_fs_buffer_count && (indirect_or_mesh || count != g_fs_buffer_count)) return 0;
    if (!g_fs_buffer_key || key != g_fs_buffer_key || width != g_fs_buffer_w || height != g_fs_buffer_h ||
        g_fs_buffer_last == g_tex_frame || g_fs_buffer_seen >= g_fs_buffer_frames || g_fs_buffer_copies >= 64) return 0;
    if (g_fs_buffer_seen && (g_tex_frame < g_fs_buffer_start || g_tex_frame - g_fs_buffer_start >= g_fs_buffer_frames)) return 0;
    if (!g_fs_buffer_seen) g_fs_buffer_start = g_tex_frame;
    g_fs_buffer_last = g_tex_frame; g_fs_buffer_seen++;
    return 1;
}

// DM_VK_RATE_DUMP=n (live, diagnostic): the shading rate image the game bound last (hle_nvn.c nvnCommandBufferBindShadingRateImage, which draws nothing with it) is
// copied back n times, one submission apart, and each copy logged as a histogram of its texels' values (with a coarse 16-column map of the first copy). The game's
// rate image is GPU-written, so the pool memory the CPU sees does not hold it
static tex_t g_rate_tex; static _Atomic uint64_t g_rate_seq; static pthread_mutex_t g_rate_mu = PTHREAD_MUTEX_INITIALIZER;
void vk_rate_note(const void *tex) { static int on = -1; if (on < 0) { const char *e = getenv("DM_VK_RATE_DUMP"); on = e != NULL; } if (!on && !getenv("DM_VK_RATE_DUMP")) return; on = 1;
    pthread_mutex_lock(&g_rate_mu); memcpy(&g_rate_tex, tex, sizeof g_rate_tex); pthread_mutex_unlock(&g_rate_mu); atomic_fetch_add(&g_rate_seq, 1); }
static void rate_dump_poll(void) {
    static struct { VkBuffer b; VkDeviceMemory m; void *p; uint64_t epoch; uint32_t w, h, bpp; int fmt, done; } r;
    if (r.epoch && vk_fence_done() >= r.epoch) {   // a copy landed: its histogram
        const uint8_t *q = r.p; uint32_t hist[256] = {0}, n = r.w * r.h; for (uint32_t i = 0; i < n; i++) hist[q[(size_t)i * r.bpp]]++;
        char b[1200]; int k = 0; for (int v = 0; v < 256 && k < 1100; v++) if (hist[v]) k += snprintf(b + k, sizeof b - (size_t)k, " %d:%u", v, hist[v]);
        VKLOG("rate image %ux%u fmt %d (%u bytes a texel, first byte counted): values%s", r.w, r.h, r.fmt, r.bpp, b);
        if (!r.done++) for (uint32_t y = 0; y < r.h; y += 3) { char l[200]; int m = 0; for (uint32_t x = 0; x < r.w && m < 190; x += 3) m += snprintf(l + m, sizeof l - (size_t)m, "%x", q[((size_t)y * r.w + x) * r.bpp] & 15); VKLOG("rate image row %2u: %s", y, l); }
        r.epoch = 0; }
    const char *e = getenv("DM_VK_RATE_DUMP"); int left = e ? atoi(e) : 0;
    if (left <= 0 || r.epoch || !atomic_load(&g_rate_seq)) return;
    tex_t t; pthread_mutex_lock(&g_rate_mu); memcpy(&t, &g_rate_tex, sizeof t); pthread_mutex_unlock(&g_rate_mu);
    vkimg_t *im = vk_tex(&t); if (!im || !im->img) { VKLOG("rate image: no Vulkan image for it"); char z[8]; snprintf(z, sizeof z, "%d", left - 1); setenv("DM_VK_RATE_DUMP", z, 1); return; }
    uint32_t bpp = im->fmt == VK_FORMAT_R8_UINT || im->fmt == VK_FORMAT_R8_UNORM || im->fmt == VK_FORMAT_R8_SINT ? 1 : im->fmt == VK_FORMAT_R16_UINT || im->fmt == VK_FORMAT_R8G8_UINT ? 2 : 4;
    if (!r.b || r.w != im->w || r.h != im->h || r.bpp != bpp) {
        if (r.b) { vkUnmapMemory(V.dev, r.m); vkDestroyBuffer(V.dev, r.b, NULL); vkFreeMemory(V.dev, r.m, NULL); r.b = VK_NULL_HANDLE; }
        r.w = im->w; r.h = im->h; r.bpp = bpp;
        VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, (VkDeviceSize)r.w * r.h * bpp, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
        VKCHK(vkCreateBuffer(V.dev, &bi, NULL, &r.b)); VkMemoryRequirements rq; vkGetBufferMemoryRequirements(V.dev, r.b, &rq);
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, rq.size, vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0)};
        VKCHK(vkAllocateMemory(V.dev, &ai, NULL, &r.m)); VKCHK(vkBindBufferMemory(V.dev, r.b, r.m, 0)); VKCHK(vkMapMemory(V.dev, r.m, 0, VK_WHOLE_SIZE, 0, &r.p)); }
    r.fmt = im->fmt;
    VkCommandBuffer cb = vk_cmd(); vk_img_barrier_all(cb);
    VkBufferImageCopy c = {0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {r.w, r.h, 1}};
    vkCmdCopyImageToBuffer(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, r.b, 1, &c); vk_img_barrier_all(cb);
    r.epoch = mtl_last_fence() + 1;
    char z[8]; snprintf(z, sizeof z, "%d", left - 1); setenv("DM_VK_RATE_DUMP", z, 1);
}
static void x_read(void);
// DM_VK_XREAD_PRESENT=1 (start-up; off by default): the live env rows x_read polls (about 70 getenv calls, each a linear scan of the environment) are read once a
// present instead of at the end of every submission (OoT village: ~9 submissions a frame; getenv was 3.7% of the replay thread's samples, P1 2026-12-02). Live switches
// then take effect up to one frame later; g_sub_pass, which x_read also resets, is still reset every submission
static void x_read_sub(void) {
    const int per_present = 1;
    static uint64_t last = UINT64_MAX;
    if (per_present && last == g_tex_frame) { g_sub_pass = 0; g_order_pending = g_order_check = 0; return; }   // (the per-submission resets of x_read)
    last = g_tex_frame; x_read();
}
static void x_read(void) { { extern void vk_tsg_poll(void) __attribute__((weak)); if (vk_tsg_poll) vk_tsg_poll(); } rate_dump_poll(); content_env(); light_diag_poll(); original_index_read(); set_profile_poll(); cs_trace_poll(); fs_buffer_poll();
    { const char *e = getenv("DM_VK_POOL_STRICT"); g_pool_strict = e && atoi(e); }
    { const char *e = getenv("DM_VK_POOL_DUMMY"); int lo, hi; if (e && sscanf(e, "%d-%d", &lo, &hi) == 2) g_pdum_lo = lo, g_pdum_hi = hi; else g_pdum_lo = -1; }
    { const char *e = getenv("DM_VK_POOL_DUMMY_KINDS"); g_pdum_kinds = e ? (unsigned)strtoul(e, NULL, 0) : 0;   // bits 0-3: 2D, 2D array, cube, 3D tables
      g_pdum_nf = 0; for (const char *q = getenv("DM_VK_POOL_DUMMY_FMT"); q && *q && g_pdum_nf < 16;) { char *n; unsigned long v = strtoul(q, &n, 16); if (n == q) break; g_pdum_f[g_pdum_nf++] = (uint32_t)v; q = *n ? n + 1 : n; } }
    { const char *e = getenv("DM_VK_UPSCALER_DIAG"); int n = e ? atoi(e) : 0; if (n < 0) n = 0; if (n > 256) n = 256;
      if (!n) g_up_diag_left = 0; else if (n != g_up_diag_request) g_up_diag_left = n;
      g_up_diag_request = n; }
 const char *c = getenv("DM_VK_CB_DRAWS"); g_x_cbdraws = c ? atoi(c) : 128; g_sub_pass = 0;
    { const char *e = getenv("DM_VK_GMEM_LOG"); g_gmem_log = e && atoi(e); }
    { const char *e = getenv("DM_VK_INDIRECT_TOUCH"); int mode = e ? atoi(e) : 0; if (mode != 1 && mode != 2) mode = 0;
      if (mode != g_indirect_touch) VKLOG("indirect transfer touch mode %d (diagnostic: 0 off, 1 split and read, 2 split only)", mode); g_indirect_touch = mode; }
    const char *fy = getenv("DM_VK_FLIPY"); g_flipy = !(fy && !atoi(fy));   // on unless DM_VK_FLIPY=0
    if (g_x_listpasses) { g_x_listpasses = 0; setenv("DM_VK_TRACE_PASS", "-1", 1); }
    const char *tp = getenv("DM_VK_TRACE_PASS"); g_x_tracepass = tp ? atoi(tp) : -1;
    { const char *e = getenv("DM_VK_ORDER_KEEP"); long m = e ? strtol(e, NULL, 0) : DM_GAME_ORDER_KEEP; g_order_keep = m == 1 ? 0x7 : (int)(m & 0x27); g_order_pending = g_order_check = 0; }
    { static uint64_t until; static int done; const char *la = getenv("DM_VK_LIST_AT");   // DM_VK_LIST_AT=<present>: the pass list of every submission over two presents from there
      if (la && !done && g_tex_frame >= (uint64_t)atoll(la)) { done = 1; until = g_tex_frame + 2; }
      // DM_VK_LIST_FILE=<path>: the same list when that file appears (checked every 10 presents; removed when taken), for a screen reached by hand at an unknown present.
      // Its lines: a number lists that many presents (at most 600); KEY=VALUE sets that environment variable from now on (the live switches: DM_VK_PASSDUMP and its
      // companions, where Android has no DM_CTL); an empty file lists 2 presents
      { static uint64_t polled; const char *lf = getenv("DM_VK_LIST_FILE");
        if (lf && *lf && g_tex_frame >= polled + 10) { polled = g_tex_frame; FILE *f = fopen(lf, "r");
          if (f) { char line[256]; int n = -1, envs = 0;
            while (fgets(line, sizeof line, f)) { line[strcspn(line, "\r\n")] = 0; char *eq = strchr(line, '=');
              if (eq && eq != line) { *eq = 0; setenv(line, eq + 1, 1); envs++; VKLOG("list file: %s=%s", line, eq + 1); } else if (*line) n = atoi(line); }
            fclose(f); if (n < 0) n = envs ? 0 : 2; if (n > 600) n = 600;
            if (!unlink(lf) && n > 0) until = g_tex_frame + (uint64_t)n; } } }
      if (until && g_tex_frame < until) { g_x_tracepass = -2; g_x_listpasses = 1; g_lst_nrd = 0; VKLOG("--- submission at present %llu", (unsigned long long)g_tex_frame); } }
    { const char *w = getenv("DM_VK_WATCH"); static char last[40]; if (!w || !*w || !strcmp(w, "0")) g_watch_off = -1;
      else if (strcmp(w, last)) { g_watch_off = strtoll(w, NULL, 16); const char *h = strchr(w, '#'); g_watch_n = h ? atoi(h + 1) : 20; }
      snprintf(last, sizeof last, "%s", w ? w : ""); }
    { const char *w = getenv("DM_VK_UBO_LOG"); static char last[40]; if (!w || !*w || !strcmp(w, "0")) g_ubolog_key = 0;
      else if (strcmp(w, last)) { char *cm; g_ubolog_key = strtoull(w, &cm, 16); g_ubolog_key2 = *cm == ',' ? strtoull(cm + 1, NULL, 16) : 0; const char *h = strchr(w, '#'); g_ubolog_n = h ? atoi(h + 1) : 40; }
      snprintf(last, sizeof last, "%s", w ? w : ""); }
    if (g_x_traceframe_on) { g_x_traceframe_on = 0; setenv("DM_VK_TRACE_FRAME", "", 1); }   // one submission traced
    { const char *tf = getenv("DM_VK_TRACE_FRAME"); snprintf(g_x_traceframe, sizeof g_x_traceframe, "%s", tf && strcmp(tf, "0") ? tf : ""); }
    { const char *tz = getenv("DM_VK_TRACE_SIZE"); snprintf(g_x_tracesize, sizeof g_x_tracesize, "%s", tz ? tz : ""); } const char *e; g_x_nobar = (e = getenv("DM_VK_X_NOBAR")) && atoi(e); g_x_depth = (e = getenv("DM_VK_X_DEPTH")) && atoi(e); g_x_color = (e = getenv("DM_VK_X_COLOR")) && atoi(e);
    { int mode = (e = getenv("DM_VK_FAST_STORAGE")) ? atoi(e) : 1; if (mode < 0 || mode > 2) mode = 1;
      if (mode != g_fast_storage) { fd_storage_report(); VKLOG("fast storage mode: %d -> %d at present %llu (0 canonical, 1 refresh, 2 checked canonical)", g_fast_storage, mode, (unsigned long long)g_tex_frame); g_fast_storage = mode; } }
    fd_storage_report();
    { int mode = !((e = getenv("DM_VK_VB_BATCH")) && !atoi(e));
      if (mode != g_vb_batch) { vb_batch_report(1); VKLOG("vertex buffer batch mode: %d -> %d at present %llu", g_vb_batch, mode, (unsigned long long)g_tex_frame); g_vb_batch = mode; } }
    vb_batch_report(0);
    { int mode = !((e = getenv("DM_VK_TABLE_FAST_DRAW")) && !atoi(e));
      static int acknowledged = -1;
      if (mode != acknowledged) { table_fast_report(1); VKLOG("table fast draw mode: %d -> %d at present %llu (0 canonical tables, 1 validated pool-only native draws)", acknowledged, mode, (unsigned long long)g_tex_frame); acknowledged = g_table_fast_draw = mode; } }
    table_fast_report(0);
    g_drv_compact = !((e = getenv("DM_VK_DRV_COMPACT")) && !atoi(e)); g_buffer_memo = !((e = getenv("DM_VK_BUFFER_MEMO")) && !atoi(e));
    g_x_nosetc = (e = getenv("DM_VK_X_NOSETC")) && atoi(e) == 1; g_x_nosetc_bits = e ? atoi(e) & ~1 : 0; g_x_nodrvc = (e = getenv("DM_VK_X_NODRVC")) && atoi(e); g_x_landcut = (e = getenv("DM_VK_X_LANDCUT")) && atoi(e);
    g_x_nodispbar = (e = getenv("DM_VK_X_NODISPBAR")) && atoi(e);
    g_ubo_bounds = !((e = getenv("DM_VK_UBO_BOUNDS")) && !atoi(e));
    g_x_nokeep = (e = getenv("DM_VK_X_NOKEEP")) && atoi(e); g_x_nobc = (e = getenv("DM_VK_X_NOBC")) && atoi(e); g_x_noshc = (e = getenv("DM_VK_X_NOSHC")) && atoi(e); g_x_cutany = (e = getenv("DM_VK_X_CUTANY")) && atoi(e); g_x_nogs = (e = getenv("DM_VK_X_NOGS")) && atoi(e); g_spv_alt = (e = getenv("DM_VK_SPV_ALT")) && atoi(e); g_idlog[0] = g_idlog[1] = -1; if ((e = getenv("DM_VK_ID_LOG")) && *e) { char *nx; g_idlog[0] = (int)strtol(e, &nx, 0); if (*nx == ',') g_idlog[1] = (int)strtol(nx + 1, NULL, 0); } { static int prev = -1; void idlog_state(void); if (g_idlog[0] != prev) { prev = g_idlog[0]; if (prev >= 0) idlog_state(); } } g_spv_key = (e = getenv("DM_VK_SPV_KEY")) ? strtoull(e, NULL, 16) : 0; g_rd_touch = !((e = getenv("DM_VK_RD_TOUCH")) && !atoi(e));
    { uint64_t key = (e = getenv("DM_VK_FDZ_FS")) ? strtoull(e, NULL, 16) : 0; if (key != g_fdz_fs) { g_fdz_fs = key; VKLOG("FDZ fragment diagnostic: %016llx (depth bias still excluded)", (unsigned long long)key); } }
    { uint64_t key = 0; int func = 0; char *end;
      if ((e = getenv("DM_VK_DEPTH_FUNC_FS")) && *e) { key = strtoull(e, &end, 16); if (*end == ':') { long f = strtol(end + 1, &end, 0); if (!*end && f >= 1 && f <= 8) func = (int)f; } if (!func) key = 0; }
      if (!key) func = 0;
      if (key != g_depth_func_fs || func != g_depth_func) { g_depth_func_fs = key; g_depth_func = func; VKLOG("depth function diagnostic: %016llx func %d (depth enable/write unchanged)", (unsigned long long)key, func); } }
    g_lrz_touch = (e = qcwa_env("DM_VK_LRZ_TOUCH")) ? atoi(e) : !V.turnip; if (g_lrz_touch == 1) g_lrz_touch = LRZ_ALL;   /* 0 none, 1 all, else LRZ_* bits */ g_fdz = (e = qcwa_env("DM_VK_FDZ")) ? atoi(e) != 0 : !V.turnip; g_xfb_on = !((e = getenv("DM_VK_XFB")) && !atoi(e));
    e = getenv("DM_VK_PASS_BUDGET");
    g_split_budget = !e ? 3u : (e[0] >= '1' && e[0] <= '3' && !e[1] ? (unsigned)(e[0] - '0') : 0u);
    g_split_gs_depth = (e = getenv("DM_VK_PASS_SPLIT_GS_DEPTH")) && !strcmp(e, "1");
    g_pace = !((e = getenv("DM_VK_PART_PACE")) && !atoi(e)); g_psplit = (e = getenv("DM_VK_PASS_SPLIT")) ? atoi(e) : 0; g_setsplit = (e = getenv("DM_VK_SETSPLIT")) && atoi(e); g_x_inflkeep = (e = getenv("DM_VK_UBD_KEEP")) && atoi(e); { extern int g_bar_dedup; g_bar_dedup = !((e = getenv("DM_VK_BAR_DEDUP")) && !atoi(e)); } { extern int g_memo_log; g_memo_log = !((e = getenv("DM_VK_MEMO_LOG")) && !atoi(e)); } { extern int g_gpl_dyn_memo; g_gpl_dyn_memo = !((e = getenv("DM_VK_GPL_DYN_MEMO")) && !atoi(e)); } g_ubd_heap = !((e = getenv("DM_VK_UBD_HEAP")) && !atoi(e)); g_pool_slots = !((e = getenv("DM_VK_POOL_SLOTS")) && !atoi(e)); g_psplit_depth = (e = getenv("DM_VK_PASS_SPLIT_DEPTH")) && atoi(e);
    g_x_rdkeep = (e = getenv("DM_VK_X_RDKEEP")) && atoi(e); g_vbound = !((e = getenv("DM_VK_VBOUND")) && !atoi(e)); g_x_logfs = (e = getenv("DM_VK_LOG_FS")) ? strtoull(e, NULL, 16) : 0; g_x_flatfs = 0; if ((e = getenv("DM_VK_X_FLAT_FS")) && *e) { char *nx; g_x_flatfs = strtoull(e, &nx, 16); g_x_flatfs_mode = *nx == ':' ? (int)strtol(nx + 1, NULL, 0) : 7; }
    g_x_cutfs = (e = getenv("DM_VK_X_CUT_AFTER_FS")) ? strtoull(e, NULL, 16) : 0;
    g_x_nflat = 0; if ((e = getenv("DM_VK_X_FLAT_VS"))) for (char *q = (char *)e; *q && g_x_nflat < 8; ) { char *nx; uint64_t v = strtoull(q, &nx, 16); if (nx == q) break; int m = 7; if (*nx == ':') m = (int)strtol(nx + 1, &nx, 10); g_x_flat_mode[g_x_nflat] = m; g_x_flat[g_x_nflat++] = v; q = *nx ? nx + 1 : nx; } g_samp_snap = !((e = getenv("DM_NVN_SAMP_SNAP")) && !atoi(e)); g_lin_back = !((e = getenv("DM_VK_LIN_BACK")) && !atoi(e)); g_async_pipe = !((e = getenv("DM_VK_ASYNC_PIPE")) && !atoi(e)); { extern volatile int g_vk_samp_log; if ((e = getenv("DM_VK_SAMP_LOG")) && atoi(e) > 0) { g_vk_samp_log = atoi(e); setenv("DM_VK_SAMP_LOG", "0", 1); } } g_x_nosetmemo = (e = getenv("DM_VK_X_NOSETMEMO")) && atoi(e); g_x_setverify = (e = getenv("DM_VK_X_SETVERIFY")) && atoi(e);
    g_x_nskipvs = 0; for (const char *q = getenv("DM_VK_X_SKIPVS"); q && *q && g_x_nskipvs < 8;) { char *n; uint64_t v = strtoull(q, &n, 16); if (n == q) break; if (v) g_x_skipvs[g_x_nskipvs++] = v; q = *n ? n + 1 : n; } }
// ---------------- conditional rendering (profile render_cond) ----------------
// As nvn_mtl.m (OP_RENDER_COND): SetRenderEnableConditional draws while the 64-bit counters of the reports at addr and addr + 16 are equal / differ, until SetRenderEnable(true).
// Evaluated on the CPU at replay from the records in memory: a report replayed earlier in this submission is not written yet (that happens when the GPU completes), so a timestamp
// one counts with its known counter 0 (vk_sub_complete writes 0 there under the key) and any other one is unknown, which keeps drawing, until the GPU has completed
// its submission and the counter is in memory (g_rc_occ). Inside a block evaluated false, draws and
// clears are dropped. Mario vs. Donkey Kong (gsys, as Tears of the Kingdom and Animal Crossing) clears its HDR scene target under such a condition after lighting it: drawn
// anyway, its levels were black under the HUD
// Upstream ea0c98df3 / 04419bc25 (port): a timestamp report's known counter outlives the submission that replayed it until the GPU has completed that submission (vk_fence_done):
// a later submission's condition, replayed while the report's bytes are not written yet, read the old ones (with DM_NVN_ASYNC or a GPU behind, the next submission is replayed
// before the last one completes). A later buffer write over a known report (copy, fill, inline update) makes it unknown again (keeps drawing). DM_VK_RC_KEEP=0 (start-up): per
// submission, as before. Render-enable state belongs to the NVN queue upstream and survives its submissions: DM_VK_RC_QUEUE=1 (start-up; off by default here) keeps g_rc_skip per
// queue across submissions instead of clearing it at each
static int g_rc_skip;   // a render-enable block evaluated false is active
#define RC_PEND 256
static struct { uint64_t addr, fence; int kind; } g_rc_pend[RC_PEND]; static int g_rc_npend;   // reports replayed and not yet landed: kind 1 = timestamp (counter 0), 2 = another counter or overwritten (unknown); fence: the submission's
static int rc_keep(void) { static int on = -1; if (on < 0) { const char *e = getenv("DM_VK_RC_KEEP"); on = !(e && *e == '0'); } return on; }
static int rc_queue_on(void) { static int on = -1; if (on < 0) { const char *e = getenv("DM_VK_RC_QUEUE"); on = e && *e == '1'; if (on) VKLOG("DM_VK_RC_QUEUE=1: render-enable state kept per queue across submissions"); } return on; }
static uint64_t g_rc_lo = ~0ull, g_rc_hi;   // the pending reports' address range [lo, hi): a buffer write outside it (nearly every uniform update) skips the walk (droidplay 6f51e15d's idea, rc_pend.h)
static void rc_overwrite(uint64_t d, uint64_t n) {   // a buffer write replayed over [d, d + n): reports there are unknown until it lands
    if (d >= g_rc_hi || d + n <= g_rc_lo) return;
    for (int i = 0; i < g_rc_npend; i++) if (g_rc_pend[i].addr < d + n && d < g_rc_pend[i].addr + 16) { g_rc_pend[i].kind = 2; g_rc_pend[i].fence = mtl_last_fence() + 1; }
}
// Addresses written by a non-timestamp report, with the submission of the latest one: a condition on one keeps drawing until that submission's reports have landed, then reads
// the counter the GPU wrote. They were unknown for good, so a game that culls by occlusion queries drew everything: Ocarina of Time's main pass in Kokiri Forest drew up to
// 958 draws (8.6 ms of GPU, Odin 3) where it draws at most 178 (3.1 ms) with its own results, 112,569 of 155,344 conditions in 300 frames evaluating false. A set that grows: the fixed 4096-slot table this was filled up in The Legend of
// Zelda: Ocarina of Time (its reports move through their buffer as the camera turns), after which every report and every condition walked all 4096 slots (0.9 s of the
// replay thread's 4.4 s over 8 s of camera turns, Odin 3) and new addresses were no longer recorded. Replay thread only
static nvn_hmap g_rc_occ = {.klen = 8};
static void rc_occ_add(uint64_t a) {   // the value: the submission that writes it (as rc_note's fence)
    if (nvn_hm_put(&g_rc_occ, &a, (void *)(uintptr_t)(mtl_last_fence() + 1))) return;
    if (g_rc_occ.n >= 4096 && !(g_rc_occ.n & (g_rc_occ.n - 1))) VKLOG("render conditions: %u addresses written by occlusion reports so far", g_rc_occ.n);
}
static uint64_t rc_occ_fence(uint64_t a) { return (uint64_t)(uintptr_t)nvn_hm_get(&g_rc_occ, &a); }
static void rc_note(uint64_t a, int kind) {
    if (kind == 2) rc_occ_add(a);
    uint64_t f = mtl_last_fence() + 1;   // the submission being replayed (as OP_FENCE_SYNC)
    for (int i = 0; i < g_rc_npend; i++) if (g_rc_pend[i].addr == a) { g_rc_pend[i].kind = kind; g_rc_pend[i].fence = f; return; }
    if (kind == 2) return;   // (g_rc_occ holds it. Appended here too, a frame's occlusion reports filled the table and a timestamp report after them was not noted: Ocarina of
                             // Time clears its 768x432 refraction target under such a condition at each bind, reports once, and the later clears wiped the scene copy: opaque water)
    if (g_rc_npend < RC_PEND) { g_rc_pend[g_rc_npend].addr = a; g_rc_pend[g_rc_npend].fence = f; g_rc_pend[g_rc_npend++].kind = kind; if (a < g_rc_lo) g_rc_lo = a; if (a + 16 > g_rc_hi) g_rc_hi = a + 16; }
    else { static int said; if (!said) { said = 1; VKLOG("render conditions: more than %d timestamp reports pending, the rest are unknown until they land", RC_PEND); } }
}
static int rc_value(uint64_t a, uint64_t *v) {   // 0 = unknown at replay time
    uint64_t done = vk_reports_fence_done(), of = rc_occ_fence(a);
    if (of > done) return 0;
    for (int i = g_rc_npend - 1; i >= 0; i--) if (g_rc_pend[i].addr == a && g_rc_pend[i].fence > done) { if (g_rc_pend[i].kind != 1) return 0; *v = 0; return 1; }
    *v = *(const volatile uint64_t *)(uintptr_t)a; return 1;
}
static void render_cond(const p_render_cond *rc) {
    if (rc->mode >= 2) { g_rc_skip = rc->mode == 3; return; }
    uint64_t x = 0, y = 0; int known = rc_value(rc->addr, &x) & rc_value(rc->addr + 16, &y);
    g_rc_skip = known && (rc->mode ? x == y : x != y);
    if (g_x_tracepass == -2) { int k0 = -1, k1 = -1; uint64_t f0 = 0, f1 = 0; for (int i = 0; i < g_rc_npend; i++) { if (g_rc_pend[i].addr == rc->addr) { k0 = g_rc_pend[i].kind; f0 = g_rc_pend[i].fence; } if (g_rc_pend[i].addr == rc->addr + 16) { k1 = g_rc_pend[i].kind; f1 = g_rc_pend[i].fence; } }
        VKLOG("--- render condition mode %d at %#llx: %s (%s), memory %llu / %llu, reports done to %llu, occlusion fence %llu / %llu, pending kind %d fence %llu / kind %d fence %llu", rc->mode, (unsigned long long)rc->addr, g_rc_skip ? "skip" : "draw", known ? "known" : "unknown",
            (unsigned long long)*(const volatile uint64_t *)(uintptr_t)rc->addr, (unsigned long long)*(const volatile uint64_t *)(uintptr_t)(rc->addr + 16), (unsigned long long)vk_reports_fence_done(), (unsigned long long)rc_occ_fence(rc->addr), (unsigned long long)rc_occ_fence(rc->addr + 16), k0, (unsigned long long)f0, k1, (unsigned long long)f1); }
}

// Start at slot selection. Resetting these counters in vk_exec_reset
// loses both slot waits and any pool synchronization at submission start.
static uint64_t nested_tex, prof_setup, prof_exec0;
void vk_prof_begin(void) {
    const char *enabled = getenv("DM_VK_PROF_SLOW");
    g_prof_on = enabled && atoi(enabled);
    if (!g_prof_on) { g_prof_t0 = 0; return; }
    extern uint64_t g_pkg_ns, g_pkg_n;
    memset(g_prof_ns, 0, sizeof g_prof_ns);
    memset(g_prof2_ns, 0, sizeof g_prof2_ns);
    memset(g_prof3_ns, 0, sizeof g_prof3_ns);
    nested_tex = prof_setup = 0;
    g_prof_dq0 = vk_dq_wait_ns();
    g_prof_t0 = tick();
    g_prof_pkg0 = g_pkg_ns;
    g_prof_npkg0 = g_pkg_n;
    g_prof_pipes0 = g_vkst.pipes_built;
    prof_exec0 = g_vkst.ns_exec;
}
void vk_exec_reset(void) {   // a new submission: NVN state does not carry over between command buffers, the replay starts from the defaults
    mesh_submission_begin();
    mesh_drops_poll();   // mtl_sub_begin already retired and rewound this physical slot
    static int inited; if (!inited) { inited = 1; state_reset(); crash_add_note_hook(build_dump); prewarm_start(); compute_warm_start(); }
    if (rc_keep() && g_rc_npend) {   // reports whose submission has not completed keep what is known of them (above)
        uint64_t done = vk_reports_fence_done(); int n = 0;
        g_rc_lo = ~0ull; g_rc_hi = 0;
        for (int i = 0; i < g_rc_npend; i++) if (g_rc_pend[i].fence > done) { if (g_rc_pend[i].addr < g_rc_lo) g_rc_lo = g_rc_pend[i].addr; if (g_rc_pend[i].addr + 16 > g_rc_hi) g_rc_hi = g_rc_pend[i].addr + 16; g_rc_pend[n++] = g_rc_pend[i]; }
        g_rc_npend = n;
    } else { g_rc_npend = 0; g_rc_lo = ~0ull; g_rc_hi = 0; }
    if (nvn_logical_queues_on()) { /* persistent state restored by mtl_queue_activate */ }
    else if (rc_queue_on()) {   // render-enable state per NVN queue (mtl_queue_activate, gfx_common.c), saved at the next submission's start
        extern uint64_t g_nvn_active_queue; enum { RCQ = 16 }; static struct { uint64_t serial; int skip; } q[RCQ]; static uint64_t cur; static unsigned nq;
        if (cur) { unsigned i = 0; while (i < nq && q[i].serial != cur) i++; if (i == nq && nq < RCQ) q[nq++].serial = cur; if (i < nq) q[i].skip = g_rc_skip; }
        cur = g_nvn_active_queue; g_rc_skip = 0; for (unsigned i = 0; i < nq; i++) if (q[i].serial == cur) g_rc_skip = q[i].skip;
    } else g_rc_skip = 0;
    { void vk_tex_release_drain(void); vk_tex_release_drain(); }   // Finalized textures' CPU-written marks that no queued job needs any more (gfx_vk_tex.c)
    S.pass_open = 0; S.bound_pipe = VK_NULL_HANDLE; g_cb_draws = 0; g_ord_parts = 0; g_psplit_now = 0; g_set_epoch++; x_read_sub();
    g_sub_hist[g_sub_hn++ % 8] = g_vkst.draws - g_sub_d0; g_sub_d0 = g_vkst.draws;   // (part_pace: the submission just ended)
    if (g_prof_on && g_prof_t0) prof_setup = tick() - g_prof_t0;
    { extern volatile int g_vk_samp_log; if (g_vk_samp_log > 0) VKLOG("submission begins (present %llu, thread %d)", (unsigned long long)g_tex_frame, (int)gettid()); }
}

// ---------------- render passes ----------------
// A pass is begun lazily: begin_pass() only sets it up (pass_open 2), and the first command that must run inside it begins it (pass_commit, pass_open 1).
// Until then a clear of a whole attachment becomes that attachment's load op, so a tiler clears in tile memory instead of loading the
// attachment from memory and clearing it with a draw; a pass that is set up and never used is dropped.
static VkRenderingAttachmentInfo P_ca[8], P_da, P_sa; static VkRenderingInfo P_ri; static int P_cleared; static int P_split;   // the pass goes on with the one before it (a DM_VK_PASS_SPLIT cut)
// NVN may bind one subresource in multiple colour slots while masking all but
// one writer. Separate Vulkan attachments would load/store the same image twice
// (MK8's full-resolution normals in slots 3/4), which can lose the writer's contents.
// Keep writable aliases and route inactive duplicates to the first writer, or
// the first slot when none writes. Distinct views/layers are never combined.
static VkImageView P_alias_views[8]; static uint8_t P_alias[8];
static uint32_t g_pruned_color;
static void color_alias_map(uint32_t n, const VkImageView views[8], uint32_t mask, uint8_t map[8]) {
    for (uint32_t i=0;i<8;i++) map[i]=(uint8_t)i;
    for (uint32_t i=0;i<n && i<8;i++) if (views[i] && map[i]==i) {
        uint32_t keep=i;
        for (uint32_t j=0;j<n && j<8;j++) if (views[j]==views[i] && ((mask>>(4*j))&15u)) {keep=j;break;}
        for (uint32_t j=0;j<n && j<8;j++) if (j!=keep && views[j]==views[i] && !((mask>>(4*j))&15u)) map[j]=(uint8_t)keep;
    }
}
static void bind_chmask(uint32_t mask) {
    if (g_pruned_color && mask) vk_end_pass();
    if (S.pass_open && mask!=S.chmask.mask) {
        uint8_t map[8];color_alias_map((uint32_t)S.ncol,P_alias_views,mask,map);
        if (memcmp(map,P_alias,sizeof map)) vk_end_pass();
    }
    S.chmask.mask=mask;
}

// Render passes. Adreno's driver spent about 40 µs in each vkCmdBeginRendering (a quarter of the replay thread in Xenoblade Chronicles 3's battles, 128 passes a
// frame); a VkRenderPass is made once per set of formats and load operations, and an imageless framebuffer once per set of attachment descriptions, and passes
// then begin with vkCmdBeginRenderPass (the battle's replay went from about 20 to 17.5 ms a frame). Pipelines are made against a compatible render pass (the same
// formats, every load operation LOAD). DM_VK_RP=0 (start-up): dynamic rendering
typedef struct { uint32_t ncol, cfmt[8], cload[8], dfmt, dload, sload, dstore, samples, cstore[8]; } rpkey;   // cstore: 0 (memset) STORE; DONT_CARE for slot 0's scratch (DM_VK_SLOT0_FILL)
typedef struct { VkRenderPass rp; uint32_t w, h, layers, n; struct { uint32_t usage, flags, w, h, layers, fmt, fmt2, fmt3, fmt4; } a[9]; } fbkey;   // fmt2..fmt4: a format-listed image's other formats (an imageless framebuffer names the image's whole list)
static nvn_hmap g_rps = {.klen = sizeof(rpkey)}, g_fbs = {.klen = sizeof(fbkey)}; static pthread_mutex_t g_rp_mu = PTHREAD_MUTEX_INITIALIZER;
// Without dynamic rendering (a Vulkan 1.1 / 1.2 device, V.has_dynrender) passes must be render pass objects, whatever DM_VK_RP says (vk_init refuses a device with neither)
static int rp_on(void) { static int on = -1; if (on < 0) { const char *e = getenv("DM_VK_RP"); on = V.has_imageless && (!V.has_dynrender || (e && atoi(e))); VKLOG("passes: %s", on ? "render pass objects with imageless framebuffers" : "dynamic rendering"); } return on; }
// A pass with no attachments at all (begin_pass, DM_VK_NOATT) is begun with dynamic rendering even where passes are render pass objects (an imageless framebuffer
// with no attachments was the first suspect for the hang below; it hung either way). Its pipelines are made the same way
static int noatt_dyn(uint32_t ncol, uint32_t dfmt) { return !ncol && !dfmt && V.has_dynrender; }
// DM_VK_NOATT=1 (start-up) runs them; off by default: with them run, Welcome Tour hung the GPU the same way as soon as its lobby began (both pass kinds; kgsl fault
// ids 2, the game alive at "-- FPS"), so the fault is in the draws themselves: vertex shaders be816c4f2431b602 / afe80dc02de844a6 (subgroup operations emulated as
// one-invocation subgroups) writing memory under rasterizer discard, 96x54, 2048x2048 and 1312x1312 viewports, about 76 draws a frame. Skipped, the lobby draws
// without visible loss, so what they compute (culling or skinning records, most likely) is not needed by what the host draws, or is covered by a fallback
static int noatt_on(void) { static int on = -1; if (on < 0) { const char *e = getenv("DM_VK_NOATT"); on = e ? atoi(e) : 0; } return on; }
// What those draws are (shaders read from the bundle, 2026-11-08): be816c4f2431b602 (and its variant 7ff0cbe988494368) culls one 80-byte instance record per vertex
// (s0 at c0 0x110) against the view, picks a bucket (clamped to c5[8].y) and appends the record to that bucket's list: a counter per bucket in s1 (c0 0x150, an atomic
// add, warp-aggregated with MATCH and a ballot) gives the slot, written at s2 (c0 0x160) + (bucket * c5[7].z + slot) * 80. afe80dc02de844a6 then copies the N = c5[8].x
// counters into the instance counts (+4) of N 20-byte indexed indirect records per vertex (s1 at c0 0x150), which the following indirect draws of the pass use. Neither has
// a loop that does not end (be816 has none, afe80's runs N times) and the one-invocation subgroup rewrite is exact for them (spirv-val clean): the GPU's view of what they
// address is what can fault: a counter never reset or counted more than once (slots past a bucket's room, instance counts past the records), a range outside the pools
// (bound to the 64 KB zero buffer), or the counters' reset not yet landed. So with DM_VK_NOATT=1 each such draw gets a pass of its own, with the deferred uniform updates
// landed before it (a draw sees them only through uniform bindings, not through storage buffers or indirect arguments) and a full barrier after it, as NVN runs them in order
// (DM_VK_NOATT_ISO=0, start-up: as before, the draws of a run share a pass and the updates stay deferred). DM_VK_NOATT_LOG=<n> (start-up): the first n such draws, and the
// first n indirect draws after them, logged with their storage and constant buffers as the CPU sees them (noatt_log). DM_VK_ROBUST=1 (gfx_vk_core.c): out-of-range accesses
// do not fault, to tell an out-of-range address from the rest
static int noatt_iso(void) { static int on = -1; if (on < 0) { const char *e = getenv("DM_VK_NOATT_ISO"); on = e ? atoi(e) : 1; } return on; }
static int noatt_log_n(void) { static int n = -1; if (n < 0) { const char *e = getenv("DM_VK_NOATT_LOG"); n = e ? atoi(e) : 0; } return n; }
static int g_noatt_open, g_noatt_logged, g_noatt_ind_logged;   // the open pass has no attachments (and is to end after its draw); draws logged so far
static int fmt_has_depth(uint32_t f) { return f && f != VK_FORMAT_S8_UINT; }
static int fmt_has_stencil(uint32_t f) { return f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_D32_SFLOAT_S8_UINT || f == VK_FORMAT_S8_UINT || f == VK_FORMAT_D16_UNORM_S8_UINT; }
static VkRenderPass rp_get(const rpkey *k) {
    pthread_mutex_lock(&g_rp_mu); VkRenderPass rp = nvn_hm_get(&g_rps, k);
    if (!rp) {
        VkAttachmentDescription2 ad[9]; VkAttachmentReference2 cr[8], dr; uint32_t na = 0;
        for (uint32_t i = 0; i < k->ncol; i++) {
            if (!k->cfmt[i]) { cr[i] = (VkAttachmentReference2){VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, NULL, VK_ATTACHMENT_UNUSED, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_ASPECT_COLOR_BIT}; continue; }
            ad[na] = (VkAttachmentDescription2){VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2, NULL, 0, (VkFormat)k->cfmt[i], (VkSampleCountFlagBits)k->samples, (VkAttachmentLoadOp)k->cload[i], (VkAttachmentStoreOp)k->cstore[i],
                VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL};
            cr[i] = (VkAttachmentReference2){VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, NULL, na++, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_ASPECT_COLOR_BIT};
        }
        if (k->dfmt) {
            int hd = fmt_has_depth(k->dfmt), hs = fmt_has_stencil(k->dfmt);
            ad[na] = (VkAttachmentDescription2){VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2, NULL, 0, (VkFormat)k->dfmt, (VkSampleCountFlagBits)k->samples,
                hd ? (VkAttachmentLoadOp)k->dload : VK_ATTACHMENT_LOAD_OP_DONT_CARE, hd ? (VkAttachmentStoreOp)k->dstore : VK_ATTACHMENT_STORE_OP_DONT_CARE,
                hs ? (VkAttachmentLoadOp)k->sload : VK_ATTACHMENT_LOAD_OP_DONT_CARE, hs ? (VkAttachmentStoreOp)k->dstore : VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL};
            dr = (VkAttachmentReference2){VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, NULL, na++, VK_IMAGE_LAYOUT_GENERAL, (hd ? VK_IMAGE_ASPECT_DEPTH_BIT : 0) | (hs ? VK_IMAGE_ASPECT_STENCIL_BIT : 0)};
        }
        VkSubpassDescription2 sd = {VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2, NULL, 0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, 0, NULL, k->ncol, cr, NULL, k->dfmt ? &dr : NULL, 0, NULL};
        VkRenderPassCreateInfo2 ci = {VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2, NULL, 0, na, ad, 1, &sd, 0, NULL, 0, NULL};
        if (vkCreateRenderPass2(V.dev, &ci, NULL, &rp)) { VKRED_ONCE(70, "vkCreateRenderPass2 failed"); rp = VK_NULL_HANDLE; } else nvn_hm_put(&g_rps, k, rp);
    }
    pthread_mutex_unlock(&g_rp_mu); return rp;
}
static VkRenderPass rp_compat(uint32_t ncol, const uint32_t *cfmt, uint32_t dfmt, uint32_t samples) {   // for pipelines: every load operation LOAD
    rpkey k; memset(&k, 0, sizeof k); k.ncol = ncol; for (uint32_t i = 0; i < ncol && i < 8; i++) { k.cfmt[i] = cfmt[i]; k.cload[i] = VK_ATTACHMENT_LOAD_OP_LOAD; }
    k.dfmt = dfmt; k.dload = k.sload = VK_ATTACHMENT_LOAD_OP_LOAD; k.dstore = VK_ATTACHMENT_STORE_OP_STORE; k.samples = samples ? samples : 1; return rp_get(&k);
}
static VkFramebuffer fb_get(const fbkey *k) {
    pthread_mutex_lock(&g_rp_mu); VkFramebuffer fb = nvn_hm_get(&g_fbs, k);
    if (!fb) {
        VkFramebufferAttachmentImageInfo ai[9]; VkFormat vf[9][4];
        for (uint32_t i = 0; i < k->n; i++) { uint32_t c[4] = {k->a[i].fmt, k->a[i].fmt2, k->a[i].fmt3, k->a[i].fmt4}, nf = 0;   // the image's list, without the unset entries (its own format first)
            for (int j = 0; j < 4; j++) if (c[j] || (j == 0 && !nf)) vf[i][nf++] = (VkFormat)c[j];
            ai[i] = (VkFramebufferAttachmentImageInfo){VK_STRUCTURE_TYPE_FRAMEBUFFER_ATTACHMENT_IMAGE_INFO, NULL, k->a[i].flags, k->a[i].usage, k->a[i].w, k->a[i].h, k->a[i].layers, nf, vf[i]}; }
        VkFramebufferAttachmentsCreateInfo aci = {VK_STRUCTURE_TYPE_FRAMEBUFFER_ATTACHMENTS_CREATE_INFO, NULL, k->n, ai};
        VkFramebufferCreateInfo ci = {VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, &aci, VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT, k->rp, k->n, NULL, k->w, k->h, k->layers};
        if (vkCreateFramebuffer(V.dev, &ci, NULL, &fb)) { VKRED_ONCE(71, "vkCreateFramebuffer failed"); fb = VK_NULL_HANDLE; } else nvn_hm_put(&g_fbs, k, fb);
    }
    pthread_mutex_unlock(&g_rp_mu); return fb;
}
// the attachments begin_pass found, for the render pass begin: each colour slot's (and the depth's) image, view, view format and layers, size at the view's level
static struct { vkimg_t *im; VkImageView v; uint32_t fmt, layers, w, h; } P_att[9];
// Exact-draw MRT measurement: no original shader input or output is modified.
static uint64_t g_mrt_key; static uint32_t g_mrt_mode; static int g_mrt_active, g_mrt_observer;
static void mrt_poll(uint64_t done_fence);
static void mrt_attach(void);


// Before a pass that goes on with a depth buffer (loads it), one texel of its depth is copied out: a transfer read makes Adreno's driver drop the buffer's
// low-resolution depth (LRZ), which it otherwise kept from earlier passes even within one command buffer. NEO's menu → field wipe drew whole 32x32 squares of
// its old frame brown for two frames (the overlay's tiles rejected); with the read, never. Copying the colour target out instead, or a barrier alone, did not help.
// Depth-only buffers too: 13 Sentinels: Aegis Rim draws its frame (206 sprites, depth test off) and then copies it to the window in one quad, both passes on one
// D32; the quad's second triangle came out as a checkerboard of stale bins in every frame (either diagonal; a command-buffer cut or this read cleared it, the
// depth attachment not loaded did not). write: the texel is also written back (unchanged), a transfer write. DM_VK_LRZ_TOUCH=0 (a DM_CTL "env" line) leaves both touches out
static void lrz_touch(vkimg_t *im, int write) {
    static VkBuffer b; static VkDeviceMemory m;
    if (!im || !(im->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) || im->samples > 1) return;   // (multisampled images cannot be copied to a buffer)
    if (!b) { VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, 256, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE};
        VKCHK(vkCreateBuffer(V.dev, &bi, NULL, &b)); VkMemoryRequirements rq; vkGetBufferMemoryRequirements(V.dev, b, &rq);
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, rq.size, vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)};
        VKCHK(vkAllocateMemory(V.dev, &ai, NULL, &m)); VKCHK(vkBindBufferMemory(V.dev, b, m, 0)); }
    extern uint64_t g_vk_nlrz; g_vk_nlrz++;
    VkCommandBuffer cb = vk_cmd();
    VkBufferImageCopy c = {0, 0, 0, {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1}, {0, 0, 0}, {1, 1, 1}};
    if ((g_lrz_touch & LRZ_CORNER) && im->w && im->h) c.imageOffset = (VkOffset3D){(int32_t)im->w - 1, (int32_t)im->h - 1, 0};
    vkCmdCopyImageToBuffer(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, b, 1, &c); vk_img_barrier_all(cb);   // (begin_pass's barrier already ordered it after the writes)
    if (write) { vkCmdCopyBufferToImage(cb, b, im->img, VK_IMAGE_LAYOUT_GENERAL, 1, &c); vk_img_barrier_all(cb); }
}
// The depth image of the last pass that had one. When a pass draws with another, that one gets the texel written back: Adreno otherwise applied its LRZ in later
// passes on other depth buffers and rejected whole triangles there. Xenoblade Chronicles 3's cloud layer (one 720-index dome drawn into a 200x112 target, its D32
// depth downsampled from the scene's 776x440 D24S8 by a shader writing gl_FragDepth) lost whole triangles while the camera turned and kept losing them with the
// camera still at some angles: a primitive-ID dump showed whole triangles missing, triangles reaching past the screen edge kept, the same with the dome's depth
// forced to a constant; the dome drawn with gl_FragDepth written (no LRZ for it) lost none in 47 frames. Reading the dome's depth buffer before its pass (the
// read above), or writing it back, did not help; writing back every depth buffer before every pass that loads one did (0 broken frames of 53 against 17 of 46,
// GPU +1 ms), as did writing back only the one a pass switches away from (0 genuine drops in about 140 frames, GPU +0.6-0.8 ms of 13-18)
static vkimg_t *g_lrz_prev;
void vk_lrz_forget(vkimg_t *im) { if (g_lrz_prev == im) g_lrz_prev = NULL; }   // an image dropped (gfx_vk_tex.c img_drop)
// 0: no pass could be begun (no render pass or framebuffer, and no dynamic rendering to fall back on): the caller records nothing that needs one
static void pass_journal_pass(const char *event);
// Omit LOAD-only colour targets from uncommitted single-sample depth passes when all colour channels are masked.
static void prune_masked_color(void) {
    if (S.pass_open != 2 || S.chmask.mask || S.samples != 1 || S.ms.a2c || g_mrt_active ||
        !(S.daspect & VK_IMAGE_ASPECT_DEPTH_BIT)) return;
    for (int i = 0; i < S.ncol; i++) if (P_ca[i].imageView &&
        (P_ca[i].loadOp != VK_ATTACHMENT_LOAD_OP_LOAD || P_ca[i].resolveImageView ||
         !P_att[i].im)) return;
    for (int i = 0; i < S.ncol; i++) if (P_ca[i].imageView) {
        g_pruned_color |= 1u << i;
        P_ca[i].imageView = VK_NULL_HANDLE; S.cfmt[i] = VK_FORMAT_UNDEFINED; P_att[i].im = NULL;
    }
}
static int pass_commit(void) {
    if (S.pass_open != 2) return S.pass_open == 1;
    vkimg_t *dim = S.daspect ? P_att[8].im : NULL;
    if ((g_lrz_touch & LRZ_SWITCH) && dim && g_lrz_prev && g_lrz_prev != dim) lrz_touch(g_lrz_prev, 1);
    if (dim) g_lrz_prev = dim;
    if ((g_lrz_touch & LRZ_READ) && dim && P_da.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD) lrz_touch(dim, 0);
    void vk_pass_ts(int end, uint32_t w, uint32_t h, uint32_t fmt, uint32_t draws); vk_pass_ts(0, 0, 0, 0, 0);
    if (rp_on() && !noatt_dyn(P_ri.colorAttachmentCount, P_ri.pDepthAttachment || P_ri.pStencilAttachment ? 1u : 0u)) {
        rpkey k; memset(&k, 0, sizeof k); k.ncol = P_ri.colorAttachmentCount; k.samples = S.samples ? S.samples : 1;
        fbkey fk; memset(&fk, 0, sizeof fk); VkImageView views[9]; VkClearValue cv[9]; uint32_t na = 0;
        for (uint32_t i = 0; i < k.ncol; i++) if (P_ca[i].imageView) {
            k.cfmt[i] = P_att[i].fmt; k.cload[i] = P_ca[i].loadOp; k.cstore[i] = P_ca[i].storeOp; cv[na] = P_ca[i].clearValue; views[na] = P_ca[i].imageView;
            fk.a[na].usage = P_att[i].im->usage; fk.a[na].flags = P_att[i].im->cflags; fk.a[na].w = P_att[i].w; fk.a[na].h = P_att[i].h; fk.a[na].layers = P_att[i].layers;
            fk.a[na].fmt = P_att[i].im->fixed_fmt ? (uint32_t)P_att[i].im->fmt : P_att[i].fmt; fk.a[na].fmt2 = (uint32_t)P_att[i].im->fmt2;
            fk.a[na].fmt3 = (uint32_t)P_att[i].im->fmt_cls[0]; fk.a[na].fmt4 = (uint32_t)P_att[i].im->fmt_cls[1]; na++; }   // (a format-listed image (DM_VK_UBWC): its whole list, as imageless framebuffers require)
        if (P_ri.pDepthAttachment || P_ri.pStencilAttachment) {
            k.dfmt = P_att[8].fmt; k.dload = P_da.loadOp; k.sload = P_sa.imageView ? P_sa.loadOp : VK_ATTACHMENT_LOAD_OP_DONT_CARE; k.dstore = P_da.storeOp;
            cv[na] = P_da.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR ? P_da.clearValue : P_sa.clearValue; if (P_sa.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) cv[na].depthStencil.stencil = P_sa.clearValue.depthStencil.stencil;
            views[na] = P_da.imageView;
            fk.a[na].usage = P_att[8].im->usage; fk.a[na].flags = P_att[8].im->cflags; fk.a[na].w = P_att[8].w; fk.a[na].h = P_att[8].h; fk.a[na].layers = P_att[8].layers; fk.a[na].fmt = P_att[8].fmt; na++; }
        VkRenderPass rp = rp_get(&k);
        fk.rp = rp_compat(k.ncol, k.cfmt, k.dfmt, k.samples); fk.w = P_ri.renderArea.extent.width; fk.h = P_ri.renderArea.extent.height; fk.layers = P_ri.layerCount; fk.n = na;
        VkFramebuffer fb = rp && fk.rp ? fb_get(&fk) : VK_NULL_HANDLE;
        if (fb) { VkRenderPassAttachmentBeginInfo abi = {VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO, NULL, na, views};
            VkRenderPassBeginInfo rbi = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, &abi, rp, fb, P_ri.renderArea, na, cv};
            vkCmdBeginRenderPass(vk_cmd(), &rbi, VK_SUBPASS_CONTENTS_INLINE); S.rp_pass = 1; }
        else if (V.has_dynrender) { vkCmdBeginRendering(vk_cmd(), &P_ri); S.rp_pass = 0; }
        else { VKRED_ONCE(76, "render pass or framebuffer failed without dynamic rendering: pass skipped"); return 0; }   // (still pass_open 2: vk_end_pass drops it)
    } else { vkCmdBeginRendering(vk_cmd(), &P_ri); S.rp_pass = 0; }
    S.pass_open = 1; g_vkst.passes++; g_sub_pass++; g_pass_wmem = 0;
    pass_journal_pass("begin");
    for (int i = 0; i < 9; i++) { vkimg_t *a = P_att[i].im; if (a && a->rt_last != g_tex_frame + 1) { a->rt_frames = a->rt_last == g_tex_frame ? a->rt_frames + 1 : 1; a->rt_last = g_tex_frame + 1; } }   // (async_pipe)
    { static int reset = -1; if (reset < 0) { const char *e = qcwa_env("DM_VK_PASS_BINDRESET"); reset = e && *e ? atoi(e) != 0 : !V.turnip; }
      if (reset) { extern uint64_t g_cmd_gen; g_cmd_gen++; } }   // the bind cache starts empty in each pass: Qualcomm's driver does not keep the state a pass's draws set for the next pass (XC3 drew its lighting black); Turnip keeps it, as Vulkan says
    if (g_x_tracepass == -2) { g_x_listpasses = 1; list_reads("before it, dispatches");
        char t[512]; int n = 0; static const char LO[] = "LCD";   // load ops: Load, Clear, Don't care; each attachment's image by pool offset
        for (uint32_t i = 0; i < P_ri.colorAttachmentCount; i++) if (P_ca[i].imageView && P_att[i].im) n += snprintf(t + n, sizeof t - n, " c%u=%llx:%c(%ux%u)", i, (unsigned long long)P_att[i].im->off, LO[P_ca[i].loadOp < 3 ? P_ca[i].loadOp : 2], P_att[i].im->w, P_att[i].im->h);
        if (P_ri.pDepthAttachment && P_att[8].im) n += snprintf(t + n, sizeof t - n, " d=%llx:%c(%ux%u)", (unsigned long long)P_att[8].im->off, LO[P_da.loadOp < 3 ? P_da.loadOp : 2], P_att[8].im->w, P_att[8].im->h);
        VKLOG("--- pass %d: %ux%u, colour formats %d %d, depth format %d;%s", g_sub_pass - 1, S.pass_w, S.pass_h, S.cfmt[0], S.cfmt[1], S.dfmt, t); }
    if (g_x_traceframe[0]) {   // DM_VK_TRACE_FRAME=WxH[:fmt[:fmt]] (live): trace every pass of the next submission whose targets match (a whole effect chain in one log)
        char b[48]; snprintf(b, sizeof b, "%ux%u:%d:%d", S.pass_w, S.pass_h, S.cfmt[0], S.cfmt[1]);
        g_x_tracepass = !strncmp(b, g_x_traceframe, strlen(g_x_traceframe)) ? g_sub_pass - 1 : -1; g_x_traceframe_on = 1; }
    if (g_x_tracesize[0] && g_x_tracepass < 0) {   // DM_VK_TRACE_SIZE=WxH[:format[:format]] (live): trace the next pass whose first colour target is that (passes are numbered anew each frame)
        char b[48]; snprintf(b, sizeof b, "%ux%u:%d:%d", S.pass_w, S.pass_h, S.cfmt[0], S.cfmt[1]);
        const char *h = strchr(g_x_tracesize, '#'); size_t l = h ? (size_t)(h - g_x_tracesize) : strlen(g_x_tracesize);   // #n: the (n+1)th such pass
        const char *at = strchr(g_x_tracesize, '@'); if (at && (size_t)(at - g_x_tracesize) < l) l = (size_t)(at - g_x_tracesize);   // @p: only the submission's pass p (WxH@p)
        if (!strncmp(b, g_x_tracesize, l) && (!at || atoi(at + 1) == g_sub_pass - 1)) { if (h && atoi(h + 1) > 0) { snprintf(g_x_tracesize + l, sizeof g_x_tracesize - l, "#%d", atoi(h + 1) - 1); setenv("DM_VK_TRACE_SIZE", g_x_tracesize, 1); }
            else { g_x_tracepass = g_sub_pass - 1; g_x_tracesize[0] = 0; setenv("DM_VK_TRACE_SIZE", "", 1); } } }
    { extern void vk_tsg_begin(void) __attribute__((weak)); if (vk_tsg_begin) vk_tsg_begin(); }
    if (g_x_tracepass >= 0 && g_sub_pass - 1 == g_x_tracepass) VKLOG("=== traced pass %d: %ux%u, colour formats %d %d, depth format %d", g_x_tracepass, S.pass_w, S.pass_h, S.cfmt[0], S.cfmt[1], S.dfmt); g_pass_draws = 0; g_pass_bb[0] = g_pass_bb[1] = INT32_MAX; g_pass_bb[2] = g_pass_bb[3] = INT32_MIN;
    return 1;
}
void vk_ubd_land(VkCommandBuffer cb); int vk_ubd_shadow(uint64_t a, uint64_t n, VkBuffer *buf, VkDeviceSize *off); void vk_ubd_read(uint64_t a, uint64_t n, uint8_t *dst);
// DM_VK_PASSDUMP=1 (a DM_CTL "env" line; =N waits N - 1 presents first): the next submissions' passes each leave their first colour target in a buffer (up to 48 passes), written as
// DM_ROOT/pass_NN.ppm when the GPU is done (RGBA8 as is, RGBA16F clamped to 0..1, with its NaN / infinite pixel count logged)
// DM_VK_PASSDUMP_SKIP=n (read when a dump starts): leave out each submission's first n passes, to reach a frame's later passes (Xenoblade Chronicles 3's title frame has about 200);
// =WxH: start at the first pass of that size (pass numbers move by tens from frame to frame)
// DM_VK_PASSDUMP_SIZE=WxH[,WxH...] (read when a dump starts): only passes whose first colour target has one of these sizes, over every submission of the frame (no depth),
// to follow one effect's targets when the pass numbers move from frame to frame (Xenoblade Chronicles 3's 384x216 clouds)
// DM_VK_PASSDUMP_FRAMES=N (read when a dump starts): keep dumping for N presents (up to 96 dumps in all), to catch an effect that is wrong in single frames
typedef struct { VkBuffer b; VkDeviceMemory m; void *p; uint32_t w, h; VkFormat f; uint64_t fence; int pass; uint64_t present; uint64_t raw_bytes, key, frame; uint32_t depth, binding, dispatch, level, layer; VkFormat view_format; int storage, after; } pdump_t;
enum { PD_MAX = 96, PD_DRAW_MAX = 256 };
static pdump_t g_pd[PD_DRAW_MAX]; static int g_npd, g_pd_state, g_pd_skip, g_pd_frames; static char g_pd_size[128], g_pd_from[32];   // state 0 off, 1 dumping this submission's passes, 2 waiting to write
// Metadata only: no texture lookup, descriptor mutation, tracing flag or GPU command.
enum { PD_JOURNAL_MAX = 65536 };
static int g_pd_strict, g_pd_journal;
static uint32_t g_pd_journal_rows;
static uint64_t g_pd_journal_first, g_pd_journal_end, g_pd_journal_last_fs;
// Deliberately intrusive diagnostic: one watched cube face, the presentation after
// strict-FS arming, at most one initial image plus 255 issued-draw checkpoints.
static int g_pd_draw_mode, g_pd_draw_emit, g_pd_draw_before;
static uint64_t g_pd_draw_present, g_pd_draw_serial;
static VkImage g_pd_draw_image;
static unsigned g_pd_draw_ordinal;
static int pass_dump_draw_match(uint64_t present, VkImage image, uint64_t serial,
                                uint32_t level, uint32_t layer, uint32_t w, uint32_t h, uint32_t format) {
    return g_pd_draw_mode && g_pd_state == 1 && g_npd < PD_DRAW_MAX &&
           present == g_pd_draw_present && image == g_pd_draw_image && serial == g_pd_draw_serial &&
           !level && !layer && w == 128 && h == 128 && format == VK_FORMAT_B10G11R11_UFLOAT_PACK32;
}
static int pass_dump_draw_ready(void) {
    if (!g_pd_draw_mode || S.pass_open != 1 || !S.ncol || !S.rt_has_col[0] || !P_att[0].im || S.rast_discard) return 0;
    const view_t *v = S.rt_has_cview[0] ? &S.rt_cview[0] : NULL;
    return pass_dump_draw_match(g_tex_frame, P_att[0].im->img, S.rt_col[0].serial,
        v && v->set_levels ? v->base_level : 0, v && v->set_layers ? v->min_layer : 0,
        P_att[0].w, P_att[0].h, P_att[0].fmt);
}
static void pass_dump_draw_checkpoint(const char *kind, uint32_t count, uint32_t instances,
                                      uint64_t indirect, uint64_t vs, uint64_t task, uint64_t mesh) {
    if (!pass_dump_draw_ready()) return;
    const int before = !strcmp(kind, "before");
    unsigned ordinal = before ? 0 : ++g_pd_draw_ordinal;
    VKLOG("pd draw: %s ordinal=%u copy=%d present=%llu submission=%llu pass=%d draw=%d count=%u instances=%u indirect=%#llx vs=%016llx fs=%016llx task=%016llx mesh=%016llx image=%p serial=%llu mip=0 layer=0",
        kind, ordinal, g_npd, (unsigned long long)g_tex_frame, (unsigned long long)g_set_epoch,
        g_sub_pass - 1, before ? -1 : g_draw_i - 1, count, instances, (unsigned long long)indirect,
        (unsigned long long)(vs ? vs : S.sh[0] ? S.sh[0]->key : 0),
        (unsigned long long)(S.sh[1] ? S.sh[1]->key : 0), (unsigned long long)task, (unsigned long long)mesh,
        (void *)g_pd_draw_image, (unsigned long long)g_pd_draw_serial);
    g_pd_draw_emit = 1; vk_end_pass(); g_pd_draw_emit = 0;
}

static void pass_dump_draw_geometry(const char *kind, int prim, int64_t first, int64_t base_vertex,
                                   uint32_t base_instance, uint64_t ibuf, int itype) {
    if (!pass_dump_draw_ready()) return;
    VKLOG("pd draw geometry: kind=%s ordinal=%u present=%llu submission=%llu prepared-draw=%d prim=%d first=%lld basevertex=%lld baseinstance=%u ibuf=%#llx itype=%d ibytes=%u",
        kind, g_pd_draw_ordinal + 1, (unsigned long long)g_tex_frame, (unsigned long long)g_set_epoch, g_draw_i,
        prim, (long long)first, (long long)base_vertex, base_instance, (unsigned long long)ibuf, itype,
        itype < 0 ? 0u : itype == 0 ? 1u : itype == 1 ? 2u : 4u);
}
static int pass_dump_cube_match(int strict, uint32_t w, uint32_t h, uint32_t native_format, uint32_t view_format, uint32_t layers) {
    return !strict || (w == 128 && h == 128 && native_format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 &&
                       view_format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 && layers >= 6);
}
static int pass_journal_row(void) {
    if (!g_pd_journal || g_pd_state != 1 || g_tex_frame < g_pd_journal_first || g_tex_frame >= g_pd_journal_end) return 0;
    if (g_pd_journal_rows >= PD_JOURNAL_MAX) {
        if (g_pd_journal_rows == PD_JOURNAL_MAX) { g_pd_journal_rows++; VKLOG("pd journal: truncated after %u rows", PD_JOURNAL_MAX); }
        return 0;
    }
    g_pd_journal_rows++; return 1;
}
static void pass_journal_attachment(const char *event, int slot, const VkRenderingAttachmentInfo *a, const view_t *view) {
    vkimg_t *im = P_att[slot].im; if (!im || !a->imageView || !pass_journal_row()) return;
    uint32_t clear[4]; memcpy(clear, &a->clearValue, sizeof clear);
    uint32_t level = view && view->set_levels ? view->base_level : 0, layer = view && view->set_layers ? view->min_layer : 0;
    VKLOG("pd journal: attachment event=%s present=%llu submission=%llu pass=%d slot=%d serial=%llu image=%p view=%p pool=%#llx off=%#llx native=%u format=%u mip=%u layer=%u layers=%u extent=%ux%u load=%u store=%u clear=%08x/%08x/%08x/%08x",
        event, (unsigned long long)g_tex_frame, (unsigned long long)g_set_epoch, g_sub_pass - 1, slot,
        (unsigned long long)(slot == 8 ? S.rt_dep.serial : S.rt_col[slot].serial), (void *)im->img, (void *)a->imageView,
        (unsigned long long)im->pool, (unsigned long long)im->off, (unsigned)im->fmt, P_att[slot].fmt,
        level, layer, P_att[slot].layers, P_att[slot].w, P_att[slot].h, (unsigned)a->loadOp, (unsigned)a->storeOp,
        clear[0], clear[1], clear[2], clear[3]);
}
static void pass_journal_pass(const char *event) {
    if (!pass_journal_row()) return;
    if (!strcmp(event, "begin")) g_pd_journal_last_fs = 0;
    VKLOG("pd journal: pass event=%s present=%llu submission=%llu pass=%d native=%s extent=%ux%u layers=%u colours=%u draws=%llu split=%d",
        event, (unsigned long long)g_tex_frame, (unsigned long long)g_set_epoch, g_sub_pass - 1,
        S.rp_pass ? "renderpass" : "dynamic", S.pass_w, S.pass_h, P_ri.layerCount, P_ri.colorAttachmentCount,
        (unsigned long long)(!strcmp(event, "begin") ? 0 : g_pass_draws), P_split);
    for (int i = 0; i < S.ncol && i < 8; i++)
        pass_journal_attachment(event, i, &P_ca[i], S.rt_has_cview[i] ? &S.rt_cview[i] : NULL);
    if (P_ri.pDepthAttachment) pass_journal_attachment(event, 8, &P_da, S.rt_has_dview ? &S.rt_dview : NULL);
    if (P_ri.pStencilAttachment) pass_journal_attachment("stencil", 8, &P_sa, S.rt_has_dview ? &S.rt_dview : NULL);
}
static void pass_journal_arm(void) {
    const char *e = getenv("DM_VK_PASSDUMP_JOURNAL");
    g_pd_journal = e && !strcmp(e, "1"); g_pd_journal_rows = 0; g_pd_journal_last_fs = 0;
    g_pd_journal_first = g_tex_frame; g_pd_journal_end = g_tex_frame + (uint64_t)g_pd_frames;
    if (g_pd_journal_end < g_tex_frame) g_pd_journal = 0;
    if (g_pd_journal) { VKLOG("pd journal: armed present=%llu end-exclusive=%llu max-rows=%u",
        (unsigned long long)g_pd_journal_first, (unsigned long long)g_pd_journal_end, PD_JOURNAL_MAX);
        if (S.pass_open == 1) pass_journal_pass("active-at-arm"); }
}
static void pass_journal_draw(const char *kind, uint32_t count, uint32_t instances, uint64_t indirect, uint64_t vs, uint64_t task, uint64_t mesh) {
    if (!pass_journal_row()) return;
    g_pd_journal_last_fs = S.sh[1] ? S.sh[1]->key : 0;
    VKLOG("pd journal: prepared kind=%s present=%llu submission=%llu pass=%d draw=%d pipeline=%p vs=%016llx fs=%016llx gs=%016llx task=%016llx mesh=%016llx count=%u instances=%u indirect=%#llx discard=%d extent=%ux%u",
        kind, (unsigned long long)g_tex_frame, (unsigned long long)g_set_epoch, g_sub_pass - 1, g_draw_i, (void *)S.bound_pipe,
        (unsigned long long)vs, S.sh[1] ? (unsigned long long)S.sh[1]->key : 0ull, S.sh[2] ? (unsigned long long)S.sh[2]->key : 0ull,
        (unsigned long long)task, (unsigned long long)mesh, count, instances, (unsigned long long)indirect, S.rast_discard, S.pass_w, S.pass_h);
}
// Read-only identity of the queued colour copy. Last prepared FS is deliberately
// labelled: a later program bind can change S.sh before this native pass ends.
static void pass_journal_copy(int index, int slot, const vkimg_t *im, uint32_t view_format,
                              uint32_t level, uint32_t layer, uint32_t w, uint32_t h) {
    if (!pass_journal_row()) return;
    VKLOG("pd journal: copy index=%d present=%llu submission=%llu pass=%d slot=%d serial=%llu image=%p pool=%#llx off=%#llx native=%u view_format=%u mip=%u layer=%u extent=%ux%u last_prepared_fs=%016llx",
        index, (unsigned long long)g_tex_frame, (unsigned long long)g_set_epoch, g_sub_pass - 1, slot,
        (unsigned long long)S.rt_col[slot].serial, (void *)im->img, (unsigned long long)im->pool,
        (unsigned long long)im->off, (unsigned)im->fmt, view_format, level, layer, w, h,
        (unsigned long long)g_pd_journal_last_fs);
}
static void pass_journal_clear(const char *kind, const VkClearAttachment *a, const VkClearRect *r, uint32_t mask) {
    if (!pass_journal_row()) return;
    uint32_t clear[4]; memcpy(clear, &a->clearValue, sizeof clear);
    VKLOG("pd journal: clear kind=%s present=%llu submission=%llu pass=%d slot=%u aspect=%u mask=%#x rect=%d,%d,%u,%u layer=%u layers=%u value=%08x/%08x/%08x/%08x",
        kind, (unsigned long long)g_tex_frame, (unsigned long long)g_set_epoch, g_sub_pass - 1, a->colorAttachment, a->aspectMask, mask,
        r->rect.offset.x, r->rect.offset.y, r->rect.extent.width, r->rect.extent.height, r->baseArrayLayer, r->layerCount,
        clear[0], clear[1], clear[2], clear[3]);
}
static void pass_dump_depth(void);
static void texdump_flush(void);
static void cs_trace_buffers_poll(uint64_t done_fence);
static void pass_dump(void) {
    if (g_pd_draw_mode && (!g_pd_draw_emit || !pass_dump_draw_ready())) return;
    if (!g_pd_draw_mode) texdump_flush();
    if (g_pd_state != 1) return;   // no dump armed: nothing below does anything then, and its getenv calls at every pass's end were about 1% of the replay thread (upstream #267)
    if (!g_pd_draw_mode && g_pd_state == 1 && g_sub_pass - 1 < g_pd_skip) return;   // (a submission with fewer passes dumps nothing, and the next one is tried)
    { const char *pp = getenv("DM_VK_PASSDUMP_PASS"); if (!g_pd_draw_mode && g_pd_state == 1 && pp && *pp) {   // DM_VK_PASSDUMP_PASS=n[,n...] (live): only these pass numbers of each submission,
        int hit = 0; for (const char *q = pp; *q;) { char *e; long v = strtol(q, &e, 10); if (e == q) break; if (v == g_sub_pass - 1) hit = 1; q = *e ? e + 1 : e; }   // to follow a few passes
        if (!hit) return; } }                                                                                                                                       // over many frames
    { const char *pf = getenv("DM_VK_PASSDUMP_FMT"); int a, b;   // DM_VK_PASSDUMP_FMT=a/b (live): only passes whose first two colour formats are VkFormat a and b (pass numbers move)
      if (!g_pd_draw_mode && g_pd_state == 1 && pf && sscanf(pf, "%d/%d", &a, &b) == 2 && ((int)S.cfmt[0] != a || (int)S.cfmt[1] != b)) return; }
    if (!g_pd_draw_mode && g_pd_state == 1 && g_pd_from[0]) { char wh[32]; snprintf(wh, sizeof wh, "%ux%u", S.pass_w, S.pass_h); if (strcmp(wh, g_pd_from)) return; g_pd_from[0] = 0; }
    if (!g_pd_strict && !g_pd_size[0]) pass_dump_depth();
    if (!g_pd_strict && g_pd_state == 1 && g_pd_size[0] && S.rt_has_dep && (!S.ncol || !S.rt_has_col[0])) {   // a depth-only pass of a listed size (the shadow maps): its depth
        vkimg_t *dm = vk_tex(&S.rt_dep); char wh[32]; if (dm) { snprintf(wh, sizeof wh, "%ux%u", dm->w, dm->h); const char *f = strstr(g_pd_size, wh); size_t l = strlen(wh);
            if (f && (f == g_pd_size || f[-1] == ',') && (!f[l] || f[l] == ',')) pass_dump_depth(); } return; }
    int ci = 0; while (ci < S.ncol && ci < 8 && !S.rt_has_col[ci]) ci++;   // the first colour target bound (Pokémon Legends: Arceus's G-buffer leaves colour 0 unbound)
    const char *pt = getenv("DM_VK_PASSDUMP_TARGET"); if (!g_pd_draw_mode && pt && *pt && atoi(pt) >= 0 && atoi(pt) < 8 && S.rt_has_col[atoi(pt)]) ci = atoi(pt);   // =n: colour target n where the pass has one
    if (g_pd_state != 1 || g_npd >= (g_pd_draw_mode ? PD_DRAW_MAX : PD_MAX) || !S.ncol || ci >= S.ncol || ci >= 8) return;
    vkimg_t *im = vk_tex(&S.rt_col[ci]);

    if (!im || (im->fmt != VK_FORMAT_R8G8B8A8_UNORM && im->fmt != VK_FORMAT_R8G8B8A8_SRGB && im->fmt != VK_FORMAT_R16G16B16A16_SFLOAT && im->fmt != VK_FORMAT_B8G8R8A8_UNORM &&
                                                    im->fmt != VK_FORMAT_B10G11R11_UFLOAT_PACK32 && im->fmt != VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 && im->fmt != VK_FORMAT_R16_SFLOAT && im->fmt != VK_FORMAT_R8_UNORM && im->fmt != VK_FORMAT_A2B10G10R10_UNORM_PACK32 && im->fmt != VK_FORMAT_R16G16_SFLOAT)) return;
    const view_t *cv = S.rt_has_cview[ci] ? &S.rt_cview[ci] : NULL;   // the view's level and layer (a cube face of an array, a mip)
    uint32_t lv = cv && cv->set_levels ? cv->base_level : 0, ly = cv && cv->set_layers ? cv->min_layer : 0, w = im->w >> lv ? im->w >> lv : 1, h = im->h >> lv ? im->h >> lv : 1;
    if (lv >= im->levels || ly >= im->layers) lv = ly = 0, w = im->w, h = im->h;
    if (!pass_dump_cube_match(g_pd_strict, w, h, (uint32_t)im->fmt, P_att[ci].fmt, im->layers)) return;
    if (g_pd_size[0]) { char wh[32]; snprintf(wh, sizeof wh, "%ux%u", w, h); const char *f = strstr(g_pd_size, wh); size_t l = strlen(wh);
        if (!f || (f != g_pd_size && f[-1] != ',') || (f[l] && f[l] != ',')) return;
        const char *dd = getenv("DM_VK_PASSDUMP_DEPTH"); if (!g_pd_strict && dd && atoi(dd)) pass_dump_depth(); }   // DM_VK_PASSDUMP_DEPTH=1: the size-filtered passes' depth too
    uint32_t bpp = im->fmt == VK_FORMAT_R16G16B16A16_SFLOAT ? 8 : im->fmt == VK_FORMAT_R16_SFLOAT ? 2 : im->fmt == VK_FORMAT_R8_UNORM ? 1 : 4; VkDeviceSize n = (VkDeviceSize)w * h * bpp;
    pdump_t *d = &g_pd[g_npd++]; d->w = w; d->h = h; d->f = im->fmt; d->pass = g_sub_pass - 1; d->present = g_tex_frame;
    if (g_pd_draw_mode) d->fence = mtl_last_fence() + 1;
    pass_journal_copy(g_npd - 1, ci, im, P_att[ci].fmt, lv, ly, w, h);
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, n, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
    VKCHK(vkCreateBuffer(V.dev, &bi, NULL, &d->b)); VkMemoryRequirements rq; vkGetBufferMemoryRequirements(V.dev, d->b, &rq);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, rq.size, vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0)};
    VKCHK(vkAllocateMemory(V.dev, &ai, NULL, &d->m)); VKCHK(vkBindBufferMemory(V.dev, d->b, d->m, 0)); VKCHK(vkMapMemory(V.dev, d->m, 0, VK_WHOLE_SIZE, 0, &d->p));
    VkCommandBuffer cb = vk_cmd(); vk_img_barrier_all(cb);
    VkBufferImageCopy c = {0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, lv, ly, 1}, {0, 0, 0}, {w, h, 1}};
    vkCmdCopyImageToBuffer(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, d->b, 1, &c);
    if (g_pd_draw_mode) {
        VkBufferMemoryBarrier host = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, NULL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, d->b, 0, n};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, NULL, 1, &host, 0, NULL);
    }
    vk_img_barrier_all(cb);
}
static void texdump_flush(void) {   // DM_VK_TEXDUMP: outside a render pass (pass_dump runs after its end)
    vkimg_t *im = g_td_im; if (!im || g_pd_state != 1) return; g_td_im = NULL; g_td_done = 1;
    { const char *rw = getenv("DM_VK_TEXDUMP_RAW"); if (rw && atoi(rw) > 0) {   // DM_VK_TEXDUMP_RAW=<bytes per 4x4 block> (8 or 16; compressed formats): level 0 of each layer as the image holds it, not decoded (pass_NN.raw)
        uint32_t bb = (uint32_t)atoi(rw), bw = (im->w + 3) / 4, bh = (im->h + 3) / 4; VkCommandBuffer cb = vk_cmd(); vk_img_barrier_all(cb);
        for (uint32_t ly = 0; ly < im->layers && ly < 6 && g_npd < PD_MAX; ly++) {
            pdump_t *d = &g_pd[g_npd++]; memset(d, 0, sizeof *d); d->w = im->w; d->h = im->h; d->depth = 1; d->f = im->fmt; d->view_format = im->fmt; d->layer = ly; d->pass = -100 - (int)ly; d->present = g_tex_frame; d->raw_bytes = (uint64_t)bw * bh * bb;
            VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, d->raw_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
            VKCHK(vkCreateBuffer(V.dev, &bi, NULL, &d->b)); VkMemoryRequirements rq; vkGetBufferMemoryRequirements(V.dev, d->b, &rq);
            VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, rq.size, vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0)};
            VKCHK(vkAllocateMemory(V.dev, &ai, NULL, &d->m)); VKCHK(vkBindBufferMemory(V.dev, d->b, d->m, 0)); VKCHK(vkMapMemory(V.dev, d->m, 0, VK_WHOLE_SIZE, 0, &d->p));
            VkBufferImageCopy c = {0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, ly, 1}, {0, 0, 0}, {im->w, im->h, 1}};
            vkCmdCopyImageToBuffer(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, d->b, 1, &c); }
        vk_img_barrier_all(cb); VKLOG("texdump raw: %ux%u fmt %d layers %u at pool %#llx+%#llx", im->w, im->h, im->fmt, im->layers, (unsigned long long)im->pool, (unsigned long long)im->off); return; } }
    VkFormatProperties fp; vkGetPhysicalDeviceFormatProperties(V.pd, im->fmt, &fp);
    if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT)) { VKLOG("texdump: format %d cannot be blitted", im->fmt); return; }
    const char *tl = getenv("DM_VK_TEXDUMP_LEVEL"); uint32_t lv = tl && *tl ? (uint32_t)atoi(tl) : 0; if (lv >= im->levels) lv = im->levels - 1;   // =n: that mip level instead of level 0
    uint32_t w = im->w >> lv ? im->w >> lv : 1, h = im->h >> lv ? im->h >> lv : 1;
    VkCommandBuffer cb = vk_cmd(); vk_img_barrier_all(cb);
    for (uint32_t ly = 0; ly < im->layers && ly < 6 && g_npd < PD_MAX; ly++) {
        VkImageCreateInfo ic = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, NULL, 0, VK_IMAGE_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT, {w, h, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT,
            VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, NULL, VK_IMAGE_LAYOUT_UNDEFINED};
        VkImage ti; VKCHK(vkCreateImage(V.dev, &ic, NULL, &ti)); VkMemoryRequirements rq; vkGetImageMemoryRequirements(V.dev, ti, &rq);
        VkMemoryAllocateInfo ma = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, rq.size, vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)};
        VkDeviceMemory tm; VKCHK(vkAllocateMemory(V.dev, &ma, NULL, &tm)); VKCHK(vkBindImageMemory(V.dev, ti, tm, 0));
        VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL, 0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, ti, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &b);
        VkImageBlit r = {{VK_IMAGE_ASPECT_COLOR_BIT, lv, ly, 1}, {{0, 0, 0}, {(int32_t)w, (int32_t)h, 1}}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {{0, 0, 0}, {(int32_t)w, (int32_t)h, 1}}};
        vkCmdBlitImage(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, ti, VK_IMAGE_LAYOUT_GENERAL, 1, &r, VK_FILTER_NEAREST); vk_img_barrier_all(cb);
        pdump_t *d = &g_pd[g_npd++]; d->w = w; d->h = h; d->f = VK_FORMAT_R16G16B16A16_SFLOAT; d->pass = -100 - (int)ly; d->present = g_tex_frame;
        VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, (VkDeviceSize)w * h * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
        VKCHK(vkCreateBuffer(V.dev, &bi, NULL, &d->b)); vkGetBufferMemoryRequirements(V.dev, d->b, &rq);
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, rq.size, vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0)};
        VKCHK(vkAllocateMemory(V.dev, &ai, NULL, &d->m)); VKCHK(vkBindBufferMemory(V.dev, d->b, d->m, 0)); VKCHK(vkMapMemory(V.dev, d->m, 0, VK_WHOLE_SIZE, 0, &d->p));
        VkBufferImageCopy c = {0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {w, h, 1}};
        vkCmdCopyImageToBuffer(cb, ti, VK_IMAGE_LAYOUT_GENERAL, d->b, 1, &c); vk_img_barrier_all(cb);
        vk_defer_free_image(ti, tm);
    }
    VKLOG("texdump: %ux%u fmt %d layers %u levels %u (level %u dumped) at pool %#llx+%#llx: dumps with pass -100 - layer", im->w, im->h, im->fmt, im->layers, im->levels, lv, (unsigned long long)im->pool, (unsigned long long)im->off);
}
static void pass_dump_depth(void) {   // the pass's depth (D24S8 / D32 / D16) as a pdump_t with f = the depth format; written as a grayscale stretched between its min and max
    if (g_pd_state != 1 || g_npd >= PD_MAX || !S.rt_has_dep) return;
    vkimg_t *im = vk_tex(&S.rt_dep); if (!im || !(im->aspect & VK_IMAGE_ASPECT_DEPTH_BIT)) return;
    uint32_t bpp = im->fmt == VK_FORMAT_D16_UNORM ? 2 : 4; VkDeviceSize n = (VkDeviceSize)im->w * im->h * bpp;
    pdump_t *d = &g_pd[g_npd++]; d->w = im->w; d->h = im->h; d->f = im->fmt; d->pass = g_sub_pass - 1; d->present = g_tex_frame;
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, n, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
    VKCHK(vkCreateBuffer(V.dev, &bi, NULL, &d->b)); VkMemoryRequirements rq; vkGetBufferMemoryRequirements(V.dev, d->b, &rq);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, rq.size, vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0)};
    VKCHK(vkAllocateMemory(V.dev, &ai, NULL, &d->m)); VKCHK(vkBindBufferMemory(V.dev, d->b, d->m, 0)); VKCHK(vkMapMemory(V.dev, d->m, 0, VK_WHOLE_SIZE, 0, &d->p));
    VkCommandBuffer cb = vk_cmd(); vk_img_barrier_all(cb);
    uint32_t dly = S.rt_has_dview && S.rt_dview.set_layers && S.rt_dview.min_layer < im->layers ? S.rt_dview.min_layer : 0; d->layer = dly;   // the layer the pass draws (a cascade of a shadow array)
    VkBufferImageCopy c = {0, 0, 0, {VK_IMAGE_ASPECT_DEPTH_BIT, 0, dly, 1}, {0, 0, 0}, {im->w, im->h, 1}};
    vkCmdCopyImageToBuffer(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, d->b, 1, &c); vk_img_barrier_all(cb);
}
static inline float half2f(uint16_t h) { uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023, f;
    if (!e) { if (!m) f = s; else { e = 1; while (!(m & 1024)) { m <<= 1; e--; } m &= 1023; f = s | ((e + 112) << 23) | (m << 13); } } else if (e == 31) f = s | 0x7f800000 | (m << 13); else f = s | ((e + 112) << 23) | (m << 13);
    float r; memcpy(&r, &f, 4); return r; }
// RGB9E5 has no sign/NaN/Inf encoding: each 9-bit mantissa shares the five-bit exponent.
static void rgb9e5_floats(uint32_t word, float rgb[3]) {
    float scale = ldexpf(1.0f, (int)(word >> 27) - 24);
    for (int c = 0; c < 3; c++) rgb[c] = (float)((word >> (9 * c)) & 511u) * scale;
}
// Native diagnostic texels, tightly packed x then y then z. No preview flattens a volume
// or discards channels. Called only after the copy fence and mapped-memory invalidation.
static void pass_dump_raw_native_named(const pdump_t *d, int index, const char *root, const char *prefix) {
    char path[1024], meta[1040]; snprintf(path, sizeof path, "%s/%s_%02d.raw", root ? root : ".", prefix, index);
    size_t written = 0; FILE *f = fopen(path, "wb");
    if (f) { written = fwrite(d->p, 1, (size_t)d->raw_bytes, f); fclose(f); }
    snprintf(meta, sizeof meta, "%s.json", path); f = fopen(meta, "wb");
    if (f) {
        fprintf(f, "{\"key\":\"%016llx\",\"dispatch\":%u,\"binding\":%u,\"phase\":\"%s\",\"storage\":%d,"
            "\"width\":%u,\"height\":%u,\"depth\":%u,\"mip\":%u,\"layer\":%u,\"native_format\":%d,\"view_format\":%d,"
            "\"bytes\":%llu,\"written\":%zu,\"present\":%llu,\"frame\":%llu,\"fence\":%llu,\"order\":\"x,y,z\",\"encoding\":\"native Vulkan texels\"}\n",
            (unsigned long long)d->key, d->dispatch, d->binding, d->after ? "after" : "before", d->storage,
            d->w, d->h, d->depth, d->level, d->layer, d->f, d->view_format, (unsigned long long)d->raw_bytes,
            written, (unsigned long long)d->present, (unsigned long long)d->frame, (unsigned long long)d->fence);
        fclose(f);
    }
    VKLOG("pass dump %02d: native %ux%ux%u format %d view %d mip %u layer %u key %016llx binding %u %s bytes %zu/%llu frame %llu fence %llu -> %s",
        index, d->w, d->h, d->depth, d->f, d->view_format, d->level, d->layer, (unsigned long long)d->key,
        d->binding, d->after ? "after" : "before", written, (unsigned long long)d->raw_bytes,
        (unsigned long long)d->frame, (unsigned long long)d->fence, path);
}
static void pass_dump_raw_native(const pdump_t *d, int index, const char *root) {
    pass_dump_raw_native_named(d, index, root, "pass");
}
// Startup-only key gate: a malformed nonempty key stays disabled rather than dumping unrelated menus.
// With this gate PASSDUMP=1 waits indefinitely without allocation, then starts at the first successful
// matching fragment draw into a 128x128 R11 cube face. The existing post-arm dump limits still apply.
static int g_pd_fs_mode = -2; static uint64_t g_pd_fs_key;
static int pass_dump_fs_parse(const char *p, uint64_t *key) {
    *key = 0;
    if (!p || !*p || !strcmp(p, "0")) return 0;
    if (p[0] == '0' && (p[1] == 'x' || p[1] == 'X')) p += 2;
    unsigned digits = 0; uint64_t value = 0;
    for (; *p; p++) {
        unsigned c = (unsigned char)*p, v;
        if (c >= '0' && c <= '9') v = c - '0';
        else if (c >= 'a' && c <= 'f') v = c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') v = c - 'A' + 10;
        else return -1;
        if (++digits > 16) return -1;
        value = (value << 4) | v;
    }
    if (!digits || !value) return -1;
    *key = value; return 1;
}
static int pass_dump_fs_mode(void) {
    if (g_pd_fs_mode == -2) {
        g_pd_fs_mode = pass_dump_fs_parse(getenv("DM_VK_PASSDUMP_FS"), &g_pd_fs_key);
        if (g_pd_fs_mode) VKLOG("pass dump fragment gate: %016llx (%s; 128x128 R11 cube faces)",
            (unsigned long long)g_pd_fs_key, g_pd_fs_mode == 1 ? "waiting for matching draw" : "invalid key, disabled");
    }
    return g_pd_fs_mode;
}
static void pass_dump_arm(void) {
    const char *sk = getenv("DM_VK_PASSDUMP_SKIP"); g_pd_skip = sk && !strchr(sk, 'x') ? atoi(sk) : 0;
    snprintf(g_pd_from, sizeof g_pd_from, "%s", sk && strchr(sk, 'x') ? sk : "");
    const char *sz = getenv("DM_VK_PASSDUMP_SIZE"); snprintf(g_pd_size, sizeof g_pd_size, "%s", sz && strcmp(sz, "0") ? sz : "");
    { const char *td = getenv("DM_VK_TEXDUMP"); const char *pl = td ? strchr(td, '+') : NULL; g_td_pool = pl ? strtoull(td, NULL, 16) : 0; g_td_off = pl ? strtoll(pl + 1, NULL, 16) : -1; g_td_im = NULL; g_td_done = 0; }
    const char *fr = getenv("DM_VK_PASSDUMP_FRAMES"); g_pd_frames = fr && atoi(fr) > 1 ? atoi(fr) : 1;
    if (g_pd_fs_mode == 1) { if (g_pd_frames > 3) g_pd_frames = 3; if (!g_pd_size[0]) snprintf(g_pd_size, sizeof g_pd_size, "128x128"); }
    g_pd_state = 1; g_npd = 0; memset(g_pd, 0, sizeof g_pd); g_pd_strict = g_pd_fs_mode == 1; setenv("DM_VK_PASSDUMP", "0", 1); VKLOG("pass dump: the next submission's passes from pass %d", g_pd_skip);
    const char *draws = getenv("DM_VK_PASSDUMP_DRAWS");
    g_pd_draw_mode = g_pd_strict && draws && !strcmp(draws, "1") && P_att[0].im && S.rt_has_col[0];
    g_pd_draw_emit = g_pd_draw_before = 0; g_pd_draw_ordinal = 0;
    if (g_pd_draw_mode) {
        g_pd_draw_present = g_tex_frame + 1; g_pd_draw_image = P_att[0].im->img; g_pd_draw_serial = S.rt_col[0].serial;
        VKLOG("pd draw: armed first=%llu target=%llu image=%p serial=%llu max=%u (STORE/LOAD boundaries added)",
            (unsigned long long)g_tex_frame, (unsigned long long)g_pd_draw_present, (void *)g_pd_draw_image,
            (unsigned long long)g_pd_draw_serial, PD_DRAW_MAX);
    }
    pass_journal_arm();
}
static int pass_dump_start_requested(void) {
    if (g_pd_state) return 0;
    const char *e = getenv("DM_VK_PASSDUMP");
    if (!e || !atoi(e)) return 0;
    if (pass_dump_fs_mode()) return 1; // exact-key draw hook owns arming; menus never consume the request
    if (atoi(e) > 1) { char n[16]; snprintf(n, sizeof n, "%d", atoi(e) - 1); setenv("DM_VK_PASSDUMP", n, 1); return 1; }
    pass_dump_arm(); return 1;
}
static void pass_dump_arm_for_draw(uint64_t key, uint32_t w, uint32_t h, VkFormat format, uint32_t layers, int discard) {
    if (g_pd_state || pass_dump_fs_mode() != 1 || key != g_pd_fs_key || discard ||
        w != 128 || h != 128 || format != VK_FORMAT_B10G11R11_UFLOAT_PACK32 || layers < 6) return;
    const char *e = getenv("DM_VK_PASSDUMP"); if (!e || strcmp(e, "1")) return;
    const char *draws = getenv("DM_VK_PASSDUMP_DRAWS");
    if (draws && !strcmp(draws, "1")) {
        const view_t *v = S.rt_has_cview[0] ? &S.rt_cview[0] : NULL;
        if ((v && v->set_levels && v->base_level) || (v && v->set_layers && v->min_layer)) return;
    }
    pass_dump_arm();
}
void vk_pass_dump_poll(uint64_t done_fence) {   // gfx_vk_present.c, every present: start on the switch, write once the GPU finished
    mrt_poll(done_fence);
    cs_trace_buffers_poll(done_fence);
    if (pass_dump_start_requested()) return;
    if (g_pd_draw_mode && g_pd_state == 1) {
        if (g_tex_frame < g_pd_draw_present) return;
        VKLOG("pd draw: finished present=%llu issued=%u copies=%d%s", (unsigned long long)g_tex_frame,
            g_pd_draw_ordinal, g_npd, g_npd == PD_DRAW_MAX ? " (capacity reached)" : "");
        if (!g_npd) { g_pd_state = 0; g_pd_draw_mode = 0; return; }
        g_pd_state = 2; // every draw checkpoint already owns its exact upcoming submission fence
    }
    if (g_pd_state == 1 && g_npd && --g_pd_frames > 0 && g_npd < PD_MAX - 8) return;   // DM_VK_PASSDUMP_FRAMES=N: N presents in a row (with DM_VK_PASSDUMP_SIZE)
    if (g_pd_state == 1 && g_npd) { g_pd_state = 2; for (int i = 0; i < g_npd; i++) if (!g_pd[i].fence) g_pd[i].fence = mtl_last_fence() + 1; return; }
    if (g_pd_state != 2 || !g_npd) return;
    for (int i = 0; i < g_npd; i++) if (done_fence < g_pd[i].fence) return;
    const char *root = getenv("DM_ROOT");
    for (int i = 0; i < g_npd; i++) {
        pdump_t *d = &g_pd[i];
        VkMappedMemoryRange mr = {VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, d->m, 0, VK_WHOLE_SIZE};
        VKCHK(vkInvalidateMappedMemoryRanges(V.dev, 1, &mr));   // the readback allocation may be HOST_CACHED without HOST_COHERENT
        if (d->raw_bytes) {
            pass_dump_raw_native(d, i, root);
            vkDestroyBuffer(V.dev, d->b, NULL); vkFreeMemory(V.dev, d->m, NULL); continue;
        }
        char path[1024]; snprintf(path, sizeof path, "%s/pass_%02d.ppm", root ? root : ".", i);
        VKLOG("pass dump %02d is the submission's pass %d (present %llu)", i, d->pass, (unsigned long long)d->present);
        FILE *f = fopen(path, "wb"); if (!f) continue; fprintf(f, "P6\n%u %u\n255\n", d->w, d->h);
        uint8_t *row = malloc((size_t)d->w * 3); uint64_t bad = 0; float mx = 0, mn = 0; double sum = 0;
        if (d->f == VK_FORMAT_D24_UNORM_S8_UINT || d->f == VK_FORMAT_D32_SFLOAT || d->f == VK_FORMAT_D32_SFLOAT_S8_UINT || d->f == VK_FORMAT_D16_UNORM || d->f == VK_FORMAT_X8_D24_UNORM_PACK32) {
            size_t np = (size_t)d->w * d->h; float lo = 1e30f, hi = -1e30f; float *v = malloc(np * sizeof *v);
            for (size_t k = 0; k < np; k++) { float x;
                if (d->f == VK_FORMAT_D16_UNORM) x = ((const uint16_t *)d->p)[k] / 65535.f;
                else if (d->f == VK_FORMAT_D32_SFLOAT || d->f == VK_FORMAT_D32_SFLOAT_S8_UINT) memcpy(&x, (const uint8_t *)d->p + 4 * k, 4);
                else x = (((const uint32_t *)d->p)[k] & 0xffffff) / 16777215.f;
                v[k] = x; if (x < lo) lo = x; if (x > hi) hi = x; }
            for (uint32_t y = 0; y < d->h; y++) { for (uint32_t x = 0; x < d->w; x++) { float t = hi > lo ? (v[(size_t)y * d->w + x] - lo) / (hi - lo) : 0; row[3 * x] = row[3 * x + 1] = row[3 * x + 2] = (uint8_t)(t * 255); } fwrite(row, 1, (size_t)d->w * 3, f); }
            { char rp[1100]; snprintf(rp, sizeof rp, "%s.f32", path); FILE *rf = fopen(rp, "wb"); if (rf) { fwrite(v, sizeof *v, np, rf); fclose(rf); } }   // the values themselves
            free(v); free(row); fclose(f); VKLOG("pass dump %02d: depth %ux%u format %d layer %u, values %.6f .. %.9g → %s", i, d->w, d->h, d->f, d->layer, lo, hi, path);
            vkDestroyBuffer(V.dev, d->b, NULL); vkFreeMemory(V.dev, d->m, NULL); continue;
        }
        if (d->f == VK_FORMAT_R16G16_SFLOAT) {   // signed two-channel fields (velocities): red and green around grey, 1/16 a step; the values themselves in .f32 (r, g a texel)
            size_t np = (size_t)d->w * d->h; float *v = malloc(np * 2 * sizeof *v), lo = 0, hi = 0; uint64_t nz = 0;
            for (size_t k = 0; k < np * 2; k++) { v[k] = half2f(((const uint16_t *)d->p)[k]); if (v[k] < lo) lo = v[k]; if (v[k] > hi) hi = v[k]; }
            for (uint32_t y = 0; y < d->h; y++) { for (uint32_t x = 0; x < d->w; x++) { const float *t = v + 2 * ((size_t)y * d->w + x); int on = t[0] != 0 || t[1] != 0; nz += on;
                for (int c = 0; c < 2; c++) { float q = 128 + t[c] * 16; row[3 * x + c] = (uint8_t)(q < 0 ? 0 : q > 255 ? 255 : q); } row[3 * x + 2] = on ? 255 : 128; }
                fwrite(row, 1, (size_t)d->w * 3, f); }
            { char rp[1100]; snprintf(rp, sizeof rp, "%s.f32", path); FILE *rf = fopen(rp, "wb"); if (rf) { fwrite(v, sizeof *v, np * 2, rf); fclose(rf); } }
            free(v); free(row); fclose(f); VKLOG("pass dump %02d: %ux%u RG16F, values %.3f .. %.3f, nonzero texels %llu → %s", i, d->w, d->h, lo, hi, (unsigned long long)nz, path);
            vkDestroyBuffer(V.dev, d->b, NULL); vkFreeMemory(V.dev, d->m, NULL); continue;
        }
        // Optional unclamped RGB float sidecar for shader probes and HDR diagnosis; the PPM remains a bounded preview.
        FILE *raw = NULL; float *rawrow = NULL; const char *pr = getenv("DM_VK_PASSDUMP_RAW");
        // RAW=2 also preserves every original RGBA16F word. Alpha participates in
        // lighting reductions, so the RGB preview/float sidecar alone cannot replay them.
        if (pr && atoi(pr) >= 2 && d->f == VK_FORMAT_R16G16B16A16_SFLOAT) {
            char rp[1100]; snprintf(rp, sizeof rp, "%s.rgba16f", path);
            FILE *rf = fopen(rp, "wb"); size_t bytes = (size_t)d->w * d->h * 8, written = 0;
            if (rf) { written = fwrite(d->p, 1, bytes, rf); fclose(rf); }
            VKLOG("pass dump %02d: RGBA16F bytes %zu/%zu -> %s", i, written, bytes, rp);
        }
        // Keep all four native RGBA8/BGRA8 channels too: the screen-space masks'
        // alpha is an input to later shading and the RGB preview cannot preserve it.
        if (pr && atoi(pr) >= 2 && (d->f == VK_FORMAT_R8G8B8A8_UNORM || d->f == VK_FORMAT_R8G8B8A8_SRGB ||
                                   d->f == VK_FORMAT_B8G8R8A8_UNORM || d->f == VK_FORMAT_B8G8R8A8_SRGB)) {
            char rp[1100]; snprintf(rp, sizeof rp, "%s.native", path);
            FILE *rf = fopen(rp, "wb"); size_t bytes = (size_t)d->w * d->h * 4, written = 0;
            if (rf) { written = fwrite(d->p, 1, bytes, rf); fclose(rf); }
            VKLOG("pass dump %02d: native format %u extent %ux%u bytes %zu/%zu -> %s",
                i, d->f, d->w, d->h, written, bytes, rp);
        }
        if (pr && atoi(pr) && (d->f == VK_FORMAT_R16G16B16A16_SFLOAT || d->f == VK_FORMAT_B10G11R11_UFLOAT_PACK32 || d->f == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 || d->f == VK_FORMAT_R16_SFLOAT)) {
            char rp[1100]; snprintf(rp, sizeof rp, "%s.f32", path); rawrow = malloc((size_t)d->w * 3 * sizeof *rawrow);
            if (rawrow) raw = fopen(rp, "wb");
        }
        const char *pa = getenv("DM_VK_PASSDUMP_ALPHA"); int alpha = pa && atoi(pa);
        for (uint32_t y = 0; y < d->h; y++) { for (uint32_t x = 0; x < d->w; x++) {
            if (d->f == VK_FORMAT_R16G16B16A16_SFLOAT || d->f == VK_FORMAT_B10G11R11_UFLOAT_PACK32 || d->f == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 || d->f == VK_FORMAT_R16_SFLOAT) { float v3[3];
                if (d->f == VK_FORMAT_R16G16B16A16_SFLOAT) { const uint16_t *p = (const uint16_t *)d->p + ((size_t)y * d->w + x) * 4; for (int c = 0; c < 3; c++) v3[c] = half2f(p[c]); }
                else if (d->f == VK_FORMAT_R16_SFLOAT) v3[0] = v3[1] = v3[2] = half2f(((const uint16_t *)d->p)[(size_t)y * d->w + x]);
                else if (d->f == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32) rgb9e5_floats(((const uint32_t *)d->p)[(size_t)y * d->w + x], v3);
                else { uint32_t w = ((const uint32_t *)d->p)[(size_t)y * d->w + x];   // 11-bit and 10-bit floats: a half's exponent and top mantissa bits
                    v3[0] = half2f((uint16_t)((w & 0x7ff) << 4)); v3[1] = half2f((uint16_t)((w >> 11 & 0x7ff) << 4)); v3[2] = half2f((uint16_t)((w >> 22 & 0x3ff) << 5)); }
                if (raw) memcpy(rawrow + 3 * x, v3, sizeof v3);   // retain NaN/Inf as well as HDR values
                for (int c = 0; c < 3; c++) { float v = v3[c]; if (!isfinite(v)) { bad++; v = 1; } if (v > mx) mx = v; if (v < mn) mn = v; sum += v; row[3 * x + c] = (uint8_t)(v <= 0 ? 0 : v >= 1 ? 255 : v * 255 + .5f); } }
            else if (d->f == VK_FORMAT_R8_UNORM) row[3 * x] = row[3 * x + 1] = row[3 * x + 2] = ((const uint8_t *)d->p)[(size_t)y * d->w + x];
            else if (d->f == VK_FORMAT_A2B10G10R10_UNORM_PACK32) { uint32_t w = ((const uint32_t *)d->p)[(size_t)y * d->w + x]; for (int c = 0; c < 3; c++) row[3 * x + c] = (uint8_t)((w >> (10 * c) & 0x3ff) >> 2); }
            else { const uint8_t *p = (const uint8_t *)d->p + ((size_t)y * d->w + x) * 4; int bgr = d->f == VK_FORMAT_B8G8R8A8_UNORM; row[3 * x] = p[bgr ? 2 : 0]; row[3 * x + 1] = p[1]; row[3 * x + 2] = p[bgr ? 0 : 2];
                if (alpha) row[3 * x] = row[3 * x + 1] = row[3 * x + 2] = p[3]; } }   // DM_VK_PASSDUMP_ALPHA=1: the alpha channel as grey (8-bit RGBA / BGRA targets)
            fwrite(row, 1, (size_t)d->w * 3, f);
            if (raw) fwrite(rawrow, sizeof *rawrow, (size_t)d->w * 3, raw); }
        if (raw) fclose(raw); free(rawrow);
        free(row); fclose(f);
        VKLOG("pass dump %02d: %ux%u format %d → %s%s", i, d->w, d->h, d->f, path, d->f == VK_FORMAT_R16G16B16A16_SFLOAT ? "" : "");
        if (d->f == VK_FORMAT_R16G16B16A16_SFLOAT || d->f == VK_FORMAT_B10G11R11_UFLOAT_PACK32 || d->f == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 || d->f == VK_FORMAT_R16_SFLOAT) VKLOG("   NaN/inf channels %llu, finite values %.3f .. %.3f, mean %.5f", (unsigned long long)bad, mn, mx, sum / (3.0 * d->w * d->h));
        if (d->f == VK_FORMAT_B10G11R11_UFLOAT_PACK32 && d->w * d->h <= 4) { char t[200]; int k = 0;   // a tiny target (an exposure value): every texel
            for (uint32_t q = 0; q < d->w * d->h; q++) { uint32_t w = ((const uint32_t *)d->p)[q];
                k += snprintf(t + k, sizeof t - k, " (%g %g %g)", half2f((uint16_t)((w & 0x7ff) << 4)), half2f((uint16_t)((w >> 11 & 0x7ff) << 4)), half2f((uint16_t)((w >> 22 & 0x3ff) << 5))); }
            VKLOG("   texels:%s", t); }
        vkDestroyBuffer(V.dev, d->b, NULL); vkFreeMemory(V.dev, d->m, NULL);
    }
    g_npd = 0; g_pd_state = 0;
}
// Crumbs, for a GPU hang or a lost device: what each pass recorded, kept by the host always (a few stores a draw): its submission, its draws and dispatches, and the
// shader keys of the last CRUMB_KEYS distinct pipelines it used (vertex / fragment / geometry keys of a draw, a dispatch's compute key). vk_crumbs_log lists one
// submission's passes: on a lost device the first unfinished one (vk_device_lost, gfx_vk_core.c), and a submission the GPU took over DM_VK_HANG_MS on, or whose end it
// never wrote (the driver's hang recovery cuts a hung submission short and signals its fence; hang_check, gfx_vk_core.c). DM_VK_CRUMBS=1 (start-up) adds GPU marks:
// every pass end and dispatch writes {submission, pass} into host-visible memory after a full barrier, so a lost device also says the last work the GPU finished
// (vk_crumbs_report). The per-submission listing and the larger ring are droidplay-core's idea (f77a684b8, 2b3a134aa), on our crumbs
enum { CRUMB_RING = 2048, CRUMB_KEYS = 8 };
static int g_crumbs = -1; static VkBuffer g_crumb_buf; static volatile uint32_t *g_crumb;
typedef struct { uint32_t sub, draws, dispatches; int pass, n, next; uint64_t k[CRUMB_KEYS][3]; } crumb_t; static crumb_t g_cring[CRUMB_RING]; static unsigned g_cn;
static int crumbs_on(void) {   // the GPU marks (DM_VK_CRUMBS=1)
    if (g_crumbs < 0) { const char *e = getenv("DM_VK_CRUMBS"); g_crumbs = e && atoi(e);
        if (g_crumbs) { VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, 256, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
            VKCHK(vkCreateBuffer(V.dev, &bi, NULL, &g_crumb_buf)); VkMemoryRequirements rq; vkGetBufferMemoryRequirements(V.dev, g_crumb_buf, &rq);
            VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, rq.size, vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0)};
            VkDeviceMemory m; VKCHK(vkAllocateMemory(V.dev, &ai, NULL, &m)); VKCHK(vkBindBufferMemory(V.dev, g_crumb_buf, m, 0)); void *p; VKCHK(vkMapMemory(V.dev, m, 0, VK_WHOLE_SIZE, 0, &p)); g_crumb = p; g_crumb[0] = 0; } }
    return g_crumbs;
}
static crumb_t *crumb_cur(void) { crumb_t *c = &g_cring[(g_cn ? g_cn - 1 : 0) % CRUMB_RING]; uint32_t sub = (uint32_t)mtl_last_fence() + 1;
    if (!g_cn || c->sub != sub || c->pass != g_sub_pass - 1) { c = &g_cring[g_cn++ % CRUMB_RING]; memset(c, 0, sizeof *c); c->sub = sub; c->pass = g_sub_pass - 1; } return c; }
static void crumb_keys(crumb_t *c, uint64_t a, uint64_t b, uint64_t c3) {   // the pipeline's keys, unless already among the pass's last CRUMB_KEYS (the oldest goes)
    for (int i = 0; i < c->n; i++) if (c->k[i][0] == a && c->k[i][1] == b && c->k[i][2] == c3) return;
    uint64_t *k = c->k[c->next]; k[0] = a; k[1] = b; k[2] = c3; c->next = (c->next + 1) % CRUMB_KEYS; if (c->n < CRUMB_KEYS) c->n++;
}
static void crumb_draw(uint64_t a, uint64_t b, uint64_t c3) { crumb_t *c = crumb_cur(); c->draws++; crumb_keys(c, a, b, c3); }
static void crumb_mark(int dispatch) { if (!crumbs_on()) return; VkCommandBuffer cb = vk_cmd(); vk_img_barrier_all(cb);
    vkCmdFillBuffer(cb, g_crumb_buf, 0, 4, ((uint32_t)(mtl_last_fence() + 1) & 0xffff) << 16 | (dispatch ? 0x8000u : 0) | ((uint32_t)(g_sub_pass - 1) & 0x7fff)); }
static void crumb_dispatch(uint64_t key) { crumb_t *c = crumb_cur(); c->dispatches++; crumb_keys(c, 0, 0, key); crumb_mark(1); }
// The passes submission fence recorded, in order, at most 24 lines: a run of passes with the same shaders as the one before is one line. Any thread (the completion
// thread's hang check, a lost device's): the replay may be recording a later submission meanwhile, so a pass being written can read torn
void vk_crumbs_log(uint64_t fence, const char *why) {
    uint32_t sub = (uint32_t)fence; unsigned end = g_cn, first = end > CRUMB_RING ? end - CRUMB_RING : 0, found = 0, lines = 0, same = 0, sdraws = 0; const crumb_t *prev = NULL;
    VKLOG("[hang] submission %llu (%s), what it recorded:", (unsigned long long)fence, why);
    for (unsigned i = first; i < end; i++) {
        const crumb_t *c = &g_cring[i % CRUMB_RING]; if (c->sub != sub) continue;
        found++;
        if (prev && c->n == prev->n && !memcmp(c->k, prev->k, sizeof c->k)) { same++; sdraws += c->draws + c->dispatches; prev = c; continue; }
        if (same) { VKLOG("[hang]   and %u more passes with the same shaders (%u draws and dispatches)", same, sdraws); same = sdraws = 0; lines++; }
        if (lines >= 24) continue;
        char ks[CRUMB_KEYS * 56 + 1]; int o = 0; ks[0] = 0;
        for (int k = 0; k < c->n; k++) { const uint64_t *x = c->k[(c->next - c->n + k + CRUMB_KEYS) % CRUMB_KEYS];   // oldest first
            o += x[0] | x[1] ? snprintf(ks + o, sizeof ks - (size_t)o, " %016llx/%016llx/%016llx", (unsigned long long)x[0], (unsigned long long)x[1], (unsigned long long)x[2])
                             : snprintf(ks + o, sizeof ks - (size_t)o, " cs %016llx", (unsigned long long)x[2]); if (o >= (int)sizeof ks) break; }
        VKLOG("[hang]   pass %d: %u draws, %u dispatches; last shaders (vertex/fragment/geometry or cs):%s", c->pass, c->draws, c->dispatches, c->n ? ks : " none");
        lines++; prev = c;
    }
    if (same) VKLOG("[hang]   and %u more passes with the same shaders (%u draws and dispatches)", same, sdraws);
    if (!found) VKLOG("[hang]   nothing kept (older than the last %d passes recorded, or no pass)", CRUMB_RING);
    else if (lines >= 24) VKLOG("[hang]   (%u passes in all; the first 24 lines shown)", found);
}
void vk_crumbs_report(void) {   // DM_VK_CRUMBS=1: where the GPU marks say it got to, and the passes after it
    if (g_crumbs <= 0 || !g_crumb) return;
    uint32_t v = g_crumb[0], sub = v >> 16, pass = v & 0x7fff;
    VKLOG("[crumbs] the GPU last finished submission %u (low 16 bits) %s %u", sub, v & 0x8000 ? "a dispatch after pass" : "pass", pass);
    int shown = 0;
    for (unsigned i = g_cn > CRUMB_RING ? g_cn - CRUMB_RING : 0; i < g_cn && shown < 12; i++) { crumb_t *c = &g_cring[i % CRUMB_RING];
        if ((c->sub & 0xffff) < sub || ((c->sub & 0xffff) == sub && c->pass <= (int)pass)) continue;
        shown++; VKLOG("[crumbs] then submission %u pass %d (%u draws, %u dispatches):", c->sub, c->pass, c->draws, c->dispatches);
        for (int k = 0; k < c->n; k++) VKLOG("[crumbs]   shaders %016llx %016llx %016llx", (unsigned long long)c->k[k][0], (unsigned long long)c->k[k][1], (unsigned long long)c->k[k][2]); }
}
void vk_prof_end(void) {
    if (!g_prof_on || !g_prof_t0) return;
    extern uint64_t g_pkg_ns, g_pkg_n; uint64_t tot = tick() - g_prof_t0; g_prof_t0 = 0;
    // Include all submissions, even when a change brings them below the
    // slow-replay threshold. Bucket by present, not by submission count.
    static uint64_t window = UINT64_MAX, scratch_ns, allocated, reused, uploads;
    uint64_t w = g_tex_frame / 300;
    if (window == UINT64_MAX) window = w;
    if (w != window) {
        VKLOG("slow replay scratch window %llu: allocated %.1f MiB in %.2f ms, reused %.1f MiB, uploads %.2f ms",
              (unsigned long long)(window * 300), allocated / 1048576., scratch_ns / 1e6, reused / 1048576., uploads / 1e6);
        window = w;
        scratch_ns = allocated = reused = uploads = 0;
    }
    scratch_ns += g_prof3_ns[2];
    allocated += g_prof3_ns[3];
    reused += g_prof3_ns[4];
    uploads += g_pkg_ns - g_prof_pkg0;
    if (tot < 40000000ull) return;
    double ms = 1e-6; uint64_t known = g_prof_ns[0] + g_prof_ns[1] + g_prof_ns[2] + g_prof_ns[3] + g_prof_ns[4] + g_prof_ns[5] + g_prof_ns[6] + g_prof_ns[7];
    known -= nested_tex;
    uint64_t commands = g_vkst.ns_exec - prof_exec0;
    VKLOG("slow replay (present %llu) phases: setup %.2f ms, commands %.2f ms, outside both %.2f ms",
          (unsigned long long)g_tex_frame, prof_setup * ms, commands * ms,
          (tot > prof_setup + commands ? tot - prof_setup - commands : 0) * ms);
    VKLOG("slow replay (present %llu): %.1f ms; pipelines built here %llu in %.1f ms, textures %.1f ms (%llu packaged uploads, %.1f ms of it), pools sync %.1f ms, shader modules %.1f ms, pipeline binds %.1f ms, descriptor sets %.1f ms, cuts %.1f ms, compute pipelines %.1f ms, other %.1f ms; descriptor sets split: stage sets %.1f, pool prefetch %.1f, texture table set %.1f, pass end %.1f; pools backed late %.1f ms; image memory %.1f ms, evictions and budget %.1f ms, table entries looked at %llu",
          (unsigned long long)g_tex_frame, tot * ms, (unsigned long long)(g_vkst.pipes_built - g_prof_pipes0), g_prof_ns[0] * ms, g_prof_ns[1] * ms, (unsigned long long)(g_pkg_n - g_prof_npkg0),
          (g_pkg_ns - g_prof_pkg0) * ms, g_prof_ns[2] * ms, g_prof_ns[3] * ms, g_prof_ns[4] * ms, g_prof_ns[5] * ms, g_prof_ns[6] * ms, g_prof_ns[7] * ms, (tot > known ? tot - known : 0) * ms, g_prof2_ns[0] * ms, g_prof2_ns[1] * ms, g_prof2_ns[2] * ms, g_prof2_ns[3] * ms, g_prof2_ns[4] * ms, g_prof2_ns[5] * ms, g_prof2_ns[6] * ms, (unsigned long long)g_prof2_ns[7]);
    // Texture lookups may be inside descriptor construction. Scratch
    // allocation is also nested, so report it separately from the estimate.
    uint64_t dq = vk_dq_wait_ns() - g_prof_dq0;
    uint64_t covered = known + g_prof3_ns[0] + g_prof3_ns[1] + dq;
    VKLOG("slow replay (present %llu) waits: slots %.2f ms, recorder drains %.2f ms, graphics pipelines %.2f ms, estimated remainder %.2f ms",
          (unsigned long long)g_tex_frame, g_prof3_ns[0] * ms, dq * ms, g_prof3_ns[1] * ms, (tot > covered ? tot - covered : 0) * ms);
    VKLOG("slow replay (present %llu) scratch: allocated %.1f MiB in %.2f ms, reused %.1f MiB",
          (unsigned long long)g_tex_frame, g_prof3_ns[3] / 1048576., g_prof3_ns[2] * ms, g_prof3_ns[4] / 1048576.);
}
// Linear render targets (NVN LINEAR_RENDER_TARGET) are their storage on the Switch: the CPU can read what the GPU drew straight from the pool. Here a Vulkan image holds
// the drawing and the pool memory kept what it held before. Super Mario Odyssey's fluid surface (al::FluidSimulateWave: the Cap Kingdom ground fog's wave solver ends in a
// 128x128 RGBA16F linear target that the fog's vertex shader samples, and a 256x128 R32F one) is such a target. So a pass that drew into one copies each such colour
// target back to its storage, at its stride, marked as written by the GPU (the pools' copy-back carries it to the CPU). DM_VK_LIN_BACK=0 (live, A/B): not
static void lin_back(void) {
    for (int i = 0; i < S.ncol && i < 8; i++) {
        vkimg_t *im = P_att[i].im; const tex_t *t = S.rt_has_col[i] ? &S.rt_col[i] : NULL; const vkfmt_t *f = t ? vk_fmt(t->d.format) : NULL;
        if (!im || im->promoted || !t || !t->mem || !(t->d.flags & NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET) || !f || !f->bpb || f->bw > 1 || im->levels != 1 || im->layers != 1 || im->d != 1) continue;
        size_t stride = t->d.stride ? t->d.stride : (size_t)im->w * f->bpb, len = stride * (im->h - 1) + (size_t)im->w * f->bpb; VkBuffer b; VkDeviceSize o;
        if (stride % f->bpb || stride < (size_t)im->w * f->bpb || !vk_buf_at((uint64_t)(uintptr_t)t->mem, len, &b, &o) || o % f->bpb) continue;
        VkCommandBuffer cb = vk_cmd(); vk_img_barrier_all(cb);
        VkBufferImageCopy r = {o, (uint32_t)(stride / f->bpb), 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {im->w, im->h, 1}};
        vkCmdCopyImageToBuffer(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, b, 1, &r); vk_img_barrier_all(cb);
        void vk_gpu_wrote(uint64_t a, uint64_t n); vk_gpu_wrote((uint64_t)(uintptr_t)t->mem, len); vk_readback_unknown();
        { static int n; if (n++ < 4) VKLOG("linear render target %ux%u (nvn format %#x, stride %zu) copied back to its storage %p", im->w, im->h, t->d.format, stride, (void *)t->mem); }
    }
}
static struct { vkimg_t *dst; int slot; uint32_t lv, n, ly[8], w, h; } P_sm;   // a pass drawn into a scratch target (self_mrt_scratch, below)
static void self_mrt_copy(VkCommandBuffer cb, int back);
void vk_end_pass(void) {
    if (g_x_listpasses && S.pass_open == 1) { Dl_info di; void *ra = __builtin_return_address(0); uintptr_t base = dladdr((void *)vk_end_pass, &di) ? (uintptr_t)di.dli_fbase : 0; VKLOG("    ended from %#llx (%llu draws)", (unsigned long long)((uintptr_t)ra - base), (unsigned long long)g_pass_draws); list_reads("it"); }   // (DM_VK_TRACE_PASS=-2: who ends each pass)
    if (S.pass_open == 2 && P_cleared) (void)pass_commit();   // only clears: the pass still runs, for its load ops
    if (S.pass_open == 1) { extern uint32_t g_vk_pass_flags; g_vk_pass_flags = (uint32_t)(S.ncol & 15) | (S.daspect ? 16u : 0) | (S.daspect && P_da.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD ? 32u : 0) | (S.ncol && P_ca[0].loadOp == VK_ATTACHMENT_LOAD_OP_LOAD ? 64u : 0) | (P_split ? 128u : 0); }
    if (S.pass_open == 1) { extern void vk_tsg_end(void) __attribute__((weak)); if (vk_tsg_end) vk_tsg_end(); }
    if (S.pass_open == 1) { pass_journal_pass("end"); vk_occ_end(); if (S.rp_pass) vkCmdEndRenderPass(vk_cmd()); else vkCmdEndRendering(vk_cmd()); if (P_sm.dst) self_mrt_copy(vk_cmd(), 1); { extern uint64_t g_vk_pass_key; g_vk_pass_key = S.sh[1] ? S.sh[1]->key : 0; } void vk_pass_ts(int end, uint32_t w, uint32_t h, uint32_t fmt, uint32_t draws); vk_pass_ts(1, S.pass_w, S.pass_h, (uint32_t)(S.cfmt[0] & 0xffff) | ((uint32_t)(S.cfmt[1] & 0xffff) << 16), (uint32_t)g_pass_draws | (g_pass_draws ? (uint32_t)((g_pass_bb[2] - g_pass_bb[0]) & 0xffff) << 16 : 0));  pass_dump(); if (g_x_tracepass >= 0 && g_sub_pass - 1 == g_x_tracepass) { setenv("DM_VK_TRACE_PASS", "-1", 1); g_x_tracepass = -1; } }
    if (S.pass_open == 1 && g_lin_back && g_pass_draws) lin_back();
    if (S.pass_open == 1) crumb_mark(0);
    S.pass_open = 0; g_pruned_color = 0; S.bound_pipe = VK_NULL_HANDLE; g_tf_in_pass = 0; P_sm.dst = NULL;
}
// a pass end before something that reads or writes pool memory other than through a uniform binding (copies, fills, dispatches, buffer ↔ texture
// copies, the submission's end): the deferred uniform updates land first (draws read them through their shadows, so ordinary pass ends keep them)
void vk_end_pass_land(void) { vk_end_pass(); if (vk_sub_open()) { VkCommandBuffer vk_cmd_peek(void); vk_ubd_land(vk_cmd_peek()); } }   // (vk_ubd_land has a barrier of its own on either side: a run of dispatches stays open, gfx_vk_core.c vk_cmd)
static int pass_whole(VkRect2D r) { return !r.offset.x && !r.offset.y && r.extent.width >= S.pass_w && r.extent.height >= S.pass_h; }
// Only a native command-buffer boundary advances the depth/LRZ cut generation.
// A refused ordinary budget or exhausted slot must retain the current draw count.
// DM_VK_PART_PACE (live, default 1; 0 = the fixed thresholds alone): the parts of a long submission are spread over its draws. A submission has MAIN_CBS parts; cut
// at every DM_VK_CB_DRAWS / DM_VK_PASS_SPLIT draws, Donkey Kong Bananza's outdoor frames (about 12,000 draws) spent all of them in the first 3.6 ms of the replay on
// 128-draw slices of one cheap pass, and the other ~80 passes (about 14 ms of GPU work) went to the GPU together at the commit: the GPU idled 11 ms of the
// replay and then ran 15 ms after it (the DM_VK_PASS_TIMES "chain" line), which the game's frame-rate controller (its frame start to the GPU's end) read as a 30 ms frame
// and dropped to 30 / 20 fps. With pacing a cut also waits until the submission's remaining draws (estimated by the largest of the last eight submissions) shared
// over the parts left reach the threshold, so the parts last to the end of the frame and the GPU works while the replay records
static uint64_t part_pace(uint64_t floor) {
    if (!g_pace) return floor;
    uint64_t est = 0; for (int i = 0; i < 8; i++) if (g_sub_hist[i] > est) est = g_sub_hist[i];
    uint64_t done = g_vkst.draws - g_sub_d0; int left = vk_cmd_parts_left();
    if (left < 1 || est <= done) return floor;
    uint64_t per = (est - done) / (uint64_t)(left + 1);   // (the commit sends the last part)
    return per > floor ? per : floor;
}
// Reduce restarts in long depth-writing geometry-shader runs. Both the
// native lane and ordinary draw path must use the same threshold.
// The decision is per draw. The next state change can restore the base limit.
static inline uint64_t pass_split_target(void) {
    uint64_t target = (uint64_t)g_psplit;
    if (g_split_gs_depth && S.daspect && S.ds.dt && S.ds.dw && S.sh[2])
        target *= 2;
    return target;
}
// DM_VK_PASS_BUDGET: pace the first and later slices differently. A part
// may already contain earlier passes. Credit at most half a slice (bit 0),
// then amortize store/reload and submission costs after two cuts (bit 1).
// The two draw paths must agree on which draw belongs to the next slice.
// cb_draws includes the prospective draw, g_pass_draws does not.
static inline int pass_split_due(uint64_t cb_draws) {
    if (g_psplit <= 0 || g_x_cbdraws <= 0) return 0;
    uint64_t target = pass_split_target();
    if ((g_split_budget & 2) && g_split_continuations >= 2 && target == (uint64_t)g_psplit) target *= 2;
    if (g_pass_draws < target) {
        if (!(g_split_budget & 1) || g_split_continuations ||
            g_pass_draws < target - target / 2 || cb_draws <= target) return 0;
    }
    return cb_draws >= target && cb_draws >= part_pace(target);
}

static int pass_cut(int interior, uint64_t *cuts) {
    if (!interior && g_ord_parts >= 15) { vk_cmd_split_refused(0); return 0; }
    if (vk_cmd_parts_left() <= 0) { vk_cmd_split_refused(1); return 0; }
    if (g_x_landcut) vk_ubd_land(vk_cmd());
    if (!vk_cmd_split()) return 0;
    if (!interior) g_ord_parts++;
    g_cb_draws = 0; (*cuts)++; return 1;
}
// Adreno 8xx and an empty colour slot 0 (DM_VK_SLOT0_FILL). A pass whose colour attachments start past slot 0 (slot 0 a null view, VK_ATTACHMENT_UNUSED in a render
// pass) hung the GPU of an Adreno 830 and lost the device every frame: a OnePlus Pad 3 (driver 0x8032004a) whose pass bound a target in slot 5 with slots 0-4 empty, which a
// later pass drew into as slot 0; a scratch target in slot 0 alone fixed it (droidplay-core 87bd41d62, the idea). Preventive here: no such hang is known on the Odin 3's
// driver (512.800). Slot 0 of such a pass gets a scratch RGBA8 image at least the pass's size (one, grown when a pass is larger; the old ones stay: submissions in flight
// name their views), loaded and stored DONT_CARE (on a tiler it never leaves tile memory), and the pipelines write nothing to it (prepare_draw: write mask 0 where
// P_att[0] is the scratch). Single-sample, single-layer passes only. DM_VK_SLOT0_FILL=1 / 0 (start-up): on / off whatever the GPU; by default on for the Adreno 8xx
// (named "Adreno (TM) 8nn" by Qualcomm's driver and by Turnip) and for every Adreno on Qualcomm's own driver (droidplay-core e8feb01a1: an Adreno 730, driver V@0615.98,
// crashed in vkCmdEndRenderPass at every Mario Kart 8 Deluxe course load on a pass with slots 0-2 empty and slot 3 used; slot 0 filled, it ran), off elsewhere.
// The scratch's sides are rounded up to 512: a dynamic-resolution pass growing a few texels at a time (MK8D: 480x270, 484x272, 493x277...) made a new image each time
static vkimg_t g_s0_image; static VkImageView g_s0_view; static uint64_t g_s0_passes; static int g_s0_failed;
static int adreno_model(const VkPhysicalDeviceProperties *p) {   // 830 for "Adreno (TM) 830" (Qualcomm's vendor ID), 0 for any other GPU
    const char *n = p->vendorID == 0x5143 ? strstr(p->deviceName, "Adreno (TM) ") : NULL; return n ? atoi(n + 12) : 0;
}
static int slot0_fill_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("DM_VK_SLOT0_FILL"); int m = adreno_model(&V.props);
        int qcom = 0;   // Qualcomm's own driver (its driver ID; without one, its driverVersion's top bit, which Mesa's lacks), not Turnip however a build names it
        if (V.props.vendorID == 0x5143) { VkPhysicalDeviceDriverProperties dp = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES}; VkPhysicalDeviceProperties2 p2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &dp};
            if (vkGetPhysicalDeviceProperties2 && V.props.apiVersion >= VK_API_VERSION_1_2) vkGetPhysicalDeviceProperties2(V.pd, &p2);
            qcom = dp.driverID ? dp.driverID == VK_DRIVER_ID_QUALCOMM_PROPRIETARY : (V.props.driverVersion & 0x80000000u) != 0; }
        on = e && *e ? atoi(e) != 0 : (m >= 800 && m < 900) || (m && qcom);
        VKLOG("empty colour slot 0: %s (DM_VK_SLOT0_FILL%s; %s)", on ? "a scratch target there in multi-target passes" : "left empty", e && *e ? "" : " default", V.props.deviceName); }
    return on;
}
// whether a pass of ncol colour slots, slot 0 without a view, gets the scratch there
static int slot0_fill_wanted(int ncol, int slot0_view, uint32_t samples, uint32_t layers) { return ncol > 1 && !slot0_view && samples == 1 && layers == 1 && slot0_fill_on(); }
static int slot0_scratch(uint32_t w, uint32_t h) {   // the scratch image, at least w x h; 0: none could be made (the slot stays empty)
    if (g_s0_view && g_s0_image.w >= w && g_s0_image.h >= h) return 1;
    if (g_s0_failed) return 0;
    vkimg_t im = {0}; VkImageView v = VK_NULL_HANDLE;
    im.w = w > g_s0_image.w ? w : g_s0_image.w; im.h = h > g_s0_image.h ? h : g_s0_image.h;
    im.w = (im.w + 511) & ~511u; im.h = (im.h + 511) & ~511u;   // whole 512s: a pass growing by a few texels reuses it (above)
    VkImageCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, NULL, 0, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {im.w, im.h, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT,
                            VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, NULL, VK_IMAGE_LAYOUT_UNDEFINED};
    if (vkCreateImage(V.dev, &ci, NULL, &im.img)) goto fail;
    VkMemoryRequirements mr; vkGetImageMemoryRequirements(V.dev, im.img, &mr);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, mr.size, vk_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)};
    vk_mem_tag = "slot0-scratch"; VkResult r = vkAllocateMemory(V.dev, &ai, NULL, &im.mem); vk_mem_tag = NULL;
    if (r || vkBindImageMemory(V.dev, im.img, im.mem, 0)) goto fail;
    VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, NULL, 0, im.img, VK_IMAGE_VIEW_TYPE_2D, ci.format, {0, 0, 0, 0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (vkCreateImageView(V.dev, &vi, NULL, &v)) goto fail;
    VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                              VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im.img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    vkCmdPipelineBarrier(vk_cmd(), VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0, NULL, 0, NULL, 1, &b);
    im.fmt = ci.format; im.usage = ci.usage; im.aspect = VK_IMAGE_ASPECT_COLOR_BIT; im.d = im.layers = im.levels = im.samples = 1; im.vtype = VK_IMAGE_VIEW_TYPE_2D; im.layout = VK_IMAGE_LAYOUT_GENERAL;
    VKLOG("empty colour slot 0: scratch target %ux%u (DM_VK_SLOT0_FILL)", im.w, im.h);
    g_s0_image = im; g_s0_view = v; return 1;   // (the one before stays: a submission in flight may still name its view)
fail:
    VKLOG("[RED] empty colour slot 0: no scratch target %ux%u could be made: such passes keep it empty from here", im.w, im.h); g_s0_failed = 1;
    if (v) vkDestroyImageView(V.dev, v, NULL);
    if (im.img) vkDestroyImage(V.dev, im.img, NULL);
    if (im.mem) vkFreeMemory(V.dev, im.mem, NULL);
    return 0;
}

// Several colour targets that are layers of one mip level of one image (DM_VK_SELF_MRT, default on; 0 at start-up: off). Ocarina of Time builds the mip levels
// of its two 128x128 reflection cubes (B10G11R11) that way: for each level a pass with six targets, the six faces of that level, whose fragment shader samples the same
// cube one level up. On the Adreno 830 (Qualcomm's driver 0x80320048) a pass whose targets are layers of one image puts its outputs into the wrong layers: with a fragment
// shader that writes one constant colour per output, face 1 got output 2's colour, face 2 output 0's, faces 4 and 5 output 0's too, with stray 8-pixel blocks of the
// others (uniforms, views, sampler and barriers all checked right; so drawing into layers of one scratch image, tried first, was no better). The levels past the first came out
// flat or nearly black, and the water of Kokiri Forest, which reads the rougher levels more the steeper the camera looks down, went black as the camera was raised. Such a
// pass draws into one scratch image per target instead (the level's contents copied in first: the pass loads), and its end copies each into its face of the level
#define SM_N 32
static struct { vkimg_t im[8]; VkImageView v[8]; } g_sm[SM_N]; static int g_sm_n, g_sm_failed;
static int self_mrt_on(void) { static int on = -1; if (on < 0) { const char *e = qcwa_env("DM_VK_SELF_MRT"); on = e && *e ? atoi(e) : !V.turnip; } return on; }
static int self_mrt_scratch(VkFormat fmt, uint32_t w, uint32_t h) {   // the scratch image's slot; -1: none could be made (the pass draws into the image itself)
    for (int i = 0; i < g_sm_n; i++) if (g_sm[i].im[0].fmt == fmt && g_sm[i].im[0].w == w && g_sm[i].im[0].h == h) return i;
    if (g_sm_failed || g_sm_n >= SM_N) return -1;
    vkimg_t im[8]; VkImageView v[8] = {0}; memset(im, 0, sizeof im);
    for (uint32_t l = 0; l < 8; l++) {
        VkImageCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, NULL, 0, VK_IMAGE_TYPE_2D, fmt, {w, h, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, NULL, VK_IMAGE_LAYOUT_UNDEFINED};
        if (vkCreateImage(V.dev, &ci, NULL, &im[l].img)) goto fail;
        VkMemoryRequirements mr; vkGetImageMemoryRequirements(V.dev, im[l].img, &mr);
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, mr.size, vk_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)};
        vk_mem_tag = "self-mrt-scratch"; VkResult r = vkAllocateMemory(V.dev, &ai, NULL, &im[l].mem); vk_mem_tag = NULL;
        if (r || vkBindImageMemory(V.dev, im[l].img, im[l].mem, 0)) goto fail;
        VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, NULL, 0, im[l].img, VK_IMAGE_VIEW_TYPE_2D, fmt, {0, 0, 0, 0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        if (vkCreateImageView(V.dev, &vi, NULL, &v[l])) goto fail;
        VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL, 0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                  VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im[l].img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        vkCmdPipelineBarrier(vk_cmd(), VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &b);
        im[l].w = w; im[l].h = h; im[l].fmt = fmt; im[l].usage = ci.usage; im[l].aspect = VK_IMAGE_ASPECT_COLOR_BIT; im[l].d = im[l].levels = im[l].samples = im[l].layers = 1; im[l].vtype = VK_IMAGE_VIEW_TYPE_2D; im[l].layout = VK_IMAGE_LAYOUT_GENERAL; }
    VKLOG("colour targets in one mip level of one image: scratch targets %ux%u format %d (DM_VK_SELF_MRT)", w, h, (int)fmt);
    memcpy(g_sm[g_sm_n].im, im, sizeof im); memcpy(g_sm[g_sm_n].v, v, sizeof v); return g_sm_n++;
fail:
    VKLOG("[RED] colour targets in one mip level of one image: no scratch target %ux%u format %d could be made: such passes draw into the image itself from here", w, h, (int)fmt); g_sm_failed = 1; return -1;
}
static void self_mrt_copy(VkCommandBuffer cb, int back) {   // the level's layers into the scratch images (before the pass) or back (after it)
    vkimg_t *sc = g_sm[P_sm.slot].im;
    vk_img_barrier_all(cb);
    for (uint32_t i = 0; i < P_sm.n; i++) { VkImageSubresourceLayers a = {VK_IMAGE_ASPECT_COLOR_BIT, P_sm.lv, P_sm.ly[i], 1}, b = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        VkImageCopy r = {back ? b : a, {0, 0, 0}, back ? a : b, {0, 0, 0}, {P_sm.w, P_sm.h, 1}};
        vkCmdCopyImage(cb, back ? sc[i].img : P_sm.dst->img, VK_IMAGE_LAYOUT_GENERAL, back ? P_sm.dst->img : sc[i].img, VK_IMAGE_LAYOUT_GENERAL, 1, &r); }
    vk_img_barrier_all(cb);
}
static int begin_pass(void) {
    if (S.pass_open) return 1;
    g_pruned_color = 0;
    int psplit = g_psplit_now; g_psplit_now = 0;   // a pass split (prepare_draw): taken before any early return, so the flag never forces a later pass's cut
    VkCommandBuffer cb = vk_cmd_peek();
    VkRenderingAttachmentInfo *ca = P_ca; memset(ca, 0, sizeof P_ca);
    for (int i = 0; i < 9; i++) P_att[i].im = NULL;
    VkRenderingAttachmentInfo da = {0}, sa = {0};
    uint32_t w = UINT32_MAX, h = UINT32_MAX, layers = UINT32_MAX, samples = 1; int ncol = 0, have = 0;
    for (int i = 0; i < S.rt_n; i++) {
        S.cfmt[i] = VK_FORMAT_UNDEFINED;
        ca[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO; ca[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL; ca[i].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD; ca[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        if (!S.rt_has_col[i]) continue;
        vkimg_t *im; VkImageView v = vk_tex_view(&S.rt_col[i], S.rt_has_cview[i] ? &S.rt_cview[i] : NULL, 0xff, 0, 1, &im);
        if (!v) continue;
        vk_tex_prepare(cb, im);
        uint32_t lv = S.rt_has_cview[i] && S.rt_cview[i].set_levels ? S.rt_cview[i].base_level : 0;
        uint32_t iw = im->w >> lv ? im->w >> lv : 1, ih = im->h >> lv ? im->h >> lv : 1;
        // a block-compressed texture drawn into through an uncompressed view (RGBA32UI over BC3: one texel per 4x4 block, Mario Kart 8 Deluxe compressing its
        // reflection cubemaps on the GPU) is that view's size in blocks: with the texel size the render area was 16 times the attachment, which Vulkan does not allow (the render area must lie within every attachment view)
        { const vkfmt_t *tf = vk_fmt(S.rt_col[i].d.format), *vf = S.rt_has_cview[i] && S.rt_cview[i].set_format ? vk_fmt(S.rt_cview[i].format) : tf;
          if (tf && vf && tf->compressed && !tf->dec && !vf->compressed && tf->bw && tf->bh) { iw = (iw + tf->bw - 1) / tf->bw; ih = (ih + tf->bh - 1) / tf->bh;
              static int said; if (!said++) VKLOG("colour target: block-compressed format %#x drawn through view format %#x: pass in blocks, %ux%u", S.rt_col[i].d.format, S.rt_cview[i].format, iw, ih); } }
        if (iw < w) w = iw; if (ih < h) h = ih; samples = im->samples; have = 1;
        ca[i].imageView = v; S.cfmt[i] = vk_view_fmt; ncol = i + 1; P_att[i].im = im;   // (the view's format: a render pass's attachment and its pipelines take it)
        P_att[i].fmt = vk_view_fmt; P_att[i].layers = vk_view_layers ? vk_view_layers : 1; P_att[i].w = iw; P_att[i].h = ih;
        if (P_att[i].layers < layers) layers = P_att[i].layers;
    }
    for (int i=0;i<8;i++) P_alias_views[i]=ca[i].imageView;
    color_alias_map((uint32_t)ncol,P_alias_views,S.chmask.mask,P_alias);
    for (int i=0;i<ncol;i++) if (P_alias[i]!=i) {
        ca[i].imageView=VK_NULL_HANDLE;ca[i].loadOp=VK_ATTACHMENT_LOAD_OP_DONT_CARE;ca[i].storeOp=VK_ATTACHMENT_STORE_OP_DONT_CARE;
        S.cfmt[i]=VK_FORMAT_UNDEFINED;P_att[i].im=NULL;
        static int said;if (!said++) VKLOG("inactive colour attachment alias: slot %d uses slot %u (one image load/store)",i,(unsigned)P_alias[i]);
    }
    S.dfmt = VK_FORMAT_UNDEFINED; S.daspect = 0;
    if (S.rt_has_dep) {
        vkimg_t *im; VkImageView v = vk_tex_view(&S.rt_dep, S.rt_has_dview ? &S.rt_dview : NULL, 0xff, 0, 1, &im);
        if (v) {
            vk_tex_prepare(cb, im);
            uint32_t lv = S.rt_has_dview && S.rt_dview.set_levels ? S.rt_dview.base_level : 0;
            uint32_t iw = im->w >> lv ? im->w >> lv : 1, ih = im->h >> lv ? im->h >> lv : 1;
            if (iw < w) w = iw; if (ih < h) h = ih; samples = im->samples; have = 1;
            da = (VkRenderingAttachmentInfo){VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, NULL, v, VK_IMAGE_LAYOUT_GENERAL, 0, NULL, VK_IMAGE_LAYOUT_UNDEFINED, VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE};
            S.dfmt = im->fmt; S.daspect = im->aspect; P_att[8].im = im; P_att[8].fmt = vk_view_fmt; P_att[8].layers = vk_view_layers ? vk_view_layers : 1; P_att[8].w = iw; P_att[8].h = ih;
            if (P_att[8].layers < layers) layers = P_att[8].layers;
            if (im->aspect & VK_IMAGE_ASPECT_STENCIL_BIT) sa = da;
        }
    }
    if (!have) {
        // No target at all was set (NVN allows it: vertex shaders that write memory under rasterizer discard, fragment shaders with image stores). Nintendo Switch 2 Welcome
        // Tour draws about 76 a frame that way in its expo lobby (skipped before, 4 % of its draws); Vulkan has passes with no attachments too, sized here by the viewport. A
        // target that was set but has no usable image (a view that failed) is still skipped: such a draw would put nothing anywhere
        int bound = S.rt_has_dep; for (int i = 0; i < S.rt_n && i < 8; i++) bound |= S.rt_has_col[i] || S.rt_bad[i];   // (a slot set to something not a texture: failed, skipped as upstream nx2android #194 does)
        if (bound) { VKRED_ONCE(30, "draw with no usable render target: skipped"); return 0; }
        if (!noatt_on()) { static int n; if (n++ < 4) VKLOG("[RED] draw with no render target set (rasterizer discard %d, vertex %016llx, fragment %016llx): skipped (DM_VK_NOATT=1 runs such draws; they hung the Adreno 830 in Welcome Tour)",
                                                           S.rast_discard, S.sh[0] ? (unsigned long long)S.sh[0]->key : 0ull, S.sh[1] ? (unsigned long long)S.sh[1]->key : 0ull); return 0; }
        float vx = S.vp[0][0] > 0 ? S.vp[0][0] : 0, vy = S.vp[0][1] > 0 ? S.vp[0][1] : 0, vw = S.vp[0][2], vh = S.vp[0][3];
        w = vw > 0 ? (uint32_t)(vx + vw + 0.5f) : 1; h = vh > 0 ? (uint32_t)(vy + vh + 0.5f) : 1;
        if (noatt_iso()) { vk_end_pass_land(); cb = vk_cmd(); }   // the updates recorded before the draw land before it (no pass is open here; see noatt_on)
        if (w > 16384) w = 16384; if (h > 16384) h = 16384; if (!w) w = 1; if (!h) h = 1; layers = 1; samples = 1; ncol = 0;
        static int n; if (n++ < 6) VKLOG("pass with no attachments (%d target slots set, none a texture): rasterizer discard %d, vertex %016llx, fragment %016llx, %ux%u from the viewport", S.rt_n, S.rast_discard,
                                         S.sh[0] ? (unsigned long long)S.sh[0]->key : 0ull, S.sh[1] ? (unsigned long long)S.sh[1]->key : 0ull, w, h);
    }
    if (have && slot0_fill_wanted(ncol, ca[0].imageView != VK_NULL_HANDLE, samples, layers) && slot0_scratch(w, h)) {   // an Adreno 8xx's empty slot 0 (DM_VK_SLOT0_FILL, above)
        ca[0] = (VkRenderingAttachmentInfo){VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, NULL, g_s0_view, VK_IMAGE_LAYOUT_GENERAL, 0, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED,
                                            VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE};
        S.cfmt[0] = VK_FORMAT_R8G8B8A8_UNORM; P_att[0].im = &g_s0_image; P_att[0].fmt = VK_FORMAT_R8G8B8A8_UNORM; P_att[0].layers = 1; P_att[0].w = g_s0_image.w; P_att[0].h = g_s0_image.h;
        if (g_s0_passes++ < 4) VKLOG("empty colour slot 0: scratch target for a %ux%u pass with %d colour slots (DM_VK_SLOT0_FILL; %llu so far)", w, h, ncol, (unsigned long long)g_s0_passes);
    }
    // The cut (DM_VK_CB_DRAWS): only before a pass whose depth attachment no earlier pass of this submission drew with. Adreno keeps a low-resolution copy of a depth
    // attachment (LRZ) that it trusts within a command buffer; a pass that goes on with a depth buffer begun in an earlier command buffer had whole 8x8 blocks of its
    // nearest objects rejected in some frames (NEO: bushes, trees and the phone booth near the camera flickered light blue). DM_VK_X_CUTANY=1 cuts before any pass.
    // The rule looks only at the pass at the cut: a later pass may still go on with a depth buffer drawn before it. Hades II cuts before its depth-less passes and then
    // goes on with the 1280x720 D24S8 of the passes before the cut: its lights went out for single frames while Melinoe walked near them (one-frame dark spikes in
    // 6-23 of 600 recorded frames; 0 with DM_VK_CB_DRAWS=0, also 2-15 with the parts submitted together, 135 without the LRZ touches). Such a pass first gets a texel of its
    // depth written back (lrz_touch), the transfer write that made Adreno drop a stale LRZ for Xenoblade Chronicles 3 (DM_VK_LRZ_TOUCH=0 leaves it out)
    // The write has its own cost: Animal Crossing: New Horizons' island lost its lit ground in a full-width band over the top third (the first bin row of a later pass)
    // in 6-22 of 60 frames with it, 0 of 60 with only a read at the cut (DM_VK_LRZ_TOUCH bit 16 without bit 8) or with no cuts; the texel at the far corner instead
    // of the first kept the band at the top. That profile runs uncut (DM_VK_CB_DRAWS=0, also 2.4 ms less GPU); the default here stays the write Hades II was checked with
    static uint64_t g_cuts; int cut_touch = 0;
    // The attachment lookups above already resolved and marked these images written for this pass.
    vkimg_t *dim = P_att[8].im;
    uint32_t first_draws = vk_first_prefix_draws();
    // Claim the first graphics-containing physical submission even before it has
    // enough draws. Later submissions of this frame must not inherit eligibility.
    int first = first_draws && vk_first_prefix_eligible();
    int prefix = first && g_x_cbdraws > 0 && g_cb_draws >= part_pace(first_draws);
    // DM_VK_IDLE_CUT=N (start-up; 0 = off): at a pass start with at least N draws recorded in the current part, while the GPU has nothing committed left to run and no part
    // of this submission was sent yet (vk_gpu_drained), the part goes now instead of at the paced threshold. Measured cause (2026-12-03, OoT village, logical queues): the
    // replay begins each frame only when the game signals its frame event right after the GPU's end of the frame before, and sent its first part 2-3 ms later: the GPU idled
    // that long every frame (frame 20.5 ms at GPU 17.3 ms with the hold off). Only the cut's timing changes: the same commands, in the same order, in more parts
    static int idle_cut = -1; if (idle_cut < 0) { const char *e = getenv("DM_VK_IDLE_CUT"), *ps_e = getenv("DM_VK_PASS_SPLIT"); int ps_v = ps_e ? atoi(ps_e) : 0; idle_cut = e && atoi(e) > 0 ? atoi(e) : 0; if (idle_cut && ps_v > idle_cut) { VKLOG("idle cut: raised floor %d -> %d to match DM_VK_PASS_SPLIT", idle_cut, ps_v); idle_cut = ps_v; } if (idle_cut) VKLOG("idle cut: the first part of a submission goes at a pass start once it has %d draws while the GPU is drained (DM_VK_IDLE_CUT)", idle_cut); }
    // DM_VK_IDLE_FEED=K (start-up, default 1): up to K idle cuts a submission, each when the GPU has run everything sent so far (vk_gpu_feed_drained; see gfx_vk_core.c).
    // With TU_DEBUG nolrz (no LRZ at all, the reason for the depth rule below) an idle cut may also go before a pass whose depth an earlier pass of this submission drew
    // (DM_VK_IDLE_ANYDEPTH=0: keep the depth rule). Default off: K=1 is the old single cut
    static int idle_feed = -1, idle_anyd = 0; static uint64_t g_feed_parts_at, g_feed_epoch;
    if (idle_feed < 0) { const char *e = getenv("DM_VK_IDLE_FEED"); idle_feed = e && atoi(e) > 1 ? atoi(e) : 1; const char *td = getenv("TU_DEBUG"), *ad = getenv("DM_VK_IDLE_ANYDEPTH");
        idle_anyd = idle_feed > 1 && td && strstr(td, "nolrz") && !(ad && !atoi(ad));
        if (idle_feed > 1) VKLOG("idle feed: up to %d parts a submission go early while the GPU is drained%s (DM_VK_IDLE_FEED)", idle_feed, idle_anyd ? ", before any pass (nolrz)" : ""); }
    if (g_feed_epoch != g_set_epoch) { g_feed_epoch = g_set_epoch; g_feed_parts_at = 0; }
    int idle = idle_cut && g_x_cbdraws > 0 && g_cb_draws >= (uint64_t)idle_cut && (idle_feed > 1 ? g_feed_parts_at < (uint64_t)idle_feed && vk_gpu_feed_drained() : vk_gpu_drained());
    static uint64_t g_idle_cuts;
    int depth_ok = !dim || dim->depth_sub != g_set_epoch || g_x_cutany;
    if (psplit || (g_x_cbdraws > 0 && (((g_cb_draws >= part_pace((uint64_t)g_x_cbdraws) || prefix || idle) && depth_ok) || (idle && idle_anyd)))) {   // (a pass split: prepare_draw checked the depth rule and the part budget)
        vk_feed_fence_want = idle_feed > 1;   // (every part while feeding is on: its progress then stays known)
        int cut_ok = pass_cut(psplit, &g_cuts); vk_feed_fence_want = 0;
        if (cut_ok && idle) g_feed_parts_at++;
        if (cut_ok) {
            cb = vk_cmd();   // deferred uniform updates stay deferred unless explicitly requested above
            if (prefix) vk_first_prefix_report();
            if (idle && ++g_idle_cuts % 600 == 1) VKLOG("idle cut: %llu parts sent early while the GPU was drained", (unsigned long long)g_idle_cuts);
        }
    }
    if (dim) { cut_touch = (g_lrz_touch & (LRZ_CUT | LRZ_CUT_RD)) && dim->depth_sub == g_set_epoch && dim->depth_cut != g_cuts; dim->depth_sub = g_set_epoch; dim->depth_cut = g_cuts; }
    { static int n; uint32_t cs[9] = {0}; int any = 0, mis = 0; uint32_t s0 = 0;   // multisampled passes: every attachment's sample count (they must agree)
      for (int i = 0; i < ncol; i++) if (ca[i].imageView) { cs[i] = P_att[i].im->samples; if (cs[i] > 1) any = 1; if (!s0) s0 = cs[i]; else if (cs[i] != s0) mis = 1; }
      if (da.imageView) { cs[8] = dim->samples; if (cs[8] > 1) any = 1; if (s0 && cs[8] != s0) mis = 1; }
      if ((any || mis) && n < 10) { n++; VKLOG("pass %ux%u samples: colour %u %u %u %u, depth %u%s", w, h, cs[0], cs[1], cs[2], cs[3], cs[8], mis ? " MISMATCH" : ""); } }
    const int pbd = 2;
    const int x_bopt_bp = 3;
    static vkimg_t *g_prev_att[9];
    if (g_bar_since_pass) memset(g_prev_att, 0, sizeof g_prev_att);
    if (!g_x_nobar && !(pbd && g_fs_buffer_mesh) && !(pbd >= 2 && g_bar_since_pass)) {
        if (x_bopt_bp >= 3) {
            int overlap = 0;
            for (int i = 0; i < 9 && !overlap; i++) {
                vkimg_t *im = i < 8 ? (i < ncol && ca[i].imageView ? P_att[i].im : NULL) : (da.imageView ? P_att[8].im : NULL);
                if (!im) continue;
                for (int j = 0; j < 9; j++) if (g_prev_att[j] == im) { overlap = 1; break; }
            }
            cb = vk_cmd();
            if (overlap) {
                VkMemoryBarrier b = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
                                     VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                                     VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT};
                vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                                     VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, 0, 1, &b, 0, NULL, 0, NULL);
            }
        } else {
            cb = vk_cmd_for_full_bar(); vk_img_barrier_all(cb);
        }
    } else { cb = vk_cmd(); }
    for (int i = 0; i < 8; i++) g_prev_att[i] = (i < ncol && ca[i].imageView) ? P_att[i].im : NULL;
    g_prev_att[8] = da.imageView ? P_att[8].im : NULL;
    g_bar_since_pass = 0;
    P_sm.dst = NULL;
    if (ncol > 1 && ncol <= 8 && samples == 1 && layers == 1 && !da.imageView && self_mrt_on()) {   // (self_mrt_scratch)
        vkimg_t *one = P_att[0].im; uint32_t lv0 = 0; int ok = one && one->aspect == VK_IMAGE_ASPECT_COLOR_BIT && one->samples == 1;
        for (int i = 0; ok && i < ncol; i++) { uint32_t lv = S.rt_has_cview[i] && S.rt_cview[i].set_levels ? S.rt_cview[i].base_level : 0; if (!i) lv0 = lv;
            ok = ca[i].imageView && P_att[i].im == one && lv == lv0 && P_att[i].fmt == (uint32_t)one->fmt && P_att[i].w == w && P_att[i].h == h && S.rt_has_cview[i] && S.rt_cview[i].set_layers && S.rt_cview[i].min_layer < one->layers; }
        int slot = ok ? self_mrt_scratch(one->fmt, w, h) : -1;
        if (slot >= 0) { cb = vk_cmd(); P_sm.dst = one; P_sm.slot = slot; P_sm.lv = lv0; P_sm.n = (uint32_t)ncol; P_sm.w = w; P_sm.h = h;
            for (int i = 0; i < ncol; i++) { P_sm.ly[i] = S.rt_cview[i].min_layer; ca[i].imageView = g_sm[slot].v[i]; P_att[i].im = &g_sm[slot].im[i]; }
            self_mrt_copy(cb, 0);
            static int n; if (n++ < 4) VKLOG("pass %ux%u with %d colour targets in level %u of one image: drawn into a scratch target and copied back (DM_VK_SELF_MRT)", w, h, ncol, lv0); }
    }
    if (cut_touch) lrz_touch(dim, (g_lrz_touch & LRZ_CUT) != 0);   // (after the barrier: the earlier command buffer's depth writes come first)
    if (g_x_depth) { da.loadOp = sa.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE; da.storeOp = sa.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE; }
    if (g_x_color) for (int i = 0; i < ncol; i++) ca[i].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    P_da = da; P_sa = sa; P_cleared = 0; P_split = psplit;
    if (!psplit) g_split_continuations = 0;
    else if (g_split_continuations < 2) ++g_split_continuations;
    P_ri = (VkRenderingInfo){VK_STRUCTURE_TYPE_RENDERING_INFO, NULL, 0, {{0, 0}, {w, h}}, layers, 0, (uint32_t)ncol, P_ca,
                             (S.daspect & VK_IMAGE_ASPECT_DEPTH_BIT) ? &P_da : NULL, (S.daspect & VK_IMAGE_ASPECT_STENCIL_BIT) ? &P_sa : NULL};
    S.pass_open = 2; S.pass_w = w; S.pass_h = h; S.samples = samples; S.ncol = ncol; S.bound_pipe = VK_NULL_HANDLE;
    g_noatt_open = !have && noatt_iso();
    if (g_mrt_active) mrt_attach();
    return 1;
}
static void mrt_support(int st, const vkshader_t *s, VkDescriptorBufferInfo *bi) {
    if (!g_mrt_active || g_mrt_observer || st != 1 || s->key != g_mrt_key) return;
    VkBuffer b; VkDeviceSize o;
    uint8_t *p = vk_scratch(VK_SUPPORT_BYTES, V.props.limits.minUniformBufferOffsetAlignment, &b, &o);
    vk_support_values(p); memcpy(p + LIGHT_DIAG_OFFSET, &g_mrt_mode, sizeof g_mrt_mode);
    *bi = (VkDescriptorBufferInfo){b, o, VK_SUPPORT_BYTES}; // immutable until this submission completes
}
// Diagnostic only: one extra native attachment for the audited CCA396 draw.
// Skip the first matching presentation, then modes1..12, once per presentation.
// Readbacks have their own fences/filenames and do not consume the ordinary dumper.
enum { MRT_MODES = 12, MRT_DUMPS = 3 * MRT_MODES };
static vkimg_t g_mrt_image, *g_mrt_color; static VkImageView g_mrt_view;
static pdump_t g_mrt_dumps[MRT_DUMPS]; static unsigned g_mrt_ndump, g_mrt_done, g_mrt_fixed_mode;
static uint64_t g_mrt_first = UINT64_MAX, g_mrt_last = UINT64_MAX;
static int g_mrt_config = -1, g_mrt_clear, g_mrt_failed;
static unsigned g_mrt_skip, g_mrt_qualifying;
static uint32_t g_mrt_width=128,g_mrt_height=128;
static VkFormat g_mrt_format=VK_FORMAT_R32G32B32A32_SFLOAT;
static uint32_t mrt_active_slots(int n, const uint8_t has[8]) {
    uint32_t mask = 0;
    for (int i = 0; i < n && i < 8; i++) if (has[i]) mask |= 1u << i;
    return mask;
}
static int mrt_match(uint64_t key, uint32_t count, uint32_t instances, int prim, int indirect, int indexed,
                     uint32_t ncol, uint32_t w, uint32_t h, uint32_t format, uint32_t samples,
                     uint32_t layers, uint32_t level, uint32_t layer) {
    return g_mrt_key && !g_mrt_failed && g_mrt_done < (g_mrt_fixed_mode ? 1u : MRT_MODES) && key == g_mrt_key &&
        count == 396 && instances <= 1 && prim == 4 && !indirect && indexed && ncol == 1 &&
        w == 128 && h == 128 && format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 &&
        samples == 1 && layers >= 6 && !level && !layer;
}
static int mrt_choose(uint64_t present) {
    if (g_mrt_first == UINT64_MAX) {
        g_mrt_first = g_mrt_last = present;
        VKLOG("MRT diagnostic: skipped cold first matching present %llu", (unsigned long long)present); return 0;
    }
    if (present <= g_mrt_first || present == g_mrt_last || g_mrt_done >= (g_mrt_fixed_mode ? 1u : MRT_MODES)) return 0;
    g_mrt_last = present; g_mrt_mode = g_mrt_fixed_mode ? g_mrt_fixed_mode : g_mrt_done + 1; return 1;
}
static int mrt_image_create(void) {
    if (g_mrt_image.img) return 1;
    VkFormatProperties fp; vkGetPhysicalDeviceFormatProperties(V.pd, g_mrt_format, &fp);
    if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) ||
        !(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_TRANSFER_SRC_BIT)) return 0;
    VkImageCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, NULL, 0, VK_IMAGE_TYPE_2D,
        g_mrt_format, {g_mrt_width,g_mrt_height,1}, 1, 1, VK_SAMPLE_COUNT_1_BIT,
        VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        VK_SHARING_MODE_EXCLUSIVE, 0, NULL, VK_IMAGE_LAYOUT_UNDEFINED};
    VkResult r = vkCreateImage(V.dev, &ci, NULL, &g_mrt_image.img); if (r) goto fail;
    VkMemoryRequirements mr; vkGetImageMemoryRequirements(V.dev, g_mrt_image.img, &mr);
    uint32_t type = vk_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    if (type == UINT32_MAX) goto fail;
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, mr.size, type};
    if (vkAllocateMemory(V.dev, &ai, NULL, &g_mrt_image.mem) ||
        vkBindImageMemory(V.dev, g_mrt_image.img, g_mrt_image.mem, 0)) goto fail;
    VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, NULL, 0, g_mrt_image.img,
        VK_IMAGE_VIEW_TYPE_2D, ci.format, {0,0,0,0}, {VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1}};
    if (vkCreateImageView(V.dev, &vi, NULL, &g_mrt_view)) goto fail;
    g_mrt_image.fmt=ci.format;g_mrt_image.usage=ci.usage;g_mrt_image.aspect=VK_IMAGE_ASPECT_COLOR_BIT;
    g_mrt_image.w=g_mrt_width;g_mrt_image.h=g_mrt_height;g_mrt_image.d=g_mrt_image.layers=g_mrt_image.levels=g_mrt_image.samples=1;
    g_mrt_image.vtype=VK_IMAGE_VIEW_TYPE_2D;
    VkImageMemoryBarrier barrier={VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,NULL,0,VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED,VK_IMAGE_LAYOUT_GENERAL,VK_QUEUE_FAMILY_IGNORED,VK_QUEUE_FAMILY_IGNORED,
        g_mrt_image.img,{VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1}};
    vkCmdPipelineBarrier(vk_cmd(),VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        0,0,NULL,0,NULL,1,&barrier);
    g_mrt_image.layout=VK_IMAGE_LAYOUT_GENERAL;return 1;
fail:
    if(g_mrt_view)vkDestroyImageView(V.dev,g_mrt_view,NULL);
    if(g_mrt_image.img)vkDestroyImage(V.dev,g_mrt_image.img,NULL);
    if(g_mrt_image.mem)vkFreeMemory(V.dev,g_mrt_image.mem,NULL);
    memset(&g_mrt_image,0,sizeof g_mrt_image);g_mrt_view=VK_NULL_HANDLE;return 0;
}
static int mrt_copy(vkimg_t *im, unsigned slot, int after) {
    if (!im || g_mrt_ndump >= MRT_DUMPS) return 0;
    pdump_t d={0}; d.w=g_mrt_width;d.h=g_mrt_height;d.depth=1;d.f=d.view_format=im->fmt;d.key=g_mrt_key;
    d.raw_bytes=(uint64_t)g_mrt_width*g_mrt_height*(slot?16u:4u);d.binding=slot;d.dispatch=g_mrt_mode;d.after=after;
    d.present=g_tex_frame;d.frame=vk_frame_current();d.fence=mtl_last_fence()+1;d.pass=g_sub_pass-1;
    VkBufferCreateInfo bi={VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,NULL,0,d.raw_bytes,VK_BUFFER_USAGE_TRANSFER_DST_BIT,VK_SHARING_MODE_EXCLUSIVE};
    if(vkCreateBuffer(V.dev,&bi,NULL,&d.b))goto fail;
    VkMemoryRequirements mr;vkGetBufferMemoryRequirements(V.dev,d.b,&mr);
    uint32_t type=vk_mem_type(mr.memoryTypeBits,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_CACHED_BIT,0);
    if(type==UINT32_MAX)type=vk_mem_type(mr.memoryTypeBits,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,0);
    if(type==UINT32_MAX)goto fail;
    VkMemoryAllocateInfo ai={VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,NULL,mr.size,type};
    if(vkAllocateMemory(V.dev,&ai,NULL,&d.m)||vkBindBufferMemory(V.dev,d.b,d.m,0)||vkMapMemory(V.dev,d.m,0,VK_WHOLE_SIZE,0,&d.p))goto fail;
    VkCommandBuffer cb=vk_cmd();vk_img_barrier_all(cb);
    VkBufferImageCopy copy={0,0,0,{VK_IMAGE_ASPECT_COLOR_BIT,0,0,1},{0,0,0},{g_mrt_width,g_mrt_height,1}};
    vkCmdCopyImageToBuffer(cb,im->img,VK_IMAGE_LAYOUT_GENERAL,d.b,1,&copy);
    VkBufferMemoryBarrier host={VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,NULL,VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_HOST_READ_BIT,
        VK_QUEUE_FAMILY_IGNORED,VK_QUEUE_FAMILY_IGNORED,d.b,0,d.raw_bytes};
    vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,0,NULL,1,&host,0,NULL);
    vk_img_barrier_all(cb);g_mrt_dumps[g_mrt_ndump]=d;
    VKLOG("MRT copy: index=%u mode=%u slot=%u after=%d present=%llu frame=%llu draw=%d pass=%d image=%p bytes=%llu fence=%llu",
        g_mrt_ndump,g_mrt_mode,slot,after,(unsigned long long)d.present,(unsigned long long)d.frame,g_draw_i,
        d.pass,(void*)im->img,(unsigned long long)d.raw_bytes,(unsigned long long)d.fence);
    g_mrt_ndump++; return 1;
fail:
    if(d.b)vkDestroyBuffer(V.dev,d.b,NULL);
    if(d.m)vkFreeMemory(V.dev,d.m,NULL);
    VKLOG("MRT diagnostic: readback allocation refused; capture stopped");g_mrt_failed=1;return 0;
}
static void mrt_attach(void) {
    P_att[1].im=&g_mrt_image;P_att[1].fmt=g_mrt_format;
    P_att[1].layers=1;P_att[1].w=g_mrt_width;P_att[1].h=g_mrt_height;
    P_ca[1]=(VkRenderingAttachmentInfo){VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,NULL,g_mrt_view,
        VK_IMAGE_LAYOUT_GENERAL,0,VK_NULL_HANDLE,VK_IMAGE_LAYOUT_UNDEFINED,
        g_mrt_clear?VK_ATTACHMENT_LOAD_OP_CLEAR:VK_ATTACHMENT_LOAD_OP_LOAD,VK_ATTACHMENT_STORE_OP_STORE};
    for(unsigned i=0;i<4;i++)P_ca[1].clearValue.color.uint32[i]=g_mrt_observer?0u:0x7fc00000u;
    g_mrt_clear=0;P_ri.colorAttachmentCount=2;S.ncol=2;S.cfmt[1]=g_mrt_format;
}
static void mrt_detach(void) {
    g_mrt_active=0;S.ncol=1;S.cfmt[1]=VK_FORMAT_UNDEFINED;P_att[1].im=NULL;
    memset(&P_ca[1],0,sizeof P_ca[1]);P_ri.colorAttachmentCount=1;
}
static void mrt_abort(void) {
    if(!g_mrt_active)return;
    vk_end_pass();mrt_detach();g_mrt_failed=1;
    VKLOG("MRT diagnostic: selected draw did not issue; mode %u has no after image",g_mrt_mode);
}
static int mrt_observer_match(uint64_t vs,uint64_t fs,uint64_t mesh,int is_mesh,int prim,int indexed,
        uint32_t ncol,uint32_t w,uint32_t h,uint32_t fmt,uint32_t samples,uint32_t layers,uint32_t level,uint32_t layer) {
    return vs==0xc8ab0e758c17df4aull && fs==0x96dbc0392691b437ull && mesh==0xedeefae4c37b0257ull &&
        is_mesh && prim==4 && indexed && ncol==1 && w==1440 && h==810 &&
        fmt==VK_FORMAT_B10G11R11_UFLOAT_PACK32 && samples==1 && layers==1 && !level && !layer;
}
static int mrt_prepare(uint32_t count,uint32_t instances,int prim,int indirect,int indexed) {
    if(g_mrt_config<0){g_mrt_config=0;uint64_t k=0;
        const char *e=getenv("DM_VK_MRT_FS");
        if(e&&pass_dump_fs_parse(e,&k)==1&&k==0xcca3264814bd7187ull){g_mrt_key=k;g_mrt_config=1;}
        const char *mode=getenv("DM_VK_MRT_MODE");uint64_t m=0;
        if(mode&&*mode){if(!fs_buffer_number(mode,10,&m)||m<1||m>MRT_MODES){g_mrt_config=0;g_mrt_key=0;}else g_mrt_fixed_mode=(unsigned)m;}
        if(e&&*e)VKLOG("MRT diagnostic: %s; selected CCA396, cube face0, skip first update; fixed mode %u (0 cycles12)",g_mrt_config?"armed":"invalid key/off",g_mrt_fixed_mode);
        const char *observer=getenv("DM_VK_FLAT_OBSERVER");
        if(observer&&*observer){
            // Mutually exclusive with generic ALT/CCA diagnostics: pair activation is all-or-none.
            uint64_t skip=0;const char *se=getenv("DM_VK_FLAT_OBSERVER_SKIP");
            int valid=!strcmp(observer,"1")&&(!e||!*e)&&!g_spv_alt&&(!se||!*se||fs_buffer_number(se,10,&skip))&&skip<=32;
            g_mrt_config=valid;g_mrt_key=valid?0x96dbc0392691b437ull:0;
            if(valid){g_mrt_observer=1;g_mrt_skip=(unsigned)skip;g_mrt_fixed_mode=1;
                g_mrt_width=1440;g_mrt_height=810;g_mrt_format=VK_FORMAT_R32G32B32A32_UINT;}
            VKLOG("Flat observer: %s; exact mesh/VS/FS, one 1440x810 draw after %llu qualifying draws",valid?"armed":"invalid/off",(unsigned long long)skip);
        }
    }
    if(!g_mrt_config)return 1;
    // set_rt retains unused array elements; only slots below rt_n are currently bound.
    // A failed attachment inside that active range is still not a free probe slot.
    uint32_t active_slots=mrt_active_slots(S.rt_n,S.rt_has_col);
    const view_t *v=S.rt_has_cview[0]?&S.rt_cview[0]:NULL;
    vkimg_t *im=P_att[0].im;
    uint32_t level=v&&v->set_levels?v->base_level:0,layer=v&&v->set_layers?v->min_layer:0;
    int eligible=!(active_slots&~1u)&&im&&S.sh[1]&&!S.rast_discard&&!S.sh[2]&&!g_tf_on&&!g_fs_buffer_mesh&&
       g_spv_alt&&g_spv_key==g_mrt_key&&!g_light_diag_mask&&
       !(S.color.blend_en&1)&&!((S.color.alpha_func>=1)&&(S.color.alpha_func<=7))&&
       mrt_match(S.sh[1]->key,count,instances,prim,indirect,indexed,(uint32_t)S.ncol,
          S.pass_w,S.pass_h,P_att[0].fmt,S.samples,im->layers,level,layer)&&
       P_ri.layerCount==1&&im->fmt==VK_FORMAT_B10G11R11_UFLOAT_PACK32;
    if(g_mrt_observer){
        eligible=!(active_slots&~1u)&&im&&S.sh[0]&&S.sh[1]&&S.sh[4]&&!S.rast_discard&&!S.sh[2]&&!g_tf_on&&
            !g_spv_alt&&!g_light_diag_mask&&!g_mrt_failed&&!g_mrt_done&&
            !(S.color.blend_en&1)&&(S.color.logic_op==0||S.color.logic_op==3)&&!((S.color.alpha_func>=1)&&(S.color.alpha_func<=7))&&
            mrt_observer_match(S.sh[0]->key,S.sh[1]->key,S.sh[4]->key,g_fs_buffer_mesh,prim,indexed,
                S.ncol,S.pass_w,S.pass_h,P_att[0].fmt,S.samples,im->layers,level,layer)&&
            P_ri.layerCount==1&&im->fmt==VK_FORMAT_B10G11R11_UFLOAT_PACK32&&im->samples==1&&
            im->w==1440&&im->h==810&&(!P_att[8].im||P_att[8].im->samples==1);
        if(eligible&&g_mrt_qualifying++<g_mrt_skip)return 1;
        if(eligible&&!vk_shader_observer_pair(S.sh[0],S.sh[1],NULL)){g_mrt_failed=1;return 1;}
    }
    static unsigned candidate_logs;
    if(candidate_logs<3&&S.sh[1]&&S.sh[1]->key==g_mrt_key&&count==396&&S.pass_w==128&&S.pass_h==128){
        candidate_logs++;
        VKLOG("MRT eligibility: eligible=%d present=%llu submission=%llu pass=%d draw=%d key=%016llx count=%u instances=%u prim=%d indirect=%d indexed=%d rt_n=%d active_slots=%#x stored_slots=%#x ncol=%d pass_open=%d extent=%ux%u view_fmt=%u image=%p native_fmt=%u samples=%u native_samples=%u depth_samples=%u image_layers=%u view_layers=%u level=%u layer=%u discard=%d gs=%016llx xfb=%d mesh=%d alt=%d altkey=%016llx light=%u blend=%#x alpha=%u failed=%d done=%u fixed=%u first=%llu last=%llu",
            eligible,(unsigned long long)g_tex_frame,(unsigned long long)g_set_epoch,g_sub_pass-1,g_draw_i,
            (unsigned long long)S.sh[1]->key,count,instances,prim,indirect,indexed,S.rt_n,active_slots,
            mrt_active_slots(8,S.rt_has_col),S.ncol,S.pass_open,S.pass_w,S.pass_h,P_att[0].fmt,
            im?(void*)im->img:NULL,im?(unsigned)im->fmt:0,S.samples,im?im->samples:0,
            P_att[8].im?P_att[8].im->samples:0,im?im->layers:0,P_ri.layerCount,level,layer,
            S.rast_discard,S.sh[2]?(unsigned long long)S.sh[2]->key:0ull,g_tf_on,g_fs_buffer_mesh,g_spv_alt,
            (unsigned long long)g_spv_key,g_light_diag_mask,S.color.blend_en,S.color.alpha_func,
            g_mrt_failed,g_mrt_done,g_mrt_fixed_mode,(unsigned long long)g_mrt_first,(unsigned long long)g_mrt_last);
    }
    if(!eligible||(!g_mrt_observer&&!mrt_choose(g_tex_frame)))return 1;
    if(g_mrt_observer)g_mrt_mode=1;
    // Finish an earlier pending clear normally, then measure the original attachment.
    vk_end_pass();g_mrt_color=im;
    if(!mrt_image_create()||!mrt_copy(im,0,0)){g_mrt_failed=1;return begin_pass();}
    g_mrt_active=1;g_mrt_clear=1;
    if(!begin_pass()){mrt_detach();g_mrt_failed=1;return 0;}
    VKLOG("MRT selected: mode=%u present=%llu key=%016llx count=%u original=%p serial=%llu diagnostic=%p depth=%p",
        g_mrt_mode,(unsigned long long)g_tex_frame,(unsigned long long)g_mrt_key,count,(void*)im->img,
        (unsigned long long)S.rt_col[0].serial,(void*)g_mrt_image.img,P_att[8].im?(void*)P_att[8].im->img:NULL);
    return 1;
}
static void mrt_after_draw(int64_t base_vertex,uint32_t base_instance,uint64_t ibuf) {
    if(!g_mrt_active)return;
    VKLOG("MRT issued: mode=%u present=%llu frame=%llu submission=%llu pass=%d draw=%d mesh-observer=%d basevertex=%lld baseinstance=%u ibuf=%#llx",
        g_mrt_mode,(unsigned long long)g_tex_frame,(unsigned long long)vk_frame_current(),
        (unsigned long long)g_set_epoch,g_sub_pass-1,g_draw_i-1,g_mrt_observer,(long long)base_vertex,base_instance,(unsigned long long)ibuf);
    vk_end_pass();mrt_copy(g_mrt_color,0,1);mrt_copy(&g_mrt_image,1,1);
    g_mrt_done++;mrt_detach();
}
// Flat observer: an observed draw whose debug output holds no covered fragment (Ocarina of Time: most of the pair's mesh draws are culled to nothing on the GPU,
// the first ones of a frame among them) is dropped unwritten and the observer re-arms for a later present, up to 240 attempts
static unsigned g_mrt_attempts;
static void mrt_poll(uint64_t done_fence) {
    if(!g_mrt_ndump)return;
    unsigned pending=0;
    for(unsigned i=0;i<g_mrt_ndump;i++){pdump_t *d=&g_mrt_dumps[i];if(d->b&&d->fence>done_fence)pending++;}
    if(pending)return;
    int hit=!g_mrt_observer;
    for(unsigned i=0;i<g_mrt_ndump;i++){pdump_t *d=&g_mrt_dumps[i];if(!d->b)continue;
        VkMappedMemoryRange r={VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,NULL,d->m,0,VK_WHOLE_SIZE};vkInvalidateMappedMemoryRanges(V.dev,1,&r);
        if(g_mrt_observer&&d->binding==1){const uint32_t *w=d->p;for(uint64_t k=3;k<d->raw_bytes/4;k+=4)if(w[k]==0x43415252u){hit=1;break;}}}
    int retry=g_mrt_observer&&!hit&&g_mrt_done&&!g_mrt_failed&&g_mrt_attempts<240;
    if(g_mrt_observer)VKLOG("Flat observer: attempt %u at present %llu %s",g_mrt_attempts+1,(unsigned long long)g_mrt_dumps[0].present,hit?"covered fragments: written":retry?"covered nothing: re-armed":"covered nothing: giving up");
    for(unsigned i=0;i<g_mrt_ndump;i++){pdump_t *d=&g_mrt_dumps[i];if(!d->b)continue;
        if(!retry)pass_dump_raw_native_named(d,(int)i,getenv("DM_ROOT"),g_mrt_observer?"flat-observer":"mrt");
        vkDestroyBuffer(V.dev,d->b,NULL);vkFreeMemory(V.dev,d->m,NULL);d->b=VK_NULL_HANDLE;
    }
    if(retry){g_mrt_attempts++;g_mrt_ndump=0;g_mrt_done=0;g_mrt_qualifying=0;g_mrt_skip=0;return;}
    if(!g_mrt_active&&(g_mrt_done==(g_mrt_fixed_mode?1u:MRT_MODES)||g_mrt_failed)&&g_mrt_image.img){
        vkDestroyImageView(V.dev,g_mrt_view,NULL);vkDestroyImage(V.dev,g_mrt_image.img,NULL);vkFreeMemory(V.dev,g_mrt_image.mem,NULL);
        memset(&g_mrt_image,0,sizeof g_mrt_image);g_mrt_view=VK_NULL_HANDLE;
    }
}
static VkRect2D scissor_rect(void) {
    int32_t x = 0, y = 0; int64_t x1 = S.pass_w, y1 = S.pass_h;
    if (S.sc_set) {
        int64_t sx = S.sc.x, sy = S.sc.y, sx1 = (int64_t)S.sc.x + S.sc.w, sy1 = (int64_t)S.sc.y + S.sc.h;
        if (g_lower_left && !g_flipy) { int64_t t = (int64_t)S.pass_h - sy1; sy1 = (int64_t)S.pass_h - sy; sy = t; }
        if (sx > x) x = (int32_t)sx; if (sy > y) y = (int32_t)sy; if (sx1 < x1) x1 = sx1; if (sy1 < y1) y1 = sy1;
    }
    if (x1 < x) x1 = x; if (y1 < y) y1 = y;
    return (VkRect2D){{x, y}, {(uint32_t)(x1 - x), (uint32_t)(y1 - y)}};
}
// A clear of some channels only (NVN's ClearColor mask): vkCmdClearAttachments writes every channel, so it is a draw of dm/android/shaders/maskclear.* with the mask as
// the colour write mask, cut to the clear's rectangle by the scissor. Paper Mario: The Thousand-Year Door clears alpha alone (mask 0x8) over a rectangle of its scene
// target when Mario comes out of the water: cleared in full, the floor and water there went black for a frame. One pipeline per pass layout and mask, for attachment 0
#include "maskclear_vert.spv.h"
#include "maskclear_frag.spv.h"
#include "flatdbg_frag.spv.h"
typedef struct { uint32_t ncol, cfmt[8], dfmt, samples, mask; } mckey;
static struct { VkPipelineLayout pl; VkShaderModule vs, fs; int bad; mckey k[32]; VkPipeline p[32]; int n; } g_mc;
static VkPipeline mc_pipeline(uint32_t mask) {
    mckey k; memset(&k, 0, sizeof k); k.ncol = (uint32_t)S.ncol; for (int i = 0; i < S.ncol && i < 8; i++) k.cfmt[i] = (uint32_t)S.cfmt[i];
    k.dfmt = (uint32_t)S.dfmt; k.samples = S.samples ? S.samples : 1; k.mask = mask;
    for (int i = 0; i < g_mc.n; i++) if (!memcmp(&g_mc.k[i], &k, sizeof k)) return g_mc.p[i];
    if (g_mc.bad || g_mc.n == 32) return VK_NULL_HANDLE;
    if (!g_mc.pl) {
        VkPushConstantRange pr = {VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16};
        VkPipelineLayoutCreateInfo li = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 0, NULL, 1, &pr};
        VkShaderModuleCreateInfo vi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof maskclear_vert_spv, maskclear_vert_spv}, fi = vi;
        fi.codeSize = sizeof maskclear_frag_spv; fi.pCode = maskclear_frag_spv;
        if (vkCreatePipelineLayout(V.dev, &li, NULL, &g_mc.pl) || vkCreateShaderModule(V.dev, &vi, NULL, &g_mc.vs) || vkCreateShaderModule(V.dev, &fi, NULL, &g_mc.fs)) { g_mc.bad = 1; return VK_NULL_HANDLE; }
    }
    VkPipelineShaderStageCreateInfo ss[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_VERTEX_BIT, g_mc.vs, "main", NULL},
                                             {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_FRAGMENT_BIT, g_mc.fs, "main", NULL}};
    VkPipelineVertexInputStateCreateInfo vin = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, NULL, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, 0};
    VkPipelineViewportStateCreateInfo vs = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, NULL, 0, 1, NULL, 1, NULL};
    VkPipelineRasterizationStateCreateInfo rs = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, NULL, 0, 0, 0, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, 0, 0, 0, 0, 1.0f};
    VkPipelineMultisampleStateCreateInfo ms = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, NULL, 0, (VkSampleCountFlagBits)k.samples, 0, 0, NULL, 0, 0};
    VkPipelineDepthStencilStateCreateInfo ds = {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkPipelineColorBlendAttachmentState cba[8]; memset(cba, 0, sizeof cba);
    cba[0].colorWriteMask = mask & 0xf;   // NVN's mask bits R G B A are Vulkan's
    VkPipelineColorBlendStateCreateInfo cb = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, NULL, 0, 0, 0, k.ncol, cba, {0, 0, 0, 0}};
    VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dy = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, NULL, 0, 2, dyn};
    VkFormat cf[8]; for (uint32_t i = 0; i < k.ncol; i++) cf[i] = (VkFormat)k.cfmt[i];
    VkFormat df = (VkFormat)k.dfmt; int has_stencil = df == VK_FORMAT_D24_UNORM_S8_UINT || df == VK_FORMAT_D32_SFLOAT_S8_UINT || df == VK_FORMAT_S8_UINT;
    VkPipelineRenderingCreateInfo rci = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, NULL, 0, k.ncol, cf, df == VK_FORMAT_S8_UINT ? VK_FORMAT_UNDEFINED : df, has_stencil ? df : VK_FORMAT_UNDEFINED};
    VkRenderPass prp = rp_on() ? rp_compat(k.ncol, k.cfmt, k.dfmt, k.samples) : VK_NULL_HANDLE;
    VkGraphicsPipelineCreateInfo ci = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, prp ? NULL : &rci, 0, 2, ss, &vin, &ia, NULL, &vs, &rs, &ms, &ds, &cb, &dy, g_mc.pl, prp, 0, VK_NULL_HANDLE, -1};
    VkPipeline p = VK_NULL_HANDLE;
    if ((!prp && !V.has_dynrender) || vkCreateGraphicsPipelines(V.dev, V.pcache, 1, &ci, NULL, &p)) { VKRED_ONCE(32, "masked clear pipeline failed: cleared in full"); p = VK_NULL_HANDLE; }
    vk_pipeline_cache_changed();
    g_mc.k[g_mc.n] = k; g_mc.p[g_mc.n++] = p; return p;
}
static int g_bc_stale;
static int clear_masked(const p_clear_color *c, VkRect2D r) {   // 1 = done
    const vkfmt_t *f = vk_fmt(S.rt_col[c->index].d.format);
    if (c->index != 0 || (f && f->is_int)) return 0;
    VkPipeline p = mc_pipeline(c->mask); if (!p) return 0;
    if (!pass_commit()) return 1;
    if (P_ri.layerCount > 1) VKRED_ONCE(344, "masked clear in a pass of %u layers: a draw of layer 0, the other layers are not cleared", P_ri.layerCount);   // (droidplay-core eb02ed3d5's red line 171)
    VkCommandBuffer cb = vk_cmd();
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p); S.bound_pipe = VK_NULL_HANDLE;
    VkViewport vp = {0, 0, (float)S.pass_w, (float)S.pass_h, 0, 1}; vkCmdSetViewport(cb, 0, 1, &vp); vkCmdSetScissor(cb, 0, 1, &r);
    vkCmdPushConstants(cb, g_mc.pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16, c->rgba);
    VkClearAttachment ja = {VK_IMAGE_ASPECT_COLOR_BIT, (uint32_t)c->index, {{{c->rgba[0], c->rgba[1], c->rgba[2], c->rgba[3]}}}};
    VkClearRect jr = {r, 0, P_ri.layerCount ? P_ri.layerCount : 1}; pass_journal_clear("masked-draw", &ja, &jr, c->mask);
    vk_occ_end(); vkCmdDraw(cb, 3, 1, 0, 0);
    g_bc_stale = 1;   // the next draw sets its viewport, scissor and bindings again (bc_fresh)
    return 1;
}
static void clear_color(const p_clear_color *c) {
    if (g_pruned_color) vk_end_pass();
    if (!begin_pass()) return;
    if (c->index < 0 || c->index >= S.ncol) return;
    p_clear_color mapped=*c;mapped.index=P_alias[c->index];c=&mapped;
    if (S.cfmt[c->index] == VK_FORMAT_UNDEFINED || !c->mask) return;
    // a target whose view has more layers than the pass (another of its targets has fewer): the clear reaches the pass's layers only (droidplay-core eb02ed3d5's red line 172)
    if (P_att[c->index].im && P_att[c->index].layers > (P_ri.layerCount ? P_ri.layerCount : 1))
        VKRED_ONCE(345, "clear of colour slot %d in a pass of %u layers, its view %u: the layers past the pass are not cleared", c->index, P_ri.layerCount, P_att[c->index].layers);
    if ((c->mask & 0xf) != 0xf) { VkRect2D r = scissor_rect(); if (!r.extent.width || !r.extent.height) return;
        if (clear_masked(c, r)) return;
        VKRED_ONCE(31, "partial channel clear mask %#x cleared in full", c->mask); }
    VkClearAttachment a = {VK_IMAGE_ASPECT_COLOR_BIT, (uint32_t)c->index, {{{c->rgba[0], c->rgba[1], c->rgba[2], c->rgba[3]}}}};
    const vkfmt_t *f = vk_fmt(S.rt_col[c->index].d.format);
    if (f && f->is_int) for (int i = 0; i < 4; i++) { if (f->is_sint) a.clearValue.color.int32[i] = (int32_t)c->rgba[i]; else a.clearValue.color.uint32[i] = c->rgba[i] > 0 ? (uint32_t)c->rgba[i] : 0; }
    // every layer of the pass: NVN clears the whole bound target, and a layered pass (a 3D texture drawn slice by slice, the layer from a geometry shader) cleared
    // only its layer 0 here. FINAL FANTASY RESONANCE adds its lights into 32x32x32 volumes (vertex shader f701ff79cec258e6, 32 instances, additive blend): slices 1-31
    // kept what earlier frames added, and the pass of fog boxes that reads them (vertex shader 1300ca45ddca3566) came out different every frame on its first road
    // (pass dumps over 4 frames, centre of the road: 29.6, 40.7, 31.7, 39.7; with every layer cleared 30.4 in each, the passes before it the same either way)
    VkClearRect r = {scissor_rect(), 0, P_ri.layerCount ? P_ri.layerCount : 1};
    if (g_x_tracepass == -2) VKLOG("--- colour clear: slot %d mask %#x to %g %g %g %g, %ux%u at %d,%d, in pass %d%s", c->index, (unsigned)c->mask, c->rgba[0], c->rgba[1], c->rgba[2], c->rgba[3],
        r.rect.extent.width, r.rect.extent.height, r.rect.offset.x, r.rect.offset.y, g_sub_pass - 1 + (S.pass_open == 2), S.pass_open == 2 ? " (before its first draw)" : "");
    if (S.pass_open == 2 && (c->mask & 0xf) == 0xf && pass_whole(r.rect)) {   // the whole attachment before any draw: its load op
        P_ca[c->index].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; P_ca[c->index].clearValue.color = a.clearValue.color; P_cleared = 1; g_vkst.folded++; return;
    }
    if (!pass_commit()) return;
    if (r.rect.extent.width && r.rect.extent.height) { pass_journal_clear("colour", &a, &r, c->mask); vkCmdClearAttachments(vk_cmd(), 1, &a, 1, &r); }
}
static void clear_ds(const p_clear_ds *c) {
    if (!begin_pass() || !S.daspect) return;
    VkImageAspectFlags as = (c->depth_mask ? VK_IMAGE_ASPECT_DEPTH_BIT : 0) | (c->stencil_mask && (S.daspect & VK_IMAGE_ASPECT_STENCIL_BIT) ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
    as &= S.daspect; if (!as) return;
    VkClearAttachment a = {as, 0, {.depthStencil = {c->depth, (uint32_t)c->stencil}}};
    VkClearRect r = {scissor_rect(), 0, P_ri.layerCount ? P_ri.layerCount : 1};   // every layer (clear_color)
    if (P_att[8].im && P_att[8].layers > r.layerCount) VKRED_ONCE(346, "depth-stencil clear in a pass of %u layers, its view %u: the layers past the pass are not cleared", r.layerCount, P_att[8].layers);
    if (g_x_tracepass == -2) VKLOG("--- depth-stencil clear: depth %g (mask %d), stencil %d (mask %#x), %ux%u at %d,%d, in pass %d%s", c->depth, (int)c->depth_mask, (int)c->stencil, (unsigned)c->stencil_mask,
        r.rect.extent.width, r.rect.extent.height, r.rect.offset.x, r.rect.offset.y, g_sub_pass - 1 + (S.pass_open == 2), S.pass_open == 2 ? " (before its first draw)" : "");
    if (S.pass_open == 2 && pass_whole(r.rect) && (!(as & VK_IMAGE_ASPECT_STENCIL_BIT) || (c->stencil_mask & 0xff) == 0xff)) {   // into the load ops
        if (as & VK_IMAGE_ASPECT_DEPTH_BIT) { P_da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; P_da.clearValue.depthStencil = a.clearValue.depthStencil; }
        if (as & VK_IMAGE_ASPECT_STENCIL_BIT) { P_sa.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; P_sa.clearValue.depthStencil = a.clearValue.depthStencil; }
        P_cleared = 1; g_vkst.folded++; return;
    }
    if (!pass_commit()) return;
    if (r.rect.extent.width && r.rect.extent.height) { pass_journal_clear("depth-stencil", &a, &r, (uint32_t)c->stencil_mask); vkCmdClearAttachments(vk_cmd(), 1, &a, 1, &r); }
}

// ---------------- formats and enums ----------------
static VkFormat vertex_format(int f, int want_int, int want_sint) {
    static const uint16_t rgb[] = {VK_FORMAT_R8G8B8_UNORM, VK_FORMAT_R8G8B8_SNORM, VK_FORMAT_R8G8B8_UINT, VK_FORMAT_R8G8B8_SINT, VK_FORMAT_R16G16B16_SFLOAT, VK_FORMAT_R16G16B16_UNORM,
        VK_FORMAT_R16G16B16_SNORM, VK_FORMAT_R16G16B16_UINT, VK_FORMAT_R16G16B16_SINT, VK_FORMAT_R32G32B32_SFLOAT, VK_FORMAT_R32G32B32_UINT, VK_FORMAT_R32G32B32_SINT};
    static const uint16_t rgb_scaled[] = {VK_FORMAT_R8G8B8_USCALED, VK_FORMAT_R8G8B8_SSCALED, VK_FORMAT_R16G16B16_USCALED, VK_FORMAT_R16G16B16_SSCALED, VK_FORMAT_R32G32B32_UINT, VK_FORMAT_R32G32B32_SINT};
    VkFormat v;
    if (f >= 0x19 && f <= 0x24) v = (VkFormat)rgb[f - 0x19];
    else if (f >= 0x5D && f <= 0x62) v = (VkFormat)rgb_scaled[f - 0x5D];
    else { const vkfmt_t *e = vk_fmt(f); v = e ? e->vk : VK_FORMAT_UNDEFINED; }
    static uint8_t checked[0x100];   // a format the device cannot read as a vertex attribute gives undefined values: named once
    if (v != VK_FORMAT_UNDEFINED && f > 0 && f < 0x100 && !checked[f]) { checked[f] = 1; VkFormatProperties fp; vkGetPhysicalDeviceFormatProperties(V.pd, v, &fp);
        if (!(fp.bufferFeatures & VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT)) VKLOG("[RED] vertex attribute format %#x (vk %d): the device cannot read it as a vertex attribute", f, v); }
    if (want_int) {   // the shader declared an integer input: the attribute must be an integer format of the same layout
        switch (v) {
        case VK_FORMAT_R32_SFLOAT: return want_sint ? VK_FORMAT_R32_SINT : VK_FORMAT_R32_UINT;
        case VK_FORMAT_R32G32_SFLOAT: return want_sint ? VK_FORMAT_R32G32_SINT : VK_FORMAT_R32G32_UINT;
        case VK_FORMAT_R32G32B32_SFLOAT: return want_sint ? VK_FORMAT_R32G32B32_SINT : VK_FORMAT_R32G32B32_UINT;
        case VK_FORMAT_R32G32B32A32_SFLOAT: return want_sint ? VK_FORMAT_R32G32B32A32_SINT : VK_FORMAT_R32G32B32A32_UINT;
        case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_R8G8B8A8_USCALED: return want_sint ? VK_FORMAT_R8G8B8A8_SINT : VK_FORMAT_R8G8B8A8_UINT;
        case VK_FORMAT_R16G16_UNORM: case VK_FORMAT_R16G16_USCALED: return want_sint ? VK_FORMAT_R16G16_SINT : VK_FORMAT_R16G16_UINT;
        case VK_FORMAT_R16G16B16A16_UNORM: case VK_FORMAT_R16G16B16A16_USCALED: return want_sint ? VK_FORMAT_R16G16B16A16_SINT : VK_FORMAT_R16G16B16A16_UINT;
        default: return v;
        }
    }
    return v;
}
static const VkBlendFactor BF[0x65] = {
    [1] = VK_BLEND_FACTOR_ZERO, [2] = VK_BLEND_FACTOR_ONE, [3] = VK_BLEND_FACTOR_SRC_COLOR, [4] = VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR, [5] = VK_BLEND_FACTOR_SRC_ALPHA,
    [6] = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, [7] = VK_BLEND_FACTOR_DST_ALPHA, [8] = VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA, [9] = VK_BLEND_FACTOR_DST_COLOR,
    [10] = VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR, [11] = VK_BLEND_FACTOR_SRC_ALPHA_SATURATE, [0x10] = VK_BLEND_FACTOR_SRC1_COLOR, [0x11] = VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR,
    [0x12] = VK_BLEND_FACTOR_SRC1_ALPHA, [0x13] = VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA, [0x61] = VK_BLEND_FACTOR_CONSTANT_COLOR, [0x62] = VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR,
    [0x63] = VK_BLEND_FACTOR_CONSTANT_ALPHA, [0x64] = VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA};
static VkBlendFactor bfac(unsigned f) { return f < 0x65 && (f == 1 || BF[f]) ? BF[f] : VK_BLEND_FACTOR_ONE; }
static VkBlendOp bop(unsigned e) { return e >= 1 && e <= 5 ? (VkBlendOp)(e - 1) : VK_BLEND_OP_ADD; }
static VkCompareOp cmpop(unsigned f) { return f >= 1 && f <= 8 ? (VkCompareOp)(f - 1) : VK_COMPARE_OP_ALWAYS; }
static VkStencilOp sop(unsigned o) { return o >= 1 && o <= 8 ? (VkStencilOp)(o - 1) : VK_STENCIL_OP_KEEP; }
static VkPrimitiveTopology topo(int p) {
    switch (p) { case 0: return VK_PRIMITIVE_TOPOLOGY_POINT_LIST; case 1: return VK_PRIMITIVE_TOPOLOGY_LINE_LIST; case 2: case 3: return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
                 case 5: case 8: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP; case 6: case 9: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
                 case 0xA: return VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY; case 0xB: return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY;
                 case 0xC: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY; case 0xD: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY; case 0xE: return VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
                 default: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST; }
}

// ---------------- programs and pipelines ----------------
static uint64_t key64(const uint8_t k[8]) { uint64_t v = 0; for (int i = 0; i < 8; i++) v = v << 8 | k[i]; return v; }
// DM_NVN_SHDUMP (debugging; hle_nvn.c then keeps each program's control sections): a shader missing from the bundle is written to <files>/shader_<key>.bin as its 0x880-byte
// control section followed by its code area (control +0x704 bytes), so it can be looked for in the game files (Xenoblade Chronicles 3's title had one such program)
static void shader_dump(const prog_t *p, unsigned i, uint64_t kk) {
    static int on = -1; if (on < 0) on = getenv("DM_NVN_SHDUMP") != NULL;
    if (!on || i >= p->nstage || !p->sd[i].control || !p->sd[i].data) return;
    uint32_t ncode; memcpy(&ncode, (const uint8_t *)p->sd[i].control + 0x704, 4);
    const char *dir = getenv("DM_ROOT"); char path[1024]; snprintf(path, sizeof path, "%s/shader_%016llx.bin", dir ? dir : ".", (unsigned long long)kk);
    FILE *f = fopen(path, "wb"); if (!f) return;
    fwrite(p->sd[i].control, 1, 0x880, f); if (ncode < (1u << 24)) fwrite((const void *)(uintptr_t)p->sd[i].data, 1, ncode, f); fclose(f);
    VKLOG("shader %016llx written to %s", (unsigned long long)kk, path);
}
static void bind_program(const p_bind_program *bp) {
    // NVN binds by stage mask (vertex 1, fragment 2, geometry 4, tessellation 8 / 0x10, compute 0x20): only the masked stages change, so a game that keeps
    // its vertex and fragment shaders in programs of their own (NEO, AI: THE SOMNIUM FILES) binds them one after the other and draws with both.
    // prog_key's index is the position in the program's shader array (as the game passed them to SetShaders), not the stage: the stage is the bundle's.
    int vk_shader_stage(uint64_t key);
    // NVN2's task (0x40) and mesh (0x80) stages: the bundle has their kernels under stages 6 / 7, and the replay keeps them at 3 / 4 as the host keeps their bindings (hle_nvn.c st_host; mesh_draw)
    uint32_t mask = bp->stages ? (uint32_t)bp->stages & 0xff : 0xff;
    for (int st = 0; st < 6; st++) if (mask >> st & 1) S.sh[st] = NULL;
    if (mask & 0x40) S.sh[3] = NULL; if (mask & 0x80) S.sh[4] = NULL;
    S.prog = bp->prog;
    if (S.prog) for (unsigned i = 0; i < 6; i++) {
        uint8_t k[8]; if (!prog_key(S.prog, i, k)) break;
        uint64_t kk = key64(k); int st = kk ? vk_shader_stage(kk) : -1;
        if (kk && st < 0) {   // the draw or dispatch is skipped. Logged once per shader (the first 16 binds were 4 shaders of Xenoblade Chronicles 3 over and over, which hid others)
            static uint64_t seen[256]; static int nseen; int known = 0; for (int j = 0; j < nseen; j++) if (seen[j] == kk) { known = 1; break; }
            if (!known && nseen < 256) { seen[nseen++] = kk; void vk_shader_missing(uint64_t key); vk_shader_missing(kk); shader_dump(S.prog, i, kk); } }
        if (st < 0 || st > 7 || !(mask >> st & 1)) continue;
        S.sh[st >= 6 ? st - 3 : st] = vk_shader(kk, st);
    }
    // a fragment shader whose per-vertex inputs a generated geometry shader feeds (shader_vk.py per_vertex gs, shader_pvgs.py): it takes the geometry stage of a program that has none
    if (S.sh[2] && S.sh[2]->pv_gs && (mask & 2)) S.sh[2] = NULL;   // the fragment stage was rebound: the generated one belonged to the old fragment shader
    if (!S.sh[2] && S.sh[1]) S.sh[2] = vk_shader_pv_gs(S.sh[1]);   // NULL when the bundle has none (no per-vertex reads, or translated for barycentrics)
    else if (S.sh[2] && !S.sh[2]->pv_gs && S.sh[1] && vk_shader_pv_gs(S.sh[1])) VKRED_ONCE(115, "program with a geometry shader of its own and a fragment shader that reads inputs per vertex: those inputs go unwritten");
    S.prog_ok = S.sh[0] || S.sh[5] || S.sh[4];   // a vertex-only program draws depth only (prepare_draw); a mesh program draws through mesh_draw
}
typedef struct {
    uint64_t key[3]; uint32_t topo, restart, raster_discard, cull, front, mode, depth_clamp, bias_en;
    uint32_t dt, dw, df, st, sf[2], sfail[2], szfail[2], szpass[2];
    uint32_t nattr; struct { uint32_t loc, binding, fmt, off; } attr[16];
    uint32_t nbind; struct { uint32_t binding, stride, rate, divisor; } bind[17];
    uint32_t ncol, cfmt[8], dfmt, samples, a2c, blend_en, logic_en, logic_op, wmask[8];
    struct { uint32_t src, dst, srca, dsta, eq, eqa; } bl[8];
    uint32_t clip_neg1, alt, fdz, dual;   // fdz: the fragment shader's variant that writes gl_FragDepth = gl_FragCoord.z (fdz below); dual: its dual-source variant (below)
    uint32_t flat;   // live flat-shader diagnostic mode, captured for asynchronous builds and pipeline lookup
    uint64_t um[3], im[3];   // each stage's sampled bindings given integer views (vk_shader_module)
    uint32_t atest, aref;   // the alpha test: NVN_ALPHA_FUNC_* (0 none) and the reference's bits (the fragment shader's alpha test variant, its specialization constants). Last: older records read with zeros
} pkey;
static nvn_hmap g_pipes = {.klen = sizeof(pkey)}; static pthread_mutex_t g_pipe_mu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t g_pipe_ready = PTHREAD_COND_INITIALIZER;   // the replay thread and the prewarm threads
static VkPipeline build_pipeline_ex(const pkey *k, VkPipelineLayout layout, vkshader_t *const stg[3], int force_mono);
static VkPipeline build_pipeline(const pkey *k, VkPipelineLayout layout, vkshader_t *const stg[3]) { return build_pipeline_ex(k, layout, stg, 0); }
int vk_gpl_on(void);
static int gpl_promote_on(void) { static int on = -1; if (on < 0) { const char *e = getenv("DM_VK_GPL_PROMOTE"); on = !(e && atoi(e) == 0) && vk_gpl_on(); if (on) VKLOG("graphics pipeline library: async monolithic promotion enabled (DM_VK_GPL_PROMOTE=1)"); } return on; }
static void promo_push(const pkey *k);
static uint32_t g_pipe_promo_gen;
static VkPipeline gpl_build(const pkey *k, VkPipelineLayout layout, vkshader_t *const stg[3]);
static void pipe_record(const pkey *k);
// The last key and its pipeline (the replay thread's only; pipelines are never dropped): runs of draws with one pipeline skip the pipeline-key hash and the lock
static pkey g_last_k; static VkPipeline g_last_p;
// Pipelines built in the background. A pipeline met for the first time costs the driver's compile on the replay thread, 20-35 ms each on Adreno 830 (no pipeline
// libraries there): in Super Mario Odyssey the first cap throw at a breakable object, the first swim, made 2-7 new pipelines a frame (175 ms frames, seen as 40, 30
// fps or lower for a moment), then never again in that run; the prewarm (below) covers what an earlier run met. A draw whose pipeline does not exist yet is queued for
// a background thread and left out until it is built, a few frames, when every target of its pass was drawn in each of the two presents before: a target drawn every
// frame shows it a few frames late. Not two presents at any time: an image kept from the title screen and drawn once at a scene's load lost SMO's fog for the run. A target drawn for the first time (an environment map made once) builds at once, as a draw left out there would stay missing, and so
// do draws with rasterizer discard, transform feedback, or shader memory writes (later draws may read them). Age goes by the image: counted by size and format instead, SMO's first scene
// after Resume lost its coin counter and tutorial movie for good and showed the Cap Kingdom fog unparted (targets drawn once, in classes the title screen had aged).
// So a capture's new full-screen targets still build at once (SMO's first frog capture: 33 pipelines, two 300 ms frames, once). So do passes into a linear render target:
// the CPU reads it (lin_back), and SMO's fog wave solver feeds what it reads into the next step, so one step left out lost the Cap Kingdom fog for the run.
// DM_VK_ASYNC_PIPE=0 (live): every pipeline is built at once
#define PIPE_PENDING ((VkPipeline)(uintptr_t)2)
enum { APQ = 256 };
static pkey g_apq[APQ]; static int g_apq_h, g_apq_t, g_apq_on;   // queued keys (a draw left out counts as skipped for no pipeline)
static pthread_mutex_t g_apq_mu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t g_apq_cv = PTHREAD_COND_INITIALIZER;
// Batch prediction (predict_rest): keys queued ahead of their draws. They are recorded for the prewarm only when a draw takes them (graphics_pipeline,
// pred_taken), so a mispredicted key never enters vk_pipelines.bin. Under g_pipe_mu
static nvn_hmap g_pred = {.klen = sizeof(pkey)};
static uint64_t g_pred_hit;
static int pred_pending(const pkey *k) { return g_pred.n && nvn_hm_get(&g_pred, k); }   // under g_pipe_mu
static void pred_taken(const pkey *k, VkPipeline p) {   // under g_pipe_mu: a draw took k
    if (!pred_pending(k)) return;
    nvn_hm_del(&g_pred, k); g_pred_hit++; if (p && p != (void *)1 && p != PIPE_PENDING) pipe_record(k);
}
static void async_pipe_complete(const pkey *k, VkPipeline p) {
    pthread_mutex_lock(&g_pipe_mu);
    VkPipeline had = nvn_hm_get(&g_pipes, k);   // a prewarm thread made it meanwhile (as graphics_pipeline does: the one in the table may be bound already, the new one goes)
    if (had && had != PIPE_PENDING) { if (p != (void *)1) vkDestroyPipeline(V.dev, p, NULL); }
    else { nvn_hm_put(&g_pipes, k, p); if (p != (void *)1 && !pred_pending(k)) pipe_record(k); }
    pthread_cond_broadcast(&g_pipe_ready); pthread_mutex_unlock(&g_pipe_mu);   // wake counted draws waiting on either success or failure
}
static __thread unsigned t_gpl_new;
static void graphics_miss_save(VkPipeline p, unsigned before, uint64_t ns);
static void apq_build(const pkey *kp);
static void *async_pipe_thread(void *arg) {
    (void)arg; pthread_setname_np(pthread_self(), "vk async pipe");
    for (;;) {
        pthread_mutex_lock(&g_apq_mu); while (g_apq_h == g_apq_t) pthread_cond_wait(&g_apq_cv, &g_apq_mu);
        pkey k = g_apq[g_apq_t % APQ]; g_apq_t++; pthread_mutex_unlock(&g_apq_mu);
        apq_build(&k);
    }
    return NULL;
}
// Priority: the prewarm threads take queued keys (pipelines play is waiting for or will draw next) before each recorded entry of their own, so a draw's pipeline
// never waits behind the start-up list. 1: one built
static int apq_help(void) {
    pkey k; pthread_mutex_lock(&g_apq_mu);
    if (g_apq_h == g_apq_t) { pthread_mutex_unlock(&g_apq_mu); return 0; }
    k = g_apq[g_apq_t % APQ]; g_apq_t++; pthread_mutex_unlock(&g_apq_mu);
    apq_build(&k); return 1;
}
static void apq_build(const pkey *kp) {
    {   pkey k = *kp;
        vkshader_t *stg[3] = {0}; VkPipeline p = (VkPipeline)1;
        for (int s = 0; s < 3; s++) if (k.key[s] && !(s == 1 && k.raster_discard)) stg[s] = vk_shader(k.key[s], s);
        if (stg[0]) { VkDescriptorSetLayout dsl[VK_NSETS] = {vk_tbl_dsl()}; int nsets = 1;
            for (int s = 0; s < 3; s++) if (stg[s]) { dsl[stg[s]->set] = stg[s]->dsl; if (stg[s]->set + 1 > nsets) nsets = stg[s]->set + 1; }
            unsigned before = t_gpl_new;
            uint64_t t0 = tick(); p = build_pipeline(&k, vk_pipeline_layout(dsl, nsets), stg);
            graphics_miss_save(p, before, tick() - t0);
            { static int n; if (n++ < 6) VKLOG("pipeline built in the background in %.1f ms (shaders %016llx %016llx)", (tick() - t0) / 1e6, (unsigned long long)k.key[0], (unsigned long long)k.key[1]); } }
        async_pipe_complete(&k, p);
    }
}
static int shader_wmem(vkshader_t *s);
// The packed reflection does not reliably mark every write (images have no rw bit, and Bananza's shipped culling GS has an unmarked storage buffer), and a storage
// binding says nothing either way: Ocarina of Time's large vertex shaders (27d946c5a63213a1, 321663d0cac5fd32) only read their three storage buffers, and counted as
// writers each of their pipelines was compiled on the replay thread (1.1 s a pipeline, 6 s frozen at the first world entry; Odin 3, 2026-11-10). The SPIR-V itself
// says whether a stage stores to memory (spv_wmem; without its SPIR-V a shader is assumed to write).
static int async_shader_writes(vkshader_t *s) { return s && (s->xfb || shader_wmem(s)); }
// Samples-passed counting: a draw left out changes a count only if the count is reported. The ops that follow the draw being replayed (the rest of its command buffer,
// of the buffers that called it, and of the submission's later ones) are read up to the first samples-passed counter op: 1 when that is a reset (the samples of every
// draw before it are discarded unreported), 0 when it is a report, a conditional-render op, or not found. One walk per stretch between counter ops.
static const uint8_t *g_la_at, *g_la_ret[16]; static int g_la_depth, g_la_span; static uint32_t g_la_epoch;   // replay thread: the op after the current one, the callers' next ops
static int occ_reset_next(void) {
    static uint32_t epoch = ~0u; static int ans; extern const uint64_t *vk_rest_h; extern int vk_rest_n;
    if (epoch == g_la_epoch) return ans;
    epoch = g_la_epoch; ans = 0;
    if (!g_la_at || g_la_depth > 16 || g_la_span) return 0;   // (a span replayed in place, mtl_exec_span: its records have no OP_END to stop at)
    const uint8_t *p = g_la_at, *loc[32]; int nl = 0, up = g_la_depth, rest = 0;
    for (int left = 400000; left > 0; left--) {
        op_hdr h; memcpy(&h, p, sizeof h); const uint8_t *a = p + 8;
        switch (h.op) {
        case OP_END: if (nl) { p = loc[--nl]; continue; } if (up) { p = g_la_ret[--up]; continue; }
            if (rest < vk_rest_n && vk_rest_h[rest]) { p = (const uint8_t *)(uintptr_t)vk_rest_h[rest++]; continue; }
            return 0;
        case OP_JUMP: { const uint8_t *t; memcpy(&t, a, 8); p = t; continue; }
        case OP_CALL: { uint64_t t; memcpy(&t, a, 8); if (nl == 32 || !t) return 0; loc[nl++] = p + h.size; p = (const uint8_t *)(uintptr_t)t; continue; }
        case OP_REPORT_COUNTER: { uint64_t t; memcpy(&t, a, 8); if (t == NVN_COUNTER_TYPE_SAMPLES_PASSED) return 0; break; }
        case OP_RESET_COUNTER: { uint64_t t; memcpy(&t, a, 8); if (t == NVN_COUNTER_TYPE_SAMPLES_PASSED) return ans = 1; break; }
        case OP_RENDER_COND: return 0;
        default: break;
        }
        if (h.size < sizeof h) return 0;
        p += h.size;
    }
    return 0;
}
static int pipe_must_draw(const pkey *k) {   // 1: the draw cannot be left out while its pipeline is built
    if (!g_async_pipe || k->alt == 2 || k->raster_discard) return 1;
    // Samples-passed is an observable draw side effect even without shader writes. Counting remains enabled after its first reset;
    // a pipeline miss must preserve the draw unless its samples are proven to be reset before any report (occ_reset_next).
    if (vk_occ_counting() && !occ_reset_next()) return 1;
    // A regular rasterizing draw can still produce another draw's inputs (Bananza's culling GS writes indirect triangle counts).
    // Attachment age says nothing about these side effects: compile at once for writes in any graphics stage, as for XFB.
    for (int st = 0; st < 5; st++) if (async_shader_writes(S.sh[st])) return 1;
    for (int i = 0; i < S.ncol && i < 8; i++) if (S.rt_has_col[i] && (S.rt_col[i].d.flags & NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET)) return 1;   // (the CPU reads it: lin_back)
    int natt = 0; for (int i = 0; i < 9; i++) { const vkimg_t *a = P_att[i].im; if (!a) continue; natt++; if (a->rt_frames < 3) {
            if (g_prof_on) { static int n; if (n++ < 300) VKLOG("pipeline built here: attachment %d %ux%u nvn format %#x drawn in %llu presents in a row (shaders %016llx %016llx)", i, a->w, a->h, a->nvn_format, (unsigned long long)a->rt_frames, (unsigned long long)k->key[0], (unsigned long long)k->key[1]); }
            return 1; } }   // (counted in this present too)
    if (!natt) return 1;
    return 0;
}
// The background threads: 2 at the first queued key; while the queue is deeper than the threads running (a batch, predict_rest: an area load queues dozens),
// more up to DM_VK_ASYNC_THREADS (default 4 with 8 cores or more, else 2). The extra ones stay, waiting on the queue, once made
static int apq_threads_max(void) {
    static int mx; if (!mx) { const char *e = getenv("DM_VK_ASYNC_THREADS"); long nc = sysconf(_SC_NPROCESSORS_ONLN); mx = e && atoi(e) > 0 ? atoi(e) : nc >= 8 ? 4 : 2; if (mx > 8) mx = 8; }
    return mx;
}
static void apq_spawn(int want) {   // under g_apq_mu
    static int failed; if (failed) return;
    for (int tries = want - g_apq_on; tries > 0 && g_apq_on < want; tries--) { pthread_t t; pthread_attr_t a; pthread_attr_init(&a); pthread_attr_setdetachstate(&a, PTHREAD_CREATE_DETACHED);
        int r = pthread_create(&t, &a, async_pipe_thread, NULL); pthread_attr_destroy(&a);
        if (r) { if (g_apq_on >= 2) failed = 1; continue; }   // (none at all: tried again at the next key, and a queued key without a worker is built synchronously)
        g_apq_on++; }
}
static int apq_push(const pkey *k) {   // 1: queued for the background threads, pending in the table; under nothing (takes g_pipe_mu)
    pthread_mutex_lock(&g_apq_mu);
    if (!g_apq_on) apq_spawn(2 < apq_threads_max() ? 2 : apq_threads_max());
    else if (g_apq_on >= 2 && g_apq_on < apq_threads_max() && (int)(g_apq_h - g_apq_t) >= g_apq_on) apq_spawn(g_apq_on + 1);   // deep: one more (after the first two)
    int ok = g_apq_on && g_apq_h - g_apq_t < APQ;   // no worker: build synchronously, never leave an unfulfillable pending entry
    if (ok) { g_apq[g_apq_h % APQ] = *k; g_apq_h++; pthread_cond_signal(&g_apq_cv); }
    pthread_mutex_unlock(&g_apq_mu);
    if (ok) { pthread_mutex_lock(&g_pipe_mu); if (!nvn_hm_get(&g_pipes, k)) nvn_hm_put(&g_pipes, k, PIPE_PENDING); pthread_mutex_unlock(&g_pipe_mu); }
    return ok;
}
static int async_pipe(const pkey *k) { return !pipe_must_draw(k) && apq_push(k); }   // 1: queued (the draw is left out)
// A pipeline built here has a sibling that differs only in the fragment shader's depth-write variant (fdz, prepare_draw): which of the two a draw takes changes with
// its depth buffer's last writers, and the other is asked for within the same present or soon after (Ocarina of Time: 20 of 31 shader sets met in two sessions were
// built in both, one after the other, 0.6 s each for the large vertex shaders). The sibling is built on a background thread at the same time; a draw that needs it
// and cannot be left out waits for that build (graphics_pipeline) instead of starting it.
static void pipe_sibling(const pkey *k) {
    const vkshader_t *fs = S.sh[1];
    if (!g_async_pipe || !g_fdz || k->alt == 2 || k->raster_discard || !fs || fs->depth_repl || !k->dt || k->bias_en || !k->dfmt) return;
    pkey sib = *k; sib.fdz = !k->fdz;
    pthread_mutex_lock(&g_pipe_mu); int have = nvn_hm_get(&g_pipes, &sib) != NULL; pthread_mutex_unlock(&g_pipe_mu);
    if (!have) apq_push(&sib);
}
// The long-frame line's "new pipelines" (hle_nvn.c): the graphics pipelines built on the replay thread and the time they took. It read 0 through frames frozen for seconds
static uint64_t g_sync_pipes, g_sync_pipe_ns;
void mtl_create_stats(uint64_t *lib, uint64_t *pso) { *lib = 0; *pso = __atomic_load_n(&g_sync_pipes, __ATOMIC_RELAXED); }
void mtl_create_ns(uint64_t *lib, uint64_t *pso) { *lib = 0; *pso = __atomic_load_n(&g_sync_pipe_ns, __ATOMIC_RELAXED); }
static int g_replay_waits;   // the replay thread is building a pipeline or waiting for one (priority: prewarm_thread yields)
static void predict_rest(const pkey *cur);
void vk_pipeline_cache_save_after_miss(void);
// A cold graphics library part can block replay for hundreds of milliseconds.
// Save it on the same coalesced worker as a compute miss. A slow link or a
// wait on another thread's cached part alone must not trigger serialization.
static void graphics_miss_save(VkPipeline p, unsigned before, uint64_t ns) {
    if (!p || p == (VkPipeline)1 || before == t_gpl_new || ns < 50000000ull) return;
    const char *e = getenv("DM_VK_PCACHE_GFX_MISS_SAVE");
    if (e && atoi(e)) {
        VKLOG("graphics cache miss: %u new library parts in %.1f ms", t_gpl_new - before, ns / 1e6);
        vk_pipeline_cache_save_after_miss();
    }
}
static VkPipeline graphics_pipeline(const pkey *k, VkPipelineLayout layout) {
    static struct { pkey k; VkPipeline p; } *fc; if (!fc) fc = calloc(2048, sizeof *fc);   // (2,048: Breath of the Wild alternates more materials than 256 slots kept)
    static uint32_t fc_pgen;
    uint32_t pgen = __atomic_load_n(&g_pipe_promo_gen, __ATOMIC_ACQUIRE);
    if (pgen != fc_pgen) { g_last_p = VK_NULL_HANDLE; if (fc) memset(fc, 0, 2048 * sizeof *fc); fc_pgen = pgen; }
    if (g_last_p && !memcmp(k, &g_last_k, sizeof *k)) return g_last_p == (void *)1 ? VK_NULL_HANDLE : g_last_p;
    const uint64_t *kw = (const uint64_t *)(const void *)k; size_t nkw = sizeof *k / 8;
    uint64_t fh = (k->key[0] ^ k->key[1] * 3 ^ k->key[2] * 5 ^ kw[3] * 7 ^ kw[nkw / 4] * 11 ^ kw[nkw / 2] * 13 ^ kw[nkw - 1] * 17) * 0x9E3779B97F4A7C15ull; unsigned fi = (unsigned)(fh >> 53);
    if (fc && fc[fi].p && !memcmp(k, &fc[fi].k, sizeof *k)) return fc[fi].p == (void *)1 ? VK_NULL_HANDLE : fc[fi].p;
    pthread_mutex_lock(&g_pipe_mu); VkPipeline p = nvn_hm_get(&g_pipes, k);
    // This key may have been queued by a draw that could be left out, or as a sibling (pipe_sibling). Wait for that build rather than dropping a draw that cannot be.
    if (p == PIPE_PENDING && pipe_must_draw(k)) {
        __atomic_add_fetch(&g_replay_waits, 1, __ATOMIC_RELAXED);
        uint64_t wait0 = g_prof_on ? tick() : 0;
        while (p == PIPE_PENDING && pipe_must_draw(k)) { pthread_cond_wait(&g_pipe_ready, &g_pipe_mu); p = nvn_hm_get(&g_pipes, k); }
        if (g_prof_on) g_prof3_ns[1] += tick() - wait0;
        __atomic_sub_fetch(&g_replay_waits, 1, __ATOMIC_RELAXED); }
    if (p && p != PIPE_PENDING) pred_taken(k, p);
    pthread_mutex_unlock(&g_pipe_mu);
    if (!p) predict_rest(k);   // the first miss of this submission: the rest of its draws' missing pipelines go to the background threads (batch)
    if (p == PIPE_PENDING) return VK_NULL_HANDLE;
    if (p) { g_last_k = *k; g_last_p = p; if (fc) { fc[fi].k = *k; fc[fi].p = p; } return p == (void *)1 ? VK_NULL_HANDLE : p; }
    if (async_pipe(k)) return VK_NULL_HANDLE;
    vkshader_t *stg[3] = {S.sh[0], S.sh[1], S.sh[2]};
    pipe_sibling(k);
    __atomic_add_fetch(&g_replay_waits, 1, __ATOMIC_RELAXED);   // (priority: the prewarm threads start no entry of their own meanwhile)
    unsigned before = t_gpl_new;
    uint64_t tb = tick(); p = build_pipeline(k, layout, stg); tb = tick() - tb; if (g_prof_on) g_prof_ns[0] += tb; g_vkst.pipes_built++;
    __atomic_sub_fetch(&g_replay_waits, 1, __ATOMIC_RELAXED);
    __atomic_add_fetch(&g_sync_pipes, 1, __ATOMIC_RELAXED); __atomic_add_fetch(&g_sync_pipe_ns, tb, __ATOMIC_RELAXED);
    graphics_miss_save(p, before, tb);
    if (tb > 50000000ull) VKLOG("pipeline built on the replay thread in %.0f ms (shaders %016llx %016llx %016llx; present %llu)", tb / 1e6, (unsigned long long)k->key[0], (unsigned long long)k->key[1], (unsigned long long)k->key[2], (unsigned long long)g_tex_frame);
    pthread_mutex_lock(&g_pipe_mu);
    VkPipeline had = nvn_hm_get(&g_pipes, k);
    if (had) { if (p != (void *)1) vkDestroyPipeline(V.dev, p, NULL); p = had; pred_taken(k, p); }   // a prewarm thread made it meanwhile
    else { nvn_hm_put(&g_pipes, k, p); if (p != (void *)1) pipe_record(k); }
    pthread_mutex_unlock(&g_pipe_mu);
    return p == (void *)1 ? VK_NULL_HANDLE : p;
}
// ---- pipeline prewarm: every pipeline the game needed is recorded (DM_ROOT/vk_pipelines.bin) and made again at the next boot on background
// threads, before the game reaches it, so a scene seen once never stalls a frame on a pipeline compile again (the driver's compile, not the
// pipeline cache's lookup, is the cost: tens of milliseconds per pipeline on Adreno). DM_VK_NOPREWARM=1 turns it off.
#define PIPE_MAGIC 0x31455050u   // "PPE1"; the header also holds sizeof(pkey), so a changed key layout starts a new file
static FILE *g_prec;
static nvn_hmap g_pw_skip = {.klen = sizeof(pkey)};   // the prewarm's skip list (pwm_take): read at the start; after that only pipe_record takes entries out (under g_pipe_mu)
// The keys vk_pipelines.bin holds at the start (prewarm_start; read-only after). Before 2026-11-27 a pipeline the prewarm did not make (past DM_VK_PREWARM_MAX) was built
// in play and appended again at every start: Ocarina of Time's list held 16,943 records of 3,323 pipelines, the first 3,000 records only 1,970 of them, so 1,353 were never
// prewarmed (the Deku Tree's, met every session at first sight, 50-1,000 ms each on the replay thread). DM_VK_PREWARM_DEDUP=0 (start-up): as before
static nvn_hmap g_pw_have = {.klen = sizeof(pkey)}; static int g_pw_dedup = 1, g_pw_skip_dirty;
// The records are written by a thread of their own: a flush to the app's files folder (FUSE) took tens of milliseconds, and made under g_pipe_mu it held up the replay's
// pipeline lookups (a 66 ms frame with no pipeline built in it)
enum { PREC_Q = 64 };
static pkey g_precq[PREC_Q]; static int g_precq_n, g_precw_on; static pthread_mutex_t g_precq_mu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t g_precq_cv = PTHREAD_COND_INITIALIZER;
static void pwm_skip_write(void);
static void *pipe_record_thread(void *arg) {
    (void)arg; pthread_setname_np(pthread_self(), "vk pipe record"); static pkey b[PREC_Q];
    for (;;) {
        pthread_mutex_lock(&g_precq_mu); while (!g_precq_n) pthread_cond_wait(&g_precq_cv, &g_precq_mu);
        int n = g_precq_n; memcpy(b, g_precq, sizeof *b * (size_t)n); g_precq_n = 0; pthread_mutex_unlock(&g_precq_mu);
        fwrite(b, sizeof *b, (size_t)n, g_prec); fflush(g_prec);
        if (__atomic_exchange_n(&g_pw_skip_dirty, 0, __ATOMIC_RELAXED)) pwm_skip_write();
    }
    return NULL;
}
static void pipe_record(const pkey *k) {   // (under g_pipe_mu: only queued here)
    if (!g_prec || k->alt || k->flat) return;   // alternate-code and flat-shader pipelines are a debugging run's own
    if (g_pw_skip.n && nvn_hm_get(&g_pw_skip, k)) {   // the skip list's (pwm_take): play made it, so its compile ends; it leaves the skip list (DM_VK_PREWARM_DEDUP=0: stays off)
        static int said; if (!said++) VKLOG("prewarm: play made a pipeline the skip list leaves out (shaders %016llx %016llx)%s (said once)", (unsigned long long)k->key[0], (unsigned long long)k->key[1],
                                            g_pw_dedup ? ": its compile ends, so it leaves the skip list and is prewarmed again" : "; it stays off the list");
        if (!g_pw_dedup) return;
        nvn_hm_del(&g_pw_skip, k); __atomic_store_n(&g_pw_skip_dirty, 1, __ATOMIC_RELAXED); }   // (recorded below: the start left it out of the rewritten file)
    else if (g_pw_dedup && g_pw_have.n && nvn_hm_get(&g_pw_have, k)) return;   // listed already (made in play because it was past DM_VK_PREWARM_MAX or not yet reached)
    pthread_mutex_lock(&g_precq_mu);
    if (!g_precw_on) { g_precw_on = 1; pthread_t t; pthread_attr_t a; pthread_attr_init(&a); pthread_attr_setdetachstate(&a, PTHREAD_CREATE_DETACHED); pthread_create(&t, &a, pipe_record_thread, NULL); pthread_attr_destroy(&a); }
    if (g_precq_n < PREC_Q) g_precq[g_precq_n++] = *k;   // (a full queue drops the record: that pipeline is only not prewarmed next time)
    pthread_cond_signal(&g_precq_cv); pthread_mutex_unlock(&g_precq_mu);
}
static pkey *g_pw; static size_t g_pw_n, g_pw_lim; static volatile size_t g_pw_next, g_pw_done;   // g_pw_lim: the entries the threads make (DM_VK_PREWARM_MAX)
// A recorded pipeline whose compile never finishes (droidplay-core feca0ebe5): the prewarm makes the list again at every start, so an entry the driver's compiler crashes
// or hangs on would end every start a few seconds in, and vk_pipelines.bin sits where a player does not clear it. Each prewarm thread writes the entry it makes (from its
// shader modules to the end of the driver's compile) into its own slot of a marker file (vk_pipelines.making) and clears the slot when the compile returns; a crash in that
// compile also flags the slot (build_dump, on the crashing thread: one pwrite). At the next start an entry still in a slot goes to the skip list (vk_pipelines.skip), which
// the prewarm and the record leave out from then on. An end for another reason (a kill, a stop) skips the entries in flight too; that costs only their compile ahead of play.
// Both files are in the app's internal storage, beside DM_SAVE (two pwrites a pipeline; a flush to DM_ROOT, FUSE, took tens of milliseconds). DM_VK_PREWARM_SKIP=0 turns it off
#define PWM_MAGIC 0x314d5750u   // "PWM1"; the header also holds sizeof(pkey), so a changed key layout drops both files
enum { PWM_SLOTS = 4, PWM_REC = sizeof(pkey) + 1 };   // a slot per prewarm thread (3 at most): the key, then its state byte (0 idle, 'B' being made, 'C' crashed)
static int g_pwm_fd = -1; static FILE *g_pwm_f; static _Atomic int g_pwm_tid[PWM_SLOTS];
static void pwm_path(char *p, size_t n, const char *ext) {   // <the app's files folder>/vk_pipelines.<ext> (DM_SAVE is <files>/save), else DM_ROOT
    const char *s = getenv("DM_SAVE"), *e = s ? strrchr(s, '/') : NULL;
    if (e && e > s) snprintf(p, n, "%.*s/vk_pipelines.%s", (int)(e - s), s, ext);
    else { const char *r = getenv("DM_ROOT"); snprintf(p, n, "%s/vk_pipelines.%s", r ? r : ".", ext); }
}
static void pwm_mark(int slot, const pkey *k) {   // this thread is about to make k, or (k NULL) its compile returned
    if (g_pwm_fd < 0 || slot < 0 || slot >= PWM_SLOTS) return;
    off_t at = 8 + (off_t)slot * PWM_REC;
    if (k) { uint8_t r[PWM_REC]; memcpy(r, k, sizeof *k); r[sizeof *k] = 'B'; atomic_store(&g_pwm_tid[slot], gettid()); (void)!pwrite(g_pwm_fd, r, sizeof r, at); }
    else { uint8_t z = 0; (void)!pwrite(g_pwm_fd, &z, 1, at + (off_t)sizeof(pkey)); atomic_store(&g_pwm_tid[slot], 0); }
}
// The skip list read, and the entries an earlier start left in the marker added to it (said once each, at the start that adds them); the marker removed
static void pwm_take(void) {
    const char *e = getenv("DM_VK_PREWARM_SKIP"); if (e && !atoi(e)) return;
    char mk[1100], sk[1100]; pwm_path(mk, sizeof mk, "making"); pwm_path(sk, sizeof sk, "skip");
    const uint32_t hdr[2] = {PWM_MAGIC, (uint32_t)sizeof(pkey)}; uint32_t fh[2] = {0}; int added = 0;
    FILE *f = fopen(sk, "rb");
    if (f && fread(fh, sizeof fh, 1, f) == 1 && fh[0] == hdr[0] && fh[1] == hdr[1]) { pkey k; while (fread(&k, sizeof k, 1, f) == 1) nvn_hm_put(&g_pw_skip, &k, (void *)1); }
    if (f) fclose(f);
    // An entry left 'B' (being made) by a start that ended is skipped only when the start before ended in it as well (vk_pipelines.suspect): every test run here
    // ends with a force-stop, often while the prewarm compiles, and Ocarina of Time's skip list had grown to 75 such pipelines that were never prewarmed again, each
    // then a first-sight compile on the replay thread. A crash in the compile ('C', build_dump) still skips it at once. DM_VK_PREWARM_DEDUP=0: one 'B' skips it, as before
    char su[1100]; pwm_path(su, sizeof su, "suspect"); nvn_hmap sus = {.klen = sizeof(pkey)}, now_sus = {.klen = sizeof(pkey)};
    { FILE *g = g_pw_dedup ? fopen(su, "rb") : NULL; uint32_t gh[2] = {0};
      if (g && fread(gh, sizeof gh, 1, g) == 1 && gh[0] == hdr[0] && gh[1] == hdr[1]) { pkey k; while (fread(&k, sizeof k, 1, g) == 1) nvn_hm_put(&sus, &k, (void *)1); }
      if (g) fclose(g); }
    f = fopen(mk, "rb");
    if (f && fread(fh, sizeof fh, 1, f) == 1 && fh[0] == hdr[0] && fh[1] == hdr[1]) {
        uint8_t r[PWM_REC];
        while (fread(r, sizeof r, 1, f) == 1) {
            uint8_t st = r[sizeof(pkey)]; if (st != 'B' && st != 'C') continue;
            pkey k; memcpy(&k, r, sizeof k); if (nvn_hm_get(&g_pw_skip, &k)) continue;
            if (st == 'B' && g_pw_dedup && !nvn_hm_get(&sus, &k)) { nvn_hm_put(&now_sus, &k, (void *)1);
                VKLOG("prewarm: the recorded pipeline with shaders %016llx %016llx was being made when the last start ended: skipped only if the next start ends in it too", (unsigned long long)k.key[0], (unsigned long long)k.key[1]);
                continue; }
            nvn_hm_put(&g_pw_skip, &k, (void *)1); added++;
            VKLOG("[RED] prewarm: the recorded pipeline with shaders %016llx %016llx %016llx (topology %u, depth format %u, %u colour targets) %s, so it is left out from now on (%s)",
                  (unsigned long long)k.key[0], (unsigned long long)k.key[1], (unsigned long long)k.key[2], k.topo, k.dfmt, k.ncol,
                  st == 'C' ? "crashed the driver's compile at an earlier start" : "was being made when an earlier start ended (a crash, a hang, a kill or a stop)", sk);
        }
    }
    if (f) { fclose(f); remove(mk); }
    if (g_pw_dedup) { FILE *g = fopen(su, "wb"); if (g) { fwrite(hdr, sizeof hdr, 1, g); for (uint32_t i = 0; i < now_sus.cap; i++) if (now_sus.vals[i]) fwrite(now_sus.keys + (size_t)i * now_sus.klen, now_sus.klen, 1, g); fclose(g); } }
    free(sus.keys); free(sus.vals); free(now_sus.keys); free(now_sus.vals);
    if (added) pwm_skip_write();
}
static void pwm_skip_write(void) {   // written again whole: the header, then every key in the set (at the start, and from the record thread when play took one out)
    char sk[1100]; pwm_path(sk, sizeof sk, "skip"); const uint32_t hdr[2] = {PWM_MAGIC, (uint32_t)sizeof(pkey)};
    pthread_mutex_lock(&g_pipe_mu); size_t n = 0; pkey *all = malloc((g_pw_skip.n + 1) * sizeof(pkey));
    if (all) for (uint32_t i = 0; i < g_pw_skip.cap; i++) if (g_pw_skip.vals[i]) memcpy(&all[n++], g_pw_skip.keys + (size_t)i * g_pw_skip.klen, sizeof(pkey));
    pthread_mutex_unlock(&g_pipe_mu);
    if (!all) return;
    char tmp[1110]; snprintf(tmp, sizeof tmp, "%s.tmp", sk); FILE *f = fopen(tmp, "wb");
    if (f) { int ok = fwrite(hdr, sizeof hdr, 1, f) == 1 && fwrite(all, sizeof(pkey), n, f) == n; if (fclose(f)) ok = 0; if (ok) rename(tmp, sk); else remove(tmp); }
    free(all);
}
static void pwm_open(void) {   // this session's marker: the header, then a slot per prewarm thread, all idle
    const char *e = getenv("DM_VK_PREWARM_SKIP"); if (e && !atoi(e)) return;
    char mk[1100]; pwm_path(mk, sizeof mk, "making"); g_pwm_f = fopen(mk, "wbe"); if (!g_pwm_f) return;
    const uint32_t hdr[2] = {PWM_MAGIC, (uint32_t)sizeof(pkey)}; uint8_t z[PWM_REC * PWM_SLOTS]; memset(z, 0, sizeof z);
    fwrite(hdr, sizeof hdr, 1, g_pwm_f); fwrite(z, sizeof z, 1, g_pwm_f); fflush(g_pwm_f); g_pwm_fd = fileno(g_pwm_f);
}
static void *prewarm_thread(void *arg) {
    int slot = (int)(intptr_t)arg; pthread_setname_np(pthread_self(), "vk prewarm");
    setpriority(PRIO_PROCESS, 0, 10);   // below the game's threads: prewarm uses idle cores
    for (;;) {
        // Priority: queued keys first (draws waiting, or predicted for the rest of a submission); while the replay thread builds or waits for a pipeline with nothing
        // queued, no entry of ours is started (up to 50 ms at a time), so its compile has the cores
        while (apq_help()) {}
        for (int w = 0; w < 50 && __atomic_load_n(&g_replay_waits, __ATOMIC_RELAXED) > 0; w++) { usleep(1000); if (apq_help()) w = 0; }
        size_t i = __atomic_fetch_add(&g_pw_next, 1, __ATOMIC_RELAXED); if (i >= g_pw_lim) break;
        const pkey *k = &g_pw[i];
        pthread_mutex_lock(&g_pipe_mu); int have = nvn_hm_get(&g_pipes, k) != NULL; pthread_mutex_unlock(&g_pipe_mu);
        if (have) continue;
        vkshader_t *stg[3] = {0}; int ok = 1;
        // Each key must be the bundle's shader of its slot's stage (vertex 0, fragment 1, geometry 2; bind_program places shaders by the bundle's stage, and the generated
        // mesh pass-through / per-vertex geometry shaders are bundled under those stages). A record that names another stage there (another build's, or a damaged file) would
        // be made as a stage it is not: droidplay-core fa45ee53c met a mesh shader made as a vertex stage crash the Adreno 830's compiler at every start
        { int vk_shader_stage(uint64_t key); for (int s = 0; s < 3 && ok; s++) if (k->key[s] && !(s == 1 && k->raster_discard) && vk_shader_stage(k->key[s]) != s) {
            static _Atomic int wrong; if (!atomic_fetch_add(&wrong, 1)) VKLOG("[RED] prewarm: a recorded pipeline with shader %016llx (bundle stage %d) in slot %d is left out (the replay makes no such pipeline)",
                (unsigned long long)k->key[s], vk_shader_stage(k->key[s]), s);
            ok = 0; } }
        if (!ok) continue;
        pwm_mark(slot, k);   // the marker holds it from its shader modules to the end of its compile
        for (int s = 0; s < 3; s++) if (k->key[s] && !(s == 1 && k->raster_discard)) { stg[s] = vk_shader(k->key[s], s); if (!stg[s]) ok = 0; }
        if (!ok || !stg[0]) { pwm_mark(slot, NULL); continue; }
        VkDescriptorSetLayout dsl[VK_NSETS] = {vk_tbl_dsl()}; int nsets = 1;
        for (int s = 0; s < 3; s++) if (stg[s]) { dsl[stg[s]->set] = stg[s]->dsl; if (stg[s]->set + 1 > nsets) nsets = stg[s]->set + 1; }
        VkPipeline p = build_pipeline(k, vk_pipeline_layout(dsl, nsets), stg);
        pwm_mark(slot, NULL);
        pthread_mutex_lock(&g_pipe_mu);
        if (!nvn_hm_get(&g_pipes, k)) nvn_hm_put(&g_pipes, k, p); else if (p != (void *)1) vkDestroyPipeline(V.dev, p, NULL);
        pthread_mutex_unlock(&g_pipe_mu);
        size_t d = __atomic_add_fetch(&g_pw_done, 1, __ATOMIC_RELAXED);
        if (d == g_pw_lim || d % 500 == 0) VKLOG("prewarm: %zu of %zu pipelines", d, g_pw_lim);
        usleep(5000);
    }
    return NULL;
}
static void gpl_warm_start(void); int vk_gpl_on(void);
int vk_prewarm_busy(void) { return g_pw_lim && __atomic_load_n(&g_pw_done, __ATOMIC_RELAXED) < g_pw_lim && __atomic_load_n(&g_pw_next, __ATOMIC_RELAXED) < g_pw_lim; }   // (pipeline-cache saves wait for it)
static void prewarm_start(void) {
    gpl_warm_start();
    const char *root = getenv("DM_ROOT"); if (!root) return;
    char path[1024]; snprintf(path, sizeof path, "%s/vk_pipelines.bin", root);
    uint32_t hdr[2] = {PIPE_MAGIC, (uint32_t)sizeof(pkey)}, fh[2] = {0};
    FILE *f = fopen(path, "rb");
    if (f && fread(fh, sizeof fh, 1, f) == 1 && fh[0] == hdr[0] && fh[1] == hdr[1]) {
        fseek(f, 0, SEEK_END); long n = (ftell(f) - (long)sizeof fh) / (long)sizeof(pkey); fseek(f, sizeof fh, SEEK_SET);
        if (n > 0) { g_pw = malloc((size_t)n * sizeof(pkey)); g_pw_n = fread(g_pw, sizeof(pkey), (size_t)n, f); }
    } else if (f && fh[0] == hdr[0] && fh[1] == (uint32_t)offsetof(pkey, atest)) {   // records from before the alpha test fields (appended last): read with them zero
        size_t os = offsetof(pkey, atest); fseek(f, 0, SEEK_END); long n = (ftell(f) - (long)sizeof fh) / (long)os; fseek(f, sizeof fh, SEEK_SET);
        if (n > 0) { g_pw = calloc((size_t)n, sizeof(pkey)); uint8_t *r = malloc(os); for (long i = 0; i < n && fread(r, os, 1, f) == 1; i++) { memcpy(&g_pw[i], r, os); g_pw_n++; } free(r); }
        VKLOG("prewarm: %zu pipelines recorded before the alpha test key fields, read with the test off", g_pw_n);
    }
    if (f) fclose(f);
    { const char *e = getenv("DM_VK_PREWARM_DEDUP"); g_pw_dedup = !(e && *e == '0'); }
    if (g_pw_dedup && g_pw_n) {   // the list's repeats out, first place kept (see g_pw_have)
        size_t j = 0; for (size_t i = 0; i < g_pw_n; i++) if (!nvn_hm_get(&g_pw_have, &g_pw[i])) { nvn_hm_put(&g_pw_have, &g_pw[i], (void *)1); g_pw[j++] = g_pw[i]; }
        if (j < g_pw_n) VKLOG("prewarm: %zu repeated records dropped (%zu pipelines)", g_pw_n - j, j); g_pw_n = j; }
    // The starter list: vk_pipelines.seed.bin, which the porter puts in the data pack from the game's profile (dm/games/<id>/vk_pipelines.seed.bin, recorded on a
    // device in play). Its entries the recorded list lacks are added after it, at every start, so a new install, an emptied list or a key layout change still
    // prewarms what earlier play met (the scenes and effects a first sight would otherwise build on the replay thread); the player's own records are kept as
    // they are and first. A seed of another key layout is ignored. DM_VK_SEED=0 turns it off
    { const char *e = getenv("DM_VK_SEED"); char sp[1024]; snprintf(sp, sizeof sp, "%s/vk_pipelines.seed.bin", root); FILE *sf = !(e && *e == '0') ? fopen(sp, "rb") : NULL;
      uint32_t sh[2] = {0};
      if (sf && fread(sh, sizeof sh, 1, sf) == 1 && sh[0] == hdr[0] && sh[1] == hdr[1]) {
          fseek(sf, 0, SEEK_END); long sn = (ftell(sf) - (long)sizeof sh) / (long)sizeof(pkey); fseek(sf, sizeof sh, SEEK_SET);
          if (sn > 0) {
              // (the recorded list's own repeats go too: Kirby's 3416 records held 3140 keys, and each repeat took a place under DM_VK_PREWARM_MAX)
              nvn_hmap have = {.klen = sizeof(pkey)}; size_t j = 0; for (size_t i = 0; i < g_pw_n; i++) if (!nvn_hm_get(&have, &g_pw[i])) { nvn_hm_put(&have, &g_pw[i], (void *)1); g_pw[j++] = g_pw[i]; }
              if (j < g_pw_n) VKLOG("prewarm: %zu repeated records dropped", g_pw_n - j); g_pw_n = j;
              pkey *m = realloc(g_pw, (g_pw_n + (size_t)sn) * sizeof(pkey)); size_t added = 0, read = 0;
              if (m) { g_pw = m; pkey k; while (read < (size_t)sn && fread(&k, sizeof k, 1, sf) == 1) { read++; if (nvn_hm_get(&have, &k)) continue; nvn_hm_put(&have, &k, (void *)1); g_pw[g_pw_n++] = k; added++; if (g_pw_dedup) nvn_hm_put(&g_pw_have, &k, (void *)1); } }
              free(have.keys); free(have.vals);
              VKLOG("prewarm: starter list %zu entries, %zu added to the %zu recorded", read, added, g_pw_n - added);
          }
      } else if (sf) VKLOG("[RED] prewarm: starter list %s has another key layout (%u, this build %u): ignored", sp, sh[1], hdr[1]);
      if (sf) fclose(sf); }
    pwm_take();
    if (g_pw_skip.n) { size_t j = 0; for (size_t i = 0; i < g_pw_n; i++) if (!nvn_hm_get(&g_pw_skip, &g_pw[i])) g_pw[j++] = g_pw[i];
        if (j < g_pw_n) VKLOG("prewarm: %zu recorded pipelines left out (the skip list: an earlier start ended in their compile)", g_pw_n - j); g_pw_n = j; }
    // rewrite the file with the records read (dropping a torn last record and the skipped), then append to it
    g_prec = fopen(path, "wb"); if (g_prec) { fwrite(hdr, sizeof hdr, 1, g_prec); if (g_pw_n) fwrite(g_pw, sizeof(pkey), g_pw_n, g_prec); fflush(g_prec); }
    if (!g_pw_n || getenv("DM_VK_NOPREWARM")) { VKLOG("prewarm: %zu pipelines recorded%s", g_pw_n, g_pw_n ? ", off (DM_VK_NOPREWARM)" : ""); return; }
    int nt = 1;   // single low-priority prewarm thread avoids thermal spikes (100C+) when warm-up / gameplay run concurrently
    // Cap default prewarm at 1500 entries so large recorded lists (5000+ pipelines) do not hoard multi-GB RSS at startup;
    // with GPL, any remaining pipeline links in <1 ms on first sight from the pipeline cache.
    { const char *e = getenv("DM_VK_PREWARM_MAX"); size_t mx = e ? (size_t)strtoul(e, NULL, 10) : 1500; g_pw_lim = mx && g_pw_n > mx ? mx : g_pw_n; }
    VKLOG("prewarm: %zu recorded pipelines on %d threads%s", g_pw_lim, nt, g_pw_lim < g_pw_n ? " (the first of the list, DM_VK_PREWARM_MAX)" : "");
    pwm_open();
    for (int i = 0; i < nt; i++) { pthread_t t; pthread_attr_t a; pthread_attr_init(&a); pthread_attr_setdetachstate(&a, PTHREAD_CREATE_DETACHED); pthread_create(&t, &a, prewarm_thread, (void *)(intptr_t)i); pthread_attr_destroy(&a); }
}
// ---- what each thread is building, for the crash dump. Issue #64: Super Mario Bros. Wonder crashed in the Adreno 750's shader compiler (libllvm-qgl.so, driver 512.762)
// at its title scene, with no log line to say which pipeline or which thread; and a pipeline that crashes is never recorded for the prewarm, so every run met it again.
// A slot per thread in a build: the crash dump prints each (the crashing thread's marked), with the shaders and the state that pick the driver's compile
enum { NBUILD = 16 };
static struct { _Atomic int tid; volatile int phase; char what[400]; } g_build[NBUILD];   // phase 0: claimed, 1: making shader modules, 2: in the driver's pipeline compile
static int build_begin(void) {   // the slot, or -1 when all are taken (nothing noted)
    int me = gettid(); for (int i = 0; i < NBUILD; i++) { int z = 0; if (atomic_compare_exchange_strong(&g_build[i].tid, &z, me)) { g_build[i].phase = 0; return i; } }
    return -1;
}
static void build_end(int i) { if (i >= 0) { g_build[i].phase = 0; atomic_store(&g_build[i].tid, 0); } }
static void build_dump(void) {   // (the crash handler: no locks, no allocation)
    int me = gettid(), n = 0;
    for (int s = 0; s < PWM_SLOTS; s++) if (g_pwm_fd >= 0 && atomic_load(&g_pwm_tid[s]) == me) {   // a prewarm entry crashed its compile: the next start says so and skips it (pwm_take)
        uint8_t c = 'C'; (void)!pwrite(g_pwm_fd, &c, 1, 8 + (off_t)s * PWM_REC + (off_t)sizeof(pkey)); }
    for (int i = 0; i < NBUILD; i++) { int t = atomic_load(&g_build[i].tid); if (!t || !g_build[i].phase) continue; n++;
        char nm[64]; crash_thread_name((unsigned)t, nm, sizeof nm);
        fprintf(stderr, "[dm] [vk] %s thread %#x '%s' was %s: %s\n", t == me ? "this (the crashing)" : "another", (unsigned)t, nm,
                g_build[i].phase == 1 ? "making its shader modules" : "in the driver's pipeline compile", g_build[i].what); }
    if (!n) fprintf(stderr, "[dm] [vk] no pipeline was being built\n");
}
// ---- graphics pipeline libraries (VK_EXT_graphics_pipeline_library; V.has_gpl, our Turnip) ----
// A pipeline is linked from four parts, each made once and kept: the vertex input (streams, topology), the pre-rasterization shaders (vertex and geometry, with the
// rasterizer state), the fragment shader (with depth / stencil and multisampling) and the fragment output (target formats, blending). A combination met for the first
// time costs a link of parts made before, not a compile of the whole; a part is compiled once, whatever it is combined with. Under libraries passes use dynamic
// rendering (rp_on), so no part depends on a render pass object, and pipeline layouts take independent sets (vk_pipeline_layout), so a part names only its own sets
int vk_gpl_on(void) { return V.has_gpl && !rp_on(); }
typedef struct { uint32_t nattr; struct { uint32_t loc, binding, fmt, off; } attr[16]; uint32_t nbind; struct { uint32_t binding, stride, rate, divisor; } bind[17]; uint32_t topo, restart; } gpl_vi_key;
typedef struct { const void *vs, *gs; VkShaderModule mvs, mgs; VkPipelineLayout lay; uint32_t topo, clip_neg1, depth_clamp, raster_discard, mode, cull, front, bias_en; } gpl_pre_key;
typedef struct { VkShaderModule mfs; VkPipelineLayout lay; uint32_t atest, aref, dt, dw, df, st, sf[2], sfail[2], szfail[2], szpass[2], samples, a2c, dfmt; } gpl_fs_key;
typedef struct { uint32_t ncol, cfmt[8], dfmt, samples, a2c, blend_en, logic_en, logic_op, wmask[8]; struct { uint32_t src, dst, srca, dsta, eq, eqa; } bl[8]; } gpl_out_key;
static nvn_hmap g_gpl_vi = {.klen = sizeof(gpl_vi_key)}, g_gpl_pre = {.klen = sizeof(gpl_pre_key)}, g_gpl_fs = {.klen = sizeof(gpl_fs_key)}, g_gpl_out = {.klen = sizeof(gpl_out_key)};
static pthread_mutex_t g_gpl_mu = PTHREAD_MUTEX_INITIALIZER, g_gpl_link_mu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t g_gpl_cv = PTHREAD_COND_INITIALIZER;
#define GPL_MAKING ((VkPipeline)(uintptr_t)3)   // (a table entry while one thread makes that part)
static uint64_t g_gpl_n[5], g_gpl_ns[5];   // parts made (vertex input, pre-rasterization, fragment shader, output) and pipelines linked, with their time
void vk_pipeline_cache_changed(void);
// No lock is held across a part's compile, the warm-up's, the prewarm threads' or the replay's. g_gpl_link_mu was taken around every part compile after Turnip crashed
// in vk_pipeline_cache_insert_object (set_search_or_add, 2026-11-14): that crash was the pipeline cache retired (compaction) under a slow build, which pcu_enter /
// pcu_leave now prevent (every vkCreate*Pipelines entry point counts its builds on the cache it uses; the cache goes only when none is left). What a part compile shares:
// the pipeline cache, internally synchronized (Mesa's vk_pipeline_cache takes its own mutex unless it was made EXTERNALLY_SYNCHRONIZED, and ours are made with no flags,
// pcache_load / the compaction); the part tables (g_gpl_vi/pre/fs/out), under g_gpl_mu with GPL_MAKING so each part is made by one thread and only a thread that needs
// that same part waits for it; the part layouts (vk_pipeline_layout_part, its own mutex) and the shader modules (made by the prewarm threads beside the replay since
// before pipeline libraries). With the lock held, Super Mario Odyssey froze in play: the warm thread (nice 15) held it through one ir3 compile of minutes
// (merge_sets_interfere on its 5.2 MB uber shader) while the Presentation thread waited for it in gpl_build_ex -> gpl_part, a priority inversion. Only a link (a quick copy
// of compiled parts, no link-time optimization) still takes g_gpl_link_mu
static __thread const char *t_warm_why; static __thread int t_warm_vr;   // the warm-up: why its item could not be made (warm_one logs it)
// The parts this thread compiled (not found in the pipeline cache: VK_EXT_pipeline_creation_feedback, core in 1.3). A pipeline linked from parts the cache held adds
// nothing to it, and each vk_pipeline_cache_changed it called started a save of the whole cache that holds the driver's cache lock for its length (Ocarina of Time,
// 2026-11-27: 328 MB, 110-130 ms each, five saves of the same unchanged cache in one session, while the replay's links waited on that lock).
// DM_VK_GPL_GEN_ALL=1 (start-up): every linked pipeline counts as a change, as before; DM_VK_GPL_LINK_CACHE=1: links go through the pipeline cache, as before
static int g_gpl_gen_all = -1, g_gpl_link_cache = -1;
// Some drivers report an application cache hit even when one shader was
// missing. On those drivers ask for the cached library first. A successful
// probe is the library itself, so a hit still takes a single Vulkan call.
static VkResult create_gpl_part(int kind, VkGraphicsPipelineCreateInfo *ci, VkPipeline *p,
                                VkPipelineCreationFeedback *fb) {
    int missed = 0;
    if ((kind == 1 || kind == 2) && V.has_pipeline_cache_control) {
        const char *e = getenv("DM_VK_PCACHE_GFX_MISS_SAVE");
        if (e && atoi(e) == 2) {
            VkGraphicsPipelineCreateInfo probe = *ci;
            probe.flags |= VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
            VkResult r = vkCreateGraphicsPipelines(V.dev, V.pcache, 1, &probe, NULL, p);
            if (r != VK_PIPELINE_COMPILE_REQUIRED) return r;
            *fb = (VkPipelineCreationFeedback){0};
            missed = 1;
        }
    }
    VkResult r = vkCreateGraphicsPipelines(V.dev, V.pcache, 1, ci, NULL, p);
    if (!r && (missed || !(fb->flags & VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT) ||
               !(fb->flags & VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT)))
        t_gpl_new++;
    return r;
}
static VkPipeline gpl_part(nvn_hmap *m, const void *key, int kind, VkGraphicsPipelineLibraryFlagsEXT what, VkGraphicsPipelineCreateInfo *ci) {
    if (!m) {   // (the warm pass: into the pipeline cache only)
        VkGraphicsPipelineLibraryCreateInfoEXT li = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT, ci->pNext, what}; ci->pNext = &li; ci->flags |= VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
        VkPipeline p; VkResult r = vkCreateGraphicsPipelines(V.dev, V.pcache, 1, ci, NULL, &p);   // (no lock: the part compiles below)
        if (r) { static const char *nm[4] = {"vertex input", "pre-rasterization", "fragment shader", "fragment output"}; t_warm_why = nm[kind & 3]; t_warm_vr = r; return VK_NULL_HANDLE; }
        vkDestroyPipeline(V.dev, p, NULL); vk_pipeline_cache_changed(); (void)key; return (VkPipeline)1; }
    pthread_mutex_lock(&g_gpl_mu); VkPipeline p;
    while ((p = nvn_hm_get(m, key)) == GPL_MAKING) pthread_cond_wait(&g_gpl_cv, &g_gpl_mu);   // another thread makes it: its result
    if (p) { pthread_mutex_unlock(&g_gpl_mu); return p; }
    nvn_hm_put(m, key, GPL_MAKING); pthread_mutex_unlock(&g_gpl_mu);
    VkGraphicsPipelineLibraryCreateInfoEXT li = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT, ci->pNext, what};
    ci->pNext = &li; ci->flags |= VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
    VkPipelineCreationFeedback fb = {0}; VkPipelineCreationFeedbackCreateInfo fci = {VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO, li.pNext, &fb, 0, NULL}; li.pNext = &fci;
    struct timespec a, b; clock_gettime(CLOCK_MONOTONIC, &a);
    VkResult r = create_gpl_part(kind, ci, &p, &fb);
    clock_gettime(CLOCK_MONOTONIC, &b);
    if (r) { static const char *nm[4] = {"vertex input", "pre-rasterization", "fragment shader", "fragment output"}; static int said[4];
             if (!said[kind]++) VKLOG("[RED] graphics pipeline library: the %s part failed (%d): pipelines are made whole instead where it is needed", nm[kind], r);
             pthread_mutex_lock(&g_gpl_mu); nvn_hm_del(m, key); pthread_cond_broadcast(&g_gpl_cv); pthread_mutex_unlock(&g_gpl_mu); return VK_NULL_HANDLE; }
    pthread_mutex_lock(&g_gpl_mu);
    nvn_hm_put(m, key, p); pthread_cond_broadcast(&g_gpl_cv); g_gpl_n[kind]++; g_gpl_ns[kind] += (uint64_t)((b.tv_sec - a.tv_sec) * 1000000000ll + (b.tv_nsec - a.tv_nsec));
    pthread_mutex_unlock(&g_gpl_mu);
    return p;
}
// The pipeline of key k linked from its parts; VK_NULL_HANDLE where pipeline libraries are off or a part could not be made (the caller makes it whole)
static nvn_hmap g_gpl_dynp = {.klen = sizeof(VkPipeline)};   // the linked pipelines that take their state at each draw (gpl_set_dynamic); under g_gpl_mu
// (asked at every pipeline change: Breath of the Wild changes pipeline about 1,500 times a frame, each a mutex and a hash. A pipeline's answer never changes once it is
// linked, before it is returned, and a pipeline once bound is never destroyed, so the replay thread keeps the answers it got. DM_VK_GPL_DYN_MEMO=0 (live): ask every time)
int g_gpl_dyn_memo = 1;
int g_memo_log = 1;   // DM_VK_MEMO_LOG=0 (live): no set memo statistics line (every 2^18 look-ups: about every 70 frames in Breath of the Wild, where frames ran long at that cadence)
static int gpl_is_dyn(VkPipeline p) { if (!V.has_gpl_dyn) return 0;
    static __thread struct { VkPipeline p; int r; } m[1024]; unsigned i = (unsigned)(((uintptr_t)p * 0x9E3779B97F4A7C15ull) >> 54);
    if (g_gpl_dyn_memo && p && m[i].p == p) return m[i].r;
    pthread_mutex_lock(&g_gpl_mu); int r = nvn_hm_get(&g_gpl_dynp, &p) != NULL; pthread_mutex_unlock(&g_gpl_mu);
    if (p) { m[i].p = p; m[i].r = r; } return r; }
static uint32_t gpl_topo_class(uint32_t t) { return t <= VK_PRIMITIVE_TOPOLOGY_POINT_LIST ? 0 : t <= VK_PRIMITIVE_TOPOLOGY_LINE_STRIP || t == VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY || t == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY ? 1 : t == VK_PRIMITIVE_TOPOLOGY_PATCH_LIST ? 3 : 2; }
// The state a per-shader pipeline takes at each draw (the bind cache: set again when it changes, after a whole pipeline was bound, and in a new command buffer)
static struct { uint64_t gen; int valid; pkey k; } g_gd;
extern uint64_t g_cmd_gen;
static void gpl_set_dynamic(VkCommandBuffer cb, const pkey *k) {
    int all = !g_gd.valid || g_gd.gen != g_cmd_gen; const pkey *o = &g_gd.k;
    if (!all && g_gpl_dyn_memo && !memcmp(o, k, sizeof *k)) return;   // the same key as the draw before in this command buffer: every state below is set already (no 1 KB copy)
#define GD(f) (all || memcmp(&o->f, &k->f, sizeof k->f))
    if (GD(cull)) vkCmdSetCullMode(cb, k->cull);
    if (GD(front)) vkCmdSetFrontFace(cb, k->front ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE);
    if (GD(topo)) vkCmdSetPrimitiveTopology(cb, (VkPrimitiveTopology)k->topo);
    if (GD(restart)) vkCmdSetPrimitiveRestartEnable(cb, k->restart);
    if (GD(dt)) vkCmdSetDepthTestEnable(cb, k->dt);
    if (GD(dt) || GD(dw)) vkCmdSetDepthWriteEnable(cb, k->dt && k->dw);
    if (GD(df)) vkCmdSetDepthCompareOp(cb, cmpop(k->df));
    if (GD(st)) vkCmdSetStencilTestEnable(cb, k->st);
    if (GD(sf) || GD(sfail) || GD(szfail) || GD(szpass)) {
        vkCmdSetStencilOp(cb, VK_STENCIL_FACE_FRONT_BIT, sop(k->sfail[0]), sop(k->szpass[0]), sop(k->szfail[0]), cmpop(k->sf[0]));
        vkCmdSetStencilOp(cb, VK_STENCIL_FACE_BACK_BIT, sop(k->sfail[1]), sop(k->szpass[1]), sop(k->szfail[1]), cmpop(k->sf[1])); }
    if (GD(bias_en)) vkCmdSetDepthBiasEnable(cb, k->bias_en);
    if (GD(mode)) vkCmdSetPolygonModeEXT(cb, k->mode == 0 ? VK_POLYGON_MODE_POINT : k->mode == 1 ? VK_POLYGON_MODE_LINE : VK_POLYGON_MODE_FILL);
    if (GD(depth_clamp)) vkCmdSetDepthClampEnableEXT(cb, k->depth_clamp);
    if (GD(samples)) vkCmdSetRasterizationSamplesEXT(cb, (VkSampleCountFlagBits)k->samples);
    if (GD(a2c)) vkCmdSetAlphaToCoverageEnableEXT(cb, k->a2c);
    if (V.has_depth_clip_ctl && GD(clip_neg1)) vkCmdSetDepthClipNegativeOneToOneEXT(cb, k->clip_neg1);
    if (GD(nattr) || GD(attr) || GD(nbind) || GD(bind)) {
        VkVertexInputBindingDescription2EXT bd[17]; VkVertexInputAttributeDescription2EXT ad[16];
        for (uint32_t i = 0; i < k->nbind; i++) bd[i] = (VkVertexInputBindingDescription2EXT){VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT, NULL, k->bind[i].binding, k->bind[i].stride,
            (VkVertexInputRate)k->bind[i].rate, k->bind[i].rate && V.has_divisor && k->bind[i].divisor > 1 ? k->bind[i].divisor : 1};
        for (uint32_t i = 0; i < k->nattr; i++) ad[i] = (VkVertexInputAttributeDescription2EXT){VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT, NULL, k->attr[i].loc, k->attr[i].binding,
            (VkFormat)k->attr[i].fmt, k->attr[i].off};
        vkCmdSetVertexInputEXT(cb, k->nbind, bd, k->nattr, ad); }
#undef GD
    g_gd.k = *k; g_gd.valid = 1; g_gd.gen = g_cmd_gen;
}
// warm: 0 the pipeline, linked; 1 only the pre-rasterization part of stg[0], 2 only the fragment shader part of stg[1], into the pipeline cache (gpl_warm)
static VkPipeline gpl_build_ex(const pkey *k, VkPipelineLayout layout, vkshader_t *const stg[3], int warm) {
    if (!vk_gpl_on() || k->alt || k->flat || (stg[0] && stg[0]->xfb) || (!stg[0] && warm != 2)) {
        if (warm) t_warm_why = !vk_gpl_on() ? "pipeline libraries are off" : stg[0] && stg[0]->xfb ? "a vertex shader with transform feedback (its pipelines are made whole)" : "no vertex shader";
        return VK_NULL_HANDLE; }
    const vkshader_t *fs = stg[1] && !k->raster_discard ? stg[1] : NULL; uint32_t xo[3] = {0};
    if (stg[0]) xo[0] = (stg[2] ? stg[2]->in_locs : fs ? fs->in_locs : 0) & ~stg[0]->out_locs;
    if (stg[2]) xo[2] = (fs ? fs->in_locs : 0) & ~stg[2]->out_locs;
    VkShaderModule mod[3] = {0};
    for (int i = 0; i < 3; i++) if (stg[i] && !(i == 1 && k->raster_discard))
        mod[i] = vk_shader_module(stg[i], k->um[i], k->im[i], xo[i], i == 1 ? (k->fdz ? 1 : 0) | (k->dual ? 2 : 0) | (k->atest ? 4 : 0) : 0);
    if (warm) for (int i = 0; i < 3; i++) if (stg[i] && !(i == 1 && k->raster_discard) && !mod[i]) { t_warm_why = "its shader module could not be made"; return VK_NULL_HANDLE; }
    // each part's layout: the texture table set and its own stages' sets
    VkDescriptorSetLayout pre_sets[VK_NSETS] = {vk_tbl_dsl()}, fs_sets[VK_NSETS] = {vk_tbl_dsl()}; int npre = 1, nfs = 1;
    VkPipelineLayout vk_pipeline_layout_part(VkDescriptorSetLayout sets[VK_NSETS], int nsets);
    for (int i = 0; i < 3; i += 2) if (stg[i]) { pre_sets[stg[i]->set] = stg[i]->dsl; if (stg[i]->set + 1 > npre) npre = stg[i]->set + 1; }
    if (fs) { fs_sets[fs->set] = fs->dsl; if (fs->set + 1 > nfs) nfs = fs->set + 1; }
    VkPipelineLayout pre_lay = vk_pipeline_layout_part(pre_sets, npre), fs_lay = vk_pipeline_layout_part(fs_sets, nfs);
    VkFormat df = (VkFormat)k->dfmt; int has_stencil = df == VK_FORMAT_D24_UNORM_S8_UINT || df == VK_FORMAT_D32_SFLOAT_S8_UINT || df == VK_FORMAT_S8_UINT;
    VkFormat cf[8]; for (uint32_t i = 0; i < k->ncol; i++) cf[i] = (VkFormat)k->cfmt[i];
    VkPipelineRenderingCreateInfo rci0 = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, NULL, 0, 0, NULL, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED};
    VkPipelineRenderingCreateInfo rcid = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, NULL, 0, 0, NULL, df == VK_FORMAT_S8_UINT ? VK_FORMAT_UNDEFINED : df, has_stencil ? df : VK_FORMAT_UNDEFINED};
    VkPipelineRenderingCreateInfo rci = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, NULL, 0, k->ncol, cf, rcid.depthAttachmentFormat, rcid.stencilAttachmentFormat};
    VkPipeline lib[4]; uint32_t nl = 0;
    if (!warm) {   // vertex input
        gpl_vi_key key; memset(&key, 0, sizeof key);
        if (V.has_gpl_dyn) key.topo = 1000 + gpl_topo_class(k->topo);   // (one part per topology class: streams, topology and restart are set at each draw)
        else { key.nattr = k->nattr; memcpy(key.attr, k->attr, sizeof key.attr); key.nbind = k->nbind; memcpy(key.bind, k->bind, sizeof key.bind); key.topo = k->topo; key.restart = k->restart; }
        VkVertexInputAttributeDescription ad[16]; VkVertexInputBindingDescription bd[17]; VkVertexInputBindingDivisorDescriptionEXT dd[17]; uint32_t ndd = 0;
        for (uint32_t i = 0; i < k->nattr; i++) ad[i] = (VkVertexInputAttributeDescription){k->attr[i].loc, k->attr[i].binding, (VkFormat)k->attr[i].fmt, k->attr[i].off};
        for (uint32_t i = 0; i < k->nbind; i++) { bd[i] = (VkVertexInputBindingDescription){k->bind[i].binding, k->bind[i].stride, (VkVertexInputRate)k->bind[i].rate};
            if (k->bind[i].rate && k->bind[i].divisor > 1 && V.has_divisor) dd[ndd++] = (VkVertexInputBindingDivisorDescriptionEXT){k->bind[i].binding, k->bind[i].divisor}; }
        VkPipelineVertexInputDivisorStateCreateInfoEXT dvs = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT, NULL, ndd, dd};
        VkPipelineVertexInputStateCreateInfo vi = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, ndd ? &dvs : NULL, 0, k->nbind, bd, k->nattr, ad};
        VkPipelineInputAssemblyStateCreateInfo ia = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, NULL, 0, (VkPrimitiveTopology)k->topo, k->restart};
        VkDynamicState dvi[] = {VK_DYNAMIC_STATE_VERTEX_INPUT_EXT, VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY, VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE};
        VkPipelineDynamicStateCreateInfo dyv = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, NULL, 0, 3, dvi};
        static const VkPrimitiveTopology rep[4] = {VK_PRIMITIVE_TOPOLOGY_POINT_LIST, VK_PRIMITIVE_TOPOLOGY_LINE_LIST, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_PRIMITIVE_TOPOLOGY_PATCH_LIST};
        if (V.has_gpl_dyn) { ia.topology = rep[gpl_topo_class(k->topo)]; ia.primitiveRestartEnable = 0; }
        VkGraphicsPipelineCreateInfo ci = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, NULL, 0, 0, NULL, V.has_gpl_dyn ? NULL : &vi, &ia, NULL, NULL, NULL, NULL, NULL, NULL, V.has_gpl_dyn ? &dyv : NULL};
        if (!(lib[nl++] = gpl_part(&g_gpl_vi, &key, 0, VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT, &ci))) return VK_NULL_HANDLE;
    }
    if (warm != 2) {   // pre-rasterization shaders
        gpl_pre_key key; memset(&key, 0, sizeof key); key.vs = stg[0]; key.gs = stg[2]; key.mvs = mod[0]; key.mgs = mod[2]; key.lay = pre_lay; key.raster_discard = k->raster_discard;
        if (!V.has_gpl_dyn) { key.topo = k->topo; key.clip_neg1 = k->clip_neg1; key.depth_clamp = k->depth_clamp; key.mode = k->mode; key.cull = k->cull; key.front = k->front; key.bias_en = k->bias_en; }
        else { key.topo = stg[2] ? k->topo : 1000 + gpl_topo_class(k->topo); if (!V.has_depth_clip_ctl) key.clip_neg1 = k->clip_neg1; }   // (a geometry shader's variant follows the topology)
        VkPipelineShaderStageCreateInfo ss[2]; uint32_t ns = 0;
        ss[ns++] = (VkPipelineShaderStageCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, vk_sg_pin(VK_SHADER_STAGE_VERTEX_BIT, NULL), 0, VK_SHADER_STAGE_VERTEX_BIT, mod[0], stg[0] && stg[0]->fwmesh ? "dm_fwmesh_vs" : "main", NULL};
        if (stg[2]) ss[ns++] = (VkPipelineShaderStageCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, vk_sg_pin(VK_SHADER_STAGE_GEOMETRY_BIT, NULL), 0, VK_SHADER_STAGE_GEOMETRY_BIT, mod[2], "main", NULL};
        VkPipelineViewportDepthClipControlCreateInfoEXT dcc = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT, NULL, k->clip_neg1};
        VkPipelineViewportStateCreateInfo vs = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, k->clip_neg1 && V.has_depth_clip_ctl ? &dcc : NULL, 0, 1, NULL, 1, NULL};
        VkPipelineRasterizationStateCreateInfo rs = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, NULL, 0, k->depth_clamp, k->raster_discard,
            k->mode == 0 ? VK_POLYGON_MODE_POINT : k->mode == 1 ? VK_POLYGON_MODE_LINE : VK_POLYGON_MODE_FILL, k->cull, k->front ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE, k->bias_en, 0, 0, 0, 1.0f};
        VkDynamicState dyn[12] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_DEPTH_BIAS, VK_DYNAMIC_STATE_LINE_WIDTH}; uint32_t nd = 4;
        if (V.has_gpl_dyn) { dyn[nd++] = VK_DYNAMIC_STATE_CULL_MODE; dyn[nd++] = VK_DYNAMIC_STATE_FRONT_FACE; dyn[nd++] = VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE; dyn[nd++] = VK_DYNAMIC_STATE_POLYGON_MODE_EXT;
                             dyn[nd++] = VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT; dyn[nd++] = VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY; if (V.has_depth_clip_ctl) dyn[nd++] = VK_DYNAMIC_STATE_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE_EXT; }
        VkPipelineDynamicStateCreateInfo dy = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, NULL, 0, nd, dyn};
        static const VkPrimitiveTopology rep[4] = {VK_PRIMITIVE_TOPOLOGY_POINT_LIST, VK_PRIMITIVE_TOPOLOGY_LINE_LIST, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_PRIMITIVE_TOPOLOGY_PATCH_LIST};
        VkPipelineInputAssemblyStateCreateInfo pia = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, NULL, 0, stg[2] ? (VkPrimitiveTopology)k->topo : rep[gpl_topo_class(k->topo)], 0};
        if (V.has_gpl_dyn) { if (V.has_depth_clip_ctl) vs.pNext = NULL; rs.cullMode = 0; rs.frontFace = VK_FRONT_FACE_CLOCKWISE; rs.depthBiasEnable = 0; rs.polygonMode = VK_POLYGON_MODE_FILL; rs.depthClampEnable = 0; }
        VkGraphicsPipelineCreateInfo ci = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &rci0, 0, ns, ss, NULL, V.has_gpl_dyn ? &pia : NULL, NULL, &vs, &rs, NULL, NULL, NULL, &dy, pre_lay};
        if (!(lib[nl++] = gpl_part(warm ? NULL : &g_gpl_pre, &key, 1, VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT, &ci))) return VK_NULL_HANDLE;
    }
    if (warm == 1) return lib[0];
    VkPipelineMultisampleStateCreateInfo ms = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, NULL, 0, (VkSampleCountFlagBits)k->samples, 0, 0, NULL, k->a2c, 0};
    if (V.has_gpl_dyn) { ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT; ms.alphaToCoverageEnable = 0; }
    if (!k->raster_discard) {   // fragment shader (a pipeline that rasterizes needs this part and the output part even with no fragment shader: depth-only passes)
        gpl_fs_key key; memset(&key, 0, sizeof key); key.mfs = mod[1]; key.lay = fs_lay; key.atest = k->atest; key.aref = k->aref; key.dt = k->dt; key.dw = k->dw; key.df = k->df; key.st = k->st;
        memcpy(key.sf, k->sf, sizeof key.sf); memcpy(key.sfail, k->sfail, sizeof key.sfail); memcpy(key.szfail, k->szfail, sizeof key.szfail); memcpy(key.szpass, k->szpass, sizeof key.szpass);
        key.samples = k->samples; key.a2c = k->a2c; key.dfmt = k->dfmt;
        if (V.has_gpl_dyn) { key.dt = key.dw = key.df = key.st = key.samples = key.a2c = key.dfmt = 0; memset(key.sf, 0, sizeof key.sf); memset(key.sfail, 0, sizeof key.sfail);
                             memset(key.szfail, 0, sizeof key.szfail); memset(key.szpass, 0, sizeof key.szpass); }   // (its shader, layout and alpha test only)
        static const VkSpecializationMapEntry at_me[2] = {{VK_ATEST_SPEC_FUNC, 0, 4}, {VK_ATEST_SPEC_REF, 4, 4}}; uint32_t at_v[2] = {k->atest, k->aref};
        VkSpecializationInfo at_si = {2, at_me, sizeof at_v, at_v};
        VkPipelineShaderStageCreateInfo ss = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, vk_sg_pin(VK_SHADER_STAGE_FRAGMENT_BIT, NULL), 0, VK_SHADER_STAGE_FRAGMENT_BIT, mod[1], "main", k->atest ? &at_si : NULL}; uint32_t nss = fs ? 1 : 0;
        VkStencilOpState sf = {sop(k->sfail[0]), sop(k->szpass[0]), sop(k->szfail[0]), cmpop(k->sf[0]), 0xff, 0xff, 0}, sb = {sop(k->sfail[1]), sop(k->szpass[1]), sop(k->szfail[1]), cmpop(k->sf[1]), 0xff, 0xff, 0};
        VkPipelineDepthStencilStateCreateInfo ds = {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, NULL, 0, k->dt, k->dt && k->dw, cmpop(k->df), 0, k->st, sf, sb, 0, 1};
        VkDynamicState dyn[12] = {VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK, VK_DYNAMIC_STATE_STENCIL_WRITE_MASK, VK_DYNAMIC_STATE_STENCIL_REFERENCE}; uint32_t nd = 3;
        if (V.has_gpl_dyn) { dyn[nd++] = VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE; dyn[nd++] = VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE; dyn[nd++] = VK_DYNAMIC_STATE_DEPTH_COMPARE_OP;
                             dyn[nd++] = VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE; dyn[nd++] = VK_DYNAMIC_STATE_STENCIL_OP; dyn[nd++] = VK_DYNAMIC_STATE_RASTERIZATION_SAMPLES_EXT;
                             dyn[nd++] = VK_DYNAMIC_STATE_ALPHA_TO_COVERAGE_ENABLE_EXT; ds.depthTestEnable = ds.depthWriteEnable = ds.stencilTestEnable = 0; }
        VkPipelineDynamicStateCreateInfo dy = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, NULL, 0, nd, dyn};
        VkGraphicsPipelineCreateInfo ci = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, V.has_gpl_dyn ? &rci0 : &rcid, 0, nss, &ss, NULL, NULL, NULL, NULL, NULL, &ms, &ds, NULL, &dy, fs_lay};
        if (!(lib[nl++] = gpl_part(warm ? NULL : &g_gpl_fs, &key, 2, VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT, &ci))) return VK_NULL_HANDLE;
        if (warm) return lib[nl - 1];
        // fragment output
        gpl_out_key ok; memset(&ok, 0, sizeof ok); ok.ncol = k->ncol; memcpy(ok.cfmt, k->cfmt, sizeof ok.cfmt); ok.dfmt = k->dfmt; ok.samples = k->samples; ok.a2c = k->a2c; ok.blend_en = k->blend_en;
        ok.logic_en = k->logic_en; ok.logic_op = k->logic_op; memcpy(ok.wmask, k->wmask, sizeof ok.wmask); memcpy(ok.bl, k->bl, sizeof ok.bl);
        for (uint32_t i = k->ncol; i < 8; i++) { ok.cfmt[i] = 0; ok.wmask[i] = 0; memset(&ok.bl[i], 0, sizeof ok.bl[i]); }
        if (V.has_gpl_dyn) ok.samples = ok.a2c = 0;
        VkPipelineColorBlendAttachmentState cba[8];
        for (uint32_t i = 0; i < k->ncol; i++) cba[i] = (VkPipelineColorBlendAttachmentState){(k->blend_en >> i) & 1, bfac(k->bl[i].src), bfac(k->bl[i].dst), bop(k->bl[i].eq),
            bfac(k->bl[i].srca), bfac(k->bl[i].dsta), bop(k->bl[i].eqa), k->wmask[i]};
        VkPipelineColorBlendStateCreateInfo cb = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, NULL, 0, k->logic_en, (VkLogicOp)k->logic_op, k->ncol, cba, {0, 0, 0, 0}};
        VkDynamicState dyo[] = {VK_DYNAMIC_STATE_BLEND_CONSTANTS, VK_DYNAMIC_STATE_RASTERIZATION_SAMPLES_EXT, VK_DYNAMIC_STATE_ALPHA_TO_COVERAGE_ENABLE_EXT};
        VkPipelineDynamicStateCreateInfo dyc = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, NULL, 0, V.has_gpl_dyn ? 3 : 1, dyo};
        VkGraphicsPipelineCreateInfo co = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &rci, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL, &ms, NULL, &cb, &dyc, VK_NULL_HANDLE};
        if (!(lib[nl++] = gpl_part(&g_gpl_out, &ok, 3, VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT, &co))) return VK_NULL_HANDLE;
    }
    // the link (no link-time optimization: quick; the parts are compiled code already)
    VkPipelineLibraryCreateInfoKHR lci = {VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR, NULL, nl, lib};
    // DM_VK_GPL_LTO=1 (start-up): the link optimizes across the parts (a full compile at the link; a check of the quick link)
    static int lto = -1; if (lto < 0) { const char *e = getenv("DM_VK_GPL_LTO"); lto = e && *e == '1'; if (lto) VKLOG("graphics pipeline library: links optimize across parts (DM_VK_GPL_LTO=1)"); }
    VkGraphicsPipelineCreateInfo ci = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &lci, lto ? VK_PIPELINE_CREATE_LINK_TIME_OPTIMIZATION_BIT_EXT : 0, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, layout};
    struct timespec a, b; clock_gettime(CLOCK_MONOTONIC, &a);
    if (g_gpl_link_cache < 0) { const char *e = getenv("DM_VK_GPL_LINK_CACHE"); g_gpl_link_cache = e && *e == '1'; }
    pthread_mutex_lock(&g_gpl_link_mu); VkPipeline p; VkResult r = vkCreateGraphicsPipelines(V.dev, g_gpl_link_cache || lto ? V.pcache : VK_NULL_HANDLE, 1, &ci, NULL, &p); pthread_mutex_unlock(&g_gpl_link_mu);
    clock_gettime(CLOCK_MONOTONIC, &b);
    if (r) { static int said; if (!said++) VKLOG("[RED] graphics pipeline library: linking failed (%d): pipelines are made whole instead", r); return VK_NULL_HANDLE; }
    pthread_mutex_lock(&g_gpl_mu); if (V.has_gpl_dyn) nvn_hm_put(&g_gpl_dynp, &p, (void *)1); g_gpl_n[4]++; g_gpl_ns[4] += (uint64_t)((b.tv_sec - a.tv_sec) * 1000000000ll + (b.tv_nsec - a.tv_nsec));
    uint64_t c = g_gpl_n[4], n[5], t[5]; memcpy(n, g_gpl_n, sizeof n); memcpy(t, g_gpl_ns, sizeof t); pthread_mutex_unlock(&g_gpl_mu);
    if (c == 1 || c % 500 == 0) VKLOG("graphics pipeline library: %llu pipelines linked (%.2f ms each); parts made: vertex input %llu (%.2f ms), pre-rasterization %llu (%.2f ms), fragment shader %llu (%.2f ms), output %llu (%.2f ms)",
        (unsigned long long)n[4], t[4] / 1e6 / (n[4] ? n[4] : 1), (unsigned long long)n[0], t[0] / 1e6 / (n[0] ? n[0] : 1), (unsigned long long)n[1], t[1] / 1e6 / (n[1] ? n[1] : 1),
        (unsigned long long)n[2], t[2] / 1e6 / (n[2] ? n[2] : 1), (unsigned long long)n[3], t[3] / 1e6 / (n[3] ? n[3] : 1));
    return p;
}
static VkPipeline gpl_build(const pkey *k, VkPipelineLayout layout, vkshader_t *const stg[3]) { return gpl_build_ex(k, layout, stg, 0); }
// ---- the warm-up: every shader's pipeline library part (V.has_gpl_dyn) and every compute pipeline made ahead, into the pipeline cache ----
// Per-shader parts depend on their shader alone, so each vertex shader's pre-rasterization part (with no outputs added) and each fragment shader's part (no alpha test, no
// depth or dual-source variant) can be made before the shader is first drawn. A shader loaded only for this is unloaded again (vk_shader_warm_drop), so the pass costs no
// memory; the replay's later part of the same shader is then a pipeline cache hit (about 0.05 ms) instead of a compile. Done once per bundle and driver
// (DM_ROOT/vk_gpl_warm.done), then not again. The variants (outputs added for a fragment shader's inputs the vertex shader does not write, integer texel views, the alpha
// test, other topology classes) are still made at first sight. DM_VK_GPL_WARM=0 (start-up): no warm-up; =2: again even if done.
// Before the game (vk_warm_prelaunch, front_android.c's loading screen; DM_VK_WARM_PRELAUNCH=0: not): on every core (DM_VK_WARM_THREADS, default all), nothing else runs
// then; the screen takes threads off while the chip is hot (vk_warm_cap). Its Skip, or a start without the screen, goes on in the game (vk_warm_background): at most
// DM_VK_WARM_BG_THREADS threads (default 1) at low priority on the slower cores (the game keeps the fast ones), standing aside while the replay builds or waits for a
// pipeline and working half the time. Before 2026-11-20 the warm-up only ran in the game: first-seen effects hitched until it was done (Donkey Kong Bananza: 23,666
// entries, the first 90-150 s of every launch at 94-102 C).
// The list: every bundle vertex and fragment shader and, with no DM_VK_NOPREWARM, every compute shader compute_warm makes (the same skips and cap: compute_warm_keys),
// smallest SPIR-V first so the bar moves steadily; the late ones last, in the same order: modules over DM_VK_WARM_BIG bytes (default 1 MB), shaders an earlier warm-up
// took over DM_VK_WARM_SLOW_S seconds for (default 20; DM_ROOT/vk_gpl_warm.slow, one key a line) and DM_VK_WARM_LATE's (hex keys or key prefixes, commas: a profile's
// known slow ones, Ocarina of Time's compute kernels at 100-900 s each). The screen offers Play once every other one is made (or compiling for over DM_VK_WARM_READY_S).
// Progress is kept: DM_ROOT/vk_gpl_warm.at holds the list's hash and the item below which every one is made, written right after the pipeline cache is saved (every 30 s
// before the game, every 2 min in it), so a session that ends early resumes where it was instead of starting the pass again
enum { WARM_SLOTS = 16 };
typedef struct { uint64_t key; uint32_t bytes; uint8_t kind, late; } warm_item;   // kind: 0 a vertex shader's part, 1 a fragment shader's, 2 a compute pipeline
static struct {
    warm_item *it; uint8_t *st; uint32_t n, nfront, water, from, nslow; uint64_t hash, front_bytes, from_bytes; int maxt, bgt, slow_only; int64_t t0;
    _Atomic int paused;   // the loading screen's cooling pause (vk_warm_pause): no worker takes an item
    _Atomic uint32_t next, made, failed, nfront_done; _Atomic uint64_t front_done_bytes; _Atomic int64_t last_save; _Atomic int mode, cap, run, saving, finished, inited;
    struct { _Atomic int tid; _Atomic int64_t since; _Atomic uint32_t item; } slot[WARM_SLOTS];
    pthread_mutex_t mu; char want[128], done_path[1100], at_path[1100], slow_path[1100];
} W = {.mu = PTHREAD_MUTEX_INITIALIZER};
static int g_warm_cs;   // compute pipelines are the warm-up's (compute_warm leaves them to it)
static int compute_warm_keys(uint64_t *keys, int max, int *late_from); static int compute_warm_one(uint64_t key); static int compute_warm_stage(uint64_t key, int stage); static int upscaler_kernel(uint64_t key); static int skip_listed(uint64_t key);
static int g_cw_warmup;   // compute_warm_keys is asked for the warm-up's list (the compute shaders met in play stand in for a bundle over the cap)
vkshader_t *vk_shader_warm_get(uint64_t key, int stage, int *had); void vk_shader_warm_drop(vkshader_t *s);   // gfx_vk_shader.c
static int warm_slow_cores(cpu_set_t *s) {   // the cores below the fastest one's top clock (the Odin 3: 0-5 of 0-7); 0 when all are alike
    long f[64] = {0}, top = 0; int n = 0;
    for (int c = 0; c < 64; c++) { char p[96]; snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c); FILE *fp = fopen(p, "r"); if (!fp) continue;
        if (fscanf(fp, "%ld", &f[c]) != 1) f[c] = 0; fclose(fp); if (f[c] > top) top = f[c]; }
    CPU_ZERO(s); for (int c = 0; c < 64; c++) if (f[c] && f[c] < top) { CPU_SET(c, s); n++; }
    return n;
}
static void warm_to_bg(int tid) {   // a warm thread into the background: low priority, the slower cores
    setpriority(PRIO_PROCESS, (id_t)tid, 15); cpu_set_t s; if (warm_slow_cores(&s)) sched_setaffinity(tid, sizeof s, &s);
}
static void warm_save(int wait) {   // the pipeline cache, then the progress it holds (the items below the water mark were made before the save began); wait: after one in progress
    for (int z = 0; !atomic_compare_exchange_strong(&W.saving, &z, 1); z = 0) { if (!wait) return; usleep(20000); }
    atomic_store(&W.last_save, (int64_t)tick());
    pthread_mutex_lock(&W.mu); uint32_t w = W.water; pthread_mutex_unlock(&W.mu);
    void vk_pipeline_cache_save(void); vk_pipeline_cache_save();
    if (!atomic_load(&W.finished)) { FILE *f = fopen(W.at_path, "w"); if (f) { fprintf(f, "%s|%016llx %u %u\n", W.want, (unsigned long long)W.hash, W.nslow, w); fclose(f); } }
    atomic_store(&W.saving, 0);
}
static void *warm_save_thread(void *a) { (void)a; pthread_setname_np(pthread_self(), "vk warm save"); warm_save(0); return NULL; }
// DM_VK_WARM_WHY=0 (start-up): no line per item the warm-up could not make. Otherwise each gets one (kind, key, SPIR-V size, why; at most 4,096 a session), and the
// warm-up's end line counts them by reason: Ocarina of Time's first U13 session could not make 481 items, and nothing said which or why
static struct { const char *why; _Atomic uint32_t n; } g_warm_whys[16]; static _Atomic uint32_t g_warm_why_lines;
static void warm_why(const warm_item *w, const char *why, int vr) {
    static int on = -1; if (on < 0) { const char *e = getenv("DM_VK_WARM_WHY"); on = !(e && *e == '0'); }
    if (!why) why = "unknown";
    for (int i = 0; i < 16; i++) { const char *c = __atomic_load_n(&g_warm_whys[i].why, __ATOMIC_ACQUIRE);
        if (!c) { const char *z = NULL; if (__atomic_compare_exchange_n(&g_warm_whys[i].why, &z, why, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) c = why; else c = z; }
        if (c == why || !strcmp(c, why)) { atomic_fetch_add(&g_warm_whys[i].n, 1); break; } }
    if (on && atomic_fetch_add(&g_warm_why_lines, 1) < 4096)
        VKLOG("warm-up: could not make the %s %016llx (%u bytes of SPIR-V%s): %s%s", w->kind == 2 ? "compute pipeline" : w->kind ? "fragment shader part" : "vertex shader part",
              (unsigned long long)w->key, w->bytes, w->late ? ", late" : "", why, vr ? (vr == VK_ERROR_OUT_OF_HOST_MEMORY ? " part: out of host memory" : vr == VK_ERROR_OUT_OF_DEVICE_MEMORY ? " part: out of device memory" : vr == VK_PIPELINE_COMPILE_REQUIRED ? " part: compile required" : " part: failed") : "");
}
static void warm_why_summary(void) {
    char b[1024]; int n = 0; for (int i = 0; i < 16 && n < 960; i++) { const char *c = __atomic_load_n(&g_warm_whys[i].why, __ATOMIC_ACQUIRE); if (!c) break;
        n += snprintf(b + n, sizeof b - n, "%s%u %s", n ? "; " : "", atomic_load(&g_warm_whys[i].n), c); }
    if (n) VKLOG("warm-up: the items it could not make, by reason: %s", b);
}
int fwmesh_on(void);
static int spv_entry_named(const uint32_t *w, uint32_t nw, const char *name) {   // an OpEntryPoint of that name
    size_t ln = strlen(name);
    for (uint32_t i = 5; w && i < nw;) { uint32_t n = w[i] >> 16, op = w[i] & 0xffff; if (!n || i + n > nw) return 0;
        if (op == 15 && n >= 4 && (size_t)(n - 3) * 4 > ln && !memcmp(&w[i + 3], name, ln + 1)) return 1;
        if (op == 54) return 0;   // (entry points come before the first function)
        i += n; }
    return 0;
}
// DM_VK_WARM_GFX_MB (start-up; default 256, 0: no limit): the warm-up makes no more graphics parts once the pipeline cache holds that much (its compute pipelines
// go on). Ocarina of Time's whole warm-up came to 937 MB once the save cap no longer cut it off, and the driver keeps an imported cache in memory at about 1.7 times its
// size: 1.6 GB more of the game's memory, and Android's low-memory killer took it at its load. Most of those parts were never used: play needs the variants the
// warm-up does not make (its prewarm list holds those), and with only the list's parts and the compute pipelines (~165 MB) the first-turn pans were as smooth
static _Atomic uint32_t g_warm_gfx_over, g_warm_gfx_skipped;
static int warm_gfx_budget_over(void) {
    static long mb = -1; if (mb < 0) { const char *e = getenv("DM_VK_WARM_GFX_MB");
        if (e && *e) mb = atol(e);
        else { long long pages = sysconf(_SC_PHYS_PAGES), ps = sysconf(_SC_PAGESIZE); long long gb = (pages > 0 && ps > 0) ? (pages * ps) >> 30 : 0; mb = gb >= 14 ? 768 : gb >= 10 ? 512 : 256; } }
    if (mb <= 0) return 0;
    if (atomic_load(&g_warm_gfx_over)) return 1;
    static _Atomic uint32_t n; if (atomic_fetch_add(&n, 1) % 128) return 0;   // (the size asked every 128 parts: a walk of the cache under its lock)
    size_t bytes = 0; if (!V.pcache || vkGetPipelineCacheData(V.dev, V.pcache, &bytes, NULL) != VK_SUCCESS) return 0;
    if (bytes > (size_t)mb << 20) { atomic_store(&g_warm_gfx_over, 1); VKLOG("warm-up: the pipeline cache holds %zu MB, over DM_VK_WARM_GFX_MB %ld: no more graphics parts (compute pipelines go on)", bytes >> 20, mb); return 1; }
    return 0;
}
static int warm_one(const warm_item *w) {   // 1 made, 0 could not be
    if (w->kind < 2 && warm_gfx_budget_over()) { atomic_fetch_add(&g_warm_gfx_skipped, 1); return 1; }   // (counted as done: a later warm-up does not take it up again)
    if (w->kind == 2) { t_warm_why = NULL; int ok = compute_warm_one(w->key); if (!ok) warm_why(w, t_warm_why ? t_warm_why : "the compute pipeline failed", 0); return ok; }
    if (w->kind == 6 || w->kind == 7) { t_warm_why = NULL; int ok = compute_warm_stage(w->key, w->kind); if (!ok) warm_why(w, t_warm_why ? t_warm_why : "the task/mesh compute pipeline failed", 0); return ok; }
    int had = 0; vkshader_t *s = vk_shader_warm_get(w->key, w->kind, &had);
    if (!s) { warm_why(w, "the shader did not load (not translatable here, or its load failed before: a [RED] shader line says which)", 0); return 0; }
    // The firmware mesh path's pass-through vertex shaders (entry point dm_fwmesh_vs, not main): Ocarina of Time's 481 of them all failed here at every warm-up, built
    // under "main" (Turnip answers a missing entry point with out of host memory). With the path off (DM_VK_MESH_FW, the default) they are never drawn: left out; on, made
    // under their own entry point
    if (w->kind == 0 && spv_entry_named(s->spv, s->nspv, "dm_fwmesh_vs")) {
        if (!fwmesh_on()) { if (!had) vk_shader_warm_drop(s); return 1; }
        s->fwmesh = 1; }
    pkey kw; memset(&kw, 0, sizeof kw); kw.topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST; kw.samples = 1;
    vkshader_t *stg[3] = {w->kind == 0 ? s : NULL, w->kind == 1 ? s : NULL, NULL};
    t_warm_why = NULL; t_warm_vr = 0;
    int ok = gpl_build_ex(&kw, VK_NULL_HANDLE, stg, w->kind == 0 ? 1 : 2) != VK_NULL_HANDLE;
    if (!ok) warm_why(w, t_warm_why ? t_warm_why : "the part was refused", t_warm_vr);
    if (!had) vk_shader_warm_drop(s);
    return ok;
}
static void warm_finish(void) {
    atomic_store(&W.finished, 1); warm_save(1);
    if (atomic_load(&W.made) || W.from) { FILE *f = fopen(W.done_path, "w"); if (f) { fprintf(f, "%s\n", W.want); fclose(f); } }
    remove(W.at_path); warm_why_summary();
    VKLOG("warm-up: done, %u parts and pipelines made in %.0f s (%u could not be; %u made in earlier sessions)", atomic_load(&W.made), (tick() - W.t0) / 1e9, atomic_load(&W.failed), W.from);
    if (atomic_load(&g_warm_gfx_skipped)) VKLOG("warm-up: %u graphics parts left out by DM_VK_WARM_GFX_MB (made at first sight if play needs them, then kept)", atomic_load(&g_warm_gfx_skipped));
}
static void *warm_thread(void *arg) {
    int me = (int)(intptr_t)arg; pthread_setname_np(pthread_self(), "vk warm"); atomic_store(&W.slot[me].tid, (int)gettid());
    if (atomic_load(&W.mode) == 2) warm_to_bg(0);
    else { setpriority(PRIO_PROCESS, 0, 5); if (me < W.slow_only) { cpu_set_t s; if (warm_slow_cores(&s)) sched_setaffinity(0, sizeof s, &s); } }   // (before the game: under the loading screen's threads; the first ones off the fastest cores)
    static int slow_s = -1; if (slow_s < 0) { const char *e = getenv("DM_VK_WARM_SLOW_S"); slow_s = e ? atoi(e) : 20; }
    for (;;) {
        int mode = atomic_load(&W.mode);
        if (me >= atomic_load(&W.cap)) { if (mode == 2) break; usleep(100000); continue; }   // over the cap: parked before the game (the chip is hot), gone in it
        if (mode == 1 && atomic_load(&W.paused)) { usleep(50000); continue; }   // cooling (the loading screen's)
        if (mode == 2) for (int w = 0; w < 400 && __atomic_load_n(&g_replay_waits, __ATOMIC_RELAXED) > 0; w++) usleep(5000);   // (the replay builds or waits: it goes first)
        uint32_t j = atomic_fetch_add(&W.next, 1); if (j >= W.n) break;
        const warm_item *w = &W.it[j]; int64_t a = (int64_t)tick();
        atomic_store(&W.slot[me].item, j); atomic_store(&W.slot[me].since, a);
        int ok = warm_one(w);
        int64_t b = (int64_t)tick(); atomic_store(&W.slot[me].since, 0);
        if (mode == 2) usleep(25000);   // keep background warm-up thermally cool during active play
        atomic_fetch_add(ok ? &W.made : &W.failed, 1);
        pthread_mutex_lock(&W.mu); W.st[j] = 2; while (W.water < W.n && W.st[W.water] == 2) W.water++;
        if (slow_s > 0 && b - a > (int64_t)slow_s * 1000000000ll && !w->late) {   // a slow one: late from the next warm-up on
            FILE *f = fopen(W.slow_path, "a"); if (f) { fprintf(f, "%016llx\n", (unsigned long long)w->key); fclose(f); } }
        pthread_mutex_unlock(&W.mu);
        if (b - a > 10000000000ll) VKLOG("warm-up: %s %016llx took %.0f s (%u bytes of SPIR-V)", w->kind == 7 ? "mesh pipeline" : w->kind == 6 ? "task pipeline" : w->kind == 2 ? "compute pipeline" : w->kind ? "fragment shader part" : "vertex shader part",
            (unsigned long long)w->key, (b - a) / 1e9, w->bytes);
        if (j < W.nfront) { atomic_fetch_add(&W.nfront_done, 1); atomic_fetch_add(&W.front_done_bytes, w->bytes); }
        uint32_t d = atomic_load(&W.made) + atomic_load(&W.failed);
        if (d % 2000 == 0) VKLOG("warm-up: %u of %u made this session (%u could not be), %d threads", d, W.n - W.from, atomic_load(&W.failed), atomic_load(&W.cap));
        if (b - atomic_load(&W.last_save) > (mode == 2 ? 120 : 30) * 1000000000ll) warm_save(0);
        if (mode == 2 && b > a) usleep((useconds_t)((b - a) / 1000 > 200000 ? 200000 : (b - a) / 1000));   // (in the game: half the time)
    }
    atomic_store(&W.slot[me].tid, 0);
    if (atomic_fetch_sub(&W.run, 1) == 1) { pthread_mutex_lock(&W.mu); int all = W.water >= W.n; pthread_mutex_unlock(&W.mu); if (all) warm_finish(); }
    return NULL;
}
static int warm_cmp(const void *x, const void *y) { const warm_item *a = x, *b = y; return a->late != b->late ? a->late - b->late : a->bytes != b->bytes ? (a->bytes < b->bytes ? -1 : 1) : a->key < b->key ? -1 : a->key > b->key; }
// The shaders the profile's pair lists name (DM_ROOT/shader_pairs.tsv, pso_pairs.tsv: porter puts them there; a hex vertex and pixel key a line) and those of the programs met
// in play (vk_pipelines.bin, vk_pipelines.seed.bin: the replay's records, their first three keys): sorted into *out. 0 when the port has no pair list (then the whole bundle
// is the warm-up's first tier, as before). Peanuts Native (ef89eed, MIT) prepares only these: Super Mario Odyssey's 20,740 pairs name 17,020 of its 27,985 bundle shaders
static int u64cmp(const void *a, const void *b) { uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b; return x < y ? -1 : x > y; }
static size_t warm_listed(const char *root, uint64_t **out) {
    size_t n = 0, cap = 0, npairs = 0; uint64_t *v = NULL; char p[1100];
#define LADD(k) do { if ((k) == 0) break; if (n == cap) { cap = cap ? 2 * cap : 4096; uint64_t *nv = realloc(v, cap * sizeof *v); if (!nv) { free(v); *out = NULL; return 0; } v = nv; } v[n++] = (k); } while (0)
    static const char *const lists[2] = {"shader_pairs.tsv", "pso_pairs.tsv"};
    for (int i = 0; i < 2; i++) { snprintf(p, sizeof p, "%s/%s", root, lists[i]); FILE *f = fopen(p, "r"); char l[256]; if (!f) continue;
        while (fgets(l, sizeof l, f)) { if (l[0] == '#') continue; char *e; uint64_t a = strtoull(l, &e, 16); if (e == l) continue; uint64_t b = strtoull(e, NULL, 16); LADD(a); LADD(b); npairs++; }
        fclose(f); }
    if (!npairs) { free(v); *out = NULL; return 0; }
    static const char *const recs[2] = {"vk_pipelines.bin", "vk_pipelines.seed.bin"};
    for (int i = 0; i < 2; i++) { snprintf(p, sizeof p, "%s/%s", root, recs[i]); FILE *f = fopen(p, "rb"); uint32_t h[2]; if (!f) continue;
        if (fread(h, sizeof h, 1, f) == 1 && h[0] == PIPE_MAGIC && h[1] >= 24 && h[1] < 65536) { uint8_t *r = malloc(h[1]);
            while (r && fread(r, h[1], 1, f) == 1) { uint64_t k[3]; memcpy(k, r, sizeof k); LADD(k[0]); LADD(k[1]); LADD(k[2]); } free(r); }
        fclose(f); }
#undef LADD
    qsort(v, n, sizeof *v, u64cmp); size_t m = 0; for (size_t i = 0; i < n; i++) if (!m || v[m - 1] != v[i]) v[m++] = v[i];
    *out = v; return m;
}
// The list and where the last session left it; 0 when there is nothing to make (done before, off, or no pipeline libraries)
static int warm_setup(void) {
    int z = 0; if (!atomic_compare_exchange_strong(&W.inited, &z, -1)) return 0;   // (once: -1 nothing to do, 1 running)
    const char *root = getenv("DM_ROOT"), *e = getenv("DM_VK_GPL_WARM");
    if (!root || !V.has_gpl_dyn || !vk_gpl_on() || (e && *e == '0')) return 0;
    uint32_t vk_bundle_n(void); int vk_bundle_at(uint32_t i, uint64_t *key, int *stage); uint32_t vk_bundle_spv_bytes(uint32_t i);
    uint32_t nb = vk_bundle_n(); if (!nb) return 0;
    int o = snprintf(W.want, sizeof W.want, "v2 %u ", nb); for (int i = 0; i < VK_UUID_SIZE; i++) o += snprintf(W.want + o, sizeof W.want - (size_t)o, "%02x", V.props.pipelineCacheUUID[i]);
    snprintf(W.done_path, sizeof W.done_path, "%s/vk_gpl_warm.done", root); snprintf(W.at_path, sizeof W.at_path, "%s/vk_gpl_warm.at", root); snprintf(W.slow_path, sizeof W.slow_path, "%s/vk_gpl_warm.slow", root);
    { char have[128] = ""; FILE *f = fopen(W.done_path, "r"); if (f) { if (!fgets(have, sizeof have, f)) have[0] = 0; fclose(f); } have[strcspn(have, "\n")] = 0;
      if (!strcmp(have, W.want) && !(e && *e == '2')) { VKLOG("warm-up: done before for this bundle and driver"); return 0; } }
    // where the last session left it: "<marker>|<list hash> <slow lines it ordered by> <water mark>"
    uint64_t at_hash = 0; uint32_t at_nslow = 0, at_water = 0; int at_ok = 0;
    { FILE *f = fopen(W.at_path, "r"); char l[256] = ""; if (f) { if (fgets(l, sizeof l, f)) { char *bar = strchr(l, '|'); unsigned long long h; unsigned ns, wm;
          if (bar && (size_t)(bar - l) == strlen(W.want) && !strncmp(l, W.want, (size_t)(bar - l)) && sscanf(bar + 1, "%llx %u %u", &h, &ns, &wm) == 3) { at_hash = h; at_nslow = ns; at_water = wm; at_ok = !(e && *e == '2'); } }
        fclose(f); } }
    // the slow ones (an earlier warm-up's), as many as the list being resumed was ordered by
    uint64_t *slow = NULL; uint32_t nslow = 0, cap_slow = 0;
    { FILE *f = fopen(W.slow_path, "r"); char l[64]; while (f && fgets(l, sizeof l, f) && (!at_ok || nslow < at_nslow)) { uint64_t k = strtoull(l, NULL, 16); if (!k) continue;
          if (nslow == cap_slow) { cap_slow = cap_slow ? 2 * cap_slow : 64; slow = realloc(slow, cap_slow * sizeof *slow); } slow[nslow++] = k; }
      if (f) fclose(f); }
    const char *late_e = getenv("DM_VK_WARM_LATE"), *big_e = getenv("DM_VK_WARM_BIG"); uint32_t big = big_e ? (uint32_t)strtoul(big_e, NULL, 10) : 1u << 20;
    W.it = calloc(nb, sizeof *W.it); if (!W.it) { free(slow); return 0; }
    // DM_VK_WARM_LIST=0: the whole bundle in the first tier, the pair lists aside
    uint64_t *lst = NULL; size_t nlst = 0; { const char *le = getenv("DM_VK_WARM_LIST"); if (!(le && *le == '0')) nlst = warm_listed(root, &lst); } uint32_t unlisted = 0;
    static uint64_t cks[4096]; int late_cs = 4096; g_cw_warmup = 1; int ncs = getenv("DM_VK_NOPREWARM") ? 0 : compute_warm_keys(cks, 4096, &late_cs); g_cw_warmup = 0; if (ncs < 0) ncs = 0;
    uint32_t ntm = 0;
    for (uint32_t i = 0; i < nb; i++) {
        uint64_t key; int st; if (!vk_bundle_at(i, &key, &st)) continue;
        int cs = -1;
        if (st == 5) { for (int c = 0; c < ncs; c++) if (cks[c] == key) { cs = c; break; } if (cs < 0) continue; }
        else if (st == 6 || st == 7) { if (getenv("DM_VK_NOPREWARM") || skip_listed(key) || upscaler_kernel(key)) continue; ntm++; }
        else if (st != 0 && st != 1) continue;
        warm_item *w = &W.it[W.n++]; w->key = key; w->kind = st == 5 ? 2 : (uint8_t)st; w->bytes = vk_bundle_spv_bytes(i);
        w->late = w->bytes > big || (st == 5 && cs >= late_cs);
        for (uint32_t s = 0; s < nslow && !w->late; s++) w->late = slow[s] == key;
        if (nlst && w->kind < 2 && !w->late && !bsearch(&key, lst, nlst, sizeof *lst, u64cmp)) { w->late = 1; unlisted++; }   // (not in a pair list or met in play: last)
        if (late_e && !w->late) { char hx[17]; snprintf(hx, sizeof hx, "%016llx", (unsigned long long)key);
            for (const char *q = late_e; *q && !w->late; ) { size_t l = strcspn(q, ", "); w->late = l && l <= 16 && !strncasecmp(hx, q, l); q += l; while (*q == ',' || *q == ' ') q++; } }
    }
    free(slow); free(lst); W.nslow = nslow; g_warm_cs = ncs > 0;
    if (nlst) VKLOG("warm-up: the pair lists and the programs met in play name %zu shaders; %u bundle shaders they do not name go last, in the background (DM_VK_WARM_LIST=0: all first)", nlst, unlisted);
    // smallest first, the late ones after all the others
    qsort(W.it, W.n, sizeof *W.it, warm_cmp);
    W.hash = 1469598103934665603ull; for (uint32_t i = 0; i < W.n; i++) { W.hash = (W.hash ^ W.it[i].key) * 1099511628211ull; W.hash = (W.hash ^ W.it[i].kind) * 1099511628211ull; }
    W.nfront = 0; while (W.nfront < W.n && !W.it[W.nfront].late) W.nfront++;
    for (uint32_t i = 0; i < W.nfront; i++) W.front_bytes += W.it[i].bytes;
    W.from = at_ok && at_hash == W.hash && at_water <= W.n ? at_water : 0;
    W.st = calloc(W.n ? W.n : 1, 1); if (!W.st) return 0;
    for (uint32_t i = 0; i < W.from; i++) { W.st[i] = 2; if (i < W.nfront) { W.from_bytes += W.it[i].bytes; W.nfront_done++; } }
    W.front_done_bytes = W.from_bytes; W.water = W.next = W.from;
    VKLOG("warm-up: %u items (%u vertex and fragment shader parts, %d compute, %u task/mesh pipelines), %u of them late (over %u bytes of SPIR-V, slow before, or DM_VK_WARM_LATE)%s",
        W.n, W.n - (uint32_t)ncs - ntm, ncs, ntm, W.n - W.nfront, big, W.from ? "" : "; from the start");
    if (W.from) VKLOG("warm-up: goes on at item %u of %u (an earlier session made those before it)", W.from, W.n);
    if (W.from >= W.n) { atomic_store(&W.inited, 1); W.t0 = (int64_t)tick(); warm_finish(); return 0; }
    atomic_store(&W.inited, 1); return 1;
}
static void warm_run(int mode) {
    const char *e = getenv(mode == 1 ? "DM_VK_WARM_THREADS" : "DM_VK_WARM_BG_THREADS"); long nc = sysconf(_SC_NPROCESSORS_ONLN);
    // Before the game: a thread per core, the first ones pinned to the cores below the fastest (the Odin 3: 0-5 at 3.5 GHz, not the two at 4.3 GHz), and only those
    // work at first (cap); the loading screen adds the others while the chip stays under its limit and pauses all while it is over (vk_warm_cap, vk_warm_pause).
    // DM_VK_WARM_THREADS=<n>: n threads on any core, all working from the start
    cpu_set_t sc; int nslow = mode == 1 && !(e && atoi(e) > 0) ? warm_slow_cores(&sc) : 0; W.slow_only = nslow;
    int nt = e && atoi(e) > 0 ? atoi(e) : mode == 1 ? (int)(nc > 0 ? nc : 4) : 1; if (nt > WARM_SLOTS) nt = WARM_SLOTS; int cap0 = nslow && nslow < nt ? nslow : nt;
    // DM_VK_WARM_START (default 2): how many work at first. With 6 at once the Odin 3's CPU zones read 102 C within 6 s (the first 6,000 small parts of Tomodachi
    // Life) before the screen's first reading paused them; one compile thread alone holds them at 80-84 C
    { const char *se = getenv("DM_VK_WARM_START"); int st = se && atoi(se) > 0 ? atoi(se) : 2; if (mode == 1 && !(e && atoi(e) > 0) && st < cap0) cap0 = st; }
    { const char *b = getenv("DM_VK_WARM_BG_THREADS"); W.bgt = b && atoi(b) > 0 ? atoi(b) : 1; if (W.bgt > nt) W.bgt = nt; }
    W.maxt = nt; W.t0 = (int64_t)tick(); atomic_store(&W.last_save, W.t0); atomic_store(&W.mode, mode); atomic_store(&W.cap, cap0); atomic_store(&W.run, nt);
    VKLOG("warm-up: %s, %d threads (%d working at first%s)", mode == 1 ? "before the game (the loading screen)" : "in the background of the game", nt, cap0, W.slow_only ? ", on the cores below the fastest" : "");
    for (int i = 0; i < nt; i++) { pthread_t t; pthread_attr_t a; pthread_attr_init(&a); pthread_attr_setdetachstate(&a, PTHREAD_CREATE_DETACHED);
        if (pthread_create(&t, &a, warm_thread, (void *)(intptr_t)i)) atomic_fetch_sub(&W.run, 1); pthread_attr_destroy(&a); }
}
// front_android.c, before the guest starts: 1 when a warm-up began (the loading screen shows it), 0 when there is nothing to make
int vk_warm_prelaunch(void) {
    const char *e = getenv("DM_VK_WARM_PRELAUNCH"); if (e && *e == '0') return 0;
    vk_init(); if (!warm_setup()) return 0;
    warm_run(1); return 1;
}
// the loading screen's numbers: [0] the items before the late ones made, [1] how many there are, [2] items left in all, [3] seconds left for the first [1] (estimate; -1 not
// known yet), [4] ready (every item but the late ones made, or compiling for over DM_VK_WARM_READY_S), [5] finished, [6] threads at work, [7] the late ones being compiled
void vk_warm_status(int v[8]) {
    static int ready_s = -1; if (ready_s < 0) { const char *e = getenv("DM_VK_WARM_READY_S"); ready_s = e ? atoi(e) : 15; }
    uint32_t fd = atomic_load(&W.nfront_done), nx = atomic_load(&W.next); int64_t now = (int64_t)tick(); int longf = 0, busy = 0, latef = 0;
    for (int i = 0; i < W.maxt; i++) { int64_t s = atomic_load(&W.slot[i].since); if (!s) continue; busy++; uint32_t j = atomic_load(&W.slot[i].item);
        if (j >= W.nfront) latef++; else if (now - s > (int64_t)ready_s * 1000000000ll) longf++; }
    uint32_t done = atomic_load(&W.made) + atomic_load(&W.failed) + W.from;
    v[0] = (int)fd; v[1] = (int)W.nfront; v[2] = (int)(W.n > done ? W.n - done : 0); v[5] = atomic_load(&W.finished); v[6] = busy; v[7] = latef;
    v[4] = v[5] || (nx >= W.nfront && fd + (uint32_t)longf >= W.nfront);
    uint64_t got = atomic_load(&W.front_done_bytes) - W.from_bytes, left = W.front_bytes - atomic_load(&W.front_done_bytes); double el = (now - W.t0) / 1e9;
    v[3] = el > 3 && got > 0 ? (int)(left * el / got) : fd >= W.nfront ? 0 : -1;
}
// the loading screen's temperature control: n threads at work (n <= 0: none changed); returns how many now, and the most there are in *max
int vk_warm_cap(int n, int *max) { if (max) *max = W.maxt; if (atomic_load(&W.mode) != 1 || n <= 0) return atomic_load(&W.cap); if (n > W.maxt) n = W.maxt;
    if (atomic_exchange(&W.cap, n) != n) VKLOG("warm-up: %d threads (the chip's temperature)", n); return n; }
void vk_warm_pause(int on) { if (atomic_exchange(&W.paused, on != 0) != (on != 0)) VKLOG("warm-up: %s", on ? "paused, the chip cools" : "goes on"); }
// the loading screen's Skip (or Play with late ones left): what is left goes on in the game, on fewer threads and the slower cores
void vk_warm_background(void) {
    atomic_store(&W.paused, 0);   // (no cooling pause in the game)
    if (atomic_load(&W.inited) != 1 || atomic_exchange(&W.mode, 2) == 2) return;
    atomic_store(&W.cap, W.bgt);
    for (int i = 0; i < W.maxt; i++) { int t = atomic_load(&W.slot[i].tid); if (t) warm_to_bg(t); }
    uint32_t done = atomic_load(&W.made) + atomic_load(&W.failed) + W.from;
    VKLOG("warm-up: the game starts with %u items left (%u of the first %u made); they go on in the background on %d thread%s", W.n > done ? W.n - done : 0, atomic_load(&W.nfront_done), W.nfront, W.bgt, W.bgt == 1 ? "" : "s");
    if (!atomic_load(&W.finished)) { pthread_t t; pthread_attr_t a; pthread_attr_init(&a); pthread_attr_setdetachstate(&a, PTHREAD_CREATE_DETACHED); pthread_create(&t, &a, warm_save_thread, NULL); pthread_attr_destroy(&a); }
}
static void *gpl_warm_late(void *a) {   // no loading screen (DM_VK_WARM_PRELAUNCH=0, or an app without one): in the background, after the start's own pipelines
    (void)a; pthread_setname_np(pthread_self(), "vk warm start"); sleep(10);
    if (warm_setup()) warm_run(2);
    return NULL;
}
static void gpl_warm_start(void) {
    if (atomic_load(&W.inited)) return;   // (made before the game, or nothing to make)
    const char *e = getenv("DM_VK_GPL_WARM"); if (!V.has_gpl_dyn || !vk_gpl_on() || (e && *e == '0')) return;
    pthread_t t; pthread_attr_t a; pthread_attr_init(&a); pthread_attr_setdetachstate(&a, PTHREAD_CREATE_DETACHED); pthread_create(&t, &a, gpl_warm_late, NULL); pthread_attr_destroy(&a);
}

// ---- async monolithic promotion (DM_VK_GPL_PROMOTE=1): GPL links draw immediately on first sight (zero hitch), then this single low-priority
// worker compiles the cross-stage optimized monolithic pipeline in the background and swaps it into g_pipes (keeping the old GPL handle alive).
enum { PROMO_Q = 256, PROMO_MAX = 64 };
static pkey g_promo_q[PROMO_Q];
static uint32_t g_promo_h, g_promo_t;
static int g_promo_started;
static uint64_t g_promo_done, g_promo_ns;
static pthread_mutex_t g_promo_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_promo_cv = PTHREAD_COND_INITIALIZER;
static nvn_hmap g_promo_seen = {.klen = sizeof(pkey)};

static void *promo_thread(void *arg) {
    (void)arg; pthread_setname_np(pthread_self(), "vk mono promo");
    warm_to_bg(gettid());
    for (;;) {
        pthread_mutex_lock(&g_promo_mu);
        while (g_promo_h == g_promo_t) pthread_cond_wait(&g_promo_cv, &g_promo_mu);
        pkey k = g_promo_q[g_promo_t % PROMO_Q]; g_promo_t++;
        pthread_mutex_unlock(&g_promo_mu);
        while (__atomic_load_n(&g_replay_waits, __ATOMIC_RELAXED) > 0) usleep(1000);
        vkshader_t *stg[3] = {0};
        for (int i = 0; i < 3; i++) if (k.key[i] && !(i == 1 && k.raster_discard)) stg[i] = vk_shader(k.key[i], i);
        if (!stg[0]) continue;
        VkDescriptorSetLayout dsl[VK_NSETS] = {vk_tbl_dsl()}; int nsets = 1;
        for (int i = 0; i < 3; i++) if (stg[i]) { dsl[stg[i]->set] = stg[i]->dsl; if (stg[i]->set + 1 > nsets) nsets = stg[i]->set + 1; }
        uint64_t t0 = tick();
        VkPipeline mp = build_pipeline_ex(&k, vk_pipeline_layout(dsl, nsets), stg, 1);
        uint64_t dt = tick() - t0;
        if (mp && mp != (void *)1) {
            pthread_mutex_lock(&g_pipe_mu);
            nvn_hm_put(&g_pipes, &k, mp);   // old GPL handle stays alive so in-flight CBs remain valid
            pthread_mutex_unlock(&g_pipe_mu);
            __atomic_add_fetch(&g_pipe_promo_gen, 1, __ATOMIC_RELEASE);
            g_promo_done++; g_promo_ns += dt;
            if (g_promo_done == 16 || g_promo_done == PROMO_MAX) vk_pipeline_cache_changed();
            if (g_promo_done == 1 || g_promo_done % 25 == 0)
                VKLOG("monolithic promotion: %llu hot pipelines promoted (avg %.1f ms, last %.1f ms)", (unsigned long long)g_promo_done, g_promo_ns / 1e6 / g_promo_done, dt / 1e6);
        }
        if (dt > 2000000ull) usleep(25000);
    }
    return NULL;
}
static void promo_push(const pkey *k) {
    pthread_mutex_lock(&g_promo_mu);
    if (g_promo_h < PROMO_MAX && !nvn_hm_get(&g_promo_seen, k) && g_promo_h - g_promo_t < PROMO_Q) {
        nvn_hm_put(&g_promo_seen, k, (void *)1);
        g_promo_q[g_promo_h % PROMO_Q] = *k; g_promo_h++;
        if (!g_promo_started) {
            g_promo_started = 1;
            pthread_t t; pthread_attr_t a; pthread_attr_init(&a); pthread_attr_setdetachstate(&a, PTHREAD_CREATE_DETACHED);
            pthread_create(&t, &a, promo_thread, NULL); pthread_attr_destroy(&a);
        }
        pthread_cond_signal(&g_promo_cv);
    }
    pthread_mutex_unlock(&g_promo_mu);
}

static VkPipeline build_pipeline_ex(const pkey *k, VkPipelineLayout layout, vkshader_t *const stg_in[3], int force_mono) {
    VkPipeline p; vkshader_t *stg[3] = {stg_in[0], stg_in[1], stg_in[2] ? vk_shader_gs_topo(stg_in[2], (VkPrimitiveTopology)k->topo) : NULL};
    int bs = build_begin();
    if (bs >= 0) { snprintf(g_build[bs].what, sizeof g_build[bs].what, "graphics pipeline, shaders %016llx %016llx %016llx; topology %u, polygon mode %u, samples %u, "
            "%u colour targets (formats %u %u %u %u), depth format %u; raster discard %u, fragment depth variant %u, dual source %u, transform feedback %d, logic op %u, "
            "vertex attributes %u in %u bindings, integer-texel views %#llx/%#llx %#llx/%#llx, alternative code %u",
            (unsigned long long)k->key[0], (unsigned long long)k->key[1], (unsigned long long)k->key[2], k->topo, k->mode, k->samples, k->ncol, k->cfmt[0], k->cfmt[1], k->cfmt[2], k->cfmt[3],
            k->dfmt, k->raster_discard, k->fdz, k->dual, stg[0] ? stg[0]->xfb : 0, k->logic_en ? k->logic_op : 0, k->nattr, k->nbind,
            (unsigned long long)k->um[0], (unsigned long long)k->im[0], (unsigned long long)k->um[1], (unsigned long long)k->im[1], k->alt); g_build[bs].phase = 1; }
    { if (g_gpl_gen_all < 0) { const char *e = getenv("DM_VK_GPL_GEN_ALL"); g_gpl_gen_all = e && *e == '1'; }
      unsigned n0 = t_gpl_new; VkPipeline q = force_mono ? VK_NULL_HANDLE : gpl_build(k, layout, stg); if (q) { if (g_gpl_gen_all || t_gpl_new != n0) vk_pipeline_cache_changed(); build_end(bs); __atomic_add_fetch(&g_vkst.pipes_built, 1, __ATOMIC_RELAXED); return q; } }   // (linked from parts, V.has_gpl)
    VkPipelineShaderStageCreateInfo ss[3]; uint32_t ns = 0;
    VkShaderStageFlagBits fl[3] = {VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_FRAGMENT_BIT, VK_SHADER_STAGE_GEOMETRY_BIT};
    // the outputs each stage must declare for the next (vk_shader_module): vertex → geometry or fragment, geometry → fragment
    const vkshader_t *fs = stg[1] && !k->raster_discard ? stg[1] : NULL; uint32_t xo[3] = {0};
    if (stg[0]) xo[0] = (stg[2] ? stg[2]->in_locs : fs ? fs->in_locs : 0) & ~stg[0]->out_locs;
    if (stg[2]) xo[2] = (fs ? fs->in_locs : 0) & ~stg[2]->out_locs;
    VkShaderModule observer[2]={0};
    if(k->alt==2&&!vk_shader_observer_pair(stg[0],stg[1],observer)){build_end(bs);return VK_NULL_HANDLE;}
    for (int i = 0; i < 3; i++) if (stg[i] && !(i == 1 && k->raster_discard)) ss[ns++] = (VkPipelineShaderStageCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, vk_sg_pin(fl[i], NULL), 0, fl[i], (k->alt==2&&i<2)?observer[i]:vk_shader_module(stg[i], k->um[i], k->im[i], k->alt==1 && !k->um[i] && !k->im[i] && !xo[i] ? 1u << 31 : xo[i], i == 1 ? (k->fdz ? 1 : 0) | (k->dual ? 2 : 0) | (k->atest ? 4 : 0) : 0), (i == 0 && stg[0]->fwmesh) ? "dm_fwmesh_vs" : "main", NULL};   // (pNext: DM_VK_SUBGROUP_PIN)
    // the alpha test (pkey atest): the function and reference as the variant's specialization constants
    static const VkSpecializationMapEntry at_me[2] = {{VK_ATEST_SPEC_FUNC, 0, 4}, {VK_ATEST_SPEC_REF, 4, 4}}; uint32_t at_v[2] = {k->atest, k->aref};
    VkSpecializationInfo at_si = {2, at_me, sizeof at_v, at_v};
    if (k->atest) for (uint32_t i = 0; i < ns; i++) if (ss[i].stage == VK_SHADER_STAGE_FRAGMENT_BIT) ss[i].pSpecializationInfo = &at_si;
    int flat = fs ? (int)k->flat : 0;
    if (flat & 1) {   // DM_VK_X_FLAT_VS: the fragment stage becomes flatdbg.frag
        static VkShaderModule fm; static pthread_mutex_t fm_mu = PTHREAD_MUTEX_INITIALIZER; pthread_mutex_lock(&fm_mu); if (!fm) { VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof flatdbg_frag_spv, flatdbg_frag_spv}; VKCHK(vkCreateShaderModule(V.dev, &mi, NULL, &fm)); } pthread_mutex_unlock(&fm_mu);
        for (uint32_t i = 0; i < ns; i++) if (ss[i].stage == VK_SHADER_STAGE_FRAGMENT_BIT) ss[i].module = fm;
    }
    if (flat) { static int n; if (n++ < 12) VKLOG("debugging: vertex shader %016llx with fragment %016llx: mode %d (1 magenta, 2 no depth test, 4 no blending); %u colour targets, blending %#x (target 0: src %u dst %u op %u, alpha src %u dst %u op %u, write mask %#x), depth test %u write %u func %u",
        (unsigned long long)stg[0]->key, (unsigned long long)fs->key, flat, k->ncol, k->blend_en, k->bl[0].src, k->bl[0].dst, k->bl[0].eq, k->bl[0].srca, k->bl[0].dsta, k->bl[0].eqa, k->wmask[0], k->dt, k->dw, k->df); }
    VkVertexInputAttributeDescription ad[16]; VkVertexInputBindingDescription bd[17]; VkVertexInputBindingDivisorDescriptionEXT dd[17]; uint32_t ndd = 0;
    for (uint32_t i = 0; i < k->nattr; i++) ad[i] = (VkVertexInputAttributeDescription){k->attr[i].loc, k->attr[i].binding, (VkFormat)k->attr[i].fmt, k->attr[i].off};
    for (uint32_t i = 0; i < k->nbind; i++) { bd[i] = (VkVertexInputBindingDescription){k->bind[i].binding, k->bind[i].stride, (VkVertexInputRate)k->bind[i].rate};
        if (k->bind[i].rate && k->bind[i].divisor > 1) {
            if (V.has_divisor) dd[ndd++] = (VkVertexInputBindingDivisorDescriptionEXT){k->bind[i].binding, k->bind[i].divisor};
            else VKRED_ONCE(176, "vertex stream stepping per %u instances on a device without vertexAttributeInstanceRateDivisor: read per instance", k->bind[i].divisor); } }
    VkPipelineVertexInputDivisorStateCreateInfoEXT dvs = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT, NULL, ndd, dd};
    VkPipelineVertexInputStateCreateInfo vi = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, ndd ? &dvs : NULL, 0, k->nbind, bd, k->nattr, ad};
    VkPipelineInputAssemblyStateCreateInfo ia = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, NULL, 0, (VkPrimitiveTopology)k->topo, k->restart};
    VkPipelineViewportDepthClipControlCreateInfoEXT dcc = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT, NULL, k->clip_neg1};
    VkPipelineViewportStateCreateInfo vs = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, k->clip_neg1 && V.has_depth_clip_ctl ? &dcc : NULL, 0, 1, NULL, 1, NULL};
    VkPipelineRasterizationStateCreateInfo rs = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, NULL, 0, k->depth_clamp, k->raster_discard,
        k->mode == 0 ? VK_POLYGON_MODE_POINT : k->mode == 1 ? VK_POLYGON_MODE_LINE : VK_POLYGON_MODE_FILL, k->cull, k->front ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE,
        k->bias_en, 0, 0, 0, 1.0f};
    VkPipelineMultisampleStateCreateInfo ms = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, NULL, 0, (VkSampleCountFlagBits)k->samples, 0, 0, NULL, k->a2c, 0};
    if (flat & 8) ms.alphaToCoverageEnable = 0;
    if (flat & 16) rs.depthBiasEnable = 0;
    VkStencilOpState sf = {sop(k->sfail[0]), sop(k->szpass[0]), sop(k->szfail[0]), cmpop(k->sf[0]), 0xff, 0xff, 0}, sb = {sop(k->sfail[1]), sop(k->szpass[1]), sop(k->szfail[1]), cmpop(k->sf[1]), 0xff, 0xff, 0};
    VkPipelineDepthStencilStateCreateInfo ds = {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, NULL, 0, k->dt, k->dt && k->dw, cmpop(k->df), 0, k->st, sf, sb, 0, 1};
    if (flat & 2) { ds.depthTestEnable = ds.depthWriteEnable = ds.stencilTestEnable = 0; }
    if (flat & 32) ds.depthTestEnable = ds.depthWriteEnable = 0;
    if (flat & 64) ds.stencilTestEnable = 0;
    VkPipelineColorBlendAttachmentState cba[8];
    for (uint32_t i = 0; i < k->ncol; i++) cba[i] = (VkPipelineColorBlendAttachmentState){(k->blend_en >> i) & 1, bfac(k->bl[i].src), bfac(k->bl[i].dst), bop(k->bl[i].eq),
        bfac(k->bl[i].srca), bfac(k->bl[i].dsta), bop(k->bl[i].eqa), k->wmask[i]};
    if (flat & 4) for (uint32_t i = 0; i < k->ncol; i++) { cba[i].blendEnable = 0; cba[i].colorWriteMask = 0xf; }
    VkPipelineColorBlendStateCreateInfo cb = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, NULL, 0, k->logic_en, (VkLogicOp)k->logic_op, k->ncol, cba, {0, 0, 0, 0}};
    VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_BLEND_CONSTANTS, VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
                            VK_DYNAMIC_STATE_STENCIL_WRITE_MASK, VK_DYNAMIC_STATE_STENCIL_REFERENCE, VK_DYNAMIC_STATE_DEPTH_BIAS, VK_DYNAMIC_STATE_LINE_WIDTH};
    VkPipelineDynamicStateCreateInfo dy = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, NULL, 0, sizeof dyn / sizeof *dyn, dyn};
    VkFormat cf[8]; for (uint32_t i = 0; i < k->ncol; i++) cf[i] = (VkFormat)k->cfmt[i];
    VkFormat df = (VkFormat)k->dfmt;
    int has_stencil = df == VK_FORMAT_D24_UNORM_S8_UINT || df == VK_FORMAT_D32_SFLOAT_S8_UINT || df == VK_FORMAT_S8_UINT;
    VkPipelineRenderingCreateInfo rci = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, NULL, 0, k->ncol, cf, df == VK_FORMAT_S8_UINT ? VK_FORMAT_UNDEFINED : df, has_stencil ? df : VK_FORMAT_UNDEFINED};
    VkRenderPass prp = rp_on() && !noatt_dyn(k->ncol, k->dfmt) ? rp_compat(k->ncol, k->cfmt, k->dfmt, k->samples) : VK_NULL_HANDLE;   // with render passes, pipelines are made against a compatible one (noatt_dyn: none)
    if (!prp && !V.has_dynrender) { build_end(bs); return (VkPipeline)1; }   // no compatible render pass and no dynamic rendering: no valid pipeline (pass_commit skips such passes)
    VkGraphicsPipelineCreateInfo ci = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, prp ? NULL : &rci, 0, ns, ss, &vi, &ia, NULL, &vs, &rs, &ms, &ds, &cb, &dy, layout, prp, 0, VK_NULL_HANDLE, -1};
    if (bs >= 0) g_build[bs].phase = 2;
    VkResult r = vkCreateGraphicsPipelines(V.dev, V.pcache, 1, &ci, NULL, &p);
    if (V.has_pstats && !r) VKLOG("pstats %p is graphics vs %016llx fs %016llx gs %016llx", (void *)p, (unsigned long long)k->key[0], (unsigned long long)k->key[1], (unsigned long long)k->key[2]);
    vk_pipeline_cache_changed();
    build_end(bs);
    static uint64_t n; uint64_t c = __atomic_add_fetch(&n, 1, __ATOMIC_RELAXED);
    if (r) { LOG("[RED] [vk] graphics pipeline failed (%d): shaders %016llx %016llx %016llx", r, (unsigned long long)k->key[0], (unsigned long long)k->key[1], (unsigned long long)k->key[2]); p = (VkPipeline)1; }
    else if (c % 200 == 0) VKLOG("%llu graphics pipelines", (unsigned long long)c);
    __atomic_add_fetch(&g_vkst.pipes_built, 1, __ATOMIC_RELAXED);
    return p;   // (VkPipeline)1 = failed
}

// ---------------- descriptors ----------------
static uint64_t c2_handle(int st, int off) {   // the driver's handle table c2, as dmsh_build.py lays it out
    if (off >= 0x20 && off < 0x120) return S.tex[st][(off - 0x20) / 8];
    if (off >= 0x120 && off < 0x160) return S.img[st][(off - 0x120) / 8];
    if (off >= 0x168 && off < 0x568) return S.tex[st][128 + (off - 0x168) / 8];
    if (off >= 0x568 && off < 0x968) return S.samp[st][(off - 0x568) / 8];
    return 0;
}
static uint32_t ubo_word(int st, int reg, int off) {
    const p_bind_buf *u = reg >= 0 && reg < 16 ? &S.ubo[st][reg] : NULL; uint32_t v = 0;
    if (u && u->addr && off >= 0 && (uint64_t)off + 4 <= (u->size ? u->size : 4) && vk_pool_peek(u->addr + off, 4)) vk_ubd_read(u->addr + off, 4, (uint8_t *)&v);   // with the deferred updates
    return v;
}
// The texture and sampler pools the replayed command buffer last bound, as bases in the host's tables (hle_nvn.c dpool_base; 0 for the first pool of each kind). Handles that bind
// calls pass were rebased when recorded (hle_nvn.c bind_handles); handles the replay reads from the game's own memory (bindless: a uniform buffer word) are rebased here. DARK SOULS:
// REMASTERED binds one of 12 sampler pools and reads its scene's texture handles from its uniform buffers: every texture took the sampler of the same ID in the first pool, and its
// tiled walls and floors (texture coordinates of -3.5 and so on) were clamped into streaks
static int g_pool_tex_base, g_pool_samp_base;
int nvn_dpool_base(const void *pool, int tex);
static uint64_t mem_handle(uint64_t h) {
    uint64_t tid = h & 0xfffff, sid = h >> 20 & 0xfff;
    if (tid) tid += (uint64_t)g_pool_tex_base;
    if (sid) sid += (uint64_t)g_pool_samp_base;
    return tid | sid << 20;
}
static uint32_t g_dispatch[3], g_draw_binst;
typedef struct { VkBuffer b; VkDeviceSize off, len; } mesh_buf;   // a buffer range of the mesh emulation (mesh_draw)
static struct { mesh_buf ctl, taskout, launch, vtx, idx; } g_mesh;   // what stage_set binds to the RK_MESH_* bindings of the kernel being set up (mesh_draw)
#include "gfx_vk_gs_claim_runtime.h"
static struct { uint32_t count, instances; int prim, indirect; } g_claim_draw;
static VkDescriptorBufferInfo g_draw_claim;
// Fresh host-coherent ranges are disjoint for every draw and live until the owning submission slot completes.
// They are never cleared/reused while an earlier command-buffer part can execute; no pass cut or GPU clear is needed.
static void gs_claim_prepare(const vkshader_t *s) {
    g_draw_claim = (VkDescriptorBufferInfo){0};
    if (!s || !s->gs_claim_invocations) return;
    g_draw_claim = (VkDescriptorBufferInfo){vk_zero_buffer(), 0, 4}; // enabled=0: unsupported draws preserve their original shader behavior
    static uint64_t epoch, used; static int bucketed;
    if (epoch != g_set_epoch) { epoch = g_set_epoch; used = 0;
        const char *e = getenv("DM_VK_GS_CLAIM_BUCKET"); bucketed = !(e && !atoi(e)); } // live per submission;0 restores exact ranges for A/B

    uint64_t alignment = V.props.limits.minStorageBufferOffsetAlignment; if (alignment < 4) alignment = 4;
    int reason; uint64_t n = gs_claim_size(g_claim_draw.count, g_claim_draw.instances, s->gs_claim_invocations,
        g_claim_draw.prim, g_claim_draw.indirect, alignment, GS_CLAIM_BUDGET - used, V.props.limits.maxStorageBufferRange, &reason);
    if (!n) {
        static unsigned seen;
        if (reason > GS_CLAIM_EMPTY && !(seen & (1u << reason))) { seen |= 1u << reason;
            static const char *const why[] = {"", "empty draw", "GPU/indirect draw count", "multiple instances", "unproven topology", "claim slot bound", "storage range limit", "submission scratch budget"};
            VKLOG("[RED] geometry side-effect claims disabled: %s (shader %016llx, count %u, instances %u, primitive %d); original shader behavior retained",
                why[reason], (unsigned long long)s->key, g_claim_draw.count, g_claim_draw.instances, g_claim_draw.prim); }
        return;
    }
    // Padding only helps when the claim offset is dynamic: static descriptors still
    // differ by offset. Layouts are immutable, so cache this per shader transition.
    static const vkshader_t *layout_shader; static int dynamic_claim;
    if (layout_shader != s) { layout_shader = s; dynamic_claim = 0;
        for (int i = 0; i < s->nbind; i++) if (s->b[i].kind == RK_GS_CLAIM && s->dyn[i] == 2) { dynamic_claim = 1; break; } }
    n = gs_claim_range(n, alignment, GS_CLAIM_BUDGET - used, V.props.limits.maxStorageBufferRange, bucketed && dynamic_claim);
    uint32_t *p = vk_scratch(n, alignment, &g_draw_claim.buffer, &g_draw_claim.offset);
    memset(p, 0, (size_t)n); p[0] = 1; g_draw_claim.range = n; used += n + alignment - 1;
}

#define SB_ALIGN 256   // storage buffers are bound from this boundary below their address (dm/android/tools/shader_vk.py SB_ALIGN, which the shaders were translated for)
int dm_sdk_ounce(void);   // loader.c: the game's sdk is built for the Switch 2 (NVN2)
static void drv_segment(int st, int bank, uint8_t *d, int dyn) {
    memset(d, 0, 0x1000);
    if (bank == 0) {
        int base = st == 0 ? DMSH_C0_SSBO_VS : st == 5 ? DMSH_C0_SSBO_CS : st == 1 ? DMSH_C0_SSBO_PS : st == 2 ? DMSH_C0_SSBO_GS : st == 3 ? DMSH_C0_SSBO_TS : st == 4 ? DMSH_C0_SSBO_MS : -1;   // 3 / 4: NVN2's task and mesh stages (mesh_draw)   // (the geometry stage's table was left out before: a geometry shader reading its storage buffer addresses from c0 read 0)
        if (base >= 0) for (int r = 0; r < 16; r++) { uint64_t a = S.ssbo[st][r].addr; uint32_t n = (uint32_t)S.ssbo[st][r].size; memcpy(d + base + 16 * r, &a, 8); memcpy(d + base + 16 * r + 8, &n, 4); }
        if (st != 5) { const float mp = 2047.0f; memcpy(d + 0x610, &mp, 4); memcpy(d + 0x644, &g_draw_binst, 4); }
        else { memcpy(d + 0x200, g_dispatch, 12); if (dm_sdk_ounce()) memcpy(d + 4, g_dispatch, 12);   // NVN2 compute reads the workgroup counts at +4 (DMSH_C0_DISPATCH_NVN2), below its per-shader layout
               for (int r = 0; r < 16; r++) { uint64_t a = S.ubo[5][r].addr; uint32_t n = (uint32_t)S.ubo[5][r].size; memcpy(d + 0x210 + 16 * r, &a, 8); memcpy(d + 0x210 + 16 * r + 8, &n, 4); } }
    } else if (bank == 24) {   // NVN2 push constants (DMSH_PUSH_BANK): the graphics stages' block, or compute's (OP_PUSH_CONST)
        memcpy(d, S.push[st == 5], sizeof S.push[0]);
    } else if (!dyn) {
        for (int off = 0x20; off < 0x968; off += 8) { uint64_t h = c2_handle(st, off); memcpy(d + off, &h, 8); }
    } else {
        // Slot-index handles only for profiles declaring tex_dyn_slots.
        for (int r = 0; r < 8; r++) { uint32_t h = (uint32_t)S.img[st][r]; memcpy(d + 0x120 + 8*r, &h, 4); }
        for (int r = 0; r < 32; r++) { uint64_t h = S.tex[st][r]; uint32_t v = h ? (uint32_t)r | ((h >> 20) ? (uint32_t)r << 20 : 0) : 0; memcpy(d + 0x20 + 8*r, &v, 4); }
        for (int r = 0; r < 128; r++) {
            uint32_t v = S.tex[st][128+r] ? (uint32_t)r : 0; memcpy(d + 0x168 + 8*r, &v, 4);
            v = S.samp[st][r] ? (uint32_t)r << 20 : 0; memcpy(d + 0x568 + 8*r, &v, 4);
        }
    }
}
// vk_samp_by_id without the registry lock while no sampler ID was registered with other parameters (g_samp_gen): a 32-slot texture array took the lock
// per slot, a lock the game thread takes for every texture it registers (DM_NVN_ASYNC). VkSamplers are never destroyed, so a kept handle stays valid
extern uint64_t g_samp_gen;
static VkSampler samp_cached(int sid) {
    enum { SC = 1024 }; static struct { uint64_t gen, job; int sid; VkSampler s; } c[SC]; unsigned k = (unsigned)sid % SC;
    uint64_t nvn_replaying_job(void);
    // Legacy asynchronous jobs retain sampler snapshots too. A newer global
    // generation may already exist while an older job resolves its old version.
    // Cache by every replay job, not just the logical scheduler's jobs.
    uint64_t job = nvn_replaying_job();
    uint64_t g = __atomic_load_n(&g_samp_gen, __ATOMIC_ACQUIRE);   // read before the lookup: a registration racing it leaves the entry outdated, never wrong and current
    if (c[k].gen == g && c[k].job == job && c[k].sid == sid) return c[k].s;
    VkSampler s = vk_samp_by_id(sid); c[k].gen = g; c[k].job = job; c[k].sid = sid; c[k].s = s; return s;
}
// A recorded sampler can reference an older registry version. Resolve that
// exact version once per submission, including its integer-view twin. Keep
// failures retryable and invalidate on registration (legacy history can roll).
static VkSampler samp_snapshot_cached(int sid, uint64_t seq, int nearest) {
    enum { SNAP_N = 1024 };
    static struct { uint64_t epoch, gen, seq; int sid, nearest; VkSampler s; } cache[SNAP_N];
    unsigned k = ((unsigned)sid * 2u + (unsigned)nearest) % SNAP_N;
    __typeof__(&cache[0]) c = &cache[k];
    uint64_t gen = __atomic_load_n(&g_samp_gen, __ATOMIC_ACQUIRE);
    if (c->epoch == g_set_epoch && c->gen == gen && c->seq == seq &&
        c->sid == sid && c->nearest == nearest)
        return c->s;
    VkSampler vk_samp_at(int sid, uint64_t seq, int nearest);
    VkSampler s = vk_samp_at(sid, seq, nearest);
    if (s) *c = (__typeof__(*c)){g_set_epoch, gen, seq, sid, nearest, s};
    return s;
}
// Separate dynamic sampler arrays are explicit slot bindings too: their recorded
// sequence takes precedence over the job's implicit/bindless sampler cutoff.
static VkSampler samp_dynamic_slot(int st, int slot, int dynslots) {
    if (!dynslots) return VK_NULL_HANDLE;
    int sid = (int)(S.samp[st][slot] >> 20);
    uint64_t seq = S.samp_sseq[st][slot];
    if (!sid) { sid = (int)(S.tex[st][slot] >> 20); seq = S.tex_sseq[st][slot]; }
    if (!sid) return VK_NULL_HANDLE;
    if (nvn_logical_queues_on() && g_samp_snap) {
        return seq ? samp_snapshot_cached(sid, seq, 0) : VK_NULL_HANDLE;
    }
    return vk_samp_by_id(sid);
}
static uint64_t g_tex_sseq;   // stage_set: the bind count of the texture slot being collected (0 for handles read from memory)
static VkSampler samp_for(int st, const dmsv_bind *b, uint64_t texh, int nearest) {   // nearest: its unfiltered twin (integer views)
    int sid = 0; uint64_t seq = 0;
    switch (b->samp) {
    case RS_TEX: sid = (int)(texh >> 20); seq = g_tex_sseq; break;
    case RS_SLOT: sid = b->samp_arg >= 0 && b->samp_arg < 128 ? (int)(S.samp[st][b->samp_arg] >> 20) : 0; seq = sid ? S.samp_sseq[st][b->samp_arg] : 0; break;
    case RS_ID: sid = b->samp_arg; break;
    case RS_UBO: sid = (int)(mem_handle(ubo_word(st, b->samp_arg & 0xff, b->samp_arg >> 8) & ~0xfffffull) >> 20); break;
    default: break;
    }
    VkSampler vk_samp_by_id_nearest(int sid); uint64_t mtl_samp_seq(void);
    if (!g_samp_snap || seq >= mtl_samp_seq()) seq = 0;   // no registration since the bind: the newest (the cached lookups)
    VkSampler s = !sid ? VK_NULL_HANDLE : seq ? samp_snapshot_cached(sid, seq, nearest) : nearest ? vk_samp_by_id_nearest(sid) : samp_cached(sid);
    static int nsl; if (g_tracing || g_cs_buffer_collect || (g_fs_buffer_collect && st == 1) || (g_x_logfs && S.sh[1] && S.sh[1]->key == g_x_logfs && nsl++ < 60)) { char d[256]; void vk_samp_describe_at(int sid, uint64_t seq, char *out, size_t n); vk_samp_describe_at(sid, seq, d, sizeof d); VKLOG("  %sbinding %d: %s (texture handle %#llx, present %llu, pass %d, thread %d)", (g_tracing || g_cs_buffer_collect) ? "" : g_fs_buffer_collect && st == 1 ? "graphics " : "logfs ", b->binding, d, (unsigned long long)texh, (unsigned long long)g_tex_frame, g_sub_pass - 1, (int)gettid()); }
    return s ? s : vk_dummy_sampler();
}
// texture views by ID within a submission: a draw's texture arrays (32 slots) looked every slot up again, each through the registry's and the view table's
// locks (NEO: about 2 ms a frame). An entry holds while no texture ID is registered again and no view is dropped (g_tex_gen)
enum { TVC = 4096 };
static struct { uint64_t epoch, gen; int tid, dim, arr, num, storage, sc; VkImageView v; vkimg_t *im; } g_tvc[TVC];   // sc: the integer class of a storage view (img_fmt_cls)
// what a view's texels are, as gfx_vk_shader.c's integer-texel variants need it: 0 float, 1 uint (unsigned integer formats, a stencil), 2 int
static int view_num(const tex_t *t, const view_t *v) {
    const vkfmt_t *f = vk_fmt(v && v->set_format ? v->format : t->d.format); if (!f) return 0;
    if (f->depth || f->stencil) return f->stencil && (!f->depth || t->stencil || (v && v->set_dsmode && v->dsmode == 1));   // vk_tex_view's aspect
    return f->is_int ? (f->is_sint ? 2 : 1) : 0;
}
// the integer class a storage image binding's shader declares, from the SPIR-V image format the translator recorded (dmsv_bind.fmt, shader_vk.py): 1 uint, 2 sint,
// 0 float or none declared (the format 0, Unknown, is left alone)
static int img_fmt_cls(uint8_t f) {
    switch (f) {
    case 30: case 31: case 32: case 33: case 34: case 35: case 36: case 37: case 38: case 39: case 40: return 1;   // Rgba32ui .. R64ui
    case 21: case 22: case 23: case 24: case 25: case 26: case 27: case 28: case 29: case 41: return 2;           // Rgba32i .. R8i, R64i
    }
    return 0;
}
static uint64_t g_num_um, g_num_im;   // stage_set: bindings of the stage being built that got uint / int views (bit = reflection index)
extern uint64_t g_tex_gen;
// The exact sampled/storage views resolved by stage_set, for one traced native dispatch. Readback copies retain native bytes:
// the log records requested view format too, so a reinterpretation is never silently described as a conversion.
enum { CS_TRACE_IMAGES = 8, CS_TRACE_COPIES = 16 };
typedef struct { vkimg_t *im; uint32_t binding, level, layer, w, h, depth, bpp; VkFormat view_format; int storage, raw, graphics; uint64_t bytes; } cs_trace_image;
static cs_trace_image g_cs_images[CS_TRACE_IMAGES]; static unsigned g_cs_images_n, g_cs_images_copies;
static uint32_t cs_trace_bpp(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R8_UNORM: return 1;
    case VK_FORMAT_R8G8_UNORM: case VK_FORMAT_R16_SFLOAT: return 2;
    case VK_FORMAT_R16G16B16A16_SFLOAT: return 8;
    case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_R8G8B8A8_SRGB: case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32: case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32: case VK_FORMAT_A2B10G10R10_UNORM_PACK32: case VK_FORMAT_R16G16_SFLOAT: return 4;
    default: return 0;
    }
}
// Bound each native copy before multiplication; even UINT32_MAX extents cannot overflow.
static uint64_t cs_trace_image_bytes(uint32_t w, uint32_t h, uint32_t depth, uint32_t bpp) {
    uint64_t n = w, cap = 128u << 20;
    if (!w || !h || !depth || !bpp || n > cap / h) return 0;
    n *= h; if (n > cap / depth) return 0;
    n *= depth; if (n > cap / bpp) return 0;
    return n * bpp;
}
static void cs_trace_image_note(const dmsv_bind *b, const VkDescriptorImageInfo *ii, vkimg_t *im, const tex_t *t, const view_t *v, int storage) {
    if ((!g_cs_trace_collect && !g_fs_image_collect) || !ii->imageView || !im) return;
    int graphics = g_fs_image_collect;
    unsigned *used_copies = graphics ? &g_fs_image_copies : &g_cs_trace_copies;
    uint64_t *used_bytes = graphics ? &g_fs_image_bytes : &g_cs_trace_bytes;
    unsigned copy_limit = graphics ? 2 : CS_TRACE_COPIES;
    uint64_t byte_limit = graphics ? (32u << 20) : (256u << 20);
    unsigned pd_limit = g_pd_draw_mode ? PD_DRAW_MAX : PD_MAX;
    const char *why = NULL; unsigned copies = storage ? 2 : 1; uint32_t level = v && v->set_levels ? v->base_level : 0, layer = v && v->set_layers ? v->min_layer : 0;
    uint32_t bpp = cs_trace_bpp(im->fmt), w = 0, h = 0, depth = 1; int volume = im->vtype == VK_IMAGE_VIEW_TYPE_3D;
    if (g_pd_state != 1) why = "PASSDUMP is not capturing";
    else if (im->aspect != VK_IMAGE_ASPECT_COLOR_BIT || im->samples != 1 ||
        (!volume && (im->d != 1 || (im->vtype != VK_IMAGE_VIEW_TYPE_2D && im->vtype != VK_IMAGE_VIEW_TYPE_2D_ARRAY))))
        why = "requires single-sample 2D/3D colour image";
    else if (!(im->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT)) why = "no transfer-source usage";
    else if (level >= im->levels || level >= 32 || layer >= im->layers || !im->w || !im->h || !im->d) why = "invalid selected mip/layer/extent";
    else if (volume && (layer || im->layers != 1 || (v && v->set_layers && v->nlayers != 1) ||
        (v && v->set_target && v->target != NVN_TEXTURE_TARGET_3D))) why = "3D capture requires the complete selected mip volume";
    else if (!volume && (b->flags & 1) && (!v || !v->set_layers || v->nlayers != 1)) why = "multi-layer image view";
    else if (!bpp) why = "native format is not supported by pass dump";
    if (!why) { w = im->w >> level; h = im->h >> level; if (!w) w = 1; if (!h) h = 1;
        if (volume) { depth = im->d >> level; if (!depth) depth = 1; }
        for (unsigned i = 0; i < g_cs_images_n; i++) if (g_cs_images[i].im == im && g_cs_images[i].level == level && g_cs_images[i].layer == layer && g_cs_images[i].storage == storage && g_cs_images[i].graphics == graphics) return;
        uint64_t bytes = cs_trace_image_bytes(w, h, depth, bpp);
        if (g_cs_images_n >= CS_TRACE_IMAGES || *used_copies + copies > copy_limit || g_npd + g_cs_images_copies + copies > pd_limit ||
            !bytes || (graphics && bytes > (16u << 20)) || copies * bytes > byte_limit || *used_bytes > byte_limit - copies * bytes)
            why = graphics ? "two-copy/32 MiB graphics image budget" : "capture count/256 MiB budget";
        else { const vkfmt_t *f = vk_fmt(v && v->set_format ? v->format : t->d.format);
            g_cs_images[g_cs_images_n++] = (cs_trace_image){.im=im, .binding=b->binding, .level=level, .layer=layer,
                .w=w, .h=h, .depth=depth, .bpp=bpp, .view_format=f ? f->vk : im->fmt, .storage=storage,
                .raw=graphics || volume || im->fmt == VK_FORMAT_R8G8_UNORM, .graphics=graphics, .bytes=bytes};
            *used_copies += copies; g_cs_images_copies += copies; *used_bytes += copies * bytes; }
    }
    if (why) VKLOG("%s trace image binding %u not captured: %s", graphics ? "graphics" : "compute", b->binding, why);
}
static void cs_trace_images_copy(VkCommandBuffer cb, uint64_t key, int after) {
    for (unsigned i = 0; i < g_cs_images_n && g_pd_state == 1 && g_npd < (g_pd_draw_mode ? PD_DRAW_MAX : PD_MAX); i++) {
        const cs_trace_image *im = &g_cs_images[i]; if (after && !im->storage) continue; pdump_t d = {0}; VkResult r;
        d.w = im->w; d.h = im->h; d.depth = im->depth; d.f = im->im->fmt; d.pass = im->graphics ? -3000 - g_draw_i : -2000 - (int)(2 * g_cs_trace_seen + (unsigned)after); d.present = g_tex_frame;
        d.raw_bytes = im->raw ? im->bytes : 0; d.key = key; d.binding = im->binding; d.dispatch = im->graphics ? (uint32_t)g_draw_i : g_cs_trace_seen;
        d.level = im->level; d.layer = im->layer; d.view_format = im->view_format; d.storage = im->storage; d.after = after;
        d.frame = vk_frame_current(); d.fence = mtl_last_fence() + 1;
        VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, im->bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, NULL};
        if ((r = vkCreateBuffer(V.dev, &bi, NULL, &d.b))) goto fail;
        VkMemoryRequirements req; vkGetBufferMemoryRequirements(V.dev, d.b, &req);
        uint32_t type = vk_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0);
        if (type == UINT32_MAX) type = vk_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
        if (type == UINT32_MAX) { r = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, req.size, type};
        if ((r = vkAllocateMemory(V.dev, &ai, NULL, &d.m)) || (r = vkBindBufferMemory(V.dev, d.b, d.m, 0)) ||
            (r = vkMapMemory(V.dev, d.m, 0, VK_WHOLE_SIZE, 0, &d.p))) goto fail;
        vk_img_barrier_all(cb);
        VkBufferImageCopy copy = {0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, im->level, im->layer, 1}, {0, 0, 0}, {d.w, d.h, d.depth}};
        vkCmdCopyImageToBuffer(cb, im->im->img, VK_IMAGE_LAYOUT_GENERAL, d.b, 1, &copy);
        VkMemoryBarrier host = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host, 0, NULL, 0, NULL);
        vk_img_barrier_all(cb);
        g_pd[g_npd] = d;
        VKLOG("%s trace dump %02d: key %016llx dispatch/draw %u %s %s binding %u image %p mip %u layer %u %ux%ux%u native/view format %d/%d bytes %llu present %llu frame %llu fence %llu after graphics pass %d%s",
            im->graphics ? "graphics" : "compute", g_npd++, (unsigned long long)key, d.dispatch, after ? "after" : "before", im->storage ? "storage" : "sampled", im->binding, (void *)im->im->img,
            im->level, im->layer, d.w, d.h, d.depth, d.f, im->view_format, (unsigned long long)im->bytes,
            (unsigned long long)d.present, (unsigned long long)d.frame, (unsigned long long)d.fence, g_sub_pass - 1, im->raw ? " native-raw" : "");
        continue;
fail:
        if (d.b) vkDestroyBuffer(V.dev, d.b, NULL);
        if (d.m) vkFreeMemory(V.dev, d.m, NULL);
        VKLOG("compute trace: image readback allocation failed (%d)", r);
    }
}
// Exact GPU buffer snapshots for selected native compute dispatches. Pool/scratch buffers
// have TRANSFER_SRC usage; immutable C1/support allocations do not and are never copied here.
// DM_VK_TRACE_CS_BUFFERS=1: storage before+after, uniform/driver before. At most 64 x 64 KiB.
enum { CS_BUFFER_BINDINGS = 64, CS_BUFFER_DUMPS = 64, CS_BUFFER_BYTES = 65536 };
typedef struct { VkDescriptorBufferInfo source; uint32_t binding; int kind, reg, storage, stage, graphics; uint64_t guest, shader; VkDeviceSize descriptor_offset, descriptor_range, window_offset; uint32_t bytes; } cs_trace_buffer;
typedef struct { VkBuffer b; VkDeviceMemory m; void *p; uint64_t fence, key, present, frame, id; uint32_t dispatch, binding, bytes; int after, kind, reg, stage, graphics, pass, draw; uint64_t guest, shader; VkDeviceSize source_offset, source_range, descriptor_offset, window_offset; } cs_buffer_dump;
static cs_trace_buffer g_cs_buffers[CS_BUFFER_BINDINGS]; static unsigned g_cs_buffers_n, g_cs_buffers_reserved;
static cs_buffer_dump g_cs_buffer_dump[CS_BUFFER_DUMPS]; static uint64_t g_cs_buffer_id;
static uint64_t g_trace_sbuf_guest; // resolved by sbuf_desc itself; diagnostics never peek guest memory
static void cs_trace_buffer_note_one(int st, uint64_t shader, const dmsv_bind *b,
        const VkDescriptorBufferInfo *source, int graphics, int storage, uint64_t guest,
        VkDeviceSize descriptor_offset, VkDeviceSize descriptor_range, VkDeviceSize window_offset) {
    unsigned *budget = graphics ? &g_fs_buffer_copies : &g_cs_buffer_copies;
    const char *why = NULL; unsigned copies = storage && !graphics ? 2 : 1, active = 0;
    uint64_t active_bytes = 0, pending_bytes = 0;
    uint32_t cap = graphics && storage ? g_fs_buffer_sbuf_max : CS_BUFFER_BYTES;
    uint32_t bytes = (uint32_t)(source->range < cap ? source->range : cap);
    for (unsigned i = 0; i < CS_BUFFER_DUMPS; i++) if (g_cs_buffer_dump[i].b) {
        active++; if (graphics && g_cs_buffer_dump[i].graphics) active_bytes += g_cs_buffer_dump[i].bytes;
    }
    if (graphics) for (unsigned i = 0; i < g_cs_buffers_n; i++) if (g_cs_buffers[i].graphics) pending_bytes += g_cs_buffers[i].bytes;
    if (!source->buffer || source->buffer == vk_zero_buffer()) why = "unbound/static zero buffer has no transfer-source usage";
    else if (!source->range || source->range == VK_WHOLE_SIZE || source->offset % 4 || source->range % 4 ||
             source->offset > UINT64_MAX - source->range) why = "requires finite, 4-byte aligned descriptor range";
    else if (g_cs_buffers_n >= CS_BUFFER_BINDINGS || *budget + copies > CS_BUFFER_DUMPS ||
             active + g_cs_buffers_reserved + copies > CS_BUFFER_DUMPS) why = "64-readback budget";
    else if (graphics && (g_fs_buffer_bytes > FS_BUFFER_BYTE_BUDGET || bytes > FS_BUFFER_BYTE_BUDGET - g_fs_buffer_bytes ||
             active_bytes + pending_bytes > FS_BUFFER_BYTE_BUDGET ||
             bytes > FS_BUFFER_BYTE_BUDGET - active_bytes - pending_bytes)) why = "48 MiB graphics readback budget";
    if (why) { VKLOG("%s buffer stage %d binding %u not captured: %s", graphics ? "graphics" : "compute", st, b->binding, why); return; }
    g_cs_buffers[g_cs_buffers_n++] = (cs_trace_buffer){*source, b->binding, b->kind, b->reg, storage, st, graphics, guest, shader,
        descriptor_offset, descriptor_range, window_offset, bytes};
    if (graphics) g_fs_buffer_bytes += bytes;
    *budget += copies; g_cs_buffers_reserved += copies;
}
static void cs_trace_buffer_note(int st, uint64_t shader, const dmsv_bind *b, const VkDescriptorBufferInfo *source) {
    int graphics = st >= 0 && st < 3 && g_fs_buffer_collect;
    if (!graphics && !(st == 5 && g_cs_buffer_collect)) return;
    int storage = b->kind == RK_SBUF || b->kind == RK_SBUF_UBO;
    if (!storage && b->kind != RK_CBUF && b->kind != RK_DRV) return;
    uint64_t guest = 0;
    if (b->kind == RK_SBUF && b->reg >= 0 && b->reg < 16) guest = S.ssbo[st][b->reg].addr;
    if (b->kind == RK_SBUF_UBO) guest = g_trace_sbuf_guest;
    if (b->kind == RK_CBUF && b->reg >= 0 && b->reg < 16) guest = S.ubo[st][b->reg].addr;
    VkDeviceSize prefix = storage ? guest % SB_ALIGN : 0;
    // Full default capture begins at the actual descriptor base (including its alignment prefix).
    cs_trace_buffer_note_one(st, shader, b, source, graphics, storage, guest - prefix,
        source->offset, source->range, 0);
    if (!graphics || !storage || source->range == VK_WHOLE_SIZE) return;
    for (unsigned i = 0; i < g_fs_buffer_windows_n; i++) {
        const fs_buffer_window *w = &g_fs_buffer_windows[i];
        if (w->stage != (unsigned)st || w->reg != (unsigned)b->reg) continue;
        if (prefix > source->range || w->offset > source->range - prefix ||
            w->bytes > source->range - prefix - w->offset || source->offset > UINT64_MAX - prefix - w->offset ||
            guest > UINT64_MAX - w->offset) {
            VKLOG("graphics buffer stage %d reg %d window %#llx+%#llx outside descriptor range %#llx", st, b->reg,
                (unsigned long long)w->offset, (unsigned long long)w->bytes, (unsigned long long)source->range); continue;
        }
        VkDescriptorBufferInfo sub = {source->buffer, source->offset + prefix + w->offset, w->bytes};
        cs_trace_buffer_note_one(st, shader, b, &sub, 1, storage, guest + w->offset,
            source->offset, source->range, prefix + w->offset);
    }
}
static void cs_trace_buffers_copy(VkCommandBuffer cb, uint64_t key, int after) {
    for (unsigned i = 0; i < g_cs_buffers_n; i++) {
        const cs_trace_buffer *s = &g_cs_buffers[i]; if (after && (!s->storage || s->graphics)) continue;
        unsigned slot = 0; while (slot < CS_BUFFER_DUMPS && g_cs_buffer_dump[slot].b) slot++;
        if (slot == CS_BUFFER_DUMPS) { VKLOG("compute buffer capture has no free completion slot"); return; }
        cs_buffer_dump d = {0}; VkResult r;
        d.key = key; d.present = g_tex_frame; d.frame = vk_frame_current(); d.dispatch = g_cs_trace_seen; d.binding = s->binding;
        d.kind = s->kind; d.reg = s->reg; d.guest = s->guest; d.after = after;
        d.stage = s->stage; d.graphics = s->graphics; d.shader = s->shader;
        d.draw = s->graphics ? g_draw_i : -1; d.pass = s->graphics ? g_sub_pass : -1;
        d.source_offset = s->source.offset; d.source_range = s->descriptor_range;
        d.descriptor_offset = s->descriptor_offset; d.window_offset = s->window_offset;
        d.bytes = s->bytes; // immutable validated size reserved at descriptor collection
        VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, d.bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, NULL};
        if ((r = vkCreateBuffer(V.dev, &bi, NULL, &d.b))) goto fail;
        VkMemoryRequirements req; vkGetBufferMemoryRequirements(V.dev, d.b, &req);
        uint32_t type = vk_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0);
        if (type == UINT32_MAX) type = vk_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
        if (type == UINT32_MAX) { r = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, req.size, type};
        if ((r = vkAllocateMemory(V.dev, &ai, NULL, &d.m)) || (r = vkBindBufferMemory(V.dev, d.b, d.m, 0)) ||
            (r = vkMapMemory(V.dev, d.m, 0, VK_WHOLE_SIZE, 0, &d.p))) goto fail;
        vk_img_barrier_all(cb); // producer writes -> this transfer read, also across earlier queue submissions
        VkBufferCopy copy = {s->source.offset, 0, d.bytes};
        vkCmdCopyBuffer(cb, s->source.buffer, d.b, 1, &copy);
        VkBufferMemoryBarrier host = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, NULL,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, d.b, 0, d.bytes};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, NULL, 1, &host, 0, NULL);
        vk_img_barrier_all(cb); // finish source reads before the dispatch or a later writer
        d.fence = mtl_last_fence() + 1; d.id = ++g_cs_buffer_id; g_cs_buffer_dump[slot] = d;
        VKLOG("%s buffer queued %llu: key %016llx dispatch %u %s binding %u kind %d reg %d guest %#llx source %p+%llu range %llu captured %u bytes fence %llu present %llu frame %llu",
            d.graphics ? "graphics" : "compute", (unsigned long long)d.id, (unsigned long long)key, d.dispatch, after ? "after" : "before", d.binding, d.kind, d.reg,
            (unsigned long long)d.guest, (void *)s->source.buffer, (unsigned long long)d.source_offset, (unsigned long long)d.source_range,
            d.bytes, (unsigned long long)d.fence, (unsigned long long)d.present, (unsigned long long)d.frame);
        continue;
fail:
        if (d.b) vkDestroyBuffer(V.dev, d.b, NULL);
        if (d.m) vkFreeMemory(V.dev, d.m, NULL);
        VKLOG("compute buffer capture allocation failed (%d), key %016llx binding %u %s", r, (unsigned long long)key, s->binding, after ? "after" : "before");
    }
}
static void cs_trace_buffers_poll(uint64_t done_fence) {
    for (unsigned i = 0; i < CS_BUFFER_DUMPS; i++) {
        cs_buffer_dump *d = &g_cs_buffer_dump[i]; if (!d->b || d->fence > done_fence) continue;
        VkMappedMemoryRange mr = {VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, d->m, 0, VK_WHOLE_SIZE};
        VkResult r = vkInvalidateMappedMemoryRanges(V.dev, 1, &mr);
        const char *root = getenv("DM_ROOT"); char path[1024];
        if (d->graphics) snprintf(path, sizeof path, "%s/fsbuf_%04llu_%016llx_s%d_b%u_draw%d_before.bin", root ? root : ".",
            (unsigned long long)d->id, (unsigned long long)d->key, d->stage, d->binding, d->draw);
        else snprintf(path, sizeof path, "%s/csbuf_%04llu_%016llx_b%u_%s.bin", root ? root : ".",
            (unsigned long long)d->id, (unsigned long long)d->key, d->binding, d->after ? "after" : "before");
        size_t written = 0; FILE *f = !r ? fopen(path, "wb") : NULL;
        if (f) { written = fwrite(d->p, 1, d->bytes, f); fclose(f); }
        if (d->graphics) {
            char meta[1040]; snprintf(meta, sizeof meta, "%s.json", path); FILE *mf = fopen(meta, "wb");
            if (mf) { fprintf(mf, "{\"fragment_key\":\"%016llx\",\"shader_key\":\"%016llx\",\"stage\":%d,\"binding\":%u,\"kind\":%d,\"reg\":%d,"
                "\"guest\":\"%#llx\",\"native_offset\":%llu,\"descriptor_range\":%llu,\"descriptor_offset\":%llu,\"window_offset\":%llu,\"bytes\":%u,\"written\":%zu,\"present\":%llu,\"frame\":%llu,"
                "\"pass\":%d,\"draw\":%d,\"fence\":%llu,\"phase\":\"before\",\"result\":%d}\n",
                (unsigned long long)d->key, (unsigned long long)d->shader, d->stage, d->binding, d->kind, d->reg,
                (unsigned long long)d->guest, (unsigned long long)d->source_offset, (unsigned long long)d->source_range, (unsigned long long)d->descriptor_offset, (unsigned long long)d->window_offset, d->bytes, written,
                (unsigned long long)d->present, (unsigned long long)d->frame, d->pass, d->draw, (unsigned long long)d->fence, r); fclose(mf); }
        }
        VKLOG("%s buffer landed %llu: key %016llx dispatch %u %s binding %u kind %d reg %d guest %#llx offset %llu range %llu bytes %u written %zu fence %llu present %llu frame %llu result %d -> %s",
            d->graphics ? "graphics" : "compute", (unsigned long long)d->id, (unsigned long long)d->key, d->dispatch, d->after ? "after" : "before", d->binding, d->kind, d->reg,
            (unsigned long long)d->guest, (unsigned long long)d->source_offset, (unsigned long long)d->source_range, d->bytes, written,
            (unsigned long long)d->fence, (unsigned long long)d->present, (unsigned long long)d->frame, r, path);
        vkDestroyBuffer(V.dev, d->b, NULL); vkFreeMemory(V.dev, d->m, NULL); memset(d, 0, sizeof *d);
    }
}
// Bounded native-upscaler diagnostics: inspect the descriptors actually selected, without disabling their caches.
static int g_up_native_trace;
static void up_native_texture_trace(const dmsv_bind *b, uint64_t h, const VkDescriptorImageInfo *ii, vkimg_t *im, int storage, int cached) {
    if (!g_up_native_trace) return;
    const tex_t *t = NULL; const view_t *v = NULL; int tid = (int)(h & 0xfffff);
    int found = tid && vk_tex_by_id(tid, &v, &t) && t;
    if (found) cs_trace_image_note(b, ii, im, t, v, storage);
    VKLOG("compute trace binding %u %s: handle %#llx id %d cached %d view %p image %p, descriptor layout %d image layout %d, usage %#x flags %#x, %ux%u fmt %d gpu_w %d wseq %llu",
        b->binding, storage ? "storage" : "sampled", (unsigned long long)h, tid, cached, (void *)ii->imageView, im ? (void *)im->img : NULL,
        ii->imageLayout, im ? im->layout : 0, im ? im->usage : 0, found ? t->d.flags : 0, im ? im->w : 0, im ? im->h : 0, im ? im->fmt : 0,
        im ? (int)im->gpu_w : -1, im ? (unsigned long long)im->wseq : 0);
    if (found) VKLOG("compute trace binding %u registration: serial %llu pool %p+%#llx bytes %#llx nvn fmt %#x target %d; texture swizzle %d/%#x; view fmt %d/%#x target %d/%d levels %d/%u+%u layers %d/%u+%u swizzle %d/%d,%d,%d,%d",
        b->binding, (unsigned long long)t->serial, (void *)t->pool, (unsigned long long)t->off, (unsigned long long)t->L.size, t->d.format, t->d.target, t->set_swz, t->swz,
        v ? v->set_format : 0, v ? v->format : 0, v ? v->set_target : 0, v ? v->target : 0, v ? v->set_levels : 0, v ? v->base_level : 0, v ? v->nlevels : 0,
        v ? v->set_layers : 0, v ? v->min_layer : 0, v ? v->nlayers : 0, v ? v->set_swizzle : 0, v ? v->swz[0] : 0, v ? v->swz[1] : 0, v ? v->swz[2] : 0, v ? v->swz[3] : 0);
}
// Observe the descriptor just resolved by the normal path, without changing cache
// eligibility or creating another view. Only the requested binding queues a native copy.
static void fs_trace_texture_note(int st, const dmsv_bind *b, uint64_t h,
                                  const VkDescriptorImageInfo *ii, vkimg_t *im) {
    if (!g_fs_buffer_collect || st != 1) return;
    const tex_t *t = NULL; const view_t *v = NULL; int tid = (int)(h & 0xfffff);
    int found = tid && vk_tex_by_id(tid, &v, &t) && t;
    const vkfmt_t *f = found ? vk_fmt(v && v->set_format ? v->format : t->d.format) : NULL;
    VKLOG("graphics image descriptor: present=%llu draw=%d binding=%u reg=%d handle=%#llx sampler=%p view=%p image=%p layout=%u serial=%llu native/view=%u/%u extent=%ux%ux%u levels=%u layers=%u usage=%#x aspect=%#x samples=%u",
        (unsigned long long)g_tex_frame, g_draw_i, b->binding, b->reg, (unsigned long long)h,
        (void *)ii->sampler, (void *)ii->imageView, im ? (void *)im->img : NULL, (unsigned)ii->imageLayout,
        found ? (unsigned long long)t->serial : 0ull, im ? (unsigned)im->fmt : 0u, f ? (unsigned)f->vk : 0u,
        im ? im->w : 0u, im ? im->h : 0u, im ? im->d : 0u, im ? im->levels : 0u, im ? im->layers : 0u,
        im ? im->usage : 0u, im ? im->aspect : 0u, im ? im->samples : 0u);
    if (found) VKLOG("graphics image view: binding=%u pool=%p+%#llx nvn-format=%#x target=%d texture-swizzle=%d/%#x view-format=%d/%#x target=%d/%d mip=%u+%u layer=%u+%u swizzle=%d/%d,%d,%d,%d",
        b->binding, (void *)t->pool, (unsigned long long)t->off, t->d.format, t->d.target, t->set_swz, t->swz,
        v ? v->set_format : 0, v ? v->format : 0, v ? v->set_target : 0, v ? v->target : 0,
        v && v->set_levels ? v->base_level : 0, v && v->set_levels ? v->nlevels : im ? im->levels : 0,
        v && v->set_layers ? v->min_layer : 0, v && v->set_layers ? v->nlayers : im ? im->layers : 0,
        v ? v->set_swizzle : 0, v ? v->swz[0] : 0, v ? v->swz[1] : 0, v ? v->swz[2] : 0, v ? v->swz[3] : 0);
    if ((int)b->binding != g_fs_image_binding) return;
    if (!found || !im || !ii->imageView) { VKLOG("graphics image binding %u not captured: unresolved or dummy descriptor", b->binding); return; }
    g_fs_image_collect = 1; cs_trace_image_note(b, ii, im, t, v, 0); g_fs_image_collect = 0;
}
static vkimg_t *g_desc_im;   // the image tex_desc_for's last view is of (NULL: the dummy), for the ring of pool tables
static int tex_desc_for(int st, const dmsv_bind *b, uint64_t h, VkDescriptorImageInfo *ii, int storage) {   // the view's view_num
    g_desc_im = NULL;
    int tid = (int)(h & 0xfffff); const view_t *v = NULL; const tex_t *t = NULL;
    ii->imageLayout = VK_IMAGE_LAYOUT_GENERAL; ii->sampler = storage ? VK_NULL_HANDLE : samp_for(st, b, h, 0); ii->imageView = VK_NULL_HANDLE;
    int sc = storage ? img_fmt_cls(b->fmt) : 0;   // FINAL FANTASY TACTICS' UI composite declares its window image r32ui over an RGBA8 texture: the view is in the shader's class
    unsigned ck = ((unsigned)tid * 2654435761u ^ (unsigned)b->dim * 97u ^ (unsigned)(b->flags & 1) ^ (unsigned)storage * 17u ^ (unsigned)sc * 0x9E37u) % TVC;
    int logfs = g_x_logfs && S.sh[1] && S.sh[1]->key == g_x_logfs && st == 1; static int nlogfs; if (logfs && nlogfs >= 60) logfs = 0;
    if (tid && g_var_now != 3 && !g_tracing && !logfs && g_tvc[ck].epoch == g_set_epoch && g_tvc[ck].gen == g_tex_gen && g_tvc[ck].tid == tid && g_tvc[ck].dim == b->dim && g_tvc[ck].arr == (b->flags & 1) && g_tvc[ck].storage == storage && g_tvc[ck].sc == sc) {
        ii->imageView = g_tvc[ck].v; g_desc_im = g_tvc[ck].im; if (g_tvc[ck].im) { g_tvc[ck].im->last_use = mtl_last_fence() + 1; if (storage) g_tvc[ck].im->gpu_w = 1; } vk_texdump_note(g_tvc[ck].im);
        if (g_tvc[ck].num && !storage) ii->sampler = samp_for(st, b, h, 1);
        if (g_up_native_trace) up_native_texture_trace(b, h, ii, g_tvc[ck].im, storage, 1);
        return g_tvc[ck].num;
    }
    int num = 0;
    if (tid && g_var_now != 3 && vk_tex_by_id(tid, &v, &t) && t) {
        // a storage image the shader declares as integers over a float or unorm texture of the same texel size: a view of the same image in that class, so the shader
        // reads the texels' bits (FINAL FANTASY TACTICS' UI composite loads its RGBA8 window as r32ui; through a float view its blend came out yellow and white). Integer
        // textures keep their own views and the shader variants of gfx_vk_shader.c
        extern __thread VkFormat vk_view_fmt;
        VkFormat vf = 0; const vkfmt_t *tf = sc && !view_num(t, v) ? vk_fmt(v && v->set_format ? v->format : t->d.format) : NULL;
        if (tf && !tf->compressed && !tf->dec && !tf->depth && !tf->stencil) vf = vk_int_fmt(tf->bpb, sc == 2);
        vkimg_t *im = NULL; ii->imageView = vf ? vk_tex_view_as(t, v, b->dim, b->flags & 1, storage ? 2 : 0, &im, vf) : vk_tex_view(t, v, b->dim, b->flags & 1, storage ? 2 : 0, &im); if (storage && im) im->gpu_w = 1; g_desc_im = im;
        if (vf && ii->imageView && vk_view_fmt == vf) { static int once; if (!once++) VKLOG("storage image: nvn format %#x viewed as vk %d for a %s image binding", t->d.format, vf, sc == 1 ? "uint" : "int"); }
        if (logfs) nlogfs++;
        if (g_tracing || logfs) VKLOG("  %stexture binding %d handle %#llx id %d: %ux%u nvn format %#x target %d serial %llu pool %p+%#llx size %#llx → image %p (%ux%u fmt %d layers %u levels %u, gpu-written %d) view %p", logfs ? "logfs " : "", b->binding, (unsigned long long)h, tid, t->d.width, t->d.height, t->d.format, t->d.target,
                             (unsigned long long)t->serial, (const void *)t->pool, (unsigned long long)t->off, (unsigned long long)t->L.size, (void *)im, im ? im->w : 0, im ? im->h : 0, im ? im->fmt : 0, im ? im->layers : 0, im ? im->levels : 0, im ? (int)im->gpu_w : -1, (void *)ii->imageView);
        if (im) im->last_use = mtl_last_fence() + 1;
        if (ii->imageView) num = view_num(t, v);
        if (g_up_native_trace) up_native_texture_trace(b, h, ii, im, storage, 0);
        if (ii->imageView) { g_tvc[ck].epoch = g_set_epoch; g_tvc[ck].gen = g_tex_gen; g_tvc[ck].tid = tid; g_tvc[ck].dim = b->dim; g_tvc[ck].arr = b->flags & 1; g_tvc[ck].storage = storage; g_tvc[ck].sc = sc; g_tvc[ck].v = ii->imageView; g_tvc[ck].im = im; g_tvc[ck].num = num; }
    }
    if (num && !storage) ii->sampler = samp_for(st, b, h, 1);
    if (!ii->imageView) {
        const vkfmt_t *f = t ? vk_fmt(t->d.format) : NULL;
        ii->imageView = vk_dummy_view(b->dim == 0xff ? 1 : b->dim, b->flags & 1, (b->flags & 2) != 0, storage, f && f->is_int); num = f && f->is_int ? (f->is_sint ? 2 : 1) : 0;
    }
    return num;
}
// Resolve every stage's storage images before building any descriptors or starting graphics rendering.
// An image may need one content-preserving allocation upgrade; doing that during stage_set would invalidate
// an already-built sampled descriptor or end the render pass beneath a prepared draw.
static void stage_storage_prepare(int st, vkshader_t *s) {
    if (!s) return;
    if (!s->storage_images) {
        s->storage_images = 2;
        for (int i = 0; i < s->nbind; i++) if (s->b[i].kind == RK_IMG || s->b[i].kind == RK_IMG_UBO) { s->storage_images = 1; break; }
    }
    if (s->storage_images != 1) return;
    for (int i = 0; i < s->nbind; i++) {
        const dmsv_bind *b = &s->b[i]; uint64_t h;
        if (b->kind == RK_IMG) h = b->reg >= 0 && b->reg < 32 ? S.img[st][b->reg] : 0;
        else if (b->kind == RK_IMG_UBO) h = mem_handle(ubo_word(st, b->reg, b->off));
        else continue;
        const tex_t *t = NULL; const view_t *view = NULL; int tid = (int)(h & 0xfffff);
        if (tid && vk_tex_by_id(tid, &view, &t) && t) { tex_t image = *t; int ok = vk_tex_storage_prepare(&image, view); t = &image;
            image.d.flags |= NVN_TEXTURE_FLAGS_IMAGE; if (ok) mtl_tex_gpu_written(&image);   // only successful storage bindings write its storage (as nvn_mtl.m)
            static int nl; if ((!ok || t->d.format == 0x3D + 3 || t->d.format == 0x3D + 2) && nl++ < 8) VKLOG("storage image preflight: stage %d shader %016llx binding %u texture ID %d serial %llu %ux%u nvn format %#x: %s", st, (unsigned long long)s->key, b->binding, tid, (unsigned long long)t->serial, t->d.width, t->d.height, t->d.format, ok ? "storage usage ready" : "[RED] no image stores"); }
    }
}
// Reuse within a submission (the cache is emptied when it begins, vk_exec_reset): descriptor sets by their whole content (layout, and every buffer range,
// view, sampler and texel buffer view written), and driver segments by their bytes. Unity draws many times with the same bindings, and every new set
// is an allocation and a vkUpdateDescriptorSets; the driver segment's copy is shared so that a set using it can match.
enum { SETC = 8192, DRVC = 1024 };
static struct { uint64_t h, epoch; VkDescriptorSetLayout l; VkDescriptorSet set; } g_setc[SETC];
// Equality bytes are kept in ordinary CPU memory: mapped scratch may be uncached (upstream nx2android f8d0afaba). n: the live prefix drv_segment writes
// (at most c2's 0x968; bytes past it are zero); compact c0 entries store their key fields instead. GPU-written segments stay outside this cache
static struct { uint64_t h, epoch; VkBuffer b; VkDeviceSize o; size_t n; int compact; uint8_t data[0x968]; } g_drvc[DRVC];
uint64_t g_set_hits, g_set_new, g_ns_set_build, g_ns_set_hash, g_ns_set_new;   // descriptor sets: reused, new; time collecting their descriptors, hashing them, allocating and writing new ones
// DM_VK_SET_PROFILE=1: collect 64 complete presentation windows, then print the 32 costliest stage/shader pairs and turn off.
// Existing collection/hash/new-set timers are reused. No per-binding clocks, guest-data reads or descriptor behavior changes.
enum { SET_PROFILE_ROWS = 512, SET_PROFILE_FRAMES = 64 };
typedef struct {
    uint64_t key, collected, memo, eligible, hits, fresh, collect_ns, hash_ns, new_ns;
    int stage, bindings, dynamic, used;
} set_profile_t;
static set_profile_t g_set_profile[SET_PROFILE_ROWS], g_set_profile_overflow;
static uint64_t g_set_profile_first, g_set_profile_end;
static set_profile_t *set_profile_row(int stage, const vkshader_t *s) {
    if (!g_set_profile_end || g_tex_frame < g_set_profile_first || g_tex_frame >= g_set_profile_end) return NULL;
    unsigned pos = (unsigned)(s->key ^ (s->key >> 32) ^ (uint64_t)(unsigned)stage * 0x9e3779b9u) % SET_PROFILE_ROWS;
    for (unsigned i = 0; i < SET_PROFILE_ROWS; i++, pos = (pos + 1) % SET_PROFILE_ROWS) {
        set_profile_t *r = &g_set_profile[pos];
        if (!r->used) { r->used = 1; r->key = s->key; r->stage = stage; r->bindings = s->nbind; r->dynamic = s->ndyn; return r; }
        if (r->key == s->key && r->stage == stage) return r;
    }
    return &g_set_profile_overflow;
}
static uint64_t set_profile_cost(const set_profile_t *r) { return r->collect_ns + r->hash_ns + r->new_ns; }
static void set_profile_report(uint64_t frames, int partial) {
    if (!frames) { VKLOG("descriptor profile cancelled before its first frame"); return; }
    set_profile_t total = g_set_profile_overflow; unsigned rows = 0;
    for (unsigned i = 0; i < SET_PROFILE_ROWS; i++) {
        const set_profile_t *r = &g_set_profile[i]; if (!r->used) continue; rows++;
        total.collected += r->collected; total.memo += r->memo; total.eligible += r->eligible; total.hits += r->hits; total.fresh += r->fresh;
        total.collect_ns += r->collect_ns; total.hash_ns += r->hash_ns; total.new_ns += r->new_ns;
    }
    double per_ms = (double)frames * 1e6, per = (double)frames;
    VKLOG("descriptor profile: %llu %sframes from present %llu, %u stage/key pairs; per frame collected %.1f memo %.1f cache-hit %.1f new %.1f; collect %.3f hash %.3f allocate+update %.3f ms",
        (unsigned long long)frames, partial ? "partial-window " : "", (unsigned long long)g_set_profile_first, rows,
        total.collected / per, total.memo / per, total.hits / per, total.fresh / per,
        total.collect_ns / per_ms, total.hash_ns / per_ms, total.new_ns / per_ms);
    uint8_t shown[SET_PROFILE_ROWS] = {0};
    for (unsigned rank = 0; rank < 32 && rank < rows; rank++) {
        int best = -1;
        for (unsigned i = 0; i < SET_PROFILE_ROWS; i++) if (g_set_profile[i].used && !shown[i] &&
            (best < 0 || set_profile_cost(&g_set_profile[i]) > set_profile_cost(&g_set_profile[best]))) best = (int)i;
        if (best < 0) break;
        shown[best] = 1; const set_profile_t *r = &g_set_profile[best];
        VKLOG("descriptor profile stage %d key %016llx bindings %d dynamic %d: per frame collected %.1f memo %.1f eligible %.1f cache-hit %.1f new %.1f; collect %.3f hash %.3f allocate+update %.3f ms",
            r->stage, (unsigned long long)r->key, r->bindings, r->dynamic,
            r->collected / per, r->memo / per, r->eligible / per, r->hits / per, r->fresh / per,
            r->collect_ns / per_ms, r->hash_ns / per_ms, r->new_ns / per_ms);
    }
    if (g_set_profile_overflow.collected || g_set_profile_overflow.memo)
        VKLOG("descriptor profile overflow: %llu collected, %llu memo calls beyond %u keys; %.3f ms/frame included in total",
            (unsigned long long)g_set_profile_overflow.collected, (unsigned long long)g_set_profile_overflow.memo,
            SET_PROFILE_ROWS, set_profile_cost(&g_set_profile_overflow) / per_ms);
}
static void set_profile_poll(void) {
    const char *e = getenv("DM_VK_SET_PROFILE"); int requested = e && !strcmp(e, "1");
    if (g_set_profile_end) {
        int done = g_tex_frame >= g_set_profile_end;
        if (done || !requested) {
            uint64_t frames = done ? SET_PROFILE_FRAMES : g_tex_frame < g_set_profile_first ? 0 : g_tex_frame - g_set_profile_first + 1;
            set_profile_report(frames, !done); g_set_profile_end = 0; setenv("DM_VK_SET_PROFILE", "0", 1);
        }
        return;
    }
    if (!requested) return;
    const char *start = getenv("DM_VK_SET_PROFILE_START");
    if (start && g_tex_frame < strtoull(start, NULL, 10)) return;
    if (g_tex_frame > UINT64_MAX - SET_PROFILE_FRAMES - 1) { setenv("DM_VK_SET_PROFILE", "0", 1); return; }
    memset(g_set_profile, 0, sizeof g_set_profile); memset(&g_set_profile_overflow, 0, sizeof g_set_profile_overflow);
    g_set_profile_first = g_tex_frame + 1; g_set_profile_end = g_set_profile_first + SET_PROFILE_FRAMES;
    VKLOG("descriptor profile armed: presents %llu..%llu (64 frames; auto-off)",
        (unsigned long long)g_set_profile_first, (unsigned long long)(g_set_profile_end - 1));
}
// content hash of descriptor sets and driver segments: 8 bytes a step (a set with 32-slot texture arrays is several KB, which byte-wise FNV took milliseconds a frame over)
static inline uint64_t fnv(uint64_t h, const void *p, size_t n) {
    const uint8_t *b = p; size_t i = 0;
    for (; i + 8 <= n; i += 8) { uint64_t w; memcpy(&w, b + i, 8); h = (h ^ w) * 0x9E3779B97F4A7C15ull; h ^= h >> 29; }
    for (; i < n; i++) { h ^= b[i]; h *= 0x100000001b3ull; }
    return h;
}
// Graphics c0 includes the task and mesh stages. Compute c0 adds a UBO table and dispatch
// dimensions instead of the fixed point size and base instance. Identify those bytes before
// constructing the 4 KB segment. Indirect dispatches still bypass this cache entirely.
_Static_assert(DMSH_C0_SSBO_MS + 16 * DMSH_C0_SSBO_SLOTS <= 0x968, "g_drvc data holds bank 0's live prefix");
typedef struct { uint64_t address[16]; uint32_t size[16], base_instance, table; } drv_gkey;
typedef struct { uint64_t address[32]; uint32_t size[32], dispatch[3], ounce; } drv_ckey;
_Static_assert(sizeof(drv_ckey) == 400 && sizeof(drv_gkey) == 200, "compact c0 keys have no padding");
static uint64_t drv_compute_key(drv_ckey *key) {
    for (int r = 0; r < 16; r++) {
        key->address[r] = S.ssbo[5][r].addr;
        key->size[r] = (uint32_t)S.ssbo[5][r].size;
        key->address[r + 16] = S.ubo[5][r].addr;
        key->size[r + 16] = (uint32_t)S.ubo[5][r].size;
    }
    memcpy(key->dispatch, g_dispatch, sizeof key->dispatch);
    key->ounce = !!dm_sdk_ounce();
    return fnv(0x636f6d7075746530ull, key, sizeof *key);
}
static uint64_t g_ssbo_gen[6];   // direct-storage binding generations
static uint64_t drv_graphics_key(int st, drv_gkey *kp) {
    memset(kp, 0, sizeof *kp);
    static const uint32_t tables[] = {DMSH_C0_SSBO_VS, DMSH_C0_SSBO_PS, DMSH_C0_SSBO_GS, DMSH_C0_SSBO_TS, DMSH_C0_SSBO_MS};
    kp->table = tables[st];
    kp->base_instance = g_draw_binst;
    for (int r = 0; r < 16; r++) { kp->address[r] = S.ssbo[st][r].addr; kp->size[r] = (uint32_t)S.ssbo[st][r].size; }
    return fnv(0x6772617068696330ull, kp, sizeof *kp); // separate domain from the full-byte bank hashes
}
static void drv_shared(int st, int bank, VkBuffer *buf, VkDeviceSize *off, int dyn) {   // one copy per distinct content in the submission
    static struct { uint64_t ep, gen; uint32_t binst; VkBuffer b; VkDeviceSize o; } dsf[5];
    int compact = g_drv_compact && bank == 0 && (unsigned)st < 6;
    if (compact && st < 5 && !g_x_nodrvc && !dyn && g_ssbo_gen[st] &&
        dsf[st].ep == g_set_epoch && dsf[st].gen == g_ssbo_gen[st] && dsf[st].binst == g_draw_binst) {
        *buf = dsf[st].b; *off = dsf[st].o; return;
    }
    uint8_t d[0x1000];
    uint64_t h; drv_gkey gk; drv_ckey ck; size_t n;
    const void *key = d;
    if (compact && st == 5) { h = drv_compute_key(&ck); key = &ck; n = sizeof ck; }
    else if (compact) { h = drv_graphics_key(st, &gk); key = &gk; n = sizeof gk; }
    else { drv_segment(st, bank, d, dyn); n = bank == 24 ? 0x100 : bank ? 0x968 : DMSH_C0_SSBO_MS + 16 * DMSH_C0_SSBO_SLOTS;
        h = fnv(0xcbf29ce484222325ull, d, n) ^ (uint64_t)bank << 56; }   // (bank 0 through the mesh stage table, the last thing drv_segment writes: at 0x648 the task and mesh kernels, whose tables are at 0x670 / 0x770, all hashed alike and shared the first one built)
    unsigned k = (unsigned)(h % DRVC);
    // A collision used to evict a live segment and allocate another 4 KB copy
    // when a material returned. Probe up to three alternatives in this submission.
    // A full probe sequence replaces the home slot. The full key check below
    // still decides whether matching hashes can share the same scratch bytes.
    if (!g_x_nodrvc && g_drvc[k].epoch == g_set_epoch && g_drvc[k].h != h) {
        unsigned stride = (unsigned)(h >> 32) | 1u;
        for (unsigned probe = 1; probe < 4; probe++) {
            unsigned j = (k + probe * stride) % DRVC;
            if (g_drvc[j].epoch != g_set_epoch || g_drvc[j].h == h) { k = j; break; }
        }
    }
    // a hash match is checked against the content: the key fields (compact) or the live bytes' CPU copy, over the longer of the two prefixes (a longer tail is not the shorter one's zeros)
    if (g_drvc[k].epoch == g_set_epoch && g_drvc[k].h == h && !g_x_nodrvc && g_drvc[k].compact == compact &&
        (!compact || g_drvc[k].n == n) && !memcmp(g_drvc[k].data, key, n > g_drvc[k].n ? n : g_drvc[k].n)) { *buf = g_drvc[k].b; *off = g_drvc[k].o; if (compact && st < 5 && !dyn) { dsf[st].ep = g_set_epoch; dsf[st].gen = g_ssbo_gen[st]; dsf[st].binst = g_draw_binst; dsf[st].b = *buf; dsf[st].o = *off; } return; }
    uint8_t *p = vk_scratch(0x1000, V.props.limits.minUniformBufferOffsetAlignment, buf, off);
    // A graphics stage's block (compact): its own table of 16 storage buffers, the point size at 0x610 and the base instance at 0x644 are all a shader reads of
    // it (drv_graphics_key hashes exactly those), so they are written where the block goes and the rest of its 4 KB is left as the scratch memory was. Built on
    // the stack and copied, every draw with another storage buffer or base instance moved 8 KB (a memset and a copy): Donkey Kong Bananza's ~1,600 shadow
    // draws a frame each bind another storage buffer, and memcpy was 8 % of its replay thread.
    // Preserve all zero padding in task, mesh and compute. On a miss write the canonical
    // bytes straight to scratch. A hit never builds the block or touches GPU memory.
    if (compact && st >= 3) drv_segment(st, bank, p, dyn);
    else if (compact) { int base = (int)gk.table; const float mp = 2047.0f;
        for (int r = 0; r < 16; r++) { memcpy(p + base + 16 * r, &gk.address[r], 8); memcpy(p + base + 16 * r + 8, &gk.size[r], 4); memset(p + base + 16 * r + 12, 0, 4); }
        memcpy(p + 0x610, &mp, 4); memcpy(p + 0x644, &g_draw_binst, 4); }
    else memcpy(p, d, sizeof d);
    g_drvc[k].h = h; g_drvc[k].epoch = g_set_epoch; g_drvc[k].b = *buf; g_drvc[k].o = *off; g_drvc[k].n = n; g_drvc[k].compact = compact;
    memcpy(g_drvc[k].data, key, n);
    if (!compact) memset(g_drvc[k].data + n, 0, sizeof g_drvc[k].data - n);
    if (compact && st < 5 && !g_x_nodrvc && !dyn) { dsf[st].ep = g_set_epoch; dsf[st].gen = g_ssbo_gen[st]; dsf[st].binst = g_draw_binst; dsf[st].b = *buf; dsf[st].o = *off; }
}
// A binding that runs past its chunk's end into the pool's next chunk (pools over ZC_CHUNK come in chunks, each its own buffer, and the replay looks a binding up by its first byte):
// the GPU would read past the buffer, and with robustBufferAccess off it saw zeros. Found with smaller chunks in a fork: Pokemon Pokopia's per-frame constants, a 64 MB ring, crossed
// a 16 MB chunk's end about 2.5 times a second on an AYN Thor, one frame of black objects with a white bloom halo or a model's bones collapsed each time a draw read past it (7 in 3
// minutes at one spot, 0 with this). A constant buffer is bound from a copy of the whole range out of CPU memory (vk_ubd_read, as a deferred update's shadow); a storage or index
// range is memory the GPU may write, so it is counted and named, not copied
extern uint64_t g_ubd_gen;
static uint64_t g_cross[6];   // ranges across a chunk's end: constant buffers copied, storage buffers, vertex buffers (their bound range), index buffers (the draw's indices), storage and index ranges bound from a copy
static void vk_cross(int k, uint64_t a, uint64_t n, const vkpool_t *p) {
    // vertex buffers: the stream's bound range, which a draw may read only part of (Pokopia, 16 MB chunks: 32,768 such bindings in 3 minutes of ~1 MB ranges, no wrong frame)
    static const char *const what[6] = {"constant buffer ranges (bound from a copy)", "storage buffer ranges the shader writes, or over 16 MB (clipped to the chunk)", "vertex buffer bound ranges (a draw may read less)", "index ranges over 16 MB or of indirect draws (clipped)",
                                        "read-only storage buffer ranges (bound from a CPU copy: GPU writes to them since the last copy-back are not seen)", "index ranges (bound from a CPU copy)"};
    uint64_t c = ++g_cross[k]; if (!(c & (c - 1))) VKLOG("%s%llu %s across a memory pool chunk's end (this one %#llx +%#llx, the chunk ends at %#llx)", k == 1 || k == 3 ? "[RED] " : "", (unsigned long long)c, what[k],
                                                           (unsigned long long)a, (unsigned long long)n, (unsigned long long)p->hi);
}
// a constant buffer binding's descriptor (stage_set, set_memo_get): its pool's buffer from the alignment boundary below it, or the shadow of the deferred updates over it
static void cbuf_desc(int st, const vkshader_t *s, const dmsv_bind *b, VkDescriptorBufferInfo *bi) {
    const p_bind_buf *u = b->reg >= 0 && b->reg < 16 ? &S.ubo[st][b->reg] : NULL;
    uint64_t n = u && u->size ? (u->size > 65536 ? 65536 : u->size) : 65536; VkBuffer buf; VkDeviceSize off;
    vk_pool_tag = "uniform"; vkpool_t *p = g_var_now != 9 && u && u->addr ? vk_pool_of(u->addr, 1) : NULL;
    if (!p) { *bi = (VkDescriptorBufferInfo){vk_zero_buffer(), 0, 65536}; return; }
    buf = p->buf; off = u->addr - p->lo;
    if (g_tracing && n >= 32) { float f[8]; vk_ubd_read(u->addr, 32, (uint8_t *)f);   // what this draw reads at the start of the buffer (with the deferred updates)
        VKLOG("  stage %d register %d: uniform buffer 0x%llx size %llu starts %g %g %g %g  %g %g %g %g", st, b->reg, (unsigned long long)u->addr, (unsigned long long)n, f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]); }
    if (g_tracing && n >= 288) { float f[72]; vk_ubd_read(u->addr, 288, (uint8_t *)f);
        for (int r = 0; r < 18; r++) VKLOG("    row %d: %g %g %g %g", r, f[r*4], f[r*4+1], f[r*4+2], f[r*4+3]); }
    if (off + n > p->hi - p->lo) {
        if (p->hi < p->end && u->addr + n <= p->end) {   // into the pool's next chunk (vk_cross): the whole range from CPU memory, one copy per submission
            static struct { uint64_t a, n, ep, gen; VkBuffer b; VkDeviceSize o; } cc[16]; unsigned k = (unsigned)(u->addr >> 8) % 16;
            if (cc[k].a != u->addr || cc[k].n != n || cc[k].ep != g_set_epoch || cc[k].gen != g_ubd_gen) {
                uint8_t *d = vk_scratch(n, V.props.limits.minUniformBufferOffsetAlignment, &buf, &off); vk_ubd_read(u->addr, n, d); vk_cross(0, u->addr, n, p);
                cc[k].a = u->addr; cc[k].n = n; cc[k].ep = g_set_epoch; cc[k].gen = g_ubd_gen; cc[k].b = buf; cc[k].o = off;
            } else { buf = cc[k].b; off = cc[k].o; }
            ubo_log(s, st, b->reg, u->addr, n); *bi = (VkDescriptorBufferInfo){buf, off, n}; return;
        }
        n = p->hi - p->lo - off;
    }
    ubo_log(s, st, b->reg, u->addr, n);
    // Only a copied shadow is shortened, after the guest/pool range checks above; direct descriptors and cross-pool copies keep their range.
    // A deferred update entirely outside the proven reads needs no shadow. The smaller scratch buffer gets the matching smaller descriptor range.
    // Compute's alternative module is latched at startup, so this first scope is graphics, whose alternative flag is part of its pipeline key.
    uint64_t shadow_n = n;
    if (g_ubo_bounds && st >= 0 && st < 3 && !g_spv_alt && u && s->ubo_extent[b->reg] && s->ubo_extent[b->reg] < shadow_n) shadow_n = s->ubo_extent[b->reg];
    if (vk_ubd_shadow(u->addr, shadow_n, &buf, &off)) { *bi = (VkDescriptorBufferInfo){buf, off, shadow_n}; return; }
    VkDeviceSize al = V.props.limits.minUniformBufferOffsetAlignment; if (off % al) VKRED_ONCE(40, "uniform buffer at an offset not aligned to %llu", (unsigned long long)al);
    *bi = (VkDescriptorBufferInfo){buf, p->boff + off - off % al, n + off % al};   // (off is from the pool's start, its buffer starts boff before it)
}
// Shared by collection and memo refresh, including range clipping and compute dirty tracking.
static void sbuf_desc(int st, const dmsv_bind *b, VkDescriptorBufferInfo *bi) {
    uint32_t vk_pool_gen(void);
    VkBuffer buf; VkDeviceSize off;
    uint64_t a = 0, n = 0;
    int fast_ok = 0; uint32_t pgen = 0;
    static struct { uint64_t a, n; uint32_t pgen; VkDescriptorBufferInfo bi; } sb_fast[5][16];
    if (b->kind == RK_SBUF && (unsigned)b->reg < 16) {
        a = S.ssbo[st][b->reg].addr; n = S.ssbo[st][b->reg].size;
        if ((unsigned)st < 5 && a && !g_fs_buffer_collect && !g_cs_buffer_collect) {
            pgen = vk_pool_gen() + 1;
            if (sb_fast[st][b->reg].pgen == pgen && sb_fast[st][b->reg].a == a && sb_fast[st][b->reg].n == n) {
                *bi = sb_fast[st][b->reg].bi; return;
            }
            fast_ok = 1;
        }
    }
    else if (b->kind == RK_UBO_PTR && b->reg >= 0 && b->reg < 16) { a = S.ubo[st][b->reg].addr; n = S.ubo[st][b->reg].size; }
    else if (b->kind == RK_SBUF_UBO) { a = (uint64_t)ubo_word(st, b->reg, b->off) | (uint64_t)ubo_word(st, b->reg, b->off + 4) << 32; }
    if (g_fs_buffer_collect || g_cs_buffer_collect) g_trace_sbuf_guest = a;
    vk_pool_tag = "storage"; vkpool_t *p = a ? vk_pool_of(a, 1) : NULL;
    if (p) { buf = p->buf; off = a - p->lo;
        uint64_t orig_n = n;
        if (n && off + n > p->hi - p->lo && p->hi < p->end && a + n <= p->end) {   // into the pool's next chunk: a range this shader only reads, up to 16 MB, is bound from a copy of CPU memory (as cbuf_desc; one a submission), as the translator's 256-byte boundary below it
            if (!(b->flags & 4) && n <= (16u << 20)) {
                static struct { uint64_t a, n, ep, gen; VkBuffer b; VkDeviceSize o; } sc[16]; unsigned k = (unsigned)(a >> 8) % 16; uint64_t a0 = a - a % SB_ALIGN, n0 = n + a % SB_ALIGN;
                if (sc[k].a != a || sc[k].n != n || sc[k].ep != g_set_epoch || sc[k].gen != g_ubd_gen) { uint8_t *d = vk_scratch(n0, SB_ALIGN, &buf, &off); vk_ubd_read(a0, n0, d); vk_cross(4, a, n, p);
                    sc[k].a = a; sc[k].n = n; sc[k].ep = g_set_epoch; sc[k].gen = g_ubd_gen; sc[k].b = buf; sc[k].o = off; } else { buf = sc[k].b; off = sc[k].o; }
                *bi = (VkDescriptorBufferInfo){buf, off, n0}; return;
            }
            vk_cross(1, a, n, p);
        }
        if (!n || off + n > p->hi - p->lo) n = p->hi - p->lo - off;
        // bound from the 256-byte boundary below it, the boundary the translator offsets every access from (shader_vk.py SB_ALIGN; a multiple of any device's minimum alignment)
        const VkDeviceSize al = SB_ALIGN; if (V.props.limits.minStorageBufferOffsetAlignment > al) VKRED_ONCE(41, "storage buffer alignment %llu above %llu", (unsigned long long)V.props.limits.minStorageBufferOffsetAlignment, (unsigned long long)al);
        *bi = (VkDescriptorBufferInfo){buf, p->boff + off - off % al, n + off % al};   // (off is from the pool's start, its buffer starts boff before it)
        if (fast_ok) { sb_fast[st][b->reg].a = a; sb_fast[st][b->reg].n = orig_n; sb_fast[st][b->reg].pgen = pgen; sb_fast[st][b->reg].bi = *bi; }
        if (st == 5 && b->kind != RK_UBO_PTR) { void vk_gpu_wrote(uint64_t a, uint64_t n); vk_gpu_wrote(a, n); }   // a dispatch's storage buffers: taken as written
    } else *bi = (VkDescriptorBufferInfo){vk_zero_buffer(), 0, 65536};
}
static inline void ro_ubo_clamp_range(VkDescriptorBufferInfo *bi) {
    // A6XX_UBO_1_SIZE is 15-bit vec4 count (max 524272 bytes); pow2-round like storage_dynamic_offset for set-memo stability
    VkDeviceSize r = 4096;
    while (r < bi->range && r < 524272) r <<= 1;
    if (r > 524272) r = 524272;
    bi->range = r;
}
static uint32_t storage_dynamic_offset(VkDescriptorBufferInfo *bi, VkDeviceSize alignment) {
    if (!alignment || bi->offset > UINT32_MAX || bi->offset % alignment || bi->range == VK_WHOLE_SIZE) return 0;
    uint32_t offset = (uint32_t)bi->offset; bi->offset = 0;
    // On nx2android's Turnip the range is rounded up to a power of two (4 KB at least): NVN binds a storage buffer by address and size and each object brings its own
    // size, so the set differed from draw to draw in a number no translated shader reads (Donkey Kong Bananza's hub: the set memo's main miss, ~4 million a session).
    // The driver checks no range and the GPU only refuses accesses past it; the shaders stay inside the game's own. DM_VK_SB_RANGE=exact (start-up): as bound
    static int pow2 = -1; if (pow2 < 0) { const char *e = getenv("DM_VK_SB_RANGE"); pow2 = V.turnip && !(e && *e == 101); }
    if (pow2) { VkDeviceSize r = 4096; while (r < bi->range) r <<= 1; bi->range = r; }
    return offset;
}
// The set a stage's last draw got, and what it was built from. Between two draws most stages change no texture, sampler, image or storage buffer, only
// the offsets of their constant buffers, which go to the bind (dynamic uniform buffers). Then nothing is collected or hashed: the constant buffers alone are
// looked at again, and their buffer and range must be the same (the offset too for one that is not dynamic). It holds within one submission (the sets and
// the driver segments' copies are its own) while the stage's shader and bindings (g_bind_gen, g_ubo_gen; only real changes count), the texture IDs (g_tex_gen),
// sampler IDs (g_samp_gen) and memory pools (vk_pool_gen) are unchanged. A changed base instance refreshes the driver segment (c0 + 0x644). Images keep the last_use the
// first build gave them: the fence it names is the same for the whole submission. Not for compute (its driver segment holds the dispatch size and its storage
// buffers are marked written), nor for a shader that reads handles or addresses from uniform buffer memory (that memory changes under the same bindings).
// DM_VK_X_NOSETMEMO=1 (live): always collected. DM_VK_X_SETVERIFY=1 (live): one hit in 64 is collected anyway and compared, [RED] on a difference
enum { MEMO_CB = 48 }; // bounded CBUF/direct-SSBO/c0/claim dependencies
// Many entries a stage (2026-11-17): the key is the shader and the signature of the stage's bound handles (S.bind_sig), not "nothing was bound since the last draw", so a
// material met again later in the submission (its other passes, the next object of the same material after a different one) is a look-up too. Donkey Kong Bananza's
// hub collected about 18,500 sets a frame for 6,300 different ones. An entry keeps the images its set was collected with (g_stimg: what the feedback checks read),
// put back when a hit is not the entry of the draw before; one that reads the push bank holds only while the push constants are unchanged (g_memo_push).
// DM_VK_X_MEMO1=1 (start-up): one entry a stage, as before
enum { MEMO_N = 2048 };
typedef struct { vkshader_t *s; uint64_t epoch, bind, ssbo, ubo, ubd, tex, samp, h, um, im, sig, push; uint32_t pool, binst, dofs[96]; int ncb, nimg, uses_push; uint8_t no_cbuf, no_sbuf, no_c0; uint8_t ci[MEMO_CB], cpos[MEMO_CB]; VkDescriptorBufferInfo cd[MEMO_CB]; VkDescriptorSet set; stimg_t img[32]; } set_memo_t;
static set_memo_t g_smt[3][MEMO_N], *g_smcur[3], *g_smsaved[3], *g_smown[3]; static uint64_t g_memo_push = 1;   // g_smcur: the entry of the last hit; g_smsaved: of the last collection (NULL: not kept); g_smown: whose images g_stimg holds
static uint64_t g_memo_why[10]; static uint64_t g_state_gen;   // commands replayed that change what a draw is drawn with, other than uniform buffers (exec_ops)
static inline uint64_t bind_sig_of(int op, int slot, uint64_t h, uint64_t sq) { if (!h && !sq) return 0; uint64_t x = h ^ (sq * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)(op * 1024 + slot + 1) * 0xC2B2AE3D27D4EB4Full); x ^= x >> 32; x *= 0xD6E8FEB86659FD93ull; x ^= x >> 32; x *= 0xD6E8FEB86659FD93ull; x ^= x >> 32; return x; }
static inline set_memo_t *set_memo_slot(int st, const vkshader_t *s) {
    static int one = -1;
    if (one < 0) { const char *e = getenv("DM_VK_X_MEMO1"); one = e && atoi(e); }
    if (one) return &g_smt[st][0];
    uint64_t x = (uint64_t)(uintptr_t)s * 0x9E3779B97F4A7C15ull ^ S.bind_sig[st];
    x ^= x >> 29;
    unsigned base = ((unsigned)(x * 0xD6E8FEB86659FD93ull >> 40) % (MEMO_N / 4)) * 4u;
    set_memo_t *evict = &g_smt[st][base];
    for (unsigned i = 0; i < 4; i++) {
        set_memo_t *m = &g_smt[st][base + i];
        if (m->s == s && m->sig == S.bind_sig[st]) return m;
        if (m->epoch != g_set_epoch) evict = m;
    }
    return evict;
}
uint64_t g_set_memo, g_set_memo_bad;   // memo hits, and differences the verify mode found
extern uint64_t g_ubd_gen; uint32_t vk_pool_gen(void);
// A cached shader may be rebound after switching away. Invalidate its dependency, not only the shader currently bound.
// Compute has no set memo; unchanged bytes and stages without the graphics push bank keep their descriptors.
static void push_constants(const p_push_const *r) {
    if (r->compute >= 2 || r->offset > sizeof S.push[0] || r->size > sizeof S.push[0] - r->offset) return;
    uint8_t *d = S.push[r->compute] + r->offset;
    if (!r->size || !memcmp(d, r->data, r->size)) return;
    memcpy(d, r->data, r->size);
    if (r->compute) return;
    g_memo_push++;   // (the set memo's entries of shaders that read the push bank: set_memo_get)
}
static int memo_buffer(const dmsv_bind *b) {
    return b->kind == RK_CBUF || b->kind == RK_SBUF || b->kind == RK_GS_CLAIM || (b->kind == RK_DRV && b->reg == 0);
}
static int set_memo_ok(vkshader_t *s) {
    if (!s->setmemo) { int ok = 1, ncb = 0, claim = 0;
        for (int i = 0; i < s->nbind; i++) { const dmsv_bind *b = &s->b[i]; ncb += memo_buffer(b); claim |= b->kind == RK_GS_CLAIM;
            ok &= b->kind != RK_TEXD && b->kind != RK_SAMPD && b->kind != RK_SBUF_UBO && b->kind != RK_UBO_PTR && (b->kind != RK_TEX_UBO || s->tbl[i]) && b->kind != RK_IMG_UBO && b->kind != RK_TBUF_UBO && b->samp != RS_UBO && i < 256;   // (a texture table binding is in the table set, tbl_set, not this one)
            ok &= (b->kind != RK_TEXP && b->kind != RK_SAMPP) || s->tbl[i];   // (a pool array is in the table set too: vk_shader draws no shader whose pool arrays are not)
            ok &= !(b->kind >= RK_MESH_CTL && b->kind <= RK_MESH_IDX); }   // (the mesh emulation's buffers change every draw: mesh_draw)
        s->setmemo = ok && ncb <= MEMO_CB ? (claim ? 3 : 1) : 2; }
    return (s->setmemo & 1) && (s->setmemo != 3 || g_buffer_memo);
}
// With nx2android's Turnip (V.tu_x_ubos): a game constant buffer in a dynamic uniform slot is not part of the set at all. The set holds the zero buffer there, the
// memo does not look at it, and after the sets are bound xubo_send gives the driver each such buffer's GPU address and range (tu_x_dyn_ubos), which it writes into the
// set's dynamic descriptors itself. NVN binds a uniform buffer by address; so does this. The address is resolved (cbuf_desc: the pool's buffer, or the shadow of
// deferred updates) when the binding, the shader or the deferred updates change, not at every draw
static inline int xubo_dyn(const vkshader_t *s, int i) {
    // xubo_sets patches only VS/FS/GS, and the driver API updates graphics state.
    // Compute and emulated task/mesh kernels must keep their real descriptors.
    // A mesh passthrough vertex shader is loaded as stage 0 and remains eligible.
    return V.tu_x_ubos && (unsigned)s->stage < 3 && s->dyn[i] == 1 &&
           s->b[i].kind == RK_CBUF && (unsigned)s->b[i].reg < 16;
}
static void cbuf_desc(int st, const vkshader_t *s, const dmsv_bind *b, VkDescriptorBufferInfo *bi);
static uint64_t xubo_buf_addr(VkBuffer buf) {
    // Scratch blocks can be retired without a pool-generation change. Query the
    // live handle: a cache keyed only by VkBuffer can return a destroyed BO's VA.
    VkBufferDeviceAddressInfo ai = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, NULL, buf};
    return vkGetBufferDeviceAddress(V.dev, &ai);
}
// (the driver's call, made where the command buffer's other calls are made: on the recorder thread under the two-stage replay, gfx_vk_dq.c vk_dq_call)
static void xubo_call(VkCommandBuffer cb, const void *arg) { const uint32_t *h = arg; V.tu_x_ubos(cb, h[0], h[1], h + 2); }
typedef struct { uint64_t iova; uint32_t binding, range; } xubo_e;   // (the driver's struct tu_x_ubo)
typedef struct { uint32_t set, n; xubo_e e[16]; } xubo_set;
static int xubo_sets(int raster_discard, xubo_set *out) {   // each stage's by-address uniform buffers as the driver takes them, a set a stage; → the sets filled (at most 3)
    static struct { const vkshader_t *s; int n; uint8_t i[16]; } xl[3];   // each stage's shader: its bindings that go this way
    static struct { const vkshader_t *s; uint64_t addr, size, ubd, epoch, iova; uint32_t pool, range; } xc[3][16];   // a stage's register, as last resolved
    extern uint64_t g_ubd_gen; uint32_t vk_pool_gen(void); uint32_t pg = vk_pool_gen(); int ns = 0;
    for (int st = 0; st < 3; st++) { const vkshader_t *s = S.sh[st]; if (!s || (st == 1 && raster_discard)) continue;
        if (xl[st].s != s) { xl[st].s = s; xl[st].n = 0; for (int i = 0; i < s->nbind && xl[st].n < 16; i++) if (xubo_dyn(s, i) && s->b[i].reg >= 0 && s->b[i].reg < 16) xl[st].i[xl[st].n++] = (uint8_t)i; }
        if (!xl[st].n) continue;
        xubo_set *pk = &out[ns++]; xubo_e *e = pk->e;
        for (int k = 0; k < xl[st].n; k++) { const dmsv_bind *b = &s->b[xl[st].i[k]]; const p_bind_buf *u = &S.ubo[st][b->reg]; __typeof__(&xc[0][0]) c = &xc[st][b->reg];
            if (c->s != s || c->addr != u->addr || c->size != (uint64_t)u->size || c->ubd != g_ubd_gen || c->epoch != g_set_epoch || c->pool != pg || g_tracing || g_var_now) {
                VkDescriptorBufferInfo bi; cbuf_desc(st, s, b, &bi);
                c->s = s; c->addr = u->addr; c->size = (uint64_t)u->size; c->ubd = g_ubd_gen; c->epoch = g_set_epoch; c->pool = pg; c->iova = xubo_buf_addr(bi.buffer) + bi.offset; c->range = (uint32_t)bi.range; }
            e[k].iova = c->iova; e[k].binding = b->binding; e[k].range = c->range; }
        pk->set = (uint32_t)s->set; pk->n = (uint32_t)xl[st].n; }
    return ns;
}
static struct { const vkshader_t *s; uint64_t ubo, ubd, epoch, cmd; uint32_t pool; xubo_set pk; } g_xubo_cache[3];
static int g_xubo_elide = -1;
static inline void xubo_sent_invalidate(void) { g_xubo_cache[0].cmd = g_xubo_cache[1].cmd = g_xubo_cache[2].cmd = 0; }
static uint64_t g_bind_gen[6], g_ubo_gen[6];   // separate handle and uniform binding generations
static int xubo_sets_impl(int raster_discard, xubo_set *out, int elide, int commit) {
    static struct { const vkshader_t *s; int n; uint8_t i[16]; } xl[3];
    static struct { const vkshader_t *s; uint64_t addr, size, ubd, epoch, iova; uint32_t pool, range; } xc[3][16];
    extern uint64_t g_ubd_gen; uint32_t vk_pool_gen(void); uint32_t pg = vk_pool_gen(); int ns = 0;
    if (g_xubo_elide < 0) g_xubo_elide = 1;
    int do_elide = elide && g_xubo_elide && !g_tracing && !g_var_now;
    for (int st = 0; st < 3; st++) { const vkshader_t *s = S.sh[st]; if (!s || (st == 1 && raster_discard)) continue;
        __typeof__(&g_xubo_cache[0]) sc = &g_xubo_cache[st];
        if (!g_tracing && !g_var_now && sc->s == s && sc->ubo == g_ubo_gen[st] && sc->ubd == g_ubd_gen && sc->epoch == g_set_epoch && sc->pool == pg) {
            if (!sc->pk.n) continue;
            if (do_elide && sc->cmd == g_cmd_gen) continue;
            xubo_set *pk = &out[ns++]; memcpy(pk, &sc->pk, offsetof(xubo_set, e) + sc->pk.n * sizeof(xubo_e));
            if (commit) sc->cmd = g_cmd_gen;
            continue;
        }
        if (xl[st].s != s) { xl[st].s = s; xl[st].n = 0; for (int i = 0; i < s->nbind && xl[st].n < 16; i++) if (xubo_dyn(s, i) && s->b[i].reg >= 0 && s->b[i].reg < 16) xl[st].i[xl[st].n++] = (uint8_t)i; }
        if (!xl[st].n) { sc->s = s; sc->ubo = g_ubo_gen[st]; sc->ubd = g_ubd_gen; sc->epoch = g_set_epoch; sc->pool = pg; sc->pk.n = 0; sc->cmd = commit ? g_cmd_gen : 0; continue; }
        xubo_set *pk = &out[ns++]; xubo_e *e = pk->e;
        for (int k = 0; k < xl[st].n; k++) { const dmsv_bind *b = &s->b[xl[st].i[k]]; const p_bind_buf *u = &S.ubo[st][b->reg]; __typeof__(&xc[0][0]) c = &xc[st][b->reg];
            if (c->s != s || c->addr != u->addr || c->size != (uint64_t)u->size || c->ubd != g_ubd_gen || c->epoch != g_set_epoch || c->pool != pg || g_tracing || g_var_now) {
                VkDescriptorBufferInfo bi; cbuf_desc(st, s, b, &bi);
                c->s = s; c->addr = u->addr; c->size = (uint64_t)u->size; c->ubd = g_ubd_gen; c->epoch = g_set_epoch; c->pool = pg; c->iova = xubo_buf_addr(bi.buffer) + bi.offset; c->range = (uint32_t)bi.range; }
            e[k].iova = c->iova; e[k].binding = b->binding; e[k].range = c->range; }
        pk->set = (uint32_t)s->set; pk->n = (uint32_t)xl[st].n;
        if (!g_tracing && !g_var_now) {
            uint32_t pg2 = vk_pool_gen();
            sc->s = s; sc->ubo = g_ubo_gen[st]; sc->ubd = g_ubd_gen; sc->epoch = g_set_epoch; sc->pool = pg2;
            memcpy(&sc->pk, pk, offsetof(xubo_set, e) + pk->n * sizeof(xubo_e));
            sc->cmd = commit ? g_cmd_gen : 0;
        }
    }
    return ns;
}
static inline void xubo_sent_commit(int raster_discard) {
    for (int st = 0; st < 3; st++) {
        const vkshader_t *s = S.sh[st]; if (!s || (st == 1 && raster_discard)) continue;
        if (g_xubo_cache[st].s == s && g_xubo_cache[st].ubo == g_ubo_gen[st]) g_xubo_cache[st].cmd = g_cmd_gen;
    }
}
static void xubo_send(VkCommandBuffer cb, int raster_discard) {
    xubo_set st[3]; int n = xubo_sets_impl(raster_discard, st, 1, 1); void vk_dq_call(VkCommandBuffer, void (*)(VkCommandBuffer, const void *), const void *, uint32_t);
    for (int i = 0; i < n; i++) vk_dq_call(cb, xubo_call, &st[i], 8 + 16 * st[i].n);
}
static int set_memo_get(int st, vkshader_t *s, uint32_t *dofs) {
    set_memo_t *m = set_memo_slot(st, s);
    // why a look-up misses, by the first condition that fails (one line every 2^18 look-ups): other shader in the slot, older submission, other handles, push
    // constants, texture IDs, sampler IDs, pools, base instance; g_memo_why[8]: a buffer of the entry changed; [9]: hits
    { static uint64_t n; extern int g_memo_log; if (!(++n & 0x3ffff) && g_memo_log) VKLOG("set memo look-ups (cumulative): %llu hits; misses: slot %llu, submission %llu, handles %llu, push %llu, texture IDs %llu, sampler IDs %llu, pools %llu, base instance %llu, buffers %llu",
          (unsigned long long)g_memo_why[9], (unsigned long long)g_memo_why[0], (unsigned long long)g_memo_why[1], (unsigned long long)g_memo_why[2], (unsigned long long)g_memo_why[3], (unsigned long long)g_memo_why[4],
          (unsigned long long)g_memo_why[5], (unsigned long long)g_memo_why[6], (unsigned long long)g_memo_why[7], (unsigned long long)g_memo_why[8]); }
    { int why = m->s != s ? 0 : m->epoch != g_set_epoch ? 1 : m->sig != S.bind_sig[st] ? 2 : (m->uses_push && m->push != g_memo_push) ? 3 : m->tex != g_tex_gen ? 4 : m->samp != __atomic_load_n(&g_samp_gen, __ATOMIC_ACQUIRE) ? 5 : m->pool != vk_pool_gen() ? 6 : !g_buffer_memo && m->binst != g_draw_binst ? 7 : -1;
      if (why >= 0) { g_memo_why[why]++; return 0; } }
    int raw_sb = m->ssbo != g_ssbo_gen[st];
    if (raw_sb && !g_buffer_memo) return 0; // original conservative invalidation for controlled A/B
    int cb_changed = !m->no_cbuf && (m->ubo != g_ubo_gen[st] || m->ubd != g_ubd_gen);
    int sb_changed = !m->no_sbuf && raw_sb;
    // Only c0 depends on base instance. Reuse the material across instances even
    // when the driver segment moves, subject to the same descriptor checks as SSBO changes.
    int c0_changed = !m->no_c0 && (raw_sb || m->binst != g_draw_binst);
    if (cb_changed || sb_changed || c0_changed || s->setmemo == 3) {
        for (int c = 0; c < m->ncb; c++) {
            const dmsv_bind *b = &s->b[m->ci[c]]; VkDescriptorBufferInfo d;
            if (b->kind == RK_CBUF && xubo_dyn(s, m->ci[c])) continue;   // (the driver has its address: xubo_send)
            if (b->kind == RK_CBUF && cb_changed) cbuf_desc(st, s, b, &d);
            else if (b->kind == RK_SBUF && sb_changed) { sbuf_desc(st, b, &d); if (m->ci[c] < 64 && ((s->ro_ubo_mask >> m->ci[c]) & 1)) ro_ubo_clamp_range(&d); }
            else if (b->kind == RK_DRV && b->reg == 0 && c0_changed) {
                VkBuffer buf; VkDeviceSize off; drv_shared(st, 0, &buf, &off, 0); d = (VkDescriptorBufferInfo){buf, off, 0x1000};
            } else if (b->kind == RK_GS_CLAIM) d = g_draw_claim.buffer ? g_draw_claim : (VkDescriptorBufferInfo){vk_zero_buffer(), 0, 4};
            else continue;
            uint32_t offset = 0;
            if (s->dyn[m->ci[c]] == 2) offset = storage_dynamic_offset(&d, V.props.limits.minStorageBufferOffsetAlignment);
            else if (s->dyn[m->ci[c]]) { offset = (uint32_t)d.offset; d.offset = 0; } // same dynamic-uniform conversion as collection
            if (d.buffer != m->cd[c].buffer || d.range != m->cd[c].range || d.offset != m->cd[c].offset) { g_memo_why[8]++;
                // which buffer: by kind (constant buffer, storage buffer, driver segment, claim), dynamic or not, and what differed (buffer, range, offset)
                static uint64_t wb[4][3][3], n; int kd = b->kind == RK_CBUF ? 0 : b->kind == RK_SBUF ? 1 : b->kind == RK_DRV ? 2 : 3, dy = s->dyn[m->ci[c]] > 2 ? 2 : s->dyn[m->ci[c]], wh = d.buffer != m->cd[c].buffer ? 0 : d.range != m->cd[c].range ? 1 : 2;
                wb[kd][dy][wh]++; if (!(++n & 0x3ffff)) for (int a = 0; a < 4; a++) for (int e = 0; e < 3; e++) if (wb[a][e][0] + wb[a][e][1] + wb[a][e][2])
                    VKLOG("set memo buffer misses: kind %d (0 constant, 1 storage, 2 driver segment, 3 claim) dynamic %d: buffer %llu, range %llu, offset %llu", a, e, (unsigned long long)wb[a][e][0], (unsigned long long)wb[a][e][1], (unsigned long long)wb[a][e][2]);
                return 0; }
            if (m->cpos[c] != 0xff) m->dofs[m->cpos[c]] = offset;
        }
        m->ubo = g_ubo_gen[st]; m->ubd = g_ubd_gen; m->ssbo = g_ssbo_gen[st]; m->binst = g_draw_binst;
    }
    memcpy(dofs, m->dofs, sizeof *dofs * (size_t)s->ndyn); g_num_um = m->um; g_num_im = m->im; g_smcur[st] = m; g_memo_why[9]++;
    return 1;
}
// Keep the exact effective address and range. A large offset or unexpected alignment remains in the descriptor with dynamic offset zero,
// so an opt-in dynamic-storage layout remains valid even when this individual binding cannot benefit from offset-independent reuse.
// dofs (at least s->ndyn entries): the dynamic offsets of the set's dynamic uniform and storage buffers, in binding order as vkCmdBindDescriptorSets takes them
// indirect_c0 (compute only): a fresh segment for this dispatch's GPU-written counts; never put mutable bytes in drv_shared's content cache (upstream nx2android #206)
static VkDescriptorSet stage_set(int st, vkshader_t *s, uint32_t *dofs, VkDescriptorBufferInfo *indirect_c0) {
    set_profile_t *sp = set_profile_row(st, s);
    // Check before descriptor memo hits: storage/unknown descriptors can write beyond tracked transfer ranges.
    if (vk_readback_ranges()) for (int i = 0; i < s->nbind; i++) {
        int d = s->b[i].desc;
        int k = s->b[i].kind;
        if (k >= RK_MESH_CTL && k <= RK_MESH_IDX) continue;   // the mesh emulation's own buffers (mesh_draw), not pool memory
        if (k == RK_GS_CLAIM) continue;   // host scratch only, never guest pool memory
        if (k == RK_SBUF || k == RK_SBUF_UBO || k == RK_IMG || k == RK_IMG_UBO || k == RK_IMG_TBUF || (k == RK_GMEM_MAP && (s->b[i].flags & 4))) { vk_readback_unknown(); break; }   // (a raw global memory store lands in any pool)
        if (d != RD_UBO && d != RD_SAMPLED && d != RD_TBUF && d != RD_IMAGE && d != RD_SAMPLER) { vk_readback_unknown(); break; }
    }
    int memo = st < 3 && !(g_mrt_active && st == 1) && !g_fs_buffer_collect && !g_x_nosetmemo && !g_tracing && !g_var_now && !g_x_nosetc && !g_x_nodrvc && !g_ubolog_key && g_td_off < 0 && set_memo_ok(s), verify = 0;
    if (sp) sp->eligible += memo != 0;
    uint32_t vd[96]; uint64_t vum = 0, vim = 0;   // verify: what the memo gave
    if (memo && set_memo_get(st, s, dofs)) { static unsigned nv; if (!g_x_setverify || ++nv % 64) { g_set_memo++; if (sp) sp->memo++; return g_smcur[st]->set; }
        verify = 1; memcpy(vd, dofs, sizeof *dofs * (size_t)s->ndyn); vum = g_num_um; vim = g_num_im; }
    uint64_t gtex = g_tex_gen, gsamp = __atomic_load_n(&g_samp_gen, __ATOMIC_ACQUIRE); uint32_t gpool = vk_pool_gen();   // before collecting: a change racing it (game thread) leaves the memo outdated
    VkDescriptorSet set = VK_NULL_HANDLE; struct { uint32_t b, o; int i; } dp[96]; int nd = 0; uint64_t tb0 = tick();
    VkWriteDescriptorSet w[96]; VkDescriptorBufferInfo bi[96]; VkDescriptorImageInfo ii[96 * 4]; VkBufferView bv[96]; uint32_t nw = 0, nii = 0;
    int ncb = 0; uint8_t mci[MEMO_CB]; VkDescriptorBufferInfo mcd[MEMO_CB];   // normalized buffer dependencies, for the memo
    g_num_um = g_num_im = 0;
    int dynslots = 0;
    if (DM_GAME_TEX_DYN_SLOTS) for (int j = 0; j < s->nbind; j++)
        if (s->b[j].kind == RK_TEXD || s->b[j].kind == RK_SAMPD) dynslots = 1;
    for (int i = 0; i < s->nbind && nw < 96; i++) {
        const dmsv_bind *b = &s->b[i]; if (s->tbl[i]) continue;   // in the table set (tbl_set)
        VkWriteDescriptorSet *wr = &w[nw]; memset(wr, 0, sizeof *wr);
        wr->sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; wr->dstSet = set; wr->dstBinding = b->binding; wr->descriptorCount = 1;
        VkBuffer buf; VkDeviceSize off, len;
        switch (b->kind) {
        case RK_GS_CLAIM: bi[nw] = g_draw_claim.buffer ? g_draw_claim : (VkDescriptorBufferInfo){vk_zero_buffer(), 0, 4}; break;
        case RK_SUPPORT: light_diag_support(st, s, &bi[nw]); mrt_support(st, s, &bi[nw]); break;
        case RK_C1: vk_shader_c1(s, &buf, &off, &len); bi[nw] = (VkDescriptorBufferInfo){buf, off, len}; break;
        case RK_CBUF: if (xubo_dyn(s, i)) bi[nw] = (VkDescriptorBufferInfo){vk_zero_buffer(), 0, 65536}; else cbuf_desc(st, s, b, &bi[nw]); break;   // (xubo_send gives the driver the real one)
        case RK_DRV: {
            if (indirect_c0 && st == 5 && b->reg == 0) {
                if (!indirect_c0->buffer) {   // several bindings of c0 in one shader share this dispatch's segment
                    uint8_t *d = vk_scratch(0x1000, V.props.limits.minUniformBufferOffsetAlignment, &indirect_c0->buffer, &indirect_c0->offset);
                    drv_segment(st, 0, d, dynslots); indirect_c0->range = 0x1000;
                }
                bi[nw] = *indirect_c0;   // retain the real offset before dynamic descriptors move it into dofs
            } else {
                VkBuffer sb; VkDeviceSize so; drv_shared(st, b->reg, &sb, &so, dynslots);
                bi[nw] = (VkDescriptorBufferInfo){sb, so, 0x1000};
            }
            break; }
        // Raw stores use the pool table and, on Metal, log the pool they wrote. Android does not consume that log and keeps conservative readback tracking above.
        // GlobalToStorage skips AtomicOr when the pool's bit is set; an immutable all-set bitmap avoids that unused atomic and per-set allocation/clear.
        // Real stores and atomics run after the log guard, unchanged. DM_VK_GMEM_LOG=1 restores the cleared logs for comparison.
        case RK_GMEM_MAP: { VkDeviceSize n; VkBuffer gb = vk_gmem_map(&n); bi[nw] = (VkDescriptorBufferInfo){gb, 0, n}; break; }
        case RK_GMEM_LOG: {
            VkDeviceSize n = DMSH_GMEM_MAP_ENTRIES / 8;
            if (g_gmem_log) { VkBuffer lb; VkDeviceSize lo; uint8_t *z = vk_scratch(n, SB_ALIGN, &lb, &lo); memset(z, 0, n); bi[nw] = (VkDescriptorBufferInfo){lb, lo, n}; }
            else bi[nw] = (VkDescriptorBufferInfo){vk_gmem_log_disabled(), 0, n};
            break;
        }
        case RK_MESH_CTL: case RK_MESH_TASKOUT: case RK_MESH_LAUNCH: case RK_MESH_VTX: case RK_MESH_IDX: {   // the mesh emulation's buffers of the draw being replayed (mesh_draw sets g_mesh before each kernel)
            const mesh_buf *mb = b->kind == RK_MESH_CTL ? &g_mesh.ctl : b->kind == RK_MESH_TASKOUT ? &g_mesh.taskout : b->kind == RK_MESH_LAUNCH ? &g_mesh.launch : b->kind == RK_MESH_VTX ? &g_mesh.vtx : &g_mesh.idx;
            bi[nw] = mb->b ? (VkDescriptorBufferInfo){mb->b, mb->off, mb->len} : (VkDescriptorBufferInfo){vk_zero_buffer(), 0, 65536}; break; }
        case RK_SBUF: case RK_UBO_PTR: case RK_SBUF_UBO: sbuf_desc(st, b, &bi[nw]); break;
        case RK_TEX: case RK_TEX_UBO: case RK_TEX_C2A: {
            int cnt = b->count ? b->count : 32;
            // Twelve 32-entry arrays fill ii; even a scalar after them needs a capacity check, never a truncated write.
            if (nii + (uint32_t)cnt > sizeof ii / sizeof *ii) die("[RED] [vk] image descriptor array exceeds capacity");
            for (int k = 0; k < cnt; k++) {
                uint64_t h = b->kind == RK_TEX ? vk_tex_slot_handle(S.tex[st], S.img[st], (unsigned)b->reg) :
                             b->kind == RK_TEX_UBO ? mem_handle(ubo_word(st, b->reg, b->off + (int)dmsv_rec_off((b->flags & DMSV_REC) ? b->samp_arg : 0, (uint32_t)k))) : (b->off >= 0 ? c2_handle(st, b->off + 8 * k) : 0);
                g_tex_sseq = b->kind == RK_TEX && b->reg >= 0 && b->reg < 256 ? S.tex_sseq[st][b->reg] : 0;
                int num = tex_desc_for(st, b, h, &ii[nii + k], 0);
                if(g_native_compiling)nc_observe_texture(st,b,h,&ii[nii+k],num);
                fs_trace_texture_note(st, b, h, &ii[nii + k], g_desc_im);
                if (num && i < 64) { if (num == 1) g_num_um |= 1ull << i; else g_num_im |= 1ull << i; }
            }
            wr->pImageInfo = &ii[nii]; nii += (uint32_t)cnt; wr->descriptorCount = (uint32_t)cnt; wr->descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; nw++;
            continue; }
        case RK_TEXD: case RK_SAMPD: {
            int cnt = b->count ? b->count : 32;
            if (cnt > 32 || nii + (uint32_t)cnt > sizeof ii / sizeof *ii) die("[RED] [vk] dynamic texture array exceeds capacity");
            for (int k = 0; k < cnt; k++) {
                VkDescriptorImageInfo *di = &ii[nii + k]; memset(di, 0, sizeof *di);
                if (b->kind == RK_SAMPD) {
                    di->sampler = samp_dynamic_slot(st, k, dynslots);
                    if (!di->sampler) di->sampler = vk_dummy_sampler();
                } else {
                    uint64_t h = dynslots ? (S.tex[st][k] ? S.tex[st][k] : S.tex[st][128+k]) : 0;
                    const view_t *v = NULL; const tex_t *t = NULL;
                    int tid = (int)(h & 0xfffff), fits = 0;
                    if (tid && vk_tex_by_id(tid, &v, &t) && t) {
                        int target = v && v->set_target ? v->target : t->d.target;
                        fits = b->dim == 3 ? (t->d.width == t->d.height && (target == 8 || target == 9 || (target == 4 && t->d.depth >= 6))) :
                               b->dim == 2 ? target == 2 : b->dim == 1 ? (target == 1 || target == 4 || target == 8 || target == 9) : (target == 0 || target == 3);
                        if (view_num(t, v)) fits = 0; // these arrays declare floating-point texels
                    }
                    dmsv_bind vb = *b; vb.samp = RS_TEX;
                    tex_desc_for(st, &vb, fits ? h : 0, di, 0);
                    di->sampler = VK_NULL_HANDLE; // separate sampled image, not combined
                }
            }
            if (dynslots) { static int noted; if (!noted++) VKLOG("dynamic texture slot arrays enabled (32 entries)"); }
            wr->pImageInfo = &ii[nii]; nii += (uint32_t)cnt; wr->descriptorCount = (uint32_t)cnt;
            wr->descriptorType = b->kind == RK_TEXD ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLER;
            nw++; continue;
        }
        case RK_IMG: case RK_IMG_UBO: {
            if (nii >= sizeof ii / sizeof *ii) die("[RED] [vk] storage image descriptor exceeds capacity");
            uint64_t h = b->kind == RK_IMG ? (b->reg >= 0 && b->reg < 32 ? S.img[st][b->reg] : 0) : mem_handle(ubo_word(st, b->reg, b->off));
            int num = tex_desc_for(st, b, h, &ii[nii], 1);
            if (i < 64) { if (num == 1) g_num_um |= 1ull << i; else if (num == 2) g_num_im |= 1ull << i; }   // image reads/stores preserve the registered view's integer words
            wr->pImageInfo = &ii[nii++]; wr->descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; nw++;
            continue; }
        case RK_TBUF: case RK_TBUF_UBO: case RK_IMG_TBUF: {
            uint64_t h = b->kind == RK_TBUF ? vk_tex_slot_handle(S.tex[st], S.img[st], (unsigned)b->reg) : b->kind == RK_IMG_TBUF ? (b->reg >= 0 && b->reg < 32 ? S.img[st][b->reg] : 0) : mem_handle(ubo_word(st, b->reg, b->off));
            const view_t *v; const tex_t *t = NULL; int tid = (int)(h & 0xfffff);
            bv[nw] = tid && vk_tex_by_id(tid, &v, &t) && t && t->d.target == NVN_TEXTURE_TARGET_BUFFER ? vk_tbuf_view(t, b->kind == RK_IMG_TBUF) : VK_NULL_HANDLE;
            if ((g_tracing && g_x_tracepass >= 0) || (st == 5 && g_x_tracepass == -2)) VKLOG("  texel buffer binding %d (kind %d, cbuf %d +%d): handle %#llx → %s format %#x, %u elements at %#llx%s", b->binding, b->kind, b->reg, b->off,
                (unsigned long long)h, t ? "texture" : "no texture", t ? t->d.format : 0, t ? t->d.width : 0, t ? (unsigned long long)(uintptr_t)t->mem : 0ull, bv[nw] ? "" : " (the dummy: zeros)");
            if (!bv[nw]) bv[nw] = vk_dummy_tbuf(b->kind == RK_IMG_TBUF);
            else if (i < 64) { int num = view_num(t, NULL); if (num == 1) g_num_um |= 1ull << i; else if (num == 2) g_num_im |= 1ull << i; }   // texel buffers read and write their words alike (storage ones too: gfx_vk_shader.c spv_int_images)
            wr->pTexelBufferView = &bv[nw]; wr->descriptorType = b->kind == RK_IMG_TBUF ? VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER; nw++;
            continue; }
        default: {   // unknown: the descriptor type it was declared with, filled with what reads zero
            if (b->desc == RD_UBO || b->desc == RD_SSBO) bi[nw] = (VkDescriptorBufferInfo){vk_zero_buffer(), 0, 65536};
            else if (b->desc == RD_SAMPLED || b->desc == RD_STORAGE) {
                int cnt = b->count ? b->count : 32;
                if (nii + (uint32_t)cnt > sizeof ii / sizeof *ii) die("[RED] [vk] fallback image descriptor array exceeds capacity");
                ii[nii] = (VkDescriptorImageInfo){b->desc == RD_SAMPLED ? vk_dummy_sampler() : VK_NULL_HANDLE, vk_dummy_view(b->dim == 0xff ? 1 : b->dim, b->flags & 1, (b->flags & 2) != 0, b->desc == RD_STORAGE, 0), VK_IMAGE_LAYOUT_GENERAL};
                for (int k = 1; k < cnt; k++) ii[nii + k] = ii[nii];
                wr->pImageInfo = &ii[nii]; nii += (uint32_t)cnt; wr->descriptorCount = (uint32_t)cnt;
                wr->descriptorType = b->desc == RD_SAMPLED ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; nw++; continue;
            } else if (b->desc == RD_TBUF || b->desc == RD_STORAGE_TBUF) { bv[nw] = vk_dummy_tbuf(b->desc == RD_STORAGE_TBUF); wr->pTexelBufferView = &bv[nw];
                wr->descriptorType = b->desc == RD_TBUF ? VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER; nw++; continue; }
            else continue;
        }
        }
        if ((st == 5 && g_cs_buffer_collect) || (st < 3 && g_fs_buffer_collect))
            cs_trace_buffer_note(st, s->key, b, &bi[nw]); // actual offset before dynamic normalization
        int ro_ubo = i < 64 && ((s->ro_ubo_mask >> i) & 1);
        if (ro_ubo) {
            if (b->kind == RK_SBUF && b->reg >= 0 && b->reg < 16 && (S.ssbo[st][b->reg].addr & 15))
                VKRED_ONCE(95, "DM_SPV_RO_SSBO_UBO: unaligned SSBO addr %#llx (slot %d)", (unsigned long long)S.ssbo[st][b->reg].addr, b->reg);
            ro_ubo_clamp_range(&bi[nw]);
        }
        wr->pBufferInfo = &bi[nw]; wr->descriptorType = (b->desc == RD_SSBO && !ro_ubo) ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        if (s->dyn[i]) {   // the offset goes to the bind, so the set's content (and its reuse) does not depend on it
            uint32_t offset;
            if (s->dyn[i] == 2) { offset = storage_dynamic_offset(&bi[nw], V.props.limits.minStorageBufferOffsetAlignment); wr->descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC; }
            else { if (bi[nw].offset > UINT32_MAX) VKRED_ONCE(42, "dynamic uniform buffer offset past 4 GB");
                offset = (uint32_t)bi[nw].offset; bi[nw].offset = 0; wr->descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC; }
            int j = nd++; while (j > 0 && dp[j - 1].b > b->binding) { dp[j] = dp[j - 1]; j--; }
            dp[j].b = b->binding; dp[j].o = offset; dp[j].i = i;
        }
        if (memo_buffer(b) && !(b->kind == RK_CBUF && xubo_dyn(s, i)) && ncb < MEMO_CB) { mci[ncb] = (uint8_t)i; mcd[ncb++] = bi[nw]; }
        nw++;
    }
    for (int j = 0; j < nd; j++) dofs[j] = dp[j].o;
    if (g_tracing || g_up_native_trace) for (int j = 0; j < nd; j++) VKLOG("  stage %d binding %u: dynamic offset %u", st, dp[j].b, dp[j].o);
    if (g_tracing || g_up_native_trace) for (uint32_t i = 0; i < nw; i++) {   // the refused draw (bisection): every descriptor it is given
        const VkWriteDescriptorSet *x = &w[i];
        if (x->pBufferInfo) VKLOG("  stage %d binding %u type %d: buffer %p +%llu size %llu", st, x->dstBinding, x->descriptorType, (void *)x->pBufferInfo->buffer, (unsigned long long)x->pBufferInfo->offset, (unsigned long long)x->pBufferInfo->range);
        else if (x->pImageInfo) for (uint32_t k = 0; k < x->descriptorCount && k < 4; k++) VKLOG("  stage %d binding %u[%u] type %d: view %p sampler %p", st, x->dstBinding, k, x->descriptorType, (void *)x->pImageInfo[k].imageView, (void *)x->pImageInfo[k].sampler);
        else if (x->pTexelBufferView) VKLOG("  stage %d binding %u type %d: texel buffer view %p", st, x->dstBinding, x->descriptorType, (void *)x->pTexelBufferView[0]);
    }
    // the set's content, then an earlier identical set of this submission or a new one
    uint64_t tb1 = tick(); g_ns_set_build += tb1 - tb0; if (sp) { sp->collected++; sp->collect_ns += tb1 - tb0; }
    uint64_t h = fnv(0xcbf29ce484222325ull, &s->dsl, sizeof s->dsl);
    for (uint32_t i = 0; i < nw; i++) {
        const VkWriteDescriptorSet *x = &w[i];
        // Two whole-word mixes instead of twelve serial byte steps. Keep every
        // bit of all three fields, independent of VkWriteDescriptorSet padding.
        uint64_t header[] = {x->dstBinding | ((uint64_t)x->descriptorType << 32), x->descriptorCount};
        h = fnv(h, header, sizeof header);
        if (x->pBufferInfo) h = fnv(h, x->pBufferInfo, sizeof *x->pBufferInfo);
        else if (x->pImageInfo) for (uint32_t j = 0; j < x->descriptorCount; j++) {
            const VkDescriptorImageInfo *im = &x->pImageInfo[j];
            // Vulkan fields only: imageLayout can be followed by uninitialized C padding.
            // Three whole words retain the fast hash path without depending on those bytes.
            uint64_t fields[] = {(uint64_t)im->sampler, (uint64_t)im->imageView, (uint64_t)im->imageLayout};
            h = fnv(h, fields, sizeof fields);
        }
        else if (x->pTexelBufferView) h = fnv(h, x->pTexelBufferView, sizeof *x->pTexelBufferView);
    }
    if (g_fstorage_collecting && st < 3) g_fstorage_verify_hash[st] = h;
    unsigned k = (unsigned)(h % SETC); uint64_t tb2 = tick(); g_ns_set_hash += tb2 - tb1; if (sp) sp->hash_ns += tb2 - tb1;
    if (g_setc[k].epoch == g_set_epoch && g_setc[k].h == h && g_setc[k].l == s->dsl && !g_tracing && !g_x_nosetc && !(g_x_nosetc_bits & (st >= 3 ? 2 : 4))) { g_set_hits++; if (sp) sp->hits++; set = g_setc[k].set; }
    else { set = vk_alloc_set(s->dsl); g_set_new++; if (sp) sp->fresh++;
        for (uint32_t i = 0; i < nw; i++) w[i].dstSet = set;
        vkUpdateDescriptorSets(V.dev, nw, w, 0, NULL);
        g_setc[k].h = h; g_setc[k].epoch = g_set_epoch; g_setc[k].l = s->dsl; g_setc[k].set = set; uint64_t elapsed = tick() - tb2; g_ns_set_new += elapsed; if (sp) sp->new_ns += elapsed; }
    // verify: the same content (hash), integer-texel bindings and dynamic offsets as the memo gave. A lone difference in dofs alone can be a driver segment
    // copied again after its g_drvc entry was taken by another (the memo's copy is as good); anything repeated is a dependency the memo misses
    if (verify && (h != g_smcur[st]->h || g_num_um != vum || g_num_im != vim || memcmp(vd, dofs, sizeof *dofs * (size_t)s->ndyn))) { g_set_memo_bad++; static int n;
        if (n++ < 20) VKLOG("[RED] descriptor set memo: stage %d shader %016llx: a fresh set differs from the memo's (hash %016llx / %016llx, um %#llx / %#llx, im %#llx / %#llx, dynamic offsets %s)", st, (unsigned long long)s->key,
                            (unsigned long long)h, (unsigned long long)g_smcur[st]->h, (unsigned long long)g_num_um, (unsigned long long)vum, (unsigned long long)g_num_im, (unsigned long long)vim, memcmp(vd, dofs, sizeof *dofs * (size_t)s->ndyn) ? "differ" : "same"); }
    if (st < 3) g_smsaved[st] = NULL;
    if (memo) { set_memo_t *m = set_memo_slot(st, s);   // (set_memo_ok: at most MEMO_CB constant buffers)
        m->sig = S.bind_sig[st]; m->push = g_memo_push; m->uses_push = 0; for (int i = 0; i < s->nbind; i++) if (s->b[i].kind == RK_DRV && s->b[i].reg == DMSH_PUSH_BANK) m->uses_push = 1;
        if (g_coll_st == st) { m->nimg = g_stn[st]; memcpy(m->img, g_stimg[st], sizeof(stimg_t) * (size_t)(g_stn[st] > 32 ? 32 : g_stn[st])); } else m->nimg = 33;   // (33: not collected with its images: the checks take it for too many)
        g_smsaved[st] = m; if (g_smown[st] == m) g_smown[st] = NULL;
        m->s = s; m->epoch = g_set_epoch; m->bind = g_bind_gen[st]; m->ssbo = g_ssbo_gen[st]; m->ubo = g_ubo_gen[st]; m->ubd = g_ubd_gen; m->tex = gtex; m->samp = gsamp; m->pool = gpool; m->binst = g_draw_binst;
        m->h = h; m->um = g_num_um; m->im = g_num_im; m->set = set; memcpy(m->dofs, dofs, sizeof *dofs * (size_t)s->ndyn); m->ncb = ncb; memcpy(m->ci, mci, (size_t)ncb); memcpy(m->cd, mcd, sizeof *mcd * (size_t)ncb);
        m->no_cbuf = m->no_sbuf = m->no_c0 = 1;
        for (int c = 0; c < ncb; c++) {
            const dmsv_bind *mb = &s->b[mci[c]];
            if (mb->kind == RK_CBUF) m->no_cbuf = 0;
            else if (mb->kind == RK_SBUF) m->no_sbuf = 0;
            else if (mb->kind == RK_DRV && mb->reg == 0) m->no_c0 = 0;
            m->cpos[c] = 0xff; for (int j = 0; j < nd; j++) if (dp[j].i == mci[c]) m->cpos[c] = (uint8_t)j;
        } }
    return set;
}

// ---------------- texture tables (gfx_vk.h: set 0 of every graphics pipeline layout) ----------------
// The set for the handles a stage's table reads: element k of each slot's array is the texture of the handle word at off + 8k of the stage's uniform buffer reg, through a view of
// the slot's kind (2D, 2D array, cube; what does not fit the kind, or has integer texels, gets the dummy), up to the buffer's bound size and the table's length; the rest dummies.
// Sets are kept per submission by the handles' hash (and the texture, sampler and pool generations), as stage_set's are; a draw's set is bound only when it differs from the last
// bound (draw). DM_VK_TBL_N=0 leaves the arrays in the stages' sets as before
// The texture and sampler pool tables (gfx_vk.h RK_TEXP / RK_SAMPP) share the set: element k of each kind's sampled-image array is the texture registered under ID k (the bound
// pool's base added, mem_handle) through a view of the kind, the dummy where none fits or the texels are integers; element k of the sampler array is sampler ID k. Written when a
// stage of the draw reads a pool (pool), from the registries as they are, and kept by the same cache: a set lives as long as no texture or sampler registration changes
// tbl[] is the actual remapping selected by shader.c, including every pool kind used by a stage.
// Mesh/task kernels have no table set (shader.c rejects pool bindings there); their raster pass uses prepare_draw.
static unsigned tbl_kinds(const vkshader_t *s) {
    unsigned kinds = 0;
    if (s) for (int i = 0; i < s->nbind && i < 96; i++)
        if (s->tbl[i] > 0 && s->tbl[i] <= SET0_BINDINGS) kinds |= 1u << (s->tbl[i] - 1);
    return kinds;
}
// ---------------- the texture pool read marks (DM_VK_POOL_MARK=1, start-up; off unless set) ----------------
// The pool tables (tbl_ring, tbl_set) hold every registered texture ID, and their fills give each ID with contents an image (vk_tex_pool_ok 1, 64 a fill) and count that image
// as drawn at every fill (gfx_vk_tex.c vk_tex_: vkimg_t.used), whether a shader ever reads the ID or not. Ocarina of Time registers whole scenes: in Kokiri Forest (Odin 3,
// 2026-11-11) 5,957 images of 2.85 GB stood at the 3,072 MB image budget (DM_VK_IMAGE_BUDGET_MB), PSS 7.8 GB with 1.1 GB swapped, and the budget logged "none old enough to
// drop": each image had just been filled. With the marks every shader that indexes the texture pool stores 1 at each ID it reads (gfx_vk_shader.c spv_pool_mark) into one
// host-visible buffer of a word per ID (set 0's POOL_MARK_B, a plain storage buffer), and at each submission's start its words are folded into each ID's last read (a
// present) and cleared (vk_pool_mark_fold). The buffer is shared by the submissions in flight, so a fold may see a mark one submission early or one fold late (the
// GPU's store of 1 can land between the fold's read of a 1 and its clear: that ID was just counted as read anyway); a mark is only ever 1, so nothing else can be misread.
// It was one slice per submission slot, picked by a dynamic offset (cb715ba8d): a set with a dynamic descriptor is copied whole into the command stream at each bind on
// Adreno, and set 0 is 131,074 images, 6,144 combined samplers and 4,096 samplers, about 38 MB a bind. Ocarina of Time's first Kokiri frames (pm2, Odin 3, 2026-11-11)
// mapped 850-1,260 MB of command memory a submission, each slot's command buffers kept their largest, and the driver's command buffers held 4.5 GB (253 MB without the
// marks) before the low-memory killer. Without a dynamic descriptor set 0 is bound by reference, as it was before the marks. Upstream (droidplay-core de4e11e80) copies the read IDs back for the same end; here the host reads them in place.
//   - a fill gives an ID its first image only if a shader read it in the last MARK_RECENT presents; an unread one gets the dummy, as one without contents does. Its first read
//     brings it in: IDs read for the first time, or again after MARK_RECENT presents unread, go to a log that the ring's patches take (pool_mark_take) and that tbl_set's
//     cache counts as a texture generation (pool_mark_gen). That first read draws the dummy for a frame or two (counted in the periodic line: "began to be read");
//   - a fill counts an image as drawn only for an ID read lately (vk_tex_pool_cold), and the fold counts the images of the IDs read as drawn (vk_tex_touch_ids, once in
//     MARK_TOUCH presents an ID), so the texture budget keeps what the shaders read and can drop the rest (gfx_vk_budget.c);
//   - the pool prefetch (DM_VK_POOL_PREFETCH) makes first uses only for IDs read at least once.
// A shader whose reads could not be marked (gfx_vk_shader.c pool_mark_give_up) leaves the marks deciding nothing for the rest of the run (vk_pool_mark_partial). Without the
// switch none of this runs and set 0, the shaders, the binds and the fills are as before
enum { MARK_RECENT = 120, MARK_TOUCH = 16, MARK_LOG = 16384, MARK_LOG_EVERY = 600 };
static struct { int on, np, coherent; VkBuffer b; VkDeviceMemory m; uint32_t *p; uint32_t *last, *touched, *log; int *warm, *touch;
                uint64_t seq, reads, subs, warms, touches, cold, ns, logged, binds, lbinds, lsubs, lmapped; } g_mk = {.on = -1};
// Fold the words m (np of them, nonzero: read) into last[] (the present + 1 each pool index was last read at) and clear them. Indices read for the first time,
// or again after MARK_RECENT presents unread, go to warm[]; those whose image was last counted as drawn MARK_TOUCH or more presents ago to touch[] (both np long). Returns the
// indices read
static int pool_mark_scan(uint32_t *m, int np, uint32_t now, uint32_t *last, uint32_t *touched, int *warm, int *nwarm, int *touch, int *ntouch) {
    int reads = 0, nw = 0, nt = 0;
    for (int k = 0; k < np; k += 2) {
        if (k + 1 < np) { uint64_t two; memcpy(&two, m + k, 8); if (!two) continue; }   // (two words at a time: most IDs are not read)
        for (int j = k; j < k + 2 && j < np; j++) { if (!m[j]) continue; m[j] = 0; reads++;
            uint32_t l = __atomic_load_n(&last[j], __ATOMIC_RELAXED); if (!l || now - l > MARK_RECENT) warm[nw++] = j;
            if (l != now) __atomic_store_n(&last[j], now, __ATOMIC_RELAXED);
            if (!touched[j] || now - touched[j] >= MARK_TOUCH) { touched[j] = now; touch[nt++] = j; } } }
    *nwarm = nw; *ntouch = nt; return reads;
}
static void pool_mark_init(void) {
    if (!vk_pool_mark_on()) { __atomic_store_n(&g_mk.on, 0, __ATOMIC_RELEASE); return; }
    int np = vk_pool_n(); VkDeviceSize size = (VkDeviceSize)np * 4;
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE};
    VKCHK(vkCreateBuffer(V.dev, &bi, NULL, &g_mk.b)); VkMemoryRequirements rq; vkGetBufferMemoryRequirements(V.dev, g_mk.b, &rq);
    // host-cached memory where there is some: the fold reads the whole np words (256 KB at 65,536 IDs) at each submission, slow from uncached memory
    uint32_t t = vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0);
    if (t == UINT32_MAX) t = vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    if (t == UINT32_MAX) die("[vk] pool read marks: no host-visible memory for their buffer");
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, rq.size, t};
    vk_mem_tag = "pool marks"; VKCHK(vkAllocateMemory(V.dev, &ai, NULL, &g_mk.m)); vk_mem_tag = NULL; VKCHK(vkBindBufferMemory(V.dev, g_mk.b, g_mk.m, 0));
    void *p; VKCHK(vkMapMemory(V.dev, g_mk.m, 0, VK_WHOLE_SIZE, 0, &p)); g_mk.p = p; memset(p, 0, (size_t)size);
    g_mk.coherent = (V.mem.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    if (!g_mk.coherent) { VkMappedMemoryRange mr = {VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, g_mk.m, 0, VK_WHOLE_SIZE}; VKCHK(vkFlushMappedMemoryRanges(V.dev, 1, &mr)); }
    g_mk.last = calloc((size_t)np, 4); g_mk.touched = calloc((size_t)np, 4); g_mk.log = calloc(MARK_LOG, 4); g_mk.warm = calloc((size_t)np, sizeof(int)); g_mk.touch = calloc((size_t)np, sizeof(int));
    if (!g_mk.last || !g_mk.touched || !g_mk.log || !g_mk.warm || !g_mk.touch) die("[vk] pool read marks: out of memory");
    g_mk.np = np;
    VKLOG("pool read marks: %d texture IDs, %.2f MB of host-%s memory (DM_VK_POOL_MARK); an ID gets an image from the pool tables once a shader read it in the last %d presents",
          np, size / 1048576.0, g_mk.coherent ? "coherent" : "cached", MARK_RECENT);
    __atomic_store_n(&g_mk.on, 1, __ATOMIC_RELEASE);
}
static int pool_mark_ready(void) {   // the marks are on (their buffer made at the first call)
    int on = __atomic_load_n(&g_mk.on, __ATOMIC_ACQUIRE); if (on >= 0) return on;
    static pthread_once_t once = PTHREAD_ONCE_INIT; pthread_once(&once, pool_mark_init); return __atomic_load_n(&g_mk.on, __ATOMIC_ACQUIRE) == 1;
}
// may the pool tables give pool index k an image and count it as drawn: a shader read it in the last MARK_RECENT presents (1 without the marks, or with them partial)
static int pool_mark_warm(int k) {
    if (!pool_mark_ready() || vk_pool_mark_partial() || k < 0 || k >= g_mk.np) return 1;
    uint32_t l = __atomic_load_n(&g_mk.last[k], __ATOMIC_RELAXED); if (l && (uint32_t)g_tex_frame + 1 - l <= MARK_RECENT) return 1;
    g_mk.cold++; return 0;
}
static int pool_mark_seen(int k) {   // has a shader ever read pool index k (the pool prefetch's IDs; 1 without the marks, or with them partial)
    if (!pool_mark_ready() || vk_pool_mark_partial() || k < 0 || k >= g_mk.np) return 1;
    return __atomic_load_n(&g_mk.last[k], __ATOMIC_RELAXED) != 0;
}
static int pool_mark_real(void) { return pool_mark_ready() && !vk_pool_mark_partial(); }   // the marks decide (on, and not given up): pool_mark_warm's answer is a shader's read
void vk_tex_pool_read(int read);
// IDs that began to be read so far (a log position; 0 without the marks): the ring's sets and tbl_set's cache take them again when it moves
static uint64_t pool_mark_gen(void) { return __atomic_load_n(&g_mk.on, __ATOMIC_ACQUIRE) == 1 ? __atomic_load_n(&g_mk.seq, __ATOMIC_ACQUIRE) : 0; }
// the IDs that began to be read between log positions from and to, added to tids[] (*n of cap used) as registered IDs; -1 when they do not fit or the log has gone past
// from (the set is then written whole)
static int pool_mark_take(uint64_t from, uint64_t to, int *tids, int *n, int cap) {
    if (to - from > MARK_LOG || (uint64_t)(cap - *n) < to - from) return -1;
    for (uint64_t s = from; s < to; s++) tids[(*n)++] = (int)g_mk.log[s % MARK_LOG] + g_pool_tex_base;
    return 0;
}
// a set 0 just allocated: its marks binding, the buffer. 1 write added to *w, 0 without the marks
static int pool_mark_write(VkDescriptorSet set, VkWriteDescriptorSet *w) {
    if (!pool_mark_ready()) return 0;
    static VkDescriptorBufferInfo bi; bi = (VkDescriptorBufferInfo){g_mk.b, 0, (VkDeviceSize)g_mk.np * 4};
    *w = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, POOL_MARK_B, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi, NULL};
    return 1;
}
static void pool_mark_bound(void) { if (__atomic_load_n(&g_mk.on, __ATOMIC_RELAXED) == 1) g_mk.binds++; }   // (set 0 bound: counted for the periodic line)
void vk_pool_mark_fold(void) {
    if (__atomic_load_n(&g_mk.on, __ATOMIC_ACQUIRE) != 1) return;
    uint64_t t0 = tick(); uint32_t *m = g_mk.p; uint32_t now = (uint32_t)g_tex_frame + 1; int nwarm = 0, ntouch = 0;
    VkMappedMemoryRange mr = {VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, g_mk.m, 0, VK_WHOLE_SIZE};
    if (!g_mk.coherent) vkInvalidateMappedMemoryRanges(V.dev, 1, &mr);   // (each submission ends with its writes made visible to the host: gfx_vk_core.c pools_readback_barrier)
    int reads = pool_mark_scan(m, g_mk.np, now, g_mk.last, g_mk.touched, g_mk.warm, &nwarm, g_mk.touch, &ntouch);
    if (!g_mk.coherent) vkFlushMappedMemoryRanges(V.dev, 1, &mr);        // the cleared words
    for (int q = 0; q < 2; q++) { int k = g_idlog[q]; static uint32_t seen[2], nl; if (k >= 0 && k < g_mk.np && g_mk.last[k] != seen[q] && nl < 300) { nl++;
        int warmed = 0; for (int i = 0; i < nwarm; i++) warmed |= g_mk.warm[i] == k; seen[q] = g_mk.last[k];
        VKLOG("[idlog] present %llu: pool index %d read by a shader (marks), last read %u%s", (unsigned long long)g_tex_frame, k, g_mk.last[k], warmed ? ", logged as beginning to be read" : ""); } }
    for (int i = 0; i < ntouch; i++) g_mk.touch[i] += g_pool_tex_base;
    if (ntouch) vk_tex_touch_ids(g_mk.touch, ntouch);
    uint64_t s = g_mk.seq; for (int i = 0; i < nwarm; i++) g_mk.log[(s + (uint64_t)i) % MARK_LOG] = (uint32_t)g_mk.warm[i];
    __atomic_store_n(&g_mk.seq, s + (uint64_t)nwarm, __ATOMIC_RELEASE);
    g_mk.subs++; g_mk.reads += (uint64_t)reads; g_mk.warms += (uint64_t)nwarm; g_mk.touches += (uint64_t)ntouch; g_mk.ns += tick() - t0;
    { static int said; if (reads && !said++) VKLOG("pool read marks: the first read IDs folded at present %llu: %d IDs read (%llu set 0 binds so far)", (unsigned long long)g_tex_frame, reads, (unsigned long long)g_mk.binds); }
    if (g_tex_frame >= g_mk.logged + MARK_LOG_EVERY) { g_mk.logged = g_tex_frame; int recent = 0, ever = 0;
        for (int k = 0; k < g_mk.np; k++) { uint32_t l = g_mk.last[k]; if (l) { ever++; if (now - l <= MARK_RECENT) recent++; } }
        uint64_t bu, ev, evb, sw; vk_img_budget_stats(&bu, &ev, &evb, &sw);
        // set 0 binds and GPU memory mapped (kgsl) per submission since the last line: with the marks' buffer a plain descriptor they should stay as without the marks
        uint64_t mapped = vk_gpu_mapped(), ds = g_mk.subs - g_mk.lsubs;
        VKLOG("pool read marks: %.1f set 0 binds a submission, GPU memory mapped %.0f MB (%+.2f MB a submission) over the last %llu submissions",
              ds ? (double)(g_mk.binds - g_mk.lbinds) / (double)ds : 0.0, mapped / 1048576.0, ds && g_mk.lmapped ? ((double)mapped - (double)g_mk.lmapped) / 1048576.0 / (double)ds : 0.0, (unsigned long long)ds);
        g_mk.lbinds = g_mk.binds; g_mk.lsubs = g_mk.subs; g_mk.lmapped = mapped;
        VKLOG("pool read marks at present %llu: %d texture IDs read in the last %d presents, %d ever; %llu began to be read (their first reads drew the dummy or a kept image), %llu fill lookups of unread IDs, %llu images counted as drawn by reads; images %.0f MB of the %.0f MB budget (%llu dropped, %.0f MB); %llu submissions folded, %.3f ms a fold%s",
              (unsigned long long)g_tex_frame, recent, MARK_RECENT, ever, (unsigned long long)g_mk.warms, (unsigned long long)g_mk.cold, (unsigned long long)g_mk.touches, vk_img_vkbytes() / 1048576.0, bu / 1048576.0,
              (unsigned long long)ev, evb / 1048576.0, (unsigned long long)g_mk.subs, g_mk.subs ? g_mk.ns / 1e6 / (double)g_mk.subs : 0.0, vk_pool_mark_partial() ? " [RED] partial: the marks decide nothing" : ""); }
}
static struct { uint64_t h, epoch, tex, samp; uint32_t n, pool, kinds; int tex_base, samp_base; VkDescriptorSet set; } g_tblc[64];
static uint64_t g_tbl_builds, g_tbl_hits, g_tbl_binds, g_ns_tbl, g_pool_builds; static uint32_t g_tbl_max_n, g_tbl_max_bytes;
// Pool-only contents may outlive a submission only through the allocator's completed-slot lease.
// No cached native pointers are retained: invalidation drops CPU metadata, never in-flight sets.
// Every hit still refreshes each distinct texture source, including aliases with different serials.
enum { TBL_PERSIST_ENTRIES = 32, TBL_PERSIST_ENTRY_BYTES = 8 << 20, TBL_PERSIST_BYTES = 32 << 20 };
typedef struct { uint64_t tex, samp, pool, kinds, tex_base, samp_base, tex_seq, samp_seq; } tbl_persist_key;
typedef struct { tex_t *v; size_t n, cap; nvn_hmap seen; int valid; uint64_t hash; } tbl_sources;
typedef struct { size_t refs, n; uint64_t hash; tex_t v[]; } tbl_payload;
typedef struct { tbl_persist_key key; VkDescriptorSet set; uint64_t lease, age; tbl_payload *data; } tbl_persist_entry;
static tbl_persist_entry g_tblp[TBL_PERSIST_ENTRIES];
static size_t g_tblp_bytes;
typedef struct { uint64_t attempts, key_miss, shape_miss, lease_miss, stores, invalid, changed, no_lease, budget_evict, replaced, sources, mismatch[5]; } tbl_persist_stats;
static tbl_persist_stats g_tblpd;
static uint64_t g_tblp_age, g_tblp_hits, g_tblp_refresh_ns, g_tblp_refresh_n, g_tblp_fallbacks, g_tbl_full_ns;
static int tbl_persist_enabled(void) { const char *e = getenv("DM_VK_POOL_PERSIST"); return e && atoi(e) != 0; }
static int tbl_persist_identity(tbl_persist_key *key, unsigned kinds) {
    uint64_t tex_seq = 0, samp_seq = 0;
    if (!vk_registry_snapshot(&tex_seq, &samp_seq)) return 0;
    *key = (tbl_persist_key){g_tex_gen, __atomic_load_n(&g_samp_gen, __ATOMIC_ACQUIRE), vk_pool_gen(), kinds,
        (uint32_t)g_pool_tex_base, (uint32_t)g_pool_samp_base, tex_seq, samp_seq};
    return 1;
}
static void tbl_sources_add(tbl_sources *b, const tex_t *t) {
    if (!b->valid || nvn_hm_get(&b->seen, t)) return;
    if (b->n == b->cap) {
        size_t cap = b->cap ? b->cap * 2 : 256;
        if (cap > TBL_PERSIST_ENTRY_BYTES / sizeof *b->v) { b->valid = 0; return; }
        void *v = realloc(b->v, cap * sizeof *b->v);
        if (!v) { b->valid = 0; return; } b->v = v; b->cap = cap;
    }
    b->hash = (b->hash ^ nvn_hm_hash(t, sizeof *t)) * 0x100000001b3ull;
    b->v[b->n++] = *t; nvn_hm_put(&b->seen, t, (void *)1);
}
static void tbl_sources_free(tbl_sources *b) {
    free(b->v); free(b->seen.keys); free(b->seen.vals); memset(b, 0, sizeof *b);
}
static void tbl_payload_release(tbl_payload *data) {
    if (data && !--data->refs) { g_tblp_bytes -= sizeof *data + data->n * sizeof *data->v; free(data); }
}
static void tbl_persist_drop(tbl_persist_entry *e) {
    tbl_payload_release(e->data); memset(e, 0, sizeof *e);
}
// 1: hit, 0: no lease; -1: refresh invalidated descriptors, caller must rewrite the claimed set.
static int tbl_persist_take(const tbl_persist_key *key, VkDescriptorSet *set) {
    const tbl_persist_entry *latest = NULL; int exact = 0; g_tblpd.attempts++;
    for (unsigned i = 0; i < TBL_PERSIST_ENTRIES; i++) {
        tbl_persist_entry *e = &g_tblp[i]; if (!e->lease) continue;
        if (e->key.kinds == key->kinds && e->key.tex_base == key->tex_base && e->key.samp_base == key->samp_base &&
            (!latest || e->age > latest->age)) latest = e;
        if (memcmp(&e->key, key, sizeof *key)) continue;
        exact = 1; if (!vk_descriptor_claim(e->set, e->lease)) continue;
        *set = e->set; uint64_t start = tick(); int ok = 1;
        for (size_t j = 0; j < e->data->n; j++) {
            vkimg_t *im = vk_tex(&e->data->v[j]); g_tblp_refresh_n++;
            if (!im) { ok = 0; break; }
            im->last_use = mtl_last_fence() + 1; vk_texdump_note(im);
        }
        g_tblp_refresh_ns += tick() - start;
        tbl_persist_key now;
        if (!ok || !tbl_persist_identity(&now, (unsigned)key->kinds) || memcmp(key, &now, sizeof now)) {
            vk_descriptor_lease(*set, 1); tbl_persist_drop(e); g_tblp_fallbacks++; return -1;
        }
        e->age = ++g_tblp_age; g_tblp_hits++; return 1;
    }
    if (exact) g_tblpd.lease_miss++;
    else {
        g_tblpd.key_miss++;
        if (!latest) g_tblpd.shape_miss++;
        else {
            g_tblpd.mismatch[0] += latest->key.tex != key->tex;
            g_tblpd.mismatch[1] += latest->key.samp != key->samp;
            g_tblpd.mismatch[2] += latest->key.pool != key->pool;
            g_tblpd.mismatch[3] += latest->key.tex_seq != key->tex_seq;
            g_tblpd.mismatch[4] += latest->key.samp_seq != key->samp_seq;
        }
    }
    return 0;
}
static void tbl_persist_save(const tbl_persist_key *key, VkDescriptorSet set, tbl_sources *b) {
    tbl_persist_key now;
    if (!b->valid) { g_tblpd.invalid++; return; }
    if (!tbl_persist_identity(&now, (unsigned)key->kinds) || memcmp(key, &now, sizeof now)) { g_tblpd.changed++; return; }
    size_t bytes = sizeof(tbl_payload) + b->n * sizeof *b->v; unsigned chosen = 0; tbl_payload *data = NULL;
    // Slots/masks often reference the same source list. Sharing its immutable bytes avoids
    // six slots evicting one another's metadata without increasing the fixed memory budget.
    // Hash only narrows candidates; exact ordered byte equality remains the proof.
    for (unsigned i = 0; i < TBL_PERSIST_ENTRIES; i++) {
        tbl_payload *candidate = g_tblp[i].data;
        if (candidate && candidate->hash == b->hash && candidate->n == b->n &&
            (!b->n || !memcmp(candidate->v, b->v, b->n * sizeof *b->v))) { data = candidate; data->refs++; break; }
    }
    for (unsigned i = 0; i < TBL_PERSIST_ENTRIES; i++) {
        if (g_tblp[i].set == set || !g_tblp[i].lease) { chosen = i; break; }
        if (g_tblp[i].age < g_tblp[chosen].age) chosen = i;
    }
    if (g_tblp[chosen].lease) g_tblpd.replaced++;
    tbl_persist_drop(&g_tblp[chosen]);
    if (!data) {
        while (bytes > TBL_PERSIST_BYTES - g_tblp_bytes) {
            unsigned oldest = 0;
            for (unsigned i = 1; i < TBL_PERSIST_ENTRIES; i++)
                if (g_tblp[i].lease && (!g_tblp[oldest].lease || g_tblp[i].age < g_tblp[oldest].age)) oldest = i;
            if (!g_tblp[oldest].lease) return;
            tbl_persist_drop(&g_tblp[oldest]); g_tblpd.budget_evict++;
        }
        data = malloc(bytes); if (!data) return;
        data->refs = 1; data->n = b->n; data->hash = b->hash;
        if (b->n) memcpy(data->v, b->v, b->n * sizeof *b->v);
        g_tblp_bytes += bytes;
    }
    uint64_t lease = vk_descriptor_lease(set, 0);
    if (!lease) { tbl_payload_release(data); g_tblpd.no_lease++; return; }
    g_tblp[chosen] = (tbl_persist_entry){*key, set, lease, ++g_tblp_age, data};
    g_tblpd.stores++; g_tblpd.sources += b->n;
}
static int g_ring_cold = -1; static uint64_t g_cold_hits, g_cold_turns, g_cold_dups, g_cold_spill, g_cold_max;   // DM_VK_RING_COLD (tbl_ring)
static int g_ring_copy = -1; static uint64_t g_ring_copies, g_ring_copy_ns;   // DM_VK_RING_COPY (tbl_ring)
static int g_ring_wait = -1; static uint64_t g_ring_waits, g_ring_wait_ok, g_ring_wait_ns;   // DM_VK_RING_WAIT (tbl_ring)
static int g_fill_soft = -1, g_fill_soft_now; static uint64_t g_soft_waits;   // DM_VK_FILL_SOFT (tbl_ring)
void vk_table_report(void) {
    static tbl_persist_stats prev;
    if (g_tblpd.attempts != prev.attempts) {
        VKLOG("persistent table decisions (last 600): %llu attempts, %llu key misses (%llu without matching kinds/bases; latest matching-kind differences: texture %llu, sampler %llu, pool %llu, texture snapshot %llu, sampler snapshot %llu), %llu exact-key lease misses; %llu stores averaging %.0f sources, rejected source %llu / changed dependency %llu / lease %llu, metadata evictions budget %llu / replacement %llu",
            (unsigned long long)(g_tblpd.attempts - prev.attempts), (unsigned long long)(g_tblpd.key_miss - prev.key_miss), (unsigned long long)(g_tblpd.shape_miss - prev.shape_miss),
            (unsigned long long)(g_tblpd.mismatch[0] - prev.mismatch[0]), (unsigned long long)(g_tblpd.mismatch[1] - prev.mismatch[1]), (unsigned long long)(g_tblpd.mismatch[2] - prev.mismatch[2]),
            (unsigned long long)(g_tblpd.mismatch[3] - prev.mismatch[3]), (unsigned long long)(g_tblpd.mismatch[4] - prev.mismatch[4]), (unsigned long long)(g_tblpd.lease_miss - prev.lease_miss),
            (unsigned long long)(g_tblpd.stores - prev.stores), g_tblpd.stores > prev.stores ? (double)(g_tblpd.sources - prev.sources) / (double)(g_tblpd.stores - prev.stores) : 0,
            (unsigned long long)(g_tblpd.invalid - prev.invalid), (unsigned long long)(g_tblpd.changed - prev.changed), (unsigned long long)(g_tblpd.no_lease - prev.no_lease),
            (unsigned long long)(g_tblpd.budget_evict - prev.budget_evict), (unsigned long long)(g_tblpd.replaced - prev.replaced));
    }
    prev = g_tblpd;
    static uint64_t builds, hits, persistent, all_ns, full_ns, refresh_ns, refresh_n, fallback;
    { extern uint64_t g_tex_gen_why[4]; VKLOG("texture generation bumps (cumulative): orphan %llu, first use %llu, view drop %llu, registration %llu", (unsigned long long)g_tex_gen_why[0], (unsigned long long)g_tex_gen_why[1], (unsigned long long)g_tex_gen_why[2], (unsigned long long)g_tex_gen_why[3]); }
    VKLOG("pool table ring (cumulative): %llu whole writes, %llu patches (%llu IDs), %llu reuses, %llu times no free set; %.1f ms in all; whole writes %.1f ms (why: first %llu, view drop %llu, registrations %llu, drops %llu, marks %llu, first use %llu), patches %.1f ms (%llu in chunks, %.1f ms; DM_VK_RING_CHUNK=%d)", (unsigned long long)g_ring_full, (unsigned long long)g_ring_patch, (unsigned long long)g_ring_ids, (unsigned long long)g_ring_hits, (unsigned long long)g_ring_none, g_ring_ns / 1e6,
          g_ring_full_ns / 1e6, (unsigned long long)g_ring_why[0], (unsigned long long)g_ring_why[1], (unsigned long long)g_ring_why[2], (unsigned long long)g_ring_why[3], (unsigned long long)g_ring_why[4], (unsigned long long)g_ring_why[5], g_ring_patch_ns / 1e6, (unsigned long long)g_ring_chunks, g_ring_chunk_ns / 1e6, g_ring_chunk);
    { void vk_reg_fast_report(void); vk_reg_fast_report(); }
    if (g_ring_wait > 0) VKLOG("pool table ring waits (cumulative, DM_VK_RING_WAIT=%d ms): %llu times no set was free, %llu of them freed by the wait, %.1f ms waited", g_ring_wait, (unsigned long long)g_ring_waits, (unsigned long long)g_ring_wait_ok, g_ring_wait_ns / 1e6);
    if (g_ring_copy > 0) VKLOG("pool table ring copies (cumulative, DM_VK_RING_COPY): %llu sets brought up from another set instead of written whole, %.1f ms", (unsigned long long)g_ring_copies, g_ring_copy_ns / 1e6);
    if (g_fill_soft > 0) VKLOG("pool table ring soft fills (cumulative, DM_VK_FILL_SOFT): %llu first uses waited for their memory", (unsigned long long)g_soft_waits);
    if (g_ring_cold > 0) VKLOG("pool table ring waiting IDs (cumulative, DM_VK_RING_COLD): cold ones tried on their storage's first use %llu, in turn %llu, moved to the read list %llu; repeats left out %llu; the most waiting cold in one set %llu",
        (unsigned long long)g_cold_hits, (unsigned long long)g_cold_turns, (unsigned long long)g_cold_spill, (unsigned long long)g_cold_dups, (unsigned long long)g_cold_max);
    VKLOG("pool table overflow (cumulative): %llu immutable versions saved, %llu unchanged reuses, %llu fills changed identity; submission-owned storage",
        (unsigned long long)g_tbl_overflow_saved, (unsigned long long)g_tbl_overflow_hits, (unsigned long long)g_tbl_overflow_changed);
    VKLOG("texture tables per frame (last 600): %.2f full builds, %.1f submission hits, %.2f persistent hits; total %.3f ms, build %.3f ms, refresh %.3f ms (%.1f sources), %.2f refresh fallbacks; metadata %.2f MB",
        (g_tbl_builds - builds) / 600.0, (g_tbl_hits - hits) / 600.0, (g_tblp_hits - persistent) / 600.0,
        (g_ns_tbl - all_ns) / 6e8, (g_tbl_full_ns - full_ns) / 6e8, (g_tblp_refresh_ns - refresh_ns) / 6e8,
        (g_tblp_refresh_n - refresh_n) / 600.0, (g_tblp_fallbacks - fallback) / 600.0, g_tblp_bytes / 1048576.0);
    builds = g_tbl_builds; hits = g_tbl_hits; persistent = g_tblp_hits; all_ns = g_ns_tbl; full_ns = g_tbl_full_ns;
    refresh_ns = g_tblp_refresh_ns; refresh_n = g_tblp_refresh_n; fallback = g_tblp_fallbacks;
}
// Trace the immutable set actually used instead of forcing a fresh large allocation per draw.
// Content dependencies still invalidate normally; DM_VK_X_NOSETC remains the explicit cache bypass.
static void tbl_trace(unsigned c, int st, const vkshader_t *s, int reused) {
    if (!g_tracing) return;
    const typeof(g_tblc[0]) *t = &g_tblc[c];
    VKLOG("  table set %p %s: stage %d shader %016llx kinds %#x, %u handles hash %016llx, pool bases %d/%d, epoch %llu generations %llu/%llu/%u",
          (void *)(uintptr_t)t->set, reused ? "reused" : "built", st, (unsigned long long)(s ? s->key : 0), t->kinds, t->n,
          (unsigned long long)t->h, t->tex_base, t->samp_base, (unsigned long long)t->epoch,
          (unsigned long long)t->tex, (unsigned long long)t->samp, t->pool);
}

// ---------------- the pool tables' ring (DM_VK_POOL_RING=0: off) ----------------
// The Mac patches its pool tables (nvn_mtl.m pool_gpu): a change takes only the IDs registered since the table was built. Here a table is one descriptor set of 4 x 65,536 images
// and 4,096 samplers, and tbl_set wrote it whole on every texture registration: Ocarina of Time's Kokiri Forest registers about 130 changed textures a frame, so 2-3 whole tables
// (50-60 ms) a frame, and a fresh 68 MB descriptor pool for each. Instead the ring sets live for the whole run, each with every pool kind and the samplers: a set the GPU is done
// with (its last submission's fence completed, and not bound in the one being recorded) is brought up to date by rewriting only the IDs the registration log names after its
// position (gfx_vk_tex.c vk_reglog_take, the entries visible to the replaying job), and written whole only when an image went or an ID got contents (the view drop, orphan and
// first-use generations), the pool bases changed, the log wrapped or the replay went back to an earlier job. An image whose views went
// (eviction; gfx_vk_tex.c's drop log) has only the IDs that held it written again: Ocarina of Time places each frame's render targets at new offsets of one pool, so images
// go nearly every frame, and every one had the set after it written whole (21 ms on the Odin 3, 4 x 65,536 entries). IDs that read the dummy for lack of
// contents or of first-use budget are retried by later patches, RING_RETRY at a time. Each take marks the images the set holds as used by the submission (eviction waits for it)
enum { RING_N0 = 6, RING_TIDS = 2048, RING_RETRY = 256, RING_DROPS = 4096 };   // (RING_DROPS 1024 before 2026-11-27: a set six submissions behind met more drops than that in a camera turn, 22 whole writes in 75 s)
typedef struct { VkDescriptorSet set; uint64_t fence, logpos, fullgen, sampgen, sampseq, jobpos, dropseq, firstgen, markpos; uint32_t poolgen; int tex_base, samp_base, valid; vkimg_t **img; int *itid; size_t nimg, capimg; int *pend; size_t npend, cappend, pcur;
                 uint8_t *pb, *cb; uint32_t *ch; int *cp; size_t ncp, capcp, ccur; uint64_t fupos; unsigned wkinds; int32_t *kpos; int hw; } ring_slot;   // (wkinds: the pool kinds its last whole write wrote whole)   // (DM_VK_RING_COLD: pb/cb an ID waits in pend / cp, ch its storage hash, fupos the first-use log read to)
// DM_VK_RING_COLD (start-up, default on; 0 = as before). Ocarina of Time's shaders read about a dozen texture IDs through the pool tables (the read marks), yet the ring's waiting
// list held thousands: every ID whose texture had no contents yet (vk_tex_pool_ok 0) waited, many of them more than once (an ID registered again was added again), and every
// real-bind first use anywhere (13,636 in a 4-minute Kokiri walk) had each set try them all again on every kind: 9,911 patches walked 12.4 million entries, 5.4 s, and the
// walks were 30-140 ms of the frames over 50 ms (Odin 3, 2026-11-28). Now an ID waits once (pb), and an ID no shader read lately waits apart (cp): its entry can only become its
// image once that image has had its first use (vk_tex_pool_ok 2), so it is tried again when the first-use log names its storage (ch), and RING_RETRY of them a patch in
// turn as before (pool memory that came back). Its first read comes in through the read marks' log, as before. An ID a shader reads waits and is tried as before
// (g_ring_cold and its counters: declared before vk_table_report)
// DM_VK_POOL_ONESET (start-up; default on with nx2android's Turnip): one table for the whole run, patched in place, as NVN's pools are memory the GPU reads when it runs.
// Turnip's descriptor writes go straight into GPU-visible memory and a draw reads them when it executes, so a table entry changes for the work not yet run, as a Switch's
// pool entry would; a view that goes is freed only when the GPU is done (vk_defer_free_view). The ring exists because a set may not be written while a
// submission holds it, and each new submission (15-28 a frame) took another set and caught up with every registration since it was last written: 455 IDs a patch, 7.5 ms
// of the replay a frame (Ocarina of Time outside Link's house, Odin 3, 2026-11-14)
static int g_ring_one = -1;
// Six sets initially. DM_VK_RING_MAX unset or zero grows on demand. A
// positive limit is useful on memory-constrained devices and for comparisons.
// Only the replay thread owns slot metadata. Moves preserve the set handles
// recorded by earlier draws and the per-slot arrays referenced by each slot.
static ring_slot g_ring_initial[RING_N0], *g_ring = g_ring_initial;
static int g_ring_cap = RING_N0, g_ring_n = RING_N0, g_ring_max = -1;
static uint64_t g_ring_grown;
static int ring_reserve_one(void) {
    if (g_ring_max < 0) {
        const char *e = getenv("DM_VK_RING_MAX");
        char *end = NULL;
        long n = e && *e ? strtol(e, &end, 10) : 0;
        if ((end && *end) || n < 0 || n > INT32_MAX) n = RING_N0;
        g_ring_max = n && n < RING_N0 ? RING_N0 : (int)n;
        VKLOG("pool table ring: grow on demand (DM_VK_RING_MAX=%d, zero is automatic)", g_ring_max);
    }
    if (g_ring_max && g_ring_n >= g_ring_max) return 0;
    if (g_ring_n < g_ring_cap) return 1;
    if (g_ring_cap == INT32_MAX) return 0;
    int cap = g_ring_cap > INT32_MAX / 2 ? INT32_MAX : 2 * g_ring_cap;
    if (g_ring_max && cap > g_ring_max) cap = g_ring_max;
    if ((size_t)cap > SIZE_MAX / sizeof *g_ring) return 0;
    ring_slot *slots = malloc((size_t)cap * sizeof *slots);
    if (!slots) return 0;
    memcpy(slots, g_ring, (size_t)g_ring_n * sizeof *slots);
    if (g_ring != g_ring_initial) free(g_ring);
    g_ring = slots;
    g_ring_cap = cap;
    return 1;
}
static int g_ring_on = -1, g_ring_cur = -1; static uint64_t g_ring_stale;   // (stale: DM_VK_POOL_MARK's reuses of the submission's own set, tbl_ring)
uint64_t vk_reglog_visible_end(uint64_t before); uint64_t vk_reglog_head(void); int vk_reglog_pending(uint64_t p, uint64_t before); uint64_t vk_reglog_take(uint64_t from, uint64_t before, int *tids, int max, int *n);
int vk_alloc_sets_owned(VkDescriptorSetLayout l, int n, VkDescriptorSet *out); unsigned vk_pool_kinds(void); uint64_t nvn_replaying_job(void);
extern uint64_t g_tex_gen_why[4], g_samp_gen;
uint64_t vk_droplog_seq(void); int vk_droplog_take(uint64_t from, const void **out, int max, uint64_t *to);
static uint64_t ring_fullgen(void) { return g_tex_gen_why[0]; }   // (view drops: the drop log; first uses: the waiting IDs)
// One live image tracked per pool index k (kpos[k] -> index in img[]/itid[], or -1): bounds nimg to at most NP (~2k live instead of growing to 8*NP with duplicates)
static int32_t *ring_kpos_ensure(ring_slot *r) {
    int np = vk_pool_n();
    if (!r->kpos) { r->kpos = malloc((size_t)np * sizeof *r->kpos); if (!r->kpos) die("[vk] pool table ring: out of memory");
        memset(r->kpos, 0xff, (size_t)np * sizeof *r->kpos); }
    return r->kpos;
}
static void ring_img_clear(ring_slot *r) {
    int np = vk_pool_n();
    memset(ring_kpos_ensure(r), 0xff, (size_t)np * sizeof *r->kpos);
    r->nimg = 0;
}
static void ring_img_set(ring_slot *r, int k, int tid, vkimg_t *im) {
    int np = vk_pool_n(); if (k < 0 || k >= np) return;
    int32_t *kp = ring_kpos_ensure(r), pos = kp[k];
    if (im) {
        if (pos >= 0) { r->img[pos] = im; r->itid[pos] = tid; return; }
        if (r->nimg == r->capimg) { r->capimg = r->capimg ? 2 * r->capimg : 4096; r->img = realloc(r->img, r->capimg * sizeof *r->img); r->itid = realloc(r->itid, r->capimg * sizeof *r->itid);
            if (!r->img || !r->itid) die("[vk] pool table ring: out of memory"); }
        kp[k] = (int32_t)r->nimg; r->img[r->nimg] = im; r->itid[r->nimg++] = tid;
    } else if (pos >= 0) {
        r->nimg--;
        if ((size_t)pos < r->nimg) { r->img[pos] = r->img[r->nimg]; r->itid[pos] = r->itid[r->nimg];
            int lk = r->itid[pos] - g_pool_tex_base; if (lk >= 0 && lk < np) kp[lk] = pos; }
        kp[k] = -1;
    }
}
// DM_VK_ID_LOG: when it changes, the watched pool index's registry entry, its image and which of the ring's sets hold an image for it
void idlog_state(void) {
    int k = g_idlog[0], tid = k + g_pool_tex_base; const view_t *v = NULL; const tex_t *t = NULL;
    if (!vk_tex_by_id(tid, &v, &t) || !t) { VKLOG("[idlog] state: id %d (pool index %d): not registered", tid, k); return; }
    vkimg_t *im = NULL; VkFormat f; uint32_t smp; VkImageAspectFlags asp; vk_rt_predict(t, v, &f, &smp, &asp, &im);
    VKLOG("[idlog] state at present %llu: id %d (pool index %d, base %d): %ux%ux%u nvn format %#x target %d levels %u flags %#x serial %llu mem %p pool %p+%#llx size %llu; view %s target %d format %d; image %p%s looked %d packaged %d gpu_w %d %ux%u fmt %d levels %u used %llu",
          (unsigned long long)g_tex_frame, tid, k, g_pool_tex_base, t->d.width, t->d.height, t->d.depth, t->d.format, t->d.target, t->d.levels, t->d.flags, (unsigned long long)t->serial, (const void *)t->mem,
          (const void *)t->pool, (unsigned long long)t->off, (unsigned long long)t->L.size, v ? "set" : "none", v && v->set_target ? (int)v->target : -1, v && v->set_format ? (int)v->format : -1,
          (void *)im, im ? "" : " (none)", im ? im->looked : -1, im ? im->packaged : -1, im ? im->gpu_w : -1, im ? im->w : 0, im ? im->h : 0, im ? (int)im->fmt : 0, im ? im->levels : 0, im ? (unsigned long long)im->used : 0ull);
    VKLOG("[idlog] state: ring current %d", g_ring_cur);
}
static int ring_pb_k(ring_slot *r, int tid) {   // the ID's pool index for the slot's bitmaps, allocating them; -1 out of range
    int k = tid - g_pool_tex_base, np = vk_pool_n(); if (k < 0 || k >= np) return -1;
    if (!r->pb) { r->pb = calloc((size_t)np, 1); r->cb = calloc((size_t)np, 1); r->ch = calloc((size_t)np, sizeof *r->ch); if (!r->pb || !r->cb || !r->ch) die("[vk] pool table ring: out of memory"); }
    return k;
}
static void ring_cpend(ring_slot *r, int tid, uint32_t h) {   // an ID no shader reads lately waits for its storage's first use (DM_VK_RING_COLD)
    int k = ring_pb_k(r, tid); if (k < 0) return;
    r->ch[k] = h; if (r->cb[k]) { g_cold_dups++; return; } r->cb[k] = 1;
    if (r->ncp == r->capcp) { r->capcp = r->capcp ? 2 * r->capcp : 1024; r->cp = realloc(r->cp, r->capcp * sizeof *r->cp); }
    r->cp[r->ncp++] = tid; if (r->ncp > g_cold_max) g_cold_max = r->ncp;
}
// DM_VK_RING_COPY (start-up, default on; 0 = as before): a set that would be written whole only because it is new or fell behind the logs (registrations, drops) takes the
// whole contents of the most recently written set instead (vkCopyDescriptorSets, a copy of the driver's descriptor memory), with that set's image list, waiting lists and log
// positions, and is then patched from there as that set would be. A whole write looks up every entry (4 x 65,536 IDs): 23-33 ms each on the Odin 3, the six sets' first writes
// in a row at the world's first frame and about 19 more in a 4-minute walk (2026-11-28). A set whose pool kinds, bases or generation differ is written whole as before
void vk_dq_update_unbound(VkDevice d, uint32_t nw, const VkWriteDescriptorSet *w, uint32_t nc, const VkCopyDescriptorSet *c);   // gfx_vk_dq.c: the ring's sets are named by no queued command
static int ring_copy_from(ring_slot *r, const ring_slot *q, unsigned kinds, int NP, int NS) {
    VkCopyDescriptorSet c[POOL_TEX_SLOTS + 1]; uint32_t n = 0;
    uint32_t copy_n = (uint32_t)NP;
    if (r->valid && r->wkinds == kinds && r->tex_base == q->tex_base && r->samp_base == q->samp_base) {
        int mhw = r->hw > q->hw ? r->hw : q->hw;
        if (mhw < 1) mhw = 1; if (mhw > NP) mhw = NP;
        copy_n = (uint32_t)mhw;
    }
    for (int ps = 0; ps < POOL_TEX_SLOTS; ps++) { uint32_t len = (kinds & (1u << ps)) ? copy_n : 1;
        c[n++] = (VkCopyDescriptorSet){VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET, NULL, q->set, (uint32_t)(POOL_B0 + ps), 0, r->set, (uint32_t)(POOL_B0 + ps), 0, len}; }
    c[n++] = (VkCopyDescriptorSet){VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET, NULL, q->set, POOL_SAMP_B, 0, r->set, POOL_SAMP_B, 0, (uint32_t)NS};
    if (r->capimg < q->nimg) { r->capimg = q->nimg; r->img = realloc(r->img, r->capimg * sizeof *r->img); r->itid = realloc(r->itid, r->capimg * sizeof *r->itid); if (!r->img || !r->itid) die("[vk] pool table ring: out of memory"); }
    if (r->cappend < q->npend) { r->cappend = q->npend; r->pend = realloc(r->pend, r->cappend * sizeof *r->pend); if (!r->pend) die("[vk] pool table ring: out of memory"); }
    if (r->capcp < q->ncp) { r->capcp = q->ncp; r->cp = realloc(r->cp, r->capcp * sizeof *r->cp); if (!r->cp) die("[vk] pool table ring: out of memory"); }
    vk_dq_update_unbound(V.dev, 0, NULL, n, c);
    if (q->nimg) { memcpy(r->img, q->img, q->nimg * sizeof *r->img); memcpy(r->itid, q->itid, q->nimg * sizeof *r->itid); } r->nimg = q->nimg;
    if (q->kpos || r->kpos) { int32_t *kp = ring_kpos_ensure(r);
        if (q->kpos) memcpy(kp, q->kpos, (size_t)NP * sizeof *kp); else memset(kp, 0xff, (size_t)NP * sizeof *kp); }
    for (size_t i = 0; i < q->npend; i++) r->pend[i] = q->pend[(q->pcur + i) % q->npend]; r->npend = q->npend; r->pcur = 0;
    if (q->ncp) memcpy(r->cp, q->cp, q->ncp * sizeof *r->cp); r->ncp = q->ncp; r->ccur = q->ccur;
    if (q->pb || r->pb) { ring_pb_k(r, g_pool_tex_base);
        if (q->pb) { memcpy(r->pb, q->pb, (size_t)NP); memcpy(r->cb, q->cb, (size_t)NP); memcpy(r->ch, q->ch, (size_t)NP * sizeof *r->ch); }
        else { memset(r->pb, 0, (size_t)NP); memset(r->cb, 0, (size_t)NP); } }
    r->logpos = q->logpos; r->fullgen = q->fullgen; r->sampgen = q->sampgen; r->sampseq = q->sampseq; r->poolgen = q->poolgen; r->tex_base = q->tex_base; r->samp_base = q->samp_base;
    r->jobpos = q->jobpos; r->dropseq = q->dropseq; r->firstgen = q->firstgen; r->markpos = q->markpos; r->fupos = q->fupos; r->wkinds = q->wkinds; r->hw = q->hw; r->valid = 1;
    return 1;
}
static void ring_cold_reset(ring_slot *r) { r->ncp = 0; r->ccur = 0; if (r->cb) memset(r->cb, 0, (size_t)vk_pool_n()); }
static void ring_pend_clear(ring_slot *r) { if (r->pb) memset(r->pb, 0, (size_t)vk_pool_n()); }
static void ring_pend(ring_slot *r, int tid) {
    if (g_ring_cold > 0) { int k = ring_pb_k(r, tid); if (k >= 0) { if (r->pb[k]) { g_cold_dups++; return; } r->pb[k] = 1; } }
    if (r->npend == r->cappend) { r->cappend = r->cappend ? 2 * r->cappend : 1024; r->pend = realloc(r->pend, r->cappend * sizeof *r->pend); }
    r->pend[r->npend++] = tid;
}
// DM_VK_ID_LOG=<texture ID>[,<ID>] (live, diagnostics): what the pool tables' fills give that ID (table kind, its texture, fits, vk_tex_pool_ok, read mark, the descriptor), once a
// present per table kind at most 400 lines
static void idlog_note(int k, int id, int ps, const tex_t *t, const view_t *v, int fits, int ok, int warm, int dummy, const char *where) {
    if (k != g_idlog[0] && k != g_idlog[1]) return; id = id;
    static int n; static uint64_t last[2][8]; int w = k == g_idlog[1]; if (n >= 400 || ps < 0 || ps >= 8 || last[w][ps] == g_tex_frame + 1) return; last[w][ps] = g_tex_frame + 1; n++;
    VKLOG("[idlog] present %llu %s: pool index %d (texture pool base %d) registry id %d table kind %d: texture %s%ux%ux%u nvn format %#x target %d (view target %d set %d, format %d set %d) flags %#x levels %u size %llu serial %llu mem %p; fits %d pool_ok %d warm %d -> %s",
          (unsigned long long)g_tex_frame, where, k, g_pool_tex_base, id, ps, t ? "" : "(none) ", t ? t->d.width : 0, t ? t->d.height : 0, t ? t->d.depth : 0, t ? t->d.format : 0, t ? t->d.target : 0,
          v ? (int)v->target : -1, v ? v->set_target : 0, v ? (int)v->format : -1, v ? v->set_format : 0, t ? t->d.flags : 0, t ? t->d.levels : 0, t ? (unsigned long long)t->L.size : 0ull,
          t ? (unsigned long long)t->serial : 0ull, t ? (const void *)t->mem : NULL, fits, ok, warm, dummy ? "the dummy" : "its image");
}
// DM_VK_FILL_SOFT (start-up, default on; 0 = as before): the ring's fills ask image memory softly (gfx_vk_core.c vk_image_memory_soft), as the pool prefetch does: a first use
// whose memory is not there yet waits on the dummy, as one over the fill's first-use budget does, while the helper thread makes it, instead of a kernel allocation on the replay
// thread (0.2-0.5 ms a MB; a fill may make 64 MB of first uses). The waiting ID is tried again by the later patches (the retry list), as one over the budget is
// (g_fill_soft, g_fill_soft_now, g_soft_waits: declared before vk_table_report)
uint32_t vk_tex_storage_h32(const tex_t *t); uint64_t vk_fulog_seq(void); int vk_fulog_take(uint64_t from, uint64_t to, uint32_t *out, int max);
static uint32_t g_re_h;   // ring_entry's storage hash of an ID it answered 2 for
// One entry of kind ps for pool index k (the ID minus the bound pool's base), as tbl_set's fill decides it; 1 when it should be tried again later (no contents yet, or no budget),
// 2 (DM_VK_RING_COLD) when it has no contents and no shader read it lately: tried again when its storage has its first use (g_re_h)
static int ring_entry(int st, ring_slot *r, int ps, int k, VkDescriptorImageInfo *d, int *lazy_n, uint64_t *lazy_b, vkimg_t **out_im) {
    if (g_prof_on) g_prof2_ns[7]++;   // (DM_VK_PROF_SLOW: a count, the entries the ring's writes looked at)
    dmsv_bind vb = {.kind = RK_TEXP, .desc = RD_IMAGE, .dim = (uint8_t)(ps == 2 ? 3 : ps == 3 ? 2 : 1), .flags = (uint8_t)(ps == 1 ? 1 : 0), .samp = RS_NONE, .reg = -1, .off = -1};
    VkDescriptorImageInfo dummy = {VK_NULL_HANDLE, vk_dummy_view(vb.dim, vb.flags & 1, 0, 0, 0), VK_IMAGE_LAYOUT_GENERAL}; *d = dummy;
    uint64_t hh = mem_handle((uint64_t)k); const view_t *v = NULL; const tex_t *t = NULL;
    if (!vk_tex_by_id((int)(hh & 0xfffff), &v, &t) || !t) return 0;
    int target = v && v->set_target ? v->target : t->d.target;
    int fits = ps == 2 ? (t->d.width == t->d.height && (target == 8 || target == 9 || (target == 4 && t->d.depth >= 6))) : ps == 3 ? target == 2 : (target == 1 || target == 4 || target == 8 || target == 9);
    if (g_pool_strict && fits) fits = ps == 0 ? target == 1 : ps == 1 ? target == 4 : ps == 2 ? target == 8 : 1;
    if (fits && view_num(t, v)) fits = 0;
    if (fits) { int id_ = (int)(hh & 0xfffff), any = g_pdum_lo >= 0 || g_pdum_kinds || g_pdum_nf, hit = any;   // the bisection switches, as tbl_set's fill
        if (g_pdum_lo >= 0 && (id_ < g_pdum_lo || id_ > g_pdum_hi)) hit = 0;
        if (g_pdum_kinds && !(g_pdum_kinds & (1u << ps))) hit = 0;
        if (g_pdum_nf) { int f = 0; for (int q = 0; q < g_pdum_nf; q++) if ((uint32_t)t->d.format == g_pdum_f[q]) f = 1; if (!f) hit = 0; }
        if (hit) fits = 0; }
    if (!fits) { idlog_note(k, (int)(hh & 0xfffff), ps, t, v, 0, -1, -1, 1, "ring"); return 0; }
    int warm = pool_mark_warm(k); vk_tex_pool_read(warm && pool_mark_real()); int ok = vk_tex_pool_ok(t); vk_tex_pool_read(0);   // (DM_VK_POOL_MARK: a shader read it lately; always without the marks. A texture over the first-use cap read lately: gfx_vk_tex.c DM_VK_POOL_BIG_READ)
    idlog_note(k, (int)(hh & 0xfffff), ps, t, v, 1, ok, warm, !ok || (ok == 1 && !warm), "ring");
    if (ok == 1 && !warm) return 0;   // no first use for an ID no shader reads: the dummy, not retried; its first read brings it back (pool_mark_take)
    if (ok == 1) { if (*lazy_n < 64 && *lazy_b < (64u << 20)) { (*lazy_n)++; *lazy_b += t->L.size; } else return 1; }
    if (!ok) { if (g_ring_cold > 0 && !warm && pool_mark_real()) { g_re_h = vk_tex_storage_h32(t); return 2; } return 1; }   // (DM_VK_RING_COLD: waits apart for its storage's first use)
    if (!warm) vk_tex_pool_cold(1);   // (an image it has stays bound, but this fill does not count it as drawn: the budget may drop it)
    if (g_fill_soft_now) vk_image_memory_soft(1);   // (resets its failure flag)
    tex_desc_for(st, &vb, hh, d, 0); d->sampler = VK_NULL_HANDLE;
    if (!warm) vk_tex_pool_cold(0);
    if (g_fill_soft_now && !g_desc_im) { int sf = vk_image_memory_soft_failed();   // (DM_VK_FILL_SOFT: its memory is on its way; 2: the helper failed, the fills allocate themselves from now on)
        if (sf == 2) { g_fill_soft = g_fill_soft_now = 0; vk_image_memory_soft(0); VKLOG("[RED] pool table ring: the image memory helper failed; fills allocate on the replay thread again"); }
        if (sf) { *d = dummy; g_soft_waits++; return 1; } }
    if (!d->imageView) { *d = dummy; return 1; }   // (no image yet: waits like one without contents)
    if (out_im && g_desc_im) *out_im = g_desc_im; return 0;
}
// The pool-texture prefetch (profile env DM_VK_POOL_PREFETCH=1). The tables' fills give a registered texture its first use lazily, 64 a fill, and nothing does before a
// shader reads the tables: Ocarina of Time registers about 3,010 textures (1,015 MB) 3 s after its start and draws its title and file select without the tables for
// 30 s more, so the first frame of the world took them all at once: 36 table builds at one fence, 2,196 first uploads, 742 MB of image memory from the kernel, one frame
// of 2.7 to 3.0 s (Odin 3, 2026-11-10). The prefetch makes those first uses ahead, a few a frame: once a present, from any draw, it walks PF_IDS registered IDs on from a
// cursor and gives the ones the tables would take (ring_entry's kinds, vk_tex_pool_ok 1) their first use once they have waited PF_AGE presents, within PF_N textures,
// PF_B bytes and PF_NS a frame. Their image memory is asked softly (vk_image_memory_soft): the kernel's allocation runs on a helper thread and the texture waits for it.
// Not past 80% of the texture budget: what the budget drops is ready again, and the prefetch would bring it straight back.
// A cycle that finds nothing to do slows the walk to PF_IDLE_IDS a present
static void pool_prefetch(void) {
    static int on = 1;
    static uint64_t last = ~0ull; if (!on || g_tex_frame == last) return; last = g_tex_frame;
    void vk_fb_poll(void); int vk_fb_active(void); int vk_fb_wanted(const tex_t *t); vk_fb_poll(); { void vk_compute_fill_poll(void); vk_compute_fill_poll(); }
    static uint64_t fb_b, fb_n, fb_cap; static int fb_said; if (!fb_cap) { const char *e = getenv("DM_VK_FIRSTBIND_MB"); fb_cap = (uint64_t)(e ? atol(e) : 384) << 20; if (!fb_cap) fb_cap = 1; }
    int fb_more = vk_fb_active() && fb_b < fb_cap;
    if (!fb_more && fb_n && !fb_said) { fb_said = 1; VKLOG("first-bind list: %llu textures (%.0f MB) made ahead", (unsigned long long)fb_n, fb_b / 1048576.0); }
    if (vk_image_memory_busy()) return;
    enum { PF_IDS = 256, PF_IDLE_IDS = 16, PF_AGE = 30, PF_N = 16 }; const uint64_t PF_B = 4u << 20, PF_NS = 1500000;
    static uint32_t *seen; static int cap, cur = 1, idle, work; static uint64_t done_n, done_b, logged_n;
    int hi = vk_tex_id_max(); if (hi < 1) return;
    if (hi >= cap) { int nc = hi + 4096; uint32_t *p = realloc(seen, (size_t)nc * sizeof *p); if (!p) return; memset(p + cap, 0, (size_t)(nc - cap) * sizeof *p); seen = p; cap = nc; }
    uint64_t bu, ev, evb, sw; vk_img_budget_stats(&bu, &ev, &evb, &sw); if (bu && vk_img_vkbytes() > bu / 10 * 8) return;
    uint64_t t0 = tick(), bytes = 0; int n = 0; uint32_t now = (uint32_t)g_tex_frame + 1;
    vk_tex_pool_fill(1); vk_image_memory_soft(1);
    for (int i = idle ? PF_IDLE_IDS : PF_IDS; i > 0; i--) {
        if (cur > hi) { cur = 1;   // a cycle is over
            if (!work && !idle && done_n != logged_n) { logged_n = done_n; VKLOG("pool prefetch: %llu first uses made ahead so far (%.0f MB of storage); nothing waits at present %llu", (unsigned long long)done_n, done_b / 1048576.0, (unsigned long long)g_tex_frame); }
            idle = !work; work = 0; }
        int id = cur; const view_t *v = NULL; const tex_t *t = NULL;
        if (seen[id] == ~0u && vk_tex_by_id(id, &v, &t) && t) { cur++; continue; }   // (had no image: left to a real bind)
        if (!vk_tex_by_id(id, &v, &t) || !t) { seen[id] = 0; cur++; continue; }
        int target = v && v->set_target ? v->target : t->d.target;
        int fbw = 0;
        if (!(target == 1 || target == 2 || target == 4 || target == 8 || target == 9) || view_num(t, v)) { seen[id] = 0; cur++; continue; }
        { int ok = vk_tex_pool_ok(t);
          if (ok == 0 && fb_more) { vk_tex_pool_read(1); ok = vk_tex_pool_ok(t); vk_tex_pool_read(0); if (ok == 1 && !(fbw = vk_fb_wanted(t))) ok = 0; }   // (DM_VK_FIRSTBIND: a listed texture over the first-use cap)
          if (ok != 1) { seen[id] = 0; cur++; continue; } }
        if (!fbw && !pool_mark_seen(id - g_pool_tex_base)) { if (!(fb_more && (fbw = vk_fb_wanted(t)))) { seen[id] = 0; cur++; continue; } }   // (DM_VK_POOL_MARK: only IDs a shader has read; unlimited, it had made 3,010 images of 1,016 MB by the title; or DM_VK_FIRSTBIND's)
        work = 1; idle = 0;
        if (!seen[id]) seen[id] = now;
        if (now - seen[id] < PF_AGE) { cur++; continue; }
        uint64_t size = t->L.size; vkimg_t *im = vk_tex(t);
        if (!im) { int sf = vk_image_memory_soft_failed(); if (sf == 2) on = 0; if (sf) break;   // its memory is on its way: this one again when the helper is done
            seen[id] = ~0u; cur++; continue; }
        seen[id] = 0; cur++; n++; bytes += size; done_n++; done_b += size; if (fbw) { fb_b += size; fb_n++; }
        if (n >= PF_N || bytes >= PF_B || tick() - t0 >= PF_NS) break;
    }
    vk_image_memory_soft(0); vk_tex_pool_fill(0);
}
// A shared, read-only currentness test: the native lane may skip table work only
// when the canonical ring would return the same already-bound set without changes.
enum table_reuse_reason {
    TFR_OK, TFR_DISABLED, TFR_HANDLES, TFR_UBD, TFR_CONTEXT, TFR_BOUND,
    TFR_NOT_RING, TFR_SNAPSHOT, TFR_INVALID, TFR_FENCE, TFR_FULLGEN,
    TFR_SAMPLER, TFR_POOL, TFR_BASES, TFR_JOB, TFR_DROP, TFR_FIRST,
    TFR_MARKS, TFR_REGISTRY, TFR_GENERATION, TFR_FRAME, TFR_COUNT
};
typedef struct {
    uint64_t fence, job, fullgen, sampgen, sampseq, dropseq, firstgen, markpos;
    uint32_t poolgen;
    int tex_base, samp_base;
} tbl_ring_identity;
static void tbl_ring_identity_fill(tbl_ring_identity *id, uint64_t sampseq) {
    uint64_t job = nvn_replaying_job();
    *id = (tbl_ring_identity){mtl_last_fence() + 1, job ? job : UINT64_MAX,
        ring_fullgen(), __atomic_load_n(&g_samp_gen, __ATOMIC_ACQUIRE), sampseq,
        vk_droplog_seq(), g_tex_gen_why[1], pool_mark_gen(), vk_pool_gen(),
        g_pool_tex_base, g_pool_samp_base};
}
static enum table_reuse_reason tbl_ring_reuse_reason(const ring_slot *r, const tbl_ring_identity *id) {
    if (!r->valid) return TFR_INVALID;
    if (!g_ring_one && r->fence != id->fence) return TFR_FENCE;
    if (r->fullgen != id->fullgen) return TFR_FULLGEN;
    if (r->sampgen != id->sampgen || r->sampseq != id->sampseq) return TFR_SAMPLER;
    if (r->poolgen != id->poolgen) return TFR_POOL;
    if (r->tex_base != id->tex_base || r->samp_base != id->samp_base) return TFR_BASES;
    if (r->jobpos > id->job) return TFR_JOB;
    if (r->dropseq != id->dropseq) return TFR_DROP;
    if (r->firstgen != id->firstgen && (g_ring_cold <= 0 || r->npend)) return TFR_FIRST;   // (DM_VK_RING_COLD: with no read ID waiting, a first use changes nothing a shader reads; the next patch takes it)
    if (r->markpos != id->markpos) return TFR_MARKS;
    if (vk_reglog_pending(r->logpos, id->job)) return TFR_REGISTRY;
    return TFR_OK;
}
// A real bind bumps the global first-use generation even if none of the
// pending descriptors can change. Check only the current immutable version
// in this job. Keep the normal patch if any cold storage was touched,
// a mark changed, the log wrapped or a pending ID could now be bound.
static int tbl_ring_still_waiting(ring_slot *r, tbl_ring_identity id) {
    if (g_ring_one || g_ring_cold <= 0 || !r->npend || r->npend > RING_RETRY ||
        !r->kpos || r->jobpos != id.job) return 0;
    static int enabled = -1;
    if (enabled < 0) { const char *e = getenv("DM_VK_RING_PENDING"); enabled = e && atoi(e); }
    if (!enabled) return 0;
    uint64_t first = id.firstgen;
    id.firstgen = r->firstgen;
    if (tbl_ring_reuse_reason(r, &id) != TFR_OK) return 0;
    const int np = vk_pool_n();
    uint64_t seq = vk_fulog_seq();
    if (r->ncp && seq != r->fupos) {
        // Bound the work for a burst. Hash collisions only force a normal patch.
        enum { MAX_NEW = 128, BUCKETS = 256 };
        uint32_t hashes[MAX_NEW], seen[BUCKETS] = {0};
        int n = vk_fulog_take(r->fupos, seq, hashes, MAX_NEW);
        if (n < 0) return 0;
        for (int i = 0; i < n; i++) {
            uint32_t h = hashes[i], b = h % BUCKETS;
            if (!h) return 0;
            while (seen[b] && seen[b] != h) b = (b + 1) % BUCKETS;
            seen[b] = h;
        }
        for (size_t i = 0; i < r->ncp; i++) {
            int k = r->cp[i] - g_pool_tex_base;
            if (k < 1 || k >= np || !r->ch || !r->ch[k]) return 0;
            uint32_t h = r->ch[k], b = h % BUCKETS;
            while (seen[b]) {
                if (seen[b] == h) return 0;
                b = (b + 1) % BUCKETS;
            }
        }
    }
    for (size_t i = 0; i < r->npend; i++) {
        int tid = r->pend[i], k = tid - g_pool_tex_base;
        if (k < 1 || k >= np || r->kpos[k] >= 0 || tid != (int)(mem_handle((uint64_t)k) & 0xfffff)) return 0;
        const view_t *v = NULL; const tex_t *t = NULL;
        if (!vk_tex_by_id(tid, &v, &t) || !t) return 0;
        vk_tex_pool_read(pool_mark_warm(k) && pool_mark_real());
        int ready = vk_tex_pool_ok(t);
        vk_tex_pool_read(0);
        if (ready) return 0;
    }
    r->fupos = seq;
    r->firstgen = first;
    return 1;
}
// One immutable overflow version. The normal submission allocator owns its GPU
// storage; replacing this metadata never rewrites or releases a recorded set.
// Exact job/epoch identity prevents carrying a normal allocation into another
// registry snapshot or a recycled submission slot. No extra persistent pool.
typedef struct {
    tbl_ring_identity ring;
    uint64_t epoch, texseq, sampseq;
} tbl_overflow_identity;
static struct { ring_slot slot; tbl_overflow_identity id; unsigned kinds; } g_tbl_overflow;
static int tbl_overflow_identity_get(tbl_overflow_identity *id) {
    if (!vk_registry_snapshot(&id->texseq, &id->sampseq)) return 0;
    tbl_ring_identity_fill(&id->ring, id->sampseq);
    id->epoch = g_set_epoch;
    return 1;
}
static int tbl_overflow_identity_equal(const tbl_overflow_identity *a, const tbl_overflow_identity *b) {
    const tbl_ring_identity *x = &a->ring, *y = &b->ring;
    return a->epoch == b->epoch && a->texseq == b->texseq && a->sampseq == b->sampseq &&
        x->fence == y->fence && x->job == y->job && x->fullgen == y->fullgen &&
        x->sampgen == y->sampgen && x->sampseq == y->sampseq && x->dropseq == y->dropseq &&
        x->firstgen == y->firstgen && x->markpos == y->markpos && x->poolgen == y->poolgen &&
        x->tex_base == y->tex_base && x->samp_base == y->samp_base;
}
static enum table_reuse_reason tbl_overflow_reuse_reason(VkDescriptorSet set, unsigned kinds,
                                                         const tbl_overflow_identity *now) {
    if (!g_tbl_overflow.slot.valid || !set || set != g_tbl_overflow.slot.set ||
        (kinds & ~g_tbl_overflow.kinds)) return TFR_NOT_RING;
    enum table_reuse_reason reason = tbl_ring_reuse_reason(&g_tbl_overflow.slot, &now->ring);
    if (reason != TFR_OK) return reason;
    // The persistent ring can advance its log cursor across jobs; this single
    // transient version deliberately cannot. Its captured snapshot is exact.
    return tbl_overflow_identity_equal(&g_tbl_overflow.id, now) ? TFR_OK : TFR_CONTEXT;
}
static void tbl_overflow_save(VkDescriptorSet set, unsigned kinds,
                              const tbl_overflow_identity *before, uint64_t logpos) {
    tbl_overflow_identity after;
    if (!tbl_overflow_identity_get(&after) || !tbl_overflow_identity_equal(before, &after)) {
        g_tbl_overflow_changed++; return;
    }
    const tbl_ring_identity *id = &before->ring;
    ring_slot slot = {.set = set, .valid = 1, .fence = id->fence, .logpos = logpos,
        .fullgen = id->fullgen, .sampgen = id->sampgen, .sampseq = id->sampseq, .jobpos = id->job,
        .dropseq = id->dropseq, .firstgen = id->firstgen, .markpos = id->markpos,
        .poolgen = id->poolgen, .tex_base = id->tex_base, .samp_base = id->samp_base};
    if (tbl_ring_reuse_reason(&slot, &after.ring) != TFR_OK) { g_tbl_overflow_changed++; return; }
    g_tbl_overflow.slot = slot; g_tbl_overflow.id = *before; g_tbl_overflow.kinds = kinds;
    g_tbl_overflow_saved++;
}
static uint64_t g_table_attempts, g_table_admitted, g_table_native, g_table_canonical, g_table_recheck;
static uint64_t g_table_refused[TFR_COUNT];
static void table_fast_report(int force) {
    static uint64_t next;
    if (!force && g_tex_frame < next) return;
    next = g_tex_frame + 600;
    VKLOG("table fast draws at present %llu mode %d: checks %llu current %llu native draws %llu canonical preparations %llu late refusals %llu; refusals off %llu handles %llu ubd %llu context %llu bound %llu ring %llu snapshot %llu invalid %llu fence %llu fullgen %llu sampler %llu pool %llu bases %llu job %llu drop %llu first %llu marks %llu registry %llu generation %llu frame %llu",
        (unsigned long long)g_tex_frame, g_table_fast_draw,
        (unsigned long long)g_table_attempts, (unsigned long long)g_table_admitted,
        (unsigned long long)g_table_native, (unsigned long long)g_table_canonical,
        (unsigned long long)g_table_recheck,
        (unsigned long long)g_table_refused[TFR_DISABLED], (unsigned long long)g_table_refused[TFR_HANDLES],
        (unsigned long long)g_table_refused[TFR_UBD], (unsigned long long)g_table_refused[TFR_CONTEXT],
        (unsigned long long)g_table_refused[TFR_BOUND], (unsigned long long)g_table_refused[TFR_NOT_RING],
        (unsigned long long)g_table_refused[TFR_SNAPSHOT], (unsigned long long)g_table_refused[TFR_INVALID],
        (unsigned long long)g_table_refused[TFR_FENCE], (unsigned long long)g_table_refused[TFR_FULLGEN],
        (unsigned long long)g_table_refused[TFR_SAMPLER], (unsigned long long)g_table_refused[TFR_POOL],
        (unsigned long long)g_table_refused[TFR_BASES], (unsigned long long)g_table_refused[TFR_JOB],
        (unsigned long long)g_table_refused[TFR_DROP], (unsigned long long)g_table_refused[TFR_FIRST],
        (unsigned long long)g_table_refused[TFR_MARKS], (unsigned long long)g_table_refused[TFR_REGISTRY],
        (unsigned long long)g_table_refused[TFR_GENERATION], (unsigned long long)g_table_refused[TFR_FRAME]);
    VKLOG("mesh launch helpers at present %llu (cumulative): small %llu general %llu", (unsigned long long)g_tex_frame,
        (unsigned long long)g_mesh_launch_small_n, (unsigned long long)g_mesh_launch_general_n);
}
static VkDescriptorSet tbl_ring_fill(int st, unsigned poolmask, int pick, ring_slot *r,
                                     const tbl_ring_identity *id, uint64_t t0);
static VkDescriptorSet tbl_ring(int st, unsigned poolmask) {
    // Global sampler generations describe the newest registration, while queued jobs
    // resolve IDs at their own enqueue snapshot. Never reuse historical contents
    // without that visible identity (legacy unpinned jobs use the ordinary table path).
    uint64_t texseq, sampseq;
    if (!vk_registry_snapshot(&texseq, &sampseq)) return VK_NULL_HANDLE;
    if (g_ring_on < 0) { const char *e = getenv("DM_VK_POOL_RING"); g_ring_on = !e || atoi(e);
        if (g_ring_on) { VkDescriptorSet sets[RING_N0]; if (!vk_alloc_sets_owned(vk_tbl_dsl(), RING_N0, sets)) { g_ring_on = 0; VKLOG("[RED] pool table ring: its descriptor pool could not be made; tables are built as before"); }
            else { for (int i = 0; i < RING_N0; i++) g_ring[i].set = sets[i]; VKLOG("pool table ring: %d persistent sets (DM_VK_POOL_RING=0 builds tables as before)", RING_N0);
                VkWriteDescriptorSet mw[RING_N0]; uint32_t nm = 0; for (int i = 0; i < RING_N0; i++) nm += (uint32_t)pool_mark_write(sets[i], &mw[nm]);   // (DM_VK_POOL_MARK: their marks binding, once)
                if (nm) vk_dq_update_unbound(V.dev, nm, mw, 0, NULL); } } }   // (new sets: every write of a ring set is made at once, none queued)
    if (!g_ring_on || !(poolmask & ((1u << POOL_TEX_SLOTS) - 1))) return VK_NULL_HANDLE;
    if (g_ring_one < 0) { const char *e = getenv("DM_VK_POOL_ONESET"); g_ring_one = e && *e ? atoi(e) != 0 : V.turnip; VKLOG("pool tables: %s (DM_VK_POOL_ONESET)", g_ring_one ? "one table written in place" : "a ring of sets, one a submission"); }
    if (g_ring_cold < 0) { const char *e = getenv("DM_VK_RING_COLD"); g_ring_cold = !(e && *e == '0'); VKLOG("pool table ring: %s (DM_VK_RING_COLD)", g_ring_cold ? "an ID waits once, and one no shader reads waits for its storage's first use" : "waiting IDs as before"); }
    tbl_ring_identity identity; tbl_ring_identity_fill(&identity, sampseq);
    uint64_t t0 = tick(), f = identity.fence, job = nvn_replaying_job();
    if (g_fill_soft < 0) { const char *e = getenv("DM_VK_FILL_SOFT"); g_fill_soft = !(e && *e == '0'); }
    if (g_ring_cur >= 0) { ring_slot *r = &g_ring[g_ring_cur];
        enum table_reuse_reason reason = tbl_ring_reuse_reason(r, &identity);
        if (reason == TFR_OK || (reason == TFR_FIRST && tbl_ring_still_waiting(r, identity))) {
            g_ring_hits++; g_ring_ns += tick() - t0; return r->set; } }
    // a set the GPU is done with and the recording command buffer does not hold: the most recently written one (fewest IDs to take again)
    uint64_t done = vk_fence_done(); int pick = g_ring_one ? 0 : -1;   // (one table: always the same set, written in place)
    for (int i = 0; !g_ring_one && i < g_ring_n; i++) { ring_slot *r = &g_ring[i]; if (r->fence > done || r->fence == f) continue;
        if (pick < 0 || (r->valid && (!g_ring[pick].valid || r->logpos > g_ring[pick].logpos))) pick = i; }
    // DM_VK_RING_WAIT (start-up, ms, default 25; 0 = as before): with every set still held by submitted work, the replay waits (up to that long) for the oldest set's submission
    // instead of building a fresh table: a fresh table fills all 4 x 65,536 entries (30 ms and more), and the sets were all held exactly when the replay had fallen behind on a
    // hitch, 159 times in a 4-minute Kokiri walk on the Odin 3 (2026-11-28), where the GPU was a submission or two from freeing one
    if (g_ring_wait < 0) { const char *e = getenv("DM_VK_RING_WAIT"); g_ring_wait = e ? atoi(e) : 25; if (g_ring_wait < 0) g_ring_wait = 0; }
    if (pick < 0 && !g_ring_one && g_ring_wait > 0) { int mtl_wait(uint64_t fence, uint64_t timeout_ns); uint64_t mf = UINT64_MAX;
        for (int i = 0; i < g_ring_n; i++) if (g_ring[i].fence != f && g_ring[i].fence < mf) mf = g_ring[i].fence;
        if (mf != UINT64_MAX) { uint64_t tw = tick(); int ok = mtl_wait(mf, (uint64_t)g_ring_wait * 1000000ull); g_ring_wait_ns += tick() - tw; g_ring_waits++;
            if (ok) { g_ring_wait_ok++; done = vk_fence_done();
                for (int i = 0; i < g_ring_n; i++) { ring_slot *r = &g_ring[i]; if (r->fence > done || r->fence == f) continue;
                    if (pick < 0 || (r->valid && (!g_ring[pick].valid || r->logpos > g_ring[pick].logpos))) pick = i; } } } }
    // No slot pointers survive this resize. Only reserve CPU metadata in
    // batches. Allocate exactly one GPU set and publish it only on success.
    if (pick < 0 && !g_ring_one && ring_reserve_one()) { VkDescriptorSet ns;
        if (vk_alloc_sets_owned(vk_tbl_dsl(), 1, &ns)) { VkWriteDescriptorSet mw; if (pool_mark_write(ns, &mw)) vk_dq_update_unbound(V.dev, 1, &mw, 0, NULL);
            g_ring[g_ring_n] = (ring_slot){.set = ns}; pick = g_ring_n++; g_ring_grown++; VKLOG("pool table ring: a set added at fence %llu, %d now (DM_VK_RING_MAX=%d)", (unsigned long long)f, g_ring_n, g_ring_max); } }
    if (pick < 0) { g_ring_none++;
        // Every ring set is still referenced by a recording or submitted draw.
        // Fall back to a fresh canonical table; a marked set can still contain
        // an older registration or a dummy for a texture that is now ready.
        static int nl; if (nl++ < 8) VKLOG("pool table ring: no set free at fence %llu (done %llu; job %llu; %llu so far); allocating a fresh table", (unsigned long long)f, (unsigned long long)done, (unsigned long long)job, (unsigned long long)g_ring_none);
        g_ring_ns += tick() - t0;
        return VK_NULL_HANDLE; }
    return tbl_ring_fill(st, poolmask, pick, &g_ring[pick], &identity, t0);
}
// A negative pick names a fresh submission-owned set. Only use the copy path
// for it. If no donor is current, the caller fills the same allocation normally.
static VkDescriptorSet tbl_ring_fill(int st, unsigned poolmask, int pick, ring_slot *r,
                                     const tbl_ring_identity *id, uint64_t t0) {
    const uint64_t f = id->fence, jp = id->job, fg = id->fullgen, sg = id->sampgen, sampseq = id->sampseq;
    const uint32_t pg = id->poolgen;
    const int NP = vk_pool_n(), NS = vk_pool_samp_n(); const unsigned kinds = vk_pool_kinds();
    static VkDescriptorImageInfo *dd; static VkWriteDescriptorSet *ww; static int *tids;
    if (!dd) { dd = calloc((size_t)POOL_TEX_SLOTS * NP + NS + (size_t)(RING_TIDS + RING_RETRY) * POOL_TEX_SLOTS, sizeof *dd); ww = calloc((size_t)(RING_TIDS + RING_RETRY + RING_DROPS) * POOL_TEX_SLOTS + 8, sizeof *ww); tids = calloc(RING_TIDS + RING_DROPS, sizeof *tids); }
    { static uint64_t lastck; if (g_tex_frame != lastck) { lastck = g_tex_frame; const char *e = getenv("DM_VK_RING_CHUNK"); g_ring_chunk = !(e && *e == '0'); } }   // (live, read once a present)
    int why = 0, chunk = g_ring_chunk, more_log = 0;
    int full = !r->valid || r->fullgen != fg || r->tex_base != g_pool_tex_base || r->samp_base != g_pool_samp_base || r->jobpos > jp || r->nimg > 8u * (size_t)NP;
    if (full && r->valid && r->fullgen != fg && r->tex_base == g_pool_tex_base && r->samp_base == g_pool_samp_base && r->jobpos <= jp && r->nimg <= 8u * (size_t)NP) why = 1;
    if (g_ring_copy < 0) { const char *e = getenv("DM_VK_RING_COPY"); g_ring_copy = !(e && *e == '0'); }
    if (full && g_ring_copy > 0 && !(r->valid && r->jobpos > jp)) {   // DM_VK_RING_COPY: the freshest set that is current in everything but its logs, copied in, then patched
        int qi = -1; for (int i = 0; i < g_ring_n; i++) { const ring_slot *q = &g_ring[i]; if (i == pick || !q->valid || q->fullgen != fg || q->tex_base != g_pool_tex_base || q->samp_base != g_pool_samp_base
                || q->jobpos > jp || q->nimg > 8u * (size_t)NP || q->wkinds != kinds || !q->wkinds) continue;
            if (qi < 0 || q->logpos > g_ring[qi].logpos) qi = i; }
        if (pick < 0) {
            if (qi < 0) return VK_NULL_HANDLE;
            VkWriteDescriptorSet mw;
            if (pool_mark_write(r->set, &mw)) vk_dq_update_unbound(V.dev, 1, &mw, 0, NULL);
        }
        if (qi >= 0) { uint64_t tc = tick(); ring_copy_from(r, &g_ring[qi], kinds, NP, NS); g_ring_copies++; g_ring_copy_ns += tick() - tc; full = 0; why = 0; } }
    int late_copied = 0;
ring_take:;
    int lazy_n = 0; uint64_t lazy_b = 0; uint32_t nw = 0; uint64_t head = vk_reglog_head(), pos = r->logpos; int ntid = 0;
    if (!full) { pos = vk_reglog_take(r->logpos, jp, tids, RING_TIDS, &ntid);
        if (pos == UINT64_MAX) { full = 1; why = 2; }
        else if (ntid == RING_TIDS && vk_reglog_pending(pos, jp)) { if (chunk) more_log = 1; else { full = 1; why = 2; } } }
    // the images that went since this set was written: their IDs again, and out of the list before anything reads it (taken before the entries are written: one that
    // goes while they are is found by the next set's take)
    static const void *gone[RING_DROPS]; uint64_t dseq; int ngone = vk_droplog_take(r->dropseq, gone, RING_DROPS, &dseq); if (ngone < 0 && !full) { full = 1; why = 3; }
    // (a bit filter of the dropped pointers first: the set holds thousands of images and render targets drop every present; each against each was 4% of the replay)
    static uint64_t gbit[256]; if (!full && ngone) { memset(gbit, 0, sizeof gbit); for (int q = 0; q < ngone; q++) { uint64_t h = (uint64_t)(uintptr_t)gone[q] * 0x9E3779B97F4A7C15ull >> 50; gbit[h >> 6] |= 1ull << (h & 63); } }
    if (!full && ngone) for (size_t i = 0; i < r->nimg; ) { int hit = 0; uint64_t h = (uint64_t)(uintptr_t)r->img[i] * 0x9E3779B97F4A7C15ull >> 50;
        if (gbit[h >> 6] >> (h & 63) & 1) for (int q = 0; q < ngone && !hit; q++) hit = r->img[i] == gone[q];
        if (!hit) { i++; continue; }
        if (ntid == RING_TIDS + RING_DROPS) { full = 1; why = 3; break; }
        int dtid = r->itid[i]; tids[ntid++] = dtid;
        int dk = dtid - g_pool_tex_base; if (r->kpos && dk >= 0 && dk < NP) r->kpos[dk] = -1;
        r->nimg--;
        if (i < r->nimg) { r->img[i] = r->img[r->nimg]; r->itid[i] = r->itid[r->nimg];
            int lk = r->itid[i] - g_pool_tex_base; if (r->kpos && lk >= 0 && lk < NP) r->kpos[lk] = (int32_t)i; } }
    // DM_VK_POOL_MARK: the IDs shaders began to read since this set was written, which its fills left on the dummy: their entries again (a full write when they do not fit)
    uint64_t mpos = pool_mark_gen(); if (!full && r->markpos != mpos && pool_mark_take(r->markpos, mpos, tids, &ntid, RING_TIDS + RING_DROPS) < 0) { full = 1; why = 4; }
    if (((full && (why == 2 || why == 3)) || (!full && more_log)) && g_ring_copy > 0 && !late_copied) {   // DM_VK_RING_COPY: this set fell behind the logs; a fresher set's contents and positions, then its logs again
        int qi = -1; for (int i = 0; i < g_ring_n; i++) { const ring_slot *q = &g_ring[i]; if (i == pick || !q->valid || q->fullgen != fg || q->tex_base != g_pool_tex_base || q->samp_base != g_pool_samp_base
                || q->jobpos > jp || q->nimg > 8u * (size_t)NP || q->wkinds != kinds || !q->wkinds) continue;
            if (full ? !(q->logpos > r->logpos || q->dropseq > r->dropseq) : !(q->logpos > r->logpos + RING_TIDS)) continue;
            if (qi < 0 || q->logpos > g_ring[qi].logpos) qi = i; }
        if (qi >= 0) { uint64_t tc = tick(); ring_copy_from(r, &g_ring[qi], kinds, NP, NS); g_ring_copies++; g_ring_copy_ns += tick() - tc; full = 0; why = 0; late_copied = 1; more_log = 0; goto ring_take; } }
    // an image got its contents at a real bind since (a first use): every ID that waits on the dummy is tried again now, not RING_RETRY of them.
    // Pool memory that came or went (vk_pool_gen) takes a patch and no more: an entry already written holds a live image, which only the logs above take back, and what a pool
    // changes is vk_tex_pool_ok's answer for an ID without contents (its memory inside a live pool), which waits in the retry list. Writing the set whole for it was 23 ms,
    // 237 times in 900 frames of Ocarina of Time's Kokiri Forest (the game makes and frees pools as it streams)
    uint64_t fu = g_tex_gen_why[1]; int all = !full && r->firstgen != fu; if (all && r->npend > (size_t)(RING_TIDS + RING_DROPS - ntid) && !chunk) { full = 1; why = 5; }
    uint64_t fuseq = vk_fulog_seq();
    if (g_ring_cold > 0 && !full && r->ncp) {   // DM_VK_RING_COLD: the cold waiting IDs whose storage had its first use since this set was written, then RING_RETRY of them in turn
        enum { FU_TAKE = 4096, FU_SET = 16384 }; static uint32_t fh[FU_TAKE], fset[FU_SET]; const int capall = RING_TIDS + RING_DROPS;
        int nf = r->fupos == fuseq ? 0 : vk_fulog_take(r->fupos, fuseq, fh, FU_TAKE);
        if (nf < 0) {   // (the log went past this set: every cold one waits as a read one would, and is tried with them)
            for (size_t i = 0; i < r->ncp; i++) ring_pend(r, r->cp[i]); g_cold_spill += r->ncp; ring_cold_reset(r); }
        else if (nf) { memset(fset, 0, sizeof fset); for (int i = 0; i < nf; i++) { uint32_t s = fh[i] * 2654435761u >> 18; while (fset[s] && fset[s] != fh[i]) s = (s + 1) & (FU_SET - 1); fset[s] = fh[i]; }
            for (size_t i = 0; i < r->ncp; ) { int k = r->cp[i] - g_pool_tex_base; uint32_t h = k >= 0 && k < NP ? r->ch[k] : 0, s = h * 2654435761u >> 18, hit = 0;
                while (h && fset[s]) { if (fset[s] == h) { hit = 1; break; } s = (s + 1) & (FU_SET - 1); }
                if (!hit) { i++; continue; }
                if (ntid < capall) tids[ntid++] = r->cp[i]; else ring_pend(r, r->cp[i]);
                g_cold_hits++; if (k >= 0 && k < NP) r->cb[k] = 0; r->cp[i] = r->cp[--r->ncp]; } }
        size_t turn = r->ncp < RING_RETRY ? r->ncp : RING_RETRY; if (ntid + (int)turn > RING_TIDS) turn = ntid < RING_TIDS ? (size_t)(RING_TIDS - ntid) : 0;
        for (size_t j = 0; j < turn && r->ncp; j++) { size_t i = r->ccur % r->ncp; int k = r->cp[i] - g_pool_tex_base; tids[ntid++] = r->cp[i]; g_cold_turns++;
            if (k >= 0 && k < NP) r->cb[k] = 0; r->cp[i] = r->cp[--r->ncp]; r->ccur = i + 1; }
    }
    vk_tex_pool_fill(1); g_fill_soft_now = g_fill_soft > 0; if (g_fill_soft_now) vk_image_memory_soft(1);
    uint64_t tw0 = tick();
    static uint32_t *tseen, tgen;
    if (!full) { if (!tseen) { tseen = calloc((size_t)NP, sizeof *tseen); if (!tseen) die("[vk] pool table ring: out of memory"); }
        if (++tgen == 0) { memset(tseen, 0, (size_t)NP * sizeof *tseen); tgen = 1; } }
    if (full) {   // every entry, as tbl_set's fill
        ring_img_clear(r); r->npend = 0; r->pcur = 0; pos = vk_reglog_visible_end(jp); (void)head; r->wkinds = kinds;   // later jobs' registrations stay in the log for the next patch
        if (g_ring_cold > 0) { ring_pend_clear(r); ring_cold_reset(r); ring_pb_k(r, g_pool_tex_base); }
        static uint8_t *again; if (!again) again = calloc((size_t)NP, 1); else memset(again, 0, (size_t)NP);
        VkDescriptorImageInfo *d = dd; int hw = vk_tex_id_max() - g_pool_tex_base + 1; if (hw < 1) hw = 1; if (hw > NP) hw = NP; r->hw = hw;
        for (int ps = 0; ps < POOL_TEX_SLOTS; ps++) {
            int len = (kinds & (1u << ps)) ? NP : 1;
            for (int k = 0; k < len; k++) { if (k == 0 || k >= hw) { dmsv_bind vb = {.dim = (uint8_t)(ps == 2 ? 3 : ps == 3 ? 2 : 1), .flags = (uint8_t)(ps == 1 ? 1 : 0)};
                    d[k] = (VkDescriptorImageInfo){VK_NULL_HANDLE, vk_dummy_view(vb.dim, vb.flags & 1, 0, 0, 0), VK_IMAGE_LAYOUT_GENERAL}; continue; }
                vkimg_t *im_ = NULL;
                int a_ = ring_entry(st, r, ps, k, &d[k], &lazy_n, &lazy_b, &im_); if (im_) ring_img_set(r, k, k + g_pool_tex_base, im_);
                if (a_ == 2 && r->ch) r->ch[k] = g_re_h; again[k] |= (uint8_t)a_; }
            ww[nw++] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, r->set, (uint32_t)(POOL_B0 + ps), 0, (uint32_t)len, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, d, NULL, NULL}; d += len; }
        for (int k = 1; k < NP; k++) if (again[k] & 1) ring_pend(r, k + g_pool_tex_base); else if (again[k] & 2) ring_cpend(r, k + g_pool_tex_base, r->ch ? r->ch[k] : 0);
        g_ring_full++; g_ring_why[why]++;
    } else if (chunk && (more_log || (all && r->npend > (size_t)(RING_TIDS + RING_DROPS - ntid)))) {   // DM_VK_RING_CHUNK: the logs and every waiting ID, a patch's worth at a time
        // The waiting IDs at the start, in their order from the cursor: each is tried once (ring_entry puts one that still waits back on the list, after them)
        size_t nsnap = r->npend; int *snap = nsnap ? malloc(nsnap * sizeof *snap) : NULL; if (nsnap && !snap) nsnap = 0;   // (every waiting ID, as a whole write tries them all)
        for (size_t i = 0; i < nsnap; i++) snap[i] = r->pend[(r->pcur + i) % r->npend];
        if (nsnap) { r->npend = 0; r->pcur = 0; if (g_ring_cold > 0) ring_pend_clear(r); }
        size_t si = 0; int nchunk = 0;
        for (;;) {
            VkDescriptorImageInfo *d = dd;
            while (si < nsnap && ntid < RING_TIDS + RING_DROPS) tids[ntid++] = snap[si++];
            int nuniq = 0;
            for (int i = 0; i < ntid; i++) { int k = tids[i] - g_pool_tex_base; if (k < 1 || k >= NP || tseen[k] == tgen) continue; tseen[k] = tgen; nuniq++; if (k + 1 > r->hw) r->hw = k + 1; int again = 0; vkimg_t *bound_im = NULL;
                for (int ps = 0; ps < POOL_TEX_SLOTS; ps++) { if (!(kinds & (1u << ps))) continue;
                    vkimg_t *im_ = NULL;
                    again |= ring_entry(st, r, ps, k, d, &lazy_n, &lazy_b, &im_);
                    if (im_) bound_im = im_;
                    ww[nw++] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, r->set, (uint32_t)(POOL_B0 + ps), (uint32_t)k, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, d, NULL, NULL}; d++; }
                ring_img_set(r, k, tids[i], bound_im);
                if (again & 1) ring_pend(r, tids[i]); else if (again & 2) ring_cpend(r, tids[i], g_re_h); }
            g_ring_ids += (uint64_t)nuniq; nchunk++;
            int log_left = more_log && vk_reglog_pending(pos, jp);
            if (!log_left && si >= nsnap) break;
            if (nw) vk_dq_update_unbound(V.dev, nw, ww, 0, NULL); nw = 0; ntid = 0;   // (the entries of this chunk are in the set; dd and ww are free again)
            if (log_left) { uint64_t np2 = vk_reglog_take(pos, jp, tids, RING_TIDS, &ntid); if (np2 == UINT64_MAX) { ntid = 0; more_log = 0; full = 2; break; } pos = np2; }
        }
        free(snap);
        if (full == 2) {   // the log was lost under the chunks (not seen): this set is written whole at its next use
            r->valid = 0; vk_tex_pool_fill(0); if (g_fill_soft_now) vk_image_memory_soft(0); g_fill_soft_now = 0; g_ring_cur = pick; g_ring_ns += tick() - t0; return pick < 0 ? VK_NULL_HANDLE : tbl_ring(st, poolmask); }
        g_ring_patch++; g_ring_chunks++; g_ring_chunk_ns += tick() - tw0; (void)nchunk;
    } else {   // the IDs logged since, and some of those left the dummy
        VkDescriptorImageInfo *d = dd; int nret = 0;
        const int cap = all ? RING_TIDS + RING_DROPS : RING_TIDS;
        if (r->npend && ntid < cap) { size_t room = (size_t)(cap - ntid), take = all || r->npend < RING_RETRY ? r->npend : RING_RETRY; if (take > room) take = room;   // retried: removed from the list, added again by ring_entry's answer below
            for (size_t i = 0; i < take; i++) { size_t j = (r->pcur + i) % r->npend; if (ntid < cap) tids[ntid++] = r->pend[j]; nret++; }
            if (g_ring_cold > 0 && r->pb) { if (take == r->npend) ring_pend_clear(r); else for (size_t i = 0; i < take; i++) { int k = r->pend[(r->pcur + i) % r->npend] - g_pool_tex_base; if (k >= 0 && k < NP) r->pb[k] = 0; } }
            if (take == r->npend) r->npend = 0; else { size_t keep = 0; int *np_ = malloc(r->npend * sizeof *np_);   // the ones not taken this time, in order after the cursor
                for (size_t i = take; i < r->npend; i++) np_[keep++] = r->pend[(r->pcur + i) % r->npend]; memcpy(r->pend, np_, keep * sizeof *np_); free(np_); r->npend = keep; r->pcur = 0; } }
        int nuniq = 0;
        for (int i = 0; i < ntid; i++) { int k = tids[i] - g_pool_tex_base; if (k < 1 || k >= NP || tseen[k] == tgen) continue; tseen[k] = tgen; nuniq++; if (k + 1 > r->hw) r->hw = k + 1; int again = 0; vkimg_t *bound_im = NULL;
            for (int ps = 0; ps < POOL_TEX_SLOTS; ps++) { if (!(kinds & (1u << ps))) continue;
                vkimg_t *im_ = NULL;
                again |= ring_entry(st, r, ps, k, d, &lazy_n, &lazy_b, &im_);
                if (im_) bound_im = im_;
                ww[nw++] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, r->set, (uint32_t)(POOL_B0 + ps), (uint32_t)k, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, d, NULL, NULL}; d++; }
            ring_img_set(r, k, tids[i], bound_im);
            if (again & 1) ring_pend(r, tids[i]); else if (again & 2) ring_cpend(r, tids[i], g_re_h); }
        g_ring_patch++; g_ring_ids += (uint64_t)nuniq; (void)nret;
    }
    if (full) g_ring_full_ns += tick() - tw0; else g_ring_patch_ns += tick() - tw0;
    vk_tex_pool_fill(0); if (g_fill_soft_now) vk_image_memory_soft(0); g_fill_soft_now = 0;
    if (full || r->sampgen != sg || r->sampseq != sampseq || r->samp_base != g_pool_samp_base) {   // the samplers, whole (4,096)
        VkDescriptorImageInfo *d = dd + (size_t)POOL_TEX_SLOTS * NP; d[0] = (VkDescriptorImageInfo){vk_dummy_sampler(), VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL};
        int hw = vk_samp_id_max() - g_pool_samp_base + 1; if (hw > NS) hw = NS;
        for (int k = 1; k < NS; k++) { VkSampler sm = k < hw && !(g_pdum_kinds & 16) ? vk_samp_by_id(g_pool_samp_base + k) : VK_NULL_HANDLE; d[k] = (VkDescriptorImageInfo){sm ? sm : vk_dummy_sampler(), VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL}; }
        ww[nw++] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, r->set, POOL_SAMP_B, 0, (uint32_t)NS, VK_DESCRIPTOR_TYPE_SAMPLER, d, NULL, NULL}; }
    if (nw) { if (g_ring_one) vkUpdateDescriptorSets(V.dev, nw, ww, 0, NULL); else vk_dq_update_unbound(V.dev, nw, ww, 0, NULL); }   // (a ring set: no queued command names it; one table: in use, through the queue)
    r->valid = 1; r->fullgen = fg; r->sampgen = sg; r->sampseq = sampseq; r->poolgen = pg; r->tex_base = g_pool_tex_base; r->samp_base = g_pool_samp_base; r->jobpos = jp; r->logpos = pos; r->fence = f; r->dropseq = dseq; r->firstgen = fu; r->markpos = mpos; r->fupos = fuseq;
    // (the list is for the drop log alone: full rewrites drop it, and a view drop or orphan forces one before a freed image could be reached. Nothing reads an image's last_use here)
    g_ring_cur = pick; g_ring_ns += tick() - t0;
    return r->set;
}
// Keep only the CPU scratch arrays across calls. Never allocate a descriptor
// here, retain its handle, or skip the ordinary submission and persistent caches.
static int tbl_patch_fresh(int st, unsigned poolmask, VkDescriptorSet set, const tbl_overflow_identity *before) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("DM_VK_RING_PATCH"); on = e && atoi(e) == 1; }
    if (!on || !set || g_ring_one || g_ring_copy <= 0 || (poolmask & ~(vk_pool_kinds() | (1u << POOL_TEX_SLOTS)))) return 0;
    static ring_slot scratch;
    scratch.set = set;
    scratch.valid = 0;   // fresh allocation needs the donor's entire dummy tail
    uint64_t start = tick();
    int ok = tbl_ring_fill(st, poolmask, -1, &scratch, &before->ring, start) != VK_NULL_HANDLE;
    static unsigned reports;
    if (reports < 32) {
        reports++;
        VKLOG("pool table ring overflow at present %llu: %s in %.3f ms (DM_VK_RING_PATCH)",
            (unsigned long long)g_tex_frame, ok ? "patched" : "fallback", (tick() - start) / 1e6);
    }
    scratch.set = VK_NULL_HANDLE;
    scratch.valid = 0;
    return ok;
}
static VkDescriptorSet tbl_set(int st, vkshader_t *s, unsigned poolmask) {   // poolmask: kinds used by ALL active raster stages, bit 0..3 images and bit 4 samplers
    if (g_native_compiling) return g_native_table; /* supplied live at native chunk execution */
    uint64_t t0 = tick(); const int N = vk_tbl_n(), NP = vk_pool_n(), NS = vk_pool_samp_n(); const int ntbl = s && s->ntbl;
    static uint32_t words[2 * 65536 / 8]; static VkDescriptorImageInfo *ii;   // the handles read (8 bytes each), and TBL_SLOTS x N + POOL_TEX_SLOTS x NP + NS descriptors
    const p_bind_buf *u = ntbl && s->tbl_reg >= 0 && s->tbl_reg < 16 ? &S.ubo[st][s->tbl_reg] : NULL; uint32_t n = 0;
    int overflow = 0; tbl_overflow_identity overflow_before; uint64_t overflow_logpos = 0;
    if (!ntbl && poolmask && !g_x_nosetc && !(g_x_nosetc_bits & 8) && !g_var_now) {
        tbl_overflow_identity now;
        if (g_ring_on == 1 && !g_ring_one && g_tbl_overflow.slot.valid &&
            tbl_overflow_identity_get(&now) &&
            tbl_overflow_reuse_reason(g_tbl_overflow.slot.set, poolmask, &now) == TFR_OK) {
            g_tbl_overflow_hits++; g_ns_tbl += tick() - t0; g_tbl_binds++; return g_tbl_overflow.slot.set;
        }
        uint64_t nofree = g_ring_none;
        VkDescriptorSet rs = tbl_ring(st, poolmask);
        if (rs) { g_ns_tbl += tick() - t0; g_tbl_binds++; return rs; }
        overflow = g_ring_none != nofree && tbl_overflow_identity_get(&overflow_before);
        if (overflow) overflow_logpos = vk_reglog_visible_end(overflow_before.ring.job);
    }
    if (u && u->addr && s->tbl_off >= 0) { uint64_t a = u->addr + (uint64_t)s->tbl_off, size = u->size ? u->size : 65536; if (size > 65536) size = 65536;
        vkpool_t *p = vk_pool_peek(a, 8);
        if (p && size > (uint64_t)s->tbl_off) { uint64_t bytes = size - (uint64_t)s->tbl_off; if (a + bytes > p->end) bytes = p->end > a ? p->end - a : 0;
            if (!s->tbl_rec) { n = (uint32_t)(bytes / 8); if (n > (uint32_t)N) n = (uint32_t)N; if (n) vk_ubd_read(a, (uint64_t)n * 8, (uint8_t *)words); }
            else {   // read by record (DMSV_REC): entry k is the handle at dmsv_rec_off(k), as far as the buffer goes; the bytes read once, then gathered
                static uint8_t rb[65536]; vk_ubd_read(a, bytes, rb);
                for (n = 0; n < (uint32_t)N; n++) { uint32_t o = dmsv_rec_off(s->tbl_rec, n); if ((uint64_t)o + 8 > bytes) break; memcpy(&words[2 * n], rb + o, 8); } }
            if (bytes > g_tbl_max_bytes || n > g_tbl_max_n) { g_tbl_max_bytes = bytes > g_tbl_max_bytes ? (uint32_t)bytes : g_tbl_max_bytes; g_tbl_max_n = n > g_tbl_max_n ? n : g_tbl_max_n;
                static int nl; if (nl++ < 12) VKLOG("texture table: stage %d uniform buffer %d +%d bound with %llu bytes: %u handles read (table length %d)", st, s->tbl_reg, s->tbl_off, (unsigned long long)size, n, N); } } }
    // Pool bindings do not change registry generations: the bases and the pool kinds are part of the identity. The handle-table slots are not: every slot of a set is filled
    // from its handles (the shader's binding where it has one, the slot's own kind otherwise), so any shader reading the same handles takes the same set. With the slots
    // the shader used in the identity (8569eeb7b: slots it did not use were left dummies), Nintendo Switch 2 Welcome Tour's ~420 table shaders, which read 1-3 slots of
    // the same handle list, built a set per combination and draws alternated between them: set 0 was bound ~25-36 times a frame instead of about once, and the Adreno
    // driver copies a bound set into command memory each time (GPU 11 -> 23 ms a frame in the Joy-Con 2 (L) Area)
    unsigned kinds = poolmask << TBL_SLOTS;
    uint64_t h = 0xcbf29ce484222325ull ^ (uint64_t)n ^ (uint64_t)kinds << 32;
    h = (h ^ (uint32_t)g_pool_tex_base) * 0x100000001b3ull;
    h = (h ^ (uint32_t)g_pool_samp_base) * 0x100000001b3ull;
    for (uint32_t k = 0; k < n; k++) h = (h ^ words[2 * k]) * 0x100000001b3ull;   // the high word of each handle is not read
    // Pool-only tables have no handle words; their kind bits live high in h. Fold them into the bucket so alternating kinds coexist.
    // (+ pool_mark_gen: with DM_VK_POOL_MARK, IDs that began to be read are new contents for a set whose fill left them on the dummy; 0 without, both only grow)
    uint64_t gtex = g_tex_gen + pool_mark_gen(), gsamp = __atomic_load_n(&g_samp_gen, __ATOMIC_ACQUIRE); uint32_t gpool = vk_pool_gen(); unsigned c = (unsigned)((h ^ (h >> 32)) % (sizeof g_tblc / sizeof *g_tblc));
    if (g_tblc[c].epoch == g_set_epoch && g_tblc[c].h == h && g_tblc[c].n == n && g_tblc[c].kinds == kinds && g_tblc[c].tex_base == g_pool_tex_base && g_tblc[c].samp_base == g_pool_samp_base && g_tblc[c].tex == gtex && g_tblc[c].samp == gsamp && g_tblc[c].pool == gpool && !g_x_nosetc) { tbl_trace(c, st, s, 1); g_tbl_hits++; g_ns_tbl += tick() - t0; return g_tblc[c].set; }
    tbl_persist_key persistent_key = {0}; VkDescriptorSet set = VK_NULL_HANDLE;
    int persistent = !ntbl && !n && poolmask && !g_x_nosetc && !g_var_now && tbl_persist_enabled() && tbl_persist_identity(&persistent_key, kinds);
    tbl_sources sources = {.seen = {.klen = sizeof(tex_t)}, .valid = persistent};
    if (persistent) {
        int hit = tbl_persist_take(&persistent_key, &set);
        if (hit == 1) {
            g_tblc[c] = (typeof(g_tblc[0])){h, g_set_epoch, gtex, gsamp, n, gpool, kinds, g_pool_tex_base, g_pool_samp_base, set};
            tbl_trace(c, st, s, 1); g_ns_tbl += tick() - t0; return set;
        }
        // Refresh may have changed image views or registration state. Rebuild against the new
        // identity, retaining ownership of the claimed set rather than handing it out twice.
        if (hit < 0) {
            persistent = tbl_persist_identity(&persistent_key, kinds); sources.valid = persistent;
            gtex = g_tex_gen + pool_mark_gen(); gsamp = __atomic_load_n(&g_samp_gen, __ATOMIC_ACQUIRE); gpool = vk_pool_gen();
        }
    }
    uint64_t build_start = tick();
    if (!ii) ii = calloc((size_t)TBL_SLOTS * (size_t)(N ? N : 1) + (size_t)POOL_TEX_SLOTS * (size_t)(NP ? NP : 1) + (size_t)(NS ? NS : 1), sizeof *ii);
    if (!set) {
        set = vk_alloc_set(vk_tbl_dsl());
        if (overflow && !persistent && tbl_patch_fresh(st, poolmask, set, &overflow_before))
            goto table_ready;
    }
    VkWriteDescriptorSet w[SET0_BINDINGS + 1]; uint32_t nwr = 0;
    if (poolmask && NP && NS) {   // Only statically used bindings need descriptors; never update a set after recording it.
        VkDescriptorImageInfo *d = ii + (size_t)TBL_SLOTS * (size_t)(N ? N : 1); uint32_t filled[POOL_TEX_SLOTS + 1] = {0}, skipped = 0, deferred = 0;
        // textures bound only from the registry (vk_tex_pool_ok): those with contents, and at most POOL_LAZY_N first uses of POOL_LAZY_B bytes a fill (the rest the next submission's);
        // the others get the dummy and the tables are built again when a real bind gives them contents
        enum { POOL_LAZY_N = 64 }; const uint64_t POOL_LAZY_B = 64u << 20; int lazy_n = 0; uint64_t lazy_b = 0;
        vk_tex_pool_fill(1);
        for (int ps = 0; ps < POOL_TEX_SLOTS; ps++, d += NP) {
            if (!(poolmask & (1u << ps))) continue;
            dmsv_bind vb = {.kind = RK_TEXP, .desc = RD_IMAGE, .dim = (uint8_t)(ps == 2 ? 3 : ps == 3 ? 2 : 1), .flags = (uint8_t)(ps == 1 ? 1 : 0), .samp = RS_NONE, .reg = -1, .off = -1};
            VkDescriptorImageInfo dummy = {VK_NULL_HANDLE, vk_dummy_view(vb.dim, vb.flags & 1, 0, 0, 0), VK_IMAGE_LAYOUT_GENERAL}; d[0] = dummy;
            int hw = vk_tex_id_max() - g_pool_tex_base + 1; if (hw > NP) hw = NP;   // IDs past the highest registered: the dummy without a lookup (the table's length is the device's, 65536; a scene registers tens of thousands)
            for (int k = hw > 1 ? hw : 1; k < NP; k++) d[k] = dummy;
            for (int k = 1; k < hw; k++) {
                uint64_t hh = mem_handle((uint64_t)k); const view_t *v = NULL; const tex_t *t = NULL; int fits = 0, warm = 1;
                if (vk_tex_by_id((int)(hh & 0xfffff), &v, &t) && t) { int target = v && v->set_target ? v->target : t->d.target;
                    fits = ps == 2 ? (t->d.width == t->d.height && (target == 8 || target == 9 || (target == 4 && t->d.depth >= 6))) : ps == 3 ? target == 2 : (target == 1 || target == 4 || target == 8 || target == 9);
                    if (g_pool_strict && fits) fits = ps == 0 ? target == 1 : ps == 1 ? target == 4 : ps == 2 ? target == 8 : 1;   // DM_VK_POOL_STRICT (x_read, test): as the Mac's pool_entry, each table holds only textures of its own type
                    if (fits && view_num(t, v)) fits = 0;   // (the arrays declare floating-point texels)
                    {   // DM_VK_POOL_DUMMY / _KINDS / _FMT (x_read): the conditions given must all hold
                        int id_ = (int)(hh & 0xfffff), any = g_pdum_lo >= 0 || g_pdum_kinds || g_pdum_nf, hit = any;
                        if (g_pdum_lo >= 0 && (id_ < g_pdum_lo || id_ > g_pdum_hi)) hit = 0;
                        if (g_pdum_kinds && !(g_pdum_kinds & (1u << ps))) hit = 0;
                        if (g_pdum_nf) { int f = 0; for (int q = 0; q < g_pdum_nf; q++) if ((uint32_t)t->d.format == g_pdum_f[q]) f = 1; if (!f) hit = 0; }
                        if (hit) fits = 0; }
                    if (fits) { warm = pool_mark_warm(k); vk_tex_pool_read(warm && pool_mark_real()); int ok = vk_tex_pool_ok(t); vk_tex_pool_read(0);   // (DM_VK_POOL_MARK, as ring_entry: no first use for an ID no shader reads lately; DM_VK_POOL_BIG_READ)
                        if (ok == 1 && !warm) ok = 0;
                        if (ok == 1) { if (lazy_n < POOL_LAZY_N && lazy_b < POOL_LAZY_B) { lazy_n++; lazy_b += t->L.size; } else { ok = 0; deferred++; } }
                        if (!ok) { fits = 0; skipped++; } } }
                if (t) idlog_note(k, (int)(hh & 0xfffff), ps, t, v, fits, -2, warm, !fits, "set");
                if (fits) { tex_t source; if (sources.valid) source = *t;
                    if (!warm) vk_tex_pool_cold(1);
                    tex_desc_for(st, &vb, hh, &d[k], 0); d[k].sampler = VK_NULL_HANDLE;
                    if (!warm) vk_tex_pool_cold(0);
                    if (!d[k].imageView) d[k] = dummy; else filled[ps]++;
                    if (sources.valid) {
                        if (d[k].imageView == dummy.imageView) sources.valid = 0;
                        else tbl_sources_add(&sources, &source);
                    }
                } else d[k] = dummy;
            }
            w[nwr++] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, (uint32_t)(POOL_B0 + ps), 0, (uint32_t)NP, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, d, NULL, NULL};
        }
        vk_tex_pool_fill(0);
        // Deferred/no-content entries can become usable from CPU writes without registry changes.
        // Keep rebuilding those sets until every eligible source has a concrete descriptor.
        if (deferred || skipped) sources.valid = 0;
        if (poolmask & (1u << POOL_TEX_SLOTS)) {
            d[0] = (VkDescriptorImageInfo){vk_dummy_sampler(), VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL};
            int hw = vk_samp_id_max() - g_pool_samp_base + 1; if (hw > NS) hw = NS;
            // The registry ID includes the pool base; only the guest-local ID is 12 bits.
            for (int k = 1; k < NS; k++) { VkSampler sm = k < hw && !(g_pdum_kinds & 16) ? vk_samp_by_id(g_pool_samp_base + k) : VK_NULL_HANDLE;   // DM_VK_POOL_DUMMY_KINDS bit 4: the dummy sampler throughout (diagnostic)
                if (sm) filled[POOL_TEX_SLOTS]++; d[k] = (VkDescriptorImageInfo){sm ? sm : vk_dummy_sampler(), VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL}; }
            w[nwr++] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, POOL_SAMP_B, 0, (uint32_t)NS, VK_DESCRIPTOR_TYPE_SAMPLER, d, NULL, NULL};
        }
        g_pool_builds++;
        if (g_pool_builds <= 4 || !(g_pool_builds & (g_pool_builds - 1))) VKLOG("texture pool tables: build %llu (stage %d shader %016llx): %u 2D, %u 2D-array, %u cube, %u 3D textures of %d entries, %u samplers of %d; %d first uses made (%u deferred to a later fill, %u left the dummy: no contents and too large, or storage gone); the highest IDs registered %d / %d (pool bases %d / %d)",
            (unsigned long long)g_pool_builds, st, (unsigned long long)(s ? s->key : 0), filled[0], filled[1], filled[2], filled[3], NP, filled[4], NS, lazy_n, deferred, skipped, vk_tex_id_max(), vk_samp_id_max(), g_pool_tex_base, g_pool_samp_base);
        if ((poolmask & ((1u << POOL_TEX_SLOTS) - 1)) && vk_tex_id_max() - g_pool_tex_base >= NP) VKRED_ONCE(101, "texture pool table: a texture ID (%d) is registered past the table's %d entries: reads of it take the last entry (DM_VK_POOL_N raises the length)", vk_tex_id_max() - g_pool_tex_base, NP);
        if ((poolmask & (1u << POOL_TEX_SLOTS)) && vk_samp_id_max() - g_pool_samp_base >= NS) VKRED_ONCE(102, "sampler pool table: a sampler ID (%d) is registered past the table's %d entries", vk_samp_id_max() - g_pool_samp_base, NS);
    }
    for (int slot = 0; slot < TBL_SLOTS && ntbl; slot++) {
        const dmsv_bind *b = NULL; for (int i = 0; i < s->nbind && i < 96; i++) if (s->tbl[i] == 1 + slot) b = &s->b[i];
        dmsv_bind vb = b ? *b : (dmsv_bind){.kind = RK_TEX_UBO, .desc = RD_SAMPLED, .dim = (uint8_t)(slot == 2 ? 3 : 1), .flags = (uint8_t)(slot == 1 ? 1 : 0), .samp = RS_TEX, .reg = (int16_t)s->tbl_reg, .off = s->tbl_off};
        VkDescriptorImageInfo dummy = {vk_dummy_sampler(), vk_dummy_view(vb.dim, vb.flags & 1, 0, 0, 0), VK_IMAGE_LAYOUT_GENERAL}, *d = ii + (size_t)slot * (size_t)N;
        for (uint32_t k = 0; k < n; k++) {
            uint64_t hh = mem_handle(words[2 * k]); int tid = (int)(hh & 0xfffff); const view_t *v = NULL; const tex_t *t = NULL; int fits = 0;
            if (tid && vk_tex_by_id(tid, &v, &t) && t) { int target = v && v->set_target ? v->target : t->d.target;
                fits = vb.dim == 3 ? (t->d.width == t->d.height && (target == 8 || target == 9 || (target == 4 && t->d.depth >= 6))) : (target == 1 || target == 4 || target == 8 || target == 9);
                if (fits && view_num(t, v)) fits = 0; }   // (the arrays declare floating-point texels)
            if (fits) { tex_desc_for(st, &vb, hh, &d[k], 0); if (!d[k].imageView) d[k] = dummy; } else d[k] = dummy;
        }
        for (uint32_t k = n; k < (uint32_t)N; k++) d[k] = dummy;
        w[nwr++] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, (uint32_t)slot, 0, (uint32_t)N, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, d, NULL, NULL};
    }
    nwr += (uint32_t)pool_mark_write(set, &w[nwr]);   // (DM_VK_POOL_MARK: the marks binding of every set 0 built)
    if (nwr) vkUpdateDescriptorSets(V.dev, nwr, w, 0, NULL);
table_ready:
    // A lazy upload or view/drop change during this fill invalidates the proof.
    // Keep the newly recorded descriptors, but publish no reusable overflow.
    if (overflow) tbl_overflow_save(set, poolmask, &overflow_before, overflow_logpos);
    if (persistent) tbl_persist_save(&persistent_key, set, &sources);
    tbl_sources_free(&sources); g_tbl_full_ns += tick() - build_start;
    g_tblc[c] = (typeof(g_tblc[0])){h, g_set_epoch, gtex, gsamp, n, gpool, kinds, g_pool_tex_base, g_pool_samp_base, set};
    tbl_trace(c, st, s, 0);
    g_tbl_builds++; g_ns_tbl += tick() - t0;
    if (g_tbl_builds <= 4 || !(g_tbl_builds & (g_tbl_builds - 1))) VKLOG("texture tables: %llu sets built (%llu reused, %llu bound, %llu with the pool tables; %.1f ms in all), the longest %u handles of %u bytes bound; stage %d shader %016llx uniform buffer %d +%d: %u handles", (unsigned long long)g_tbl_builds, (unsigned long long)g_tbl_hits, (unsigned long long)g_tbl_binds, (unsigned long long)g_pool_builds, g_ns_tbl / 1e6, g_tbl_max_n, g_tbl_max_bytes, st, (unsigned long long)(s ? s->key : 0), s ? s->tbl_reg : -1, s ? s->tbl_off : -1, n);
    return set;
}

// ---------------- draws ----------------
// What the draws of the command buffer being recorded set last: a draw that would set the same again records nothing. Vulkan keeps dynamic state and
// bindings for the whole command buffer, across render passes and across pipelines that declare the same dynamic state (every one of ours, build_pipeline);
// a new command buffer (g_cmd_gen, gfx_vk_core.c) starts empty. Xenoblade Chronicles 3 docked: ~1,900 draws a frame, each with 10 dynamic-state calls and
// its binds, most the same as the draw before; the driver's time grows with what is recorded (vkEndCommandBuffer too). DM_VK_X_NOBC=1: everything every draw
extern uint64_t g_cmd_gen;
static struct { uint64_t gen; VkViewport vp; VkRect2D sc; float bc[4]; int sm[2], sw[2], sr[2], line; p_poly_offset po; VkPipelineLayout lay; uint32_t nsets, ndofs;
                VkDescriptorSet sets[VK_NSETS], tbl; uint32_t dofs[3 * 96]; VkBuffer vb[17]; VkDeviceSize vo[17]; VkBuffer ib; VkDeviceSize io; VkIndexType it; } g_bc;

static void vb_batch_report(int force) {
    static uint64_t next;
    if (!force && g_tex_frame < next) return;
    next = g_tex_frame + 600;
    VKLOG("vertex buffer bind requests at present %llu mode %d: mode0 equivalent singles %llu calls %llu; mode1 equivalent singles %llu calls %llu",
          (unsigned long long)g_tex_frame, g_vb_batch,
          (unsigned long long)g_vb_bind_n[0][0], (unsigned long long)g_vb_bind_n[0][1],
          (unsigned long long)g_vb_bind_n[1][0], (unsigned long long)g_vb_bind_n[1][1]);
}
// Bind only contiguous changed slots. Holes retain their previous state; the
// caller has already resolved every set bit and owns these arrays through this
// call. The DQ wrapper copies each run when recording is deferred.
static uint32_t vb_bind_runs(VkCommandBuffer cb, uint32_t changed, const VkBuffer *buffers, const VkDeviceSize *offsets) {
    uint32_t calls = 0;
    while (changed) {
        uint32_t first = (uint32_t)__builtin_ctz(changed), end = first + 1;
        while (end < 17 && (changed & (1u << end))) end++;
        vkCmdBindVertexBuffers(cb, first, end - first, buffers + first, offsets + first);
        changed &= ~(((1u << (end - first)) - 1u) << first);
        calls++;
    }
    return calls;
}
static int bc_fresh(void) { if (g_bc.gen != g_cmd_gen || g_x_nobc || g_bc_stale) { g_bc_stale = 0; memset(&g_bc, 0, sizeof g_bc); g_bc.gen = g_cmd_gen; g_bc.it = (VkIndexType)-1; return 1; } return 0; }
#define BC_SAME(field, val) (!fresh && !memcmp(&g_bc.field, &(val), sizeof g_bc.field))
static void bc_index(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkIndexType t) {
    int fresh = bc_fresh(); if (!fresh && g_bc.ib == b && g_bc.io == o && g_bc.it == t) return;
    vkCmdBindIndexBuffer(cb, b, o, t); g_bc.ib = b; g_bc.io = o; g_bc.it = t;
}
static void set_dynamic(VkCommandBuffer cb) {
    int fresh = bc_fresh();
    float x = S.vp[0][0], y = S.vp[0][1], w = S.vp[0][2], h = S.vp[0][3];
    if (w == 0 && h == 0) { w = (float)S.pass_w; h = (float)S.pass_h; }
    VkViewport vp = {x, y, w, h, S.dnear, S.dfar};
    if (g_lower_left && !g_flipy) { vp.y = (float)S.pass_h - y; vp.height = -h; }   // lower-left viewports count y from the bottom
    else if (!g_lower_left && g_flipy) { vp.y = y + h; vp.height = -h; }        // clip space y up over the same top-left rectangle
    // Viewport swizzle (Absolum's FNA3D sets NEGATIVE_Y every frame; Advance Wars 1+2's Unity sets it too): NEGATIVE_Y negates clip y, the same as the viewport flipped about
    // its centre; facing is decided after the viewport transform in Vulkan as on NVN, so the winding stays. Other swizzles are drawn unswizzled (nvn_mtl.m does the same)
    { uint32_t sw; memcpy(&sw, S.vp_sw[0], 4);
      if (sw == 0x100) { vp.y += vp.height; vp.height = -vp.height; }
      else if (sw) VKRED_ONCE(81, "viewport swizzle %d,%d,%d,%d not implemented (drawn unswizzled)", S.vp_sw[0][0], S.vp_sw[0][1] ^ 2, S.vp_sw[0][2] ^ 4, S.vp_sw[0][3] ^ 6); }
    if (vp.minDepth < 0) vp.minDepth = 0; if (vp.maxDepth > 1) vp.maxDepth = 1;
    if (!BC_SAME(vp, vp)) { vkCmdSetViewport(cb, 0, 1, &vp); g_bc.vp = vp; }
    VkRect2D sc = scissor_rect(); if (!BC_SAME(sc, sc)) { vkCmdSetScissor(cb, 0, 1, &sc); g_bc.sc = sc; }
    { int32_t vx0 = (int32_t)fmaxf(vp.x, 0), vy0 = (int32_t)fmaxf(fminf(vp.y, vp.y + vp.height), 0), vx1 = (int32_t)(vp.x + vp.width), vy1 = (int32_t)fmaxf(vp.y, vp.y + vp.height);   // what this draw can touch
      int32_t x0 = sc.offset.x > vx0 ? sc.offset.x : vx0, y0 = sc.offset.y > vy0 ? sc.offset.y : vy0, x1 = sc.offset.x + (int32_t)sc.extent.width < vx1 ? sc.offset.x + (int32_t)sc.extent.width : vx1, y1 = sc.offset.y + (int32_t)sc.extent.height < vy1 ? sc.offset.y + (int32_t)sc.extent.height : vy1;
      if (x0 < g_pass_bb[0]) g_pass_bb[0] = x0; if (y0 < g_pass_bb[1]) g_pass_bb[1] = y0; if (x1 > g_pass_bb[2]) g_pass_bb[2] = x1; if (y1 > g_pass_bb[3]) g_pass_bb[3] = y1; }
    if (!BC_SAME(bc, S.blendc)) { vkCmdSetBlendConstants(cb, S.blendc); memcpy(g_bc.bc, S.blendc, sizeof g_bc.bc); }
    if (!BC_SAME(sm, S.smask)) { vkCmdSetStencilCompareMask(cb, VK_STENCIL_FACE_FRONT_BIT, (uint32_t)S.smask[0]); vkCmdSetStencilCompareMask(cb, VK_STENCIL_FACE_BACK_BIT, (uint32_t)S.smask[1]); memcpy(g_bc.sm, S.smask, sizeof g_bc.sm); }
    if (!BC_SAME(sw, S.swmask)) { vkCmdSetStencilWriteMask(cb, VK_STENCIL_FACE_FRONT_BIT, (uint32_t)S.swmask[0]); vkCmdSetStencilWriteMask(cb, VK_STENCIL_FACE_BACK_BIT, (uint32_t)S.swmask[1]); memcpy(g_bc.sw, S.swmask, sizeof g_bc.sw); }
    if (!BC_SAME(sr, S.sref)) { vkCmdSetStencilReference(cb, VK_STENCIL_FACE_FRONT_BIT, (uint32_t)S.sref[0]); vkCmdSetStencilReference(cb, VK_STENCIL_FACE_BACK_BIT, (uint32_t)S.sref[1]); memcpy(g_bc.sr, S.sref, sizeof g_bc.sr); }
    if (!BC_SAME(po, S.pofs)) { vkCmdSetDepthBias(cb, S.pofs.units, S.pofs.clamp, S.pofs.factor); g_bc.po = S.pofs; }
    if (fresh || !g_bc.line) { vkCmdSetLineWidth(cb, 1.0f); g_bc.line = 1; }
}
static int g_no_cull = -1;
// When the driver refuses a submission (vkEndCommandBuffer), the next ones find the draw it refuses: only draws below a limit are recorded, the limit
// bisected between a submission that passed and one that failed; the draw found is logged with its whole state (vk_bisect_result, gfx_vk_core.c)
int g_bis_on, g_bis_lo, g_bis_hi, g_bis_trace = -1, g_bis_var;   // g_bis_var: the change tried on the found draw (1 depth bias values 0, 2 no depth bias, 3 dummy textures, 4 vertex offset 0, 5 zero vertex buffer, 6 a new pass)
static int draw_allowed(void) { int i = g_draw_i++; if (i == g_bis_trace) return g_bis_var == 7 ? 0 : 2;
    return !g_bis_on || i < (g_bis_lo + g_bis_hi) / 2; }
void vk_bisect_reset_count(void) { g_draw_i = 0; }
static int dbg_draw(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_DBG_DRAW"); v = e ? atoi(e) : 0; } return v; }   // debugging: 1 no draw calls, 2 no vertex buffers, 4 no descriptor sets
// a transfer read of 4 bytes of each buffer the addresses are in (outside a render pass, between barriers): see prepare_draw's runs of rasterizer discard
static void rd_read(const uint64_t *a, int n) {
    VkCommandBuffer cb = vk_cmd(); VkBuffer seen[16]; int ns = 0;
    for (int i = 0; i < n; i++) { VkBuffer b, db; VkDeviceSize o, dof; if (!vk_buf_at(a[i], 4, &b, &o)) continue;
        int dup = 0; for (int j = 0; j < ns; j++) dup |= seen[j] == b; if (dup) continue; seen[ns++] = b;
        vk_scratch(4, 4, &db, &dof); VkBufferCopy r = {o, dof, 4}; vk_img_barrier_all(cb); vkCmdCopyBuffer(cb, b, db, 1, &r); vk_img_barrier_all(cb); }
}
// everything a draw needs bound; 0 when the draw cannot be done (logged once per reason)
static int fs_buffers_before_draw(uint64_t key, VkCommandBuffer *cb) {
    if (!g_cs_buffers_n && !g_cs_images_n) return 1;
    // STORE preceding draws, copy bound native buffers outside rendering, then LOAD the attachments.
    // Do not land deferred uniforms: the selected descriptors may refer to their shadows.
    vk_end_pass(); *cb = vk_cmd();
    cs_trace_buffers_copy(*cb, key, 0);
    if (g_cs_images_n) cs_trace_images_copy(*cb, key, 0);
    g_cs_buffers_n = g_cs_buffers_reserved = 0;
    g_cs_images_n = g_cs_images_copies = 0;
    if (!begin_pass() || !pass_commit()) return 0;
    *cb = vk_cmd(); return 1;
}
static int pass_dump_draw_initial(VkCommandBuffer *cb) {
    if (g_pd_draw_before || !pass_dump_draw_ready()) return 1;
    g_pd_draw_before = 1;
    pass_dump_draw_checkpoint("before", 0, 0, 0, 0, 0, 0);
    if (!begin_pass() || !pass_commit()) return 0;
    *cb = vk_cmd(); return 1;
}
// A shader that writes memory: a store through a pointer into a storage buffer, a uniform block (only BufferBlock storage can be written) or an image, an image write, an
// atomic other than a load, a memory copy into such a pointer (SPIR-V scanned once). Without its SPIR-V: assumed to write. skip: a variable whose stores do not count (the
// pool read marks' buffer, DM_VK_POOL_MARK: host bookkeeping no draw of the game reads; counted, every pool shader would be compiled on the replay thread and end passes)
static int spv_wmem(const uint32_t *w, uint32_t n, uint32_t skip) {
    if (!w || n < 5 || w[0] != 0x07230203) return 1;
    uint32_t bound = w[3]; uint8_t *mp = calloc(bound ? bound : 1, 1); if (!mp) return 1;   // 1: a pointer type into memory, 2: a pointer into memory
    int wr = 0;
    for (uint32_t i = 5; i < n && !wr;) {
        uint32_t op = w[i] & 0xffff, wc = w[i] >> 16; if (!wc || i + wc > n) break;
        const uint32_t *o = w + i;
        if (op == 32 && wc >= 4 && o[1] < bound && (o[2] == 2 || o[2] == 11 || o[2] == 12 || o[2] == 5349)) mp[o[1]] = 1;   // OpTypePointer: Uniform, Image, StorageBuffer, PhysicalStorageBuffer
        else if (op == 59 && skip && wc >= 3 && o[2] == skip) {}   // (the marks' buffer, and the access chains into it: their pointers stay untracked)
        else if ((op == 65 || op == 66) && skip && wc >= 4 && o[3] == skip) {}
        else if ((op == 59 || op == 65 || op == 66 || op == 67 || op == 60 || op == 55 || op == 57 || op == 61 || op == 83 || op == 169 || op == 245) && wc >= 3 && o[1] < bound && o[2] < bound && mp[o[1]] == 1) mp[o[2]] = 2;   // OpVariable, access chains, OpImageTexelPointer; a pointer as a function's parameter or result, loaded, copied, selected
        else if (op == 62 && wc >= 3 && o[1] < bound && mp[o[1]] == 2) wr = 1;   // OpStore
        else if (op == 63 && wc >= 3 && o[1] < bound && mp[o[1]] == 2) wr = 1;   // OpCopyMemory
        else if (op == 99) wr = 1;   // OpImageWrite
        else if ((op >= 228 && op <= 242) || op == 5614 || op == 5615 || op == 6035) wr = 1;   // atomics but OpAtomicLoad (227)
        i += wc;
    }
    free(mp); return wr;
}
static int shader_wmem(vkshader_t *s) { if (!s) return 0; if (!s->wmem) s->wmem = spv_wmem(s->spv, s->nspv, s->mark_var) ? 1 : 2; return s->wmem == 1; }
static int order_feedback(int nst) {   // a stage of the draw samples one of the open pass's attachments (its images by their storage)
    for (int st = 0; st < nst; st++) {
        if (!S.sh[st]) continue;
        if (g_stn[st] > 32) return 1;
        for (int j = 0; j < g_stn[st]; j++) for (int a = 0; a < 9; a++) { const vkimg_t *im = P_att[a].im;
            if (im && im->pool == g_stimg[st][j].pool && g_stimg[st][j].off < im->off + im->size && im->off < g_stimg[st][j].off + g_stimg[st][j].size) return 1; }
    }
    return 0;
}
// The pipeline key of the draw about to be made from the replay state (S, the open pass): prepare_draw's, and predict_rest's for the draws after it
// (predict: no side effects, no logging). The descriptor-dependent fields (um, im: integer-texel variants) are filled by prepare_draw from its sets
static void pkey_fill(pkey *kp, int prim, int indexed, int var, int predict) {
    memset(kp, 0, sizeof *kp);
    for (int i = 0; i < 3; i++) kp->key[i] = S.sh[i] ? S.sh[i]->key : 0;
    if (S.sh[0] && S.sh[1] && !S.rast_discard) for (int i = 0; i < g_x_nflat; i++) if (kp->key[0] == g_x_flat[i]) kp->flat = (uint32_t)g_x_flat_mode[i] & 127;
    if (g_x_flatfs && S.sh[0] && S.sh[1] && !S.rast_discard && kp->key[1] == g_x_flatfs) kp->flat = (uint32_t)g_x_flatfs_mode & 127;
    kp->topo = topo(prim); kp->restart = S.prim_restart && (kp->topo == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP || kp->topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP || kp->topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN) && indexed;
    kp->raster_discard = S.rast_discard; kp->alt = (uint32_t)(g_spv_alt && (!g_spv_key || kp->key[0] == g_spv_key || kp->key[1] == g_spv_key || kp->key[2] == g_spv_key)); kp->cull = g_no_cull ? 0 : S.poly.cull;
    // counter-clockwise front faces in Vulkan's framebuffer: Vulkan's clip space has y down, Metal's up (nvn_mtl.m: CCW when (front == CCW) != lower left), and the
    // lower-left origin mode flips the viewport again, so CCW when (front == CCW) == lower left. Taken as given, upper-left games (NEO) culled their ground and walls
    kp->front = ((S.poly.front == NVN_FRONT_FACE_CCW) == (g_lower_left != 0)) != (g_flipy != 0); kp->mode = S.poly.mode; kp->depth_clamp = S.depth_clamp;
    kp->bias_en = (S.poly.offset_en & (S.poly.mode == 0 ? 1 : S.poly.mode == 1 ? 2 : 4)) != 0;
    if (var == 2) kp->bias_en = 0;
    if (var == 8) kp->raster_discard = 1;   // no fragment shader in the pipeline
    int has_depth = (S.daspect & VK_IMAGE_ASPECT_DEPTH_BIT) != 0, has_stencil = (S.daspect & VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
    kp->dt = has_depth && S.ds.dt; kp->dw = S.ds.dw; kp->df = S.ds.df; kp->st = has_stencil && S.ds.st;
    if (g_depth_func_fs && S.sh[1] && S.sh[1]->key == g_depth_func_fs) kp->df = (uint32_t)g_depth_func;
    static int npl; if (!predict && g_x_logfs && S.sh[1] && S.sh[1]->key == g_x_logfs && npl++ < 60) VKLOG("logfs: present %llu pass %d (%ux%u, %llu draws before): depth attachment %d test %d (state %d) func %u write %u; depth range %.9g %.9g; viewport %.1f %.1f %.1f %.1f",
        (unsigned long long)g_tex_frame, g_sub_pass - 1, S.pass_w, S.pass_h, (unsigned long long)g_pass_draws, has_depth, kp->dt, S.ds.dt, kp->df, kp->dw, S.dnear, S.dfar, S.vp[0][0], S.vp[0][1], S.vp[0][2], S.vp[0][3]);
    // A depth buffer that a fragment shader wrote through gl_FragDepth: Adreno's early culling (LRZ) then rejects whole triangles of later draws that test it, in some frames
    // and not others, with the same draws, state and depth contents. Hades II downsamples its scene depth into a 640x360 D24S8 with such a shader (Blit2DDepth), then
    // draws its lights into it with the depth test on and no depth write: the lights went out in turn every 24-48 frames (whole halves of light quads missing in pass dumps),
    // and Xenoblade Chronicles 3's cloud dome (its depth downsampled the same way) lost whole triangles. The light shader rewritten to write gl_FragDepth = gl_FragCoord.z
    // (the same depth, tested after the shader) brought the pulses to 0 in 5 recordings, against 8-21; neither writing the depth image back by transfer (one texel or the
    // whole image) nor waiting for the GPU after each submission changed them. So draws that test such a buffer (written in the last two presents) use that variant.
    // Not with a depth bias (gl_FragCoord.z need not carry it). DM_VK_FDZ=0 (live): never
    { vkimg_t *dim = has_depth ? P_att[8].im : NULL; vkshader_t *fsh = kp->raster_discard ? NULL : S.sh[1];
      if (!predict && dim && fsh && fsh->depth_repl && kp->dt && kp->dw) dim->fdz_frame = g_tex_frame + 1;   // (a prediction leaves the depth image as it is)
      kp->fdz = g_fdz && dim && fsh && !fsh->depth_repl && kp->dt && !kp->bias_en &&
          ((dim->fdz_frame && g_tex_frame + 1 - dim->fdz_frame <= 2) || (g_fdz_fs && fsh->key == g_fdz_fs)); }
    kp->sf[0] = S.ds.sf_f; kp->sf[1] = S.ds.sf_b; kp->sfail[0] = S.ds.fail_f; kp->szfail[0] = S.ds.zfail_f; kp->szpass[0] = S.ds.zpass_f; kp->sfail[1] = S.ds.fail_b; kp->szfail[1] = S.ds.zfail_b; kp->szpass[1] = S.ds.zpass_b;
    // vertex input: every location the vertex shader reads
    vkshader_t *vsh = S.sh[0]; uint32_t in_mask = vsh ? vsh->local[0] : 0, int_mask = vsh ? vsh->local[1] | vsh->local[2] : 0, sint_mask = vsh ? vsh->local[1] : 0;
    uint32_t used_streams = 0; int need_zero = 0;
    for (int loc = 0; loc < 16; loc++) {
        if (!(in_mask >> loc & 1)) continue;
        va_st a; memcpy(&a, &S.vattr[loc], 4);
        VkFormat f = a.fmt ? vertex_format(a.fmt, int_mask >> loc & 1, sint_mask >> loc & 1) : VK_FORMAT_UNDEFINED;
        if (f == VK_FORMAT_UNDEFINED || !S.vbuf[a.stream].address) { kp->attr[kp->nattr++] = (typeof(kp->attr[0])){(uint32_t)loc, 16, int_mask >> loc & 1 ? VK_FORMAT_R32G32B32A32_UINT : VK_FORMAT_R32G32B32A32_SFLOAT, 0}; need_zero = 1; continue; }
        kp->attr[kp->nattr++] = (typeof(kp->attr[0])){(uint32_t)loc, a.stream, f, a.offset};
        used_streams |= 1u << a.stream;
    }
    for (int s = 0; s < 16; s++) if (used_streams >> s & 1) kp->bind[kp->nbind++] = (typeof(kp->bind[0])){(uint32_t)s, S.vstream[s].stride, S.vstream[s].divisor ? 1u : 0u, S.vstream[s].divisor};
    if (need_zero) kp->bind[kp->nbind++] = (typeof(kp->bind[0])){16, 0, 0, 0};
    // attachments and blending
    kp->ncol = (uint32_t)S.ncol; kp->dfmt = S.dfmt; kp->samples = S.samples ? S.samples : 1; kp->a2c = S.ms.a2c;
    kp->logic_en = S.color.logic_op != 3 && S.color.logic_op != 0 && 0;   // logic ops: not on mobile render targets in version 1
    kp->logic_op = S.color.logic_op;
    for (int i = 0; i < S.ncol; i++) {
        kp->cfmt[i] = S.cfmt[i];
        kp->wmask[i] = S.cfmt[i] && S.sh[1] ? (S.chmask.mask >> (4 * i)) & 0xf : 0;   // no fragment shader: no colour written
        // Components outside the fragment shader's output map (SPH word 18; port of upstream 51ecd693b): the GPU leaves them as they were, the translator does not store them,
        // and Vulkan would write them undefined. DM_VK_OMAP=0 (start-up): no such mask
        { static int om = -1; if (om < 0) { const char *e = getenv("DM_VK_OMAP"); om = !(e && *e == '0'); }
          if (om && kp->wmask[i] && S.sh[1]->omap_known) kp->wmask[i] &= S.sh[1]->omap >> (4 * i) & 0xf; }
        const vkfmt_t *f = S.rt_has_col[i] ? vk_fmt(S.rt_col[i].d.format) : NULL;
        if (((S.color.blend_en >> i) & 1) && f && !f->is_int) {
            kp->blend_en |= 1u << i;
            kp->bl[i].src = S.blend[i].src_rgb; kp->bl[i].dst = S.blend[i].dst_rgb; kp->bl[i].srca = S.blend[i].src_a; kp->bl[i].dsta = S.blend[i].dst_a; kp->bl[i].eq = S.blend[i].eq_rgb; kp->bl[i].eqa = S.blend[i].eq_a;
        }
    }
    if (S.ncol > 1 && P_att[0].im == &g_s0_image) { kp->wmask[0] = 0; kp->blend_en &= ~1u; }   // slot 0's scratch (DM_VK_SLOT0_FILL): nothing written there
    if (g_mrt_active) { kp->wmask[1] = 0xf; kp->blend_en &= ~2u; } // probe output is independent of original output map/blend state
    // Dual-source blending: NVN blends colour target 0 with the shader's output 1 as its second source (factors SRC1_*, 0x10-0x13), the translator declares that output at
    // location 1, and Vulkan takes the second source only from location 0, index 1 (with location 1 the blend reads undefined values: Pokémon Legends: Arceus's post effects,
    // shader ha_post_effects variation 4, washed the whole picture out; the validation layer named it). Such a pipeline takes the fragment shader's dual-source variant
    #define SRC1F(x) ((x) >= 0x10 && (x) <= 0x13)
    kp->dual = (kp->blend_en & 1) && S.sh[1] && !kp->raster_discard && (SRC1F(kp->bl[0].src) || SRC1F(kp->bl[0].dst) || SRC1F(kp->bl[0].srca) || SRC1F(kp->bl[0].dsta));
    #undef SRC1F
    // Maxwell's alpha test (nvnColorStateSetAlphaTest / SetAlphaRef): colour 0's alpha against the reference, the fragment dropped when the comparison fails. Not when colour 0
    // is an integer target or absent (as OpenGL and nvn_mtl.m atest_key). Donkey Kong Bananza's Skills grid: ui2d clears each icon capture's rectangle of the UI target
    // with a quad of alpha 0 and blending off under GREATER 0 before copying the rectangle; drawn without the test, every cell was an opaque black square
    { uint32_t af = S.color.alpha_func; const vkfmt_t *f0 = S.ncol && S.rt_has_col[0] ? vk_fmt(S.rt_col[0].d.format) : NULL;
      if (af >= 1 && af <= 7 && S.sh[1] && !kp->raster_discard && S.cfmt[0] && f0 && !f0->is_int) { kp->atest = af; if (af != 1) memcpy(&kp->aref, &S.alpha_ref, 4); if (kp->aref == 0x80000000u) kp->aref = 0; } }
    kp->clip_neg1 = !g_depth_zero;
}
// The draw as NVN has it (DM_VK_FAST_DRAW, on with nx2android's Turnip; 0: off; 2: checked, see below). NVN binds state objects and buffer addresses and draws; the
// game sets most of them again before every draw, to what they were. Deriving the pipeline key, the pipeline, the stages' sets and the dynamic state from that for every
// draw is what this replay did (Donkey Kong Bananza's hub, 7,650 draws a frame: 1.6 ms of pipeline keys and 2.4 ms of sets a frame on the Odin 3, of 14 ms). A draw whose
// state is the draw before's in everything but its uniform buffers, its vertex buffers and its index range needs none of that: the pipeline and the sets are the ones
// bound, the uniform buffers go to the driver by address (xubo_send) and the vertex buffers are bound below as ever.
// What "the same" is: the last draw went the whole way with nothing special about it (g_fd.ok, set where it ends), every command since was a state bind, a uniform or
// vertex buffer bind or a draw (fd_keeps; anything else, a target change, a clear, a copy, a uniform update, ends it), the command buffer, pass, submission and pools are
// the same, and the state the pipeline and the sets are made from compares equal: the program and its shaders, the handles' signatures (S.bind_sig, the set memo's own
// key), the storage buffers (the driver block holds their addresses), the push constants, the base instance and the state objects, viewports and scissor. A shader
// whose set depends on a uniform buffer's content or address in any other way than a by-address slot never qualifies (fd_shader).
// DM_VK_FAST_DRAW=2: such a draw is derived in full all the same and what comes out is compared with what the fast way would have used; differences are counted and
// the first ones logged (the pipeline or its key, the dynamic offsets, the sets' handles: a set made again with the same content is a difference too)
static struct { int ok, prim, indexed, sub_pass, nsets; uint32_t binst, pool, ndofs; uint64_t gen, epoch; VkPipeline p; const void *prog; vkshader_t *sh[6]; int prog_ok;
                uint64_t stage_gen[3], ssbo_gen, push_gen, bind_sig[6], tex, samp, table_frame, ubd; unsigned poolmask; int handle_table; p_bind_buf ssbo[3][16]; int reads_ssbo; uint8_t a[offsetof(__typeof__(S), vbuf) - offsetof(__typeof__(S), blend)],
                b[offsetof(__typeof__(S), rt_col) - offsetof(__typeof__(S), vp)]; VkDescriptorSet sets[VK_NSETS], tbl; uint32_t dall[3 * 96], at[VK_NSETS + 1]; pkey k; } g_fd;
static int g_fd_mode = -1; static uint64_t g_fd_n[12], g_fd_brk[64];   // [0] taken, [1] not ok, [2..8] the first thing that differed, [9..11] checked: pipeline, offsets, sets
static uint8_t g_fd_keeps[64]; static uint64_t g_nat_n, g_nat_refused, g_nat_why[5]; static _Atomic uint64_t g_nat_rec[8]; static uint64_t g_lane_n;   // (g_nat_rec: draws recorded, with packets, and without: first of its recording, no program facts, a buffer, other; g_nat_why: hints not called: none in front of the draw, the draw before did not draw, deferred updates wait, stale)   // (g_lane_n: the taken ones that went to the driver's draw entry, lane_draw)
static enum table_reuse_reason fd_table_reuse_reason(void) {
    // CPU handle arrays depend on uniform contents, not merely bound handles.
    if (g_fd.handle_table) return TFR_HANDLES;
    if (!g_fd.tbl && !g_fd.poolmask)
        return g_fd.tex != g_tex_gen || g_fd.samp != __atomic_load_n(&g_samp_gen, __ATOMIC_ACQUIRE) ? TFR_GENERATION : TFR_OK;
    if (!g_table_fast_draw) return TFR_DISABLED;
    if (g_x_nosetc || (g_x_nosetc_bits & 8) || g_var_now) return TFR_CONTEXT;
    if (!g_fd.ok || g_fd.gen != g_cmd_gen || g_bc.gen != g_cmd_gen ||
        g_bc_stale || g_fd.epoch != g_set_epoch || S.pass_open != 1 ||
        g_fd.sub_pass != g_sub_pass || S.bound_pipe != g_fd.p) return TFR_CONTEXT;
    if (!g_fd.tbl || g_bc.tbl != g_fd.tbl) return TFR_BOUND;
    if (!g_fd.poolmask || g_ring_on != 1 || g_ring_one < 0) return TFR_NOT_RING;
    int persistent = g_ring_cur >= 0 && g_ring_cur < g_ring_n && g_ring[g_ring_cur].set == g_fd.tbl;
    if (!persistent && (g_ring_one || g_tbl_overflow.slot.set != g_fd.tbl)) return TFR_NOT_RING;
    // A canonical draw performs prefetch/first-use maintenance each present.
    if (g_fd.table_frame != g_tex_frame) return TFR_FRAME;
    if (vk_ubd_pending() || g_fd.ubd != g_ubd_gen) return TFR_UBD;
    tbl_overflow_identity identity;
    if (!tbl_overflow_identity_get(&identity)) return TFR_SNAPSHOT;
    enum table_reuse_reason reason = persistent ? tbl_ring_reuse_reason(&g_ring[g_ring_cur], &identity.ring) :
        tbl_overflow_reuse_reason(g_fd.tbl, g_fd.poolmask, &identity);
    if (reason != TFR_OK) return reason;
    // Stage sets can also contain direct sampled resources, beyond set 0.
    if (g_fd.tex != g_tex_gen || g_fd.samp != identity.ring.sampgen) return TFR_GENERATION;
    return TFR_OK;
}
static void fd_init(void) {
    const char *e = getenv("DM_VK_FAST_DRAW"); g_fd_mode = e && *e ? atoi(e) : V.tu_x_ubos ? 1 : 0; if (!V.tu_x_ubos) g_fd_mode = 0;
    static const uint8_t keep[] = {OP_END, OP_BEGIN, OP_JUMP, OP_CALL, OP_SIGNAL_EVENT, OP_REPORT_COUNTER, OP_RESET_COUNTER, OP_FENCE_SYNC, OP_WAIT_EVENT, OP_WAIT_SYNC, OP_RENDER_COND,
                                   OP_VIEWPORTS, OP_SCISSOR, OP_DEPTH_RANGE, OP_BIND_PROGRAM, OP_BIND_STATE, OP_BIND_VATTR, OP_BIND_VSTREAM, OP_BIND_VBUF, OP_BIND_VBUF1,
                                   OP_BIND_UBO, OP_BIND_UBO_SMALL, OP_BIND_SSBO, OP_BIND_TEX, OP_BIND_SAMP, OP_BIND_IMG, OP_BIND_TEX1, OP_STENCIL, OP_POLY_OFFSET, OP_ALPHA_REF, OP_PUSH_CONST, OP_DRAW, OP_DRAW_IDX,
                                   OP_BLEND_COLOR, OP_DEPTH_CLAMP, OP_RAST_DISCARD, OP_PRIM_RESTART, OP_VP_SWIZZLE};   // (state in S between vp and rt_col, compared: the blend colour was the record that ended most runs)
    for (size_t i = 0; i < sizeof keep; i++) if (keep[i] < 64) g_fd_keeps[keep[i]] = 1;
    if (g_fd_mode) VKLOG("draws that differ from the draw before only in uniform buffers, vertex buffers and index range keep its pipeline and sets (DM_VK_FAST_DRAW=%d%s)", g_fd_mode, g_fd_mode == 2 ? ": checked against the full derivation" : "");
}
static int fd_shader(vkshader_t *sh) {   // its set is the same while its handles, storage buffers and push constants are: every constant buffer it has goes by address
    if (!sh) return 1;
    if (!set_memo_ok(sh) || sh->storage_images == 1) return 0;   // (storage images: stage_storage_prepare has work before each of its draws)
    for (int i = 0; i < sh->nbind; i++) if (sh->b[i].kind == RK_CBUF && !xubo_dyn(sh, i)) return 0;
    return 1;
}
// Whether a shader reads the bound storage buffers at all: a storage buffer binding (RK_SBUF), or the driver block of bank 0 (RK_DRV, whose table holds their
// addresses: drv_shared), or primitive claims. Donkey Kong Bananza binds storage buffers for its compute work between draws whose shaders read none, and
// comparing them for every draw refused 30 % of the hub's draws
static int fd_reads_ssbo(const vkshader_t *sh) {
    if (!sh) return 0;
    if (sh->gs_claim_invocations) return 1;
    for (int i = 0; i < sh->nbind; i++) if (sh->b[i].kind == RK_SBUF || (sh->b[i].kind == RK_DRV && sh->b[i].reg == 0)) return 1;
    return 0;
}
// The two snapshots span blend through vertex streams and viewport through
// alpha reference. A draw can keep their equality through buffer bindings.
// Other commands and new command lists require a full comparison again.
static int g_fd_static_clean;
static inline int fd_preserves_static(unsigned op) {
    switch (op) {
    case OP_DRAW: case OP_DRAW_IDX:
    case OP_BIND_VBUF: case OP_BIND_VBUF1:
    case OP_BIND_UBO: case OP_BIND_UBO_SMALL: case OP_BIND_SSBO:
        return 1;
    default:
        return 0;
    }
}
static int fd_same(int prim, int indexed, int var) {
    uint32_t vk_pool_gen(void); int w, ssbo_other = 0;
    // the storage buffers: their change counter first, and their bytes only when it moved. The game binds a register to another buffer and back between two draws
    // (Donkey Kong Bananza: by the counter alone 29 % of the hub's draws were refused, by the bytes 0.05 %); comparing the bytes at every draw was 1.2 KB a draw
    if (g_fd.ok) { uint64_t g = g_ssbo_gen[0] + g_ssbo_gen[1] + g_ssbo_gen[2];
        if (g != g_fd.ssbo_gen) {
            // Unchanged stages retain their snapshots. An intervening bind
            // may restore the original bytes, so still compare changed stages.
            if (g_fd.reads_ssbo) {
                for (int st = 0; st < 3; ++st) {
                    if (g_fd.stage_gen[st] != g_ssbo_gen[st] &&
                        memcmp(S.ssbo[st], g_fd.ssbo[st], sizeof g_fd.ssbo[st])) {
                        ssbo_other = 1;
                        break;
                    }
                }
            } else {
                memcpy(g_fd.ssbo, S.ssbo, sizeof g_fd.ssbo);
            }
            if (!ssbo_other) {
                g_fd.ssbo_gen = g;
                memcpy(g_fd.stage_gen, g_ssbo_gen, sizeof g_fd.stage_gen);
            }
        }
    }
    if (!g_fd.ok) w = 1;
    else if (var || g_tracing || g_fd.prim != prim || g_fd.indexed != indexed || g_fd.binst != g_draw_binst || g_fd.gen != g_cmd_gen || g_bc.gen != g_cmd_gen || g_bc_stale || g_fd.epoch != g_set_epoch ||
             g_fd.sub_pass != g_sub_pass || S.pass_open != 1 || S.bound_pipe != g_fd.p || g_fd.pool != vk_pool_gen()) w = 2;
    else if ((const void *)S.prog != g_fd.prog || S.prog_ok != g_fd.prog_ok || memcmp(S.sh, g_fd.sh, sizeof S.sh)) w = 3;
    else if (memcmp(S.bind_sig, g_fd.bind_sig, sizeof S.bind_sig)) w = 4;
    else if (ssbo_other) w = 5;
    else if (!g_fd_static_clean && memcmp(&S.blend, g_fd.a, sizeof g_fd.a)) w = 6;
    else if (g_memo_push != g_fd.push_gen) w = 7;   // (counted where the graphics bank changes, push_constants)
    else if (!g_fd_static_clean && memcmp(&S.vp, g_fd.b, sizeof g_fd.b)) w = 8;
    else w = 0;
    if (!w || w == 5) {
        enum table_reuse_reason reason = fd_table_reuse_reason();
        if (g_fd.tbl || g_fd.poolmask || g_fd.handle_table) {
            g_table_attempts++;
            if (reason == TFR_OK) g_table_admitted++; else g_table_refused[reason]++;
        }
        if (reason != TFR_OK) w = 2;
    }
    g_fd_n[w]++;
    { static uint64_t n; if (!(++n & 0x7ffff)) { int top = 0; for (int i = 1; i < 64; i++) if (g_fd_brk[i] > g_fd_brk[top]) top = i;
        VKLOG("fast draws (cumulative, %llu draws): %llu taken; the others: the draw before not plain or a command between %llu (most often record %d, %llu times), other buffer, pass, base instance or bound pipeline %llu, "
              "program %llu, handles %llu, storage buffers %llu, state objects %llu, push constants %llu, viewports / scissor / stencil %llu; checked: %llu pipelines, %llu offsets, %llu sets differed",
              (unsigned long long)n, (unsigned long long)g_fd_n[0], (unsigned long long)g_fd_n[1], top, (unsigned long long)g_fd_brk[top], (unsigned long long)g_fd_n[2], (unsigned long long)g_fd_n[3], (unsigned long long)g_fd_n[4],
              (unsigned long long)g_fd_n[5], (unsigned long long)g_fd_n[6], (unsigned long long)g_fd_n[7], (unsigned long long)g_fd_n[8], (unsigned long long)g_fd_n[9], (unsigned long long)g_fd_n[10], (unsigned long long)g_fd_n[11]);
        VKLOG("native draws (cumulative): %llu of the taken went to the driver from the draw record; %llu of those as the packets written when the game recorded them (tu_x_words; %llu times the driver refused); "
              "lane draws without them: no hint %llu, the draw before did not draw %llu, deferred updates waiting %llu, other binds than the hint counted %llu, stale (pools changed or other bound values) %llu; recorded draws %llu: %llu with packets, without: indirect or unusual %llu, too many buffers %llu, a uniform buffer %llu, a vertex or index buffer %llu, the encoder %llu; draws recorded in a recording this thread has no facts of %llu",
              (unsigned long long)g_lane_n, (unsigned long long)g_nat_n, (unsigned long long)g_nat_refused, (unsigned long long)g_nat_why[0], (unsigned long long)g_nat_why[1], (unsigned long long)g_nat_why[2], (unsigned long long)g_nat_why[3], (unsigned long long)g_nat_why[4],
              (unsigned long long)atomic_load(&g_nat_rec[0]), (unsigned long long)atomic_load(&g_nat_rec[1]), (unsigned long long)atomic_load(&g_nat_rec[2]), (unsigned long long)atomic_load(&g_nat_rec[3]),
              (unsigned long long)atomic_load(&g_nat_rec[4]), (unsigned long long)atomic_load(&g_nat_rec[5]), (unsigned long long)atomic_load(&g_nat_rec[6]), (unsigned long long)atomic_load(&g_nat_rec[7])); } }
    // Storage can differ only when every other existing fast-draw condition
    // still holds. Preserve the original reason counters and default-off path.
    if (w == 5 && g_fast_storage && (g_fd_static_clean || !memcmp(&S.blend, g_fd.a, sizeof g_fd.a)) &&
        g_memo_push == g_fd.push_gen && (g_fd_static_clean || !memcmp(&S.vp, g_fd.b, sizeof g_fd.b))) return 2;
    if (!w) g_fd_static_clean = 1;
    return !w;
}
#include "gfx_vk_fast_storage.inc"
static int prepare_draw(int prim, int indexed) {
    if (g_mrt_active) mrt_abort(); // a previous selected draw returned before its GPU command
    // DM_VK_CB_DRAWS (read every submission, default 128, 0 = never): the replay is cut every that many draws and what is recorded goes to the GPU at once
    // (vk_cmd_split), so the GPU works on the frame while the rest is replayed instead of after all of it: NEO's Scramble Crossing 36.7 → 15.7 ms a frame
    g_cb_draws++;   // the cut itself happens between passes (begin_pass); inside one only with DM_VK_PASS_SPLIT (below): a pass cut in two stores and reloads its attachments
    g_tracing = g_draw_i == g_bis_trace && g_bis_trace >= 0;
    // the change being tried applies to the found draw and every later one (the later draws are refused too: changing one draw alone proves nothing)
    int var = g_bis_trace >= 0 && g_draw_i >= g_bis_trace ? g_bis_var : 0; if (g_bis_var) g_tracing = 0;   // full logs only the first time
    g_var_now = 0;
    if (var == 6) vk_end_pass();   // a new pass for this draw
    if (g_noatt_open && S.pass_open) vk_end_pass();   // a pass with no attachments holds one draw (noatt_on): the next pass begins with a barrier after it
    // A program may have no fragment stage (a depth-only draw: NVN binds by stage mask, and Metroid Dread draws about nine a frame so in its intro; nvn_mtl.m makes them vertex-only pipelines):
    // drawn with no fragment shader and no colour written (Vulkan leaves colour outputs undefined without one), as before only rasterizer-discard draws were
    if (!S.sh[0]) { g_vkst.skip_prog++; VKRED_ONCE(50, "draw with a program whose shaders are not in the bundle: skipped"); return 0; }
    if (g_x_nogs && S.sh[2]) return 0;   // DM_VK_X_NOGS=1 (live, A/B): draws with a geometry shader are left out
    for (int i = 0; i < g_x_nskipvs; i++) if (S.sh[0]->key == g_x_skipvs[i]) return 0;
    if (g_x_cutfs && S.sh[1] && S.dfmt) {   // DM_VK_X_CUT_AFTER_FS
        if (S.sh[1]->key == g_x_cutfs) { g_x_cut_frame = g_tex_frame; g_x_cut_w = S.pass_w; g_x_cut_h = S.pass_h; }
        else if (g_x_cut_frame == g_tex_frame && S.pass_w == g_x_cut_w && S.pass_h == g_x_cut_h) return 0; }
    { int n = atomic_load_explicit(&g_x_nskipfs, memory_order_relaxed); for (int i = 0; i < n; i++) if (S.sh[1] && S.sh[1]->key == g_x_skipfs[i]) return 0; }   // Hidden layers / DM_VK_SKIP_FS   // DM_VK_X_SKIPVS=<key>[,<key>...] (live, up to 8): draws with these vertex shaders are left out
    // A run of draws with rasterizer discard gets a pass of its own: the pass ends where such a run begins and where it ends (and begin_pass puts a barrier
    // before the next). They are vertex shaders that write memory the later draws read: Xenoblade Chronicles 3 transforms its meshes with point draws
    // (724ddce6 then 37d04447, cf66cef4), which share passes with its G-buffer draws. NVN's GPU runs draws in order; Adreno, a tiled GPU, runs the vertex
    // shaders of a pass's draws in its binning pass, and draws read vertices not yet written: thin black slivers over the cliffs and grass in 17-20 of
    // 361 frames, 0 with this (0 also with the draws of 37d04447 and cf66cef4 left out). A pass for each such draw instead, splitting the runs, lost
    // Noah's hair (724ddce6's draws come in pairs in one pass); the run kept together draws it. About +1 ms of replay, +0.1 ms of GPU a frame, 33.2 ms
    // frames held. DM_VK_X_RDKEEP=1 (live, A/B): they stay in the pass
    // Where a run ends, the memory its shaders wrote is read by a transfer (rd_read): with barriers alone, the draws of the next passes still met vertices the
    // run had not written yet. Xenoblade Chronicles 3 sways its grass with point draws (5f6491f9 for its depth pre-pass, c0882609 for its G-buffer) whose records
    // the grass cards draw from, the G-buffer's with depth EQUAL against the pre-pass: whole blades failed the test and stayed black, a different few each frame
    // (the grass flicker, stable on the Switch). Grass blades the G-buffer never wrote: 900-2,300 a frame, 0 with this (8 dumps); flicker on screen 4.2-7.7
    // spiking blocks a frame, 0.0-0.5. Everything the two passes read matched (records over 60 frames, instances, index data, shader code: the G-buffer's
    // vertex shader drawing the pre-pass too changed nothing), and a full GPU wait after each submission, explicit barrier bits or a barrier to vertex input
    // did not help; drawing from a copy of the records did, as did a command buffer cut or a transfer read of the written buffer at either end of the run.
    // About +0.45 ms of GPU a frame, 33.2 ms frames held. DM_VK_RD_TOUCH=0 (live, A/B): no read
    { static int prev; static uint64_t wa[16]; static int nwa; int rd = S.rast_discard; if (!g_x_rdkeep && rd != prev && S.pass_open) vk_end_pass();
      if (rd) { if (!prev) nwa = 0; for (int r = 0; r < 16 && nwa < 16; r++) { uint64_t x = S.ssbo[0][r].addr; int have = 0; for (int i = 0; i < nwa; i++) have |= wa[i] == x; if (x && !have) wa[nwa++] = x; } }
      else if (prev && g_rd_touch && !S.pass_open) rd_read(wa, nwa);
      prev = rd; }
    // DM_VK_PASS_SPLIT=n (live, 0 = off): a pass is ended after every n of its draws and begun again on the same attachments (every load op LOAD: clears folded into
    // the first part's load ops are not run again), with a cut before it (begin_pass, g_psplit_now), so its first parts reach the GPU while the replay records the rest:
    // DM_VK_CB_DRAWS cuts only between passes, and Unicorn Overlord's battle map draws ~2,030 of its ~3,546 draws in one 1280x720 pass (13.3 ms of GPU, all after its
    // replay: the 15.5 ms GPU tail). Not inside a run of rasterizer discard (it stays in one pass, see above), and only a pass without depth: a pass that goes on with a
    // depth buffer begun in an earlier command buffer meets Adreno's stale LRZ (begin_pass). DM_VK_PASS_SPLIT_DEPTH=1 (live, A/B) splits those too, with begin_pass's
    // write-back of a depth texel (lrz_touch) before the second part. The pipeline, dynamic state, sets and buffers are bound again (vk_end_pass, g_cmd_gen); deferred
    // uniform updates stay deferred (the draws read their shadows), as at any cut. Only while vk_cmd_split can still begin a part: otherwise the pass would be cut for nothing
    if (S.pass_open == 1 && pass_split_due((uint64_t)g_cb_draws) && !S.rast_discard && (!S.daspect || g_psplit_depth)) {
        if (vk_cmd_parts_left() > 0) { { static int n; if (n++ < 3) VKLOG("pass split: pass %d (%ux%u) after %llu draws, depth %d", g_sub_pass - 1, S.pass_w, S.pass_h, (unsigned long long)g_pass_draws, S.dfmt); }
            vk_end_pass(); g_psplit_now = 1; } else vk_cmd_split_refused(1); }
    else if (g_psplit > 0 && S.pass_open == 1 && g_pass_draws == (uint64_t)g_psplit && S.daspect && !g_psplit_depth) { static int n; if (n++ < 3) VKLOG("pass split: pass %d (%ux%u) has depth (format %d): not split", g_sub_pass - 1, S.pass_w, S.pass_h, S.dfmt); }
    for (int st = 0; st < 3; st++) if (!(st == 1 && S.rast_discard)) stage_storage_prepare(st, S.sh[st]);
    if (g_order_pending) { g_order_pending = 0; g_order_check = S.pass_open == 1; }   // an order-only barrier kept the pass open: decided below, once the draw's images are known
    if (g_pruned_color && S.ms.a2c) vk_end_pass();
    if (!begin_pass() || !mrt_prepare(g_claim_draw.count, g_claim_draw.instances, prim, g_claim_draw.indirect, indexed)) { g_vkst.skip_rt++; return 0; }
    prune_masked_color();
    if (!pass_commit()) { g_vkst.skip_rt++; return 0; }
    uint32_t pruned_for_draw = g_pruned_color;
    if (g_x_tracepass >= 0 && g_sub_pass - 1 == g_x_tracepass) g_tracing = 1;
    uint64_t t0 = tick();
    VkCommandBuffer cb = vk_cmd();
    if (g_no_cull < 0) g_no_cull = getenv("DM_VK_NOCULL") != NULL;
    pkey k; int fd_hit = 0, fd_fast = 0, storage_check = 0;
    fd_storage_plan storage_plan;
    if (g_fd_mode < 0) fd_init();
    if (g_fd_mode) fd_hit = fd_same(prim, indexed, var);
    // Table shortcuts execute only in lane_draw, which resolves all draw buffers
    // before its final currentness check. This path resolves index/VB state later.
    if (g_fd_mode == 1 && (fd_hit == 1 || (fd_hit == 2 && g_fast_storage == 1)) && (g_fd.tbl || g_fd.poolmask || g_fd.handle_table)) fd_hit = 0;
    if (fd_hit == 2 && (!g_fstorage_attempted || g_fast_storage == 2)) {
        g_fstorage_attempted = 1;
        if (fd_storage_plan_make(&storage_plan)) {
            if (g_fast_storage == 1 && g_fd_mode == 1) {
                fd_storage_apply(cb, &storage_plan); if (storage_plan.lo >= 0) xubo_sent_invalidate(); k = g_fd.k; fd_fast = 1; g_var_now = 0;
                g_vkst.draws++; if (++g_pass_draws > g_vkst.max_pass_draws) g_vkst.max_pass_draws = g_pass_draws;
                xubo_send(cb, 0); goto fd_vb;
            }
            storage_check = 1;
        }
    }
    if (fd_hit == 1 && g_fd_mode == 1) {   // the draw before's pipeline and sets, as they are bound
        k = g_fd.k; fd_fast = 1; g_var_now = 0;
        g_vkst.draws++; if (++g_pass_draws > g_vkst.max_pass_draws) g_vkst.max_pass_draws = g_pass_draws;
        xubo_send(cb, 0);
        goto fd_vb;
    }
    pkey_fill(&k, prim, indexed, var, 0);
    int has_depth = (S.daspect & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
    // layout and pipeline
    VkDescriptorSetLayout dsl[VK_NSETS] = {vk_tbl_dsl()}; int nsets = 1;   // set 0: the texture table (the same layout in every graphics pipeline layout, so a bound table set outlives pipeline changes)
    for (int st = 0; st < 3; st++) if (S.sh[st] && !(st == 1 && k.raster_discard)) { dsl[S.sh[st]->set] = S.sh[st]->dsl; if (S.sh[st]->set + 1 > nsets) nsets = S.sh[st]->set + 1; }
    // the last draw's set layouts and what vk_pipeline_layout made of them (it fills absent stages with the empty layout): its lock and hash took ~10% of the
    // replay thread on Unicorn Overlord's battle map. Pipeline layouts are never destroyed
    static VkDescriptorSetLayout l_in[VK_NSETS], l_out[VK_NSETS]; static int l_n = -1; static VkPipelineLayout l_lay; VkPipelineLayout layout;
    if (nsets == l_n && !memcmp(dsl, l_in, sizeof l_in)) { memcpy(dsl, l_out, sizeof l_out); layout = l_lay; }
    else { memcpy(l_in, dsl, sizeof l_in); l_n = nsets; layout = l_lay = vk_pipeline_layout(dsl, nsets); memcpy(l_out, dsl, sizeof l_out); }
    gs_claim_prepare(S.sh[2]);
    int capture_buffers = S.sh[1] && !S.rast_discard && fs_buffer_match(S.sh[1]->key, S.pass_w, S.pass_h, g_claim_draw.count, g_claim_draw.indirect || g_fs_buffer_mesh);
    if (capture_buffers) { g_cs_buffers_n = g_cs_buffers_reserved = 0; g_cs_images_n = g_cs_images_copies = 0; g_fs_buffer_collect = 1; }
    // descriptor sets first: the views they are given decide which shader variants the pipeline takes (integer texels, vk_shader_module)
    g_var_now = var;
    VkDescriptorSet sets[VK_NSETS] = {0}, tbl = VK_NULL_HANDLE;
    uint32_t dofs[VK_NSETS][96], ndofs = 0, dall[3 * 96];
    uint64_t t1d = tick(), tx0 = g_prof_on ? g_prof_ns[1] : 0;
    vkshader_t *ts = NULL; int tst = 0; unsigned poolmask = 0;
    int saved_no_memo = g_x_nosetmemo;
    if (storage_check) { g_x_nosetmemo = 1; g_fstorage_collecting = 1; memset(g_fstorage_verify_hash, 0, sizeof g_fstorage_verify_hash); }
    uint64_t tq0 = g_prof_on ? tick() : 0;
    for (int st = 0; st < 3; st++) if (S.sh[st] && !(st == 1 && k.raster_discard)) {
        uint64_t m0 = g_set_memo; int n0 = g_stn[st]; g_stn[st] = 0; g_coll_st = st;   // the images it is collected with (vk_watch); a memoized set keeps the last ones
        sets[S.sh[st]->set] = stage_set(st, S.sh[st], dofs[S.sh[st]->set], NULL); k.um[st] = g_num_um; k.im[st] = g_num_im;
        g_coll_st = -1;
        if (g_set_memo != m0) { set_memo_t *mm = g_smcur[st];   // a hit: its own images, which g_stimg holds already when it was the last draw's entry too
            if (g_smown[st] == mm) g_stn[st] = n0; else { g_stn[st] = mm->nimg; memcpy(g_stimg[st], mm->img, sizeof(stimg_t) * (size_t)(mm->nimg > 32 ? 32 : mm->nimg)); g_smown[st] = mm; } }
        else g_smown[st] = g_smsaved[st];
        if (S.sh[st]->ntbl && !ts) { ts = S.sh[st]; tst = st; } poolmask |= tbl_kinds(S.sh[st]) >> TBL_SLOTS; }   // (two stages with tables of different sources: the first stage's; not seen)
    g_x_nosetmemo = saved_no_memo; g_fstorage_collecting = 0;
    g_fs_buffer_collect = 0;
    uint64_t tq1 = g_prof_on ? tick() : 0;
    pool_prefetch();
    uint64_t tq2 = g_prof_on ? tick() : 0;
    if (ts || poolmask) { tbl = tbl_set(ts ? tst : 0, ts, poolmask); g_table_canonical++; }   // set 0: the handle source and the union of every active stage's pool kinds
    if (g_prof_on) { uint64_t tq3 = tick(); g_prof2_ns[0] += tq1 - tq0; g_prof2_ns[1] += tq2 - tq1; g_prof2_ns[2] += tq3 - tq2; }
    if (g_order_check) {   // the order-only barrier before this draw (see g_order_keep): kept, or the pass ends here with it
        g_order_check = 0; vkshader_t *fs = k.raster_discard ? NULL : S.sh[1];
        if (g_pass_wmem || shader_wmem(S.sh[0]) || shader_wmem(fs) || shader_wmem(S.sh[2]) || order_feedback(3)) {
            uint64_t tq4 = g_prof_on ? tick() : 0; g_order_ended++; vk_end_pass(); vk_img_barrier_all(vk_cmd()); if (g_prof_on) g_prof2_ns[3] += tick() - tq4;
            if (!begin_pass() || !mrt_prepare(g_claim_draw.count, g_claim_draw.instances, prim, g_claim_draw.indirect, indexed)) { g_vkst.skip_rt++; return 0; }
            if (pruned_for_draw) prune_masked_color();
            if (!pass_commit()) { g_vkst.skip_rt++; return 0; }
            cb = vk_cmd();
        } else g_order_kept++;
    }
    g_pass_wmem |= shader_wmem(S.sh[0]) | shader_wmem(k.raster_discard ? NULL : S.sh[1]) | shader_wmem(S.sh[2]);
    uint64_t tdesc = tick() - t1d; g_vkst.ns_desc += tdesc; if (g_prof_on) { g_prof_ns[5] += tdesc; nested_tex += g_prof_ns[1] - tx0; }
    if (g_tracing) {
        VKLOG("  pipeline: topology %u restart %u discard %u cull %u front %u mode %u clamp %u bias %u; depth test %u write %u func %u stencil %u; attributes %u bindings %u; colour %u (format %u) samples %u a2c %u; blend enable %#x logic %u/%u; fragment depth variant %u (depth written by a shader at present %llu, now %llu)",
              k.topo, k.restart, k.raster_discard, k.cull, k.front, k.mode, k.depth_clamp, k.bias_en, k.dt, k.dw, k.df, k.st, k.nattr, k.nbind, k.ncol, k.cfmt[0], k.samples, k.a2c, k.blend_en, k.logic_en, k.logic_op,
              k.fdz, has_depth && P_att[8].im ? (unsigned long long)P_att[8].im->fdz_frame : 0ull, (unsigned long long)g_tex_frame + 1);
        if (k.st) VKLOG("  stencil: func %u/%u fail %u/%u zfail %u/%u pass %u/%u; compare mask %#x/%#x write mask %#x/%#x reference %#x/%#x", k.sf[0], k.sf[1], k.sfail[0], k.sfail[1], k.szfail[0], k.szfail[1], k.szpass[0], k.szpass[1],
                        (unsigned)S.smask[0], (unsigned)S.smask[1], (unsigned)S.swmask[0], (unsigned)S.swmask[1], (unsigned)S.sref[0], (unsigned)S.sref[1]);
        for (uint32_t i = 0; i < k.ncol; i++) VKLOG("  blend %u: src %#x dst %#x eq %u, alpha src %#x dst %#x eq %u, write mask %#x", i, k.bl[i].src, k.bl[i].dst, k.bl[i].eq, k.bl[i].srca, k.bl[i].dsta, k.bl[i].eqa, k.wmask[i]);
        for (int st_ = 0; st_ < 2; st_++) for (int r_ = 0; r_ < 16; r_++) if (S.ssbo[st_][r_].addr) VKLOG("  guest storage buffer: stage %d register %d address %#llx size %#llx", st_, r_, (unsigned long long)S.ssbo[st_][r_].addr, (unsigned long long)S.ssbo[st_][r_].size);
        { const vkfmt_t *f0 = S.ncol && S.rt_has_col[0] ? vk_fmt(S.rt_col[0].d.format) : NULL; VKLOG("  colour state: nvn blend enables %#x, target 0 bound %d nvn format %#x (vk %d, integer %d); nvn blend 0: src %#x dst %#x eq %u / %#x %#x %u; constants %g %g %g %g", (unsigned)S.color.blend_en, S.ncol ? S.rt_has_col[0] : 0, S.ncol ? (unsigned)S.rt_col[0].d.format : 0, f0 ? (int)f0->vk : -1, f0 ? f0->is_int : -1, (unsigned)S.blend[0].src_rgb, (unsigned)S.blend[0].dst_rgb, (unsigned)S.blend[0].eq_rgb, (unsigned)S.blend[0].src_a, (unsigned)S.blend[0].dst_a, (unsigned)S.blend[0].eq_a, S.blendc[0], S.blendc[1], S.blendc[2], S.blendc[3]); }
        for (uint32_t i = 0; i < k.nattr; i++) VKLOG("  attribute location %u binding %u format %u offset %u", k.attr[i].loc, k.attr[i].binding, k.attr[i].fmt, k.attr[i].off);
        for (uint32_t i = 0; i < k.nbind; i++) VKLOG("  binding %u stride %u rate %u divisor %u", k.bind[i].binding, k.bind[i].stride, k.bind[i].rate, k.bind[i].divisor);
    }
    if(g_mrt_active&&g_mrt_observer){
        uint32_t extra=(S.sh[1]->in_locs&~S.sh[0]->out_locs);
        if(k.um[0]||k.im[0]||k.um[1]||k.im[1]||extra||k.fdz||k.dual||k.atest||k.flat||k.logic_en){
            VKLOG("Flat observer: native shader variants needed; both originals retained");
            mrt_abort();return prepare_draw(prim,indexed);
        }
        k.alt=2; // immutable validated pair, distinct from generic ALT=1; never persisted
    }
    crumb_draw(k.key[0], k.key[1], k.key[2]);
    VkPipeline p = graphics_pipeline(&k, layout);
    uint64_t t1 = tick(); g_vkst.ns_pipe += t1 - t0 - tdesc;
    if (!p) { g_vkst.skip_pipe++; if (capture_buffers) { g_cs_buffers_n = g_cs_buffers_reserved = 0; g_cs_images_n = g_cs_images_copies = 0; } return 0; }
    if (capture_buffers && !fs_buffers_before_draw(S.sh[1]->key, &cb)) { g_vkst.skip_rt++; return 0; }
    if (!pass_dump_draw_initial(&cb)) { g_vkst.skip_rt++; return 0; }
    if (pass_dump_draw_ready()) {
        uint32_t bc[4]; memcpy(bc, S.blendc, sizeof bc);
        VKLOG("pd draw state: present=%llu submission=%llu prepared-draw=%d pipeline=%p keyhash=%016llx keybytes=%zu dt=%u dw=%u df=%u st=%u cull=%u front=%u discard=%u samples=%u blend=%#x logic=%u/%u constants=%08x/%08x/%08x/%08x",
            (unsigned long long)g_tex_frame, (unsigned long long)g_set_epoch, g_draw_i, (void *)p,
            (unsigned long long)fnv(1469598103934665603ull, &k, sizeof k), sizeof k, k.dt, k.dw, k.df, k.st,
            k.cull, k.front, k.raster_discard, k.samples, k.blend_en, k.logic_en, k.logic_op, bc[0], bc[1], bc[2], bc[3]);
        for (uint32_t i = 0; i < k.ncol; i++) VKLOG("pd draw blend: slot=%u format=%u mask=%#x src=%#x dst=%#x eq=%u srca=%#x dsta=%#x eqa=%u",
            i, k.cfmt[i], k.wmask[i], k.bl[i].src, k.bl[i].dst, k.bl[i].eq, k.bl[i].srca, k.bl[i].dsta, k.bl[i].eqa);
        for (int st = 0; st < 3; st++) if (S.sh[st]) VKLOG("pd draw stage: stage=%d key=%016llx in=%#x out=%#x uint=%#llx int=%#llx",
            st, (unsigned long long)k.key[st], S.sh[st]->in_locs, S.sh[st]->out_locs,
            (unsigned long long)k.um[st], (unsigned long long)k.im[st]);
        // Exact initialized key includes every module rewrite/layout/output flag,
        // rather than guessing which flags are material to this diagnostic.
        const unsigned char *raw = (const unsigned char *)&k;
        for (size_t off = 0; off < sizeof k; off += 64) { char hex[129]; size_t n = sizeof k - off; if (n > 64) n = 64;
            for (size_t i = 0; i < n; i++) snprintf(hex + 2 * i, 3, "%02x", raw[off + i]);
            VKLOG("pd draw pkey: offset=%zu hex=%s", off, hex);
        }
    }
    if (g_ubolog_key && g_ubolog_n > 0 && S.sh[0] && S.sh[0]->key == g_ubolog_key) {   // DM_VK_UBO_LOG: the pipeline the draw got, and its key's hash
        uint64_t kh = fnv(1469598103934665603ull, &k, sizeof k); VKLOG("ubo: present %llu pipeline %p key %016llx um %llx/%llx im %llx/%llx", (unsigned long long)g_tex_frame, (void *)p, (unsigned long long)kh,
              (unsigned long long)k.um[0], (unsigned long long)k.um[1], (unsigned long long)k.im[0], (unsigned long long)k.im[1]); }
    g_vkst.draws++; if (++g_pass_draws > g_vkst.max_pass_draws) g_vkst.max_pass_draws = g_pass_draws;
    if (p != S.bound_pipe && !S.bound_pipe) g_gd.valid = 0;   // (another pipeline was bound since: a clear's, a compute dispatch's; the dynamic state is set again)
    if (p != S.bound_pipe) { uint64_t tb = g_prof_on ? tick() : 0; vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p); S.bound_pipe = p; S.bound_dyn = gpl_is_dyn(p); if (!S.bound_dyn) g_gd.valid = 0; if (g_prof_on) g_prof_ns[4] += tick() - tb; }
    if ((S.sh[0] && (S.sh[0]->xfb || shader_wmem(S.sh[0]))) || (S.sh[1] && shader_wmem(S.sh[1])) || (S.sh[2] && (S.sh[2]->xfb || shader_wmem(S.sh[2])))) vk_dq_mark_shwrite(cb);
    set_dynamic(cb);
    if (S.bound_dyn) {
        gpl_set_dynamic(cb, &k);   // (a pipeline linked from per-shader parts: its vertex input, rasterizer and depth / stencil state, V.has_gpl_dyn)
        if (gpl_promote_on()) {
            static struct { VkPipeline p; uint16_t n; } ph[1024];
            unsigned pi = (unsigned)(((uintptr_t)p * 0x9E3779B97F4A7C15ull) >> 54);
            if (ph[pi].p != p) { ph[pi].p = p; ph[pi].n = 1; }
            else if (ph[pi].n < 257 && ++ph[pi].n == 256) promo_push(&k);
        }
    }
    if (var == 1) { vkCmdSetDepthBias(cb, 0, 0, 0); memset(&g_bc.po, 0xff, sizeof g_bc.po); }
    if (pass_dump_draw_ready()) VKLOG("pd draw dynamic: prepared-draw=%d viewport=%a/%a/%a/%a/%a/%a scissor=%d/%d/%u/%u bias=%a/%a/%a stencil-mask=%#x/%#x stencil-write=%#x/%#x stencil-ref=%#x/%#x",
        g_draw_i, g_bc.vp.x, g_bc.vp.y, g_bc.vp.width, g_bc.vp.height, g_bc.vp.minDepth, g_bc.vp.maxDepth,
        g_bc.sc.offset.x, g_bc.sc.offset.y, g_bc.sc.extent.width, g_bc.sc.extent.height,
        var == 1 ? 0. : (double)g_bc.po.units, var == 1 ? 0. : (double)g_bc.po.clamp, var == 1 ? 0. : (double)g_bc.po.factor,
        g_bc.sm[0], g_bc.sm[1], g_bc.sw[0], g_bc.sw[1], g_bc.sr[0], g_bc.sr[1]);

    uint32_t at[VK_NSETS + 1] = {0};   // where each set's dynamic offsets start in dall
    for (int i = 0; i < nsets; i++) { at[i] = ndofs; for (int st = 0; st < 3; st++)   // the dynamic offsets: by set, then binding
        if (S.sh[st] && !(st == 1 && k.raster_discard) && S.sh[st]->set == i) { memcpy(dall + ndofs, dofs[i], sizeof(uint32_t) * (size_t)S.sh[st]->ndyn); ndofs += (uint32_t)S.sh[st]->ndyn; } }
    at[nsets] = ndofs;
    for (int i = 1; i < nsets; i++) if (!sets[i]) sets[i] = vk_alloc_set(dsl[i]);   // an absent stage's set: from the empty layout vk_pipeline_layout filled in (set 0, the table, is bound apart below, only when a stage reads one)
    // DM_VK_SETSPLIT=1 (live): under the same layout, only the run of sets whose handle or dynamic offsets changed is bound again. Adreno's vkCmdBindDescriptorSets
    // took ~22% of the replay thread on Unicorn Overlord's battle map (one load in it), and a draw that moves only its vertex stage's offsets sent the fragment set too
    if (!(dbg_draw() & 4) && g_setsplit && !bc_fresh() && g_bc.lay == layout && g_bc.nsets == (uint32_t)nsets && g_bc.ndofs == ndofs) {
        int lo = -1, hi = -1;
        for (int i = 1; i < nsets; i++) if (g_bc.sets[i] != sets[i] || memcmp(g_bc.dofs + at[i], dall + at[i], sizeof *dall * (at[i + 1] - at[i]))) { if (lo < 0) lo = i; hi = i; }
        if (lo >= 0) { vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, (uint32_t)lo, (uint32_t)(hi - lo + 1), sets + lo, at[hi + 1] - at[lo], dall + at[lo]);
            memcpy(g_bc.sets + lo, sets + lo, sizeof *sets * (size_t)(hi - lo + 1)); memcpy(g_bc.dofs + at[lo], dall + at[lo], sizeof *dall * (at[hi + 1] - at[lo])); } }
    else if (!(dbg_draw() & 4)) { int fresh = bc_fresh();
        if (fresh || g_bc.lay != layout || g_bc.nsets != (uint32_t)nsets || g_bc.ndofs != ndofs || memcmp(g_bc.sets + 1, sets + 1, sizeof *sets * (size_t)(nsets - 1)) || memcmp(g_bc.dofs, dall, sizeof *dall * ndofs)) {
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 1, (uint32_t)(nsets - 1), sets + 1, ndofs, dall);
            g_bc.lay = layout; g_bc.nsets = (uint32_t)nsets; g_bc.ndofs = ndofs; memcpy(g_bc.sets, sets, sizeof *sets * (size_t)nsets); memcpy(g_bc.dofs, dall, sizeof *dall * ndofs); } }
    if (tbl && !(dbg_draw() & 4) && (g_bc.tbl != tbl || g_bc.gen != g_cmd_gen)) { vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &tbl, 0, NULL); g_bc.tbl = tbl; g_tbl_binds++; pool_mark_bound(); }   // the texture table: set 0, kept across pipelines (every graphics layout's set 0 is vk_tbl_dsl)
    xubo_sent_invalidate();
    if (V.tu_x_ubos && !(dbg_draw() & 4)) xubo_send(cb, k.raster_discard);   // after the sets: the driver writes into the bound sets' dynamic descriptors
    if (storage_check) fd_storage_verify(&storage_plan, p, &k, nsets, sets, tbl, ndofs, dall);
    if (g_fd_mode) { uint32_t vk_pool_gen(void);
        if (fd_hit == 1) {   // DM_VK_FAST_DRAW=2: what the fast way would have used against what was derived
            int dp = p != g_fd.p || memcmp(&k, &g_fd.k, sizeof k), dd = ndofs != g_fd.ndofs || memcmp(dall, g_fd.dall, sizeof *dall * ndofs),
                dsd = nsets != g_fd.nsets || tbl != g_fd.tbl || memcmp(sets + 1, g_fd.sets + 1, sizeof *sets * (size_t)(nsets - 1));
            g_fd_n[9] += (uint64_t)dp; g_fd_n[10] += (uint64_t)dd; g_fd_n[11] += (uint64_t)dsd;
            if (dp || dd) { static int n; if (n++ < 16) { size_t at_ = 0; for (; at_ < sizeof k && ((const uint8_t *)&k)[at_] == ((const uint8_t *)&g_fd.k)[at_]; at_++);
                VKLOG("[RED] fast draw check: draw %d (pass %d) would have been drawn wrong: pipeline %s (key differs at byte %zu of %zu), dynamic offsets %s; vertex %016llx fragment %016llx", g_draw_i, g_sub_pass - 1,
                      p != g_fd.p ? "other" : "same", at_, sizeof k, dd ? "other" : "same", (unsigned long long)k.key[0], (unsigned long long)k.key[1]); } }
        }
        g_fd.ok = !var && !g_tracing && !g_mrt_active && !capture_buffers && !k.raster_discard && (!S.sh[2] || V.tu_gs_once) && !dbg_draw() && S.pass_open == 1 && g_bis_trace < 0 && !g_tf_on && !pass_dump_draw_ready() &&
                  nsets <= VK_NSETS && ndofs <= 3 * 96 && fd_shader(S.sh[0]) && fd_shader(S.sh[1]) && fd_shader(S.sh[2]);   // (a geometry stage only where the driver runs its memory writes once: no primitive claims to prepare)
        if (g_fd.ok) { g_fd.prim = prim; g_fd.indexed = indexed; g_fd.sub_pass = g_sub_pass; g_fd.nsets = nsets; g_fd.binst = g_draw_binst; g_fd.pool = vk_pool_gen(); g_fd.ndofs = ndofs; g_fd.gen = g_cmd_gen; g_fd.epoch = g_set_epoch;
            g_fd.p = p; g_fd.prog = (const void *)S.prog; memcpy(g_fd.sh, S.sh, sizeof S.sh); g_fd.prog_ok = S.prog_ok; g_fd.ssbo_gen = g_ssbo_gen[0] + g_ssbo_gen[1] + g_ssbo_gen[2]; memcpy(g_fd.ssbo, S.ssbo, sizeof g_fd.ssbo); memcpy(g_fd.stage_gen, g_ssbo_gen, sizeof g_fd.stage_gen); g_fd.reads_ssbo = fd_reads_ssbo(S.sh[0]) || fd_reads_ssbo(S.sh[1]) || fd_reads_ssbo(S.sh[2]); g_fd.push_gen = g_memo_push; memcpy(g_fd.bind_sig, S.bind_sig, sizeof S.bind_sig);
            memcpy(g_fd.a, &S.blend, sizeof g_fd.a); memcpy(g_fd.b, &S.vp, sizeof g_fd.b);
            g_fd_static_clean = 1;
            memcpy(g_fd.sets, sets, sizeof g_fd.sets); g_fd.tbl = tbl; memcpy(g_fd.dall, dall, sizeof *dall * ndofs); g_fd.k = k; memcpy(g_fd.at, at, sizeof g_fd.at); g_fd.tex = g_tex_gen; g_fd.samp = __atomic_load_n(&g_samp_gen, __ATOMIC_ACQUIRE);
            g_fd.poolmask = poolmask; g_fd.handle_table = ts != NULL; g_fd.table_frame = g_tex_frame; g_fd.ubd = g_ubd_gen; }
    }
fd_vb: ;
    uint64_t vbsig = 0; VkBuffer vb0 = VK_NULL_HANDLE; VkDeviceSize vo0 = 0;   // (the draw's vertex buffers, for the run statistics below; vb0, vo0: its first binding's)
    // A draw observes only the final vertex-buffer state. Turnip builds a full
    // VFD substream per changed bind call, so combine adjacent changed slots.
    // Keep diagnostics and the no-bind-cache path in their original call order.
    VkBuffer changed_vb[17]; VkDeviceSize changed_vo[17]; uint32_t changed_vb_mask = 0;
    int batch_vb = g_vb_batch && !g_x_nobc;
    // vertex buffers
    for (uint32_t i = 0; i < k.nbind; i++) {
        uint32_t b = k.bind[i].binding; VkBuffer buf; VkDeviceSize off;
        // a binding's buffer as last found, while its address, its size and the pools are the same: two pool look-ups a binding a draw otherwise (Donkey Kong Bananza: ~7,500 draws a frame)
        static struct { uint64_t a, n; uint32_t g, ok; VkBuffer buf; VkDeviceSize off; } vc[17]; uint32_t vg = vk_pool_gen() + 1;
        if (b < 16 && vc[b].ok && vc[b].g == vg && vc[b].a == S.vbuf[b].address && vc[b].n == (uint64_t)S.vbuf[b].size && g_var_now != 5) { buf = vc[b].buf; off = vc[b].off; }
        else if (b == 16) { buf = vk_zero_buffer(); off = 0; }
        else { vk_pool_tag = "vertex"; vkpool_t *vp = vk_pool_of(S.vbuf[b].address, 1);
            if (!vp) { buf = vk_zero_buffer(); off = 0; VKRED_ONCE(51, "vertex buffer outside the memory pools"); }
            else { buf = vp->buf; off = S.vbuf[b].address - vp->lo + vp->boff;
                // The backed lookup also supplies the chunk bounds; replay holds the pool lifetime lock.
                if (S.vbuf[b].size && S.vbuf[b].address + S.vbuf[b].size > vp->hi && vp->hi < vp->end) vk_cross(2, S.vbuf[b].address, S.vbuf[b].size, vp); } }
        if (g_var_now == 5) { buf = vk_zero_buffer(); off = 0; }
        else if (b < 16 && buf != vk_zero_buffer()) { vc[b].a = S.vbuf[b].address; vc[b].n = (uint64_t)S.vbuf[b].size; vc[b].g = vk_pool_gen() + 1; vc[b].buf = buf; vc[b].off = off; vc[b].ok = 1; }
        vbsig = (vbsig ^ (uint64_t)(uintptr_t)buf ^ (uint64_t)off * 31 ^ b) * 0x100000001b3ull; if (!i) { vb0 = buf; vo0 = off; }
        if (!(dbg_draw() & 2) && b < 17) { int fresh = bc_fresh(); if (fresh || g_bc.vb[b] != buf || g_bc.vo[b] != off) {
            g_vb_bind_n[g_vb_batch][0]++;
            if (batch_vb) { changed_vb[b] = buf; changed_vo[b] = off; changed_vb_mask |= 1u << b; }
            else { vkCmdBindVertexBuffers(cb, b, 1, &buf, &off); g_vb_bind_n[g_vb_batch][1]++; }
            g_bc.vb[b] = buf; g_bc.vo[b] = off;
        } }
    }
    if (changed_vb_mask) g_vb_bind_n[g_vb_batch][1] += vb_bind_runs(cb, changed_vb_mask, changed_vb, changed_vo);
    if (S.sh[1] && S.ncol && P_att[0].im)
        pass_dump_arm_for_draw(S.sh[1]->key, S.pass_w, S.pass_h, S.cfmt[0], P_att[0].im->layers, k.raster_discard);
    if (S.sh[1] && !k.raster_discard) light_diag_note_draw(S.sh[1]->key, g_draw_i);
    // Runs a hardware multi-draw could take (DM_VK_RUN_STATS=1, start-up): a draw joins the draw before it when the pass, the pipeline, the stages' sets, the table set,
    // the dynamic offsets that are not uniform buffers' (those go by address: xubo_send) and the vertex buffers are the same; what is left to differ is the index range,
    // the base vertex and the uniform buffers. One line every 2^19 draws: how many join, and for the others the first thing that differed
    { static int on = -1; if (on < 0) { const char *e = getenv("DM_VK_RUN_STATS"); on = e && atoi(e); }
      if (on && !fd_fast) { static struct { VkPipeline p; VkDescriptorSet sets[VK_NSETS], tbl; uint64_t vb, dh; int nsets; } pr; static uint64_t n, why[7], sg, nsg, nsgj, nbv, n1; static VkBuffer pb0; static VkDeviceSize po0; static uint32_t pst, pnb; if (g_state_gen == sg) nsg++;
          uint64_t dh = 0; for (uint32_t i = 0; i < ndofs; i++) dh = (dh ^ dall[i]) * 0x100000001b3ull;
          { static uint64_t ng, nd, nrd; static struct { uint64_t key, n; } gk[8]; nd++; if (k.raster_discard) nrd++;
            if (S.sh[2]) { ng++; int j = 0; for (; j < 8 && gk[j].key && gk[j].key != S.sh[2]->key; j++); if (j < 8) { gk[j].key = S.sh[2]->key; gk[j].n++; } }
            if (!(nd & 0x7ffff)) { char t[400]; int o = 0; for (int j = 0; j < 8 && gk[j].key; j++) o += snprintf(t + o, sizeof t - (size_t)o, " %016llx x %llu", (unsigned long long)gk[j].key, (unsigned long long)gk[j].n);
                VKLOG("draw stages (cumulative, %llu draws): %llu with a geometry stage, %llu with rasterizer discard; geometry shaders:%s", (unsigned long long)nd, (unsigned long long)ng, (unsigned long long)nrd, t); } }
          int w = g_pass_draws == 1 ? 0 : p != pr.p ? 1 : (nsets != pr.nsets || memcmp(sets + 1, pr.sets + 1, sizeof *sets * (size_t)(nsets - 1))) ? 2 : tbl != pr.tbl ? 3 : dh != pr.dh ? 4 : vbsig != pr.vb ? 5 : 6;
          if (g_state_gen == sg && w == 6) nsgj++; sg = g_state_gen; why[w]++;
          // a vertex-buffer break a base vertex could express: one binding, in the same buffer as the draw before, a whole number of vertices away
          if (w == 5) { uint32_t st = k.nbind ? k.bind[0].stride : 0; if (k.nbind == 1) n1++; if (k.nbind == 1 && pnb == 1 && vb0 == pb0 && st && st == pst && !((vo0 > po0 ? vo0 - po0 : po0 - vo0) % st)) nbv++; }
          pb0 = vb0; po0 = vo0; pst = k.nbind ? k.bind[0].stride : 0; pnb = k.nbind;
          pr.p = p; memcpy(pr.sets, sets, sizeof pr.sets); pr.tbl = tbl; pr.vb = vbsig; pr.dh = dh; pr.nsets = nsets;
          if (!(++n & 0x7ffff)) VKLOG("draw runs (cumulative, %llu draws): %llu join the draw before them; the others start a run: first of a pass %llu, other pipeline %llu, other sets %llu, other table set %llu, other storage / driver offsets %llu, other vertex buffers %llu; %llu draws had only uniform buffer binds and updates since the draw before (%llu of them join); of the vertex buffer breaks %llu have one binding and %llu of those are a whole number of vertices from the draw before in the same buffer",
              (unsigned long long)n, (unsigned long long)why[6], (unsigned long long)why[0], (unsigned long long)why[1], (unsigned long long)why[2], (unsigned long long)why[3], (unsigned long long)why[4], (unsigned long long)why[5], (unsigned long long)nsg, (unsigned long long)nsgj, (unsigned long long)n1, (unsigned long long)nbv); } }
    (void)indexed;
    return 1;
}
// quads without an index buffer: one buffer of 0 1 2 0 2 3, 4 5 6 4 6 7, ... for up to QUAD_MAX quads (more are drawn as the first QUAD_MAX)
#define QUAD_MAX 65536u
static VkBuffer quad_index_buffer(uint32_t *nq) {
    static VkBuffer b; static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    if (*nq > QUAD_MAX) { VKRED_ONCE(58, "quad draw of %u quads: the first %u drawn", *nq, QUAD_MAX); *nq = QUAD_MAX; }
    pthread_mutex_lock(&mu);
    if (!b) {
        VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, QUAD_MAX * 6 * 4, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE};
        VKCHK(vkCreateBuffer(V.dev, &bi, NULL, &b)); VkMemoryRequirements req; vkGetBufferMemoryRequirements(V.dev, b, &req);
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, req.size, vk_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0)};
        VkDeviceMemory m; VKCHK(vkAllocateMemory(V.dev, &ai, NULL, &m)); VKCHK(vkBindBufferMemory(V.dev, b, m, 0));
        uint32_t *p; VKCHK(vkMapMemory(V.dev, m, 0, VK_WHOLE_SIZE, 0, (void **)&p));
        static const uint32_t pat[6] = {0, 1, 2, 0, 2, 3};
        for (uint32_t q = 0; q < QUAD_MAX; q++) for (int k = 0; k < 6; k++) p[q * 6 + k] = q * 4 + pat[k];
    }
    pthread_mutex_unlock(&mu);
    return b;
}
// quads: a triangle list of indices made on the CPU (from the game's index buffer for indexed draws)
static int quad_indices(uint32_t count, const uint8_t *src, int itype, int32_t first, VkBuffer *buf, VkDeviceSize *off) {
    uint32_t nq = count / 4; if (!nq) return 0;
    uint32_t *d = vk_scratch((VkDeviceSize)nq * 6 * 4, 4, buf, off);
    for (uint32_t q = 0; q < nq; q++) for (int k = 0; k < 6; k++) {
        static const int pat[6] = {0, 1, 2, 0, 2, 3}; uint32_t i = q * 4 + (uint32_t)pat[k];
        d[q * 6 + k] = !src ? (uint32_t)first + i : itype == 0 ? src[i] : itype == 1 ? ((const uint16_t *)src)[i] : ((const uint32_t *)src)[i];
    }
    return (int)(nq * 6);
}
// ---------------- transform feedback ----------------
// NVN's capture state (OP_TF_BIND / OP_TF_STATE). Each capturing draw (feedback on, a vertex shader translated with Xfb: shader_vk.py xfb_layout) is a Vulkan capture of its own:
// the buffers bound at the bytes written so far, Begin, the draw, End. So no pipeline is bound and no pass ends while a capture is active, and no counter buffer is read back:
// the host counts the bytes, as nvn_mtl.m tf_draw does (vertices the primitives emit × the buffer's stride). Xenoblade Chronicles 3 steps its GPU particles this way (8 shaders,
// up to 9 outputs interleaved in one buffer); before, those draws wrote nothing and the particles kept stale or zero state
static uint32_t xfb_verts(int prim, uint32_t n) {   // vertices a capture writes for n vertices of this primitive (strips and fans are written as lists)
    switch (topo(prim)) {
    case VK_PRIMITIVE_TOPOLOGY_LINE_LIST: return n & ~1u;
    case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP: return n >= 2 ? (n - 1) * 2 : 0;
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST: return n / 3 * 3;
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP: case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN: return n >= 3 ? (n - 2) * 3 : 0;
    default: return n;
    }
}
// A geometry shader's capture (Xenoblade Chronicles 3's particle update, 293ecebc0136519b: what it emits, 172 bytes a particle) writes a count no host can know: the bytes go to a
// counter buffer, 16 bytes for each control buffer's slot (one u32 a feedback buffer), which the next capture of the sequence starts from and DrawTransformFeedback draws by
// (vkCmdDrawIndirectByteCountEXT). Without it the particle update wrote nothing: no red particles at husks, none rising at a send-off, no glow on far items
enum { TFC = 4096 }; static struct { uint64_t ctl; uint32_t verts; uint8_t gs, ctr_ok, dirty; } g_tf_ctl[TFC];
static VkBuffer g_tfc_buf; static int g_tfc_cur = -1, g_bc_slot = -1;   // the counter buffer; the slot of the open sequence; a DrawTransformFeedback drawn by its counter
// Logical queues can park between any two command records. Persistent guest state
// belongs to the queue; native encoders and descriptor caches belong to a submission.
typedef struct vk_queue_state {
    struct vk_queue_state *next;
    uint64_t serial;
    typeof(S) state;
    p_tf_bind tf[4]; uint64_t tf_off[4];
    int tf_on, tf_cur, rc_skip, tex_base, samp_base;
    uint32_t tf_verts;
    uint64_t rt_pins[9];
} vk_queue_state;
static vk_queue_state *g_vk_queues, *g_vk_active;
static void queue_targets_pin(vk_queue_state *q) {
    for (int i = 0; i < 9; i++) {
        uint64_t serial = i == 8 ? (S.rt_has_dep ? S.rt_dep.serial : 0) :
            (i < S.rt_n && S.rt_has_col[i] ? S.rt_col[i].serial : 0);
        if (serial != q->rt_pins[i]) {
            if (serial) {
                tex_t *dst = i == 8 ? &q->state.rt_dep : &q->state.rt_col[i];
                const tex_t *src = i == 8 ? &S.rt_dep : &S.rt_col[i];
                mtl_tex_snapshot(dst, src);
            }
            mtl_tex_unpin(q->rt_pins[i]); q->rt_pins[i] = serial;
        }
    }
}
void vk_queue_preserve(void) {
    if (!nvn_logical_queues_on() || !g_vk_active) return;
    vk_queue_state *q = g_vk_active;
    queue_targets_pin(q);
    q->state = S;
    // bind_program already resolved all stages into process-lifetime vkshader_t
    // cache entries. Never retain the job-owned program descriptor after that bind.
    q->state.prog = NULL;
    memcpy(q->tf, g_tf, sizeof g_tf); memcpy(q->tf_off, g_tf_off, sizeof g_tf_off);
    q->tf_on = g_tf_on; q->tf_verts = g_tf_verts; q->tf_cur = g_tfc_cur;
    q->rc_skip = g_rc_skip; q->tex_base = g_pool_tex_base; q->samp_base = g_pool_samp_base;
}
void mtl_queue_activate(uint64_t serial) {
    extern uint64_t g_nvn_active_queue;
    g_nvn_active_queue = serial;
    if (!nvn_logical_queues_on() || (g_vk_active && g_vk_active->serial == serial)) return;
    vk_queue_preserve();
    vk_queue_state *q = g_vk_queues;
    while (q && q->serial != serial) q = q->next;
    if (!q) {
        q = calloc(1, sizeof *q); if (!q) die("[vk] queue state allocation failed");
        q->serial = serial; q->tf_cur = -1; q->next = g_vk_queues; g_vk_queues = q;
        state_reset(); q->state = S;
    }
    g_vk_active = q; S = q->state;
    S.prog = NULL; S.pass_open = 0; S.bound_pipe = VK_NULL_HANDLE;
    memcpy(g_tf, q->tf, sizeof g_tf); memcpy(g_tf_off, q->tf_off, sizeof g_tf_off);
    g_tf_on = q->tf_on; g_tf_verts = q->tf_verts; g_tfc_cur = q->tf_cur; g_tf_in_pass = 0;
    g_rc_skip = q->rc_skip; g_pool_tex_base = q->tex_base; g_pool_samp_base = q->samp_base;
    // mtl_sub_begin advances g_set_epoch; this also protects callers which activate
    // a queue before a present instead of immediately beginning its next submission.
    g_bc_stale = 1; g_set_epoch++;
}
void mtl_queue_forget(uint64_t serial) {
    vk_queue_state **at = &g_vk_queues;
    while (*at && (*at)->serial != serial) at = &(*at)->next;
    if (!*at) return;
    vk_queue_state *q = *at; *at = q->next;
    if (g_vk_active == q) {
        extern uint64_t g_nvn_active_queue; g_nvn_active_queue = 0;
        g_vk_active = NULL; state_reset(); memset(g_tf, 0, sizeof g_tf); memset(g_tf_off, 0, sizeof g_tf_off);
        g_tf_on = g_tf_in_pass = 0; g_tf_verts = 0; g_tfc_cur = -1; g_rc_skip = 0;
        g_pool_tex_base = g_pool_samp_base = 0; g_bc_stale = 1; g_set_epoch++;
    }
    for (int i = 0; i < 9; i++) mtl_tex_unpin(q->rt_pins[i]);
    free(q);
}
static int tfc_ready(void) {
    static int failed; if (g_tfc_buf || failed) return g_tfc_buf != VK_NULL_HANDLE;
    if (!vkCmdDrawIndirectByteCountEXT) { failed = 1; VKRED_ONCE(91, "transform feedback from a geometry shader: no vkCmdDrawIndirectByteCountEXT, its captures are dropped"); return 0; }
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, (VkDeviceSize)TFC * 16, VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_COUNTER_BUFFER_BIT_EXT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
    VkDeviceMemory m; VKCHK(vkCreateBuffer(V.dev, &bi, NULL, &g_tfc_buf)); VkMemoryRequirements rq; vkGetBufferMemoryRequirements(V.dev, g_tfc_buf, &rq);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, rq.size, vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)};
    VKCHK(vkAllocateMemory(V.dev, &ai, NULL, &m)); VKCHK(vkBindBufferMemory(V.dev, g_tfc_buf, m, 0));
    VKLOG("transform feedback from a geometry shader: counter buffer of %d slots", TFC); return 1;
}
static vkshader_t *xfb_shader(void) { return S.sh[2] && S.sh[2]->xfb ? S.sh[2] : S.sh[0]; }   // the last stage before rasterization captures
static int xfb_begin(VkCommandBuffer cb) {   // inside the pass, after the pipeline is bound; 1 when a capture began, 2 when it counts on the GPU (a geometry shader)
    vkshader_t *vs = xfb_shader();
    if (!g_tf_on || !V.has_xfb || !vs || !vs->xfb || !g_xfb_on) return 0;
    int gs = vs == S.sh[2];
    if (gs && (g_tfc_cur < 0 || !tfc_ready())) return 0;
    vk_readback_unknown();   // capture extents need not match the input vertex count
    VkBuffer b[4]; VkDeviceSize o[4], n[4];
    for (int k = 0; k < 4; k++) {
        uint64_t from = gs ? 0 : g_tf_off[k];   // a counted capture is bound at the buffer's start: the counter says where it goes on
        vkpool_t *p = g_tf[k].addr ? vk_pool_of(g_tf[k].addr + from, 4) : NULL;
        if (vs->xfb_stride[k] && p && from < g_tf[k].size && vk_buf_at(g_tf[k].addr + from, 4, &b[k], &o[k])) {
            n[k] = g_tf[k].size - from; if (o[k] - p->boff + n[k] > p->hi - p->lo) n[k] = p->hi - p->lo - (o[k] - p->boff);   // (o is the buffer's offset: a slab slot's starts at boff)
        } else { vk_scratch(64, 64, &b[k], &o[k]); n[k] = 64; if (vs->xfb_stride[k]) VKRED_ONCE(83, "transform feedback buffer %d unbound, full or outside the memory pools: its capture is dropped", k); }
    }
    vkCmdBindTransformFeedbackBuffersEXT(cb, 0, 4, b, o, n);
    if (gs) { VkBuffer cbs[4] = {g_tfc_buf, g_tfc_buf, g_tfc_buf, g_tfc_buf}; VkDeviceSize co[4]; for (int k = 0; k < 4; k++) co[k] = (VkDeviceSize)g_tfc_cur * 16 + 4 * k;
        int resume = g_tf_ctl[g_tfc_cur].ctr_ok; vkCmdBeginTransformFeedbackEXT(cb, 0, 4, resume ? cbs : NULL, resume ? co : NULL); return 2; }
    vkCmdBeginTransformFeedbackEXT(cb, 0, 0, NULL, NULL);
    return 1;
}
static void xfb_end(VkCommandBuffer cb, int prim, uint32_t count, uint32_t inst, int xf) {   // after the draw: the capture ends and the bytes it wrote are counted
    void vk_gpu_wrote(uint64_t a, uint64_t n);
    if (xf == 2) {
        VkBuffer cbs[4] = {g_tfc_buf, g_tfc_buf, g_tfc_buf, g_tfc_buf}; VkDeviceSize co[4]; for (int k = 0; k < 4; k++) co[k] = (VkDeviceSize)g_tfc_cur * 16 + 4 * k;
        vkCmdEndTransformFeedbackEXT(cb, 0, 4, cbs, co); g_tf_in_pass = 1; g_tf_ctl[g_tfc_cur].dirty = 1;
        g_tf_ctl[g_tfc_cur].ctr_ok = 1; g_tf_ctl[g_tfc_cur].gs = 1;
        for (int k = 0; k < 4; k++) if (S.sh[2]->xfb_stride[k] && g_tf[k].addr) vk_gpu_wrote(g_tf[k].addr, g_tf[k].size);   // how much is only known on the GPU
        { static int n; if (n++ < 4) VKLOG("transform feedback: geometry shader %016llx captured, counted on the GPU (control buffer %#llx)", (unsigned long long)S.sh[2]->key, (unsigned long long)g_tf_ctl[g_tfc_cur].ctl); }
        return;
    }
    vkCmdEndTransformFeedbackEXT(cb, 0, 0, NULL, NULL);
    uint32_t v = xfb_verts(prim, count) * (inst ? inst : 1); g_tf_in_pass = 1; g_tf_verts += v;
    for (int k = 0; k < 4; k++) {
        uint64_t m = (uint64_t)v * S.sh[0]->xfb_stride[k]; if (!m || !g_tf[k].addr) continue;
        if (g_tf_off[k] + m > g_tf[k].size) m = g_tf[k].size > g_tf_off[k] ? g_tf[k].size - g_tf_off[k] : 0;
        if (m) vk_gpu_wrote(g_tf[k].addr + g_tf_off[k], m);
        g_tf_off[k] += m;
    }
}
// DrawTransformFeedback draws the vertices the captures ended into one control buffer wrote: counted since Begin (g_tf_verts) and kept by control buffer address at End / Pause
// (a table by address: Xenoblade Chronicles 3 gives every particle emitter a control buffer of its own, hundreds of them, 32 bytes apart)
static int tf_ctl_slot(uint64_t ctl, int add) {   // the entry of a control buffer; with add, a new one (the oldest in its probe range is replaced when they are all taken)
    unsigned h = (unsigned)((ctl >> 5) * 2654435761u) % TFC;
    for (int k = 0; k < 16; k++) { unsigned i = (h + (unsigned)k) % TFC; if (g_tf_ctl[i].ctl == ctl) return (int)i; if (!g_tf_ctl[i].ctl) return add ? (int)i : -1; }
    return add ? (int)h : -1;
}
static void tf_state(const p_tf_state *t) {
    switch (t->what & 3) {
    case 0: memset(g_tf_off, 0, sizeof g_tf_off); g_tf_verts = 0; g_tf_on = 1;   // Begin: written from the start of each buffer
        g_tfc_cur = tf_ctl_slot(t->ctl, 1); g_tf_ctl[g_tfc_cur].ctl = t->ctl; g_tf_ctl[g_tfc_cur].ctr_ok = 0; g_tf_ctl[g_tfc_cur].gs = 0; break;
    case 3: g_tf_on = 1; g_tfc_cur = tf_ctl_slot(t->ctl, 1); if (g_tf_ctl[g_tfc_cur].ctl != t->ctl) { g_tf_ctl[g_tfc_cur].ctl = t->ctl; g_tf_ctl[g_tfc_cur].ctr_ok = 0; g_tf_ctl[g_tfc_cur].gs = 0; } break;   // Resume: on from the bytes written
    default: g_tf_on = 0;                                                // End / Pause: what was captured is read by later draws (as vertices), after the barrier the next pass begins with
        if (g_tf_in_pass) { vk_end_pass(); g_tf_in_pass = 0; }
        int i = tf_ctl_slot(t->ctl, 1); g_tf_ctl[i].ctl = t->ctl; g_tf_ctl[i].verts = g_tf_verts;
        if (g_tf_ctl[i].gs && g_tf_ctl[i].dirty) {   // a counted capture: its bytes into the game's control buffer too (+0, one u32 a feedback buffer), for anything that reads it there
            VkBuffer b; VkDeviceSize o; g_tf_ctl[i].dirty = 0;
            if (vk_buf_at(t->ctl, 16, &b, &o)) { VkCommandBuffer cb = vk_cmd(); VkBufferCopy c = {(VkDeviceSize)i * 16, o, 16};
                VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
                vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, NULL, 0, NULL); vkCmdCopyBuffer(cb, g_tfc_buf, b, 1, &c);
                void vk_gpu_wrote(uint64_t a, uint64_t n); vk_gpu_wrote(t->ctl, 16); } }
    }
}
static void draw(const p_draw *d);
static void draw_tf(const p_draw_tf *t) {
    int i = tf_ctl_slot(t->ctl, 0);
    if (i < 0) { VKRED_ONCE(86, "DrawTransformFeedback with a control buffer no capture ended into (%#llx): nothing drawn", (unsigned long long)t->ctl); return; }
    if (g_tf_ctl[i].gs) {   // drawn by the counter its geometry shader's captures wrote (see tfc_ready)
        if (!g_tf_ctl[i].ctr_ok) return;
        p_draw d = {t->prim, 0, 1, 1, 0, 0, 0, 0, 0}; g_bc_slot = i; draw(&d); g_bc_slot = -1; return; }
    p_draw d = {t->prim, 0, (int32_t)g_tf_ctl[i].verts, 1, 0, 0, 0, 0, 0};
    if (d.count) draw(&d);
}
static void trace_draw(const char *kind, int prim, uint32_t count, uint32_t inst, int itype) {
    VKLOG("draw: %s prim %d count %u instances %u itype %d; shaders %016llx %016llx %016llx; targets %d (formats %d %d %d %d) depth format %d samples %u, pass %ux%u; viewport %.0f %.0f %.0f %.0f; streams:",
          kind, prim, count, inst, itype, (unsigned long long)(S.sh[0] ? S.sh[0]->key : 0), (unsigned long long)(S.sh[1] ? S.sh[1]->key : 0), (unsigned long long)(S.sh[2] ? S.sh[2]->key : 0),
          S.ncol, S.cfmt[0], S.cfmt[1], S.cfmt[2], S.cfmt[3], S.dfmt, S.samples, S.pass_w, S.pass_h, S.vp[0][0], S.vp[0][1], S.vp[0][2], S.vp[0][3]);
    for (int i = 0; i < S.rt_n; i++) if (S.rt_bad[i]) VKLOG("  colour target %d: not a texture object (first word %#x): left out", i, S.rt_bad[i]);
    for (int i = 0; i < S.rt_n; i++) if (S.rt_has_col[i]) { vkimg_t *im = vk_tex(&S.rt_col[i]); const tex_t *t = &S.rt_col[i];
        VKLOG("  colour target %d: serial %llu → image %p: %ux%ux%u layers %u levels %u samples %u fmt %d vtype %d; nvn target %d format %#x flags %#x stride %u size %llu pool %p+%#llx",
              i, (unsigned long long)t->serial, (void *)im, im ? im->w : 0, im ? im->h : 0, im ? im->d : 0, im ? im->layers : 0, im ? im->levels : 0, im ? im->samples : 0, im ? im->fmt : 0, im ? im->vtype : 0,
              t->d.target, t->d.format, t->d.flags, t->d.stride, (unsigned long long)t->L.size, (const void *)t->pool, (unsigned long long)t->off);
        if (S.rt_has_cview[i]) { const view_t *v = &S.rt_cview[i]; VKLOG("  its view: levels %d (%u+%u) layers %d (%u+%u) target %d (%u) format %d (%#x)",
              v->set_levels, v->base_level, v->nlevels, v->set_layers, v->min_layer, v->nlayers, v->set_target, v->target, v->set_format, v->format); } }
    if (S.rt_has_dep) { vkimg_t *im = vk_tex(&S.rt_dep); const tex_t *t = &S.rt_dep;
        VKLOG("  depth target: serial %llu → image %p: %ux%u fmt %d; nvn format %#x flags %#x size %llu pool %p+%#llx", (unsigned long long)t->serial, (void *)im, im ? im->w : 0, im ? im->h : 0,
              im ? im->fmt : 0, t->d.format, t->d.flags, (unsigned long long)t->L.size, (const void *)t->pool, (unsigned long long)t->off); }
    VKLOG("  scissor set %d: %d %d %d %d; depth range %.3f %.3f; viewport count first %.1f %.1f %.1f %.1f; alpha test %u ref %g", S.sc_set, S.sc.x, S.sc.y, S.sc.w, S.sc.h, S.dnear, S.dfar, S.vp[0][0], S.vp[0][1], S.vp[0][2], S.vp[0][3], S.color.alpha_func, S.alpha_ref);
    vkshader_t *vsh = S.sh[0]; uint32_t in_mask = vsh ? vsh->local[0] : 0;
    for (int l = 0; l < 16; l++) if (in_mask >> l & 1) { uint32_t a = S.vattr[l]; VKLOG("  location %d: attrib state %#x (stream %u) stride %d divisor %d buffer %#llx +%llu", l, a, (a >> 16) & 0x1f,
        S.vstream[(a >> 16) & 0xf].stride, S.vstream[(a >> 16) & 0xf].divisor, (unsigned long long)S.vbuf[(a >> 16) & 0xf].address, (unsigned long long)S.vbuf[(a >> 16) & 0xf].size); }
}
// Vertex fetches past a stream's bound size. NVN binds each stream with a size (BindVertexBuffers), and Maxwell's fetch reads zeros past it; Vulkan's binding carries no
// size here (robustBufferAccess is off), so Adreno read on into whatever followed the stream in the pool. agl draws full-screen passes past their streams: Super Mario
// Odyssey's alNoiseShader 9 vertices from a 36-byte stream (one triangle) and an alProgramShader pass 18 vertices from 72 bytes, every frame in Cap Kingdom; the extra
// vertices made triangles of the pool's next bytes (on Metal the hard-edged mist slabs of the Cascade Kingdom, seedds/nxnative issue #558; issue #42 here, seams on
// volumetrics). For a direct draw, a stream whose last
// element read (the last vertex, the last instance of a per-instance stream, element 0 of a stride-0 stream) reaches past its bound size is bound as a copy of its bound
// bytes followed by zeros. Indexed and indirect draws are not bounded (their last element is not known without reading the indices or the arguments).
// DM_VK_VBOUND=0 (live): bound as before (A/B)
static uint32_t vfmt_bytes(VkFormat f) {   // a vertex attribute's bytes (the formats vertex_format returns)
    if (f >= VK_FORMAT_R8_UNORM && f <= VK_FORMAT_R8_SRGB) return 1;
    if (f >= VK_FORMAT_R8G8_UNORM && f <= VK_FORMAT_R8G8_SRGB) return 2;
    if (f >= VK_FORMAT_R8G8B8_UNORM && f <= VK_FORMAT_B8G8R8_SRGB) return 3;
    if (f >= VK_FORMAT_R8G8B8A8_UNORM && f <= VK_FORMAT_A2B10G10R10_SINT_PACK32) return 4;
    if (f >= VK_FORMAT_R16_UNORM && f <= VK_FORMAT_R16_SFLOAT) return 2;
    if (f >= VK_FORMAT_R16G16_UNORM && f <= VK_FORMAT_R16G16_SFLOAT) return 4;
    if (f >= VK_FORMAT_R16G16B16_UNORM && f <= VK_FORMAT_R16G16B16_SFLOAT) return 6;
    if (f >= VK_FORMAT_R16G16B16A16_UNORM && f <= VK_FORMAT_R16G16B16A16_SFLOAT) return 8;
    if (f >= VK_FORMAT_R32_UINT && f <= VK_FORMAT_R32_SFLOAT) return 4;
    if (f >= VK_FORMAT_R32G32_UINT && f <= VK_FORMAT_R32G32_SFLOAT) return 8;
    if (f >= VK_FORMAT_R32G32B32_UINT && f <= VK_FORMAT_R32G32B32_SFLOAT) return 12;
    if (f == VK_FORMAT_B10G11R11_UFLOAT_PACK32 || f == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32) return 4;
    return 16;
}
static uint64_t g_vbound_n;
static void vbuf_bound(VkCommandBuffer cb, uint32_t first, uint32_t nvert, uint32_t binst, uint32_t inst) {
    vkshader_t *vsh = S.sh[0]; if (!g_vbound || !vsh || !nvert || (dbg_draw() & 2) || g_var_now == 5) return;
    uint32_t in_mask = vsh->local[0], int_mask = vsh->local[1] | vsh->local[2], sint_mask = vsh->local[1]; uint64_t need[16] = {0};
    for (int loc = 0; loc < 16; loc++) {
        if (!(in_mask >> loc & 1)) continue;
        va_st a; memcpy(&a, &S.vattr[loc], 4); if (!a.fmt || !S.vbuf[a.stream].address) continue;
        VkFormat f = vertex_format(a.fmt, int_mask >> loc & 1, sint_mask >> loc & 1); if (f == VK_FORMAT_UNDEFINED) continue;
        uint32_t s = a.stream, st = S.vstream[s].stride, dv = S.vstream[s].divisor;
        uint64_t last = !st ? 0 : dv ? binst + (inst - 1) / dv : (uint64_t)first + nvert - 1, e = last * st + a.offset + vfmt_bytes(f);
        if (e > need[s]) need[s] = e;
    }
    for (uint32_t s = 0; s < 16; s++) {
        uint64_t n = need[s], sz = S.vbuf[s].size; if (n <= sz || !sz) continue;
        if (n > (16u << 20)) { VKRED_ONCE(87, "vertex stream %u: a draw reads %llu bytes of a %llu-byte binding: not bounded", s, (unsigned long long)n, (unsigned long long)sz); continue; }
        VkBuffer b; VkDeviceSize o; uint8_t *p = vk_scratch(n, 16, &b, &o);
        vk_ubd_read(S.vbuf[s].address, sz, p); memset(p + sz, 0, (size_t)(n - sz));
        vkCmdBindVertexBuffers(cb, s, 1, &b, &o); g_bc.vb[s] = b; g_bc.vo[s] = o;
        if (g_vbound_n++ < 8) VKLOG("vertex stream %u: draw of %u vertices from %u (shader %016llx) reads %llu bytes past its bound %llu: bound as a copy padded with zeros",
                                    s, nvert, first, (unsigned long long)vsh->key, (unsigned long long)(n - sz), (unsigned long long)sz);
    }
}
static void mesh_draw(const p_draw *d);   // NVN2 task / mesh draws (below, after dispatch)
// DM_VK_NOATT_LOG (see noatt_on): a draw in a pass with no attachments, with each storage buffer of its vertex shader (address, size, the pool chunk it lies in, a deferred
// update over it, its first 8 words) and words 0x70-0x8f of each constant buffer (c[7] and c[8], the bucket room and counts of be816c4f2431b602 / afe80dc02de844a6), as the
// CPU sees them now: memory the GPU wrote in submissions that completed, with the deferred updates applied. Across frames a counter that only grows is one never reset
static void noatt_log(const char *kind, uint32_t count, uint32_t inst, int64_t first, uint64_t ind) {
    void vk_ubd_read(uint64_t a, uint64_t n, uint8_t *dst); int vk_ubd_overlaps(uint64_t a, uint64_t n);
    if (g_noatt_logged >= noatt_log_n()) return;
    g_noatt_logged++; g_noatt_ind_logged = 0;
    const vkshader_t *s = S.sh[0];
    VKLOG("noatt %d: %s present %llu vertex %016llx count %u instances %u first %lld indirect %#llx", g_noatt_logged, kind, (unsigned long long)g_tex_frame, s ? (unsigned long long)s->key : 0ull,
          count, inst, (long long)first, (unsigned long long)ind);
    for (int i = 0; s && i < s->nbind; i++) {
        const dmsv_bind *b = &s->b[i]; uint32_t w[8] = {0}; char t[160]; int k = 0;
        if (b->kind == RK_SBUF && b->reg >= 0 && b->reg < 16) {
            const p_bind_buf *u = &S.ssbo[0][b->reg]; vkpool_t *p = u->addr ? vk_pool_peek(u->addr, 1) : NULL;
            uint64_t n = u->size && u->size < 32 ? u->size : 32; if (p && u->addr + n > p->hi) n = p->hi - u->addr;
            if (p) vk_ubd_read(u->addr, n & ~3ull, (uint8_t *)w);
            for (uint64_t j = 0; j < n / 4; j++) k += snprintf(t + k, sizeof t - k, " %#x", w[j]);
            if (p) VKLOG("  storage %d (binding %u): %#llx +%#llx, pool chunk %#llx..%#llx (%s, %s), %s; words%s", b->reg, b->binding, (unsigned long long)u->addr, (unsigned long long)u->size,
                         (unsigned long long)p->lo, (unsigned long long)p->hi, p->backed ? "backed" : "not backed yet", p->zero_copy ? "zero-copy" : "copied",
                         vk_ubd_overlaps(u->addr, u->size ? u->size : 4) ? "a deferred update over it" : "no deferred update over it", t);
            else VKLOG("  [RED] storage %d (binding %u): %#llx +%#llx in no memory pool: bound to the 64 KB zero buffer, which the shader then writes", b->reg, b->binding, (unsigned long long)u->addr, (unsigned long long)u->size);
        } else if (b->kind == RK_CBUF && b->reg >= 0 && b->reg < 16) {
            const p_bind_buf *u = &S.ubo[0][b->reg];
            if (u->addr && u->size >= 0x90 && vk_pool_peek(u->addr, 0x90)) { vk_ubd_read(u->addr + 0x70, 32, (uint8_t *)w); for (int j = 0; j < 8; j++) k += snprintf(t + k, sizeof t - k, " %#x", w[j]); }
            VKLOG("  uniform %d (binding %u): %#llx +%#llx; words at 0x70%s", b->reg, b->binding, (unsigned long long)u->addr, (unsigned long long)u->size, k ? t : ": (none)");
        }
    }
}
// and an indirect draw after one, with its arguments as the CPU sees them (instance counts there are those afe80dc02de844a6 wrote in completed submissions)
static void noatt_log_ind(const char *kind, uint64_t ind, int words) {
    void vk_ubd_read(uint64_t a, uint64_t n, uint8_t *dst);
    if (!ind || !g_noatt_logged || g_noatt_ind_logged >= noatt_log_n() || !vk_pool_peek(ind, (uint64_t)words * 4)) return;
    g_noatt_ind_logged++; uint32_t w[5] = {0}; vk_ubd_read(ind, (uint64_t)words * 4, (uint8_t *)w);
    VKLOG("  after noatt %d: %s, vertex %016llx, arguments at %#llx: %u %u %u %d %u", g_noatt_logged, kind, S.sh[0] ? (unsigned long long)S.sh[0]->key : 0ull, (unsigned long long)ind, w[0], w[1], w[2], (int)w[3], words > 4 ? w[4] : 0);
}
// An indirect-count multi-draw (hle_nvn.c nvnCommandBufferMultiDrawElementsIndirectCount) arrives as one draw per record: only those below the u32 count the game's GPU culling wrote may be
// made. Drawn regardless, the records past it (stale, written for other meshes) put wrong geometry on the screen, at the camera angles where the count was low (MH Rise, big flat polygons and
// streaks). The whole group is one draw with a count at its first record, the rest are skipped: 1 skip this record, 0 draw it as the group (*cb, *co: the count) or, without the feature, alone
static int mdi_log_now(void) { static int64_t f = -2; if (f == -2) { const char *e = getenv("DM_VK_MDI_LOG"); f = e ? atoll(e) : -1; } return f >= 0 && (int64_t)g_tex_frame >= f && (int64_t)g_tex_frame < f + 2; }
static int mdi_group(uint64_t cnt, uint64_t ind, int i, int max, int stride, int rec, VkBuffer *cb, VkDeviceSize *co) {
    if (!cnt) return 0;
    static int on = -1; if (on < 0) { const char *e = getenv("DM_VK_MDI"); on = e ? atoi(e) : 1; }   // 0: every record drawn, whatever the count
    static int64_t logf = -2; if (logf == -2) { const char *e = getenv("DM_VK_MDI_LOG"); logf = e ? atoll(e) : -1; }
    if (logf >= 0 && (int64_t)g_tex_frame >= logf && (int64_t)g_tex_frame < logf + 2 && !i && ind) {   // the count as the GPU copy holds it now (written by the GPU earlier) and as the CPU's memory has it; records with instances below and past it
        vkpool_t *cp = vk_pool_of(cnt, 4), *rp = vk_pool_of(ind, (uint64_t)stride * (uint64_t)max); uint32_t gc = ~0u, cc = 0; vk_ubd_read(cnt, 4, (uint8_t *)&cc);
        if (cp && cp->shadow) memcpy(&gc, cp->shadow + (cnt - cp->lo), 4);
        int below = 0, past = 0, zero = 0; if (rp && rp->shadow) for (int k = 0; k < max; k++) { uint32_t w[2]; memcpy(w, rp->shadow + (ind - rp->lo) + (uint64_t)k * (uint64_t)stride, 8); if (!w[0] || !w[1]) zero++; else if ((uint32_t)k < gc) below++; else past++; }
        VKLOG("[mdi] frame %llu count at %#llx (pool %#llx): GPU copy %u, CPU %u; max %d; records at %#llx (pool %#llx): %d live below the count, %d live past it, %d empty", (unsigned long long)g_tex_frame, (unsigned long long)cnt, (unsigned long long)(cp ? cp->lo : 0), gc, cc, max, (unsigned long long)ind, (unsigned long long)(rp ? rp->lo : 0), below, past, zero);
        static int nrec; if (max > 1 && rp && rp->shadow && nrec < 40) { nrec++; for (int k = 0; k < max && k < 8; k++) { uint32_t w[5]; memcpy(w, rp->shadow + (ind - rp->lo) + (uint64_t)k * (uint64_t)stride, sizeof w); VKLOG("[mdir] %#llx #%d: %u %u %u %d %u", (unsigned long long)ind, k, w[0], w[1], w[2], (int)w[3], w[4]); } } }
    if (!on) return 0;
    if (on == 2 || on == 3) { vkpool_t *cp = vk_pool_of(cnt, 4); int copied = cp && cp->shadow; if (copied != (on == 2)) return 0; }   // A/B: the count honoured only in copied pools (2) or only outside them (3)
    if (!V.has_draw_count || stride < rec || stride & 3 || (uint32_t)max > V.props.limits.maxDrawIndirectCount) { VKRED_ONCE(52, "multi-draw indirect with a count, not usable here (max %d, stride %d): every record drawn", max, stride); return 0; }
    if (i) return 1;
    if (!vk_buf_at(cnt, 4, cb, co)) { VKRED_ONCE(55, "multi-draw indirect: count outside the memory pools, nothing drawn"); return 1; }
    { static int n; if (!n++) VKLOG("multi-draw indirect with a count: drawn by the GPU's count (first: max %d, stride %d)", max, stride); }
    return 0;
}
// More instances than any Switch game draws (2^24) in a direct draw: the GPU would work through them until the driver's hang recovery cut the submission short, and the
// game drew no frame after (droidplay-core 6b532db44: Final Fantasy Resonance's first field asked 1 to 3.8 billion of one quad every frame on an Adreno 730, its own count,
// cause not found). A mitigation: such a draw is skipped, with one red line. An indirect draw's count is in GPU memory and is not checked
static int huge_instances(const char *kind, uint32_t count, uint64_t instances) {
    if (instances <= (1u << 24)) return 0;
    VKRED_ONCE(177, "a %s draw of %llu instances (%#llx) skipped, shaders %016llx %016llx, count %u: more than any Switch game draws; the GPU would run it until its hang recovery (said once; every such draw is skipped)",
               kind, (unsigned long long)instances, (unsigned long long)instances, S.sh[0] ? (unsigned long long)S.sh[0]->key : 0ull, S.sh[1] ? (unsigned long long)S.sh[1]->key : 0ull, count);
    return 1;
}
static void draw(const p_draw *d) {
    if (d->prim == DM_PRIM_MESH_TASKS) { mesh_draw(d); return; }
    if (g_mb_n) mesh_batch_flush(70);
    VkBuffer mcb = VK_NULL_HANDLE; VkDeviceSize mco = 0; if (mdi_group(d->mdi_cnt, d->ind, d->mdi_i, d->mdi_max, d->mdi_stride, 16, &mcb, &mco)) return;
    if (!d->ind && !d->mdi_cnt && huge_instances("non-indexed", (uint32_t)d->count, (uint64_t)(uint32_t)d->instances)) return;
    int prim = d->prim;
    // before prepare_draw, whose driver segment carries it (c0 + 0x644): set after it, each draw's segment had the draw before's. An indirect draw's is in GPU memory: 0
    g_draw_binst = d->ind ? 0 : (uint32_t)d->base_instance;
    g_claim_draw = (typeof(g_claim_draw)){(uint32_t)d->count, (uint32_t)d->instances, d->prim, d->ind || d->mdi_cnt || g_bc_slot >= 0};
    // Read only a word from the arguments into scratch, outside the pass. This diagnoses stale GPU buffer visibility without modifying guest bytes.
    if (g_indirect_touch && d->ind) { uint64_t a = d->ind & ~3ull; vk_end_pass(); if (g_indirect_touch == 1) rd_read(&a, 1); }
    if (!prepare_draw(prim == 7 ? 4 : prim, prim == 7)) return;
    if (g_pd_draw_mode) pass_dump_draw_geometry("vertices", d->prim, d->first, 0, (uint32_t)d->base_instance, 0, -1);
    pass_journal_draw("vertices", (uint32_t)d->count, (uint32_t)d->instances, d->ind, S.sh[0] ? S.sh[0]->key : 0, 0, 0);
    if (g_noatt_open) noatt_log("draw", (uint32_t)d->count, (uint32_t)d->instances, d->first, d->ind); else if (d->ind) noatt_log_ind("draw", d->ind, 4);
    VkCommandBuffer cb = vk_cmd();
    int g_ok = draw_allowed(); if (g_ok == 2 || (g_tracing && g_x_tracepass >= 0)) trace_draw("draw", d->prim, (uint32_t)d->count, (uint32_t)d->instances, -1);
    if (g_tracing && g_x_tracepass >= 0 && !d->ind && S.vbuf[0].address) {   // the first vertices stream 0 gives the draw (with the deferred updates), every word as a float
        uint32_t st = S.vstream[0].stride ? S.vstream[0].stride : 16, nw = st / 4 < 16 ? st / 4 : 16;
        for (uint32_t v = 0; v < (uint32_t)d->count && v < 4; v++) { uint64_t o = (uint64_t)((uint32_t)d->first + v) * st; if (o + nw * 4 > S.vbuf[0].size) break;
            float w[16]; vk_ubd_read(S.vbuf[0].address + o, nw * 4, (uint8_t *)w); char t[400]; int k = 0; for (uint32_t i = 0; i < nw; i++) k += snprintf(t + k, sizeof t - k, " %g", w[i]);
            VKLOG("  vertex %u of stream 0 (+%llu):%s", (uint32_t)d->first + v, (unsigned long long)o, t); } }
    if (g_var_now == 10 && prim == 7) g_ok = 0; if (g_var_now == 11 && prim != 7) g_ok = 0;   // bisection: quads from the found draw on, or the rest
    { static int nq, nn; if (g_var_now) { if (prim == 7) nq++; else nn++; if ((nq + nn) % 50 == 1) VKLOG("draws from the found one on: %d quads, %d others", nq, nn); } }
    uint32_t inst = d->instances ? (uint32_t)d->instances : 1;
    { static int n; if (n < 12 && (d->ind || (uint32_t)d->count > (1u << 20) || inst > (1u << 16))) { n++;
        VKLOG("unusual draw: count %u instances %u indirect %#llx prim %d first %d", (unsigned)d->count, inst, (unsigned long long)d->ind, d->prim, d->first); } }
    if (d->ind) {
        VkBuffer b; VkDeviceSize o;
        if (g_tf_on && S.sh[0] && S.sh[0]->xfb) VKRED_ONCE(84, "indirect draw under transform feedback: not captured");
        if (!vk_buf_at(d->ind, mcb ? (uint64_t)d->mdi_stride * (uint64_t)d->mdi_max : 16, &b, &o)) VKRED_ONCE(53, "indirect draw arguments outside the memory pools");   // (an else after the nested if once went to the inner one)
        else if (!(dbg_draw() & 1) && g_ok) { vk_occ_draw(); if (mcb) vkCmdDrawIndirectCount(cb, b, o, mcb, mco, (uint32_t)d->mdi_max, (uint32_t)d->mdi_stride); else vkCmdDrawIndirect(cb, b, o, 1, 16); pass_dump_draw_checkpoint("vertices-indirect", 0, 0, d->ind, 0, 0, 0); }
        return;
    }
    if (prim == 7) {   // quads: the triangle list indices of one static buffer (built once), the first vertex as the vertex offset
        uint32_t nq = (uint32_t)d->count / 4; if (!nq) return;
        vbuf_bound(cb, (uint32_t)d->first, nq * 4, (uint32_t)d->base_instance, inst);
        if (g_tf_on && S.sh[0] && S.sh[0]->xfb) VKRED_ONCE(85, "quads under transform feedback: not captured");
        VkBuffer qb = quad_index_buffer(&nq);
        bc_index(cb, qb, 0, VK_INDEX_TYPE_UINT32); if (!(dbg_draw() & 1) && g_ok) { vk_occ_draw(); vkCmdDrawIndexed(cb, nq * 6, inst, 0, g_var_now == 4 ? 0 : d->first, (uint32_t)d->base_instance); pass_dump_draw_checkpoint("quads", nq * 6, inst, 0, 0, 0, 0); } return; }
    if (prim == 2) VKRED_ONCE(54, "line loops drawn as line strips");
    vbuf_bound(cb, (uint32_t)d->first, (uint32_t)d->count, (uint32_t)d->base_instance, inst);
    if (g_bc_slot >= 0) {   // DrawTransformFeedback of a geometry shader's capture: its vertex count is the counter's bytes over the stream's stride
        vkshader_t *vsh = S.sh[0]; uint32_t st = 0;
        for (int loc = 0; vsh && loc < 16 && !st; loc++) if (vsh->local[0] >> loc & 1) { va_st a; memcpy(&a, &S.vattr[loc], 4); if (a.fmt) st = S.vstream[a.stream].stride; }
        if (!st) { VKRED_ONCE(92, "DrawTransformFeedback of a geometry shader's capture with no vertex stride: nothing drawn"); return; }
        // The particles' update draws last frame's capture this way while capturing this frame's (a sequence of its own): the capture goes around the draw as at any other
        if (!(dbg_draw() & 1) && g_ok) { int xf = xfb_begin(cb); { vk_occ_draw(); vkCmdDrawIndirectByteCountEXT(cb, inst, (uint32_t)d->base_instance, g_tfc_buf, (VkDeviceSize)g_bc_slot * 16, 0, st); }
            if (xf == 2) xfb_end(cb, prim, 0, inst, xf); else if (xf) { vkCmdEndTransformFeedbackEXT(cb, 0, 0, NULL, NULL); VKRED_ONCE(93, "a vertex shader's capture around a DrawTransformFeedback of a counted capture: its bytes are not counted"); }
            pass_dump_draw_checkpoint("transform-feedback", 0, inst, 0, 0, 0, 0);
            { static int n; if (n++ < 6) VKLOG("transform feedback: DrawTransformFeedback by the counter of control buffer %#llx, stride %u%s", (unsigned long long)g_tf_ctl[g_bc_slot].ctl, st, xf == 2 ? ", captured again" : ""); } }
        return;
    }
    if (!(dbg_draw() & 1) && g_ok) { int xf = xfb_begin(cb); { vk_occ_draw(); vkCmdDraw(cb, (uint32_t)d->count, inst, (uint32_t)d->first, (uint32_t)d->base_instance); } if (xf) xfb_end(cb, prim, (uint32_t)d->count, inst, xf); pass_dump_draw_checkpoint("direct", (uint32_t)d->count, inst, 0, 0, 0, 0); }
}
// DM_VK_ORIGINAL_INDEX=<producer GS key>:<consumer VS key> (live diagnostic, off by default).
// Capture direct triangle draws whose GS writes argument slot 0 and index slot 1, then use their original indices for matching indirect draws.
// This isolates index compaction: colour shaders, depth/stencil and raster state stay intact. Never a rendering fix or a performance mode.
enum { OI_MAX = 1024, OI_TEX = 8 };
typedef struct {
    uint32_t inputs[3], attr[16], streams, cbufs, ntex, sc_set, restart, origin, flip, depth_clamp;
    NVNbufferRange vb[16]; vs_st vs[16]; uint64_t vb_hash[16];
    struct { uint64_t addr, size, hash; } cb[16];
    struct { uint64_t handle, seq, serial, view_hash; uint32_t reg, dim, flags, samp; } tex[OI_TEX];
    uint64_t depth_pool, depth_off, depth_serial, depth_view, c1_hash; uint32_t c1_len;
    float vp[16][4], near, far; p_scissor sc; poly_st poly; uint8_t push[0x100];
} original_index_sig;
typedef struct { uint64_t args, indices, index_hash; p_draw_idx draw; original_index_sig sig; } original_index_entry;
static original_index_entry g_oi[OI_MAX]; static uint64_t g_oi_gs, g_oi_vs;
static unsigned g_oi_n, g_oi_hits, g_oi_miss, g_oi_mismatch, g_oi_refused, g_oi_logs;
static int g_oi_dump;
static uint64_t original_index_hash(const void *data, size_t n, uint64_t hash) {
    const uint8_t *p = data; for (size_t i = 0; i < n; i++) hash = (hash ^ p[i]) * 1099511628211ull; return hash;
}
static int original_index_range(uint64_t addr, uint64_t size, uint64_t *hash) {
    if (!addr || !size || size > 1024 * 1024 || !vk_pool_peek(addr, size)) return 0;
    uint8_t data[4096]; *hash = 1469598103934665603ull;
    for (uint64_t off = 0; off < size;) { uint64_t n = size - off; if (n > sizeof data) n = sizeof data;
        vk_ubd_read(addr + off, n, data); *hash = original_index_hash(data, (size_t)n, *hash); off += n; }
    return 1;
}
static int original_index_signature(original_index_sig *sig) {
    const vkshader_t *vs = S.sh[0]; if (!vs || vs->xfb || !S.rt_has_dep || S.rast_discard || g_tf_on) return 0;
    memset(sig, 0, sizeof *sig); memcpy(sig->inputs, vs->local, sizeof sig->inputs);
    for (int loc = 0; loc < 16; loc++) if (vs->local[0] >> loc & 1) {
        va_st a; memcpy(&a, &S.vattr[loc], sizeof a); if (a.stream >= 16) return 0; sig->attr[loc] = S.vattr[loc]; sig->streams |= 1u << a.stream; }
    for (int i = 0; i < 16; i++) if (sig->streams >> i & 1) {
        sig->vb[i] = S.vbuf[i]; sig->vs[i] = S.vstream[i];
        if (!original_index_range(sig->vb[i].address, sig->vb[i].size, &sig->vb_hash[i])) return 0; }
    for (int i = 0; i < vs->nbind; i++) { const dmsv_bind *b = &vs->b[i];
        if (b->kind == RK_SUPPORT) continue;
        if (b->kind == RK_C1) { if (vs->c1_len && !vs->c1) return 0; sig->c1_len = vs->c1_len; sig->c1_hash = original_index_hash(vs->c1, vs->c1_len, 1469598103934665603ull); continue; }
        if (b->kind == RK_CBUF && b->reg >= 0 && b->reg < 16 && b->count == 1) {
            int reg = b->reg; const p_bind_buf *u = &S.ubo[0][reg]; sig->cbufs |= 1u << reg;
            sig->cb[reg].addr = u->addr; sig->cb[reg].size = u->size;
            if (u->size > 65536 || !original_index_range(u->addr, u->size, &sig->cb[reg].hash)) return 0;
        } else if (b->kind == RK_TEX && b->desc == RD_SAMPLED && b->reg >= 0 && b->reg < 256 && b->count == 1 && b->samp == RS_TEX && sig->ntex < OI_TEX) {
            const tex_t *t; const view_t *view; uint64_t h = S.tex[0][b->reg];
            if (!vk_tex_by_id((int)(h & 0xfffff), &view, &t) || !t) return 0;
            unsigned j = sig->ntex++; sig->tex[j].handle = h; sig->tex[j].seq = S.tex_sseq[0][b->reg]; sig->tex[j].serial = t->serial;
            if (view) sig->tex[j].view_hash = original_index_hash(view, sizeof *view, 1469598103934665603ull);
            sig->tex[j].reg = (uint32_t)b->reg; sig->tex[j].dim = b->dim; sig->tex[j].flags = b->flags; sig->tex[j].samp = b->samp;
        } else return 0; // storage, bindless, pointer-derived and driver inputs cannot be proved equal by this diagnostic
    }
    for (unsigned i = 1; i < sig->ntex; i++) for (unsigned j = i; j && sig->tex[j].reg < sig->tex[j - 1].reg; j--) {
        typeof(sig->tex[0]) t = sig->tex[j]; sig->tex[j] = sig->tex[j - 1]; sig->tex[j - 1] = t; }
    sig->depth_pool = (uint64_t)(uintptr_t)S.rt_dep.pool; sig->depth_off = S.rt_dep.off; sig->depth_serial = S.rt_dep.serial;
    if (S.rt_has_dview) sig->depth_view = original_index_hash(&S.rt_dview, sizeof S.rt_dview, 1469598103934665603ull);
    memcpy(sig->vp, S.vp, sizeof sig->vp); sig->near = S.dnear; sig->far = S.dfar; sig->sc = S.sc; sig->sc_set = S.sc_set;
    sig->poly = S.poly; sig->restart = S.prim_restart; sig->origin = g_lower_left; sig->flip = g_flipy; sig->depth_clamp = S.depth_clamp;
    memcpy(sig->push, S.push[0], sizeof sig->push); return 1;
}
// BEGIN original-index GPU snapshot diagnostic
// DM_VK_ORIGINAL_INDEX_DUMP=<GS>:<VS>: one matched submission, unchanged rendering. Copies occur immediately before each consumer.
// One bounded allocation is retained until its submission completes; no GPU wait is introduced. The TSV indexes exact bytes in the binary.
enum { OID_BYTES = 32 * 1024 * 1024 };
typedef struct { uint64_t args, generated, original, offset[3], size, present; uint32_t count, draw, pass; } original_index_dump_record;
static struct { VkBuffer b; VkDeviceMemory m; uint8_t *p; uint64_t used, fence; unsigned n; original_index_dump_record records[OI_MAX]; } g_oid;
static void original_index_dump_poll(uint64_t done) {
    if (!g_oid.b || !g_oid.n || done < g_oid.fence) return;
    VkMappedMemoryRange mr = {VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, g_oid.m, 0, VK_WHOLE_SIZE};
    VKCHK(vkInvalidateMappedMemoryRanges(V.dev, 1, &mr));
    const char *root = getenv("DM_ROOT"); char path[1024];
    snprintf(path, sizeof path, "%s/index_dump_%llu.bin", root ? root : ".", (unsigned long long)g_oid.records[0].present);
    FILE *f = fopen(path, "wb"); int ok = f && fwrite(g_oid.p, 1, (size_t)g_oid.used, f) == g_oid.used; if (f) fclose(f);
    snprintf(path, sizeof path, "%s/index_dump_%llu.tsv", root ? root : ".", (unsigned long long)g_oid.records[0].present);
    f = fopen(path, "w"); if (f) {
        fprintf(f, "# GPU snapshots immediately before colour draw; binary offsets exclude alignment padding; uint16 little-endian indices; args are five uint32 words\n");
        fprintf(f, "record\tpresent\tpass\tdraw\tsource_count\targs_address\tgenerated_address\toriginal_address\targs_offset\tgenerated_offset\toriginal_offset\tindex_bytes\n");
        for (unsigned i = 0; i < g_oid.n; i++) { const original_index_dump_record *r = &g_oid.records[i];
            fprintf(f, "%u\t%llu\t%u\t%u\t%u\t0x%llx\t0x%llx\t0x%llx\t%llu\t%llu\t%llu\t%llu\n", i,
                (unsigned long long)r->present, r->pass, r->draw, r->count, (unsigned long long)r->args, (unsigned long long)r->generated, (unsigned long long)r->original,
                (unsigned long long)r->offset[0], (unsigned long long)r->offset[1], (unsigned long long)r->offset[2], (unsigned long long)r->size);
        } fclose(f);
    }
    VKLOG("original-index GPU dump: %u records, %llu bytes, fence %llu complete, binary %s; metadata %s", g_oid.n,
        (unsigned long long)g_oid.used, (unsigned long long)g_oid.fence, ok ? "written" : "FAILED", path);
    vkDestroyBuffer(V.dev, g_oid.b, NULL); vkFreeMemory(V.dev, g_oid.m, NULL); memset(&g_oid, 0, sizeof g_oid);
}
static void original_index_snapshot(const original_index_entry *r, const p_draw_idx *d) {
    if (g_oid.n == OI_MAX || (g_oid.b && g_oid.fence != mtl_last_fence() + 1)) return;
    uint64_t bytes = (uint64_t)r->draw.count * 2, addr[3] = {d->ind, d->ibuf, r->draw.ibuf}, size[3] = {20, bytes, bytes};
    VkBuffer src[3]; VkDeviceSize off[3]; VkBufferCopy copies[3]; uint64_t at = g_oid.used; original_index_dump_record rec = {0};
    for (unsigned i = 0; i < 3; i++) { uint64_t prefix = addr[i] & 3, n = (size[i] + prefix + 3) & ~3ull;
        if (!n || n > OID_BYTES - at || !vk_buf_at(addr[i] - prefix, n, &src[i], &off[i])) { g_oi_refused++; return; }
        copies[i] = (VkBufferCopy){off[i], at, n}; rec.offset[i] = at + prefix; at += n;
    }
    if (!g_oid.b) {
        VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, OID_BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
        VKCHK(vkCreateBuffer(V.dev, &bi, NULL, &g_oid.b)); VkMemoryRequirements rq; vkGetBufferMemoryRequirements(V.dev, g_oid.b, &rq);
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, rq.size, vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0)};
        VKCHK(vkAllocateMemory(V.dev, &ai, NULL, &g_oid.m)); VKCHK(vkBindBufferMemory(V.dev, g_oid.b, g_oid.m, 0));
        VKCHK(vkMapMemory(V.dev, g_oid.m, 0, VK_WHOLE_SIZE, 0, (void **)&g_oid.p)); g_oid.fence = mtl_last_fence() + 1;
        setenv("DM_VK_ORIGINAL_INDEX_DUMP", "0", 1); // Keep this submission's captures, then stop until explicitly requested again.
    }
    vk_end_pass(); VkCommandBuffer cb = vk_cmd(); vk_img_barrier_all(cb);
    for (unsigned i = 0; i < 3; i++) vkCmdCopyBuffer(cb, src[i], g_oid.b, 1, &copies[i]);
    VkMemoryBarrier host = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host, 0, NULL, 0, NULL); vk_img_barrier_all(cb);
    rec.args = d->ind; rec.generated = d->ibuf; rec.original = r->draw.ibuf; rec.size = bytes;
    rec.present = g_tex_frame; rec.count = (uint32_t)r->draw.count; rec.draw = (uint32_t)g_draw_i; rec.pass = (uint32_t)g_sub_pass;
    g_oid.records[g_oid.n++] = rec; g_oid.used = at;
}
// END original-index GPU snapshot diagnostic
static void original_index_read(void) {
    original_index_dump_poll(vk_fence_done());
    if (g_oi_gs && (g_oi_n || g_oi_hits || g_oi_miss || g_oi_refused) && (g_oi_logs++ < 8 || g_tex_frame % 600 == 0))
        VKLOG("original-index diagnostic: captured %u, replayed %u, no source %u, signature mismatch %u, refused %u", g_oi_n, g_oi_hits, g_oi_miss, g_oi_mismatch, g_oi_refused);
    uint64_t gs = 0, vs = 0; const char *e = getenv("DM_VK_ORIGINAL_INDEX"); char *end;
    const char *dump = getenv("DM_VK_ORIGINAL_INDEX_DUMP"); g_oi_dump = dump && *dump && strcmp(dump, "0"); if (g_oi_dump) e = dump;
    if (e && *e) { gs = strtoull(e, &end, 16); if (end != e && *end == ':') { const char *p = end + 1; vs = strtoull(p, &end, 16); if (end == p || *end) vs = 0; } }
    if (!gs || !vs) gs = vs = 0;
    if (gs != g_oi_gs || vs != g_oi_vs) { g_oi_logs = 0; VKLOG("original-index diagnostic GS %016llx -> VS %016llx (SSBO 0 arguments / 1 indices; exact input signatures)", (unsigned long long)gs, (unsigned long long)vs); }
    g_oi_gs = gs; g_oi_vs = vs; g_oi_n = g_oi_hits = g_oi_miss = g_oi_mismatch = g_oi_refused = 0;
}
static void original_index_capture(const p_draw_idx *d) {
    if (!g_oi_gs || !S.sh[2] || S.sh[2]->key != g_oi_gs) return;
    const p_bind_buf *args = &S.ssbo[2][0], *indices = &S.ssbo[2][1]; int slots = 0;
    unsigned i; for (i = 0; i < g_oi_n; i++) if (g_oi[i].args == args->addr && g_oi[i].indices == indices->addr) break;
    if (i == OI_MAX) { g_oi_refused++; return; }
    original_index_entry *r = &g_oi[i]; r->args = 0; // a later unsupported writer cannot leave an older source usable
    if (d->ind || d->mdi_cnt || d->prim != 4 || d->itype != 1 || d->count <= 0 || d->instances != 1 || d->base_vertex || d->base_instance || !S.ds.dt || !S.ds.dw) { g_oi_refused++; return; }
    for (int i = 0; i < S.sh[2]->nbind; i++) { const dmsv_bind *b = &S.sh[2]->b[i]; if (b->kind == RK_SBUF && b->desc == RD_SSBO && b->count == 1 && b->reg >= 0 && b->reg < 2) slots |= 1 << b->reg; }
    if (slots != 3 || !args->addr || args->size < 20 || !indices->addr || indices->size < (uint64_t)d->count * 2) { g_oi_refused++; return; }
    if (!original_index_signature(&r->sig) || !original_index_range(d->ibuf, (uint64_t)d->count * 2, &r->index_hash)) { g_oi_refused++; return; }
    r->args = args->addr; r->indices = indices->addr; r->draw = *d; if (i == g_oi_n) g_oi_n++;
}
static int original_index_replay(const p_draw_idx *d, p_draw_idx *out) {
    if (!g_oi_vs || !S.sh[0] || S.sh[0]->key != g_oi_vs || S.sh[2] || !d->ind) return 0;
    if (d->mdi_cnt || d->prim != 4 || d->itype != 1 || !S.ds.dt || S.ds.dw || S.ds.df != 3) { g_oi_refused++; return 0; }
    original_index_entry *r = NULL; for (unsigned i = 0; i < g_oi_n; i++) if (g_oi[i].args == d->ind && g_oi[i].indices == d->ibuf) { r = &g_oi[i]; break; }
    if (!r) { g_oi_miss++; return 0; }
    original_index_sig sig; uint64_t hash;
    if (!original_index_signature(&sig) || !original_index_range(r->draw.ibuf, (uint64_t)r->draw.count * 2, &hash)) { g_oi_refused++; return 0; }
    if (memcmp(&sig, &r->sig, sizeof sig) || hash != r->index_hash) { g_oi_mismatch++; return 0; }
    if (g_oi_dump) { original_index_snapshot(r, d); return 0; }
    *out = r->draw; g_oi_hits++;
    if (g_oi_logs < 2 && g_oi_hits <= 2) VKLOG("original-index replay: arguments %#llx generated indices %#llx -> original %#llx count %d", (unsigned long long)d->ind, (unsigned long long)d->ibuf, (unsigned long long)out->ibuf, out->count);
    return 1;
}

static void draw_idx(const p_draw_idx *d) {
    p_draw_idx original; if (g_oi_vs && original_index_replay(d, &original)) d = &original;
    VkBuffer mcb = VK_NULL_HANDLE; VkDeviceSize mco = 0; if (mdi_group(d->mdi_cnt, d->ind, d->mdi_i, d->mdi_max, d->mdi_stride, 20, &mcb, &mco)) return;
    if (!d->ind && !d->mdi_cnt && huge_instances("indexed", (uint32_t)d->count, (uint64_t)(uint32_t)d->instances)) return;
    int prim = d->prim;
    g_draw_binst = d->ind ? 0 : (uint32_t)d->base_instance;   // before prepare_draw (see draw)
    g_claim_draw = (typeof(g_claim_draw)){(uint32_t)d->count, (uint32_t)d->instances, d->prim, d->ind || d->mdi_cnt};
    // Both the indirect count and the generated indices may have been written by a prior shader. Four bytes touch each backing buffer; no unknown index extent is copied.
    if (g_indirect_touch && d->ind) { uint64_t a[2] = {d->ind & ~3ull, d->ibuf & ~3ull}; vk_end_pass(); if (g_indirect_touch == 1) rd_read(a, 2); }
    if (!prepare_draw(prim == 7 ? 4 : prim, 1)) return;
    if (g_pd_draw_mode) pass_dump_draw_geometry("indexed", d->prim, 0, d->base_vertex, (uint32_t)d->base_instance, d->ibuf, d->itype);
    pass_journal_draw("indexed", (uint32_t)d->count, (uint32_t)d->instances, d->ind, S.sh[0] ? S.sh[0]->key : 0, 0, 0);
    if (g_noatt_open) noatt_log("indexed draw", (uint32_t)d->count, (uint32_t)d->instances, d->base_vertex, d->ind); else if (d->ind) noatt_log_ind("indexed draw", d->ind, 5);
    VkCommandBuffer cb = vk_cmd();
    int g_ok = draw_allowed(); if (g_ok == 2 || (g_tracing && g_x_tracepass >= 0)) trace_draw("indexed draw", d->prim, (uint32_t)d->count, (uint32_t)d->instances, d->itype);
    if (d->ind && g_tracing && g_x_tracepass >= 0) { uint32_t w[5]; vk_ubd_read(d->ind, 20, (uint8_t *)w);   // the arguments as the CPU sees them now (a GPU writer's last merged copy)
        VKLOG("  indirect arguments at %#llx: count %u instances %u first index %u base vertex %d base instance %u", (unsigned long long)d->ind, w[0], w[1], w[2], (int)w[3], w[4]); }
    if (g_tracing && g_x_tracepass >= 0 && !d->ind && S.vbuf[0].address && d->ibuf) {   // the vertices of the first indices, stream 0, every word as a float (as draw does)
        uint32_t st = S.vstream[0].stride ? S.vstream[0].stride : 16, nw = st / 4 < 16 ? st / 4 : 16, isz = d->itype == 0 ? 1 : d->itype == 1 ? 2 : 4;
        for (uint32_t i = 0; i < (uint32_t)d->count && i < 6; i++) { uint8_t ix[4] = {0}; vk_ubd_read(d->ibuf + (uint64_t)i * isz, isz, ix);
            uint32_t v = isz == 1 ? ix[0] : isz == 2 ? (uint32_t)(ix[0] | ix[1] << 8) : (uint32_t)(ix[0] | ix[1] << 8 | ix[2] << 16 | (uint32_t)ix[3] << 24);
            uint64_t o = (uint64_t)((int64_t)v + d->base_vertex) * st; if (o + nw * 4 > S.vbuf[0].size) break;
            float w[16]; vk_ubd_read(S.vbuf[0].address + o, nw * 4, (uint8_t *)w); char t[400]; int k = 0; for (uint32_t j = 0; j < nw; j++) k += snprintf(t + k, sizeof t - k, " %g", w[j]);
            VKLOG("  index %u → vertex %u of stream 0 (+%llu):%s", i, v, (unsigned long long)o, t); } }
    if (g_var_now == 11) g_ok = 0;
    VkIndexType it = d->itype == 0 ? VK_INDEX_TYPE_UINT8_EXT : d->itype == 1 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32;
    uint32_t isz = d->itype == 0 ? 1 : d->itype == 1 ? 2 : 4;
    VkBuffer ib; VkDeviceSize io;
    vk_pool_tag = "index"; if (!vk_buf_at(d->ibuf, 1, &ib, &io)) { VKRED_ONCE(56, "index buffer outside the memory pools"); return; }
    if (!d->ind) { vkpool_t *ip = vk_pool_peek(d->ibuf, 1); uint64_t in = (uint64_t)d->count * isz;
        if (ip && d->ibuf + in > ip->hi && ip->hi < ip->end) {   // the draw's indices run into the pool's next chunk: up to 16 MB of them bound from a copy of CPU memory (the game writes its index buffers on the CPU)
            if (in <= (16u << 20) && d->ibuf + in <= ip->end) { uint8_t *dst = vk_scratch(in, 4, &ib, &io); memcpy(dst, (const void *)(uintptr_t)d->ibuf, in); vk_cross(5, d->ibuf, in, ip); }
            else vk_cross(3, d->ibuf, in, ip); } }
    if (g_ubolog_key && S.sh[0] && S.sh[0]->key == g_ubolog_key && g_ubolog_n > 0) {   // DM_VK_UBO_LOG: the index data the draw reads (CPU view at replay)
        const uint8_t *ix = (const uint8_t *)(uintptr_t)d->ibuf; uint64_t h = 1469598103934665603ull; uint32_t mn = ~0u, mx = 0;
        for (uint32_t i = 0; i < (uint32_t)d->count; i++) { uint32_t v = isz == 1 ? ix[i] : isz == 2 ? ((const uint16_t *)ix)[i] : ((const uint32_t *)ix)[i]; h = (h ^ v) * 1099511628211ull; if (v < mn) mn = v; if (v > mx) mx = v; }
        VKLOG("ubo: present %llu index buffer %#llx count %d base vertex %d indirect %#llx hash %016llx range %u..%u", (unsigned long long)g_tex_frame, (unsigned long long)d->ibuf, d->count, d->base_vertex,
              (unsigned long long)d->ind, (unsigned long long)h, mn, mx);
        if (S.vbuf[0].address && mn != ~0u) { uint32_t st = S.vstream[0].stride ? S.vstream[0].stride : 12; uint64_t v0 = (uint64_t)(int64_t)d->base_vertex + mn;   // the first vertex this draw reads, every word
            if ((v0 + 1) * st <= S.vbuf[0].size) { const float *vf = (const float *)(uintptr_t)(S.vbuf[0].address + v0 * st); char t[512]; int k = 0;
                for (uint32_t i = 0; i < st / 4 && i < 24; i++) k += snprintf(t + k, sizeof t - k, " %g", vf[i]);
                VKLOG("ubo: present %llu first vertex read (%llu):%s", (unsigned long long)g_tex_frame, (unsigned long long)v0, t); } }
        static uint64_t dumped; if (dumped != h && S.vbuf[0].address && d->count <= 4096) { dumped = h; char t[1024]; int k = 0; uint32_t i0 = 0;   // once per index data: every index,
            for (uint32_t i = 0; i < (uint32_t)d->count; i++) { uint32_t v = isz == 1 ? ix[i] : isz == 2 ? ((const uint16_t *)ix)[i] : ((const uint32_t *)ix)[i];   // then every word of stream 0's vertices
                k += snprintf(t + k, sizeof t - k, " %u", v); if (k > 900 || i + 1 == (uint32_t)d->count) { VKLOG("ubo: indices from %u:%s", i0, t); k = 0; i0 = i + 1; } }
            uint32_t st = S.vstream[0].stride ? S.vstream[0].stride : 12, nv = (uint32_t)(S.vbuf[0].size / st);
            for (uint32_t i = 0; i < nv && i <= mx; i++) { const float *vf = (const float *)(uintptr_t)(S.vbuf[0].address + (uint64_t)i * st);   // every word of stream 0's vertex (up to 8)
                for (uint32_t w = 0; w < st / 4 && w < 8; w++) k += snprintf(t + k, sizeof t - k, "%s%g", w ? "," : " ", vf[w]);
                if (k > 800 || i + 1 == nv || i == mx) { VKLOG("ubo: vertices to %u:%s", i, t); k = 0; } } } }
    uint32_t inst = d->instances ? (uint32_t)d->instances : 1;
    { static int n; if (n < 12 && (d->itype == 0 || d->ind || (uint32_t)d->count > (1u << 20) || inst > (1u << 16))) { n++;
        VKLOG("unusual indexed draw: itype %d count %u instances %u indirect %#llx prim %d base vertex %d", d->itype, (unsigned)d->count, inst, (unsigned long long)d->ind, d->prim, d->base_vertex); } }
    if (d->ind) { VkBuffer b; VkDeviceSize o; bc_index(cb, ib, io, it); if (!vk_buf_at(d->ind, mcb ? (uint64_t)d->mdi_stride * (uint64_t)d->mdi_max : 20, &b, &o)) VKRED_ONCE(97, "indexed indirect draw arguments outside the memory pools");
        else if (!(dbg_draw() & 1) && g_ok) { vk_occ_draw(); if (mcb) vkCmdDrawIndexedIndirectCount(cb, b, o, mcb, mco, (uint32_t)d->mdi_max, (uint32_t)d->mdi_stride); else vkCmdDrawIndexedIndirect(cb, b, o, 1, 20); if (g_oi_gs) original_index_capture(d); pass_dump_draw_checkpoint("indexed-indirect", 0, 0, d->ind, 0, 0, 0); } return; }
    if (prim == 7) { VkBuffer b; VkDeviceSize o; int n = quad_indices((uint32_t)d->count, (const uint8_t *)(uintptr_t)d->ibuf, d->itype, 0, &b, &o); if (!n) return;
        bc_index(cb, b, o, VK_INDEX_TYPE_UINT32); if (!(dbg_draw() & 1) && g_ok) { vk_occ_draw(); vkCmdDrawIndexed(cb, (uint32_t)n, inst, 0, d->base_vertex, (uint32_t)d->base_instance); if (g_oi_gs) original_index_capture(d); pass_dump_draw_checkpoint("indexed-quads", (uint32_t)n, inst, 0, 0, 0, 0); } return; }
    if (io % isz) { VKRED_ONCE(57, "index buffer offset not aligned to its index size"); return; }
    bc_index(cb, ib, io, it);
    if (!(dbg_draw() & 1) && g_ok) { int xf = xfb_begin(cb); { vk_occ_draw(); vkCmdDrawIndexed(cb, (uint32_t)d->count, inst, 0, d->base_vertex, (uint32_t)d->base_instance); if (g_oi_gs) original_index_capture(d); } if (xf) xfb_end(cb, prim, (uint32_t)d->count, inst, xf); pass_dump_draw_checkpoint("direct", (uint32_t)d->count, inst, 0, 0, 0, 0); mrt_after_draw(d->base_vertex,(uint32_t)d->base_instance,d->ibuf); }
}
// ---------------- draws written when they are recorded ----------------
// NVN's recorded commands are its GPU's own: BindUniformBuffer is an address in the command stream, a draw is a draw, and a game keeps a recording and submits it
// again frame after frame. With nx2android's Turnip set to keep the by-address uniform buffers in each stage's uniform buffer state (TU_X_UBO_STATE; V.nat_on), a
// draw that changes only buffers is the same for the Adreno: a few packets that refer to no command buffer (tu_x_enc_draw). The thread that records the draw
// writes them (mtl_nat_draw, from hle_nvn.c rec_draw / rec_draw_idx) and they are kept in a hint record in front of the draw's record, in the game's own command
// memory: they live as long as the recording does. The replay, where it would have given the draw to the driver (lane_draw: the state is the draw before's but
// for buffers), copies the packets into the command stream instead (tu_x_words): it resolves no buffer and the driver derives nothing.
// What record time knows of a command buffer is what it bound by address since its last draw (nat_rec: uniform buffers by stage and register, vertex buffers,
// how many binds) and its program. Whether the rest of the state really is the draw before's is the replay's to say (fd_same), as for any lane draw. A hint is a
// proposal, and the replay takes it when:
//   - the packets stand for every buffer bound since the draw record replayed before this one: the binds the replay made since that record are as many as the
//     hint counted, with every changed slot and its final value covered (g_nat_binds; Donkey Kong Bananza records most draws in small lists of their own,
//     one or two draws each, kept across frames and called from others: what was bound between the draw before and such a list's first draw is the caller's, and then the counts differ);
//   - that draw record drew (g_nat_prev), so the GPU has what was bound up to it;
//   - no deferred uniform update waits: a buffer under one is read from its shadow, which record time cannot know (vk_ubd_pending).
// Record time writes no packets where it cannot: no program bound in this recording (or one bound by some stages only, or with stages other than vertex,
// geometry, fragment), a buffer outside the pools, in a pool without its buffer yet or across a pool chunk, quads, 8-bit indices, indirect draws.
// DM_VK_NATIVE_REC=0 (start-up): none of it
typedef struct { uint32_t n_ubo; struct { uint8_t stage, idx; uint16_t pad; uint32_t range; uint64_t iova; } ubo[32]; uint32_t n_vb; struct { uint32_t binding, pad; uint64_t iova, size; } vb[8];
                 uint32_t topology, gs, indexed, index_type; uint64_t index_iova; uint32_t max_index_count, count, instances, first; int32_t vertex_offset; uint32_t first_instance; } xenc_t;   // (the driver's struct tu_x_enc)
// A uniform buffer's place in a stage's uniform buffer state is 1 + its NVN register: the layouts say so to the driver (gfx_vk_shader.c shader_layout). So a bind of
// a register is a state entry whatever program reads it, and record time needs to know no program: the lists the game records one object's draw in bind none.
static uint64_t nat_buf_addr(VkBuffer buf) {
    static __thread vk_nat_address c[8]; static __thread unsigned next;
    uint32_t gen = vk_pool_rm_gen(); uint64_t a;
    if (vk_nat_address_find(c, (uint64_t)(uintptr_t)buf, gen, &a)) return a;
    VkBufferDeviceAddressInfo ai = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, NULL, buf};
    a = vkGetBufferDeviceAddress(V.dev, &ai);
    vk_nat_address_save(c, &next, (uint64_t)(uintptr_t)buf, gen, a); return a;
}
// what a recording bound by address since its last draw (one a thread and command buffer; a recording that moves to another thread starts over there, and its
// counts then differ from the replay's: no hint is taken)
typedef struct { const void *cmd; uint32_t nbinds, ubo_dirty[3], vb_dirty; struct { uint64_t a, n; } ubo[3][16], vb[16]; } nat_rec;
// (eight a thread: the game keeps a frame's command buffer open while it records one object's list after another on the same thread; with two, the frame's
// buffer lost its place to them and its later draws had no packets. A recording gives its place back when it ends, mtl_nat_end)
enum { NAT_RECS = 8 };
static __thread nat_rec t_nat[NAT_RECS]; static __thread unsigned t_nat_i;
static nat_rec *nat_of(const void *cmd, int make) {
    for (int i = 0; i < NAT_RECS; i++) if (t_nat[i].cmd == cmd) return &t_nat[i];
    if (!make) return NULL;
    nat_rec *r = NULL; for (int i = 0; i < NAT_RECS && !r; i++) if (!t_nat[i].cmd) r = &t_nat[i];
    if (!r) r = &t_nat[t_nat_i++ % NAT_RECS];
    memset(r, 0, sizeof *r); r->cmd = cmd; return r;
}
uint32_t mtl_nat_gen(void) { return vk_pool_rm_gen(); }
int mtl_nat_on(void) { return V.nat_on; }
void mtl_nat_end(const void *cmd) { if (!V.nat_on) return; nat_rec *r = nat_of(cmd, 0); if (r) r->cmd = NULL; }
void mtl_nat_begin(const void *cmd) { if (!V.nat_on) return; nat_rec *r = nat_of(cmd, 1); const void *c = r->cmd; memset(r, 0, sizeof *r); r->cmd = c; }   // (a recording's start, and where it calls other commands: they draw and bind in between)
void mtl_nat_ubo(const void *cmd, int stage, int index, uint64_t addr, uint64_t size) {
    nat_rec *r = V.nat_on ? nat_of(cmd, 0) : NULL; if (!r) return;
    r->nbinds++;   // (every bind, as the replay counts every bind record)
    if ((unsigned)stage >= 3 || (unsigned)index >= 16) return;
    r->ubo[stage][index].a = addr; r->ubo[stage][index].n = size; r->ubo_dirty[stage] |= 1u << index;
}
void mtl_nat_vbuf(const void *cmd, int index, uint64_t addr, uint64_t size) {
    nat_rec *r = V.nat_on ? nat_of(cmd, 0) : NULL; if (!r) return;
    r->nbinds++;
    if ((unsigned)index >= 16) return;
    r->vb[index].a = addr; r->vb[index].n = size; r->vb_dirty |= 1u << index;
}
static uint32_t nat_draw_(nat_rec *r, const uint32_t ud[3], uint32_t vd, int indexed, int prim, int itype, uint32_t count, uint32_t instances, uint32_t first, int32_t base_vertex, uint32_t base_instance, uint64_t ibuf, uint32_t *w, uint32_t cap, int *why);
// the bound values words written from ud / vd stand for (r's values, as the encoder read them)
static uint32_t nat_checks(const nat_rec *r, const uint32_t ud[3], uint32_t vd, nat_chk *ck) {
    uint32_t n = 0;
    for (int st = 0; st < 3; st++) for (uint32_t m = ud[st]; m && n < 40; m &= m - 1) { int reg = __builtin_ctz(m); ck[n++] = (nat_chk){0, (uint8_t)st, (uint8_t)reg, 0, 0, r->ubo[st][reg].a, r->ubo[st][reg].n}; }
    for (uint32_t m = vd; m && n < 40; m &= m - 1) { int b = __builtin_ctz(m); ck[n++] = (nat_chk){1, 0, (uint8_t)b, 0, 0, r->vb[b].a, r->vb[b].n}; }
    return n;
}
uint32_t mtl_nat_draw(const void *cmd, int plain, int indexed, int prim, int itype, uint32_t count, uint32_t instances, uint32_t first, int32_t base_vertex, uint32_t base_instance, uint64_t ibuf, uint32_t *w, uint32_t cap, uint32_t *nbinds, uint32_t *init_at, void *chk, uint32_t *nchk) {
    *nchk = 0;
    nat_rec *r = V.nat_on ? nat_of(cmd, 0) : NULL; if (!r) { if (V.nat_on) atomic_fetch_add_explicit(&g_nat_rec[7], 1, memory_order_relaxed); return 0; }   // (a recording this thread did not begin)
    uint32_t ud[3] = {r->ubo_dirty[0], r->ubo_dirty[1], r->ubo_dirty[2]}, vd = r->vb_dirty; *nbinds = r->nbinds;
    r->nbinds = 0; r->ubo_dirty[0] = r->ubo_dirty[1] = r->ubo_dirty[2] = 0; r->vb_dirty = 0;   // (whatever becomes of this draw, the next one's packets stand for what is bound after it)
    int why = 2; uint32_t n = plain ? nat_draw_(r, ud, vd, indexed, prim, itype, count, instances, first, base_vertex, base_instance, ibuf, w, cap, &why) : 0;
    if (n) { *init_at = n - (indexed ? 7 : 3); *nchk = nat_checks(r, ud, vd, (nat_chk *)chk);
        if (*nchk > 38) n = 0;
        else { nat_chk *ck = (nat_chk *)chk; uint32_t inst = instances ? instances : 1;
            ck[(*nchk)++] = (nat_chk){2, (uint8_t)prim, (uint8_t)(indexed ? itype + 1 : 0), 0, 0, indexed ? ibuf : 0, (uint64_t)count | (uint64_t)first << 32};
            ck[(*nchk)++] = (nat_chk){3, 0, 0, 0, 0, (uint64_t)(int64_t)base_vertex, (uint64_t)base_instance | (uint64_t)inst << 32}; } }   // (the draw is the last packet: its header, then its first word)
    atomic_fetch_add_explicit(&g_nat_rec[0], 1, memory_order_relaxed); atomic_fetch_add_explicit(&g_nat_rec[n ? 1 : why], 1, memory_order_relaxed);
    return n;
}
static uint32_t nat_draw_(nat_rec *r, const uint32_t ud[3], uint32_t vd, int indexed, int prim, int itype, uint32_t count, uint32_t instances, uint32_t first, int32_t base_vertex, uint32_t base_instance, uint64_t ibuf, uint32_t *w, uint32_t cap, int *why) {
    if (prim == 7 || (uint32_t)prim > 0xE || (indexed && itype != 1 && itype != 2)) return 0;
    uint32_t inst = instances ? instances : 1; if (count > (1u << 20) || inst > (1u << 16)) return 0;
    xenc_t e; e.n_ubo = 0; e.n_vb = 0; e.gs = 0; e.indexed = (uint32_t)indexed; e.topology = (uint32_t)topo(prim);
    VkDeviceSize al = V.props.limits.minUniformBufferOffsetAlignment;
    *why = 4;   // (a uniform buffer that cannot be written)
    for (int st = 0; st < 3; st++) for (uint32_t m = ud[st]; m; m &= m - 1) { int reg = __builtin_ctz(m);
        uint64_t a = r->ubo[st][reg].a, n = r->ubo[st][reg].n ? (r->ubo[st][reg].n > 65536 ? 65536 : r->ubo[st][reg].n) : 65536;   // (as cbuf_desc)
        if (e.n_ubo == 32) { *why = 3; return 0; }
        e.ubo[e.n_ubo].stage = (uint8_t)st; e.ubo[e.n_ubo].idx = (uint8_t)(1 + reg); e.ubo[e.n_ubo].pad = 0;
        if (!a) { e.ubo[e.n_ubo].range = 65536; e.ubo[e.n_ubo].iova = nat_buf_addr(vk_zero_buffer()); e.n_ubo++; continue; }   // (no buffer: the zero buffer, as cbuf_desc gives it)
        vkpool_look pl, *p = &pl; if (!vk_pool_look(a, p)) return 0;   // (a pool without its buffer yet gets it on the replay thread: no packets until then)
        uint64_t off = a - p->lo;
        if (off + n > p->hi - p->lo) { if (p->hi < p->end && a + n <= p->end) return 0; n = p->hi - p->lo - off; }   // (into the pool's next chunk: a copy, the full way's)
        if ((p->boff + off) % al) return 0;
        e.ubo[e.n_ubo].range = (uint32_t)n; e.ubo[e.n_ubo].iova = nat_buf_addr(p->buf) + p->boff + off; e.n_ubo++; }
    *why = 5;   // (a vertex or index buffer that cannot be written)
    for (uint32_t m = vd; m; m &= m - 1) { int b = __builtin_ctz(m); uint64_t a = r->vb[b].a;
        if (!a) return 0;   // the full draw binds the zero buffer; omitting a packet would keep an older stream
        vkpool_look pl, *p = &pl; if (!vk_pool_look(a, p)) return 0;
        if (e.n_vb == 8) { *why = 3; return 0; }
        e.vb[e.n_vb].binding = (uint32_t)b; e.vb[e.n_vb].pad = 0; e.vb[e.n_vb].iova = nat_buf_addr(p->buf) + (a - p->lo + p->boff); e.vb[e.n_vb].size = p->hi - a; e.n_vb++; }   // (as vk_buf_at)
    e.index_type = 0; e.index_iova = 0; e.max_index_count = 0;
    if (indexed) { uint32_t isz = itype == 1 ? 2 : 4;
        vkpool_look il, *ip = &il; if (!ibuf || !vk_pool_look(ibuf, ip) || (ibuf + (uint64_t)count * isz > ip->hi && ip->hi < ip->end)) return 0;
        VkDeviceSize io = ibuf - ip->lo + ip->boff; if (io % isz) return 0;
        e.index_type = (uint32_t)(itype == 1 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32); e.index_iova = nat_buf_addr(ip->buf) + io; e.max_index_count = (uint32_t)((ip->hi - ibuf) / isz); }
    e.count = count; e.instances = inst; e.first = first; e.vertex_offset = base_vertex; e.first_instance = base_instance;
    *why = 6;   // (the driver's encoder could not: a topology it does not write, or no room)
    return V.tu_x_enc(V.dev, w, cap, 0, &e);
}
// The binds a recording has when it calls other commands or ends (hle_nvn.c nat_flush): the game binds an object's uniform buffers in one recording and calls the
// list that binds its vertex buffers and draws, so the list's own packets stood for some of the binds since the draw before and the replay took its own way
// (half of the hub's lane draws). They are packets too, without a draw: the encoder's with a draw of its own left off.
int mtl_nat_binds(const void *cmd, uint32_t *w, uint32_t cap, uint32_t *nbinds, uint32_t *dwords, void *chk, uint32_t *nchk) {
    *nchk = 0; nat_rec *r = V.nat_on ? nat_of(cmd, 0) : NULL; if (!r || !r->nbinds) return 0;
    uint32_t ud[3] = {r->ubo_dirty[0], r->ubo_dirty[1], r->ubo_dirty[2]}, vd = r->vb_dirty; int why = 0; *nbinds = r->nbinds;
    r->nbinds = 0; r->ubo_dirty[0] = r->ubo_dirty[1] = r->ubo_dirty[2] = 0; r->vb_dirty = 0;
    uint32_t n = nat_draw_(r, ud, vd, 0, 4, -1, 3, 1, 0, 0, 0, 0, w, cap, &why);   // (three vertices of a triangle list: seven words at the end, the base registers and the draw)
    if (n < 7) return 0;
    *dwords = n - 7; *nchk = nat_checks(r, ud, vd, (nat_chk *)chk); return 1;
}
// the replay's side: the hint in front of the draw record being replayed, whether the draw record before it drew, the buffer binds replayed since it, and the
// packets of binds left by other recordings since it (g_nat_pend: with how many binds they stand for)
// (a hint's values against what the replay has bound now: the words are right only for those)
static int nat_vals_ok(const p_native_hint *h) {
    const nat_chk *c = nat_hint_chk(h);
    for (uint32_t i = 0; i < h->nchk; i++) {
        if (c[i].kind >= 2) continue;   // (the draw's own parameters: nat_draw_ok)
        if (c[i].kind == 0) { if (c[i].st > 2 || c[i].reg > 15 || S.ubo[c[i].st][c[i].reg].addr != c[i].a || S.ubo[c[i].st][c[i].reg].size != c[i].n) return 0; }
        else { if (c[i].reg > 15 || S.vbuf[c[i].reg].address != c[i].a || (uint64_t)S.vbuf[c[i].reg].size != c[i].n) return 0; }
    }
    return 1;
}
// the draw's own parameters, as the hint was written for (a draw hint without them is not taken)
static int nat_draw_ok(const p_native_hint *h, int prim, int indexed, int itype, uint32_t count, uint32_t instances, uint32_t first, int32_t base_vertex, uint32_t binst, uint64_t ibuf) {
    const nat_chk *c = nat_hint_chk(h); int seen = 0; uint32_t inst = instances ? instances : 1;
    for (uint32_t i = 0; i < h->nchk; i++) {
        if (c[i].kind == 2) { seen |= 1; if (c[i].st != (uint8_t)prim || c[i].reg != (uint8_t)(indexed ? itype + 1 : 0) || c[i].a != (indexed ? ibuf : 0) || c[i].n != ((uint64_t)count | (uint64_t)first << 32)) return 0; }
        else if (c[i].kind == 3) { seen |= 2; if (c[i].a != (uint64_t)(int64_t)base_vertex || c[i].n != ((uint64_t)binst | (uint64_t)inst << 32)) return 0; }
    }
    return seen == 3;
}
static const p_native_hint *g_nat_hint; static int g_nat_prev, g_nat_pend_stale; static uint32_t g_nat_binds, g_nat_pend[1024], g_nat_pend_n, g_nat_pend_binds;
static vk_nat_bindings g_nat_actual, g_nat_pending;
static void nat_hint_bindings(vk_nat_bindings *b, const p_native_hint *h) {
    const nat_chk *c = nat_hint_chk(h);
    for (uint32_t i = 0; i < h->nchk; i++) vk_nat_bind(b, c[i].kind, c[i].st, c[i].reg, c[i].a, c[i].n);
}
static int nat_bindings_ok(const p_native_hint *h) {
    vk_nat_bindings draw; draw.mask = 0; nat_hint_bindings(&draw, h);
    return vk_nat_bindings_match(&g_nat_actual, &g_nat_pending, &draw);
}
static void nat_replay_reset(void) {
    g_nat_hint = NULL; g_nat_binds = 0; g_nat_pend_n = g_nat_pend_binds = 0; g_nat_pend_stale = 0;
    g_nat_actual.mask = g_nat_pending.mask = 0;
}

// The native draw lane (DM_VK_NATIVE_DRAW, on where the driver has tu_x_draw and DM_VK_FAST_DRAW is 1; 0: off). NVN's draw is: the buffers bound since the last one,
// by address, and a range. A draw record whose state is the draw before's in everything else (fd_same, above) is given to the driver as that and nothing more:
// the uniform buffers' GPU addresses (xubo_sets), the vertex buffers that moved, the index buffer and the range, in one call (tu_x_draw). None of the full way runs:
// not prepare_draw (the pass, the pipeline key, the pipeline, the sets, the dynamic state), not draw / draw_idx (indirect and multi-draw groups, quads, traces, dumps).
// What that way does beside drawing is either impossible here (lane_quiet: every diagnostic and special mode is off; the record is a plain direct draw of
// triangles, strips or the like with 16- or 32-bit indices inside one pool chunk) or done here: the draw counts, the pass split's due time (a draw at which the pass
// would be split or cut goes the full way), the occlusion query's draw, the bind cache (g_bc: the next full draw must know what is bound).
// → 1: drawn; 0: not this way, and nothing was changed
typedef struct { uint32_t size, n_sets; xubo_set u[3]; uint32_t n_vb, indexed; struct { VkBuffer buf; VkDeviceSize off; uint32_t binding, pad; } vb[4];
                 VkBuffer ib; VkDeviceSize ib_off; uint32_t index_type, count, instances, first; int32_t vertex_offset; uint32_t first_instance; } xdraw_t;   // (the driver's struct tu_x_draw)
static void xdraw_call(VkCommandBuffer cb, const void *arg) { V.tu_x_draw(cb, arg); }
// DM_VK_XDRAW_PACK: only occupied slots cross the thread boundary. No
// references into producer memory or previous draws survive in this record.
// The Turnip ABI stays fixed. Only fields below the live counts are read.
static int g_xdraw_pack;
enum { XDRAW_TAIL = sizeof(xdraw_t) - offsetof(xdraw_t, ib) };
_Static_assert(offsetof(xdraw_t, u) == 8 && offsetof(xdraw_t, vb) - offsetof(xdraw_t, n_vb) == 8 &&
               offsetof(xubo_set, e) == 8 && sizeof(xubo_e) == 16 &&
               sizeof(xdraw_t) == 16 + XDRAW_TAIL + 3 * sizeof(xubo_set) + sizeof(((xdraw_t *)0)->vb),
               "packed draw must cover the driver ABI exactly");
static inline uint32_t xdraw_record_bytes(const xdraw_t *x, uint32_t header) {
    if (x->n_sets > 3 || x->n_vb > 4) return 0;
    uint32_t bytes = header + x->n_vb * sizeof x->vb[0];
    for (uint32_t i = 0; i < x->n_sets; ++i) {
        if (x->u[i].n > 16) return 0;
        bytes += offsetof(xubo_set, e) + x->u[i].n * sizeof(xubo_e);
    }
    return bytes;
}
static inline uint32_t xdraw_bytes(const xdraw_t *x) {
    return xdraw_record_bytes(x, 16 + XDRAW_TAIL);
}
static void xdraw_encode(void *dst, const void *arg) {
    const xdraw_t *x = arg;
    uint8_t *p = dst;
    memcpy(p, x, 8);
    memcpy(p + 8, (const uint8_t *)x + offsetof(xdraw_t, n_vb), 8);
    memcpy(p + 16, (const uint8_t *)x + offsetof(xdraw_t, ib), XDRAW_TAIL);
    p += 16 + XDRAW_TAIL;
    if (x->n_vb) {
        size_t n = x->n_vb * sizeof x->vb[0];
        memcpy(p, x->vb, n);
        p += n;
    }
    for (uint32_t i = 0; i < x->n_sets; ++i) {
        size_t n = offsetof(xubo_set, e) + x->u[i].n * sizeof(xubo_e);
        memcpy(p, &x->u[i], n);
        p += n;
    }
}
static inline void xdraw_decode(xdraw_t *x, const void *arg) {
    const uint8_t *p = arg;
    memcpy(x, p, 8);
    memcpy((uint8_t *)x + offsetof(xdraw_t, n_vb), p + 8, 8);
    memcpy((uint8_t *)x + offsetof(xdraw_t, ib), p + 16, XDRAW_TAIL);
    p += 16 + XDRAW_TAIL;
    if (x->n_vb) {
        size_t n = x->n_vb * sizeof x->vb[0];
        memcpy(x->vb, p, n);
        p += n;
    }
    for (uint32_t i = 0; i < x->n_sets; ++i) {
        memcpy(&x->u[i], p, offsetof(xubo_set, e));
        p += offsetof(xubo_set, e);
        size_t n = x->u[i].n * sizeof(xubo_e);
        memcpy(x->u[i].e, p, n);
        p += n;
    }
}
static void xdraw_packed_call(VkCommandBuffer cb, const void *arg) {
    xdraw_t x;
    xdraw_decode(&x, arg);
    V.tu_x_draw(cb, &x);
}
static int xdraw_verify(const xdraw_t *x) {
    uint8_t buf[sizeof *x];
    xdraw_t copy;
    xdraw_encode(buf, x);
    xdraw_decode(&copy, buf);
    if (memcmp(x, &copy, 8) || memcmp((const uint8_t *)x + offsetof(xdraw_t, n_vb), (const uint8_t *)&copy + offsetof(xdraw_t, n_vb), 8) ||
        memcmp((const uint8_t *)x + offsetof(xdraw_t, ib), (const uint8_t *)&copy + offsetof(xdraw_t, ib), XDRAW_TAIL) ||
        memcmp(x->vb, copy.vb, sizeof x->vb[0] * x->n_vb)) return 0;
    for (uint32_t i = 0; i < x->n_sets; i++)
        if (memcmp(&x->u[i], &copy.u[i], offsetof(xubo_set, e) + x->u[i].n * sizeof(xubo_e))) return 0;
    return 1;
}
static int xdraw_queue(VkCommandBuffer cb, const xdraw_t *x) {
    int vk_dq_pack_call(VkCommandBuffer, void (*)(VkCommandBuffer, const void *),
                        void (*)(void *, const void *), const void *, uint32_t);
    uint32_t n = xdraw_bytes(x);
    if (!n || n >= sizeof *x) return 0;
    if (g_xdraw_pack == 2) {
        static uint64_t draws, bytes, differences, sets, entries, vb;
        if (!xdraw_verify(x)) {
            VKLOG("[RED] xdraw pack mismatch %llu", (unsigned long long)++differences);
            return 0;
        }
        bytes += n; sets += x->n_sets; vb += x->n_vb;
        for (uint32_t i = 0; i < x->n_sets; i++) entries += x->u[i].n;
        if (!(++draws & 0x3ffff))
            VKLOG("xdraw pack %llu verified, %llu differences, %.1f of %zu bytes, %.2f sets, %.2f UBOs, %.2f VBs",
                  (unsigned long long)draws, (unsigned long long)differences, (double)bytes / draws, sizeof *x,
                  (double)sets / draws, (double)entries / draws, (double)vb / draws);
    }
    return vk_dq_pack_call(cb, xdraw_packed_call, xdraw_encode, x, n);
}
static int g_lane = -1;
static int g_lane_indirect;
typedef struct { VkBuffer args; VkDeviceSize offset; } indirect_args;
typedef struct { indirect_args args; const xdraw_t *draw; } indirect_source;
// Only the GPU uses indirect draw parameters. Keep the bindings, drop the
// direct parameters and pass the owned uniform entries straight to the driver.
typedef struct {
    indirect_args args;
    VkBuffer ib;
    VkDeviceSize ib_off;
    uint32_t index_type;
    uint16_t n_sets, n_vb;
} indirect_header;
_Static_assert(sizeof(indirect_header) % _Alignof(xubo_e) == 0 &&
               offsetof(xubo_set, e) % _Alignof(xubo_e) == 0, "aligned packed uniforms");
static void indirect_encode(void *dst, const void *arg) {
    const indirect_source *src = arg;
    const xdraw_t *x = src->draw;
    indirect_header h = {src->args, x->ib, x->ib_off, x->index_type, x->n_sets, x->n_vb};
    memcpy(dst, &h, sizeof h);
    uint8_t *p = (uint8_t *)dst + sizeof h;
    for (uint32_t i = 0; i < x->n_sets; ++i) {
        size_t n = offsetof(xubo_set, e) + x->u[i].n * sizeof(xubo_e);
        memcpy(p, &x->u[i], n);
        p += n;
    }
    if (x->n_vb) memcpy(p, x->vb, x->n_vb * sizeof x->vb[0]);
}
static void indirect_call(VkCommandBuffer cb, const void *arg) {
    void vk_dq_raw_vertex(VkCommandBuffer, uint32_t, VkBuffer, VkDeviceSize);
    void vk_dq_raw_indexed_indirect(VkCommandBuffer, VkBuffer, VkDeviceSize, VkIndexType, VkBuffer, VkDeviceSize);
    indirect_header h;
    memcpy(&h, arg, sizeof h);
    const uint8_t *p = (const uint8_t *)arg + sizeof h;
    for (uint32_t i = 0; i < h.n_sets; ++i) {
        uint32_t count;
        memcpy(&count, p + offsetof(xubo_set, n), sizeof count);
        xubo_call(cb, p);
        p += offsetof(xubo_set, e) + count * sizeof(xubo_e);
    }
    for (uint32_t i = 0; i < h.n_vb; ++i) {
        __typeof__(((xdraw_t *)0)->vb[0]) vb;
        memcpy(&vb, p, sizeof vb);
        vk_dq_raw_vertex(cb, vb.binding, vb.buf, vb.off);
        p += sizeof vb;
    }
    vk_dq_raw_indexed_indirect(cb, h.ib, h.ib_off, (VkIndexType)h.index_type, h.args.args, h.args.offset);
}
static void indirect_queue(VkCommandBuffer cb, const indirect_source *src) {
    int vk_dq_pack_call(VkCommandBuffer, void (*)(VkCommandBuffer, const void *),
                        void (*)(void *, const void *), const void *, uint32_t);
    // Same variable-length arrays, with an indirect-only header.
    uint32_t n = xdraw_record_bytes(src->draw, sizeof(indirect_header));
    if (!vk_dq_pack_call(cb, indirect_call, indirect_encode, src, n)) {
        void vk_dq_call(VkCommandBuffer, void (*)(VkCommandBuffer, const void *), const void *, uint32_t);
        _Alignas(xubo_e) uint8_t buf[sizeof(indirect_header) + sizeof(xdraw_t)];
        indirect_encode(buf, src);
        vk_dq_call(cb, indirect_call, buf, n);
    }
    static uint64_t draws;
    if (!(++draws & 0x3ffff)) VKLOG("indirect lane %llu draws", (unsigned long long)draws);
}
static int lane_quiet(void) {
    static uint64_t q_ep; static int q_env;
    if (q_ep != g_set_epoch) {
        q_ep = g_set_epoch;
        q_env = !dbg_draw() && !g_bis_on && g_bis_trace < 0 && !g_oi_vs && !g_oi_gs && !g_pd_draw_mode && !g_pd_state && !g_pd_journal &&
                pass_dump_fs_mode() != 1 && !g_ubolog_key && !g_light_diag_pending && g_x_tracepass < 0 && !g_x_nogs && !g_x_nskipvs &&
                !atomic_load_explicit(&g_x_nskipfs, memory_order_relaxed);
    }
    return q_env && !g_noatt_open && !g_mrt_active && !g_tf_on && !g_order_pending && !g_order_check && !g_tracing;
}
static int lane_draw(int prim, int indexed, uint32_t count, uint32_t instances, uint32_t first, int32_t base_vertex, uint32_t binst, uint64_t ibuf, int itype, uint64_t indirect) {
    void vk_dq_call(VkCommandBuffer, void (*)(VkCommandBuffer, const void *), const void *, uint32_t); uint32_t vk_pool_gen(void);
    if (g_lane < 0) { if (g_fd_mode < 0) fd_init(); const char *e = getenv("DM_VK_NATIVE_DRAW"); g_lane = V.tu_x_draw && g_fd_mode == 1 && !(e && *e == '0');
        const char *ind = getenv("DM_VK_INDIRECT_LANE");
        g_lane_indirect = !(ind && atoi(ind) == 0);
        const char *pack = getenv("DM_VK_XDRAW_PACK");
        g_xdraw_pack = pack ? atoi(pack) : 1;
        if (g_xdraw_pack != 1 && g_xdraw_pack != 2) g_xdraw_pack = 0;
        if (g_lane && g_xdraw_pack) VKLOG("DM_VK_XDRAW_PACK=%d", g_xdraw_pack);
        if (g_lane) VKLOG("draws that change only buffers go to the driver from their record (tu_x_draw; DM_VK_NATIVE_DRAW=0: through the full draw path)"); }
    if (indirect && (!g_lane_indirect || !indexed || !vk_dq_active() || g_indirect_touch ||
                     V.nat_on || g_nat_hint || g_fd.k.raster_discard || g_fd.tbl || g_fd.handle_table || g_fd.poolmask)) return 0;
    if (!g_lane || !g_fd.ok || prim == 7 || prim == DM_PRIM_MESH_TASKS || !lane_quiet()) return 0;
    uint32_t inst = instances ? instances : 1;
    if (count > (1u << 20) || inst > (1u << 16) || (indexed && itype != 1 && itype != 2)) return 0;   // (the unusual ones the full way logs or converts)
    // the draw at which the pass would be split or the command buffer cut (prepare_draw, DM_VK_PASS_SPLIT): the full way's
    if (pass_split_due((uint64_t)g_cb_draws + 1) && (!S.daspect || g_psplit_depth) && vk_cmd_parts_left() > 0) return 0;   // (no part left to begin: the full way would not split either, and every later draw of the frame would be refused here)
    uint32_t binst0 = g_draw_binst; g_draw_binst = binst;
    int same = fd_same(prim, indexed, 0); fd_storage_plan storage_plan;
    if (!same || (same == 2 && g_fast_storage != 1)) { g_draw_binst = binst0; return 0; }
    int occ_done = 0;   // (the occlusion query's draw is counted once, whichever way the draw goes)
    // the draw's packets as its recording thread wrote them (mtl_nat_draw): called as they are; no buffer is resolved and the driver makes no draw of its own
    // (stale: a pool was added, removed or given its buffer since the words were written, so a buffer address in them may be another buffer's now; the game
    // keeps its recordings across frames, and Donkey Kong Bananza's fur and foliage were drawn black from such words)
    int nat_stale = g_nat_hint && (g_nat_hint->gen != vk_pool_rm_gen() || g_nat_pend_stale || !nat_vals_ok(g_nat_hint) || !nat_bindings_ok(g_nat_hint) ||
                                   !nat_draw_ok(g_nat_hint, prim, indexed, itype, count, instances, first, base_vertex, binst, ibuf));
    int nat_ok = g_nat_hint && g_nat_prev && !nat_stale && g_nat_hint->nbinds + g_nat_pend_binds == g_nat_binds && !vk_ubd_pending() && !vk_dq_active();
    if (V.nat_on && !nat_ok) g_nat_why[!g_nat_hint ? 0 : nat_stale ? 4 : !g_nat_prev ? 1 : vk_ubd_pending() ? 2 : 3]++;
    if (nat_ok && same == 1 && !g_fd.tbl) {
        VkCommandBuffer ncb = vk_cmd(); vk_occ_draw(); occ_done = 1;
        if ((!g_nat_pend_n || (V.tu_x_words(ncb, g_nat_pend, g_nat_pend_n, 0, ~0u) & 1)) &&   // (the binds other recordings left, first; a C++ bool: its low byte)
            (V.tu_x_words(ncb, nat_hint_words(g_nat_hint), g_nat_hint->dwords, 1, g_nat_hint->init_at) & 1)) {
            for (uint32_t i = 0; i < g_fd.k.nbind; i++) { uint32_t bn = g_fd.k.bind[i].binding; if (bn < 16) { g_bc.vb[bn] = VK_NULL_HANDLE; g_bc.vo[bn] = 0; } }   // (what is bound there now is the packets': the next usual draw binds its own)
            g_bc.ib = VK_NULL_HANDLE; g_bc.it = (VkIndexType)-1;
            g_var_now = 0; g_cb_draws++; g_draw_i++; g_vkst.draws++; if (++g_pass_draws > g_vkst.max_pass_draws) g_vkst.max_pass_draws = g_pass_draws;
            g_lane_n++; g_nat_n++;
            return 1;
        }
        g_nat_refused++;   // (the program reads the driver's vertex parameters, or state waits: the driver's own draw below)
    }
    xdraw_t x; x.size = (uint32_t)sizeof x; x.n_vb = 0; x.indexed = (uint32_t)indexed; x.ib = VK_NULL_HANDLE; x.ib_off = 0; x.index_type = 0;
    uint32_t vg = vk_pool_gen() + 1;
    if (indexed) { uint32_t isz = itype == 1 ? 2 : 4;
        static struct { uint64_t lo, hi; uint32_t g; VkBuffer buf; VkDeviceSize boff; } lib;
        uint64_t iend = ibuf + (uint64_t)count * isz;
        if (lib.g == vg && ibuf >= lib.lo && iend <= lib.hi && iend >= ibuf) {
            x.ib = lib.buf; x.ib_off = ibuf - lib.lo + lib.boff;
        } else {
            vk_pool_tag = "index";
            vkpool_t *ip = vk_pool_peek(ibuf, 1); if (!ip || (iend > ip->hi && ip->hi < ip->end)) { g_draw_binst = binst0; return 0; }   // (outside the pools, or into the pool's next chunk: the full way reports or copies)
            // A backed peek already resolved this address. Keep lazy backing after the chunk check.
            if (ip->backed) { x.ib = ip->buf; x.ib_off = ibuf - ip->lo + ip->boff;
                lib.lo = ip->lo; lib.hi = ip->hi; lib.buf = ip->buf; lib.boff = ip->boff; lib.g = vg; }
            else if (!vk_buf_at(ibuf, 1, &x.ib, &x.ib_off)) { g_draw_binst = binst0; return 0; }
        }
        if (x.ib_off % isz) { g_draw_binst = binst0; return 0; }
        x.index_type = (uint32_t)(itype == 1 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32); }
    // the vertex buffers of the pipeline's bindings (binding 16, the zero buffer, stays as the full way bound it): only the ones that moved
    static struct { uint64_t a, n; uint32_t g, ok; VkBuffer buf; VkDeviceSize off; } lv[16];
    for (uint32_t i = 0; i < g_fd.k.nbind; i++) { uint32_t bn = g_fd.k.bind[i].binding; if (bn >= 16) continue;
        VkBuffer buf; VkDeviceSize off;
        if (lv[bn].ok && lv[bn].g == vg && lv[bn].a == S.vbuf[bn].address && lv[bn].n == (uint64_t)S.vbuf[bn].size) { buf = lv[bn].buf; off = lv[bn].off; }
        else { vk_pool_tag = "vertex"; if (!vk_buf_at(S.vbuf[bn].address, 1, &buf, &off)) { g_draw_binst = binst0; return 0; }
            lv[bn].a = S.vbuf[bn].address; lv[bn].n = (uint64_t)S.vbuf[bn].size; lv[bn].g = vg; lv[bn].buf = buf; lv[bn].off = off; lv[bn].ok = 1; }
        if (g_bc.vb[bn] == buf && g_bc.vo[bn] == off) continue;
        if (x.n_vb == 4) { g_draw_binst = binst0; return 0; }
        x.vb[x.n_vb].buf = buf; x.vb[x.n_vb].off = off; x.vb[x.n_vb].binding = bn; x.vb[x.n_vb].pad = 0; x.n_vb++; }
    indirect_source src;
    if (indirect) {
        // The GPU owns the arguments. Only resolve their backing, never fetch a count.
        src.draw = &x;
        if (!vk_buf_at(indirect, sizeof(VkDrawIndexedIndirectCommand), &src.args.args, &src.args.offset) ||
            (src.args.offset & 3) || g_fd.pool != vk_pool_gen()) { g_draw_binst = binst0; return 0; }
    }
    if (same == 2) { g_fstorage_attempted = 1; if (!fd_storage_plan_make(&storage_plan)) { g_draw_binst = binst0; return 0; } }
    // Resolve UBOs before admitting a table draw: lazy backing may change the
    // pool identity, and any such change must run canonical table preparation.
    int table_draw = g_fd.tbl != VK_NULL_HANDLE;
    int rebind_sets = same == 2 && storage_plan.lo >= 0;
    if (table_draw) {
        g_var_now = 0; x.n_sets = (uint32_t)xubo_sets_impl(0, x.u, !rebind_sets, 0);
        enum table_reuse_reason reason = fd_table_reuse_reason();
        if (reason != TFR_OK) { g_table_recheck++; g_table_refused[reason]++; g_draw_binst = binst0; return 0; }
    }
    // from here the draw is made
    VkCommandBuffer cb = vk_cmd();
    if (same == 2) { fd_storage_apply(cb, &storage_plan); if (rebind_sets) xubo_sent_invalidate(); }
    if (!table_draw) { g_var_now = 0; x.n_sets = (uint32_t)xubo_sets_impl(0, x.u, !rebind_sets, 1); }
    else xubo_sent_commit(0);
    for (uint32_t i = 0; i < x.n_vb; i++) { g_bc.vb[x.vb[i].binding] = x.vb[i].buf; g_bc.vo[x.vb[i].binding] = x.vb[i].off; }
    int reuse_index = indexed && g_bc.gen == g_cmd_gen && g_bc.ib == x.ib && g_bc.io == x.ib_off && g_bc.it == (VkIndexType)x.index_type;
    if (indexed) { g_bc.ib = x.ib; g_bc.io = x.ib_off; g_bc.it = (VkIndexType)x.index_type; }
    x.count = count; x.instances = inst; x.first = first; x.vertex_offset = base_vertex; x.first_instance = binst;
    g_cb_draws++; g_draw_i++; g_vkst.draws++; if (++g_pass_draws > g_vkst.max_pass_draws) g_vkst.max_pass_draws = g_pass_draws;
    if (!occ_done) vk_occ_draw();
    if (reuse_index) x.ib = VK_NULL_HANDLE;
    if (indirect) {
        indirect_queue(cb, &src);
    } else if (!g_xdraw_pack || !xdraw_queue(cb, &x))
        vk_dq_call(cb, xdraw_call, &x, (uint32_t)sizeof x);
    g_lane_n++; if (table_draw) g_table_native++;
    return 1;
}
static nvn_hmap g_cpipes = {.klen = 24};   // {shader, its integer-texel bindings}
static pthread_mutex_t g_cpipe_mu = PTHREAD_MUTEX_INITIALIZER;   // the replay thread and compute_warm
static VkPipelineLayout fw_layout(VkDescriptorSetLayout dsl) {   // a firmware mesh kernel's layout: its set and the firmware's constants c0-c3 as 64 bytes of push constants
    static nvn_hmap cache = {.klen = sizeof(VkDescriptorSetLayout)}; static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&mu); VkPipelineLayout pl = nvn_hm_get(&cache, &dsl);
    if (!pl) { VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 64}; VkPipelineLayoutCreateInfo ci = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &dsl, 1, &pr};
        if (vkCreatePipelineLayout(V.dev, &ci, NULL, &pl)) pl = VK_NULL_HANDLE; else nvn_hm_put(&cache, &dsl, pl); }
    pthread_mutex_unlock(&mu); return pl;
}
static VkPipeline compute_build_f(vkshader_t *cs, uint64_t um, uint64_t im, VkPipelineCreateFlags flags, VkResult *res);
static VkPipeline compute_build(vkshader_t *cs, uint64_t um, uint64_t im) { return compute_build_f(cs, um, im, 0, NULL); }   // (VkPipeline)1 when it fails
// flags VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT: the compute fill's look-up (VK_PIPELINE_COMPILE_REQUIRED in *res when the cache does not have it)
static VkPipeline compute_build_f(vkshader_t *cs, uint64_t um, uint64_t im, VkPipelineCreateFlags flags, VkResult *res) {
    VkDescriptorSetLayout dsl[VK_NSETS] = {cs->dsl}; VkPipeline p;
    int bs = build_begin();   // (the crash dump's note: build_pipeline)
    if (bs >= 0) { snprintf(g_build[bs].what, sizeof g_build[bs].what, "compute pipeline, shader %016llx, integer-texel views %#llx/%#llx", (unsigned long long)cs->key, (unsigned long long)um, (unsigned long long)im); g_build[bs].phase = 1; }
    // DM_VK_SPV_ALT=1 in env.txt (with DM_VK_SPV_DIR): compute shaders take the alternative code too, from the start (compute_warm builds them all then, and they are kept)
    static int alt = -1; if (alt < 0) { const char *e = getenv("DM_VK_SPV_ALT"); alt = e && atoi(e); }
    VkPipelineLayout cl = cs->fwmesh ? fw_layout(cs->dsl) : __atomic_load_n(&cs->comp_layout, __ATOMIC_ACQUIRE);
    if (!cl) { cl = vk_pipeline_layout(dsl, 1); __atomic_store_n(&cs->comp_layout, cl, __ATOMIC_RELEASE); }
    VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, NULL, flags, {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, vk_sg_pin(VK_SHADER_STAGE_COMPUTE_BIT, cs->local), 0, VK_SHADER_STAGE_COMPUTE_BIT, vk_shader_module(cs, um, im, alt && !um && !im ? 1u << 31 : 0, 0), cs->fwmesh ? "dm_fwmesh" : "main", NULL}, cl, VK_NULL_HANDLE, -1};   // (pNext: DM_VK_SUBGROUP_PIN)
    // DM_VK_X_MISS_KEY=<key>:<n> (start-up, a test switch): that compute shader's pipelines carry a specialization constant no shader declares (ID 0x7fff0000 = n),
    // so the pipeline cache has none of them for a new n: a pipeline missed in play on purpose (the cache-save and compute-fill test); the code compiled is the same
    static uint64_t xmk; static uint32_t xms; static int xmo = -1; if (xmo < 0) { const char *e = getenv("DM_VK_X_MISS_KEY"); xmo = 0; if (e && *e) { char *c; xmk = strtoull(e, &c, 16); xms = *c == ':' ? (uint32_t)strtoul(c + 1, NULL, 10) : 1; xmo = xmk != 0; } }
    static const VkSpecializationMapEntry xme = {0x7fff0000u, 0, 4}; VkSpecializationInfo xsi = {1, &xme, 4, &xms};
    if (xmo && cs->key == xmk && !ci.stage.pSpecializationInfo) ci.stage.pSpecializationInfo = &xsi;
    VkPipelineCreationFeedback fb = {0}; VkPipelineCreationFeedbackCreateInfo fci = {VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO, ci.pNext, &fb, 0, NULL};
    if (V.props.apiVersion >= VK_API_VERSION_1_3) ci.pNext = &fci;
    if (bs >= 0) g_build[bs].phase = 2;
    uint64_t tcb = tick(); VkResult r = vkCreateComputePipelines(V.dev, V.pcache, 1, &ci, NULL, &p); build_end(bs); tcb = tick() - tcb;
    if (res) *res = r;
    if (flags) return r ? (VkPipeline)1 : p;   // (the fill's look-up: a hit changes nothing in the cache; VK_PIPELINE_COMPILE_REQUIRED: not there, nothing made)
    int cache_hit = !r && (fb.flags & VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT) && (fb.flags & VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT);
    if (!r && !cache_hit) vk_pipeline_cache_changed();
    if (!cache_hit && tcb > 15000000ull) { char tw[24] = ""; pthread_getname_np(pthread_self(), tw, sizeof tw);   // a compile where the replay waited: saved soon (DM_VK_PCACHE_MISS_SAVE)
        if (!strcmp(tw, "nvn replay") || !strcmp(tw, "vk missed build")) vk_pipeline_cache_save_after_miss(); }
    { static _Atomic int nl; char tn[24] = ""; if (tcb > 15000000ull && atomic_fetch_add(&nl, 1) < 200) { pthread_getname_np(pthread_self(), tn, sizeof tn);
          VKLOG("%scompute pipeline %016llx (integer-texel views %#llx/%#llx, %u bytes of SPIR-V, stage %d) %s in %.0f ms on thread '%s'", (cache_hit || (strcmp(tn, "nvn replay") && strcmp(tn, "vk missed build"))) ? "" : "[RED] MISSED (not made ahead; the replay waited): ", (unsigned long long)cs->key, (unsigned long long)um, (unsigned long long)im, cs->nspv * 4, cs->stage, cache_hit ? "cache-hit (waited)" : "built", tcb / 1e6, tn); } }
    if (V.has_pstats && !r) VKLOG("pstats %p is compute shader %016llx, local %ux%ux%u", (void *)p, (unsigned long long)cs->key, cs->local[0], cs->local[1], cs->local[2]);
    if (r) { LOG("[RED] [vk] compute pipeline failed (%d): %016llx, local %ux%ux%u, %u bytes of SPIR-V", r, (unsigned long long)cs->key, cs->local[0], cs->local[1], cs->local[2], cs->nspv * 4); p = (VkPipeline)1; }
    return p;
}
// Compute pipelines made ahead. One depends only on its shader (and integer-texel variants, rare), and building one costs Adreno 45-105 ms: Super Mario Odyssey's
// particle emitters run on compute shaders (EffectPtcl), and the first cap throw at a breakable object built one on the replay thread (a 65 ms frame), the first scenes
// several. A game has few (Odyssey 41), so at the first submission a background thread builds every compute shader in the bundle with no integer-texel variant (up to a cap, below)
static int upscaler_kernel(uint64_t key); static int skip_listed(uint64_t key);
// The compute shaders made ahead (compute_warm, the warm-up's list): keys into keys (at most max); *late_from: where the upscaler network's start (made last). -1 when
// the bundle has more than the cap (none are made ahead).
// A bundle with many compute shaders is left to the replay: Monster Hunter Rise's (4096 or more) held ~550 MB more from the title on, and a Retroid Pocket 5
// (Adreno 650, 8 GB) ran out of GPU memory loading the first area (vkAllocateMemory -2 at a 4 MB pool). DM_VK_COMPUTE_WARM_MAX (start-up, default 256): the most made ahead.
// Shaders named in DM_VK_SKIP_CS are never built or run: not made here either. The upscaler network's (DM_VK_UPSCALER_CS) are replaced by a scale for every
// dispatch that fits the contract, and they are the slowest compiles of all (Bananza's 21: 25-37 s each on a desktop CPU, the offline harness 2026-11-20): last
// The compute shaders met in play (DM_ROOT/vk_compute_met.txt, a hex key a line, appended at each one's first plain build on the replay): a bundle over the cap
// (Ocarina of Time: 4,096 or more) has none made ahead, and each one met for the first time after a new pipeline cache compiled on the replay thread (190-680 ms,
// Odin 3, 2026-11-28). The warm-up makes those met before (at most the cap), into the cache; DM_VK_COMPUTE_MET_AHEAD=1 (start-up) has every start make them too
static nvn_hmap g_cmet = {.klen = 8}; static pthread_mutex_t g_cmet_mu = PTHREAD_MUTEX_INITIALIZER; static int g_cmet_loaded;
static void cmet_path(char *p, size_t n) { const char *r = getenv("DM_ROOT"); snprintf(p, n, "%s/vk_compute_met.txt", r ? r : "."); }
static int cmet_load(uint64_t *out, int max) {   // g_cmet_mu held: the list into the set (once), and up to max of its keys into out
    char p[1100]; cmet_path(p, sizeof p); FILE *f = fopen(p, "r"); int n = 0; char l[64];
    while (f && fgets(l, sizeof l, f)) { uint64_t k = strtoull(l, NULL, 16); if (!k) continue; if (!g_cmet_loaded) nvn_hm_put(&g_cmet, &k, (void *)1); if (out && n < max) out[n++] = k; }
    if (f) fclose(f); g_cmet_loaded = 1; return n;
}
static void compute_met_note_st(uint64_t key, int st) {
    if (!getenv("DM_ROOT")) return;
    pthread_mutex_lock(&g_cmet_mu); if (!g_cmet_loaded) cmet_load(NULL, 0);
    if (!nvn_hm_get(&g_cmet, &key)) { nvn_hm_put(&g_cmet, &key, (void *)1); char p[1100]; cmet_path(p, sizeof p); FILE *f = fopen(p, "a"); if (f) { if (st == 5) fprintf(f, "%016llx\n", (unsigned long long)key); else fprintf(f, "%016llx %d\n", (unsigned long long)key, st); fclose(f); } }
    pthread_mutex_unlock(&g_cmet_mu);
}
static void compute_met_note(uint64_t key) { compute_met_note_st(key, 5); }
// The compute fill (DM_VK_COMPUTE_FILL, start-up, default on; 0 = off): once per bundle and driver, a background thread on the slow cores builds every compute pipeline the
// game is known to use into the pipeline cache and lets it go again (nothing is held): the compute shaders of the profile's prewarm seed list (DM_ROOT/pso_manifest.tsv,
// C rows: 324, recorded in play on the Mac), those met in play (vk_compute_met.txt) and every task and mesh kernel of the bundle. A bundle over DM_VK_COMPUTE_WARM_MAX
// has none made by the warm-up, and a bundle change (Ocarina of Time's round-2 repacking of 87 kernels, 2026-11-28) left them all to be compiled at their first
// dispatch on the replay thread: James's first plant cut built kernels of 400-610 KB of SPIR-V there, 3 s of stalls in three frames (2026-11-29). DM_ROOT/vk_compute_fill.done
// holds what it was done for (the list's keys with their SPIR-V sizes, and the driver's cache UUID): a changed bundle or driver fills again
// The safety net (DM_VK_MISS_WORKER, start-up, default on): a compute pipeline the replay needs and nothing made ahead is built on a worker thread named "vk missed build",
// at the replay's priority, and logged [RED] MISSED (compute_build's line) and added to the met list, so the next fill and warm-up make it. The replay waits for it all the
// same: its dispatch cannot run without the pipeline, and leaving the dispatch out would change the picture. What removes the stall is the fill (compute_fill_main)
typedef struct { vkshader_t *cs; uint64_t um, im; VkPipeline p; } miss_job;
static void *miss_main(void *a) { miss_job *j = a; pthread_setname_np(pthread_self(), "vk missed build"); j->p = compute_build(j->cs, j->um, j->im); return NULL; }
static VkPipeline compute_build_missed(vkshader_t *cs, uint64_t um, uint64_t im) {
    static int on = -1; if (on < 0) { const char *e = getenv("DM_VK_MISS_WORKER"); on = !(e && *e == '0'); }
    if (!on) return compute_build(cs, um, im);
    miss_job j = {cs, um, im, (VkPipeline)1}; pthread_t t;
    if (pthread_create(&t, NULL, miss_main, &j)) return compute_build(cs, um, im);
    pthread_join(t, NULL); return j.p;
}
uint32_t vk_bundle_n(void); int vk_bundle_at(uint32_t i, uint64_t *key, int *stage); uint32_t vk_bundle_spv_bytes(uint32_t i);
static struct { uint64_t *ks; int *st; int n; _Atomic int next, made, slow, failed, cached; int probe; char doing[1100]; pthread_mutex_t mu; } g_cf = {.mu = PTHREAD_MUTEX_INITIALIZER};
static void *compute_fill_worker(void *a) {
    (void)a; pthread_setname_np(pthread_self(), "vk compute fill"); warm_to_bg((int)gettid()); setpriority(PRIO_PROCESS, 0, 19);   // (the lowest priority: James felt a jump hitch while two fill threads ran during play)
    for (;;) { int i = atomic_fetch_add(&g_cf.next, 1); if (i >= g_cf.n) break;
        uint64_t ck[3] = {g_cf.ks[i], 0, 0}; pthread_mutex_lock(&g_cpipe_mu); int have_p = nvn_hm_get(&g_cpipes, ck) != NULL; pthread_mutex_unlock(&g_cpipe_mu);
        if (have_p) continue;
        int had = 0; vkshader_t *s = vk_shader_warm_get(g_cf.ks[i], g_cf.st[i], &had); if (!s) { atomic_fetch_add(&g_cf.failed, 1); continue; }
        // A firmware mesh form (entry point dm_fwmesh, no main; shader_meshwrap fw_key) is no compute kernel of its own: built as one with entry "main", spirv_to_nir
        // failed and the driver crashed in nir_opt_access (Ocarina of Time 6c66bbc8e158f578; every fresh or mismatched pipeline cache re-ran the fill and crashed at
        // the title, 2026-12-03). Left out; the firmware path (DM_VK_MESH_FW, off by default) builds its own when it draws
        if (s->spv && !s->fwmesh && spv_entry_named(s->spv, s->nspv, "dm_fwmesh") && !spv_entry_named(s->spv, s->nspv, "main")) {
            static _Atomic int nfw; if (atomic_fetch_add(&nfw, 1) < 4) VKLOG("compute fill: %016llx is a firmware mesh form (entry dm_fwmesh): left out", (unsigned long long)g_cf.ks[i]);
            if (!had) vk_shader_warm_drop(s); continue; }
        if (g_cf.probe) { VkResult pr = VK_SUCCESS; VkPipeline pq = compute_build_f(s, 0, 0, VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT, &pr);   // (in the cache already: nothing to compile)
            if (pr == VK_SUCCESS && pq != (void *)1) { vkDestroyPipeline(V.dev, pq, NULL); atomic_fetch_add(&g_cf.cached, 1); if (!had) vk_shader_warm_drop(s); continue; } }
        pthread_mutex_lock(&g_cf.mu); { FILE *d = fopen(g_cf.doing, "w"); if (d) { fprintf(d, "%016llx\n", (unsigned long long)g_cf.ks[i]); fclose(d); } }   // (the crash journal; one build at a time)
        uint64_t tb = tick(); VkPipeline pp = compute_build(s, 0, 0); tb = tick() - tb;
        remove(g_cf.doing); pthread_mutex_unlock(&g_cf.mu);
        if (pp != (void *)1) { vkDestroyPipeline(V.dev, pp, NULL); atomic_fetch_add(&g_cf.made, 1); if (tb > 50000000ull) atomic_fetch_add(&g_cf.slow, 1); } else atomic_fetch_add(&g_cf.failed, 1);
        if (!had) vk_shader_warm_drop(s);
    }
    return NULL;
}
// (2026-11-29: every compute kernel of the bundle, the mesh emulation's task and mesh kernels among them (stage 5 here): James's first sword swing after the list-only fill
// still built 6047f2272ce9c4f0, 562 KB of SPIR-V, 477 ms on the replay. The listed ones first, then the rest smallest first; their binaries are about 21 KB each in the cache)
static uint64_t g_cf_spv_sort_dummy;
static int cf_cmp(const void *x, const void *y) { const uint64_t *a = x, *b = y; return a[1] < b[1] ? -1 : a[1] > b[1]; }
static void *compute_fill_main(void *a) {
    (void)a; pthread_setname_np(pthread_self(), "vk compute fill"); warm_to_bg((int)gettid()); (void)g_cf_spv_sort_dummy;
    const char *root = getenv("DM_ROOT"); if (!root) return NULL;
    uint32_t nb = vk_bundle_n(); if (!nb) return NULL;
    nvn_hmap want = {.klen = 8}; char p[1100], l[256]; int nman = 0, nmet = 0;
    snprintf(p, sizeof p, "%s/pso_manifest.tsv", root); FILE *f = fopen(p, "r");
    static char ml[8192];
    while (f && fgets(ml, sizeof ml, f)) {
        if (ml[0] == 'C' && ml[1] == '\t') { uint64_t k = strtoull(ml + 2, NULL, 16); if (k && !nvn_hm_get(&want, &k)) { nvn_hm_put(&want, &k, (void *)1); nman++; } }
        else if (ml[0] == 'S' && ml[1] == '\t') { char *t = ml + 2, *q = strchr(t, '\t'); if (q && (!strncmp(q + 1, "compute", 7) || q[1] == '5')) { uint64_t k = strtoull(t, NULL, 16); if (k && !nvn_hm_get(&want, &k)) { nvn_hm_put(&want, &k, (void *)1); nman++; } } }
        else if (ml[0] == 'M' && ml[1] == '\t') {   // M <task key_b or -> <pso key: the mesh shader key as hex-encoded text, first>
            char *t = ml + 2; uint64_t k = strtoull(t, NULL, 16); if (k && !nvn_hm_get(&want, &k)) { nvn_hm_put(&want, &k, (void *)1); nman++; }
            char *q = strchr(t, '\t'); if (q && strlen(q + 1) >= 32) { char key[17]; for (int i = 0; i < 16; i++) { char hx[3] = {q[1 + 2 * i], q[2 + 2 * i], 0}; key[i] = (char)strtol(hx, NULL, 16); } key[16] = 0;
                uint64_t mk = strtoull(key, NULL, 16); if (mk && !nvn_hm_get(&want, &mk)) { nvn_hm_put(&want, &mk, (void *)1); nman++; } } } }
    if (f) fclose(f);
    cmet_path(p, sizeof p); f = fopen(p, "r");
    while (f && fgets(l, sizeof l, f)) { uint64_t k = strtoull(l, NULL, 16); if (k && !nvn_hm_get(&want, &k)) { nvn_hm_put(&want, &k, (void *)1); nmet++; } }
    if (f) fclose(f);
    // The crash journal: DM_ROOT/vk_compute_fill.doing holds the kernel being built; found at a start, the last process ended while building it, and the kernel gets a line
    // in vk_compute_fill.skip. A kernel is left out only from its second line on: one end during a build is not the driver's doing as a rule. The two kernels first blamed
    // (2026-11-29, 3fe6b091bb8c40ce and 96c3b20ba3b2f4af, "spirv_to_nir failed") are valid SPIR-V (spirv-val) and build on the Odin's driver (10.5 s and 940 MB peak for
    // 3fe6b091, an agl NDSR upscaler-network variant; 21 ms for 96c3b20b); that process ended while the whole-bundle fill ran at 8.6 GB, not in the driver
    nvn_hmap cskip = {.klen = 8}; char dp[1100], sp[1100]; snprintf(dp, sizeof dp, "%s/vk_compute_fill.doing", root); snprintf(sp, sizeof sp, "%s/vk_compute_fill.skip", root);
    { FILE *d = fopen(dp, "r"); if (d) { char kl[64] = ""; if (fgets(kl, sizeof kl, d)) { uint64_t k = strtoull(kl, NULL, 16); if (k) { FILE *o = fopen(sp, "a"); if (o) { fprintf(o, "%016llx\n", (unsigned long long)k); fclose(o); }
              VKLOG("[RED] compute fill: the last process ended while building %016llx (vk_compute_fill.skip; left out from its second time)", (unsigned long long)k); } } fclose(d); remove(dp); } }
    { nvn_hmap once = {.klen = 8}; FILE *k2 = fopen(sp, "r"); char kl[64];
      while (k2 && fgets(kl, sizeof kl, k2)) { uint64_t k = strtoull(kl, NULL, 16); if (!k) continue; if (nvn_hm_get(&once, &k)) nvn_hm_put(&cskip, &k, (void *)1); else nvn_hm_put(&once, &k, (void *)1); }
      if (k2) fclose(k2); }
    snprintf(g_cf.doing, sizeof g_cf.doing, "%s", dp);
    uint64_t (*ord)[3] = calloc(nb, sizeof *ord); int n = 0; if (!ord) return NULL;   // key, order (listed first, then by SPIR-V size), stage
    uint64_t h = 0xcbf29ce484222325ull; for (int i = 0; i < VK_UUID_SIZE; i++) h = (h ^ V.props.pipelineCacheUUID[i]) * 0x100000001b3ull;
    for (uint32_t i = 0; i < nb; i++) { uint64_t key; int st; if (!vk_bundle_at(i, &key, &st) || (st != 5 && st != 6 && st != 7)) continue;
        if (skip_listed(key) || upscaler_kernel(key) || !nvn_hm_get(&want, &key) || nvn_hm_get(&cskip, &key)) continue;   // (the listed ones only: stages 6 and 7 are the mesh emulation's task and mesh kernels, named by the manifest's M rows and the met list; the whole set of them crashed the driver, spirv_to_nir failed on 96c3b20ba3b2f4af, 2026-11-29)   // (the listed ones only: the whole bundle crashed the driver at 3fe6b091bb8c40ce and grew the cache by 110 MB for 200 kernels, 2026-11-29)
        uint32_t sz = vk_bundle_spv_bytes(i); ord[n][0] = key; ord[n][1] = (nvn_hm_get(&want, &key) ? 0 : 1ull << 40) | sz; ord[n][2] = (uint64_t)st; n++;
        h = (h ^ key ^ (uint64_t)st << 56) * 0x100000001b3ull; h = (h ^ sz) * 0x100000001b3ull; }
    qsort(ord, (size_t)n, sizeof *ord, cf_cmp);
    char done[1100], have[64] = "", want_s[64]; snprintf(done, sizeof done, "%s/vk_compute_fill.done", root); snprintf(want_s, sizeof want_s, "v5 %d %016llx", n, (unsigned long long)h);
    f = fopen(done, "r"); if (f) { if (!fgets(have, sizeof have, f)) have[0] = 0; fclose(f); } have[strcspn(have, "\n")] = 0;
    // Done before for this list, bundle and driver: each kernel is still looked up in the pipeline cache (a look-up that may not compile), and those it does not have are
    // made. The cache is not tied to the marker: Ocarina of Time's was put back to an older copy on 2026-11-29, and the kernels the fill had made since were then missed
    // in play every session, the same ones again (a sword swing's 60-80 ms). DM_VK_COMPUTE_FILL_VERIFY=0 (start-up): skipped when done before, as before
    if (!strcmp(have, want_s)) { const char *ve = getenv("DM_VK_COMPUTE_FILL_VERIFY");
        if (ve && *ve == '0') { VKLOG("compute fill: done before for this bundle and driver (%d pipelines)", n); free(ord); return NULL; }
        g_cf.probe = 1; VKLOG("compute fill: done before for this bundle and driver (%d pipelines): each looked up in the pipeline cache, the missing ones made", n); }
    g_cf.ks = calloc((size_t)n, 8); g_cf.st = calloc((size_t)n, sizeof(int)); for (int i = 0; i < n; i++) { g_cf.ks[i] = ord[i][0]; g_cf.st[i] = (int)ord[i][2]; } g_cf.n = n; free(ord);
    const char *te = getenv("DM_VK_COMPUTE_FILL_THREADS"); int nt = te ? atoi(te) : 1; if (nt < 1) nt = 1; if (nt > 4) nt = 4;
    VKLOG("compute fill: %d kernels (every task and mesh kernel of the bundle, and the compute shaders of the prewarm seed list's %d and the %d met in play) into the pipeline cache on %d background thread(s)", n, nman, nmet, nt);
    uint64_t t0 = tick(); pthread_t th[4]; for (int i = 1; i < nt; i++) pthread_create(&th[i], NULL, compute_fill_worker, NULL);
    compute_fill_worker(NULL); for (int i = 1; i < nt; i++) pthread_join(th[i], NULL);
    f = fopen(done, "w"); if (f) { fprintf(f, "%s\n", want_s); fclose(f); }
    void vk_pipeline_cache_save(void); vk_pipeline_cache_save();
    VKLOG("compute fill: %d made (%d of them compiles over 50 ms), %d in the cache already, %d could not be, in %.0f s", atomic_load(&g_cf.made), atomic_load(&g_cf.slow), atomic_load(&g_cf.cached), atomic_load(&g_cf.failed), (tick() - t0) / 1e9);
    return NULL;
}
void vk_compute_fill_poll(void) {   // once a present: the fill starts at present 600 (the title), outside any warm-up
    static int started; if (started || g_tex_frame < 600) return; started = 1;
    const char *e = getenv("DM_VK_COMPUTE_FILL"); if (e && *e == '0') return;
    pthread_t t; pthread_attr_t a; pthread_attr_init(&a); pthread_attr_setdetachstate(&a, PTHREAD_CREATE_DETACHED); pthread_create(&t, &a, compute_fill_main, NULL); pthread_attr_destroy(&a);
}
static int compute_warm_keys(uint64_t *keys, int max, int *late_from) {
    int vk_shader_keys(uint32_t stage, uint64_t *out, int max); static uint64_t all[4096]; int n = vk_shader_keys(5, all, 4096);
    { const char *e = getenv("DM_VK_COMPUTE_WARM_MAX"); int cap = e ? atoi(e) : 256; if (cap > max) cap = max;
      const char *ma = getenv("DM_VK_COMPUTE_MET_AHEAD");
      if (n > cap && (g_cw_warmup || (ma && atoi(ma)))) {   // the ones met in play that the bundle has, not skipped
          static uint64_t met[4096]; pthread_mutex_lock(&g_cmet_mu); int nm = cmet_load(met, 4096); pthread_mutex_unlock(&g_cmet_mu);
          // all[] is only a prefix for a large bundle. Check each recorded key
          // against the complete index, including its stage (the log also has mesh/task keys).
          int vk_shader_stage(uint64_t key);
          int mlim = g_cw_warmup ? max : cap, m = 0;
          for (int i = 0; i < nm && m < mlim; i++)
              if (vk_shader_stage(met[i]) == 5 && !skip_listed(met[i]) && !upscaler_kernel(met[i])) keys[m++] = met[i];
          VKLOG("compute pipelines made ahead: %d met in play (of %d listed; the bundle has %d%s compute shaders, over DM_VK_COMPUTE_WARM_MAX %d)", m, nm, n, n == 4096 ? " or more" : "", cap);
          *late_from = m; return m; }
      if (n > cap) { VKLOG("compute pipelines made ahead: none, the bundle has %d%s compute shaders (more than %d, DM_VK_COMPUTE_WARM_MAX)", n, n == 4096 ? " or more" : "", cap); *late_from = 0; return -1; } }
    int m = 0, nskip = 0; for (int i = 0; i < n; i++) { if (skip_listed(all[i])) nskip++; else keys[m++] = all[i]; }
    int j = m; for (int i = 0; i < j; i++) if (upscaler_kernel(keys[i])) { uint64_t t = keys[i]; keys[i] = keys[--j]; keys[j] = t; i--; }
    if (nskip || j < m) VKLOG("compute pipelines made ahead: %d left out (DM_VK_SKIP_CS), %d of the upscaler network made last", nskip, m - j);
    *late_from = j; return m;
}
static int compute_warm_stage(uint64_t key, int stage) {   // 1 made or cached/skipped fwmesh (stage 6 task / stage 7 mesh into V.pcache, dropped after so RAM stays flat)
    uint64_t ck[3] = {key, 0, 0};
    pthread_mutex_lock(&g_cpipe_mu); int have = nvn_hm_get(&g_cpipes, ck) != NULL; pthread_mutex_unlock(&g_cpipe_mu);
    if (have) return 1;
    int had = 0; vkshader_t *cs = vk_shader_warm_get(key, stage, &had);
    if (!cs) { t_warm_why = "the task/mesh compute shader did not load"; return 0; }
    if (cs->spv && !cs->fwmesh && spv_entry_named(cs->spv, cs->nspv, "dm_fwmesh") && !spv_entry_named(cs->spv, cs->nspv, "main")) {
        if (!had) vk_shader_warm_drop(cs); return 1; }
    VkResult pr = VK_SUCCESS;
    VkPipeline pq = compute_build_f(cs, 0, 0, VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT, &pr);
    if (pr == VK_SUCCESS && pq != (void *)1) { vkDestroyPipeline(V.dev, pq, NULL); if (!had) vk_shader_warm_drop(cs); return 1; }
    VkPipeline p = compute_build(cs, 0, 0);
    if (p != (void *)1) vkDestroyPipeline(V.dev, p, NULL);
    if (!had) vk_shader_warm_drop(cs);
    return p != (void *)1;
}
static int compute_warm_one(uint64_t key) {   // 1 made (or there already)
    uint64_t ck[3] = {key, 0, 0};
    pthread_mutex_lock(&g_cpipe_mu); int have = nvn_hm_get(&g_cpipes, ck) != NULL; pthread_mutex_unlock(&g_cpipe_mu);
    vkshader_t *cs = have ? NULL : vk_shader(key, 5); if (!cs) { if (!have) t_warm_why = "the compute shader did not load"; return have; }
    VkPipeline p = compute_build(cs, 0, 0);
    pthread_mutex_lock(&g_cpipe_mu); if (!nvn_hm_get(&g_cpipes, ck)) nvn_hm_put(&g_cpipes, ck, p); else if (p != (void *)1) vkDestroyPipeline(V.dev, p, NULL); pthread_mutex_unlock(&g_cpipe_mu);
    return p != (void *)1;
}
// The ordinary background worker puts replacement upscalers last. Avoid
// compiling unused alternatives during play, but keep any plain fallback
// previously built by replay. Explicit cache preparation and dispatch are
// unchanged. A first native fallback may still have to compile on demand.
static int compute_warm_filter_upscalers(uint64_t *keys, int n, int late) {
    if (late < 0 || late >= n) return n;
    const char *defer = getenv("DM_VK_DEFER_UPSCALER_WARM");
    if (!defer || atoi(defer) != 1) return n;
    const char *native = getenv("DM_VK_UPSCALER_NATIVE");
    if (native && atoi(native)) return n;

    int keep = late;
    pthread_mutex_lock(&g_cmet_mu);
    if (!g_cmet_loaded) cmet_load(NULL, 0);
    for (int i = late; i < n; i++)
        if (nvn_hm_get(&g_cmet, &keys[i])) keys[keep++] = keys[i];
    pthread_mutex_unlock(&g_cmet_mu);
    VKLOG("compute warm: deferred %d replacement upscalers, retained %d recorded fallbacks", n - keep, keep - late);
    return keep;
}
static void *compute_warm(void *arg) {
    (void)arg; pthread_setname_np(pthread_self(), "vk compute warm"); setpriority(PRIO_PROCESS, 0, 10);
    if (g_warm_cs) { VKLOG("compute pipelines made ahead: by the warm-up"); return NULL; }   // (its list has them, in its order)
    static uint64_t keys[4096]; int late = 0, n = compute_warm_keys(keys, 4096, &late), made = 0; uint64_t t0 = tick();
    n = compute_warm_filter_upscalers(keys, n, late);
    for (int i = 0; i < n; i++) made += compute_warm_one(keys[i]);
    if (n >= 0) VKLOG("compute pipelines made ahead: %d of %d compute shaders in %.0f ms", made, n, (tick() - t0) / 1e6);
    return NULL;
}
static void compute_warm_start(void) {
    if (getenv("DM_VK_NOPREWARM")) return;
    pthread_t t; pthread_attr_t a; pthread_attr_init(&a); pthread_attr_setdetachstate(&a, PTHREAD_CREATE_DETACHED); pthread_create(&t, &a, compute_warm, NULL); pthread_attr_destroy(&a);
}
// ---- a game's spatial upscaler replaced by a bilinear scale (DM_VK_UPSCALER_CS, profile-selected shader keys).
// Bananza's agl NDSR has 24 alternative compute shaders for one dispatch, each sampling texture slot 0 and writing image slot 1,
// with read-only weights in storage slot 2. It has no history texture. Keep any dispatch outside that binding contract.
// The existing colour approximation stays: variants that write encoded colour still need an explicit conversion (open).
static uint64_t g_ups_keys[64]; static uint8_t g_ups_noted[64]; static int g_ups_n = -1;
static int upscaler_kernel(uint64_t key) {
    if (g_ups_n < 0) { g_ups_n = 0; const char *e = getenv("DM_VK_UPSCALER_CS");
        for (const char *q = e; q && *q && g_ups_n < 64; ) { char *end; uint64_t k = strtoull(q, &end, 16); if (end == q) break; g_ups_keys[g_ups_n++] = k; q = *end == ',' ? end + 1 : end; }
        if (g_ups_n) VKLOG("upscaler network: %d shader variants named (DM_VK_UPSCALER_CS); compatible dispatches use bilinear scaling", g_ups_n); }
    for (int i = 0; i < g_ups_n; i++) if (g_ups_keys[i] == key) return 1;
    return 0;
}
static int upscaler_note(uint64_t key, uint8_t bit) {   // one successful binding trace and one refusal per named shader, not per frame
    for (int i = 0; i < g_ups_n; i++) if (g_ups_keys[i] == key) {
        int first = !(g_ups_noted[i] & bit); g_ups_noted[i] |= bit; return first;
    }
    return 0;
}
static int upscaler_contract(const vkshader_t *cs) {
    int sampled = 0, output = 0;
    for (int i = 0; i < cs->nbind; i++) { const dmsv_bind *b = &cs->b[i];
        switch (b->kind) {
        case RK_TEX:
            if (sampled++ || b->reg != 0 || b->desc != RD_SAMPLED || b->dim != 1 || b->flags || b->count != 1) return 0;
            break;
        case RK_IMG:
            if (output++ || b->reg != 1 || b->desc != RD_STORAGE || b->dim != 1 || b->flags || b->count != 1) return 0;
            break;
        case RK_SUPPORT: case RK_CBUF: case RK_C1: case RK_DRV: break;
        case RK_SBUF: if (b->reg != 2 || (b->flags & 4)) return 0; break;   // weights, no shader side effect to skip
        default: return 0;   // another image, bindless resource or global memory might carry an intermediate or history
        }
    }
    return sampled == 1 && output == 1;
}
typedef struct { vkimg_t *im; tex_t tex; view_t view; int tid, has_view, movie_output, allow_promotion, needs_opaque_alpha; VkFormat format; uint32_t level, layer, w, h; } upscaler_image;
// Log only metadata already resolved by this lookup. Matching slot bits identify all aliases of the selected handle;
// no second registry lookup, image creation, or content read is performed by diagnostics.
static void upscaler_image_diag(uint64_t handle, int sampled, const upscaler_image *u, int registered, const vkfmt_t *f, const char *why) {
    if (g_up_diag_left <= 0) return;
    g_up_diag_left--;
    uint32_t slots = 0;
    for (unsigned i = 0; i < 32; i++) {
        uint64_t h = sampled ? vk_tex_slot_handle(S.tex[5], S.img[5], i) : S.img[5][i];
        if (h == handle) slots |= 1u << i;
    }
    const tex_t *t = registered ? &u->tex : NULL; const view_t *v = u->has_view ? &u->view : NULL; const vkimg_t *im = u->im;
    VKLOG("upscaler image diag key %016llx present %llu %s slots %#x handle %#llx id %d: %s; texture serial %llu pool %p+%#llx fmt %#x target %d %ux%u; view format %d/%#x target %d/%d levels %d/%u+%u layers %d/%u+%u; requested VkFormat %d native VkFormat %d image %p usage %#x aspect %#x type %d %ux%ux%u levels %u layers %u samples %u; swizzle texture %d/%#x view %d/%u,%u,%u,%u",
        (unsigned long long)(S.sh[5] ? S.sh[5]->key : 0), (unsigned long long)g_tex_frame, sampled ? "sampled" : "output", slots,
        (unsigned long long)handle, u->tid, why ? why : "accepted", (unsigned long long)(t ? t->serial : 0), t ? (void *)t->pool : NULL,
        (unsigned long long)(t ? t->off : 0), t ? t->d.format : 0, t ? t->d.target : 0, t ? t->d.width : 0, t ? t->d.height : 0,
        v ? v->set_format : 0, v ? v->format : 0, v ? v->set_target : 0, v ? v->target : 0,
        v ? v->set_levels : 0, v ? v->base_level : 0, v ? v->nlevels : 0, v ? v->set_layers : 0, v ? v->min_layer : 0, v ? v->nlayers : 0,
        f ? f->vk : 0, im ? im->fmt : 0, im ? (void *)im->img : NULL, im ? im->usage : 0, im ? im->aspect : 0, im ? im->vtype : 0,
        im ? im->w : 0, im ? im->h : 0, im ? im->d : 0, im ? im->levels : 0, im ? im->layers : 0, im ? im->samples : 0,
        t ? t->set_swz : 0, t ? t->swz : 0, v ? v->set_swizzle : 0, v ? v->swz[0] : 0, v ? v->swz[1] : 0, v ? v->swz[2] : 0, v ? v->swz[3] : 0);
}
static int upscaler_image_at(uint64_t handle, int sampled, upscaler_image *u) {
    const tex_t *t; const view_t *v; const vkfmt_t *f = NULL; const char *why = NULL; int registered = 0, ok = 0;
    u->tid = (int)(handle & 0xfffff);
    if (!u->tid) { why = "zero texture ID"; goto done; }
    if (!vk_tex_by_id(u->tid, &v, &t) || !t) { why = "texture ID not registered"; goto done; }
    // vk_tex_by_id returns thread-local registration storage, reused by the output lookup.
    u->tex = *t; u->has_view = v != NULL; if (v) u->view = *v; t = &u->tex; v = u->has_view ? &u->view : NULL; registered = 1;
    vkimg_t *im = u->im = vk_tex(t);
    if (!im) { why = "native image unavailable"; goto done; }
    if (im->aspect != VK_IMAGE_ASPECT_COLOR_BIT) { why = "non-colour aspect"; goto done; }
    if (im->samples > 1) { why = "multisampled image"; goto done; }
    if (im->d != 1 || (im->vtype != VK_IMAGE_VIEW_TYPE_2D && im->vtype != VK_IMAGE_VIEW_TYPE_2D_ARRAY)) { why = "native image is not 2D"; goto done; }
    if (v && v->set_target && v->target != NVN_TEXTURE_TARGET_2D && v->target != NVN_TEXTURE_TARGET_2D_ARRAY) { why = "view target is not 2D"; goto done; }
    f = vk_fmt(v && v->set_format ? v->format : t->d.format);
    if (!f) { why = "unknown view format"; goto done; }
    if (f->is_int) { why = "integer view format"; goto done; }
    if (f->compressed || f->dec) { why = "compressed or decoded view format"; goto done; }
    u->format = f->vk;
    int rgb = f->vk == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 || f->vk == VK_FORMAT_B10G11R11_UFLOAT_PACK32;
    // storage_promote preserves RGB values in RGBA16F; this is a backing change, not a guest format reinterpretation.
    // Only the upscaler opts in, and its pair guard below prevents copying the backing's arbitrary alpha into an RGBA target.
    int promotion = u->allow_promotion && im->promoted && im->fmt == VK_FORMAT_R16G16B16A16_SFLOAT && rgb && t->d.format == im->nvn_format &&
                    (!v || !v->set_format || v->format == t->d.format);
    if ((im->promoted && !promotion) || (f->vk != im->fmt && !promotion &&
        !(u->movie_output && !sampled && f->vk == VK_FORMAT_R8G8B8A8_UNORM && im->fmt == VK_FORMAT_R8G8B8A8_SRGB))) {
        why = "view/native format reinterpretation"; goto done; // only proven storage promotion or the movie compatible-copy path
    }
    u->needs_opaque_alpha = promotion;
    if (sampled) { // blits do not apply a sampled view's channel selectors
        const VkComponentSwizzle sw[4] = {f->swz.r, f->swz.g, f->swz.b, f->swz.a};
        for (int c = 0; c < 4; c++) {
            if (sw[c] != VK_COMPONENT_SWIZZLE_IDENTITY && sw[c] != (VkComponentSwizzle)(VK_COMPONENT_SWIZZLE_R + c)) { why = "format channel swizzle"; goto done; }
            int sel = v && v->set_swizzle ? v->swz[c] : t->set_swz ? (t->swz >> (3 * c)) & 7 : c + 2;
            if (sel != c + 2 && !(c == 3 && sel == 1 && rgb)) { why = "texture/view channel swizzle"; goto done; }
        }
    }
    u->level = v && v->set_levels ? v->base_level : 0; u->layer = v && v->set_layers ? v->min_layer : 0;
    if (u->level >= im->levels || u->level >= 32 || u->layer >= im->layers) { why = "view mip/layer outside native image"; goto done; }
    u->w = im->w >> u->level; if (!u->w) u->w = 1; u->h = im->h >> u->level; if (!u->h) u->h = 1;
    ok = 1;
done:
    upscaler_image_diag(handle, sampled, u, registered, f, why);
    return ok;
}
static int upscaler_alpha_compatible(const upscaler_image *in, const upscaler_image *out) {
    return !in->needs_opaque_alpha || (out->im && (out->im->fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32 || out->im->fmt == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32));
}
// NDSR c[24] (S.push[1]): origin, then inclusive last texel relative to that origin; input rectangle followed by output.
// This is the same layout decoded by up_mfx_rect in nvn_mtl.m. Check in 64 bits before forming Vulkan's signed offsets.
static int upscaler_rect(const uint32_t v[4], uint32_t w, uint32_t h, VkOffset3D offsets[2]) {
    uint64_t x1 = (uint64_t)v[0] + v[2] + 1, y1 = (uint64_t)v[1] + v[3] + 1;
    if (x1 > w || y1 > h || x1 > INT32_MAX || y1 > INT32_MAX) return 0;
    offsets[0] = (VkOffset3D){(int32_t)v[0], (int32_t)v[1], 0}; offsets[1] = (VkOffset3D){(int32_t)x1, (int32_t)y1, 1};
    return 1;
}
// Profile metadata names shaders whose output encoding has been audited as
// linear. This does not claim that a spatial filter reproduces the neural luma.
// Parse once: missing or malformed metadata declines cubic for the whole list.
static int upscaler_linear_contract(uint64_t key) {
    static uint64_t keys[64]; static int count = -1;
    if (count < 0) {
        count = 0; const char *p = getenv("DM_VK_UPSCALER_LINEAR_CS");
        while (p && *p) {
            uint64_t value = 0;
            if (count == 64) { count = 0; break; }
            int i;
            for (i = 0; i < 16; i++) {
                unsigned char c = (unsigned char)p[i]; unsigned digit;
                if (c >= '0' && c <= '9') digit = c - '0';
                else if (c >= 'a' && c <= 'f') digit = c - 'a' + 10;
                else if (c >= 'A' && c <= 'F') digit = c - 'A' + 10;
                else break;
                value = (value << 4) | digit;
            }
            if (i != 16 || (p[16] && p[16] != ',') || (p[16] == ',' && !p[17])) { count = 0; break; }
            keys[count++] = value; p += 16; if (*p == ',') p++;
        }
        if (count) VKLOG("upscaler network: %d audited linear-output variants (DM_VK_UPSCALER_LINEAR_CS)", count);
    }
    for (int i = 0; i < count; i++) if (keys[i] == key) return 1;
    return 0;
}
// Opt-in Catmull-Rom A/B. Preserve HDR; the audited families clamp their
// reconstructed neural luma, not final RGB. Encoded-output siblings stay linear-blit.
static VkFilter upscaler_filter(uint64_t key, int requested, VkFormatFeatureFlags source_features,
    const upscaler_image *in, const upscaler_image *out, const uint32_t rects[8], const char **why) {
    *why = "disabled";
    if (!requested) return VK_FILTER_LINEAR;
    *why = "EXT_filter_cubic unavailable";
    if (!V.has_filter_cubic) return VK_FILTER_LINEAR;
    *why = "unaudited shader colour contract";
    if (!upscaler_linear_contract(key)) return VK_FILTER_LINEAR;
    *why = "source format lacks cubic filtering";
    if (!(source_features & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_CUBIC_BIT_EXT)) return VK_FILTER_LINEAR;
    *why = "only single-level 2D R11G11B10F images are audited";
    const upscaler_image *images[2] = {in, out};
    for (int i = 0; i < 2; i++) {
        const upscaler_image *u = images[i]; const vkimg_t *im = u->im;
        if (!im || im->fmt != VK_FORMAT_B10G11R11_UFLOAT_PACK32 || im->vtype != VK_IMAGE_VIEW_TYPE_2D ||
            im->levels != 1 || im->layers != 1 || im->d != 1 || im->samples != 1 ||
            u->level || u->layer || u->w != im->w || u->h != im->h) return VK_FILTER_LINEAR;
        if (u->has_view && ((u->view.set_levels && u->view.nlevels != 1) ||
                           (u->view.set_layers && u->view.nlayers != 1) ||
                           (u->view.set_target && u->view.target != NVN_TEXTURE_TARGET_2D))) return VK_FILTER_LINEAR;
        // Vulkan must clamp blits to the image edge, but may also clamp to the
        // source region. Full-image rectangles make the two interpretations equal.
        *why = "cubic requires full input and output rectangles";
        const uint32_t *r = rects + 4 * i;
        if (r[0] || r[1] || (uint64_t)r[2] + 1 != u->w || (uint64_t)r[3] + 1 != u->h) return VK_FILTER_LINEAR;
        *why = "only single-level 2D R11G11B10F images are audited";
    }
    *why = "cubic is only audited for enlargement in both axes";
    if (out->w <= in->w || out->h <= in->h) return VK_FILTER_LINEAR;
    *why = NULL; return VK_FILTER_CUBIC_EXT;
}
// The audited signed-square variant's extra coordinate transform is identity.
// A spatial replacement has not implemented arbitrary transforms; preserve the native dispatch when these change.
static int upscaler_square_coordinates(const void *push, uint32_t iw, uint32_t ih, uint32_t ow, uint32_t oh) {
    const uint8_t *p = push; uint32_t affine[4], output[2]; float source_recip[2], output_recip[2];
    memcpy(affine, p + 0x50, sizeof affine); memcpy(output, p + 0x60, sizeof output);
    memcpy(source_recip, p + 0x20, sizeof source_recip); memcpy(output_recip, p + 0x68, sizeof output_recip);
    if (!iw || !ih || !ow || !oh || affine[0] != 0x3f800000u || affine[1] != 0x3f800000u ||
        (affine[2] & 0x7fffffffu) || (affine[3] & 0x7fffffffu) || output[0] != ow || output[1] != oh) return 0;
    const uint32_t sizes[4] = {iw, ih, ow, oh};
    const float actual[4] = {source_recip[0], source_recip[1], output_recip[0], output_recip[1]};
    for (int i = 0; i < 4; i++) {
        float expected = 1.0f / (float)sizes[i];
        // Four float epsilons tolerate reciprocal calculation rounding, not a different coordinate mapping.
        if (!isfinite(actual[i]) || fabsf(actual[i] - expected) > expected * 0x1p-21f) return 0;
    }
    return 1;
}
static int upscaler_replace(vkshader_t *cs, const p_dispatch *d) {
    const char *why = "binding contract"; upscaler_image in = {.allow_promotion = 1}, out = {.allow_promotion = 1}; uint32_t rects[8]; memcpy(rects, S.push[1], sizeof rects);
    if (!upscaler_contract(cs)) goto keep;
    why = "indirect or empty dispatch"; if (d->ind || d->x <= 0 || d->y <= 0 || d->z != 1) goto keep;
    why = "input/output image or view";
    if (!upscaler_image_at(vk_tex_slot_handle(S.tex[5], S.img[5], 0), 1, &in) || !upscaler_image_at(S.img[5][1], 0, &out) || in.im == out.im) goto keep;
    why = "promoted RGB source requires an RGB destination (backing alpha is not defined)";
    if (!upscaler_alpha_compatible(&in, &out)) goto keep;
    VkImageBlit bl = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, in.level, in.layer, 1}, .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, out.level, out.layer, 1}};
    why = "input/output rectangle";
    if (!upscaler_rect(rects, in.w, in.h, bl.srcOffsets) || !upscaler_rect(rects + 4, out.w, out.h, bl.dstOffsets) || rects[6] < rects[2] || rects[7] < rects[3]) goto keep;
    VkFilter filter = VK_FILTER_LINEAR;
    const char *replacement = "bilinear";
    if (vk_upscale_square_key(cs->key)) {
        why = "signed-square variant has an unsupported coordinate transform";
        if (!upscaler_square_coordinates(S.push[1], in.w, in.h, out.w, out.h)) goto keep;
        // The small shader samples exactly the selected subresource; inherited mip/layer ranges cannot change its coordinates.
        view_t selected = in.has_view ? in.view : (view_t){0};
        selected.set_levels = 1; selected.base_level = in.level; selected.nlevels = 1;
        selected.set_layers = 1; selected.min_layer = in.layer; selected.nlayers = 1;
        selected.set_target = 1; selected.target = NVN_TEXTURE_TARGET_2D;
        vkimg_t *resolved = NULL;
        VkImageView source_view = vk_tex_view(&in.tex, &selected, 1, 0, 0, &resolved);
        view_t out_sel = out.has_view ? out.view : (view_t){0};
        out_sel.set_levels = 1; out_sel.base_level = out.level; out_sel.nlevels = 1;
        out_sel.set_layers = 1; out_sel.min_layer = out.layer; out_sel.nlayers = 1;
        out_sel.set_target = 1; out_sel.target = NVN_TEXTURE_TARGET_2D;
        vkimg_t *out_res = NULL;
        VkImageView dst_view = vk_tex_view(&out.tex, &out_sel, 1, 0, 1, &out_res);
        if (out_res != out.im) dst_view = VK_NULL_HANDLE;
        why = "signed-square spatial contract or resources";
        if (!source_view || resolved != in.im || !vk_upscale_square(in.im, source_view, out.im, dst_view, &bl)) goto keep;
        replacement = "bilinear encoded RGB, then signed-square (no neural residual/sharpening)";
        goto upscale_done;
    }
    int umode = dm_vk_upscaler_mode_get();
    if (umode == DM_UPSCALE_SGSR) {
        view_t selected = in.has_view ? in.view : (view_t){0};
        selected.set_levels = 1; selected.base_level = in.level; selected.nlevels = 1;
        selected.set_layers = 1; selected.min_layer = in.layer; selected.nlayers = 1;
        selected.set_target = 1; selected.target = NVN_TEXTURE_TARGET_2D;
        vkimg_t *resolved = NULL;
        VkImageView source_view = vk_tex_view(&in.tex, &selected, 1, 0, 0, &resolved);
        const char *lce = getenv("DM_VK_UPSCALER_LINEAR_CS");
        int is_lin = (lce && *lce) ? upscaler_linear_contract(cs->key) :
            (out.im->fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32 || out.im->fmt == VK_FORMAT_R16G16B16A16_SFLOAT ||
             out.im->fmt == VK_FORMAT_R32G32B32A32_SFLOAT || out.im->fmt == VK_FORMAT_R16G16_SFLOAT ||
             out.im->fmt == VK_FORMAT_R32G32_SFLOAT || out.im->fmt == VK_FORMAT_R16_SFLOAT || out.im->fmt == VK_FORMAT_R32_SFLOAT);
        VkImageView out_view = VK_NULL_HANDLE;
        int want_kind = (out.im->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ? 1 :
            ((out.im->fmt == VK_FORMAT_R16G16B16A16_SFLOAT && (out.im->usage & VK_IMAGE_USAGE_STORAGE_BIT)) ? 2 : 0);
        if (want_kind) {
            view_t osel = out.has_view ? out.view : (view_t){0};
            osel.set_levels = 1; osel.base_level = out.level; osel.nlevels = 1;
            osel.set_layers = 1; osel.min_layer = out.layer; osel.nlayers = 1;
            osel.set_target = 1; osel.target = NVN_TEXTURE_TARGET_2D;
            vkimg_t *ores = NULL;
            VkImageView ov = vk_tex_view(&out.tex, &osel, 1, 0, want_kind, &ores);
            if (ov && ores == out.im) out_view = ov;
        }
        if (source_view && resolved == in.im && vk_upscale_sgsr(in.im, source_view, out.im, out_view, &bl, is_lin)) {
            replacement = is_lin ? "Snapdragon GSR 1 (linear HDR)" : "Snapdragon GSR 1 (encoded)";
            goto upscale_done;
        }
    }
    // Format capability queries only when the pair changes, not once per frame.
    static VkFormat last_in, last_out; static int formats_ok; static VkFormatFeatureFlags source_features;
    if (last_in != in.im->fmt || last_out != out.im->fmt) { VkFormatProperties a, b;
        last_in = in.im->fmt; last_out = out.im->fmt; vkGetPhysicalDeviceFormatProperties(V.pd, last_in, &a); vkGetPhysicalDeviceFormatProperties(V.pd, last_out, &b);
        VkFormatFeatureFlags need = VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
        formats_ok = (a.optimalTilingFeatures & need) == need && (b.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT);
        source_features = a.optimalTilingFeatures;
    }
    why = "unsupported image blit";
    if (!formats_ok || !(in.im->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) || !(out.im->usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT)) goto keep;
    const char *ce = getenv("DM_VK_UPSCALER_CUBIC"), *cubic_reason;
    int cubic_requested = dm_vk_upscaler_mode_explicit() ? (umode == DM_UPSCALE_CUBIC) : (ce && atoi(ce));
    filter = upscaler_filter(cs->key, cubic_requested, source_features, &in, &out, rects, &cubic_reason);
    replacement = filter == VK_FILTER_CUBIC_EXT ? "hardware Catmull-Rom cubic" : "bilinear";
    if (cubic_requested && filter == VK_FILTER_LINEAR && upscaler_note(cs->key, 8))
        VKLOG("upscaler network %016llx: cubic declined (%s); retaining bilinear", (unsigned long long)cs->key, cubic_reason);
    vk_end_pass_land(); VkCommandBuffer cb = vk_cmd(); vk_tex_prepare(cb, in.im); vk_tex_prepare(cb, out.im); vk_img_barrier_all(cb);
    vkCmdBlitImage(cb, in.im->img, VK_IMAGE_LAYOUT_GENERAL, out.im->img, VK_IMAGE_LAYOUT_GENERAL, 1, &bl, filter);
    out.im->gpu_w = 1; vk_img_barrier_all(cb);
upscale_done:   // vk_upscale_square already marked the output and recorded its final full barrier
    {   // the game's render size (its dynamic resolution) going into the upscaler, over 600 upscales: the pause menu's Resolution level is judged by it
        static unsigned n, wmin, wmax, hmin, hmax; static double ws, hs; unsigned w = rects[2] + 1, h = rects[3] + 1;
        if (!n || w < wmin) { wmin = w; }
        if (!n || h < hmin) { hmin = h; }
        if (w > wmax) { wmax = w; }
        if (h > hmax) { hmax = h; }
        ws += w; hs += h;
        if (++n == 600) { VKLOG("upscaler input (the game's render size) over 600 frames: %ux%u to %ux%u, mean %.0fx%.0f; output %ux%u", wmin, hmin, wmax, hmax, ws / n, hs / n, rects[6] + 1, rects[7] + 1); n = 0; wmax = hmax = 0; ws = hs = 0; }
    }
    if (upscaler_note(cs->key, filter == VK_FILTER_CUBIC_EXT ? 4 : 1)) {
        VKLOG("upscaler network %016llx: %s; input slot 0 id %d fmt %d view mip %u layer %u (%ux%u), rect %u,%u + %ux%u; output slot 1 id %d fmt %d view mip %u layer %u (%ux%u), rect %u,%u + %ux%u",
              (unsigned long long)cs->key, replacement, in.tid, in.im->fmt, in.level, in.layer, in.w, in.h, rects[0], rects[1], rects[2] + 1, rects[3] + 1,
              out.tid, out.im->fmt, out.level, out.layer, out.w, out.h, rects[4], rects[5], rects[6] + 1, rects[7] + 1);
    }
    return 1;
keep:
    if (upscaler_note(cs->key, 2)) VKLOG("upscaler network %016llx: keeping shader (%s); ids %d/%d; raw input rect %u,%u,%u,%u output %u,%u,%u,%u",
        (unsigned long long)cs->key, why, in.tid, out.tid, rects[0], rects[1], rects[2], rects[3], rects[4], rects[5], rects[6], rects[7]);
    return 0;
}
// Native-upscaler A/B: -1 runs continuously without per-dispatch diagnostics;
// positive N retains the traced countdown, and 0 uses the profile replacement.
static int upscaler_native_dispatch(uint64_t key, int *trace) {
    const char *native = getenv("DM_VK_UPSCALER_NATIVE"); int left = native ? atoi(native) : 0;
    *trace = 0;
    if (left == -1) return 1;
    if (left <= 0) return 0;
    *trace = 1; char next[24]; snprintf(next, sizeof next, "%d", left - 1); setenv("DM_VK_UPSCALER_NATIVE", next, 1);
    VKLOG("upscaler network %016llx: original compute dispatch (%d diagnostic dispatches remaining)", (unsigned long long)key, left - 1);
    return 1;
}
// ---- a compute stage replaced by a copy of its sampled texture into its storage image (DM_VK_PASSTHRU_CS=<key>,…): the output stages of a movie enhancement
// network whose layers the driver cannot build (Ocarina of Time's NDVE: ssbo activations + the decoded picture in a texture → the enhanced picture in an image).
// The picture goes through unenhanced: the blit scales the whole texture over the whole image. Any binding set is accepted as long as the shader has exactly one
// sampled 2D texture and one storage 2D image; a dispatch the blit cannot serve falls through (to the skip list, or the shader)
static uint64_t g_pt_keys[64]; static uint8_t g_pt_noted[64]; static int g_pt_n = -1;
static int passthru_kernel(uint64_t key) {
    if (g_pt_n < 0) { g_pt_n = 0; const char *e = getenv("DM_VK_PASSTHRU_CS");
        for (const char *q = e; q && *q && g_pt_n < 64; ) { char *end; uint64_t k = strtoull(q, &end, 16); if (end == q) break; g_pt_keys[g_pt_n++] = k; q = *end == ',' ? end + 1 : end; }
        if (g_pt_n) VKLOG("[RED] %d compute shaders replaced by a texture → image copy (DM_VK_PASSTHRU_CS): their pictures go through unprocessed", g_pt_n); }
    for (int i = 0; i < g_pt_n; i++) if (g_pt_keys[i] == key) return 1;
    return 0;
}
static int passthru_note(uint64_t key, uint8_t bit) { for (int i = 0; i < g_pt_n; i++) if (g_pt_keys[i] == key) { int first = !(g_pt_noted[i] & bit); g_pt_noted[i] |= bit; return first; } return 0; }
static int passthru_replace(vkshader_t *cs, const p_dispatch *d) {
    const char *why = "binding contract"; int tregs[2] = {-1, -1}, nt = 0, ireg = -1, treg = -1;
    for (int i = 0; i < cs->nbind; i++) { const dmsv_bind *b = &cs->b[i];
        if (b->kind == RK_TEX && b->desc == RD_SAMPLED) { if (nt >= 2 || b->dim != 1 || b->count != 1 || b->reg > 31) goto keep; tregs[nt++] = b->reg; }
        else if (b->kind == RK_IMG && b->desc == RD_STORAGE) { if (ireg >= 0 || b->dim != 1 || b->count != 1) goto keep; ireg = b->reg; } }
    if (!nt || ireg < 0 || ireg > 15) goto keep;
    why = "indirect dispatch"; if (d->ind) goto keep;
    int movie = vk_movie_fill_kernel(cs->key);
    upscaler_image in = {0}, out = {.movie_output = movie}; why = "input/output image or view";
    if (!upscaler_image_at(S.img[5][ireg], 0, &out)) goto keep;
    // DM_VK_MOVIE_FILL_CS names it: the decoded movie picture itself goes into its output image (movie_fill_vk.c), in place of the copy of a skipped layer's black output
    if (movie && vk_movie_fill(out.im, (uint32_t)out.format, out.level, out.layer)) {
        if (vk_movie_fill_note(cs->key)) VKLOG("movie fill %016llx: the decoded picture → image slot %d id %d fmt %d %ux%u", (unsigned long long)cs->key, ireg, out.tid, out.im->fmt, out.w, out.h);
        return 1; }
    // A failed movie bridge must not relax the ordinary passthrough's format contract.
    if (out.format != out.im->fmt) { why = "movie format bridge unavailable"; goto keep; }
    // two textures (a stage blending the network's output with the original picture): the one the size of the output, else the lower slot
    for (int k = 0; k < nt; k++) { upscaler_image c = {0};
        if (upscaler_image_at(vk_tex_slot_handle(S.tex[5], S.img[5], tregs[k]), 1, &c) && c.im != out.im && (treg < 0 || (c.w == out.w && c.h == out.h && !(in.w == out.w && in.h == out.h)))) { in = c; treg = tregs[k]; } }
    if (treg < 0) goto keep;
    static VkFormat last_in, last_out; static int formats_ok;
    if (last_in != in.im->fmt || last_out != out.im->fmt) { VkFormatProperties a, b;
        last_in = in.im->fmt; last_out = out.im->fmt; vkGetPhysicalDeviceFormatProperties(V.pd, last_in, &a); vkGetPhysicalDeviceFormatProperties(V.pd, last_out, &b);
        VkFormatFeatureFlags need = VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
        formats_ok = (a.optimalTilingFeatures & need) == need && (b.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT); }
    why = "unsupported image blit";
    if (!formats_ok || !(in.im->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) || !(out.im->usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT)) goto keep;
    VkImageBlit bl = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, in.level, in.layer, 1}, .srcOffsets = {{0, 0, 0}, {(int32_t)in.w, (int32_t)in.h, 1}},
                      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, out.level, out.layer, 1}, .dstOffsets = {{0, 0, 0}, {(int32_t)out.w, (int32_t)out.h, 1}}};
    vk_end_pass_land(); VkCommandBuffer cb = vk_cmd(); vk_tex_prepare(cb, in.im); vk_tex_prepare(cb, out.im); vk_img_barrier_all(cb);
    vkCmdBlitImage(cb, in.im->img, VK_IMAGE_LAYOUT_GENERAL, out.im->img, VK_IMAGE_LAYOUT_GENERAL, 1, &bl, VK_FILTER_LINEAR);
    out.im->gpu_w = 1; vk_img_barrier_all(cb);
    if (passthru_note(cs->key, 1)) VKLOG("passthrough %016llx: texture slot %d id %d fmt %d %ux%u → image slot %d id %d fmt %d %ux%u (%dx%dx%d groups)",
        (unsigned long long)cs->key, treg, in.tid, in.im->fmt, in.w, in.h, ireg, out.tid, out.im->fmt, out.w, out.h, d->x, d->y, d->z);
    return 1;
keep:
    if (passthru_note(cs->key, 2)) VKLOG("passthrough %016llx: not served (%s): the dispatch goes on to the skip list or the shader", (unsigned long long)cs->key, why);
    return 0;
}
// ---- dispatches left out (DM_VK_SKIP_CS=<key>,<key>…, a bring-up switch): a compute shader the device's driver cannot build (Ocarina of Time's NDVE movie
// networks, 1.3-1.8 MB of SPIR-V with 500-1,000 subgroup shuffles: Adreno 830's compiler refuses the first and throws std::bad_alloc on the second, which ends
// the app) is neither built nor run; the first dispatch of each named shader logs its binding contract (textures, images, storage buffers, group counts), the
// facts a replacement (upscaler_replace's kind) needs
static uint64_t g_skip_keys[64]; static uint8_t g_skip_noted[64]; static int g_skip_n = -1;
static int skip_listed(uint64_t key) {   // (compute_warm: in the list, nothing logged)
    if (g_skip_n < 0) { g_skip_n = 0; const char *e = getenv("DM_VK_SKIP_CS");
        for (const char *q = e; q && *q && g_skip_n < 64; ) { char *end; uint64_t k = strtoull(q, &end, 16); if (end == q) break; g_skip_keys[g_skip_n++] = k; q = *end == ',' ? end + 1 : end; }
        if (g_skip_n) VKLOG("[RED] %d compute shaders are skipped, not run (DM_VK_SKIP_CS)", g_skip_n); }
    for (int i = 0; i < g_skip_n; i++) if (g_skip_keys[i] == key) return 1;
    return 0;
}
static int skip_kernel(uint64_t key, const p_dispatch *d) {
    if (g_skip_n < 0) { g_skip_n = 0; const char *e = getenv("DM_VK_SKIP_CS");
        for (const char *q = e; q && *q && g_skip_n < 64; ) { char *end; uint64_t k = strtoull(q, &end, 16); if (end == q) break; g_skip_keys[g_skip_n++] = k; q = *end == ',' ? end + 1 : end; }
        if (g_skip_n) VKLOG("[RED] %d compute shaders are skipped, not run (DM_VK_SKIP_CS)", g_skip_n); }
    for (int i = 0; i < g_skip_n; i++) if (g_skip_keys[i] == key) {
        if (!g_skip_noted[i]) { g_skip_noted[i] = 1; vkshader_t *cs = S.sh[5];
            char line[1024]; int o = snprintf(line, sizeof line, "skipped dispatch %016llx %dx%dx%d%s local %ux%ux%u:", (unsigned long long)key, d->x, d->y, d->z, d->ind ? " (indirect)" : "", cs->local[0], cs->local[1], cs->local[2]);
            for (int j = 0; j < cs->nbind && o < (int)sizeof line - 48; j++) { const dmsv_bind *b = &cs->b[j];
                o += snprintf(line + o, sizeof line - (size_t)o, " [kind %d desc %d reg %d dim %d count %d flags %#x]", b->kind, b->desc, b->reg, b->dim, b->count, b->flags); }
            for (int r = 0; r < 16 && o < (int)sizeof line - 40; r++) if (S.ssbo[5][r].addr) o += snprintf(line + o, sizeof line - (size_t)o, " s%d %#llx+%#llx", r, (unsigned long long)S.ssbo[5][r].addr, (unsigned long long)S.ssbo[5][r].size);
            VKLOG("%s", line); }
        return 1;
    }
    return 0;
}
// Validate all three indirect argument words before recording any copy. A pool can have several VkBuffers (chunks), and a slab's
// buffer begins at boff. CPU memory is not a source: a preceding GPU command may generate these counts during this submission.
static int dispatch_indirect_spans(uint64_t addr, VkBuffer src[3], VkBufferCopy spans[3]) {
    if ((addr & 3) || addr > UINT64_MAX - 12) return 0;
    uint64_t base = 0, end = 0; int n = 0;
    for (unsigned i = 0; i < 3; i++) {
        uint64_t a = addr + 4 * i; vkpool_t *p = vk_pool_of(a, 4);
        if (!p || !p->buf || a < p->lo || a >= p->hi || p->hi - a < 4 || a < p->base || a >= p->end || p->end - a < 4) return 0;
        if (!i) { base = p->base; end = p->end; if (end - addr < 12) return 0; }
        else if (p->base != base || p->end != end) return 0;
        uint64_t off = a - p->lo;
        if (p->boff > UINT64_MAX - off) return 0;
        off += p->boff;
        if ((off & 3) || off > UINT64_MAX - 4) return 0;
        if (n && src[n - 1] == p->buf && spans[n - 1].srcOffset + spans[n - 1].size == off) spans[n - 1].size += 4;
        else { src[n] = p->buf; spans[n++] = (VkBufferCopy){off, 4 * i, 4}; }
    }
    return n;
}
static void dispatch(const p_dispatch *d) {
    vkshader_t *cs = S.sh[5]; int native_trace = 0;
    if (!cs) { VKRED_ONCE(60, "dispatch with no compute shader in the bundle: skipped"); return; }
    int selected_trace = cs_trace_match(cs->key);
    if (selected_trace) {
        extern uint64_t g_nvn_active_queue; uint64_t nvn_replaying_job(void);
        VKLOG("compute trace request key %016llx dispatch %u present %llu groups %dx%dx%d indirect %#llx after graphics pass %d queue %llu job %llu frame %llu fence %llu",
            (unsigned long long)cs->key, g_cs_trace_seen, (unsigned long long)g_tex_frame, d->x, d->y, d->z, (unsigned long long)d->ind, g_sub_pass - 1,
            (unsigned long long)g_nvn_active_queue, (unsigned long long)nvn_replaying_job(), (unsigned long long)vk_frame_current(), (unsigned long long)(mtl_last_fence() + 1));
    }
    if (g_ups_n && upscaler_kernel(cs->key)) {
        if (!upscaler_native_dispatch(cs->key, &native_trace) && upscaler_replace(cs, d)) {
            if (selected_trace) VKLOG("compute trace key %016llx returned: upscaler replacement", (unsigned long long)cs->key); return; }
    }
    if (g_pt_n && passthru_kernel(cs->key) && passthru_replace(cs, d)) {
        if (selected_trace) VKLOG("compute trace key %016llx returned: passthrough/movie replacement", (unsigned long long)cs->key); return; }
    if (skip_kernel(cs->key, d)) { if (selected_trace) VKLOG("compute trace key %016llx returned: DM_VK_SKIP_CS", (unsigned long long)cs->key); return; }
    native_trace |= selected_trace;
    VkBuffer src[3]; VkBufferCopy spans[3]; int nspans = 0;   // the indirect counts' source ranges (upstream #206); none: ours' direct indirect dispatch below
    if (d->ind && !(nspans = dispatch_indirect_spans(d->ind, src, spans))) VKRED_ONCE(61, "indirect dispatch arguments are not one aligned memory pool range: %#llx (dispatched from it directly; the shader reads 0 group counts)", (unsigned long long)d->ind);
    g_vkst.dispatches++;
    vk_end_pass_land();
    stage_storage_prepare(5, cs);
    extern int g_cs_chain, g_cs_in_disp; extern uint64_t g_cs_free, g_cs_first; int vk_cs_game(void), vk_cs_chained(VkCommandBuffer cb); void vk_cs_chain_open(VkCommandBuffer cb);
    g_cs_in_disp = 1; VkCommandBuffer cb = vk_cmd(); g_cs_in_disp = 0;   // (a run of dispatches stays open across this one: gfx_vk_core.c vk_cmd; anything the set-up below records closes it)
    VkPipelineLayout layout = __atomic_load_n(&cs->comp_layout, __ATOMIC_ACQUIRE);
    if (!layout) { VkDescriptorSetLayout dsl[VK_NSETS] = {cs->dsl}; layout = vk_pipeline_layout(dsl, 1); __atomic_store_n(&cs->comp_layout, layout, __ATOMIC_RELEASE); }
    // the group counts before the descriptors: the driver segment stage_set builds carries them at c0 + 0x200 (drv_segment), as nvn_mtl.m's does. Set after it, every
    // dispatch read the previous one's: Link's Awakening's light culling (tile = workgroup y × c0[0x200] + workgroup x) ran after a 2x1x1 dispatch, so of its 30x17
    // tiles it wrote only 0-61. Indirect counts are copied on the GPU into a fresh c0 segment below
    g_dispatch[0] = (uint32_t)d->x; g_dispatch[1] = (uint32_t)d->y; g_dispatch[2] = (uint32_t)d->z;
    if (native_trace) {
        uint8_t c0[0x1000]; drv_segment(5, 0, c0, 0); uint64_t weight_address; uint32_t weight_size;
        memcpy(&weight_address, c0 + DMSH_C0_SSBO_CS + 2 * 16, 8); memcpy(&weight_size, c0 + DMSH_C0_SSBO_CS + 2 * 16 + 8, 4);
        VKLOG("compute trace native contract %016llx: groups %dx%dx%d indirect %#llx local %ux%ux%u; c0 weights slot 2 %#llx+%u, c24 bytes %zu",
            (unsigned long long)cs->key, d->x, d->y, d->z, (unsigned long long)d->ind, cs->local[0], cs->local[1], cs->local[2],
            (unsigned long long)weight_address, weight_size, sizeof S.push[1]);
        for (int i = 0; i < cs->nbind; i++) {
            const dmsv_bind *b = &cs->b[i];
            if (b->kind == RK_SBUF && b->reg >= 0 && b->reg < 16)
                VKLOG("compute trace storage key %016llx binding %u guest slot %d address %#llx size %#llx flags %#x",
                      (unsigned long long)cs->key, b->binding, b->reg, (unsigned long long)S.ssbo[5][b->reg].addr,
                      (unsigned long long)S.ssbo[5][b->reg].size, b->flags);
        }
        for (unsigned row = 0; row < sizeof S.push[1] / 64; row++) {
            uint32_t words[16]; char line[16 * 9 + 1]; int at = 0; memcpy(words, (const uint8_t *)S.push[1] + row * 64, sizeof words);
            for (unsigned j = 0; j < 16; j++) at += snprintf(line + at, sizeof line - (size_t)at, "%s%08x", j ? " " : "", words[j]);
            VKLOG("compute trace c24 key %016llx +%#x: %s", (unsigned long long)cs->key, row * 64, line);
        }
    }
    g_up_native_trace = native_trace; g_cs_images_n = g_cs_images_copies = 0; g_cs_trace_collect = selected_trace && g_cs_trace_dump;
    g_cs_buffers_n = g_cs_buffers_reserved = 0; g_cs_buffer_collect = selected_trace && g_cs_trace_buffers;
    VkDescriptorBufferInfo indirect_c0 = {0};
    uint32_t dofs[96]; VkDescriptorSet set = stage_set(5, cs, dofs, nspans ? &indirect_c0 : NULL);
    g_up_native_trace = 0; g_cs_trace_collect = 0; g_cs_buffer_collect = 0;
    uint64_t ck[3] = {cs->key, g_num_um, g_num_im};
    pthread_mutex_lock(&g_cpipe_mu); VkPipeline p = nvn_hm_get(&g_cpipes, ck); pthread_mutex_unlock(&g_cpipe_mu);
    if (!p) {
        uint64_t tb = g_prof_on ? tick() : 0; p = compute_build_missed(cs, ck[1], ck[2]); if (g_prof_on) g_prof_ns[7] += tick() - tb;
        if (!ck[1] && !ck[2] && p != (void *)1) compute_met_note(cs->key);   // (the list the warm-up makes ahead)
        pthread_mutex_lock(&g_cpipe_mu); VkPipeline had = nvn_hm_get(&g_cpipes, ck);
        if (had) { if (p != (void *)1) vkDestroyPipeline(V.dev, p, NULL); p = had; } else nvn_hm_put(&g_cpipes, ck, p);   // (compute_warm made it meanwhile)
        pthread_mutex_unlock(&g_cpipe_mu);
    }
    if (native_trace) VKLOG("compute trace native pipeline %p set %p layout %p integer views %#llx/%#llx dynamic offsets %d",
        (void *)p, (void *)set, (void *)layout, (unsigned long long)ck[1], (unsigned long long)ck[2], cs->ndyn);
    if (p == (void *)1) { if (selected_trace) VKLOG("compute trace key %016llx returned: pipeline unavailable", (unsigned long long)cs->key); return; }
    if (g_cs_images_n) cs_trace_images_copy(cb, cs->key, 0);
    if (g_cs_buffers_n) cs_trace_buffers_copy(cb, cs->key, 0);
    int cs_plain = vk_cs_game() && !g_cs_images_n && !g_cs_buffers_n && !g_x_nodispbar;   // (the trace copies record around the dispatch)
    if (cs_plain && !d->ind && vk_cs_chained(cb)) g_cs_free++;   // the command before this one is a dispatch, with no barrier of the game's since; an indirect one reads counts a dispatch may have written
    else {
        g_cs_chain = 0;
        const int nb = 1;
        if (nb) {
            VkMemoryBarrier b = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, d->ind ? (VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT) : (VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT), 0, 1, &b, 0, NULL, 0, NULL);
        } else {
            vk_img_barrier_all(cb);
        }
        g_cs_first++;
    }
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, (uint32_t)cs->ndyn, dofs);
    void vk_pass_ts(int end, uint32_t w, uint32_t h, uint32_t fmt, uint32_t draws); vk_pass_ts(0, 0, 0, 0, 0);   // DM_VK_PASS_TIMES: dispatches are timed as passes
    int dispatched = 1;
    // A shader that reads none of its group counts (spv_cdim.h; droidplay 6bbfcc20) is dispatched from the game's own record where that is one aligned range: no copy
    // into c0 and no barrier after it (Ocarina of Time: about a dozen such dispatches a frame). DM_VK_IND_CDIM=0 (start-up): always copied
    static uint64_t ind_nocpy; int ind_direct = d->ind && nspans == 1 && !cs->cdim && spans[0].size == 12 && !(spans[0].srcOffset & 3);
    if (ind_direct) { vkCmdDispatchIndirect(cb, src[0], spans[0].srcOffset); if (!ind_nocpy++) VKLOG("indirect dispatch %016llx reads no group count: dispatched from the game's record, no copy (DM_VK_IND_CDIM=0: copied)", (unsigned long long)cs->key); }
    else if (d->ind && nspans) {   // the counts copied on the GPU into this dispatch's c0 (+0x200, where drv_segment puts direct counts), one snapshot for the shader and the dispatch
        VkBuffer b = indirect_c0.buffer; VkDeviceSize o = indirect_c0.offset + 0x200;
        if (!b) vk_scratch(12, 4, &b, &o);   // the shader does not read c0; the dispatch still needs one contiguous GPU record
        for (int i = 0; i < nspans; i++) { spans[i].dstOffset += o; vkCmdCopyBuffer(cb, src[i], b, 1, &spans[i]); }
        // NVN2 compute reads the counts at c0 + 4 too (DMSH_C0_DISPATCH_NVN2, where drv_segment puts a direct dispatch's): the GPU-written ones go there as well, as nvn_mtl.m's
        // indirect dispatch copies them, or such a shader reads the CPU's numbers (Ocarina of Time's fog divides by x * y * 32 * 32: at 0 its froxel volumes filled with NaN)
        if (indirect_c0.buffer && dm_sdk_ounce())
            for (int i = 0; i < nspans; i++) { VkBufferCopy c4 = spans[i]; c4.dstOffset = c4.dstOffset - o + indirect_c0.offset + DMSH_C0_DISPATCH_NVN2; vkCmdCopyBuffer(cb, src[i], b, 1, &c4); }
        VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_TRANSFER_WRITE_BIT,
                              VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
        vkCmdDispatchIndirect(cb, b, o);
    }
    else if (d->ind) { VkBuffer b; VkDeviceSize o; if (!(d->ind & 3) && vk_buf_at(d->ind, 12, &b, &o) && !(o & 3)) vkCmdDispatchIndirect(cb, b, o); else dispatched = 0; }   // (Vulkan: a 4-byte-aligned offset)
    else vkCmdDispatch(cb, (uint32_t)d->x, (uint32_t)d->y, (uint32_t)d->z);
    { extern uint64_t g_vk_pass_key; g_vk_pass_key = cs->key; } vk_pass_ts(1, (uint32_t)d->x, (uint32_t)d->y, PT_DISPATCH, (uint32_t)d->z);   // (the timed dispatch names its shader)
    if (g_cs_images_n) cs_trace_images_copy(cb, cs->key, 1);
    if (g_cs_buffers_n && dispatched) cs_trace_buffers_copy(cb, cs->key, 1);
    if (selected_trace) VKLOG("compute trace key %016llx native dispatch %s%s", (unsigned long long)cs->key,
        dispatched ? "recorded" : "not recorded: indirect buffer unavailable", dispatched && d->ind ? " (indirect counts remain GPU-owned)" : "");
    if (cs_plain) vk_cs_chain_open(cb);   // the barrier after it waits for the next command of another kind (vk_cmd)
    else if (!g_x_nodispbar) vk_img_barrier_all(cb);   // DM_VK_X_NODISPBAR=1 (live, a cost measurement that may draw wrong): no barrier after the dispatch
    crumb_dispatch(cs->key);
    if (g_x_tracepass == -2 || mdi_log_now()) {   // (DM_VK_TRACE_PASS=-2 lists the dispatches too, with their storage buffers: the addresses for a DM_CTL memdump)
        char sb[512]; int o = 0; for (int r = 0; r < 16 && o < (int)sizeof sb - 40; r++) if (S.ssbo[5][r].addr) o += snprintf(sb + o, sizeof sb - (size_t)o, " s%d %#llx+%#llx", r, (unsigned long long)S.ssbo[5][r].addr, (unsigned long long)S.ssbo[5][r].size);
        VKLOG("--- dispatch %016llx %dx%dx%d%s after pass %d;%s", (unsigned long long)cs->key, d->x, d->y, d->z, d->ind ? " (indirect)" : "", g_sub_pass - 1, o ? sb : " no storage buffers");
    }
}

// ---------------- NVN2 task / mesh draws without VK_EXT_mesh_shader (mesh_draw) ----------------
// The Odin 3's stock Adreno 830 driver (512.800.72) has no mesh shading, so a DrawMeshTasks (p_draw.prim DM_PRIM_MESH_TASKS; hle_nvn.c) is replayed the classic way: compute
// dispatches, then an indexed indirect draw. shader_vk.py wraps each task / mesh kernel the translator made (its stage memory in shared memory, dmsh_meshstage.py) so that it
// fills its inputs from and copies its outputs to storage buffers it declares (shader_meshwrap.py has the layouts; the backend sees them as RK_MESH_* bindings):
//   1. the task kernel, one dispatch of the draw's count workgroups (an indirect draw's {count, first} record copied in by meshprep.comp): each workgroup's payload → taskout
//   2. meshlaunch.comp, one workgroup: the payloads' word 1 (mesh workgroups to launch) summed into a launch list of {task, number among its launches} a mesh workgroup, and the
//      header the next steps read: the mesh dispatch's counts and the draw's arguments
//   3. the mesh kernel, an indirect dispatch of the total: each workgroup's vertices → vtx (max_v of them, ncomp words each), its primitives' indices → idx (max_p * verts of them,
//      32-bit, the unemitted ones degenerate), so the draw is a fixed max_p primitives a workgroup in workgroup order, as the hardware rasterizes them
//   4. the program's fragment shader (and a generated per-vertex geometry shader, bind_program) under the mesh shader's pass-through vertex shader (shader_meshwrap.vertex_shader:
//      vertex gl_VertexIndex's words from vtx → gl_Position and the mesh shader's output locations), vkCmdDrawIndexedIndirect of the header's arguments
// A program with no task shader skips 1 and 2: count mesh workgroups from first, and the header is written here. The kernels' own bindings are the host's stage 3 / 4 state
// (hle_nvn.c st_host keeps NVN2's stages 6 / 7 there; stage_set(3 / 4) and drv_segment's 0x670 / 0x770 tables). The outputs live in a GPU-only arena the host never writes,
// bumped per draw in this submission slot's private arena, rewound only after the slot's GPU fence; this submission's scratch is the overflow.
// DM_VK_MESH_EMU=0 (start-up): the draws are skipped with a note, as before. DM_VK_MESH_MAX (default 2048): the most mesh workgroups a draw with a task shader may launch, which sizes
// its buffers (meshlaunch.comp drops the rest and counts them in header word 9); DM_VK_MESH_MAX_TASKS (default 4096): the most task workgroups of an indirect draw; DM_VK_MESH_ARENA_MB (default 48)
#include "meshlaunch_comp.spv.h"
#include "meshprep_comp.spv.h"
enum { MESH_HDR = 16, MESH_HDR_BYTES = 64 };   // launch list header words (shader_meshwrap.py LAUNCH_HDR): 0-2 mesh dispatch, 3 mesh workgroups (a packed kernel's count), 4-8 draw arguments, 9 overflow, 12-14 task dispatch
static vk_mesh_arena_t *g_mesh_arena_now;
#define g_mesh_arena (*g_mesh_arena_now)
static void mesh_submission_begin(void) {
    // Both replay entry points flush their deferred batch before returning.
    // Crossing a physical submission with one would bind another slot's arena.
    if (g_mb_n || g_mb_flushing) die("[vk] a mesh batch outlived its submission");
    g_mesh_arena_now = vk_sub_mesh_arena();
}
static struct { VkPipeline launch, launch_small, prep; VkPipelineLayout pl; VkDescriptorSetLayout dl; int bad; } g_mesh_k;
static uint64_t g_mesh_draws, g_mesh_skipped; static int g_mesh_last_slice = 1;   // (mesh_draw: the slice being drawn is the draw's last; meshprep.comp counts what is left over)
static int mesh_emu_on(void) { static int on = -1; if (on < 0) { const char *e = getenv("DM_VK_MESH_EMU"); on = !(e && !atoi(e)); if (!on) VKLOG("DM_VK_MESH_EMU=0: task / mesh draws are skipped"); } return on; }
static void *g_mesh_alloc_p; static int g_mesh_dump_on;   // DM_VK_MESH_DUMP: the last allocation's host pointer (scratch only), the arena bypassed
// A draw's outputs are read only by the draw recorded right after its kernels, in a pass that ends before the next mesh draw's kernels are recorded (vk_end_pass_land at
// mesh_draw_one's start; commands run in order). So when a draw's buffers do not fit in what is left of the arena they start over at its beginning, where earlier draws'
// outputs are finished with. Before this the rest of the submission's mesh draws took scratch at full capacity each (Ocarina of Time: 500 MB a submission slot, 2.5 GB in all)
static uint64_t g_mesh_wraps;
#define g_mesh_pp_half (g_mesh_arena.pp_half)
static int mesh_pp_on(void) { static int on = -1; if (on < 0) { const char *e = getenv("DM_VK_MESH_PINGPONG"); on = e && atoi(e) > 0; } return on; }
static void mesh_reserve(VkDeviceSize total) {
    if (!g_mesh_arena.b || total > g_mesh_arena.size) return;
    if (mesh_pp_on() && mesh_batch_on() >= 2) {
        VkDeviceSize half = (g_mesh_arena.size / 2) & ~255ull;
        VkDeviceSize limit = g_mesh_pp_half ? g_mesh_arena.size : half;
        if (g_mesh_arena.used + total <= limit) return;
        if (g_mb_n) { mesh_batch_flush(71); vk_end_pass_land(); }
        g_mesh_pp_half ^= 1;
        g_mesh_arena.used = g_mesh_pp_half ? half : 0;
        { VkMemoryBarrier wb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, 0, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
          vkCmdPipelineBarrier(vk_cmd(), VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &wb, 0, NULL, 0, NULL); }
        return;
    }
    if (g_mesh_arena.used + total <= g_mesh_arena.size) return;
    if (g_mb_n) { mesh_batch_flush(71); vk_end_pass_land(); }
    { VkMemoryBarrier wb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, 0, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
      vkCmdPipelineBarrier(vk_cmd(), VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &wb, 0, NULL, 0, NULL); }
    g_mesh_arena.used = 0; if (!g_mesh_wraps++) VKLOG("mesh emulation: the arena (%llu MB) is reused within a submission from here on", (unsigned long long)(g_mesh_arena.size >> 20));
}
static mesh_buf mesh_alloc(VkDeviceSize n) {   // GPU-only memory for this draw: the arena, else this submission's scratch
    mesh_buf r; g_mesh_alloc_p = NULL; n = (n + 255) & ~255ull; if (!n) n = 256;
    if (!g_mesh_arena.b && !g_mesh_arena.bad) {
        const char *e = getenv("DM_VK_MESH_ARENA_MB"); VkDeviceSize mb = e && atoi(e) > 0 ? (VkDeviceSize)atoi(e) : 48;
        if (vk_mesh_arena_take(&g_mesh_arena, mb << 20)) goto arena_ready;
        VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, mb << 20, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT
                                 | (V.has_bda ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0), VK_SHARING_MODE_EXCLUSIVE};   // (a device address: the firmware mesh draw's indirect counts, fwmesh_draw)
        VkMemoryRequirements rq; VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        if (vkCreateBuffer(V.dev, &bi, NULL, &g_mesh_arena.b)) { g_mesh_arena.b = VK_NULL_HANDLE; g_mesh_arena.bad = 1; }
        else { vkGetBufferMemoryRequirements(V.dev, g_mesh_arena.b, &rq); ai.allocationSize = rq.size; ai.memoryTypeIndex = vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
            VkMemoryAllocateFlagsInfo afl = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, NULL, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0}; if (V.has_bda) ai.pNext = &afl;
            if (vkAllocateMemory(V.dev, &ai, NULL, &g_mesh_arena.m) || vkBindBufferMemory(V.dev, g_mesh_arena.b, g_mesh_arena.m, 0)) { vkDestroyBuffer(V.dev, g_mesh_arena.b, NULL); g_mesh_arena.b = VK_NULL_HANDLE; g_mesh_arena.bad = 1; }
            else { g_mesh_arena.size = mb << 20; VKLOG("mesh emulation: %llu MB arena private to this submission slot", (unsigned long long)mb); } }
        if (g_mesh_arena.bad) VKLOG("[RED] mesh emulation: no arena (vkCreateBuffer / vkAllocateMemory failed); the outputs go to the submission's scratch memory");
    }
arena_ready:;
    if (!g_mesh_dump_on && g_mesh_arena.b && g_mesh_arena.used + n <= g_mesh_arena.size) { r.b = g_mesh_arena.b; r.off = g_mesh_arena.used; r.len = n; g_mesh_arena.used += n; return r; }
    if (g_mesh_arena.b && !g_mesh_arena.noted++) VKLOG("mesh emulation: the arena (%llu MB) is full this submission; the rest of its mesh draws use scratch memory (DM_VK_MESH_ARENA_MB)", (unsigned long long)(g_mesh_arena.size >> 20));
    g_mesh_alloc_p = vk_scratch(n, 256, &r.b, &r.off); r.len = n; return r;
}
static int mesh_kernels(void) {   // meshlaunch.comp and meshprep.comp: three storage buffers, 32 bytes of push constants
    if (g_mesh_k.launch || g_mesh_k.bad) return !g_mesh_k.bad;
    VkDescriptorSetLayoutBinding lb[3] = {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}, {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}, {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}};
    VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, 3, lb};
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 32};
    g_mesh_k.bad = 1;
    if (vkCreateDescriptorSetLayout(V.dev, &li, NULL, &g_mesh_k.dl)) return 0;
    void vk_dsl_register(VkDescriptorSetLayout l, const VkDescriptorSetLayoutBinding *b, uint32_t n); vk_dsl_register(g_mesh_k.dl, lb, 3);   // (vk_alloc_set counts its pool needs)
    VkPipelineLayoutCreateInfo pli = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &g_mesh_k.dl, 1, &pr};
    if (vkCreatePipelineLayout(V.dev, &pli, NULL, &g_mesh_k.pl)) return 0;
    const uint32_t *code[2] = {meshlaunch_comp_spv, meshprep_comp_spv}; size_t len[2] = {sizeof meshlaunch_comp_spv, sizeof meshprep_comp_spv}; VkPipeline *out[2] = {&g_mesh_k.launch, &g_mesh_k.prep};
    for (int i = 0; i < 2; i++) {
        VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, len[i], code[i]}; VkShaderModule sm;
        if (vkCreateShaderModule(V.dev, &mi, NULL, &sm)) return 0;
        VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, NULL, 0, {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", NULL}, g_mesh_k.pl, VK_NULL_HANDLE, -1};
        VkResult r = vkCreateComputePipelines(V.dev, V.pcache, 1, &ci, NULL, out[i]);
        if (!r && i == 0) {
            // Default specialization 0 keeps the general scan. Compile the
            // small-task path separately so it adds no registers to that scan.
            uint32_t small = 1; VkSpecializationMapEntry entry = {0, 0, sizeof small};
            VkSpecializationInfo spec = {1, &entry, sizeof small, &small};
            ci.stage.pSpecializationInfo = &spec;
            VkResult sr = vkCreateComputePipelines(V.dev, V.pcache, 1, &ci, NULL, &g_mesh_k.launch_small);
            if (sr) { g_mesh_k.launch_small = VK_NULL_HANDLE; VKLOG("mesh launch: small-task pipeline unavailable (%d); using the general scan", sr); }
        }
        vkDestroyShaderModule(V.dev, sm, NULL); vk_pipeline_cache_changed();   // (gfx_vk_pipeline_cache.inc: new entries to save)
        if (r) { *out[i] = VK_NULL_HANDLE; return 0; }
    }
    g_mesh_k.bad = 0; return 1;
}
static VkPipeline mesh_launch_pipeline(uint64_t indirect, uint32_t ntask) {
    // Direct draws wrote this exact logical task count into ctl[1]. Packing
    // changes dispatch dimensions, not that count. GPU-written counts retain
    // the general path; no CPU readback or prediction is used for selection.
    return !indirect && ntask <= 4 && g_mesh_k.launch_small ? g_mesh_k.launch_small : g_mesh_k.launch;
}
// Between the mesh emulation's own dispatches: what one wrote (shader stores, the header's update) is what the next dispatch, its indirect arguments or the draw's
// vertex fetch read; nothing else. DM_VK_MESH_BAR=1 (start-up; default on Turnip): that barrier alone, without the colour and depth caches' flush a full barrier costs (on Turnip a
// CCU flush per kernel, three kernels per mesh draw); 0: the full barrier as before. The sequence's first barrier (after the pass ends) stays full
static void mesh_bar(VkCommandBuffer cb) {
    static int on = -1; if (on < 0) { const char *e = getenv("DM_VK_MESH_BAR"); on = e && *e ? atoi(e) : V.turnip; if (on) VKLOG("mesh emulation: narrow barriers between its dispatches (DM_VK_MESH_BAR=1)"); }
    if (!on) { vk_img_barrier_all(cb); return; }
    VkMemoryBarrier b = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                         VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         0, 1, &b, 0, NULL, 0, NULL);
}
static void mesh_helper(VkCommandBuffer cb, VkPipeline p, const mesh_buf b[3], const uint32_t pc[8]) {   // one dispatch of a helper kernel over three buffers
    VkDescriptorSet set = vk_alloc_set(g_mesh_k.dl); VkDescriptorBufferInfo bi[3]; VkWriteDescriptorSet w[3];
    for (int i = 0; i < 3; i++) { bi[i] = (VkDescriptorBufferInfo){b[i].b, b[i].off, b[i].len}; w[i] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, (uint32_t)i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[i], NULL}; }
    vkUpdateDescriptorSets(V.dev, 3, w, 0, NULL);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_mesh_k.pl, 0, 1, &set, 0, NULL);
    vkCmdPushConstants(cb, g_mesh_k.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc); vkCmdDispatch(cb, 1, 1, 1); mesh_bar(cb);
}
static VkPipeline mesh_cpipe(vkshader_t *k) {   // the kernel's compute pipeline, from the dispatch cache (compute_build; (VkPipeline)1 when it failed)
    uint64_t ck[3] = {k->key, g_num_um, g_num_im};
    pthread_mutex_lock(&g_cpipe_mu); VkPipeline p = nvn_hm_get(&g_cpipes, ck); pthread_mutex_unlock(&g_cpipe_mu);
    if (!p) { p = compute_build_missed(k, ck[1], ck[2]); if (!ck[1] && !ck[2] && p != (void *)1) compute_met_note_st(k->key, k->stage);
        pthread_mutex_lock(&g_cpipe_mu); VkPipeline had = nvn_hm_get(&g_cpipes, ck); if (had) { if (p != (void *)1) vkDestroyPipeline(V.dev, p, NULL); p = had; } else nvn_hm_put(&g_cpipes, ck, p); pthread_mutex_unlock(&g_cpipe_mu); }
    return p;
}
static int mesh_kernel(VkCommandBuffer cb, int st, vkshader_t *k, const mesh_buf *ind, VkDeviceSize ind_at, uint32_t groups) {   // the task (st 3) or mesh (st 4) kernel: its set from the host's stage state, a dispatch
    uint32_t dofs[96]; VkDescriptorSet set = stage_set(st, k, dofs, NULL);
    VkPipeline p = mesh_cpipe(k); if (p == (VkPipeline)1) return 0;
    VkDescriptorSetLayout dsl[VK_NSETS] = {k->dsl}; VkPipelineLayout layout = vk_pipeline_layout(dsl, 1);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, (uint32_t)k->ndyn, dofs);
    void vk_pass_ts(int end, uint32_t w, uint32_t h, uint32_t fmt, uint32_t draws); vk_pass_ts(0, 0, 0, 0, 0);   // DM_VK_PASS_TIMES: the kernel timed as a dispatch
    if (k->mesh_packed) groups = (groups + 1) / 2;   // two workgroups a kernel workgroup (shader_meshpack.py); an indirect count was halved by meshprep.comp / meshlaunch.comp
    if (ind) vkCmdDispatchIndirect(cb, ind->b, ind->off + ind_at); else vkCmdDispatch(cb, groups, 1, 1);
    { extern uint64_t g_vk_pass_key; g_vk_pass_key = k->key; } vk_pass_ts(1, ind ? 0 : groups, (uint32_t)st, PT_DISPATCH, 1);
    static int cs_bar = -1;
    if (cs_bar < 0) { const char *e = getenv("DM_VK_MESH_BAR_CS"); cs_bar = e ? atoi(e) : 0; }
    if (cs_bar && st == 3) {
        VkMemoryBarrier b = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0, NULL, 0, NULL);
    } else {
        mesh_bar(cb);
    }
    return 1;
}
// A task-less indirect mesh draw's count is written by the GPU and has no bound here: its workgroups were capped at DM_VK_MESH_MAX (2048) and the rest dropped
// without a word. It is drawn as slices of up to DM_VK_MESH_MAX workgroups each, meshprep.comp giving each slice its part of the count. Every slice has buffers
// of the full capacity (4 slices of every such draw took Ocarina of Time's world load over the Odin's memory), so the number of slices follows the count the
// record holds now, which is the one the GPU wrote for an earlier frame (the record is pool memory, mapped here), with half as much again for growth, up to
// DM_VK_MESH_BATCHES (start-up, default 8). The log has each new highest count
static void mesh_draw_one(const p_draw *d, uint32_t batch);
// DM_VK_MESH_FW (start-up; default on with nx2android's Turnip, which has tu_x_fwmesh_draw): a mesh kernel with a firmware form (shader_meshwrap fw_key) is drawn
// through the Adreno 830's firmware mesh path (docs/ADRENO830_MESH.md): the firmware runs the kernel in chunks inside the pass, keeps each chunk's vertices on chip and
// draws them through the firmware form's pass-through stage. No vertex or index buffers, no mesh kernel dispatch nor barrier before the draw. A task shader's kernel and
// the launch list still run as compute; the firmware then draws the launch list's mesh workgroups (indirect: the launch header's counts)
static uint64_t g_mesh_fw;
// DM_VK_MESH_FW levels: 1 (the default) every mesh draw with a firmware form; 2 only those without a task shader and with a count known here; 3 without a task shader,
// indirect too; 0 none. Default 1 (the task shaders' hangs were the driver's on-chip area reaching into the VPC buffers: Mesa 24cb1acebe4)
int fwmesh_on(void) {
    static int on = -1; if (on < 0) { const char *e = getenv("DM_VK_MESH_FW"); on = V.tu_fwmesh && V.has_bda ? (e && *e ? atoi(e) : 0) : 0; VKLOG("mesh draws through the firmware mesh path: %s (DM_VK_MESH_FW)", on ? "on" : V.tu_fwmesh ? "off" : "no driver for it"); }
    return on;
}
vkshader_t *vk_shader_fwmesh(vkshader_t *ms); uint64_t vk_buf_gpu_addr(VkBuffer b); void vk_dq_call(VkCommandBuffer cb, void (*fn)(VkCommandBuffer, const void *), const void *arg, uint32_t n);
// Whether a mesh draw goes through the firmware path (1) or the emulation (0), decided before meshprep.comp / meshlaunch.comp write the launch header: its
// counts follow the kernel that reads them, and the firmware form is never packed while the emulation's kernel may be (shader_meshpack.py). A draw refused
// after the header was written took the emulation's kernel with the firmware form's counts: a packed kernel then ran twice its workgroups, reading launch
// entries past the count (at levels 2 and 3 every task draw went so, Ocarina of Time's grass among them)
static int fwmesh_can(const p_draw *d, vkshader_t *ts, vkshader_t *fwk) {
    uint32_t ncomp = fwk->mesh_ncomp ? fwk->mesh_ncomp : 1, stride = (ncomp * 4 + 15) / 16 * 16, nvec = stride / 16;
    static uint32_t maxvec; if (!maxvec) { const char *e = getenv("DM_VK_MESH_FW_MAXVEC"); maxvec = e && atoi(e) > 0 ? (uint32_t)atoi(e) : 16; }   // DM_VK_MESH_FW_MAXVEC=n (start-up): only kernels of up to n vec4s a vertex
    if (nvec > 16 || nvec > maxvec) return 0;
    { int lv = fwmesh_on(); if ((lv == 2 || lv == 3) && ts) return 0; if (lv == 2 && d->ind) return 0; }
    {   // DM_VK_MESH_FW_KEYS=k1,k2 (start-up, a diagnostic): only these mesh kernels (the emulation's keys) on the firmware path
        static uint64_t keys[32]; static int nk = -1; if (nk < 0) { nk = 0; const char *e = getenv("DM_VK_MESH_FW_KEYS");
            for (const char *q = e; q && *q && nk < 32; ) { char *end; uint64_t k = strtoull(q, &end, 16); if (end == q) break; keys[nk++] = k; q = *end == ',' ? end + 1 : end; } }
        if (nk) { uint64_t mk = fwk->key ^ 0x6A09E667F3BCC909ull; int hit = 0; for (int i = 0; i < nk; i++) hit |= keys[i] == mk; if (!hit) return 0; } }
    if ((ts || d->ind) && (!g_mesh_arena.b || !vk_buf_gpu_addr(g_mesh_arena.b))) return 0;   // (the counts are read by address: only the arena has one)
    if (mesh_cpipe(fwk) == (VkPipeline)1 || !fw_layout(fwk->dsl)) return 0;
    return 1;
}
static int fwmesh_draw(const p_draw *d, vkshader_t *ts, vkshader_t *fwk, vkshader_t *fwvs, const mesh_buf *launch, uint32_t count) {   // 1: drawn (or nothing to draw), 0: refused (after fwmesh_can: not expected)
    uint32_t ncomp = fwk->mesh_ncomp ? fwk->mesh_ncomp : 1, stride = (ncomp * 4 + 15) / 16 * 16, nvec = stride / 16;
    uint64_t ind = 0;
    if (ts || d->ind) { if (launch->b != g_mesh_arena.b) return 0;   // (only the arena has a device address: scratch has none)
        uint64_t a = vk_buf_gpu_addr(launch->b); if (!a) return 0; ind = a + launch->off; }   // the counts meshprep.comp / meshlaunch.comp wrote at the launch header's start
    VkPipeline cp = mesh_cpipe(fwk); if (cp == (VkPipeline)1) return 0;
    VkPipelineLayout cl = fw_layout(fwk->dsl); if (!cl) return 0;
    fwvs->fwmesh = 1;   // (its entry point: dm_fwmesh_vs)
    vkshader_t *vs0 = S.sh[0]; S.sh[0] = fwvs; g_draw_binst = 0; g_fs_buffer_mesh = 1;
    int ok = prepare_draw(4, 1);
    g_fs_buffer_mesh = 0; S.sh[0] = vs0;
    if (!ok) return 1;
    VkCommandBuffer cb = vk_cmd();
    VkVertexInputBindingDescription2EXT bd = {VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT, NULL, 0, stride, VK_VERTEX_INPUT_RATE_VERTEX, 1}; VkVertexInputAttributeDescription2EXT ad[16];
    for (uint32_t n = 0; n < nvec; n++) ad[n] = (VkVertexInputAttributeDescription2EXT){VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT, NULL, n, 0, VK_FORMAT_R32G32B32A32_UINT, 16 * n};
    vkCmdSetVertexInputEXT(cb, 1, &bd, nvec, ad); g_gd.valid = 0;   // (the next draw sets its dynamic state whole)
    uint32_t dofs[96]; VkDescriptorSet set = stage_set(4, fwk, dofs, NULL);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, cp); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, cl, 0, 1, &set, (uint32_t)fwk->ndyn, dofs);
    struct { uint32_t size, groups[3]; uint64_t indirect; uint32_t max_vertices, max_primitives, vertex_bytes, chunk; } fi = {sizeof fi, {ind ? 0 : count, 1, 1}, ind,
        fwk->mesh_max_v, fwk->mesh_max_p, fwk->mesh_max_v * stride, 0};
    vk_dq_call(cb, V.tu_fwmesh, &fi, sizeof fi);
    {   // each kernel's first firmware draw (with TU_X_FWMESH_LOG, Turnip logs the same kernels' sizes in order; a hang's last new one is the suspect)
        static uint64_t seen[512]; static uint32_t nseen; uint64_t mk = fwk->key ^ 0x6A09E667F3BCC909ull; int fresh = 1;
        for (uint32_t i = 0; i < nseen; i++) if (seen[i] == mk) { fresh = 0; break; }
        if (fresh && nseen < 512) { seen[nseen++] = mk; VKLOG("firmware mesh kernel %u: mesh %016llx task %016llx, %u vertices / %u primitives, %u components, %s", nseen, (unsigned long long)mk,
            ts ? (unsigned long long)ts->key : 0ull, fwk->mesh_max_v, fwk->mesh_max_p, ncomp, ind ? "indirect" : "direct"); } }
    if (!g_mesh_fw++) VKLOG("mesh draw through the firmware mesh path: mesh %016llx (%u vertices / %u primitives a workgroup, %u bytes a vertex)%s", (unsigned long long)fwk->key ^ 0x6A09E667F3BCC909ull,
        fwk->mesh_max_v, fwk->mesh_max_p, stride, ts ? ", after its task kernel" : d->ind ? ", indirect" : "");
    return 1;
}
// ---- fewer plants (DM_VK_MESH_LEAVE_OUT=<key>,<key>…, opt-in): task / mesh draws whose mesh shader is named, and that have no task shader, are left out. Ocarina of Time's
// Kokiri ferns, flowers and tree canopies are seven mesh pairs (a depth prepass and a colour mesh each; the list is nebadasSwifty's, Banana Native #167, MIT, as droidplay
// 4b11b0964 took it), the keys in the game's android.tsv comment; written anew for this backend. The trees stand bare, so it is off unless named
static uint64_t g_mlo_keys[32]; static int g_mlo_n = -1; static uint64_t g_mlo_left;
static int mesh_left_out(void) {
    if (g_mlo_n < 0) { g_mlo_n = 0; const char *e = getenv("DM_VK_MESH_LEAVE_OUT");
        for (const char *q = e; q && *q && g_mlo_n < 32; ) { char *end; uint64_t k = strtoull(q, &end, 16); if (end == q) break; if (k) g_mlo_keys[g_mlo_n++] = k; q = *end == ',' ? end + 1 : end; }
        if (g_mlo_n) VKLOG("task / mesh draws of %d mesh shaders are left out (DM_VK_MESH_LEAVE_OUT)", g_mlo_n); }
    if (!g_mlo_n || !S.sh[4]) return 0;
    if (S.sh[3] && S.sh[3]->mesh_kind == 1 && S.sh[4]->mesh_task) return 0;   // a task shader's payload: left as it is
    for (int i = 0; i < g_mlo_n; i++) if (g_mlo_keys[i] == S.sh[4]->key) {
        uint64_t n = ++g_mlo_left; if (n == 1 || (n >= 1024 && !(n & (n - 1)))) VKLOG("task / mesh draws left out: %llu (cumulative; DM_VK_MESH_LEAVE_OUT)", (unsigned long long)n);
        return 1; }
    return 0;
}
static void mesh_draw(const p_draw *d) {
    if (mesh_left_out()) return;
    static uint32_t batches, cap_m, top; if (!batches) { const char *e = getenv("DM_VK_MESH_BATCHES"); batches = e && atoi(e) > 0 ? (uint32_t)atoi(e) : 8; if (batches > 64) batches = 64;
        e = getenv("DM_VK_MESH_MAX"); cap_m = e && atoi(e) > 0 ? (uint32_t)atoi(e) : 2048; }
    vkshader_t *ts = S.sh[3]; int taskless = !(ts && ts->mesh_kind == 1 && S.sh[4] && S.sh[4]->mesh_task);
    uint32_t n = 1;
    if (d->ind && taskless) { VkBuffer rb; VkDeviceSize ro; uint32_t seen = vk_buf_at(d->ind, 8, &rb, &ro) ? *(const volatile uint32_t *)(uintptr_t)d->ind : 0;
        // the record holds an earlier frame's count: a camera turn can raise it past one and a half times that in a frame. The slices also cover the highest count
        // this mesh kernel has had (per key, 256 slots), so a count that comes back is not cut (OoT village pans, 2026-12-03)
        { static struct { uint64_t k; uint32_t hwm; } hw[256]; uint64_t mk = S.sh[4] ? S.sh[4]->key : 0; uint32_t h0 = (uint32_t)((mk ^ (mk >> 29)) & 255);
          for (int pr = 0; pr < 8; pr++) { uint32_t j = (h0 + pr) & 255; if (hw[j].k == mk) { if (seen > hw[j].hwm) hw[j].hwm = seen; else seen = hw[j].hwm; break; } if (!hw[j].k) { hw[j].k = mk; hw[j].hwm = seen; break; } } }
        uint64_t want = ((uint64_t)seen + seen / 2 + cap_m - 1) / cap_m; n = want < 1 ? 1 : want > batches ? batches : (uint32_t)want;
        if (seen > top) { top = seen; VKLOG("mesh draw without a task shader: indirect count %u (capacity %u a slice, %u slices%s); mesh %016llx fragment %016llx", seen, cap_m, n,
            want > batches ? ", NOT ENOUGH: DM_VK_MESH_BATCHES" : "", S.sh[4] ? (unsigned long long)S.sh[4]->key : 0ull, S.sh[1] ? (unsigned long long)S.sh[1]->key : 0ull); } }
    for (uint32_t b = 0; b < n; b++) { g_mesh_last_slice = b + 1 == n; mesh_draw_one(d, b); }
    g_mesh_last_slice = 1;
}
extern int vk_occ_queries_on(void);
enum { MESH_BATCH_MAX = 32 };
typedef struct {
    typeof(S) S_snap;
    mesh_buf ctl, taskout, launch, vtx, idx;
    vkshader_t *vs;
    int prim;
    int batched_cs;
    int has_prep, has_upd;
    VkDescriptorSet prep_set; uint32_t prep_pc[8];
    uint32_t upd_hdr[MESH_HDR];
    int has_ts, ts_ind;
    VkPipeline ts_pipe; VkPipelineLayout ts_layout; VkDescriptorSet ts_set;
    uint32_t ts_ndyn, ts_dofs[96], ts_groups;
    int has_launch;
    VkPipeline launch_pipe; VkDescriptorSet launch_set; uint32_t launch_pc[8];
    int ms_ind;
    VkPipeline ms_pipe; VkPipelineLayout ms_layout; VkDescriptorSet ms_set;
    uint32_t ms_ndyn, ms_dofs[96], ms_groups;
} mesh_batch_entry_t;
static mesh_batch_entry_t *g_mb;
static uint64_t g_mb_draws, g_mb_flushes, g_mb_last_f, g_mb_why[80];
static int mesh_batch_max(void) {
    static int m = -1;
    if (m < 0) { const char *e = getenv("DM_VK_MESH_BATCH_MAX"); m = e && atoi(e) > 0 ? atoi(e) : MESH_BATCH_MAX; if (m > MESH_BATCH_MAX) m = MESH_BATCH_MAX; }
    return m;
}
static int mesh_batch_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("DM_VK_MESH_BATCH"); on = e ? atoi(e) : 0; if (on) VKLOG("mesh emulation: pre-pass compute batching enabled (DM_VK_MESH_BATCH=%d)", on); }
    return on;
}
static VkDescriptorSet mesh_helper_set(const mesh_buf b[3]) {
    VkDescriptorSet set = vk_alloc_set(g_mesh_k.dl); VkDescriptorBufferInfo bi[3]; VkWriteDescriptorSet w[3];
    for (int i = 0; i < 3; i++) { bi[i] = (VkDescriptorBufferInfo){b[i].b, b[i].off, b[i].len}; w[i] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, (uint32_t)i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[i], NULL}; }
    vkUpdateDescriptorSets(V.dev, 3, w, 0, NULL);
    return set;
}
// DM_VK_MESH_DROPS (start-up, on unless =0; claude-neon-cont 2026-12-03): every task / indirect mesh draw's launch-header word 9 (the mesh workgroups meshlaunch.comp
// dropped over DM_VK_MESH_MAX) is copied into a host-visible ring and summed once its submission completed; the log has the totals every 600 presents.
// The zero-dropout rule (no grass or foliage lost) reads "dropped 0" here. Costs one barrier and a 4-byte copy per batch / draw: measurement runs only
enum { MDROP_N = 65536 };
static struct { VkBuffer b; VkDeviceMemory m; volatile uint32_t *p; uint64_t fence[MDROP_N]; uint64_t w, r, draws, dropped, hit, maxd; int on, bad; } g_md;
static int mesh_drops_on(void) {
    if (!g_md.on) { const char *e = getenv("DM_VK_MESH_DROPS"); g_md.on = !(e && !atoi(e)) ? 1 : -1; }   // on unless DM_VK_MESH_DROPS=0
    if (g_md.on < 0 || g_md.bad) return 0;
    if (!g_md.b) {
        VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, (VkDeviceSize)MDROP_N * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
        VkMemoryRequirements rq; void *p = NULL;
        if (vkCreateBuffer(V.dev, &bi, NULL, &g_md.b)) { g_md.bad = 1; return 0; }
        vkGetBufferMemoryRequirements(V.dev, g_md.b, &rq);
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, rq.size, vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0)};
        if (vkAllocateMemory(V.dev, &ai, NULL, &g_md.m) || vkBindBufferMemory(V.dev, g_md.b, g_md.m, 0) || vkMapMemory(V.dev, g_md.m, 0, VK_WHOLE_SIZE, 0, &p)) { g_md.bad = 1; VKLOG("[RED] mesh drops: no readback buffer"); return 0; }
        g_md.p = p; VKLOG("mesh drops: launch-header drop counts read back for every task / indirect mesh draw (DM_VK_MESH_DROPS=1)");
    }
    return 1;
}
static void mesh_drops_poll(void) {   // (each submission start: slots whose submission completed)
    if (g_md.on <= 0 || !g_md.p) return;
    uint64_t done = vk_fence_done();
    while (g_md.r < g_md.w && g_md.fence[g_md.r % MDROP_N] <= done) { uint32_t v = g_md.p[g_md.r % MDROP_N]; g_md.draws++; g_md.dropped += v; if (v) g_md.hit++; if (v > g_md.maxd) g_md.maxd = v; g_md.r++;
        if (v) { static unsigned nred; if (nred < 40 || !(nred & (nred - 1))) VKLOG("[RED] mesh draw dropped %u mesh workgroups over its capacity at present %llu (%llu dropped in %llu draws so far; DM_VK_MESH_MAX)", v, (unsigned long long)g_tex_frame, (unsigned long long)g_md.dropped, (unsigned long long)g_md.hit); nred++; } }
    static uint64_t last; if (g_tex_frame >= last + 600) { last = g_tex_frame;
        VKLOG("mesh drops up to present %llu: %llu workgroups dropped in %llu of %llu task / indirect mesh draws (most %llu in one draw)", (unsigned long long)g_tex_frame,
              (unsigned long long)g_md.dropped, (unsigned long long)g_md.hit, (unsigned long long)g_md.draws, (unsigned long long)g_md.maxd); }
}
static void mesh_drops_copy(VkCommandBuffer cb, const mesh_buf *launch, int barrier) {
    if (barrier) { VkMemoryBarrier b = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &b, 0, NULL, 0, NULL); }
    if (g_md.w - g_md.r >= MDROP_N) return;   // (ring full: the oldest not yet read; skipped, not counted)
    uint64_t slot = g_md.w % MDROP_N; g_md.fence[slot] = mtl_last_fence() + 1;
    VkBufferCopy c = {launch->off + 9 * 4, slot * 4, 4}; vkCmdCopyBuffer(cb, launch->b, g_md.b, 1, &c); g_md.w++;
}
static void mesh_batch_flush(int why) {
    if (!g_mb_n || g_mb_flushing) return;
    if (why >= 0 && why < 80) g_mb_why[why]++;
    g_mb_flushing = 1;
    int n = g_mb_n; g_mb_n = 0;
    g_mb_flushes++; g_mb_draws += (uint64_t)n;
    if (g_mb[0].batched_cs) {
        static int mb_inpass = -1; if (mb_inpass < 0) { const char *e = getenv("DM_VK_MESH_INPASS"); mb_inpass = V.turnip && e && atoi(e); }
        if (mb_inpass && S.pass_open == 1) { if (vk_sub_open()) { void vk_ubd_land(VkCommandBuffer cb); vk_ubd_land(vk_cmd_peek()); } }
        else vk_end_pass_land();
        VkCommandBuffer cb = vk_cmd();
        if (mesh_pp_on()) {
            VkMemoryBarrier wb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, 0, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &wb, 0, NULL, 0, NULL);
        }
        int any_s1 = 0, any_ts = 0, any_launch = 0;
        VkPipeline cur_p = VK_NULL_HANDLE;
        for (int i = 0; i < n; i++) {
            mesh_batch_entry_t *e = &g_mb[i];
            if (e->has_prep) {
                if (cur_p != g_mesh_k.prep) { vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_mesh_k.prep); cur_p = g_mesh_k.prep; }
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_mesh_k.pl, 0, 1, &e->prep_set, 0, NULL);
                vkCmdPushConstants(cb, g_mesh_k.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, e->prep_pc);
                vkCmdDispatch(cb, 1, 1, 1); any_s1 = 1;
            } else if (e->has_upd) {
                vkCmdUpdateBuffer(cb, e->launch.b, e->launch.off, sizeof e->upd_hdr, e->upd_hdr); any_s1 = 1;
            }
        }
        if (any_s1) {
            VkMemoryBarrier b = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                                 VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT};
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0, 1, &b, 0, NULL, 0, NULL);
        }
        for (int i = 0; i < n; i++) {
            mesh_batch_entry_t *e = &g_mb[i];
            if (!e->has_ts) continue;
            if (cur_p != e->ts_pipe) { vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, e->ts_pipe); cur_p = e->ts_pipe; }
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, e->ts_layout, 0, 1, &e->ts_set, e->ts_ndyn, e->ts_dofs);
            if (e->ts_ind) vkCmdDispatchIndirect(cb, e->launch.b, e->launch.off + 12 * 4);
            else vkCmdDispatch(cb, e->ts_groups, 1, 1);
            any_ts = 1;
        }
        if (any_ts) {
            VkMemoryBarrier b = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0, NULL, 0, NULL);
        }
        for (int i = 0; i < n; i++) {
            mesh_batch_entry_t *e = &g_mb[i];
            if (!e->has_launch) continue;
            if (cur_p != e->launch_pipe) { vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, e->launch_pipe); cur_p = e->launch_pipe; }
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_mesh_k.pl, 0, 1, &e->launch_set, 0, NULL);
            vkCmdPushConstants(cb, g_mesh_k.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, e->launch_pc);
            vkCmdDispatch(cb, 1, 1, 1); any_launch = 1;
        }
        if (any_launch) {
            VkMemoryBarrier b = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT,
                                 VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT};
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0, 1, &b, 0, NULL, 0, NULL);
        }
        if (mesh_drops_on()) { int first = 1; for (int i = 0; i < n; i++) if (g_mb[i].has_launch || g_mb[i].has_prep) { mesh_drops_copy(cb, &g_mb[i].launch, first); first = 0; } }
        for (int i = 0; i < n; i++) {
            mesh_batch_entry_t *e = &g_mb[i];
            if (cur_p != e->ms_pipe) { vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, e->ms_pipe); cur_p = e->ms_pipe; }
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, e->ms_layout, 0, 1, &e->ms_set, e->ms_ndyn, e->ms_dofs);
            if (e->ms_ind) vkCmdDispatchIndirect(cb, e->launch.b, e->launch.off);
            else vkCmdDispatch(cb, e->ms_groups, 1, 1);
        }
        { static int s4b = -1; if (s4b < 0) { const char *e = getenv("DM_VK_MESH_BAR_CS"); s4b = e ? atoi(e) : 0; }
          if (s4b >= 2) {
              VkMemoryBarrier b = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT,
                                   VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT};
              vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 1, &b, 0, NULL, 0, NULL);
          } else {
              mesh_bar(cb);
          } }
        S.bound_pipe = VK_NULL_HANDLE;
    }
    static typeof(S) saved_S;
    saved_S = S;
    size_t pass_off = offsetof(typeof(S), pass_open);
    int occ_q = vk_occ_queries_on();
    for (int i = 0; i < n; i++) {
        mesh_batch_entry_t *e = &g_mb[i];
        memcpy(&S, &e->S_snap, pass_off);
        g_ubo_gen[0]++; g_ubo_gen[1]++; g_ssbo_gen[0]++; g_ssbo_gen[1]++;
        g_memo_push++; g_fd.ok = 0;
        g_mesh.ctl = e->ctl; g_mesh.taskout = e->taskout; g_mesh.vtx = e->vtx; g_mesh.idx = e->idx; g_mesh.launch = e->launch;
        S.sh[0] = e->vs; g_draw_binst = 0; g_fs_buffer_mesh = 1;
        int ok = prepare_draw(e->prim, 1);
        g_fs_buffer_mesh = 0;
        if (ok) {
            VkCommandBuffer cb = vk_cmd(); int g_ok = draw_allowed();
            bc_index(cb, e->idx.b, e->idx.off, VK_INDEX_TYPE_UINT32);
            if (!(dbg_draw() & 1) && g_ok) {
                if (occ_q) vk_occ_draw();
                vkCmdDrawIndexedIndirect(cb, e->launch.b, e->launch.off + 16, 1, 20);
            }
        }
    }
    memcpy(&S, &saved_S, pass_off);
    g_ubo_gen[0]++; g_ubo_gen[1]++; g_ssbo_gen[0]++; g_ssbo_gen[1]++;
    g_memo_push++; g_fd.ok = 0;
    if (mesh_pp_on() && g_mesh_arena.b) {
        VkDeviceSize half = (g_mesh_arena.size / 2) & ~255ull;
        g_mesh_pp_half ^= 1;
        g_mesh_arena.used = g_mesh_pp_half ? half : 0;
    }
    g_mb_flushing = 0;
}
static void mesh_draw_one(const p_draw *d, uint32_t batch) {
    vkshader_t *ts = S.sh[3], *ms = S.sh[4];
    if (!mesh_emu_on()) { g_mesh_skipped++; VKRED_ONCE(160, "task / mesh draw skipped (DM_VK_MESH_EMU=0)"); return; }
    if (ts && ts->mesh_kind != 1) ts = NULL;
    if (!ms || ms->mesh_kind != 2) { g_mesh_skipped++; VKRED_ONCE(161, "task / mesh draw without its mesh kernel in the bundle (task %016llx mesh %016llx): skipped", ts ? (unsigned long long)ts->key : 0ull, ms ? (unsigned long long)ms->key : 0ull); return; }
    if (veg_cut(ms->key) && !(ts && ts->mesh_kind == 1 && ms->mesh_task)) { if (!(g_veg_cut_n++ & 4095)) VKLOG("lower vegetation: %llu mesh draws left out", (unsigned long long)g_veg_cut_n); return; }   // Lower vegetation (as Grok's 039240cb2 DM_VK_MESH_LEAVE_OUT: a task shader's payload is left as it is)
    if (ms->mesh_task && !ts) { g_mesh_skipped++; VKRED_ONCE(162, "mesh shader %016llx expects a task shader the program has not: skipped", (unsigned long long)ms->key); return; }
    if (!ms->mesh_task) ts = NULL;
    vkshader_t *vs = vk_shader_mesh_vs(ms);
    if (!vs) { g_mesh_skipped++; VKRED_ONCE(163, "mesh shader %016llx has no pass-through vertex shader in the bundle: skipped", (unsigned long long)ms->key); return; }
    if (!mesh_kernels()) { g_mesh_skipped++; VKRED_ONCE(164, "mesh emulation: the helper kernels failed to build: task / mesh draws skipped"); return; }
    vkshader_t *fwk = fwmesh_on() ? vk_shader_fwmesh(ms) : NULL, *fwvs = fwk ? vk_shader_mesh_vs(fwk) : NULL;   // the firmware form and its pass-through stage
    if (!fwvs) fwk = NULL;
    if (fwk && !fwmesh_can(d, ts && ts->mesh_kind == 1 && ms->mesh_task ? ts : NULL, fwk)) fwk = NULL;   // (before the launch header's counts are written for it)
    if (!d->ind && d->count <= 0) return;
    static uint32_t cap_m, cap_t; if (!cap_m) { const char *e = getenv("DM_VK_MESH_MAX"); cap_m = e && atoi(e) > 0 ? (uint32_t)atoi(e) : 2048; e = getenv("DM_VK_MESH_MAX_TASKS"); cap_t = e && atoi(e) > 0 ? (uint32_t)atoi(e) : 4096; }
    uint32_t count = d->ind ? 0 : (uint32_t)d->count, first = d->ind ? 0 : (uint32_t)d->first, verts = ms->mesh_verts ? ms->mesh_verts : 3, ipw = ms->mesh_max_p * verts;
    static uint32_t m_per_t; if (!m_per_t) { const char *e = getenv("DM_VK_MESH_PER_TASK"); m_per_t = e && atoi(e) > 0 ? (uint32_t)atoi(e) : 0; }
    uint32_t ntask = ts ? (d->ind ? cap_t : count) : 0;
    uint32_t nmesh = ts ? ((m_per_t && !d->ind && (uint64_t)ntask * m_per_t < cap_m) ? ntask * m_per_t : cap_m) : (d->ind ? cap_m : count);
    { static int adapt = -1; if (adapt < 0) { const char *e = getenv("DM_VK_MESH_ADAPT"); adapt = e && atoi(e) > 0; if (adapt) VKLOG("mesh emulation: adaptive taskless indirect capacity enabled (DM_VK_MESH_ADAPT=1)"); }
      if (adapt && !ts && d->ind) {
          VkBuffer rb_; VkDeviceSize ro_;
          uint32_t seen = vk_buf_at(d->ind, 8, &rb_, &ro_) ? *(const volatile uint32_t *)(uintptr_t)d->ind : 0;
          static struct { uint64_t k; uint32_t hwm; } htab[256];
          uint32_t idx_ = (uint32_t)((ms->key ^ (ms->key >> 17)) & 255);
          uint32_t hwm = seen;
          for (int probe = 0; probe < 8; probe++) {
              uint32_t j = (idx_ + probe) & 255;
              if (htab[j].k == ms->key) { if (seen > htab[j].hwm) htab[j].hwm = seen; hwm = htab[j].hwm; break; }
              if (!htab[j].k) { htab[j].k = ms->key; htab[j].hwm = seen; hwm = seen; break; }
          }
          uint32_t want = hwm ? (hwm * 2u) : 128u;
          uint32_t p2 = 64u; while (p2 < want && p2 < cap_m) p2 <<= 1;
          if (p2 > cap_m) p2 = cap_m;
          nmesh = p2;
      } }
    uint32_t pay = ts ? ts->mesh_pay : ms->mesh_pay;
    if (!ntask && !nmesh) return;
    // DM_VK_MESH_INPASS=1 (start-up; Turnip with nx2android's in-pass dispatches, buffer updates and copies): an open pass stays open, the deferred updates land in
    // it and the kernels run in it (the driver renders that pass in sysmem and fences each dispatch); otherwise the pass ends before them and begins again after
    // (live since 2026-11-27: read at each mesh draw, so one run can compare both; the log says each change)
    static int inpass = -1; { const char *e = getenv("DM_VK_MESH_INPASS"); int v = V.turnip && e && atoi(e); if (v != inpass) { if (inpass >= 0 || v) VKLOG("mesh emulation: kernels %s (DM_VK_MESH_INPASS=%d)", v ? "inside the open pass" : "outside the pass", v); inpass = v; } }
    if (inpass && S.pass_open == 1) { if (vk_sub_open()) { VkCommandBuffer vk_cmd_peek(void); void vk_ubd_land(VkCommandBuffer cb); vk_ubd_land(vk_cmd_peek()); } }
    else if (mesh_batch_on() < 2 || !g_mb_n) vk_end_pass_land();   // close pass + land pending UBO updates before stage_set
    VkCommandBuffer cb = vk_cmd();
    // the buffers: control words (host-written; an indirect draw's record copied in by meshprep.comp), the task payloads, the launch list, the vertices and indices
    mesh_buf ctl; uint32_t *cw = vk_scratch(64, 256, &ctl.b, &ctl.off); ctl.len = 64; memset(cw, 0, 64); cw[0] = first; cw[1] = ts ? ntask : nmesh;
    // DM_VK_MESH_DUMP=n (live): the next n draws with a task shader keep their buffers in host-visible scratch; three submissions later the log has what the kernels wrote
    static struct { uint64_t epoch, mk, tk, frame; int pass; uint32_t ntask, nmesh, pay, ncomp, maxv, ipw; const uint32_t *t, *l, *v, *i; } md[16]; static int nmd, md_left;
    { const char *e = getenv("DM_VK_MESH_DUMP"); if (e && atoi(e) > 0 && !md_left && !nmd) { md_left = atoi(e) > 16 ? 16 : atoi(e); setenv("DM_VK_MESH_DUMP", "0", 1); } }
    for (int q = 0; q < nmd; q++) if (md[q].epoch && vk_fence_done() >= md[q].epoch) {   // (epoch: the fence of the submission that ran the kernels)
        const uint32_t *L = md[q].l, *T = md[q].t; const float *Vf = (const float *)md[q].v; uint32_t tot = L[0] < md[q].nmesh ? L[0] : md[q].nmesh, nz = 0, sum = 0, mx = 0;
        for (uint32_t t = 0; t < md[q].ntask; t++) { uint32_t c = T[t * md[q].pay + 1]; if (c) nz++; sum += c; if (c > mx) mx = c; }
        VKLOG("mesh dump: task %016llx mesh %016llx pass %d: header %u %u %u %u | %u %u %u %u %u | dropped %u; payload %u words, %u of %u tasks launch (sum %u, most %u); payload[0] %08x %08x %08x %08x %08x %08x %08x %08x",
              (unsigned long long)md[q].tk, (unsigned long long)md[q].mk, md[q].pass, L[0], L[1], L[2], L[3], L[4], L[5], L[6], L[7], L[8], L[9], md[q].pay, nz, md[q].ntask, sum, mx, T[0], T[1], T[2], T[3], T[4], T[5], T[6], T[7]);
        uint32_t nv = tot * md[q].maxv, w0 = 0, nan = 0, in = 0, zero = 0; float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
        for (uint32_t k = 0; k < nv; k++) { const float *P = Vf + (size_t)k * md[q].ncomp; if (P[0] != P[0] || P[1] != P[1] || P[3] != P[3]) { nan++; continue; } if (P[0] == 0 && P[1] == 0 && P[2] == 0 && P[3] == 0) { zero++; continue; } if (P[3] <= 0) { w0++; continue; }
            float x = P[0] / P[3], y = P[1] / P[3], z = P[2] / P[3]; if (x >= -1 && x <= 1 && y >= -1 && y <= 1) in++; if (x < lo[0]) lo[0] = x; if (x > hi[0]) hi[0] = x; if (y < lo[1]) lo[1] = y; if (y > hi[1]) hi[1] = y; if (z < lo[2]) lo[2] = z; if (z > hi[2]) hi[2] = z; }
        VKLOG("mesh dump:   %u workgroups, %u vertices: %u all-zero, %u NaN, %u w<=0, %u on screen; ndc x %g..%g y %g..%g z %g..%g", tot, nv, zero, nan, w0, in, lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]);
        for (uint32_t g = 0; g < 3 && g < tot; g++) { uint32_t wg = g == 0 ? 0 : g == 1 ? tot / 2 : tot - 1; const float *P = Vf + (size_t)wg * md[q].maxv * md[q].ncomp; const uint32_t *I = md[q].i + (size_t)wg * md[q].ipw;
            VKLOG("mesh dump:   workgroup %u (task %u, launch %u): v0 %g %g %g %g  v1 %g %g %g %g  v2 %g %g %g %g; indices %u %u %u %u %u %u .. last %u %u %u", wg, L[16 + 2 * wg], L[17 + 2 * wg], P[0], P[1], P[2], P[3],
                  P[md[q].ncomp], P[md[q].ncomp + 1], P[md[q].ncomp + 2], P[md[q].ncomp + 3], P[2 * md[q].ncomp], P[2 * md[q].ncomp + 1], P[2 * md[q].ncomp + 2], P[2 * md[q].ncomp + 3], I[0], I[1], I[2], I[3], I[4], I[5], I[md[q].ipw - 3], I[md[q].ipw - 2], I[md[q].ipw - 1]);
            for (uint32_t v = 0; v < 4 && v < md[q].maxv; v++) { char b[1024]; int n = 0; const uint32_t *U = (const uint32_t *)P + (size_t)v * md[q].ncomp; for (uint32_t c = 0; c < md[q].ncomp && n < 980; c++) n += snprintf(b + n, sizeof b - n, " %08x", U[c]); VKLOG("mesh dump:     wg %u v%u:%s", wg, v, b); } }
        md[q].epoch = 0; int any = 0; for (int z = 0; z < nmd; z++) any |= md[z].epoch != 0; if (!any && !md_left) { nmd = 0; g_mesh_dump_on = 0; } }
    int md_this = ts && md_left > 0;
    if (md_this) { const char *f = getenv("DM_VK_MESH_DUMP_MESH"); char h[20]; snprintf(h, sizeof h, "%016llx", (unsigned long long)ms->key); if (f && *f && !strstr(f, h)) md_this = 0; }   // DM_VK_MESH_DUMP_MESH=key,key: only those mesh shaders
    if (md_this) g_mesh_dump_on = 1;
    { VkDeviceSize z[4] = {ts ? (VkDeviceSize)ntask * pay * 4 : 256, MESH_HDR_BYTES + (VkDeviceSize)nmesh * 8, (VkDeviceSize)nmesh * ms->mesh_max_v * (ms->mesh_ncomp ? ms->mesh_ncomp : 1) * 4, (VkDeviceSize)nmesh * ipw * 4}, t = 0;
      for (int i = 0; i < 4; i++) t += z[i] ? (z[i] + 255) & ~255ull : 256; mesh_reserve(t); }
    mesh_buf taskout = mesh_alloc(ts ? (VkDeviceSize)ntask * pay * 4 : 256); const uint32_t *md_t = g_mesh_alloc_p; mesh_buf launch = mesh_alloc(MESH_HDR_BYTES + (VkDeviceSize)nmesh * 8); const uint32_t *md_l = g_mesh_alloc_p;
    mesh_buf vtx = mesh_alloc((VkDeviceSize)nmesh * ms->mesh_max_v * (ms->mesh_ncomp ? ms->mesh_ncomp : 1) * 4); const uint32_t *md_v = g_mesh_alloc_p; mesh_buf idx = mesh_alloc((VkDeviceSize)nmesh * ipw * 4); const uint32_t *md_i = g_mesh_alloc_p;
    if (fwk && (ts || d->ind) && launch.b != g_mesh_arena.b) fwk = NULL;   // (the arena was full: scratch has no device address for the firmware's counts)
    if (md_this && md_t && md_l && md_v && md_i && nmd < 16) { md_left--; md[nmd].frame = g_tex_frame; md[nmd].epoch = mtl_last_fence() + 1; md[nmd].mk = ms->key; md[nmd].tk = ts->key; md[nmd].pass = g_sub_pass; md[nmd].ntask = ntask; md[nmd].nmesh = nmesh; md[nmd].pay = pay;
        md[nmd].ncomp = ms->mesh_ncomp ? ms->mesh_ncomp : 1; md[nmd].maxv = ms->mesh_max_v; md[nmd].ipw = ipw; md[nmd].t = md_t; md[nmd].l = md_l; md[nmd].v = md_v; md[nmd].i = md_i; nmd++; }
    if (mesh_batch_on() >= 2 && !fwk && !g_mesh_dump_on && !g_pd_draw_mode && !g_mrt_active && !S.sh[2] && !S.rast_discard && !(S.sh[1] && shader_wmem(S.sh[1])) && !pass_journal_row()) {
        if (!g_mb) g_mb = calloc(MESH_BATCH_MAX, sizeof *g_mb);
        if (g_mb) {
            VkBuffer rb = VK_NULL_HANDLE; VkDeviceSize ro = 0;
            if (d->ind && !vk_buf_at(d->ind, 8, &rb, &ro)) { g_mesh_skipped++; VKRED_ONCE(165, "DrawMeshTasksIndirect record outside the memory pools: skipped"); return; }
            g_mesh.ctl = ctl; g_mesh.taskout = taskout; g_mesh.launch = launch; g_mesh.vtx = vtx; g_mesh.idx = idx;
            VkPipeline ts_p = VK_NULL_HANDLE, ms_p = mesh_cpipe(ms);
            if (ms_p == (VkPipeline)1) { g_mesh_skipped++; return; }
            if (ts) { ts_p = mesh_cpipe(ts); if (ts_p == (VkPipeline)1) { g_mesh_skipped++; return; } }
            mesh_batch_entry_t *e = &g_mb[g_mb_n++];
            memset(e, 0, sizeof *e);
            e->batched_cs = 1; e->S_snap = S; e->ctl = ctl; e->taskout = taskout; e->launch = launch; e->vtx = vtx; e->idx = idx; e->vs = vs;
            e->prim = verts == 3 ? 4 : verts == 2 ? 1 : 0;
            if (d->ind) {
                mesh_buf rec = {rb, ro & ~255ull, (ro & 255) + 8};
                uint32_t pc[8] = {(uint32_t)(ro & 255) / 4, ts ? cap_t : cap_m, ts != NULL, ipw, ts ? 0 : batch, (ts && ts->mesh_packed) | (!ts && ms->mesh_packed) << 1, (uint32_t)g_mesh_last_slice};
                e->has_prep = 1; e->prep_set = mesh_helper_set((mesh_buf[3]){rec, ctl, launch}); memcpy(e->prep_pc, pc, 32);
            } else if (!ts) {
                uint32_t hdr[MESH_HDR] = {nmesh, 1, 1, 0, nmesh * ipw, 1, 0, 0, 0, 0, 0, 0, nmesh, 1, 1, 0};
                e->has_upd = 1; memcpy(e->upd_hdr, hdr, sizeof hdr);
            }
            if (ts) {
                VkDescriptorSetLayout tdsl[VK_NSETS] = {ts->dsl};
                e->has_ts = 1; e->ts_pipe = ts_p; e->ts_layout = vk_pipeline_layout(tdsl, 1);
                e->ts_set = stage_set(3, ts, e->ts_dofs, NULL); e->ts_ndyn = (uint32_t)ts->ndyn;
                e->ts_ind = d->ind != 0; e->ts_groups = ts->mesh_packed ? (ntask + 1) / 2 : ntask;
                uint32_t lpc[8] = {pay, nmesh, ipw, ms->mesh_packed};
                VkPipeline lp = mesh_launch_pipeline(d->ind, ntask);
                if (lp == g_mesh_k.launch_small) g_mesh_launch_small_n++; else g_mesh_launch_general_n++;
                e->has_launch = 1; e->launch_pipe = lp; e->launch_set = mesh_helper_set((mesh_buf[3]){ctl, taskout, launch}); memcpy(e->launch_pc, lpc, 32);
            }
            VkDescriptorSetLayout mdsl[VK_NSETS] = {ms->dsl};
            e->ms_pipe = ms_p; e->ms_layout = vk_pipeline_layout(mdsl, 1);
            e->ms_set = stage_set(4, ms, e->ms_dofs, NULL); e->ms_ndyn = (uint32_t)ms->ndyn;
            e->ms_ind = (ts != NULL) || (d->ind != 0); e->ms_groups = ms->mesh_packed ? (nmesh + 1) / 2 : nmesh;
            if (!vk_occ_queries_on()) vk_occ_draw();
            g_mesh_draws++;
            if (g_mb_n >= mesh_batch_max()) mesh_batch_flush(72);
            return;
        }
    }
    if (d->ind) {   // {count, first} at a game address: meshprep.comp copies it into ctl and the header's dispatch arguments
        VkBuffer rb; VkDeviceSize ro; if (!vk_buf_at(d->ind, 8, &rb, &ro)) { g_mesh_skipped++; VKRED_ONCE(165, "DrawMeshTasksIndirect record outside the memory pools: skipped"); return; }
        mesh_buf rec = {rb, ro & ~255ull, (ro & 255) + 8}; uint32_t pc[8] = {(uint32_t)(ro & 255) / 4, ts ? cap_t : cap_m, ts != NULL, ipw, ts ? 0 : batch, (ts && ts->mesh_packed) | (!ts && (fwk ? fwk : ms)->mesh_packed) << 1, (uint32_t)g_mesh_last_slice};
        mesh_helper(cb, g_mesh_k.prep, (mesh_buf[3]){rec, ctl, launch}, pc);
        if (!ts && mesh_drops_on()) mesh_drops_copy(cb, &launch, 1);
    } else if (!ts) {   // no task: the header is known here
        uint32_t hdr[MESH_HDR] = {nmesh, 1, 1, 0, nmesh * ipw, 1, 0, 0, 0, 0, 0, 0, nmesh, 1, 1, 0}; vkCmdUpdateBuffer(cb, launch.b, launch.off, sizeof hdr, hdr); mesh_bar(cb);
    }
    g_mesh.ctl = ctl; g_mesh.taskout = taskout; g_mesh.launch = launch; g_mesh.vtx = vtx; g_mesh.idx = idx;
    if (ts) {
        if (!mesh_kernel(cb, 3, ts, d->ind ? &launch : NULL, 12 * 4, ntask)) { g_mesh_skipped++; return; }
        uint32_t pc[8] = {pay, nmesh, ipw, (fwk ? fwk : ms)->mesh_packed};
        VkPipeline launch_pipeline = mesh_launch_pipeline(d->ind, ntask);
        if (launch_pipeline == g_mesh_k.launch_small) g_mesh_launch_small_n++; else g_mesh_launch_general_n++;
        mesh_helper(cb, launch_pipeline, (mesh_buf[3]){ctl, taskout, launch}, pc);
        if (mesh_drops_on()) mesh_drops_copy(cb, &launch, 1);
    }
    if (fwk && fwmesh_draw(d, ts, fwk, fwvs, &launch, count ? count : nmesh)) { g_mesh_draws++; return; }   // (refused: the emulation's kernel and draw below)
    if (!mesh_kernel(cb, 4, ms, ts || d->ind ? &launch : NULL, 0, nmesh)) { g_mesh_skipped++; return; }
    S.bound_pipe = VK_NULL_HANDLE;
    if (mesh_batch_on() && !fwk && !g_mesh_dump_on && !g_pd_draw_mode && !g_mrt_active && !S.sh[2] && !S.rast_discard && !(S.sh[1] && shader_wmem(S.sh[1])) && !pass_journal_row()) {
        if (!g_mb) g_mb = calloc(MESH_BATCH_MAX, sizeof *g_mb);
        if (g_mb) {
            mesh_batch_entry_t *e = &g_mb[g_mb_n++];
            e->batched_cs = 0; e->S_snap = S; e->ctl = ctl; e->taskout = taskout; e->launch = launch; e->vtx = vtx; e->idx = idx; e->vs = vs;
            e->prim = verts == 3 ? 4 : verts == 2 ? 1 : 0;
            if (!vk_occ_queries_on()) vk_occ_draw();
            g_mesh_draws++;
            if (g_mb_n >= mesh_batch_max()) mesh_batch_flush(72);
            return;
        }
    }
    if (g_mb_n) mesh_batch_flush(73);
    // the draw: the pass-through vertex shader in the vertex stage, the program's fragment stage as it is, an indexed indirect draw of the header's arguments
    vkshader_t *vs0 = S.sh[0]; S.sh[0] = vs; g_draw_binst = 0;
    g_fs_buffer_mesh = 1;
    int prim = verts == 3 ? 4 : verts == 2 ? 1 : 0, ok = prepare_draw(prim, 1);
    g_fs_buffer_mesh = 0;
    S.sh[0] = vs0;
    if (ok && g_pd_draw_mode) pass_dump_draw_geometry("mesh", prim, d->first, 0, 0, 0, -1);
    if (ok) pass_journal_draw("mesh", count, 1, d->ind, vs->key, ts ? ts->key : 0, ms->key);
    if (ok) { cb = vk_cmd(); int g_ok = draw_allowed(); bc_index(cb, idx.b, idx.off, VK_INDEX_TYPE_UINT32);
        if (!(dbg_draw() & 1) && g_ok) {
            if (pass_journal_row()) VKLOG("pd journal: mesh-emitted present=%llu submission=%llu pass=%d draw=%d task-groups=%u mesh-capacity=%u indirect-buffer=%p offset=%llu",
                (unsigned long long)g_tex_frame, (unsigned long long)g_set_epoch, g_sub_pass - 1, g_draw_i - 1, ntask, nmesh, (void *)launch.b, (unsigned long long)(launch.off + 16));
            vk_occ_draw(); vkCmdDrawIndexedIndirect(cb, launch.b, launch.off + 16, 1, 20); pass_dump_draw_checkpoint("mesh", count, 1, d->ind, vs->key, ts ? ts->key : 0, ms->key);
            if(g_mrt_active){VKLOG("Flat observer mesh issued: vs=%016llx fs=%016llx mesh=%016llx task=%016llx groups=%u capacity=%u index-buffer=%p offset=%llu indirect-buffer=%p offset=%llu",
                (unsigned long long)vs->key,(unsigned long long)S.sh[1]->key,(unsigned long long)ms->key,ts?(unsigned long long)ts->key:0ull,
                ntask,nmesh,(void*)idx.b,(unsigned long long)idx.off,(void*)launch.b,(unsigned long long)(launch.off+16));
                mrt_after_draw(0,0,(uint64_t)(uintptr_t)idx.b);}
        } }
    if(g_mrt_active)mrt_abort();
    { static int left = -1; const char *ml = getenv("DM_VK_MESH_LOG"); if (ml && atoi(ml) > 0 && left < 0) left = atoi(ml); if (left > 0) { left--;   // DM_VK_MESH_LOG=n (live): the next n mesh draws, each with its keys and pass
        VKLOG("mesh log: present %llu pass %d %ux%u: task %016llx mesh %016llx vs %016llx (outs %#x) fragment %016llx (ins %#x) workgroups %u%s", (unsigned long long)g_tex_frame, g_sub_pass - 1, S.pass_w, S.pass_h, ts ? (unsigned long long)ts->key : 0ull, (unsigned long long)ms->key,
              (unsigned long long)vs->key, vs->out_locs, S.sh[1] ? (unsigned long long)S.sh[1]->key : 0ull, S.sh[1] ? S.sh[1]->in_locs : 0, nmesh, ok ? "" : " [not prepared]");
        { char b[900]; int n = 0; n += snprintf(b + n, sizeof b - n, "arena %llu scr %d%d%d%d launch %llu ind %llx count %d first %d", (unsigned long long)g_mesh_arena.used, md_t != NULL, md_l != NULL, md_v != NULL, md_i != NULL, (unsigned long long)launch.off, (unsigned long long)d->ind, d->count, d->first);
          if (d->ind && vk_pool_of(d->ind, 1)) n += snprintf(b + n, sizeof b - n, " rec %u %u", ((const volatile uint32_t *)(uintptr_t)d->ind)[0], ((const volatile uint32_t *)(uintptr_t)d->ind)[1]);
          for (int st = 3; st <= 4; st++) { for (int r = 0; r < 4; r++) { uint64_t a = S.ssbo[st][r].addr; if (!a) continue; n += snprintf(b + n, sizeof b - n, " | s%d.%d %llx+%llx", st, r, (unsigned long long)a, (unsigned long long)S.ssbo[st][r].size);
                if (vk_pool_of(a, 1)) { const volatile uint32_t *w = (const volatile uint32_t *)(uintptr_t)a; n += snprintf(b + n, sizeof b - n, " %08x %08x %08x %08x", w[0], w[1], w[2], w[3]); } }
              for (int r = 0; r < 6; r++) { uint64_t a = S.ubo[st][r].addr; if (!a) continue; n += snprintf(b + n, sizeof b - n, " | u%d.%d %llx+%llx", st, r, (unsigned long long)a, (unsigned long long)S.ubo[st][r].size); } }
          VKLOG("mesh log:   %s", b);
          n = 0; for (int st = 1; st <= 4; st += 3) for (int r = 0; r < 8; r++) { uint64_t a = S.ubo[st][r].addr, z = S.ubo[st][r].size; if (!a) continue; uint32_t h = 2166136261u; if (z <= 65536 && vk_pool_of(a, 1) && vk_pool_of(a + z - 1, 1)) for (uint64_t q = 0; q < z; q++) h = (h ^ ((const volatile uint8_t *)(uintptr_t)a)[q]) * 16777619u;
              n += snprintf(b + n, sizeof b - n, " U%d.%d %llx+%llx #%08x", st, r, (unsigned long long)a, (unsigned long long)z, h); }
          for (int r = 0; r < 32; r++) if (S.tex[1][r]) n += snprintf(b + n, sizeof b - n, " t%d=%llx", r, (unsigned long long)S.tex[1][r]);
          VKLOG("mesh log:   %s", b); }
        if (!left) setenv("DM_VK_MESH_LOG", "0", 1); } }
    if (g_mesh_draws++ < 8 || g_mesh_draws % 2000 == 0 || g_tracing || g_x_tracepass >= 0)
        VKLOG("mesh draw %llu: task %016llx (%u workgroups%s) → mesh %016llx (up to %u workgroups of %u vertices / %u primitives, %u components) → up to %u primitives; fragment %016llx%s%s", (unsigned long long)g_mesh_draws, ts ? (unsigned long long)ts->key : 0ull,
              ts ? ntask : 0, d->ind ? ", indirect" : "", (unsigned long long)ms->key, nmesh, ms->mesh_max_v, ms->mesh_max_p, ms->mesh_ncomp, nmesh * ms->mesh_max_p, S.sh[1] ? (unsigned long long)S.sh[1]->key : 0ull,
              S.sh[2] ? " through a per-vertex geometry shader" : "", ok ? "" : " [draw not prepared]");
}

// ---------------- copies and clears ----------------
static VkImageSubresourceLayers sub_of(vkimg_t *im, const view_t *v, int has_v, int z) {
    uint32_t lv = has_v && v->set_levels ? v->base_level : 0, ly = has_v && v->set_layers ? v->min_layer : 0;
    int layered = im->layers > 1;
    return (VkImageSubresourceLayers){im->aspect & VK_IMAGE_ASPECT_COLOR_BIT ? VK_IMAGE_ASPECT_COLOR_BIT : (im->aspect & VK_IMAGE_ASPECT_DEPTH_BIT ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_STENCIL_BIT), lv, ly + (layered ? (uint32_t)z : 0), 1};
}
static void copy_b2t(const p_copy_b2t *c, int to_texture) {
    vk_end_pass_land();
    vkimg_t *im = vk_tex(c->tex); const vkfmt_t *f = vk_fmt(c->tex->d.format);
    if (!im || !f) return;
    int zc_tex_wants(const void *, uint64_t); if (to_texture && zc_tex_wants((const void *)(uintptr_t)c->src, 1)) { void dm_codec_pool_gpu_read(uint64_t, uint64_t); dm_codec_pool_gpu_read(c->src, 1); }   // a picture slot read by the GPU: the codec's CPU path fills it
    { static int lin_diag = -1; if (lin_diag < 0) { const char *e = getenv("DM_VK_LIN_DIAG"); lin_diag = e && atoi(e); }   // (gfx_vk_tex.c: the same switch)
      static uint64_t seen[16]; static int nseen;
      if (lin_diag && c->tex->d.width >= 960 && nseen < 16) { int k = 0; while (k < nseen && seen[k] != c->tex->serial) k++;
        if (k == nseen) { seen[nseen++] = c->tex->serial;
            VKLOG("buffer %s texture copy: texture ser=%llu %ux%u nvn format %#x flags %#x, buffer %#llx, region %d,%d %ux%u, row stride %lld image stride %lld",
                  to_texture ? "→" : "←", (unsigned long long)c->tex->serial, c->tex->d.width, c->tex->d.height, c->tex->d.format, c->tex->d.flags, (unsigned long long)c->src,
                  c->r.xoffset, c->r.yoffset, (unsigned)c->r.width, (unsigned)c->r.height, (long long)S.row_stride, (long long)S.image_stride); } } }
    if (im->aspect & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) {   // (droidplay-core 59278b091's remainder) one aspect is copied, pitched by the guest's
        // texel, where NVN's depth-stencil layouts pack the aspects into each texel and Vulkan writes each aspect tightly at its own size: logged once per format and
        // direction, so a run shows whether a game copies depth or stencil between buffers and textures before the per-aspect conversion is written
        static uint32_t seen[32]; static int nseen; uint32_t id = c->tex->d.format << 1 | (uint32_t)to_texture; int k = 0; while (k < nseen && seen[k] != id) k++;
        if (k == nseen && nseen < 32) { seen[nseen++] = id; VkImageAspectFlags ca = sub_of(im, &c->view, c->has_view, c->r.zoffset).aspectMask;
            VKLOG("depth-stencil buffer %s texture copy: nvn format %#x (vk format %d, %u bytes a texel), texture %ux%u, region %ux%ux%d, row stride %lld; the image has %s%s%s, "
                  "the %s aspect alone is copied, in Vulkan's per-aspect layout (not NVN's packed one; said once per format and direction)", to_texture ? "→" : "←", c->tex->d.format, (int)f->vk,
                  f->bpb, c->tex->d.width, c->tex->d.height, (unsigned)c->r.width, (unsigned)(c->r.height ? c->r.height : 1), c->r.depth ? c->r.depth : 1, (long long)S.row_stride,
                  im->aspect & VK_IMAGE_ASPECT_DEPTH_BIT ? "depth" : "", (im->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) && (im->aspect & VK_IMAGE_ASPECT_STENCIL_BIT) ? " and " : "",
                  im->aspect & VK_IMAGE_ASPECT_STENCIL_BIT ? "stencil" : "", ca & VK_IMAGE_ASPECT_DEPTH_BIT ? "depth" : "stencil"); } }
    VkBuffer b; VkDeviceSize o;
    if (im->promoted) { VKRED_ONCE(172, "buffer ↔ texture copy of an image promoted for image stores (nvn format %#x, %ux%u): skipped, its texels are not the guest's layout", c->tex->d.format, c->tex->d.width, c->tex->d.height); return; }
    vk_pool_tag = "buffer-texture copy"; if (!vk_buf_at(c->src, 1, &b, &o)) { VKRED_ONCE(70, "buffer of a buffer ↔ texture copy outside the memory pools"); return; }
    VkCommandBuffer cb = vk_cmd_for_full_bar(); vk_tex_prepare(cb, im); vk_img_barrier_all(cb);
    unsigned bw = f->bw ? f->bw : 1, bh = f->bh ? f->bh : 1;
    uint32_t rowlen = S.row_stride > 0 && f->bpb ? (uint32_t)(S.row_stride / f->bpb) * bw : 0;
    uint32_t imgh = S.image_stride > 0 && S.row_stride > 0 ? (uint32_t)(S.image_stride / S.row_stride) * bh : 0;
    int layered = im->layers > 1, depth = c->r.depth ? c->r.depth : 1;
    VkBufferImageCopy r = {o, rowlen, imgh, sub_of(im, &c->view, c->has_view, c->r.zoffset), {c->r.xoffset, c->r.yoffset, layered ? 0 : c->r.zoffset},
                           {(uint32_t)c->r.width, (uint32_t)(c->r.height ? c->r.height : 1), layered ? 1 : (uint32_t)depth}};
    if (layered) r.imageSubresource.layerCount = (uint32_t)depth;
    if (f->dec) {   // a BC format the device lacks (gfx_vk_tex.c bc_decode): the blocks decoded on the CPU from the buffer's memory as the replay reaches the copy
        if (!to_texture) { VKRED_ONCE(71, "copy of a BC texture decoded on the CPU into a buffer: skipped"); return; }
        uint32_t w = (uint32_t)c->r.width, h = (uint32_t)(c->r.height ? c->r.height : 1), nz = (uint32_t)depth;
        size_t pitch = S.row_stride > 0 ? (size_t)S.row_stride : (size_t)((w + 3) / 4) * f->bpb, slice = S.image_stride > 0 ? (size_t)S.image_stride : pitch * ((h + 3) / 4), out = (size_t)w * h * f->dbpp;
        VkBuffer sb; VkDeviceSize so; uint8_t *p = vk_scratch(out * nz, 16, &sb, &so);
        for (uint32_t z = 0; z < nz; z++) vk_bc_decode(f, (const uint8_t *)(uintptr_t)c->src + z * slice, pitch, w, h, 1, p + z * out);
        b = sb; r.bufferOffset = so; r.bufferRowLength = 0; r.bufferImageHeight = 0;
    }
    if (g_watch_off >= 0) { char w[96]; snprintf(w, sizeof w, "buffer copy %s (buffer %#llx, %dx%d)", to_texture ? "destination" : "source", (unsigned long long)c->src, c->r.width, c->r.height); vk_watch(im, w); }
    if (to_texture) { vkCmdCopyBufferToImage(cb, b, im->img, VK_IMAGE_LAYOUT_GENERAL, 1, &r); im->gpu_w = 1; }
    else { vkCmdCopyImageToBuffer(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, b, 1, &r);
        void vk_gpu_wrote(uint64_t a, uint64_t n); vkpool_t *p = vk_pool_peek(c->src, 1); vk_gpu_wrote(c->src, p ? p->hi - c->src : 1); vk_readback_unknown(); }   // (to the pool's end: the copy's extent in memory is not worked out here)
    vk_img_barrier_all(cb);
}
// Scaled copies of depth and stencil: Adreno blits no depth-stencil format (Pokémon Legends: Arceus copies its 1920x1080 D24S8 depth to a 480x270 one, which stayed unwritten), so each
// aspect goes image → buffer, through dm/android/shaders/depthscale.comp (the nearest texel), buffer → image. Two device buffers kept from copy to copy, grown when a region needs more
#include "depthscale_comp.spv.h"
static struct { VkPipeline p; VkPipelineLayout pl; VkDescriptorSetLayout dl; VkDescriptorPool dp; VkBuffer b[2]; VkDeviceMemory m[2]; VkDeviceSize n[2]; VkDescriptorSet set; int bad; } g_dsc;
static int dsc_init(void) {
    if (g_dsc.p || g_dsc.bad) return !g_dsc.bad;
    VkDescriptorSetLayoutBinding lb[2] = {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}, {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}};
    VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, 2, lb};
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 20};
    VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 128};
    VkDescriptorPoolCreateInfo pi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, 64, 1, &ps};
    VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof depthscale_comp_spv, depthscale_comp_spv}; VkShaderModule sm = VK_NULL_HANDLE;
    if (vkCreateDescriptorSetLayout(V.dev, &li, NULL, &g_dsc.dl) || vkCreateDescriptorPool(V.dev, &pi, NULL, &g_dsc.dp) || vkCreateShaderModule(V.dev, &mi, NULL, &sm)) { g_dsc.bad = 1; return 0; }
    VkPipelineLayoutCreateInfo pli = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &g_dsc.dl, 1, &pr};
    VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, NULL, 0, {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", NULL}};
    if (vkCreatePipelineLayout(V.dev, &pli, NULL, &g_dsc.pl) || (ci.layout = g_dsc.pl, vkCreateComputePipelines(V.dev, VK_NULL_HANDLE, 1, &ci, NULL, &g_dsc.p))) g_dsc.bad = 1;
    vkDestroyShaderModule(V.dev, sm, NULL);
    if (g_dsc.bad) VKLOG("[RED] the scaled depth copy's compute pipeline could not be made");
    return !g_dsc.bad;
}
static int dsc_buf(int i, VkDeviceSize n) {   // buffer i holds at least n bytes
    if (g_dsc.n[i] >= n) return 1;
    if (g_dsc.b[i]) vk_defer_free_buffer(g_dsc.b[i], g_dsc.m[i]);
    g_dsc.b[i] = VK_NULL_HANDLE; g_dsc.n[i] = 0; g_dsc.set = VK_NULL_HANDLE; n = n < (1u << 20) ? 1u << 20 : n + n / 2;
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, n, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
    if (vkCreateBuffer(V.dev, &bi, NULL, &g_dsc.b[i])) return 0;
    VkMemoryRequirements rq; vkGetBufferMemoryRequirements(V.dev, g_dsc.b[i], &rq);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, rq.size, vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)};
    if (vkAllocateMemory(V.dev, &ai, NULL, &g_dsc.m[i])) { vkDestroyBuffer(V.dev, g_dsc.b[i], NULL); g_dsc.b[i] = VK_NULL_HANDLE; return 0; }
    vkBindBufferMemory(V.dev, g_dsc.b[i], g_dsc.m[i], 0); g_dsc.n[i] = n;
    return 1;
}
static int depth_scale(VkCommandBuffer cb, vkimg_t *s, vkimg_t *d, VkImageSubresourceLayers ss, VkImageSubresourceLayers ds, const p_copy_t2t *k) {   // 1: copied
    if (s->fmt != d->fmt || !(s->aspect & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) || s->aspect != d->aspect || !dsc_init()) return 0;
    uint32_t sw = (uint32_t)k->sr.width, sh = (uint32_t)k->sr.height, dw = (uint32_t)k->dr.width, dh = (uint32_t)k->dr.height;
    for (int a = 0; a < 2; a++) {
        VkImageAspectFlags as = a ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT; if (!(s->aspect & as)) continue;
        uint32_t bytes = a ? 1 : s->fmt == VK_FORMAT_D16_UNORM ? 0 : 4; if (!bytes) return 0;   // (16-bit depth: two texels a word, not handled)
        if (!dsc_buf(0, ((VkDeviceSize)sw * sh * bytes + 3) & ~3ull) || !dsc_buf(1, ((VkDeviceSize)dw * dh * bytes + 3) & ~3ull)) return 0;
        if (!g_dsc.set) {
            VkDescriptorSetAllocateInfo sa = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, g_dsc.dp, 1, &g_dsc.dl};
            if (vkAllocateDescriptorSets(V.dev, &sa, &g_dsc.set)) { g_dsc.set = VK_NULL_HANDLE; VKRED_ONCE(76, "scaled depth copy: no descriptor set left"); return 0; }
            VkDescriptorBufferInfo bi[2] = {{g_dsc.b[0], 0, VK_WHOLE_SIZE}, {g_dsc.b[1], 0, VK_WHOLE_SIZE}};
            VkWriteDescriptorSet w[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, g_dsc.set, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[0], NULL},
                                         {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, g_dsc.set, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[1], NULL}};
            vkUpdateDescriptorSets(V.dev, 2, w, 0, NULL);
        }
        VkImageSubresourceLayers sl = ss, dl = ds; sl.aspectMask = as; dl.aspectMask = as;
        VkBufferImageCopy r = {0, 0, 0, sl, {k->sr.xoffset, k->sr.yoffset, 0}, {sw, sh, 1}};
        vkCmdCopyImageToBuffer(cb, s->img, VK_IMAGE_LAYOUT_GENERAL, g_dsc.b[0], 1, &r); vk_img_barrier_all(cb);
        uint32_t pc[5] = {sw, sh, dw, dh, bytes}, n = bytes == 4 ? dw * dh : (dw * dh + 3) / 4, groups = (n + 63) / 64, gx = groups < 65535 ? groups : 65535, gy = (groups + gx - 1) / gx;
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_dsc.p);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_dsc.pl, 0, 1, &g_dsc.set, 0, NULL);
        vkCmdPushConstants(cb, g_dsc.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
        vkCmdDispatch(cb, gx, gy, 1); vk_img_barrier_all(cb);
        VkBufferImageCopy w = {0, 0, 0, dl, {k->dr.xoffset, k->dr.yoffset, 0}, {dw, dh, 1}};
        vkCmdCopyBufferToImage(cb, g_dsc.b[1], d->img, VK_IMAGE_LAYOUT_GENERAL, 1, &w); vk_img_barrier_all(cb);
    }
    S.bound_pipe = VK_NULL_HANDLE;   // the compute pipeline took the bind point the replay's dispatches use
    return 1;
}
enum { CF_MIRROR_X = 4, CF_MIRROR_Y = 8 };   // NVNcopyFlags (copy_t2t)
static void copy_t2t(const p_copy_t2t *c) {
    vk_end_pass();
    vkimg_t *s = vk_tex(c->src), *d = vk_tex(c->dst);
    if (!s || !d) return;
    vk_watch(s, "copy source"); vk_watch(d, "copy destination");
    VkCommandBuffer cb = vk_cmd_for_full_bar(); vk_tex_prepare(cb, s); vk_tex_prepare(cb, d); vk_img_barrier_all(cb);
    VkImageSubresourceLayers ss = sub_of(s, &c->sv, c->has_sv, c->sr.zoffset), ds = sub_of(d, &c->dv, c->has_dv, c->dr.zoffset);
    // Vulkan refuses (vkEndCommandBuffer fails for the whole submission) a region outside either image or a blit the format cannot do: regions are clipped
    // to both images' levels, a copy with nothing left is skipped
    int32_t sw = (int32_t)(s->w >> ss.mipLevel ? s->w >> ss.mipLevel : 1), sh = (int32_t)(s->h >> ss.mipLevel ? s->h >> ss.mipLevel : 1);
    int32_t dw = (int32_t)(d->w >> ds.mipLevel ? d->w >> ds.mipLevel : 1), dh = (int32_t)(d->h >> ds.mipLevel ? d->h >> ds.mipLevel : 1);
    p_copy_t2t k = *c; c = &k; d->gpu_w = 1;
    // NVNcopyFlags: LINEAR_FILTER 1, ENGINE_2D 2 (nothing to do here), MIRROR_X 4, MIRROR_Y 8, MIRROR_Z 0x10: a mirrored copy is a blit with the destination's offsets
    // swapped. Pokémon Sword 1.3.2 captures its picture for a door's fade with MIRROR_Y (its lower-left origin image turned over) and draws it back; copied
    // unmirrored, the fade showed the room upside down for 7 frames (Odin 2, 2026-11-13)
    int mir = (int)(k.flags & (CF_MIRROR_X | CF_MIRROR_Y));
    if (k.flags & ~(DM_COPY_RESOLVE | 1u | 2u | CF_MIRROR_X | CF_MIRROR_Y)) VKRED_ONCE(77, "texture copy flags %#x: mirror Z (or an unknown bit) not done", k.flags & ~DM_COPY_RESOLVE);
    if (k.sr.height <= 0) k.sr.height = 1; if (k.dr.height <= 0) k.dr.height = 1;
    if (ss.mipLevel >= s->levels || ds.mipLevel >= d->levels || k.sr.xoffset < 0 || k.sr.yoffset < 0 || k.dr.xoffset < 0 || k.dr.yoffset < 0 || k.sr.xoffset >= sw || k.sr.yoffset >= sh || k.dr.xoffset >= dw || k.dr.yoffset >= dh) {
        VKRED_ONCE(72, "texture copy outside its images (src %dx%d @%d,%d of %dx%d level %u, dst %dx%d @%d,%d of %dx%d level %u): skipped", c->sr.width, c->sr.height, c->sr.xoffset, c->sr.yoffset, sw, sh, ss.mipLevel,
                   c->dr.width, c->dr.height, c->dr.xoffset, c->dr.yoffset, dw, dh, ds.mipLevel); vk_img_barrier_all(cb); return; }
    int same = k.sr.width == k.dr.width && k.sr.height == k.dr.height;
    if (k.sr.xoffset + k.sr.width > sw) { VKRED_ONCE(73, "texture copy source region clipped to its image"); k.sr.width = sw - k.sr.xoffset; if (same) k.dr.width = k.sr.width; }
    if (k.sr.yoffset + k.sr.height > sh) { VKRED_ONCE(73, "texture copy source region clipped to its image"); k.sr.height = sh - k.sr.yoffset; if (same) k.dr.height = k.sr.height; }
    if (k.dr.xoffset + k.dr.width > dw) { VKRED_ONCE(74, "texture copy destination region clipped to its image"); k.dr.width = dw - k.dr.xoffset; if (same) k.sr.width = k.dr.width; }
    if (k.dr.yoffset + k.dr.height > dh) { VKRED_ONCE(74, "texture copy destination region clipped to its image"); k.dr.height = dh - k.dr.yoffset; if (same) k.sr.height = k.dr.height; }
    if (k.sr.width <= 0 || k.sr.height <= 0 || k.dr.width <= 0 || k.dr.height <= 0) { vk_img_barrier_all(cb); return; }
    if (!(c->flags & DM_COPY_RESOLVE) && (mir || !(k.sr.width == k.dr.width && k.sr.height == k.dr.height && s->fmt == d->fmt))) {   // a blit: both formats must allow it (and linear filtering)
        VkFormatProperties sp, dp; vkGetPhysicalDeviceFormatProperties(V.pd, s->fmt, &sp); vkGetPhysicalDeviceFormatProperties(V.pd, d->fmt, &dp);
        if (!(sp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT) || !(dp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT) || (s->aspect != d->aspect)) {
            if (depth_scale(cb, s, d, ss, ds, &k)) return;
            VKRED_ONCE(75, "texture blit between formats %d → %d that cannot be blitted (%dx%d → %dx%d, present %llu): skipped", s->fmt, d->fmt, k.sr.width, k.sr.height, k.dr.width, k.dr.height, (unsigned long long)g_tex_frame); vk_img_barrier_all(cb); return; }
        if (!(sp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) || (s->aspect & ~VK_IMAGE_ASPECT_COLOR_BIT)) k.flags &= ~1u;   // nearest where linear is not allowed
    }
    if (!mir && s == d && !memcmp(&ss, &ds, sizeof ss) && k.sr.xoffset == k.dr.xoffset && k.sr.yoffset == k.dr.yoffset && k.sr.width == k.dr.width && k.sr.height == k.dr.height && k.sr.zoffset == k.dr.zoffset) {
        vk_img_barrier_all(cb); return; }   // a copy of a region onto itself (two textures over the same storage): nothing to do, and Vulkan forbids overlapping copies
    if (c->flags & DM_COPY_RESOLVE) {
        VkImageResolve r = {ss, {c->sr.xoffset, c->sr.yoffset, 0}, ds, {c->dr.xoffset, c->dr.yoffset, 0}, {(uint32_t)c->sr.width, (uint32_t)c->sr.height, 1}};
        vkCmdResolveImage(cb, s->img, VK_IMAGE_LAYOUT_GENERAL, d->img, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
    } else if (!mir && c->sr.width == c->dr.width && c->sr.height == c->dr.height && s->fmt == d->fmt) {
        VkImageCopy r = {ss, {c->sr.xoffset, c->sr.yoffset, s->layers > 1 ? 0 : c->sr.zoffset}, ds, {c->dr.xoffset, c->dr.yoffset, d->layers > 1 ? 0 : c->dr.zoffset},
                         {(uint32_t)c->sr.width, (uint32_t)(c->sr.height ? c->sr.height : 1), s->layers > 1 ? 1 : (uint32_t)(c->sr.depth ? c->sr.depth : 1)}};
        vkCmdCopyImage(cb, s->img, VK_IMAGE_LAYOUT_GENERAL, d->img, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
    } else {
        VkImageBlit r = {ss, {{c->sr.xoffset, c->sr.yoffset, 0}, {c->sr.xoffset + c->sr.width, c->sr.yoffset + (c->sr.height ? c->sr.height : 1), 1}},
                         ds, {{c->dr.xoffset, c->dr.yoffset, 0}, {c->dr.xoffset + c->dr.width, c->dr.yoffset + (c->dr.height ? c->dr.height : 1), 1}}};
        if (mir & CF_MIRROR_X) { int32_t x = r.dstOffsets[0].x; r.dstOffsets[0].x = r.dstOffsets[1].x; r.dstOffsets[1].x = x; }
        if (mir & CF_MIRROR_Y) { int32_t y = r.dstOffsets[0].y; r.dstOffsets[0].y = r.dstOffsets[1].y; r.dstOffsets[1].y = y; }
        vkCmdBlitImage(cb, s->img, VK_IMAGE_LAYOUT_GENERAL, d->img, VK_IMAGE_LAYOUT_GENERAL, 1, &r, (c->flags & 1) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);
    }
    vk_img_barrier_all(cb);
    g_bar_since_pass = 1;
}
static void clear_tex(const p_clear_tex *c) {
    vk_end_pass();
    vkimg_t *im = vk_tex(c->tex); if (!im) return;
    const int x_bopt = 3;
    VkCommandBuffer cb = x_bopt >= 1 ? vk_cmd() : vk_cmd_for_full_bar(); vk_tex_prepare(cb, im);
    VkImageSubresourceLayers l = sub_of(im, &c->view, c->has_view, c->r.zoffset);
    VkImageSubresourceRange rg = {l.aspectMask, l.mipLevel, 1, l.baseArrayLayer, im->layers > 1 ? (uint32_t)(c->r.depth ? c->r.depth : 1) : 1};
    if (!(im->aspect & VK_IMAGE_ASPECT_COLOR_BIT)) rg.aspectMask = im->aspect;
    if (x_bopt >= 1) {
        VkImageMemoryBarrier ib = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                                   VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im->img, rg};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &ib);
    } else vk_img_barrier_all(cb);
    im->gpu_w = 1;
    if (c->r.xoffset || c->r.yoffset || (uint32_t)c->r.width < (im->w >> l.mipLevel) || (uint32_t)c->r.height < (im->h >> l.mipLevel)) VKRED_ONCE(71, "partial texture clear: the whole level is cleared");
    if (im->aspect & VK_IMAGE_ASPECT_COLOR_BIT) { VkClearColorValue v; memcpy(&v, c->c.u, 16); vkCmdClearColorImage(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, &v, 1, &rg); }
    else { VkClearDepthStencilValue v = {c->c.f[0], c->c.u[1]}; vkCmdClearDepthStencilImage(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, &v, 1, &rg); }
    if (x_bopt >= 1) {
        VkImageMemoryBarrier ib2 = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                                    VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im->img, rg};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0, NULL, 1, &ib2);
    } else { vk_img_barrier_all(cb); g_bar_since_pass = 1; }
}

// ---------------- the record walker ----------------
static int rt_same(const p_set_rt *r) {   // the targets the open pass draws into already
    int n = r->n > 8 ? 8 : r->n; if (n != S.rt_n) return 0;
    for (int i = 0; i < n; i++) {
        int has = r->color[i] != NULL && r->color[i]->magic == MAGIC('T', 'E', 'X', 0);
        if (has != S.rt_has_col[i] || (has && memcmp(r->color[i], &S.rt_col[i], sizeof S.rt_col[i]))) return 0;
        if (r->has_cview[i] != S.rt_has_cview[i] || (r->has_cview[i] && memcmp(&r->cview[i], &S.rt_cview[i], sizeof S.rt_cview[i]))) return 0;
    }
    int hd = r->depth != NULL && r->depth->magic == MAGIC('T', 'E', 'X', 0);
    if (hd != S.rt_has_dep || (hd && memcmp(r->depth, &S.rt_dep, sizeof S.rt_dep))) return 0;
    if (r->has_dview != S.rt_has_dview || (r->has_dview && memcmp(&r->dview, &S.rt_dview, sizeof S.rt_dview))) return 0;
    return 1;
}
// ---------------- shadows left out, a player's choice (DM_VK_SKIP_SHADOWS=1 with DM_VK_SHADOW_RT=<W>x<H> | square<N>, start-up) ----------------
// The draws of a pass with no colour target and a depth target of the named shape (<W>x<H>, or square<N>: any square one of N or more) are dropped at replay, before
// any of their work (pipelines, descriptor sets, the GPU's): no shadows, and a cheaper frame for a GPU-bound scene. The game's own clears of the map still run, so it
// holds the value the game clears it to and every lookup reads "nothing in front": the scene is lit as if nothing cast a shadow. Decided once per OP_SET_RT, not per draw.
// To find a game's shadow maps: DM_VK_SHADOW_RT=list logs the first 16 depth-only target shapes the game sets (size, NVN format, serial), and drops nothing.
// The idea is droidplay-core 648a3758c's (Divinity on a OnePlus Pad 3: the shadow passes were 915 of 2,094 draws and 3.4 of 11.5 ms of pass time on the GPU); here
// with the shape from the environment only, as our profiles have no vk_shadow_rt key
static int g_sh_on = -1, g_sh_list, g_sh_rt;   // −1: not looked at yet; list mode; the render targets set now are a shadow map's
static uint32_t g_sh_w, g_sh_h, g_sh_sq;   // the shadow map's size, or (g_sh_sq) the least side of a square one
static uint64_t g_sh_skipped, g_sh_sets;   // draws dropped, and the times a shadow map was set as the target
static void shadow_load(void) {
    const char *e = getenv("DM_VK_SKIP_SHADOWS"), *r = getenv("DM_VK_SHADOW_RT"); unsigned a, b; char tail;
    g_sh_on = 0;
    if (r && !strcmp(r, "list")) { g_sh_list = 1; VKLOG("DM_VK_SHADOW_RT=list: the first 16 depth-only target shapes are logged, nothing is dropped"); return; }
    if (!(e && *e == '1')) return;
    if (r && sscanf(r, "square%u%c", &a, &tail) == 1 && a) { g_sh_sq = a; g_sh_w = g_sh_h = 0; }
    else if (r && sscanf(r, "%ux%u%c", &a, &b, &tail) == 2 && a && b) { g_sh_w = a; g_sh_h = b; g_sh_sq = 0; }
    else { VKLOG("[RED] DM_VK_SKIP_SHADOWS=1: shadows stay, as DM_VK_SHADOW_RT (%s) is not <W>x<H> or square<N> (DM_VK_SHADOW_RT=list finds the shapes)", r ? r : "not set"); return; }
    g_sh_on = 1;
    VKLOG("DM_VK_SKIP_SHADOWS=1: the draws of depth-only passes on %s targets are left out: no shadows", r);
}
static int shadow_rt(const p_set_rt *rt) {   // OP_SET_RT: whether the draws under these targets are dropped
    if (g_sh_on < 0) shadow_load();
    if ((!g_sh_on && !g_sh_list) || !rt->depth || rt->depth->magic != MAGIC('T', 'E', 'X', 0)) return 0;
    for (int i = 0; i < rt->n && i < 8; i++) if (rt->color[i]) return 0;
    const tex_t *d = rt->depth; uint32_t lv = rt->has_dview && rt->dview.set_levels ? rt->dview.base_level : 0, w = d->d.width >> lv ? d->d.width >> lv : 1, h = d->d.height >> lv ? d->d.height >> lv : 1;
    static struct { uint32_t w, h, f; } seen[16]; static int nseen;   // the shapes met, each logged once
    int known = 0; for (int i = 0; i < nseen; i++) known |= seen[i].w == w && seen[i].h == h && seen[i].f == (uint32_t)d->d.format;
    int hit = g_sh_on && (g_sh_sq ? w == h && w >= g_sh_sq : w == g_sh_w && h == g_sh_h);
    if (!known && nseen < 16 && (g_sh_list || hit)) { seen[nseen].w = w; seen[nseen].h = h; seen[nseen].f = (uint32_t)d->d.format; nseen++;
        VKLOG("depth-only target %ux%u (NVN format %#x, serial %llu)%s", w, h, (unsigned)d->d.format, (unsigned long long)d->serial, hit ? ": a shadow map, its draws are left out from here on (DM_VK_SKIP_SHADOWS)" : ""); }
    if (!hit) return 0;
    uint64_t n = ++g_sh_sets; if (n >= 1024 && !(n & (n - 1))) VKLOG("shadow map draws left out: %llu, in %llu passes (cumulative; DM_VK_SKIP_SHADOWS)", (unsigned long long)g_sh_skipped, (unsigned long long)g_sh_sets);
    return 1;
}
static int shadow_skips(void) { if (!g_sh_rt) return 0; g_sh_skipped++; return 1; }   // a draw record: dropped
static void set_rt(const p_set_rt *r) {
    if (g_x_tracepass == -2) {   // (DM_VK_TRACE_PASS=-2 lists the render target changes too: each target's serial and memory)
        char t[512]; int o = 0; for (int i = 0; i < r->n && i < 8 && o < 400; i++) { const tex_t *c = r->color[i]; o += snprintf(t + o, sizeof t - (size_t)o, " c%d %s", i, c && c->magic == MAGIC('T', 'E', 'X', 0) ? "" : "-");
            if (c && c->magic == MAGIC('T', 'E', 'X', 0)) o += snprintf(t + o, sizeof t - (size_t)o, "#%llu@%p", (unsigned long long)c->serial, (void *)c->mem); }
        const tex_t *d = r->depth; VKLOG("--- set targets:%s depth %s#%llu@%p%s", t, d && d->magic == MAGIC('T', 'E', 'X', 0) ? "" : "(none) ", d ? (unsigned long long)d->serial : 0ull, d ? (void *)d->mem : NULL,
                                         S.pass_open && !g_x_nokeep && rt_same(r) ? " (the same: the pass goes on)" : ""); }
    if (S.pass_open && !g_x_nokeep && rt_same(r)) { g_vkst.rt_kept++; return; }   // the same targets again (Unity sets them before many draws): the pass goes on
    vk_end_pass();
    S.rt_n = r->n > 8 ? 8 : r->n;
    for (int i = 0; i < S.rt_n; i++) {
        S.rt_has_col[i] = r->color[i] != NULL && r->color[i]->magic == MAGIC('T', 'E', 'X', 0); if (S.rt_has_col[i]) S.rt_col[i] = *r->color[i];
        S.rt_bad[i] = r->color[i] && !S.rt_has_col[i] ? r->color[i]->magic | 1u : 0;
        S.rt_has_cview[i] = r->has_cview[i]; if (r->has_cview[i]) S.rt_cview[i] = r->cview[i];
    }
    S.rt_has_dep = r->depth != NULL && r->depth->magic == MAGIC('T', 'E', 'X', 0); if (S.rt_has_dep) S.rt_dep = *r->depth;
    S.rt_has_dview = r->has_dview; if (r->has_dview) S.rt_dview = r->dview;
}
static void bind_handles_rec(uint32_t op, const void *a) {
    p_bind_handles tmp; const p_bind_handles *b = bind_rec(op, a, &tmp);
    if (b->defer && b->src && b->n > 0 && b->n <= 32) {
        /* Owned recordings are immutable and may be submitted concurrently. */
        if (b != &tmp) { memcpy(&tmp, b, offsetof(p_bind_handles, h)); b = &tmp; }
        memcpy(tmp.h, (const void *)(uintptr_t)b->src, 8 * (size_t)b->n);
    }
    int st = b->stage; if (st < 0 || st > 5) return;
    for (int i = 0; i < b->n; i++) {
        int slot = b->first + i;
        uint64_t *d = NULL;
        uint64_t *q = NULL;
        if (op == OP_BIND_TEX || op == OP_BIND_TEX1) { if (slot >= 0 && slot < 256) { d = &S.tex[st][slot]; q = &S.tex_sseq[st][slot]; } }
        else if (op == OP_BIND_SAMP) { if (slot >= 0 && slot < 128) { d = &S.samp[st][slot]; q = &S.samp_sseq[st][slot]; } }
        else if (op == OP_BIND_IMG) { if (slot >= 0 && slot < 32) d = &S.img[st][slot]; }
        if (d && (*d != b->h[i] || (q && *q != b->sseq))) { S.bind_sig[st] ^= bind_sig_of(op, slot, *d, q ? *q : 0); *d = b->h[i]; if (q) *q = b->sseq; S.bind_sig[st] ^= bind_sig_of(op, slot, *d, q ? *q : 0); g_bind_gen[st]++; }   // only a change counts: games bind the same handles again before many draws (stage_set's memo)
    }
}
uint32_t g_sub_ops[64];   // record ops replayed in the open submission, by op (logged when the driver refuses it)
void vk_dq_replay_thread(void);   // gfx_vk_dq.c: the replaying thread, for its CPU time a frame (vk_dq_report)
static void exec_ops(const uint8_t *p, const uint8_t *end);
// DM_VK_PROF=1 (start-up): a 1 ms CPU-time timer on the replay thread samples where it is; every 20 s the most frequent places are logged: offsets in this library,
// time in other libraries charged to the first caller of ours ("via:"), or with =2 the place itself (libc, the driver). Resolve offsets with llvm-symbolizer
// on the debug build's libdmhost.so. Simpleperf is refused on retail devices; this found the command pool resets and render pass begins that took half the replay
#include <signal.h>
#include <sys/syscall.h>
static _Atomic uint64_t g_prof_pc[16384], g_prof_leaf[16384], g_prof_lr[16384], g_prof_st[16384][6]; static _Atomic uint32_t g_prof_tid[16384]; static _Atomic uint32_t g_prof_n; static uintptr_t g_prof_lo, g_prof_hi;   // this library's text, for the first frame of ours
static void prof_sig(int sig, siginfo_t *si, void *ucv) { (void)sig; (void)si; ucontext_t *u = ucv; uint64_t pc = u->uc_mcontext.pc;
    if (pc < g_prof_lo || pc >= g_prof_hi) {   // outside this library: charge it to our first caller on the frame chain (marked with bit 63)
        uint64_t lr = u->uc_mcontext.regs[30] & 0x7fffffffffull, fp = u->uc_mcontext.regs[29], sp = u->uc_mcontext.sp, c = 0;
        if (lr >= g_prof_lo && lr < g_prof_hi) c = lr;
        for (int k = 0; k < 12 && !c && fp && !(fp & 7) && fp >= sp && fp - sp < 0x400000; k++) { uint64_t r = ((const uint64_t *)(uintptr_t)fp)[1] & 0x7fffffffffull; if (r >= g_prof_lo && r < g_prof_hi) c = r; fp = ((const uint64_t *)(uintptr_t)fp)[0]; }
        if (c) pc = c | (1ull << 63); }
    uint32_t i = atomic_fetch_add(&g_prof_n, 1); if (i < 16384) { atomic_store(&g_prof_pc[i], pc); atomic_store(&g_prof_leaf[i], u->uc_mcontext.pc); atomic_store(&g_prof_lr[i], u->uc_mcontext.regs[30]); atomic_store(&g_prof_tid[i], (uint32_t)syscall(SYS_gettid));
        uint64_t fp = u->uc_mcontext.regs[29], sp = u->uc_mcontext.sp;   // the frame chain's return addresses (DM_VK_PROF_OUT)
        for (int k = 0; k < 6; k++) { uint64_t r = 0; if (fp && !(fp & 7) && fp >= sp && fp - sp < 0x400000) { r = ((const uint64_t *)(uintptr_t)fp)[1] & 0x7fffffffffull; fp = ((const uint64_t *)(uintptr_t)fp)[0]; } else fp = 0; atomic_store(&g_prof_st[i][k], r); } } }
static void prof_tick(void) {
    // armed by the first DM_VK_PROF=1 it sees, read every 64 frames: a ctl.txt env line can start it after loading (Xenoblade Chronicles 3 crashed loading a save with it on from start-up)
    static int on; static unsigned chk; static uint64_t last; if (!on && !(chk++ & 63)) { const char *e = getenv("DM_VK_PROF"); on = e && atoi(e);
        if (on) { Dl_info d0; if (dladdr((void *)prof_tick, &d0)) { g_prof_lo = (uintptr_t)d0.dli_fbase; g_prof_hi = g_prof_lo + 0x4000000; }
            struct sigaction sa; memset(&sa, 0, sizeof sa); sa.sa_sigaction = prof_sig; sa.sa_flags = SA_SIGINFO | SA_RESTART; sigaction(SIGPROF, &sa, NULL);
            // DM_VK_PROF_TID=<tid>: sample that thread of the process instead (its CPU-time clock; e.g. the game's main thread), and DM_VK_PROF_OUT=<file>: append the raw samples (leaf pc, lr) there.
            // DM_VK_PROF_TID=all: every thread, by the process's CPU time (4 ms; the signal goes to the thread running when the timer expires), for the game's own threads,
            // whose IDs are not known before the launch; the raw samples carry the thread ID
            const char *tt = getenv("DM_VK_PROF_TID"); pid_t tid = tt && atoi(tt) > 0 ? (pid_t)atoi(tt) : (pid_t)syscall(SYS_gettid);
            clockid_t clk = tt && atoi(tt) > 0 ? (clockid_t)((~(unsigned)tid << 3) | 6) : CLOCK_THREAD_CPUTIME_ID;   // Linux MAKE_THREAD_CPUCLOCK(tid, CPUCLOCK_SCHED)
            struct sigevent ev; memset(&ev, 0, sizeof ev); ev.sigev_notify = SIGEV_THREAD_ID; ev.sigev_signo = SIGPROF; ev._sigev_un._tid = tid;
            int all = tt && !strcmp(tt, "all"); if (all) { clk = CLOCK_PROCESS_CPUTIME_ID; ev.sigev_notify = SIGEV_SIGNAL; ev._sigev_un._tid = 0; }
            timer_t tm; if (!timer_create(clk, &ev, &tm)) { struct itimerspec it = {{0, all ? 4000000 : 1000000}, {0, all ? 4000000 : 1000000}}; timer_settime(tm, 0, &it, NULL); if (all) VKLOG("[prof] sampling every thread, every 4 ms of the process's CPU time"); else VKLOG("[prof] sampling thread %d every 1 ms of its CPU time", (int)tid); } else VKLOG("[RED] [prof] timer_create for thread %d failed", (int)tid); } }
    if (!on) return; uint64_t now = tnow(); if (!last) last = now; if (now - last < 20000000000ull) return; last = now;
    uint32_t n = atomic_exchange(&g_prof_n, 0); if (n > 16384) n = 16384;
    { const char *po = getenv("DM_VK_PROF_OUT"); FILE *pf = po ? fopen(po, "ab") : NULL;
      if (pf) { for (uint32_t i = 0; i < n; i++) { uint64_t v[10] = {atomic_load(&g_prof_leaf[i]), atomic_load(&g_prof_lr[i])}; for (int k = 0; k < 6; k++) v[2 + k] = atomic_load(&g_prof_st[i][k]);
          v[8] = atomic_load(&g_prof_tid[i]); v[9] = now; fwrite(v, sizeof v, 1, pf); }   // + the thread, and the time of the write (tnow; the samples are the 20 s before it)
          fclose(pf); } }
    Dl_info di; uintptr_t base = dladdr((void *)prof_tick, &di) ? (uintptr_t)di.dli_fbase : 0;
    static uint64_t pcs[16384]; static uint32_t cnt[16384]; int np = 0;
    static int leaves = -1; if (leaves < 0) { const char *e = getenv("DM_VK_PROF"); leaves = e && atoi(e) == 2; }   // DM_VK_PROF=2: where the time is, not who called
    for (uint32_t i = 0; i < n; i++) { uint64_t pc = atomic_load(leaves ? &g_prof_leaf[i] : &g_prof_pc[i]); int k = 0; for (; k < np; k++) if (pcs[k] == pc) break; if (k == np) { pcs[np] = pc; cnt[np++] = 0; } cnt[k]++; }
    char line[4000]; int o = snprintf(line, sizeof line, "[prof] %u samples, top pcs (library offset:count):", n);
    for (int t = 0; t < 40 && o < (int)sizeof line - 40; t++) { int b = -1; for (int k = 0; k < np; k++) if (cnt[k] && (b < 0 || cnt[k] > cnt[b])) b = k; if (b < 0) break;
        uint64_t pc = pcs[b]; Dl_info d2;
        if (pc >> 63) o += snprintf(line + o, sizeof line - o, " via:%llx:%u", (unsigned long long)((pc & ~(1ull << 63)) - base), cnt[b]);
        else if (pc - base < 0x10000000) o += snprintf(line + o, sizeof line - o, " %llx:%u", (unsigned long long)(pc - base), cnt[b]);
        else if (dladdr((void *)(uintptr_t)pc, &d2) && d2.dli_fname) o += snprintf(line + o, sizeof line - o, " %s(%s)+%llx:%u", strrchr(d2.dli_fname, '/') ? strrchr(d2.dli_fname, '/') + 1 : d2.dli_fname, d2.dli_sname ? d2.dli_sname : "?", (unsigned long long)(pc - (uintptr_t)(d2.dli_saddr ? d2.dli_saddr : d2.dli_fbase)), cnt[b]);
        else o += snprintf(line + o, sizeof line - o, " ?%llx:%u", (unsigned long long)pc, cnt[b]);
        cnt[b] = 0; }
    VKLOG("%s", line);
}
void mtl_exec(const uint8_t *p) {   // timed at the top level only (OP_CALL nests)
    static int depth; uint64_t t0 = depth ? 0 : tnow(); depth++; if (depth == 1) { prof_tick(); vk_dq_replay_thread(); g_la_depth = 0; g_la_epoch++; g_la_span = 0; }
    exec_ops(p, NULL);
    if (!--depth) { g_la_at = NULL; if (g_mb_n) mesh_batch_flush(74); g_vkst.ns_exec += tnow() - t0; }
}
// A piece of a recording's control list replayed where the game recorded it (hle_nvn.c sub_inplace): the records from p up to end, which no OP_END closes
void mtl_exec_span(const uint8_t *p, const uint8_t *end) {
    uint64_t t0 = tnow(); prof_tick(); vk_dq_replay_thread(); g_la_depth = 0; g_la_epoch++; g_la_span = 1;   // (no OP_END closes a span: occ_reset_next does not read ahead of it)
    exec_ops(p, end);
    g_la_at = NULL;
    if (g_mb_n) mesh_batch_flush(75);
    g_vkst.ns_exec += tnow() - t0;
}
// predict_rest at a render target change (upstream pso_predict_rest_ does the same at OP_SET_RT): the new attachments' formats, samples and aspect as begin_pass
// would take them, from the record (vk_rt_predict: no image or view made, no pass ended, no commands), so the walk goes on into the passes after it. An area load
// (Kirby and the Forgotten Land, 2026-11-12 21:53: 68 passes in one submission, many of one draw, 51 pipelines built on the replay thread in 1.2 s) has its misses
// spread over many passes: a walk that stopped at the next target change queued none of them. The colour alias map (one image in two slots) is not predicted
static void pred_set_rt(const p_set_rt *r) {
    S.rt_n = r->n > 8 ? 8 : r->n; int ncol = 0, have = 0; uint32_t samples = 1;
    for (int i = 0; i < 8; i++) S.cfmt[i] = VK_FORMAT_UNDEFINED;
    P_att[0].im = P_att[8].im = NULL;
    for (int i = 0; i < S.rt_n; i++) {
        S.rt_has_col[i] = r->color[i] != NULL && r->color[i]->magic == MAGIC('T', 'E', 'X', 0); if (S.rt_has_col[i]) S.rt_col[i] = *r->color[i];
        S.rt_has_cview[i] = r->has_cview[i]; if (r->has_cview[i]) S.rt_cview[i] = r->cview[i];
        VkFormat f; uint32_t sm; VkImageAspectFlags as; vkimg_t *im;
        if (S.rt_has_col[i] && vk_rt_predict(&S.rt_col[i], S.rt_has_cview[i] ? &S.rt_cview[i] : NULL, &f, &sm, &as, &im)) { S.cfmt[i] = f; ncol = i + 1; samples = sm; have = 1; }
    }
    S.rt_has_dep = r->depth != NULL && r->depth->magic == MAGIC('T', 'E', 'X', 0); if (S.rt_has_dep) S.rt_dep = *r->depth;
    S.rt_has_dview = r->has_dview; if (r->has_dview) S.rt_dview = r->dview;
    S.dfmt = VK_FORMAT_UNDEFINED; S.daspect = 0;
    { VkFormat f; uint32_t sm; VkImageAspectFlags as; vkimg_t *im;
      if (S.rt_has_dep && vk_rt_predict(&S.rt_dep, S.rt_has_dview ? &S.rt_dview : NULL, &f, &sm, &as, &im)) { S.dfmt = f; S.daspect = as; samples = sm; have = 1; P_att[8].im = im; } }
    if (have && slot0_fill_wanted(ncol, S.cfmt[0] != VK_FORMAT_UNDEFINED, samples, 1)) { S.cfmt[0] = VK_FORMAT_R8G8B8A8_UNORM; P_att[0].im = &g_s0_image; }
    S.ncol = have ? ncol : 0; S.samples = samples;
}
// Batch (upstream nxnative 6a6a018df pso_predict_rest_): at a pipeline miss, the ops after the current one (the rest of its command buffer, of the buffers that called
// it, and of the submission's later ones, as occ_reset_next reads them) are walked on a copy of the bound state, across render target changes (pred_set_rt). Each
// draw's key is made as prepare_draw makes it; the missing ones go to the background threads (apq_push), so the other new pipelines of an effect or an area load are
// being built while its first one is, not one after another as their draws come. A prediction that no draw takes is not recorded (pred_taken). No GPU commands, no
// pass changes, S and the attachments as they were afterwards. One walk per submission (or stretch between counter ops), and another at a miss past the draw where
// the last walk stopped (its cap, DM_VK_BATCH_MAX keys, default 64, or its read limit). DM_VK_BATCH_PIPE=0 turns it off
static int g_pred_walks, g_pred_last_queued;   // (tests)
static void predict_rest(const pkey *cur) {
    static int on = -1, mx; static uint32_t epoch = ~0u; static int until = -1; extern const uint64_t *vk_rest_h; extern int vk_rest_n;
    if (on < 0) { const char *e = getenv("DM_VK_BATCH_PIPE"); on = !(e && *e == '0') && g_async_pipe; e = getenv("DM_VK_BATCH_MAX"); mx = e ? atoi(e) : 64; if (mx > APQ / 2) mx = APQ / 2; }
    if (!on || mx <= 0) return;
    if (epoch == g_la_epoch && (until < 0 || g_draw_i < until)) return;   // walked: to the end (until -1), or this miss lies within the last walk's reach (a misprediction)
    epoch = g_la_epoch; until = -1;
    if (!g_la_at || g_la_depth > 16 || g_la_span) return;
    static __typeof__(S) save; memcpy(&save, &S, sizeof S);
    static __typeof__(P_att) psave; memcpy(&psave, &P_att, sizeof P_att);
    uint64_t t0 = tick(); int queued = 0, draws = 0, nall = 0, stopped = 1; g_pred_walks++;
    const uint8_t *p = g_la_at, *loc[32]; int nl = 0, up = g_la_depth, rest = 0;
    for (int left = 200000; left > 0 && queued < mx && draws < 4096; left--) {   // (stopped stays 1 when a limit ends the walk)
        op_hdr h; memcpy(&h, p, sizeof h); const uint8_t *a = p + 8; int prim = -1, indexed = 0;
        switch (h.op) {
        case OP_END: if (nl) { p = loc[--nl]; continue; } if (up) { p = g_la_ret[--up]; continue; }
            if (rest < vk_rest_n && vk_rest_h[rest]) { p = (const uint8_t *)(uintptr_t)vk_rest_h[rest++]; continue; }
            stopped = 0; goto done;   // the submission's end: all of it read
        case OP_JUMP: { const uint8_t *t; memcpy(&t, a, 8); p = t; continue; }
        case OP_CALL: { uint64_t t; memcpy(&t, a, 8); if (nl == 32 || !t) goto done; loc[nl++] = p + h.size; p = (const uint8_t *)(uintptr_t)t; continue; }
        case OP_SET_RT: pred_set_rt((const p_set_rt *)a); break;   // the passes after it are read with their own attachments
        case OP_VIEWPORTS: { const p_viewports *v = (const p_viewports *)a; for (int i = 0; i < v->n && v->first + i < 16; i++) memcpy(S.vp[v->first + i], v->v[i], 16); break; }
        case OP_BIND_PROGRAM: bind_program((const p_bind_program *)a); break;
        case OP_BIND_STATE: { const p_bind_state *bs = (const p_bind_state *)a;
            switch (bs->kind) {
            case 0: { blend_st b; memcpy(&b, bs->bytes, sizeof b); if (b.target < 8) S.blend[b.target] = b; break; }
            case 1: memcpy(&S.color, bs->bytes, sizeof S.color); break;
            case 2: memcpy(&S.chmask, bs->bytes, sizeof S.chmask); break;   // (bind_chmask may end the pass: the mask alone here)
            case 3: memcpy(&S.ms, bs->bytes, sizeof S.ms); break;
            case 4: memcpy(&S.poly, bs->bytes, sizeof S.poly); break;
            case 5: memcpy(&S.ds, bs->bytes, sizeof S.ds); break;
            }
            break; }
        case OP_BIND_VATTR: { const p_bind_vattr *v = (const p_bind_vattr *)a; memset(S.vattr, 0, sizeof S.vattr); for (int i = 0; i < v->n && i < 16; i++) S.vattr[v->first + i] = v->st[i]; break; }
        case OP_BIND_VSTREAM: { const p_bind_vstream *v = (const p_bind_vstream *)a; for (int i = 0; i < v->n && v->first + i < 16; i++) S.vstream[v->first + i] = v->st[i]; break; }
        case OP_BIND_VBUF: case OP_BIND_VBUF1: { p_bind_vbuf t1; const p_bind_vbuf *v = vbuf_rec(h.op, a, &t1); for (int i = 0; i < v->n && v->first + i < 16; i++) S.vbuf[v->first + i] = v->r[i]; break; }
        case OP_STENCIL: { const p_stencil *st = (const p_stencil *)a;
            for (int f = 0; f < 2; f++) if (st->face & (1 << f)) { if (st->which == 0) S.smask[f] = st->value_mask; else if (st->which == 1) S.swmask[f] = st->mask; else S.sref[f] = st->ref; }
            break; }
        case OP_POLY_OFFSET: S.pofs = *(const p_poly_offset *)a; break;
        case OP_ALPHA_REF: S.alpha_ref = ((const p_alpha_ref *)a)->ref; break;
        case OP_BLEND_COLOR: memcpy(S.blendc, ((const p_blend_color *)a)->rgba, 16); break;
        case OP_DEPTH_CLAMP: S.depth_clamp = ((const p_depth_clamp *)a)->on; break;
        case OP_RAST_DISCARD: S.rast_discard = ((const p_rast_discard *)a)->on; break;
        case OP_PRIM_RESTART: S.prim_restart = ((const p_prim_restart *)a)->on; break;
        case OP_DRAW: memcpy(&prim, a, 4); break;
        case OP_DRAW_IDX: memcpy(&prim, a, 4); indexed = 1; break;
        case OP_MULTI_DRAW: { const p_multi_draw *m = (const p_multi_draw *)a; prim = m->prim; indexed = m->itype >= 0; break; }
        default: break;
        }
        if (prim >= 0) nall++;   // (every draw: g_draw_i counts them so)
        if (prim >= 0 && prim != DM_PRIM_MESH_TASKS && S.sh[0] && !S.sh[3] && !S.sh[4] && !S.rast_discard) {
            draws++;
            pkey k; pkey_fill(&k, prim, indexed, 0, 1);
            if (k.key[0] == cur->key[0] && k.key[1] == cur->key[1] && k.key[2] == cur->key[2]) { memcpy(k.um, cur->um, sizeof k.um); memcpy(k.im, cur->im, sizeof k.im); }
            if (!k.alt && !k.flat && memcmp(&k, cur, sizeof k)) {
                pthread_mutex_lock(&g_pipe_mu); int miss = !nvn_hm_get(&g_pipes, &k); pthread_mutex_unlock(&g_pipe_mu);
                if (miss && apq_push(&k)) { queued++;   // (a build done before the mark is recorded at once: harmless)
                    pthread_mutex_lock(&g_pipe_mu); if (nvn_hm_get(&g_pipes, &k) == PIPE_PENDING) nvn_hm_put(&g_pred, &k, (void *)1); pthread_mutex_unlock(&g_pipe_mu); }
                else if (miss) goto done;   // the queue is full (stopped: a later miss walks again)
            }
        }
        if (h.size < sizeof h) break;
        p += h.size;
    }
done:
    memcpy(&S, &save, sizeof S); memcpy(&P_att, &psave, sizeof P_att);
    if (stopped) until = g_draw_i + nall;   // a miss past the draws read walks again
    g_pred_last_queued = queued;
    { static int n; static uint64_t tq; tq += queued; if (queued && (n++ < 16 || n % 64 == 0)) VKLOG("batch: %d pipelines of the rest of the submission queued ahead of their draws (%d draws read%s, %.2f ms; %llu queued, %llu taken so far)", queued, draws, stopped ? ", stopped at the cap" : "", (tick() - t0) / 1e6, (unsigned long long)tq, (unsigned long long)g_pred_hit); }
}
static void exec_ops(const uint8_t *p, const uint8_t *end) {
    g_fd_static_clean = 0;
    for (;;) {
        if (end && p >= end) return;
        op_hdr h; memcpy(&h, p, sizeof h);
        if (!fd_preserves_static(h.op)) g_fd_static_clean = 0;
        if (h.op < 64) g_sub_ops[h.op]++;
        static uint64_t skip = ~0ull; if (skip == ~0ull) { skip = 0; const char *e = getenv("DM_VK_SKIP_OPS"); for (const char *q = e; q && *q;) { char *n; long v = strtol(q, &n, 10); if (n == q) break; if (v > 0 && v < 64) skip |= 1ull << v; q = *n ? n + 1 : n; } }   // debugging: record ops not replayed
        if (h.op < 64 && h.op > 3 && (skip >> h.op & 1)) { p += h.size; continue; }
        const uint8_t *a = p + 8; g_la_at = p + h.size;
        if (h.op == OP_NATIVE_HINT) { const p_native_hint *hh = (const p_native_hint *)(const void *)(p + 8);   /* (mtl_nat_draw: the packets of the draw record that follows; mtl_nat_binds: binds left for a later draw) */
            if (hh->init_at != NATIVE_BINDS_ONLY) g_nat_hint = hh;
            else if (g_nat_pend_n + hh->dwords <= 1024) { memcpy(g_nat_pend + g_nat_pend_n, nat_hint_words(hh), 4 * (size_t)hh->dwords); g_nat_pend_n += hh->dwords; g_nat_pend_binds += hh->nbinds; nat_hint_bindings(&g_nat_pending, hh); g_nat_pend_stale |= hh->gen != vk_pool_rm_gen() || !nat_vals_ok(hh); }   /* (its binds are before it in the stream: checked now) */
            else g_nat_pend_binds = 0x40000000;   /* (more than is kept: the counts cannot match, the draw goes the driver's way) */
            p += h.size; continue; }
        if (h.op != OP_DRAW && h.op != OP_DRAW_IDX) g_nat_hint = NULL;
        if (h.op >= 64 || !g_fd_keeps[h.op]) { if (g_fd.ok && h.op < 64) g_fd_brk[h.op]++; g_fd.ok = 0; }   /* (fd_same: the commands a fast draw may follow) */
        if (g_mb_n) {
            switch (h.op) {
            case OP_BEGIN: case OP_END: case OP_JUMP: case OP_CALL:
            case OP_VIEWPORTS: case OP_SCISSOR: case OP_DEPTH_RANGE: case OP_VP_SWIZZLE:
            case OP_BIND_PROGRAM: case OP_BIND_STATE: case OP_BIND_VATTR: case OP_BIND_VSTREAM:
            case OP_BIND_VBUF: case OP_BIND_VBUF1: case OP_BIND_UBO: case OP_BIND_UBO_SMALL:
            case OP_BIND_SSBO: case OP_BIND_TEX: case OP_BIND_SAMP: case OP_BIND_IMG: case OP_BIND_TEX1:
            case OP_STENCIL: case OP_POLY_OFFSET: case OP_ALPHA_REF: case OP_PUSH_CONST:
            case OP_BLEND_COLOR: case OP_DEPTH_CLAMP: case OP_RAST_DISCARD: case OP_PRIM_RESTART:
            case OP_COPY_STRIDE: case OP_TF_BIND: case OP_DRAW: case OP_RENDER_COND:
                break;
            case OP_REPORT_COUNTER: {
                if (vk_occ_queries_on()) { uint64_t t_; memcpy(&t_, a, 8); if (t_ != 0 && t_ != 0x10) mesh_batch_flush(5); }
                break;
            }
            case OP_RESET_COUNTER: {
                if (vk_occ_queries_on()) mesh_batch_flush(37);
                break;
            }
            default:
                mesh_batch_flush(h.op < 64 ? h.op : 69);
                break;
            }
        }
        g_state_gen++;   /* every command; the binds of uniform buffers, uniform updates and draws count it back (draw runs) */ switch (h.op) {
        case OP_END: g_la_at = NULL; return;
        case OP_BEGIN: break;
        case OP_JUMP: { const uint8_t *t; memcpy(&t, a, 8); p = t; continue; }
        case OP_CALL: { uint64_t t; memcpy(&t, a, 8); if (g_la_depth < 16) g_la_ret[g_la_depth] = p + h.size; g_la_depth++; exec_ops((const uint8_t *)(uintptr_t)t, NULL); g_la_depth--; break; }
        case OP_SIGNAL_EVENT: { volatile uint32_t *val; uint32_t m, v; memcpy(&val, a, 8); memcpy(&m, a + 8, 4); memcpy(&v, a + 12, 4); mtl_sub_event(val, m, v); break; }
        case OP_REPORT_COUNTER: { uint64_t t, ad; memcpy(&t, a, 8); memcpy(&ad, a + 8, 8); if (DM_GAME_RENDER_COND) rc_note(ad, t == 0 || t == 0x10 ? 1 : 2); if (g_x_tracepass == -2) VKLOG("--- report counter type %#llx to %#llx", (unsigned long long)t, (unsigned long long)ad); g_la_epoch++; mtl_sub_counter(ad, (uint32_t)t); break; }
        case OP_RESET_COUNTER: { uint64_t t; memcpy(&t, a, 8); g_la_epoch++; if (t == NVN_COUNTER_TYPE_SAMPLES_PASSED) vk_occ_reset(); break; }
        case OP_FENCE_SYNC: { sync_t *s; memcpy(&s, a, 8);
            if (!sync_replay_fence(s, mtl_last_fence() + 1)) { static int n; if (n++ < 4) VKLOG("fence on sync %p skipped: the game has finalized or freed it (nvn_obj.h sync_replay_fence)", (void *)s); }
            break; }
        // Upstream's queue waits (hle_nvn.c nvnCommandBufferWaitEvent / WaitSync, ea0c98df3): the Apple scheduler parks the queue on them; this replay runs
        // submissions in their order and does not wait, as when the calls were no-ops. An event wait whose predicate does not hold yet is named once (an
        // ordering the logical queues would change: Ocarina of Time's lighting producer and consumer)
        case OP_WAIT_EVENT: { volatile uint32_t *val; uint32_t m, v; memcpy(&val, a, 8); memcpy(&m, a + 8, 4); memcpy(&v, a + 12, 4);
            uint32_t cur = __atomic_load_n(val, __ATOMIC_ACQUIRE); if (!(m == 0 ? cur == v : (uint32_t)(cur - v) < 0x80000000u)) VKRED_ONCE(130, "event wait not satisfied at replay (word %#x, mode %u, target %#x): replayed in submission order", cur, m, v); break; }
        case OP_WAIT_SYNC: break;
        // (DM_VK_TRACE_PASS=-2 lists the buffer writes too: copies, clears and uniform updates, by address)
        case OP_COPY_B2B: { uint64_t s_, d, n; memcpy(&s_, a, 8); memcpy(&d, a + 8, 8); memcpy(&n, a + 16, 8); mtl_sub_copy(s_, d, n); if (g_rc_npend) rc_overwrite(d, n);
            if (g_x_tracepass == -2 || mdi_log_now()) VKLOG("--- copy %#llx → %#llx, %llu bytes, after pass %d", (unsigned long long)s_, (unsigned long long)d, (unsigned long long)n, g_sub_pass - 1); break; }
        case OP_CLEAR_BUF: { const p_clear_buf *c = (const p_clear_buf *)a; mtl_sub_fill(c->addr, c->size, c->value); if (g_rc_npend) rc_overwrite(c->addr, c->size);
            if (g_x_tracepass == -2 || mdi_log_now()) VKLOG("--- buffer clear %#llx, %llu bytes to %#x, after pass %d", (unsigned long long)c->addr, (unsigned long long)c->size, c->value, g_sub_pass - 1); break; }
        case OP_UPDATE_UB: { g_state_gen--; uint64_t d, n; memcpy(&d, a, 8); memcpy(&n, a + 8, 8); vk_sub_update(d, a + 16, n); if (g_rc_npend) rc_overwrite(d, n);
            if (g_x_tracepass == -2) VKLOG("--- uniform update %#llx, %llu bytes, after pass %d", (unsigned long long)d, (unsigned long long)n, g_sub_pass - 1); break; }
        case OP_SET_RT: set_rt((const p_set_rt *)a); g_sh_rt = shadow_rt((const p_set_rt *)a); break;
        case OP_CLEAR_COLOR: if (!g_rc_skip) clear_color((const p_clear_color *)a); break;
        case OP_CLEAR_DS: if (!g_rc_skip) clear_ds((const p_clear_ds *)a); break;
        case OP_VIEWPORTS: { const p_viewports *v = (const p_viewports *)a; for (int i = 0; i < v->n && v->first + i < 16; i++) memcpy(S.vp[v->first + i], v->v[i], 16); break; }
        case OP_SCISSOR: S.sc = *(const p_scissor *)a; S.sc_set = 1; break;
        case OP_DEPTH_RANGE: { const p_depth_range *d = (const p_depth_range *)a; S.dnear = d->n; S.dfar = d->f; break; }
        case OP_BIND_PROGRAM: bind_program((const p_bind_program *)a); break;
        case OP_BIND_STATE: { const p_bind_state *s = (const p_bind_state *)a;
            switch (s->kind) {
            case 0: { blend_st b; memcpy(&b, s->bytes, sizeof b); if (b.target < 8) S.blend[b.target] = b; break; }
            case 1: memcpy(&S.color, s->bytes, sizeof S.color); break;
            case 2: { chmask_st mask;memcpy(&mask,s->bytes,sizeof mask);bind_chmask(mask.mask);break; }
            case 3: memcpy(&S.ms, s->bytes, sizeof S.ms); break;
            case 4: memcpy(&S.poly, s->bytes, sizeof S.poly); break;
            case 5: memcpy(&S.ds, s->bytes, sizeof S.ds); break;
            }
            break; }
        case OP_BIND_VATTR: { const p_bind_vattr *v = (const p_bind_vattr *)a; memset(S.vattr, 0, sizeof S.vattr); for (int i = 0; i < v->n && i < 16; i++) S.vattr[v->first + i] = v->st[i]; break; }
        case OP_BIND_VSTREAM: { const p_bind_vstream *v = (const p_bind_vstream *)a; for (int i = 0; i < v->n && v->first + i < 16; i++) S.vstream[v->first + i] = v->st[i]; break; }
        case OP_BIND_VBUF: case OP_BIND_VBUF1: { p_bind_vbuf t1; const p_bind_vbuf *v = vbuf_rec(h.op, a, &t1); g_nat_binds += v->n > 0 ? (uint32_t)v->n : 0; for (int i = 0; i < v->n && v->first + i < 16; i++) { S.vbuf[v->first + i] = v->r[i]; if (V.nat_on) vk_nat_bind(&g_nat_actual, 1, 0, (unsigned)(v->first + i), v->r[i].address, (uint64_t)v->r[i].size); } break; }   // VBUF1: upstream's 24-byte one-buffer record
        case OP_BIND_UBO: case OP_BIND_UBO_SMALL: { g_state_gen--; g_nat_binds++;   /* (not a state change for the draw runs: counted back) */ p_bind_buf t1; const p_bind_buf *b = bind_buf_rec(h.op, a, &t1); if (V.nat_on) vk_nat_bind(&g_nat_actual, 0, (unsigned)b->stage, (unsigned)b->index, b->addr, (uint64_t)b->size); if ((unsigned)b->stage < 6 && (unsigned)b->index < 16) { p_bind_buf *u = &S.ubo[b->stage][b->index]; if (u->addr != b->addr || u->size != b->size) { *u = *b; g_ubo_gen[b->stage]++; } } break; }
        case OP_BIND_SSBO: { const p_bind_buf *b = (const p_bind_buf *)a; if ((unsigned)b->stage < 6 && (unsigned)b->index < 16) { p_bind_buf *u = &S.ssbo[b->stage][b->index]; if (u->addr != b->addr || u->size != b->size) { *u = *b; g_ssbo_gen[b->stage]++; } } break; }
        case OP_BIND_TEX: case OP_BIND_SAMP: case OP_BIND_IMG: case OP_BIND_TEX1: bind_handles_rec(h.op, a); break;
        case OP_STENCIL: { const p_stencil *s = (const p_stencil *)a;
            for (int f = 0; f < 2; f++) if (s->face & (1 << f)) { if (s->which == 0) S.smask[f] = s->value_mask; else if (s->which == 1) S.swmask[f] = s->mask; else S.sref[f] = s->ref; }
            break; }
        case OP_POLY_OFFSET: S.pofs = *(const p_poly_offset *)a; break;
        // ---- records upstream added (upsync 2026-11-07) ----
        case OP_ALPHA_REF: S.alpha_ref = ((const p_alpha_ref *)a)->ref; break;   // SetAlphaRef: the alpha test's reference (pkey atest / aref)
        case OP_PUSH_CONST: push_constants((const p_push_const *)a); break;
        case OP_MULTI_DRAW: {   // MultiDraw*IndirectCount with more than MDI_INLINE draws: one record (hle_nvn.c); one draw by the GPU's count at the range's first record (mdi_group), as the inline form's group
            const p_multi_draw *m = (const p_multi_draw *)a; if (g_rc_skip || shadow_skips()) break;
            if (m->itype < 0) { p_draw d = {m->prim, 0, 0, 1, 0, m->ind, m->cnt, 0, m->max, (int)m->stride}; draw(&d); }
            else { p_draw_idx d = {m->prim, m->itype, 0, 0, 0, 1, m->ibuf, m->ind, m->cnt, 0, m->max, (int)m->stride}; draw_idx(&d); }
            break; }
        case OP_DRAW_TEX: VKRED_ONCE(113, "DrawTexture: not replayed on Android yet (upstream records it since the upsync; before it the call was not taken over)"); break;
        case OP_DLSS: {   // an NVN2 DLSS evaluation (hle_nvn.c "NVN2's DLSS"): no neural network here, and none wanted: the colour input is scaled bilinearly into the output
            // texture, as the Metal replay does where MetalFX has no scaler. The game then composes from the output as it would; the picture is the render resolution's, upscaled
            const p_dlss *e = (const p_dlss *)a; if (g_rc_skip) break;
            if (!e->tex[DLSS_COLOR] || !e->tex[DLSS_OUTPUT]) { VKRED_ONCE(114, "DLSS evaluation without a colour input or an output texture: skipped"); break; }
            static int said; if (!said++) VKLOG("DLSS evaluation: %dx%d colour scaled into the %dx%d output (bilinear; no DLSS on Android)", e->iw, e->ih, e->ow, e->oh);
            p_copy_t2t k = {.src = e->tex[DLSS_COLOR], .dst = e->tex[DLSS_OUTPUT], .flags = NVN_COPY_FLAGS_LINEAR_FILTER_BIT};
            k.sr = (NVNcopyRegion){e->base[DLSS_COLOR][0], e->base[DLSS_COLOR][1], 0, e->iw, e->ih, 1};
            k.dr = (NVNcopyRegion){e->base[DLSS_OUTPUT][0], e->base[DLSS_OUTPUT][1], 0, e->ow, e->oh, 1};
            copy_t2t(&k); break; }
        case OP_BLEND_COLOR: memcpy(S.blendc, ((const p_blend_color *)a)->rgba, 16); break;
        case OP_DEPTH_CLAMP: S.depth_clamp = ((const p_depth_clamp *)a)->on; break;
        case OP_RAST_DISCARD: S.rast_discard = ((const p_rast_discard *)a)->on; break;
        case OP_PRIM_RESTART: S.prim_restart = ((const p_prim_restart *)a)->on; break;
        case OP_DRAW: { g_state_gen--; if (g_rc_skip || shadow_skips()) { g_nat_prev = 0; nat_replay_reset(); break; } p_draw t; const p_draw *d = draw_rec(a, h.size, &t); uint64_t d0 = g_vkst.draws;
            g_fstorage_attempted = 0;
            if (d->ind || d->mdi_cnt || !lane_draw(d->prim, 0, (uint32_t)d->count, (uint32_t)d->instances, (uint32_t)d->first, 0, (uint32_t)d->base_instance, 0, -1, 0)) draw(d);
            g_nat_prev = g_vkst.draws == d0 + 1; nat_replay_reset();   /* (the next hint's packets suppose this record drew, and stand for the binds after it) */
            break; }
        case OP_DRAW_IDX: { g_state_gen--; if (g_rc_skip || shadow_skips()) { g_nat_prev = 0; nat_replay_reset(); break; } p_draw_idx t; const p_draw_idx *d = draw_idx_rec(a, h.size, &t); uint64_t d0 = g_vkst.draws;
            g_fstorage_attempted = 0;
            if (d->mdi_cnt || !lane_draw(d->prim, 1, d->ind ? 0 : (uint32_t)d->count, d->ind ? 1 : (uint32_t)d->instances,
                                           0, d->ind ? 0 : d->base_vertex, d->ind ? 0 : (uint32_t)d->base_instance,
                                           d->ibuf, d->itype, d->ind)) draw_idx(d);
            g_nat_prev = g_vkst.draws == d0 + 1; nat_replay_reset();
            break; }
        case OP_DISPATCH: dispatch((const p_dispatch *)a); break;
        case OP_BARRIER: {   // the pass ends at every barrier: kept across XC3's fragment- and primitive-order barriers (0x1 0x2 0x4) its characters drew torn in some frames
            int32_t bits = *(const int32_t *)a;
            if (g_x_listpasses) VKLOG("    barrier %#x%s", bits,
                S.pass_open == 2 ? " (deferred pass: barrier recorded before loadOp clear)" :
                g_order_keep && S.pass_open == 1 && !(bits & ~g_order_keep) ? " (order only: decided at the next draw)" : "");
            // A deferred pass (pass_open == 2) holds only folded loadOp clears and has not begun yet: record the barrier before the pass begins and keep the pass deferred so clears fold into the first draw instead of forcing a GMEM clear-store-load round trip (upstream 78f32031d / 4032aba81).
            if (S.pass_open == 2) {
                const int bn2 = 5;
                if (bn2 >= 4 && (bits == 0x12 || bits == 0x11)) {
                    VkMemoryBarrier b = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
                                         VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                                         VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT};
                    vkCmdPipelineBarrier(vk_cmd(),
                                         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0, NULL, 0, NULL);
                } else if (bn2 >= 4 && bits && !(bits & ~0x7)) {
                    VkMemoryBarrier b = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
                                         VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                                         VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT};
                    vkCmdPipelineBarrier(vk_cmd(),
                                         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                                         VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 1, &b, 0, NULL, 0, NULL);
                } else if (bn2 >= 5 && bits && !(bits & ~0xff)) {
                    VkPipelineStageFlags ss = 0, ds = 0; VkAccessFlags sa = 0, da = 0;
                    if (bits & 0x07) { ss |= VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT; ds |= VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT; sa |= VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT; da |= VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT; }
                    if (bits & 0x80) { ss |= VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT; ds |= VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT; sa |= VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT; da |= VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT; }
                    if (bits & 0x08) { ss |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT; ds |= VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT; sa |= VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT; da |= VK_ACCESS_INDIRECT_COMMAND_READ_BIT; }
                    if (bits & 0x10) { ss |= VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT; ds |= VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT; sa |= VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT; da |= VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT; }
                    if (bits & 0x20) { ss |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT; ds |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_INPUT_BIT; sa |= VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT; da |= VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT; }
                    if (bits & 0x40) { ss |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT; ds |= VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT; sa |= VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT; da |= VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT; }
                    VkMemoryBarrier b = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, sa, da};
                    vkCmdPipelineBarrier(vk_cmd(), ss, ds, 0, 1, &b, 0, NULL, 0, NULL);
                } else vk_img_barrier_all(vk_cmd());
                break;
            }
            if (g_order_keep && S.pass_open == 1 && !(bits & ~g_order_keep)) { g_order_pending = 1; break; }   // (g_order_keep)
            vk_end_pass();
            { const int bn = 5;
              int cs_open = vk_cs_chained(vk_cmd_peek());
              VkAccessFlags cs_dst_a = cs_open ? (VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT) : 0;
              VkPipelineStageFlags cs_dst_s = cs_open ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT : 0;
              if (bn && bits == 0x28) {
                  VkMemoryBarrier b = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT | cs_dst_a};
                  vkCmdPipelineBarrier(vk_cmd_for_full_bar(), VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | cs_dst_s, 0, 1, &b, 0, NULL, 0, NULL);
              } else if (bn && bits == 0x8) {
                  VkMemoryBarrier b = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_INDIRECT_COMMAND_READ_BIT | cs_dst_a};
                  vkCmdPipelineBarrier(vk_cmd_for_full_bar(), VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | cs_dst_s, 0, 1, &b, 0, NULL, 0, NULL);
              } else if (bn && bits == 0x10) {
                  VkMemoryBarrier b = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | cs_dst_a};
                  vkCmdPipelineBarrier(vk_cmd_for_full_bar(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | cs_dst_s, 0, 1, &b, 0, NULL, 0, NULL);
              } else if (bn >= 2 && (bits == 0x12 || bits == 0x11)) {
                  VkMemoryBarrier b = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
                                       VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT | cs_dst_a};
                  vkCmdPipelineBarrier(vk_cmd_for_full_bar(),
                                       VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | cs_dst_s, 0, 1, &b, 0, NULL, 0, NULL);
              } else if (bn >= 4 && bits && !(bits & ~0x7)) {
                  // Order-only NVN barrier (ORDER_PRIMITIVES / ORDER_FRAGMENTS / ORDER_FRAGMENTS_TILED) outside an active pass:
                  // preserve attachment write->read/write ordering without flushing UCHE/texture/compute caches.
                  VkMemoryBarrier b = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
                                       VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                                       VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | cs_dst_a};
                  vkCmdPipelineBarrier(vk_cmd_for_full_bar(),
                                       VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                                       VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | cs_dst_s, 0, 1, &b, 0, NULL, 0, NULL);
              } else if (bn >= 5 && bits && !(bits & ~0xff)) {
                  // Generalized per-bit NVNbarrierBits classification (0x01..0x80: ORDER_*, INDIRECT, INVALIDATE_TEXTURE/SHADER/DESCRIPTOR/ZCULL)
                  VkPipelineStageFlags ss = 0, ds = cs_dst_s; VkAccessFlags sa = 0, da = cs_dst_a;
                  if (bits & 0x07) { ss |= VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT; ds |= VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT; sa |= VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT; da |= VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT; }
                  if (bits & 0x80) { ss |= VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT; ds |= VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT; sa |= VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT; da |= VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT; }
                  if (bits & 0x08) { ss |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT; ds |= VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT; sa |= VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT; da |= VK_ACCESS_INDIRECT_COMMAND_READ_BIT; }
                  if (bits & 0x10) { ss |= VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT; ds |= VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT; sa |= VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT; da |= VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT; }
                  if (bits & 0x20) { ss |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT; ds |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_INPUT_BIT; sa |= VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT; da |= VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT; }
                  if (bits & 0x40) { ss |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT; ds |= VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT; sa |= VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT; da |= VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT; }
                  VkMemoryBarrier b = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, sa, da};
                  vkCmdPipelineBarrier(vk_cmd_for_full_bar(), ss, ds, 0, 1, &b, 0, NULL, 0, NULL);
              } else vk_img_barrier_all(vk_cmd_for_full_bar());
              g_bar_since_pass = 1;
            }
            g_order_pending = 0; break; }
        case OP_SET_TEX_POOL: case OP_SET_SAMP_POOL: {   // bound handles were rebased when recorded (hle_nvn.c bind_handles); handles read from memory are rebased by these (mem_handle)
            const p_set_pool *sp = (const p_set_pool *)a; int base = sp->pool ? nvn_dpool_base(sp->pool, h.op == OP_SET_TEX_POOL) : 0;
            if (h.op == OP_SET_TEX_POOL) g_pool_tex_base = base; else g_pool_samp_base = base;
            if (g_idlog[0] >= 0) { static int n; static int lastb[2] = {-1, -1}; int tx = h.op == OP_SET_TEX_POOL; if (n < 200 && base != lastb[tx]) { n++; lastb[tx] = base; VKLOG("[idlog] present %llu: %s pool bound, base %d (pool %p)", (unsigned long long)g_tex_frame, tx ? "texture" : "sampler", base, (const void *)sp->pool); } }
            break; }
        case OP_COPY_STRIDE: { const p_copy_stride *c = (const p_copy_stride *)a; if (c->image) S.image_stride = c->stride; else S.row_stride = c->stride; break; }
        case OP_COPY_B2T: copy_b2t((const p_copy_b2t *)a, 1); break;
        case OP_COPY_T2B: copy_b2t((const p_copy_b2t *)a, 0); break;
        case OP_COPY_T2T: copy_t2t((const p_copy_t2t *)a); break;
        case OP_CLEAR_TEX: clear_tex((const p_clear_tex *)a); break;
        case OP_RENDER_COND: render_cond((const p_render_cond *)a); break;   // recorded only with the profile key render_cond (hle_nvn.c)
        case OP_DRAW_TF: if (!g_rc_skip) draw_tf((const p_draw_tf *)a); break;
        case OP_TF_BIND: { const p_tf_bind *b = (const p_tf_bind *)a; if (b->index >= 0 && b->index < 4) g_tf[b->index] = *b; break; }
        case OP_TF_STATE: if (!V.has_xfb) VKRED_ONCE(80, "transform feedback: the device has none, its draws write nothing"); tf_state((const p_tf_state *)a); break;
        case OP_VP_SWIZZLE: { const p_vp_swizzle *b = (const p_vp_swizzle *)a; memcpy(S.vp_sw[b->first], b->sw, 4 * (size_t)b->n); break; }
        default: VKRED_ONCE(82, "unknown record op %u", h.op); break;
        }
        p += h.size;
    }
}

#include "gfx_vk_native_cache.inc"

// ---- DM_VK_TS_GROUP (diagnostic, start-up; from codex-bananza-native): at the end of the file, its hooks are weak calls, so code sliced out of this file by the tests links alone
// DM_VK_TS_GROUP=<W>x<H>:<fmt0>:<fmt1>:<n>[:<present>] (start-up, diagnostic): GPU timestamps (bottom of pipe: each marks when the work before it is done)
// in every pass of one present (the first at or after <present>, default 4500) whose size and first two colour formats match: at the pass's start, before every
// n-th of its draws and at its end. Logged once the GPU has run them: each pass's draws and time, and for passes of 100 draws or more each group's time with its
// first draw's vertex and fragment shader keys. Mixed groups changed either key at least once.
enum { TSG_MAX = 4096 };
static struct { int on, active, done, logged, reset, started; char spec[48]; int n; unsigned long long from, frame; VkQueryPool pool; int nts; uint32_t ndraw, npass;
                uint8_t kind[TSG_MAX], mixed[TSG_MAX]; uint16_t pass[TSG_MAX]; uint64_t vs[TSG_MAX], fs[TSG_MAX]; uint32_t draw[TSG_MAX]; } g_tsg;
static void tsg_init(void) {
    if (g_tsg.on) return; g_tsg.on = -1; const char *e = getenv("DM_VK_TS_GROUP"); if (!e || !*e) return;
    unsigned w, h; int f0, f1, n; unsigned long long from = 4500; int k = sscanf(e, "%ux%u:%d:%d:%d:%llu", &w, &h, &f0, &f1, &n, &from); if (k < 5 || n < 1) return;
    snprintf(g_tsg.spec, sizeof g_tsg.spec, "%ux%u:%d:%d", w, h, f0, f1); g_tsg.n = n; g_tsg.from = from;
    VkQueryPoolCreateInfo ci = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, NULL, 0, VK_QUERY_TYPE_TIMESTAMP, TSG_MAX}; if (vkCreateQueryPool(V.dev, &ci, NULL, &g_tsg.pool)) return;
    g_tsg.on = 1; VKLOG("DM_VK_TS_GROUP: passes %s, a timestamp every %d draws, one present from %llu", g_tsg.spec, n, from);
}
static void tsg_ts(int kind) {
    int i = g_tsg.nts; if (i >= TSG_MAX) return;
    g_tsg.kind[i] = (uint8_t)kind; g_tsg.pass[i] = (uint16_t)g_tsg.npass; g_tsg.draw[i] = g_tsg.ndraw;
    g_tsg.vs[i] = kind == 1 && S.sh[0] ? S.sh[0]->key : 0; g_tsg.fs[i] = kind == 1 && S.sh[1] ? S.sh[1]->key : 0;
    vkCmdWriteTimestamp(vk_cmd(), VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_tsg.pool, (uint32_t)i); g_tsg.nts++;
}
void vk_tsg_begin(void) {   // begin_pass, the pass open
    if (g_tsg.on != 1 || !g_tsg.reset || g_tsg.done || g_tsg.active || g_tex_frame < g_tsg.from) return;
    if (g_tsg.started && g_tex_frame != g_tsg.frame) { g_tsg.done = 1; return; }
    char b[48]; snprintf(b, sizeof b, "%ux%u:%d:%d", S.pass_w, S.pass_h, S.cfmt[0], S.cfmt[1]); if (strcmp(b, g_tsg.spec)) return;
    if (!g_tsg.started) { g_tsg.started = 1; g_tsg.frame = g_tex_frame; }
    g_tsg.active = 1; g_tsg.ndraw = 0; tsg_ts(0);
}
void vk_tsg_draw(void) {   // vk_occ_draw: before each draw command
    if (!g_tsg.active) return;
    if (g_tsg.ndraw % (uint32_t)g_tsg.n == 0) {
        tsg_ts(1);
    } else if (g_tsg.nts > 0 && g_tsg.nts < TSG_MAX) {
        int j = g_tsg.nts - 1;
        if ((S.sh[0] ? S.sh[0]->key : 0) != g_tsg.vs[j] ||
            (S.sh[1] ? S.sh[1]->key : 0) != g_tsg.fs[j])
            g_tsg.mixed[j] = 1;
    }
    g_tsg.ndraw++;
}
void vk_tsg_end(void) { if (!g_tsg.active) return; tsg_ts(2); g_tsg.active = 0; g_tsg.npass++; }   // vk_end_pass, before the pass ends
void vk_tsg_poll(void) {   // x_read: no pass open
    tsg_init(); if (g_tsg.on != 1) return;
    if (!g_tsg.reset && g_tex_frame + 3 >= g_tsg.from) { vkCmdResetQueryPool(vk_cmd(), g_tsg.pool, 0, TSG_MAX); g_tsg.reset = 1; return; }
    if (g_tsg.started && !g_tsg.active && g_tex_frame > g_tsg.frame) g_tsg.done = 1;
    if (!g_tsg.done || g_tsg.logged || g_tsg.nts < 2) return;
    static uint64_t r[2 * TSG_MAX]; VkResult res = vkGetQueryPoolResults(V.dev, g_tsg.pool, 0, (uint32_t)g_tsg.nts, sizeof r, r, 16, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    if (res != VK_SUCCESS && res != VK_NOT_READY) { g_tsg.logged = 1; VKLOG("DM_VK_TS_GROUP: results %d", res); return; }
    for (int i = 0; i < g_tsg.nts; i++) if (!r[2 * i + 1]) return;   // not all there yet
    g_tsg.logged = 1; double per = V.props.limits.timestampPeriod / 1000.0;
    #define TSG_US(i, j) (r[2 * (j)] >= r[2 * (i)] ? (double)(r[2 * (j)] - r[2 * (i)]) * per : -1.0)
    VKLOG("ts group %s: present %llu, %u passes, %d timestamps", g_tsg.spec, g_tsg.frame, g_tsg.npass, g_tsg.nts);
    for (int i = 0; i < g_tsg.nts; i++) {
        if (g_tsg.kind[i] != 0) continue;
        int e = i + 1; while (e < g_tsg.nts && g_tsg.kind[e] != 2) e++; if (e >= g_tsg.nts) break;
        uint32_t nd = g_tsg.draw[e]; double prev = i > 0 ? TSG_US(i - 1, i) : -1;
        VKLOG("ts pass %u: %u draws, %.1f us (since the previous timestamp %.1f us)", g_tsg.pass[i], nd, TSG_US(i, e), prev);
        if (nd >= 100) for (int j = i + 1; j < e; j++) VKLOG("ts draw %u.%u: %.1f us (VS %016llx FS %016llx) %s", g_tsg.pass[i], g_tsg.draw[j], TSG_US(j, j + 1),
                                                         (unsigned long long)g_tsg.vs[j], (unsigned long long)g_tsg.fs[j], g_tsg.mixed[j] ? "mixed" : "same");
    }
    #undef TSG_US
}
